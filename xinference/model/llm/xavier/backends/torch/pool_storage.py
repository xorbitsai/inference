# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Store opaque engine-pool pages in one deployment-scoped LMCache."""

import asyncio
import logging
import re
from collections import OrderedDict, defaultdict

import numpy as np

from ...contract import fingerprint_metadata
from .. import lmcache
from ..bytes.pools import _PoolKey, _PoolPageStoreBase

logger = logging.getLogger(__name__)
_MAX_BATCH_BYTES = 64 << 20


class LMCachePoolPageStore(_PoolPageStoreBase):
    def __init__(self, config: dict, deployment: str):
        super().__init__(config["cpu_bytes"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", deployment):
            raise ValueError("Invalid Xavier LMCache deployment namespace")
        self._config = config
        self._deployment = deployment
        self._l2_bytes = (
            config["disk_bytes"]
            if config.get("l2_backend", "filesystem") == "filesystem"
            else config["storage_bytes"]
        )
        self._published: OrderedDict[_PoolKey, tuple[int, str]] = OrderedDict()
        self._storage: lmcache._LMCacheStorage | None = None
        self._read_lock = asyncio.Lock()
        self._pending: asyncio.Task | None = None
        self._closing = False
        self._backend_counts = dict(l1_hits=0, l2_hits=0, timeouts=0)

    @staticmethod
    def _allocation(size: int) -> int:
        return max(4096, (size + 4095) // 4096 * 4096)

    def configure(self, identity, schema) -> str:
        configured = self.namespace is not None
        namespace = super().configure(identity, schema)
        if not configured:
            maximum = max(self._page_bytes.values())
            if maximum and self._allocation(maximum) > min(
                self.capacity_bytes, self._l2_bytes
            ):
                raise ValueError(
                    "Xavier LMCache budgets cannot hold one aligned KV page"
                )
            self._storage = (
                lmcache._LMCacheStorage(
                    self._config,
                    f"{self._deployment}-{namespace[:16]}",
                    maximum,
                )
                if maximum
                else None
            )
        return namespace

    def _forget(self, key: _PoolKey) -> None:
        del self._published[key]
        self.used_bytes -= self._allocation(self._page_bytes[key[0]])
        self.counts["evicted_pages"] += 1

    def _batches(self, size, pages):
        batch_bytes = min(_MAX_BATCH_BYTES, self.capacity_bytes // 8)
        count = max(1, batch_bytes // size)
        for start in range(0, len(pages), count):
            yield pages[start : start + count]

    def put(self, namespace, entries, pages, writer="") -> list[bool]:
        keys = self._entries(namespace, entries)
        if len(keys) != len(pages) or any(
            type(page) is not bytes or len(page) != self._page_bytes[key[0]]
            for key, page in zip(keys, pages)
        ):
            raise ValueError("Xavier pool page geometry differs from its schema")
        groups = defaultdict(list)
        publications = {}
        for key, page in zip(keys, pages):
            if key in publications:
                continue
            digest = int(fingerprint_metadata({"pool": key[0], "key": key[1]}), 16)
            publications[key] = digest
            if page:
                groups[len(page)].append(
                    (digest, [np.frombuffer(page, dtype=np.uint8)])
                )
        stored: set[int] = set()
        for size, group in groups.items():
            assert self._storage is not None
            for batch in self._batches(size, group):
                stored.update(self._storage.store_pages(batch, page_bytes=size))
        for key, digest in reversed(list(publications.items())):
            size = self._page_bytes[key[0]]
            if digest in stored or size == 0:
                if key not in self._published:
                    self.used_bytes += self._allocation(size)
                    self.counts["stored_pages"] += 1
                self._published[key] = (digest, writer)
            if key in self._published:
                self._published.move_to_end(key)
        while self.used_bytes > self.capacity_bytes + self._l2_bytes:
            self._forget(next(iter(self._published)))
        return [key in self._published for key in keys]

    def contains(self, namespace, entries) -> list[bool]:
        return [key in self._published for key in self._entries(namespace, entries)]

    def _read(self, groups):
        assert self._storage is not None
        pages, absent = {}, set()
        l1 = l2 = 0
        for size, keys in groups.items():
            for batch in self._batches(size, keys):
                loaded, missing, batch_l1, batch_l2 = self._storage.load(
                    batch, page_bytes=size
                )
                pages.update(
                    (key, page.numpy().tobytes()) for key, page in loaded.items()
                )
                absent.update(missing)
                l1 += batch_l1
                l2 += batch_l2
        return pages, absent, l1, l2

    async def _read_pages(self, groups):
        async with self._read_lock:
            # A timed-out RPC can leave one job draining its LMCache locks.
            if self._closing or (
                self._pending is not None and not self._pending.done()
            ):
                return {}, set(), 0, 0
            task = self._pending = asyncio.create_task(
                asyncio.to_thread(self._read, groups)
            )
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
            return await asyncio.shield(task)

    async def get(self, namespace, entries) -> dict:
        keys = self._entries(namespace, entries)
        candidates, groups = {}, defaultdict(list)
        read_bytes = 0
        for key in dict.fromkeys(keys):
            publication = self._published.get(key)
            if publication is None:
                continue
            size = self._page_bytes[key[0]]
            if read_bytes + size > self.capacity_bytes:
                break
            candidates[key] = publication
            if size:
                groups[size].append(publication[0])
                read_bytes += size
        pages, absent = {}, set()
        if groups:
            try:
                pages, absent, l1, l2 = await asyncio.wait_for(
                    self._read_pages(groups), self._config["read_timeout"]
                )
                self._backend_counts["l1_hits"] += l1
                self._backend_counts["l2_hits"] += l2
            except asyncio.TimeoutError:
                self._backend_counts["timeouts"] += 1
            except Exception:
                logger.debug("Xavier LMCache pool read unavailable", exc_info=True)
        for key, publication in reversed(list(candidates.items())):
            if self._published.get(key) is not publication:
                continue
            if publication[0] in absent:
                self._forget(key)
            elif publication[0] in pages or self._page_bytes[key[0]] == 0:
                self._published.move_to_end(key)
        result = []
        writers: dict[str, int] = {}
        for key in keys:
            publication = candidates.get(key)
            page = None
            if publication is not None:
                digest, writer = publication
                page = pages.get(digest) if self._page_bytes[key[0]] else b""
                if page is not None:
                    writers[writer] = writers.get(writer, 0) + 1
            result.append(page)
        hits = sum(writers.values())
        self.counts["read_pages"] += hits
        self.counts["missed_pages"] += len(keys) - hits
        return {"pages": result, "writers": writers}

    def get_stats(self) -> dict:
        return {
            **super().get_stats(),
            "pages": len(self._published),
            "backend_stats": dict(self._backend_counts),
        }

    async def close(self) -> None:
        self._closing = True
        if self._storage is not None:
            self._storage.stop()
            try:
                if self._pending is not None:
                    await asyncio.gather(self._pending, return_exceptions=True)
            finally:
                await asyncio.to_thread(self._storage.close)
