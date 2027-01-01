# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Native CPU pages for ordinary vLLM hybrid replicas."""

import asyncio
import logging
import os
import sys
import uuid

from .storage import XavierBytesCacheActor

logger = logging.getLogger(__name__)


def _alive(marker):
    """A private pipe held open by the copy thread for exactly one transfer."""
    pid, fd, dev, ino = marker
    if not all(type(n) is int and n >= 0 for n in marker):
        raise ValueError("Invalid Xavier page transfer marker")
    try:
        stat = os.stat(f"/proc/{pid}/fd/{fd}")
    except FileNotFoundError:
        return False
    except OSError:
        return None  # Inaccessible is not proof that a copy has finished.
    return (stat.st_dev, stat.st_ino) == (dev, ino)


class XavierHybridCacheActor(XavierBytesCacheActor):
    """One authoritative store for both local mappings and remote RPCs."""

    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes)
        self._arena = None
        self._active: dict = {}
        self._info = None
        self._closing = False
        self._initializing: asyncio.Task | None = None
        self._copies: set[asyncio.Future] = set()

    @staticmethod
    def _allocate(page_bytes, capacity):
        from ...local_directory import _boot_id
        from ..torch.shared_pages import SharedPageArena

        boot = _boot_id()
        arena = SharedPageArena("/dev/shm", None, page_bytes, capacity)
        return arena, dict(arena.info(), boot_id=boot)

    async def _initialize(self):
        try:
            self._arena, self._info = await asyncio.to_thread(
                self._allocate, self._page_bytes, self._capacity
            )
        except (ImportError, OSError, OverflowError, RuntimeError):
            logger.warning("Shared Xavier pages unavailable, using RPC", exc_info=True)

    async def configure_pages(self, namespace, page_bytes):
        if self._closing:
            raise RuntimeError("Xavier cache is shutting down")
        first = self._namespace is None
        config = super().configure_pages(namespace, page_bytes)
        if first and sys.platform == "linux":
            # Imports and fallocate can be slow. All replicas must agree
            # on the same store even if the first caller times out.
            self._initializing = asyncio.create_task(self._initialize())
        if self._initializing is not None:
            await asyncio.shield(self._initializing)
        if self._closing:
            raise RuntimeError("Xavier cache is shutting down")
        if self._info is not None:
            config["hybrid_pages"] = self._info
        return config

    def _touch(self, keys):
        if self._arena is None:
            return super()._touch(keys)
        self._arena.ready_keys([int(key, 16) for key in keys])

    def contains(self, namespace, keys):
        if self._arena is None:
            return super().contains(namespace, keys)
        self._validate(namespace, keys)
        return [int(key, 16) in self._arena.ready for key in keys]

    def exists(self, namespace, keys):
        hits = self.contains(namespace, keys)
        return hits.index(False) if False in hits else len(keys)

    async def _begin(self, keys, write, marker=None):
        if self._closing:
            return None
        arena = self._arena
        ids = [int(key, 16) for key in keys]
        if not ids or len(ids) > arena.capacity:
            return None
        # Recover a lost reply or a dead process. Never expire a live copy by
        # elapsed time. An inaccessible /proc entry is not proof of completion.
        for ticket, (_, _, _, peer) in list(self._active.items()):
            if peer is not None and _alive(peer) is False:
                self._finish(ticket, False)

        if write:
            if not await arena.prepare_write(ids) or self._closing:
                return None
            # Do not evict a ready page if the writer left during growth.
            if marker is not None and not _alive(marker):
                return None

        ticket = uuid.uuid4().hex
        if write:
            self._order_waiting_prefixes()
            # Keep existing hits pinned too, or reserving a later missing key
            # can evict a hit in this very batch.
            present = [key for key in ids if key in arena.ready]
            arena.reserve(ticket, present)
            slots = arena.allocate(ids, ticket)
            arena.take_evicted()
            if None in slots:
                arena.release_writer(ticket)
                arena.release(ticket)
                return None
        else:
            # Refresh only after a successful copy, unless the RPC reader
            # defers refresh until it commits the complete prefix.
            if not arena.reserve(ticket, ids, refresh=False):
                self._counts["missed_pages"] += 1
                return None
            slots = arena.locate(ids)
        self._active[ticket] = (ids, slots, write, marker)
        return ticket, slots

    def _finish(self, ticket, success, *, refresh=True):
        arena = self._arena
        item = self._active.pop(ticket, None)
        if item is None:
            return False
        ids, slots, write, _ = item
        try:
            if not success:
                if write:
                    arena.abort(ids, slots)
                return False
            if write:
                self._counts["stored_pages"] += arena.commit(ids, slots)
            else:
                self._counts["read_pages"] += len(ids)
            # Keep the prefix head newer than its suffix, just as in the bytes store.
            if refresh:
                arena.ready_keys(ids[::-1])
            if write:
                self._order_waiting_prefixes()
            return True
        finally:
            arena.release(ticket)

    async def reserve_pages(self, namespace, nonce, keys, write, marker):
        self._validate(namespace, keys)
        if self._info is None or self._info["nonce"] != nonce:
            raise ValueError("Xavier shared page arena changed")
        if not _alive(marker):
            return False
        return await self._begin(keys, write, marker)

    def finish_pages(self, namespace, ticket, success):
        self._validate(namespace, [])
        return self._finish(ticket, success)

    async def _copy(self, keys, pages=None, *, refresh=True):
        from ..torch.gpu_transfer import finish_before_cancel

        write = pages is not None
        reserved = await self._begin(keys, write)
        if reserved is None:
            return [False] * len(keys) if write else []
        ticket, slots = reserved
        drained = asyncio.get_running_loop().create_future()
        self._copies.add(drained)

        def copy():
            data = self._arena.pages.numpy()
            if write:
                for slot, page in zip(slots, pages, strict=True):
                    if slot >= 0:
                        memoryview(data[slot])[:] = page
                return [True] * len(keys)
            return [data[slot].tobytes() for slot in slots]

        ok = False
        try:
            result = await finish_before_cancel(
                asyncio.create_task(asyncio.to_thread(copy))
            )
            ok = True
            return result
        finally:
            try:
                self._finish(ticket, ok, refresh=refresh)
            finally:
                self._copies.remove(drained)
                drained.set_result(None)

    async def get(self, namespace, keys, *, refresh=True):
        if self._arena is None:
            return super().get(namespace, keys, refresh=refresh)
        self._validate(namespace, keys)
        return await self._copy(keys, refresh=refresh)

    async def put(self, namespace, keys, pages, start=0):
        if self._arena is None:
            return super().put(namespace, keys, pages, start)
        self._validate_put(namespace, keys, pages, start)
        if start:
            raise ValueError("Hybrid offload requires complete page batches")
        return await self._copy(keys, pages)

    def flush_shared_cache(self) -> int:
        if (
            self._closing
            or self._active
            or self._copies
            or (self._initializing is not None and not self._initializing.done())
        ):
            raise RuntimeError("Xavier arena unavailable or busy")
        if self._arena is None:
            # Match get/put when shared memory allocation fell back to RPC.
            return super().flush_shared_cache()
        self._expire()
        if self._handoffs:
            raise RuntimeError("Xavier handoff in progress")
        count = self._arena.flush_idle()
        self._counts["evicted_pages"] += count
        return count

    def get_stats(self):
        stats = super().get_stats()
        if self._arena is not None:
            n = len(self._arena.ready)
            stats.update(
                pages=n,
                used_bytes=n * self._page_bytes,
                shared_memory=True,
                reserved_bytes=self._arena.reserved_slots * self._page_bytes,
                evicted_pages=self._arena.evictions,
                active_transfers=len(self._active),
            )
        return stats

    async def __pre_destroy__(self):
        self._closing = True
        if self._initializing is not None:
            await asyncio.shield(self._initializing)
        if self._copies:
            await asyncio.wait(tuple(self._copies))
        if self._arena is not None:
            # Other processes hold independent mappings. Closing our fd
            # prevents new attachments without invalidating a live copy.
            self._active.clear()
            await self._arena.close()
            self._arena = None
            self._info = None
