# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Preserve the complete pages of a drained TRT-LLM Xavier replica."""

import asyncio
import hashlib
import logging
import threading
import time
import uuid

import torch

from ..xavier.backends.torch.replica import LMCacheReplicaActor
from ..xavier.backends.torch.storage import XavierCacheActor
from ..xavier.contract import KVBlockKey, KVCacheContract, build_block_key
from .xavier import shard_key

logger = logging.getLogger(__name__)

_RANK_EXPORT_TIMEOUT = 100
_RESERVATION_GRACE = 10
_KEY_BATCH = 4096


class TRTReplicaCacheActor(XavierCacheActor):
    """Use the same native tensor store for ordinary reads and retirement pins."""

    def begin_scale_in(self) -> str:
        self._expire_handoffs()
        lease = "scale-in-" + uuid.uuid4().hex
        self._handoffs[lease] = ([], time.monotonic() + 180, False)
        return lease

    def renew_scale_in(self, lease: str) -> bool:
        self._expire_handoffs()
        if not lease.startswith("scale-in-") or lease not in self._handoffs:
            return False
        self._handoffs[lease] = ([], time.monotonic() + 180, False)
        return True

    def release_scale_in(self, lease: str) -> None:
        if lease.startswith("scale-in-") and lease in self._handoffs:
            self.release_handoff(lease)

    def prepare_scale_in(self, namespace, keys, lease):
        """Pin hits and future inserts, including all earlier batches and ranks."""
        storage_keys = self._keys(namespace, keys, limit=4096)
        store = self._store
        assert store is not None
        if not self.renew_scale_in(lease):
            raise RuntimeError("Expired TRT-LLM Xavier handoff")
        if not store.can_stage(set(storage_keys)):
            raise RuntimeError("Xavier CPU capacity cannot hold the retiring replica")
        store.leases.setdefault(lease, set()).update(storage_keys)
        ready = set(store.ready_keys(storage_keys))
        return [key in ready for key in storage_keys]

    def put_scale_in(self, namespace, keys, pages, lease):
        # A timed-out upload may arrive after the Worker released the lease.
        if not self.renew_scale_in(lease):
            return False
        return all(self.put(namespace, keys, pages))

    def reserve_scale_in(self, namespace, keys, lease):
        storage_keys = self._keys(namespace, keys, limit=4096)
        assert self._store is not None
        return self.renew_scale_in(lease) and self._store.reserve(lease, storage_keys)


class TRTLMCacheActor(LMCacheReplicaActor):
    """Keep TRT's packed tensor pages and rank keys on the LMCache lease path."""

    def configure(self, contract: dict, storage_format: dict) -> str:
        # TRT records TP * PP in tensor_parallel_size. Check the aligned
        # staging budget before LMCache allocates L1 or opens the filesystem.
        ranks = storage_format.get("tensor_parallel_size", 1)
        if (
            ranks > 1
            and self._namespace is None
            and self._pools is None
            and storage_format.get("layout") == "layer_first"
        ):
            metadata = KVCacheContract.from_dict(contract)
            page_bytes = metadata.layer_nbytes * metadata.num_layers
            aligned = (page_bytes + 4095) // 4096 * 4096
            if page_bytes <= self.capacity_bytes < aligned * ranks:
                raise ValueError(
                    "LMCache cpu_bytes cannot stage one TRT-LLM rank group"
                )
        return super().configure(contract, storage_format)

    async def prepare_scale_in(self, namespace, keys, lease):
        from ..xavier.backends.lmcache import LMCacheSnapshotBackend

        if lease not in self._scale_in_leases:
            raise RuntimeError("Expired TRT-LLM Xavier handoff")
        storage_keys = self._keys(namespace, keys, limit=4096)
        assert isinstance(self._store, LMCacheSnapshotBackend)
        # The directory can outlive individual L2 files. Only skip pages
        # confirmed by the storage manager, including in-flight L1 writes.
        return await self._store.scale_in_presence(storage_keys)

    async def put_scale_in(self, namespace, keys, pages, lease, *, timeout: float):
        # LMCache can temporarily refuse staging while L1 drains to disk.
        # Keep only the rejected pages and fence late writes after rollback.
        deadline = time.monotonic() + timeout
        pending = list(zip(keys, pages, strict=True))
        if not pending:
            return lease in self._scale_in_leases
        while lease in self._scale_in_leases and time.monotonic() < deadline:
            batch_keys, batch_pages = zip(*pending)
            accepted = self.put(namespace, batch_keys, batch_pages)
            pending = [
                pair for pair, ok in zip(pending, accepted, strict=True) if not ok
            ]
            if not pending:
                return True
            await asyncio.sleep(min(0.05, deadline - time.monotonic()))
        return False


class PageTracker:
    """Follow TRT's per-request allocation and token deltas, including decode."""

    def __init__(self, contract):
        self.contract = contract
        self.requests: dict = {}

    def update(self, output, prefixes: dict[int, tuple[list[int], list[str]]]):
        allocated: list[int] = []
        complete: list[tuple[str, int]] = []
        size = self.contract.block_size
        for request in output.new_requests:
            self.requests[request.request_id] = ([], [], None)
        for request in (*output.new_requests, *output.cached_requests):
            # No partial reuse, chunking, beam search or speculative decoding.
            # The token delta is committed once this forward has completed.
            if request.cache_salt:
                raise ValueError("TRT-LLM Xavier cannot share salted cache entries")
            slots, tail, parent = self.requests[request.request_id]
            allocated.extend(request.new_block_ids)
            slots.extend(request.new_block_ids)
            tail.extend(request.new_tokens)
            # The first forward already has keys for every full prompt page.
            # Resume the same causal chain when decode completes the next page.
            if parent is None and (prefix := prefixes.get(request.request_id)):
                tokens, keys = prefix
                if tokens != tail:
                    raise ValueError("TRT-LLM prompt changed before Xavier forward")
                if keys:
                    if len(slots) < len(keys):
                        raise ValueError("TRT-LLM allocated too few prompt blocks")
                    end = len(keys) * size
                    complete.extend(zip(keys, slots))
                    parent = KVBlockKey(self.contract.fingerprint, end, keys[-1])
                    del tail[:end]
            end = len(tail) // size * size
            for offset in range(0, end, size):
                start = parent.prefix_tokens if parent else 0
                parent = build_block_key(
                    self.contract,
                    tail[offset : offset + size],
                    range(start, start + size),
                    parent,
                )
                complete.append((parent.digest, slots[start // size]))
            del tail[:end]
            self.requests[request.request_id] = slots, tail, parent
        return allocated, complete


async def _cancel_and_wait(tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class RankPages:
    """One bounded index per rank. Only the Worker-owned launch directory is shared."""

    def __init__(self, client, rank, pool):
        self.client = client
        self.rank = rank
        self.pool = pool
        self.pages: dict[int, str] = {}
        self.lock = threading.Lock()
        self.generation = 0
        path = client.config["scale_in_path"]
        client.scale_in_server = client.call(
            asyncio.start_unix_server(self._serve, path=f"{path}.{rank}")
        )

    def invalidate(self, slots):
        with self.lock:
            self.generation += 1
            for slot in slots:
                self.pages.pop(slot, None)

    def record(self, complete):
        with self.lock:
            self.generation += 1
            for key, slot in complete:
                self.pages[slot] = key

    async def _serve(self, reader, writer):
        try:
            lease = (await asyncio.wait_for(reader.readline(), 5)).strip().decode()
            proceed = asyncio.Event()

            async def wait_for_peers():
                writer.write(b"uploaded\n")
                await writer.drain()
                await proceed.wait()

            async def watch_model():
                # Keep watching for EOF during both upload and reservation.
                if await reader.read(1) == b"R":
                    proceed.set()
                    await reader.read(1)

            upload = asyncio.create_task(self.export(lease, wait_for_peers))
            disconnected = asyncio.create_task(watch_model())
            try:
                done, _ = await asyncio.wait(
                    (upload, disconnected),
                    timeout=_RANK_EXPORT_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                # Only ranks released by the upload barrier may use the
                # remaining handoff time for serialized LMCache reservations.
                if not done and proceed.is_set():
                    done, _ = await asyncio.wait(
                        (upload, disconnected),
                        timeout=_RESERVATION_GRACE,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                if disconnected in done:
                    return
                if not done:
                    raise asyncio.TimeoutError("TRT-LLM Xavier rank export timed out")
                digest = upload.result()
            finally:
                await _cancel_and_wait((upload, disconnected))
            writer.write(f"{self.rank} {digest}\n".encode())
            await writer.drain()
        except Exception as exc:
            logger.exception("TRT-LLM Xavier rank %d export failed", self.rank)
            writer.write(f"error {str(exc)[:512]}\n".encode())
        finally:
            writer.close()

    async def export(self, lease: str, wait_for_peers) -> str:
        deadline = time.monotonic() + _RANK_EXPORT_TIMEOUT
        client = self.client
        lmcache = client.config.get("read_timeout") is not None
        cache = await client.directory()
        with self.lock:
            generation = self.generation
            slots = {key: slot for slot, key in self.pages.items()}
        logical = sorted(slots)
        keys = [
            shard_key(key, self.rank, client.tensor_parallel_size) for key in logical
        ]
        page_bytes = self.pool[0].numel() * self.pool.element_size()
        batch = min(128, max(1, (32 << 20) // page_bytes))
        for start in range(0, len(keys) or 1, _KEY_BATCH):
            group = keys[start : start + _KEY_BATCH]
            hits = await cache.prepare_scale_in(client.namespace, group, lease)
            missing = [i for i in range(len(group)) if not hits[i]]
            for offset in range(0, len(missing), batch):
                indices = missing[offset : offset + batch]
                # A failed or timed out drain can resume scheduling. Never read
                # a slot after a new forward has taken ownership of it.
                with self.lock:
                    if self.generation != generation:
                        raise RuntimeError(
                            "TRT-LLM KV inventory changed during handoff"
                        )
                    pages = [
                        self.pool[slots[logical[start + i]]]
                        .view(torch.uint8)
                        .flatten()
                        .to("cpu", copy=True)
                        for i in indices
                    ]
                # Send a duration since the cache actor may run on another host.
                options = {"timeout": deadline - time.monotonic()} if lmcache else {}
                if not await cache.put_scale_in(
                    client.namespace,
                    [group[i] for i in indices],
                    pages,
                    lease,
                    **options,
                ):
                    raise RuntimeError("Incomplete TRT-LLM Xavier handoff")
        # LMCache may lock the entire L1 budget on behalf of one rank.
        # Leave it evictable until the last sibling finishes uploading.
        if client.tensor_parallel_size > 1 and lmcache:
            await wait_for_peers()
        for start in range(0, len(keys) or 1, _KEY_BATCH):
            group = keys[start : start + _KEY_BATCH]
            if not await cache.reserve_scale_in(client.namespace, group, lease):
                raise RuntimeError("Could not verify TRT-LLM Xavier pages")
        if self.generation != generation:
            raise RuntimeError("TRT-LLM KV inventory changed during handoff")
        return hashlib.sha256("".join(logical).encode()).hexdigest()


async def preserve(config: dict, lease: str) -> None:
    """The MPI ranks each own their GPU pool. Require identical logical inventories."""
    path = config["scale_in_path"]
    size = config.get("tensor_parallel_size", 1) * config.get(
        "pipeline_parallel_size", 1
    )

    uploaded: list[asyncio.StreamWriter] = []

    async def export(rank):
        reader, writer = await asyncio.open_unix_connection(f"{path}.{rank}")
        try:
            writer.write(f"{lease}\n".encode())
            await writer.drain()
            reply = await reader.readline()
            if reply == b"uploaded\n":
                uploaded.append(writer)
                if len(uploaded) == size:
                    for peer in uploaded:
                        peer.write(b"R")
                reply = await reader.readline()
            sender, _, message = reply.decode().strip().partition(" ")
            if sender != str(rank) or len(message) != 64:
                raise RuntimeError(
                    f"TRT-LLM Xavier handoff failed on rank {rank} ({message})"
                )
            return message
        finally:
            writer.close()

    # Observe replies in completion order so a slow peer cannot hide the
    # first failure behind the overall deadline. Closing its writer signals EOF.
    tasks = [asyncio.create_task(export(rank)) for rank in range(size)]
    digest = None
    try:
        timeout = _RANK_EXPORT_TIMEOUT + _RESERVATION_GRACE
        for reply in asyncio.as_completed(tasks, timeout=timeout):
            current = await reply
            if digest is not None and digest != current:
                raise RuntimeError("TRT-LLM Xavier ranks disagree on the KV inventory")
            digest = current
    finally:
        await _cancel_and_wait(tasks)
