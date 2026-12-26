# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Local CUDA IPC caches and persistent xoscar NIXL transfer buffers."""

import asyncio
import logging
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Dict, Iterable

import torch
import xoscar as xo
from packaging.version import Version

from ...peer_fence import peer_read, peer_reads_fenced
from ...utils import release_on_peer_or_retain
from .request_transfer import (
    MAX_REQUEST_BLOCKS,
    MAX_REQUEST_BYTES,
    LayerRead,
    batch_reads,
    unpack_reads,
)
from .tiered_snapshot import TieredKVSnapshotStore

logger = logging.getLogger(__name__)


# Slab and prefix views of direct (P/D) handoff runtimes. Both roles use the
# same sizes, so a receiver's slab choice always exists on the sender.
DIRECT_SLAB_BYTES = 64 * 1024**2
DIRECT_SLAB_VIEWS = (1024**2, 4 * 1024**2, 8 * 1024**2, 16 * 1024**2, 32 * 1024**2)


async def gpu_peer(actor, rank):
    resolver = getattr(actor, "gpu_peer", None)
    if resolver is not None:
        return await resolver(rank)
    return await xo.actor_ref(
        address=actor._world_addresses[rank], uid=f"{actor.default_uid()}-{rank}"
    )


async def finish_before_cancel(task):
    """Keep ownership until completion, including after repeated cancellation."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        # Observe the result without replacing the caller's cancellation.
        if not task.cancelled():
            task.exception()
        raise


class GPUTransfer:
    def __init__(
        self,
        actor,
        caches: Dict[str, torch.Tensor],
        budget: int,
        *,
        slab_bytes: int | None = None,
    ):
        if Version(version("xoscar")) < Version("0.11.1"):
            raise RuntimeError("Xavier GPU transfer requires xoscar[nixl]>=0.11.1")
        if not actor.address.startswith("nixl://"):
            raise RuntimeError("Xavier GPU transfer requires a NIXL actor pool")
        if not caches or any(not cache.is_cuda for cache in caches.values()):
            raise ValueError("Xavier GPU transfer requires registered CUDA KV caches")
        devices = {cache.device for cache in caches.values()}
        if len(devices) != 1:
            raise ValueError("Xavier GPU transfer requires one CUDA device per replica")
        self.actor, self.caches = actor, caches
        self.device = next(iter(devices))
        sizes = [cache[0].numel() * cache.element_size() for cache in caches.values()]
        self.store = TieredKVSnapshotStore(
            actor._snapshot_store.capacity, budget, sum(sizes), self.device
        )
        # Fixed slabs avoid registration churn. Separate directions allow hybrids
        # to serve a peer while they themselves are waiting for incoming data.
        if slab_bytes is not None and slab_bytes < max(sizes):
            raise ValueError("Xavier transfer slab cannot fit one KV page")
        self.slab_bytes = (
            max(max(sizes), min(MAX_REQUEST_BYTES, sum(sizes) * MAX_REQUEST_BLOCKS))
            if slab_bytes is None
            else slab_bytes
        )
        self.send_buffer = torch.zeros(
            self.slab_bytes, dtype=torch.uint8, device=self.device
        )
        self.recv_buffer = torch.zeros_like(self.send_buffer)
        self.recv_ref = xo.buffer_ref(actor.address, self.recv_buffer)
        # Keep stable views for small warm-cache transfers. Reuse their buffer
        # identities, rather than creating and registering a slice per request.
        small_bytes = min(self.slab_bytes, 256 * 1024)
        self.send_buffers = {self.slab_bytes: self.send_buffer}
        self.recv_buffers = {self.slab_bytes: self.recv_buffer}
        self.recv_refs = {self.slab_bytes: self.recv_ref}
        if small_bytes < self.slab_bytes:
            self.send_buffers[small_bytes] = self.send_buffer[:small_bytes]
            self.recv_buffers[small_bytes] = self.recv_buffer[:small_bytes]
            self.recv_refs[small_bytes] = xo.buffer_ref(
                actor.address, self.recv_buffers[small_bytes]
            )
        self._small_slab_streak: Dict[int, int] = {}
        self.send_lock, self.recv_lock = asyncio.Lock(), asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()
        self.closing = False
        self.metrics = dict(
            gpu_batches=0,
            cpu_batches=0,
            wire_bytes=0,
            useful_bytes=0,
            load_calls=0,
            load_requests=0,
        )

    def add_slab_views(self, sizes: Iterable[int]) -> None:
        """Register persistent prefixes without allocating additional slabs."""
        for size in sizes:
            if 0 < size < self.slab_bytes and size not in self.recv_refs:
                self.send_buffers[size] = self.send_buffer[:size]
                self.recv_buffers[size] = self.recv_buffer[:size]
                self.recv_refs[size] = xo.buffer_ref(
                    self.actor.address, self.recv_buffers[size]
                )

    async def run(self, function, *args):
        if self.closing:
            raise RuntimeError("Xavier GPU transfer is shutting down")
        task = asyncio.create_task(function(*args))
        self.tasks.add(task)

        def completed(future):
            self.tasks.discard(future)
            if not future.cancelled():
                error = future.exception()
                if error is not None:
                    logger.warning(
                        "Xavier GPU transfer task failed",
                        exc_info=(type(error), error, error.__traceback__),
                    )

        task.add_done_callback(completed)
        return await finish_before_cancel(task)

    async def load_requests_with_leases(self, requests, leases):
        load_failed = False
        try:
            await self.load_requests(requests)
        except BaseException:
            load_failed = True
            raise
        finally:
            results = await asyncio.gather(
                *(
                    self.actor.release_remote_blocks_v1(lease, ranks)
                    for lease, ranks in leases
                    if lease
                ),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    if not load_failed:
                        raise result
                    logger.warning(
                        "Failed to release Xavier snapshot lease after load failure",
                        exc_info=(type(result), result, result.__traceback__),
                    )

    async def close(self):
        task = getattr(self, "_close_task", None)
        if task is None:
            self.closing = True
            task = self._close_task = asyncio.create_task(self._close())
        return await finish_before_cancel(task)

    async def _close(self):
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        try:
            await asyncio.to_thread(torch.cuda.synchronize, self.device)
            logger.info(
                "Xavier GPU cache stats: %s",
                dict(self.metrics, cache=self.store.stats()),
            )
        finally:
            self.recv_refs.clear()
            self.recv_buffers.clear()
            self.send_buffers.clear()
            self.recv_ref = None
            self.caches.clear()
            self.send_buffer = self.recv_buffer = None
            self.store._gpu_lru.clear()
            self.store._block_sizes.clear()
            self.store.blocks.clear()
            self.store.ready.clear()
            self.store.tiers.clear()
            self.store.logical_dtypes.clear()
            self.store.leases.clear()
            self.store.evicted.clear()
            self.store.counts.update(gpu=0, cpu=0)
            self._small_slab_streak.clear()

    async def stage(self, entries):
        if self.closing:
            raise RuntimeError("Xavier GPU transfer is shutting down")
        keys = {key for layers in entries for ids, _ in layers.values() for key in ids}
        failed = False
        copied = False
        last_reused_keys = None
        # These complete snapshots were copied on this call's stream. They may
        # be reused before our final fence, unlike unpublished work of a peer call.
        staged_keys: set[int] = set()
        try:
            for layers in entries:
                if self._can_stage_blocks(layers, staged_keys):
                    copied = self._stage_blocks(layers, staged_keys) or copied
                    last_reused_keys = None
                    continue
                for layer, (block_keys, ids) in layers.items():
                    # Unpublished layers may still be copying in another stage
                    # awaiting its fence; only published data can skip the copy.
                    if all(
                        key in self.store.ready
                        and layer in self.store.blocks.get(key, {})
                        for key in block_keys
                    ):
                        if block_keys != last_reused_keys:
                            for key in block_keys:
                                self.store.touch(key)
                        last_reused_keys = block_keys
                        continue
                    last_reused_keys = None
                    cache = self.caches[layer]
                    blocks = cache.index_select(
                        0, torch.tensor(ids, dtype=torch.long, device=cache.device)
                    )
                    self.store.stage(layer, block_keys, blocks)
                    copied = True
        except Exception:
            failed = True
            logger.warning(
                "Failed to stage Xavier GPU snapshots; skipping new snapshots",
                exc_info=True,
            )
        finally:
            # Fence only if this call copied or failed: even a failed gather
            # may have queued reads of EngineCore slots. Pure published reuse
            # needs no fence before returning ownership to EngineCore.
            try:
                if copied or failed:
                    await asyncio.to_thread(torch.cuda.synchronize, self.device)
            except BaseException:
                failed = True
                raise
            finally:
                if failed:
                    for key in keys:
                        if key in self.store.blocks and key not in self.store.ready:
                            self.store._drop(key)

    def _can_stage_blocks(self, layers, staged_keys):
        if not layers or set(layers) != set(self.caches):
            return False
        keys, ids = next(iter(layers.values()))
        return (
            bool(keys)
            and len(keys) == len(ids)
            and len(keys) == len(set(keys))
            and all(value == (keys, ids) for value in layers.values())
            and all(
                key not in self.store.blocks
                or (
                    (key in self.store.ready or key in staged_keys)
                    and self.caches.keys() <= self.store.blocks[key].keys()
                )
                for key in keys
            )
        )

    def _stage_blocks(self, layers, staged_keys):
        keys, ids = next(iter(layers.values()))
        count = max(
            1, min(MAX_REQUEST_BLOCKS, MAX_REQUEST_BYTES // self.store.block_bytes)
        )
        pending_keys, pending_ids = [], []
        copied = False

        def flush():
            nonlocal copied
            if not pending_keys:
                return
            index = torch.tensor(pending_ids, dtype=torch.long, device=self.device)
            values = {
                name: cache.index_select(0, index)
                for name, cache in self.caches.items()
            }
            self.store.stage_blocks(pending_keys, values)
            staged_keys.update(key for key in pending_keys if key in self.store.blocks)
            copied = True
            pending_keys.clear()
            pending_ids.clear()

        for key, source in zip(keys, ids):
            if key in self.store.ready or key in staged_keys:
                flush()
                # Admission of preceding blocks may have evicted this hit.
                if key in self.store.blocks and (
                    key in self.store.ready or key in staged_keys
                ):
                    self.store.touch(key)
                    continue
            pending_keys.append(key)
            pending_ids.append(source)
            if len(pending_keys) == count:
                flush()
        flush()
        return copied

    def locations(self, reads):
        result = {}
        for read in reads:
            for key in read.keys:
                if (
                    key not in self.store.ready
                    or read.layer not in self.store.blocks[key]
                ):
                    raise KeyError("Requested Xavier snapshot is not published")
                tensor = self.store.blocks[key][read.layer]
                if (
                    tensor.dtype != read.dtype
                    or tuple(tensor.shape) != read.block_shape
                ):
                    raise ValueError("Xavier source and destination KV layouts differ")
                result[key] = self.store.tiers[key]
        return result

    _slab_fence_failed = False

    @asynccontextmanager
    async def _fence_slab(self):
        """Keep the direction lock until even partially queued CUDA work drains."""
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            # Cancelling to_thread alone would unlock a still-active slab.
            fence = asyncio.create_task(
                asyncio.to_thread(torch.cuda.synchronize, self.device)
            )
            try:
                await finish_before_cancel(fence)
            except BaseException:
                if fence.cancelled() or fence.exception() is not None:
                    self._slab_fence_failed = True
                if not failed:
                    raise
                logger.warning("Xavier slab cleanup failed", exc_info=True)

    async def send(self, reads, remote_ref, slab_bytes):
        async with self.send_lock:
            if self._slab_fence_failed:
                raise RuntimeError("Xavier CUDA slab synchronization failed")
            if slab_bytes not in self.send_buffers:
                raise ValueError("Xavier peer transfer slab sizes differ")
            locations = self.locations(reads)
            if any(tier != "gpu" for tier in locations.values()):
                raise ValueError("GPU transfer requested for a CPU snapshot")
            size = sum(read.nbytes for read in reads)
            if size > slab_bytes:
                raise ValueError("Xavier GPU batch exceeds transfer slab")
            async with self._fence_slab():
                offset = 0
                for read in reads:
                    end = offset + read.nbytes
                    target = (
                        self.send_buffer[offset:end]
                        .view(read.dtype)
                        .reshape(len(read.keys), *read.block_shape)
                    )
                    torch.stack(
                        [self.store.blocks[key][read.layer] for key in read.keys],
                        out=target,
                    )
                    offset = end
            await xo.copy_to([self.send_buffers[slab_bytes]], [remote_ref])
            self.metrics["wire_bytes"] += slab_bytes
            self.metrics["useful_bytes"] += size

    def _select_slab_bytes(self, rank: int, size: int) -> int:
        candidate = min(n for n in self.recv_refs if n >= size)
        if candidate == self.slab_bytes:
            self._small_slab_streak.pop(rank, None)
            return candidate
        # xoscar caches only the latest registration on each peer channel.
        # Require consecutive small batches so full/small tails do not churn
        # registrations. Sustained small workloads still reuse the small view.
        streak = min(2, self._small_slab_streak.get(rank, 0) + 1)
        self._small_slab_streak[rank] = streak
        return candidate if streak == 2 else self.slab_bytes

    async def load(self, ranks):
        return await self.load_requests([ranks])

    async def load_requests(self, requests):
        # Index by destination, not hash: one cached block may feed multiple
        # requests' slots. Reject conflicting writes before any transfer starts.
        ranks = {}
        owners = {}
        request_bytes = {}
        for request in requests:
            for rank, layers in request.items():
                size = sum(
                    len(mapping)
                    * self.caches[name][0].numel()
                    * self.caches[name].element_size()
                    for name, mapping in layers.items()
                )
                request_bytes[rank] = max(request_bytes.get(rank, 0), size)
                for name, mapping in layers.items():
                    for key, destination in mapping.items():
                        target = (name, destination)
                        if target in owners:
                            if owners[target] != key:
                                raise ValueError("Conflicting Xavier KV destinations")
                            continue
                        owners[target] = key
                        ranks.setdefault(rank, {}).setdefault(name, {})[
                            destination
                        ] = key

        self.metrics["load_calls"] += 1
        self.metrics["load_requests"] += len(requests)
        indices: dict[tuple[int, ...], torch.Tensor] = {}
        try:
            await self._load_ranks(ranks, request_bytes, indices)
        finally:
            # A failed transfer's traceback can outlive the load and keep
            # all previous slabs' device indices alive.
            indices.clear()

    async def _load_ranks(
        self,
        ranks: dict[int, dict[str, dict[int, int]]],
        request_bytes: dict[int, int],
        indices: dict[tuple[int, ...], torch.Tensor],
    ) -> None:
        # All caches belong to one device. Only the ordered destinations
        # determine whether two layers can share an index.
        def destination_index(destinations: list[int]) -> torch.Tensor:
            key = tuple(destinations)
            index = indices.get(key)
            if index is None:
                # Constructing directly on CUDA synchronizes the index upload.
                index = torch.tensor(
                    key,
                    dtype=torch.long,
                    device="cpu",
                    pin_memory=self.device.type == "cuda",
                ).to(self.device, non_blocking=True)
                indices[key] = index
            return index

        async with self.recv_lock:
            if self._slab_fence_failed:
                raise RuntimeError("Xavier CUDA slab synchronization failed")
            for rank, layers in ranks.items():
                sender = await xo.actor_ref(
                    address=self.actor._world_addresses[rank],
                    uid=f"{self.actor.default_uid()}-{rank}",
                )
                reads = [
                    LayerRead(
                        name,
                        list(mapping.values()),
                        list(mapping),
                        tuple(self.caches[name].shape[1:]),
                        self.caches[name].dtype,
                    )
                    for name, mapping in layers.items()
                    if mapping
                ]
                locations = await sender.gpu_snapshot_locations_v1(reads)
                for tier in ("gpu", "cpu"):
                    selected = []
                    for read in reads:
                        pairs = [
                            (key, dest)
                            for key, dest in zip(read.keys, read.destinations)
                            if locations[key] == tier
                        ]
                        if pairs:
                            selected.append(
                                LayerRead(
                                    read.layer,
                                    [p[0] for p in pairs],
                                    [p[1] for p in pairs],
                                    read.block_shape,
                                    read.dtype,
                                )
                            )
                    # Combining small requests must not turn each transfer back
                    # into a padded full-slab copy. Large requests retain the
                    # original batch bound to avoid fragmenting cold prefills.
                    limit = self.slab_bytes
                    if tier == "gpu":
                        limit = min(
                            (n for n in self.recv_refs if n >= request_bytes[rank]),
                            default=self.slab_bytes,
                        )
                    for batch in batch_reads(selected, max_bytes=limit):
                        size = sum(read.nbytes for read in batch)
                        if tier == "gpu":
                            slab_bytes = self._select_slab_bytes(rank, size)
                            await sender.send_gpu_request_v1(
                                batch, self.recv_refs[slab_bytes], slab_bytes
                            )
                            payload = self.recv_buffer[:size]
                        else:
                            payload = await self.actor.read_request_blocks_v1(
                                rank, batch
                            )
                        async with self._fence_slab():
                            for read, blocks in unpack_reads(payload, batch):
                                cache = self.caches[read.layer]
                                cache[destination_index(read.destinations)] = blocks.to(
                                    cache.device, non_blocking=True
                                )
                            # Both producer's IPC ownership and receiver slab reuse
                            # require the cache writes to finish before acknowledging.
                        self.metrics[tier + "_batches"] += 1


class GPUTransferMixin:
    def map_gpu_shard_v1(
        self, shard, topology, descriptors, budget, direct_handoff, groups=None
    ):
        from .parallel_gpu import ParallelGPUTransfer

        runtime = getattr(self, "_gpu_transfer", None)
        if runtime is None:
            runtime = self._gpu_transfer = ParallelGPUTransfer(self, tuple(topology))
        if not isinstance(runtime, ParallelGPUTransfer) or runtime.topology != tuple(
            topology
        ):
            raise ValueError("Incompatible Xavier GPU topology")
        runtime.register(shard, descriptors, budget, direct_handoff, groups)

    def register_direct_groups_v1(self, ticket, request_id, groups):
        self._gpu_transfer.register_grouped(ticket, request_id, groups)

    def register_shared_prefix_groups_v1(self, ticket, groups):
        self._gpu_transfer.register_grouped(ticket, ticket, groups, shared=True)

    async def call_gpu_shard_v1(self, shard, topology, method, args):
        from .parallel_gpu import ParallelGPUTransfer

        runtime = getattr(self, "_gpu_transfer", None)
        if not isinstance(runtime, ParallelGPUTransfer):
            raise RuntimeError("Xavier GPU ranks have not registered")
        return await runtime.call(shard, topology, method, args)

    def map_gpu_caches_v1(self, descriptors, budget, direct_handoff=False):
        from torch.multiprocessing.reductions import rebuild_cuda_tensor

        if getattr(self, "_gpu_transfer", None) is not None:
            raise RuntimeError("Xavier GPU caches already registered")
        caches = {
            name: rebuild_cuda_tensor(*desc) for name, desc in descriptors.items()
        }
        if direct_handoff == "grouped":
            from .direct_handoff import DirectGPUTransfer

            # As the SGLang and cross-engine P/D actors do: one slab carries a
            # typical prompt's KV for this rank, so a handoff needs few copies.
            # Persistent prefix views keep small transfers from padding to the
            # slab without registering new buffers. Only grouped handoff uses
            # them; both of its roles size the slab alike.
            page = max(
                cache[0].numel() * cache.element_size() for cache in caches.values()
            )
            runtime = DirectGPUTransfer(
                self, caches, budget, slab_bytes=max(DIRECT_SLAB_BYTES, page)
            )
            runtime.add_slab_views(DIRECT_SLAB_VIEWS)
        elif direct_handoff:
            from .direct_handoff import DirectGPUTransfer

            # Single-group P/D keeps its slab sizes, so peers of different
            # releases agree on them during a staggered upgrade.
            runtime = DirectGPUTransfer(self, caches, budget)
        else:
            runtime = GPUTransfer(self, caches, budget)
        self._gpu_transfer = runtime
        self._snapshot_store = runtime.store

    async def stage_gpu_requests_v1(self, entries):
        runtime = self._gpu_transfer
        return await runtime.run(runtime.stage, entries)

    def gpu_snapshot_locations_v1(self, reads):
        return self._gpu_transfer.locations(reads)

    async def send_gpu_request_v1(self, reads, remote_ref, slab_bytes):
        runtime = self._gpu_transfer
        return await runtime.run(runtime.send, reads, remote_ref, slab_bytes)

    async def load_gpu_requests_v1(self, requests, leases):
        runtime = self._gpu_transfer
        # The actor loop advances independently of EngineCore. Keep both writes
        # and lease cleanup inside the protected task before returning readiness.
        return await runtime.run(runtime.load_requests_with_leases, requests, leases)

    async def close_gpu_caches_v1(self):
        shards = getattr(self, "_shard_gpu_transfer", None)
        if shards is not None:
            # TP replicas map their ranks' caches into the shard runtime.
            await shards.close()
        runtime = getattr(self, "_gpu_transfer", None)
        if runtime is not None:
            # Keep the closed runtime as a tombstone: close() reuses its task,
            # and map_gpu_caches_v1 must not re-register after shutdown/failure.
            await runtime.close()

    def register_direct_gpu_v1(self, ticket, request_id, blocks, hashes=None):
        self._gpu_transfer.register_direct(ticket, request_id, blocks, hashes)

    def claim_direct_gpu_v1(self, ticket):
        return self._gpu_transfer.claim_direct(ticket)

    def abandon_direct_gpu_v1(self, ticket):
        self._gpu_transfer.abandon_direct(ticket)

    async def claim_remote_direct_gpu_v1(self, rank, ticket):
        ref = await gpu_peer(self, rank)
        return await ref.claim_direct_gpu_v1(ticket)

    def release_direct_gpu_v1(self, ticket):
        self._gpu_transfer.release_direct(ticket)

    def poll_direct_gpu_v1(self):
        return self._gpu_transfer.poll_direct()

    async def send_direct_gpu_v1(self, ticket, reads, remote_ref, slab_bytes):
        if peer_reads_fenced(self):
            # The receiver treats the request as unavailable and recomputes.
            return False
        runtime = self._gpu_transfer
        with peer_read(self):
            return await runtime.run(
                runtime.send_direct, ticket, reads, remote_ref, slab_bytes
            )

    async def load_direct_gpu_v1(self, requests, tickets):
        runtime = self._gpu_transfer
        return await runtime.run(runtime.load_direct, requests, tickets)

    def register_shared_prefix_v1(self, ticket, blocks):
        self._gpu_transfer.register_direct(ticket, ticket, blocks, shared=True)

    async def revoke_shared_prefix_v1(self, ticket):
        runtime = getattr(self, "_gpu_transfer", None)
        if runtime is not None:
            await runtime.run(runtime.revoke_shared_prefix, ticket)

    async def load_shared_prefix_v1(self, ranks, ticket):
        runtime = self._gpu_transfer
        invalid = await runtime.run(runtime._load_direct, [ranks], [ticket])
        return not invalid

    async def release_remote_direct_gpu_v1(self, rank, ticket):
        async def release_once():
            ref = await gpu_peer(self, rank)
            await ref.release_direct_gpu_v1(ticket)

        if not await release_on_peer_or_retain(
            self, ("direct", ticket, rank), release_once
        ):
            # The owner's blocks went away together with the owner.
            logger.info(
                "Xavier direct lease %s on rank %s is gone with its owner",
                ticket,
                rank,
            )

    def reserve_direct_history_v1(self, lease, keys):
        runtime = getattr(self, "_gpu_transfer", None)
        return runtime.reserve_history(lease, keys) if runtime is not None else []

    def release_direct_history_v1(self, lease):
        runtime = getattr(self, "_gpu_transfer", None)
        if runtime is not None:
            runtime.release_history(lease)

    async def load_direct_history_v1(self, requests, leases):
        runtime = self._gpu_transfer
        return await runtime.run(runtime.load_history, requests, leases)
