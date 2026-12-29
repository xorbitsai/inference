# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import logging
import math
import mmap
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from queue import Queue
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, no_type_check

import numpy as np
import torch
import xoscar as xo

from ...sglang.gc_lifecycle import InitializationGCFreeze
from ...xavier.backends.torch.backend import SnapshotBackend
from ...xavier.backends.torch.request_transfer import PackedRead
from ...xavier.collective import CollectiveRank
from ...xavier.constants import DEFAULT_TRANSFER_ACTOR_UID
from ...xavier.peer_fence import (
    active_peer_reads,
    is_peer_lease,
    peer_lease_fenced,
    set_peer_fence,
)
from ...xavier.profiling import profile_stage
from ...xavier.utils import release_on_peer_or_retain
from .shard_restore import ShardRestore

try:
    from vllm.utils import TORCH_DTYPE_TO_NUMPY_DTYPE, Device
except Exception:  # pragma: no cover - vLLM 0.23+ no longer exposes v0 helpers.
    TORCH_DTYPE_TO_NUMPY_DTYPE = {
        torch.int8: np.int8,
        torch.uint8: np.uint8,
        torch.int32: np.int32,
        torch.int64: np.int64,
        torch.float16: np.float16,
        torch.float32: np.float32,
        torch.float64: np.float64,
    }
    Device = None  # type: ignore

if TYPE_CHECKING:
    from vllm.core.scheduler import Scheduler
    from vllm.worker.cache_engine import CacheEngine
else:
    Scheduler = Any  # type: ignore
    CacheEngine = Any  # type: ignore

logger = logging.getLogger(__name__)

# Gloo cannot transfer bfloat16 directly. Use float16 only as a 16-bit carrier:
# view() preserves every bit, including BF16 values outside the FP16 range.
# Never numerically convert these payloads or perform arithmetic on the carrier.
XAVIER_BF16_TRANSPORT_DTYPE = torch.float16
_RESTORE_RELEASE_GRACE = 60.0


class BufferTransferMixin:
    def __init__(self):
        self.num_buffer: int = 0  # type: ignore
        self.buffers: List[torch.Tensor] = []  # type: ignore
        self.buffer_queue: Optional[Queue] = None  # type: ignore
        self.transfer_block_num = 0
        self.num_attn_layers = 0

    def init_buffer(
        self, num_buffer: int, buffer_shape, buffer_dtype, buffer_device, pin_memory
    ):
        # (transfer_block_num, num_attn_layers, 2, *kv_cache_shape[2:])

        if buffer_dtype == torch.bfloat16:
            buffer_dtype = torch.float16

        self.num_buffer = num_buffer
        self.transfer_block_num = buffer_shape[0]
        self.num_attn_layers = buffer_shape[1]

        self.buffers = [
            torch.zeros(
                size=buffer_shape,
                dtype=buffer_dtype,
                device=buffer_device,
                pin_memory=pin_memory,
            )
            for _ in range(self.num_buffer)
        ]

        self.buffer_queue = Queue()
        for i in range(self.num_buffer):
            self.buffer_queue.put_nowait(i)
        logger.debug(
            f"Init buffer done. "
            f"transfer_block_num: {self.transfer_block_num}, "
            f"num_buffer: {self.num_buffer}, "
            f"buffer_dtype: {buffer_dtype}, "
            f"buffer_shape: {buffer_shape}"
        )

    @no_type_check
    def get_buffer_index(self) -> int:
        return self.buffer_queue.get()

    @no_type_check
    def free_buffer_index(self, index: int) -> None:
        self.buffer_queue.put_nowait(index)

    def get_swap_buffer(self, index: int, num_blocks: int) -> torch.Tensor:
        buf = self.buffers[index]
        buffer = buf[:num_blocks].view(
            self.num_attn_layers, 2, num_blocks, *buf.shape[3:]
        )
        return buffer

    @lru_cache(maxsize=None)
    def get_gloo_dtype(self, input_dtype: torch.dtype):
        from xoscar.collective.common import TypeMappingGloo

        return TypeMappingGloo[TORCH_DTYPE_TO_NUMPY_DTYPE[input_dtype]]


from ...xavier.backends.torch.gpu_transfer import GPUTransferMixin, finish_before_cancel
from ...xavier.backends.torch.shard_gpu_transfer import ShardGPUTransferMixin


async def _copy_snapshot_to_cpu(
    value: torch.Tensor,
    stream: Optional[torch.cuda.Stream],
    ready_event: Optional[torch.cuda.Event],
) -> torch.Tensor:
    def copy():
        # Allocation and pageable D2H can block the caller. Keep both off the
        # actor loop shared by streaming requests; no extra CPU memcpy is needed.
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if ready_event is not None:
                assert stream is not None
                stream.wait_event(ready_event)
            try:
                return value.to(device="cpu", non_blocking=False, copy=True)
            except BaseException:
                if stream is not None:
                    stream.synchronize()
                raise

    task = asyncio.create_task(asyncio.to_thread(copy))
    # A cancelled export must retain its GPU source until the copy thread exits.
    return await finish_before_cancel(task)


def _pin_thread(cpus) -> None:
    try:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cpus)
    except OSError:
        # Slower, not wrong. Raising here would break the thread pool.
        logger.debug("Cannot pin a Xavier pack thread", exc_info=True)


def _local_read_owners(actor) -> list:
    """Same-host receive buffers of an actor: the replica's and each TP shard's."""
    owner = getattr(actor, "_local_read_buffer_v1", None)
    shards = getattr(actor, "_local_read_shard_buffers_v1", None) or {}
    second = getattr(actor, "_local_prefetch_buffer_v1", None)
    foreground = getattr(actor, "_foreground_read_buffer_v1", None)
    return [slot for slot in (owner, second, foreground) if slot is not None] + list(
        shards.values()
    )


def _close_local_restore(actor, lease: str) -> Optional[asyncio.Task[None]]:
    timer = actor.__dict__.get("_restore_timers_v1", {}).pop(lease, None)
    if timer is not None:
        timer.cancel()
    actor._shard_releases_v1.pop(lease, None)
    restore = actor.__dict__.get("_local_restores_v1", {}).pop(lease, None)
    if restore is None:
        return None
    # The last release RPC can itself disconnect while a prefetch drains.
    closing = actor.__dict__.setdefault("_closing_restores_v1", set())
    task = asyncio.create_task(restore.close())
    closing.add(task)
    task.add_done_callback(closing.discard)
    return task


def _bound_local_restore(actor, lease: str) -> None:
    """Reap abandoned windows even if a worker never sends its release."""
    timers = actor.__dict__.setdefault("_restore_timers_v1", {})
    if lease not in timers:
        # The connector allows a storage timeout, then a 30s transfer.
        # Leave another 30s for delayed workers and cleanup RPCs.
        config = actor._cache_backend.get("config", {})
        timeout = config.get("read_timeout", 30.0) + _RESTORE_RELEASE_GRACE
        timers[lease] = asyncio.get_running_loop().call_later(
            timeout, _close_local_restore, actor, lease
        )


async def _release_lease_on_rank(actor, lease: str, rank: int, ref=None) -> bool:
    """Release ``lease`` on a peer rank; False if the peer is confirmed gone.

    The release is idempotent. Ambiguous transport errors are retried, and
    then retried in the background, so a reachable owner does not keep a pin.
    ``ref`` reuses an already resolved reference to the peer's actor.
    """

    async def release_once():
        peer = ref
        if peer is None:
            peer = await xo.actor_ref(
                address=actor._world_addresses[rank],
                uid=f"{TransferActor.default_uid()}-{rank}",
            )
        await peer.release_blocks_v1(lease)

    return await release_on_peer_or_retain(
        actor, ("snapshot", lease, rank), release_once
    )


class TransferActor(
    xo.StatelessActor,
    BufferTransferMixin,
    CollectiveRank,
    GPUTransferMixin,
    ShardGPUTransferMixin,
):
    @classmethod
    def default_uid(cls):
        return DEFAULT_TRANSFER_ACTOR_UID

    def __init__(
        self,
        rank: int,
        world_size: int,
        rank_address: str,
        store_address: str,
        store_port: int,
        world_addresses: List[str],
        freeze_initialization_gc: bool = False,
        cache_backend: Optional[dict] = None,
    ):
        super().__init__()
        CollectiveRank.__init__(
            self,
            rank,
            world_size,
            rank_address,
            store_address,
            store_port,
            world_addresses,
        )
        self._cache_engine: Optional[List[CacheEngine]] = None
        self._scheduler: Optional[List[Scheduler]] = None
        self._snapshot_store: Optional[SnapshotBackend] = None
        self._cache_backend = dict(cache_backend or {})
        self._snapshot_capacity: Optional[int] = None
        self._kv_schema_v1: Optional[Tuple[int, dict, str]] = None
        # TP workers each register the layers of their own shard. The replica
        # schema, and with it publication and reads, waits for every shard.
        self._kv_schema_shards_v1: Dict[int, Tuple[int, dict, str]] = {}
        self._kv_schema_num_shards_v1 = 1
        self._shard_releases_v1: Dict[str, Set[int]] = {}
        self._local_restores_v1: Dict[str, ShardRestore] = {}
        self._shard_reservations_v1: Dict[str, asyncio.Task[bool]] = {}
        self._read_locks_v1: Dict[int, asyncio.Lock] = {}
        self._schema_mismatch_warnings: Set[Tuple[str, str]] = set()
        self._layer_send_tasks_v1: Set[asyncio.Task[Any]] = set()
        self._snapshot_export_jobs_v1: Dict[str, asyncio.Task] = {}
        self._snapshot_export_lock_v1 = asyncio.Lock()
        self._snapshot_tracker_v1: Optional[Any] = None
        self._snapshot_export_sources_v1: Dict[
            str, List[Tuple[torch.Tensor, torch.cuda.Event]]
        ] = {}
        self._snapshot_gc_freeze = (
            InitializationGCFreeze() if freeze_initialization_gc else None
        )
        self._swap_stream = torch.cuda.Stream()

    async def __post_create__(self):
        if self._cache_backend.get("name") == "lmcache":
            from ...xavier.backends.lmcache import check_lmcache_available

            check_lmcache_available()
        self.init_rank()
        if self._snapshot_gc_freeze is not None:
            # Actor creation follows model loading and precedes serving. Freeze
            # once here; snapshots and request cycles allocated later still GC.
            self._snapshot_gc_freeze.start()

    def setup(
        self,
        cache_engine: List[CacheEngine],
        scheduler: List[Scheduler],
        num_buffer: int,
        buffer_shape,
        buffer_dtype,
        buffer_device,
        pin_memory: bool,
    ):
        self._cache_engine = cache_engine
        self._scheduler = scheduler
        self.init_buffer(
            num_buffer, buffer_shape, buffer_dtype, buffer_device, pin_memory
        )

    async def __pre_destroy__(self):
        # Cancelling gather would cancel allocation/receive tasks while their
        # native threads can still be using shared memory. Drain teardown once.
        self._local_reads_closing_v1 = True
        task = self.__dict__.get("_transfer_close_task_v1")
        if task is None:
            task = self._transfer_close_task_v1 = asyncio.create_task(
                TransferActor._close_transfer_v1(self)
            )
        await finish_before_cancel(task)

    async def _close_transfer_v1(self):
        try:
            for timer in self.__dict__.pop("_restore_timers_v1", {}).values():
                timer.cancel()
            reservations = getattr(self, "_shard_reservations_v1", None)
            if reservations:
                await asyncio.gather(*reservations.values(), return_exceptions=True)
            if getattr(self, "_local_read_tasks_v1", None):
                await asyncio.gather(*self._local_read_tasks_v1, return_exceptions=True)
            restores = self.__dict__.pop("_local_restores_v1", {})
            if restores:
                await asyncio.gather(
                    *(restore.close() for restore in restores.values())
                )
            if getattr(self, "_closing_restores_v1", None):
                await asyncio.gather(*self._closing_restores_v1)
            for read_buffer in _local_read_owners(self):
                read_buffer.close()
            self._local_read_buffer_v1 = None
            self._local_prefetch_buffer_v1 = None
            self._foreground_read_buffer_v1 = None
            self.__dict__.pop("_packed_receipts_v1", None)
            self.__dict__.pop("_local_read_shard_buffers_v1", None)
            executor = self.__dict__.pop("_shard_stage_pool_v1", None)
            if executor is not None:
                executor.shutdown(wait=True)
            for pool in self.__dict__.pop("_pack_write_pools_v1", {}).values():
                pool.shutdown(wait=True)
            for name in ("_shard_stage_readers_v1", "_shared_pack_writers_v1"):
                for attached in self.__dict__.pop(name, {}).values():
                    attached.close()
            if getattr(self, "_snapshot_export_jobs_v1", None):
                await asyncio.gather(
                    *self._snapshot_export_jobs_v1.values(), return_exceptions=True
                )
                self._snapshot_export_jobs_v1.clear()
            if getattr(self, "_snapshot_export_sources_v1", None):
                self._snapshot_export_sources_v1.clear()
            try:
                await self.close_gpu_caches_v1()
            except Exception:
                logger.warning(
                    "Failed to close Xavier GPU caches; continuing transfer cleanup",
                    exc_info=True,
                )
            for task in self._layer_send_tasks_v1:
                task.cancel()
            if self._layer_send_tasks_v1:
                await asyncio.gather(*self._layer_send_tasks_v1, return_exceptions=True)
            try:
                if self._snapshot_store is not None:
                    await self._snapshot_store.close()
            finally:
                self._context.closeConnections()
        finally:
            guard = getattr(self, "_snapshot_gc_freeze", None)
            if guard is not None:
                guard.close()

    def _get_cache_engine(self, virtual_engine: int) -> CacheEngine:
        return self._cache_engine[virtual_engine]  # type: ignore

    def configure_snapshots_v1(self, capacity: int):
        from ...xavier.backends.torch.backend import create_snapshot_backend

        if capacity <= 0:
            raise ValueError("Xavier snapshot capacity must be positive")
        self._snapshot_capacity = capacity
        backend = getattr(self, "_cache_backend", {})
        if backend.get("name") == "lmcache" and self._kv_schema_v1 is None:
            return  # Worker registration supplies the physical KV layout.
        if self._snapshot_store is None:
            self._snapshot_store = create_snapshot_backend(
                capacity,
                backend.get("name", "native"),
                backend.get("config"),
                namespace=backend.get("namespace", ""),
                schema=self._kv_schema_v1[1] if self._kv_schema_v1 else None,
            )

    def get_admission_groups_v1(self):
        shards = getattr(self, "_admission_groups_v1", {})
        size = getattr(self, "_kv_schema_num_shards_v1", 1)
        # The scheduler may register a merged schema in addition to the TP workers.
        required = range(size) if size > 1 else (None,)
        groups = {shards.get(i) for i in required}
        if self._kv_schema_v1 and len(groups) == 1:
            return next(iter(groups))
        return None

    def get_snapshot_block_size_v1(self) -> Optional[int]:
        """Use the registered layout, which can differ from cache_config."""
        return self._kv_schema_v1[0] if self._kv_schema_v1 else None

    def get_cache_backend_stats_v1(self):
        return self._snapshot_store.get_stats() if self._snapshot_store else {}

    def stage_layer_blocks_v1(self, request_id, layer_name, block_ids, blocks):
        logical_dtype = blocks.dtype
        if blocks.dtype == torch.bfloat16:
            blocks = blocks.view(XAVIER_BF16_TRANSPORT_DTYPE)
        self._snapshot_store.stage(
            layer_name,
            block_ids,
            blocks.detach().cpu().contiguous(),
            logical_dtype=logical_dtype,
        )
        logger.debug(
            "Stage Xavier V1 blocks: request=%s, rank=%s, layer=%s, blocks=%s",
            request_id,
            self._rank,
            layer_name,
            block_ids,
        )

    def ready_blocks_for_export_v1(self, keys: List[int]) -> List[int]:
        if self._snapshot_store is None:
            return []
        return self._snapshot_store.ready_keys(keys)

    def stage_layer_batches_v1(
        self,
        entries: List[Tuple[str, List[int], torch.Tensor]],
        metadata: List[Tuple[Tuple[int, ...], torch.dtype]],
    ) -> None:
        if len(entries) != len(metadata):
            raise ValueError("Xavier export metadata does not match payload")
        entries = [
            (name, keys, blocks.view(dtype).view(shape))
            for (name, keys, blocks), (shape, dtype) in zip(entries, metadata)
        ]
        store = self._snapshot_store
        if store is None:
            # The backend waits for the replica's complete schema. Snapshots
            # are optional: a later request stages these blocks again.
            logger.debug("Xavier snapshot store is not ready; skipping staging")
            return
        batch_keys = set(key for _, ids, _ in entries for key in ids)
        if store.can_stage(batch_keys):
            # All batch keys can stay resident across layers, even if staging
            # first needs to evict older unleased content.
            for name, ids, blocks in entries:
                TransferActor.stage_layer_blocks_v1(self, "batch", name, ids, blocks)
            return
        # Stage a complete block before moving to the next one. Layer-major
        # staging could evict every partial block when the batch exceeds the
        # available capacity (including capacity held by transfer leases).
        positions = [
            (name, dict(zip(keys, range(len(keys)))), blocks)
            for name, keys, blocks in entries
        ]
        ordered_keys = dict.fromkeys(
            key for _, indices, _ in positions for key in indices
        )
        for key in ordered_keys:
            for name, indices, blocks in positions:
                if key in indices:
                    i = indices[key]
                    TransferActor.stage_layer_blocks_v1(
                        self, "batch", name, [key], blocks[i : i + 1]
                    )

    async def stage_shard_blocks_v1(
        self, shard, stages, layer, row_bytes, check_keys, tracker_address, tracker_uid
    ):
        """Take one TP rank's rows from its worker's same-host buffers.

        ``stages`` lists ``(buffer metadata, lease, keys)`` with one row of
        ``row_bytes`` per key, stored as ``layer``. The reply names the staged
        and checked keys whose row is in the store afterwards. It is None when
        a buffer cannot be attached, and the worker then sends tensors instead.
        """
        from ...xavier.backends.torch.local_read import LocalReadBuffer
        from ...xavier.backends.torch.request_transfer import copy_host_rows
        from ...xavier.backends.torch.snapshot import KVSnapshotStore

        store = self._snapshot_store
        if store is None or self._kv_schema_v1 is None:
            return []  # Not ready: the worker stages again with a later request.
        readers = self.__dict__.setdefault("_shard_stage_readers_v1", {})
        copies = self.__dict__.setdefault("_shard_stage_copies_v1", set())
        copies.difference_update([copy for copy in copies if copy.done()])
        if not copies:
            # A worker replaces buffers it retired. Unmap those only while no
            # copy runs: one may still be reading a retired buffer, also after
            # the request that started it was cancelled.
            for stale in [t for t, r in readers.items() if not r.valid()]:
                readers.pop(stale).close()
        keys = list(check_keys)
        for metadata, lease, staged in stages:
            token = metadata["token"]
            reader = readers.get(token)
            if reader is None:
                reader = LocalReadBuffer.attach(metadata)
                if reader is None:
                    return None
                readers[token] = reader
            packed = reader.view(lease, len(staged) * row_bytes)
            # This actor shares its process with the model's request handling.
            # Copy the rows on one dedicated thread, each into storage of its
            # own, and leave only the bookkeeping to the event loop. The
            # worker reuses the buffer once this call returns. A torch clone
            # per row gave up the GIL twice per row and held long prefills'
            # stores to about 100 MB/s (see ``copy_host_rows``).
            copy = TransferActor._shard_stage_executor_v1(self).submit(
                copy_host_rows, packed, len(staged), row_bytes
            )
            copies.add(copy)
            rows = await asyncio.wrap_future(copy)
            try:
                # The copy is only valid if the worker held the lease all the
                # way through it. A worker that lost this request's reply may
                # have retired the buffer, or leased it to another request.
                reader.view(lease, len(staged) * row_bytes)
            except RuntimeError:
                logger.debug("Xavier shard staging lease changed; dropping its rows")
                continue
            if type(store).stage is KVSnapshotStore.stage:
                store.stage_owned(layer, staged, rows, torch.uint8)
            else:
                store.stage(layer, staged, torch.stack(rows), torch.uint8)
            keys.extend(staged)
        # Published blocks count as present even if a backend moved them out
        # of the resident set; asking also refreshes their recency.
        ready = set(store.ready_keys(keys))
        present = [
            key for key in keys if key in ready or layer in store.blocks.get(key, ())
        ]
        # Publication waits for every shard and stays off the worker's step:
        # the worker does not wait for this reply before it returns to vLLM.
        publish = getattr(store, "publish_async", None)
        if publish is not None:
            # Copy into the cache before taking the lock: a reservation waits
            # for the lock, and this copy can take seconds for a long prompt.
            schema = self._kv_schema_v1
            stored = await finish_before_cancel(
                asyncio.create_task(publish(keys, set(schema[1])))
            )
        async with self._snapshot_export_lock_v1:
            tracker = await xo.actor_ref(address=tracker_address, uid=tracker_uid)
            self._snapshot_tracker_v1 = tracker
            if publish is None:
                available, evicted = self.publish_blocks_v1(keys, ())
            else:
                evicted = store.take_evicted()
                available = store.ready_keys(stored)
            if evicted:
                await tracker.unregister_blocks(0, self._rank, evicted)
            if available:
                await tracker.register_snapshot_blocks(0, available, self._rank)
        return present

    def _shard_stage_executor_v1(self):
        executor = self.__dict__.get("_shard_stage_pool_v1")
        if executor is None:
            executor = self._shard_stage_pool_v1 = ThreadPoolExecutor(
                1, thread_name_prefix="xavier-shard-stage"
            )
        return executor

    def publish_blocks_v1(self, keys, layers):
        if getattr(self, "_kv_schema_num_shards_v1", 1) > 1:
            # One TP worker stages only its shard. A block becomes readable
            # once the layers of every shard are present.
            schema = self._kv_schema_v1
            layers = schema[1] if schema is not None else ()
        if self._snapshot_store is None:
            return [], []
        available = self._snapshot_store.publish(keys, set(layers))
        evicted = self._snapshot_store.take_evicted()
        return available, evicted

    async def refresh_snapshot_blocks_v1(
        self, keys, layers, tracker_address, tracker_uid
    ):
        # Refresh and background export must finish tracker publication before
        # either path can evict the other's snapshots.
        async with self._snapshot_export_lock_v1:
            tracker = await xo.actor_ref(address=tracker_address, uid=tracker_uid)
            self._snapshot_tracker_v1 = tracker
            available, evicted = self.publish_blocks_v1(keys, layers)
            removed = set(evicted) | (set(keys) - set(available))
            if removed:
                await tracker.unregister_blocks(0, self._rank, list(removed))
            await tracker.register_snapshot_blocks(0, available, self._rank)
            return available, evicted

    def configure_kv_schema_v1(
        self,
        block_size: int,
        layers: dict,
        cache_dtype: str,
        shard: Optional[int] = None,
        num_shards: int = 1,
        admission_groups: Optional[Tuple[int, ...]] = None,
    ):
        """Register a KV schema; True once the replica's schema is complete.

        A TP worker registers only its shard. Until every rank has, the
        replica has no schema: the snapshot backend may not exist yet, and
        workers must neither stage nor publish.
        """
        if admission_groups:
            self.__dict__.setdefault("_admission_groups_v1", {})[shard] = tuple(
                admission_groups
            )
        schema = (block_size, dict(layers), cache_dtype)
        if shard is not None and num_shards > 1:
            shards = self.__dict__.setdefault("_kv_schema_shards_v1", {})
            if shards.get(shard, schema) != schema or not 0 <= shard < num_shards:
                raise ValueError("Xavier registered KV schema changed")
            shards[shard] = schema
            self._kv_schema_num_shards_v1 = num_shards
            if len(shards) < num_shards:
                return self._kv_schema_v1 is not None
            merged: dict = {}
            for _, shard_layers, _ in shards.values():
                if merged.keys() & shard_layers.keys():
                    raise ValueError("Xavier TP shards registered overlapping layers")
                merged.update(shard_layers)
            if any(
                (size, dtype) != (block_size, cache_dtype)
                for size, _, dtype in shards.values()
            ):
                raise ValueError("Xavier TP shards registered different KV schemas")
            schema = (block_size, merged, cache_dtype)
        previous = self._kv_schema_v1
        if previous is not None and previous != schema:
            raise ValueError("Xavier registered KV schema changed")
        self._kv_schema_v1 = schema
        capacity = getattr(self, "_snapshot_capacity", None)
        if capacity is not None:
            self.configure_snapshots_v1(capacity)
        return True

    def register_snapshot_export_source_v1(self, source, metadata):
        from torch.multiprocessing.reductions import rebuild_cuda_tensor

        mapped = []
        for descriptor, handle in metadata:
            value = rebuild_cuda_tensor(*descriptor)
            ready = torch.cuda.Event.from_ipc_handle(value.device, handle)
            mapped.append((value, ready))
        sources = getattr(self, "_snapshot_export_sources_v1", None)
        if sources is None:
            sources = self._snapshot_export_sources_v1 = {}
        sources[source] = mapped

    async def close_snapshot_export_source_v1(self, source):
        if getattr(self, "_snapshot_export_jobs_v1", None):
            await asyncio.gather(
                *self._snapshot_export_jobs_v1.values(), return_exceptions=True
            )
        sources = getattr(self, "_snapshot_export_sources_v1", None)
        if sources is not None:
            sources.pop(source, None)

    def enqueue_snapshot_export_v1(self, ticket, batches, tracker_address, tracker_uid):
        """Own immutable GPU gathers before acknowledging the producer."""
        from torch.multiprocessing.reductions import rebuild_cuda_tensor

        sources = getattr(self, "_snapshot_export_sources_v1", {})
        if any(
            isinstance(descriptor, dict) and descriptor["gpu_export"] not in sources
            for _, descriptor, _ in batches
        ):
            return False  # Actor recovery requires fresh IPC refcounts.
        mapped = []
        for keys, descriptor, layers in batches:
            ready = None
            if isinstance(descriptor, dict):
                buffer, ready = sources[descriptor["gpu_export"]][descriptor["slot"]]
                shape = descriptor["shape"]
                value = buffer[: math.prod(shape)].view(shape)
            else:
                value = rebuild_cuda_tensor(*descriptor)
                # Legacy CUDA IPC reconstruction waits on the actor's current
                # stream. Carry that dependency to the background copy stream.
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(value.device))
            mapped.append((keys, value, layers, ready))
        batches = mapped

        async def export():
            available, evicted = set(), set()
            async with self._snapshot_export_lock_v1:
                tracker = await xo.actor_ref(address=tracker_address, uid=tracker_uid)
                self._snapshot_tracker_v1 = tracker
                for keys, value, layers, ready_event in batches:
                    host = await _copy_snapshot_to_cpu(
                        value, self._swap_stream, ready_event
                    )
                    self._snapshot_store.stage_packed_blocks(
                        keys, host, layers, retain_storage=True
                    )
                    ready, removed = self.publish_blocks_v1(
                        keys, {layer[0] for layer in layers}
                    )
                    if removed:
                        await tracker.unregister_blocks(0, self._rank, removed)
                    await tracker.register_snapshot_blocks(0, ready, self._rank)
                    available.difference_update(removed)
                    available.update(ready)
                    evicted.update(removed)
                    evicted.difference_update(ready)
            return list(available), list(evicted)

        self._snapshot_export_jobs_v1[ticket] = asyncio.create_task(export())

    async def poll_snapshot_exports_v1(self, tickets, *, wait=False):
        tasks = {
            ticket: self._snapshot_export_jobs_v1.get(ticket) for ticket in tickets
        }
        if wait:
            await asyncio.gather(
                *(task for task in tasks.values() if task is not None),
                return_exceptions=True,
            )
        results = {}
        for ticket, task in tasks.items():
            if task is None:
                results[ticket] = (None, "Unknown snapshot export ticket")
            elif task.done():
                self._snapshot_export_jobs_v1.pop(ticket)
                try:
                    results[ticket] = task.result()
                except BaseException as error:
                    results[ticket] = (None, repr(error))
        return results

    def fence_peer_leases_v1(self, seconds: float, owner: Optional[str] = None) -> int:
        """Refuse peer reads for ``seconds`` and count those still in progress.

        A replica that is about to be removed fences its KV cache so that
        peers recompute instead of reading from it. The count covers snapshot
        leases that peers hold and GPU sends that are still copying.
        ``seconds <= 0`` lifts the fence if ``owner`` still owns it.
        """
        set_peer_fence(self, seconds, owner)
        store = self._snapshot_store
        leases = (
            0
            if store is None
            else sum(1 for lease in store.leases if is_peer_lease(self, lease))
        )
        return leases + active_peer_reads(self)

    def reserve_blocks_v1(self, lease, keys, expected_schema):
        if peer_lease_fenced(self, lease):
            return False
        schema = self._kv_schema_v1
        if not schema or not schema[1]:
            logger.debug(
                "Xavier KV schema is not registered; treating reservation as a miss"
            )
            return False
        if schema != expected_schema:
            peer = lease.partition(":")[0]
            fields = []
            if schema[0] != expected_schema[0]:
                fields.append("block_size")
            if schema[2] != expected_schema[2]:
                fields.append("cache_dtype")
            if schema[1].keys() != expected_schema[1].keys():
                fields.append("layer set")
            for layer in schema[1].keys() & expected_schema[1].keys():
                for index, field in enumerate(("shape", "dtype")):
                    if schema[1][layer][index] != expected_schema[1][layer][index]:
                        fields.append(field)
            for field in set(fields):
                warning = (peer, field)
                if warning not in self._schema_mismatch_warnings:
                    self._schema_mismatch_warnings.add(warning)
                    logger.warning(
                        "Xavier KV schema mismatch with peer %s: %s; recomputing locally",
                        peer,
                        field,
                    )
            return False
        return self._snapshot_store is not None and self._snapshot_store.reserve(
            lease, keys
        )

    async def prefetch_and_reserve_blocks_v1(self, lease, keys, expected_schema):
        if (
            self._kv_schema_v1 != expected_schema
            or self._snapshot_store is None
            or peer_lease_fenced(self, lease)
        ):
            return False
        # A release can arrive while the prefetch is in progress, for example
        # when the consumer lost this call's reply and rolled back. It must
        # also cancel the pin that the prefetch would install afterwards.
        pending = self.__dict__.setdefault("_pending_reservations_v1", {})
        cancelled = self.__dict__.setdefault("_cancelled_reservations_v1", set())
        pending[lease] = pending.get(lease, 0) + 1
        try:
            prefetched = await self._snapshot_store.prefetch(keys)
        finally:
            released = lease in cancelled
            pending[lease] -= 1
            if not pending[lease]:
                del pending[lease]
                cancelled.discard(lease)
        # Pin immediately after prefetch, before any directory RPC can yield to
        # another export or reader. Disk candidates that disappeared must also
        # leave the tracker, even if this replica receives no more writes.
        reserved = (
            prefetched
            and not released
            and self.reserve_blocks_v1(lease, keys, expected_schema)
        )
        if prefetched and not reserved:
            # Rollback or a peer fence may have won while storage was reading.
            # Return unclaimed L1 pages before yielding to the tracker.
            discard = getattr(self._snapshot_store, "discard_unleased_borrows", None)
            if discard is not None:
                discard(keys)
        tracker = getattr(self, "_snapshot_tracker_v1", None)
        if tracker is not None:
            async with self._snapshot_export_lock_v1:
                evicted = self._snapshot_store.take_evicted()
                if evicted:
                    await tracker.unregister_blocks(0, self._rank, evicted)
        return reserved

    def release_blocks_v1(self, lease):
        if lease in self.__dict__.get("_pending_reservations_v1", {}):
            self._cancelled_reservations_v1.add(lease)
        if self._snapshot_store is not None:
            self._snapshot_store.release(lease)

    def release_consumer_leases_v1(self, rank):
        pending = self.__dict__.get("_pending_reservations_v1")
        if pending:
            self._cancelled_reservations_v1.update(
                lease for lease in pending if lease.startswith(f"{rank}:")
            )
        if self._snapshot_store is not None:
            self._snapshot_store.release_consumer(rank)

    async def reserve_snapshot_load_v1(self, lease, transfers):
        """Return reservation success and eligibility for same-host restore."""
        from ...xavier.transport import get_transport_host

        # A rank can disappear between lookup and reservation. Let the
        # existing reservation path handle stale ranks and roll back leases.
        if not await self.reserve_remote_blocks_v1(lease, transfers):
            return False, False
        try:
            host = get_transport_host(self._rank_address)
            local = bool(host) and all(
                get_transport_host(self._world_addresses[rank]) == host
                for rank in transfers
            )
        except (LookupError, TypeError, ValueError):
            # Unknown placement must not lose an already acquired lease.
            local = False
        return True, local

    async def reserve_remote_blocks_v1(self, lease, transfers):
        local_rank = getattr(self, "_rank", None)
        schema = self._kv_schema_v1
        if not schema or not schema[1]:
            logger.debug(
                "Xavier consumer KV schema is not registered; recomputing locally"
            )
            return False
        # Ranks whose reservation may have reached the owner, even if its
        # reply was lost.
        attempted = []
        success = False
        try:
            for rank, mapping in transfers.items():
                if rank == local_rank:
                    if not await self.prefetch_and_reserve_blocks_v1(
                        lease, list(mapping), schema
                    ):
                        return False
                    continue
                ref = await xo.actor_ref(
                    address=self._world_addresses[rank],
                    uid=f"{TransferActor.default_uid()}-{rank}",
                )
                attempted.append((rank, ref))
                if getattr(self, "_cache_backend", {}).get("name") == "lmcache":
                    reserved = await ref.prefetch_and_reserve_blocks_v1(
                        lease, list(mapping), schema
                    )
                else:
                    reserved = await ref.reserve_blocks_v1(lease, list(mapping), schema)
                if not reserved:
                    return False
            success = True
            return True
        except Exception:
            logger.debug(
                "Snapshot reservation failed; recomputing locally", exc_info=True
            )
            return False
        finally:
            if not success:
                if local_rank in transfers:
                    self.release_blocks_v1(lease)
                results = await asyncio.gather(
                    *(
                        _release_lease_on_rank(self, lease, rank, ref)
                        for rank, ref in attempted
                    ),
                    return_exceptions=True,
                )
                for (rank, _), result in zip(attempted, results):
                    if isinstance(result, BaseException):
                        logger.warning(
                            "Failed to roll back Xavier snapshot lease %s on rank %s",
                            lease,
                            rank,
                            exc_info=(type(result), result, result.__traceback__),
                        )

    async def reserve_local_shard_window_v1(
        self, lease: str, shard: int, start: int, keys: Optional[List[int]]
    ) -> int:
        """Read a single replica's own TP/PP snapshots, once for all workers."""
        if getattr(self, "_local_reads_closing_v1", False):
            return 0
        restore = self._local_restores_v1.get(lease)
        if restore is None:
            from ...xavier.backends.lmcache import LMCacheSnapshotBackend

            schema = self._kv_schema_v1
            store = self._snapshot_store
            if (
                start != 0
                or not keys
                or lease in self._shard_releases_v1
                or not schema
                or not isinstance(store, LMCacheSnapshotBackend)
            ):
                return 0

            async def reserve(child: str, batch: List[int]) -> bool:
                return await self.prefetch_and_reserve_blocks_v1(child, batch, schema)

            restore = self._local_restores_v1[lease] = ShardRestore(
                lease,
                keys,
                self._kv_schema_num_shards_v1,
                store.shard_read_window(len(keys)),
                reserve,
                self.release_blocks_v1,
                lookahead=store.capacity > 1,
            )
            _bound_local_restore(self, lease)
        elif start == 0 and keys != restore.keys:
            # Workers must agree on both the accepted keys and their order.
            return 0
        return await restore.acquire(shard, start)

    async def reserve_remote_shards_v1(self, lease, transfers) -> bool:
        # Every destination rank needs this reservation, but LMCache should
        # fetch the source pages only once for the whole replica.
        task = self._shard_reservations_v1.get(lease)
        if task is None:
            task = asyncio.create_task(self.reserve_remote_blocks_v1(lease, transfers))
            self._shard_reservations_v1[lease] = task
        return await asyncio.shield(task)

    async def release_remote_blocks_v1(
        self, lease, transfers, shard: Optional[int] = None, num_shards: int = 1
    ):
        local_rank = getattr(self, "_rank", None)
        pending = self.__dict__.setdefault("_shard_releases_v1", {})
        restores = self.__dict__.get("_local_restores_v1", {})
        restore = restores.get(lease)
        if restore is not None:
            restore.worker_left()
        if shard is not None and num_shards > 1:
            # Other TP workers of this replica may still be reading the lease.
            released = pending.setdefault(lease, set())
            released.add(shard)
            if len(released) < num_shards:
                # A failed worker can release before its peers reserve, or
                # after their restore expired. Bound that partial record too.
                if (
                    restore is None
                    and not getattr(self, "_local_reads_closing_v1", False)
                    and transfers.keys() == {local_rank}
                    and getattr(self, "_cache_backend", {}).get("name") == "lmcache"
                    and lease not in self.__dict__.get("_shard_reservations_v1", {})
                ):
                    _bound_local_restore(self, lease)
                return
        cleanup = _close_local_restore(self, lease)
        if cleanup is not None:
            await asyncio.shield(cleanup)
            return
        task = self.__dict__.get("_shard_reservations_v1", {}).pop(lease, None)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

        async def release(rank) -> bool:
            if rank == local_rank:
                self.release_blocks_v1(lease)
                return True
            return await _release_lease_on_rank(self, lease, rank)

        results = await asyncio.gather(
            *(release(rank) for rank in transfers), return_exceptions=True
        )
        error = None
        for rank, result in zip(transfers, results):
            if result is False:
                # The owner's blocks went away together with the owner.
                logger.info(
                    "Xavier snapshot lease %s on rank %s is gone with its owner",
                    lease,
                    rank,
                )
                continue
            if not isinstance(result, BaseException):
                continue
            logger.warning(
                "Failed to release Xavier snapshot lease %s on rank %s",
                lease,
                rank,
                exc_info=(type(result), result, result.__traceback__),
            )
            error = error or result
        if error is not None:
            raise error

    def _get_staged_layer_blocks_v1(self, layer_name, remote_block_ids):
        return self._snapshot_store.read(layer_name, remote_block_ids)

    def has_layer_blocks_v1(self, layer_name, remote_block_ids, expected_dtype):
        return self._snapshot_store is not None and self._snapshot_store.has_layer(
            layer_name, remote_block_ids, expected_dtype
        )

    def do_send_layer_blocks_v1(
        self, to_rank: int, layer_name: str, remote_block_ids: List[int]
    ):
        from xoscar.collective import xoscar_pygloo as xp

        sendbuf = self._get_staged_layer_blocks_v1(layer_name, remote_block_ids)
        assert sendbuf.is_contiguous()
        sendptr = sendbuf.numpy().ctypes.data
        data_size = sendbuf.numel()
        datatype = self.get_gloo_dtype(sendbuf.dtype)
        logger.debug(
            "Send Xavier V1 blocks: rank=%s, to_rank=%s, layer=%s, blocks=%s, "
            "shape=%s, dtype=%s",
            self._rank,
            to_rank,
            layer_name,
            remote_block_ids,
            tuple(sendbuf.shape),
            sendbuf.dtype,
        )
        xp.send(self._context, sendptr, data_size, datatype, to_rank)
        logger.debug(
            "Send Xavier V1 blocks done: rank=%s, to_rank=%s, layer=%s, " "blocks=%s",
            self._rank,
            to_rank,
            layer_name,
            remote_block_ids,
        )

    async def start_send_layer_blocks_v1(
        self, to_rank: int, layer_name: str, remote_block_ids: List[int]
    ) -> None:
        task = asyncio.create_task(
            asyncio.to_thread(
                self.do_send_layer_blocks_v1,
                to_rank,
                layer_name,
                remote_block_ids,
            )
        )
        self._layer_send_tasks_v1.add(task)

        def _on_done(fut):
            self._layer_send_tasks_v1.discard(fut)
            try:
                fut.result()
            except asyncio.CancelledError:
                logger.debug(
                    "Send Xavier V1 blocks cancelled: rank=%s, to_rank=%s, "
                    "layer=%s, blocks=%s",
                    self._rank,
                    to_rank,
                    layer_name,
                    remote_block_ids,
                )
            except Exception:
                logger.exception(
                    "Send Xavier V1 blocks failed: rank=%s, to_rank=%s, "
                    "layer=%s, blocks=%s",
                    self._rank,
                    to_rank,
                    layer_name,
                    remote_block_ids,
                )

        task.add_done_callback(_on_done)
        logger.debug(
            "Scheduled Xavier V1 block send: rank=%s, to_rank=%s, layer=%s, "
            "blocks=%s",
            self._rank,
            to_rank,
            layer_name,
            remote_block_ids,
        )

    def do_recv_layer_blocks_v1(
        self,
        from_rank: int,
        recv_shape: Tuple[int, ...],
        recv_dtype: torch.dtype,
    ) -> torch.Tensor:
        from xoscar.collective import xoscar_pygloo as xp

        if recv_dtype == torch.bfloat16:
            recv_dtype = XAVIER_BF16_TRANSPORT_DTYPE
        recvbuf = torch.empty(size=recv_shape, dtype=recv_dtype, device="cpu")
        assert recvbuf.is_contiguous()
        recvptr = recvbuf.numpy().ctypes.data
        data_size = recvbuf.numel()
        datatype = self.get_gloo_dtype(recvbuf.dtype)
        logger.debug(
            "Recv Xavier V1 blocks: rank=%s, from_rank=%s, shape=%s, dtype=%s",
            self._rank,
            from_rank,
            recv_shape,
            recvbuf.dtype,
        )
        with profile_stage(
            "gloo_receive",
            rank=self._rank,
            nbytes=recvbuf.numel() * recvbuf.element_size(),
        ):
            xp.recv(self._context, recvptr, data_size, datatype, from_rank)
        logger.debug(
            "Recv Xavier V1 blocks done: rank=%s, from_rank=%s, shape=%s, " "dtype=%s",
            self._rank,
            from_rank,
            recv_shape,
            recvbuf.dtype,
        )
        return recvbuf

    async def read_layer_blocks_v1(
        self,
        from_rank: int,
        layer_name: str,
        src_to_dst: Dict[int, int],
        recv_shape: Tuple[int, ...],
        recv_dtype: torch.dtype,
    ) -> torch.Tensor:
        remote_block_ids = list(src_to_dst.keys())
        with profile_stage(
            "actor_control", layer=layer_name, blocks=len(src_to_dst), rank=self._rank
        ):
            from_address = self._world_addresses[from_rank]
            sender_ref = await xo.actor_ref(
                address=from_address, uid=f"{TransferActor.default_uid()}-{from_rank}"
            )
            if not await sender_ref.has_layer_blocks_v1(
                layer_name, remote_block_ids, recv_dtype
            ):
                raise KeyError(
                    "No staged Xavier V1 blocks on rank "
                    f"{from_rank}: layer={layer_name!r}, blocks={remote_block_ids}"
                )
            await sender_ref.start_send_layer_blocks_v1(
                self._rank, layer_name, remote_block_ids
            )
        with profile_stage("actor_receive", layer=layer_name, rank=self._rank):
            recvbuf = await asyncio.to_thread(
                self.do_recv_layer_blocks_v1, from_rank, recv_shape, recv_dtype
            )
        return recvbuf

    async def start_send_request_blocks_v1(self, to_rank, reads):
        from xoscar.collective import xoscar_pygloo as xp

        from ...xavier.backends.torch.request_transfer import pack_reads

        # Validate and retain the complete payload before acknowledging the send.
        payload = pack_reads(self._snapshot_store, reads)
        logger.debug(
            "Xavier V1 send snapshots: rank=%s, to_rank=%s, layers=%s, blocks=%s, "
            "bytes=%s",
            getattr(self, "_rank", None),
            to_rank,
            len(reads),
            sum(len(read.keys) for read in reads),
            payload.numel(),
        )

        def send():
            # The thread owns payload even if its asyncio wrapper is cancelled.
            xp.send(
                self._context,
                payload.numpy().ctypes.data,
                payload.numel(),
                self.get_gloo_dtype(torch.uint8),
                to_rank,
            )

        task = asyncio.create_task(asyncio.to_thread(send))
        self._layer_send_tasks_v1.add(task)

        def completed(future):
            self._layer_send_tasks_v1.discard(future)
            if not future.cancelled() and future.exception() is not None:
                logger.error(
                    "Xavier cross-layer send failed", exc_info=future.exception()
                )

        task.add_done_callback(completed)

    async def pack_snapshot_rows_v1(self, to_rank, metadata, lease, keys, layout):
        # Pass plain arguments over the peer RPC so legacy actors can
        # deserialize the call and report the unsupported method.
        return await TransferActor.pack_request_blocks_shared_v1(
            self, to_rank, metadata, lease, [PackedRead(keys, layout)]
        )

    async def pack_request_blocks_shared_v1(self, to_rank, metadata, lease, reads):
        """Fill a same-host peer's leased receive buffer without Gloo.

        False means no bytes were written. A packed read falls back to
        individual layers, which can also be received over Gloo.
        """
        from ...xavier.backends.torch.local_read import LocalReadBuffer

        writers = self.__dict__.setdefault("_shared_pack_writers_v1", {})
        token = metadata["token"]
        nbytes = sum(read.nbytes for read in reads)
        # Only idle mappings belong to the cache. A concurrent shutdown
        # or a replacement token must not unmap a native writer's target.
        writer = writers.pop(token, None)
        if writer is None or not writer.valid():
            if writer is not None:
                writer.close()
            for old_token, idle in list(writers.items()):
                if not idle.valid():
                    writers.pop(old_token).close()
            writer = LocalReadBuffer.attach(metadata, writable=True)
            if writer is None:
                return False
        logger.debug(
            "Xavier V1 send snapshots: rank=%s, to_rank=%s, layers=%s, blocks=%s, "
            "bytes=%s",
            getattr(self, "_rank", None),
            to_rank,
            len(reads),
            sum(len(read.keys) for read in reads),
            nbytes,
        )
        try:
            return await TransferActor._write_request_blocks_v1(
                self, reads, writer.view(lease, nbytes), to_rank
            )
        finally:
            if (
                self.__dict__.get("_shared_pack_writers_v1") is writers
                and token not in writers
            ):
                writers[token] = writer
            else:
                writer.close()

    async def _write_request_blocks_v1(self, reads, target, to_rank) -> bool:
        from ...xavier.backends.torch.gpu_transfer import finish_before_cancel
        from ...xavier.backends.torch.request_transfer import (
            collect_reads,
            pack_reads,
            write_reads,
        )

        if getattr(self, "_local_reads_closing_v1", False):
            raise RuntimeError("Xavier receive buffers are shutting down")
        # Resolve and hold the source on the actor loop. Distinct destination
        # buffers can then be filled in parallel without delaying actor RPCs.
        nbytes = target.numel()
        with profile_stage("shared_pack_collect", to_rank=to_rank, nbytes=nbytes):
            if isinstance(reads[0], PackedRead):
                read = reads[0]
                borrow = getattr(self._snapshot_store, "packed_rows", None)
                rows = borrow(read.keys, read.layout) if borrow else None
                if rows is None:
                    return False
                sources = [rows]
            else:
                sources = collect_reads(self._snapshot_store, reads)
            payload = (
                None if sources is not None else pack_reads(self._snapshot_store, reads)
            )

        def write():
            if payload is None:
                write_reads(sources, reads, target)
            else:
                target.copy_(payload)

        # The thread keeps writing after a cancellation: do not return, and let
        # the peer reuse its buffer, before the copy has finished.
        hold = getattr(self._snapshot_store, "hold_pack_sources", None)
        with (
            profile_stage("shared_pack_write", to_rank=to_rank, nbytes=nbytes),
            hold(reads) if hold is not None else nullcontext(),
        ):
            # An ordinary RPC can bypass the shared receive buffer. Shutdown
            # must also drain these copies before releasing borrowed L1 pages.
            tasks = self.__dict__.setdefault("_local_read_tasks_v1", set())
            task = TransferActor._start_pack_write_v1(self, write)
            tasks.add(task)
            try:
                await finish_before_cancel(task)
            finally:
                tasks.discard(task)
        return True

    def _start_pack_write_v1(self, write):
        """Run a pack copy, next to its source memory if the store knows where."""
        read_cpus = getattr(self._snapshot_store, "read_cpus", None)
        cpus = read_cpus() if read_cpus is not None else None
        if not cpus:
            return asyncio.create_task(asyncio.to_thread(write))
        return TransferActor._run_pack_job_v1(self, cpus, write)

    def _run_pack_job_v1(self, cpus, job):
        # Pin threads of our own: those of the default executor are shared.
        pools = self.__dict__.setdefault("_pack_write_pools_v1", {})
        pool = pools.get(cpus)
        if pool is None:
            pool = pools[cpus] = ThreadPoolExecutor(
                max_workers=min(32, len(cpus)),
                thread_name_prefix="xavier-pack",
                initializer=_pin_thread,
                initargs=(cpus,),
            )
        return asyncio.get_running_loop().run_in_executor(pool, job)

    def get_pack_cpus_v1(self, boot_id: str) -> Tuple[int, ...]:
        """Placement of the source pack pool, only meaningful on this host."""
        from ...xavier.local_directory import _boot_id

        read_cpus = getattr(self._snapshot_store, "read_cpus", None)
        if read_cpus is None or boot_id != _boot_id():
            return ()
        return tuple(sorted(read_cpus() or ()))

    async def get_placed_read_metadata_v1(
        self, from_rank: int, shard: Optional[int], slot: int
    ):
        """Discover the writer once on attachment, after its L1 reservation."""
        from ...xavier.local_directory import _boot_id

        cpus: Tuple[int, ...] = ()
        try:
            if from_rank == self._rank:
                cpus = self.get_pack_cpus_v1(_boot_id())
            else:
                sender = await xo.actor_ref(
                    address=self._world_addresses[from_rank],
                    uid=f"{TransferActor.default_uid()}-{from_rank}",
                )
                cpus = await sender.get_pack_cpus_v1(_boot_id())
            if cpus:
                allowed = (
                    os.sched_getaffinity(0)
                    if hasattr(os, "sched_getaffinity")
                    else set()
                )
                cpus = tuple(sorted(allowed.intersection(cpus)))
        except Exception:
            # Older peers or restricted containers still support ordinary reads.
            logger.debug("Cannot locate Xavier pack CPUs", exc_info=True)
            cpus = ()
        if getattr(self, "_local_reads_closing_v1", False):
            return None
        if not cpus:
            return self.get_local_read_metadata_v1(shard, slot)

        from ...xavier.backends.torch.local_read import SharedReadBuffer
        from ...xavier.backends.torch.request_transfer import MAX_SHARED_BUFFER_BYTES

        # Share allocations between ranks with the same placement. Never move
        # an existing buffer: another consumer can still hold a view or lease.
        shards = self.__dict__.setdefault("_local_read_shard_buffers_v1", {})
        key = (shard, slot, cpus)
        if key in shards:
            return shards[key].metadata()
        if slot:
            served = sum(
                1 for _, other, group in shards if other == 0 and group == cpus
            )
            if served < getattr(self, "_kv_schema_num_shards_v1", 1):
                return None

        def allocate():
            # tmpfs allocates the pages during fallocate, before the first write.
            if shard is None:
                return SharedReadBuffer(reserve=True)
            return SharedReadBuffer(MAX_SHARED_BUFFER_BYTES, reserve=True)

        try:
            owner = await self._run_pack_job_v1(frozenset(cpus), allocate)
        except OSError:
            return None
        if getattr(self, "_local_reads_closing_v1", False):
            owner.close()
            return None
        if shards.setdefault(key, owner) is not owner:
            owner.close()
        self.__dict__.setdefault("_local_read_tasks_v1", set())
        return shards[key].metadata()

    def get_local_read_metadata_v1(self, shard: Optional[int] = None, slot: int = 0):
        if sys.platform != "linux" or getattr(self, "_local_reads_closing_v1", False):
            return None
        from ...xavier.backends.torch.local_read import SharedReadBuffer
        from ...xavier.backends.torch.request_transfer import MAX_SHARED_BUFFER_BYTES

        # TP workers read concurrently: leased buffers per shard keep each
        # of them on the same-host path instead of contending for one lease.
        shards = (
            None
            if shard is None
            else self.__dict__.setdefault("_local_read_shard_buffers_v1", {})
        )
        if slot and shards is not None:
            # A small /dev/shm gives every shard one buffer before any gets two.
            served = sum(1 for _, other, group in shards if other == 0 and not group)
            if served < getattr(self, "_kv_schema_num_shards_v1", 1):
                return None
        owner = (
            getattr(self, "_local_read_buffer_v1", None)
            if shards is None
            else shards.get((shard, slot, ()))
        )
        try:
            if owner is None:
                # A rank's rows arrive in few large reads; reserve the pages so
                # that a small /dev/shm fails here and not on a later write.
                owner = (
                    SharedReadBuffer(reserve=True)
                    if shards is None
                    else SharedReadBuffer(MAX_SHARED_BUFFER_BYTES, reserve=True)
                )
                if shards is None:
                    self._local_read_buffer_v1 = owner
                else:
                    shards[shard, slot, ()] = owner
                if getattr(self, "_local_read_tasks_v1", None) is None:
                    self._local_read_tasks_v1: Set[asyncio.Future[Any]] = set()
            return owner.metadata()
        except OSError:
            if owner is not None:
                owner.close()
                if shards is None:
                    self._local_read_buffer_v1 = None
                else:
                    shards.pop((shard, slot, ()), None)
            return None

    async def get_packed_read_metadata_v1(
        self, *, prefetch: bool = False, foreground: bool = False
    ):
        """Reserve TP=1 slots lazily, including a single mixed-batch lane."""
        if sys.platform != "linux" or getattr(self, "_local_reads_closing_v1", False):
            return None
        from ...xavier.backends.torch.local_read import SharedReadBuffer
        from ...xavier.backends.torch.request_transfer import (
            MAX_REQUEST_BYTES,
            MAX_SHARED_BUFFER_BYTES,
        )

        if foreground:
            # Both ordinary slots may be leased by an asynchronous restore.
            # One layer batch suffices for a concurrent synchronous read.
            attr = "_foreground_read_buffer_v1"
            capacity = MAX_REQUEST_BYTES
        else:
            attr = "_local_prefetch_buffer_v1" if prefetch else "_local_read_buffer_v1"
            capacity = MAX_SHARED_BUFFER_BYTES // 2 - mmap.PAGESIZE
        owner = getattr(self, attr, None)
        if owner is None:
            # Reserving tmpfs pages can take milliseconds. Coalesce first-use
            # calls on the actor loop, and let shutdown drain the allocation.
            tasks = self.__dict__.setdefault("_local_read_tasks_v1", set())
            allocations = self.__dict__.setdefault("_local_read_allocations_v1", {})

            async def allocate():
                try:
                    try:
                        slot = await asyncio.to_thread(
                            SharedReadBuffer,
                            capacity=capacity,
                            reserve=True,
                        )
                    except OSError:
                        return
                    if (
                        getattr(self, "_local_reads_closing_v1", False)
                        or getattr(self, attr, None) is not None
                    ):
                        slot.close()
                    else:
                        setattr(self, attr, slot)
                finally:
                    allocations.pop(attr, None)

            if attr not in allocations:
                job = allocations[attr] = asyncio.create_task(allocate())
                tasks.add(job)
                job.add_done_callback(tasks.discard)
            await finish_before_cancel(allocations[attr])
            owner = getattr(self, attr, None)
        if owner is None or getattr(self, "_local_reads_closing_v1", False):
            return None
        try:
            return owner.metadata()
        except OSError:
            return None

    async def read_request_blocks_local_v1(self, from_rank, reads, token):
        from ...xavier.backends.torch.gpu_transfer import finish_before_cancel

        if getattr(self, "_local_reads_closing_v1", False):
            raise RuntimeError("Xavier receive buffers are shutting down")
        owner = next(
            (owner for owner in _local_read_owners(self) if owner.token == token),
            None,
        )
        if owner is None:
            return None
        acquired = owner.acquire(sum(read.nbytes for read in reads))
        if acquired is None:
            return None  # Busy or oversized messages use the ordinary RPC path.
        lease, payload = acquired
        # Track the whole lease as one operation. Shutdown must not unmap
        # the target between a shared-write refusal and the Gloo receive.
        peer_writing = False
        whole = isinstance(reads[0], PackedRead)
        # The worker knows the read ID even if the lease reply gets lost.
        # A cancellation before acknowledgement can only mark the read as
        # abandoned. The writer retains exclusive ownership until it drains.
        read_id = reads[0].read_id if whole else None
        if read_id is not None:
            receipts = self.__dict__.setdefault("_packed_receipts_v1", {})
            receipts[read_id] = None

        async def receive():
            nonlocal peer_writing
            if whole and from_rank == self._rank:
                return await TransferActor._write_request_blocks_v1(
                    self, reads, payload, self._rank
                )
            direct = self.__dict__.setdefault("_shared_pack_ranks_v1", {})
            if from_rank != self._rank and direct.get(from_rank, True):
                peer_writing = True
                packed = await self._read_request_blocks_shared_v1(
                    from_rank, reads, owner, lease
                )
                peer_writing = False
                if packed or whole:
                    return packed
                direct[from_rank] = False
            if whole:
                return False  # Never send a packed request over Gloo.
            await self.read_request_blocks_v1(from_rank, reads, _buffer=payload)
            return True

        task = asyncio.create_task(receive())
        self._local_read_tasks_v1.add(task)
        try:
            written = await finish_before_cancel(task)
            if written is False or (read_id is not None and read_id not in receipts):
                if read_id is not None:
                    receipts.pop(read_id, None)
                owner.release(lease)
                return None
            if read_id is not None:
                receipts[read_id] = lease
        except BaseException:
            if read_id is not None:
                receipts.pop(read_id, None)
            if peer_writing:
                # No acknowledgement: the peer may still own this mapping.
                del acquired, payload
                self._retire_local_read_buffer_v1(owner)
            else:
                owner.release(lease)
            raise
        finally:
            self._local_read_tasks_v1.discard(task)
        return lease

    async def _read_request_blocks_shared_v1(self, from_rank, reads, owner, lease):
        sender = await xo.actor_ref(
            address=self._world_addresses[from_rank],
            uid=f"{TransferActor.default_uid()}-{from_rank}",
        )
        read = reads[0]
        try:
            if isinstance(read, PackedRead):
                packed = await sender.pack_snapshot_rows_v1(
                    self._rank, owner.metadata(), lease, read.keys, read.layout
                )
            else:
                packed = await sender.pack_request_blocks_shared_v1(
                    self._rank, owner.metadata(), lease, reads
                )
        except AttributeError as exc:
            # Older peers may lack the shared writer. Never retry an
            # ambiguous write failure into a buffer the peer may still own.
            method = (
                "pack_snapshot_rows_v1"
                if isinstance(read, PackedRead)
                else "pack_request_blocks_shared_v1"
            )
            if f"has no attribute '{method}'" not in str(exc):
                raise
            return False
        if not isinstance(packed, bool):
            raise RuntimeError("Invalid Xavier shared write acknowledgement")
        return packed

    def _retire_local_read_buffer_v1(self, owner):
        if getattr(self, "_foreground_read_buffer_v1", None) is owner:
            self._foreground_read_buffer_v1 = None
        if getattr(self, "_local_prefetch_buffer_v1", None) is owner:
            self._local_prefetch_buffer_v1 = None
        if getattr(self, "_local_read_buffer_v1", None) is owner:
            self._local_read_buffer_v1 = None
        shards = self.__dict__.get("_local_read_shard_buffers_v1", {})
        for shard in [shard for shard, buffer in shards.items() if buffer is owner]:
            del shards[shard]
        try:
            owner.close()
        except BufferError:
            # A view is still alive. The mapping is released with it; the
            # buffer is already unreachable for new leases.
            logger.debug("Retired Xavier receive buffer is still referenced")

    def release_local_read_v1(self, lease):
        # At most one receipt per slot. A stale retry cannot release a later
        # lease of the same slot.
        receipts = self.__dict__.get("_packed_receipts_v1", {})
        if lease in receipts:
            lease = receipts.pop(lease)
            if lease is None:
                return
        else:
            for read_id, issued in receipts.items():
                if issued == lease:
                    del receipts[read_id]
                    break
        for owner in _local_read_owners(self):
            owner.release(lease)  # Only the buffer holding this lease reacts.

    async def read_request_blocks_v1(self, from_rank, reads, *, _buffer=None):
        if from_rank == self._rank:
            payload = _buffer
            if payload is None:
                payload = torch.empty(
                    sum(read.nbytes for read in reads), dtype=torch.uint8
                )
            await self._write_request_blocks_v1(reads, payload, self._rank)
            return payload

        from xoscar.collective import xoscar_pygloo as xp

        fields = dict(
            rank=self._rank,
            nbytes=sum(read.nbytes for read in reads),
            blocks=sum(len(read.keys) for read in reads),
        )
        payload = (
            torch.empty(fields["nbytes"], dtype=torch.uint8)
            if _buffer is None
            else _buffer
        )

        def recv(buffer):
            # Cancellation stops the await, not the native thread. Keep ownership
            # in the executor until Gloo has finished writing to the pointer.
            with profile_stage("gloo_receive", **fields):
                xp.recv(
                    self._context,
                    buffer.numpy().ctypes.data,
                    buffer.numel(),
                    self.get_gloo_dtype(torch.uint8),
                    from_rank,
                )

        async def transfer():
            with profile_stage("actor_control", **fields):
                sender = await xo.actor_ref(
                    address=self._world_addresses[from_rank],
                    uid=f"{TransferActor.default_uid()}-{from_rank}",
                )
                await sender.start_send_request_blocks_v1(self._rank, reads)
            with profile_stage("actor_receive", **fields):
                await asyncio.to_thread(recv, payload)

        # Gloo pairs sends and receives between two ranks in order, without
        # message tags. TP workers of one replica read concurrently, so each
        # send/receive pair is exclusive. The pair runs in its own task: a
        # cancelled caller returns at once while the native receive finishes
        # and only then admits the next read.
        lock = self.__dict__.setdefault("_read_locks_v1", {}).setdefault(
            from_rank, asyncio.Lock()
        )

        async def exclusive():
            async with lock:
                await transfer()

        task = asyncio.create_task(exclusive())
        tasks = self.__dict__.setdefault("_read_tasks_v1", set())
        tasks.add(task)

        def completed(future):
            tasks.discard(future)
            if not future.cancelled():
                future.exception()  # Observed here if the caller was cancelled.

        task.add_done_callback(completed)
        await asyncio.shield(task)
        return payload

    @staticmethod
    def _get_swap_block_ids(src_to_dst: Dict[int, int], is_sender: bool) -> List[int]:
        return list(sorted([r if is_sender else l for r, l in src_to_dst.items()]))

    def _swap_out_to_buffer(
        self, cache_engine: CacheEngine, cpu_buf_index: int, block_ids: List[int]
    ) -> torch.Tensor:
        num_blocks = len(block_ids)
        src_to_dst = torch.tensor(
            [(block_num, idx) for idx, block_num in enumerate(block_ids)],
            device="cpu",
            dtype=torch.int64,
        ).view(-1, 2)
        cpu_buf = self.get_swap_buffer(cpu_buf_index, num_blocks)
        with torch.cuda.stream(self._swap_stream):
            for i in range(self.num_attn_layers):
                cache_engine.attn_backend.swap_blocks(
                    cache_engine.gpu_cache[i], cpu_buf[i], src_to_dst
                )
        torch.cuda.Stream.synchronize(self._swap_stream)
        return cpu_buf

    def _swap_in_from_buffer(
        self, cache_engine: CacheEngine, cpu_buf: torch.Tensor, block_ids: List[int]
    ) -> None:
        src_to_dst = torch.tensor(
            [(idx, block_num) for idx, block_num in enumerate(block_ids)],
            device="cpu",
            dtype=torch.int64,
        ).view(-1, 2)
        with torch.cuda.stream(self._swap_stream):
            for i in range(self.num_attn_layers):
                cache_engine.attn_backend.swap_blocks(
                    cpu_buf[i], cache_engine.gpu_cache[i], src_to_dst
                )
        torch.cuda.Stream.synchronize(self._swap_stream)

    def _incr_count_for_block_id(self, virtual_engine: int, block_ids: List[int]):
        """
        The reference count of the `block_id` involved in the transfer is incremented by 1
        to ensure it is not reclaimed.
        """
        scheduler = self._scheduler[virtual_engine]  # type: ignore
        gpu_allocator = scheduler.block_manager.block_allocator._allocators[Device.GPU]

        for _id in block_ids:
            gpu_allocator._refcounter.incr(_id)

    def _decr_count_for_block_id(self, virtual_engine: int, block_ids: List[int]):
        """
        After the transfer, the reference count is decremented by 1.
        """
        scheduler = self._scheduler[virtual_engine]  # type: ignore
        gpu_allocator = scheduler.block_manager.block_allocator._allocators[Device.GPU]

        for _id in block_ids:
            gpu_allocator._refcounter.decr(_id)

    async def do_send(
        self, virtual_engine: int, to_rank: int, src_to_dst: Dict[int, int]
    ):
        """
        Sending logic: GPU -> Buffer -> Gloo send.
        GPU -> Buffer is directly handled using the internal `swap_out` interface of vllm.
        """
        from xoscar.collective import xoscar_pygloo as xp

        cache_engine = self._get_cache_engine(virtual_engine)

        block_ids = self._get_swap_block_ids(src_to_dst, is_sender=True)
        self._incr_count_for_block_id(virtual_engine, block_ids)
        cpu_buf_index = self.get_buffer_index()
        total_blocks: int = len(block_ids)

        try:
            for start_idx in range(0, total_blocks, self.transfer_block_num):
                offset = min(self.transfer_block_num, total_blocks - start_idx)
                send_block_ids = block_ids[start_idx : start_idx + offset]
                sendbuf = self._swap_out_to_buffer(
                    cache_engine, cpu_buf_index, send_block_ids
                )
                assert sendbuf.is_contiguous()
                sendptr = sendbuf.numpy().ctypes.data
                data_size = sendbuf.numel()
                datatype = self.get_gloo_dtype(sendbuf.dtype)
                peer = to_rank
                xp.send(self._context, sendptr, data_size, datatype, peer)
        finally:
            self._decr_count_for_block_id(virtual_engine, block_ids)
            self.free_buffer_index(cpu_buf_index)

    async def read_blocks(self, from_rank: int, src_to_dst: Dict[int, int]):
        """
        Receiving logic: Gloo recv -> Buffer -> GPU.
        Buffer -> GPU is directly handled using the internal `swap_in` interface of vllm.
        """
        from xoscar.collective import xoscar_pygloo as xp

        block_ids = self._get_swap_block_ids(src_to_dst, is_sender=False)
        total_blocks = len(block_ids)
        if not total_blocks:
            raise ValueError("Cannot receive an empty block mapping")
        cpu_buf_index = self.get_buffer_index()
        chunks = []
        try:
            for start_idx in range(0, total_blocks, self.transfer_block_num):
                offset = min(self.transfer_block_num, total_blocks - start_idx)
                recvbuf = self.get_swap_buffer(cpu_buf_index, offset)
                assert recvbuf.is_contiguous()
                recvptr = recvbuf.numpy().ctypes.data
                data_size = recvbuf.numel()
                datatype = self.get_gloo_dtype(recvbuf.dtype)
                xp.recv(self._context, recvptr, data_size, datatype, from_rank)
                # The next receive reuses this buffer. Preserve every chunk
                # until the caller can swap the complete request into its cache.
                chunks.append(recvbuf.clone() if total_blocks > offset else recvbuf)
            result = torch.cat(chunks, dim=2) if len(chunks) > 1 else chunks[0]
            return result, block_ids, cpu_buf_index
        except BaseException:
            self.free_buffer_index(cpu_buf_index)
            raise

    async def do_recv(
        self, virtual_engine: int, from_rank: int, src_to_dst: Dict[int, int]
    ):
        """
        Receiving logic: Gloo recv -> Buffer -> GPU.
        Buffer -> GPU is directly handled using the internal `swap_in` interface of vllm.
        """
        from xoscar.collective import xoscar_pygloo as xp

        cache_engine = self._get_cache_engine(virtual_engine)

        block_ids = self._get_swap_block_ids(src_to_dst, is_sender=False)
        self._incr_count_for_block_id(virtual_engine, block_ids)
        total_blocks = len(block_ids)
        cpu_buf_index = self.get_buffer_index()

        try:
            for start_idx in range(0, total_blocks, self.transfer_block_num):
                offset = min(self.transfer_block_num, total_blocks - start_idx)
                recv_block_ids = block_ids[start_idx : start_idx + offset]
                recvbuf = self.get_swap_buffer(cpu_buf_index, len(recv_block_ids))
                assert recvbuf.is_contiguous()
                recvptr = recvbuf.numpy().ctypes.data
                data_size = recvbuf.numel()
                datatype = self.get_gloo_dtype(recvbuf.dtype)
                peer = from_rank
                xp.recv(self._context, recvptr, data_size, datatype, peer)

                self._swap_in_from_buffer(cache_engine, recvbuf, recv_block_ids)
        finally:
            self._decr_count_for_block_id(virtual_engine, block_ids)
            self.free_buffer_index(cpu_buf_index)

    async def recv(
        self, virtual_engine: int, from_rank: int, src_to_dst: Dict[int, int]
    ):
        """
        This is the external entry point for the call.
        The transfer logic is as follows:
        the receiver requests the sender to send the data directly to itself in a point-to-point manner.
        """
        from_address = self._world_addresses[from_rank]
        sender_ref = await xo.actor_ref(
            address=from_address, uid=f"{TransferActor.default_uid()}-{from_rank}"
        )
        await asyncio.gather(
            sender_ref.do_send(virtual_engine, self._rank, src_to_dst),
            self.do_recv(virtual_engine, from_rank, src_to_dst),
        )


class Rank0TransferActor(xo.StatelessActor, CollectiveRank):
    """
    The Rank 0 transfer actor is only used for constructing the collective communication world,
    so it only needs to inherit the `CollectiveWorld` class.
    """

    @classmethod
    def default_uid(cls):
        return DEFAULT_TRANSFER_ACTOR_UID

    def __init__(
        self,
        rank: int,
        world_size: int,
        rank_address: str,
        store_address: str,
        store_port: int,
        world_addresses: List[str],
    ):
        CollectiveRank.__init__(
            self,
            rank,
            world_size,
            rank_address,
            store_address,
            store_port,
            world_addresses,
        )

    async def __post_create__(self):
        self.init_rank()
