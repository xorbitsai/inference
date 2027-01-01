# Copyright 2022-2026 XProbe Inc.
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
import sys
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from queue import SimpleQueue
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import torch
import xoscar as xo
import xxhash
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.v1.core.sched.output import SchedulerOutput

from .....cache_isolation import cache_scope
from ...xavier.actor_loop import acquire_actor_loop, release_actor_loop
from ...xavier.backends.numa import cuda_local_cpus, local_cpus
from ...xavier.backends.torch.snapshot import block_major_view
from ...xavier.block_tracker import VLLMBlockTracker
from ...xavier.pd_contract import validate_handoff_scope
from ...xavier.profiling import profile_stage
from ...xavier.utils import PEER_TRANSIENT_ERRORS, hash_block_tokens
from .cache_lifecycle import SnapshotCacheLifecycle
from .transfer import XAVIER_BF16_TRANSPORT_DTYPE, TransferActor
from .transport import snapshot_gpu_budget, uses_direct_handoff

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from ...xavier.backends.torch.gpu_export import GPUExportArena
    from ...xavier.backends.torch.local_read import LocalReadBuffer
    from ...xavier.backends.torch.packed_gather import PackedGather
    from ...xavier.local_directory import LocalBlockDirectory

logger = logging.getLogger(__name__)

_MAX_READ_BYTES = 1024 * 1024
_MAX_READ_BLOCKS = 64
# Start with one nominal packed window. Scheduling policy is independent
# of export batch size and shared-memory allocation.
_DEFAULT_ASYNC_SNAPSHOT_THRESHOLD_BYTES = 32 * 1024 * 1024
_MAX_EXPORT_BYTES = 32 * 1024 * 1024
_MAX_PENDING_EXPORT_BYTES = 8 * _MAX_EXPORT_BYTES
# A TP worker stages its shard synchronously: one export batch per engine step.
_MAX_SHARD_STAGE_BYTES = _MAX_EXPORT_BYTES
# How long a staged shard waits for its peers before it may be staged again,
# for example after the incomplete block was evicted.
_SHARD_STAGE_GRACE_SECONDS = 5.0
# Same-host buffers one TP worker owns for handing blocks to its actor, and how
# long the worker trusts that a block it handed over is still in the store.
_SHARD_STAGE_BUFFERS = 8
_SHARD_STAGE_COPIES = 2
_SHARD_STAGE_TRUST_SECONDS = 5.0
# Same-host buffers one TP worker receives restored rows through.
_SHARD_READ_LANES = 2
# A full shared buffer is 64 MiB. Avoid a thread handoff for small tails.
_SHARD_UPLOAD_MIN_BYTES = 4 << 20
# An actor reply needs several turns of the shared loop to reach its task. With
# one turn per engine step, every round trip of a restore waited for that many
# steps.
_LOOP_TURNS_PER_POLL = 8
# A finished request keeps its blocks on the device until every TP worker has
# copied its rows of them off, or until its staging stops making progress.
_SHARD_DRAIN_STALL_SECONDS = 5.0
_SHARD_DRAIN_MAX_SECONDS = 30.0
_EXPORT_REFRESH_SECONDS = 1.0
_MAX_HASH_CACHE_TOKENS = 128 * 1024
_MAX_HASH_CACHE_ENTRIES = 128
_PREFETCH_LOOKUP_INTERVAL = 0.1
_PREFETCH_LOOKUP_TIMEOUT = 0.5
_HOST_SHARD_STALL_TIMEOUT = 5.0
_HOST_SHARD_TRANSFER_TIMEOUT = 30.0
_HOST_SHARD_CLEANUP_TIMEOUT = 5.0
_HOST_SHARD_DRAIN_WARNING_INTERVAL = 30.0
# vLLM's load budget applies after discovery. Limit concurrent tracker probes.
_MAX_PENDING_PREFETCH_LOOKUPS = 4
# Dispatched lookups are coalesced into one tracker call for a short window so
# requests entering the scheduler together share a single RPC. The timeout
# bounds a stalled tracker; the backoff stops a failing batch from being
# recreated for every poll.
_LOOKUP_BATCH_WINDOW = 0.001
_LOOKUP_BATCH_TIMEOUT = 10.0
_LOOKUP_BATCH_BACKOFF = 0.05
# A parked request keeps its positive match this long, so the scheduler does not
# release and re-reserve its snapshot lease on every polling interval.
_ASYNC_LOOKUP_CACHE_TTL = 5.0
# The scheduler pumps the actor loop. Long model steps do not use this budget.
_MAX_PREFETCH_LOOKUP_POLLS = 512
# Suffix that qualifies a layer name with the TP rank owning that shard.
_TP_SHARD_SEPARATOR = "@tp"


def _group_spec(group):
    # vLLM 0.35 moved the block size and prefix policy onto KVCacheGroup
    # and replaced the single spec with per-layer specs. Hybrid prefixes
    # validate the manager policy and layer layout in their own connector.
    return getattr(group, "kv_cache_spec", group)


async def _turn_loop() -> None:
    """Let ready callbacks run, without waiting for anything."""
    for _ in range(_LOOP_TURNS_PER_POLL):
        await asyncio.sleep(0)


@dataclass
class _PackedExportEntries:
    keys: List[int]
    packed: torch.Tensor
    layers: List[Tuple[str, Tuple[int, ...], torch.dtype, int, int]]
    slot: Optional[int] = None

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index: int) -> Tuple[str, List[int], torch.Tensor]:
        name, shape, dtype, offset, nbytes = self.layers[index]
        return (
            name,
            self.keys,
            self.packed[:, offset : offset + nbytes]
            .view(dtype)
            .view(len(self.keys), *shape),
        )

    def __iter__(self) -> Iterator[Tuple[str, List[int], torch.Tensor]]:
        for index in range(len(self)):
            yield self[index]


_CPUExportBatch = Tuple[
    Union[List[Tuple[str, List[int], torch.Tensor]], _PackedExportEntries],
    List[torch.Tensor],
    List[torch.cuda.Event],
]


@dataclass
class XavierKVSchema(KVConnectorHandshakeMetadata):
    """Missing or mismatched schemas cause a cache miss and local recomputation."""

    block_size: int
    layers: Dict[str, Tuple[Tuple[int, ...], torch.dtype]]
    cache_dtype: str
    async_snapshot_ready: bool = False


@dataclass
class XavierStoreRequest:
    request_id: str
    block_ids: List[int]
    block_hashes: List[int]
    block_ids_by_group: List[List[int]]


@dataclass
class XavierLoadRequest:
    request_id: str
    transfers: Dict[int, Dict[int, int]]
    lease: str = ""
    local_transfers_by_group: Dict[int, Dict[int, Dict[int, int]]] = field(
        default_factory=dict
    )
    remote_blocks_by_group: List[List[int]] = field(default_factory=list)
    local_hit_tokens: int = 0
    prefetch_shards: bool = False
    live_fallback_sources: Dict[int, int] = field(default_factory=dict)
    async_snapshot: bool = False
    checkpoint_tokens: int = 0


class _HostShardLoadWatchdog:
    def __init__(self, reservation_timeout: float) -> None:
        self._loop = asyncio.get_running_loop()
        self.started_at = self._loop.time()
        self.expired: asyncio.Future[str] = self._loop.create_future()
        self._transfer_deadline: Optional[float] = None
        self._deadline = self.started_at + reservation_timeout
        self._reason = "reservation deadline"
        self._timer = self._loop.call_at(self._deadline, self._expire)
        self.reading = True

    def _expire(self) -> None:
        if not self.expired.done():
            self.expired.set_result(self._reason)

    def should_stop(self) -> bool:
        # A completed read and its timer can become runnable on the same turn.
        if self._loop.time() >= self._deadline:
            self._expire()
        return self.expired.done()

    def progress(self) -> None:
        if self.should_stop():
            return
        now = self._loop.time()
        if self._transfer_deadline is None:
            self._transfer_deadline = now + _HOST_SHARD_TRANSFER_TIMEOUT
        stall_deadline = now + _HOST_SHARD_STALL_TIMEOUT
        self._deadline = min(stall_deadline, self._transfer_deadline)
        self._reason = (
            "transfer deadline"
            if self._deadline == self._transfer_deadline
            else "no transfer progress"
        )
        self._timer.cancel()
        self._timer = self._loop.call_at(self._deadline, self._expire)

    def close(self) -> None:
        self._timer.cancel()


@dataclass
class _PrefetchLookup:
    local_tokens: int
    external_tokens: int
    retry_at: float
    can_overlap: bool = False


@dataclass
class _PendingPrefetchLookup:
    local_tokens: int
    task: asyncio.Task[Any]
    polls: int = 0


def _can_read_prefix(request: "Request") -> bool:
    return not getattr(
        request,
        "skip_reading_external_kv",
        getattr(request, "skip_reading_prefix_cache", False),
    )


@dataclass
class _ShardRows:
    """One TP rank's part of a block as a packed row.

    The rank's cache tensors are many and small. Xavier stores, publishes and
    transfers one row per block that holds the bytes of all of them, so every
    step outside this worker handles blocks rather than blocks times layers.
    """

    layer: str  # The name under which the rows are stored and read.
    caches: Dict[str, torch.Tensor]
    # (cache name, block shape, dtype, offset in the row, bytes) in row order.
    layout: List[Tuple[str, Tuple[int, ...], torch.dtype, int, int]]
    row_bytes: int


@dataclass
class _ShardStage:
    """One TP worker's same-host handover of its rows to the replica's actor."""

    cpus: FrozenSet[int] = frozenset()
    copier: Optional[ThreadPoolExecutor] = None
    free: List[Any] = field(default_factory=list)
    buffers: List[Any] = field(default_factory=list)
    # Rows on their way off the device:
    # (keys, host rows, copy event, owners, page-locked slot).
    copies: List[
        Tuple[List[int], torch.Tensor, Any, List[Any], Optional[torch.Tensor]]
    ] = field(default_factory=list)
    # Page-locked host memory for those copies, allocated with the first one:
    # locking pages for every request would cost more than the copy.
    pinned: Optional[List[torch.Tensor]] = None
    # (task, [(buffer, lease)], staged keys, checked keys) awaiting the actor.
    jobs: List[Tuple[Any, List[Tuple[Any, bytes]], List[int], List[int]]] = field(
        default_factory=list
    )
    # Keys in ``copies`` or ``jobs``.
    pending: Set[int] = field(default_factory=set)
    # Blocks whose row the actor confirmed, and until when that is trusted.
    known: Dict[int, float] = field(default_factory=dict)
    # Blocks to ask the actor about with the next request.
    check: List[int] = field(default_factory=list)

    def start_copier(self) -> None:
        # The worker may already have a PyTorch team on another node. Start
        # a fresh caller under the staging mask so its OpenMP threads inherit
        # that mask too. No event loop or CUDA operations run on this thread.
        if not self.cpus or torch.get_num_threads() == 1:
            return
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xavier-stage")
        try:
            with local_cpus(self.cpus):
                pool.submit(torch.get_num_threads).result()
        except (RuntimeError, OSError):
            pool.shutdown(cancel_futures=True)
            logger.debug("Cannot start Xavier staging thread", exc_info=True)
        else:
            self.copier = pool


@torch.inference_mode()
def _fill_stage_buffer(buffer, source: torch.Tensor, width: int) -> bytes:
    count = source.shape[0]
    lease, payload = buffer.acquire(count * width)
    payload.view(count, width).copy_(source)
    return lease


@dataclass
class _ShardDrain:
    """A finished request whose blocks the scheduler keeps for staging."""

    request: XavierStoreRequest
    # Keys this worker has neither copied off the device nor found stored.
    remaining: Set[int]
    started: float
    progress_at: float
    # First remaining block. The initial pass must also discover previously
    # gathered or stored blocks anywhere in the request.
    cursor: int = -1


@dataclass
class XavierConnectorMetadata(KVConnectorMetadata):
    direct_sends: set[str] = field(default_factory=set)
    direct_store: bool = False
    store_requests: List[XavierStoreRequest] = field(default_factory=list)
    load_requests: List[XavierLoadRequest] = field(default_factory=list)
    # Finished requests whose blocks stay allocated until every TP worker
    # reports them in ``finished_sending``.
    drain_requests: List[XavierStoreRequest] = field(default_factory=list)
    idle_snapshot_poll: bool = False


class _SnapshotReceiver:
    """One thread owns the RPC loop, actor clients, read mappings and CUDA stream."""

    def __init__(self, worker, device):
        self.device = device
        self._queue: SimpleQueue = SimpleQueue()
        self._gate = threading.Lock()
        self._closed = False
        # vLLM may shut down after Python has already stopped executor pools.
        # Keep teardown inside the owning thread, behind all submitted writes.
        started: Future = Future()
        self._thread = threading.Thread(
            target=self._run,
            args=(
                started,
                worker._vllm_config,
                worker._role,
                worker._kv_cache_config,
                worker._registered_kv_caches.copy(),
            ),
            name="xavier-recv",
            daemon=True,
        )
        self._thread.start()
        started.result()

    def _run(self, started, config, role, cache_config, caches):
        try:
            torch.cuda.set_device(self.device)
            self._stream = torch.cuda.Stream(device=self.device)
            # Construct private connector state. Never copy live xoscar refs,
            # asyncio tasks or local mappings from the model thread.
            reader = XavierConnector(config, role, cache_config)
            reader._registered_kv_caches = caches
            reader._loop = acquire_actor_loop()
            self._reader = reader
        except BaseException as error:
            started.set_exception(error)
            return
        started.set_result(None)
        try:
            while (item := self._queue.get()) is not None:
                job, request, ready = item
                try:
                    job.set_result(self._receive(request, ready))
                except BaseException as error:
                    job.set_exception(error)
                finally:
                    # Avoid retaining a large prefix mapping while idle.
                    del item, job, request, ready
        finally:
            reader.shutdown()

    def submit(self, request: XavierLoadRequest) -> Future:
        # Ordered after block initialization and any earlier export gather.
        ready = torch.cuda.current_stream(self.device).record_event()
        job: Future = Future()
        # Never queue a write behind the shutdown sentinel. The gate only
        # protects queue insertion, never CUDA, an RPC or the thread join.
        with self._gate:
            if self._closed:
                raise RuntimeError("Xavier snapshot receiver is closed")
            job.set_running_or_notify_cancel()
            self._queue.put((job, request, ready))
        return job

    @torch.inference_mode()
    def _receive(self, request: XavierLoadRequest, ready) -> bool:
        try:
            with torch.cuda.stream(self._stream):
                try:
                    self._stream.wait_event(ready)
                    self._reader._load_request_blocks(request)
                except Exception:
                    logger.warning(
                        "Xavier snapshot load failed: %s",
                        request.request_id,
                        exc_info=True,
                    )
                    return False
                finally:
                    # A partial scatter can outlive an RPC failure. Never report
                    # completion (even failure) if the stream cannot be drained.
                    self._stream.synchronize()
            return True
        finally:
            self._reader._release_lease_quietly(request)

    def close(self) -> None:
        with self._gate:
            if not self._closed:
                self._closed = True
                self._queue.put(None)
        self._thread.join()


class XavierConnector(KVConnectorBase_V1, SupportsHMA):
    # same as vllm.core.block.prefix_caching_block.PrefixCachingBlock._none_hash
    _none_hash = -1

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        """GPU transport maps KV caches into the TransferActor with legacy
        CUDA IPC (reduce_tensor). vLLM's extensible (VMM) KV cache cannot be
        exported that way, so declare LEGACY_IPC and let vLLM disable it."""
        base = getattr(super(), "kv_cache_access", None)
        if base is None:  # vLLM without KV cache access declarations.
            return None
        access = base(kv_transfer_config)
        try:
            from vllm.config.kv_transfer import KVCacheAccess
        except ImportError:
            return access
        legacy = getattr(KVCacheAccess, "LEGACY_IPC", None)
        config = kv_transfer_config.get_from_extra_config("xavier_config", {}) or {}
        if legacy is not None and config.get("gpu_cache_bytes") is not None:
            access = access | legacy
        return access

    # Connectors with their own cache keys or transport keep one text-only
    # worker; they opt out of TP shards and multimodal block identities.
    _shards_snapshots = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
        *,
        shared_recurrent_prefix: bool = False,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._xavier_config = dict(
            self._kv_transfer_config.get_from_extra_config("xavier_config", {}) or {}
        )
        self._block_size = vllm_config.cache_config.block_size
        self._cache_dtype = vllm_config.cache_config.cache_dtype
        parallel = vllm_config.parallel_config
        snapshot_budget = snapshot_gpu_budget(self._xavier_config, parallel)
        cpu_snapshots = (
            self._shards_snapshots
            and self._xavier_config.get("role") == "hybrid"
            and snapshot_budget is None
        )
        v41 = (
            getattr(vllm_config.model_config, "architecture", None)
            == "DeepseekV41ForCausalLM"
        )
        has_cacheable_window = False
        self._recurrent_groups = set()
        for i, group in enumerate(kv_cache_config.kv_cache_groups):
            if hasattr(group, "kv_cache_spec"):
                if hasattr(group.kv_cache_spec, "mamba_cache_mode"):
                    self._recurrent_groups.add(i)
                continue
            manager = group.manager_cls.__name__
            if manager == "MambaManager":
                self._recurrent_groups.add(i)
                continue
            if manager == "FullAttentionManager":
                continue
            if manager == "SlidingWindowManager" and not v41 and group.prefix_cacheable:
                if not cpu_snapshots:
                    raise ValueError(
                        "Unsupported Xavier KV cache manager: cacheable sliding "
                        "windows require CPU snapshots. Use ordinary hybrid "
                        "replicas and omit xavier_gpu_cache_bytes."
                    )
                # vLLM still marks windows extended for speculative decoding
                # as cacheable. Snapshot hashes do not include lookahead tokens.
                if group.manager_config.params.extra_retained_tokens:
                    raise ValueError(
                        "Xavier sliding-window snapshots require "
                        "extra_retained_tokens=0. Disable speculative decoding."
                    )
                has_cacheable_window = True
                continue
            # V4.1 reconstructs these private groups locally after a prefix hit.
            if (
                cpu_snapshots
                and v41
                and manager in ("SlidingWindowManager", "CircularBufferManager")
                and not group.prefix_cacheable
            ):
                continue
            raise ValueError(
                f"Unsupported Xavier KV cache manager: {group.manager_cls}"
            )
        if (
            self._recurrent_groups
            and not shared_recurrent_prefix
            and any(
                not hasattr(kv_cache_config.kv_cache_groups[i], "kv_cache_spec")
                for i in self._recurrent_groups
            )
        ):
            raise ValueError(
                "Xavier recurrent handoff requires the legacy vLLM KV group API"
            )
        self._has_recurrent_cache = bool(self._recurrent_groups)
        self._shared_recurrent_prefix = shared_recurrent_prefix
        if self._has_recurrent_cache and not shared_recurrent_prefix:
            if getattr(
                vllm_config.cache_config, "enable_prefix_caching", False
            ) or getattr(
                getattr(vllm_config, "scheduler_config", None),
                "async_scheduling",
                False,
            ):
                raise ValueError(
                    "Xavier recurrent handoff requires enable_prefix_caching=False "
                    "and async_scheduling=False"
                )
            if len(self._recurrent_groups) == len(kv_cache_config.kv_cache_groups):
                raise ValueError(
                    "Xavier recurrent handoff requires a full-attention group"
                )
            if getattr(vllm_config, "speculative_config", None) is not None:
                raise ValueError(
                    "Xavier recurrent handoff does not support speculative decoding"
                )
            for i in self._recurrent_groups:
                if (
                    kv_cache_config.kv_cache_groups[i].kv_cache_spec.mamba_cache_mode
                    != "none"
                ):
                    raise ValueError(
                        "Xavier recurrent handoff requires mamba_cache_mode=none"
                    )
        self._direct_handoff = uses_direct_handoff(self._xavier_config)
        # Ordinary replicas publish content-addressed CPU snapshots. Only this
        # mode shards snapshots by worker rank and keys blocks by multimodal items;
        # request-scoped handoff and engine-mapped GPU caches assume one worker.
        self._shared_snapshots = (
            self._shards_snapshots
            and not self._direct_handoff
            and not self._has_recurrent_cache
            and not shared_recurrent_prefix
        )
        self._gpu_budget = (
            snapshot_budget
            if self._shared_snapshots
            else self._xavier_config.get("gpu_cache_bytes")
        )
        self._tp_size = int(parallel.tensor_parallel_size)
        self._pp_size = int(parallel.pipeline_parallel_size)
        self._snapshot_shards = self._tp_size * self._pp_size
        self._shard_gpu_budget = 0
        if self._shared_snapshots and self._snapshot_shards > 1 and self._gpu_budget:
            # The shard transport retains independent packed GPU rows alongside
            # the complete CPU snapshots. Worker loads keep the ordinary
            # sharded protocol, including its CPU fallback and lease fences.
            self._shard_gpu_budget, self._gpu_budget = self._gpu_budget, None
        self._snapshot_shard: Optional[int] = None
        use_lmcache = (
            self._xavier_config.get("cache_backend", {}).get("name") == "lmcache"
        )
        self._reuse_own_snapshots = (
            self._shared_snapshots
            and use_lmcache
            and self._xavier_config.get("world_size") == 2
        )
        self._restore_own_snapshots = (
            self._shared_snapshots
            and use_lmcache
            and self._xavier_config.get("world_size", 0) > 2
            # A GPU snapshot tier is read over the peer transport.
            and self._gpu_budget is None
        )
        self._export_snapshots = not (
            self._shared_snapshots
            and not use_lmcache
            and self._xavier_config.get("world_size") == 2
        )
        self._live_shards = (
            self._snapshot_shards > 1
            and self._shared_snapshots
            and self._xavier_config.get("rank_address", "").startswith("nixl://")
            and hasattr(KVConnectorBase_V1, "bind_kv_cache_manager")
        )
        if self._shard_gpu_budget and not self._live_shards:
            raise ValueError(
                "Xavier TP/PP GPU history requires a NIXL actor pool and vLLM >= 0.34.0"
            )
        self._prefetch_shards = (
            self._snapshot_shards > 1
            and self._shared_snapshots
            and bool(
                getattr(
                    getattr(vllm_config, "scheduler_config", None),
                    "max_num_inflight_kv_loads",
                    None,
                )
            )
        )
        if self._snapshot_shards != 1 and not (
            (self._shared_snapshots and self._gpu_budget is None)
            or self._direct_handoff
            or shared_recurrent_prefix
            or getattr(self, "_supports_parallel_contract", False)
        ):
            raise ValueError(
                "Xavier parallel GPU snapshots require a rank-aware cache configuration"
            )
        multimodal = vllm_config.model_config.is_multimodal_model and not getattr(
            getattr(vllm_config.model_config, "multimodal_config", None),
            "language_model_only",
            False,
        )
        if vllm_config.lora_config is not None:
            raise ValueError("Xavier V1 does not support LoRA")
        if multimodal and not self._shared_snapshots:
            raise ValueError(
                "Xavier V1 supports multimodal prompts only for full-attention "
                "replicas sharing snapshots; P/D handoff and recurrent models "
                "require text-only models or language_model_only=True"
            )
        self._store_group_ids = self._resolve_store_group_ids(kv_cache_config)
        self._snapshot_windows = cpu_snapshots and (
            has_cacheable_window
            or any(
                self._is_store_group(i)
                and getattr(_group_spec(group), "sliding_window", None)
                for i, group in enumerate(kv_cache_config.kv_cache_groups)
            )
        )
        from .....inference_diagnostics import MM_ADMISSION

        self._admission_groups = None
        if MM_ADMISSION and multimodal:
            specs = getattr(kv_cache_config, "kv_cache_groups", None) or []
            if specs and all(
                hasattr(_group_spec(g), "prefix_cacheable") for g in specs
            ):
                self._admission_groups = tuple(
                    i for i, g in enumerate(specs) if _group_spec(g).prefix_cacheable
                )
        self._block_size = self._resolve_block_size(
            kv_cache_config,
            strict=self._snapshot_shards > 1 or multimodal or has_cacheable_window,
        )
        if (
            self._direct_handoff
            and len(kv_cache_config.kv_cache_groups) != 1
            and not self._has_recurrent_cache
            and not self._shards_snapshots
        ):
            # Connectors with their own transport keep one KV group. The base
            # connector hands off every group: see _init_grouped_direct.
            raise ValueError(
                "Direct handoff requires P/D roles, GPU transport and one KV group"
            )
        if self._has_recurrent_cache and not (
            self._direct_handoff or shared_recurrent_prefix
        ):
            raise ValueError(
                "Xavier recurrent caches require prefill/decode GPU handoff"
            )
        self._gpu_cache_mapped = False
        self._gpu_mapping_lock = asyncio.Lock()
        self._kv_schema: Optional[XavierKVSchema] = None
        self._rank = int(self._xavier_config.get("rank", 0))
        self._is_producer = self._kv_transfer_config.is_kv_producer
        self._is_consumer = self._kv_transfer_config.is_kv_consumer
        self._init_grouped_direct(vllm_config, kv_cache_config)
        # Ordinary CPU-snapshot replicas can discover a remote prefix from a
        # background task while the scheduler keeps stepping. vLLM exposes this
        # only when its async KV queue has a positive in-flight budget.
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        self._async_snapshot_lookup = (
            not self._prefetch_shards
            and self._shared_snapshots
            and not self._direct_handoff
            and self._xavier_config.get("role") not in {"prefill", "decode"}
            and self._gpu_budget is None
            and self._is_consumer
            and bool(getattr(scheduler_config, "max_num_inflight_kv_loads", None))
        )
        groups = kv_cache_config.kv_cache_groups
        self._async_snapshot_load = (
            self._async_snapshot_lookup
            and type(self) is XavierConnector
            and self._xavier_config.get("world_size", 0) > 2
            and sys.platform == "linux"
            and not use_lmcache
            and self._snapshot_shards == 1
            and getattr(scheduler_config, "max_num_inflight_kv_loads", None) == 1
            and hasattr(KVConnectorBase_V1, "get_transfer_results")
            and len(groups) == 1
            and (
                getattr(getattr(groups[0], "manager_cls", None), "__name__", None)
                == "FullAttentionManager"
                or type(getattr(groups[0], "kv_cache_spec", None)).__name__
                == "FullAttentionSpec"
            )
        )
        self._snapshot_receiver: Optional[_SnapshotReceiver] = None
        self._snapshot_jobs: Dict[Future, str] = {}
        self._snapshot_block_bytes = 0
        self._async_snapshot_threshold_bytes = self._xavier_config.get(
            "async_snapshot_threshold_bytes", _DEFAULT_ASYNC_SNAPSHOT_THRESHOLD_BYTES
        )
        self._snapshot_candidates: Dict[str, "Request"] = {}
        self._batch_lookup = self._prefetch_shards or self._async_snapshot_lookup
        self._lookup_batch_queue: List[Tuple[Any, bool, Dict[int, int], Any]] = []
        self._lookup_batch_task: Optional[asyncio.Task] = None
        self._lookup_batch_tasks: set[asyncio.Task] = set()
        self._batch_lookup_backoff_until = 0.0
        self._snapshot_lookup_cache: Dict[str, _PrefetchLookup] = {}
        self._tracker_compact: Optional[bool] = None
        if self._is_consumer:
            logger.debug(
                "Xavier V1 lookup mode: async_snapshot=%s batch=%s prefetch_shards=%s",
                self._async_snapshot_lookup,
                self._batch_lookup,
                self._prefetch_shards,
            )
        self._history_enabled = (
            self._direct_handoff
            and bool(self._gpu_budget)
            and not self._has_recurrent_cache
            and not self._grouped_direct
        )
        if self._grouped_direct and self._gpu_budget:
            logger.info(
                "Xavier grouped direct handoff keeps no history; the "
                "xavier_gpu_cache_bytes history budget is not used."
            )
        if self._has_recurrent_cache and self._gpu_budget:
            logger.info(
                "Xavier recurrent handoff uses engine GPU states; historical prefix "
                "reuse is unavailable, so no history cache budget is allocated."
            )
        if self._history_enabled and self._is_producer:
            # P may restore its own independent history before computing a suffix.
            self._is_consumer = True
        self._requests_need_load: Dict[str, XavierLoadRequest] = {}
        self._leased_requests: Dict[str, XavierLoadRequest] = {}
        self._gpu_load_jobs: Dict[asyncio.Task, List[str]] = {}
        self._pending_prefetch_lookups: dict[str, _PendingPrefetchLookup] = {}
        self._shard_prefetch_lookups: dict[str, _PrefetchLookup] = {}
        self._shard_prefetch_attempted: dict[str, int] = {}
        self._failed_shard_loads: set[str] = set()
        self._host_shard_read_slot = asyncio.Lock()
        self._shard_reservations = 0
        self._shard_io_ready = asyncio.Event()
        self._shard_io_ready.set()
        self._shard_uploader: Optional[ThreadPoolExecutor] = None
        self._late_shard_reads: dict[str, tuple[XavierLoadRequest, float]] = {}
        self._late_shard_loads: set[asyncio.Task[Any]] = set()
        self._pending_shard_releases: set[asyncio.Task[Any]] = set()
        self._last_shard_drain_warning = float("-inf")
        self._shard_prefetch_stream: Optional[torch.cuda.Stream] = None
        self._direct_sends: set[str] = set()
        self._invalid_block_ids: set[int] = set()
        self._num_cache_blocks = kv_cache_config.num_blocks
        self._registered_kv_caches: Dict[str, torch.Tensor | Sequence[torch.Tensor]] = (
            {}
        )
        self._request_cache_salts: Dict[str, str] = {}
        self._request_mm_keys: Dict[str, Tuple[Tuple[int, int, str], ...]] = {}
        self._chunked_prefill: Dict[str, Tuple[List[List[int]], List[int]]] = {}
        self._layer_group_ids = self._build_layer_group_index()
        self._tracker_ref: Optional[xo.ActorRefType["VLLMBlockTracker"]] = None
        self._transfer_ref: Optional[xo.ActorRefType["TransferActor"]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._exported_keys: set[int] = set()
        self._export_refresh_at = 0.0
        self._cpu_export_streams: Dict[torch.device, torch.cuda.Stream] = {}
        self._ipc_export_jobs: Dict[str, Tuple[set[int], int, List[torch.Tensor]]] = {}
        self._ipc_export_poll_at = 0.0
        self._ipc_export_poll: Optional[asyncio.Task] = None
        self._ipc_export_enqueues: Dict[str, asyncio.Task] = {}
        self._ipc_export_budget = _MAX_PENDING_EXPORT_BYTES
        self._cpu_export_block_bytes: Optional[int] = None
        self._packed_gather: Optional["PackedGather"] = None
        self._gpu_export_arena: Optional["GPUExportArena"] = None
        self._gpu_export_tickets: Dict[str, List[int]] = {}
        self._gpu_export_registered = False
        self._gpu_export_fence: Optional[torch.cuda.Event] = None
        self._hash_cache: OrderedDict[
            Tuple[int, int, Tuple[int, ...], Optional[str], tuple],
            Tuple[Tuple[int, int], ...],
        ] = OrderedDict()
        self._hash_cache_tokens = 0
        self._local_directory: Optional["LocalBlockDirectory"] = None
        self._directory_retry_at = 0.0
        self._directory_disabled = False
        self._local_read: Optional["LocalReadBuffer"] = None
        self._packed_reads = False
        self._prefetch_buffer: Optional["LocalReadBuffer"] = None
        self._prefetch_buffer_checked = False
        self._foreground_read: Optional["LocalReadBuffer"] = None
        self._foreground_read_checked = False
        self._local_read_checked = False
        # Map each writer to its lanes. Writers near the same L1 node share
        # the underlying allocation on the actor.
        self._place_local_reads = use_lmcache and self._shared_snapshots
        self._local_read_lanes: Dict[
            Tuple[Optional[int], int], Optional["LocalReadBuffer"]
        ] = {}
        self._session_cache = SnapshotCacheLifecycle()
        self._session_refresh_at = 0.0
        self._session_refresh: Optional[asyncio.Task] = None

    def _init_grouped_direct(
        self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> None:
        """Hand off every transferable KV cache group of a non-recurrent model.

        Used for direct handoff when the hybrid allocator splits the cache into
        several groups (sliding windows, compressed attention, ring states).
        Single-group models keep the original path; TP/PP ranks each hand off
        their own caches through the replica's rank-local runtimes.

        * Attention groups transfer their first ``cdiv(tokens, block_size)``
          blocks, by position, with each group's own block size and IDs. vLLM's
          null block (ID 0) marks positions a sliding window already freed;
          they are not transferred.
        * State groups (CircularBufferSpec: one ring block per request)
          transfer their single block.
        * Groups vLLM excludes from KV transfer are skipped.
        * P truncates the prompt by ``_handoff_backoff`` tokens, as vLLM's
          NIXL connector does, so its windows, rings and drafter KV stop
          exactly where D starts computing.
        """
        groups = list(getattr(kv_cache_config, "kv_cache_groups", None) or [])
        self._grouped_direct = bool(
            self._direct_handoff
            and self._shards_snapshots
            and not self._has_recurrent_cache
            and not self._shared_recurrent_prefix
            and len(groups) > 1
        )
        self._transfer_groups: frozenset[int] = frozenset(range(len(groups)))
        self._state_groups: frozenset[int] = frozenset()
        self._prefix_groups: frozenset[int] = frozenset(range(len(groups)))
        self._group_block_sizes: List[int] = [
            int(getattr(_group_spec(group), "block_size", 0) or 0) for group in groups
        ]
        self._handoff_backoff = 1
        self._anchor_group = 0
        # Groups a claimed handoff restores, by request. vLLM asks again once
        # the async receive finishes, after the load left _requests_need_load.
        self._grouped_loaded_groups: Dict[str, Tuple[int, ...]] = {}
        if not self._grouped_direct:
            return
        transfer = getattr(kv_cache_config, "transfer_group_ids", None)
        self._transfer_groups = frozenset(
            range(len(groups)) if transfer is None else transfer
        )
        try:
            from vllm.v1.kv_cache_interface import CircularBufferSpec
        except ImportError:  # vLLM without ring-state groups.
            CircularBufferSpec = None
        state: Set[int] = set()
        prefix: Set[int] = set()
        kinds = []
        for group_id, group in enumerate(groups):
            spec = _group_spec(group)
            specs = list((getattr(spec, "kv_cache_specs", None) or {}).values()) or [
                spec
            ]
            kinds.append(
                "/".join(sorted({type(layer_spec).__name__ for layer_spec in specs}))
            )
            if group_id not in self._transfer_groups:
                continue
            if getattr(group, "host_resident", False):
                raise ValueError(
                    "Xavier direct handoff does not support host-resident KV groups"
                )
            rings = [
                CircularBufferSpec is not None
                and isinstance(layer_spec, CircularBufferSpec)
                for layer_spec in specs
            ]
            if any(rings) and not all(rings):
                raise ValueError(
                    f"Xavier direct handoff: KV group {group_id} mixes ring-state "
                    "and attention caches"
                )
            if all(rings):
                state.add(group_id)
            elif self._group_block_sizes[group_id] <= 0:
                raise ValueError(
                    f"Xavier direct handoff: KV group {group_id} ({kinds[-1]}) has "
                    "no block size"
                )
            if getattr(spec, "prefix_cacheable", True):
                prefix.add(group_id)
        attention = sorted(self._transfer_groups - state)
        if not attention:
            raise ValueError("Xavier direct handoff requires an attention KV group")
        self._state_groups = frozenset(state)
        self._prefix_groups = frozenset(prefix - state)
        self._anchor_group = attention[0]
        lookahead = int(getattr(vllm_config, "num_prefill_lookahead_tokens", 0) or 0)
        # D always computes at least the last prompt token itself (it needs
        # its logits). Multi-module drafters also keep their unverified
        # lookahead off P, as in vLLM's NIXL connector.
        self._handoff_backoff = max(1, lookahead - 1)
        self._hash_block_size = int(
            getattr(kv_cache_config, "hash_block_size", None)
            or vllm_config.cache_config.block_size
        )
        self._hash_lookahead = int(
            getattr(vllm_config, "num_hash_lookahead_tokens", 0) or 0
        )
        logger.info(
            "Xavier grouped direct handoff: role=%s, rank=%s, topology=%s, "
            "groups=%s, block_sizes=%s, kinds=%s, transfer=%s, state=%s, "
            "prefix_cacheable=%s, backoff=%s",
            "producer" if self._kv_transfer_config.is_kv_producer else "consumer",
            self._xavier_config.get("rank", 0),
            (self._tp_size, self._pp_size),
            len(groups),
            self._group_block_sizes,
            kinds,
            sorted(self._transfer_groups),
            sorted(self._state_groups),
            sorted(self._prefix_groups),
            self._handoff_backoff,
        )

    def _expected_handoff_blocks(self, group_id: int, tokens: int) -> int:
        if group_id not in self._transfer_groups:
            return 0
        if group_id in self._state_groups:
            return 1
        return -(-tokens // self._group_block_sizes[group_id])

    def on_new_request(self, request: "Request") -> None:
        hook = getattr(super(), "on_new_request", None)
        if hook is not None:
            hook(request)
        if not (getattr(self, "_grouped_direct", False) and self._is_producer):
            return
        params = getattr(request, "kv_transfer_params", None)
        if not params or not params.get("do_remote_decode"):
            return
        backoff = self._handoff_backoff
        if (
            params.get("_xavier_truncated")
            or request.prompt_token_ids is None
            or request.num_prompt_tokens <= backoff
            or getattr(request, "skip_reading_external_kv", False)
        ):
            # Not truncated: the request hands off nothing and D recomputes.
            return
        # P computes only what D loads; D computes the trailing tokens.
        del request.prompt_token_ids[-backoff:]
        del request._all_token_ids[-backoff:]
        request.num_prompt_tokens -= backoff
        request.max_tokens = 1
        truncate = getattr(request, "truncate_block_hashes", None)
        if truncate is not None:
            truncate(self._hash_block_size, self._hash_lookahead)
        params["_xavier_truncated"] = True

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        if getattr(self, "_grouped_direct", False):
            loaded = self._grouped_loaded_groups.get(request.request_id)
            if loaded is not None:
                # The request's own blocks of every transferred group: vLLM
                # must neither zero them nor replay the sliding window, at
                # allocation and again when the async receive finishes.
                return loaded
        hook = getattr(super(), "get_loaded_kv_cache_group_ids", None)
        if hook is not None:
            return hook(request)
        return tuple(range(len(self._kv_cache_config.kv_cache_groups)))

    def _check_grouped_handoff(
        self, request: "Request", handoff: dict, tokens: int, num_computed_tokens: int
    ) -> Tuple[Optional[str], List[List[int]]]:
        """P's blocks of each group by position, or why D cannot load them."""
        if not isinstance(tokens, int) or tokens >= request.num_prompt_tokens:
            return (
                f"handoff tokens {tokens} >= prompt tokens {request.num_prompt_tokens}",
                [],
            )
        sizes = handoff.get("block_sizes")
        if sizes is not None and list(sizes) != self._group_block_sizes:
            return f"block sizes {sizes} != {self._group_block_sizes}", []
        sent = handoff.get("blocks_by_group")
        groups = len(self._kv_cache_config.kv_cache_groups)
        offsets = handoff.get("block_offsets") or [0] * groups
        if (
            not isinstance(sent, (list, tuple))
            or len(sent) != groups
            or not isinstance(offsets, (list, tuple))
            or len(offsets) != groups
            or not all(type(skip) is int and skip >= 0 for skip in offsets)
            or not all(isinstance(blocks, (list, tuple)) for blocks in sent)
        ):
            return f"expected {groups} block groups", []
        remote = [[0] * skip + list(blocks) for skip, blocks in zip(offsets, sent)]
        for group_id, blocks in enumerate(remote):
            expected = self._expected_handoff_blocks(group_id, tokens)
            if len(blocks) != expected or not all(
                type(block) is int and block >= 0 for block in blocks
            ):
                return f"group {group_id}: expected {expected} blocks", []
            if (
                group_id in self._prefix_groups
                and num_computed_tokens % self._group_block_sizes[group_id]
            ):
                return (
                    f"local hit {num_computed_tokens} not aligned to group "
                    f"{group_id} blocks of {self._group_block_sizes[group_id]}",
                    [],
                )
        return None, remote

    def _claim_grouped_handoff(
        self, request: "Request", params: dict, handoff: dict, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """D side of a grouped handoff: validate, then claim P's ticket."""
        tokens = handoff["tokens"]
        rank, ticket = handoff["rank"], handoff["ticket"]
        reason, remote_groups = self._check_grouped_handoff(
            request, handoff, tokens, num_computed_tokens
        )
        if reason is None:

            async def claim():
                ref = await self._get_transfer_ref()
                return await ref.claim_remote_direct_gpu_v1(rank, ticket)

            if not self._call(claim()):
                reason = "producer ticket expired or released"
        if reason is not None:
            logger.warning(
                "Xavier grouped handoff of %s not loadable (%s); recomputing",
                request.request_id,
                reason,
            )
            if ticket:
                self._release_direct_quietly(rank, ticket)
            params["do_remote_prefill"] = False
            self._requests_need_load.pop(request.request_id, None)
            self._grouped_loaded_groups.pop(request.request_id, None)
            return 0, False
        self._grouped_loaded_groups[request.request_id] = tuple(
            sorted(self._transfer_groups)
        )
        self._requests_need_load[request.request_id] = XavierLoadRequest(
            request.request_id,
            {rank: {}},
            lease=ticket,
            remote_blocks_by_group=remote_groups,
            local_hit_tokens=num_computed_tokens,
        )
        return tokens - num_computed_tokens, True

    def _decline_grouped_load(self, request: "Request") -> None:
        """vLLM took no external tokens, e.g. it kept a local partial-block
        hit: D reads nothing, so release P's claimed ticket now rather than
        when D finishes generating."""
        self._grouped_loaded_groups.pop(request.request_id, None)
        load = self._requests_need_load.get(request.request_id)
        if (
            load is None
            or load.local_transfers_by_group
            or not load.remote_blocks_by_group
        ):
            return
        del self._requests_need_load[request.request_id]
        for rank in load.transfers:
            self._release_direct_quietly(rank, load.lease)
        params = getattr(request, "kv_transfer_params", None)
        if params is not None:
            params["do_remote_prefill"] = False

    def _grouped_local_transfers(
        self,
        load_request: XavierLoadRequest,
        block_ids_by_group: List[List[int]],
        null_positions: Set[Tuple[int, int]],
        num_external_tokens: int,
    ) -> Dict[int, Dict[int, Dict[int, int]]]:
        """Map P's blocks of each group to D's blocks at the same positions."""
        local_hit = load_request.local_hit_tokens
        accepted_tokens = local_hit + num_external_tokens
        transfers: Dict[int, Dict[int, Dict[int, int]]] = {}
        for group_id, local in enumerate(block_ids_by_group):
            if group_id not in self._transfer_groups:
                continue
            remote = load_request.remote_blocks_by_group[group_id]
            if group_id in self._state_groups:
                positions = range(min(1, len(remote), len(local)))
            else:
                size = self._group_block_sizes[group_id]
                # Prefix-cacheable groups keep their locally cached prefix;
                # other groups (sliding windows without prefix caching) were
                # allocated fresh for the whole range D did not compute.
                start = local_hit // size if group_id in self._prefix_groups else 0
                limit = min(len(remote), len(local), -(-accepted_tokens // size))
                positions = range(start, limit)
            mapping = {
                remote[i]: local[i]
                for i in positions
                # 0 is vLLM's null block: freed on P or a placeholder on D.
                if remote[i] > 0
                and local[i] > 0
                and (group_id, i) not in null_positions
            }
            transfers[group_id] = {
                from_rank: dict(mapping) for from_rank in load_request.transfers
            }
        return transfers

    def _finish_grouped_direct(
        self, request: "Request", block_ids: Tuple[List[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        """P side of a grouped handoff: register the request's blocks."""
        from vllm.v1.request import RequestStatus

        getattr(self, "_request_cache_salts", {}).pop(request.request_id, None)
        getattr(self, "_request_mm_keys", {}).pop(request.request_id, None)
        if request.status == RequestStatus.FINISHED_ABORTED:
            return False, None
        params = request.kv_transfer_params
        groups = self._normalize_block_groups(block_ids)
        tokens = len(request.prompt_token_ids) if params.get("_xavier_truncated") else 0
        if tokens and len(groups) != len(self._kv_cache_config.kv_cache_groups):
            logger.warning(
                "Xavier handoff of %s has %s block groups, expected %s",
                request.request_id,
                len(groups),
                len(self._kv_cache_config.kv_cache_groups),
            )
            tokens = 0
        grouped: List[List[int]] = [[] for _ in groups]
        for group_id, ids in enumerate(groups):
            if not tokens:
                break
            expected = self._expected_handoff_blocks(group_id, tokens)
            if len(ids) < expected:
                logger.warning(
                    "Xavier handoff of %s: group %s holds %s blocks, expected %s; "
                    "D recomputes",
                    request.request_id,
                    group_id,
                    len(ids),
                    expected,
                )
                tokens = 0
                break
            grouped[group_id] = list(ids[:expected])
        # One list per group: the RPC pickles it once for all of its layers.
        non_null = [
            [block for block in ids if block > 0] if i in self._transfer_groups else []
            for i, ids in enumerate(grouped)
        ]
        if tokens and not all(non_null[i] for i in self._transfer_groups):
            tokens = 0
        ticket = uuid.uuid4().hex if tokens else ""
        if ticket:

            async def register():
                ref = await self._get_transfer_ref()
                if self._snapshot_shards > 1:
                    # Every TP/PP rank registers its own layers of each group.
                    await ref.register_direct_groups_v1(
                        ticket, request.request_id, non_null
                    )
                else:
                    await ref.register_direct_gpu_v1(
                        ticket,
                        request.request_id,
                        {
                            name: non_null[group_id]
                            for name, group_id in self._layer_group_ids.items()
                            if group_id in self._transfer_groups
                        },
                    )

            try:
                self._call(register())
            except PEER_TRANSIENT_ERRORS:
                raise
            except (RuntimeError, ValueError):
                # Deterministic refusals (e.g. a rank not mapped yet) happen
                # before any rank holds the ticket: D recomputes.
                logger.warning(
                    "Xavier handoff registration of %s failed; D recomputes",
                    request.request_id,
                    exc_info=True,
                )
                ticket = ""
        if not ticket:
            tokens = 0
            grouped = [[] for _ in groups]
        else:
            self._direct_sends.add(request.request_id)
            logger.debug(
                "Register Xavier grouped direct handoff: request=%s tokens=%s "
                "ticket=%s blocks_by_group=%s non_null_by_group=%s",
                request.request_id,
                tokens,
                ticket,
                [len(ids) for ids in grouped],
                [len(ids) for ids in non_null],
            )
        # Sliding windows free their leading blocks (null, ID 0). Send each
        # group without its leading nulls, plus their count, to keep the
        # handoff small for long prompts.
        offsets = []
        for group_id, ids in enumerate(grouped):
            skip = 0
            while skip < len(ids) and ids[skip] == 0:
                skip += 1
            offsets.append(skip)
            grouped[group_id] = ids[skip:]
        return bool(ticket), {
            "do_remote_prefill": True,
            "xavier_direct": {
                "cache_scope": cache_scope(getattr(request, "cache_salt", None)),
                "rank": self._rank,
                "address": self._xavier_config.get("rank_address"),
                "ticket": ticket,
                "blocks": grouped[self._anchor_group] if grouped else [],
                "blocks_by_group": grouped,
                "block_offsets": offsets,
                "block_sizes": self._group_block_sizes,
                "tokens": tokens,
                "topology": (self._tp_size, self._pp_size),
            },
        }

    def _grouped_direct_caches(
        self, kv_caches: Dict[str, torch.Tensor | Sequence[torch.Tensor]]
    ) -> Dict[str, torch.Tensor | Sequence[torch.Tensor]]:
        """Caches of transferred groups, validated as block-major views."""
        kept: Dict[str, torch.Tensor | Sequence[torch.Tensor]] = {}
        seen: Set[tuple] = set()
        for layer, cache in kv_caches.items():
            group_id = self._layer_group_ids.get(self._base_layer_name(layer))
            if group_id is None or group_id not in self._transfer_groups:
                continue
            duplicate = False
            for name, tensor in self._iter_kv_tensors(layer, cache):
                try:
                    if tensor.ndim < 2:
                        # vLLM passes raw backing storage for caches without
                        # per-layer views; their blocks cannot be addressed.
                        raise ValueError("not a per-layer cache view")
                    view = self._cache_block_view(name, tensor)
                except ValueError as error:
                    raise ValueError(
                        f"Xavier direct handoff needs block-major KV caches; layer "
                        f"{name} of group {group_id} has shape {tuple(tensor.shape)} "
                        f"for {self._num_cache_blocks} blocks"
                    ) from error
                # Within a group, the same view under two names (shared
                # caches) is transferred once. Groups overlay one allocation
                # with distinct block IDs, so views of different groups stay.
                key = (
                    group_id,
                    view.data_ptr(),
                    tuple(view.shape),
                    tuple(view.stride()),
                    view.dtype,
                )
                if key in seen:
                    duplicate = True
                    continue
                seen.add(key)
            if not duplicate:
                kept[layer] = cache
        return kept

    def bind_kv_cache_manager(self, kv_cache_manager):
        hook = getattr(super(), "bind_kv_cache_manager", None)
        if hook is not None:
            hook(kv_cache_manager)
        self._kv_cache_manager = kv_cache_manager

    def _order_snapshot_sessions(self):
        manager = getattr(self, "_kv_cache_manager", None)
        policy = getattr(self, "_session_cache", None)
        if manager is None or policy is None or not self._shared_snapshots:
            return
        task = self._session_refresh
        if task is None:
            if time.monotonic() < self._session_refresh_at or not policy.chains:
                return
            self._session_refresh_at = time.monotonic() + 0.1
            queried = dict(policy.chains)

            async def phases():
                tracker = await self._get_tracker_ref()
                return queried, await tracker.get_cache_sessions(list(queried))

            if self._loop is None:
                self._loop = acquire_actor_loop()
            task = self._session_refresh = self._loop.create_task(
                asyncio.wait_for(phases(), timeout=1.0)
            )
        if not task.done():
            # Progress the existing actor loop without waiting for the tracker.
            self._call(asyncio.sleep(0))
        if task.done():
            self._session_refresh = None
            try:
                queried, states = task.result()
                moved = policy.order(manager.block_pool, states, queried=queried)
                logger.debug("Xavier session retention: waiting_blocks=%d", moved)
            except Exception:
                self._session_refresh_at = time.monotonic() + 1.0
                logger.debug("Xavier session retention unavailable", exc_info=True)

    def _close_snapshot_receiver(self) -> None:
        receiver = getattr(self, "_snapshot_receiver", None)
        if receiver is not None:
            self._snapshot_receiver = None
            receiver.close()

    def shutdown(self):
        XavierConnector._close_snapshot_receiver(self)
        try:
            XavierConnector._shutdown_connector(self)
        finally:
            # Surface a failed CUDA fence only after cleaning up both loops.
            for job in self.__dict__.pop("_snapshot_jobs", {}):
                job.result()

    def _shutdown_connector(self) -> None:
        if getattr(self, "_async_snapshot_load", False):
            self._snapshot_candidates.clear()
            # Positive hits can be parked waiting for destination allocation.
            # Only leases not yet handed to a worker remain in this map.
            for req_id, request in list(self._leased_requests.items()):
                del self._leased_requests[req_id]
                self._requests_need_load.pop(req_id, None)
                self._release_lease_quietly(request)
        task = getattr(self, "_session_refresh", None)
        if task is not None:
            self._session_refresh = None
            task.cancel()
            self._call(asyncio.gather(task, return_exceptions=True))
        for request_id in list(getattr(self, "_pending_prefetch_lookups", ())):
            self._cancel_prefetch_lookup(request_id)
        for task in self.__dict__.get("_lookup_batch_tasks", ()):
            if not task.done():
                task.cancel()
        batch_task = self.__dict__.pop("_lookup_batch_task", None)
        if batch_task is not None and not batch_task.done():
            batch_task.cancel()
        self.__dict__.pop("_lookup_batch_tasks", None)
        for entry in self.__dict__.pop("_lookup_batch_queue", []):
            if not entry[3].done():
                entry[3].cancel()
        XavierConnector._close_shard_stage(self)
        directory = getattr(self, "_local_directory", None)
        if directory is not None:
            directory.close()
            self._local_directory = None
        try:
            if self._loop is None:
                arena = getattr(self, "_gpu_export_arena", None)
                if arena is not None:
                    arena.close()
                    self._gpu_export_arena = None
                return
            if getattr(self, "_gpu_load_jobs", None):
                results = self._call(
                    asyncio.gather(*self._gpu_load_jobs, return_exceptions=True)
                )
                for result in results:
                    if isinstance(result, BaseException):
                        logger.warning(
                            "Xavier GPU load failed during shutdown",
                            exc_info=(type(result), result, result.__traceback__),
                        )
                self._gpu_load_jobs.clear()
            late = getattr(self, "_late_shard_loads", set()) | getattr(
                self, "_pending_shard_releases", set()
            )
            if late:
                _, pending = self._call(
                    asyncio.wait(late, timeout=_HOST_SHARD_CLEANUP_TIMEOUT)
                )
                if pending:
                    logger.warning(
                        "Xavier shutdown has %d outstanding host KV tasks", len(pending)
                    )
            if getattr(self, "_ipc_export_jobs", None):
                try:
                    self._poll_ipc_exports(wait=True)
                except Exception:
                    logger.warning(
                        "Xavier IPC export failed during shutdown", exc_info=True
                    )
            arena = getattr(self, "_gpu_export_arena", None)
            if arena is not None:
                try:
                    if self._transfer_ref is not None:
                        self._call(
                            self._transfer_ref.close_snapshot_export_source_v1(
                                arena.source
                            )
                        )
                finally:
                    arena.close()
                    self._gpu_export_arena = None
            if getattr(self, "_gpu_cache_mapped", False):
                try:
                    transfer = self.__dict__.get("_gpu_worker_ref", self._transfer_ref)
                    self._call(transfer.close_gpu_caches_v1())
                except Exception:
                    logger.warning(
                        "Failed to close Xavier GPU caches during shutdown; continuing",
                        exc_info=True,
                    )
        finally:
            try:
                # A timed-out restore may still own a view of a receive lane.
                uploader = getattr(self, "_shard_uploader", None)
                if uploader is not None:
                    uploader.shutdown()
                    self._shard_uploader = None
                for name in ("_local_read", "_prefetch_buffer", "_foreground_read"):
                    local_read = getattr(self, name, None)
                    if local_read is not None:
                        local_read.close()
                        setattr(self, name, None)
                for lane in self.__dict__.pop("_local_read_lanes", {}).values():
                    if lane is not None:
                        lane.close()
            finally:
                if self._loop is not None:
                    try:
                        release_actor_loop(self._loop)
                    finally:
                        self._loop = None

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        if not getattr(self, "_prefetch_shards", False):
            return XavierConnector._start_load_kv(self, forward_context)
        # Running the shared loop for a reservation can also wake an older
        # read. Keep all asynchronous shard uploads out of this callback.
        self._shard_io_ready.clear()
        try:
            if self._shard_reservations:
                self._call(_turn_loop())
            XavierConnector._start_load_kv(self, forward_context)
        finally:
            self._shard_io_ready.set()

    async def _wait_for_shard_io(self) -> None:
        # A waiter woken at the end of one callback may first run in the next.
        while not self._shard_io_ready.is_set():
            await self._shard_io_ready.wait()

    def _start_load_kv(self, forward_context: "ForwardContext") -> None:
        # Packing may overlap logits/sampling on the model stream. Before the
        # next forward or KV load can overwrite source slots, finish those reads.
        # Only the GPU gather is fenced; D2H and publication remain independent.
        fence = getattr(self, "_gpu_export_fence", None)
        if fence is not None:
            assert self._packed_gather is not None
            torch.cuda.current_stream(self._packed_gather.device).wait_event(fence)
            self._gpu_export_fence = None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, XavierConnectorMetadata)
        self._direct_sends.update(metadata.direct_sends)
        if (
            getattr(metadata, "idle_snapshot_poll", False)
            and self._snapshot_jobs
            and not metadata.load_requests
        ):
            # No forward or new transfer this step. Yield the GIL to the
            # receiver instead of spinning EngineCore until the next RPC.
            wait(self._snapshot_jobs, timeout=0.001)
        if not self._is_consumer or not metadata.load_requests:
            return

        if getattr(self, "_gpu_budget", None) is not None:
            self._call(self._submit_gpu_requests(metadata.load_requests))
            return

        load_requests = []
        for load in metadata.load_requests:
            if getattr(load, "async_snapshot", False):
                job = self._submit_snapshot_load(load)
                self._snapshot_jobs[job] = load.request_id
            else:
                load_requests.append(load)
        if getattr(self, "_prefetch_shards", False):
            prefetches = [load for load in load_requests if load.prefetch_shards]
            if prefetches:
                self._call(self._submit_shard_prefetches(prefetches))
                load_requests = [
                    load for load in load_requests if not load.prefetch_shards
                ]
        load_failed = False
        try:
            if self._registered_kv_caches:
                for request in load_requests:
                    self._load_request_blocks(request)
            else:
                layers = getattr(forward_context, "no_compile_layers", {}) or {}
                for layer_name, layer in layers.items():
                    kv_layer = getattr(layer, "kv_cache", None)
                    if kv_layer is not None:
                        for request in load_requests:
                            self._load_layer_blocks(layer_name, kv_layer, request)
        except BaseException:
            load_failed = True
            raise
        finally:
            release_error = None
            for request in load_requests:
                if request.lease:
                    try:
                        self._call(self._release_load_request(request))
                    except Exception as error:
                        logger.warning(
                            "Failed to release Xavier snapshot lease", exc_info=True
                        )
                        # The release was already retried. Its owner may still
                        # be reachable later; the read itself completed, so do
                        # not stop the engine for it.
                        if not isinstance(error, PEER_TRANSIENT_ERRORS):
                            release_error = release_error or error
            if release_error is not None and not load_failed:
                raise release_error

    def _submit_snapshot_load(self, load: XavierLoadRequest) -> Future:
        receiver = self._snapshot_receiver
        try:
            if (
                receiver is not None
                and load.local_transfers_by_group.get(0)
                and not torch.cuda.is_current_stream_capturing()
            ):
                return receiver.submit(load)
        except Exception:
            logger.warning(
                "Cannot submit Xavier snapshot load: %s", load.request_id, exc_info=True
            )
        # No write was queued. Fail just this receive and let the rest of the
        # batch proceed. Once queued, only the receiver may release the lease.
        self._release_lease_quietly(load)
        failed: Future = Future()
        failed.set_result(False)
        return failed

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        sent = set()
        self._poll_ipc_exports()
        if getattr(self, "_shard_stage", None) is not None:
            self._poll_shard_stages()
        if getattr(self, "_snapshot_shards", 1) > 1 and self._is_producer:
            sent = self._finish_shard_drains()
        if self._direct_handoff and self._is_producer and self._direct_sends:
            assert self._transfer_ref is not None
            transfer = self.__dict__.get("_gpu_worker_ref", self._transfer_ref)
            sent = self._call(transfer.poll_direct_gpu_v1())
            self._direct_sends.difference_update(sent)
        received = set()
        for job in list(getattr(self, "_snapshot_jobs", ())):
            if job.done():
                request_id = self._snapshot_jobs.pop(job)
                if not job.result():
                    self._failed_shard_loads.add(request_id)
                received.add(request_id)
        if not (
            self._gpu_load_jobs
            or getattr(self, "_late_shard_loads", None)
            or getattr(self, "_pending_shard_releases", None)
        ):
            return sent, received
        # Pump responses on the shared actor loop without waiting for any RPC.
        # CUDA writes and lease cleanup progress in the independent actor process.
        self._call(_turn_loop())
        for task in list(self._gpu_load_jobs):
            if task.done():
                self._invalid_block_ids.update(task.result() or ())
                request_ids = self._gpu_load_jobs.pop(task)
                received.update(request_ids)
                for request_id in request_ids:
                    logger.debug(
                        "Finished Xavier async KV load: request=%s", request_id
                    )
        # Include aborted requests: vLLM retains their destination blocks until
        # finished_recving arrives. Never cancel writes or report them early.
        # If the last request aborts while a load is pending, an idle EngineCore
        # may not poll again until new work arrives. Destination reclamation then
        # waits for that step; actor-side writes and lease release still progress.
        return sent, received

    def get_transfer_results(self, finished_req_ids: set[str]):
        results = super().get_transfer_results(finished_req_ids)
        failed = getattr(self, "_failed_shard_loads", None)
        if failed:
            results.failed_recving.update(failed)
            failed.clear()
        return results

    def get_block_ids_with_load_errors(self) -> set[int]:
        invalid = self._invalid_block_ids
        self._invalid_block_ids = set()
        return invalid

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def register_kv_caches(
        self, kv_caches: Dict[str, torch.Tensor | Sequence[torch.Tensor]]
    ):
        XavierConnector._close_snapshot_receiver(self)
        # A completed but unpolled write targeted the previous registration.
        # Report it as a failed receive with its normal completion, so vLLM
        # cannot publish an unwritten prefix in the replacement cache.
        for job, request_id in getattr(self, "_snapshot_jobs", {}).items():
            job.result()
            self._failed_shard_loads.add(request_id)
        if self._snapshot_shards > 1:
            self._snapshot_shard = self._current_snapshot_shard()
        # Every TP rank in every pipeline stage owns one shard of each block.
        # Shard-qualified layer names keep ranks apart in the replica's store. A
        # block is published only once all of its shards have been staged.
        # Caches rebuilt by vLLM after a prefix hit (ring buffers, replayed
        # sliding windows) are not content-addressed and stay local.
        kv_caches = self._registered_kv_caches = {
            self._shard_layer_name(layer): cache
            for layer, cache in kv_caches.items()
            if self._is_store_group(self._layer_group_ids.get(layer, 0))
        }
        if getattr(self, "_grouped_direct", False):
            kv_caches = self._registered_kv_caches = self._grouped_direct_caches(
                kv_caches
            )
        if self._shared_snapshots:
            # Layers that share another layer's cache alias the same tensor.
            # Transfer each tensor once, under the name its cache group lists.
            unique: Dict[int, str] = {}
            for name, cache in kv_caches.items():
                if isinstance(cache, torch.Tensor):
                    listed = self._base_layer_name(name) in self._layer_group_ids
                    if id(cache) not in unique or (
                        listed
                        and self._base_layer_name(unique[id(cache)])
                        not in self._layer_group_ids
                    ):
                        unique[id(cache)] = name
            kept = set(unique.values())
            kv_caches = self._registered_kv_caches = {
                name: cache
                for name, cache in kv_caches.items()
                if not isinstance(cache, torch.Tensor) or name in kept
            }
        if (
            sys.platform == "linux"
            and self._gpu_budget is None
            and not self._direct_handoff
            and self._snapshot_shards == 1
        ):
            devices = {
                tensor.device
                for layer, cache in kv_caches.items()
                for _, tensor in self._iter_kv_tensors(layer, cache)
                if tensor.is_cuda
            }
            if devices:
                # Two GPU copies can briefly coexist during packing. Leave
                # headroom for graph capture, activations and allocator segments.
                free = min(torch.cuda.mem_get_info(device)[0] for device in devices)
                self._ipc_export_budget = min(_MAX_PENDING_EXPORT_BYTES, free // 8)
                try:
                    from ...xavier.backends.torch.packed_gather import PackedGather

                    caches = {
                        name: block_major_view(tensor, self._num_cache_blocks)
                        for layer, cache in kv_caches.items()
                        for name, tensor in self._iter_kv_tensors(layer, cache)
                    }
                    self._packed_gather = PackedGather.try_create(
                        caches,
                        {name: self._get_layer_group_id(name) for name in caches},
                    )
                    if self._packed_gather is not None:
                        self._packed_gather.warmup()
                        if (
                            self._packed_gather.row_bytes <= _MAX_EXPORT_BYTES
                            and self._ipc_export_budget >= 2 * _MAX_EXPORT_BYTES
                        ):
                            from ...xavier.backends.torch.gpu_export import (
                                GPUExportArena,
                            )

                            self._gpu_export_arena = GPUExportArena(
                                _MAX_EXPORT_BYTES,
                                self._ipc_export_budget // _MAX_EXPORT_BYTES,
                                self._packed_gather.device,
                            )
                except Exception:
                    self._packed_gather = None
                    logger.warning(
                        "Fused Xavier export unavailable; using per-layer gathers",
                        exc_info=True,
                    )
        schema = {
            name: (
                tuple(self._cache_block_view(layer, tensor).shape[1:]),
                tensor.dtype,
            )
            for layer, cache in self._registered_kv_caches.items()
            for name, tensor in self._iter_kv_tensors(layer, cache)
        }
        if self._snapshot_shards > 1 and schema and self._shared_snapshots:
            # A TP rank exposes its caches as one packed row per block. The
            # row's name carries the layout, so replicas whose ranks pack
            # different caches never exchange rows.
            caches = {
                name: block_major_view(tensor, self._num_cache_blocks)
                for layer, cache in self._registered_kv_caches.items()
                for name, tensor in self._iter_kv_tensors(layer, cache)
            }
            layout = []
            row_bytes = 0
            for name, tensor in caches.items():
                shape = tuple(tensor.shape[1:])
                nbytes = math.prod(shape) * tensor.element_size()
                layout.append((name, shape, tensor.dtype, row_bytes, nbytes))
                row_bytes += nbytes
            digest = xxhash.xxh64(
                repr(
                    [
                        (self._base_layer_name(name), shape, str(dtype))
                        for name, shape, dtype, _, _ in layout
                    ]
                ).encode()
            ).hexdigest()
            self._shard_rows = _ShardRows(
                self._shard_layer_name(f"rows-{digest}"), caches, layout, row_bytes
            )
            schema = {self._shard_rows.layer: ((row_bytes,), torch.uint8)}

        self._kv_schema = XavierKVSchema(self._block_size, schema, self._cache_dtype)
        if not self._has_recurrent_cache and not getattr(
            self, "_grouped_direct", False
        ):
            self._cpu_export_block_bytes = self._cache_export_block_bytes()
        if getattr(self, "_async_snapshot_load", False):
            devices = {
                tensor.device
                for layer, cache in kv_caches.items()
                for _, tensor in self._iter_kv_tensors(layer, cache)
            }
            if len(devices) == 1 and next(iter(devices)).type == "cuda":
                try:
                    self._snapshot_receiver = _SnapshotReceiver(
                        self, next(iter(devices))
                    )
                    self._kv_schema.async_snapshot_ready = True
                except Exception:
                    logger.warning(
                        "Cannot start Xavier snapshot receiver", exc_info=True
                    )
        cache_groups = {
            layer_name: self._get_layer_group_id(layer_name)
            for layer_name in self._registered_kv_caches
        }
        logger.debug(
            "Xavier V1 registered KV caches: rank=%s, shard=%s/%s, layers=%s, "
            "groups=%s, store_groups=%s, block_size=%s",
            self._rank,
            self._snapshot_shard,
            self._snapshot_shards,
            list(self._registered_kv_caches),
            cache_groups,
            "all" if self._store_group_ids is None else sorted(self._store_group_ids),
            self._block_size,
        )

    def get_handshake_metadata(self):
        return self._kv_schema

    def set_xfer_handshake_metadata_pp_aware(self, metadata):
        expected = {
            (stage, rank)
            for stage in range(self._pp_size)
            for rank in range(self._tp_size)
        }
        if metadata.keys() != expected:
            raise ValueError("Xavier KV schema requires every pipeline and tensor rank")
        self.set_xfer_handshake_metadata(
            {
                stage * self._tp_size + rank: schema
                for (stage, rank), schema in metadata.items()
            }
        )

    def set_xfer_handshake_metadata(self, metadata):
        if len(metadata) != self._snapshot_shards or any(
            schema is None for schema in metadata.values()
        ):
            raise ValueError(
                f"Xavier KV schema requires one worker per TP rank and pipeline stage; expected "
                f"{self._snapshot_shards}, got {len(metadata)}"
            )
        schemas = list(metadata.values())
        first = schemas[0]
        if len(schemas) == 1 and not self._direct_handoff:
            self._kv_schema = first
            # A worker without a usable stream/thread retains synchronous loads.
            self._snapshot_block_bytes = 0
            if getattr(self, "_async_snapshot_load", False) and getattr(
                first, "async_snapshot_ready", False
            ):
                self._snapshot_block_bytes = sum(
                    math.prod(shape) * dtype.itemsize
                    for shape, dtype in first.layers.values()
                )
            return
        layers: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}
        for schema in schemas:
            if (schema.block_size, schema.cache_dtype) != (
                first.block_size,
                first.cache_dtype,
            ) or layers.keys() & schema.layers.keys():
                raise ValueError(
                    "Inconsistent Xavier KV schemas across snapshot shards"
                )
            layers.update(schema.layers)
        self._kv_schema = XavierKVSchema(first.block_size, layers, first.cache_dtype)
        if self._direct_handoff and self._xavier_config.get("block_tracker_uid"):
            self._call(self._report_direct_kv_dtypes(self._kv_schema))

    async def _report_direct_kv_dtypes(self, schema: XavierKVSchema) -> None:
        # Report once from the scheduler after all TP/PP shards have registered.
        # The transfer actor does not exist until all replicas finish loading.
        tracker = await self._get_tracker_ref()
        # Packed FP8 formats share uint8 storage. Compare the read encoding
        # separately, and only when both sides know it.
        encoding = {
            "fp8": "fp8_e4m3",
            "fp8_e4m3": "fp8_e4m3",
            "fp8_e5m2": "fp8_e5m2",
        }.get(schema.cache_dtype)
        dtypes = {name: str(dtype) for name, (_, dtype) in schema.layers.items()}
        await tracker.register_direct_kv_dtypes(
            self._rank, self._xavier_config["role"], dtypes, encoding
        )

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        # This callback runs inside attention and CUDA graph capture/replay.
        # Export registered caches in wait_for_save, outside the model forward,
        # using the current metadata rather than capture-time request IDs.
        return

    def wait_for_save(self):
        if self._direct_handoff and self._is_producer:
            metadata = self._get_connector_metadata()
            if metadata.direct_store:
                self._call(self._ensure_gpu_cache_mapping())
                torch.cuda.synchronize()
            return
        if not self._is_producer:
            return
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, XavierConnectorMetadata)
        pending = metadata.store_requests
        drains: List[XavierStoreRequest] = []
        if getattr(self, "_snapshot_shards", 1) > 1:
            if (
                getattr(self, "_live_shards", False)
                and pending
                and "_shard_gpu_state" not in self.__dict__
            ):

                async def register():
                    await self._ensure_shard_gpu(await self._get_transfer_ref())

                self._call(register())
            self._accept_shard_drains(metadata)
            drains = self._shard_drain_requests()
        if not pending and not drains:
            return
        if getattr(self, "_snapshot_shards", 1) > 1:
            # The replica has no schema, and its snapshot backend may not
            # exist, until every rank has registered its shard. Blocks skipped
            # here are staged when a later request repeats them.
            if not getattr(self, "_kv_schema_complete", False) and not self._call(
                self._register_kv_schema()
            ):
                return
            self._shard_drain_pass = True
            # Finished requests first: they hold blocks the scheduler wants
            # back, while running requests keep theirs.
            if self._save_shard_blocks(drains + pending):
                return
            if not pending:
                return  # get_finished releases the drains.
        self._poll_ipc_exports()
        keys = {key for request in pending for key in request.block_hashes}
        pending_keys = {
            key for keys, _, _ in self._ipc_export_jobs.values() for key in keys
        }
        if keys.issubset(pending_keys):
            return
        # Only this worker writes its actor's snapshots. Publication reports
        # every eviction; successful keys need no per-request control RPC.
        # Periodic authoritative refresh also repairs discovery after recovery.
        if time.monotonic() < self._export_refresh_at and keys.issubset(
            self._exported_keys
        ):
            return
        if time.monotonic() < self._export_refresh_at and (
            keys - self._exported_keys
        ).issubset(pending_keys):
            return
        # New content cannot require authoritative recovery of a mirrored
        # hit. Avoid a readiness RPC on every cold prefill; existing keys
        # still use the periodic refresh above and below.
        ready = None
        if self._export_refresh_at:
            if time.monotonic() >= self._export_refresh_at and (
                keys & self._exported_keys
            ):
                # Cold traffic may reuse a small published prefix. Repair
                # its authoritative publication once per refresh interval,
                # rather than leaving the deadline expired and querying on
                # every subsequent cold request.
                self._call(self._register_blocks(pending))
            if time.monotonic() < self._export_refresh_at:
                ready = (keys & self._exported_keys) | pending_keys
            elif not (keys & self._exported_keys):
                ready = pending_keys.copy()
        if ready is not None and keys.issubset(ready):
            return
        missing = (
            self._missing_store_requests(pending, ready)
            if ready is not None
            else self._call(self._filter_store_requests(pending))
        )
        if self._gpu_export_arena is not None:
            # Ordinary replica snapshots are optional. Admit only what the
            # owned arena and byte budget can hold, without waiting for D2H
            # or gathering payloads that will immediately need backpressure.
            # Skipped blocks remain eligible for a later request to export.
            missing = self._admit_cpu_exports(missing)
            if missing:
                nbytes = self._cpu_export_size(missing)
                batches = list(self._cpu_export_batches(missing, gpu_only=True))
                self._enqueue_ipc_export(batches, nbytes)
            return
        if missing and self._can_queue_ipc_export(missing):
            nbytes = self._cpu_export_size(missing)
            if (
                nbytes + sum(entry[1] for entry in self._ipc_export_jobs.values())
                > self._ipc_export_budget
            ):
                self._poll_ipc_exports(wait=True)
                missing = self._call(self._filter_store_requests(pending))
                nbytes = self._cpu_export_size(missing)
            # Gather every source before returning to vLLM. Later engine
            # steps may preempt requests or reuse their original GPU slots.
            batches = list(self._cpu_export_batches(missing, gpu_only=True))
            self._enqueue_ipc_export(batches, nbytes)
            return
        if self._ipc_export_jobs:
            self._poll_ipc_exports(wait=True)
            missing = self._call(self._filter_store_requests(pending))
        if missing and self._snapshot_shards > 1:
            missing = self._admit_shard_stages(missing)
        if missing:
            self._stage_missing_registered_layers(missing)
        # Re-publish all requested keys, including reused snapshots. This
        # refreshes discovery and retries a failed tracker registration
        # without copying already published KV payloads again.
        self._call(self._register_blocks(pending))

    def may_load_async(self, request: "Request") -> bool:
        if getattr(self, "_prefetch_shards", False):
            return (
                self._is_consumer
                and request.num_computed_tokens == 0
                and not self._has_shard_prefetch_attempt(request)
                and not getattr(request, "resumable", False)
                and _can_read_prefix(request)
                and request.num_prompt_tokens > self._block_size
            )
        if getattr(self, "_async_snapshot_lookup", False):
            return (
                self._is_consumer
                and request.num_computed_tokens == 0
                and not getattr(request, "resumable", False)
                and _can_read_prefix(request)
                and request.num_prompt_tokens > self._block_size
            )
        hook = getattr(super(), "may_load_async", None)
        if hook is not None:
            return hook(request)
        params = getattr(request, "kv_transfer_params", None)
        return bool(params and params.get("do_remote_prefill"))

    def _has_shard_prefetch_attempt(self, request: "Request") -> bool:
        return self._shard_prefetch_attempted.get(request.request_id) == getattr(
            request, "num_preemptions", 0
        )

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        self._order_snapshot_sessions()
        mm_keys = self._mm_hash_keys(getattr(request, "mm_features", None))
        if (
            getattr(request, "lora_request", None)
            or getattr(request, "prompt_embeds", None) is not None
            or (mm_keys and not self._shared_snapshots)
        ):
            raise ValueError(
                "Xavier V1 does not support LoRA or embedding prompts; multimodal "
                "prompts require replicas sharing snapshots"
            )
        if self._direct_handoff:
            params = getattr(request, "kv_transfer_params", None) or {}
            handoff = params.get("xavier_direct")
            if handoff is not None:
                validate_handoff_scope(handoff, getattr(request, "cache_salt", None))
            if (
                self._has_recurrent_cache
                and self._is_producer
                and params.get("do_remote_decode")
            ):
                if (
                    not params.get("_xavier_truncated")
                    and request.num_prompt_tokens > 1
                ):
                    request.prompt_token_ids.pop()
                    request._all_token_ids.pop()
                    request.num_prompt_tokens -= 1
                    request.max_tokens = 1
                    params["_xavier_truncated"] = True
                return 0, False
            if self._is_producer and self._history_enabled:
                previous = self._requests_need_load.get(request.request_id)
                if previous is not None:
                    if previous.local_transfers_by_group:
                        raise RuntimeError("History load already allocated")
                    self._requests_need_load.pop(request.request_id)
                    self._call(self._release_history_request(previous.lease))
                tokens = max(len(request.prompt_token_ids) - 1, 0)
                # A local prefix hit can leave only a partial final block.
                # Restoring that tiny tail costs more actor/layer work than
                # computing it. Keep the local-cache fast path free of RPCs.
                if tokens - num_computed_tokens < self._block_size:
                    return 0, False
                start = num_computed_tokens // self._block_size
                hashes = self._build_xavier_hashes(
                    request.prompt_token_ids[:tokens],
                    getattr(request, "cache_salt", None),
                )[start:]
                lease = "history:" + uuid.uuid4().hex

                async def reserve():
                    ref = await self._get_transfer_ref()
                    return await ref.reserve_direct_history_v1(
                        lease, [key for key, _ in hashes]
                    )

                matched = self._call(reserve())
                if not matched:
                    return 0, False
                self._requests_need_load[request.request_id] = XavierLoadRequest(
                    request.request_id,
                    {self._rank: {key: start + i for i, key in enumerate(matched)}},
                    lease=lease,
                    local_hit_tokens=num_computed_tokens,
                )
                return (
                    min(len(matched) * self._block_size, tokens - num_computed_tokens),
                    True,
                )
            if not self._is_consumer:
                return 0, False
            if handoff is None:
                raise ValueError("Missing direct Xavier handoff metadata")
            if params.get("do_remote_prefill") is False:
                # A preempted decode recomputes its prompt AND generated tokens.
                # Its single-use producer ticket was consumed at allocation.
                return 0, False
            tokens = handoff["tokens"]
            rank, ticket = handoff["rank"], handoff["ticket"]
            if tuple(handoff.get("topology", (1, 1))) != (
                getattr(self, "_tp_size", 1),
                getattr(self, "_pp_size", 1),
            ):
                if ticket:
                    self._release_direct_quietly(rank, ticket)
                params["do_remote_prefill"] = False
                return 0, False
            if tokens <= num_computed_tokens:
                if ticket:
                    self._release_direct_quietly(rank, ticket)
                params["do_remote_prefill"] = False
                return 0, False

            remote_groups = handoff.get("blocks_by_group", [])
            if getattr(self, "_grouped_direct", False):
                return self._claim_grouped_handoff(
                    request, params, handoff, num_computed_tokens
                )
            if self._has_recurrent_cache or remote_groups:
                expected_blocks = (tokens + self._block_size - 1) // self._block_size
                valid_groups = (
                    isinstance(remote_groups, (list, tuple))
                    and len(remote_groups) == len(self._kv_cache_config.kv_cache_groups)
                    and all(
                        isinstance(group, (list, tuple))
                        and len(group)
                        == (1 if i in self._recurrent_groups else expected_blocks)
                        and all(type(block) is int and block >= 0 for block in group)
                        for i, group in enumerate(remote_groups)
                    )
                )
                if not valid_groups:
                    logger.warning(
                        "Incompatible Xavier cache groups; recomputing request %s",
                        request.request_id,
                    )
                    params["do_remote_prefill"] = False
                    self._requests_need_load.pop(request.request_id, None)
                    return 0, False

            async def claim():
                ref = await self._get_transfer_ref()
                return await ref.claim_remote_direct_gpu_v1(rank, ticket)

            if not self._call(claim()):
                params["do_remote_prefill"] = False
                self._requests_need_load.pop(request.request_id, None)
                return 0, False
            start = num_computed_tokens // self._block_size
            blocks = handoff["blocks"]
            self._requests_need_load[request.request_id] = XavierLoadRequest(
                request.request_id,
                {rank: {block: i for i, block in enumerate(blocks) if i >= start}},
                lease=ticket,
                remote_blocks_by_group=remote_groups,
                local_hit_tokens=num_computed_tokens,
            )
            return tokens - num_computed_tokens, True
        prefetch_shards = False
        async_lookup = False
        if getattr(self, "_prefetch_shards", False):
            prefetch_shards = self.may_load_async(request)
            if not prefetch_shards:
                # Host snapshot loads must use the asynchronous receive path
                # so a failed load can be reported before the request runs.
                self._cancel_prefetch_lookup(request.request_id)
                self._shard_prefetch_lookups.pop(request.request_id, None)
                return 0, False
            lookup = self._shard_prefetch_lookups.get(request.request_id)
            if (
                prefetch_shards
                and lookup is not None
                and lookup.local_tokens == num_computed_tokens
                and time.monotonic() < lookup.retry_at
            ):
                return lookup.external_tokens, lookup.external_tokens > 0
            self._shard_prefetch_lookups.pop(request.request_id, None)
        elif getattr(self, "_async_snapshot_lookup", False):
            # A failed asynchronous receive retries with local computation.
            if getattr(
                self, "_async_snapshot_load", False
            ) and self._has_shard_prefetch_attempt(request):
                return 0, False
            async_lookup = self.may_load_async(request)
            if async_lookup:
                cached = self._snapshot_lookup_cache.get(request.request_id)
                if cached is not None:
                    if (
                        cached.local_tokens == num_computed_tokens
                        and time.monotonic() < cached.retry_at
                    ):
                        return self._select_snapshot_load(request.request_id, cached)
                    self._snapshot_lookup_cache.pop(request.request_id, None)
            else:
                # Resumable or prefix-skipping requests keep the synchronous
                # probe, matching the TP prefetch path.
                self._cancel_prefetch_lookup(request.request_id)
                self._snapshot_lookup_cache.pop(request.request_id, None)

        external_tokens, asynchronous = self._match_snapshot_prefix(
            request,
            num_computed_tokens,
            mm_keys,
            prefetch_shards=prefetch_shards,
            async_lookup=async_lookup,
        )
        if prefetch_shards and external_tokens is not None:
            self._shard_prefetch_lookups[request.request_id] = _PrefetchLookup(
                num_computed_tokens,
                external_tokens,
                time.monotonic() + _PREFETCH_LOOKUP_INTERVAL,
            )
        elif async_lookup and external_tokens is not None:
            # Keep a positive match while the request is parked waiting for KV
            # blocks; a miss keeps the short revalidation interval.
            ttl = (
                _ASYNC_LOOKUP_CACHE_TTL
                if external_tokens > 0
                else _PREFETCH_LOOKUP_INTERVAL
            )
            cached = _PrefetchLookup(
                num_computed_tokens,
                external_tokens,
                time.monotonic() + ttl,
                can_overlap=asynchronous,
            )
            self._snapshot_lookup_cache[request.request_id] = cached
            return self._select_snapshot_load(request.request_id, cached)
        return external_tokens, asynchronous

    def _select_snapshot_load(
        self, request_id: str, lookup: _PrefetchLookup
    ) -> tuple[int, bool]:
        # Cache the reservation and locality, but recheck live decode work on
        # each admission attempt. Allocation freezes the decision for the worker.
        load = self._requests_need_load.get(request_id)
        if load is None:
            return 0, False
        if not lookup.can_overlap:
            return lookup.external_tokens, False
        load.async_snapshot = any(
            other_id != request_id
            and getattr(getattr(other, "status", None), "name", None) == "RUNNING"
            and not getattr(other, "is_prefill_chunk", True)
            and other.num_computed_tokens >= other.num_prompt_tokens
            # Pending outputs can still stall behind a synchronous restore.
            # Protect the last decode until the scheduler retires the request.
            and other.num_output_tokens > 0
            for other_id, other in self._snapshot_candidates.items()
        )
        return lookup.external_tokens, load.async_snapshot

    def _match_snapshot_prefix(
        self,
        request: "Request",
        num_computed_tokens: int,
        mm_keys: tuple,
        *,
        prefetch_shards: bool,
        async_lookup: bool = False,
    ) -> tuple[int | None, bool]:
        self._requests_need_load.pop(request.request_id, None)
        previous = self._leased_requests.pop(request.request_id, None)
        if previous is not None:
            self._release_lease_quietly(previous)
        if not self._is_consumer:
            return 0, False

        def lookup():
            return self._find_snapshot_prefix(
                request,
                num_computed_tokens,
                mm_keys,
                live_shards=prefetch_shards and getattr(self, "_live_shards", False),
            )

        if prefetch_shards or async_lookup:
            ready, match = self._poll_prefetch_lookup(
                request.request_id, num_computed_tokens, lookup
            )
            if not ready:
                return None, False
        else:
            self._cancel_prefetch_lookup(request.request_id)
            depth = self.__dict__.get("_sync_lookup_active", 0) + 1
            self.__dict__["_sync_lookup_active"] = depth
            try:
                match = self._call(lookup())
            finally:
                if depth <= 1:
                    self.__dict__.pop("_sync_lookup_active", None)
                else:
                    self.__dict__["_sync_lookup_active"] = depth - 1
        if match is None:
            return 0, False

        transfers, matched_blocks, matched_tokens, live_fallback_sources = match
        load = XavierLoadRequest(
            request_id=request.request_id,
            transfers=transfers,
            lease=f"{self._rank}:{uuid.uuid4().hex}",
            local_hit_tokens=num_computed_tokens,
            prefetch_shards=prefetch_shards,
            async_snapshot=(
                async_lookup
                and self._async_snapshot_load
                and matched_blocks * self._snapshot_block_bytes
                > self._async_snapshot_threshold_bytes
            ),
            live_fallback_sources=live_fallback_sources,
        )
        if not prefetch_shards:
            with profile_stage(
                "reserve_load", request_id=request.request_id, blocks=matched_blocks
            ):
                reserved = self._call(self._reserve_load_request(load))
            if not reserved:
                return 0, False
            self._leased_requests[request.request_id] = load
        self._requests_need_load[request.request_id] = load
        logger.debug(
            "Xavier V1 external cache hit: request=%s, blocks=%s, tokens=%s",
            request.request_id,
            matched_blocks,
            matched_tokens,
        )
        return (
            matched_tokens,
            load.async_snapshot or prefetch_shards or self._gpu_budget is not None,
        )

    async def _find_snapshot_prefix(
        self,
        request: "Request",
        num_computed_tokens: int,
        mm_keys: tuple,
        *,
        live_shards: bool = False,
    ) -> tuple[Dict[int, Dict[int, int]], int, int, Dict[int, int]] | None:
        token_ids = list(request.prompt_token_ids or [])
        external_token_count = max(len(token_ids) - 1, 0)
        if external_token_count - num_computed_tokens < self._block_size:
            return None

        local_hit_blocks = num_computed_tokens // self._block_size
        probe_tokens = min(
            external_token_count, (local_hit_blocks + 1) * self._block_size
        )
        hashes = self._build_xavier_hashes(
            token_ids[:probe_tokens],
            getattr(request, "cache_salt", None),
            *((mm_keys,) if mm_keys else ()),
        )
        if not hashes:
            return None

        query_hashes = hashes[local_hit_blocks:]
        if not query_hashes:
            return None

        if self._local_directory is not None:
            present = self._local_directory.contains(query_hashes[0][0])
            if present is False:
                return None
            if not self._local_directory.valid:
                self._local_directory.close()
                self._local_directory = None
                self._directory_retry_at = 0.0
                self._directory_disabled = False
        live_fallback_sources: Dict[int, int] = {}

        async def query(hashes):
            if live_shards:
                return await self._query_remote_blocks(
                    request.request_id,
                    hashes,
                    live_fallback_sources=live_fallback_sources,
                )
            return await self._query_remote_blocks(request.request_id, hashes)

        remote = await query(query_hashes)
        by_placeholder = self._remote_by_placeholder(remote)
        # A remote prefix must contain the first uncached block. Cold requests
        # need neither hashes nor a directory RPC payload for the whole prompt.
        # Positive probes still use authoritative queries and snapshot leases.
        if not self._contiguous_transfers(query_hashes, by_placeholder)[1]:
            return None
        if probe_tokens < external_token_count:
            hashes = self._build_xavier_hashes(
                token_ids[:external_token_count],
                getattr(request, "cache_salt", None),
                *((mm_keys,) if mm_keys else ()),
            )
            query_hashes = hashes[local_hit_blocks:]
            remainder = await query(query_hashes[1:])
            by_placeholder.update(self._remote_by_placeholder(remainder))
        transfers, matched_blocks = self._contiguous_transfers(
            query_hashes, by_placeholder
        )
        if matched_blocks == 0:
            return None

        matched_tokens = min(
            matched_blocks * self._block_size,
            external_token_count - num_computed_tokens,
        )
        return transfers, matched_blocks, matched_tokens, live_fallback_sources

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if getattr(self, "_async_snapshot_lookup", False):
            self._cancel_prefetch_lookup(request.request_id)
            self._snapshot_lookup_cache.pop(request.request_id, None)
            if self._async_snapshot_load and self._snapshot_block_bytes:
                # The scheduler updates the same Request throughout its lifetime.
                self._snapshot_candidates[request.request_id] = request
            if self._async_snapshot_load and num_external_tokens <= 0:
                pending = self._requests_need_load.get(request.request_id)
                if pending and pending.lease and not pending.local_transfers_by_group:
                    del self._requests_need_load[request.request_id]
                    self._leased_requests.pop(request.request_id, None)
                    self._release_lease_quietly(pending)
        if getattr(self, "_prefetch_shards", False):
            self._cancel_prefetch_lookup(request.request_id)
            self._shard_prefetch_lookups.pop(request.request_id, None)
            if num_external_tokens <= 0:
                load = self._requests_need_load.get(request.request_id)
                if (
                    load is not None
                    and load.prefetch_shards
                    and not load.local_transfers_by_group
                ):
                    # vLLM discarded the hit and scheduled a regular forward.
                    # Only allocated loads may report async completion.
                    del self._requests_need_load[request.request_id]
        salt = getattr(request, "cache_salt", None)
        if salt is not None:
            if not hasattr(self, "_request_cache_salts"):
                self._request_cache_salts = {}
            self._request_cache_salts[request.request_id] = salt
        mm_keys = self._mm_hash_keys(getattr(request, "mm_features", None))
        if mm_keys:
            if not hasattr(self, "_request_mm_keys"):
                self._request_mm_keys = {}
            self._request_mm_keys[request.request_id] = mm_keys
        if num_external_tokens <= 0 and getattr(self, "_grouped_direct", False):
            self._decline_grouped_load(request)
        if not self._is_consumer or num_external_tokens <= 0:
            return

        load_request = self._requests_need_load.get(request.request_id)
        if load_request is None:
            return

        block_ids_by_group = self._normalize_block_groups(blocks.get_block_ids())
        # Sliding-window groups use shared null blocks for skipped positions.
        # They are placeholders, not writable destinations for remote KV.
        null_positions = {
            (group_id, index)
            for group_id, group in enumerate(getattr(blocks, "blocks", ()))
            for index, block in enumerate(group)
            if block.is_null
        }
        # The scheduler may accept fewer tokens than were offered, for example
        # when it aligns a hit before replaying its tail. Blocks beyond the
        # accepted range are computed locally and may not be allocated yet.
        accepted_blocks = -(
            -(load_request.local_hit_tokens + num_external_tokens) // self._block_size
        )
        local_transfers_by_group: Dict[int, Dict[int, Dict[int, int]]] = {}
        grouped = getattr(self, "_grouped_direct", False) and bool(
            load_request.remote_blocks_by_group
        )
        if grouped:
            local_transfers_by_group = self._grouped_local_transfers(
                load_request, block_ids_by_group, null_positions, num_external_tokens
            )
        for group_id, group_block_ids in enumerate(block_ids_by_group):
            if grouped or not self._is_store_group(group_id):
                continue
            limit = min(accepted_blocks, len(group_block_ids))
            updated: Dict[int, Dict[int, int]] = {}
            for from_rank, remote_to_placeholder in load_request.transfers.items():
                if load_request.remote_blocks_by_group:
                    remote = load_request.remote_blocks_by_group[group_id]
                    if group_id in self._recurrent_groups:
                        if len(remote) != 1 or len(group_block_ids) != 1:
                            raise ValueError(
                                "Expected one recurrent state block per request"
                            )
                        updated[from_rank] = {remote[0]: group_block_ids[0]}
                    else:
                        start = load_request.local_hit_tokens // self._block_size
                        updated[from_rank] = {
                            block: group_block_ids[i]
                            for i, block in enumerate(remote)
                            if i >= start and (group_id, i) not in null_positions
                        }
                    continue
                # Placeholder indices are absolute positions in the prompt.
                # Allocation includes locally cached prefix blocks: remote
                # suffix blocks must not overwrite that prefix. Indexing by
                # position also preserves order across multiple source ranks.
                updated[from_rank] = {
                    remote_block_id: group_block_ids[placeholder]
                    for remote_block_id, placeholder in remote_to_placeholder.items()
                    if placeholder < limit
                    and (group_id, placeholder) not in null_positions
                }
            local_transfers_by_group[group_id] = updated

        if load_request.async_snapshot:
            # A full-attention restore needs every accepted destination.
            # Preserve the allocation marker even for an incomplete mapping
            # so the worker can fail the receive and unblock the scheduler.
            expected = (
                accepted_blocks - load_request.local_hit_tokens // self._block_size
            )
            destinations = local_transfers_by_group.get(0, {})
            if sum(map(len, destinations.values())) != expected:
                local_transfers_by_group = {0: {}}

        self._requests_need_load[request.request_id] = XavierLoadRequest(
            request_id=request.request_id,
            transfers=load_request.transfers,
            lease=load_request.lease,
            local_transfers_by_group=local_transfers_by_group,
            prefetch_shards=load_request.prefetch_shards,
            async_snapshot=load_request.async_snapshot,
            live_fallback_sources=load_request.live_fallback_sources,
        )
        if load_request.prefetch_shards or load_request.async_snapshot:
            self._shard_prefetch_attempted[request.request_id] = getattr(
                request, "num_preemptions", 0
            )
        if self._direct_handoff and not load_request.lease.startswith("history:"):
            request.kv_transfer_params["do_remote_prefill"] = False
        logger.debug(
            "Xavier V1 allocated local blocks: request=%s, transfers=%s",
            request.request_id,
            local_transfers_by_group,
        )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        # Existing requests may generate many steps without another admission.
        # Progress only the phase lookup already in flight on those steps.
        if getattr(self, "_session_refresh", None) is not None:
            self._order_snapshot_sessions()
        meta = XavierConnectorMetadata()
        if self._direct_handoff and self._is_producer:
            meta.direct_sends = self._direct_sends
            self._direct_sends = set()
            meta.direct_store = bool(scheduler_output.num_scheduled_tokens)
        if self._is_producer and not self._direct_handoff:
            self._build_store_meta(scheduler_output, meta)
            drains = self.__dict__.pop("_shard_drains", None)
            if drains:
                meta.drain_requests = drains
        if self._is_consumer:
            if getattr(self, "_async_snapshot_load", False):
                meta.idle_snapshot_poll = not scheduler_output.num_scheduled_tokens
                for req_id in (
                    getattr(scheduler_output, "preempted_req_ids", None) or ()
                ):
                    self._snapshot_candidates.pop(req_id, None)
            self._build_load_meta(scheduler_output, meta)
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: List[int],
        block_ids_by_group: Optional[Tuple[List[int], ...]] = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        getattr(self, "_request_cache_salts", {}).pop(request.request_id, None)
        getattr(self, "_request_mm_keys", {}).pop(request.request_id, None)
        if getattr(self, "_async_snapshot_lookup", False):
            self._cancel_prefetch_lookup(request.request_id)
            self._snapshot_lookup_cache.pop(request.request_id, None)
            self._snapshot_candidates.pop(request.request_id, None)
            self._shard_prefetch_attempted.pop(request.request_id, None)
        # A TP drain took what it needs in request_finished_all_groups.
        self.__dict__.get("_store_hashes", {}).pop(request.request_id, None)
        self.__dict__.get("_drain_from", {}).pop(request.request_id, None)
        if self._direct_handoff:
            pending = self._requests_need_load.get(request.request_id)
            if pending is not None and pending.lease.startswith("history:"):
                if not pending.local_transfers_by_group:
                    self._requests_need_load.pop(request.request_id)
                    self._call(self._release_history_request(pending.lease))
                else:
                    # Allocated async loads must still drain after an abort.
                    return False, None
            params = getattr(request, "kv_transfer_params", None) or {}
            if self._is_producer and params.get("do_remote_decode"):
                from vllm.v1.request import RequestStatus

                if request.status == RequestStatus.FINISHED_ABORTED:
                    return False, None
                token_count = max(len(request.prompt_token_ids) - 1, 0)
                if self._has_recurrent_cache:
                    if not params.get("_xavier_truncated"):
                        return False, {
                            "do_remote_prefill": True,
                            "xavier_direct": {
                                "cache_scope": cache_scope(
                                    getattr(request, "cache_salt", None)
                                ),
                                "rank": self._rank,
                                "ticket": "",
                                "blocks": [],
                                "tokens": 0,
                            },
                        }
                    token_count = len(request.prompt_token_ids)
                count = min(
                    len(block_ids),
                    (token_count + self._block_size - 1) // self._block_size,
                )
                blocks = block_ids[:count]
                grouped = None
                registered: List[int] | Dict[str, List[int]] = blocks
                if block_ids_by_group is not None:
                    grouped = [
                        list(ids) if i in self._recurrent_groups else list(ids[:count])
                        for i, ids in enumerate(block_ids_by_group)
                    ]
                    registered = {
                        name: grouped[group_id]
                        for name, group_id in self._layer_group_ids.items()
                    }
                ticket = uuid.uuid4().hex if blocks else ""
                if blocks:

                    async def register():
                        ref = await self._get_transfer_ref()
                        history_args = ()
                        if self._history_enabled:
                            hashes = self._build_xavier_hashes(
                                request.prompt_token_ids[:token_count],
                                getattr(request, "cache_salt", None),
                            )
                            history_args = ([key for key, _ in hashes[:count]],)
                        if (
                            getattr(self, "_snapshot_shards", 1) > 1
                            and grouped is not None
                        ):
                            await ref.register_direct_groups_v1(
                                ticket, request.request_id, grouped
                            )
                        else:
                            await ref.register_direct_gpu_v1(
                                ticket, request.request_id, registered, *history_args
                            )

                    self._call(register())
                    self._direct_sends.add(request.request_id)
                    logger.debug(
                        "Register Xavier direct handoff: request=%s blocks=%s",
                        request.request_id,
                        len(blocks),
                    )
                return bool(blocks), {
                    "do_remote_prefill": True,
                    "xavier_direct": {
                        "cache_scope": cache_scope(
                            getattr(request, "cache_salt", None)
                        ),
                        "rank": self._rank,
                        "address": self._xavier_config.get("rank_address"),
                        "ticket": ticket,
                        "blocks": blocks,
                        **({"blocks_by_group": grouped} if grouped is not None else {}),
                        "tokens": min(token_count, count * self._block_size),
                        "topology": (self._tp_size, self._pp_size),
                    },
                }
            pending = self._requests_need_load.get(request.request_id)
            if pending is not None and pending.local_transfers_by_group:
                # The worker must drain all writes before freeing destinations.
                return False, None
            self._requests_need_load.pop(request.request_id, None)
            handoff = params.get("xavier_direct")
            if handoff and params.get("do_remote_prefill") is not False:
                self._release_direct_quietly(handoff["rank"], handoff["ticket"])
                params["do_remote_prefill"] = False
            return False, None
        self._chunked_prefill.pop(request.request_id, None)
        if getattr(self, "_prefetch_shards", False):
            self._cancel_prefetch_lookup(request.request_id)
            self._shard_prefetch_attempted.pop(request.request_id, None)
            self._shard_prefetch_lookups.pop(request.request_id, None)
        pending = self._requests_need_load.get(request.request_id)
        if (
            pending is not None
            and (
                self._gpu_budget is not None
                or pending.prefetch_shards
                or pending.async_snapshot
            )
            and pending.local_transfers_by_group
        ):
            # Allocation already put this request in WAITING_FOR_REMOTE_KVS.
            # Submit even if aborted before metadata is emitted; completion is
            # needed to release the scheduler's retained destination blocks.
            return False, None
        self._requests_need_load.pop(request.request_id, None)
        load = self._leased_requests.pop(request.request_id, None)
        if load is not None:
            self._release_lease_quietly(load)
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: Tuple[List[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        manager = getattr(self, "_kv_cache_manager", None)
        if getattr(self, "_shared_snapshots", False) and manager is not None:
            try:
                self._session_cache.remember(
                    request,
                    [
                        ids
                        for group, ids in enumerate(block_ids)
                        if self._is_store_group(group)
                    ],
                    manager.block_pool,
                    self._block_size,
                )
            except Exception:
                logger.debug("Xavier session binding unavailable", exc_info=True)
        if self._has_recurrent_cache and block_ids:
            full_group = next(
                i for i in range(len(block_ids)) if i not in self._recurrent_groups
            )
            return self.request_finished(request, block_ids[full_group], block_ids)
        if getattr(self, "_grouped_direct", False):
            params = getattr(request, "kv_transfer_params", None) or {}
            if self._is_producer and params.get("do_remote_decode"):
                return self._finish_grouped_direct(request, block_ids)
            self._grouped_loaded_groups.pop(request.request_id, None)
            anchor = self._anchor_group
            return self.request_finished(
                request, block_ids[anchor] if anchor < len(block_ids) else []
            )
        if getattr(self, "_live_shards", False):
            self._publish_live_shard_prefix(request, block_ids)
        drain = self._shard_drain_request(request, block_ids)
        group_id = min(getattr(self, "_store_group_ids", None) or {0})
        delay_free, params = self.request_finished(
            request, block_ids[group_id] if group_id < len(block_ids) else []
        )
        if drain is not None and not delay_free:
            # Keep the blocks until every TP worker reports the request in
            # finished_sending: its rows were copied off or found stored.
            self.__dict__.setdefault("_shard_drains", []).append(drain)
            self.__dict__.setdefault("_held_drains", set()).add(request.request_id)
            return True, params
        return delay_free, params

    def _publish_live_shard_prefix(self, request, block_ids):
        if not getattr(self, "_export_snapshots", True):
            return
        manager = getattr(self, "_kv_cache_manager", None)
        if not self._is_producer or manager is None:
            return
        pool = manager.block_pool
        if not hasattr(pool, "unpin_blocks"):
            return
        hashes = self.__dict__.get("_store_hashes", {}).get(request.request_id)
        if not hashes:
            return
        groups = {
            group: ids
            for group, ids in enumerate(block_ids)
            if self._is_store_group(group)
        }
        if not groups:
            return

        computed = request.num_computed_tokens - getattr(
            request, "num_in_flight_tokens", 0
        )
        count = min(
            len(hashes),
            computed // self._block_size,
            *(len(ids) for ids in groups.values()),
        )
        published = self.__dict__.setdefault("_live_shard_keys", set())
        selected = [
            i
            for i in range(count)
            if hashes[i] not in published
            and all(not pool.blocks[ids[i]].is_null for ids in groups.values())
        ]
        if not selected:
            return
        keys = [hashes[i] for i in selected]
        groups = {group: [ids[i] for i in selected] for group, ids in groups.items()}
        ids = set(block for group in groups.values() for block in group)
        owned = [pool.blocks[block] for block in ids]
        ticket = uuid.uuid4().hex
        offers = self.__dict__.setdefault("_live_shard_offers", {})
        watches = self.__dict__.setdefault("_live_shard_watches", {})
        offers[ticket] = (keys, ids)
        for block in ids:
            watches.setdefault(block, set()).add(ticket)
        published.update(keys)
        # The connector owns no extra references after this pair of calls.
        # The pool fences reads before reassigning any of these slots.
        pool.touch(owned)
        pool.unpin_blocks(owned, self._on_live_shard_reuse)

        async def publish():
            transfer = await self._get_transfer_ref()
            if not await transfer.publish_live_shard_rows_v1(
                ticket,
                keys,
                groups,
                self._xavier_config["block_tracker_address"],
                self._xavier_config["block_tracker_uid"],
            ):
                self._forget_live_shard_offer(ticket)

        try:
            self._call(publish())
        except Exception:
            logger.debug("Xavier live shard publication unavailable", exc_info=True)

    def _forget_live_shard_offer(self, ticket):
        keys, ids = self._live_shard_offers.pop(ticket)
        self._live_shard_keys.difference_update(keys)
        for block in ids:
            tickets = self._live_shard_watches[block]
            tickets.remove(ticket)
            if not tickets:
                del self._live_shard_watches[block]

    def _on_live_shard_reuse(self, block):
        tickets = tuple(self._live_shard_watches.get(block.block_id, ()))
        if not tickets:
            return

        async def revoke():
            transfer = await self._get_transfer_ref()
            await transfer.revoke_live_shard_rows_v1(tickets)

        # Failing to fence a transfer must also fail the allocation.
        self._call(revoke())
        for ticket in tickets:
            self._forget_live_shard_offer(ticket)

    def has_pending_push_work(self) -> bool:
        # The scheduler keeps stepping while finished requests hold blocks
        # for their drains, so workers can stage them and report back.
        return bool(self.__dict__.get("_held_drains"))

    def update_connector_output(self, connector_output) -> None:
        held = self.__dict__.get("_held_drains")
        if held:
            held.difference_update(connector_output.finished_sending or ())

    def _shard_drain_request(
        self, request: "Request", block_ids: Tuple[List[int], ...]
    ) -> Optional[XavierStoreRequest]:
        """The computed blocks of a finished request, for its TP workers.

        A worker stages a bounded number of blocks per step, so a long prefill
        can finish before all of its blocks were handed to the store. Its
        blocks are still on the device: name them by the hashes of the last
        store request and by the block IDs the request holds now, and only
        blocks it computed completely. Blocks that were cached when it was
        scheduled came from the prefix cache or the store: an earlier request
        staged them, or they were loaded from the store, so they are left out.

        vLLM keeps stepping for a held request only where the scheduler asks
        connectors for ``has_pending_push_work``; elsewhere the engine could
        go idle holding the blocks, so they are freed at once, as before.
        """
        request_id = request.request_id
        hashes = self.__dict__.get("_store_hashes", {}).pop(request_id, None)
        start = self.__dict__.get("_drain_from", {}).pop(request_id, 0)
        if (
            not hashes
            or not getattr(self, "_export_snapshots", True)
            or getattr(self, "_snapshot_shards", 1) <= 1
            or not self._is_producer
            or not hasattr(KVConnectorBase_V1, "has_pending_push_work")
        ):
            return None
        computed = getattr(request, "num_computed_tokens", 0) - getattr(
            request, "num_in_flight_tokens", 0
        )
        groups = self._normalize_block_groups(block_ids)
        store_groups = [
            group_id
            for group_id in range(len(groups))
            if self._is_store_group(group_id)
        ]
        if not store_groups:
            return None
        count = min(
            len(hashes),
            computed // self._block_size,
            *(len(groups[i]) for i in store_groups),
        )
        if count <= start:
            return None
        drain = XavierStoreRequest(
            request_id=request_id,
            block_ids=list(groups[store_groups[0]][start:count]),
            block_hashes=list(hashes[start:count]),
            block_ids_by_group=[
                list(ids[start:count]) if group_id in store_groups else []
                for group_id, ids in enumerate(groups)
            ],
        )
        return self._without_null_blocks(drain)

    def take_events(self) -> Iterable:
        return ()

    async def _run_prefetch_lookup(
        self,
        request_id: str,
        lookup: Callable[[], Awaitable[Any]],
        *,
        timeout: float | None = None,
    ) -> Any:
        try:
            if timeout is None:
                return await lookup()
            return await asyncio.wait_for(lookup(), timeout)
        except Exception:
            logger.debug(
                "Xavier prefix lookup unavailable for %s", request_id, exc_info=True
            )
            return None

    def _poll_prefetch_lookup(
        self, request_id: str, local_tokens: int, lookup: Callable[[], Awaitable[Any]]
    ) -> tuple[bool, Any]:
        # Advance the actor loop without waiting for the tracker on the engine
        # scheduling path. vLLM can schedule other requests until this is ready.
        pending = self._pending_prefetch_lookups.get(request_id)
        if pending is not None and pending.local_tokens != local_tokens:
            self._cancel_prefetch_lookup(request_id)
            pending = None
        if pending is None:
            if (
                sum(
                    not entry.task.done()
                    for entry in self._pending_prefetch_lookups.values()
                )
                >= _MAX_PENDING_PREFETCH_LOOKUPS
            ):
                return False, None

            async def start() -> asyncio.Task[Any]:
                return asyncio.create_task(
                    self._run_prefetch_lookup(request_id, lookup)
                )

            pending = _PendingPrefetchLookup(local_tokens, self._call(start()))
            self._pending_prefetch_lookups[request_id] = pending
        elif not pending.task.done():
            self._call(_turn_loop())

        if pending.task.done():
            del self._pending_prefetch_lookups[request_id]
            return True, pending.task.result()
        pending.polls += 1
        if pending.polls >= _MAX_PREFETCH_LOOKUP_POLLS:
            self._cancel_prefetch_lookup(request_id)
            logger.debug("Xavier prefix lookup timed out for %s", request_id)
            return True, None
        return False, None

    def _cancel_prefetch_lookup(self, request_id: str) -> None:
        pending = getattr(self, "_pending_prefetch_lookups", {}).pop(request_id, None)
        if pending is not None:
            pending.task.cancel()

    def _call(self, coro):
        # vLLM creates the KV connector inside EngineCore after CUDA/JIT
        # initialization. Starting a helper thread here can trip glibc static
        # TLS allocation in CUDA-heavy environments, so run actor calls on a
        # shared loop in the EngineCore thread. Scheduler and worker connectors
        # must not switch loops and invalidate xoscar's connection cache.
        if self._loop is None:
            self._loop = acquire_actor_loop()
        return self._loop.run_until_complete(coro)

    async def _get_tracker_ref(self) -> xo.ActorRefType["VLLMBlockTracker"]:
        if self._tracker_ref is None:
            self._tracker_ref = await xo.actor_ref(
                address=self._xavier_config.get("block_tracker_address"),
                uid=self._xavier_config.get("block_tracker_uid"),
            )
        return self._tracker_ref

    async def _get_transfer_ref(self) -> xo.ActorRefType["TransferActor"]:
        if self._transfer_ref is None:
            ref = await xo.actor_ref(
                address=self._xavier_config.get("rank_address"),
                uid=f"{TransferActor.default_uid()}-{self._rank}",
            )
            await ref.configure_snapshots_v1(self._num_cache_blocks)
            self._transfer_ref = ref
            try:
                await self._register_kv_schema()
            except BaseException:
                self._transfer_ref = None  # Register again with the next call.
                raise
        return self._transfer_ref

    async def _register_kv_schema(self) -> bool:
        """Register this worker's schema; True once the replica's is complete."""
        if self._kv_schema is None:
            return False
        transfer = await self._get_transfer_ref()
        if not getattr(self, "_kv_schema_complete", False):
            # Idempotent for the actor. A TP rank repeats it until its peers
            # have registered their shards too.
            self._kv_schema_complete = (
                await transfer.configure_kv_schema_v1(
                    self._kv_schema.block_size,
                    self._kv_schema.layers,
                    self._kv_schema.cache_dtype,
                    *self._shard_args(),
                    **(
                        {"admission_groups": self._admission_groups}
                        if getattr(self, "_admission_groups", None)
                        else {}
                    ),
                )
                is not False
            )
        return self._kv_schema_complete

    async def _release_history_request(self, lease):
        transfer = await self._get_transfer_ref()
        await transfer.release_direct_history_v1(lease)

    async def _reserve_load_request(self, request):
        transfer = await self._get_transfer_ref()
        if request.prefetch_shards:
            return await transfer.reserve_remote_shards_v1(
                request.lease, request.transfers
            )
        if request.async_snapshot:
            # Check placement during reservation, without another scheduler RPC.
            try:
                reserved, local = await transfer.reserve_snapshot_load_v1(
                    request.lease, request.transfers
                )
            except AttributeError as exc:
                # An older actor cannot confirm locality. Only retry when the
                # method itself is missing, never after an ambiguous reserve.
                if "has no attribute 'reserve_snapshot_load_v1'" not in str(exc):
                    raise
                request.async_snapshot = False
            else:
                request.async_snapshot = local
                return reserved
        return await transfer.reserve_remote_blocks_v1(request.lease, request.transfers)

    def _release_lease_quietly(self, request) -> None:
        # The scheduler calls this from vLLM's scheduling loop, where an
        # exception kills the whole EngineCore. A lease that cannot be released
        # is a leak on its owner at worst; the request itself is done.
        try:
            self._call(self._release_load_request(request))
        except Exception:
            logger.warning(
                "Failed to release Xavier lease %s of request %s",
                request.lease,
                request.request_id,
                exc_info=True,
            )

    def _release_direct_quietly(self, rank, ticket) -> None:
        # Called from vLLM's scheduling loop, like _release_lease_quietly.
        async def release():
            ref = await self._get_transfer_ref()
            await ref.release_remote_direct_gpu_v1(rank, ticket)

        try:
            self._call(release())
        except Exception:
            logger.warning(
                "Failed to release Xavier direct lease %s on rank %s",
                ticket,
                rank,
                exc_info=True,
            )

    async def _release_load_request(self, request):
        transfer = await self._get_transfer_ref()
        if self._direct_handoff:
            if request.lease.startswith("history:"):
                await transfer.release_direct_history_v1(request.lease)
            else:
                await transfer.release_remote_direct_gpu_v1(
                    next(iter(request.transfers)), request.lease
                )
        else:
            # A TP worker gives up only its own shard: peers may still read.
            # The scheduler passes no shard and releases the lease outright.
            await transfer.release_remote_blocks_v1(
                request.lease, request.transfers, *self._shard_args()
            )

    async def _query_remote_blocks(
        self,
        request_id: str,
        query_hashes: List[Tuple[int, int]],
        *,
        live_fallback_sources: Optional[Dict[int, int]] = None,
    ) -> Union[
        Dict[int, set[Tuple[int, int, int]]],
        Dict[int, Tuple[Any, Any]],
    ]:
        tracker_ref = await self._get_tracker_ref()
        if (
            sys.platform == "linux"
            and self._gpu_budget is None
            and self._local_directory is None
            and not self._directory_disabled
            and time.monotonic() >= self._directory_retry_at
        ):
            from ...xavier.local_directory import LocalBlockDirectory, _boot_id

            self._directory_retry_at = time.monotonic() + 1.0
            try:
                metadata = await tracker_ref.get_snapshot_directory(0)
                if metadata is None or metadata["boot_id"] != _boot_id():
                    self._directory_disabled = True
                else:
                    self._local_directory = LocalBlockDirectory.attach(metadata)
            except OSError:
                # A temporarily unavailable tracker or procfs is retryable.
                logger.debug("Xavier local directory discovery failed", exc_info=True)
            if (
                self._local_directory is not None
                and self._local_directory.contains(query_hashes[0][0]) is False
            ):
                return {}
        if (
            not self.__dict__.get("_sync_lookup_active")
            and self.__dict__.get("_batch_lookup")
            and self.__dict__.get("_tracker_compact") is not False
            and time.monotonic()
            >= self.__dict__.get("_batch_lookup_backoff_until", 0.0)
        ):
            remote = await self._query_remote_blocks_batched(
                query_hashes, live_fallback_sources
            )
            if remote is not None:
                logger.debug(
                    "Xavier V1 batched query result for request %s: %s",
                    request_id,
                    remote,
                )
                return remote
        if self.__dict__.get("_tracker_compact") is not False:
            remote = await self._query_remote_blocks_compact(
                tracker_ref, query_hashes, live_fallback_sources
            )
            if remote is not None:
                logger.debug(
                    "Xavier V1 query result for request %s: %s", request_id, remote
                )
                return remote
        if live_fallback_sources is not None:
            remote, sources = await tracker_ref.query_live_shard_blocks(
                self._rank, query_hashes, **self._live_query_scope()
            )
            live_fallback_sources.update(sources)
            return remote
        remote = await tracker_ref.query_blocks(
            0,
            query_hashes,
            **self._snapshot_query_scope(),
        )
        logger.debug("Xavier V1 query result for request %s: %s", request_id, remote)
        return remote

    def _snapshot_query_scope(self) -> Dict[str, Any]:
        """Tracker query arguments that decide whether own snapshots match.

        A single replica reuses everything it published. Several replicas
        still skip their own resident engine blocks, but restore their own
        LMCache snapshots: once a prefix leaves the GPU, the snapshot this
        replica stored is often the only copy.
        """
        if getattr(self, "_reuse_own_snapshots", False):
            return {"exclude_rank": None}
        if getattr(self, "_restore_own_snapshots", False):
            return {"exclude_rank": self._rank, "own_snapshots": True}
        return {"exclude_rank": self._rank}

    def _live_query_scope(self) -> Dict[str, Any]:
        """Live-shard query arguments: own snapshots may be the host source.

        Live GPU offers and resident engine blocks still come from peers only.
        """
        if getattr(self, "_restore_own_snapshots", False):
            return {"own_snapshots": True}
        return {}

    async def _query_remote_blocks_compact(
        self,
        tracker_ref,
        query_hashes: List[Tuple[int, int]],
        live_fallback_sources: Optional[Dict[int, int]],
    ):
        """Use the tracker's compact query format, or fall back to the legacy one.

        The compact methods return per-rank arrays instead of a set of 3-tuples
        per query. An older tracker (for example during a rolling upgrade) does
        not implement them; AttributeError switches this connector to the
        legacy protocol for its lifetime.
        """
        if self.__dict__.get("_tracker_compact") is False:
            return None
        try:
            if live_fallback_sources is not None:
                remote, sources = await tracker_ref.query_live_shard_blocks_compact(
                    self._rank, query_hashes, **self._live_query_scope()
                )
                live_fallback_sources.update(sources)
            else:
                remote = await tracker_ref.query_blocks_compact(
                    0,
                    query_hashes,
                    **self._snapshot_query_scope(),
                )
        except AttributeError:
            self.__dict__["_tracker_compact"] = False
            logger.debug("Xavier tracker has no compact query format", exc_info=True)
            return None
        self.__dict__["_tracker_compact"] = True
        return remote

    async def _query_remote_blocks_batched(
        self,
        query_hashes: List[Tuple[int, int]],
        live_fallback_sources: Optional[Dict[int, int]],
    ):
        """Join the pending lookup window and share one tracker RPC.

        Requests entering the scheduler together would otherwise issue one
        tracker round trip each. The window is advanced by the connector's own
        actor loop, which is pumped while deferred lookups wait.
        """
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        queue = self.__dict__.setdefault("_lookup_batch_queue", [])
        queue.append(
            (
                query_hashes,
                live_fallback_sources is not None,
                live_fallback_sources if live_fallback_sources is not None else {},
                future,
            )
        )
        task = self.__dict__.get("_lookup_batch_task")
        if task is None or task.done():
            task = asyncio.create_task(self._flush_lookup_batch())
            self.__dict__["_lookup_batch_task"] = task
            tasks = self.__dict__.setdefault("_lookup_batch_tasks", set())
            tasks.add(task)

            def batch_task_done(done: asyncio.Task) -> None:
                self._discard_batch_task(done, tasks)

            task.add_done_callback(batch_task_done)
        return await future

    @staticmethod
    def _discard_batch_task(task: asyncio.Task, tasks: set) -> None:
        tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning(
                "Xavier tracker batch lookup task failed",
                exc_info=(type(error), error, error.__traceback__),
            )

    @staticmethod
    def _resolve_lookup(future, result=None, error=None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)

    def _cancel_pending_batch_lookups(self) -> None:
        for entry in self.__dict__.pop("_lookup_batch_queue", []):
            if not entry[3].done():
                entry[3].cancel()

    async def _flush_lookup_batch(self) -> None:
        try:
            await asyncio.sleep(_LOOKUP_BATCH_WINDOW)
        except asyncio.CancelledError:
            self._cancel_pending_batch_lookups()
            raise
        pending = self.__dict__.pop("_lookup_batch_queue", [])
        # Detach this window before awaiting the tracker. A lookup that arrives
        # while this RPC is in flight must be able to start a new flush for the
        # fresh queue; the in-flight task stays in _lookup_batch_tasks for
        # shutdown tracking, but must no longer block new windows.
        if self.__dict__.get("_lookup_batch_task") is asyncio.current_task():
            self.__dict__["_lookup_batch_task"] = None
        # Futures whose waiting task already gave up do not need an RPC.
        pending = [entry for entry in pending if not entry[3].cancelled()]
        if not pending:
            return
        normal = [entry for entry in pending if not entry[1]]
        live = [entry for entry in pending if entry[1]]
        logger.debug(
            "Xavier V1 tracker batch lookup: normal=%d live=%d", len(normal), len(live)
        )
        try:
            tracker_ref = await self._get_tracker_ref()
            # asyncio.wait_for cannot reliably bound an xoscar actor call: its
            # timeout waits for the remote CancelMessage. xo.wait_for cancels
            # the local wait even if the tracker never acknowledges it.
            if normal:
                results = await xo.wait_for(
                    tracker_ref.query_blocks_compact_many(
                        0,
                        [entry[0] for entry in normal],
                        **self._snapshot_query_scope(),
                    ),
                    _LOOKUP_BATCH_TIMEOUT,
                )
                if len(results) != len(normal):
                    raise RuntimeError(
                        f"Xavier tracker returned {len(results)} batch results "
                        f"for {len(normal)} requests"
                    )
                self.__dict__["_tracker_compact"] = True
                for entry, result in zip(normal, results):
                    self._resolve_lookup(entry[3], result=result)
            if live:
                results = await xo.wait_for(
                    tracker_ref.query_live_shard_blocks_compact_many(
                        self._rank,
                        [entry[0] for entry in live],
                        **self._live_query_scope(),
                    ),
                    _LOOKUP_BATCH_TIMEOUT,
                )
                if len(results) != len(live):
                    raise RuntimeError(
                        f"Xavier tracker returned {len(results)} live results "
                        f"for {len(live)} requests"
                    )
                self.__dict__["_tracker_compact"] = True
                for entry, (remote, sources) in zip(live, results):
                    entry[2].update(sources)
                    self._resolve_lookup(entry[3], result=remote)
        except AttributeError:
            # An older tracker. The caller falls back to the legacy per-request
            # protocol once the compact-format probe fails.
            self.__dict__["_tracker_compact"] = False
            for entry in pending:
                self._resolve_lookup(entry[3], result=None)
        except BaseException as error:
            self.__dict__["_batch_lookup_backoff_until"] = (
                time.monotonic() + _LOOKUP_BATCH_BACKOFF
            )
            if isinstance(error, asyncio.CancelledError):
                for entry in pending:
                    if not entry[3].done():
                        entry[3].cancel()
                raise
            for entry in pending:
                self._resolve_lookup(entry[3], error=error)
        finally:
            if self.__dict__.get("_lookup_batch_task") is asyncio.current_task():
                self.__dict__["_lookup_batch_task"] = None

    async def _filter_store_requests(
        self, requests: List[XavierStoreRequest], ready: Optional[set[int]] = None
    ) -> List[XavierStoreRequest]:
        if ready is None:
            transfer_ref = await self._get_transfer_ref()
            ready = set(
                await transfer_ref.ready_blocks_for_export_v1(
                    [key for request in requests for key in request.block_hashes]
                )
            )
        ready.update(
            key for keys, _, _ in self._ipc_export_jobs.values() for key in keys
        )
        return self._missing_store_requests(requests, ready)

    @staticmethod
    def _missing_store_requests(
        requests: List[XavierStoreRequest],
        ready: set[int],
        limit: Optional[int] = None,
    ) -> List[XavierStoreRequest]:
        missing = []
        for request in requests:
            if limit == 0:
                break
            indices = []
            for i, key in enumerate(request.block_hashes):
                if key not in ready:
                    indices.append(i)
                    ready.add(key)
                    if limit is not None and len(indices) == limit:
                        break
            if indices:
                if limit is not None:
                    limit -= len(indices)
                missing.append(
                    XavierStoreRequest(
                        request.request_id,
                        [request.block_ids[i] for i in indices],
                        [request.block_hashes[i] for i in indices],
                        [
                            # Groups that are not shared carry no block IDs.
                            [group[i] for i in indices] if group else []
                            for group in request.block_ids_by_group
                        ],
                    )
                )
        return missing

    async def _register_blocks(self, requests: List[XavierStoreRequest]):
        if not requests:
            return
        transfer_ref = await self._get_transfer_ref()
        expected_layers = {
            name
            for layer, cache in self._registered_kv_caches.items()
            for name, _ in self._iter_kv_tensors(layer, cache)
        }
        if not expected_layers:
            return
        keys = list(
            dict.fromkeys(key for request in requests for key in request.block_hashes)
        )
        available, evicted = await transfer_ref.refresh_snapshot_blocks_v1(
            keys,
            expected_layers,
            self._xavier_config.get("block_tracker_address"),
            self._xavier_config.get("block_tracker_uid"),
        )
        requested_keys = {key for request in requests for key in request.block_hashes}
        self._exported_keys.difference_update(requested_keys - set(available))
        if evicted:
            self._exported_keys.difference_update(evicted)
        self._exported_keys.update(available)
        self._export_refresh_at = time.monotonic() + _EXPORT_REFRESH_SECONDS
        logger.debug(
            "Xavier V1 registered blocks: requests=%s, rank=%s, blocks=%s",
            len(requests),
            self._rank,
            available,
        )

    async def _read_layer_blocks(
        self,
        layer_name: str,
        from_rank: int,
        src_to_dst: Dict[int, int],
        recv_shape: Tuple[int, ...],
        recv_dtype: torch.dtype,
    ):
        transfer_ref = await self._get_transfer_ref()
        # Amortize actor/control RPCs for small attention blocks, while keeping
        # large cache replies bounded. A single oversized block stays indivisible.
        block_bytes = math.prod(recv_shape[1:]) * recv_dtype.itemsize
        batch_size = max(1, min(_MAX_READ_BLOCKS, _MAX_READ_BYTES // block_bytes))
        items = list(src_to_dst.items())
        blocks = []
        for offset in range(0, len(items), batch_size):
            batch = dict(items[offset : offset + batch_size])
            blocks.append(
                await transfer_ref.read_layer_blocks_v1(
                    from_rank,
                    layer_name,
                    batch,
                    (len(batch), *recv_shape[1:]),
                    recv_dtype,
                )
            )
        return torch.cat(blocks, dim=0)

    async def _read_request_payload(self, transfer, rank, reads, *, pin_memory):
        local = await self._attach_local_read(transfer, rank=rank)
        if local is not None:
            lease = await transfer.read_request_blocks_local_v1(
                rank, reads, local.token
            )
            if lease is not None:
                try:
                    return local.copy(
                        lease, sum(read.nbytes for read in reads), pin_memory=pin_memory
                    )
                finally:
                    await transfer.release_local_read_v1(lease)
        return await transfer.read_request_blocks_v1(rank, reads)

    async def _attach_prefetch_buffer(self, transfer):
        from ...xavier.backends.torch.local_read import LocalReadBuffer

        slot = self._prefetch_buffer
        if slot is not None and not slot.valid():
            slot.close()
            self._prefetch_buffer = None
            self._prefetch_buffer_checked = False
        if not self._prefetch_buffer_checked:
            self._prefetch_buffer = LocalReadBuffer.attach(
                await transfer.get_packed_read_metadata_v1(prefetch=True)
            )
            self._prefetch_buffer_checked = True
        return self._prefetch_buffer

    async def _load_packed_rows(self, transfer, request, rank, caches, mapping) -> int:
        """Restore a prefix of this rank's mapping, falling back at the first miss."""
        from ...xavier.backends.torch.gpu_transfer import finish_before_cancel
        from ...xavier.backends.torch.request_transfer import PackedRead

        first = await self._attach_local_read(transfer, packed=True)
        foreground = first is getattr(self, "_foreground_read", None)
        if first is None or not (foreground or self._packed_reads):
            return 0
        layout = tuple(
            (name, tuple(t.shape[1:]), t.dtype) for name, t in caches.items()
        )
        row_bytes = PackedRead([], layout).row_bytes
        if not row_bytes or row_bytes > first.capacity:
            return 0
        device = next(iter(caches.values())).device
        keys, destinations = list(mapping), list(mapping.values())
        limit = first.capacity // row_bytes

        async def fetch(slot, start):
            read = PackedRead(keys[start : start + limit], layout, uuid.uuid4().bytes)
            try:
                return await transfer.read_request_blocks_local_v1(
                    rank, [read], slot.token
                )
            except PEER_TRANSIENT_ERRORS:
                # The actor may have completed the read without delivering
                # its lease. Only abandon this exact request.
                try:
                    await release(read.read_id)
                except Exception:
                    logger.warning(
                        "Failed to abandon Xavier packed read", exc_info=True
                    )
                raise

        async def release(lease):
            # This RPC is idempotent. A lost reply must not leave a slot busy.
            try:
                await transfer.release_local_read_v1(lease)
            except PEER_TRANSIENT_ERRORS:
                await transfer.release_local_read_v1(lease)

        async def discard(task):
            lease = await task
            if lease is not None:
                await release(lease)

        slot, second = first, None
        pending = None
        try:
            for offset in range(0, len(keys), limit):
                end = min(offset + limit, len(keys))
                count = end - offset
                with profile_stage(
                    "load_rpc",
                    request_id=request.request_id,
                    rank=self._rank,
                    nbytes=count * row_bytes,
                    blocks=count,
                ):
                    if pending is None:
                        pending = asyncio.create_task(fetch(slot, offset))
                    try:
                        lease = await asyncio.shield(pending)
                    except Exception:
                        pending = None  # The read itself failed.
                        raise
                    pending = None
                    if lease is None:
                        return offset
                    copied = False
                    try:
                        if end < len(keys):
                            # Allocate only after the peer confirmed row support.
                            if not offset and not foreground:
                                second = await self._attach_prefetch_buffer(transfer)
                                if second is not None and (
                                    second.capacity < first.capacity
                                    or second.token == first.token
                                ):
                                    second = None
                            if second is not None:
                                other = second if slot is first else first
                                pending = asyncio.create_task(fetch(other, end))
                                await asyncio.sleep(0)
                        host = slot.copy(
                            lease, count * row_bytes, pin_memory=device.type == "cuda"
                        )
                        copied = True
                    finally:
                        try:
                            await finish_before_cancel(
                                asyncio.create_task(release(lease))
                            )
                        except Exception:
                            if copied:
                                raise
                            logger.warning(
                                "Failed to release Xavier receive slot", exc_info=True
                            )

                with profile_stage(
                    "load_h2d",
                    device=device,
                    request_id=request.request_id,
                    rank=self._rank,
                    nbytes=host.numel(),
                    blocks=count,
                ):
                    rows = host.to(device, non_blocking=True).view(count, row_bytes)
                    ids = torch.tensor(
                        destinations[offset:end],
                        dtype=torch.long,
                        pin_memory=device.type == "cuda",
                    ).to(device, non_blocking=True)
                    pos = 0
                    for name, shape, dtype in layout:
                        width = math.prod(shape) * dtype.itemsize
                        blocks = (
                            rows[:, pos : pos + width].view(dtype).view(count, *shape)
                        )
                        caches[name][ids] = blocks
                        pos += width
                if second is not None:
                    slot = second if slot is first else first
            return len(keys)
        except BaseException:
            # Keep the source lease until the peer finishes its last write.
            if pending is not None and not pending.cancelled():
                try:
                    await finish_before_cancel(asyncio.create_task(discard(pending)))
                except Exception:
                    logger.warning("Failed to drain Xavier packed read", exc_info=True)
            raise

    def _load_request_blocks(self, request):
        from ...xavier.backends.torch.request_transfer import (
            LayerRead,
            batch_reads,
            unpack_reads,
        )

        if getattr(self, "_shard_rows", None) is not None:
            with profile_stage(
                "load_shard_rows",
                request_id=request.request_id,
                rank=self._rank,
                shard=self._snapshot_shard,
            ):
                self._call(self._load_shard_rows(request))
            logger.debug(
                "Loaded Xavier V1 snapshots: request=%s, rank=%s, shard=%s, "
                "from_ranks=%s",
                request.request_id,
                self._rank,
                self._snapshot_shard,
                list(request.transfers),
            )
            return

        caches = {
            name: block_major_view(tensor, self._num_cache_blocks)
            for layer, cache in self._registered_kv_caches.items()
            for name, tensor in self._iter_kv_tensors(layer, cache)
        }

        async def load():
            from ...xavier.backends.torch.gpu_transfer import finish_before_cancel

            transfer = await self._get_transfer_ref()
            packed = (
                sys.platform == "linux"
                and self._shared_snapshots
                and self._snapshot_shards == 1
                and self._gpu_budget is None
                and len(caches) > 1
                and len({self._get_layer_group_id(name) for name in caches}) == 1
                and len({(t.device, t.dtype) for t in caches.values()}) == 1
            )
            # A later rank or the layer fallback may fail after a packed
            # scatter has already returned. Fence the whole request on error.
            device = next(iter(caches.values())).device if packed else None
            stream = (
                torch.cuda.current_stream(device)
                if device is not None and device.type == "cuda"
                else None
            )
            try:
                await load_ranks(transfer, packed)
            except BaseException:
                if stream is not None:
                    await finish_before_cancel(
                        asyncio.create_task(self._drain_shard_stream(stream))
                    )
                raise

        async def load_ranks(transfer, packed):
            indices_by_destination = {}
            for rank in request.transfers:
                remaining = None
                if packed:
                    remaining = self._get_local_transfer_map(
                        request, next(iter(caches)), rank
                    )
                    if not remaining:
                        continue
                    loaded = await self._load_packed_rows(
                        transfer, request, rank, caches, remaining
                    )
                    if loaded == len(remaining):
                        continue
                    if loaded:
                        remaining = dict(list(remaining.items())[loaded:])
                reads = []
                for layer, tensor in caches.items():
                    mapping = (
                        remaining
                        if remaining is not None
                        else self._get_local_transfer_map(request, layer, rank)
                    )
                    if mapping:
                        dtype = (
                            XAVIER_BF16_TRANSPORT_DTYPE
                            if tensor.dtype == torch.bfloat16
                            else tensor.dtype
                        )
                        reads.append(
                            LayerRead(
                                layer,
                                list(mapping),
                                list(mapping.values()),
                                tuple(tensor.shape[1:]),
                                dtype,
                                tensor.dtype,
                            )
                        )
                for batch in batch_reads(reads):
                    devices = {caches[read.layer].device for read in batch}
                    cuda = len(devices) == 1 and next(iter(devices)).type == "cuda"
                    with profile_stage(
                        "load_rpc",
                        request_id=request.request_id,
                        rank=self._rank,
                        nbytes=sum(read.nbytes for read in batch),
                        blocks=sum(len(read.keys) for read in batch),
                    ):
                        payload = await self._read_request_payload(
                            transfer, rank, batch, pin_memory=cuda
                        )
                    if cuda:
                        device = next(iter(devices))
                        with profile_stage(
                            "load_h2d",
                            device=device,
                            request_id=request.request_id,
                            rank=self._rank,
                            nbytes=payload.numel(),
                        ):
                            # Upload one packed payload instead of synchronizing
                            # a pageable copy and index upload for every layer.
                            payload = payload.pin_memory().to(device, non_blocking=True)
                    for read, blocks in unpack_reads(payload, batch):
                        cache = caches[read.layer]
                        with profile_stage(
                            "load_h2d",
                            device=cache.device,
                            request_id=request.request_id,
                            layer=read.layer,
                            rank=self._rank,
                            nbytes=read.nbytes,
                            blocks=len(read.keys),
                        ):
                            if (
                                cache.dtype == torch.bfloat16
                                and blocks.dtype == XAVIER_BF16_TRANSPORT_DTYPE
                            ):
                                blocks = blocks.view(torch.bfloat16)
                            elif blocks.dtype != cache.dtype:
                                raise RuntimeError(
                                    f"Unexpected Xavier KV dtype {blocks.dtype} for cache {cache.dtype}"
                                )
                            destination = (cache.device, tuple(read.destinations))
                            if destination not in indices_by_destination:
                                if cache.is_cuda:
                                    indices_by_destination[destination] = torch.tensor(
                                        read.destinations,
                                        dtype=torch.long,
                                        pin_memory=True,
                                    ).to(cache.device, non_blocking=True)
                                else:
                                    indices_by_destination[destination] = torch.tensor(
                                        read.destinations, device=cache.device
                                    )
                            cache[indices_by_destination[destination]] = blocks.to(
                                cache.device, non_blocking=True
                            )

        self._call(load())
        logger.debug(
            "Loaded Xavier V1 snapshots: request=%s, rank=%s, shard=%s, from_ranks=%s",
            request.request_id,
            self._rank,
            getattr(self, "_snapshot_shard", None),
            list(request.transfers),
        )

    async def _submit_shard_prefetches(self, requests: List[XavierLoadRequest]) -> None:
        for request in requests:
            job = asyncio.create_task(self._prefetch_shard(request))
            self._gpu_load_jobs[job] = [request.request_id]
        # The host loader spawns a restore task. Give it a chance to send
        # its reservation before the forward, without awaiting the reply.
        await _turn_loop()

    async def _prefetch_shard(self, request: XavierLoadRequest) -> None:
        if request.live_fallback_sources and self._live_shards:
            await self._wait_for_shard_io()
            try:
                await self._ensure_shard_gpu(await self._get_transfer_ref())
                host_request = await self._load_live_shard_rows(request)
            except Exception:
                logger.warning(
                    "Xavier TP live KV load failed: request=%s",
                    request.request_id,
                    exc_info=True,
                )
                self._failed_shard_loads.add(request.request_id)
                return
            if host_request is None:
                return
            request = host_request
        # Start the watchdog only after this worker can issue a read. A batch
        # waiting behind another host load is not a stalled transport.
        async with self._host_shard_read_slot:
            await self._prefetch_host_shard(request)

    async def _prefetch_host_shard(self, request: XavierLoadRequest) -> None:
        outstanding = next(
            (
                item
                for item in self._late_shard_reads.values()
                if item[0].transfers.keys() & request.transfers.keys()
            ),
            None,
        )
        if outstanding is not None:
            previous, started = outstanding
            now = asyncio.get_running_loop().time()
            if (
                now - self._last_shard_drain_warning
                >= _HOST_SHARD_DRAIN_WARNING_INTERVAL
            ):
                self._last_shard_drain_warning = now
                logger.warning(
                    "Xavier TP host KV read for request=%s is still draining after %.2fs; "
                    "recomputing request=%s on shard=%s",
                    previous.request_id,
                    now - started,
                    request.request_id,
                    self._snapshot_shard,
                )
            # Report this rank's lease release even if another rank has already
            # started reserving the request. It must not keep the gate closed.
            self._track_shard_cleanup(
                asyncio.create_task(self._release_shard_snapshot(request)),
                self._pending_shard_releases,
            )
            self._failed_shard_loads.add(request.request_id)
            return

        # A delayed host read may still own a shared-memory buffer and the
        # source lease. Detach its cleanup instead of cancelling the RPC.
        backend = self._xavier_config.get("cache_backend", {})
        reservation_timeout = _HOST_SHARD_STALL_TIMEOUT
        if backend.get("name") == "lmcache":
            per_source = backend.get("config", {}).get("read_timeout", 30.0)
            reservation_timeout += per_source * len(request.transfers)
        watchdog = _HostShardLoadWatchdog(reservation_timeout)
        task = asyncio.create_task(self._restore_shard(request, watchdog))
        try:
            waitables: list[asyncio.Future[Any]] = [task, watchdog.expired]
            done, _ = await asyncio.wait(waitables, return_when=asyncio.FIRST_COMPLETED)
            if task in done and not watchdog.should_stop():
                if not task.result():
                    self._failed_shard_loads.add(request.request_id)
                return
            blocks = len(
                {
                    (rank, key)
                    for group in request.local_transfers_by_group.values()
                    for rank, mapping in group.items()
                    for key in mapping
                }
            )
            logger.warning(
                "Xavier TP host KV load timed out after %.2fs (%s); "
                "recomputing: request=%s shard=%s peer_ranks=%s blocks=%s bytes=%s",
                asyncio.get_running_loop().time() - watchdog.started_at,
                watchdog.expired.result(),
                request.request_id,
                self._snapshot_shard,
                list(request.transfers),
                blocks,
                blocks * self._shard_rows.row_bytes,
            )
        finally:
            watchdog.close()
        if watchdog.reading:
            self._late_shard_reads[request.lease] = (request, watchdog.started_at)
        self._track_shard_cleanup(task, self._late_shard_loads)
        # Drain writes queued before the deadline, then let vLLM recycle the
        # destination slots. A late payload checks the watchdog before scattering.
        await self._drain_shard_stream(self._shard_prefetch_stream)
        self._failed_shard_loads.add(request.request_id)

    @staticmethod
    def _track_shard_cleanup(
        task: asyncio.Task[Any], pending: set[asyncio.Task[Any]]
    ) -> None:
        pending.add(task)

        def completed(future):
            pending.discard(future)
            if not future.cancelled():
                future.result()

        task.add_done_callback(completed)

    async def _release_shard_snapshot(self, request: XavierLoadRequest) -> None:
        try:
            await self._release_load_request(request)
        except Exception:
            logger.warning(
                "Failed to release Xavier snapshot shard lease", exc_info=True
            )

    @staticmethod
    async def _drain_shard_stream(stream: Optional[torch.cuda.Stream]) -> None:
        if stream is not None:
            event = stream.record_event()
            while not event.query():
                await asyncio.sleep(0.001)

    async def _reserved_shard_windows(
        self, request: XavierLoadRequest
    ) -> AsyncIterator[Optional[XavierLoadRequest]]:
        # Live GPU misses can differ by worker. Only an ordinary replica's
        # own host restore has one identical allocation across all TP/PP ranks.
        if not (
            self._reuse_own_snapshots
            and not request.live_fallback_sources
            and request.transfers.keys() == {self._rank}
        ):
            self._shard_reservations += 1
            try:
                reserved = await self._reserve_load_request(request)
            finally:
                self._shard_reservations -= 1
            yield request if reserved else None
            return

        transfer = await self._get_transfer_ref()
        rank = self._rank
        groups = {
            group: sources.get(rank, {})
            for group, sources in request.local_transfers_by_group.items()
        }
        # The scheduler may have shortened the hit or skipped null blocks.
        # Keep the original prompt order even for noncontiguous destinations.
        offered = request.transfers[rank]
        accepted = set().union(*groups.values())
        keys = [key for key in offered if key in accepted]
        start = 0
        while start < len(keys):
            end = await transfer.reserve_local_shard_window_v1(
                request.lease, self._snapshot_shard, start, keys if start == 0 else None
            )
            if not start < end <= len(keys):
                yield None
                return
            if start == 0 and end == len(offered):
                yield request
                return
            batch = keys[start:end]
            yield replace(
                request,
                transfers={rank: {key: offered[key] for key in batch}},
                local_transfers_by_group={
                    group: {
                        rank: {key: mapping[key] for key in batch if key in mapping}
                    }
                    for group, mapping in groups.items()
                },
            )
            start = end

    async def _restore_shard(
        self,
        request: XavierLoadRequest,
        watchdog: _HostShardLoadWatchdog,
    ) -> bool:
        stream = None
        try:
            if watchdog.should_stop():
                return False
            # LMCache may read from storage while reserving the remote lease.
            # Start that read in the worker's load job, outside scheduling.
            async for window in self._reserved_shard_windows(request):
                await self._wait_for_shard_io()
                if window is None or watchdog.should_stop():
                    return False
                watchdog.progress()  # One transfer deadline for all windows.
                device = next(iter(self._shard_rows.caches.values())).device
                if stream is None and device.type == "cuda":
                    if self._shard_prefetch_stream is None:
                        self._shard_prefetch_stream = torch.cuda.Stream(device=device)
                    stream = self._shard_prefetch_stream
                    stream.wait_stream(torch.cuda.current_stream(device))
                await self._load_shard_rows(window, stream, watchdog=watchdog)
                if watchdog.should_stop():
                    return False
            return True
        except Exception:
            logger.warning(
                "Xavier TP shard prefetch failed: request=%s",
                request.request_id,
                exc_info=True,
            )
            return False
        finally:
            watchdog.reading = False
            self._late_shard_reads.pop(request.lease, None)
            # vLLM aggregates completion from every rank. Each rank reports
            # only after its own writes drain, even for failed or aborted loads.
            await self._drain_shard_stream(stream)
            await self._release_shard_snapshot(request)

    async def _load_live_shard_rows(self, request: XavierLoadRequest):
        transfer = await self._get_transfer_ref()
        missing: Dict[int, Dict[int, int]] = {}
        local: Dict[int, Dict[int, Dict[int, int]]] = {}
        for rank, rows in request.transfers.items():
            groups = {
                group: sources.get(rank, {})
                for group, sources in request.local_transfers_by_group.items()
            }
            # Allocation may accept fewer rows than the scheduler offered.
            keys = list(
                dict.fromkeys(key for group in groups.values() for key in group)
            )
            candidates = [key for key in keys if key in request.live_fallback_sources]
            loaded = (
                await self._load_shard_rows_gpu(
                    transfer, request, rank, candidates, groups
                )
                if candidates
                else set()
            )
            for key in keys:
                if key in loaded:
                    continue
                source = request.live_fallback_sources.get(key, rank)
                missing.setdefault(source, {})[key] = rows[key]
                for group, destinations in groups.items():
                    if key in destinations:
                        local.setdefault(group, {}).setdefault(source, {})[key] = (
                            destinations[key]
                        )
        if not missing:
            return None
        return replace(request, transfers=missing, local_transfers_by_group=local)

    async def _load_shard_rows(
        self,
        request: XavierLoadRequest,
        stream: Optional[torch.cuda.Stream] = None,
        *,
        watchdog: Optional[_HostShardLoadWatchdog] = None,
    ) -> None:
        """Read this TP rank's rows from the peers and scatter them."""
        from ...xavier.backends.torch.request_transfer import LayerRead, batch_reads

        rows = self._shard_rows
        transfer = await self._get_transfer_ref()
        if watchdog is not None:
            await self._wait_for_shard_io()
        first_rank = next(iter(request.transfers), None)
        local = await self._attach_local_read(transfer, rank=first_rank)
        if watchdog is not None and watchdog.should_stop():
            return
        devices = {cache.device for cache in rows.caches.values()}
        # Upload the packed rows once when the caches share a device.
        device = next(iter(devices)) if len(devices) == 1 else torch.device("cpu")
        indices: Dict[Tuple[torch.device, Tuple[int, ...]], torch.Tensor] = {}

        def index(target: torch.device, values: List[int]) -> torch.Tensor:
            key = (target, tuple(values))
            if key not in indices:
                indices[key] = torch.tensor(values, dtype=torch.long, device=target)
            return indices[key]

        def scatter(payload: torch.Tensor, batch_keys, mappings) -> None:
            count = len(batch_keys)
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                payload = payload.view(count, rows.row_bytes)
                resolved: Dict[int, List[int]] = {}
                for name, shape, dtype, start, nbytes in rows.layout:
                    cache = rows.caches[name]
                    mapping = mappings[name]
                    if id(mapping) not in resolved:
                        resolved[id(mapping)] = [
                            i for i, key in enumerate(batch_keys) if key in mapping
                        ]
                    selected = resolved[id(mapping)]
                    if not selected:
                        continue
                    blocks = payload[:, start : start + nbytes].to(cache.device)
                    if len(selected) != count:
                        blocks = blocks[index(cache.device, selected)]
                    cache[
                        index(cache.device, [mapping[batch_keys[i]] for i in selected])
                    ] = (blocks.contiguous().view(dtype).view(len(selected), *shape))

        def read_batches():
            for rank in request.transfers:
                # Caches of different cache groups may map a block to different
                # destinations, or skip it; one read still fetches each row once.
                # Caches of one group share a mapping; long prompts have many
                # blocks, so build it once per group rather than once per cache.
                groups: Dict[int, Dict[int, int]] = {}
                mappings = {}
                for name in rows.caches:
                    group = self._get_layer_group_id(name)
                    if group not in groups:
                        groups[group] = self._get_local_transfer_map(
                            request, name, rank
                        )
                    mappings[name] = groups[group]
                keys = list(dict.fromkeys(key for m in groups.values() for key in m))
                if not keys:
                    continue
                read = LayerRead(
                    rows.layer,
                    keys,
                    list(range(len(keys))),
                    (rows.row_bytes,),
                    torch.uint8,
                    torch.uint8,
                )
                offset = 0
                # The same-host buffer of a rank holds several messages' worth.
                for batch in batch_reads([read], local.capacity if local else None):
                    count = sum(len(part.keys) for part in batch)
                    yield rank, batch, keys[offset : offset + count], mappings
                    offset += count

        # Set by the lane that failed first, so that the others stop.
        failed = False
        batches = read_batches()

        async def load(slot: int) -> None:
            nonlocal failed
            try:
                for rank, batch, batch_keys, mappings in batches:
                    count = len(batch_keys)
                    with profile_stage(
                        "load_rpc",
                        request_id=request.request_id,
                        rank=self._rank,
                        nbytes=count * rows.row_bytes,
                        blocks=count,
                    ):
                        payload = await self._read_shard_rows(
                            transfer,
                            rank,
                            batch,
                            device,
                            stream,
                            **({"slot": slot} if slot else {}),
                        )
                    if watchdog is not None:
                        await self._wait_for_shard_io()
                    if failed or (watchdog is not None and watchdog.should_stop()):
                        return
                    scatter(payload, batch_keys, mappings)
                    if watchdog is not None:
                        watchdog.progress()
            except BaseException:
                failed = True
                raise

        # The source fills one buffer while this worker uploads the other.
        lanes = 1
        if local is not None:
            for slot in range(1, _SHARD_READ_LANES):
                if (
                    await self._attach_local_read(transfer, slot, rank=first_rank)
                    is None
                ):
                    break
                lanes += 1
        if watchdog is not None and watchdog.should_stop():
            return
        if lanes == 1:
            await load(0)
            return
        # Wait for every lane, so that no write follows this call's return.
        results = await asyncio.gather(
            *(load(slot) for slot in range(lanes)), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _ensure_shard_gpu(self, transfer) -> bool:
        """Map this rank's caches into the actor's TP GPU transfer, once."""
        rows = getattr(self, "_shard_rows", None)
        if not getattr(self, "_live_shards", False) or rows is None:
            return False
        state = self.__dict__.get("_shard_gpu_state")
        if state is not None:
            return state
        lock = self.__dict__.setdefault("_shard_gpu_lock", asyncio.Lock())
        async with lock:
            state = self.__dict__.get("_shard_gpu_state")
            if state is not None:
                return state
            await self._wait_for_shard_io()
            from torch.multiprocessing.reductions import reduce_tensor

            try:
                if any(not cache.is_cuda for cache in rows.caches.values()):
                    raise ValueError("Xavier TP GPU transfer requires CUDA caches")
                descriptors = {
                    name: reduce_tensor(cache)[1] for name, cache in rows.caches.items()
                }
                torch.cuda.synchronize()
                await transfer.register_gpu_shard_v1(
                    self._snapshot_shard,
                    self._snapshot_shards,
                    descriptors,
                    rows.layout,
                    rows.row_bytes,
                    {name: self._get_layer_group_id(name) for name in rows.caches},
                    **(
                        {"budget": self._shard_gpu_budget}
                        if getattr(self, "_shard_gpu_budget", 0)
                        else {}
                    ),
                )
                state = True
            except Exception:
                logger.warning(
                    "Xavier TP GPU transfer unavailable on rank %s; using CPU snapshots",
                    self._snapshot_shard,
                    exc_info=True,
                )
                state = False
            self._shard_gpu_state = state
            return state

    async def _load_shard_rows_gpu(
        self, transfer, request, rank, keys, mappings
    ) -> Set[int]:
        """Rows the matching rank of the source replica wrote over NIXL."""
        if not request.lease:
            return set()
        device = next(iter(self._shard_rows.caches.values())).device
        if device.type == "cuda":
            # The actor writes these slots from its own process. Earlier work
            # of this rank must be complete, as for the TP=1 GPU path.
            await self._wait_for_shard_io()
            torch.cuda.synchronize(device)
        try:
            with profile_stage(
                "gpu_shard_load",
                request_id=request.request_id,
                rank=self._rank,
                shard=self._snapshot_shard,
                blocks=len(keys),
            ):
                loaded = await transfer.load_gpu_shard_v1(
                    self._snapshot_shard, request.lease, rank, keys, mappings
                )
        except Exception:
            logger.warning(
                "Xavier TP GPU load failed on rank %s; reading from CPU",
                self._snapshot_shard,
                exc_info=True,
            )
            return set()
        return set(loaded)

    async def _attach_local_read(
        self,
        transfer,
        slot: int = 0,
        *,
        rank: Optional[int] = None,
        packed: bool = False,
    ):
        if sys.platform != "linux":
            return None
        if not getattr(self, "_place_local_reads", False):
            rank = None
        if slot or rank is not None:
            return await self._attach_local_read_lane(transfer, slot, rank)
        if any(not job.done() for job in getattr(self, "_snapshot_jobs", ())):
            # The receiver owns both packed slots until its last RPC drains.
            # Never wait for those slots on the forward path. An unavailable
            # foreground lane falls back to the standard tensor RPC.
            from ...xavier.backends.torch.local_read import LocalReadBuffer

            lane = self._foreground_read
            if lane is not None and not lane.valid():
                lane.close()
                self._foreground_read = None
                self._foreground_read_checked = False
            if not self._foreground_read_checked:
                self._foreground_read = LocalReadBuffer.attach(
                    await transfer.get_packed_read_metadata_v1(foreground=True)
                )
                self._foreground_read_checked = True
            return self._foreground_read
        local = self._local_read
        if local is not None and not local.valid():
            local.close()
            self._local_read = None
            self._local_read_checked = False
        if not self._local_read_checked:
            from ...xavier.backends.torch.local_read import LocalReadBuffer

            metadata = None
            if packed:
                try:
                    metadata = await transfer.get_packed_read_metadata_v1()
                except AttributeError as exc:
                    if "has no attribute 'get_packed_read_metadata_v1'" not in str(exc):
                        raise
            self._packed_reads = metadata is not None
            if metadata is None:
                metadata = await transfer.get_local_read_metadata_v1(
                    *self._shard_args()[:1]
                )
            self._local_read = LocalReadBuffer.attach(metadata)
            self._local_read_checked = True
        return self._local_read

    async def _attach_local_read_lane(self, transfer, slot: int, rank: Optional[int]):
        from ...xavier.backends.torch.local_read import LocalReadBuffer

        lanes = self.__dict__.setdefault("_local_read_lanes", {})
        key = (rank, slot)
        local = lanes.get(key)
        if local is not None and not local.valid():
            del lanes[key]
            local.close()
        if key not in lanes:
            if rank is None:
                metadata = await transfer.get_local_read_metadata_v1(
                    self._snapshot_shard, slot
                )
            else:
                metadata = await transfer.get_placed_read_metadata_v1(
                    rank, self._snapshot_shard, slot
                )
            if self.__dict__.get("_local_read_lanes") is not lanes:
                return None  # Shutdown ran during the metadata RPC.
            if key not in lanes:
                local = LocalReadBuffer.attach(metadata)
                # Cache a failed primary attach like _local_read_checked. A
                # second lane may become available once every shard has one.
                if local is None and slot:
                    return None
                lanes[key] = local
        return lanes[key]

    async def _upload_shard(
        self,
        payload: torch.Tensor,
        device: torch.device,
        stream: Optional[torch.cuda.Stream],
        slot: int,
    ) -> torch.Tensor:
        @torch.inference_mode()
        def upload():
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                with profile_stage("local_read_upload", device=device, slot=slot):
                    return (
                        payload.clone()
                        if payload.device == device
                        else payload.to(device)
                    )

        # Synchronous restores must run to completion inside start_load_kv.
        if stream is None:
            return upload()
        if (
            device.type != "cuda"
            or payload.is_cuda
            or payload.nbytes < _SHARD_UPLOAD_MIN_BYTES
        ):
            return upload()

        # The shared mapping is pageable. Perform the blocking copy on one
        # worker, on the restore stream, without moving actor RPCs or scatter
        # off the engine thread. Retain the lease until DMA has finished.
        from ...xavier.backends.torch.gpu_transfer import finish_before_cancel

        if self._shard_uploader is None:
            self._shard_uploader = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="xavier-upload",
                initializer=torch.cuda.set_device,
                initargs=(device,),
            )
        future = asyncio.get_running_loop().run_in_executor(
            self._shard_uploader, upload
        )
        return await finish_before_cancel(future)

    async def _read_shard_rows(
        self,
        transfer,
        rank,
        reads,
        device,
        stream: Optional[torch.cuda.Stream] = None,
        *,
        slot: int = 0,
    ) -> torch.Tensor:
        """One batch of rows on ``device``, owned by the caller."""
        nbytes = sum(read.nbytes for read in reads)
        local = await self._attach_local_read(transfer, slot, rank=rank)
        if local is not None:
            if stream is not None:
                await self._wait_for_shard_io()
            with profile_stage("local_read_wait", rank=rank, nbytes=nbytes):
                lease = await transfer.read_request_blocks_local_v1(
                    rank, reads, local.token
                )
            if lease is not None:
                try:
                    if stream is not None:
                        await self._wait_for_shard_io()
                    return await self._upload_shard(
                        local.view(lease, nbytes), device, stream, slot
                    )
                finally:
                    await transfer.release_local_read_v1(lease)
        if stream is not None:
            await self._wait_for_shard_io()
        payload = await transfer.read_request_blocks_v1(rank, reads)
        if payload.device == device:
            return payload
        if stream is not None:
            await self._wait_for_shard_io()
        return await self._upload_shard(payload, device, stream, slot)

    def _load_layer_blocks(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        request: XavierLoadRequest,
    ) -> None:
        for from_rank, src_to_dst in request.transfers.items():
            if not src_to_dst:
                continue
            for kv_layer_name, kv_tensor in self._iter_kv_tensors(layer_name, kv_layer):
                src_to_dst = self._get_local_transfer_map(
                    request, kv_layer_name, from_rank
                )
                if not src_to_dst:
                    continue
                kv_tensor = block_major_view(kv_tensor, self._num_cache_blocks)
                local_block_ids = list(src_to_dst.values())
                # Pass the logical dtype so the producer can validate its snapshot.
                recv_shape = (len(local_block_ids), *tuple(kv_tensor.shape[1:]))
                with profile_stage(
                    "load_rpc",
                    request_id=request.request_id,
                    layer=kv_layer_name,
                    blocks=len(local_block_ids),
                    rank=self._rank,
                ):
                    blocks = self._call(
                        self._read_layer_blocks(
                            kv_layer_name,
                            from_rank,
                            src_to_dst,
                            recv_shape,
                            kv_tensor.dtype,
                        )
                    )
                with profile_stage(
                    "load_h2d",
                    device=kv_tensor.device,
                    request_id=request.request_id,
                    layer=kv_layer_name,
                    nbytes=blocks.numel() * blocks.element_size(),
                    rank=self._rank,
                ):
                    if (
                        kv_tensor.dtype == torch.bfloat16
                        and blocks.dtype == XAVIER_BF16_TRANSPORT_DTYPE
                    ):
                        blocks = blocks.view(torch.bfloat16)
                    elif blocks.dtype != kv_tensor.dtype:
                        raise RuntimeError(
                            f"Unexpected Xavier KV dtype {blocks.dtype} for cache {kv_tensor.dtype}"
                        )
                    kv_tensor[
                        torch.tensor(local_block_ids, device=kv_tensor.device)
                    ] = blocks.to(device=kv_tensor.device, non_blocking=True)
                logger.debug(
                    "Load Xavier V1 blocks: request=%s rank=%s from_rank=%s layer=%s blocks=%s",
                    request.request_id,
                    self._rank,
                    from_rank,
                    kv_layer_name,
                    len(local_block_ids),
                )

    def _stage_missing_registered_layers(
        self, requests: List[XavierStoreRequest]
    ) -> None:
        if getattr(self, "_gpu_budget", None) is not None:
            self._call(self._stage_gpu_requests(requests))
            return
        if not self._registered_kv_caches:
            return
        if getattr(self, "_shard_rows", None) is not None:
            self._call(self._stage_shard_rows(requests))
            return

        self._call(self._stage_cpu_requests(requests))

    def _cpu_export_batches(
        self, requests: List[XavierStoreRequest], *, gpu_only: bool = False
    ) -> Iterator[_CPUExportBatch]:
        caches = {
            name: block_major_view(tensor, self._num_cache_blocks)
            for layer, cache in self._registered_kv_caches.items()
            for name, tensor in self._iter_kv_tensors(layer, cache)
        }
        block_bytes = sum(
            (
                ((math.prod(tensor.shape[1:]) * tensor.element_size() + 7) // 8 * 8)
                if gpu_only
                else math.prod(tensor.shape[1:]) * tensor.element_size()
            )
            for tensor in caches.values()
        )
        if not block_bytes:
            return
        # Keep every layer of a block in the same RPC. One oversized block is
        # indivisible, just as on the read path.
        batch_size = max(1, _MAX_EXPORT_BYTES // block_bytes)
        keys: List[int] = []
        sources: Dict[str, List[int]] = {name: [] for name in caches}
        for original in requests:
            request = self._without_null_blocks(original)
            if request is None:
                continue
            layer_ids = {
                name: self._get_source_block_ids(request, name) for name in caches
            }
            count = min(
                len(request.block_hashes),
                len(request.block_ids),
                *(len(ids) for ids in layer_ids.values()),
            )
            for i in range(count):
                keys.append(request.block_hashes[i])
                for name, ids in layer_ids.items():
                    sources[name].append(ids[i])
                if len(keys) == batch_size:
                    if gpu_only:
                        yield self._prepare_cpu_export(
                            caches, keys, sources, gpu_only=True
                        )
                    else:
                        yield self._prepare_cpu_export(caches, keys, sources)
                    keys = []
                    sources = {name: [] for name in caches}
        if keys:
            if gpu_only:
                yield self._prepare_cpu_export(caches, keys, sources, gpu_only=True)
            else:
                yield self._prepare_cpu_export(caches, keys, sources)

    def _prepare_cpu_export(
        self,
        caches: Dict[str, torch.Tensor],
        keys: List[int],
        sources: Dict[str, List[int]],
        *,
        gpu_only: bool = False,
    ) -> _CPUExportBatch:
        if gpu_only and self._packed_gather is not None:
            slot, output = None, None
            arena = self._gpu_export_arena
            if (
                arena is not None
                and len(keys) * self._packed_gather.row_bytes <= arena.slot_bytes
            ):
                slot, output = arena.allocate(
                    (len(keys), self._packed_gather.row_bytes)
                )
            stream = None
            with profile_stage(
                "store_gather",
                device=self._packed_gather.device,
                blocks=len(keys),
                rank=self._rank,
            ):
                try:
                    if output is not None:
                        model_stream = torch.cuda.current_stream(
                            self._packed_gather.device
                        )
                        stream = self._cpu_export_streams.get(
                            self._packed_gather.device
                        )
                        if stream is None:
                            stream = torch.cuda.Stream(
                                device=self._packed_gather.device
                            )
                            self._cpu_export_streams[self._packed_gather.device] = (
                                stream
                            )
                        stream.wait_stream(model_stream)
                    with (
                        torch.cuda.stream(stream)
                        if stream is not None
                        else nullcontext()
                    ):
                        if output is None:
                            packed, owners = self._packed_gather(sources)
                        else:
                            packed, owners = self._packed_gather(sources, output)
                            assert arena is not None and slot is not None
                            arena.record(slot, tuple(packed.shape))
                            fence = torch.cuda.Event()
                            fence.record(stream)
                            self._gpu_export_fence = fence
                except BaseException:
                    if slot is not None:
                        if stream is not None:
                            stream.synchronize()
                        assert arena is not None
                        arena.release([slot])
                    raise
            return (
                _PackedExportEntries(keys, packed, self._packed_gather.layers, slot),
                owners,
                [],
            )
        entries = []
        owners = []
        events = {}
        indices_by_source = {}
        try:
            for name, tensor in caches.items():
                with profile_stage(
                    "store_d2h",
                    device=tensor.device,
                    layer=name,
                    blocks=len(keys),
                    rank=self._rank,
                ):
                    source = (tensor.device, tuple(sources[name]))
                    if source not in indices_by_source:
                        if tensor.is_cuda:
                            host_indices = torch.tensor(
                                sources[name], dtype=torch.long, pin_memory=True
                            )
                            indices_by_source[source] = host_indices.to(
                                tensor.device, non_blocking=True
                            )
                            owners.append(host_indices)
                        else:
                            indices_by_source[source] = torch.tensor(
                                sources[name], device=tensor.device, dtype=torch.long
                            )
                    indices = indices_by_source[source]
                    gathered = tensor.index_select(0, indices).detach()
                    if gpu_only:
                        entries.append((name, keys, gathered))
                        continue
                    if tensor.is_cuda:
                        if tensor.device not in events:
                            events[tensor.device] = torch.cuda.Event()
                        event = events[tensor.device]
                        blocks = torch.empty_like(
                            gathered, device="cpu", pin_memory=True
                        )
                        # Retain both sides until the event has completed, including
                        # when allocation, staging or an actor RPC fails.
                        owners.append(gathered)
                        entries.append((name, keys, blocks))
                        stream = self._cpu_export_streams.get(tensor.device)
                        if stream is None:
                            stream = torch.cuda.Stream(device=tensor.device)
                            self._cpu_export_streams[tensor.device] = stream
                        # Source gathers precede future writes on the model
                        # stream. Only immutable gathered buffers cross to the
                        # copy stream, so subsequent forwards need not wait for
                        # PCIe D2H traffic.
                        stream.wait_stream(torch.cuda.current_stream(tensor.device))
                        with torch.cuda.stream(stream):
                            blocks.copy_(gathered, non_blocking=True)
                            event.record(stream)
                    else:
                        entries.append((name, keys, gathered.contiguous()))
        except BaseException:
            for event in events.values():
                event.synchronize()
            raise
        return entries, owners, list(events.values())

    def _cache_export_block_bytes(self) -> int:
        return sum(
            (
                math.prod(block_major_view(tensor, self._num_cache_blocks).shape[1:])
                * tensor.element_size()
                + 7
            )
            // 8
            * 8
            for layer, cache in self._registered_kv_caches.items()
            for _, tensor in self._iter_kv_tensors(layer, cache)
        )

    def _cpu_export_size(self, requests: List[XavierStoreRequest]) -> int:
        if self._cpu_export_block_bytes is None:
            self._cpu_export_block_bytes = self._cache_export_block_bytes()
        return (
            sum(len(request.block_hashes) for request in requests)
            * self._cpu_export_block_bytes
        )

    def _can_queue_ipc_export(self, requests: List[XavierStoreRequest]) -> bool:
        # TP workers copy their shard to host memory themselves. A CUDA IPC
        # export would make the single TransferActor wait on a GPU that may be
        # held in a collective by a rank still waiting for this actor's reads.
        return (
            sys.platform == "linux"
            and getattr(self, "_snapshot_shards", 1) == 1
            and self._gpu_budget is None
            and bool(self._registered_kv_caches)
            and all(
                tensor.is_cuda
                for layer, cache in self._registered_kv_caches.items()
                for _, tensor in self._iter_kv_tensors(layer, cache)
            )
            and self._cpu_export_size(requests) <= self._ipc_export_budget
        )

    def _admit_shard_stages(
        self, requests: List[XavierStoreRequest]
    ) -> List[XavierStoreRequest]:
        """Bound what one TP worker stages synchronously in a step.

        Every rank sees the same requests and block sizes, so all of them
        admit the same leading blocks and those blocks become complete.
        Skipped blocks remain eligible when a later request repeats them.
        """
        # A block this worker staged is unpublished until its peers stage
        # theirs, and a chunked prefill asks for it again in the next step.
        # Staging it twice would spend the step's budget on nothing and leave
        # this rank behind its peers on the new blocks.
        now = time.monotonic()
        staged = self.__dict__.setdefault("_shard_staged", {})
        for key in [key for key, expiry in staged.items() if expiry <= now]:
            del staged[key]
        requests = self._missing_store_requests(requests, set(staged))
        count = sum(len(request.block_hashes) for request in requests)
        if not count:
            return []
        max_blocks = _MAX_SHARD_STAGE_BYTES // (
            self._cpu_export_size(requests) // count
        )
        admitted = []
        for request in requests:
            take = min(len(request.block_hashes), max_blocks)
            if take:
                admitted.append(
                    XavierStoreRequest(
                        request.request_id,
                        request.block_ids[:take],
                        request.block_hashes[:take],
                        [group[:take] for group in request.block_ids_by_group],
                    )
                )
                max_blocks -= take
            if not max_blocks:
                break
        staged.update(
            (key, now + _SHARD_STAGE_GRACE_SECONDS)
            for request in admitted
            for key in request.block_hashes
        )
        return admitted

    def _shard_stage_state(self) -> Optional[_ShardStage]:
        state = self.__dict__.get("_shard_stage")
        if state is None:
            state = self._shard_stage = _ShardStage()
            rows = getattr(self, "_shard_rows", None)
            if sys.platform == "linux" and rows is not None:
                from ...xavier.backends.torch.local_read import SharedReadBuffer

                devices = {tensor.device for tensor in rows.caches.values()}
                if len(devices) == 1 and (device := devices.pop()).type == "cuda":
                    state.cpus = cuda_local_cpus(device)
                    logger.debug("Xavier staging %s on CPUs %s", device, state.cpus)
                try:
                    # tmpfs places pages at fallocate, before the first write.
                    with local_cpus(state.cpus):
                        for _ in range(_SHARD_STAGE_BUFFERS):
                            state.buffers.append(SharedReadBuffer(reserve=True))
                except OSError:
                    logger.warning(
                        "Xavier cannot reserve shared memory for TP shard "
                        "staging; staging through actor RPCs instead",
                        exc_info=True,
                    )
                    self._close_shard_stage()
                if state.buffers and state.buffers[0].capacity < rows.row_bytes:
                    self._close_shard_stage()  # One row does not fit a buffer.
                state.free = list(state.buffers)
                if state.buffers:
                    state.start_copier()
        return state if state.buffers else None

    def _close_shard_stage(self) -> None:
        state = self.__dict__.get("_shard_stage")
        if state is None:
            return
        if state.copier is not None:
            state.copier.shutdown()
            state.copier = None
        for task, _, _, _ in state.jobs:
            task.cancel()
        for _, _, event, _, _ in state.copies:
            if event is not None:
                event.synchronize()  # The copy still writes its host buffer.
        state.jobs.clear()
        state.copies.clear()
        state.pending.clear()
        state.check.clear()
        state.free.clear()
        for buffer in state.buffers:
            try:
                buffer.close()
            except BufferError:
                logger.debug("Xavier shard staging buffer is still referenced")
        state.buffers.clear()

    def _accept_shard_drains(self, metadata: XavierConnectorMetadata) -> None:
        """Track the finished requests this step's metadata hands over."""
        if metadata is self.__dict__.get("_drain_metadata"):
            return  # wait_for_save and get_finished both see each step.
        self._drain_metadata = metadata
        if not metadata.drain_requests:
            return
        now = time.monotonic()
        draining = self.__dict__.setdefault("_shard_draining", {})
        for request in metadata.drain_requests:
            if request.request_id not in draining:
                draining[request.request_id] = _ShardDrain(
                    request, set(request.block_hashes), now, now
                )

    def _shard_drain_requests(self) -> List[XavierStoreRequest]:
        """The blocks of finished requests this worker has not staged, oldest
        request first."""
        requests = []
        for drain in self.__dict__.get("_shard_draining", {}).values():
            request = drain.request
            if drain.cursor < 0:
                requests.append(request)
                continue
            # Offer at most a step's worth per request. Only advance past
            # gathered rows: a busy or reduced buffer pool may take fewer.
            limit = max(1, _MAX_SHARD_STAGE_BYTES // self._shard_rows.row_bytes)
            indices = []
            for i in range(drain.cursor, len(request.block_hashes)):
                if request.block_hashes[i] in drain.remaining:
                    indices.append(i)
                    if len(indices) == limit:
                        break
            if indices:
                requests.append(
                    XavierStoreRequest(
                        request.request_id,
                        [request.block_ids[i] for i in indices],
                        [request.block_hashes[i] for i in indices],
                        [
                            [group[i] for i in indices] if group else []
                            for group in request.block_ids_by_group
                        ],
                    )
                )
        return requests

    def _note_shard_drains(self, offered: List[XavierStoreRequest]) -> None:
        """Mark blocks of finished requests that are gathered or stored.

        A gathered block is done: the gather is ordered before later writes
        on the model stream. It counts as soon as it is pending, because its
        key leaves ``pending`` again when the actor replies, and the actor
        confirms it only once every rank has staged its row.
        """
        state = self.__dict__.get("_shard_stage")
        draining = self.__dict__.get("_shard_draining")
        if state is None or not draining:
            return
        # Include other requests' rows: a shared prefix may make progress
        # even while this request waits behind another in the drain queue.
        ready = {
            key
            for request in offered
            for key in request.block_hashes
            if key in state.pending or key in state.known
        }
        now = time.monotonic()
        for drain in draining.values():
            before = len(drain.remaining)
            drain.remaining.difference_update(ready)
            if len(drain.remaining) < before:
                drain.progress_at = now
            hashes = drain.request.block_hashes
            drain.cursor = max(0, drain.cursor)
            while (
                drain.cursor < len(hashes)
                and hashes[drain.cursor] not in drain.remaining
            ):
                drain.cursor += 1

    def _finish_shard_drains(self) -> set[str]:
        """Finished requests whose blocks this worker no longer needs.

        A request is released when all of its blocks are gathered or stored,
        or when staging made no progress for a while: its remaining blocks
        then stay optional, as before.
        """
        metadata = getattr(self, "_connector_metadata", None)
        if isinstance(metadata, XavierConnectorMetadata):
            self._accept_shard_drains(metadata)
        draining = self.__dict__.get("_shard_draining")
        staged_here = self.__dict__.pop("_shard_drain_pass", False)
        if not draining:
            return set()
        state = self.__dict__.get("_shard_stage")
        usable = (
            state is not None
            and bool(state.buffers)
            and getattr(self, "_kv_schema_complete", False)
        )
        if usable and not staged_here:
            # No wait_for_save since the last call, as in steps without a
            # forward pass on vLLM versions that skip it there.
            usable = self._save_shard_blocks(self._shard_drain_requests())
        now = time.monotonic()
        done = set()
        for request_id, drain in list(draining.items()):
            if (
                usable
                and drain.remaining
                and now - drain.progress_at < _SHARD_DRAIN_STALL_SECONDS
                and now - drain.started < _SHARD_DRAIN_MAX_SECONDS
            ):
                continue
            if drain.remaining:
                logger.debug(
                    "Xavier released finished request %s with %d of %d blocks "
                    "not staged",
                    request_id,
                    len(drain.remaining),
                    len(drain.request.block_hashes),
                )
            del draining[request_id]
            done.add(request_id)
        return done

    def _save_shard_blocks(self, pending: List[XavierStoreRequest]) -> bool:
        """Hand this TP rank's rows of new blocks to the actor without waiting.

        The step only starts the copy of the rows off the device. A later step
        moves the finished copy into same-host buffers this worker owns and
        sends the actor a request it does not wait for; the actor copies the
        rows, publishes a block once every rank has delivered its row, and
        its reply frees the buffers. Nothing here waits for the device or for
        another process.

        Returns False when the buffers are unavailable: the caller then stages
        through actor RPCs.
        """
        state = self._shard_stage_state()
        if state is None:
            return False
        self._poll_shard_stages()
        if not state.buffers:
            return False  # The actor could not attach: buffers were closed.
        now = time.monotonic()
        known = state.known
        skip = set(state.pending)
        for request in pending:
            for key in request.block_hashes:
                until = known.get(key)
                if until is None or key in skip:
                    continue
                skip.add(key)
                if until <= now:
                    # Ask the actor again, with the next request and without
                    # waiting: the store may have evicted the block.
                    state.check.append(key)
                    known[key] = now + _SHARD_STAGE_TRUST_SECONDS
        if len(state.copies) < _SHARD_STAGE_COPIES:
            # A step's rows have to fit the pool, which shrinks when retired
            # buffers cannot be replaced.
            rows = self._shard_rows
            pool = len(state.buffers) * (state.buffers[0].capacity // rows.row_bytes)
            budget = min(_MAX_SHARD_STAGE_BYTES, pool * rows.row_bytes)
            missing = self._missing_store_requests(
                pending, skip, limit=max(1, budget // rows.row_bytes)
            )
            keys, sources = self._shard_row_sources(missing, budget)
            if keys:
                state.copies.append(
                    (keys, *self._copy_shard_rows(state, sources, len(keys)))
                )
                state.pending.update(keys)
        self._poll_shard_stages()
        self._note_shard_drains(pending)
        return True

    def _shard_row_sources(
        self, requests: List[XavierStoreRequest], max_bytes: int
    ) -> Tuple[List[int], Dict[str, List[int]]]:
        """Leading blocks of the requests, and where each cache holds them."""
        rows = self._shard_rows
        keys: List[int] = []
        sources: Dict[str, List[int]] = {name: [] for name in rows.caches}
        for original in requests:
            request = self._without_null_blocks(original)
            if request is None:
                continue
            layer_ids = {
                name: self._get_source_block_ids(request, name) for name in rows.caches
            }
            count = min(
                len(request.block_hashes),
                len(request.block_ids),
                *(len(ids) for ids in layer_ids.values()),
            )
            keys.extend(request.block_hashes[:count])
            for name, ids in layer_ids.items():
                sources[name].extend(ids[:count])
        # Every rank sees the same requests and row sizes, so the ranks keep
        # the same leading blocks when a step offers more than the budget.
        # Blocks left out are offered again by the next step, and once the
        # request finishes, by its drain (see ``_finish_shard_drains``).
        total = min(len(keys), max(1, max_bytes // rows.row_bytes))
        return keys[:total], {name: ids[:total] for name, ids in sources.items()}

    def _gather_shard_rows(
        self, sources: Dict[str, List[int]], count: int
    ) -> Tuple[torch.Tensor, List[Any]]:
        """One row per block on the caches' device: every cache's bytes."""
        rows = self._shard_rows
        parts = []
        owners: List[Any] = []  # Pinned indices outlive their uploads.
        for name, tensor in rows.caches.items():
            index = torch.tensor(sources[name], dtype=torch.long)
            if tensor.is_cuda:
                owners.append(index.pin_memory())
                index = owners[-1].to(tensor.device, non_blocking=True)
            parts.append(
                tensor.index_select(0, index).reshape(count, -1).view(torch.uint8)
            )
        if len({part.device for part in parts}) > 1:
            parts = [part.cpu() for part in parts]
        return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)), owners

    def _copy_shard_rows(
        self, state: _ShardStage, sources: Dict[str, List[int]], count: int
    ) -> Tuple[torch.Tensor, Any, List[Any], Optional[torch.Tensor]]:
        """Start copying the rows to host memory; the event marks completion."""
        gathered, owners = self._gather_shard_rows(sources, count)
        if not gathered.is_cuda:
            return gathered, None, owners, None
        if state.pinned is None:
            with local_cpus(state.cpus):
                state.pinned = [
                    torch.empty(_MAX_SHARD_STAGE_BYTES, dtype=torch.uint8).pin_memory()
                    for _ in range(_SHARD_STAGE_COPIES)
                ]
        slot = None
        if state.pinned and state.pinned[-1].numel() >= gathered.numel():
            slot = state.pinned.pop()
            host = slot[: gathered.numel()].view(gathered.shape)
        else:
            host = torch.empty_like(gathered, device="cpu", pin_memory=True)
        stream = self._cpu_export_streams.get(gathered.device)
        if stream is None:
            stream = torch.cuda.Stream(device=gathered.device)
            self._cpu_export_streams[gathered.device] = stream
        # The gather is ordered before later writes on the model stream. Only
        # its immutable result crosses to the copy stream, so the following
        # forward passes do not wait for the copy.
        stream.wait_stream(torch.cuda.current_stream(gathered.device))
        event = torch.cuda.Event()
        with torch.cuda.stream(stream):
            host.copy_(gathered, non_blocking=True)
            event.record(stream)
        owners.append(gathered)
        return host, event, owners, slot

    async def _send_shard_stage(self, stages, check):
        transfer = await self._get_transfer_ref()
        rows = self._shard_rows
        return await transfer.stage_shard_blocks_v1(
            self._snapshot_shard,
            [(buffer.metadata(), lease, keys) for buffer, lease, keys in stages],
            rows.layer,
            rows.row_bytes,
            check,
            self._xavier_config.get("block_tracker_address"),
            self._xavier_config.get("block_tracker_uid"),
        )

    def _poll_shard_stages(self) -> None:
        state = self.__dict__.get("_shard_stage")
        if state is None or not (state.jobs or state.copies or state.check):
            return
        if state.jobs:
            self._call(asyncio.sleep(0))
            now = time.monotonic()
            for job in [job for job in state.jobs if job[0].done()]:
                task, leases, staged, check = job
                state.jobs.remove(job)
                state.pending.difference_update(staged)
                try:
                    present = task.result()
                except (Exception, asyncio.CancelledError):
                    logger.warning(
                        "Optional Xavier shard staging failed; future requests "
                        "can stage the blocks again",
                        exc_info=True,
                    )
                    present = ()
                    # The outcome is unknown: the actor may still be copying
                    # these buffers. Never write to them again.
                    self._retire_shard_buffers(state, [b for b, _ in leases])
                else:
                    # Only an acknowledged request frees its buffers.
                    for buffer, lease in leases:
                        buffer.release(lease)
                        state.free.append(buffer)
                if present is None:
                    # The actor cannot attach the buffers. Use its RPCs.
                    self._close_shard_stage()
                    return
                confirmed = set(present)
                for key in (*staged, *check):
                    if key in confirmed:
                        state.known[key] = now + _SHARD_STAGE_TRUST_SECONDS
                    else:
                        state.known.pop(key, None)
            if len(state.known) > max(4096, 2 * self._num_cache_blocks):
                # The store cannot hold more blocks; forget stale ones.
                for key in [k for k, until in state.known.items() if until <= now]:
                    del state.known[key]
        if not state.buffers:
            self._close_shard_stage()  # Every buffer was retired: use RPCs.
            return
        # Move finished copies into free buffers, oldest first.
        rows = self._shard_rows
        per_buffer = state.buffers[0].capacity // rows.row_bytes
        submitted = False
        while state.copies:
            keys, host, event, _, slot = state.copies[0]
            if event is not None and not event.query():
                break
            if len(state.buffers) * per_buffer < len(keys):
                # Buffers were retired after this copy was sized and not all
                # of them could be replaced: it no longer fits the pool, free
                # or not. Send it through the actor's RPCs instead of waiting
                # forever; later copies are sized for the surviving pool.
                state.copies.pop(0)
                self._stage_copied_shard_rows(state, keys, host)
                if slot is not None and state.pinned is not None:
                    state.pinned.append(slot)
                continue
            if len(state.free) * per_buffer < len(keys):
                break  # Temporary: replies will free the buffers.
            state.copies.pop(0)
            stages = []
            for offset in range(0, len(keys), per_buffer):
                count = min(per_buffer, len(keys) - offset)
                buffer = state.free.pop()
                source = host[offset : offset + count]
                if state.copier is None:
                    with local_cpus(state.cpus):
                        lease = _fill_stage_buffer(buffer, source, rows.row_bytes)
                else:
                    # Finish the host copy before submitting its lease or
                    # returning the page-locked slot to the next D2H.
                    lease = state.copier.submit(
                        _fill_stage_buffer, buffer, source, rows.row_bytes
                    ).result()
                stages.append((buffer, lease, keys[offset : offset + count]))
            self._submit_shard_stage(state, stages, keys)
            submitted = True
            if slot is not None and state.pinned is not None:
                state.pinned.append(slot)  # The rows left the page-locked slot.
        if state.check and not state.copies:
            self._submit_shard_stage(state, [], [])
            submitted = True
        if submitted:
            # Send the requests; a later step collects the replies.
            self._call(asyncio.sleep(0))

    def _stage_copied_shard_rows(
        self, state: _ShardStage, keys: List[int], host: torch.Tensor
    ) -> None:
        """Send rows already copied off the device through actor RPCs."""
        rows = self._shard_rows

        async def send():
            transfer = await self._get_transfer_ref()
            per_call = max(1, _MAX_EXPORT_BYTES // rows.row_bytes)
            for offset in range(0, len(keys), per_call):
                part = host[offset : offset + per_call]
                await transfer.stage_layer_batches_v1(
                    [(rows.layer, keys[offset : offset + len(part)], part.reshape(-1))],
                    [((len(part), rows.row_bytes), torch.uint8)],
                )
            await transfer.refresh_snapshot_blocks_v1(
                keys,
                {rows.layer},
                self._xavier_config.get("block_tracker_address"),
                self._xavier_config.get("block_tracker_uid"),
            )

        state.pending.difference_update(keys)
        try:
            self._call(send())
        except Exception:
            logger.warning(
                "Optional Xavier shard staging failed; future requests can "
                "stage the blocks again",
                exc_info=True,
            )
            return
        until = time.monotonic() + _SHARD_STAGE_TRUST_SECONDS
        state.known.update((key, until) for key in keys)

    @staticmethod
    def _retire_shard_buffers(state: _ShardStage, buffers: List[Any]) -> None:
        """Drop buffers a peer may still read, replacing them where possible."""
        from ...xavier.backends.torch.local_read import SharedReadBuffer

        for buffer in buffers:
            state.buffers.remove(buffer)
            try:
                # Closing invalidates the buffer for the actor's next attach.
                buffer.close()
            except BufferError:
                logger.debug("Retired Xavier staging buffer is still referenced")
            try:
                with local_cpus(state.cpus):
                    fresh = SharedReadBuffer(reserve=True)
            except OSError:
                continue  # Fewer buffers; without any, the worker uses RPCs.
            state.buffers.append(fresh)
            state.free.append(fresh)

    def _submit_shard_stage(self, state: _ShardStage, stages, keys) -> None:
        if self._loop is None:
            self._loop = acquire_actor_loop()
        check, state.check = state.check, []
        task = self._loop.create_task(self._send_shard_stage(stages, check))
        state.jobs.append(
            (task, [(buffer, lease) for buffer, lease, _ in stages], list(keys), check)
        )

    async def _stage_shard_rows(self, requests: List[XavierStoreRequest]) -> None:
        """Without same-host buffers, send the rows to the actor and wait."""
        rows = self._shard_rows
        transfer = await self._get_transfer_ref()
        keys, sources = self._shard_row_sources(requests, _MAX_SHARD_STAGE_BYTES)
        per_call = max(1, _MAX_EXPORT_BYTES // rows.row_bytes)
        for offset in range(0, len(keys), per_call):
            count = min(per_call, len(keys) - offset)
            part = {name: ids[offset : offset + count] for name, ids in sources.items()}
            gathered, _ = self._gather_shard_rows(part, count)
            await transfer.stage_layer_batches_v1(
                [
                    (
                        rows.layer,
                        keys[offset : offset + count],
                        gathered.cpu().reshape(-1),
                    )
                ],
                [((count, rows.row_bytes), torch.uint8)],
            )

    def _admit_cpu_exports(
        self, requests: List[XavierStoreRequest]
    ) -> List[XavierStoreRequest]:
        arena = self._gpu_export_arena
        assert arena is not None
        count = sum(len(request.block_hashes) for request in requests)
        if not count or not arena.available:
            return []
        block_bytes = self._cpu_export_size(requests) // count
        pending_bytes = sum(entry[1] for entry in self._ipc_export_jobs.values())
        max_blocks = min(
            max(0, self._ipc_export_budget - pending_bytes) // block_bytes,
            len(arena.available)
            * (min(arena.slot_bytes, _MAX_EXPORT_BYTES) // block_bytes),
        )
        if max_blocks >= count:
            return requests
        admitted = []
        for request in requests:
            take = min(len(request.block_hashes), max_blocks)
            if take:
                admitted.append(
                    XavierStoreRequest(
                        request.request_id,
                        request.block_ids[:take],
                        request.block_hashes[:take],
                        [group[:take] for group in request.block_ids_by_group],
                    )
                )
                max_blocks -= take
            if not max_blocks:
                break
        return admitted

    def _prepare_ipc_export(
        self, batches: List[_CPUExportBatch], nbytes: int
    ) -> Tuple[str, list, List[int]]:
        from torch.multiprocessing.reductions import reduce_tensor

        ticket = uuid.uuid4().hex
        descriptors = []
        owners = []
        slots = []
        for entries, indices, _ in batches:
            if not entries:
                continue
            if isinstance(entries, _PackedExportEntries):
                packed, layers = entries.packed, entries.layers
            else:
                count = len(entries[0][1])
                pieces, layers, offset = [], [], 0
                for name, keys, value in entries:
                    if offset % 8:
                        padding = 8 - offset % 8
                        pieces.append(
                            torch.zeros(
                                (count, padding), dtype=torch.uint8, device=value.device
                            )
                        )
                        offset += padding
                    part = value.view(torch.uint8).reshape(count, -1)
                    layers.append(
                        (
                            name,
                            tuple(value.shape[1:]),
                            value.dtype,
                            offset,
                            part.shape[1],
                        )
                    )
                    pieces.append(part)
                    offset += part.shape[1]
                if offset % 8:
                    pieces.append(
                        torch.zeros(
                            (count, 8 - offset % 8),
                            dtype=torch.uint8,
                            device=pieces[0].device,
                        )
                    )
                packed = torch.cat(pieces, dim=1)
            if isinstance(entries, _PackedExportEntries) and entries.slot is not None:
                assert self._gpu_export_arena is not None
                slots.append(entries.slot)
                descriptor = {
                    "gpu_export": self._gpu_export_arena.source,
                    "slot": entries.slot,
                    "shape": tuple(packed.shape),
                }
            else:
                descriptor = reduce_tensor(packed)[1]
            keys = (
                entries.keys
                if isinstance(entries, _PackedExportEntries)
                else entries[0][1]
            )
            descriptors.append((keys, descriptor, layers))
            owners.append(packed)
            owners.extend(indices)
        all_keys = {key for keys, _, _ in descriptors for key in keys}
        # Keep ownership even if an enqueue acknowledgement is lost; the actor
        # may already have started copying these IPC buffers.
        self._ipc_export_jobs[ticket] = (all_keys, nbytes, owners)
        if slots:
            self._gpu_export_tickets[ticket] = slots

        return ticket, descriptors, slots

    async def _send_ipc_export(
        self, ticket: str, descriptors: list, slots: List[int]
    ) -> None:
        transfer = await self._get_transfer_ref()
        # Serialize registration and recovery. Each mapping owns one set of CUDA
        # IPC references for the lifetime of the actor, shared by all exports.
        async with self._gpu_mapping_lock:

            async def register():
                assert self._gpu_export_arena is not None
                await transfer.register_snapshot_export_source_v1(
                    self._gpu_export_arena.source, self._gpu_export_arena.metadata()
                )
                self._gpu_export_registered = True

            async def enqueue():
                return await transfer.enqueue_snapshot_export_v1(
                    ticket,
                    descriptors,
                    self._xavier_config.get("block_tracker_address"),
                    self._xavier_config.get("block_tracker_uid"),
                )

            try:
                if slots and not self._gpu_export_registered:
                    await register()
                if await enqueue() is False:
                    self._exported_keys.clear()
                    self._export_refresh_at = 0
                    await register()
                    if await enqueue() is False:
                        raise RuntimeError("Xavier export source registration lost")
            except BaseException:
                self._gpu_export_registered = False
                raise

    async def _queue_ipc_export(
        self, batches: List[_CPUExportBatch], nbytes: int
    ) -> None:
        await self._send_ipc_export(*self._prepare_ipc_export(batches, nbytes))

    def _enqueue_ipc_export(self, batches: List[_CPUExportBatch], nbytes: int) -> None:
        # Only the reusable arena has a source-close handshake that drains late
        # submissions before freeing GPU storage. Legacy per-batch CUDA IPC
        # exports retain their synchronous acknowledgement and cleanup behavior.
        if self._gpu_export_arena is None or not all(
            isinstance(entries, _PackedExportEntries) and entries.slot is not None
            for entries, _, _ in batches
        ):
            self._call(self._queue_ipc_export(batches, nbytes))
            return
        ticket, descriptors, slots = self._prepare_ipc_export(batches, nbytes)
        if self._loop is None:
            self._loop = acquire_actor_loop()
        # Own slots and index tensors before scheduling the RPC. Advance the
        # existing EngineCore loop to submit it without waiting for an ACK.
        # Subsequent polling progresses the task; the actor copies and publishes
        # independently once it receives the immutable arena descriptor.
        self._ipc_export_enqueues[ticket] = self._loop.create_task(
            self._send_ipc_export(ticket, descriptors, slots)
        )
        self._call(asyncio.sleep(0))

    def _poll_ipc_exports(self, *, wait: bool = False) -> None:
        # Completion hooks are also used by connectors without CPU exports.
        # With no owned payloads, neither export RPCs nor their state is needed.
        if not getattr(self, "_ipc_export_jobs", None):
            return
        if self._ipc_export_enqueues or self._ipc_export_poll is not None:
            self._call(asyncio.sleep(0))
        submission_error = None
        for ticket, submitted in list(self._ipc_export_enqueues.items()):
            if wait or submitted.done():
                del self._ipc_export_enqueues[ticket]
                # On a lost acknowledgement keep the GPU owners until the
                # source-close handshake has drained any accepted copy.
                try:
                    if wait and not submitted.done():
                        self._call(asyncio.shield(submitted))
                    submitted.result()
                except Exception as exc:
                    submission_error = submission_error or exc
        if submission_error is not None:
            # Drain every submission before shutdown can invalidate the source.
            # A late registration must never reopen a freed arena mapping.
            raise submission_error
        future = self._ipc_export_poll
        if not self._ipc_export_jobs or (
            future is None
            and (not wait and time.monotonic() < self._ipc_export_poll_at)
        ):
            return

        tickets = [
            ticket
            for ticket in self._ipc_export_jobs
            if ticket not in self._ipc_export_enqueues
        ]
        if not tickets and future is None:
            return

        async def poll():
            transfer = await self._get_transfer_ref()
            return await transfer.poll_snapshot_exports_v1(tickets, wait=wait)

        if future is not None:
            if not wait and not future.done():
                return
            try:
                if wait and not future.done():
                    self._call(asyncio.shield(future))
                results = future.result()
            finally:
                self._ipc_export_poll = None
        elif not wait and self._loop is not None:
            self._ipc_export_poll = self._loop.create_task(poll())
            self._call(asyncio.sleep(0))
            return
        else:
            results = self._call(poll())
        for ticket, (available, evicted) in results.items():
            slots = self._gpu_export_tickets.get(ticket)
            if slots is not None:
                assert self._gpu_export_arena is not None
                self._gpu_export_arena.release(slots)
                del self._gpu_export_tickets[ticket]
            self._ipc_export_jobs.pop(ticket)
            if available is None:
                self._exported_keys.clear()
                self._export_refresh_at = 0
                logger.warning(
                    "Optional Xavier snapshot export failed: %s; "
                    "future requests can export it again",
                    evicted,
                )
                continue
            self._exported_keys.difference_update(evicted)
            self._exported_keys.update(available)
            if not self._export_refresh_at:
                self._export_refresh_at = time.monotonic() + _EXPORT_REFRESH_SECONDS
        self._ipc_export_poll_at = time.monotonic() + 0.01
        if wait and future is not None and self._ipc_export_jobs:
            self._poll_ipc_exports(wait=True)

    async def _stage_cpu_requests(self, requests: List[XavierStoreRequest]) -> None:
        if not requests or not self._registered_kv_caches:
            return
        transfer = await self._get_transfer_ref()
        pending: Optional[_CPUExportBatch] = None

        async def stage(batch: _CPUExportBatch) -> None:
            entries, _, events = batch
            for event in events:
                event.synchronize()
            with profile_stage(
                "store_rpc",
                rank=self._rank,
                nbytes=sum(t.numel() * t.element_size() for _, _, t in entries),
            ):
                # xoscar's Torch serializer exposes a NumPy memoryview. Socket
                # backpressure requires len(buffer) to count bytes, so send
                # flat uint8 views rather than multidimensional typed buffers.
                await transfer.stage_layer_batches_v1(
                    [
                        (name, keys, t.view(torch.uint8).reshape(-1))
                        for name, keys, t in entries
                    ],
                    [(tuple(t.shape), t.dtype) for _, _, t in entries],
                )

        try:
            for current in self._cpu_export_batches(requests):
                previous, pending = pending, current
                if previous is not None:
                    # The next D2H copy overlaps the previous batch's actor RPC.
                    # At most two bounded batches own GPU and pinned CPU buffers.
                    await stage(previous)
                    previous = None
            if pending is not None:
                await stage(pending)
        finally:
            if pending is not None:
                for event in pending[2]:
                    event.synchronize()

    async def _ensure_gpu_cache_mapping(self):
        from torch.multiprocessing.reductions import reduce_tensor

        transfer = await self._get_transfer_ref()
        async with self._gpu_mapping_lock:
            if not self._gpu_cache_mapped:
                descriptors = {}
                for name, cache in self._registered_kv_caches.items():
                    for layer, tensor in self._iter_kv_tensors(name, cache):
                        tensor = self._cache_block_view(name, tensor)
                        if not tensor.is_cuda:
                            raise ValueError(
                                "Xavier GPU transfer requires CUDA KV caches"
                            )
                        _, descriptors[layer] = reduce_tensor(tensor)
                if not descriptors:
                    raise ValueError(
                        "Xavier GPU transfer requires registered KV caches"
                    )
                torch.cuda.synchronize()
                budget = 0 if self._has_recurrent_cache else self._gpu_budget
                direct = self._direct_handoff or self._shared_recurrent_prefix
                if direct and getattr(self, "_grouped_direct", False):
                    # Grouped handoff maps the shared 64 MiB slab and views;
                    # single-group P/D keeps its slab sizes across upgrades.
                    direct = "grouped"
                if self._snapshot_shards > 1:
                    from ...xavier.backends.torch.parallel_gpu import GPUShardRef

                    topology = (self._tp_size, self._pp_size)
                    await transfer.map_gpu_shard_v1(
                        self._snapshot_shard,
                        topology,
                        descriptors,
                        budget,
                        direct,
                        {name: self._get_layer_group_id(name) for name in descriptors},
                    )
                    self._gpu_worker_ref = GPUShardRef(
                        transfer, self._snapshot_shard, topology
                    )
                else:
                    await transfer.map_gpu_caches_v1(
                        descriptors, budget, direct_handoff=direct
                    )
                self._gpu_cache_mapped = True
        return self.__dict__.get("_gpu_worker_ref", transfer)

    async def _stage_gpu_requests(self, requests):
        if not requests:
            return
        transfer = await self._ensure_gpu_cache_mapping()
        entries = []
        for request in requests:
            layers = {}
            for name, cache in self._registered_kv_caches.items():
                for layer, _ in self._iter_kv_tensors(name, cache):
                    ids = self._get_source_block_ids(request, layer)
                    count = min(len(request.block_ids), len(ids))
                    if count:
                        layers[layer] = (request.block_hashes[:count], ids[:count])
            entries.append(layers)
        torch.cuda.synchronize()
        await transfer.stage_gpu_requests_v1(entries)

    async def _submit_gpu_requests(self, requests):
        try:
            transfer = await self._ensure_gpu_cache_mapping()
            entries = []
            for request in requests:
                ranks = {}
                for rank in request.transfers:
                    layers = {}
                    for name, cache in self._registered_kv_caches.items():
                        for layer, _ in self._iter_kv_tensors(name, cache):
                            mapping = self._get_local_transfer_map(request, layer, rank)
                            if mapping:
                                layers[layer] = mapping
                    if layers or getattr(self, "_grouped_direct", False):
                        # A grouped load with nothing to copy still releases
                        # its ticket once loaded.
                        ranks[rank] = layers
                entries.append(ranks)
            torch.cuda.synchronize()

            async def load():
                if self._direct_handoff:
                    historical = [
                        i
                        for i, r in enumerate(requests)
                        if r.lease.startswith("history:")
                    ]
                    direct = [
                        i
                        for i, r in enumerate(requests)
                        if not r.lease.startswith("history:")
                    ]
                    if historical:
                        await transfer.load_direct_history_v1(
                            [entries[i] for i in historical],
                            [requests[i].lease for i in historical],
                        )
                    if direct:
                        return await transfer.load_direct_gpu_v1(
                            [entries[i] for i in direct],
                            [requests[i].lease for i in direct],
                        )
                else:
                    await transfer.load_gpu_requests_v1(
                        entries, [(r.lease, r.transfers) for r in requests]
                    )

            task = asyncio.create_task(load())
        except BaseException:
            # Worker metadata already owns these leases. Until task creation
            # succeeds, the TransferActor has no operation that can release them.
            results = await asyncio.gather(
                *(self._release_load_request(r) for r in requests if r.lease),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    logger.warning(
                        "Failed to release Xavier lease after submission failure",
                        exc_info=(type(result), result, result.__traceback__),
                    )
            raise
        self._gpu_load_jobs[task] = [r.request_id for r in requests]
        # Dispatch before returning to forward execution, without waiting for
        # transfer completion or introducing another polling RPC per engine step.
        await asyncio.sleep(0)

    def _cache_block_view(self, layer_name: str, tensor: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_grouped_direct", False):
            # vLLM may split a manager block into kernel blocks. Keep them
            # together as one transfer unit, as a view.
            view = block_major_view(tensor, self._num_cache_blocks, allow_multiple=True)
            if view.shape[0] == self._num_cache_blocks:
                return view
            return view.unflatten(
                0, (self._num_cache_blocks, view.shape[0] // self._num_cache_blocks)
            )
        if not self._has_recurrent_cache:
            return block_major_view(tensor, self._num_cache_blocks)
        if self._get_layer_group_id(layer_name) in self._recurrent_groups:
            return block_major_view(tensor, self._num_cache_blocks)
        # HMA attention kernels may split a logical block into multiple physical
        # blocks. Keep that extra dimension inside the transfer unit, as a view.
        view = block_major_view(tensor, self._num_cache_blocks, allow_multiple=True)
        physical = view.shape[0]
        return view.unflatten(
            0, (self._num_cache_blocks, physical // self._num_cache_blocks)
        )

    @staticmethod
    def _iter_kv_tensors(
        layer_name: str, kv_layer: torch.Tensor | Sequence[torch.Tensor]
    ) -> Iterable[Tuple[str, torch.Tensor]]:
        if isinstance(kv_layer, torch.Tensor):
            yield layer_name, kv_layer
            return

        if not isinstance(kv_layer, (list, tuple)):
            raise TypeError(
                f"Unsupported Xavier V1 KV cache type for {layer_name}: "
                f"{type(kv_layer)!r}"
            )

        tensors = list(kv_layer)
        if not tensors:
            return

        use_base_name = len(tensors) == 1
        for idx, tensor in enumerate(tensors):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Unsupported Xavier V1 KV cache item type for {layer_name}"
                    f"[{idx}]: {type(tensor)!r}"
                )
            tensor_layer_name = layer_name if use_base_name else f"{layer_name}#{idx}"
            yield tensor_layer_name, tensor

    def _build_store_meta(
        self, scheduler_output: SchedulerOutput, meta: XavierConnectorMetadata
    ) -> None:
        if not getattr(self, "_export_snapshots", True):
            return
        drain_from = self.__dict__.setdefault("_drain_from", {})
        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = list(new_req.prompt_token_ids or [])
            block_ids_by_group = self._normalize_block_groups(new_req.block_ids)
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[new_req.req_id]
            num_tokens = num_scheduled_tokens + new_req.num_computed_tokens
            if getattr(self, "_snapshot_shards", 1) > 1:
                # Blocks cached at scheduling were staged by an earlier
                # request or loaded from the store: a drain skips them.
                drain_from[new_req.req_id] = (
                    new_req.num_computed_tokens // self._block_size
                )
            if num_tokens < len(token_ids):
                self._chunked_prefill[new_req.req_id] = (
                    block_ids_by_group,
                    token_ids,
                )
                if self._gpu_budget is None:
                    self._add_store_request(
                        meta, new_req.req_id, token_ids, block_ids_by_group, num_tokens
                    )
                continue
            self._add_store_request(meta, new_req.req_id, token_ids, block_ids_by_group)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        resumed: Set[str] = getattr(cached_reqs, "resumed_req_ids", set())
        for i, req_id in enumerate(cached_reqs.req_ids):
            if req_id in resumed:
                # The request lost its blocks; hashes recorded for them no
                # longer describe what it holds.
                self.__dict__.get("_store_hashes", {}).pop(req_id, None)
                if getattr(self, "_snapshot_shards", 1) > 1:
                    drain_from[req_id] = (
                        cached_reqs.num_computed_tokens[i] // self._block_size
                    )
            if req_id not in self._chunked_prefill:
                continue
            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            num_tokens = num_scheduled_tokens + num_computed_tokens
            new_block_ids = cached_reqs.new_block_ids[i]
            existing_block_ids_by_group, prompt_token_ids = self._chunked_prefill[
                req_id
            ]
            manager = getattr(self, "_kv_cache_manager", None)
            if self._snapshot_windows and manager is not None:
                # The delta omits blocks that slid out of the window. Their
                # old IDs may already belong to another request.
                block_ids_by_group = self._normalize_block_groups(
                    manager.get_block_ids(req_id)
                )
            elif req_id in resumed:
                block_ids_by_group = self._normalize_block_groups(new_block_ids)
            else:
                block_ids_by_group = self._merge_block_groups(
                    existing_block_ids_by_group,
                    self._normalize_block_groups(new_block_ids),
                )
            if num_tokens < len(prompt_token_ids):
                self._chunked_prefill[req_id] = (
                    block_ids_by_group,
                    prompt_token_ids,
                )
                if self._gpu_budget is None:
                    self._add_store_request(
                        meta, req_id, prompt_token_ids, block_ids_by_group, num_tokens
                    )
                continue
            self._add_store_request(meta, req_id, prompt_token_ids, block_ids_by_group)
            self._chunked_prefill.pop(req_id, None)

    def _build_load_meta(
        self, scheduler_output: SchedulerOutput, meta: XavierConnectorMetadata
    ) -> None:
        if (
            self._gpu_budget is not None
            or getattr(self, "_prefetch_shards", False)
            or getattr(self, "_async_snapshot_load", False)
        ):
            # Async loads are waiting for KV, not scheduled for a forward pass.
            # Transfer lease ownership only after destination allocation.
            for req_id, load in list(self._requests_need_load.items()):
                if load.local_transfers_by_group and (
                    self._gpu_budget is not None
                    or load.prefetch_shards
                    or load.async_snapshot
                ):
                    meta.load_requests.append(load)
                    del self._requests_need_load[req_id]
                    self._leased_requests.pop(req_id, None)
            if self._gpu_budget is not None:
                return
        # Workers release a scheduled load's lease once it has been read, so
        # the scheduler gives up its claim here. Releasing it again when the
        # request finishes would call the owner long after the read, possibly
        # after a drained owner has been removed.
        req_ids = [new_req.req_id for new_req in scheduler_output.scheduled_new_reqs]
        req_ids.extend(scheduler_output.scheduled_cached_reqs.req_ids)
        for req_id in req_ids:
            load_request = self._requests_need_load.pop(req_id, None)
            if load_request is not None:
                meta.load_requests.append(load_request)
                self._leased_requests.pop(req_id, None)

    def _without_null_blocks(
        self, request: XavierStoreRequest
    ) -> Optional[XavierStoreRequest]:
        """Publish a hash only if every stored group still holds its KV."""
        if not self._snapshot_windows:
            return request
        # Workers have no scheduler BlockPool. vLLM reserves block 0 there.
        manager = getattr(self, "_kv_cache_manager", None)
        pool = getattr(manager, "block_pool", None)
        null_id = getattr(getattr(pool, "null_block", None), "block_id", 0)
        groups = [ids for ids in request.block_ids_by_group if ids]
        if not any(null_id in ids for ids in groups):
            return request
        keep = [
            i
            for i in range(len(request.block_hashes))
            if all(ids[i] != null_id for ids in groups)
        ]
        if not keep:
            return None
        return XavierStoreRequest(
            request.request_id,
            [request.block_ids[i] for i in keep],
            [request.block_hashes[i] for i in keep],
            [
                [ids[i] for i in keep] if ids else []
                for ids in request.block_ids_by_group
            ],
        )

    def _add_store_request(
        self,
        meta: XavierConnectorMetadata,
        request_id: str,
        token_ids: List[int],
        block_ids_by_group: List[List[int]],
        num_tokens: Optional[int] = None,
    ) -> None:
        external_token_count = max(len(token_ids) - 1, 0)
        if num_tokens is not None:
            # The current chunk may end inside a block that a subsequent
            # forward still writes. Publish only complete, computed blocks.
            external_token_count = (
                min(external_token_count, num_tokens) // self._block_size
            ) * self._block_size
        mm_keys = getattr(self, "_request_mm_keys", {}).get(request_id)
        hashes = self._build_xavier_hashes(
            token_ids[:external_token_count],
            getattr(self, "_request_cache_salts", {}).get(request_id),
            *((mm_keys,) if mm_keys else ()),
        )
        if not hashes:
            return
        if not block_ids_by_group:
            return
        store_groups = [
            group_id
            for group_id in range(len(block_ids_by_group))
            if self._is_store_group(group_id)
        ]
        if not store_groups:
            return
        group_lengths = [len(block_ids_by_group[i]) for i in store_groups]
        num_blocks = min(len(hashes), *group_lengths)
        if num_blocks <= 0:
            return
        block_ids = block_ids_by_group[store_groups[0]]
        request = XavierStoreRequest(
            request_id=request_id,
            block_ids=list(block_ids[:num_blocks]),
            block_hashes=[content_hash for content_hash, _ in hashes[:num_blocks]],
            block_ids_by_group=[
                list(group_block_ids[:num_blocks]) if group_id in store_groups else []
                for group_id, group_block_ids in enumerate(block_ids_by_group)
            ],
        )
        if getattr(self, "_snapshot_shards", 1) > 1:
            # Live publication and the final drain use logical positions in
            # the then-current block table, including any skipped positions.
            self.__dict__.setdefault("_store_hashes", {})[
                request_id
            ] = request.block_hashes
        store = self._without_null_blocks(request)
        if store is not None:
            meta.store_requests.append(store)

    def _build_layer_group_index(self) -> Dict[str, int]:
        groups: Dict[int, List[str]] = {}
        layer_group_ids: Dict[str, int] = {}
        for group_id, group in enumerate(self._kv_cache_config.kv_cache_groups):
            layer_names = list(getattr(group, "layer_names", []) or [])
            groups[group_id] = layer_names
            for layer_name in layer_names:
                layer_group_ids[layer_name] = group_id
        logger.debug(
            "Xavier V1 KV cache groups: rank=%s, groups=%s",
            self._rank,
            groups,
        )
        return layer_group_ids

    @staticmethod
    def _base_layer_name(layer_name: str) -> str:
        return layer_name.split("#", 1)[0].split(_TP_SHARD_SEPARATOR, 1)[0]

    def _shard_layer_name(self, layer_name: str) -> str:
        if getattr(self, "_snapshot_shard", None) is None:
            return layer_name
        return f"{layer_name}{_TP_SHARD_SEPARATOR}{self._snapshot_shard}"

    def _shard_args(self) -> Tuple[int, ...]:
        """Identify a worker's snapshot shard to the replica's TransferActor."""
        shard = getattr(self, "_snapshot_shard", None)
        return () if shard is None else (shard, self._snapshot_shards)

    def _current_snapshot_shard(self) -> int:
        from vllm.distributed.parallel_state import get_tp_group

        rank = int(get_tp_group().rank_in_group)
        if self._pp_size > 1:
            from vllm.distributed.parallel_state import get_pp_group

            rank += int(get_pp_group().rank_in_group) * self._tp_size
        return rank

    def _resolve_store_group_ids(
        self, kv_cache_config: "KVCacheConfig"
    ) -> Optional[frozenset[int]]:
        """Cache groups addressed by content hashes; None means every group."""
        groups = list(getattr(kv_cache_config, "kv_cache_groups", None) or [])
        if not self._shared_snapshots or not groups:
            return None
        cacheable = frozenset(
            i
            for i, group in enumerate(groups)
            if getattr(_group_spec(group), "prefix_cacheable", True)
        )
        if not cacheable:
            raise ValueError("Xavier V1 requires a prefix-cacheable KV cache group")
        return None if len(cacheable) == len(groups) else cacheable

    def _is_store_group(self, group_id: int) -> bool:
        store_groups = getattr(self, "_store_group_ids", None)
        return store_groups is None or group_id in store_groups

    def _resolve_block_size(
        self, kv_cache_config: "KVCacheConfig", *, strict: bool
    ) -> int:
        """Tokens per shared block, common to every content-addressed group.

        A shared hash indexes the same block position in every stored group,
        including cacheable sliding windows on a single GPU.
        """
        if not self._shared_snapshots:
            return self._block_size
        sizes = {
            size
            for i, group in enumerate(
                getattr(kv_cache_config, "kv_cache_groups", None) or []
            )
            if self._is_store_group(i)
            and (size := getattr(_group_spec(group), "block_size", None)) is not None
        }
        if len(sizes) > 1:
            if strict:
                raise ValueError(
                    "Xavier V1 snapshots require one block size across "
                    f"prefix-cacheable KV cache groups; got {sorted(sizes)}"
                )
            return self._block_size
        return sizes.pop() if sizes else self._block_size

    @staticmethod
    def _mm_hash_keys(mm_features: Any) -> Tuple[Tuple[int, int, str], ...]:
        """Placeholder ranges and content identifiers of multimodal items.

        Placeholder tokens are identical for every image; the identifier
        makes blocks covering them specific to the encoded content.
        """
        keys = []
        for feature in mm_features or ():
            position = getattr(feature, "mm_position", None)
            identifier = getattr(feature, "identifier", None)
            if position is None or identifier is None:
                raise ValueError("Xavier V1 requires identified multimodal items")
            keys.append((int(position.offset), int(position.length), str(identifier)))
        return tuple(sorted(keys))

    def _get_layer_group_id(self, layer_name: str) -> int:
        return self._layer_group_ids.get(self._base_layer_name(layer_name), 0)

    @staticmethod
    def _normalize_block_groups(block_ids: Any) -> List[List[int]]:
        if block_ids is None:
            return []
        if isinstance(block_ids, tuple):
            return [list(group) for group in block_ids]
        if isinstance(block_ids, list):
            if not block_ids:
                return []
            if all(isinstance(block_id, int) for block_id in block_ids):
                return [list(block_ids)]
            return [list(group) for group in block_ids]
        return [list(block_ids)]

    @staticmethod
    def _merge_block_groups(
        existing: List[List[int]], new: List[List[int]]
    ) -> List[List[int]]:
        num_groups = max(len(existing), len(new))
        merged: List[List[int]] = []
        for group_id in range(num_groups):
            existing_group = existing[group_id] if group_id < len(existing) else []
            new_group = new[group_id] if group_id < len(new) else []
            merged.append(list(existing_group) + list(new_group))
        return merged

    def _get_source_block_ids(
        self, request: XavierStoreRequest, layer_name: str
    ) -> List[int]:
        group_id = self._get_layer_group_id(layer_name)
        if group_id >= len(request.block_ids_by_group):
            logger.warning(
                "Xavier V1 layer %s maps to missing cache group %s; falling "
                "back to group 0",
                layer_name,
                group_id,
            )
            group_id = 0
        return list(request.block_ids_by_group[group_id])

    def _get_local_transfer_map(
        self,
        request: XavierLoadRequest,
        layer_name: str,
        from_rank: int,
    ) -> Dict[int, int]:
        group_id = self._get_layer_group_id(layer_name)
        group_transfers = request.local_transfers_by_group.get(group_id)
        if group_transfers is None:
            logger.warning(
                "Xavier V1 layer %s maps to missing local cache group %s; "
                "falling back to group 0",
                layer_name,
                group_id,
            )
            group_transfers = request.local_transfers_by_group.get(0, {})
        return dict(group_transfers.get(from_rank, {}))

    def _build_xavier_hashes(
        self,
        token_ids: List[int],
        cache_salt: Optional[str] = None,
        mm_keys: Tuple[Tuple[int, int, str], ...] = (),
    ) -> List[Tuple[int, int]]:
        # Items starting beyond the hashed prefix cannot affect it.
        mm_keys = tuple(key for key in mm_keys if key[0] < len(token_ids))
        cacheable = len(token_ids) <= _MAX_HASH_CACHE_TOKENS
        cache_key = (
            (self._block_size, self._none_hash, tuple(token_ids), cache_salt, mm_keys)
            if cacheable
            else None
        )
        if cache_key is not None and cache_key in self._hash_cache:
            self._hash_cache.move_to_end(cache_key)
            return list(self._hash_cache[cache_key])
        hashes: List[Tuple[int, int]] = []
        prev_hash: Optional[int] = None
        for block_idx, start in enumerate(range(0, len(token_ids), self._block_size)):
            chunk = token_ids[start : start + self._block_size]
            if not chunk:
                continue
            extra_hash = self._none_hash
            if mm_keys:
                from ..mm_blocks import image_hash

                value = image_hash(mm_keys, start, start + len(chunk))
                if value is not None:
                    extra_hash = value
            content_hash = hash_block_tokens(
                block_idx == 0,
                self._none_hash if block_idx == 0 else prev_hash,
                chunk,
                extra_hash,
                self._none_hash,
                cache_salt if block_idx == 0 else None,
            )
            hashes.append((content_hash, block_idx))
            prev_hash = content_hash
        if cache_key is not None:
            self._hash_cache[cache_key] = tuple(hashes)
            self._hash_cache_tokens += len(token_ids)
            while (
                self._hash_cache_tokens > _MAX_HASH_CACHE_TOKENS
                or len(self._hash_cache) > _MAX_HASH_CACHE_ENTRIES
            ):
                key, _ = self._hash_cache.popitem(last=False)
                self._hash_cache_tokens -= len(key[2])
        return hashes

    @staticmethod
    def _remote_by_placeholder(remote) -> Dict[int, Tuple[int, int]]:
        """Map request-local placeholder ids to ``(source rank, block id)``.

        Handles both the legacy ``{rank: {(hash, block_id, placeholder)}}``
        protocol and the compact ``{rank: (block_ids, placeholders)}`` arrays.
        A payload that is neither raises instead of silently mis-mapping.
        """
        by_placeholder: Dict[int, Tuple[int, int]] = {}
        if not remote:
            return by_placeholder
        first = next(iter(remote.values()))
        compact = (
            isinstance(first, tuple)
            and len(first) == 2
            and getattr(first[0], "typecode", None) == "Q"
            and getattr(first[1], "typecode", None) == "i"
        )
        if compact:
            for from_rank, (block_ids, placeholders) in remote.items():
                for remote_block_id, placeholder_block_id in zip(
                    block_ids, placeholders
                ):
                    by_placeholder[placeholder_block_id] = (
                        from_rank,
                        remote_block_id,
                    )
            return by_placeholder
        for from_rank, remote_details in remote.items():
            if not isinstance(remote_details, (set, frozenset)):
                raise ValueError(
                    "Unsupported Xavier remote block payload: expected compact "
                    "arrays or a set of block tuples"
                )
            for _, remote_block_id, placeholder_block_id in remote_details:
                by_placeholder[placeholder_block_id] = (from_rank, remote_block_id)
        return by_placeholder

    @staticmethod
    def _contiguous_transfers(
        query_hashes: List[Tuple[int, int]],
        by_placeholder: Dict[int, Tuple[int, int]],
    ) -> Tuple[Dict[int, Dict[int, int]], int]:
        transfers: Dict[int, Dict[int, int]] = {}
        matched_blocks = 0
        for _, placeholder_block_id in query_hashes:
            detail = by_placeholder.get(placeholder_block_id)
            if detail is None:
                break
            from_rank, remote_block_id = detail
            transfers.setdefault(from_rank, {})[remote_block_id] = placeholder_block_id
            matched_blocks += 1
        return transfers, matched_blocks
