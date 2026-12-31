# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Export idle GPU prefix blocks before an autoscaled vLLM replica exits."""

import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
from vllm.logger import init_logger
from vllm.v1 import kv_cache_interface
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaAttentionBackendEnum,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec, ReqContext, get_offload_group_idx
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from ...qwen4 import QWEN4_MOE_ARCHITECTURE
from ...xavier.contract import fingerprint_metadata
from .offload_tier import XavierOffloadTier

if hasattr(kv_cache_interface, "KVCacheLayerConfig"):
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
else:
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        SlidingWindowMLASpec,
    )

logger = init_logger("vllm.xavier.scale_in")
_SPARSE_MODELS = ("DeepseekV41ForCausalLM", "GlmMoeDsaForCausalLM")
_QWEN4_ARCHITECTURES = (
    QWEN4_MOE_ARCHITECTURE,
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
)
QWEN_HYBRID_ARCHITECTURES = _QWEN4_ARCHITECTURES + (
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
)
_COPY_JOB = -1  # Native scheduler job IDs are nonnegative.
_executors: WeakValueDictionary[int, Any] = WeakValueDictionary()


class _UnsettledCopy(RuntimeError):
    """A worker may still own GPU or CPU staging rows after a failed RPC."""


class _RegisterExecutor:
    def __init__(self, vllm_config, **kwargs):
        super().__init__(vllm_config, **kwargs)
        # EngineCore constructs the executor before the scheduler with the same
        # config object. Keep the native RPC in that core, alongside its pool.
        _executors[id(vllm_config)] = self
        scheduler_config = vllm_config.scheduler_config
        scheduler_config.scheduler_cls = (
            ScaleInAsyncScheduler
            if scheduler_config.async_scheduling
            else ScaleInScheduler
        )


class PaddedTieringSpec(TieringOffloadingSpec):
    """Give each PP rank a disjoint slot in the same CPU row."""

    # vLLM 0.36 validates all connector keys before constructing the spec.
    extra_config_keys = getattr(
        TieringOffloadingSpec, "extra_config_keys", frozenset()
    ) | {
        "xavier_scale_in_path",
        "xavier_slot_bytes",
    }

    def __init__(self, config):
        width = config.extra_config.get(
            "xavier_slot_bytes", config.worker_kv_bytes_per_block
        )
        if not 0 < config.worker_kv_bytes_per_block <= width:
            raise ValueError("Invalid Xavier pipeline KV slot width")
        super().__init__(replace(config, worker_kv_bytes_per_block=width))


def _set_slot_width(worker, width: int) -> None:
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config.update(
        spec_name=PaddedTieringSpec.__name__,
        spec_module_path=__name__,
        xavier_slot_bytes=width,
    )


class ScaleInMultiprocExecutor(_RegisterExecutor, MultiprocExecutor):
    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        grouped = self.vllm_config.model_config.architecture in (
            _SPARSE_MODELS + QWEN_HYBRID_ARCHITECTURES
        )
        configs = []
        for rank, cache in enumerate(kv_cache_configs):
            config = build_offloading_config(self.vllm_config, cache)
            # vLLM preserves global group IDs even on stages with no local
            # layers in those groups. Scratch space can still give them width.
            if grouped and not any(group.layer_names for group in config.groups):
                raise ValueError(
                    "Xavier handoff requires prefix-cacheable KV layers "
                    f"on every pipeline stage. Rank {rank} has none."
                )
            configs.append(config)
        widths = {config.worker_kv_bytes_per_block for config in configs}
        if not grouped and kv_cache_configs:
            # 0.36 reports the widest stage to every offload worker. Dense
            # handoff still requires equal device block sizes before padding.
            widths.update(
                stage.bytes_per_block
                for stage in getattr(kv_cache_configs[0], "pipeline_stages", ())
            )
        if grouped and 0 not in widths:
            # Include every stage's KV and state placement even when the
            # scheduler sees only the first stage (vLLM 0.34 and 0.35).
            extra = self.vllm_config.kv_transfer_config.kv_connector_extra_config
            (tier,) = extra["secondary_tiers"]
            tier["model_hash"] = fingerprint_metadata(
                {
                    "model": tier["model_hash"],
                    "ranks": [
                        (
                            config.worker_kv_bytes_per_block,
                            [asdict(g) for g in config.groups],
                        )
                        for config in configs
                    ],
                }
            )
            if len(widths) > 1:
                # vLLM computes rank offsets from the unaligned local width.
                # Pad only staging slots, never the GPU allocation or its strides.
                width = max(widths)
                _set_slot_width(self, width)
                self.collective_rpc(_set_slot_width, args=(width,))
        elif len(widths) != 1 or 0 in widths:
            raise ValueError(
                "Xavier handoff requires equal KV bytes per block on every rank"
            )
        super().initialize_from_config(kv_cache_configs)


class ScaleInUniProcExecutor(_RegisterExecutor, UniProcExecutor):
    pass


def _copy_to_cpu(
    worker, block_ids: list[int], slots: CPULoadStoreSpec, group_id: int
) -> bool:
    connector = get_kv_transfer_group().connector_worker
    if not connector._is_store_writer:
        return True
    store = connector.worker
    # Scratch groups are omitted from the connector's compact pointer table.
    groups = connector.spec.config.groups
    sizes = [len(block_ids) if g.group_id == group_id else 0 for g in groups]
    if sum(sizes) != len(block_ids):
        return False
    spec = GPULoadStoreSpec(
        block_ids, group_sizes=sizes, block_indices=[0] * len(groups)
    )
    pointers = resolve_device_pointers(spec, connector._kv_caches)
    if not store.submit_store(_COPY_JOB, pointers, slots):
        return False
    store.wait({_COPY_JOB})
    results = store.get_finished()
    return len(results) == 1 and results[0].job_id == _COPY_JOB and results[0].success


def _layer_specs(group):
    # 0.35 keeps the complete set of specs even on a projected PP stage.
    return getattr(group, "distinct_specs", group.kv_cache_specs.values())


def _qwen_group_specs(group, qsa: bool):
    """Return all transferable layer specs, excluding QSA compressor scratch."""
    if hasattr(group, "kv_cache_spec"):  # vLLM 0.34
        spec = group.kv_cache_spec
        if qsa and type(spec) is CircularBufferSpec and not spec.prefix_cacheable:
            return ()
        if type(spec) is MambaSpec:
            if spec.mamba_cache_mode == "align" and not spec.num_speculative_blocks:
                return (spec,)
        elif (
            type(spec) in (FullAttentionSpec, MLAAttentionSpec)
            and spec.sliding_window is None
            and spec.attention_chunk_size is None
            and not spec.non_causal
        ):
            return (spec,)
    else:
        # Qwen4 can put full attention and the compressed index in one group.
        if (
            qsa
            and group.manager_cls is CircularBufferManager
            and not group.prefix_cacheable
        ):
            return ()
        specs = _layer_specs(group)
        if group.prefix_cacheable and specs:
            if group.manager_cls is FullAttentionManager and all(
                type(spec) is AttentionSpec
                or (
                    type(spec) is MLAAttentionSpec
                    and spec.cache_role == SparseCacheRole.INDEXER
                )
                for spec in specs
            ):
                return specs
            if (
                group.manager_cls is MambaManager
                and group.manager_config.params.enable_prefix_caching
                and not group.manager_config.params.num_speculative_blocks
                and all(type(spec) is MambaSpec for spec in specs)
            ):
                return specs
    raise ValueError("Unsupported Qwen Xavier handoff group")


def _qwen_groups(
    architecture: str, cache: KVCacheConfig, hash_size: int
) -> dict[int, int]:
    qsa = architecture in _QWEN4_ARCHITECTURES
    sizes = {}
    found = set()
    for group_id, group in enumerate(cache.kv_cache_groups):
        specs = _qwen_group_specs(group, qsa)
        if not specs:
            continue
        if group.host_resident or not group.enable_kv_transfer:
            raise ValueError("Unsupported Qwen Xavier handoff group")
        for spec in specs:
            if spec.block_size % hash_size:
                raise ValueError("Unsupported Qwen handoff block size")
            if type(spec) is MambaSpec:
                if (
                    spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
                    and not spec.tp_replicated
                ):
                    found.add("gdn")
                elif (
                    qsa
                    and spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV
                    and spec.tp_replicated
                ):
                    found.add("conv")
                else:
                    raise ValueError("Unsupported Qwen recurrent state")
            elif type(spec) is MLAAttentionSpec:
                if not qsa or spec.tokens_per_state <= 1:
                    raise ValueError("Unsupported Qwen indexer")
                found.add("indexer")
            else:
                found.add("attention")
            sizes[group_id] = spec.block_size
    required = {"attention", "gdn"}
    if qsa:
        required.update(("conv", "indexer"))
    if found != required:
        raise ValueError("Incomplete Qwen attention or recurrent state groups")
    return sizes


def _full_attention_group(group, hash_size: int) -> bool:
    if hasattr(group, "kv_cache_spec"):
        spec = group.kv_cache_spec
        return (
            isinstance(spec, FullAttentionSpec)
            and spec.sliding_window is None
            and spec.attention_chunk_size is None
            and spec.block_size == hash_size
        )
    # From 0.35 the manager owns the policy and one group can mix layouts.
    specs = _layer_specs(group)
    return (
        group.manager_cls is FullAttentionManager
        and group.block_size == hash_size
        and group.enable_kv_transfer
        and not group.host_resident
        and bool(specs)
        and all(
            type(spec) in (AttentionSpec, MLAAttentionSpec) and spec.cache_role is None
            for spec in specs
        )
    )


def _sparse_group(group, v41: bool) -> tuple[int, bool] | None:
    """Return the reusable block size and whether this is a full MLA group."""
    if hasattr(group, "kv_cache_spec"):
        spec = group.kv_cache_spec
        if (
            v41
            and isinstance(spec, (CircularBufferSpec, SlidingWindowMLASpec))
            and not spec.prefix_cacheable
        ):
            return None
        if type(spec) is MLAAttentionSpec:
            if spec.sliding_window is None and spec.attention_chunk_size is None:
                return spec.block_size, True
        elif v41 and type(spec) is SlidingWindowMLASpec:
            return spec.block_size, False
    else:
        if (
            v41
            and group.manager_cls in (CircularBufferManager, SlidingWindowManager)
            and not group.prefix_cacheable
        ):
            return None
        specs = _layer_specs(group)
        if specs and all(type(spec) is MLAAttentionSpec for spec in specs):
            if group.manager_cls is FullAttentionManager:
                return group.block_size, any(
                    spec.cache_role != SparseCacheRole.INDEXER for spec in specs
                )
            if v41 and group.manager_cls is SlidingWindowManager:
                return group.block_size, False
    raise ValueError("Unsupported sparse Xavier handoff group")


def _handoff_groups(
    architecture: str, cache: KVCacheConfig, hash_size: int
) -> dict[int, int]:
    groups = cache.kv_cache_groups
    if architecture in QWEN_HYBRID_ARCHITECTURES:
        return _qwen_groups(architecture, cache, hash_size)
    if architecture not in _SPARSE_MODELS:
        if len(groups) != 1 or not _full_attention_group(groups[0], hash_size):
            raise ValueError(
                "Xavier handoff requires one full-attention KV group "
                "with matching cache and hash block sizes"
            )
        return {0: hash_size}

    v41 = architecture == "DeepseekV41ForCausalLM"
    sizes = {}
    has_mla = False
    for group_id, group in enumerate(groups):
        # vLLM rebuilds the bounded SWA window on a hit. Compressor
        # scratch buffers also have no reusable prefix hash.
        layout = _sparse_group(group, v41)
        if layout is None:
            continue
        block_size, full = layout
        if (
            not group.enable_kv_transfer
            or group.host_resident
            or block_size % hash_size
        ):
            raise ValueError("Unsupported sparse Xavier handoff group")
        sizes[group_id] = block_size
        has_mla |= full
    if not has_mla:
        raise ValueError("Missing MLA prefix group for Xavier handoff")
    return sizes


class ScaleInScheduler(Scheduler):
    def __init__(self, *, vllm_config, kv_cache_config, **kwargs):
        self._group_sizes = _handoff_groups(
            vllm_config.model_config.architecture,
            kv_cache_config,
            kwargs["hash_block_size"],
        )
        super().__init__(
            vllm_config=vllm_config, kv_cache_config=kv_cache_config, **kwargs
        )
        self._executor = _executors[id(vllm_config)]
        config = vllm_config.kv_transfer_config.kv_connector_extra_config
        if self.connector.scheduler.config.blocks_per_chunk != 1:
            raise ValueError(
                "Replica KV handoff requires one GPU block per offloaded chunk"
            )
        self._handoff_path = Path(config["xavier_scale_in_path"])

    def set_pause_state(self, pause_state: PauseState) -> None:
        super().set_pause_state(pause_state)
        if pause_state is PauseState.PAUSED_NEW and self._handoff_path.exists():
            lease, deadline = json.loads(self._handoff_path.read_text())
            error = None
            try:
                self._handoff(lease, deadline)
            except _UnsettledCopy:
                raise
            except Exception as exc:
                # Return a settled refusal through the marker so EngineCore
                # still runs the all-rank barrier before replying to pause.
                error = str(exc) or type(exc).__name__
            self._handoff_path.write_text(json.dumps({"lease": lease, "error": error}))

    def _handoff(self, lease: str, deadline: float) -> None:
        if self.has_requests():
            raise RuntimeError("Cannot hand off KV while the engine has pending work")
        scheduler = self.connector.scheduler
        manager = scheduler.manager
        (tier,) = manager.secondary_tiers
        if not isinstance(tier, XavierOffloadTier):
            raise RuntimeError("Replica cache handoff requires the Xavier offload tier")

        pool = self.kv_cache_manager.block_pool
        blocks = pool.free_block_queue.get_all_free_blocks()
        if len(blocks) != len(pool.blocks) - 1 or any(
            block.ref_cnt for block in blocks
        ):
            raise RuntimeError("Cannot hand off replica KV with blocks still in use")
        # BlockHashWithGroupId and OffloadKey both use the last hash
        # of a complete group block followed by its original group ID.
        entries: dict[int, dict[bytes, int]] = {i: {} for i in self._group_sizes}
        for block in blocks:
            key = block.block_hash
            if key and block.block_hash_num_tokens:
                group_id = get_offload_group_idx(key)
                if group_id not in entries:
                    raise RuntimeError(f"Unexpected Xavier KV group {group_id}")
                if block.block_hash_num_tokens % self._group_sizes[group_id] == 0:
                    entries[group_id][key] = block.block_id
        keys = [key for group in entries.values() for key in group]
        if not keys:
            return

        context = ReqContext(lease)
        published = 0
        with scheduler._manager_locked():
            primary = manager.primary_tier
            batch_size = max(1, min(tier.scale_in_batch_size, primary._num_chunks))
            try:
                tier.scale_in_prepare(keys, lease, deadline)
                # Presence checks transfer hashes only. Keep CPU staging
                # bounded separately for the blocks that actually need a copy.
                for group_id, group in entries.items():
                    group_keys = list(group)
                    for offset in range(0, len(group), 4096):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Replica KV handoff timed out")
                        missing = tier.scale_in_missing(
                            group_keys[offset : offset + 4096], deadline
                        )
                        for start in range(0, len(missing), batch_size):
                            batch = missing[start : start + batch_size]
                            self._publish(
                                primary, tier, context, batch, group, group_id, deadline
                            )
                            published += len(batch)
                tier.scale_in_confirm(keys, lease, deadline)
            finally:
                primary.on_request_finished(context)
        logger.info(
            "Confirmed %d reusable KV blocks before scale-in (%d backfilled)",
            len(keys),
            published,
        )

    def _publish(self, primary, tier, context, keys, entries, group_id, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("Replica KV handoff timed out")
        store = primary.prepare_write(keys, context)
        if store is None:
            raise RuntimeError("Replica KV handoff could not allocate CPU staging")
        if store.keys_to_store:
            success = False
            block_ids = [entries[key] for key in store.keys_to_store]
            try:
                success = all(
                    self._executor.collective_rpc(
                        _copy_to_cpu,
                        timeout=max(0.0, deadline - time.monotonic()),
                        args=(block_ids, store.store_spec, group_id),
                    )
                )
            except Exception as exc:
                # A transport failure cannot prove that every worker stopped
                # writing. Keep those rows out of circulation for this engine.
                primary.defer_write_release(store.keys_to_store)
                raise _UnsettledCopy("GPU KV copy did not settle") from exc
            primary.complete_write(store.keys_to_store, context, success)
            if not success:
                raise RuntimeError("Replica KV handoff could not copy every GPU shard")
        slots = primary.prepare_read(keys, context)
        try:
            tier.scale_in_publish(keys, slots.chunk_ids, deadline)
        finally:
            primary.complete_read(keys, context)


class ScaleInAsyncScheduler(ScaleInScheduler, AsyncScheduler):
    pass
