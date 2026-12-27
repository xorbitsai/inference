# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Export idle GPU prefix blocks before an autoscaled vLLM replica exits."""

import json
import time
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import GPULoadStoreSpec, ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

from .offload_tier import XavierOffloadTier

logger = init_logger("vllm.xavier.scale_in")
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


class ScaleInMultiprocExecutor(_RegisterExecutor, MultiprocExecutor):
    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        # vLLM aligns whole rows but computes each rank's offset from its
        # own unaligned width. Check the projected allocations before attach.
        widths = {
            build_offloading_config(self.vllm_config, config).worker_kv_bytes_per_block
            for config in kv_cache_configs
        }
        if len(widths) != 1 or 0 in widths:
            raise ValueError(
                "Xavier handoff requires equal KV bytes per block on every rank"
            )
        super().initialize_from_config(kv_cache_configs)


class ScaleInUniProcExecutor(_RegisterExecutor, UniProcExecutor):
    pass


def _copy_to_cpu(worker, block_ids: list[int], slots: CPULoadStoreSpec) -> bool:
    connector = get_kv_transfer_group().connector_worker
    if not connector._is_store_writer:
        return True
    store = connector.worker
    spec = GPULoadStoreSpec(block_ids, group_sizes=[len(block_ids)], block_indices=[0])
    pointers = resolve_device_pointers(spec, connector._kv_caches)
    if not store.submit_store(_COPY_JOB, pointers, slots):
        return False
    store.wait({_COPY_JOB})
    results = store.get_finished()
    return len(results) == 1 and results[0].job_id == _COPY_JOB and results[0].success


class ScaleInScheduler(Scheduler):
    def __init__(self, *, vllm_config, kv_cache_config, **kwargs):
        groups = kv_cache_config.kv_cache_groups
        if (
            len(groups) != 1
            or not isinstance(groups[0].kv_cache_spec, FullAttentionSpec)
            or groups[0].kv_cache_spec.sliding_window is not None
            or groups[0].kv_cache_spec.attention_chunk_size is not None
            or groups[0].kv_cache_spec.block_size != kwargs["hash_block_size"]
        ):
            raise ValueError(
                "Xavier handoff requires one full-attention KV group "
                "with matching cache and hash block sizes"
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

        # BlockHashWithGroupId and OffloadKey both append the same four-byte
        # group index. With one full-attention group and one block per chunk,
        # each indexed GPU block maps directly to a native offload chunk.
        pool = self.kv_cache_manager.block_pool
        blocks = pool.free_block_queue.get_all_free_blocks()
        if len(blocks) != len(pool.blocks) - 1 or any(
            block.ref_cnt for block in blocks
        ):
            raise RuntimeError("Cannot hand off replica KV with blocks still in use")
        entries = {
            block.block_hash: block.block_id
            for block in blocks
            if block.block_hash
            and block.block_hash_num_tokens
            and block.block_hash_num_tokens % pool.hash_block_size == 0
        }
        keys = list(entries)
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
                for offset in range(0, len(keys), 4096):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Replica KV handoff timed out")
                    missing = tier.scale_in_missing(
                        keys[offset : offset + 4096], deadline
                    )
                    for start in range(0, len(missing), batch_size):
                        batch = missing[start : start + batch_size]
                        self._publish(primary, tier, context, batch, entries, deadline)
                        published += len(batch)
                tier.scale_in_confirm(keys, lease, deadline)
            finally:
                primary.on_request_finished(context)
        logger.info(
            "Confirmed %d reusable KV blocks before scale-in (%d backfilled)",
            len(keys),
            published,
        )

    def _publish(self, primary, tier, context, keys, entries, deadline):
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
                        args=(block_ids, store.store_spec),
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
