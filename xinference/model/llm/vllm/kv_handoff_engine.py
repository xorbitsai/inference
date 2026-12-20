# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""vLLM 0.34 extensions. Imported only inside the native MP engine."""
import copy
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import resolve_none_hash_seed
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.gpu.eplb_utils import preserve_serving_state

from ..xavier.backends.torch.cuda_ipc import close_imports, import_caches
from .kv_handoff import (
    PROTOCOL,
    LivePartition,
    read_slot,
    restore,
    snapshot,
    validated_entries,
    write_record,
    writer_lease,
)


def _directory(config) -> Path:
    return Path(config.additional_config["xinference_kv_generation"])


class HandoffWorker(gpu_worker.Worker):
    _imports = None
    _lease = None
    _writer = None
    _overlap = False

    def init_device(self):
        original = gpu_worker.request_memory

        def request_memory(snapshot, config, external_weight_memory=0):
            if external_weight_memory <= 0:
                raise RuntimeError("KV handoff requires external IPC weights")
            # Reconstruct free memory before the parent allocated the fixed
            # pool. Only IPC weights count against vLLM's fractional budget.
            before_pool = copy.copy(snapshot)
            before_pool.free_memory += config.kv_cache_memory_bytes
            return original(before_pool, config, external_weight_memory)

        gpu_worker.request_memory = request_memory
        try:
            return super().init_device()
        finally:
            gpu_worker.request_memory = original

    def initialize_from_config(self, kv_cache_config):
        groups = kv_cache_config.kv_cache_groups
        spec = groups[0].kv_cache_spec if groups else None
        if (
            len(groups) != 1
            or type(spec) is not FullAttentionSpec
            or spec.sliding_window is not None
            or spec.attention_chunk_size is not None
            or spec.non_causal
            or self.cache_config.enable_extensible_kv_cache
            or self.device.index != self.rank
        ):
            raise ValueError(
                "KV handoff requires one full-attention group with fixed GPU placement"
            )
        self._path = _directory(self.vllm_config)
        root = self._path.parent
        # The pool owner takes an exclusive lease to free the allocation.
        # In overlap mode each generation also owns one of two writer slots.
        self._overlap = (self._path / "slot").exists()
        self._lease = (root / f"{self.rank}.ipc").open("rb")
        mode = fcntl.LOCK_SH if self._overlap else fcntl.LOCK_EX
        fcntl.flock(self._lease, mode | fcntl.LOCK_NB)
        if self._overlap:
            self._writer = writer_lease(root, read_slot(self._path), self.rank)
            if not self._path.is_dir() or (self._path / "revoked").exists():
                raise RuntimeError("KV writer has been retired")
        size = self.cache_config.kv_cache_memory_bytes
        if int.from_bytes(self._lease.read(8), "little") != size:
            raise ValueError("KV allocation size does not match the owner")
        desc = dict(
            handle=self._lease.read(),
            offset=0,
            shape=[size],
            dtype="uint8",
            allocation_bytes=size,
        )
        buffers, self._imports = import_caches({"kv": desc}, self.device.index)
        self._raw = buffers["kv"]
        if self._raw.data_ptr() != int(self._imports[0]):
            raise RuntimeError("Expected a direct view of the CUDA IPC allocation")
        self._used = 0
        original = attn_utils.allocate_kv_cache

        def allocate(size):
            if self._used or not 0 < size <= self._raw.numel():
                raise ValueError(f"Unexpected KV buffer size {size}")
            self._used = size
            return self._raw[:size]

        def bind(*args, **kwargs):
            if kwargs.get("allocate") is not None:
                raise ValueError("Cannot override an existing KV allocator")
            kwargs["allocate"] = allocate
            return original(*args, **kwargs)

        # vLLM exposes an allocator callback but not an EngineArgs field for it.
        # The native executor runs exactly one worker in this process. Limit
        # the binding to real KV initialization, after memory profiling.
        attn_utils.allocate_kv_cache = bind
        try:
            super().initialize_from_config(kv_cache_config)
        finally:
            attn_utils.allocate_kv_cache = original
        if not self._used:
            raise RuntimeError("vLLM bypassed the shared KV allocator")

        if self._overlap:
            # Validate physical layout before warmup touches even the null page.
            self._record("ready")
            if (self._path / "source").exists():
                source = root / (self._path / "source").read_text()
                record = f"{self.rank}.ready"
                if (source / record).read_bytes() != (self._path / record).read_bytes():
                    raise ValueError(f"KV layout changed on rank {self.rank}")

    def xinference_kv_fence(self):
        torch.cuda.synchronize(self.device)
        return self.rank

    def _record(self, suffix: str) -> None:
        torch.cuda.synchronize(self.device)
        views = {}
        for name, tensor in self.model_runner.kv_caches_by_layer.items():
            offset = tensor.data_ptr() - self._raw.data_ptr()
            span = 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
            if offset < 0 or offset + span * tensor.element_size() > self._used:
                raise RuntimeError(f"Layer {name} is outside the IPC allocation")
            views[name] = [
                offset,
                list(tensor.shape),
                list(tensor.stride()),
                str(tensor.dtype),
            ]
        # The sequential path compares the entire idle pool. A live peer
        # continues to modify its private pages, so only layout is invariant.
        checksum = None
        if not self._overlap:
            sample = self._raw.view(torch.int64).reshape(-1, 128).sum(0)
            checksum = hashlib.sha256(sample.cpu().numpy().tobytes()).hexdigest()
        write_record(
            self._path / f"{self.rank}.{suffix}",
            {
                "rank": [
                    get_pp_group().rank_in_group,
                    get_tp_group().rank_in_group,
                    self.rank,
                ],
                "device": str(torch.cuda.get_device_properties(self.device).uuid),
                "bytes": self._used,
                "layers": sorted(views),
                "layout": hashlib.sha256(
                    json.dumps(views, sort_keys=True).encode()
                ).hexdigest(),
                "checksum": checksum,
            },
        )

    def compile_or_warm_up_model(self):
        if not (self._path / "source").exists():
            return super().compile_or_warm_up_model()

        # Even eager FlashInfer runs a mixed batch with real block IDs. Use
        # vLLM's warmup guard on every PP rank to redirect writes to block 0.
        # Restore that reserved block too, as the checksum covers all bytes.
        runner = self.model_runner
        spec = runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        pages = spec.block_size // runner.kernel_block_sizes[0]
        with torch.inference_mode():
            reserved = [view[:pages] for view in runner.kv_caches_by_layer.values()]
            saved = [block.clone() for block in reserved]
        try:
            with preserve_serving_state(runner):
                result = super().compile_or_warm_up_model()
        finally:
            with torch.inference_mode():
                for block, data in zip(reserved, saved):
                    block.copy_(data)
        if not self._overlap:
            self._record("ready")
        return result

    def shutdown(self):
        try:
            if self._imports and (self._path / "export").exists():
                self._record("closed")
        finally:
            try:
                super().shutdown()
            finally:
                if self._imports:
                    torch.cuda.synchronize(self.device)
                    self._raw = None
                    close_imports(self._imports)
                    self._imports = None
                if self._writer is not None:
                    self._writer.close()
                if self._lease is not None:
                    self._lease.close()


def _kv_operation(core, operation, payload):
    # EngineCore dispatches utility calls on its scheduling thread. Worker
    # RPCs alone cannot safely change the scheduler's allocator.
    partition = core.scheduler.partition
    if operation == "lend":
        ranks = core.collective_rpc("xinference_kv_fence")
        if sorted(ranks) != list(
            range(partition.geometry["tp"] * partition.geometry["pp"])
        ):
            raise RuntimeError("Incomplete KV rank synchronization")
        return partition.lend(payload, core.scheduler.completed_prefixes())
    if operation == "accept":
        return partition.accept(payload)
    if operation == "reclaim":
        return partition.reclaim()
    raise ValueError("Unknown KV operation")


class HandoffScheduler(Scheduler):
    def __init__(self, *, vllm_config, **kwargs):
        super().__init__(vllm_config=vllm_config, **kwargs)
        self._path = _directory(vllm_config)
        pool = self.kv_cache_manager.block_pool
        self._block_size = kwargs["block_size"]
        parallel = vllm_config.parallel_config
        tp, pp = parallel.tensor_parallel_size, parallel.pipeline_parallel_size
        # EngineCore initializes NONE_HASH after constructing the scheduler.
        # Resolve the seed now, including a possible PYTHONHASHSEED override.
        algo = vllm_config.cache_config.prefix_caching_hash_algo
        seed = resolve_none_hash_seed(get_hash_fn_by_name(algo))
        self._geometry = dict(
            protocol=PROTOCOL,
            model=hashlib.sha256(
                vllm_config.model_config.hf_config.to_json_string(
                    use_diff=False
                ).encode()
            ).hexdigest(),
            dtype=str(vllm_config.model_config.dtype),
            hash_algo=algo,
            tp=tp,
            pp=pp,
            blocks=len(pool.blocks),
            block_size=self._block_size,
            hash_block_size=pool.hash_block_size,
            seed=hashlib.sha256(seed.encode()).hexdigest(),
            lookahead=pool.num_hash_lookahead_tokens,
        )
        self.partition = None
        if (self._path / "slot").exists():
            from vllm.v1.engine.core import EngineCore

            # The native MP process owns a single EngineCore. Register only
            # the scoped command used by this scheduler in overlap mode.
            setattr(EngineCore, "xinference_kv_overlap", _kv_operation)
            minimum = (self.max_model_len + self._block_size - 1) // self._block_size
            minimum += self.kv_cache_manager.watermark_blocks
            if len(pool.blocks) - 1 < 2 * minimum:
                raise ValueError(
                    "KV overlap requires capacity for two full context windows"
                )
            self.partition = LivePartition(self._path, pool, self._geometry, minimum)
            write_record(
                self._path / "ready.json",
                dict(geometry=self._geometry, minimum=minimum, ranks=tp * pp),
            )
            return
        entries = []
        if (self._path / "source").exists():
            entries = validated_entries(self._path, self._geometry, tp, pp)
            restore(pool, entries, self._block_size)
        write_record(
            self._path / "ready.json", {"blocks": len(entries), "ranks": tp * pp}
        )

    def completed_prefixes(self):
        # vLLM counts scheduled PP tokens optimistically. Only publish full
        # blocks acknowledged by the model, never the in-flight tail.
        readers = {}
        for request in self.running:
            confirmed = request.num_computed_tokens - request.num_in_flight_tokens
            complete = max(0, confirmed) // self._block_size
            blocks = self.kv_cache_manager.get_blocks(request.request_id).blocks[0]
            for i, block in enumerate(blocks[:complete], 1):
                if (
                    not block.is_null
                    and block.ref_cnt > 0
                    and block.block_hash is not None
                    and block.block_hash_num_tokens == i * self._block_size
                ):
                    readers[block.block_id] = block
        return readers.values()

    def add_request(self, request):
        if self.partition is not None and not self.partition.active:
            raise RuntimeError("KV partition is not yet active")
        return super().add_request(request)

    def shutdown(self):
        try:
            if (
                self._path / "export"
            ).exists() and not self.get_num_unfinished_requests():
                entries = snapshot(self.kv_cache_manager.block_pool, self._block_size)
                write_record(
                    self._path / "index.json",
                    dict(geometry=self._geometry, entries=entries),
                )
        finally:
            super().shutdown()
