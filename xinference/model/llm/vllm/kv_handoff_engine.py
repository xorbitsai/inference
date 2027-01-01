# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""vLLM KV handoff extensions. Imported only inside the native MP engine."""
import copy
import fcntl
import hashlib
import json
import os
import pprint
import time
import weakref
from dataclasses import asdict
from pathlib import Path

import torch
from vllm import envs
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1 import kv_cache_interface
from vllm.v1.core.kv_cache_utils import resolve_none_hash_seed
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    MambaAttentionBackendEnum,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import attn_utils

from ..xavier.backends.torch.cuda_ipc import close_imports, import_caches
from .kv_handoff import (
    GENERATION_KEY,
    PROTOCOL,
    LivePartition,
    read_slot,
    write_record,
    writer_lease,
)

_LAYER_CONFIGS = hasattr(kv_cache_interface, "KVCacheLayerConfig")
if _LAYER_CONFIGS:
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
        get_kv_cache_kind,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
else:
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        SlidingWindowMLASpec,
        SlidingWindowSpec,
        UniformTypeKVCacheSpecs,
    )

try:
    from vllm.v1.worker.gpu.warmup import preserve_serving_state
except ImportError:  # vLLM 0.34 and 0.35
    from vllm.v1.worker.gpu.eplb_utils import preserve_serving_state


def _supports_layer(spec, policy, architecture: str) -> bool:
    # Since vLLM 0.35 a tensor spec alone no longer identifies which
    # blocks are immutable. Validate the manager and its parameters too.
    manager, params = policy.manager_cls, policy.params
    v41 = architecture == "DeepseekV41ForCausalLM"
    if manager is MambaManager:
        return (
            type(spec) is MambaSpec
            and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
            and params.enable_prefix_caching
            and not params.num_speculative_blocks
            and not spec.tp_replicated
        )
    if manager is CircularBufferManager:
        return v41 and type(spec) is AttentionSpec
    if manager is SlidingWindowManager:
        if params.extra_retained_tokens or params.rebuilt_by_replay:
            return False
        if type(spec) is MLAAttentionSpec:
            return (
                v41
                and spec.model_version == "deepseek_v4"
                and _supports_mla(spec, architecture)
            )
        if params.bounded_replay:
            return False
    elif manager is not FullAttentionManager:
        return False
    if type(spec) is AttentionSpec:
        return spec.tokens_per_state == 1 and spec.cache_role is None
    return type(spec) is MLAAttentionSpec and _supports_mla(spec, architecture)


def _supports_mla(spec: MLAAttentionSpec, architecture: str) -> bool:
    # 0.34 marks even dense MLA as SPARSE. Only newer specs distinguish
    # dense attention from a sparse index group via cache_role.
    v41 = architecture == "DeepseekV41ForCausalLM"
    return (
        (spec.model_version is None or (v41 and spec.model_version == "deepseek_v4"))
        and (spec.tokens_per_state == 1 or (v41 and spec.tokens_per_state == 2))
        and (
            architecture == "GlmMoeDsaForCausalLM"
            or (
                (not _LAYER_CONFIGS or spec.cache_role is None)
                and spec.topk_buffer_width is None
                and not spec.is_index_group_leader
            )
        )
    )


def _supports_handoff(spec, architecture: str = "") -> bool:
    if _LAYER_CONFIGS:
        return (
            type(spec) is KVCacheLayerConfig
            and not spec.is_draft
            and _supports_layer(spec.spec, spec.manager_config, architecture)
        )
    v41 = architecture == "DeepseekV41ForCausalLM"
    dsa = architecture == "GlmMoeDsaForCausalLM"
    if type(spec) is UniformTypeKVCacheSpecs:
        # The worker keeps per-layer specs even when the scheduler sees
        # one block table for the latent vectors and their index keys.
        return (
            (v41 or dsa)
            and bool(spec.kv_cache_specs)
            and all(
                _supports_handoff(layer, architecture)
                for layer in spec.kv_cache_specs.values()
            )
        )
    if type(spec) is CircularBufferSpec:
        return v41 and not spec.prefix_cacheable
    if type(spec) is SlidingWindowMLASpec:
        return (
            v41
            and spec.model_version == "deepseek_v4"
            and not spec.extra_retained_tokens
            and not spec.non_causal_multi_token_decode
        )
    if type(spec) is SlidingWindowSpec:
        return not spec.extra_retained_tokens
    if type(spec) is MambaSpec:
        # Only aligned complete GDN checkpoints are immutable prefix states.
        return (
            spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
            and spec.mamba_cache_mode == "align"
            and not spec.num_speculative_blocks
            and not spec.tp_replicated
        )
    if type(spec) is MLAAttentionSpec and (
        spec.non_causal_multi_token_decode or not _supports_mla(spec, architecture)
    ):
        return False
    return (
        type(spec) in (FullAttentionSpec, MLAAttentionSpec)
        and spec.sliding_window is None
        and spec.attention_chunk_size is None
        and not spec.non_causal
    )


def _supports_group(group, architecture: str) -> bool:
    if group.host_resident:
        return False
    if hasattr(group, "kv_cache_specs"):
        # A PP stage may have no layers for a global group. Keep its ID.
        return all(
            _supports_layer(spec, group.manager_config, architecture)
            for spec in group.kv_cache_specs.values()
        )
    return _supports_handoff(group.kv_cache_spec, architecture)


def _group_policy(group):
    return getattr(group, "kv_cache_spec", group)


def _group_kind(group) -> str:
    # The scheduler sees a stage projection in 0.35 and global groups in
    # 0.36. A ring has no native event kind, but must stay request-local.
    if group.manager_cls is CircularBufferManager:
        return "circular_buffer"
    specs = getattr(group, "unprojected_specs", ()) or group.kv_cache_specs.values()
    return get_kv_cache_kind(group.manager_config, specs).value


def _fence_flashinfer_plans(runner) -> None:
    # FlashInfer's FA2 planner reuses a pinned host workspace for each
    # asynchronous CUDA copy. A second engine sharing the device can delay
    # that copy past the next planning call in the same worker.
    for groups in runner.attn_groups:
        for group in groups:
            for builder in group.metadata_builders:
                cls = type(builder)
                if (
                    cls.__module__ == "vllm.v1.attention.backends.flashinfer"
                    and cls.__name__ == "FlashInferMetadataBuilder"
                ):
                    builder.build = _fenced_build(builder.build)


def _fenced_build(method):
    build = weakref.WeakMethod(method)
    copied = torch.cuda.Event()

    def guarded(*args, **kwargs):
        # Wait only for metadata from the previous call. Forward kernels
        # come after this event, so model execution can still overlap.
        if not copied.query():
            copied.synchronize()
        result = build()(*args, **kwargs)
        copied.record()
        return result

    return guarded


def _save_compile_cache(manager) -> None:
    # Keep vLLM 0.34's save conditions and Python-literal index format.
    if (
        not manager.use_aot_compile
        or manager.disable_cache
        or not manager.is_cache_updated
    ):
        return
    from torch._inductor.codecache import write_atomic

    write_atomic(manager.cache_file_path, pprint.pformat(manager.cache, indent=4))


class HandoffWorker(gpu_worker.Worker):
    _imports = None
    _lease = None
    _writer = None

    def __init__(self, *args, **kwargs):
        from vllm.compilation.backends import CompilerManager

        super().__init__(*args, **kwargs)
        # vLLM hashes additional_config. Keep unpacked artifacts generation-local
        # because PyTorch replaces their directories in place. Binary artifacts
        # can be shared, but only with ranks using our atomic index writer.
        extra = self.vllm_config.additional_config
        self._path = Path(extra[GENERATION_KEY])
        compilation = self.vllm_config.compilation_config
        if compilation.compile_cache_save_format == "binary":
            extra[GENERATION_KEY] = f"handoff-v{PROTOCOL}"
        else:
            # Retirement and rollback remove this generation's directory.
            # AOT reads the rank's cache root directly. Let the backend derive
            # its subgraph directory from that root even with a cache override.
            os.environ["VLLM_CACHE_ROOT"] = str(self._path / "vllm")
            compilation.cache_dir = ""
        # Identical replicas can now share a rank directory. Never truncate
        # the index another replica may be reading. This MP rank is dedicated
        # to one worker, including profiling and later lazy compilation.
        CompilerManager.save_to_file = _save_compile_cache
        # vLLM 0.34 keys startup plans by compile factors, which omit the
        # memory fraction. Disable plan loading and saving in this dedicated
        # rank before vLLM caches its environment. Compiled graphs still match.
        if envs.VLLM_ENABLE_STARTUP_PLAN:
            os.environ["VLLM_ENABLE_STARTUP_PLAN"] = "0"

    def init_device(self):
        original = gpu_worker.request_memory

        def request_memory(snapshot, config, external_weight_memory=0):
            from ..weight_cache import _gpu_memory_snapshot

            if external_weight_memory <= 0:
                raise RuntimeError("KV handoff requires external IPC weights")
            # Match the native check, before runner buffers sized by the
            # serving generation's batch limits have been allocated.
            try:
                self._startup_baseline = max(
                    (pids.get(os.getpid()) or 0)
                    for _, _, pids in _gpu_memory_snapshot().values()
                )
            except Exception:
                self._startup_baseline = 0
            # Reconstruct free memory before the parent allocated the fixed
            # pool. Only IPC weights count against vLLM's fractional budget.
            path = self._path
            if (path / "source").exists():
                with (path.parent / f"{self.rank}.ipc").open("rb") as ipc:
                    size = int.from_bytes(ipc.read(8), "little")
                limit = config.kv_cache_memory_bytes
                if not size or (limit is not None and size > limit):
                    raise ValueError("KV allocation size does not match the owner")
                # Preserve an explicit budget for the native planner. Only the
                # physical bytes held by this rank count towards free memory.
                if limit is None:
                    config.kv_cache_memory_bytes = size
                before_pool = copy.copy(snapshot)
                before_pool.free_memory += size
                return original(before_pool, config, external_weight_memory)
            requested = original(snapshot, config, external_weight_memory)
            if config.enable_extensible_kv_cache and requested > snapshot.free_memory:
                # Native extensible storage treats the fraction as a cap. A
                # fixed allocation would fail admission on this rank.
                (path / "unsupported").touch()
            return requested

        gpu_worker.request_memory = request_memory
        try:
            return super().init_device()
        finally:
            gpu_worker.request_memory = original

    def get_kv_cache_spec(self):
        return self._check_layers(super().get_kv_cache_spec())

    def get_kv_cache_layer_configs(self):
        configs = super().get_kv_cache_layer_configs()
        # 0.35 moved the multi-token decode flag off the MLA tensor spec.
        layers = self.vllm_config.compilation_config.static_forward_context
        non_causal = any(
            getattr(layers.get(name), "non_causal_multi_token_decode", False)
            for name in configs
        )
        return self._check_layers(configs, non_causal=non_causal)

    def _check_layers(self, specs, *, non_causal=False):
        path = self._path
        # EngineCore collects all ranks' specs before profiling any rank.
        # Unsupported models can still launch, but cannot replace their engine.
        arch = self.vllm_config.model_config.architecture
        if (
            non_causal
            or not specs
            or not all(_supports_handoff(s, arch) for s in specs.values())
        ):
            if (path / "source").exists():
                raise ValueError("Replacement engine cannot share the KV pool")
            (path / "unsupported").touch()
        return specs

    def extensible_kv_cache_unsupported_reason(self):
        # EngineCore queries this after collecting every worker's specs.
        # Let it switch all ranks to fixed storage together, or retain the
        # native decision if any stage cannot participate.
        if (self._path / "unsupported").exists():
            return super().extensible_kv_cache_unsupported_reason()
        return "Xinference shared KV storage requires fixed blocks"

    def _provision_kv(self, kv_cache_config) -> int:
        # vLLM has already validated each stage against its local budget and
        # harmonized block counts. Its tensor views share one backing buffer.
        sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
        if len(sizes) != 1:
            raise ValueError("Expected one KV backing allocation per rank")
        size = sizes.pop()
        limit = self.cache_config.kv_cache_memory_bytes
        if size <= 0 or (limit is not None and size > limit):
            raise ValueError("KV allocation exceeds the configured budget")
        path = self._path
        if (path / "source").exists():
            return size
        write_record(path / f"{self.rank}.bytes", size)
        deadline = time.monotonic() + envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        while not (path / "pool_ready").exists():
            if (path / "allocation_failed").exists():
                raise RuntimeError("Shared KV pool allocation failed")
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for the shared KV pool")
            time.sleep(0.05)
        return size

    def initialize_from_config(self, kv_cache_config):
        if (self._path / "unsupported").exists():
            return super().initialize_from_config(kv_cache_config)
        groups = kv_cache_config.kv_cache_groups
        if (
            not groups
            or any(
                not _supports_group(g, self.vllm_config.model_config.architecture)
                for g in groups
            )
            or self.cache_config.enable_extensible_kv_cache
            or self.device.index != self.rank
        ):
            raise ValueError(
                "KV handoff requires supported attention groups with fixed GPU placement"
            )
        size = self._provision_kv(kv_cache_config)
        # Match by worker PID, not CUDA ordinal (visible devices can be remapped).
        write_record(
            self._path / f"{os.getpid()}.startup",
            [self.requested_memory + self._startup_baseline, size],
        )
        root = self._path.parent
        # The owner takes the exclusive pool lease before freeing storage.
        # Each live writer also needs one of the two rank-local slots.
        self._lease = (root / f"{self.rank}.ipc").open("rb")
        fcntl.flock(self._lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        self._writer = writer_lease(root, read_slot(self._path), self.rank)
        if not self._path.is_dir() or (self._path / "revoked").exists():
            raise RuntimeError("KV writer has been retired")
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
            if self._used or size != self._raw.numel():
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

        # Validate physical layout before warmup touches even the null page.
        self._record()
        if (self._path / "source").exists():
            source = root / (self._path / "source").read_text()
            record = f"{self.rank}.ready"
            if (source / record).read_bytes() != (self._path / record).read_bytes():
                raise ValueError(f"KV layout changed on rank {self.rank}")

    def xinference_kv_fence(self):
        torch.cuda.synchronize(self.device)
        return self.rank

    def _record(self) -> None:
        torch.cuda.synchronize(self.device)
        runner = self.model_runner
        groups = runner.kv_cache_config.kv_cache_groups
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
        # Different groups may alias the same allocation. Bind each view to
        # its ordered group and page mapping while keeping full-only records
        # compatible with previous engines.
        for group_id, group in enumerate(groups):
            for name in group.layer_names:
                if hasattr(group, "kv_cache_specs"):
                    spec = group.kv_cache_specs[name]
                    views[name].extend(
                        [
                            group_id,
                            runner.kernel_block_sizes[group_id],
                            type(spec).__name__,
                            asdict(spec),
                            group.manager_cls.__name__,
                            asdict(group.manager_config.params),
                        ]
                    )
                    continue
                spec = group.kv_cache_spec
                if type(spec) is UniformTypeKVCacheSpecs:
                    spec = spec.kv_cache_specs[name]
                if len(groups) > 1:
                    views[name].extend([group_id, runner.kernel_block_sizes[group_id]])
                if type(spec) in (
                    MambaSpec,
                    MLAAttentionSpec,
                    SlidingWindowMLASpec,
                    CircularBufferSpec,
                ):
                    # A raw view alone cannot distinguish packed recurrent
                    # states with different convolution/SSM shapes or dtypes.
                    views[name].extend(
                        [
                            type(spec).__name__,
                            asdict(spec),
                            runner.kernel_block_sizes[group_id],
                        ]
                    )
        write_record(
            self._path / f"{self.rank}.ready",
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
                    json.dumps(views, sort_keys=True, default=str).encode()
                ).hexdigest(),
            },
        )

    def compile_or_warm_up_model(self):
        if not (self._path / "source").exists():
            result = super().compile_or_warm_up_model()
            if not (self._path / "unsupported").exists():
                _fence_flashinfer_plans(self.model_runner)
            return result

        # Graph capture uses padding slots, but the preceding kernel warmup
        # runs real batches. Redirect their writes to block 0 on every rank.
        runner = self.model_runner
        with torch.inference_mode():
            reserved = []
            for group, kernel in zip(
                runner.kv_cache_config.kv_cache_groups,
                runner.kernel_block_sizes,
                strict=True,
            ):
                pages = _group_policy(group).block_size // kernel
                for name in group.layer_names:
                    reserved.append(runner.kv_caches_by_layer[name][:pages])
            saved = [block.clone() for block in reserved]
        try:
            with preserve_serving_state(runner):
                result = super().compile_or_warm_up_model()
        finally:
            with torch.inference_mode():
                for block, data in zip(reserved, saved):
                    block.copy_(data)
        _fence_flashinfer_plans(runner)
        return result

    def shutdown(self):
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
        try:
            ranks = core.collective_rpc(
                "xinference_kv_fence", timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
            )
            if sorted(ranks) != list(
                range(partition.geometry["tp"] * partition.geometry["pp"])
            ):
                raise RuntimeError("Incomplete KV rank synchronization")
            # The MP fence drains earlier replies but leaves their errors on
            # the individual futures. An abort can already have returned a
            # hashed block to the free list. Check every batch without popping
            # the outputs that EngineCore still needs for scheduler updates.
            for output, _, execution in core.batch_queue or ():
                execution.result()
                if output.result() is None:
                    raise RuntimeError("Missing vLLM batch output before KV handoff")
        except Exception as exc:
            # A timeout or an early rank failure can leave replies in later
            # FIFOs. Stop the busy loop before any subsequent inference RPC.
            executor = core.model_executor
            executor.is_failed = True
            callback, executor.failure_callback = executor.failure_callback, None
            if callback is not None:
                callback()
            # vLLM flattens utility exceptions to strings. Distinguish this
            # fatal exit from a recoverable rejection by partition.lend().
            return {"fence_error": str(exc)}
        readers, drain_blocks = core.scheduler.handoff_plan()
        _, waiting = core.scheduler.get_request_counts()
        return partition.lend(payload, readers, drain_blocks, has_waiting=waiting > 0)
    if operation == "accept":
        return partition.accept(payload)
    if operation == "retire":
        return partition.publish_retired_prefixes()
    if operation == "reclaim":
        try:
            return partition.reclaim(payload)
        except BlockingIOError:
            # A signalled rank can still own its writer lease. Let the actor
            # retry without sleeping on EngineCore's scheduling thread.
            return False
    raise ValueError("Unknown KV operation")


class HandoffScheduler(Scheduler):
    def __new__(cls, *, vllm_config, **kwargs):
        # A custom scheduler bypasses vLLM's native class selection. Wait for
        # vLLM to resolve the executor's async support before choosing the base.
        if cls is HandoffScheduler and vllm_config.scheduler_config.async_scheduling:
            return super().__new__(AsyncHandoffScheduler)
        return super().__new__(cls)

    def __init__(self, *, vllm_config, **kwargs):
        super().__init__(vllm_config=vllm_config, **kwargs)
        self._path = Path(vllm_config.additional_config[GENERATION_KEY])
        if (self._path / "unsupported").exists():
            self.partition = None
            return
        pool = self.kv_cache_manager.block_pool
        specs = [_group_policy(g) for g in self.kv_cache_config.kv_cache_groups]
        self._group_block_sizes = tuple(s.block_size for s in specs)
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
            block_size=kwargs["block_size"],
            hash_block_size=pool.hash_block_size,
            seed=hashlib.sha256(seed.encode()).hexdigest(),
            lookahead=pool.num_hash_lookahead_tokens,
        )
        # An older target must not silently drop the replica's connector.
        transfer = vllm_config.kv_transfer_config
        if transfer is not None:
            xavier = transfer.kv_connector_extra_config["xavier_config"]
            self._geometry["xavier"] = [
                transfer.kv_connector,
                xavier["rank_address"],
                xavier["rank"],
                xavier.get("cache_backend", {}).get("name", "native"),
            ]
        from vllm.v1.engine.core import EngineCore

        # The native MP process owns a single EngineCore. Register only
        # the scoped command used by this scheduler.
        setattr(EngineCore, "xinference_kv_overlap", _kv_operation)
        if _LAYER_CONFIGS:
            self._geometry["groups"] = [
                [g.block_size, getattr(g.manager_config.params, "sliding_window", None)]
                for g in specs
            ]
            self._geometry["group_types"] = [_group_kind(g) for g in specs]
            self._group_capacities = tuple(
                g.max_allocated_blocks_per_request(vllm_config) for g in specs
            )
        else:
            if len(specs) > 1:
                self._geometry["groups"] = [
                    [s.block_size, getattr(s, "sliding_window", None)] for s in specs
                ]
            if any(
                type(s)
                in (
                    MambaSpec,
                    MLAAttentionSpec,
                    SlidingWindowMLASpec,
                    CircularBufferSpec,
                )
                for s in specs
            ):
                self._geometry["group_types"] = [type(s).__name__ for s in specs]
            self._group_capacities = tuple(
                s.max_memory_usage_bytes(vllm_config) // s.page_size_bytes
                for s in specs
            )
        # Compressor rings and bounded-replay windows belong to the
        # request. vLLM reconstructs them from the committed prefix.
        private = [i for i, s in enumerate(specs) if not s.prefix_cacheable]
        if private:
            self._geometry["private_groups"] = private
        minimum = sum(self._group_capacities) + self.kv_cache_manager.watermark_blocks
        self.partition = LivePartition(self._path, pool, self._geometry, minimum)
        write_record(
            self._path / "ready.json",
            dict(
                geometry=self._geometry,
                minimum=minimum,
                ranks=tp * pp,
                supports_writable_prefixes=True,
                supports_retired_prefixes=True,
            ),
        )

    def handoff_plan(self):
        # Async scheduling and PP count tokens optimistically. Publish only
        # full blocks acknowledged by the model, never the in-flight tail.
        readers = {}
        # Until publication the lender can still receive a new prefix hit.
        # Keep room for its first writable block even when currently idle.
        drain_blocks = len(self._group_block_sizes)
        for request in self.running:
            confirmed = request.num_computed_tokens - request.num_in_flight_tokens
            groups = self.kv_cache_manager.get_blocks(request.request_id).blocks
            # The final sampled token does not need another forward pass.
            limit = min(
                self.max_model_len, request.num_prompt_tokens + request.max_tokens - 1
            )
            for group_id, (blocks, size, capacity) in enumerate(
                zip(
                    groups, self._group_block_sizes, self._group_capacities, strict=True
                )
            ):
                required = (limit + size - 1) // size
                # Cap new pages, not logical positions. A sliding window
                # can recycle new pages but shared reader pins cannot move.
                drain_blocks += min(capacity, max(0, required - len(blocks)))
                # Sliding windows retain null placeholders at skipped positions.
                complete = max(0, confirmed) // size
                for i, block in enumerate(blocks[:complete], 1):
                    if (
                        not block.is_null
                        and block.ref_cnt > 0
                        and block.block_hash is not None
                        and int.from_bytes(block.block_hash[-4:], "big") == group_id
                        and block.block_hash_num_tokens == i * size
                    ):
                        readers[block.block_id] = block
        return readers.values(), drain_blocks

    def add_request(self, request):
        if self.partition is not None and not self.partition.active:
            raise RuntimeError("KV partition is not yet active")
        return super().add_request(request)


class AsyncHandoffScheduler(HandoffScheduler, AsyncScheduler):
    """Keep vLLM's in-flight token accounting and pipeline decode staggering."""
