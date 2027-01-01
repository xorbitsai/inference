# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Public runtime compatibility and version-scoped private TRT-LLM adapters."""

import ctypes
import os
from functools import wraps
from types import SimpleNamespace

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

TRT_VERSION_RANGE = ">=1.2.1,<1.4"
TRT_PRIVATE_VERSION = "1.2.1"
TRT_NEW_PD_RANGE = ">=1.3.0rc24,<1.4"
# TensorRT-LLM 1.4 runs Xavier connectors in its MPI workers. Request bindings
# and completion fences are shared through the Xavier directory across ranks.
TRT_PARALLEL_RANGE = ">=1.4.0rc3,<1.5"


def _in_range(version: Version, specifier: str) -> bool:
    return SpecifierSet(specifier).contains(version, prereleases=True)


def supports_tensor_parallel(engine_version: str) -> bool:
    try:
        return _in_range(Version(engine_version), TRT_PARALLEL_RANGE)
    except InvalidVersion:
        return False


def validate_runtime_version(config: dict, installed_version: str) -> None:
    try:
        parsed = Version(installed_version)
    except InvalidVersion as exc:
        raise ValueError("Cannot parse the installed TensorRT-LLM version") from exc
    parallel_runtime = _in_range(parsed, TRT_PARALLEL_RANGE)
    if not _in_range(parsed, TRT_VERSION_RANGE) and not parallel_runtime:
        raise ValueError(
            f"The TRT-LLM adapter requires tensorrt-llm{TRT_VERSION_RANGE} "
            f"or {TRT_PARALLEL_RANGE}"
        )
    connector = config.get("kv_connector_config") or {}
    cache_config = config.get("_xavier_cache_config")
    private_transport = (
        cache_config is not None
        or config.get("_nixl_config") is not None
        or connector.get("connector_module") == "xinference.model.llm.trt_llm.connector"
    )
    if (
        private_transport
        and parsed.base_version != TRT_PRIVATE_VERSION
        and not _in_range(parsed, TRT_NEW_PD_RANGE)
        and not parallel_runtime
    ):
        raise ValueError(
            f"TRT-LLM Xavier shared caching and P/D require 1.2.1, "
            f"{TRT_NEW_PD_RANGE}, or {TRT_PARALLEL_RANGE}"
        )


def configure_decode_graphs(config: dict, engine_version: str) -> None:
    """Fill gaps in the 1.2.1 PyTorch backend's default decode graphs."""
    if (
        Version(engine_version).base_version != TRT_PRIVATE_VERSION
        or "cuda_graph_config" in config
        or config.get("speculative_config") is not None
        or config.get("torch_compile_config") is not None
        or config.get("sparse_attention_config") is not None
        or config.get("cache_transceiver_config") is not None
        or config.get("max_beam_width") not in (None, 1)
        or config.get("attn_backend", "TRTLLM") != "TRTLLM"
        or config.get("sampler_type", "auto") != "auto"
    ):
        return

    # TRT captures 1..32, 64 and 128 without padding. A single arrival or
    # departure can therefore switch the whole batch back to eager execution.
    # Keep exact graphs for small batches and TRT's original upper bound.
    limit = 128
    for key in ("max_batch_size", "max_num_tokens"):
        value = config.get(key)
        if value is not None:
            if type(value) is not int:  # Leave coercion and validation to TRT.
                return
            limit = min(limit, value)
    if limit <= 32:
        return
    # Use TRT's native padding stride above 32. Include a non-aligned limit
    # so the last batch never needs to pad beyond the executor's capacity.
    config["cuda_graph_config"] = {
        "batch_sizes": [*range(1, 33), *range(40, limit, 8), limit],
        "enable_padding": True,
    }


def initialize_pd_connector() -> None:
    """Adapt the Xavier connector lifecycle across supported TRT-LLM versions."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    from .connector import XavierConnectorWorker

    original = PyExecutor._maybe_init_kv_connector_manager
    if getattr(original, "_xinference_pd", False):
        return

    def owns(manager):
        return (
            manager is not None
            and isinstance(manager.worker, XavierConnectorWorker)
            and manager.worker.client.pd_gpu
        )

    @wraps(original)
    def initialize(executor):
        manager = executor.kv_connector_manager
        worker = getattr(manager, "worker", None)
        plan = getattr(worker, "parallel", None)
        if isinstance(worker, XavierConnectorWorker) and getattr(plan, "pp", 1) > 1:
            # TRT's generic guard assumes that a connector has no per-stage
            # coordination. Xavier registers local layers on every stage and
            # fences completion through the directory. Exempt only registration
            # from that guard; keep all other runtime validation and preserve
            # the real topology in the executor, manager and device workers.
            mapping = executor.dist
            if mapping.pp_size != plan.pp:
                raise ValueError(
                    "TRT Xavier pipeline topology differs from the executor"
                )

            class RegistrationMapping:
                pp_size = 1

                def __getattr__(self, name):
                    return getattr(mapping, name)

            executor.dist = RegistrationMapping()
            try:
                original(executor)
            finally:
                executor.dist = mapping
            from .pipeline import initialize_pipeline

            initialize_pipeline(executor)
        else:
            original(executor)
        manager = executor.kv_connector_manager
        if not owns(manager):
            return
        # Both layer callbacks are no-ops: all KV writes finish before resume,
        # and publication fences the full forward pass in wait_for_save.
        for module in executor.model_engine.model.modules():
            for hooks in (module._forward_pre_hooks, module._forward_hooks):
                for key, callback in list(hooks.items()):
                    if getattr(callback, "__self__", None) is manager and getattr(
                        callback, "__name__", ""
                    ) in ("layer_pre_hook", "layer_post_hook"):
                        del hooks[key]

        output = manager.scheduler_output_manager
        build = output.build_scheduler_output

        def context_output(batch, *args, **kwargs):
            # Our connector consumes only new context requests. Avoid copying
            # full token histories and block lists on every decode step.
            return build(
                SimpleNamespace(
                    context_requests=batch.context_requests, generation_requests=[]
                ),
                *args,
                **kwargs,
            )

        output.build_scheduler_output = context_output
        finished = manager.request_finished

        def request_finished(request, *args, **kwargs):
            try:
                return finished(request, *args, **kwargs)
            finally:
                # An aborted load must not be resumed by a late completion.
                # The scheduler callback above drains its writes before return.
                rid = request.request_id
                for pending in (
                    manager.new_async_requests,
                    manager.pending_async_requests,
                    manager.local_finished_async_requests,
                ):
                    pending.loading.pop(rid, None)
                manager.finished_async_loading_requests.pop(rid, None)

        manager.request_finished = request_finished

        def load_failed(rid, error):
            request = manager.pending_async_requests.loading[rid]
            executor._handle_errors(
                f"TRT Xavier GPU KV load failed: {error}", requests=[request]
            )

        manager.worker.load_failed = load_failed

    setattr(initialize, "_xinference_pd", True)
    PyExecutor._maybe_init_kv_connector_manager = initialize


def initialize_worker() -> None:
    """Declare the NVML pointer argument used by TRT's CC-state query.

    TRT-LLM 1.2.1 passes a ctypes structure to this Python binding, whose
    underlying C function has no argtypes. Without the pointer declaration,
    ctypes passes the structure by value and the driver can segfault.
    This runs in the Xinference model process, before the TRT autotuner starts.
    """
    import pynvml

    pynvml.nvmlInit()
    try:
        try:
            function = pynvml._nvmlGetFunctionPointer(
                "nvmlSystemGetConfComputeSettings"
            )
        except pynvml.NVMLError_FunctionNotFound:
            return  # TRT already handles drivers that lack the query.
        function.argtypes = [
            ctypes.POINTER(pynvml.c_nvmlSystemConfComputeSettings_v1_t)
        ]
        function.restype = ctypes.c_int
    finally:
        pynvml.nvmlShutdown()


def prepare_runtime(config: dict, *, engine_version: str = TRT_PRIVATE_VERSION) -> None:
    tensor_parallel = config.get("tensor_parallel_size", 1)
    pipeline_parallel = config.get("pipeline_parallel_size", 1)
    if type(tensor_parallel) is not int or tensor_parallel < 1:
        raise ValueError("tensor_parallel_size must be a positive integer")
    if type(pipeline_parallel) is not int or pipeline_parallel < 1:
        raise ValueError("pipeline_parallel_size must be a positive integer")
    if tensor_parallel * pipeline_parallel > 1 and not supports_tensor_parallel(
        engine_version
    ):
        raise ValueError(
            f"TRT-LLM tensor parallelism requires tensorrt-llm{TRT_PARALLEL_RANGE}; "
            "older versions require TP=PP=CP=1"
        )
    # Both tensor ranks and pipeline stages run in TRT's MPI workers.
    for name in ("context_parallel_size",):
        if type(config.get(name, 1)) is not int or config.get(name, 1) != 1:
            raise ValueError("The TRT-LLM adapter currently requires CP=1")
    if tensor_parallel * pipeline_parallel > 1:
        # TRT spawns one MPI worker per rank from this model process.
        os.environ.pop("TLLM_WORKER_USE_SINGLE_PROCESS", None)
    else:
        # Each Xinference replica already owns a model process. TRT's TP1
        # worker runs there directly, including the NVML fix, without MPI.
        os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    if Version(engine_version).base_version == TRT_PRIVATE_VERSION:
        initialize_worker()
    connector = config.get("kv_connector_config") or {}
    if connector.get("connector_module") == "xinference.model.llm.trt_llm.connector":
        initialize_pd_connector()
