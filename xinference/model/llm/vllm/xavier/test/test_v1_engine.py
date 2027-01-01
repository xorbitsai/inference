# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest


@dataclass
class KVTransferConfig032:
    # Strict subset of vLLM 0.32's fields used by the adapter.
    kv_connector: str
    kv_connector_module_path: Optional[str]
    kv_role: str
    kv_connector_extra_config: dict
    kv_load_failure_policy: str
    engine_id: Optional[str] = None


@dataclass
class LegacyKVTransferConfig(KVTransferConfig032):
    kv_rank: Optional[int] = None
    kv_parallel_size: int = 1


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.delenv("XINFERENCE_XAVIER_ASYNC_SNAPSHOT_THRESHOLD_MIB", raising=False)
    # Record the original state even when absent, before engine.py sets it.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "test")
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD")
    factory = Mock()
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(AsyncEngineArgs=object, __version__="0.21.0"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.config",
        SimpleNamespace(KVTransferConfig=LegacyKVTransferConfig),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.engine.async_llm_engine",
        SimpleNamespace(AsyncLLMEngine=SimpleNamespace(from_engine_args=factory)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.usage.usage_lib",
        SimpleNamespace(UsageContext=SimpleNamespace(ENGINE_CONTEXT="engine")),
    )
    spec = importlib.util.spec_from_file_location(
        "xinference.model.llm.vllm.xavier._test_engine",
        Path(__file__).parents[1] / "engine.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, factory


@pytest.mark.parametrize("disable_log_stats", [False, True])
@pytest.mark.parametrize(
    "xavier_config",
    [
        {"world_size": 3},
        {"world_size": 2, "cache_backend": {"name": "lmcache"}},
    ],
)
def test_xavier_load_registers_scheduler_logger(
    engine, monkeypatch, disable_log_stats, xavier_config
):
    from xinference.model.llm.llm_family import match_llm
    from xinference.model.llm.vllm import core

    module, factory = engine
    module.VLLM_VERSION = "0.34.0"
    monkeypatch.setattr(sys.modules["vllm"], "__version__", module.VLLM_VERSION)
    monkeypatch.setitem(sys.modules, "xinference.model.llm.vllm.xavier.engine", module)
    monkeypatch.setitem(
        sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=object)
    )
    monkeypatch.setattr(sys.modules["vllm"], "envs", SimpleNamespace(), raising=False)
    monkeypatch.setattr(core, "VLLM_INSTALLED", core.VLLM_INSTALLED)
    monkeypatch.setattr(core, "VLLM_VERSION", core.VLLM_VERSION)
    monkeypatch.setattr(core, "_init_guided_decoding_classes", lambda: None)
    monkeypatch.setattr(core, "_update_vllm_supported_lists", lambda: None)

    def engine_args(**kwargs):
        return SimpleNamespace(
            create_model_config=lambda: SimpleNamespace(is_hybrid=False), **kwargs
        )

    monkeypatch.setitem(
        sys.modules,
        "vllm.engine.arg_utils",
        SimpleNamespace(AsyncEngineArgs=engine_args),
    )
    model = core.VLLMChatModel(
        "test",
        match_llm("qwen3", "pytorch", "0_6", "none", "huggingface"),
        "/models/test",
        {
            "_xavier_cache_config": {"role": "hybrid", "rank": 1, **xavier_config},
            "disable_log_stats": disable_log_stats,
            "enable_weight_cache": False,
        },
    )
    monkeypatch.setattr(model, "_get_cuda_count", lambda: 4)
    monkeypatch.setattr(model, "prepare_parse_tool_calls", lambda: None)
    model.load()

    # Xavier forwards stat_loggers as the fourth argument to vLLM.
    loggers = factory.call_args.args[3]
    if disable_log_stats:
        assert loggers is None
        return
    assert loggers is not None
    (logger_factory,) = loggers
    logger_factory(None, 0).record(
        SimpleNamespace(num_waiting_reqs=2, num_running_reqs=7, kv_cache_usage=0.45),
        None,
    )
    (sample,) = model.scheduler_metrics()
    assert (sample["waiting"], sample["running"], sample["kv_cache_usage"]) == (
        2,
        7,
        0.45,
    )
    pressure = model._prefill_pressure()
    assert (pressure.waiting, pressure.kv_usage) == (2, 0.45)


@pytest.mark.parametrize(
    "role,kv_role,kv_rank",
    [
        ("prefill", "kv_producer", 0),
        ("decode", "kv_consumer", 1),
        ("hybrid", "kv_both", 2),
    ],
)
@pytest.mark.parametrize("vllm_version", ["0.21.0", "0.31.0", "0.32.0"])
@pytest.mark.parametrize("overrides", [{}, {"kv_rank": 3, "kv_parallel_size": 4}])
def test_v1_connector_configuration(
    engine, monkeypatch, role, kv_role, kv_rank, vllm_version, overrides
):
    module, factory = engine
    module.VLLM_VERSION = vllm_version
    transfer_config = (
        KVTransferConfig032 if vllm_version == "0.32.0" else LegacyKVTransferConfig
    )
    monkeypatch.setattr(sys.modules["vllm.config"], "KVTransferConfig", transfer_config)
    args = SimpleNamespace(
        additional_config={"custom": 1},
        enforce_eager=False,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
    )
    config = {"role": role, "rank": 2, "block_tracker_uid": b"tracker", **overrides}
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    assert args.kv_transfer_config.kv_role == kv_role
    assert args.kv_transfer_config.kv_connector == "XavierConnector"
    assert args.kv_transfer_config.kv_load_failure_policy == "recompute"
    if vllm_version != "0.32.0":
        assert args.kv_transfer_config.kv_rank == overrides.get("kv_rank", kv_rank)
        assert args.kv_transfer_config.kv_parallel_size == overrides.get(
            "kv_parallel_size", 2
        )
    assert args.additional_config["custom"] == 1
    assert args.additional_config == {"custom": 1}
    assert (
        args.kv_transfer_config.kv_connector_extra_config["xavier_config"][
            "block_tracker_uid"
        ]
        == b"tracker"
    )
    json.dumps(args.additional_config)
    assert not args.enforce_eager
    assert getattr(args, "disable_hybrid_kv_cache_manager", None) is None
    assert args.enable_prefix_caching is True
    assert config == {
        "role": role,
        "rank": 2,
        "block_tracker_uid": b"tracker",
        **overrides,
    }
    factory.assert_called_once()


def test_transport_changes_preserve_user_compilation_config(engine):
    module, _ = engine
    additional = {"custom": {"graph_option": 1}}
    for rank in [1, 2]:
        args = SimpleNamespace(
            additional_config=additional,
            create_model_config=lambda: SimpleNamespace(is_hybrid=False),
        )
        module.XavierEngine._patch_v1_engine_args(
            args,
            {
                "rank": rank,
                "rank_address": f"localhost:{1000 + rank}",
                "block_tracker_uid": b"runtime-only",
            },
        )
        assert args.additional_config is additional
        assert (
            args.kv_transfer_config.kv_connector_extra_config["xavier_config"]["rank"]
            == rank
        )


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("launch_eager", [False, True])
@pytest.mark.parametrize("xavier_eager", [None, False, True])
def test_eager_defaults_and_explicit_settings(
    engine, recurrent, launch_eager, xavier_eager
):
    module, _ = engine
    args = SimpleNamespace(
        enforce_eager=launch_eager,
        create_model_config=lambda: SimpleNamespace(is_hybrid=recurrent),
    )
    config = {} if xavier_eager is None else {"enforce_eager": xavier_eager}
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    expected = launch_eager or (recurrent if xavier_eager is None else xavier_eager)
    assert args.enforce_eager is expected


def test_v0_uses_legacy_adapter(engine, monkeypatch):
    module, factory = engine
    module.VLLM_VERSION = "0.7.3"
    legacy = Mock()
    monkeypatch.setitem(
        sys.modules,
        "xinference.model.llm.vllm.xavier.legacy_engine",
        SimpleNamespace(XavierEngine=legacy),
    )
    module.XavierEngine.from_engine_args(object(), xavier_config={"rank": 1})
    legacy.from_engine_args.assert_called_once()
    factory.assert_not_called()


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_heterogeneous_engine_selects_cross_connector_and_fail_policy(engine, role):
    module, factory = engine
    args = SimpleNamespace(create_model_config=lambda: SimpleNamespace(is_hybrid=False))
    module.XavierEngine.from_engine_args(
        args,
        xavier_config={"role": role, "heterogeneous": True, "gpu_cache_bytes": 0},
    )
    transfer = args.kv_transfer_config
    assert transfer.kv_connector == "CrossEngineConnector"
    assert (
        transfer.kv_connector_module_path
        == "xinference.model.llm.vllm.xavier.cross_engine"
    )
    assert transfer.kv_load_failure_policy == "fail"
    assert transfer.kv_role == ("kv_producer" if role == "prefill" else "kv_consumer")
    factory.assert_called_once()


def test_incompatible_v1_fails_before_engine_start(engine):
    module, factory = engine
    module.VLLM_VERSION = "0.11.0"
    with pytest.raises(RuntimeError, match="0.21.0"):
        module.XavierEngine.from_engine_args(object())
    factory.assert_not_called()


@pytest.mark.parametrize("configured", [None, "fork"])
def test_v1_defaults_to_spawn_before_engine_creation(engine, monkeypatch, configured):
    module, factory = engine
    if configured is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", configured)

    def create(*args):
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == (configured or "spawn")

    factory.side_effect = create
    module.XavierEngine.from_engine_args(
        SimpleNamespace(create_model_config=lambda: SimpleNamespace(is_hybrid=False))
    )
    factory.assert_called_once()


@pytest.mark.parametrize(
    "field,value",
    [("tensor_parallel_size", 2), ("pipeline_parallel_size", 2), ("enable_lora", True)],
)
def test_unsafe_parallelism_and_lora_fail_before_engine_creation(engine, field, value):
    module, factory = engine
    args = SimpleNamespace(**{field: value})
    with pytest.raises(ValueError):
        module.XavierEngine.from_engine_args(args, xavier_config={"role": "prefill"})
    factory.assert_not_called()


def test_tensor_parallel_replicas_share_cpu_snapshots(engine):
    module, factory = engine
    args = SimpleNamespace(
        tensor_parallel_size=4,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
    )
    module.XavierEngine.from_engine_args(
        args, xavier_config={"role": "hybrid", "rank": 1}
    )
    factory.assert_called_once()
    assert args.kv_transfer_config.kv_connector == "XavierConnector"
    assert args.kv_transfer_config.kv_role == "kv_both"


@pytest.mark.parametrize("backend", ["native", "lmcache"])
@pytest.mark.parametrize("world_size", [2, 3])
def test_lmcache_snapshot_replica_supports_pipeline_parallelism(
    engine, monkeypatch, world_size, backend
):
    module, factory = engine
    monkeypatch.setattr(module, "VLLM_VERSION", "0.34.0")
    args = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        max_num_inflight_kv_loads=None,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
    )
    module.XavierEngine.from_engine_args(
        args,
        xavier_config={
            "role": "hybrid",
            "rank": 1,
            "world_size": world_size,
            "cache_backend": {"name": backend},
        },
    )
    factory.assert_called_once()
    assert args.kv_transfer_config.kv_connector == "XavierConnector"
    assert args.kv_transfer_config.kv_role == "kv_both"
    assert args.max_num_inflight_kv_loads == (
        1 if backend == "lmcache" else (sys.maxsize if world_size > 2 else None)
    )


@pytest.mark.parametrize(
    ("vllm_version", "config", "parallel_options"),
    [
        ("0.32.0", {}, {}),
        ("0.34.0", {"shared_prefix": True}, {}),
        ("0.34.0", {"heterogeneous": True}, {}),
        ("0.34.0", {}, {"data_parallel_size": 2}),
        ("0.34.0", {}, {"prefill_context_parallel_size": 2}),
        ("0.34.0", {}, {"decode_context_parallel_size": 2}),
    ],
)
def test_xavier_pipeline_parallelism_rejects_unsupported_paths(
    engine, monkeypatch, vllm_version, config, parallel_options
):
    module, factory = engine
    monkeypatch.setattr(module, "VLLM_VERSION", vllm_version)
    args = SimpleNamespace(pipeline_parallel_size=2, **parallel_options)
    with pytest.raises(ValueError, match="TP/PP"):
        module.XavierEngine.from_engine_args(
            args,
            xavier_config={
                "role": "hybrid",
                "cache_backend": {"name": "lmcache"},
                **config,
            },
        )
    factory.assert_not_called()


@pytest.mark.parametrize(
    "xavier_config,recurrent",
    [
        ({"role": "decode"}, False),
        ({"role": "hybrid", "gpu_cache_bytes": 0}, False),
        ({"role": "hybrid", "gpu_cache_bytes": 1024}, False),
        ({"role": "hybrid", "cpu_prefix_cache": {"capacity_bytes": 1}}, False),
        ({"role": "hybrid", "shared_prefix": True}, False),
        ({"role": "hybrid", "heterogeneous": True}, False),
        ({"role": "hybrid"}, True),
    ],
)
def test_tensor_parallel_requires_shared_cpu_snapshots(
    engine, xavier_config, recurrent
):
    module, factory = engine
    module.VLLM_VERSION = "0.32.0"
    args = SimpleNamespace(
        tensor_parallel_size=2,
        create_model_config=lambda: SimpleNamespace(is_hybrid=recurrent),
    )
    with pytest.raises(ValueError, match="TP"):
        module.XavierEngine.from_engine_args(args, xavier_config=xavier_config)
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("scheduler_args", "world_size", "cache_options", "expected"),
    [
        ({}, 3, {"rank_address": "nixl://localhost:1"}, None),
        (
            {"max_num_inflight_kv_loads": None},
            3,
            {"rank_address": "nixl://localhost:1"},
            sys.maxsize,
        ),
        (
            {"max_num_inflight_kv_loads": 4},
            3,
            {"rank_address": "nixl://localhost:1"},
            4,
        ),
        (
            {"max_num_inflight_kv_loads": None},
            2,
            {"rank_address": "nixl://localhost:1"},
            None,
        ),
        ({"max_num_inflight_kv_loads": None}, 3, {}, sys.maxsize),
        ({"max_num_inflight_kv_loads": 0}, 3, {}, None),
        (
            {"max_num_inflight_kv_loads": None},
            3,
            {"cache_backend": {"name": "lmcache"}},
            1,
        ),
        (
            {"max_num_inflight_kv_loads": None},
            2,
            {"cache_backend": {"name": "lmcache"}},
            1,
        ),
        (
            {"max_num_inflight_kv_loads": 0},
            3,
            {"cache_backend": {"name": "lmcache"}},
            None,
        ),
    ],
)
def test_tensor_parallel_prefetch_default(
    engine, scheduler_args, world_size, cache_options, expected
):
    module, factory = engine
    module.VLLM_VERSION = "0.34.0" if scheduler_args else "0.32.0"
    args = SimpleNamespace(
        tensor_parallel_size=2,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
        **scheduler_args,
    )
    module.XavierEngine.from_engine_args(
        args,
        xavier_config={
            "role": "hybrid",
            "rank": 1,
            "world_size": world_size,
            **cache_options,
        },
    )
    factory.assert_called_once()
    assert getattr(args, "max_num_inflight_kv_loads", None) == expected
    assert hasattr(args, "max_num_inflight_kv_loads") == bool(scheduler_args)


@pytest.mark.parametrize(
    ("scheduler_args", "role", "gpu_cache_bytes", "expected"),
    [
        ({"max_num_inflight_kv_loads": None}, "hybrid", None, sys.maxsize),
        ({"max_num_inflight_kv_loads": 4}, "hybrid", None, 4),
        ({"max_num_inflight_kv_loads": 0}, "hybrid", None, None),
        ({}, "hybrid", None, None),
        ({"max_num_inflight_kv_loads": None}, "prefill", None, None),
        ({"max_num_inflight_kv_loads": None}, "hybrid", 1024, None),
    ],
)
def test_ordinary_replica_prefetch_default(
    engine, scheduler_args, role, gpu_cache_bytes, expected
):
    module, factory = engine
    module.VLLM_VERSION = "0.34.0" if scheduler_args else "0.32.0"
    args = SimpleNamespace(
        tensor_parallel_size=1,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
        **scheduler_args,
    )
    config = {"role": role, "rank": 1, "world_size": 2}
    if gpu_cache_bytes is not None:
        config["gpu_cache_bytes"] = gpu_cache_bytes
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    factory.assert_called_once()
    assert getattr(args, "max_num_inflight_kv_loads", None) == expected
    assert hasattr(args, "max_num_inflight_kv_loads") == bool(scheduler_args)


def test_gpu_path_rejects_legacy_before_engine_start(engine):
    module, factory = engine
    module.VLLM_VERSION = "0.7.3"
    with pytest.raises(RuntimeError, match="GPU transfer requires vLLM"):
        module.XavierEngine.from_engine_args(
            object(), xavier_config={"gpu_cache_bytes": 0}
        )
    factory.assert_not_called()


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("vllm_version", ["0.21.0", "0.22.0"])
@pytest.mark.parametrize("disable_hma", [None, True, False])
def test_hma_defaults_only_for_recurrent_models(
    engine, recurrent, vllm_version, disable_hma
):
    module, _ = engine
    module.VLLM_VERSION = vllm_version
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(is_hybrid=recurrent),
        disable_hybrid_kv_cache_manager=disable_hma,
    )
    module.XavierEngine.from_engine_args(args)
    expected = (
        False
        if recurrent and vllm_version == "0.21.0" and disable_hma is None
        else disable_hma
    )
    assert args.disable_hybrid_kv_cache_manager is expected
    assert args.enable_prefix_caching is (not recurrent)
    if recurrent:
        assert args.async_scheduling is False


@pytest.mark.parametrize("setting", ["enable_prefix_caching", "async_scheduling"])
def test_recurrent_rejects_unsupported_settings_before_start(engine, setting):
    module, factory = engine
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(is_hybrid=True),
        **{setting: True},
    )
    with pytest.raises(
        ValueError, match="enable_prefix_caching=False and async_scheduling=False"
    ):
        module.XavierEngine.from_engine_args(args)
    factory.assert_not_called()


@pytest.mark.parametrize("vllm_version", ["0.7.3", "0.10.2", "0.20.0"])
def test_lmcache_rejects_legacy_vllm_before_engine_start(engine, vllm_version):
    module, factory = engine
    module.VLLM_VERSION = vllm_version
    with pytest.raises(RuntimeError, match="LMCache backend requires vLLM V1"):
        module.XavierEngine.from_engine_args(
            SimpleNamespace(), xavier_config={"cache_backend": {"name": "lmcache"}}
        )
    factory.assert_not_called()


@pytest.fixture
def hybrid_prefix_config():
    return {
        "cpu_prefix_cache": {
            "address": "127.0.0.1:1234",
            "uid": b"shared-cache",
            "capacity_bytes": 512 * 1024**2,
        }
    }


@pytest.mark.parametrize("tp, pp", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.parametrize("flag", ["autoscaling_lmcache", "native_scale_in"])
@pytest.mark.parametrize(
    "runtime, architecture",
    [
        ("0.34.0", None),
        ("0.34.0", "Qwen3_5ForConditionalGeneration"),
        *[
            (runtime, architecture)
            for runtime in ("0.35.0", "0.36.0")
            for architecture in (
                None,
                "DeepseekV41ForCausalLM",
                "GlmMoeDsaForCausalLM",
                "Qwen3_5ForConditionalGeneration",
                "Qwen4ExpForConditionalGeneration",
            )
        ],
        ("0.35.0+cu130", "Qwen3_5ForConditionalGeneration"),
        ("0.36.0+cu130", "Qwen4MoeForConditionalGeneration"),
    ],
)
def test_replica_handoff_uses_only_shared_offload(
    engine, hybrid_prefix_config, monkeypatch, tp, pp, flag, runtime, architecture
):
    module, factory = engine
    module.VLLM_VERSION = runtime
    executors = SimpleNamespace(
        ScaleInMultiprocExecutor=object(),
        ScaleInUniProcExecutor=object(),
        QWEN_HYBRID_ARCHITECTURES=(architecture,),
    )
    monkeypatch.setattr(module, "import_module", lambda _: executors)
    args = SimpleNamespace(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        create_model_config=lambda: SimpleNamespace(
            architecture=architecture,
            is_hybrid=bool(architecture and architecture.startswith("Qwen")),
            is_multimodal_model=True,
            multimodal_config=SimpleNamespace(language_model_only=True),
            compute_hash=lambda: "model-hash",
        ),
    )
    config = {
        **hybrid_prefix_config,
        flag: True,
        "scale_in_path": "/test/scale-in",
    }
    module.XavierEngine.from_engine_args(args, xavier_config=config)

    assert args.enable_prefix_caching is True
    assert args.shutdown_timeout > 0
    if architecture and runtime == "0.34.0":
        assert args.mamba_cache_mode == "align"
    else:
        assert not hasattr(args, "mamba_cache_mode")
    assert args.distributed_executor_backend is (
        executors.ScaleInMultiprocExecutor
        if tp * pp > 1
        else executors.ScaleInUniProcExecutor
    )
    transfer = args.kv_transfer_config
    assert transfer.kv_connector == "OffloadingConnector"
    assert transfer.kv_load_failure_policy == "recompute"
    assert transfer.kv_connector_extra_config["spec_name"] == (
        "PaddedTieringSpec" if runtime.startswith("0.36") else "TieringOffloadingSpec"
    )
    assert (
        transfer.kv_connector_extra_config["xavier_scale_in_path"] == "/test/scale-in"
    )
    (tier,) = transfer.kv_connector_extra_config["secondary_tiers"]
    assert tier["uid"] == b"shared-cache"
    assert tier["model_hash"] == "model-hash"
    assert tier.get("native_scale_in", False) == (flag == "native_scale_in")
    factory.assert_called_once()


@pytest.mark.parametrize(
    "runtime, architecture, text_only, overrides, error",
    [
        ("0.34.0", "OtherHybrid", True, {}, "supported Qwen"),
        ("0.36.0", "OtherHybrid", True, {}, "supported Qwen"),
        ("0.34.0", "Qwen3_5MoeForCausalLM", False, {}, "language_model_only"),
        (
            "0.34.0",
            "Qwen3_5MoeForCausalLM",
            True,
            {"disable_hybrid_kv_cache_manager": True},
            "HMA",
        ),
        ("0.34.0", "Qwen3_5MoeForCausalLM", True, {"mamba_cache_mode": "all"}, "align"),
    ],
)
def test_hybrid_handoff_rejects_incompatible_layout(
    engine,
    hybrid_prefix_config,
    monkeypatch,
    runtime,
    architecture,
    text_only,
    overrides,
    error,
):
    module, factory = engine
    module.VLLM_VERSION = runtime
    monkeypatch.setattr(
        module,
        "import_module",
        lambda _: SimpleNamespace(QWEN_HYBRID_ARCHITECTURES=("Qwen3_5MoeForCausalLM",)),
    )
    model = SimpleNamespace(
        architecture=architecture,
        is_hybrid=True,
        is_multimodal_model=True,
        multimodal_config=SimpleNamespace(language_model_only=text_only),
    )
    with pytest.raises(ValueError, match=error) as exc:
        module.XavierEngine.from_engine_args(
            SimpleNamespace(create_model_config=lambda: model, **overrides),
            xavier_config={**hybrid_prefix_config, "native_scale_in": True},
        )
    assert "replica kv handoff" in str(exc.value).lower()
    factory.assert_not_called()


def test_scale_in_checkpoint_identity_survives_local_path_changes(
    engine, monkeypatch, tmp_path
):
    module, _ = engine
    monkeypatch.setattr(module, "XINFERENCE_CACHE_DIR", str(tmp_path / "fingerprints"))

    class ModelConfig:
        def __init__(self, path):
            self.model = self.tokenizer = str(path)
            self.hf_config = SimpleNamespace(_name_or_path=str(path))

        def compute_hash(self):
            return self.model, self.tokenizer, self.hf_config._name_or_path

    first, second = tmp_path / "worker-a", tmp_path / "worker-b"
    for root in (first, second):
        root.mkdir()
        (root / "model.safetensors").write_bytes(b"identical checkpoint")
        (root / "tokenizer.json").write_text("{}")

    left = ModelConfig(first)
    right = ModelConfig(second)
    expected = module._checkpoint_hashes(left)
    assert module._checkpoint_hashes(right) == expected
    assert right.hf_config._name_or_path == str(second)
    (second / "model.safetensors").write_bytes(b"different checkpoint")
    assert module._checkpoint_hashes(right) != expected

    a, b = first / "a.gguf", second / "renamed.gguf"
    a.write_bytes(b"same GGUF")
    b.write_bytes(a.read_bytes())
    link = second / "model.gguf"
    link.symlink_to(b)
    expected = module._checkpoint_hashes(ModelConfig(a))
    assert module._checkpoint_hashes(ModelConfig(link)) == expected
    b.write_bytes(b"different GGUF")
    assert module._checkpoint_hashes(ModelConfig(link)) != expected


@pytest.mark.parametrize(
    "vllm_version, overrides, error",
    [
        ("0.31.0", {}, "requires vLLM 0.34.x"),
        ("0.33.0", {}, "requires vLLM 0.34.x"),
        ("0.35.1", {}, r"0\.34\.x, 0\.35\.0 or 0\.36\.0"),
        ("0.35.0rc1", {}, "requires vLLM 0.34.x"),
        ("0.36.0rc1", {}, "requires vLLM 0.34.x"),
        ("0.36.1", {}, "requires vLLM 0.34.x"),
        ("0.34.0", {"enable_prefix_caching": False}, "requires prefix caching"),
        ("0.34.0", {"data_parallel_size": 2}, "DP=PCP=DCP=1"),
        ("0.34.0", {"prefix_caching_hash_algo": "xxhash"}, "sha256 or sha256_cbor"),
        ("0.34.0", {"kv_transfer_config": {}}, "separate KV offloading or transfer"),
    ],
)
@pytest.mark.parametrize("flag", ["autoscaling_lmcache", "native_scale_in"])
def test_replica_handoff_rejects_incompatible_engine(
    engine, hybrid_prefix_config, vllm_version, overrides, error, flag
):
    module, factory = engine
    module.VLLM_VERSION = vllm_version
    with pytest.raises(ValueError, match=error):
        module.XavierEngine.from_engine_args(
            SimpleNamespace(**overrides),
            xavier_config={**hybrid_prefix_config, flag: True},
        )
    factory.assert_not_called()


def test_hybrid_prefix_uses_vllm_offloading(engine, hybrid_prefix_config):
    module, factory = engine
    module.VLLM_VERSION = "0.32.0"
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(
            is_hybrid=True,
            is_multimodal_model=True,
            multimodal_config=SimpleNamespace(language_model_only=True),
            compute_hash=lambda: "model-hash",
        )
    )
    module.XavierEngine.from_engine_args(args, xavier_config=hybrid_prefix_config)

    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    transfer = args.kv_transfer_config
    assert transfer.kv_connector == "OffloadingConnector"
    assert transfer.kv_role == "kv_both"
    assert transfer.kv_load_failure_policy == "recompute"
    extra = transfer.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 512 * 1024**2
    assert extra["secondary_tiers"][0]["type"] == "XavierOffloadTier"
    assert extra["secondary_tiers"][0]["uid"] == b"shared-cache"
    factory.assert_called_once()


def test_hybrid_prefix_requires_new_vllm(engine, hybrid_prefix_config):
    module, factory = engine
    with pytest.raises(ValueError, match="vLLM >= 0.32.0"):
        module.XavierEngine.from_engine_args(
            object(), xavier_config=hybrid_prefix_config
        )
    factory.assert_not_called()


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"enable_prefix_caching": False}, "requires HMA and prefix caching"),
        ({"disable_hybrid_kv_cache_manager": True}, "requires HMA"),
        ({"speculative_config": {}}, "without speculation"),
        ({"mamba_cache_mode": "all"}, "mamba_cache_mode=align"),
        ({"kv_offloading_size": 1}, "separate KV offloading"),
        ({"kv_transfer_config": {}}, "separate KV offloading or transfer"),
    ],
)
def test_hybrid_prefix_rejects_incompatible_args(
    engine, hybrid_prefix_config, overrides, error
):
    module, factory = engine
    module.VLLM_VERSION = "0.32.0"
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(
            is_hybrid=True, is_multimodal_model=False
        ),
        **overrides,
    )
    with pytest.raises(ValueError, match=error) as exc:
        module.XavierEngine.from_engine_args(args, xavier_config=hybrid_prefix_config)
    assert "Xavier hybrid prefix sharing" in str(exc.value)
    factory.assert_not_called()


@pytest.mark.parametrize("cpu_fallback", [False, True])
def test_hybrid_prefix_prefers_gpu(engine, hybrid_prefix_config, cpu_fallback):
    module, factory = engine
    module.VLLM_VERSION = "0.32.0"
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(
            is_hybrid=True,
            is_multimodal_model=False,
            compute_hash=lambda: "model",
        )
    )
    config = {"role": "hybrid", "gpu_cache_bytes": 0, "world_size": 2}
    if cpu_fallback:
        config.update(hybrid_prefix_config)
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    transfer = args.kv_transfer_config
    assert args.async_scheduling is False
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    if cpu_fallback:
        assert transfer.kv_connector == "XavierHybridTieredConnector"
        assert [
            entry["kv_connector"]
            for entry in transfer.kv_connector_extra_config["connectors"]
        ] == ["XavierHybridGPUConnector", "OffloadingConnector"]
    else:
        assert transfer.kv_connector == "XavierHybridGPUConnector"
    assert transfer.kv_load_failure_policy == "recompute"
    factory.assert_called_once()


@pytest.mark.parametrize(
    ("world_size", "gpu_prefix", "cpu_fallback", "scheduler_args", "expected"),
    [
        (3, True, False, {"max_num_inflight_kv_loads": None}, sys.maxsize),
        (3, True, False, {"max_num_inflight_kv_loads": 0}, None),
        (3, True, False, {"max_num_inflight_kv_loads": 4}, 4),
        (2, True, False, {"max_num_inflight_kv_loads": None}, None),
        (3, True, True, {"max_num_inflight_kv_loads": None}, None),
        (3, False, True, {"max_num_inflight_kv_loads": None}, None),
        (3, True, False, {}, None),
    ],
)
def test_hybrid_gpu_prefetch_defaults_for_multi_replica_gpu_sharing(
    engine,
    hybrid_prefix_config,
    world_size,
    gpu_prefix,
    cpu_fallback,
    scheduler_args,
    expected,
):
    module, _ = engine
    module.VLLM_VERSION = "0.34.0" if scheduler_args else "0.32.0"
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(
            is_hybrid=True, is_multimodal_model=False, compute_hash=lambda: "model"
        ),
        **scheduler_args,
    )
    config = {"role": "hybrid", "world_size": world_size}
    if gpu_prefix:
        config["gpu_cache_bytes"] = 0
    if cpu_fallback:
        config.update(hybrid_prefix_config)
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    assert getattr(args, "max_num_inflight_kv_loads", None) == expected
    assert hasattr(args, "max_num_inflight_kv_loads") == bool(scheduler_args)


def test_hybrid_cpu_fallback_accepts_vllm_config_without_compute_hash(
    engine, hybrid_prefix_config, monkeypatch
):
    module, _ = engine
    module.VLLM_VERSION = "0.34.0"
    model = SimpleNamespace(is_hybrid=True, is_multimodal_model=False)
    hash_config = Mock(return_value="model")
    monkeypatch.setitem(
        sys.modules, "vllm.config.utils", SimpleNamespace(hash_config=hash_config)
    )
    args = SimpleNamespace(create_model_config=lambda: model)
    config = {**hybrid_prefix_config, "gpu_cache_bytes": 0, "world_size": 2}
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    child = args.kv_transfer_config.kv_connector_extra_config["connectors"][1]
    assert (
        child["kv_connector_extra_config"]["secondary_tiers"][0]["model_hash"]
        == "model"
    )
    hash_config.assert_called_once_with(model)


@pytest.mark.parametrize(
    ("backend", "explicit_unit", "nnodes", "expected"),
    [
        (None, None, 1, "XavierHybridUniProcExecutor"),
        ("uni", None, 1, "XavierHybridUniProcExecutor"),
        ("mp", None, 1, "XavierHybridMultiprocExecutor"),
        ("uni", 64, 1, "uni"),
        ("ray", None, 1, "ray"),
        ("mp", None, 2, "mp"),
    ],
)
def test_hybrid_gpu_defaults_preserve_executor_and_explicit_overrides(
    engine, backend, explicit_unit, nnodes, expected
):
    module, _ = engine
    module.VLLM_VERSION = "0.32.0"
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(
            is_hybrid=True, is_multimodal_model=False
        ),
        distributed_executor_backend=backend,
        prefix_match_unit=explicit_unit,
        nnodes=nnodes,
    )
    module.XavierEngine.from_engine_args(
        args, xavier_config={"role": "hybrid", "gpu_cache_bytes": 0, "world_size": 3}
    )
    assert args.distributed_executor_backend.rsplit(".", 1)[-1] == expected
    assert args.prefix_match_unit == explicit_unit


@pytest.mark.parametrize("vllm_version", ["0.32.0", "0.34.0"])
def test_single_replica_zero_budget_accepts_supported_non_hybrid(engine, vllm_version):
    module, factory = engine
    module.VLLM_VERSION = vllm_version
    args = SimpleNamespace(create_model_config=lambda: SimpleNamespace(is_hybrid=False))
    config = {"role": "hybrid", "gpu_cache_bytes": 0, "world_size": 2}
    if vllm_version == "0.32.0":
        with pytest.raises(ValueError, match="ordinary single replica"):
            module.XavierEngine.from_engine_args(args, xavier_config=config)
        factory.assert_not_called()
        return
    module.XavierEngine.from_engine_args(
        args,
        xavier_config=config,
    )
    factory.assert_called_once()


def test_xavier_prebuilds_tokenizers_only_for_supported_tp_lmcache(engine, monkeypatch):
    module, _ = engine
    xavier = {"cache_backend": {"name": "lmcache"}}
    config = {"tensor_parallel_size": 2}
    module.configure_tokenizer_pool(config, xavier)
    assert "renderer_num_workers" not in config  # Old vLLM.
    monkeypatch.setattr(
        module, "AsyncEngineArgs", SimpleNamespace(renderer_num_workers=1)
    )
    for changes in (
        {"tensor_parallel_size": 1},
        {"skip_tokenizer_init": True},
        {"runner": "pooling"},
    ):
        other = dict(config, **changes)
        module.configure_tokenizer_pool(other, xavier)
        assert "renderer_num_workers" not in other
    module.configure_tokenizer_pool(config, {})
    assert "renderer_num_workers" not in config
    module.configure_tokenizer_pool(config, xavier)
    assert config["renderer_num_workers"] == 4
    config["renderer_num_workers"] = 1
    module.configure_tokenizer_pool(config, xavier)
    assert config["renderer_num_workers"] == 1


@pytest.mark.parametrize(
    "version,limit,expected",
    [
        ("0.34.0", None, sys.maxsize),
        ("0.35.0", None, 1),
        ("0.35.0", 0, None),
        ("0.35.0", 1, 1),
        ("0.35.0", 4, 4),
    ],
)
def test_snapshot_receive_budget(engine, monkeypatch, version, limit, expected):
    module, factory = engine
    module.VLLM_VERSION = version
    monkeypatch.setattr(module.sys, "platform", "linux")
    args = SimpleNamespace(
        tensor_parallel_size=1,
        max_num_inflight_kv_loads=limit,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
    )
    config = {"role": "hybrid", "rank": 1, "world_size": 3}
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    factory.assert_called_once()
    assert args.max_num_inflight_kv_loads == expected


@pytest.mark.parametrize(
    "value,limit,expected",
    [
        (None, None, None),
        ("0", None, 0),
        ("32", None, 32 << 20),
        ("64", 1, 64 << 20),
        ("bad", 4, None),
    ],
)
def test_snapshot_threshold_env(engine, monkeypatch, value, limit, expected):
    module, _ = engine
    module.VLLM_VERSION = "0.35.0"
    monkeypatch.setattr(module.sys, "platform", "linux")
    key = "XINFERENCE_XAVIER_ASYNC_SNAPSHOT_THRESHOLD_MIB"
    if value is not None:
        monkeypatch.setenv(key, value)
    args = SimpleNamespace(
        max_num_inflight_kv_loads=limit,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
    )
    config = {"role": "hybrid", "rank": 1, "world_size": 3}
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    monkeypatch.setenv(key, "123")
    extra = args.kv_transfer_config.kv_connector_extra_config["xavier_config"]
    assert extra.get("async_snapshot_threshold_bytes") == expected
    assert "async_snapshot_threshold_bytes" not in config


@pytest.mark.parametrize("value", ["", "-1", "1.5", "32MiB"])
def test_invalid_snapshot_threshold_env(engine, monkeypatch, value):
    module, factory = engine
    module.VLLM_VERSION = "0.35.0"
    monkeypatch.setattr(module.sys, "platform", "linux")
    key = "XINFERENCE_XAVIER_ASYNC_SNAPSHOT_THRESHOLD_MIB"
    monkeypatch.setenv(key, value)
    args = SimpleNamespace(
        max_num_inflight_kv_loads=None,
        create_model_config=lambda: SimpleNamespace(is_hybrid=False),
    )
    with pytest.raises(ValueError, match=key):
        module.XavierEngine.from_engine_args(args, xavier_config={"world_size": 3})
    factory.assert_not_called()


@pytest.mark.parametrize("with_cpu", [True, False])
def test_hybrid_v035_keeps_native_executor(engine, hybrid_prefix_config, with_cpu):
    module, _ = engine
    module.VLLM_VERSION = "0.35.0"
    args = SimpleNamespace(
        create_model_config=lambda: SimpleNamespace(
            is_hybrid=True, is_multimodal_model=False, compute_hash=lambda: "model"
        ),
        prefix_match_unit=None,
        distributed_executor_backend="uni",
    )
    config = dict(role="hybrid", gpu_cache_bytes=0, world_size=3)
    if with_cpu:
        config.update(hybrid_prefix_config)
    module.XavierEngine.from_engine_args(args, xavier_config=config)
    assert args.distributed_executor_backend == "uni"
    assert args.prefix_match_unit is None
    assert not hasattr(args, "mamba_cache_mode")
