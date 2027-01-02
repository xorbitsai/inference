# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ..runtime import create_runtime


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("authenticated", [False, True])
def test_runtime_children_inherit_canonical_jit_cache(
    tmp_path, monkeypatch, relative, authenticated
):
    # SGLang records transient staging files as dependencies under symlinked roots.
    physical = tmp_path / "physical"
    physical.mkdir()
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(physical, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    monkeypatch.chdir(tmp_path)
    configured = Path("linked/jit") if relative else linked / "jit"
    monkeypatch.setenv("SGLANG_JIT_CACHE_DIR", str(configured))
    config = {"dtype": "float16"}
    if authenticated:
        config["api_key"] = "credential"
        monkeypatch.setitem(
            sys.modules,
            "sglang.lang.backend",
            SimpleNamespace(runtime_endpoint=SimpleNamespace(RuntimeEndpoint=object)),
        )

    def runtime(**kwargs):
        assert kwargs == config
        return subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import os; print(os.environ['SGLANG_JIT_CACHE_DIR'])",
            ],
            text=True,
            timeout=30,
        ).strip()

    assert create_runtime(runtime, **config) == str(physical / "jit")
    assert not (physical / "jit").exists()


@pytest.mark.parametrize("configured", [None, "", "~/.cache/sglang/jit"])
def test_runtime_default_jit_cache_is_expanded(monkeypatch, configured):
    if configured is None:
        # Track the absent key so teardown also restores direct runtime writes.
        monkeypatch.setenv("SGLANG_JIT_CACHE_DIR", "unused")
        monkeypatch.delenv("SGLANG_JIT_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("SGLANG_JIT_CACHE_DIR", configured)
    expected = str((Path.home() / ".cache" / "sglang" / "jit").resolve())
    assert create_runtime(lambda: os.environ.get("SGLANG_JIT_CACHE_DIR")) == expected


@pytest.mark.parametrize("managed_config", ["_xavier_cache_config", "_nixl_config"])
def test_native_lmcache_rejects_managed_cache_before_runtime_import(managed_config):
    from ..core import SGLANGModel

    model = object.__new__(SGLANGModel)
    model._model_config = {"enable_lmcache": True, managed_config: {}}
    with pytest.raises(
        ValueError, match="native LMCache requires a replica without Xavier or P/D"
    ):
        model.load()


def test_minicpm5_sglang_uses_native_config_for_compatibility(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "_virtual_env_allows_missing_sglang", lambda: True)
    module = "sglang.srt.configs.minicpm5"
    monkeypatch.setitem(sys.modules, module, None)

    assert core._minicpm5_moe_runtime_error() is None
    assert "native MiniCPM5 MoE" in core._minicpm5_moe_runtime_error(
        allow_virtual_env=False
    )
    monkeypatch.setitem(
        sys.modules,
        module,
        SimpleNamespace(MiniCPM5Config=SimpleNamespace(model_type="minicpm5_moe")),
    )
    assert core._minicpm5_moe_runtime_error(allow_virtual_env=False) is None


@pytest.mark.parametrize(
    "requested, expected", [(None, False), (False, False), (True, True)]
)
def test_minicpm5_sglang_weight_cache_requires_opt_in(requested, expected):
    from ... import BUILTIN_LLM_FAMILIES
    from ..core import SGLANGChatModel

    family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "MiniCPM5-15B-A2.5B"
    )
    model = SGLANGChatModel(
        "minicpm5-rep0",
        family,
        "/model",
        {"enable_weight_cache": requested},
    )
    assert model._weight_cache_option is expected


@pytest.mark.parametrize(
    "name,version",
    [
        ("qwen3", "0.5.23"),
        ("qwen4-35b-a3b", "0.5.6.post3.dev15657+gb69214f35e"),
        ("qwen4-35b-a3b", "0.5.23.dev1+gb69214f"),
    ],
)
def test_scale_in_runtime_without_weight_cache(tmp_path, monkeypatch, name, version):
    import json
    from unittest.mock import Mock

    from ... import BUILTIN_LLM_FAMILIES
    from .. import core, kv_handoff, kv_rank, runtime

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == name)
    config = {"model_type": "qwen3"}
    model_cls = core.SGLANGChatModel
    if name == "qwen4-35b-a3b":
        model_cls = core.SGLANGVisionModel
        monkeypatch.setattr(core, "XINFERENCE_TRUST_REMOTE_CODE", True)
        config = dict(
            model_type="qwen4_moe",
            architectures=["Qwen4MoeForConditionalGeneration"],
            text_config=dict(
                num_hidden_layers=4,
                layer_types=["linear_attention"] * 3 + ["full_attention"],
                indexer_compress_ratio=4,
            ),
        )
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    model = model_cls(
        f"{name}-rep0",
        family,
        str(tmp_path),
        {"enable_weight_cache": False, "tp_size": 2},
    )
    model.set_xavier_config(
        dict(
            native_scale_in=True,
            cpu_prefix_cache={"uid": "cache", "address": "a", "replicas": 2},
            scale_in_path=str(tmp_path / "command"),
        )
    )
    registry = Mock()
    monkeypatch.setitem(
        sys.modules, "sglang", SimpleNamespace(__version__=version, Runtime=object)
    )
    # Keep already imported SRT plugins out of this stub runtime.
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.plugins.hook_registry",
        SimpleNamespace(
            HookRegistry=registry, HookType=SimpleNamespace(AROUND="around")
        ),
    )
    monkeypatch.delenv(kv_handoff.GENERATION, raising=False)
    monkeypatch.delenv(kv_handoff.SCALE_IN, raising=False)
    monkeypatch.setattr(core.multiprocessing, "set_start_method", Mock())
    monkeypatch.setattr(core, "get_next_port", lambda: 30201)
    monkeypatch.setattr(runtime, "prepare_jit_cache", Mock())
    monkeypatch.setattr(kv_handoff, "entry_points", lambda group: [])
    with pytest.raises(RuntimeError, match="requires the Xinference KV plugin"):
        kv_handoff.start_runtime(model, lambda: pytest.fail("plugin is missing"))

    def launch(*args, **kwargs):
        assert os.environ[kv_handoff.SCALE_IN] == str(tmp_path)
        assert kv_handoff.GENERATION not in os.environ
        if name == "qwen4-35b-a3b":
            assert kwargs["hicache_mem_layout"] == "page_first"
            assert kwargs["page_size"] == kwargs["mamba_track_interval"] == 64
            assert "triton_attention_reduce_in_fp32" not in kwargs
        kv_handoff.register()
        return object()

    monkeypatch.setattr(runtime, "create_runtime", launch)
    monkeypatch.setattr(
        kv_handoff,
        "entry_points",
        lambda group: [SimpleNamespace(name=kv_handoff.PLUGIN)],
    )
    model.load()
    registry.register.assert_called_once_with(
        "sglang.srt.managers.scheduler.Scheduler.set_internal_state",
        kv_rank._dispatch,
        "around",
    )
    assert kv_handoff.SCALE_IN not in os.environ
