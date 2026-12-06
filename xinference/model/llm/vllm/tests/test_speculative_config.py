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

from types import SimpleNamespace

import pytest
from packaging import version


@pytest.fixture(autouse=True)
def supported_transformers_version(monkeypatch):
    from .. import core

    monkeypatch.setattr(
        core, "_get_transformers_version", lambda: version.parse("5.8.0")
    )


def _model(model_name="gemma-4", model_size=26):
    from ..core import VLLMModel

    model = object.__new__(VLLMModel)
    model.model_uid = "test-model-0"
    model.model_family = SimpleNamespace(model_name=model_name)
    model.model_spec = SimpleNamespace(model_size_in_billions=model_size)
    return model


def test_drafter_becomes_speculative_config(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    model_config = {
        "draft_model_path": "/cache/gemma-4-draft",
        "gpu_memory_utilization": 0.9,
    }

    _model()._apply_draft_model(model_config)

    assert model_config["speculative_config"] == {
        "method": "mtp",
        "model": "/cache/gemma-4-draft",
        "num_speculative_tokens": 4,
    }
    # the engine-neutral options must not reach AsyncEngineArgs
    assert "draft_model_path" not in model_config
    assert "num_speculative_tokens" not in model_config
    assert model_config["gpu_memory_utilization"] == 0.9


@pytest.mark.parametrize(
    ("model_size", "expected"),
    [
        (2, 2),
        (4, 4),
        (12, 4),
        (26, 4),
        (31, 4),
    ],
)
def test_gemma_4_recipe_default_by_size(monkeypatch, model_size, expected):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    model_config = {"draft_model_path": "/cache/draft"}

    _model(model_size=model_size)._apply_draft_model(model_config)

    assert model_config["speculative_config"]["num_speculative_tokens"] == expected


def test_other_mtp_family_keeps_generic_default(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    model_config = {"draft_model_path": "/cache/draft"}

    _model(model_name="other-mtp")._apply_draft_model(model_config)

    assert model_config["speculative_config"]["num_speculative_tokens"] == 1


def test_num_speculative_tokens_is_honored(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    # the Web UI submits additional parameters as strings
    model_config = {"draft_model_path": "/cache/draft", "num_speculative_tokens": "3"}

    _model()._apply_draft_model(model_config)

    assert model_config["speculative_config"]["num_speculative_tokens"] == 3


def test_explicit_speculative_config_wins(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    explicit = {"method": "ngram", "num_speculative_tokens": 5}
    model_config = {"draft_model_path": "/cache/draft", "speculative_config": explicit}

    _model()._apply_draft_model(model_config)

    assert model_config["speculative_config"] is explicit
    assert "draft_model_path" not in model_config


def test_old_vllm_is_rejected(monkeypatch):
    # 0.21 treats an assistant checkpoint as a generic draft model and fails to
    # initialize against a multimodal target; fail with a readable message
    # instead of letting vLLM crash deep inside engine startup.
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.21.0"))
    model_config = {"draft_model_path": "/cache/draft"}

    with pytest.raises(ValueError, match="needs vllm>=0.22.0"):
        _model()._apply_draft_model(model_config)


def test_old_transformers_is_rejected(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(
        core, "_get_transformers_version", lambda: version.parse("5.7.0")
    )
    model_config = {"draft_model_path": "/cache/draft"}

    with pytest.raises(ValueError, match="needs transformers>=5.8.0"):
        _model()._apply_draft_model(model_config)


def test_no_drafter_is_a_noop(monkeypatch):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    model_config = {"gpu_memory_utilization": 0.9}

    _model()._apply_draft_model(model_config)

    assert model_config == {"gpu_memory_utilization": 0.9}


def _model_for_config(architecture="DeepseekV4ForCausalLM", model_path=None):
    from ...llm_family import LLMFamilyV2

    model = _model(model_name="DeepSeek-V4-Flash-0731", model_size=304)
    model.model_family = LLMFamilyV2(
        version=2,
        model_name="DeepSeek-V4-Flash-0731",
        model_lang=["en"],
        model_ability=["chat"],
        model_specs=[],
        architectures=[architecture],
    )
    model.model_spec = SimpleNamespace(model_size_in_billions=304, model_format="fp8")
    model._device_count = 1
    model._n_worker = 1
    model._address = None
    model._shard = 0
    if model_path is not None:
        # An empty checkpoint directory: no config.json keeps the FP8 default.
        model.model_path = str(model_path)
    return model


@pytest.mark.parametrize("npu_available", [False, True])
@pytest.mark.parametrize("configured", [256, 128])
def test_deepseek_v4_preserves_explicit_block_size(
    monkeypatch, tmp_path, npu_available, configured
):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(core, "is_npu_available", lambda: npu_available)

    model_config = _model_for_config(model_path=tmp_path)._sanitize_model_config(
        {"block_size": configured}
    )

    assert model_config["block_size"] == configured


@pytest.mark.parametrize(
    ("npu_available", "expected"),
    [(False, 256), (True, 128)],
)
def test_deepseek_v4_uses_platform_block_size_by_default(
    monkeypatch, tmp_path, npu_available, expected
):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(core, "is_npu_available", lambda: npu_available)

    model_config = _model_for_config(model_path=tmp_path)._sanitize_model_config({})

    assert model_config["block_size"] == expected


@pytest.mark.parametrize("npu_available", [False, True])
def test_regular_model_keeps_block_size_16_default(
    monkeypatch, tmp_path, npu_available
):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(core, "is_npu_available", lambda: npu_available)

    model_config = _model_for_config(
        "LlamaForCausalLM", model_path=tmp_path
    )._sanitize_model_config({})

    assert model_config["block_size"] == 16


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"],
)
def test_mla_model_lets_vllm_choose_block_size(monkeypatch, tmp_path, architecture):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(core, "is_npu_available", lambda: False)
    model = _model_for_config(architecture, model_path=tmp_path)

    # A block size of 16 rules out every sparse MLA attention backend in vLLM
    # and the preferred dense MLA ones, so leave the choice to vLLM.
    assert "block_size" not in model._sanitize_model_config({})
    assert model._sanitize_model_config({"block_size": 64})["block_size"] == 64


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"],
)
@pytest.mark.parametrize(
    ("attr", "kv_sharing_config"),
    [
        ("_xavier_config", {"role": "prefill", "gpu_cache_bytes": 0}),
        ("_xavier_config", {"role": "decode", "gpu_cache_bytes": 0}),
        ("_xavier_config", {"role": "hybrid", "block_tracker_uid": "tracker"}),
        ("_nixl_config", {"role": "decode"}),
    ],
)
@pytest.mark.parametrize(
    "launch_config", [{}, {"block_size": None}], ids=["omitted", "null"]
)
def test_mla_replicas_sharing_kv_get_a_common_block_size(
    monkeypatch, tmp_path, architecture, attr, kv_sharing_config, launch_config
):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(core, "is_npu_available", lambda: False)
    model = _model_for_config(architecture, model_path=tmp_path)
    setattr(model, attr, kv_sharing_config)

    # vLLM's own choice differs between GPUs (16 on Hopper with FlashAttention
    # MLA, 32 on Blackwell with FlashInfer MLA), which breaks KV handoff.
    assert model._sanitize_model_config(dict(launch_config))["block_size"] == 64
    assert model._sanitize_model_config({"block_size": 32})["block_size"] == 32


@pytest.mark.parametrize(
    "launch_config", [{}, {"block_size": None}], ids=["omitted", "null"]
)
def test_mla_replicas_sharing_kv_keep_npu_default_block_size(
    monkeypatch, tmp_path, launch_config
):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.22.0"))
    monkeypatch.setattr(core, "is_npu_available", lambda: True)
    model = _model_for_config("DeepseekV3ForCausalLM", model_path=tmp_path)
    model._xavier_config = {"role": "prefill", "gpu_cache_bytes": 0}

    assert model._sanitize_model_config(dict(launch_config))["block_size"] == 16


@pytest.mark.parametrize("vllm_version", ["0.8.5", "0.10.2"])
@pytest.mark.parametrize(
    ("launch_config", "expected"),
    [({}, 16), ({"block_size": None}, 16), ({"block_size": 32}, 32)],
    ids=["omitted", "null", "explicit"],
)
def test_mla_legacy_xavier_keeps_supported_block_size(
    monkeypatch, tmp_path, vllm_version, launch_config, expected
):
    from .. import core

    monkeypatch.setattr(core, "VLLM_VERSION", version.parse(vllm_version))
    monkeypatch.setattr(core, "is_npu_available", lambda: False)
    model = _model_for_config("DeepseekV3ForCausalLM", model_path=tmp_path)
    model._xavier_config = {"role": "hybrid", "block_tracker_uid": "tracker"}

    assert model._sanitize_model_config(dict(launch_config))["block_size"] == expected
