# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# CI: linux
import sys
from contextvars import Context
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from ....core.worker import _apply_model_environment_defaults
from ...core import create_model_instance
from ...utils import (
    generate_model_file_names_with_quantization_parts,
    get_engine_params_by_name_with_virtual_env,
    virtualenv_discovery_var,
)
from ..cache_manager import LLMCacheManager
from ..core import chat_context_var, create_llm_model_instance
from ..llama_cpp import core as llama_cpp
from ..llm_family import (
    LLM_ENGINES,
    check_engine_by_spec_parameters_with_virtual_env,
    match_llm,
)
from ..mlx import core as mlx
from ..qwen4 import QWEN4_MOE_ARCHITECTURE, qwen4_prompt_ids
from ..reasoning_controls import normalize_reasoning_controls
from ..sglang import core as sglang
from ..transformers.core import PytorchChatModel
from ..vllm import core as vllm

MODEL = "qwen4-35b-a3b"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"zip": {"type": "string"}}},
        },
    },
]


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize(
    "fmt,quant,suffix", [("pytorch", "none", ""), ("fp8", "FP8", "-FP8")]
)
def test_builtin_registration(hub, fmt, quant, suffix):
    family = match_llm(MODEL, fmt, 35, quant, hub)
    assert family.architectures == [QWEN4_MOE_ARCHITECTURE]
    assert family.context_length == 1048576
    assert family.model_specs[0].model_id == f"Qwen/Qwen4-35B-A3B{suffix}"
    assert family.chat_tool_parser_group == "qwen"
    assert PytorchChatModel.match_json(family, family.model_specs[0], quant)[0] is False


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize(
    "quantization,suffix,needs_trust",
    [
        ("3bit", "3bit", False),
        ("4bit", "4bit", False),
        ("6bit", "6bit", False),
        ("8bit", "8bit", False),
        ("3bit-text", "3bit-text", False),
        ("4bit-text", "4bit-text", False),
        ("6bit-text", "6bit-text", False),
        ("oQ2.5e", "oQ2.5e-mtp", False),
        ("oQ3e", "oQ3e-mtp", True),
        ("oQ4e", "oQ4e-mtp", True),
        ("oQ5e", "oQ5e-mtp", True),
        ("oQ6e", "oQ6e-mtp", True),
        ("oQ8e", "oQ8e-mtp", True),
        ("affine8", "affine8-mtp", True),
    ],
)
def test_mlx_registration_matches_vision_engine(
    monkeypatch, quantization, suffix, needs_trust, hub
):
    family = match_llm(MODEL, "mlx", 35, quantization, hub)
    assert family is not None
    [spec] = family.model_specs
    assert spec.model_hub == hub
    assert spec.model_id == f"mlx-community/Qwen4-35B-A3B-{suffix}"
    assert spec.environment_variables == (
        {"XINFERENCE_TRUST_REMOTE_CODE": "1"} if needs_trust else None
    )
    assert ("vision" in family.model_ability) is not suffix.endswith("-text")
    assert family.virtualenv is not None
    assert 'mlx-vlm>=0.8.5 ; #engine# == "MLX"' in family.virtualenv.packages
    assert 'torchvision ; #engine# == "MLX"' in family.virtualenv.packages

    monkeypatch.setattr(mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mlx.platform, "processor", lambda: "arm")
    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "MLX", MODEL, "mlx", 35, quantization, llm_family=family
        )
        is mlx.MLXVisionModel
    )


@pytest.mark.parametrize("preferred_hub", ["huggingface", "modelscope"])
def test_mlx_cache_only_uses_configured_hub(monkeypatch, tmp_path, preferred_hub):
    monkeypatch.setenv("XINFERENCE_MODEL_SRC", preferred_hub)
    monkeypatch.setattr(mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mlx.platform, "processor", lambda: "arm")
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(LLMCacheManager, "cache", cache)
    model = create_model_instance(
        model_uid=MODEL,
        model_type="LLM",
        model_name=MODEL,
        model_engine="MLX",
        model_format="mlx",
        model_size_in_billions=35,
        quantization="4bit-text",
        enable_virtual_env=True,
        _xinference_cache_only=True,
    )
    assert model.model_spec.model_hub == preferred_hub
    cache.assert_called_once()


@pytest.mark.parametrize("quantization", ["3bit-text", "4bit-text", "6bit-text"])
def test_mlx_text_checkpoint_uses_vision_adapter_without_native_registration(
    monkeypatch, quantization
):
    monkeypatch.setattr(mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mlx.platform, "processor", lambda: "arm")
    monkeypatch.setitem(LLM_ENGINES, MODEL, {})
    family = match_llm(MODEL, "mlx", 35, quantization, "modelscope")

    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "MLX", MODEL, "mlx", 35, quantization, llm_family=family
        )
        is mlx.MLXVisionModel
    )


@pytest.mark.parametrize("ability", ["chat", "generate"])
def test_custom_mlx_text_checkpoint_uses_vision_adapter_on_cold_worker(
    monkeypatch, ability
):
    from .. import custom

    monkeypatch.setattr(mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mlx.platform, "processor", lambda: "arm")
    model_name = "custom-mlx-text-checkpoint"
    family = match_llm(MODEL, "mlx", 35, "4bit-text", "modelscope").copy(deep=True)
    family.model_name = model_name
    family.model_family = None
    family.architectures = ["Qwen3_5ForConditionalGeneration"]
    family.model_ability = [ability, "vision"]
    family.is_builtin = False
    family.model_specs[0].model_id = "example/custom-mlx-text-checkpoint"
    monkeypatch.setattr(custom, "get_user_defined_llm_families", lambda: [family])
    monkeypatch.setitem(LLM_ENGINES, model_name, {})
    matched = match_llm(model_name, "mlx", 35, "4bit-text", "modelscope")

    assert matched.model_ability == [ability]
    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "MLX", model_name, "mlx", 35, "4bit-text", llm_family=matched
        )
        is mlx.MLXVisionModel
    )


def test_mlx_text_checkpoint_rejects_images():
    family = match_llm(MODEL, "mlx", 35, "4bit-text", "modelscope")
    model = mlx.MLXVisionModel(MODEL, family, "/checkpoint", {})
    model.prepare_parse_reasoning_content(True, enable_thinking=False)

    with pytest.raises(ValueError, match="accepts text only"):
        Context().run(
            model._prepare_chat_inputs,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        }
                    ],
                }
            ],
            None,
        )


@pytest.mark.parametrize("stream", [False, True])
def test_mlx_generate_only_text_checkpoint_accepts_completion_prompt(
    monkeypatch, stream
):
    family = match_llm(MODEL, "mlx", 35, "4bit-text", "modelscope").copy(deep=True)
    family.model_ability = ["generate"]
    model = mlx.MLXVisionModel("generate-only", family, "/checkpoint", {})
    tokenizer = SimpleNamespace(encode=Mock(return_value=[10, 20]), eos_token_id=99)
    model._model = object()
    model._tokenizer = tokenizer
    model._processor = tokenizer
    mx = SimpleNamespace(array=np.asarray)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(prepare_inputs=Mock()))
    monkeypatch.setattr(model, "_run_on_mlx_thread", lambda fn, *args: fn(*args))
    generate = Mock(return_value=iter([SimpleNamespace(token=30, text=" world")]))
    monkeypatch.setattr(model, "_generate_stream_inner", generate)

    response = model.generate("Hello", {"stream": stream, "max_tokens": 1})
    chunks = list(response) if stream else [response]

    assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == " world"
    tokenizer.encode.assert_called_once_with("Hello")
    input_ids, pixels, mask, _ = generate.call_args.kwargs["prompt_token_ids"]
    assert input_ids.tolist() == [[10, 20]]
    assert pixels is None
    assert mask is None


def test_mlx_oqh_checkpoint_reports_required_runtime(tmp_path):
    family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    (tmp_path / "config.json").write_text(
        '{"omlx_oqh": {"version": 1}}', encoding="utf-8"
    )
    model = mlx.MLXVisionModel(MODEL, family, str(tmp_path), {})
    with pytest.raises(ValueError, match="requires the oMLX runtime"):
        model._load_model()


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize("quantization", ["Q2_K", "Q4_K_M", "Q8_0"])
def test_qwen4_gguf_files(quantization, hub):
    projector = "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
    family = match_llm(MODEL, "ggufv2", 35, quantization, hub)
    [spec] = family.model_specs
    assert spec.model_hub == hub
    assert spec.model_id == "ggml-org/Qwen4-35B-A3B-GGUF"
    assert spec.multimodal_projectors == [projector]
    filenames, _, split = generate_model_file_names_with_quantization_parts(
        spec, projector
    )
    assert split
    assert filenames == [
        f"Qwen4-35B-A3B-{quantization}-{part:05d}-of-00003.gguf" for part in range(1, 4)
    ] + [projector]


@pytest.mark.parametrize("fmt,quant", [("mlx", "oQ4e"), ("ggufv2", "Q4_K_M")])
def test_mlx_and_gguf_match_default_hub(monkeypatch, fmt, quant):
    # Without a hub choice, a worker outside mainland China uses Hugging Face.
    monkeypatch.setenv("XINFERENCE_MODEL_SRC", "huggingface")
    family = match_llm(MODEL, fmt, 35, quant)
    assert family is not None
    assert family.model_specs[0].model_hub == "huggingface"


def test_llama_cpp_virtualenv_selects_gguf_and_checks_runtime(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "xllamacpp", SimpleNamespace(__version__="2026.12.12950")
    )
    monkeypatch.setitem(LLM_ENGINES, MODEL, {})
    engine = llama_cpp.XllamaCppModel
    family = match_llm(MODEL, "ggufv2", 35, "Q4_K_M", "modelscope")
    [spec] = family.model_specs

    available = get_engine_params_by_name_with_virtual_env("LLM", MODEL, True)
    available_gguf = available["llama.cpp"]
    assert {spec["model_format"] for spec in available_gguf} == {"ggufv2"}
    assert {quant for spec in available_gguf for quant in spec["quantizations"]} == {
        "Q2_K",
        "Q4_K_M",
        "Q8_0",
    }
    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "llama.cpp", MODEL, "ggufv2", 35, "Q4_K_M", llm_family=family
        )
        is engine
    )
    with pytest.raises(ValueError, match=r"cannot be run on engine llama\.cpp"):
        check_engine_by_spec_parameters_with_virtual_env(
            "llama.cpp", MODEL, "fp8", 35, "FP8"
        )

    context = Context()
    context.run(virtualenv_discovery_var.set, False)
    match = context.run(engine.match_json, family, spec, "Q4_K_M")
    assert match[0] is False
    assert "xllamacpp >= 2026.12.13007" in match[1]
    monkeypatch.setattr(sys.modules["xllamacpp"], "__version__", "2026.12.13007")
    assert context.run(engine.match_json, family, spec, "Q4_K_M") is True


def test_mlx_qwen4_can_prepare_checkpoint_before_model_environment(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mlx.platform, "processor", lambda: "arm")
    monkeypatch.setattr(mlx, "XINFERENCE_TRUST_REMOTE_CODE", False)
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(LLMCacheManager, "cache", cache)
    options = dict(
        model_uid=MODEL,
        model_name=MODEL,
        model_engine="MLX",
        model_format="mlx",
        model_size_in_billions=35,
        quantization="oQ4e",
        download_hub="modelscope",
        enable_virtual_env=True,
    )
    assert isinstance(
        create_llm_model_instance(**options, _xinference_cache_only=True),
        mlx.MLXVisionModel,
    )
    model = create_llm_model_instance(**options)
    assert "trust_remote_code" not in model._model_config
    assert cache.call_count == 2


@pytest.mark.parametrize("adapter", [mlx.MLXModel, mlx.MLXChatModel])
@pytest.mark.parametrize("worker_trust", [False, True])
def test_qwen4_mlx_lm_preserves_worker_trust_gate(adapter, worker_trust, monkeypatch):
    monkeypatch.setattr(mlx, "XINFERENCE_TRUST_REMOTE_CODE", worker_trust)
    family = match_llm(MODEL, "mlx", 35, "3bit-text", "modelscope")
    model = adapter(MODEL, family, "/checkpoint", {"trust_remote_code": True})

    assert model._model_config["trust_remote_code"] is worker_trust


@pytest.mark.parametrize(
    "bundled, model_path, worker_value, launch_value, expected",
    [
        (True, None, None, None, "1"),
        (True, None, "0", None, "0"),
        (True, None, "1", "0", "0"),
        (True, "/local", None, None, None),
        (False, None, None, None, None),
    ],
)
def test_mlx_qwen4_environment_defaults(
    monkeypatch, bundled, model_path, worker_value, launch_value, expected
):
    name = "XINFERENCE_TRUST_REMOTE_CODE"
    monkeypatch.delenv(name, raising=False)
    if worker_value is not None:
        monkeypatch.setenv(name, worker_value)
    family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    family.is_builtin = bundled
    env = {name: launch_value} if launch_value is not None else {}
    _apply_model_environment_defaults(
        SimpleNamespace(model_family=family), model_path, env
    )
    assert env.get(name) == expected


def test_mlx_qwen4_load_reads_trust_in_model_process(monkeypatch, tmp_path):
    name = "XINFERENCE_TRUST_REMOTE_CODE"
    monkeypatch.delenv(name, raising=False)
    family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    model = mlx.MLXVisionModel(MODEL, family, str(tmp_path), {})
    tokenizer = object()
    load = Mock(return_value=(object(), SimpleNamespace(tokenizer=tokenizer)))
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(load=load))
    monkeypatch.setitem(
        sys.modules, "mlx_lm.utils", SimpleNamespace(load_config=lambda _: {})
    )
    monkeypatch.setattr(model, "_init_reusable_prompt_cache", Mock())

    with pytest.raises(ValueError, match="XINFERENCE_TRUST_REMOTE_CODE=1"):
        model._load_model(trust_remote_code=True)
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="XINFERENCE_TRUST_REMOTE_CODE=1"):
        model._load_model(trust_remote_code=False)
    load.assert_not_called()
    model._load()
    load.assert_called_once_with(model.model_path, trust_remote_code=True)
    assert model._tokenizer is tokenizer


def test_mlx_qwen4_compatible_tokenizer_needs_no_trust(monkeypatch, tmp_path):
    monkeypatch.delenv("XINFERENCE_TRUST_REMOTE_CODE", raising=False)
    family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    (tmp_path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "TokenizersBackend"}', encoding="utf-8"
    )
    model = mlx.MLXVisionModel(MODEL, family, str(tmp_path), {})
    load = Mock(return_value=(object(), object()))
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(load=load))
    model._load_model()
    load.assert_called_once_with(model.model_path, trust_remote_code=False)


def test_qwen4_compatibility_template_encodes_quoted_control_token_as_text():
    render = Mock(return_value=[11, 12, 13])

    def apply_chat_template(messages, *, sanitize_control_tokens=False, **kwargs):
        return render(
            messages, sanitize_control_tokens=sanitize_control_tokens, **kwargs
        )

    tokenizer = SimpleNamespace(apply_chat_template=apply_chat_template)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": 'Explain the notation "<|image_pad|>".'},
            ],
        }
    ]
    assert qwen4_prompt_ids(tokenizer, messages, None, {"enable_thinking": False}) == [
        11,
        12,
        13,
    ]
    assert render.call_args.kwargs["sanitize_control_tokens"] is True


def test_mlx_qwen4_chat_passes_native_ids_and_images(monkeypatch):
    model = object.__new__(mlx.MLXVisionModel)
    model.model_family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    model.prepare_parse_reasoning_content(True, enable_thinking=False)
    tokenizer = SimpleNamespace(apply_chat_template=Mock(return_value=[11, 12, 13]))
    model._tokenizer = tokenizer
    image = object()
    decode = Mock(return_value=image)
    monkeypatch.setattr(mlx, "_decode_image", decode)
    monkeypatch.setattr(mlx, "validate_messages_media", Mock())
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/a.png"},
                },
                {"type": "text", "text": "Read this."},
            ],
        },
    ]
    config = normalize_reasoning_controls(
        {"reasoning_effort": "high", "tools": TOOLS},
        model.model_family.reasoning_effort,
    )
    _, config = model._prepare_chat_controls(config)
    request_context = Context()
    inputs, tools, context, _ = request_context.run(
        model._prepare_chat_inputs, messages, config
    )

    assert inputs == {
        "prompt_token_ids": [11, 12, 13],
        "multi_modal_data": {"image": [image]},
    }
    assert tools == TOOLS
    assert context["enable_thinking"] is True
    assert request_context.get(chat_context_var) == context
    assert tokenizer.apply_chat_template.call_args.kwargs["tokenize"] is True
    assert (
        "sanitize_control_tokens" not in tokenizer.apply_chat_template.call_args.kwargs
    )
    assert tokenizer.apply_chat_template.call_args.kwargs["reasoning_effort"] == "high"
    decode.assert_called_once_with("https://example.com/a.png")


@pytest.mark.parametrize("second_result_id", ["call-a", "unknown"])
def test_mlx_qwen4_tool_images_follow_rendered_results(monkeypatch, second_result_id):
    vision = object.__new__(mlx.MLXVisionModel)
    vision.model_family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    vision.prepare_parse_reasoning_content(True, enable_thinking=False)
    tokenizer = SimpleNamespace(apply_chat_template=Mock(return_value=[11, 12]))
    vision._tokenizer = tokenizer
    monkeypatch.setattr(mlx, "_decode_image", lambda url: url)
    monkeypatch.setattr(mlx, "validate_messages_media", Mock())
    first_image = "https://example.com/first.png"
    second_image = "https://example.com/second.png"
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "lookup"}}
                for call_id in ("call-a", "call-b")
            ],
        },
        *(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": [{"type": "image_url", "image_url": {"url": url}}],
            }
            for call_id, url in (
                ("call-b", second_image),
                (second_result_id, first_image),
            )
        ),
    ]
    expected = [(second_result_id, first_image), ("call-b", second_image)]
    if second_result_id == "unknown":
        expected.reverse()
    _, config = vision._prepare_chat_controls({})
    inputs, _, _, _ = Context().run(vision._prepare_chat_inputs, messages, config)

    rendered = tokenizer.apply_chat_template.call_args.args[0]
    assert (
        list(
            zip(
                [
                    message["tool_call_id"]
                    for message in rendered
                    if message["role"] == "tool"
                ],
                inputs["multi_modal_data"]["image"],
            )
        )
        == expected
    )


def test_vllm_virtualenv_discovery_without_worker_vllm(monkeypatch):
    family = match_llm(MODEL, "fp8", 35, "FP8", "huggingface")
    assert 'vllm==0.36.0 ; #engine# == "vllm"' in family.virtualenv.packages
    assert not family.virtualenv.online_only_engines
    engine = vllm.VLLMMultiModel
    monkeypatch.setattr(engine, "_is_linux", staticmethod(lambda: True))
    monkeypatch.setattr(engine, "_has_cuda_device", staticmethod(lambda: True))
    monkeypatch.setattr(vllm, "VLLM_INSTALLED", False)
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(LLM_ENGINES, MODEL, {})

    available = get_engine_params_by_name_with_virtual_env("LLM", MODEL, True)
    assert {
        (spec["model_format"], tuple(spec["quantizations"]))
        for spec in available["vLLM"]
    } == {("pytorch", ("none",)), ("fp8", ("FP8",))}
    assert isinstance(
        get_engine_params_by_name_with_virtual_env("LLM", MODEL, False)["vLLM"],
        str,
    )
    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "vLLM", MODEL, "fp8", 35, "FP8"
        )
        is engine
    )
    with pytest.raises(ValueError, match="cannot be run on engine vLLM"):
        check_engine_by_spec_parameters_with_virtual_env(
            "vLLM",
            MODEL,
            "mlx",
            35,
            "oQ4e",
            llm_family=match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope"),
        )

    monkeypatch.setattr(engine, "_is_linux", staticmethod(lambda: False))
    available = get_engine_params_by_name_with_virtual_env("LLM", MODEL, True)
    assert isinstance(available["vLLM"], str)


def test_vllm_checks_installed_qwen4_architecture_at_load_in_virtualenv(monkeypatch):
    fake_registry = SimpleNamespace(
        get_supported_archs=lambda: ["Qwen4ExpForConditionalGeneration"]
    )
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(ModelRegistry=fake_registry)
    )
    monkeypatch.setattr(vllm, "XINFERENCE_TRUST_REMOTE_CODE", True)
    family = match_llm(MODEL, "pytorch", 35, "none")
    base_load = Mock()
    monkeypatch.setattr(vllm.VLLMModel, "load", base_load)
    model = object.__new__(vllm.VLLMMultiModel)
    model.model_family = family

    context = Context()
    context.run(virtualenv_discovery_var.set, True)
    validate = vllm.VLLMMultiModel.validate_launch
    context.run(validate, family)
    with pytest.raises(ValueError, match="Qwen4-enabled"):
        context.run(model.load)
    base_load.assert_not_called()

    context.run(virtualenv_discovery_var.set, False)
    with pytest.raises(ValueError, match="Qwen4-enabled"):
        context.run(validate, family)

    fake_registry.get_supported_archs = lambda: [QWEN4_MOE_ARCHITECTURE]
    context.run(virtualenv_discovery_var.set, True)
    context.run(model.load)
    base_load.assert_called_once_with()
    monkeypatch.setattr(vllm, "XINFERENCE_TRUST_REMOTE_CODE", False)
    with pytest.raises(ValueError, match="XINFERENCE_TRUST_REMOTE_CODE=1"):
        context.run(validate, family)


def test_qwen4_launch_build_uses_current_vllm_api(monkeypatch):
    from packaging.version import Version

    registry = SimpleNamespace(get_supported_archs=lambda: [QWEN4_MOE_ARCHITECTURE])
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(ModelRegistry=registry))
    launch_version = "0.1.dev26393+gf247de72b"
    assert vllm._get_vllm_runtime_version(launch_version) == Version("0.34.0")
    assert vllm._get_vllm_runtime_version("0.35.0") == Version("0.35.0")
    registry.get_supported_archs = lambda: ["Qwen4ExpForConditionalGeneration"]
    assert vllm._get_vllm_runtime_version(launch_version) == Version(launch_version)


@pytest.mark.parametrize("backend", [vllm.VLLMMultiModel, sglang.SGLANGVisionModel])
@pytest.mark.parametrize(
    "effort,launch_default,native_effort,expected_thinking",
    [
        ("none", True, "off", False),
        ("medium", False, "high", True),
        (None, True, None, True),
    ],
)
@pytest.mark.asyncio
async def test_chat_passes_native_ids_and_preserves_reasoning_context(
    monkeypatch, backend, effort, launch_default, native_effort, expected_thinking
):
    from PIL import Image

    family = match_llm(MODEL, "pytorch", 35, "none")
    model = object.__new__(backend)
    model.model_family = family
    model.model_path = "/not-a-checkpoint"
    model.prepare_parse_reasoning_content(True, enable_thinking=launch_default)
    model.prepare_parse_tool_calls()
    tokenizer = SimpleNamespace(
        apply_chat_template=Mock(return_value=[11, 12, 13]),
        convert_tokens_to_ids=lambda tag: 14,
    )
    image = Image.new("RGB", (32, 32))
    if backend is vllm.VLLMMultiModel:
        model._get_tokenizer = AsyncMock(return_value=tokenizer)
        monkeypatch.setitem(
            sys.modules,
            "qwen_omni_utils",
            SimpleNamespace(
                process_audio_info=None,
                process_mm_info=None,
                process_vision_info=lambda *args, **kwargs: ([image], None, {}),
            ),
        )
    else:
        model._get_tokenizer = Mock(return_value=tokenizer)
        monkeypatch.setitem(
            sys.modules,
            "qwen_vl_utils",
            SimpleNamespace(process_vision_info=lambda *args: ([image], None)),
        )

    messages = [{"role": "user", "content": [{"type": "text", "text": "Read this."}]}]
    config = {"tools": TOOLS, "chat_template_kwargs": {"preserve_thinking": False}}
    if effort is not None:
        config["reasoning_effort"] = effort
    config = normalize_reasoning_controls(config, family.reasoning_effort)
    inputs = await model._prepare_chat_inputs(messages, config)
    if backend is vllm.VLLMMultiModel:
        prompt, tools, context, _ = inputs
        assert prompt["prompt_token_ids"] == [11, 12, 13]
        assert "prompt" not in prompt
        assert prompt["multi_modal_data"] == {"image": [image]}
        # A native prompt must bypass text tokenization even when max_tokens is omitted.
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(TokensPrompt=dict))
        assert await model._gen_tokens_prompt(tokenizer, prompt, {}) == prompt
        closed = await model._close_reasoning_input(prompt)
        assert closed["prompt_token_ids"] == [11, 12, 13, 14]
        assert await model._close_reasoning_input(closed) == closed
        assert prompt["prompt_token_ids"] == [11, 12, 13]
    else:
        prompt, images, tools, context, _ = inputs
        assert sglang._prompt_payload(prompt) == {"input_ids": [11, 12, 13]}
        assert images[0].startswith("data:image/jpeg;base64,")
    assert tools == TOOLS
    assert context["enable_thinking"] is expected_thinking
    assert chat_context_var.get()["enable_thinking"] is expected_thinking
    tokenizer.apply_chat_template.assert_called_once_with(
        messages,
        tools=TOOLS,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=expected_thinking,
        reasoning_effort=native_effort,
        preserve_thinking=False,
    )
