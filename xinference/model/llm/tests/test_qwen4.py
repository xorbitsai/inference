# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# CI: linux
import sys
from contextvars import Context
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ..core import chat_context_var
from ..llm_family import match_llm
from ..mlx import core as mlx
from ..qwen4 import QWEN4_MOE_ARCHITECTURE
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


def test_mlx_registration_matches_vision_engine(monkeypatch):
    family = match_llm(MODEL, "mlx", 35, "oQ4e", "modelscope")
    assert family is not None
    [spec] = family.model_specs
    assert spec.model_hub == "modelscope"
    assert spec.model_id == "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    assert family.virtualenv is not None
    assert 'mlx-vlm>=0.8.3 ; #engine# == "MLX"' in family.virtualenv.packages

    monkeypatch.setattr(mlx.sys, "platform", "darwin")
    monkeypatch.setattr(mlx.platform, "processor", lambda: "arm")
    assert mlx.MLXVisionModel.match_json(family, spec, "oQ4e") is True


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
    assert tokenizer.apply_chat_template.call_args.kwargs["reasoning_effort"] == "high"
    decode.assert_called_once_with("https://example.com/a.png")


def test_vllm_runtime_gate_checks_architecture_not_version(monkeypatch):
    monkeypatch.setattr(vllm, "_virtual_env_allows_missing_vllm", lambda: False)
    fake_registry = SimpleNamespace(
        get_supported_archs=lambda: ["Qwen4ExpForConditionalGeneration"]
    )
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(ModelRegistry=fake_registry)
    )
    assert "Qwen4-enabled" in vllm._qwen4_runtime_error()
    fake_registry.get_supported_archs = lambda: [QWEN4_MOE_ARCHITECTURE]
    assert vllm._qwen4_runtime_error() is None
    monkeypatch.setattr(vllm, "_virtual_env_allows_missing_vllm", lambda: True)
    # Engine discovery can see the installed worker runtime even when the
    # server's default launch mode is a model virtual environment.
    assert vllm._qwen4_runtime_error() is None
    family = match_llm(MODEL, "pytorch", 35, "none")
    with pytest.raises(ValueError, match="virtualenv disabled"):
        vllm.VLLMMultiModel.validate_launch(family)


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
