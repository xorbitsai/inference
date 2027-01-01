# Copyright 2026 Xinference Holdings Pte. Ltd
from unittest.mock import Mock

import pytest

from ..llm_family import get_llm_family_by_name
from ..reasoning_parser import ReasoningParser
from ..tool_controls import is_vllm_forced_tool_choice, prepare_forced_tools
from ..tool_parsers.hy4_tool_parser import Hy4ToolParser
from ..utils import ChatModelMixin

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "time",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def test_hy4_registration():
    family = get_llm_family_by_name("Hy4")
    assert family.has_architecture("HYV4VLForConditionalGeneration")
    assert family.chat_tool_parser_group == "hy4"
    assert {(s.model_format, s.model_id) for s in family.model_specs} >= {
        ("pytorch", "tencent/Hy4"),
        ("fp8", "tencent/Hy4-FP8"),
    }
    parser = ReasoningParser(True, family.reasoning_start_tag, family.reasoning_end_tag)
    assert parser.extract_reasoning_content("plan</think:opensource>answer") == (
        "plan",
        "answer",
    )


@pytest.mark.parametrize("effort", ["high", "no_think"])
def test_hy4_prompt(effort):
    family = get_llm_family_by_name("Hy4")
    model = ChatModelMixin()
    model.model_family = family
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.org/image.png"},
                },
                {"type": "text", "text": "describe"},
            ],
        }
    ]
    prompt = model.get_full_context(
        messages, family.chat_template, tools=TOOLS, reasoning_effort=effort
    )
    assert "<｜hy_image▁pad:opensource｜>" in prompt
    assert "time" in prompt
    assert prompt.endswith(
        "<think:opensource>" + ("</think:opensource>" if effort == "no_think" else "")
    )


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time"}}]
)
def test_hy4_forced_tools(choice):
    config = {"tool_choice": choice, "tools": TOOLS}
    assert is_vllm_forced_tool_choice(config, "Hy4")
    _, prepared, validators = prepare_forced_tools([], config)
    assert "time" in validators
    assert "tool_choice" not in prepared


def test_hy4_stream():
    parser = Hy4ToolParser()
    text = "ok<tool_calls:opensource><tool_call:opensource>time</tool_call:opensource></tool_calls:opensource>"
    events = []
    for i, char in enumerate(text):
        events.extend(
            parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], char) or []
        )
    assert events == [("o", None, None), ("k", None, None), (None, "time", {})]
    assert parser.extract_tool_calls(text) == [("ok", None, None), (None, "time", {})]


@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.asyncio
async def test_hy4_vllm_inputs(monkeypatch, tmp_path, thinking):
    import sys
    from types import SimpleNamespace

    from ..core import chat_context_var
    from ..vllm.core import VLLMMultiModel

    model = object.__new__(VLLMMultiModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.model_path = str(tmp_path)
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model.prepare_parse_tool_calls()
    media = SimpleNamespace(
        process_audio_info=None,
        process_mm_info=None,
        process_vision_info=Mock(return_value=([b"pixels"], None, {})),
    )
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", media)
    config = {"chat_template_kwargs": {"enable_thinking": thinking}, "tools": TOOLS}
    messages = [{"role": "user", "content": "time?"}]
    token = chat_context_var.set({})
    try:
        inputs, tools, context, sanitized = await model._prepare_chat_inputs(
            messages, config
        )
        assert inputs["multi_modal_data"]["image"] == [b"pixels"]
        assert tools == TOOLS
        assert context["reasoning_effort"] == ("high" if thinking else "no_think")
        assert sanitized["stop_token_ids"] == [120025]
        assert inputs["prompt"].endswith(
            "<think:opensource>" if thinking else "</think:opensource>"
        )
        assert model.reasoning_parser.check_content_parser() == thinking
    finally:
        chat_context_var.reset(token)


@pytest.mark.parametrize(
    "effort,enabled",
    [(None, True), ("high", True), ("no_think", False), ("none", False)],
)
@pytest.mark.parametrize("fmt", ["json_schema", "json_object"])
def test_hy4_schema_thinking(monkeypatch, effort, enabled, fmt):
    from types import SimpleNamespace

    from ..vllm import core

    model = object.__new__(core.VLLMMultiModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    monkeypatch.setattr(core, "StructuredOutputsParams", SimpleNamespace)
    monkeypatch.setattr(
        model,
        "_structured_outputs_config",
        lambda: SimpleNamespace(
            reasoning_parser="xinference_test", enable_in_reasoning=False
        ),
    )
    config = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": {"type": "object"}},
        },
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if fmt == "json_object":
        config["response_format"] = {"type": fmt}
    if effort is None:
        config.pop("chat_template_kwargs")
    model._prepare_openai_json_thinking(config, anthropic=False)
    assert config.get("_structured_reasoning", False) is enabled


def test_hy4_tool_arguments_and_parallel_stream():
    from ..tool_parsers.abstract_tool_parser import request_tools_var

    parser = Hy4ToolParser()
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
            },
        },
    }
    call = (
        "<tool_call:opensource>lookup"
        "<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>123</arg_value:opensource>"
        "<arg_key:opensource>ids</arg_key:opensource><arg_value:opensource>[1,2]</arg_value:opensource>"
        "</tool_call:opensource>"
    )
    text = "前<tool_calls:opensource>" + call * 2 + "</tool_calls:opensource>后"
    expected = (
        [("前", None, None)]
        + [(None, "lookup", {"code": "123", "ids": [1, 2]})] * 2
        + [("后", None, None)]
    )
    token = request_tools_var.set([tool])
    try:
        assert parser.extract_tool_calls(text) == expected
        for size in (1, 7, 33, len(text)):
            events = []
            for i in range(0, len(text), size):
                events.extend(
                    parser.extract_tool_calls_streaming(
                        [text[:i]], text[: i + size], text[i : i + size]
                    )
                    or []
                )
            assert events == expected
    finally:
        request_tools_var.reset(token)
    assert parser.flush_streaming_tool_calls("hello<tool_ca", "stop") == [
        ("<tool_ca", None, None)
    ]
    unfinished = "<tool_call:opensource>lookup"
    assert parser.extract_tool_calls(unfinished) == [(unfinished, None, None)]
    assert parser.extract_tool_calls("<tool_call>text</tool_call>") == [
        ("<tool_call>text</tool_call>", None, None)
    ]


def test_hy4_engines(monkeypatch):
    from ..llama_cpp import core as llama
    from ..sglang import core as sg
    from ..transformers.multimodal import hy4

    family = get_llm_family_by_name("Hy4")
    monkeypatch.setattr(hy4, "virtual_env_allows_missing_engine", lambda: True)
    monkeypatch.setattr(sg, "_virtual_env_allows_missing_sglang", lambda: True)
    monkeypatch.setattr(sg.SGLANGVisionModel, "_has_cuda_device", lambda: True)
    monkeypatch.setattr(sg.SGLANGVisionModel, "_is_linux", lambda: True)
    monkeypatch.setattr(llama, "virtual_env_allows_missing_engine", lambda: True)
    files = set()
    for spec in family.model_specs:
        q = spec.quantization
        if spec.model_format == "ggufv2":
            assert llama.XllamaCppModel.match_json(family, spec, q) is True
            assert spec.multimodal_projectors == ["mmproj-HY4-VL-BF16.gguf"]
            files.add(spec.model_file_name_template.format(quantization=q))
            assert hy4.Hy4Model.match_json(family, spec, q) is not True
        else:
            assert hy4.Hy4Model.match_json(family, spec, q) is True
            assert sg.SGLANGVisionModel.match_json(family, spec, q) is True
            assert llama.XllamaCppModel.match_json(family, spec, q) is not True
    assert files == {"Hy4-Q4_K_M.gguF", "Hy4-IQ2.gguf"}


def test_hy4_transformers_inputs():
    from ..transformers.multimodal.hy4 import Hy4Model

    model = object.__new__(Hy4Model)
    model.model_family = get_llm_family_by_name("Hy4")
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model._device = "cpu"
    model._processor = Mock()
    model.build_inputs_from_messages(
        [{"role": "user", "content": "hello"}],
        {"tools": TOOLS, "chat_template_kwargs": {"reasoning_effort": "no_think"}},
    )
    kwargs = model._processor.apply_chat_template.call_args.kwargs
    assert kwargs["enable_thinking"] is False
    assert kwargs["tools"] == TOOLS
    assert kwargs["chat_template"] == model.model_family.chat_template
    assert model.get_builtin_stop_token_ids() == (120025,)


@pytest.mark.asyncio
async def test_hy4_sglang_prompt(monkeypatch):
    import sys
    from types import SimpleNamespace

    from ..core import chat_context_var
    from ..sglang.core import SGLANGVisionModel

    model = object.__new__(SGLANGVisionModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model.prepare_parse_tool_calls()
    monkeypatch.setitem(
        sys.modules,
        "qwen_vl_utils",
        SimpleNamespace(process_vision_info=lambda messages: (None, None)),
    )
    messages = [
        {"role": "user", "content": "time?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "time", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "12:00"},
    ]
    token = chat_context_var.set({})
    try:
        prompt, images, tools, context, config = await model._prepare_chat_inputs(
            messages,
            {"tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}},
        )
        assert "<tool_call:opensource>time</tool_call:opensource>" in prompt
        assert "12:00" in prompt
        assert prompt.endswith("</think:opensource>")
        assert context["reasoning_effort"] == "no_think"
        assert images is None and tools == TOOLS
        assert "chat_template_kwargs" not in config
    finally:
        chat_context_var.reset(token)


@pytest.mark.parametrize(
    "quantization,filename", [("Q4_K_M", "Hy4-Q4_K_M.gguF"), ("IQ2", "Hy4-IQ2.gguf")]
)
def test_hy4_gguf_paths(tmp_path, quantization, filename):
    from ..gguf_model_metadata import resolve_gguf_model_path
    from ..llm_family import match_llm

    family = match_llm(
        "Hy4",
        model_format="ggufv2",
        model_size_in_billions=774,
        quantization=quantization,
        download_hub="huggingface",
    )
    spec = family.model_specs[0]
    assert spec.model_id == "AngelSlim/Hy4-GGUF"
    assert resolve_gguf_model_path(str(tmp_path), spec) == str(tmp_path / filename)
    local = tmp_path / "custom.gguf"
    local.touch()
    assert resolve_gguf_model_path(str(local), spec) == str(local)


def test_hy4_sglang_registry(monkeypatch):
    import sys
    from types import SimpleNamespace

    from ..sglang.core import _hy4_runtime_error

    supported = {"HYV4ForCausalLM", "HYV4FlashForConditionalGeneration"}
    registry = SimpleNamespace(get_supported_archs=lambda: supported)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.models.registry",
        SimpleNamespace(ModelRegistry=registry),
    )
    assert "HYV4VLForConditionalGeneration" in _hy4_runtime_error()
    supported.add("HYV4VLForConditionalGeneration")
    assert _hy4_runtime_error() is None


@pytest.fixture
def hy4_direct():
    from ..transformers.multimodal.hy4 import Hy4Model

    model = object.__new__(Hy4Model)
    model.model_family = get_llm_family_by_name("Hy4")
    model.model_uid = "hy4"
    model._tokenizer = None
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model.prepare_parse_tool_calls()
    return model


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_hy4_undeclared_tool_stays_text(hy4_direct, stream, parallel):
    unknown = (
        "<tool_call:opensource>unlisted"
        "<arg_key:opensource>city</arg_key:opensource>"
        "<arg_value:opensource>London</arg_value:opensource>"
        "</tool_call:opensource>"
    )
    text = (
        "<tool_calls:opensource>"
        + unknown
        + "<tool_call:opensource>time</tool_call:opensource>"
        "</tool_calls:opensource>"
    )
    hy4_direct.build_streaming_iter = Mock(return_value=(iter(text), 3))
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "time?"}],
        {
            "tools": [{"type": "function", "function": {"name": "time"}}],
            "tool_choice": "auto",
            "parallel_tool_calls": parallel,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    if stream:
        messages = [c["delta"] for chunk in result for c in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    assert "".join(m.get("content") or "" for m in messages) == unknown
    calls = [c for m in messages for c in m.get("tool_calls") or []]
    assert [c["function"]["name"] for c in calls] == ["time"]
    if stream:
        assert calls[0]["index"] == 0


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda"])
def test_hy4_device_map(hy4_direct, monkeypatch, device):
    import sys
    from types import SimpleNamespace

    from ..transformers.multimodal import hy4

    resolved = "cuda" if device == "auto" else device
    monkeypatch.setattr(hy4, "select_device", Mock(return_value=resolved))
    loader = Mock()
    loader.from_pretrained.return_value.eval.return_value.device = resolved
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(HYV4VLForConditionalGeneration=loader),
    )
    hy4_direct._pytorch_model_config = {"device": device}
    hy4_direct.model_path = "checkpoint"
    hy4_direct.decide_device()
    hy4_direct.load_multimodal_model()
    loader.from_pretrained.assert_called_once_with(
        "checkpoint", device_map=device, dtype="auto"
    )
    assert hy4_direct._device == resolved


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parallel", [False, True, None])
def test_hy4_parallel_tool_calls(hy4_direct, stream, parallel):
    parts = [
        "<tool_calls:opensource>",
        "<tool_call:opensource>time</tool_call:opensource>",
        "<tool_call:opensource>date</tool_call:opensource>",
        "</tool_calls:opensource>",
    ]
    hy4_direct.build_streaming_iter = Mock(return_value=(iter(parts), 3))
    config = {
        "tools": [*TOOLS, {"type": "function", "function": {"name": "date"}}],
        "tool_choice": "auto",
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if parallel is not None:
        config["parallel_tool_calls"] = parallel
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "time and date?"}], config
    )
    choices = (
        [c for chunk in result for c in chunk["choices"]]
        if stream
        else result["choices"]
    )
    assert choices[-1]["finish_reason"] == "tool_calls"
    calls = [
        call
        for choice in choices
        for call in choice["delta" if stream else "message"].get("tool_calls") or []
    ]
    expected = ["time"] if parallel is False else ["time", "date"]
    assert [call["function"]["name"] for call in calls] == expected
    if stream:
        assert [call["index"] for call in calls] == list(range(len(expected)))


@pytest.mark.parametrize("show", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_hy4_only_final_answer_can_call_tools(hy4_direct, show, stream):
    fake = "<tool_call:opensource>pay</tool_call:opensource>"
    parts = [
        "avoid ",
        fake,
        "</think:open",
        "source>OK",
        "<tool_call:opensource>time",
        "</tool_call:opensource>",
    ]
    hy4_direct.build_streaming_iter = Mock(return_value=(iter(parts), 3))
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "time?"}],
        {
            "tools": TOOLS,
            "stream": stream,
            "chat_template_kwargs": {"reasoning_content": show},
        },
    )
    if stream:
        messages = [choice["delta"] for chunk in result for choice in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    assert "".join(m.get("content") or "" for m in messages) == "OK"
    assert [
        c["function"]["name"] for m in messages for c in m.get("tool_calls") or []
    ] == ["time"]
    reasoning = "".join(m.get("reasoning_content") or "" for m in messages)
    assert (fake in reasoning) == show


@pytest.mark.parametrize(
    "prefix",
    [
        "<arg_key:opensource>a</arg_key:opensource>",
        "<arg_key:opensource>b</arg_key:opensource><arg_value:opensource>0</arg_value:opensource>",
    ],
)
def test_hy4_invalid_arguments_are_not_calls(prefix):
    text = (
        "<tool_call:opensource>time"
        + prefix
        + "<arg_key:opensource>b</arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource>"
    )
    parser = Hy4ToolParser()
    assert parser.extract_tool_calls(text) == [(text, None, None)]
    assert parser.extract_tool_calls_streaming([""], text, text) == [(text, None, None)]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time"}}]
)
def test_hy4_transformers_forced(hy4_direct, stream, choice):
    def generate(messages, config):
        assert "tools" not in config
        assert config["response_format"]["json_schema"]["schema"]["minItems"] == 1
        return iter(['plan</think:opensource>[{"name":"time","arguments":{}}]']), 3

    hy4_direct.build_streaming_iter = generate
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "time?"}],
        {
            "tools": TOOLS,
            "tool_choice": choice,
            "stream": stream,
            "response_format": {"type": "text"},
        },
    )
    if stream:
        messages = [choice["delta"] for chunk in result for choice in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    assert [
        c["function"]["name"] for m in messages for c in m.get("tool_calls") or []
    ] == ["time"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time"}}]
)
@pytest.mark.parametrize(
    "extra", [{}, {"json_schema": None}, {"response_format": {"type": "text"}}]
)
async def test_hy4_sglang_forced(choice, extra):
    from ..sglang.core import SGLANGVisionModel

    model = object.__new__(SGLANGVisionModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.prepare_parse_reasoning_content(True, enable_thinking=True)

    async def constrained(messages, config, request_id):
        assert "json_schema" not in config
        assert config["response_format"]["json_schema"]["schema"]["minItems"] == 1
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '[{"name":"time","arguments":{}}]'},
                }
            ]
        }

    model.async_chat = constrained
    result = await SGLANGVisionModel.async_chat(
        model,
        [{"role": "user", "content": "time?"}],
        {
            **extra,
            "tools": TOOLS,
            "tool_choice": choice,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert (
        result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "time"
    )


def test_hy4_grammar_masks_invalid_tokens(hy4_direct, monkeypatch):
    xgr = pytest.importorskip("xgrammar")
    from types import SimpleNamespace

    import torch

    tokens = [b"{", b"}", b"x", b"</think:opensource>", b"<eos>"]
    info = xgr.TokenizerInfo(tokens, stop_token_ids=[4])
    monkeypatch.setattr(
        xgr.TokenizerInfo, "from_huggingface", lambda *args, **kwargs: info
    )
    hy4_direct._model = SimpleNamespace(
        config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(vocab_size=5))
    )
    hy4_direct._tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [3])
    processor = hy4_direct._json_processor({"type": "json_object"}, True)
    scores = torch.zeros(1, 5)
    assert processor(torch.tensor([[2]]), scores)[0, 2] == 0
    masked = processor(torch.tensor([[2, 3]]), scores)
    assert torch.isneginf(masked[0, 2]) and masked[0, 0] == 0


def test_hy4_stream_progress_is_request_local(monkeypatch):
    from ..tool_parsers.abstract_tool_parser import request_tool_state_var

    parser = Hy4ToolParser()
    parse = Mock(wraps=parser._parse_call)
    monkeypatch.setattr(parser, "_parse_call", parse)
    call = "<tool_call:opensource>time</tool_call:opensource>"
    texts = [call * 3, "hello" + call]
    states = [{}, {}]
    for i in range(max(map(len, texts))):
        for state, text in zip(states, texts):
            if i >= len(text):
                continue
            token = request_tool_state_var.set(state)
            try:
                parser.extract_tool_calls_streaming([text[:i]], text[: i + 1], text[i])
            finally:
                request_tool_state_var.reset(token)
    assert parse.call_count == 4


def test_hy4_transformers_json_schema(hy4_direct, monkeypatch):
    xgr = pytest.importorskip("xgrammar")
    from types import SimpleNamespace

    import torch

    tokens = [b"{", b"}", b'"ok"', b'"bad"', b":", b"true", b"<eos>"]
    info = xgr.TokenizerInfo(tokens, stop_token_ids=[6])
    monkeypatch.setattr(
        xgr.TokenizerInfo, "from_huggingface", lambda *args, **kwargs: info
    )
    hy4_direct._model = SimpleNamespace(
        config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(vocab_size=7))
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    processor = hy4_direct._json_processor(
        {"type": "json_schema", "json_schema": {"schema": schema}}, False
    )
    processor(torch.tensor([[6]]), torch.zeros(1, 7))
    scores = processor(torch.tensor([[6, 0]]), torch.zeros(1, 7))
    assert scores[0, 2] == 0 and torch.isneginf(scores[0, 3])


@pytest.mark.parametrize("stream", [False, True])
def test_hy4_structured_hides_thinking(hy4_direct, stream):
    hy4_direct.build_streaming_iter = Mock(
        return_value=(iter(["plan", "</think:opensource>", '{"ok":true}']), 3)
    )
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "json"}],
        {
            "response_format": {"type": "json_object"},
            "stream": stream,
            "chat_template_kwargs": {"reasoning_content": False},
        },
    )
    if stream:
        messages = [choice["delta"] for chunk in result for choice in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    assert "".join(m.get("content") or "" for m in messages) == '{"ok":true}'
    assert not any(m.get("reasoning_content") for m in messages)


@pytest.fixture(params=["json_object", "json_schema"])
def hy4_json_config(request, stream):
    fmt = request.param
    config = {
        "stream": stream,
        "tools": TOOLS,
        "tool_choice": "auto",
        "response_format": {"type": fmt},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if fmt == "json_schema":
        config["response_format"]["json_schema"] = {
            "name": "answer",
            "schema": {"type": "object"},
        }
    return config


def _assert_literal_tool_tags(choices, config, text):
    stream = config["stream"]
    messages = [c["delta" if stream else "message"] for c in choices]
    assert choices[-1]["finish_reason"] == "stop"
    assert "".join(m.get("content") or "" for m in messages) == text
    assert not any(m.get("tool_calls") for m in messages)
    assert config["tools"] is TOOLS


@pytest.mark.parametrize("stream", [False, True])
def test_hy4_json_preserves_literal_tool_tags(hy4_direct, stream, hy4_json_config):
    text = '{"text":"<tool_call:opensource>time</tool_call:opensource>"}'
    hy4_direct.build_streaming_iter = Mock(return_value=(iter([text]), 3))
    config = hy4_json_config
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "json"}], config
    )
    choices = (
        [c for chunk in result for c in chunk["choices"]]
        if stream
        else result["choices"]
    )
    _assert_literal_tool_tags(choices, config, text)


@pytest.fixture
def hy4_engine(engine, monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from ..sglang.core import SGLANGVisionModel
    from ..vllm.core import VLLMMultiModel

    cls = VLLMMultiModel if engine == "vllm" else SGLANGVisionModel
    model = object.__new__(cls)
    model.model_family = get_llm_family_by_name("Hy4")
    model.model_uid = "hy4"
    model.model_path = str(tmp_path)
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model.prepare_parse_tool_calls()
    media = SimpleNamespace(
        process_audio_info=None,
        process_mm_info=None,
        process_vision_info=Mock(
            return_value=(None, None, {}) if engine == "vllm" else (None, None)
        ),
    )
    module = "qwen_omni_utils" if engine == "vllm" else "qwen_vl_utils"
    monkeypatch.setitem(sys.modules, module, media)
    return model


def _mock_hy4_generation(model, text, stream):
    from unittest.mock import AsyncMock

    def completion(value, reason):
        return {
            "id": "id",
            "created": 1,
            "model": "hy4",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            "choices": [{"index": 0, "text": value, "finish_reason": reason}],
        }

    async def chunks():
        yield completion(text[:3], None)
        yield completion(text[3:], None)
        yield completion("", "stop")

    model.async_generate = AsyncMock(
        return_value=chunks() if stream else completion(text, "stop")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("stream", [False, True])
async def test_hy4_open_prompt_keeps_reasoning(hy4_engine, stream):
    from ..core import chat_context_var

    _mock_hy4_generation(hy4_engine, "plan</think:opensource>answer", stream)
    token = chat_context_var.set({})
    try:
        result = await hy4_engine.async_chat(
            [{"role": "user", "content": "hi"}], {"stream": stream}
        )
        if stream:
            messages = [c["delta"] async for chunk in result for c in chunk["choices"]]
        else:
            messages = [result["choices"][0]["message"]]
    finally:
        chat_context_var.reset(token)
    reasoning = "".join(m.get("reasoning_content") or "" for m in messages)
    assert reasoning.strip() == "plan"
    assert "".join(m.get("content") or "" for m in messages) == "answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("show", [False, True])
@pytest.mark.parametrize(
    "prefill", ["OK", "<think:opensource>partial", "<think:opensource>tool example"]
)
async def test_hy4_assistant_prefill(hy4_engine, stream, tools, show, prefill):
    from ..core import chat_context_var

    text = "<tool_call:opensource>time</tool_call:opensource>" if tools else "answer"
    partial = prefill.startswith("<think:opensource>")
    plan = "plan"
    if prefill.endswith("tool example"):
        plan = "<tool_call:opensource>time</tool_call:opensource>"
        if tools:
            text = "answer"
    if partial:
        text = plan + "</think:opensource>" + text
    _mock_hy4_generation(hy4_engine, text, stream)
    config = {
        "stream": stream,
        "chat_template_kwargs": {"raw_last_assistant": True, "reasoning_content": show},
    }
    if tools:
        config["tools"] = TOOLS
    token = chat_context_var.set({})
    try:
        result = await hy4_engine.async_chat(
            [
                {"role": "user", "content": "time?"},
                {"role": "assistant", "content": prefill},
            ],
            config,
        )
        choices = (
            [c async for chunk in result for c in chunk["choices"]]
            if stream
            else result["choices"]
        )
    finally:
        chat_context_var.reset(token)
    messages = [c["delta" if stream else "message"] for c in choices]
    reasoning = "".join(m.get("reasoning_content") or "" for m in messages)
    assert reasoning.strip() == (plan if partial and show else "")
    assert hy4_engine.reasoning_parser.enable_thinking
    if tools and not prefill.endswith("tool example"):
        assert choices[-1]["finish_reason"] == "tool_calls"
        calls = [t for m in messages for t in m.get("tool_calls") or []]
        assert [t["function"]["name"] for t in calls] == ["time"]
    else:
        assert not any(m.get("tool_calls") for m in messages)
        # Without tools, disabling reasoning extraction requests raw output.
        expected = text if not tools and not show else "answer"
        assert "".join(m.get("content") or "" for m in messages) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,native",
    [("vllm", False), ("sglang", False), ("vllm", True), ("sglang", True)],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("anthropic", [False, True])
async def test_hy4_engine_json_preserves_literal_tool_tags(
    engine, native, stream, hy4_json_config, hy4_engine, anthropic
):
    from ..core import chat_context_var

    if anthropic:
        hy4_json_config["_anthropic_request"] = True
    if native:
        fmt = hy4_json_config.pop("response_format")["type"]
        if engine == "sglang":
            hy4_json_config["json_schema"] = (
                '{"type":"object"}' if fmt == "json_object" else {"type": "object"}
            )
        elif fmt == "json_object":
            hy4_json_config["guided_json_object"] = True
        else:
            hy4_json_config["guided_json"] = {"type": "object"}

    text = '{"text":"<tool_call:opensource>time</tool_call:opensource>"}'

    model = hy4_engine
    _mock_hy4_generation(model, text, stream)
    token = chat_context_var.set({})
    try:
        result = await model.async_chat(
            [{"role": "user", "content": "json"}], hy4_json_config
        )
        choices = (
            [c async for chunk in result for c in chunk["choices"]]
            if stream
            else result["choices"]
        )
        _assert_literal_tool_tags(choices, hy4_json_config, text)
    finally:
        chat_context_var.reset(token)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("forced", [False, True])
@pytest.mark.parametrize("context_cap", [False, True])
def test_hy4_json_token_limit(hy4_direct, stream, forced, context_cap):
    import torch

    # Exercise the real generation thread and its stopping criteria.
    def generate(streamer, stopping_criteria, max_new_tokens, **kwargs):
        assert max_new_tokens == 1
        ids = torch.tensor([[1, 2, 3, 4]])
        stopping_criteria(ids, None)
        streamer.on_finalized_text(partial, stream_end=True)
        return ids

    partial = '[{"name":"time","arguments":' if forced else '{"text":"abc'
    hy4_direct._model = Mock(generate=generate)
    hy4_direct._pytorch_model_config = {"context_length": 4 if context_cap else 32}
    hy4_direct.build_inputs_from_messages = Mock(
        return_value={"input_ids": torch.tensor([[1, 2, 3]])}
    )
    hy4_direct._json_processor = Mock()
    config = {
        "stream": stream,
        "max_tokens": 8 if context_cap else 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if forced:
        config.update(tools=TOOLS, tool_choice="required")
    else:
        config.update(response_format={"type": "json_object"})
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "json"}], config
    )
    choices = (
        [c for chunk in result for c in chunk["choices"]]
        if stream
        else result["choices"]
    )
    messages = [c["delta" if stream else "message"] for c in choices]
    assert choices[-1]["finish_reason"] == "length"
    assert not any(m.get("tool_calls") for m in messages)
    assert "".join(m.get("content") or "" for m in messages) == (
        "" if forced else partial
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time"}}]
)
@pytest.mark.parametrize("schema", [{}, '{"type":"object"}'])
async def test_hy4_sglang_rejects_conflicting_schema(choice, schema):
    from ....core.exceptions import InvalidModelRequestError
    from ..sglang.core import SGLANGVisionModel

    model = object.__new__(SGLANGVisionModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    model._forced_tool_chat = Mock()
    with pytest.raises(InvalidModelRequestError, match="json_schema"):
        await model.async_chat(
            [{"role": "user", "content": "time?"}],
            {"tools": TOOLS, "tool_choice": choice, "json_schema": schema},
        )
    model._forced_tool_chat.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["json_object", "schema", "schema_", "required", "named", "native"]
)
async def test_hy4_vllm_guided_defaults(mode, monkeypatch):
    from copy import deepcopy
    from unittest.mock import AsyncMock

    from packaging.version import Version

    from ..core import chat_context_var
    from ..vllm import core, utils

    # Without vLLM, a RuntimeError otherwise terminates the entire test worker.
    monkeypatch.setattr(utils, "VLLM_ENGINE_DEAD_ERRORS", ())
    monkeypatch.setattr(core, "VLLM_VERSION", Version("0.35.0"))
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    model = object.__new__(core.VLLMMultiModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.model_uid = "hy4"
    model.prepare_parse_reasoning_content(True, enable_thinking=False)
    model.prepare_parse_tool_calls()
    config = {
        "guided_json": None,
        "guided_json_object": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    schema = {"type": "object"}
    forced = mode in ("required", "named")
    if forced:
        config["response_format"] = {"type": "text"}
        config["tools"] = TOOLS
        config["tool_choice"] = (
            "required"
            if mode == "required"
            else {"type": "function", "function": {"name": "time"}}
        )
    elif mode == "native":
        config["guided_json"] = {}
    elif mode == "json_object":
        config["response_format"] = {"type": mode}
    else:
        config["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", mode: schema},
        }

    async def prepare(messages, options):
        return {"prompt": "prompt"}, [], options["chat_template_kwargs"], options

    model._prepare_chat_inputs = prepare
    text = '[{"name":"time","arguments":{}}]' if forced else "{}"
    model.async_generate = AsyncMock(
        return_value={
            "id": "id",
            "created": 1,
            "model": "hy4",
            "usage": {},
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        }
    )
    original = deepcopy(config)
    # The mocked prompt builder bypasses vLLM's request context setup.
    token = chat_context_var.set(dict(config["chat_template_kwargs"]))
    try:
        await model.async_chat([{"role": "user", "content": "time?"}], config)
    finally:
        chat_context_var.reset(token)
    options = model.async_generate.await_args.args[1]
    params = model._sanitize_generate_config(dict(options))
    if forced:
        assert params["guided_json"]["type"] == "array"
        assert params["guided_json"]["minItems"] == 1
    elif mode == "json_object":
        assert params["guided_json_object"] is True
    else:
        assert params["guided_json"] == ({} if mode == "native" else schema)
    assert config == original


@pytest.mark.parametrize("size", [1, 17, 1024])
@pytest.mark.parametrize("case", ["missing", "duplicate", "truncated", "valid"])
def test_hy4_stream_frame_recovery(size, case):
    model = ChatModelMixin()
    model.tool_parser = Hy4ToolParser()
    tools = [
        *TOOLS,
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                },
            },
        },
    ]
    field = (
        "<arg_key:opensource>code</arg_key:opensource>" "<arg_value:opensource>hello"
    )
    first = "<tool_call:opensource>write" + field
    if case in ("valid", "duplicate"):
        first += "</arg_value:opensource>"
    if case == "duplicate":
        first += field + "</arg_value:opensource>"
    text = "<tool_calls:opensource>" + first
    if case != "truncated":
        first += "</tool_call:opensource>"
        text = (
            "<tool_calls:opensource>"
            + first
            + "<tool_call:opensource>time</tool_call:opensource>"
            "</tool_calls:opensource>"
        )
    state, history, choices = {}, [""], []

    def feed(part, finish=None):
        chunk = {
            "id": "hy4",
            "model": "hy4",
            "choices": [
                {"index": 0, "delta": {"content": part}, "finish_reason": finish}
            ],
        }
        for result in model._post_process_completion_chunks(
            None,
            "hy4",
            chunk,
            previous_texts=history,
            tool_call_state=state,
            tools=tools,
        ):
            choices.extend(result["choices"])

    for offset in range(0, len(text), size):
        feed(text[offset : offset + size])
    if case == "valid":
        assert any(c["delta"].get("tool_calls") for c in choices)
    feed("", "length" if case == "truncated" else "stop")
    content = "".join(c["delta"].get("content") or "" for c in choices)
    calls = [t for c in choices for t in c["delta"].get("tool_calls") or []]
    assert content == ("" if case == "valid" else first)
    expected = [] if case == "truncated" else ["time"]
    if case == "valid":
        expected.insert(0, "write")
    assert [t["function"]["name"] for t in calls] == expected
    if calls:
        assert calls[-1]["function"]["arguments"] == "{}"
    assert [t["index"] for t in calls] == list(range(len(expected)))
    assert choices[-1]["finish_reason"] == ("tool_calls" if expected else "length")


@pytest.mark.parametrize("size", [1, 17, 1024])
@pytest.mark.parametrize(
    "case",
    [
        "truncated",
        "missing_close",
        "literal",
        "xml_example",
        "next_with_args",
        "one_sibling",
        "two_siblings",
    ],
)
def test_hy4_frame_boundaries(hy4_direct, size, case):
    import json

    sibling = "<tool_call:opensource>time</tool_call:opensource>"
    first = (
        "<tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource>"
        "<arg_value:opensource>hello"
    )
    if case == "missing_close":
        first += "</arg_value:opensource>"
    else:
        first += "</tool_call:opensource>"
    text = first + sibling
    suffix = "<arg_value:opensource>example" if case == "xml_example" else ""
    if case in ("literal", "xml_example"):
        text += suffix + "</arg_value:opensource></tool_call:opensource>"
    elif case in ("next_with_args", "one_sibling", "two_siblings"):
        count = {"next_with_args": 0, "one_sibling": 1, "two_siblings": 2}[case]
        separator = "\n" if count == 2 else ""
        text = (
            first
            + (separator + sibling) * count
            + separator
            + "<tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource>"
            "<arg_value:opensource>next</arg_value:opensource></tool_call:opensource>"
        )
    finish = "length" if case == "truncated" else "stop"

    class Source:
        finish_reason = finish

        def __iter__(self):
            for offset in range(0, len(text), size):
                yield text[offset : offset + size]

    hy4_direct.build_streaming_iter = Mock(return_value=(Source(), 3))
    tools = [
        *TOOLS,
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                },
            },
        },
    ]
    for stream in (False, True):
        result = hy4_direct.build_direct_chat_result(
            [{"role": "user", "content": "hi"}],
            {
                "tools": tools,
                "stream": stream,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        choices = (
            [c for chunk in result for c in chunk["choices"]]
            if stream
            else result["choices"]
        )
        messages = [c["delta" if stream else "message"] for c in choices]
        content = "".join(m.get("content") or "" for m in messages)
        calls = [t["function"] for m in messages for t in m.get("tool_calls") or []]
        if case == "truncated":
            assert not calls and content == text
            assert choices[-1]["finish_reason"] == "length"
        elif case in ("next_with_args", "one_sibling", "two_siblings"):
            assert choices[-1]["finish_reason"] == "tool_calls"
            assert content.strip() == first
            assert [call["name"] for call in calls] == ["time"] * count + ["write"]
            arguments = [json.loads(call["arguments"]) for call in calls]
            assert arguments == [{}] * count + [{"code": "next"}]
        else:
            assert choices[-1]["finish_reason"] == "tool_calls"
            assert len(calls) == 1
            if case in ("literal", "xml_example"):
                assert not content and calls[0]["name"] == "write"
                assert json.loads(calls[0]["arguments"]) == {
                    "code": "hello</tool_call:opensource>" + sibling + suffix
                }
            else:
                assert content == first and calls[0]["name"] == "time"


def _assert_hy4_bad_request(error):
    from ....api.restful_api import InferenceRequestRejected, RESTfulAPI

    with pytest.raises(InferenceRequestRejected) as rejected:
        RESTfulAPI.handle_request_limit_error(error)
    assert rejected.value.status_code == 400


@pytest.mark.asyncio
async def test_hy4_sglang_invalid_response_format():
    from ....core.exceptions import InvalidModelRequestError
    from ..sglang.core import SGLANGVisionModel

    model = object.__new__(SGLANGVisionModel)
    model.model_family = get_llm_family_by_name("Hy4")
    model.prepare_parse_reasoning_content(True, enable_thinking=True)
    with pytest.raises(InvalidModelRequestError, match="response_format") as error:
        await model.async_chat(
            [{"role": "user", "content": "time?"}],
            {
                "tools": TOOLS,
                "tool_choice": "required",
                "response_format": {"type": "json_object"},
            },
        )
    _assert_hy4_bad_request(error.value)


@pytest.mark.parametrize("kind", ["video_url", "audio_url"])
def test_hy4_transformers_unsupported_media(hy4_direct, kind):
    from ....core.exceptions import InvalidModelRequestError

    part = {"type": kind, kind: {"url": "https://example.org/media"}}
    with pytest.raises(InvalidModelRequestError, match="image_url") as error:
        hy4_direct.build_inputs_from_messages([{"role": "user", "content": [part]}], {})
    _assert_hy4_bad_request(error.value)


def test_hy4_llama_custom_name_reasoning_default():
    from copy import deepcopy

    from ..llama_cpp.core import XllamaCppModel

    model = object.__new__(XllamaCppModel)
    family = deepcopy(get_llm_family_by_name("Hy4"))
    family.model_name = "hy4-finetune"
    model.model_family = family
    assert model._sanitize_model_config({})["reasoning_content"] is True
    config = model._sanitize_model_config({"reasoning_content": False})
    assert config["reasoning_content"] is False


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "answer", ["answer", "<tool_call:opensource>other</tool_call:opensource>", None]
)
@pytest.mark.parametrize("launch_hidden", [True, False])
def test_hy4_hidden_reasoning_no_call(hy4_direct, stream, answer, launch_hidden):
    hy4_direct.prepare_parse_reasoning_content(not launch_hidden, enable_thinking=True)
    parts = ["private"]
    if answer is not None:
        parts.extend(["</think:opensource>", answer])
    hy4_direct.build_streaming_iter = Mock(return_value=(iter(parts), 3))
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "hi"}],
        {
            "tools": TOOLS,
            "stream": stream,
            "chat_template_kwargs": (
                {} if launch_hidden else {"reasoning_content": False}
            ),
        },
    )
    if stream:
        messages = [c["delta"] for chunk in result for c in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    assert "".join(m.get("content") or "" for m in messages) == (answer or "")
    assert not any(m.get("reasoning_content") or m.get("tool_calls") for m in messages)


@pytest.mark.parametrize("stream", [False, True])
def test_hy4_raw_chat_no_synthetic_tag(hy4_direct, stream):
    text = "plan</think:opensource>answer"
    hy4_direct.build_streaming_iter = Mock(return_value=(iter([text]), 3))
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "hi"}],
        {"stream": stream, "chat_template_kwargs": {"reasoning_content": False}},
    )
    if stream:
        deltas = [c["delta"] for chunk in result for c in chunk["choices"]]
        assert "".join(d.get("content") or "" for d in deltas) == text
    else:
        assert result["choices"][0]["message"]["content"] == text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sglang", "transformers", "vllm"])
@pytest.mark.parametrize(
    "options",
    [
        {"tool_choice": "required"},
        {"tool_choice": "required", "tools": []},
        {
            "tool_choice": {"type": "function", "function": {"name": "other"}},
            "tools": TOOLS,
        },
        {
            "tool_choice": "required",
            "tools": TOOLS,
            "response_format": {"type": "json_object"},
        },
    ],
)
async def test_hy4_invalid_forced_choice(hy4_direct, engine, options):
    from ....core.exceptions import InvalidModelRequestError
    from ..sglang.core import SGLANGVisionModel
    from ..vllm.core import VLLMMultiModel

    with pytest.raises(InvalidModelRequestError) as error:
        if engine == "transformers":
            hy4_direct.build_direct_chat_result([], options)
        else:
            cls = SGLANGVisionModel if engine == "sglang" else VLLMMultiModel
            model = object.__new__(cls)
            model.model_family = get_llm_family_by_name("Hy4")
            model.prepare_parse_reasoning_content(True, enable_thinking=False)
            await model.async_chat([], options)
    _assert_hy4_bad_request(error.value)


@pytest.mark.parametrize("opened", [True, False])
def test_hy4_prompt_metadata_overrides_default(hy4_direct, opened):
    from ..core import chat_context_var
    from ..utils import with_prompt_reasoning

    prompt = "assistant<think:opensource>" if opened else "assistant prefill"
    ctx = with_prompt_reasoning(
        {"reasoning_content": False}, prompt, hy4_direct.reasoning_parser
    )
    token = chat_context_var.set(ctx)
    try:
        assert hy4_direct._tool_prompt_opens_reasoning() is opened
    finally:
        chat_context_var.reset(token)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("opened", [True, False])
def test_hy4_grammar_activation_without_xgrammar(hy4_direct, opened, stream):
    import torch

    def encode(text, **kwargs):
        return [2, 3] if text == "<think:opensource>" else [4, 5]

    mask = Mock(return_value="masked")
    hy4_direct._tokenizer = Mock(encode=encode)
    hy4_direct._pytorch_model_config = {}
    ids = torch.tensor([[1, 2, 3] if opened else [1, 4, 5]])
    hy4_direct.build_inputs_from_messages = Mock(return_value={"input_ids": ids})
    hy4_direct._json_processor = Mock(
        side_effect=lambda fmt, active: hy4_direct._after_reasoning(mask, active)
    )

    def generate(kwargs):
        processor = kwargs["logits_processor"][0]
        assert processor(ids, "raw") == ("raw" if opened else "masked")
        assert processor(torch.tensor([[3, 4, 5]]), "raw") == "masked"
        assert processor(torch.tensor([[4, 5, 6]]), "raw") == "masked"
        return iter(["plan</think:opensource>{}"] if opened else ["{}"])

    hy4_direct._start_streaming_thread = generate
    result = hy4_direct.build_direct_chat_result(
        [{"role": "user", "content": "hi"}],
        {"stream": stream, "response_format": {"type": "json_object"}},
    )
    if stream:
        messages = [c["delta"] for chunk in result for c in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    assert "".join(m.get("content") or "" for m in messages) == "{}"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "prefill,opened",
    [
        ("<think:opensource>partial", True),
        ("<think:opensource>done</think:opensource>answer", False),
        ("OK", False),
    ],
)
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("call", [True, False])
def test_hy4_transformers_assistant_prefill(
    hy4_direct, prefill, opened, stream, enabled, call
):
    import torch

    header = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
    prompt = header + "<think:opensource>history" + header + prefill
    hy4_direct._tokenizer = Mock()
    hy4_direct._tokenizer.decode.return_value = prompt
    hy4_direct._tokenizer.encode.return_value = [1]
    hy4_direct._pytorch_model_config = {}
    hy4_direct.build_inputs_from_messages = Mock(
        return_value={"input_ids": torch.tensor([[1, 2, 3]])}
    )
    example = "<tool_call:opensource>time</tool_call:opensource>"
    parts = [example, "</think:opensource>"] if opened else []
    parts.append(example if call else "answer")
    hy4_direct._start_streaming_thread = Mock(return_value=iter(parts))
    result = hy4_direct.build_direct_chat_result(
        [{"role": "assistant", "content": prefill}],
        {
            "stream": stream,
            "tools": TOOLS,
            "chat_template_kwargs": {
                "raw_last_assistant": True,
                "enable_thinking": enabled,
                "reasoning_content": False,
            },
        },
    )
    if stream:
        messages = [c["delta"] for chunk in result for c in chunk["choices"]]
    else:
        messages = [result["choices"][0]["message"]]
    names = [t["function"]["name"] for m in messages for t in m.get("tool_calls") or []]
    assert names == (["time"] if call else [])
    content = "".join(m.get("content") or "" for m in messages)
    assert content == ("" if call else "answer")


@pytest.mark.parametrize("mode", ["json_object", "json_schema", "required", "named"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("expose", [False, True])
def test_hy4_constrained_prefill(hy4_direct, mode, stream, opened, expose):
    import json
    from copy import deepcopy

    import torch

    prompt = "<think:opensource>partial" if opened else "OK"
    hy4_direct._tokenizer = Mock()
    hy4_direct._tokenizer.decode.return_value = prompt
    hy4_direct._tokenizer.encode.return_value = [1]
    hy4_direct._pytorch_model_config = {}
    hy4_direct._processor = Mock()
    hy4_direct._device = "cpu"
    render = hy4_direct._processor.apply_chat_template
    render.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
    hy4_direct._json_processor = Mock()
    context = {
        "raw_last_assistant": True,
        "enable_thinking": False,
        "reasoning_content": expose,
    }
    config = {"stream": stream, "chat_template_kwargs": context}
    forced = mode in ("required", "named")
    if forced:
        config["tools"] = TOOLS
        config["tool_choice"] = (
            "required"
            if mode == "required"
            else {"type": "function", "function": {"name": "time"}}
        )
    elif mode == "json_schema":
        config["response_format"] = {
            "type": mode,
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }
    else:
        config["response_format"] = {"type": mode}
    original = deepcopy(config)
    parts = ["plan", "</think:opensource>"] if opened else []
    parts.append('[{"name":"time","arguments":{}}]' if forced else '{"answer":42}')
    hy4_direct._start_streaming_thread = Mock(return_value=iter(parts))
    result = hy4_direct.build_direct_chat_result(
        [{"role": "assistant", "content": prompt}], config
    )
    choices = (
        [c for chunk in result for c in chunk["choices"]]
        if stream
        else result["choices"]
    )
    assert render.call_count == 1
    assert render.call_args.kwargs["enable_thinking"] is False
    assert render.call_args.kwargs["reasoning_effort"] == "no_think"
    assert "reasoning_content" not in render.call_args.kwargs
    assert config == original
    assert hy4_direct._json_processor.call_args.args[1] is opened
    messages = [c["delta" if stream else "message"] for c in choices]
    reasoning = "".join(m.get("reasoning_content") or "" for m in messages)
    assert reasoning.strip() == ("plan" if opened and expose else "")
    if forced:
        assert choices[-1]["finish_reason"] == "tool_calls"
        calls = [t for m in messages for t in m.get("tool_calls") or []]
        assert [t["function"]["name"] for t in calls] == ["time"]
    else:
        content = "".join(m.get("content") or "" for m in messages)
        assert json.loads(content) == {"answer": 42}


@pytest.mark.parametrize("enabled", [True, False])
def test_hy4_null_thinking(enabled):
    parser = ReasoningParser(
        reasoning_content=True,
        enable_thinking=enabled,
        allow_disable_thinking=True,
        reasoning_start_tag="<think:opensource>",
        reasoning_end_tag="</think:opensource>",
    )
    config = {
        "chat_template_kwargs": {"enable_thinking": None, "reasoning_effort": "high"}
    }
    ctx = ChatModelMixin._get_chat_template_kwargs_from_generate_config(config, parser)
    assert ctx["enable_thinking"] is enabled
    assert ctx["reasoning_effort"] == ("high" if enabled else "no_think")


def test_hy4_vllm_runtime_version(monkeypatch):
    import sys
    from types import SimpleNamespace

    from ..vllm.core import VLLMMultiModel

    model = object.__new__(VLLMMultiModel)
    model.model_family = get_llm_family_by_name("Hy4")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__="0.34.0"))
    with pytest.raises(ValueError, match="Hy4 requires vLLM >= 0.35.0"):
        model.load()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sglang"])
async def test_hy4_anthropic_invalid_image_tool(engine, hy4_engine):
    from ....core.exceptions import InvalidModelRequestError

    config = {
        "tools": TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "missing"}},
        "_anthropic_request": True,
    }
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "image"}}],
        }
    ]
    with pytest.raises(InvalidModelRequestError):
        await hy4_engine.async_prepare_anthropic_request(messages, config)
    with pytest.raises(InvalidModelRequestError):
        await hy4_engine.async_chat(messages, config)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sglang"])
@pytest.mark.parametrize(
    "mode", ["json_object", "json_schema", "anthropic", "required", "anthropic_forced"]
)
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("plugin", [False, True])
@pytest.mark.parametrize("disabled", [False, True])
async def test_hy4_sglang_structured_prefill(
    engine, hy4_engine, mode, opened, plugin, disabled, monkeypatch
):
    import sys
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ..core import chat_context_var

    model = hy4_engine
    model._model_config = {"reasoning_parser": "xinference_test"}
    model._active_request_ids = set()
    if not plugin:
        model._model_config = {}
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(
            GenerateReqInput=SimpleNamespace(
                __dataclass_fields__={"require_reasoning": None}
            )
        ),
    )
    config = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }
    }
    forced = mode in ("required", "anthropic_forced")
    if mode == "json_object":
        config = {
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": True},
        }
    elif mode == "anthropic":
        config["_anthropic_request"] = True
    elif mode == "required":
        config = {"tools": TOOLS, "tool_choice": "required"}
    elif mode == "anthropic_forced":
        config.update(_anthropic_request=True, tools=TOOLS, tool_choice="required")
    messages = [{"role": "user", "content": "time?"}]
    if disabled:
        config["chat_template_kwargs"] = {"enable_thinking": False}
    if disabled or not opened or mode == "anthropic_forced":
        prefill = "<think:opensource>partial" if opened else "OK"
        messages.append({"role": "assistant", "content": prefill})
        config.setdefault("chat_template_kwargs", {})["raw_last_assistant"] = True
    answer = '[{"name":"time","arguments":{}}]' if forced else "{}"
    model._non_stream_generate = AsyncMock(
        return_value={
            "text": ("plan</think:opensource>" if opened else "") + answer,
            "meta_info": {
                "prompt_tokens": 12,
                "completion_tokens": 1,
                "finish_reason": {"type": "stop"},
            },
        }
    )
    token = chat_context_var.set({})
    try:
        if opened and not plugin:
            from ....core.exceptions import InvalidModelRequestError

            with pytest.raises(InvalidModelRequestError, match="enable_thinking=false"):
                await model.async_chat(messages, config)
            model._non_stream_generate.assert_not_awaited()
            return
        result = await model.async_chat(messages, config)
    finally:
        chat_context_var.reset(token)
    params = model._non_stream_generate.call_args.kwargs
    assert params.get("require_reasoning") is (opened if plugin else None)
    assert params["json_schema"]
    message = result["choices"][0]["message"]
    if forced:
        assert message["tool_calls"][0]["function"]["name"] == "time"
    else:
        assert message["content"] == answer


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("stream", [False, True])
async def test_hy4_hidden_json_reasoning(engine, hy4_engine, stream, monkeypatch):
    from types import SimpleNamespace

    from ..core import chat_context_var
    from ..vllm import core

    if engine == "vllm":
        monkeypatch.setattr(core, "StructuredOutputsParams", object)
        hy4_engine._structured_outputs_config = Mock(
            return_value=SimpleNamespace(reasoning_parser="xinference_test")
        )
    _mock_hy4_generation(hy4_engine, 'plan</think:opensource>{"answer":42}', stream)
    config = {
        "stream": stream,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_content": False},
    }
    token = chat_context_var.set({})
    try:
        result = await hy4_engine.async_chat(
            [{"role": "user", "content": "json"}], config
        )
        messages = (
            [c["delta"] async for chunk in result for c in chunk["choices"]]
            if stream
            else [result["choices"][0]["message"]]
        )
    finally:
        chat_context_var.reset(token)
    assert "".join(m.get("content") or "" for m in messages) == '{"answer":42}'
    assert not any(m.get("reasoning_content") for m in messages)


@pytest.mark.parametrize("engine", ["vllm"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "time"}}]
)
def test_hy4_vllm_forced_null_thinking(
    engine, hy4_engine, enabled, choice, monkeypatch
):
    from types import SimpleNamespace

    from ..vllm import core

    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    hy4_engine._structured_outputs_config = Mock(
        return_value=SimpleNamespace(reasoning_parser="xinference_test")
    )
    hy4_engine.prepare_parse_reasoning_content(True, enable_thinking=enabled)
    config = {
        "tools": TOOLS,
        "tool_choice": choice,
        "chat_template_kwargs": {"enable_thinking": None},
    }
    prepared = hy4_engine._prepare_openai_forced_tool_config(config)
    assert prepared["chat_template_kwargs"]["enable_thinking"] is enabled
    assert prepared.get("_structured_reasoning", False) is enabled
    assert config["chat_template_kwargs"]["enable_thinking"] is None


@pytest.mark.parametrize("engine", ["vllm"])
@pytest.mark.parametrize(
    "prefill,opened",
    [
        (None, False),
        ("OK", False),
        ("<think:opensource>partial", True),
        ("<think:opensource>done</think:opensource>OK", False),
    ],
)
@pytest.mark.parametrize("history", [False, True])
def test_hy4_vllm_reasoning_boundary(engine, hy4_engine, prefill, opened, history):
    from types import SimpleNamespace

    from ..utils import hy4_prompt_is_closed

    def encode(text, **kwargs):
        return list(map(ord, text))

    parser = hy4_engine.reasoning_parser
    parser.bind_tokenizer(SimpleNamespace(encode=encode))
    messages = [
        {"role": "user", "content": "<think:opensource>quoted" if history else "json"}
    ]
    context = {
        "enable_thinking": True,
        "raw_last_assistant": True,
        "add_generation_prompt": prefill is not None,
    }
    if prefill is not None:
        messages.append({"role": "assistant", "content": prefill})
    prompt = hy4_engine.get_full_context(
        messages, hy4_engine.model_family.chat_template, **context
    )
    config = {"response_format": {"type": "json_object"}, "_structured_reasoning": True}
    rendered = hy4_engine._prepare_structured_reasoning_prompt(prompt, config, context)
    assert rendered == prompt
    assert hy4_prompt_is_closed(rendered, parser) is not opened
    assert parser.is_reasoning_end(encode(rendered)) is not opened


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize(
    "controls", [{"enable_thinking": False}, {"reasoning_effort": "no_think"}]
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("forced", [False, True])
async def test_hy4_open_prefill_overrides_disabled_thinking(
    engine, hy4_engine, controls, stream, forced, monkeypatch
):
    from types import SimpleNamespace

    from ..core import chat_context_var
    from ..vllm import core

    model = hy4_engine
    if engine == "vllm":
        monkeypatch.setattr(core, "StructuredOutputsParams", object)
        model._structured_outputs_config = Mock(
            return_value=SimpleNamespace(reasoning_parser="xinference_test")
        )
    config = {
        "stream": stream,
        "chat_template_kwargs": {
            **controls,
            "raw_last_assistant": True,
            "reasoning_content": False,
        },
    }
    if forced:
        config.update(tools=TOOLS, tool_choice="required")
    else:
        config["response_format"] = {"type": "json_object"}
    answer = '[{"name":"time","arguments":{}}]' if forced else "{}"
    _mock_hy4_generation(
        model, "plan</think:opensource>" + answer, stream and not forced
    )
    token = chat_context_var.set({})
    try:
        result = await model.async_chat(
            [
                {"role": "user", "content": "time?"},
                {"role": "assistant", "content": "<think:opensource>partial"},
            ],
            config,
        )
        messages = (
            [c["delta"] async for chunk in result for c in chunk["choices"]]
            if stream
            else [result["choices"][0]["message"]]
        )
    finally:
        chat_context_var.reset(token)
    args = model.async_generate.call_args.args
    prompt = args[0]
    if isinstance(prompt, dict):
        prompt = prompt["prompt"]
    assert prompt.endswith("<think:opensource>partial")
    if engine == "vllm":
        assert args[1]["_structured_reasoning"] is True
    assert not any(m.get("reasoning_content") for m in messages)
    if forced:
        assert any(m.get("tool_calls") for m in messages)
    else:
        assert "".join(m.get("content") or "" for m in messages) == answer
