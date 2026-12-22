# Copyright 2022-2026 Xinference Holdings Pte. Ltd
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import jsonschema
import pytest

from ...tool_controls import (
    StrictToolArgumentsError,
    convert_forced_completion,
    prepare_forced_tools,
    single_tool_stream,
    validate_forced_tool_choice,
)
from .. import core


def tools():
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "type": "object",
                    "$defs": {"path": {"type": "string"}},
                    "properties": {"file_path": {"$ref": "#/$defs/path"}},
                    "required": ["file_path"],
                    "additionalProperties": False,
                },
            },
        }
        for name in ("Read", "Delete")
    ]


def completion(text, finish_reason="stop"):
    return {
        "id": "chat-test",
        "model": "qwen",
        "created": 1,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 10, "total_tokens": 52},
    }


@pytest.mark.parametrize("unsupported", [None, "sampling", "markers", "disabled"])
@pytest.mark.parametrize(
    "model_class", [core.VLLMModel, core.VLLMChatModel, core.VLLMMultiModel]
)
def test_manual_thinking_budget_native_mapping(monkeypatch, unsupported, model_class):
    from ...reasoning_parser import ReasoningParser

    def sampling(*, thinking_token_budget=None):
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            SamplingParams=(lambda: None) if unsupported == "sampling" else sampling
        ),
    )
    instance = object.__new__(model_class)
    instance.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    reasoning = SimpleNamespace(
        reasoning_start_str="<think>",
        reasoning_end_str="custom" if unsupported == "markers" else "</think>",
    )
    instance._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            reasoning_config=None if unsupported == "disabled" else reasoning
        )
    )
    config = {
        "chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 1024}
    }
    if unsupported:
        with pytest.raises(NotImplementedError, match="thinking budgets require"):
            instance._apply_thinking_budget(config)
    else:
        instance._apply_thinking_budget(config)
        assert config["thinking_token_budget"] == 1024
    instance.model_family = SimpleNamespace(reasoning_effort=None)
    assert instance.get_reasoning_capabilities()["supports_thinking_budget"] is (
        unsupported is None
    )


@pytest.mark.parametrize("anthropic", [False, True])
def test_native_budget_forwarding_for_both_protocols(monkeypatch, anthropic):
    from packaging.version import Version

    monkeypatch.setattr(core, "VLLM_VERSION", Version("0.28.0"))
    config = {"thinking_token_budget": 16, "_anthropic_request": anthropic}
    sanitized = core.VLLMModel._sanitize_generate_config(config)
    assert sanitized.get("thinking_token_budget") == 16


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [core.VLLMChatModel, core.VLLMMultiModel])
@pytest.mark.parametrize("forced", [False, True])
@pytest.mark.parametrize("preopened", [False, True])
async def test_adaptive_structured_output_after_replayed_tool_reasoning(
    cls, forced, preopened
):
    from ...reasoning_parser import ReasoningParser

    instance = object.__new__(cls)
    instance.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        reasoning_content=True,
    )
    tokenizer = SimpleNamespace(encode=lambda text, **kw: list(text.encode()))
    instance.reasoning_parser.bind_tokenizer(tokenizer)
    family = json.loads((Path(__file__).parents[2] / "models/qwen3.json").read_text())[
        0
    ]
    messages = [
        {"role": "user", "content": "Read the file"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Inspect it first",
            "tool_calls": [
                {
                    "id": "call1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": {"file_path": "a"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call1", "content": "file data"},
    ]
    prompt = instance._build_from_raw_template(
        messages, family["chat_template"], enable_thinking=True
    )
    assert prompt.endswith("<|im_start|>assistant\n") and "</think>" in prompt
    if preopened:
        prompt += "<think>\n"
    context = {"enable_thinking": True, "reasoning_content": True}
    instance._validate_forced_tools = lambda _: None

    async def prepare(_messages, config):
        core.chat_context_var.set(context)
        rendered = {"prompt": prompt} if cls is core.VLLMMultiModel else prompt
        return rendered, [], context, config

    instance._prepare_chat_inputs = prepare
    payload = (
        '[{"name":"Read","arguments":{"file_path":"a"}}]' if forced else '{"answer":42}'
    )
    generated_prompts = []

    async def generate(rendered, *args, **kwargs):
        assert args[0]["_anthropic_request"] is True
        text = rendered["prompt"] if isinstance(rendered, dict) else rendered
        generated_prompts.append(text)
        # Match vLLM's initial grammar gate on the complete prompt token IDs.
        ended = instance.reasoning_parser.is_reasoning_end(tokenizer.encode(text))
        output = payload if ended else "plan</think>" + payload
        return {
            "id": "test",
            "model": "test",
            "created": 1,
            "choices": [{"index": 0, "text": output, "finish_reason": "stop"}],
            "usage": {},
        }

    instance.async_generate = generate
    instance.async_chat = lambda *args, **kwargs: cls.async_chat.__wrapped__(
        instance, *args, **kwargs
    )
    config = {
        "_anthropic_request": True,
        "chat_template_kwargs": context,
        "response_format": {"type": "json_object"},
    }
    if forced:
        config.update(tools=tools(), tool_choice="required")
    instance.lora_requests = []
    instance._get_tokenizer = AsyncMock(return_value=tokenizer)
    instance._gen_tokens_prompt = AsyncMock(
        side_effect=lambda _tokenizer, rendered, _config: {
            "prompt_token_ids": tokenizer.encode(
                rendered["prompt"] if isinstance(rendered, dict) else rendered
            )
        }
    )
    token = core.chat_context_var.set(context)
    try:
        count = await instance.async_count_tokens(messages, config)
        result = await instance.async_chat(messages, config)
    finally:
        core.chat_context_var.reset(token)
    message = result["choices"][0]["message"]
    assert generated_prompts[0].endswith("assistant\n<think>\n")
    assert generated_prompts[0].count("<think>") == 2
    assert count == len(tokenizer.encode(generated_prompts[0]))
    assert message["reasoning_content"].strip() == "plan"
    if forced:
        assert message["tool_calls"][0]["function"]["name"] == "Read"
    else:
        assert json.loads(message["content"]) == {"answer": 42}


def test_forced_named_tool_schema_restricts_name_arguments_and_count():
    config = {
        "tools": tools(),
        "tool_choice": {"type": "function", "function": {"name": "Read"}},
        "parallel_tool_calls": False,
    }
    original = copy.deepcopy(config)
    messages = [{"role": "user", "content": "Delete the file"}]
    prepared, generated, _ = prepare_forced_tools(messages, config)
    schema = generated["response_format"]["json_schema"]["schema"]
    valid = [{"name": "Read", "arguments": {"file_path": "/tmp/a"}}]
    jsonschema.validate(valid, schema)
    for bad in (
        [{"name": "Delete", "arguments": {"file_path": "/tmp/a"}}],
        [{"name": "Read", "arguments": '{"file_path": "/tmp/a"}'}],
        [{"name": "Read"}],
        valid * 2,
        [],
    ):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)
    assert generated["_require_structured_output"] is True
    assert "tool definitions" in prepared[0]["content"]
    assert config == original
    assert messages == [{"role": "user", "content": "Delete the file"}]


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "Read"}}]
)
def test_forced_tools_accept_one_shot_tool_iterables(choice):
    # pydantic yields OpenAI ``Iterable[...]`` tools as a list_iterator; it used
    # to be exhausted by enumerate() before json.dumps() raised TypeError.
    prepared, generated, _ = prepare_forced_tools(
        [], {"tools": iter(tools()), "tool_choice": choice}
    )
    expected = tools() if choice == "required" else tools()[:1]
    assert prepared[0]["content"].endswith(json.dumps(expected, ensure_ascii=False))
    variants = generated["response_format"]["json_schema"]["schema"]["items"]["oneOf"]
    assert [v["properties"]["name"]["const"] for v in variants] == [
        t["function"]["name"] for t in expected
    ]


@pytest.mark.parametrize(
    "config",
    [
        {"tool_choice": "required"},
        {"tool_choice": "required", "tools": []},
        {
            "tool_choice": {"type": "function", "function": {"name": "missing"}},
            "tools": iter(tools()),
        },
    ],
    ids=["required-without-tools", "required-empty-tools", "named-not-declared"],
)
def test_native_forced_choice_validation_rejects_unmatched_tools(config):
    with pytest.raises(ValueError, match="requires a declared tool"):
        validate_forced_tool_choice(config)


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "Read"}}]
)
def test_native_forced_choice_validation_keeps_tools_for_rendering(choice):
    config = {"tools": iter(tools()), "tool_choice": choice}
    validate_forced_tool_choice(config)
    # Validation only checks the choice; the one-shot iterator stays usable.
    assert config == {"tools": tools(), "tool_choice": choice}


def test_required_choice_preserves_alternatives_and_rejects_unknown_names():
    _, generated, _ = prepare_forced_tools(
        [], {"tools": tools(), "tool_choice": "required"}
    )
    schema = generated["response_format"]["json_schema"]["schema"]
    jsonschema.validate(
        [
            {"name": "Delete", "arguments": {"file_path": "/tmp/a"}},
            {"name": "Read", "arguments": {"file_path": "/tmp/b"}},
        ],
        schema,
    )
    with pytest.raises(ValueError, match="declared tool"):
        prepare_forced_tools(
            [], {"tools": tools(), "tool_choice": {"function": {"name": "missing"}}}
        )


@pytest.mark.parametrize("additional", [None, False])
def test_forced_tool_arguments_keep_names_in_any_order(additional):
    # Grammar backends emit object properties in schema order. Embedding the
    # parameter schema renamed (confirm -> confirm_true) or dropped optional
    # arguments that the model wrote after a later required one.
    parameters = {
        "type": "object",
        "properties": {
            "confirm": {"type": "boolean"},
            "note": {"type": "string"},
            "title": {"type": "string"},
        },
        "required": ["title"],
    }
    if additional is not None:
        parameters["additionalProperties"] = additional
    declared = [
        {
            "type": "function",
            "function": {"name": "create_item", "parameters": parameters},
        }
    ]
    prepared, generated, _ = prepare_forced_tools(
        [], {"tools": declared, "tool_choice": "required"}
    )
    schema = generated["response_format"]["json_schema"]["schema"]
    (variant,) = schema["items"]["oneOf"]
    assert variant["properties"]["arguments"] == {"type": "object"}
    assert "$defs" not in schema
    arguments = {"title": "Weekly report", "note": "draft", "confirm": True}
    jsonschema.validate([{"name": "create_item", "arguments": arguments}], schema)
    # The model still sees the full parameter schema in the instruction.
    assert prepared[0]["content"].endswith(json.dumps(declared, ensure_ascii=False))
    assert declared[0]["function"]["parameters"] == parameters


@pytest.mark.parametrize(
    "function", [{"name": "now"}, {"name": "now", "parameters": None}]
)
def test_forced_tool_without_parameters_takes_empty_arguments(function):
    # OpenAI allows omitting ``parameters`` for a function with no arguments.
    _, generated, _ = prepare_forced_tools(
        [],
        {
            "tools": [{"type": "function", "function": function}],
            "tool_choice": "required",
        },
    )
    schema = generated["response_format"]["json_schema"]["schema"]
    jsonschema.validate([{"name": "now", "arguments": {}}], schema)


def test_truncated_arguments_never_become_executable_calls():
    result = convert_forced_completion(completion('[{"name":', "length"), {})
    assert result["choices"][0]["finish_reason"] == "length"
    assert not result["choices"][0]["message"].get("tool_calls")
    assert result["choices"][0]["message"]["content"] is None
    with pytest.raises(RuntimeError, match="invalid JSON"):
        convert_forced_completion(completion("not JSON"), {})


def test_required_tool_calls_use_each_tools_strict_setting():
    declared = tools()
    declared[0]["function"]["strict"] = True
    _, _, validators = prepare_forced_tools(
        [], {"tools": declared, "tool_choice": "required"}
    )
    calls = [
        {"name": "Delete", "arguments": {"file_path": 1}},
        {"name": "Read", "arguments": {"file_path": "/tmp/a"}},
    ]
    result = convert_forced_completion(completion(json.dumps(calls)), validators)
    returned = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in returned] == [
        call["arguments"] for call in calls
    ]
    calls[1]["arguments"]["file_path"] = 1
    with pytest.raises(StrictToolArgumentsError):
        convert_forced_completion(completion(json.dumps(calls)), validators)


def test_strict_tool_schema_does_not_retrieve_external_references():
    declared = tools()[:1]
    function = declared[0]["function"]
    function["strict"] = True
    function["parameters"]["properties"]["file_path"] = {
        "$ref": "https://example.invalid/schema"
    }
    _, _, validators = prepare_forced_tools(
        [], {"tools": declared, "tool_choice": "required"}
    )
    generated = completion('[{"name":"Read","arguments":{"file_path":"/tmp/a"}}]')
    with pytest.raises(StrictToolArgumentsError, match="Could not resolve"):
        convert_forced_completion(generated, validators)


@pytest.mark.asyncio
async def test_forced_stream_uses_constrained_generation_and_reports_usage(monkeypatch):
    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = None
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="qwen3", enable_in_reasoning=False
            )
        )
    )
    generated_completion = completion(
        '[{"name":"Read","arguments":{"file_path":"/tmp/a"}}]'
    )
    generated_completion["choices"][0]["message"]["reasoning_content"] = "plan"
    model.async_chat = AsyncMock(return_value=generated_completion)
    config = {
        "tools": tools(),
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    stream = await model._forced_tool_chat([], config, "request")
    chunks = [c async for c in stream]
    generated = model.async_chat.call_args.args[1]
    assert generated["_require_structured_output"] is True
    assert generated["stream"] is False
    assert "tool_choice" not in generated
    assert len(chunks[0]["choices"][0]["delta"]["tool_calls"]) == 1
    assert chunks[0]["choices"][0]["delta"]["reasoning_content"] == "plan"
    assert chunks[0]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["prompt_tokens"] == 42


@pytest.mark.asyncio
async def test_serial_stream_keeps_one_call_and_closes_upstream():
    closed = []

    async def source():
        try:
            for calls in (
                [{"index": 2, "id": "a"}, {"index": 3, "id": "b"}],
                [
                    {"index": 3, "function": {"arguments": "ignored"}},
                    {"index": 2, "function": {"arguments": "kept"}},
                ],
            ):
                yield {"choices": [{"index": 0, "delta": {"tool_calls": calls}}]}
            yield {"choices": [], "usage": {"prompt_tokens": 42}}
        finally:
            closed.append(True)

    chunks = [c async for c in single_tool_stream(source())]
    assert [
        [c["index"] for c in chunk["choices"][0]["delta"]["tool_calls"]]
        for chunk in chunks[:-1]
    ] == [[2], [2]]
    assert chunks[-1]["usage"]["prompt_tokens"] == 42
    assert closed == [True]


@pytest.mark.asyncio
async def test_vllm_counting_uses_generation_preparation_and_loaded_tokenizer():
    model = object.__new__(core.VLLMChatModel)
    model.lora_requests = []
    tokenizer = object()
    model._prepare_chat_inputs = AsyncMock(
        return_value=("rendered-with-tools", tools(), {}, {})
    )
    model._get_tokenizer = AsyncMock(return_value=tokenizer)
    model._gen_tokens_prompt = AsyncMock(
        return_value={"prompt_token_ids": [1, 2, 3, 4]}
    )
    messages = [{"role": "user", "content": "hello"}]
    config = {"tools": tools()}
    assert await model.async_count_tokens(messages, config) == 4
    model._gen_tokens_prompt.assert_awaited_once_with(
        tokenizer, "rendered-with-tools", {}
    )
    assert "tools" in config


@pytest.mark.asyncio
async def test_multimodal_count_uses_engine_preprocessor_without_generation(
    monkeypatch,
):
    model = object.__new__(core.VLLMMultiModel)
    model.lora_requests = []
    model._prepare_chat_inputs = AsyncMock(
        return_value=(
            {"prompt": "vision", "multi_modal_data": {"image": [object()]}},
            [],
            {},
            {},
        )
    )
    model._get_tokenizer = AsyncMock(return_value=object())
    engine_prompt = {
        "prompt_token_ids": [1, 2],
        "multi_modal_data": {"image": [object()]},
    }
    model._gen_tokens_prompt = AsyncMock(return_value=engine_prompt)
    seen = []

    def process_inputs(request_id, prompt, params, **kwargs):
        assert prompt is engine_prompt
        seen.append(request_id)
        return SimpleNamespace(prompt_token_ids=list(range(87)))

    original_cache = object()
    mm_processor = SimpleNamespace(cache=original_cache)
    renderer = SimpleNamespace(mm_processor=mm_processor)

    class Processor:
        def __init__(self):
            self.renderer = renderer

        def process_inputs(self, *args, **kwargs):
            assert self.renderer is not renderer
            assert self.renderer.mm_processor.cache is None
            return process_inputs(*args, **kwargs)

    model._engine = SimpleNamespace(
        input_processor=Processor(),
        get_supported_tasks=AsyncMock(return_value=("generate",)),
    )
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kwargs: kwargs)
    )
    assert await model.async_count_tokens([], {}) == 87
    assert seen[0].startswith("count-")
    assert renderer.mm_processor.cache is original_cache


def test_forced_choice_requires_engine_constraints_and_disallows_thinking(monkeypatch):
    from ...reasoning_parser import ReasoningParser

    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    model._engine = None
    monkeypatch.setattr(core, "GuidedDecodingParams", None)
    monkeypatch.setattr(core, "StructuredOutputsParams", None)
    with pytest.raises(NotImplementedError, match="structured decoding"):
        model._validate_forced_tools({"tool_choice": "required"})
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    with pytest.raises(NotImplementedError, match="with thinking"):
        model._validate_forced_tools(
            {
                "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": True},
            }
        )
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="qwen3", enable_in_reasoning=False
            )
        )
    )
    model._validate_forced_tools(
        {"tool_choice": "required", "chat_template_kwargs": {"enable_thinking": True}}
    )
    with pytest.raises(ValueError, match="manual thinking"):
        model._validate_forced_tools(
            {
                "tool_choice": "required",
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "thinking_budget": 1024,
                },
            }
        )


@pytest.mark.parametrize(
    "model_name",
    ["DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1214"],
)
@pytest.mark.parametrize(
    "controls,launch,expected",
    [
        ({"thinking": True}, False, True),
        ({"enable_thinking": True}, False, True),
        ({"reasoning_effort": "high"}, True, True),
        ({"reasoning_effort": "high"}, False, False),
        ({"reasoning_effort": "none", "thinking": True}, True, False),
        ({"reasoning_content": True}, True, False),
    ],
)
def test_deepseek_v41_forced_tool_thinking_controls(
    monkeypatch, model_name, controls, launch, expected
):
    from ...reasoning_parser import ReasoningParser

    model = object.__new__(core.VLLMMultiModel)
    model.model_family = next(
        family
        for family in core.BUILTIN_LLM_FAMILIES
        if family.model_name == model_name
    )
    model.reasoning_parser = ReasoningParser(
        True, "<think>", "</think>", enable_thinking=launch
    )
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    structured = SimpleNamespace(
        reasoning_parser="xinference_auto", enable_in_reasoning=False
    )
    model._structured_outputs_config = lambda: structured
    config = {
        "tools": tools(),
        "tool_choice": "required",
        "chat_template_kwargs": controls,
    }
    prepared = model.prepare_reasoning_request(config)
    context = prepared["chat_template_kwargs"]
    assert context["enable_thinking"] is context["thinking"] is expected
    assert model.reasoning_parser.enable_thinking is launch
    # Generation revalidates the configuration returned by REST preflight.
    assert model._prepare_openai_forced_tool_config(prepared) == prepared
    if expected:
        structured.enable_in_reasoning = True
        with pytest.raises(NotImplementedError, match="reasoning boundary"):
            model.prepare_reasoning_request(config)


def test_non_reasoning_model_can_force_tools_without_reasoning_plugin(monkeypatch):
    from ...reasoning_parser import ReasoningParser

    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = ReasoningParser(enable_thinking=True)
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(reasoning_parser="")
        )
    )
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    model._validate_forced_tools({"tool_choice": "required"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "required_flag", ["_require_structured_output", "_structured_reasoning"]
)
async def test_required_constraint_cannot_fall_back_to_unconstrained_generation(
    monkeypatch, required_flag
):
    from packaging import version

    from .. import utils

    # A host without vLLM uses RuntimeError as its engine-death fallback;
    # this test intentionally raises a normal NotImplementedError.
    monkeypatch.setattr(utils, "VLLM_ENGINE_DEAD_ERRORS", ())

    def broken_constraint(**kwargs):
        raise ValueError("unsupported schema")

    package = SimpleNamespace()
    sampling = SimpleNamespace(SamplingParams=lambda **kwargs: None)
    package.sampling_params = sampling
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)
    monkeypatch.setattr(core, "VLLM_INSTALLED", True)
    monkeypatch.setattr(core, "VLLM_VERSION", version.parse("0.19.0"))
    monkeypatch.setattr(core, "GuidedDecodingParams", None)
    monkeypatch.setattr(core, "StructuredOutputsParams", broken_constraint)
    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = None
    model.lora_requests = []
    with pytest.raises(
        NotImplementedError, match="required structured output constraint"
    ):
        await model.async_generate(
            "prompt",
            {required_flag: True, "guided_json": {"type": "object"}},
        )


@pytest.mark.asyncio
async def test_backend_preparation_preserves_controls_and_counts_prompt(monkeypatch):
    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = None
    model.model_family = SimpleNamespace(model_ability=["chat", "tools"])
    model.async_count_tokens = AsyncMock(return_value=42)
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    prepared = await model.async_prepare_anthropic_request(
        [{"role": "user", "content": "read"}],
        {"tools": tools(), "tool_choice": "required", "parallel_tool_calls": False},
    )
    assert prepared["generate_config"]["tool_choice"] == "required"
    assert prepared["generate_config"]["parallel_tool_calls"] is False
    assert prepared["input_tokens"] == 42


@pytest.mark.asyncio
@pytest.mark.parametrize("format_type", ["json_schema", "json_object"])
async def test_json_thinking_requires_structured_reasoning_at_preparation(
    monkeypatch, format_type
):
    from ...reasoning_parser import ReasoningParser

    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    model._engine = None
    monkeypatch.setattr(core, "StructuredOutputsParams", object)
    with pytest.raises(NotImplementedError, match="with thinking"):
        await model.async_prepare_anthropic_request(
            [],
            {
                "response_format": {"type": format_type},
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [core.VLLMChatModel, core.VLLMMultiModel])
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "Read"}}]
)
async def test_openai_tool_choice_keeps_the_legacy_path(cls, choice):
    instance = object.__new__(cls)
    instance._engine = None
    instance.reasoning_parser = None
    prompt = {"prompt": "prompt"} if cls is core.VLLMMultiModel else "prompt"
    instance._prepare_chat_inputs = AsyncMock(return_value=(prompt, [], {}, {}))
    instance._forced_tool_chat = AsyncMock(
        side_effect=AssertionError("OpenAI must not opt into new forced decoding")
    )
    generated = {
        "id": "test",
        "model": "test",
        "created": 1,
        "choices": [{"text": "answer", "finish_reason": "stop"}],
        "usage": {},
    }
    instance.async_generate = AsyncMock(return_value=generated)
    result = await cls.async_chat.__wrapped__(
        instance, [], {"tools": tools(), "tool_choice": choice}
    )
    assert result["choices"][0]["message"]["content"] == "answer"
    assert "tool_choice" not in instance._prepare_chat_inputs.call_args.args[1]
    assert "_anthropic_request" not in instance.async_generate.call_args.args[1]
    instance._forced_tool_chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [core.VLLMChatModel, core.VLLMMultiModel])
@pytest.mark.parametrize(
    "config,output",
    [
        ({"response_format": {"type": "json_schema"}}, '{"answer":42}'),
        ({"response_format": {"type": "json_object"}}, '{"answer":42}'),
        ({"guided_json": {"type": "object"}}, '{"answer":42}'),
        ({"guided_json": {}}, '{"answer":42}'),
        ({"guided_json_object": True}, '{"answer":42}'),
        ({"guided_choice": ["yes", "no"]}, "yes"),
        ({"guided_regex": "yes|no"}, "yes"),
        ({"guided_grammar": 'root ::= "yes"'}, "yes"),
        ({"response_format": {"type": "text"}}, '{"answer":42}'),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "prefix", ["qwen3_hybrid", "assistant<think>\n", "assistant<think>\n</think>\n"]
)
async def test_openai_json_schema_starts_after_closed_prompt_reasoning(
    cls, config, output, stream, prefix
):
    import json

    from ...reasoning_parser import ReasoningParser

    instance = object.__new__(cls)
    instance.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        reasoning_content=False,
        enable_thinking=True,
    )
    instance._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="xinference_auto"
            )
        )
    )
    if prefix == "qwen3_hybrid":
        from pathlib import Path

        family = json.loads(
            (Path(__file__).parents[2] / "models/qwen3.json").read_text()
        )[0]
        prefix = instance._build_from_raw_template(
            [{"role": "user", "content": "hello"}],
            family["chat_template"],
            enable_thinking=True,
        )
        assert prefix.endswith("<|im_start|>assistant\n")
        assert "<think>" not in prefix
    prompt = {"prompt": prefix} if cls is core.VLLMMultiModel else prefix
    instance._prepare_chat_inputs = AsyncMock(
        return_value=(prompt, [], {}, {"stream": stream})
    )
    generated = {
        "id": "test",
        "model": "test",
        "created": 1,
        "choices": [{"index": 0, "text": output, "finish_reason": "stop"}],
        "usage": {},
    }

    async def chunks():
        yield generated

    instance.async_generate = AsyncMock(return_value=chunks() if stream else generated)
    result = await cls.async_chat.__wrapped__(
        instance, [], {**config, "stream": stream}
    )
    rendered = instance.async_generate.call_args.args[0]
    if isinstance(rendered, dict):
        rendered = rendered["prompt"]
    unconstrained = config == {"response_format": {"type": "text"}}
    if unconstrained:
        assert rendered == prefix
    else:
        assert rendered.endswith("</think>\n")
        assert rendered.count("<think>") == 1
    if stream:
        content = "".join(
            choice["delta"].get("content") or ""
            for chunk in [c async for c in result]
            for choice in chunk["choices"]
        )
    else:
        content = result["choices"][0]["message"]["content"]
        assert "reasoning_content" not in result["choices"][0]["message"]
    if unconstrained:
        assert content.startswith("<think>\n")
    else:
        assert content == output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls, native_ids",
    [
        (core.VLLMChatModel, False),
        (core.VLLMMultiModel, False),
        (core.VLLMMultiModel, True),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("show_reasoning", [False, True])
@pytest.mark.parametrize(
    "controls",
    [{"enable_thinking": True}, {"thinking": True}, {"reasoning_effort": 75}],
)
async def test_openai_json_schema_preserves_explicit_thinking(
    monkeypatch, cls, native_ids, stream, controls, show_reasoning
):
    from ...core import chat_context_var
    from ...reasoning_parser import ReasoningParser

    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }

    def sampling_params(*, n, max_tokens, skip_special_tokens, structured_outputs):
        assert skip_special_tokens is False
        assert structured_outputs.json == schema
        return SimpleNamespace(max_tokens=max_tokens)

    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(SamplingParams=sampling_params),
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", True)
    monkeypatch.setattr(
        core, "VLLM_VERSION", core.version.parse("0.35.0" if native_ids else "0.30.0")
    )
    monkeypatch.setattr(core, "GuidedDecodingParams", None)
    monkeypatch.setattr(core, "StructuredOutputsParams", SimpleNamespace)

    model = object.__new__(cls)
    model.model_uid = "deepseek-v41-test"
    model_name = "DeepSeek-V4.1-Flash-1214" if native_ids else "DeepSeek-V4.1-Flash"
    model.model_family = next(
        family
        for family in core.BUILTIN_LLM_FAMILIES
        if family.model_name == model_name
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        reasoning_content=show_reasoning,
        enable_thinking="reasoning_effort" in controls,
    )
    model.lora_requests = []
    model._nixl_config = None
    model._xavier_config = None
    model._track_engine_request = lambda _, outputs: outputs
    model._log_pd_request_metrics = lambda _: None
    image = object()
    if cls is core.VLLMMultiModel:
        prompt = (
            {"prompt_token_ids": [128804, 128821]}  # <｜Assistant｜><think>
            if native_ids
            else {"prompt": "assistant<think>"}
        )
        prompt["multi_modal_data"] = {"image": [image]}
    else:
        prompt = "assistant"

    async def prepare(messages, config):
        context = model._get_chat_template_kwargs_from_generate_config(
            config, model.reasoning_parser
        )
        assert context["enable_thinking"] is True
        chat_context_var.set(context)
        return prompt, [], context, config

    async def produce(engine_prompt, sampling, request_id, **kwargs):
        if cls is core.VLLMMultiModel:
            if native_ids:
                assert "prompt" not in engine_prompt
                assert engine_prompt["prompt_token_ids"] == [128804, 128821]
            else:
                assert engine_prompt["prompt"] == "assistant<think>"
            assert engine_prompt["multi_modal_data"] is prompt["multi_modal_data"]
        else:
            assert engine_prompt == "assistant<think>\n"
        for text, finished in (
            ("I see the number.", False),
            ('I see the number.</think>{"answer":42}', True),
        ):
            yield SimpleNamespace(
                prompt_token_ids=[1],
                finished=finished,
                outputs=[
                    SimpleNamespace(
                        index=0,
                        text=text,
                        token_ids=[2],
                        finish_reason="stop" if finished else None,
                    )
                ],
            )

    model._prepare_chat_inputs = prepare
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="xinference_auto",
                enable_in_reasoning=False,
            ),
        ),
        generate=produce,
    )
    token = chat_context_var.set({})
    try:
        result = await cls.async_chat(
            model,
            [],
            {
                "stream": stream,
                "max_tokens": 128,
                "chat_template_kwargs": controls,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema_": schema,
                        "strict": True,
                    },
                },
            },
        )
        if stream:
            messages = [
                choice["delta"] async for chunk in result for choice in chunk["choices"]
            ]
        else:
            messages = [result["choices"][0]["message"]]
        content = "".join(message.get("content") or "" for message in messages)
        if show_reasoning:
            thinking = "".join(
                message.get("reasoning_content") or "" for message in messages
            )
            assert thinking.strip() == "I see the number."
        else:
            assert all("reasoning_content" not in message for message in messages)
        jsonschema.validate(json.loads(content), schema)
        assert json.loads(content) == {"answer": 42}
    finally:
        chat_context_var.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ids, expected",
    [
        ([128804, 128821], [128804, 128821, 128822]),
        ([128804, 128822], [128804, 128822]),
    ],
)
async def test_deepseek_v41_json_schema_closes_native_thinking_once(ids, expected):
    from ...reasoning_parser import ReasoningParser

    model = object.__new__(core.VLLMMultiModel)
    model.model_family = next(
        family
        for family in core.BUILTIN_LLM_FAMILIES
        if family.model_name == "DeepSeek-V4.1-Flash-1214"
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    model._structured_outputs_config = lambda: SimpleNamespace(
        reasoning_parser="xinference_auto"
    )

    def token_id(tag):
        assert tag == "</think>"
        return 128822

    model._get_tokenizer = AsyncMock(
        return_value=SimpleNamespace(convert_tokens_to_ids=token_id)
    )
    media = {"image": [object()]}
    prompt = {"prompt_token_ids": ids.copy(), "multi_modal_data": media}
    config = {"response_format": {"type": "json_schema"}}
    model._prepare_chat_inputs = AsyncMock(return_value=(prompt, [], {}, config))
    model.async_generate = AsyncMock(
        return_value={
            "id": "test",
            "model": "test",
            "created": 1,
            "choices": [],
            "usage": {},
        }
    )

    await core.VLLMMultiModel.async_chat.__wrapped__(model, [], config)
    rendered = model.async_generate.call_args.args[0]
    assert rendered["prompt_token_ids"] == expected
    assert rendered["multi_modal_data"] is media
    assert prompt["prompt_token_ids"] == ids


@pytest.mark.asyncio
async def test_forced_json_extraction_does_not_require_reasoning_content_display(
    monkeypatch,
):
    from ...core import chat_context_var
    from ...reasoning_parser import ReasoningParser

    instance = object.__new__(core.VLLMChatModel)
    instance.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        reasoning_content=False,
    )
    instance._validate_forced_tools = lambda _: None

    async def chat(messages, config, **kwargs):
        token = chat_context_var.set(config["chat_template_kwargs"])
        try:
            generated = {
                "id": "test",
                "model": "test",
                "created": 1,
                "choices": [
                    {
                        "text": '<think>plan</think>[{"name":"Read","arguments":{"file_path":"a"}}]',
                        "finish_reason": "stop",
                    }
                ],
                "usage": {},
            }
            return instance._to_chat_completion(generated, instance.reasoning_parser)
        finally:
            chat_context_var.reset(token)

    instance.async_chat = chat
    result = await instance._forced_tool_chat(
        [], {"tools": tools(), "tool_choice": "required"}, "rid"
    )
    assert (
        result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Read"
    )
    assert "reasoning_content" not in result["choices"][0]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("anthropic", [False, True])
@pytest.mark.parametrize("multimodal", [False, True])
async def test_completion_constraints_start_before_thinking(
    monkeypatch, anthropic, multimodal
):
    from ...reasoning_parser import ReasoningParser

    class StopBeforeGeneration(Exception):
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(
            SamplingParams=lambda **kwargs: SimpleNamespace(max_tokens=None)
        ),
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", False)
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.19.0"))
    model = object.__new__(core.VLLMChatModel)
    model.reasoning_parser = ReasoningParser(
        reasoning_start_tag="<think>", reasoning_end_tag="</think>"
    )
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="xinference_auto"
            )
        )
    )
    model.lora_requests = []
    model._get_tokenizer = AsyncMock(return_value=object())
    model._gen_tokens_prompt = AsyncMock(side_effect=StopBeforeGeneration)
    prompt = (
        {"prompt": "assistant\n", "multi_modal_data": {"image": object()}}
        if multimodal
        else "assistant\n"
    )
    with pytest.raises(StopBeforeGeneration):
        await core.VLLMModel.async_generate.__wrapped__(
            model, prompt, {"guided_choice": ["yes"], "_anthropic_request": anthropic}
        )
    rendered = model._gen_tokens_prompt.call_args.args[1]
    text = rendered["prompt"] if multimodal else rendered
    assert text == ("assistant\n" if anthropic else "assistant\n<think></think>\n")
    if multimodal:
        assert rendered["multi_modal_data"] is prompt["multi_modal_data"]
        assert prompt["prompt"] == "assistant\n"


@pytest.mark.parametrize(
    "key,value",
    [
        ("guided_json", {"type": "object"}),
        ("guided_json_object", True),
        ("guided_choice", ["yes"]),
        ("guided_regex", "yes|no"),
        ("guided_grammar", 'root ::= "yes"'),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_api_guided_params_reach_legacy_constraints(key, value, nested):
    from xinference.api.restful_api import RESTfulAPI

    raw = {"extra_body": {key: value}} if nested else {key: value}
    config = RESTfulAPI.extract_guided_params(raw)
    model = object.__new__(core.VLLMChatModel)
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                reasoning_parser="xinference_auto"
            )
        )
    )
    assert config[key] == value
    assert model._use_legacy_constraints(config, False)
    assert not model._use_legacy_constraints(config, True)
