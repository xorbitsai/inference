# CI: linux
"""A hybrid model can answer without reasoning. Such an answer is content."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ..llm_family import BUILTIN_LLM_FAMILIES
from ..mlx.core import MLXChatModel
from ..reasoning_parser import ReasoningParser
from ..sglang.core import SGLANGChatModel
from ..tool_parsers import TOOL_PARSERS
from ..transformers.core import PytorchChatModel
from ..utils import ChatModelMixin, chat_context_var
from ..vllm.core import VLLMChatModel

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]
CALLS = {
    # The chat template closes reasoning in the prompt unless ``thinking`` is set.
    "Deepseek-V3.1": "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather"
    '<｜tool▁sep｜>{"city": "Oslo"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    # The prompt has no reasoning tag, and the model writes the start tag itself.
    "qwen3": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n'
    "</tool_call>",
}
ENGINES = ["vllm", "sglang", "mlx", "transformers"]


def _completion(text, finish_reason):
    choice = {"index": 0, "text": text, "logprobs": None}
    return {
        "id": "c",
        "object": "text_completion",
        "created": 1,
        "model": "m",
        "choices": [{**choice, "finish_reason": finish_reason}],
        "usage": None,
    }


def _chunks(text):
    pieces = [text[i : i + 5] for i in range(0, len(text), 5)]
    return [_completion(piece, None) for piece in pieces] + [_completion("", "stop")]


async def _chat(engine, name, text, stream, tools=None, thinking=None):
    """Answer one request with ``text`` through the chat method of an engine."""
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == name)
    classes = {
        "vllm": VLLMChatModel,
        "sglang": SGLANGChatModel,
        "mlx": MLXChatModel,
        "transformers": PytorchChatModel,
    }
    model = classes[engine].__new__(classes[engine])
    model.model_uid = "m"
    model.model_family = family
    model.tool_parser = TOOL_PARSERS[family.tool_parser]()
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag=family.reasoning_start_tag,
        reasoning_end_tag=family.reasoning_end_tag,
        auto_insert_start_tag=False,
    )
    config = {"stream": stream, "tools": tools}
    if thinking is not None:
        config["chat_template_kwargs"] = {"thinking": thinking}
    context = model._get_chat_template_kwargs_from_generate_config(
        config, model.reasoning_parser
    )
    messages = [{"role": "user", "content": "hi"}]
    prompt = ChatModelMixin.get_full_context(
        model, messages, family.chat_template, tools=tools, **context
    )

    async def stream_chunks():
        for chunk in _chunks(text):
            yield chunk

    model.async_generate = AsyncMock(
        side_effect=lambda *args, **kwargs: (
            stream_chunks() if stream else _completion(text, "stop")
        )
    )
    if engine == "transformers":
        request = SimpleNamespace(
            error_msg=None,
            completion=_chunks(text) if stream else [_completion(text, "stop")],
            call_ability="chat",
            generate_config=config,
            tools=tools,
            full_prompt=prompt,
            stream=stream,
            extra_kwargs={},
            previous_texts=[""],
            stream_started=False,
            stopped=False,
            include_usage=False,
        )
        model.handle_batch_inference_results([request])
        chunks = request.completion
        result = request.completion[0]
    else:
        chat_context_var.set(context)
        if engine == "vllm":
            model._prepare_openai_json_thinking = lambda *args: None
            model._use_legacy_constraints = lambda *args: False
            model._normalize_tool_choice_for_prompt = lambda *args: None
            model._force_structured_reasoning_extraction = lambda *args: False
            model._prepare_chat_inputs = AsyncMock(
                return_value=(prompt, tools, context, config)
            )
        elif engine == "sglang":
            model._apply_thinking_budget = lambda *args: None
            model._prepare_chat_inputs = AsyncMock(
                return_value=(prompt, None, tools, context, config)
            )
        else:
            model._tokenizer = None
            model._prepare_chat_controls = lambda config: (True, dict(config))
            model.get_full_context = lambda *args, **kwargs: prompt
            model._prepare_reasoning_prompt = lambda prompt, config: prompt
            model._set_explicit_cache_boundaries = lambda *args: None
            model._get_reusable_prompt_prefix_len = lambda *args: None
            model._sanitize_generate_config = lambda config: config
        result = await model.async_chat(messages, dict(config))
        chunks = [chunk async for chunk in result] if stream else []

    if not stream:
        message = result["choices"][0]["message"]
        calls = [c["function"]["arguments"] for c in message.get("tool_calls") or []]
        return (
            message.get("reasoning_content") or "",
            message["content"],
            "".join(calls),
            result["choices"][0]["finish_reason"],
        )
    reasoning = content = arguments = ""
    for choice in (chunk["choices"][0] for chunk in chunks):
        reasoning += choice["delta"].get("reasoning_content") or ""
        content += choice["delta"].get("content") or ""
        for call in choice["delta"].get("tool_calls") or []:
            arguments += call["function"]["arguments"]
    return reasoning, content, arguments, chunks[-1]["choices"][0]["finish_reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("engine", ENGINES)
async def test_answer_without_reasoning_is_content(engine, name, stream):
    for text in ("Hello there.", " <b>Hello</b>"):
        result = await _chat(engine, name, text, stream)
        assert result == ("", text, "", "stop")

    result = await _chat(engine, name, CALLS[name], stream, TOOLS)
    reasoning, content, arguments, finish_reason = result
    assert (reasoning, content) == ("", "")
    assert json.loads(arguments) == {"city": "Oslo"}
    assert finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("engine", ENGINES)
async def test_reasoning_is_still_split(engine, stream):
    # The model writes the start tag.
    result = await _chat(engine, "qwen3", "<think>why</think>Hi", stream)
    assert result == ("why", "Hi", "", "stop")

    # The prompt ends with the start tag.
    result = await _chat(
        engine, "Deepseek-V3.1", "why</think>Hi", stream, thinking=True
    )
    assert result == ("why", "Hi", "", "stop")

    # Reasoning that the prompt opened and the token limit cut off.
    result = await _chat(engine, "Deepseek-V3.1", "why", stream, thinking=True)
    assert result[:2] == ("why", "")
