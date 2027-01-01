# CI: linux
"""A call that a model drafts while it is thinking must not be returned."""

import json

import pytest

from ...core import chat_context_var
from ...reasoning_parser import ReasoningParser
from ...utils import ChatModelMixin, with_prompt_reasoning
from .. import TOOL_PARSERS

THINK = ("<think>", "</think>")
KIMI_THINK = ("<|open|>think<|sep|>", "<|close|>think<|sep|>")
GEMMA_THINK = ("<|channel>thought\n", "<channel|>")

# A call of get_weather(city=CITY) in the format of each parser.
CASES = {
    "qwen": (
        THINK,
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "CITY"}}\n'
        "</tool_call>",
    ),
    "qwen-xml": (
        THINK,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nCITY\n</parameter>\n"
        "</function>\n</tool_call>",
    ),
    "glm5": (
        THINK,
        "<tool_call>get_weather<arg_key>city</arg_key>"
        "<arg_value>CITY</arg_value></tool_call>",
    ),
    "deepseek-r1": (
        THINK,
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
        '```json\n{"city": "CITY"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    ),
    "deepseek-v3.1": (
        THINK,
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
        '{"city": "CITY"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    ),
    "deepseek-v4": (
        THINK,
        '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
        '<｜DSML｜parameter name="city" string="true">CITY</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
    ),
    "minimax": (
        THINK,
        '<minimax:tool_call>\n<invoke name="get_weather">\n'
        '<parameter name="city">CITY</parameter>\n</invoke>\n</minimax:tool_call>',
    ),
    "gemma": (
        GEMMA_THINK,
        '<|tool_call>call:get_weather{city:<|"|>CITY<|"|>}<tool_call|>',
    ),
    "kimi-k3": (
        KIMI_THINK,
        '<|open|>tools<|sep|><|open|>call tool="get_weather" index="0"<|sep|>'
        '<|open|>argument key="city" type="string"<|sep|>CITY<|close|>argument<|sep|>'
        "<|close|>call<|sep|><|close|>tools<|sep|>",
    ),
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]


def _model(case):
    model = ChatModelMixin()
    model.model_family = None
    model.model_uid = "m"
    model.tool_parser = TOOL_PARSERS[case.removesuffix("-xml")]()
    start_tag, end_tag = CASES[case][0]
    model.reasoning_parser = ReasoningParser(
        reasoning_content=False,
        reasoning_start_tag=start_tag,
        reasoning_end_tag=end_tag,
        auto_insert_start_tag=False,
    )
    return model


def _chunk(text, finish_reason=None):
    choice = {"index": 0, "text": text, "logprobs": None}
    return {
        "id": "c",
        "object": "text_completion",
        "created": 1,
        "model": "m",
        "choices": [{**choice, "finish_reason": finish_reason}],
    }


async def _run(case, text, mode, opened, finish_reason="stop"):
    """Return the content, the calls and the finish reason of one response."""
    model = _model(case)
    prompt = "user: hi\n" + (CASES[case][0][0] if opened else "")
    ctx = with_prompt_reasoning({}, prompt, model.reasoning_parser)
    if mode == "json":
        token = chat_context_var.set(ctx)
        try:
            choice = model._post_process_completion(
                None, "m", _chunk(text, finish_reason), TOOLS
            )["choices"][0]
        finally:
            chat_context_var.reset(token)
        message = choice["message"]
        calls = [
            (call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in message["tool_calls"]
        ]
        return message["content"], calls, choice["finish_reason"]

    # The start tag is a single token in the real vocabularies.
    head = 0 if opened or not text.startswith("<") else text.find(">") + 1
    pieces = [text[:head]] * bool(head) + list(text[head:])
    chunks = [_chunk(piece) for piece in pieces] + [_chunk("", finish_reason)]
    if mode == "sync":
        results = list(model._to_tool_completion_chunks(iter(chunks), ctx, TOOLS))
    else:

        async def source():
            for chunk in chunks:
                yield chunk

        results = [
            chunk
            async for chunk in model._async_to_tool_completion_chunks(
                source(), ctx, TOOLS
            )
        ]
    content, streamed = "", {}
    for choice in (chunk["choices"][0] for chunk in results):
        content += choice["delta"].get("content") or ""
        for call in choice["delta"].get("tool_calls") or []:
            function = streamed.setdefault(call["index"], ["", ""])
            function[0] += call["function"].get("name") or ""
            function[1] += call["function"]["arguments"]
    calls = [(name, json.loads(arguments)) for name, arguments in streamed.values()]
    return content, calls, results[-1]["choices"][0]["finish_reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True], ids=["generated-tag", "prompt-tag"])
@pytest.mark.parametrize("mode", ["json", "sync", "async"])
@pytest.mark.parametrize("case", CASES)
async def test_only_calls_after_the_reasoning_are_returned(case, mode, opened):
    (start_tag, end_tag), call = CASES[case]
    draft = f"Maybe {call.replace('CITY', 'Paris')} or not."
    reasoning = ("" if opened else start_tag) + draft + end_tag

    result = await _run(case, reasoning + "No tool needed.", mode, opened)
    assert result == (reasoning + "No tool needed.", [], "stop")

    content, calls, finish_reason = await _run(
        case, reasoning + call.replace("CITY", "Oslo"), mode, opened
    )
    assert content == reasoning
    assert calls == [("get_weather", {"city": "Oslo"})]
    assert finish_reason == "tool_calls"

    # The token limit was reached before the reasoning ended.
    cut_off = reasoning.removesuffix(end_tag)
    result = await _run(case, cut_off, mode, opened, "length")
    assert result == (cut_off, [], "length")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["json", "sync", "async"])
@pytest.mark.parametrize("case", CASES)
async def test_calls_without_reasoning_are_returned(case, mode):
    (start_tag, end_tag), call = CASES[case]
    # An argument can quote a whole reasoning block.
    city = "Oslo" if case == "kimi-k3" else f"{start_tag}x{end_tag}"
    _, calls, finish_reason = await _run(case, call.replace("CITY", city), mode, False)
    assert calls == [("get_weather", {"city": city})]
    assert finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("ending", ["terminal", "usage", "eof"])
async def test_unfinished_reasoning_prefix_is_returned_once(mode, ending):
    model = _model("qwen")
    ctx = with_prompt_reasoning({}, "user: hi", model.reasoning_parser)
    chunks = [_chunk("<"), _chunk("th")]
    if ending != "eof":
        end = {**_chunk(""), "choices": []}
        if ending == "usage":
            end["usage"] = {
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "total_tokens": 3,
            }
        chunks.append(end)

    async def source():
        for chunk in chunks:
            yield chunk

    if mode == "sync":
        results = list(model._to_tool_completion_chunks(iter(chunks), ctx, TOOLS))
    else:
        results = [
            chunk
            async for chunk in model._async_to_tool_completion_chunks(
                source(), ctx, TOOLS
            )
        ]
    assert (
        "".join(
            choice["delta"].get("content") or ""
            for chunk in results
            for choice in chunk["choices"]
        )
        == "<th"
    )
    if ending == "usage":
        assert results[-1]["choices"] == []
    elif ending == "terminal":
        assert results[-1]["choices"][0]["finish_reason"] == "stop"
