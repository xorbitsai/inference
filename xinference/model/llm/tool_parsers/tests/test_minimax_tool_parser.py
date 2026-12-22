# CI: linux
import asyncio

import pytest

from ..minimax_tool_parser import MiniMaxToolParser
from ..seed_oss_tool_parser import SeedOssToolParser

OUTPUT = (
    "Let me check.\n"
    "<minimax:tool_call>\n"
    '<invoke name="get_weather">\n'
    '<parameter name="city">Hanoi</parameter>\n'
    "</invoke>\n"
    '<invoke name="get_time">\n'
    '<parameter name="zone">UTC</parameter>\n'
    "</invoke>\n"
    "</minimax:tool_call>"
)


def _stream(parser, deltas):
    previous = [""]
    content = ""
    calls = []
    for delta in deltas:
        current = previous[-1] + delta
        result = parser.extract_tool_calls_streaming(previous, current, delta)
        previous[-1] = current
        if result is None:
            continue
        events = result if isinstance(result, list) else [result]
        for event in events:
            text, name, args = event[:3]
            if text:
                content += text
            if name:
                calls.append((name, args))
    return content, calls


def test_extract_parallel_invokes():
    assert MiniMaxToolParser().extract_tool_calls(OUTPUT) == [
        ("Let me check.\n", None, None),
        (None, "get_weather", {"city": "Hanoi"}),
        (None, "get_time", {"zone": "UTC"}),
    ]


@pytest.mark.parametrize("size", [1, 7, len(OUTPUT)])
def test_streaming_keeps_every_invoke_of_a_block(size):
    deltas = [OUTPUT[i : i + size] for i in range(0, len(OUTPUT), size)]
    content, calls = _stream(MiniMaxToolParser(), deltas)
    assert content == "Let me check.\n"
    assert calls == [
        ("get_weather", {"city": "Hanoi"}),
        ("get_time", {"zone": "UTC"}),
    ]


def test_streaming_keeps_text_after_the_block():
    deltas = [
        "<minimax:tool_call>",
        '<invoke name="get_weather"><parameter name="city">Hanoi</parameter>',
        "</invoke></minimax:tool_call> Done.",
    ]
    content, calls = _stream(MiniMaxToolParser(), deltas)
    assert content == " Done."
    assert calls == [("get_weather", {"city": "Hanoi"})]


def test_streaming_plain_text_is_unchanged():
    content, calls = _stream(MiniMaxToolParser(), ["Hello", " a < b", " world"])
    assert content == "Hello a < b world"
    assert calls == []


def test_streaming_releases_text_that_only_looked_like_a_tag():
    deltas = ["a <mini", "x <minimax:tool_call>", '<invoke name="f">']
    deltas += ["</invoke></minimax:tool_call>"]
    content, calls = _stream(MiniMaxToolParser(), deltas)
    assert content == "a <minix "
    assert calls == [("f", {})]


def test_streaming_long_call_in_small_deltas():
    code = "\n".join(["print(1)"] * 500)
    deltas = ["Writing.", "<minimax:tool_call>", '<invoke name="write_file">']
    deltas += ['<parameter name="content">']
    deltas += [code[i : i + 3] for i in range(0, len(code), 3)]
    deltas += ["</parameter>", "</invoke>", "</minimax:tool_call>", " Done."]

    content, calls = _stream(MiniMaxToolParser(), deltas)

    assert content == "Writing. Done."
    assert calls == [("write_file", {"content": code})]


# Output that reaches max_tokens after </invoke>, before </minimax:tool_call>.
TRUNCATED = OUTPUT[: -len("</minimax:tool_call>")]


def test_a_block_without_its_closing_tag_stays_text():
    assert MiniMaxToolParser().extract_tool_calls(TRUNCATED) == [
        (TRUNCATED, None, None)
    ]


def _completion(text, finish_reason):
    return {
        "id": "test",
        "object": "text_completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
    }


@pytest.mark.parametrize("stream", [False, True])
def test_a_block_cut_off_before_its_closing_tag_emits_no_call(stream):
    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = MiniMaxToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"

    if stream:

        async def chunks():
            for i in range(0, len(TRUNCATED), 7):
                yield _completion(TRUNCATED[i : i + 7], None)
            yield _completion("", "length")

        async def collect():
            return [c async for c in model._async_to_tool_completion_chunks(chunks())]

        choices = [c["choices"][0] for c in asyncio.run(collect())]
        content = "".join(c["delta"].get("content") or "" for c in choices)
        calls = [call for c in choices for call in c["delta"].get("tool_calls") or []]
        finish_reason = choices[-1]["finish_reason"]
    else:
        choice = model._post_process_completion(
            None, "test-model", _completion(TRUNCATED, "length")
        )["choices"][0]
        content = choice["message"]["content"]
        calls = choice["message"]["tool_calls"]
        finish_reason = choice["finish_reason"]

    assert calls == []
    assert finish_reason == "length"
    assert content.startswith("Let me check.\n")


@pytest.mark.parametrize(
    "parser_cls,text",
    [
        (MiniMaxToolParser, "Use <"),
        (MiniMaxToolParser, "Use <minimax:tool"),
        (SeedOssToolParser, "Use <"),
        (SeedOssToolParser, "Use <seed:tool"),
    ],
)
@pytest.mark.parametrize("same_chunk", [False, True])
def test_text_ending_in_a_partial_start_tag_reaches_the_chat_stream(
    parser_cls, text, same_chunk
):
    # Text that ends like the start of a tool call is held back while more
    # may follow, and must be released when the stream ends.
    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = parser_cls()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"

    async def chunks():
        if same_chunk:
            yield _completion(text, "stop")
        else:
            yield _completion(text, None)
            yield _completion("", "stop")

    async def collect():
        return [c async for c in model._async_to_tool_completion_chunks(chunks())]

    choices = [c["choices"][0] for c in asyncio.run(collect())]
    content = "".join(c["delta"].get("content") or "" for c in choices)
    calls = [call for c in choices for call in c["delta"].get("tool_calls") or []]

    assert content == text
    assert calls == []
    assert choices[-1]["finish_reason"] == "stop"


def _minimax_call(city):
    return (
        "<minimax:tool_call>\n"
        '<invoke name="get_weather">\n'
        f'<parameter name="city">{city}</parameter>\n'
        "</invoke>\n"
        "</minimax:tool_call>"
    )


def _minimax_model(reasoning_content=False):
    from ...reasoning_parser import ReasoningParser
    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = MiniMaxToolParser()
    model.reasoning_parser = ReasoningParser(
        reasoning_content=bool(reasoning_content),
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        auto_insert_start_tag=False,
    )
    model.model_family = None
    model.model_uid = "test-model"
    return model


async def _run_minimax(model, text, finish_reason, stream, reasoning_content):
    from ...core import chat_context_var

    ctx = (
        {"reasoning_content": reasoning_content}
        if reasoning_content is not None
        else {}
    )
    token = chat_context_var.set(ctx)
    try:
        if not stream:
            choice = model._post_process_completion(
                None, "test-model", _completion(text, finish_reason)
            )["choices"][0]
            content = choice["message"].get("content") or ""
            calls = [
                (call["function"]["name"], call["function"]["arguments"])
                for call in choice["message"].get("tool_calls") or []
            ]
            return content, calls, choice["finish_reason"]

        async def chunks():
            for i in range(0, len(text), 7):
                yield _completion(text[i : i + 7], None)
            yield _completion("", finish_reason)

        content, calls, reason = "", [], None
        async for chunk in model._async_to_tool_completion_chunks(chunks(), ctx=ctx):
            choice = chunk["choices"][0]
            content += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls") or []:
                calls.append(
                    (call["function"].get("name"), call["function"].get("arguments"))
                )
            reason = choice["finish_reason"] or reason
        return content, calls, reason
    finally:
        chat_context_var.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_content", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_call_quoted_in_think_is_not_emitted(stream, reasoning_content):
    text = f"<think>Maybe {_minimax_call('Paris')}</think>No tool needed."
    content, calls, finish_reason = await _run_minimax(
        _minimax_model(reasoning_content), text, "stop", stream, reasoning_content
    )
    assert calls == []
    assert finish_reason == "stop"
    assert content.endswith("No tool needed.")


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_content", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_only_call_after_think_is_emitted(stream, reasoning_content):
    text = f"<think>Maybe {_minimax_call('Paris')}</think>{_minimax_call('Beijing')}"
    _, calls, finish_reason = await _run_minimax(
        _minimax_model(reasoning_content), text, "stop", stream, reasoning_content
    )
    assert calls == [("get_weather", '{"city": "Beijing"}')]
    assert finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_content", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_output_cut_off_in_think_keeps_length(stream, reasoning_content):
    text = f"<think>Maybe {_minimax_call('Paris')}"
    _, calls, finish_reason = await _run_minimax(
        _minimax_model(reasoning_content), text, "length", stream, reasoning_content
    )
    assert calls == []
    assert finish_reason == "length"


def test_every_two_chunk_split_keeps_think_out_of_tool_calls():
    reasoning = f"<think>Maybe {_minimax_call('Paris')}</think>"
    text = f"{reasoning}Now.{_minimax_call('Beijing')}"
    for split in range(1, len(text)):
        content, calls = _stream(MiniMaxToolParser(), [text[:split], text[split:]])
        assert content == f"{reasoning}Now."
        assert calls == [("get_weather", {"city": "Beijing"})]


def test_call_argument_may_quote_think_tag():
    text = f"{_minimax_call('<think>')}Done."
    assert MiniMaxToolParser().extract_tool_calls(text) == [
        (None, "get_weather", {"city": "<think>"}),
        ("Done.", None, None),
    ]
    for split in range(1, len(text)):
        content, calls = _stream(MiniMaxToolParser(), [text[:split], text[split:]])
        assert content == "Done."
        assert calls == [("get_weather", {"city": "<think>"})]


def test_locate_argument_start_ignores_call_quoted_in_think():
    from ..abstract_tool_parser import request_tools_var

    tools = [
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
    text = (
        "<think>Example: <minimax:tool_call>"
        '<invoke name="get_weather"><parameter name="city">Par'
    )
    token = request_tools_var.set(tools)
    try:
        assert MiniMaxToolParser().locate_argument_start(text) is None
    finally:
        request_tools_var.reset(token)
