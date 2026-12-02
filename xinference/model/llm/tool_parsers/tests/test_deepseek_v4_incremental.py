# CI: linux
import pytest

from ..abstract_tool_parser import request_tool_state_var, request_tools_var
from ..deepseek_v4_tool_parser import DeepseekV4ToolParser

TOOLS = [
    {
        "function": {
            "name": "write",
            "parameters": {"properties": {"code": {"type": "string"}}},
        }
    }
]


def stream(text, size):
    parser = DeepseekV4ToolParser()
    state = {}
    tool_token = request_tools_var.set(TOOLS)
    state_token = request_tool_state_var.set(state)
    current, events = "", []
    try:
        for offset in range(0, len(text), size):
            delta = text[offset : offset + size]
            previous = [current]
            current += delta
            result = parser.extract_tool_calls_streaming(previous, current, delta)
            events.extend(
                result if isinstance(result, list) else [result] if result else []
            )
        suffix = parser.flush_streaming_content(current)
        assert parser.flush_streaming_content(current) is None
        if suffix:
            events.append((suffix, None, None))
        assert state["deepseek_v4_stream"].seen == len(text)
        return [event for event in events if event[1]], "".join(
            event[0] or "" for event in events
        )
    finally:
        request_tool_state_var.reset(state_token)
        request_tools_var.reset(tool_token)


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
@pytest.mark.parametrize("prefix", ["", "｜DSML｜"])
@pytest.mark.parametrize("space", [" ", "\n", "\t", "  "])
def test_incremental_orphan(size, prefix, space):
    text = (
        "before\n" + f'<{prefix}invoke{space}name="write">'
        '<parameter name="code">literal </invoke> end</｜DSML｜parameter>'
        "</invoke>suffix </par"
    )
    calls, content = stream(text, size)
    assert calls == [(None, "write", {"code": "literal </invoke> end"})]
    assert content == "before\nsuffix </par"


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
@pytest.mark.parametrize("close", ["</parameter>", "</｜DSML｜parameter>"])
def test_incremental_wrapped_mixed_value(size, close):
    value = "code </invoke> </tool_calls> tail"
    text = (
        '<｜DSML｜tool_calls><｜DSML｜invoke name="write">'
        '<｜DSML｜parameter name="code" string="true">'
        + value
        + close
        + "</invoke></tool_calls>"
    )
    assert stream(text, size) == ([(None, "write", {"code": value})], "")


@pytest.mark.parametrize(
    "text",
    [
        '<invoke name="unknown"></invoke>',
        'Example: <invoke name="write"></invoke>',
        '```xml\n<invoke name="write"></invoke>\n```',
        "<invoke\nna",
        '<invoke name="write"><parameter name="code">unfinished',
        '<invoke name="write"><parameter name="code">x</parameter></tool_calls>',
        "plain text with < and </par",
    ],
)
@pytest.mark.parametrize("size", [1, 7, 1024])
def test_incremental_rollback_and_plain_text(text, size):
    assert stream(text, size) == ([], text)


def test_incremental_avoids_stateless_rescan(monkeypatch):
    def fail(*args):
        raise AssertionError("stateless full-output scan used")

    monkeypatch.setattr(DeepseekV4ToolParser, "_invoke_frames", fail)
    text = (
        '<invoke name="write"><parameter name="code">'
        + "x" * 20000
        + "</parameter></invoke>"
    )
    assert stream(text, 1) == ([(None, "write", {"code": "x" * 20000})], "")


def test_incremental_request_isolation():
    parser = DeepseekV4ToolParser()
    texts = ['<invoke name="write"></invoke>', '<invoke name="unknown"></invoke>']
    contexts, currents, events = [{}, {}], ["", ""], [[], []]
    tools_token = request_tools_var.set(TOOLS)
    try:
        for offset in range(max(map(len, texts))):
            for i in range(2):
                delta = texts[i][offset : offset + 1]
                if not delta:
                    continue
                old = currents[i]
                currents[i] += delta
                token = request_tool_state_var.set(contexts[i])
                try:
                    result = parser.extract_tool_calls_streaming(
                        [old], currents[i], delta
                    )
                    events[i].extend(
                        result
                        if isinstance(result, list)
                        else [result] if result else []
                    )
                finally:
                    request_tool_state_var.reset(token)
        assert [e for e in events[0] if e[1]] == [(None, "write", {})]
        assert not any(e[1] for e in events[1])
        assert "".join(e[0] or "" for e in events[1]) == texts[1]
        assert (
            contexts[0]["deepseek_v4_stream"] is not contexts[1]["deepseek_v4_stream"]
        )
    finally:
        request_tools_var.reset(tools_token)


@pytest.mark.parametrize("close", ["</parameter>", "</｜DSML｜parameter>"])
def test_chat_path_buffers_arguments_with_mixed_closer(close):
    import json

    from ...utils import ChatModelMixin
    from .test_argument_stream import deltas, feed

    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    history, state, calls = [""], {}, []
    opening = (
        '<｜DSML｜tool_calls><｜DSML｜invoke name="write">'
        '<｜DSML｜parameter name="code" string="true">'
    )
    prefix = "first </invoke> part"
    for delta in [opening, prefix]:
        calls.extend(deltas(feed(model, delta, history, state)))
    assert calls == []
    for delta in [close, "</invoke>", "</tool_calls>"]:
        calls.extend(deltas(feed(model, delta, history, state)))
    assert json.loads("".join(c["function"].get("arguments", "") for c in calls)) == {
        "code": prefix
    }
    assert sum("name" in c["function"] for c in calls) == 1
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "tool_calls"
    )
    assert request_tool_state_var.get() is None


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
@pytest.mark.parametrize(
    "marker",
    [
        "</parameter>",
        "</invoke>",
        "</tool_calls>",
        "</｜DSML｜parameter>",
        "</｜DSML｜invoke>",
        "</｜DSML｜tool_calls>",
    ],
)
@pytest.mark.parametrize("prefix", [" XML: ", "\nplain text ", "<literal>"])
def test_prose_ends_structural_tail_absorption(size, marker, prefix):
    text = '<invoke name="write"></invoke>' + prefix + marker + " tail"
    assert stream(text, size) == ([(None, "write", {})], prefix + marker + " tail")


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
def test_adjacent_closers_absorbed_before_prose(size):
    text = (
        '<invoke name="write"></invoke> \n</｜DSML｜parameter>'
        "</invoke></｜DSML｜tool_calls> XML: </parameter>"
    )
    calls, content = stream(text, size)
    assert calls == [(None, "write", {})]
    assert content.strip() == "XML: </parameter>"


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
@pytest.mark.parametrize("prefix", ["The term <invoked is plain. ", "<invoke name= "])
def test_invalid_header_preserves_following_wrapper(size, prefix):
    wrapped = '<tool_calls><invoke name="write"></invoke></tool_calls>'
    assert stream(prefix + wrapped, size) == ([(None, "write", {})], prefix)


@pytest.mark.parametrize("orphan_first", [True, False])
def test_nonstream_recovers_declared_orphan_next_to_wrapper(orphan_first):
    parser = DeepseekV4ToolParser()
    orphan = '<invoke name="write"><parameter name="code">literal</parameter></invoke>'
    wrapped = '<tool_calls><invoke name="other"></invoke></tool_calls>'
    orphan_call = (None, "write", {"code": "literal"})
    wrapped_call = (None, "other", {})
    first, second = (orphan, wrapped) if orphan_first else (wrapped, orphan)
    expected = (
        [orphan_call, wrapped_call] if orphan_first else [wrapped_call, orphan_call]
    )
    token = request_tools_var.set(TOOLS)
    try:
        calls = parser.extract_tool_calls(first + "\n" + second)
        assert [event for event in calls if event[1]] == expected
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
@pytest.mark.parametrize(
    "text",
    [
        '<tool_calls></tool_calls>\n<invoke name="write"></invoke>',
        '<tool_calls><invoke name="broken"><parameter name=oops>'
        '<invoke name="write"></invoke></tool_calls>',
    ],
)
def test_recovers_call_after_empty_wrapper_or_damaged_invoke(size, text):
    expected = [(None, "write", {})]
    calls, _ = stream(text, size)
    assert calls == expected
    token = request_tools_var.set(TOOLS)
    try:
        events = DeepseekV4ToolParser().extract_tool_calls(text)
        assert [event for event in events if event[1]] == expected
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
def test_ambiguous_parameter_does_not_commit_wrong_call(size):
    text = (
        '<tool_calls><invoke name="write"><parameter name="code" string="true">'
        'unfinished\n<invoke name="write"><parameter name="code" string="true">'
        "nested</parameter></invoke>"
        '<invoke name="write"><parameter name="code">independent</parameter>'
        "</invoke></tool_calls>"
    )
    expected = [(None, "write", {"code": "independent"})]
    assert stream(text, size)[0] == expected
    assert DeepseekV4ToolParser().extract_tool_calls(text) == expected


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
def test_empty_wrapper_does_not_leak_into_recovered_content(size):
    text = '<tool_calls></tool_calls>\n<invoke name="write"></invoke>'
    expected_calls = [(None, "write", {})]
    assert stream(text, size) == (expected_calls, "\n")
    token = request_tools_var.set(TOOLS)
    try:
        assert DeepseekV4ToolParser().extract_tool_calls(text) == [
            ("\n", None, None),
            *expected_calls,
        ]
    finally:
        request_tools_var.reset(token)


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
def test_chat_path_drops_ambiguous_call_without_consuming_index(size):
    import json

    from ...utils import ChatModelMixin
    from .test_argument_stream import deltas, feed

    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    history, state, calls = [""], {}, []
    damaged = (
        '<tool_calls><invoke name="write"><parameter name="code" string="true">'
        'unfinished\n<invoke name="write"><parameter name="code" string="true">'
        "nested</parameter></invoke>"
    )
    valid = (
        '<invoke name="write"><parameter name="code">independent</parameter>'
        "</invoke></tool_calls>"
    )
    for offset in range(0, len(damaged), size):
        assert not deltas(feed(model, damaged[offset : offset + size], history, state))
    for offset in range(0, len(valid), size):
        calls.extend(deltas(feed(model, valid[offset : offset + size], history, state)))
    assert len(calls) == 1
    assert calls[0]["index"] == 0
    assert calls[0]["function"]["name"] == "write"
    assert json.loads(calls[0]["function"]["arguments"]) == {"code": "independent"}
    final = feed(model, "", history, state, "stop")
    assert final["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("size", [1, 7, 64, 1024])
@pytest.mark.parametrize(
    "body",
    [
        '<invoke name="write"',
        '<invoke name="write"><parameter name="code" string="true">unfinished',
    ],
)
def test_chat_path_marks_unfinished_wrapped_call_as_length(size, body):
    from ...utils import ChatModelMixin
    from .test_argument_stream import deltas, feed

    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    history, state = [""], {}
    text = "<tool_calls>" + body
    for offset in range(0, len(text), size):
        assert not deltas(feed(model, text[offset : offset + size], history, state))
    final = feed(model, "", history, state, "stop")
    assert not deltas(final)
    assert final["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("engine_finish", ["stop", "length"])
@pytest.mark.parametrize("size", [1, 7, 1024])
@pytest.mark.parametrize("complete_first", [False, True])
@pytest.mark.parametrize(
    "partial", ["<", "<inv", "<｜DSML｜inv", '<invoke name="write"']
)
def test_chat_path_signals_partial_invoke_without_discarding_calls(
    size, complete_first, partial, engine_finish
):
    from ...utils import ChatModelMixin
    from .test_argument_stream import deltas, feed

    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    history, state = [""], {}
    complete = '<invoke name="write"></invoke>' if complete_first else ""
    text = "<tool_calls>" + complete + partial
    calls = []
    for offset in range(0, len(text), size):
        calls.extend(deltas(feed(model, text[offset : offset + size], history, state)))
    final = feed(model, "", history, state, engine_finish)
    assert not deltas(final)
    assert len(calls) == int(complete_first)
    assert final["choices"][0]["finish_reason"] == (
        "tool_calls" if complete_first else "length"
    )


@pytest.mark.parametrize("engine_finish", ["stop", "length"])
def test_chat_delivers_complete_call_in_final_chunk(engine_finish):
    from ...utils import ChatModelMixin
    from .test_argument_stream import deltas, feed

    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    text = '<tool_calls><invoke name="write"></invoke><inv'
    final = feed(model, text, [""], {}, engine_finish)
    assert len(deltas(final)) == 1
    assert deltas(final)[0]["function"]["name"] == "write"
    assert final["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("include_usage", [False, True])
@pytest.mark.parametrize("same_chunk", [False, True])
def test_chat_preserves_final_usage_when_delivering_calls_after_length(
    same_chunk, include_usage
):
    from ...utils import ChatModelMixin
    from .test_argument_stream import TOOLS, deltas, feed

    model = ChatModelMixin()
    model.tool_parser = DeepseekV4ToolParser()
    history, state = [""], {}
    text = '<tool_calls><invoke name="write"></invoke><inv'
    if not same_chunk:
        assert len(deltas(feed(model, text, history, state))) == 1
    usage = {"prompt_tokens": 87000, "completion_tokens": 30, "total_tokens": 87030}
    final = model._post_process_completion_chunk(
        None,
        "fixture",
        {
            "id": "fixture",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text if same_chunk else ""},
                    "finish_reason": "length",
                }
            ],
            "usage": usage,
        },
        previous_texts=history,
        tool_call_state=state,
        tools=TOOLS,
        include_usage=include_usage,
    )
    assert final["choices"][0]["finish_reason"] == "tool_calls"
    assert len(deltas(final)) == int(same_chunk)
    chunks = [final]
    if include_usage:
        chunks.append(
            model._get_usage_chat_completion_chunk(
                {"id": "fixture", "choices": [], "usage": usage}
            )
        )
    assert [chunk["usage"] for chunk in chunks if chunk.get("usage")] == [usage]
