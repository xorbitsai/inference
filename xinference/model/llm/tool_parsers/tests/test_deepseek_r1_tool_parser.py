# CI: linux

import json
import time

import pytest

from ...utils import ChatModelMixin
from ..deepseek_r1_tool_parser import DeepseekR1ToolParser


def test_tool_parser_extract_calls_without_thinking():
    parser = DeepseekR1ToolParser()

    test_case = '<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n```json\n{"location": "上海"}\n```<｜tool▁call▁end｜>'

    expected_results = [(None, "get_current_weather", {"location": "上海"})]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def test_tool_parser_extract_parallel_calls():
    parser = DeepseekR1ToolParser()

    test_case = (
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n```json\n{"location": "北京"}\n```<｜tool▁call▁end｜>\n'
        '<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n```json\n{"location": "上海"}\n```<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )

    expected_results = [
        (None, "get_current_weather", {"location": "北京"}),
        (None, "get_current_weather", {"location": "上海"}),
    ]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


WRAPPER_BEGIN = "<｜tool▁calls▁begin｜>"
WRAPPER_END = "<｜tool▁calls▁end｜>"
CALL_BEGIN = "<｜tool▁call▁begin｜>"
CALL_END = "<｜tool▁call▁end｜>"
SEP = "<｜tool▁sep｜>"


def _call(name: str, payload: str, *, wrapped: bool = True) -> str:
    body = f"{CALL_BEGIN}function{SEP}{name}\n```json\n{payload}\n```{CALL_END}"
    return f"{WRAPPER_BEGIN}{body}{WRAPPER_END}" if wrapped else body


def _stream_collect(parser: DeepseekR1ToolParser, text: str, chunk_size: int):
    history = [""]
    events = []
    for offset in range(0, len(text), chunk_size):
        delta = text[offset : offset + chunk_size]
        current = history[-1] + delta
        parsed = parser.extract_tool_calls_streaming(history, current, delta)
        if parsed:
            events.extend(parsed if isinstance(parsed, list) else [parsed])
        history.append(current)
    flushed = parser.flush_streaming_content(history[-1])
    if flushed:
        events.append((flushed, None, None))
    return events


def _feed_argument_stream(text: str, chunk_size: int):
    model = ChatModelMixin()
    model.tool_parser = DeepseekR1ToolParser()
    history = [""]
    state: dict = {}
    calls: dict = {}
    contents = []
    tools = [{"type": "function", "function": {"name": "write_note"}}]
    for offset in range(0, len(text), chunk_size):
        delta = text[offset : offset + chunk_size]
        chunk = {
            "id": "chatcmpl-test",
            "model": "test",
            "created": int(time.time()),
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta},
                    "finish_reason": None,
                }
            ],
        }
        for out in model._post_process_completion_chunks(
            None,
            "test",
            chunk,
            previous_texts=history,
            tool_call_state=state,
            tools=tools,
        ):
            d = out["choices"][0]["delta"]
            content = d.get("content")
            if content:
                contents.append(content)
            for call in d.get("tool_calls") or []:
                idx = call["index"]
                entry = calls.setdefault(idx, {"name": "", "arguments": ""})
                fn = call.get("function") or {}
                if fn.get("name"):
                    entry["name"] = fn["name"]
                if fn.get("arguments"):
                    entry["arguments"] += fn["arguments"]
    return "".join(contents), calls


def test_tool_parser_extract_calls_with_nested_arguments():
    parser = DeepseekR1ToolParser()

    test_case = (
        "<｜tool▁calls▁begin｜>"
        '<｜tool▁call▁begin｜>function<｜tool▁sep｜>send_email\n```json\n{"to": ["a@example.com", "b@example.com"], "options": {"urgent": true}}\n```<｜tool▁call▁end｜>'
        "<｜tool▁calls▁end｜>"
    )

    expected_results = [
        (
            None,
            "send_email",
            {"to": ["a@example.com", "b@example.com"], "options": {"urgent": True}},
        )
    ]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


@pytest.mark.parametrize(
    "text_value",
    [
        f"keep {CALL_END} verbatim",
        f"keep {WRAPPER_END} verbatim",
        f"keep {CALL_END} and {WRAPPER_END} and {CALL_BEGIN} and {WRAPPER_BEGIN}",
        f'escaped \\"quote\\" {CALL_END} and backslash \\\\"{WRAPPER_END}',
        f"fence \\n```\\n{CALL_END}\\n{WRAPPER_END}",
    ],
)
def test_literal_markers_inside_string_arguments(text_value):
    parser = DeepseekR1ToolParser()
    payload = json.dumps({"text": text_value}, ensure_ascii=False)
    output = "before " + _call("write_note", payload) + " after"
    expected = [
        ("before ", None, None),
        (None, "write_note", {"text": text_value}),
        (" after", None, None),
    ]

    assert parser.extract_tool_calls(output) == expected
    assert parser.extract_tool_calls_streaming([""], output, output) == expected


@pytest.mark.parametrize("chunk_size", [1, 7, 23])
def test_literal_markers_streamed_in_chunks(chunk_size):
    parser = DeepseekR1ToolParser()
    text_value = f"line 1 {CALL_END}\nline 2 {WRAPPER_END}\nline 3 {CALL_BEGIN}"
    payload = json.dumps({"text": text_value}, ensure_ascii=False)
    output = "pre " + _call("write_note", payload) + " post"

    events = _stream_collect(parser, output, chunk_size)
    content = "".join(c for c, name, _ in events if name is None and c)
    calls = [(name, args) for _, name, args in events if name is not None]
    assert content == "pre  post"
    assert calls == [("write_note", {"text": text_value})]


def test_unwrapped_call_with_literal_call_end():
    parser = DeepseekR1ToolParser()
    text_value = f"keep {CALL_END} inside"
    payload = json.dumps({"text": text_value}, ensure_ascii=False)
    output = _call("write_note", payload, wrapped=False)
    assert parser.extract_tool_calls(output) == [
        (None, "write_note", {"text": text_value})
    ]


@pytest.mark.parametrize(
    "text_value",
    [
        f"{WRAPPER_BEGIN}hello{WRAPPER_END}",
        f"keep {CALL_END} and {WRAPPER_BEGIN}hello{WRAPPER_END} inside",
    ],
)
def test_unwrapped_call_with_literal_wrapper_markers(text_value):
    parser = DeepseekR1ToolParser()
    args = {"text": text_value}
    output = _call("write_note", json.dumps(args, ensure_ascii=False), wrapped=False)
    assert parser.extract_tool_calls(output) == [(None, "write_note", args)]


def test_unwrapped_call_with_literal_wrapper_markers_before_wrapped_call():
    parser = DeepseekR1ToolParser()
    first = {"text": f"{WRAPPER_BEGIN}hello{WRAPPER_END}"}
    second = {"text": "after"}
    output = (
        _call("write_note", json.dumps(first, ensure_ascii=False), wrapped=False)
        + _call("write_note", json.dumps(second, ensure_ascii=False), wrapped=True)
        + " end"
    )
    assert parser.extract_tool_calls(output) == [
        (None, "write_note", first),
        (None, "write_note", second),
        (" end", None, None),
    ]


def test_parallel_calls_preserve_literal_markers_in_first_call():
    parser = DeepseekR1ToolParser()
    first_text = f"first {CALL_END} {WRAPPER_END} {CALL_BEGIN}"
    first_payload = json.dumps({"text": first_text}, ensure_ascii=False)
    second_payload = json.dumps({"text": "second"}, ensure_ascii=False)
    output = (
        f"{WRAPPER_BEGIN}"
        f"{CALL_BEGIN}function{SEP}write_note\n```json\n{first_payload}\n```{CALL_END}\n"
        f"{CALL_BEGIN}function{SEP}write_note\n```json\n{second_payload}\n```{CALL_END}"
        f"{WRAPPER_END}"
    )
    expected = [
        (None, "write_note", {"text": first_text}),
        (None, "write_note", {"text": "second"}),
    ]
    assert parser.extract_tool_calls(output) == expected
    assert parser.extract_tool_calls_streaming([""], output, output) == expected


def test_locate_argument_start_and_argument_stream_skip_literal_markers():
    parser = DeepseekR1ToolParser()
    text_value = f"alpha {CALL_END} beta {WRAPPER_END} gamma {WRAPPER_BEGIN} delta"
    prefix = (
        f"{WRAPPER_BEGIN}{CALL_BEGIN}function{SEP}write_note\n"
        f'```json\n{{"text": "alpha {CALL_END} beta {WRAPPER_END}'
    )
    start = parser.locate_argument_start(prefix)
    assert start is not None
    assert start.name == "write_note"
    assert start.close_frame is not None
    assert start.close_frame(prefix, start.position) == -1

    payload = json.dumps({"text": text_value}, ensure_ascii=False)
    full = _call("write_note", payload)
    content, calls = _feed_argument_stream(full, 11)
    assert content == ""
    assert list(calls) == [0]
    assert calls[0]["name"] == "write_note"
    assert json.loads(calls[0]["arguments"]) == {"text": text_value}


def test_literal_markers_do_not_hide_missing_wrapper_end():
    parser = DeepseekR1ToolParser()
    text_value = f"inside {CALL_END}"
    payload = json.dumps({"text": text_value}, ensure_ascii=False)
    output = f"{WRAPPER_BEGIN}{CALL_BEGIN}function{SEP}write_note\n```json\n{payload}\n```{CALL_END}"
    assert parser.extract_tool_calls_streaming([""], output, output) == []
    assert parser.flush_streaming_content(output) is None
    assert parser.extract_tool_calls(output) == [
        (None, "write_note", {"text": text_value})
    ]


def test_missing_call_end_before_real_wrapper_end_still_closes():
    parser = DeepseekR1ToolParser()
    output = (
        f"{WRAPPER_BEGIN}"
        f'{CALL_BEGIN}function{SEP}write_note\n```json\n{{"text": "ok"}}\n```'
        f"{WRAPPER_END}"
    )
    assert parser.extract_tool_calls_streaming([""], output, output) == [
        (output, None, None)
    ]
    assert parser.extract_tool_calls(output) == [(output, None, None)]


def test_unterminated_string_does_not_swallow_following_call():
    parser = DeepseekR1ToolParser()
    malformed_head = (
        f'{CALL_BEGIN}function{SEP}broken\n```json\n{{"text": "unterminated {CALL_END}'
    )
    malformed = f"{malformed_head}\n```{CALL_END}"
    valid = _call("write_note", json.dumps({"text": "ok"}), wrapped=False)
    output = f"{WRAPPER_BEGIN}{malformed}{valid}{WRAPPER_END}"
    assert parser.extract_tool_calls(output) == [
        (malformed_head, None, None),
        (None, "write_note", {"text": "ok"}),
    ]


@pytest.mark.parametrize("payload", ["[1, 2, 3]", '"plain"', "42", "null"])
def test_non_dict_json_arguments_stay_content(payload):
    parser = DeepseekR1ToolParser()
    output = _call("foo", payload)
    assert parser.extract_tool_calls(output) == [(payload, None, None)]
    assert parser.extract_tool_calls_streaming([""], output, output) == [
        (payload, None, None)
    ]


def test_malformed_fence_next_to_valid_call_preserves_valid_call():
    parser = DeepseekR1ToolParser()
    malformed = f'{CALL_BEGIN}function{SEP}bad\n```json\n{{"a": 1}}{CALL_END}'
    valid = _call("write_note", json.dumps({"text": "ok"}), wrapped=False)
    output = f"{WRAPPER_BEGIN}{malformed}{valid}{WRAPPER_END}"
    assert parser.extract_tool_calls(output) == [
        (malformed, None, None),
        (None, "write_note", {"text": "ok"}),
    ]


def test_flush_streaming_content_keeps_literal_markers_inside_call():
    parser = DeepseekR1ToolParser()
    text_value = f"keep {WRAPPER_END} inside"
    payload = json.dumps({"text": text_value}, ensure_ascii=False)
    unclosed = (
        f"{WRAPPER_BEGIN}{CALL_BEGIN}function{SEP}write_note\n"
        f'```json\n{{"text": "keep {WRAPPER_END} <｜tool'
    )
    assert parser.flush_streaming_content(unclosed) is None

    closed = _call("write_note", payload) + "<｜tool"
    assert parser.flush_streaming_content(closed) == "<｜tool"
