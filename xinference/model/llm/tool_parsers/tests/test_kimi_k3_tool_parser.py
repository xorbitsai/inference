# CI: linux
import json

import pytest

from ..abstract_tool_parser import request_tool_state_var, request_tools_var
from ..argument_stream import ArgumentStream
from ..kimi_k3_tool_parser import KimiK3ToolParser


def test_extract_response_and_typed_tool_call():
    parser = KimiK3ToolParser()
    output = (
        "<|open|>response<|sep|>Let me check."
        "<|close|>response<|sep|>"
        "<|open|>tools<|sep|>"
        '<|open|>call tool="weather" index="0"<|sep|>'
        '<|open|>argument key="city" type="string"<|sep|>杭州'
        "<|close|>argument<|sep|>"
        '<|open|>argument key="days" type="number"<|sep|>3'
        "<|close|>argument<|sep|>"
        "<|close|>call<|sep|>"
        "<|close|>tools<|sep|>"
        "<|close|>message<|sep|>"
    )

    assert parser.extract_tool_calls(output) == [
        ("Let me check.", None, None),
        (None, "weather", {"city": "杭州", "days": 3}),
    ]


def test_extract_response_without_tools():
    parser = KimiK3ToolParser()
    output = (
        "<|open|>response<|sep|>hello" "<|close|>response<|sep|><|close|>message<|sep|>"
    )
    assert parser.extract_tool_calls(output) == [("hello", None, None)]


def test_streaming_buffers_incomplete_tool_call():
    parser = KimiK3ToolParser()
    prefix = "answer<|open|>tools<|sep|>"
    partial = prefix + '<|open|>call tool="weather" index="0"<|sep|>'
    complete = (
        partial
        + '<|open|>argument key="city" type="string"<|sep|>Paris'
        + "<|close|>argument<|sep|><|close|>call<|sep|>"
    )

    assert parser.extract_tool_calls_streaming([prefix], partial, partial) is None
    assert parser.extract_tool_calls_streaming([partial], complete, complete) == (
        None,
        "weather",
        {"city": "Paris"},
        0,
    )


def test_streaming_does_not_leak_partial_tools_marker():
    parser = KimiK3ToolParser()
    assert (
        parser.extract_tool_calls_streaming(
            ["answer"], "answer<|open|>too", "<|open|>too"
        )
        is None
    )


def test_streaming_long_call_in_small_deltas():
    parser = KimiK3ToolParser()
    code = "\n".join(["print(1)"] * 500)
    deltas = ["Writing.", "<|open|>tools<|sep|>"]
    deltas += ['<|open|>call tool="write_file" index="0"<|sep|>']
    deltas += ['<|open|>argument key="content" type="string"<|sep|>']
    deltas += [code[i : i + 3] for i in range(0, len(code), 3)]
    deltas += ["<|close|>argument<|sep|>", "<|close|>call<|sep|>"]
    deltas += ["<|close|>tools<|sep|>"]

    previous_texts = [""]
    events = []
    for delta in deltas:
        current_text = previous_texts[-1] + delta
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta
        )
        previous_texts[-1] = current_text
        if result is not None:
            events.extend(result if isinstance(result, list) else [result])

    assert events == [
        ("Writing.", None, None),
        (None, "write_file", {"content": code}, 0),
    ]


TOOLS = [
    {"type": "function", "function": {"name": "write_file"}},
    {"type": "function", "function": {"name": "notify"}},
]


def _make_call(name: str, args: dict, *, reversed_attrs: bool = False) -> str:
    parts = []
    for key, value in args.items():
        attrs = (
            f'type="string" key="{key}"'
            if reversed_attrs
            else f'key="{key}" type="string"'
        )
        parts.append(f"<|open|>argument {attrs}<|sep|>{value}<|close|>argument<|sep|>")
    return f'<|open|>call tool="{name}" index="0"<|sep|>{"".join(parts)}<|close|>call<|sep|>'


def _stream_events(parser: KimiK3ToolParser, text: str, size: int, *, stateful: bool):
    previous = [""]
    events = []
    state: dict = {}
    token = request_tool_state_var.set(state) if stateful else None
    try:
        for i in range(0, len(text), size):
            delta = text[i : i + size]
            current = previous[-1] + delta
            result = parser.extract_tool_calls_streaming(previous, current, delta)
            previous[-1] = current
            if result is not None:
                events.extend(result if isinstance(result, list) else [result])
    finally:
        if token is not None:
            request_tool_state_var.reset(token)
    return events


def _collect_argument_stream(text: str, size: int, finish_reason: str = "stop"):
    parser = KimiK3ToolParser()
    stream = ArgumentStream()
    previous = [""]
    state: dict = {"argument_stream": stream}
    calls: dict[int, str] = {}
    names: dict[int, str] = {}

    def record(events):
        for event in events:
            if len(event) == 4 and event[1]:
                names[event[3]] = event[1]
                if isinstance(event[2], dict):
                    calls[event[3]] = json.dumps(event[2], ensure_ascii=False)
                else:
                    calls[event[3]] = calls.get(event[3], "") + event[2].value

    tools_token = request_tools_var.set(TOOLS)
    state_token = request_tool_state_var.set(state)
    try:
        for i in range(0, len(text), size):
            delta = text[i : i + size]
            current = previous[-1] + delta
            record(
                stream.advance(
                    parser, parser.locate_argument_start, previous, current, delta, None
                )
            )
            previous[-1] = current
        record(
            stream.advance(
                parser,
                parser.locate_argument_start,
                previous,
                previous[-1],
                "",
                finish_reason,
            )
        )
    finally:
        request_tool_state_var.reset(state_token)
        request_tools_var.reset(tools_token)
    assert not stream.incomplete
    return [(names[i], json.loads(calls[i])) for i in sorted(calls)]


@pytest.mark.parametrize("size", [1, 7, 23])
@pytest.mark.parametrize(
    "value",
    [
        "a <|close|>call<|sep|> b",
        "a <|close|>tools<|sep|> b",
        "a <|close|>call<|sep|> <|close|>tools<|sep|> b",
        "wrap with <|open|>tools<|sep|> and <|close|>tools<|sep|>",
        "a <|close|>call<|sep|> <|open|>call bogus<|sep|> <|open|>argument bogus<|sep|> b",
        'a <|close|>call<|sep|> <|open|>call tool="notify"<|sep|> <|open|>argument bogus<|sep|> b',
        'Explain <|close|>call<|sep|> then show <|open|>call tool="notify"<|sep|> with <|open|>argument key="message"<|sep|> in docs',
        'Explain <|close|>tools<|sep|> then show <|open|>tools<|sep|><|open|>call tool="notify"<|sep|> with <|open|>argument key="message"<|sep|> in docs',
        'a <|close|>call<|sep|><|open|>call tool="notify"<|sep|> with <|open|>argument key="message"<|sep|>ok',
        'example <|close|>call<|sep|><|open|>call data-tool="notify"<|sep|><|open|>argument data-key="message"<|sep|> end',
        'example <|close|>call<|sep|><|open|>call data-tool="status"<|sep|><|close|>call<|sep|> end',
        'example <|close|>call<|sep|><|open|>call tool="status"<|sep|> prose <|close|>call<|sep|> end',
        'example <|close|>tools<|sep|><|open|>tools<|sep|><|open|>call data-tool="status"<|sep|><|close|>call<|sep|> end',
        "example <|close|>call<|sep|>" + _make_call("notify", {}) + " end",
        "example <|close|>call<|sep|>"
        + _make_call("notify", {})
        + "<|close|>tools<|sep|> end",
        "example <|close|>call<|sep|>"
        + _make_call("status", {})
        + _make_call("notify", {})
        + "<|close|>tools<|sep|> end",
        "example <|close|>call<|sep|>"
        + _make_call("status", {})
        + _make_call("notify", {})
        + " end",
        "example <|close|>call<|sep|>"
        + _make_call("status", {})
        + ' prose <|open|>call tool="notify"<|sep|><|open|>argument key="message"<|sep|>ok',
    ],
)
def test_literal_markers_in_argument_value(value, size):
    text = (
        "<|open|>tools<|sep|>"
        + _make_call("write_file", {"content": value, "path": "note.md"})
        + _make_call("notify", {"message": "saved"})
        + "<|close|>tools<|sep|><|close|>message<|sep|>"
    )
    expected_calls = [
        ("write_file", {"content": value, "path": "note.md"}),
        ("notify", {"message": "saved"}),
    ]

    parser = KimiK3ToolParser()
    assert parser.extract_tool_calls(text) == [
        (None, *expected_calls[0]),
        (None, *expected_calls[1]),
    ]

    for stateful in (False, True):
        events = _stream_events(KimiK3ToolParser(), text, size, stateful=stateful)
        calls = [(name, args) for _, name, args, *_ in events if name is not None]
        assert calls == expected_calls

    assert _collect_argument_stream(text, size) == expected_calls


def test_literal_markers_with_reversed_argument_attrs():
    value = "a <|close|>call<|sep|> <|close|>tools<|sep|> b"
    text = (
        "<|open|>tools<|sep|>"
        + _make_call(
            "write_file", {"content": value, "path": "note.md"}, reversed_attrs=True
        )
        + "<|close|>tools<|sep|>"
    )
    assert KimiK3ToolParser().extract_tool_calls(text) == [
        (None, "write_file", {"content": value, "path": "note.md"})
    ]


def test_locate_argument_start_survives_literal_closing_markers():
    first = _make_call(
        "write_file",
        {"content": "a <|close|>call<|sep|> <|close|>tools<|sep|> b", "path": "a.md"},
    )
    prefix = (
        "<|open|>tools<|sep|>"
        + first
        + '<|open|>call tool="notify" index="1"<|sep|>'
        + '<|open|>argument key="message" type="string"<|sep|>hi '
    )
    active_only = (
        '<|open|>tools<|sep|><|open|>call tool="write_file" index="0"<|sep|>'
        '<|open|>argument key="content" type="string"<|sep|>'
        "a <|close|>call<|sep|> <|close|>tools<|sep|> "
    )
    tools_token = request_tools_var.set(TOOLS)
    try:
        parser = KimiK3ToolParser()
        start = parser.locate_argument_start(active_only)
        assert start is not None
        assert start.name == "write_file"

        second = parser.locate_argument_start(prefix)
        assert second is not None
        assert second.name == "notify"
    finally:
        request_tools_var.reset(tools_token)


@pytest.mark.parametrize("suffix", ["", "<|close|>tools<|sep|>"])
def test_literal_zero_arg_call_waits_for_following_boundary(suffix):
    parser = KimiK3ToolParser()
    literal_end = "example <|close|>call<|sep|>" + _make_call("notify", {}) + suffix
    prefix = (
        parser.tools_open
        + '<|open|>call tool="write_file" index="0"<|sep|>'
        + '<|open|>argument key="content" type="string"<|sep|>'
        + literal_end
    )
    for stateful in (False, True):
        state: dict = {}
        token = request_tool_state_var.set(state) if stateful else None
        try:
            assert parser.extract_tool_calls_streaming([""], prefix, prefix) is None
            full = (
                prefix
                + " end<|close|>argument<|sep|>"
                + '<|open|>argument key="path" type="string"<|sep|>note.md<|close|>argument<|sep|>'
                + "<|close|>call<|sep|>"
                + parser.tools_close
            )
            result = parser.extract_tool_calls_streaming(
                [prefix], full, full[len(prefix) :]
            )
            assert result == (
                None,
                "write_file",
                {"content": literal_end + " end", "path": "note.md"},
                0,
            )
        finally:
            if token is not None:
                request_tool_state_var.reset(token)

    if suffix:
        full = (
            prefix
            + " end<|close|>argument<|sep|>"
            + '<|open|>argument key="path" type="string"<|sep|>note.md<|close|>argument<|sep|>'
            + "<|close|>call<|sep|>"
            + parser.tools_close
        )
        stream = ArgumentStream()
        previous = [""]
        state = {"argument_stream": stream}
        collected: list = []
        stream_parser = KimiK3ToolParser()
        tools_token = request_tools_var.set(TOOLS)
        state_token = request_tool_state_var.set(state)
        try:
            first_events = stream.advance(
                stream_parser,
                stream_parser.locate_argument_start,
                previous,
                prefix,
                prefix,
                None,
            )
            assert first_events == []
            previous[-1] = prefix
            for current, delta, end_reason in (
                (full, full[len(prefix) :], None),
                (full, "", "stop"),
            ):
                collected.extend(
                    stream.advance(
                        stream_parser,
                        stream_parser.locate_argument_start,
                        previous,
                        current,
                        delta,
                        end_reason,
                    )
                )
                previous[-1] = current
        finally:
            request_tool_state_var.reset(state_token)
            request_tools_var.reset(tools_token)
        assert not stream.incomplete
        assert [(name, args) for _, name, args, *_ in collected if name] == [
            ("write_file", {"content": literal_end + " end", "path": "note.md"})
        ]


def test_missing_argument_end_does_not_hide_zero_arg_next_call():
    parser = KimiK3ToolParser()
    first = _make_call("write_file", {"path": "a.md", "content": "cut"})
    first = first.replace("cut<|close|>argument<|sep|>", "cut")
    text = (
        parser.tools_open
        + first
        + _make_call("status", {})
        + _make_call("notify", {"message": "ok"})
        + parser.tools_close
    )
    expected = [
        ("write_file", {"path": "a.md"}),
        ("status", {}),
        ("notify", {"message": "ok"}),
    ]
    assert parser.extract_tool_calls(text) == [(None, *call) for call in expected]
    for stateful in (False, True):
        events = _stream_events(KimiK3ToolParser(), text, 7, stateful=stateful)
        assert [(name, args) for _, name, args, *_ in events if name] == expected

    trailing = parser.tools_open + first + _make_call("status", {}) + parser.tools_close
    expected_trailing = [("write_file", {"path": "a.md"}), ("status", {})]
    assert parser.extract_tool_calls(trailing) == [
        (None, *call) for call in expected_trailing
    ]
    for stateful in (False, True):
        for finish_reason, expected_flush in (
            ("stop", expected_trailing),
            ("length", []),
        ):
            stream_parser = KimiK3ToolParser()
            previous = [""]
            events = []
            state: dict = {}
            token = request_tool_state_var.set(state) if stateful else None
            try:
                for i in range(0, len(trailing), 7):
                    delta = trailing[i : i + 7]
                    current = previous[-1] + delta
                    result = stream_parser.extract_tool_calls_streaming(
                        previous, current, delta
                    )
                    previous[-1] = current
                    if result is not None:
                        events.extend(result if isinstance(result, list) else [result])
                assert events == []
                flushed = stream_parser.flush_streaming_tool_calls(
                    trailing, finish_reason
                )
                assert [(name, args) for _, name, args, *_ in flushed] == expected_flush
            finally:
                if token is not None:
                    request_tool_state_var.reset(token)

    assert _collect_argument_stream(trailing, len(trailing)) == expected_trailing

    chained = (
        parser.tools_open
        + first
        + _make_call("status", {})
        + _make_call("ping", {})
        + _make_call("notify", {"message": "ok"})
        + parser.tools_close
    )
    expected_chained = [
        ("write_file", {"path": "a.md"}),
        ("status", {}),
        ("ping", {}),
        ("notify", {"message": "ok"}),
    ]
    assert parser.extract_tool_calls(chained) == [
        (None, *call) for call in expected_chained
    ]
    for stateful in (False, True):
        events = _stream_events(KimiK3ToolParser(), chained, 7, stateful=stateful)
        assert [
            (name, args) for _, name, args, *_ in events if name
        ] == expected_chained


def _collect_outgoing_chunks(pieces: list[str], tools: list[dict]):
    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = KimiK3ToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"
    previous = [""]
    state: dict = {}
    names: dict[int, str] = {}
    arguments: dict[int, str] = {}
    finish_reason = None

    def make_chunk(delta: str, end_reason):
        return {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta},
                    "finish_reason": end_reason,
                }
            ],
        }

    for delta, end_reason in [*((piece, None) for piece in pieces), ("", "stop")]:
        for out in model._post_process_completion_chunks(
            None,
            "test-model",
            make_chunk(delta, end_reason),
            previous_texts=previous,
            tool_call_state=state,
            tools=tools,
        ):
            choice = out["choices"][0]
            for call in choice["delta"].get("tool_calls") or []:
                index = call["index"]
                function = call["function"]
                if "name" in function:
                    names[index] = function["name"]
                arguments[index] = arguments.get(index, "") + function["arguments"]
            finish_reason = choice["finish_reason"] or finish_reason

    return names, arguments, finish_reason


@pytest.mark.parametrize("case", ["zero_arg", "with_arg", "zero_arg_then_arg"])
def test_trailing_recovery_outgoing_deltas_all_splits(case):
    parser = KimiK3ToolParser()
    first = _make_call("write_file", {"path": "a.md", "content": "cut"})
    first = first.replace("cut<|close|>argument<|sep|>", "cut")
    prefix = parser.tools_open + first
    if case == "zero_arg":
        siblings = _make_call("status", {})
        expected = [(0, "write_file", {"path": "a.md"}), (1, "status", {})]
    elif case == "with_arg":
        siblings = _make_call("notify", {"message": "ok"})
        expected = [
            (0, "write_file", {"path": "a.md"}),
            (1, "notify", {"message": "ok"}),
        ]
    else:
        siblings = _make_call("status", {}) + _make_call("notify", {"message": "ok"})
        expected = [
            (0, "write_file", {"path": "a.md"}),
            (1, "status", {}),
            (2, "notify", {"message": "ok"}),
        ]
    text = prefix + siblings + parser.tools_close
    recovery_tools = TOOLS + [{"type": "function", "function": {"name": "status"}}]

    split_cases: list[tuple[str, list[str]]] = [("single", [text])]
    split_cases.extend(
        (f"cut={cut}", [text[:cut], text[cut:]])
        for cut in range(len(prefix), len(text))
    )
    failures = []
    for label, pieces in split_cases:
        names, arguments, finish_reason = _collect_outgoing_chunks(
            pieces, recovery_tools
        )
        try:
            got = [
                (index, names[index], json.loads(arguments[index]))
                for index in sorted(names)
            ]
        except json.JSONDecodeError:
            got = None
        if finish_reason != "tool_calls" or got != expected:
            failures.append((label, finish_reason, names, arguments))
    assert not failures, f"{len(failures)} failures, first: {failures[:5]}"


def test_missing_argument_end_does_not_hide_next_call():
    text = (
        "<|open|>tools<|sep|>"
        '<|open|>call tool="write_file" index="0"<|sep|>'
        '<|open|>argument key="path" type="string"<|sep|>a.md<|close|>argument<|sep|>'
        '<|open|>argument key="content" type="string"<|sep|>cut<|close|>call<|sep|>\n  '
        + _make_call("notify", {"message": "ok"})
        + "<|close|>tools<|sep|>"
    )
    expected = [
        ("write_file", {"path": "a.md"}),
        ("notify", {"message": "ok"}),
    ]
    assert KimiK3ToolParser().extract_tool_calls(text) == [
        (None, *expected[0]),
        (None, *expected[1]),
    ]
    for stateful in (False, True):
        events = _stream_events(KimiK3ToolParser(), text, 7, stateful=stateful)
        assert [(name, args) for _, name, args, *_ in events if name] == expected


def test_missing_argument_end_flushes_on_stop_and_holds_on_length():
    from ...utils import ChatModelMixin
    from ..abstract_tool_parser import output_truncated_var

    text = (
        "<|open|>tools<|sep|>"
        '<|open|>call tool="write_file" index="0"<|sep|>'
        '<|open|>argument key="path" type="string"<|sep|>a.md<|close|>argument<|sep|>'
        '<|open|>argument key="content" type="string"<|sep|>cut'
        "<|close|>call<|sep|><|close|>tools<|sep|>"
    )
    parser = KimiK3ToolParser()
    assert parser.extract_tool_calls(text) == [(None, "write_file", {"path": "a.md"})]
    token = output_truncated_var.set(True)
    try:
        assert parser.extract_tool_calls(text) == [("", None, None)]
    finally:
        output_truncated_var.reset(token)

    def stream_with_reason(finish_reason: str):
        model = ChatModelMixin()
        model.tool_parser = KimiK3ToolParser()
        model.reasoning_parser = None
        model.model_family = None
        model.model_uid = "test-model"
        previous = [""]
        state: dict = {}
        calls: list = []
        reason = None

        def chunk(delta: str, end_reason):
            return {
                "id": "test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": delta},
                        "finish_reason": end_reason,
                    }
                ],
            }

        for i in range(0, len(text), 7):
            for out in model._post_process_completion_chunks(
                None,
                "test-model",
                chunk(text[i : i + 7], None),
                previous_texts=previous,
                tool_call_state=state,
                tools=TOOLS,
            ):
                choice = out["choices"][0]
                calls.extend(choice["delta"].get("tool_calls") or [])
                reason = choice["finish_reason"] or reason
        for out in model._post_process_completion_chunks(
            None,
            "test-model",
            chunk("", finish_reason),
            previous_texts=previous,
            tool_call_state=state,
            tools=TOOLS,
        ):
            choice = out["choices"][0]
            calls.extend(choice["delta"].get("tool_calls") or [])
            reason = choice["finish_reason"] or reason
        return calls, reason

    stop_calls, stop_reason = stream_with_reason("stop")
    assert stop_reason == "length"
    assert stop_calls[-1]["function"]["name"] == "write_file"
    assert json.loads(stop_calls[-1]["function"]["arguments"]) == {"path": "a.md"}

    length_calls, length_reason = stream_with_reason("length")
    assert length_reason == "length"
    assert all(c["function"]["arguments"] != '{"path": "a.md"}' for c in length_calls)
    assert KimiK3ToolParser().flush_streaming_tool_calls(text, "length") == []


def test_unclosed_argument_with_literal_end_marker_keeps_length():
    from ...utils import ChatModelMixin

    text = (
        "<|open|>tools<|sep|>"
        '<|open|>call tool="write_file" index="0"<|sep|>'
        '<|open|>argument key="content" type="string"<|sep|>'
        "a <|close|>call<|sep|> <|close|>tools<|sep|> b"
    )
    model = ChatModelMixin()
    model.tool_parser = KimiK3ToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"
    previous = [""]
    state: dict = {}
    calls = []
    reason = None

    def chunk(delta: str, end_reason):
        return {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta},
                    "finish_reason": end_reason,
                }
            ],
        }

    for i in range(0, len(text), 7):
        for out in model._post_process_completion_chunks(
            None,
            "test-model",
            chunk(text[i : i + 7], None),
            previous_texts=previous,
            tool_call_state=state,
            tools=TOOLS,
        ):
            choice = out["choices"][0]
            calls.extend(choice["delta"].get("tool_calls") or [])
            reason = choice["finish_reason"] or reason
    final_chunks = model._post_process_completion_chunks(
        None,
        "test-model",
        chunk("", "length"),
        previous_texts=previous,
        tool_call_state=state,
        tools=TOOLS,
    )
    for out in final_chunks:
        choice = out["choices"][0]
        calls.extend(choice["delta"].get("tool_calls") or [])
        reason = choice["finish_reason"] or reason
    assert final_chunks[-1]["choices"][0]["delta"]["tool_calls"] == []
    assert reason == "length"
    assert all(c["function"]["arguments"] != "{}" for c in calls)
    assert "".join(c["function"]["arguments"] for c in calls) == '{"content": "a '
    assert KimiK3ToolParser().flush_streaming_tool_calls(text, "length") == []
