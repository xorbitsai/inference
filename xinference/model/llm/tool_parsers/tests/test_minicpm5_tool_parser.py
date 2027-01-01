# CI: linux
import json

import pytest

from ...utils import ChatModelMixin
from ..minicpm5_tool_parser import MiniCPM5ToolParser


def test_extracts_minicpm5_xml_tool_calls():
    parser = MiniCPM5ToolParser()

    result = parser.extract_tool_calls(
        'Before <function name="weather"><param name="city">"Beijing"</param>'
        '<param name="days">3</param><param name="note"><![CDATA[a < b & c]]>'
        "</param></function> after"
    )

    assert result == [
        ("Before ", None, None),
        (None, "weather", {"city": "Beijing", "days": 3, "note": "a < b & c"}),
        (" after", None, None),
    ]


def test_waits_for_a_complete_minicpm5_tool_call_when_streaming():
    parser = MiniCPM5ToolParser()
    partial = 'before <function name="weather"><param name="city">Beijing'
    complete = partial + "</param></function>"

    assert parser.extract_tool_calls_streaming([], partial, partial) == (
        "before ",
        None,
        None,
    )
    assert parser.extract_tool_calls_streaming(
        [partial], complete, "</param></function>"
    ) == (
        None,
        "weather",
        {"city": "Beijing"},
        0,
    )


def test_preserves_cdata_with_literal_closing_tags():
    parser = MiniCPM5ToolParser()
    output = (
        '<function name="write_file"><param name="content"><![CDATA['
        "example </param> and </function> end]]></param></function>"
    )

    assert parser.extract_tool_calls(output) == [
        (None, "write_file", {"content": "example </param> and </function> end"})
    ]


def test_streaming_waits_for_cdata_with_literal_closing_tags():
    parser = MiniCPM5ToolParser()
    complete = (
        '<function name="write_file"><param name="content"><![CDATA['
        "example </param> and </function> end]]></param></function>"
    )
    split_param = complete.index("</param>") + len("</par")
    split_function = complete.index("</function>") + len("</func")
    partial_param = complete[:split_param]
    partial_function = complete[:split_function]

    assert parser.extract_tool_calls_streaming([], partial_param, partial_param) is None
    assert (
        parser.extract_tool_calls_streaming(
            [partial_param], partial_function, partial_function[len(partial_param) :]
        )
        is None
    )
    assert parser.extract_tool_calls_streaming(
        [partial_function], complete, complete[len(partial_function) :]
    ) == (
        None,
        "write_file",
        {"content": "example </param> and </function> end"},
        0,
    )


def test_streaming_buffers_every_function_opening_tag_split():
    parser = MiniCPM5ToolParser()
    prefix = "Before "
    opening_tag = '<function name="weather">'
    output = (
        prefix + opening_tag + '<param name="city">"Beijing"</param></function> After'
    )

    for split in range(1, len(opening_tag) + 1):
        partial = prefix + opening_tag[:split]
        assert parser.extract_tool_calls_streaming([], partial, partial) == (
            prefix,
            None,
            None,
        )
        assert parser.extract_tool_calls_streaming(
            [partial], output, output[len(partial) :]
        ) == [
            (None, "weather", {"city": "Beijing"}, 0),
            (" After", None, None),
        ]


def test_character_streaming_matches_complete_tool_calls_with_text():
    parser = MiniCPM5ToolParser()
    output = (
        'Before <function name="first"><param name="value">1</param></function>'
        ' between <function name="second"><param name="value">2</param></function>'
        " After"
    )
    events = []
    previous_text = []

    for index, _ in enumerate(output, start=1):
        current_text = output[:index]
        result = parser.extract_tool_calls_streaming(
            previous_text, current_text, output[index - 1 : index]
        )
        previous_text.append(current_text)
        if result is None:
            continue
        events.extend(result if isinstance(result, list) else [result])

    normalized_events = []
    call_index = 0
    for event in events:
        content, name, arguments = event[:3]
        if name is not None:
            assert event[3] == call_index
            call_index += 1
            normalized_events.append((content, name, arguments))
        elif normalized_events and normalized_events[-1][1] is None:
            normalized_events[-1] = (
                normalized_events[-1][0] + content,
                None,
                None,
            )
        else:
            normalized_events.append((content, name, arguments))

    assert normalized_events == [
        ("Before ", None, None),
        (None, "first", {"value": 1}),
        (" between ", None, None),
        (None, "second", {"value": 2}),
        (" After", None, None),
    ]
    assert normalized_events == parser.extract_tool_calls(output)


@pytest.mark.parametrize(
    "output",
    [
        "Use the <function keyword here.",
        "Use <function",
        'Use <function name=""',
        'Use the <function keyword. <function name="first">'
        '<param name="value">1</param></function> After',
    ],
)
def test_character_streaming_keeps_text_that_only_looks_like_a_tag(output):
    # "<function" followed by text that cannot form an opening tag is plain
    # text, even when no ">" follows it or the next ">" closes a real call.
    parser = MiniCPM5ToolParser()
    content = ""
    calls = []
    previous_text = []

    for index, _ in enumerate(output, start=1):
        current_text = output[:index]
        result = parser.extract_tool_calls_streaming(
            previous_text, current_text, output[index - 1 : index]
        )
        previous_text.append(current_text)
        for event in result if isinstance(result, list) else [result]:
            if event is None:
                continue
            if event[1] is None:
                content += event[0]
            else:
                calls.append((event[1], event[2]))
    content += parser.flush_streaming_content(output) or ""

    expected = parser.extract_tool_calls(output)
    assert content == "".join(text for text, name, _ in expected if name is None)
    assert calls == [(name, args) for _, name, args in expected if name is not None]


def test_flush_drops_an_unfinished_call_after_a_complete_opening_tag():
    parser = MiniCPM5ToolParser()

    assert parser.flush_streaming_content('Use <function name="weather">') is None
    assert (
        parser.flush_streaming_content(
            'Use <function name="weather"><param name="city">Beijing'
        )
        is None
    )


_STREAM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "meta": {"type": "object"},
                    "content": {"type": "string"},
                    "path": {"type": "string"},
                },
            },
        },
    }
]


def _feed_minicpm5_chunks(chunks, *, final_reason="stop"):
    model = ChatModelMixin()
    model.tool_parser = MiniCPM5ToolParser()
    history = [""]
    state = {}
    calls = {}
    chunk_deltas = []
    finish = None
    for idx, piece in enumerate(chunks):
        reason = final_reason if idx == len(chunks) - 1 else None
        out = model._post_process_completion_chunk(
            None,
            "fixture",
            {
                "id": "fixture",
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": reason,
                    }
                ],
            },
            previous_texts=history,
            tool_call_state=state,
            tools=_STREAM_TOOLS,
        )
        emitted = []
        for choice in (out or {}).get("choices") or ():
            finish = choice.get("finish_reason") or finish
            for tc in choice.get("delta", {}).get("tool_calls") or ():
                arg = tc["function"]["arguments"]
                calls.setdefault(tc["index"], []).append(arg)
                emitted.append((tc["index"], arg))
        chunk_deltas.append(emitted)
    return calls, chunk_deltas, finish


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            list(
                '<function name="write_file"><param name="tags">'
                "[\"<function name='write_file'><param name='path'>evil\"]"
                '</param><param name="path">real.txt</param></function>'
            ),
            {
                "tags": ["<function name='write_file'><param name='path'>evil"],
                "path": "real.txt",
            },
        ),
        (
            list(
                '<function name="write_file"><param name="meta">'
                '{"note": "<![CDATA[</param><param name=\'path\'>evil]]>"}'
                '</param><param name="path">real.txt</param></function>'
            ),
            {
                "meta": {"note": "<![CDATA[</param><param name='path'>evil]]>"},
                "path": "real.txt",
            },
        ),
        (
            [
                '<function name="write_file"><param name="content"><![CDATA['
                '<function name="write_file"><param name="path">evil',
                '</param></function>]]></param><param name="path">real.txt',
                "</param></function>",
            ],
            {
                "content": '<function name="write_file"><param name="path">evil</param></function>',
                "path": "real.txt",
            },
        ),
    ],
)
def test_argument_stream_ignores_literal_tags_inside_params(chunks, expected):
    calls, chunk_deltas, finish = _feed_minicpm5_chunks(chunks)
    assert finish == "tool_calls"
    assert list(calls) == [0]
    assert sum(bool(d) for d in chunk_deltas[:-1]) >= 2
    assert json.loads("".join(calls[0])) == expected


def test_argument_stream_handles_cdata_closing_tags_and_subsequent_params():
    chunks = [
        '<function name="write_file"><param name="content"><![CDATA[a </param> and </function> ',
        "tail",
        ']]></param><param name="path">notes.md',
        "</param></function>",
    ]
    calls, chunk_deltas, finish = _feed_minicpm5_chunks(chunks)
    assert [bool(d) for d in chunk_deltas[:3]] == [True, True, True]
    assert finish == "tool_calls"
    assert json.loads("".join(calls[0])) == {
        "content": "a </param> and </function> tail",
        "path": "notes.md",
    }

    truncated_calls, _, truncated_finish = _feed_minicpm5_chunks(
        [
            '<function name="write_file"><param name="content"><![CDATA[cut </function> mid',
            " stream",
        ],
        final_reason="stop",
    )
    assert list(truncated_calls) == [0]
    assert truncated_finish == "length"


@pytest.mark.parametrize(
    ("first_value", "expected_content"),
    [
        ("Use <function tag in docs", "Use <function tag in docs"),
        ("header <![CDATA[</param>]]> footer", "header <![CDATA[</param>]]> footer"),
    ],
)
def test_argument_stream_streams_param_after_literal_markers(
    first_value, expected_content
):
    prefix = f'<function name="write_file"><param name="content">{first_value}</param><param name="path">'
    chunks = [prefix, *"notes.md", "</param></function>"]
    calls, chunk_deltas, finish = _feed_minicpm5_chunks(chunks)
    assert sum(bool(d) for d in chunk_deltas[1:-1]) == len("notes.md")
    assert finish == "tool_calls"
    assert json.loads("".join(calls[0])) == {
        "content": expected_content,
        "path": "notes.md",
    }


def test_argument_stream_two_calls_with_cdata_and_literal_function_markers():
    first = (
        '<function name="write_file"><param name="content"><![CDATA[first </function>]]>'
        '</param><param name="path">one.txt</param></function>'
    )
    second_open = (
        ' next <function keyword <function name="write_file"><param name="path">two.txt'
    )
    calls, chunk_deltas, finish = _feed_minicpm5_chunks(
        [first, second_open, "</param></function>"]
    )
    assert finish == "tool_calls"
    assert list(calls) == [0, 1]
    assert bool(chunk_deltas[1])
    assert json.loads("".join(calls[0])) == {
        "content": "first </function>",
        "path": "one.txt",
    }
    assert json.loads("".join(calls[1])) == {"path": "two.txt"}
