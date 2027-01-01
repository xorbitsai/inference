# CI: linux

import pytest

from ..gemma_tool_parser import GemmaToolParser


@pytest.fixture
def parser():
    return GemmaToolParser()


def test_extract_tool_calls(parser):
    output = (
        "<|tool_call>call:get_weather"
        '{location:<|"|>上海<|"|>,unit:<|"|>celsius<|"|>}'
        "<tool_call|>"
    )
    result = parser.extract_tool_calls(output)
    assert result == [(None, "get_weather", {"location": "上海", "unit": "celsius"})]


def test_extract_tool_calls_with_surrounding_text(parser):
    output = (
        "Thought...\n"
        "<|tool_call>call:get_weather"
        '{location:<|"|>上海<|"|>}'
        "<tool_call|>\nThanks"
    )
    result = parser.extract_tool_calls(output)
    assert result == [
        ("Thought...\n", None, None),
        (None, "get_weather", {"location": "上海"}),
        ("\nThanks", None, None),
    ]


def test_extract_tool_calls_streaming(parser):
    previous = [""]
    block = "<|tool_call>call:get_weather" '{location:<|"|>上海<|"|>}' "<tool_call|>"
    result = parser.extract_tool_calls_streaming(previous, block, block)
    assert result == (None, "get_weather", {"location": "上海"})


def test_streaming_ignores_processed_block(parser):
    block = "<|tool_call>call:get_weather" '{location:<|"|>上海<|"|>}' "<tool_call|>"
    previous = [block]
    current = block + " more text"
    result = parser.extract_tool_calls_streaming(previous, current, " more text")
    assert result == (" more text", None, None)


def test_string_values_may_contain_quotes(parser):
    # Gemma delimits strings with <|"|> instead of quoting them, so a value is
    # free to contain double quotes. Replacing the delimiters textually and
    # handing the result to json.loads broke on exactly this, which is what
    # every routing prompt that quotes the user back produces.
    output = (
        "<|tool_call>call:select_execution_pattern"
        '{action:<|"|>final_answer<|"|>,'
        'reason:<|"|>The user said "你好" (Hello), a simple greeting.<|"|>,'
        "requires_current_or_external_facts:false}"
        "<tool_call|>"
    )

    result = parser.extract_tool_calls(output)

    assert result == [
        (
            None,
            "select_execution_pattern",
            {
                "action": "final_answer",
                "reason": 'The user said "你好" (Hello), a simple greeting.',
                "requires_current_or_external_facts": False,
            },
        )
    ]


def test_string_values_may_look_like_arguments(parser):
    # A key is only a key in the structural text between strings; `b:` inside a
    # value must survive verbatim rather than being quoted as one.
    output = (
        "<|tool_call>call:note"
        '{text:<|"|>a,b:c and a backslash \\ plus a\nnewline<|"|>}'
        "<tool_call|>"
    )

    result = parser.extract_tool_calls(output)

    assert result == [
        (None, "note", {"text": "a,b:c and a backslash \\ plus a\nnewline"})
    ]


def test_keys_with_non_ascii_dots_or_spaces(parser):
    # Keys were quoted only when they matched [A-Za-z0-9_-], so any other
    # property name made the whole call fall back to text.
    output = (
        "<|tool_call>call:f"
        '{城市:<|"|>北京<|"|>,user.name:<|"|>a<|"|>,max tokens:5,'
        "nested:{内层 键:[1,{a.b:null}]}}"
        "<tool_call|>"
    )
    assert parser.extract_tool_calls(output) == [
        (
            None,
            "f",
            {
                "城市": "北京",
                "user.name": "a",
                "max tokens": 5,
                "nested": {"内层 键": [1, {"a.b": None}]},
            },
        )
    ]


def test_empty_and_repeated_arguments(parser):
    # Empty strings are two delimiters back to back, and Gemma sometimes emits a
    # key twice; the later value wins, as in JSON.
    output = (
        "<|tool_call>call:probe"
        '{missing_verification:<|"|><|"|>,flag:true,flag:false}'
        "<tool_call|>"
    )

    result = parser.extract_tool_calls(output)

    assert result == [(None, "probe", {"missing_verification": "", "flag": False})]


def test_unterminated_string_is_reported_as_text(parser):
    output = '<|tool_call>call:note{text:<|"|>never closed}<tool_call|>'

    result = parser.extract_tool_calls(output)

    # unparsable blocks come back as content rather than a bogus tool call
    assert result == [(output, None, None)]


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


def test_streaming_second_tool_call_is_not_content(parser):
    deltas = [
        "<|tool_call>",
        'call:get_weather{location:<|"|>上海<|"|>}',
        "<tool_call|>",
        "<|tool_call>",
        'call:get_time{zone:<|"|>UTC<|"|>}',
        "<tool_call|>",
    ]
    content, calls = _stream(parser, deltas)
    assert content == ""
    assert calls == [
        ("get_weather", {"location": "上海"}),
        ("get_time", {"zone": "UTC"}),
    ]


def test_streaming_keeps_text_around_tool_calls(parser):
    deltas = [
        "Checking. <|tool_call>",
        'call:get_weather{location:<|"|>上海<|"|>}',
        "<tool_call|> Done.",
    ]
    content, calls = _stream(parser, deltas)
    assert content == "Checking.  Done."
    assert calls == [("get_weather", {"location": "上海"})]


def _stream_calls(parser, deltas):
    previous_texts = [""]
    calls = []
    for delta in deltas:
        current_text = previous_texts[-1] + delta
        result = parser.extract_tool_calls_streaming(
            previous_texts, current_text, delta
        )
        previous_texts[-1] = current_text
        if result is None:
            continue
        for event in result if isinstance(result, list) else [result]:
            if event[1] is not None:
                calls.append(event[:3])
    return calls


def test_streaming_long_call_in_small_deltas():
    parser = GemmaToolParser()
    code = "print(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)\nprint(1)"
    deltas = ["Writing.", "<|tool_call>", "call:write_file{path:", '<|"|>', "a.py"]
    deltas += ['<|"|>', ",content:", '<|"|>']
    deltas += [code[i : i + 3] for i in range(0, len(code), 3)]
    deltas += ['<|"|>', "}", "<tool_call|>", " Done."]

    assert _stream_calls(parser, deltas) == [
        (None, "write_file", {"path": "a.py", "content": code})
    ]


def _gemma_call(name, **args):
    def encode(value):
        if isinstance(value, str):
            return f'<|"|>{value}<|"|>'
        if isinstance(value, dict):
            return "{" + ",".join(f"{k}:{encode(v)}" for k, v in value.items()) + "}"
        if isinstance(value, list):
            return "[" + ",".join(encode(item) for item in value) + "]"
        return str(value).lower() if isinstance(value, bool) else str(value)

    return f"<|tool_call>call:{name}{encode(args)}<tool_call|>"


def _gemma_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        },
    ]


def _gemma_completion(text, finish_reason="stop"):
    return {
        "id": "test",
        "object": "text_completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
    }


def _stream_via_mixin(text, size, finish_reason="stop"):
    import json

    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = GemmaToolParser()
    model.model_family = None
    model.model_uid = "test-model"
    chunks = [
        _gemma_completion(text[i : i + size], None) for i in range(0, len(text), size)
    ] + [_gemma_completion("", finish_reason)]
    content = ""
    assembled = {}
    reason = None
    for chunk in model._to_tool_completion_chunks(iter(chunks), tools=_gemma_tools()):
        choice = chunk["choices"][0]
        content += choice["delta"].get("content") or ""
        for call in choice["delta"].get("tool_calls") or []:
            entry = assembled.setdefault(call["index"], {"name": "", "args": ""})
            entry["name"] += call["function"].get("name") or ""
            entry["args"] += call["function"].get("arguments") or ""
        reason = choice["finish_reason"] or reason
    calls = [
        (assembled[idx]["name"], json.loads(assembled[idx]["args"]))
        for idx in sorted(assembled)
    ]
    return content, calls, reason


@pytest.mark.parametrize(
    "value",
    [
        "End with <tool_call|>.",
        "example: <|tool_call>call:rm{id:1}<tool_call|> done",
        '{"a": 1}<tool_call|> tail',
        "start: <|tool_call> middle <tool_call|> end",
    ],
    ids=["end-tag", "quoted-call", "brace-and-end-tag", "both-tags"],
)
@pytest.mark.parametrize("size", [1, 7, 1000])
def test_literal_call_tags_in_string_argument(parser, value, size):
    from ...utils import ChatModelMixin

    first = {"path": "a.md", "content": value}
    second = {"city": "Paris"}
    text = (
        f"Writing.{_gemma_call('write_file', **first)}"
        f"{_gemma_call('get_weather', **second)}Done."
    )

    assert parser.extract_tool_calls(text) == [
        ("Writing.", None, None),
        (None, "write_file", first),
        (None, "get_weather", second),
        ("Done.", None, None),
    ]

    deltas = [text[i : i + size] for i in range(0, len(text), size)]
    content, calls = _stream(parser, deltas)
    assert content == "Writing.Done."
    assert calls == [("write_file", first), ("get_weather", second)]

    model = ChatModelMixin()
    model.tool_parser = parser
    model.model_family = None
    model.model_uid = "test-model"
    complete = model._post_process_completion(
        None, "test-model", _gemma_completion(text), _gemma_tools()
    )["choices"][0]
    assert complete["message"]["content"] == "Writing.Done."
    assert complete["finish_reason"] == "tool_calls"

    stream_content, stream_calls, stream_reason = _stream_via_mixin(text, size)
    assert stream_content == "Writing.Done."
    assert stream_calls == [("write_file", first), ("get_weather", second)]
    assert stream_reason == "tool_calls"


def test_every_two_chunk_split_with_literal_end_tag(parser):
    first = {"path": "a.md", "content": "End with <tool_call|>."}
    second = {"city": "Beijing"}
    text = (
        f"Before.{_gemma_call('write_file', **first)}"
        f"Mid.{_gemma_call('get_weather', **second)}After."
    )
    for split in range(1, len(text)):
        content, calls = _stream(parser, [text[:split], text[split:]])
        assert content == "Before.Mid.After."
        assert calls == [("write_file", first), ("get_weather", second)]


def test_nested_string_and_prose_delimiter_keep_call_intact(parser):
    args = {
        "meta": {"note": "end with <tool_call|>"},
        "items": ["<|tool_call>call:noop{}<tool_call|>", "plain"],
    }
    text = f'Explain <|"|> delimiters.{_gemma_call("write_file", **args)}Done.'
    assert parser.extract_tool_calls(text) == [
        ('Explain <|"|> delimiters.', None, None),
        (None, "write_file", args),
        ("Done.", None, None),
    ]
    content, calls = _stream(parser, [text[i : i + 5] for i in range(0, len(text), 5)])
    assert content == 'Explain <|"|> delimiters.Done.'
    assert calls == [("write_file", args)]


def test_truncated_string_with_literal_end_tag_is_not_emitted(parser):
    text = '<|tool_call>call:write_file{content:<|"|>example: <tool_call|> still open'
    assert parser.extract_tool_calls(text) == [(text, None, None)]
    assert parser._settled_length(text) == 0
    assert parser.flush_streaming_content(text) is None
    assert _stream(parser, [text[i : i + 7] for i in range(0, len(text), 7)]) == (
        "",
        [],
    )


def test_locate_argument_start_and_close_call_skip_quoted_tags(parser):
    from ..abstract_tool_parser import request_tools_var

    text = (
        '<|tool_call>call:write_file{path:<|"|>a.md<|"|>,'
        'content:<|"|>example: <|tool_call>call:rm{id:1}<tool_call|> still open'
    )
    token = request_tools_var.set(_gemma_tools())
    try:
        start = parser.locate_argument_start(text)
        assert start is not None
        assert start.name == "write_file"
        assert start.call_position == 0
        assert start.close_frame(text, start.position) == -1

        closed = text + '<|"|>}<tool_call|>'
        assert start.close_frame(closed, start.position) == closed.rfind("<tool_call|>")

        second_open = (
            '<|tool_call>call:write_file{path:<|"|>a.md<|"|>,'
            'content:<|"|>use <tool_call|> here<|"|>,'
            'note:<|"|>still open'
        )
        start_after = parser.locate_argument_start(second_open)
        assert start_after is not None
        assert start_after.close_frame(second_open, start_after.position) == -1
    finally:
        request_tools_var.reset(token)


def test_flush_streaming_content_after_call_with_literal_end_tag(parser):
    text = f"{_gemma_call('write_file', path='a.md', content='end <tool_call|>')}<|tool"
    assert parser.flush_streaming_content(text) == "<|tool"
    open_text = (
        '<|tool_call>call:write_file{path:<|"|>a.md<|"|>,'
        'content:<|"|>end <tool_call|><|tool'
    )
    assert parser.flush_streaming_content(open_text) is None


def test_malformed_call_with_literal_end_tag_does_not_block_next_call(parser):
    import json

    from ...utils import ChatModelMixin

    bad = '<|tool_call>call:write_file{content:<|"|>x <tool_call|> y<|"|>,bad}<tool_call|>'
    good = _gemma_call("get_weather", city="Paris")
    text = f"{bad}{good}Done."
    assert parser.extract_tool_calls(text) == [
        (bad, None, None),
        (None, "get_weather", {"city": "Paris"}),
        ("Done.", None, None),
    ]
    content, calls = _stream(parser, [text[i : i + 7] for i in range(0, len(text), 7)])
    assert content == f"{bad}Done."
    assert calls == [("get_weather", {"city": "Paris"})]

    # With ArgumentStream active, the rejected frame retires its reader when it
    # truly closes (not at the quoted <tool_call|>), so the next call is not
    # absorbed and finish_reason becomes "length" because partial args went out.
    model = ChatModelMixin()
    model.tool_parser = parser
    model.model_family = None
    model.model_uid = "test-model"
    chunks = [
        _gemma_completion(text[i : i + 7], None) for i in range(0, len(text), 7)
    ] + [_gemma_completion("", "stop")]
    stream_content = ""
    assembled = {}
    reason = None
    for chunk in model._to_tool_completion_chunks(iter(chunks), tools=_gemma_tools()):
        choice = chunk["choices"][0]
        stream_content += choice["delta"].get("content") or ""
        for call in choice["delta"].get("tool_calls") or []:
            entry = assembled.setdefault(call["index"], {"name": "", "args": ""})
            entry["name"] += call["function"].get("name") or ""
            entry["args"] += call["function"].get("arguments") or ""
        reason = choice["finish_reason"] or reason
    assert stream_content == f"{bad}Done."
    assert reason == "length"
    assert assembled[0]["name"] == "write_file"
    assert assembled[0]["args"].startswith('{"content": "x <tool_call|> y')
    assert (assembled[1]["name"], json.loads(assembled[1]["args"])) == (
        "get_weather",
        {"city": "Paris"},
    )


def test_string_array_reuses_end_candidate_across_closed_strings(parser):
    # A string closing right before <tool_call|> leaves the candidate valid,
    # while a string spanning across it forces a fresh search past that string.
    items = ["hello" for _ in range(1024)] + ["end <tool_call|>"]
    encoded = ",".join(f'<|"|>{item}<|"|>' for item in items)
    text = f"<|tool_call>call:f{{items:[{encoded}]}}<tool_call|>"
    assert parser.extract_tool_calls_streaming([text], text + "x", "x") == (
        "x",
        None,
        None,
    )

    adjacent = '<|tool_call>call:f{items:[<|"|>a<|"|>,<|"|>b<|"|>]}<tool_call|>'
    assert parser.extract_tool_calls(adjacent) == [(None, "f", {"items": ["a", "b"]})]

    tight = '<|tool_call>call:f<|"|>a<|"|><tool_call|>'
    assert parser._find_call_end(tight, len("<|tool_call>")) == tight.rfind(
        "<tool_call|>"
    )

    spanning = (
        '<|tool_call>call:f{items:[<|"|>a<|"|>,<|"|>b<tool_call|>c<|"|>'
        ',<|"|>d<|"|>]}<tool_call|>'
    )
    assert parser.extract_tool_calls(spanning) == [
        (None, "f", {"items": ["a", "b<tool_call|>c", "d"]})
    ]
