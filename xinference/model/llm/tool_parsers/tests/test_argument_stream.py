# CI: linux
import json

import pytest

from ...core import chat_context_var
from ...reasoning_parser import ReasoningParser
from ...tool_controls import single_tool_chunks
from ...utils import ChatModelMixin, generate_completion_chunk, with_continuous_usage
from .. import TOOL_PARSERS

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "code": {"type": "string"},
                    "line": {"type": "integer"},
                },
            },
        },
    }
]
CODE = '404 "雪"\npath\\file'
ENCODED = json.dumps(CODE, ensure_ascii=False)


def dsml(wrapper, prefix):
    return (
        f'<{prefix}{wrapper}><{prefix}invoke name="write">'
        f'<{prefix}parameter name="code" string="true">',
        f'</{prefix}parameter><{prefix}parameter name="line" string="false">'
        f"7</{prefix}parameter></{prefix}invoke></{prefix}{wrapper}>",
    )


CALLS = {
    "deepseek-v3.2": (*dsml("function_calls", "｜DSML｜"), CODE),
    "deepseek-v4": (*dsml("tool_calls", "｜DSML｜"), CODE),
    "deepseek-v4.1": (*dsml("calls", "｜DSML｜ "), CODE),
    "deepseek-v3.1": (
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>write<｜tool▁sep｜>{"code":',
        ',"line":7}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
        ENCODED,
    ),
    "deepseek-r1": (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>write\n"
        + chr(96) * 3
        + 'json\n{"code":',
        ',"line":7}\n' + chr(96) * 3 + "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ENCODED,
    ),
    "deepseek-v3": (
        chr(96) * 3 + 'json\n{"name":"write","parameters":{"code":',
        ',"line":7}}\n' + chr(96) * 3,
        ENCODED,
    ),
    "llama3": ('{"name":"write","parameters":{"code":', ',"line":7}}', ENCODED),
    "qwen": (
        '<tool_call>{"name":"write","arguments":{"code":',
        ',"line":7}}</tool_call>',
        ENCODED,
    ),
    "hy4": (
        "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>",
        "</arg_value:opensource><arg_key:opensource>line</arg_key:opensource><arg_value:opensource>7</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        CODE,
    ),
    "glm5": (
        "<tool_call>write<arg_key>code</arg_key><arg_value>",
        "</arg_value><arg_key>line</arg_key><arg_value>7</arg_value></tool_call>",
        CODE,
    ),
    "gemma": (
        '<|tool_call>call:write{code:<|"|>',
        '<|"|>,line:7}<tool_call|>',
        CODE,
    ),
    "kimi-k3": (
        '<|open|>tools<|sep|><|open|>call tool="write"<|sep|>'
        '<|open|>argument key="code" type="string"<|sep|>',
        '<|close|>argument<|sep|><|open|>argument key="line" type="integer"<|sep|>'
        "7<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
        CODE,
    ),
    "muse": (
        "<|start|>assistant to=write<|message|><atem:function_calls>"
        '<atem:invoke name="write"><atem:parameter name="code">',
        '</atem:parameter><atem:parameter name="line">7</atem:parameter>'
        "</atem:invoke></atem:function_calls>",
        CODE,
    ),
    "minicpm5": (
        '<function name="write"><param name="code">',
        '</param><param name="line">7</param></function>',
        CODE,
    ),
    "minimax": (
        '<minimax:tool_call><invoke name="write"><parameter name="code">',
        '</parameter><parameter name="line">7</parameter></invoke></minimax:tool_call>',
        CODE,
    ),
    "minimax_m3": (
        "<minimax:tool_call><invoke name='write'><parameter name='code'>",
        "</parameter><line>7</line></invoke></minimax:tool_call>",
        CODE,
    ),
    "seed-oss": (
        "<seed:tool_call><function=write><parameter=code>",
        "</parameter><parameter=line>7</parameter></function></seed:tool_call>",
        CODE,
    ),
}


def feed(model, text, history, state, finish=None, *, tools=TOOLS):
    chunk = {
        "id": "fixture",
        "model": "fixture",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}],
    }
    return model._post_process_completion_chunk(
        None,
        "fixture",
        chunk,
        previous_texts=history,
        tool_call_state=state,
        tools=tools,
    )


def deltas(chunk):
    if chunk:
        return chunk["choices"][0]["delta"]["tool_calls"]
    return []


def test_matrix_covers_every_registered_parser():
    assert set(CALLS) | {"glm4"} == set(TOOL_PARSERS)


@pytest.mark.parametrize("parser_name", CALLS)
@pytest.mark.parametrize("size", (1, 17))
def test_streams_tool_calls(parser_name, size):
    opening, closing, value = CALLS[parser_name]
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state, calls = [""], {}, []

    def step(text):
        for offset in range(0, len(text), size):
            chunk = feed(model, text[offset : offset + size], history, state)
            if chunk:
                assert not chunk["choices"][0]["delta"]["content"]
            calls.extend(deltas(chunk))

    step(opening + value)
    before_close = "".join(call["function"]["arguments"] for call in calls)
    if parser_name in ("hy4", "llama3", "minimax_m3", "muse"):
        assert not before_close
    else:
        assert "404" in before_close
        with pytest.raises(json.JSONDecodeError):
            json.loads(before_close)

    step(closing)
    assert {call["index"] for call in calls} == {0}
    assert sum("id" in call for call in calls) == 1
    assert sum("name" in call["function"] for call in calls) == 1
    assert calls[0]["function"]["name"] == "write"
    assert json.loads("".join(call["function"]["arguments"] for call in calls)) == {
        "code": CODE,
        "line": 7,
    }
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "tool_calls"
    )


@pytest.mark.parametrize("parser_name", CALLS)
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_truncation_does_not_close_arguments(parser_name, finish_reason):
    opening, _, value = CALLS[parser_name]
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    partial = deltas(feed(model, opening + value, history, state))
    assert bool(partial) == (parser_name not in ("hy4", "llama3", "minimax_m3", "muse"))
    chunk = feed(model, "", history, state, finish_reason)
    assert not deltas(chunk)
    assert chunk["choices"][0]["finish_reason"] == (
        "length" if partial else finish_reason
    )


def test_deepseek_streams_long_second_argument():
    opening, closing, value = CALLS["deepseek-v4.1"]
    tag = '<｜DSML｜ parameter name="code" string="true">'
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    history, state = [""], {}
    parts = [
        opening.replace(tag, '<｜DSML｜ parameter name="path" string="true">main.py'),
        "</｜DSML｜ parameter>",
        tag + value,
        closing,
    ]
    events = [deltas(feed(model, part, history, state)) for part in parts]
    assert "main.py" in events[0][0]["function"]["arguments"]
    assert "404" in events[2][0]["function"]["arguments"]
    assert json.loads(
        "".join(call["function"]["arguments"] for batch in events for call in batch)
    ) == {"path": "main.py", "code": CODE, "line": 7}


_V41_OPEN = "<｜DSML｜ calls>"
_V41_CLOSE = "</｜DSML｜ calls>"
_V41_ORPHAN_CLOSERS = "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" + _V41_CLOSE
_V41_START, _V41_END, _V41_VALUE = CALLS["deepseek-v4.1"]
_V41_WRAPPED = _V41_START + _V41_VALUE + _V41_END
_V41_ORPHAN = _V41_WRAPPED.removeprefix(_V41_OPEN)
_V41_EXPECTED = {"code": CODE, "line": 7}
_V41_CODE_SAMPLE = (
    "DSML example: `" + _V41_CLOSE + "`\n```xml\n" + _V41_ORPHAN + "\n```"
)
_V41_PARTIAL_CODE_SAMPLE = (
    "```xml\n" + _V41_CLOSE + "\n" + _V41_ORPHAN.removesuffix(_V41_END)
)
_V41_FENCED_EXAMPLE = '```python\nfence = "```"\n' + _V41_ORPHAN + "\n   ```` \t\n"
_V41_EXAMPLE_INVOKE = (
    '<｜DSML｜ invoke name="write">'
    '<｜DSML｜ parameter name="code" string="true">example</｜DSML｜ parameter>'
    "</｜DSML｜ invoke>"
)
_V41_INDENTED_EXAMPLE = "Here is an example:\n\n    " + _V41_EXAMPLE_INVOKE
_V41_TAB_INDENTED_EXAMPLE = "Here is an example:\n\n \t" + _V41_EXAMPLE_INVOKE
_V41_INDENTED_BACKTICK = 'Here is an example:\n\n    fence = "`"\n    '
_V41_LITERAL_INVOKE = '<｜DSML｜ invoke name="write"></｜DSML｜ invoke>'
_V41_LITERAL_CLOSER = "before </｜DSML｜ calls> after"
_V41_LINE_INVOKE = (
    '<｜DSML｜ invoke name="write">\n'
    '<｜DSML｜ parameter name="code" string="true">x</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>"
)
_V41_STRAY_BACKTICK = "Use ` to quote.\n \t\n"
_V41_MULTILINE_CODE_SPAN = "Use `this example:\n" + _V41_EXAMPLE_INVOKE + "`."


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("complete", [False, True])
async def test_deepseek_coalesced_text_and_tool_head(mode, complete):
    model = ChatModelMixin()
    model.model_uid = "fixture"
    model.reasoning_parser = ReasoningParser(True, "<think>", "</think>")
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    # One engine update spans the end of reasoning, whitespace and either
    # the first argument fragment or the entire call.
    parts = [_V41_WRAPPED] if complete else [_V41_START + CODE[:3], CODE[3:] + _V41_END]
    parts[0] = "<think>plan</think>\n\n" + parts[0]
    raw = [
        generate_completion_chunk(text, None, "test", "fixture", 7, 8, 15)
        for text in parts
    ]
    raw.append(generate_completion_chunk("", "stop", "test", "fixture", 7, 8, 15))
    raw.append(
        generate_completion_chunk(
            "", None, "test", "fixture", 7, 8, 15, has_choice=False
        )
    )

    if mode == "async":

        async def source():
            for chunk in raw:
                yield chunk

        chunks = [
            c
            async for c in model._async_to_tool_completion_chunks(source(), tools=TOOLS)
        ]
    else:
        chunks = list(model._to_tool_completion_chunks(iter(raw), tools=TOOLS))

    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == raw[-1]["usage"]
    choices = [chunk["choices"][0] for chunk in chunks[:-1]]
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["tool_calls"]
    events = [choice["delta"] for choice in choices]
    assert events[0]["reasoning_content"] == "plan"
    assert events[1]["content"] == "\n\n"
    assert not any(d.get("content") and d.get("tool_calls") for d in events)
    calls = [call for d in events for call in d.get("tool_calls", [])]
    assert calls[0]["id"] and calls[0]["function"]["name"] == "write"
    assert all("id" not in c and "name" not in c["function"] for c in calls[1:])
    assert {c["index"] for c in calls} == {0}
    if not complete:
        assert "404" in calls[0]["function"]["arguments"]
        assert len(calls) > 1
    assert (
        json.loads("".join(c["function"]["arguments"] for c in calls)) == _V41_EXPECTED
    )


@pytest.mark.parametrize(
    "finish,expected", [("length", "length"), ("stop", "tool_calls")]
)
def test_deepseek_interleaved_text_and_calls_keep_order_and_terminal_fields(
    finish, expected
):
    model = ChatModelMixin()
    model.model_uid = "fixture"
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    text = _V41_WRAPPED + " between " + _V41_WRAPPED + " tail"
    raw = generate_completion_chunk(
        text, finish, "test", "fixture", 7, 8, 15, stop_sequence="end"
    )
    raw["choices"][0]["logprobs"] = {"tokens": ["end"], "token_logprobs": [-0.5]}
    chunks = list(model._to_tool_completion_chunks(iter([raw]), tools=TOOLS))
    choices = [c["choices"][0] for c in chunks]
    assert [
        d["content"] or [call["index"] for call in d["tool_calls"]]
        for d in (choice["delta"] for choice in choices)
    ] == [[0], " between ", [1], " tail"]
    assert len({c["id"] for c in chunks}) == 1
    assert [c["finish_reason"] for c in choices] == [None, None, None, expected]
    assert all("stop_sequence" not in c for c in choices[:-1])
    assert choices[-1]["stop_sequence"] == "end"
    assert all(c["logprobs"] is None for c in choices[:-1])
    assert choices[-1]["logprobs"]["content"][0]["token"] == "end"
    assert all(c.get("usage") is None for c in chunks[:-1])
    assert chunks[-1]["usage"] == (raw["usage"] if finish == "length" else None)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("finish", [None, "length", "stop"])
async def test_coalesced_tool_call_preserves_initial_and_continuous_usage(
    mode, continuous, finish
):
    model = ChatModelMixin()
    model.model_uid = "fixture"
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    raw = generate_completion_chunk(
        "text " + _V41_WRAPPED, finish, "test", "fixture", 7, 8, 15
    )
    raw["usage"]["prompt_tokens_details"] = {"cached_tokens": 5}
    ctx = with_continuous_usage({"_anthropic_request": not continuous}, continuous)

    async def source():
        yield raw

    token = chat_context_var.set(ctx)
    try:
        if mode == "async":
            text, call = [
                c
                async for c in model._async_to_tool_completion_chunks(
                    source(), ctx, TOOLS
                )
            ]
        else:
            text, call = model._to_tool_completion_chunks(iter([raw]), ctx, TOOLS)
    finally:
        chat_context_var.reset(token)
    assert text["usage"] == raw["usage"]
    assert call["choices"][0]["finish_reason"] == (
        "tool_calls" if finish == "stop" else finish
    )
    assert call.get("usage") == (
        raw["usage"] if continuous or finish == "length" else None
    )


@pytest.mark.parametrize("continuous", [False, True])
def test_buffered_tool_head_preserves_latest_continuous_usage(continuous):
    model = ChatModelMixin()
    model.model_uid = "fixture"
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    # The parser holds the partial opening tag until the second update.
    raw = [
        generate_completion_chunk(_V41_WRAPPED[:3], None, "test", "fixture", 7, 8, 15),
        generate_completion_chunk(
            _V41_WRAPPED[3:], "stop", "test", "fixture", 7, 9, 16
        ),
        generate_completion_chunk(
            "", None, "test", "fixture", 7, 9, 16, has_choice=False
        ),
    ]
    ctx = with_continuous_usage({"_anthropic_request": True}, continuous)
    token = chat_context_var.set(ctx)
    try:
        call, tail = model._to_tool_completion_chunks(iter(raw), ctx, TOOLS)
    finally:
        chat_context_var.reset(token)
    assert call["choices"][0]["finish_reason"] == "tool_calls"
    assert tail["choices"] == [] and tail["usage"] == raw[-1]["usage"]
    assert call["usage"] == (tail["usage"] if continuous else raw[0]["usage"])


@pytest.mark.parametrize(
    ("text", "expected_content", "expected_calls"),
    [
        ("No changes.\n" + _V41_ORPHAN_CLOSERS + "\n\n", "No changes.\n", []),
        (_V41_ORPHAN_CLOSERS.replace("\n", ""), "", []),
        ("Before." + _V41_CLOSE + "\n\nAfter.", "Before.\n\nAfter.", []),
        pytest.param(
            _V41_LINE_INVOKE + "\n" + _V41_CLOSE,
            "",
            [{"code": "x"}],
            id="newline-formatted-orphan",
        ),
        pytest.param(
            _V41_LINE_INVOKE + "\n" + _V41_LINE_INVOKE + "\n" + _V41_CLOSE,
            "",
            [{"code": "x"}, {"code": "x"}],
            id="successive-newline-formatted-orphans",
        ),
        pytest.param(
            _V41_LINE_INVOKE + "\n\nNext paragraph.",
            "\n\nNext paragraph.",
            [{"code": "x"}],
            id="prose-whitespace-after-orphan",
        ),
        pytest.param(
            _V41_LINE_INVOKE
            + "\n\n"
            + _V41_LINE_INVOKE.replace('name="write"', 'name="unknown"'),
            "\n\n" + _V41_LINE_INVOKE.replace('name="write"', 'name="unknown"'),
            [{"code": "x"}],
            id="preserves-whitespace-before-rejected-invoke",
        ),
        pytest.param(
            _V41_LINE_INVOKE.replace('name="code"', 'name="code>fragment"'),
            "",
            [{"code>fragment": "x"}],
            id="quoted-angle-bracket-in-header",
        ),
        pytest.param(
            _V41_STRAY_BACKTICK + _V41_ORPHAN_CLOSERS + _V41_ORPHAN,
            _V41_STRAY_BACKTICK,
            [_V41_EXPECTED],
            id="unmatched-backtick-ends-at-paragraph",
        ),
        (_V41_MULTILINE_CODE_SPAN, _V41_MULTILINE_CODE_SPAN, []),
        ("Checking.\n" + _V41_ORPHAN + " Done.", "Checking.\n Done.", [_V41_EXPECTED]),
        (_V41_ORPHAN.removesuffix(_V41_CLOSE), "", [_V41_EXPECTED]),
        (
            _V41_ORPHAN.replace(CODE, "a single `"),
            "",
            [{"code": "a single `", "line": 7}],
        ),
        (
            _V41_WRAPPED + "Next.\n" + _V41_ORPHAN + _V41_WRAPPED,
            "Next.\n",
            [_V41_EXPECTED] * 3,
        ),
        (
            _V41_ORPHAN.replace('name="write"', 'name="unknown"'),
            _V41_ORPHAN.replace('name="write"', 'name="unknown"').removesuffix(
                _V41_CLOSE
            ),
            [],
        ),
        (
            _V41_ORPHAN.replace(">7</", ">bad JSON</"),
            _V41_ORPHAN.replace(">7</", ">bad JSON</").removesuffix(_V41_CLOSE),
            [],
        ),
        (_V41_CODE_SAMPLE, _V41_CODE_SAMPLE, []),
        (_V41_PARTIAL_CODE_SAMPLE, _V41_PARTIAL_CODE_SAMPLE, []),
        pytest.param(
            _V41_INDENTED_EXAMPLE,
            _V41_INDENTED_EXAMPLE,
            [],
            id="four-space-indented-example",
        ),
        pytest.param(
            _V41_TAB_INDENTED_EXAMPLE,
            _V41_TAB_INDENTED_EXAMPLE,
            [],
            id="tab-indented-example",
        ),
        pytest.param(
            _V41_INDENTED_BACKTICK + _V41_EXAMPLE_INVOKE + "\n\n" + _V41_ORPHAN,
            _V41_INDENTED_BACKTICK + _V41_EXAMPLE_INVOKE + "\n\n",
            [_V41_EXPECTED],
            id="real-invoke-after-indented-code",
        ),
        pytest.param(
            _V41_FENCED_EXAMPLE,
            _V41_FENCED_EXAMPLE,
            [],
            id="inline-backticks-in-fence",
        ),
        pytest.param(
            _V41_FENCED_EXAMPLE + _V41_ORPHAN,
            _V41_FENCED_EXAMPLE,
            [_V41_EXPECTED],
            id="real-invoke-after-fence",
        ),
        pytest.param(
            "```xml\n" + _V41_WRAPPED + "\n" + _V41_ORPHAN + "\n```",
            "```xml\n\n" + _V41_ORPHAN + "\n```",
            [_V41_EXPECTED],
            id="canonical-block-inside-fence-keeps-orphan-literal",
        ),
        pytest.param(
            _V41_ORPHAN.replace(CODE, _V41_LITERAL_INVOKE) + _V41_ORPHAN,
            "",
            [{"code": _V41_LITERAL_INVOKE, "line": 7}, _V41_EXPECTED],
            id="literal-invoke-inside-parameter",
        ),
        pytest.param(
            _V41_ORPHAN.replace(CODE, _V41_LITERAL_CLOSER),
            "",
            [{"code": _V41_LITERAL_CLOSER, "line": 7}],
            id="literal-wrapper-closer-inside-parameter",
        ),
        pytest.param(
            _V41_START.removeprefix(_V41_OPEN) + _V41_LITERAL_INVOKE,
            _V41_START.removeprefix(_V41_OPEN) + _V41_LITERAL_INVOKE,
            [],
            id="literal-invoke-inside-unclosed-parameter",
        ),
        (_V41_ORPHAN.removesuffix(_V41_END), _V41_ORPHAN.removesuffix(_V41_END), []),
        (
            _V41_ORPHAN.removesuffix(_V41_END) + _V41_WRAPPED,
            _V41_ORPHAN.removesuffix(_V41_END),
            [_V41_EXPECTED],
        ),
    ],
)
def test_deepseek_v41_recovers_orphan_dsml(text, expected_content, expected_calls):
    _assert_deepseek_v41_response(text, expected_content, expected_calls)


def _assert_deepseek_v41_response(
    text, expected_content, expected_calls, *, tools=TOOLS
):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    model.reasoning_parser = None
    completion = {
        "choices": [{"text": text, "finish_reason": "stop"}],
    }
    choice = model._post_process_completion(None, "fixture", completion, tools=tools)[
        "choices"
    ][0]
    finish_reason = "tool_calls" if expected_calls else "stop"
    assert choice["finish_reason"] == finish_reason
    assert choice["message"]["content"] == expected_content
    assert [
        json.loads(call["function"]["arguments"])
        for call in choice["message"]["tool_calls"]
    ] == expected_calls

    for size in (1, 13, len(text)):
        history, state, calls, contents = [""], {}, {}, []
        for offset in range(0, len(text) + size, size):
            part = text[offset : offset + size]
            chunk = feed(
                model, part, history, state, None if part else "stop", tools=tools
            )
            if chunk:
                contents.append(chunk["choices"][0]["delta"]["content"])
            for call in deltas(chunk):
                calls.setdefault(call["index"], []).append(
                    call["function"]["arguments"]
                )
        assert chunk["choices"][0]["finish_reason"] == finish_reason
        assert "".join(contents) == expected_content
        assert [json.loads("".join(args)) for args in calls.values()] == expected_calls


@pytest.mark.parametrize(
    "scenario",
    ("duplicate", "between", "trailing", "nan", "infinity", "unknown-type"),
)
def test_deepseek_v41_rejects_invalid_orphan_arguments(scenario):
    parameter = '<｜DSML｜ parameter name="code" string="true">x</｜DSML｜ parameter>'
    body = {
        "duplicate": parameter * 2,
        "between": parameter
        + "stray"
        + parameter.replace('name="code"', 'name="line"'),
        "trailing": parameter + "stray",
        "nan": parameter.replace('"true">x', '"false">NaN'),
        "infinity": parameter.replace('"true">x', '"false">Infinity'),
        "unknown-type": parameter.replace('string="true"', 'string="maybe"'),
    }[scenario]
    text = '<｜DSML｜ invoke name="write">' + body + "</｜DSML｜ invoke>"
    _assert_deepseek_v41_response(text, text, [])


def test_deepseek_v41_keeps_orphan_when_parameter_decoding_exhausts_recursion(
    monkeypatch,
):
    def exceeds_recursion_limit(self, body, *, strict=False):
        assert strict
        raise RecursionError

    monkeypatch.setattr(
        TOOL_PARSERS["deepseek-v4.1"], "_parse_parameters", exceeds_recursion_limit
    )
    _assert_deepseek_v41_response(_V41_LINE_INVOKE, _V41_LINE_INVOKE, [])


def test_deepseek_v41_keeps_orphan_dsml_when_tools_are_unset():
    text = _V41_LINE_INVOKE + "\n" + _V41_ORPHAN_CLOSERS
    _assert_deepseek_v41_response(text, text, [], tools=None)


def test_deepseek_v41_unterminated_parameter_header_resumes_near_delta(monkeypatch):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    scan = parser._scan_parameter_header
    scan_lengths = []

    def measure(text, state, position, end):
        scan_lengths.append(end - position)
        return scan(text, state, position, end)

    monkeypatch.setattr(parser, "_scan_parameter_header", measure)
    history, state = [""], {}
    prefix = '<｜DSML｜ invoke name="write"><｜DSML｜ parameter name="'
    assert feed(model, prefix, history, state) is None
    value = "0123456789abcdef"
    for _ in range(1024):
        assert feed(model, value, history, state) is None
    final = feed(model, "", history, state, "stop")
    assert not deltas(final)
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["choices"][0]["delta"]["content"] == prefix + value * 1024
    assert len(scan_lengths) >= 1024
    assert max(scan_lengths) <= len(value)


def test_deepseek_v41_long_orphan_parameter_resumes_near_delta(monkeypatch):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    search = parser._find_invoke_boundary
    scan_lengths = []

    def measure(text, state, end):
        if state.in_parameter:
            scan_lengths.append(end - state.invoke_scan)
        return search(text, state, end)

    monkeypatch.setattr(parser, "_find_invoke_boundary", measure)
    history, state = [""], {}
    prefix = _V41_START.removeprefix(_V41_OPEN)
    assert not deltas(feed(model, prefix, history, state))
    value = "0123456789abcdef"
    for _ in range(1024):
        assert not deltas(feed(model, value, history, state))
    (call,) = deltas(feed(model, _V41_END, history, state))
    assert json.loads(call["function"]["arguments"]) == {
        "code": value * 1024,
        "line": 7,
    }
    assert len(scan_lengths) == 1025
    overlap = len("</｜DSML｜ parameter>") - 1
    assert max(scan_lengths) <= max(len(value), len(_V41_END)) + overlap


@pytest.mark.parametrize(
    ("parser_name", "wrapper_start", "wrapper_end"),
    [
        ("deepseek-v4.1", "<｜DSML｜ calls>", "</｜DSML｜ calls>"),
        ("deepseek-r1", "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
        ("minimax", "<minimax:tool_call>", "</minimax:tool_call>"),
        ("minimax_m3", "<minimax:tool_call>", "</minimax:tool_call>"),
        ("seed-oss", "<seed:tool_call>", "</seed:tool_call>"),
    ],
)
def test_multiple_invokes_in_one_wrapper(parser_name, wrapper_start, wrapper_end):
    opening, closing, value = CALLS[parser_name]
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state, calls = [""], {}, {}
    parts = [
        opening + value,
        closing.removesuffix(wrapper_end),
        opening.removeprefix(wrapper_start) + value,
        closing,
    ]
    for i, part in enumerate(parts):
        events = deltas(feed(model, part, history, state))
        if i in (0, 2) and parser_name != "minimax_m3":
            assert "404" in events[-1]["function"]["arguments"]
            assert events[-1]["index"] == i // 2
        for event in events:
            arguments = calls.setdefault(event["index"], [])
            arguments.append(event["function"]["arguments"])
    assert list(calls) == [0, 1]
    assert [json.loads("".join(parts)) for parts in calls.values()] == [
        {"code": CODE, "line": 7},
        {"code": CODE, "line": 7},
    ]


@pytest.mark.parametrize(
    ("parser_name", "opening", "value", "closing", "expected"),
    [
        (
            "minicpm5",
            '<function name="write"><param name="code"><![CDATA[',
            "  literal </param> ",
            "]]></param></function>",
            "  literal </param> ",
        ),
        (
            "minimax_m3",
            '<minimax:tool_call><invoke name="write"><code>',
            "left &amp; right",
            "</code></invoke></minimax:tool_call>",
            "left & right",
        ),
    ],
)
def test_native_string_wrappers(parser_name, opening, value, closing, expected):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state, fragments = [""], {}, []
    for char in opening + value:
        fragments.extend(deltas(feed(model, char, history, state)))
    assert bool(fragments) == (parser_name == "minicpm5")
    fragments.extend(deltas(feed(model, closing, history, state)))
    assert json.loads("".join(call["function"]["arguments"] for call in fragments)) == {
        "code": expected
    }


def test_glm4_native_payload_and_plain_text():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["glm4"]()
    history, state = [""], {}
    assert (
        feed(model, "hello ", history, state)["choices"][0]["delta"]["content"]
        == "hello "
    )
    assert (
        feed(model, "world", history, state)["choices"][0]["delta"]["content"]
        == "world"
    )
    native = {
        "id": "fixture",
        "name": "write",
        "arguments": '{"code": "404"}',
        "choices": [{"index": 0}],
    }
    (call,) = deltas(
        model._post_process_completion_chunk(
            None,
            "fixture",
            native,
            previous_texts=history,
            tool_call_state=state,
            tools=TOOLS,
        )
    )
    assert json.loads(call["function"]["arguments"]) == {"code": "404"}


def test_deepseek_streams_calls_from_separate_wrappers():
    opening, closing, value = CALLS["deepseek-v4.1"]
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v4.1"]()
    history, state = [""], {}
    for index in range(2):
        (first,) = deltas(feed(model, opening + value, history, state))
        (last,) = deltas(feed(model, closing, history, state))
        assert first["index"] == last["index"] == index
        assert json.loads(
            first["function"]["arguments"] + last["function"]["arguments"]
        ) == {"code": CODE, "line": 7}


def test_llama_releases_an_ordinary_json_object_at_finish():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["llama3"]()
    history, state = [""], {}
    text = '{"city":{"name":"Paris"}}'
    for char in text:
        assert feed(model, char, history, state) is None
    chunk = feed(model, "", history, state, "stop")
    assert chunk["choices"][0]["delta"]["content"] == text
    assert not deltas(chunk)


def test_gemma_streams_string_after_nested_parameter():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["gemma"]()
    history, state = [""], {}
    opening = '<|tool_call>call:write{options:{line:7},code:<|"|>'
    (first,) = deltas(feed(model, opening + CODE, history, state))
    assert "404" in first["function"]["arguments"]
    (last,) = deltas(feed(model, '<|"|>}<tool_call|>', history, state))
    assert json.loads(
        first["function"]["arguments"] + last["function"]["arguments"]
    ) == {"options": {"line": 7}, "code": CODE}


@pytest.mark.parametrize("parts", [("a\n", "b\t"), ("a", "\nb\t")])
def test_qwen_literal_control_characters_are_escaped(parts):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["qwen"]()
    history, state = [""], {}
    prefix = '<tool_call>{"name":"write","arguments":{"code":"'
    (early,) = deltas(feed(model, prefix + parts[0], history, state))
    (final,) = deltas(feed(model, parts[1] + '"}}</tool_call>', history, state))
    assert json.loads(
        early["function"]["arguments"] + final["function"]["arguments"]
    ) == {"code": "".join(parts)}
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "tool_calls"
    )


@pytest.mark.parametrize("parser_name", ["qwen", "deepseek-v3"])
def test_wrong_argument_key_does_not_start_a_tool_call(parser_name):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    opening, closing, value = CALLS[parser_name]
    opening = (
        opening.replace('"arguments"', '"parameters"')
        if parser_name == "qwen"
        else opening.replace('"parameters"', '"arguments"')
    )
    assert not deltas(feed(model, opening + value, history, state))
    assert not deltas(feed(model, closing, history, state))
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"] == "stop"
    )


@pytest.mark.parametrize("suffix_in_same_chunk", [False, True])
def test_llama_python_literal_and_text_after_call(suffix_in_same_chunk):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["llama3"]()
    history, state = [""], {}
    suffix = "\nDone."
    first = '{"name":"write","parameters":{"enabled":True,"line":None'
    assert not deltas(feed(model, first, history, state))
    chunk = feed(model, "}}" + (suffix if suffix_in_same_chunk else ""), history, state)
    (call,) = deltas(chunk)
    assert call["index"] == 0
    assert json.loads(call["function"]["arguments"]) == {"enabled": True, "line": None}
    if not suffix_in_same_chunk:
        chunk = feed(model, suffix, history, state)
        assert not deltas(chunk)
    assert chunk["choices"][0]["delta"]["content"] == suffix
    final = feed(model, "", history, state, "stop")
    assert final["choices"][0]["finish_reason"] == "tool_calls"
    assert not deltas(final)


@pytest.mark.parametrize(
    ("parser_name", "tail"),
    [
        ("gemma", "<"),
        ("gemma", "<|"),
        ("deepseek-r1", "<"),
        ("deepseek-v4.1", "<"),
        ("deepseek-v4.1", "<｜DSML｜"),
        ("deepseek-v3", chr(96)),
        ("deepseek-v3", chr(96) * 3),
        ("deepseek-v3", chr(96) * 3 + "j"),
    ],
)
@pytest.mark.parametrize("after_call", [False, True])
def test_partial_opening_marker_is_flushed_at_finish(parser_name, tail, after_call):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    if after_call:
        opening, closing, value = CALLS[parser_name]
        assert deltas(feed(model, opening + value + closing, history, state))
    text = feed(model, "text" + tail, history, state)
    assert text["choices"][0]["delta"]["content"] == "text"
    final = feed(model, "", history, state, "stop")
    assert final["choices"][0]["delta"]["content"] == tail


def test_malformed_deepseek_call_cannot_consume_later_call():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v3.1"]()
    history, state = [""], {}
    opening, closing, value = CALLS["deepseek-v3.1"]
    (bad,) = deltas(feed(model, opening + value, history, state))
    assert bad["index"] == 0
    close = "<｜tool▁call▁end｜>"
    malformed = ",}" + close
    second = opening.removeprefix("<｜tool▁calls▁begin｜>") + value + closing
    (good,) = deltas(feed(model, malformed + second, history, state))
    assert good["index"] == 1 and good["id"] != bad["id"]
    assert json.loads(good["function"]["arguments"]) == {"code": CODE, "line": 7}
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "length"
    )


@pytest.mark.parametrize("raw", ["hello <b>world</b>", "if a<b"])
def test_minimax_m3_literal_angle_bracket_agrees_with_nonstream(raw):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["minimax_m3"]()
    history, state = [""], {}
    opening = '<minimax:tool_call><invoke name="write"><code>'
    closing = "</code></invoke></minimax:tool_call>"
    assert not deltas(feed(model, opening + raw.split("<", 1)[0], history, state))
    ((_, expected_name, expected_args),) = model.tool_parser.extract_tool_calls(
        opening + raw + closing
    )
    (call,) = deltas(feed(model, "<" + raw.split("<", 1)[1] + closing, history, state))
    assert call["function"]["name"] == expected_name
    assert json.loads(call["function"]["arguments"]) == expected_args


@pytest.mark.parametrize("parser_name", ["minimax", "minimax_m3", "seed-oss"])
def test_typed_first_invoke_wins_when_parallel_tool_calls_disabled(parser_name):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    opening, closing, value = CALLS[parser_name]
    invoke = (
        "<function=write><parameter=line>1</parameter></function>"
        if parser_name == "seed-oss"
        else '<invoke name="write"><parameter name="line">1</parameter></invoke>'
    )
    pos = opening.index(">") + 1
    parts = [opening[:pos] + invoke + opening[pos:] + value, closing]
    first, last = [feed(model, piece, history, state) for piece in parts]
    assert not deltas(first)
    (filtered,) = single_tool_chunks(chunk for chunk in (last,))
    (call,) = deltas(filtered)
    assert call["index"] == 0
    assert json.loads(call["function"]["arguments"]) == {"line": 1}


def test_r1_preserves_invalid_call_content_next_to_valid_call():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-r1"]()
    history, state = [""], {}
    opening, closing, value = CALLS["deepseek-r1"]
    wrapper = "<｜tool▁calls▁begin｜>"
    wrapper_end = "<｜tool▁calls▁end｜>"
    malformed = opening + value + ",}\n" + chr(96) * 3 + "<｜tool▁call▁end｜>"
    valid = opening.removeprefix(wrapper) + value + closing
    chunk = feed(model, malformed + valid, history, state)
    (call,) = deltas(chunk)
    assert json.loads(call["function"]["arguments"]) == {"code": CODE, "line": 7}
    assert chunk["choices"][0]["delta"]["content"] == '{"code":' + value + ",}"
    assert wrapper_end in valid


def test_deepseek_v3_deduplicates_by_values_not_only_keys():
    parser = TOOL_PARSERS["deepseek-v3"]()
    opening, closing, _ = CALLS["deepseek-v3"]
    first = opening + '"a"' + closing
    second = opening + '"b"' + closing
    events = parser.extract_tool_calls("\n".join((first, second, first)))
    assert [args["code"] for _, name, args in events if name] == ["a", "b"]


@pytest.mark.parametrize("parser_name", ["deepseek-v3", "deepseek-v3.1"])
def test_closed_rejected_frame_does_not_absorb_following_calls(parser_name):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    opening, closing, value = CALLS[parser_name]
    prefix = opening + '"partial'
    (first,) = deltas(feed(model, prefix, history, state))
    assert first["index"] == 0
    if parser_name == "deepseek-v3":
        # The unescaped newline leaves the string invalid. The fence closes
        # the rejected block and must be preserved as ordinary text.
        end = "\n" + chr(96) * 3
        rejected = feed(model, end, history, state)
        assert rejected["choices"][0]["delta"]["content"] == prefix + end
        assert not deltas(rejected)
    else:
        # The string is still open, so the call end tokens may belong to its
        # value and cannot close the call yet. They are kept as part of that
        # value (nothing leaks as content) and the call is rejected once the
        # next call starts.
        ambiguous = "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        held = feed(model, ambiguous, history, state)
        assert not held["choices"][0]["delta"]["content"]
        (held_call,) = deltas(held)
        assert held_call["index"] == 0
        assert held_call["function"]["arguments"] == ambiguous

    (later,) = deltas(feed(model, opening + value, history, state))
    assert later["index"] == 1
    assert later["id"] != first["id"]
    (done,) = deltas(feed(model, closing, history, state))
    assert done["index"] == 1
    assert json.loads(
        later["function"]["arguments"] + done["function"]["arguments"]
    ) == {
        "code": CODE,
        "line": 7,
    }
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "length"
    )


def test_failed_minimax_reconciliation_preserves_the_next_reader():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["minimax"]()
    history, state = [""], {}
    a = '<minimax:tool_call><invoke name="write"><parameter name="code">first'
    duplicate = '</parameter><parameter name="code">rewritten</parameter></invoke>'
    b = '<invoke name="write"><parameter name="code">other'
    first = deltas(feed(model, a, history, state))
    second = deltas(feed(model, duplicate + b, history, state))
    final = deltas(
        feed(model, "</parameter></invoke></minimax:tool_call>", history, state)
    )
    assert [call["index"] for call in first] == [0]
    assert [call["index"] for call in second] == [1]
    assert [call["index"] for call in final] == [2, 1]
    assert json.loads(final[0]["function"]["arguments"]) == {"code": "rewritten"}
    assert json.loads(
        second[0]["function"]["arguments"] + final[1]["function"]["arguments"]
    ) == {"code": "other"}
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "length"
    )


def test_deepseek_v3_preserves_markdown_and_ignores_fences_in_arguments():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v3"]()
    history, state = [""], {}
    fence = chr(96) * 3
    markdown = "Here:\n" + fence + 'json\n{"a":1}\n' + fence + "\n"
    opening, closing, _ = CALLS["deepseek-v3"]
    code = fence + "\ncode\n" + fence
    content, calls = [], []
    for char in markdown + opening + json.dumps(code) + closing:
        chunk = feed(model, char, history, state)
        if chunk:
            content.append(chunk["choices"][0]["delta"]["content"])
            calls.extend(deltas(chunk))
    assert "".join(content) == markdown
    assert json.loads("".join(call["function"]["arguments"] for call in calls)) == {
        "code": code,
        "line": 7,
    }


def test_deepseek_v3_stream_deduplicates_identical_calls_only():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v3"]()
    history, state = [""], {}
    opening, closing, _ = CALLS["deepseek-v3"]
    calls = []
    for code in ("a", "a", "b"):
        calls.extend(deltas(feed(model, opening + json.dumps(code), history, state)))
        calls.extend(deltas(feed(model, closing, history, state)))
    assert [call["index"] for call in calls if "id" in call] == [0, 1]
    assert [
        json.loads(
            "".join(
                call["function"]["arguments"] for call in calls if call["index"] == i
            )
        )["code"]
        for i in range(2)
    ] == ["a", "b"]
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "tool_calls"
    )


def test_kimi_whitespace_in_tag_boundaries_still_streams_arguments():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["kimi-k3"]()
    history, state = [""], {}
    wrapper = "<|open|> tools <|sep|>\n"
    opening = '<|open|> call tool="write" <|sep|>\n<|open|> argument key="code" <|sep|>'
    closing = "<|close|> argument <|sep|>\n<|close|> call <|sep|>"
    for index, value in enumerate(("first", "second")):
        prefix = wrapper if index == 0 else "\n"
        (partial,) = deltas(feed(model, prefix + opening + value, history, state))
        assert value in partial["function"]["arguments"]
        assert partial["index"] == index
        (complete,) = deltas(feed(model, closing, history, state))
        assert json.loads(
            partial["function"]["arguments"] + complete["function"]["arguments"]
        ) == {"code": value}


@pytest.mark.parametrize("special", ["\u2028", "\x0b", "\r"])
def test_llama_python_literal_preserves_tokenizer_line_offsets(special):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["llama3"]()
    history, state = [""], {}
    first = "{'name': 'write', 'parameters': {'code': '''a" + special + "\nb''',"
    assert not deltas(feed(model, first, history, state))
    (call,) = deltas(feed(model, "'line': 7}}", history, state))
    assert json.loads(call["function"]["arguments"]) == {
        "code": ("a" + special + "\nb").replace("\r\n", "\n"),
        "line": 7,
    }


def test_llama_malformed_python_literal_falls_back_to_text():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["llama3"]()
    history, state = [""], {}
    invalid = "{{1}: 2}"
    assert not deltas(feed(model, invalid, history, state))
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["delta"]["content"]
        == invalid
    )


def test_llama_only_checks_for_completion_on_new_braces(monkeypatch):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["llama3"]()
    calls = []
    parse = parser._leading_call

    def count(text):
        calls.append(text)
        return parse(text)

    monkeypatch.setattr(parser, "_leading_call", count)
    history, state = [""], {}
    first = '{"name":"write","parameters":{"nested":{},"code":"'
    assert not deltas(feed(model, first, history, state))
    for _ in range(100):
        assert not deltas(feed(model, "x", history, state))
    assert deltas(feed(model, '"}}', history, state))
    for _ in range(10):
        assert not deltas(feed(model, " suffix", history, state))
    assert len(calls) == 2


def test_rejected_fence_does_not_match_identical_valid_sibling():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v3"]()
    history, state = [""], {}
    opening, closing, value = CALLS["deepseek-v3"]
    prefix = opening + value
    (partial,) = deltas(feed(model, prefix, history, state))
    broken = ',"line":7}} trailing junk\n' + chr(96) * 3
    chunk = feed(model, broken + opening + value + closing, history, state)
    (valid,) = deltas(chunk)
    assert valid["index"] == 1 and valid["id"] != partial["id"]
    assert json.loads(valid["function"]["arguments"]) == {"code": CODE, "line": 7}
    assert chunk["choices"][0]["delta"]["content"] == prefix + broken
    assert (
        feed(model, "", history, state, "stop")["choices"][0]["finish_reason"]
        == "length"
    )


@pytest.mark.parametrize("size", (1, 17, 1000))
def test_v31_call_end_token_inside_a_string_argument_keeps_one_call(size):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["deepseek-v3.1"]()
    history, state = [""], {}
    code = 'print("<｜tool▁call▁end｜><｜tool▁calls▁end｜>")'
    arguments = json.dumps({"code": code, "line": 7}, ensure_ascii=False)
    text = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>write<｜tool▁sep｜>"
        + arguments
        + "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    )
    calls = []
    for offset in range(0, len(text), size):
        calls += deltas(feed(model, text[offset : offset + size], history, state))
    assert {call["index"] for call in calls} == {0}
    streamed = "".join(call["function"].get("arguments", "") for call in calls)
    assert json.loads(streamed) == {"code": code, "line": 7}
    last = feed(model, "", history, state, "stop")
    assert last["choices"][0]["finish_reason"] == "tool_calls"


# A literal call boundary inside a valid JSON string: the closing and opening
# markers of the call, written in a code argument
LITERAL_BOUNDARIES = {
    "deepseek-v3.1": (
        "escaped fixture <｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        "<｜tool▁call▁begin｜>example<｜tool▁sep｜> literal tail",
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>write<｜tool▁sep｜>{"code": ',
        "}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    ),
    **{
        f"{name}{'' if dsml else '-plain'}": (
            "escaped fixture "
            f"</{tag}parameter></{tag}invoke></{tag}{wrapper}>"
            f'<{tag}invoke name="example"> literal tail',
            f'<{tag}{wrapper}><{tag}invoke name="write">'
            f'<{tag}parameter name="code" string="false">',
            f"</{tag}parameter></{tag}invoke></{tag}{wrapper}>",
        )
        for name, wrapper in (
            ("deepseek-v3.2", "function_calls"),
            ("deepseek-v4", "tool_calls"),
        )
        for dsml in (True, False)
        for tag in ["｜DSML｜" if dsml else ""]
    },
}


@pytest.mark.parametrize("parser_name", LITERAL_BOUNDARIES)
@pytest.mark.parametrize("size", (1, 17, 1000))
def test_literal_call_boundary_inside_a_json_string_keeps_one_call(parser_name, size):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name.removesuffix("-plain")]()
    history, state = [""], {}
    value, opening, closing = LITERAL_BOUNDARIES[parser_name]
    text = "A " + opening + json.dumps(value, ensure_ascii=False) + closing + " B"
    calls, content = [], ""
    for offset in range(0, len(text), size):
        chunk = feed(model, text[offset : offset + size], history, state)
        calls += deltas(chunk)
        if chunk:
            content += chunk["choices"][0]["delta"].get("content") or ""
    last = feed(model, "", history, state, "stop")
    calls += deltas(last)
    content += last["choices"][0]["delta"].get("content") or ""
    assert content == "A  B"
    assert {call["index"] for call in calls} == {0}
    streamed = "".join(call["function"].get("arguments", "") for call in calls)
    assert json.loads(streamed) == {"code": value}
    assert last["choices"][0]["finish_reason"] == "tool_calls"


ODD_QUOTE_VALUES = ('27" monitor', '{"city": "unfinished}')


@pytest.mark.parametrize("parser_name", ["deepseek-v3.2", "deepseek-v4"])
@pytest.mark.parametrize("size", (1, 3, 8, 17, 1000))
@pytest.mark.parametrize("value", ODD_QUOTE_VALUES)
@pytest.mark.parametrize("string_first", (False, True))
def test_dsml_call_with_an_odd_quote_in_a_json_value_is_kept(
    parser_name, size, value, string_first
):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    wrapper = "function_calls" if parser_name == "deepseek-v3.2" else "tool_calls"
    broken = (
        f'<｜DSML｜parameter name="code" string="false">{value}</｜DSML｜parameter>'
    )
    note = '<｜DSML｜parameter name="path" string="true">hello</｜DSML｜parameter>'
    text = (
        f'<｜DSML｜{wrapper}><｜DSML｜invoke name="write">'
        + (note + broken if string_first else broken + note)
        + f"</｜DSML｜invoke></｜DSML｜{wrapper}>"
    )
    calls, content = [], ""
    for offset in range(0, len(text), size):
        chunk = feed(model, text[offset : offset + size], history, state)
        calls += deltas(chunk)
        if chunk:
            content += chunk["choices"][0]["delta"].get("content") or ""
    last = feed(model, "", history, state, "stop")
    calls += deltas(last)
    content += last["choices"][0]["delta"].get("content") or ""
    assert not content
    assert {call["index"] for call in calls} == {0}
    streamed = "".join(call["function"].get("arguments", "") for call in calls)
    assert json.loads(streamed) == {"code": value, "path": "hello"}
    assert last["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("parser_name", [("qwen"), ("kimi-k3")])
@pytest.mark.parametrize("size", [1, 7, 128])
def test_incremental_tool_history(parser_name, size):

    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS[parser_name]()
    opening, closing, value = CALLS[parser_name]
    plain = "hello " * 64
    streams = [([""], {}), ([""], {})]
    for history, state in streams:
        assert (
            feed(model, plain, history, state)["choices"][0]["delta"]["content"]
            == plain
        )
        assert history == [plain]
    text = opening + value + closing
    outputs = [[], []]
    for i in range(0, len(text), size):
        for j, (history, state) in enumerate(streams):
            part = text[i : i + size]
            outputs[j].extend(deltas(feed(model, part, history, state)))
    for calls in outputs:
        assert json.loads("".join(c["function"]["arguments"] for c in calls)) == {
            "code": CODE,
            "line": 7,
        }
        assert sum("id" in c for c in calls) == 1
    assert outputs[0][0]["id"] != outputs[1][0]["id"]


@pytest.mark.parametrize(
    "parser_name,scan",
    [
        ("qwen", "_scan_tool_calls"),
        ("kimi-k3", "_parse"),
    ],
)
def test_incremental_long_argument(parser_name, scan, monkeypatch):

    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    opening, closing, _ = CALLS[parser_name]
    quote = '"' if parser_name == "qwen" else ""
    calls = deltas(feed(model, opening + quote + "a", history, state))

    def unexpected_scan(*args):
        pytest.fail("reparsed the previous argument")

    with monkeypatch.context() as patch:
        patch.setattr(parser, scan, unexpected_scan)
        for _ in range(128):
            calls.extend(deltas(feed(model, "if (x > y) " * 6, history, state)))
    calls.extend(deltas(feed(model, quote + closing, history, state)))
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == {
        "code": "a" + "if (x > y) " * 768,
        "line": 7,
    }


@pytest.mark.parametrize("parser_name", ["qwen", "kimi-k3"])
@pytest.mark.parametrize("size", [1, 5, 32, 256])
def test_incremental_protocol_boundaries(parser_name, size, monkeypatch):
    from contextvars import ContextVar

    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS[parser_name]()
    opening, closing, value = CALLS[parser_name]
    if parser_name == "qwen":
        text = (
            "answer " * 20
            + "<tool_call><function=write><parameter=code>"
            + CODE
            + "</parameter><parameter=line>7</parameter></function></tool_call>"
            + opening
            + value
            + closing
            + " tail  "
        )
    else:
        text = (
            parser.response_open
            + "answer " * 20
            + parser.response_close
            + opening
            + value
            + closing
        )

    def collect():
        history, state, result = [""], {}, []
        parts = [text[i : i + size] for i in range(0, len(text), size)]
        for i, part in enumerate(parts + [""]):
            chunk = feed(
                model,
                part,
                history,
                state,
                "stop" if i == len(parts) else None,
            )
            if chunk:
                choice = chunk["choices"][0]
                for call in choice["delta"].get("tool_calls") or []:
                    call.pop("id", None)
                result.append(choice)
        return result

    incremental = collect()
    # Disable only parser-local progress, keeping the normal wire protocol.
    monkeypatch.setattr(
        type(parser).__module__ + ".request_tool_state_var",
        ContextVar("stateless_reference", default=None),
    )
    assert incremental == collect()


@pytest.mark.parametrize(
    "parser_name,scan", [("qwen", "_scan_tool_calls"), ("kimi-k3", "_parse")]
)
def test_incremental_text_after_boundary(parser_name, scan, monkeypatch):

    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS[parser_name]()
    history, state = [""], {}
    opening, closing, value = CALLS[parser_name]
    first = opening + value + closing if parser_name == "qwen" else parser.response_open
    feed(model, first, history, state)
    parts = ["a" * 19 + "<", "x > y ", " ", "tail"] * 64
    output = []
    with monkeypatch.context() as patch:
        patch.setattr(parser, scan, lambda *args: pytest.fail("rescanned settled text"))
        for part in parts:
            chunk = feed(model, part, history, state)
            if chunk:
                output.append(chunk["choices"][0]["delta"]["content"])
    assert "".join(output) == "".join(parts)


def test_kimi_reopened_response():
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["kimi-k3"]()
    history, state = [""], {}
    for tag in (parser.response_close, parser.response_open):
        feed(model, tag, history, state)
    assert (
        feed(model, "hello", history, state)["choices"][0]["delta"]["content"]
        == "hello"
    )


@pytest.mark.parametrize("prior", ["", "<parameter=path>abc</parameter>"])
def test_qwen_incremental_numeric_argument(monkeypatch, prior):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["qwen"]()
    history, state = [""], {}
    start = "<tool_call><function=write>" + prior + "<parameter=line>"
    calls = deltas(feed(model, start, history, state))
    with monkeypatch.context() as patch:
        patch.setattr(
            parser, "_scan_tool_calls", lambda *_: pytest.fail("rescanned number")
        )
        for _ in range(128):
            calls.extend(deltas(feed(model, "1", history, state)))
    for char in "</parameter></function></tool_call>":
        calls.extend(deltas(feed(model, char, history, state)))
    args = json.loads("".join(c["function"]["arguments"] for c in calls))
    assert args["line"] == int("1" * 128)
    if prior:
        assert args["path"] == "abc"


@pytest.mark.parametrize("size", [1, 37, 4096])
def test_kimi_incremental_siblings(monkeypatch, size):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["kimi-k3"]()
    history, state = [""], {}
    opening, closing, value = CALLS["kimi-k3"]
    feed(model, parser.tools_open, history, state)
    body = (
        opening[len(parser.tools_open) :] + value + closing[: -len(parser.tools_close)]
    )
    text = body * 24 + parser.tools_close
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(
            parser, "_parse", lambda *_: pytest.fail("rescanned previous calls")
        )
        for i in range(0, len(text), size):
            calls.extend(deltas(feed(model, text[i : i + size], history, state)))
    assert {c["index"] for c in calls} == set(range(24))
    for i in range(24):
        assert json.loads(
            "".join(c["function"]["arguments"] for c in calls if c["index"] == i)
        ) == {"code": CODE, "line": 7}


def test_kimi_stream_single_event_shape():
    from ..abstract_tool_parser import request_tool_state_var

    parser = TOOL_PARSERS["kimi-k3"]()
    opening, closing, value = CALLS["kimi-k3"]
    text = opening + value + closing
    token = request_tool_state_var.set({})
    try:
        assert parser.extract_tool_calls_streaming([""], text, text) == (
            None,
            "write",
            {"code": CODE, "line": 7},
            0,
        )
    finally:
        request_tool_state_var.reset(token)


def test_qwen_rejected_reader_does_not_consume_next_call():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["qwen"]()
    history, state = [""], {}
    calls = []
    for piece in (
        CALLS["qwen"][0] + "1",
        "</tool_call>",
        "<tool_call>",
        "<function=write>",
        "<parameter=code>ok</parameter></function></tool_call>",
    ):
        calls.extend(deltas(feed(model, piece, history, state)))
    assert [c["index"] for c in calls] == [0, 1]
    assert json.loads(calls[1]["function"]["arguments"]) == {"code": "ok"}


def test_qwen_bounded_sibling_scans(monkeypatch):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["qwen"]()
    history, state = [""], {}
    opening, closing, value = CALLS["qwen"]
    body = opening + value + closing
    scan = parser._scan_tool_calls
    sizes = []

    def record(text, final=False):
        sizes.append(len(text))
        return scan(text, final)

    monkeypatch.setattr(parser, "_scan_tool_calls", record)
    for i in range(64):
        calls = deltas(feed(model, body, history, state))
        assert [c["index"] for c in calls] == [i]
    assert max(sizes) <= 2 * len(body)


def test_kimi_many_fields(monkeypatch):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["kimi-k3"]()
    history, state = [""], {}
    advance = parser._advance_calls
    sizes = []

    def record(text, state, **kwargs):
        sizes.append(len(text) - state["kimi_cursor"])
        return advance(text, state, **kwargs)

    monkeypatch.setattr(parser, "_advance_calls", record)
    feed(model, parser.tools_open + '<|open|>call tool="write"<|sep|>', history, state)
    expected = {}
    for i in range(64):
        field = f'<|open|>argument key="a{i}" type="integer"<|sep|>{i}<|close|>argument<|sep|>'
        expected[f"a{i}"] = i
        feed(model, field, history, state)
    calls = []
    for piece in (
        '<|open|>argument key="code"<|sep|>ok',
        "<|close|>argument<|sep|><|close|> ca",
        "ll <|sep|>" + parser.tools_close,
    ):
        calls.extend(deltas(feed(model, piece, history, state)))
    assert sum(sizes) <= 2 * len(history[-1])
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == dict(
        expected, code="ok"
    )


@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("sibling", [True, False])
def test_qwen_rejected_finish(combined, sibling):
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["qwen"]()
    history, state = [""], {}
    opening, closing, value = CALLS["qwen"]
    feed(model, opening + "1", history, state)
    tail = "</tool_call>"
    if sibling:
        tail += opening + value + closing
    if not combined:
        feed(model, tail, history, state)
    final = feed(model, tail if combined else "", history, state, "stop")
    assert final["choices"][0]["finish_reason"] == "length"


def test_kimi_string_field_decode_budget(monkeypatch):
    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["kimi-k3"]()
    history, state = [""], {}
    decode = parser._decode_call
    sizes = []

    def record(attrs, body):
        sizes.append(len(body))
        return decode(attrs, body)

    monkeypatch.setattr(parser, "_decode_call", record)
    feed(model, parser.tools_open + '<|open|>call tool="write"<|sep|>', history, state)
    expected = {}
    calls = []
    for i in range(64):
        expected[f"a{i}"] = CODE if i % 5 else ""
        for piece in (
            f'<|open|>argument key="a{i}" type="string"<|sep|>',
            expected[f"a{i}"],
            "<|close|>argument<|sep|>",
        ):
            if piece:
                calls.extend(deltas(feed(model, piece, history, state)))
        if expected[f"a{i}"]:
            partial = "".join(c["function"]["arguments"] for c in calls)
            assert json.loads(partial + '"}') == expected
    calls.extend(
        deltas(feed(model, "<|close|>call<|sep|>" + parser.tools_close, history, state))
    )
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == expected
    assert sum(sizes) <= 2 * len(history[-1])


@pytest.mark.parametrize("tail", ["", "<|clown", "雪"])
def test_kimi_defer_empty_field_prefix(monkeypatch, tail):
    from .. import kimi_k3_tool_parser as kimi

    model = ChatModelMixin()
    parser = model.tool_parser = TOOL_PARSERS["kimi-k3"]()
    history, state = [""], {}
    feed(model, parser.tools_open + '<|open|>call tool="write"<|sep|>', history, state)
    expected = {}
    close = "<|close|>argument<|sep|>"
    with monkeypatch.context() as patch:
        patch.setattr(
            kimi, "ArgumentStart", lambda *a, **kw: pytest.fail("premature prefix")
        )
        for i in range(64):
            expected[f"a{i}"] = ""
            feed(model, f'<|open|>argument key="a{i}"<|sep|>', history, state)
            for part in ("<|cl", "ose|>", "argument", "<|sep|>"):
                feed(model, part, history, state)
    calls = []
    if tail:
        expected["code"] = tail
        feed(model, '<|open|>argument key="code"<|sep|>', history, state)
        for char in tail:
            calls.extend(deltas(feed(model, char, history, state)))
        partial = "".join(c["function"]["arguments"] for c in calls)
        assert json.loads(partial + '"}') == expected
        calls.extend(deltas(feed(model, close, history, state)))
    calls.extend(
        deltas(feed(model, "<|close|>call<|sep|>" + parser.tools_close, history, state))
    )
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == expected


def test_qwen_window_does_not_reuse_literal_end_tag():
    model = ChatModelMixin()
    model.tool_parser = TOOL_PARSERS["qwen"]()
    history, state = [""], {}
    opening, closing, _ = CALLS["qwen"]
    first = opening + '"a"' + closing
    # Align the literal tag in the second body with the first call's end.
    padding = "x" * (first.index("</tool_call>") - len(opening) - 1)
    values = ["a", padding + "</tool_call>tail", "last"]
    calls = []
    for value in values:
        body = opening + json.dumps(value) + closing
        calls.extend(deltas(feed(model, body, history, state)))
    assert [c["index"] for c in calls] == [0, 1, 2]
    assert [json.loads(c["function"]["arguments"])["code"] for c in calls] == values
