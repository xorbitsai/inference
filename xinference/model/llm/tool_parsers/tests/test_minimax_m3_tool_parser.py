# CI: linux
import json
import re

import pytest

from ..minimax_m3_tool_parser import MiniMaxM3ToolParser


@pytest.fixture
def parser():
    return MiniMaxM3ToolParser()


def test_extract_tool_call_with_m3_xml_arguments(parser):
    output = (
        '<minimax:tool_call><invoke name="search">'
        "<query>weather</query><limit>3</limit><exact>true</exact>"
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        (None, "search", {"query": "weather", "limit": 3, "exact": True})
    ]


def test_extract_tool_call_with_nested_object_and_array(parser):
    output = (
        '<minimax:tool_call><invoke name="search">'
        "<filters><unit>celsius</unit><range><min>-5</min><max>10</max></range>"
        "</filters><cities><item>Beijing</item><item>Shanghai</item></cities>"
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        (
            None,
            "search",
            {
                "filters": {"unit": "celsius", "range": {"min": -5, "max": 10}},
                "cities": ["Beijing", "Shanghai"],
            },
        )
    ]


def test_extract_multiple_calls_and_surrounding_text(parser):
    output = (
        "Before "
        '<minimax:tool_call><invoke name="get_weather"><city>Beijing</city></invoke>'
        '<invoke name="get_time"><timezone>UTC+8</timezone></invoke>'
        "</minimax:tool_call> after"
    )

    assert parser.extract_tool_calls(output) == [
        ("Before ", None, None),
        (None, "get_weather", {"city": "Beijing"}),
        (None, "get_time", {"timezone": "UTC+8"}),
        (" after", None, None),
    ]


def test_extract_tool_call_escapes_bare_ampersands(parser):
    output = (
        '<minimax:tool_call><invoke name="search">'
        "<query>cats & dogs &amp; birds</query>"
        "<url>https://example.com/?a=1&b=2</url>"
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        (
            None,
            "search",
            {
                "query": "cats & dogs & birds",
                "url": "https://example.com/?a=1&b=2",
            },
        )
    ]


def test_extract_duplicate_sibling_tags_as_list(parser):
    output = (
        '<minimax:tool_call><invoke name="search">'
        "<city>Beijing</city><city>Shanghai</city><city>Shenzhen</city>"
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        (None, "search", {"city": ["Beijing", "Shanghai", "Shenzhen"]})
    ]


def test_duplicate_array_tags_remain_separate_arrays(parser):
    output = (
        '<minimax:tool_call><invoke name="search">'
        "<cities><item>Beijing</item></cities>"
        "<cities><item>Shanghai</item></cities>"
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        (None, "search", {"cities": [["Beijing"], ["Shanghai"]]})
    ]


def test_extract_no_tool_call(parser):
    assert parser.extract_tool_calls("plain response") == [
        ("plain response", None, None)
    ]


def test_extract_preserves_thinking_block(parser):
    output = (
        "<mm:think>Need weather data</mm:think>"
        '<minimax:tool_call><invoke name="get_weather"><city>Beijing</city>'
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        ("<mm:think>Need weather data</mm:think>", None, None),
        (None, "get_weather", {"city": "Beijing"}),
    ]


def test_extract_legacy_parameter_format(parser):
    output = (
        '<minimax:tool_call><invoke name="get_weather">'
        '<parameter name="city">Beijing</parameter>'
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls(output) == [
        (None, "get_weather", {"city": "Beijing"})
    ]


def test_extract_tool_call_streaming(parser):
    chunks = [
        "<minimax:tool_call>",
        '<invoke name="get_weather">',
        "<city>Beijing</city>",
        "</invoke>",
        "</minimax:tool_call>",
    ]
    previous = []
    current = ""
    results = []

    for chunk in chunks:
        current += chunk
        results.append(parser.extract_tool_calls_streaming(previous, current, chunk))
        previous.append(current)

    assert results == [
        None,
        None,
        None,
        None,
        (None, "get_weather", {"city": "Beijing"}, 0),
    ]


def test_extract_multiple_tool_calls_streaming(parser):
    output = (
        '<minimax:tool_call><invoke name="get_weather">'
        '<city>Beijing</city></invoke><invoke name="get_time">'
        "<timezone>UTC+8</timezone></invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls_streaming([], output, output) == [
        (None, "get_weather", {"city": "Beijing"}, 0),
        (None, "get_time", {"timezone": "UTC+8"}, 1),
    ]


def test_streaming_keeps_indexes_across_separate_chunks(parser):
    first = (
        '<minimax:tool_call><invoke name="first"><value>1</value>'
        "</invoke></minimax:tool_call>"
    )
    second = (
        '<minimax:tool_call><invoke name="second"><value>2</value>'
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls_streaming([], first, first) == (
        None,
        "first",
        {"value": 1},
        0,
    )
    assert parser.extract_tool_calls_streaming([first], first + second, second) == (
        None,
        "second",
        {"value": 2},
        1,
    )


def test_streaming_preserves_text_between_tool_calls(parser):
    first_call = (
        '<minimax:tool_call><invoke name="first"><value>1</value>'
        "</invoke></minimax:tool_call>"
    )
    second_start = '<minimax:tool_call><invoke name="second">'
    current = first_call + " between " + second_start

    assert parser.extract_tool_calls_streaming(
        [first_call], current, " between " + second_start
    ) == (" between ", None, None)


def test_streaming_preserves_text_after_newly_completed_call(parser):
    previous = '<minimax:tool_call><invoke name="first"><value>1</value>'
    delta = "</invoke></minimax:tool_call> tail"

    assert parser.extract_tool_calls_streaming([previous], previous + delta, delta) == [
        (None, "first", {"value": 1}, 0),
        (" tail", None, None),
    ]


def test_streaming_suppresses_split_tool_call_start(parser):
    previous = ["Before "]
    current = "Before <minimax:tool"

    assert (
        parser.extract_tool_calls_streaming(previous, current, "<minimax:tool") is None
    )

    previous = [current]
    current += '_call><invoke name="get_weather">'
    assert (
        parser.extract_tool_calls_streaming(
            previous, current, '_call><invoke name="get_weather">'
        )
        is None
    )


def test_streaming_releases_partial_start_when_it_is_plain_text(parser):
    previous = ["Before <minimax:tool"]
    current = "Before <minimax:tools are unavailable"

    assert parser.extract_tool_calls_streaming(
        previous, current, "s are unavailable"
    ) == ("<minimax:tools are unavailable", None, None)


@pytest.mark.parametrize("previous", [[], None])
def test_extract_tool_call_streaming_with_empty_history(parser, previous):
    output = (
        '<minimax:tool_call><invoke name="get_weather"><city>Beijing</city>'
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls_streaming(previous, output, output) == (
        None,
        "get_weather",
        {"city": "Beijing"},
        0,
    )


def test_streaming_returns_text_after_completed_call(parser):
    tool_call = (
        '<minimax:tool_call><invoke name="get_weather"><city>Beijing</city>'
        "</invoke></minimax:tool_call>"
    )

    assert parser.extract_tool_calls_streaming(
        [tool_call], tool_call + " done", " done"
    ) == (" done", None, None)


def test_streaming_yields_text_before_tool_call(parser):
    previous = ["<mm:think>thought"]
    current = "<mm:think>thought</mm:think><minimax:tool_call>"
    delta = "</mm:think><minimax:tool_call>"

    assert parser.extract_tool_calls_streaming(previous, current, delta) == (
        "</mm:think>",
        None,
        None,
    )


def test_content_regex_does_not_match_mismatched_tags(parser):
    output = "<mm:think>thought</minimax:tool_call>"

    assert parser._get_function_calls(output) == [output]


def test_empty_text_has_no_unclosed_tool_call(parser):
    assert parser._has_unclosed_tool_call("") is False


def test_streaming_returns_raw_delta_on_parser_error(parser, monkeypatch):
    def raise_parse_error(_text):
        raise ValueError("unexpected model output")

    monkeypatch.setattr(parser, "extract_tool_calls", raise_parse_error)
    current = "prefix<minimax:tool_call>"

    assert parser.extract_tool_calls_streaming([current], current, "broken delta") == (
        "broken delta",
        None,
        None,
    )


NS = "]<]minimax[>["
# Each tag in M3's chat template is preceded by the namespace token.
M3_CALL = (
    f"{NS}<tool_call>\n"
    f'{NS}<invoke name="get_weather">'
    f"{NS}<city>Beijing{NS}</city>"
    f"{NS}<days>3{NS}</days>"
    f"{NS}</invoke>\n"
    f"{NS}</tool_call>"
)
# Only namespaced tags are markup, so raw tags in an argument are text.
M3_CALL_WITH_RAW_INVOKE = (
    f"{NS}<tool_call>\n"
    f'{NS}<invoke name="write_file">'
    f"{NS}<code><invoke>hello</invoke>{NS}</code>"
    f"{NS}</invoke>\n"
    f"{NS}</tool_call>"
)
# A legacy block tag in an argument is text too.
LEGACY_BLOCK = "<minimax:tool_call>hello</minimax:tool_call>"
M3_CALL_WITH_LEGACY_BLOCK = (
    f"{NS}<tool_call>\n"
    f'{NS}<invoke name="write_file">'
    f"{NS}<code>{LEGACY_BLOCK}{NS}</code>"
    f"{NS}</invoke>\n"
    f"{NS}</tool_call>"
)
# An argument named "tool_call" renders with the same namespaced tags as the outer block.
M3_CALL_WITH_TOOL_CALL_ARG = (
    f"{NS}<tool_call>\n"
    f'{NS}<invoke name="log">'
    f"{NS}<tool_call>x{NS}</tool_call>"
    f"{NS}</invoke>\n"
    f"{NS}</tool_call>"
)
M3_CALLS = [
    (M3_CALL, ("get_weather", {"city": "Beijing", "days": 3})),
    (M3_CALL_WITH_RAW_INVOKE, ("write_file", {"code": "<invoke>hello</invoke>"})),
    (M3_CALL_WITH_LEGACY_BLOCK, ("write_file", {"code": LEGACY_BLOCK})),
    (M3_CALL_WITH_TOOL_CALL_ARG, ("log", {"tool_call": "x"})),
]


def _m3_family():
    from ...llm_family import BUILTIN_LLM_FAMILIES

    return next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "MiniMax-M3")


def test_tool_call_rendered_by_the_m3_template_is_parsed(parser):
    from types import SimpleNamespace

    from ...utils import ChatModelMixin

    family = _m3_family()
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name=family.model_name,
        model_ability=family.model_ability,
        chat_template=family.chat_template,
    )
    arguments = {
        "code": "if a < b and c > d: x = '&lt;' & y",
        "cities": ["A", "B"],
        "markup": '<invoke>hello</invoke> <invoke name="other">x</invoke>',
        "legacy": "<minimax:tool_call>hello</minimax:tool_call>",
    }
    prompt = mixin.get_full_context(
        [
            {"role": "user", "content": "Run it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "run",
                            "arguments": json.dumps(arguments),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ],
        family.chat_template,
        tools=[{"type": "function", "function": {"name": "run"}}],
    )

    start = prompt.index(f'{NS}<tool_call>\n{NS}<invoke name="run">')
    end = prompt.index(f"{NS}</tool_call>", start) + len(f"{NS}</tool_call>")
    assert parser.extract_tool_calls(prompt[start:end]) == [(None, "run", arguments)]


# As Pydantic writes the schema of a tool that takes a list of models.
TODO_TOOL = {
    "type": "function",
    "function": {
        "name": "write_todos",
        "parameters": {
            "type": "object",
            "$defs": {
                "Color": {"type": "string", "enum": ["red", "blue"]},
                "Todo": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "content": {"type": "string"},
                        "priority": {"type": "integer"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "parent": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
            },
            "properties": {
                "todos": {"type": "array", "items": {"$ref": "#/$defs/Todo"}},
                "current": {"anyOf": [{"$ref": "#/$defs/Todo"}, {"type": "null"}]},
                "color": {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]},
                "labels": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
                "order": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                },
            },
        },
    },
}


@pytest.mark.parametrize(
    "arguments",
    [
        # Strings inside objects and arrays that look like other JSON values.
        {
            "todos": [
                {"id": "1", "content": "true", "priority": 2, "tags": ["404", "a"]},
                {"id": "007", "content": "  indented", "parent": "12"},
            ]
        },
        {"current": {"id": "1", "priority": 1}, "labels": {"zip": "02139"}},
        # Empty arrays and objects.
        {"todos": [], "labels": {}},
        {"todos": [{"id": "1", "tags": []}]},
        # A property named "item" does not make its object an array.
        {"order": {"item": "book"}},
    ],
)
def test_nested_arguments_follow_the_schema(arguments):
    model = _m3_model()
    family = _m3_family()
    model.model_family = family
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "write_todos", "arguments": json.dumps(arguments)},
    }
    prompt = model.get_full_context(
        [
            {"role": "user", "content": "Plan it"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ],
        family.chat_template,
        tools=[TODO_TOOL],
    )
    start = prompt.index(f'{NS}<tool_call>\n{NS}<invoke name="write_todos">')
    end = prompt.index(f"{NS}</tool_call>", start) + len(f"{NS}</tool_call>")

    result = model._post_process_completion(
        None, "test-model", _completion(prompt[start:end], "stop"), [TODO_TOOL]
    )

    (parsed,) = result["choices"][0]["message"]["tool_calls"]
    assert json.loads(parsed["function"]["arguments"]) == arguments


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "arguments",
    [
        # Keys inside an object.
        {"collection": "users", "filter": {"age": {"$gt": 18}}},
        {"index": "logs", "query": {"range": {"@timestamp": {"gte": "now-1h"}}}},
        {"files": {"src/main.py": "print(1)", "/etc/hosts": "127.0.0.1"}},
        {"title": "Sales", "points": {"2026-01-01": 5, "2026-01-02": 7}},
        # Argument names.
        {"city": "Paris", "max tokens": 5, "$filter": "a eq b", "page[size]": 10},
        # Text that XML rejects or changes.
        {"path": "a.bat", "content": "echo 1\r\necho \x1b[31m2\x1b[0m"},
    ],
)
async def test_keys_and_text_do_not_have_to_be_valid_xml(arguments, stream):
    model = _m3_model()
    family = _m3_family()
    model.model_family = family
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "run", "arguments": json.dumps(arguments)},
    }
    prompt = model.get_full_context(
        [
            {"role": "user", "content": "Run it"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ],
        family.chat_template,
        tools=[{"type": "function", "function": {"name": "run"}}],
    )
    start = prompt.index(f'{NS}<tool_call>\n{NS}<invoke name="run">')
    end = prompt.index(f"{NS}</tool_call>", start) + len(f"{NS}</tool_call>")

    assert await _run_m3(model, prompt[start:end], "stop", stream, None) == (
        "",
        [("run", arguments)],
        "tool_calls",
    )


@pytest.mark.parametrize(
    "markup, expected",
    [
        ("<color>null</color>", {"color": None}),
        ("<color>red</color>", {"color": "red"}),
        ("<current>null</current>", {"current": None}),
        (
            "<todos><item><parent>null</parent></item></todos>",
            {"todos": [{"parent": None}]},
        ),
    ],
)
def test_references_in_a_nullable_union_keep_null(markup, expected):
    # Pydantic writes the schema of ``Color | None`` as such a union.
    markup = markup.replace("<", f"{NS}<")
    output = (
        f'{NS}<tool_call>\n{NS}<invoke name="write_todos">{markup}'
        f"{NS}</invoke>\n{NS}</tool_call>"
    )
    model = _m3_model()
    model.model_family = _m3_family()

    result = model._post_process_completion(
        None, "test-model", _completion(output, "stop"), [TODO_TOOL]
    )

    (parsed,) = result["choices"][0]["message"]["tool_calls"]
    assert json.loads(parsed["function"]["arguments"]) == expected


def _m3_model():
    from ...utils import ChatModelMixin

    model = ChatModelMixin()
    model.tool_parser = MiniMaxM3ToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"
    return model


def _completion(text, finish_reason):
    return {
        "id": "test",
        "object": "text_completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
    }


@pytest.mark.parametrize("call_text,expected", M3_CALLS)
def test_m3_tool_call_reaches_the_chat_response(call_text, expected):
    result = _m3_model()._post_process_completion(
        None, "test-model", _completion("Checking.\n" + call_text, "stop")
    )
    choice = result["choices"][0]

    assert choice["message"]["content"] == "Checking.\n"
    assert [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in choice["message"]["tool_calls"]
    ] == [expected]
    assert choice["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("call_text,expected", M3_CALLS)
async def test_m3_tool_call_reaches_the_chat_stream(call_text, expected):
    # The namespace and the <tool_call> tags are single tokens and arrive whole.
    pieces = []
    for part in re.split(
        r"(\]<\]minimax\[>\[|</?tool_call>)", "Checking.\n" + call_text
    ):
        if part.startswith((NS, "<tool_call>", "</tool_call>")):
            pieces.append(part)
        else:
            pieces.extend(part[i : i + 3] for i in range(0, len(part), 3))

    async def chunks():
        for piece in pieces:
            yield _completion(piece, None)
        yield _completion("", "stop")

    content, calls, finish_reason = "", [], None
    async for chunk in _m3_model()._async_to_tool_completion_chunks(chunks()):
        for choice in chunk["choices"]:
            content += choice["delta"].get("content") or ""
            calls += [
                (call["function"]["name"], json.loads(call["function"]["arguments"]))
                for call in choice["delta"].get("tool_calls") or []
            ]
            finish_reason = choice["finish_reason"] or finish_reason

    assert content == "Checking.\n"
    assert calls == [expected]
    assert finish_reason == "tool_calls"


# A complete invoke, then output cut off before the outer closing tag.
M3_CALL_CUT_OFF = M3_CALL[: -len(f"{NS}</tool_call>")]


def test_m3_block_cut_off_before_its_closing_tag_is_not_a_call_in_the_response():
    result = _m3_model()._post_process_completion(
        None, "test-model", _completion("Checking.\n" + M3_CALL_CUT_OFF, "length")
    )
    choice = result["choices"][0]

    assert not choice["message"].get("tool_calls")
    assert choice["message"]["content"] == "Checking.\n" + M3_CALL_CUT_OFF
    assert choice["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_m3_block_cut_off_before_its_closing_tag_is_not_a_call_in_the_stream():
    async def chunks():
        yield _completion("Checking.\n", None)
        yield _completion(M3_CALL_CUT_OFF, None)
        yield _completion("", "length")

    content, calls, finish_reason = "", [], None
    async for chunk in _m3_model()._async_to_tool_completion_chunks(chunks()):
        for choice in chunk["choices"]:
            content += choice["delta"].get("content") or ""
            calls += choice["delta"].get("tool_calls") or []
            finish_reason = choice["finish_reason"] or finish_reason

    assert calls == []
    assert finish_reason == "length"


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["[1]", "See [1]", "Use <minimax:tool", "x ]<]mini"])
@pytest.mark.parametrize("same_chunk", [False, True])
async def test_m3_text_ending_in_a_partial_start_tag_reaches_the_chat_stream(
    text, same_chunk
):
    # Text that ends like the start of a tool call is held back while more
    # may follow, and must be released when the stream ends.
    async def chunks():
        if same_chunk:
            yield _completion(text, "stop")
        else:
            yield _completion(text, None)
            yield _completion("", "stop")

    content, calls, finish_reason = "", [], None
    async for chunk in _m3_model()._async_to_tool_completion_chunks(chunks()):
        for choice in chunk["choices"]:
            content += choice["delta"].get("content") or ""
            calls += choice["delta"].get("tool_calls") or []
            finish_reason = choice["finish_reason"] or finish_reason

    assert content == text
    assert calls == []
    assert finish_reason == "stop"


@pytest.mark.parametrize("key", ["tool_call", "label"])
def test_namespaced_tool_call_argument_all_two_chunk_splits(parser, key):
    output = (
        f"{NS}<tool_call>\n"
        f'{NS}<invoke name="log">{NS}<{key}>x{NS}</{key}>{NS}</invoke>\n'
        f"{NS}</tool_call>"
    )
    expected_args = {key: "x"}

    assert parser.extract_tool_calls(output) == [(None, "log", expected_args)]

    for split in range(1, len(output)):
        first, second = output[:split], output[split:]
        raw_events = [
            parser.extract_tool_calls_streaming([], first, first),
            parser.extract_tool_calls_streaming([first], output, second),
        ]
        events = [
            entry
            for event in raw_events
            if event is not None
            for entry in (event if isinstance(event, list) else [event])
        ]
        assert events == [(None, "log", expected_args, 0)]


def test_namespaced_nested_and_multiple_tool_call_arguments(parser):
    nested = (
        f"{NS}<tool_call>\n"
        f'{NS}<invoke name="log">'
        f"{NS}<tool_call>{NS}<tool_call>inner{NS}</tool_call>{NS}</tool_call>"
        f"{NS}</invoke>\n"
        f"{NS}</tool_call>"
    )
    assert parser.extract_tool_calls(nested) == [
        (None, "log", {"tool_call": {"tool_call": "inner"}})
    ]

    multi = (
        "Before "
        f"{NS}<tool_call>\n"
        f'{NS}<invoke name="first">'
        f"{NS}<tool_call>one{NS}</tool_call>"
        f"{NS}<tool_call>two{NS}</tool_call>"
        f"{NS}</invoke>\n"
        f'{NS}<invoke name="second">'
        f"{NS}<tool_call>three{NS}</tool_call>"
        f"{NS}</invoke>\n"
        f"{NS}</tool_call>"
        " between "
        f"{NS}<tool_call>\n"
        f'{NS}<invoke name="third">{NS}<label>ok{NS}</label>{NS}</invoke>\n'
        f"{NS}</tool_call>"
        " after"
    )
    assert parser.extract_tool_calls(multi) == [
        ("Before ", None, None),
        (None, "first", {"tool_call": ["one", "two"]}),
        (None, "second", {"tool_call": "three"}),
        (" between ", None, None),
        (None, "third", {"label": "ok"}),
        (" after", None, None),
    ]


def test_namespaced_tool_call_argument_rendered_by_m3_template(parser):
    from types import SimpleNamespace

    from ...utils import ChatModelMixin

    family = _m3_family()
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name=family.model_name,
        model_ability=family.model_ability,
        chat_template=family.chat_template,
    )
    arguments = {"tool_call": "x", "nested": {"tool_call": "y"}}
    prompt = mixin.get_full_context(
        [
            {"role": "user", "content": "Log it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "log",
                            "arguments": json.dumps(arguments),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ],
        family.chat_template,
        tools=[{"type": "function", "function": {"name": "log"}}],
    )

    start = prompt.index(f'{NS}<tool_call>\n{NS}<invoke name="log">')
    end = prompt.rindex(f"{NS}</tool_call>") + len(f"{NS}</tool_call>")
    assert parser.extract_tool_calls(prompt[start:end]) == [(None, "log", arguments)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "truncated",
    [
        M3_CALL_WITH_TOOL_CALL_ARG[: -len(f"{NS}</tool_call>")],
        (
            f"{NS}<tool_call>\n"
            f'{NS}<invoke name="log">{NS}<tool_call>x{NS}</tool_call>'
        ),
    ],
)
async def test_namespaced_unclosed_outer_block_after_inner_tool_call_arg(
    parser, truncated
):
    result = _m3_model()._post_process_completion(
        None, "test-model", _completion("Checking.\n" + truncated, "length")
    )
    choice = result["choices"][0]
    assert not choice["message"].get("tool_calls")
    assert choice["message"]["content"] == "Checking.\n" + truncated
    assert choice["finish_reason"] == "length"

    async def chunks():
        yield _completion("Checking.\n", None)
        yield _completion(truncated, None)
        yield _completion("", "length")

    content, calls, finish_reason = "", [], None
    async for chunk in _m3_model()._async_to_tool_completion_chunks(chunks()):
        for stream_choice in chunk["choices"]:
            content += stream_choice["delta"].get("content") or ""
            calls += stream_choice["delta"].get("tool_calls") or []
            finish_reason = stream_choice["finish_reason"] or finish_reason

    assert content == "Checking.\n"
    assert calls == []
    assert finish_reason == "length"
    assert parser.flush_streaming_content(truncated + "]<]mini") is None


LEGACY_WEATHER_CALL = (
    '<minimax:tool_call><invoke name="get_weather">'
    "<city>Paris</city></invoke></minimax:tool_call>"
)
LEGACY_BEIJING_CALL = (
    '<minimax:tool_call><invoke name="get_weather">'
    "<city>Beijing</city></invoke></minimax:tool_call>"
)


def _m3_reasoning_model(reasoning_content=False):
    from ...reasoning_parser import ReasoningParser

    model = _m3_model()
    model.reasoning_parser = ReasoningParser(
        reasoning_content=bool(reasoning_content),
        reasoning_start_tag="<mm:think>",
        reasoning_end_tag="</mm:think>",
        auto_insert_start_tag=False,
    )
    return model


async def _run_m3(
    model, text, finish_reason, stream, reasoning_content, extra_ctx=None
):
    from ...core import chat_context_var

    ctx = (
        {"reasoning_content": reasoning_content}
        if reasoning_content is not None
        else {}
    )
    if extra_ctx:
        ctx.update(extra_ctx)
    token = chat_context_var.set(ctx)
    try:
        if not stream:
            choice = model._post_process_completion(
                None, "test-model", _completion(text, finish_reason)
            )["choices"][0]
            content = choice["message"].get("content") or ""
            calls = [
                (call["function"]["name"], json.loads(call["function"]["arguments"]))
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
                    (
                        call["function"].get("name"),
                        json.loads(call["function"].get("arguments")),
                    )
                )
            reason = choice["finish_reason"] or reason
        return content, calls, reason
    finally:
        chat_context_var.reset(token)


def _stream_m3(parser, deltas):
    previous = []
    current = ""
    content = ""
    calls = []
    for delta in deltas:
        current += delta
        result = parser.extract_tool_calls_streaming(previous, current, delta)
        previous.append(current)
        if result is None:
            continue
        for event in result if isinstance(result, list) else [result]:
            text, name, args = event[:3]
            if text:
                content += text
            if name:
                calls.append((name, args))
    return content, calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "quoted_call,real_call,expected",
    [
        (
            LEGACY_WEATHER_CALL,
            LEGACY_BEIJING_CALL,
            ("get_weather", {"city": "Beijing"}),
        ),
        (M3_CALL, M3_CALL, ("get_weather", {"city": "Beijing", "days": 3})),
    ],
    ids=["legacy", "namespaced"],
)
@pytest.mark.parametrize("reasoning_content", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_m3_call_quoted_in_think_is_not_emitted(
    quoted_call, real_call, expected, stream, reasoning_content
):
    text = f"<mm:think>Maybe {quoted_call}</mm:think>No tool needed."
    content, calls, finish_reason = await _run_m3(
        _m3_reasoning_model(reasoning_content), text, "stop", stream, reasoning_content
    )
    assert calls == []
    assert finish_reason == "stop"
    assert content.endswith("No tool needed.")

    text = f"<mm:think>Maybe {quoted_call}</mm:think>{real_call}"
    _, calls, finish_reason = await _run_m3(
        _m3_reasoning_model(reasoning_content), text, "stop", stream, reasoning_content
    )
    assert calls == [expected]
    assert finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("quoted_call", [LEGACY_WEATHER_CALL, M3_CALL])
@pytest.mark.parametrize("reasoning_content", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_m3_output_cut_off_in_think_keeps_length(
    quoted_call, stream, reasoning_content
):
    text = f"<mm:think>Maybe {quoted_call}"
    _, calls, finish_reason = await _run_m3(
        _m3_reasoning_model(reasoning_content),
        text,
        "length",
        stream,
        reasoning_content,
    )
    assert calls == []
    assert finish_reason == "length"


@pytest.mark.parametrize(
    "quoted_call,real_call,expected",
    [
        (
            LEGACY_WEATHER_CALL,
            LEGACY_BEIJING_CALL,
            ("get_weather", {"city": "Beijing"}),
        ),
        (M3_CALL, M3_CALL, ("get_weather", {"city": "Beijing", "days": 3})),
    ],
    ids=["legacy", "namespaced"],
)
def test_m3_every_two_chunk_split_keeps_think_out_of_tool_calls(
    parser, quoted_call, real_call, expected
):
    reasoning = f"<mm:think>Maybe {quoted_call}</mm:think>"
    text = f"{reasoning}Now.{real_call}"
    for split in range(1, len(text)):
        content, calls = _stream_m3(parser, [text[:split], text[split:]])
        assert content == f"{reasoning}Now."
        assert calls == [expected]


@pytest.mark.parametrize(
    "call_text,expected",
    [
        (
            '<minimax:tool_call><invoke name="write">'
            '<parameter name="code"><mm:think></parameter>'
            "</invoke></minimax:tool_call>Done.",
            ("write", {"code": "<mm:think>"}),
        ),
        (
            f"{NS}<tool_call>"
            f'{NS}<invoke name="write">'
            f"{NS}<code><mm:think>{NS}</code>"
            f"{NS}</invoke>{NS}</tool_call>Done.",
            ("write", {"code": "<mm:think>"}),
        ),
    ],
    ids=["legacy", "namespaced"],
)
def test_m3_call_argument_may_quote_think_tag(parser, call_text, expected):
    assert parser.extract_tool_calls(call_text) == [
        (None, expected[0], expected[1]),
        ("Done.", None, None),
    ]
    for split in range(1, len(call_text)):
        content, calls = _stream_m3(parser, [call_text[:split], call_text[split:]])
        assert content == "Done."
        assert calls == [expected]


def _m3_prompt_context(thinking_mode="enabled", user_content="hi"):
    from ...llm_family import BUILTIN_LLM_FAMILIES
    from ...utils import ChatModelMixin, with_prompt_reasoning

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "MiniMax-M3")
    model = _m3_reasoning_model(False)
    model.model_family = family
    kwargs = {"thinking_mode": thinking_mode} if thinking_mode is not None else {}
    prompt = ChatModelMixin.get_full_context(
        model,
        [{"role": "user", "content": user_content}],
        family.chat_template,
        **kwargs,
    )
    return prompt, with_prompt_reasoning(kwargs, prompt, model.reasoning_parser)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "quoted_call,real_call,expected",
    [
        (
            LEGACY_WEATHER_CALL,
            LEGACY_BEIJING_CALL,
            ("get_weather", {"city": "Beijing"}),
        ),
        (M3_CALL, M3_CALL, ("get_weather", {"city": "Beijing", "days": 3})),
    ],
    ids=["legacy", "namespaced"],
)
@pytest.mark.parametrize("reasoning_content", [None, False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_m3_prompt_opened_think_keeps_quoted_call_out_of_tool_calls(
    quoted_call, real_call, expected, stream, reasoning_content
):
    prompt, extra_ctx = _m3_prompt_context("enabled")
    assert prompt.endswith("<mm:think>")
    assert extra_ctx["_prompt_opens_reasoning"] is True

    text = f"Maybe {quoted_call}</mm:think>No call needed."
    content, calls, finish_reason = await _run_m3(
        _m3_reasoning_model(reasoning_content),
        text,
        "stop",
        stream,
        reasoning_content,
        extra_ctx=extra_ctx,
    )
    assert calls == []
    assert finish_reason == "stop"
    assert content.endswith("No call needed.")

    text = f"Maybe {quoted_call}</mm:think>{real_call}"
    _, calls, finish_reason = await _run_m3(
        _m3_reasoning_model(reasoning_content),
        text,
        "stop",
        stream,
        reasoning_content,
        extra_ctx=extra_ctx,
    )
    assert calls == [expected]
    assert finish_reason == "tool_calls"

    text = f"Maybe {quoted_call}"
    _, calls, finish_reason = await _run_m3(
        _m3_reasoning_model(reasoning_content),
        text,
        "length",
        stream,
        reasoning_content,
        extra_ctx=extra_ctx,
    )
    assert calls == []
    assert finish_reason == "length"


@pytest.mark.parametrize("thinking_mode", [None, "adaptive", "disabled"])
def test_m3_prompt_without_open_think_keeps_literal_closing_tag_in_argument(
    parser, thinking_mode
):
    _, extra_ctx = _m3_prompt_context(
        thinking_mode, user_content="What does <mm:think> do?"
    )
    assert extra_ctx["_prompt_opens_reasoning"] is False

    call_text = (
        f"{NS}<tool_call>"
        f'{NS}<invoke name="write">'
        f"{NS}<code></mm:think>{NS}</code>"
        f"{NS}</invoke>{NS}</tool_call>Done."
    )
    assert parser.extract_tool_calls(call_text) == [
        (None, "write", {"code": "</mm:think>"}),
        ("Done.", None, None),
    ]


@pytest.mark.parametrize(
    "quoted_call,real_call,expected",
    [
        (
            LEGACY_WEATHER_CALL,
            LEGACY_BEIJING_CALL,
            ("get_weather", {"city": "Beijing"}),
        ),
        (M3_CALL, M3_CALL, ("get_weather", {"city": "Beijing", "days": 3})),
    ],
    ids=["legacy", "namespaced"],
)
def test_m3_every_two_chunk_split_with_prompt_opened_think(
    parser, quoted_call, real_call, expected
):
    from ..abstract_tool_parser import prompt_opens_reasoning_var

    reasoning = f"Maybe {quoted_call}</mm:think>"
    text = f"{reasoning}Now.{real_call}"
    token = prompt_opens_reasoning_var.set(True)
    try:
        for split in range(1, len(text)):
            content, calls = _stream_m3(parser, [text[:split], text[split:]])
            assert content == f"{reasoning}Now."
            assert calls == [expected]
    finally:
        prompt_opens_reasoning_var.reset(token)
