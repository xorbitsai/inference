# CI: linux
"""A literal </tool_call> inside an argument must not end the tool call."""

import json

import pytest

from .. import TOOL_PARSERS
from .test_string_tool_arguments import _completion, _model


def _tools():
    properties = {"path": {"type": "string"}, "content": {"type": "string"}}
    parameters = {"type": "object", "properties": properties}
    weather = {"type": "object", "properties": {"city": {"type": "string"}}}
    functions = [
        {"name": "write_file", "parameters": parameters},
        {"name": "get_weather", "parameters": weather},
    ]
    return [{"type": "function", "function": function} for function in functions]


def _qwen_json(arguments):
    call = json.dumps({"name": "write_file", "arguments": arguments})
    return f"<tool_call>\n{call}\n</tool_call>"


def _qwen_xml(arguments):
    body = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n"
        for key, value in arguments.items()
    )
    return f"<tool_call>\n<function=write_file>\n{body}</function>\n</tool_call>"


def _glm(arguments):
    body = "".join(
        f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
        for key, value in arguments.items()
    )
    return f"<tool_call>write_file{body}</tool_call>"


FORMATS = {
    "qwen-json": ("qwen", _qwen_json),
    "qwen-xml": ("qwen", _qwen_xml),
    "glm5": ("glm5", _glm),
}


def _complete(parser_name, text):
    model = _model(TOOL_PARSERS[parser_name])
    result = model._post_process_completion(
        None, "test-model", _completion(text), _tools()
    )
    message = result["choices"][0]["message"]
    calls = [call["function"] for call in message.get("tool_calls") or []]
    assert {call["name"] for call in calls} <= {"write_file"}
    return message.get("content") or "", [json.loads(c["arguments"]) for c in calls]


def _stream(parser_name, text, size, finish_reason="stop"):
    """Stream the text; the finish reason arrives in a last chunk without text."""
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    chunks = [
        {
            "id": "test",
            "object": "text_completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "text": piece, "finish_reason": reason}],
        }
        for piece, reason in [(p, None) for p in pieces] + [("", finish_reason)]
    ]
    model = _model(TOOL_PARSERS[parser_name])
    content, calls, names = "", {}, {}
    for chunk in model._to_tool_completion_chunks(iter(chunks), tools=_tools()):
        for choice in chunk.get("choices") or []:
            content += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls") or []:
                calls.setdefault(call["index"], "")
                calls[call["index"]] += call["function"].get("arguments") or ""
                names.setdefault(call["index"], "")
                names[call["index"]] += call["function"].get("name") or ""
    assert set(names.values()) <= {"write_file"}
    return content, list(calls.values())


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "value",
    [
        "End each call with </tool_call>.",
        "Wrap calls in <tool_call> and </tool_call>, then stop.",
        "a </tool_call>\n</tool_call>\n b",
        'END = "</tool_call>"\nSTART = "<parameter=" or "<arg_value>"',
    ],
)
@pytest.mark.parametrize("name", FORMATS)
def test_tool_call_end_in_argument(name, value, size):
    parser_name, render = FORMATS[name]
    first = {"path": "a.md", "content": value}
    second = {"path": "b.md", "content": "plain"}
    text = f"Writing.{render(first)}\n{render(second)}\nDone."

    content, calls = _complete(parser_name, text)
    assert calls == [first, second]
    assert content.split() == ["Writing.", "Done."]

    content, calls = _stream(parser_name, text, size)
    assert [json.loads(call) for call in calls] == [first, second]
    assert content.split() == ["Writing.", "Done."]


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize("ending", ["End with </tool_call>. ", ""])
@pytest.mark.parametrize("name", ["qwen-json", "glm5"])
def test_xml_call_in_argument(name, ending, size):
    parser_name, render = FORMATS[name]
    call = "<function=get_weather><parameter=city>Paris</parameter></function>"
    arguments = {"path": "a.md", "content": f"{ending}Start with {call}"}
    text = render(arguments)

    assert _complete(parser_name, text) == ("", [arguments])
    content, calls = _stream(parser_name, text, size)
    assert (content, [json.loads(call) for call in calls]) == ("", [arguments])


def test_partial_json_call_does_not_take_its_name_from_an_argument():
    parser = TOOL_PARSERS["qwen"]()
    xml = '{"name": "write_file", "arguments": {"content": "<function=get_weather>'
    assert parser._parse_partial_function_name(f"<tool_call>{xml}") == "write_file"
    nested = '{"arguments": {"name": "get_weather"'
    assert parser._parse_partial_function_name(f"<tool_call>\n{nested}") is None


# The last argument has no closing tag, so its value cannot hide </tool_call>.
CUT_SHORT = {
    "qwen-xml": (
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n"
        "<parameter=content>\nplain\n</function>\n</tool_call>"
    ),
    "glm5": (
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value>"
        "<arg_key>content</arg_key><arg_value>plain</tool_call>"
    ),
}


@pytest.mark.parametrize("name", CUT_SHORT)
def test_missing_value_end_does_not_hide_the_next_call(name):
    parser_name, render = FORMATS[name]
    second = {"path": "b.md", "content": "plain"}
    text = f"{CUT_SHORT[name]}\n{render(second)}\nDone."

    content, calls = _complete(parser_name, text)
    assert calls == [{"path": "a.md"}, second]
    assert content.strip() == "Done."

    content, calls = _stream(parser_name, text, 7)
    assert json.loads(calls[-1]) == second
    assert content.strip() == "Done."


@pytest.mark.parametrize("name", CUT_SHORT)
def test_missing_value_end_at_the_end_of_the_output(name):
    parser_name, _ = FORMATS[name]
    text = f"{CUT_SHORT[name]}\nDone."

    content, calls = _complete(parser_name, text)
    assert calls == [{"path": "a.md"}]
    assert content.strip() == "Done."

    content, calls = _stream(parser_name, text, 7)
    assert json.loads(calls[-1]) == {"path": "a.md"}
    assert content.strip() == "Done."


@pytest.mark.parametrize("name", FORMATS)
def test_token_limit_after_a_tag_in_an_argument(name):
    parser_name, render = FORMATS[name]
    text = render({"path": "a.md", "content": "Use </tool_call> here"})
    text = text[: text.index(" here") + 3]

    content, calls = _stream(parser_name, text, 7, finish_reason="length")
    assert content == ""
    assert len(calls) == 1
    assert calls[0].endswith("Use </tool_call> he")


def test_output_ends_after_a_tag_in_an_argument():
    arguments = {"path": "a.md", "content": "Use <tool_call> and </tool_call>."}
    text = "Writing." + _qwen_xml(arguments).split("</function>")[0]

    assert _complete("qwen", text) == ("Writing.", [arguments])


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "arguments",
    [
        {"content": "show <arg_value>x</arg_value> end", "path": "a.md"},
        {
            "content": "a <arg_key>k</arg_key><arg_value>v</arg_value> b",
            "path": "f.py",
        },
        {
            "content": (
                "a <arg_key>k</arg_key><arg_value>v</arg_value>"
                "<arg_key>k2</arg_key><arg_value>v2</arg_value>"
            ),
            "path": "f.py",
        },
        {"content": "a </arg_value> b", "path": "f.py"},
        {"content": "a </arg_value></arg_value> b", "path": "f.py"},
        {"content": "a </arg_value>", "path": "f.py"},
        {"content": "x <arg_value><arg_value> y", "path": "a.md"},
        {
            "content": "x <arg_value>y</arg_value><arg_key>k</arg_key><arg_value>v</arg_value> z",
            "path": "a.md",
        },
        {"content": 'START = "<arg_value>"', "path": "a.md"},
        {"content": 'START = "<arg_value>"'},
        {
            "content": 'END = "</tool_call>"\nSTART = "<arg_value>" and "<arg_value>"',
        },
        {
            "content": (
                "Explain </tool_call> then show "
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call> done"
            ),
            "path": "a.md",
        },
        {
            "content": (
                "Explain </tool_call> then show "
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call>"
            ),
            "path": "a.md",
        },
        {"content": "x <arg_value>y</arg_value> </tool_call> z", "path": "a.md"},
        {
            "content": 'END = "</tool_call>"\nSTART = "<arg_value>"',
        },
    ],
)
def test_glm5_preserves_literal_arg_value_and_tool_call_tags(arguments, size):
    text = f"Writing.{_glm(arguments)}\nDone."
    raw = TOOL_PARSERS["glm5"]().extract_tool_calls(text)
    assert raw == [
        ("Writing.", None, None),
        (None, "write_file", arguments),
        ("\nDone.", None, None),
    ]
    content, calls = _complete("glm5", text)
    assert calls == [arguments]
    assert content.split() == ["Writing.", "Done."]

    content, stream_calls = _stream("glm5", text, size)
    assert [json.loads(call) for call in stream_calls] == [arguments]
    assert content.split() == ["Writing.", "Done."]


def test_glm5_literal_tags_hold_across_all_two_chunk_splits():
    arguments = {
        "content": (
            "Explain </tool_call> then show "
            "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call> done"
        ),
        "path": "a.md",
    }
    text = f"Before.{_glm(arguments)}After."
    for cut in range(1, len(text)):
        pieces = [text[:cut], text[cut:]]
        chunks = [
            {
                "id": "test",
                "object": "text_completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "text": piece, "finish_reason": reason}],
            }
            for piece, reason in [(p, None) for p in pieces] + [("", "stop")]
        ]
        model = _model(TOOL_PARSERS["glm5"])
        content, calls, names = "", {}, {}
        for chunk in model._to_tool_completion_chunks(iter(chunks), tools=_tools()):
            for choice in chunk.get("choices") or []:
                content += choice["delta"].get("content") or ""
                for call in choice["delta"].get("tool_calls") or []:
                    calls.setdefault(call["index"], "")
                    calls[call["index"]] += call["function"].get("arguments") or ""
                    names.setdefault(call["index"], "")
                    names[call["index"]] += call["function"].get("name") or ""
        assert names == {0: "write_file"}, f"cut={cut}"
        assert [json.loads(v) for v in calls.values()] == [arguments], f"cut={cut}"
        assert content == "Before.After.", f"cut={cut}"


def test_glm5_literal_arg_value_end_without_schema():
    arguments = {"content": "a </arg_value> b", "path": "f.py"}
    text = _glm(arguments)
    assert TOOL_PARSERS["glm5"]().extract_tool_calls(text) == [
        (None, "write_file", arguments)
    ]


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_glm5_complete_call_with_literal_opener_survives_length_truncation(size):
    from ..abstract_tool_parser import output_truncated_var

    arguments = {"content": 'START = "<arg_value>"', "path": "a.md"}
    text = _glm(arguments) + " More"

    content, calls = _stream("glm5", text, size, finish_reason="length")
    assert content == " More"
    assert [json.loads(call) for call in calls] == [arguments]

    token = output_truncated_var.set(True)
    try:
        assert TOOL_PARSERS["glm5"]().extract_tool_calls(text) == [
            (None, "write_file", arguments),
            (" More", None, None),
        ]
    finally:
        output_truncated_var.reset(token)


def test_glm5_unterminated_value_still_held_on_length_truncation():
    from ..abstract_tool_parser import output_truncated_var

    text = (
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.md</arg_value>"
        "<arg_key>content</arg_key><arg_value>Use </tool_call> he"
    )
    token = output_truncated_var.set(True)
    try:
        assert TOOL_PARSERS["glm5"]().extract_tool_calls(text) == [(text, None, None)]
    finally:
        output_truncated_var.reset(token)


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_glm5_literal_opener_does_not_merge_next_call_after_prose(size):
    first = {"path": "a.md", "content": 'START = "<arg_value>"'}
    second = {"path": "b.md", "content": "plain"}
    text = _glm(first) + " Next. " + _glm(second)

    assert _complete("glm5", text) == (" Next. ", [first, second])
    content, calls = _stream("glm5", text, size)
    assert content == " Next. "
    assert [json.loads(call) for call in calls] == [first, second]


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "second",
    [
        {"path": "b.md", "content": "a </arg_value> b"},
        {"path": "b.md", "content": 'START = "<arg_value>"'},
    ],
)
def test_glm5_literal_opener_does_not_merge_next_call_with_literal_tags(second, size):
    first = {"path": "a.md", "content": 'START = "<arg_value>"'}
    text = _glm(first) + " Mid " + _glm(second)

    assert _complete("glm5", text) == (" Mid ", [first, second])
    content, calls = _stream("glm5", text, size)
    assert content == " Mid "
    assert [json.loads(call) for call in calls] == [first, second]


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "arguments",
    [
        {
            "content": (
                'START = "<arg_value>" and '
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call> end"
            ),
            "path": "a.md",
        },
        {
            "content": (
                'START = "<arg_value>" and '
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call> "
                "and <tool_call>ping<arg_key>x</arg_key><arg_value>1</arg_value></tool_call> end"
            ),
            "path": "a.md",
        },
        {
            "content": (
                'START = "<arg_value>" and '
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call> "
                "and <tool_call>raw</tool_call> end"
            ),
            "path": "a.md",
        },
        {
            "content": (
                'START = "<arg_value>" and '
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call>"
            ),
            "path": "a.md",
        },
        {
            "content": (
                'START = "<arg_value>" and '
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>hi</arg_value></tool_call> end"
            ),
        },
    ],
)
def test_glm5_literal_opener_with_nested_tool_call_keeps_outer_call(arguments, size):
    text = f"Before.{_glm(arguments)}After."
    assert TOOL_PARSERS["glm5"]().extract_tool_calls(text) == [
        ("Before.", None, None),
        (None, "write_file", arguments),
        ("After.", None, None),
    ]
    assert _complete("glm5", text) == ("Before.After.", [arguments])
    content, calls = _stream("glm5", text, size)
    assert content == "Before.After."
    assert [json.loads(call) for call in calls] == [arguments]


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "value",
    [
        'END = "</tool_call>"',
        "x <arg_value>y</arg_value> </tool_call> z",
    ],
)
def test_glm5_sibling_with_literal_closer(size, value):
    first = {"path": "a.md", "content": 'START = "<arg_value>"'}
    second = {"path": "b.md", "content": value}
    text = _glm(first) + " Next. " + _glm(second)

    assert _complete("glm5", text) == (" Next. ", [first, second])
    content, calls = _stream("glm5", text, size)
    assert content == " Next. "
    assert [json.loads(call) for call in calls] == [first, second]


@pytest.mark.parametrize(
    "value",
    [
        'END = "</tool_call>"',
        "x <arg_value>y</arg_value> </tool_call> z",
    ],
)
def test_glm5_sibling_with_literal_closer_all_two_chunk_splits(value):
    first = {"path": "a.md", "content": 'START = "<arg_value>"'}
    second = {"path": "b.md", "content": value}
    text = _glm(first) + " Next. " + _glm(second)
    for cut in range(1, len(text)):
        pieces = [text[:cut], text[cut:]]
        chunks = [
            {
                "id": "test",
                "object": "text_completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "text": piece, "finish_reason": reason}],
            }
            for piece, reason in [(p, None) for p in pieces] + [("", "stop")]
        ]
        model = _model(TOOL_PARSERS["glm5"])
        content, calls, names = "", {}, {}
        for chunk in model._to_tool_completion_chunks(iter(chunks), tools=_tools()):
            for choice in chunk.get("choices") or []:
                content += choice["delta"].get("content") or ""
                for call in choice["delta"].get("tool_calls") or []:
                    calls.setdefault(call["index"], "")
                    calls[call["index"]] += call["function"].get("arguments") or ""
                    names.setdefault(call["index"], "")
                    names[call["index"]] += call["function"].get("name") or ""
        assert names == {0: "write_file", 1: "write_file"}, f"cut={cut}"
        assert [json.loads(v) for v in calls.values()] == [first, second], f"cut={cut}"
        assert content == " Next. ", f"cut={cut}"


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "arguments",
    [
        {
            "content": 'START = "<arg_value>" and <tool_call> end',
            "path": "a.md",
        },
        {
            "content": (
                'START = "<arg_value>" and '
                "<tool_call>notify<arg_key>msg</arg_key><arg_value>end </tool_call> hi</arg_value></tool_call> "
                "and <tool_call>ping<arg_key>x</arg_key><arg_value>1</arg_value></tool_call> end"
            ),
            "path": "a.md",
        },
    ],
)
def test_glm5_bare_opener_and_nested_literal_closer_survive_length(arguments, size):
    text = _glm(arguments) + " More"
    content, calls = _stream("glm5", text, size, finish_reason="length")
    assert content == " More"
    assert [json.loads(call) for call in calls] == [arguments]
