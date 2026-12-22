# CI: linux
"""A literal </tool_call> inside an argument must not end the tool call."""

import json

import pytest

from .. import TOOL_PARSERS
from .test_string_tool_arguments import _completion, _model


def _tools():
    properties = {"path": {"type": "string"}, "content": {"type": "string"}}
    parameters = {"type": "object", "properties": properties}
    function = {"name": "write_file", "parameters": parameters}
    return [{"type": "function", "function": function}]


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
    calls = [
        json.loads(call["function"]["arguments"])
        for call in message.get("tool_calls") or []
    ]
    return message.get("content") or "", calls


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
    content, calls = "", {}
    for chunk in model._to_tool_completion_chunks(iter(chunks), tools=_tools()):
        for choice in chunk.get("choices") or []:
            content += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls") or []:
                calls.setdefault(call["index"], "")
                calls[call["index"]] += call["function"].get("arguments") or ""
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
