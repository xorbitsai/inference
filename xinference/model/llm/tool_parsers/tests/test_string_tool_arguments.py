# CI: linux

import json

import pytest

from ...utils import ChatModelMixin
from ..abstract_tool_parser import ToolParser, request_tools_var
from ..glm5_tool_parser import Glm5ToolParser
from ..minicpm5_tool_parser import MiniCPM5ToolParser
from ..minimax_m3_tool_parser import MiniMaxM3ToolParser
from ..minimax_tool_parser import MiniMaxToolParser
from ..qwen_tool_parser import QwenToolParser
from ..seed_oss_tool_parser import SeedOssToolParser

# The raw text each argument has in the model output. These formats write
# string values unquoted, so the parser needs the tool schema to tell them
# apart from JSON values.
ARGS = [
    ("content", '{"name": "demo"}'),
    ("status", "404"),
    ("enabled", "true"),
    ("note", "null"),
    ("count", "3"),
    ("options", '{"overwrite": true}'),
]


def _tools(function_name):
    return [
        {
            "type": "function",
            "function": {
                "name": function_name,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "status": {"type": "string"},
                        "enabled": {"type": "string"},
                        "note": {"type": "string"},
                        "count": {"type": "integer"},
                        "options": {"type": "object"},
                    },
                },
            },
        }
    ]


TOOLS = _tools("save")

TYPED_ARGS = {
    "content": '{"name": "demo"}',
    "status": "404",
    "enabled": "true",
    "note": "null",
    "count": 3,
    "options": {"overwrite": True},
}

DECODED_ARGS = {
    "content": {"name": "demo"},
    "status": 404,
    "enabled": True,
    "note": None,
    "count": 3,
    "options": {"overwrite": True},
}


def _qwen(args):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args)
    return f"<tool_call>\n<function=save>\n{body}</function>\n</tool_call>"


def _glm5(args):
    body = "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args)
    return f"<tool_call>save{body}</tool_call>"


def _minimax(args):
    body = "".join(f'<parameter name="{k}">{v}</parameter>' for k, v in args)
    return f'<minimax:tool_call><invoke name="save">{body}</invoke></minimax:tool_call>'


def _minicpm5(args):
    body = "".join(f'<param name="{k}">{v}</param>' for k, v in args)
    return f'<function name="save">{body}</function>'


def _seed_oss(args):
    body = "".join(f"<parameter={k}>{v}</parameter>" for k, v in args)
    return f"<seed:tool_call><function=save>{body}</function></seed:tool_call>"


PARSERS = {
    "qwen": (QwenToolParser, _qwen),
    "glm5": (Glm5ToolParser, _glm5),
    "minimax": (MiniMaxToolParser, _minimax),
    "minimax-m3": (MiniMaxM3ToolParser, _minimax),
    "minicpm5": (MiniCPM5ToolParser, _minicpm5),
    "seed-oss": (SeedOssToolParser, _seed_oss),
}


def _model(parser_cls):
    model = ChatModelMixin()
    model.tool_parser = parser_cls()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"
    return model


def _completion(text):
    return {
        "id": "test",
        "object": "text_completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _chunks(text, size=7):
    for start in range(0, len(text), size):
        yield {
            "id": "test",
            "object": "text_completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {"index": 0, "text": text[start : start + size], "finish_reason": None}
            ],
        }


def _streamed_arguments(chunks):
    arguments = {}
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            for tool_call in (choice.get("delta") or {}).get("tool_calls") or []:
                index = tool_call.get("index", 0)
                delta = tool_call.get("function", {}).get("arguments") or ""
                arguments[index] = arguments.get(index, "") + delta
    return [json.loads(value) for value in arguments.values()]


@pytest.mark.parametrize("parser_name", PARSERS)
def test_string_parameters_stay_text(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)

    result = model._post_process_completion(
        None, "test-model", _completion(render(ARGS)), TOOLS
    )

    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in tool_calls] == [
        TYPED_ARGS
    ]
    assert request_tools_var.get() is None


@pytest.mark.parametrize("parser_name", PARSERS)
def test_streamed_string_parameters_stay_text(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)

    chunks = model._to_tool_completion_chunks(_chunks(render(ARGS)), tools=TOOLS)

    assert _streamed_arguments(chunks) == [TYPED_ARGS]
    assert request_tools_var.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("parser_name", PARSERS)
async def test_async_streamed_string_parameters_stay_text(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)

    async def chunks():
        for chunk in _chunks(render(ARGS)):
            yield chunk

    results = [
        chunk
        async for chunk in model._async_to_tool_completion_chunks(chunks(), tools=TOOLS)
    ]

    assert _streamed_arguments(results) == [TYPED_ARGS]
    assert request_tools_var.get() is None


@pytest.mark.parametrize("tools", [None, _tools("other")], ids=["no-tools", "other"])
@pytest.mark.parametrize("parser_name", PARSERS)
def test_values_are_decoded_without_a_matching_schema(parser_name, tools):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)

    result = model._post_process_completion(
        None, "test-model", _completion(render(ARGS)), tools
    )

    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in tool_calls] == [
        DECODED_ARGS
    ]


@pytest.mark.parametrize(
    "schema, expected",
    [
        ({"type": "string"}, True),
        ({"type": "integer"}, False),
        # Nullable strings are not raw strings: "null" must still decode. Their
        # other values are kept as text by _decode_argument (tested below).
        ({"type": ["string", "null"]}, False),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, False),
        ({}, False),
    ],
)
def test_is_string_parameter(schema, expected):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save",
                "parameters": {"type": "object", "properties": {"value": schema}},
            },
        }
    ]
    token = request_tools_var.set(tools)
    try:
        assert ToolParser._is_string_parameter("save", "value") is expected
        assert ToolParser._is_string_parameter("save", "missing") is False
        assert ToolParser._is_string_parameter("other", "value") is False
    finally:
        request_tools_var.reset(token)
    assert ToolParser._is_string_parameter("save", "value") is False


def test_qwen_string_parameters_keep_whitespace():
    # The Qwen3-Coder / Qwen3.5 template writes "<parameter=k>\n{value}\n</parameter>",
    # so only those two newlines are markup.
    content = "    def foo():\n        return 1\n"
    model = _model(QwenToolParser)
    tools = _tools("save")
    text = _qwen([("content", content), ("count", "3")])

    result = model._post_process_completion(
        None, "test-model", _completion(text), tools
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    expected = {"content": content, "count": 3}
    assert json.loads(tool_calls[0]["function"]["arguments"]) == expected

    chunks = model._to_tool_completion_chunks(_chunks(text), tools=tools)
    assert _streamed_arguments(chunks) == [expected]


@pytest.mark.parametrize("parser_name", ["glm5", "minimax", "minimax-m3", "minicpm5"])
def test_inline_string_parameters_keep_whitespace(parser_name):
    # These formats write a value inline, as "<arg_value>{value}</arg_value>" or
    # '<parameter name="k">{value}</parameter>', so no whitespace is markup.
    content = "    def foo():\n        return 1\n"
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)
    tools = _tools("save")
    text = render([("content", content), ("count", "3")])

    result = model._post_process_completion(
        None, "test-model", _completion(text), tools
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    expected = {"content": content, "count": 3}
    assert json.loads(tool_calls[0]["function"]["arguments"]) == expected

    chunks = model._to_tool_completion_chunks(_chunks(text), tools=tools)
    assert _streamed_arguments(chunks) == [expected]


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("    return x", "    return x"),
        ("done \n", "done \n"),
        (" ", " "),
        ("", ""),
        # Whitespace around a CDATA block is layout, inside it is data.
        ("\n<![CDATA[  a < b\n]]>\n", "  a < b\n"),
    ],
)
def test_minicpm5_string_parameter_whitespace(raw, expected, size):
    model = _model(MiniCPM5ToolParser)
    text = _minicpm5([("count", " 3 "), ("content", raw)])
    expected_args = {"count": 3, "content": expected}

    result = model._post_process_completion(
        None, "test-model", _completion(text), TOOLS
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert json.loads(tool_calls[0]["function"]["arguments"]) == expected_args

    chunks = model._to_tool_completion_chunks(_chunks(text, size), tools=TOOLS)
    assert _streamed_arguments(chunks) == [expected_args]


NULLABLE_SCHEMAS = {
    "type_list": {"type": ["string", "null"]},
    "any_of": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    "one_of": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    "all_of": {"allOf": [{"anyOf": [{"type": "string"}, {"type": "null"}]}]},
}


@pytest.mark.parametrize("parser_name", PARSERS)
@pytest.mark.parametrize("schema", NULLABLE_SCHEMAS.values(), ids=NULLABLE_SCHEMAS)
def test_nullable_string_parameters_stay_text(parser_name, schema):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "status": schema,
                        "enabled": schema,
                        "options": schema,
                        "note": schema,
                    },
                },
            },
        }
    ]
    args = [
        ("status", "404"),
        ("enabled", "true"),
        ("options", '{"overwrite": true}'),
        ("note", "null"),
    ]

    expected = {
        "status": "404",
        "enabled": "true",
        "options": '{"overwrite": true}',
        "note": None,
    }

    result = model._post_process_completion(
        None, "test-model", _completion(render(args)), tools
    )

    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in tool_calls] == [
        expected
    ]

    chunks = model._to_tool_completion_chunks(_chunks(render(args)), tools=tools)
    assert _streamed_arguments(chunks) == [expected]


@pytest.mark.parametrize("parser_name", PARSERS)
def test_nullable_enum_parameters_follow_allowed_values(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"enum": ["foo", None]},
                        "flag": {"enum": ["true", False]},
                        "slug": {"type": ["string", "null"], "pattern": "^[a-z]+$"},
                    },
                },
            },
        }
    ]
    args = [("mode", '"foo"'), ("flag", "true"), ("slug", '"foo"')]

    expected = {"mode": "foo", "flag": "true", "slug": "foo"}

    result = model._post_process_completion(
        None, "test-model", _completion(render(args)), tools
    )

    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in tool_calls] == [
        expected
    ]

    chunks = model._to_tool_completion_chunks(_chunks(render(args)), tools=tools)
    assert _streamed_arguments(chunks) == [expected]


@pytest.mark.parametrize("parser_name", PARSERS)
def test_referenced_string_enum_arguments(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)
    tools = _tools("save")
    parameters = tools[0]["function"]["parameters"]
    parameters["$defs"] = {"Status": {"type": "string", "enum": ["404", "true"]}}
    status = {"$ref": "#/$defs/Status"}
    nullable = {"anyOf": [status, {"type": "null"}]}
    parameters["properties"].update(status=status, enabled=nullable, note=nullable)
    text = render([("status", "404"), ("enabled", "true"), ("note", "null")])
    expected = {"status": "404", "enabled": "true", "note": None}

    result = model._post_process_completion(
        None, "test-model", _completion(text), tools
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert json.loads(tool_calls[0]["function"]["arguments"]) == expected

    chunks = model._to_tool_completion_chunks(_chunks(text), tools=tools)
    assert _streamed_arguments(chunks) == [expected]


@pytest.mark.parametrize("parser_name", PARSERS)
def test_string_or_array_parameters_still_decode_arrays(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)
    schema = {"anyOf": [{"type": "string"}, {"type": "array"}]}
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save",
                "parameters": {
                    "type": "object",
                    "properties": {"files": schema, "status": schema},
                },
            },
        }
    ]
    args = [("files", '["a.py", "b.py"]'), ("status", "404")]

    expected = {"files": ["a.py", "b.py"], "status": "404"}

    result = model._post_process_completion(
        None, "test-model", _completion(render(args)), tools
    )

    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in tool_calls] == [
        expected
    ]

    chunks = model._to_tool_completion_chunks(_chunks(render(args)), tools=tools)
    assert _streamed_arguments(chunks) == [expected]


@pytest.mark.parametrize(
    "schema, text, expected",
    [
        ({"type": ["string", "null"]}, "404", "404"),
        ({"type": ["string", "null"]}, "null", None),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "true", "true"),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, '"a"', '"a"'),
        ({"anyOf": [{"type": "string"}, {"type": "array"}]}, '["a.py"]', ["a.py"]),
        ({"anyOf": [{"type": "string"}, {"type": "number"}]}, "1.5", 1.5),
        ({"anyOf": [{"type": "string"}, {"type": "number"}]}, "3", 3),
        ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "1.5", "1.5"),
        (
            {"oneOf": [{"type": "string"}, {"type": "number"}, {"type": "integer"}]},
            "404",
            "404",
        ),
        (
            {"oneOf": [{"type": "string"}, {"type": "number"}, {"type": "integer"}]},
            "404.0",
            "404.0",
        ),
        (
            {"oneOf": [{"type": "string"}, {"type": "number"}, {"type": "integer"}]},
            "4e2",
            "4e2",
        ),
        (
            {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "integer"}]},
            "404",
            404,
        ),
        ({"anyOf": [{"enum": ["a", "b"]}, {"type": "null"}]}, "404", "404"),
        ({"anyOf": [{"type": "string"}, {}]}, "404", 404),
        ({"allOf": [{"type": "string"}]}, "404", "404"),
        ({"allOf": [{"type": "string"}, {"minLength": 1}]}, "true", "true"),
        ({"allOf": [{"type": ["string", "null"]}]}, "null", None),
        ({"allOf": [{"type": ["string", "null"]}, {"type": "string"}]}, "null", "null"),
        ({"type": ["string", "integer"], "allOf": [{"type": "number"}]}, "3", 3),
        ({"type": "integer"}, "404", 404),
        ({}, "404", 404),
        ({"type": ["string", "null"]}, "not json", "not json"),
        ({"enum": ["foo", None]}, '"foo"', "foo"),
        ({"enum": ["foo", None]}, "foo", "foo"),
        ({"anyOf": [{"const": "foo"}, {"type": "null"}]}, '"foo"', "foo"),
        ({"enum": ["true", False]}, "true", "true"),
        ({"enum": ["true", False]}, "false", False),
        ({"enum": ["1", 0]}, "1", "1"),
        ({"type": ["string", "null"], "pattern": "^[a-z]+$"}, '"foo"', "foo"),
        ({"type": ["string", "null"], "pattern": "^[a-z]+$"}, "null", None),
    ],
)
def test_decode_argument(schema, text, expected):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "save",
                "parameters": {"type": "object", "properties": {"value": schema}},
            },
        }
    ]
    token = request_tools_var.set(tools)
    try:
        assert ToolParser._decode_argument("save", "value", text) == expected
    finally:
        request_tools_var.reset(token)


# Chat templates that print values with Jinja's string filter write Python
# literals for values that are not strings.
PYTHON_ARGS = [
    ("enabled", "True"),
    ("count", "None"),
    ("options", "{'overwrite': False, 'mode': None}"),
    ("tags", "['a', 'b']"),
    ("point", "(1, 2)"),
    ("pairs", "[(1, 2)]"),
    ("nested", "[" * 30000),
]

PYTHON_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save",
            "parameters": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "count": {"type": "integer"},
                    "options": {"type": "object"},
                    "tags": {"type": "array"},
                    "point": {"type": "array"},
                    "pairs": {"type": "array"},
                    "nested": {"type": "array"},
                },
            },
        },
    }
]

PYTHON_DECODED = {
    "enabled": True,
    "count": None,
    "options": {"overwrite": False, "mode": None},
    "tags": ["a", "b"],
    "point": "(1, 2)",
    "pairs": "[(1, 2)]",
    "nested": "[" * 30000,
}


NULL = {"type": "null"}
STRING = {"type": "string"}


@pytest.mark.parametrize(
    "schema, text, expected",
    [
        ({"anyOf": [STRING, NULL]}, "True", "True"),
        ({"anyOf": [STRING, NULL]}, "{'a': None}", "{'a': None}"),
        ({"anyOf": [STRING, NULL]}, "None", None),
        ({"type": ["string", "null"]}, "True", "True"),
        ({"oneOf": [STRING, {"type": "integer"}]}, "None", "None"),
        ({"allOf": [STRING]}, "True", "True"),
        ({"enum": ["True", "False"]}, "True", "True"),
        ({"anyOf": [STRING, {"type": "boolean"}]}, "True", True),
        ({"anyOf": [STRING, {"$ref": "#/$defs/Options"}]}, "True", "True"),
        ({"anyOf": [STRING, {"$ref": "#/$defs/Options"}]}, "{'a': None}", {"a": None}),
        ({"enum": ["True", False]}, "True", "True"),
        (
            {"anyOf": [STRING, {"type": "boolean", "const": False}]},
            "True",
            "True",
        ),
        ({"anyOf": [STRING, {"type": "boolean", "const": False}]}, "False", False),
        ({"not": {"type": "boolean"}}, "True", "True"),
        (None, "True", "True"),
    ],
)
@pytest.mark.parametrize("parser_name", PARSERS)
def test_python_literals_follow_the_schema(parser_name, schema, text, expected):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)
    tools = _tools("save")
    properties = tools[0]["function"]["parameters"]["properties"]
    tools[0]["function"]["parameters"]["$defs"] = {"Options": {"type": "object"}}
    properties.pop("content")
    if schema is not None:
        properties["content"] = schema
    output = render([("content", text)])

    result = model._post_process_completion(
        None, "test-model", _completion(output), tools
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"content": expected}

    chunks = model._to_tool_completion_chunks(_chunks(output), tools=tools)
    assert _streamed_arguments(chunks) == [{"content": expected}]


def test_minimax_m3_nested_python_literals_stay_text():
    # The schema of ``options`` does not describe its properties.
    output = _minimax([("options", "<mode>True</mode>")])

    result = _model(MiniMaxM3ToolParser)._post_process_completion(
        None, "test-model", _completion(output), TOOLS
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {
        "options": {"mode": "True"}
    }


@pytest.mark.parametrize("parser_name", PARSERS)
def test_python_literals_are_decoded(parser_name):
    parser_cls, render = PARSERS[parser_name]
    model = _model(parser_cls)

    result = model._post_process_completion(
        None, "test-model", _completion(render(PYTHON_ARGS)), PYTHON_TOOLS
    )
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in tool_calls] == [
        PYTHON_DECODED
    ]

    chunks = model._to_tool_completion_chunks(
        _chunks(render(PYTHON_ARGS)), tools=PYTHON_TOOLS
    )
    assert _streamed_arguments(chunks) == [PYTHON_DECODED]
