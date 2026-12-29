# CI: linux
import pytest

from ..glm4_tool_parser import Glm4ToolParser


def test_tool_parser_extract_calls():
    parser = Glm4ToolParser()

    test_case = {"name": "get_current_weather", "arguments": {"location": "上海"}}

    expected_results = [(None, "get_current_weather", {"location": "上海"})]

    result = parser.extract_tool_calls(test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def test_tool_parser_extract_calls_streaming():
    parser = Glm4ToolParser()

    test_case = {"name": "get_current_weather", "arguments": {"location": "上海"}}

    expected_results = (None, "get_current_weather", {"location": "上海"})

    result = parser.extract_tool_calls_streaming(None, test_case, test_case)

    assert result == expected_results, f"Expected {expected_results}, but got {result}"


def test_tool_parser_accepts_json_object_string_arguments():
    parser = Glm4ToolParser()
    payload = {"name": "get_current_weather", "arguments": '{"location": "上海"}'}
    assert parser.extract_tool_calls(payload) == [
        (None, "get_current_weather", {"location": "上海"})
    ]
    assert parser.extract_tool_calls_streaming(None, payload, payload) == (
        None,
        "get_current_weather",
        {"location": "上海"},
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"name": 123, "arguments": {}},
        {"name": True, "arguments": "{}"},
        {"name": "", "arguments": "{}"},
        {"name": "   ", "arguments": "{}"},
        {"name": "f"},
        {"name": "f", "arguments": "[1, 2]"},
        {"name": "f", "arguments": '"plain"'},
        {"name": "f", "arguments": "42"},
        {"name": "f", "arguments": "null"},
        {"name": "f", "arguments": "true"},
        {"name": "f", "arguments": "not-json"},
        {"name": "f", "arguments": [1, 2]},
        {"name": "f", "arguments": None},
        {"name": "f", "arguments": 42},
        {"name": "f", "arguments": True},
    ],
)
def test_tool_parser_rejects_invalid_name_or_arguments(payload):
    from ...utils import ChatModelMixin

    parser = Glm4ToolParser()
    assert parser.extract_tool_calls(payload) == [(str(payload), None, None)]
    assert parser.extract_tool_calls_streaming(None, payload, payload) == (
        str(payload),
        None,
        None,
    )

    model = ChatModelMixin()
    model.tool_parser = Glm4ToolParser()
    model.reasoning_parser = None
    model.model_family = None
    model.model_uid = "test-model"
    choice = model._post_process_completion(
        None,
        "test-model",
        {
            "id": "test",
            "object": "text_completion",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "text": payload, "finish_reason": "stop"}],
        },
    )["choices"][0]
    assert choice["message"]["tool_calls"] == []
    assert choice["message"]["content"] == payload
    assert choice["finish_reason"] == "stop"
