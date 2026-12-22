# CI: linux

import importlib
import importlib.util
import json
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum
from types import SimpleNamespace
from typing import Any, Dict

import openai
import pytest
from pydantic import BaseModel

from xinference.client import Client

from ...reasoning_parser import ReasoningParser
from ...tool_parsers.qwen_tool_parser import QwenToolParser
from ..core import XllamaCppModel, _apply_response_format


class _InlineExecutor:
    def submit(self, fn):
        future = Future()
        future.set_result(fn())
        return future


class _FakeLlamaCppServer:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []

    def handle_chat_completions(self, data, callback):
        self.requests.append(data)
        for response in self.responses:
            callback(response)

    def handle_completions(self, data, callback):
        self.requests.append(data)
        for response in self.responses:
            callback(response)


def _new_fake_llamacpp_model(responses):
    model = XllamaCppModel.__new__(XllamaCppModel)
    model.model_uid = "test-model"
    model.reasoning_parser = None
    model.tool_parser = None
    model._executor = _InlineExecutor()
    model._llm = _FakeLlamaCppServer(responses)
    return model


def test_llamacpp_stream_tool_parse_error_finishes_partial_stream():
    first_chunk = {
        "choices": [
            {
                "finish_reason": None,
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "select_execution_pattern",
                                "arguments": '{"answer":"unterminated',
                            },
                        }
                    ]
                },
            }
        ],
        "created": 123,
        "id": "chatcmpl-test",
        "model": "test-model",
        "object": "chat.completion.chunk",
    }
    model = _new_fake_llamacpp_model(
        [
            first_chunk,
            {
                "code": 500,
                "message": (
                    "Failed to parse tool call arguments as JSON: "
                    "[json.exception.parse_error.101] missing closing quote"
                ),
            },
        ]
    )

    chunks = list(
        model.chat(
            [{"role": "user", "content": "hi"}],
            {
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "select_execution_pattern",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
            },
        )
    )

    assert chunks[0] == first_chunk
    assert chunks[-1]["id"] == first_chunk["id"]
    assert chunks[-1]["model"] == first_chunk["model"]
    assert chunks[-1]["created"] == first_chunk["created"]
    assert chunks[-1]["choices"] == [
        {"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}
    ]


def test_llamacpp_stream_non_tool_parse_error_still_raises():
    model = _new_fake_llamacpp_model(
        [
            {
                "code": 500,
                "message": (
                    "Failed to parse tool call arguments as JSON: "
                    "[json.exception.parse_error.101] missing closing quote"
                ),
            }
        ]
    )

    with pytest.raises(Exception, match="Failed to parse tool call arguments"):
        list(model.chat([{"role": "user", "content": "hi"}], {"stream": True}))


@pytest.mark.parametrize("method", ["generate", "chat"])
@pytest.mark.parametrize("stream", [False, True])
def test_llamacpp_raises_nested_error_response(method, stream):
    message = (
        "Field 'max_tokens': [json.exception.type_error.302] "
        "type must be number, but is null"
    )
    model = _new_fake_llamacpp_model(
        [
            {
                "error": {
                    "code": 400,
                    "message": message,
                    "type": "invalid_request_error",
                }
            }
        ]
    )

    with pytest.raises(Exception, match="type must be number, but is null") as exc_info:
        if method == "generate":
            result = model.generate("hi", {"stream": stream})
        else:
            result = model.chat([{"role": "user", "content": "hi"}], {"stream": stream})
        if stream:
            list(result)

    assert str(exc_info.value) == message


@pytest.mark.parametrize("method", ["generate", "chat"])
def test_llamacpp_does_not_forward_null_max_tokens(method):
    response = {
        "choices": [],
        "created": 123,
        "id": "completion-test",
        "model": "test-model",
        "object": "text_completion" if method == "generate" else "chat.completion",
        "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
    }
    model = _new_fake_llamacpp_model([response])

    if method == "generate":
        model.generate("hi", {"max_tokens": None})
    else:
        model.chat([{"role": "user", "content": "hi"}], {"max_tokens": None})

    assert "max_tokens" not in model._llm.requests[0]


@pytest.mark.parametrize("method", ["generate", "chat"])
def test_llamacpp_forwards_repetition_penalty_as_repeat_penalty(method):
    response = {
        "choices": [],
        "created": 123,
        "id": "completion-test",
        "model": "test-model",
        "object": "text_completion" if method == "generate" else "chat.completion",
        "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
    }
    model = _new_fake_llamacpp_model([response])

    if method == "generate":
        model.generate("hi", {"repetition_penalty": 1.3})
    else:
        model.chat([{"role": "user", "content": "hi"}], {"repetition_penalty": 1.3})

    # llama-server only reads ``repeat_penalty`` (tools/server/server-schema.cpp).
    request = model._llm.requests[0]
    assert request["repeat_penalty"] == 1.3
    assert "repetition_penalty" not in request


def test_llamacpp_chat_reparses_tool_call_from_reasoning_content():
    model = _new_fake_llamacpp_model(
        [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": (
                                "I should call the tool.\n\n"
                                "<tool_call>\n"
                                "<function=execute_python_code>\n"
                                "<parameter=code>\n"
                                "import random\n"
                                "random.randint(1, 100)\n"
                                "</parameter>\n"
                                "</function>\n"
                                "</tool_call>"
                            ),
                        },
                    }
                ],
                "created": 123,
                "id": "chatcmpl-test",
                "model": "test-model",
                "object": "chat.completion",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            }
        ]
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=False,
    )
    model.tool_parser = QwenToolParser()

    response = model.chat(
        [{"role": "user", "content": "run python"}],
        {
            "stream": False,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "execute_python_code",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        },
    )

    message = response["choices"][0]["message"]
    assert response["choices"][0]["finish_reason"] == "tool_calls"
    assert message["content"] == "I should call the tool.\n\n"
    assert message["tool_calls"][0]["function"]["name"] == "execute_python_code"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "code": "import random\nrandom.randint(1, 100)"
    }
    assert "reasoning_content" not in message


def test_llamacpp_chat_moves_reasoning_content_to_content_when_thinking_disabled():
    model = _new_fake_llamacpp_model(
        [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "visible answer",
                        },
                    }
                ],
                "created": 123,
                "id": "chatcmpl-test",
                "model": "test-model",
                "object": "chat.completion",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            }
        ]
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=False,
    )

    response = model.chat(
        [{"role": "user", "content": "hi"}],
        {"stream": False},
    )

    message = response["choices"][0]["message"]
    assert message["content"] == "visible answer"
    assert "reasoning_content" not in message


def _server_split_chunk(delta, finish_reason=None):
    return {
        "choices": [{"finish_reason": finish_reason, "index": 0, "delta": delta}],
        "created": 123,
        "id": "chatcmpl-test",
        "model": "test-model",
        "object": "chat.completion.chunk",
    }


# llama-server (reasoning_format=deepseek, its default) already returns the
# thinking in reasoning_content and only the answer in content.
@pytest.mark.parametrize("auto_insert_start_tag", [True, False])
@pytest.mark.parametrize("reasoning_content", [True, False])
@pytest.mark.parametrize("stream", [False, True])
def test_llamacpp_chat_keeps_reasoning_split_by_server(
    stream, reasoning_content, auto_insert_start_tag
):
    if stream:
        responses = [
            _server_split_chunk({"role": "assistant", "content": None}),
            _server_split_chunk({"reasoning_content": "Two plus two"}),
            _server_split_chunk({"reasoning_content": " is four."}),
            _server_split_chunk({"content": "The answer"}),
            _server_split_chunk({"content": " is 4."}),
            _server_split_chunk({}, "stop"),
        ]
    else:
        responses = [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "The answer is 4.",
                            "reasoning_content": "Two plus two is four.",
                        },
                    }
                ],
                "created": 123,
                "id": "chatcmpl-test",
                "model": "test-model",
                "object": "chat.completion",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            }
        ]
    model = _new_fake_llamacpp_model(responses)
    model.reasoning_parser = ReasoningParser(
        reasoning_content=reasoning_content,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        auto_insert_start_tag=auto_insert_start_tag,
    )

    response = model.chat(
        [{"role": "user", "content": "What is 2+2?"}], {"stream": stream}
    )

    if stream:
        content = reasoning = ""
        for chunk in response:
            for choice in chunk["choices"]:
                content += choice["delta"].get("content") or ""
                reasoning += choice["delta"].get("reasoning_content") or ""
    else:
        message = response["choices"][0]["message"]
        content = message["content"]
        reasoning = message.get("reasoning_content") or ""
    assert content == "The answer is 4."
    if reasoning_content:
        assert reasoning == "Two plus two is four."


def test_llamacpp_chat_still_parses_reasoning_left_in_content():
    model = _new_fake_llamacpp_model(
        [
            _server_split_chunk({"role": "assistant", "content": None}),
            _server_split_chunk({"content": "<think>"}),
            _server_split_chunk({"content": "Two plus two is four."}),
            _server_split_chunk({"content": "</think>"}),
            _server_split_chunk({"content": "The answer is 4."}),
            _server_split_chunk({}, "stop"),
        ]
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
    )

    content = reasoning = ""
    for chunk in model.chat(
        [{"role": "user", "content": "What is 2+2?"}], {"stream": True}
    ):
        for choice in chunk["choices"]:
            content += choice["delta"].get("content") or ""
            reasoning += choice["delta"].get("reasoning_content") or ""

    assert content == "The answer is 4."
    assert reasoning == "Two plus two is four."


# llama-server does not promise that reasoning comes first. Once it sends
# reasoning_content, the rest of the stream must not go through the parser.
@pytest.mark.parametrize("auto_insert_start_tag", [True, False])
def test_llamacpp_chat_stops_parsing_when_server_reasoning_arrives_late(
    auto_insert_start_tag,
):
    model = _new_fake_llamacpp_model(
        [
            _server_split_chunk({"role": "assistant", "content": None}),
            _server_split_chunk({"content": "Sure."}),
            _server_split_chunk({"reasoning_content": "Two plus two"}),
            _server_split_chunk({"reasoning_content": " is four."}),
            _server_split_chunk({"content": " The answer"}),
            _server_split_chunk({"content": " is 4."}),
            _server_split_chunk({}, "stop"),
        ]
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        auto_insert_start_tag=auto_insert_start_tag,
    )

    content = reasoning = ""
    for chunk in model.chat(
        [{"role": "user", "content": "What is 2+2?"}], {"stream": True}
    ):
        for choice in chunk["choices"]:
            content += choice["delta"].get("content") or ""
            reasoning += choice["delta"].get("reasoning_content") or ""

    # Text streamed before the switch has already been sent as the parser
    # labelled it; everything after it keeps the server's split.
    assert content.endswith(" The answer is 4.")
    assert reasoning.endswith("Two plus two is four.")
    assert "<think>" not in content + reasoning


def _collect_stream(response):
    content = reasoning = ""
    for chunk in response:
        for choice in chunk["choices"]:
            content += choice["delta"].get("content") or ""
            reasoning += choice["delta"].get("reasoning_content") or ""
    return content, reasoning


# A whitespace-only delta does not show whether llama-server split the
# thinking out, so the decision waits for real text and keeps the whitespace.
@pytest.mark.parametrize("reasoning_content", [True, False])
def test_llamacpp_chat_waits_past_leading_whitespace(reasoning_content):
    model = _new_fake_llamacpp_model(
        [
            _server_split_chunk({"role": "assistant", "content": None}),
            _server_split_chunk({"content": "\n"}),
            _server_split_chunk({"reasoning_content": "thought"}),
            _server_split_chunk({"content": "answer"}),
            _server_split_chunk({}, "stop"),
        ]
    )
    model.reasoning_parser = ReasoningParser(
        reasoning_content=reasoning_content,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        auto_insert_start_tag=True,
    )

    content, reasoning = _collect_stream(
        model.chat([{"role": "user", "content": "q"}], {"stream": True})
    )

    assert content == "\nanswer"
    if reasoning_content:
        assert reasoning == "thought"


class _BlockingToolCallServer:
    """Sends the first tool-call delta, then waits until the test has read it."""

    def __init__(self):
        self.release = threading.Event()
        self.timed_out = False

    def handle_chat_completions(self, data, callback):
        callback(_server_split_chunk({"role": "assistant", "content": None}))
        callback(
            _server_split_chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{"},
                        }
                    ]
                }
            )
        )
        self.timed_out = not self.release.wait(timeout=2)
        callback(
            _server_split_chunk(
                {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}
            )
        )
        callback(_server_split_chunk({}, "tool_calls"))


def test_llamacpp_chat_streams_tool_call_deltas_with_reasoning_parser():
    model = _new_fake_llamacpp_model([])
    server = _BlockingToolCallServer()
    model._llm = server
    model.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        model._executor = executor
        stream = model.chat([{"role": "user", "content": "q"}], {"stream": True})
        try:
            for chunk in stream:
                if any(c["delta"].get("tool_calls") for c in chunk["choices"]):
                    break
            # The first tool delta must arrive while the server still waits.
            assert not server.timed_out
        finally:
            server.release.set()
            for _ in stream:
                pass


class CarType(str, Enum):
    sedan = "sedan"
    suv = "SuV"
    truck = "Truck"
    coupe = "Coupe"


class CarDescription(BaseModel):
    brand: str
    model: str
    car_type: CarType


def _load_json_from_message(message: Any) -> Dict[str, Any]:
    def _strip_think(text: str) -> str:
        stripped = text.lstrip()
        if stripped.startswith("<think>"):
            if "</think>" in stripped:
                stripped = stripped.split("</think>", 1)[1]
            else:
                stripped = stripped.split("<think>", 1)[1]
        return stripped.lstrip()

    raw_content = message.content
    if isinstance(raw_content, str):
        return json.loads(_strip_think(raw_content))

    if isinstance(raw_content, list):
        text_blocks = []
        for block in raw_content:
            if isinstance(block, dict):
                if block.get("type") == "text" and "text" in block:
                    text_blocks.append(_strip_think(block["text"]))
                continue

            block_type = getattr(block, "type", None)
            block_text = getattr(block, "text", None)
            if block_type == "text" and block_text:
                text_blocks.append(_strip_think(block_text))

        if text_blocks:
            return json.loads("".join(text_blocks))

    pytest.fail(f"Unexpected message content format: {raw_content!r}")
    raise AssertionError("Unreachable")


def test_apply_response_format_sets_grammar(monkeypatch):
    fake_xllamacpp = SimpleNamespace(json_schema_to_grammar=lambda schema: "GRAMMAR")
    monkeypatch.setitem(sys.modules, "xllamacpp", fake_xllamacpp)

    cfg = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": ["a"],
                }
            },
        }
    }

    _apply_response_format(cfg)

    assert "response_format" not in cfg
    assert "json_schema" not in cfg
    assert cfg["grammar"] == "GRAMMAR"


def test_apply_response_format_handles_conversion_failure(monkeypatch):
    def _raise(_):
        raise ValueError("bad schema")

    fake_xllamacpp = SimpleNamespace(json_schema_to_grammar=_raise)
    monkeypatch.setitem(sys.modules, "xllamacpp", fake_xllamacpp)

    cfg = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "properties": {"b": {"type": "string"}},
                    "required": ["b"],
                }
            },
        }
    }

    _apply_response_format(cfg)

    assert "response_format" not in cfg
    assert cfg["json_schema"]["required"] == ["b"]
    assert "grammar" not in cfg


def test_apply_response_format_ignores_non_schema(monkeypatch):
    cfg = {"response_format": {"type": "json_object"}}
    _apply_response_format(cfg)
    assert "grammar" not in cfg
    assert "json_schema" not in cfg


def test_llamacpp_chat_forwards_json_object_response_format():
    response = {
        "choices": [],
        "created": 123,
        "id": "chatcmpl-test",
        "model": "test-model",
        "object": "chat.completion",
        "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
    }
    model = _new_fake_llamacpp_model([response])

    model.chat(
        [{"role": "user", "content": "hi"}],
        {"response_format": {"type": "json_object"}},
    )

    # llama-server's oaicompat_chat_params_parse turns json_object into a
    # {"type": "object"} schema constraint, so the field must reach it.
    assert model._llm.requests[0]["response_format"] == {"type": "json_object"}


def test_apply_response_format_uses_real_xllamacpp_if_available():
    if importlib.util.find_spec("xllamacpp") is None:
        pytest.skip("xllamacpp not installed")
    xllamacpp = importlib.import_module("xllamacpp")
    if not hasattr(xllamacpp, "json_schema_to_grammar"):
        pytest.skip("xllamacpp does not expose json_schema_to_grammar")

    cfg = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "properties": {"c": {"type": "integer"}},
                    "required": ["c"],
                }
            },
        }
    }

    _apply_response_format(cfg)

    assert "response_format" not in cfg
    # Real xllamacpp should prefer grammar to avoid passing both
    assert "json_schema" not in cfg
    assert "grammar" in cfg and cfg["grammar"]


@pytest.mark.platform_slow
def test_llamacpp_qwen3_json_schema(setup):
    endpoint, _ = setup
    client = Client(endpoint)
    model_uid = client.launch_model(
        model_name="qwen3",
        model_engine="llama.cpp",
        model_size_in_billions="0_6",
        model_format="ggufv2",
        quantization="Q4_K_M",
        n_gpu=None,
    )

    try:
        api_client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
        completion = api_client.chat.completions.create(
            model=model_uid,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Generate a JSON containing the brand, model, and car_type of"
                        " an iconic 90s car."
                    ),
                }
            ],
            temperature=0,
            max_tokens=128,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "car-description",
                    "schema": CarDescription.model_json_schema(),
                },
            },
        )

        parsed = _load_json_from_message(completion.choices[0].message)
        car_description = CarDescription.model_validate(parsed)
        assert car_description.brand
        assert car_description.model
    finally:
        if model_uid is not None:
            client.terminate_model(model_uid)


@pytest.mark.parametrize("reasoning_content", [True, False])
@pytest.mark.parametrize("tool_first", [True, False])
def test_server_split_never_inserts_think_tag(reasoning_content, tool_first):
    chunks = [_server_split_chunk({"role": "assistant"})]
    if tool_first:
        chunks.append(_server_split_chunk({"tool_calls": [{"index": 0, "id": "a"}]}))
    chunks.extend(
        [
            _server_split_chunk(
                {"reasoning_content": "thought" if tool_first else "\n"}
            ),
            _server_split_chunk({"content": "answer"}),
            _server_split_chunk({}, "stop"),
        ]
    )
    model = _new_fake_llamacpp_model(chunks)
    model.reasoning_parser = ReasoningParser(
        reasoning_content, "<think>", "</think>", auto_insert_start_tag=True
    )
    content, _ = _collect_stream(
        model.chat([{"role": "user", "content": "q"}], {"stream": True})
    )
    assert content == "answer"
