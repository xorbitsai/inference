# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from ....scheduler.request import InferenceRequest
from ...tool_parsers.qwen_tool_parser import QwenToolParser
from ...utils import generate_completion, generate_completion_chunk
from ..core import PytorchChatModel
from .test_chunked_prefill import _family

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]
PIECES = [
    "<tool_call>\n",
    '{"name": "get_weather", ',
    '"arguments": {"city": "Paris"}}',
    "\n</tool_call>",
]


def _model(reasoning_content=False):
    model = object.__new__(PytorchChatModel)
    model.model_family = _family()
    model.model_uid = "test-0"
    model.tool_parser = QwenToolParser()
    # As load() does, also for families without reasoning tags.
    model.prepare_parse_reasoning_content(reasoning_content)
    return model


def _request(stream):
    req = InferenceRequest("prompt", None, stream, "chat", {})
    req.tools = TOOLS
    req.stopped = True
    req.previous_texts = [""]
    req.extra_kwargs = {}
    req.sanitized_generate_config = {}
    return req


@pytest.mark.parametrize("reasoning_content", [False, True])
def test_streamed_tool_calls_are_parsed(reasoning_content):
    """Streamed chat output with tools goes through the tool parser, like the
    non-streaming response."""
    model = _model(reasoning_content)

    non_stream = _request(False)
    non_stream.completion = [
        generate_completion("test-0", "".join(PIECES), 3, 8, 11, "stop")
    ]
    model.handle_chat_result_non_streaming(non_stream)
    message = non_stream.completion[0]["choices"][0]["message"]
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["get_weather"]

    stream = _request(True)
    stream.completion = ["<bos_stream>"]
    stream.completion += [
        generate_completion_chunk(piece, None, "id1", "test-0", 3, i + 1, 4 + i)
        for i, piece in enumerate(PIECES)
    ]
    stream.completion.append(
        generate_completion_chunk(
            "", "stop", "id1", "test-0", 3, 8, 11, has_content=False
        )
    )
    stream.completion.append("<eos_stream>")
    model.handle_chat_result_streaming(stream)

    content = ""
    calls = {}
    finish_reason = None
    for chunk in stream.completion:
        for choice in chunk["choices"]:
            delta = choice["delta"]
            content += delta.get("content") or ""
            for call in delta.get("tool_calls") or []:
                state = calls.setdefault(call["index"], {"name": "", "arguments": ""})
                function = call.get("function") or {}
                state["name"] += function.get("name") or ""
                state["arguments"] += function.get("arguments") or ""
            if choice["finish_reason"] is not None:
                finish_reason = choice["finish_reason"]

    assert "<tool_call>" not in content
    assert list(calls.values()) == [
        {"name": "get_weather", "arguments": '{"city": "Paris"}'}
    ]
    assert finish_reason == "tool_calls"


def test_inline_thinking_does_not_dispatch_example_call():
    from ...reasoning_parser import ReasoningParser

    for real_call in (False, True):
        model = _model()
        model.reasoning_parser = ReasoningParser(False, "<think>", "</think>")
        req = _request(True)
        pieces = ["<think>maybe use ", *PIECES, "</think>No call needed."]
        if real_call:
            pieces.extend(PIECES)
        chunks = []
        for i, piece in enumerate([*pieces, ""]):
            req.stopped = not piece
            req.completion = ["<bos_stream>"] if i == 0 else []
            req.completion.append(
                generate_completion_chunk(
                    piece, None if piece else "stop", "id", "test-0", 3, i + 1, i + 4
                )
            )
            if not piece:
                req.completion.append("<eos_stream>")
            model.handle_chat_result_streaming(req)
            chunks.extend(req.completion)
        choices = [c for chunk in chunks for c in chunk["choices"]]
        content = "".join(c["delta"].get("content") or "" for c in choices)
        assert "<think>maybe use " + "".join(PIECES) + "</think>" in content
        names = [
            call["function"]["name"]
            for c in choices
            for call in c["delta"].get("tool_calls", [])
            if call.get("function", {}).get("name")
        ]
        assert names == (["get_weather"] if real_call else [])
        assert choices[-1]["finish_reason"] == ("tool_calls" if real_call else "stop")
