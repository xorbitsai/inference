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


def _model():
    model = object.__new__(PytorchChatModel)
    model.model_family = _family()
    model.model_uid = "test-0"
    model.tool_parser = QwenToolParser()
    model.reasoning_parser = None
    return model


def _request(stream):
    req = InferenceRequest("prompt", None, stream, "chat", {})
    req.tools = TOOLS
    req.stopped = True
    req.previous_texts = [""]
    req.extra_kwargs = {}
    req.sanitized_generate_config = {}
    return req


def test_streamed_tool_calls_are_parsed():
    """Streamed chat output with tools goes through the tool parser, like the
    non-streaming response."""
    model = _model()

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
