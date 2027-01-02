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

# CI: linux

from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from ....scheduler.request import InferenceRequest
from ..chatglm import ChatglmPytorchChatModel


def _completion_chunk(text, finish_reason=None, usage=None):
    chunk = {
        "id": "cmpl-test",
        "object": "text_completion",
        "created": 1,
        "model": "chatglm-test",
        "choices": [
            {
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["choices"] = []
        chunk["usage"] = usage
    return chunk


def test_chatglm_stream_include_usage_ends_with_usage_only_chunk():
    request = InferenceRequest(
        [{"role": "user", "content": "hi"}],
        object(),
        False,
        "chat",
        {"stream": True},
    )
    request.sanitized_generate_config = {"stream_options": {"include_usage": True}}
    request.stopped = True
    request.finish_reason = "length"
    usage = {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }
    request.completion = [
        "<bos_stream>",
        _completion_chunk("answer"),
        _completion_chunk("", finish_reason="length"),
        "<eos_stream>",
        _completion_chunk(None, usage=usage),
    ]
    request.outputs = ["answer", "<eos_stream>"]

    model = object.__new__(ChatglmPytorchChatModel)
    model.handle_chat_result_streaming(request)

    assert request.completion[-2]["choices"][0]["finish_reason"] == "length"
    assert request.completion[-1]["choices"] == []
    assert request.completion[-1]["usage"] == usage


@pytest.mark.parametrize("stream_options", [{}, {"include_obfuscation": False}])
def test_chatglm_chat_stream_options_without_include_usage(stream_options):
    model = object.__new__(ChatglmPytorchChatModel)
    model.model_uid = "chatglm-test"
    model.model_family = SimpleNamespace(model_name="glm4-chat", chat_template=None)
    model._model = SimpleNamespace(device="cpu")
    model._tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: BatchEncoding(
            {"input_ids": torch.tensor([[1, 2, 3]])}
        )
    )
    model.reasoning_parser = model.tool_parser = None
    model._stream_chat = lambda *args, **kwargs: (text for text in ["hello"])

    chunks = list(
        model.chat(
            [{"role": "user", "content": "hi"}],
            {"stream": True, "stream_options": stream_options},
        )
    )

    assert all(chunk["choices"] for chunk in chunks)
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert text == "hello"


def _render_glm4_prompt(messages, generate_config):
    from ... import BUILTIN_LLM_FAMILIES

    model = object.__new__(ChatglmPytorchChatModel)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "glm4-chat"
    )
    model.reasoning_parser = None
    model._tokenizer = None
    model._context_length = 8192

    request = InferenceRequest(messages, None, True, "chat", generate_config)
    request.sanitized_generate_config = {"max_tokens": 16, "stream_interval": 1}
    model.prepare_batch_inference([request])

    assert request.error_msg is None
    return request.full_prompt


_WEATHER_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "description": "Weather", "parameters": {}},
}


@pytest.mark.parametrize(
    "generate_config",
    [
        {},
        {"tools": [_WEATHER_TOOL]},
        {"tools": [_WEATHER_TOOL], "tool_choice": "none"},
        {"tools": [_WEATHER_TOOL], "tool_choice": "auto"},
    ],
)
def test_glm4_prompt_keeps_system_message_once(generate_config):
    prompt = _render_glm4_prompt(
        [
            {"role": "system", "content": "Always answer in French."},
            {"role": "user", "content": "Weather in Paris?"},
        ],
        generate_config,
    )

    assert prompt.count("<|system|>\nAlways answer in French.") == 1
    assert ("## get_weather" in prompt) == ("tools" in generate_config)
    assert prompt.endswith("<|user|>\nWeather in Paris?<|assistant|>")


def test_glm4_prompt_keeps_multiline_reply_in_one_turn():
    prompt = _render_glm4_prompt(
        [
            {"role": "user", "content": "Name two fruits."},
            {"role": "assistant", "content": "Sure:\n\n- apple\n- pear"},
            {"role": "user", "content": "One more."},
        ],
        {},
    )

    assert prompt.endswith(
        "<|user|>\nName two fruits."
        "<|assistant|>\nSure:\n\n- apple\n- pear"
        "<|user|>\nOne more.<|assistant|>"
    )
