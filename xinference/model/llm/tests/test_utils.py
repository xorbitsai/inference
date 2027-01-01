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

import asyncio
import json
import re
from copy import deepcopy
from types import SimpleNamespace
from typing import Optional

import pytest

from ....types import ChatCompletion
from ..core import chat_context_var
from ..reasoning_parser import ReasoningParser
from ..tool_parsers.deepseek_v4_tool_parser import DeepseekV4ToolParser
from ..tool_parsers.glm4_tool_parser import Glm4ToolParser
from ..tool_parsers.llama3_tool_parser import Llama3ToolParser
from ..tool_parsers.qwen_tool_parser import QwenToolParser
from ..utils import ChatModelMixin, generate_completion_chunk


@pytest.fixture(autouse=True)
def reset_chat_context_var():
    token = chat_context_var.set({})
    try:
        yield
    finally:
        chat_context_var.reset(token)


def test_is_valid_model_name():
    from ...utils import is_valid_model_name

    assert is_valid_model_name("foo")
    assert is_valid_model_name("foo-bar")
    assert is_valid_model_name("foo_bar")
    assert is_valid_model_name("123")
    assert is_valid_model_name("foo@bar")
    assert is_valid_model_name("_foo")
    assert is_valid_model_name("-foo")
    assert is_valid_model_name("my.model.v2")
    assert not is_valid_model_name("foo bar")
    assert not is_valid_model_name("foo/bar")
    assert not is_valid_model_name("foo\\bar")
    assert not is_valid_model_name("..\\..\\evil")
    assert not is_valid_model_name(".")
    assert not is_valid_model_name("..")
    assert not is_valid_model_name("   ")
    assert not is_valid_model_name("foo\n")
    assert not is_valid_model_name("foo\r\n")
    assert not is_valid_model_name("\n")
    assert not is_valid_model_name("")


def filter_ids_and_created(data):
    if isinstance(data, list):
        return [filter_ids_and_created(item) for item in data]
    elif isinstance(data, dict):
        return {
            k: filter_ids_and_created(v)
            for k, v in data.items()
            if k not in ["id", "created"]
        }
    return data


@pytest.mark.parametrize(
    "usage",
    [
        {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
        },
        SimpleNamespace(
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
        ),
        SimpleNamespace(
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1),
        ),
        SimpleNamespace(
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            prompt_tokens_details=SimpleNamespace(
                model_dump=lambda: None, cached_tokens=1
            ),
        ),
    ],
)
def test_sanitize_usage_accepts_dict_and_object(usage):
    expected = {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }
    if getattr(usage, "prompt_tokens_details", None) is not None:
        expected["prompt_tokens_details"] = {"cached_tokens": 1}
    assert ChatModelMixin._sanitize_usage(usage) == expected


def test_sanitize_usage_accepts_openai_completion_usage():
    pytest.importorskip("openai")
    from openai.types.completion_usage import CompletionUsage as OpenAICompletionUsage

    usage = OpenAICompletionUsage(
        prompt_tokens=3,
        completion_tokens=2,
        total_tokens=5,
    )

    assert ChatModelMixin._sanitize_usage(usage) == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }


@pytest.mark.parametrize("usage", [None, {}, SimpleNamespace()])
def test_sanitize_usage_rejects_empty_or_incomplete_usage(usage):
    assert ChatModelMixin._sanitize_usage(usage) is None


def test_sync_tool_chunks_first_choice_keeps_assistant_role(monkeypatch):
    mixin = ChatModelMixin()
    mixin.reasoning_parser = None
    mixin.model_family = "test-family"
    mixin.model_uid = "test-model"
    ensure_roles = []

    def to_chat_chunk(completion_chunk, reasoning_parser, previous_texts, ensure_role):
        ensure_roles.append(ensure_role)
        return {
            "choices": [
                {
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": None,
                    "logprobs": None,
                }
            ]
        }

    monkeypatch.setattr(mixin, "_to_chat_completion_chunk", to_chat_chunk)
    monkeypatch.setattr(
        mixin, "_split_reasoning_tool_chunk", lambda chunk: (chunk, None)
    )
    monkeypatch.setattr(
        mixin,
        "_get_usage_chat_completion_chunk",
        lambda chunk, fallback: {"choices": [], "usage": chunk["usage"]},
    )

    chunks = [
        {"choices": [], "usage": {"total_tokens": 1}},
        {"choices": [{"delta": {"content": "hello"}}]},
    ]
    results = list(mixin._to_tool_completion_chunks(iter(chunks)))

    assert len(results) == 2
    assert ensure_roles == [True]


@pytest.mark.asyncio
async def test_async_tool_chunks_increment_role_after_reasoning_only_chunk(
    monkeypatch,
):
    mixin = ChatModelMixin()
    mixin.reasoning_parser = None
    mixin.model_family = "test-family"
    mixin.model_uid = "test-model"
    ensure_roles = []

    def to_chat_chunk(completion_chunk, reasoning_parser, previous_texts, ensure_role):
        ensure_roles.append(ensure_role)
        return {
            "choices": [
                {
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": completion_chunk["reasoning_content"],
                        "content": None,
                    },
                    "finish_reason": None,
                    "logprobs": None,
                }
            ]
        }

    monkeypatch.setattr(mixin, "_to_chat_completion_chunk", to_chat_chunk)
    monkeypatch.setattr(
        mixin, "_split_reasoning_tool_chunk", lambda chunk: (chunk, None)
    )

    async def chunks():
        yield {"choices": [{}], "reasoning_content": "first"}
        yield {"choices": [{}], "reasoning_content": "second"}

    results = [
        chunk async for chunk in mixin._async_to_tool_completion_chunks(chunks())
    ]

    assert len(results) == 2
    assert ensure_roles == [True, False]


@pytest.mark.asyncio
async def test_async_chat_chunks_first_choice_keeps_role_after_usage_chunk():
    async def chunks():
        yield {
            "choices": [],
            "usage": SimpleNamespace(
                prompt_tokens=3,
                completion_tokens=2,
                total_tokens=5,
            ),
        }
        yield {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 123,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "text": "hello",
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
        }

    results = [
        chunk
        async for chunk in ChatModelMixin._async_to_chat_completion_chunks(chunks())
    ]

    assert results[0]["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }
    assert results[1]["choices"][0]["delta"]["role"] == "assistant"


def test_to_chat_completion_chunks_usage_only_chunk_without_metadata():
    chunks = [
        {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 123,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "text": "hello",
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
        },
        {
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            }
        },
    ]

    results = list(ChatModelMixin._to_chat_completion_chunks(iter(chunks)))

    assert results[-1] == {
        "id": "chatcmpl-test",
        "model": "test-model",
        "created": 123,
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
        },
    }


@pytest.mark.parametrize("stream_mode", ["sync", "async"])
@pytest.mark.parametrize("chunk_format", ["text_completion", "chat.completion.chunk"])
@pytest.mark.parametrize(
    "scenario", ["plain-content", "tool", "content-then-tool", "reasoning-then-tool"]
)
async def test_stream_chunks_keep_completion_id(stream_mode, chunk_format, scenario):
    mixin = ChatModelMixin()
    mixin.model_uid = "test-model"
    mixin.model_family = None
    mixin.tool_parser = QwenToolParser() if scenario != "plain-content" else None
    mixin.reasoning_parser = (
        ReasoningParser(True, "<think>", "</think>", auto_insert_start_tag=False)
        if scenario == "reasoning-then-tool"
        else None
    )
    if scenario == "plain-content":
        texts = ["Hello", " world"]
    else:
        texts = [
            '<tool_call>\n{"name": "get_weather", "arguments":',
            '{"city": "Beijing"}}\n</tool_call>',
            '<tool_call>\n{"name": "get_weather", "arguments":',
            '{"city": "Shanghai"}}\n</tool_call>',
        ]
        if scenario == "content-then-tool":
            texts.insert(0, "Let me check. ")
        elif scenario == "reasoning-then-tool":
            texts[:0] = ["<think>", "need the tool", "</think>Let me check. "]
    base = {
        "id": (
            "cmpl-engine-stream-1"
            if chunk_format == "text_completion"
            else "chatcmpl-engine-stream-1"
        ),
        "object": chunk_format,
        "model": "test-model",
        "created": 123,
    }
    chunks = []
    for text in texts + [""]:
        choice = {
            "index": 0,
            "finish_reason": "stop" if len(chunks) == len(texts) else None,
        }
        if chunk_format == "text_completion":
            choice["text"] = text
        else:
            choice["delta"] = {"content": text}
        chunks.append({**base, "choices": [choice]})
    usage = {"prompt_tokens": 3, "completion_tokens": len(texts)}
    usage["total_tokens"] = sum(usage.values())
    # Exercise the fallback identity for a usage chunk without engine metadata.
    chunks.append({"choices": [], "usage": usage})

    if stream_mode == "sync":
        if mixin.tool_parser:
            results = list(mixin._to_tool_completion_chunks(iter(chunks)))
        else:
            results = list(mixin._to_chat_completion_chunks(iter(chunks)))
    else:

        async def source():
            for chunk in chunks:
                yield chunk

        if mixin.tool_parser:
            stream = mixin._async_to_tool_completion_chunks(source())
        else:
            stream = mixin._async_to_chat_completion_chunks(source())
        results = [chunk async for chunk in stream]

    assert results[-1]["choices"] == []
    assert results[-1]["usage"] == usage
    assert results[-2]["choices"][0]["finish_reason"] == (
        "tool_calls" if mixin.tool_parser else "stop"
    )
    deltas = [choice["delta"] for chunk in results for choice in chunk["choices"]]
    if mixin.tool_parser:
        call_ids = [
            call["id"]
            for delta in deltas
            for call in delta.get("tool_calls", [])
            if "id" in call
        ]
        assert len(call_ids) == len(set(call_ids)) == 2
        assert "chatcmpl-engine-stream-1" not in call_ids
    else:
        assert "".join(delta.get("content") or "" for delta in deltas) == "Hello world"
    if mixin.reasoning_parser:
        assert (
            "".join(delta.get("reasoning_content") or "" for delta in deltas)
            == "need the tool"
        )
    assert {chunk["id"] for chunk in results} == {"chatcmpl-engine-stream-1"}


@pytest.mark.parametrize("chunk_id", ["engine-stream-1", "cmpl-engine-stream-1"])
def test_post_process_completion_chunk_keeps_chatglm_explicit_id(chunk_id):
    mixin = ChatModelMixin()
    mixin.tool_parser = Glm4ToolParser()
    base = {"id": chunk_id, "model": "test-model", "created": 123}
    results = mixin._get_first_chat_completion_chunk(
        {**base, "choices": [{"text": "", "index": 0, "finish_reason": None}]}
    )
    tool_chunk = mixin._post_process_completion_chunk(
        None,
        "test-model",
        {
            "id": "chatcmpl-ignored",
            "object": "chat.completion.chunk",
            "name": "get_weather",
            "arguments": '{"city": "Beijing"}',
            "choices": [{}],
        },
        chunk_id=chunk_id,
    )
    assert tool_chunk is not None
    assert tool_chunk["choices"][0]["delta"]["tool_calls"][0]["id"] != tool_chunk["id"]
    results.append(tool_chunk)
    results.append(
        mixin._get_usage_chat_completion_chunk(
            {
                **base,
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            }
        )
    )
    assert {chunk["id"] for chunk in results} == {"chat" + chunk_id}


def test_to_chat_completion_propagates_logprobs():
    # Regression for #1911 / #3553: /v1/chat/completions silently returned
    # logprobs: null even when the engine produced them. The chat builder must
    # propagate the source Completion choice's logprobs onto the chat choice.
    from ....types import (
        Completion,
        CompletionChoice,
        CompletionLogprobs,
        CompletionUsage,
    )

    logprobs = CompletionLogprobs(
        text_offset=[0, 5],
        token_logprobs=[None, -0.1],
        tokens=["Hello", " world"],
        top_logprobs=[None, {" world": -0.2}],
    )
    completion = Completion(
        id="cmpl-1",
        object="text_completion",
        created=123,
        model="test-model",
        choices=[
            CompletionChoice(
                text="Hello world",
                index=0,
                logprobs=logprobs,
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )

    chat = ChatModelMixin._to_chat_completion(completion)

    assert chat["choices"][0]["logprobs"] is not None
    # Chat completions carry the chat ``content[]`` logprobs shape (token/bytes/
    # logprob/top_logprobs), not the legacy parallel-list shape, so openai-python
    # parses ``choice.logprobs.content`` instead of dropping it as extra fields.
    assert chat["choices"][0]["logprobs"] == {
        # The first token's legacy logprob is None (not computed), so it is
        # omitted from content[] rather than emitted with a null logprob —
        # openai-python rejects null (see test_chat_logprobs_parse_openai).
        "content": [
            {
                "token": " world",
                "bytes": [32, 119, 111, 114, 108, 100],
                "logprob": -0.1,
                "top_logprobs": [
                    {
                        "token": " world",
                        "bytes": [32, 119, 111, 114, 108, 100],
                        "logprob": -0.2,
                    }
                ],
            },
        ]
    }


def test_to_chat_completion_chunks_propagates_logprobs():
    # Streaming counterpart: the chat chunk choice must carry the source
    # CompletionChunk choice's logprobs instead of dropping them.
    from ....types import CompletionChoice, CompletionChunk, CompletionLogprobs

    logprobs = CompletionLogprobs(
        text_offset=[0, 5],
        token_logprobs=[None, -0.1],
        tokens=["Hello", " world"],
        top_logprobs=[None, {" world": -0.2}],
    )
    chunk = CompletionChunk(
        id="cmpl-2",
        object="text_completion",
        created=123,
        model="test-model",
        choices=[
            CompletionChoice(
                text="Hello", index=0, logprobs=logprobs, finish_reason=None
            )
        ],
    )

    results = list(ChatModelMixin._to_chat_completion_chunks(iter([chunk])))

    assert results, "expected at least one chat chunk"
    assert results[0]["choices"][0]["logprobs"] is not None
    # Streaming chat chunks carry the chat ``content[]`` logprobs shape, converted
    # from the legacy parallel-list shape the engine emits.
    assert results[0]["choices"][0]["logprobs"] == {
        # The first token's legacy logprob is None -> omitted from content[]
        # (see test_chat_logprobs_parse_openai); only the known-logprob token
        # survives, in the chat content[] shape.
        "content": [
            {
                "token": " world",
                "bytes": [32, 119, 111, 114, 108, 100],
                "logprob": -0.1,
                "top_logprobs": [
                    {
                        "token": " world",
                        "bytes": [32, 119, 111, 114, 108, 100],
                        "logprob": -0.2,
                    }
                ],
            },
        ]
    }


def test_chat_logprobs_parse_openai():
    # Regression for the openai-python validation failure qinxuye reproduced with
    # 1.99.9: ``ChatCompletionTokenLogprob.logprob`` is non-nullable, so a chat
    # logprobs ``content[]`` entry must never carry ``null``. The converter now
    # skips tokens whose legacy ``token_logprobs`` entry is ``None`` instead of
    # emitting a null logprob; assert every emitted entry parses through the
    # OpenAI client model.
    pytest.importorskip("openai")
    from openai.types.chat.chat_completion_token_logprob import (
        ChatCompletionTokenLogprob,
    )

    from ....types import (
        Completion,
        CompletionChoice,
        CompletionLogprobs,
        CompletionUsage,
    )

    # token_logprobs[0] is None (the legacy first-token case). The converter must
    # drop that token rather than emit ``logprob: None``.
    logprobs = CompletionLogprobs(
        text_offset=[0, 5],
        token_logprobs=[None, -0.1],
        tokens=["Hello", " world"],
        top_logprobs=[None, {" world": -0.2}],
    )
    completion = Completion(
        id="cmpl-1",
        object="text_completion",
        created=123,
        model="test-model",
        choices=[
            CompletionChoice(
                text="Hello world",
                index=0,
                logprobs=logprobs,
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )

    chat = ChatModelMixin._to_chat_completion(completion)
    content = chat["choices"][0]["logprobs"]["content"]
    assert content, "content[] must not be empty when a known-logprob token exists"
    # No entry carries a null logprob, and the None-logprob first token is dropped.
    assert [e["token"] for e in content] == [" world"]
    for entry in content:
        # Must parse through the OpenAI client model without raising — the exact
        # gate that was failing ("logprob: Input should be a valid number").
        ChatCompletionTokenLogprob(**entry)


class _NoOpToolParser:
    """Minimal tool-parser stub: reports no tool calls so the tool post-processors
    take the content-preserving branch while still exercising the logprobs path
    (the real parsers are heavy to construct in a unit test)."""

    def extract_tool_calls(self, text):  # non-streaming
        return []

    def extract_tool_calls_streaming(
        self, previous_texts, current_text, delta_text
    ):  # streaming; returns (content, func, args)
        return (delta_text or "", None, None)


class _MultiToolParser:
    def extract_tool_calls_streaming(self, previous_texts, current_text, delta_text):
        return [
            (None, "get_weather", {"city": "Beijing"}),
            (None, "get_time", {"timezone": "UTC+8"}),
            (" tail", None, None),
        ]


class _IndexedToolParser:
    def extract_tool_calls_streaming(self, previous_texts, current_text, delta_text):
        if not delta_text:
            return None
        if delta_text == " gap":
            return (delta_text, None, None)
        if current_text == "first":
            return (None, "first", {}, 0)
        return (None, "second", {}, 1)


class _IncrementalToolParser:
    def extract_tool_calls_streaming(self, previous_texts, current_text, delta_text):
        if current_text == "start":
            return (None, "get_weather", None, 0)
        return (None, "get_weather", {"city": "Beijing"}, 0)


class _SequentialToolParser:
    def extract_tool_calls_streaming(self, previous_texts, current_text, delta_text):
        if not delta_text:
            return None
        return (None, delta_text, {})


class _InterleavedIncrementalToolParser:
    def extract_tool_calls_streaming(self, previous_texts, current_text, delta_text):
        events = {
            "call0-start": (None, "get_weather", None, 0),
            "call1-start": (None, "get_time", None, 1),
            "call0-complete": (None, "get_weather", {"city": "Beijing"}, 0),
            "call1-complete": (None, "get_time", {"timezone": "UTC+8"}, 1),
        }
        return events[delta_text]


def test_post_process_completion_chunk_supports_multiple_tool_calls():
    mixin = ChatModelMixin()
    mixin.tool_parser = _MultiToolParser()
    result = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {
                    "delta": {"content": "tool output"},
                    "finish_reason": None,
                    "logprobs": None,
                }
            ]
        },
        previous_texts=[""],
    )

    assert result is not None
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["delta"]["content"] == " tail"
    tool_calls = choice["delta"]["tool_calls"]
    assert [call["index"] for call in tool_calls] == [0, 1]
    assert all(call["id"].startswith("call_") for call in tool_calls)
    assert all(call["type"] == "function" for call in tool_calls)
    assert [
        (call["function"]["name"], call["function"]["arguments"]) for call in tool_calls
    ] == [
        ("get_weather", '{"city": "Beijing"}'),
        ("get_time", '{"timezone": "UTC+8"}'),
    ]


def test_post_process_completion_chunk_indexes_tool_calls_across_chunks():
    mixin = ChatModelMixin()
    mixin.tool_parser = _SequentialToolParser()
    previous_texts = [""]
    tool_call_state = {"seen": False, "next_index": 0}
    streamed_calls = []

    for name in ["first", "second"]:
        result = mixin._post_process_completion_chunk(
            "test-family",
            "test-model",
            {
                "choices": [
                    {
                        "delta": {"content": name},
                        "finish_reason": None,
                        "logprobs": None,
                    }
                ]
            },
            previous_texts=previous_texts,
            tool_call_state=tool_call_state,
        )
        assert result is not None
        streamed_calls.extend(result["choices"][0]["delta"]["tool_calls"])

    final = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {"delta": {"content": ""}, "finish_reason": "stop", "logprobs": None}
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )

    assert final is not None
    assert [call["index"] for call in streamed_calls] == [0, 1]
    assert [call["function"]["name"] for call in streamed_calls] == [
        "first",
        "second",
    ]
    assert final["choices"][0]["finish_reason"] == "tool_calls"
    assert final["choices"][0]["delta"]["tool_calls"] == []


def test_post_process_completion_chunk_preserves_absolute_tool_call_index():
    mixin = ChatModelMixin()
    mixin.tool_parser = _IndexedToolParser()
    previous_texts = [""]
    tool_call_state = {"seen": False}

    first = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {"delta": {"content": "first"}, "finish_reason": None, "logprobs": None}
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )
    gap = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {"delta": {"content": " gap"}, "finish_reason": None, "logprobs": None}
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )
    second = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {
                    "delta": {"content": " second"},
                    "finish_reason": None,
                    "logprobs": None,
                }
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )
    final = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {"delta": {"content": ""}, "finish_reason": "stop", "logprobs": None}
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )

    assert first is not None
    assert gap is not None
    assert second is not None
    assert final is not None
    assert first["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
    assert gap["choices"][0]["delta"]["tool_calls"] == []
    assert gap["choices"][0]["delta"]["content"] == " gap"
    assert second["choices"][0]["delta"]["tool_calls"][0]["index"] == 1
    assert first["choices"][0]["finish_reason"] is None
    assert gap["choices"][0]["finish_reason"] is None
    assert second["choices"][0]["finish_reason"] is None
    assert final["choices"][0]["finish_reason"] == "tool_calls"


def test_post_process_completion_chunk_emits_incremental_metadata_once():
    mixin = ChatModelMixin()
    mixin.tool_parser = _IncrementalToolParser()
    previous_texts = [""]
    tool_call_state = {"seen": False}

    first = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {"delta": {"content": "start"}, "finish_reason": None, "logprobs": None}
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )
    complete = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {
                    "delta": {"content": " complete"},
                    "finish_reason": None,
                    "logprobs": None,
                }
            ]
        },
        previous_texts=previous_texts,
        tool_call_state=tool_call_state,
    )

    assert first is not None
    assert complete is not None
    first_call = first["choices"][0]["delta"]["tool_calls"][0]
    complete_call = complete["choices"][0]["delta"]["tool_calls"][0]
    assert first_call["id"] == tool_call_state["call_ids"][0]
    assert first_call["type"] == "function"
    assert first_call["function"] == {"name": "get_weather", "arguments": ""}
    assert "id" not in complete_call
    assert "type" not in complete_call
    assert complete_call["function"] == {"arguments": '{"city": "Beijing"}'}
    assert tool_call_state["sent_metadata"] == {0}


def test_post_process_completion_chunk_tracks_metadata_per_tool_call_index():
    mixin = ChatModelMixin()
    mixin.tool_parser = _InterleavedIncrementalToolParser()
    previous_texts = [""]
    tool_call_state = {"seen": False}

    def process(delta_text):
        result = mixin._post_process_completion_chunk(
            "test-family",
            "test-model",
            {
                "choices": [
                    {
                        "delta": {"content": delta_text},
                        "finish_reason": None,
                        "logprobs": None,
                    }
                ]
            },
            previous_texts=previous_texts,
            tool_call_state=tool_call_state,
        )
        assert result is not None
        return result["choices"][0]["delta"]["tool_calls"][0]

    first_call0 = process("call0-start")
    first_call1 = process("call1-start")
    complete_call0 = process("call0-complete")
    complete_call1 = process("call1-complete")

    assert first_call0["index"] == 0
    assert first_call1["index"] == 1
    assert first_call0["id"] != first_call1["id"]
    assert first_call0["type"] == first_call1["type"] == "function"
    assert first_call0["function"] == {"name": "get_weather", "arguments": ""}
    assert first_call1["function"] == {"name": "get_time", "arguments": ""}

    assert complete_call0 == {
        "index": 0,
        "function": {"arguments": '{"city": "Beijing"}'},
    }
    assert complete_call1 == {
        "index": 1,
        "function": {"arguments": '{"timezone": "UTC+8"}'},
    }
    assert tool_call_state["call_ids"] == {
        0: first_call0["id"],
        1: first_call1["id"],
    }
    assert tool_call_state["sent_names"] == {0, 1}
    assert tool_call_state["sent_metadata"] == {0, 1}


def test_post_process_completion_chunk_preserves_length_finish_reason():
    mixin = ChatModelMixin()
    mixin.tool_parser = _IndexedToolParser()

    result = mixin._post_process_completion_chunk(
        "test-family",
        "test-model",
        {
            "choices": [
                {
                    "delta": {"content": ""},
                    "finish_reason": "length",
                    "logprobs": None,
                }
            ]
        },
        previous_texts=["first"],
        tool_call_state={"seen": True},
    )

    assert result is not None
    assert result["choices"][0]["finish_reason"] == "length"


def test_post_process_completion_preserves_chat_logprobs():
    # Non-streaming tools path: _post_process_completion previously omitted the
    # logprobs field entirely, so tool-enabled requests lost them. It must now
    # carry the converted chat-shape logprobs from the source Completion choice.
    from ....types import (
        Completion,
        CompletionChoice,
        CompletionLogprobs,
        CompletionUsage,
    )

    logprobs = CompletionLogprobs(
        text_offset=[0, 5],
        token_logprobs=[None, -0.1],
        tokens=["Hello", " world"],
        top_logprobs=[None, {" world": -0.2}],
    )
    completion = Completion(
        id="cmpl-1",
        object="text_completion",
        created=123,
        model="test-model",
        choices=[
            CompletionChoice(
                text="Hello world",
                index=0,
                logprobs=logprobs,
                finish_reason="stop",
            )
        ],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )

    mixin = ChatModelMixin()
    mixin.tool_parser = _NoOpToolParser()
    mixin.reasoning_parser = None

    result = mixin._post_process_completion("test-family", "test-model", completion)

    assert result["choices"][0]["logprobs"] is not None
    assert result["choices"][0]["logprobs"] == {
        "content": [
            {
                "token": " world",
                "bytes": [32, 119, 111, 114, 108, 100],
                "logprob": -0.1,
                "top_logprobs": [
                    {
                        "token": " world",
                        "bytes": [32, 119, 111, 114, 108, 100],
                        "logprob": -0.2,
                    }
                ],
            },
        ]
    }


def test_post_process_completion_chunk_preserves_chat_logprobs():
    # Streaming tools path: `_async_to_tool_completion_chunks` first converts each
    # legacy CompletionChunk to a chat chunk via `_to_chat_completion_chunk` (which
    # already turns the legacy parallel-list logprobs into the chat ``content[]``
    # shape), then hands the chat chunk to `_post_process_completion_chunk`. That
    # post-processor must pass the already-converted logprobs through unchanged;
    # re-running the converter would find no ``tokens`` key and collapse a real
    # one-token logprob to ``{"content": []}`` (regression flagged on #5252).
    from ....types import CompletionChoice, CompletionChunk, CompletionLogprobs

    logprobs = CompletionLogprobs(
        text_offset=[0, 5],
        token_logprobs=[None, -0.1],
        tokens=["Hello", " world"],
        top_logprobs=[None, {" world": -0.2}],
    )
    raw_chunk = CompletionChunk(
        id="cmpl-2",
        object="text_completion",
        created=123,
        model="test-model",
        choices=[
            CompletionChoice(
                text="Hello",
                index=0,
                logprobs=logprobs,
                finish_reason=None,
            )
        ],
    )

    # Production order: convert to a chat chunk first, then post-process it.
    chat_chunk = ChatModelMixin._to_chat_completion_chunk(raw_chunk)
    expected_logprobs = chat_chunk["choices"][0]["logprobs"]
    assert expected_logprobs is not None  # converted once to the chat shape

    mixin = ChatModelMixin()
    mixin.tool_parser = _NoOpToolParser()
    mixin.reasoning_parser = None

    result = mixin._post_process_completion_chunk(
        "test-family", "test-model", chat_chunk, chunk_id="cmpl-2"
    )

    assert result is not None
    # Passed through unchanged -- not double-converted to {"content": []}.
    assert result["choices"][0]["logprobs"] == expected_logprobs
    assert result["choices"][0]["logprobs"] == {
        "content": [
            {
                "token": " world",
                "bytes": [32, 119, 111, 114, 108, 100],
                "logprob": -0.1,
                "top_logprobs": [
                    {
                        "token": " world",
                        "bytes": [32, 119, 111, 114, 108, 100],
                        "logprob": -0.2,
                    }
                ],
            },
        ]
    }


def test_async_to_chat_completion_chunks_preserves_usage_only_chunk():
    async def _chunks():
        yield {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 123,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "text": "",
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
        }
        yield {
            "choices": [],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
        }

    async def _collect():
        return [
            chunk
            async for chunk in ChatModelMixin._async_to_chat_completion_chunks(
                _chunks()
            )
        ]

    results = asyncio.run(_collect())

    assert results[-1] == {
        "id": "chatcmpl-test",
        "model": "test-model",
        "created": 123,
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
        },
    }


@pytest.mark.parametrize(
    "leading",
    [
        {"object": "text_completion", "choices": []},
        {"object": "text_completion", "choices": [{"text": ""}]},
        {"object": "chat.completion.chunk", "choices": [{"delta": None}]},
        {"object": "chat.completion.chunk", "choices": [{"delta": {"content": ""}}]},
    ],
)
def test_async_prepare_reasoning_keeps_leading_chunk_without_text(leading):
    parser = ReasoningParser(True, "<think>", "</think>")
    text = {
        "id": "cmpl-test",
        "model": "test-model",
        "created": 123,
        "object": "text_completion",
        "choices": [{"index": 0, "text": "hi"}],
    }

    async def _chunks():
        yield leading
        yield text

    async def _collect():
        return [
            chunk
            async for chunk in parser.prepare_reasoning_content_streaming(_chunks())
        ]

    results = asyncio.run(_collect())

    assert results[0] == leading
    assert results[1]["choices"][0]["text"] == "<think>\n"
    assert results[2] == text


@pytest.mark.parametrize("delta_format", [False, True])
@pytest.mark.parametrize(
    "texts, reasoning, content, insert_start_tag",
    [
        (["\n", "<think>", "a", "</think>", "b"], "a", "b", True),
        (["\n", "<th", "in", "k>a</think>b"], "a", "b", True),
        (["<", "3 is less</think>b"], "\n<3 is less", "b", True),
        (["a</think>use <think>x"], "\na", "use <think>x", True),
        (["\n", "hi"], "\n\nhi", "", True),
        (["a", "</think>", "b", "</think>", "c"], "\na", "b</think>c", True),
        (["a", "</think>", "b", "</think>", "c"], "a", "b</think>c", False),
        (["a</think>b", "c</think>d"], "\na", "bc</think>d", True),
        (["a", "</think>", "use ", "<think>", "x"], "a", "use <think>x", False),
        (["a</think>use <think>x"], "a", "use <think>x", False),
        (["pl", "an</think>use <think>x"], "plan", "use <think>x", False),
    ],
)
def test_to_chat_completion_chunks_start_tag_after_leading_whitespace(
    delta_format, texts, reasoning, content, insert_start_tag
):
    parser = ReasoningParser(True, "<think>", "</think>", auto_insert_start_tag=False)
    ctx = {"enable_thinking": True}
    if insert_start_tag:
        ctx["reasoning_content"] = True

    def _source():
        base = {"id": "cmpl-test", "model": "test-model", "created": 123}
        for text in texts:
            if delta_format:
                choice = {"index": 0, "delta": {"content": text}, "finish_reason": None}
                yield {**base, "object": "chat.completion.chunk", "choices": [choice]}
            else:
                choice = {"index": 0, "text": text, "finish_reason": None}
                yield {**base, "object": "text_completion", "choices": [choice]}

    async def _chunks():
        for chunk in _source():
            yield chunk

    async def _collect():
        return [
            chunk
            async for chunk in ChatModelMixin._async_to_chat_completion_chunks(
                _chunks(), parser, ctx
            )
        ]

    for results in (
        list(ChatModelMixin._to_chat_completion_chunks(_source(), parser, ctx)),
        asyncio.run(_collect()),
    ):
        deltas = [chunk["choices"][0]["delta"] for chunk in results if chunk["choices"]]
        assert "".join(d.get("reasoning_content") or "" for d in deltas) == reasoning
        assert "".join(d.get("content") or "" for d in deltas) == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream_mode", "terminal"),
    [
        ("sync", {"choices": []}),
        ("async", {"choices": []}),
        ("sync", {"choices": [], "content": "", "finish_reason": "stop"}),
        ("async", {"choices": [], "content": "", "finish_reason": "stop"}),
        ("async", {"choices": [], "content": ""}),
    ],
)
async def test_chat_stream_flushes_partial_start_before_stop(stream_mode, terminal):
    parser = ReasoningParser(True, "<think>", "</think>")
    ctx = {"enable_thinking": True, "reasoning_content": True}
    base = {
        "id": "cmpl-test",
        "model": "test-model",
        "created": 123,
        "object": "text_completion",
    }
    chunks = [
        {
            **base,
            "choices": [{"index": 0, "text": "<th", "finish_reason": None}],
        },
        {**base, **terminal} if terminal.get("finish_reason") else terminal,
    ]

    async def _source():
        for chunk in chunks:
            yield chunk

    if stream_mode == "async":
        stream = ChatModelMixin._async_to_chat_completion_chunks(_source(), parser, ctx)
        results = [chunk async for chunk in stream]
    else:
        results = list(
            ChatModelMixin._to_chat_completion_chunks(iter(chunks), parser, ctx)
        )

    choices = [choice for chunk in results for choice in chunk["choices"]]
    assert choices[-1]["finish_reason"] == "stop"
    assert all(choice.get("finish_reason") is None for choice in choices[:-1])
    # The sync converter can return the last fragment on the explicit stop itself.
    if not terminal.get("finish_reason"):
        assert choices[-1]["delta"] == {}
    deltas = [choice["delta"] for choice in choices]
    assert "".join(d.get("reasoning_content") or "" for d in deltas) == "\n<th"
    assert not any(d.get("content") for d in deltas)


@pytest.mark.parametrize(
    ("first", "middle", "last", "reasoning"),
    [
        ("<th", ["XYZ"], "more</think>end", "\n<thXYZmore"),
        ("<th", [""], "ink>ok</think>end", "ok"),
        ("<th", ["ink>ok"], "more</think>end", "okmore"),
        ("<th", ["i"], "nk>ok</think>end", "ok"),
        ("<th", ["i", "nk>ok"], "more</think>end", "okmore"),
        ("", ["ok</think>end"], "", "ok"),
    ],
)
def test_sync_top_level_content_continues_choice_zero(first, middle, last, reasoning):
    parser = ReasoningParser(True, "<think>", "</think>")
    ctx = {"enable_thinking": True, "reasoning_content": True}
    base = {
        "id": "cmpl-test",
        "model": "test-model",
        "created": 123,
        "object": "text_completion",
    }
    chunks = [
        {**base, "choices": [{"index": 0, "text": first, "finish_reason": None}]},
        *({**base, "choices": [], "content": text} for text in middle),
        {**base, "choices": [{"index": 0, "text": last, "finish_reason": "stop"}]},
    ]
    results = ChatModelMixin._to_chat_completion_chunks(iter(chunks), parser, ctx)
    choices = [choice for chunk in results for choice in chunk["choices"]]
    deltas = [choice["delta"] for choice in choices]
    assert "".join(d.get("reasoning_content") or "" for d in deltas) == reasoning
    assert "".join(d.get("content") or "" for d in deltas) == "end"
    assert choices[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize("end", ["finish", "usage", "eof"])
def test_prepare_reasoning_preserves_incomplete_start_per_choice(end):
    parser = ReasoningParser(True, "<think>", "</think>")
    base = {"id": "cmpl-test", "model": "test-model", "created": 123}

    def _source():
        yield {
            **base,
            "object": "text_completion",
            "choices": [{"index": 0, "text": "<th"}, {"index": 1, "text": "<t"}],
        }
        yield {**base, "choices": [{"index": 1, "text": "hink>ok"}]}
        if end == "finish":
            yield {
                **base,
                "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
            }
        elif end == "usage":
            yield {**base, "choices": [], "usage": {"total_tokens": 3}}

    async def _chunks():
        for chunk in _source():
            yield chunk

    async def _collect():
        return [
            chunk
            async for chunk in parser.prepare_reasoning_content_streaming(_chunks())
        ]

    for results in (
        list(parser.prepare_reasoning_content_sync(_source())),
        asyncio.run(_collect()),
    ):
        texts = ["", ""]
        for chunk in results:
            for choice in chunk["choices"]:
                texts[choice["index"]] += choice["text"]
        assert texts == ["<think>\n<th", "<think>ok"]
        if end == "finish":
            assert results[-1]["choices"][0]["finish_reason"] == "stop"
        elif end == "usage":
            assert results[-1]["usage"] == {"total_tokens": 3}


def test_async_to_chat_completion_chunks_with_reasoning_keeps_empty_stream():
    parser = ReasoningParser(True, "<think>", "</think>")

    async def _chunks():
        yield {
            "id": "cmpl-test",
            "model": "test-model",
            "created": 123,
            "object": "text_completion",
            "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
        }
        yield {
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3},
        }

    async def _collect():
        return [
            chunk
            async for chunk in ChatModelMixin._async_to_chat_completion_chunks(
                _chunks(), parser
            )
        ]

    results = asyncio.run(_collect())

    assert results[-2]["choices"][0]["finish_reason"] == "stop"
    assert results[-1]["usage"]["total_tokens"] == 3


def test_transform_messages_preserves_tool_call_fields():
    mixin = ChatModelMixin()
    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_bed4c5f1",
                    "function": {
                        "arguments": '{"file_path": "README*"}',
                        "name": "view_file_in_detail",
                    },
                    "type": "function",
                }
            ],
        },
        {
            "role": "tool",
            "content": "Tool execute results: file not found: README*",
            "tool_call_id": "call_bed4c5f1",
        },
    ]

    transformed = mixin._transform_messages(messages)

    assert transformed[0] == {
        "role": "user",
        "content": [{"type": "text", "text": "Hi"}],
    }
    assert transformed[1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_bed4c5f1",
                "function": {
                    "arguments": {"file_path": "README*"},
                    "name": "view_file_in_detail",
                },
                "type": "function",
            }
        ],
    }
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == (
        '{"file_path": "README*"}'
    )
    assert transformed[2] == {
        "role": "tool",
        "content": [
            {"type": "text", "text": "Tool execute results: file not found: README*"}
        ],
        "tool_call_id": "call_bed4c5f1",
    }


@pytest.mark.parametrize("model_name", ["MiniCPM-V-2.6", "MiniCPM-V-4.5"])
@pytest.mark.parametrize("with_system", [False, True])
@pytest.mark.parametrize("add_generation_prompt", [False, True])
@pytest.mark.parametrize(
    "content, expected_content",
    [
        ("Before middle after", "Before middle after"),
        (
            [
                {"type": "text", "text": "Before "},
                {"type": "text", "text": "middle"},
                {"type": "text", "text": " after"},
            ],
            "Before middle after",
        ),
        (
            [
                {"type": "text", "text": "Before "},
                {"type": "image_url", "image_url": {"url": "image-one.png"}},
                {"type": "text", "text": " between "},
                {"type": "image_url", "image_url": {"url": "image-two.png"}},
                {"type": "text", "text": " after"},
            ],
            "Before (<image>./</image>) between (<image>./</image>) after",
        ),
    ],
    ids=["string", "text-parts", "image-parts"],
)
def test_minicpmv_chat_template_content(
    model_name, with_system, add_generation_prompt, content, expected_content
):
    from copy import deepcopy

    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin = ChatModelMixin()
    mixin.model_family = family
    string_messages = [
        {"role": "user", "content": expected_content},
        {"role": "assistant", "content": " Earlier reply.\n"},
        {"role": "user", "content": "Next question."},
    ]
    if with_system:
        string_messages.insert(0, {"role": "system", "content": "Keep text in order."})
    messages = deepcopy(string_messages)
    messages[1 if with_system else 0]["content"] = content
    if isinstance(content, list):
        # vLLM/SGLang normalize content before rendering the catalog template.
        messages = mixin._transform_messages(messages)

    # Snapshot of the original catalog template, shared by both model families.
    original_template = (
        "{% for message in messages %}"
        "{% if loop.first and messages[0]['role'] != 'system' %}"
        "{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}"
        "{% endif %}"
        "{{'<|im_start|>' + message['role'] + '\n' + message['content'] "
        "+ '<|im_end|>' + '\n'}}"
        "{% endfor %}{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    expected = mixin.get_full_context(
        string_messages,
        original_template,
        add_generation_prompt=add_generation_prompt,
    )
    assert (
        mixin.get_full_context(
            string_messages,
            family.chat_template,
            add_generation_prompt=add_generation_prompt,
        )
        == expected
    )
    assert (
        mixin.get_full_context(
            messages, family.chat_template, add_generation_prompt=add_generation_prompt
        )
        == expected
    )


@pytest.mark.parametrize("model_name", ["Qwen3-VL-Instruct", "Qwen3-VL-Thinking"])
@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_qwen3_vl_renders_tool_only_history(model_name, protocol):
    from copy import deepcopy

    from ....api.protocols import parse_anthropic_request
    from .. import BUILTIN_LLM_FAMILIES

    tools = [
        {
            "name": "lookup",
            "input_schema": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
            },
        }
    ]
    urls = ["https://example.com/red.png", "https://example.com/blue.png"]
    messages = [
        {"role": "user", "content": "Inspect the images returned by lookup."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_images",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"value":"images"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_images",
            "content": [
                {"type": "image_url", "image_url": {"url": url}} for url in urls
            ],
        },
    ]
    if protocol == "anthropic":
        request = parse_anthropic_request(
            {
                "model": "test",
                "max_tokens": 32,
                "tools": tools,
                "messages": [
                    messages[0],
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "call_images",
                                "name": "lookup",
                                "input": {"value": "images"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_images",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {"type": "url", "url": url},
                                    }
                                    for url in urls
                                ],
                            }
                        ],
                    },
                ],
            }
        )
        messages = request.messages
    original = deepcopy(messages)
    mixin = ChatModelMixin()
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin.model_family = family
    transformed = mixin._transform_messages(messages)
    prompt = mixin.get_full_context(transformed, family.chat_template)

    assert "<tool_call>" in prompt and '"name": "lookup"' in prompt
    result = prompt.split("<tool_response>", 1)[1].split("</tool_response>", 1)[0]
    assert result.count("<|image_pad|>") == 2
    assert messages == original


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "omitted",
        "Visible answer",
        "<think>\nInline reasoning.\n</think>\nVisible answer",
    ],
)
@pytest.mark.parametrize("reasoning", [None, "I need to look up the value."])
@pytest.mark.parametrize("enable_thinking", [False, True])
def test_qwen3_renders_tool_only_history(content, reasoning, enable_thinking):
    from copy import deepcopy

    from .. import BUILTIN_LLM_FAMILIES

    messages = [
        {"role": "user", "content": "Look up alpha."},
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": "call_lookup",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"value":"alpha"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_lookup", "content": "NATIVE_RESULT_42"},
    ]
    if content == "omitted":
        del messages[1]["content"]
    if reasoning is not None:
        messages[1]["reasoning_content"] = reasoning
    original = deepcopy(messages)
    mixin = ChatModelMixin()
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "qwen3")
    mixin.model_family = family
    prompt = mixin.get_full_context(
        messages, family.chat_template, enable_thinking=enable_thinking
    )

    assert '<tool_call>\n{"name": "lookup", "arguments": {"value":"alpha"}}' in prompt
    assert "<tool_response>\nNATIVE_RESULT_42\n</tool_response>" in prompt
    assert "None" not in prompt
    if content in (None, "", "omitted"):
        prefix = "<|im_start|>assistant\n"
        if reasoning is not None:
            prefix += f"<think>\n{reasoning}\n</think>\n\n"
        assert f"{prefix}<tool_call>" in prompt
    if reasoning is not None:
        assert f"<think>\n{reasoning}\n</think>" in prompt
    if content and content.startswith("<think>"):
        if reasoning is not None:
            assert f"<think>\n{reasoning}\n</think>\n\n{content}" in prompt
        else:
            assert "<think>\nInline reasoning.\n</think>\n\nVisible answer" in prompt
    if content and "Visible answer" in content:
        assert "Visible answer" in prompt
    suffix = "<|im_start|>assistant\n"
    if not enable_thinking:
        suffix += "<think>\n\n</think>\n\n"
    assert prompt.endswith(suffix)
    assert messages == original


def test_transform_messages_materializes_tool_call_iterators():
    mixin = ChatModelMixin()
    messages = [
        {
            "role": "assistant",
            "tool_calls": iter(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": iter([("path", "README.md")]),
                        },
                    }
                ]
            ),
        }
    ]

    transformed = mixin._transform_messages(messages)

    assert transformed == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": {"path": "README.md"},
                    },
                }
            ],
        }
    ]


def test_transform_messages_rejects_invalid_tool_call_arguments_json():
    mixin = ChatModelMixin()
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": '{"path":',
                    },
                }
            ],
        }
    ]

    with pytest.raises(
        ValueError, match="Tool call arguments must be a valid JSON object"
    ):
        mixin._transform_messages(messages)


def test_deepseekv4_get_full_context_attaches_tools(tmp_path):
    encoding_dir = tmp_path / "encoding"
    encoding_dir.mkdir()
    (encoding_dir / "encoding_dsv4.py").write_text(
        "def encode_messages(messages, thinking_mode):\n    return messages\n",
        encoding="utf-8",
    )
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name="DeepSeek-V4-Flash",
        model_ability=["chat", "hybrid", "tools"],
        is_builtin=True,
    )
    mixin.model_path = str(tmp_path)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    messages = mixin.get_full_context(
        [{"role": "user", "content": "How is the weather?"}],
        "",
        tokenizer=object(),
        tools=tools,
    )

    assert messages[0] == {"role": "system", "content": "", "tools": tools}
    assert messages[1] == {"role": "user", "content": "How is the weather?"}


def test_deepseekv4_get_full_context_blocks_custom_remote_code(tmp_path):
    encoding_dir = tmp_path / "encoding"
    encoding_dir.mkdir()
    (encoding_dir / "encoding_dsv4.py").write_text(
        "def encode_messages(messages, thinking_mode):\n    return messages\n",
        encoding="utf-8",
    )
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name="DeepSeek-V4-Flash",
        model_ability=["chat", "hybrid", "tools"],
    )
    mixin.model_path = str(tmp_path)

    with pytest.raises(ValueError, match="XINFERENCE_TRUST_REMOTE_CODE=1"):
        mixin.get_full_context(
            [{"role": "user", "content": "How is the weather?"}],
            "",
            tokenizer=object(),
        )


def test_chat_template_kwargs_inherit_model_thinking_default():
    reasoning_parser = ReasoningParser(
        reasoning_content=False,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=False,
    )

    kwargs = ChatModelMixin._get_chat_template_kwargs_from_generate_config(
        {"chat_template_kwargs": {"add_vision_id": True}},
        reasoning_parser,
    )

    assert kwargs == {"add_vision_id": True, "enable_thinking": False}


@pytest.mark.parametrize("enable_thinking", [None, False, True])
def test_null_chat_template_kwargs_is_treated_as_unset(enable_thinking):
    reasoning_parser = (
        None
        if enable_thinking is None
        else ReasoningParser(
            reasoning_content=False,
            reasoning_start_tag="<think>",
            reasoning_end_tag="</think>",
            enable_thinking=enable_thinking,
        )
    )

    kwargs = ChatModelMixin._get_chat_template_kwargs_from_generate_config(
        {"chat_template_kwargs": None, "max_tokens": 16}, reasoning_parser
    )

    assert kwargs == ChatModelMixin._get_chat_template_kwargs_from_generate_config(
        {"max_tokens": 16}, reasoning_parser
    )


def test_chat_template_kwargs_keep_request_thinking_override():
    reasoning_parser = ReasoningParser(
        reasoning_content=False,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=False,
    )

    kwargs = ChatModelMixin._get_chat_template_kwargs_from_generate_config(
        {"chat_template_kwargs": {"thinking": True}},
        reasoning_parser,
    )

    assert kwargs == {"thinking": True, "enable_thinking": True}


def test_chat_template_kwargs_string_normalizes_thinking():
    reasoning_parser = ReasoningParser(
        reasoning_content=False,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=False,
    )

    kwargs = ChatModelMixin._get_chat_template_kwargs_from_generate_config(
        {"chat_template_kwargs": '{"thinking": true}'},
        reasoning_parser,
    )

    assert kwargs == {"thinking": True, "enable_thinking": True}


@pytest.mark.parametrize("tokenizer_template", [False, True])
@pytest.mark.parametrize(
    "model_name,on_mode,off_mode",
    [("Baichuan-M2", "on", "off"), ("MiniMax-M3", "enabled", "disabled")],
)
def test_enable_thinking_renders_native_thinking_mode(
    model_name: str, on_mode: str, off_mode: str, tokenizer_template: bool
) -> None:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin = ChatModelMixin()
    mixin.model_family = family
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    tokenizer = None
    if tokenizer_template:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
            ),
            unk_token="[UNK]",
            chat_template=family.chat_template,
        )

    def render(**kwargs) -> str:
        context = (
            mixin._get_chat_template_kwargs_from_generate_config(
                {"chat_template_kwargs": kwargs}
            )
            or {}
        )
        return mixin.get_full_context(
            messages,
            None if tokenizer_template else family.chat_template,
            tokenizer=tokenizer,
            **context,
        )

    native_on = render(thinking_mode=on_mode)
    native_off = render(thinking_mode=off_mode)
    assert native_on != native_off
    assert render(enable_thinking=True) == native_on
    assert render(enable_thinking=False) == native_off
    assert render(enable_thinking=False, thinking_mode=on_mode) == native_on
    assert render(enable_thinking=True, thinking_mode=off_mode) == native_off
    if model_name == "MiniMax-M3":
        adaptive = render(thinking_mode="adaptive")
        assert render(enable_thinking=True, thinking_mode="adaptive") == adaptive
        assert render(enable_thinking=False, thinking_mode="adaptive") == adaptive


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_enable_thinking_preserves_qwen3_template(enable_thinking: bool) -> None:
    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "qwen3")
    chat_template = family.chat_template
    assert chat_template is not None
    mixin = ChatModelMixin()
    mixin.model_family = family
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    prompt = mixin.get_full_context(
        messages, chat_template, enable_thinking=enable_thinking
    )

    assert prompt == mixin._build_from_raw_template(
        messages, chat_template, enable_thinking=enable_thinking
    )
    suffix = "<|im_start|>assistant\n"
    if not enable_thinking:
        suffix += "<think>\n\n</think>\n\n"
    assert prompt.endswith(suffix)


@pytest.mark.parametrize(
    "template_kwargs",
    [
        {"enable_thinking": True, "thinking": True},
        {"enable_thinking": False, "thinking": False},
        {},
    ],
    ids=["thinking-true", "thinking-false", "omitted"],
)
def test_qwen2_vl_forwards_chat_template_kwargs(monkeypatch, template_kwargs):
    import sys
    from unittest.mock import Mock

    from ..transformers.multimodal.qwen2_vl import Qwen2VLChatModel

    processor = Mock(return_value=SimpleNamespace(to=lambda device: None))
    processor.apply_chat_template.return_value = "prompt"
    monkeypatch.setitem(
        sys.modules,
        "qwen_vl_utils",
        SimpleNamespace(process_vision_info=lambda messages: (None, None)),
    )
    model = object.__new__(Qwen2VLChatModel)
    model._processor = processor
    model._device = "cpu"
    model.reasoning_parser = None
    model.model_family = SimpleNamespace(model_name="qwen3.5", chat_template=None)
    generate_config = (
        {"chat_template_kwargs": template_kwargs} if template_kwargs else {}
    )

    model.build_inputs_from_messages(
        [{"role": "user", "content": "hello"}], generate_config
    )

    processor.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )


def test_post_process_completion_chunk_without_thinking():
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()

    test_cases = [
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "<tool_call>"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": "\n"}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '{"'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "name"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '":'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' "'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": "get"}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "_current"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "_weather"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '",'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' "'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "arguments"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '":'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' {"'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "location"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '":'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' "'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "\u4e0a\u6d77"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": '"}}\n'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "</tool_call>"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ""}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 159,
                    "completion_tokens": 91,
                    "total_tokens": 250,
                },
            },
        ),
    ]
    expected_results = [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        {
            "id": "chatcmpl-9a5150cb-5475-4a1b-9535-61599de39ad8",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_9a5150cb-5475-4a1b-9535-61599de39ad8",
                                "type": "function",
                                "function": {
                                    "name": "get_current_weather",
                                    "arguments": '{"location": "上海"}',
                                },
                            }
                        ],
                    },
                    "logprobs": None,
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": None,
        },
        None,
        {
            "id": "chatcmpl-99f6e3ba-bbc4-4a6d-93ad-a86e2f7705d6",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756646416,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "", "tool_calls": []},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 159,
                "completion_tokens": 91,
                "total_tokens": 250,
            },
        },
    ]
    previous_texts = [""]

    for i, (model_uid, chunk_data) in enumerate(test_cases):
        result = mixin._post_process_completion_chunk(
            None, model_uid=model_uid, c=chunk_data, previous_texts=previous_texts
        )

        expected = expected_results[i]

        if expected is None:
            assert result is None, f"Expected None but got {result}"
        else:
            result_filtered = filter_ids_and_created(result)
            expected_filtered = filter_ids_and_created(expected)
            assert (
                result_filtered == expected_filtered
            ), f"Mismatch at case {i}: expected {expected_filtered}, got {result_filtered}"


def test_post_process_completion_chunk_with_thinking():
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    test_cases = [
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451239,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "<think>"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451239,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": "\n"}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451239,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "\u597d\u7684"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "</think>"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "\n\n"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "<tool_call>"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": "\n"}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '{"'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "name"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '":'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' "'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": "get"}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "_current"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "_weather"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '",'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' "'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "arguments"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '":'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' {"'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "location"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": '":'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ' "'}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "\u4e0a\u6d77"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": '"}}\n'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "</tool_call>"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ""}, "finish_reason": None}
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 159,
                    "completion_tokens": 91,
                    "total_tokens": 250,
                },
            },
        ),
    ]
    expected_results = [
        {
            "id": "chatcmpl-7a377eb3-76a6-4503-b86f-1f8d4945bd76",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "<think>",
                        "tool_calls": [],
                    },
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
            "usage": None,
        },
        {
            "id": "chatcmpl-83dc7d9a-3672-4d2b-a053-cd42a187cef3",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "\n",
                        "tool_calls": [],
                    },
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
            "usage": None,
        },
        {
            "id": "chatcmpl-2755f3b2-c020-4127-aa12-9998dfcda26e",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "好的",
                        "tool_calls": [],
                    },
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
            "usage": None,
        },
        {
            "id": "chatcmpl-4850ba39-7a0f-4d84-89c6-f1344d229616",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "</think>",
                        "tool_calls": [],
                    },
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
            "usage": None,
        },
        {
            "id": "chatcmpl-2f2a2673-2242-442e-9a70-9efc83e7a2e7",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "\n\n",
                        "tool_calls": [],
                    },
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
            "usage": None,
        },
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        {
            "id": "chatcmpl-9a5150cb-5475-4a1b-9535-61599de39ad8",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_9a5150cb-5475-4a1b-9535-61599de39ad8",
                                "type": "function",
                                "function": {
                                    "name": "get_current_weather",
                                    "arguments": '{"location": "上海"}',
                                },
                            }
                        ],
                    },
                    "logprobs": None,
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": None,
        },
        None,
        {
            "id": "chatcmpl-882865ef-6c91-4cc0-9aec-1dff0f7cb21d",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756646459,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "", "tool_calls": []},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 159,
                "completion_tokens": 91,
                "total_tokens": 250,
            },
        },
    ]
    previous_texts = [""]

    for i, (model_uid, chunk_data) in enumerate(test_cases):
        result = mixin._post_process_completion_chunk(
            None, model_uid=model_uid, c=chunk_data, previous_texts=previous_texts
        )

        expected = expected_results[i]

        if expected is None:
            assert result is None, f"Expected None but got {result}"
        else:
            result_filtered = filter_ids_and_created(result)
            expected_filtered = filter_ids_and_created(expected)
            assert (
                result_filtered == expected_filtered
            ), f"Mismatch at case {i}: expected {expected_filtered}, got {result_filtered}"


def test_post_process_completion_chunk_with_parser():
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    mixin.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    test_cases = [
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "\n\n"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": None,
                            "content": "<tool_call>",
                        },
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "\n"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": '{"'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "name"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": '":'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": ' "'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "get"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "_current"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "_weather"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": '",'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": ' "'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": None,
                            "content": "arguments",
                        },
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": '":'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": ' {"'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": "location"},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": '":'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": ' "'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": None,
                            "content": "\u4e0a\u6d77",
                        },
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": '"}}\n'},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": None,
                            "content": "</tool_call>",
                        },
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": ""},
                        "finish_reason": None,
                    }
                ],
            },
        ),
        (
            "qwen",
            {
                "id": "cd40cd70-84a6-11f0-b7a4-bc2411fe6c28",
                "object": "chat.completion.chunk",
                "created": 1756451240,
                "model": "qwen3",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_content": None, "content": ""},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 159,
                    "completion_tokens": 91,
                    "total_tokens": 250,
                },
            },
        ),
    ]
    expected_results = [
        {
            "id": "chatcmpl-2f2a2673-2242-442e-9a70-9efc83e7a2e7",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "\n\n",
                        "tool_calls": [],
                    },
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
            "usage": None,
        },
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        {
            "id": "chatcmpl-9a5150cb-5475-4a1b-9535-61599de39ad8",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756546331,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_9a5150cb-5475-4a1b-9535-61599de39ad8",
                                "type": "function",
                                "function": {
                                    "name": "get_current_weather",
                                    "arguments": '{"location": "上海"}',
                                },
                            }
                        ],
                    },
                    "logprobs": None,
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": None,
        },
        None,
        {
            "id": "chatcmpl-816b37c0-4e73-4a80-811c-8f7a7d9fd285",
            "model": "qwen",
            "object": "chat.completion.chunk",
            "created": 1756646644,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "", "tool_calls": []},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 159,
                "completion_tokens": 91,
                "total_tokens": 250,
            },
        },
    ]
    previous_texts = [""]

    for i, (model_uid, chunk_data) in enumerate(test_cases):
        result = mixin._post_process_completion_chunk(
            None, model_uid=model_uid, c=chunk_data, previous_texts=previous_texts
        )

        expected = expected_results[i]

        if expected is None:
            assert result is None, f"Expected None but got {result}"
        else:
            result_filtered = filter_ids_and_created(result)
            expected_filtered = filter_ids_and_created(expected)
            assert (
                result_filtered == expected_filtered
            ), f"Mismatch at case {i}: expected {expected_filtered}, got {result_filtered}"


def test_post_process_completion_preserves_deepseek_content():
    mixin = ChatModelMixin()
    mixin.tool_parser = DeepseekV4ToolParser()
    preamble = "Let me check the weather. "
    text = preamble + (
        '<tool_calls><invoke name="weather">'
        '<parameter name="city" string="true">上海</parameter></invoke></tool_calls>'
    )
    result = mixin._post_process_completion(
        None, "deepseek-v4", {"choices": [{"text": text, "finish_reason": "stop"}]}
    )
    choice = result["choices"][0]
    message = choice["message"]
    assert message["content"] == preamble
    assert choice["finish_reason"] == "tool_calls"
    assert len(message["tool_calls"]) == 1
    call = message["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"] == {"name": "weather", "arguments": '{"city": "上海"}'}


def test_post_process_completion_keeps_every_choice():
    # With n > 1 a tool request must return one parsed choice per sample.
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    mixin.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    completion = {
        "id": "n2",
        "object": "text_completion",
        "created": 0,
        "model": "qwen3",
        "choices": [
            {
                "index": 0,
                "text": "<think>use the tool</think>"
                '<tool_call>\n{"name": "get_current_weather", '
                '"arguments": {"location": "上海"}}\n</tool_call>',
                "logprobs": None,
                "finish_reason": "stop",
            },
            {
                "index": 1,
                "text": "<think>answer directly</think>It is sunny.",
                "logprobs": None,
                "finish_reason": "length",
                "stop_sequence": None,
            },
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
    }

    result = mixin._post_process_completion(None, "qwen3", completion)

    choices = result["choices"]
    assert [choice["index"] for choice in choices] == [0, 1]
    first, second = (choice["message"] for choice in choices)
    assert first["reasoning_content"] == "use the tool"
    assert [call["function"] for call in first["tool_calls"]] == [
        {"name": "get_current_weather", "arguments": '{"location": "上海"}'}
    ]
    assert choices[0]["finish_reason"] == "tool_calls"
    assert second["reasoning_content"] == "answer directly"
    assert second["content"] == "It is sunny."
    assert second["tool_calls"] == []
    assert choices[1]["finish_reason"] == "length"
    assert choices[1]["stop_sequence"] is None
    assert "stop_sequence" not in choices[0]
    assert result["usage"] == completion["usage"]


def test_post_process_completion_without_thinking():
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()

    test_case = {
        "id": "255e6054-8686-11f0-a993-bc2411fe6c28",
        "object": "text_completion",
        "created": 1756657116,
        "model": "qwen3",
        "choices": [
            {
                "text": '<tool_call>\n{"name": "get_current_weather", "arguments": {"location": "上海"}}\n</tool_call>',
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 163, "completion_tokens": 21, "total_tokens": 184},
    }

    expected_results = {
        "id": "chatcmpl-5d039f33-dcec-436f-b055-517c2ee928f9",
        "model": "qwen3",
        "object": "chat.completion",
        "created": 1756657638,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_5d039f33-dcec-436f-b055-517c2ee928f9",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": '{"location": "上海"}',
                            },
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 163, "completion_tokens": 21, "total_tokens": 184},
    }

    result = mixin._post_process_completion(None, model_uid="qwen3", c=test_case)

    result_filtered = filter_ids_and_created(result)
    expected_filtered = filter_ids_and_created(expected_results)

    assert (
        result_filtered == expected_filtered
    ), f"Mismatch: expected {expected_filtered}, got {result_filtered}"


def test_post_process_completion_with_thinking():
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    test_case = {
        "id": "7381cc1a-8688-11f0-a604-bc2411fe6c28",
        "object": "text_completion",
        "created": 1756658106,
        "model": "qwen3",
        "choices": [
            {
                "text": '<think>\n好的，用户问的是上海当前的天气。我需要调用get_current_weather这个工具，参数是location，也就是上海。首先确认一下工具的参数是否正确，location是必填的，所以没问题。然后生成对应的JSON请求，确保参数正确无误。最后返回工具调用的XML标签。\n</think>\n\n<tool_call>\n{"name": "get_current_weather", "arguments": {"location": "上海"}}\n</tool_call>',
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 91, "total_tokens": 250},
    }
    expected_results = {
        "id": "chatcmpl-47473344-4d79-4c64-b237-60622d52560c",
        "model": "qwen3",
        "object": "chat.completion",
        "created": 1756658106,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>\n好的，用户问的是上海当前的天气。我需要调用get_current_weather这个工具，参数是location，也就是上海。首先确认一下工具的参数是否正确，location是必填的，所以没问题。然后生成对应的JSON请求，确保参数正确无误。最后返回工具调用的XML标签。\n</think>\n\n",
                    "tool_calls": [
                        {
                            "id": "call_47473344-4d79-4c64-b237-60622d52560c",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": '{"location": "上海"}',
                            },
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 91, "total_tokens": 250},
    }

    result = mixin._post_process_completion(None, model_uid="qwen3", c=test_case)

    result_filtered = filter_ids_and_created(result)
    expected_filtered = filter_ids_and_created(expected_results)

    assert (
        result_filtered == expected_filtered
    ), f"Mismatch: expected {expected_filtered}, got {result_filtered}"


def test_post_process_completion_with_parser():
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    mixin.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    test_case = {
        "id": "0bd473e2-868d-11f0-88a0-bc2411fe6c28",
        "object": "text_completion",
        "created": 1756660080,
        "model": "qwen3",
        "choices": [
            {
                "text": '<think>\n好的，用户问的是上海当前的天气。我需要调用get_current_weather这个工具来获取数据。首先，确认工具的参数是location，必须填写城市名称。用户提到的是上海，所以参数应该是"location": "上海"。然后，生成对应的JSON格式，确保正确无误。检查一下有没有其他必填项，这里只有location，所以没问题。最后，用工具调用的格式返回结果。\n</think>\n\n<tool_call>\n{"name": "get_current_weather", "arguments": {"location": "上海"}}\n</tool_call>',
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 115, "total_tokens": 274},
    }
    expected_results = {
        "id": "chatcmpl-67b060a7-674a-4288-ba73-a4089f1c3c26",
        "model": "qwen3",
        "object": "chat.completion",
        "created": 1756660090,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "\n\n",
                    "tool_calls": [
                        {
                            "id": "call_67b060a7-674a-4288-ba73-a4089f1c3c26",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": '{"location": "上海"}',
                            },
                        }
                    ],
                    "reasoning_content": '\n好的，用户问的是上海当前的天气。我需要调用get_current_weather这个工具来获取数据。首先，确认工具的参数是location，必须填写城市名称。用户提到的是上海，所以参数应该是"location": "上海"。然后，生成对应的JSON格式，确保正确无误。检查一下有没有其他必填项，这里只有location，所以没问题。最后，用工具调用的格式返回结果。\n',
                },
                "logprobs": None,
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 115, "total_tokens": 274},
    }
    result = mixin._post_process_completion(None, model_uid="qwen3", c=test_case)

    result_filtered = filter_ids_and_created(result)
    expected_filtered = filter_ids_and_created(expected_results)

    assert (
        result_filtered == expected_filtered
    ), f"Mismatch: expected {expected_filtered}, got {result_filtered}"


def test_post_process_completion_stopped_while_thinking():
    # Generation hits max_tokens inside the thinking block, so the output has
    # no tool call and no content. Like the request without tools, the
    # response must keep "length" and must not repeat the reasoning as content.
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    mixin.reasoning_parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    test_case = {
        "id": "1",
        "object": "text_completion",
        "created": 0,
        "model": "qwen3",
        "choices": [
            {
                "text": "The user asks for the weather in Shanghai, so I should call",
                "index": 0,
                "logprobs": None,
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 12, "total_tokens": 171},
    }

    result = mixin._post_process_completion(
        None, model_uid="qwen3", c=deepcopy(test_case)
    )

    choice = result["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] == ""
    assert choice["message"]["tool_calls"] == []
    # The restored start tag is followed by a newline, as without tools.
    assert (
        choice["message"]["reasoning_content"]
        == "\nThe user asks for the weather in Shanghai, so I should call"
    )
    without_tools = ChatModelMixin._to_chat_completion(
        test_case, mixin.reasoning_parser
    )
    assert (
        without_tools["choices"][0]["message"]["reasoning_content"]
        == choice["message"]["reasoning_content"]
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "finish_reason,expected", [("stop", "tool_calls"), ("length", "length")]
)
def test_tool_call_response_keeps_a_length_finish_reason(
    stream, finish_reason, expected
):
    # A complete call followed by one cut off by max_tokens: the response still
    # has to say the output was cut off, in both response modes.
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n'
    text = call + "</tool_call>\n" + call[:20]
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    mixin.reasoning_parser = None
    mixin.model_family = None
    mixin.model_uid = "qwen"

    def completion(text, finish_reason):
        return {
            "id": "1",
            "object": "text_completion",
            "created": 0,
            "model": "qwen",
            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
        }

    if not stream:
        choice = mixin._post_process_completion(
            None, "qwen", completion(text, finish_reason)
        )["choices"][0]
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert choice["finish_reason"] == expected
        return

    async def chunks():
        yield completion(text, None)
        yield completion("", finish_reason)

    async def collect():
        return [c async for c in mixin._async_to_tool_completion_chunks(chunks())]

    choices = [c["choices"][0] for c in asyncio.run(collect())]
    names = [
        call["function"].get("name")
        for choice in choices
        for call in choice["delta"].get("tool_calls") or []
    ]
    assert "get_weather" in names
    assert choices[-1]["finish_reason"] == expected


@pytest.mark.parametrize("content", [None, ""])
@pytest.mark.parametrize("prepare_only", [False, True])
@pytest.mark.parametrize("auto_insert_start_tag", [False, True])
def test_chat_completion_reasoning_preserves_empty_content(
    content: Optional[str], prepare_only: bool, auto_insert_start_tag: bool
) -> None:
    # A tool-call-only native chat completion has no visible text: content is
    # None or "" (llama.cpp). Its reasoning_content must be kept as is.
    parser = ReasoningParser(
        True, "<think>", "</think>", auto_insert_start_tag=auto_insert_start_tag
    )
    completion: ChatCompletion = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": "plan",
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    expected = deepcopy(completion)

    if prepare_only:
        result = parser.prepare_reasoning_content(completion)
    else:
        result = ChatModelMixin._to_chat_completion(completion, parser)

    assert result is completion
    assert result == expected
    message = result["choices"][0]["message"]
    assert message["content"] == content
    assert message["reasoning_content"] == "plan"
    assert message["tool_calls"] == expected["choices"][0]["message"]["tool_calls"]


@pytest.mark.parametrize("text", ["The user asks", "<think>\nThe user asks"])
def test_to_chat_completion_stopped_while_thinking(text):
    # Generation hits max_tokens inside the thinking block, so there is no end
    # tag. The reasoning content is the text after the start tag, as in a stream.
    parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    completion = {
        "id": "1",
        "object": "text_completion",
        "created": 0,
        "model": "qwen3",
        "choices": [
            {
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 12, "total_tokens": 171},
    }

    result = ChatModelMixin._to_chat_completion(completion, parser)

    choice = result["choices"][0]
    assert choice["finish_reason"] == "length"
    assert choice["message"]["content"] == ""
    assert choice["message"]["reasoning_content"] == "\nThe user asks"


@pytest.mark.parametrize(
    "text, reasoning, content",
    [
        (
            "\n<think>\nThe user asks\n</think>\n\nHello",
            "\nThe user asks\n",
            "\n\nHello",
        ),
        ("\n<think>\nThe user asks\n</think>", "\nThe user asks\n", ""),
        # A start tag after the end tag is content, so the start tag is still
        # restored in front of the reasoning, as when streaming.
        ("a</think>Use the <think> tag", "\na", "Use the <think> tag"),
        ("a</think>b<think>c</think>d", "\na", "b<think>c</think>d"),
    ],
)
def test_to_chat_completion_text_before_start_tag(text, reasoning, content):
    # The content is the text after the end tag, whatever comes before the start
    # tag. When the prompt ended with the start tag, one after the end tag is content.
    parser = ReasoningParser(
        reasoning_content=True,
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        enable_thinking=True,
    )
    completion = {
        "id": "1",
        "object": "text_completion",
        "created": 0,
        "model": "reasoning-model",
        "choices": [
            {
                "text": text,
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 159, "completion_tokens": 12, "total_tokens": 171},
    }

    result = ChatModelMixin._to_chat_completion(completion, parser)

    message = result["choices"][0]["message"]
    assert message["reasoning_content"] == reasoning
    assert message["content"] == content


# ── Security tests for Llama3ToolParser ────────────────────


class TestEvalLlama3ChatArgumentsSecurity:
    """Verify Llama3ToolParser uses safe parsing (no eval() RCE)."""

    def test_valid_json_tool_call(self):
        text = '{"name": "get_weather", "parameters": {"location": "Tokyo"}}'
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(None, "get_weather", {"location": "Tokyo"})]

    def test_python_literal_tool_call(self):
        text = "{'name': 'toggle', 'parameters': {'enabled': True}}"
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(None, "toggle", {"enabled": True})]

    def test_reject_os_import_rce(self):
        text = "__import__('os').system('echo PWNED')"
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(text, None, None)]

    def test_reject_class_exploit(self):
        text = "().__class__.__bases__[0].__subclasses__()"
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(text, None, None)]

    def test_reject_exec(self):
        text = "exec('import os')"
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(text, None, None)]

    def test_malformed_json(self):
        text = '{"name": "func", "parameters": {'
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(text, None, None)]

    def test_missing_keys(self):
        text = '{"function": "test", "args": {}}'
        result = Llama3ToolParser().extract_tool_calls(text)
        assert result == [(text, None, None)]


def test_normalize_tool_call_arguments_to_dict():
    # Pure-function unit test for ChatModelMixin._normalize_tool_call_arguments_to_dict.
    # Contract: string arguments are parsed to dict; dict passthrough; malformed
    # JSON is left as-is so downstream surfaces a clear error; empty or blank
    # strings (a tool called without arguments) become an empty dict;
    # None / missing arguments are skipped; non-assistant messages are skipped.
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"北京"}',  # OpenAI spec: JSON string
                    },
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "dict_passthrough",
                        "arguments": {"already": "dict"},  # already dict, untouched
                    },
                },
                {
                    "id": "c3",
                    "type": "function",
                    "function": {
                        "name": "malformed",
                        "arguments": "{not json",  # malformed JSON, left as-is
                    },
                },
                {
                    "id": "c4",
                    "type": "function",
                    "function": {
                        "name": "empty_str",
                        "arguments": "",  # empty string, no arguments -> {}
                    },
                },
                {
                    "id": "c5",
                    "type": "function",
                    "function": {
                        "name": "null_args",
                        "arguments": None,  # null, left as-is
                    },
                },
                {
                    "id": "c6",
                    "type": "function",
                    "function": {
                        "name": "list_args",
                        # valid JSON but not an object — left as-is so
                        # the template raises a clear error
                        "arguments": "[1, 2, 3]",
                    },
                },
                {
                    "id": "c7",
                    "type": "function",
                    "function": {
                        "name": "null_json",
                        "arguments": "null",  # valid JSON null, left as-is
                    },
                },
                {
                    "id": "c8",
                    "type": "function",
                    "function": {
                        "name": "number_args",
                        "arguments": "42",  # valid JSON number, left as-is
                    },
                },
            ],
        },
        {"role": "user", "content": "ignored"},  # non-assistant, skipped
        "not-a-dict",  # malformed message, skipped
    ]

    result = ChatModelMixin._normalize_tool_call_arguments_to_dict(
        [m for m in messages if m != "not-a-dict"] + ["not-a-dict"]
    )

    assistant_tc = result[0]["tool_calls"]
    assert assistant_tc[0]["function"]["arguments"] == {"city": "北京"}  # string parsed
    assert assistant_tc[1]["function"]["arguments"] == {
        "already": "dict"
    }  # dict passthrough
    assert (
        assistant_tc[2]["function"]["arguments"] == "{not json"
    )  # malformed preserved
    assert assistant_tc[3]["function"]["arguments"] == {}  # empty -> no arguments
    assert assistant_tc[4]["function"]["arguments"] is None  # null preserved
    # Valid JSON but not an object — must be left as-is so the template
    # raises a clear error rather than silently producing garbage.
    assert assistant_tc[5]["function"]["arguments"] == "[1, 2, 3]"  # list
    assert assistant_tc[6]["function"]["arguments"] == "null"  # JSON null
    assert assistant_tc[7]["function"]["arguments"] == "42"  # JSON number

    # Non-mutating contract: input messages must be unchanged.
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == (
        '{"city":"北京"}'
    ), "_normalize_tool_call_arguments_to_dict mutated input"
    assert messages[0]["tool_calls"][1]["function"]["arguments"] == {"already": "dict"}
    assert messages[0]["tool_calls"][2]["function"]["arguments"] == "{not json"
    assert messages[0]["tool_calls"][3]["function"]["arguments"] == ""
    assert messages[0]["tool_calls"][4]["function"]["arguments"] is None
    assert messages[0]["tool_calls"][5]["function"]["arguments"] == "[1, 2, 3]"
    assert messages[0]["tool_calls"][6]["function"]["arguments"] == "null"
    assert messages[0]["tool_calls"][7]["function"]["arguments"] == "42"
    # The returned list is a new list (callers can mutate it independently).
    assert result is not messages


def test_qwen3_family_get_full_context_handles_string_arguments():
    # Regression for the OpenAI-spec string tool_calls.function.arguments crash.
    # Pre-fix: builtin Qwen3 templates raised
    # "Can only get item pairs from a mapping" because their templates iterate
    # `tool_call.arguments|items` while OpenAI sends arguments as a JSON-encoded
    # string.
    from .. import BUILTIN_LLM_FAMILIES

    targets = {
        "Qwen3-Coder",
        "qwen3.5",
        "qwen3.6",
        "qwen3.8",
        "qwen3.8-max",
    }
    families = {
        f.model_name: f for f in BUILTIN_LLM_FAMILIES if f.model_name in targets
    }
    assert set(families) == targets, f"missing: {targets - set(families)}"

    base_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "北京天气？"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"北京"}',  # OpenAI spec: string
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": '{"temp":25,"condition":"晴"}',
        },
    ]
    tools = [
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

    for name in targets:
        fam = families[name]
        mixin = ChatModelMixin()
        mixin.model_family = SimpleNamespace(
            model_name=fam.model_name,
            model_ability=getattr(fam, "model_ability", ["chat", "tools"]),
            chat_template=fam.chat_template,
        )
        # tokenizer=None forces _build_from_raw_template, which uses the same
        # ImmutableSandboxedEnvironment as production (and does NOT register
        # from_json — the constraint that rules out in-template fixes).
        prompt = mixin.get_full_context(
            base_messages,
            chat_template=fam.chat_template,
            tokenizer=None,
            tools=tools,
        )
        assert "<parameter=city>" in prompt, f"{name}: parameter block missing"
        assert "北京" in prompt, f"{name}: argument value missing"
        # Non-mutating contract: the input messages must be unchanged.
        assert base_messages[2]["tool_calls"][0]["function"]["arguments"] == (
            '{"city":"北京"}'
        ), f"{name}: _normalize_tool_call_arguments_to_dict mutated input"


def test_minimax_and_seed_oss_get_full_context_handle_string_arguments():
    # MiniMax-M2* / M3 bind the arguments first (`_args = tool_call.arguments`,
    # then `_args.items()`) and Seed-OSS writes `tool_call.arguments | items`.
    # Without dict arguments both raise on OpenAI's JSON-string arguments.
    from .. import BUILTIN_LLM_FAMILIES

    expected = {
        "MiniMax-M2": '<parameter name="city">北京</parameter>',
        "MiniMax-M2.5": '<parameter name="city">北京</parameter>',
        "MiniMax-M2.7": '<parameter name="city">北京</parameter>',
        "MiniMax-M3": "<city>北京",
        "seed-oss": "<parameter=city>北京</parameter>",
    }
    families = {
        f.model_name: f for f in BUILTIN_LLM_FAMILIES if f.model_name in expected
    }
    assert set(families) == set(expected)

    messages = [
        {"role": "user", "content": "北京天气？"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"北京"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp":25}'},
    ]
    tools = [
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

    for name, markup in expected.items():
        fam = families[name]
        mixin = ChatModelMixin()
        mixin.model_family = SimpleNamespace(
            model_name=fam.model_name,
            model_ability=fam.model_ability,
            chat_template=fam.chat_template,
        )
        prompt = mixin.get_full_context(
            messages, chat_template=fam.chat_template, tokenizer=None, tools=tools
        )
        assert markup in prompt, f"{name}: argument not rendered"


def test_llama3_tool_history_renders_arguments_as_an_object():
    # Llama 3.1 iterates `tool_call.arguments | items` for built-in tools, and
    # renders other calls with `tool_call.arguments | tojson`, which
    # double-encodes a JSON-string argument.
    from .. import BUILTIN_LLM_FAMILIES

    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp":25}'},
    ]
    for name in ("llama-3.1-instruct", "llama-3.3-instruct"):
        fam = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == name)
        mixin = ChatModelMixin()
        mixin.model_family = SimpleNamespace(
            model_name=fam.model_name,
            model_ability=fam.model_ability,
            chat_template=fam.chat_template,
        )
        prompt = mixin.get_full_context(
            messages, chat_template=fam.chat_template, tokenizer=None
        )
        assert '{"name": "get_weather", "parameters": {"city": "Paris"}}' in prompt


@pytest.mark.parametrize(
    "model_name",
    [
        "Deepseek-V3.1",
        "DianJin-R1",
        "HuatuoGPT-o1-Qwen2.5",
        "InternVL3",
        "KAT-V1",
        "Ovis2",
        "QwQ-32B-Preview",
        "QwQ-32B",
        "XiYanSQL-QwenCoder-2504",
        "fin-r1",
        "gpt-oss",
        "qwen1.5-chat",
        "qwen1.5-moe-chat",
        "qwen2-instruct",
        "qwen2-moe-instruct",
        "qwen2.5-coder-instruct",
        "qwen2.5-instruct-1m",
        "qwen2.5-instruct",
        "vibethinker",
    ],
)
def test_tojson_tool_history_renders_arguments_as_an_object(model_name):
    # These templates serialize history arguments with `tool_call.arguments |
    # tojson` (or `tool['function']['arguments']|tojson`) and no string check,
    # so OpenAI's JSON-string arguments were rendered as a quoted string.
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from .. import BUILTIN_LLM_FAMILIES

    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "get_weather",
            "content": '{"temp":25}',
        },
    ]
    fam = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name=fam.model_name,
        model_ability=fam.model_ability,
        chat_template=fam.chat_template,
    )
    tokenizer = None
    if model_name == "gpt-oss":
        # Exercise the tokenizer path with the gpt-oss template.
        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    prompt = mixin.get_full_context(
        messages, chat_template=fam.chat_template, tokenizer=tokenizer
    )
    assert '{"city": "Paris"}' in prompt
    assert '\\"city\\"' not in prompt


def test_spark_x2_5_get_full_context_handles_string_arguments():
    # Regression for Spark's official template, which rejects OpenAI's JSON
    # string arguments before rendering tool-call continuation history.
    spark_template = """
{%- for message in messages %}
    {%- if message.role == 'assistant' and message.tool_calls %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function.arguments is not mapping %}
                {{- raise_exception('tool_call.function.arguments must be a dictionary; normalize JSON strings before apply_chat_template') }}
            {%- endif %}
            {%- set args = tool_call.function.arguments %}
            {{- '<tool_call>' + tool_call.function.name }}
            {%- for k, v in args.items() %}
                {{- '<arg_key>' ~ k ~ '</arg_key><arg_value>' ~ (v if v is string else v | tojson) ~ '</arg_value>' }}
            {%- endfor %}
            {{- '</tool_call>' }}
        {%- endfor %}
    {%- elif message.role == 'tool' %}
        {{- '<tool_response>' + message.content + '</tool_response>' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|assistant|>{%- endif %}
"""
    messages = [
        {"role": "user", "content": "北京天气？"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-weather",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"北京"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-weather",
            "content": '{"temperature":25}',
        },
        {"role": "user", "content": "继续回答。"},
    ]
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name="Spark-X2.5", model_ability=["chat", "tools"]
    )

    # SGLang passes the downloaded chat_template.jinja text directly.
    sglang_prompt = mixin.get_full_context(messages, spark_template)

    class Tokenizer:
        chat_template = spark_template

        def apply_chat_template(self, rendered_messages, **kwargs):
            kwargs.pop("add_generation_prompt", None)
            return mixin._build_from_raw_template(
                rendered_messages, self.chat_template, **kwargs
            )

    # Transformers and vLLM pass ``None`` and let tokenizer select template.
    tokenizer_prompt = mixin.get_full_context(messages, None, tokenizer=Tokenizer())
    for prompt in (sglang_prompt, tokenizer_prompt):
        assert "<tool_call>get_weather" in prompt
        assert "<arg_key>city</arg_key><arg_value>北京</arg_value>" in prompt
        assert '<tool_response>{"temperature":25}</tool_response>' in prompt
        assert prompt.endswith("<|assistant|>")
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == ('{"city":"北京"}')


@pytest.mark.parametrize("model_name", ["minicpm5-2b", "MiniCPM5-15B-A2.5B"])
def test_minicpm5_get_full_context_handles_string_arguments(model_name):
    from .. import BUILTIN_LLM_FAMILIES

    family = next(
        family for family in BUILTIN_LLM_FAMILIES if family.model_name == model_name
    )
    messages = [
        {"role": "user", "content": "What is the weather in Beijing?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Beijing"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "Sunny"},
    ]
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_name=family.model_name,
        model_ability=family.model_ability,
        chat_template=family.chat_template,
    )

    prompt = mixin.get_full_context(
        messages,
        chat_template=family.chat_template,
        tokenizer=None,
    )

    assert (
        '<function name="get_weather"><param name="city">Beijing</param></function>'
        in prompt
    )
    assert "<tool_response>\nSunny\n</tool_response>" in prompt
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == (
        '{"city":"Beijing"}'
    )


@pytest.mark.parametrize(
    "enable_thinking,thinking_prefix",
    [(None, "<think>\n"), (True, "<think>\n"), (False, "<think>\n\n</think>\n\n")],
)
def test_minicpm5_moe_chat_template_thinking_switch(enable_thinking, thinking_prefix):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from .. import BUILTIN_LLM_FAMILIES
    from ..transformers.minicpm5 import MiniCPM5MoEChatModel

    family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "MiniCPM5-15B-A2.5B"
    )
    model = MiniCPM5MoEChatModel("minicpm5-test-0", family, "/unused")
    assert model._pytorch_model_config["enable_thinking"] is True
    assert model._pytorch_model_config["torch_dtype"] == "auto"
    model.prepare_parse_reasoning_content(
        reasoning_content=True,
        enable_thinking=model._pytorch_model_config["enable_thinking"],
    )
    model._tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template=family.chat_template,
    )
    generate_config = (
        {}
        if enable_thinking is None
        else {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    )
    context = (
        model._get_chat_template_kwargs_from_generate_config(generate_config) or {}
    )
    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    raw_prompt = model.get_full_context(messages, family.chat_template, **context)
    tokenizer_prompt = model._get_full_prompt(messages, None, generate_config)
    expected_suffix = (
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n"
        "<|im_start|>assistant\n" + thinking_prefix
    )
    assert raw_prompt.endswith(expected_suffix)
    assert tokenizer_prompt.endswith(expected_suffix)


@pytest.mark.parametrize(
    "name",
    [
        "glm4-chat",
        "glm4-chat-1m",
        "glm4-0414",
        "glm-4.5",
        "glm-4.6",
        "glm-4.7",
        "glm-4.7-flash",
        "glm-4.5v",
    ],
)
def test_glm_tool_history_uses_the_actual_family_template(name):
    import copy
    from types import SimpleNamespace

    from ..llm_family import BUILTIN_LLM_FAMILIES
    from ..tool_parsers.glm4_tool_parser import Glm4ToolParser

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name.lower() == name)
    mixin = ChatModelMixin()
    mixin.model_family = SimpleNamespace(
        model_family=name, model_name=name, model_ability=family.model_ability
    )
    mixin.tool_parser = Glm4ToolParser()
    messages = [
        {"role": "user", "content": "weather in Beijing?"},
        {
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {
                    "id": "call",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Beijing"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call", "content": "SUNNY_25C"},
    ]
    original = copy.deepcopy(messages)
    prompt = mixin.get_full_context(messages, family.chat_template)
    assert "Let me check." in prompt
    assert "get_weather" in prompt
    assert "SUNNY_25C" in prompt
    assert messages == original


@pytest.mark.parametrize("expose_reasoning", [False, True])
def test_glm53_history_ignores_reasoning_output_flag(expose_reasoning):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from ..llm_family import BUILTIN_LLM_FAMILIES

    model = ChatModelMixin()
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "glm-5.3"
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        chat_template=model.model_family.chat_template,
    )
    messages = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": "One", "reasoning_content": "Count"},
        {"role": "user", "content": "Next"},
        {"role": "assistant", "content": "Two"},
        {"role": "user", "content": "Next"},
    ]
    # Use the tokenizer's template without a raw fallback.
    prompt = model.get_full_context(
        messages, None, tokenizer=tokenizer, reasoning_content=expose_reasoning
    )
    assert "<think>Count</think>One" in prompt
    assert "<think></think>Two" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("anthropic", [False, True])
async def test_initial_prompt_usage_is_anthropic_only(anthropic):
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 1,
        "total_tokens": 101,
        "prompt_tokens_details": {"cached_tokens": 60},
    }

    async def source():
        yield {
            "id": "test",
            "model": "test",
            "created": 1,
            "choices": [{"index": 0, "text": "answer", "finish_reason": None}],
            "usage": usage,
        }

    chunks = [
        c
        async for c in ChatModelMixin._async_to_chat_completion_chunks(
            source(), ctx={"_anthropic_request": anthropic}
        )
    ]
    if anthropic:
        assert chunks[0]["usage"]["prompt_tokens"] == 100
        assert chunks[0]["usage"]["prompt_tokens_details"]["cached_tokens"] == 60
    else:
        assert chunks[0].get("usage") is None


@pytest.mark.asyncio
async def test_synthetic_reasoning_start_preserves_initial_cache_usage():
    from ..reasoning_parser import ReasoningParser

    parser = ReasoningParser(
        reasoning_start_tag="<think>",
        reasoning_end_tag="</think>",
        reasoning_content=True,
        auto_insert_start_tag=True,
    )
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 1,
        "total_tokens": 101,
        "prompt_tokens_details": {"cached_tokens": 60},
    }

    async def source():
        yield {
            "id": "test",
            "model": "test",
            "created": 1,
            "choices": [
                {"index": 0, "text": "plan</think>answer", "finish_reason": None}
            ],
            "usage": usage,
        }

    chunks = [
        c
        async for c in ChatModelMixin._async_to_chat_completion_chunks(
            source(),
            parser,
            ctx={
                "_anthropic_request": True,
                "reasoning_content": True,
                "enable_thinking": True,
            },
        )
    ]
    assert chunks[0]["usage"]["prompt_tokens"] == 100
    assert chunks[0]["usage"]["prompt_tokens_details"]["cached_tokens"] == 60


@pytest.mark.parametrize("model_name", ["qwen3", "llama-3.1-instruct", "seed-oss"])
@pytest.mark.parametrize("empty", [[], [{"type": "text", "text": ""}]])
@pytest.mark.parametrize("role", ["system", "user", "tool"])
def test_empty_text_parts_render_like_an_empty_string(model_name, empty, role):
    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin = ChatModelMixin()
    mixin.model_family = family

    def render(content):
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Delete a.txt"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "remove_file",
                            "arguments": '{"path": "a.txt"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ]
        next(m for m in messages if m["role"] == role)["content"] = content
        return mixin.get_full_context(messages, family.chat_template)

    assert render(deepcopy(empty)) == render("")


def test_single_image_content_is_kept():
    image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    messages = [{"role": "user", "content": [image]}]
    original = deepcopy(messages)
    ChatModelMixin().convert_messages_with_content_list_to_str_conversion(messages)
    assert messages == original


def test_multiple_images_without_text_render_as_empty_content():
    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "qwen3")
    mixin = ChatModelMixin()
    mixin.model_family = family
    images = [
        {"type": "image_url", "image_url": {"url": f"https://example.com/{n}.png"}}
        for n in ("a", "b")
    ]
    messages = [{"role": "user", "content": images}]
    prompt = mixin.get_full_context(messages, family.chat_template)

    assert "<|im_start|>user\n<|im_end|>" in prompt
    assert "example.com" not in prompt


def test_mixed_text_and_image_content_has_no_stray_newline():
    image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Describe it"}, image]},
        {"role": "user", "content": [image, {"type": "text", "text": "Hi"}]},
    ]
    ChatModelMixin().convert_messages_with_content_list_to_str_conversion(messages)
    assert [m["content"] for m in messages] == ["Describe it", "Hi"]


def test_raw_template_supports_strftime_now():
    template = "{{ strftime_now('%Y-%m-%d') }}"
    prompt = ChatModelMixin()._build_from_raw_template([], template)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", prompt)


def test_raw_template_can_omit_generation_prefix():
    from ..utils import ChatModelMixin

    model = ChatModelMixin()
    template = (
        "{{ messages[0].content }}{% if add_generation_prompt %}ASSISTANT{% endif %}"
    )
    messages = [{"role": "user", "content": "hello"}]
    assert model._build_from_raw_template(messages, template) == "helloASSISTANT"
    assert (
        model._build_from_raw_template(messages, template, add_generation_prompt=False)
        == "hello"
    )


@pytest.mark.parametrize("tokenizer_template", [False, True])
@pytest.mark.parametrize("content", [None, "omitted", ""])
@pytest.mark.parametrize("string_content", [False, True])
def test_tool_history_template_content_normalization(
    tokenizer_template, content, string_content
):
    from copy import deepcopy

    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    # A positive null-content guard must see null (including omitted content).
    # String-only templates must receive empty content before rendering.
    template = (
        "{% for message in messages %}"
        + ("{{ message.content + ':' }}" if string_content else "")
        + "{% if message['role'] == 'assistant' and "
        + (
            "message['content'] == ''"
            if string_content
            else "message['content'] is none"
        )
        + " %}{{ message.tool_calls[0].function.name }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}ASSISTANT{% endif %}"
    )
    messages = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [{"function": {"name": "Read", "arguments": "{}"}}],
        }
    ]
    if content == "omitted":
        del messages[0]["content"]
    original = deepcopy(messages)
    model = ChatModelMixin()
    model.model_family = SimpleNamespace(model_name="test", model_ability=["chat"])
    tokenizer = None
    if tokenizer_template:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
            ),
            unk_token="[UNK]",
            chat_template=template,
        )
    prompt = model.get_full_context(
        model.prefill_messages(messages),
        None if tokenizer_template else template,
        tokenizer=tokenizer,
        add_generation_prompt=False,
    )
    assert ("Read" in prompt) == (string_content or content != "")
    assert "ASSISTANT" not in prompt
    assert messages == original


@pytest.mark.parametrize("tokenizer_template", [False, True])
@pytest.mark.parametrize("content", [None, "omitted"])
def test_tool_history_trim_does_not_render_none(tokenizer_template, content):
    from copy import deepcopy

    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    template = (
        "{{ messages[0].content | trim }}"
        "{{ messages[0].tool_calls[0].function.name }}"
    )
    messages = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [{"function": {"name": "Read", "arguments": "{}"}}],
        }
    ]
    if content == "omitted":
        del messages[0]["content"]
    original = deepcopy(messages)
    model = ChatModelMixin()
    model.model_family = SimpleNamespace(model_name="test", model_ability=["chat"])
    tokenizer = None
    if tokenizer_template:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
            ),
            unk_token="[UNK]",
            chat_template=template,
        )
    assert (
        model.get_full_context(
            model.prefill_messages(messages),
            None if tokenizer_template else template,
            tokenizer=tokenizer,
        )
        == "Read"
    )
    assert messages == original


@pytest.mark.parametrize("selection", ["default", "tool_use", "named", "override"])
@pytest.mark.parametrize("null_content", [False, True])
@pytest.mark.parametrize("content", [None, "omitted", ""])
def test_tool_history_uses_selected_tokenizer_template(
    selection, null_content, content
):
    from copy import deepcopy

    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    null_template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'assistant' and message['content'] is none %}"
        "{{ message.tool_calls[0].function.name }}{% endif %}{% endfor %}"
    )
    string_template = (
        "{{ messages[0].content | trim }}"
        "{{ messages[0].tool_calls[0].function.name }}"
    )
    selected = null_template if null_content else string_template
    other = string_template if null_content else null_template
    templates = {"default": other, "tool_use": other, "named": other}
    if selection != "override":
        templates[selection] = selected
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template=templates,
    )
    messages = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [{"function": {"name": "Read", "arguments": "{}"}}],
        }
    ]
    if content == "omitted":
        del messages[0]["content"]
    original = deepcopy(messages)
    model = ChatModelMixin()
    model.model_family = SimpleNamespace(model_name="test", model_ability=["chat"])
    chat_template = {"named": "named", "override": selected}.get(selection)
    prompt = model.get_full_context(
        model.prefill_messages(messages),
        chat_template,
        tokenizer=tokenizer,
        tools=[] if selection == "tool_use" else None,
    )
    assert prompt == ("" if null_content and content == "" else "Read")
    assert messages == original


@pytest.mark.parametrize("role", ["assistant", "user", "tool"])
@pytest.mark.parametrize("tool_calls", [None, [], [{"function": {"name": "Read"}}]])
@pytest.mark.parametrize("content", [None, "omitted", "", "text", [{"text": "image"}]])
def test_prefill_messages_defers_only_assistant_tool_calls(role, tool_calls, content):
    from copy import deepcopy

    message = {"role": role, "content": content}
    if content == "omitted":
        del message["content"]
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    original = deepcopy(message)
    expected = content
    if content is None or content == "omitted":
        expected = None if role == "assistant" and tool_calls else ""
    assert ChatModelMixin.prefill_messages([message])[0]["content"] == expected
    assert message == original


@pytest.mark.parametrize("content", [None, ""])
def test_tool_history_normalization_preserves_template_errors(content):
    model = ChatModelMixin()
    messages = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [{"function": {"name": "Read"}}],
        }
    ]
    with pytest.raises(TypeError):
        model._build_from_raw_template(messages, "{{ 1 + 'invalid' }}")


@pytest.mark.parametrize("tokenizer_template", [False, True])
@pytest.mark.parametrize("error", ["{{ 1 + 'invalid' }}", "{{ missing() }}"])
def test_null_tool_content_does_not_retry_template_errors(tokenizer_template, error):
    from jinja2.exceptions import UndefinedError
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'assistant' and message['content'] is none %}"
        "{{ message.tool_calls[0].function.name }}" + error + "{% endif %}{% endfor %}"
    )
    model = ChatModelMixin()
    model.model_family = SimpleNamespace(model_name="test", model_ability=["chat"])
    tokenizer = None
    if tokenizer_template:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
            ),
            unk_token="[UNK]",
            chat_template=template,
        )
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "Read", "arguments": "{}"}}],
        }
    ]
    with pytest.raises(UndefinedError if "missing" in error else TypeError):
        model.get_full_context(
            messages, None if tokenizer_template else template, tokenizer=tokenizer
        )


_QWEN_XML_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "parameters": {
                "type": "object",
                "properties": {
                    "body": {"type": "string"},
                    "count": {"type": "integer"},
                },
            },
        },
    }
]


def _qwen_xml_stream_model():
    model = ChatModelMixin()
    model.model_uid = "qwen"
    model.model_family = None
    model.tool_parser = QwenToolParser()
    model.reasoning_parser = None
    return model


def _qwen_xml_completion(text, finish_reason=None):
    return generate_completion_chunk(
        text,
        finish_reason,
        chunk_id="qwen-xml-test",
        model_uid="qwen",
        prompt_tokens=7,
        completion_tokens=8,
        total_tokens=15,
    )


@pytest.mark.parametrize("stream_mode", ["async", "sync"])
async def test_qwen_xml_arguments_arrive_before_the_tool_closes(stream_mode):
    model = _qwen_xml_stream_model()
    prefix = [
        _qwen_xml_completion(text)
        for text in (
            "Preparing ",
            "<tool",
            "_call>\n<function=write_note>\n",
            "<parameter=count>\n3\n</parameter>\n<parameter=body>\n",
            '你好 "first"\n',
            "second\n",
            "</para",
        )
    ]
    suffix = [
        _qwen_xml_completion(text)
        for text in (
            "meter>\n</function>\n</tool_call>",
            '<tool_call>{"name":"write_note","arguments":{"body":"404"}}</tool_call>',
        )
    ] + [_qwen_xml_completion("", "stop")]
    seen = []

    def sync_source():
        yield from prefix
        seen.append("closing")
        yield from suffix

    def collect(chunk):
        seen.append(chunk["choices"][0])

    if stream_mode == "async":

        async def source():
            for chunk in sync_source():
                yield chunk

        async for chunk in model._async_to_tool_completion_chunks(
            source(), tools=_QWEN_XML_TOOLS
        ):
            collect(chunk)
    else:
        for chunk in model._to_tool_completion_chunks(
            sync_source(), tools=_QWEN_XML_TOOLS
        ):
            collect(chunk)

    boundary = seen.index("closing")
    choices = [value for value in seen if isinstance(value, dict)]
    assert "".join(c["delta"].get("content") or "" for c in choices) == "Preparing "
    before = [
        call for c in seen[:boundary] for call in c["delta"].get("tool_calls", ())
    ]
    assert len(before) >= 2
    assert "first" in "".join(call["function"]["arguments"] for call in before)

    calls = [
        call for choice in choices for call in choice["delta"].get("tool_calls", ())
    ]
    assert [c["index"] for c in calls if "id" in c] == [0, 1]
    assert len({c["id"] for c in calls if "id" in c}) == 2
    assert [c["function"]["name"] for c in calls if "name" in c["function"]] == [
        "write_note",
        "write_note",
    ]
    assert json.loads(
        "".join(c["function"]["arguments"] for c in calls if c["index"] == 0)
    ) == {
        "count": 3,
        "body": '你好 "first"\nsecond',
    }
    assert json.loads(
        "".join(c["function"]["arguments"] for c in calls if c["index"] == 1)
    ) == {
        "body": "404",
    }
    assert choices[-1]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("finish_reason", ["length", "stop"])
async def test_qwen_xml_truncated_stream_never_completes_tool_arguments(finish_reason):
    model = _qwen_xml_stream_model()

    async def source():
        yield _qwen_xml_completion(
            "<tool_call><function=write_note><parameter=body>partial"
        )
        yield _qwen_xml_completion("", finish_reason)

    stream = model._async_to_tool_completion_chunks(source(), tools=_QWEN_XML_TOOLS)
    partial = await anext(stream)
    args = partial["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
    assert "partial" in args
    with pytest.raises(json.JSONDecodeError):
        json.loads(args)
    assert (await anext(stream))["choices"][0]["finish_reason"] == "length"
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


async def test_qwen_xml_stream_reissues_rewritten_arguments_at_a_fresh_index():
    model = _qwen_xml_stream_model()

    async def source():
        yield _qwen_xml_completion(
            "<tool_call><function=write_note><parameter=body>first"
        )
        yield _qwen_xml_completion(
            "</parameter><parameter=body>second</parameter></function></tool_call>"
            '<tool_call>{"name":"write_note","arguments":{"body":"thi'
        )
        yield _qwen_xml_completion('rd"}}</tool_call>')
        yield _qwen_xml_completion("", "stop")

    stream = model._async_to_tool_completion_chunks(source(), tools=_QWEN_XML_TOOLS)
    choices = [chunk["choices"][0] async for chunk in stream]
    assert choices[-1]["finish_reason"] == "length"
    calls = [
        call for choice in choices for call in choice["delta"].get("tool_calls", [])
    ]
    assert [call["index"] for call in calls if "id" in call] == [0, 1, 2]
    arguments = [
        "".join(call["function"]["arguments"] for call in calls if call["index"] == i)
        for i in range(3)
    ]
    assert "first" in arguments[0]
    with pytest.raises(json.JSONDecodeError):
        json.loads(arguments[0])
    assert json.loads(arguments[1]) == {"body": "second"}
    assert json.loads(arguments[2]) == {"body": "third"}


async def test_qwen_xml_argument_stream_closes_its_source_on_cancel():
    model = _qwen_xml_stream_model()
    closed = asyncio.Event()

    async def source():
        try:
            yield _qwen_xml_completion(
                "<tool_call><function=write_note><parameter=body>partial"
            )
            await asyncio.Event().wait()
        finally:
            closed.set()

    stream = model._async_to_tool_completion_chunks(source(), tools=_QWEN_XML_TOOLS)
    assert (await anext(stream))["choices"][0]["delta"]["tool_calls"]
    await stream.aclose()
    assert closed.is_set()


_DEEPSEEK_HISTORY_PROMPT = (
    "<｜begin▁of▁sentence｜>You are helpful.<｜User｜>Hi<｜Assistant｜></think>"
    "Hello! How can I help?<｜end▁of▁sentence｜><｜User｜>What is 2+2?"
    "<｜Assistant｜></think>"
)


@pytest.mark.parametrize(
    "model_name, expected",
    [
        ("Deepseek-V3.1", _DEEPSEEK_HISTORY_PROMPT),
        ("DeepSeek-V3.2-Exp", _DEEPSEEK_HISTORY_PROMPT),
        (
            "deepseek-v2.5",
            "<｜begin▁of▁sentence｜>You are helpful.<｜User｜>Hi<｜Assistant｜>"
            "Hello! How can I help?<｜end▁of▁sentence｜><｜User｜>What is 2+2?"
            "<｜Assistant｜>",
        ),
    ],
)
def test_deepseek_templates_render_without_layout_whitespace(model_name, expected):
    # The expected prompts are what each model's Hugging Face chat template
    # renders: the indentation used to lay out the catalog template must not
    # reach the prompt.
    from .. import BUILTIN_LLM_FAMILIES

    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name)
    mixin = ChatModelMixin()
    mixin.model_family = family
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "What is 2+2?"},
    ]

    prompt = mixin.get_full_context(
        messages, family.chat_template, bos_token="<｜begin▁of▁sentence｜>"
    )

    assert prompt == expected


@pytest.mark.parametrize("reasoning_content", [False, True])
@pytest.mark.parametrize(
    "answer",
    [
        "The weather is sunny.",
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n'
        "</tool_call>",
        # A literal start tag after the reasoning must stay as it is.
        "Use the <think> tag.",
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "<think>"}}\n'
        "</tool_call>",
    ],
)
def test_tool_response_restores_reasoning_start_tag_like_stream(
    reasoning_content, answer
):
    # QwQ, DeepSeek-R1 and the Qwen3 thinking models open <think> in the
    # prompt, so the model output starts inside the reasoning. A request with
    # tools must get the same message whether it streams or not.
    texts = [f"Sample {i} thinks.\n</think>\n\n{answer}" for i in range(2)]
    mixin = ChatModelMixin()
    mixin.tool_parser = QwenToolParser()
    mixin.reasoning_parser = ReasoningParser(
        reasoning_content, "<think>", "</think>", auto_insert_start_tag=True
    )
    mixin.model_family = None
    mixin.model_uid = "qwq"
    tools = [{"type": "function", "function": {"name": "get_weather"}}]

    def completion(text, index=0, finish_reason="stop"):
        return {
            "id": "1",
            "object": "text_completion",
            "created": 0,
            "model": "qwq",
            "choices": [{"index": index, "text": text, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def message(choice):
        message = choice["message"]
        calls = [c["function"]["name"] for c in message["tool_calls"]]
        return message["content"], message.get("reasoning_content"), calls

    async def stream():
        async def chunks():
            # Markers are single tokens, so they arrive whole.
            for piece in re.split(r"(</think>|</?tool_call>)", texts[0]):
                if piece:
                    yield completion(piece, finish_reason=None)
            yield completion("", finish_reason="stop")

        content, reasoning, calls = "", None, []
        async for chunk in mixin._async_to_tool_completion_chunks(chunks()):
            for choice in chunk["choices"]:
                delta = choice["delta"]
                content += delta.get("content") or ""
                if delta.get("reasoning_content") is not None:
                    reasoning = (reasoning or "") + delta["reasoning_content"]
                calls += [
                    c["function"]["name"]
                    for c in delta.get("tool_calls") or []
                    if c["function"].get("name")
                ]
        return content, reasoning, calls

    both = completion(texts[0])
    both["choices"].append(completion(texts[1], index=1)["choices"][0])
    result = mixin._post_process_completion(None, "qwq", both, tools)
    first, second = (message(choice) for choice in result["choices"])

    assert first == asyncio.run(stream())
    if reasoning_content:
        assert first[1] == "\nSample 0 thinks.\n"
        assert second[1] == "\nSample 1 thinks.\n"
    else:
        assert first[0].startswith("<think>\nSample 0 thinks.\n</think>")
        assert second[0].startswith("<think>\nSample 1 thinks.\n</think>")
