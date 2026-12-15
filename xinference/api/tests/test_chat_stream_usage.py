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

"""``/v1/chat/completions`` and ``/v1/completions`` streams send usage once
with ``include_usage`` and end with ``[DONE]``."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Optional
from unittest.mock import ANY, AsyncMock

import pytest
import sse_starlette

from .. import restful_api
from ..openai_stream_usage import null_choice_usage, nulls_choice_usage
from .test_llm_request_abort import _new_api, _Request

if TYPE_CHECKING:
    from ...types import PytorchGenerateConfig

USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def _event(chunk):
    # The bytes the model actor streams for one chunk.
    return sse_starlette.sse.ensure_bytes(dict(data=json.dumps(chunk)), None)


def _choice(content, finish_reason=None):
    return {"index": 0, "delta": {"content": content}, "finish_reason": finish_reason}


def _chunks(engine):
    if engine == "harmony":
        # GPT-OSS Harmony rebuilds choice chunks without a usage key.
        content = [{"id": "c", "choices": [_choice("Hi")]}]
        finish = {"id": "c", "choices": [_choice("", "stop")]}
    else:
        # vLLM, SGLang, MLX and Transformers: usage null on content chunks,
        # the totals on the finish_reason chunk.
        content = [{"id": "c", "choices": [_choice("Hi")], "usage": None}]
        finish = {"id": "c", "choices": [_choice("", "stop")], "usage": USAGE}
    return [*content, finish, {"id": "c", "choices": [], "usage": USAGE}]


async def _stream(monkeypatch, chunks, stream_options):
    async def generate():
        for chunk in chunks:
            yield _event(chunk)

    return await _stream_chat(
        monkeypatch, AsyncMock(return_value=generate()), stream_options
    )


async def _stream_chat(
    monkeypatch: pytest.MonkeyPatch,
    chat: Callable[..., Awaitable[AsyncIterator[bytes]]],
    stream_options: Optional[dict],
    **generate_options: Any,
) -> list[bytes]:
    model = SimpleNamespace(
        uid=b"m-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        decrease_serve_count=AsyncMock(),
        chat=chat,
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        **generate_options,
    }
    if stream_options is not None:
        body["stream_options"] = stream_options
    response = await api.create_chat_completion(_Request(body))
    items = [item async for item in response.body_iterator]
    if response.background is not None:
        await response.background()
    assert items[-1] == "[DONE]"
    return items[:-1]


def _parse(item):
    return json.loads(bytes(item)[5:].strip())


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["engine", "harmony"])
async def test_include_usage_sends_totals_once(monkeypatch, engine):
    items = await _stream(monkeypatch, _chunks(engine), {"include_usage": True})
    chunks = [_parse(item) for item in items]
    # Every chunk with choices has ``usage: null``; only the final
    # empty-choices chunk carries the totals.
    assert [chunk["usage"] for chunk in chunks] == [None, None, USAGE]
    assert chunks[-1]["choices"] == []
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream_options",
    [
        None,
        {"include_usage": False},
        {"include_usage": True, "continuous_usage_stats": True},
    ],
)
async def test_other_modes_pass_chunks_through(monkeypatch, stream_options):
    chunks = _chunks("engine")
    items = await _stream(monkeypatch, chunks, stream_options)
    assert items == [_event(chunk) for chunk in chunks]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream_options",
    [
        None,
        {"include_usage": True},
        {"include_usage": True, "continuous_usage_stats": True},
    ],
    ids=["omitted", "final", "continuous"],
)
async def test_transformers_chat_stream_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stream_options: Optional[dict]
) -> None:
    from ...core.model import ModelActor
    from ...model.llm.transformers.core import PytorchChatModel
    from ...model.llm.transformers.tests.test_batch_inference import (
        _load_token_stream_model,
    )

    model = _load_token_stream_model(
        monkeypatch, tmp_path, PytorchChatModel, {"enable_chunked_prefill": False}
    )
    actor = ModelActor.__new__(ModelActor)
    actor._model = model
    actor._metrics_labels = {}
    metrics = AsyncMock()
    monkeypatch.setattr(actor, "record_metrics", AsyncMock())
    monkeypatch.setattr(actor, "_record_completion_metrics", metrics)

    async def chat(
        messages: list[dict], config: "PytorchGenerateConfig", **kwargs: Any
    ) -> AsyncIterator[bytes]:
        return actor._to_async_gen("json", await model.chat(messages, config))

    try:
        items = await _stream_chat(
            monkeypatch,
            chat,
            stream_options,
            max_tokens=5,
            temperature=0,
            repetition_penalty=1.0,
        )
    finally:
        await model.stop_scheduler()

    metrics.assert_awaited_once_with(ANY, prompt_tokens=14, completion_tokens=5)
    chunks = [_parse(item) for item in items]
    usage = {"prompt_tokens": 14, "completion_tokens": 5, "total_tokens": 19}
    if stream_options:
        summary = chunks.pop()
        assert (summary["choices"], summary["usage"]) == ([], usage)
    assert all(chunk["choices"] for chunk in chunks)
    reasons = [chunk["choices"][0]["finish_reason"] for chunk in chunks]
    assert reasons == [None] * (len(reasons) - 1) + ["length"]
    if stream_options == {"include_usage": True}:
        assert all(chunk["usage"] is None for chunk in chunks)
    else:
        assert all(chunk.get("usage") is None for chunk in chunks[:-1])
        assert chunks[-1]["usage"] == usage


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"include_usage": True}, True),
        ({"include_usage": True, "continuous_usage_stats": True}, False),
        ({"include_usage": True, "continuous_usage_stats": False}, True),
        ({"include_usage": False}, False),
        ({"include_usage": "true"}, False),
        (None, False),
        ("include_usage", False),
    ],
)
def test_nulls_choice_usage(options, expected):
    body = {} if options is None else {"stream_options": options}
    assert nulls_choice_usage(body) is expected


def test_null_choice_usage_leaves_other_items_alone():
    usage_only = _event({"choices": [], "usage": USAGE})
    error = _event({"error": {"message": "boom"}})
    already_null = _event({"choices": [_choice("Hi")], "usage": None})
    for item in (
        usage_only,
        error,
        already_null,
        "[DONE]",
        b"data: not json\r\n\r\n",
        {"data": "x"},
    ):
        assert null_choice_usage(item) is item
    text = _event({"choices": [_choice("Hi")], "usage": USAGE}).decode()
    assert json.loads(null_choice_usage(text)[5:])["usage"] is None


def _completion_chunks():
    # Transformers and vLLM generate streams: running usage on every chunk,
    # then the totals again on a final chunk with empty choices.
    def text(content, finish_reason, completion_tokens):
        return {
            "id": "c",
            "object": "text_completion",
            "choices": [{"index": 0, "text": content, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": completion_tokens,
                "total_tokens": 3 + completion_tokens,
            },
        }

    return [
        text("Hi", None, 1),
        text("!", None, 2),
        text("", "stop", 2),
        {"id": "c", "object": "text_completion", "choices": [], "usage": USAGE},
    ]


async def _stream_completion(monkeypatch, chunks, stream_options):
    async def generate():
        for chunk in chunks:
            yield _event(chunk)

    model = SimpleNamespace(
        uid=b"m-rep0",
        generate=AsyncMock(return_value=generate()),
        decrease_serve_count=AsyncMock(),
        is_vllm_backend=AsyncMock(return_value=False),
    )

    async def require_model(*_args, **_kwargs):
        return model

    monkeypatch.setattr(restful_api, "require_model", require_model)
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_engine": "Transformers"})
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    body = {"model": "m", "prompt": "hello", "stream": True}
    if stream_options is not None:
        body["stream_options"] = stream_options
    response = await api.create_completion(_Request(body))
    items = [item async for item in response.body_iterator]
    if response.background is not None:
        await response.background()
    return items


@pytest.mark.asyncio
async def test_completion_include_usage_sends_totals_once(monkeypatch):
    items = await _stream_completion(
        monkeypatch, _completion_chunks(), {"include_usage": True}
    )
    assert items[-1] == "[DONE]"
    chunks = [_parse(item) for item in items[:-1]]
    assert [chunk["usage"] for chunk in chunks] == [None, None, None, USAGE]
    assert [chunk["choices"][0]["text"] for chunk in chunks[:-1]] == ["Hi", "!", ""]
    assert chunks[-1]["choices"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream_options",
    [
        None,
        {"include_usage": False},
        {"include_usage": True, "continuous_usage_stats": True},
    ],
)
async def test_completion_other_modes_pass_chunks_through(monkeypatch, stream_options):
    chunks = _completion_chunks()
    items = await _stream_completion(monkeypatch, chunks, stream_options)
    assert items == [*(_event(chunk) for chunk in chunks), "[DONE]"]
