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

"""``/v1/chat/completions`` streams send usage once with ``include_usage``."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import sse_starlette

from .. import restful_api
from ..openai_stream_usage import null_choice_usage, nulls_choice_usage
from .test_llm_request_abort import _new_api, _Request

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

    model = SimpleNamespace(
        uid=b"m-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=generate()),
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


@pytest.mark.asyncio
@pytest.mark.parametrize("include_usage", [True, False])
async def test_actor_metrics_still_read_engine_usage(include_usage):
    # The API normalizes after the actor, so the actor's token metrics still
    # see the engine's usage, including when include_usage is omitted and the
    # finish_reason chunk is the last one.
    from ...core.model import ModelActor

    chunks = _chunks("engine")
    if not include_usage:
        chunks = chunks[:-1]

    async def generate():
        for chunk in chunks:
            yield chunk

    actor = ModelActor.__new__(ModelActor)
    actor._model = SimpleNamespace()
    actor._metrics_labels = {}
    actor.record_metrics = AsyncMock()
    actor._record_completion_metrics = AsyncMock()
    items = [item async for item in actor._to_async_gen("json", generate())]
    assert len(items) == len(chunks)
    actor._record_completion_metrics.assert_awaited_once()
    kwargs = actor._record_completion_metrics.await_args.kwargs
    assert (kwargs["prompt_tokens"], kwargs["completion_tokens"]) == (3, 2)
