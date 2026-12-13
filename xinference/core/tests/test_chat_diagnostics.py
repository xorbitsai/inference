# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ... import inference_diagnostics as diagnostics
from ..model import ModelActor
from ..utils import build_replica_model_uid


@pytest.fixture
def events(monkeypatch):
    result = []
    monkeypatch.setattr(diagnostics, "ENABLED", True)
    monkeypatch.setattr(
        diagnostics,
        "record",
        lambda stage, **fields: result.append(dict(stage=stage, **fields)),
    )
    return result


def actor_for(name, **methods):
    model = SimpleNamespace(
        model_uid="test",
        model_family=SimpleNamespace(to_description=lambda: {"model_type": "LLM"}),
        allow_batch=True,
        **methods,
    )
    actor = ModelActor(
        "localhost:1",
        "localhost:2",
        model,
        build_replica_model_uid("test", 2),
        model_engine=name,
    )
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    return actor


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("stream", [True, False])
async def test_chat_diagnostics_follow_actor_output(events, sync, stream):
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 6},
    }
    answer = {
        "id": "chatcmpl-rewritten",
        "choices": [{"delta": {"content": "secret"}}],
        "usage": usage,
    }
    frames = [
        {"id": answer["id"], "choices": [{"delta": {"role": "assistant"}}]},
        answer,
        {"id": answer["id"], "choices": []},
    ]

    async def async_frames():
        for frame in frames:
            yield frame

    async def infer(messages, config, request_id):
        assert request_id == "private"
        return async_frames() if stream else answer

    def sync_infer(messages, config):
        if stream:
            return (frame for frame in frames)
        return answer

    actor = (
        actor_for("llama.cpp", chat=sync_infer)
        if sync
        else actor_for("Strata", async_chat=infer)
    )
    result = await actor.chat([], {"stream": stream}, request_id="private")
    assert diagnostics.current_chat.get() is None
    if stream:
        assert not events
        result._actor_ref = actor
        items = [
            json.loads(chunk.decode().removeprefix("data: ")) async for chunk in result
        ]
        assert items == frames
    else:
        assert json.loads(result) == answer

    engine, link = events
    assert engine["stage"] == "engine"
    assert engine["name"] == ("llama.cpp" if sync else "Strata")
    assert engine["replica"] == 2
    assert engine["input_tokens"] == 10 and engine["output_tokens"] == 3
    assert engine["cached_tokens"] == 6
    assert 0 <= engine["actor_wait_ms"] <= engine["actor_ms"]
    assert ("actor_first_delta_ms" in engine) == stream
    assert not {"queue_ms", "prefill_ms", "decode_ms"}.intersection(engine)
    assert link == {
        "stage": "reply",
        "inference_id": diagnostics.correlation_id("chatprivate"),
        "response_id": diagnostics.correlation_id("chatcmpl-rewritten"),
    }
    for value in ("secret", "private", "chatcmpl-rewritten"):
        assert value not in json.dumps(events)


@pytest.mark.asyncio
async def test_pd_workers_share_an_id_without_duplicate_engine_events(events):
    async def infer(messages, config, request_id):
        await asyncio.sleep(0)
        return {"id": "chat" + request_id, "choices": []}

    async def run(name, mode):
        actor = actor_for(name, async_chat=infer)
        config = {"_pd_kv_transfer_params": {mode: True}}
        await actor.chat([], config, request_id="shared")

    await asyncio.gather(
        run("SGLang", "do_remote_decode"), run("TRT-LLM", "do_remote_prefill")
    )
    rows = {event["stage"]: event for event in events}
    assert len(events) == 2
    assert rows["pd_prefill"]["name"] == "SGLang"
    assert rows["engine"]["name"] == "TRT-LLM"
    assert rows["engine"]["pd_role"] == "decode"
    assert rows["pd_prefill"]["inference_id"] == rows["engine"]["inference_id"]
    assert all("cached_tokens" not in row for row in events)


@pytest.mark.asyncio
async def test_unread_stream_is_not_counted_as_completed(events):
    async def chunks():
        yield {"choices": []}

    async def infer(messages, config, request_id):
        return chunks()

    actor = actor_for("Transformers", async_chat=infer)
    result = await actor.chat([], {"stream": True}, request_id="cancel")
    result._actor_ref = actor
    result._gc_destroy = False
    await result.destroy()
    assert not events


def test_usage_does_not_pair_cached_tokens_with_a_changed_prompt():
    sample = diagnostics.ChatDiagnostics("req", {}, {})
    sample.usage({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 8}})
    sample.usage({"prompt_tokens": 10})
    assert sample.fields["cached_tokens"] == 8
    sample.usage({"prompt_tokens": 5})
    assert "cached_tokens" not in sample.fields
