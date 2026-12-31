# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import json
import logging
import threading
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


def actor_for(name, *, allow_batch=True, **methods):
    model = SimpleNamespace(
        model_uid="test",
        model_family=SimpleNamespace(to_description=lambda: {"model_type": "LLM"}),
        allow_batch=allow_batch,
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
@pytest.mark.parametrize(
    "stream,mode",
    [
        (False, "batch"),
        (True, "batch"),
        (True, "serial"),
        (True, "realtime"),
        (True, "priority"),
    ],
)
async def test_chat_diagnostics_follow_actor_output(events, sync, stream, mode):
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

    methods = {"chat": sync_infer} if sync else {"async_chat": infer}
    actor = actor_for(
        "llama.cpp" if sync else "Strata", allow_batch=mode == "batch", **methods
    )
    if mode == "realtime":
        actor._realtime_runtime = SimpleNamespace(active_count=0)
    options = {}
    if mode == "priority":
        actor._model.get_request_priority_capacity = lambda: 1
        options = {"_request_priority": -1, "_request_priority_capacity": 1}
    result = await actor.chat([], {"stream": stream}, request_id="private", **options)
    assert diagnostics.current_chat.get() is None
    if stream:
        assert not events
        result._actor_ref = actor
        queued = mode in ("serial", "realtime")
        assert actor._pending_requests.qsize() == int(queued)
        handler = (
            asyncio.create_task(actor._handle_pending_requests()) if queued else None
        )
        try:
            items = [
                json.loads(chunk.decode().removeprefix("data: "))
                async for chunk in result
            ]
        finally:
            if handler:
                handler.cancel()
                await asyncio.gather(handler, return_exceptions=True)
            if mode == "priority":
                actor._shutdown_request_priority_executor()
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


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["cancelled", "error", "completed"])
async def test_prefill_stream_records_one_outcome_after_first_token(events, end):
    from ...model.llm.prefill import PrefillAdmission, PrefillPolicy

    gate = PrefillAdmission(PrefillPolicy())

    async def infer(messages, config, request_id):
        ctx = diagnostics.current_chat.get()

        async def stream():
            async with gate.admit(request_id, 589824, diagnostics=ctx) as observe:
                observe(589824, 0, finished=False)
                yield {"choices": [{"delta": {"content": "hello"}}]}
                if end == "error":
                    raise RuntimeError("private message")
                observe(589824, 0)

        return stream()

    actor = actor_for("vLLM", async_chat=infer)
    result = await actor.chat([], {"stream": True}, request_id="private")
    result._actor_ref = actor
    result._gc_destroy = False
    await anext(result)
    assert not events
    if end != "cancelled":
        with pytest.raises(RuntimeError if end == "error" else StopAsyncIteration):
            await anext(result)
    await result.destroy()
    (row,) = events
    assert row["stage"] == "engine" and row["outcome"] == end
    assert row["prefill_class"] == "xl"
    assert row["local_first_output_ms"] >= row["local_admission_ms"] >= 0
    assert "private" not in json.dumps(row)
    assert gate.xl_stats["first_outputs"] == 1
    assert gate.xl_stats["active"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_prefill_timeout_retains_local_wait_without_a_token(events, stream):
    import time

    from ...model.llm.prefill import PrefillAdmission, PrefillPolicy
    from ..exceptions import RequestQueueFullError
    from ..large_prefill import PrefillRoute

    gate = PrefillAdmission(PrefillPolicy())

    async def infer(messages, config, request_id):
        ctx = diagnostics.current_chat.get()
        ctx.fields["xl_handoff_ms"] = 12

        async def frames():
            async with gate.admit(
                request_id,
                32768,
                route=PrefillRoute(deadline=time.monotonic() - 1),
                diagnostics=ctx,
            ):
                yield {}

        return frames() if stream else await anext(frames())

    actor = actor_for("vLLM", async_chat=infer)
    with pytest.raises(RequestQueueFullError):
        result = await actor.chat([], {"stream": stream}, request_id="private")
        result._actor_ref = actor
        result._gc_destroy = False
        await anext(result)
    (row,) = events
    assert row["outcome"] == "timeout"
    assert row["admission_class"] == "long_cold"
    assert row["local_admission_ms"] >= 0
    assert "local_first_output_ms" not in row and "prefill_class" not in row
    assert actor._routing_timings.samples == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [True, False])
async def test_stream_read_keeps_only_unexpected_tracebacks(redirect, caplog):
    from ..exceptions import PrefillRedirect

    error = PrefillRedirect(None, "pr-id") if redirect else ValueError("failed")

    async def stream():
        raise error
        yield  # pragma: no cover

    actor = actor_for("vLLM")
    actor._generators["inference"] = stream()
    with pytest.raises(type(error)):
        await actor.__xoscar_next__("inference")
    assert "inference" not in actor._generators
    assert ("Failed to read generator" in caplog.text) is not redirect


def test_redirect_log_is_bounded_and_off_the_calling_thread(monkeypatch, caplog):
    from concurrent.futures import ThreadPoolExecutor

    caplog.set_level(logging.INFO, logger=diagnostics.__name__)
    blocked, release = threading.Event(), threading.Event()
    written = []

    def slow_write(stage, **fields):
        blocked.set()
        assert release.wait(5)
        written.append((stage, fields, threading.get_ident()))

    monkeypatch.setattr(diagnostics, "record", slow_write)
    monkeypatch.setattr(diagnostics, "_redirect_slots", threading.BoundedSemaphore(1))
    with ThreadPoolExecutor(max_workers=1) as writer:
        monkeypatch.setattr(diagnostics, "_redirect_writer", writer)
        try:
            assert diagnostics.record_redirect(inference_id="hashed")
            assert blocked.wait(2)
            assert not diagnostics.record_redirect(inference_id="rejected")
            assert not written
        finally:
            release.set()
    (entry,) = written
    assert entry[:2] == ("prefill_redirect", {"inference_id": "hashed"})
    assert entry[2] != threading.get_ident()
    assert not diagnostics.record_redirect(inference_id="shutdown")


@pytest.mark.parametrize("mode", ["do_remote_decode", "do_remote_prefill"])
def test_pd_halves_do_not_contribute_routing_timings(mode):
    sample = diagnostics.ChatDiagnostics(
        "req", {}, {"_pd_kv_transfer_params": {mode: True}}
    )
    sample.routing = diagnostics.RoutingTimings()
    sample.fields.update(input_tokens=1000, cached_tokens=0, prefill_ms=80)
    sample.finish()
    assert sample.routing.samples == 0


def test_routing_timings_reject_missing_cached_usage_and_expire(monkeypatch):
    now = 120.0
    monkeypatch.setattr(diagnostics.time, "monotonic", lambda: now)
    timing = diagnostics.RoutingTimings()
    fields = {"input_tokens": 1100, "prefill_ms": 100, "queue_ms": 20}
    for cached in (None, -1, 1099, 1101, 100, 100):
        timing.observe(dict(fields, cached_tokens=cached), 2)
    assert timing.snapshot() is None
    timing.observe(dict(fields, cached_tokens=100), 2)
    assert timing.snapshot() == pytest.approx((60, 0.1))
    now += 61
    assert timing.snapshot() is None
    timing.observe(dict(fields, cached_tokens=100), 2)
    assert timing.snapshot() is None


@pytest.mark.asyncio
async def test_completed_chat_populates_routing_probe(events):
    async def infer(messages, config, request_id):
        ctx = diagnostics.current_chat.get()
        ctx.fields.update(prefill_ms=80.0, queue_ms=10.0)
        return {
            "choices": [],
            "usage": {
                "prompt_tokens": 1000,
                "prompt_tokens_details": {"cached_tokens": 200},
            },
        }

    actor = actor_for("vLLM", async_chat=infer)
    for i in range(3):
        await actor.chat([], {}, request_id=str(i))
    load, cost = await actor.get_chat_routing_cost()
    assert load == 0
    assert cost == pytest.approx((90, 0.1))
