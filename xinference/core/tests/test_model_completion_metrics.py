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
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from .. import model as model_module
from ..exceptions import PrefillRedirect
from ..large_prefill import PrefillRoute
from ..model import ModelActor
from .test_request_priority import _wait_for
from .test_request_tracking import _streaming_actor


@pytest.fixture
def inline_threads(monkeypatch):
    monkeypatch.setattr(
        "asyncio.to_thread", AsyncMock(side_effect=lambda fn, *a, **kw: fn(*a, **kw))
    )


def _actor(method, response):
    model = SimpleNamespace(
        model_family=SimpleNamespace(to_description=lambda: {}), allow_batch=True
    )
    if method == "speech":
        model.speech = lambda *args, **kwargs: response
    elif method == "async_speech":

        async def speech(*args, **kwargs):
            return response

        model.speech = model.async_speech = speech
    else:
        impl = (Mock if method == "generate" else AsyncMock)(return_value=response)
        setattr(model, method, impl)
    actor = ModelActor("test:123", "test:345", model, "test-model-0")  # type: ignore
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    return actor


def _assert_metrics(actor, tokens, stream):
    calls = actor.record_metrics.await_args_list
    for name, value in (
        ("input_tokens_total_counter", 7),
        ("output_tokens_total_counter", 3),
        ("generate_tokens_total", 3),
    ):
        recorded = [c.args[1:] for c in calls if c.args[0] == name]
        assert recorded == (
            [("add", {"labels": actor._metrics_labels, "value": value})]
            if tokens
            else []
        )
    ttft = [c.args[1:] for c in calls if c.args[0] == "time_to_first_token_seconds"]
    assert len(ttft) == 1
    op, data = ttft[0]
    assert op == "observe"
    assert data["labels"] == {**actor._metrics_labels, "stream": stream}
    assert data["value"] >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["generate", "async_generate", "chat"])
@pytest.mark.parametrize(
    "response,tokens",
    [
        pytest.param(
            {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}, True, id="tokens"
        ),
        ({"choices": []}, False),
        ({"usage": None}, False),
        ({"usage": "invalid"}, False),
        ({"usage": {"prompt_tokens": None, "completion_tokens": 3}}, False),
        ({"usage": {"prompt_tokens": 7, "completion_tokens": None}}, False),
    ],
)
async def test_non_stream_completion_metrics(inline_threads, method, response, tokens):
    actor = _actor(method, response)
    result = await (actor.chat([]) if method == "chat" else actor.generate("hi"))
    assert json.loads(result) == response
    _assert_metrics(actor, tokens, "false")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["generate", "async_generate"])
async def test_stream_generate_records_metrics_once(inline_threads, method):
    async def chunks():
        yield {"choices": [{"text": "hi"}]}
        yield {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}

    actor = _actor(method, chunks())
    result = await actor.generate("hi")
    result._actor_ref = actor
    result._gc_destroy = False
    assert len([chunk async for chunk in result]) == 2
    _assert_metrics(actor, True, "true")


@pytest.fixture
def request_clock(monkeypatch):
    clock = SimpleNamespace(now=100)
    monkeypatch.setattr(
        model_module,
        "time",
        SimpleNamespace(time=time.time, monotonic=lambda: clock.now),
    )
    return clock


def _request_metrics(actor, metric):
    return [
        call.args[1:]
        for call in actor.record_metrics.await_args_list
        if call.args[0] == f"model_request_{metric}"
    ]


async def _flush_stream_metrics(actor):
    await _wait_for(lambda: _request_metrics(actor, "duration_seconds"))
    # Let a wrong second outcome show up.
    for _ in range(5):
        await asyncio.sleep(0)


def _chunks(method, items, error=None):
    if method == "generate":

        def sync_chunks():
            yield from items
            if error is not None:
                raise error

        return sync_chunks()

    async def async_chunks():
        for item in items:
            yield item
        if error is not None:
            raise error

    return async_chunks()


@asynccontextmanager
async def _request_stream(actor, method, **kwargs):
    if method == "chat":
        stream = await actor.chat([], {"stream": True}, **kwargs)
    elif method == "speech":
        stream = await actor.speech("hi", "voice", stream=True, **kwargs)
    else:
        stream = await actor.generate("hi", {"stream": True}, **kwargs)
    stream._actor_ref = actor
    stream._gc_destroy = False
    try:
        yield stream
    finally:
        try:
            await stream.destroy()
        finally:
            await actor.decrease_serve_count()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,count", [("generate", 2), ("async_generate", 2), ("chat", 0)]
)
async def test_stream_duration_at_exhaustion(request_clock, method, count):
    actor = _actor(method, _chunks(method, [{"choices": []}] * count))
    async with _request_stream(actor, method) as stream:
        at_setup = _request_metrics(actor, "duration_seconds")
        assert _request_metrics(actor, "total") == [
            ("add", {"labels": {**actor._metrics_labels, "stream": "true"}, "value": 1})
        ]
        for _ in range(count):
            request_clock.now += 2
            assert await anext(stream) == b'data: {"choices": []}\r\n\r\n'
        before_eof = _request_metrics(actor, "duration_seconds")
        request_clock.now += 3
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    await _flush_stream_metrics(actor)

    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": count * 2 + 3})
    ]
    assert at_setup == before_eof == []
    assert len(_request_metrics(actor, "total")) == 1
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("fail", [False, True])
async def test_prefill_redirect_counts_only_the_serving_stream(
    request_clock, sync, fail
):
    error = ValueError("target failed") if fail else None
    target = _actor("chat", _chunks("chat", [{"choices": []}], error))
    source = _actor(
        "chat",
        _chunks("generate" if sync else "chat", [], PrefillRedirect(target, "pr-id")),
    )
    assert await target.reserve_chat_request("pr-id")
    target._prefill_routes = {"pr-id": PrefillRoute(deadline=request_clock.now + 10)}
    assert await source.reserve_reroutable_chat(((0, 1), (1, 2)), "", "source")
    async with _request_stream(source, "chat", _chat_reservation_id="source") as stream:
        request_clock.now += 3
        with pytest.raises(PrefillRedirect) as redirect:
            await anext(stream)
    async with _request_stream(
        redirect.value.model, "chat", _chat_reservation_id=redirect.value.reservation_id
    ) as stream:
        assert len(_request_metrics(target, "total")) == 1
        request_clock.now += 2
        await anext(stream)
        with pytest.raises(ValueError if fail else StopAsyncIteration):
            await anext(stream)
    await _flush_stream_metrics(target)

    assert not source._stream_finishes
    for metric in ("total", "duration_seconds", "errors_total"):
        assert not _request_metrics(source, metric)
    assert _request_metrics(target, "total") == [
        ("add", {"labels": {**target._metrics_labels, "stream": "true"}, "value": 1})
    ]
    assert _request_metrics(target, "duration_seconds") == [
        ("observe", {"labels": target._metrics_labels, "value": 2})
    ]
    assert len(_request_metrics(target, "errors_total")) == int(fail)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["local", "error", "empty", "unread", "cancel"])
async def test_reroutable_stream_counts_local_outcome_once(request_clock, outcome):
    entered = asyncio.Event()

    async def chunks():
        if outcome == "error":
            raise ValueError("engine failed")
        if outcome == "cancel":
            entered.set()
            await asyncio.Event().wait()
        if outcome != "empty":
            yield {"choices": []}
            yield {"choices": []}

    actor = _actor("chat", chunks())
    assert await actor.reserve_reroutable_chat(((0, 1), (1, 2)), "", "source")
    async with _request_stream(actor, "chat", _chat_reservation_id="source") as stream:
        assert not _request_metrics(actor, "total")
        request_clock.now += 3
        if outcome == "error":
            with pytest.raises(ValueError, match="engine failed"):
                await anext(stream)
        elif outcome == "cancel":
            read = asyncio.create_task(anext(stream))
            await asyncio.wait_for(entered.wait(), 3)
            read.cancel()
            with pytest.raises(asyncio.CancelledError):
                await read
        elif outcome == "local":
            await anext(stream)
            await _wait_for(lambda: _request_metrics(actor, "total"))
            assert not _request_metrics(actor, "duration_seconds")
            assert len([item async for item in stream]) == 1
        elif outcome == "empty":
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
    await _flush_stream_metrics(actor)
    assert len(_request_metrics(actor, "total")) == 1
    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": 3})
    ]
    assert len(_request_metrics(actor, "errors_total")) == int(outcome == "error")
    assert not actor._stream_finishes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,partial",
    [
        ("chat", False),
        ("async_generate", True),
        ("generate", True),
        ("chat", True),
    ],
)
async def test_stream_destroy_records_duration_once(request_clock, method, partial):
    actor = _actor(method, _chunks(method, [{"choices": []}, {"choices": []}]))
    async with _request_stream(actor, method) as stream:
        retained = actor._generators[stream._uid] if method == "chat" else None
        if partial:
            await anext(stream)
        request_clock.now += 5
        try:
            await stream.destroy()
            request_clock.now += 7
            await stream.destroy()
            await _flush_stream_metrics(actor)
            assert _request_metrics(actor, "duration_seconds") == [
                ("observe", {"labels": actor._metrics_labels, "value": 5})
            ]
        finally:
            if retained is not None:
                await retained.aclose()
    await _flush_stream_metrics(actor)

    assert len(_request_metrics(actor, "duration_seconds")) == 1
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,stop",
    [("generate", None), ("async_generate", "destroy"), ("async_generate", "cancel")],
)
async def test_stream_failure_records_error_once(request_clock, method, stop):
    engine_failure = ValueError("engine failed after a chunk")
    actor = _actor(method, _chunks(method, [{"choices": []}], engine_failure))
    async with _request_stream(actor, method, request_id="failed") as stream:
        assert await anext(stream) == b'data: {"choices": []}\r\n\r\n'
        request_clock.now += 4
        read = asyncio.create_task(anext(stream))
        if stop:
            done = actor._request_streams["failed"].done

            async def stop_after_failure():
                # Wake after the iterator ends but before Xoscar resumes.
                await done.wait()
                request_clock.now += 5
                if stop == "destroy":
                    await stream.destroy()
                else:
                    read.cancel()

            await asyncio.wait_for(stop_after_failure(), timeout=3)
        if stop == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await read
        else:
            with pytest.raises(ValueError, match="engine failed after a chunk"):
                await read
    await _flush_stream_metrics(actor)

    assert _request_metrics(actor, "errors_total") == [
        ("add", {"labels": actor._metrics_labels, "value": 1})
    ]
    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": 4})
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    ["async_generate", "generate", "speech"],
    ids=["async-cancel", "tracked-sync-cancel", "queued-speech-cancel-destroy"],
)
async def test_cancelled_stream_read_records_duration(request_clock, method):
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    async def async_chunks():
        entered.set()
        await asyncio.Event().wait()
        yield {"choices": []}

    def sync_chunks():
        yield b"chunk" if method == "speech" else {"choices": []}
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        raise ValueError("backend failed after cancellation")

    actor = _actor(
        method, async_chunks() if method == "async_generate" else sync_chunks()
    )
    handler = None
    if method == "speech":
        actor._lock = asyncio.Lock()
        handler = asyncio.create_task(actor._handle_pending_requests())
    kwargs = {} if handler else {"_priority_request_id": "read"}
    try:
        async with _request_stream(actor, method, **kwargs) as stream:
            generator = actor._generators[stream._uid]
            if method != "async_generate":
                await anext(stream)
            read = asyncio.create_task(anext(stream))
            try:
                await asyncio.wait_for(entered.wait(), timeout=3)
                if method != "async_generate":
                    await _wait_for(lambda: generator.gi_running)
                request_clock.now += 6
                read.cancel()
                if method != "generate":
                    with pytest.raises(asyncio.CancelledError):
                        await read
                if handler is not None:
                    await stream.destroy()
                    assert stream._uid not in actor._generators
                await _flush_stream_metrics(actor)
                assert _request_metrics(actor, "duration_seconds") == [
                    ("observe", {"labels": actor._metrics_labels, "value": 6})
                ]
            finally:
                request_clock.now += 7
                if not read.done():
                    read.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await read
                if method != "async_generate":
                    await _wait_for(lambda: not generator.gi_running)
    finally:
        if handler is not None:
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)
    await _flush_stream_metrics(actor)
    assert len(_request_metrics(actor, "duration_seconds")) == 1
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["idle", "sync-reading", "priority-fanout"])
async def test_stream_abort_records_duration_without_another_read(request_clock, case):
    reading = case == "sync-reading"
    method = "generate" if reading else "chat"
    actor, _, _ = _streaming_actor("chat", native=False)
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def blocked_chunks():
        yield {"choices": []}
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        raise ValueError("backend failed after abort")

    if reading:
        actor = _actor("generate", blocked_chunks())
    elif case == "priority-fanout":

        async def abort_generation(*args):
            request_clock.now += 5
            await asyncio.sleep(0)
            return "NO_OP"

        actor._serving_generation = SimpleNamespace(abort_request=abort_generation)
    kwargs = {"_priority_request_id": "abort"} if reading else {"request_id": "abort"}
    async with _request_stream(actor, method, **kwargs) as stream:
        await anext(stream)
        read = asyncio.create_task(anext(stream)) if reading else None
        try:
            if read is not None:
                await asyncio.wait_for(entered.wait(), timeout=3)
            request_clock.now += 8
            assert await actor.abort_request("abort", block_duration=0) == "DONE"
            if read is not None:
                await _flush_stream_metrics(actor)
                assert "abort" in actor._request_streams
        finally:
            if read is not None:
                request_clock.now += 5
            release.set()
        if read is not None:
            with pytest.raises(ValueError, match="backend failed after abort"):
                await read
        await _flush_stream_metrics(actor)
        durations = _request_metrics(actor, "duration_seconds")
        assert durations == [("observe", {"labels": actor._metrics_labels, "value": 8})]
        if read is None:
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
async def test_abort_of_stream_registered_during_fanout(request_clock):
    fanout, reading = asyncio.Event(), asyncio.Event()

    async def abort_generation(*args):
        fanout.set()
        await reading.wait()
        return "NO_OP"

    async def chunks():
        reading.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            request_clock.now += 5
            raise ValueError("backend stopped the read")
        yield

    actor = _actor("async_generate", chunks())
    actor._retiring_generations = [SimpleNamespace(abort_request=abort_generation)]
    abort = asyncio.create_task(actor.abort_request("r", block_duration=0))
    await asyncio.wait_for(fanout.wait(), timeout=3)
    async with _request_stream(actor, "generate", request_id="r") as stream:
        request_clock.now += 8
        with pytest.raises(ValueError, match="backend stopped the read"):
            await asyncio.wait_for(anext(stream), timeout=3)
        assert await abort == "DONE"
    await _flush_stream_metrics(actor)
    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": 8})
    ]
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
async def test_untracked_read_keeps_generator_during_destroy():
    async def chunks():
        yield b"chunk"

    actor = _actor("async_speech", chunks())
    async with _request_stream(actor, "speech") as stream:
        assert await asyncio.gather(anext(stream), stream.destroy()) == [b"chunk", None]
    await _flush_stream_metrics(actor)
    assert len(_request_metrics(actor, "duration_seconds")) == 1
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["abort", "drain"])
async def test_serialized_stream_stop_does_not_wait_for_native_work(
    request_clock, stop
):
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def chunks():
        yield {"choices": []}
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        raise ValueError("backend failed after the stop")

    actor = _actor("async_generate", chunks())
    actor._lock = asyncio.Lock()
    actor._realtime_runtime = SimpleNamespace(active_count=0, stop=AsyncMock())
    handler = asyncio.create_task(actor._handle_pending_requests())
    # An abort cancels the task that opened the stream.
    stream = await asyncio.create_task(
        actor.generate("hi", {"stream": True}, request_id="r")
    )
    stream._actor_ref = actor
    stream._gc_destroy = False
    (lease,) = actor._realtime_file_streams
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        await anext(stream)
        request_clock.now += 8
        stopping = asyncio.create_task(
            actor.abort_request("r", block_duration=0)
            if stop == "abort"
            else actor._drain_realtime()
        )
        await _flush_stream_metrics(actor)
        assert not lease.done.done()
        request_clock.now += 5
        release.set()
        await stopping
        await asyncio.wait_for(lease.done, timeout=3)
        await stream.destroy()
        assert _request_metrics(actor, "duration_seconds") == [
            ("observe", {"labels": actor._metrics_labels, "value": 8})
        ]
        assert not _request_metrics(actor, "errors_total")
    finally:
        release.set()
        handler.cancel()
        await asyncio.gather(handler, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop", ["abort", "cancel", "native-destroy", "untracked-cancel", "queued-failure"]
)
async def test_stream_stop_during_read_does_not_record_an_error(request_clock, stop):
    entered = asyncio.Event()
    tracked = stop in ("abort", "cancel")
    method = "chat" if tracked else "speech"

    async def chunks():
        if stop == "queued-failure":
            entered.set()
            raise ValueError("backend failed before cancellation")
        yield b"chunk" if method == "speech" else {"choices": []}
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if stop == "untracked-cancel":
                request_clock.now += 4
        raise ValueError("backend stopped the read")

    if method == "speech":
        actor = _actor("async_speech", chunks())
        if stop == "native-destroy":
            actor._model.realtime_native_async = True
    else:
        actor = _actor("async_chat", chunks())
    kwargs = {"request_id": "abort"} if tracked else {}
    async with _request_stream(actor, method, **kwargs) as stream:
        if stop == "queued-failure":
            request_clock.now += 4
        else:
            await anext(stream)
        read = asyncio.create_task(anext(stream))

        async def stop_read():
            # Cancel on the same wakeup, before the queued failure is processed.
            await entered.wait()
            request_clock.now += 9
            if stop == "abort":
                assert await actor.abort_request("abort", block_duration=0) == "DONE"
            elif stop == "native-destroy":
                await stream.destroy()
            else:
                read.cancel()

        try:
            await asyncio.wait_for(stop_read(), timeout=3)
            if stop == "queued-failure":
                with pytest.raises(asyncio.CancelledError):
                    await read
            else:
                with pytest.raises(ValueError, match="backend stopped the read"):
                    await read
        finally:
            if not read.done():
                read.cancel()
            await asyncio.gather(read, return_exceptions=True)
    await _flush_stream_metrics(actor)
    duration = 4 if stop == "queued-failure" else 9
    errors = _request_metrics(actor, "errors_total")
    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": duration})
    ]
    assert errors == (
        [("add", {"labels": actor._metrics_labels, "value": 1})]
        if stop == "queued-failure"
        else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tracked", [False, True])
async def test_cancellation_wins_over_a_later_sync_failure(request_clock, tracked):
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def chunks():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        raise ValueError("backend failed after cancellation")
        yield

    actor = _actor("generate", chunks())
    kwargs = {"_priority_request_id": "read"} if tracked else {}
    async with _request_stream(actor, "generate", **kwargs) as stream:
        generator = actor._generators[stream._uid]
        read = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(entered.wait(), timeout=3)
            read.cancel()
        finally:
            release.set()
        # Hold the actor loop until the worker thread has finished.
        deadline = time.monotonic() + 3
        while generator.gi_running:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        with pytest.raises(asyncio.CancelledError):
            await read
    await _flush_stream_metrics(actor)
    assert len(_request_metrics(actor, "duration_seconds")) == 1
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
@pytest.mark.parametrize("read_done", [False, True], ids=["encoded", "returned"])
async def test_cancelled_read_with_a_ready_chunk(monkeypatch, request_clock, read_done):
    actor, closed, _ = _streaming_actor("chat", native=False)
    encoding, encoded = asyncio.Event(), asyncio.get_running_loop().create_future()

    async def encode(*args):
        encoding.set()
        return await encoded

    async with _request_stream(actor, "chat", request_id="r") as stream:
        monkeypatch.setattr("asyncio.to_thread", encode)
        read = asyncio.create_task(anext(stream))
        await asyncio.wait_for(encoding.wait(), timeout=3)
        encoded.set_result(b"chunk")
        if read_done:
            inner = actor._native_stream_next[stream._uid]
            deadline = time.monotonic() + 3
            while not inner.done():
                assert time.monotonic() < deadline
                await asyncio.sleep(0)
        request_clock.now += 4
        assert read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
        # A completed read leaves its chunk suspended until explicit destroy.
        assert closed.is_set() == (not read_done)
        assert ("r" in actor._running_tasks) == read_done
        assert ("r" in actor._request_streams) == read_done
        assert actor._request_priority_scheduler.idle == (not read_done)
        request_clock.now += 5
    assert closed.is_set() and actor._request_priority_scheduler.idle
    await _flush_stream_metrics(actor)
    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": 4})
    ]
    assert not _request_metrics(actor, "errors_total")


@pytest.mark.asyncio
@pytest.mark.parametrize("raising", [False, True], ids=["stalled", "raising"])
async def test_stream_end_does_not_wait_for_metrics(caplog, raising):
    entered, release = asyncio.Event(), asyncio.Event()
    failure = ValueError("engine failed") if raising else None
    actor = _actor("async_chat", _chunks("chat", [{"choices": []}], failure))
    actor._request_limits = 1

    async def record(name, *args):
        if name == "model_request_duration_seconds":
            entered.set()
            if raising:
                raise RuntimeError("metrics unavailable")
            await release.wait()

    try:
        caplog.set_level("DEBUG", logger=model_module.__name__)
        async with _request_stream(actor, "chat", request_id="metrics") as stream:
            actor.record_metrics.side_effect = record
            if raising:
                await anext(stream)
                with pytest.raises(ValueError, match="engine failed"):
                    await asyncio.wait_for(anext(stream), timeout=3)
            else:
                await asyncio.wait_for(stream.destroy(), timeout=3)
        await asyncio.wait_for(entered.wait(), timeout=3)
        assert actor._serve_count == 0
        assert not actor._generators
        if raising:
            assert len(_request_metrics(actor, "errors_total")) == 1
            assert "metrics unavailable" in caplog.text
    finally:
        release.set()
        await _flush_stream_metrics(actor)


@pytest.mark.asyncio
async def test_non_stream_failure_metrics(request_clock):
    actor = _actor("async_generate", None)

    async def fail(*args, **kwargs):
        request_clock.now += 2
        raise ValueError("engine failed")

    async def record(name, *args):
        if name == "model_request_total":
            request_clock.now += 3
        elif name == "model_request_duration_seconds":
            raise RuntimeError("metrics unavailable")

    actor._model.async_generate = fail
    actor.record_metrics.side_effect = record
    with pytest.raises(ValueError, match="engine failed"):
        await actor.generate("hi")
    assert _request_metrics(actor, "duration_seconds") == [
        ("observe", {"labels": actor._metrics_labels, "value": 2})
    ]
    assert _request_metrics(actor, "errors_total") == [
        ("add", {"labels": actor._metrics_labels, "value": 1})
    ]
