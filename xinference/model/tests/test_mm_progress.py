# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import hashlib
import json
import sys
import tempfile
from types import SimpleNamespace as NS

import pytest

from ..llm.vllm import mm_progress as progress


@pytest.fixture
def stream():
    # Keep the address below the platform's UNIX socket path limit.
    with tempfile.TemporaryDirectory(prefix="mm-") as directory:
        events = NS(endpoint=f"ipc://{directory}/events")
        args = NS(scheduler_cls=None)
        channel = progress.ChunkProgress.configure(args, events)
        assert args.scheduler_cls.endswith(".ProgressScheduler")
        try:
            yield channel, events
        finally:
            channel.close()


def test_keep_custom_scheduler_and_require_private_endpoint(stream):
    _, events = stream
    args = NS(scheduler_cls="existing.Custom")
    assert progress.ChunkProgress.configure(args, events) is None
    assert args.scheduler_cls == "existing.Custom"
    args.scheduler_cls = None
    assert progress.ChunkProgress.configure(args, None) is None
    assert progress.ChunkProgress.configure(args, events) is None  # already bound
    assert args.scheduler_cls is None


def step(offset, count, *, first=False):
    return NS(
        scheduled_new_reqs=(
            [NS(req_id="internal", num_computed_tokens=offset)] if first else []
        ),
        scheduled_cached_reqs=NS(
            req_ids=[] if first else ["internal"],
            num_computed_tokens=[] if first else [offset],
        ),
        num_scheduled_tokens={"internal": count},
    )


def request():
    return NS(
        sampling_params=NS(extra_args={"keep": "original"}),
        is_finished=lambda: False,
        num_prompt_tokens=19404,
        num_computed_tokens=19410,  # live scheduler cursor includes future steps
        num_stale_output_tokens=0,
        num_preemptions=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_scheduler_reports_only_completed_prompt_chunks(
    stream, monkeypatch, asynchronous
):
    channel, events = stream
    config = NS(
        kv_events_config=events,
        scheduler_config=NS(async_scheduling=asynchronous),
    )
    req = request()
    result = NS(req_ids=["internal"], kv_connector_output=None)
    updates = []
    ready = asyncio.Event()

    def callback(done, remaining):
        updates.append((done, remaining))
        ready.set()

    class Native:
        def __init__(self, *, vllm_config):
            self.requests = {"internal": req}

        def update_from_output(self, batch, output):
            channel._receive()
            assert not ready.is_set()
            if output is not result:
                raise RuntimeError("GPU failure")
            return "output"

    native = "async_scheduler" if asynchronous else "scheduler"
    monkeypatch.setitem(
        sys.modules,
        f"vllm.v1.core.sched.{native}",
        NS(Scheduler=Native, AsyncScheduler=Native),
    )
    scheduler = progress.ProgressScheduler(vllm_config=config)
    try:
        channel.tag("external", req.sampling_params)
        assert req.sampling_params.extra_args == {"keep": "original"}
        stop = channel.watch("external", callback)
        channel.tag("external", req.sampling_params)
        assert req.sampling_params.extra_args["keep"] == "original"
        first = step(0, 16384, first=True)
        with pytest.raises(RuntimeError, match="GPU failure"):
            scheduler.update_from_output(first, NS(**vars(result)))
        assert scheduler.update_from_output(first, result) == "output"
        await asyncio.wait_for(ready.wait(), 1)
        assert updates == [(16384, 3020)]
        ready.clear()
        scheduler.update_from_output(first, result)  # duplicate datagram
        scheduler.update_from_output(step(16384, 3023), result)  # 3 draft tokens
        await asyncio.wait_for(ready.wait(), 1)
        assert updates == [(16384, 3020), (19404, 0)]
        ready.clear()
        stop()
        stop = channel.watch("external", callback)
        scheduler.update_from_output(first, result)  # recycled external ID
        channel._receive()
        assert not ready.is_set()
        channel.tag("external", req.sampling_params)
        scheduler.update_from_output(step(19264, 140, first=True), result)
        await asyncio.wait_for(ready.wait(), 1)
        assert updates[-1] == (140, 0)
        stop()
        assert not channel.pending and not channel.tickets
    finally:
        scheduler._chunk_socket.close()


@pytest.mark.asyncio
async def test_skip_unsafe_or_irrelevant_results(stream):
    channel, _ = stream
    req = request()
    unwatch = channel.watch("test", lambda *a: None)
    channel.tag("test", req.sampling_params)
    result = NS(req_ids=["internal"], kv_connector_output=None)

    def chunks(offset=0):
        return list(progress._chunks({"internal": req}, step(offset, 32), result))

    assert len(chunks()) == 1
    assert not chunks(19404)
    result.kv_connector_output = NS(failed_recving=set(), invalid_block_ids={1})
    assert not chunks()
    result.kv_connector_output = None
    req.num_preemptions = 1
    assert not chunks()
    req.num_preemptions = 0
    req.num_stale_output_tokens = 12
    assert not chunks()
    req.num_stale_output_tokens = 0
    req.is_finished = lambda: True
    assert not chunks()
    unwatch()


@pytest.mark.asyncio
async def test_lost_out_of_order_and_cancelled_datagrams(stream):
    import socket

    channel, _ = stream
    updates = []
    stop = channel.watch("one", lambda d, r: updates.append((d, r)))
    key = channel.tickets["one"]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as worker:
        worker.connect(channel.sock.getsockname())
        worker.setblocking(False)
        worker.send(b"malformed")
        worker.send(progress._ROW.pack(key, 20, 80))
        worker.send(progress._ROW.pack(key, 20, 40))  # second step was lost
        worker.send(progress._ROW.pack(key, 20, 60))  # stale
        channel._receive()
        assert updates == [(20, 80), (40, 40)]
        worker.send(progress._ROW.pack(key, 40, 0))
        stop()
        channel._receive()
        assert updates == [(20, 80), (40, 40)]
        assert not channel.pending and not channel.tickets


def test_step_trace_controls_mixed_decode_and_excluded(monkeypatch, tmp_path):
    path = tmp_path / "steps.jsonl"
    monkeypatch.setenv("XINFERENCE_MM_STEP_TRACE", "1")
    monkeypatch.setenv("XINFERENCE_MM_STEP_FILE", str(path))
    requests = {rid: request() for rid in ["hot", "cold", "decode", "missing", "bad"]}
    with tempfile.TemporaryDirectory(prefix="mm-") as directory:
        endpoint = NS(endpoint=f"ipc://{directory}/events")
        config = NS(kv_events_config=endpoint)
        stream = progress.ChunkProgress.configure(NS(scheduler_cls=None), endpoint)
        for rid in ("hot", "cold", "decode"):
            params = requests[rid].sampling_params
            stream.tag(rid + "-private", params)
            assert params.extra_args["keep"] == "original"
            assert progress._KEY not in params.extra_args
        requests["bad"].sampling_params.extra_args[progress._TRACE] = "private"
        batch = NS(
            scheduled_new_reqs=[NS(req_id="hot", num_computed_tokens=19264)],
            scheduled_cached_reqs=NS(
                req_ids=["cold", "decode", "missing", "bad"],
                num_computed_tokens=[16384, 19408, 0, 0],
            ),
            num_scheduled_tokens={
                "hot": 143,
                "cold": 3020,
                "decode": 4,
                "missing": 4,
                "bad": 1,
            },
        )
        result = NS(req_ids=list(requests), kv_connector_output=None)

        class Base:
            def __init__(self, *, vllm_config):
                self.requests = requests.copy()

            def update_from_output(self, batch, output):
                if output is not result:
                    raise ValueError
                self.requests.clear()
                return "ok"

            def shutdown(self):
                pass

        class Scheduler(progress._CompletedChunks, Base):
            pass

        scheduler = Scheduler(vllm_config=config)
        try:
            with pytest.raises(ValueError):
                scheduler.update_from_output(batch, NS(**vars(result)))
            assert scheduler.update_from_output(batch, result) == "ok"
            scheduler.requests = requests
            result.kv_connector_output = NS(
                failed_recving={"cold"}, invalid_block_ids=set()
            )
            scheduler.update_from_output(batch, result)
        finally:
            scheduler.shutdown()
            stream.close()

    def digest(name):
        return hashlib.sha256(f"chat{name}-private".encode()).hexdigest()[:16]

    raw = path.read_text()
    assert "private" not in raw
    first, second = map(json.loads, raw.splitlines())
    assert [first["seq"], second["seq"]] == [1, 2]
    assert 0 < first["ns"] <= second["ns"]
    assert first["excluded"] == 2
    assert first["rows"] == [
        [digest("hot"), 19264, 140, 3],
        [digest("cold"), 16384, 3020, 0],
        [digest("decode"), 19408, 0, 4],
    ]
    assert second["excluded"] == 5
    assert second["rows"] == []


def test_full_trace_buffer_skips_steps_without_blocking():
    import queue

    trace = progress._StepTrace.__new__(progress._StepTrace)
    trace.seq = 0
    trace.events = queue.Queue(maxsize=1)
    trace.emit([], 0)
    trace.emit([], 0)
    assert trace.events.get_nowait()["seq"] == 1
    trace.emit([], 0)
    assert trace.events.get_nowait()["seq"] == 3
