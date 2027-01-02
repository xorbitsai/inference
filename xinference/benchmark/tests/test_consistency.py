# CI: linux
"""Exercise the optional runner without loading model weights."""

import asyncio
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from aiohttp import web

from xinference.benchmark import consistency
from xinference.benchmark.service import BenchmarkConfig, BenchmarkService


def config(**overrides):
    return BenchmarkConfig(**{"runner": "kvretrace", "model_uid": "model", **overrides})


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [7, -9])
async def test_abnormal_exit_after_last_result(tmp_path, monkeypatch, code):
    """The last progress event is not proof of a successful child exit."""
    service = BenchmarkService(tmp_path)
    stream = asyncio.StreamReader()
    stream.feed_data(b'{"type":"progress","stage":0,"completed":1}\n')
    stream.feed_data(b'{"type":"stage","result":{"comparisons":2}}\n')
    stream.feed_eof()
    progress = []

    async def wait():
        progress.append(service.get(key)["progress"])
        return code

    async def spawn(*args, **kwargs):
        return SimpleNamespace(
            stdin=SimpleNamespace(write=lambda _: None, drain=lambda: asyncio.sleep(0)),
            stdout=stream,
            wait=wait,
            returncode=code,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cfg = config(case_ids=["bicycle"], concurrency=[2])
    key = service.create(cfg, {}, "http://localhost", "")["id"]
    await service.tasks[key]
    job = service.get(key)
    assert job["state"] == "failed"
    assert progress == [99]
    assert job["progress"] == 99
    assert job["results"] == [{"comparisons": 2}]
    assert ("exit code 7" if code > 0 else "signal 9") in job["error"]


def test_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "kvretrace", None)
    assert BenchmarkConfig(model_uid="model").runner == "xinference"
    # A saved configuration must remain readable after the add-on is removed.
    assert config().case_ids == list(consistency.PROMPTS)
    with pytest.raises(ImportError, match="Install a compatible KV Retrace"):
        consistency.load_client()


def test_variadic_keywords_do_not_offer_cancellation(monkeypatch):
    def inspect_service(endpoint, model, prompts, **cancel_event):
        pytest.fail("Client validation must not make a request")

    client = SimpleNamespace(__version__="test", inspect_service=inspect_service)
    monkeypatch.setitem(sys.modules, "kvretrace", client)
    with pytest.raises(ImportError, match="Install"):
        consistency.load_client()


@pytest.mark.asyncio
async def test_legacy_signature_needs_process_isolation(monkeypatch):
    """Never allow an uncancellable dispatch in an API server thread."""
    calls = []

    def inspect_service(
        endpoint, model, prompts, *, concurrency, api_key, max_tokens, include_text
    ):
        calls.append(model)
        return {
            "cases": [
                {
                    "id": prompts[0]["id"],
                    "reference": {"finish_reason": "stop"},
                    "control": {"status": "unstable"},
                    "waves": [],
                }
            ]
        }

    client = SimpleNamespace(__version__="0.4.0", inspect_service=inspect_service)
    monkeypatch.setitem(sys.modules, "kvretrace", client)
    cfg = config(case_ids=["water"], concurrency=[2])
    payload = {"endpoint": "http://localhost", "config": cfg.model_dump()}
    events = []
    with pytest.raises(ImportError, match="cancel_event"):
        await consistency.ConsistencyRunner().run(payload, events.append)
    assert not events and not calls
    runner = consistency.ConsistencyRunner(managed_process=True)
    await runner.run(payload, events.append)
    assert calls == ["model"]
    assert "no comparable replies" in events[-2]["message"]
    assert "1 skipped" in events[-2]["message"]
    assert events[-1]["result"]["unstable"] == 1
    assert events[-1]["result"]["kvretrace_version"] == "0.4.0"
    client.__version__ = "0.3.0"
    with pytest.raises(ImportError, match="Install"):
        await runner.run(payload, events.append)
    assert calls == ["model"]


@pytest.mark.asyncio
async def test_dispatch_errors_are_not_retried_or_exported(monkeypatch):
    calls = []

    def inspect_service(endpoint, model, prompts, *, cancel_event, **options):
        calls.append(model)
        raise TypeError("private content")

    client = SimpleNamespace(__version__="test", inspect_service=inspect_service)
    monkeypatch.setitem(sys.modules, "kvretrace", client)
    payload = {"endpoint": "http://localhost", "config": config().model_dump()}
    events = []
    runner = consistency.ConsistencyRunner(managed_process=True)
    with pytest.raises(RuntimeError, match="^Consistency check failed$"):
        await runner.run(payload, events.append)
    assert calls == ["model"] and not events


@pytest.mark.parametrize(
    "bad",
    [
        {"concurrency": [1, 2]},
        {"concurrency": [65]},
        {"case_ids": []},
        {"case_ids": ["water", "water"]},
        {"case_ids": ["custom text"]},
        {"warmup": 1},
        {"warmup": False},
        {"case_ids": ["water"], "requests": True},
        {"input_tokens": 256.0},
        {"seed": 42.0},
        {"endpoint": "http://other"},
        {"token": "private"},
        {"managed_process": True},
        {"runner": "xinference", "case_ids": ["water"]},
        {"runner": "xinference", "case_ids": []},
    ],
)
def test_limits(bad):
    with pytest.raises(ValueError):
        config(**bad)


def test_config_round_trip():
    ordinary = BenchmarkConfig(model_uid="model")
    assert "case_ids" not in ordinary.model_dump(exclude_none=True)
    assert BenchmarkConfig(**ordinary.model_dump()) == ordinary
    cfg = config(case_ids=["water"])
    assert (cfg.concurrency, cfg.requests, cfg.warmup) == ([2, 4], 1, 0)
    assert BenchmarkConfig(**cfg.model_dump()) == cfg
    assert config().requests == 6


@pytest.mark.asyncio
async def test_adapter_without_installed_package(monkeypatch):
    """Exercise the actual runner and its export contract in standard CPU CI."""
    returned_id = "water"

    def inspect_service(endpoint, model, prompts, *, cancel_event, **options):
        assert endpoint == "http://localhost/v1" and model == "model"
        assert not cancel_event.is_set() and options["include_text"] is False
        assert options["concurrency"] == [1, 2]
        case = {
            "id": returned_id,
            "reference": {"finish_reason": "stop", "text": "private"},
            "control": {"status": "matched"},
            "waves": [
                {
                    "client_peak": 1,
                    "concurrency": 2,
                    "outputs": [
                        {"status": "matched", "finish_reason": "stop"},
                        {
                            "status": "changed",
                            "scope": "text",
                            "first_char": 4,
                            "finish_reason": "length",
                            "text": "private",
                        },
                    ],
                }
            ],
        }
        return {"cases": [case]}

    module = SimpleNamespace(__version__="test", inspect_service=inspect_service)
    monkeypatch.setitem(sys.modules, "kvretrace", module)
    runner = consistency.ConsistencyRunner()
    events = []
    cfg = config(case_ids=["water"], concurrency=[2])
    await runner.run(
        {"config": cfg.model_dump(), "endpoint": "http://localhost/"}, events.append
    )
    assert events[0] == {"type": "progress", "stage": 0, "completed": 1}
    assert events[1]["type"] == "log"
    assert "2 clients | 1/2 replies changed" in events[1]["message"]
    assert "water at character 4" in events[1]["message"]
    assert "1 capped" in events[1]["message"]
    assert "1 partial overlap" in events[1]["message"]
    stage = events[2]["result"]
    assert stage["changed"] == stage["matched"] == stage["capped_pairs"] == 1
    assert stage["comparisons"] == 2 and stage["successful"] == 4
    assert stage["partial_overlap"] == 1
    assert stage["cases"][0]["first_char"] == 4
    assert "private" not in str(events)
    returned_id = "private reply"
    events.clear()
    with pytest.raises(RuntimeError, match="unexpected case ID"):
        await runner.run(
            {"config": cfg.model_dump(), "endpoint": "http://localhost/"}, events.append
        )
    assert not events


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 503])
async def test_mixed_wave_without_optional_dependency(monkeypatch, status):
    """Never count inconclusive or failed replies as matches in CPU-only CI."""

    def inspect_service(*args, **kwargs):
        outputs = [
            {"status": "matched", "finish_reason": "stop"},
            {"status": "inconclusive", "finish_reason": "length"},
            {"status": "error", "error": f"Generation failed with HTTP {status}"},
        ]
        case = {
            "id": "water",
            "reference": {"finish_reason": "stop"},
            "control": {"status": "matched"},
            "waves": [{"client_peak": 3, "concurrency": 3, "outputs": outputs}],
        }
        return {"cases": [case]}

    monkeypatch.setattr(
        consistency, "load_client", lambda: ("test", inspect_service, True)
    )
    runner = consistency.ConsistencyRunner()
    cfg = config(case_ids=["water"], concurrency=[3])
    payload = {"config": cfg.model_dump(), "endpoint": "http://localhost"}
    events = []
    if status in (401, 403):
        with pytest.raises(RuntimeError, match=f"authorization failed .*{status}"):
            await runner.run(payload, events.append)
        assert not events
    else:
        await runner.run(payload, events.append)
        result = events[-1]["result"]
        assert result["comparisons"] == result["matched"] == 1
        assert result["inconclusive"] == result["failed"] == 1
        assert result["changed"] == result["capped_pairs"] == 0


@pytest.fixture
async def harness(tmp_path):
    pytest.importorskip("kvretrace")
    service = BenchmarkService(tmp_path)
    replies = asyncio.Queue()
    calls = asyncio.Queue()

    async def chat(request):
        payload = await request.json()
        await calls.put((request.headers.get("Authorization"), payload["messages"]))
        item = await asyncio.wait_for(replies.get(), 15)
        if isinstance(item, int):
            return web.Response(status=item, text="private response")
        if isinstance(item, dict):
            return web.json_response({"choices": [item]})
        content, finish = item
        choice = {"message": {"content": content}, "finish_reason": finish}
        return web.json_response({"choices": [choice]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app, shutdown_timeout=1)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        yield service, f"http://127.0.0.1:{runner.addresses[0][1]}", replies, calls
    finally:
        await service.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_progress_skips_and_limits(harness):
    service, endpoint, replies, calls = harness
    cfg = config(case_ids=["water", "bicycle", "extract"], concurrency=[2])
    job = service.create(cfg, {}, endpoint, None)
    key = job["id"]
    a, b = ("abc", "stop"), ("abd", "stop")
    # Unstable controls skip both concurrent requests for the first case.
    for answer in [a, b]:
        await replies.put(answer)
    for _ in range(3):
        auth, _ = await asyncio.wait_for(calls.get(), 20)
        assert auth is None
    for _ in range(100):
        if service.get(key)["progress"] == 33:
            break
        await asyncio.sleep(0.01)
    assert service.get(key)["progress"] == 33
    capped = ("abc", "length")
    for answer in [a, a, ("ab", "length"), b, capped, capped, capped, 500]:
        await replies.put(answer)
    await asyncio.wait_for(service.tasks[key], 20)
    result = service.get(key)
    assert result["state"] == "completed" and result["progress"] == 100
    (stage,) = result["results"]
    assert stage["unstable"] == stage["skipped_cases"] == 1
    assert stage["inconclusive"] == stage["capped_pairs"] == 1
    assert stage["comparisons"] == 2 and stage["changed"] == stage["matched"] == 1
    assert stage["successful"] == 9 and stage["failed"] == 1
    assert stage["cases"][1]["first_char"] == 3
    assert stage["cases"][1]["first_token"] is None
    summary = result["logs"][-1]
    assert "bicycle at character 3" in summary
    assert "1 failed" in summary and "1 inconclusive" in summary
    assert "1 skipped" in summary and "1 unstable" in summary
    assert "raw_requests" not in stage
    assert len(service.get(key, raw=True)["results"][0]["raw_requests"]) == 4


@pytest.mark.asyncio
async def test_reasoning_only_control_respects_client_support(harness):
    import kvretrace

    service, endpoint, replies, calls = harness
    for _ in range(2):
        await replies.put(
            {
                "message": {"content": None, "reasoning_content": "private reasoning"},
                "finish_reason": "length",
            }
        )
    for _ in range(4):
        await replies.put(("visible", "stop"))
    cfg = config(case_ids=["water", "addition"], concurrency=[2])
    key = service.create(cfg, {}, endpoint, None)["id"]
    await asyncio.wait_for(service.tasks[key], 30)
    job = service.get(key, raw=True)
    assert "private reasoning" not in str(job) + service.logs(key)
    if kvretrace.__version__ == "0.4.0":
        # This client reports a non-text response as an error, with no reason.
        assert calls.qsize() == 1 and job["state"] == "failed"
        assert job["results"] == []
    else:
        assert calls.qsize() == 6 and job["state"] == "completed"
        (stage,) = job["results"]
        assert stage["skipped_cases"] == 1 and stage["matched"] == 2
        assert stage["cases"][0]["baseline"] == "inconclusive"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_auth_revoked_after_first_stage(harness, status):
    service, endpoint, replies, calls = harness
    for item in [("yes", "stop")] * 4 + [status]:
        await replies.put(item)
    job = service.create(config(case_ids=["addition"]), {}, endpoint, "job-token")
    key = job["id"]
    await asyncio.wait_for(service.tasks[key], 20)
    result = service.get(key)
    assert result["state"] == "failed"
    assert f"authorization failed (HTTP {status})" in result["error"]
    assert [stage["concurrency"] for stage in result["results"]] == [2]
    assert calls.qsize() == 5
    assert "private response" not in str(result)
    assert "job-token" not in service.logs(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["reference", "repeat", "whole_wave"])
async def test_stop_after_unavailable_service(harness, when):
    service, endpoint, replies, calls = harness
    ok = ("yes", "stop")
    inputs = {"reference": [503], "repeat": [ok, 500], "whole_wave": [ok, ok, 500, 503]}
    for reply in inputs[when]:
        await replies.put(reply)
    key = service.create(config(), {}, endpoint, None)["id"]
    await asyncio.wait_for(service.tasks[key], 30)
    job = service.get(key)
    assert job["state"] == "failed" and "failed" in job["error"]
    assert calls.qsize() == len(inputs[when])
    assert not job["results"] and not job["progress"]


@pytest.mark.asyncio
async def test_cancel_direct_runner_during_reference(harness, monkeypatch):
    # Task cancellation alone cannot stop an already running HTTP client thread.
    import functools

    import kvretrace

    _, endpoint, replies, calls = harness
    runner = consistency.ConsistencyRunner()
    payload = {"config": config().model_dump(), "endpoint": endpoint}
    events = []
    exited = asyncio.Event()
    loop = asyncio.get_running_loop()
    inspect_service = kvretrace.inspect_service

    @functools.wraps(inspect_service)
    def observed(*args, **kwargs):
        try:
            return inspect_service(*args, **kwargs)
        finally:
            loop.call_soon_threadsafe(exited.set)

    monkeypatch.setattr(kvretrace, "inspect_service", observed)
    if kvretrace.__version__ == "0.4.0":
        with pytest.raises(ImportError, match="cancel_event"):
            await runner.run(payload, events.append)
        assert calls.empty() and not events and not exited.is_set()
        return
    task = asyncio.create_task(runner.run(payload, events.append))
    await asyncio.wait_for(calls.get(), 5)
    await runner.cancel()
    await replies.put(("done", "stop"))
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(exited.wait(), 4)
    assert calls.empty() and not events


@pytest.mark.asyncio
@pytest.mark.parametrize("received", [1, 2, 4], ids=["first", "repeat", "wave"])
async def test_stop_queued_and_running_drops_lease_and_no_new_wave(harness, received):
    service, endpoint, replies, calls = harness
    leases = []

    @contextmanager
    def lease():
        leases.append("start")
        try:
            yield "job-key"
        finally:
            leases.append("end")

    first, queued = [
        service.create(config(), {}, endpoint, "", credential_factory=lease)["id"]
        for _ in range(2)
    ]
    for index in range(received):
        header, _ = await asyncio.wait_for(calls.get(), 30)
        assert header == "Bearer job-key"
        if index + 1 < received and index < 2:
            await replies.put(("control", "stop"))
    assert service.get(first)["state"] == "running"
    assert service.get(queued)["state"] == "queued"
    assert (await service.stop(queued))["state"] == "stopped"
    stopped = await asyncio.wait_for(service.stop(first), 8)
    assert stopped["state"] == "stopped" and not stopped["results"]
    assert leases == ["start", "end"]
    assert not service.tasks
    for _ in range(2 if received == 4 else 1):
        await replies.put(("control", "stop"))
    await asyncio.sleep(0.1)
    assert calls.empty()
    assert service.get(first)["state"] == "stopped"
