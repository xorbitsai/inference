# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

import asyncio
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ....core.engine_control import control_replica
from .. import engine_controls
from ..engine_controls import SGLangControls, TRTControls, VLLMControls


def replica(cls, engine):
    model = SimpleNamespace(_engine=engine, _requests={}, _model_config={})
    model.engine_controls = lambda: cls(model)
    return SimpleNamespace(_model=model)


async def test_vllm_profile_and_reset():
    engine = SimpleNamespace(
        start_profile=AsyncMock(),
        stop_profile=AsyncMock(),
        reset_prefix_cache=AsyncMock(return_value=False),
        reset_mm_cache=AsyncMock(),
    )
    actor = replica(VLLMControls, engine)
    caps = await control_replica(actor, "engine_capabilities", {})
    assert caps["cache_types"] == ["prefix", "mm"]
    assert not (await control_replica(actor, "flush_cache", {}))["success"]
    engine.reset_prefix_cache.assert_awaited_once_with()
    assert (await control_replica(actor, "flush_cache", {"cache_type": "mm"}))[
        "success"
    ]
    assert not (await control_replica(actor, "flush_cache", {"cache_type": "encoder"}))[
        "success"
    ]
    assert not (await control_replica(actor, "start_profile", {"num_steps": 3}))[
        "success"
    ]

    async def start(*, max_iterations):
        assert max_iterations == 3

    engine.start_profile = start
    assert (await control_replica(actor, "start_profile", {"num_steps": 3}))[
        "requires_stop"
    ]
    assert not (await control_replica(actor, "start_profile", {}))["success"]
    assert (await control_replica(actor, "stop_profile", {}))["success"]
    engine.stop_profile.assert_awaited_once()
    assert not (await control_replica(actor, "stop_profile", {}))["success"]
    engine.vllm_config = SimpleNamespace(profiler_config=SimpleNamespace(profiler=None))
    assert not (await control_replica(actor, "engine_capabilities", {}))["profiling"]


async def test_serialized_controls():
    entered, release = asyncio.Event(), asyncio.Event()

    async def reset():
        entered.set()
        await release.wait()

    actor = replica(VLLMControls, SimpleNamespace(reset_prefix_cache=reset))
    first = asyncio.create_task(control_replica(actor, "flush_cache", {}))
    await asyncio.wait_for(entered.wait(), 2)
    try:
        assert not (await control_replica(actor, "flush_cache", {}))["success"]
    finally:
        release.set()
    assert (await first)["success"]


@pytest.mark.parametrize("operation", ["start_profile", "flush_cache"])
@pytest.mark.parametrize("route", ["initial", "forwarded", "rpc"])
async def test_control_rejects_retired_generation(operation, route):
    from ....core.model import ModelActor

    entered, release = asyncio.Event(), asyncio.Event()

    async def block(*args):
        entered.set()
        await release.wait()
        return {"success": True, "requires_stop": True}

    actor = ModelActor.__new__(ModelActor)
    actor._model_state = "ready"
    actor._model = replica(
        VLLMControls,
        SimpleNamespace(
            start_profile=block, stop_profile=AsyncMock(), reset_prefix_cache=block
        ),
    )._model
    actor._model._weight_cache = SimpleNamespace(directory="initial")
    actor._start_generation_retirement = Mock()
    if route != "initial":
        actor._serving_generation = SimpleNamespace(uid=b"old", engine_control=block)
    replacement = SimpleNamespace(
        uid=b"new", generation_ready=AsyncMock(), engine_control=AsyncMock()
    )
    if route == "rpc":
        call = actor.__on_receive__(("engine_control", 0, (operation, {}), {}))
    else:
        call = actor.engine_control(operation, {})
    task = asyncio.create_task(call)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert await actor.commit_model_generation(replacement, "reload", True, "new")
    finally:
        release.set()
    result = await task
    assert not result["success"] and "unknown" in result["error"]
    assert not result.get("requires_stop")
    replacement.engine_control.assert_not_called()


async def test_reload_waits_for_cancelled_control():
    from ....core.model import ModelActor
    from ..weight_cache import ModelReloadError
    from .test_weight_cache import FakeCachedModel

    entered, release = asyncio.Event(), asyncio.Event()

    async def reset():
        entered.set()
        await release.wait()

    actor = ModelActor.__new__(ModelActor)
    actor._model_state, actor._serve_count = "ready", 0
    actor._model = FakeCachedModel()
    actor._model._engine = SimpleNamespace(reset_prefix_cache=reset)
    actor._model.engine_controls = lambda: VLLMControls(actor._model)
    task = asyncio.create_task(actor.engine_control("flush_cache", {}))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(ModelReloadError, match="Timed out draining"):
            await actor.reload({"max_num_seqs": 32}, drain_timeout=0.01)
        assert not actor._model.stops
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await actor.reload({"max_num_seqs": 32}, drain_timeout=1)


async def test_backend_exception_is_private():
    actor = replica(
        VLLMControls,
        SimpleNamespace(
            reset_prefix_cache=AsyncMock(side_effect=ValueError("internal endpoint"))
        ),
    )
    row = await control_replica(actor, "flush_cache", {})
    assert not row["success"] and "internal endpoint" not in row["error"]


async def test_sglang_management(monkeypatch, tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(engine_controls, "XINFERENCE_HOME", str(tmp_path))
    calls = []

    async def handle(request):
        assert request.headers["Authorization"] == "Bearer admin"
        calls.append((request.path, await request.read()))
        if request.path == "/flush_cache":
            return web.Response(status=400, text="busy")
        return web.Response(text="OK")

    app = web.Application()
    app.router.add_post("/{method}", handle)
    async with TestServer(app) as server:
        actor = replica(
            SGLangControls, SimpleNamespace(url=str(server.make_url("/")).rstrip("/"))
        )
        actor._model._model_config["admin_api_key"] = "admin"
        assert not (await control_replica(actor, "flush_cache", {}))["success"]
        result = await control_replica(
            actor, "start_profile", {"output_dir": "run", "activities": ["CPU"]}
        )
        assert result["requires_stop"]
        assert Path(result["output_dir"]).parent == tmp_path / "profiles/run"
        assert json.loads(calls[-1][1]) == dict(
            output_dir=result["output_dir"],
            activities=["CPU"],
            with_stack=False,
            record_shapes=False,
        )
        assert (await control_replica(actor, "stop_profile", {}))["success"]
        assert [p for p, _ in calls] == [
            "/flush_cache",
            "/start_profile",
            "/stop_profile",
        ]


async def test_sglang_can_stop_bounded_profile_early(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_controls, "XINFERENCE_HOME", str(tmp_path))
    post = AsyncMock()
    monkeypatch.setattr(SGLangControls, "_post", post)
    actor = replica(SGLangControls, SimpleNamespace())
    actor._model._model_config["admin_api_key"] = "admin"
    result = await control_replica(actor, "start_profile", {"num_steps": 100})
    assert result["success"] and not result["requires_stop"]
    assert not (await control_replica(actor, "engine_capabilities", {}))[
        "requires_stop"
    ]
    assert (await control_replica(actor, "stop_profile", {}))["success"]
    post.assert_awaited_with("/stop_profile")
    assert not (await control_replica(actor, "stop_profile", {}))["success"]


async def test_profile_timeout_allows_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_controls, "XINFERENCE_HOME", str(tmp_path))
    post = AsyncMock(side_effect=[asyncio.TimeoutError(), None])
    monkeypatch.setattr(SGLangControls, "_post", post)
    actor = replica(SGLangControls, SimpleNamespace())
    actor._model._model_config["admin_api_key"] = "admin"
    result = await control_replica(actor, "start_profile", {})
    assert not result["success"] and "unknown" in result["error"]
    assert (await control_replica(actor, "stop_profile", {}))["success"]
    post.assert_awaited_with("/stop_profile")


async def test_sglang_admin_requirement(monkeypatch):
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    auth = SimpleNamespace(
        AUTH_LEVELS={"/start_profile": "force"},
        AuthLevel=SimpleNamespace(ADMIN_FORCE="force"),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.auth", auth)
    actor = replica(SGLangControls, SimpleNamespace())
    caps = await control_replica(actor, "engine_capabilities", {})
    assert not caps["profiling"] and caps["cache_types"] == ["prefix"]
    assert (
        "admin_api_key" in (await control_replica(actor, "start_profile", {}))["error"]
    )


async def test_trt_public_api(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_controls, "XINFERENCE_HOME", str(tmp_path))
    calls = []

    def start(num_steps, output_dir, activities):
        calls.append((num_steps, output_dir, activities))

    engine = SimpleNamespace(
        start_profile=start, stop_profile=Mock(), reset_prefix_cache=Mock()
    )
    actor = replica(TRTControls, engine)
    assert (await control_replica(actor, "flush_cache", {}))["success"]
    engine.reset_prefix_cache.assert_called_once()
    result = await control_replica(
        actor, "start_profile", {"num_steps": 4, "activities": ["GPU"]}
    )
    assert not result["requires_stop"]
    assert calls == [(4, result["output_dir"], ["GPU"])]
    # An MPI proxy without a public reset must not fake rank-wide success.
    actor._model._engine = SimpleNamespace(_executor=SimpleNamespace())
    assert not (await control_replica(actor, "flush_cache", {}))["success"]


async def test_trt_xavier_flush_polls_completed_sends_under_barrier():
    held = {1, 2}
    paused = False

    @contextmanager
    def barrier():
        nonlocal paused
        paused = True
        try:
            yield
        finally:
            paused = False

    def poll():
        assert paused
        held.pop()

    executor = SimpleNamespace(
        control_action=barrier,
        ctx_in_transmission_requests=held,
        _kv_connector_terminate_requests=Mock(side_effect=poll),
        reset_prefix_cache=Mock(return_value=True),
    )
    actor = replica(
        TRTControls, SimpleNamespace(_executor=SimpleNamespace(engine=executor))
    )
    actor._model._pd = SimpleNamespace(backend="xavier", role="prefill")
    assert not (await control_replica(actor, "flush_cache", {}))["success"]
    executor.reset_prefix_cache.assert_not_called()
    assert len(held) == 1
    assert (await control_replica(actor, "flush_cache", {}))["success"]
    assert not paused and not held
    executor.reset_prefix_cache.assert_called_once_with()
    held.add(3)
    actor._model._pd.backend = "nixl"
    assert not (await control_replica(actor, "flush_cache", {}))["success"]
    assert held == {3}
    assert executor._kv_connector_terminate_requests.call_count == 2


async def test_trt_local_profile_on_executor_thread(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(engine_controls, "XINFERENCE_HOME", str(tmp_path))
    monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)
    ready = threading.Event()
    order = []

    with ThreadPoolExecutor(max_workers=1) as worker:

        @contextmanager
        def control_action():
            worker.submit(ready.set).result(timeout=10)
            assert ready.is_set()
            try:
                yield
            finally:
                ready.clear()

        executor = SimpleNamespace(
            control_request_barrier=ready,
            control_action=control_action,
            reset_prefix_cache=lambda: order.append(ready.is_set()),
        )
        actor = replica(
            TRTControls, SimpleNamespace(_executor=SimpleNamespace(engine=executor))
        )
        assert (await control_replica(actor, "flush_cache", {}))["success"]
        assert order == [True]
        executor.ctx_in_transmission_requests = {100}
        assert not (await control_replica(actor, "flush_cache", {}))["success"]
        assert order == [True]
        executor.ctx_in_transmission_requests.clear()
        result = await control_replica(actor, "start_profile", {"activities": ["CPU"]})
        assert result["requires_stop"]
        assert (await control_replica(actor, "engine_capabilities", {}))[
            "requires_stop"
        ]
        worker.submit(lambda: torch.ones(4) + 1).result()
        assert (await control_replica(actor, "stop_profile", {}))["success"]
        trace = json.loads((Path(result["output_dir"]) / "trace.json").read_text())
        assert any(e["name"] == "aten::add" for e in trace["traceEvents"])


async def test_trt_failed_export_releases_scheduler_and_profile(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(engine_controls, "XINFERENCE_HOME", str(tmp_path))
    monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)
    ready = threading.Event()

    @contextmanager
    def barrier():
        ready.set()
        try:
            yield
        finally:
            ready.clear()

    executor = SimpleNamespace(control_request_barrier=ready, control_action=barrier)
    actor = replica(
        TRTControls, SimpleNamespace(_executor=SimpleNamespace(engine=executor))
    )
    profiler = Mock()
    monkeypatch.setattr(torch.profiler, "profile", Mock(return_value=profiler))
    paused = []

    def export(path):
        paused.append(ready.is_set())
        raise OSError("disk full")

    profiler.export_chrome_trace.side_effect = export
    assert (await control_replica(actor, "start_profile", {"activities": ["CPU"]}))[
        "success"
    ]
    assert not (await control_replica(actor, "stop_profile", {}))["success"]
    assert paused == [False]
    assert not hasattr(executor, "_xinference_profile")
    assert not (await control_replica(actor, "engine_capabilities", {}))[
        "requires_stop"
    ]
    profiler.export_chrome_trace.side_effect = None
    assert (await control_replica(actor, "start_profile", {"activities": ["CPU"]}))[
        "success"
    ]
    assert (await control_replica(actor, "stop_profile", {}))["success"]


async def test_xavier_shared_arena_and_lease(tmp_path):
    from ..xavier.backends.torch.shared_pages import SharedPageArena
    from ..xavier.backends.torch.storage import XavierCacheActor

    actor = XavierCacheActor(1024)
    arena = actor._store = SharedPageArena(str(tmp_path), "pages", 64, 16)
    try:
        slots = arena.allocate([1])
        with pytest.raises(RuntimeError):
            actor.flush_shared_cache()
        arena.commit([1], slots)
        assert arena.reserve("reader", [1])
        with pytest.raises(RuntimeError):
            actor.flush_shared_cache()
        arena.release("reader")
        assert actor.supports_shared_flush()
        assert actor.flush_shared_cache() == 1
        assert arena.evictions == 1 and arena.ready_keys([1]) == []
        assert len(set(arena.free)) == len(arena.free) == 16
    finally:
        await arena.close()


async def test_xavier_hybrid_rpc_fallback(monkeypatch):
    from ..xavier.backends.bytes.hybrid import XavierHybridCacheActor

    actor = XavierHybridCacheActor(128)
    monkeypatch.setattr(
        actor, "_allocate", Mock(side_effect=OSError("no shared memory"))
    )
    config = await actor.configure_pages("test", 4)
    assert "hybrid_pages" not in config
    keys = ["b" * 64]
    await actor.put("test", keys, [b"page"])
    assert actor.exists("test", keys)
    assert actor.supports_shared_flush()
    ticket = actor.prepare_handoff("test", keys)
    with pytest.raises(RuntimeError):
        actor.flush_shared_cache()
    actor.release_handoff(ticket)
    assert actor.flush_shared_cache() == 1
    assert not actor.exists("test", keys)
    await actor.__pre_destroy__()
    with pytest.raises(RuntimeError):
        actor.flush_shared_cache()


def test_xavier_bytes_and_handoff():
    from ..xavier.backends.bytes.storage import XavierReplicaCacheActor

    store = XavierReplicaCacheActor(128)
    keys = ["a" * 64]
    store.configure_pages("test", 4)
    store.put("test", keys, [b"page"])
    ticket = store.begin_scale_in()
    with pytest.raises(RuntimeError):
        store.flush_shared_cache()
    store.release_scale_in(ticket)
    assert store.flush_shared_cache() == 1
    assert not store.exists("test", keys)
