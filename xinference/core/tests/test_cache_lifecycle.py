# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from packaging.version import parse

from ...model.llm.vllm import core as vllm_core
from .. import supervisor as supervisor_module
from ..supervisor import SupervisorActor


@pytest.fixture
def cache_group(monkeypatch):
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner.describe_model = AsyncMock(return_value={"model_type": "LLM"})
    owner._supports_thinking_budget = AsyncMock(return_value=False)
    owner._model_uid_to_replica_info = {"model": owner._build_replica_info(2)}
    owner._pd_model_mapping = {}
    owner._model_reload_tasks = {}
    owner._model_reload_status = {}
    tracker = SimpleNamespace(
        get_cache_sessions=AsyncMock(return_value={}),
        update_cache_session=AsyncMock(return_value=True),
    )
    owner._block_tracker_mapping = {"model": tracker}
    owner._xavier_cache_mapping = {}
    owner._replica_model_uid_to_worker_shards = {}
    owner._replica_model_uid_to_worker = {
        "model-rep0": SimpleNamespace(address="worker0"),
        "model-rep1": [SimpleNamespace(address="worker1")],
    }
    probe = AsyncMock(return_value=True)
    lookup = AsyncMock(
        return_value=SimpleNamespace(supports_agent_cache_lifecycle=probe)
    )
    monkeypatch.setattr(supervisor_module, "call_worker_route", lookup)
    return owner, tracker, lookup, probe


@pytest.mark.asyncio
async def test_cache_resume_has_one_reporting_registry(cache_group):
    owner, tracker, _, _ = cache_group
    cache = SimpleNamespace(
        get_cache_sessions=AsyncMock(return_value={}),
        update_cache_session=AsyncMock(return_value=True),
    )
    owner._xavier_cache_mapping["model"] = cache
    session = dict(id="agent", phase="active", revision=2)
    update = dict(session, diagnostic_id="a" * 32)
    assert await owner.update_cache_session("model", update)
    tracker.update_cache_session.assert_awaited_once_with(update)
    cache.update_cache_session.assert_awaited_once_with(session)
    assert "diagnostic_id" in update
    tracker.update_cache_session.return_value = "within"
    observed = dict(session, report_resume=True)
    assert await owner.update_cache_session("model", observed) == "within"
    cache.update_cache_session.assert_awaited_with(session)


@pytest.mark.asyncio
async def test_cache_updates_reuse_capability_but_forward_every_revision(cache_group):
    owner, tracker, lookup, probe = cache_group
    description = await owner.describe_running_model("model")
    assert description["supports_agent_cache_lifecycle"]
    tracker.update_cache_session.side_effect = [True, False, True]
    sessions = [
        {"id": "agent", "revision": rev, "phase": "waiting"} for rev in (2, 1, 3)
    ]
    assert [await owner.update_cache_session("model", s) for s in sessions] == [
        True,
        False,
        True,
    ]
    assert tracker.update_cache_session.await_args_list == [call(s) for s in sessions]
    tracker.get_cache_sessions.assert_awaited_once_with([])
    assert lookup.await_count == probe.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["tracker", "replica"])
async def test_failed_probe_does_not_prevent_immediate_retry(cache_group, failure):
    owner, tracker, lookup, probe = cache_group
    if failure == "tracker":
        tracker.get_cache_sessions.side_effect = [asyncio.TimeoutError(), {}]
    else:
        probe.side_effect = [True, False, True, True]
    with pytest.raises(ValueError, match="does not support"):
        await owner.update_cache_session("model", {"id": "first"})
    tracker.update_cache_session.assert_not_awaited()
    assert await owner.update_cache_session("model", {"id": "second"})
    assert await owner.update_cache_session("model", {"id": "third"})
    assert tracker.get_cache_sessions.await_count == 2
    assert lookup.await_count == probe.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "scale",
        "replay",
        "redeploy",
        "unregister_rank",
        "register_rank",
        "reload",
        "gpu",
        "storage",
    ],
)
async def test_cache_capability_follows_deployment(cache_group, change):
    owner, tracker, lookup, probe = cache_group
    info = owner._model_uid_to_replica_info["model"]
    storage = SimpleNamespace(
        get_cache_sessions=AsyncMock(return_value={}),
        update_cache_session=AsyncMock(return_value=True),
    )
    owner._xavier_cache_mapping["model"] = storage
    assert await owner.update_cache_session("model", {"id": "first"})
    if change == "scale":
        info.active_replica_ids.append(2)
        owner._replica_model_uid_to_worker["model-rep2"] = object()
        owner._refresh_replica_scheduler(info)
    elif change == "replay":
        owner._rebuild_worker_replica_state(
            SimpleNamespace(address="new"), [{"replica_model_uid": "model-rep0"}]
        )
    elif change == "redeploy":
        owner._model_uid_to_replica_info["model"] = owner._build_replica_info(2)
    elif change in ("unregister_rank", "register_rank"):
        owner._pd_roles = {}
        owner._collective_manager_mapping = {
            "model": SimpleNamespace(
                register_rank=AsyncMock(), unregister_rank=AsyncMock()
            )
        }
        await owner.call_collective_manager("model", change, 1)
    elif change == "reload":
        owner._model_reload_status["model"] = {"operation_id": "new"}
    elif change == "gpu":
        owner._block_tracker_mapping.pop("model")
    elif change == "storage":
        owner._xavier_cache_mapping.pop("model")

    probe.return_value = False
    with pytest.raises(ValueError, match="does not support"):
        await owner.update_cache_session("model", {"id": "second"})
    assert lookup.await_count == (5 if change == "scale" else 4)
    for target in (storage, tracker):
        target.update_cache_session.assert_awaited_once_with({"id": "first"})


@pytest.mark.asyncio
async def test_rolling_reload_does_not_cache_mixed_generations(cache_group):
    owner, tracker, _, probe = cache_group
    owner._model_reload_status["model"] = {"operation_id": "new"}
    owner._model_reload_tasks["model"] = asyncio.current_task()
    # Concurrent probes must neither reuse results nor invalidate one another.
    assert await asyncio.gather(
        owner._supports_agent_cache_lifecycle("model"),
        owner._supports_agent_cache_lifecycle("model"),
    ) == [True, True]
    assert tracker.get_cache_sessions.await_count == 2
    owner._model_reload_tasks.clear()
    probe.return_value = False
    assert not await owner._supports_agent_cache_lifecycle("model")
    assert tracker.get_cache_sessions.await_count == 3


@pytest.mark.asyncio
async def test_partial_termination_invalidates_support(cache_group):
    owner, tracker, _, _ = cache_group
    owner._replica_model_uid_to_worker = {
        "model-rep0": SimpleNamespace(terminate_model=AsyncMock()),
        "model-rep1": SimpleNamespace(
            terminate_model=AsyncMock(side_effect=RuntimeError("still running"))
        ),
    }
    assert await owner._supports_agent_cache_lifecycle("model")
    with pytest.raises(RuntimeError, match="still running"):
        await owner._terminate_model("model")
    with pytest.raises(ValueError, match="does not support"):
        await owner.update_cache_session("model", {"id": "agent"})
    tracker.update_cache_session.assert_not_awaited()


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        supervisor_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    return clock


def _pause_tracker_probe(tracker):
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed(_):
        started.set()
        await release.wait()
        return {}

    tracker.get_cache_sessions.side_effect = delayed
    return started, release


@pytest.mark.asyncio
async def test_stalled_refresh_does_not_block_cache_updates(cache_group, clock):
    owner, tracker, lookup, probe = cache_group
    assert await owner._supports_agent_cache_lifecycle("model")
    clock.now = 59
    assert await owner._supports_agent_cache_lifecycle("model")
    tracker.get_cache_sessions.assert_awaited_once()

    started, release = asyncio.Event(), asyncio.Event()

    async def stalled():
        started.set()
        await release.wait()
        return True

    probe.side_effect = stalled
    clock.now = 60
    sessions = [{"id": str(i)} for i in range(8)]
    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(owner.update_cache_session("model", s) for s in sessions)),
            timeout=0.5,
        )
        assert all(results)
        await asyncio.wait_for(started.wait(), 1)
        tracker.update_cache_session.assert_has_awaits(
            [call(s) for s in sessions], any_order=True
        )
        assert lookup.await_count == probe.await_count == 4
        pending = owner._model_uid_to_replica_info["model"].cache_lifecycle.pending
        assert not pending.done()
    finally:
        release.set()
    assert await pending
    clock.now = 119
    assert await owner._supports_agent_cache_lifecycle("model")
    assert owner._model_uid_to_replica_info["model"].cache_lifecycle.pending is None
    assert tracker.get_cache_sessions.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["tracker", "replica"])
async def test_refresh_retry_never_extends_hard_expiry(cache_group, clock, failure):
    owner, tracker, _, probe = cache_group
    assert await owner._supports_agent_cache_lifecycle("model")
    state = owner._model_uid_to_replica_info["model"].cache_lifecycle
    if failure == "tracker":
        tracker.get_cache_sessions.side_effect = asyncio.TimeoutError()
    else:
        probe.side_effect = RuntimeError("temporarily unavailable")
    clock.now = 60
    assert await owner._supports_agent_cache_lifecycle("model")
    await state.pending
    clock.now = 64
    assert await owner._supports_agent_cache_lifecycle("model")
    assert state.pending is None
    clock.now = 65
    assert await owner._supports_agent_cache_lifecycle("model")
    await state.pending
    assert tracker.get_cache_sessions.await_count == 3
    clock.now = 299
    assert await owner._supports_agent_cache_lifecycle("model")
    await state.pending
    clock.now = 300
    with pytest.raises(ValueError, match="does not support"):
        await owner.update_cache_session("model", {"id": "expired"})
    tracker.update_cache_session.assert_not_awaited()
    assert tracker.get_cache_sessions.await_count == 5
    probe.side_effect = tracker.get_cache_sessions.side_effect = None
    assert await owner.update_cache_session("model", {"id": "recovered"})


@pytest.mark.asyncio
async def test_hard_expiry_waits_for_inflight_refresh(cache_group, clock):
    owner, tracker, _, _ = cache_group
    assert await owner._supports_agent_cache_lifecycle("model")
    started, release = _pause_tracker_probe(tracker)
    clock.now = 299.9
    try:
        assert await owner._supports_agent_cache_lifecycle("model")
        await asyncio.wait_for(started.wait(), 1)
        clock.now = 300
        update = asyncio.create_task(
            owner.update_cache_session("model", {"id": "late"})
        )
        await asyncio.sleep(0)
        tracker.update_cache_session.assert_not_called()
        assert not update.done()
    finally:
        release.set()
    assert await update
    tracker.update_cache_session.assert_awaited_once_with({"id": "late"})
    assert tracker.get_cache_sessions.await_count == 2


@pytest.mark.asyncio
async def test_negative_refresh_revokes_previous_success(cache_group, clock):
    owner, tracker, lookup, probe = cache_group
    assert await owner._supports_agent_cache_lifecycle("model")
    clock.now = 60
    # The explicit rejection must survive the other replica timing out.
    cancelled = asyncio.Event()

    async def stalled():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    probe.return_value = False
    lookup.side_effect = [
        lookup.return_value,
        SimpleNamespace(supports_agent_cache_lifecycle=stalled),
    ]
    assert await owner._supports_agent_cache_lifecycle("model")
    await owner._model_uid_to_replica_info["model"].cache_lifecycle.pending
    await asyncio.wait_for(cancelled.wait(), 1)
    lookup.side_effect = None
    with pytest.raises(ValueError, match="does not support"):
        await owner.update_cache_session("model", {"id": "unsupported"})
    tracker.update_cache_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_refresh_cannot_reinstate_support_after_replay(cache_group, clock):
    owner, tracker, _, probe = cache_group
    assert await owner._supports_agent_cache_lifecycle("model")
    clock.now = 60
    started, release = _pause_tracker_probe(tracker)
    try:
        assert await owner._supports_agent_cache_lifecycle("model")
        await asyncio.wait_for(started.wait(), 1)
        info = owner._model_uid_to_replica_info["model"]
        pending = info.cache_lifecycle.pending
        owner._refresh_replica_scheduler(info)
    finally:
        release.set()
    assert not await pending
    probe.return_value = False
    assert not await owner._supports_agent_cache_lifecycle("model")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["replay", "route", "removed", "tracker", "storage", "operation", "finished"],
)
async def test_rolling_reload_rejects_stale_probe(cache_group, change):
    owner, tracker, _, probe = cache_group
    owner._model_reload_status["model"] = {"operation_id": "initial"}
    owner._model_reload_tasks["model"] = asyncio.current_task()
    started, release = _pause_tracker_probe(tracker)
    replicas_checked = asyncio.Event()
    check_replicas = owner._all_replicas_support

    async def observe_replicas(*args, **kwargs):
        result = await check_replicas(*args, **kwargs)
        if result:
            replicas_checked.set()
        return result

    owner._all_replicas_support = observe_replicas
    replacement = SimpleNamespace(
        get_cache_sessions=AsyncMock(return_value={}),
        update_cache_session=AsyncMock(return_value=True),
    )
    old = asyncio.create_task(owner.update_cache_session("model", {"id": "old"}))
    try:
        await asyncio.wait_for(
            asyncio.gather(started.wait(), replicas_checked.wait()), 1
        )
        if change == "replay":
            owner._rebuild_worker_replica_state(
                SimpleNamespace(address="new"), [{"replica_model_uid": "model-rep0"}]
            )
        elif change == "route":
            # Rebinding to an equal address can still replace the worker ref.
            owner._replica_model_uid_to_worker["model-rep0"] = SimpleNamespace(
                address="worker0"
            )
        elif change == "removed":
            del owner._replica_model_uid_to_worker["model-rep0"]
        elif change == "tracker":
            owner._block_tracker_mapping["model"] = replacement
        elif change == "storage":
            owner._xavier_cache_mapping["model"] = replacement
        elif change == "operation":
            owner._model_reload_status["model"]["operation_id"] = "next"
        elif change == "finished":
            owner._model_reload_tasks.clear()
        probe.return_value = False
    finally:
        release.set()
    with pytest.raises(ValueError, match="does not support"):
        await old
    tracker.update_cache_session.assert_not_awaited()
    replacement.update_cache_session.assert_not_awaited()
    assert not await owner._supports_agent_cache_lifecycle("model")


@pytest.mark.asyncio
async def test_late_probe_cannot_authorize_writes_after_replay(cache_group):
    owner, tracker, _, probe = cache_group
    started, release = _pause_tracker_probe(tracker)
    old = asyncio.create_task(owner.update_cache_session("model", {"id": "old"}))
    try:
        await asyncio.wait_for(started.wait(), 1)
        owner._refresh_replica_scheduler(owner._model_uid_to_replica_info["model"])
        tracker.get_cache_sessions.side_effect = None
        assert await owner.update_cache_session("model", {"id": "new"})
    finally:
        release.set()
    with pytest.raises(ValueError, match="does not support"):
        await old
    tracker.update_cache_session.assert_awaited_once_with({"id": "new"})
    assert await owner._supports_agent_cache_lifecycle("model")
    assert probe.await_count == 4


@pytest.mark.asyncio
async def test_concurrent_hints_share_probe_despite_cancelled_caller(cache_group):
    owner, tracker, lookup, probe = cache_group
    started, release = _pause_tracker_probe(tracker)
    first, second = [
        asyncio.create_task(owner.update_cache_session("model", {"id": uid}))
        for uid in ("first", "second")
    ]
    try:
        await asyncio.wait_for(started.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finally:
        release.set()
    assert await second
    tracker.update_cache_session.assert_awaited_once_with({"id": "second"})
    tracker.get_cache_sessions.assert_awaited_once()
    assert lookup.await_count == probe.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", [True, False, "legacy", "unavailable"])
async def test_cache_capability_requires_all_replicas(cache_group, peer):
    owner, _, lookup, _ = cache_group
    models = [
        SimpleNamespace(supports_agent_cache_lifecycle=AsyncMock(return_value=True)),
        SimpleNamespace(supports_agent_cache_lifecycle=AsyncMock(return_value=peer)),
    ]
    if peer == "legacy":
        models[1] = SimpleNamespace()
    elif peer == "unavailable":
        models[1].supports_agent_cache_lifecycle.side_effect = RuntimeError("loading")

    async def get_model(owner, uid, worker, operation, **kwargs):
        return models[int(uid[-1])]

    lookup.side_effect = get_model
    result = await owner.describe_running_model("model")
    assert (result.get("supports_agent_cache_lifecycle") is True) is (peer is True)


@pytest.mark.parametrize(
    "hybrid,budget,role,engine_version,expected",
    [
        (True, 0, "hybrid", "0.32.0", True),
        (True, None, "hybrid", "0.32.0", False),
        (False, 0, "hybrid", "0.32.0", False),
        (True, 0, "prefill", "0.32.0", False),
        (True, 0, "hybrid", "0.31.0", False),
    ],
)
def test_only_supported_gpu_prefix_models_advertise_lifecycle(
    monkeypatch, hybrid, budget, role, engine_version, expected
):
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = {
        "gpu_cache_bytes": budget,
        "role": role,
        "block_tracker_uid": "tracker",
    }
    model._engine = SimpleNamespace(model_config=SimpleNamespace(is_hybrid=hybrid))
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", parse(engine_version))
    assert model.supports_agent_cache_lifecycle() is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["supported", "non-hybrid", "pd", "no-tracker"])
async def test_cache_updates_require_actual_model_support(cache_group, mode):
    owner, tracker, _, probe = cache_group
    owner._pd_model_mapping = {"model": object()} if mode == "pd" else {}
    owner._block_tracker_mapping = {} if mode == "no-tracker" else {"model": tracker}
    probe.return_value = mode == "supported"
    session = {"id": "agent", "revision": 0, "phase": "active"}
    if mode == "supported":
        assert await owner.update_cache_session("model", session)
        tracker.update_cache_session.assert_awaited_once_with(session)
    else:
        with pytest.raises(ValueError, match="does not support"):
            await owner.update_cache_session("model", session)
        tracker.update_cache_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_discovery_probes_independent_capabilities_concurrently(monkeypatch):
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner.describe_model = AsyncMock(return_value={"model_type": "LLM"})
    thinking_started, lifecycle_started = asyncio.Event(), asyncio.Event()

    async def thinking(uid):
        thinking_started.set()
        await lifecycle_started.wait()
        return True

    async def lifecycle(uid):
        lifecycle_started.set()
        await thinking_started.wait()
        return True

    owner._supports_thinking_budget = thinking
    owner._supports_agent_cache_lifecycle = lifecycle
    description = await asyncio.wait_for(owner.describe_running_model("model"), 1)
    assert description["supports_thinking_budget"]
    assert description["supports_agent_cache_lifecycle"]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sglang", "trt", "mlx"])
@pytest.mark.parametrize("role", [None, "prefill", "decode"])
async def test_storage_engine_lifecycle_requires_loaded_ordinary_adapter(engine, role):
    if engine == "sglang":
        from ...model.llm.sglang.core import SGLANGModel as Engine
    elif engine == "trt":
        from ...model.llm.trt_llm.core import TRTLLMModel as Engine
    else:
        from ...model.llm.mlx.core import MLXModel as Engine
    model = Engine.__new__(Engine)
    model._engine = object()
    model._xavier_cache_config = {"address": "storage", "role": role}
    model._xavier = SimpleNamespace(role=role)
    assert model.supports_agent_cache_lifecycle() is (role is None)
    model._engine = None
    model._xavier = None
    assert not model.supports_agent_cache_lifecycle()


@pytest.mark.asyncio
async def test_control_updates_gpu_and_shared_storage_semantics_together():
    owner = SupervisorActor.__new__(SupervisorActor)
    owner._supports_agent_cache_lifecycle = AsyncMock(return_value=True)
    gpu, storage = [
        SimpleNamespace(update_cache_session=AsyncMock(return_value=True))
        for _ in range(2)
    ]
    owner._block_tracker_mapping = {"model": gpu}
    owner._xavier_cache_mapping = {"model": storage}
    session = {"id": "agent", "revision": 2, "phase": "waiting"}
    assert await owner.update_cache_session("model", session)
    gpu.update_cache_session.assert_awaited_once_with(session)
    storage.update_cache_session.assert_awaited_once_with(session)
