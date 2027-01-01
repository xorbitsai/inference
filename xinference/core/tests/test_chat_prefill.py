# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ...model.llm.xavier import prefill


def test_bounded_flights_and_late_cleanup(monkeypatch):
    now = 0.0
    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: now))
    flights = prefill.PrefillFlights()
    monkeypatch.setattr(flights, "MAX_PENDING", 1)
    flights.settle("doc", "owner", 0)
    flights.settle("other", "full", 1)
    assert flights.join("doc", {0: 1, 1: 0}, "follower") is None
    now = 0.1
    assert flights.join("other", {0: 0, 1: 1}, "follower") is None
    assert flights.join("doc", {0: 2, 1: 0}, "follower") is None
    assert flights.join("doc", {0: 0, 1: 0}, "follower") is None
    assert flights.join("doc", {1: 1}, "follower") is None
    assert flights.join("doc", {0: 1, 1: 0}, "follower") == 0
    assert flights.join("doc", {0: 1, 1: 0}, "competing") is None
    now = 2
    flights.settle("doc", "new", 1)
    now += 0.1
    flights.finish("doc", "owner")
    assert flights.join("doc", {0: 0, 1: 1}, "follower") == 1
    flights.finish("doc", "new")
    flights.settle("other", "ending", 1)
    now += 2
    assert flights.join("other", {0: 0, 1: 1}, "follower") is None


@pytest.mark.parametrize("route", ["block_tracker", "xavier_cache"])
@pytest.mark.parametrize(
    "case",
    [
        "join",
        "early",
        "new_key",
        "unrelated",
        "finish",
        "other",
        "full",
        "unknown",
        "warm",
        "refresh",
        "interactive",
        "burst",
        "sticky",
        "declined",
        "draining",
        "cancelled",
    ],
)
@pytest.mark.asyncio
async def test_only_follow_active_work_with_capacity(monkeypatch, route, case):
    from .test_chat_routing_capacity import _reservation_supervisor

    now = 0.0
    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: now))
    models = [
        SimpleNamespace(
            get_chat_routing_load=AsyncMock(return_value=0),
            get_chat_routing_tokens=AsyncMock(return_value=[1] * 1000),
            reserve_chat_request=AsyncMock(return_value=True),
        )
        for _ in range(2)
    ]
    supervisor, info = _reservation_supervisor(*models)
    tracker = SimpleNamespace(match_routing_prefixes=AsyncMock(return_value={}))
    setattr(supervisor, "_" + route + "_mapping", {"demo": tracker})

    async def call(rid, prefix="doc", key=None, *, owner=False):
        request = {
            "prefix_hint": prefix,
            "return_prefill_status": True,
            "messages": [],
            "config": {},
        }
        if rid != "owner" and case == "interactive":
            request = {"interactive": True}
        selection = await supervisor.get_chat_model("demo", key, rid, request)
        if "prefix_hint" in request:
            assert selection[2] is owner
        return selection[0]

    assert await call("owner", owner=True) is models[0]
    now = 0.049 if case == "early" else 0.1
    models[0].get_chat_routing_load.return_value = 1
    if case == "finish":
        supervisor.finish_chat_prefill("demo", "doc", "owner")
    elif case == "refresh":
        supervisor._refresh_replica_scheduler(info)
    elif case in ("declined", "draining", "cancelled"):
        if case == "draining":
            supervisor._replica_autoscalers = {"demo": SimpleNamespace(draining={0})}
        elif case == "declined":
            models[0].reserve_chat_request.return_value = False
        else:
            models[0].reserve_chat_request.side_effect = asyncio.CancelledError
        if case == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await call("first")
        else:
            assert await call("first") is models[1]
        supervisor._replica_autoscalers = {}
        models[0].reserve_chat_request.return_value = True
        models[0].reserve_chat_request.side_effect = None
        assert await call("retry") is models[0]
        assert await call("third") is models[1]
        return
    elif case == "warm":
        if route == "xavier_cache":
            supervisor._block_tracker_mapping = {"demo": tracker}
        tracker.match_routing_prefixes.return_value = {2: 900}
    elif case == "full":
        models[0].get_chat_routing_load.return_value = 2
    elif case == "unknown":
        models[0].get_chat_routing_load.return_value = None
    elif case == "burst":
        assert await asyncio.gather(call("a"), call("b")) == [models[1], models[1]]
        return
    elif case == "unrelated":
        assert await asyncio.gather(call("a"), call("b", "other", owner=True)) == [
            models[0],
            models[1],
        ]
        return
    elif case == "sticky":
        info.routing_keys["other"] = 1
    follower = await call(
        "next",
        "different" if case == "other" else "doc",
        "other" if case in ("sticky", "new_key") else None,
        owner=case in ("other", "finish", "refresh"),
    )
    assert follower is models[0 if case in ("join", "new_key") else 1]


@pytest.mark.parametrize("route", ["block_tracker", "xavier_cache"])
@pytest.mark.asyncio
async def test_overlapping_cold_bursts_follow_producers_without_extra_slots(
    route, monkeypatch
):
    from .test_chat_routing_capacity import _reservation_supervisor

    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: 0))
    models = [
        SimpleNamespace(
            get_chat_routing_cost=AsyncMock(return_value=(load, None)),
            get_chat_routing_tokens=AsyncMock(return_value=None),
            reserve_chat_request=AsyncMock(return_value=True),
        )
        for load in (2, 3)
    ]
    supervisor, info = _reservation_supervisor(*models)
    setattr(supervisor, "_" + route + "_mapping", {"demo": object()})
    info.flights.settle("a", "producer-a", 1)
    info.flights.settle("b", "producer-b", 0)

    async def route_one(i, prefix):
        model, reserved, owner = await supervisor.get_chat_model(
            "demo",
            None,
            str(i),
            {
                "prefix_hint": prefix,
                "messages": [i],
                "config": {},
                "return_prefill_status": True,
            },
        )
        assert reserved and not owner
        return models.index(model)

    # Deliberately reverse the first wave's placement. A load-only decision
    # would send every request to replica 0 and compute A a second time.
    selected = await asyncio.gather(
        *(route_one(i, key) for i, key in enumerate("aabb" * 16))
    )
    assert selected == [1, 1, 0, 0] * 16
    assert info.prefix_probes is None
    for model in models:
        model.get_chat_routing_cost.assert_awaited_once()
        assert model.reserve_chat_request.await_count == 32
        assert model.get_chat_routing_tokens.await_count == (
            32 if route == "block_tracker" else 0
        )


def test_burst_requires_live_balanced_producers(monkeypatch):
    now = 0.0
    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: now))
    flights = prefill.PrefillFlights()
    loads = {0: 2, 1: 1}
    slots = [("a", 0), ("b", 1)]
    flights.settle("a", "first", 1)
    assert not flights.match_burst(slots, loads)
    flights.settle("b", "second", 0)
    assert flights.match_burst(slots, loads) == {"a": (1, "first"), "b": (0, "second")}
    assert not flights.match_burst(slots, {0: 1, 1: 0})
    assert not flights.match_burst(slots, {0: 1, 1: 3})
    assert not flights.match_burst(slots + [("a", 0)], loads)
    assert not flights.match_burst([("a", 1)] * 2, loads)
    now = flights.LEASE_SECONDS
    assert not flights.match_burst(slots, loads)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["resident", "finished", "declined", "spread"])
async def test_burst_rechecks_tokens_ownership_and_capacity(case):
    from .test_chat_routing_capacity import _reservation_supervisor

    models = [
        SimpleNamespace(
            get_chat_routing_load=AsyncMock(return_value=load),
            get_chat_routing_tokens=AsyncMock(return_value=[1] * 100),
            reserve_chat_request=AsyncMock(return_value=not (case == "declined" and i)),
        )
        for i, load in enumerate((1, 2))
    ]
    supervisor, info = _reservation_supervisor(*models)
    info.flights.settle("a", "first", 1)
    info.flights.settle("b", "second", 0)

    async def match(tokens, salt):
        if case == "finished":
            info.flights.finish("a", "first")
        return {1: 100} if case == "resident" else {}

    supervisor._block_tracker_mapping = {
        "demo": SimpleNamespace(match_routing_prefixes=match)
    }
    keys = "aaaa" if case == "spread" else "aabb"
    routes = await asyncio.gather(
        *(
            supervisor.get_chat_model(
                "demo", None, str(i), {"prefix_hint": key, "messages": [], "config": {}}
            )
            for i, key in enumerate(keys)
        )
    )
    assert [models.index(model) for model, _ in routes] == (
        [0, 1, 0, 1] if case == "spread" else [0] * 4
    )
    if case == "declined":
        assert models[1].reserve_chat_request.await_count == 2


@pytest.mark.asyncio
async def test_cancelled_leader_does_not_cancel_shared_load_probes():
    from .test_chat_routing_capacity import _reservation_supervisor

    entered, release = asyncio.Event(), asyncio.Event()

    async def load():
        entered.set()
        await release.wait()
        return 0

    models = [
        SimpleNamespace(get_chat_routing_load=AsyncMock(side_effect=load))
        for _ in range(2)
    ]
    supervisor, info = _reservation_supervisor(*models)

    async def rank(preferred):
        ranked, _ = await supervisor._rank_chat_replicas(
            "demo", info, preferred, {}, prefix="doc"
        )
        return ranked

    first = asyncio.create_task(rank(0))
    await asyncio.wait_for(entered.wait(), 1)
    second = asyncio.create_task(rank(1))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert await asyncio.wait_for(second, 1) == [1, 0]
    assert info.prefix_probes is None
    for model in models:
        model.get_chat_routing_load.assert_awaited_once()
    # The next request must get a fresh load snapshot.
    models[1].get_chat_routing_load.side_effect = None
    models[1].get_chat_routing_load.return_value = 2
    assert await rank(1) == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("xavier,key", [(False, "new"), (True, "task")])
async def test_no_prefill_cleanup_for_non_xavier_or_sticky_sessions(xavier, key):
    from .test_chat_routing_capacity import _chat_actor, _reservation_supervisor

    supervisor, _ = _reservation_supervisor(_chat_actor(4), _chat_actor(4))
    if xavier:
        supervisor._xavier_cache_mapping = {"demo": object()}
    request = {"prefix_hint": "doc", "return_prefill_status": True}
    model, reserved, owner = await supervisor.get_chat_model("demo", key, "id", request)
    try:
        assert reserved and not owner
    finally:
        model.release_chat_reservation("id")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_prefill_handoff_ends_when_reservation_is_consumed(monkeypatch, cancel):
    from ... import inference_diagnostics
    from ...model.llm.prefill import PrefillAdmission, PrefillPolicy
    from .. import model
    from ..exceptions import RequestQueueFullError
    from .test_request_priority import _actor

    actor, backend = _actor()
    backend.chat = AsyncMock(return_value={})
    gate = backend._prefill = PrefillAdmission(PrefillPolicy())
    gate._large_prefill = SimpleNamespace(reselect=True)
    actor.get_large_prefill_capacity = lambda: 1
    now = 1.0
    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    monkeypatch.setattr(model, "time", clock)
    sample = inference_diagnostics.ChatDiagnostics("id", {}, {})
    monkeypatch.setattr(inference_diagnostics, "start_chat", lambda *_: sample)
    assert await actor.reserve_prefill_transfer("pr-a", now + 10)
    now += 0.125

    async def slow_metrics(*args):
        nonlocal now
        now += 1
        if cancel:
            raise asyncio.CancelledError

    actor.record_metrics = slow_metrics
    kwargs = dict(request_id="id", _chat_reservation_id="pr-a")
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await actor.chat([], {}, **kwargs)
    else:
        await actor.chat([], {}, **kwargs)
        assert sample.fields["xl_handoff_ms"] == 125
    with pytest.raises(RequestQueueFullError):
        await actor.chat([], {}, **kwargs)
    assert gate.xl_stats["target_arrivals"] == 1
    assert gate.xl_stats["handoff_seconds"] == 0.125


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, asyncio.TimeoutError, RuntimeError])
async def test_prefill_rpc_count_and_time_share_a_snapshot(monkeypatch, error):
    from ...model.llm import large_prefill
    from ...model.llm.prefill import PrefillAdmission, PrefillPolicy

    now = 1.0
    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: now)
    monkeypatch.setattr(large_prefill, "time", clock)
    gate = PrefillAdmission(PrefillPolicy())
    snapshots = []

    async def reselect(*args):
        nonlocal now
        snapshots.append(gate.xl_metrics())
        now += 0.125
        if error:
            raise error

    client = gate._large_prefill = large_prefill.LargePrefillClient(
        AsyncMock(), reselect
    )
    await client._offer("ticket", None, None, now + 1, None)
    assert snapshots[0]["xl_prefill_reselect_attempts"] == 0
    assert snapshots[0]["xl_prefill_reselect_rpc_seconds"] == 0
    stats = gate.xl_metrics()
    assert stats["xl_prefill_reselect_attempts"] == 1
    assert stats["xl_prefill_reselect_rpc_seconds"] == 0.125
    assert stats["xl_prefill_reselect_timeouts"] == int(error is asyncio.TimeoutError)
    assert stats["xl_prefill_reselect_errors"] == int(error is RuntimeError)
