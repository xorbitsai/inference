# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ..large_prefill import LargePrefillGroup, spare_slots
from ..utils import build_replica_model_uid
from .test_chat_routing_capacity import _chat_actor, _reservation_supervisor


def test_sibling_sample_bounded_fresh_and_single_owner():
    g = LargePrefillGroup(((0, 0), (1, 1)))
    g.event(0, "a", "start", 1)
    g.sample(0, "a", 1.1, 3)
    assert not g.redirect(1, 1.15)
    assert [g.redirect(0, 1.2) for _ in range(3)] == [True, True, False]
    g.sample(0, "a", 1.3, 1)
    assert not g.redirect(0, 2.3)
    g.sample(0, "a", 2.4, 1)
    g.sample(0, "a", 2.5, 0)
    g.sample(0, "a", 2.41, 1)
    assert not g.redirect(0, 2.6)
    g.event(1, "b", "start", 2.7)
    g.sample(0, "a", 2.8, 2)
    assert not g.redirect(0, 2.9)
    g.event(0, "a", "finish", 3)
    g.sample(0, "a", 3.1, 2)
    assert not g.redirect(1, 3.2)
    g.event(0, "c", "finish", 3.3)
    assert g.event(0, "c", "start", 3.4) == "skip"


@pytest.mark.parametrize(
    "options,slots,reason",
    [
        ({}, 2, None),
        ({"waiting": 1}, 0, "engine_queue"),
        ({"running": 12}, 0, "engine_capacity"),
        ({"capacity": None}, 0, "unknown"),
        ({"peak_kv": None}, 0, "unknown"),
        ({"peak_kv": float("nan")}, 0, "unknown"),
        ({"peak_kv": 0.75}, 1, None),
        ({"peak_kv": 0.85}, 0, "kv"),
        ({"pending": 16384}, 1, None),
        ({"pending": 32768}, 0, "pending"),
        ({"slow": True, "waiting": 1}, 0, "slow"),
    ],
)
def test_overload_guards(options, slots, reason):
    sample = dict(waiting=0, running=1, capacity=16, peak_kv=0.2, pending=0, slow=False)
    stats = {}
    assert spare_slots(**{**sample, **options}, stats=stats) == slots
    assert stats == ({f"blocked_{reason}": 1} if reason else {})


@pytest.mark.parametrize("active,slots", [(1, 2), (2, 1), (3, 0), (4, 0)])
def test_reserve_regular_capacity(active, slots):
    actor = _chat_actor(128, active=active, request_limit=4)
    actor._model._prefill = SimpleNamespace(
        _large_prefill=object(),
        large_prefill_capacity=lambda: 2,
        xl_stats={"blocked_actor": 0},
    )
    assert actor.get_large_prefill_capacity() == slots
    actor._replica_draining = True
    assert actor.get_large_prefill_capacity() == 0
    assert actor._model._prefill.xl_stats["blocked_actor"] == 1 + int(not slots)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,expected",
    [
        ("ordinary", 1),
        ("interactive", 1),
        ("hint", 1),
        ("key", 0),
        ("cached", 0),
        ("unreachable", 0),
        ("missing", 0),
        ("disabled", 0),
        ("full", 0),
        ("invalid", 0),
        ("replaced", 0),
        ("maintenance", 0),
    ],
)
async def test_xl_supervisor_selection(monkeypatch, kind, expected):
    monkeypatch.delenv("XINFERENCE_XL_PREFILL_ROUTING", raising=False)
    models = [
        SimpleNamespace(
            get_large_prefill_capacity=AsyncMock(return_value=2),
            get_chat_routing_load=AsyncMock(return_value=1),
            get_chat_routing_tokens=AsyncMock(return_value=[1] * 1000),
            reserve_chat_request=AsyncMock(return_value=True),
        )
        for _ in range(2)
    ]
    s, info = _reservation_supervisor(*models)
    s._replica_instances = {("demo", 0): 1, ("demo", 1): 2}
    uid = build_replica_model_uid("demo", 0)
    probe = "probe_available"
    if kind == "unreachable":
        models[1].get_large_prefill_capacity.side_effect = TimeoutError()
        probe = "probe_error"
    elif kind in ("missing", "disabled"):
        peer = _chat_actor(8)
        if kind == "disabled":
            peer._model._prefill = SimpleNamespace(_large_prefill=None)
        models[1].get_large_prefill_capacity.side_effect = (
            peer.get_large_prefill_capacity
        )
        probe = "probe_error"
    elif kind == "invalid":
        models[1].get_large_prefill_capacity.return_value = True
        probe = "probe_error"
    elif kind == "full":
        models[1].get_large_prefill_capacity.return_value = 0
        probe = "probe_full"
    assert s.large_prefill_event(uid, "t", "start") == "grant"
    await asyncio.gather(*s._large_prefill_probes)
    if kind == "replaced":
        s._replica_instances[("demo", 1)] += 1
    if kind in ("key", "cached", "interactive", "hint"):
        s._block_tracker_mapping = {
            "demo": SimpleNamespace(
                match_routing_prefixes=AsyncMock(
                    return_value={1: 990} if kind == "cached" else {}
                )
            )
        }
        req = (
            {"interactive": True}
            if kind == "interactive"
            else {"prefix_hint": "doc", "messages": [], "config": {}}
        )
        chosen, _ = await s.get_chat_model(
            "demo", "task" if kind == "key" else None, "rid", req
        )
    else:
        chosen = await s.get_model("demo", for_inference=kind != "maintenance")
    assert chosen is models[expected]
    models[1].get_large_prefill_capacity.assert_awaited_once()
    s.large_prefill_event(uid, "t", "finish")
    info.active_replica_ids[:] = [0]
    assert s.large_prefill_event(uid, "next", "start") == "skip"
    assert info.large_prefill_events[probe] == 1
    assert info.large_prefill_events["initial_redirect"] == expected
    assert sum(info.large_prefill_events.values()) == 1 + expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result", ["ok", "replaced", "stale", "busy", "closed", "timeout", "follower"]
)
async def test_reselect_only_consumes_fresh_slots_and_returns_failed_reservations(
    monkeypatch, result
):
    import time

    from ..large_prefill import PrefillRoute

    monkeypatch.delenv("XINFERENCE_XL_PREFILL_ROUTING", raising=False)
    monkeypatch.delenv("XINFERENCE_XL_PREFILL_RESELECT", raising=False)
    peer = SimpleNamespace(
        get_large_prefill_capacity=AsyncMock(return_value=1),
        reserve_prefill_transfer=AsyncMock(),
        release_chat_reservation=AsyncMock(),
    )
    s, info = _reservation_supervisor(SimpleNamespace(), peer)
    s._replica_instances = {("demo", 0): 1, ("demo", 1): 2}
    uid = build_replica_model_uid("demo", 0)
    assert s.large_prefill_event(uid, "xl", "start") == "grant"
    group = info.large_prefill
    route = PrefillRoute(group.instances, "text", "src")
    deadline = time.time() + 10
    if result == "stale":
        await group.probe
        group._measured -= 2
    if result == "follower":
        info.flights.settle("text", "other", 0)

    async def attempt(*args):
        if result == "replaced":
            s._replica_instances[("demo", 1)] += 1
        if result == "closed":
            s.large_prefill_event(uid, "xl", "finish")
        if result == "timeout":
            raise asyncio.TimeoutError
        return result != "busy"

    peer.reserve_prefill_transfer.side_effect = attempt
    if result == "timeout":
        with pytest.raises(asyncio.TimeoutError):
            await s.reselect_prefill(uid, "xl", route, deadline, "pr-id")
    else:
        assert await s.reselect_prefill(uid, "xl", route, deadline, "pr-id") is (
            peer if result == "ok" else None
        )
    if result in ("stale", "follower"):
        peer.reserve_prefill_transfer.assert_not_called()
    else:
        assert not group.redirect(0, time.monotonic())
        assert peer.release_chat_reservation.await_count == (result != "ok")
    assert info.large_prefill_events == {"probe_available": 1}


@pytest.mark.asyncio
async def test_expired_transfer_does_not_get_an_ordinary_admission():
    import time

    from ..exceptions import RequestQueueFullError
    from ..model import _admit_request

    actor = _chat_actor(128, active=0, request_limit=8)
    actor._model._prefill = SimpleNamespace(
        _large_prefill=SimpleNamespace(reselect=True),
        large_prefill_capacity=lambda: 1,
        policy=SimpleNamespace(timeout_ms=60000),
    )
    assert not await actor.reserve_prefill_transfer("pr-a", time.time() - 1)
    assert await actor.reserve_prefill_transfer("pr-b", time.time() + 1)
    args = {"_chat_reservation_id": "pr-b"}
    await _admit_request(actor, args, False)
    assert 0 < args["_prefill_route"].deadline - time.monotonic() <= 1
    assert not args["_prefill_route"].pair
    assert not actor._chat_reservations and not actor._prefill_routes
    with pytest.raises(RequestQueueFullError):
        await _admit_request(actor, {"_chat_reservation_id": "pr-b"}, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,eligible",
    [
        ("busy_then_free", True),
        ("already_diverted", False),
        ("affinity", False),
        ("known_advantage", False),
        ("unknown", False),
        ("legacy", False),
        ("retained_actor", True),
        ("global_off", False),
        ("routing_off", False),
        ("reselect_off", False),
    ],
)
async def test_reselect_permission_follows_original_unpinned_rank_only(
    monkeypatch, kind, eligible
):
    monkeypatch.delenv("XINFERENCE_XL_PREFILL_ROUTING", raising=False)
    monkeypatch.delenv("XINFERENCE_XL_PREFILL_RESELECT", raising=False)
    models = [
        SimpleNamespace(
            get_chat_routing_load=AsyncMock(
                return_value=1 if r == 0 or kind != "busy_then_free" else 5
            ),
            get_chat_routing_tokens=AsyncMock(return_value=[1] * 1000),
            get_large_prefill_capacity=AsyncMock(return_value=1),
            reserve_chat_request=AsyncMock(return_value=True),
            reserve_reroutable_chat=AsyncMock(return_value=True),
        )
        for r in range(2)
    ]
    s, info = _reservation_supervisor(*models)
    s._replica_instances = {("demo", 0): 1, ("demo", 1): 2}
    if kind == "global_off":
        from .. import supervisor

        monkeypatch.setattr(supervisor, "XINFERENCE_PREFILL_ROUTING", False)
    if kind == "routing_off":
        monkeypatch.setenv("XINFERENCE_XL_PREFILL_ROUTING", "0")
        monkeypatch.setenv("XINFERENCE_XL_PREFILL_RESELECT", "1")
    if kind == "reselect_off":
        monkeypatch.setenv("XINFERENCE_XL_PREFILL_RESELECT", "0")
    if kind in ("global_off", "routing_off"):
        uid = build_replica_model_uid("demo", 0)
        assert s.large_prefill_event(uid, "xl", "start") == "skip"
        assert info.large_prefill is None
        models[1].get_large_prefill_capacity.assert_not_called()
    if kind == "retained_actor":
        models[0].reserve_reroutable_chat.side_effect = AttributeError("old actor")
    matched = {1: 0, 2: 0}
    if kind == "known_advantage":
        matched[1] = 999
    if kind == "unknown":
        matched.pop(2)
    s._block_tracker_mapping = {
        "demo": SimpleNamespace(match_routing_prefixes=AsyncMock(return_value=matched))
    }
    if kind == "already_diverted":
        s.large_prefill_event(build_replica_model_uid("demo", 0), "xl", "start")
        await asyncio.gather(*s._large_prefill_probes)
    req = {
        "prefix_hint": "doc",
        "messages": [],
        "config": {},
        "allow_prefill_reselect": kind != "legacy",
    }
    actor, reserved = await s.get_chat_model(
        "demo", "task" if kind == "affinity" else None, "rid", req
    )
    assert reserved and actor is models[int(kind == "already_diverted")]
    assert actor.reserve_reroutable_chat.await_count == int(eligible)
    if eligible:
        actor.reserve_reroutable_chat.assert_awaited_once_with(
            ((0, 1), (1, 2)), "doc", "rid"
        )
    if kind == "retained_actor":
        actor.reserve_chat_request.assert_awaited_once_with("rid")


@pytest.mark.asyncio
async def test_stream_handoff_is_not_an_actor_error():
    from ..exceptions import PrefillRedirect
    from ..model import _finalize_stream

    async def source():
        raise PrefillRedirect(None, "pr-target")
        yield  # pragma: no cover

    results = []
    stream = await _finalize_stream(source(), results.append)
    with pytest.raises(PrefillRedirect):
        await anext(stream)
    assert results == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [True, False])
async def test_chat_logs_engine_errors_but_not_expected_handoffs(redirect, caplog):
    import logging

    from ..exceptions import PrefillRedirect
    from .test_request_priority import _actor

    actor, model = _actor()
    actor._lock = None
    model.supports_native_request_priority = True
    exc = PrefillRedirect(None, "pr-id") if redirect else RuntimeError("engine failed")
    model.async_chat = AsyncMock(side_effect=exc)
    with caplog.at_level(logging.ERROR, logger="xinference.core.model"):
        with pytest.raises(type(exc)):
            await actor.chat([], {}, request_id="internal-test")
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR and r.exc_info]
    assert bool(errors) == (not redirect)
