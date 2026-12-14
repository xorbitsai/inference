# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

from types import SimpleNamespace

import pytest

from ...model.llm.xavier import prefill


def test_bounded_flights_and_late_cleanup(monkeypatch):
    now = 0.0
    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: now))
    flights = prefill.PrefillFlights()
    monkeypatch.setattr(flights, "MAX_PENDING", 1)
    flights.start("doc", "owner", 0)
    flights.start("other", "full", 1)
    assert flights.join("doc", {0: 1, 1: 0}) is None
    now = 0.1
    assert flights.join("other", {0: 0, 1: 1}) is None
    assert flights.join("doc", {0: 2, 1: 0}) is None
    assert flights.join("doc", {0: 0, 1: 0}) is None
    assert flights.join("doc", {1: 1}) is None
    assert flights.join("doc", {0: 1, 1: 0}) == 0
    assert flights.join("doc", {0: 1, 1: 0}) is None
    now = 2
    flights.start("doc", "new", 1)
    now += 0.1
    flights.finish("doc", "owner")
    assert flights.join("doc", {0: 0, 1: 1}) == 1
    flights.finish("doc", "new")
    flights.start("other", "ending", 1)
    now += 2
    assert flights.join("other", {0: 0, 1: 1}) is None


@pytest.mark.parametrize("route", ["block_tracker", "xavier_cache"])
@pytest.mark.parametrize(
    "case",
    [
        "join",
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
    ],
)
@pytest.mark.asyncio
async def test_only_follow_active_work_with_capacity(monkeypatch, route, case):
    import asyncio
    from unittest.mock import AsyncMock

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

    async def call(rid, prefix="doc", key=None):
        request = {
            "prefix_hint": prefix,
            "prefill_id": rid,
            "messages": [],
            "config": {},
        }
        if rid != "owner" and case == "interactive":
            request = {"interactive": True}
        return (await supervisor.get_chat_model("demo", key, rid, request))[0]

    assert await call("owner") is models[0]
    now = 0.1
    models[0].get_chat_routing_load.return_value = 1
    if case == "finish":
        supervisor.finish_chat_prefill("demo", "doc", "owner")
    elif case == "refresh":
        supervisor._refresh_replica_scheduler(info)
    elif case == "declined":
        models[0].reserve_chat_request.return_value = False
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
    elif case == "sticky":
        info.routing_keys["other"] = 1
    follower = await call(
        "next",
        "different" if case == "other" else "doc",
        "other" if case == "sticky" else None,
    )
    assert follower is models[0 if case == "join" else 1]
