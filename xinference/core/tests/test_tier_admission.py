# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import pickle

import pytest

from ..exceptions import ModelAtCapacityError
from ..tier_admission import TierAdmission, TierAdmissionConfig


def _admission(capacity=4, config=None, prefill=None):
    state = {"load": 0, "prefill": prefill}
    adm = TierAdmission(
        config or TierAdmissionConfig(flex_queue_timeout=0.3),
        load=lambda: state["load"],
        capacity=lambda: capacity,
        prefill=lambda: state["prefill"],
    )
    return adm, state


async def _enter(adm, state, tier):
    await adm.admit(tier)
    state["load"] += 1


def _leave(adm, state, tier):
    state["load"] -= 1
    adm.release(tier)


@pytest.mark.asyncio
async def test_online_is_never_delayed_and_reserves_headroom():
    adm, state = _admission(capacity=4)
    assert adm.headroom() == 1
    for _ in range(4):
        await _enter(adm, state, "default")
    assert adm.in_flight["default"] == 4
    with pytest.raises(ModelAtCapacityError):
        await adm.admit("batch")


@pytest.mark.asyncio
async def test_batch_is_refused_at_once_without_headroom():
    adm, state = _admission(capacity=4)
    for _ in range(3):
        await _enter(adm, state, "batch")
    # capacity 4, headroom 1: the fourth slot is reserved for online.
    with pytest.raises(ModelAtCapacityError) as caught:
        await asyncio.wait_for(adm.admit("batch"), 0.1)
    assert caught.value.retry_after >= 1
    await _enter(adm, state, "default")


@pytest.mark.asyncio
async def test_flex_waits_then_is_admitted_when_headroom_returns():
    adm, state = _admission(
        capacity=2, config=TierAdmissionConfig(flex_queue_timeout=2)
    )
    await _enter(adm, state, "default")
    waiter = asyncio.create_task(adm.admit("flex"))
    await asyncio.sleep(0.05)
    assert not waiter.done() and adm.snapshot()["waiting"]["flex"] == 1
    _leave(adm, state, "default")
    await asyncio.wait_for(waiter, 1)
    assert adm.in_flight["flex"] == 1 and adm.snapshot()["waiting"]["flex"] == 0


@pytest.mark.asyncio
async def test_flex_times_out_with_model_at_capacity():
    adm, state = _admission(capacity=2)
    await _enter(adm, state, "default")
    with pytest.raises(ModelAtCapacityError):
        await adm.admit("flex")
    assert adm.snapshot()["waiting"]["flex"] == 0
    assert adm.in_flight["flex"] == 0


@pytest.mark.asyncio
async def test_cancelled_flex_waiter_leaves_no_state():
    adm, state = _admission(
        capacity=2, config=TierAdmissionConfig(flex_queue_timeout=5)
    )
    await _enter(adm, state, "default")
    waiter = asyncio.create_task(adm.admit("flex"))
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert adm.snapshot()["waiting"]["flex"] == 0
    _leave(adm, state, "default")
    await adm.admit("flex")
    assert adm.in_flight["flex"] == 1


@pytest.mark.asyncio
async def test_per_tier_caps_and_prefill_pressure():
    adm, state = _admission(
        capacity=10, config=TierAdmissionConfig(batch_max_in_flight=1)
    )
    await _enter(adm, state, "batch")
    with pytest.raises(ModelAtCapacityError):
        await adm.admit("batch")
    await _enter(adm, state, "flex")
    adm, state = _admission(
        capacity=10, prefill={"waiting_long_prefills": 1, "pending_prefill_tokens": 0}
    )
    with pytest.raises(ModelAtCapacityError):
        await adm.admit("batch")
    await adm.admit("default")
    state["prefill"] = {"waiting_long_prefills": 0}
    await adm.admit("batch")


@pytest.mark.asyncio
async def test_unbounded_replica_only_applies_explicit_caps():
    adm = TierAdmission(
        TierAdmissionConfig(),
        load=lambda: 100,
        capacity=lambda: float("inf"),
    )
    for _ in range(5):
        await adm.admit("batch")


def test_error_survives_pickling():
    err = pickle.loads(pickle.dumps(ModelAtCapacityError("full", retry_after=7)))
    assert err.retry_after == 7 and str(err) == "full"


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("XINFERENCE_TIER_FLEX_QUEUE_TIMEOUT", "5")
    monkeypatch.setenv("XINFERENCE_TIER_ONLINE_HEADROOM", "3")
    monkeypatch.setenv("XINFERENCE_TIER_BATCH_MAX_IN_FLIGHT", "bad")
    cfg = TierAdmissionConfig.from_env()
    assert cfg.flex_queue_timeout == 5 and cfg.online_headroom == 3
    assert cfg.batch_max_in_flight is None
