# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ...model.llm.core import LLM
from ..exceptions import ModelAtCapacityError
from ..model import ModelActor
from ..tier_admission import TierAdmissionConfig


class _Model(LLM):
    supports_request_priority_fallback = False
    allow_batch = True

    def load(self):
        pass

    @classmethod
    def check_lib(cls):
        return True

    @classmethod
    def match_json(cls, *args):
        return True


def _actor(limit=4, flex_timeout=0.3):
    model = object.__new__(_Model)
    model.model_uid = "tier-model"
    model.model_family = SimpleNamespace(to_description=lambda: {"model_type": "LLM"})
    actor = ModelActor("t:1", "t:2", model, "tier-model-0", limit)
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    actor._tier_admission.config = TierAdmissionConfig(flex_queue_timeout=flex_timeout)
    return actor, model


async def _wait_for(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(wait(), 3)


def _blocking_model(model, seen=None):
    unblock = asyncio.Event()

    async def infer(prompt, config):
        if seen is not None:
            seen.append(config)
        if prompt == "hold":
            await unblock.wait()
        return {"choices": []}

    model.generate = infer
    return unblock


def _tier(name):
    return {"raw_params": {"service_tier": name}}


@pytest.mark.asyncio
async def test_batch_is_refused_while_online_load_keeps_headroom():
    actor, model = _actor(limit=4)
    unblock = _blocking_model(model)
    online = [
        asyncio.create_task(actor.generate("hold", {}, request_id=f"o{i}"))
        for i in range(3)
    ]
    await _wait_for(lambda: actor._serve_count == 3)
    with pytest.raises(ModelAtCapacityError):
        await actor.generate("x", {}, **_tier("batch"))
    # Refusal leaves no accounting behind and online still gets the slot.
    assert actor._tier_admission.in_flight["batch"] == 0
    await actor.generate("x", {})
    unblock.set()
    await asyncio.gather(*online)
    assert actor._serve_count == 0
    assert actor._tier_admission.in_flight == {"default": 0, "flex": 0, "batch": 0}
    await actor.generate("x", {}, **_tier("batch"))


@pytest.mark.asyncio
async def test_flex_waits_for_online_to_finish_and_times_out_otherwise():
    actor, model = _actor(limit=2, flex_timeout=2)
    unblock = _blocking_model(model)
    online = asyncio.create_task(actor.generate("hold", {}, request_id="o"))
    await _wait_for(lambda: actor._serve_count == 1)
    flex = asyncio.create_task(actor.generate("x", {}, **_tier("flex")))
    await _wait_for(lambda: actor._tier_admission.snapshot()["waiting"]["flex"] == 1)
    assert actor._serve_count == 1  # a waiting flex request holds no slot
    unblock.set()
    await asyncio.gather(online, flex)
    assert actor._serve_count == 0
    assert actor._tier_admission.in_flight["flex"] == 0

    actor, model = _actor(limit=2, flex_timeout=0.2)
    unblock = _blocking_model(model)
    online = asyncio.create_task(actor.generate("hold", {}, request_id="o"))
    await _wait_for(lambda: actor._serve_count == 1)
    with pytest.raises(ModelAtCapacityError):
        await actor.generate("x", {}, **_tier("flex"))
    unblock.set()
    await online


@pytest.mark.asyncio
async def test_cancelled_flex_request_releases_its_place():
    actor, model = _actor(limit=2, flex_timeout=5)
    unblock = _blocking_model(model)
    online = asyncio.create_task(actor.generate("hold", {}, request_id="o"))
    await _wait_for(lambda: actor._serve_count == 1)
    flex = asyncio.create_task(actor.generate("x", {}, **_tier("flex")))
    await _wait_for(lambda: actor._tier_admission.snapshot()["waiting"]["flex"] == 1)
    flex.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flex
    assert actor._tier_admission.snapshot()["waiting"]["flex"] == 0
    unblock.set()
    await online
    assert actor._tier_admission.in_flight == {"default": 0, "flex": 0, "batch": 0}


@pytest.mark.asyncio
async def test_failed_request_releases_tier_slot_and_fcfs_gets_no_priority():
    actor, model = _actor(limit=4)
    seen = []

    async def boom(prompt, config):
        seen.append(config)
        raise RuntimeError("engine failed")

    model.generate = boom
    with pytest.raises(RuntimeError):
        await actor.generate("x", {"priority": 3}, **_tier("batch"))
    assert "priority" not in seen[0]
    assert actor._tier_admission.in_flight["batch"] == 0
    assert actor._serve_count == 0


@pytest.mark.asyncio
async def test_invalid_tier_is_rejected_by_the_actor():
    actor, model = _actor()
    _blocking_model(model)
    with pytest.raises(ValueError, match="service_tier"):
        await actor.generate("x", {}, **_tier("bogus"))
    assert actor._tier_admission.in_flight["default"] == 0
