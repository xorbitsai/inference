# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ...model.llm.core import LLM
from ..model import ModelActor


class _Model(LLM):
    native = False
    fallback = True
    chat_priority = False

    def load(self):
        pass

    @classmethod
    def check_lib(cls):
        return True

    @classmethod
    def match_json(cls, *args):
        return True

    def supports_chat_priority(self):
        return self.chat_priority

    def get_request_priority_capacity(self, generate_config=None):
        return 1


def _actor(native=False, fallback=True, chat_priority=False):
    model = object.__new__(_Model)
    model.supports_native_request_priority = native
    model.supports_request_priority_fallback = fallback
    model.chat_priority = chat_priority
    model.model_uid = "m"
    model.model_family = SimpleNamespace(to_description=lambda: {"model_type": "LLM"})
    actor = ModelActor("t:1", "t:2", model, "m-0", None)
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    return actor


def _prepare(actor, config, tier, hint=None):
    args, kwargs = actor._prepare_request_priority(
        (config,), {}, priority_hint=hint, service_tier=tier
    )
    return args[0], kwargs


@pytest.mark.parametrize("tier,prio", [("flex", 9999), ("batch", 10000)])
def test_priority_policy_engine_gets_tier_priority(tier, prio):
    actor = _actor(native=True, chat_priority=True)
    config, kwargs = _prepare(actor, {"priority": -5}, tier, hint=-1)
    assert config["priority"] == prio
    assert "_request_priority" not in kwargs


@pytest.mark.parametrize("tier", ["flex", "batch"])
@pytest.mark.parametrize("given", [{}, {"priority": 7}])
def test_fcfs_engine_gets_no_priority(tier, given):
    actor = _actor(native=True, fallback=False, chat_priority=False)
    config, _ = _prepare(actor, dict(given, max_tokens=5), tier)
    assert "priority" not in config
    assert config["max_tokens"] == 5


@pytest.mark.parametrize("tier,prio", [("flex", 9999), ("batch", 10000)])
def test_shared_queue_engine_orders_by_tier(tier, prio):
    actor = _actor(native=False, fallback=True)
    config, kwargs = _prepare(actor, {"priority": -5}, tier)
    assert "priority" not in config
    assert kwargs["_request_priority"] == prio


def test_online_tiers_are_unchanged():
    actor = _actor(native=True, chat_priority=True)
    config, _ = _prepare(actor, {"priority": 3}, "default")
    assert config == {"priority": 3}
    config, _ = _prepare(actor, {}, "default", hint=-1)
    assert config["priority"] == -1
    config, _ = _prepare(actor, {}, "default")
    assert "priority" not in config


def test_request_service_tier_reads_raw_params():
    assert ModelActor._request_service_tier({}) == "default"
    assert (
        ModelActor._request_service_tier({"raw_params": {"service_tier": "flex"}})
        == "flex"
    )
