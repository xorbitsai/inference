# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio

import pytest

from ...core.exceptions import RequestQueueFullError
from ..llm.prefill import PrefillMixin


@pytest.mark.asyncio
async def test_incremental_window_reserves_short_and_serves_competing_scope(
    recovery_clock,
):
    model = PrefillMixin()
    config = {"prefill_admission": '{"long_tokens": 10}'}
    model._init_prefill(config)
    assert not config
    gate = model._prefill
    assert gate is not None
    model.limit_prefill_capacity(4)
    order = []

    async def run(name, tenant):
        async with model._admit_prefill(name, 30, tenant) as first:
            order.append(name)
            first(30, 0)

    async with model._admit_prefill("running", 30, "a") as first:
        same = asyncio.create_task(run("same", "a"))
        other = asyncio.create_task(run("other", "b"))
        await asyncio.sleep(0)
        assert model.prefill_metrics()["pending_prefill_tokens"] == 90
        assert model.prefill_metrics()["waiting_long_prefills"] == 2
        with pytest.raises(RequestQueueFullError):
            await run("full", "c")
        async with model._admit_prefill("warm", 30, "a", resident=29) as warm:
            assert gate.pending == 91
            warm(30, 29)
        first(30, 0)
        await asyncio.gather(same, other)
        assert order == ["other", "same"]
    assert not gate.pending and not gate.active and not gate.waiting
    assert not gate._service


@pytest.mark.asyncio
async def test_incremental_window_grows_on_probe_without_fast_credit(recovery_clock):
    model = PrefillMixin()
    model._init_prefill({})
    gate = model._prefill
    async with model._admit_prefill("first", 40000, None):

        async def next_request():
            async with model._admit_prefill("next", 32000, None):
                assert gate.active == 2

        task = asyncio.create_task(next_request())
        await asyncio.sleep(0)
        assert gate.active == 1
        recovery_clock.now += 1
        gate._wake()
        assert gate.active == 1
        recovery_clock.now += 1
        gate._wake()
        await asyncio.wait_for(task, 1)
        assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0
    assert gate.pending == 0


@pytest.mark.parametrize("source", ["_xavier_cache_config", "_nixl_config"])
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_disaggregated_roles_skip_automatic_admission(source, role):
    model = PrefillMixin()
    model._init_prefill({source: {"role": role}})
    assert model.prefill_metrics() is None
    with pytest.raises(ValueError, match="ordinary replicas"):
        model._init_prefill({source: {"role": role}, "prefill_admission": True})
