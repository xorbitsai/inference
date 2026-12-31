# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import AsyncIterator
from unittest.mock import AsyncMock, Mock

import pytest

from ...core.exceptions import RequestQueueFullError
from ...core.tests.test_chat_routing_capacity import _reservation_supervisor
from ..llm.prefill import EnginePressure, PrefillAdmission, PrefillPolicy


def output(tokens=(1,), cached=0):
    return SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=tokens)], num_cached_tokens=cached
    )


async def generate():
    yield output()
    yield output((1, 2))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "busy", [EnginePressure(waiting=1), EnginePressure(kv_usage=0.95)]
)
async def test_elastic_prefill_borrow_drain_share_and_recover(busy):
    pressure = EnginePressure(kv_tokens=400000)
    gate = PrefillAdmission(PrefillPolicy(), pressure=lambda: pressure)

    async def hold():
        yield output(())
        yield output()

    def long(name, scope=b"heavy"):
        return gate.submit(name, 40000, hold, scope=scope)

    active = [long(str(i)) for i in range(6)]
    for item in active:
        await anext(item)
    assert gate.snapshot()["active_long_prefill_tokens"] == 240000
    assert gate.snapshot()["prefill_budget_tokens"] == 360000
    pressure = busy
    same = long("same")
    other = long("other", b"light")
    tasks = [asyncio.create_task(anext(item)) for item in (same, other)]
    await asyncio.sleep(0)
    assert gate.active == 6 and len(gate.waiting) == 2
    assert gate.snapshot()["prefill_budget_tokens"] == 0
    short = gate.submit("short", 512, generate)
    await anext(short)
    await short.aclose()
    for item in active[:-1]:
        await anext(item)
        await item.aclose()
    assert not any(task.done() for task in tasks)
    await anext(active[-1])
    await active[-1].aclose()
    await asyncio.wait_for(tasks[1], 1)
    assert not tasks[0].done()
    assert gate.active_tokens == 40000
    # Resume one threshold at a time without another arrival.
    pressure = EnginePressure(kv_tokens=400000)
    gate._last_progress -= 2
    gate._wake()
    assert gate.snapshot()["prefill_budget_tokens"] == 40000 + 16384
    assert not tasks[0].done()
    for _ in range(2):
        gate._last_progress -= 2
        gate._wake()
    await asyncio.wait_for(tasks[0], 1)
    assert gate.active == 2
    for item in (same, other):
        await item.aclose()
    assert not gate.waiting and not gate._service and not gate._running
    assert not gate.pending and not gate.active_tokens and gate._timer is None


@pytest.mark.asyncio
async def test_waiter_wakes_with_fresh_signals_without_arrivals_or_output():
    pressure = EnginePressure(kv_usage=0.95)
    gate = PrefillAdmission(PrefillPolicy(), lambda: pressure)

    async def hold():
        yield output(())

    first = gate.submit("first", 20000, hold)
    second = gate.submit("second", 20000, hold)
    await anext(first)
    task = asyncio.create_task(anext(second))
    await asyncio.sleep(0)
    assert not task.done() and gate._timer is not None
    pressure = EnginePressure(kv_tokens=160000)
    gate._last_progress -= 2
    # The next recovery step can cover both requests.
    gate._budget = 24000
    await asyncio.wait_for(task, 1)
    assert gate.active == 2 and gate._timer is None
    await first.aclose()
    await second.aclose()
    assert not gate._running and not gate._service


def test_short_baseline_needs_a_sample_without_long_traffic():
    gate = PrefillAdmission(PrefillPolicy())
    gate._claim(b"a", 40000, 1)
    gate._record_short(2, 3)
    assert gate._target() == 0
    gate._release(b"a", 40000)
    gate._record_short(0.1, 4)
    assert gate._target() == pytest.approx(0.2)


def test_short_latency_feedback_uses_measured_cold_work_and_decays():
    gate = PrefillAdmission(PrefillPolicy())
    gate._record_short(0.1, 10.0)
    gate._claim(b"a", 64000, 11.0)
    gate._record_long(48000, 12.0)
    assert gate._rate == 48000
    gate.short_pending = 1
    assert gate._window(12) == 9600
    gate.short_pending = 0
    gate._record_short(0.3, 12.0)
    assert gate._window(12.1) == 9600
    assert gate._window(13.1) == 64000 + 16384
    gate._release(b"a", 64000)
    assert gate._window(15.0) is None
    configured = PrefillAdmission(PrefillPolicy(short_ttft_target_ms=500))
    configured._record_short(0.4, 1)
    assert configured._window(1) is None
    configured._record_short(0.55, 2)
    assert configured._window(2.1) == 0


def test_continuous_short_traffic_recovers_after_engine_backlog():
    pressure = EnginePressure(waiting=2)
    gate = PrefillAdmission(PrefillPolicy(short_ttft_target_ms=500), lambda: pressure)
    gate.short_pending = 1
    gate._claim(b"heavy", 20000, 10.0)
    gate._record_long(20000, 10.1)
    assert gate._window(10.1) == 0
    pressure = EnginePressure()
    assert gate._window(11.2) == 20000 + 16384
    assert gate._window(12.3) == 20000 + 2 * 16384
    assert gate._fits(20000, gate._window(12.3))
    for tick in range(14, 25):
        gate._window(tick)
    assert gate._window(26) == int(gate._rate * 0.5)


def _clear_pressure(**changes):
    return replace(
        EnginePressure(
            kv_tokens=400000,
            peak_kv_usage=0.1,
            running=1,
            max_sequences=12,
            rank_kv_tokens=400000,
        ),
        **changes,
    )


@pytest.mark.asyncio
async def test_recovery_uses_fair_heads_uncached_cost(monkeypatch):
    from ..llm import prefill

    now = 100.0
    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: now))
    pressure = _clear_pressure()
    gate = PrefillAdmission(PrefillPolicy(), lambda: pressure)

    async def hold():
        yield output(())
        yield output(cached=640)

    # Warm the throughput estimate at 80k tokens/s, then force a backlog.
    seed = gate.submit("seed", 40640, hold)
    await anext(seed)
    now += 0.5
    await anext(seed)
    await seed.aclose()
    assert gate._rate == 80000
    first = gate.submit("first", 40055, hold, resident=640, scope=b"busy")
    await anext(first)
    pressure = EnginePressure(waiting=1)
    same = gate.submit("same", 70000, hold, scope=b"busy")
    other = gate.submit("other", 40055, hold, resident=640, scope=b"other")
    tasks = [asyncio.create_task(anext(item)) for item in (same, other)]
    await asyncio.sleep(0)
    assert gate._window(now) == 0
    assert gate.snapshot()["prefill_budget_backlog_cuts"] == 1

    # A fresh probe can cover exactly the 39,415-token fair head. The larger
    # first arrival must neither set the budget nor jump ahead of that head.
    pressure = _clear_pressure()
    now += 0.5
    gate._wake()
    assert not any(task.done() for task in tasks)
    now += 0.5
    gate._wake()
    await asyncio.wait_for(tasks[1], 1)
    assert gate.active_tokens == 2 * 39415
    snapshot = gate.snapshot()
    assert snapshot["prefill_budget_tokens"] == gate.active_tokens
    assert snapshot["prefill_budget_recoveries"] == 1
    assert snapshot["prefill_budget_fast_recoveries"] == 1
    assert snapshot["long_prefill_admissions"] == 3
    assert snapshot["long_prefill_admission_wait_seconds"] == 1
    gate._wake()
    assert not tasks[0].done()
    await first.aclose()
    await other.aclose()
    await asyncio.wait_for(tasks[0], 1)
    await same.aclose()
    assert not (gate.active or gate.pending or gate._timer or gate.waiting)


def _recovery_model(ranks=(0,), *, watermark=0.0, **scheduler_options):
    from ..llm.vllm.core import VLLMModel
    from ..vllm_load import VLLMSchedulerLoad

    model = VLLMModel.__new__(VLLMModel)
    model._active_request_ids = set()
    model._engine = SimpleNamespace(
        engine_core=SimpleNamespace(engine_ranks_managed=list(ranks)),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(
                num_gpu_blocks=6250 * len(ranks),
                block_size=16,
                kv_cache_size_tokens=100000,
                effective_attention_block_size=16,
            ),
            parallel_config=SimpleNamespace(data_parallel_size=len(ranks)),
            scheduler_config=SimpleNamespace(
                max_num_seqs=256, watermark=watermark, **scheduler_options
            ),
        ),
    )
    model._scheduler_stats = {}
    for rank in ranks:
        load = VLLMSchedulerLoad()
        load.update(0, 1)
        load.kv_cache_usage = 0.1
        model._scheduler_stats[rank] = load
    return model


@pytest.mark.parametrize(
    "native_tokens", [None, int(11000 / (8192 + 6 * 321) * 131072), 176000]
)
def test_fast_recovery_checks_group_aware_kv_capacity(recovery_clock, native_tokens):
    model = _recovery_model()
    cache = model._engine.vllm_config.cache_config
    cache.num_gpu_blocks = 11000
    # One full-attention group and six sliding groups share the pool.
    cache.kv_cache_size_tokens = native_tokens
    model._scheduler_stats[0].kv_cache_usage = 8301 / 11000
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 120000, 8)
    gate._record_long(18000, 9)
    gate._budget = 0
    assert model._prefill_pressure().kv_tokens == 176000
    window = gate._window(10, head_cost=18000)
    assert gate._fits(18000, window) is (native_tokens == 176000)


async def _hold_prefill():
    yield output(())
    yield output()


@pytest.mark.asyncio
@pytest.mark.parametrize("first,remaining_fixed", [("a", 16384), ("b", 100000)])
async def test_recovery_releases_only_the_departing_fixed_share(
    recovery_clock, first, remaining_fixed
):
    model = _recovery_model()
    cache = model._engine.vllm_config.cache_config
    cache.num_gpu_blocks, cache.kv_cache_size_tokens = 25000, 400000
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    recovery_clock.now = 8
    a = gate.submit("a", 100000, _hold_prefill)
    b = gate.submit("b", 39415, _hold_prefill)
    try:
        await anext(a)
        gate._record_long(39415, 9)
        gate._budget = 0
        recovery_clock.now = 10
        await asyncio.wait_for(anext(b), 1)
        assert gate._budget == 116384 and gate.active == 2
        load = model._scheduler_stats[0]
        load.update(1, 2)
        assert gate._window(10) == 0
        load.update(0, 2)
        await anext(a if first == "a" else b)
        assert gate._budget == remaining_fixed + 16384
        if first == "a":
            assert not gate._fits(16384, gate._budget)
    finally:
        await a.aclose()
        await b.aclose()


class _LocalCore:
    def __init__(self, ranks, local):
        self.engine_ranks_managed = list(ranks)
        processes = [object() for _ in ranks] if local else []
        self.resources = SimpleNamespace(
            engine_manager=SimpleNamespace(processes=processes)
        )

    async def get_output_async(self):
        return self.output


def _native_samples(model, *, local=True):
    # vLLM passes the envelope's stats, but not its timestamp, to the logger.
    client = model._engine.engine_core = _LocalCore(model._scheduler_stats, local)
    model._loading_thread = model._loop = None
    model._set_context_length = Mock()
    model.wait_for_load()

    async def deliver(observed_at, running, rank=0, *, copy_stats=False):
        client.output = SimpleNamespace(
            engine_index=rank,
            timestamp=observed_at,
            scheduler_stats=SimpleNamespace(
                num_waiting_reqs=0, num_running_reqs=running, kv_cache_usage=0.1
            ),
        )
        envelope = await client.get_output_async()
        assert envelope is client.output
        stats = envelope.scheduler_stats
        model._scheduler_stats[rank].record(
            SimpleNamespace(**vars(stats)) if copy_stats else stats, None
        )

    return deliver


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("invalid_rank", [2, 3])
async def test_fast_recovery_requires_ordered_samples_on_every_rank(
    recovery_clock, local, invalid_rank
):
    model = _recovery_model((2, 3))
    model._engine.vllm_config.cache_config.num_gpu_blocks_override = 6250
    model._prefill = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    deliver = _native_samples(model, local=local)
    await deliver(9.9, 0, 2)
    await deliver(9.9, 0, 3)
    assert model._prefill_pressure().rank_kv_tokens == (100000 if local else None)
    # A logger call must not inherit another sample's timestamp, even with
    # identical counters. The normal load gauges remain available.
    await deliver(9.9, 0, invalid_rank, copy_stats=True)
    assert model._prefill_pressure().rank_kv_tokens is None
    assert model._prefill_pressure().peak_kv_usage == 0.1
    for invalid in (None, 8.0, 10.1, float("nan")):
        await deliver(invalid, 0, invalid_rank)
        assert model._prefill_pressure().rank_kv_tokens is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stale", "delayed", "fresh", "abort_before_submit"])
async def test_cancellation_cannot_reuse_pre_grant_sample(recovery_clock, case):
    model = _recovery_model()
    cache = model._engine.vllm_config.cache_config
    cache.num_gpu_blocks, cache.kv_cache_size_tokens = 25000, 400000
    gate = model._prefill = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    load = model._scheduler_stats[0]
    deliver = _native_samples(model)
    recovery_clock.now = 8
    streams = [
        gate.submit(name, n, _hold_prefill)
        for name, n in (("a", 16384), ("c", 40000), ("b", 30000), ("d", 16384))
    ]
    a, c, b, d = streams
    tasks = []
    try:
        await anext(a)
        await anext(c)
        gate._record_long(30000, 9)
        load.update(1, 2)
        tasks = [asyncio.create_task(anext(s)) for s in (b, d)]
        await asyncio.sleep(0)
        recovery_clock.now = 10
        model._active_request_ids = {"a", "c"}
        await deliver(9.9, 2)
        gate._wake()
        assert gate.active == 3 and gate._budget == 72768
        if case == "abort_before_submit":
            assert gate.abort("b")
            with pytest.raises(asyncio.CancelledError):
                await tasks[0]
            assert gate._fixed_active_tokens == 16384 + 40000 + 16384
            return
        await asyncio.wait_for(tasks[0], 1)
        # A+C and B+C have identical counts. Only the latter saw B enter.
        model._active_request_ids = {"b", "c"}
        recovery_clock.now += 0.1
        refresh = case == "fresh"
        if refresh:
            await deliver(10.05, 2)
        elif case == "delayed":
            # Another A+C sample produced before B, delivered after B replaced A.
            await deliver(9.95, 2)
            assert load.updated_at == recovery_clock.now
        await a.aclose()
        assert gate.active == (3 if refresh else 2)
        assert gate.waiting["d"].ready.done() is refresh
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for stream in streams:
            await stream.aclose()
        assert not gate.active and not gate.pending
        assert gate._fixed_active_tokens == 0 and not gate._submitted


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [{"a"}, {"decision"}, {"a", "decision"}])
async def test_fast_recovery_requires_gate_owned_native_ids(recovery_clock, active):
    model = _recovery_model(max_num_active_seqs=2)
    gate = model._prefill = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    deliver = _native_samples(model)
    recovery_clock.now = 8
    a = gate.submit("a", 40000, _hold_prefill)
    try:
        await anext(a)
        gate._record_long(39415, 9)
        gate._budget = 0
        recovery_clock.now = 10
        model._active_request_ids = active
        await deliver(10.0, 1)
        window = gate._window(10, head_cost=39415)
        assert gate._fits(39415, window) is (active == {"a"})
    finally:
        await a.aclose()


@pytest.mark.parametrize("cap", [None, 3])
def test_timed_probe_cannot_rebase_on_fast_grant(recovery_clock, cap):
    model = _recovery_model(max_num_queued_reqs=cap)
    model._engine.vllm_config.cache_config.num_gpu_blocks = 25000
    model._engine.vllm_config.cache_config.kv_cache_size_tokens = 400000
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 100000, 8)
    gate._record_long(39415, 9)
    gate._budget = 0
    window = gate._window(recovery_clock.now, head_cost=39415)
    if gate._fits(39415, window):
        gate._claim(b"b", 39415, recovery_clock.now)
    assert gate._budget == 116384
    recovery_clock.now += 1
    model._scheduler_stats[0].update(0, gate.active)
    # Without a frontend cap the first grant was accelerated. Lose the
    # fast signal for the next probe without completing either request.
    if cap is None:
        model._engine.vllm_config.scheduler_config.max_num_active_seqs = gate.active
    window = gate._window(recovery_clock.now, head_cost=16384)
    assert window == 132768
    if cap is None:
        assert gate.active == 2 and not gate._fits(16384, window)
    else:
        assert gate.active == 1 and not gate._fits(39415, window)


@pytest.mark.asyncio
@pytest.mark.parametrize("short_n,decision", [(2, False), (1, True)])
async def test_frontend_cap_preserves_short_admission(
    recovery_clock, short_n, decision
):
    model = _recovery_model(max_num_queued_reqs=3)
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 40000, 8)
    gate._record_long(40000, 9)
    gate._budget = 0
    model._active_request_ids = {"a"}
    if decision:
        # async_decision registers directly with the same frontend after
        # the last scheduler sample, without claiming prefill capacity.
        model._active_request_ids.add("decision")
    assert model._prefill_pressure().running == 1

    async def frontend(request_id, n):
        # vLLM checks unfinished requests plus the requested sample count.
        if len(model._active_request_ids) + n > 3:
            pytest.fail("short request rejected by the native queue cap")
        model._active_request_ids.add(request_id)
        yield output(())

    long = gate.submit("b", 39415, lambda: frontend("b", 1))
    short = gate.submit("short", 128, lambda: frontend("short", short_n))
    task = asyncio.create_task(anext(long))
    try:
        await asyncio.sleep(0)
        await anext(short)
        assert not task.done() and "short" in model._active_request_ids
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await short.aclose()
        await long.aclose()
        gate._release(b"a", 40000)


@pytest.mark.parametrize("watermark,fast", [(0.0, True), (0.30, False), (None, False)])
def test_recovery_respects_native_kv_watermark(recovery_clock, watermark, fast):
    model = _recovery_model(watermark=watermark)
    model._scheduler_stats[0].kv_cache_usage = 0.45
    gate = PrefillAdmission(PrefillPolicy(kv_high_percent=90), model._prefill_pressure)
    gate._claim(b"a", 50000, 8)
    gate._record_long(30000, 9)
    gate._budget = 0
    window = gate._window(recovery_clock.now, head_cost=30000)
    assert gate._fits(30000, window) is fast


@pytest.mark.asyncio
async def test_active_cap_does_not_delay_ordinary_submit_without_stats(recovery_clock):
    model = _recovery_model(max_num_active_seqs=1)
    model._engine.vllm_config.scheduler_config.max_num_seqs = 8
    model._scheduler_stats.clear()
    gate = PrefillAdmission(PrefillPolicy(timeout_ms=100), model._prefill_pressure)

    async def hold():
        yield output(())

    first = gate.submit("a", 40000, hold)
    second = gate.submit("b", 40000, hold)
    try:
        await anext(first)
        await anext(second)
        assert gate.active == 2 and not gate.waiting
    finally:
        await second.aclose()
        await first.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [False, True])
async def test_fast_credit_requires_previous_grant_to_be_visible(
    recovery_clock, reported
):
    model = _recovery_model()
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"busy", 40000, 8)
    gate._record_long(32768, 9)
    gate._budget = 0
    entered = []

    async def hold(name):
        entered.append(name)
        yield output(())

    # The initial head cannot use the entire 32,768-token probe yet.
    big = gate.submit("big", 39000, lambda: hold("big"), scope=b"busy")
    first = gate.submit("one", 16384, lambda: hold("one"), scope=b"one")
    second = gate.submit("two", 16384, lambda: hold("two"), scope=b"two")
    tasks = []
    try:
        for stream in (big, first, second):
            tasks.append(asyncio.create_task(anext(stream)))
            await asyncio.sleep(0)
            if stream is first and reported:
                model._scheduler_stats[0].update(0, 2)
        await asyncio.wait_for(tasks[1], 1)
        assert gate.snapshot()["prefill_budget_fast_recoveries"] == 1
        # Reuse remaining credit only after vLLM sees the first grant.
        if reported:
            await asyncio.wait_for(tasks[2], 1)
            assert gate.active == 3
        else:
            assert gate.active == 2
            assert not gate.waiting["two"].ready.done()
        short = gate.submit("short", 128, lambda: hold("short"))
        await anext(short)
        await short.aclose()
        assert entered[-1] == "short"
        assert len(entered) == gate.active
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for stream in (big, first, second):
            await stream.aclose()
        gate._release(b"busy", 40000)


@pytest.mark.asyncio
async def test_fast_grant_does_not_spend_two_frontend_slots(
    monkeypatch, recovery_clock
):
    import sys

    from ..llm.vllm import core

    def params(*, n, max_tokens):
        return SimpleNamespace(n=n, max_tokens=max_tokens)

    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", SimpleNamespace(SamplingParams=params)
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", True)
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.32.0"))
    model = _recovery_model(max_num_active_seqs=2)
    model.model_uid = "test"
    model.reasoning_parser = None
    model._nixl_config = model._xavier_config = None
    model._model_config = {}
    model._active_request_ids = set()

    async def hold(*args, **kwargs):
        await asyncio.Event().wait()
        yield output()

    model._engine.generate = Mock(side_effect=hold)
    gate = model._prefill = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 40000, 8)
    gate._record_long(40000, 9)
    gate._budget = 0
    task = asyncio.create_task(
        model.async_generate(
            {"prompt_token_ids": [1] * 39415},
            {"stream": False, "max_tokens": 8, "n": 2},
            request_id="multi",
        )
    )
    try:
        await asyncio.sleep(0)
        if task.done():
            await task
        model._engine.generate.assert_not_called()
        assert "multi" in gate.waiting
        assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        gate._release(b"a", 40000)
    assert not gate._unverified


@pytest.mark.asyncio
async def test_unverified_waiter_does_not_disable_other_scopes(recovery_clock):
    gate = PrefillAdmission(PrefillPolicy(), _clear_pressure)
    gate._claim(b"a", 40000, 8)
    gate._record_long(40000, 9)
    gate._budget = 0

    async def hold():
        yield output(())

    multi = gate.submit("multi", 39415, hold, scope=b"a", allow_fast=False)
    single = gate.submit("single", 39415, hold, scope=b"b")
    pending = asyncio.create_task(anext(multi))
    await asyncio.sleep(0)
    assert not gate.waiting["multi"].ready.done()
    recovery_clock.now += 1
    await asyncio.wait_for(anext(single), 1)
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 1
    assert not pending.done()
    await single.aclose()
    gate._release(b"a", 40000)
    await asyncio.wait_for(pending, 1)
    assert gate._unverified == 1
    await multi.aclose()
    assert gate._unverified == gate.active == gate.pending == 0


def test_native_prompt_token_limit_keeps_fixed_probe(recovery_clock):
    model = _recovery_model(max_num_queued_tokens=50000)
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 40000, 8)
    gate._record_long(40000, 9)
    gate._budget = 0
    assert gate._window(10, head_cost=39415) == 40000 + 16384


@pytest.mark.parametrize("full_input,reported", [(64000, 1), (30000, 2), (30000, 1)])
def test_fast_credit_rechecks_the_replacement_head(
    recovery_clock, full_input, reported
):
    model = _recovery_model()
    load = model._scheduler_stats[0]
    load.kv_cache_usage = 0.4
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 40000, 8)
    gate._record_long(32768, 9)
    gate._budget = 0
    assert gate._window(10, head_cost=39000) == 72768
    load.update(0, reported)
    # A different scope becomes the fair head before another timed probe.
    # Credit only applies to this smaller request if both checks still pass.
    window = gate._window(10, head_cost=30000, head_tokens=full_input)
    assert window == (70000 if full_input == 30000 and reported == 1 else 56384)


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True])
async def test_fast_kv_guard_includes_unpinned_cached_prefix(recovery_clock, queued):
    model = _recovery_model()
    load = model._scheduler_stats[0]
    load.kv_cache_usage = 0.54
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 40000, 8)
    gate._record_long(40000, 9)
    gate._budget = 0

    async def hold():
        yield output(())

    if queued:
        load.waiting = 1
    stream = gate.submit("b", 75776, hold, resident=40960)
    task = asyncio.create_task(anext(stream))
    try:
        await asyncio.sleep(0)
        load.waiting = 0
        gate._wake()
        assert gate.active == 1
        assert gate.waiting["b"].cost == 34816
        assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await stream.aclose()
        gate._release(b"a", 40000)


def test_legacy_external_dp_does_not_treat_fleet_blocks_as_local(
    monkeypatch, recovery_clock
):
    from ..llm.vllm import core

    model = _recovery_model()
    config = model._engine.vllm_config
    config.parallel_config = SimpleNamespace(
        data_parallel_size=4, data_parallel_rank=0, data_parallel_external_lb=True
    )
    config.cache_config.num_gpu_blocks = 4 * 6250
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.10.2"))
    assert model._prefill_pressure().rank_kv_tokens is None
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.32.0"))
    config.cache_config.num_gpu_blocks = 6250
    assert model._prefill_pressure().rank_kv_tokens == 100000


def test_fast_recovery_respects_native_running_limit(recovery_clock):
    model = _recovery_model(max_num_active_seqs=1)
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 39415, 10)
    gate._record_long(39415, 11)
    gate._budget = 0
    window = gate._window(12, head_cost=39415)
    assert not gate._fits(39415, window)
    assert model._prefill_pressure().max_sequences == 256
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0
    # Without a separate active limit, the runner's sequence limit applies.
    scheduler = model._engine.vllm_config.scheduler_config
    scheduler.max_num_active_seqs = None
    assert gate._fits(39415, gate._window(13, head_cost=39415))
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 1


def test_dp_recovery_needs_known_headroom_on_every_possible_rank(recovery_clock):
    model = _recovery_model((2, 3), max_num_active_seqs=2)
    for load in model._scheduler_stats.values():
        load.kv_cache_usage = 0.7
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 75000, 10)
    gate._claim(b"b", 75000, 10)
    gate._record_long(75000, 11)
    gate._budget = 0
    assert model._prefill_pressure().kv_tokens == 200000
    assert not gate._fits(60000, gate._window(12, head_cost=60000))

    # An aggregate fit does not tell us where the next request will land.
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 20000, 10)
    gate._claim(b"b", 20000, 10)
    gate._record_long(60000, 11)
    config = model._engine.vllm_config
    model._scheduler_stats[2].kv_cache_usage = 0.1

    def probe(now):
        gate._budget = 0
        return gate._window(now, head_cost=40000)

    assert probe(12) == 40000 + 16384  # Unknown per-rank capacities.
    config.cache_config.num_gpu_blocks_override = 6250
    assert probe(13) == 40000 + 16384  # Rank 3 has too little KV left.
    model._scheduler_stats[3].kv_cache_usage = 0.1
    model._scheduler_stats[2].running = 2
    model._scheduler_stats[3].running = 0
    assert probe(14) == 40000 + 16384  # Rank 2 lacks a running slot.
    model._scheduler_stats[2].running = model._scheduler_stats[3].running = 1
    assert probe(15) == 80000


@pytest.mark.parametrize("ranks", [(2, 3), (3,)])
def test_recovery_checks_client_managed_ranks_instead_of_global_dp(
    ranks, recovery_clock
):
    model = _recovery_model(ranks)
    config = model._engine.vllm_config
    config.parallel_config.data_parallel_size = 4
    config.cache_config.num_gpu_blocks_override = 6250
    assert model._prefill_pressure().rank_kv_tokens == 100000
    # Even with the right count a sample from an unmanaged rank is insufficient.
    model._scheduler_stats[0] = model._scheduler_stats.pop(3)
    assert model._prefill_pressure().peak_kv_usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [False, True])
async def test_decoding_request_cannot_be_hidden_by_a_new_claim(recovery_clock, finish):
    model = _recovery_model()
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)

    async def engine():
        yield output(())
        yield output()
        final = output((1, 2))
        final.finished = True
        yield final

    first = gate.submit("a", 40000, engine)
    second = gate.submit("b", 40000, engine)
    await anext(first)
    recovery_clock.now += 1
    await anext(first)  # A releases prefill but is still decoding.
    await anext(second)  # B is claimed but not yet in the scheduler sample.
    assert gate.active == model._prefill_pressure().running == 1
    gate._budget = 0
    assert gate._window(recovery_clock.now + 1, head_cost=40000) == 40000 + 16384
    if finish:
        await anext(first)
    else:
        await first.aclose()
    assert gate._window(recovery_clock.now + 2, head_cost=40000) == 80000
    await first.aclose()
    await second.aclose()
    assert gate._decoding == 0
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 1


def test_recovery_respects_measured_rate_and_existing_credit():
    pressure = _clear_pressure()
    gate = PrefillAdmission(PrefillPolicy(), lambda: pressure)
    gate._claim(b"first", 30000, 10)
    gate._record_long(30000, 11)
    gate._budget = 0
    assert gate._window(12, head_cost=55000) == 60000
    assert gate._window(12, head_cost=55000) == 60000
    assert gate._window(13, head_cost=55000) == 85000
    # Unspent acceleration expires with the sample. All three regular
    # probe steps remain available, including the two that earned extra.
    assert gate._window(42, head_cost=100000) == 30000 + 3 * 16384
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 2


@pytest.mark.parametrize(
    "pressure",
    [
        _clear_pressure(peak_kv_usage=None),
        _clear_pressure(kv_tokens=None),
        _clear_pressure(rank_kv_tokens=None),
        _clear_pressure(peak_kv_usage=0.9),
        _clear_pressure(running=2),
        _clear_pressure(running=0),
        _clear_pressure(kv_tokens=70000),
        _clear_pressure(max_sequences=1),
    ],
)
def test_recovery_falls_back_if_spare_capacity_is_uncertain(pressure):
    gate = PrefillAdmission(PrefillPolicy(), lambda: pressure)
    gate._claim(b"a", 40000, 10)
    gate._record_long(40000, 11)
    gate._budget = 0
    assert gate._window(12, head_cost=40000) == 40000 + 16384
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0


@pytest.mark.asyncio
async def test_recovery_defers_to_a_waiter_that_just_became_short(monkeypatch):
    from ..llm import prefill

    now = 10.0
    monkeypatch.setattr(prefill, "time", SimpleNamespace(monotonic=lambda: now))
    pressure = _clear_pressure()
    gate = PrefillAdmission(PrefillPolicy(), lambda: pressure)

    async def hold():
        yield output(())

    first = gate.submit("first", 40000, hold)
    await anext(first)
    now += 1
    gate._record_long(40000, now)
    pressure = EnginePressure(waiting=1)
    warm = gate.submit("warm", 40000, hold)
    cold = gate.submit("cold", 40000, hold)
    tasks = [asyncio.create_task(anext(item)) for item in (warm, cold)]
    await asyncio.sleep(0)
    pressure = _clear_pressure()
    now += 1
    gate._reprice(gate.waiting["warm"], 1000)
    gate._wake()
    await asyncio.wait_for(tasks[0], 1)
    assert gate.short_pending == 1
    assert gate.active == 1
    assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0
    await warm.aclose()
    await first.aclose()
    await asyncio.wait_for(tasks[1], 1)
    await cold.aclose()
    assert not gate.pending and not gate.active


def test_recovery_preserves_short_and_kv_guards():
    pressure = _clear_pressure()
    gate = PrefillAdmission(PrefillPolicy(short_ttft_target_ms=250), lambda: pressure)
    gate._claim(b"a", 40000, 10)
    gate._record_long(40000, 11)
    gate.short_pending = 1
    assert gate._window(12, head_cost=40000) == 10000
    assert gate._window(13, progress=True, head_cost=40000) == 10000
    assert gate.snapshot()["prefill_budget_short_cuts"] == 1
    gate.short_pending = 0
    gate._record_short(0.4, 13)
    assert gate._window(13.1, progress=True, head_cost=40000) == 10000
    pressure = EnginePressure(kv_usage=0.95, kv_tokens=400000)
    assert gate._window(14, head_cost=40000) == 0
    assert gate._window(15, head_cost=40000) == 0
    assert gate.snapshot()["prefill_budget_kv_cuts"] == 1
    assert gate.snapshot()["prefill_budget_recoveries"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["early", "final", "missing", "malformed"])
async def test_engine_queue_samples_are_optional_and_counted_once(timing):
    gate = PrefillAdmission(PrefillPolicy())

    async def engine():
        first = output()
        last = output((1, 2))
        last.finished = True
        if timing == "early":
            first.metrics = last.metrics = SimpleNamespace(
                queued_ts=10, scheduled_ts=10.25
            )
        elif timing == "final":
            last.metrics = SimpleNamespace(time_in_queue=0.25)
        elif timing == "malformed":
            last.metrics = SimpleNamespace(queued_ts=1, scheduled_ts=0)
        yield first
        yield last

    for idx, cached in enumerate((0, 36000)):
        assert (
            len(
                [
                    out
                    async for out in gate.submit(
                        str(idx), 40000, engine, resident=cached
                    )
                ]
            )
            == 2
        )
    stats = gate.snapshot()
    assert stats["long_prefill_admissions"] == 1
    samples = int(timing in ("early", "final"))
    assert stats["long_prefill_engine_queue_samples"] == samples
    assert stats["long_prefill_engine_queue_seconds"] == samples * 0.25
    assert not gate.pending and not gate.active


def test_kv_room_depends_on_prompt_size_and_fresh_telemetry():
    import time

    from ..llm.vllm.core import VLLMModel
    from ..vllm_load import VLLMSchedulerLoad

    model = object.__new__(VLLMModel)
    config = SimpleNamespace(num_gpu_blocks=10000, block_size=16)
    model._engine = SimpleNamespace(vllm_config=SimpleNamespace(cache_config=config))
    load = VLLMSchedulerLoad()
    model._scheduler_stats = {0: load}
    load.updated_at = time.monotonic()
    load.kv_cache_usage = 0.5
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    gate._claim(b"a", 40000, time.monotonic())
    window = gate._window(time.monotonic())
    assert window == 104000
    assert gate._fits(64000, window)
    assert not gate._fits(64001, window)
    load.waiting = 1
    assert gate._window(time.monotonic()) == 0
    load.updated_at -= 120
    assert model._prefill_pressure() == EnginePressure(kv_tokens=160000)
    config.num_gpu_blocks = None
    assert model._prefill_pressure() == EnginePressure()
    # Use the actual engine sequence limit even without cache metadata.
    model._engine.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=6)
    gate = PrefillAdmission(PrefillPolicy(), model._prefill_pressure)
    for _ in range(6):
        assert gate._fits(20000, gate._window(time.monotonic()))
        gate._claim(b"a", 20000, time.monotonic())
    assert not gate._fits(20000, gate._window(time.monotonic()))
    # One active core plus one idle core retains half the total KV space.
    model._scheduler_stats[1] = VLLMSchedulerLoad()
    load.kv_cache_usage = 1.0
    load.updated_at = time.monotonic()
    assert model._prefill_pressure() == EnginePressure(kv_usage=0.5, max_sequences=12)


@pytest.mark.asyncio
async def test_long_fifo_short_bypass_release_before_decode():
    gate = PrefillAdmission(PrefillPolicy(max_long=1))

    async def empty_then_token():
        yield output(())
        yield output()
        yield output((1, 2))

    first = gate.submit("1", 40000, empty_then_token)
    await anext(first)
    assert gate.active == 1
    second = gate.submit("2", 40000, empty_then_token)
    third = gate.submit("3", 40000, generate)
    waiting = [asyncio.create_task(anext(it)) for it in (second, third)]
    await asyncio.sleep(0)
    assert gate.snapshot()["pending_prefill_tokens"] == 120000
    assert gate.snapshot()["waiting_long_prefills"] == 2
    short = gate.submit("4", 512, generate)
    await anext(short)
    assert all(not t.done() for t in waiting)
    await anext(first)
    await asyncio.wait_for(waiting[0], 1)
    assert gate.active == 1 and not waiting[1].done()
    await second.aclose()
    await asyncio.wait_for(waiting[1], 1)
    assert gate.active == gate.pending == 0
    for it in (first, short, third):
        await it.aclose()


@pytest.mark.asyncio
async def test_error_abort_timeout_and_cancellation_racing_grant():
    gate = PrefillAdmission(PrefillPolicy(max_long=1, queue_capacity=1, timeout_ms=50))

    async def slow():
        yield output(())
        raise RuntimeError("engine")

    first = gate.submit("1", 40000, slow)
    await anext(first)

    def unexpected_submit():
        pytest.fail("Cancelled or rejected work reached the engine")

    def waiting():
        return anext(gate.submit("2", 40000, unexpected_submit))

    waiter = asyncio.create_task(waiting())
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match="Duplicate"):
        await waiting()
    with pytest.raises(RequestQueueFullError, match="full"):
        await anext(gate.submit("overflow", 40000, generate))
    assert gate.abort("2")
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(RequestQueueFullError, match="timed out"):
        await waiting()
    assert gate.snapshot()["long_prefill_queue_timeouts"] == 1
    waiter = asyncio.create_task(waiting())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="engine"):
        await anext(first)
    assert gate.waiting["2"].ready.done() and gate.active == 1
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not gate.waiting and gate.pending == gate.active == gate.active_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached,expected", [(40000, 0), (36000, 4000), (704, 39296), (0, 40000)]
)
async def test_same_length_charged_by_uncached_remainder(cached, expected):
    gate = PrefillAdmission(PrefillPolicy(max_long=1))

    async def hold():
        yield output(())
        yield output(cached=cached)

    first = gate.submit("blocker", 40000, hold)
    await anext(first)
    item = gate.submit("item", 40000, hold, resident=cached)
    task = asyncio.create_task(anext(item))
    await asyncio.sleep(0)
    assert gate.pending == 40000 + expected
    assert task.done() == (expected < gate.policy.long_tokens)
    await first.aclose()
    await asyncio.wait_for(task, 1)
    assert gate.active_tokens == (
        expected if expected >= gate.policy.long_tokens else 0
    )
    await anext(item)
    assert gate.snapshot()["prefill_tokens_per_second"] == pytest.approx(expected / 30)
    await item.aclose()
    assert gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "estimated,hit,bucket",
    [
        (0, 36000, "short"),
        (36000, 36000, "short"),
        (36000, 704, "long"),
        (0, 40001, "long"),
    ],
)
async def test_observed_cache_reclassifies_feedback(estimated, hit, bucket):
    gate = PrefillAdmission(PrefillPolicy())

    async def engine():
        yield output(cached=hit)

    async for _ in gate.submit("r", 40000, engine, resident=estimated):
        pass
    assert gate.last_ttft[bucket] > 0
    assert gate.snapshot()["long_prefill_reclassified_short"] == int(
        estimated == 0 and hit == 36000
    )
    # A surprise hit still held a long claim during this sample.
    assert bool(gate._baseline) == (bucket == "short" and estimated == 36000)
    assert not gate._service and not gate.active and not gate.short_pending


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_queued_work_repriced_when_another_request_populates_cache(cancel):
    gate = PrefillAdmission(PrefillPolicy(max_long=1))
    probe = AsyncMock(return_value=0)

    async def hold():
        yield output(())
        yield output()

    first = gate.submit("first", 40000, hold, scope=b"a")
    await anext(first)
    cold = gate.submit("cold", 40000, hold, scope=b"b")
    hit = gate.submit("hit", 40000, hold, scope=b"a", resident_probe=probe)
    cold_task = asyncio.create_task(anext(cold))
    hit_task = asyncio.create_task(anext(hit))
    await asyncio.sleep(0)
    assert gate.pending == 120000
    probe.return_value = 39936
    await anext(first)
    if cancel:
        assert gate.abort("hit")
        with pytest.raises(asyncio.CancelledError):
            await hit_task
    else:
        await asyncio.wait_for(hit_task, 1)
        assert gate.pending == 40000 + 64
    await asyncio.wait_for(cold_task, 1)
    assert gate.active_tokens == 40000
    for item in (first, cold, hit):
        await item.aclose()
    assert not gate.pending and not gate._service and not gate.active_tokens
    assert not gate.short_pending and not gate.waiting


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["abort", "timeout", "grant"])
async def test_xavier_refresh_cannot_outlive_waiter(outcome):
    gate = PrefillAdmission(PrefillPolicy(max_long=1, timeout_ms=800))
    probing = asyncio.Event()
    stopped = asyncio.Event()

    async def hold():
        yield output(())

    async def refresh():
        if gate.pending == 80000:
            return 10000  # Still long. Adjust pending without borrowing capacity.
        probing.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return 39000  # A late result cannot change the grant or an aborted waiter.
        finally:
            stopped.set()

    first = gate.submit("first", 40000, hold)
    await anext(first)
    queued = gate.submit("next", 40000, hold, resident_probe=refresh)
    task = asyncio.create_task(anext(queued))
    await asyncio.wait_for(probing.wait(), 2)
    assert gate.active_tokens == 40000 and gate.pending == 70000
    if outcome == "grant":
        await first.aclose()
        await task
        assert gate.active_tokens == gate.pending == 30000
    elif outcome == "abort":
        assert gate.abort("next")
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RequestQueueFullError, match="timed out"):
            await task
    await asyncio.wait_for(stopped.wait(), 1)
    await first.aclose()
    await queued.aclose()
    assert not gate.waiting and not gate._service and not gate._running
    assert gate.pending == gate.active == gate.active_tokens == gate.short_pending == 0


@pytest.mark.asyncio
async def test_previous_output_is_not_evidence_of_residency():
    gate = PrefillAdmission(PrefillPolicy(max_long=1))

    async def warm():
        yield output(cached=39999)

    async for _ in gate.submit("1", 40000, warm):
        pass
    assert gate.snapshot()["prefill_tokens_per_second"] == pytest.approx(1 / 30)
    it = gate.submit("2", 40000, _hold_prefill)
    await anext(it)
    assert gate.pending == gate.active_tokens == 40000
    await it.aclose()
    assert not gate.pending


@pytest.mark.parametrize("legacy", [0, 30])
def test_obsolete_ttl_is_ignored(legacy):
    raw = {"prefix_ttl_seconds": legacy, "max_long": 1}
    with pytest.warns(FutureWarning, match="ignored"):
        assert PrefillPolicy.parse(raw) == PrefillPolicy(max_long=1)
    assert raw["prefix_ttl_seconds"] == legacy


@pytest.mark.parametrize(
    "raw",
    [
        {"bad": 1},
        {"prefix_ttl_seconds": -1},
        {"max_long": True},
        {"timeout_ms": 0},
        "[]",
        {"long_tokens": -1},
        {"kv_high_percent": 101},
        {"short_ttft_target_ms": 0},
    ],
)
def test_invalid_policy(raw):
    with pytest.raises(ValueError):
        PrefillPolicy.parse(raw)


@pytest.mark.asyncio
async def test_prefill_load_routing_and_mixed_worker_fallback(monkeypatch):
    monkeypatch.setattr("xinference.core.supervisor.XINFERENCE_PREFILL_ROUTING", True)
    a, b = [
        SimpleNamespace(
            get_chat_prefill_load=AsyncMock(
                return_value=(n, {"pending_prefill_tokens": tokens}, None)
            )
        )
        for n, tokens in [(2, 80000), (5, 3000)]
    ]
    supervisor, info = _reservation_supervisor(a, b)

    async def rank():
        ranked, _ = await supervisor._rank_chat_replicas(
            "demo", info, 0, {"interactive": True}
        )
        return ranked

    assert await rank() == [1, 0]
    b.get_chat_prefill_load.side_effect = AttributeError("bad scheduler data")
    b.get_chat_routing_load = AsyncMock(return_value=5)
    await rank()
    b.get_chat_routing_load.assert_not_awaited()
    del b.get_chat_prefill_load
    assert await rank() == [0, 1]


@pytest.fixture
def prefill_model(monkeypatch):
    import sys

    from ..llm.vllm import core

    class SamplingParams:
        def __init__(self, *, max_tokens, n, prompt_logprobs=None):
            self.max_tokens = max_tokens
            self.n = n
            self.prompt_logprobs = prompt_logprobs

    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(SamplingParams=SamplingParams),
    )
    monkeypatch.setattr(core, "VLLM_INSTALLED", True)
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.34.0"))
    model = object.__new__(core.VLLMModel)
    model.model_uid = "test"
    model.reasoning_parser = None
    model._nixl_config = model._xavier_config = None
    model._model_config = {}
    model._active_request_ids = set()
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        "ids",
        "text",
        "native",
        "XavierHybridGPUConnector",
        "XavierHybridTieredConnector",
        "busy_tokenizer",
    ],
)
async def test_vllm_defers_submission_and_preserves_usage(
    monkeypatch, prefill_model, stream, source
):
    from ..llm.vllm import core

    submitted = []
    blocked = asyncio.Event()

    async def generate(prompt, params, request_id, **kwargs):
        submitted.append(request_id)
        if request_id == "first":
            await blocked.wait()
        yield SimpleNamespace(
            prompt_token_ids=(
                [1] * len(prompt)
                if isinstance(prompt, str)
                else prompt["prompt_token_ids"]
            ),
            num_cached_tokens=1,
            finished=True,
            outputs=[
                SimpleNamespace(index=0, text="ok", token_ids=[4], finish_reason="stop")
            ],
        )

    model = prefill_model
    model._engine = SimpleNamespace(generate=generate)
    if source == "text":
        model._engine.get_tokenizer = lambda: lambda text, **kwargs: SimpleNamespace(
            input_ids=[1] * len(text)
        )
    if source == "busy_tokenizer":
        model._get_tokenizer = AsyncMock(side_effect=RuntimeError("Already borrowed"))
    model._prefill = PrefillAdmission(PrefillPolicy(max_long=1, long_tokens=3))
    hybrid = source.startswith("Xavier")
    use_ids = source == "ids" or hybrid
    if hybrid:
        model._engine.vllm_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector=source)
        )
        model._xavier_config = {
            "block_tracker_uid": "b",
            "block_tracker_address": "host",
            "rank": 2,
        }
        match = AsyncMock(return_value={1: 9})
        monkeypatch.setattr(
            core.xo,
            "actor_ref",
            AsyncMock(return_value=SimpleNamespace(match_routing_prefixes=match)),
        )

    async def run(name, length):
        config = {"stream": stream, "max_tokens": 8, "n": 1}
        if use_ids:
            config["cache_salt"] = "scope-" + name
        result = await model.async_generate(
            (
                "x" * length
                if name == "second" and not use_ids
                else {"prompt_token_ids": [1] * length}
            ),
            config,
            request_id=name,
        )
        if stream:
            assert [c async for c in result]
        else:
            assert result["usage"]["prompt_tokens"] == length

    first = asyncio.create_task(run("first", 10))
    second = asyncio.create_task(run("second", 10))

    async def enqueued():
        while not model._prefill.waiting:
            if second.done():
                await second
                pytest.fail("second prompt bypassed its queue")
            await asyncio.sleep(0.001)

    await asyncio.wait_for(enqueued(), 2)
    if use_ids:
        running = next(iter(model._prefill._running))
        waiting = model._prefill.waiting["second"].scope
        assert running and waiting and running != waiting
        assert b"scope-" not in running and b"scope-" not in waiting
    await run("short", 2)
    assert submitted == ["first", "short"]
    assert model.prefill_metrics()["waiting_long_prefills"] == 1
    if hybrid:
        # Only an offer on our own rank can bypass the unrelated holder.
        match.return_value = {2: 9}
        await asyncio.wait_for(second, 2)
        match.assert_awaited_with([1] * 10, "scope-second")
        assert not first.done()
        assert model._prefill.active == 1
        assert model._prefill.active_tokens == model._prefill.pending == 10
        assert not model._prefill.waiting and not model._prefill.short_pending
    blocked.set()
    await asyncio.gather(first, second)
    assert submitted == ["first", "short", "second"]
    assert model.prefill_metrics()["pending_prefill_tokens"] == 0
    assert not model._active_request_ids


@asynccontextmanager
async def _occupy_long_slot(gate: PrefillAdmission) -> AsyncIterator[None]:
    async def hold():
        yield output(())

    busy = gate.submit("busy", 40000, hold)
    await anext(busy)
    try:
        yield
    finally:
        await busy.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("world,tp,pp", [(2, 1, 1), (3, 2, 1), (3, 1, 2)])
async def test_ordinary_xavier_warm_prefix_bypasses_busy_prefill(
    monkeypatch, prefill_model, stream, world, tp, pp
):
    from ..llm.vllm import core

    model = prefill_model
    model._xavier_config = {
        "block_tracker_uid": "b",
        "block_tracker_address": "host",
        "rank": 1,
    }
    from ..llm.vllm.prefill_cache import SnapshotPrefix
    from ..llm.xavier.block_tracker import BlockTracker

    model._xavier_config.update(
        world_size=world,
        rank_address="replica",
        cache_backend={"name": "lmcache"},
        gpu_cache_bytes=0,
    )
    directory = BlockTracker()
    matches = AsyncMock(side_effect=directory.match_snapshot_prefix)
    schema = AsyncMock(return_value=128)
    tracker = SimpleNamespace(match_snapshot_prefix=matches)
    transfer = SimpleNamespace(get_snapshot_block_size_v1=schema)

    async def actor_ref(address, uid):
        return tracker if address == "host" else transfer

    monkeypatch.setattr(core.xo, "actor_ref", actor_ref)
    gate = model._prefill = PrefillAdmission(PrefillPolicy(max_long=1))

    async def generate(prompt, params, request_id, **kwargs):
        if request_id == "repeat":
            assert gate.pending == 40000 + 1088
        else:
            assert gate.active_tokens == len(prompt["prompt_token_ids"])
        yield SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            num_cached_tokens=38912 if request_id == "repeat" else 0,
            finished=True,
            outputs=[
                SimpleNamespace(index=0, text="ok", token_ids=[4], finish_reason="stop")
            ],
        )

    model._engine = SimpleNamespace(
        generate=generate,
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="XavierConnector"),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp, pipeline_parallel_size=pp
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=True),
        ),
    )

    async def run(name, length, salt, **options):
        result = await model.async_generate(
            {"prompt_token_ids": [1] * length},
            {"stream": stream, "max_tokens": 8, "n": 1, "cache_salt": salt, **options},
            request_id=name,
        )
        if stream:
            chunks = [c async for c in result]
            assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
            result = chunks[-1]
        assert result["usage"]["prompt_tokens"] == length
        if name == "repeat":
            assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 38912

    await run("warm", 38912, "tenant")
    await run("unpublished", 40000, "tenant")
    hashes = SnapshotPrefix([1] * 38913, "tenant")._build(128)
    directory.register_snapshot_blocks(0, hashes, 1)
    await run("other", 40000, "other-tenant")
    await run("unsalted", 40000, None)
    await run("unsalted-repeat", 40000, None)
    async with _occupy_long_slot(gate):
        await asyncio.wait_for(run("repeat", 40000, "tenant"), 2)
        assert gate.active == 1 and not gate.waiting

        # The same warm prefix must pay for every token when scoring the prompt.
        scored = asyncio.create_task(run("scored", 40000, "tenant", prompt_logprobs=1))

        async def enqueued():
            while "scored" not in gate.waiting:
                if scored.done():
                    await scored
                    pytest.fail("Prompt scoring bypassed the long prefill queue")
                await asyncio.sleep(0.001)

        await asyncio.wait_for(enqueued(), 2)
        assert gate.waiting["scored"].cost == 40000
        assert gate.pending == 80000
    await asyncio.wait_for(scored, 2)
    assert not gate.pending
    directory.unregister_blocks(0, 1, hashes[:1])
    await run("evicted", 40000, "tenant")
    schema.assert_awaited_once()
    matches.reset_mock()
    model._engine.vllm_config.cache_config.enable_prefix_caching = False
    await run("disabled", 40000, "tenant")
    matches.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("salt", ["tenant", None])
async def test_engine_event_reprices_queued_request_and_eviction_restores_limit(
    monkeypatch, prefill_model, salt
):
    import sys

    monkeypatch.setitem(
        sys.modules,
        "vllm.config.kv_events",
        SimpleNamespace(KVEventsConfig=SimpleNamespace),
    )
    model = prefill_model
    gate = model._prefill = PrefillAdmission(PrefillPolicy(max_long=1, timeout_ms=1000))
    args = SimpleNamespace(kv_events_config=None, disable_log_stats=True)
    monkeypatch.setattr(model, "_is_vllm_v1", lambda: True)
    assert model._scheduler_stat_logger_options(args) == {}
    events = model._prefill_events
    assert events is not None

    async def generate(prompt, params, request_id, **kwargs):
        assert gate.active == 1 and gate.pending == 40000 + 64
        yield SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            num_cached_tokens=39936,
            finished=True,
            outputs=[
                SimpleNamespace(index=0, text="ok", token_ids=[4], finish_reason="stop")
            ],
        )

    model._engine = SimpleNamespace(
        generate=generate,
        engine_core=SimpleNamespace(
            call_utility_async=AsyncMock(
                return_value=[{"group_idx": 0, "block_size": 128}]
            )
        ),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True)
        ),
    )
    ids = list(range(40000))
    stored = dict(
        type="BlockStored",
        group_idx=0,
        medium="GPU",
        block_size=128,
        token_ids=ids[:39936],
        parent_block_hash=None,
        block_hashes=list(range(312)),
        extra_keys=[[salt]] + [None] * 311 if salt else None,
    )
    try:
        async with _occupy_long_slot(gate):
            waiting = asyncio.create_task(
                model.async_generate(
                    {"prompt_token_ids": ids},
                    {"max_tokens": 8, "n": 1, "cache_salt": salt},
                    request_id="warm",
                )
            )
            for _ in range(200):
                if gate.waiting or waiting.done():
                    break
                await asyncio.sleep(0.001)
            assert "warm" in gate.waiting
            events.blocks.apply(0, [stored])
            result = await asyncio.wait_for(waiting, 2)
            assert result["usage"]["prompt_tokens_details"]["cached_tokens"] == 39936
            assert await model._resident_prefill_tokens(ids, "other") == 0
            events.blocks.apply(
                1,
                [
                    dict(
                        type="BlockRemoved", group_idx=0, medium="GPU", block_hashes=[0]
                    )
                ],
            )
            assert await model._resident_prefill_tokens(ids, salt) == 0
        assert gate.pending == 0 and not gate.waiting
    finally:
        model._close_prefill_events()
    assert events._stop.is_set()
    assert not hasattr(model, "_prefill_events")


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_logprobs", [0, None])
async def test_cache_read_opt_out_skips_hybrid_probe(
    monkeypatch, prefill_model, prompt_logprobs
):
    from vllm.sampling_params import SamplingParams

    # Exercise the legacy prompt_logprobs guard and the native flag independently.
    if prompt_logprobs is None:
        monkeypatch.setattr(
            SamplingParams, "skip_reading_prefix_cache", True, raising=False
        )
    model = prefill_model
    model._prefill = PrefillAdmission(PrefillPolicy(max_long=1, timeout_ms=50))
    model._xavier_config = {"block_tracker_uid": "b", "rank": 1}
    model._resident_prefill_tokens = AsyncMock(return_value=38912)
    model._engine = SimpleNamespace(
        generate=Mock(side_effect=AssertionError("Uncached prompt bypassed the queue")),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="XavierHybridGPUConnector")
        ),
    )
    async with _occupy_long_slot(model._prefill):
        with pytest.raises(RequestQueueFullError, match="Long prefill queue timed out"):
            await model.async_generate(
                {"prompt_token_ids": [1] * 40000},
                {"max_tokens": 8, "n": 1, "prompt_logprobs": prompt_logprobs},
                request_id="uncached",
            )
    model._resident_prefill_tokens.assert_not_awaited()
    model._engine.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_prefill_timeout_does_not_stop_engine(monkeypatch, prefill_model, stream):
    from ..llm.vllm import utils

    # Older engines may lack a concrete EngineDeadError class.
    monkeypatch.setattr(utils, "VLLM_ENGINE_DEAD_ERRORS", (RuntimeError,))
    stop = Mock()
    monkeypatch.setattr(utils, "_stop_after_engine_death", stop)
    model = prefill_model
    model._engine = SimpleNamespace(generate=Mock())
    gate = model._prefill = PrefillAdmission(PrefillPolicy(max_long=1, timeout_ms=50))

    async with _occupy_long_slot(gate):
        with pytest.raises(RequestQueueFullError, match="Long prefill queue timed out"):
            result = await model.async_generate(
                {"prompt_token_ids": [1] * 40000},
                {"stream": stream, "max_tokens": 8, "n": 1},
                request_id="cold",
            )
            if stream:
                await anext(result)
        stop.assert_not_called()
        model._engine.generate.assert_not_called()
        assert not gate.waiting and gate.active == 1


@pytest.mark.asyncio
async def test_xavier_rank_salt_and_missing_signal(monkeypatch):
    from ..llm.vllm import core

    model = object.__new__(core.VLLMModel)
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="XavierHybridGPUConnector")
        )
    )
    model._xavier_config = {
        "block_tracker_uid": "b",
        "block_tracker_address": "host",
        "rank": 2,
    }
    match = AsyncMock(return_value={1: 40000, 2: 39000})
    monkeypatch.setattr(
        core.xo,
        "actor_ref",
        AsyncMock(return_value=SimpleNamespace(match_routing_prefixes=match)),
    )
    assert await model._resident_prefill_tokens([7], "scope") == 39000
    match.assert_awaited_once_with([7], "scope")
    match.side_effect = RuntimeError("lost")
    assert await model._resident_prefill_tokens([7], "scope") == 0
    gate = PrefillAdmission(PrefillPolicy())

    async def empty():
        yield output(())

    it = gate.submit("1", 40000, empty, 39000)
    await anext(it)
    assert not gate.active and gate.pending == 1000
    await it.aclose()


@pytest.mark.asyncio
async def test_cancelling_xavier_refresh_cancels_tracker_rpc(monkeypatch):
    from ..llm.vllm import core

    model = object.__new__(core.VLLMModel)
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="XavierHybridGPUConnector")
        )
    )
    model._xavier_config = {
        "block_tracker_uid": "b",
        "block_tracker_address": "host",
        "rank": 2,
    }
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def match(ids, salt):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(
        core.xo,
        "actor_ref",
        AsyncMock(return_value=SimpleNamespace(match_routing_prefixes=match)),
    )
    task = asyncio.create_task(model._resident_prefill_tokens([7], "scope"))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(stopped.wait(), 1)


def test_adaptive_chunks_only_with_native_support():
    from ..llm.vllm.prefill_config import configure_chunks

    class New:
        def __init__(
            self,
            long_prefill_token_threshold,
            long_prefill_token_threshold_adaptive=False,
        ):
            pass

    class Old:
        def __init__(self, long_prefill_token_threshold):
            pass

    defaults = {}
    configure_chunks(defaults, Old)
    assert not defaults
    configure_chunks(defaults, New)
    assert defaults == {
        "long_prefill_token_threshold": 2048,
        "long_prefill_token_threshold_adaptive": True,
    }
    for explicit in [
        {"enable_chunked_prefill": False},
        {"long_prefill_token_threshold": 0},
        {"long_prefill_token_threshold_adaptive": False},
    ]:
        settings = explicit.copy()
        configure_chunks(settings, New)
        assert settings == explicit
    config = {"long_prefill_token_threshold": 2048}
    configure_chunks(config, Old)
    assert len(config) == 1
    configure_chunks(config, New)
    assert config["long_prefill_token_threshold_adaptive"] is True
    config["long_prefill_token_threshold_adaptive"] = False
    configure_chunks(config, New)
    assert not config["long_prefill_token_threshold_adaptive"]


@pytest.mark.asyncio
async def test_batch_metrics_probe_skips_unsupported_replicas():
    sample = {"pending_prefill_tokens": 41000, "waiting_long_prefills": 1}
    supervisor, _ = _reservation_supervisor(
        SimpleNamespace(get_prefill_metrics=AsyncMock(return_value=sample)),
        SimpleNamespace(get_prefill_metrics=AsyncMock(side_effect=RuntimeError())),
        SimpleNamespace(),
    )
    assert await supervisor.get_model_prefill_metrics("demo") == [sample]
    assert await supervisor.get_model_prefill_metrics("missing") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit,replica,expected",
    [(None, None, None), (1, None, 1), (4, None, 3), (5, 3, 2)],
)
async def test_actor_prefill_capacity_and_combined_load(
    tmp_path, limit, replica, expected
):
    from ...core.model import ModelActor
    from ..llm.llm_family import match_llm
    from ..llm.vllm.core import VLLMChatModel

    model = VLLMChatModel(
        "demo-rep0",
        match_llm("glm-4.5", "fp8", 106, "FP8", "huggingface"),
        str(tmp_path),
        {},
    )
    actor = ModelActor(
        "supervisor",
        "worker",
        model,
        "demo-rep0",
        request_limits=limit,
        replica_admission={"concurrency_per_replica": replica} if replica else None,
    )
    assert model._prefill._actor_limit == expected
    actor._model_state = "ready"
    model._prefill.pending = 40960
    actor._routing_timings = SimpleNamespace(snapshot=lambda: (0.1, 0.2))
    for include in (False, True):
        load, metrics, timings = await actor.get_chat_prefill_load(
            include_timings=include
        )
        assert load == 0
        assert metrics["pending_prefill_tokens"] == 40960
        assert timings == ((0.1, 0.2) if include else None)


@pytest.mark.asyncio
async def test_request_limit_reserves_room_for_short_prompts():
    gate = PrefillAdmission(PrefillPolicy(max_long=2))
    gate.limit_capacity(2)

    async def slow():
        yield output(())

    first = gate.submit("long", 40000, slow)
    await anext(first)
    with pytest.raises(RequestQueueFullError, match="full"):
        await anext(gate.submit("overflow", 40000, slow))
    short = gate.submit("short", 512, generate)
    await anext(short)
    await short.aclose()
    await first.aclose()
    assert not gate.waiting and gate.active == gate.pending == 0


@pytest.mark.asyncio
async def test_abort_during_grant_cannot_submit_or_remove_reused_id():
    gate = PrefillAdmission(PrefillPolicy(max_long=1))
    submitted = []

    async def hold():
        yield output(())

    async def cancelled():
        submitted.append("aborted")
        yield output()

    first = gate.submit("first", 40000, hold)
    await anext(first)
    waiter = asyncio.create_task(anext(gate.submit("id", 40000, cancelled)))
    await asyncio.sleep(0)
    await first.aclose()
    assert gate.abort("id")
    replacement = gate.submit("id", 40000, generate)
    task = asyncio.create_task(anext(replacement))
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await asyncio.wait_for(task, 1)
    await replacement.aclose()
    assert not submitted and not gate.waiting and not gate.active and not gate.pending


def test_default_enabled_without_changing_disaggregated_launch(tmp_path):
    from ..llm.llm_family import match_llm
    from ..llm.vllm.core import VLLMChatModel

    family = match_llm("glm-4.5", "fp8", 106, "FP8", "huggingface")

    def launch(**options):
        return VLLMChatModel("test-glm-fp8", family, str(tmp_path), options)

    model = launch()
    assert model._prefill.policy.long_tokens == 16384
    assert model._prefill.max_long is None
    assert model.prefill_metrics()["pending_prefill_tokens"] == 0
    assert launch(prefill_admission=False)._prefill is None
    assert launch(prefill_admission="false")._prefill is None
    custom = launch(prefill_admission={"max_long": 3})
    assert custom._prefill.max_long == 3
    assert "prefill_admission" not in custom._model_config
    assert launch(_nixl_config={"role": "prefill"})._prefill is None
    assert launch(_xavier_cache_config={"role": "decode"})._prefill is None
    model.set_xavier_config({"role": "prefill"})
    assert model._prefill is None
    with pytest.raises(ValueError, match="ordinary replicas"):
        custom.set_xavier_config({"role": "decode"})


@pytest.mark.asyncio
async def test_keyless_long_prefill_routes_without_xavier_by_default():
    models = [
        SimpleNamespace(
            get_chat_prefill_load=AsyncMock(
                return_value=(0, {"pending_prefill_tokens": n}, None)
            ),
            reserve_chat_request=AsyncMock(return_value=True),
        )
        for n in (40000, 0)
    ]
    supervisor, info = _reservation_supervisor(*models)
    info.prefill_routing = True
    model, reserved = await supervisor.get_chat_model(
        "demo", None, "cold", {"prefix_hint": "group", "messages": []}
    )
    assert model is models[1] and reserved
    models[0].reserve_chat_request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefixes,pending,expected",
    [
        ("abcd", 40000, [1, 1, 1, 1]),
        ("aaaa", 40000, [1, 1, 1, 1]),
        ("aaaa", 4096, [0, 1, 0, 1]),
    ],
)
async def test_shared_probe_preserves_prefill_pressure(
    monkeypatch, prefixes, pending, expected
):
    monkeypatch.setattr("xinference.core.supervisor.XINFERENCE_PREFILL_ROUTING", True)
    models = [
        SimpleNamespace(
            get_chat_prefill_load=AsyncMock(
                return_value=(1, {"pending_prefill_tokens": n}, None)
            )
        )
        for n in (pending, 0)
    ]
    supervisor, info = _reservation_supervisor(*models)
    results = await asyncio.gather(
        *(
            supervisor._rank_chat_replicas(
                "demo", info, i % 2, {"messages": []}, prefix=prefix
            )
            for i, prefix in enumerate(prefixes)
        )
    )
    assert [ranked[0] for ranked, _ in results] == expected
    for model in models:
        model.get_chat_prefill_load.assert_awaited_once_with(include_timings=True)


@pytest.mark.asyncio
async def test_cached_routing_includes_pending_uncached_work(monkeypatch):
    monkeypatch.setattr("xinference.core.supervisor.XINFERENCE_PREFILL_ROUTING", True)
    models = [
        SimpleNamespace(
            get_chat_prefill_load=AsyncMock(
                return_value=(1, {"pending_prefill_tokens": pending}, (10, 0.1))
            ),
            get_chat_routing_tokens=AsyncMock(return_value=[1] * 1000),
        )
        for pending in (3000, 0)
    ]
    supervisor, info = _reservation_supervisor(*models)
    supervisor._block_tracker_mapping = {
        "demo": SimpleNamespace(match_routing_prefixes=AsyncMock(return_value={1: 900}))
    }
    request = {"messages": [], "config": {}}
    ranked, _ = await supervisor._rank_chat_replicas("demo", info, 0, request)
    assert ranked == [1, 0]
    # With incomplete pressure data retain the timing-only ranking for all.
    models[1].get_chat_prefill_load.return_value = (1, None, (10, 0.1))
    ranked, _ = await supervisor._rank_chat_replicas("demo", info, 0, request)
    assert ranked == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reselect,routing",
    [
        (None, None),
        (False, None),
        (None, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
async def test_xl_actor_lazy_binding_and_first_token(
    monkeypatch, tmp_path, reselect, routing
):
    import xoscar as xo

    from ...core.model import ModelActor
    from ..llm.llm_family import match_llm
    from ..llm.vllm.core import VLLMChatModel

    for key, value in (("RESELECT", reselect), ("ROUTING", routing)):
        name = "XINFERENCE_XL_PREFILL_" + key
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(int(value)))
    model = VLLMChatModel(
        "demo-rep0",
        match_llm("glm-4.5", "fp8", 106, "FP8", "huggingface"),
        str(tmp_path),
        {},
    )
    ModelActor("supervisor", "worker", model, "demo-rep0")
    gate = model._prefill
    client = gate._large_prefill
    assert bool(client) == (routing is not False)

    rpc = AsyncMock(return_value="grant")
    ref = AsyncMock(return_value=SimpleNamespace(large_prefill_event=rpc))
    monkeypatch.setattr(xo, "actor_ref", ref)

    for total, resident in ((512, 0), (524287, 0), (600000, 599700), (600000, 100000)):
        async with gate.admit("prompt", total, resident) as observe:
            observe(total, resident)
    ref.assert_not_awaited()
    if client is None:
        return
    assert (client.reselect is not None) == (reselect is not False)
    for cost in (524288, 589824):
        rpc.reset_mock()
        async with gate.admit("prompt", cost) as observe:
            await asyncio.sleep(0)
            assert rpc.await_args.args[2] == "start"
            observe(cost, 0, finished=False)
            await asyncio.gather(*client.tasks)
            assert gate.pending == gate.active == 0
            observe(cost, 0)
        calls = [call.args for call in rpc.await_args_list]
        assert {uid for uid, _, _ in calls} == {"demo-rep0"}
        assert len({ticket for _, ticket, _ in calls}) == 1
        assert [action for _, _, action in calls] == ["start", "finish"]
    ref.assert_awaited_once()


@pytest.mark.asyncio
async def test_xl_routing_timeout_never_blocks_local_admission(monkeypatch):
    from ..llm import large_prefill as xl

    monkeypatch.setattr(xl, "_RPC_SECONDS", 0.02)
    events = []

    async def notify(ticket, action):
        events.append(action)
        if action == "start":
            raise AttributeError("old supervisor")
        return "skip"

    pressure = EnginePressure(max_sequences=32, peak_kv_usage=0.2)
    gate = PrefillAdmission(PrefillPolicy(), lambda: pressure)
    client = gate._large_prefill = xl.LargePrefillClient(notify)
    assert gate.large_prefill_capacity() > 0
    async with gate.admit("giant", xl.XL_TOKENS):
        assert not gate.waiting and gate.active == 1
        assert gate.large_prefill_capacity() == 0
        assert gate.snapshot()["pending_prefill_tokens"] == xl.XL_TOKENS
        await asyncio.wait_for(asyncio.gather(*client.tasks), 1)
    assert events == ["start", "finish"]
    assert gate.xl_stats["started"] == 1
    assert gate.xl_stats["active"] == gate.xl_stats["first_outputs"] == 0
    assert gate.xl_stats["blocked_pending"] == 1
    assert gate.pending == gate.active == 0
    pressure = replace(pressure, waiting=1)
    assert gate.large_prefill_capacity() == 0
    assert gate.xl_stats["blocked_engine_queue"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["redirect", "local", "abort", "cancel", "hot", "reprice", "rpc", "late"]
)
async def test_one_prefill_submission_even_when_peer_slot_races_local_gate(
    outcome, monkeypatch
):
    from ...core.exceptions import PrefillRedirect
    from ...core.large_prefill import PrefillRoute
    from ...inference_diagnostics import ChatDiagnostics
    from ..llm.large_prefill import LargePrefillClient

    gate = PrefillAdmission(PrefillPolicy(max_long=1, timeout_ms=3000))
    peer = SimpleNamespace(release_chat_reservation=AsyncMock())
    submit = Mock(side_effect=generate)
    client = gate._large_prefill = LargePrefillClient(
        AsyncMock(return_value="skip"), AsyncMock(return_value=peer)
    )
    route = PrefillRoute(((0, 1), (1, 1)), "prefix", "reservation")
    async with gate.admit("first", 655360) as release:
        record = Mock(return_value=False)
        monkeypatch.setattr("xinference.model.llm.prefill.record_redirect", record)
        diagnostics = ChatDiagnostics("private-request", {"replica_index": "0"}, {})
        queued = gate.submit(
            "second", 32768, submit, route=route, diagnostics=diagnostics
        )
        task = asyncio.create_task(anext(queued))
        await asyncio.sleep(0)
        waiter = gate.waiting["second"]
        waiter.since -= 0.2
        if outcome == "rpc":
            client.reselect.side_effect = TimeoutError()
        client.offer_oldest("xl")
        if outcome == "late":
            gate.abort("second")
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            # Resolve the peer offer, then change the local state in the same turn.
            await asyncio.sleep(0)
            if outcome in ("local", "rpc"):
                release(655360, 0)
            elif outcome == "abort":
                assert gate.abort("second")
            elif outcome == "cancel":
                task.cancel()
            elif outcome in ("hot", "reprice"):
                gate._reprice(waiter, 32 if outcome == "hot" else 20000)
                if outcome == "reprice":
                    release(655360, 0)
            if outcome == "redirect":
                with pytest.raises(PrefillRedirect) as ex:
                    await task
                assert ex.value.model is peer
                assert ex.value.reservation_id.startswith("pr-")
            elif outcome in ("cancel", "abort"):
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
        await queued.aclose()
    await asyncio.gather(*client.tasks)
    stats = gate.xl_metrics()
    assert stats["xl_prefill_reselect_attempts"] == 1
    assert stats["xl_prefill_reselect_redirects"] == int(outcome == "redirect")
    assert stats["xl_prefill_reselect_timeouts"] == int(outcome == "rpc")
    assert stats["xl_prefill_reselect_rpc_seconds"] >= 0
    assert record.call_count == int(outcome == "redirect")
    assert stats["xl_prefill_redirect_log_dropped"] == int(outcome == "redirect")
    if outcome == "redirect":
        assert record.call_args.kwargs["xl_active_at_entry"] is True
        assert record.call_args.kwargs["admission_class"] == "long_cold"
        assert record.call_args.kwargs["inference_id"] == diagnostics.key
        assert "private-request" not in str(record.call_args)
    assert submit.call_count == int(outcome in ("local", "rpc", "hot", "reprice"))
    assert peer.release_chat_reservation.await_count == int(
        outcome not in ("rpc", "redirect")
    )
    assert not client.waiting and not gate.waiting
    assert gate.active == gate.pending == gate.short_pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("local_busy", [False, True])
async def test_prefill_transfer_preserves_deadline_and_cannot_redirect_again(
    local_busy,
):
    import time

    from ...core.large_prefill import PrefillRoute
    from ..llm.large_prefill import LargePrefillClient

    gate = PrefillAdmission(PrefillPolicy(max_long=1, timeout_ms=60000))
    client = gate._large_prefill = LargePrefillClient(
        AsyncMock(return_value="skip"), AsyncMock()
    )
    submit = Mock(side_effect=generate)
    async with gate.admit("busy", 32768):
        route = PrefillRoute(deadline=time.monotonic() + (0.04 if local_busy else -1))
        stream = gate.submit("moved", 32768 if local_busy else 100, submit, route=route)
        with pytest.raises(RequestQueueFullError, match="timed out"):
            await asyncio.wait_for(anext(stream), 0.5)
        assert not client.waiting and not gate.waiting
    submit.assert_not_called()
    assert (
        gate.xl_stats["target_admissions"] == gate.xl_stats["target_first_outputs"] == 0
    )
    assert gate.active == gate.pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "total,cached,kind",
    [
        (1024, 0, "short"),
        (32768, 32000, "long_hot"),
        (32768, 0, "long_cold"),
        (589824, 0, "xl"),
    ],
)
async def test_prefill_diagnostics_use_local_clocks_and_first_output_once(
    total, cached, kind
):
    import time

    from ...core.large_prefill import PrefillRoute
    from ...inference_diagnostics import ChatDiagnostics

    gate = PrefillAdmission(PrefillPolicy(timeout_ms=60000))
    sample = ChatDiagnostics("secret", {}, {})
    # The source already spent 50s. That time still counts for admission
    # but must not inflate the target's local wait or first-output latency.
    route = PrefillRoute(deadline=time.monotonic() + 10)
    async with gate.admit(
        "target", total, cached, route=route, diagnostics=sample
    ) as observe:
        observe(total, cached, finished=False)
        observe(total, cached)
    stats = gate.xl_metrics()
    assert (
        stats["xl_prefill_target_admissions"]
        == stats["xl_prefill_target_first_outputs"]
        == 1
    )
    assert stats["xl_prefill_first_outputs"] == int(kind == "xl")
    assert stats["xl_prefill_active"] == 0
    assert sample.fields["prefill_class"] == kind
    assert (
        0
        <= sample.fields["local_admission_ms"]
        <= sample.fields["local_first_output_ms"]
        < 10000
    )
    assert sample.fields["local_admission_ms"] == round(
        stats["xl_prefill_target_wait_seconds"] * 1000, 3
    )


@pytest.mark.asyncio
async def test_xl_terminal_without_tokens_releases_without_counting_first_output():
    from ...inference_diagnostics import ChatDiagnostics

    async def empty():
        yield SimpleNamespace(outputs=[], finished=True)

    gate = PrefillAdmission(PrefillPolicy())
    diagnostics = ChatDiagnostics("secret", {}, {})
    assert [
        item async for item in gate.submit("xl", 589824, empty, diagnostics=diagnostics)
    ]
    assert gate.xl_stats["started"] == 1
    assert gate.xl_stats["active"] == gate.xl_stats["first_outputs"] == 0
    assert "local_first_output_ms" not in diagnostics.fields


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial, final, kind, reported",
    [
        (None, 31000, "long_hot", True),
        (31000, 0, "long_cold", True),
        (31000, None, "long_hot", True),
        (None, -1, "long_cold", False),
    ],
)
async def test_final_cache_usage_corrects_class_only(initial, final, kind, reported):
    from ...inference_diagnostics import ChatDiagnostics

    async def generate():
        yield output(cached=initial)
        last = output(cached=final)
        last.finished = True
        yield last

    gate = PrefillAdmission(PrefillPolicy())
    ctx = ChatDiagnostics("secret", {}, {})
    stream = gate.submit("a", 32000, generate, diagnostics=ctx)
    await anext(stream)
    first = ctx.fields["local_first_output_ms"]
    await anext(stream)
    await stream.aclose()
    assert ctx.fields["admission_class"] == "long_cold"
    assert ctx.fields["prefill_class"] == kind
    assert ctx.fields["prefill_cache_reported"] is reported
    assert ctx.fields["local_first_output_ms"] == first
    assert gate.snapshot()["long_prefill_admissions"] == 1
