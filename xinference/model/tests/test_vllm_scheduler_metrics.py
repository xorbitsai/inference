# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# CI: linux

"""vLLM scheduler queue gauges: stat logger, VLLMModel samples, actor export."""

import asyncio
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from packaging.version import Version

from ...core import model as model_module
from ...core.metrics import _VLLM_SCHEDULER_GAUGES
from ...core.model import ModelActor
from ..llm.vllm import core as vllm_core
from ..llm.vllm.core import VLLMModel
from ..vllm_load import VLLMSchedulerLoad


def _stats(**fields):
    return SimpleNamespace(**fields)


def test_scheduler_load_records_skipped_waiting_and_kv_cache():
    load = VLLMSchedulerLoad()
    load.record(
        _stats(
            num_waiting_reqs=3,
            num_skipped_waiting_reqs=2,
            num_running_reqs=7,
            kv_cache_usage=0.42,
        ),
        None,
    )
    assert (load.waiting, load.skipped_waiting, load.running) == (5, 2, 7)
    assert load.kv_cache_usage == pytest.approx(0.42)


def test_scheduler_load_accepts_older_field_names():
    load = VLLMSchedulerLoad()
    load.record(
        _stats(num_waiting_reqs=1, num_running_reqs=2, gpu_cache_usage=0.5), None
    )
    assert (load.waiting, load.skipped_waiting, load.running) == (1, 0, 2)
    assert load.kv_cache_usage == pytest.approx(0.5)
    # No usage field at all: unknown, not zero.
    load.record(_stats(num_waiting_reqs=0, num_running_reqs=0), None)
    assert load.kv_cache_usage is None


def test_scheduler_load_accepts_legacy_and_keyword_callbacks():
    # vLLM 0.10.x: record(scheduler_stats, iteration_stats, engine_idx).
    load = VLLMSchedulerLoad()
    load.record(_stats(num_waiting_reqs=2, num_running_reqs=1), None, 0)
    assert (load.waiting, load.running) == (2, 1)
    # Newer vLLM: mm_cache_stats and engine_idx as keywords.
    load.record(
        _stats(num_waiting_reqs=0, num_running_reqs=3),
        None,
        mm_cache_stats=None,
        engine_idx=1,
    )
    assert (load.waiting, load.running) == (0, 3)


def _vllm_model(v1: bool) -> VLLMModel:
    model = object.__new__(VLLMModel)
    model._is_vllm_v1 = lambda: v1  # type: ignore[method-assign]
    model._log_stats_future = None
    return model


@pytest.mark.asyncio
async def test_v1_flushes_stats_until_engine_stop(monkeypatch):
    envs = SimpleNamespace(VLLM_LOG_STATS_INTERVAL=0.01)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    model = _vllm_model(True)
    model.set_loop(asyncio.get_running_loop())
    model._loading_thread = model._check_health_task = None
    flushed = asyncio.Event()
    pending = [[1, 0, 0]]
    attempts = 0

    async def flush():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient logger failure")
        pending.clear()
        flushed.set()

    engine = SimpleNamespace(
        model_config=_stats(max_model_len=2048),
        log_stats=True,
        do_log_stats=flush,
        shutdown=Mock(),
    )
    model._engine = engine
    try:
        await asyncio.to_thread(model.wait_for_load)
        future = model._log_stats_future
        await asyncio.to_thread(model.wait_for_load)
        assert model._log_stats_future is future
        await asyncio.wait_for(flushed.wait(), timeout=2)
        assert not pending
        flushed.clear()
        pending.append([1, 1, 0])
        await asyncio.wait_for(flushed.wait(), timeout=2)
        assert not pending
    finally:
        await asyncio.to_thread(model._stop_engine)
    assert future.cancelled()
    assert model._log_stats_future is None
    engine.shutdown.assert_called_once()

    # Restart the same wrapper. Only the replacement may receive new ticks.
    replacement_flushed = asyncio.Event()
    model._engine = SimpleNamespace(
        model_config=engine.model_config,
        log_stats=True,
        do_log_stats=AsyncMock(side_effect=replacement_flushed.set),
        shutdown=Mock(),
    )
    previous_attempts = attempts
    try:
        await asyncio.to_thread(model.wait_for_load)
        await asyncio.wait_for(replacement_flushed.wait(), timeout=2)
        assert attempts == previous_attempts
    finally:
        await asyncio.to_thread(model._stop_engine)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "v1,enabled,has_hook",
    [(False, True, True), (True, False, True), (True, True, False)],
)
async def test_skip_periodic_stats_for_unsupported_engines(v1, enabled, has_hook):
    model = _vllm_model(v1)
    model.set_loop(asyncio.get_running_loop())
    model._engine = SimpleNamespace(log_stats=enabled)
    if has_hook:
        model._engine.do_log_stats = AsyncMock()
    model._start_stats_logging()
    assert model._log_stats_future is None


@pytest.mark.parametrize(
    "release,use_v1,disable_log_stats,enabled",
    [
        ("0.8.4", True, False, False),
        ("0.8.5", True, False, False),
        ("0.9.2", True, False, False),
        ("0.10.1", True, False, False),
        ("0.10.2", False, False, False),
        ("0.10.2", True, False, True),
        ("0.34.0", True, True, False),
        ("0.34.0", True, False, True),
    ],
)
def test_register_only_with_additive_vllm_v1_loggers(
    monkeypatch, release, use_v1, disable_log_stats, enabled
):
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", Version(release))
    model = _vllm_model(use_v1)
    engine_args = SimpleNamespace(disable_log_stats=disable_log_stats)
    options = model._scheduler_stat_logger_options(engine_args)
    if not enabled:
        assert options == {}
        assert model.scheduler_metrics() == []
        return

    (factory,) = options["stat_loggers"]
    first, second = factory(None, 0), factory(None, 1)
    assert isinstance(first, VLLMSchedulerLoad) and first is not second
    samples = model.scheduler_metrics()
    # Registered engine cores without a sample yet are listed as not fresh.
    assert [(s["engine_index"], s["fresh"]) for s in samples] == [
        (0, False),
        (1, False),
    ]


def test_new_engine_starts_fresh_generation(monkeypatch):
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", Version("0.10.2"))
    model = _vllm_model(True)
    engine_args = SimpleNamespace(disable_log_stats=False)
    (factory,) = model._scheduler_stat_logger_options(engine_args)["stat_loggers"]
    factory(None, 0).record(_stats(num_waiting_reqs=6, num_running_reqs=0), None)
    (before,) = model.scheduler_metrics()
    (factory,) = model._scheduler_stat_logger_options(engine_args)["stat_loggers"]
    assert model.scheduler_metrics() == []
    factory(None, 0)
    (after,) = model.scheduler_metrics()
    assert after["generation"] != before["generation"]
    assert (after["fresh"], after["waiting"]) == (False, 0)


def test_scheduler_metrics_marks_stale_samples(monkeypatch):
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", Version("0.10.2"))
    model = _vllm_model(True)
    engine_args = SimpleNamespace(disable_log_stats=False)
    (factory,) = model._scheduler_stat_logger_options(engine_args)["stat_loggers"]
    busy, idle = factory(None, 0), factory(None, 1)
    busy.record(
        _stats(num_waiting_reqs=4, num_running_reqs=9, kv_cache_usage=0.8), None
    )
    idle.record(_stats(num_waiting_reqs=0, num_running_reqs=0), None)
    idle.updated_at = time.monotonic() - vllm_core.SCHEDULER_SAMPLE_MAX_AGE - 1
    samples = model.scheduler_metrics()
    assert [s["engine_index"] for s in samples] == [0, 1]
    assert samples[0] == {
        "engine_index": 0,
        "generation": 1,
        "fresh": True,
        "waiting": 4,
        "skipped_waiting": 0,
        "running": 9,
        "kv_cache_usage": pytest.approx(0.8),
    }
    assert samples[1]["fresh"] is False


class _Recorder:
    def __init__(self):
        self.calls = []

    async def record_vllm_scheduler_gauges(self, uid, address, pid, labels, values):
        for field, collector in _VLLM_SCHEDULER_GAUGES.items():
            value = values.get(field)
            if value is not None:
                name = collector.name.removeprefix("xinference:")
                self.calls.append((name, "set", labels["engine_index"], value))


def _actor(samples, serve_count=0):
    actor = ModelActor.__new__(ModelActor)
    actor.__dict__.update(
        _model=SimpleNamespace(scheduler_metrics=lambda: samples),
        _model_state="ready",
        _serve_count=serve_count,
        _metrics_labels={"model_uid": "m", "replica_index": "0"},
        _replica_model_uid="m-rep0",
    )
    recorder = _Recorder()
    actor._worker_ref = recorder
    return actor, recorder


async def _run_once(actor, monkeypatch):
    monkeypatch.setattr(model_module, "SCHEDULER_METRICS_INTERVAL", 0)
    actor._scheduler_metrics_task = asyncio.create_task(
        actor._report_scheduler_metrics()
    )
    for _ in range(5):
        await asyncio.sleep(0)
    await actor._stop_scheduler_metrics()


def _sample(index, fresh, waiting=0, running=0, generation=1):
    return {
        "engine_index": index,
        "generation": generation,
        "fresh": fresh,
        "waiting": waiting,
        "skipped_waiting": 0,
        "running": running,
        "kv_cache_usage": 0.5,
    }


@pytest.mark.asyncio
async def test_actor_exports_fresh_samples_and_zeroes_on_stop(monkeypatch):
    actor, recorder = _actor([_sample(0, True, waiting=6, running=11)], serve_count=3)
    await _run_once(actor, monkeypatch)
    exported = {(n, v) for n, _, i, v in recorder.calls if i == "0"}
    assert ("vllm_num_requests_waiting", 6) in exported
    assert ("vllm_num_requests_running", 11) in exported
    assert ("vllm_kv_cache_usage_ratio", 0.5) in exported
    # The last write per gauge is the zero from stopping the replica.
    last = {}
    for name, _, _, value in recorder.calls:
        last[name] = value
    assert set(last.values()) == {0}


@pytest.mark.asyncio
async def test_actor_zeroes_stale_sample_only_when_idle(monkeypatch):
    actor, recorder = _actor([_sample(0, False, waiting=6, running=11)], serve_count=2)
    monkeypatch.setattr(model_module, "SCHEDULER_METRICS_INTERVAL", 0)
    task = asyncio.create_task(actor._report_scheduler_metrics())
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Busy with a stale sample (engine may be stuck in a step): keep last value.
    assert recorder.calls == []

    actor, recorder = _actor([_sample(0, False, waiting=6, running=11)], serve_count=0)
    task = asyncio.create_task(actor._report_scheduler_metrics())
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert recorder.calls and {v for *_, v in recorder.calls} == {0}


@pytest.mark.asyncio
async def test_stop_during_first_export_zeroes_published_series(monkeypatch):
    actor, recorder = _actor([_sample(0, True, waiting=6)], serve_count=1)
    first_write = asyncio.Event()
    release = asyncio.Event()

    async def blocking(*args):
        await recorder.record_vllm_scheduler_gauges(*args)
        if not first_write.is_set():
            first_write.set()
            await release.wait()

    actor._worker_ref = SimpleNamespace(record_vllm_scheduler_gauges=blocking)
    monkeypatch.setattr(model_module, "SCHEDULER_METRICS_INTERVAL", 0)
    actor._scheduler_metrics_task = asyncio.create_task(
        actor._report_scheduler_metrics()
    )
    await asyncio.wait_for(first_write.wait(), 5)
    # The first gauge batch lands before the exporter receives a response.
    await actor._stop_scheduler_metrics()
    assert ("vllm_num_requests_waiting", "0", 6) in [
        (n, i, v) for n, _, i, v in recorder.calls
    ]
    last = {}
    for name, _, _, value in recorder.calls:
        last[name] = value
    assert last["vllm_num_requests_waiting"] == 0


@pytest.mark.asyncio
async def test_idle_replacement_engine_clears_previous_series(monkeypatch):
    samples = [_sample(0, True, waiting=6, running=2, generation=1)]
    # Busy actor: a stale sample would normally keep its last value.
    actor, recorder = _actor(samples, serve_count=1)
    actor._model = SimpleNamespace(scheduler_metrics=lambda: list(samples))
    monkeypatch.setattr(model_module, "SCHEDULER_METRICS_INTERVAL", 0)
    task = asyncio.create_task(actor._report_scheduler_metrics())
    for _ in range(5):
        await asyncio.sleep(0)
    assert ("vllm_num_requests_waiting", 6) in [(n, v) for n, _, _, v in recorder.calls]

    # Same-instance reload: the replacement engine has no sample yet.
    samples[:] = [_sample(0, False, generation=2)]
    recorder.calls.clear()
    for _ in range(5):
        await asyncio.sleep(0)
    assert recorder.calls and {v for *_, v in recorder.calls} == {0}

    # Replacement engine with no registered logger at all: still cleared.
    actor._model = SimpleNamespace(scheduler_metrics=lambda: [])
    actor.__dict__["_scheduler_metrics_series"][0] = 1
    recorder.calls.clear()
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert recorder.calls and {v for *_, v in recorder.calls} == {0}
    assert actor.__dict__["_scheduler_metrics_series"] == {}


@pytest.mark.asyncio
async def test_discard_scheduler_snapshot_if_serving_generation_changes():
    actor, recorder = _actor([_sample(0, True, waiting=7)])
    fetch_started = asyncio.Event()
    finish_fetch = asyncio.Event()

    async def read_old():
        fetch_started.set()
        await finish_fetch.wait()
        return 1, [_sample(0, True, waiting=6)]

    async def read_new():
        return 1, [_sample(0, True, waiting=5)]

    actor._serving_generation = SimpleNamespace(get_scheduler_metrics=read_old)
    export = asyncio.create_task(actor._export_scheduler_metrics())
    await asyncio.wait_for(fetch_started.wait(), 3)
    actor._serving_generation = SimpleNamespace(get_scheduler_metrics=read_new)
    finish_fetch.set()
    await asyncio.wait_for(export, 3)
    assert not recorder.calls

    await actor._export_scheduler_metrics()
    assert ("vllm_num_requests_waiting", "set", "0", 5) in recorder.calls


@pytest.mark.asyncio
async def test_replacement_without_scheduler_rpc_clears_previous_series():
    actor, recorder = _actor([_sample(0, True, waiting=7)])
    await actor._export_scheduler_metrics()
    assert ("vllm_num_requests_waiting", "set", "0", 7) in recorder.calls

    actor._serving_generation = SimpleNamespace()
    recorder.calls.clear()
    await actor._export_scheduler_metrics()
    assert ("vllm_num_requests_waiting", "set", "0", 0) in recorder.calls
    assert not actor.__dict__["_scheduler_metrics_series"]


@pytest.mark.asyncio
async def test_replica_prefill_gauges_are_not_duplicated_per_engine(monkeypatch):
    actor, recorder = _actor([_sample(0, True), _sample(1, True)], serve_count=2)
    actor._model.prefill_metrics = lambda: {"pending_prefill_tokens": 40960}
    assert len(actor.get_scheduler_metrics()[1]) == 3
    assert len(actor.get_scheduler_metrics()[1]) == 3
    await _run_once(actor, monkeypatch)
    values = [
        (index, value)
        for name, _, index, value in recorder.calls
        if name == "vllm_pending_prefill_tokens"
    ]
    assert values[0] == ("replica", 40960)
    assert values[-1] == ("replica", 0)
    assert all(index == "replica" for index, _ in values)


def test_prefill_recovery_requires_complete_recent_unblocked_samples(recovery_clock):
    from ..llm.prefill import RECOVERY_SECONDS

    model = VLLMModel.__new__(VLLMModel)
    model._engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=2)
        )
    )
    one, two = VLLMSchedulerLoad(), VLLMSchedulerLoad()
    one.update(0, 1)
    one.kv_cache_usage = 0.2
    model._scheduler_stats = {0: one}
    assert model._prefill_pressure().peak_kv_usage is None
    model._scheduler_stats[1] = two
    two.update(0, 2)
    assert model._prefill_pressure().peak_kv_usage is None
    two.kv_cache_usage = 0.8
    load = model._prefill_pressure()
    assert load.peak_kv_usage == 0.8
    assert load.running == 3
    two.update(1, 2)
    assert model._prefill_pressure().peak_kv_usage is None
    two.update(0, 2)
    recovery_clock.now += RECOVERY_SECONDS + 1
    one.update(0, 1)
    assert model._prefill_pressure().peak_kv_usage is None
    assert model._prefill_pressure().kv_usage == 0.5


@pytest.mark.asyncio
async def test_prefill_recovery_metrics_export_once_per_replica(monkeypatch):
    from ...core.metrics import PREFILL_GAUGES
    from ..llm.prefill import EnginePressure, PrefillAdmission, PrefillPolicy

    actor, recorder = _actor([_sample(0, True), _sample(1, True)])
    gate = PrefillAdmission(PrefillPolicy(), lambda: EnginePressure(waiting=1))
    gate._window(time.monotonic())
    actor._model.prefill_metrics = gate.snapshot
    actor._model._prefill = gate
    monkeypatch.setattr(model_module.ModelActor, "is_vllm_backend", lambda _: True)
    assert set(gate.snapshot()) | set(gate.xl_metrics()) == set(PREFILL_GAUGES)
    async with gate.admit("xl", 589824) as observe:
        assert "xl_prefill_started" not in actor.get_prefill_metrics()
        await actor._export_scheduler_metrics()
        observe(589824, 0)
    assert ("vllm_xl_prefill_active", "set", "replica", 1) in recorder.calls
    recorder.calls.clear()
    await _run_once(actor, monkeypatch)
    values = [
        (index, value)
        for name, _, index, value in recorder.calls
        if name == "vllm_prefill_budget_backlog_cuts"
    ]
    assert values[0] == ("replica", 1)
    assert values[-1] == ("replica", 0)
    outputs = [
        (i, v)
        for name, _, i, v in recorder.calls
        if name == "vllm_xl_prefill_first_outputs"
    ]
    assert outputs[-1] == ("replica", 0)
    assert set(outputs[:-1]) == {("replica", 1)}
    assert all(index == "replica" for index, _ in values)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_prefill", [True, False])
async def test_replacement_preserves_public_actor_capacity_rejections(has_prefill):
    from ..llm.large_prefill import LargePrefillClient
    from ..llm.prefill import PrefillAdmission, PrefillPolicy

    actor, recorder = _actor([])
    actor._request_limits = 8
    gate = actor._model._prefill = PrefillAdmission(PrefillPolicy())
    gate._large_prefill = LargePrefillClient(AsyncMock())

    async def replacement():
        samples = [_sample(0, True), _sample(1, True)]
        if has_prefill:
            samples.append(
                {
                    "engine_index": -1,
                    "fresh": True,
                    "xl_prefill_blocked_actor": 0,
                    "xl_prefill_started": 2,
                }
            )
        return 0, samples

    actor._serving_generation = SimpleNamespace(get_scheduler_metrics=replacement)
    for _ in range(3):
        assert actor.get_large_prefill_capacity() == 0
    for _ in range(2):
        await actor._export_scheduler_metrics()
    assert [
        (index, value)
        for name, _, index, value in recorder.calls
        if name == "vllm_xl_prefill_blocked_actor"
    ] == [("replica", 3)] * 2
    if has_prefill:
        assert ("vllm_xl_prefill_started", "set", "replica", 2) in recorder.calls


@pytest.mark.asyncio
async def test_older_replacement_clears_missing_prefill_counters():
    actor, recorder = _actor([])
    actor._model.prefill_metrics = lambda: {"long_prefill_admissions": 5}
    await actor._export_scheduler_metrics()
    assert ("vllm_long_prefill_admissions", "set", "replica", 5) in recorder.calls

    async def older_snapshot():
        return 1, [{"engine_index": -1, "fresh": True, "pending_prefill_tokens": 123}]

    actor._serving_generation = SimpleNamespace(get_scheduler_metrics=older_snapshot)
    recorder.calls.clear()
    await actor._export_scheduler_metrics()
    assert ("vllm_long_prefill_admissions", "set", "replica", 0) in recorder.calls
    assert ("vllm_pending_prefill_tokens", "set", "replica", 123) in recorder.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_prefill_only_engine_starts_replica_metrics_reporter(
    monkeypatch, enabled
):
    from ..llm.prefill import PrefillMixin

    actor, recorder = _actor([])
    actor._model = PrefillMixin()
    actor._model._init_prefill({"prefill_admission": enabled})
    actor._request_limits = float("inf")
    actor.record_metrics = AsyncMock()
    actor._handle_pending_requests = AsyncMock()
    monkeypatch.setattr(model_module, "SCHEDULER_METRICS_INTERVAL", 0)
    async with actor._model._admit_prefill("running", 32000, "a"):
        await actor.__post_create__()
        try:
            if not enabled:
                assert "_scheduler_metrics_task" not in actor.__dict__
                return
            for _ in range(5):
                await asyncio.sleep(0)
            assert (
                "vllm_pending_prefill_tokens",
                "set",
                "replica",
                32000,
            ) in recorder.calls
        finally:
            await actor._stop_scheduler_metrics()
            await actor._handle_pending_requests_task
