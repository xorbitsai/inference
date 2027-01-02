# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from packaging.version import Version

from ...model.llm import SUPPORTED_ENGINES
from ...model.llm.llama_cpp.core import XllamaCppModel
from ...model.llm.mlx.core import MLXModel
from ...model.llm.sglang.core import SGLANGModel
from ...model.llm.transformers.core import PytorchModel
from ...model.llm.trt_llm.core import TRTLLMModel
from ...model.llm.vllm import core as vllm_core
from ...model.scheduler.batch import BatchScheduler
from ...model.utils import _clean_engine_param
from ..model import ModelActor
from ..replica_load import EngineLoad, RuntimeLoad
from ..supervisor import SupervisorActor
from ..worker import WorkerActor


@pytest.mark.parametrize(
    "engine", ["vLLM", "SGLang", "TRT-LLM", "Transformers", "llama.cpp", "MLX"]
)
def test_builtin_engines_publish_explicit_load_reporters(engine):
    supported = [
        adapter
        for adapter in SUPPORTED_ENGINES[engine]
        if vars(adapter).get("replica_autoscaling") == "native"
    ]
    assert supported
    for adapter in supported:
        assert callable(adapter.enable_engine_load_reporting)
        assert callable(adapter.get_engine_load)
        assert callable(adapter.runtime_load)
        assert _clean_engine_param({"llm_class": adapter}, "llm_class")[
            "replica_autoscaling"
        ]

    inherited = type("Inherited", (supported[-1],), {})
    assert "replica_autoscaling" not in _clean_engine_param(
        {"llm_class": inherited}, "llm_class"
    )


@pytest.mark.asyncio
async def test_vllm_abort_requires_new_scheduler_sample(monkeypatch):
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = model._nixl_config = None
    model._active_request_ids = {"request"}
    model.enable_engine_load_reporting()
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", Version("0.12"))
    monkeypatch.setattr(model, "_is_vllm_v1", lambda: True)
    args = SimpleNamespace(data_parallel_size=1, disable_log_stats=False)
    loggers = model._scheduler_stat_logger_options(args)["stat_loggers"]
    (logger_factory,) = loggers
    load = logger_factory(None)
    model._engine = SimpleNamespace(abort=lambda request_id: None)
    assert await model.get_engine_load() == EngineLoad(running=1)
    assert await model.abort_request("request") == "DONE"
    assert await model.get_engine_load() is None
    load.update(0, 0)
    assert await model.get_engine_load() == EngineLoad()


@pytest.mark.parametrize(
    "dp, disable_stats, error",
    [(2, False, "data_parallel_size=1"), (1, True, "scheduler statistics")],
)
def test_vllm_load_reporting_rejects_unavailable_scheduler_stats(
    dp, disable_stats, error
):
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = model._nixl_config = None
    model.enable_engine_load_reporting()
    with pytest.raises(ValueError, match=error):
        model._scheduler_stat_logger_options(
            SimpleNamespace(data_parallel_size=dp, disable_log_stats=disable_stats)
        )


def test_vllm_load_reporting_requires_version_0_12(monkeypatch):
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = model._nixl_config = None
    model.enable_engine_load_reporting()
    for name, contents in {
        "vllm": {"__version__": "0.11.0"},
        "vllm.engine.arg_utils": {"AsyncEngineArgs": object},
        "vllm.engine.async_llm_engine": {"AsyncLLMEngine": object},
        "vllm.lora.request": {"LoRARequest": object},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**contents))
    monkeypatch.setattr(vllm_core, "VLLM_VERSION", None)
    monkeypatch.setattr(vllm_core, "VLLM_INSTALLED", False)
    with pytest.raises(ValueError, match=r"vLLM V1 >= 0\.12"):
        model.load()


@pytest.mark.asyncio
async def test_vllm_stream_cleanup_keeps_legacy_abort_with_reporting_disabled():
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._active_request_ids = set()
    abort = AsyncMock()
    model._engine = SimpleNamespace(abort=abort)

    async def results():
        yield SimpleNamespace(finished=True)

    stream = model._track_engine_request("request", results())
    await anext(stream)
    await stream.aclose()
    abort.assert_awaited_once_with("request")
    assert not model._active_request_ids
    assert "_autoscaling_abort_at" not in vars(model)


@pytest.mark.asyncio
async def test_vllm_abort_failure_recovers_after_a_scheduler_idle_sample():
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = model._nixl_config = None
    model._active_request_ids = set()
    model.enable_engine_load_reporting()
    scheduler = model._scheduler_stat_logger(None)
    abort = AsyncMock(side_effect=[None, RuntimeError("abort failed"), None])
    barrier = AsyncMock(return_value=False)
    model._engine = SimpleNamespace(abort=abort, is_sleeping=barrier)

    async def close_stream(request_id):
        async def results():
            yield SimpleNamespace(finished=False)

        stream = model._track_engine_request(request_id, results())
        await anext(stream)
        await stream.aclose()

    scheduler.update(0, 1)
    await close_stream("success")
    assert await model.get_engine_load() == EngineLoad()
    await close_stream("failure")
    assert await model.get_engine_load() is None
    assert barrier.await_count == 1

    scheduler.update(0, 0)
    scheduler.update(0, 1)
    await close_stream("later-success")
    assert await model.get_engine_load() == EngineLoad()
    assert barrier.await_count == 2


@pytest.mark.asyncio
async def test_vllm_caller_cancellation_does_not_interrupt_engine_abort():
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = model._nixl_config = None
    model._active_request_ids = {"request"}
    model.enable_engine_load_reporting()
    model._scheduler_stat_logger(None).update(0, 1)
    started = asyncio.Event()
    finish = asyncio.Event()
    sent = asyncio.Event()

    async def abort(request_id):
        started.set()
        await finish.wait()
        sent.set()

    model._engine = SimpleNamespace(
        abort=abort, is_sleeping=AsyncMock(return_value=False)
    )
    task = asyncio.create_task(model.abort_request("request"))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    assert await model.get_engine_load() is None
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sent.is_set()
    assert await model.get_engine_load() == EngineLoad()


@pytest.mark.asyncio
async def test_llama_cpp_owns_work_until_callback_returns():
    model = XllamaCppModel.__new__(XllamaCppModel)
    model._llm = object()
    model.enable_engine_load_reporting()
    finish = threading.Event()
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def generate():
        loop.call_soon_threadsafe(started.set)
        return finish.wait(10)

    with ThreadPoolExecutor(max_workers=1) as model._executor:
        task = model._submit_generation(generate)
        try:
            await asyncio.wait_for(started.wait(), 5)
            assert model.get_engine_load() == EngineLoad(running=1)
            queued = model._submit_generation(lambda: None)
            load = model.get_engine_load()
            assert load is not None and (load.waiting, load.running) == (1, 1)
            assert model.runtime_load() == RuntimeLoad("llama_cpp_executor", 1, 1)
        finally:
            finish.set()
        assert await asyncio.wrap_future(task)
        await asyncio.wrap_future(queued)
    assert model.get_engine_load() == EngineLoad()


def test_llama_cpp_does_not_track_native_jobs_with_reporting_disabled():
    model = XllamaCppModel.__new__(XllamaCppModel)
    with ThreadPoolExecutor(max_workers=1) as model._executor:
        assert model._submit_generation(lambda: "done").result(1) == "done"
        assert getattr(model, "_native_jobs", None) is None
        assert model.runtime_load() is None


@pytest.mark.parametrize("check_load", [True, False])
def test_trt_reports_pending_native_retirement(check_load):
    model = TRTLLMModel.__new__(TRTLLMModel)
    model._model_config = {}
    model._engine = object()
    model._requests = {}
    model.enable_engine_load_reporting()
    native = SimpleNamespace(finished=False)
    model._retiring_requests["cancelled"] = native
    assert model.get_engine_load() == EngineLoad(running=1)
    assert model.runtime_load() == RuntimeLoad("trt_handles", owned=1)
    assert model._has_native_request("cancelled")
    native.finished = True
    assert model.runtime_load() == RuntimeLoad("trt_handles", owned=0)
    assert "cancelled" in model._retiring_requests
    if check_load:
        assert model.get_engine_load() == EngineLoad()
    else:
        assert not model._has_native_request("cancelled")
    assert not model._retiring_requests


def test_mlx_counts_batch_and_serial_native_work():
    model = MLXModel.__new__(MLXModel)
    model._batch_model = SimpleNamespace(
        _batch_generators={"sampler": {"active": {1, 2}}}
    )
    model._fallback_active = True
    assert model.get_engine_load() == EngineLoad(running=3)


@pytest.mark.asyncio
async def test_transformers_keeps_count_during_batch_step(monkeypatch):
    model = PytorchModel.__new__(PytorchModel)
    model._batch_scheduler = scheduler = BatchScheduler(model)

    async def step_requests(requests):
        assert model.get_engine_load() == EngineLoad(running=2)

    monkeypatch.setattr(scheduler, "_step_requests", step_requests)
    monkeypatch.setattr(scheduler, "_handle_request", lambda: [object(), object()])
    await scheduler.step()
    assert model.get_engine_load() == EngineLoad()


@pytest.mark.asyncio
async def test_transformers_backlog_age_resets_when_batch_consumes_queue(monkeypatch):
    now = 10.0
    monkeypatch.setattr(
        "xinference.model.scheduler.batch.time",
        SimpleNamespace(monotonic=lambda: now),
    )
    scheduler = BatchScheduler(SimpleNamespace(get_max_num_seqs=lambda: 1))
    monkeypatch.setattr(scheduler, "_step_requests", AsyncMock())
    await scheduler.add_request("first", None, "generate", {})
    now += 2
    await scheduler.add_request("second", None, "generate", {})
    await scheduler.step()
    assert scheduler.get_engine_load() == EngineLoad(waiting=1, backlog_seconds=2)
    await scheduler.step()
    assert scheduler.get_engine_load() == EngineLoad()
    now += 3
    await scheduler.add_request("third", None, "generate", {})
    assert scheduler.get_engine_load() == EngineLoad(waiting=1)


@pytest.mark.asyncio
async def test_exclusive_gpu_group_is_reserved_and_released_together():
    worker = WorkerActor.__new__(WorkerActor)
    worker._total_gpu_devices = [0, 1]
    worker._allow_multi_replica_per_gpu = True
    worker._gpu_to_model_uids = defaultdict(set)
    worker._user_specified_gpu_to_model_uids = defaultdict(set)
    worker.address = "test:1"

    assert await worker.allocate_devices_with_gpu_idx(
        "first", "LLM", [0, 1], require_exclusive=True
    ) == [0, 1]
    with pytest.raises(RuntimeError, match="reserved exclusively"):
        await worker.allocate_devices_with_gpu_idx("second", "LLM", [0, 1])
    with pytest.raises(RuntimeError, match="available devices"):
        worker.allocate_devices("second", 2)
    worker.release_devices("first")
    assert await worker.allocate_devices_with_gpu_idx("second", "LLM", [0, 1]) == [
        0,
        1,
    ]
    assert await worker.allocate_devices_with_gpu_idx("third", "LLM", [0, 1]) == [
        0,
        1,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("pp", [1, 2])
async def test_sglang_requires_both_native_counters(pp, tmp_path):
    model = SGLANGModel.__new__(SGLANGModel)
    model._n_worker = 1
    model._model_config = {"pp_size": pp, "enable_metrics": True}
    samples = []
    if pp > 1:
        with pytest.raises(ValueError, match="Xavier replica handoff"):
            model.enable_engine_load_reporting()
        model._reload_config = {}
        model.set_xavier_config(
            dict(
                native_scale_in=True,
                cpu_prefix_cache={"uid": "cache"},
                scale_in_path=str(tmp_path / "command"),
            )
        )
        samples.extend(
            [
                'sglang:num_queue_reqs{pp_rank="1",tp_rank="0"} 2',
                'sglang:num_running_reqs{pp_rank="1",tp_rank="0"} 1',
                'sglang:num_running_reqs{pp_rank="0",tp_rank="1"} 1',
            ]
        )
    model.enable_engine_load_reporting()
    labels = '{pp_rank="0",tp_rank="0"}' if pp > 1 else ""
    samples.extend(
        [f"sglang:num_queue_reqs{labels} 2", f"sglang:num_running_reqs{labels} 1"]
    )

    async def metrics(_request):
        return web.Response(text="\n".join(samples) + "\n")

    app = web.Application()
    app.router.add_get("/metrics", metrics)
    async with TestServer(app) as server:
        model._engine = SimpleNamespace(url=str(server.make_url("/")).rstrip("/"))
        runtime = await model.runtime_load()
        assert runtime is not None
        assert (runtime.waiting, runtime.running) == (2, 1)
        assert not hasattr(model, "_prefill_busy_until")
        snapshot = await model.get_engine_load()
        assert snapshot is not None and snapshot.waiting == 2 and snapshot.running == 1
        session = model._replica_load_session
        samples.pop()
        assert await model.runtime_load() is None
        assert await model.get_engine_load() is None
        assert model._replica_load_session is session
        await model.close_engine_load_reporting()
        assert session.closed
        assert await model.get_engine_load() is None


@pytest.mark.parametrize("reporting", [False, True])
def test_sglang_scheduler_metrics_are_opt_in(monkeypatch, reporting):
    model = SGLANGModel.__new__(SGLANGModel)
    model._n_worker = 1
    model._model_config = {"reasoning_content": False}
    model.model_family = SimpleNamespace(has_architecture=lambda _: False)
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace())
    monkeypatch.setattr(model, "_sanitize_model_config", dict)
    monkeypatch.setattr(
        model,
        "prepare_parse_reasoning_content",
        MagicMock(side_effect=RuntimeError("configured")),
    )
    if reporting:
        model.enable_engine_load_reporting()
    with pytest.raises(RuntimeError, match="configured"):
        model.load()
    assert model._model_config.get("enable_metrics") is (True if reporting else None)


@pytest.mark.asyncio
async def test_budgeted_placement_reserves_bytes_before_replica_load(monkeypatch):
    from .. import model_recommendation

    worker = WorkerActor.__new__(WorkerActor)
    worker._total_gpu_devices = [0, 1]
    worker._allow_multi_replica_per_gpu = True
    worker._gpu_to_model_uids = defaultdict(set)
    worker._user_specified_gpu_to_model_uids = defaultdict(set)
    worker._exclusive_gpu_to_model_uid = {}
    worker._replica_memory_lock = asyncio.Lock()
    worker._pending_replica_memory = {}
    worker.address = "test:1"
    monkeypatch.setattr(
        model_recommendation,
        "recommendation_memory_snapshot",
        lambda: {"gpu_available_mib": {"gpu-0": 5000, "gpu-1": 6000}},
    )

    async def place(model_uid):
        return await worker._allocate_replica_with_memory(
            model_uid, "LLM", 2, [0, 1], {}, False, 3000
        )

    outcomes = await asyncio.gather(
        place("first"), place("second"), return_exceptions=True
    )
    assert sum(isinstance(result, RuntimeError) for result in outcomes) == 1
    (winner,) = worker._pending_replica_memory
    worker.release_devices(winner)
    assert (await place("retry"))[1] == ["0", "1"]


@pytest.mark.asyncio
async def test_budgeted_cpu_placement_updates_opt_in_worker_memory_snapshot(
    monkeypatch,
):
    from ... import device_utils
    from .. import model_recommendation

    worker = WorkerActor("supervisor", None, SimpleNamespace(), [0])
    worker._get_allowed_gpu_devices = AsyncMock(return_value=None)
    monkeypatch.setattr(device_utils, "get_available_device", lambda: "cpu")
    monkeypatch.setattr(
        model_recommendation,
        "recommendation_memory_snapshot",
        lambda: {"gpu_available_mib": {"gpu-0": 10000}, "host_available_mib": 5000},
    )
    assert "memory" not in await worker.get_gpu_allocation_status()
    with pytest.raises(ValueError, match="resolved replica placement"):
        await worker._allocate_replica_with_memory(
            "unresolved", "LLM", 1, None, {}, False, 3000
        )
    _, devices = await worker._allocate_replica_with_memory(
        "cpu", "LLM", None, None, {}, False, 3000
    )
    assert devices == []
    with pytest.raises(RuntimeError, match="Insufficient available memory"):
        await worker._allocate_replica_with_memory(
            "second", "LLM", None, None, {}, False, 3000
        )
    snapshot = await worker.get_gpu_allocation_status(include_memory=True)
    assert snapshot["device"] == "cpu"
    assert snapshot["memory"] == {
        "gpu_available_mib": {"gpu-0": 10000},
        "host_available_mib": 2000,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [True, False])
async def test_vllm_can_drain_after_the_last_client_disconnects(terminal):
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._xavier_config = model._nixl_config = None
    model._active_request_ids = set()
    model.enable_engine_load_reporting()
    load = model._scheduler_stat_logger(None)
    load.update(0, int(not terminal))
    calls = []

    async def abort(request_id):
        calls.append(("abort", request_id))

    async def barrier():
        calls.append(("barrier", None))
        if calls.count(("barrier", None)) == 1:
            raise TimeoutError
        return False

    async def results():
        yield SimpleNamespace(finished=terminal)

    model._engine = SimpleNamespace(abort=abort, is_sleeping=barrier)
    stream = model._track_engine_request("request", results())
    await anext(stream)
    await stream.aclose()
    if not terminal:
        assert await model.get_engine_load() is None
    assert await model.get_engine_load() == EngineLoad()
    assert calls == (
        [] if terminal else [("abort", "request"), ("barrier", None), ("barrier", None)]
    )


def test_actor_injects_xavier_before_checking_reporter_compatibility(monkeypatch):
    class Engine:
        replica_autoscaling = "native"
        model_family = SimpleNamespace(to_description=lambda: {"model_type": "LLM"})

        def set_xavier_config(self, config):
            self.config = config

        def enable_engine_load_reporting(self):
            if self.config is not None:
                raise ValueError("ordinary replicas only")

        def get_engine_load(self):
            return EngineLoad()

    monkeypatch.setattr(ModelActor, "is_vllm_backend", lambda _: True)
    with pytest.raises(ValueError, match="ordinary replicas only"):
        ModelActor(
            "supervisor",
            "worker",
            Engine(),
            "test-rep0",
            xavier_config={"role": "prefill"},
            replica_admission={
                "concurrency_per_replica": 2,
                "queue_capacity": 4,
                "queue_timeout_ms": 1000,
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_state", ["_request_streams", "_native_stream_next"])
async def test_actor_cannot_drain_before_stream_ownership_is_released(stream_state):
    actor = ModelActor.__new__(ModelActor)
    actor._model = SimpleNamespace()
    actor._replica_model_uid = "test-rep0"
    actor._model_state = "ready"
    actor._replica_concurrency = 2
    actor._serve_count = 0
    actor._replica_idle_since = 0
    actor.__dict__[stream_state] = {"stream": object()}
    assert not await actor.begin_replica_drain(0)
    actor.__dict__[stream_state].clear()
    assert await actor.begin_replica_drain(0)


@pytest.mark.asyncio
async def test_automatic_placement_reserves_an_idle_group_and_restores_it_after_handoff():
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [0, 1, 2])
    worker._allow_multi_replica_per_gpu = True
    worker.allocate_devices("busy", 1)
    _, allocated = await worker._allocate_subpool_devices(
        "test", "LLM", n_gpu=2, require_exclusive_gpu=True
    )
    assert allocated == ["1", "2"]
    assert worker.allocate_devices("other", 1) == [0]

    # Handoff transfers allocation and launch records, not the in-process map.
    worker._exclusive_gpu_to_model_uid.clear()
    worker._model_uid_to_launch_args["test"] = {
        "model_type": "LLM",
        "_replica_autoscaling": {"allow_gpu_sharing": False},
    }
    with pytest.raises(RuntimeError, match="reserved exclusively"):
        await worker.allocate_devices_with_gpu_idx("intruder", "LLM", [1])
    worker.release_devices("test")
    assert await worker.allocate_devices_with_gpu_idx("next", "LLM", [1, 2]) == [1, 2]


@pytest.mark.asyncio
async def test_worker_drops_pending_memory_budget_when_replica_becomes_ready():
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [0, 1])
    uid = "test-rep0"
    worker._model_uid_to_model[uid] = SimpleNamespace(wait_for_load=AsyncMock())
    worker._pending_replica_memory[uid] = ([0, 1], 1234)
    worker._update_model_state = AsyncMock()
    await worker.wait_for_load(uid)
    assert uid not in worker._pending_replica_memory
    worker._update_model_state.assert_awaited_once_with(uid, "ready")


@pytest.mark.asyncio
@pytest.mark.parametrize("load_failed", [True, False])
async def test_worker_drops_pending_memory_budget_on_replica_teardown(load_failed):
    pool = SimpleNamespace(remove_sub_pool=AsyncMock(), sub_processes={})
    worker = WorkerActor("supervisor", None, pool, [0, 1])
    worker.address = "worker"
    worker.get_supervisor_ref = AsyncMock()
    worker._update_model_state = AsyncMock()
    worker._remove_persisted_launch_args = MagicMock()
    uid = "test-rep0"
    worker._model_uid_to_model[uid] = SimpleNamespace(
        wait_for_load=AsyncMock(side_effect=RuntimeError("load failed")),
        get_pool_addresses=AsyncMock(return_value=[]),
        stop=AsyncMock(),
    )
    worker._model_uid_to_addr[uid] = "model-pool"
    worker._pending_replica_memory[uid] = ([0, 1], 1234)
    if load_failed:
        with pytest.raises(RuntimeError, match="load failed"):
            await worker.wait_for_load(uid)
    else:
        await worker.terminate_model(uid)
    assert uid not in worker._pending_replica_memory
    assert uid not in worker._model_uid_to_model


def test_runtime_load_requires_recent_samples_from_all_managed_vllm_cores():
    model = vllm_core.VLLMModel.__new__(vllm_core.VLLMModel)
    model._engine = SimpleNamespace(
        engine_core=SimpleNamespace(engine_ranks_managed=[2, 3])
    )
    left = model._scheduler_stat_logger(None, 2)
    left.update(2, 3)
    left.kv_cache_usage = 0.25
    assert model.runtime_load() is None
    right = model._scheduler_stat_logger(None, 3)
    assert model.runtime_load() is None
    right.update(1, 4)
    load = model.runtime_load()
    assert load and (load.waiting, load.running, load.kv_usage) == (3, 7, None)
    right.kv_cache_usage = 0.75
    assert model.runtime_load().kv_usage == 0.5
    right.observed_at = time.monotonic() - 10
    assert model.runtime_load() is None
    right.observed_at = 0.0
    left.updated_at -= 10
    assert model.runtime_load() is None


@pytest.mark.asyncio
async def test_runtime_observations_without_autoscaling():
    sglang = SGLANGModel.__new__(SGLANGModel)
    sglang._model_config = {}
    sglang._engine = object()
    sglang._active_request_ids = {"a"}
    assert await sglang.runtime_load() == RuntimeLoad("sglang_handles", owned=1)
    assert "_replica_load_session" not in vars(sglang)

    trt = TRTLLMModel.__new__(TRTLLMModel)
    trt._engine = object()
    trt._requests = {"a": object()}
    trt._prompts = SimpleNamespace(pending={"b"})
    assert trt.runtime_load() == RuntimeLoad("trt_handles", owned=2)
    assert trt.get_engine_load() is None

    mlx = MLXModel.__new__(MLXModel)
    mlx._batch_model = SimpleNamespace(_batch_generators={0: {"active": [1, 2]}})
    assert mlx.runtime_load() == RuntimeLoad("mlx_batch", owned=2)
    transformers = PytorchModel.__new__(PytorchModel)
    transformers._batch_scheduler = None
    assert transformers.runtime_load() is None
    transformers._batch_scheduler = SimpleNamespace(
        get_engine_load=lambda: EngineLoad(waiting=2, running=3)
    )
    assert transformers.runtime_load() == RuntimeLoad("transformers_batch", 2, 3)


@pytest.mark.asyncio
async def test_runtime_snapshot_keeps_actor_and_native_work_separate():
    actor = ModelActor.__new__(ModelActor)
    actor._model_state = "ready"
    actor._metrics_labels = {"engine": "mock"}
    actor._serve_count = 2
    actor._request_limits = float("inf")
    actor._chat_reservations = {"pending", "preflight"}
    actor._chat_preflight_reservations = {"preflight"}
    actor._model = SimpleNamespace(
        runtime_load=lambda: RuntimeLoad("test", waiting=0, running=1),
        prefill_metrics=lambda: {
            "pending_prefill_tokens": 1024,
            "unrelated": 1,
            "prefill_tokens_per_second": float("nan"),
        },
    )
    row = await actor.get_runtime_load()
    assert row["in_flight"] == 3
    assert row["request_limit"] is None
    assert row["native"]["waiting"] == 0
    assert row["prefill"] == {"pending_prefill_tokens": 1024}
    for invalid in [
        RuntimeLoad("bad", owned=-1),
        RuntimeLoad("bad", kv_usage=float("nan")),
        None,
    ]:
        actor._model.runtime_load = AsyncMock(return_value=invalid)
        assert (await actor.get_runtime_load())["native"] is None
    actor._model.runtime_load = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await actor.get_runtime_load()
    actor._model.runtime_load = AsyncMock(side_effect=OSError)
    assert (await actor.get_runtime_load())["in_flight"] == 3
    actor._model = object()
    assert (await actor.get_runtime_load())["native"] is None
    actor._model_state = "reloading"
    assert await actor.get_runtime_load() is None


@pytest.mark.asyncio
async def test_runtime_snapshot_follows_serving_generation():
    actor = ModelActor.__new__(ModelActor)
    actor._model_state = "ready"
    actor._serve_count = 1
    actor._request_limits = 4
    actor._model = object()
    actor._kv_forwarded = {"new": {"req": None}}
    new = SimpleNamespace(
        get_runtime_load=AsyncMock(return_value={"in_flight": 1, "engine": "new"})
    )
    actor._serving_generation = new
    assert await actor.get_runtime_load() == {
        "engine": "new",
        "in_flight": 2,
        "request_limit": 4,
    }

    async def replace():
        actor._serving_generation = None
        return {"engine": "obsolete"}

    new.get_runtime_load = replace
    assert await actor.get_runtime_load() is None


@pytest.mark.asyncio
async def test_replica_load_opt_in_pd_partial_failure_and_replacement():
    from ...api.handlers.models import get_model_replicas

    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._model_uid_to_replica_info = {
        "m": SupervisorActor._build_replica_info(4)
    }
    supervisor._replica_instances = {}
    supervisor._pd_roles = {"m": {0: "prefill", 1: "decode", 2: "decode", 3: "decode"}}
    supervisor._replica_model_uid_to_worker = {f"m-rep{i}": object() for i in range(4)}
    statuses = [
        SimpleNamespace(
            replica_id=i,
            replica_model_uid=f"m-rep{i}",
            worker_address="worker",
            status="READY" if i < 3 else "LOADING",
            created_ts=1,
            error_message=None,
            replica_uid=None,
            gpu_idx=None,
        )
        for i in range(4)
    ]
    supervisor._status_guard_ref = SimpleNamespace(
        get_replica_statuses=AsyncMock(return_value=statuses)
    )
    supervisor._get_replica_runtime_info = AsyncMock(return_value={})

    async def get_model(uid, index, **kwargs):
        assert index < 3

        async def read():
            if index == 1:
                raise AttributeError("retained actor")
            if index == 2:
                supervisor._replica_instances[(uid, index)] = 1
            return {"in_flight": index}

        return SimpleNamespace(get_runtime_load=read)

    supervisor._get_replica_model = AsyncMock(side_effect=get_model)
    host = SimpleNamespace(_get_supervisor_ref=AsyncMock(return_value=supervisor))
    response = await get_model_replicas(host, "m")
    assert all("runtime_load" not in row for row in json.loads(response.body))
    supervisor._get_replica_model.assert_not_awaited()
    response = await get_model_replicas(host, "m", include_load=True)
    rows = json.loads(response.body)
    assert supervisor._get_replica_model.await_count == 3
    assert rows[0]["runtime_load"] == {"in_flight": 0, "role": "prefill"}
    assert [r["runtime_load"] for r in rows[1:]] == [None, None, None]

    # A later response can invalidate an earlier one while gathering the pool.
    finished = asyncio.Event()

    async def change_route(uid, index, **kwargs):
        async def read():
            if index == 0:
                finished.set()
            else:
                await finished.wait()
                supervisor._replica_model_uid_to_worker["m-rep0"] = object()
            return {"in_flight": index}

        return SimpleNamespace(get_runtime_load=read)

    supervisor._get_replica_model = AsyncMock(side_effect=change_route)
    snapshots = await supervisor._get_replica_runtime_load("m", [0, 1])
    assert snapshots == {1: {"in_flight": 1, "role": "decode"}}


@pytest.mark.parametrize("invalid", ["-1", "0.5", "NaN", "+Inf"])
def test_sglang_validates_counts_and_ignores_duplicate_ranks(invalid):
    values = (
        'sglang:num_running_reqs{tp_rank="0"} 2.0\n'
        'sglang:num_running_reqs{tp_rank="1"} 2.0\n'
        "sglang:num_grammar_queue_reqs 1\n"
        "sglang:num_queue_reqs "
    )
    parse = SGLANGModel._parse_scheduler_counts
    assert parse(values + "4\n") == (5, 2)
    assert parse(values + invalid + "\n") is None
