# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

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
from ..replica_load import EngineLoad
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
    assert model.get_engine_load() == EngineLoad(running=1)
    assert await model.abort_request("request") == "DONE"
    assert model.get_engine_load() is None
    load.update(0, 0)
    assert model.get_engine_load() == EngineLoad()


@pytest.mark.asyncio
async def test_llama_cpp_owns_work_until_callback_returns():
    model = XllamaCppModel.__new__(XllamaCppModel)
    model._llm = object()
    model.enable_engine_load_reporting()
    finish = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as model._executor:
        task = model._submit_generation(lambda: finish.wait(10))
        try:
            assert model.get_engine_load() == EngineLoad(running=1)
        finally:
            finish.set()
        assert await asyncio.wrap_future(task)
    assert model.get_engine_load() == EngineLoad()


def test_trt_reports_pending_native_retirement():
    model = TRTLLMModel.__new__(TRTLLMModel)
    model._model_config = {}
    model._engine = object()
    model._requests = {}
    model.enable_engine_load_reporting()
    native = SimpleNamespace(finished=False)
    model._retiring_requests["cancelled"] = native
    assert model.get_engine_load() == EngineLoad(running=1)
    native.finished = True
    assert model.get_engine_load() == EngineLoad()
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
async def test_sglang_requires_both_native_counters():
    model = SGLANGModel.__new__(SGLANGModel)
    model._n_worker = 1
    model._model_config = {}
    model.enable_engine_load_reporting()
    samples = ["sglang:num_queue_reqs 2", "sglang:num_running_reqs 1"]

    async def metrics(_request):
        return web.Response(text="\n".join(samples) + "\n")

    app = web.Application()
    app.router.add_get("/metrics", metrics)
    async with TestServer(app) as server:
        model._engine = SimpleNamespace(url=str(server.make_url("/")).rstrip("/"))
        snapshot = await model.get_engine_load()
        assert snapshot is not None and snapshot.waiting == 2 and snapshot.running == 1
        samples.pop()
        assert await model.get_engine_load() is None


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
