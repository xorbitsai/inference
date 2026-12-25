# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Opt-in cross-version SGLang recovery with real weights, actors and native ranks.

Use two installed Python environments, both containing this Xinference revision.
Run pytest in the source environment and set XINFERENCE_TEST_GENERATION_SGLANG_PYTHON
to the target interpreter. XINFERENCE_TEST_WEIGHT_CACHE_MODEL_PATH must point
to a local Qwen2.5-0.5B-Instruct. GPU 0 needs room for both engines.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import AsyncMock

import psutil
import pytest
import xoscar as xo
from xoscar.backends.router import Router

from .. import worker as worker_module
from ..model import ModelActor
from ..worker import WorkerActor
from .test_control_session import counter_launch_args, make_launch_worker


class _Metrics(xo.StatelessActor):
    def record_metrics(self, *args):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["precommit", "anchor", "serving"])
async def test_sglang_crash_during_and_after_upgrade(tmp_path, monkeypatch, phase):
    path = os.getenv("XINFERENCE_TEST_WEIGHT_CACHE_MODEL_PATH")
    target = os.getenv("XINFERENCE_TEST_GENERATION_SGLANG_PYTHON")
    if not path or not target:
        pytest.skip("Requires local weights and two SGLang environments")
    pytest.importorskip("sglang")
    from ...model.llm import _ensure_model_metadata
    from ...model.llm.llm_family import match_llm
    from ...model.llm.sglang.core import SGLANGModel

    _ensure_model_metadata()
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    worker, _ = make_launch_worker(pool, tmp_path, monkeypatch)
    # Use the standard single-controller Worker. Only downloads, metrics and
    # Supervisor callbacks are stubbed. Never reap unrelated GPU processes.
    worker._control_fence = None
    worker._total_gpu_devices = [0]
    worker._supervisor_ref.mark_replica_dead = AsyncMock()
    monkeypatch.setattr(worker_module, "ModelActor", ModelActor)
    for name in ("_kill_orphan_gpu_pids", "_kill_gpu_orphans_by_ppid"):
        monkeypatch.setattr(worker_module, name, AsyncMock(return_value=[]))
    uid = "counter-rep0"
    options: Dict[str, Any] = dict(
        enable_weight_cache=True,
        context_length=512,
        tp_size=1,
        mem_fraction_static=0.25,
        max_total_tokens=1024,
        max_running_requests=4,
        disable_cuda_graph=True,
        attention_backend="triton",
    )
    transport = os.getenv("XINFERENCE_TEST_WEIGHT_CACHE_TRANSPORT")
    if transport:
        options["weight_cache_transport"] = transport

    async def download(**kwargs):
        family = match_llm("qwen2.5-instruct", "pytorch", "0_5", "none", "huggingface")
        config = {k: kwargs["model_kwargs"][k] for k in options}
        return SGLANGModel(uid, family, path, config), SimpleNamespace(cancelled=False)

    worker._download_model_files = download
    worker._allocate_subpool_devices = WorkerActor._allocate_subpool_devices.__get__(
        worker
    )

    def candidates():
        return worker._model_uid_to_subpool_addresses[uid] - {
            worker._model_uid_to_addr[uid]
        }

    async def request():
        result = await worker._model_uid_to_model[uid].generate(
            "The capital of France is", {"max_tokens": 5, "temperature": 0.0}
        )
        return json.loads(result)["choices"][0]["text"]

    async def wait_for(predicate):
        while not predicate():
            worker._supervisor_ref.mark_replica_dead.assert_not_awaited()
            await asyncio.sleep(0.2)

    async def recover(address, expected):
        original = worker._model_uid_to_model[uid]
        processes = [
            psutil.Process(pool.sub_processes[a].pid)
            for a in worker._model_uid_to_subpool_addresses[uid]
            if a in pool.sub_processes
        ]
        children = [child for p in processes for child in p.children(recursive=True)]
        psutil.Process(pool.sub_processes[address].pid).kill()
        await asyncio.wait_for(
            wait_for(
                lambda: worker._model_uid_to_model.get(uid) not in (None, original)
                and worker._model_uid_to_model_status[uid].model_state == "ready"
            ),
            360,
        )
        snapshot = await worker._model_uid_to_model[uid].export_model_generation({})
        assert snapshot["engine_version"] == expected["engine_version"]
        assert snapshot["python_executable"] == expected["python_executable"]
        assert (
            worker._model_uid_to_launch_args[uid]["model_python_executable"]
            == expected["python_executable"]
        )
        assert worker._model_uid_to_recover_count[uid] == 0
        assert len(pool.sub_processes) == 2
        assert all(
            not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
            for child in children
        )
        assert await request() == answer
        print(
            "Recovered",
            snapshot["engine_version"],
            snapshot["cache"]["pid"],
            flush=True,
        )
        return snapshot

    task = None
    try:
        await xo.create_actor(
            _Metrics, address=pool.external_address, uid=WorkerActor.default_uid()
        )
        args = dict(
            counter_launch_args(),
            model_name="qwen2.5-instruct",
            model_engine="SGLang",
            model_format="pytorch",
            quantization="none",
            model_size_in_billions="0_5",
            n_gpu=1,
            model_python_executable=sys.executable,
            model_path=path,
            **options,
        )
        await worker.launch_builtin_model(**args)
        await worker.wait_for_load(uid)
        worker._model_uid_to_recover_count[uid] = 1
        answer = await request()
        assert answer
        ref = worker._model_uid_to_model[uid]
        before = await ref.export_model_generation({})
        print("Starting", phase, "from", before["engine_version"], flush=True)
        task = asyncio.create_task(
            worker.reload_model(
                uid, {}, 180, python_executable=target, operation_id=phase
            )
        )
        public = worker._model_uid_to_addr[uid]
        deadline = asyncio.get_running_loop().time() + 360
        while not task.done():
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(2)
            assert await asyncio.wait_for(request(), 60) == answer
            if phase == "precommit" and candidates():
                assert not task.done()
                await recover(public, before)
                with pytest.raises(
                    (xo.errors.ServerClosed, ConnectionError, RuntimeError)
                ):
                    await task
                break
        else:
            assert await task is False
            assert phase != "precommit"
            after = await ref.export_model_generation({})
            assert after["engine_version"] != before["engine_version"]
            assert after["python_executable"] == target
            assert await request() == answer
            await asyncio.wait_for(
                wait_for(lambda: not Path(before["cache"]["directory"]).exists()),
                90,
            )
            address = public if phase == "anchor" else next(iter(candidates()))
            restored = await recover(address, after)
            assert restored["cache"]["pid"] == after["cache"]["pid"]
            assert restored["cache"]["sockets"] == after["cache"]["sockets"]
        await worker.terminate_model(uid)
        assert not worker._weight_cache_owners
        assert not pool.sub_processes
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if uid in worker._model_uid_to_model:
            await worker.terminate_model(uid)
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)
