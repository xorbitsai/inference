# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Exercise the real Worker monitor, owner, watcher and engine process boundary."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import psutil
import pytest
import xoscar as xo
from xoscar.backends.router import Router

from ...model.llm.weight_cache import BorrowedWeightCache, WeightCachedModel
from .. import worker as worker_module
from ..model import ModelActor
from ..model_generation import ModelGenerationMixin, replace_model_generation
from ..weight_cache import start_owner, stop_owner
from ..worker import WorkerActor
from .test_control_session import (
    CONTROL_CONTEXT_KEY,
    LaunchCounterModel,
    command,
    counter_launch_args,
    make_launch_worker,
)
from .test_worker_handoff import runtime as runtime


class _Engine(WeightCachedModel):
    _weight_cache_engine = "sglang"

    def __init__(self, path):
        self.model_path = path
        self._model_config = {"tp_size": 1}
        self._init_weight_cache(self._model_config)

    def _weight_cache_unavailable_reason(self):
        return None

    def load(self):
        # Substitute only the upstream daemon CLI. The owner, subprocess
        # launcher, readiness check, borrowed cache and monitor are real.
        os.environ["PYTHONPATH"] = (
            self.model_path + os.pathsep + os.environ.get("PYTHONPATH", "")
        )
        self._prepare_weight_cache()
        path = Path(self.model_path)
        if (path / "cancel").exists() or (path / "fail-wait").exists():
            import subprocess
            import time

            self.child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(180)"]
            )
            (path / "child").write_text(str(self.child.pid))
            if (path / "cancel").exists():
                time.sleep(180)
        if (path / "fail-attach").exists():
            raise RuntimeError("Injected recovery failure")


class _VLLMEngine(WeightCachedModel):
    _weight_cache_engine = "vllm"
    _n_worker = 1

    def __init__(self, path):
        self.model_path = path
        self._model_config = dict(
            tensor_parallel_size=1,
            max_model_len=512,
            max_num_seqs=4,
            gpu_memory_utilization=0.25,
            kv_cache_memory_bytes=512 * 1024**2,
            enforce_eager=True,
        )
        self._init_weight_cache({"enable_weight_cache": True, **self._model_config})

    def load(self):
        from vllm import LLM, SamplingParams

        # The transport is a preload CLI option, not an LLM constructor option.
        transport = os.environ.get("XINFERENCE_TEST_WEIGHT_CACHE_BACKEND")
        if transport:
            self._model_config["weight_cache_backend"] = transport
        self._prepare_weight_cache()
        self._model_config.pop("weight_cache_backend", None)
        self.engine = LLM(model=self.model_path, **self._model_config)
        result = self.engine.generate(
            "The capital of France is", SamplingParams(temperature=0, max_tokens=8)
        )
        self.output = result[0].outputs[0].text
        assert self.output


class _SGLangEngine(WeightCachedModel):
    _weight_cache_engine = "sglang"
    _n_worker = 1

    def __init__(self, path):
        self.model_path = path
        self._model_config = dict(
            tp_size=1,
            context_length=512,
            max_total_tokens=1024,
            max_running_requests=4,
            mem_fraction_static=0.25,
            disable_cuda_graph=True,
            attention_backend="triton",
        )
        transport = os.environ.get("XINFERENCE_TEST_WEIGHT_CACHE_TRANSPORT")
        if transport:
            self._model_config["weight_cache_transport"] = transport
        self._init_weight_cache({"enable_weight_cache": True, **self._model_config})

    def load(self):
        import sglang

        self._prepare_weight_cache()
        self.engine = sglang.Runtime(
            model_path=self.model_path, host="127.0.0.1", **self._model_config
        )
        result = self.engine.generate(
            "The capital of France is", {"temperature": 0, "max_new_tokens": 8}
        )
        self.output = json.loads(result)["text"]
        assert self.output


class _ManagedModel(LaunchCounterModel):
    load = ModelActor.load

    def __init__(self, worker_address, model, **kwargs):
        super().__init__(worker_address, model, **kwargs)
        cls = {"vllm": _VLLMEngine, "sglang": _SGLangEngine}.get(
            model.scenario, _Engine
        )
        self._model = cls(model.model_path)
        self._replica_model_uid = kwargs["replica_model_uid"]
        self._lock = None

    async def wait_for_load(self):
        if (Path(self._model.model_path) / "fail-wait").exists():
            raise RuntimeError("Injected asynchronous startup failure")

    def identity(self):
        cache = self._model._weight_cache
        assert isinstance(cache, BorrowedWeightCache)
        cache.client_config()
        rank = (
            int(cache._ready_paths[0].read_text().splitlines()[0].removeprefix("pid="))
            if cache._ready_paths
            else psutil.Process(cache.process.pid).children()[0].pid
        )
        return (
            os.getpid(),
            cache.process.pid,
            rank,
            next(iter(cache._socket_paths.values())),
            getattr(self._model, "output", None),
        )

    async def stop(self):
        self._model._weight_cache.stop()


def _fake_daemon(path):
    path.mkdir()
    root = path
    for part in ("sglang", "srt", "weight_cache"):
        root = root / part
        root.mkdir()
        (root / "__init__.py").touch()
    (root / "daemon.py").write_text(
        """import os, socket, time
from pathlib import Path
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.bind(os.environ['SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE'].format(device_uuid='test'))
s.listen()
Path(os.environ['SGLANG_WEIGHT_CACHE_READY_TEMPLATE'].format(device_uuid='test')).write_text(str(os.getpid()))
time.sleep(180)
"""
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "cpu",
        "vllm",
        "sglang",
        "unavailable",
        "owner-exit",
        "owner-exit-delete",
        "failure",
        "cold-failure",
        "delete",
        "cancel",
        "cancel-owner-exit",
        "cancel-owner-unreported",
        "fail-wait",
    ],
)
async def test_owner_survives_one_recovery_then_exits(tmp_path, monkeypatch, scenario):
    real_gpu = scenario in {"vllm", "sglang"}
    if real_gpu:
        path = os.getenv("XINFERENCE_TEST_WEIGHT_CACHE_MODEL_PATH")
        if not path:
            pytest.skip("Set XINFERENCE_TEST_WEIGHT_CACHE_MODEL_PATH for a GPU restart")
        pytest.importorskip(scenario)
        if not pytest.importorskip("torch").cuda.is_available():
            pytest.skip("CUDA/ROCm GPU required")
    else:
        _fake_daemon(tmp_path / "model")
        if scenario == "owner-exit-delete":
            daemon = tmp_path / "model/sglang/srt/weight_cache/daemon.py"
            daemon.write_text(
                "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                + daemon.read_text()
            )
        path = str(tmp_path / "model")
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        worker, authority = make_launch_worker(pool, tmp_path, monkeypatch)
        monkeypatch.setattr(worker_module, "ModelActor", _ManagedModel)
        model = worker._download_model_files.return_value[0]
        model.scenario = scenario
        model._weight_cache_engine = scenario if real_gpu else "sglang"
        model.model_path = path
        uid = "counter-rep0"

        async def allocate(*args, **kwargs):
            worker._gpu_to_model_uids[0].add(uid)
            return {"CUDA_VISIBLE_DEVICES": "0"}, ["0"]

        worker._allocate_subpool_devices = AsyncMock(side_effect=allocate)
        if not real_gpu:
            monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda _: 1)
            monkeypatch.setattr(
                worker_module, "_poll_gpus_for_recover", lambda *_: (True, 1)
            )
        worker.release_devices = Mock(wraps=worker.release_devices)
        evicted = asyncio.Event()
        worker._supervisor_ref.mark_replica_dead = AsyncMock(
            side_effect=lambda _: evicted.set()
        )
        session = authority.owner
        await worker.install_controller_session(session.to_dict())
        context = {CONTROL_CONTEXT_KEY: command(session).to_dict()}
        if scenario.startswith("cancel") or scenario == "fail-wait":
            (
                Path(path) / ("cancel" if scenario.startswith("cancel") else scenario)
            ).touch()
            launch = asyncio.create_task(
                worker.launch_builtin_model(**counter_launch_args(), **context)
            )
            child_file = Path(path) / "child"

            async def wait_for_child():
                while not child_file.exists() or not child_file.read_text():
                    if launch.done():
                        await launch
                    await asyncio.sleep(0.05)
                return psutil.Process(int(child_file.read_text()))

            child = await asyncio.wait_for(wait_for_child(), 40)
            if scenario.startswith("cancel"):
                owner = worker._weight_cache_owners[uid]
                watcher = None
                if scenario.startswith("cancel-owner-"):
                    parent = psutil.Process(pool.sub_processes[owner.ref.address].pid)
                    watcher = next(
                        p
                        for p in parent.children()
                        if any(arg.endswith("weight_cache.py") for arg in p.cmdline())
                    )
                    rank = watcher.children()[0]
                    watcher.suspend()
                try:
                    if watcher is not None:
                        # The Worker already knows the exporter before load returns.
                        assert rank.pid in {
                            int(pid)
                            for pid in json.loads(
                                (owner.registry / "pids").read_bytes()
                            )
                        }
                        handle = pool.sub_processes[owner.ref.address]
                        if scenario == "cancel-owner-unreported":
                            # Delay the exit notification until after the Worker
                            # sees a dead owner still in the pool registry.
                            monitor = await pool.start_monitor()
                            monitor.cancel()
                            await asyncio.gather(monitor, return_exceptions=True)
                        parent.kill()
                        async with asyncio.timeout(15):
                            if scenario == "cancel-owner-unreported":
                                await handle.wait()
                                assert pool.sub_processes[owner.ref.address] is handle
                            else:
                                while owner.ref is not None:
                                    await asyncio.sleep(0.05)
                    await worker.cancel_launch_model(
                        uid, **{CONTROL_CONTEXT_KEY: command(session).to_dict()}
                    )
                    with pytest.raises((Exception, asyncio.CancelledError)):
                        await launch
                    if watcher is not None:
                        assert (
                            rank.is_running() and rank.status() != psutil.STATUS_ZOMBIE
                        )
                        assert uid in worker._gpu_to_model_uids[0]
                        assert owner.cleanup_pending
                        assert owner.registry.exists()
                finally:
                    if watcher is not None:
                        watcher.resume()
                if watcher is not None:
                    await _wait_for_cleanup(worker, uid)
                    assert not owner.registry.exists()
            else:
                await launch
                with pytest.raises(RuntimeError, match="asynchronous startup failure"):
                    await worker.wait_for_load(uid, **context)
            assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
            assert not worker._weight_cache_owners
            assert not pool.sub_processes
            assert uid not in worker._gpu_to_model_uids[0]
            assert uid not in worker._model_uid_to_model
            return
        await worker.launch_builtin_model(**counter_launch_args(), **context)
        await worker.wait_for_load(uid, **context)
        worker._model_uid_to_recover_count[uid] = 1
        first = worker._model_uid_to_model[uid]
        before = await first.identity()
        owner = worker._weight_cache_owners[uid]
        assert owner.ref.address not in worker._model_uid_to_subpool_addresses[uid]
        assert owner.directory not in json.dumps(worker._model_uid_to_launch_args[uid])
        original_directory = Path(owner.directory)
        if scenario in ("owner-exit", "owner-exit-delete"):

            async def unavailable():
                while owner.directory is not None:
                    await asyncio.sleep(0.05)

            watcher = psutil.Process(before[1])
            deleting = scenario == "owner-exit-delete"
            if deleting:
                rank = psutil.Process(before[2])
                # Keep the exporter alive through DELETE even on slow CI hosts.
                watcher.suspend()
            try:
                psutil.Process(pool.sub_processes[owner.ref.address].pid).kill()
                await asyncio.wait_for(unavailable(), 15)
                assert worker._model_uid_to_model[uid] is first
                assert not evicted.is_set()
                if deleting:
                    with pytest.raises(RuntimeError, match="cleanup"):
                        await worker.terminate_model(
                            uid, **{CONTROL_CONTEXT_KEY: command(session).to_dict()}
                        )
                    assert rank.status() != psutil.STATUS_ZOMBIE
                    assert uid in worker._gpu_to_model_uids[0]
                    assert owner.cleanup_pending
            finally:
                if deleting:
                    watcher.resume()
            if deleting:
                await _wait_for_cleanup(worker, uid, timeout=12)
                assert not rank.is_running() or rank.status() == psutil.STATUS_ZOMBIE
                assert uid not in worker._gpu_to_model_uids.get(0, ())
                assert not original_directory.exists()
                return
        elif scenario == "unavailable":
            rank = psutil.Process(before[2])
            rank.kill()
            rank.wait(timeout=5)
        elif scenario in ("failure", "cold-failure"):
            (Path(path) / "fail-attach").touch()
            if scenario == "cold-failure":
                (Path(path) / "config.json").write_text("{}")
        elif scenario == "delete":
            await worker.terminate_model(
                uid, **{CONTROL_CONTEXT_KEY: command(session).to_dict()}
            )
            assert not worker._weight_cache_owners
            assert not pool.sub_processes
            assert not Path(owner.directory).exists()
            assert not evicted.is_set()
            return
        children = psutil.Process(before[0]).children(recursive=True)
        psutil.Process(before[0]).kill()

        async def recovered():
            while (
                worker._model_uid_to_model.get(uid) in (None, first)
                or worker._model_uid_to_model_status[uid].model_state != "ready"
            ):
                if evicted.is_set():
                    pytest.fail("recovery evicted the replica")
                await asyncio.sleep(0.05)

        if scenario in ("failure", "cold-failure"):
            await asyncio.wait_for(evicted.wait(), 60)
            assert worker._allocate_subpool_devices.await_count == (
                2 if scenario == "cold-failure" else 1
            )
            assert not worker._weight_cache_owners
            assert not pool.sub_processes
            assert uid not in worker._model_uid_to_launch_args
            assert uid not in worker._model_uid_to_recover_count
            assert uid not in worker._gpu_to_model_uids[0]
            assert not Path(owner.directory).exists()
            return

        await asyncio.wait_for(recovered(), 240 if real_gpu else 60)
        after = await worker._model_uid_to_model[uid].identity()
        assert after[0] != before[0]
        assert all(
            not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
            for child in children
        )
        assert worker._model_uid_to_recover_count[uid] == 0
        if scenario in ("unavailable", "owner-exit"):
            assert after[1] != before[1]
            assert not original_directory.exists()
            assert worker._allocate_subpool_devices.await_count == 2
            owner = worker._weight_cache_owners[uid]
            worker.release_devices.reset_mock()
        else:
            assert after[1:] == before[1:]
            assert worker._weight_cache_owners[uid] is owner
            worker._allocate_subpool_devices.assert_awaited_once()
            worker.release_devices.assert_not_called()
        psutil.Process(after[0]).kill()
        await asyncio.wait_for(evicted.wait(), 90 if real_gpu else 30)
        assert not pool.sub_processes
        assert not worker._weight_cache_owners
        assert not Path(owner.directory).exists()
        worker.release_devices.assert_called_once_with(uid)
        for pid in set(before[1:3] + after[1:3]):
            assert (
                not psutil.pid_exists(pid)
                or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
            )
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
async def test_worker_handoff_preserves_weight_daemon(runtime, tmp_path, monkeypatch):
    pools, _, (old, new) = runtime
    model = await old.install_model()
    uid = "counter-rep0"
    source = pools[1]._actors[old.uid]
    model_path = tmp_path / "model"
    _fake_daemon(model_path)
    binding = await start_owner(source, uid, ["0"], {}, sys.executable)
    env = dict(os.environ, PYTHONPATH=str(model_path))
    info = await binding.ref.prepare(
        "sglang", str(model_path), {"tp_size": 1}, sys.executable, env
    )
    binding.directory = info["directory"]
    # An older target must refuse the transfer before disturbing the source.
    with monkeypatch.context() as patch:
        patch.setattr(type(source), "weight_cache_owner_protocol", lambda self: 0)
        with pytest.raises(ValueError, match="cannot adopt weight cache"):
            await new.replace_worker(old.address)
    assert await old.inspect_phase() == "active"
    assert (await model.add(1))[2] == old.address
    assert await binding.ref.available(binding.directory)
    assert await new.replace_worker(old.address)
    await asyncio.wait_for(pools[1].join(), 5)
    target = pools[2]._actors[new.uid]
    adopted = target._weight_cache_owners[uid]
    try:
        assert adopted.ref.address == binding.ref.address
        assert await adopted.ref.available(adopted.directory)
        result = await adopted.ref.borrow(adopted.directory, "sglang", str(model_path))
        assert result["pid"] == info["pid"]
        assert result["sockets"] == info["sockets"]
        (model_path / "config.json").write_text("{}")
        assert not await adopted.ref.available(adopted.directory)
        with pytest.raises(ValueError, match="retained weights"):
            await adopted.ref.borrow(adopted.directory, "sglang", str(model_path))
    finally:
        await stop_owner(target, uid, adopted)
    assert not Path(info["directory"]).exists()


def test_reset_retired_kv_requires_all_importers_to_exit(tmp_path):
    import fcntl

    from ...model.llm.vllm.kv_handoff import reset_retired_pool

    root = tmp_path / "kv"
    root.mkdir()
    (root / "0.ipc").touch()
    with (root / "1.ipc").open("w") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH)
        with pytest.raises(BlockingIOError):
            reset_retired_pool(root)
        assert (root / "0.ipc").exists()
    reset_retired_pool(root)
    assert not root.exists()


@pytest.mark.asyncio
async def test_stale_load_cleanup_leaves_replacement_registered():
    old, new = object(), object()
    worker = WorkerActor("supervisor", None, Mock(), [])
    worker._model_uid_to_model["u"] = new
    worker._model_uid_to_model_status["u"] = worker_module.ModelStatus(
        model_state="ready"
    )
    worker.terminate_model = AsyncMock()
    replacement = worker._launch_progressors["u"] = AsyncMock()
    await worker._clean_up_failed_launch("u", old, AsyncMock())
    worker.terminate_model.assert_not_awaited()
    assert worker._launch_progressors["u"] is replacement
    replacement.finish_launch.assert_not_awaited()
    assert worker.get_model("u") is new


@pytest.mark.asyncio
async def test_stale_upgrade_poll_cannot_update_recreated_replica():
    worker = WorkerActor("supervisor", None, Mock(), [])

    async def poll():
        worker._model_uid_to_model["u"] = object()
        worker._model_uid_to_launch_args["u"] = {"context_length": 512}
        return {"operation_id": "op", "status": "ready"}

    worker._model_uid_to_model["u"] = SimpleNamespace(get_reload_status=poll)
    worker._replace_model_generation = AsyncMock(return_value=True)
    worker._persist_launch_args = Mock()
    with pytest.raises(RuntimeError, match="terminated or recovered"):
        await worker.reload_model("u", {"context_length": 1024}, 30, operation_id="op")
    assert worker._model_uid_to_launch_args["u"] == {"context_length": 512}
    worker._persist_launch_args.assert_not_called()


@pytest.mark.asyncio
async def test_managed_candidate_does_not_change_serving_environment(monkeypatch):
    actor = ModelGenerationMixin()
    descriptor = {
        "directory": "/private/new",
        "pid": os.getpid(),
        "engine": "sglang",
        "config": {},
        "sockets": {},
        "ready": [],
        "memory_fraction": None,
    }
    actor._weight_owner = SimpleNamespace(
        prepare=AsyncMock(return_value=descriptor), discard=AsyncMock()
    )
    key = "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"
    monkeypatch.setenv(key, "original")
    snapshot = {
        "engine": "sglang",
        "model_path": "/model",
        "config": {},
        "cache": {"config": {}},
    }
    assert (
        await actor.create_generation_cache(snapshot, "/new/python", {}) == descriptor
    )
    actor._weight_owner.prepare.assert_awaited_once_with(
        "sglang", "/model", {}, "/new/python", {}
    )
    assert os.environ[key] == "original"
    await actor.discard_generation_cache(descriptor["directory"])
    actor._weight_owner.discard.assert_awaited_once_with(descriptor["directory"])


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["prepare", "publish", "lost_reply"])
async def test_interrupted_generation_keeps_matching_cache_and_config(
    monkeypatch, interruption
):
    from .. import model_generation as module

    entered, proceed = asyncio.Event(), asyncio.Event()

    async def pause():
        entered.set()
        await proceed.wait()

    async def prepare(*args):
        if interruption == "prepare":
            await pause()
        return {"directory": "new"}

    async def publish(*args):
        if interruption == "publish":
            await pause()
        if interruption == "lost_reply":
            anchor.get_reload_status.return_value = {
                "operation_id": "op",
                "status": "ready",
            }
            raise ConnectionError("lost reply")

    anchor = SimpleNamespace(
        get_reload_status=AsyncMock(return_value={}),
        model_generation_protocol=AsyncMock(return_value=1),
        begin_generation_reload=AsyncMock(),
        export_model_generation=AsyncMock(
            return_value={
                "generation_uid": b"source",
                "engine": "sglang",
                "engine_version": "1",
                "torch_version": "1",
                "python_executable": sys.executable,
                "env": {},
                "config": {},
                "cache": {"directory": "old"},
            }
        ),
        check_generation_capacity=AsyncMock(),
        create_generation_cache=prepare,
        commit_model_generation=publish,
        discard_generation_cache=AsyncMock(),
        fail_generation_reload=AsyncMock(),
    )
    owner = SimpleNamespace(
        directory="old",
        track=Mock(),
        reap=Mock(),
        reusable=AsyncMock(return_value=True),
    )
    worker = SimpleNamespace(
        _model_uid_to_model={"u": anchor},
        _model_uid_to_launch_args={"u": {}},
        _weight_cache_owners={"u": owner},
        _model_uid_to_subpool_addresses={},
        _main_pool=SimpleNamespace(sub_processes={"pool": None}),
        _supervisor_address="supervisor",
        address="worker",
        _append_sub_pool_protected=AsyncMock(return_value="pool"),
        _persist_launch_args=Mock(),
        _ensure_subpool_monitor=AsyncMock(),
    )
    monkeypatch.setattr(xo, "create_actor", AsyncMock(return_value=AsyncMock()))
    monkeypatch.setattr(
        module,
        "probe_environment",
        AsyncMock(return_value={"sglang": "2", "torch": "1"}),
    )
    patch = {"context_length": 2048}
    task = asyncio.create_task(
        replace_model_generation(worker, "u", patch, operation_id="op")
    )
    if interruption == "lost_reply":
        with pytest.raises(ConnectionError):
            await task
    else:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    if interruption == "prepare":
        anchor.discard_generation_cache.assert_awaited_once_with("new")
        assert owner.directory == "old"
        assert not worker._model_uid_to_launch_args["u"]
        worker._persist_launch_args.assert_not_called()
    else:
        anchor.discard_generation_cache.assert_not_awaited()
        assert owner.directory == "new"
        assert worker._model_uid_to_launch_args["u"] == patch
        worker._persist_launch_args.assert_called_once_with()


def _worker_with_owner(monkeypatch, uid, available=True):
    from ..weight_cache import WeightCacheBinding

    pool = SimpleNamespace(sub_processes={}, remove_sub_pool=AsyncMock())
    worker = WorkerActor("supervisor", None, pool, [0])
    worker.get_supervisor_ref = AsyncMock()
    worker._status_guard_ref = AsyncMock()
    worker._remove_persisted_launch_args = Mock()
    worker._model_uid_to_model[uid] = AsyncMock()
    worker._model_uid_to_addr[uid] = "dead"
    worker._model_uid_to_model_status[uid] = worker_module.ModelStatus(
        model_state="ready"
    )
    worker._model_uid_to_launch_args[uid] = {"model_uid": uid, "gpu_idx": [0]}
    worker._model_uid_to_recover_count[uid] = 1
    worker._model_uid_to_subpool_addresses[uid] = {"dead"}
    ref = SimpleNamespace(address="owner", available=AsyncMock(return_value=available))
    worker._weight_cache_owners[uid] = WeightCacheBinding(ref, ("0",), "/weights")
    worker.recover_model = AsyncMock()
    worker._evict_replica_from_supervisor = AsyncMock()
    monkeypatch.setattr(xo, "destroy_actor", AsyncMock())
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda _: 1)
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["warm", "cold", "delete-first"])
async def test_explicit_delete_during_recovery_prevents_restart(monkeypatch, scenario):
    worker = _worker_with_owner(monkeypatch, "u", available=scenario == "warm")
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda _: 0.45)
    monkeypatch.setattr(
        worker_module, "_kill_orphan_gpu_pids", AsyncMock(return_value=[])
    )
    poll = Mock(return_value=(True, 1))
    monkeypatch.setattr(worker_module, "_poll_gpus_for_recover", poll)
    paused, resume = asyncio.Event(), asyncio.Event()

    deleting = scenario == "delete-first"

    async def pause(uid, event):
        if not paused.is_set() and event["event_content"] == (
            "Terminate model" if deleting else "Recreate model"
        ):
            paused.set()
            await resume.wait()

    worker._event_collector_ref = SimpleNamespace(report_event=pause)
    delete, recover = worker.terminate_model("u"), worker.recover_sub_pool("dead")
    task = asyncio.create_task(delete if deleting else recover)
    try:
        await asyncio.wait_for(paused.wait(), 6)
        await (recover if deleting else delete)
    finally:
        resume.set()
        await task
    worker.recover_model.assert_not_awaited()
    worker._evict_replica_from_supervisor.assert_not_awaited()
    assert poll.call_count == (1 if scenario in ("warm", "cold") else 0)
    assert "u" not in worker._model_uid_to_recover_count
    assert "u" not in worker._weight_cache_owners


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc start ticks")
def test_native_rank_cleanup_uses_stable_start_ticks(monkeypatch):
    from ..weight_cache import WeightCacheBinding

    # The same rank survives a wall-clock correction. A reused PID must
    # still be left untouched even when its wall-clock start time matches.
    ticks = {21: 101, 22: 102}
    children = {
        pid: SimpleNamespace(
            pid=pid, is_running=lambda: True, create_time=Mock(return_value=5000)
        )
        for pid in ticks
    }
    ticks[20] = 100
    parent = SimpleNamespace(
        pid=20,
        returncode=None,
        is_running=lambda: True,
        children=lambda recursive: children.values(),
    )
    monkeypatch.setattr(psutil, "Process", {20: parent, **children}.__getitem__)

    def stat(path):
        pid = int(path.parent.name)
        return f"{pid} (server) worker) S {'0 '*18}{ticks[pid]} 0".encode()

    monkeypatch.setattr(Path, "read_bytes", stat)
    stop = Mock(return_value=True)
    monkeypatch.setattr(worker_module, "_stop_reload_children", stop)
    owner = WeightCacheBinding(None, ("0",))
    owner.track(parent, "pool")
    children[21].create_time.return_value += 3
    ticks[22] += 1
    owner.reap("pool")
    stop.assert_called_once_with([parent, children[21]], wait_for_exit=True)
    assert not owner.children


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["warm", "exhausted", "failed-attach", "delete", "owner-stop"]
)
async def test_unconfirmed_borrowers_keep_only_the_reservation(monkeypatch, scenario):
    import threading

    uid = "stuck-rep0"
    worker = _worker_with_owner(monkeypatch, uid)
    pool = worker._main_pool
    pool.sub_processes["owner"] = SimpleNamespace(pid=100, returncode=0)
    if scenario == "warm":
        from .test_control_session import setup_fence

        fence, authority = setup_fence()
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        await fence.install(authority.owner, 1)
    if scenario in ("exhausted", "owner-stop"):
        worker._model_uid_to_recover_count[uid] = 0
    worker._gpu_to_model_uids[0].add(uid)
    worker.release_devices = Mock(wraps=worker.release_devices)
    worker._release_virtual_env_usage = Mock()
    owner = worker._weight_cache_owners[uid]
    owner.children["dead"] = {}
    monkeypatch.setattr(worker_module, "_poll_gpus_for_recover", lambda *_: (True, 1))
    ready = threading.Event()
    if scenario == "failed-attach":
        ready.set()

    if scenario == "owner-stop":

        async def remove(address, **kwargs):
            if address == "owner" and not ready.is_set():
                raise RuntimeError("owner pool still alive")

        pool.remove_sub_pool.side_effect = remove

    def reap(addr):
        if scenario != "owner-stop" and not ready.is_set():
            raise RuntimeError("unconfirmed rank")
        owner.children.pop(addr, None)

    monkeypatch.setattr(owner, "reap", reap)

    async def fail_attach(_):
        ready.clear()
        owner.children["replacement"] = {}
        raise RuntimeError("attach failed")

    worker.recover_model = AsyncMock(side_effect=fail_attach)
    try:
        if scenario == "delete":
            with pytest.raises(RuntimeError):
                await worker.terminate_model(uid)
        else:
            if scenario == "warm":
                async with fence.command(command(authority.owner)):
                    await asyncio.wait_for(worker.recover_sub_pool("dead"), 5)
            else:
                await asyncio.wait_for(worker.recover_sub_pool("dead"), 5)
            worker._evict_replica_from_supervisor.assert_awaited_once_with(uid)
        if scenario != "failed-attach":
            worker.recover_model.assert_not_awaited()
        assert uid not in worker._model_uid_to_model
        assert uid not in worker._model_uid_to_addr
        assert uid not in worker._model_uid_to_launch_args
        assert uid not in worker._model_uid_to_recover_count
        worker._remove_persisted_launch_args.assert_called_once_with(uid)
        assert uid in worker._gpu_to_model_uids[0]
        worker.release_devices.assert_not_called()
        worker._release_virtual_env_usage.assert_not_called()
        assert worker._weight_cache_owners[uid] is owner
        assert owner.directory is None
        assert not worker._pending_control_faults
        if scenario == "delete":
            with pytest.raises(RuntimeError, match="cleanup"):
                await worker.terminate_model(uid)
            with pytest.raises(RuntimeError, match="cleanup"):
                await worker.launch_builtin_model(**counter_launch_args(uid))
        if scenario != "owner-stop":
            assert all(
                c.args[0] != "owner" for c in pool.remove_sub_pool.await_args_list
            )
        if scenario == "warm":
            from .test_control_session import session

            # A stuck rank cannot indefinitely hold the previous controller term.
            authority.owner = session(2)
            await fence.install(authority.owner, 0.5)
            assert uid in worker._gpu_to_model_uids[0]
    finally:
        ready.set()
    await _wait_for_cleanup(worker, uid)
    assert uid not in worker._weight_cache_owners
    assert uid not in worker._gpu_to_model_uids[0]
    worker.release_devices.assert_called_once_with(uid)
    worker._release_virtual_env_usage.assert_called_once_with(uid)
    pool.remove_sub_pool.assert_any_await("owner", force=True)


async def _wait_for_cleanup(worker, uid, timeout=6):
    async def completed():
        while uid in worker._weight_cache_owners:
            await asyncio.sleep(0.02)

    await asyncio.wait_for(completed(), timeout)


@pytest.mark.asyncio
async def test_worker_handoff_adopts_stuck_cleanup(runtime, monkeypatch):
    import threading

    from ..weight_cache import WeightCacheBinding, cleanup_weights

    pools, _, (old, new) = runtime
    healthy = await old.install_model()
    source = pools[1]._actors[old.uid]
    target = pools[2]._actors[new.uid]
    source._total_gpu_devices = target._total_gpu_devices = [0, 1]
    uid = "retiring-rep0"
    owner = await start_owner(source, uid, ["0"], {}, sys.executable)
    owner.children["stuck"] = {}
    source._gpu_to_model_uids[0].add(uid)
    ready = threading.Event()
    retried = asyncio.Event()
    loop = asyncio.get_running_loop()
    original = WeightCacheBinding.reap

    def reap(self, address):
        if address == "stuck" and not ready.is_set():
            if self is not owner:
                loop.call_soon_threadsafe(retried.set)
            raise RuntimeError("rank still alive")
        original(self, address)

    monkeypatch.setattr(WeightCacheBinding, "reap", reap)
    assert not await cleanup_weights(source, uid, owner)
    try:
        assert await new.replace_worker(old.address, timeout=4)
        await asyncio.wait_for(pools[1].join(), 5)
        assert (await healthy.add(1))[2] == new.address
        adopted = target._weight_cache_owners[uid]
        await asyncio.wait_for(retried.wait(), 4)
        assert adopted.cleanup_pending
        assert adopted.ref.address in pools[2].sub_processes
        assert uid in target._gpu_to_model_uids[0]
        assert target.allocate_devices("peer", 1) == [1]
        with pytest.raises(RuntimeError, match="exclusively"):
            await target.allocate_devices_with_gpu_idx("peer2", "LLM", [0])
    finally:
        ready.set()
    await _wait_for_cleanup(target, uid)
    assert uid not in target._gpu_to_model_uids.get(0, ())
    assert owner.ref.address not in pools[2].sub_processes
    assert target.allocate_devices("replacement", 1) == [0]


@pytest.mark.asyncio
async def test_missing_owner_pool_is_not_proof_of_exit(monkeypatch):
    from ..weight_cache import cleanup_weights

    uid = "retiring-rep0"
    worker = _worker_with_owner(monkeypatch, uid)
    owner = worker._weight_cache_owners[uid]
    pool = worker._main_pool
    worker._gpu_to_model_uids[0].add(uid)
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(60)"
    )
    pool.sub_processes["owner"] = process

    async def drop_handle(address, force):
        # Xoscar pops the address before waiting for the process. A future
        # pool may be at this address when cleanup retries.
        assert pool.sub_processes.pop(address) is process
        raise asyncio.TimeoutError

    pool.remove_sub_pool.side_effect = drop_handle
    try:
        assert not await cleanup_weights(worker, uid, owner)
        assert process.returncode is None
        assert uid in worker._gpu_to_model_uids[0]
        assert owner.ref is None
        replacement = pool.sub_processes["owner"] = object()
        await _wait_for_cleanup(worker, uid)
        await asyncio.wait_for(process.wait(), 2)
        assert pool.sub_processes["owner"] is replacement
        pool.remove_sub_pool.assert_awaited_once()
        assert uid not in worker._gpu_to_model_uids.get(0, ())
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@pytest.mark.asyncio
async def test_queued_launch_cannot_replace_pending_cleanup(monkeypatch):
    from contextlib import asynccontextmanager

    uid = "queued-rep0"
    worker = _worker_with_owner(monkeypatch, uid)
    worker._model_uid_to_model.pop(uid)
    owner = worker._weight_cache_owners.pop(uid)

    @asynccontextmanager
    async def delayed_admission():
        # A previous launch failed after the next request arrived.
        owner.cleanup_pending = True
        worker._weight_cache_owners[uid] = owner
        yield

    worker._download_artifact_cleanup_lock = delayed_admission()
    with pytest.raises(RuntimeError, match="cleanup"):
        await worker.launch_builtin_model(**counter_launch_args(uid))
    assert uid not in worker._model_uid_launching_guard
    assert worker._weight_cache_owners[uid] is owner


@pytest.mark.asyncio
async def test_cancelled_delete_finishes_weight_cleanup(monkeypatch):
    uid = "deleting-rep0"
    worker = _worker_with_owner(monkeypatch, uid)
    worker._gpu_to_model_uids[0].add(uid)
    pool = worker._main_pool
    pool.sub_processes["owner"] = SimpleNamespace(pid=100, returncode=0)
    entered, proceed = asyncio.Event(), asyncio.Event()

    async def remove(address, force):
        pool.sub_processes.pop(address)
        entered.set()
        await proceed.wait()

    pool.remove_sub_pool.side_effect = remove
    task = asyncio.create_task(worker.terminate_model(uid))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert uid not in worker._model_uid_to_model
    assert uid not in worker._weight_cache_owners
    assert uid not in worker._gpu_to_model_uids.get(0, ())
    worker._remove_persisted_launch_args.assert_called_once_with(uid)


@pytest.mark.asyncio
async def test_unpublished_importer_is_tracked_until_exit(monkeypatch):
    from ..model_generation import _remove_unpublished_generation_pool

    worker = _worker_with_owner(monkeypatch, "u")
    owner = worker._weight_cache_owners["u"]
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(60)"
    )
    worker._main_pool.sub_processes["candidate"] = process
    try:
        await _remove_unpublished_generation_pool(worker, "u", "candidate")
        assert process.pid in owner.children["candidate"]
        await asyncio.wait_for(process.wait(), 2)
        owner.reap("candidate")
        assert "candidate" not in owner.children
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


def test_watcher_lease_covers_interrupted_exporter_registration(tmp_path):
    import fcntl

    from ..weight_cache import WeightCacheBinding

    owner = WeightCacheBinding(None, ("0",), registry=tmp_path)
    with (tmp_path / "watchers").open("ab") as watcher:
        fcntl.flock(watcher, fcntl.LOCK_SH)
        (tmp_path / "pids.tmp").write_bytes(b"{")
        assert owner.exporters_alive()
    assert not owner.exporters_alive()
