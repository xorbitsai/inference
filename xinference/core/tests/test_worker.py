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
import asyncio
import errno
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import venv
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple, Union
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
import xoscar as xo
from xoscar import MainActorPoolType, create_actor_pool, get_pool_config

from ...model.core import OnlineVirtualEnvRecipe, VirtualEnvSettings
from ...types import LoRA, PeftModelConfig
from .. import supervisor as supervisor_module
from .. import system_settings_store as system_settings_store_module
from .. import worker as worker_module
from ..exceptions import DrainReplicaChanged, ScaleInNotStarted
from ..status_guard import InstanceInfo, LaunchStatus, ReplicaStatus, StatusGuardActor
from ..supervisor import ReplicaInfo, SupervisorActor
from ..utils import merge_virtual_env_packages, parse_replica_model_uid
from ..worker import ModelStatus, WorkerActor, _inject_jina_v3_allocator_env
from .test_cache_removal import remove_test_cache


@pytest.mark.parametrize(
    "package, rust_extensions",
    [
        (
            "sglang @ git+https://github.com/sgl-project/sglang.git@"
            "2b71d22d6a0acd96b045d87c8e71de2c1cc9a4a7#subdirectory=python",
            "none",
        ),
        (
            "sglang @ https://github.com/sgl-project/sglang/archive/"
            "2b71d22d6a0acd96b045d87c8e71de2c1cc9a4a7.zip#subdirectory=python",
            "none",
        ),
        ("sglang>=0.5.6", "all"),
    ],
)
def test_sglang_source_build_environment_restores_env(
    monkeypatch, package, rust_extensions
):
    monkeypatch.setenv("SGLANG_BUILD_RUST_EXTS", "all")

    with worker_module._sglang_source_build_environment([package]):
        assert os.environ["SGLANG_BUILD_RUST_EXTS"] == rust_extensions

    assert os.environ["SGLANG_BUILD_RUST_EXTS"] == "all"


@pytest.mark.parametrize("editable_style", ["path", "finder"])
def test_model_virtualenv_loads_parent_editable_install(
    tmp_path, monkeypatch, editable_style
):
    import sysconfig

    import xoscar.virtualenv

    env_path = tmp_path / "model-env"
    venv.EnvBuilder(with_pip=False).create(env_path)
    python = env_path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    child_site = Path(
        subprocess.check_output(
            [
                str(python),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    parent_site = tmp_path / "parent's site packages"
    parent_site.mkdir()
    source = tmp_path / "editable source"
    source.mkdir()
    (source / "editable_model.py").write_text("value = 'editable'\n")
    (parent_site / "parent_package.py").write_text("value = 'parent'\n")
    (parent_site / "shadowed_package.py").write_text("value = 'parent'\n")
    (child_site / "shadowed_package.py").write_text("value = 'child'\n")
    if editable_style == "path":
        (parent_site / "editable.pth").write_text(str(source) + "\n")
    else:
        # PEP 660 setuptools installs register a meta-path finder from a .pth.
        (parent_site / "editable_finder.py").write_text(
            "import importlib.util, sys\n"
            "class Finder:\n"
            "    @classmethod\n"
            "    def find_spec(cls, fullname, path=None, target=None):\n"
            "        if fullname == 'editable_model':\n"
            "            return importlib.util.spec_from_file_location(\n"
            f"                fullname, {str(source / 'editable_model.py')!r})\n"
            "def install():\n"
            "    if Finder not in sys.meta_path:\n"
            "        sys.meta_path.append(Finder)\n"
        )
        (parent_site / "editable.pth").write_text(
            "import editable_finder; editable_finder.install()\n"
        )

    # Also exercise migration of a model environment created by older workers.
    pth_file = child_site / "_xinference_parent.pth"
    pth_file.write_text(str(parent_site) + "\n")
    manager = SimpleNamespace(
        create_env=lambda **kwargs: None,
        get_lib_path=lambda: str(child_site),
    )
    monkeypatch.setattr(
        xoscar.virtualenv, "get_virtual_env_manager", lambda *args: manager
    )
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(parent_site)})
    for _ in range(2):
        assert (
            WorkerActor._create_virtual_env_manager(True, "uv", str(env_path))
            is manager
        )

    # A fresh interpreter, without PYTHONPATH, must import the editable package
    # while retaining precedence for packages installed in the child venv.
    output = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "import json, sys, editable_model, parent_package, shadowed_package; "
            "print(json.dumps([editable_model.value, parent_package.value, "
            f"shadowed_package.value, sys.path.count({str(parent_site)!r})]))",
        ],
        text=True,
    )
    assert json.loads(output) == ["editable", "parent", "child", 1]


@pytest.mark.asyncio
async def test_worker_node_metadata_returns_only_software_version():
    metadata = await WorkerActor.get_node_metadata(None)  # type: ignore[arg-type]

    assert metadata == {"software_version": worker_module.__version__}


class MockWorkerActor(WorkerActor):
    def __init__(
        self,
        supervisor_address: str,
        main_pool: MainActorPoolType,
        cuda_devices: List[int],
        supervisor_endpoint: Optional[str] = None,
    ):
        super().__init__(
            supervisor_address=supervisor_address,
            supervisor_endpoint=supervisor_endpoint,
            main_pool=main_pool,
            gpu_devices=cuda_devices,
        )

    async def __post_create__(self):
        pass

    async def __pre_destroy__(self):
        pass

    def get_gpu_to_model_uid(self):
        return self._gpu_to_model_uids

    def get_user_specified_gpu_to_model_uids(self):
        return self._user_specified_gpu_to_model_uids

    def set_allow_multi_replica_per_gpu(self, allow: bool):
        self._allow_multi_replica_per_gpu = allow

    def get_launch_semaphore_value(self):
        return self._launch_semaphore._value

    def get_launch_active_count(self):
        return self._launch_active

    def get_launch_waiting_count(self):
        return self._launch_waiting

    async def is_model_vllm_backend(self, model_uid):
        if model_uid.startswith("embedding") or model_uid.startswith("rerank"):
            return False
        if model_uid.startswith("normal_"):
            return False
        if model_uid.startswith("vllm_"):
            return True
        for _dev, model_uids in self._gpu_to_model_uids.items():
            if model_uid in model_uids:
                return True
        return False

    async def launch_builtin_model(
        self,
        model_uid: str,
        model_name: str,
        model_size_in_billions: Optional[int],
        model_format: Optional[str],
        quantization: Optional[str],
        model_engine: Optional[str] = None,
        model_type: str = "LLM",
        n_gpu: Optional[Union[int, str]] = None,
        n_worker: Optional[int] = 1,
        shard: Optional[int] = 0,
        gpu_idx: Optional[Union[int, List[int]]] = None,
        **kwargs,
    ):
        subpool_address, devices = await self._create_subpool(
            model_uid,
            model_type,
            n_gpu=n_gpu,
            gpu_idx=gpu_idx,  # type: ignore
        )
        self._model_uid_to_model[model_uid] = DummyActorRef(subpool_address)
        self._model_uid_to_model_spec[model_uid] = {
            "model_uid": model_uid,
            "model_name": model_name,
            "model_type": model_type,
            "model_engine": model_engine,
        }
        self._model_uid_to_launch_args[model_uid] = {
            "model_uid": model_uid,
            "model_name": model_name,
            "model_size_in_billions": model_size_in_billions,
            "model_format": model_format,
            "quantization": quantization,
            "model_engine": model_engine,
            "model_type": model_type,
            "n_gpu": n_gpu,
            "n_worker": n_worker,
            "shard": shard,
            **kwargs,
        }
        self._model_uid_to_addr[model_uid] = subpool_address
        self._model_uid_to_model_status[model_uid] = ModelStatus(model_state="loading")

    async def terminate_model(self, model_uid: str, is_model_die: bool = False):
        self.release_devices(model_uid)

        sub_pool_addr = self._model_uid_to_addr[model_uid]
        await self._main_pool.remove_sub_pool(sub_pool_addr)
        self._model_uid_to_model.pop(model_uid, None)
        self._model_uid_to_model_spec.pop(model_uid, None)
        self._model_uid_to_launch_args.pop(model_uid, None)
        del self._model_uid_to_addr[model_uid]

    # --- test helpers for failed-launch cleanup ---
    def set_model_ref_for_test(self, model_uid: str, model_ref):
        self._model_uid_to_model[model_uid] = model_ref

    def get_launch_state_presence_for_test(self, model_uid: str):
        return {
            "model": model_uid in self._model_uid_to_model,
            "model_spec": model_uid in self._model_uid_to_model_spec,
            "launch_args": model_uid in self._model_uid_to_launch_args,
            "addr": model_uid in self._model_uid_to_addr,
            "model_status": model_uid in self._model_uid_to_model_status,
        }

    def set_status_guard_ref_for_test(self, ref):
        self._status_guard_ref = ref

    # --- test helpers for report_status GPU attribution ---
    def set_supervisor_ref_for_test(self, ref):
        with self._supervisor_ref_lock:
            self._supervisor_ref = ref
            self._registered = True
            self._supervisor_ref_generation += 1

    def set_gpu_attribution_tables_for_test(
        self, pid, subpool, total_devices, subpool_addresses=None
    ):
        self._model_uid_to_pid = dict(pid)
        self._model_uid_to_subpool_pids = {k: set(v) for k, v in subpool.items()}
        self._model_uid_to_subpool_addresses = {
            k: set(v) for k, v in (subpool_addresses or {}).items()
        }
        self._total_gpu_devices = list(total_devices)

    def set_subpool_process_pid_for_test(self, address, pid):
        self._main_pool.sub_processes[address] = SimpleNamespace(pid=pid)

    def remove_subpool_process_for_test(self, address):
        self._main_pool.sub_processes.pop(address, None)


@pytest.mark.asyncio
async def test_resolve_download_hub_uses_worker_local_model_src(monkeypatch):
    monkeypatch.setenv("XINFERENCE_MODEL_SRC", "modelscope")

    assert await WorkerActor.resolve_download_hub(None, None) == "modelscope"


@pytest.mark.asyncio
async def test_video_host_preflight_precedes_virtualenv_creation(monkeypatch):
    from ...model.video.engine import MLXVideoEngineModel
    from ...model.video.engine_family import VIDEO_ENGINES

    class _Worker:
        def __init__(self):
            self.address = "127.0.0.1:0"
            self._supervisor_address = "127.0.0.1:1"
            self._event_collector_ref = None
            self._model_uid_to_model = {}
            self._model_uid_launching_guard = {}
            self._launch_semaphore = asyncio.Semaphore(1)
            self._launch_waiting = 0
            self._launch_active = 0
            self.venv_created = False

        async def get_supervisor_ref(self, add_worker=False):
            return object()

        def _check_model_is_valid(self, model_name, model_format):
            pass

        def get_model_launch_status(self, model_uid):
            return None

        def _create_virtual_env_manager(self, *_args, **_kwargs):
            self.venv_created = True
            pytest.fail("virtualenv creation must not run before host preflight")

    worker = _Worker()
    monkeypatch.setattr(
        MLXVideoEngineModel,
        "check_host",
        classmethod(lambda cls: (False, "requires Apple Silicon")),
    )
    # Linux and Windows intentionally omit MLX from their live engine matrix.
    # Register the exact tuple under test so this ordering regression exercises
    # the hard host preflight consistently on every CI platform.
    monkeypatch.setitem(
        VIDEO_ENGINES["Wan2.1-1.3B"],
        "MLX",
        [
            {
                "model_name": "Wan2.1-1.3B",
                "model_format": "mlx",
                "quantization": "none",
                "video_class": MLXVideoEngineModel,
            }
        ],
    )

    with pytest.raises(ValueError, match="requires Apple Silicon"):
        await WorkerActor.launch_builtin_model.__wrapped__(
            worker,
            model_uid="wan-mlx-0",
            model_name="Wan2.1-1.3B",
            model_size_in_billions=None,
            model_format="mlx",
            quantization="none",
            model_engine="MLX",
            model_type="video",
            n_gpu=None,
            enable_virtual_env=True,
            download_hub="huggingface",
        )

    assert worker.venv_created is False


class MockWorkerActorRealTerminate(MockWorkerActor):
    """Variant that keeps the real ``WorkerActor.terminate_model`` so tests
    cover the actual cleanup path instead of the simplified override above."""

    terminate_model = WorkerActor.terminate_model


@pytest_asyncio.fixture
async def setup_pool():
    pool = await create_actor_pool(
        "test://127.0.0.1:0",
        n_process=0,
    )
    async with pool:
        yield pool


@pytest.mark.asyncio
async def test_allocate_cuda_devices(setup_pool):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[i for i in range(8)],
    )

    devices = await worker.allocate_devices(model_uid="mock_model_1", n_gpu=1)
    assert devices == [0]

    devices = await worker.allocate_devices(model_uid="mock_model_2", n_gpu=4)
    assert devices == [1, 2, 3, 4]

    devices = await worker.allocate_devices(model_uid="mock_model_3", n_gpu=3)
    assert devices == [5, 6, 7]

    devices = await worker.allocate_devices(model_uid="mock_model_4", n_gpu=5)
    assert devices == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "devices,existing,specified,n_gpu,allowed,expected",
    [
        ([0, 1], {0: {"a", "b"}}, {}, 2, None, [0, 1]),
        ([0, 1], {}, {}, 2, None, [0, 1]),
        ([0, 1], {0: {"a"}, 1: {"b"}}, {}, 2, None, [0, 1]),
        ([0, 1], {0: {"a", "b"}}, {}, 1, None, [1]),
        ([0, 1], {0: {"a"}}, {1: {("b", "LLM")}}, 1, None, [1]),
        ([1, 0], {}, {}, 1, None, [0]),
        ([0, 1, 2], {0: {"a"}}, {}, 2, [0, 2], [0, 2]),
        ([0, 1], {}, {}, 0, None, []),
        ([], {}, {}, 0, None, []),
    ],
    ids=[
        "uneven-load",
        "idle-control",
        "even-load-control",
        "single-gpu-control",
        "running-model-tie-control",
        "device-index-tie-control",
        "allowed-devices-control",
        "zero-gpu-control",
        "no-devices-control",
    ],
)
@pytest.mark.asyncio
async def test_allocate_devices_least_loaded(
    devices, existing, specified, n_gpu, allowed, expected
):
    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=devices)
    worker._allow_multi_replica_per_gpu = True
    worker._gpu_to_model_uids.update(existing)
    worker._user_specified_gpu_to_model_uids.update(specified)

    assert worker.allocate_devices("new", n_gpu, allowed) == expected
    assert (
        sorted(dev for dev, uids in worker._gpu_to_model_uids.items() if "new" in uids)
        == expected
    )
    worker.release_devices("new")
    assert dict(worker._gpu_to_model_uids) == existing
    assert dict(worker._user_specified_gpu_to_model_uids) == specified


@pytest.mark.parametrize(
    "devices,allowed", [([0, 1], None), ([0, 1, 2], [0, 2]), ([], None)]
)
@pytest.mark.asyncio
async def test_allocate_devices_exceeds_available(devices, allowed):
    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=devices)
    worker._allow_multi_replica_per_gpu = True
    with pytest.raises(
        RuntimeError, match="^Requested GPUs exceed the number of available devices$"
    ):
        worker.allocate_devices(
            "new", len(devices) + 1 if allowed is None else 3, allowed
        )
    assert not worker._gpu_to_model_uids


@pytest.mark.asyncio
async def test_terminate_model_flag(setup_pool):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[i for i in range(8)],
    )

    await worker.launch_builtin_model(
        "model_model_1", "mock_model_name", None, None, None, n_gpu=1
    )

    await worker.launch_builtin_model(
        "model_model_2", "mock_model_name", None, None, None, n_gpu=4
    )

    devices = await worker.allocate_devices(model_uid="model_model_3", n_gpu=3)
    assert devices == [5, 6, 7]
    await worker.release_devices(model_uid="model_model_3")

    await worker.launch_builtin_model(
        "model_model_3", "mock_model_name", None, None, None, n_gpu=3
    )

    with pytest.raises(KeyError):
        await worker.terminate_model("model_model_4")

    pool_config = (await get_pool_config(addr)).as_dict()
    assert len(pool_config["pools"]) == 4  # A main pool and 3 sub pools.

    await worker.terminate_model("model_model_2")
    pool_config = (await get_pool_config(addr)).as_dict()
    assert len(pool_config["pools"]) == 3  # A main pool and 2 sub pools.

    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    for dev in devices:
        assert "model_model_3" in gpu_to_model_id[dev]
    await worker.terminate_model("model_model_3")

    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    for dev in devices:
        assert dev not in gpu_to_model_id


class _FailingLoadModelRef:
    """Model ref whose engine loads asynchronously and fails, mirroring a
    vLLM EngineCore init crash that only surfaces in wait_for_load."""

    async def wait_for_load(self):
        raise RuntimeError("EngineCore init failed")


@pytest.mark.asyncio
async def test_wait_for_load_failure_cleans_up_worker_state(setup_pool):
    """A launch that fails after launch_builtin_model registered the model_uid
    (e.g. the vLLM engine crashes during async load, surfacing in
    wait_for_load) must roll back the worker state, otherwise relaunching the
    same model_uid hits `assert model_uid not in self._model_uid_to_model`
    until the whole service is restarted."""
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[0],
    )

    model_uid = "async_load_model-0"
    await worker.launch_builtin_model(
        model_uid, "mock_model_name", None, None, None, n_gpu=1
    )
    await worker.set_model_ref_for_test(model_uid, _FailingLoadModelRef())

    with pytest.raises(RuntimeError, match="EngineCore init failed"):
        await worker.wait_for_load(model_uid)

    # all registration state must be rolled back
    presence = await worker.get_launch_state_presence_for_test(model_uid)
    assert not any(presence.values()), presence
    gpu_to_model_uid = await worker.get_gpu_to_model_uid()
    for model_uids in gpu_to_model_uid.values():
        assert model_uid not in model_uids

    # the same model_uid can be relaunched immediately
    await worker.launch_builtin_model(
        model_uid, "mock_model_name", None, None, None, n_gpu=1
    )
    presence = await worker.get_launch_state_presence_for_test(model_uid)
    assert presence["model"] and presence["addr"]
    await worker.terminate_model(model_uid)


class _UnavailableStatusGuardRef:
    """StatusGuard stub whose reporting calls always fail, simulating a
    status guard that became unreachable (e.g. supervisor outage)."""

    async def update_instance_info(self, *args, **kwargs):
        raise RuntimeError("status guard unavailable")

    async def update_replica_status(self, *args, **kwargs):
        raise RuntimeError("status guard unavailable")


@pytest.mark.asyncio
async def test_failed_launch_cleanup_survives_status_guard_outage(setup_pool):
    """The failed-launch rollback goes through the real terminate_model,
    whose status reporting must not block the local map/resource cleanup —
    e.g. when the launch finalization failed precisely because the status
    guard was unreachable. Uses the real WorkerActor.terminate_model so the
    unprotected update_instance_info path is actually exercised."""
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActorRealTerminate"] = await xo.create_actor(  # type: ignore
        MockWorkerActorRealTerminate,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[0],
    )

    model_uid = "async_load_model-0"
    await worker.launch_builtin_model(
        model_uid, "mock_model_name", None, None, None, n_gpu=1
    )
    await worker.set_model_ref_for_test(model_uid, _FailingLoadModelRef())
    await worker.set_status_guard_ref_for_test(_UnavailableStatusGuardRef())

    with pytest.raises(RuntimeError, match="EngineCore init failed"):
        await worker.wait_for_load(model_uid)

    # local maps and GPU allocations must be rolled back even though every
    # status guard call raised
    presence = await worker.get_launch_state_presence_for_test(model_uid)
    assert not any(presence.values()), presence
    gpu_to_model_uid = await worker.get_gpu_to_model_uid()
    for model_uids in gpu_to_model_uid.values():
        assert model_uid not in model_uids

    # the same model_uid can be relaunched immediately
    await worker.launch_builtin_model(
        model_uid, "mock_model_name", None, None, None, n_gpu=1
    )
    presence = await worker.get_launch_state_presence_for_test(model_uid)
    assert presence["model"] and presence["addr"]

    # a normal terminate with the status guard still down must also clean up
    # local state without raising
    await worker.terminate_model(model_uid)
    presence = await worker.get_launch_state_presence_for_test(model_uid)
    assert not any(presence.values()), presence


def test_merge_virtual_env_packages_override_and_append():
    base_packages = [
        "transformers @ git+https://github.com/huggingface/transformers@abcdef",
        "accelerate>=0.34.2",
        "#system_numpy#",
    ]
    extra_packages = ["transformers==5.0.0.dev0", "numpy==2.1.0"]

    merged = merge_virtual_env_packages(base_packages, extra_packages)

    assert merged == [
        "transformers==5.0.0.dev0",  # user-specified overrides default
        "accelerate>=0.34.2",
        "numpy==2.1.0",
    ]


class DummyVirtualEnvManager:
    def __init__(self):
        self.env_path = "/tmp/fake-virtualenv"
        self.calls = []

    def install_packages(self, packages, **kwargs):
        self.calls.append((packages, kwargs))


class DummySupervisorRef:
    def __init__(
        self,
        fail_report_status_times: int = 0,
        fail_heartbeat_times: int = 0,
        cancel_after_report: bool = False,
    ):
        self.fail_report_status_times = fail_report_status_times
        self.fail_heartbeat_times = fail_heartbeat_times
        self.cancel_after_report = cancel_after_report
        self.add_worker_calls: List[Tuple[str, List[dict], List[str]]] = []
        self.report_worker_status_calls: List[Tuple[str, Any]] = []
        self.heartbeat_calls: List[str] = []

    async def add_worker(
        self,
        worker_address: str,
        replica_states=None,
        replica_model_uids=None,
    ):
        self.add_worker_calls.append(
            (
                worker_address,
                list(replica_states or []),
                list(replica_model_uids or []),
            )
        )

    async def report_worker_status(self, worker_address: str, status):
        if self.fail_report_status_times > 0:
            self.fail_report_status_times -= 1
            raise RuntimeError("stale supervisor")
        self.report_worker_status_calls.append((worker_address, status))
        if self.cancel_after_report:
            raise asyncio.CancelledError

    async def receive_heartbeat(self, worker_address: str):
        self.heartbeat_calls.append(worker_address)
        if self.fail_heartbeat_times > 0:
            self.fail_heartbeat_times -= 1
            raise RuntimeError("heartbeat failed")

    async def record_model_version(self, model_version_infos, worker_address: str):
        return None


class _ActorLoopThread:
    def __init__(self):
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.thread: Optional[threading.Thread] = None
        self.thread_id: Optional[int] = None
        self._ready = threading.Event()

    def __enter__(self):
        def run_loop():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.loop = loop
            self.thread_id = threading.get_ident()
            self._ready.set()
            try:
                loop.run_forever()
            finally:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.close()

        self.thread = threading.Thread(target=run_loop, daemon=True)
        self.thread.start()
        assert self._ready.wait(timeout=5)
        assert self.loop is not None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert self.loop is not None
        assert self.thread is not None
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        assert not self.thread.is_alive()


class DummyActorRef:
    def __init__(self, address: str):
        self.address = address


class _HeartbeatSupervisorRef:
    def __init__(self, outcomes):
        # Each outcome is None (success) or an exception to raise.
        self.outcomes = list(outcomes)
        self.calls = 0

    async def _next(self):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if outcome is not None:
            raise outcome

    async def receive_heartbeat(self, worker_address: str):
        await self._next()

    async def report_worker_status(self, worker_address: str, status):
        await self._next()


class _HeartbeatWorker:
    heartbeat = WorkerActor.heartbeat
    _run_on_actor_loop = WorkerActor._run_on_actor_loop
    _ownership_metadata = WorkerActor._ownership_metadata
    _call_supervisor_on_actor_loop = WorkerActor._call_supervisor_on_actor_loop
    _call_supervisor = WorkerActor._call_supervisor
    _clear_supervisor_refs = WorkerActor._clear_supervisor_refs

    def __init__(self, supervisor_ref):
        self.address = "test://worker"
        self._actor_loop = None
        self._supervisor_init_lock = None
        self._supervisor_ref = supervisor_ref
        self._supervisor_ref_address = "test://supervisor"
        self._supervisor_ref_lock = threading.Lock()
        self._supervisor_ref_generation = 0
        self._supervisor_last_contact = None
        self._registered = True
        self._status_guard_ref = object()
        self._event_collector_ref = object()
        self._cache_tracker_ref = object()
        self._progress_tracker_ref = object()

    async def _get_supervisor_ref_with_generation(self, add_worker=True):
        assert self._supervisor_ref is not None
        return self._supervisor_ref, self._supervisor_ref_generation

    def backdate_last_contact(self, seconds):
        self._supervisor_last_contact = (
            self._supervisor_ref_generation,
            time.monotonic() - seconds,
        )

    def assert_refs_kept(self, supervisor_ref):
        assert self._supervisor_ref is supervisor_ref
        assert self._registered
        assert self._status_guard_ref is not None

    def assert_refs_cleared(self):
        assert self._supervisor_ref is None
        assert not self._registered
        assert self._status_guard_ref is None
        assert self._event_collector_ref is None
        assert self._cache_tracker_ref is None
        assert self._progress_tracker_ref is None


def _set_unreachable_budget(monkeypatch, timeout, threshold, interval):
    monkeypatch.setattr(worker_module, "XINFERENCE_HEALTH_CHECK_TIMEOUT", timeout)
    monkeypatch.setattr(
        worker_module, "XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD", threshold
    )
    monkeypatch.setattr(worker_module, "XINFERENCE_HEALTH_CHECK_INTERVAL", interval)


def test_supervisor_unreachable_budget_follows_supervisor_formula(monkeypatch):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    assert worker_module._supervisor_unreachable_budget() == 35


@pytest.mark.asyncio
async def test_worker_heartbeat_fast_failures_within_budget_keep_refs(monkeypatch):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    # Instant connection errors, more of them than the failure threshold: the
    # budget is time, not a count, so the registration survives.
    supervisor_ref = _HeartbeatSupervisorRef(
        [ConnectionRefusedError("refused"), xo.ServerClosed("closed")] * 4
    )
    worker = _HeartbeatWorker(supervisor_ref)

    for _ in range(8):
        with pytest.raises((ConnectionRefusedError, xo.ServerClosed)):
            await worker.heartbeat()
        worker.assert_refs_kept(supervisor_ref)
    assert supervisor_ref.calls == 8


@pytest.mark.asyncio
async def test_worker_heartbeat_failure_past_budget_clears_refs(monkeypatch, caplog):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    supervisor_ref = _HeartbeatSupervisorRef(
        [ConnectionRefusedError("stale supervisor address")] * 2
    )
    worker = _HeartbeatWorker(supervisor_ref)

    with pytest.raises(ConnectionRefusedError):
        await worker.heartbeat()
    worker.assert_refs_kept(supervisor_ref)

    # The Supervisor has now been unreachable longer than it waits before
    # declaring this worker dead.
    worker.backdate_last_contact(36)
    with caplog.at_level(logging.WARNING, logger=worker_module.logger.name):
        with pytest.raises(ConnectionRefusedError, match="stale supervisor address"):
            await worker.heartbeat()
    worker.assert_refs_cleared()
    assert worker._supervisor_last_contact is None
    assert "ConnectionRefusedError(stale supervisor address)" in caplog.text


@pytest.mark.asyncio
async def test_worker_heartbeat_zero_budget_clears_on_first_failure(monkeypatch):
    _set_unreachable_budget(monkeypatch, timeout=0, threshold=1, interval=0)
    worker = _HeartbeatWorker(_HeartbeatSupervisorRef([asyncio.TimeoutError()]))

    with pytest.raises(asyncio.TimeoutError):
        await worker.heartbeat()
    worker.assert_refs_cleared()


@pytest.mark.asyncio
async def test_worker_supervisor_success_resets_unreachable_window(monkeypatch):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    supervisor_ref = _HeartbeatSupervisorRef(
        [asyncio.TimeoutError(), None, asyncio.TimeoutError()]
    )
    worker = _HeartbeatWorker(supervisor_ref)

    worker.backdate_last_contact(30)
    with pytest.raises(asyncio.TimeoutError):
        await worker.heartbeat()
    # Any successful Supervisor RPC on this generation restarts the window.
    await worker._call_supervisor(
        "report_worker_status", worker.address, {}, add_worker=True
    )
    worker.backdate_last_contact(0)
    with pytest.raises(asyncio.TimeoutError):
        await worker.heartbeat()
    worker.assert_refs_kept(supervisor_ref)


@pytest.mark.asyncio
async def test_worker_heartbeat_supervisor_error_clears_refs_immediately(
    monkeypatch,
):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    # Not a transport error: the heartbeat target is gone, so keep the old
    # clear-and-re-register behaviour.
    worker = _HeartbeatWorker(_HeartbeatSupervisorRef([xo.ActorNotExist("supervisor")]))

    with pytest.raises(xo.ActorNotExist):
        await worker.heartbeat()
    worker.assert_refs_cleared()


@pytest.mark.asyncio
async def test_worker_status_report_not_registered_clears_refs_immediately(
    monkeypatch,
):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    # A restarted Supervisor answers report_worker_status with
    # WorkerNotRegisteredError; re-register right away, whatever the budget.
    worker = _HeartbeatWorker(
        _HeartbeatSupervisorRef([supervisor_module.WorkerNotRegisteredError("w")])
    )

    with pytest.raises(supervisor_module.WorkerNotRegisteredError):
        await worker._call_supervisor(
            "report_worker_status", worker.address, {}, add_worker=True
        )
    worker.assert_refs_cleared()


@pytest.mark.asyncio
async def test_worker_status_report_transport_failure_keeps_refs(monkeypatch):
    _set_unreachable_budget(monkeypatch, timeout=0, threshold=1, interval=0)
    supervisor_ref = _HeartbeatSupervisorRef([asyncio.TimeoutError()])
    worker = _HeartbeatWorker(supervisor_ref)

    # Status reports ride on the heartbeat's verdict: even with no budget, a
    # timed-out status upload does not drop the registration.
    with pytest.raises(asyncio.TimeoutError):
        await worker._call_supervisor(
            "report_worker_status", worker.address, {}, add_worker=True
        )
    worker.assert_refs_kept(supervisor_ref)


@pytest.mark.asyncio
async def test_worker_heartbeat_unreachable_window_restarts_after_ref_refresh(
    monkeypatch,
):
    _set_unreachable_budget(monkeypatch, timeout=10, threshold=5, interval=5)
    supervisor_ref = _HeartbeatSupervisorRef([asyncio.TimeoutError()])
    worker = _HeartbeatWorker(supervisor_ref)

    worker.backdate_last_contact(100)
    # A registration published in between bumps the generation; time spent
    # failing against the old generation must not count toward the new one.
    worker._supervisor_ref_generation += 1
    with pytest.raises(asyncio.TimeoutError):
        await worker.heartbeat()
    worker.assert_refs_kept(supervisor_ref)


@pytest.mark.asyncio
async def test_run_on_actor_loop_invokes_coroutine_factory_after_loop_switch():
    factory_loops = []
    coroutine_loops = []

    with _ActorLoopThread() as actor_thread:
        worker = SimpleNamespace(
            _actor_loop=actor_thread.loop,
            _supervisor_init_lock=None,
        )

        def coroutine_factory():
            factory_loops.append(asyncio.get_running_loop())

            async def run():
                coroutine_loops.append(asyncio.get_running_loop())
                return "ok"

            return run()

        result = await WorkerActor._run_on_actor_loop(worker, coroutine_factory)

        assert result == "ok"
        assert factory_loops == [actor_thread.loop]
        assert coroutine_loops == [actor_thread.loop]


@pytest.mark.asyncio
async def test_worker_heartbeat_rpc_runs_on_actor_loop():
    rpc_loops = []
    ref_lookup_loops = []

    class SupervisorRef:
        async def receive_heartbeat(self, worker_address: str):
            assert worker_address == "test://worker"
            rpc_loops.append(asyncio.get_running_loop())

    class DummyWorker:
        heartbeat = WorkerActor.heartbeat
        _run_on_actor_loop = WorkerActor._run_on_actor_loop
        _ownership_metadata = WorkerActor._ownership_metadata
        _call_supervisor_on_actor_loop = WorkerActor._call_supervisor_on_actor_loop
        _call_supervisor = WorkerActor._call_supervisor

        def __init__(self, actor_loop):
            self.address = "test://worker"
            self._actor_loop = actor_loop
            self._supervisor_init_lock = None

        async def _get_supervisor_ref_with_generation(self, add_worker=True):
            assert add_worker is False
            ref_lookup_loops.append(asyncio.get_running_loop())
            return SupervisorRef(), 1

        def _clear_supervisor_refs(self, **kwargs):
            pytest.fail("a successful heartbeat must not clear the supervisor ref")

    with _ActorLoopThread() as actor_thread:
        worker = DummyWorker(actor_thread.loop)
        caller_loop = asyncio.get_running_loop()

        await worker.heartbeat()

        assert caller_loop is not actor_thread.loop
        assert ref_lookup_loops == [actor_thread.loop]
        assert rpc_loops == [actor_thread.loop]


@pytest.mark.asyncio
async def test_worker_report_status_upload_runs_on_actor_loop(monkeypatch):
    rpc_loops = []
    ref_lookup_loops = []

    class SupervisorRef:
        async def report_worker_status(self, worker_address: str, status):
            rpc_loops.append(asyncio.get_running_loop())
            assert worker_address == "test://worker"
            assert status == {"cpu": "ok"}

    class DummyWorker:
        report_status = WorkerActor.report_status
        _run_on_actor_loop = WorkerActor._run_on_actor_loop
        _ownership_metadata = WorkerActor._ownership_metadata
        _call_supervisor_on_actor_loop = WorkerActor._call_supervisor_on_actor_loop
        _call_supervisor = WorkerActor._call_supervisor

        def __init__(self, actor_loop):
            self.address = "test://worker"
            self._actor_loop = actor_loop
            self._supervisor_init_lock = None
            self._total_gpu_devices = []

        async def _get_supervisor_ref_with_generation(self, add_worker=True):
            assert add_worker is True
            ref_lookup_loops.append(asyncio.get_running_loop())
            return SupervisorRef(), 1

        def _clear_supervisor_refs(self, **kwargs):
            pytest.fail("a successful status upload must not clear the supervisor ref")

    monkeypatch.setattr(
        "xinference.core.worker.gather_node_info", lambda: {"cpu": "ok"}
    )

    with _ActorLoopThread() as actor_thread:
        worker = DummyWorker(actor_thread.loop)
        caller_loop = asyncio.get_running_loop()

        await worker.report_status()

        assert caller_loop is not actor_thread.loop
        assert ref_lookup_loops == [actor_thread.loop]
        assert rpc_loops == [actor_thread.loop]


@pytest.mark.asyncio
async def test_actor_loop_dispatch_cancellation_releases_registration_lock():
    registration_started = threading.Event()
    registration_cancelled = threading.Event()

    class DummyWorker:
        _run_on_actor_loop = WorkerActor._run_on_actor_loop
        _ownership_metadata = WorkerActor._ownership_metadata
        _call_supervisor_on_actor_loop = WorkerActor._call_supervisor_on_actor_loop
        _call_supervisor = WorkerActor._call_supervisor

        def __init__(self, actor_loop):
            self._actor_loop = actor_loop
            self._supervisor_init_lock = None

        async def _get_supervisor_ref_with_generation(self, add_worker=True):
            assert add_worker is True
            if self._supervisor_init_lock is None:
                self._supervisor_init_lock = asyncio.Lock()
            try:
                async with self._supervisor_init_lock:
                    registration_started.set()
                    await asyncio.Event().wait()
            finally:
                registration_cancelled.set()
            raise AssertionError("registration wait should be cancelled")

    with _ActorLoopThread() as actor_thread:
        worker = DummyWorker(actor_thread.loop)
        task = asyncio.create_task(
            worker._call_supervisor(
                "report_worker_status",
                "test://worker",
                {},
                add_worker=True,
            )
        )
        assert await asyncio.to_thread(registration_started.wait, 5)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(registration_cancelled.wait, 5)

        async def inspect_actor_loop():
            current_task = asyncio.current_task()
            pending_tasks = [
                task
                for task in asyncio.all_tasks()
                if task is not current_task and not task.done()
            ]
            assert worker._supervisor_init_lock is not None
            return worker._supervisor_init_lock.locked(), pending_tasks

        inspection = asyncio.run_coroutine_threadsafe(
            inspect_actor_loop(), actor_thread.loop
        )
        lock_is_held, pending_tasks = await asyncio.wrap_future(inspection)

        assert lock_is_held is False
        assert pending_tasks == []


class DummyReplicaWorkerRef(DummyActorRef):
    def __init__(self, address: str, models=None):
        super().__init__(address)
        self._models = models or {}
        self.system_settings_updates: List[dict[str, Any]] = []

    async def update_system_settings(self, settings):
        self.system_settings_updates.append(settings)

    async def get_node_metadata(self):
        return {"software_version": "test"}

    async def list_models(self):
        return dict(self._models)

    async def describe_model(self, model_uid: str):
        return dict(self._models[model_uid])

    async def get_model_status(self, model_uid: str):
        return {"model_uid": model_uid, "worker_address": self.address}

    async def get_model(self, model_uid: str):
        return {"model_uid": model_uid, "worker_address": self.address}


class DummyMetadataReplicaWorkerRef(DummyReplicaWorkerRef):
    def __init__(self, address: str, metadata):
        super().__init__(address)
        self.metadata = metadata
        self.metadata_calls = 0

    async def get_node_metadata(self):
        self.metadata_calls += 1
        metadata = (
            self.metadata.pop(0) if isinstance(self.metadata, list) else self.metadata
        )
        if isinstance(metadata, Exception):
            raise metadata
        return metadata


class DummyStatusGuardRef:
    def __init__(self):
        self.instance_infos = {}

    async def set_instance_info(self, model_uid: str, instance_info: InstanceInfo):
        self.instance_infos[model_uid] = instance_info

    async def get_instance_info(self, model_name=None, model_uid=None):
        if model_uid is not None:
            info = self.instance_infos.get(model_uid)
            return [info] if info is not None else []
        infos = list(self.instance_infos.values())
        if model_name is None:
            return infos
        return [info for info in infos if info.model_name == model_name]

    async def update_instance_info(self, model_uid: str, updates: dict):
        self.instance_infos[model_uid].update(**updates)

    async def update_replica_status(
        self, model_uid: str, replica_id: int, status_update: dict
    ):
        info = self.instance_infos.get(model_uid)
        if info is None:
            return
        for replica_status in info.replica_statuses:
            if replica_status.replica_id == replica_id:
                for key, value in status_update.items():
                    setattr(replica_status, key, value)
                return
        info.replica_statuses.append(
            ReplicaStatus(
                replica_id=replica_id,
                replica_model_uid=status_update.get("replica_model_uid", ""),
                worker_address=status_update.get("worker_address", ""),
                status=status_update.get("status", LaunchStatus.CREATING.name),
                created_ts=status_update.get("created_ts", 0),
                error_message=status_update.get("error_message"),
            )
        )

    async def get_replica_statuses(self, model_uid: str):
        info = self.instance_infos.get(model_uid)
        return [] if info is None else info.replica_statuses


@pytest.mark.parametrize("engine", ["vLLM-Omni", "SGLang-Omni"])
def test_minicpmo55_vocoder_installation(tmp_path, monkeypatch, engine):
    from ...model.llm.llm_family import match_llm
    from .. import virtual_env_manager

    family = match_llm("MiniCPM-o-5.5", "pytorch", 35, "none")
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False)
    monkeypatch.setattr(
        virtual_env_manager, "resolve_virtualenv_python_path", lambda _: "venv-python"
    )
    install = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(virtual_env_manager, "_run_post_install_command", install)
    WorkerActor._prepare_virtual_env(
        manager,
        family.virtualenv,
        None,
        model_engine=engine,
        model_name=family.model_name,
    )
    packages, _ = manager.calls[0]
    if engine == "vLLM-Omni":
        assert not any(p.startswith("minicpmo-utils") for p in packages)
        vocoder, tokenizer = [call.args[0] for call in install.call_args_list]
        assert vocoder[-1] == "minicpmo-utils==2.0.2"
        assert tokenizer[-2:] == ["--reinstall", "s3tokenizer==0.3.0"]
        assert tokenizer[:-2] == vocoder[:-1]
        assert "--no-deps" in vocoder and "venv-python" in vocoder
    else:
        install.assert_not_called()


@pytest.mark.parametrize("failure", ["minicpmo-utils==2.0.2", "s3tokenizer==0.3.0"])
def test_minicpmo55_vocoder_install_failure(monkeypatch, failure):
    from .. import virtual_env_manager

    def run(command, cancel_event):
        assert (
            command[command.index("--default-index") + 1]
            == "https://mirror.test/simple"
        )
        assert command[command.index("--find-links") + 1] == "/wheels"
        return subprocess.CompletedProcess(
            command, int(command[-1] == failure), "build log", "failed token=private"
        )

    monkeypatch.setattr(
        virtual_env_manager, "resolve_virtualenv_python_path", lambda _: "venv-python"
    )
    monkeypatch.setattr(virtual_env_manager, "_run_post_install_command", run)
    with pytest.raises(RuntimeError) as exc:
        virtual_env_manager.install_minicpmo_vocoder(
            DummyVirtualEnvManager(),
            "minicpmo-utils==2.0.2",
            {"index_url": "https://mirror.test/simple", "find_links": ["/wheels"]},
            None,
        )
    message = str(exc.value)
    assert failure in message and "build log" in message and "failed" in message
    assert "private" not in message


def test_prepare_virtual_env_injects_engine_vars(tmp_path):
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    settings = VirtualEnvSettings(packages=["pkgA==1.0.0"], inherit_pip_config=False)
    stages = []
    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        ["pkgB==2.0.0"],
        model_engine="vllm",
        report_install_stage=stages.append,
    )

    assert stages == ["installing_dependencies"]
    assert len(manager.calls) == 1
    packages, kwargs = manager.calls[0]
    assert packages == ["pkgA==1.0.0", "pkgB==2.0.0"]
    assert kwargs["engine"] == "vllm"
    assert kwargs["model_engine"] == "vllm"


@pytest.mark.parametrize("engine", ["TRT-LLM", "vllm", "Transformers"])
@pytest.mark.parametrize("with_settings", [False, True])
def test_prepare_virtual_env_trt_defaults_are_selected_at_launch(
    tmp_path, monkeypatch, engine, with_settings
):
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    settings = (
        VirtualEnvSettings(packages=[], inherit_pip_config=False)
        if with_settings
        else None
    )
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: {})
    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine=engine)
    if engine == "TRT-LLM":
        assert len(manager.calls) == 1
        packages, _ = manager.calls[0]
        assert any(package.startswith("tensorrt_llm==1.2.1") for package in packages)
    else:
        assert not manager.calls
    if settings is not None:
        assert settings.packages == []


def test_prepare_virtual_env_reports_dependency_plan_per_replica(tmp_path, monkeypatch):
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    plan = [("example", "2.0"), ("child-pkg", "3.0")]
    monkeypatch.setattr(
        "xinference.core.virtual_env_manager.resolve_dependency_install_plan",
        lambda *_args: plan,
    )
    stopped = threading.Event()
    monkeypatch.setattr(
        "xinference.core.virtual_env_manager.observe_dependency_install",
        lambda *_args: (stopped, SimpleNamespace(join=lambda timeout: None)),
    )
    reported = []

    WorkerActor._prepare_virtual_env(
        manager,
        VirtualEnvSettings(packages=["example>=1"], inherit_pip_config=False),
        None,
        model_engine=None,
        report_install_progress=lambda completed, total, packages: reported.append(
            (completed, total, packages)
        ),
    )

    assert reported == [
        (0, 2, ["example==2.0", "child-pkg==3.0"]),
        (2, 2, ["example==2.0", "child-pkg==3.0"]),
    ]
    assert stopped.is_set()


def test_prepare_virtual_env_merges_validated_find_links(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    requested = allowed / "requested"
    requested.mkdir(parents=True)
    monkeypatch.setattr(
        "xinference.core.virtual_env_manager.XINFERENCE_VIRTUAL_ENV_FIND_LINKS_ALLOWED_ROOTS",
        (str(allowed),),
    )
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["pkgA==1.0.0"],
        inherit_pip_config=False,
        find_links=["/admin/wheels"],
    )

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        None,
        model_engine="transformers",
        virtual_env_find_links=[str(requested)],
    )

    _, kwargs = manager.calls[0]
    assert kwargs["find_links"] == ["/admin/wheels", str(requested.resolve())]


def test_prepare_virtual_env_vllm_request_find_links_are_isolated(
    tmp_path, monkeypatch
):
    allowed = tmp_path / "allowed"
    requested = allowed / "requested"
    requested.mkdir(parents=True)
    monkeypatch.setattr(
        "xinference.core.virtual_env_manager.XINFERENCE_VIRTUAL_ENV_FIND_LINKS_ALLOWED_ROOTS",
        (str(allowed),),
    )
    settings = VirtualEnvSettings(
        packages=["pkgA==1.0.0"],
        inherit_pip_config=False,
    )

    first_manager = DummyVirtualEnvManager()
    first_manager.env_path = str(tmp_path / "venv-1")
    WorkerActor._prepare_virtual_env(
        first_manager,
        settings,
        None,
        model_engine="vllm",
        virtual_env_find_links=[str(requested)],
    )

    _, first_kwargs = first_manager.calls[0]
    assert first_kwargs["find_links"] == [str(requested.resolve())]
    assert settings.find_links is None

    second_manager = DummyVirtualEnvManager()
    second_manager.env_path = str(tmp_path / "venv-2")
    WorkerActor._prepare_virtual_env(
        second_manager,
        settings,
        None,
        model_engine="vllm",
        virtual_env_find_links=None,
    )

    _, second_kwargs = second_manager.calls[0]
    assert second_kwargs["find_links"] is None
    assert settings.find_links is None


@pytest.mark.parametrize(
    "offline,index_url",
    [
        (False, None),
        (False, "http://xinference-pypiserver:8080/simple"),
        (True, "http://xinference-pypiserver:8080/simple"),
    ],
    ids=["online-default-index", "online-private-index", "offline-private-index"],
)
@pytest.mark.parametrize(
    "engine,package",
    [
        ("Transformers", "transformers>=5.25.0"),
        ("vLLM", "vllm==0.35.0"),
        ("SGLang", "sglang==1.0.1"),
    ],
    ids=["transformers", "vllm", "sglang"],
)
def test_prepare_minicpm5_virtual_env_engine_sources(
    tmp_path, monkeypatch, offline, index_url, engine, package
):
    from ...model.llm.llm_family import match_llm

    model_name = "MiniCPM5-15B-A2.5B"
    family = match_llm(model_name, "pytorch", 15, "none", "modelscope")
    assert family is not None
    settings = family.virtualenv
    assert settings is not None
    original_settings = settings.dict()
    source_dir = tmp_path / "wheels"
    source_dir.mkdir()
    inherited_wheels = tmp_path / "inherited-wheels"
    inherited_wheels.mkdir()
    monkeypatch.setattr(
        "xinference.core.virtual_env_manager.XINFERENCE_VIRTUAL_ENV_FIND_LINKS_ALLOWED_ROOTS",
        (str(tmp_path),),
    )
    monkeypatch.setattr(
        worker_module, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", offline
    )
    pip_config = {}
    if index_url:
        pip_config = {"index_url": index_url, "find_links": [str(inherited_wheels)]}
    if offline:
        # The bundled pip.conf overrides the engine's public CUDA index too.
        pip_config["extra_index_url"] = index_url
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: pip_config)
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")
    monkeypatch.setattr(WorkerActor, "_is_cuda_device_available", lambda: False)

    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    launch_kwargs = {
        "model_engine": engine,
        "model_name": model_name,
        "architectures": family.architectures,
        "model_format": "pytorch",
        "virtual_env_find_links": [str(source_dir)],
    }

    WorkerActor._prepare_virtual_env(manager, settings, None, **launch_kwargs)

    [(packages, kwargs)] = manager.calls
    assert package in packages
    assert kwargs["index_url"] == index_url
    if offline:
        assert kwargs["extra_index_url"] == index_url
    assert "online_only_engines" not in kwargs
    expected_find_links = [str(source_dir.resolve())]
    if index_url:
        expected_find_links.append(str(inherited_wheels))
    assert sorted(kwargs["find_links"]) == sorted(expected_find_links)
    assert settings.dict() == original_settings


@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
@pytest.mark.parametrize("override", ["engine", "unrelated", None])
def test_prepare_virtual_env_online_only_engine_named_wheel(
    tmp_path, monkeypatch, engine, override
):
    model_name = "online-only-model"
    reason = "The nightly wheel is unavailable in the mirror."
    requirement = f"{engine.lower()}==1.0.0.dev1"
    private_index = "http://xinference-pypiserver:8080/simple"
    settings = VirtualEnvSettings(
        packages=[requirement],
        online_only_engines={engine.lower(): OnlineVirtualEnvRecipe(reason=reason)},
        inherit_pip_config=False,
        index_url=private_index,
    )
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True)
    monkeypatch.setattr(WorkerActor, "_is_cuda_device_available", lambda: False)
    monkeypatch.setattr(
        "xinference.core.virtual_env_manager.XINFERENCE_VIRTUAL_ENV_FIND_LINKS_ALLOWED_ROOTS",
        (str(tmp_path),),
    )

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    overrides = []
    if override:
        package = engine.lower() if override == "engine" else override
        wheel = wheel_dir / f"{package}-1.0.0-py3-none-any.whl"
        wheel.touch()
        overrides.append(f"{package} @ {wheel.as_uri()}")
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    launch_kwargs = {
        "model_engine": engine,
        "model_name": model_name,
        "virtual_env_find_links": [str(wheel_dir)],
    }

    if override != "engine":
        with pytest.raises(ValueError, match="requires online installation") as error:
            WorkerActor._prepare_virtual_env(
                manager, settings, overrides, **launch_kwargs
            )
        assert model_name in str(error.value)
        assert engine.lower() in str(error.value).lower()
        assert reason in str(error.value)
        assert manager.calls == []
        return

    WorkerActor._prepare_virtual_env(manager, settings, overrides, **launch_kwargs)

    [(packages, kwargs)] = manager.calls
    assert overrides[0] in packages
    assert requirement not in packages
    assert kwargs["index_url"] == private_index
    assert kwargs["find_links"] == [str(wheel_dir.resolve())]


def test_jina_v3_allocator_env_is_persisted_for_recovery(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    launch_args = {"envs": None}

    envs = _inject_jina_v3_allocator_env(
        "embedding",
        "jina-embeddings-v3",
        None,
        launch_args,
    )

    assert envs == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert launch_args["envs"] == envs


@pytest.mark.asyncio
async def test_lora_settings_are_persisted_for_recovery(tmp_path):
    class _Worker:
        _load_persisted_launch_args = WorkerActor._load_persisted_launch_args
        _persist_launch_args = WorkerActor._persist_launch_args

        def __init__(self, launch_args):
            self.address = "worker-1"
            self._model_uid_to_launch_args = launch_args
            self._pending_recovery_launch_args = {}
            self._supervisor_ref = AsyncMock()
            self._supervisor_ref.claim_lost_replica.return_value = None
            self.get_supervisor_ref = AsyncMock()
            self.launch_builtin_model = AsyncMock()
            self.wait_for_load = AsyncMock()

        def _get_recovery_file_path(self):
            return str(tmp_path / "models.json")

    config = PeftModelConfig(
        [LoRA("style", "/loras/style", lora_scale=0.5)],
        image_lora_fuse_kwargs={"lora_scale": 0.8},
    )
    uid = "model-a-rep0"
    launch_args = {"model_uid": uid, "model_name": "demo", "peft_model_config": config}
    _Worker({uid: launch_args})._persist_launch_args()

    restarted = _Worker({})
    await WorkerActor._try_recover_models(restarted)

    restarted.launch_builtin_model.assert_awaited_once()
    recovered = restarted.launch_builtin_model.await_args.kwargs["peft_model_config"]
    assert isinstance(recovered, PeftModelConfig)
    assert recovered.to_dict() == config.to_dict()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "completion_stage,recovery_python,cache_only",
    [
        ("loading", "/selected/python", False),
        ("loading", None, False),
        ("completed", None, True),
    ],
)
async def test_embedding_download_uses_trusted_startup_context(
    monkeypatch, completion_stage, recovery_python, cache_only
):
    from contextlib import nullcontext

    create = Mock(side_effect=ValueError("stop before caching"))
    monkeypatch.setattr(worker_module, "create_model_instance", create)
    monkeypatch.setattr(worker_module, "XINFERENCE_LOG_CONSOLE", True)
    worker = SimpleNamespace(_upload_download_progress=Mock())
    model_env = {"PYTHONPATH": "", "PATH": "/selected"}
    request_kwargs = {
        "_xinference_cache_only": not cache_only,
        "_xinference_model_python_executable": "/untrusted/python",
        "_xinference_model_env": {"PYTHONPATH": "/untrusted"},
    }

    with pytest.raises(ValueError, match="stop before caching"):
        await WorkerActor._download_model_files(
            worker,
            operation_uid="wemm-0",
            request_id="test",
            download_info=SimpleNamespace(cancel_event=threading.Event()),
            progressor=nullcontext(),
            model_type="embedding",
            model_name="WeMM-Embedding-Omni-5B",
            model_engine="sentence_transformers",
            model_format="pytorch",
            model_size_in_billions=None,
            quantization="none",
            peft_model_config=None,
            download_hub="huggingface",
            model_path=None,
            model_kwargs=request_kwargs,
            completion_stage=completion_stage,
            model_python_executable="/managed/python",
            model_env=model_env,
            recovery_python_executable=recovery_python,
        )

    assert create.call_args.kwargs == {
        "_xinference_cache_only": cache_only,
        "_xinference_model_python_executable": recovery_python,
        "_xinference_model_env": model_env,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_format,quantization,expected_engine",
    [
        (None, None, "sentence_transformers"),  # BF16
        (None, "FP8", "sentence_transformers"),
        ("ggufv2", None, "wemm_gguf"),
        (None, "q6_k", "wemm_gguf"),
    ],
)
async def test_launch_wemm_omni_installs_default_engine_requirements(
    tmp_path, monkeypatch, model_format, quantization, expected_engine
):
    from xoscar.virtualenv.uv import UVVirtualEnvManager

    from ...model.embedding import generate_engine_config_by_model_name
    from ...model.embedding.core import create_embedding_model_instance
    from ...model.embedding.embed_family import (
        BUILTIN_EMBEDDING_MODELS,
        EMBEDDING_ENGINES,
    )
    from ...model.embedding.wemm_gguf import WeMMOmniGGUFEmbeddingModel

    model_name = "WeMM-Embedding-Omni-5B"
    manager = DummyVirtualEnvManager()
    manager.get_python_path = lambda: None
    launch_args = {}
    monkeypatch.setattr(
        WeMMOmniGGUFEmbeddingModel, "check_host", classmethod(lambda cls: True)
    )
    monkeypatch.setattr("xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    engines = {}
    generate_engine_config_by_model_name(
        BUILTIN_EMBEDDING_MODELS[model_name][0], engines
    )
    monkeypatch.setitem(EMBEDDING_ENGINES, model_name, engines[model_name])
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_DIR", str(tmp_path))
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False)
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: {})
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: None)

    def create_venv(enabled, name, path, cancel_event):
        manager.env_path = path
        Path(path).mkdir(parents=True)
        return manager

    async def download_model(**kwargs):
        # Construct the real model with an already-local path, without fetching
        # or loading weights. This retains normal factory matching.
        launch_args.update(kwargs["download_info"].payload)
        model = create_embedding_model_instance(
            kwargs["operation_uid"],
            kwargs["model_name"],
            kwargs["model_engine"],
            kwargs["model_format"],
            kwargs["quantization"],
            download_hub=kwargs["download_hub"],
            model_path=kwargs["model_path"],
            **kwargs["model_kwargs"],
        )
        return model, SimpleNamespace(cancelled=False)

    class StopBeforeSubpool(Exception):
        pass

    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    worker.address = "127.0.0.1:0"
    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    monkeypatch.setattr(worker, "_create_virtual_env_manager", create_venv)
    monkeypatch.setattr(worker, "_get_progressor", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(worker, "_download_model_files", download_model)
    monkeypatch.setattr(
        worker, "_spawn_subpool", AsyncMock(side_effect=StopBeforeSubpool)
    )

    with pytest.raises(StopBeforeSubpool):
        await worker.launch_builtin_model(
            model_uid="wemm-0",
            model_name=model_name,
            model_size_in_billions=None,
            model_format=model_format,
            quantization=quantization,
            model_engine=None,
            model_type="embedding",
            n_gpu=None,
            download_hub="huggingface",
            model_path=str(tmp_path),
            enable_virtual_env=True,
        )

    [(packages, variables)] = manager.calls
    pins = UVVirtualEnvManager.process_packages(
        packages, engine=variables.get("engine")
    )
    engine_pins = {
        "sentence_transformers": "sentence-transformers==5.7.0",
        "wemm_gguf": "gguf==0.19.0",
    }
    assert set(pins).intersection(engine_pins.values()) == {
        engine_pins[expected_engine]
    }
    assert variables["engine"] == variables["model_engine"] == expected_engine
    assert launch_args["model_engine"] == expected_engine
    venv_path = Path(manager.env_path)
    assert venv_path.parent == tmp_path / "v4" / model_name / expected_engine
    setup = json.loads(
        (venv_path / ".xinference_setup_done").read_text(encoding="utf-8")
    )
    assert setup["model_engine"] == expected_engine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type,model_name",
    [("embedding", "bge-m3"), ("rerank", "bge-reranker-v2-m3")],
)
@pytest.mark.parametrize(
    "model_format,quantization,model_engine,expected_engine,expected_package",
    [
        (None, None, None, "sentence_transformers", "sentence_transformers"),
        ("ggufv2", None, None, "llama.cpp", "xllamacpp"),
        (None, "Q4_K_M", None, "llama.cpp", "xllamacpp"),
        (
            None,
            None,
            "sentence_transformers",
            "sentence_transformers",
            "sentence_transformers",
        ),
    ],
)
async def test_launch_embedding_rerank_installs_default_engine_requirements(
    tmp_path,
    monkeypatch,
    model_type,
    model_name,
    model_format,
    quantization,
    model_engine,
    expected_engine,
    expected_package,
):
    from ...model.core import create_model_instance

    if model_type == "embedding":
        from ...model.embedding import generate_engine_config_by_model_name
        from ...model.embedding.embed_family import BUILTIN_EMBEDDING_MODELS as BUILTIN
        from ...model.embedding.embed_family import EMBEDDING_ENGINES as ENGINES
    else:
        from ...model.rerank import generate_engine_config_by_model_name
        from ...model.rerank.rerank_family import BUILTIN_RERANK_MODELS as BUILTIN
        from ...model.rerank.rerank_family import RERANK_ENGINES as ENGINES

    manager = DummyVirtualEnvManager()
    manager.get_python_path = lambda: None
    launch_args = {}
    monkeypatch.setattr("xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    engines = {}
    generate_engine_config_by_model_name(BUILTIN[model_name][0], engines)
    monkeypatch.setitem(ENGINES, model_name, engines[model_name])
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_DIR", str(tmp_path))
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False)
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: {})
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: None)

    def create_venv(enabled, name, path, cancel_event):
        manager.env_path = path
        Path(path).mkdir(parents=True)
        return manager

    async def download_model(**kwargs):
        launch_args.update(kwargs["download_info"].payload)
        model = create_model_instance(
            kwargs["operation_uid"],
            kwargs["model_type"],
            kwargs["model_name"],
            kwargs["model_engine"],
            kwargs["model_format"],
            quantization=kwargs["quantization"],
            download_hub=kwargs["download_hub"],
            model_path=kwargs["model_path"],
            **kwargs["model_kwargs"],
        )
        return model, SimpleNamespace(cancelled=False)

    class StopBeforeSubpool(Exception):
        pass

    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    worker.address = "127.0.0.1:0"
    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    monkeypatch.setattr(worker, "_create_virtual_env_manager", create_venv)
    monkeypatch.setattr(worker, "_get_progressor", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(worker, "_download_model_files", download_model)
    monkeypatch.setattr(
        worker, "_spawn_subpool", AsyncMock(side_effect=StopBeforeSubpool)
    )

    with pytest.raises(StopBeforeSubpool):
        await worker.launch_builtin_model(
            model_uid=f"{model_type}-0",
            model_name=model_name,
            model_size_in_billions=None,
            model_format=model_format,
            quantization=quantization,
            model_engine=model_engine,
            model_type=model_type,
            n_gpu=None,
            download_hub="huggingface",
            model_path=str(tmp_path),
            enable_virtual_env=True,
        )

    [(packages, variables)] = manager.calls
    assert any(package.startswith(expected_package) for package in packages)
    assert variables["engine"] == variables["model_engine"] == expected_engine
    assert launch_args["model_engine"] == expected_engine
    assert Path(manager.env_path).parent == (
        tmp_path / "v4" / model_name / expected_engine
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type,model_name",
    [("embedding", "bge-m3"), ("rerank", "bge-reranker-v2-m3")],
)
async def test_launch_embedding_rerank_probes_hub_off_event_loop(
    tmp_path, monkeypatch, model_type, model_name
):
    import inspect
    import threading

    from ...model import utils as model_utils

    monkeypatch.setenv(model_utils.XINFERENCE_ENV_MODEL_SRC, "auto")
    monkeypatch.setattr(model_utils, "_auto_detected_hub", None)
    monkeypatch.setattr(model_utils, "_hf_offline_mode_enabled", lambda: False)
    monkeypatch.setattr(model_utils, "_uses_environment_proxy", lambda url: False)
    probe_threads = []

    def probe(url, timeout):
        probe_threads.append(threading.get_ident())
        return True

    monkeypatch.setattr(model_utils, "_is_hub_endpoint_reachable", probe)
    captured = {}

    class EarlyLaunchStop(Exception):
        pass

    def capture_launch_args(model_type, model_name, envs, launch_args):
        captured["model_engine"] = launch_args["model_engine"]
        raise EarlyLaunchStop

    monkeypatch.setattr(
        worker_module, "_inject_jina_v3_allocator_env", capture_launch_args
    )
    launch_builtin_model = inspect.unwrap(WorkerActor.launch_builtin_model)

    with pytest.raises(EarlyLaunchStop):
        await launch_builtin_model(
            SimpleNamespace(),
            model_uid=f"{model_type}-0",
            model_name=model_name,
            model_size_in_billions=None,
            model_format=None,
            quantization=None,
            model_engine=None,
            model_type=model_type,
            model_path=str(tmp_path),
        )

    assert captured["model_engine"] == "sentence_transformers"
    assert probe_threads
    assert threading.get_ident() not in probe_threads


@pytest.mark.asyncio
async def test_launch_image_resolves_default_engine_before_virtualenv(monkeypatch):
    import inspect

    from ...model.image.engine_family import IMAGE_ENGINES

    monkeypatch.setitem(IMAGE_ENGINES, "test-image", {"transformers": []})
    captured = {}

    class EarlyLaunchStop(Exception):
        pass

    def capture_launch_args(model_type, model_name, envs, launch_args):
        captured["model_engine"] = launch_args["model_engine"]
        raise EarlyLaunchStop

    monkeypatch.setattr(
        "xinference.core.worker._inject_jina_v3_allocator_env", capture_launch_args
    )
    launch_builtin_model = inspect.unwrap(WorkerActor.launch_builtin_model)

    with pytest.raises(EarlyLaunchStop):
        await launch_builtin_model(
            SimpleNamespace(),
            model_uid="test-image-0",
            model_name="test-image",
            model_size_in_billions=None,
            model_format=None,
            quantization=None,
            model_engine=None,
            model_type="image",
        )

    assert captured["model_engine"] == "transformers"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ocr_engines, model_format, model_engine, launch_kwargs, expected",
    [
        ({"transformers": [], "vllm": []}, None, None, {}, "transformers"),
        ({"transformers": [], "vllm": []}, "pytorch", "vllm", {}, "vllm"),
        ({"transformers": [], "llama.cpp": []}, "ggufv2", None, {}, "llama.cpp"),
        (
            {"transformers": [], "llama.cpp": []},
            None,
            None,
            {"gguf_quantization": "Q4_K_M"},
            "llama.cpp",
        ),
        ({"deepdoc": []}, None, None, {}, "deepdoc"),
    ],
)
async def test_launch_ocr_resolves_default_engine_before_virtualenv(
    monkeypatch, ocr_engines, model_format, model_engine, launch_kwargs, expected
):
    import inspect

    from ...model.image.ocr.ocr_family import OCR_ENGINES

    monkeypatch.setitem(OCR_ENGINES, "test-ocr", ocr_engines)
    captured = {}

    class EarlyLaunchStop(Exception):
        pass

    def capture_launch_args(model_type, model_name, envs, launch_args):
        captured["model_engine"] = launch_args["model_engine"]
        raise EarlyLaunchStop

    monkeypatch.setattr(
        "xinference.core.worker._inject_jina_v3_allocator_env", capture_launch_args
    )
    launch_builtin_model = inspect.unwrap(WorkerActor.launch_builtin_model)

    with pytest.raises(EarlyLaunchStop):
        await launch_builtin_model(
            SimpleNamespace(),
            model_uid="test-ocr-0",
            model_name="test-ocr",
            model_size_in_billions=None,
            model_format=model_format,
            quantization=None,
            model_engine=model_engine,
            model_type="image",
            **launch_kwargs,
        )

    assert captured["model_engine"] == expected


@pytest.mark.asyncio
async def test_ocria_nano_worker_persists_cpu_placement_before_allocation(monkeypatch):
    import inspect

    launch = inspect.unwrap(WorkerActor.launch_builtin_model)
    request = dict(
        model_uid="ocria-nano-rep0",
        model_name="OCRia-nano-1",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="image",
    )

    class EarlyLaunchStop(Exception):
        pass

    def check_launch_args(model_type, model_name, envs, launch_args):
        assert launch_args["n_gpu"] is None
        assert launch_args["gpu_idx"] is None
        raise EarlyLaunchStop

    monkeypatch.setattr(
        worker_module, "_inject_jina_v3_allocator_env", check_launch_args
    )
    with pytest.raises(EarlyLaunchStop):
        await launch(SimpleNamespace(), **request)
    with pytest.raises(ValueError, match="OCRia-nano-1 is CPU-only"):
        await launch(SimpleNamespace(), **request, gpu_idx=[0])


@pytest.mark.asyncio
async def test_cache_ocr_model_resolves_default_engine(monkeypatch):
    import inspect

    from ...model.image.ocr.ocr_family import OCR_ENGINES

    monkeypatch.setitem(OCR_ENGINES, "test-ocr", {"transformers": [], "llama.cpp": []})
    captured = {}

    class EarlyCacheStop(Exception):
        pass

    def capture_payload(payload):
        captured.update(payload)
        raise EarlyCacheStop

    monkeypatch.setattr("xinference.core.worker.DownloadInfo", capture_payload)
    cache_builtin_model = inspect.unwrap(WorkerActor.cache_builtin_model)
    worker = SimpleNamespace(
        _check_model_is_valid=lambda *_args: None,
        _download_artifact_cleanup_lock=asyncio.Lock(),
        _cache_uid_to_download_info={},
    )

    with pytest.raises(EarlyCacheStop):
        await cache_builtin_model(
            worker,
            cache_uid="test-ocr-cache",
            model_name="test-ocr",
            model_size_in_billions=None,
            model_format="ggufv2",
            quantization="Q4_K_M",
            model_engine=None,
            model_type="image",
        )

    assert captured["model_engine"] == "llama.cpp"


def test_jina_v3_allocator_env_preserves_user_configuration():
    launch_args = {"envs": None}
    user_envs = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}

    envs = _inject_jina_v3_allocator_env(
        "embedding",
        "jina-embeddings-v3",
        user_envs,
        launch_args,
    )

    assert envs == user_envs
    assert envs is not user_envs
    assert launch_args["envs"] == user_envs


@pytest.mark.parametrize(
    "allocator_key,allocator_value",
    [
        ("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128"),
        ("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync"),
    ],
)
def test_jina_v3_allocator_env_preserves_inherited_worker_configuration(
    monkeypatch, allocator_key, allocator_value
):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setenv(allocator_key, allocator_value)
    launch_args = {"envs": None}
    user_envs = {"OTHER_ENV": "value"}

    envs = _inject_jina_v3_allocator_env(
        "embedding",
        "jina-embeddings-v3",
        user_envs,
        launch_args,
    )

    assert envs == user_envs
    assert envs is not user_envs
    assert "PYTORCH_CUDA_ALLOC_CONF" not in envs
    assert "PYTORCH_ALLOC_CONF" not in envs
    assert launch_args["envs"] == user_envs


def test_jina_v3_allocator_env_preserves_new_allocator_configuration():
    launch_args = {"envs": None}
    user_envs = {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"}

    envs = _inject_jina_v3_allocator_env(
        "embedding",
        "jina-embeddings-v3",
        user_envs,
        launch_args,
    )

    assert envs == user_envs
    assert launch_args["envs"] == user_envs


@pytest.mark.parametrize(
    "model_type,model_name",
    [
        ("LLM", "jina-embeddings-v3"),
        ("embedding", "jina-embeddings-v2"),
        ("embedding", "jina-embeddings-v4"),
        ("embedding", "bge-small-en-v1.5"),
        (None, "jina-embeddings-v3"),
        ("embedding", None),
        ("", "jina-embeddings-v3"),
        ("embedding", ""),
    ],
)
def test_jina_v3_allocator_env_does_not_affect_other_models(model_type, model_name):
    launch_args = {"envs": None}

    envs = _inject_jina_v3_allocator_env(
        model_type,
        model_name,
        None,
        launch_args,
    )

    assert envs is None
    assert launch_args["envs"] is None


@pytest.mark.asyncio
async def test_worker_report_status_reconnects_and_replays_running_models(
    setup_pool, monkeypatch
):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test://supervisor",
        supervisor_endpoint=None,
        main_pool=pool,
        cuda_devices=[0],
    )

    model_a_replica_uid = "model-a-rep0"
    model_b_replica_uid = "model-b-rep1"
    await worker.launch_builtin_model(
        model_a_replica_uid, "mock_model_name", None, None, None, n_gpu=1
    )
    await worker.launch_builtin_model(
        model_b_replica_uid, "mock_model_name", None, None, None, n_gpu=None
    )

    first_supervisor = DummySupervisorRef(fail_report_status_times=1)
    second_supervisor = DummySupervisorRef()
    refs = [first_supervisor, second_supervisor]
    monkeypatch.setattr("xinference.core.worker.time.time", lambda: 1710000000)

    async def fake_get_supervisor_ref_with_generation(self, add_worker=True):
        if self._supervisor_ref is None:
            with self._supervisor_ref_lock:
                self._supervisor_ref = refs.pop(0)
                self._supervisor_ref_generation += 1
        supervisor_ref = self._supervisor_ref
        generation = self._supervisor_ref_generation
        if add_worker:
            await supervisor_ref.add_worker(
                self.address,
                replica_states=self._get_running_replica_states(),
            )
        return supervisor_ref, generation

    monkeypatch.setattr(
        WorkerActor,
        "_get_supervisor_ref_with_generation",
        fake_get_supervisor_ref_with_generation,
    )
    monkeypatch.setattr(
        "xinference.core.worker.gather_node_info", lambda: {"cpu": "ok"}
    )

    await worker.report_status()

    assert first_supervisor.report_worker_status_calls == []
    assert second_supervisor.add_worker_calls == [
        (
            addr,
            [
                {
                    "replica_model_uid": model_a_replica_uid,
                    "n_worker": 1,
                    "shard": 0,
                    "model_uid": "model-a",
                    "model_name": "mock_model_name",
                    "model_version": None,
                    "model_ability": [],
                    "status": "READY",
                    "created_ts": 1710000000,
                    "instance_created_ts": 1710000000,
                },
                {
                    "replica_model_uid": model_b_replica_uid,
                    "n_worker": 1,
                    "shard": 0,
                    "model_uid": "model-b",
                    "model_name": "mock_model_name",
                    "model_version": None,
                    "model_ability": [],
                    "status": "READY",
                    "created_ts": 1710000000,
                    "instance_created_ts": 1710000000,
                },
            ],
            [],
        )
    ]
    assert second_supervisor.report_worker_status_calls == [(addr, {"cpu": "ok"})]


@pytest.mark.asyncio
async def test_worker_report_status_refreshes_supervisor_internal_address_on_reconnect(
    setup_pool, monkeypatch
):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test://stale-supervisor",
        supervisor_endpoint="http://supervisor-endpoint",
        main_pool=pool,
        cuda_devices=[0],
    )

    replica_model_uid = "model-a-rep0"
    await worker.launch_builtin_model(
        replica_model_uid, "mock_model_name", None, None, None, n_gpu=1
    )

    refreshed_supervisor = DummySupervisorRef()
    refresh_calls = []

    class DummyRESTfulClient:
        def __init__(self, base_url):
            self.base_url = base_url

        def _get_supervisor_internal_address(self):
            refresh_calls.append(self.base_url)
            return "test://fresh-supervisor"

    async def fake_actor_ref(address, uid):
        if address == "test://stale-supervisor":
            raise RuntimeError("stale supervisor address")
        if address == "test://fresh-supervisor":
            return refreshed_supervisor
        return DummyActorRef(address)

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(
        "xinference.core.worker.RESTfulClient",
        DummyRESTfulClient,
        raising=False,
    )
    monkeypatch.setattr(
        "xinference.core.worker.gather_node_info", lambda: {"cpu": "ok"}
    )

    await worker.report_status()

    assert refresh_calls == ["http://supervisor-endpoint"]
    assert len(refreshed_supervisor.add_worker_calls) == 1
    worker_address, replica_states, replica_model_uids = (
        refreshed_supervisor.add_worker_calls[0]
    )
    assert worker_address == addr
    assert replica_model_uids == []
    assert len(replica_states) == 1
    assert replica_states[0]["replica_model_uid"] == replica_model_uid
    assert replica_states[0]["n_worker"] == 1
    assert replica_states[0]["shard"] == 0
    assert refreshed_supervisor.report_worker_status_calls == [(addr, {"cpu": "ok"})]


@pytest.mark.asyncio
async def test_worker_report_status_does_not_refresh_address_when_connection_is_healthy(
    setup_pool, monkeypatch
):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test://healthy-supervisor",
        supervisor_endpoint="http://supervisor-endpoint",
        main_pool=pool,
        cuda_devices=[0],
    )

    healthy_supervisor = DummySupervisorRef()
    refresh_calls = []

    class DummyRESTfulClient:
        def __init__(self, base_url):
            self.base_url = base_url

        def _get_supervisor_internal_address(self):
            refresh_calls.append(self.base_url)
            return "test://fresh-supervisor"

    async def fake_actor_ref(address, uid):
        if address == "test://healthy-supervisor":
            return healthy_supervisor
        return DummyActorRef(address)

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(
        "xinference.core.worker.RESTfulClient",
        DummyRESTfulClient,
        raising=False,
    )
    monkeypatch.setattr(
        "xinference.core.worker.gather_node_info", lambda: {"cpu": "ok"}
    )

    await worker.report_status()

    assert refresh_calls == []
    assert healthy_supervisor.report_worker_status_calls == [(addr, {"cpu": "ok"})]


@pytest.mark.asyncio
async def test_supervisor_add_worker_idempotent_rebuilds_replica_state(monkeypatch):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    replica_uids = ["model-a-rep0", "model-a-rep1"]
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_uid: {"model_uid": replica_uid, "address": "worker-1"}
            for replica_uid in replica_uids
        },
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    replica_states = [
        {"replica_model_uid": replica_uids[0], "n_worker": 1, "shard": 0},
        {"replica_model_uid": replica_uids[1], "n_worker": 1, "shard": 0},
        {"replica_model_uid": "model-a-rank0", "n_worker": 1, "shard": 0},
    ]

    await supervisor.add_worker("worker-1", replica_states=replica_states)
    await supervisor.add_worker("worker-1", replica_states=replica_states)

    replica_info = supervisor._model_uid_to_replica_info["model-a"]
    assert replica_info.replica == 2
    assert supervisor._replica_model_uid_to_worker[replica_uids[0]] is worker_ref
    assert supervisor._replica_model_uid_to_worker[replica_uids[1]] is worker_ref
    assert "model-a-rank0" not in supervisor._replica_model_uid_to_worker
    assert replica_info.replica_to_worker_refs[0] == [worker_ref]
    assert replica_info.replica_to_worker_refs[1] == [worker_ref]
    assert worker_ref.system_settings_updates == [
        supervisor._system_settings,
        supervisor._system_settings,
    ]


@pytest.mark.asyncio
async def test_supervisor_refreshes_optional_worker_metadata_on_registration(
    monkeypatch,
):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    worker_ref = DummyMetadataReplicaWorkerRef(
        "worker-1", {"software_version": "3.4.0"}
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    await supervisor.add_worker("worker-1")
    assert supervisor._worker_metadata["worker-1"] == {"software_version": "3.4.0"}

    worker_ref.metadata = {"software_version": "3.4.1.dev9+gabcdef"}
    await supervisor.add_worker("worker-1")
    assert supervisor._worker_metadata["worker-1"] == {
        "software_version": "3.4.1.dev9+gabcdef"
    }

    worker_ref.metadata = RuntimeError("old worker has no metadata RPC")
    await supervisor.add_worker("worker-1")

    assert "worker-1" in supervisor._worker_address_to_worker
    assert "worker-1" not in supervisor._worker_metadata
    assert "worker-1" in supervisor._worker_metadata_refresh_tasks
    assert len(worker_ref.system_settings_updates) == 3

    supervisor._discard_worker_metadata("worker-1")
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_supervisor_retries_optional_worker_metadata_after_registration_failure(
    monkeypatch,
):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    worker_ref = DummyMetadataReplicaWorkerRef(
        "worker-1",
        [
            RuntimeError("metadata RPC temporarily unavailable"),
            {"software_version": "3.4.1.dev9+gabcdef"},
        ],
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(supervisor_module, "_WORKER_METADATA_RETRY_DELAYS", (0, 0, 0))

    await supervisor.add_worker("worker-1")

    assert "worker-1" in supervisor._worker_address_to_worker
    metadata_task = supervisor._worker_metadata_refresh_tasks["worker-1"]
    await metadata_task
    assert worker_ref.metadata_calls == 2
    assert supervisor._worker_metadata["worker-1"] == {
        "software_version": "3.4.1.dev9+gabcdef"
    }
    assert "worker-1" not in supervisor._worker_metadata_refresh_tasks


@pytest.mark.asyncio
async def test_stale_worker_metadata_retry_cannot_overwrite_new_registration(
    monkeypatch,
):
    supervisor = SupervisorActor()
    old_worker_ref = DummyMetadataReplicaWorkerRef(
        "worker-1", {"software_version": "3.4.0"}
    )
    new_worker_ref = DummyMetadataReplicaWorkerRef(
        "worker-1", {"software_version": "3.4.1"}
    )
    supervisor._worker_address_to_worker["worker-1"] = old_worker_ref
    old_generation = supervisor._start_worker_metadata_generation("worker-1")

    supervisor._discard_worker_metadata("worker-1")
    supervisor._worker_address_to_worker["worker-1"] = new_worker_ref
    new_generation = supervisor._start_worker_metadata_generation("worker-1")

    assert not await supervisor._refresh_worker_metadata(
        "worker-1", old_worker_ref, old_generation
    )
    assert await supervisor._refresh_worker_metadata(
        "worker-1", new_worker_ref, new_generation
    )
    assert supervisor._worker_metadata["worker-1"] == {"software_version": "3.4.1"}


@pytest.mark.asyncio
async def test_supervisor_remove_worker_clears_cached_metadata(monkeypatch):
    supervisor = SupervisorActor()
    worker_ref = DummyMetadataReplicaWorkerRef(
        "worker-1", RuntimeError("metadata unavailable")
    )
    supervisor._worker_address_to_worker["worker-1"] = worker_ref
    supervisor._worker_metadata["worker-1"] = {"software_version": "3.4.0"}
    generation = supervisor._start_worker_metadata_generation("worker-1")
    supervisor._schedule_worker_metadata_retry("worker-1", worker_ref, generation)
    metadata_task = supervisor._worker_metadata_refresh_tasks["worker-1"]

    async def fake_handle_dead_worker(worker_address):
        assert worker_address == "worker-1"

    monkeypatch.setattr(supervisor, "_handle_dead_worker", fake_handle_dead_worker)

    await supervisor.remove_worker("worker-1")

    assert "worker-1" not in supervisor._worker_address_to_worker
    assert "worker-1" not in supervisor._worker_metadata
    assert "worker-1" not in supervisor._worker_metadata_generation
    assert "worker-1" not in supervisor._worker_metadata_refresh_tasks
    with pytest.raises(asyncio.CancelledError):
        await metadata_task
    assert metadata_task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["valid", "legacy-oversized"])
async def test_supervisor_propagates_system_settings(monkeypatch, legacy):
    supervisor = SupervisorActor()
    workers = {
        "worker-1": DummyReplicaWorkerRef("worker-1"),
        "worker-2": DummyReplicaWorkerRef("worker-2"),
    }
    supervisor._worker_address_to_worker.update(workers)
    applied = []
    monkeypatch.setattr(
        system_settings_store_module,
        "apply_system_settings",
        lambda settings: applied.append(settings),
    )
    settings = {
        "download_source": "modelscope",
        "hf_endpoint": "https://hf.example.com",
        "hf_token": "hf_abcdefgh12345678",
        "pip_index_url": "https://pip.example.com/simple",
        "download_max_attempts": 2**64 if legacy else 5,
        "hub_detect_timeout": 4.5,
        "model_download_workers": 6,
    }

    await supervisor.update_system_settings(settings)

    expected = {**settings, "download_max_attempts": 3 if legacy else 5}
    assert applied[0].to_dict() == expected
    assert supervisor._system_settings == expected
    assert workers["worker-1"].system_settings_updates == [expected]
    assert workers["worker-2"].system_settings_updates == [expected]


def test_worker_normalizes_legacy_system_settings(monkeypatch: pytest.MonkeyPatch):
    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    apply = Mock()
    monkeypatch.setattr(system_settings_store_module, "apply_system_settings", apply)
    settings = system_settings_store_module.get_system_settings_from_environment(
        {"XINFERENCE_DOWNLOAD_MAX_ATTEMPTS": "7"}
    ).to_dict()

    worker.update_system_settings({**settings, "model_download_workers": 2**64})

    apply.assert_called_once()
    assert apply.call_args.args[0].to_dict() == settings


@pytest.mark.asyncio
async def test_supervisor_logs_system_settings_worker_failure(monkeypatch, caplog):
    class FailingWorkerRef:
        async def update_system_settings(self, _settings):
            raise RuntimeError("worker update failed")

    supervisor = SupervisorActor()
    successful_worker = DummyReplicaWorkerRef("worker-1")
    supervisor._worker_address_to_worker.update(
        {
            "worker-1": successful_worker,
            "worker-2": FailingWorkerRef(),
        }
    )
    monkeypatch.setattr(
        system_settings_store_module,
        "apply_system_settings",
        lambda _: None,
    )
    settings = system_settings_store_module.get_system_settings_from_environment(
        {}
    ).to_dict()

    with caplog.at_level(logging.WARNING, logger="xinference.core.supervisor"):
        await supervisor.update_system_settings(settings)

    assert successful_worker.system_settings_updates == [settings]
    assert "Failed to apply system settings to worker worker-2" in caplog.text
    assert "RuntimeError: worker update failed" in caplog.text


@pytest.mark.asyncio
async def test_supervisor_add_worker_rebuilds_sparse_replica_ids(monkeypatch):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    replica_model_uid = "model-a-rep2"
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_model_uid: {
                "model_uid": replica_model_uid,
                "address": "worker-1",
            }
        },
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    await supervisor.add_worker(
        "worker-1",
        replica_states=[
            {
                "replica_model_uid": replica_model_uid,
                "n_worker": 1,
                "shard": 0,
                "model_uid": "model-a",
                "model_name": "demo-model",
                "model_version": None,
                "model_ability": ["generate"],
                "status": LaunchStatus.READY.name,
                "created_ts": 1710000001,
                "instance_created_ts": 1710000001,
            }
        ],
    )

    replica_info = supervisor._model_uid_to_replica_info["model-a"]
    assert replica_info.replica == 1
    assert replica_info.active_replica_ids == [2]
    assert next(replica_info.scheduler) == 2
    assert "model-a-rep0" not in supervisor._replica_model_uid_to_worker
    assert supervisor._replica_model_uid_to_worker[replica_model_uid] is worker_ref

    instance_info = (
        await supervisor._status_guard_ref.get_instance_info(model_uid="model-a")
    )[0]
    assert instance_info.replica == 1
    assert [status.replica_id for status in instance_info.replica_statuses] == [2]


@pytest.mark.asyncio
async def test_supervisor_add_worker_reconciles_partial_recovery(monkeypatch):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    replica_uids = ["model-a-rep0", "model-a-rep1"]
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_uid: {"model_uid": replica_uid, "address": "worker-1"}
            for replica_uid in replica_uids
        },
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    def build_state(replica_model_uid: str, created_ts: int):
        return {
            "replica_model_uid": replica_model_uid,
            "n_worker": 1,
            "shard": 0,
            "model_uid": "model-a",
            "model_name": "demo-model",
            "model_version": None,
            "model_ability": ["generate"],
            "status": LaunchStatus.READY.name,
            "created_ts": created_ts,
            "instance_created_ts": 1710000001,
        }

    replica_states = [
        build_state(replica_uids[0], 1710000001),
        build_state(replica_uids[1], 1710000002),
    ]
    await supervisor.add_worker("worker-1", replica_states=replica_states)

    await supervisor.add_worker("worker-1", replica_states=replica_states[:1])

    replica_info = supervisor._model_uid_to_replica_info["model-a"]
    assert replica_info.replica == 1
    assert replica_info.active_replica_ids == [0]
    assert supervisor._replica_model_uid_to_worker[replica_uids[0]] is worker_ref
    assert replica_uids[1] not in supervisor._replica_model_uid_to_worker
    assert ("model-a", 1) in supervisor._unexpected_down_replicas

    instance_info = (
        await supervisor._status_guard_ref.get_instance_info(model_uid="model-a")
    )[0]
    assert instance_info.replica == 1
    assert instance_info.status == LaunchStatus.READY.name
    replica_statuses = {
        status.replica_id: status for status in instance_info.replica_statuses
    }
    assert replica_statuses[0].status == LaunchStatus.READY.name
    assert replica_statuses[1].status == LaunchStatus.TERMINATED.name


@pytest.mark.asyncio
async def test_supervisor_report_worker_status_rejects_unregistered_worker():
    """report_worker_status must reject a worker absent from the registry
    (e.g. after a supervisor restart) instead of fabricating a _worker_status
    entry, so the worker is pushed into its reconnect/add_worker path and the
    registry (and workers_total) self-heals."""
    from ..supervisor import WorkerNotRegisteredError

    supervisor = SupervisorActor()
    assert "ghost-worker" not in supervisor._worker_address_to_worker

    with pytest.raises(WorkerNotRegisteredError):
        await supervisor.report_worker_status("ghost-worker", {"cpu": "ok"})

    # No stale status entry should have been created.
    assert "ghost-worker" not in supervisor._worker_status


@pytest.mark.asyncio
async def test_supervisor_report_worker_status_accepts_registered_worker():
    """A worker present in the registry reports normally and its status is
    recorded."""
    supervisor = SupervisorActor()
    supervisor._worker_address_to_worker["worker-1"] = object()

    await supervisor.report_worker_status("worker-1", {"cpu": "ok"})

    assert "worker-1" in supervisor._worker_status
    assert supervisor._worker_status["worker-1"].status == {"cpu": "ok"}


@pytest.mark.asyncio
async def test_supervisor_add_worker_preserves_sharded_replicas_on_replay(monkeypatch):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    replica_model_uid = "model-s-rep0"
    shard0 = DummyReplicaWorkerRef(
        "worker-0",
        models={
            replica_model_uid: {
                "model_uid": replica_model_uid,
                "address": "worker-0",
            }
        },
    )
    shard1 = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_model_uid: {
                "model_uid": replica_model_uid,
                "address": "worker-1",
            }
        },
    )

    supervisor._worker_address_to_worker = {
        "worker-0": shard0,
        "worker-1": shard1,
    }
    supervisor._replica_model_uid_to_worker = {replica_model_uid: (shard0, shard1)}
    supervisor._model_uid_to_replica_info = {
        "model-s": ReplicaInfo(replica=1, scheduler=itertools.cycle(range(1)))
    }
    supervisor._model_uid_to_replica_info["model-s"].replica_to_worker_refs[0].extend(
        [shard0, shard1]
    )

    async def fake_actor_ref(address, uid):
        if address == "worker-0":
            return shard0
        if address == "worker-1":
            return shard1
        raise AssertionError(address)

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    await supervisor.add_worker(
        "worker-1",
        replica_states=[
            {"replica_model_uid": replica_model_uid, "n_worker": 2, "shard": 1}
        ],
    )

    worker_refs = supervisor._replica_model_uid_to_worker[replica_model_uid]
    assert isinstance(worker_refs, tuple)
    assert worker_refs == (shard0, shard1)
    assert supervisor._model_uid_to_replica_info["model-s"].replica_to_worker_refs[
        0
    ] == [
        shard0,
        shard1,
    ]
    assert (
        await supervisor._status_guard_ref.get_instance_info(model_uid="model-s") == []
    )


@pytest.mark.asyncio
async def test_supervisor_add_worker_rebuilds_sharded_replica_order(monkeypatch):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    replica_model_uid = "model-s-rep0"
    shard0 = DummyReplicaWorkerRef(
        "worker-0",
        models={
            replica_model_uid: {
                "model_uid": replica_model_uid,
                "address": "worker-0",
            }
        },
    )
    shard1 = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_model_uid: {
                "model_uid": replica_model_uid,
                "address": "worker-1",
            }
        },
    )

    async def fake_actor_ref(address, uid):
        if address == "worker-0":
            return shard0
        if address == "worker-1":
            return shard1
        raise AssertionError(address)

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    await supervisor.add_worker(
        "worker-1",
        replica_states=[
            {"replica_model_uid": replica_model_uid, "n_worker": 2, "shard": 1}
        ],
    )
    await supervisor.add_worker(
        "worker-0",
        replica_states=[
            {"replica_model_uid": replica_model_uid, "n_worker": 2, "shard": 0}
        ],
    )

    worker_refs = supervisor._replica_model_uid_to_worker[replica_model_uid]
    assert isinstance(worker_refs, tuple)
    assert worker_refs == (shard0, shard1)
    assert supervisor._model_uid_to_replica_info["model-s"].replica_to_worker_refs[
        0
    ] == [
        shard0,
        shard1,
    ]
    assert (
        await supervisor._status_guard_ref.get_instance_info(model_uid="model-s") == []
    )


@pytest.mark.asyncio
async def test_supervisor_add_worker_rebuilds_replica_details_after_reconnect(
    monkeypatch,
):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    replica_uids = ["model-a-rep0", "model-a-rep1"]
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_uid: {"model_uid": replica_uid, "address": "worker-1"}
            for replica_uid in replica_uids
        },
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    replica_states = [
        {
            "replica_model_uid": replica_uids[0],
            "n_worker": 1,
            "shard": 0,
            "model_uid": "model-a",
            "model_name": "SenseVoiceSmall",
            "model_version": None,
            "model_ability": ["audio"],
            "status": LaunchStatus.READY.name,
            "created_ts": 1710000001,
            "instance_created_ts": 1710000001,
        },
        {
            "replica_model_uid": replica_uids[1],
            "n_worker": 1,
            "shard": 0,
            "model_uid": "model-a",
            "model_name": "SenseVoiceSmall",
            "model_version": None,
            "model_ability": ["audio"],
            "status": LaunchStatus.READY.name,
            "created_ts": 1710000002,
            "instance_created_ts": 1710000001,
        },
    ]

    await supervisor.add_worker("worker-1", replica_states=replica_states)

    instance_infos = await supervisor._status_guard_ref.get_instance_info(
        model_uid="model-a"
    )
    assert len(instance_infos) == 1
    instance_info = instance_infos[0]
    assert instance_info.model_name == "SenseVoiceSmall"
    assert instance_info.model_uid == "model-a"
    assert instance_info.model_ability == ["audio"]
    assert instance_info.replica == 2
    assert instance_info.status == LaunchStatus.READY.name
    assert instance_info.instance_created_ts == 1710000001

    replica_statuses = await supervisor._status_guard_ref.get_replica_statuses(
        "model-a"
    )
    assert len(replica_statuses) == 2
    assert [status.replica_id for status in replica_statuses] == [0, 1]
    assert [status.replica_model_uid for status in replica_statuses] == replica_uids
    assert [status.worker_address for status in replica_statuses] == [
        "worker-1",
        "worker-1",
    ]
    assert [status.status for status in replica_statuses] == [
        LaunchStatus.READY.name,
        LaunchStatus.READY.name,
    ]

    await supervisor._status_guard_ref.update_replica_status(
        "model-a", 0, {"replica_uid": "primary", "gpu_idx": [0]}
    )
    api_statuses = await supervisor.get_replica_statuses("model-a")
    assert api_statuses[0]["replica_uid"] == "primary"
    assert api_statuses[0]["gpu_idx"] == [0]


def _reconnect_replica_state(replica_model_uid: str, **overrides) -> dict:
    state = {
        "replica_model_uid": replica_model_uid,
        "n_worker": 1,
        "shard": 0,
        "model_uid": "model-a",
        "model_name": "qwen3",
        "model_version": None,
        "model_ability": [],
        "status": LaunchStatus.READY.name,
        "created_ts": 1710000100,
        "instance_created_ts": 1710000100,
    }
    state.update(overrides)
    return state


async def _supervisor_with_stored_instance(monkeypatch, replica_uids):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    await supervisor._status_guard_ref.set_instance_info(
        "model-a",
        InstanceInfo(
            model_name="qwen3",
            model_uid="model-a",
            model_version="qwen3--8b--pytorch--none",
            model_ability=["generate", "chat"],
            replica=len(replica_uids),
            status=LaunchStatus.READY.name,
            instance_created_ts=1710000000,
        ),
    )
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={
            replica_uid: {"model_uid": replica_uid, "address": "worker-1"}
            for replica_uid in replica_uids
        },
    )

    async def fake_actor_ref(address, uid):
        assert address == "worker-1"
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    return supervisor


@pytest.mark.asyncio
async def test_supervisor_add_worker_reconnect_keeps_unreported_identity_fields(
    monkeypatch, caplog
):
    replica_uids = ["model-a-rep0"]
    supervisor = await _supervisor_with_stored_instance(monkeypatch, replica_uids)
    # A worker that lost nothing but cannot report the version/ability it was
    # launched with (the stored record is the only source of truth for them).
    replica_states = [
        {
            key: value
            for key, value in _reconnect_replica_state(replica_uids[0]).items()
            if key != "model_name"
        }
    ]

    with caplog.at_level(logging.WARNING, logger="xinference.core.supervisor"):
        await supervisor.add_worker("worker-1", replica_states=replica_states)

    (instance_info,) = await supervisor._status_guard_ref.get_instance_info(
        model_uid="model-a"
    )
    assert instance_info.model_name == "qwen3"
    assert instance_info.model_version == "qwen3--8b--pytorch--none"
    assert instance_info.model_ability == ["generate", "chat"]
    # Fields the worker does report still update.
    assert instance_info.status == LaunchStatus.READY.name
    assert instance_info.replica == 1
    assert instance_info.instance_created_ts == 1710000000
    (replica_status,) = await supervisor._status_guard_ref.get_replica_statuses(
        "model-a"
    )
    assert replica_status.worker_address == "worker-1"
    assert replica_status.replica_model_uid == "model-a-rep0"

    assert (
        "Worker worker-1 re-registered model model-a without reporting "
        "model_name, model_version, model_ability; keeping the stored value(s)"
    ) in caplog.text


@pytest.mark.asyncio
async def test_supervisor_add_worker_reconnect_applies_reported_identity_fields(
    monkeypatch, caplog
):
    replica_uids = ["model-a-rep0", "model-a-rep1"]
    supervisor = await _supervisor_with_stored_instance(monkeypatch, replica_uids)
    # The first replica has no version; the second one does, and wins over the
    # stored value. Only model_ability is missing everywhere and kept.
    replica_states = [
        _reconnect_replica_state(replica_uids[0], model_name="qwen3-renamed"),
        _reconnect_replica_state(
            replica_uids[1], model_version="qwen3--8b--pytorch--awq"
        ),
    ]

    with caplog.at_level(logging.WARNING, logger="xinference.core.supervisor"):
        await supervisor.add_worker("worker-1", replica_states=replica_states)

    (instance_info,) = await supervisor._status_guard_ref.get_instance_info(
        model_uid="model-a"
    )
    assert instance_info.model_name == "qwen3-renamed"
    assert instance_info.model_version == "qwen3--8b--pytorch--awq"
    assert instance_info.model_ability == ["generate", "chat"]
    assert instance_info.replica == 2
    assert (
        "Worker worker-1 re-registered model model-a without reporting "
        "model_ability; keeping the stored value(s)"
    ) in caplog.text


@pytest.mark.asyncio
async def test_supervisor_add_worker_without_stored_instance_uses_defaults(
    monkeypatch,
):
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={"model-a-rep0": {"model_uid": "model-a-rep0", "address": "worker-1"}},
    )

    async def fake_actor_ref(address, uid):
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    replica_state = {
        key: value
        for key, value in _reconnect_replica_state("model-a-rep0").items()
        if key != "model_name"
    }

    await supervisor.add_worker("worker-1", replica_states=[replica_state])

    (instance_info,) = await supervisor._status_guard_ref.get_instance_info(
        model_uid="model-a"
    )
    assert instance_info.model_name == "model-a"
    assert instance_info.model_version is None
    assert instance_info.model_ability == []
    assert instance_info.replica == 1


@pytest.mark.asyncio
async def test_supervisor_add_worker_after_eviction_clears_unexpected_down_marker(
    monkeypatch,
):
    replica_uids = ["model-a-rep0", "model-a-rep1"]
    worker_ref = DummyReplicaWorkerRef(
        "worker-1",
        models={uid: {"model_uid": uid, "address": "worker-1"} for uid in replica_uids},
    )

    async def fake_actor_ref(address, uid):
        return worker_ref

    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    supervisor = SupervisorActor()
    supervisor._status_guard_ref = DummyStatusGuardRef()
    states = [_reconnect_replica_state(uid) for uid in replica_uids]
    await supervisor.add_worker("worker-1", replica_states=states)

    # The health check declares the worker dead after a long network blip.
    assert await supervisor._remove_dead_worker(
        "worker-1", supervisor._worker_address_to_worker["worker-1"]
    )
    assert set(supervisor._unexpected_down_replicas) == {
        ("model-a", 0),
        ("model-a", 1),
    }

    # It comes back with only rep0 still running and re-registers.
    await supervisor.add_worker("worker-1", replica_states=states[:1])

    assert supervisor._replica_model_uid_to_worker["model-a-rep0"] is worker_ref
    assert set(supervisor._unexpected_down_replicas) == {("model-a", 1)}


def test_prepare_virtual_env_without_engine_vars():
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(packages=["pkgA==1.0.0"], inherit_pip_config=False)
    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        ["pkgB==2.0.0"],
        model_engine=None,
    )

    assert len(manager.calls) == 1
    _, kwargs = manager.calls[0]
    assert "engine" not in kwargs
    assert "model_engine" not in kwargs


def test_prepare_virtual_env_jina_flash_attn_uses_dedicated_hook_and_fingerprint(
    tmp_path, monkeypatch
):
    import xinference.core.virtual_env_manager as virtual_env_manager_module

    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "jina-venv")
    os.makedirs(manager.env_path)
    base_packages = ["pkgA==1.0.0", "flash-attn==2.8.3.post1+cvte1"]
    hook_calls = []

    monkeypatch.setattr(
        virtual_env_manager_module,
        "apply_flash_attn_wheel_post_install",
        lambda *args, cancel_event: hook_calls.append(args),
    )
    monkeypatch.setattr(
        WorkerActor, "_is_cuda_device_available", staticmethod(lambda: True)
    )

    first_settings = VirtualEnvSettings(
        packages=base_packages,
        inherit_pip_config=False,
        find_links=["/wheels/jina"],
    )
    for _ in range(2):
        WorkerActor._prepare_virtual_env(
            manager,
            first_settings,
            None,
            model_engine=None,
            model_name="jina-embeddings-v3",
        )

    changed_settings = VirtualEnvSettings(
        packages=["pkgA==1.0.0", "flash-attn==2.8.4"],
        inherit_pip_config=False,
        find_links=["/wheels/jina"],
    )
    WorkerActor._prepare_virtual_env(
        manager,
        changed_settings,
        None,
        model_engine=None,
        model_name="jina-embeddings-v3",
    )

    assert [call[0] for call in manager.calls] == [
        ["pkgA==1.0.0"],
        ["pkgA==1.0.0"],
    ]
    assert [call[1] for call in hook_calls] == [
        ["flash-attn==2.8.3.post1+cvte1"],
        ["flash-attn==2.8.4"],
    ]
    assert hook_calls[0][3]["find_links"] == ["/wheels/jina"]
    assert hook_calls[0][4] is True
    assert os.path.exists(os.path.join(manager.env_path, ".xinference_setup_done"))


@pytest.mark.parametrize("engine", ["PyTorch", "SGLang"])
def test_prepare_virtual_env_groovamusic_routes_only_sglang_flash_attn_to_hook(
    tmp_path, monkeypatch, engine
):
    from xinference.core import virtual_env_manager

    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "groovamusic-venv")
    os.makedirs(manager.env_path)
    install_order = []
    install = manager.install_packages

    def install_packages(packages, **kwargs):
        install_order.append("regular")
        install(packages, **kwargs)

    def install_wheel(model_name, packages, venv_manager, conf, cuda, **kwargs):
        install_order.append("wheel")
        assert model_name == "GroovaMusic"
        assert venv_manager is manager
        assert conf["find_links"] == ["/wheels/groovamusic"]
        assert packages == (["flash-attn==2.8.3.post1"] if engine == "SGLang" else [])
        assert cuda == (engine == "SGLang")

    monkeypatch.setattr(manager, "install_packages", install_packages)
    monkeypatch.setattr(
        virtual_env_manager, "apply_flash_attn_wheel_post_install", install_wheel
    )
    monkeypatch.setattr(
        WorkerActor, "_is_cuda_device_available", staticmethod(lambda: True)
    )

    WorkerActor._prepare_virtual_env(
        manager,
        VirtualEnvSettings(
            packages=["pkgA==1.0.0", 'flash-attn==2.8.3.post1 ; #engine# == "SGLang"'],
            inherit_pip_config=False,
            find_links=["/wheels/groovamusic"],
        ),
        None,
        model_engine=engine,
        model_name="GroovaMusic",
        model_format="pytorch",
    )

    assert "pkgA==1.0.0" in manager.calls[0][0]
    assert not any(package.startswith("flash-attn") for package in manager.calls[0][0])
    assert install_order == ["regular", "wheel"]


def test_prepare_virtual_env_other_model_keeps_flash_attn_in_regular_install(
    tmp_path, monkeypatch
):
    import xinference.core.virtual_env_manager as virtual_env_manager_module

    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "other-venv")
    os.makedirs(manager.env_path)
    hook_calls = []
    monkeypatch.setattr(
        virtual_env_manager_module,
        "apply_flash_attn_wheel_post_install",
        lambda *args, cancel_event: hook_calls.append(args),
    )

    WorkerActor._prepare_virtual_env(
        manager,
        VirtualEnvSettings(
            packages=["pkgA==1.0.0", "flash-attn==2.8.3.post1+cvte1"],
            inherit_pip_config=False,
        ),
        None,
        model_engine=None,
        model_name="another-model",
    )

    assert manager.calls[0][0] == [
        "pkgA==1.0.0",
        "flash-attn==2.8.3.post1+cvte1",
    ]
    assert hook_calls[0][0] == "another-model"
    assert hook_calls[0][1] == []


def test_prepare_virtual_env_inherit_pip_config(monkeypatch):
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(packages=["pkgA==1.0.0"], inherit_pip_config=True)

    monkeypatch.setattr(
        "xinference.core.worker.get_pip_config_args",
        lambda: {"index_url": "https://example.invalid/simple"},
    )

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        None,
        model_engine="mlx",
    )

    assert len(manager.calls) == 1
    _, kwargs = manager.calls[0]
    assert kwargs["index_url"] == "https://example.invalid/simple"


def test_prepare_virtual_env_normal_pip_mirror_keeps_direct_wheel(monkeypatch):
    manager = DummyVirtualEnvManager()
    direct_wheel = "https://example.invalid/" "pkg-1.0.0-py3-none-any.whl"
    settings = VirtualEnvSettings(
        packages=[direct_wheel],
        inherit_pip_config=False,
        index_url="https://pypi-mirror.example/simple",
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False
    )

    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine=None)

    packages, _ = manager.calls[0]
    assert packages == [direct_wheel]


def test_prepare_virtual_env_direct_reference_disables_skip_installed(monkeypatch):
    manager = DummyVirtualEnvManager()
    direct_reference = "mlx-video @ git+https://github.com/Blaizzy/mlx-video.git@abcdef"
    settings = VirtualEnvSettings(
        packages=[direct_reference],
        inherit_pip_config=False,
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED", True
    )

    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine="mlx")

    packages, kwargs = manager.calls[0]
    assert packages == [direct_reference]
    assert kwargs["skip_installed"] is False


@pytest.mark.parametrize(
    "model_engine,skip_installed", [("MLX", False), ("sglang", True)]
)
def test_prepare_virtual_env_resolves_mlx_torchvision_with_torch(
    monkeypatch, model_engine, skip_installed
):
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["mlx-vlm>=0.8.5", "torchvision>=0.22"],
        inherit_pip_config=False,
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED", True
    )

    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine=model_engine)

    packages, kwargs = manager.calls[0]
    assert packages == settings.packages
    assert kwargs["skip_installed"] is skip_installed


@pytest.mark.parametrize(
    "direct_reference",
    [
        "package @ hg+https://example.invalid/repo",
        "package @ svn+ssh://example.invalid/repo",
        "package @ bzr+https://example.invalid/repo",
        'package @ file:///tmp/package ; python_version >= "3.10"',
    ],
)
def test_prepare_virtual_env_all_direct_references_disable_skip_installed(
    monkeypatch, direct_reference
):
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(packages=[direct_reference], inherit_pip_config=False)
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED", True
    )

    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine="mlx")

    packages, kwargs = manager.calls[0]
    assert packages == [direct_reference]
    assert kwargs["skip_installed"] is False


def test_prepare_virtual_env_offline_mirror_rewrites_direct_wheel(monkeypatch):
    manager = DummyVirtualEnvManager()
    direct_wheel = "https://example.invalid/" "pkg-1.0.0-py3-none-any.whl"
    settings = VirtualEnvSettings(
        packages=[direct_wheel],
        inherit_pip_config=False,
        index_url="http://xinference-pypiserver:8080/simple",
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True
    )

    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine=None)

    packages, _ = manager.calls[0]
    assert packages == ["pkg==1.0.0"]


def test_prepare_virtual_env_offline_mirror_rejects_git_source(monkeypatch):
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["diffusers @ git+https://github.com/huggingface/diffusers"],
        inherit_pip_config=False,
        index_url="http://xinference-pypiserver:8080/simple",
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True
    )

    with pytest.raises(ValueError, match="non-wheel direct references"):
        WorkerActor._prepare_virtual_env(manager, settings, None, model_engine=None)

    assert manager.calls == []


@pytest.mark.parametrize(
    "direct_reference",
    [
        "package @ hg+https://example.invalid/repo",
        "package @ svn+ssh://example.invalid/repo",
        "package @ bzr+https://example.invalid/repo",
    ],
)
def test_prepare_virtual_env_offline_mirror_rejects_remote_vcs(
    monkeypatch, direct_reference
):
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=[direct_reference],
        inherit_pip_config=False,
        index_url="http://xinference-pypiserver:8080/simple",
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True
    )

    with pytest.raises(ValueError, match="non-wheel direct references"):
        WorkerActor._prepare_virtual_env(manager, settings, None, model_engine="mlx")

    assert manager.calls == []


def test_prepare_virtual_env_offline_allows_local_file_reference(monkeypatch):
    manager = DummyVirtualEnvManager()
    direct_reference = "package @ file:///tmp/package"
    settings = VirtualEnvSettings(
        packages=[direct_reference],
        inherit_pip_config=False,
        index_url="http://xinference-pypiserver:8080/simple",
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED", True
    )

    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine="mlx")

    packages, kwargs = manager.calls[0]
    assert packages == [direct_reference]
    assert kwargs["skip_installed"] is False


def test_prepare_virtual_env_offline_sglang_engine_dispatch(monkeypatch):
    manager = DummyVirtualEnvManager()
    private_index = "http://xinference-pypiserver:8080/simple"
    settings = VirtualEnvSettings(
        packages=["#sglang_dependencies#"],
        inherit_pip_config=False,
        index_url=private_index,
        extra_index_url=private_index,
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True
    )
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")
    monkeypatch.setattr("xinference.core.utils.platform.machine", lambda: "x86_64")
    monkeypatch.setattr(
        "xinference.core.worker.get_engine_critical_dependency_specs",
        lambda *_args, **_kwargs: [],
    )

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        None,
        model_engine="sglang",
    )

    packages, kwargs = manager.calls[0]
    assert "sglang>=0.5.6" in packages
    assert "sgl_kernel==0.3.21+cu130" in packages
    assert "sgl_kernel" not in packages
    assert all("github.com/sgl-project" not in package for package in packages)
    assert kwargs["index_url"] == private_index
    assert kwargs["extra_index_url"] == private_index
    assert kwargs["engine"] == "sglang"


def test_prepare_virtual_env_native_llama_cpp_keeps_python_index(monkeypatch):
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=[
            'qwen-asr==0.0.6 ; #engine# == "llama.cpp"',
            'xllamacpp>=0.2.6 ; #engine# == "other"',
        ],
        inherit_pip_config=False,
        index_url="https://pypi.org/simple",
    )
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")
    monkeypatch.setattr(WorkerActor, "_is_cuda_device_available", lambda: True)
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", False
    )
    WorkerActor._prepare_virtual_env(manager, settings, None, model_engine="llama.cpp")
    packages, kwargs = manager.calls[0]
    assert packages == ["qwen-asr==0.0.6"]
    assert kwargs["index_url"] == settings.index_url


def test_prepare_virtual_env_offline_llama_cpp_warns_cpu_fallback(monkeypatch, caplog):
    manager = DummyVirtualEnvManager()
    private_index = "http://xinference-pypiserver:8080/simple"
    settings = VirtualEnvSettings(
        packages=["xllamacpp>=0.2.6"],
        inherit_pip_config=False,
        index_url=private_index,
        extra_index_url=private_index,
    )
    monkeypatch.setattr(
        "xinference.core.worker.XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True
    )
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")
    monkeypatch.setattr(WorkerActor, "_is_cuda_device_available", lambda: True)
    monkeypatch.setattr(
        "xinference.core.worker.get_engine_critical_dependency_specs",
        lambda *_args, **_kwargs: [],
    )

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        None,
        model_engine="llama.cpp",
    )

    packages, kwargs = manager.calls[0]
    assert packages == ["xllamacpp>=0.2.6"]
    assert kwargs["index_url"] == private_index
    assert "installing the CPU build" in caplog.text


def test_prepare_virtual_env_pins_missing_breeze_torchcodec(monkeypatch):
    from importlib import metadata

    original_version = metadata.version

    def version(name):
        if name == "torchcodec":
            raise metadata.PackageNotFoundError(name)
        if name == "torch":
            return "2.9.1+cu128"
        return original_version(name)

    monkeypatch.setattr(metadata, "version", version)
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["#system_torch#", "#system_torchcodec#"],
        inherit_pip_config=False,
    )
    WorkerActor._prepare_virtual_env(
        manager, settings, None, model_engine="PyTorch", model_name="Breeze-TTS-2"
    )
    packages, _ = manager.calls[0]
    assert "torchcodec>=0.8,<0.10" in packages
    assert "#system_torchcodec#" not in packages
    assert "#system_torch#" in packages


def test_prepare_virtual_env_keeps_system_markers():
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["pkgA==1.0.0", "#system_torch#", "#system_numpy#"],
        inherit_pip_config=False,
    )

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        ["pkgB==2.0.0", "#system_torchaudio#"],
        model_engine=None,
    )

    assert len(manager.calls) == 1
    packages, _ = manager.calls[0]
    assert packages == [
        "pkgA==1.0.0",
        "#system_torch#",
        "#system_numpy#",
        "pkgB==2.0.0",
        "#system_torchaudio#",
    ]


def test_prepare_virtual_env_system_torch_respects_configured_extra_index(monkeypatch):
    # Regression test: an explicitly configured extra index (e.g. an
    # offline/private mirror inherited from pip config) must not be overridden
    # by the auto-configured public CUDA wheel index when the package list
    # contains a #system_torch# marker — uv treats an unreachable extra index
    # as fatal, breaking air-gapped deployments.
    import importlib.metadata

    from ..virtual_env_manager import PYTORCH_PACKAGES

    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["#system_torch#"],
        inherit_pip_config=True,
    )

    private_index = "http://pypiserver:8080/simple"
    monkeypatch.setattr(
        "xinference.core.worker.get_pip_config_args",
        lambda: {"index_url": private_index, "extra_index_url": private_index},
    )
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda name: "2.9.0+cu130" if name in PYTORCH_PACKAGES else real_version(name),
    )
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        None,
        model_engine="vllm",
    )

    assert len(manager.calls) == 1
    _, kwargs = manager.calls[0]
    assert kwargs["index_url"] == private_index
    assert "download.pytorch.org" not in str(kwargs["extra_index_url"])
    assert kwargs["extra_index_url"] == private_index


def test_prepare_virtual_env_system_torch_injects_cuda_index_by_default(monkeypatch):
    # Without any explicitly configured index, the auto-configured CUDA wheel
    # index keeps being injected for #system_torch# (default online behavior).
    import importlib.metadata

    from ..virtual_env_manager import PYTORCH_CUDA_WHEEL_URLS, PYTORCH_PACKAGES

    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=["#system_torch#"],
        inherit_pip_config=False,
    )

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda name: "2.9.0+cu130" if name in PYTORCH_PACKAGES else real_version(name),
    )
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        None,
        model_engine=None,
    )

    assert len(manager.calls) == 1
    _, kwargs = manager.calls[0]
    assert kwargs["extra_index_url"] == [PYTORCH_CUDA_WHEEL_URLS["cu130"]]


@pytest.mark.parametrize(
    "model_name", ["Nemotron-3.5-Rerank-8B", "Nemotron-3.5-Rerank-1B-BF16"]
)
@pytest.mark.parametrize("engine", ["transformers", "sentence_transformers"])
def test_prepare_nemotron_rerank_bf16_upgrades_old_torch_stack(
    monkeypatch, tmp_path, model_name, engine
):
    from importlib import metadata

    from ...model.rerank.rerank_family import match_rerank

    family = match_rerank(model_name, download_hub="huggingface")
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    installed = {
        "torch": "2.7.1+cu128",
        "torchvision": "0.22.1+cu128",
        "torchaudio": "2.7.1+cu128",
    }
    real_version = metadata.version
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: installed[name] if name in installed else real_version(name),
    )
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: {})
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "12.8")

    WorkerActor._prepare_virtual_env(
        manager, family.virtualenv, None, model_engine=engine, model_name=model_name
    )

    [(packages, _)] = manager.calls
    assert "transformers==5.20.0" in packages
    assert "torch>=2.8.0" in packages
    assert "torchvision>=0.23.0" in packages
    assert "torchaudio>=2.8.0" in packages
    assert "#system_torch#" not in packages
    assert "#system_torchvision#" not in packages
    assert "#system_torchaudio#" not in packages


@pytest.mark.parametrize(
    "model_name", ["Nemotron-3.5-Rerank-1B-NVFP4", "Nemotron-3.5-Rerank-8B-NVFP4"]
)
def test_prepare_nemotron_rerank_nvfp4_keeps_private_mirror(
    monkeypatch, tmp_path, model_name
):
    from ...model.rerank.rerank_family import match_rerank

    family = match_rerank(model_name, download_hub="huggingface")
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    mirror = "http://pypiserver:8080/simple"
    monkeypatch.setattr(
        worker_module,
        "get_pip_config_args",
        lambda: {"index_url": mirror, "extra_index_url": mirror},
    )
    monkeypatch.setattr(worker_module, "XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL", True)
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")

    WorkerActor._prepare_virtual_env(
        manager, family.virtualenv, None, model_engine="vllm", model_name=model_name
    )

    [(packages, options)] = manager.calls
    assert "vllm==0.34.0" in packages
    assert options["index_url"] == mirror
    assert options["extra_index_url"] == mirror


@pytest.mark.parametrize(
    "cuda_version, expected_indexes",
    [
        ("12.8", ["https://flashinfer.ai/whl"]),
        (
            "13.0",
            ["https://download.pytorch.org/whl/cu130", "https://flashinfer.ai/whl"],
        ),
        ("13.2", ["https://flashinfer.ai/whl"]),
        (None, ["https://flashinfer.ai/whl"]),
    ],
)
def test_prepare_paddleocr_vl_vllm_preserves_flashinfer_index(
    monkeypatch, tmp_path, cuda_version, expected_indexes
):
    from ...model.image.core import match_diffusion

    spec = match_diffusion("PaddleOCR-VL-1.8", "huggingface")
    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: {})
    monkeypatch.setattr(
        "xoscar.virtualenv.platform.get_cuda_version", lambda: cuda_version
    )

    WorkerActor._prepare_virtual_env(
        manager, spec.virtualenv, None, model_engine="vllm", model_name=spec.model_name
    )

    [(packages, options)] = manager.calls
    assert "flashinfer-cubin==0.7.3" in packages
    assert options["extra_index_url"] == expected_indexes
    assert options["index_strategy"] == "unsafe-best-match"


@pytest.mark.parametrize(
    "engine,cuda_version,index_suffix",
    [
        ("transformers", "13.0", "cu130"),
        ("SGLang-Omni", "13.0", "cu128"),
        ("SGLang-Omni", "12.8", "cu128"),
        ("SGLang-Omni", "12.6", None),
        ("SGLang-Omni", None, None),
    ],
)
def test_prepare_audio8_virtual_env_engine_indexes(
    monkeypatch, engine, cuda_version, index_suffix
):
    import importlib.metadata

    from ...model.audio.core import match_audio

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda name: "2.11.0+cu130" if name == "torch" else real_version(name),
    )
    monkeypatch.setattr(
        "xoscar.virtualenv.platform.get_cuda_version", lambda: cuda_version
    )
    spec = match_audio("Audio8-TTS-Realistic-0.6b", "huggingface")
    settings = spec.virtualenv.copy(deep=True)
    settings.inherit_pip_config = False
    manager = DummyVirtualEnvManager()
    WorkerActor._prepare_virtual_env(
        manager, settings, None, model_engine=engine, model_name=spec.model_name
    )
    packages, kwargs = manager.calls[0]
    expected = (
        [f"https://download.pytorch.org/whl/{index_suffix}"] if index_suffix else None
    )
    assert kwargs["extra_index_url"] == expected
    if engine == "SGLang-Omni":
        assert "torch==2.9.1+cu128" in packages
        assert "#system_torch#" not in packages
        assert kwargs["index_strategy"] == (
            "unsafe-best-match" if index_suffix else None
        )
    else:
        assert "#system_torch#" in packages
        assert not any("sglang" in package for package in packages)
    from ..virtual_env_manager import is_cuda_compatible

    assert not is_cuda_compatible(["https://download.pytorch.org/whl/cu128"], "13.0")


def test_prepare_virtual_env_expands_engine_dependencies_before_user_override():
    manager = DummyVirtualEnvManager()
    settings = VirtualEnvSettings(
        packages=['#vllm_dependencies# ; #engine# == "vllm"'],
        inherit_pip_config=False,
    )

    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        ["vllm==0.10.2"],
        model_engine="vllm",
    )

    assert len(manager.calls) == 1
    packages, _ = manager.calls[0]
    assert packages.count("vllm==0.10.2") == 1
    assert "vllm>=0.11.2" not in packages


def test_prepare_virtual_env_selects_transformers_packages_by_model_format():
    settings = VirtualEnvSettings(
        packages=['#transformers_dependencies# ; #engine# == "Transformers"'],
        inherit_pip_config=False,
    )

    # ``match_llm`` narrows model_specs to the selected spec. The request may
    # still omit model_format, so dependency selection must use that spec.
    model = SimpleNamespace(
        model_family=SimpleNamespace(model_specs=[SimpleNamespace(model_format="gptq")])
    )
    resolved_model_format = WorkerActor._resolve_virtualenv_model_format(model, None)
    assert resolved_model_format == "gptq"

    gptq_manager = DummyVirtualEnvManager()
    WorkerActor._prepare_virtual_env(
        gptq_manager,
        settings,
        None,
        model_engine="Transformers",
        model_format=resolved_model_format,
    )
    gptq_packages, _ = gptq_manager.calls[0]
    assert any(package.startswith("gptqmodel") for package in gptq_packages)
    assert "optimum" in gptq_packages
    assert "datasets>=3.4.0" in gptq_packages
    assert not any(package.startswith("autoawq") for package in gptq_packages)

    pytorch_manager = DummyVirtualEnvManager()
    WorkerActor._prepare_virtual_env(
        pytorch_manager,
        settings,
        None,
        model_engine="Transformers",
        model_format="pytorch",
    )
    pytorch_packages, _ = pytorch_manager.calls[0]
    assert pytorch_packages == ["transformers>=4.53.3", "accelerate>=0.28.0"]


@pytest.mark.asyncio
async def test_launch_embedding_model(setup_pool):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[i for i in range(4)],
    )

    # test embedding device candidates 1
    await worker.launch_builtin_model(
        "model_model_1", "mock_model_name", None, None, None, n_gpu=3
    )
    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert len(gpu_to_model_id) == 3

    await worker.launch_builtin_model(
        "model_model_2", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )

    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert "model_model_2" in gpu_to_model_id[3]

    # test terminate LLM model, then launch embedding model
    await worker.terminate_model("model_model_1")
    await worker.launch_builtin_model(
        "model_model_3", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )
    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert "model_model_3" in gpu_to_model_id[0]

    await worker.terminate_model("model_model_2")
    await worker.terminate_model("model_model_3")
    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert 0 not in gpu_to_model_id
    assert 3 not in gpu_to_model_id

    # test embedding device candidates 2
    await worker.launch_builtin_model(
        "model_model_1", "mock_model_name", None, None, None, n_gpu=2
    )

    await worker.launch_builtin_model(
        "model_model_2", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )

    await worker.launch_builtin_model(
        "model_model_3", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )
    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert "model_model_2" in gpu_to_model_id[2]
    assert "model_model_3" in gpu_to_model_id[3]

    await worker.launch_builtin_model(
        "model_model_4", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )
    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert "model_model_4" in gpu_to_model_id[0]

    for i in range(1, 5):
        await worker.terminate_model(f"model_model_{i}")
    gpu_to_model_id = await worker.get_gpu_to_model_uid()
    assert len(gpu_to_model_id) == 0


@pytest.mark.asyncio
async def test_launch_model_with_gpu_idx(setup_pool):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[i for i in range(4)],
    )
    assert (await xo.actor_ref(addr, WorkerActor.default_uid())).uid == b"worker"

    # test normal model
    await worker.launch_builtin_model(
        "normal_model_model_1", "mock_model_name", None, None, None, "LLM", n_gpu=1
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 1
    assert 0 in llm_info

    await worker.launch_builtin_model(
        "model_model_2", "mock_model_name", None, None, None, "LLM", gpu_idx=[0]
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 1
    assert 0 in llm_info

    user_specified_info = await worker.get_user_specified_gpu_to_model_uids()
    assert len(user_specified_info) == 1
    assert 0 in user_specified_info
    assert len(user_specified_info[0]) == 1
    assert list(user_specified_info[0])[0][0] == "model_model_2"
    assert list(user_specified_info[0])[0][1] == "LLM"

    # test vllm model
    await worker.launch_builtin_model(
        "vllm_model_model_3", "mock_model_name", None, None, None, "LLM", n_gpu=1
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 2
    assert 0 in llm_info
    assert 1 in llm_info

    # Force single-replica mode to verify conflict handling on occupied GPU.
    await worker.set_allow_multi_replica_per_gpu(False)
    with pytest.raises(RuntimeError):
        await worker.launch_builtin_model(
            "model_model_4", "mock_model_name", None, None, None, "LLM", gpu_idx=[1]
        )
    await worker.set_allow_multi_replica_per_gpu(True)

    await worker.launch_builtin_model(
        "model_model_4", "mock_model_name", None, None, None, "LLM", gpu_idx=[2]
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 2
    assert 0 in llm_info
    assert 1 in llm_info

    user_specified_info = await worker.get_user_specified_gpu_to_model_uids()
    assert len(user_specified_info) == 2
    assert 0 in user_specified_info
    assert 2 in user_specified_info
    assert len(user_specified_info[2]) == 1
    assert list(user_specified_info[2])[0][0] == "model_model_4"
    assert list(user_specified_info[2])[0][1] == "LLM"

    # then launch a LLM without gpu_idx
    await worker.launch_builtin_model(
        "normal_model_model_5", "mock_model_name", None, None, None, "LLM", n_gpu=1
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 3
    assert 0 in llm_info
    assert 1 in llm_info
    assert 3 in llm_info

    # launch without gpu_idx again, should reuse the least loaded GPU
    await worker.launch_builtin_model(
        "normal_model_model_6", "mock_model_name", None, None, None, "LLM", n_gpu=1
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 4

    #  test terminate and cleanup
    await worker.terminate_model("normal_model_model_1")
    await worker.terminate_model("model_model_2")
    await worker.terminate_model("vllm_model_model_3")
    await worker.terminate_model("model_model_4")
    await worker.terminate_model("normal_model_model_5")
    await worker.terminate_model("normal_model_model_6")

    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 0

    user_specified_info = await worker.get_user_specified_gpu_to_model_uids()
    for idx, model_infos in user_specified_info.items():
        assert len(model_infos) == 0

    # next, test with embedding models
    await worker.launch_builtin_model(
        "embedding_1", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 1
    assert 0 in llm_info

    await worker.launch_builtin_model(
        "vllm_mock_model_2", "mock_model_name", None, None, None, "LLM", gpu_idx=[0]
    )
    llm_info = await worker.get_gpu_to_model_uid()
    assert len(llm_info) == 1
    assert 0 in llm_info

    user_specified_info = await worker.get_user_specified_gpu_to_model_uids()
    assert len(user_specified_info[0]) == 1
    assert list(user_specified_info[0])[0][0] == "vllm_mock_model_2"
    assert list(user_specified_info[0])[0][1] == "LLM"

    # launch should reuse all GPUs starting from the least loaded ones
    await worker.launch_builtin_model(
        "normal_mock_model_3", "mock_model_name", None, None, None, "LLM", n_gpu=4
    )

    await worker.launch_builtin_model(
        "embedding_3", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )
    await worker.launch_builtin_model(
        "rerank_4", "mock_model_name", None, None, None, "rerank", gpu_idx=[0]
    )
    await worker.launch_builtin_model(
        "embedding_5", "mock_model_name", None, None, None, "embedding", n_gpu=1
    )
    await worker.launch_builtin_model(
        "rerank_6", "mock_model_name", None, None, None, "rerank", n_gpu=1
    )
    await worker.launch_builtin_model(
        "rerank_7", "mock_model_name", None, None, None, "rerank", n_gpu=1
    )
    user_specified_info = await worker.get_user_specified_gpu_to_model_uids()
    llm_info = await worker.get_gpu_to_model_uid()
    all_models = set().union(*llm_info.values())
    assert {
        "embedding_1",
        "embedding_3",
        "embedding_5",
        "rerank_6",
        "rerank_7",
    } <= all_models
    # GPU0 has user-specified vLLM plus rerank_4, so two entries expected there
    assert len(user_specified_info[0]) == 2

    # cleanup
    await worker.terminate_model("embedding_1")
    await worker.terminate_model("vllm_mock_model_2")
    await worker.terminate_model("normal_mock_model_3")
    await worker.terminate_model("embedding_3")
    await worker.terminate_model("rerank_4")
    await worker.terminate_model("embedding_5")
    await worker.terminate_model("rerank_6")
    await worker.terminate_model("rerank_7")

    user_specified_info = await worker.get_user_specified_gpu_to_model_uids()
    llm_info = await worker.get_gpu_to_model_uid()
    for info in [llm_info, user_specified_info]:
        for dev, details in info.items():
            assert len(details) == 0


class _FakeChild:
    def __init__(self, pid: int):
        self.pid = pid


class _FakeProcess:
    """Stand-in for psutil.Process exposing a preset recursive children map."""

    _children_map: dict = {}

    def __init__(self, pid: int):
        self._pid = pid

    def children(self, recursive: bool = False):
        return [_FakeChild(p) for p in self._children_map.get(self._pid, [])]


async def _make_gpu_worker(pool, cuda_devices=(0, 1)):
    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=pool.external_address,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=list(cuda_devices),
    )
    sup = DummySupervisorRef()
    await worker.set_supervisor_ref_for_test(sup)
    return worker, sup


def _patch_gpu_sources(
    monkeypatch, gpu_mem, children_map=None, calls=None, error=None, node_info=None
):
    import psutil

    def _fake_get_per_process_gpu_memory(*, strict=False):
        if calls is not None:
            calls.append(("called", strict))
        if error is not None:
            raise error
        return gpu_mem

    monkeypatch.setattr(
        "xinference.core.worker.gather_node_info", lambda: node_info or {}
    )
    monkeypatch.setattr(
        "xinference.device_utils.get_per_process_gpu_memory",
        _fake_get_per_process_gpu_memory,
    )
    _FakeProcess._children_map = children_map or {}
    monkeypatch.setattr(psutil, "Process", _FakeProcess)


def _fake_pynvml(*, init_error=None, process_error=None):
    class NVMLError(Exception):
        pass

    def nvml_init():
        if init_error is not None:
            raise init_error

    def get_processes(_handle):
        if process_error is not None:
            raise process_error
        return []

    return SimpleNamespace(
        NVMLError=NVMLError,
        nvmlInit=nvml_init,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda _index: object(),
        nvmlDeviceGetComputeRunningProcesses=get_processes,
    )


def test_get_per_process_gpu_memory_strict_distinguishes_empty_from_failure(
    monkeypatch,
):
    from xinference.device_utils import get_per_process_gpu_memory

    fake = _fake_pynvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert get_per_process_gpu_memory(strict=True) == {}

    nvml_error = fake.NVMLError("driver unavailable")
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(init_error=nvml_error))
    with pytest.raises(type(nvml_error), match="driver unavailable"):
        get_per_process_gpu_memory(strict=True)

    # Preserve the historical non-strict compatibility behavior.
    assert get_per_process_gpu_memory() == {}


@pytest.mark.asyncio
async def test_report_status_attributes_gpu_by_subpool_pids(setup_pool, monkeypatch):
    # Scenario 4: multi-card multi-replica LLM. Each replica's GPU holders are
    # its registered secondary sub-pool PIDs; same card shared, no cross/double.
    worker, sup = await _make_gpu_worker(setup_pool)
    await worker.set_gpu_attribution_tables_for_test(
        pid={}, subpool={"A": {100, 101}, "B": {200, 201}}, total_devices=[0, 1]
    )
    _patch_gpu_sources(
        monkeypatch,
        gpu_mem={
            100: {0: 1000},
            101: {1: 1000},
            200: {0: 500},
            201: {1: 500},
        },
    )

    await worker.report_status()

    status = sup.report_worker_status_calls[-1][1]
    assert status["model_gpu_memory"]["A"] == {0: 1000, 1: 1000}
    assert status["model_gpu_memory"]["B"] == {0: 500, 1: 500}


@pytest.mark.asyncio
async def test_report_status_attributes_gpu_via_recursive_children(
    setup_pool, monkeypatch
):
    # Scenario 1/2: single-card vLLM. GPU is held by the forked EngineCore, a
    # recursive child of the primary sub-pool PID -- not registered directly.
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={}, subpool={"A": {100}}, total_devices=[0]
    )
    _patch_gpu_sources(
        monkeypatch,
        gpu_mem={555: {0: 2000}},  # only the EngineCore holds GPU memory
        children_map={100: [555]},
    )

    await worker.report_status()

    status = sup.report_worker_status_calls[-1][1]
    assert status["model_gpu_memory"]["A"] == {0: 2000}


@pytest.mark.asyncio
async def test_report_status_replicas_do_not_cross_or_double_count(
    setup_pool, monkeypatch
):
    # Same-card concurrent replicas: disjoint PID sets attribute independently;
    # a PID is counted once within a replica even if it appears via own_pid too.
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={"A": 100},  # own_pid overlaps subpool set -> must not double count
        subpool={"A": {100}, "B": {200}},
        total_devices=[0],
    )
    _patch_gpu_sources(
        monkeypatch,
        gpu_mem={100: {0: 700}, 200: {0: 300}},
    )

    await worker.report_status()

    status = sup.report_worker_status_calls[-1][1]
    assert status["model_gpu_memory"]["A"] == {0: 700}
    assert status["model_gpu_memory"]["B"] == {0: 300}


@pytest.mark.asyncio
async def test_report_status_ignores_none_subpool_pid(setup_pool, monkeypatch):
    import psutil

    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={}, subpool={"A": {None, 100}}, total_devices=[0]
    )
    _patch_gpu_sources(monkeypatch, gpu_mem={100: {0: 512}})
    fake_process = psutil.Process
    expanded_pids = []

    def record_process(pid):
        assert pid is not None
        expanded_pids.append(pid)
        return fake_process(pid)

    monkeypatch.setattr(psutil, "Process", record_process)

    await worker.report_status()

    assert expanded_pids == [100]
    assert sup.report_worker_status_calls[-1][1]["model_gpu_memory"] == {"A": {0: 512}}


@pytest.mark.asyncio
async def test_report_status_tolerates_zombie_process_during_pid_expansion(
    setup_pool, monkeypatch
):
    import psutil

    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={"A": 100}, subpool={"A": {100}}, total_devices=[0]
    )
    _patch_gpu_sources(monkeypatch, gpu_mem={})

    def raise_zombie(_pid):
        raise psutil.ZombieProcess(100)

    monkeypatch.setattr(psutil, "Process", raise_zombie)

    await worker.report_status()

    assert sup.report_worker_status_calls[-1][1]["model_gpu_memory"] == {}


@pytest.mark.asyncio
async def test_report_status_skips_gpu_collection_when_cpu_only(
    setup_pool, monkeypatch
):
    # No GPU devices -> the guard skips NVML entirely; no model_gpu_memory key.
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[])
    await worker.set_gpu_attribution_tables_for_test(
        pid={"A": 100}, subpool={"A": {100}}, total_devices=[]
    )
    calls: list = []
    _patch_gpu_sources(monkeypatch, gpu_mem={100: {0: 1000}}, calls=calls)

    await worker.report_status()

    status = sup.report_worker_status_calls[-1][1]
    assert "model_gpu_memory" not in status
    assert calls == []  # NVML never queried on CPU-only worker


@pytest.mark.asyncio
async def test_report_status_publishes_explicit_empty_gpu_snapshot(
    setup_pool, monkeypatch
):
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={}, subpool={}, total_devices=[0]
    )
    calls: list = []
    _patch_gpu_sources(monkeypatch, gpu_mem={}, calls=calls)

    await worker.report_status()

    status = sup.report_worker_status_calls[-1][1]
    assert status["model_gpu_memory"] == {}
    assert calls == [("called", True)]


@pytest.mark.asyncio
async def test_report_status_omits_gpu_snapshot_on_collection_failure(
    setup_pool, monkeypatch
):
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={"A": 100}, subpool={"A": {100}}, total_devices=[0]
    )
    _patch_gpu_sources(
        monkeypatch,
        gpu_mem={},
        error=RuntimeError("NVML unavailable"),
        node_info={"cpu": "ok"},
    )

    await worker.report_status()

    status = sup.report_worker_status_calls[-1][1]
    assert status == {"cpu": "ok"}


@pytest.mark.asyncio
async def test_report_status_omits_ambiguous_gpu_pid_ownership(setup_pool, monkeypatch):
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={}, subpool={"A": {100}, "B": {100}}, total_devices=[0]
    )
    _patch_gpu_sources(monkeypatch, gpu_mem={100: {0: 1000}})

    await worker.report_status()

    assert "model_gpu_memory" not in sup.report_worker_status_calls[-1][1]


def test_refresh_model_subpool_pids_replaces_stale_pid():
    class _Process:
        def __init__(self, pid):
            self.pid = pid

    worker = SimpleNamespace(
        _main_pool=SimpleNamespace(
            sub_processes={"pool-a": _Process(200), "pool-b": _Process(300)}
        ),
        _model_uid_to_subpool_addresses={"A": {"pool-a", "pool-b"}},
        _model_uid_to_subpool_pids={"A": {100}},
    )

    WorkerActor._refresh_model_subpool_pids(worker)  # type: ignore[arg-type]

    assert worker._model_uid_to_subpool_pids == {"A": {200, 300}}


def test_refresh_model_subpool_pids_preserves_snapshot_when_address_unresolved():
    worker = SimpleNamespace(
        _main_pool=SimpleNamespace(sub_processes={}),
        _model_uid_to_subpool_addresses={"A": {"pool-a"}},
        _model_uid_to_subpool_pids={"A": {100}},
    )

    with pytest.raises(RuntimeError, match="ownership is incomplete"):
        WorkerActor._refresh_model_subpool_pids(worker)  # type: ignore[arg-type]

    assert worker._model_uid_to_subpool_pids == {"A": {100}}


@pytest.mark.asyncio
async def test_report_status_omits_snapshot_when_subpool_address_unresolved(
    setup_pool, monkeypatch
):
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_gpu_attribution_tables_for_test(
        pid={},
        subpool={"A": {100}},
        subpool_addresses={"A": {"missing-pool"}},
        total_devices=[0],
    )
    calls = []
    _patch_gpu_sources(monkeypatch, gpu_mem={100: {0: 1000}}, calls=calls)

    await worker.report_status()

    assert "model_gpu_memory" not in sup.report_worker_status_calls[-1][1]
    assert calls == []


@pytest.mark.asyncio
async def test_report_status_uses_refreshed_subpool_pid(setup_pool, monkeypatch):
    worker, sup = await _make_gpu_worker(setup_pool, cuda_devices=[0])
    await worker.set_subpool_process_pid_for_test("dynamic-pool", 200)
    await worker.set_gpu_attribution_tables_for_test(
        pid={},
        subpool={"A": {100}},
        subpool_addresses={"A": {"dynamic-pool"}},
        total_devices=[0],
    )
    _patch_gpu_sources(monkeypatch, gpu_mem={200: {0: 2048}})

    try:
        await worker.report_status()

        status = sup.report_worker_status_calls[-1][1]
        assert status["model_gpu_memory"] == {"A": {0: 2048}}
    finally:
        await worker.remove_subpool_process_for_test("dynamic-pool")


@pytest.mark.asyncio
async def test_launch_semaphore_default(setup_pool):
    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[0],
    )

    # Semaphore initialized in __init__, default value 5
    assert await worker.get_launch_semaphore_value() == 5
    assert await worker.get_launch_active_count() == 0
    assert await worker.get_launch_waiting_count() == 0


@pytest.mark.asyncio
async def test_launch_semaphore_env_override(setup_pool, monkeypatch):
    monkeypatch.setattr("xinference.core.worker.XINFERENCE_MAX_CONCURRENT_LAUNCHES", 2)

    pool = setup_pool
    addr = pool.external_address

    worker: xo.ActorRefType["MockWorkerActor"] = await xo.create_actor(  # type: ignore
        MockWorkerActor,
        address=addr,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=pool,
        cuda_devices=[0],
    )

    assert await worker.get_launch_semaphore_value() == 2


@pytest.mark.asyncio
async def test_launch_semaphore_concurrency():
    """Verify semaphore correctly limits concurrent launches."""
    max_concurrent = 2
    peak_concurrent = 0
    current_concurrent = 0

    sem = asyncio.Semaphore(max_concurrent)

    async def simulate_launch():
        nonlocal peak_concurrent, current_concurrent
        async with sem:
            current_concurrent += 1
            if current_concurrent > peak_concurrent:
                peak_concurrent = current_concurrent
            await asyncio.sleep(0.05)
            current_concurrent -= 1

    # Launch 6 concurrent tasks with semaphore limited to 2
    await asyncio.gather(*[simulate_launch() for _ in range(6)])

    assert peak_concurrent == max_concurrent


class _RecordingWorkerRef(DummyActorRef):
    """Worker ref that records terminate_model calls for rank0 eviction tests."""

    def __init__(self, address: str):
        super().__init__(address)
        self.terminated: List[str] = []

    async def terminate_model(self, model_uid: str):
        self.terminated.append(model_uid)


@pytest.mark.asyncio
async def test_cleanup_distributed_actors_terminates_rank0():
    """rank0 lives in its own subpool that a regular replica's OOM never
    terminates, so _cleanup_distributed_actors(terminate_rank0_on_worker=True)
    must RPC the worker to terminate it -- not merely drop the supervisor
    mapping (which would leak the rank0 actor/subpool)."""
    supervisor = SupervisorActor()
    rank0_ref = _RecordingWorkerRef("worker-1")
    supervisor._replica_model_uid_to_worker = {"model-x-rank0": rank0_ref}
    supervisor._collective_manager_mapping = {}
    supervisor._block_tracker_mapping = {}

    await supervisor._cleanup_distributed_actors(
        "model-x", terminate_rank0_on_worker=True
    )

    assert rank0_ref.terminated == ["model-x-rank0"]
    assert "model-x-rank0" not in supervisor._replica_model_uid_to_worker


@pytest.mark.asyncio
async def test_cleanup_distributed_actors_skips_rank0_rpc_when_false():
    """With terminate_rank0_on_worker=False the supervisor mapping is dropped
    but no terminate RPC is issued (the graceful caller already knows rank0 is
    gone)."""
    supervisor = SupervisorActor()
    rank0_ref = _RecordingWorkerRef("worker-1")
    supervisor._replica_model_uid_to_worker = {"model-x-rank0": rank0_ref}
    supervisor._collective_manager_mapping = {}
    supervisor._block_tracker_mapping = {}

    await supervisor._cleanup_distributed_actors(
        "model-x", terminate_rank0_on_worker=False
    )

    assert rank0_ref.terminated == []
    assert "model-x-rank0" not in supervisor._replica_model_uid_to_worker


@pytest.mark.asyncio
async def test_mark_replica_dead_last_replica_terminates_rank0():
    """End to end: when the single (last) replica of a Xavier model exhausts
    auto-recover, mark_replica_dead's last-replica branch must terminate the
    separate rank0 actor, drop its mapping, and keep the failure marker lit."""

    class _Info:
        model_name = "m"

    class _StatusGuard:
        async def get_instance_info(self, model_name=None, model_uid=None):
            return [_Info()]

        async def remove_replica_status(self, model_uid: str, replica_id: int):
            return 0  # last replica gone

        async def update_instance_info(self, model_uid: str, updates: dict):
            pass

    supervisor = SupervisorActor()
    supervisor._status_guard_ref = _StatusGuard()
    supervisor._collective_manager_mapping = {}
    supervisor._block_tracker_mapping = {}

    replica_ref = _RecordingWorkerRef("worker-1")
    rank0_ref = _RecordingWorkerRef("worker-1")
    replica_info = ReplicaInfo(replica=1, scheduler=itertools.cycle(range(1)))
    replica_info.active_replica_ids.append(0)
    replica_info.replica_to_worker_refs[0].append(replica_ref)
    supervisor._model_uid_to_replica_info = {"model-x": replica_info}
    replica_model_uid = "model-x-rep0"
    supervisor._replica_model_uid_to_worker = {
        replica_model_uid: replica_ref,
        "model-x-rank0": rank0_ref,
    }

    await supervisor.mark_replica_dead(replica_model_uid)

    # rank0 terminated on the worker and supervisor mapping dropped.
    assert rank0_ref.terminated == ["model-x-rank0"]
    assert "model-x-rank0" not in supervisor._replica_model_uid_to_worker
    # Dead replica evicted and model taken offline.
    assert "model-x" not in supervisor._model_uid_to_replica_info
    assert replica_model_uid not in supervisor._replica_model_uid_to_worker
    # Failure gauge marker stays lit (mark_replica_dead must not clear it).
    assert ("model-x", 0) in supervisor._unexpected_down_replicas


def test_wait_for_metrics_export_server_uses_blocking_queue_read():
    import queue
    from unittest.mock import MagicMock

    from ..worker import _wait_for_metrics_export_server

    address_queue = MagicMock(spec=queue.Queue)
    address_queue.get.return_value = ("127.0.0.1", 12345, "ignored")
    metrics_thread = MagicMock()

    assert _wait_for_metrics_export_server(metrics_thread, address_queue) == (
        "127.0.0.1",
        12345,
    )
    address_queue.get.assert_called_once_with(timeout=0.1)
    metrics_thread.is_alive.assert_not_called()


def test_wait_for_metrics_export_server_detects_early_thread_exit():
    import queue
    from unittest.mock import MagicMock

    from ..worker import _wait_for_metrics_export_server

    address_queue = MagicMock(spec=queue.Queue)
    address_queue.get.side_effect = queue.Empty
    metrics_thread = MagicMock()
    metrics_thread.is_alive.return_value = False

    with pytest.raises(
        RuntimeError, match="Metrics server thread exited before startup"
    ):
        _wait_for_metrics_export_server(metrics_thread, address_queue)

    address_queue.get.assert_called_once_with(timeout=0.1)
    metrics_thread.is_alive.assert_called_once_with()


def test_wait_for_metrics_export_server_times_out(monkeypatch):
    import queue
    from unittest.mock import MagicMock

    from ..worker import _wait_for_metrics_export_server

    address_queue = MagicMock(spec=queue.Queue)
    address_queue.get.side_effect = queue.Empty
    metrics_thread = MagicMock()
    metrics_thread.is_alive.return_value = True
    monotonic_values = iter((100.0, 101.0))
    monkeypatch.setattr(
        worker_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(monotonic_values)),
    )

    with pytest.raises(
        RuntimeError, match="Timed out waiting for metrics server startup"
    ):
        _wait_for_metrics_export_server(
            metrics_thread, address_queue, startup_timeout=1
        )

    address_queue.get.assert_called_once_with(timeout=0.1)
    metrics_thread.is_alive.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "transient RPC failure",
        "cannot schedule new futures after shutdown",
        "Executor shutdown has been called",
    ],
)
async def test_periodical_report_status_recovers_from_runtime_error(
    monkeypatch, message
):
    heartbeat_calls = 0
    report_calls = 0
    sleep_calls = 0

    class DummyWorker:
        async def heartbeat(self):
            nonlocal heartbeat_calls
            heartbeat_calls += 1
            if heartbeat_calls == 1:
                raise RuntimeError(message)

        async def report_status(self):
            nonlocal report_calls
            report_calls += 1
            raise asyncio.CancelledError

    async def fake_sleep(_interval):
        nonlocal sleep_calls
        sleep_calls += 1

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await WorkerActor._periodical_report_status(DummyWorker())  # type: ignore[arg-type]

    # The full report is due on the first loop and must still run even when
    # heartbeat fails. Its cancellation then stops the loop normally.
    assert heartbeat_calls == 1
    assert report_calls == 1
    assert sleep_calls == 0


@pytest.mark.asyncio
async def test_periodical_report_failure_does_not_stop_later_heartbeat(monkeypatch):
    heartbeat_calls = 0
    report_calls = 0
    sleep_calls = 0

    class DummyWorker:
        async def heartbeat(self):
            nonlocal heartbeat_calls
            heartbeat_calls += 1
            if heartbeat_calls == 2:
                raise asyncio.CancelledError

        async def report_status(self):
            nonlocal report_calls
            report_calls += 1
            raise RuntimeError("status upload failed")

    async def fake_sleep(_interval):
        nonlocal sleep_calls
        sleep_calls += 1

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    await WorkerActor._periodical_report_status(DummyWorker())  # type: ignore[arg-type]

    assert heartbeat_calls == 2
    assert report_calls == 1
    assert sleep_calls == 1


@pytest.mark.asyncio
async def test_heartbeat_failure_does_not_reset_full_status_cadence(monkeypatch):
    heartbeat_calls = 0
    report_heartbeats = []
    sleep_calls = 0

    class DummyWorker:
        async def heartbeat(self):
            nonlocal heartbeat_calls
            heartbeat_calls += 1
            if heartbeat_calls == 1:
                raise RuntimeError("heartbeat failed")
            if heartbeat_calls == 4:
                raise asyncio.CancelledError

        async def report_status(self):
            report_heartbeats.append(heartbeat_calls)

    async def fake_sleep(_interval):
        nonlocal sleep_calls
        sleep_calls += 1

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr("xinference.core.worker.XINFERENCE_STATUS_REPORT_MULTIPLIER", 2)

    await WorkerActor._periodical_report_status(DummyWorker())  # type: ignore[arg-type]

    assert report_heartbeats == [1, 3]
    assert sleep_calls == 3


def test_clear_supervisor_refs_does_not_remove_newer_reference():
    old_supervisor = DummySupervisorRef()
    new_supervisor = DummySupervisorRef()
    barrier = threading.Barrier(2)
    result = []

    class DummyWorker:
        _clear_supervisor_refs = WorkerActor._clear_supervisor_refs
        _ownership_metadata = WorkerActor._ownership_metadata
        _get_supervisor_ref_on_actor_loop = (
            WorkerActor._get_supervisor_ref_on_actor_loop
        )
        _clear_unregistered_supervisor_refs = (
            WorkerActor._clear_unregistered_supervisor_refs
        )

        def __init__(self):
            self._supervisor_ref_lock = threading.Lock()
            self._supervisor_ref = old_supervisor
            self._supervisor_ref_generation = 1
            self._registered = True
            self._status_guard_ref = object()
            self._event_collector_ref = object()
            self._cache_tracker_ref = object()
            self._progress_tracker_ref = object()

    worker = DummyWorker()

    def clear_old_reference():
        barrier.wait()
        result.append(
            worker._clear_supervisor_refs(expected_supervisor_ref=old_supervisor)
        )

    thread = threading.Thread(target=clear_old_reference)
    thread.start()
    with worker._supervisor_ref_lock:
        worker._supervisor_ref = new_supervisor
    barrier.wait()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert result == [False]
    assert worker._supervisor_ref is new_supervisor
    assert worker._registered is True


def test_clear_supervisor_refs_does_not_remove_newer_same_reference_generation():
    supervisor = DummySupervisorRef()
    barrier = threading.Barrier(2)
    result = []

    class DummyWorker:
        _clear_supervisor_refs = WorkerActor._clear_supervisor_refs
        _ownership_metadata = WorkerActor._ownership_metadata
        _get_supervisor_ref_on_actor_loop = (
            WorkerActor._get_supervisor_ref_on_actor_loop
        )
        _clear_unregistered_supervisor_refs = (
            WorkerActor._clear_unregistered_supervisor_refs
        )

        def __init__(self):
            self._supervisor_ref_lock = threading.Lock()
            self._supervisor_ref = supervisor
            self._supervisor_ref_generation = 1
            self._registered = False
            self._status_guard_ref = None
            self._event_collector_ref = None
            self._cache_tracker_ref = None
            self._progress_tracker_ref = None

    worker = DummyWorker()

    def clear_old_generation():
        barrier.wait()
        result.append(
            worker._clear_supervisor_refs(
                expected_supervisor_ref=supervisor,
                expected_generation=1,
            )
        )

    thread = threading.Thread(target=clear_old_generation)
    thread.start()
    with worker._supervisor_ref_lock:
        worker._status_guard_ref = object()
        worker._event_collector_ref = object()
        worker._cache_tracker_ref = object()
        worker._registered = True
        worker._supervisor_ref_generation = 2
    barrier.wait()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert result == [False]
    assert worker._supervisor_ref is supervisor
    assert worker._supervisor_ref_generation == 2
    assert worker._registered is True


@pytest.mark.asyncio
async def test_periodical_report_status_reregisters_after_heartbeat_failure(
    monkeypatch,
):
    stale_supervisor = DummySupervisorRef(fail_heartbeat_times=1)
    fresh_supervisor = DummySupervisorRef(cancel_after_report=True)
    supervisor_refs = iter([stale_supervisor, fresh_supervisor, fresh_supervisor])
    sleep_calls = 0

    class DummyWorker:
        get_supervisor_ref = WorkerActor.get_supervisor_ref
        _get_supervisor_ref_with_generation = (
            WorkerActor._get_supervisor_ref_with_generation
        )
        _get_supervisor_ref_generation = WorkerActor._get_supervisor_ref_generation
        _clear_supervisor_refs = WorkerActor._clear_supervisor_refs
        _ownership_metadata = WorkerActor._ownership_metadata
        _get_supervisor_ref_on_actor_loop = (
            WorkerActor._get_supervisor_ref_on_actor_loop
        )
        _clear_unregistered_supervisor_refs = (
            WorkerActor._clear_unregistered_supervisor_refs
        )
        _run_on_actor_loop = WorkerActor._run_on_actor_loop
        _call_supervisor_on_actor_loop = WorkerActor._call_supervisor_on_actor_loop
        _call_supervisor = WorkerActor._call_supervisor
        heartbeat = WorkerActor.heartbeat
        report_status = WorkerActor.report_status

        def __init__(self):
            self.address = "test://worker"
            self._supervisor_address = "test://supervisor"
            self._supervisor_endpoint = None
            self._supervisor_ref = None
            self._supervisor_ref_address = None
            self._supervisor_ref_lock = threading.Lock()
            self._supervisor_ref_generation = 0
            self._actor_loop = None
            self._supervisor_init_lock = None
            self._registered = False
            self._status_guard_ref = None
            self._event_collector_ref = None
            self._cache_tracker_ref = None
            self._progress_tracker_ref = None
            self._total_gpu_devices = []

        def _get_running_replica_states(self):
            return [{"replica_model_uid": "model-a-0", "n_worker": 1, "shard": 0}]

        async def _refresh_supervisor_address(self):
            pytest.fail("the configured supervisor address should be reachable")

    async def fake_actor_ref(address, uid):
        if uid == SupervisorActor.default_uid():
            return next(supervisor_refs)
        return None

    async def fake_sleep(_interval):
        nonlocal sleep_calls
        sleep_calls += 1

    worker = DummyWorker()
    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(
        "xinference.core.worker.gather_node_info", lambda: {"cpu": "ok"}
    )

    await WorkerActor._periodical_report_status(worker)  # type: ignore[arg-type]

    assert stale_supervisor.heartbeat_calls == [worker.address]
    assert stale_supervisor.add_worker_calls == []
    # The due full report reconnects immediately after heartbeat invalidates
    # the stale reference; it does not wait for a second heartbeat interval.
    assert fresh_supervisor.heartbeat_calls == []
    assert fresh_supervisor.add_worker_calls == [
        (
            worker.address,
            [{"replica_model_uid": "model-a-0", "n_worker": 1, "shard": 0}],
            [],
        )
    ]
    assert fresh_supervisor.report_worker_status_calls == [
        (worker.address, {"cpu": "ok"})
    ]
    assert worker._supervisor_ref is fresh_supervisor
    assert worker._registered is True
    assert sleep_calls == 0


@pytest.mark.asyncio
async def test_supervisor_registration_is_single_flight_and_replays_latest_snapshot(
    monkeypatch,
):
    first_registration_started = asyncio.Event()
    release_first_registration = asyncio.Event()

    class BlockingSupervisor(DummySupervisorRef):
        async def add_worker(
            self,
            worker_address: str,
            replica_states=None,
            replica_model_uids=None,
        ):
            await super().add_worker(
                worker_address,
                replica_states=replica_states,
                replica_model_uids=replica_model_uids,
            )
            if len(self.add_worker_calls) == 1:
                first_registration_started.set()
                await release_first_registration.wait()

    supervisor = BlockingSupervisor()

    class DummyWorker:
        get_supervisor_ref = WorkerActor.get_supervisor_ref
        _get_supervisor_ref_with_generation = (
            WorkerActor._get_supervisor_ref_with_generation
        )
        _clear_supervisor_refs = WorkerActor._clear_supervisor_refs
        _ownership_metadata = WorkerActor._ownership_metadata
        _get_supervisor_ref_on_actor_loop = (
            WorkerActor._get_supervisor_ref_on_actor_loop
        )
        _clear_unregistered_supervisor_refs = (
            WorkerActor._clear_unregistered_supervisor_refs
        )

        def __init__(self):
            self.address = "test://worker"
            self._supervisor_address = "test://supervisor"
            self._supervisor_endpoint = None
            self._supervisor_ref = None
            self._supervisor_ref_address = None
            self._supervisor_ref_lock = threading.Lock()
            self._supervisor_ref_generation = 0
            self._actor_loop = None
            self._supervisor_init_lock = None
            self._registered = False
            self._status_guard_ref = None
            self._event_collector_ref = None
            self._cache_tracker_ref = None
            self._progress_tracker_ref = None
            self.replica_states = [
                {"replica_model_uid": "model-a-0", "n_worker": 1, "shard": 0}
            ]

        def _get_running_replica_states(self):
            return [dict(state) for state in self.replica_states]

        async def _refresh_supervisor_address(self):
            pytest.fail("the configured supervisor address should be reachable")

    async def fake_actor_ref(address, uid):
        if uid == SupervisorActor.default_uid():
            return supervisor
        return None

    worker = DummyWorker()
    monkeypatch.setattr(xo, "actor_ref", fake_actor_ref)

    first = asyncio.create_task(worker.get_supervisor_ref(add_worker=True))
    await first_registration_started.wait()
    worker.replica_states = [
        {"replica_model_uid": "model-b-0", "n_worker": 1, "shard": 0}
    ]
    second = asyncio.create_task(worker.get_supervisor_ref(add_worker=True))
    await asyncio.sleep(0)
    release_first_registration.set()

    first_ref, second_ref = await asyncio.gather(first, second)

    assert first_ref is supervisor
    assert second_ref is supervisor
    assert supervisor.add_worker_calls == [
        (
            worker.address,
            [{"replica_model_uid": "model-a-0", "n_worker": 1, "shard": 0}],
            [],
        ),
        (
            worker.address,
            [{"replica_model_uid": "model-b-0", "n_worker": 1, "shard": 0}],
            [],
        ),
    ]
    assert worker._registered is True
    assert worker._supervisor_init_lock is not None
    assert not worker._supervisor_init_lock.locked()


@pytest.mark.asyncio
async def test_recover_model_pops_launch_ts_from_kwargs():
    """launch_ts is an internal timestamp stamped onto the launch snapshot at
    launch_builtin_model entry. recover_model splats the snapshot back via
    launch_builtin_model(**launch_args), which would inject launch_ts into the
    model's self._kwargs. Models that forward the full self._kwargs into a
    strict constructor (e.g. jina-reranker-v3 -> AutoModelForCausalLM.from_pretrained)
    then crash with TypeError. recover_model must pop launch_ts before the splat,
    mirroring the existing cleanup in recover_models_on_startup."""

    # Use a minimal mock object to avoid WorkerActor initialization complexity
    class _MockWorker:
        async def launch_builtin_model(self, **kwargs):
            self._captured_kwargs = kwargs
            return "mock-subpool-address"

        async def get_supervisor_ref(self, add_worker=False):
            return None

        async def wait_for_load(self, model_uid):
            # recover_model now marks the recreated replica ready via wait_for_load
            # (B3a); provide a no-op so this launch_ts test still exercises the
            # launch_builtin_model kwargs path.
            pass

    worker = _MockWorker()

    # Simulate a cached launch snapshot with launch_ts (the internal timestamp)
    launch_args = {
        "model_uid": "test-model-0",
        "model_name": "test-model",
        "launch_ts": 1780900592,  # Internal timestamp, not a model param
        "some_param": "value",
    }
    original_launch_args = dict(launch_args)

    # Mock parse_replica_model_uid to avoid dependency
    def mock_parse(uid):
        return ("test-model", 0)

    import xinference.core.worker as worker_module

    original_parse = worker_module.parse_replica_model_uid
    worker_module.parse_replica_model_uid = mock_parse

    try:
        # Call recover_model directly (it's a standalone async method)
        await WorkerActor.recover_model(worker, launch_args)

        # Assert: launch_builtin_model was called without launch_ts
        assert hasattr(worker, "_captured_kwargs")
        assert "launch_ts" not in worker._captured_kwargs
        assert worker._captured_kwargs["model_uid"] == "test-model-0"
        assert worker._captured_kwargs["some_param"] == "value"

        # Assert: original launch_args still has launch_ts (copy isolation)
        assert launch_args == original_launch_args
        assert launch_args["launch_ts"] == 1780900592
    finally:
        worker_module.parse_replica_model_uid = original_parse


class _RecordingSupervisorRef:
    """Minimal supervisor ref that records mark_replica_dead calls (B2)."""

    def __init__(self):
        self.evicted: List[str] = []

    async def mark_replica_dead(self, replica_model_uid: str):
        self.evicted.append(replica_model_uid)


class _EvictMockWorker:
    """Minimal worker stand-in for _evict_replica_from_supervisor tests."""

    def __init__(self, supervisor_ref=None, raise_on_get: bool = False):
        self._supervisor_ref = supervisor_ref
        self._raise_on_get = raise_on_get

    async def get_supervisor_ref(self, add_worker: bool = False):
        if self._raise_on_get:
            raise RuntimeError("supervisor unreachable")
        return self._supervisor_ref


@pytest.mark.asyncio
async def test_evict_replica_from_supervisor_calls_mark_replica_dead():
    """B2 helper: notifies the supervisor to evict the dead replica."""
    sup = _RecordingSupervisorRef()
    worker = _EvictMockWorker(supervisor_ref=sup)
    await WorkerActor._evict_replica_from_supervisor(worker, "model-x-1")
    assert sup.evicted == ["model-x-1"]


@pytest.mark.asyncio
async def test_evict_replica_from_supervisor_is_non_fatal():
    """B2 helper: a supervisor-ref failure must not propagate out of the
    recover_sub_pool tail path (non-fatal; next death/redeploy reconciles)."""
    worker = _EvictMockWorker(supervisor_ref=None, raise_on_get=True)
    # Must not raise.
    await WorkerActor._evict_replica_from_supervisor(worker, "model-x-1")


class _MainPoolStub:
    async def remove_sub_pool(self, address):
        return None


class _RecoverWorkerStub:
    """Worker stand-in for recover_sub_pool unbounded/bounded-branch tests.

    recover_model is overridden per-test (raise vs succeed). The real
    `_evict_replica_from_supervisor` is bound onto the instance so the
    recover_sub_pool call exercises the genuine eviction path.
    """

    _recover_sub_pool = WorkerActor._recover_sub_pool

    def __init__(
        self,
        supervisor_ref,
        recover_raises: bool,
        recover_count: Optional[int] = None,
    ):
        self._supervisor_ref = supervisor_ref
        self._recover_raises = recover_raises
        self.recover_called = 0
        # Wiring used by recover_sub_pool:
        self._main_pool = _MainPoolStub()
        self._model_uid_to_addr = {"model-x-0": "addr-1"}
        self._model_uid_to_launch_args = {
            "model-x-0": {"model_uid": "model-x-0", "model_name": "m"},
        }
        # None -> unbounded branch; int (e.g. 1) -> bounded branch (AUTO_RECOVER_LIMIT)
        self._model_uid_to_recover_count = {"model-x-0": recover_count}
        self._model_uid_to_subpool_pids: dict = {}
        self._model_uid_to_subpool_addresses = {"model-x-0": {"addr-1"}}

    async def get_supervisor_ref(self, add_worker: bool = False):
        return self._supervisor_ref

    async def terminate_model(self, model_uid, is_model_die: bool = False):
        return None

    async def recover_model(self, launch_args):
        self.recover_called += 1
        if self._recover_raises:
            raise RuntimeError("recreate failed (e.g. OOM during reload)")


def _bind_real_evict(worker):
    import types

    worker._evict_replica_from_supervisor = types.MethodType(
        WorkerActor._evict_replica_from_supervisor, worker
    )
    return worker


@pytest.mark.asyncio
async def test_recover_sub_pool_unbounded_evicts_on_recover_failure(monkeypatch):
    """B2 (core): in the default unbounded branch (recover_count is None), a
    recreate that raises must evict the dead replica via mark_replica_dead, so
    it cannot poison routing as a permanent 'loading' zombie (the 33% error
    root cause)."""
    import xinference.core.worker as worker_module

    # Neutralize GPU/persist machinery for a deterministic, GPU-free test.
    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    monkeypatch.setattr(worker_module, "_parse_gpu_indices", lambda x: [])
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda idx: 1.0)

    sup = _RecordingSupervisorRef()
    worker = _bind_real_evict(
        _RecoverWorkerStub(supervisor_ref=sup, recover_raises=True)
    )

    await WorkerActor.recover_sub_pool(worker, "addr-1")

    assert worker.recover_called == 1
    assert sup.evicted == ["model-x-0"]  # recreate failed -> evicted


@pytest.mark.asyncio
async def test_recover_sub_pool_unbounded_no_evict_on_success(monkeypatch):
    """B2 regression: a successful recreate in the unbounded branch must NOT
    evict (infinite-retry-on-success semantics preserved)."""
    import xinference.core.worker as worker_module

    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    monkeypatch.setattr(worker_module, "_parse_gpu_indices", lambda x: [])
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda idx: 1.0)

    sup = _RecordingSupervisorRef()
    worker = _bind_real_evict(
        _RecoverWorkerStub(supervisor_ref=sup, recover_raises=False)
    )

    await WorkerActor.recover_sub_pool(worker, "addr-1")

    assert worker.recover_called == 1
    assert sup.evicted == []  # succeeded -> not evicted


# --- B2 symmetry fix: bounded branch eviction (0902) ------------------------


@pytest.mark.asyncio
async def test_recover_sub_pool_bounded_evicts_on_recover_failure(monkeypatch):
    """B2 symmetry fix: in the bounded branch (AUTO_RECOVER_LIMIT>=1, here =1),
    a recreate that raises must ALSO evict via mark_replica_dead -- otherwise the
    replica is left in a 'stopping'/'error' state poisoning routing with 500s
    (the gap that the unbounded-branch B2 left asymmetric)."""
    import xinference.core.worker as worker_module

    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    monkeypatch.setattr(worker_module, "_parse_gpu_indices", lambda x: [])
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda idx: 1.0)

    sup = _RecordingSupervisorRef()
    worker = _bind_real_evict(
        _RecoverWorkerStub(supervisor_ref=sup, recover_raises=True, recover_count=1)
    )

    await WorkerActor.recover_sub_pool(worker, "addr-1")

    assert worker.recover_called == 1
    # count decremented 1 -> 0 before the recreate attempt
    assert worker._model_uid_to_recover_count["model-x-0"] == 0
    assert sup.evicted == ["model-x-0"]  # recreate failed -> evicted (the fix)


@pytest.mark.asyncio
async def test_recover_sub_pool_bounded_no_evict_on_success(monkeypatch):
    """B2 regression: a successful recreate in the bounded branch must NOT evict
    (count-based retry preserved); count is decremented toward 0."""
    import xinference.core.worker as worker_module

    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    monkeypatch.setattr(worker_module, "_parse_gpu_indices", lambda x: [])
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", lambda idx: 1.0)

    sup = _RecordingSupervisorRef()
    worker = _bind_real_evict(
        _RecoverWorkerStub(supervisor_ref=sup, recover_raises=False, recover_count=1)
    )

    await WorkerActor.recover_sub_pool(worker, "addr-1")

    assert worker.recover_called == 1
    assert worker._model_uid_to_recover_count["model-x-0"] == 0  # 1 -> 0
    assert sup.evicted == []  # succeeded -> not evicted


# --- B3a: wait_for_load after recover_model / _try_recover_models (0903) ----


@pytest.mark.asyncio
async def test_recover_model_marks_ready_via_wait_for_load():
    """B3a: recover_model must call wait_for_load after launch_builtin_model so a
    recreated replica is marked 'ready' instead of stuck at 'loading' forever
    (the original 33% symptom). Mirrors the normal launch path where the
    supervisor calls wait_for_load."""

    class _MockWorker:
        def __init__(self):
            self.launch_called = False
            self.wait_for_load_called_with = None

        async def launch_builtin_model(self, **kwargs):
            self.launch_called = True
            return "mock-subpool-address"

        async def get_supervisor_ref(self, add_worker=False):
            return None

        async def wait_for_load(self, model_uid):
            self.wait_for_load_called_with = model_uid

    worker = _MockWorker()
    launch_args = {"model_uid": "test-model-0", "model_name": "test-model"}

    def mock_parse(uid):
        return ("test-model", 0)

    import xinference.core.worker as worker_module

    original_parse = worker_module.parse_replica_model_uid
    worker_module.parse_replica_model_uid = mock_parse
    try:
        await WorkerActor.recover_model(worker, launch_args)
        assert worker.launch_called
        assert worker.wait_for_load_called_with == "test-model-0"
    finally:
        worker_module.parse_replica_model_uid = original_parse


@pytest.mark.asyncio
async def test_try_recover_models_marks_ready_via_wait_for_load(monkeypatch):
    """B3a: _try_recover_models (worker restart recovery) must also call
    wait_for_load after launch_builtin_model, so recovered models are marked
    'ready' instead of stuck 'loading' (same gap as recover_model)."""

    import xinference.core.worker as worker_module

    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    replica_model_uid = "test-model-rep0"

    class _SupervisorRef:
        async def describe_model(self, origin_uid):
            return {"some": "info"}  # non-None -> model still registered

    class _MockWorker:
        def __init__(self):
            self._supervisor_ref = _SupervisorRef()
            self.launch_called = False
            self.wait_for_load_called_with = None

        def _load_persisted_launch_args(self):
            return {
                replica_model_uid: {
                    "model_uid": replica_model_uid,
                    "model_name": "test-model",
                }
            }

        async def launch_builtin_model(self, **kwargs):
            self.launch_called = True
            return "mock-subpool-address"

        async def wait_for_load(self, model_uid):
            self.wait_for_load_called_with = model_uid

        def _persist_launch_args(self):
            pass

    worker = _MockWorker()
    await WorkerActor._try_recover_models(worker)

    assert worker.launch_called
    assert worker.wait_for_load_called_with == replica_model_uid


class _RestartedWorker(WorkerActor):
    """A Worker process that starts at the address of a crashed one."""

    def __init__(
        self,
        supervisor,
        while_loading=None,
        uids=("model-a-rep0",),
        address="worker-1",
        **launch_args,
    ):
        super().__init__("supervisor", None, SimpleNamespace(), [])
        self.address = address
        self.supervisor = supervisor
        supervisor.ref.workers[address] = self
        self._supervisor_ref = supervisor.ref
        self._supervisor_ref_address = self._supervisor_address
        self.launch_args = {"model_name": "demo-model", **launch_args}
        self.uids = uids
        self.while_downloading = AsyncMock()
        self.while_loading = while_loading or AsyncMock()
        self.loaded = []

    def _load_persisted_launch_args(self):
        return {uid: {"model_uid": uid, **self.launch_args} for uid in self.uids}

    def _persist_launch_args(self):
        pass

    def _remove_persisted_launch_args(self, model_uid):
        pass

    async def launch_builtin_model(self, *, model_uid, **kwargs):
        async def load():
            await self.while_loading(model_uid)
            self.loaded.append(model_uid)
            return True

        await self.while_downloading(model_uid)
        assert model_uid not in self._model_uid_to_model
        self._model_uid_to_model[model_uid] = AsyncMock(wait_for_load=load)
        self._model_uid_to_model_spec[model_uid] = {
            "model_name": "demo-model",
            "model_type": "LLM",
            "model_ability": ["chat"],
        }
        self._model_uid_to_launch_args[model_uid] = {"launch_ts": 1}
        if model_uid not in self._claimed_replicas:
            guard = self.supervisor._status_guard_ref
            origin_uid, _ = parse_replica_model_uid(model_uid)
            await guard.update_instance_info(origin_uid, {"status": "READY"})

    async def recover(self):
        await self._try_recover_models()


class _StatusGuardRef:
    """Calls the real status guard like a reference to it."""

    def __init__(self):
        self.actor = StatusGuardActor()

    def __getattr__(self, name):
        method = getattr(self.actor, name)

        async def call(*args, **kwargs):
            return method(*args, **kwargs)

        return call


@pytest_asyncio.fixture
async def lost_model(monkeypatch):
    """A Supervisor whose only replica of model-a went down with its Worker."""
    supervisor = SupervisorActor()
    supervisor.ref = SimpleNamespace(
        describe_model=supervisor.describe_model,
        can_recover_model=AsyncMock(side_effect=supervisor.can_recover_model),
        claim_lost_replica=AsyncMock(
            side_effect=lambda *args: supervisor.claim_lost_replica(*args)
        ),
        add_worker=AsyncMock(side_effect=supervisor.add_worker),
        place_launch=AsyncMock(side_effect=RuntimeError),
        workers={},
    )

    async def actor_ref(address, uid):
        if uid == SupervisorActor.default_uid():
            return supervisor.ref
        if uid == WorkerActor.default_uid():
            return DummyReplicaWorkerRef(address)
        if uid == StatusGuardActor.default_uid():
            return supervisor._status_guard_ref
        return None

    async def terminate_model(self, model_uid):
        if self.address in supervisor.ref.workers:
            await supervisor.ref.workers[self.address].terminate_model(model_uid)

    async def get_model_count(self):
        # Every launch starts with this question.
        return await supervisor.ref.place_launch()

    monkeypatch.setattr(xo, "actor_ref", actor_ref)
    for name, method in (
        ("get_model_registration", AsyncMock(return_value=None)),
        ("describe_model", AsyncMock(return_value={})),
        ("get_gpu_allocation_status", AsyncMock(return_value={})),
        ("get_model_count", get_model_count),
        ("terminate_model", terminate_model),
    ):
        monkeypatch.setattr(DummyReplicaWorkerRef, name, method, raising=False)
    supervisor._status_guard_ref = _StatusGuardRef()
    supervisor._cleanup_distributed_actors = AsyncMock()
    supervisor._schedule_autostart = Mock()
    await supervisor.add_worker("worker-2", replica_states=[])
    # The new process registers before it recovers its models.
    await _lose_replica(supervisor, "model-a-rep0")
    assert "model-a" not in supervisor._model_uid_to_replica_info
    return supervisor


async def _lose_replica(supervisor, replica_uid, address="worker-1"):
    await supervisor.add_worker(address, replica_model_uids=[replica_uid])
    await supervisor.add_worker(address, replica_states=[])


async def _launch(supervisor, n_worker=1, worker_ip=None):
    await supervisor.launch_builtin_model(
        model_uid="model-a",
        model_name="demo-model",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="LLM",
        n_worker=n_worker,
        worker_ip=worker_ip,
    )


async def _refuse_launch(supervisor, address="worker-1"):
    for n_worker in (1, 2):
        with pytest.raises(ValueError, match=f"being recovered on worker {address}"):
            await _launch(supervisor, n_worker)


async def _report_status(worker):
    """Register the Worker like the next status reports do."""
    await worker.get_supervisor_ref()
    if worker._stop_rejected_task is not None:
        await worker._stop_rejected_task
        await worker.get_supervisor_ref()


def _model_a_record(supervisor):
    return supervisor._status_guard_ref.actor._model_uid_to_info["model-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "moved, address",
    [(False, "worker-1"), (True, "worker-1"), (True, "worker-2")],
)
async def test_restarted_worker_recovers_model_without_other_replicas(
    lost_model, moved, address
):
    if moved:
        # It was added again on worker-2, which went down as well.
        await _lose_replica(lost_model, "model-a-rep0", "worker-2")
    record = _model_a_record(lost_model)
    assert record.status == "TERMINATED"

    async def while_loading(model_uid):
        await _refuse_launch(lost_model, address)
        # Autostart finds the model running after the recovery.
        lost_model._autostart_model_states["model-a"] = {"attempts": 0}

    worker = _RestartedWorker(lost_model, while_loading, address=address)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert lost_model._model_uid_to_replica_info["model-a"].active_replica_ids == [0]
    assert not lost_model._unexpected_down_replicas
    assert not lost_model._recovering_replicas
    # Its creation time, version and placement are still known.
    assert _model_a_record(lost_model) is record
    assert record.status == "READY"


async def _delete(supervisor):
    with pytest.raises(ValueError, match="not found"):
        await supervisor.terminate_model("model-a")


async def _lose_all_replicas(supervisor):
    for address in ("worker-2", "worker-3"):
        await supervisor.add_worker(address, replica_states=[])
    assert "model-a" not in supervisor._model_uid_to_replica_info


async def _fail_to_launch(supervisor):
    await _lose_all_replicas(supervisor)
    # The second launch has to finish the rollback of the first one.
    supervisor._cleanup_distributed_actors.side_effect = [ConnectionError, None, None]
    for n_worker in (1, 2):
        with pytest.raises(RuntimeError):
            await _launch(supervisor, n_worker)


async def _cancel_launch(supervisor, delete=False):
    await _lose_all_replicas(supervisor)
    supervisor.ref.place_launch = asyncio.Event().wait
    launch = asyncio.create_task(_launch(supervisor))
    while "model-a" not in supervisor._initial_model_launches:
        assert not launch.done()
        await asyncio.sleep(0)
    if delete:
        launch_id = supervisor._initial_model_launches["model-a"].launch_id
        await supervisor.terminate_model("model-a", launch_id=launch_id)
    else:
        await supervisor.cancel_launch_builtin_model("model-a")
    with pytest.raises(RuntimeError, match="launch cancelled"):
        await launch


async def _delete_launch(supervisor):
    await _cancel_launch(supervisor, delete=True)


async def _launch_on_lost_worker(supervisor, launch_model):
    """Launch on a Worker that is cut off, so the rollback can't reach it."""
    await _lose_all_replicas(supervisor)
    worker_ref = supervisor._worker_address_to_worker["worker-3"]
    worker_ref.resolve_download_hub = AsyncMock(return_value=None)
    worker_ref.launch_builtin_model = launch_model
    worker_ref.wait_for_load = AsyncMock(side_effect=ConnectionError)
    worker_ref.cancel_launch_model = AsyncMock(side_effect=ConnectionError)
    worker_ref.terminate_model = AsyncMock(side_effect=ConnectionError)
    supervisor.ref.place_launch = AsyncMock(return_value=0)
    with pytest.raises((ConnectionError, RuntimeError)):
        await _launch(supervisor, worker_ip="worker-3")
    launch_model.assert_awaited_once()
    assert "model-a" in supervisor._initial_model_launches


async def _fail_to_launch_on_lost_worker(supervisor):
    await _launch_on_lost_worker(supervisor, AsyncMock(side_effect=ConnectionError))


async def _fail_to_launch_after_restart(supervisor):
    await _restart_supervisor(supervisor)
    await _fail_to_launch_on_lost_worker(supervisor)


async def _fail_to_load_on_lost_worker(supervisor):
    await _launch_on_lost_worker(supervisor, AsyncMock(return_value="worker-3"))
    assert "model-a-rep0" in supervisor._replica_model_uid_to_worker


async def _serve_elsewhere_after_failed_launch(supervisor):
    await _fail_to_load_on_lost_worker(supervisor)
    await supervisor.add_worker("worker-2", replica_model_uids=["model-a-rep0"])


async def _cancel_launch_on_lost_worker(supervisor, delete=False):
    async def launch_model(**kwargs):
        launch_id = supervisor._initial_model_launches["model-a"].launch_id
        cancellations.append(
            asyncio.create_task(
                supervisor.terminate_model("model-a", launch_id=launch_id)
                if delete
                else supervisor.cancel_launch_builtin_model("model-a")
            )
        )
        await asyncio.Event().wait()

    cancellations: List[asyncio.Task] = []
    await _launch_on_lost_worker(supervisor, AsyncMock(side_effect=launch_model))
    with pytest.raises(ConnectionError):
        await cancellations[0]


async def _delete_launch_on_lost_worker(supervisor):
    await _cancel_launch_on_lost_worker(supervisor, delete=True)


async def _delete_launch_after_restart(supervisor):
    await _restart_supervisor(supervisor)
    await _delete_launch_on_lost_worker(supervisor)


@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", [_fail_to_launch, _cancel_launch])
async def test_restarted_worker_recovers_model_after_failed_launch(
    lost_model, meanwhile
):
    await meanwhile(lost_model)
    await _RestartedWorker(lost_model).recover()

    routes = lost_model._replica_model_uid_to_worker
    assert {uid: ref.address for uid, ref in routes.items()} == {
        "model-a-rep0": "worker-1"
    }


async def _enable_autostart(supervisor):
    supervisor._autostart_model_states["model-a"] = {"attempts": 0}


def _running_launch():
    return Mock(cleanup_pending=False, cancelling=False, delete_requested=False)


async def _fail_first_launch(supervisor):
    supervisor._initial_model_launches["model-a"] = _running_launch()


async def _lose_newer_launch(supervisor):
    supervisor._clear_unexpected_down_replicas("model-a")
    await _lose_replica(supervisor, "model-a-rep0", "worker-2")


async def _give_up_newer_launch(supervisor):
    supervisor._clear_unexpected_down_replicas("model-a")
    await supervisor.add_worker("worker-2", replica_model_uids=["model-a-rep0"])
    await supervisor.mark_replica_dead("model-a-rep0")
    assert supervisor._unexpected_down_replicas


async def _give_up_recovered_model(supervisor):
    await _RestartedWorker(supervisor).recover()
    await supervisor.mark_replica_dead("model-a-rep0")


async def _use_older_supervisor(supervisor):
    supervisor.claim_lost_replica = Mock(side_effect=AttributeError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meanwhile",
    [
        _delete,
        _delete_launch,
        _enable_autostart,
        _fail_first_launch,
        _lose_newer_launch,
        _give_up_newer_launch,
        _give_up_recovered_model,
        _use_older_supervisor,
    ],
)
async def test_restarted_worker_leaves_lost_model_alone(lost_model, meanwhile, caplog):
    caplog.set_level(logging.INFO)
    await meanwhile(lost_model)
    worker = _RestartedWorker(lost_model)
    await worker.recover()

    assert "recovered=0, skipped=1, failed=0" in caplog.text
    assert not worker._model_uid_to_model
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_restarted_worker_recovers_replica_of_unfinished_launch(lost_model):
    await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])
    await _lose_replica(lost_model, "model-a-rep0")
    # The launch still loads a third replica.
    lost_model._initial_model_launches["model-a"] = _running_launch()

    await _RestartedWorker(lost_model).recover()

    routes = lost_model._replica_model_uid_to_worker
    assert sorted(routes) == ["model-a-rep0", "model-a-rep1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"n_worker": 2, "shard": 1},
        {"xavier_config": {"rank": 1}},
        {"_xavier_cache_config": {"uid": "xavier-cache-model-a"}},
    ],
)
async def test_restarted_worker_skips_replica_it_cannot_restore_alone(
    lost_model, options, running
):
    if running:
        # Another replica still serves the model.
        await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])
    worker = _RestartedWorker(lost_model, **options)
    await worker.recover()

    worker._supervisor_ref.claim_lost_replica.assert_not_awaited()
    assert worker.loaded == (["model-a-rep0"] if running else [])


@pytest.mark.asyncio
async def test_model_deleted_during_recovery_stays_deleted(lost_model):
    autoscaler = lost_model._replica_autoscalers["model-a"] = Mock(draining=set())

    async def while_loading(model_uid):
        await lost_model.terminate_model("model-a")
        # The Worker still holds the model.
        await _refuse_launch(lost_model)

    worker = _RestartedWorker(lost_model, while_loading)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info
    assert _model_a_record(lost_model).status == "TERMINATED"
    assert not lost_model._recovering_replicas
    autoscaler.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["add_worker", "_mark_affected_replicas_terminated"])
async def test_model_deleted_during_registration_stays_deleted(
    lost_model, monkeypatch, step
):
    worker = _RestartedWorker(lost_model)
    owner = lost_model.ref if step == "add_worker" else lost_model
    proceed = getattr(owner, step)

    async def delete_first(*args, **kwargs):
        # The Worker has sent its snapshot, but the route is not published.
        if worker._model_uid_to_model:
            monkeypatch.setattr(owner, step, proceed)
            await lost_model.terminate_model("model-a")
        return await proceed(*args, **kwargs)

    monkeypatch.setattr(owner, step, delete_first)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info
    assert _model_a_record(lost_model).status == "TERMINATED"
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
@pytest.mark.parametrize("failures", [1, 3])
@pytest.mark.parametrize("lost", ["request", "answer"])
async def test_failed_registration_does_not_publish_deleted_model(
    lost_model, lost, failures, deleted
):
    await _lose_replica(lost_model, "model-b-rep0")
    errors = []

    async def while_loading(model_uid):
        if model_uid == "model-a-rep0":
            errors.extend([ConnectionError] * failures)
            if deleted:
                await lost_model.terminate_model("model-a")

    async def add_worker(*args, **kwargs):
        error = errors.pop() if errors else None
        if error is not None and lost == "request":
            raise error
        rejected = await lost_model.add_worker(*args, **kwargs)
        if error is not None:
            raise error
        return rejected

    lost_model.ref.add_worker = add_worker
    uids = ["model-a-rep0", "model-b-rep0"]
    worker = _RestartedWorker(lost_model, while_loading, uids)
    await worker.recover()
    if failures == 3:
        # Only the next status report gets through.
        await _report_status(worker)

    assert worker.loaded == uids
    assert ("model-a-rep0" in worker._model_uid_to_model) is not deleted
    assert ("model-a" in lost_model._model_uid_to_replica_info) is not deleted
    assert "model-b" in lost_model._model_uid_to_replica_info
    assert not lost_model._recovering_replicas
    assert list(worker._claimed_replicas) == list(worker._model_uid_to_model)


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
@pytest.mark.parametrize("step", ["while_downloading", "while_loading"])
async def test_worker_registers_during_recovery(lost_model, step, deleted):
    await _lose_replica(lost_model, "model-b-rep0")

    async def register(model_uid):
        if model_uid == "model-b-rep0":
            # The first model is served, or its UID is free again.
            assert list(lost_model._recovering_replicas) == [("model-b", 0)]
            return
        if deleted:
            await lost_model.terminate_model("model-a")
        # The next status report does this after a lost connection.
        await _report_status(worker)
        if deleted or step == "while_downloading":
            # The Worker still loads it.
            await _refuse_launch(lost_model)

    uids = ["model-a-rep0", "model-b-rep0"]
    worker = _RestartedWorker(lost_model, uids=uids)
    setattr(worker, step, register)
    await worker.recover()

    assert worker.loaded == uids
    assert ("model-a-rep0" in worker._model_uid_to_model) is not deleted
    assert ("model-a" in lost_model._model_uid_to_replica_info) is not deleted
    assert _model_a_record(lost_model).status == ("TERMINATED" if deleted else "READY")
    assert not lost_model._recovering_replicas


async def _restart_supervisor(supervisor):
    supervisor._status_guard_ref.actor._model_uid_to_info.clear()
    for name in (
        "_model_uid_to_replica_info",
        "_replica_model_uid_to_worker",
        "_unexpected_down_replicas",
        "_lost_replica_workers",
        "_recovering_replicas",
    ):
        getattr(supervisor, name).clear()


async def _drop_worker(supervisor):
    # The health check gave up on it.
    await supervisor.remove_worker("worker-1")


async def _delete_model(supervisor):
    await supervisor.terminate_model("model-a")


async def _delete_first_replica(supervisor):
    await supervisor.terminate_model_replica("model-a", 0)


async def _delete_other_replica(supervisor):
    await supervisor.terminate_model_replica("model-a", 1)


async def _delete_all_other_replicas(supervisor):
    for replica_id in (1, 2):
        await supervisor.terminate_model_replica("model-a", replica_id)


async def _remove_other_lost_replicas(supervisor):
    await _lose_all_replicas(supervisor)
    await _delete_all_other_replicas(supervisor)


async def _roll_back_scale_up(supervisor):
    async def add_replica(model_uid, *args, **kwargs):
        if supervisor._add_model_replica.await_count == 2:
            raise RuntimeError("out of memory")
        await supervisor.add_worker("worker-3", replica_model_uids=["model-a-rep3"])
        # The other replicas are lost too while the first new one loads.
        await supervisor.remove_worker("worker-2")
        return {"replica_id": 3, "replica_model_uid": "model-a-rep3"}

    supervisor._add_model_replica = AsyncMock(side_effect=add_replica)
    with pytest.raises(RuntimeError, match="out of memory"):
        await supervisor.add_model_replicas("model-a", replica=2)


async def _launch_elsewhere(supervisor):
    await _delete_model(supervisor)
    await supervisor.add_worker("worker-3", replica_model_uids=["model-a-rep0"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meanwhile",
    ["nothing", "deleted", "launched again", "is launching", "is loading"],
)
@pytest.mark.parametrize("forget", [_restart_supervisor, _drop_worker])
async def test_forgotten_worker_registers_during_recovery(
    lost_model, forget, meanwhile
):
    async def register(model_uid):
        await forget(lost_model)
        lost_model._check_model_not_recovering("model-a")
        if meanwhile == "launched again":
            lost_model._clear_unexpected_down_replicas("model-a")
            await lost_model.add_worker("worker-2", replica_model_uids=[model_uid])
        elif meanwhile in ("is launching", "is loading"):
            # The launch publishes its route at the end.
            replica_info = lost_model._build_replica_info(1)
            lost_model._model_uid_to_replica_info["model-a"] = replica_info
            lost_model._clear_unexpected_down_replicas("model-a")
        if meanwhile == "is loading":
            lost_model._initial_model_launches["model-a"] = _running_launch()
            for _ in range(2):
                # The second report drops the replica ID without a route.
                await lost_model.add_worker(
                    "worker-2", replica_model_uids=["model-a-rep1"]
                )
            replica_info = lost_model._model_uid_to_replica_info["model-a"]
            assert replica_info.active_replica_ids == [1]
        await _report_status(worker)
        if meanwhile in ("launched again", "is launching", "is loading"):
            assert not lost_model._recovering_replicas
            return
        if meanwhile == "deleted":
            await lost_model.terminate_model("model-a")
        # The Worker still loads it.
        await _refuse_launch(lost_model)

    worker = _RestartedWorker(lost_model)
    worker.while_downloading = register
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    running = ["model-a-rep0"] if meanwhile == "nothing" else []
    assert list(worker._model_uid_to_model) == running
    routes = lost_model._replica_model_uid_to_worker
    addresses = {
        "nothing": ["worker-1"],
        "launched again": ["worker-2"],
        "is loading": ["worker-2"],
    }
    assert [ref.address for ref in routes.values()] == addresses.get(meanwhile, [])
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["while_downloading", "while_loading"])
async def test_restarted_supervisor_remembers_refused_replica(lost_model, step):
    async def register(model_uid):
        await _restart_supervisor(lost_model)
        # The model runs on another Worker now, and is deleted there.
        await lost_model.add_worker("worker-2", replica_model_uids=[model_uid])
        await _report_status(worker)
        await lost_model.terminate_model("model-a")

    worker = _RestartedWorker(lost_model)
    setattr(worker, step, register)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info


@pytest.mark.asyncio
@pytest.mark.parametrize("last_replica", [True, False])
async def test_replacement_that_cannot_be_recovered_keeps_claims_refused(
    lost_model, last_replica
):
    await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])
    worker = _RestartedWorker(lost_model)
    await worker.recover()
    await _drop_worker(lost_model)
    await _launch_elsewhere(lost_model)
    if not last_replica:
        await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])

    # worker-3 gives up on the replacement.
    await lost_model.mark_replica_dead("model-a-rep0")
    worker._registered = False
    await _report_status(worker)

    assert "model-a-rep0" not in lost_model._replica_model_uid_to_worker
    assert not worker._model_uid_to_model
    for address in ("worker-1", "worker-3"):
        assert not lost_model.claim_lost_replica(address, "model-a-rep0")


@pytest.mark.asyncio
async def test_late_termination_does_not_release_claim(lost_model):
    async def while_downloading(model_uid):
        # It belongs to a launch that failed when the Worker crashed.
        await worker.terminate_model(model_uid)
        worker._registered = False
        await _report_status(worker)
        await _refuse_launch(lost_model)

    worker = _RestartedWorker(lost_model)
    worker.while_downloading = while_downloading
    await worker.recover()

    assert list(worker._model_uid_to_model) == ["model-a-rep0"]
    assert _model_a_record(lost_model).status == "READY"


@pytest.mark.asyncio
async def test_model_deleted_after_lost_answer_is_terminated(lost_model):
    async def add_worker(*args, **kwargs):
        await lost_model.add_worker(*args, **kwargs)
        if kwargs.get("replica_states"):
            # The model is published, but the Worker does not know it.
            raise ConnectionError

    lost_model.ref.add_worker = add_worker
    worker = _RestartedWorker(lost_model)
    await worker.recover()
    assert worker._claimed_replicas == {"model-a-rep0": True}
    assert _model_a_record(lost_model).status == "READY"

    await lost_model.terminate_model("model-a")

    assert not worker._model_uid_to_model
    assert _model_a_record(lost_model).status == "TERMINATED"


@pytest.mark.asyncio
async def test_rejected_replica_leaves_status_of_newer_launch(lost_model):
    async def while_downloading(model_uid):
        await _drop_worker(lost_model)
        # It was launched on another Worker meanwhile, and that failed.
        lost_model._clear_unexpected_down_replicas("model-a")
        _model_a_record(lost_model).status = "ERROR"

    worker = _RestartedWorker(lost_model)
    worker.while_downloading = while_downloading
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not worker._model_uid_to_model
    assert _model_a_record(lost_model).status == "ERROR"


@pytest.mark.asyncio
@pytest.mark.parametrize("recovered", [False, True])
async def test_registration_reports_status_of_recovered_replica(
    tmp_path, monkeypatch, recovered
):
    from .test_control_session import counter_launch_args, make_launch_worker

    uid = "counter-rep0"
    async with await create_actor_pool("127.0.0.1", n_process=0) as pool:
        worker, _ = make_launch_worker(pool, tmp_path, monkeypatch)
        worker._control_fence = None
        guard = worker._status_guard_ref = AsyncMock()
        if recovered:
            worker._claimed_replicas[uid] = False
            download = worker._download_model_files

            async def lose_supervisor(*args, **kwargs):
                connect = AsyncMock(side_effect=ConnectionError)
                worker._get_supervisor_ref_with_generation = connect
                return await download(*args, **kwargs)

            worker._download_model_files = lose_supervisor
        await worker.launch_builtin_model(**counter_launch_args(uid))
        # The engine supports decisions, which changes the abilities.
        worker._model_uid_to_model[uid] = AsyncMock()
        await worker.wait_for_load(uid)

    (state,) = worker._get_running_replica_states()
    assert state["model_ability"] == ["decision"]
    # The Supervisor may have been restarted, or the replica deleted.
    assert [(name, args[-1]) for name, args, _ in guard.method_calls] == (
        []
        if recovered
        else [
            (
                "update_instance_info",
                {"model_ability": ["chat"], "status": "READY"},
            ),
            ("update_instance_info", {"model_ability": ["decision"]}),
            (
                "update_replica_status",
                {"status": "READY", "model_state": "ready"},
            ),
        ]
    )
    if recovered:
        # It reports like any other replica once it has loaded.
        worker._claimed_replicas[uid] = True
        await worker._update_model_state(uid, "error")
        guard.update_replica_status.assert_awaited_once()


@pytest.mark.asyncio
async def test_registration_under_way_does_not_release_claim(lost_model):
    started = asyncio.Event()

    async def add_worker(*args, **kwargs):
        started.set()
        await asyncio.sleep(0.05)
        rejected = await lost_model.add_worker(*args, **kwargs)
        # It must not release a claim that was granted after it was sent.
        claims = worker._claimed_replicas.items()
        loading = [parse_replica_model_uid(uid) for uid, loaded in claims if not loaded]
        assert list(lost_model._recovering_replicas) == loading
        return rejected

    lost_model.ref.add_worker = add_worker
    worker = _RestartedWorker(lost_model)
    registration = asyncio.create_task(worker.get_supervisor_ref())
    worker.while_downloading = lambda model_uid: registration
    await started.wait()
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_registration_under_way_does_not_block_model_that_failed(lost_model):
    started, failed = asyncio.Event(), asyncio.Event()
    registrations = []

    async def add_worker(*args, **kwargs):
        rejected = await lost_model.add_worker(*args, **kwargs)
        if not started.is_set():
            # The model fails to load before the Worker gets the answer.
            await _refuse_launch(lost_model)
            started.set()
            await asyncio.wait_for(failed.wait(), 5)
        return rejected

    async def while_downloading(model_uid):
        registrations.append(asyncio.create_task(worker.get_supervisor_ref()))
        await asyncio.wait_for(started.wait(), 5)
        asyncio.get_running_loop().call_later(0.05, failed.set)
        raise RuntimeError

    lost_model.ref.add_worker = add_worker
    worker = _RestartedWorker(lost_model)
    worker.while_downloading = while_downloading
    await worker.recover()
    await registrations[0]

    assert not worker._claimed_replicas
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("registrations", [1, 2, 3])
async def test_replica_published_while_loading_is_checked_again(
    lost_model, registrations, sibling
):
    if sibling:
        await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])

    async def while_loading(model_uid):
        await _report_status(worker)
        assert "model-a" in lost_model._model_uid_to_replica_info
        # The Worker is cut off, and the model is deleted before it is back.
        await lost_model.remove_worker("worker-1")
        if sibling:
            await lost_model.terminate_model("model-a")
        else:
            await _delete(lost_model)
        for _ in range(registrations - 1):
            worker._registered = False
            await _report_status(worker)
            assert "model-a" not in lost_model._model_uid_to_replica_info

    worker = _RestartedWorker(lost_model, while_loading)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not worker._model_uid_to_model
    assert not worker._claimed_replicas
    assert "model-a" not in lost_model._model_uid_to_replica_info
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_replica_that_loads_while_it_is_published_is_checked_again(lost_model):
    started = asyncio.Event()

    async def add_worker(*args, **kwargs):
        rejected = await lost_model.add_worker(*args, **kwargs)
        if not started.is_set():
            assert "model-a" in lost_model._model_uid_to_replica_info
            started.set()
            # It has loaded, and is deleted, before the Worker gets the answer.
            while not worker._claimed_replicas["model-a-rep0"]:
                await asyncio.sleep(0)
            await lost_model.remove_worker("worker-1")
            await _delete(lost_model)
        return rejected

    async def while_loading(model_uid):
        # The abilities of an LLM may change when it has loaded.
        worker._model_uid_to_model_spec[model_uid]["model_type"] = "embedding"
        registrations.append(asyncio.create_task(worker.get_supervisor_ref()))
        await asyncio.wait_for(started.wait(), 5)

    registrations: List[asyncio.Task] = []
    lost_model.ref.add_worker = add_worker
    worker = _RestartedWorker(lost_model, while_loading)
    await asyncio.wait_for(worker.recover(), 5)
    await registrations[0]

    assert not worker._model_uid_to_model
    assert not worker._claimed_replicas
    assert "model-a" not in lost_model._model_uid_to_replica_info


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("registration", [1, 2])
async def test_replica_deleted_before_late_answer_is_checked_again(
    lost_model, registration, sibling
):
    if sibling:
        await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])
    answers = []

    async def add_worker(*args, **kwargs):
        rejected = await lost_model.add_worker(*args, **kwargs)
        if worker.loaded:
            answers.append(rejected)
            if len(answers) == registration:
                # The loaded replica is served. Before the Worker gets this answer,
                # it is cut off, and the model is deleted.
                await lost_model.remove_worker("worker-1")
                await (_delete_model if sibling else _delete)(lost_model)
        return rejected

    lost_model.ref.add_worker = add_worker
    worker = _RestartedWorker(lost_model)
    await worker.recover()
    assert answers[:registration] == [[]] * registration
    if registration == 2:
        # The recovery is over. The next status report finds the Worker unknown.
        worker._registered = False
        await _report_status(worker)

    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meanwhile, address",
    [
        (_drop_worker, "worker-1"),
        (_restart_supervisor, "worker-1"),
        (_delete_other_replica, "worker-1"),
        (_fail_to_launch, "worker-1"),
        (_cancel_launch, "worker-1"),
        (_fail_to_launch_on_lost_worker, "worker-1"),
        (_fail_to_launch_after_restart, "worker-1"),
        (_fail_to_load_on_lost_worker, "worker-1"),
        (_cancel_launch_on_lost_worker, "worker-1"),
        (_roll_back_scale_up, "worker-1"),
        (_remove_other_lost_replicas, "worker-1"),
        (_delete_launch, None),
        (_delete_launch_on_lost_worker, None),
        (_delete_launch_after_restart, None),
        (_delete_first_replica, None),
        (_delete_all_other_replicas, None),
        (_delete_model, None),
        (_launch_elsewhere, "worker-3"),
        (_serve_elsewhere_after_failed_launch, "worker-2"),
    ],
)
async def test_recovered_replica_is_checked_when_its_worker_returns(
    lost_model, meanwhile, address
):
    others = ["model-a-rep1", "model-a-rep2"]
    await lost_model.add_worker("worker-2", replica_model_uids=others)
    worker = _RestartedWorker(lost_model)
    await worker.recover()
    assert "model-a-rep0" in lost_model._replica_model_uid_to_worker

    # The Worker is cut off some time after the recovery.
    await _drop_worker(lost_model)
    await meanwhile(lost_model)
    worker._registered = False
    await _report_status(worker)

    assert bool(worker._model_uid_to_model) is (address == "worker-1")
    route = lost_model._replica_model_uid_to_worker.get("model-a-rep0")
    assert (route and route.address) == address


@pytest.mark.asyncio
async def test_refused_replica_is_not_asked_for_its_capabilities(
    lost_model, monkeypatch
):
    await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep1"])
    worker = _RestartedWorker(lost_model)
    await worker.recover()
    await _drop_worker(lost_model)
    await _launch_elsewhere(lost_model)
    info = lost_model._model_uid_to_replica_info["model-a"]
    info.replica_capabilities = {0: frozenset({"tools"})}
    get_model = AsyncMock(side_effect=ConnectionRefusedError)
    monkeypatch.setattr(DummyReplicaWorkerRef, "get_model", get_model)

    worker._registered = False
    await _report_status(worker)

    get_model.assert_not_awaited()
    assert not worker._model_uid_to_model


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True])
async def test_deleted_model_is_not_published_if_stopping_it_fails(lost_model, stopped):
    await _lose_replica(lost_model, "model-b-rep0")
    reserved = []

    async def while_loading(model_uid):
        if model_uid == "model-a-rep0":
            await lost_model.terminate_model("model-a")
        reserved.append(("model-a", 0) in lost_model._recovering_replicas)

    attempts = []

    async def fail(model_uid, **kwargs):
        attempts.append(model_uid)
        if len(attempts) == 1:
            # A status report registers the Worker again in the meantime.
            worker._registered = False
            await asyncio.wait_for(worker.get_supervisor_ref(), 5)
        if stopped:
            await stop(model_uid, **kwargs)
        raise RuntimeError

    uids = ["model-a-rep0", "model-b-rep0"]
    worker = _RestartedWorker(lost_model, while_loading, uids)
    stop, worker._terminate_model = worker._terminate_model, fail
    await worker.recover()

    assert set(attempts) == {"model-a-rep0"}
    assert (len(attempts) == 1) is stopped
    assert reserved == [True, not stopped]
    assert list(lost_model._model_uid_to_replica_info) == ["model-b"]
    if not stopped:
        # The Worker still holds the model. The next registration tries again.
        await worker._stop_rejected_task
        assert worker._registered
        assert list(worker._model_uid_to_model) == uids
        await _refuse_launch(lost_model)
        worker._terminate_model = stop
        worker._registered = False
        await _report_status(worker)
    assert list(worker._model_uid_to_model) == ["model-b-rep0"]
    assert list(worker._claimed_replicas) == ["model-b-rep0"]
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_status_report_does_not_wait_for_rejected_replica(lost_model):
    proceed = asyncio.Event()

    async def while_loading(model_uid):
        await lost_model.terminate_model("model-a")
        lost_model.ref.add_worker = AsyncMock(side_effect=ConnectionError)

    async def stop_slowly(model_uid, **kwargs):
        await proceed.wait()
        await stop(model_uid, **kwargs)

    worker = _RestartedWorker(lost_model, while_loading)
    stop, worker._terminate_model = worker._terminate_model, stop_slowly
    await worker.recover()
    lost_model.ref.add_worker = lost_model.add_worker

    for _ in range(2):
        # Heartbeats would be late if it took longer than the health check.
        worker._registered = False
        await asyncio.wait_for(worker.get_supervisor_ref(), 5)
    assert worker._model_uid_to_model
    await _refuse_launch(lost_model)

    proceed.set()
    await _report_status(worker)
    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_recovery_waits_for_rejected_replica_to_stop(lost_model):
    await _lose_replica(lost_model, "model-b-rep0")
    order = []

    async def while_loading(model_uid):
        order.append(model_uid)
        if model_uid == "model-a-rep0":
            await lost_model.terminate_model("model-a")
        else:
            # The UID of the first model is free again.
            assert list(lost_model._recovering_replicas) == [("model-b", 0)]

    async def stop_slowly(model_uid, **kwargs):
        await asyncio.sleep(0.05)
        await stop(model_uid, **kwargs)
        order.append("stopped")

    uids = ["model-a-rep0", "model-b-rep0"]
    worker = _RestartedWorker(lost_model, while_loading, uids)
    stop, worker._terminate_model = worker._terminate_model, stop_slowly
    await worker.recover()

    # The second model may need the devices of the first.
    assert order == ["model-a-rep0", "stopped", "model-b-rep0"]
    assert list(lost_model._model_uid_to_replica_info) == ["model-b"]
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_worker_stops_replica_of_retired_model(lost_model):
    async def while_loading(model_uid):
        lost_model._retired_xavier_models.add("model-a")

    worker = _RestartedWorker(lost_model, while_loading)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert not worker._model_uid_to_model
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", ["nothing", "deleted", "launched again"])
@pytest.mark.parametrize("address", ["worker-1", "worker-2"])
@pytest.mark.parametrize("step", ["while_downloading", "while_loading"])
async def test_second_replica_of_lost_model_is_checked_too(
    lost_model, step, address, meanwhile
):
    await _lose_replica(lost_model, "model-a-rep1", address)

    async def check(model_uid):
        if model_uid == "model-a-rep1":
            # The first replica serves the model again.
            info = lost_model._model_uid_to_replica_info["model-a"]
            assert info.active_replica_ids == [0]
            if meanwhile != "nothing":
                await lost_model.terminate_model("model-a")
                # A new launch does not have to wait for the second replica.
                lost_model._check_model_not_recovering("model-a")
            if meanwhile == "launched again":
                await lost_model.add_worker("worker-3", replica_model_uids=uids[:1])

    uids = ["model-a-rep0", "model-a-rep1"]
    if address == "worker-1":
        workers = [_RestartedWorker(lost_model, uids=uids)]
    else:
        workers = [
            _RestartedWorker(lost_model),
            _RestartedWorker(lost_model, uids=uids[1:], address=address),
        ]
    for worker in workers:
        setattr(worker, step, check)
        await worker.recover()

    assert [uid for worker in workers for uid in worker.loaded] == uids
    running = [uid for worker in workers for uid in worker._model_uid_to_model]
    assert running == (uids if meanwhile == "nothing" else [])
    published = {"nothing": uids, "deleted": [], "launched again": uids[:1]}
    assert list(lost_model._replica_model_uid_to_worker) == published[meanwhile]
    status = "TERMINATED" if meanwhile == "deleted" else "READY"
    assert _model_a_record(lost_model).status == status
    assert not lost_model._recovering_replicas


async def _delete_replica(supervisor):
    await _delete_first_replica(supervisor)
    # A new replica gets another ID until the Worker has stopped this one.
    assert list(supervisor._recovering_replicas) == [("model-a", 0)]


async def _lose_other_replica_and_delete_model(supervisor):
    await supervisor.add_worker("worker-2", replica_states=[])
    await supervisor.terminate_model("model-a")


@pytest.mark.asyncio
@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize(
    "meanwhile, recovered",
    [
        (_restart_supervisor, True),
        (_delete_other_replica, True),
        (_delete_replica, False),
        (_delete_model, False),
        (_lose_other_replica_and_delete_model, False),
    ],
)
async def test_replica_of_running_model_is_checked_too(
    lost_model, meanwhile, recovered, known
):
    await lost_model.add_worker(
        "worker-2", replica_model_uids=["model-a-rep1", "model-a-rep2"]
    )
    await _lose_replica(lost_model, "model-a-rep0")
    # It only relaunches models without replicas.
    await _enable_autostart(lost_model)
    if not known:
        # The Supervisor was restarted after worker-1 had crashed.
        lost_model._unexpected_down_replicas.clear()
        lost_model._lost_replica_workers.clear()

    async def while_loading(model_uid):
        await meanwhile(lost_model)

    worker = _RestartedWorker(lost_model, while_loading)
    await worker.recover()

    assert worker.loaded == ["model-a-rep0"]
    assert ("model-a-rep0" in worker._model_uid_to_model) is recovered
    routes = lost_model._replica_model_uid_to_worker
    assert ("model-a-rep0" in routes) is recovered
    assert not lost_model._recovering_replicas
    if routes:
        record = _model_a_record(lost_model)
        assert record.status == "READY"
        assert {row.replica_model_uid for row in record.replica_statuses} == set(routes)


@pytest.mark.asyncio
@pytest.mark.parametrize("last_replica", [False, True])
@pytest.mark.parametrize("step", ["claim", "load"])
async def test_replica_is_not_recovered_while_model_is_being_deleted(
    lost_model, monkeypatch, step, last_replica
):
    await _lose_replica(lost_model, "model-a-rep1")
    guard = lost_model._status_guard_ref
    update_instance_info = guard.update_instance_info
    waiting, recovered = asyncio.Event(), asyncio.Event()
    deletion = []

    async def wait():
        waiting.set()
        await asyncio.wait_for(recovered.wait(), 5)

    async def terminate_model(self, model_uid):
        if not last_replica:
            # The Worker takes a while to stop the first replica.
            await wait()
        await worker.terminate_model(model_uid)

    async def update_status(model_uid, updates):
        if updates.get("replica") == 0 and not waiting.is_set():
            await wait()
        await update_instance_info(model_uid, updates)

    async def start_deletion():
        delete = (
            lost_model.terminate_model_replica("model-a", 0)
            if last_replica
            else lost_model.terminate_model("model-a")
        )
        deletion.append(asyncio.create_task(delete))
        await asyncio.wait_for(waiting.wait(), 5)

    async def describe_model(model_uid):
        # The Worker asks this right before it claims the second replica.
        if step == "claim" and worker.loaded:
            await start_deletion()
        return await lost_model.describe_model(model_uid)

    async def while_loading(model_uid):
        if step == "load" and model_uid == "model-a-rep1":
            await start_deletion()

    monkeypatch.setattr(DummyReplicaWorkerRef, "terminate_model", terminate_model)
    guard.update_instance_info = update_status
    lost_model.ref.describe_model = describe_model
    uids = ["model-a-rep0", "model-a-rep1"]
    worker = _RestartedWorker(lost_model, while_loading, uids)
    await worker.recover()
    assert worker.loaded == (uids if step == "load" else uids[:1])
    assert list(worker._model_uid_to_model) == ([] if last_replica else uids[:1])

    recovered.set()
    await deletion[0]
    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info
    assert not lost_model._replica_model_uid_to_worker
    assert not lost_model._recovering_replicas


async def _fail_to_scale_up(supervisor):
    added = {"replica_id": 1, "replica_model_uid": "model-a-rep1"}
    supervisor._add_model_replica = AsyncMock(side_effect=[added, RuntimeError])
    with pytest.raises(RuntimeError):
        await supervisor.add_model_replicas("model-a", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("back", ["during the call", "after the call"])
@pytest.mark.parametrize(
    "delete", [_delete_model, _delete_other_replica, _fail_to_scale_up]
)
async def test_worker_that_restarts_during_deletion_does_not_recover_model(
    lost_model, monkeypatch, delete, back
):
    await lost_model.add_worker("worker-1", replica_model_uids=["model-a-rep1"])
    await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep0"])
    worker = _RestartedWorker(lost_model, uids=["model-a-rep1"])

    async def register_and_recover():
        await lost_model.add_worker("worker-1", replica_states=[])
        await worker.recover()

    async def terminate_model(self, model_uid):
        # The new process on worker-1 does not know the replica.
        if back == "during the call" and self.address == "worker-1":
            await register_and_recover()

    monkeypatch.setattr(DummyReplicaWorkerRef, "terminate_model", terminate_model)
    await delete(lost_model)
    if back == "after the call":
        await register_and_recover()

    assert not worker.loaded
    assert "model-a-rep1" not in lost_model._replica_model_uid_to_worker
    assert not lost_model._recovering_replicas

    # A later launch with the same UID can be recovered again.
    await _lose_replica(lost_model, "model-a-rep1")
    await worker.recover()
    assert worker.loaded == ["model-a-rep1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["claim", "load"])
async def test_lost_replica_that_is_added_again_is_not_recovered(lost_model, step):
    await _lose_replica(lost_model, "model-a-rep1", "worker-2")
    await _RestartedWorker(lost_model).recover()

    async def scale_up(*args):
        # It uses the free replica ID.
        lost_model._replicas_loading.add(("model-a", 1))

    if step == "claim":
        await scale_up()
    worker = _RestartedWorker(lost_model, scale_up, ["model-a-rep1"], "worker-2")
    await worker.recover()

    assert worker.loaded == (["model-a-rep1"] if step == "load" else [])
    assert not worker._model_uid_to_model
    assert "model-a-rep1" not in lost_model._replica_model_uid_to_worker
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call", ["describe_model", "claim_lost_replica", "while_downloading"]
)
async def test_model_launched_again_is_left_alone(lost_model, call):
    worker = _RestartedWorker(lost_model)
    target = worker if call == "while_downloading" else lost_model.ref

    async def launch_first(*args):
        # The Supervisor publishes the new launch when the Worker is done.
        lost_model._clear_unexpected_down_replicas("model-a")
        setattr(target, call, AsyncMock())
        await worker.launch_builtin_model(model_uid="model-a-rep0")
        raise ConnectionError

    setattr(target, call, launch_first)
    await worker.recover()
    await worker.get_supervisor_ref()

    assert list(worker._model_uid_to_model) == ["model-a-rep0"]
    assert "model-a" in lost_model._model_uid_to_replica_info


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["claim", "load"])
async def test_replica_that_is_back_elsewhere_is_not_recovered(lost_model, step):
    async def reconnect_worker_2(*args):
        # It was cut off before the launch on worker-1 and still holds a copy.
        await lost_model.add_worker("worker-2", replica_model_uids=["model-a-rep0"])

    async def claim(*args):
        granted = lost_model.claim_lost_replica(*args)
        await reconnect_worker_2()
        return granted

    if step == "claim":
        lost_model.ref.claim_lost_replica = claim
    guard = lost_model._status_guard_ref
    guard.update_instance_info = AsyncMock(side_effect=guard.update_instance_info)
    worker = _RestartedWorker(
        lost_model, reconnect_worker_2 if step == "load" else None
    )
    await worker.recover()

    assert not worker._model_uid_to_model
    assert lost_model._replica_model_uid_to_worker["model-a-rep0"].address == "worker-2"
    # Stopping the copy on worker-1 does not concern the model.
    updates = [call.args[1] for call in guard.update_instance_info.await_args_list]
    assert {info.get("status", "READY") for info in updates} <= {"READY"}
    assert _model_a_record(lost_model).status == "READY"
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["while_downloading", "while_loading"])
async def test_model_that_fails_to_load_is_not_published(lost_model, step):
    worker = _RestartedWorker(lost_model)
    setattr(worker, step, AsyncMock(side_effect=RuntimeError))
    await worker.recover()

    assert not worker._model_uid_to_model
    assert "model-a" not in lost_model._model_uid_to_replica_info
    assert not lost_model._recovering_replicas
    assert not worker._claimed_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, RuntimeError])
async def test_recovered_model_does_not_wait_for_the_next_one(lost_model, error):
    await _lose_replica(lost_model, "model-b-rep0")
    seen = []

    async def while_loading(model_uid):
        if model_uid == "model-b-rep0":
            seen.append("model-a" in lost_model._model_uid_to_replica_info)
            seen.append(list(lost_model._recovering_replicas))
        elif error is not None:
            raise error

    uids = ["model-a-rep0", "model-b-rep0"]
    await _RestartedWorker(lost_model, while_loading, uids).recover()

    # model-a runs already, or can be launched again if it failed to load.
    assert seen == [error is None, [("model-b", 0)]]
    assert "model-b" in lost_model._model_uid_to_replica_info
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
async def test_interrupted_recovery_releases_model(lost_model, error):
    worker = _RestartedWorker(lost_model, AsyncMock(side_effect=error))
    await worker.get_supervisor_ref()
    if error is RuntimeError:
        await worker.recover()
    else:
        with pytest.raises(error):
            await worker.recover()
        await lost_model.remove_worker("worker-1")

    assert _model_a_record(lost_model).status == "TERMINATED"
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError, None])
async def test_lost_answer_does_not_block_model(lost_model, monkeypatch, error):
    async def claim(*args):
        assert lost_model.claim_lost_replica(*args)
        if error is not None:
            raise error
        await asyncio.sleep(30)

    monkeypatch.setattr(worker_module, "_SUPERVISOR_INIT_TIMEOUT", 0.5)
    worker = _RestartedWorker(lost_model)
    worker._supervisor_ref.claim_lost_replica = claim
    # Status reports wait for the claim, too.
    await asyncio.wait_for(worker.recover(), 5)

    assert not worker._model_uid_to_model
    assert not lost_model._recovering_replicas


@pytest.mark.asyncio
async def test_worker_that_is_gone_does_not_block_model(lost_model):
    await lost_model.remove_worker("worker-1")
    # It asks before it notices that the Supervisor has dropped it.
    assert lost_model.claim_lost_replica("worker-1", "model-a-rep0")

    lost_model._check_model_not_recovering("model-a")


@pytest.mark.asyncio
async def test_worker_sends_heartbeats_while_recovering_models(monkeypatch):
    heartbeat = threading.Event()
    seen = []

    async def recover():
        seen.append(await asyncio.to_thread(heartbeat.wait, 5))

    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    worker.address = "worker-1"
    worker._supervisor_ref = SimpleNamespace()
    worker._get_supervisor_ref_with_generation = AsyncMock()
    worker._start_metrics_service = Mock()
    worker._try_recover_models = recover
    worker.heartbeat = AsyncMock(side_effect=heartbeat.set)
    worker.report_status = AsyncMock()
    monkeypatch.setattr(worker_module, "XINFERENCE_DISABLE_HEALTH_CHECK", False)
    monkeypatch.setattr(worker_module, "purge_dir", Mock())
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())
    try:
        await worker._activate_worker(recover=True)
    finally:
        worker._stop_worker_services()

    # The Supervisor drops a Worker that stays silent while it loads models.
    assert seen == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_restart", [False, True])
async def test_ocria_nano_recovery_drops_legacy_gpu_reservations(worker_restart):
    model_uid = "nano-rep0"
    launch_args = {
        "model_uid": model_uid,
        "model_name": "OCRia-nano-1",
        "model_type": "image",
        "n_gpu": "auto",
        "gpu_idx": [0],
    }
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_name": "OCRia-nano-1"}),
        can_recover_model=AsyncMock(return_value=True),
    )
    worker = SimpleNamespace(
        address="worker-0:9978",
        _supervisor_ref=supervisor,
        _load_persisted_launch_args=lambda: {model_uid: launch_args},
        _persist_launch_args=Mock(),
        get_supervisor_ref=AsyncMock(return_value=supervisor),
        launch_builtin_model=AsyncMock(return_value="subpool"),
        wait_for_load=AsyncMock(),
    )
    if worker_restart:
        await WorkerActor._try_recover_models(worker)
    else:
        await WorkerActor.recover_model(worker, launch_args)

    worker.launch_builtin_model.assert_awaited_once_with(
        **dict(launch_args, n_gpu=None, gpu_idx=None)
    )
    worker.wait_for_load.assert_awaited_once_with(model_uid)
    assert launch_args["n_gpu"] == "auto"
    assert launch_args["gpu_idx"] == [0]


@pytest.mark.asyncio
async def test_try_recover_models_migrates_legacy_replica_uid(monkeypatch):
    import xinference.core.worker as worker_module

    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    legacy_replica_uid = "test-model-0"
    replica_model_uid = "test-model-rep0"

    class _SupervisorRef:
        def __init__(self):
            self.describe_model_calls = []

        async def describe_model(self, model_uid):
            self.describe_model_calls.append(model_uid)
            if model_uid == "test-model":
                return {"some": "info"}
            return None

    class _MockWorker:
        def __init__(self):
            self._supervisor_ref = _SupervisorRef()
            self.launch_model_uid = None
            self.wait_for_load_called_with = None

        def _load_persisted_launch_args(self):
            return {
                legacy_replica_uid: {
                    "model_uid": legacy_replica_uid,
                    "model_name": "test-model",
                }
            }

        async def launch_builtin_model(self, **kwargs):
            self.launch_model_uid = kwargs["model_uid"]
            return "mock-subpool-address"

        async def wait_for_load(self, model_uid):
            self.wait_for_load_called_with = model_uid

        def _persist_launch_args(self):
            pass

    worker = _MockWorker()
    await WorkerActor._try_recover_models(worker)

    assert worker._supervisor_ref.describe_model_calls == [
        legacy_replica_uid,
        "test-model",
    ]
    assert worker.launch_model_uid == replica_model_uid
    assert worker.wait_for_load_called_with == replica_model_uid


@pytest.mark.asyncio
async def test_remove_model_cache_removes_mlx_video_derived_artifacts(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "wan-mlx"
    cache_dir.mkdir(parents=True)
    converted_dir = Path(f"{cache_dir}.mlx-video")
    converted_dir.mkdir()
    (converted_dir / "model.safetensors").write_bytes(b"converted")
    conversion_lock = Path(f"{converted_dir}.lock")
    conversion_lock.write_text("")
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()
    paths = WorkerActor._discover_cache_removal_paths("wan-mlx", str(cache_dir))
    assert str(converted_dir) in paths
    assert str(conversion_lock) in paths

    assert await remove_test_cache(worker, "wan-mlx")
    assert not cache_dir.exists()
    assert not converted_dir.exists()
    assert conversion_lock.exists()


def test_resolve_image_download_repositories_includes_auxiliary_models(monkeypatch):
    from xinference.model.image import core as image_core

    controlnet_spec = SimpleNamespace(
        model_name="canny",
        model_id="org/controlnet-canny",
        model_hub="modelscope",
        model_uri=None,
    )
    model_spec = SimpleNamespace(
        model_name="demo-image",
        model_id="org/demo-image",
        model_hub="huggingface",
        model_uri=None,
        model_ability=[],
        default_model_config={"controlnet": "canny"},
        controlnet=[controlnet_spec],
        gguf_model_id="org/demo-image-gguf",
        lightning_model_id="org/demo-image-lightning",
    )
    monkeypatch.setattr(
        image_core,
        "match_diffusion",
        lambda name, hub, *, quantization=None: model_spec,
    )
    payload = {
        "model_type": "image",
        "model_name": "demo-image",
        "download_hub": "huggingface",
        "gguf_quantization": "q4_k_m",
        "lightning_version": "4-step",
    }

    repositories = WorkerActor._resolve_model_download_repositories(payload)

    assert {
        (repository["model_hub"], repository["model_id"]) for repository in repositories
    } == {
        ("huggingface", "org/demo-image"),
        ("modelscope", "org/controlnet-canny"),
        ("huggingface", "org/demo-image-gguf"),
        ("huggingface", "org/demo-image-lightning"),
    }

    local_repositories = WorkerActor._resolve_model_download_repositories(
        {**payload, "model_path": "/models/local-image"}
    )
    assert {
        (repository["model_hub"], repository["model_id"])
        for repository in local_repositories
    } == {
        ("modelscope", "org/controlnet-canny"),
        ("huggingface", "org/demo-image-gguf"),
        ("huggingface", "org/demo-image-lightning"),
    }


@pytest.mark.parametrize(
    "overrides, error",
    [
        (
            {"model_format": "ggufv2"},
            r"no matching spec.*model_format='ggufv2'.*download_hub='modelscope'",
        ),
        (
            {"download_hub": "huggingface"},
            r"no matching spec.*model_format='mlx'.*download_hub='huggingface'",
        ),
        (
            {"model_name": "unknown-cache-model"},
            "Model unknown-cache-model is no longer registered",
        ),
    ],
    ids=["unsupported-format", "unsupported-hub", "unregistered-model"],
)
def test_resolve_llm_download_repositories_reports_spec_mismatch(
    monkeypatch, tmp_path, overrides, error
):
    from xinference.model.llm import custom, llm_family
    from xinference.model.llm.cache_manager import LLMCacheManager

    family = llm_family.LLMFamilyV2(
        version=2,
        model_name="cache-test-mlx-model",
        model_lang=["en"],
        model_ability=["chat"],
        model_specs=[
            llm_family.MLXLLMSpecV2(
                model_format="mlx",
                model_size_in_billions=1,
                model_id="org/cache-test-mlx-model",
                model_hub="modelscope",
                quantization="4bit",
            )
        ],
    )
    monkeypatch.setattr(llm_family, "BUILTIN_LLM_FAMILIES", [family])
    monkeypatch.setattr(custom, "get_user_defined_llm_families", lambda: [])
    monkeypatch.setattr(
        LLMCacheManager, "get_cache_dir_for_spec", lambda *_args: tmp_path / "uncached"
    )

    with pytest.raises(ValueError, match=error):
        WorkerActor._resolve_model_download_repositories(
            {
                "model_name": family.model_name,
                "model_format": "mlx",
                "model_size_in_billions": 1,
                "quantization": "4bit",
                "download_hub": "modelscope",
                **overrides,
            }
        )


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
def test_minicpmo55_processor_repositories(hub):
    resolve = WorkerActor._resolve_model_download_repositories
    payload = dict(
        model_name="MiniCPM-o-5.5",
        model_format="pytorch",
        quantization="Int4",
        download_hub=hub,
    )
    org = "openbmb" if hub == "huggingface" else "OpenBMB"
    primary = {"model_hub": hub, "model_id": f"{org}/MiniCPM-o-5_5-int4"}
    companion = {"model_hub": hub, "model_id": f"{org}/MiniCPM-o-5_5-GPTQ"}
    assert resolve(payload) == [primary, companion]
    assert resolve(dict(payload, processor_path="/processor")) == [primary]
    assert resolve(dict(payload, model_path="/local")) == []
    assert resolve(dict(payload, model_format="gptq")) == [companion]
    assert len(resolve(dict(payload, model_format="awq"))) == 1
    assert len(resolve(dict(payload, quantization="none"))) == 1


def test_resolve_llm_download_repositories_includes_drafter(monkeypatch):
    from xinference.model.llm import llm_family

    model_spec = SimpleNamespace(
        model_id="google/gemma-4",
        model_hub="huggingface",
        model_uri=None,
        draft_model_id="google/gemma-4-assistant-{draft_quantization}",
        draft_model_file_name_template=None,
        draft_quantizations=["int4"],
    )
    family = SimpleNamespace(model_specs=[model_spec])
    monkeypatch.setattr(llm_family, "match_llm", lambda *_args: family)

    repositories = WorkerActor._resolve_model_download_repositories(
        {
            "model_type": "LLM",
            "model_name": "gemma-4",
            "model_format": "pytorch",
            "model_size_in_billions": 4,
            "quantization": "none",
            "download_hub": "huggingface",
            "enable_mtp": "true",
            "draft_quantization": "int4",
        }
    )

    assert repositories == [
        {"model_hub": "huggingface", "model_id": "google/gemma-4"},
        {
            "model_hub": "huggingface",
            "model_id": "google/gemma-4-assistant-int4",
        },
    ]


def test_delete_incomplete_download_removes_exact_modelscope_repository(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    modelscope_root = tmp_path / "modelscope"
    repository = modelscope_root / "models" / "google--gemma-4-E2B-it"
    snapshot = repository / "snapshots" / "master"
    snapshot.mkdir(parents=True)
    incomplete = snapshot / "model.safetensors.incomplete"
    incomplete.write_bytes(b"partial-weights")

    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "huggingface"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(modelscope_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "openmind"))
    monkeypatch.setenv("CSGHUB_CACHE", str(tmp_path / "csghub"))

    payload = {
        "_download_repositories": [
            {
                "model_hub": "modelscope",
                "model_id": "google/gemma-4-E2B-it",
            }
        ]
    }
    paths = WorkerActor._download_repository_paths(payload)
    result = WorkerActor._remove_download_repository_paths(paths, set())

    assert not repository.exists()
    assert result["removed_bytes"] == len(b"partial-weights")
    assert result["removed_repositories"] == [str(repository)]


def test_delete_incomplete_download_preserves_referenced_repository(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "shared-model"
    cache_dir.mkdir(parents=True)
    modelscope_root = tmp_path / "modelscope"
    repository = modelscope_root / "models" / "org--shared-model"
    snapshot = repository / "snapshots" / "master"
    snapshot.mkdir(parents=True)
    config = snapshot / "config.json"
    config.write_text("{}")
    incomplete = snapshot / "model.safetensors.incomplete"
    incomplete.write_bytes(b"partial")
    (cache_dir / "config.json").symlink_to(config)

    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "huggingface"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(modelscope_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "openmind"))
    monkeypatch.setenv("CSGHUB_CACHE", str(tmp_path / "csghub"))

    payload = {
        "_download_repositories": [
            {"model_hub": "modelscope", "model_id": "org/shared-model"}
        ]
    }
    paths = WorkerActor._download_repository_paths(payload)
    result = WorkerActor._remove_download_repository_paths(paths, set())

    assert repository.exists()
    assert config.exists()
    assert not incomplete.exists()
    assert result["preserved_repositories"] == [str(repository)]


def test_delete_incomplete_download_rejects_repository_used_by_other_task(
    tmp_path, monkeypatch
):
    modelscope_root = tmp_path / "modelscope"
    repository = modelscope_root / "models" / "org--shared-model"
    repository.mkdir(parents=True)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "huggingface"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(modelscope_root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "openmind"))
    monkeypatch.setenv("CSGHUB_CACHE", str(tmp_path / "csghub"))

    with pytest.raises(RuntimeError, match="another download task"):
        WorkerActor._remove_download_repository_paths(
            {str(repository)}, {str(repository)}
        )

    assert repository.exists()


@pytest.mark.asyncio
async def test_remove_model_cache_refuses_active_mlx_conversion(tmp_path, monkeypatch):
    from filelock import FileLock

    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "wan-mlx"
    cache_dir.mkdir(parents=True)
    converted_dir = Path(f"{cache_dir}.mlx-video")
    conversion_lock_path = Path(f"{converted_dir}.lock")
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    conversion_started = threading.Event()
    finish_conversion = threading.Event()

    def convert():
        with FileLock(str(conversion_lock_path), preserve_lock_file=True):
            conversion_started.set()
            assert finish_conversion.wait(timeout=5)
            converted_dir.mkdir()
            (converted_dir / "model.safetensors").write_bytes(b"converted")

    conversion_thread = threading.Thread(target=convert)
    conversion_thread.start()
    assert conversion_started.wait(timeout=5)

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    try:
        assert await remove_test_cache(_Worker(), "wan-mlx") is False
        assert cache_dir.is_dir()
    finally:
        finish_conversion.set()
        conversion_thread.join(timeout=5)
    assert not conversion_thread.is_alive()
    assert await remove_test_cache(_Worker(), "wan-mlx")
    assert not cache_dir.exists()
    assert not converted_dir.exists()
    assert conversion_lock_path.exists()


def test_wan_mlx_deletion_always_reserves_conversion_lock(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "Wan2.1-1.3B-mlx"
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))

    paths = WorkerActor._discover_cache_removal_paths("Wan2.1-1.3B-mlx", str(cache_dir))

    assert f"{cache_dir}.mlx-video.lock" in paths


def test_list_deletable_models_includes_drafters(tmp_path, monkeypatch):
    """Deleting a model's cache must also remove the drafters downloaded for
    speculative decoding, one per drafter quantization, instead of orphaning
    ~1GB directories next to it."""
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(tmp_path))
    cache_dir = tmp_path / "gemma-4-mlx-12b-4bit"
    cache_dir.mkdir()
    (cache_dir / "config.json").write_text("{}")

    # two drafter conversions downloaded for the same model
    for quant in ("bf16", "8bit"):
        draft_dir = tmp_path / f"gemma-4-mlx-12b-4bit-draft-{quant}"
        draft_dir.mkdir()
        (draft_dir / "model.safetensors").write_text("weights")

    # an unrelated model must not be swept up
    other = tmp_path / "gemma-4-mlx-2b-4bit-draft-bf16"
    other.mkdir()

    paths = WorkerActor._discover_cache_removal_paths(
        "gemma-4-mlx-12b-4bit", str(cache_dir)
    )

    assert str(cache_dir) in paths
    for quant in ("bf16", "8bit"):
        draft_dir = tmp_path / f"gemma-4-mlx-12b-4bit-draft-{quant}"
        assert str(draft_dir) in paths
        assert str(draft_dir / "model.safetensors") in paths
    assert str(other) not in paths


def test_list_deletable_models_keeps_shared_drafter_downloads(tmp_path, monkeypatch):
    """One drafter download is shared by every quantization of its target, so
    only our own cache entries may be deleted — resolving the links would take
    the download out from under the sibling quantizations."""
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(tmp_path))
    hub = tmp_path / "hub"
    hub.mkdir()
    blob = hub / "mtp-gemma-4-12b-it-BF16.gguf"
    blob.write_text("weights")
    snapshot = hub / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_text("weights")

    cache_dir = tmp_path / "gemma-4-ggufv2-12b-Q4_K_M"
    cache_dir.mkdir()

    # a gguf drafter: a real directory holding a link to the shared file
    gguf_draft = tmp_path / "gemma-4-ggufv2-12b-Q4_K_M-draft-BF16"
    (gguf_draft / "MTP").mkdir(parents=True)
    linked_file = gguf_draft / "MTP" / "mtp-gemma-4-12b-it-BF16.gguf"
    linked_file.symlink_to(blob)

    # a snapshot-style drafter: the cache entry is itself a link
    snapshot_draft = tmp_path / "gemma-4-ggufv2-12b-Q4_K_M-draft-Q8_0"
    snapshot_draft.symlink_to(snapshot, target_is_directory=True)

    paths = WorkerActor._discover_cache_removal_paths("gemma-4", str(cache_dir))

    assert str(gguf_draft) in paths
    assert str(linked_file) in paths
    assert str(snapshot_draft) in paths
    # what the links point at stays: it belongs to the hub cache, and the
    # target's other quantizations link to the very same download
    assert str(blob) not in paths
    assert str(snapshot) not in paths
    assert str(snapshot / "model.safetensors") not in paths


@pytest.mark.asyncio
async def test_remove_model_cache_deletes_nested_symlink_targets(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "nested-model"
    (cache_dir / "transformer").mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    snapshot = tmp_path / "modelscope" / "snapshots" / "master"
    (snapshot / "transformer").mkdir(parents=True)
    config = snapshot / "config.json"
    weights = snapshot / "transformer" / "model.safetensors"
    unrelated = snapshot / "unrelated.bin"
    config.write_text("{}")
    weights.write_text("weights")
    unrelated.write_text("keep")
    (cache_dir / "config.json").symlink_to(config)
    (cache_dir / "transformer" / "model.safetensors").symlink_to(weights)

    class _Tracker:
        def __init__(self):
            self.confirmed = []

        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            self.confirmed.append((model_version, address))

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    paths = WorkerActor._discover_cache_removal_paths("nested-model", str(cache_dir))
    assert str(cache_dir) in paths
    assert str(config) in paths
    assert str(weights) in paths
    assert str(unrelated) not in paths

    assert await remove_test_cache(worker, "nested-model")
    assert not cache_dir.exists()
    assert not config.exists()
    assert not weights.exists()
    assert unrelated.exists()
    assert worker._cache_tracker_ref.confirmed == [("nested-model", "127.0.0.1:0")]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_sibling_model", [False, True])
async def test_remove_model_cache_prunes_empty_modelscope_directories(
    tmp_path, monkeypatch, with_sibling_model
):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "glm-image"
    (cache_dir / "transformer").mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    modelscope_cache = tmp_path / "modelscope"
    models_root = modelscope_cache / "models"
    model_dir = models_root / "ZhipuAI--GLM-Image"
    snapshot = model_dir / "snapshots" / "master"
    (snapshot / "transformer").mkdir(parents=True)
    config = snapshot / "config.json"
    weights = snapshot / "transformer" / "model.safetensors"
    config.write_text("{}")
    weights.write_text("weights")
    (cache_dir / "config.json").symlink_to(config)
    (cache_dir / "transformer" / "model.safetensors").symlink_to(weights)

    sibling_model = models_root / "ZhipuAI--Another-Model"
    if with_sibling_model:
        sibling_model.mkdir()
        (sibling_model / "keep.bin").write_text("keep")

    monkeypatch.setenv("MODELSCOPE_CACHE", str(modelscope_cache))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "huggingface"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "openmind_hub"))

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    assert await remove_test_cache(_Worker(), "glm-image")
    assert not model_dir.exists()
    assert models_root.is_dir()
    assert sibling_model.exists() is with_sibling_model


@pytest.mark.asyncio
async def test_remove_model_cache_preserves_openmind_hub_root(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "openmind-model"
    cache_dir.mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    xdg_cache_home = tmp_path / "xdg-cache"
    openmind_home = xdg_cache_home / "openmind"
    openmind_hub_root = openmind_home / "hub"
    model_dir = openmind_hub_root / "models--org--model"
    snapshot = model_dir / "snapshots" / "main"
    snapshot.mkdir(parents=True)
    weights = snapshot / "model.safetensors"
    weights.write_text("weights")
    (cache_dir / "model.safetensors").symlink_to(weights)

    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache_home))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "huggingface"))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "modelscope"))

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    assert await remove_test_cache(_Worker(), "openmind-model")
    assert not model_dir.exists()
    assert openmind_hub_root.is_dir()
    assert openmind_home.is_dir()
    assert xdg_cache_home.is_dir()


@pytest.mark.asyncio
async def test_remove_model_cache_tracks_success_when_parent_pruning_fails(
    tmp_path, monkeypatch, caplog
):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "prune-failure-model"
    cache_dir.mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    huggingface_root = tmp_path / "huggingface"
    model_dir = huggingface_root / "models--org--model"
    snapshot = model_dir / "snapshots" / "main"
    snapshot.mkdir(parents=True)
    weights = snapshot / "model.safetensors"
    weights.write_text("weights")
    (cache_dir / "model.safetensors").symlink_to(weights)

    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(huggingface_root))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "modelscope"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))

    original_rmdir = os.rmdir

    def _fail_snapshot_pruning(path, *args, **kwargs):
        if os.path.realpath(path) == os.path.realpath(snapshot):
            raise OSError(errno.EACCES, "Permission denied", str(path))
        return original_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(worker_module.os, "rmdir", _fail_snapshot_pruning)

    class _Tracker:
        def __init__(self):
            self.confirmed = []

        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            self.confirmed.append((model_version, address))

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    assert await remove_test_cache(worker, "prune-failure-model")
    assert not cache_dir.exists()
    assert not weights.exists()
    assert snapshot.is_dir()
    assert worker._cache_tracker_ref.confirmed == [
        ("prune-failure-model", "127.0.0.1:0")
    ]
    assert "Fail to remove empty download directory" in caplog.text


@pytest.mark.asyncio
async def test_remove_model_cache_keeps_targets_used_by_another_cache(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    first_cache = cache_root / "v2" / "model-awq"
    second_cache = cache_root / "v2" / "model-gptq"
    first_cache.mkdir(parents=True)
    second_cache.mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    blob = tmp_path / "hub" / "shared.safetensors"
    blob.parent.mkdir()
    blob.write_text("shared weights")
    (first_cache / "model.safetensors").symlink_to(blob)
    second_link = second_cache / "model.safetensors"
    second_link.symlink_to(blob)

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(first_cache)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    paths = WorkerActor._discover_cache_removal_paths("model-awq", str(first_cache))
    assert str(blob) not in paths
    assert await remove_test_cache(worker, "model-awq")
    assert not first_cache.exists()
    assert blob.exists()
    assert second_link.exists()


@pytest.mark.asyncio
async def test_remove_model_cache_keeps_targets_used_by_model_uri(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    normal_cache = cache_root / "v2" / "normal-model"
    model_uri_cache = cache_root / "v2" / "local-model"
    normal_cache.mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    hub_model = tmp_path / "huggingface" / "models--org--shared"
    blob = hub_model / "blobs" / "weights"
    snapshot = hub_model / "snapshots" / "revision"
    blob.parent.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob.write_text("shared weights")
    (snapshot / "model.safetensors").symlink_to(blob)
    (snapshot / "loop").symlink_to(snapshot, target_is_directory=True)
    (normal_cache / "model.safetensors").symlink_to(blob)
    model_uri_cache.symlink_to(snapshot, target_is_directory=True)

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(normal_cache)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    paths = WorkerActor._discover_cache_removal_paths("normal-model", str(normal_cache))
    assert str(blob) not in paths
    assert await remove_test_cache(worker, "normal-model")
    assert not normal_cache.exists()
    assert blob.exists()
    assert (model_uri_cache / "model.safetensors").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_shared_cache", [False, True])
async def test_remove_model_cache_handles_file_copy_fallback(
    tmp_path, monkeypatch, with_shared_cache
):
    cache_root = tmp_path / "cache"
    first_cache = cache_root / "v2" / "first-model"
    second_cache = cache_root / "v2" / "second-model"
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils
    from ...model.utils import get_cache_source_paths, symlink_local_file

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    huggingface_root = tmp_path / "huggingface"
    source_model = huggingface_root / "models--org--copy-model"
    source = source_model / "snapshots" / "revision" / "model.safetensors"
    source.parent.mkdir(parents=True)
    source.write_text("source weights")
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(huggingface_root))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "modelscope"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "openmind_hub"))

    from huggingface_hub import file_download

    def _copy_file(source_path, destination_path, new_blob=False):
        assert new_blob is False
        shutil.copyfile(source_path, destination_path)

    monkeypatch.setattr(file_download, "_create_symlink", _copy_file)
    first_file = symlink_local_file(str(source), str(first_cache), "model.safetensors")
    assert not os.path.islink(first_file)
    assert get_cache_source_paths(str(first_cache)) == {str(source)}

    if with_shared_cache:
        second_file = symlink_local_file(
            str(source), str(second_cache), "model.safetensors"
        )

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(first_cache)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    paths = WorkerActor._discover_cache_removal_paths("first-model", str(first_cache))
    assert (str(source) not in paths) is with_shared_cache
    assert await remove_test_cache(worker, "first-model")
    assert not first_cache.exists()
    assert source.exists() is with_shared_cache
    if with_shared_cache:
        assert os.path.isfile(second_file)
        assert source_model.exists()
    else:
        assert not source_model.exists()
        assert huggingface_root.is_dir()


@pytest.mark.asyncio
async def test_remove_model_cache_ignores_unmanaged_manifest_paths(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "malicious-model"
    cache_dir.mkdir(parents=True)
    tensorizer_root = tmp_path / "tensorizer"
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    monkeypatch.setattr(
        worker_module, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )
    from ...model.llm.transformers import tensorizer_utils
    from ...model.utils import CACHE_SOURCE_MANIFEST

    monkeypatch.setattr(
        tensorizer_utils, "XINFERENCE_TENSORIZER_DIR", str(tensorizer_root)
    )

    huggingface_root = tmp_path / "huggingface"
    managed_source = (
        huggingface_root
        / "models--org--managed"
        / "snapshots"
        / "main"
        / "model.safetensors"
    )
    managed_source.parent.mkdir(parents=True)
    managed_source.write_text("managed weights")
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("must survive")
    (cache_dir / CACHE_SOURCE_MANIFEST).write_text(
        json.dumps(
            {
                "version": 1,
                "source_paths": [str(managed_source), str(unrelated)],
            }
        )
    )

    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(huggingface_root))
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "modelscope"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "openmind_hub"))
    monkeypatch.setenv("CSGHUB_CACHE", str(tmp_path / "csghub"))

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    paths = WorkerActor._discover_cache_removal_paths("malicious-model", str(cache_dir))
    assert str(managed_source) in paths
    assert str(unrelated) not in paths
    assert await remove_test_cache(worker, "malicious-model")
    assert not cache_dir.exists()
    assert not managed_source.exists()
    assert unrelated.read_text() == "must survive"
    assert huggingface_root.is_dir()


@pytest.mark.asyncio
async def test_remove_model_uri_cache_only_unlinks_cache_entry(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cache_dir = cache_root / "v2" / "local-model"
    cache_dir.parent.mkdir(parents=True)
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))

    source = tmp_path / "user-model"
    source.mkdir()
    weights = source / "model.safetensors"
    weights.write_text("user weights")
    cache_dir.symlink_to(source, target_is_directory=True)

    class _Tracker:
        async def list_deletable_models(self, model_version, address):
            return str(cache_dir)

        async def confirm_and_remove_model(self, model_version, address):
            pass

    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = _Tracker()
            self.address = "127.0.0.1:0"

    worker = _Worker()

    assert await remove_test_cache(worker, "local-model")
    assert not cache_dir.exists()
    assert source.exists()
    assert weights.exists()


def test_list_deletable_models_rejects_unmanaged_source(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(cache_root))
    source = tmp_path / "flexible-model"
    source.mkdir()

    with pytest.raises(ValueError, match="outside the Xinference cache directory"):
        WorkerActor._discover_cache_removal_paths("flexible-model", str(source))


@pytest.mark.asyncio
async def test_update_cache_status_skips_when_cache_tracker_ref_is_none():
    # get_supervisor_ref core init can fail and _clear_supervisor_refs leaves
    # _cache_tracker_ref as None. update_cache_status must not AttributeError,
    # matching list_cached_models / record_model_version.
    class _Worker:
        def __init__(self):
            self._cache_tracker_ref = None
            self.address = "offline-cache-worker"

    worker = _Worker()
    await WorkerActor.update_cache_status(
        worker,
        "bge-m3",
        {
            "model_version": "bge-m3",
            "model_file_location": "/tmp/bge-m3",
        },
    )
    await WorkerActor.update_cache_status(
        worker,
        "sdxl",
        [{"model_file_location": "/tmp/sdxl"}],
    )


@pytest.mark.asyncio
async def test_get_model_ability_handles_missing_model_family_ability():
    assert await WorkerActor._get_model_ability(
        None, SimpleNamespace(), "flexible"
    ) == ["flexible"]
    assert await WorkerActor._get_model_ability(
        None,
        SimpleNamespace(model_family=SimpleNamespace(model_ability=None)),
        "embedding",
    ) == ["embed"]


@pytest.mark.asyncio
async def test_terminate_missing_model_does_not_destroy_none(setup_pool, monkeypatch):
    from unittest.mock import AsyncMock

    worker = await xo.create_actor(
        MockWorkerActorRealTerminate,
        address=setup_pool.external_address,
        uid=WorkerActor.default_uid(),
        supervisor_address="test",
        main_pool=setup_pool,
        cuda_devices=[0],
    )
    destroy = AsyncMock()
    monkeypatch.setattr(xo, "destroy_actor", destroy)
    await worker.terminate_model("already-removed-rep0")
    await worker.terminate_model("already-removed-rep0")
    destroy.assert_not_called()
    presence = await worker.get_launch_state_presence_for_test("already-removed-rep0")
    assert not any(presence.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("scale_in", [False, True])
async def test_guarded_drain_delete_finishes_teardown_without_recovering_target(
    monkeypatch,
    scale_in,
):
    pool = SimpleNamespace(
        sub_processes={"target-pool": SimpleNamespace(returncode=None)}
    )

    async def remove(address, *, force=False):
        pool.sub_processes.pop(address).returncode = -9

    pool.remove_sub_pool = AsyncMock(side_effect=remove)
    worker = WorkerActor("test", None, pool, gpu_devices=[])
    worker.address = "worker:9978"
    uid, survivor_uid = "demo-rep1", "demo-rep0"
    stopping, resume = asyncio.Event(), asyncio.Event()

    async def stop():
        stopping.set()
        await resume.wait()

    target = SimpleNamespace(stop=AsyncMock(side_effect=stop))
    survivor = object()
    replicas = {uid: target, survivor_uid: survivor}
    worker._model_uid_to_model = replicas.copy()
    worker._model_uid_to_model_status = {
        uid: ModelStatus(model_state="ready") for uid in replicas
    }
    worker._model_uid_to_addr[uid] = "target-pool"
    worker._model_uid_to_subpool_addresses[uid] = {"target-pool"}
    worker._model_uid_to_launch_args[uid] = {"model_uid": uid}
    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    recover_model, destroy_actor = AsyncMock(), AsyncMock()
    monkeypatch.setattr(worker, "recover_model", recover_model)
    monkeypatch.setattr(worker, "_remove_persisted_launch_args", lambda _: None)
    monkeypatch.setattr(xo, "destroy_actor", destroy_actor)

    tokens = worker.get_drain_replica_tokens(replicas)
    cache = SimpleNamespace(
        release_scale_in=AsyncMock(), renew_scale_in=AsyncMock(return_value=True)
    )
    if scale_in:
        monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=cache))
        monkeypatch.setattr("xinference.core.worker._scale_in_children", lambda _: [])
    delete = asyncio.create_task(
        worker.terminate_scaled_in_model(
            uid, tokens[uid], "cache:9979", b"cache", "lease"
        )
        if scale_in
        else worker.terminate_drained_model(uid, tokens)
    )
    try:
        await asyncio.wait_for(stopping.wait(), 5)
        with pytest.raises(DrainReplicaChanged):
            await worker.terminate_drained_model(uid, tokens)
        delete.cancel()
        await worker.recover_sub_pool("target-pool")
        assert worker._model_uid_to_model[uid] is target
        recover_model.assert_not_awaited()
        cache.release_scale_in.assert_not_awaited()
        if scale_in:
            assert (
                await worker.reconcile_scaled_in_model(uid, tokens[uid]) == "retiring"
            )
            cache.renew_scale_in.assert_awaited_once_with("lease")
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await delete

    destroy_actor.assert_awaited_once_with(target)
    assert worker._model_uid_to_model == {survivor_uid: survivor}
    assert not worker._drained_model_terminations
    if scale_in:
        cache.release_scale_in.assert_awaited_once_with("lease")
        assert await worker.reconcile_scaled_in_model(uid, tokens[uid]) == "retired"


@pytest.mark.asyncio
async def test_scale_in_renewal_cancelled_as_rpc_completes(monkeypatch):
    monkeypatch.setattr(worker_module, "_SCALE_IN_RENEW_INTERVAL", 0)
    calls = []

    async def renew(lease):
        calls.append(lease)
        if len(calls) > 1:
            return False  # Bound the test if cancellation was lost.
        # Cancel in the same event loop turn that xo.wait_for relays the reply.
        asyncio.get_running_loop().call_soon(renewal.cancel)
        return True

    cache = SimpleNamespace(renew_scale_in=renew)
    renewal = asyncio.create_task(worker_module._renew_scale_in_lease(cache, "lease"))
    await asyncio.gather(renewal, return_exceptions=True)
    assert calls == ["lease"]
    assert renewal.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("exited", [True, False])
@pytest.mark.parametrize("ticketed", [True, False])
async def test_scale_in_bounds_sibling_config_sync(
    monkeypatch, tmp_path, exited, ticketed
):
    from tempfile import TemporaryDirectory

    from ..control_session import CONTROL_CONTEXT_KEY
    from .test_control_session import command, setup_fence

    uid = "demo-rep1"
    donor = SimpleNamespace(returncode=None, pid=os.getpid())
    sibling = SimpleNamespace(returncode=None)
    pool = SimpleNamespace(sub_processes={"target": donor, "sibling": sibling})
    cancelled = asyncio.Event()

    async def remove(address, *, force):
        assert force and pool.sub_processes.pop(address) is donor
        if exited:
            donor.returncode = -9
        try:
            await asyncio.Event().wait()  # Unresponsive sync_config or stop.
        finally:
            cancelled.set()

    pool.remove_sub_pool = remove
    child = object()
    capture = Mock(return_value=[child])
    monkeypatch.setattr("xinference.core.worker._scale_in_children", capture)
    stopping, child_exited = threading.Event(), threading.Event()

    def stop_children(children):
        assert children == [child]
        stopping.set()
        return child_exited.is_set()

    monkeypatch.setattr("xinference.core.worker._stop_reload_children", stop_children)
    worker = WorkerActor("test", None, pool, gpu_devices=[])
    worker.address = "worker:9978"
    target = SimpleNamespace(stop=AsyncMock())
    worker._model_uid_to_model[uid] = target
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    worker._model_uid_to_addr[uid] = "target"
    worker._model_uid_to_subpool_addresses[uid] = {"target"}
    directory = worker._scale_in_directories[uid] = TemporaryDirectory(dir=tmp_path)
    marker = Path(directory.name) / "handoff"
    marker.touch()
    worker._model_uid_to_launch_args[uid] = {"model_uid": uid}
    worker._gpu_to_model_uids[0].update({uid, "survivor"})
    worker._gpu_to_model_uids[1].add(uid)
    cache = SimpleNamespace(
        release_scale_in=AsyncMock(), renew_scale_in=AsyncMock(return_value=True)
    )

    unblock_reports = asyncio.Event()

    async def no_reply(*args):
        await unblock_reports.wait()

    guard = worker._status_guard_ref = SimpleNamespace(
        update_replica_status=AsyncMock(side_effect=no_reply),
        update_instance_info=AsyncMock(side_effect=no_reply),
    )
    target.stop.side_effect = asyncio.TimeoutError
    context = {}
    if ticketed:
        fence, authority = setup_fence()
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        await worker.install_controller_session(authority.owner.to_dict())
        context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
        target.scale_in_registration = AsyncMock(return_value="registration")
        renewed = asyncio.Event()

        def renew(lease):
            assert lease == "lease"
            if stopping.is_set() and not child_exited.is_set():
                renewed.set()
            return True

        cache.renew_scale_in.side_effect = renew
        renew_loop = Mock(wraps=worker_module._renew_scale_in_lease)
        monkeypatch.setattr(worker_module, "_renew_scale_in_lease", renew_loop)
        monkeypatch.setattr(worker_module, "_SCALE_IN_RENEW_INTERVAL", 0.01)
        ticket = await worker.reserve_scale_in_drain(
            uid, target, "registration", **context
        )
        token = await worker.prepare_scale_in_handoff(
            uid, target, ticket, cache, "lease", **context
        )
        renewal = worker._scale_in_drains[uid].renewal
        capture.reset_mock()
    else:
        token = worker.get_drain_replica_tokens({uid: target})[uid]
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=cache))
    monkeypatch.setattr(xo, "destroy_actor", AsyncMock())
    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    monkeypatch.setattr(worker, "_remove_persisted_launch_args", lambda _: None)
    monkeypatch.setattr("xinference.core.worker._SCALE_IN_POOL_TIMEOUT", 0.01)
    terminate = asyncio.create_task(
        worker.terminate_scaled_in_model(
            uid, token, "cache:1234", b"cache", "lease", **context
        )
    )
    replacement = SimpleNamespace(returncode=None)
    try:
        await asyncio.wait_for(cancelled.wait(), 5)
        if not exited:
            # The original handle has left the monitor. A different subpool
            # taking the address does not establish the original one's exit.
            pool.sub_processes["target"] = replacement
            assert not terminate.done()
            cache.release_scale_in.assert_not_awaited()
            assert worker._drained_model_terminations[uid] == {uid: token}
            assert (
                await worker.reconcile_scaled_in_model(uid, token, **context)
                == "retiring"
            )
            with pytest.raises(DrainReplicaChanged):
                await worker.terminate_model(uid, **context)
            assert all(uid in worker._gpu_to_model_uids[dev] for dev in (0, 1))
        donor.returncode = -9
        assert await asyncio.to_thread(stopping.wait, 3)
        if ticketed:
            capture.assert_not_called()
            # The pre-claim renewal predates the wait for the native child.
            await asyncio.wait_for(renewed.wait(), 3)
            renew_loop.assert_called_once_with(cache, "lease")
            assert renewal is not None and not renewal.done()
        else:
            capture.assert_called_once_with(donor)
            cache.renew_scale_in.assert_awaited_once_with("lease")
        assert marker.exists()
        assert not terminate.done() and uid in worker._drained_model_terminations
        assert all(uid in worker._gpu_to_model_uids[dev] for dev in (0, 1))
        cache.release_scale_in.assert_not_awaited()
    finally:
        child_exited.set()
        donor.returncode = -9
        try:
            await asyncio.wait_for(asyncio.shield(terminate), 5)
        finally:
            unblock_reports.set()
    assert not marker.parent.exists() and uid not in worker._scale_in_directories
    guard.update_replica_status.assert_not_awaited()
    guard.update_instance_info.assert_not_awaited()
    cache.release_scale_in.assert_awaited_once_with("lease")
    assert worker._gpu_to_model_uids == {0: {"survivor"}}
    assert worker.controller_resource_state(uid)["empty"]
    assert await worker.reconcile_scaled_in_model(uid, token, **context) == "retired"
    if ticketed:
        await asyncio.wait_for(asyncio.gather(renewal, return_exceptions=True), 3)
        assert renewal.cancelled()
    assert not worker._drained_model_terminations
    assert not worker._lifecycle._tasks
    if not exited:
        assert pool.sub_processes.pop("target") is replacement
    assert pool.sub_processes == {"sibling": sibling}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["lookup", "token", "final_check", "expired", "timeout", "replaced", "after_claim"],
)
async def test_scale_in_rejection_is_only_reported_before_claim(monkeypatch, failure):
    uid = "demo-rep1"
    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    target = SimpleNamespace(stop=AsyncMock())
    worker._model_uid_to_model[uid] = target
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    token = worker.get_drain_replica_tokens({uid: target})[uid]
    cache = SimpleNamespace(
        release_scale_in=AsyncMock(), renew_scale_in=AsyncMock(return_value=True)
    )
    lookup = AsyncMock(return_value=cache)
    monkeypatch.setattr(xo, "actor_ref", lookup)
    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    if failure == "lookup":
        lookup.side_effect = asyncio.TimeoutError()
    elif failure == "token":
        token = "stale"
    elif failure in ("expired", "timeout", "replaced"):

        async def renew(lease):
            if failure == "timeout":
                raise asyncio.TimeoutError
            if failure == "replaced":
                worker._model_uid_to_model_status[uid] = ModelStatus(
                    model_state="ready"
                )
                return True
            return False

        cache.renew_scale_in.side_effect = renew
    elif failure == "final_check":
        monkeypatch.setattr(
            worker,
            "_check_drain_replica_tokens",
            Mock(side_effect=[None, RuntimeError("rejected")]),
        )
    else:

        async def fail_after_claim(model_uid, *, drain_replica_tokens, **kwargs):
            worker._drained_model_terminations[model_uid] = drain_replica_tokens
            raise ConnectionError("teardown lost")

        monkeypatch.setattr(worker, "_terminate_model", fail_after_claim)

    with pytest.raises(
        ConnectionError if failure == "after_claim" else ScaleInNotStarted
    ):
        await worker.terminate_scaled_in_model(
            uid, token, "cache:1234", b"cache", "lease"
        )
    assert not worker._drained_model_terminations
    if failure in ("expired", "timeout", "replaced"):
        cache.renew_scale_in.assert_awaited_once_with("lease")
    if failure == "after_claim":
        cache.release_scale_in.assert_awaited_once_with("lease")
    else:
        cache.release_scale_in.assert_not_awaited()
        assert worker.controller_resource_state(uid)["ready"]
        target.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_scale_in_waits_for_crashed_donor_recovery_before_claim(monkeypatch):
    # Keep this test independent of host GPUs and local VRAM cleanup.
    monkeypatch.setitem(sys.modules, "pynvml", None)
    uid = "demo-rep1"
    pool = SimpleNamespace(remove_sub_pool=AsyncMock())
    worker = WorkerActor("test", None, pool, gpu_devices=[])
    worker.address = "worker:9978"
    target = SimpleNamespace(stop=AsyncMock())
    worker._model_uid_to_model[uid] = target
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    worker._model_uid_to_addr[uid] = "source"
    worker._model_uid_to_subpool_addresses[uid] = {"source"}
    worker._model_uid_to_launch_args[uid] = {"model_uid": uid}
    token = worker.get_drain_replica_tokens({uid: target})[uid]
    entered, resume = asyncio.Event(), asyncio.Event()

    async def recover(args):
        entered.set()
        await resume.wait()
        worker._model_uid_to_model[uid] = object()
        worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")

    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    monkeypatch.setattr(worker, "recover_model", recover)
    monkeypatch.setattr(worker, "_remove_persisted_launch_args", lambda _: None)
    monkeypatch.setattr(xo, "destroy_actor", AsyncMock())
    recovery = asyncio.create_task(worker.recover_sub_pool("source"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert worker.controller_resource_state(uid)["empty"]
        assert await worker.reconcile_scaled_in_model(uid, token) == "retiring"
    finally:
        resume.set()
        await recovery
    assert await worker.reconcile_scaled_in_model(uid, token) == "fenced"
    assert worker.get_model(uid) is not target
    worker._pending_control_faults["source"] = {uid: object()}
    assert await worker.reconcile_scaled_in_model(uid, token) == "retiring"


@pytest.mark.asyncio
async def test_reconcile_scale_in_fences_a_delayed_termination():
    worker = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    uid = "demo-rep1"
    original = object()
    worker._model_uid_to_model[uid] = original
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    tokens = worker.get_drain_replica_tokens({uid: original})
    token = tokens[uid]
    assert await worker.reconcile_scaled_in_model(uid, token) == "ready"
    with pytest.raises(DrainReplicaChanged):
        worker._check_drain_replica_tokens(tokens)
    assert await worker.reconcile_scaled_in_model(uid, token) == "ready"
    replacement = worker.get_drain_replica_tokens({uid: original})
    assert replacement[uid] != token
    assert await worker.reconcile_scaled_in_model(uid, token) == "fenced"
    worker._check_drain_replica_tokens(replacement)
    worker._model_uid_to_model_status[uid].model_state = "error"
    assert await worker.reconcile_scaled_in_model(uid, token) == "changed"


@pytest.mark.asyncio
async def test_terminate_dead_model_removes_all_cached_rank_pools(monkeypatch):
    from unittest.mock import AsyncMock

    pool = SimpleNamespace(remove_sub_pool=AsyncMock())
    worker = WorkerActor("test", None, pool, gpu_devices=[])
    uid = "dead-model-rep0"
    model = SimpleNamespace(
        get_pool_addresses=AsyncMock(side_effect=xo.ServerClosed("model is dead")),
        stop=AsyncMock(side_effect=xo.ServerClosed("model is dead")),
    )
    worker._model_uid_to_model[uid] = model
    worker._model_uid_to_addr[uid] = "model-pool"
    worker._model_uid_to_subpool_addresses[uid] = {
        "model-pool",
        "rank-0-pool",
        "rank-1-pool",
    }
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="error")
    worker._status_guard_ref = SimpleNamespace(update_instance_info=AsyncMock())
    monkeypatch.setattr(worker, "get_supervisor_ref", AsyncMock())
    monkeypatch.setattr(worker, "_update_model_state", AsyncMock())
    monkeypatch.setattr(worker, "_remove_persisted_launch_args", lambda _: None)
    monkeypatch.setattr(
        xo, "destroy_actor", AsyncMock(side_effect=xo.ServerClosed("model is dead"))
    )

    await worker.terminate_model(uid)

    model.get_pool_addresses.assert_not_called()
    calls = pool.remove_sub_pool.await_args_list
    assert len(calls) == 3
    assert {call.args[0] for call in calls} == {
        "model-pool",
        "rank-0-pool",
        "rank-1-pool",
    }
    assert all(call.kwargs == {"force": True} for call in calls)
    assert uid not in worker._model_uid_to_model
    assert uid not in worker._model_uid_to_subpool_addresses


@pytest.mark.parametrize("source", ["settings", "launch"])
def test_trt_explicit_new_runtime_overrides_default_pin(tmp_path, monkeypatch, source):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    manager = DummyVirtualEnvManager()
    manager.env_path = str(tmp_path / "venv")
    explicit = ["tensorrt-llm==1.3.0rc29"]
    settings = (
        VirtualEnvSettings(packages=explicit, inherit_pip_config=False)
        if source == "settings"
        else None
    )
    monkeypatch.setattr(worker_module, "get_pip_config_args", lambda: {})
    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        explicit if source == "launch" else None,
        model_engine="TRT-LLM",
    )
    packages, _ = manager.calls[0]
    requirements = [Requirement(package) for package in packages]
    engine = [
        requirement
        for requirement in requirements
        if canonicalize_name(requirement.name) == "tensorrt-llm"
    ]
    assert len(engine) == 1
    assert str(engine[0].specifier) == "==1.3.0rc29"
