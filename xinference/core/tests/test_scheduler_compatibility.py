# CI: linux
"""Placement across rolling upgrades, handoff and interrupted recovery."""

import asyncio
import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from .. import numa
from ..replica_config import DeviceConfig, ReplicaConfig
from ..supervisor import SupervisorActor
from ..worker import LaunchInfo, WorkerActor
from ..worker_handoff import STATE_FIELDS, WorkerHandoffCoordinator, WorkerSnapshot
from .test_launch_strategy import DummySupervisor, DummyWorkerRef
from .test_model_replica_scale import _FakeScaleWorker, _make_supervisor


@pytest.fixture(autouse=True)
def isolated_worker(monkeypatch, tmp_path):
    monkeypatch.setattr("xinference.core.worker.XINFERENCE_HOME", str(tmp_path))
    for flag in (
        numa.NUMA_AWARE_ENV,
        numa.GPU_TOPOLOGY_ENV,
        numa.NUMA_BIND_ENV,
        numa.RANK_NUMA_BIND_ENV,
    ):
        monkeypatch.delenv(flag, raising=False)


def _worker(address="host:1", standby=False, share=False):
    worker = WorkerActor(
        "supervisor:1", None, MagicMock(), [0, 1, 2, 3], standby=standby
    )
    worker.address = address
    worker._allow_multi_replica_per_gpu = share
    worker._gpu_numa_nodes = {0: 0, 1: 1, 2: 0, 3: 1}
    worker._supervisor_ref = AsyncMock()
    worker._supervisor_ref.describe_model.return_value = {}
    worker._supervisor_ref.can_recover_model.return_value = True
    worker.get_supervisor_ref = AsyncMock()
    worker.wait_for_load = AsyncMock()
    return worker


async def _deploy(worker):
    # Automatic launch completed first, but the saved pins must replay first.
    assert worker.allocate_devices("m-rep0", 2) == [0, 2]
    await worker.allocate_devices_with_gpu_idx("m-rep1", "LLM", [1, 3])
    worker._model_uid_to_launch_args = {
        uid: dict(model_uid=uid, model_name="m", n_gpu=2, gpu_idx=pins, launch_ts=123)
        for uid, pins in [("m-rep0", None), ("m-rep1", [1, 3])]
    }
    worker._persist_launch_args()
    return Path(worker._get_recovery_file_path())


async def _replay(worker, interrupt_at=None):
    placements = {}

    async def launch(model_uid, model_name, n_gpu, gpu_idx):
        if gpu_idx is None:
            devices = worker.allocate_devices(model_uid, n_gpu)
        else:
            devices = await worker.allocate_devices_with_gpu_idx(
                model_uid, "LLM", gpu_idx
            )
        placements[model_uid] = devices
        worker._model_uid_to_launch_args[model_uid] = dict(
            model_uid=model_uid, model_name=model_name, n_gpu=n_gpu, gpu_idx=gpu_idx
        )
        worker._persist_launch_args()

    worker.launch_builtin_model = launch
    if interrupt_at is not None:
        worker.wait_for_load = AsyncMock(
            side_effect=[None] * (interrupt_at - 1) + [asyncio.CancelledError]
        )
        with pytest.raises(asyncio.CancelledError):
            await worker._try_recover_models()
    else:
        await worker._try_recover_models()
    return placements


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize("mode", ["off", "no_probe", "missing", "on"])
async def test_handoff_then_cold_restart(monkeypatch, share, mode):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    source = _worker(share=share)
    path = await _deploy(source)
    meta = path.with_name("scheduler_placement.json")
    if mode == "missing":
        meta.unlink()
    if mode in ("off", "missing"):
        monkeypatch.delenv(numa.NUMA_AWARE_ENV)
    target = _worker("host:2", standby=True, share=share)
    if mode == "no_probe":
        target._gpu_numa_nodes.clear()
    old = AsyncMock()
    old.worker_handoff_protocol.return_value = 1

    async def snapshot(address, incarnation, ticket, timeout):
        return WorkerSnapshot(
            1,
            ticket,
            source.address,
            address,
            source._supervisor_address,
            source._incarnation,
            incarnation,
            1,
            source._total_gpu_devices,
            {name: copy.deepcopy(getattr(source, name)) for name in STATE_FIELDS},
        )

    old.prepare_worker_handoff.side_effect = snapshot
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=old))
    target._handoff_supervisor = AsyncMock(return_value=AsyncMock())
    target._activate_worker = AsyncMock()
    assert await WorkerHandoffCoordinator(target).run(source.address, 5)
    assert list(json.loads(path.read_text())) == ["m-rep1", "m-rep0"]
    assert meta.exists() == (mode != "missing")
    assert "_scheduler_" not in path.read_text()
    restarted = _worker(share=share)
    restarted._gpu_numa_nodes.clear()
    assert await _replay(restarted) == {"m-rep1": [1, 3], "m-rep0": [0, 2]}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["intact", "missing", "corrupt", "stale", "legacy"])
async def test_repeated_interruptions_keep_pending_records(monkeypatch, mode):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    path = await _deploy(_worker())
    meta = path.with_name("scheduler_placement.json")
    monkeypatch.delenv(numa.NUMA_AWARE_ENV)
    if mode in ("legacy", "missing"):
        meta.unlink()
    if mode == "legacy":
        # An old file with no companion, in its original insertion order.
        original = {
            "a-rep0": dict(model_uid="a-rep0", model_name="a", n_gpu=1, gpu_idx=None),
            "b-rep0": dict(model_uid="b-rep0", model_name="b", n_gpu=1, gpu_idx=[3]),
        }
        path.write_text(json.dumps(original))
    elif mode == "corrupt":
        meta.write_text("{")
    elif mode == "stale":
        path.write_text(path.read_text() + "\n")
    order = list(json.loads(path.read_text()))
    for _ in range(2):
        assert list(await _replay(_worker(), interrupt_at=1)) == order[:1]
        assert list(json.loads(path.read_text())) == order
    assert list(await _replay(_worker())) == order


@pytest.mark.asyncio
async def test_interruption_after_second_launch_preserves_legacy_order():
    worker = _worker()
    for uid in ("a-rep0", "b-rep0", "c-rep0"):
        worker._model_uid_to_launch_args[uid] = dict(
            model_uid=uid, model_name="test", n_gpu=1, gpu_idx=None
        )
    worker._persist_launch_args()
    assert await _replay(_worker(), interrupt_at=2) == {"a-rep0": [0], "b-rep0": [1]}
    assert await _replay(_worker()) == {"a-rep0": [0], "b-rep0": [1], "c-rep0": [2]}


@pytest.mark.asyncio
async def test_interrupted_legacy_uid_migration_has_one_registration():
    worker = _worker()
    worker._model_uid_to_launch_args["m-0"] = dict(
        model_uid="m-0", model_name="m", n_gpu=1, gpu_idx=None
    )
    worker._persist_launch_args()
    recovering = _worker()
    recovering._supervisor_ref.describe_model.side_effect = [None, {"model_name": "m"}]
    assert await _replay(recovering, interrupt_at=1) == {"m-rep0": [0]}
    assert list(worker._load_persisted_launch_args()) == ["m-rep0"]
    assert await _replay(_worker()) == {"m-rep0": [0]}


@pytest.mark.asyncio
async def test_handoff_ignores_stale_placement_and_never_revives_removed_replica(
    monkeypatch,
):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    worker = _worker()
    path = await _deploy(worker)
    monkeypatch.delenv(numa.NUMA_AWARE_ENV)
    worker._model_uid_to_launch_args["m-rep0"]["launch_ts"] += 1
    worker._model_uid_to_launch_args.pop("m-rep1")
    worker.release_devices("m-rep1")
    worker._restore_handoff_placements()
    worker._persist_launch_args()
    assert not worker._recovering_gpu_placements
    assert not path.with_name("scheduler_placement.json").exists()
    assert list(json.loads(path.read_text())) == ["m-rep0"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, 1, 2, 99])
@pytest.mark.parametrize("scale", [False, True])
async def test_mixed_version_reservations(version, scale):
    alloc = {"total": [0, 1, 2, 3]}
    if version is not None:
        topology = {"numa_nodes": {0: 0, 1: 1, 2: 0, 3: 1}}
        if version != 1:
            topology["reservation_version"] = version
        alloc["scheduler_topology"] = topology
    configs = [
        ReplicaConfig(devices=[DeviceConfig(worker_ip="host:1", n_gpu=2, gpu_idx=pins)])
        for pins in [None, [2, 3]]
    ]
    if scale:
        args = {"n_gpu": 2, "model_engine": "Transformers", "model_type": "LLM"}
        target = _FakeScaleWorker("host:1", args)
        target.get_gpu_allocation_status = AsyncMock(return_value=alloc)
        sup = _make_supervisor([target], args)
        await sup.add_model_replicas("demo", replica=2, replica_configs=configs)
        auto, pinned = target.launches
    else:
        target = DummyWorkerRef("host:1", 0, [])
        target.get_gpu_allocation_status = AsyncMock(return_value=alloc)
        sup = DummySupervisor({target.address: target})
        sup._resolve_replica_config = SupervisorActor._resolve_replica_config.__get__(
            sup
        )
        sup._get_worker_ref_by_address = sup._worker_address_to_worker.get
        await sup.launch_builtin_model(
            model_uid="demo",
            model_name="demo",
            model_type="LLM",
            model_format="pytorch",
            quantization=None,
            model_engine="Transformers",
            model_size_in_billions=None,
            replica=2,
            replica_config=configs,
        )
        auto, pinned = target.launch_kwargs
    assert "_scheduler_reserved_gpus" not in pinned
    assert auto.get("_scheduler_reserved_gpus") == {
        1: [2, 3],
        2: {pinned["model_uid"]: [2, 3]},
    }.get(version)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hint,expected",
    [
        ({}, [0, 1]),
        ({"_scheduler_reserved_gpus": [2, 3]}, [0, 1]),
        ({"_scheduler_reserved_gpus": {}}, [0, 2]),
        ({"n_worker": 2}, [0, 2]),
    ],
)
async def test_local_placement_requires_negotiation_for_single_worker(
    monkeypatch, hint, expected
):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    worker = _worker()
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={"model_engine": "Transformers", **hint}
    )
    assert worker.allocate_devices("m", 2) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("scale", [False, True])
async def test_load_first_explicitly_negotiates_an_empty_pin_map(monkeypatch, scale):
    from .. import supervisor

    monkeypatch.setattr(supervisor, "XINFERENCE_LAUNCH_STRATEGY", "load-first")
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    worker = _worker()
    if scale:
        args = dict(n_gpu=2, model_engine="Transformers", model_type="LLM")
        target = _FakeScaleWorker(worker.address, args)
        target.get_gpu_allocation_status = worker.get_gpu_allocation_status
        sup = _make_supervisor([target], args)
        await sup.add_model_replica("demo")
        launch = target.launches[0]
    else:
        target = DummyWorkerRef(worker.address, 0, [])
        target.get_gpu_allocation_status = worker.get_gpu_allocation_status
        sup = DummySupervisor({worker.address: target})
        await sup.launch_builtin_model(
            model_uid="demo",
            model_name="demo",
            model_type="LLM",
            model_format="pytorch",
            quantization=None,
            model_engine="Transformers",
            model_size_in_billions=None,
            n_gpu=2,
        )
        launch = target.launch_kwargs[0]
    assert launch["gpu_idx"] is None and launch["_scheduler_reserved_gpus"] == {}
    worker._model_uid_launching_guard["m"] = LaunchInfo(payload=launch)
    assert worker.allocate_devices("m", 2) == [0, 2]
