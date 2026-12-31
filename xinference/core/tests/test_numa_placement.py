# CI: linux
"""CPU-only tests for CUDA placement and model subpool affinity."""

import asyncio
import ctypes
import itertools
import json
import os
import runpy
import subprocess
from collections import defaultdict
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from .. import numa
from ..worker import LaunchInfo, WorkerActor

_SWITCHES = (
    "XINFERENCE_SCHEDULER_NUMA_AWARE",
    "XINFERENCE_SCHEDULER_NUMA_BIND",
    "XINFERENCE_SCHEDULER_XOSCAR_RANK_NUMA_BIND",
    "XINFERENCE_SCHEDULER_GPU_TOPOLOGY",
)


@pytest.fixture(autouse=True)
def clear_scheduler_switches(monkeypatch):
    for key in _SWITCHES:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def topology(tmp_path, monkeypatch):
    nodes = tmp_path / "nodes"
    # PCI addresses contain colons, which Windows forbids in directory names.
    pci = MagicMock()
    pci.__truediv__.side_effect = lambda address: tmp_path / address.replace(":", "_")
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1\n")
    for index in range(2):
        folder = nodes / f"node{index}"
        folder.mkdir(parents=True)
        (folder / "cpulist").write_text("0-3" if index == 0 else "4-7")
        card = pci / f"0000:0{index}:00.0"
        card.mkdir(parents=True)
        (card / "numa_node").write_text(str(index))
    (nodes / "online").write_text("0-1\n")
    monkeypatch.setattr(numa, "_NODES", nodes)
    monkeypatch.setattr(numa, "_PCI", pci)
    monkeypatch.setattr(numa, "_THREAD_STATUS", status)
    monkeypatch.setattr(numa, "_TASKS", tmp_path / "tasks")
    return nodes, pci, status


def test_cuda_probe_uses_visible_order_and_degrades(topology, monkeypatch):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    nodes, pci, _ = topology
    monkeypatch.setattr(numa.sys, "platform", "linux")
    monkeypatch.setattr(
        "xinference.device_utils.get_available_device_env_name",
        lambda: "CUDA_VISIBLE_DEVICES",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,2")
    probe = Mock(return_value="0000:01:00.0\n0000:00:00.0\n")
    monkeypatch.setattr(subprocess, "check_output", probe)
    assert numa.discover_gpu_topology([7, 2])[0] == {7: 1, 2: 0}
    assert probe.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "7,2"
    (pci / "0000:01:00.0" / "numa_node").write_text("-1")
    assert numa.discover_gpu_topology([7, 2])[0] == {2: 0}
    probe.return_value = "0000:01:00.0\n"
    assert numa.discover_gpu_topology([7, 2])[0] == {}
    probe.side_effect = subprocess.TimeoutExpired("probe", 5)
    assert numa.discover_gpu_topology([7, 2])[0] == {}
    probe.reset_mock()
    (nodes / "online").write_text("0")
    assert numa.discover_gpu_topology([7, 2])[0] == {7: 0, 2: 0}
    (nodes / "online").write_text("3")
    assert numa.discover_gpu_topology([7, 2])[0] == {7: 3, 2: 3}
    probe.assert_not_called()


def test_skip_probe_for_other_backends_and_single_gpu(topology, monkeypatch):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    monkeypatch.setattr(numa.sys, "platform", "linux")
    device_type = Mock(return_value="HIP_VISIBLE_DEVICES")
    monkeypatch.setattr(
        "xinference.device_utils.get_available_device_env_name", device_type
    )
    probe = Mock()
    monkeypatch.setattr(subprocess, "check_output", probe)
    assert numa.discover_gpu_topology([0])[0] == {}
    device_type.assert_not_called()
    assert numa.discover_gpu_topology([0, 1])[0] == {}
    device_type.assert_called_once()
    probe.assert_not_called()


@pytest.mark.parametrize("online", ["0", "0-1"])
def test_link_probe_is_independent_of_numa(topology, monkeypatch, online):
    nodes, _, _ = topology
    (nodes / "online").write_text(online)
    monkeypatch.setattr(numa.sys, "platform", "linux")
    monkeypatch.setenv("XINFERENCE_SCHEDULER_GPU_TOPOLOGY", "1")
    monkeypatch.setattr(
        "xinference.device_utils.get_available_device_env_name",
        lambda: "CUDA_VISIBLE_DEVICES",
    )
    addresses = "0000:01:00.0\n0000:00:00.0\n"
    probe = Mock(
        side_effect=[
            addresses,
            "0, 00000000:00:00.0\n1, 00000000:01:00.0\n",
            "  GPU0 GPU1 CPU Affinity\nGPU0 X NV4 0-3\nGPU1 NV4 X 4-7",
            addresses,
            subprocess.TimeoutExpired("nvidia-smi", 5),
        ]
    )
    monkeypatch.setattr(subprocess, "check_output", probe)
    mapping, links = numa.discover_gpu_topology([7, 2])
    assert mapping == {7: int(online != "0"), 2: 0}
    assert links[7][2] == links[2][7] > 5
    assert numa.discover_gpu_topology([7, 2]) == (mapping, {})


def test_cuda_driver_pci_ids(monkeypatch):
    driver = Mock()
    driver.cuInit.return_value = 0

    def count(out):
        out._obj.value = 2
        return 0

    def get_device(out, index):
        out._obj.value = 1 - index
        return 0

    def get_pci(bus, length, device):
        bus.value = f"0000:A{device.value}:00.0".encode()
        return 0

    driver.cuDeviceGetCount.side_effect = count
    driver.cuDeviceGet.side_effect = get_device
    driver.cuDeviceGetPCIBusId.side_effect = get_pci
    monkeypatch.setattr(ctypes, "CDLL", lambda _: driver)
    assert numa._cuda_pci_addresses() == ["0000:a1:00.0", "0000:a0:00.0"]
    driver.cuDeviceGet.side_effect = None
    driver.cuDeviceGet.return_value = 1
    assert numa._cuda_pci_addresses() == []


@pytest.fixture
def worker():
    worker = WorkerActor.__new__(WorkerActor)
    worker._total_gpu_devices = [0, 1, 4, 5]
    worker._gpu_numa_nodes = {0: 0, 1: 0, 4: 1, 5: 1}
    worker._gpu_to_model_uids = defaultdict(set)
    worker._user_specified_gpu_to_model_uids = defaultdict(set)
    worker._exclusive_gpu_to_model_uid = {}
    worker._model_uid_launching_guard = {}
    worker._model_uid_to_launch_args = {}
    worker._allow_multi_replica_per_gpu = True
    worker.address = "worker:1"
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "0"])
async def test_disabled_topology_never_probes(worker, monkeypatch, value):
    if value is not None:
        for key in _SWITCHES:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(numa.sys, "platform", "linux")
    nodes = Mock()
    nodes.__truediv__ = Mock(side_effect=AssertionError("unexpected sysfs query"))
    monkeypatch.setattr(numa, "_NODES", nodes)
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=AssertionError))
    assert not numa.topology_probe_needed(worker._total_gpu_devices)
    assert numa.discover_gpu_topology(worker._total_gpu_devices) == ({}, {})
    monkeypatch.setattr(
        "xinference.core.worker.discover_gpu_topology", Mock(side_effect=AssertionError)
    )
    worker._incarnation = "test"
    worker._standby = False

    class ReachedMetrics(Exception):
        pass

    worker._start_metrics_service = Mock(side_effect=ReachedMetrics)
    with pytest.raises(ReachedMetrics):
        await worker._initialize_worker()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "aware,bind,rank,links", list(itertools.product((False, True), repeat=4))
)
async def test_independent_scheduler_switches(
    worker, monkeypatch, aware, bind, rank, links
):
    from ..launch_strategy import IdleFirstLaunchStrategy
    from .test_launch_strategy import DummyRef

    monkeypatch.setattr(numa.sys, "platform", "linux")
    for key, enabled in zip(_SWITCHES, (aware, bind, rank, links)):
        monkeypatch.setenv(key, str(int(enabled)))
    assert numa.topology_probe_needed([0, 4, 5]) == (aware or bind or rank or links)
    assert numa.topology_probe_needed([0]) == (bind or rank)
    # Preload both caches even when disabled. Binding alone cannot expose
    # placement hints to the Supervisor or change the Worker's own choice.
    worker._gpu_links = {0: {4: 1, 5: 7}, 4: {0: 1, 5: 2}, 5: {0: 7, 4: 2}}
    worker._get_allowed_gpu_devices = AsyncMock(return_value=[0, 4, 5])
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={"model_engine": "Transformers"}
    )
    assert worker._model_numa_node("m", {"CUDA_VISIBLE_DEVICES": "4"}) == (
        1 if bind else None
    )
    assert worker._model_numa_node("m", {"CUDA_VISIBLE_DEVICES": "5,4"}) == (
        1 if bind else None
    )
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={"model_engine": "vLLM"}
    )
    assert worker._model_numa_node("m", {"CUDA_VISIBLE_DEVICES": "4"}) is None
    assert worker._model_numa_node("m", {"CUDA_VISIBLE_DEVICES": "4,0"}, (0, 2)) == (
        1 if rank else None
    )
    snapshot = await worker.get_gpu_allocation_status()
    hints = snapshot.get("scheduler_topology", {})
    assert ("gpu_links" in hints) == links
    assert ("numa_nodes" in hints) == (aware or links)
    assert hints.get("reservation_version") == (2 if aware or links else None)
    if not aware and not links:
        assert set(snapshot) == {
            "total",
            "models",
            "user_specified",
            "exclusive",
            "allow_multi_replica_per_gpu",
        }
    expected = [0, 5] if links else [4, 5] if aware else [0, 4]
    candidate = {"ref": DummyRef(worker.address), "count": 0, "alloc": snapshot}
    assert IdleFirstLaunchStrategy({}).select_worker([candidate], 2)[1] == expected
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={"_scheduler_reserved_gpus": {}}
    )
    assert worker.allocate_devices("m", 2, snapshot["total"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["unset", "off", "binding", "aware", "links"])
async def test_cross_worker_download_hub_compatibility(worker, monkeypatch, setting):
    from ..supervisor import SupervisorActor
    from .test_launch_strategy import DummySupervisor, DummyWorkerRef

    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", "idlefirst"
    )
    if setting != "unset":
        for flag in _SWITCHES:
            monkeypatch.setenv(flag, "0")
    if setting == "binding":
        monkeypatch.setenv(numa.NUMA_BIND_ENV, "1")
        monkeypatch.setenv(numa.RANK_NUMA_BIND_ENV, "1")
    optimize = setting in ("aware", "links")
    if optimize:
        flag = numa.NUMA_AWARE_ENV if setting == "aware" else numa.GPU_TOPOLOGY_ENV
        monkeypatch.setenv(flag, "1")
    else:
        # All legacy paths (including local allocation and reservation) must
        # bypass the new scorer, even when binding needs a cached topology.
        scorer = Mock(side_effect=AssertionError("unexpected topology scoring"))
        monkeypatch.setattr("xinference.core.launch_strategy.select_gpu_group", scorer)
        monkeypatch.setattr("xinference.core.worker.select_gpu_group", scorer)

    worker._allow_multi_replica_per_gpu = False
    worker._total_gpu_devices = [0, 1, 2, 3]
    worker._gpu_numa_nodes = {0: 0, 1: 0, 2: 0, 3: 1}
    a = DummyWorkerRef("a:1", 0, [], "huggingface")
    b = DummyWorkerRef("b:2", 0, [], "modelscope")
    supervisor = DummySupervisor({w.address: w for w in (a, b)})
    for ref, visible in ((a, [0, 1, 2, 3]), (b, [0, 1])):
        worker._get_allowed_gpu_devices = AsyncMock(return_value=visible)
        ref.get_gpu_allocation_status = AsyncMock(
            return_value=await worker.get_gpu_allocation_status()
        )
    launch = supervisor.launch_builtin_model(
        model_uid="demo",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        n_gpu=2,
        replica=2,
    )
    # Topology would move the second pair to B. A hub mismatch must retry
    # without stale reservations before launching either replica.
    await launch
    assert [kw["gpu_idx"] for kw in a.launch_kwargs] == [[0, 1], [2, 3]]
    assert all(kw["download_hub"] == "huggingface" for kw in a.launch_kwargs)
    assert len(a.resolve_calls) == 1 and len(b.resolve_calls) == int(optimize)
    assert not b.launch_kwargs
    for ref in (a, b):
        ref.get_gpu_allocation_status.assert_awaited_once()
        assert not ref.get_gpu_allocation_status.return_value["models"]
    info = supervisor._model_uid_to_replica_info["demo"]
    assert all(info.replica_to_worker_refs[i] == [a] for i in range(2))

    a.get_gpu_allocation_status.return_value["models"] = {0: ["m"], 1: ["m"]}
    expected = (b, [0, 1]) if optimize else (a, [2, 3])
    assert await SupervisorActor._select_worker_for_scale_up(supervisor, 2) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("compatible", [True, False])
async def test_hub_retry_checks_new_workers_and_rejects_conflicts(compatible):
    from ..supervisor import SupervisorActor
    from .test_launch_strategy import DummyWorkerRef

    a = DummyWorkerRef("a:1", 0, [], "huggingface")
    b = DummyWorkerRef("b:1", 0, [], "modelscope")
    c = DummyWorkerRef("c:1", 0, [], "huggingface" if compatible else "modelscope")
    fallback = Mock(return_value=[a, c])
    resolve = SupervisorActor._resolve_download_hub_from_workers
    request = resolve([a, b], None, None, fallback=fallback)
    if compatible:
        assert await request == "huggingface"
    else:
        with pytest.raises(ValueError, match="different download hubs"):
            await request
    fallback.assert_called_once()
    assert all(len(ref.resolve_calls) == 1 for ref in (a, b, c))
    fallback.reset_mock()
    a.resolve_download_hub = AsyncMock(side_effect=ValueError("broken hub RPC"))
    with pytest.raises(ValueError, match="broken hub RPC"):
        await resolve([a, b], None, None, fallback=fallback)
    fallback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize(
    "flag", [None, numa.NUMA_BIND_ENV, numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV]
)
async def test_mixed_replica_config_reserves_only_local_pins(
    worker, monkeypatch, share, flag
):
    from ..replica_config import DeviceConfig, ReplicaConfig
    from ..supervisor import SupervisorActor
    from .test_launch_strategy import DummySupervisor, DummyWorkerRef

    if flag:
        monkeypatch.setenv(flag, "1")
    optimize = flag in (numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV)
    worker._gpu_numa_nodes = {0: 0, 1: 1, 4: 0, 5: 1}
    worker._allow_multi_replica_per_gpu = share
    a = DummyWorkerRef("a:1", 0, [])
    b = DummyWorkerRef("b:2", 0, [])
    sup = DummySupervisor({ref.address: ref for ref in (a, b)})
    sup._resolve_replica_config = SupervisorActor._resolve_replica_config.__get__(sup)
    sup._get_worker_ref_by_address = sup._worker_address_to_worker.get
    for ref in (a, b):
        ref.get_gpu_allocation_status = AsyncMock(
            return_value=await worker.get_gpu_allocation_status()
        )
    configs = [
        ReplicaConfig(
            devices=[DeviceConfig(worker_ip=ref.address, n_gpu=2, gpu_idx=ids)]
        )
        for ref, ids in [(a, None), (b, None), (a, [4, 5]), (b, [0, 1])]
    ]
    await sup.launch_builtin_model(
        model_uid="demo",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_engine="Transformers",
        model_type="LLM",
        replica=4,
        replica_config=configs,
    )
    for ref, pinned, free in [(a, [4, 5], [0, 1]), (b, [0, 1], [4, 5])]:
        auto, explicit = ref.launch_kwargs
        assert auto["gpu_idx"] is None and explicit["gpu_idx"] == pinned
        assert "_scheduler_reserved_gpus" not in explicit
        if not optimize:
            assert "_scheduler_reserved_gpus" not in auto
            continue
        assert auto["_scheduler_reserved_gpus"] == {explicit["model_uid"]: pinned}
        worker._model_uid_launching_guard["auto"] = LaunchInfo(payload=auto)
        assert worker.allocate_devices("auto", 2) == free
        assert (
            await worker.allocate_devices_with_gpu_idx("pin", "LLM", pinned) == pinned
        )
        worker.release_devices("auto")
        worker.release_devices("pin")
        assert worker.allocate_devices("unrelated", 2) == [0, 4]
        worker.release_devices("unrelated")


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV])
@pytest.mark.parametrize("pinned_first", [False, True])
@pytest.mark.parametrize("busy", [False, True])
async def test_shared_pins_count_once_in_load(
    worker, monkeypatch, flag, pinned_first, busy
):
    monkeypatch.setenv(flag, "1")
    pins = [4, 5]
    if busy:
        for dev in (0, 1):
            worker._gpu_to_model_uids[dev].update({"a", "b", "c"})
    if pinned_first:
        await worker.allocate_devices_with_gpu_idx("pin", "LLM", pins)
    for i in range(1 if busy else 3):
        uid = f"auto-{i}"
        worker._model_uid_launching_guard[uid] = LaunchInfo(
            payload={"_scheduler_reserved_gpus": {"pin": pins}}
        )
        worker.allocate_devices(uid, 2)
    if not pinned_first:
        await worker.allocate_devices_with_gpu_idx("pin", "LLM", pins)
    loads = [
        len(worker._gpu_to_model_uids[d])
        + len(worker._user_specified_gpu_to_model_uids[d])
        for d in worker._total_gpu_devices
    ]
    assert loads == ([3, 3, 2, 2] if busy else [2, 2, 2, 2])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag", [None, numa.NUMA_BIND_ENV, numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV]
)
@pytest.mark.parametrize("share", [True, False])
async def test_batch_scale_plans_future_pins_per_worker(
    worker, monkeypatch, flag, share
):
    from ..replica_config import DeviceConfig, ReplicaConfig
    from .test_model_replica_scale import _FakeScaleWorker, _make_supervisor

    if flag:
        monkeypatch.setenv(flag, "1")
    enabled = flag in (numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV)
    worker._gpu_numa_nodes = {0: 0, 1: 1, 4: 0, 5: 1}
    worker._allow_multi_replica_per_gpu = share
    args = {
        "model_engine": "Transformers",
        "model_type": "LLM",
        "n_gpu": 2,
        "gpu_idx": [6, 7],
    }
    source = _FakeScaleWorker("host:1", args, total=(0, 1, 6, 7))
    target = _FakeScaleWorker("host:2", args, total=worker._total_gpu_devices)
    sup = _make_supervisor([source, target], args)
    target.get_gpu_allocation_status = AsyncMock(
        side_effect=worker.get_gpu_allocation_status
    )
    actual = []

    async def launch(**options):
        uid = options["model_uid"]
        worker._model_uid_launching_guard[uid] = LaunchInfo(payload=options)
        if options["gpu_idx"] is None:
            pending = options.get("_scheduler_reserved_gpus")
            assert pending == ({"demo-rep3": [4, 5]} if enabled else None)
            actual.append(worker.allocate_devices(uid, 2))
        else:
            assert "_scheduler_reserved_gpus" not in options
            actual.append(
                await worker.allocate_devices_with_gpu_idx(
                    uid, "LLM", options["gpu_idx"]
                )
            )

    target.launch_builtin_model = launch
    configs = [
        ReplicaConfig(
            devices=[DeviceConfig(worker_ip=ref.address, n_gpu=2, gpu_idx=ids)]
        )
        for ref, ids in ((target, None), (source, [0, 1]), (target, [4, 5]))
    ]
    results = await sup.add_model_replicas("demo", replica=3, replica_configs=configs)
    assert [r["replica_id"] for r in results] == [1, 2, 3]
    assert actual == [[0, 1], [4, 5]]
    assert target.get_gpu_allocation_status.await_count == 2
    assert "_scheduler_reserved_gpus" not in source.launches[0]


@pytest.mark.parametrize("share", [True, False])
def test_mixed_replica_shortage_respects_sharing(worker, monkeypatch, share):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    worker._allow_multi_replica_per_gpu = share
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={"_scheduler_reserved_gpus": [1, 4, 5]}
    )
    if share:
        assert worker.allocate_devices("m", 2) == [0, 1]
    else:
        with pytest.raises(RuntimeError):
            worker.allocate_devices("m", 2)
        assert not worker._gpu_to_model_uids


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_scheduler_hints_end_at_device_reservation(monkeypatch, enabled):
    from .test_cancel_launch_cleanup import _make_worker

    if enabled:
        monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    monkeypatch.setattr("xinference.core.worker.gpu_count", lambda: 4)
    worker = _make_worker()
    worker._total_gpu_devices = [0, 1, 4, 5]
    worker._gpu_numa_nodes = {0: 0, 1: 0, 4: 1, 5: 1}
    worker._gpu_to_model_uids = defaultdict(set)
    worker._user_specified_gpu_to_model_uids = defaultdict(set)
    worker._allow_multi_replica_per_gpu = True
    worker.allocate_devices = WorkerActor.allocate_devices.__get__(worker)
    worker._allocate_subpool_devices = WorkerActor._allocate_subpool_devices.__get__(
        worker
    )
    worker._download_model_files = AsyncMock(side_effect=asyncio.CancelledError)
    worker.release_devices = Mock(
        side_effect=WorkerActor.release_devices.__get__(worker)
    )
    monkeypatch.setattr(
        "xinference.core.worker.get_available_device_env_name",
        lambda: "CUDA_VISIBLE_DEVICES",
    )
    with pytest.raises(asyncio.CancelledError):
        await worker.launch_builtin_model(
            "m-rep0",
            "m",
            None,
            None,
            None,
            "Transformers",
            n_gpu=2,
            _scheduler_reserved_gpus=[0],
            _scheduler_last_gpus=[1, 5],
        )
    call = worker._download_model_files.await_args.kwargs
    assert call["model_env"]["CUDA_VISIBLE_DEVICES"] == ("1,5" if enabled else "0,1")
    assert not any(k.startswith("_scheduler_") for k in call["model_kwargs"])
    assert not worker._model_uid_launching_guard
    assert not worker._gpu_to_model_uids


@pytest.mark.parametrize("share", [True, False])
def test_disabled_local_selection_and_reservations_match_legacy(
    worker, monkeypatch, share
):
    from ..launch_strategy import reserve_free_gpu_slots

    scorer = Mock(side_effect=AssertionError("unexpected topology scoring"))
    monkeypatch.setattr("xinference.core.launch_strategy.select_gpu_group", scorer)
    monkeypatch.setattr("xinference.core.worker.select_gpu_group", scorer)
    worker._allow_multi_replica_per_gpu = share
    worker._total_gpu_devices = [5, 0, 4, 1]
    worker._exclusive_gpu_to_model_uid = {1: "owner"}
    # Shared allocation sorts ties by device ID. Non-sharing respects the
    # order supplied by the Worker, including a reordered CUDA mask.
    assert worker.allocate_devices("m", 2) == ([0, 4] if share else [0, 5])
    alloc = {
        "total": [5, 0, 4, 1],
        "exclusive": [1],
        "allow_multi_replica_per_gpu": share,
    }
    reserve_free_gpu_slots(alloc, 2)
    assert list(alloc.get("models", {})) == ([] if share else [0, 4])


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [False, True])
async def test_worker_uses_local_group_and_respects_pins(worker, monkeypatch, share):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    worker._allow_multi_replica_per_gpu = share
    worker._get_allowed_gpu_devices = AsyncMock(return_value=[0, 4, 5])
    snapshot = await worker.get_gpu_allocation_status()
    assert snapshot["scheduler_topology"]["numa_nodes"] == {0: 0, 4: 1, 5: 1}
    assert worker.allocate_devices("auto", 2, snapshot["total"]) == [4, 5]
    worker.release_devices("auto")
    assert await worker.allocate_devices_with_gpu_idx("pinned", "LLM", [0, 5]) == [0, 5]
    assert worker.allocate_devices("next", 2) == [1, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize(
    "args,expected",
    [
        ({"numa_bind_nodes": [0, 1]}, [0, 4]),
        ({"numa_bind_cpus": ["0", "4"]}, [0, 4]),
        ({"numa_node": [0, 1]}, [0, 4]),
        ({"envs": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}}, [0, 4]),
        ({"envs": {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}}, [4, 5]),
    ],
)
async def test_worker_auto_placement_preserves_mapping(
    worker, monkeypatch, share, args, expected
):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    worker._allow_multi_replica_per_gpu = share
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={**args, "_scheduler_reserved_gpus": {}}
    )
    worker._get_allowed_gpu_devices = AsyncMock(return_value=[0, 4, 5])
    snapshot = await worker.get_gpu_allocation_status()
    assert snapshot["scheduler_topology"]["cuda_device_order"] == "FASTEST_FIRST"
    assert worker.allocate_devices("m", 2, snapshot["total"]) == expected


def test_worker_preserves_secondary_running_model_order(worker, monkeypatch):
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    worker._user_specified_gpu_to_model_uids[0].add(("pinned", "LLM"))
    worker._user_specified_gpu_to_model_uids[4].add(("pinned", "LLM"))
    worker._gpu_to_model_uids[5].add("auto")
    # Equal total load, but device 5 loses the existing running-model tie.
    assert worker.allocate_devices("next", 2, [0, 4, 5]) == [0, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [False, True])
async def test_worker_filters_links_and_preserves_overrides(worker, monkeypatch, share):
    monkeypatch.setenv(numa.GPU_TOPOLOGY_ENV, "1")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    worker._allow_multi_replica_per_gpu = share
    worker._gpu_links = {
        i: {j: 1 for j in worker._total_gpu_devices if i != j}
        for i in worker._total_gpu_devices
    }
    worker._gpu_links[0][5] = worker._gpu_links[5][0] = 7
    worker._gpu_links[0][1] = worker._gpu_links[1][0] = 9
    worker._get_allowed_gpu_devices = AsyncMock(return_value=[0, 4, 5])
    snapshot = await worker.get_gpu_allocation_status()
    links = snapshot["scheduler_topology"]["gpu_links"]
    assert set(links) == {0, 4, 5}
    assert 1 not in links[0]
    assert worker.allocate_devices("m", 2, snapshot["total"]) == [0, 5]
    worker.release_devices("m")
    for options in (
        {"numa_bind_nodes": [0, 1]},
        {"envs": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}},
    ):
        worker._model_uid_launching_guard["m"] = LaunchInfo(payload=options)
        assert worker.allocate_devices("m", 2, snapshot["total"]) == [0, 4]
        worker.release_devices("m")
    assert await worker.allocate_devices_with_gpu_idx("pinned", "LLM", [4, 5]) == [4, 5]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled,engine,visible,options,expected",
    [
        (False, "vLLM", "5,0", {}, [None, None]),
        (True, "vLLM", "5,0", {}, ["1", "0"]),
        (True, "vLLM", "4,5", {}, ["1", "1"]),
        (True, "vLLM", "4", {"n_worker": 2}, ["1"]),
        (True, "vLLM", "5,0", {"n_worker": 2}, ["1", "0"]),
        (True, "vLLM", "5,0", {"numa_bind": False}, [None, None]),
        (True, "vLLM", "5,0", {"numa_bind": True}, [None, None]),
        (True, "vLLM", "5,0", {"numa_bind_nodes": [1, 0]}, [None, None]),
        (
            True,
            "vLLM",
            "5,0",
            {"envs": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}},
            [None, None],
        ),
        (True, "vLLM", "5,9", {}, [None, None]),
        (True, "vLLM", "5,5", {}, [None, None]),
        (True, "vLLM", "5", {}, [None, None]),
        (True, "SGLang", "5,0", {}, [None, None]),
    ],
)
async def test_managed_rank_binding(
    worker, monkeypatch, enabled, engine, visible, options, expected
):
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("XINFERENCE_SCHEDULER_NUMA_BIND", "0" if enabled else "1")
    monkeypatch.delenv("XINFERENCE_SCHEDULER_XOSCAR_RANK_NUMA_BIND", raising=False)
    if enabled:
        monkeypatch.setenv("XINFERENCE_SCHEDULER_XOSCAR_RANK_NUMA_BIND", "1")
    worker._subpool_creation_lock = asyncio.Lock()
    addresses = [f"rank{i}" for i in range(len(expected))]
    append = AsyncMock(side_effect=addresses)
    worker._main_pool = Mock(sub_processes={}, append_sub_pool=append)
    worker._ensure_subpool_monitor = AsyncMock()
    worker._model_uid_launching_guard["m"] = LaunchInfo(
        payload={"model_engine": engine, **options}
    )
    env = {"CUDA_VISIBLE_DEVICES": visible, "OTHER": "unchanged"}
    rollback = ["primary"]
    assert (
        await worker._create_rank_pools(len(expected), env, None, "m", rollback)
        == addresses
    )
    assert rollback == ["primary", *addresses]
    assert "_XINFERENCE_NUMA_NODE" not in env
    for call, node in zip(append.await_args_list, expected):
        child = call.kwargs["env"]
        assert child["CUDA_VISIBLE_DEVICES"] == visible
        assert child["OTHER"] == "unchanged"
        assert child.get("_XINFERENCE_NUMA_NODE") == node
        assert call.kwargs.get("modules") == (
            ["xinference.core._numa_bootstrap"] if node is not None else None
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("visible", ["4", "4,5"])
@pytest.mark.parametrize(
    "engine,model_type,settings",
    [
        ("vLLM", "LLM", {}),
        ("VLLM", "embedding", {}),
        ("vllm", "rerank", {}),
        ("vLLM-Omni", "audio", {}),
        ("SGLang", "LLM", {}),
        ("sglang", "image", {"SGLANG_AUTO_NUMA_BIND": "0"}),
        ("SGLANG", "LLM", {"SGLANG_AUTO_NUMA_BIND": "1", "SGLANG_NUMA_BIND_V2": "1"}),
        ("SGLang-Omni", "audio", {"SGLANG_SET_CPU_AFFINITY": "1"}),
    ],
)
async def test_native_engines_own_affinity(
    worker, monkeypatch, reload, visible, engine, model_type, settings
):
    monkeypatch.setenv("XINFERENCE_SCHEDULER_NUMA_BIND", "1")
    monkeypatch.setenv("XINFERENCE_SCHEDULER_XOSCAR_RANK_NUMA_BIND", "1")
    worker._subpool_creation_lock = asyncio.Lock()
    worker._main_pool = Mock(
        sub_processes={}, append_sub_pool=AsyncMock(return_value="child")
    )
    args = {"model_engine": engine, "model_type": model_type, "n_worker": 1}
    if reload:
        worker._model_uid_to_launch_args["m"] = args
    else:
        worker._model_uid_launching_guard["m"] = LaunchInfo(payload=args)
    env = {"CUDA_VISIBLE_DEVICES": visible, **settings}
    await worker._append_sub_pool_protected(env=env, model_uid="m")
    worker._main_pool.append_sub_pool.assert_awaited_once_with(
        env={**env, "XINFERENCE_MODEL_UID": "m"}, start_python=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled,visible,args,bind",
    [
        ("1", "4", {"n_worker": 1}, True),
        ("1", "4", {"model_engine": "Transformers"}, True),
        ("0", "4", {"n_worker": 1}, False),
        ("1", "4,5", {"n_worker": 1}, False),
        ("0", "4,5", {"model_engine": "Transformers"}, False),
        ("1", "5,4", {"model_engine": "Transformers"}, True),
        ("1", "4,5", {"model_engine": "llama.cpp"}, False),
        ("1", "4,5", {"model_engine": "Diffusers"}, False),
        ("1", "-1", {"n_worker": 1}, False),
        ("1", "9", {"n_worker": 1}, False),
        ("1", "4", {"n_worker": 2}, False),
        ("1", "4", {"numa_bind": False}, False),
        ("1", "4", {"numa_node": [1]}, False),
    ],
)
async def test_primary_subpool_binding(
    worker, monkeypatch, enabled, visible, args, bind
):
    monkeypatch.setenv("XINFERENCE_SCHEDULER_NUMA_BIND", enabled)
    monkeypatch.delenv("_XINFERENCE_NUMA_NODE", raising=False)
    worker._subpool_creation_lock = asyncio.Lock()
    worker._main_pool = Mock(
        sub_processes={}, append_sub_pool=AsyncMock(return_value="child")
    )
    worker._model_uid_launching_guard["m"] = LaunchInfo(payload=args)
    env = {"CUDA_VISIBLE_DEVICES": visible}
    await worker._append_sub_pool_protected(env=env, model_uid="m")
    kwargs = worker._main_pool.append_sub_pool.await_args.kwargs
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == visible
    assert "_XINFERENCE_NUMA_NODE" not in os.environ
    assert "_XINFERENCE_NUMA_NODE" not in env
    if bind:
        assert kwargs["modules"] == ["xinference.core._numa_bootstrap"]
        assert kwargs["env"]["_XINFERENCE_NUMA_NODE"] == "1"
    else:
        assert "modules" not in kwargs
        assert "_XINFERENCE_NUMA_NODE" not in kwargs["env"]


@pytest.mark.asyncio
async def test_transformers_binding_follows_each_replica_allocation(
    worker, monkeypatch
):
    monkeypatch.setattr(
        "xinference.core.worker.get_available_device_env_name",
        lambda: "CUDA_VISIBLE_DEVICES",
    )
    monkeypatch.setenv(numa.NUMA_BIND_ENV, "1")
    for uid, gpu_idx, node in [("a", [5, 4], 1), ("b", None, 0), ("c", [0, 4], None)]:
        args = {"model_engine": "transformers", "n_gpu": 2, "gpu_idx": gpu_idx}
        worker._model_uid_launching_guard[uid] = LaunchInfo(payload=args)
        env, devices = await worker._allocate_subpool_devices(
            uid, "LLM", n_gpu=2, gpu_idx=gpu_idx
        )
        assert devices == [str(i) for i in sorted(gpu_idx or [0, 1])]
        assert worker._model_numa_node(uid, env) == node
        assert env["CUDA_VISIBLE_DEVICES"] == ",".join(devices)


@pytest.mark.parametrize(
    "visible,options,expected",
    [
        ("0,1", {}, 0),
        ("7,4", {}, 1),
        ("4,7,5,6", {}, 1),
        ("4,5,0", {}, None),
        ("4,9,5", {}, None),
        ("4,4", {}, None),
        ("4,04", {}, None),
        ("4,", {}, None),
        ("4,-1", {}, None),
        ("4,GPU-uuid", {}, None),
        ("4,5", {"n_worker": 2}, None),
        ("4,5", {"numa_bind": False}, None),
        ("4,5", {"numa_bind": True}, None),
        ("4,5", {"numa_bind_nodes": [1, 1]}, None),
        ("4,5", {"numa_bind_cpus": "4-7"}, None),
        ("4,5", {"numa_node": 1}, None),
        ("4,5", {"envs": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}}, None),
    ],
)
def test_transformers_multi_gpu_launch_and_reload(
    worker, monkeypatch, visible, options, expected
):
    monkeypatch.setenv(numa.NUMA_BIND_ENV, "1")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    worker._gpu_numa_nodes.update({6: 1, 7: 1})
    args = {"model_engine": "Transformers", "n_worker": 1, **options}
    worker._model_uid_launching_guard["m"] = LaunchInfo(payload=args)
    env = {"CUDA_VISIBLE_DEVICES": visible}
    assert worker._model_numa_node("m", env) == expected
    del worker._model_uid_launching_guard["m"]
    worker._model_uid_to_launch_args["m"] = args
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert worker._model_numa_node("m", {}) == expected
    assert worker._model_numa_node("m", {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["unset", "off", "bind", "aware", "links"])
@pytest.mark.parametrize("controlled", [True, False])
@pytest.mark.parametrize("history", [False, True])
async def test_recovery_order_including_gpu_zero(
    worker, monkeypatch, setting, controlled, history
):
    if setting == "off":
        for switch in _SWITCHES:
            monkeypatch.setenv(switch, "0")
    elif setting != "unset":
        switch = {
            "bind": numa.NUMA_BIND_ENV,
            "aware": numa.NUMA_AWARE_ENV,
            "links": numa.GPU_TOPOLOGY_ENV,
        }[setting]
        monkeypatch.setenv(switch, "1")
    saved = {
        "old-rep0": {"model_uid": "old-rep0", "gpu_idx": None},
        "auto-rep0": {"model_uid": "auto-rep0", "_scheduler_last_gpus": [4, 5]},
        "pin-rep0": {"model_uid": "pin-rep0", "gpu_idx": 0},
        "pin-rep1": {"model_uid": "pin-rep1", "gpu_idx": [1]},
    }
    if not history:
        saved["auto-rep0"].pop("_scheduler_last_gpus")
    worker._control_fence = (
        MagicMock(checkpoint=AsyncMock(), authority=None) if controlled else None
    )
    worker._pending_recovery_launch_args = saved.copy()
    worker._model_uid_to_model = {}
    worker._load_persisted_launch_args = Mock(return_value=saved)
    worker._persist_launch_args = Mock()
    worker._supervisor_ref = AsyncMock()
    worker._supervisor_ref.claim_lost_replica.return_value = None
    worker._supervisor_ref.can_recover_model.return_value = True
    worker.get_supervisor_ref = AsyncMock()
    launch = worker.launch_builtin_model = AsyncMock()
    worker.wait_for_load = AsyncMock()
    await worker._try_recover_models()
    expected = list(saved)
    if history or setting in ("aware", "links"):
        autos = ["auto-rep0", "old-rep0"] if history else ["old-rep0", "auto-rep0"]
        expected = ["pin-rep0", "pin-rep1", *autos]
    assert [c.kwargs["model_uid"] for c in launch.await_args_list] == expected
    assert all("_scheduler_last_gpus" not in c.kwargs for c in launch.await_args_list)
    if controlled:
        assert not worker._pending_recovery_launch_args


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV])
@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("legacy", [True, False])
async def test_cold_recovery_after_scale_up(
    worker, monkeypatch, tmp_path, flag, share, legacy
):
    from ..replica_config import DeviceConfig, ReplicaConfig
    from .test_model_replica_scale import _FakeScaleWorker, _make_supervisor

    monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(
        "xinference.core.worker.get_available_device_env_name",
        lambda: "CUDA_VISIBLE_DEVICES",
    )
    worker._allow_multi_replica_per_gpu = share
    worker._gpu_numa_nodes = {0: 0, 1: 1, 4: 0, 5: 1}
    worker._pending_recovery_launch_args = {}
    worker._get_recovery_file_path = lambda: str(tmp_path / "models.json")
    uid = "demo-rep0"
    args = {
        "model_uid": uid,
        "model_engine": "Transformers",
        "model_type": "LLM",
        "n_worker": 1,
        "n_gpu": 2,
        "gpu_idx": None,
    }
    # Freeing GPU 4 before scale-up makes [0,4] the next topology choice.
    assert worker.allocate_devices(uid, 2, [0, 1]) == [0, 1]
    worker._model_uid_to_launch_args[uid] = args
    ref = _FakeScaleWorker(worker.address, args, total=worker._total_gpu_devices)
    sup = _make_supervisor([ref], args)
    ref.get_launch_args = AsyncMock(side_effect=worker.get_launch_args)
    await sup.add_model_replica(
        "demo",
        replica_config=ReplicaConfig(
            devices=[DeviceConfig(worker_ip=ref.address, gpu_idx=[4, 5])]
        ),
    )
    new = ref.launches[0]
    assert new["gpu_idx"] == [4, 5] and "_scheduler_last_gpus" not in new
    await worker.allocate_devices_with_gpu_idx(new["model_uid"], "LLM", new["gpu_idx"])
    worker._model_uid_to_launch_args[new["model_uid"]] = new
    worker._persist_launch_args()
    saved = worker._load_persisted_launch_args()
    assert saved[uid]["_scheduler_last_gpus"] == [0, 1]
    assert saved[uid]["gpu_idx"] is None
    assert "_scheduler_last_gpus" not in worker.get_launch_args(uid)
    assert "_scheduler_last_gpus" not in saved[new["model_uid"]]
    if legacy:
        saved[uid].pop("_scheduler_last_gpus")
    worker._load_persisted_launch_args = lambda: saved
    for model_uid in saved:
        worker.release_devices(model_uid)
    worker._model_uid_to_launch_args.clear()
    worker._supervisor_ref = AsyncMock()
    worker._supervisor_ref.describe_model.return_value = {}
    worker._supervisor_ref.claim_lost_replica.return_value = None
    worker._supervisor_ref.can_recover_model.return_value = True
    worker.get_supervisor_ref = AsyncMock()
    worker.wait_for_load = AsyncMock()
    allocations = {}

    async def launch(model_uid, n_gpu, gpu_idx, **kwargs):
        worker._model_uid_launching_guard[model_uid] = LaunchInfo(payload=kwargs)
        _, devices = await worker._allocate_subpool_devices(
            model_uid, "LLM", n_gpu=n_gpu, gpu_idx=gpu_idx
        )
        allocations[model_uid] = devices

    worker.launch_builtin_model = launch
    await worker._try_recover_models()
    assert list(allocations) == [new["model_uid"], uid]
    assert allocations == {uid: ["0", "1"], new["model_uid"]: ["4", "5"]}
    assert worker.wait_for_load.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize(
    "mode", ["off", "probe_failed", "missing", "corrupt", "legacy"]
)
async def test_restart_after_disabling_placement(
    worker, tmp_path, monkeypatch, share, mode
):
    path = tmp_path / "models.json"
    meta = tmp_path / "scheduler_placement.json"
    worker._get_recovery_file_path = lambda: str(path)
    worker._pending_recovery_launch_args = {}
    worker._allow_multi_replica_per_gpu = share
    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    auto, pin = "m-rep0", "m-rep1"
    worker._model_uid_to_launch_args = {
        auto: {"model_uid": auto, "n_gpu": 2, "gpu_idx": None},
        pin: {"model_uid": pin, "n_gpu": 1, "gpu_idx": [1]},
    }
    assert worker.allocate_devices(auto, 2, [0, 5]) == [0, 5]
    await worker.allocate_devices_with_gpu_idx(pin, "LLM", [1])
    worker._persist_launch_args()
    # An old binary reads only models.json and expands each record as kwargs.
    raw = json.loads(path.read_text())
    assert list(raw) == [pin, auto]
    assert raw == worker._model_uid_to_launch_args
    assert meta.is_file()
    if mode == "probe_failed":
        worker._gpu_numa_nodes.clear()
    else:
        monkeypatch.delenv(numa.NUMA_AWARE_ENV)
    if mode == "missing":
        meta.unlink()
    elif mode == "corrupt":
        meta.write_text("{")
    elif mode == "legacy":
        # Migrate the earlier inline representation on the next save.
        meta.unlink()
        raw[auto]["_scheduler_last_gpus"] = [0, 5]
        path.write_text(json.dumps({auto: raw[auto], pin: raw[pin]}))
    worker._supervisor_ref = AsyncMock()
    worker._supervisor_ref.describe_model.return_value = {}
    worker._supervisor_ref.claim_lost_replica.return_value = None
    worker._supervisor_ref.can_recover_model.return_value = True
    worker.get_supervisor_ref = AsyncMock()
    worker.wait_for_load = AsyncMock()
    placements = {}

    async def launch(model_uid, n_gpu, gpu_idx):
        if gpu_idx is None:
            placements[model_uid] = worker.allocate_devices(model_uid, n_gpu)
        else:
            placements[model_uid] = await worker.allocate_devices_with_gpu_idx(
                model_uid, "LLM", gpu_idx
            )
        worker._model_uid_to_launch_args[model_uid] = dict(
            model_uid=model_uid, n_gpu=n_gpu, gpu_idx=gpu_idx
        )
        worker._persist_launch_args()
        # Intermediate writes must not discard pending assignments.
        assert set(json.loads(path.read_text())) == {auto, pin}

    worker.launch_builtin_model = launch
    for _ in range(2):
        for uid in (auto, pin):
            worker.release_devices(uid)
        worker._model_uid_to_launch_args.clear()
        placements.clear()
        await worker._try_recover_models()
        assert list(placements) == [pin, auto]
        assert placements[pin] == [1]
        assert placements[auto] == (
            [0, 4] if mode in ("missing", "corrupt") else [0, 5]
        )
        assert "_scheduler_" not in path.read_text()
    worker.release_devices(auto)
    worker._model_uid_to_launch_args.pop(auto)
    worker._remove_persisted_launch_args(auto)
    assert not meta.exists()
    assert list(worker._load_persisted_launch_args()) == [pin]
    assert worker.allocate_devices(auto, 2) == [0, 4]


def test_recovery_metadata_matches_only_the_saved_generation(
    worker, tmp_path, monkeypatch
):
    path = tmp_path / "models.json"
    worker._get_recovery_file_path = lambda: str(path)
    worker._pending_recovery_launch_args = {}
    args = {"model_uid": "m", "model_name": "old", "n_gpu": 2}
    worker._model_uid_to_launch_args["m"] = args
    monkeypatch.setenv(numa.GPU_TOPOLOGY_ENV, "1")
    worker.allocate_devices("m", 2, [4, 5])
    worker._persist_launch_args()
    assert worker._load_persisted_launch_args()["m"]["_scheduler_last_gpus"] == [4, 5]
    # A downgraded Worker replaces the model without managing the companion file.
    replacement = {"m": {**args, "model_name": "replacement"}}
    path.write_text(json.dumps(replacement))
    assert worker._load_persisted_launch_args() == replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_available", [None, False, True])
async def test_process_recovery_captures_devices_before_release(
    monkeypatch, cache_available
):
    from ..weight_cache import WeightCacheBinding
    from .test_worker import _RecordingSupervisorRef, _RecoverWorkerStub

    monkeypatch.setenv(numa.NUMA_AWARE_ENV, "1")
    monkeypatch.setattr("xinference.core.worker._parse_gpu_indices", lambda _: [1, 5])
    monkeypatch.setattr(
        "xinference.core.worker._snapshot_gpu_free_ratio", lambda _: 1.0
    )
    monkeypatch.setattr(
        "xinference.core.worker._poll_gpus_for_recover", lambda *_: (True, 1.0)
    )
    uid = "model-x-0"
    worker = _RecoverWorkerStub(_RecordingSupervisorRef(), recover_raises=False)
    worker._gpu_numa_nodes = {0: 0, 1: 0, 4: 1, 5: 1}
    worker._gpu_to_model_uids = {1: {uid}, 5: {uid}}
    worker._weight_cache_owners = {}
    if cache_available is not None:
        ref = Mock(address="owner", available=AsyncMock(return_value=cache_available))
        owner = WeightCacheBinding(ref, ("1", "5"), "/weights")
        worker._weight_cache_owners[uid] = owner
        worker._model_uid_to_model_status = {uid: Mock(model_state="ready")}

    async def release(model_uid, is_model_die):
        worker._weight_cache_owners.pop(model_uid, None)
        worker._gpu_to_model_uids.clear()

    worker.terminate_model = AsyncMock(side_effect=release)
    worker._terminate_model = AsyncMock()
    worker.recover_model = AsyncMock()
    await WorkerActor.recover_sub_pool(worker, "addr-1")
    if cache_available:
        worker._terminate_model.assert_awaited_once_with(
            uid, is_model_die=True, retain_weights=owner
        )
        worker.terminate_model.assert_not_awaited()
        assert worker._gpu_to_model_uids == {1: {uid}, 5: {uid}}
    else:
        worker.terminate_model.assert_awaited_once_with(uid, is_model_die=True)
        assert not worker._gpu_to_model_uids
    assert worker.recover_model.await_args.args[0]["_scheduler_last_gpus"] == [1, 5]
    assert "_scheduler_last_gpus" not in worker._model_uid_to_launch_args[uid]


@pytest.mark.parametrize(
    "flag", [None, numa.NUMA_BIND_ENV, numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV]
)
def test_recovery_preference_is_soft_and_local(worker, monkeypatch, flag):
    if flag:
        monkeypatch.setenv(flag, "1")
    optimize = flag in (numa.NUMA_AWARE_ENV, numa.GPU_TOPOLOGY_ENV)
    assert worker.allocate_devices("m", 2, [1, 5]) == [1, 5]
    args = worker._recovery_args("m", {"n_gpu": 2, "gpu_idx": None})
    assert ("_scheduler_last_gpus" in args) == optimize
    worker.release_devices("m")
    # A file from a previously enabled Worker must also be safe when disabled.
    args["_scheduler_last_gpus"] = [1, 5]
    worker._model_uid_launching_guard["m"] = LaunchInfo(payload=args)
    assert worker.allocate_devices("m", 2) == ([1, 5] if optimize else [0, 1])
    worker.release_devices("m")
    assert worker.allocate_devices("m", 2, [0, 1, 4]) == [0, 1]
    worker.release_devices("m")
    worker._exclusive_gpu_to_model_uid[5] = "exclusive"
    assert worker.allocate_devices("m", 2) == [0, 1]
    worker.release_devices("m")
    worker._exclusive_gpu_to_model_uid.clear()
    worker._gpu_to_model_uids[5].add("busy")
    assert worker.allocate_devices("m", 2) == [0, 1]


def test_reload_uses_inherited_mask_and_checks_order(worker, monkeypatch):
    worker._model_uid_to_launch_args["m"] = {"n_worker": 1}
    monkeypatch.setenv("XINFERENCE_SCHEDULER_NUMA_BIND", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    assert worker._model_numa_node("m", {}) == 0
    assert worker._model_numa_node("m", {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) is None
    assert worker._model_numa_node("auxiliary", {}) is None


def test_subpool_preload_respects_cpuset_and_handles_denied_policy(
    topology, monkeypatch
):
    _, _, status = topology
    pin = Mock()
    prefer = Mock(side_effect=PermissionError())
    monkeypatch.setattr(numa, "_prefer_memory", prefer)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {3, 4, 5}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", pin, raising=False)
    monkeypatch.setenv("_XINFERENCE_NUMA_NODE", "1")
    runpy.run_module("xinference.core._numa_bootstrap")
    assert "_XINFERENCE_NUMA_NODE" not in os.environ
    pin.assert_called_once_with(0, {4, 5})
    prefer.assert_called_once_with(1)
    pin.reset_mock()
    prefer.reset_mock()
    status.write_text("Mems_allowed_list:\t0\n")
    numa.bind_model_to_node(1)
    pin.assert_not_called()
    status.write_text("Mems_allowed_list:\t0-1\n")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    numa.bind_model_to_node(1)
    pin.assert_not_called()
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {4}, raising=False)
    pin.side_effect = PermissionError()
    numa.bind_model_to_node(1)
    pin.assert_called_once_with(0, {4})
    prefer.assert_not_called()


def test_existing_threads_keep_their_own_limits(topology, monkeypatch):
    # One unrestricted thread, two with existing constraints, and two races.
    masks = {0: {2, 4, 5, 6}, 12: {4, 6, 7}, 13: {1, 2}, 14: {4}, 16: {3, 4}}
    for tid in range(11, 17):
        (numa._TASKS / str(tid)).mkdir(parents=True)

    def affinity(tid):
        if tid == 15:
            raise ProcessLookupError
        return masks[tid]

    def pin(tid, cpus):
        if tid == 16:
            raise PermissionError
        masks[tid] = set(cpus)

    monkeypatch.setattr(numa.threading, "get_native_id", lambda: 11)
    monkeypatch.setattr(os, "sched_getaffinity", affinity, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", pin, raising=False)
    prefer = Mock()
    monkeypatch.setattr(numa, "_prefer_memory", prefer)
    numa.bind_model_to_node(1)
    assert masks == {0: {4, 5, 6}, 12: {4, 6}, 13: {1, 2}, 14: {4}, 16: {3, 4}}
    prefer.assert_called_once_with(1)


def test_preferred_memory_preserves_existing_policy(monkeypatch):
    lib = Mock()
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: lib)
    lib.get_mempolicy.return_value = 0
    lib.set_mempolicy.return_value = 0
    numa._prefer_memory(65)
    mode, mask, maxnode = lib.set_mempolicy.call_args.args
    assert mode == 1 and maxnode.value > 65
    assert (
        sum(
            word << (i * ctypes.sizeof(ctypes.c_ulong) * 8)
            for i, word in enumerate(mask)
        )
        == 1 << 65
    )

    def existing_policy(mode, *args):
        mode._obj.value = 2
        return 0

    lib.get_mempolicy.side_effect = existing_policy
    numa._prefer_memory(0)
    lib.set_mempolicy.assert_called_once()
