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

import asyncio
import itertools
import random
from unittest.mock import AsyncMock, MagicMock

import pytest

from xinference.core.launch_strategy import (
    GpuLocality,
    IdleFirstLaunchStrategy,
    reserve_free_gpu_slots,
    select_gpu_group,
)
from xinference.core.model_reload import ModelReloadMixin
from xinference.core.utils import assign_replica_gpu, build_replica_model_uid


class DummyRef:
    def __init__(self, address: str):
        self.address = address


class DummyWorkerRef:
    def __init__(
        self,
        address: str,
        model_count: int,
        launched: list,
        resolved_download_hub: str = "huggingface",
    ):
        self.address = address
        self._model_count = model_count
        self._launched = launched
        self._resolved_download_hub = resolved_download_hub
        self.resolve_calls: list[tuple] = []
        self.launch_kwargs: list[dict] = []

    async def get_model_count(self) -> int:
        return self._model_count

    async def get_gpu_allocation_status(self):
        return None

    async def launch_builtin_model(self, *args, **kwargs):
        self._launched.append(self.address)
        self.launch_kwargs.append(kwargs)
        if kwargs.get("shard") == 0:
            return "subpool", {"driver": "info"}
        return "subpool"

    async def resolve_download_hub(self, download_hub, model_path):
        self.resolve_calls.append((download_hub, model_path))
        return self._resolved_download_hub

    async def wait_for_load(self, model_uid: str):
        return None


class DummyStatusGuard:
    def __init__(self):
        self.instance_info = {}
        self.replica_counts = {}
        self.updates = []

    async def set_instance_info(self, model_uid: str, instance_info):
        self.instance_info[model_uid] = instance_info
        self.replica_counts[model_uid] = instance_info.replica

    async def update_instance_info(self, model_uid: str, updates: dict):
        self.updates.append((model_uid, updates))
        if "replica" in updates:
            self.replica_counts[model_uid] = updates["replica"]
        return None

    async def update_replica_status(
        self, model_uid: str, replica_id: int, updates: dict
    ):
        return None

    async def remove_replica_status(self, model_uid: str, replica_id: int):
        self.replica_counts[model_uid] -= 1
        return self.replica_counts[model_uid]


class DummySupervisor(ModelReloadMixin):
    def __init__(self, workers):
        from xinference.core.supervisor import SupervisorActor

        self._worker_address_to_worker = workers
        self._worker_metadata_generation = {}
        self._model_uid_to_replica_info = {}
        self._model_reload_tasks = {}
        self._replica_model_uid_to_worker = {}
        self._replica_model_uid_to_worker_shards = {}
        self._initial_model_launches = {}
        self._async_launch_tasks = set()
        self._status_guard_ref = DummyStatusGuard()
        self._unexpected_down_replicas = {}
        self._worker_status = {}
        self._workers_launching = {}
        self._autostart_store_lock = asyncio.Lock()
        self._launch_history_store = MagicMock()
        self._collective_manager_mapping = {}
        self._block_tracker_mapping = {}
        self._build_replica_info = SupervisorActor._build_replica_info
        self._choose_worker = SupervisorActor._choose_worker.__get__(self)
        self._clear_unexpected_down_replicas = (
            SupervisorActor._clear_unexpected_down_replicas.__get__(self)
        )
        self._launch_builtin_sharded_model = (
            SupervisorActor._launch_builtin_sharded_model.__get__(self)
        )
        self._resolve_download_hub_from_workers = (
            SupervisorActor._resolve_download_hub_from_workers
        )
        self.launch_builtin_model = SupervisorActor.launch_builtin_model.__get__(self)
        self._launch_builtin_model = SupervisorActor._launch_builtin_model.__get__(self)
        self._run_initial_model_launch = (
            SupervisorActor._run_initial_model_launch.__get__(self)
        )
        self._recover_failed_initial_model_launch = (
            SupervisorActor._recover_failed_initial_model_launch.__get__(self)
        )
        self._fail_initial_model_launch = (
            SupervisorActor._fail_initial_model_launch.__get__(self)
        )
        self._get_worker_host = SupervisorActor._get_worker_host
        self._get_worker_refs_by_ip = SupervisorActor._get_worker_refs_by_ip.__get__(
            self
        )
        self._resolve_worker_addresses = (
            SupervisorActor._resolve_worker_addresses.__get__(self)
        )
        # Fields used by _invalidate_list_models_debounce_cache (called from
        # _launch_builtin_sharded_model after model launch completes).
        self._list_models_result_cache = {}
        self._list_models_cache_version = 0

    def _invalidate_list_models_debounce_cache(self) -> None:
        self._list_models_result_cache = {}
        self._list_models_result_cache_time = 0.0
        self._list_models_cache_version += 1

    def is_local_deployment(self) -> bool:
        return False

    async def terminate_model(self, model_uid: str, suppress_exception: bool = False):
        return None


class ShardLifecycleWorker(DummyWorkerRef):
    def __init__(self, address):
        super().__init__(address, model_count=0, launched=[])
        self.models = set()
        self.error = None
        self.fail_uid = None
        self.terminated = []

    async def launch_builtin_model(self, model_uid, **kwargs):
        if model_uid in self.models:
            raise ValueError(f"{model_uid} is already running")
        if model_uid == self.fail_uid:
            raise self.error
        self.models.add(model_uid)
        return await super().launch_builtin_model(model_uid=model_uid, **kwargs)

    async def terminate_model(self, model_uid):
        if model_uid in self.models:
            self.models.remove(model_uid)
            self.terminated.append(model_uid)


def _shard_lifecycle_supervisor(n_worker):
    from xinference.core.supervisor import SupervisorActor

    workers = [ShardLifecycleWorker(f"w{i}:1000") for i in range(n_worker)]
    supervisor = DummySupervisor({w.address: w for w in workers})
    supervisor._model_replica_locks = {}
    supervisor._model_reload_tasks = {}
    supervisor._model_reload_status = {}
    supervisor._cleanup_distributed_actors = AsyncMock()
    supervisor._clear_replica_model_gpu_memory = MagicMock()
    for name in (
        "terminate_model",
        "_terminate_model",
        "_cleanup_failed_initial_model_launch",
        "_clear_model_routing",
        "_get_model_replica_lock",
        "_iter_active_replica_model_uids",
    ):
        setattr(supervisor, name, getattr(SupervisorActor, name).__get__(supervisor))
    return supervisor, workers


async def _launch_shard_lifecycle(supervisor, workers, replica):
    return await supervisor._launch_builtin_sharded_model(
        model_uid="sharded",
        model_name="demo",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="LLM",
        n_gpu=None,
        n_worker=len(workers),
        worker_ip=[w.address for w in workers],
        replica=replica,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "n_worker,fail_shard,replica", [(2, 1, 1), (3, 2, 1), (2, 0, 1), (2, 1, 2)]
)
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
async def test_sharded_launch_failure_rolls_back(
    n_worker, fail_shard, replica, error_type
):
    supervisor, workers = _shard_lifecycle_supervisor(n_worker)
    failing_worker = workers[fail_shard]
    failing_worker.fail_uid = build_replica_model_uid("sharded", replica - 1)
    failing_worker.error = error_type("injected shard launch failure")

    with pytest.raises(error_type) as exc:
        await _launch_shard_lifecycle(supervisor, workers, replica)
    # Python 3.10 may recreate cancellation exceptions across a Task boundary.
    # Cancellation propagation and rollback, rather than object identity, are
    # the contract; ordinary launch failures still preserve their exception.
    if error_type is not asyncio.CancelledError:
        assert exc.value is failing_worker.error
    for i, worker in enumerate(workers):
        expected = [build_replica_model_uid("sharded", r) for r in range(replica - 1)]
        if i < fail_shard:
            expected.append(failing_worker.fail_uid)
        assert sorted(worker.terminated) == sorted(expected)
        assert not worker.models
    assert not supervisor._replica_model_uid_to_worker
    assert not supervisor._model_uid_to_replica_info

    failing_worker.fail_uid = None
    assert await _launch_shard_lifecycle(supervisor, workers, replica) == "sharded"
    await supervisor.terminate_model("sharded")
    assert all(not worker.models for worker in workers)


@pytest.mark.asyncio
@pytest.mark.parametrize("replica", [1, 2])
async def test_sharded_launch_terminate_relaunch(replica):
    supervisor, workers = _shard_lifecycle_supervisor(2)
    for _ in range(2):
        assert await _launch_shard_lifecycle(supervisor, workers, replica) == "sharded"
        for r in range(replica):
            uid = build_replica_model_uid("sharded", r)
            assert all(uid in worker.models for worker in workers)
            assert supervisor._replica_model_uid_to_worker[uid] == workers
        await supervisor.terminate_model("sharded")
        assert all(not worker.models for worker in workers)
        assert not supervisor._replica_model_uid_to_worker
        assert not supervisor._model_uid_to_replica_info


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["delete", "restart"])
async def test_sharded_launch_pending_shard_lifecycle(action):
    from xinference.core.supervisor import SupervisorActor

    supervisor, workers = _shard_lifecycle_supervisor(2)
    supervisor._replica_model_uid_to_worker_shards = {}
    if action == "delete":
        supervisor._pd_model_mapping = {}
        supervisor._refresh_replica_scheduler = (
            SupervisorActor._refresh_replica_scheduler
        )
        supervisor._status_guard_ref.get_replica_statuses = AsyncMock(return_value=[])
        methods = ("terminate_model_replica", "_terminate_model_replica")
    else:
        supervisor._get_model_uid_and_replica_index = (
            SupervisorActor._get_model_uid_and_replica_index
        )
        methods = (
            "_rebuild_worker_replica_state",
            "_remove_worker_from_replica_mappings",
        )
    for name in methods:
        setattr(supervisor, name, getattr(SupervisorActor, name).__get__(supervisor))

    entered, release = asyncio.Event(), asyncio.Event()
    original_launch = workers[1].launch_builtin_model

    async def delayed_launch(model_uid, **kwargs):
        entered.set()
        await release.wait()
        return await original_launch(model_uid, **kwargs)

    workers[1].launch_builtin_model = delayed_launch
    task = asyncio.create_task(_launch_shard_lifecycle(supervisor, workers, 1))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        if action == "delete":
            with pytest.raises(ValueError, match="Model not found.*sharded-rep0"):
                await supervisor.terminate_model_replica("sharded", 0)
        else:
            # A restarted worker has already lost its models; termination is harmless.
            workers[0].models.clear()

            async def terminate_absent_model(model_uid):
                workers[0].terminated.append(model_uid)

            workers[0].terminate_model = terminate_absent_model
            workers[0].wait_for_load = AsyncMock(
                side_effect=RuntimeError("injected load failure")
            )
            supervisor._rebuild_worker_replica_state(workers[0], [])
    finally:
        release.set()
        outcomes = await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True), 5
        )

    uid = build_replica_model_uid("sharded", 0)
    if action == "delete":
        assert outcomes == ["sharded"]
        assert all(uid in worker.models for worker in workers)
        assert supervisor._replica_model_uid_to_worker[uid] == workers
        await supervisor.terminate_model("sharded")
    else:
        assert isinstance(outcomes[0], RuntimeError)
        assert str(outcomes[0]) == "injected load failure"
        assert all(worker.terminated == [uid] for worker in workers)
    assert all(not worker.models for worker in workers)
    assert not supervisor._replica_model_uid_to_worker
    assert not supervisor._model_uid_to_replica_info


def test_worker_address_resolution_prefers_exact_worker_address():
    worker_1 = DummyRef("worker-1:30001")
    worker_2 = DummyRef("worker-1:30002")
    supervisor = DummySupervisor(
        {
            worker_1.address: worker_1,
            worker_2.address: worker_2,
        }
    )

    assert supervisor._get_worker_refs_by_ip("worker-1:30001") == [worker_1]
    assert set(supervisor._get_worker_refs_by_ip("worker-1")) == {
        worker_1,
        worker_2,
    }


def test_worker_address_resolution_supports_multiple_addresses():
    worker_1 = DummyRef("worker-1:30001")
    worker_2 = DummyRef("worker-2:30001")
    supervisor = DummySupervisor(
        {
            worker_1.address: worker_1,
            worker_2.address: worker_2,
        }
    )

    refs = supervisor._get_worker_refs_by_ip("worker-1:30001, worker-2:30001")

    assert refs == [worker_1, worker_2]


def test_worker_address_resolution_rejects_unknown_address():
    worker = DummyRef("worker-1:30001")
    supervisor = DummySupervisor({worker.address: worker})

    with pytest.raises(
        ValueError, match="Worker ip address worker-1:30002 is not in the cluster"
    ):
        supervisor._get_worker_refs_by_ip("worker-1:30002")


def test_assign_replica_gpu_single_slot_reused():
    # single gpu_idx with multiple replicas should be invalid
    with pytest.raises(ValueError):
        assign_replica_gpu(build_replica_model_uid("foo", 0), replica=6, gpu_idx=[1])


def test_assign_replica_gpu_slicing():
    # multiple gpu_idx are sliced by replica id
    assert assign_replica_gpu(
        build_replica_model_uid("foo", 0), replica=3, gpu_idx=[0, 1, 2]
    ) == [0]
    assert assign_replica_gpu(
        build_replica_model_uid("foo", 1), replica=3, gpu_idx=[0, 1, 2]
    ) == [1]
    assert assign_replica_gpu(
        build_replica_model_uid("foo", 2), replica=3, gpu_idx=[0, 1, 2]
    ) == [2]


@pytest.mark.parametrize(
    "loads,nodes,expected",
    [
        ([0, 0, 0], {0: 0, 4: 1, 5: 1}, [4, 5]),
        ([0, 1, 1], {0: 0, 4: 1, 5: 0}, [0, 5]),
        ([0, 1, 1], {0: 0, 4: 1, 5: 1}, [0, 4]),
        ([0, 0, 1], {0: 0, 4: 1, 5: 1}, [0, 4]),
        ([0, 0, 0], {0: -1, 4: 1, 5: 1}, [0, 4]),
        ([0, 0, 0], {4: 1, 5: 1}, [0, 4]),
        ([0, 0, 0], None, [0, 4]),
    ],
)
def test_numa_only_breaks_equal_load_ties(loads, nodes, expected):
    group = select_gpu_group(list(zip(loads, [0, 4, 5])), 2, nodes)
    assert group.devices == expected


def test_numa_group_matches_exhaustive_minimum():
    # Compare the linear scan to every combination for two interleaved nodes.
    nodes = {dev: dev % 2 for dev in range(6)}

    def score(group):
        return (
            sum(load for load, _ in group),
            len({nodes[d] for _, d in group}),
            group,
        )

    for loads in itertools.product(range(3), repeat=len(nodes)):
        ranked = sorted((load, dev) for dev, load in enumerate(loads))
        for count in (2, 3, 4):
            best = min(itertools.combinations(ranked, count), key=score)
            chosen = select_gpu_group(ranked, count, nodes)
            assert chosen.devices == [dev for _, dev in best]
            assert chosen.locality == (
                GpuLocality.LOCAL if score(best)[1] == 1 else GpuLocality.CROSS_NUMA
            )


@pytest.mark.parametrize("share", [True, False])
def test_legacy_idle_first_equivalence_without_placement_opt_in(share):
    """Compare the original (load sum, address) rule on every small cluster."""
    strategy = IdleFirstLaunchStrategy({})
    for loads in itertools.product(range(3), repeat=6):
        candidates = []
        expected = []
        for addr, counts in (("b", loads[:3]), ("a", loads[3:])):
            alloc = {
                "total": [0, 1, 2, 3],
                "exclusive": [3],
                "models": {str(i): ["m"] * n for i, n in enumerate(counts) if i != 1},
                "user_specified": {1: [["pinned", "LLM"]] * counts[1]},
                "allow_multi_replica_per_gpu": share,
                # A diagnostic snapshot alone must never opt in to scoring.
                "numa_nodes": {0: 0, 1: 1, 2: 1},
                "gpu_links": {0: {1: 1, 2: 7}, 1: {0: 1, 2: 1}, 2: {0: 7, 1: 1}},
            }
            candidates.append({"ref": DummyRef(addr), "alloc": alloc})
            eligible = sorted((n, i) for i, n in enumerate(counts) if share or not n)
            if len(eligible) >= 2:
                expected.append(
                    (
                        sum(n for n, _ in eligible[:2]),
                        addr,
                        [i for _, i in eligible[:2]],
                    )
                )
        choice = strategy._select_least_loaded_gpu(candidates, 2)
        if not expected:
            assert choice is None
        else:
            _, address, devices = min(expected)
            assert choice is not None
            assert (choice[0].address, choice[1]) == (address, devices)


@pytest.mark.parametrize("unknown", [None, {}, {"0": 0}, {0: 0, 1: -1}])
def test_unknown_topology_preserves_worker_order_on_ties(unknown):
    # A third candidate with incomplete topology must not make the outcome
    # depend on the order in which known local and cross-node groups arrive.
    strategy = IdleFirstLaunchStrategy({})
    for order in itertools.permutations("abc"):
        nodes = {"a": unknown, "b": {0: 0, 1: 1}, "c": {0: 1, 1: 1}}
        candidates = [
            {
                "ref": DummyRef(addr),
                "count": 0,
                "alloc": {
                    "total": [0, 1],
                    "scheduler_topology": {"numa_nodes": nodes[addr]},
                },
            }
            for addr in order
        ]
        if unknown is None:
            next(c for c in candidates if c["ref"].address == "a")["alloc"].pop(
                "scheduler_topology"
            )
        worker, devices = strategy._select_least_loaded_gpu(candidates, 2)
        assert (worker.address, devices) == ("a", [0, 1])


@pytest.mark.parametrize("nodes,expected", [({0: 0, 1: 0}, "a"), ({0: 0, 1: 1}, "b")])
def test_single_node_worker_and_busy_legacy_worker(nodes, expected):
    # A higher-load worker lacking topology does not affect a lower-load tie.
    strategy = IdleFirstLaunchStrategy({})
    candidates = [
        {
            "ref": DummyRef("a"),
            "count": 0,
            "alloc": {"total": [0, 1], "scheduler_topology": {"numa_nodes": nodes}},
        },
        {
            "ref": DummyRef("b"),
            "count": 0,
            "alloc": {
                "total": [4, 5],
                "scheduler_topology": {"numa_nodes": {4: 1, 5: 1}},
            },
        },
        {
            "ref": DummyRef("c"),
            "count": 1,
            "alloc": {"total": [0, 1], "models": {0: ["busy"]}},
        },
    ]
    worker, _ = strategy.select_worker(candidates, 2)
    assert worker.address == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,options,expected",
    [
        ("vLLM", {"numa_bind_nodes": [0, 1]}, [0, 4]),
        ("vLLM", {"numa_bind_cpus": ["0-3", "4-7"]}, [0, 4]),
        ("SGLang", {"numa_node": [0, 1]}, [0, 4]),
        ("vLLM", {"envs": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}}, [0, 4]),
        ("vLLM", {"envs": {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}}, [4, 5]),
        ("SGLang", {"envs": {"SGLANG_AUTO_NUMA_BIND": "1"}}, [4, 5]),
        ("vLLM", {"gpu_idx": [0, 4]}, [0, 4]),
    ],
)
async def test_numa_placement_preserves_engine_options(
    monkeypatch, engine, options, expected
):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", "idlefirst"
    )
    # Compare the override to the worker's order, even on a different host.
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    worker = DummyWorkerRef("worker:1", 0, [])
    alloc = {
        "total": [0, 4, 5],
        "scheduler_topology": {
            "numa_nodes": {0: 0, 4: 1, 5: 1},
            "cuda_device_order": "FASTEST_FIRST",
        },
        "allow_multi_replica_per_gpu": False,
    }
    worker.get_gpu_allocation_status = AsyncMock(return_value=alloc)
    supervisor = DummySupervisor({worker.address: worker})
    await supervisor.launch_builtin_model(
        model_uid="demo",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine=engine,
        n_gpu=2,
        **options,
    )
    launch = worker.launch_kwargs[0]
    assert launch["gpu_idx"] == expected
    assert all(launch[key] == value for key, value in options.items())
    assert "scheduler_topology" in alloc and "models" not in alloc


@pytest.mark.asyncio
async def test_numa_initial_placement_and_scale_up(monkeypatch):
    from xinference.core.supervisor import SupervisorActor

    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", "idlefirst"
    )
    remote, local = [DummyWorkerRef(addr, 0, []) for addr in ("a:1", "b:2")]
    remote.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0, 1],
            "scheduler_topology": {"numa_nodes": {0: 0, 1: 1}},
            "allow_multi_replica_per_gpu": False,
        }
    )
    alloc = {
        "total": [0, 1, 2, 4, 5],
        "exclusive": [1],
        "user_specified": {"2": [["busy", "LLM"]]},
        "scheduler_topology": {"numa_nodes": {"0": 0, "1": 0, "2": 0, "4": 1, "5": 1}},
        "allow_multi_replica_per_gpu": False,
    }
    local.get_gpu_allocation_status = AsyncMock(side_effect=alloc.copy)
    supervisor = DummySupervisor({w.address: w for w in (remote, local)})
    assert await SupervisorActor._select_worker_for_scale_up(supervisor, 2) == (
        local,
        [4, 5],
    )
    await supervisor.launch_builtin_model(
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
    assert local.launch_kwargs[0]["gpu_idx"] == [4, 5]
    assert remote.launch_kwargs[0]["gpu_idx"] == [0, 1]
    reserve_free_gpu_slots(alloc, 2)
    assert set(alloc["models"]) == {4, 5}


def test_idle_first_prefers_empty_gpu(monkeypatch):
    random.seed(42)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    worker = DummyRef("w1:1000")
    worker_candidates = [
        {
            "ref": worker,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {0: ["m0"]},  # gpu0 has load, gpu1 empty
                "user_specified": {},
            },
        }
    ]
    ref, gpu_idx = strategy.select_worker(worker_candidates)
    assert ref is worker
    assert gpu_idx == [1]  # pick the empty gpu1


def test_idle_first_excludes_reserved_gpu_from_multi_gpu_group():
    strategy = IdleFirstLaunchStrategy(worker_status={})
    worker = DummyRef("w1:1000")
    candidates = [
        {
            "ref": worker,
            "count": 0,
            "alloc": {
                "total": [0, 1, 2],
                "models": {0: ["owner"], 1: ["m1", "m2"], 2: ["m3", "m4"]},
                "exclusive": [0],
                "allow_multi_replica_per_gpu": True,
            },
        }
    ]
    assert strategy.select_worker(candidates, n_gpu=2) == (worker, [1, 2])


def test_idle_first_skips_occupied_gpus_when_sharing_disabled():
    strategy = IdleFirstLaunchStrategy(worker_status={})
    w1 = DummyRef("w1:1000")
    w2 = DummyRef("w2:1000")
    candidates = [
        {
            "ref": w1,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {0: ["m0"]},
                "user_specified": {},
                "allow_multi_replica_per_gpu": False,
            },
        },
        {
            "ref": w2,
            "count": 2,
            "alloc": {
                "total": [0, 1],
                "models": {0: ["a", "b"], 1: ["c"]},
                "user_specified": {},
                "allow_multi_replica_per_gpu": True,
            },
        },
    ]
    assert strategy.select_worker(candidates, n_gpu=2) == (w2, [1, 0])

    all_occupied = [
        {
            "ref": w1,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {0: ["m0"], 1: ["m1"]},
                "user_specified": {},
                "allow_multi_replica_per_gpu": False,
            },
        },
        {
            "ref": w2,
            "count": 2,
            "alloc": {
                "total": [0, 1],
                "models": {0: ["a", "b"], 1: ["c"]},
                "user_specified": {},
                "allow_multi_replica_per_gpu": True,
            },
        },
    ]
    assert strategy.select_worker(all_occupied, n_gpu=1) == (w2, [1])


def test_idle_first_reserve_slot_preserves_string_gpu_keys():
    strategy = IdleFirstLaunchStrategy(worker_status={})
    worker = DummyRef("w1:1000")
    candidates = [
        {
            "ref": worker,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {"0": ["m0"], "1": ["m1"]},
                "user_specified": {},
            },
        }
    ]
    ref1, gpu1 = strategy.select_worker(candidates)
    ref2, gpu2 = strategy.select_worker(candidates)
    assert ref1 is worker and ref2 is worker
    assert set(gpu1 + gpu2) == {0, 1}
    assert gpu1 != gpu2
    assert len(candidates[0]["alloc"]["models"]["0"]) == 2
    assert len(candidates[0]["alloc"]["models"]["1"]) == 2


def test_idle_first_balances_with_reserve(monkeypatch):
    random.seed(0)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    worker = DummyRef("w1:1000")
    candidates = [
        {
            "ref": worker,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {},
                "user_specified": {},
            },
        }
    ]
    # first pick should choose one gpu, reserve it, second pick should choose the other
    _, gpu_idx1 = strategy.select_worker(candidates)
    _, gpu_idx2 = strategy.select_worker(candidates)
    assert set(gpu_idx1 + gpu_idx2) == {0, 1}
    assert gpu_idx1 != gpu_idx2


def test_idle_first_fallback_to_count_when_no_alloc():
    random.seed(0)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    w1 = DummyRef("w1:1000")
    w2 = DummyRef("w2:1000")
    candidates = [
        {"ref": w1, "count": 1, "alloc": None},
        {"ref": w2, "count": 0, "alloc": None},
    ]
    ref, gpu_idx = strategy.select_worker(candidates)
    assert ref is w2  # least count
    assert gpu_idx is None  # let worker decide when no alloc info


def test_multi_worker_multi_gpu_even_distribution():
    random.seed(123)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    w1 = DummyRef("w1:1000")
    w2 = DummyRef("w2:1000")
    candidates = [
        {
            "ref": w1,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {},
                "user_specified": {},
            },
        },
        {
            "ref": w2,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {},
                "user_specified": {},
            },
        },
    ]
    seen = []
    for _ in range(8):
        ref, gpu_idx = strategy.select_worker(candidates)
        seen.append((ref.address, gpu_idx[0] if gpu_idx else None))
    # Expect each worker 4 replicas, each gpu 2 replicas
    from collections import Counter

    worker_count = Counter([w for w, _ in seen])
    gpu_count = Counter([(w, g) for w, g in seen])
    assert worker_count[w1.address] == 4
    assert worker_count[w2.address] == 4
    assert gpu_count[(w1.address, 0)] == 2
    assert gpu_count[(w1.address, 1)] == 2
    assert gpu_count[(w2.address, 0)] == 2
    assert gpu_count[(w2.address, 1)] == 2


def test_cpu_fallback_no_gpu_alloc():
    random.seed(0)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    w1 = DummyRef("w1:1000")
    w2 = DummyRef("w2:1000")
    # Simulate no GPU allocation info (e.g., CPU-only workers)
    candidates = [
        {"ref": w1, "count": 2, "alloc": None},
        {"ref": w2, "count": 1, "alloc": None},
    ]
    ref, gpu_idx = strategy.select_worker(candidates)
    assert ref is w2  # choose least-loaded worker
    assert gpu_idx is None  # let worker decide (CPU path)


def test_idle_first_multi_gpu_single_worker():
    random.seed(0)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    worker = DummyRef("w1:1000")
    candidates = [
        {
            "ref": worker,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {},
                "user_specified": {},
            },
        }
    ]
    ref, gpu_idx = strategy.select_worker(candidates, n_gpu=2)
    assert ref is worker
    assert set(gpu_idx) == {0, 1}


def test_idle_first_multi_gpu_two_workers():
    random.seed(0)
    strategy = IdleFirstLaunchStrategy(worker_status={})
    w1 = DummyRef("w1:1000")
    w2 = DummyRef("w2:1000")
    candidates = [
        {
            "ref": w1,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {0: ["m0"], 1: ["m1"]},
                "user_specified": {},
            },
        },
        {
            "ref": w2,
            "count": 0,
            "alloc": {
                "total": [0, 1],
                "models": {},
                "user_specified": {},
            },
        },
    ]
    ref, gpu_idx = strategy.select_worker(candidates, n_gpu=2)
    assert ref is w2


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["idlefirst", "load-first"])
async def test_initial_launch_skips_worker_with_exclusive_gpu_group(
    monkeypatch, strategy
):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", strategy
    )
    reserved = DummyWorkerRef("w0:1000", model_count=1, launched=[])
    reserved.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0, 1],
            "models": {0: ["owner"], 1: ["owner"]},
            "exclusive": [0, 1],
            "allow_multi_replica_per_gpu": True,
        }
    )
    available = DummyWorkerRef("w1:1000", model_count=4, launched=[])
    available.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0, 1],
            "models": {0: ["m1", "m2"], 1: ["m3", "m4"]},
            "allow_multi_replica_per_gpu": True,
        }
    )
    supervisor = DummySupervisor({w.address: w for w in (reserved, available)})
    await supervisor.launch_builtin_model(
        model_uid="demo-model",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        n_gpu=2,
        wait_ready=True,
    )
    assert not reserved.launch_kwargs
    assert available.launch_kwargs[0]["gpu_idx"] == (
        [0, 1] if strategy == "idlefirst" else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["idlefirst", "load-first"])
@pytest.mark.parametrize("device", ["cpu", "CPU:0"])
async def test_initial_launch_explicit_cpu_device_skips_gpu_placement(
    monkeypatch, strategy, device
):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", strategy
    )
    worker = DummyWorkerRef("w0:1000", model_count=1, launched=[])
    worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {0: ["existing"]},
            "exclusive": [],
            "allow_multi_replica_per_gpu": False,
        }
    )
    supervisor = DummySupervisor({worker.address: worker})
    await supervisor.launch_builtin_model(
        model_uid="demo-cpu",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="embedding",
        model_engine="sentence_transformers",
        device=device,
        n_gpu="auto",
    )

    assert len(worker.launch_kwargs) == 1
    assert worker.launch_kwargs[0]["device"] == device
    assert worker.launch_kwargs[0]["gpu_idx"] is None
    worker.get_gpu_allocation_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["idlefirst", "load-first"])
async def test_initial_launch_skips_worker_without_gpu_capacity(monkeypatch, strategy):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", strategy
    )
    full_worker = DummyWorkerRef("w0:1000", model_count=0, launched=[])
    full_worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {0: ["existing"]},
            "user_specified": {},
            "allow_multi_replica_per_gpu": False,
        }
    )
    available_worker = DummyWorkerRef("w1:1000", model_count=5, launched=[])
    available_worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {0: ["a", "b"]},
            "user_specified": {},
            "allow_multi_replica_per_gpu": True,
        }
    )
    supervisor = DummySupervisor(
        {full_worker.address: full_worker, available_worker.address: available_worker}
    )
    await supervisor.launch_builtin_model(
        model_uid="demo-1gpu",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        n_gpu=1,
        wait_ready=True,
    )
    assert not full_worker.launch_kwargs
    assert available_worker.launch_kwargs[0]["gpu_idx"] == (
        [0] if strategy == "idlefirst" else None
    )

    small_worker = DummyWorkerRef("w2:1000", model_count=0, launched=[])
    small_worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {},
            "user_specified": {},
            "allow_multi_replica_per_gpu": True,
        }
    )
    big_worker = DummyWorkerRef("w3:1000", model_count=3, launched=[])
    big_worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0, 1],
            "models": {0: ["m0"], 1: ["m1", "m2"]},
            "user_specified": {},
            "allow_multi_replica_per_gpu": True,
        }
    )
    supervisor2 = DummySupervisor(
        {small_worker.address: small_worker, big_worker.address: big_worker}
    )
    await supervisor2.launch_builtin_model(
        model_uid="demo-2gpu",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        n_gpu=2,
        wait_ready=True,
    )
    assert not small_worker.launch_kwargs
    assert big_worker.launch_kwargs[0]["gpu_idx"] == (
        [0, 1] if strategy == "idlefirst" else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["idlefirst", "load-first"])
async def test_initial_launch_multi_replica_respects_non_shared_gpu_capacity(
    monkeypatch, strategy
):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", strategy
    )
    w0 = DummyWorkerRef("w0:1000", model_count=1, launched=[])
    w0.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0, 1],
            "models": {0: ["existing"]},
            "user_specified": {},
            "allow_multi_replica_per_gpu": False,
        }
    )
    w1 = DummyWorkerRef("w1:1000", model_count=3, launched=[])
    w1.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0, 1],
            "models": {0: ["a", "b"], 1: ["c"]},
            "user_specified": {},
            "allow_multi_replica_per_gpu": True,
        }
    )
    supervisor = DummySupervisor({w0.address: w0, w1.address: w1})
    await supervisor.launch_builtin_model(
        model_uid="demo-spread",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        replica=2,
        n_gpu=1,
        wait_ready=True,
    )
    assert len(w0.launch_kwargs) == 1
    assert len(w1.launch_kwargs) == 1
    if strategy == "idlefirst":
        assert w0.launch_kwargs[0]["gpu_idx"] == [1]

    w2 = DummyWorkerRef("w2:1000", model_count=0, launched=[])
    w2.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {},
            "user_specified": {},
            "allow_multi_replica_per_gpu": False,
        }
    )
    w3 = DummyWorkerRef("w3:1000", model_count=0, launched=[])
    w3.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {},
            "user_specified": {},
            "allow_multi_replica_per_gpu": False,
        }
    )
    supervisor2 = DummySupervisor({w2.address: w2, w3.address: w3})
    with pytest.raises(RuntimeError, match=r"No worker has capacity for 1 GPU\(s\)"):
        await supervisor2.launch_builtin_model(
            model_uid="demo-too-many",
            model_name="demo",
            model_size_in_billions=None,
            model_format="pytorch",
            quantization=None,
            model_type="LLM",
            model_engine="vLLM",
            replica=3,
            n_gpu=1,
            wait_ready=True,
        )
    assert not w2.launch_kwargs
    assert not w3.launch_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["idlefirst", "load-first"])
async def test_initial_launch_rejects_when_no_worker_has_requested_gpu_count(
    monkeypatch, strategy
):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", strategy
    )
    w0 = DummyWorkerRef("w0:1000", model_count=0, launched=[])
    w0.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {},
            "user_specified": {},
            "allow_multi_replica_per_gpu": True,
        }
    )
    w1 = DummyWorkerRef("w1:1000", model_count=0, launched=[])
    w1.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {},
            "user_specified": {},
            "allow_multi_replica_per_gpu": True,
        }
    )
    supervisor = DummySupervisor({w0.address: w0, w1.address: w1})
    with pytest.raises(RuntimeError, match=r"No worker has capacity for 2 GPU\(s\)"):
        await supervisor.launch_builtin_model(
            model_uid="demo-oversized",
            model_name="demo",
            model_size_in_billions=None,
            model_format="pytorch",
            quantization=None,
            model_type="LLM",
            model_engine="vLLM",
            n_gpu=2,
            wait_ready=True,
        )
    assert not w0.launch_kwargs
    assert not w1.launch_kwargs


@pytest.mark.asyncio
async def test_initial_launch_allows_cpu_only_workers_with_auto_n_gpu():
    cpu_worker = DummyWorkerRef("w0:1000", model_count=0, launched=[])
    cpu_worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [],
            "models": {},
            "user_specified": {},
            "allow_multi_replica_per_gpu": False,
        }
    )
    supervisor = DummySupervisor({cpu_worker.address: cpu_worker})
    await supervisor.launch_builtin_model(
        model_uid="demo-cpu-auto",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_type="LLM",
        model_engine="vLLM",
        n_gpu="auto",
        wait_ready=True,
    )
    assert len(cpu_worker.launch_kwargs) == 1

    with pytest.raises(RuntimeError, match=r"No worker has capacity for 1 GPU\(s\)"):
        await supervisor.launch_builtin_model(
            model_uid="demo-cpu-explicit",
            model_name="demo",
            model_size_in_billions=None,
            model_format="pytorch",
            quantization=None,
            model_type="LLM",
            model_engine="vLLM",
            n_gpu=1,
            wait_ready=True,
        )
    assert len(cpu_worker.launch_kwargs) == 1


@pytest.mark.asyncio
async def test_distributed_launch_avoids_same_worker_for_shards():
    launched = []
    worker1 = DummyWorkerRef("w1:1000", model_count=1, launched=launched)
    worker2 = DummyWorkerRef("w2:1000", model_count=0, launched=launched)
    supervisor = DummySupervisor({"w1:1000": worker1, "w2:1000": worker2})

    # One model already runs on worker1 (n_gpu=1). Launch a new model with n_worker=2.
    await supervisor._launch_builtin_sharded_model(
        model_uid="demo-model",
        model_name="demo",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="LLM",
        n_gpu=1,
        n_worker=2,
        worker_ip=["w1:1000", "w2:1000"],
        wait_ready=True,
    )

    assert set(launched) == {"w1:1000", "w2:1000"}
    assert len(launched) == 2


@pytest.mark.asyncio
async def test_distributed_launch_normalizes_string_n_worker():
    launched = []
    worker1 = DummyWorkerRef("w1:1000", model_count=1, launched=launched)
    worker2 = DummyWorkerRef("w2:1000", model_count=0, launched=launched)
    supervisor = DummySupervisor({"w1:1000": worker1, "w2:1000": worker2})

    await supervisor.launch_builtin_model(
        model_uid="demo-model",
        model_name="demo",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="LLM",
        n_gpu=1,
        n_worker="2",
        worker_ip=["w1:1000", "w2:1000"],
        wait_ready=True,
    )

    assert set(launched) == {"w1:1000", "w2:1000"}
    assert {
        call["n_worker"]
        for worker in (worker1, worker2)
        for call in worker.launch_kwargs
    } == {2}


@pytest.mark.asyncio
async def test_download_hub_resolved_from_selected_workers_before_fanout(monkeypatch):
    monkeypatch.setenv("XINFERENCE_MODEL_SRC", "huggingface")
    launched = []
    worker1 = DummyWorkerRef("w1:1000", 1, launched, resolved_download_hub="modelscope")
    worker2 = DummyWorkerRef("w2:1000", 0, launched, resolved_download_hub="modelscope")
    supervisor = DummySupervisor({"w1:1000": worker1, "w2:1000": worker2})

    await supervisor.launch_builtin_model(
        model_uid="demo-model",
        model_name="demo",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="LLM",
        n_gpu=1,
        n_worker=2,
        worker_ip=["w1:1000", "w2:1000"],
        wait_ready=True,
    )

    assert worker1.resolve_calls == [(None, None)]
    assert worker2.resolve_calls == [(None, None)]
    assert [
        call["download_hub"]
        for worker in (worker1, worker2)
        for call in worker.launch_kwargs
    ] == ["modelscope", "modelscope"]


@pytest.mark.asyncio
async def test_distributed_launch_rejects_worker_hub_disagreement_before_fanout():
    launched = []
    worker1 = DummyWorkerRef(
        "w1:1000", 1, launched, resolved_download_hub="huggingface"
    )
    worker2 = DummyWorkerRef("w2:1000", 0, launched, resolved_download_hub="modelscope")
    supervisor = DummySupervisor({"w1:1000": worker1, "w2:1000": worker2})

    with pytest.raises(
        ValueError, match="Selected workers resolved different download hubs"
    ):
        await supervisor.launch_builtin_model(
            model_uid="demo-model",
            model_name="demo",
            model_size_in_billions=None,
            model_format=None,
            quantization=None,
            model_engine=None,
            model_type="LLM",
            n_gpu=1,
            n_worker=2,
            worker_ip=["w1:1000", "w2:1000"],
            download_hub="auto",
            wait_ready=True,
        )

    assert launched == []


@pytest.mark.asyncio
async def test_replica_launch_rejects_worker_hub_disagreement_before_fanout():
    launched = []
    worker1 = DummyWorkerRef(
        "w1:1000", 0, launched, resolved_download_hub="huggingface"
    )
    worker2 = DummyWorkerRef("w2:1000", 0, launched, resolved_download_hub="modelscope")
    supervisor = DummySupervisor({"w1:1000": worker1, "w2:1000": worker2})

    with pytest.raises(
        ValueError, match="Selected workers resolved different download hubs"
    ):
        await supervisor.launch_builtin_model(
            model_uid="demo-model",
            model_name="demo",
            model_size_in_billions=None,
            model_format=None,
            quantization=None,
            model_engine=None,
            model_type="LLM",
            replica=2,
            n_gpu=None,
            wait_ready=True,
        )

    assert launched == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "worker_ip",
    ["w1,w2", ["w1,w2"]],
)
async def test_distributed_launch_resolves_comma_separated_worker_ips(worker_ip):
    launched = []
    worker1 = DummyWorkerRef("w1:1000", model_count=1, launched=launched)
    worker2 = DummyWorkerRef("w2:1000", model_count=0, launched=launched)
    supervisor = DummySupervisor({"w1:1000": worker1, "w2:1000": worker2})

    await supervisor._launch_builtin_sharded_model(
        model_uid="demo-model",
        model_name="demo",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        model_type="LLM",
        n_gpu=1,
        n_worker=2,
        worker_ip=worker_ip,
        wait_ready=True,
    )

    assert set(launched) == {"w1:1000", "w2:1000"}
    assert len(launched) == 2


@pytest.mark.asyncio
async def test_distributed_launch_deduplicates_worker_ips():
    launched = []
    worker = DummyWorkerRef("w1:1000", model_count=0, launched=launched)
    supervisor = DummySupervisor({"w1:1000": worker})

    with pytest.raises(
        ValueError,
        match="n_worker cannot be larger than the number of available workers",
    ):
        await supervisor._launch_builtin_sharded_model(
            model_uid="demo-model",
            model_name="demo",
            model_size_in_billions=None,
            model_format=None,
            quantization=None,
            model_engine=None,
            model_type="LLM",
            n_gpu=1,
            n_worker=2,
            worker_ip=["w1,w1:1000"],
            wait_ready=True,
        )

    assert launched == []


@pytest.mark.asyncio
async def test_terminate_model_replica_updates_active_replica_set():
    from xinference.core.supervisor import ReplicaInfo, SupervisorActor

    class DummyReplicaWorkerRef:
        def __init__(self, address: str):
            self.address = address
            self.terminated: list[str] = []

        async def terminate_model(self, model_uid: str):
            self.terminated.append(model_uid)

    class DummySupervisor(ModelReloadMixin):
        terminate_model_replica = SupervisorActor.terminate_model_replica
        _terminate_model_replica = SupervisorActor._terminate_model_replica
        _finalize_replica_termination = SupervisorActor._finalize_replica_termination
        _get_model_replica_lock = SupervisorActor._get_model_replica_lock
        _refresh_replica_scheduler = staticmethod(
            SupervisorActor._refresh_replica_scheduler
        )
        _clear_unexpected_down_replicas = (
            SupervisorActor._clear_unexpected_down_replicas
        )
        _clear_replica_model_gpu_memory = (
            SupervisorActor._clear_replica_model_gpu_memory
        )

        def __init__(self):
            self._model_reload_tasks = {}
            self._model_replica_locks = {}
            self._model_uid_to_replica_info = {
                "demo-model": ReplicaInfo(
                    replica=3,
                    scheduler=itertools.cycle([0, 1, 2]),
                    active_replica_ids=[0, 1, 2],
                )
            }
            self._replica_model_uid_to_worker = {
                build_replica_model_uid(
                    "demo-model", replica_id
                ): DummyReplicaWorkerRef(f"w{replica_id}:1000")
                for replica_id in range(3)
            }
            self._replica_model_uid_to_worker_shards = {}
            self._status_guard_ref = DummyStatusGuard()
            self._status_guard_ref.replica_counts["demo-model"] = 3
            self._pd_model_mapping = {}
            self._collective_manager_mapping = {}
            self._block_tracker_mapping = {}
            self._unexpected_down_replicas = {}
            self._worker_model_gpu_memory = {
                "worker:1000": {
                    build_replica_model_uid("demo-model", replica_id): {
                        replica_id: (replica_id + 1) * 100
                    }
                    for replica_id in range(3)
                }
            }
            self._worker_model_gpu_memory_update_time = {"worker:1000": 0.0}

        def _invalidate_list_models_debounce_cache(self):
            pass

    supervisor = DummySupervisor()
    remaining = await supervisor.terminate_model_replica("demo-model", 1)

    assert remaining == 2
    assert supervisor._model_uid_to_replica_info["demo-model"].replica == 2
    assert supervisor._model_uid_to_replica_info["demo-model"].active_replica_ids == [
        0,
        2,
    ]
    assert (
        build_replica_model_uid("demo-model", 1)
        not in supervisor._replica_model_uid_to_worker
    )
    assert next(supervisor._model_uid_to_replica_info["demo-model"].scheduler) == 0
    assert next(supervisor._model_uid_to_replica_info["demo-model"].scheduler) == 2
    cached_gpu_memory = supervisor._worker_model_gpu_memory["worker:1000"]
    assert build_replica_model_uid("demo-model", 0) in cached_gpu_memory
    assert build_replica_model_uid("demo-model", 1) not in cached_gpu_memory
    assert build_replica_model_uid("demo-model", 2) in cached_gpu_memory
    assert "worker:1000" in supervisor._worker_model_gpu_memory_update_time
    assert supervisor._status_guard_ref.updates[-1] == (
        "demo-model",
        {"replica": 2, "status": "READY"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
@pytest.mark.parametrize("replica,n_worker", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.parametrize("local", [False, True])
async def test_auto_weight_cache_respects_launch_topology(
    engine, replica, n_worker, local
):
    workers = [
        DummyWorkerRef(f"w{i}:1000", model_count=0, launched=[]) for i in range(2)
    ]
    supervisor = DummySupervisor({w.address: w for w in workers})
    supervisor.is_local_deployment = lambda: local
    await supervisor.launch_builtin_model(
        model_uid="demo-model",
        model_name="demo",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        model_engine=engine,
        model_type="LLM",
        n_gpu=1,
        replica=replica,
        n_worker=n_worker,
        wait_ready=True,
        worker_ip=[w.address for w in workers],
    )
    launches = [call for worker in workers for call in worker.launch_kwargs]
    assert launches
    expected = None if local or n_worker == 1 else False
    assert all(call.get("enable_weight_cache") is expected for call in launches)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["embedding", "rerank"])
@pytest.mark.parametrize("cache_kwargs", [{}, {"enable_weight_cache": None}])
async def test_auto_cache_option_is_not_forwarded_to_non_llm(model_type, cache_kwargs):
    worker = DummyWorkerRef("worker:9978", model_count=0, launched=[])
    supervisor = DummySupervisor({worker.address: worker})
    await supervisor.launch_builtin_model(
        model_uid="demo-model",
        model_name="demo",
        model_type=model_type,
        model_engine="vLLM",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        n_gpu=1,
        **cache_kwargs,
    )
    assert len(worker.launch_kwargs) == 1
    assert "enable_weight_cache" not in worker.launch_kwargs[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [True, False, None])
async def test_multiple_replicas_preserve_explicit_cache_policy(policy):
    worker = DummyWorkerRef("worker:9978", model_count=0, launched=[])
    supervisor = DummySupervisor({worker.address: worker})
    await supervisor.launch_builtin_model(
        model_uid="demo-model",
        model_name="demo",
        model_type="LLM",
        model_engine="vLLM",
        model_size_in_billions=None,
        model_format="pytorch",
        quantization=None,
        n_gpu=1,
        replica=2,
        enable_weight_cache=policy,
    )
    assert len(worker.launch_kwargs) == 2
    assert all(args["enable_weight_cache"] is policy for args in worker.launch_kwargs)
