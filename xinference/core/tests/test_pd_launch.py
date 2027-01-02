# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from ..model import ModelNotReadyError
from ..replica_config import DeviceConfig, ReplicaConfig
from ..supervisor import SupervisorActor


@pytest.fixture
async def launch_runtime(monkeypatch):
    supervisor = SupervisorActor()
    supervisor.address = "supervisor:9999"
    supervisor._status_guard_ref = AsyncMock()
    supervisor._block_tracker_mapping = {}
    supervisor._collective_manager_mapping = {}
    workers = []
    for i in range(2):
        worker = MagicMock(address=f"worker-{i}:1234")
        worker.launch_rank0_model = AsyncMock(return_value=("worker-0:4321", 9876))
        worker.launch_builtin_model = AsyncMock(return_value=f"worker-{i}:5678")
        worker.wait_for_load = AsyncMock()
        worker.start_transfer_for_vllm = AsyncMock()
        worker.get_model = AsyncMock(return_value=MagicMock())
        worker.terminate_model = AsyncMock()
        workers.append(worker)
    supervisor._worker_address_to_worker = {w.address: w for w in workers}
    supervisor._resolve_replica_config = AsyncMock(
        return_value=([(w, [0], 1) for w in workers], {0: "p", 1: "d"})
    )
    supervisor._resolve_download_hub_from_workers = AsyncMock(
        return_value="huggingface"
    )
    actors = {}

    async def create_actor(cls, *args, **kwargs):
        ref = AsyncMock(address=kwargs["address"], uid=kwargs["uid"])
        ref.constructor_kwargs = kwargs
        ref.constructor_args = args
        if cls.__name__ in ("XavierHistoryCacheActor", "XavierHistoryProxy"):
            ref.uid = kwargs["uid"].encode()
        actors[cls.__name__] = ref
        return ref

    monkeypatch.setattr("xinference.core.supervisor.xo.create_actor", create_actor)
    destroy = AsyncMock()
    monkeypatch.setattr("xinference.core.supervisor.xo.destroy_actor", destroy)
    return supervisor, workers, actors, destroy


def launch_kwargs():
    return dict(
        model_uid="pd",
        model_name="test",
        model_size_in_billions=1,
        model_format="pytorch",
        quantization=None,
        model_engine="vLLM",
        model_type="LLM",
        replica=2,
        replica_config=[
            ReplicaConfig(
                role=role, devices=[DeviceConfig(worker_ip=f"worker-{i}:1234")]
            )
            for i, role in enumerate(["prefill", "decode"])
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["terminate", "rollback", "dead_replica", "dead_worker"]
)
@pytest.mark.parametrize("timeout", [False, True])
async def test_failed_service_notification_does_not_abort_cleanup(
    launch_runtime, operation, timeout, caplog
):
    from types import SimpleNamespace

    from ..supervisor_control import SupervisorControl
    from .test_control_session import session
    from .test_supervisor_control import short_provider_deadline

    supervisor, workers, _, _ = launch_runtime
    if operation != "rollback":
        await supervisor.launch_builtin_model(**launch_kwargs())
    else:
        workers[1].wait_for_load.side_effect = RuntimeError("original launch failed")

    async def notify(uid):
        if timeout:
            await asyncio.Event().wait()
        raise RuntimeError("provider failure")

    authority = SimpleNamespace(
        session=session(), validate=AsyncMock(), model_services_changed=notify
    )
    control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    supervisor._controller_control = control
    short_provider_deadline(control)
    if operation == "rollback":
        with pytest.raises(RuntimeError, match="original launch failed"):
            await supervisor.launch_builtin_model(**launch_kwargs())
        expected = "ERROR"
    elif operation == "terminate":
        await supervisor.terminate_model("pd", suppress_exception=True)
        expected = None
    elif operation == "dead_replica":
        await supervisor.mark_replica_dead("pd-rep0")
        await supervisor.mark_replica_dead("pd-rep1")
        expected = "TERMINATED"
    else:
        for worker in workers:
            await supervisor.remove_worker(worker.address)
            assert worker.address not in supervisor._worker_address_to_worker
        expected = "TERMINATED"
    assert not supervisor._model_uid_to_replica_info
    if expected is not None:
        assert any(
            call.args[1].get("status") == expected
            for call in supervisor._status_guard_ref.update_instance_info.await_args_list
        )
    assert "Failed to report model service cleanup" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uid,collision", [("chosen", False), (None, False), (None, True)]
)
async def test_service_placement_receives_final_model_uid(
    launch_runtime, uid, collision
):
    from types import SimpleNamespace

    from ..supervisor_control import SupervisorControl
    from .test_control_session import session

    supervisor, workers, _, _ = launch_runtime
    selected = []

    async def choose(model_uid):
        assert isinstance(model_uid, str) and model_uid
        selected.append(model_uid)
        return workers[0].address

    authority = SimpleNamespace(
        session=session(), validate=AsyncMock(), model_service_address=choose
    )
    control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    supervisor._controller_control = control
    for worker in workers:
        worker.get_model_count = AsyncMock(return_value=0)
        worker.get_gpu_allocation_status = AsyncMock(return_value={})
    if collision:
        supervisor._model_uid_to_replica_info["test"] = object()
    kwargs = launch_kwargs()
    kwargs.pop("replica_config")
    kwargs.update(model_uid=uid, replica=1)
    result = await supervisor.launch_builtin_model(**kwargs)
    if uid is not None:
        assert result == uid
    elif collision:
        assert result.startswith("test-")
    else:
        assert result == "test"
    assert selected == [result]
    launches = [
        worker.launch_builtin_model.await_args.kwargs
        for worker in workers
        if worker.launch_builtin_model.await_count
    ]
    assert len(launches) == 1
    assert launches[0]["model_uid"] == result + "-rep0"


@pytest.mark.asyncio
async def test_concurrent_automatic_uids_are_reserved_before_service_placement(
    launch_runtime,
):
    from types import SimpleNamespace

    from ..supervisor_control import SupervisorControl
    from .test_control_session import session

    supervisor, workers, _, _ = launch_runtime
    entered, release = asyncio.Event(), asyncio.Event()
    selected = []

    async def choose(uid):
        selected.append(uid)
        if len(selected) == 2:
            entered.set()
        await release.wait()
        return workers[0].address

    authority = SimpleNamespace(
        session=session(), validate=AsyncMock(), model_service_address=choose
    )
    control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    supervisor._controller_control = control
    for worker in workers:
        worker.get_model_count = AsyncMock(return_value=0)
        worker.get_gpu_allocation_status = AsyncMock(return_value={})
    kwargs = launch_kwargs()
    kwargs.update(model_uid=None, replica=1, replica_config=None)
    tasks = [
        asyncio.create_task(supervisor.launch_builtin_model(**kwargs)) for _ in range(2)
    ]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert len(set(selected)) == 2
        release.set()
        results = await asyncio.gather(*tasks)
        assert set(results) == set(selected)
        launched = {
            call.kwargs["model_uid"]
            for worker in workers
            for call in worker.launch_builtin_model.await_args_list
        }
        assert launched == {uid + "-rep0" for uid in results}
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "invalid", "cancel", "preflight"])
async def test_service_placement_failure_releases_uid(launch_runtime, failure):
    from types import SimpleNamespace

    from ..control_session import ControlSessionRejected
    from ..supervisor_control import SupervisorControl
    from .test_control_session import session

    supervisor, workers, actors, _ = launch_runtime
    entered = asyncio.Event()

    async def choose(uid):
        entered.set()
        if failure == "cancel":
            await asyncio.Event().wait()
        if failure == "exception":
            raise RuntimeError("placement failed")
        return None

    authority = SimpleNamespace(
        session=session(), validate=AsyncMock(), model_service_address=choose
    )
    control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    supervisor._controller_control = control
    kwargs = launch_kwargs()
    kwargs.update(model_uid=None, replica=1, replica_config=None)
    if failure == "preflight":
        kwargs["request_limits"] = -1
    task = asyncio.create_task(supervisor.launch_builtin_model(**kwargs))
    try:
        if failure == "cancel":
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
        error = {
            "exception": ControlSessionRejected,
            "cancel": asyncio.CancelledError,
        }.get(failure, ValueError)
        with pytest.raises(error):
            await task
        assert not supervisor._model_uid_to_replica_info
        assert not supervisor._initial_model_launches and not actors
        for worker in workers:
            worker.launch_builtin_model.assert_not_awaited()
        authority.model_service_address = AsyncMock(return_value=workers[0].address)
        for worker in workers:
            worker.get_model_count = AsyncMock(return_value=0)
            worker.get_gpu_allocation_status = AsyncMock(return_value={})
        kwargs.pop("request_limits", None)
        assert await supervisor.launch_builtin_model(**kwargs) == "test"
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_reserved_service_placement_updates_cache_config(launch_runtime):
    from types import SimpleNamespace

    from ..supervisor_control import SupervisorControl
    from .test_control_session import session

    supervisor, workers, actors, _ = launch_runtime
    authority = SimpleNamespace(
        session=session(),
        validate=AsyncMock(),
        model_service_address=AsyncMock(return_value=workers[1].address),
    )
    control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    supervisor._controller_control = control
    kwargs = launch_kwargs()
    kwargs.update(model_engine="MLX", model_format="mlx", quantization=None)
    await supervisor.launch_builtin_model(**kwargs)
    assert actors["XavierBytesCacheActor"].address == workers[1].address
    for worker in workers:
        assert (
            worker.launch_builtin_model.await_args.kwargs["_xavier_cache_config"][
                "address"
            ]
            == workers[1].address
        )


@pytest.mark.asyncio
async def test_invalid_uid_is_rejected_before_service_placement(launch_runtime):
    from types import SimpleNamespace

    from ..supervisor_control import SupervisorControl
    from .test_control_session import session

    supervisor, workers, actors, _ = launch_runtime
    authority = SimpleNamespace(
        session=session(),
        validate=AsyncMock(),
        model_service_address=AsyncMock(return_value=workers[0].address),
    )
    control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    supervisor._controller_control = control
    kwargs = launch_kwargs()
    kwargs["model_uid"] = "invalid-rep0"
    with pytest.raises(ValueError, match="model UID is invalid"):
        await supervisor.launch_builtin_model(**kwargs)
    authority.model_service_address.assert_not_awaited()
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("pd", [False, True])
@pytest.mark.parametrize("quantization", [None, "none", "fp16", "bf16"])
async def test_mlx_xavier_launch_and_cleanup(launch_runtime, pd, quantization):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(
        model_engine="MLX",
        model_format="mlx",
        quantization=quantization,
        xavier_cache_bytes=123456,
    )
    if not pd:
        kwargs["enable_xavier"] = True
        for replica in kwargs["replica_config"]:
            replica.role = "hybrid"
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == (
        {"XavierBytesCacheActor", "PDModelActor"} if pd else {"XavierBytesCacheActor"}
    )
    assert (
        actors["XavierBytesCacheActor"].constructor_kwargs["capacity_bytes"] == 123456
    )
    for role, worker in zip(("prefill", "decode"), workers):
        launch = worker.launch_builtin_model.call_args.kwargs
        config = {"address": supervisor.address, "uid": "xavier-cache-pd"}
        if pd:
            config["role"] = role
        assert launch["_xavier_cache_config"] == config
        assert launch["xavier_config"] is None
        assert "_nixl_config" not in launch
        worker.launch_rank0_model.assert_not_awaited()
        worker.start_transfer_for_vllm.assert_not_awaited()
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_cache_mapping and not supervisor._pd_model_mapping
    assert destroy.await_count == (2 if pd else 1)


@pytest.mark.asyncio
async def test_single_mlx_replica_uses_shared_xavier(launch_runtime):
    supervisor, workers, actors, _ = launch_runtime
    supervisor._resolve_replica_config.return_value = ([(workers[0], [0], 1)], {0: "p"})
    kwargs = launch_kwargs()
    kwargs.update(model_engine="MLX", model_format="mlx", enable_xavier=True, replica=1)
    kwargs["replica_config"] = kwargs["replica_config"][:1]
    kwargs["replica_config"][0].role = None
    await supervisor.launch_builtin_model(**kwargs)
    assert "XavierBytesCacheActor" in actors
    assert supervisor._xavier_cache_mapping
    assert "_xavier_cache_config" in workers[0].launch_builtin_model.call_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_mlx_pd_recovery_keeps_bytes_cache_and_registers_replacement(role):
    import xoscar as xo

    from ...model.llm.xavier.backends.bytes.storage import XavierBytesCacheActor
    from ...model.llm.xavier.tests.test_bytes_storage import contract
    from ..worker import WorkerActor

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        cache = await xo.create_actor(
            XavierBytesCacheActor, address=pool.external_address, uid="bytes-cache"
        )
        namespace = (await cache.configure(contract().to_dict()))["namespace"]
        worker = MagicMock(_control_fence=None)
        supervisor = AsyncMock()
        worker.get_supervisor_ref = AsyncMock(return_value=supervisor)
        worker.launch_builtin_model = AsyncMock(return_value="replacement:1234")
        worker.wait_for_load = AsyncMock()
        replacement = MagicMock()
        worker._model_uid_to_model = {"pd-rep0": replacement}
        config = dict(role=role, address=cache.address, uid=cache.uid)
        await WorkerActor.recover_model(
            worker, dict(model_uid="pd-rep0", _xavier_cache_config=config)
        )
        worker.launch_builtin_model.assert_awaited_once_with(
            model_uid="pd-rep0", _xavier_cache_config=config
        )
        worker.wait_for_load.assert_awaited_once_with("pd-rep0")
        supervisor.unregister_pd_replica.assert_awaited_once_with("pd", "pd-rep0")
        supervisor.register_pd_replica.assert_awaited_once_with(
            "pd", "pd-rep0", replacement
        )
        assert (await cache.get_stats())["namespace"] == namespace


@pytest.mark.asyncio
async def test_mlx_failed_launch_cleans_bytes_actor(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="MLX", model_format="mlx")
    workers[1].wait_for_load.side_effect = RuntimeError("bad model")
    with pytest.raises(RuntimeError, match="bad model"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not supervisor._xavier_cache_mapping
    assert not supervisor._model_uid_to_replica_info
    destroy.assert_awaited_once_with(actors["XavierBytesCacheActor"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"transfer_backend_type": "nixl"},
        {"model_format": "pytorch"},
        {"quantization": "4bit"},
        {"xavier_gpu_cache_bytes": 1024},
        {"xavier_cache_bytes": 0},
        {"xavier_cache_bytes": True},
    ],
)
async def test_mlx_invalid_launch_has_no_actors(launch_runtime, options):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="MLX", model_format="mlx")
    kwargs.update(options)
    with pytest.raises(ValueError):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["SGLang", "TRT-LLM"])
async def test_shared_cpu_xavier_avoids_vllm_collective(launch_runtime, engine):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine=engine, enable_xavier=True, xavier_cache_bytes=1024)
    for replica in kwargs["replica_config"]:
        replica.role = None
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierCacheActor"}
    for worker in workers:
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["xavier_config"] is None
        assert launch["_xavier_cache_config"] == {
            "address": supervisor.address,
            "uid": "xavier-cache-pd",
            # SGLang splits its HiCache host share among replicas.
            **({"replicas": 2} if engine == "SGLang" else {}),
        }
        worker.start_transfer_for_vllm.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_cache_mapping
    destroy.assert_awaited_once_with(actors["XavierCacheActor"])


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["xavier", "nixl"])
@pytest.mark.parametrize("budget", [None, 0])
async def test_trt_pd_launch_uses_selected_transport(launch_runtime, backend, budget):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["model_engine"] = "TRT-LLM"
    kwargs["transfer_backend_type"] = backend
    if backend == "xavier":
        kwargs["xavier_gpu_cache_bytes"] = budget
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == (
        {"PDModelActor", "XavierPDDirectory"}
        if backend == "xavier"
        else {"PDModelActor"}
    )
    for rank, (role, worker) in enumerate(zip(("prefill", "decode"), workers), 1):
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["xavier_config"] is None
        if backend == "xavier":
            assert launch["_xavier_cache_config"] == dict(
                address=supervisor.address,
                uid="xavier-cache-pd",
                role=role,
                rank=rank,
                host=f"worker-{rank-1}",
            )
            assert "_nixl_config" not in launch
        else:
            assert launch["_nixl_config"] == {"role": role}
            assert "_xavier_cache_config" not in launch
        worker.launch_rank0_model.assert_not_awaited()
        worker.start_transfer_for_vllm.assert_not_awaited()
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_cache_mapping and not supervisor._pd_model_mapping
    assert destroy.await_count == len(actors)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"quantization": "4bit"},
        {"model_format": "ggufv2"},
        {"transfer_backend_type": "nixl", "enable_xavier": True},
        {"xavier_cache_bytes": 1024},
        {"xavier_gpu_cache_bytes": 1024},
    ],
)
async def test_trt_pd_invalid_launch_has_no_side_effects(launch_runtime, options):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="TRT-LLM", **options)
    with pytest.raises(ValueError):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_format,quantization",
    [("pytorch", None), ("fp8", "fp8"), ("ggufv2", "4bit"), ("mlx", "4bit")],
)
async def test_single_sglang_replica_uses_shared_xavier(
    launch_runtime, model_format, quantization
):
    supervisor, workers, actors, _ = launch_runtime
    supervisor._resolve_replica_config.return_value = ([(workers[0], [0], 1)], {0: "p"})
    kwargs = launch_kwargs()
    kwargs.update(
        model_engine="SGLang",
        enable_xavier=True,
        replica=1,
        model_format=model_format,
        quantization=quantization,
    )
    kwargs["replica_config"] = kwargs["replica_config"][:1]
    kwargs["replica_config"][0].role = None
    if model_format in ("ggufv2", "mlx"):
        # Quantized CUDA checkpoints share SGLang's own host pools; formats
        # SGLang cannot serve are rejected before any actor is created.
        with pytest.raises(ValueError, match="FP8, FP4, GPTQ"):
            await supervisor.launch_builtin_model(**kwargs)
        assert not actors
        return
    await supervisor.launch_builtin_model(**kwargs)
    assert "XavierCacheActor" in actors
    launch = workers[0].launch_builtin_model.call_args.kwargs
    assert "_xavier_cache_config" in launch
    assert launch["xavier_config"] is None
    workers[1].launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["2001:db8::1", "::1"])
async def test_sglang_ipv6_host_survives_supervisor_engine_and_gpu_pool(
    launch_runtime, monkeypatch, host
):
    import importlib.metadata
    import importlib.util

    from ...model.llm.xavier.transport import get_transport_host, gpu_pool_options

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.11.1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    supervisor, workers, _, _ = launch_runtime
    workers[0].address = f"tcp://[{host}]:1234"
    supervisor._worker_address_to_worker = {w.address: w for w in workers}
    kwargs = launch_kwargs()
    kwargs.update(model_engine="SGLang")
    kwargs["replica_config"][0].devices[0].worker_ip = workers[0].address
    await supervisor.launch_builtin_model(**kwargs)
    config = workers[0].launch_builtin_model.call_args.kwargs["_xavier_cache_config"]
    assert config["host"] == host
    engine_host = get_transport_host(config["host"])
    assert engine_host == host
    assert gpu_pool_options(engine_host, {}) == {
        "external_address": f"nixl://[{host}]:0"
    }


@pytest.mark.asyncio
async def test_sglang_xavier_failed_launch_cleans_cache_actor(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="SGLang", enable_xavier=True)
    for replica in kwargs["replica_config"]:
        replica.role = None
    workers[1].wait_for_load.side_effect = RuntimeError("bad model")
    with pytest.raises(RuntimeError, match="bad model"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not supervisor._xavier_cache_mapping
    destroy.assert_awaited_once_with(actors["XavierCacheActor"])


@pytest.mark.asyncio
async def test_sglang_pd_routes_roles_and_cleans_cache(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["model_engine"] = "SGLang"
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierPDDirectory", "PDModelActor"}
    for rank, (role, worker) in enumerate(zip(("prefill", "decode"), workers), 1):
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["_xavier_cache_config"]["role"] == role
        assert launch["_xavier_cache_config"]["rank"] == rank
        assert launch["_xavier_cache_config"]["host"] == f"worker-{rank - 1}"
        assert launch["xavier_config"] is None
        worker.launch_rank0_model.assert_not_awaited()
    assert await supervisor.get_model("pd") is actors["PDModelActor"]
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_cache_mapping
    assert not supervisor._pd_model_mapping
    assert destroy.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["xavier_cache_bytes", "xavier_gpu_cache_bytes"])
async def test_sglang_gpu_pd_rejects_cpu_cache_and_retained_history(
    launch_runtime, option
):
    supervisor, _, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="SGLang", **{option: 1024})
    with pytest.raises(ValueError):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors


@pytest.mark.asyncio
async def test_sglang_native_nixl_launch_uses_same_pd_route(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="SGLang", transfer_backend_type="nixl")
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"PDModelActor"}
    assert actors["PDModelActor"].constructor_kwargs["model_engine"] == "SGLang"
    for index, (role, worker) in enumerate(zip(("prefill", "decode"), workers)):
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["_nixl_config"] == {"role": role, "host": f"worker-{index}"}
        assert "_xavier_cache_config" not in launch
        assert launch["xavier_config"] is None
        worker.launch_rank0_model.assert_not_awaited()
    await supervisor.terminate_model("pd")
    destroy.assert_awaited_once_with(actors["PDModelActor"])


@pytest.mark.asyncio
async def test_pd_launch_routes_and_terminates(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    assert await supervisor.launch_builtin_model(**launch_kwargs()) == "pd"
    assert await supervisor.get_model("pd") is actors["PDModelActor"]
    assert actors["PDModelActor"].constructor_kwargs["transport_backend"] == "xavier"
    for i, worker in enumerate(workers):
        config = worker.launch_builtin_model.call_args.kwargs["xavier_config"]
        assert config["rank"] == i + 1
        assert config["world_size"] == 3
        assert config["role"] == ["prefill", "decode"][i]
        assert config["store_address"] == "worker-0"
        assert config["store_port"] == 9876
        assert worker.start_transfer_for_vllm.await_count == (2 if i == 0 else 1)
    actors["PDModelActor"].add_prefill_actor.assert_awaited_once_with(
        "pd-rep0", workers[0].get_model.return_value, model_engine="vLLM"
    )
    actors["PDModelActor"].add_decode_actor.assert_awaited_once_with(
        "pd-rep1", workers[1].get_model.return_value
    )
    await supervisor.terminate_model("pd")
    assert not supervisor._pd_model_mapping
    assert not supervisor._pd_roles
    assert not supervisor._block_tracker_mapping
    assert not supervisor._collective_manager_mapping
    assert not supervisor._replica_model_uid_to_worker
    assert destroy.await_count == 3


@pytest.mark.asyncio
async def test_pd_launch_keeps_ipv6_store_address(launch_runtime):
    supervisor, workers, _, _ = launch_runtime
    workers[0].launch_rank0_model.return_value = ("[fd00::1]:4321", 9876)
    await supervisor.launch_builtin_model(**launch_kwargs())
    for worker in workers:
        config = worker.launch_builtin_model.call_args.kwargs["xavier_config"]
        assert config["store_address"] == "fd00::1"
        assert config["store_port"] == 9876


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["load", "transfer", "register"])
async def test_failed_launch_rolls_back(launch_runtime, stage):
    supervisor, workers, actors, destroy = launch_runtime
    if stage == "load":
        workers[1].wait_for_load.side_effect = RuntimeError("boom")
    elif stage == "transfer":
        workers[1].start_transfer_for_vllm.side_effect = RuntimeError("boom")
    else:
        workers[1].get_model.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        await supervisor.launch_builtin_model(**launch_kwargs())
    assert not supervisor._pd_model_mapping
    assert not supervisor._pd_roles
    assert not supervisor._model_uid_to_replica_info
    assert not supervisor._replica_model_uid_to_worker
    assert not supervisor._block_tracker_mapping
    assert not supervisor._collective_manager_mapping
    workers[1].terminate_model.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [None, 0])
async def test_incompatible_direct_kv_dtypes_abort_pd_launch(launch_runtime, budget):
    from ...model.llm.xavier.block_tracker import BlockTracker

    supervisor, workers, actors, _ = launch_runtime
    tracker = BlockTracker()

    async def launch(*, xavier_config, **kwargs):
        rank, role = xavier_config["rank"], xavier_config["role"]
        dtype = "torch.bfloat16" if role == "prefill" else "torch.float16"
        tracker.register_direct_kv_dtypes(rank, role, {"layer": dtype})
        actors["BlockTracker"].validate_direct_kv_dtypes.side_effect = (
            tracker.validate_direct_kv_dtypes
        )
        return f"worker-{rank - 1}:5678"

    for worker in workers:
        worker.launch_builtin_model.side_effect = launch
    with pytest.raises(
        ValueError, match="prefill rank 1.*bfloat16.*decode rank 2.*float16"
    ):
        await supervisor.launch_builtin_model(
            **launch_kwargs(), xavier_gpu_cache_bytes=budget
        )
    assert "PDModelActor" not in actors
    assert not supervisor._pd_model_mapping
    assert not supervisor._pd_roles
    assert not supervisor._block_tracker_mapping
    assert not supervisor._replica_model_uid_to_worker
    for worker in workers:
        worker.start_transfer_for_vllm.assert_not_awaited()
        worker.terminate_model.assert_awaited()


@pytest.mark.asyncio
async def test_pd_route_waits_for_transfers(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    entered, proceed = asyncio.Event(), asyncio.Event()

    async def wait(*args):
        entered.set()
        await proceed.wait()

    workers[1].start_transfer_for_vllm.side_effect = wait
    launch = asyncio.create_task(supervisor.launch_builtin_model(**launch_kwargs()))
    await entered.wait()
    try:
        guard = supervisor._status_guard_ref
        info = guard.set_instance_info.await_args.args[1]
        info.status = "READY"
        guard.get_instance_info.return_value = [info]
        (instance,) = await supervisor.get_instance_info(None, "pd")
        assert instance["status"] == "LOADING"
        with pytest.raises(ModelNotReadyError):
            await supervisor.get_model("pd")
    finally:
        proceed.set()
        await launch
    assert await supervisor.get_model("pd") is actors["PDModelActor"]
    assert (await supervisor.get_instance_info(None, "pd"))[0]["status"] == "READY"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage", ["pre-worker-launch", "pd-finalization", "sharded-load"]
)
async def test_cancel_initial_launch_owns_complete_dispatch_lifecycle(
    launch_runtime, stage
):
    supervisor, workers, _, _ = launch_runtime
    entered = asyncio.Event()

    async def wait(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    kwargs = launch_kwargs()
    kwargs["wait_ready"] = False
    for worker in workers:
        worker.cancel_launch_model = AsyncMock(
            side_effect=RuntimeError("no launch guard")
        )
    if stage == "pre-worker-launch":
        supervisor._resolve_download_hub_from_workers = wait
    elif stage == "pd-finalization":
        workers[1].start_transfer_for_vllm.side_effect = wait
    else:
        kwargs.pop("replica_config")
        kwargs.update(n_worker=2, replica=1)
        supervisor.is_local_deployment = lambda: False
        supervisor._choose_worker = AsyncMock(side_effect=workers)
        for worker in workers:
            worker.get_model_registration = AsyncMock(return_value={})
            worker.launch_builtin_model.return_value = ("model:1234", {})
        workers[0].wait_for_load.side_effect = wait

    await supervisor._launch_builtin_model(**kwargs)
    await asyncio.wait_for(entered.wait(), 2)
    await asyncio.wait_for(supervisor.cancel_launch_builtin_model("pd"), 2)
    assert not supervisor._initial_model_launches
    assert not supervisor._async_launch_tasks
    assert not supervisor._model_uid_to_replica_info
    assert not supervisor._replica_model_uid_to_worker
    assert not supervisor._pd_model_mapping
    assert not supervisor._collective_manager_mapping
    assert not supervisor._block_tracker_mapping
    for worker in workers:
        if worker.launch_builtin_model.await_count:
            assert worker.terminate_model.await_count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage", ["pre-worker-launch", "pd-finalization", "sharded-load"]
)
async def test_supervisor_switch_waits_for_complete_async_launch(launch_runtime, stage):
    supervisor, workers, _, _ = launch_runtime
    entered, proceed = asyncio.Event(), asyncio.Event()
    completed = asyncio.Event()
    supervisor._schedule_autostart = MagicMock()
    supervisor._invalidate_list_models_debounce_cache = completed.set

    async def wait(*args, **kwargs):
        entered.set()
        await proceed.wait()

    kwargs = launch_kwargs()
    kwargs["wait_ready"] = False
    if stage == "pre-worker-launch":
        resolve = supervisor._resolve_download_hub_from_workers

        async def placement(*args, **kwargs):
            await wait()
            return await resolve(*args, **kwargs)

        supervisor._resolve_download_hub_from_workers = placement
    elif stage == "pd-finalization":
        workers[1].start_transfer_for_vllm.side_effect = wait
    else:
        kwargs.pop("replica_config")
        kwargs.update(n_worker=2, replica=1)
        supervisor.is_local_deployment = lambda: False
        supervisor._choose_worker = AsyncMock(side_effect=workers)
        for worker in workers:
            worker.get_model_registration = AsyncMock(return_value={})
            worker.launch_builtin_model.return_value = ("model:1234", {})
        workers[0].wait_for_load.side_effect = wait

    await supervisor.launch_builtin_model(**kwargs)
    await asyncio.wait_for(entered.wait(), 2)
    try:
        assert not supervisor._workers_launching
        with pytest.raises(RuntimeError, match="active launch"):
            await supervisor.pause_supervisor()
        assert not supervisor._upgrade_state.maintenance.paused
        # An unfinished launch owned by this process must not block another
        # Supervisor that has no launch of its own.
        other = SupervisorActor()
        await other.pause_supervisor()
    finally:
        proceed.set()
        # Finish the accepted launch, including its final callbacks.
        await asyncio.wait_for(completed.wait(), 2)
    await supervisor.pause_supervisor()
    assert not supervisor._async_launch_tasks


@pytest.mark.asyncio
async def test_invalid_pd_launch_has_no_side_effects(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][1] = kwargs["replica_config"][0]
    with pytest.raises(ValueError, match="both prefill and decode"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors
    assert not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_refreshes_pd_router(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    await supervisor.launch_builtin_model(**launch_kwargs())
    await supervisor.call_collective_manager("pd", "unregister_rank", 1)
    actors["PDModelActor"].remove_prefill_actor.assert_awaited_once_with("pd-rep0")
    replacement = MagicMock()
    await supervisor.register_pd_replica("pd", "pd-rep0", replacement)
    actors["PDModelActor"].add_prefill_actor.assert_awaited_with("pd-rep0", replacement)


@pytest.mark.asyncio
async def test_nixl_launch_skips_xavier_collectives(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    await supervisor.launch_builtin_model(
        **launch_kwargs(), vllm_transfer_backend_type="nixl"
    )
    assert set(actors) == {"PDModelActor"}
    assert actors["PDModelActor"].constructor_kwargs["transport_backend"] == "nixl"
    for worker, role in zip(workers, ("prefill", "decode")):
        kwargs = worker.launch_builtin_model.call_args.kwargs
        assert kwargs["xavier_config"] is None
        assert kwargs["_nixl_config"] == {"role": role}
        worker.launch_rank0_model.assert_not_awaited()
        worker.start_transfer_for_vllm.assert_not_awaited()
    await supervisor.terminate_model("pd")
    assert not supervisor._pd_model_mapping
    assert not supervisor._replica_model_uid_to_worker
    assert destroy.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["xavier", "nixl"])
@pytest.mark.parametrize("role_index", [0, 1])
@pytest.mark.parametrize(
    "other_config", [{}, {"block_size": None}], ids=["omitted", "null"]
)
async def test_one_role_block_size_reaches_every_vllm_pd_replica(
    launch_runtime, transport, role_index, other_config
):
    supervisor, workers, _, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][role_index].engine_config = {"block_size": 16}
    kwargs["replica_config"][1 - role_index].engine_config = dict(other_config)
    await supervisor.launch_builtin_model(
        **kwargs, vllm_transfer_backend_type=transport
    )
    # Each replica fills in its own engine default, so a size set on one role
    # alone would leave the other role with a different KV page layout.
    for worker in workers:
        assert worker.launch_builtin_model.call_args.kwargs["block_size"] == 16


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["xavier", "nixl"])
@pytest.mark.parametrize(
    "launch_options,engine_configs,expected",
    [
        ({}, [{}, {}], None),
        ({}, [{"block_size": None}, {}], None),
        ({"block_size": None}, [{"block_size": None}, {"block_size": None}], None),
        ({}, [{"block_size": 32}, {"block_size": 32}], 32),
        ({"block_size": 32}, [{}, {}], 32),
        ({"block_size": 32}, [{"block_size": 32}, {}], 32),
        ({"block_size": 32}, [{"block_size": None}, {"block_size": None}], 32),
        ({"block_size": 32}, [{"block_size": 64}, {"block_size": 64}], 64),
    ],
)
async def test_vllm_pd_replicas_share_block_size(
    launch_runtime, transport, launch_options, engine_configs, expected
):
    supervisor, workers, _, _ = launch_runtime
    kwargs = launch_kwargs()
    for cfg, engine_config in zip(kwargs["replica_config"], engine_configs):
        cfg.engine_config = dict(engine_config)
    await supervisor.launch_builtin_model(
        **kwargs, **launch_options, vllm_transfer_backend_type=transport
    )
    for worker in workers:
        launch = worker.launch_builtin_model.call_args.kwargs
        if expected is None:
            assert "block_size" not in launch
        else:
            assert launch["block_size"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["xavier", "nixl"])
@pytest.mark.parametrize(
    "launch_options,engine_configs",
    [
        ({}, [{"block_size": 16}, {"block_size": 32}]),
        ({"block_size": 32}, [{"block_size": 16}, {}]),
        ({"block_size": 32}, [{}, {"block_size": 16}]),
        ({"block_size": 32}, [{"block_size": 16}, {"block_size": None}]),
        ({"block_size": 32}, [{"block_size": None}, {"block_size": 16}]),
    ],
)
async def test_conflicting_vllm_pd_block_sizes_fail_before_launch(
    launch_runtime, transport, launch_options, engine_configs
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    for cfg, engine_config in zip(kwargs["replica_config"], engine_configs):
        cfg.engine_config = dict(engine_config)
    with pytest.raises(ValueError, match="must use the same block_size"):
        await supervisor.launch_builtin_model(
            **kwargs, **launch_options, vllm_transfer_backend_type=transport
        )
    assert not actors
    assert not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_mixed_prefill_recovery_with_older_supervisor():
    from ..worker import WorkerActor

    worker = MagicMock(_control_fence=None)
    supervisor = AsyncMock()
    worker.get_supervisor_ref = AsyncMock(return_value=supervisor)
    worker.launch_builtin_model = AsyncMock(return_value="new:1234")
    worker.wait_for_load = AsyncMock()
    replacement = MagicMock()
    worker._model_uid_to_model = {"pd-rep0": replacement}
    launch = dict(
        model_uid="pd-rep0",
        model_engine="TRT-LLM",
        _xavier_cache_config=dict(role="prefill", heterogeneous=True),
    )

    async def legacy_register(model_uid, replica_uid, model_ref):
        assert (model_uid, replica_uid, model_ref) == ("pd", "pd-rep0", replacement)

    register = supervisor.register_pd_replica
    register.side_effect = legacy_register
    await WorkerActor.recover_model(worker, launch)
    register.assert_awaited_with("pd", "pd-rep0", replacement)

    register.reset_mock()
    register.side_effect = TypeError("invalid replica")
    with pytest.raises(TypeError, match="invalid replica"):
        await WorkerActor.recover_model(worker, launch)
    register.assert_awaited_once()


@pytest.mark.asyncio
async def test_nixl_worker_recovery_refreshes_route_without_collectives():
    from ..worker import WorkerActor

    worker = MagicMock(_control_fence=None)
    supervisor = AsyncMock()
    worker.get_supervisor_ref = AsyncMock(return_value=supervisor)
    worker.launch_builtin_model = AsyncMock(return_value="new:1234")
    worker.wait_for_load = AsyncMock()
    replacement = MagicMock()
    worker._model_uid_to_model = {"pd-rep0": replacement}
    await WorkerActor.recover_model(
        worker, {"model_uid": "pd-rep0", "_nixl_config": {"role": "prefill"}}
    )
    supervisor.unregister_pd_replica.assert_awaited_once_with("pd", "pd-rep0")
    supervisor.register_pd_replica.assert_awaited_once_with(
        "pd", "pd-rep0", replacement
    )
    supervisor.call_collective_manager.assert_not_awaited()


@pytest.mark.asyncio
async def test_nixl_rejects_unmanaged_scale_up(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    await supervisor.launch_builtin_model(
        **launch_kwargs(), vllm_transfer_backend_type="nixl"
    )
    with pytest.raises(ValueError, match="PD topology"):
        await supervisor._add_model_replica("pd")
    assert workers[0].launch_builtin_model.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replica_config",
    [None, [ReplicaConfig(role="hybrid"), ReplicaConfig(role="hybrid")]],
)
async def test_nixl_requires_explicit_pd_roles(launch_runtime, replica_config):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"] = replica_config
    with pytest.raises(ValueError, match="NIXL requires explicit prefill and decode"):
        await supervisor.launch_builtin_model(
            **kwargs, vllm_transfer_backend_type="nixl"
        )
    assert not actors
    assert not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_nixl_startup_replay_is_skipped_and_removed(tmp_path):
    import json

    from ..worker import WorkerActor

    class Worker:
        _load_persisted_launch_args = WorkerActor._load_persisted_launch_args
        _persist_launch_args = WorkerActor._persist_launch_args

        def _get_recovery_file_path(self):
            return str(tmp_path / "models.json")

    worker = Worker()
    worker._supervisor_ref = AsyncMock()
    worker._supervisor_ref.describe_model.return_value = {"model_name": "still-running"}
    worker._model_uid_to_launch_args = {}
    worker._pending_recovery_launch_args = {}
    worker.launch_builtin_model = AsyncMock()
    worker.wait_for_load = AsyncMock()
    (tmp_path / "models.json").write_text(
        json.dumps(
            {"pd-rep0": {"model_uid": "pd-rep0", "_nixl_config": {"role": "prefill"}}}
        )
    )
    await WorkerActor._try_recover_models(worker)
    worker.launch_builtin_model.assert_not_awaited()
    worker.wait_for_load.assert_not_awaited()
    assert json.loads((tmp_path / "models.json").read_text()) == {}


def test_registration_snapshot_excludes_nixl():
    from ..worker import WorkerActor

    worker = MagicMock()
    worker._model_uid_to_model_spec = {"pd-rep0": {}, "regular-rep0": {}}
    worker._model_uid_to_launch_args = {
        "pd-rep0": {"_nixl_config": {"role": "prefill"}},
        "regular-rep0": {},
    }
    snapshots = WorkerActor._get_running_replica_states(worker)
    assert [item["replica_model_uid"] for item in snapshots] == ["regular-rep0"]


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [0, 8388608])
async def test_gpu_budget_reaches_each_xavier_replica(launch_runtime, budget):
    supervisor, workers, actors, destroy = launch_runtime
    await supervisor.launch_builtin_model(
        **launch_kwargs(), xavier_gpu_cache_bytes=budget
    )
    for worker in workers:
        kwargs = worker.launch_builtin_model.call_args.kwargs
        assert kwargs["xavier_config"]["gpu_cache_bytes"] == budget
        assert "xavier_gpu_cache_bytes" not in kwargs


@pytest.mark.asyncio
async def test_gpu_budget_rejects_native_backend_before_actor_creation(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    with pytest.raises(ValueError, match="requires Xavier"):
        await supervisor.launch_builtin_model(
            **launch_kwargs(),
            xavier_gpu_cache_bytes=1,
            vllm_transfer_backend_type="nixl",
        )
    assert not actors


@pytest.mark.asyncio
async def test_gpu_pool_options_reach_actual_subpool(monkeypatch):
    import importlib.metadata
    import importlib.util
    from types import MethodType, SimpleNamespace

    from ...model.llm.vllm.xavier.transport import gpu_pool_options
    from ..worker import WorkerActor

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.11.1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    append = AsyncMock(return_value="nixl://10.0.0.1:2345")
    worker = SimpleNamespace(
        _main_pool=SimpleNamespace(append_sub_pool=append),
        _subpool_creation_lock=asyncio.Lock(),
        _ensure_subpool_monitor=AsyncMock(),
    )
    worker._append_sub_pool_protected = MethodType(
        WorkerActor._append_sub_pool_protected, worker
    )
    env = {}
    address = await WorkerActor._spawn_subpool(
        worker, "pd", env, [], **gpu_pool_options("10.0.0.1:1234", env)
    )
    assert address == "nixl://10.0.0.1:2345"
    append.assert_awaited_once_with(
        env={**env, "XINFERENCE_MODEL_UID": "pd"},
        start_python=None,
        external_address="nixl://10.0.0.1:0",
    )
    assert env["UCX_MEMTYPE_CACHE"] == "n"
    worker._ensure_subpool_monitor.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [None, 0, 268435456])
async def test_gpu_pd_defaults_to_direct_handoff(launch_runtime, budget):
    supervisor, workers, actors, _ = launch_runtime
    await supervisor.launch_builtin_model(
        **launch_kwargs(), xavier_gpu_cache_bytes=budget
    )
    assert actors["PDModelActor"].constructor_kwargs["transport_backend"] == "xavier"
    for worker in workers:
        config = worker.launch_builtin_model.call_args.kwargs
        assert config["xavier_config"]["gpu_cache_bytes"] == (
            268435456 if budget is None else budget
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_sglang_recovery_replaces_registered_gpu_peer_and_invalidates_rooms(role):
    import xoscar as xo

    from ...model.llm.sglang.xavier.directory import XavierPDDirectory
    from ..worker import WorkerActor

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        directory = await xo.create_actor(
            XavierPDDirectory, address=pool.external_address, uid="directory"
        )
        await directory.configure("ns")
        await directory.register_peer(0, "old:1234")
        await directory.prepare(1, "ns", "prompt", role, 0)
        await directory.prepare(2, "ns", "other", role, 1)
        with pytest.raises(ValueError, match="restarted"):
            await directory.register_peer(0, "new:1234")
        worker = MagicMock(_control_fence=None)
        supervisor = AsyncMock()
        worker.get_supervisor_ref = AsyncMock(return_value=supervisor)

        async def launch(**kwargs):
            assert (await directory.get_stats())["peers"] == {}
            with pytest.raises(RuntimeError, match="cancelled"):
                await directory.source(1)
            assert await directory.source(2) is None
            await directory.register_peer(0, "new:1234")
            return "new:1234"

        worker.launch_builtin_model = AsyncMock(side_effect=launch)
        worker.wait_for_load = AsyncMock()
        replacement = MagicMock()
        worker._model_uid_to_model = {"pd-rep0": replacement}
        await WorkerActor.recover_model(
            worker,
            {
                "model_uid": "pd-rep0",
                "_xavier_cache_config": {
                    "role": role,
                    "rank": 0,
                    "address": directory.address,
                    "uid": directory.uid,
                },
            },
        )
        supervisor.unregister_pd_replica.assert_awaited_once_with("pd", "pd-rep0")
        supervisor.register_pd_replica.assert_awaited_once_with(
            "pd", "pd-rep0", replacement
        )
        assert not await directory.unregister_peer(0, "old:1234")
        assert (await directory.get_stats())["peers"] == {0: "new:1234"}


@pytest.mark.asyncio
async def test_sglang_xavier_launch_accepts_default_model_format(launch_runtime):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="SGLang", enable_xavier=True, model_format=None)
    await supervisor.launch_builtin_model(**kwargs)
    assert "XavierPDDirectory" in actors
    for worker in workers:
        assert worker.launch_builtin_model.call_args.kwargs["model_format"] is None


def test_registration_snapshot_includes_hicache_but_excludes_gpu_pd():
    from ..worker import WorkerActor

    worker = MagicMock()
    worker._model_uid_to_model_spec = {"cache-rep0": {}, "pd-rep0": {}}
    worker._model_uid_to_launch_args = {
        "cache-rep0": {"_xavier_cache_config": {"address": "s", "uid": "cache"}},
        "pd-rep0": {"_xavier_cache_config": {"role": "decode"}},
    }
    assert [
        item["replica_model_uid"]
        for item in WorkerActor._get_running_replica_states(worker)
    ] == ["cache-rep0"]


@pytest.mark.asyncio
async def test_hicache_startup_replay_is_preserved(tmp_path):
    import json

    from ..worker import WorkerActor

    class Worker:
        _load_persisted_launch_args = WorkerActor._load_persisted_launch_args
        _persist_launch_args = WorkerActor._persist_launch_args

        def _get_recovery_file_path(self):
            return str(tmp_path / "models.json")

    worker = Worker()
    worker._supervisor_ref = AsyncMock()
    worker._supervisor_ref.describe_model.return_value = {"model_name": "cache"}
    worker._model_uid_to_launch_args = {}
    worker.launch_builtin_model = AsyncMock()
    worker.wait_for_load = AsyncMock()
    config = {"address": "supervisor:1234", "uid": "cache"}
    (tmp_path / "models.json").write_text(
        json.dumps(
            {"cache-rep0": {"model_uid": "cache-rep0", "_xavier_cache_config": config}}
        )
    )
    await WorkerActor._try_recover_models(worker)
    assert (
        worker.launch_builtin_model.call_args.kwargs["_xavier_cache_config"] == config
    )
    worker.wait_for_load.assert_awaited_once_with("cache-rep0")


@pytest.mark.asyncio
async def test_failed_cache_actor_cleanup_emits_warning(launch_runtime, caplog):
    import logging

    supervisor, _, _, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine="SGLang", enable_xavier=True)
    await supervisor.launch_builtin_model(**kwargs)
    destroy.side_effect = RuntimeError("actor cleanup failed")
    with caplog.at_level(logging.WARNING):
        await supervisor.terminate_model("pd")
    assert "Destroy Xavier cache failed for pd" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engines",
    [
        ("vLLM", "SGLang"),
        ("SGLang", "vLLM"),
        ("TRT-LLM", "vLLM"),
        ("vLLM", "TRT-LLM"),
        ("TRT-LLM", "SGLang"),
        ("SGLang", "TRT-LLM"),
    ],
)
@pytest.mark.parametrize("default_engine", ["vLLM", "SGLang", "MLX", "TRT-LLM"])
async def test_cross_engine_pd_launches_one_adapter_per_replica(
    launch_runtime, engines, default_engine
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["model_engine"] = default_engine
    for index, (cfg, engine) in enumerate(zip(kwargs["replica_config"], engines)):
        cfg.model_engine = engine
        cfg.engine_config = {"engine_option": index}
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierPDDirectory", "PDModelActor"}
    assert actors["PDModelActor"].constructor_kwargs["model_engine"] == "heterogeneous"
    for index, worker in enumerate(workers):
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["model_engine"] == engines[index]
        assert launch["engine_option"] == index
        assert launch["xavier_config"] is None
        assert launch["_xavier_cache_config"]["heterogeneous"] is True
        assert launch["_xavier_cache_config"]["logical_dtype"] == (
            "bfloat16" if "TRT-LLM" in engines else "float16"
        )
        assert launch["_xavier_cache_config"]["role"] == ("prefill", "decode")[index]
        worker.launch_rank0_model.assert_not_awaited()
        worker.start_transfer_for_vllm.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engines", [("MLX", "vLLM"), ("SGLang", "MLX")])
async def test_cross_engine_mlx_requires_local_format_before_allocating_actors(
    launch_runtime, engines
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    for cfg, engine in zip(kwargs["replica_config"], engines):
        cfg.model_engine = engine
    with pytest.raises(ValueError, match="PyTorch NVIDIA and MLX Metal weights"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        "model_engine",
        "xavier_config",
        "n_gpu",
        "n_worker",
        "shard",
        "driver_info",
        "gpu_idx",
        "envs",
        "_xavier_cache_config",
        "_nixl_config",
        "quantization",
    ],
)
async def test_pd_reserved_engine_options_fail_before_allocating_actors(
    launch_runtime, key
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][0].engine_config = {key: None}
    with pytest.raises(ValueError, match="Reserved replica engine_config keys"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_per_replica_engine_override_preserves_homogeneous_mlx_pd(launch_runtime):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["model_format"] = "mlx"
    for cfg in kwargs["replica_config"]:
        cfg.model_engine = "MLX"
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierBytesCacheActor", "PDModelActor"}
    for worker in workers:
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["model_engine"] == "MLX"
        assert "rank" not in launch["_xavier_cache_config"]


@pytest.mark.asyncio
async def test_cross_engine_rejects_native_transport_before_launch(launch_runtime):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][1].model_engine = "SGLang"
    kwargs["transfer_backend_type"] = "nixl"
    with pytest.raises(ValueError, match="Xavier GPU transport"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,error",
    [
        ({"model_format": "ggufv2"}, "unquantized PyTorch"),
        ({"model_format": "mlx"}, "unquantized PyTorch"),
        ({"quantization": "4bit"}, "unquantized PyTorch"),
        ({"n_worker": 2}, "n_worker"),
        ({"xavier_gpu_cache_bytes": 1024}, "retained GPU history"),
        ({"xavier_cache_bytes": 1024}, "xavier_cache_bytes requires"),
    ],
)
async def test_cross_engine_invalid_launch_has_no_side_effects(
    launch_runtime, options, error
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][1].model_engine = "SGLang"
    kwargs.update(options)
    with pytest.raises(ValueError, match=error):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors and not supervisor._model_uid_to_replica_info
    assert not supervisor._xavier_cache_mapping and not supervisor._pd_model_mapping
    supervisor._status_guard_ref.update_replica_status.assert_not_awaited()
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.wait_for_load.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang", "TRT-LLM"])
@pytest.mark.parametrize("default_engine", ["vLLM", "SGLang", "MLX", "TRT-LLM"])
async def test_nvidia_mlx_launch_uses_worker_local_assets(
    launch_runtime, engine, default_engine
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["model_engine"] = default_engine
    kwargs["model_format"] = "mlx" if default_engine == "MLX" else "pytorch"
    kwargs["replica_config"][0].model_engine = engine
    kwargs["replica_config"][0].engine_config = {
        "model_path": "/gpu/model",
        "model_format": "pytorch",
    }
    kwargs["replica_config"][1].model_engine = "MLX"
    kwargs["replica_config"][1].engine_config = {
        "model_path": "/mac/model",
        "model_format": "mlx",
    }
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierPDDirectory", "PDModelActor"}
    assert actors["PDModelActor"].constructor_kwargs["handoff_mode"] == "host"
    for worker, path, fmt in zip(
        workers, ["/gpu/model", "/mac/model"], ["pytorch", "mlx"]
    ):
        options = worker.launch_builtin_model.call_args.kwargs
        assert options["model_path"] == path and options["model_format"] == fmt
        assert options["_xavier_cache_config"]["host_handoff"] is True
        assert options["xavier_config"] is None
        if engine == "TRT-LLM":
            assert options["_xavier_cache_config"]["logical_dtype"] == "bfloat16"
            assert options["quantization"] == ("bf16" if fmt == "mlx" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang", "TRT-LLM"])
@pytest.mark.parametrize("capacity", [None, 123456])
async def test_mlx_prefill_to_nvidia_owns_worker_local_source(
    launch_runtime, engine, capacity
):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["model_engine"] = engine
    if capacity is not None:
        kwargs["xavier_cache_bytes"] = capacity
    kwargs["replica_config"][0].model_engine = "MLX"
    kwargs["replica_config"][0].engine_config = {
        "model_path": "/mac/model",
        "model_format": "mlx",
    }
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierPDDirectory", "XavierHostPDSource", "PDModelActor"}
    source = actors["XavierHostPDSource"]
    assert source.address == workers[0].address
    assert source.constructor_kwargs["capacity_bytes"] == (capacity or 512 * 1024**2)
    assert actors["PDModelActor"].constructor_kwargs["mlx_prefill"] is True
    config = workers[0].launch_builtin_model.call_args.kwargs["_xavier_cache_config"]
    assert config["source_address"] == source.address
    assert config["source_uid"] == source.uid
    assert actors["PDModelActor"].constructor_kwargs["handoff_mode"] == "host"
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_source_mapping
    assert source in [call.args[0] for call in destroy.await_args_list]


@pytest.mark.asyncio
async def test_failed_mlx_prefill_launch_destroys_host_source(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][0].model_engine = "MLX"
    kwargs["replica_config"][0].engine_config = {"model_format": "mlx"}
    workers[0].wait_for_load.side_effect = RuntimeError("Metal load failed")
    with pytest.raises(RuntimeError, match="Metal load failed"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not supervisor._xavier_source_mapping
    assert actors["XavierHostPDSource"] in [c.args[0] for c in destroy.await_args_list]
    assert not supervisor._workers_launching


@pytest.mark.asyncio
async def test_unreachable_host_source_does_not_stall_cache_cleanup(
    launch_runtime, monkeypatch, caplog
):
    supervisor, _, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][0].model_engine = "MLX"
    kwargs["replica_config"][0].engine_config = {"model_format": "mlx"}
    await supervisor.launch_builtin_model(**kwargs)

    async def wait_for(coroutine, timeout):
        assert timeout == 5
        coroutine.close()
        raise asyncio.TimeoutError("worker unreachable")

    bounded = AsyncMock(side_effect=wait_for)
    monkeypatch.setattr("xinference.core.supervisor.xo.wait_for", bounded)
    await supervisor._cleanup_distributed_actors("pd")
    bounded.assert_awaited_once()
    assert (
        not supervisor._xavier_source_mapping and not supervisor._xavier_cache_mapping
    )
    destroy.assert_any_await(actors["XavierPDDirectory"])
    assert "Destroy Xavier host source failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [0, -1, True, "512"])
async def test_mlx_prefill_invalid_capacity_rejected_before_launch(
    launch_runtime, capacity
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][0].model_engine = "MLX"
    kwargs["replica_config"][0].engine_config = {"model_format": "mlx"}
    kwargs["xavier_cache_bytes"] = capacity
    with pytest.raises(ValueError, match="xavier_cache_bytes"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "index,fmt", [(0, "mlx"), (0, "ggufv2"), (1, "pytorch"), (1, None)]
)
async def test_nvidia_mlx_invalid_replica_format_has_no_side_effects(
    launch_runtime, index, fmt
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][1].model_engine = "MLX"
    kwargs["replica_config"][1].engine_config = {"model_format": "mlx"}
    kwargs["replica_config"][index].engine_config["model_format"] = fmt
    with pytest.raises(ValueError, match="PyTorch NVIDIA and MLX Metal weights"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors and not supervisor._model_uid_to_replica_info
    assert (
        not supervisor._xavier_source_mapping and not supervisor._xavier_cache_mapping
    )
    supervisor._status_guard_ref.update_replica_status.assert_not_awaited()
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.wait_for_load.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mlx_index", [0, 1])
@pytest.mark.parametrize(
    "options,message",
    [({"n_worker": 2}, "sharded launch"), ({"quantization": "4-bit"}, "unquantized")],
)
async def test_nvidia_mlx_rejects_unsupported_launch_before_allocation(
    launch_runtime, mlx_index, options, message
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["replica_config"][mlx_index].model_engine = "MLX"
    kwargs.update(options)
    with pytest.raises(ValueError, match=message):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.fixture(params=["filesystem", "mooncake", "s3", "redis", "valkey", "aerospike"])
def lmcache_launch_options(request):
    options = {"cpu_bytes": 8192}
    if request.param == "filesystem":
        options.update(disk_bytes=32768, disk_path="/cache")
    elif request.param == "mooncake":
        options.update(
            l2_backend="mooncake",
            storage_bytes=32768,
            mooncake_config={
                "local_hostname": "client",
                "metadata_server": "http://store:18080/metadata",
                "master_server_addr": "store:15051",
                "protocol": "tcp",
                "global_segment_size": "0",
            },
        )
    else:
        setup = {
            "s3": dict(s3_endpoint="bucket.s3.example.com", s3_region="us-east-1"),
            "redis": dict(host="redis", port=6379),
            "valkey": dict(startup_nodes="valkey:6379"),
            "aerospike": dict(hosts="aerospike:3000"),
        }[request.param]
        options.update(l2_backend=request.param, storage_bytes=32768)
        options[f"{request.param}_config"] = setup
    return options


@pytest.mark.asyncio
async def test_lmcache_backend_launch_config(launch_runtime, lmcache_launch_options):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["enable_xavier"] = True
    for replica in kwargs["replica_config"]:
        replica.role = "hybrid"
    config = lmcache_launch_options
    original = deepcopy(config)
    await supervisor.launch_builtin_model(
        **kwargs, xavier_cache_backend="lmcache", xavier_cache_backend_config=config
    )
    namespaces = set()
    for worker in workers:
        launch = worker.launch_builtin_model.call_args.kwargs
        backend = launch["xavier_config"]["cache_backend"]
        assert backend["name"] == "lmcache"
        assert backend["config"] == {**config, "read_timeout": 30.0}
        namespaces.add(backend["namespace"])
        assert "xavier_cache_backend" not in launch
        assert "xavier_cache_backend_config" not in launch
    assert len(namespaces) == 2
    assert config == original


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["disabled", "gpu", "cpu", "unsupported"])
async def test_lmcache_backend_rejects_unsupported_launch_before_side_effects(
    launch_runtime, invalid
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["enable_xavier"] = invalid != "disabled"
    for replica in kwargs["replica_config"]:
        replica.role = "hybrid"
    if invalid == "gpu":
        kwargs["xavier_gpu_cache_bytes"] = 8192
    elif invalid == "cpu":
        kwargs["xavier_cache_bytes"] = 8192
    elif invalid == "unsupported":
        kwargs["model_engine"] = "Transformers"
    with pytest.raises(ValueError, match="LMCache backend requires"):
        await supervisor.launch_builtin_model(
            **kwargs,
            xavier_cache_backend="lmcache",
            xavier_cache_backend_config={"disk_path": "/cache", "disk_bytes": 32768},
        )
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["SGLang", "TRT-LLM"])
async def test_lmcache_shared_actor_launch_and_cleanup(
    launch_runtime, engine, lmcache_launch_options
):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(model_engine=engine, enable_xavier=True)
    for replica in kwargs["replica_config"]:
        replica.role = None
    options = {**lmcache_launch_options, "read_timeout": 45}
    await supervisor.launch_builtin_model(
        **kwargs, xavier_cache_backend="lmcache", xavier_cache_backend_config=options
    )
    assert set(actors) == {"XavierCacheActor"}
    actor = actors["XavierCacheActor"]
    assert actor.constructor_kwargs["capacity_bytes"] == options["cpu_bytes"]
    backend = actor.constructor_kwargs["cache_backend"]
    assert backend["name"] == "lmcache" and backend["config"] == options
    assert backend["namespace"]
    for worker in workers:
        launch = worker.launch_builtin_model.call_args.kwargs
        assert launch["xavier_config"] is None
        assert launch["_xavier_cache_config"] == {
            "address": supervisor.address,
            "uid": "xavier-cache-pd",
            "read_timeout": 45,
            **({"replicas": 2} if engine == "SGLang" else {}),
        }
        assert "xavier_cache_backend" not in launch
        worker.start_transfer_for_vllm.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()
    await supervisor.terminate_model("pd")
    destroy.assert_awaited_once_with(actor)
    assert not supervisor._xavier_cache_mapping


@pytest.mark.asyncio
async def test_lmcache_rejects_sharded_launch_before_worker_launch(launch_runtime):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs.pop("replica_config")
    supervisor.is_local_deployment = lambda: False
    with pytest.raises(ValueError, match="LMCache backend requires one worker"):
        await supervisor.launch_builtin_model(
            **kwargs,
            n_worker=2,
            enable_xavier=True,
            xavier_cache_backend="lmcache",
        )
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_sharded_launch_explicit_defaults_match_omitted(launch_runtime):
    supervisor, _, actors, _ = launch_runtime
    supervisor.is_local_deployment = lambda: False
    supervisor._launch_builtin_sharded_model = AsyncMock(return_value="pd")
    kwargs = launch_kwargs()
    kwargs.pop("replica_config")
    kwargs.update(n_worker=2, max_model_len=4096)
    await supervisor.launch_builtin_model(**kwargs)
    omitted = supervisor._launch_builtin_sharded_model.await_args

    await supervisor.launch_builtin_model(
        **kwargs,
        enable_xavier=False,
        xavier_cache_backend="native",
        xavier_cache_backend_config={},
        xavier_cache_bytes=None,
        xavier_gpu_cache_bytes=None,
        transfer_backend_type="xavier",
        vllm_transfer_backend_type=" XAVIER ",
    )
    assert supervisor._launch_builtin_sharded_model.await_count == 2
    assert supervisor._launch_builtin_sharded_model.await_args == omitted
    assert omitted.kwargs["max_model_len"] == 4096
    assert not actors


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang", "MLX"])
async def test_sharded_launch_rejects_xavier_before_worker_rpcs(launch_runtime, engine):
    supervisor, workers, actors, _ = launch_runtime
    supervisor.is_local_deployment = lambda: False
    for worker in workers:
        worker.get_model_registration = AsyncMock(return_value=None)
        worker.get_model_count = AsyncMock(return_value=0)
        worker.launch_builtin_model.return_value = (worker.address, None)
    kwargs = launch_kwargs()
    kwargs.pop("replica_config")
    kwargs.update(
        model_engine=engine,
        model_format="mlx" if engine == "MLX" else "pytorch",
        n_worker=2,
        enable_xavier=True,
    )
    with pytest.raises(ValueError, match="Xavier requires one worker per replica"):
        await supervisor.launch_builtin_model(**kwargs)

    supervisor._resolve_download_hub_from_workers.assert_not_awaited()
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        assert not worker.mock_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,options,message",
    [
        ("TRT-LLM", {}, "TRT-LLM currently requires one worker per replica"),
        (
            "vLLM",
            {"xavier_cache_backend_config": {"disk_path": "/cache"}},
            "The native Xavier backend takes no backend options",
        ),
        (
            "vLLM",
            {"transfer_backend_type": "nixl"},
            "NIXL requires explicit prefill and decode replica roles",
        ),
        (
            "vLLM",
            {"xavier_cache_bytes": 8192},
            "xavier_cache_bytes requires Xavier shared CPU caching",
        ),
        (
            "vLLM",
            {"xavier_gpu_cache_bytes": 0},
            "xavier_gpu_cache_bytes requires Xavier",
        ),
    ],
)
async def test_sharded_launch_rejects_unsupported_options_before_dispatch(
    launch_runtime, engine, options, message
):
    supervisor, workers, actors, _ = launch_runtime
    supervisor.is_local_deployment = lambda: False
    supervisor._launch_builtin_sharded_model = AsyncMock(return_value="pd")
    kwargs = launch_kwargs()
    kwargs.pop("replica_config")
    kwargs.update(model_engine=engine, n_worker=2, **options)
    with pytest.raises(ValueError, match=message):
        await supervisor.launch_builtin_model(**kwargs)
    supervisor._launch_builtin_sharded_model.assert_not_awaited()
    supervisor._resolve_download_hub_from_workers.assert_not_awaited()
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engines",
    [("vLLM", "SGLang"), ("SGLang", "MLX"), ("vLLM", "TRT-LLM"), ("TRT-LLM", "MLX")],
)
@pytest.mark.parametrize("legacy_worker", [False, True])
async def test_cross_engine_ordinary_replicas_use_shared_canonical_store(
    launch_runtime, engines, legacy_worker
):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(enable_xavier=True, xavier_cache_bytes=123456)
    for cfg, engine in zip(kwargs["replica_config"], engines):
        cfg.role = "hybrid"
        cfg.model_engine = engine
        cfg.engine_config = {"model_format": "mlx" if engine == "MLX" else "pytorch"}
    reported = {0: frozenset(), 1: frozenset({"tools"})}
    for idx, worker in enumerate(workers):
        worker.wait_for_load.return_value = None if legacy_worker else reported[idx]
        worker.describe_model = AsyncMock(return_value={"model_engine": engines[idx]})
        worker.get_model.return_value.get_inference_capabilities = AsyncMock(
            return_value=reported[idx]
        )
    await supervisor.launch_builtin_model(**kwargs)
    assert set(actors) == {"XavierBytesCacheActor"}
    assert supervisor._model_uid_to_replica_info["pd"].replica_capabilities == reported
    for worker, engine in zip(workers, engines):
        launch = worker.launch_builtin_model.call_args.kwargs
        config = launch["_xavier_cache_config"]
        assert launch["model_engine"] == engine
        assert config["shared_prefix"] is True
        assert config["logical_dtype"] == (
            "bfloat16" if "TRT-LLM" in engines else "float16"
        )
        assert "role" not in config
        assert launch["xavier_config"] is None
        worker.launch_rank0_model.assert_not_awaited()
    await supervisor.terminate_model("pd")
    assert destroy.await_count == 1
    assert not supervisor._xavier_cache_mapping


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["SGLang", "TRT-LLM", "MLX"])
async def test_lmcache_rejects_mixed_ordinary_engines_before_side_effects(
    launch_runtime, lmcache_launch_options, other
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = launch_kwargs()
    kwargs["enable_xavier"] = True
    for cfg, engine in zip(kwargs["replica_config"], ("vLLM", other)):
        cfg.role = "hybrid"
        cfg.model_engine = engine
    with pytest.raises(ValueError, match="LMCache backend requires"):
        await supervisor.launch_builtin_model(
            **kwargs,
            xavier_cache_backend="lmcache",
            xavier_cache_backend_config=lmcache_launch_options,
        )
    assert not actors
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid,message",
    [
        ("workers", "sharded launch"),
        ("transport", "NIXL requires explicit"),
        ("quantized", "unquantized LLM weights"),
        ("cuda-format", "PyTorch CUDA and MLX Metal weights"),
        ("metal-format", "PyTorch CUDA and MLX Metal weights"),
    ],
)
async def test_cross_engine_cache_rejects_invalid_launch_without_side_effects(
    launch_runtime, invalid, message
):
    supervisor, workers, actors, _ = launch_runtime
    supervisor.is_local_deployment = lambda: False
    kwargs = launch_kwargs()
    kwargs["enable_xavier"] = True
    for cfg, engine in zip(kwargs["replica_config"], ("vLLM", "SGLang")):
        cfg.role = "hybrid"
        cfg.model_engine = engine
    if invalid == "workers":
        kwargs["n_worker"] = 2
    elif invalid == "transport":
        kwargs["vllm_transfer_backend_type"] = "nixl"
    elif invalid == "quantized":
        kwargs["quantization"] = "4-bit"
    else:
        cfg = kwargs["replica_config"][1]
        cfg.model_engine = "MLX" if invalid == "metal-format" else "SGLang"
        cfg.engine_config = {
            "model_format": "pytorch" if invalid == "metal-format" else "ggufv2"
        }
    with pytest.raises(ValueError, match=message):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("prefill", ["vLLM", "SGLang", "TRT-LLM", "MLX"])
@pytest.mark.parametrize("decode", ["vLLM", "SGLang", "TRT-LLM", "MLX"])
async def test_pd_history_attaches_only_to_prefill_and_cleans_up(
    launch_runtime, prefill, decode, lmcache_launch_options
):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    for cfg, engine in zip(kwargs["replica_config"], [prefill, decode]):
        cfg.model_engine = engine
        if engine == "MLX" and prefill != decode:
            cfg.engine_config = {"model_format": "mlx"}
    if prefill == decode == "MLX":
        kwargs["model_format"] = "mlx"
    if prefill == "MLX":
        kwargs["xavier_cache_bytes"] = 16384
    if (prefill, decode) != ("MLX", "MLX"):
        kwargs["xavier_gpu_cache_bytes"] = 0
    options = lmcache_launch_options
    await supervisor.launch_builtin_model(
        **kwargs, xavier_cache_backend="lmcache", xavier_cache_backend_config=options
    )
    store, proxy = actors["XavierHistoryCacheActor"], actors["XavierHistoryProxy"]
    assert store.constructor_args[0]["config"] == {**options, "read_timeout": 30.0}
    assert store.constructor_args[0]["namespace"]
    assert proxy.address == workers[0].address
    assert proxy.constructor_args == (
        {"address": store.address, "uid": store.uid},
        8192,
    )
    assert store.address == (
        workers[0].address
        if prefill != "MLX"
        else workers[1].address if decode != "MLX" else supervisor.address
    )
    p, d = [w.launch_builtin_model.call_args.kwargs for w in workers]
    writer = p["_xavier_cache_config"]["prefix_cache"]["writer"]
    assert writer.startswith("pd-1-")
    suffix = writer.removeprefix("pd-1-")
    assert UUID(suffix).hex == suffix
    assert p["_xavier_cache_config"]["prefix_cache"] == dict(
        address=proxy.address,
        uid="xavier-history-proxy-pd-1",
        capacity_bytes=8192,
        shared_prefix=True,
        writer=writer,
        write_behind=True,
        read_timeout=30.0,
    )
    assert "prefix_cache" not in d["_xavier_cache_config"]
    for launch in (p, d):
        assert launch["xavier_config"] is None
        assert "cache_backend" not in launch["_xavier_cache_config"]
    if prefill == "MLX":
        live = actors[
            "XavierBytesCacheActor" if decode == "MLX" else "XavierHostPDSource"
        ]
        assert live.constructor_kwargs["capacity_bytes"] == 16384
    if [prefill, decode] != ["MLX", "MLX"]:
        assert "XavierPDDirectory" in actors
        assert p["_xavier_cache_config"]["heterogeneous"]
    else:
        assert "XavierBytesCacheActor" in actors
    await supervisor.terminate_model("pd")
    destroyed = [call.args[0] for call in destroy.await_args_list]
    assert destroyed.index(proxy) < destroyed.index(store)
    assert not supervisor._xavier_history_mapping
    assert not supervisor._xavier_cache_mapping


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang", "TRT-LLM"])
@pytest.mark.parametrize(
    "invalid",
    [
        {"transfer_backend_type": "nixl"},
        {"xavier_gpu_cache_bytes": 1024},
        {"xavier_cache_bytes": 8192},
    ],
)
async def test_pd_history_rejects_incompatible_launch_before_side_effects(
    launch_runtime, engine, invalid
):
    supervisor, workers, actors, _ = launch_runtime
    kwargs = {**launch_kwargs(), "model_engine": engine, **invalid}
    with pytest.raises(ValueError, match="LMCache backend requires"):
        await supervisor.launch_builtin_model(
            **kwargs,
            xavier_cache_backend="lmcache",
            xavier_cache_backend_config={"disk_path": "/cache", "disk_bytes": 32768},
        )
    assert not actors and not supervisor._model_uid_to_replica_info
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
        worker.launch_rank0_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_pd_history_rolls_back_actors_when_prefill_launch_fails(launch_runtime):
    supervisor, workers, actors, destroy = launch_runtime
    workers[0].wait_for_load.side_effect = RuntimeError("P failed")
    with pytest.raises(RuntimeError, match="P failed"):
        await supervisor.launch_builtin_model(
            **launch_kwargs(),
            xavier_cache_backend="lmcache",
            xavier_cache_backend_config={
                "cpu_bytes": 8192,
                "disk_path": "/cache",
                "disk_bytes": 32768,
            },
        )
    assert not supervisor._xavier_history_mapping
    assert not supervisor._xavier_cache_mapping
    destroyed = [call.args[0] for call in destroy.await_args_list]
    assert actors["XavierHistoryProxy"] in destroyed
    assert actors["XavierHistoryCacheActor"] in destroyed


@pytest.mark.asyncio
@pytest.mark.parametrize("recover_services", [False, "unfenced", True])
async def test_xavier_handoff_requires_service_recovery_for_failover(
    launch_runtime, monkeypatch, recover_services
):
    from types import SimpleNamespace

    from ..supervisor_control import SupervisorControl
    from .test_control_session import session

    supervisor, workers, actors, destroy = launch_runtime
    authority = SimpleNamespace(
        session=session(),
        validate=AsyncMock(),
        model_service_address=AsyncMock(return_value=workers[0].address),
    )
    if recover_services:
        authority.supports_model_service_recovery = True
    if recover_services is True:
        authority.destroy_model_service = AsyncMock()
    supervisor._start_replica_autoscaler = MagicMock()
    control = supervisor._controller_control = SupervisorControl(supervisor, authority)
    control.fence.ready = control.has_served = True
    kwargs = launch_kwargs()
    for replica in kwargs["replica_config"]:
        replica.role = None
    provider = MagicMock(SUPPORTS_XAVIER_SCALE_IN=True)
    provider.prepare_launch = AsyncMock(
        return_value=(MagicMock(), kwargs["replica_config"])
    )
    monkeypatch.setattr(
        "xinference.core.supervisor.resolve_replica_policy_provider", lambda: provider
    )
    kwargs.update(
        enable_xavier=True,
        xavier_gpu_cache_bytes=0,
        xavier_cache_backend="lmcache",
        xavier_cache_backend_config=dict(
            cpu_bytes=8192, disk_bytes=32768, disk_path="/cache"
        ),
        autoscaling={},
    )
    if recover_services is True:
        await supervisor.launch_builtin_model(**kwargs)
        cache = actors["XavierHistoryCacheActor"]
        assert cache.address == workers[0].address
        cache.enable_scale_in.assert_awaited_once()
        for worker in workers:
            worker.launch_builtin_model.assert_awaited_once()
        await supervisor._cleanup_distributed_actors(kwargs["model_uid"])
        authority.destroy_model_service.assert_awaited_once_with(cache)
        destroy.assert_not_awaited()
        return
    with pytest.raises(ValueError, match="model service recovery"):
        await supervisor.launch_builtin_model(**kwargs)
    authority.model_service_address.assert_not_awaited()
    assert not supervisor._xavier_cache_mapping
    for worker in workers:
        worker.launch_builtin_model.assert_not_awaited()
    if recover_services == "unfenced":
        # A cache recovered from inventory must never use raw actor teardown.
        supervisor._xavier_cache_mapping[kwargs["model_uid"]] = object()
        await supervisor._cleanup_distributed_actors(kwargs["model_uid"])
        destroy.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scale_in", [False, True])
async def test_vllm_lmcache_on_previous_service_host(
    launch_runtime, monkeypatch, scale_in
):
    import xoscar as xo

    supervisor, workers, actors, destroy = launch_runtime
    create_actor = xo.create_actor
    kwargs = launch_kwargs()
    for replica in kwargs["replica_config"]:
        replica.role = None
    kwargs.update(
        enable_xavier=True,
        xavier_gpu_cache_bytes=0,
        xavier_cache_backend="lmcache",
        xavier_cache_backend_config=dict(
            cpu_bytes=8192, disk_bytes=32768, disk_path="/cache"
        ),
    )

    class LegacyHistory:
        def __init__(self, cache_backend: dict):
            self.backend = cache_backend

    async def create(cls, *args, address, uid, **options):
        if cls.__name__ != "XavierHistoryCacheActor":
            return await create_actor(cls, *args, address=address, uid=uid, **options)
        actor = LegacyHistory(*args, **options)
        actor.address, actor.uid = address, uid.encode()
        actors[uid] = actor
        return actor

    monkeypatch.setattr(xo, "create_actor", create)
    if scale_in:
        provider = MagicMock(SUPPORTS_XAVIER_SCALE_IN=True)
        provider.prepare_launch = AsyncMock(
            return_value=(object(), kwargs["replica_config"])
        )
        monkeypatch.setattr(
            "xinference.core.supervisor.resolve_replica_policy_provider",
            lambda: provider,
        )
        with pytest.raises(RuntimeError, match="Upgrade the Xavier cache service host"):
            await supervisor.launch_builtin_model(**kwargs, autoscaling={})
        for worker in workers:
            worker.launch_builtin_model.assert_not_awaited()
        assert not supervisor._xavier_cache_mapping
        destroy.assert_awaited_once_with(actors["xavier-cache-pd"])
    else:
        await supervisor.launch_builtin_model(**kwargs)
        assert actors["xavier-cache-pd"].backend["name"] == "lmcache"
        for worker in workers:
            worker.launch_builtin_model.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang", "TRT-LLM", "MLX"])
async def test_single_replica_lmcache_keeps_native_engine_adapter(
    launch_runtime, engine
):
    supervisor, workers, actors, destroy = launch_runtime
    supervisor._resolve_replica_config.return_value = ([(workers[0], [0], 1)], {0: "p"})
    kwargs = launch_kwargs()
    kwargs.update(model_engine=engine, enable_xavier=True, replica=1)
    kwargs["replica_config"] = kwargs["replica_config"][:1]
    kwargs["replica_config"][0].role = None
    if engine == "MLX":
        kwargs["model_format"] = "mlx"
    await supervisor.launch_builtin_model(
        **kwargs,
        xavier_cache_backend="lmcache",
        xavier_cache_backend_config={
            "cpu_bytes": 8192,
            "disk_bytes": 32768,
            "disk_path": "/cache",
        },
    )
    launch = workers[0].launch_builtin_model.call_args.kwargs
    actor_type = (
        "XavierHistoryCacheActor" if engine in ("vLLM", "MLX") else "XavierCacheActor"
    )
    assert actor_type in actors
    assert actors[actor_type].constructor_kwargs["cache_backend"]["name"] == "lmcache"
    if engine == "vLLM":
        assert launch["xavier_config"]["cpu_prefix_cache"]["capacity_bytes"] == 8192
        assert launch["xavier_config"]["gpu_cache_bytes"] == 0
    else:
        assert launch["_xavier_cache_config"]["uid"] == "xavier-cache-pd"
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_cache_mapping
    assert actors[actor_type] in [call.args[0] for call in destroy.await_args_list]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tensor_parallel_size", "pipeline_parallel_size", "gpu_budget"),
    [(2, 1, None), (2, 2, None), (1, 2, None), (None, 1, None), (2, 1, 0)],
)
async def test_single_vllm_lmcache_replica_uses_sharded_snapshots(
    launch_runtime, tensor_parallel_size, pipeline_parallel_size, gpu_budget
):
    supervisor, workers, actors, destroy = launch_runtime
    supervisor._resolve_replica_config.return_value = (
        [(workers[0], [0, 1], 2)],
        {0: "p"},
    )
    kwargs = launch_kwargs()
    kwargs.update(
        replica=1,
        enable_xavier=True,
        pipeline_parallel_size=pipeline_parallel_size,
    )
    if tensor_parallel_size is not None:
        kwargs["tensor_parallel_size"] = tensor_parallel_size
    if gpu_budget is not None:
        kwargs["xavier_gpu_cache_bytes"] = gpu_budget
    kwargs["replica_config"] = kwargs["replica_config"][:1]
    kwargs["replica_config"][0].role = None
    await supervisor.launch_builtin_model(
        **kwargs,
        xavier_cache_backend="lmcache",
        xavier_cache_backend_config={
            "cpu_bytes": 8192,
            "disk_bytes": 32768,
            "disk_path": "/cache",
        },
    )
    launch = workers[0].launch_builtin_model.call_args.kwargs
    config = launch["xavier_config"]
    assert config["world_size"] == 2
    assert config["gpu_cache_bytes"] == gpu_budget
    assert config["cache_backend"]["name"] == "lmcache"
    assert ("cpu_prefix_cache" in config) == (gpu_budget is not None)
    assert ("XavierHistoryCacheActor" in actors) == (gpu_budget is not None)
    workers[0].launch_rank0_model.assert_awaited_once()
    await supervisor.terminate_model("pd")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,count,options",
    [
        ("vLLM", 1, {}),
        ("vLLM", 2, {"xavier_cache_backend": "native", "xavier_cache_bytes": 8192}),
        ("SGLang", 1, {}),
        ("TRT-LLM", 2, {"xavier_cache_bytes": 16384}),
        ("MLX", 2, {"model_format": "mlx"}),
    ]
    + [
        (
            engine,
            2,
            {
                "xavier_cache_backend": "lmcache",
                "xavier_cache_backend_config": dict(
                    cpu_bytes=8192, disk_bytes=32768, disk_path="/cache"
                ),
            },
        )
        for engine in ("SGLang", "TRT-LLM")
    ],
)
async def test_xavier_replica_handoff(
    launch_runtime, monkeypatch, engine, count, options
):
    supervisor, workers, actors, _ = launch_runtime
    supervisor._start_replica_autoscaler = MagicMock()
    kwargs = launch_kwargs()
    workers = workers[:count]
    kwargs["replica_config"] = kwargs["replica_config"][:count]
    supervisor._resolve_replica_config.return_value = (
        [(worker, [0], 1) for worker in workers],
        {i: str(i) for i in range(count)},
    )
    for replica in kwargs["replica_config"]:
        replica.role = None
    provider = MagicMock(SUPPORTS_XAVIER_SCALE_IN=False)
    policy = MagicMock(spec=["dict"])
    policy.dict.return_value = {"max_replicas": 3}
    provider.prepare_launch = AsyncMock(return_value=(policy, kwargs["replica_config"]))
    monkeypatch.setattr(
        "xinference.core.supervisor.resolve_replica_policy_provider", lambda: provider
    )
    kwargs.update(model_engine=engine, enable_xavier=True, autoscaling={}, **options)
    with pytest.raises(ValueError, match="Xavier scale-in handoff support"):
        await supervisor.launch_builtin_model(**kwargs)
    assert not actors
    provider.SUPPORTS_XAVIER_SCALE_IN = True
    if engine == "MLX":
        with pytest.raises(ValueError, match="native Xavier storage"):
            await supervisor.launch_builtin_model(
                **kwargs,
                xavier_cache_backend="lmcache",
                xavier_cache_backend_config={
                    "disk_bytes": 32768,
                    "disk_path": "/cache",
                },
            )
        assert not actors
    if engine == "TRT-LLM" and options.get("xavier_cache_backend") == "lmcache":
        invalid = dict(
            kwargs,
            xavier_cache_backend_config=dict(
                l2_backend="mooncake",
                storage_bytes=32768,
                mooncake_config=dict(
                    local_hostname="host",
                    metadata_server="m",
                    master_server_addr="a",
                    protocol="tcp",
                ),
            ),
        )
        with pytest.raises(ValueError, match="filesystem L2"):
            await supervisor.launch_builtin_model(**invalid)
        assert not actors
    await supervisor.launch_builtin_model(**kwargs)
    lmcache = options.get("xavier_cache_backend") == "lmcache"
    assert "XavierCacheActor" not in actors
    if lmcache:
        cache = actors[
            "TRTLMCacheActor" if engine == "TRT-LLM" else "XavierHistoryCacheActor"
        ]
        cache.enable_scale_in.assert_awaited_once()
        backend = cache.constructor_kwargs["cache_backend"]
        assert backend["name"] == "lmcache" and backend["namespace"]
        assert backend["config"] == {
            **options["xavier_cache_backend_config"],
            "read_timeout": 30.0,
        }
        assert "capacity_bytes" not in cache.constructor_kwargs
        expected = options["xavier_cache_backend_config"]["cpu_bytes"]
    else:
        cache = actors[
            "TRTReplicaCacheActor" if engine == "TRT-LLM" else "XavierReplicaCacheActor"
        ]
        assert "XavierHistoryCacheActor" not in actors
        expected = options.get("xavier_cache_bytes", 512 * 1024**2)
        assert cache.constructor_kwargs["capacity_bytes"] == expected
    for worker in workers:
        worker.launch_rank0_model.assert_not_awaited()
        assert (
            "_xavier_cache_config" not in worker.launch_builtin_model.call_args.kwargs
        )
        assert worker.launch_builtin_model.call_args.kwargs["xavier_config"] == {
            ("autoscaling_lmcache" if lmcache else "native_scale_in"): True,
            "cpu_prefix_cache": {
                "address": cache.address,
                "uid": cache.uid,
                "capacity_bytes": expected,
                **({"replicas": 3} if engine == "SGLang" else {}),
                **({"read_timeout": 30.0} if lmcache else {}),
            },
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_first", [False, True])
async def test_native_hybrid_cache_uses_one_store_for_both_replicas(
    launch_runtime, gpu_first
):
    supervisor, workers, actors, destroy = launch_runtime
    kwargs = launch_kwargs()
    kwargs.update(enable_xavier=True, xavier_cache_bytes=1024)
    if gpu_first:
        kwargs["xavier_gpu_cache_bytes"] = 0
    for replica in kwargs["replica_config"]:
        replica.role = None
    await supervisor.launch_builtin_model(**kwargs)
    cache = actors["XavierHybridCacheActor"]
    assert cache.constructor_kwargs["capacity_bytes"] == 1024
    for worker in workers:
        config = worker.launch_builtin_model.call_args.kwargs["xavier_config"]
        assert config["cpu_prefix_cache"] == {
            "uid": cache.uid,
            "address": cache.address,
            "capacity_bytes": 1024,
        }
        assert (config.get("gpu_cache_bytes") == 0) is gpu_first
    await supervisor.terminate_model("pd")
    assert not supervisor._xavier_cache_mapping
    assert any(call.args[0] == cache for call in destroy.await_args_list)
