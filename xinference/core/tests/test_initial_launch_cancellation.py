# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from xoscar.backends.message import ErrorMessage

from ..replica_config import DeviceConfig, ReplicaConfig
from ..status_guard import InstanceInfo, StatusGuardActor
from ..supervisor import InitialModelLaunch, InitialModelLaunchStopping, SupervisorActor
from ..worker import WorkerActor


class _Worker:
    def __init__(self, address, guard, stage=None):
        self.address = address
        self.guard = guard
        self.stage = stage
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.models = set()
        self.launching = set()
        self.terminated = []

    async def launch_builtin_model(self, model_uid, **kwargs):
        self.launching.add(model_uid)
        if self.stage == "dispatch":
            self.entered.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                # Simulate an RPC acknowledging cancellation only after its
                # native work finishes, possibly publishing a late model.
                await self.release.wait()
        self.models.add(model_uid)
        self.launching.discard(model_uid)
        return "subpool"

    async def wait_for_load(self, model_uid, **kwargs):
        if self.stage == "load":
            self.entered.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                await self.release.wait()
        self.guard.update_instance_info("demo", {"status": "READY"})

    async def cancel_launch_model(self, model_uid):
        if model_uid not in self.launching:
            raise RuntimeError("Model is not launching")
        self.release.set()

    async def terminate_model(self, model_uid, **kwargs):
        self.models.discard(model_uid)
        self.launching.discard(model_uid)
        self.terminated.append(model_uid)
        self.release.set()

    async def get_model(self, model_uid: str) -> SimpleNamespace:
        assert model_uid in self.models
        return SimpleNamespace(
            uid=model_uid.encode(),
            is_vllm_backend=AsyncMock(return_value=False),
            generate=AsyncMock(return_value=b'{"choices":[{"text":"ready"}]}'),
        )

    async def describe_model(self, model_uid: str) -> dict[str, str]:
        assert model_uid in self.models
        return {"model_engine": "transformers"}

    async def get_launch_args(self, model_uid):
        return {"model_name": "demo", "n_gpu": None}


@pytest.fixture
def runtime():
    guard = StatusGuardActor()
    supervisor = SupervisorActor()
    supervisor.address = "supervisor:9999"
    supervisor._collective_manager_mapping = {}
    supervisor._block_tracker_mapping = {}
    supervisor._status_guard_ref = SimpleNamespace(
        **{
            name: AsyncMock(side_effect=getattr(guard, name))
            for name in (
                "set_instance_info",
                "get_instance_info",
                "update_instance_info",
                "update_replica_status",
                "get_replica_statuses",
                "remove_failed_instance_info",
            )
        }
    )
    workers = [_Worker(f"worker-{i}:1234", guard) for i in range(2)]
    supervisor._worker_address_to_worker = {w.address: w for w in workers}
    supervisor._resolve_replica_config = AsyncMock(
        return_value=([(w, None, None) for w in workers], {})
    )
    supervisor._resolve_download_hub_from_workers = AsyncMock(
        return_value="huggingface"
    )
    kwargs = dict(
        model_uid="demo",
        model_name="demo",
        model_size_in_billions=1,
        model_format="pytorch",
        quantization=None,
        model_engine="vLLM",
        model_type="LLM",
        replica=2,
        replica_config=[
            ReplicaConfig(devices=[DeviceConfig(worker_ip=w.address, n_gpu=0)])
            for w in workers
        ],
    )
    return supervisor, guard, workers, kwargs


@pytest.fixture
def launch_api_client(runtime) -> httpx.AsyncClient:
    from ...api.restful_api import RESTfulAPI
    from ...api.routers import llm, models

    supervisor, _, _, _ = runtime
    api = object.__new__(RESTfulAPI)
    api._auth_service = api._advanced_auth_service = None
    api._uid_to_model_name = {}
    api._supervisor_ref = supervisor
    api._router = APIRouter()
    models.register_routes(api)
    llm.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("pin_worker", [False, True])
async def test_ocria_nano_launches_when_all_gpus_are_occupied(
    runtime, monkeypatch, pin_worker
):
    supervisor, _, workers, kwargs = runtime
    worker = workers[0]
    supervisor._worker_address_to_worker = {worker.address: worker}
    supervisor._resolve_replica_config = (
        SupervisorActor._resolve_replica_config.__get__(supervisor)
    )
    worker.get_model_count = AsyncMock(return_value=1)
    worker.get_gpu_allocation_status = AsyncMock(
        return_value={
            "total": [0],
            "models": {0: ["existing"]},
            "user_specified": {},
            "allow_multi_replica_per_gpu": False,
        }
    )
    allocator = WorkerActor.__new__(WorkerActor)
    allocator._total_gpu_devices = [0]
    allocator._gpu_to_model_uids = {0: {"existing"}}
    allocator._user_specified_gpu_to_model_uids = {}
    allocator._allow_multi_replica_per_gpu = False
    monkeypatch.setattr("xinference.core.worker.gpu_count", lambda: 1)
    monkeypatch.setattr(
        "xinference.core.worker.get_available_device_env_name",
        lambda: "CUDA_VISIBLE_DEVICES",
    )
    launch = worker.launch_builtin_model

    async def launch_on_worker(model_uid, **options):
        env, devices = await allocator._allocate_subpool_devices(
            model_uid, n_gpu=options["n_gpu"], gpu_idx=options["gpu_idx"]
        )
        assert options["n_gpu"] is None
        assert env["CUDA_VISIBLE_DEVICES"] == "-1"
        assert devices == []
        return await launch(model_uid, **options)

    worker.launch_builtin_model = launch_on_worker
    kwargs.update(
        model_name="OCRia-nano-1",
        model_type="image",
        model_engine=None,
        model_format=None,
        model_size_in_billions=None,
        replica=1,
        replica_config=(
            [ReplicaConfig(devices=[DeviceConfig(worker_ip=worker.address)])]
            if pin_worker
            else None
        ),
    )

    assert await supervisor.launch_builtin_model(**kwargs) == "demo"
    assert worker.models == {"demo-rep0"}
    worker.get_gpu_allocation_status.assert_not_awaited()
    assert allocator._gpu_to_model_uids == {0: {"existing"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "placement",
    [{"n_gpu": 1}, {"gpu_idx": 0}, {"device": "cuda"}],
)
async def test_ocria_nano_rejects_gpu_placement_before_worker_selection(
    runtime, placement
):
    supervisor, _, workers, kwargs = runtime
    kwargs.update(
        model_name="OCRia-nano-1",
        model_type="image",
        replica_config=None,
        **placement,
    )
    for worker in workers:
        worker.get_model_count = AsyncMock()

    with pytest.raises(ValueError, match="OCRia-nano-1 is CPU-only"):
        await supervisor.launch_builtin_model(**kwargs)

    for worker in workers:
        worker.get_model_count.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_uid", ["demo", None])
@pytest.mark.parametrize("wait_ready", [False, True])
@pytest.mark.parametrize("explicit_workers", [False, True])
async def test_sharded_worker_count_rejection_leaves_uid_reusable(
    runtime, model_uid, wait_ready, explicit_workers
):
    supervisor, guard, workers, kwargs = runtime
    worker = workers[0]
    supervisor._worker_address_to_worker = {worker.address: worker}
    worker.get_model_count = AsyncMock(return_value=0)
    worker.get_model_registration = AsyncMock(return_value=None)
    worker.get_gpu_allocation_status = AsyncMock(
        return_value={"total": [0], "models": {}, "user_specified": {}}
    )
    kwargs.pop("replica_config")
    kwargs.update(
        model_uid=model_uid,
        replica=1,
        n_gpu=1,
        worker_ip=[worker.address] if explicit_workers else None,
    )

    with pytest.raises(
        ValueError,
        match=r"^n_worker cannot be larger than the number of available workers\.$",
    ):
        await supervisor.launch_builtin_model(
            **kwargs, n_worker=2, wait_ready=wait_ready
        )

    assert not guard.get_instance_info()
    supervisor._status_guard_ref.set_instance_info.assert_not_awaited()
    assert not supervisor._model_uid_to_replica_info
    assert not supervisor._replica_model_uid_to_worker
    assert not supervisor._initial_model_launches
    assert not worker.models

    kwargs["model_uid"] = "demo"
    assert await supervisor.launch_builtin_model(**kwargs, n_worker=1) == "demo"
    assert worker.models == {"demo-rep0"}
    assert guard.get_instance_info(model_uid="demo")[0].status == "READY"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel", "resume_failure"])
async def test_initial_resume_keeps_public_calls_closed_until_activation_commits(
    runtime, monkeypatch, outcome
):
    from ..control_session import ControlSessionRejected
    from ..supervisor_control import SupervisorControl, SupervisorControlPort
    from .test_control_session import session
    from .test_supervisor_control import Provider

    supervisor, _, workers, kwargs = runtime
    state = SimpleNamespace(owner=session(), phase="active", failed=False)
    control = SupervisorControl(supervisor, Provider(state, state.owner))
    supervisor._controller_control = control
    supervisor._control_fence = control.fence
    supervisor._standby = True
    supervisor._schedule_autostart = Mock()
    supervisor._relaunch_manager = Mock()
    supervisor.list_models = AsyncMock(return_value={"existing-model": {}})
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_DISABLE_HEALTH_CHECK", True
    )
    for worker in workers:
        worker.uid = b"worker"
        worker.stage = "dispatch"
        worker.launch_builtin_model = AsyncMock(side_effect=worker.launch_builtin_model)
    refs = [control.worker(worker) for worker in workers]
    supervisor._worker_address_to_worker = {ref.address: ref for ref in refs}
    supervisor._resolve_replica_config.return_value = (
        [(ref, None, None) for ref in refs],
        {},
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def prepare(*args):
        entered.set()
        await release.wait()
        if outcome == "failure":
            raise RuntimeError("cache tracker unavailable")

    supervisor._cache_tracker_ref = SimpleNamespace(
        record_model_version=AsyncMock(side_effect=prepare)
    )
    if outcome == "resume_failure":
        supervisor._upgrade_state.resume = Mock(
            side_effect=RuntimeError("resume failed")
        )
    port = SupervisorControlPort(supervisor)
    await port.pause(1)
    resuming = asyncio.create_task(port.resume())
    launch = None
    try:
        await asyncio.wait_for(entered.wait(), 2)
        read = (await asyncio.gather(supervisor.list_models(), return_exceptions=True))[
            0
        ]
        request = (
            await asyncio.gather(
                supervisor.launch_builtin_model(**kwargs, wait_ready=False),
                return_exceptions=True,
            )
        )[0]
        if not isinstance(request, ControlSessionRejected):
            launch = supervisor._initial_model_launches["demo"].task
            await asyncio.wait_for(
                asyncio.gather(*(w.entered.wait() for w in workers)), 2
            )
        if outcome == "cancel":
            resuming.cancel()
        else:
            release.set()
        result = (await asyncio.gather(resuming, return_exceptions=True))[0]
        for worker in workers:
            worker.release.set()
        if launch is not None:
            await asyncio.gather(launch, return_exceptions=True)
        assert isinstance(read, ControlSessionRejected)
        assert isinstance(request, ControlSessionRejected)
        for worker in workers:
            worker.launch_builtin_model.assert_not_awaited()
            assert not worker.models and not worker.launching
        assert not supervisor._initial_model_launches
        assert not supervisor._model_uid_to_replica_info
        assert not supervisor._replica_model_uid_to_worker
        if outcome == "success":
            assert result["ready"] and control.has_served
            assert await supervisor.launch_builtin_model(**kwargs) == "demo"
            assert all(worker.models for worker in workers)
            await port.pause(1)
            assert await supervisor.list_models() == {"existing-model": {}}
            with pytest.raises(ControlSessionRejected):
                await supervisor.launch_builtin_model(**kwargs, wait_ready=False)
        else:
            assert isinstance(
                result, asyncio.CancelledError if outcome == "cancel" else RuntimeError
            )
            assert not control.ready and not control.has_served
    finally:
        release.set()
        for worker in workers:
            worker.release.set()
        resuming.cancel()
        await asyncio.gather(
            resuming, *([launch] if launch else []), return_exceptions=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_ready", [False, True])
@pytest.mark.parametrize("load_fails", [False, True])
async def test_control_pause_rejects_busy_spawned_launch_before_closing_admission(
    runtime, wait_ready, load_fails
):
    from ..supervisor_control import SupervisorControl, SupervisorControlPort
    from .test_control_session import session
    from .test_supervisor_control import Provider

    supervisor, guard, workers, kwargs = runtime
    state = SimpleNamespace(owner=session(), phase="active", failed=False)
    control = SupervisorControl(supervisor, Provider(state, state.owner))
    supervisor._controller_control = control
    supervisor._control_fence = control.fence
    control.fence.ready = control.has_served = True
    for worker in workers:
        worker.uid = b"worker"
    refs = [control.worker(worker) for worker in workers]
    supervisor._worker_address_to_worker = {ref.address: ref for ref in refs}
    supervisor._resolve_replica_config.return_value = (
        [(ref, None, None) for ref in refs],
        {},
    )
    workers[1].stage = "dispatch"
    if load_fails:
        workers[1].wait_for_load = AsyncMock(side_effect=RuntimeError("load failed"))
    request = asyncio.create_task(
        supervisor.launch_builtin_model(**kwargs, wait_ready=wait_ready)
    )
    launch = None
    try:
        await asyncio.wait_for(workers[1].entered.wait(), 2)
        launch = supervisor._initial_model_launches["demo"].task
        # This is the real create_task/gather launch path, with the Worker RPC
        # still suspended. A rejected pause must not fence readiness or rollback.
        with pytest.raises(RuntimeError, match="active"):
            await SupervisorControlPort(supervisor).pause(0.2)
        assert control.ready
        workers[1].release.set()
        results = await asyncio.gather(request, launch, return_exceptions=True)
        assert not supervisor._initial_model_launches
        assert not supervisor._workers_launching
        if load_fails:
            assert isinstance(results[1], RuntimeError)
            assert str(results[1]) == "load failed"
            assert all(not worker.models and not worker.launching for worker in workers)
            assert not supervisor._model_uid_to_replica_info
            assert not supervisor._replica_model_uid_to_worker
            assert guard.get_instance_info(model_uid="demo")[0].status == "ERROR"
        else:
            assert results == ["demo", None]
            assert all(worker.models for worker in workers)
            assert all(r.status == "READY" for r in guard.get_replica_statuses("demo"))
        await SupervisorControlPort(supervisor).pause(1)
        assert not control.ready
    finally:
        workers[1].release.set()
        await asyncio.gather(
            request, *([launch] if launch else []), return_exceptions=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_ready", [False, True])
@pytest.mark.parametrize("stage", ["dispatch", "load"])
async def test_cancel_mixed_initial_readiness_drains_dispatch_and_all_replicas(
    runtime, launch_api_client, stage, wait_ready
):
    supervisor, guard, workers, kwargs = runtime
    for worker in workers:
        worker.models.add("established-rep0")
    workers[1].stage = stage
    request = asyncio.create_task(
        supervisor._launch_builtin_model(**kwargs, wait_ready=wait_ready)
    )
    await asyncio.wait_for(workers[1].entered.wait(), 2)
    info = (await supervisor.get_instance_info(None, "demo"))[0]
    assert info["status"] == "READY"
    assert info["can_cancel_launch"]
    assert guard.get_replica_statuses("demo")[0].status == "READY"
    with pytest.raises(ValueError, match="Initial launch"):
        await supervisor.add_model_replica("demo")
    async with launch_api_client as client:
        response = await asyncio.wait_for(client.post("/v1/models/demo/cancel"), 2)
    assert response.status_code == 200, response.text
    assert response.json() is None
    if wait_ready:
        with pytest.raises(RuntimeError, match="launch cancelled"):
            await request
    else:
        assert await request == "demo"
    assert not supervisor._initial_model_launches
    assert not supervisor._model_uid_to_replica_info
    assert not supervisor._replica_model_uid_to_worker
    assert not supervisor._workers_launching
    assert not supervisor._async_launch_tasks
    for i, worker in enumerate(workers):
        assert worker.models == {"established-rep0"}
        assert not worker.launching
        assert f"demo-rep{i}" in worker.terminated
    assert (await supervisor.get_instance_info(None, "demo"))[0]["status"] == "ERROR"
    assert not (await supervisor.get_instance_info(None, "demo"))[0][
        "can_cancel_launch"
    ]

    # Cancellation does not poison reuse of the UID or a later complete model.
    workers[1].stage = None
    assert await supervisor._launch_builtin_model(**kwargs) == "demo"
    terminated = [list(w.terminated) for w in workers]
    with pytest.raises(ValueError, match="No initial launch"):
        await supervisor.cancel_launch_builtin_model("demo")
    assert terminated == [w.terminated for w in workers]
    assert all(w.models for w in workers)


@pytest.mark.asyncio
async def test_cancel_after_initial_launch_keeps_serving(
    runtime, launch_api_client, monkeypatch
):
    supervisor, _, workers, kwargs = runtime
    cancel = supervisor.cancel_launch_builtin_model

    async def cancel_over_rpc(model_uid: str) -> None:
        try:
            await cancel(model_uid)
        except ValueError as exc:
            raise ErrorMessage(
                address=supervisor.address,
                pid=1234,
                error_type=type(exc),
                error=exc,
            ).as_instanceof_cause() from exc

    monkeypatch.setattr(supervisor, "cancel_launch_builtin_model", cancel_over_rpc)
    payload = dict(
        kwargs,
        model_engine="transformers",
        replica_config=[config.dict() for config in kwargs["replica_config"]],
    )
    completion = {"model": "demo", "prompt": "hello"}
    async with launch_api_client as client:
        launched = await client.post("/v1/models?wait_ready=true", json=payload)
        assert launched.status_code == 200, launched.text
        assert launched.json() == {"model_uid": "demo"}
        assert not supervisor._initial_model_launches

        before = await client.post("/v1/completions", json=completion)
        assert before.status_code == 200, before.text
        assert before.json()["choices"][0]["text"] == "ready"
        response = await client.post("/v1/models/demo/cancel")
        after = await client.post("/v1/completions", json=completion)

    assert after.status_code == 200, after.text
    assert after.json() == before.json()
    assert all(not w.terminated for w in workers)
    assert response.status_code == 409, response.text
    assert response.json()["detail"].endswith(
        "No initial launch in progress for model demo"
    )


@pytest.mark.asyncio
async def test_failed_cancel_retains_uid_ownership_until_retry(
    runtime, launch_api_client
):
    supervisor, _, workers, kwargs = runtime
    workers[1].stage = "dispatch"
    await supervisor._launch_builtin_model(**kwargs, wait_ready=False)
    await asyncio.wait_for(workers[1].entered.wait(), 2)
    terminate = workers[0].terminate_model
    workers[0].terminate_model = AsyncMock(
        side_effect=RuntimeError("worker unavailable")
    )
    with pytest.raises(RuntimeError, match="worker unavailable"):
        await asyncio.wait_for(supervisor.cancel_launch_builtin_model("demo"), 2)
    async with launch_api_client as client:
        for error in (
            RuntimeError("No initial launch in progress for model demo"),
            ValueError("Worker failed: No initial launch in progress for model demo"),
        ):
            workers[0].terminate_model = AsyncMock(side_effect=error)
            failed = await asyncio.wait_for(client.post("/v1/models/demo/cancel"), 2)
            assert failed.status_code == 500, failed.text
            assert failed.json() == {"detail": str(error)}
    assert (await supervisor.get_instance_info(None, "demo"))[0]["can_cancel_launch"]
    with pytest.raises(ValueError, match="already in the model list"):
        await supervisor._launch_builtin_model(**kwargs)
    workers[0].terminate_model = terminate
    await supervisor.cancel_launch_builtin_model("demo")
    assert not supervisor._initial_model_launches
    assert all(not w.models for w in workers)


@pytest.mark.asyncio
async def test_queued_cancel_cannot_target_a_replacement_launch(
    runtime, launch_api_client, monkeypatch
):
    supervisor, _, workers, _ = runtime
    tasks: list[asyncio.Task] = [
        asyncio.create_task(asyncio.Event().wait()) for _ in range(2)
    ]
    operation = InitialModelLaunch(tasks[0])
    replacement = InitialModelLaunch(tasks[1])
    supervisor._initial_model_launches["demo"] = operation
    lock = supervisor._get_model_replica_lock("demo")
    waiting = asyncio.Event()

    def observe_lock(_: str) -> asyncio.Lock:
        waiting.set()
        return lock

    monkeypatch.setattr(supervisor, "_get_model_replica_lock", observe_lock)
    try:
        async with launch_api_client as client:
            async with lock:
                cancel = asyncio.create_task(client.post("/v1/models/demo/cancel"))
                tasks.append(cancel)
                await asyncio.wait_for(waiting.wait(), 2)
                supervisor._initial_model_launches["demo"] = replacement
            response = await asyncio.wait_for(cancel, 2)
        assert supervisor._initial_model_launches["demo"] is replacement
        assert not operation.cancelling and operation.cleanup_task is None
        assert all(not w.terminated for w in workers)
        assert not replacement.task.done()
        assert response.status_code == 409, response.text
        assert response.json() == {
            "detail": "No initial launch in progress for model demo"
        }
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancel_rejects_scale_up_without_touching_established_replicas(runtime):
    supervisor, guard, workers, _ = runtime
    guard.set_instance_info(
        "demo",
        InstanceInfo(
            model_uid="demo",
            model_name="demo",
            model_version=None,
            model_ability=["chat"],
            replica=1,
            status="READY",
            instance_created_ts=1,
        ),
    )
    guard.update_replica_status("demo", 0, {"status": "READY"})
    supervisor._model_uid_to_replica_info["demo"] = supervisor._build_replica_info(1)
    supervisor._replica_model_uid_to_worker["demo-rep0"] = workers[0]
    workers[0].models.add("demo-rep0")
    workers[1].stage = "dispatch"
    supervisor._select_worker_for_scale_up = AsyncMock(return_value=(workers[1], None))
    scale = asyncio.create_task(supervisor.add_model_replica("demo"))
    await asyncio.wait_for(workers[1].entered.wait(), 2)
    try:
        info = (await supervisor.get_instance_info(None, "demo"))[0]
        assert not info["can_cancel_launch"]
        with pytest.raises(ValueError, match="No initial launch"):
            await asyncio.wait_for(supervisor.cancel_launch_builtin_model("demo"), 1)
        assert workers[0].models == {"demo-rep0"}
        assert not workers[0].terminated
        assert not workers[1].terminated
    finally:
        workers[1].release.set()
        await scale
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0, 1]


@pytest.mark.asyncio
async def test_delete_joins_timed_out_initial_launch_cancellation(runtime, monkeypatch):
    supervisor, guard, workers, kwargs = runtime
    from fastapi import HTTPException

    from xinference.api.restful_api import RESTfulAPI

    api = object.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    routes = [SimpleNamespace(path="/metrics"), SimpleNamespace(path="/other")]
    api._app = SimpleNamespace(router=SimpleNamespace(routes=routes))
    api._uid_to_model_name = {"demo": "old"}
    worker = workers[1]
    worker.stage = "dispatch"
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_CANCEL_LAUNCH_TIMEOUT", 0.05
    )
    release_cleanup = asyncio.Event()
    cancel = worker.cancel_launch_model

    async def delayed_cancel(model_uid):
        await release_cleanup.wait()
        await cancel(model_uid)

    worker.cancel_launch_model = AsyncMock(side_effect=delayed_cancel)
    await supervisor._launch_builtin_model(**kwargs, wait_ready=False)
    await asyncio.wait_for(worker.entered.wait(), 2)
    operation = supervisor._initial_model_launches["demo"]
    launch_id = (await supervisor.get_instance_info(None, "demo"))[0]["launch_id"]
    with pytest.raises(HTTPException) as missing:
        await api.terminate_model("demo")
    assert missing.value.status_code == 412
    try:
        with pytest.raises(InitialModelLaunchStopping):
            await asyncio.wait_for(supervisor.cancel_launch_builtin_model("demo"), 2)
        cleanup = operation.cleanup_task
        with pytest.raises(HTTPException) as exc:
            await asyncio.wait_for(api.terminate_model("demo", launch_id), 2)
        assert exc.value.status_code == 409
        assert operation.cleanup_task is cleanup
        assert not cleanup.done()
        assert supervisor._initial_model_launches["demo"] is operation
        assert guard.get_instance_info(None, "demo")
        with pytest.raises(ValueError, match="already in the model list"):
            await supervisor._launch_builtin_model(**kwargs)
    finally:
        release_cleanup.set()
        if operation.cleanup_task is not None:
            await asyncio.wait_for(asyncio.shield(operation.cleanup_task), 2)

    worker.cancel_launch_model.assert_awaited_once()
    assert not supervisor._initial_model_launches
    assert not guard.get_instance_info(None, "demo")
    evict = Mock()
    monkeypatch.setattr("xinference.api.oauth2.advanced.audit.evict_model_cache", evict)
    response = await api.terminate_model("demo", launch_id)
    assert response.status_code == 200
    assert [route.path for route in api._app.router.routes] == ["/metrics", "/other"]
    assert "demo" not in api._uid_to_model_name
    evict.assert_called_once_with("demo")
    worker.stage = None
    assert await supervisor._launch_builtin_model(**kwargs) == "demo"
    api._uid_to_model_name["demo"] = "replacement"
    with pytest.raises(HTTPException) as stale:
        await api.terminate_model("demo", launch_id)
    assert stale.value.status_code == 412
    assert "demo" in supervisor._model_uid_to_replica_info
    assert api._uid_to_model_name["demo"] == "replacement"
    evict.assert_called_once_with("demo")
    with pytest.raises(HTTPException) as absent:
        await api.terminate_model("metrics")
    assert absent.value.status_code == 400
    assert api._app.router.routes == routes


@pytest.mark.asyncio
async def test_delete_timeout_before_registration(runtime, monkeypatch):
    supervisor, _, _, _ = runtime
    launch = asyncio.create_task(asyncio.Event().wait())
    operation = InitialModelLaunch(launch)
    supervisor._initial_model_launches["demo"] = operation
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_CANCEL_LAUNCH_TIMEOUT", 0.02
    )
    try:
        async with supervisor._get_model_replica_lock("demo"):
            with pytest.raises(InitialModelLaunchStopping, match="not registered"):
                await supervisor.terminate_model("demo", launch_id=operation.launch_id)
        assert operation.cleanup_task is None
        assert not operation.delete_requested
    finally:
        launch.cancel()
        await asyncio.gather(launch, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True])
async def test_delete_rechecks_launch_identity_after_waiting_for_lock(
    runtime, monkeypatch, replacement
):
    from xinference.core.supervisor import (
        LaunchDeletePreconditionFailed,
        ModelAlreadyAbsent,
    )

    supervisor, _, _, _ = runtime
    launch = asyncio.create_task(asyncio.Event().wait())
    operation = InitialModelLaunch(launch)
    supervisor._initial_model_launches["demo"] = operation

    lock = supervisor._get_model_replica_lock("demo")
    waiting = asyncio.Event()

    def observe_lock(model_uid):
        waiting.set()
        return lock

    monkeypatch.setattr(supervisor, "_get_model_replica_lock", observe_lock)
    async with lock:
        delete = asyncio.create_task(
            supervisor.terminate_model("demo", launch_id=operation.launch_id)
        )
        await asyncio.wait_for(waiting.wait(), 2)
        supervisor._initial_model_launches.pop("demo")
        if replacement:
            supervisor._initial_model_launches["demo"] = InitialModelLaunch(launch)

    try:
        expected = LaunchDeletePreconditionFailed if replacement else ModelAlreadyAbsent
        with pytest.raises(expected):
            await asyncio.wait_for(delete, 2)
        assert ("demo" in supervisor._initial_model_launches) is replacement
        assert not operation.delete_requested
        assert not launch.done()
    finally:
        launch.cancel()
        await asyncio.gather(launch, return_exceptions=True)


@pytest.mark.asyncio
async def test_legacy_delete_does_not_cancel_current_launch(runtime):
    supervisor, _, _, _ = runtime
    launch = asyncio.create_task(asyncio.Event().wait())
    operation = InitialModelLaunch(launch)
    supervisor._initial_model_launches["demo"] = operation

    try:
        with pytest.raises(ValueError, match="cancel the launch instead"):
            await supervisor.terminate_model("demo")
        assert supervisor._initial_model_launches["demo"] is operation
        assert not operation.cancelling
        assert not operation.delete_requested
        assert operation.cleanup_task is None
        assert not launch.done()
    finally:
        launch.cancel()
        await asyncio.gather(launch, return_exceptions=True)
