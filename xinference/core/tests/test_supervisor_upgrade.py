# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import time
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
import xoscar as xo
from xoscar.utils import get_next_port

from ...isolation import Isolation
from .. import supervisor as supervisor_module
from .. import system_settings_store
from ..replica_config import DeviceConfig, ReplicaConfig
from ..router_config_store import RouterConfigStore
from ..router_orchestration import RouterOrchestrationController
from ..supervisor import SupervisorActor, WorkerStatus
from ..supervisor_upgrade import SupervisorGateway
from ..worker_handoff import PROTOCOL_VERSION, STATE_FIELDS, WorkerSnapshot


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["register", "unregister"])
@pytest.mark.parametrize("expired", [False, True])
async def test_shared_catalog_is_frozen_until_handoff_reservation_is_removed(
    supervisor_snapshot, operation, expired
):
    source, worker = supervisor_snapshot
    source._shared_worker_address = worker.address
    register, unregister = MagicMock(), MagicMock()
    schema = MagicMock()
    schema.parse_raw.return_value = SimpleNamespace(model_name="catalog-test")
    source._custom_register_type_to_cls = {
        "rerank": (
            schema,
            register,
            unregister,
            MagicMock(),
        )
    }
    source.get_model_registration = AsyncMock(side_effect=ValueError("not found"))
    source._sync_register_model = AsyncMock()
    source._cache_tracker_ref = None if operation == "register" else AsyncMock()
    registry = source._ownership_registry()
    registry.pending[worker.address] = {
        "key": (1, "catalog-ticket"),
        "deadline": time.monotonic() + (-1 if expired else 60),
        "committed": False,
    }

    async def change():
        if operation == "register":
            await source.register_model("rerank", "{}", False)
        else:
            await source.unregister_model("rerank", "catalog-test")

    with pytest.raises(RuntimeError, match="handoff is in progress"):
        await change()
    register.assert_not_called()
    unregister.assert_not_called()
    await source.abort_worker_handoff(worker.address, "catalog-ticket")
    await change()
    (register if operation == "register" else unregister).assert_called_once()


@pytest.mark.asyncio
async def test_shared_handoff_waits_for_inflight_catalog_change(supervisor_snapshot):
    source, worker = supervisor_snapshot
    source._shared_worker_address = worker.address
    entered, release = asyncio.Event(), asyncio.Event()

    async def lookup(*args):
        entered.set()
        await release.wait()
        raise ValueError("not found")

    register = MagicMock()
    schema = MagicMock()
    schema.parse_raw.return_value = SimpleNamespace(model_name="catalog-test")
    source._custom_register_type_to_cls = {
        "catalog-test": (
            schema,
            register,
            MagicMock(),
            MagicMock(),
        )
    }
    source.get_model_registration = lookup
    source._sync_register_model = AsyncMock()
    source._cache_tracker_ref = None
    change = asyncio.create_task(source.register_model("catalog-test", "{}", False))
    preparing = None
    try:
        await asyncio.wait_for(entered.wait(), 1)
        snapshot = WorkerSnapshot(
            PROTOCOL_VERSION,
            "catalog-ticket",
            worker.address,
            "next:1234",
            "public:9999",
            "worker-incarnation",
            "next-incarnation",
            1,
            [],
            {name: {} for name in STATE_FIELDS},
        )
        preparing = asyncio.create_task(source.prepare_worker_handoff(snapshot, 10))
        await asyncio.sleep(0.01)
        assert not preparing.done()
        release.set()
        await asyncio.wait_for(change, 1)
        await asyncio.wait_for(preparing, 1)
        register.assert_called_once()
        assert worker.address in source._ownership_registry().pending
    finally:
        release.set()
        await asyncio.gather(
            change,
            *([preparing] if preparing is not None else []),
            return_exceptions=True,
        )
        await source.abort_worker_handoff(worker.address, "catalog-ticket")


@pytest.fixture
def supervisor_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr("xinference.constants.XINFERENCE_HOME", str(tmp_path))
    database_paths = {
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH": str(tmp_path / "downloads.db"),
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH": str(tmp_path / "history.db"),
        "XINFERENCE_TOKEN_ROUTER_DB_PATH": str(tmp_path / "routers.db"),
    }
    for name, path in database_paths.items():
        monkeypatch.setattr(supervisor_module, name, path)
    monkeypatch.setattr(supervisor_module, "XINFERENCE_DISABLE_HEALTH_CHECK", True)
    monkeypatch.setattr(
        supervisor_module, "XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD", 1
    )
    monkeypatch.setattr(
        "xinference.constants.XINFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD", 1
    )
    worker = MagicMock(address="worker:1234")
    worker.worker_incarnation = AsyncMock(return_value="worker-incarnation")
    worker.list_models = AsyncMock(return_value={"model-rep0": {}})
    worker.get_extension_resources = AsyncMock(return_value={"extensions": {}})
    worker.worker_handoff_process_identity = AsyncMock(return_value=None)
    worker.get_node_metadata = AsyncMock(return_value={"software_version": "worker-v1"})
    worker.ping = AsyncMock()
    worker.get_model = AsyncMock(return_value=MagicMock(address="model:1234"))
    monkeypatch.setattr(
        supervisor_module.xo, "actor_ref", AsyncMock(return_value=worker)
    )
    monkeypatch.setattr("xinference.extensions.get_extensions", lambda: ())

    source = SupervisorActor()
    assert (
        source._download_task_store._db_path
        == database_paths["XINFERENCE_DOWNLOAD_TASK_DB_PATH"]
    )
    assert (
        source._launch_history_store._db_path
        == database_paths["XINFERENCE_LAUNCH_HISTORY_DB_PATH"]
    )
    assert (
        source._token_router_store._db_path
        == database_paths["XINFERENCE_TOKEN_ROUTER_DB_PATH"]
    )
    controller = source._token_router_orchestration
    for store in (
        controller.nodes,
        controller.assignments,
        controller.tokenizer_assets,
        controller.deployments,
    ):
        assert store._db_path == database_paths["XINFERENCE_TOKEN_ROUTER_DB_PATH"]
    source._worker_address_to_worker[worker.address] = worker
    source._ownership_registry().incarnations[worker.address] = "worker-incarnation"
    source._rebuild_worker_replica_state(
        worker, [{"replica_model_uid": "model-rep0", "n_worker": 1, "shard": 0}]
    )
    source._worker_status[worker.address] = WorkerStatus(
        update_time=time.time() - 60, failure_remaining_count=1, status={}
    )
    source._block_tracker_mapping = {}
    source._collective_manager_mapping = {}
    source._schedule_autostart = MagicMock()
    source._upgrade_state.maintenance.pause()
    return source, worker


@pytest.mark.asyncio
async def test_replica_capabilities_survive_replay_and_handoff(supervisor_snapshot):
    from ..worker import ModelStatus, WorkerActor

    source, worker = supervisor_snapshot
    owner = WorkerActor.__new__(WorkerActor)
    owner._model_uid_to_model_spec = {"model-rep0": {}, "model-rep1": {}}
    owner._model_uid_to_launch_args = {
        uid: {"model_engine": engine, "_xavier_cache_config": {"shared_prefix": True}}
        for uid, engine in zip(owner._model_uid_to_model_spec, ("TRT-LLM", "vLLM"))
    }
    expected = {0: frozenset(), 1: frozenset({"tools", "n"})}
    owner._model_uid_to_model_status = {
        uid: ModelStatus(inference_capabilities=expected[i])
        for i, uid in enumerate(owner._model_uid_to_model_spec)
    }
    worker.list_models.return_value = owner._model_uid_to_model_spec
    source._rebuild_worker_replica_state(worker, owner._get_running_replica_states())
    assert source._model_uid_to_replica_info["model"].replica_capabilities == expected
    target = SupervisorActor(service_address="public:9999", standby=True)
    try:
        await target.restore_supervisor(source.get_supervisor_snapshot())
        assert (
            target._model_uid_to_replica_info["model"].replica_capabilities == expected
        )
    finally:
        await target.__pre_destroy__()


@pytest.mark.asyncio
async def test_relaunch_waits_for_replica_drain_between_ticks(supervisor_snapshot):
    source, _ = supervisor_snapshot
    state = source._upgrade_state
    controller = SimpleNamespace(draining={0}, policy=MagicMock(), model_type="LLM")
    source._replica_autoscalers = {"model": controller}
    with pytest.raises(RuntimeError, match="replica drain"):
        state.snapshot()
    state.resume()
    with pytest.raises(RuntimeError, match="replica drain"):
        await state.pause()
    assert not state.maintenance.paused
    controller.draining.clear()
    info = source._model_uid_to_replica_info["model"]
    info.pending_xavier_ready = True
    with pytest.raises(RuntimeError, match="replica drain"):
        await state.pause()
    info.pending_xavier_ready = False
    await state.pause()
    assert "model" in state.snapshot()["replica_autoscaling"]


@pytest.mark.asyncio
@pytest.mark.parametrize("isolated", [False, True])
async def test_autostart_retry_stays_on_actor_loop_during_pause(
    supervisor_snapshot, isolated
):
    source, worker = supervisor_snapshot
    source._actor_loop = asyncio.get_running_loop()
    source._schedule_autostart = SupervisorActor._schedule_autostart.__get__(source)
    source._load_autostart_entries = AsyncMock(
        return_value=[
            {
                "max_retries": 3,
                "retry_interval_seconds": 30,
                "launch": {"model_name": "test", "model_uid": "retry-model"},
            }
        ]
    )
    source._get_autostart_model_status = AsyncMock(return_value=None)
    source._launch_autostart_model = AsyncMock(side_effect=RuntimeError("retry"))
    retry_entered: Future = Future()
    wait_for_wakeup = source._wait_for_autostart_wakeup

    async def wait_for_retry(delay):
        assert delay == 30
        retry_entered.set_result(asyncio.current_task())
        await wait_for_wakeup(delay)

    source._wait_for_autostart_wakeup = wait_for_retry
    source._upgrade_state.maintenance.resume()
    isolation = Isolation(asyncio.new_event_loop()) if isolated else None
    if isolation is not None:
        isolation.start()

    async def start_retry():
        # The health-check loop schedules this after removing a dead Worker.
        source._schedule_autostart()

    async def cancel_retry():
        task = source._autostart_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        if isolation is None:
            await start_retry()
        else:
            await asyncio.wait_for(
                asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(start_retry(), isolation.loop)
                ),
                2,
            )
        task = await asyncio.wait_for(asyncio.wrap_future(retry_entered), 2)
        assert task.get_loop() is source._actor_loop
        assert not task.done()
        assert not source._autostart_lock.locked()
        await asyncio.wait_for(source.pause_supervisor(), 2)
        assert task.cancelled()
        assert source._autostart_task is None
        source._launch_autostart_model.assert_awaited_once()
        snapshot = source.get_supervisor_snapshot()
        assert (
            snapshot["routes"]["_autostart_model_states"]["retry-model"]["attempts"]
            == 1
        )
        assert snapshot["replicas"] == {"model-rep0": [worker.address]}
    finally:
        task = source._autostart_task
        if task is None or task.get_loop() is asyncio.get_running_loop():
            await cancel_retry()
        else:
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(cancel_retry(), task.get_loop())
            )
        if isolation is not None:
            isolation.stop()
            isolation.loop.close()


class AgentControl(xo.StatelessActor):
    def __init__(self, database_path):
        super().__init__()
        self._token_router_orchestration = RouterOrchestrationController(
            database_path, RouterConfigStore(database_path)
        )
        self.entered = asyncio.Event()

    heartbeat_token_router_node = SupervisorActor.heartbeat_token_router_node

    async def watch_token_router_assignments(
        self, node_id, after_cursor="", wait_seconds=30
    ):
        if wait_seconds:
            self.entered.set()
        return await SupervisorActor.watch_token_router_assignments(
            self, node_id, after_cursor, wait_seconds
        )

    async def wait_entered(self):
        await self.entered.wait()

    def finish_watch(self):
        self._token_router_orchestration._watch_epoch += "-changed"


@pytest.mark.asyncio
async def test_agent_heartbeat_preserves_ready_assets_during_long_poll_drain(
    supervisor_snapshot,
):
    source, _ = supervisor_snapshot
    store = source._token_router_store
    controller = source._token_router_orchestration
    fingerprint = "sha256:" + "a" * 64
    store.create(
        "router-a",
        {
            "logical_model": "logical",
            "tokenizer_asset_id": "asset-a",
            "tokenizer_asset_revision": "v1",
            "tokenizer_asset_fingerprint": fingerprint,
        },
    )
    controller.create_tokenizer_asset(
        {
            "asset_id": "asset-a",
            "origin": "shared_fs",
            "revision": "v1",
            "fingerprint": fingerprint,
            "source": {"type": "shared_fs", "path": "/assets/asset-a"},
        }
    )
    controller.register_node(
        {
            "node_id": "node-a",
            "advertise_host": "127.0.0.1",
            "port_range_start": 12080,
            "port_range_end": 12090,
            "max_instances": 5,
            "capabilities": {},
            "software_version": "test",
        }
    )
    controller.update_deployment(
        "router-a",
        {
            "management_mode": "managed",
            "desired_replicas": 1,
            "rollout": {"auto_failover": True},
        },
    )
    store.set_enabled("router-a", True)
    controller.router_enabled("router-a", True)
    binding = controller.list_tokenizer_asset_bindings(
        asset_id="asset-a", node_id="node-a"
    )[0]
    controller.report_tokenizer_asset_binding_status(
        "asset-a",
        "node-a",
        {
            "generation": binding["generation"],
            "observed_state": "ready",
            "observed_revision": "v1",
            "observed_fingerprint": fingerprint,
            "local_path": "/assets/asset-a",
        },
    )
    assignment = controller.list_assignments(router_uid="router-a")[0]

    pool = await xo.create_actor_pool(
        address=f"127.0.0.1:{get_next_port()}", n_process=0
    )
    watch = closing = heartbeat = None
    try:
        gateway = await xo.create_actor(
            SupervisorGateway, address=pool.external_address
        )
        agent = await xo.create_actor(
            AgentControl, store._db_path, address=pool.external_address
        )
        await gateway.select_supervisor(agent)
        await gateway.release_supervisor()
        initial = await gateway.watch_token_router_assignments("node-a", wait_seconds=0)
        watch = asyncio.create_task(
            gateway.watch_token_router_assignments("node-a", initial["cursor"], 60)
        )
        await asyncio.wait_for(agent.wait_entered(), 1)
        closing = asyncio.create_task(gateway.prepare_supervisor_switch(final=False))
        await asyncio.sleep(0.01)
        # Simulate a drain longer than the default 45-second offline window.
        with controller.nodes._connect() as connection:
            connection.execute(
                "UPDATE token_router_nodes SET last_seen_at = ? WHERE node_id = ?",
                (
                    (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
                    "node-a",
                ),
            )
        heartbeat = asyncio.create_task(
            gateway.heartbeat_token_router_node("node-a", {})
        )
        try:
            await asyncio.wait_for(asyncio.shield(heartbeat), 1)
        except asyncio.TimeoutError:
            pass
        assert not controller.sweep_nodes()
        await asyncio.wait_for(heartbeat, 1)
        assert controller.get_node("node-a")["connectivity_status"] == "online"
        assert (
            controller.list_tokenizer_asset_bindings(
                asset_id="asset-a", node_id="node-a"
            )[0]["observed_state"]
            == "ready"
        )
        assert (
            controller.list_assignments(router_uid="router-a")[0][
                "assignment_generation"
            ]
            == assignment["assignment_generation"]
        )
        assert not closing.done()
    finally:
        if watch is not None:
            await agent.finish_watch()
            await asyncio.wait_for(watch, 2)
        if closing is not None:
            await asyncio.wait_for(closing, 2)
        if heartbeat is not None:
            await gateway.release_supervisor()
            await asyncio.wait_for(heartbeat, 1)
        await pool.stop()


@pytest.fixture
async def restored_supervisor(supervisor_snapshot):
    source, worker = supervisor_snapshot
    snapshot = source.get_supervisor_snapshot()
    target = SupervisorActor(service_address="public:9999", standby=True)
    target._cache_tracker_ref = AsyncMock()
    target._schedule_autostart = MagicMock()
    target._relaunch_manager = MagicMock()
    await asyncio.wait_for(target.restore_supervisor(snapshot), 2)
    try:
        yield target, worker
    finally:
        await target.__pre_destroy__()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "controlnet", "worker_only"),
    [
        pytest.param(
            "stable-diffusion-xl-base-1.0", "zoe-depth", False, id="retained-zoe-depth"
        ),
        pytest.param(
            "stable-diffusion-xl-base-1.0", "canny-v2", True, id="worker-canny-v2"
        ),
        pytest.param("stable-diffusion-v1.5", "zoe-depth", True, id="worker-zoe-depth"),
    ],
)
async def test_image_versions_after_supervisor_activation(
    restored_supervisor,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    controlnet: str,
    worker_only: bool,
) -> None:
    import httpx
    from fastapi import FastAPI

    from ...api.restful_api import RESTfulAPI
    from ...api.routers import models
    from ...model.image import BUILTIN_IMAGE_MODELS, IMAGE_MODEL_DESCRIPTIONS
    from ..cache_tracker import CacheTrackerActor
    from ..worker import WorkerActor

    target, worker = restored_supervisor
    tracker = CacheTrackerActor()
    ref = target._cache_tracker_ref
    ref.record_model_version.side_effect = tracker.record_model_version
    ref.get_model_versions.side_effect = tracker.get_model_versions
    plain = {
        "model_version": "DeepDoc",
        "model_type": "image",
        "cache_status": True,
        "model_file_location": "/cache/DeepDoc",
        "model_revision": "retained-revision",
    }
    tracker.record_model_version(
        {"DeepDoc": [{**plain, "controlnet": "zoe-depth"}]}, worker.address
    )

    for name in ("DeepDoc", model_name):
        monkeypatch.setitem(
            IMAGE_MODEL_DESCRIPTIONS,
            name,
            [{**row, "cache_status": False} for row in IMAGE_MODEL_DESCRIPTIONS[name]],
        )

    family = BUILTIN_IMAGE_MODELS[model_name][0]
    template = (family.controlnet or [])[0]
    worker_family = family.copy(
        update={"controlnet": [template.copy(update={"model_name": controlnet})]}
    )
    [variant] = worker_family.to_version_info()
    version_id = f"{model_name}--{controlnet}"
    variant.update(
        cache_status=True,
        model_file_location=f"/cache/{version_id}",
        model_revision="worker-revision",
    )
    if not worker_only:
        tracker.record_model_version(
            {model_name: [{**variant, "model_type": "image"}]}, worker.address
        )

    await target.activate_supervisor()
    inventory_worker = WorkerActor.__new__(WorkerActor)
    inventory_worker.address = worker.address
    with monkeypatch.context() as worker_catalog:
        worker_catalog.setitem(
            IMAGE_MODEL_DESCRIPTIONS,
            model_name,
            [{**variant, "cache_status": worker_only}],
        )
        await inventory_worker._record_model_versions_best_effort(ref)
    ref.record_model_version.assert_awaited_with(ANY, worker.address)

    app = FastAPI()
    api = RESTfulAPI.__new__(RESTfulAPI)
    monkeypatch.setattr(api, "_supervisor_ref", target, raising=False)
    api._advanced_auth_service = api._auth_service = None
    api._router = app.router
    models.register_routes(api)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for name, row in (
            ("DeepDoc", plain),
            (
                model_name,
                {
                    **variant,
                    "model_version": version_id,
                    "model_type": "image",
                    "controlnet": controlnet,
                },
            ),
        ):
            response = await client.get(f"/v1/models/image/{name}/versions")
            [actual] = [
                version
                for version in response.raise_for_status().json()
                if version["model_version"] == row["model_version"]
            ]
            assert actual == {
                **row,
                "model_file_location": {worker.address: row["model_file_location"]},
            }


@pytest.mark.asyncio
async def test_image_versions_with_plain_and_controlnet_rows() -> None:
    name = "worker-image"
    genuine = {"model_version": f"{name}--zoe-depth", "controlnet": "zoe-depth"}
    plain = {"model_version": name, "controlnet": "zoe-depth"}
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._cache_tracker_ref = SimpleNamespace(
        get_model_versions=AsyncMock(return_value=[plain, genuine])
    )
    assert await supervisor.get_model_versions("image", name) == [
        {"model_version": name},
        genuine,
    ]
    assert plain["controlnet"] == "zoe-depth"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["MiniMax-H3-Image", "OCRia-1"])
async def test_image_versions_keep_controlnet_with_model_specific_id(name: str) -> None:
    from ...model.image import BUILTIN_IMAGE_MODELS

    sdxl = BUILTIN_IMAGE_MODELS["stable-diffusion-xl-base-1.0"][0]
    zoe = next(cn for cn in sdxl.controlnet or () if cn.model_name == "zoe-depth")
    family = BUILTIN_IMAGE_MODELS[name][0].copy(update={"controlnet": [zoe]})
    [row] = family.to_version_info()
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._cache_tracker_ref = SimpleNamespace(
        get_model_versions=AsyncMock(return_value=[row])
    )
    assert await supervisor.get_model_versions("image", name) == [
        {**row, "controlnet": "zoe-depth"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,policy,enabled",
    [
        ("vLLM", None, True),
        ("vllm", {"max_long": 1}, True),
        ("vLLM", False, False),
        ("vLLM", "false", False),
        ("SGLang", None, True),
        ("SGLang", "false", False),
        ("TRT-LLM", None, True),
        ("TRT-LLM", False, False),
        ("MLX", None, True),
        ("MLX", "false", False),
        ("Transformers", None, False),
        ("llama.cpp", True, False),
    ],
)
async def test_prefill_routing_survives_worker_replay_and_handoff(
    supervisor_snapshot, engine, policy, enabled
):
    from ..worker import WorkerActor

    source, worker = supervisor_snapshot
    owner = WorkerActor.__new__(WorkerActor)
    owner._model_uid_to_model_spec = {"model-rep0": {}, "model-rep1": {}}
    owner._model_uid_to_launch_args = {
        uid: {"model_engine": engine, "prefill_admission": policy}
        for uid in owner._model_uid_to_model_spec
    }
    from ..worker import ModelStatus

    expected = {0: frozenset(), 1: frozenset({"tools", "n"})}
    owner._model_uid_to_model_status = {
        uid: ModelStatus(inference_capabilities=expected[i])
        for i, uid in enumerate(owner._model_uid_to_model_spec)
    }
    worker.list_models.return_value = owner._model_uid_to_model_spec
    states = owner._get_running_replica_states()
    source._rebuild_worker_replica_state(worker, states)
    assert source._model_uid_to_replica_info["model"].prefill_routing is enabled
    snapshot = source.get_supervisor_snapshot()
    target = SupervisorActor(service_address="public:9999", standby=True)
    try:
        await target.restore_supervisor(snapshot)
        info = target._model_uid_to_replica_info["model"]
        assert info.active_replica_ids == [0, 1]
        assert info.prefill_routing is enabled
        models = {
            uid: SimpleNamespace(
                get_chat_prefill_load=AsyncMock(
                    return_value=(0, {"pending_prefill_tokens": pending}, None)
                ),
                reserve_chat_request=AsyncMock(return_value=True),
            )
            for uid, pending in (("model-rep0", 40000), ("model-rep1", 0))
        }
        worker.get_model.side_effect = lambda model_uid: models[model_uid]
        selected, reserved = await target.get_chat_model(
            "model", None, "cold", {"prefix_hint": "group", "messages": []}
        )
        assert selected is models["model-rep1" if enabled else "model-rep0"]
        assert reserved is enabled
    finally:
        await target.__pre_destroy__()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_restore_preserves_history_or_defaults_missing_v1_route(
    supervisor_snapshot, legacy
):
    source, _ = supervisor_snapshot
    newer_routes = {
        "_xavier_history_mapping": {"pd": [MagicMock(address="history:1234")]},
        "_lost_replica_workers": {("lost", 0): {"worker:1234"}},
        "_recovering_replicas": {("lost", 0): "worker:1234"},
    }
    for name, routes in newer_routes.items():
        setattr(source, name, routes)
    snapshot = source.get_supervisor_snapshot()
    if legacy:
        for name in newer_routes:
            del snapshot["routes"][name]
        snapshot.pop("prefill_routing", None)
    target = SupervisorActor(service_address="public:9999", standby=True)
    try:
        await target.restore_supervisor(snapshot)
        assert not target._model_uid_to_replica_info["model"].prefill_routing
        for name, routes in newer_routes.items():
            assert getattr(target, name) == ({} if legacy else routes)
        assert target._worker_status == source._worker_status
    finally:
        await target.__pre_destroy__()


@pytest.mark.asyncio
async def test_restore_normalizes_legacy_system_settings(
    supervisor_snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = supervisor_snapshot
    expected = system_settings_store.get_system_settings_from_environment(
        {"XINFERENCE_MODEL_DOWNLOAD_WORKERS": "6"}
    ).to_dict()
    source._system_settings = {**expected, "download_max_attempts": 2**64}
    apply = MagicMock()
    monkeypatch.setattr(system_settings_store, "apply_system_settings", apply)
    target = SupervisorActor(service_address="public:9999", standby=True)
    try:
        await target.restore_supervisor(source.get_supervisor_snapshot())
        assert target._system_settings == expected
        apply.assert_called_once()
        assert apply.call_args.args[0].to_dict() == expected
    finally:
        await target.__pre_destroy__()


@pytest.mark.asyncio
async def test_local_mode_survives_role_separation(supervisor_snapshot):
    source, worker = supervisor_snapshot
    source._local_deployment = True
    source._shared_worker_address = worker.address
    source._local_worker_address = worker.address
    assert source._has_inprocess_worker()
    target = SupervisorActor(service_address="public:9999", standby=True)
    try:
        await target.restore_supervisor(source.get_supervisor_snapshot())
        assert target.is_local_deployment()
        assert not target._has_inprocess_worker()
        assert not target._shares_model_registry(worker.address)
    finally:
        await target.__pre_destroy__()


def test_local_mode_honours_attached_workers(supervisor_snapshot):
    source, worker = supervisor_snapshot
    source._local_deployment = True
    source._local_worker_address = worker.address
    assert source.is_local_deployment()
    remote = MagicMock(address="remote:1234")
    source._worker_address_to_worker[remote.address] = remote
    assert not source.is_local_deployment()
    assert source._get_worker_ref_by_ip("remote") is remote
    del source._worker_address_to_worker[remote.address]
    assert source.is_local_deployment()


@pytest.mark.asyncio
@pytest.mark.parametrize("removal", ["graceful", "health"])
@pytest.mark.parametrize("placement", ["worker_ip", "replica_config"])
async def test_lost_local_worker_does_not_redirect_pinned_launches(
    supervisor_snapshot, monkeypatch, removal, placement
):
    source, initial = supervisor_snapshot
    source._local_deployment = True
    source._local_worker_address = initial.address
    workers = {initial.address: initial}
    restored = []

    def worker(address, models):
        ref = MagicMock(address=address)
        ref.worker_incarnation = AsyncMock(return_value=address + "-incarnation")
        ref.worker_handoff_ready = AsyncMock(return_value=True)
        ref.list_models = AsyncMock(return_value=models)
        ref.get_extension_resources = AsyncMock(return_value={"extensions": {}})
        ref.worker_handoff_process_identity = AsyncMock(return_value=None)
        ref.get_node_metadata = AsyncMock(return_value={})
        ref.get_gpu_allocation_status = AsyncMock(
            return_value={
                "total": [0],
                "allow_multi_replica_per_gpu": False,
                "models": {},
            }
        )
        workers[address] = ref
        return ref

    async def lookup(address, **kwargs):
        return workers[address]

    monkeypatch.setattr(supervisor_module.xo, "actor_ref", lookup)

    async def transfer(owner, old, new, abort=False):
        state = {name: {} for name in STATE_FIELDS}
        state["_model_uid_to_model"] = await old.list_models()
        snapshot = WorkerSnapshot(
            PROTOCOL_VERSION,
            old.address + "->" + new.address,
            old.address,
            new.address,
            "public:9999",
            await old.worker_incarnation(),
            await new.worker_incarnation(),
            1,
            [],
            state,
        )
        await owner.prepare_worker_handoff(snapshot, 10)
        if abort:
            await owner.abort_worker_handoff(snapshot.source, snapshot.ticket)
            return
        await owner.confirm_worker_handoff(snapshot.source, snapshot.ticket)
        await owner.commit_worker_handoff(snapshot)
        await owner.commit_worker_handoff(snapshot)  # A lost reply may be retried.

    async def restore(owner):
        target = SupervisorActor(service_address="public:9999", standby=True)
        target._status_guard_ref = None
        restored.append(target)
        await target.restore_supervisor(owner.get_supervisor_snapshot())
        target._upgrade_state.maintenance.pause()
        return target

    async def reject_missing_pin(owner, address):
        owner._choose_worker = AsyncMock(
            side_effect=AssertionError("Absent Worker pin was redirected")
        )
        owner._status_guard_ref = AsyncMock()
        with pytest.raises(ValueError, match="not in the cluster"):
            if placement == "worker_ip":
                await owner._launch_builtin_model(
                    "missing-worker-pin",
                    "qwen2.5-instruct",
                    None,
                    None,
                    None,
                    None,
                    "LLM",
                    worker_ip=address,
                )
            else:
                await owner._resolve_replica_config(
                    "missing-worker-pin",
                    1,
                    [ReplicaConfig(devices=[DeviceConfig(worker_ip=address)])],
                )
        owner._choose_worker.assert_not_awaited()
        owner._status_guard_ref.set_instance_info.assert_not_awaited()

    try:
        owner, local = source, initial
        missing = [initial.address]
        for address in ("local-first:1234", "local-second:1234"):
            successor = worker(address, {"model-rep0": {}})
            await transfer(owner, local, successor, abort=True)
            assert owner.is_local_deployment()
            await transfer(owner, local, successor)
            assert owner.is_local_deployment()
            owner = await restore(owner)
            assert owner.is_local_deployment()
            local = successor
            missing.append(local.address)

        remote = worker("remote:1234", {})
        owner._worker_address_to_worker[remote.address] = remote
        owner._ownership_registry().incarnations[
            remote.address
        ] = await remote.worker_incarnation()
        attached_successor = worker("remote-next:1234", {})
        await transfer(owner, remote, attached_successor)
        assert not owner.is_local_deployment()
        if removal == "graceful":
            await owner.remove_worker(
                local.address, incarnation=await local.worker_incarnation()
            )
        else:
            assert await owner._remove_dead_worker(local.address, local)
        for current in (owner, await restore(owner)):
            assert list(current._worker_address_to_worker) == [
                attached_successor.address
            ]
            for address in missing:
                await reject_missing_pin(current, address)
            assert not current.is_local_deployment()
        attached_successor.get_gpu_allocation_status.assert_not_awaited()
    finally:
        for target in reversed(restored):
            await target.__pre_destroy__()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["activate", "rollback"])
async def test_first_health_sweep_retains_live_worker(
    restored_supervisor, supervisor_snapshot, outcome
):
    target, worker = (
        restored_supervisor if outcome == "activate" else supervisor_snapshot
    )
    assert time.time() - target._worker_status[worker.address].update_time > 10
    target._worker_metadata[worker.address] = {"software_version": "cached-v1"}
    if outcome == "activate":
        await asyncio.wait_for(target.activate_supervisor(), 2)
    else:
        target.resume_supervisor()
    # Run the first health sweep before any new Worker heartbeat can arrive.
    target._remove_dead_worker = AsyncMock(return_value=False)

    class StopSweep(Exception):
        pass

    with patch(
        "xinference.core.supervisor.asyncio.sleep", AsyncMock(side_effect=StopSweep)
    ):
        with pytest.raises(StopSweep):
            await target._check_dead_nodes()
    target._remove_dead_worker.assert_not_awaited()
    assert target._worker_status[worker.address].failure_remaining_count == 1
    assert target._replica_model_uid_to_worker["model-rep0"] is worker


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_metadata", [False, True])
async def test_restored_worker_metadata_refresh_is_target_local(
    restored_supervisor, monkeypatch, cached_metadata
):
    target, worker = restored_supervisor
    monkeypatch.setattr(supervisor_module, "_WORKER_METADATA_RETRY_DELAYS", (0,))
    if cached_metadata:
        target._worker_metadata[worker.address] = {"software_version": "cached-v1"}
    await target.activate_supervisor()
    if cached_metadata:
        assert not target._worker_metadata_refresh_tasks
        worker.get_node_metadata.assert_not_awaited()
    else:
        task = target._worker_metadata_refresh_tasks[worker.address]
        await asyncio.wait_for(task, 2)
        assert target._worker_metadata[worker.address] == {
            "software_version": "worker-v1"
        }
        assert not target._worker_metadata_refresh_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("coordinator", ["present", "missing", "unregistered-worker"])
async def test_restore_validates_coordinators_separately(
    supervisor_snapshot, coordinator
):
    source, worker = supervisor_snapshot
    source._replica_model_uid_to_worker["model-rank0"] = worker
    snapshot = source.get_supervisor_snapshot()
    assert set(snapshot["replicas"]) == {"model-rep0"}
    assert snapshot["coordinators"] == {"model-rank0": worker.address}
    target = SupervisorActor(service_address="public:9999", standby=True)
    if coordinator == "missing":
        worker.get_model.side_effect = KeyError("model-rank0")
        with pytest.raises(KeyError, match="model-rank0"):
            await target.restore_supervisor(snapshot)
    elif coordinator == "unregistered-worker":
        snapshot["coordinators"]["model-rank0"] = "unknown:1234"
        with pytest.raises(RuntimeError, match="coordinator inventory changed"):
            await target.restore_supervisor(snapshot)
    else:
        await target.restore_supervisor(snapshot)
        assert target._replica_model_uid_to_worker["model-rank0"] is worker
        assert target._replica_model_uid_to_worker["model-rep0"] is worker
        worker.get_model.assert_awaited_once_with("model-rank0")


@pytest.mark.asyncio
async def test_router_age_is_preserved_until_target_selection(
    supervisor_snapshot, monkeypatch
):
    source, _ = supervisor_snapshot
    registry = source._token_router_registry
    for instance_id, age in (("online", 5), ("offline", 100)):
        registry.register("router", instance_id, {"endpoint": "http://runtime"})
        registry._instances[instance_id]["last_heartbeat"] -= age
    snapshot = source.get_supervisor_snapshot()
    ages = {
        key: snapshot["captured_at"] - value["last_heartbeat"]
        for key, value in snapshot["router_instances"].items()
    }
    target = SupervisorActor(service_address="public:9999", standby=True)
    await target.restore_supervisor(snapshot)
    target._cache_tracker_ref = AsyncMock()
    monkeypatch.setattr(
        "xinference.core.supervisor_upgrade.time.time",
        lambda: snapshot["captured_at"] + 120,
    )
    await target.prepare_supervisor_activation()
    assert target._token_router_registry.get("online")["online"] is True
    assert target._token_router_registry.get("offline")["online"] is False
    for key, age in ages.items():
        assert target._token_router_registry.get(key)[
            "heartbeat_age_seconds"
        ] == pytest.approx(age)


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_actor", [False, True])
async def test_legacy_snapshot_rebuilds_mixed_routes_before_switch(
    supervisor_snapshot, legacy_actor
):
    source, worker = supervisor_snapshot
    worker.list_models.return_value = {
        "model-rep0": {"model_engine": "TRT-LLM", "supports_chat_tools": True},
        "model-rep1": {"model_engine": "vLLM", "supports_chat_tools": True},
    }
    models = {}
    for i, uid in enumerate(worker.list_models.return_value):
        actor = SimpleNamespace(
            uid=uid.encode(),
            supports_chat_priority=AsyncMock(return_value=False),
            get_reasoning_capabilities=AsyncMock(return_value=b"{}"),
        )
        if not legacy_actor:
            actor.get_inference_capabilities = AsyncMock(
                return_value={"tools"} if i else set()
            )
        models[uid] = actor
    worker.get_model.side_effect = lambda model_uid: models[model_uid]
    source._rebuild_worker_replica_state(
        worker, [{"replica_model_uid": uid} for uid in models]
    )
    snapshot = source.get_supervisor_snapshot()
    snapshot.pop("replica_capabilities")
    target = SupervisorActor(service_address="public:9999", standby=True)
    try:
        await target.restore_supervisor(snapshot)
        worker.get_model.reset_mock()
        for _ in range(3):
            assert (
                await target.get_model("model", required_features=("tools",))
                is models["model-rep1"]
            )
        assert worker.get_model.await_count == 3
        if legacy_actor:
            assert (
                "prompt_logprobs"
                not in target._model_uid_to_replica_info["model"].replica_capabilities[
                    1
                ]
            )
    finally:
        await target.__pre_destroy__()
