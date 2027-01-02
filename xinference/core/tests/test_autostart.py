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
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xinference.core.autostart import (
    assistant_autostart_owner,
    normalize_launch_payload,
)
from xinference.core.supervisor import ReplicaInfo, SupervisorActor, WorkerStatus


class _DummySupervisor:
    _load_autostart_entries = SupervisorActor._load_autostart_entries
    upsert_autostart_model = SupervisorActor.upsert_autostart_model

    def __init__(self, entries):
        self._autostart_store_lock = asyncio.Lock()
        self._assistant_autostart_replacement = None
        self._launch_history_store = MagicMock()
        self._launch_history_store.list_autostart.return_value = entries

    async def _run_in_executor(self, func, *args):
        return func(*args)


class _DummyAutostartRunner:
    _autostart_one_model = SupervisorActor._autostart_one_model

    def __init__(self, model_status, attempts: int):
        self._model_status = model_status
        self._worker_address_to_worker = {"worker": object()}
        self._autostart_model_states = {
            "uid-1": {"attempts": attempts, "last_error": "previous failure"}
        }
        self.launched: list = []

    async def _get_autostart_model_status(self, model_uid: str):
        return self._model_status

    def _autostart_waiting_for_worker(self, launch):
        return False

    async def _launch_autostart_model(self, launch):
        self.launched.append(launch)
        return launch["model_uid"]


@pytest.mark.asyncio
async def test_autostart_status_falls_back_without_status_guard():
    class DummySupervisor:
        _get_autostart_model_status = SupervisorActor._get_autostart_model_status

        def __init__(self):
            self._status_guard_ref = None
            self._model_uid_to_replica_info = {"uid-1": object()}

    assert await DummySupervisor()._get_autostart_model_status("uid-1") == "READY"


@pytest.mark.asyncio
async def test_load_autostart_entries_reads_sqlite_store_and_normalizes():
    supervisor = _DummySupervisor(
        [
            {
                "priority": "5",
                "max_retries": "2",
                "retry_interval_seconds": "9",
                "launch": {
                    "model_name": "llama",
                    "model_uid": "uid-1",
                    "replica": "2",
                },
            }
        ]
    )

    entries = await supervisor._load_autostart_entries()

    assert entries == [
        {
            "enabled": True,
            "priority": 5,
            "max_retries": 2,
            "retry_interval_seconds": 9,
            "launch": {
                "model_name": "llama",
                "model_uid": "uid-1",
                "model_type": "LLM",
                "replica": 2,
            },
        }
    ]
    supervisor._launch_history_store.list_autostart.assert_called_once_with(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type,model_name,engine,placement",
    [
        ("embedding", "bge-small-en-v1.5", "sentence_transformers", {"n_gpu": None}),
        ("LLM", "qwen3.5", "llama.cpp", {"n_gpu": None}),
        ("LLM", "qwen3.5", "transformers", {"n_gpu": None}),
        ("LLM", "qwen3.5", "transformers", {}),
        ("LLM", "qwen3.5", "transformers", {"n_gpu": "auto"}),
        ("LLM", "qwen3.5", "transformers", {"n_gpu": 2}),
    ],
)
async def test_autostart_replays_gpu_placement(
    tmp_path, monkeypatch, model_type, model_name, engine, placement
):
    for db in ("LAUNCH_HISTORY", "DOWNLOAD_TASK", "TOKEN_ROUTER"):
        monkeypatch.setattr(
            f"xinference.core.supervisor.XINFERENCE_{db}_DB_PATH",
            str(tmp_path / f"{db}.db"),
        )
    launch = {
        "model_name": model_name,
        "model_uid": "uid-1",
        "model_type": model_type,
        "model_engine": engine,
        **placement,
    }
    supervisor = SupervisorActor(standby=True)
    supervisor._status_guard_ref = AsyncMock()
    supervisor._status_guard_ref.get_instance_info.return_value = []
    await supervisor.upsert_autostart_model({"launch": {**launch, "gpu_idx": None}})

    restarted = SupervisorActor(standby=True)
    (entry,) = await restarted._load_autostart_entries(for_launch=True)
    restarted._launch_builtin_model = AsyncMock()
    await restarted._launch_autostart_model(entry["launch"])

    call = restarted._launch_builtin_model.await_args
    assert call.kwargs["n_gpu"] == placement.get("n_gpu", "auto")
    assert entry["launch"] == launch


@pytest.mark.asyncio
async def test_replacing_assistant_autostart_waits_for_new_launch_config():
    old = {"launch": {"model_name": "llama", "model_uid": "assistant", "n_ctx": 32768}}
    other = {"launch": {"model_name": "llama", "model_uid": "other"}}
    supervisor = _DummySupervisor([old, other])
    supervisor._assistant_autostart_replacement = (
        "assistant",
        assistant_autostart_owner(normalize_launch_payload(old["launch"]), None),
    )
    supervisor._autostart_model_states = {}
    supervisor._schedule_autostart = MagicMock()
    supervisor.get_autostart_config = AsyncMock()

    assert len(await supervisor._load_autostart_entries()) == 2
    before = await supervisor._load_autostart_entries(for_launch=True)
    assert [entry["launch"]["model_uid"] for entry in before] == ["other"]

    updated = {"launch": {**old["launch"], "n_ctx": 24576}}

    def persist(entry, username):
        supervisor._launch_history_store.list_autostart.return_value = [entry, other]

    supervisor._launch_history_store.upsert_autostart.side_effect = persist
    await supervisor.upsert_autostart_model(updated)

    assert supervisor._assistant_autostart_replacement is None
    after = await supervisor._load_autostart_entries(for_launch=True)
    assert after[0]["launch"]["n_ctx"] == 24576
    supervisor._schedule_autostart.assert_called_once()


@pytest.mark.asyncio
async def test_reusing_a_model_pauses_only_the_dedicated_autostart(
    tmp_path, monkeypatch
):
    from xinference.core import assistant_settings
    from xinference.core import supervisor as supervisor_module
    from xinference.core.launch_history_store import LaunchHistoryStore

    launch = {
        "model_name": "qwen3.5",
        "model_engine": "llama.cpp",
        "model_format": "ggufv2",
        "model_size_in_billions": "0_8",
        "quantization": "Q4_K_M",
        "model_uid": "assistant",
        "model_type": "LLM",
        "worker_ip": "worker",
        "n_ctx": 65536,
    }
    database = str(tmp_path / "launch-history.db")
    store = LaunchHistoryStore(database)
    setup_id = "a" * 32
    store.claim_assistant_autostart(
        {"launch": launch, "priority": 42}, "owner", setup_id, False
    )
    store.upsert_autostart({"launch": {**launch, "model_uid": "shared"}}, "owner")
    settings = tmp_path / "system-settings.json"
    monkeypatch.setattr(
        supervisor_module, "XINFERENCE_SYSTEM_SETTINGS_PATH", str(settings)
    )
    supervisor = _DummySupervisor([])
    supervisor._launch_history_store = store
    supervisor._autostart_lock = asyncio.Lock()
    supervisor._autostart_model_states = {"assistant": {"status": "error"}}
    supervisor._autostart_model_is_active = AsyncMock(return_value=True)
    supervisor._schedule_autostart = MagicMock()

    async def terminate(model_uid, *, assistant_setup_id):
        assert model_uid == "assistant"
        assert assistant_setup_id == setup_id
        assert [
            entry["launch"]["model_uid"]
            for entry in await supervisor._load_autostart_entries(for_launch=True)
        ] == ["shared"]
        return True

    supervisor.terminate_model = AsyncMock(side_effect=terminate)
    await SupervisorActor.reconcile_assistant_default(
        supervisor, "assistant", "shared", setup_id
    )
    supervisor.terminate_model.assert_awaited_once_with(
        "assistant", assistant_setup_id=setup_id
    )
    saved = LaunchHistoryStore(database).list_autostart()
    assert len(saved) == 2
    assert saved[0]["launch"] == launch
    assert saved[0]["priority"] == 42 and saved[0]["created_by"] == "owner"
    assert not supervisor._autostart_model_states
    assert [
        entry["launch"]["model_uid"]
        for entry in await supervisor._load_autostart_entries(for_launch=True)
    ] == ["shared"]
    supervisor._autostart_model_is_active.return_value = False
    supervisor.get_autostart_config = AsyncMock()
    supervisor._assistant_autostart_replacement = ("assistant", f"setup:{setup_id}")
    new_id = "b" * 32
    updated = {**launch, "n_ctx": 32768}
    claim = {
        "launch": updated,
        "priority": 42,
        "_assistant_setup_id": new_id,
        "_assistant_previous_setup_id": setup_id,
        "_assistant_previous_launch": launch,
        "_assistant_keep_paused": True,
    }
    update = assistant_settings.update_assistant_preferences

    def interrupt_promotion(path, **changes):
        if changes.get("dedicated_setup_id") == new_id:
            raise OSError("interrupted after claim")
        update(path, **changes)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(
            assistant_settings, "update_assistant_preferences", interrupt_promotion
        )
        with pytest.raises(OSError, match="interrupted after claim"):
            await supervisor.upsert_autostart_model(claim, "owner")
        with pytest.raises(ValueError, match="Assistant setup changed"):
            await SupervisorActor.reconcile_assistant_default(
                supervisor, "assistant", None, setup_id
            )
        assert [
            entry["launch"]["model_uid"]
            for entry in await supervisor._load_autostart_entries(for_launch=True)
        ] == ["shared"]
    await supervisor.upsert_autostart_model(claim, "owner")
    with pytest.raises(ValueError, match="Assistant setup changed"):
        await SupervisorActor.reconcile_assistant_default(
            supervisor, "assistant", None, setup_id
        )
    supervisor._model_uid_to_replica_info = {}
    progress = await SupervisorActor.get_launch_builtin_model_progress_details(
        supervisor, "assistant", new_id
    )
    assert progress["replicas"] == []
    assert supervisor._assistant_autostart_replacement is None
    assert (
        assistant_settings.assistant_preferences(settings)["dedicated_setup_id"]
        == new_id
    )
    assert [
        entry["launch"]["model_uid"]
        for entry in await supervisor._load_autostart_entries(for_launch=True)
    ] == ["shared"]

    await SupervisorActor.reconcile_assistant_default(
        supervisor, "assistant", None, new_id
    )
    entries = await supervisor._load_autostart_entries(for_launch=True)
    assert entries[0]["launch"] == updated
    assert [entry["launch"]["model_uid"] for entry in entries] == [
        "assistant",
        "shared",
    ]
    assert supervisor._schedule_autostart.call_count == 3

    store.upsert_autostart({"launch": updated}, "ordinary")
    assistant_settings.update_assistant_preferences(settings, reuse_model_uid="shared")
    assert {
        entry["launch"]["model_uid"]
        for entry in await supervisor._load_autostart_entries(for_launch=True)
    } == {"assistant", "shared"}


@pytest.mark.asyncio
@pytest.mark.parametrize("target_uid", ["dedicated", "new-dedicated"])
async def test_entering_reuse_rejects_a_stale_default_binding(
    tmp_path, monkeypatch, target_uid
):
    from xinference.core import assistant_settings
    from xinference.core import supervisor as supervisor_module
    from xinference.core.launch_history_store import LaunchHistoryStore

    path = tmp_path / "system-settings.json"
    monkeypatch.setattr(supervisor_module, "XINFERENCE_SYSTEM_SETTINGS_PATH", str(path))
    old, new = "a" * 32, "b" * 32
    launch = {"model_name": "qwen3.5", "model_uid": "dedicated", "model_type": "LLM"}
    store = LaunchHistoryStore(str(tmp_path / "launch-history.db"))
    store.claim_assistant_autostart({"launch": launch}, "owner", old, False)
    supervisor = _DummySupervisor([])
    supervisor._launch_history_store = store
    supervisor._autostart_lock = asyncio.Lock()
    supervisor._autostart_model_states = {}
    supervisor._autostart_model_is_active = AsyncMock(return_value=False)
    supervisor.get_autostart_config = AsyncMock()
    supervisor._schedule_autostart = MagicMock()
    supervisor.terminate_model = AsyncMock(return_value=True)
    claim = {
        "launch": {**launch, "model_uid": target_uid, "n_ctx": 32768},
        "_assistant_setup_id": new,
        "_assistant_previous_setup_id": old,
        "_assistant_previous_launch": launch,
        "_assistant_keep_paused": False,
    }
    update = assistant_settings.update_assistant_preferences

    def interrupt_promotion(path, **changes):
        if changes.get("dedicated_setup_id") == new:
            raise OSError("interrupted after claim")
        update(path, **changes)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(
            assistant_settings, "update_assistant_preferences", interrupt_promotion
        )
        with pytest.raises(OSError, match="interrupted after claim"):
            await supervisor.upsert_autostart_model(claim, "owner")
        assert new in [
            entry.get("_assistant_setup_id") for entry in store.list_autostart()
        ]
        with pytest.raises(ValueError, match="Assistant setup changed"):
            await SupervisorActor.reconcile_assistant_default(
                supervisor, "dedicated", "shared", old
            )

    await supervisor.upsert_autostart_model(claim, "owner")
    with pytest.raises(ValueError, match="Assistant setup changed"):
        await SupervisorActor.reconcile_assistant_default(
            supervisor, "dedicated", "shared", old
        )
    supervisor.terminate_model.assert_not_awaited()
    assert assistant_settings.assistant_preferences(path).get("reuse_model_uid") is None

    await SupervisorActor.reconcile_assistant_default(
        supervisor, target_uid, "shared", new
    )
    supervisor.terminate_model.assert_awaited_once_with(
        target_uid, assistant_setup_id=new
    )
    await SupervisorActor.reconcile_assistant_default(supervisor, target_uid, None, new)
    assert assistant_settings.assistant_preferences(path)["reuse_model_uid"] is None


@pytest.mark.asyncio
async def test_remove_autostart_model_accepts_legacy_dot_segment_uid(tmp_path):
    from xinference.core.launch_history_store import LaunchHistoryStore

    uid = ".."
    launch = {"model_uid": uid, "model_name": "qwen3", "model_type": "LLM"}
    store = LaunchHistoryStore(str(tmp_path / "launch-history.db"))
    store.upsert_autostart({"launch": launch}, "owner")
    assert [entry["launch"]["model_uid"] for entry in store.list_autostart()] == [uid]

    supervisor = _DummySupervisor([])
    supervisor._launch_history_store = store
    supervisor._autostart_model_states = {}
    supervisor.get_autostart_model_summary = AsyncMock(return_value={"models": []})

    await SupervisorActor.remove_autostart_model(supervisor, uid)

    assert store.list_autostart() == []
    with pytest.raises(ValueError, match="model_uid"):
        normalize_launch_payload(launch)


@pytest.mark.asyncio
async def test_moving_the_dedicated_uid_keeps_reuse_and_both_reservations_paused(
    tmp_path, monkeypatch
):
    from xinference.core import assistant_settings
    from xinference.core import supervisor as supervisor_module
    from xinference.core.launch_history_store import LaunchHistoryStore

    database = str(tmp_path / "launch-history.db")
    path = tmp_path / "system-settings.json"
    monkeypatch.setattr(supervisor_module, "XINFERENCE_SYSTEM_SETTINGS_PATH", str(path))
    old, new = "a" * 32, "b" * 32
    launch = {"model_name": "qwen3.5", "model_uid": "dedicated", "model_type": "LLM"}
    moved = {**launch, "model_uid": "new-dedicated"}
    store = LaunchHistoryStore(database)
    store.claim_assistant_autostart({"launch": launch}, "owner", old, False)
    store.upsert_autostart({"launch": {**launch, "model_uid": "shared"}}, "owner")
    assistant_settings.update_assistant_preferences(
        path,
        reuse_model_uid="shared",
        dedicated_model_uid="dedicated",
        dedicated_setup_id=old,
    )

    def make_supervisor():
        supervisor = _DummySupervisor([])
        supervisor._launch_history_store = LaunchHistoryStore(database)
        supervisor._autostart_lock = asyncio.Lock()
        supervisor._autostart_model_states = {}
        supervisor._autostart_model_is_active = AsyncMock(return_value=False)
        supervisor.get_autostart_config = AsyncMock()
        supervisor.get_autostart_model_summary = AsyncMock()
        supervisor._schedule_autostart = MagicMock()
        return supervisor

    supervisor = make_supervisor()
    claim = {
        "launch": moved,
        "_assistant_setup_id": new,
        "_assistant_previous_setup_id": old,
        "_assistant_previous_launch": launch,
        "_assistant_keep_paused": True,
    }
    await supervisor.upsert_autostart_model(claim, "owner")
    supervisor = make_supervisor()  # Restart between claim and old-UID release.
    entries = await supervisor._load_autostart_entries(for_launch=True)
    assert [entry["launch"]["model_uid"] for entry in entries] == ["shared"]
    with pytest.raises(ValueError, match="Assistant setup changed"):
        await SupervisorActor.reconcile_assistant_default(
            supervisor, "dedicated", None, old
        )

    await supervisor.upsert_autostart_model(claim, "owner")
    await SupervisorActor.remove_autostart_model(
        supervisor, "dedicated", assistant_owner=f"setup:{old}"
    )
    prefs = assistant_settings.assistant_preferences(path)
    assert (
        prefs["reuse_model_uid"],
        prefs["dedicated_model_uid"],
        prefs["dedicated_setup_id"],
    ) == ("shared", "new-dedicated", new)
    assert prefs["pending_dedicated_setup_id"] is None
    supervisor = make_supervisor()
    assert [
        entry["launch"]["model_uid"]
        for entry in await supervisor._load_autostart_entries(for_launch=True)
    ] == ["shared"]
    with pytest.raises(ValueError, match="Assistant setup changed"):
        await SupervisorActor.reconcile_assistant_default(
            supervisor, "dedicated", None, old
        )
    await SupervisorActor.reconcile_assistant_default(
        supervisor, "new-dedicated", None, new
    )
    assert {
        entry["launch"]["model_uid"]
        for entry in await supervisor._load_autostart_entries(for_launch=True)
    } == {"new-dedicated", "shared"}


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False])
async def test_selecting_default_rearms_only_its_exhausted_autostart(
    tmp_path, monkeypatch, owned
):
    from xinference.core.assistant_settings import update_assistant_preferences
    from xinference.core.launch_history_store import LaunchHistoryStore

    path = tmp_path / "system-settings.json"
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_SYSTEM_SETTINGS_PATH", str(path)
    )
    model_uid, setup_id = "uid-1", "a" * 32
    entry = {
        "launch": {"model_name": "qwen3.5", "model_uid": model_uid},
        "max_retries": 2,
    }
    store = LaunchHistoryStore(str(tmp_path / "launch-history.db"))
    if owned:
        store.claim_assistant_autostart(entry, "owner", setup_id, False)
    else:
        store.upsert_autostart(entry, "owner")

    supervisor = _DummyAutostartRunner(model_status=None, attempts=2)
    supervisor._autostart_lock = asyncio.Lock()
    supervisor._autostart_store_lock = asyncio.Lock()
    supervisor._launch_history_store = store
    supervisor._run_in_executor = asyncio.to_thread
    supervisor._initial_model_launches = {}
    supervisor._schedule_autostart = MagicMock()
    supervisor.terminate_model = AsyncMock(return_value=False)
    supervisor._autostart_model_states["unrelated"] = {"attempts": 2}
    update_assistant_preferences(
        path, dedicated_model_uid=model_uid, dedicated_setup_id=setup_id
    )

    await SupervisorActor.reconcile_assistant_default(
        supervisor, model_uid, "shared", setup_id
    )
    await SupervisorActor.reconcile_assistant_default(
        supervisor, model_uid, None, setup_id
    )
    await supervisor._autostart_one_model(store.list_autostart()[0])

    assert [item["model_uid"] for item in supervisor.launched] == (
        [model_uid] if owned else []
    )
    assert supervisor._autostart_model_states["unrelated"] == {"attempts": 2}


@pytest.mark.asyncio
async def test_autostart_ready_model_resets_retry_attempts():
    supervisor = _DummyAutostartRunner(model_status="READY", attempts=3)
    entry = {
        "max_retries": 3,
        "retry_interval_seconds": 30,
        "launch": {"model_name": "llama", "model_uid": "uid-1"},
    }

    retry_delay = await supervisor._autostart_one_model(entry)

    assert retry_delay is None
    assert supervisor.launched == []
    assert supervisor._autostart_model_states["uid-1"] == {
        "attempts": 0,
        "status": "active",
        "message": "Model is already active.",
        "last_error": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_status", ["CREATING", "LOADING", "UPDATING", "TERMINATING"]
)
async def test_autostart_transitional_model_preserves_retry_attempts(model_status):
    supervisor = _DummyAutostartRunner(model_status=model_status, attempts=2)
    entry = {
        "max_retries": 3,
        "retry_interval_seconds": 30,
        "launch": {"model_name": "llama", "model_uid": "uid-1"},
    }

    retry_delay = await supervisor._autostart_one_model(entry)

    assert retry_delay == 30
    assert supervisor.launched == []
    assert supervisor._autostart_model_states["uid-1"] == {
        "attempts": 2,
        "status": "waiting_model",
        "message": f"Model is {model_status.lower()}.",
        "last_error": "previous failure",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("drain_status", ["unknown", "cancelled"])
async def test_autostart_waits_for_unfinished_replica_drain(drain_status):
    # An unfinished drain still owns the UID's cleanup; Autostart waits for it
    # without spending the retry budget.
    from xinference.core.supervisor import ManualReplicaDrain

    supervisor = _DummyAutostartRunner(model_status=None, attempts=1)
    supervisor._manual_replica_drains = {
        "uid-1": ManualReplicaDrain(
            "r1", 1, None, {}, None, status=drain_status  # type: ignore[arg-type]
        )
    }
    entry = {
        "max_retries": 3,
        "retry_interval_seconds": 30,
        "launch": {"model_name": "llama", "model_uid": "uid-1"},
    }

    retry_delay = await supervisor._autostart_one_model(entry)

    if drain_status == "cancelled":
        assert supervisor.launched == [entry["launch"]]
        return
    assert retry_delay == 30
    assert supervisor.launched == []
    state = supervisor._autostart_model_states["uid-1"]
    assert state["status"] == "waiting_model"
    assert state["attempts"] == 1
    assert "r1 of model uid-1 has not finished" in state["message"]


@pytest.mark.asyncio
async def test_autostart_waits_for_model_recovery():
    supervisor = _DummyAutostartRunner(model_status=None, attempts=1)
    supervisor._recovering_replicas = {("uid-1", 0): "worker-1"}
    supervisor._worker_address_to_worker = {"worker-1": MagicMock()}
    launch = {"model_name": "llama", "model_uid": "uid-1"}

    assert await supervisor._autostart_one_model({"launch": launch}) == 30

    assert supervisor.launched == []
    state = supervisor._autostart_model_states["uid-1"]
    assert state["status"] == "waiting_model"
    assert state["attempts"] == 1


class _DummyReplicaDeathSupervisor:
    mark_replica_dead = SupervisorActor.mark_replica_dead
    _clear_replica_model_gpu_memory = SupervisorActor._clear_replica_model_gpu_memory
    _invalidate_list_models_debounce_cache = (
        SupervisorActor._invalidate_list_models_debounce_cache
    )
    _get_model_uid_and_replica_index = staticmethod(
        SupervisorActor._get_model_uid_and_replica_index
    )
    _refresh_replica_scheduler = staticmethod(
        SupervisorActor._refresh_replica_scheduler
    )

    def __init__(self, remaining_after_evict: int):
        self._unexpected_down_replicas: dict = {}
        self._worker_model_gpu_memory: dict = {}
        self._worker_model_gpu_memory_update_time: dict = {}
        self._list_models_result_cache: dict = {}
        self._list_models_result_cache_time = 0.0
        self._list_models_cache_version = 0
        self._replica_model_uid_to_worker: dict = {"uid-1-rep0": object()}
        self._replica_model_uid_to_worker_shards: dict = {}
        self._model_uid_to_replica_info = {
            "uid-1": ReplicaInfo(replica=1, scheduler=iter([]), active_replica_ids=[0])
        }
        self._status_guard_ref = MagicMock()
        self._status_guard_ref.get_instance_info = AsyncMock(return_value=[])
        self._status_guard_ref.remove_replica_status = AsyncMock(
            return_value=remaining_after_evict
        )
        self._status_guard_ref.update_instance_info = AsyncMock()
        self.autostart_scheduled = False

    def _schedule_autostart(self, delay: float = 0.0):
        self.autostart_scheduled = True

    async def _cleanup_distributed_actors(self, base_uid, terminate_rank0_on_worker):
        return None


@pytest.mark.asyncio
async def test_mark_replica_dead_reschedules_autostart_on_last_replica():
    # A dead last replica must be handed back to Autostart, not left
    # TERMINATED forever.
    supervisor = _DummyReplicaDeathSupervisor(remaining_after_evict=0)

    await supervisor.mark_replica_dead("uid-1-rep0")

    assert supervisor.autostart_scheduled is True
    supervisor._status_guard_ref.update_instance_info.assert_called_once_with(
        "uid-1", {"status": "TERMINATED"}
    )


@pytest.mark.asyncio
async def test_mark_replica_dead_does_not_reschedule_autostart_when_degraded():
    # A healthy replica remains after eviction: the model stays READY and
    # Autostart, whose job is only to relaunch a fully-dead model, must not
    # be woken.
    supervisor = _DummyReplicaDeathSupervisor(remaining_after_evict=1)
    replica_info = supervisor._model_uid_to_replica_info["uid-1"]
    replica_info.active_replica_ids.append(1)
    replica_info.replica = 2

    await supervisor.mark_replica_dead("uid-1-rep0")

    assert supervisor.autostart_scheduled is False
    assert replica_info.active_replica_ids == [1]
    supervisor._status_guard_ref.update_instance_info.assert_called_once_with(
        "uid-1", {"replica": 1, "status": "READY"}
    )


@pytest.mark.asyncio
async def test_mark_replica_dead_ignores_retained_terminal_status_rows():
    # StatusGuard retains terminal rows for observability. They must not keep
    # the model READY after its last active replica is evicted.
    supervisor = _DummyReplicaDeathSupervisor(remaining_after_evict=1)

    await supervisor.mark_replica_dead("uid-1-rep0")

    assert supervisor.autostart_scheduled is True
    assert "uid-1" not in supervisor._model_uid_to_replica_info
    supervisor._status_guard_ref.update_instance_info.assert_called_once_with(
        "uid-1", {"status": "TERMINATED"}
    )


class _StopCheckLoop(Exception):
    """Breaks out of _check_dead_nodes' `while True` via its own sleep call."""


class _DummyDeadWorkerSupervisor:
    _ownership_registry = SupervisorActor._ownership_registry
    _remove_dead_worker = SupervisorActor._remove_dead_worker
    _clear_worker_model_gpu_memory = SupervisorActor._clear_worker_model_gpu_memory
    _discard_worker_metadata = SupervisorActor._discard_worker_metadata
    _invalidate_list_models_debounce_cache = (
        SupervisorActor._invalidate_list_models_debounce_cache
    )
    _get_model_uid_and_replica_index = staticmethod(
        SupervisorActor._get_model_uid_and_replica_index
    )
    _refresh_replica_scheduler = staticmethod(
        SupervisorActor._refresh_replica_scheduler
    )
    _record_unexpected_down_replicas = SupervisorActor._record_unexpected_down_replicas
    _mark_affected_replicas_terminated = (
        SupervisorActor._mark_affected_replicas_terminated
    )
    _reconcile_affected_model_statuses = (
        SupervisorActor._reconcile_affected_model_statuses
    )
    _remove_worker_from_replica_mappings = (
        SupervisorActor._remove_worker_from_replica_mappings
    )
    _finish_worker_recovery = SupervisorActor._finish_worker_recovery
    _handle_dead_worker = SupervisorActor._handle_dead_worker
    _check_dead_nodes = SupervisorActor._check_dead_nodes

    def __init__(self):
        worker_ref = MagicMock()
        worker_ref.address = "dead-worker:1000"
        # update_time far in the past trips the heartbeat-timeout branch on
        # the first loop iteration regardless of the real clock.
        self._worker_status = {
            "dead-worker:1000": WorkerStatus(
                update_time=0.0, failure_remaining_count=1, status={}
            )
        }
        self._worker_address_to_worker = {"dead-worker:1000": worker_ref}
        self._extension_worker_resources = {
            "dead-worker:1000": {"gpu_devices": [], "extensions": {}}
        }
        self._worker_metadata = {}
        self._worker_metadata_generation = {}
        self._worker_metadata_refresh_tasks = {}
        self._worker_model_gpu_memory = {"dead-worker:1000": {}}
        self._worker_model_gpu_memory_update_time = {"dead-worker:1000": 1.0}
        self._list_models_result_cache: dict = {}
        self._list_models_result_cache_time = 0.0
        self._list_models_cache_version = 0
        self._replica_model_uid_to_worker = {"uid-1-rep0": worker_ref}
        self._replica_model_uid_to_worker_shards: dict = {}
        self._model_uid_to_replica_info = {
            "uid-1": ReplicaInfo(replica=1, scheduler=iter([]), active_replica_ids=[0])
        }
        self._unexpected_down_replicas: dict = {}
        self._lost_replica_workers: dict = {}
        self._recovering_replicas: dict = {}
        self._status_guard_ref = MagicMock()
        self._status_guard_ref.get_instance_info = AsyncMock(return_value=[])
        self._status_guard_ref.update_replica_status = AsyncMock()
        self._status_guard_ref.update_instance_info = AsyncMock()
        self.autostart_scheduled = False

    def _schedule_autostart(self, delay: float = 0.0):
        self.autostart_scheduled = True


@pytest.mark.asyncio
async def test_check_dead_nodes_reschedules_autostart_on_heartbeat_timeout():
    # A worker going heartbeat-dead must relaunch its autostart-configured
    # models the same way mark_replica_dead's auto-recover-exhaustion path
    # does; previously only that path woke Autostart.
    supervisor = _DummyDeadWorkerSupervisor()

    with patch(
        "xinference.core.supervisor.asyncio.sleep",
        AsyncMock(side_effect=_StopCheckLoop),
    ):
        with pytest.raises(_StopCheckLoop):
            await supervisor._check_dead_nodes()

    assert supervisor.autostart_scheduled is True
    assert "dead-worker:1000" not in supervisor._worker_status
    assert "dead-worker:1000" not in supervisor._extension_worker_resources


@pytest.mark.asyncio
async def test_autostart_successful_launch_resets_retry_attempts():
    supervisor = _DummyAutostartRunner(model_status=None, attempts=2)
    launch = {"model_name": "llama", "model_uid": "uid-1"}
    entry = {
        "max_retries": 3,
        "retry_interval_seconds": 30,
        "launch": launch,
    }

    retry_delay = await supervisor._autostart_one_model(entry)

    assert retry_delay is None
    assert supervisor.launched == [launch]
    state = supervisor._autostart_model_states["uid-1"]
    assert state["attempts"] == 0
    assert state["status"] == "active"
    assert state["model_uid"] == "uid-1"
    assert state["message"] == "Model is ready."
    assert state["last_error"] is None
    assert isinstance(state["last_attempt_ts"], int)
    assert isinstance(state["last_started_ts"], int)


@pytest.mark.asyncio
async def test_public_launch_rejects_interpreter_but_trusted_autostart_replays_it():
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._launch_builtin_model = AsyncMock(return_value="model")
    with pytest.raises(ValueError, match="reserved for internal recovery"):
        await supervisor.launch_builtin_model(
            model_python_executable="/arbitrary/python"
        )
    supervisor._launch_builtin_model.assert_not_called()
    assert (
        await supervisor._launch_autostart_model(
            {
                "model_name": "test",
                "model_uid": "model",
                "model_python_executable": "/admin-selected/python",
            }
        )
        == "model"
    )
    assert (
        supervisor._launch_builtin_model.await_args.kwargs["model_python_executable"]
        == "/admin-selected/python"
    )


@pytest.mark.asyncio
async def test_trusted_autostart_interpreter_is_loaded_but_never_disclosed():
    from xinference.core.autostart import redact_autostart_model_entries

    supervisor = _DummySupervisor(
        [
            {
                "launch": {
                    "model_name": "test",
                    "model_python_executable": "/private/python",
                }
            }
        ]
    )
    entries = await supervisor._load_autostart_entries("ordinary")
    assert entries[0]["launch"]["model_python_executable"] == "/private/python"
    assert (
        "model_python_executable"
        not in redact_autostart_model_entries(entries)[0]["launch"]
    )
    assert entries[0]["launch"]["model_python_executable"] == "/private/python"


@pytest.mark.asyncio
async def test_autostart_rechecks_recovered_handoff_with_no_registered_workers(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from .. import worker_registry

    owner = SupervisorActor()
    journal = tmp_path / "ownership.json"
    source = "127.0.0.1:12001"
    target = "127.0.0.1:12002"
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        worker_registry,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, time=worker_registry.time.time),
    )
    registry = worker_registry.WorkerOwnership(journal)
    registry.set_pending(
        source,
        {
            "key": (1, "ticket", source, target, "supervisor", "old", "new", 1),
            "extensions": [],
            "models": ["counter"],
            "committed": False,
            "deadline": 110.0,
        },
    )
    owner._worker_ownership = worker_registry.WorkerOwnership(journal)
    owner._load_autostart_entries = AsyncMock(
        return_value=[
            {"launch": {"model_uid": "counter"}, "retry_interval_seconds": 10}
        ]
    )
    launch = AsyncMock()
    owner._launch_autostart_model = launch
    lookup = AsyncMock(side_effect=ConnectionRefusedError)
    monkeypatch.setattr(worker_registry.xo, "actor_ref", lookup)

    async def advance(delay):
        assert delay == 10
        assert owner._autostart_model_states["counter"]["message"] == (
            "Waiting for worker handoff."
        )
        lookup.assert_not_awaited()
        clock.now = 111.0

    owner._wait_for_autostart_wakeup = advance
    await asyncio.wait_for(owner._run_autostart_with_retries(0), 2)

    lookup.assert_awaited_once()
    launch.assert_not_awaited()
    assert owner._autostart_model_states["counter"]["message"] == (
        "Waiting for worker registration."
    )


@pytest.mark.asyncio
async def test_autostart_releases_committed_handoff_after_target_exit(
    tmp_path, monkeypatch
):
    import os
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import psutil

    from .. import worker_handoff, worker_registry

    namespace = ("test-boot", 123)
    monkeypatch.setattr(worker_handoff, "local_process_namespace", lambda: namespace)
    owner = SupervisorActor()
    source = "127.0.0.1:12001"
    registry = worker_registry.WorkerOwnership(tmp_path / "ownership.json")
    live_identity = [*namespace, os.getpid(), psutil.Process().create_time()]
    record = {
        "key": (1, "ticket", source, "127.0.0.1:12002", "supervisor", "old", "new", 1),
        "extensions": [],
        "models": ["counter"],
        "committed": True,
        "deadline": 0,
        "target_process": live_identity,
    }
    registry.set_pending(source, record)
    owner._worker_ownership = worker_registry.WorkerOwnership(registry.path)
    owner._status_guard_ref = None
    owner._worker_address_to_worker["healthy"] = object()
    launch = AsyncMock(return_value="counter")
    owner._launch_autostart_model = launch
    entry = {"launch": {"model_uid": "counter"}, "retry_interval_seconds": 10}

    assert await owner._autostart_one_model(entry) == 10
    assert owner._worker_ownership.protected(source)
    launch.assert_not_awaited()

    dead_identity = [*live_identity[:-1], live_identity[-1] - 1]
    owner._worker_ownership.set_pending(
        source, dict(record, target_process=dead_identity)
    )
    ref = SimpleNamespace(address=source)
    owner._worker_address_to_worker[source] = ref
    owner._replica_model_uid_to_worker["counter-rep0"] = ref
    replica_update = AsyncMock(side_effect=[TimeoutError("replica status"), None])
    model_update = AsyncMock(side_effect=[TimeoutError("model status"), None])
    owner._status_guard_ref = SimpleNamespace(
        get_instance_info=AsyncMock(return_value=[]),
        update_replica_status=replica_update,
        update_instance_info=model_update,
    )

    assert await owner._autostart_one_model(entry) == 10
    assert source in worker_registry.WorkerOwnership(registry.path).pending
    assert "counter-rep0" in owner._replica_model_uid_to_worker
    model_update.assert_not_awaited()

    assert await owner._autostart_one_model(entry) == 10
    assert source in worker_registry.WorkerOwnership(registry.path).pending
    assert "counter-rep0" not in owner._replica_model_uid_to_worker

    assert await owner._autostart_one_model(entry) == 10
    assert source not in worker_registry.WorkerOwnership(registry.path).pending
    assert replica_update.await_count == 2
    replica_update.assert_awaited_with("counter", 0, {"status": "TERMINATED"})
    assert model_update.await_count == 2
    model_update.assert_awaited_with("counter", {"replica": 0, "status": "TERMINATED"})
    assert await owner._autostart_one_model(entry) is None
    launch.assert_awaited_once_with(entry["launch"])


@pytest.mark.asyncio
async def test_health_check_releases_abandoned_handoff_without_autostart(
    tmp_path, monkeypatch
):
    import os

    import psutil

    from .. import worker_handoff, worker_registry

    namespace = ("test-boot", 123)
    monkeypatch.setattr(worker_handoff, "local_process_namespace", lambda: namespace)
    owner = SupervisorActor()
    owner._status_guard_ref = None
    # Use the ordinary synchronous scheduler interface without starting a task.
    owner._schedule_autostart = MagicMock()
    source = "127.0.0.1:12001"
    registry = worker_registry.WorkerOwnership(tmp_path / "ownership.json")
    registry.set_pending(
        source,
        {
            "key": (
                1,
                "ticket",
                source,
                "127.0.0.1:12002",
                "supervisor",
                "old",
                "new",
                1,
            ),
            "extensions": [],
            "models": [],
            "committed": True,
            "deadline": 0,
            "target_process": [
                *namespace,
                os.getpid(),
                psutil.Process().create_time() - 1,
            ],
        },
    )
    owner._worker_ownership = worker_registry.WorkerOwnership(registry.path)

    # Inspect the result after the whole iteration, including the wakeup.
    with patch(
        "xinference.core.supervisor.asyncio.sleep",
        AsyncMock(side_effect=_StopCheckLoop),
    ):
        with pytest.raises(_StopCheckLoop):
            await asyncio.wait_for(owner._check_dead_nodes(), 5)

    assert source not in worker_registry.WorkerOwnership(registry.path).pending
    owner._schedule_autostart.assert_called_once()


@pytest.mark.asyncio
async def test_hung_handoff_status_update_does_not_stop_other_worker_checks(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from .. import worker_handoff, worker_registry

    owner = SupervisorActor()
    source = "127.0.0.1:12001"
    other = "127.0.0.1:12003"
    second = "127.0.0.1:12004"
    ref = SimpleNamespace(address=other)
    owner._worker_address_to_worker[other] = ref
    owner._worker_status[other] = WorkerStatus(
        update_time=0.0, failure_remaining_count=1, status={}
    )
    owner._status_guard_ref = SimpleNamespace()
    owner._schedule_autostart = MagicMock()
    registry = worker_registry.WorkerOwnership(tmp_path / "ownership.json")
    registry.set_pending(
        source,
        {
            "key": (
                1,
                "ticket",
                source,
                "127.0.0.1:12002",
                "supervisor",
                "old",
                "new",
                1,
            ),
            "extensions": [],
            "models": ["counter"],
            "committed": True,
            "deadline": 0,
        },
    )
    registry.set_pending(
        second,
        dict(
            registry.pending[source],
            key=(1, "second", second, "127.0.0.1:12005", "supervisor", "a", "b", 1),
            models=["second"],
        ),
    )
    owner._worker_ownership = registry
    monkeypatch.setattr(worker_handoff, "worker_handoff_process_exited", lambda _: True)

    attempted = []
    cancelled = asyncio.Queue()
    blocked = asyncio.Event()

    async def update(model_uid, *args):
        attempted.append(model_uid)
        try:
            await blocked.wait()
        except asyncio.CancelledError:
            cancelled.put_nowait(model_uid)
            raise

    owner._status_guard_ref.update_instance_info = update

    # Shorten only the scans exercising cancellation. The final scan has to
    # persist both removals within a normal health-check budget.
    with monkeypatch.context() as timing:
        timing.setattr(worker_registry, "XINFERENCE_HEALTH_CHECK_TIMEOUT", 0.1)
        with patch(
            "xinference.core.supervisor.asyncio.sleep",
            AsyncMock(side_effect=_StopCheckLoop),
        ):
            with pytest.raises(_StopCheckLoop):
                await asyncio.wait_for(owner._check_dead_nodes(), 5)

        assert attempted == ["counter"]
        assert await asyncio.wait_for(cancelled.get(), 5) == "counter"
        assert other not in owner._worker_address_to_worker
        assert source in worker_registry.WorkerOwnership(registry.path).pending

        await owner._check_abandoned_worker_handoffs()
        assert attempted == ["counter", "second"]
        assert await asyncio.wait_for(cancelled.get(), 5) == "second"
        assert set(registry.pending) == {source, second}

    owner._status_guard_ref.update_instance_info = AsyncMock()
    await owner._check_abandoned_worker_handoffs()
    assert not worker_registry.WorkerOwnership(registry.path).pending


@pytest.mark.parametrize(
    "worker_ip",
    ["10.0.0.2", "10.0.0.2:30001", "fd00::2", "[fd00::2]:30002"],
)
def test_autostart_finds_worker_by_host_or_full_address(worker_ip):
    owner = MagicMock()
    owner._worker_ownership = None
    owner.is_local_deployment.return_value = False
    owner._worker_address_to_worker = {
        "10.0.0.2:30001": object(),
        "[fd00::2]:30002": object(),
    }

    launch = {"model_uid": "uid-1", "worker_ip": worker_ip}
    assert not SupervisorActor._autostart_waiting_for_worker(owner, launch)

    launch["worker_ip"] = "10.0.0.3:30001"
    assert SupervisorActor._autostart_waiting_for_worker(owner, launch)


@pytest.mark.asyncio
async def test_autostart_waits_for_every_configured_worker():
    owner = SupervisorActor()
    owner._status_guard_ref = None
    owner._worker_address_to_worker["10.0.0.2:30001"] = object()
    resolved = []

    async def launch(launch):
        resolved.append(owner._resolve_worker_addresses(launch["worker_ip"]))
        return launch["model_uid"]

    owner._launch_autostart_model = launch
    entry = {
        "max_retries": 1,
        "retry_interval_seconds": 30,
        "launch": {
            "model_uid": "uid-1",
            "worker_ip": "10.0.0.2:30001,10.0.0.3:30002",
        },
    }

    assert await owner._autostart_one_model(entry) is None
    state = owner._autostart_model_states["uid-1"]
    assert state["status"] == "waiting_worker"
    assert state["attempts"] == 0
    assert resolved == []

    owner._worker_address_to_worker["10.0.0.3:30002"] = object()
    assert await owner._autostart_one_model(entry) is None
    assert state["status"] == "active"
    assert resolved == [["10.0.0.2:30001", "10.0.0.3:30002"]]
