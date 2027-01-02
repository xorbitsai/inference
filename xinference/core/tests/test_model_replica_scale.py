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
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import xoscar as xo
from xoscar.backends.router import Router

from ..control_session import ControlContext, ControllerSession, ControlSessionRejected
from ..exceptions import DrainReplicaChanged, ModelNotReadyError, ScaleInNotStarted
from ..progress_tracker import ProgressTrackerActor
from ..realtime.protocol import RealtimeError
from ..replica_config import DeviceConfig, ReplicaConfig
from ..supervisor import (
    MANUAL_DRAIN_CACHE_FENCE,
    ReplicaCacheHandoff,
    ReplicaInfo,
    SupervisorActor,
)
from ..supervisor_control import SupervisorControl
from ..supervisor_upgrade import SupervisorMaintenance
from ..utils import build_replica_model_uid
from ..worker import ModelStatus, WorkerActor
from ..worker_handoff import PROTOCOL_VERSION, WorkerSnapshot


@pytest.mark.asyncio
async def test_autoscaling_ticks_get_distinct_controller_operation_ids():
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._initial_model_launches = {}
    supervisor._standby = False
    supervisor._model_replica_locks = {}
    supervisor._upgrade_state = SimpleNamespace(maintenance=SupervisorMaintenance())
    session = ControllerSession("cluster", "candidate", "boot", 1)
    control = SupervisorControl(
        supervisor, SimpleNamespace(session=session, validate=AsyncMock())
    )
    control.fence.ready = True
    supervisor._controller_control = control
    commands = []

    async def reconcile(owner, model_uid):
        commands.append(control.capture())

    supervisor._replica_autoscalers = {"demo": SimpleNamespace(reconcile=reconcile)}
    launch = ControlContext(session, "original-launch")
    with control.fence.local_scope(launch):
        await SupervisorActor.reconcile_autoscaled_replicas(supervisor, "demo")
        await SupervisorActor.reconcile_autoscaled_replicas(supervisor, "demo")
        assert control.capture() == launch
    assert all(command.session == session for command in commands)
    assert (
        len({launch.operation_id, *(command.operation_id for command in commands)}) == 3
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("target_id", "survivor_id"), [(0, 1), (1, 0), (1, 2), (2, 1)])
async def test_manual_drain_excludes_fixed_replica_then_deletes(target_id, survivor_id):
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._model_uid_to_replica_info = {"demo": supervisor._build_replica_info(2)}
    info = supervisor._model_uid_to_replica_info["demo"]
    info.active_replica_ids = sorted((target_id, survivor_id))
    supervisor._refresh_replica_scheduler(info)
    info.routing_keys["sticky"] = target_id
    supervisor._pd_model_mapping = {}
    supervisor._initial_model_launches = {}
    supervisor._model_replica_locks = {}
    supervisor._model_reload_tasks = {}
    supervisor._manual_replica_drains = {}
    supervisor._upgrade_state = SimpleNamespace(maintenance=SupervisorMaintenance())
    worker = object()
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid("demo", replica_id): worker
        for replica_id in info.active_replica_ids
    }
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )
    survivor = SimpleNamespace(reserve_chat_request=AsyncMock(return_value=True))
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(side_effect=[2, 0, 0]),
    )
    replicas = {target_id: target, survivor_id: survivor}
    supervisor._get_replica_model = AsyncMock(
        side_effect=lambda _uid, replica, **_: replicas[replica]
    )

    def terminate(model_uid, replica_id, **_):
        info.active_replica_ids.remove(replica_id)
        return 1

    supervisor._terminate_model_replica = AsyncMock(side_effect=terminate)

    with pytest.raises(ValueError, match="active target"):
        await supervisor.begin_manual_replica_drain("demo", 3, "r1")
    assert (await supervisor.begin_manual_replica_drain("demo", target_id, "r1"))[
        "status"
    ] == "draining"
    with pytest.raises(ValueError, match="different replica"):
        await supervisor.begin_manual_replica_drain("demo", survivor_id, "r1")
    for _ in range(4):
        assert await supervisor.get_model("demo") is survivor
    model, reserved = await supervisor.get_chat_model("demo", "sticky", "request")
    assert model is survivor and reserved
    with pytest.raises(ValueError, match="drain is in progress"):
        await supervisor.terminate_model_replica("demo", target_id)
    assert not await supervisor.confirm_manual_replica_drain("demo", target_id, "r1")
    supervisor._terminate_model_replica.assert_not_awaited()
    assert await supervisor.confirm_manual_replica_drain("demo", target_id, "r1")
    assert (
        await supervisor.terminate_drained_model_replica("demo", target_id, "r1") == 1
    )
    assert (
        await supervisor.terminate_drained_model_replica("demo", target_id, "r1") == 1
    )
    supervisor._terminate_model_replica.assert_awaited_once_with(
        "demo", target_id, drain=supervisor._manual_replica_drains["demo"]
    )
    assert supervisor._upgrade_state.maintenance.idle()


def _two_replica_drain_supervisor(target, peer_cache=True):
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._model_uid_to_replica_info = {"demo": supervisor._build_replica_info(2)}
    info = supervisor._model_uid_to_replica_info["demo"]
    info.active_replica_ids = [0, 1]
    supervisor._refresh_replica_scheduler(info)
    supervisor._pd_model_mapping = {}
    supervisor._initial_model_launches = {}
    supervisor._model_replica_locks = {}
    supervisor._model_reload_tasks = {}
    supervisor._manual_replica_drains = {}
    supervisor._upgrade_state = SimpleNamespace(maintenance=SupervisorMaintenance())
    supervisor._collective_manager_mapping = {
        "demo": SimpleNamespace(
            retire_rank=AsyncMock(), get_retired_ranks=AsyncMock(return_value=set())
        )
    }
    supervisor._block_tracker_mapping = (
        {"demo": SimpleNamespace(unregister_rank=AsyncMock())} if peer_cache else {}
    )
    worker = SimpleNamespace(
        get_drain_replica_tokens=AsyncMock(return_value={}),
        get_replica_drain_status=AsyncMock(return_value="READY"),
    )
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid("demo", replica_id): worker for replica_id in (0, 1)
    }
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )
    replicas = {0: SimpleNamespace(), 1: target}
    supervisor._get_replica_model = AsyncMock(
        side_effect=lambda _uid, replica, **_: replicas[replica]
    )

    def terminate(model_uid, replica_id, **_):
        info.active_replica_ids.remove(replica_id)
        return 1

    supervisor._terminate_model_replica = AsyncMock(side_effect=terminate)
    return supervisor


@pytest.mark.asyncio
async def test_manual_drain_waits_for_survivor_kv_leases_on_target():
    # The survivor still reads KV blocks that it leased from the idle target.
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(side_effect=[0, 2, 1, 0, 0, 0]),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    supervisor = _two_replica_drain_supervisor(target)

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert not await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    assert not await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.terminate_drained_model_replica("demo", 1, "r1") == 1

    # Starting the drain only checks that the target can fence. Every check
    # renews the fence, so no new lease can reach the target before it is
    # terminated.
    owner = supervisor._manual_replica_drains["demo"].fence_owner
    assert (
        target.fence_peer_cache_leases.await_args_list
        == [((0,),)] + [((MANUAL_DRAIN_CACHE_FENCE, owner),)] * 5
    )
    supervisor._terminate_model_replica.assert_awaited_once()


@pytest.mark.asyncio
async def test_manual_drain_does_not_delete_target_with_new_kv_leases():
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(side_effect=[0, 0, 1]),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    supervisor = _two_replica_drain_supervisor(target)

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    with pytest.raises(ValueError, match="no longer idle"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    supervisor._terminate_model_replica.assert_not_awaited()


@pytest.mark.asyncio
async def test_drained_xavier_rank_is_retired_before_deletion():
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    supervisor = _two_replica_drain_supervisor(target)
    calls = []

    async def retire_rank(rank):
        calls.append(("retire", rank))

    supervisor._collective_manager_mapping["demo"].retire_rank = retire_rank
    terminate = supervisor._terminate_model_replica.side_effect

    def record_terminate(model_uid, replica_id, **kwargs):
        calls.append(("terminate", replica_id))
        return terminate(model_uid, replica_id, **kwargs)

    supervisor._terminate_model_replica.side_effect = record_terminate

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.terminate_drained_model_replica("demo", 1, "r1") == 1
    # Replica 1 is Xavier rank 2; it is retired before the replica goes.
    assert calls == [("retire", 2), ("terminate", 1)]


class _RetainedCollectiveManager(xo.StatelessActor):
    """A collective manager from a release that cannot retire ranks."""

    async def unregister_rank(self, rank):
        pass

    async def register_rank(self, rank, address, update=False):
        pass


@pytest.mark.asyncio
async def test_drain_refuses_a_retained_manager_that_cannot_retire_ranks():
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        target = SimpleNamespace(
            fence_peer_cache_leases=AsyncMock(return_value=0),
            get_chat_routing_load=AsyncMock(return_value=0),
        )
        supervisor = _two_replica_drain_supervisor(target)
        supervisor._collective_manager_mapping["demo"] = await xo.create_actor(
            _RetainedCollectiveManager, address=pool.external_address, uid="old"
        )

        with pytest.raises(ValueError, match="relaunch the model"):
            await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        # Refused before any traffic moved off the fence-capable target.
        assert "demo" not in supervisor._manual_replica_drains
        assert supervisor._upgrade_state.maintenance.idle()
        assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [
            0,
            1,
        ]


@pytest.mark.asyncio
async def test_xavier_drain_refuses_a_worker_without_guarded_delete():
    target = SimpleNamespace(fence_peer_cache_leases=AsyncMock(return_value=0))
    supervisor = _two_replica_drain_supervisor(target)
    for uid in supervisor._replica_model_uid_to_worker:
        supervisor._replica_model_uid_to_worker[uid] = supervisor
    with pytest.raises(ValueError, match="Upgrade the Worker"):
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert "demo" not in supervisor._manual_replica_drains
    assert supervisor._upgrade_state.maintenance.idle()


@pytest.mark.asyncio
async def test_interrupted_rank_exclusion_keeps_the_deletion_retryable():
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    supervisor = _two_replica_drain_supervisor(target)
    paused, resume = asyncio.Event(), asyncio.Event()

    async def retire_rank(rank):
        paused.set()
        await resume.wait()

    supervisor._collective_manager_mapping["demo"].retire_rank = retire_rank
    supervisor._manual_drain_survivor_intact = AsyncMock(return_value=True)
    supervisor._manual_drain_target_removed = AsyncMock(return_value=False)

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    delete = asyncio.create_task(
        supervisor.terminate_drained_model_replica("demo", 1, "r1")
    )
    await asyncio.wait_for(paused.wait(), timeout=5)
    delete.cancel()
    with pytest.raises(asyncio.CancelledError):
        await delete
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == "unknown"
    supervisor._terminate_model_replica.assert_not_awaited()

    resume.set()
    assert await supervisor.terminate_drained_model_replica("demo", 1, "r1") == 1
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
        "succeeded"
    )
    assert supervisor._upgrade_state.maintenance.idle()


class _FencedTarget:
    """A target replica that applies the transfer actor's fence rules."""

    def __init__(self):
        self._rank = 2
        self.leases = 0
        self.stale_unlock = None  # (owner, released) of a delayed lift RPC

    async def fence_peer_cache_leases(self, seconds, owner=None):
        from ...model.llm.xavier.peer_fence import set_peer_fence

        if seconds <= 0 and self.stale_unlock and owner == self.stale_unlock[0]:
            await self.stale_unlock[1].wait()
        set_peer_fence(self, seconds, owner)
        return self.leases

    async def get_chat_routing_load(self):
        return 0

    def accepts_peer_lease(self):
        from ...model.llm.xavier.peer_fence import peer_lease_fenced

        return not peer_lease_fenced(self, "1:new")


@pytest.mark.asyncio
async def test_a_stale_unlock_cannot_open_a_later_drain_fence():
    target = _FencedTarget()
    supervisor = _two_replica_drain_supervisor(target)
    released = asyncio.Event()

    # The first drain is cancelled, and its unlock RPC is delayed.
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    target.stale_unlock = (
        supervisor._manual_replica_drains["demo"].fence_owner,
        released,
    )
    target.leases = 1
    assert not await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    await supervisor.cancel_manual_replica_drain("demo", 1, "r1")

    # A new drain of the same target fences it again and passes its checks.
    target.leases = 0
    await supervisor.begin_manual_replica_drain("demo", 1, "r2")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r2")
    paused, resume = asyncio.Event(), asyncio.Event()

    async def retire_rank(rank):
        paused.set()
        await resume.wait()

    supervisor._collective_manager_mapping["demo"].retire_rank = retire_rank
    delete = asyncio.create_task(
        supervisor.terminate_drained_model_replica("demo", 1, "r2")
    )
    await asyncio.wait_for(paused.wait(), timeout=5)
    # The old unlock arrives while DELETE runs.
    released.set()
    await asyncio.gather(*supervisor._manual_drain_fence_tasks)
    assert not target.accepts_peer_lease()

    resume.set()
    assert await delete == 1


class _FakeTransferActor(xo.StatelessActor):
    def __init__(self):
        super().__init__()
        self.meshes = []
        self.released_consumers = []

    def connect_full_mesh(self, prefix, world_addresses):
        self.meshes.append(world_addresses)

    def release_consumer_leases_v1(self, rank):
        self.released_consumers.append(rank)

    def get_state(self):
        return self.meshes, self.released_consumers


async def _create_xavier_drain_actors(address):
    from ...model.llm.xavier.block_tracker import BlockTracker
    from ...model.llm.xavier.collective_manager import CollectiveManager
    from ...model.llm.xavier.constants import DEFAULT_TRANSFER_ACTOR_UID

    tracker = await xo.create_actor(
        BlockTracker, address=address, uid=f"{BlockTracker.default_uid()}-demo"
    )
    manager = await xo.create_actor(
        CollectiveManager,
        "demo",
        address=address,
        uid=f"{CollectiveManager.default_uid()}-demo",
    )
    transfers = {}
    for rank in range(3):
        transfers[rank] = await xo.create_actor(
            _FakeTransferActor,
            address=address,
            uid=f"{DEFAULT_TRANSFER_ACTOR_UID}-{rank}",
        )
        await manager.register_rank(rank, address)
    return tracker, manager, transfers


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_first", [False, True])
@pytest.mark.parametrize("deleted", [0, 1])
async def test_survivor_recovers_after_either_replica_is_drained(deleted, reset_first):
    from ..worker import WorkerActor

    survivor = 1 - deleted
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = pool.external_address
        tracker, manager, transfers = await _create_xavier_drain_actors(address)

        target = SimpleNamespace(
            fence_peer_cache_leases=AsyncMock(return_value=0),
            get_chat_routing_load=AsyncMock(return_value=0),
        )
        supervisor = _two_replica_drain_supervisor(target)
        supervisor._block_tracker_mapping = {"demo": tracker}
        retire_attempts = []

        async def retire_rank(rank):
            retire_attempts.append(rank)
            if reset_first and len(retire_attempts) == 1:
                # Reset before the request reaches the manager.
                raise ConnectionResetError("reset")
            await manager.retire_rank(rank)

        supervisor._collective_manager_mapping = {
            "demo": SimpleNamespace(
                retire_rank=retire_rank,
                get_retired_ranks=manager.get_retired_ranks,
                unregister_rank=manager.unregister_rank,
                register_rank=manager.register_rank,
            )
        }
        supervisor._pd_roles = {}
        replicas = {deleted: target, survivor: SimpleNamespace()}
        supervisor._get_replica_model.side_effect = lambda _uid, replica, **_: replicas[
            replica
        ]
        terminate = supervisor._terminate_model_replica.side_effect

        async def destroy_target(model_uid, replica_id, **kwargs):
            await xo.destroy_actor(transfers.pop(replica_id + 1))
            return terminate(model_uid, replica_id, **kwargs)

        supervisor._terminate_model_replica.side_effect = destroy_target

        await supervisor.begin_manual_replica_drain("demo", deleted, "r1")
        assert await supervisor.confirm_manual_replica_drain("demo", deleted, "r1")
        if reset_first:
            with pytest.raises(ConnectionResetError):
                await supervisor.terminate_drained_model_replica("demo", deleted, "r1")
            # The target stays alive and the same drain ID can retry.
            assert deleted + 1 in transfers
            supervisor._terminate_model_replica.assert_not_awaited()
            drain = supervisor.get_manual_replica_drain("demo", deleted, "r1")
            assert drain["status"] == "unknown"
            supervisor._manual_drain_target_removed = AsyncMock(return_value=False)
        assert await supervisor.terminate_drained_model_replica("demo", deleted, "r1")

        # The survivor's worker recovers it through the real recovery path.
        replica_uid = build_replica_model_uid("demo", survivor)
        model = SimpleNamespace(start_transfer_for_vllm=AsyncMock())
        worker = SimpleNamespace(
            _model_uid_to_model={replica_uid: model},
            get_supervisor_ref=AsyncMock(return_value=supervisor),
            launch_builtin_model=AsyncMock(return_value=address),
            wait_for_load=AsyncMock(),
        )
        await WorkerActor.recover_model(
            worker,
            {
                "model_uid": replica_uid,
                "model_name": "demo",
                "xavier_config": {"rank": survivor + 1},
            },
        )

        worker.wait_for_load.assert_awaited_once_with(replica_uid)
        meshes, released = await transfers[survivor + 1].get_state()
        # The survivor serves locally instead of reconnecting the old mesh.
        assert meshes == []
        # Leases the removed replica held on the survivor were released.
        assert deleted + 1 in released
        assert await manager.get_retired_ranks() == {deleted + 1}


class _DrainLegacyReplica(xo.Actor):
    """A retained model actor from a release without the KV fence RPC."""

    async def get_chat_routing_load(self):
        return 0


@pytest.mark.asyncio
@pytest.mark.parametrize("xavier", [False, True])
async def test_manual_drain_with_a_retained_legacy_replica(xavier):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        target = await xo.create_actor(
            _DrainLegacyReplica, address=pool.external_address, uid="legacy"
        )
        supervisor = _two_replica_drain_supervisor(target, peer_cache=xavier)
        if not xavier:
            # Without peer caches there is nothing to fence.
            await supervisor.begin_manual_replica_drain("demo", 1, "r1")
            assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
            assert await supervisor.terminate_drained_model_replica("demo", 1, "r1")
            return
        with pytest.raises(ValueError, match="relaunch the model"):
            await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        # Refused before any traffic moved off the target.
        assert "demo" not in supervisor._manual_replica_drains
        assert supervisor._upgrade_state.maintenance.idle()


@pytest.mark.asyncio
async def test_cancelled_manual_drain_lifts_the_kv_lease_fence():
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=1),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    supervisor = _two_replica_drain_supervisor(target)

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    owner = supervisor._manual_replica_drains["demo"].fence_owner
    assert not await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    await supervisor.cancel_manual_replica_drain("demo", 1, "r1")
    await asyncio.gather(*supervisor._manual_drain_fence_tasks)
    assert target.fence_peer_cache_leases.await_args_list[-1] == ((0, owner),)
    assert supervisor._upgrade_state.maintenance.idle()


class _LegacyChatReplica(xo.Actor):
    def __init__(self, reply):
        self.reply = reply

    async def chat(self):
        return self.reply


class _CapacityChatReplica(_LegacyChatReplica):
    async def can_accept_chat_request(self):
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_peer", [True, False])
async def test_chat_affinity_preserves_retained_legacy_actors(monkeypatch, legacy_peer):
    from .. import supervisor as supervisor_module

    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        supervisor = SupervisorActor.__new__(SupervisorActor)
        supervisor._pd_model_mapping = {}
        info = supervisor._build_replica_info(2)
        supervisor._model_uid_to_replica_info = {"demo": info}
        models = [
            await xo.create_actor(
                replica_type,
                str(index),
                uid=f"chat-{index}",
                address=pool.external_address,
            )
            for index, replica_type in enumerate(
                (
                    _LegacyChatReplica,
                    _LegacyChatReplica if legacy_peer else _CapacityChatReplica,
                )
            )
        ]
        supervisor._replica_model_uid_to_worker = {
            build_replica_model_uid("demo", index): SimpleNamespace(
                get_model=AsyncMock(return_value=model)
            )
            for index, model in enumerate(models)
        }
        supervisor.describe_model = AsyncMock(
            return_value={"model_type": "LLM", "model_ability": ["chat"]}
        )
        assert (await supervisor.describe_running_model("demo"))[
            "supports_chat_session_affinity"
        ]
        for key, expected in (("retained", "0"), ("other", "1"), ("retained", "0")):
            model = await supervisor.get_model("demo", routing_key=key)
            assert await model.chat() == expected
        assert info.routing_keys["retained"] == 0
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_removed", [False, True])
async def test_chat_affinity_fails_over_after_worker_reports_oom(
    monkeypatch, status_removed
):
    async def post_create(self):
        pass

    monkeypatch.setattr(WorkerActor, "__post_create__", post_create)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        supervisor = SupervisorActor.__new__(SupervisorActor)
        supervisor._pd_model_mapping = {}
        info = supervisor._build_replica_info(2)
        supervisor._model_uid_to_replica_info = {"demo": info}
        workers = []
        for index in range(2):
            uid = build_replica_model_uid("demo", index)
            model = await xo.create_actor(
                _CapacityChatReplica, str(index), uid=uid, address=pool.external_address
            )
            worker_ref = await xo.create_actor(
                WorkerActor,
                "supervisor",
                None,
                pool,
                [],
                uid=f"worker-{index}",
                address=pool.external_address,
            )
            worker = pool._actors[worker_ref.uid]
            worker._model_uid_to_model[uid] = model
            worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
            worker._model_uid_to_status_token[uid] = "1" * 32
            workers.append(worker_ref)
        supervisor._replica_model_uid_to_worker = {
            build_replica_model_uid("demo", index): worker
            for index, worker in enumerate(workers)
        }
        assert (
            await (await supervisor.get_model("demo", routing_key="task")).chat() == "0"
        )
        uid = build_replica_model_uid("demo", 0)
        assert await workers[0].report_model_oom(
            uid, "1" * 32, f"Model actor is out of memory, model id: {uid}, error: test"
        )
        assert (await workers[0].get_model_status(uid)).model_state == "ready"
        if status_removed:
            supervisor.get_model_status = AsyncMock(return_value=None)
        assert (
            await (await supervisor.get_model("demo", routing_key="task")).chat() == "1"
        )
        assert info.routing_keys["task"] == 1
        pool._actors[workers[0].uid]._model_uid_to_model_status[uid].last_error = ""
        assert (
            await (await supervisor.get_model("demo", routing_key="task")).chat() == "1"
        )
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,error,last_error",
    [
        ("lookup", Exception("unexpected worker fault"), ""),
        ("lookup", Exception("unexpected worker fault"), "another diagnostic"),
        ("lookup", TypeError("unexpected worker fault"), "unexpected worker fault"),
        ("probe", AttributeError("missing internal field"), ""),
        ("lookup", asyncio.CancelledError(), ""),
        ("probe", asyncio.CancelledError(), ""),
    ],
)
async def test_chat_affinity_preserves_unrelated_errors(source, error, last_error):
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    supervisor._model_uid_to_replica_info = {"demo": supervisor._build_replica_info(2)}
    model = SimpleNamespace(can_accept_chat_request=AsyncMock(return_value=True))
    worker = SimpleNamespace(get_model=AsyncMock(return_value=model))
    if source == "lookup":
        worker.get_model.side_effect = error
    else:
        model.can_accept_chat_request.side_effect = error
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid("demo", 0): worker
    }
    supervisor.get_model_status = AsyncMock(
        return_value=ModelStatus(last_error=last_error)
    )
    with pytest.raises(type(error)):
        await supervisor.get_model("demo", routing_key="task")


@pytest.mark.asyncio
async def test_chat_affinity_keeps_the_replica_and_reassigns_after_failure():
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    info = supervisor._build_replica_info(3)
    supervisor._model_uid_to_replica_info = {"demo": info}
    models = [
        SimpleNamespace(can_accept_chat_request=AsyncMock(return_value=True))
        for _ in range(3)
    ]
    workers = [SimpleNamespace(get_model=AsyncMock(return_value=m)) for m in models]
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid("demo", i): worker for i, worker in enumerate(workers)
    }

    assert await supervisor.get_model("demo", routing_key="task-1") is models[0]
    assert await supervisor.get_model("demo", routing_key="task-2") is models[1]
    assert await supervisor.get_model("demo", routing_key="task-1") is models[0]
    assert await supervisor.get_model("demo") is models[2]
    assert await supervisor.get_model("demo") is models[0]
    models[0].can_accept_chat_request.return_value = False
    assert await supervisor.get_model("demo", routing_key="task-1") is models[1]
    workers[1].describe_model = AsyncMock(return_value={"model_family": "test"})
    assert await supervisor.describe_model(
        "demo", selected_replica_uid=build_replica_model_uid("demo", 1)
    ) == {"model_family": "test", "replica": 3}
    models[0].can_accept_chat_request.return_value = True
    assert await supervisor.get_model("demo", routing_key="task-1") is models[1]
    workers[1].get_model.side_effect = ModelNotReadyError("loading")
    assert await supervisor.get_model("demo", routing_key="task-1") is models[2]
    info.active_replica_ids.remove(2)
    supervisor._refresh_replica_scheduler(info)
    assert await supervisor.get_model("demo", routing_key="task-1") is models[0]


def _affinity_supervisor(replicas=2, model_uid="demo"):
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    info = supervisor._build_replica_info(replicas)
    supervisor._model_uid_to_replica_info = {model_uid: info}
    models = [
        SimpleNamespace(can_accept_chat_request=AsyncMock(return_value=True))
        for _ in range(replicas)
    ]
    workers = [SimpleNamespace(get_model=AsyncMock(return_value=m)) for m in models]
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid(model_uid, i): worker
        for i, worker in enumerate(workers)
    }
    return supervisor, info, models, workers


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_times_out", [False, True])
async def test_chat_affinity_probe_timeout_preserves_route(monkeypatch, peer_times_out):
    from .. import supervisor as supervisor_module

    monkeypatch.setattr(supervisor_module, "_AFFINITY_CAPACITY_TIMEOUT", 0.01)
    supervisor, info, models, _ = _affinity_supervisor()

    async def slow_probe():
        await asyncio.sleep(60)
        return True

    assert await supervisor.get_model("demo", routing_key="task") is models[0]
    models[0].can_accept_chat_request.side_effect = slow_probe
    if peer_times_out:
        models[1].can_accept_chat_request.side_effect = slow_probe
    expected = models[0] if peer_times_out else models[1]
    assert await supervisor.get_model("demo", routing_key="task") is expected
    assert info.routing_keys["task"] == 0
    models[0].can_accept_chat_request.side_effect = None
    assert await supervisor.get_model("demo", routing_key="task") is models[0]


@pytest.mark.asyncio
async def test_chat_affinity_all_busy_preserves_model_admission():
    supervisor, info, models, _ = _affinity_supervisor()
    for model in models:
        model.can_accept_chat_request.return_value = False
    assert await supervisor.get_model("demo", routing_key="task") is models[0]
    assert info.routing_keys["task"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize(
    "error,expected_status",
    [
        (ModelNotReadyError("loading"), 503),
        (RuntimeError("model stopped after failure"), 500),
        (ValueError("model is missing"), 404),
        (Exception("worker OOM diagnostic"), 500),
    ],
)
async def test_chat_affinity_all_unavailable_preserves_error(
    replicas, error, expected_status, caplog
):
    from fastapi import HTTPException

    from ...api.utils import require_chat_model

    model_uid = f"affinity-{replicas}-{type(error).__name__}"
    supervisor, _, _, workers = _affinity_supervisor(replicas, model_uid)
    for worker in workers:
        worker.get_model.side_effect = error
    supervisor.get_model_status = AsyncMock(
        return_value=ModelStatus(last_error=str(error))
    )
    report_error = AsyncMock()
    with pytest.raises(HTTPException) as caught:
        await require_chat_model(
            AsyncMock(return_value=supervisor),
            model_uid,
            report_error,
            routing_key="task",
            reservation_id="chat",
        )
    assert caught.value.status_code == expected_status
    if isinstance(error, ModelNotReadyError):
        report_error.assert_not_awaited()
    else:
        assert str(error) in caught.value.detail
        report_error.assert_awaited_once_with(model_uid, str(error))
        assert "Skipping unavailable chat replica" in caplog.text


@pytest.mark.asyncio
async def test_chat_affinity_spreads_displaced_sessions():
    supervisor, info, models, workers = _affinity_supervisor(3)
    info.routing_keys.update((f"task-{index}", 0) for index in range(6))
    workers[0].get_model.side_effect = ModelNotReadyError("reloading")
    selected = [
        await supervisor.get_model("demo", routing_key=f"task-{index}")
        for index in range(6)
    ]
    assert selected == [models[1], models[2]] * 3
    assert list(info.routing_keys.values()) == [1, 2] * 3


@pytest.mark.asyncio
async def test_chat_affinity_evicts_least_recently_used_key(monkeypatch):
    from .. import supervisor as supervisor_module

    monkeypatch.setattr(supervisor_module, "_MAX_ROUTING_KEYS_PER_MODEL", 3)
    supervisor, info, models, _ = _affinity_supervisor()
    for key in ("a", "b", "c", "a", "d"):
        await supervisor.get_model("demo", routing_key=key)
    assert list(info.routing_keys) == ["c", "a", "d"]
    assert await supervisor.get_model("demo", routing_key="b") is models[0]
    assert list(info.routing_keys) == ["a", "d", "b"]


@pytest.mark.asyncio
async def test_concurrent_first_calls_with_the_same_routing_key_share_a_replica():
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._pd_model_mapping = {}
    supervisor._model_uid_to_replica_info = {"demo": supervisor._build_replica_info(2)}
    entered = asyncio.Event()
    release = asyncio.Event()
    model = SimpleNamespace(can_accept_chat_request=AsyncMock(return_value=True))

    async def get_model(**kwargs):
        entered.set()
        await release.wait()
        return model

    other = SimpleNamespace(can_accept_chat_request=AsyncMock(return_value=True))
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid("demo", 0): SimpleNamespace(get_model=get_model),
        build_replica_model_uid("demo", 1): SimpleNamespace(
            get_model=AsyncMock(return_value=other)
        ),
    }
    first = asyncio.create_task(supervisor.get_model("demo", routing_key="shared"))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        second = asyncio.create_task(supervisor.get_model("demo", routing_key="shared"))
        await asyncio.sleep(0)
    finally:
        release.set()
    assert await asyncio.gather(first, second) == [model, model]


class _FakeStatusGuard:
    def __init__(self, model_uid: str, replica_uid: str = "demo-0"):
        self._statuses = {
            model_uid: [
                SimpleNamespace(
                    replica_id=0,
                    replica_model_uid=build_replica_model_uid(model_uid, 0),
                    worker_address="worker-0:9978",
                    status="READY",
                    created_ts=1,
                    error_message=None,
                    replica_uid=replica_uid,
                    gpu_idx=None,
                )
            ]
        }
        self.instance_updates: list = []

    async def get_replica_statuses(self, model_uid: str):
        return list(self._statuses.get(model_uid, []))

    async def update_replica_status(self, model_uid: str, replica_id: int, updates):
        statuses = self._statuses.setdefault(model_uid, [])
        for status in statuses:
            if status.replica_id == replica_id:
                for key, value in updates.items():
                    setattr(status, key, value)
                return
        statuses.append(
            SimpleNamespace(
                replica_id=replica_id,
                replica_model_uid=updates.get("replica_model_uid", ""),
                worker_address=updates.get("worker_address", ""),
                status=updates.get("status", "CREATING"),
                created_ts=updates.get("created_ts", 0),
                error_message=updates.get("error_message"),
                replica_uid=updates.get("replica_uid"),
                gpu_idx=updates.get("gpu_idx"),
            )
        )

    async def get_instance_info(self, model_uid: str):
        return [SimpleNamespace(instance_created_ts=1, n_worker=1)]

    async def update_instance_info(self, model_uid: str, updates):
        self.instance_updates.append((model_uid, updates))

    async def remove_replica_status(self, model_uid: str, replica_id: int):
        statuses = self._statuses.get(model_uid, [])
        self._statuses[model_uid] = [
            status for status in statuses if status.replica_id != replica_id
        ]
        return len(self._statuses[model_uid])


class _FakeScaleWorker:
    def __init__(
        self,
        address: str,
        launch_args,
        *,
        model_count: int = 0,
        total=(0,),
        models=None,
        allow_share: bool = True,
        launch_delay: float = 0,
    ):
        self.address = address
        self.launch_args = dict(launch_args)
        self.cache_enabled = False
        self.model_count = model_count
        self.total = list(total)
        self.models = models or {}
        self.allow_share = allow_share
        self.launch_delay = launch_delay
        self.launch_started = None
        self.continue_launch = None
        self.launches: list = []
        self.terminations: list[str] = []

    async def get_launch_args(self, model_uid: str):
        return dict(self.launch_args)

    async def get_model_reload_config(self, model_uid: str):
        return {"enabled": self.cache_enabled}

    async def get_model_count(self):
        return self.model_count

    async def get_gpu_allocation_status(self):
        return {
            "total": list(self.total),
            "models": self.models,
            "user_specified": {},
            "allow_multi_replica_per_gpu": self.allow_share,
        }

    async def launch_builtin_model(self, **kwargs):
        if isinstance(kwargs.get("n_gpu"), int) and kwargs["n_gpu"] <= 0:
            raise ValueError("The parameter `n_gpu` must be greater than 0")
        self.launches.append(kwargs)
        if self.launch_started is not None:
            self.launch_started.set()
        if self.continue_launch is not None:
            await self.continue_launch.wait()
        elif self.launch_delay:
            await asyncio.sleep(self.launch_delay)
        return "subpool"

    async def wait_for_load(self, model_uid: str):
        return None

    async def terminate_model(self, model_uid: str, **kwargs):
        self.terminations.append(model_uid)

    async def get_drain_replica_tokens(self, expected_replicas):
        return dict.fromkeys(expected_replicas, "expected")

    async def get_replica_drain_status(self, model_uid):
        return await self.get_model_launch_status(model_uid)

    async def terminate_drained_model(self, model_uid, tokens):
        await self.terminate_model(model_uid)


def _make_supervisor(workers, launch_args, replica_uid="demo-0"):
    model_uid = "demo"
    supervisor = SupervisorActor()
    supervisor.address = "supervisor:9999"
    supervisor._worker_address_to_worker = {
        worker.address: worker for worker in workers
    }
    supervisor._worker_status = {}
    supervisor._model_uid_to_replica_info = {
        model_uid: ReplicaInfo(
            replica=1,
            scheduler=itertools.cycle([0]),
            active_replica_ids=[0],
        )
    }
    supervisor._replica_model_uid_to_worker = {
        build_replica_model_uid(model_uid, 0): workers[0]
    }
    workers[0].launch_args = dict(launch_args)
    supervisor._status_guard_ref = _FakeStatusGuard(model_uid, replica_uid)
    supervisor._collective_manager_mapping = {}
    supervisor._block_tracker_mapping = {}
    return supervisor


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("autoscaling", [False, True])
async def test_inference_skips_loading_replica_during_launch(replay, autoscaling):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    ready_model = SimpleNamespace(can_accept_chat_request=AsyncMock(return_value=True))
    runtime = WorkerActor.__new__(WorkerActor)
    runtime._model_uid_to_model = {"demo-rep0": ready_model, "demo-rep1": object()}
    runtime._model_uid_to_model_status = {
        "demo-rep0": ModelStatus(model_state="ready"),
        "demo-rep1": ModelStatus(model_state="loading"),
    }
    worker.get_model = AsyncMock(side_effect=runtime.get_model)
    if autoscaling:
        supervisor._replica_autoscalers["demo"] = SimpleNamespace(
            draining=set(), should_avoid=lambda replica: False
        )
    loading, release = asyncio.Event(), asyncio.Event()

    async def wait_for_load(model_uid):
        if replay:
            supervisor._rebuild_worker_replica_state(
                worker,
                [{"replica_model_uid": uid} for uid in runtime._model_uid_to_model],
            )
        loading.set()
        await release.wait()
        runtime._model_uid_to_model_status[model_uid].model_state = "ready"

    worker.wait_for_load = wait_for_load
    task = None
    if replay:
        # The public API rejects manual scaling on autoscaled deployments.
        task = asyncio.create_task(supervisor._add_model_replica("demo"))
        await asyncio.wait_for(loading.wait(), 2)
    else:
        # Initial launches publish all replica IDs before their loads complete.
        supervisor._model_uid_to_replica_info["demo"] = supervisor._build_replica_info(
            2
        )
        supervisor._replica_model_uid_to_worker["demo-rep1"] = worker
    try:
        for _ in range(4):
            assert await supervisor.get_model("demo") is ready_model
        # Affinity and the metadata fallback must also preserve readiness.
        assert await supervisor.get_model("demo", routing_key="session") is ready_model
        assert await supervisor.get_model("demo", for_inference=False) is ready_model
        runtime._model_uid_to_model_status["demo-rep0"].model_state = "loading"
        worker.get_model.reset_mock()
        with pytest.raises(ModelNotReadyError):
            await supervisor.get_model("demo")
        assert worker.get_model.await_count == 2
    finally:
        release.set()
        if task is not None:
            await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ["demo-rep0", "demo-rep1"])
async def test_inference_fallback_skips_replica_that_starts_draining(held):
    # Replica 1 starts draining while the lookup of replica 0 (loading) or its
    # own lookup is pending; the request must fall through to replica 2.
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    runtime = WorkerActor.__new__(WorkerActor)
    runtime._model_uid_to_model = {f"demo-rep{i}": object() for i in range(3)}
    runtime._model_uid_to_model_status = {
        "demo-rep0": ModelStatus(model_state="loading"),
        "demo-rep1": ModelStatus(model_state="ready"),
        "demo-rep2": ModelStatus(model_state="ready"),
    }
    supervisor._model_uid_to_replica_info["demo"] = supervisor._build_replica_info(3)
    for uid in runtime._model_uid_to_model:
        supervisor._replica_model_uid_to_worker[uid] = worker
    state = SimpleNamespace(draining=set(), should_avoid=lambda replica: False)
    supervisor._replica_autoscalers["demo"] = state
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        if model_uid == held:
            entered.set()
            await release.wait()
        return runtime.get_model(model_uid)

    worker.get_model = get_model
    task = asyncio.create_task(supervisor.get_model("demo"))
    await asyncio.wait_for(entered.wait(), 2)
    state.draining.add(1)
    release.set()
    assert await asyncio.wait_for(task, 2) is runtime._model_uid_to_model["demo-rep2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["stop", "remove", "error"])
async def test_inference_fallback_rechecks_replica_after_lookup(change):
    # Replica 0 is loading and the lookup of replica 1 is pending. Replica 1
    # stops while draining, or is scaled down before its reply arrives: the
    # request falls through to replica 2. An error from a replica that is
    # still routable is raised as before.
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    runtime = WorkerActor.__new__(WorkerActor)
    runtime._model_uid_to_model = {f"demo-rep{i}": object() for i in range(3)}
    runtime._model_uid_to_model_status = {
        "demo-rep0": ModelStatus(model_state="loading"),
        "demo-rep1": ModelStatus(model_state="ready"),
        "demo-rep2": ModelStatus(model_state="ready"),
    }
    supervisor._model_uid_to_replica_info["demo"] = supervisor._build_replica_info(3)
    for uid in runtime._model_uid_to_model:
        supervisor._replica_model_uid_to_worker[uid] = worker
    state = SimpleNamespace(draining=set(), should_avoid=lambda replica: False)
    if change == "stop":
        # Manual scaling is rejected on autoscaled deployments.
        supervisor._replica_autoscalers["demo"] = state
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        if model_uid != "demo-rep1":
            return runtime.get_model(model_uid)
        if change == "remove":
            # The worker resolves the reference; the reply arrives after removal.
            ref = runtime.get_model(model_uid)
            entered.set()
            await release.wait()
            return ref
        entered.set()
        await release.wait()
        return runtime.get_model(model_uid)

    worker.get_model = get_model
    task = asyncio.create_task(supervisor.get_model("demo"))
    await asyncio.wait_for(entered.wait(), 2)
    status = runtime._model_uid_to_model_status["demo-rep1"]
    if change == "stop":
        state.draining.add(1)
        status.model_state = "stopping"
    elif change == "remove":
        await supervisor.terminate_model_replica("demo", 1)
        assert "demo-rep1" not in supervisor._replica_model_uid_to_worker
    else:
        status.model_state = "error"
    release.set()
    if change == "error":
        with pytest.raises(RuntimeError, match="error state"):
            await asyncio.wait_for(task, 2)
    else:
        model = await asyncio.wait_for(task, 2)
        assert model is runtime._model_uid_to_model["demo-rep2"]


def _make_fallback_supervisor():
    # Replica 1 is loading and replicas 0 and 2 are ready; the next request
    # starts at replica 1, so its fallback tries replica 2 and then replica 0.
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    runtime = WorkerActor.__new__(WorkerActor)
    runtime._model_uid_to_model = {f"demo-rep{i}": object() for i in range(3)}
    runtime._model_uid_to_model_status = {
        "demo-rep0": ModelStatus(model_state="ready"),
        "demo-rep1": ModelStatus(model_state="loading"),
        "demo-rep2": ModelStatus(model_state="ready"),
    }
    info = supervisor._build_replica_info(3)
    next(info.scheduler)
    supervisor._model_uid_to_replica_info["demo"] = info
    for uid in runtime._model_uid_to_model:
        supervisor._replica_model_uid_to_worker[uid] = worker
    return worker, supervisor, runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["stopping", "fallback_stopping", "transport"])
async def test_duplex_ticket_skips_unavailable_replica(failure):
    worker, supervisor, runtime = _make_fallback_supervisor()
    worker.get_model_status = AsyncMock(side_effect=runtime.get_model_status)
    worker.get_model = AsyncMock(side_effect=runtime.get_model)
    models = runtime._model_uid_to_model
    statuses = runtime._model_uid_to_model_status
    for uid in models:
        models[uid] = SimpleNamespace(
            get_realtime_endpoint=AsyncMock(return_value={"ticket": uid})
        )
    if failure == "stopping":
        statuses["demo-rep1"].model_state = "stopping"
        expected = "demo-rep2"
    else:
        statuses["demo-rep1"].model_state = "ready"
        models["demo-rep1"].get_realtime_endpoint.side_effect = RealtimeError(
            "capacity_exceeded", "Full", 1013
        )

        def fail_ticket(*args):
            if failure == "transport":
                raise ConnectionError()
            statuses["demo-rep2"].model_state = "stopping"
            raise RuntimeError("stopping")

        models["demo-rep2"].get_realtime_endpoint.side_effect = fail_ticket
        expected = "demo-rep0"
    descriptor = await supervisor.get_realtime_endpoint("demo", "user", "full_duplex")
    assert descriptor["ticket"] == expected
    assert next(supervisor._model_uid_to_replica_info["demo"].scheduler) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["lookup", "missing", "ticket", "drain", "removed"])
async def test_duplex_ticket_rechecks_after_each_rpc(change):
    worker, supervisor, runtime = _make_fallback_supervisor()
    old = SimpleNamespace(
        get_realtime_endpoint=AsyncMock(return_value={"ticket": "old"}),
        release_realtime_ticket=AsyncMock(),
    )
    runtime._model_uid_to_model["demo-rep2"] = old
    runtime._model_uid_to_model["demo-rep0"] = SimpleNamespace(
        get_realtime_endpoint=AsyncMock(return_value={"ticket": "ready"})
    )

    async def lookup(model_uid):
        model = runtime.get_model(model_uid)
        if model is old and change in ("lookup", "missing"):
            supervisor._replica_instances[("demo", 2)] = 42
            if change == "missing":
                raise ValueError("old model not found")
        return model

    async def issue(*args):
        if change == "drain":
            supervisor._manual_replica_drains["demo"] = SimpleNamespace(
                replica_id=2, status="draining"
            )
        elif change == "removed":
            del supervisor._replica_model_uid_to_worker["demo-rep2"]
            old.release_realtime_ticket.side_effect = ConnectionError()
        else:
            supervisor._replica_instances[("demo", 2)] = 42
        return {"ticket": "old"}

    worker.get_model = lookup
    old.get_realtime_endpoint.side_effect = issue
    descriptor = await supervisor.get_realtime_endpoint("demo", "user", "full_duplex")
    assert descriptor["ticket"] == "ready"
    if change in ("lookup", "missing"):
        old.get_realtime_endpoint.assert_not_awaited()
    else:
        old.release_realtime_ticket.assert_awaited_once_with("old")


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_again", [False, True])
async def test_duplex_retries_replaced_replica_once_after_siblings(replace_again):
    worker, supervisor, runtime = _make_fallback_supervisor()
    runtime._model_uid_to_model["demo-rep0"] = SimpleNamespace(
        get_realtime_endpoint=AsyncMock(
            side_effect=RealtimeError("capacity_exceeded", "Full", 1013)
        )
    )
    replacement = SimpleNamespace(
        get_realtime_endpoint=AsyncMock(return_value={"ticket": "new"})
    )
    lookups = []

    async def lookup(model_uid):
        lookups.append(model_uid)
        assert len(lookups) <= 4
        model = runtime.get_model(model_uid)
        if model_uid == "demo-rep2" and (model is not replacement or replace_again):
            supervisor._replica_instances[("demo", 2)] = len(lookups)
            runtime._model_uid_to_model[model_uid] = replacement
        return model

    worker.get_model = lookup
    request = supervisor.get_realtime_endpoint("demo", "user", "full_duplex")
    if replace_again:
        with pytest.raises(RealtimeError) as exc:
            await asyncio.wait_for(request, 2)
        assert exc.value.code == "capacity_exceeded"
        replacement.get_realtime_endpoint.assert_not_awaited()
    else:
        assert (await request)["ticket"] == "new"
        replacement.get_realtime_endpoint.assert_awaited_once_with(
            "user", "full_duplex"
        )
    assert lookups == ["demo-rep1", "demo-rep2", "demo-rep0", "demo-rep2"]


@pytest.mark.asyncio
async def test_inference_fallback_discards_reply_from_replaced_replica():
    # Replica 2 is removed and scaled up again on the same worker (same ID)
    # while the reply of its lookup is held. The old reference must not be
    # returned: the request falls through to replica 0.
    worker, supervisor, runtime = _make_fallback_supervisor()
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        ref = runtime.get_model(model_uid)
        if model_uid == "demo-rep2" and not entered.is_set():
            entered.set()
            await release.wait()
        return ref

    worker.get_model = get_model
    task = asyncio.create_task(supervisor.get_model("demo"))
    await asyncio.wait_for(entered.wait(), 2)
    removed = runtime._model_uid_to_model["demo-rep2"]
    await supervisor.terminate_model_replica("demo", 2)
    runtime._model_uid_to_model["demo-rep2"] = object()
    await supervisor.add_model_replica("demo")
    assert worker.launches[-1]["model_uid"] == "demo-rep2"
    assert supervisor._replica_model_uid_to_worker["demo-rep2"] is worker
    release.set()
    model = await asyncio.wait_for(task, 2)
    assert model is not removed
    assert model is runtime._model_uid_to_model["demo-rep0"]


@pytest.mark.asyncio
async def test_inference_fallback_skips_replica_stopping_during_scale_down():
    # A manual scale-down marks replica 2 stopping while its lookup is pending.
    # Its route stays published until the termination RPC returns, so the real
    # worker lookup raises RuntimeError: the request must reach replica 0.
    worker, supervisor, runtime = _make_fallback_supervisor()
    worker.get_model_status = AsyncMock(side_effect=runtime.get_model_status)
    entered, release = asyncio.Event(), asyncio.Event()
    marked, finish = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        if model_uid == "demo-rep2":
            entered.set()
            await release.wait()
        return runtime.get_model(model_uid)

    async def terminate_model(model_uid, **kwargs):
        runtime._model_uid_to_model_status[model_uid].model_state = "stopping"
        marked.set()
        await finish.wait()

    worker.get_model = get_model
    worker.terminate_model = terminate_model
    task = asyncio.create_task(supervisor.get_model("demo"))
    await asyncio.wait_for(entered.wait(), 2)
    scale_down = asyncio.create_task(supervisor.terminate_model_replica("demo", 2))
    await asyncio.wait_for(marked.wait(), 2)
    assert "demo-rep2" in supervisor._replica_model_uid_to_worker
    release.set()
    try:
        model = await asyncio.wait_for(task, 2)
        assert model is runtime._model_uid_to_model["demo-rep0"]
    finally:
        finish.set()
        await asyncio.wait_for(scale_down, 2)


@pytest.mark.asyncio
async def test_inference_fallback_drops_stopping_error_of_removed_replica():
    # Replica 2's stopping error is saved while its scale-down is in flight, and
    # the scale-down removes it during the lookup of replica 0, which is loading.
    # The request reports replica 0's loading error, not the removed replica's.
    worker, supervisor, runtime = _make_fallback_supervisor()
    runtime._model_uid_to_model_status["demo-rep0"].model_state = "loading"
    worker.get_model_status = AsyncMock(side_effect=runtime.get_model_status)
    entered, release = asyncio.Event(), asyncio.Event()
    marked, finish = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        if model_uid == "demo-rep0":
            entered.set()
            await release.wait()
        return runtime.get_model(model_uid)

    async def terminate_model(model_uid, **kwargs):
        runtime._model_uid_to_model_status[model_uid].model_state = "stopping"
        marked.set()
        await finish.wait()

    worker.get_model = get_model
    worker.terminate_model = terminate_model
    scale_down = asyncio.create_task(supervisor.terminate_model_replica("demo", 2))
    try:
        await asyncio.wait_for(marked.wait(), 2)
        task = asyncio.create_task(supervisor.get_model("demo"))
        await asyncio.wait_for(entered.wait(), 2)
        finish.set()
        await asyncio.wait_for(scale_down, 2)
        assert "demo-rep2" not in supervisor._replica_model_uid_to_worker
        release.set()
        with pytest.raises(ModelNotReadyError):
            await asyncio.wait_for(task, 2)
    finally:
        finish.set()
        release.set()
        await asyncio.gather(scale_down, return_exceptions=True)


async def _replay_during_held_lookup(worker, supervisor, runtime, replace, new_worker):
    # Hold replica 2's lookup reply after the worker obtained its reference,
    # then register the worker's inventory (all three replicas) again.
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        ref = runtime.get_model(model_uid)
        if model_uid == "demo-rep2" and not entered.is_set():
            entered.set()
            await release.wait()
        return ref

    worker.get_model = get_model
    task = asyncio.create_task(supervisor.get_model("demo"))
    await asyncio.wait_for(entered.wait(), 2)
    held = runtime._model_uid_to_model["demo-rep2"]
    if replace:
        runtime._model_uid_to_model["demo-rep2"] = object()
    registered = worker
    if new_worker:
        registered = _FakeScaleWorker(worker.address, worker.launch_args)
        registered.get_model = get_model
    await supervisor._restore_worker_inventory(
        registered,
        replica_states=[
            {"replica_model_uid": f"demo-rep{i}", "n_worker": 1, "shard": 0}
            for i in range(3)
        ],
        apply_filter=False,
    )
    assert supervisor._replica_model_uid_to_worker["demo-rep2"] is registered
    release.set()
    return held, await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("new_worker", [False, True])
async def test_inference_fallback_discards_reply_from_before_worker_registration(
    new_worker,
):
    # Replica 2's model actor is replaced and the worker (the same process, or
    # a new one at the same address) registers it again while the reply of the
    # lookup is held. The removed actor must not be returned.
    worker, supervisor, runtime = _make_fallback_supervisor()
    removed, model = await _replay_during_held_lookup(
        worker, supervisor, runtime, replace=True, new_worker=new_worker
    )
    assert model is not removed
    assert model is runtime._model_uid_to_model["demo-rep0"]


@pytest.mark.asyncio
async def test_inference_fallback_retries_replica_registered_during_lookup():
    # Only replica 2 is ready, and its registration replays while the lookup
    # reply is held. The reply is dropped, but the current instance is asked
    # once more, so the request is still served.
    worker, supervisor, runtime = _make_fallback_supervisor()
    runtime._model_uid_to_model_status["demo-rep0"].model_state = "loading"
    held, model = await _replay_during_held_lookup(
        worker, supervisor, runtime, replace=False, new_worker=False
    )
    assert model is held
    assert model is runtime._model_uid_to_model["demo-rep2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_state", "current_ready"),
    [("ready", True), ("ready", False), ("loading", True), ("error", True)],
)
async def test_inference_fallback_discards_result_from_previous_deployment(
    reply_state, current_ready
):
    # Replica 2's reply (a reference or an error) is held while the whole model
    # is terminated and launched again under the same UID on the same worker.
    # The held result is dropped and the new deployment's replica 2 is asked.
    worker, supervisor, runtime = _make_fallback_supervisor()
    runtime._model_uid_to_model_status["demo-rep2"].model_state = reply_state
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        # Resolve the old actor or readiness error before holding its reply.
        try:
            result = runtime.get_model(model_uid)
        except Exception as exc:
            result = exc
        if model_uid == "demo-rep2" and not entered.is_set():
            entered.set()
            await release.wait()
        if isinstance(result, Exception):
            raise result
        return result

    terminate = worker.terminate_model
    launch = worker.launch_builtin_model

    async def terminate_model(model_uid):
        await terminate(model_uid)
        runtime._model_uid_to_model.pop(model_uid)
        runtime._model_uid_to_model_status.pop(model_uid)

    async def launch_model(**kwargs):
        result = await launch(**kwargs)
        uid = kwargs["model_uid"]
        runtime._model_uid_to_model[uid] = object()
        runtime._model_uid_to_model_status[uid] = ModelStatus(
            model_state="ready" if uid == "demo-rep2" and current_ready else "loading"
        )
        return result

    worker.get_model = AsyncMock(side_effect=get_model)
    worker.terminate_model = terminate_model
    worker.launch_builtin_model = launch_model
    worker.resolve_download_hub = AsyncMock(return_value=None)
    supervisor._status_guard_ref.set_instance_info = AsyncMock()
    task = asyncio.create_task(supervisor.get_model("demo"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        removed = runtime._model_uid_to_model["demo-rep2"]
        old_info = supervisor._model_uid_to_replica_info["demo"]
        await supervisor.terminate_model("demo")
        # Run the real launch/admission path with in-process Worker RPCs.
        await supervisor._launch_builtin_model(
            model_uid="demo",
            model_name="qwen2.5-instruct",
            model_size_in_billions="0_5",
            model_format="pytorch",
            quantization="none",
            model_engine="vLLM",
            model_type="LLM",
            replica=3,
            n_gpu=None,
        )
        assert supervisor._model_uid_to_replica_info["demo"] is not old_info
        assert supervisor._replica_model_uid_to_worker["demo-rep2"] is worker
    finally:
        release.set()
    if current_ready:
        model = await asyncio.wait_for(task, 2)
        assert model is not removed
        assert model is runtime._model_uid_to_model["demo-rep2"]
    else:
        with pytest.raises(ModelNotReadyError):
            await asyncio.wait_for(task, 2)
    assert worker.get_model.await_count == 4  # 1, old 2, current 0, current 2


@pytest.mark.asyncio
async def test_inference_fallback_retries_loading_result_after_worker_registration():
    # Every replica is loading. Replica 2's ModelNotReadyError is held while it
    # becomes ready and the worker registers its inventory again. The held error
    # is dropped and the current instance of replica 2 is asked once more.
    worker, supervisor, runtime = _make_fallback_supervisor()
    for status in runtime._model_uid_to_model_status.values():
        status.model_state = "loading"
    entered, release = asyncio.Event(), asyncio.Event()

    async def get_model(model_uid):
        try:
            return runtime.get_model(model_uid)
        except ModelNotReadyError:
            if model_uid == "demo-rep2" and not entered.is_set():
                entered.set()
                await release.wait()
            raise

    worker.get_model = AsyncMock(side_effect=get_model)
    task = asyncio.create_task(supervisor.get_model("demo"))
    await asyncio.wait_for(entered.wait(), 2)
    runtime._model_uid_to_model_status["demo-rep2"].model_state = "ready"
    await supervisor._restore_worker_inventory(
        worker,
        replica_states=[
            {"replica_model_uid": f"demo-rep{i}", "n_worker": 1, "shard": 0}
            for i in range(3)
        ],
        apply_filter=False,
    )
    release.set()
    assert await asyncio.wait_for(task, 2) is runtime._model_uid_to_model["demo-rep2"]
    assert worker.get_model.await_count == 4


@pytest.mark.asyncio
async def test_assistant_stop_checks_the_current_launch_under_the_model_lock():
    worker = _FakeScaleWorker("worker-0:9978", {})
    supervisor = _make_supervisor([worker], worker.launch_args)
    setup_id = "a" * 32
    get_launch_args = worker.get_launch_args

    async def inspect_launch(model_uid):
        assert supervisor._get_model_replica_lock("demo").locked()
        return await get_launch_args(model_uid)

    worker.get_launch_args = inspect_launch
    supervisor._terminate_model = AsyncMock()
    assert not await supervisor.terminate_model("demo", assistant_setup_id=setup_id)
    supervisor._terminate_model.assert_not_awaited()
    worker.launch_args["_assistant_setup_id"] = setup_id
    assert await supervisor.terminate_model("demo", assistant_setup_id=setup_id)
    supervisor._terminate_model.assert_awaited_once_with("demo", False)


@pytest.mark.asyncio
async def test_progress_includes_unrouted_replica_until_real_load_completion():
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    tracker = ProgressTrackerActor()
    supervisor._progress_tracker = SimpleNamespace(
        get_progress_details=AsyncMock(side_effect=tracker.get_progress_details)
    )
    loading = asyncio.Event()
    ready = asyncio.Event()

    async def wait_for_load(model_uid):
        tracker.start(f"launching-{model_uid}")
        tracker.set_progress(f"launching-{model_uid}", 1.0)  # Old worker protocol.
        loading.set()
        await ready.wait()

    worker.wait_for_load = wait_for_load
    task = asyncio.create_task(supervisor.add_model_replica("demo"))
    try:
        await asyncio.wait_for(loading.wait(), timeout=2)
        result = await supervisor.get_launch_builtin_model_progress_details("demo")
        by_id = {replica["replica_id"]: replica for replica in result["replicas"]}
        assert set(by_id) == {0, 1}
        assert by_id[0]["progress"] == 1  # Expired ready record uses real status.
        assert by_id[1]["progress"] == 0.99
        assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]
        assert not task.done()
        ready.set()
        await asyncio.wait_for(task, timeout=2)
        result = await supervisor.get_launch_builtin_model_progress_details("demo")
        assert all(replica["progress"] == 1 for replica in result["replicas"])
        # An ordinary model that wins the UID can be READY, but it cannot
        # satisfy another launch's assistant reservation.
        from xinference.core.launch_history_store import AssistantAutostartConflict

        with pytest.raises(AssistantAutostartConflict, match="does not belong"):
            await supervisor.get_launch_builtin_model_progress_details("demo", "a" * 32)
        worker.launch_args["_assistant_setup_id"] = "a" * 32
        verified = await supervisor.get_launch_builtin_model_progress_details(
            "demo", "a" * 32
        )
        assert verified == {**result, "assistant_setup_verified": True}
        # Terminated/rolled back records are not added back by progress queries.
        await supervisor._status_guard_ref.update_replica_status(
            "demo", 2, {"replica_model_uid": "demo-rep2", "status": "TERMINATED"}
        )
        result = await supervisor.get_launch_builtin_model_progress_details("demo")
        assert {r["replica_id"] for r in result["replicas"]} == {0, 1}
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_scale_up_requests_get_distinct_replica_ids():
    launch_args = {"n_gpu": "auto", "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker(
        "worker-0:9978",
        launch_args,
        total=(0, 1),
        launch_delay=0.01,
    )
    supervisor = _make_supervisor([worker], launch_args)

    results = await asyncio.gather(
        supervisor.add_model_replica("demo"),
        supervisor.add_model_replica("demo"),
    )

    assert [result["replica_id"] for result in results] == [1, 2]
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [
        0,
        1,
        2,
    ]
    assert [launch["model_uid"] for launch in worker.launches] == [
        build_replica_model_uid("demo", 1),
        build_replica_model_uid("demo", 2),
    ]


@pytest.mark.asyncio
async def test_scale_up_multiple_replicas_overrides_engine_and_device():
    launch_args = {
        "model_engine": "transformers",
        "n_gpu": "auto",
        "gpu_idx": None,
        "n_worker": 1,
    }
    worker = _FakeScaleWorker("worker-0:9978", launch_args, total=(0, 1))
    supervisor = _make_supervisor([worker], launch_args)

    results = await supervisor.add_model_replicas(
        "demo", replica=2, model_engine="vllm", n_gpu=0
    )

    assert [result["replica_id"] for result in results] == [1, 2]
    assert [launch["model_engine"] for launch in worker.launches] == ["vllm", "vllm"]
    assert [launch["n_gpu"] for launch in worker.launches] == [None, None]


@pytest.mark.asyncio
async def test_scale_up_cpu_placement_normalizes_zero_gpu_count():
    launch_args = {"n_gpu": "auto", "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    config = ReplicaConfig(devices=[DeviceConfig(worker_ip=worker.address, n_gpu=0)])

    await supervisor.add_model_replica("demo", config)

    assert worker.launches[0]["n_gpu"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [("model_engine", "SGLang"), ("engine_config", {"context_length": 8192})],
)
@pytest.mark.parametrize("count", [1, 2])
async def test_scale_up_rejects_per_replica_engine_settings_before_any_launch(
    field, value, count
):
    launch_args = {"n_gpu": None, "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    config = ReplicaConfig(**{field: value})
    with pytest.raises(ValueError, match="explicit PD roles"):
        if count == 1:
            await supervisor.add_model_replica("demo", config)
        else:
            await supervisor.add_model_replicas(
                "demo", replica=2, replica_configs=[ReplicaConfig(), config]
            )
    assert worker.launches == []


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, "true"])
async def test_weight_cached_model_supports_scale_up(enabled):
    launch_args = {
        "n_worker": 1,
        "n_gpu": None,
        "model_engine": "vLLM",
        "enable_weight_cache": enabled,
    }
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    await supervisor.add_model_replica("demo")
    assert worker.launches[0]["enable_weight_cache"] == enabled


@pytest.mark.asyncio
async def test_native_scale_in_refusal_releases_reservation_before_retirement():
    worker = _FakeScaleWorker("worker:1234", {})
    owner = _make_supervisor([worker], {"xavier_config": {"native_scale_in": True}})
    cache = owner._xavier_cache_mapping["demo"] = SimpleNamespace(
        begin_scale_in=AsyncMock(return_value="lease"), release_scale_in=AsyncMock()
    )
    model = SimpleNamespace(
        preserve_replica_prefix_cache=AsyncMock(side_effect=RuntimeError("cache full"))
    )
    with pytest.raises(RuntimeError, match="cache full"):
        await owner._prepare_replica_cache_for_scale_in("demo", "demo-rep0", model)
    model.preserve_replica_prefix_cache.assert_awaited_once_with("lease")
    cache.release_scale_in.assert_awaited_once_with("lease")
    assert owner._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    assert not worker.terminations


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [True, False])
async def test_scale_in_releases_only_unclaimed_lease(rejected):
    worker = _FakeScaleWorker("worker-0:9978", {})
    supervisor = _make_supervisor([worker], {})
    cache = SimpleNamespace(
        address="store:1234", uid=b"cache", release_scale_in=AsyncMock()
    )
    supervisor._xavier_cache_mapping["demo"] = cache
    handoff = ReplicaCacheHandoff(cache, "lease", worker, "token")
    error = ScaleInNotStarted if rejected else asyncio.TimeoutError
    worker.terminate_scaled_in_model = AsyncMock(side_effect=error)
    with pytest.raises(error):
        await supervisor._terminate_model_replica("demo", 0, cache_handoff=handoff)
    await supervisor._release_replica_cache_scale_in(handoff)
    if not rejected:
        cache.release_scale_in.assert_not_awaited()
        model = SimpleNamespace(cancel_replica_drain=AsyncMock())
        worker.reconcile_scaled_in_model = AsyncMock(side_effect=["retiring", "ready"])
        assert not await supervisor._reconcile_replica_cache_scale_in(
            "demo", 0, model, handoff
        )
        cache.release_scale_in.assert_not_awaited()
        model.cancel_replica_drain.assert_not_awaited()
        assert await supervisor._reconcile_replica_cache_scale_in(
            "demo", 0, model, handoff
        )
        model.cancel_replica_drain.assert_awaited_once()
    cache.release_scale_in.assert_awaited_once_with("lease")
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
async def test_scale_in_rechecks_fenced_token_after_worker_replay(replace):
    uid = "demo-rep0"
    worker = _FakeScaleWorker("worker-0:9978", {})
    supervisor = _make_supervisor([worker], {})
    cache = SimpleNamespace(release_scale_in=AsyncMock())
    supervisor._xavier_cache_mapping["demo"] = cache
    model = SimpleNamespace(cancel_replica_drain=AsyncMock())
    runtime = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    runtime._model_uid_to_model[uid] = model
    runtime._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    token = runtime.get_drain_replica_tokens({uid: model})[uid]
    handoff = ReplicaCacheHandoff(cache, "lease", worker, token, True)

    async def replay(*args):
        reply = await runtime.reconcile_scaled_in_model(*args)
        assert reply == "ready"
        supervisor._rebuild_worker_replica_state(worker, [{"replica_model_uid": uid}])
        if replace:
            runtime._model_uid_to_model[uid] = object()
            runtime._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
        return reply

    worker.reconcile_scaled_in_model = replay
    assert not await supervisor._reconcile_replica_cache_scale_in(
        "demo", 0, model, handoff
    )
    model.cancel_replica_drain.assert_not_awaited()
    cache.release_scale_in.assert_not_awaited()
    worker.reconcile_scaled_in_model = runtime.reconcile_scaled_in_model
    assert await supervisor._reconcile_replica_cache_scale_in("demo", 0, model, handoff)
    if replace:
        model.cancel_replica_drain.assert_not_awaited()
    else:
        model.cancel_replica_drain.assert_awaited_once()
    cache.release_scale_in.assert_awaited_once_with("lease")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["live", "replaced", "rank_exit"])
async def test_controlled_scale_in_uses_worker_ticket(monkeypatch, case):
    from ..model import ModelActor
    from .test_control_session import setup_fence

    uid = "demo-rep0"
    launch = {"xavier_config": {"autoscaling_lmcache": True}}
    primary, rank = SimpleNamespace(returncode=None), SimpleNamespace(returncode=None)
    pools = {"primary": primary, "rank": rank}

    async def remove(address, *, force):
        pools.pop(address).returncode = -9

    runtime = WorkerActor(
        "supervisor:1234",
        None,
        SimpleNamespace(sub_processes=pools, remove_sub_pool=remove),
        [],
    )
    runtime.address, runtime.uid = "worker:1234", b"worker"
    runtime._control_fence, authority = setup_fence()
    runtime._lifecycle = runtime._control_fence.lifecycle
    await runtime.install_controller_session(authority.owner.to_dict())
    monkeypatch.setattr("xinference.core.worker._scale_in_children", lambda _: [])
    monkeypatch.setattr(runtime, "_remove_persisted_launch_args", Mock())
    runtime.get_launch_args = AsyncMock(return_value=launch)
    runtime._model_uid_to_launch_args[uid] = launch
    runtime._model_uid_to_addr[uid] = "primary"
    runtime._model_uid_to_subpool_addresses[uid] = set(pools)
    runtime._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    actor = runtime._model_uid_to_model[uid] = ModelActor.__new__(ModelActor)
    actor._model = SimpleNamespace(
        model_uid="demo", preserve_replica_prefix_cache=AsyncMock()
    )
    actor._model_state, actor._replica_idle_since = "ready", 0
    actor._replica_concurrency, actor._serve_count = 1, 0
    actor._request_limits = float("inf")
    owner = _make_supervisor([runtime], launch)
    control = owner._controller_control = SupervisorControl(
        owner, SimpleNamespace(session=authority.owner, validate=AsyncMock())
    )
    control.fence.ready = True
    owner._replica_model_uid_to_worker[uid] = control.worker(runtime)
    cache = owner._xavier_cache_mapping["demo"] = AsyncMock()
    cache.begin_scale_in.return_value = "lease"
    if case == "replaced":
        actor.scale_in_registration = AsyncMock(side_effect=["original", "replacement"])
        with pytest.raises(DrainReplicaChanged):
            await owner._reserve_replica_scale_in_drain("demo", uid, actor)
        assert not runtime._scale_in_drains
        cache.begin_scale_in.assert_not_awaited()
        return
    ticket = await owner._reserve_replica_scale_in_drain("demo", uid, actor)
    assert await actor.begin_replica_drain(0, ticket)
    handoff = await owner._prepare_replica_cache_for_scale_in(
        "demo", uid, actor, ticket
    )
    handoff.termination_dispatched = True
    assert not actor._can_accept_chat_request()
    owner._restore_scale_in_route = AsyncMock()
    owner._finalize_replica_termination = AsyncMock()
    runtime._drained_model_terminations[uid] = {uid: handoff.token}
    assert not await owner._reconcile_replica_cache_scale_in("demo", 0, actor, handoff)
    cache.release_scale_in.assert_not_awaited()
    owner._restore_scale_in_route.assert_not_awaited()
    runtime._drained_model_terminations.clear()
    if case == "rank_exit":
        settle = actor.settle_scale_in_drain

        async def lose_rank(ticket):
            pools.pop("rank").returncode = 1
            return await settle(ticket)

        actor.settle_scale_in_drain = lose_rank
    assert await owner._reconcile_replica_cache_scale_in("demo", 0, actor, handoff)
    assert not runtime._scale_in_drains
    cache.release_scale_in.assert_awaited_once_with("lease")
    if case == "rank_exit":
        assert primary.returncode is not None and not actor._can_accept_chat_request()
        owner._finalize_replica_termination.assert_awaited_once_with("demo", 0)
        owner._restore_scale_in_route.assert_not_awaited()
    else:
        assert actor._can_accept_chat_request()
        owner._restore_scale_in_route.assert_awaited_once()
        owner._finalize_replica_termination.assert_not_awaited()


@pytest.mark.asyncio
async def test_lost_export_reply_leaves_the_lease_with_the_ticket_owner():
    uid, ticket = "demo-rep0", ("reg", 1)
    worker = _FakeScaleWorker("worker:1234", {})
    owner = _make_supervisor([worker], {"xavier_config": {"autoscaling_lmcache": True}})
    cache = owner._xavier_cache_mapping["demo"] = SimpleNamespace(
        begin_scale_in=AsyncMock(return_value="lease"), release_scale_in=AsyncMock()
    )
    worker.prepare_scale_in_handoff = AsyncMock(return_value="token")
    model = SimpleNamespace(
        preserve_replica_prefix_cache=AsyncMock(
            side_effect=ConnectionError("lost reply")
        )
    )
    with pytest.raises(ConnectionError, match="lost reply"):
        await owner._prepare_replica_cache_for_scale_in("demo", uid, model, ticket)
    worker.prepare_scale_in_handoff.assert_awaited_once_with(
        uid, model, ticket, cache, "lease"
    )
    model.preserve_replica_prefix_cache.assert_awaited_once_with("lease", ticket, cache)
    cache.release_scale_in.assert_not_awaited()


@pytest.mark.asyncio
async def test_scale_in_reconciles_missing_route_only_for_original_registration():
    uid = "demo-rep1"
    worker = _FakeScaleWorker("worker-0:9978", {})
    supervisor = _make_supervisor([worker], {})
    registry = supervisor._ownership_registry()
    registry.incarnations[worker.address] = "boot"
    cache = SimpleNamespace(release_scale_in=AsyncMock())
    supervisor._xavier_cache_mapping["demo"] = cache
    ticket = ("original", 1)
    model = SimpleNamespace(
        settle_scale_in_drain=AsyncMock(),
        scale_in_registration=AsyncMock(return_value=ticket[0]),
    )
    handoff = ReplicaCacheHandoff(
        cache, "lease", worker, "token", True, drain_ticket=ticket
    )
    runtime = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    runtime._model_uid_to_model[uid] = model
    status = runtime._model_uid_to_model_status[uid] = ModelStatus(
        model_state="ready", drain_instance="token"
    )
    worker.reconcile_scaled_in_model = runtime.reconcile_scaled_in_model
    # Exercise the Supervisor side of the Worker handoff contract.
    worker.release_scale_in_drain = AsyncMock(side_effect=asyncio.TimeoutError)
    worker.get_drain_replica_tokens = AsyncMock(
        side_effect=[asyncio.TimeoutError(), {}, {}]
    )
    row = {"replica_model_uid": uid}
    inventory = {"incarnation": "other", "replicas": [row], "unsupported": []}
    worker.controller_inventory = AsyncMock(return_value=inventory)
    supervisor._rebuild_worker_status_guard_state = AsyncMock()

    async def reconcile():
        return await supervisor._reconcile_replica_cache_scale_in(
            "demo", 1, model, handoff
        )

    assert not await reconcile()
    assert handoff.termination_dispatched and status.drain_instance == "token"
    assert uid not in supervisor._replica_model_uid_to_worker
    cache.release_scale_in.assert_not_awaited()
    worker.release_scale_in_drain.side_effect = None
    async with registry.lock(worker.address):
        with pytest.raises(ModelNotReadyError):
            await reconcile()
    with pytest.raises(DrainReplicaChanged):
        await reconcile()
    inventory["incarnation"] = "boot"
    model.scale_in_registration.return_value = "replacement"
    await supervisor._restore_scale_in_route("demo", 1, worker, model, ticket)
    assert uid not in supervisor._replica_model_uid_to_worker
    worker.get_drain_replica_tokens.assert_not_awaited()
    cache.release_scale_in.assert_not_awaited()
    model.scale_in_registration.return_value = ticket[0]
    with pytest.raises(asyncio.TimeoutError):
        await reconcile()
    assert (
        not status.drain_instance and uid not in supervisor._replica_model_uid_to_worker
    )
    supervisor._rebuild_worker_status_guard_state.side_effect = [TimeoutError(), None]
    with pytest.raises(TimeoutError):
        await reconcile()
    assert uid not in supervisor._replica_model_uid_to_worker
    worker.release_scale_in_drain.assert_awaited_with(uid, model, ticket)
    assert await reconcile()
    model.settle_scale_in_drain.assert_not_awaited()
    worker.get_drain_replica_tokens.assert_awaited_with(
        {uid: model}, drain_ticket=ticket, validate_only=True
    )
    assert supervisor._replica_model_uid_to_worker[uid] is worker
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0, 1]
    assert supervisor._rebuild_worker_status_guard_state.await_count == 3
    supervisor._rebuild_worker_status_guard_state.assert_awaited_with(
        worker.address, [row], replica_count=2
    )
    # The Worker owns the lease. There is no Supervisor release.
    cache.release_scale_in.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        "ready",
        "retired",
        "gone",
        "omission",
        "late_ready",
        "replay",
        "gone_replay",
        "repair",
        "lost_again",
        "late_omission",
        "late_eviction",
        "partition",
        "no_drain",
        "term",
        "late",
        "failed",
        "fenced",
    ],
)
async def test_scale_in_last_sibling_dies_while_donor_is_withheld(outcome, monkeypatch):
    sibling, donor = [_FakeScaleWorker(f"worker-{i}:9978", {}) for i in (0, 1)]
    owner = _make_supervisor([sibling, donor], {})
    info = owner._model_uid_to_replica_info["demo"] = owner._build_replica_info(2)
    uid, ticket = "demo-rep1", ("reg", 1)
    info.replica_to_worker_refs.update({0: [sibling], 1: [donor]})
    owner._replica_model_uid_to_worker[uid] = donor
    owner._ownership_registry().incarnations[donor.address] = "boot"
    if outcome in {
        "lost_again",
        "late_omission",
        "late_eviction",
        "partition",
        "no_drain",
    }:
        owner._ownership_registry().incarnations[sibling.address] = "original"
        runtime = WorkerActor("supervisor", None, SimpleNamespace(), gpu_devices=[])
        runtime._incarnation = "original"
        sibling.controller_resource_state = AsyncMock(
            wraps=runtime.controller_resource_state
        )
    cache = owner._xavier_cache_mapping["demo"] = SimpleNamespace(
        address="cache", uid=b"kv"
    )
    model = SimpleNamespace(
        settle_scale_in_drain=AsyncMock(),
        scale_in_registration=AsyncMock(return_value=ticket[0]),
    )
    donor.controller_inventory = AsyncMock(
        return_value={
            "incarnation": "boot",
            "replicas": [{"replica_model_uid": uid}],
            "unsupported": [],
        }
    )
    donor.get_drain_replica_tokens = AsyncMock()
    donor.release_scale_in_drain = AsyncMock()
    donor.reconcile_scaled_in_model = AsyncMock(return_value=outcome)
    owner._schedule_autostart = Mock()
    owner._cleanup_distributed_actors = AsyncMock()
    session = ControllerSession("cluster", "candidate", "boot", 1)
    control = owner._controller_control = SupervisorControl(
        owner, SimpleNamespace(session=session, validate=AsyncMock())
    )
    control.fence.ready = True
    handoff = ReplicaCacheHandoff(cache, "lease", donor, "token", True, ticket)
    relaunch = outcome in {"gone", "omission", "late_ready"}
    if relaunch:
        # Hold the old inventory at metadata refresh, missing-replica
        # lookup or READY publication until a fresh deployment takes the UID.
        entered, resume = asyncio.Event(), asyncio.Event()

        async def metadata(*args):
            entered.set()
            await asyncio.wait_for(resume.wait(), 5)
            return True

        owner._refresh_worker_metadata = AsyncMock(return_value=True)
        if outcome == "gone":
            owner._refresh_worker_metadata = metadata
        else:
            lookup = owner._status_guard_ref.get_instance_info

            async def delayed_lookup(model_uid):
                if model_uid == "demo" and not entered.is_set():
                    await metadata()
                return await lookup(model_uid)

            owner._status_guard_ref.get_instance_info = delayed_lookup
        sibling.uid = b"worker"
        sibling.get_extension_resources = AsyncMock(return_value={"extensions": {}})
        sibling.update_system_settings = AsyncMock()
        monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=sibling))
        rows = ["other-rep0"]
        if outcome != "omission":
            rows.insert(0, "demo-rep3" if outcome == "gone" else "demo-rep0")
        registration = asyncio.create_task(
            owner.add_worker(sibling.address, replica_model_uids=rows)
        )
        await asyncio.wait_for(entered.wait(), 2)

    async def settle(owner, model_uid):
        if not relaunch and outcome not in {
            "gone_replay",
            "repair",
            "lost_again",
            "late_omission",
            "late_eviction",
            "no_drain",
            "term",
            "late",
            "failed",
        }:
            if not await owner._reconcile_replica_cache_scale_in(
                model_uid, 1, model, handoff
            ):
                return
        state.draining.clear()

    state = owner._replica_autoscalers["demo"] = SimpleNamespace(
        draining={1},
        reconcile=settle,
        closed=False,
        close=lambda: setattr(state, "closed", True),
    )
    if outcome == "no_drain":
        state.draining.clear()
    owner._rebuild_worker_replica_state(donor, [])
    if outcome in {"no_drain", "partition"}:
        if outcome == "no_drain":
            await owner._restore_worker_inventory(sibling, replica_states=[])
        else:
            donor.reconcile_scaled_in_model.return_value = "retired"
            runtime._model_uid_to_model["demo-rep0"] = object()
            await owner._handle_dead_worker(sibling.address)
            owner._worker_address_to_worker.pop(sibling.address)
        await owner.reconcile_autoscaled_replicas("demo")
        assert not state.closed and not state.draining
        if outcome == "partition":
            donor.reconcile_scaled_in_model.assert_awaited_once()
            assert owner._model_uid_to_replica_info["demo"] is info
            owner._worker_address_to_worker[sibling.address] = sibling
            await owner.reconcile_autoscaled_replicas("demo")
            sibling.controller_resource_state.assert_awaited()
        assert "demo" not in owner._retired_xavier_models
        owner._cleanup_distributed_actors.assert_not_awaited()
        await owner._restore_worker_inventory(sibling, replica_model_uids=["demo-rep0"])
        await owner.reconcile_autoscaled_replicas("demo")
        assert owner._replica_model_uid_to_worker["demo-rep0"] is sibling
        assert owner._xavier_cache_mapping["demo"] is cache
        assert not owner._replica_drain_pending("demo")
        return
    await owner.mark_replica_dead("demo-rep0")
    assert owner._model_uid_to_replica_info["demo"] is info
    assert not info.active_replica_ids
    owner._cleanup_distributed_actors.assert_not_awaited()
    owner._schedule_autostart.assert_not_called()
    if outcome == "term":

        async def lose_term(*args):
            control.authority.validate.side_effect = ControlSessionRejected(
                "stale_session"
            )

        owner._status_guard_ref.update_instance_info = lose_term
        await owner.reconcile_autoscaled_replicas("demo")
        assert not state.closed and "demo" not in owner._retired_xavier_models
        assert owner._xavier_cache_mapping["demo"] is cache
        owner._cleanup_distributed_actors.assert_not_awaited()
        return
    if outcome == "fenced":
        # A cold replacement is ready, but its full report has not run.
        await owner.reconcile_autoscaled_replicas("demo")
        assert state.draining == {1} and not state.closed
        owner._cleanup_distributed_actors.assert_not_awaited()
        await owner._restore_worker_inventory(
            donor, replica_states=[{"replica_model_uid": uid}]
        )
        await owner.reconcile_autoscaled_replicas("demo")
        assert not state.draining and info.active_replica_ids == [1]
        assert owner._xavier_cache_mapping["demo"] is cache
        model.settle_scale_in_drain.assert_not_awaited()
        owner._schedule_autostart.assert_not_called()
        return
    if outcome == "failed":
        guard = owner._status_guard_ref
        with patch.object(guard, "update_instance_info", side_effect=ConnectionError()):
            await owner.reconcile_autoscaled_replicas("demo")
            assert not state.closed
            owner._cleanup_distributed_actors.assert_not_awaited()
    if outcome == "late":

        async def late_replay(*args, **kwargs):
            assert state.closed
            assert await owner._status_publication_pending("demo")
            await owner._restore_worker_inventory(
                sibling, replica_states=[{"replica_model_uid": "demo-rep0"}]
            )
            assert "demo-rep0" not in owner._replica_model_uid_to_worker

        owner._cleanup_distributed_actors.side_effect = late_replay
    if outcome in {
        "replay",
        "gone_replay",
        "repair",
        "lost_again",
        "late_omission",
        "late_eviction",
    }:
        donor.reconcile_scaled_in_model.return_value = "retired"
        guard = owner._status_guard_ref
        update = guard.update_instance_info
        held, release = asyncio.Event(), asyncio.Event()
        omission = None

        async def replay_before_commit(model_uid, changes):
            nonlocal omission
            if changes.get("status") == "TERMINATED":
                async with owner._ownership_registry().lock(sibling.address):
                    await owner._restore_worker_inventory(
                        sibling, replica_states=[{"replica_model_uid": "demo-rep0"}]
                    )
            elif (
                outcome in {"repair", "lost_again", "late_omission", "late_eviction"}
                and guard.instance_updates[-1][1].get("status") == "TERMINATED"
            ):
                guard.update_instance_info = update
                if outcome == "repair":
                    raise ConnectionError("lost corrective write")

                async def omit():
                    async with owner._ownership_registry().lock(sibling.address):
                        if outcome == "late_eviction":
                            return await owner._handle_dead_worker(sibling.address)
                        await owner._restore_worker_inventory(
                            sibling, replica_states=[]
                        )

                if outcome in {"late_omission", "late_eviction"}:
                    lookup = guard.get_instance_info

                    async def pause_lookup(**kwargs):
                        held.set()
                        await asyncio.wait_for(release.wait(), 5)
                        return await lookup(**kwargs)

                    guard.get_instance_info = pause_lookup
                    omission = asyncio.create_task(omit())
                    await asyncio.wait_for(held.wait(), 2)
                else:
                    await omit()
            await update(model_uid, changes)

        guard.update_instance_info = replay_before_commit
        await owner.reconcile_autoscaled_replicas("demo")
        if outcome in {"late_omission", "late_eviction"}:
            assert info.active_replica_ids == [0]
            release.set()
            await omission
        if outcome in {"lost_again", "late_omission", "late_eviction"}:
            assert not info.active_replica_ids and not state.draining
            with pytest.raises(ValueError, match="scale-in is still settling"):
                await owner.terminate_model("demo")
            runtime._recovering_models_by_pool["pool"] = {"demo-rep0"}
            await owner.reconcile_autoscaled_replicas("demo")
            runtime._recovering_models_by_pool.clear()
            runtime._drained_model_terminations["demo-rep0"] = {"token": "pending"}
            await owner.reconcile_autoscaled_replicas("demo")
            runtime._drained_model_terminations.clear()
            runtime._incarnation = "reused-address"
            await owner.reconcile_autoscaled_replicas("demo")
            runtime._incarnation = "original"
            owner._cleanup_distributed_actors.assert_not_awaited()
            await owner.reconcile_autoscaled_replicas("demo")
            assert state.closed and "demo" not in owner._replica_autoscalers
            assert "demo" not in owner._model_uid_to_replica_info
            assert guard.instance_updates[-1] == (
                "demo",
                {"replica": 0, "status": "TERMINATED"},
            )
            owner._cleanup_distributed_actors.assert_awaited_once()
            owner._schedule_autostart.assert_called_once_with()
            return
        if outcome == "repair":
            assert guard.instance_updates[-1][1]["status"] == "TERMINATED"
            await owner.reconcile_autoscaled_replicas("demo")
        assert owner._model_uid_to_replica_info["demo"].active_replica_ids == [0]
        assert owner._replica_model_uid_to_worker["demo-rep0"] is sibling
        assert guard.instance_updates[-1] == ("demo", {"replica": 1, "status": "READY"})
        assert owner._xavier_cache_mapping["demo"] is cache
        owner._cleanup_distributed_actors.assert_not_awaited()
        owner._schedule_autostart.assert_not_called()
        return
    await owner.reconcile_autoscaled_replicas("demo")
    if outcome == "ready":
        assert info.active_replica_ids == [1] and next(info.scheduler) == 1
        assert owner._replica_model_uid_to_worker[uid] is donor
        assert owner._xavier_cache_mapping["demo"] is cache
        donor.get_drain_replica_tokens.assert_awaited_once_with(
            {uid: model}, drain_ticket=ticket, validate_only=True
        )
        owner._cleanup_distributed_actors.assert_not_awaited()
        owner._schedule_autostart.assert_not_called()
    else:
        assert "demo" not in owner._model_uid_to_replica_info
        owner._cleanup_distributed_actors.assert_awaited_once()
        owner._schedule_autostart.assert_called_once_with()
        if outcome == "late":
            await owner.terminate_model("demo")
            await owner._restore_worker_inventory(
                sibling, replica_states=[{"replica_model_uid": "demo-rep0"}]
            )
            assert "demo" not in owner._model_uid_to_replica_info
            assert "demo-rep0" not in owner._replica_model_uid_to_worker
        if relaunch:
            assert owner.get_replica_autoscaling_status("demo") is None
            owner._xavier_cache_mapping.clear()
            target = sibling if outcome == "gone" else donor
            target.resolve_download_hub = AsyncMock(return_value="huggingface")
            owner._status_guard_ref.set_instance_info = AsyncMock()
            owner._launch_history_store = Mock()
            owner._worker_address_to_worker = {target.address: target}
            await _launch_demo(owner, 1)
            assert "demo" not in owner._retired_xavier_models
            if target is sibling:
                _make_drain_pair(owner, sibling)
                await owner.begin_manual_replica_drain("demo", 1, "fresh")
            resume.set()
            await registration
            assert not owner._ownership_registry().registrations
            assert not owner._unexpected_down_replicas
            assert owner._model_uid_to_replica_info["demo"].active_replica_ids == [0, 1]
            assert set(owner._replica_model_uid_to_worker) == {
                "demo-rep0",
                "demo-rep1",
                "other-rep0",
            }
            statuses = await owner.get_replica_statuses("demo")
            assert [
                (s["replica_id"], s["status"], s["worker_address"]) for s in statuses
            ] == [(i, "READY", target.address) for i in range(2)]
            if target is donor:
                return
            active = await owner.get_manual_replica_drain("demo", 1, "fresh")
            assert active["status"] == "draining"
            assert not owner._upgrade_state.maintenance.idle()
            await owner.cancel_manual_replica_drain("demo", 1, "fresh")
            sibling.launch_args = dict(sibling.launches[0])
            await owner.add_model_replica("demo")
            await owner.terminate_model_replica("demo", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event", ["restart", "evict_then_restart", "shutdown", "replace_then_shutdown"]
)
async def test_xavier_retirement_after_sibling_worker_change(event, monkeypatch):
    sibling, donor = [_FakeScaleWorker(f"worker-{i}:9978", {}) for i in (0, 1)]
    owner = _make_supervisor([sibling, donor], {})
    info = owner._model_uid_to_replica_info["demo"] = owner._build_replica_info(2)
    info.replica_to_worker_refs.update({0: [sibling], 1: [donor]})
    owner._replica_model_uid_to_worker["demo-rep1"] = donor
    address = sibling.address
    registry = owner._ownership_registry()
    registry.incarnations[address] = "old"
    owner._controller_control = SupervisorControl(
        owner,
        SimpleNamespace(
            session=ControllerSession("cluster", "candidate", "boot", 1),
            validate=AsyncMock(),
        ),
    )
    owner._controller_control.fence.ready = True
    owner._xavier_cache_mapping["demo"] = object()
    owner._cleanup_distributed_actors = AsyncMock()
    owner._schedule_autostart = Mock()
    state = owner._replica_autoscalers["demo"] = SimpleNamespace(
        draining={1}, reconcile=AsyncMock(), close=Mock()
    )
    if event == "shutdown":
        await owner.remove_worker(address, incarnation="old")
    elif event == "evict_then_restart":
        assert await owner._remove_dead_worker(address, sibling)

    async def register_replacement():
        sibling.uid = b"worker"
        sibling.worker_incarnation = AsyncMock(return_value="new")
        sibling.get_extension_resources = AsyncMock(return_value={"extensions": {}})
        sibling.update_system_settings = AsyncMock()
        sibling.controller_resource_state = AsyncMock(
            wraps=replacement.controller_resource_state
        )
        owner._refresh_worker_metadata = AsyncMock(return_value=True)
        monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=sibling))
        await owner.add_worker(address, replica_states=[], incarnation="new")

    replacement = WorkerActor("supervisor", None, SimpleNamespace(), gpu_devices=[])
    replacement._incarnation = "new"
    if event == "restart":
        replacement._pending_recovery_launch_args["demo-rep0"] = {}
        await register_replacement()
    elif event == "replace_then_shutdown":
        await register_replacement()
        assert info.unconfirmed_xavier == {0: (address, "old")}
        assert "old" in registry.retired[address]
        await owner.remove_worker(address, incarnation="new")
        assert not info.unconfirmed_xavier and info.pending_xavier_ready
    assert await owner._finalize_replica_termination("demo", 1) == 0
    state.draining.clear()
    if event in {"restart", "evict_then_restart"}:
        await owner.reconcile_autoscaled_replicas("demo")
        assert info.unconfirmed_xavier and owner._replica_drain_pending("demo")
        owner._cleanup_distributed_actors.assert_not_awaited()
        with pytest.raises(ValueError, match="scale-in is still settling"):
            await owner.terminate_model("demo")
        if event == "evict_then_restart":
            await register_replacement()
        replacement._pending_recovery_launch_args.clear()
        # A delayed empty reply from the prior boot cannot prove absence.
        replacement._incarnation = "old"
        await owner.reconcile_autoscaled_replicas("demo")
        owner._cleanup_distributed_actors.assert_not_awaited()
        replacement._incarnation = "new"
    await owner.reconcile_autoscaled_replicas("demo")
    assert not owner._replica_drain_pending("demo")
    owner._upgrade_state._require_idle()
    await owner.terminate_model("demo")
    owner._cleanup_distributed_actors.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["inventory", "health", "notification"])
async def test_xavier_retirement_loses_second_sibling_during_ready(loss):
    workers = [_FakeScaleWorker(f"worker-{i}:9978", {}) for i in range(3)]
    owner = _make_supervisor(workers, {})
    info = owner._model_uid_to_replica_info["demo"] = owner._build_replica_info(3)
    for i, worker in enumerate(workers):
        owner._ownership_registry().incarnations[worker.address] = "boot"
        info.replica_to_worker_refs[i] = [worker]
        owner._replica_model_uid_to_worker[f"demo-rep{i}"] = worker
        worker.controller_resource_state = AsyncMock(
            return_value=dict(resource=f"demo-rep{i}", incarnation="boot", empty=True)
        )
    notify = AsyncMock()
    authority = SimpleNamespace(
        session=ControllerSession("cluster", "candidate", "boot", 1),
        validate=AsyncMock(),
        model_services_changed=notify,
    )
    control = owner._controller_control = SupervisorControl(owner, authority)
    control.fence.ready = True
    owner._xavier_cache_mapping["demo"] = object()
    owner._cleanup_distributed_actors = AsyncMock()
    owner._schedule_autostart = Mock()
    state = owner._replica_autoscalers["demo"] = SimpleNamespace(
        draining={2}, reconcile=AsyncMock(), close=Mock()
    )
    await owner._handle_dead_worker(workers[0].address)
    assert await owner._finalize_replica_termination("demo", 2) == 1
    state.draining.clear()
    assert info.active_replica_ids == [1] and set(info.unconfirmed_xavier) == {0}
    if loss == "notification":
        owner._worker_address_to_worker.pop(workers[0].address)
        info.pending_service_notification = True
        await owner.reconcile_autoscaled_replicas("demo")
        await owner.reconcile_autoscaled_replicas("demo")
        notify.assert_awaited_once_with("demo")
        assert info.unconfirmed_xavier and not info.pending_service_notification
        return

    guard = owner._status_guard_ref
    update = guard.update_instance_info

    async def lose_second(uid, changes):
        guard.update_instance_info = update
        assert changes == {"replica": 1, "status": "READY"}
        if loss == "health":
            await owner._handle_dead_worker(workers[1].address)
        else:
            await owner._restore_worker_inventory(workers[1], replica_states=[])
        await update(uid, changes)

    guard.update_instance_info = lose_second
    await owner.reconcile_autoscaled_replicas("demo")
    assert owner._model_uid_to_replica_info["demo"] is info
    assert not info.active_replica_ids and set(info.unconfirmed_xavier) == {1}
    owner._cleanup_distributed_actors.assert_not_awaited()
    await owner.reconcile_autoscaled_replicas("demo")
    assert "demo" in owner._retired_xavier_models
    owner._cleanup_distributed_actors.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        "sibling_replay",
        "donor_death",
        "last_donor_death",
        "donor_restarted",
        "donor_term",
        "last_sibling",
        "remove_timeout",
        "aggregate_error",
    ],
)
async def test_scale_in_rechecks_route_after_status_write(event):
    from ..status_guard import StatusGuardActor

    donor, sibling = [_FakeScaleWorker(f"worker-{i}:9978", {}) for i in (1, 0)]
    owner = _make_supervisor([sibling, donor], {})
    registry = owner._ownership_registry()
    registry.incarnations.update({ref.address: "boot" for ref in (donor, sibling)})
    uid, ticket = "demo-rep1", ("registration", 1)
    donor.controller_inventory = AsyncMock(
        return_value={
            "incarnation": "boot",
            "unsupported": [],
            "replicas": [{"replica_model_uid": uid}],
        }
    )
    donor.get_drain_replica_tokens = AsyncMock()
    model = SimpleNamespace(scale_in_registration=AsyncMock(return_value=ticket[0]))
    guard = owner._status_guard_ref
    sibling_loss = event in {"last_sibling", "remove_timeout", "aggregate_error"}
    if event == "last_donor_death" or sibling_loss:
        actual = StatusGuardActor()
        for method in (
            "set_instance_info",
            "get_instance_info",
            "update_instance_info",
            "remove_replica_status",
            "update_replica_status",
            "get_replica_statuses",
        ):
            setattr(guard, method, AsyncMock(wraps=getattr(actual, method)))
        if sibling_loss:
            await owner._rebuild_worker_status_guard_state(
                sibling.address, [{"replica_model_uid": "demo-rep0"}]
            )

            async def lose_sibling(*args, **kwargs):
                guard.get_instance_info.side_effect = None
                owner._evict_replica_route("demo", 0)
                await guard.remove_replica_status("demo", 0)
                await owner._reconcile_affected_model_statuses({"demo"}, strict=True)
                return actual.get_instance_info(*args, **kwargs)

            guard.get_instance_info.side_effect = lose_sibling
        else:
            owner._evict_replica_route("demo", 0)
    entered, resume = asyncio.Event(), asyncio.Event()
    update = guard.update_replica_status

    async def write(*args):
        entered.set()
        await resume.wait()
        await update(*args)

    guard.update_replica_status = write
    original = owner._model_uid_to_replica_info["demo"]
    if event == "donor_term":
        session = ControllerSession("cluster", "candidate", "boot", 1)
        control = owner._controller_control = SupervisorControl(
            owner, SimpleNamespace(session=session, validate=AsyncMock())
        )
        control.fence.ready = True
    if event != "last_donor_death":
        original.replica_to_worker_refs[0] = [sibling]
    task = asyncio.create_task(
        owner._restore_scale_in_route("demo", 1, donor, model, ticket)
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if event == "last_donor_death" or sibling_loss:
            assert not await owner.get_instance_info(None, "demo")
            assert await owner._get_autostart_model_status("demo") == "UPDATING"
        if event == "sibling_replay":
            async with registry.lock(sibling.address):
                owner._rebuild_worker_replica_state(
                    sibling, [{"replica_model_uid": "demo-rep0"}]
                )
            assert owner._model_uid_to_replica_info["demo"] is not original
        elif event == "donor_restarted":
            donor.get_drain_replica_tokens.side_effect = DrainReplicaChanged()
        elif event == "donor_term":
            control.authority.validate.side_effect = ControlSessionRejected(
                "stale_session"
            )
        elif event == "remove_timeout":
            guard.remove_replica_status.side_effect = asyncio.TimeoutError()
        elif event == "aggregate_error":
            guard.update_instance_info.side_effect = ConnectionError()
        elif not sibling_loss:
            await owner.mark_replica_dead(uid)
    finally:
        resume.set()
    if event in {"remove_timeout", "aggregate_error"}:
        with pytest.raises((asyncio.TimeoutError, ConnectionError)):
            await task
        assert not await owner.get_instance_info(None, "demo")
        assert await owner._get_autostart_model_status("demo") == "UPDATING"
        assert "demo" in owner._unpublished_model_status
        reconcile = AsyncMock()
        owner._replica_autoscalers["demo"] = SimpleNamespace(reconcile=reconcile)
        await owner.reconcile_autoscaled_replicas("demo")
        reconcile.assert_awaited_once()
        assert "demo" in owner._unpublished_model_status
        guard.remove_replica_status.side_effect = None
        guard.update_instance_info.side_effect = None
        await owner.reconcile_autoscaled_replicas("demo")
    elif event == "donor_term":
        with pytest.raises(ControlSessionRejected, match="stale_session"):
            await task
        donor.get_drain_replica_tokens.assert_awaited_once()
        assert not owner._unpublished_model_status
    else:
        with pytest.raises(DrainReplicaChanged):
            await task
    assert uid not in owner._replica_model_uid_to_worker
    if event == "last_donor_death" or sibling_loss:
        assert not owner._unpublished_model_status
        assert not await guard.get_replica_statuses("demo")
        (instance,) = await guard.get_instance_info(model_uid="demo")
        assert (instance.replica, instance.status) == (0, "UPDATING")
        assert await owner._get_autostart_model_status("demo") == "UPDATING"
        return
    assert [row.replica_id for row in await guard.get_replica_statuses("demo")] == [0]
    active = owner._model_uid_to_replica_info["demo"]
    assert active.active_replica_ids == [0]
    if event == "sibling_replay":
        await owner._restore_scale_in_route("demo", 1, donor, model, ticket)
        assert active.active_replica_ids == [0, 1]
        assert {next(active.scheduler), next(active.scheduler)} == {0, 1}


@pytest.mark.asyncio
async def test_mark_replica_dead_preserves_replacement_during_status_read():
    worker = _FakeScaleWorker("worker-0:9978", {})
    owner = _make_supervisor([worker], {})
    key = ("demo", 0)
    owner._replica_instances[key] = 1

    async def replace(model_uid):
        # Replay can reuse both the Worker and the ReplicaInfo.
        owner._replica_instances[key] += 1
        return []

    owner._status_guard_ref.get_instance_info = replace
    await owner.mark_replica_dead("demo-rep0")
    assert owner._replica_instances[key] == 2
    assert owner._replica_model_uid_to_worker["demo-rep0"] is worker
    assert owner._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    assert key not in owner._unexpected_down_replicas


@pytest.mark.asyncio
async def test_scale_in_timeout_keeps_controlled_settlement_alive(monkeypatch):
    raw = _FakeScaleWorker("worker-0:9978", {})
    raw.uid = b"worker"
    raw.terminate_scaled_in_model = AsyncMock()
    supervisor = _make_supervisor([raw], {})
    started, release = asyncio.Event(), asyncio.Event()
    committed = []

    async def journal(invocation, call):
        await call()
        started.set()
        await release.wait()
        committed.append(invocation.command)

    session = ControllerSession("cluster", "candidate", "boot", 1)
    control = SupervisorControl(
        supervisor,
        SimpleNamespace(
            session=session, validate=AsyncMock(), around_worker_call=journal
        ),
    )
    control.fence.ready = True
    worker = control.worker(raw)
    supervisor._replica_model_uid_to_worker["demo-rep0"] = worker
    cache = SimpleNamespace(
        address="store:1234", uid=b"cache", release_scale_in=AsyncMock()
    )
    supervisor._xavier_cache_mapping["demo"] = cache
    handoff = ReplicaCacheHandoff(cache, "lease", worker, "token")
    command = ControlContext(session, "scale-in")
    monkeypatch.setattr("xinference.core.supervisor._SCALE_IN_TERMINATION_TIMEOUT", 0)
    with control.fence.local_scope(command), pytest.raises(asyncio.TimeoutError):
        await supervisor._terminate_model_replica("demo", 0, cache_handoff=handoff)
    await asyncio.wait_for(started.wait(), 5)
    await supervisor._release_replica_cache_scale_in(handoff)
    cache.release_scale_in.assert_not_awaited()
    assert handoff.termination_dispatched and not committed
    (task,) = supervisor._scale_in_terminations
    release.set()
    await asyncio.wait_for(task, 5)
    assert committed == [command]
    assert not supervisor._scale_in_terminations
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]


@pytest.mark.asyncio
async def test_whole_model_delete_rejects_claimed_scale_in_before_sibling_rpc(
    monkeypatch,
):
    sibling = _FakeScaleWorker("worker-0:9978", {})
    donor = _FakeScaleWorker("worker-1:9978", {})
    owner = _make_supervisor([sibling, donor], {})
    info = owner._model_uid_to_replica_info["demo"] = owner._build_replica_info(2)
    owner._replica_model_uid_to_worker["demo-rep1"] = donor
    routes = dict(owner._replica_model_uid_to_worker)
    cache = SimpleNamespace(address="store:1234", uid=b"cache")
    owner._xavier_cache_mapping["demo"] = cache
    handoff = ReplicaCacheHandoff(cache, "lease", donor, "token")
    claimed, exited = asyncio.Event(), asyncio.Event()

    async def retire(*args):
        claimed.set()
        await exited.wait()

    donor.terminate_scaled_in_model = retire
    monkeypatch.setattr("xinference.core.supervisor._SCALE_IN_TERMINATION_TIMEOUT", 0)
    async with owner._get_model_replica_lock("demo"):
        with pytest.raises(asyncio.TimeoutError):
            await owner._terminate_model_replica("demo", 1, cache_handoff=handoff)
        await asyncio.wait_for(claimed.wait(), 2)
        delete = asyncio.create_task(owner.terminate_model("demo"))
        await asyncio.sleep(0)
        assert not delete.done()
    (task,) = owner._scale_in_terminations
    try:
        with pytest.raises(ValueError, match="scale-in is still settling"):
            await delete
    finally:
        exited.set()
        await asyncio.wait_for(task, 2)
    controller = SimpleNamespace(draining={1}, close=Mock())
    owner._replica_autoscalers["demo"] = controller
    with pytest.raises(ValueError, match="scale-in is still settling"):
        await owner.terminate_model("demo", suppress_exception=True)
    assert not sibling.terminations and not donor.terminations
    assert info.active_replica_ids == [0, 1]
    assert owner._replica_model_uid_to_worker == routes
    donor.reconcile_scaled_in_model = AsyncMock(return_value="retired")
    assert await owner._reconcile_replica_cache_scale_in("demo", 1, object(), handoff)
    controller.draining.clear()
    await owner.terminate_model("demo")
    assert sibling.terminations == ["demo-rep0"] and not donor.terminations
    assert "demo" not in owner._model_uid_to_replica_info


@pytest.mark.asyncio
async def test_scale_up_reserves_id_of_recovering_replica():
    args = {"n_gpu": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", args)
    supervisor = _make_supervisor([worker], args)
    supervisor._recovering_replicas = {("demo", 1): worker.address}
    result = await supervisor._add_model_replica("demo")
    assert result["replica_id"] == 2
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0, 2]


@pytest.mark.asyncio
async def test_scale_up_reserves_retiring_id_missing_from_worker_replay():
    args = {"n_gpu": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", args)
    supervisor = _make_supervisor([worker], args)
    supervisor._replica_autoscalers["demo"] = SimpleNamespace(draining={1})
    result = await supervisor._add_model_replica("demo")
    assert result["replica_id"] == 2
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["load", "both", "notification", None])
async def test_scale_up_recommits_xavier_service_after_launch_or_rollback(failure):
    args = {
        "n_gpu": None,
        "model_engine": "vLLM",
        "xavier_config": {"autoscaling_lmcache": True, "cpu_prefix_cache": {}},
    }
    retiring = _FakeScaleWorker("worker-0:9978", {})
    worker = _FakeScaleWorker("worker-1:9978", args)
    supervisor = _make_supervisor([retiring, worker], {})
    supervisor._model_uid_to_replica_info["demo"] = supervisor._build_replica_info(2)
    supervisor._replica_model_uid_to_worker["demo-rep1"] = worker
    supervisor._replica_autoscalers["demo"] = SimpleNamespace(draining={0})
    supervisor._xavier_cache_mapping["demo"] = SimpleNamespace(
        address="storage:9876", uid=b"cache"
    )
    retiring.get_launch_args = AsyncMock(side_effect=AssertionError("retiring"))
    notify = AsyncMock()
    session = ControllerSession("cluster", "candidate", "boot", 1)
    supervisor._controller_control = control = SupervisorControl(
        supervisor,
        SimpleNamespace(
            session=session, validate=AsyncMock(), model_services_changed=notify
        ),
    )
    control.fence.ready = True
    config = ReplicaConfig(devices=[DeviceConfig(worker_ip=worker.address, n_gpu=0)])
    if failure in {"load", "both"}:
        if failure == "both":
            notify.side_effect = asyncio.TimeoutError()
        worker.wait_for_load = AsyncMock(side_effect=RuntimeError("load failed"))
        with pytest.raises(RuntimeError, match="load failed"):
            await supervisor._add_model_replica("demo", config)
        assert worker.terminations == ["demo-rep2"]
    elif failure == "notification":
        notify.side_effect = asyncio.TimeoutError()
        with pytest.raises(ControlSessionRejected):
            await supervisor._add_model_replica("demo", config)
        assert not worker.terminations
        assert supervisor._replica_model_uid_to_worker["demo-rep2"] is worker
        assert supervisor._status_guard_ref.instance_updates[-1] == (
            "demo",
            {"replica": 3},
        )
        assert (await supervisor._status_guard_ref.get_replica_statuses("demo"))[
            -1
        ].status == "READY"
    else:
        result = await supervisor._add_model_replica("demo", config)
        assert result["replica_id"] == 2
    notify.assert_awaited_once_with("demo")
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == (
        [0, 1] if failure in {"load", "both"} else [0, 1, 2]
    )
    if failure == "notification":
        state = supervisor._replica_autoscalers["demo"]
        state.reconcile = AsyncMock()
        with pytest.raises(ControlSessionRejected, match="authority_unavailable"):
            await supervisor.reconcile_autoscaled_replicas("demo")
        state.reconcile.assert_awaited_once()
        # Re-registering the last host rebuilds all live routes in one pass.
        state.draining.clear()
        supervisor._rebuild_worker_replica_state(retiring, [])
        await supervisor._restore_worker_inventory(
            worker, replica_model_uids=["demo-rep1", "demo-rep2"]
        )
        notify.side_effect = None
        await supervisor.reconcile_autoscaled_replicas("demo")
        await supervisor.reconcile_autoscaled_replicas("demo")
        assert notify.await_count == 3
        assert len(worker.launches) == 1 and not worker.terminations


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag,engine,other",
    [
        ("autoscaling_lmcache", "vLLM", "SGLang"),
        ("autoscaling_lmcache", "SGLang", "vLLM"),
        ("native_scale_in", "vLLM", "SGLang"),
        ("native_scale_in", "SGLang", "vLLM"),
        ("native_scale_in", "TRT-LLM", "vLLM"),
        ("native_scale_in", "MLX", "vLLM"),
        ("autoscaling_lmcache", "TRT-LLM", "vLLM"),
    ],
)
async def test_scale_up_reuses_the_deployments_cache_actor(flag, engine, other):
    cache_config = {"address": "old:9876", "uid": b"cache", "capacity_bytes": 1024}
    original = {
        flag: True,
        "rank_address": "source-pool:1234",
        "cpu_prefix_cache": cache_config,
    }
    launch_args = {
        "n_worker": 1,
        "n_gpu": None,
        "model_engine": engine,
        "xavier_config": original,
    }
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    supervisor._xavier_cache_mapping["demo"] = SimpleNamespace(
        address="storage:9876", uid=b"cache"
    )

    with pytest.raises(ValueError, match=f"requires the same {engine} engine"):
        await supervisor._add_model_replica("demo", model_engine=other)
    assert not worker.launches

    await supervisor._add_model_replica("demo")

    assert worker.launches[0]["xavier_config"] == {
        flag: True,
        "cpu_prefix_cache": {**cache_config, "address": "storage:9876"},
    }
    assert original["rank_address"] == "source-pool:1234"
    assert original["cpu_prefix_cache"]["address"] == "old:9876"


@pytest.mark.asyncio
async def test_scale_up_multiple_replicas_rolls_back_partial_failure():
    launch_args = {"n_gpu": None, "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    original_launch = worker.launch_builtin_model
    launch_count = 0

    async def fail_second_launch(**kwargs):
        nonlocal launch_count
        launch_count += 1
        if launch_count == 2:
            raise RuntimeError("boom")
        await original_launch(**kwargs)

    worker.launch_builtin_model = fail_second_launch

    with pytest.raises(RuntimeError, match="boom"):
        await supervisor.add_model_replicas("demo", replica=2)

    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    assert build_replica_model_uid("demo", 1) in worker.terminations


@pytest.mark.asyncio
async def test_whole_model_termination_waits_for_scale_up_and_leaves_no_orphan():
    launch_args = {"n_gpu": "auto", "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args, total=(0, 1))
    worker.launch_started = asyncio.Event()
    worker.continue_launch = asyncio.Event()
    supervisor = _make_supervisor([worker], launch_args)

    scale_task = asyncio.create_task(supervisor.add_model_replica("demo"))
    await asyncio.wait_for(worker.launch_started.wait(), timeout=1)

    terminate_task = asyncio.create_task(supervisor.terminate_model("demo"))
    await asyncio.sleep(0)
    assert not terminate_task.done()
    assert worker.terminations == []

    worker.continue_launch.set()
    scale_result, _ = await asyncio.gather(scale_task, terminate_task)

    assert scale_result["replica_id"] == 1
    assert set(worker.terminations) == {
        build_replica_model_uid("demo", 0),
        build_replica_model_uid("demo", 1),
    }
    assert "demo" not in supervisor._model_uid_to_replica_info
    assert supervisor._replica_model_uid_to_worker == {}


@pytest.mark.asyncio
async def test_scale_up_default_replica_uid_uses_new_replica_id():
    launch_args = {"n_gpu": "auto", "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    config = ReplicaConfig(
        devices=[DeviceConfig(worker_ip=worker.address, n_gpu="auto")]
    )

    await supervisor.add_model_replica("demo", config)

    statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
    assert statuses[-1].replica_uid == "demo-1"


@pytest.mark.asyncio
async def test_scale_up_reusing_dead_replica_id_clears_unexpected_down_marker():
    launch_args = {"n_gpu": "auto", "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    # Replica 1 went down with a dead worker; only replica 0 is still active.
    supervisor._unexpected_down_replicas = {("demo", 1): "demo"}
    config = ReplicaConfig(
        devices=[DeviceConfig(worker_ip=worker.address, n_gpu="auto")]
    )

    result = await supervisor.add_model_replica("demo", config)

    assert result["replica_id"] == 1
    assert supervisor._unexpected_down_replicas == {}


@pytest.mark.asyncio
async def test_scale_up_rejects_duplicate_replica_uid():
    launch_args = {"n_gpu": "auto", "gpu_idx": None, "n_worker": 1}
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args, replica_uid="secondary")
    config = ReplicaConfig(
        replica_uid="secondary",
        devices=[DeviceConfig(worker_ip=worker.address, n_gpu="auto")],
    )

    with pytest.raises(ValueError, match="Replica uid already exists"):
        await supervisor.add_model_replica("demo", config)

    assert worker.launches == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,expected",
    [
        ({"model_engine": "vLLM", "numa_bind_nodes": [0, 1]}, [0, 4]),
        ({"model_engine": "SGLang", "numa_node": [0, 1]}, [0, 4]),
        ({"envs": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}}, [0, 4]),
        ({"model_engine": "vLLM"}, [4, 5]),
    ],
)
async def test_scale_up_respects_source_numa_mapping(monkeypatch, options, expected):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", "idlefirst"
    )
    args = {"n_gpu": "auto", "gpu_idx": [6, 7], "n_worker": 1, **options}
    worker = _FakeScaleWorker("worker:9978", args, total=(0, 4, 5))
    alloc = await worker.get_gpu_allocation_status()
    alloc["scheduler_topology"] = {"numa_nodes": {0: 0, 4: 1, 5: 1}}
    worker.get_gpu_allocation_status = AsyncMock(return_value=alloc)
    supervisor = _make_supervisor([worker], args)
    await supervisor.add_model_replica("demo")
    assert worker.launches[0]["gpu_idx"] == expected
    assert all(worker.launches[0][k] == v for k, v in options.items())
    assert alloc["models"] == {} and "scheduler_topology" in alloc


@pytest.mark.asyncio
async def test_scale_up_auto_selection_skips_worker_without_gpu_capacity():
    launch_args = {"n_gpu": 1, "gpu_idx": None, "n_worker": 1}
    full_worker = _FakeScaleWorker(
        "worker-0:9978",
        launch_args,
        model_count=0,
        total=(0,),
        models={0: ["existing"]},
        allow_share=False,
    )
    available_worker = _FakeScaleWorker(
        "worker-1:9978",
        launch_args,
        model_count=5,
        total=(0,),
        allow_share=False,
    )
    supervisor = _make_supervisor([full_worker, available_worker], launch_args)

    result = await supervisor.add_model_replica("demo")

    assert result["worker_address"] == available_worker.address
    assert full_worker.launches == []
    assert available_worker.launches[0]["gpu_idx"] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["idlefirst", "load-first"])
async def test_scale_up_skips_worker_with_exclusive_gpu_group(monkeypatch, strategy):
    monkeypatch.setattr(
        "xinference.core.supervisor.XINFERENCE_LAUNCH_STRATEGY", strategy
    )
    launch_args = {"n_gpu": 2, "gpu_idx": None, "n_worker": 1}
    reserved = _FakeScaleWorker("worker-0:9978", launch_args, total=(0, 1))
    allocation = await reserved.get_gpu_allocation_status()
    allocation.update(models={0: ["owner"], 1: ["owner"]}, exclusive=[0, 1])
    reserved.get_gpu_allocation_status = AsyncMock(return_value=allocation)
    available = _FakeScaleWorker(
        "worker-1:9978",
        launch_args,
        total=(0, 1),
        model_count=5,
        models={0: ["m1", "m2"], 1: ["m3", "m4"]},
    )
    supervisor = _make_supervisor([reserved, available], launch_args)

    result = await supervisor.add_model_replica("demo")

    assert result["worker_address"] == available.address
    assert not reserved.launches
    assert available.launches[0]["gpu_idx"] == (
        [0, 1] if strategy == "idlefirst" else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("pin_worker", [False, True])
async def test_ocria_nano_scale_up_uses_cpu_with_legacy_auto_placement(pin_worker):
    launch_args = {
        "model_type": "image",
        "model_name": "OCRia-nano-1",
        "n_gpu": "auto",
        "gpu_idx": [0],
        "n_worker": 1,
    }
    worker = _FakeScaleWorker(
        "worker-0:9978", launch_args, models={0: ["existing"]}, allow_share=False
    )
    supervisor = _make_supervisor([worker], launch_args)
    replica_config = (
        ReplicaConfig(devices=[DeviceConfig(worker_ip=worker.address)])
        if pin_worker
        else None
    )

    with pytest.raises(ValueError, match="OCRia-nano-1 is CPU-only"):
        await supervisor.add_model_replica(
            "demo",
            ReplicaConfig(
                devices=[DeviceConfig(worker_ip=worker.address, gpu_idx=[0])]
            ),
        )
    assert worker.launches == []

    await supervisor.add_model_replica("demo", replica_config)

    assert worker.launches[0]["n_gpu"] is None
    assert worker.launches[0]["gpu_idx"] is None


@pytest.mark.asyncio
async def test_scale_up_preserves_gpu_count_from_legacy_explicit_gpu_idx():
    launch_args = {"n_gpu": "auto", "gpu_idx": [0, 1], "n_worker": 1}
    full_worker = _FakeScaleWorker(
        "worker-0:9978",
        launch_args,
        model_count=0,
        total=(0, 1),
        models={0: ["demo"], 1: ["demo"]},
        allow_share=False,
    )
    available_worker = _FakeScaleWorker(
        "worker-1:9978",
        launch_args,
        model_count=1,
        total=(2, 3),
        allow_share=False,
    )
    supervisor = _make_supervisor([full_worker, available_worker], launch_args)

    await supervisor.add_model_replica("demo")

    assert full_worker.launches == []
    assert available_worker.launches[0]["n_gpu"] == 2
    assert available_worker.launches[0]["gpu_idx"] == [2, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize("report_new_replica", [False, True])
@pytest.mark.parametrize("other_worker", [False, True])
async def test_scale_up_reconciles_worker_replay_during_launch(
    report_new_replica, other_worker
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    if other_worker:
        # A replica on another worker keeps the same ReplicaInfo object alive
        # during replay. The replayed new id must not be appended a second time.
        survivor = _FakeScaleWorker("worker-1:9978", worker.launch_args)
        supervisor._replica_model_uid_to_worker["demo-rep0"] = survivor
        supervisor._model_uid_to_replica_info["demo"].replica_to_worker_refs[0] = [
            survivor
        ]
    original_launch = worker.launch_builtin_model

    async def launch_with_replay(**kwargs):
        await original_launch(**kwargs)
        uids = [] if other_worker else [build_replica_model_uid("demo", 0)]
        uids.extend(launch["model_uid"] for launch in worker.launches[:-1])
        if report_new_replica:
            uids.append(kwargs["model_uid"])
        supervisor._rebuild_worker_replica_state(
            worker, [{"replica_model_uid": uid} for uid in uids]
        )

    worker.launch_builtin_model = launch_with_replay
    results = await asyncio.wait_for(
        supervisor.add_model_replicas("demo", replica=2), timeout=2
    )

    assert [result["replica_id"] for result in results] == [1, 2]
    info = supervisor._model_uid_to_replica_info["demo"]
    assert info.active_replica_ids == [0, 1, 2]
    assert info.replica == 3
    assert [next(info.scheduler) for _ in range(3)] == [0, 1, 2]


@pytest.mark.asyncio
async def test_failed_scale_up_cleans_replica_replayed_during_load():
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    # Replica 1 went down with a dead worker; scale-up reuses its id.
    supervisor._unexpected_down_replicas = {("demo", 1): "demo"}

    async def fail_load(model_uid):
        # The worker reconnects and reports the replica before its load ends.
        await supervisor._restore_worker_inventory(
            worker,
            replica_states=[
                {"replica_model_uid": uid, "n_worker": 1, "shard": 0}
                for uid in ("demo-rep0", model_uid)
            ],
            apply_filter=False,
        )
        raise RuntimeError("load failed")

    worker.wait_for_load = fail_load
    with pytest.raises(RuntimeError, match="load failed"):
        await supervisor.add_model_replica("demo")

    assert worker.terminations == ["demo-rep1"]
    assert set(supervisor._replica_model_uid_to_worker) == {"demo-rep0"}
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
    assert [status.replica_id for status in statuses] == [0]
    # The replacement never served, so replica 1 is still down.
    assert supervisor._unexpected_down_replicas == {("demo", 1): "demo"}
    assert supervisor._replicas_loading == set()


@pytest.mark.asyncio
async def test_terminate_replica_reconciles_worker_replay_during_delete():
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    original_terminate = worker.terminate_model

    async def terminate_with_replay(model_uid, **kwargs):
        supervisor._rebuild_worker_replica_state(
            worker,
            [{"replica_model_uid": f"demo-rep{i}"} for i in (0, 1)],
        )
        await original_terminate(model_uid, **kwargs)
        await supervisor._status_guard_ref.update_replica_status(
            "demo", 1, {"status": "TERMINATED"}
        )

    worker.terminate_model = terminate_with_replay
    remaining = await asyncio.wait_for(
        supervisor.terminate_model_replica("demo", 1), timeout=2
    )

    assert remaining == 1
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    assert set(supervisor._replica_model_uid_to_worker) == {"demo-rep0"}
    statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
    assert [status.replica_id for status in statuses] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["worker", "worker_reply", "worker_handoff", "recovered_handoff", "status"],
)
async def test_retry_interrupted_drained_replica_deletion(failure, monkeypatch):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    survivor = object()
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    replicas = {"demo-rep0": survivor, "demo-rep1": target}
    worker.get_model = AsyncMock(side_effect=lambda model_uid: replicas[model_uid])
    worker.get_model_launch_status = AsyncMock(
        side_effect=lambda uid: "READY" if uid in replicas else None
    )
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )

    async def terminate(model_uid):
        if failure == "worker" and worker.terminate_model.await_count == 1:
            raise RuntimeError("Worker failed before deletion")
        replicas.pop(model_uid)
        if failure in ("worker_reply", "worker_handoff", "recovered_handoff"):
            raise RuntimeError("Worker reply lost after deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    status_guard = supervisor._status_guard_ref
    if failure == "status":
        update_instance = status_guard.update_instance_info

        async def update(model_uid, updates):
            if status_guard.update_instance_info.await_count == 1:
                raise RuntimeError("Status update failed after deletion")
            await update_instance(model_uid, updates)

        status_guard.update_instance_info = AsyncMock(side_effect=update)

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    with pytest.raises(RuntimeError, match="deletion"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == "unknown"
    assert not supervisor._upgrade_state.maintenance.idle()
    assert await supervisor.get_model("demo") is survivor

    if failure in ("worker_handoff", "recovered_handoff"):
        if failure == "recovered_handoff":
            survivor = replicas["demo-rep0"] = object()
        replacement = SimpleNamespace(
            address="worker-1:9978",
            get_extension_resources=AsyncMock(return_value={"extensions": {}}),
            worker_handoff_ready=AsyncMock(return_value=True),
            get_model=AsyncMock(side_effect=lambda model_uid: replicas[model_uid]),
            get_model_launch_status=AsyncMock(return_value=None),
            terminate_model=AsyncMock(),
        )
        snapshot = WorkerSnapshot(
            version=PROTOCOL_VERSION,
            ticket="replace-worker",
            source=worker.address,
            target=replacement.address,
            supervisor=supervisor.address,
            source_incarnation="source-instance",
            target_incarnation="target-instance",
            generation=1,
            devices=[],
            state={"_model_uid_to_model": dict(replicas)},
        )
        with monkeypatch.context() as patch:
            patch.setattr(xo, "actor_ref", AsyncMock(return_value=replacement))
            assert await supervisor.prepare_worker_handoff(snapshot, 10)
            await supervisor.confirm_worker_handoff(worker.address, snapshot.ticket)
            assert await supervisor.commit_worker_handoff(snapshot)
        worker.get_model.side_effect = ConnectionError("Source Worker exited")
        worker.get_model_launch_status.side_effect = ConnectionError(
            "Source Worker exited"
        )
        assert await supervisor.get_model("demo") is survivor

    if failure == "recovered_handoff":
        assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
            "cancelled"
        )
        assert not supervisor._upgrade_state.maintenance.idle()
        # The missing target must never be routed after commit, even before
        # the original DELETE retries the required status cleanup.
        assert set(supervisor._replica_model_uid_to_worker) == {"demo-rep0"}
        with pytest.raises(ValueError, match="drain was cancelled"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        for _ in range(6):
            assert await supervisor.get_model("demo") is survivor
        assert supervisor._upgrade_state.maintenance.idle()
        statuses = await status_guard.get_replica_statuses("demo")
        assert [status.replica_id for status in statuses] == [0]
        assert status_guard.instance_updates[-1] == (
            "demo",
            {"replica": 1, "status": "READY"},
        )
        worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")
        replacement.terminate_model.assert_not_awaited()
        return

    if failure == "worker":
        target.get_chat_routing_load.return_value = 1
        with pytest.raises(ValueError, match="no longer idle"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")
        target.get_chat_routing_load.return_value = 0

    for _ in range(2):
        assert await supervisor.terminate_drained_model_replica("demo", 1, "r1") == 1
    if failure == "worker_handoff":
        replacement.get_model_launch_status.assert_awaited_once_with("demo-rep1")
        replacement.terminate_model.assert_not_awaited()
        worker.get_model_launch_status.assert_not_awaited()
    assert worker.terminate_model.await_count == (2 if failure == "worker" else 1)
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == "succeeded"
    assert supervisor._upgrade_state.maintenance.idle()
    assert await supervisor.get_model("demo") is survivor
    statuses = await status_guard.get_replica_statuses("demo")
    assert [status.replica_id for status in statuses] == [0]
    assert status_guard.instance_updates[-1] == (
        "demo",
        {"replica": 1, "status": "READY"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["early_error", "late_error", "late_success"])
async def test_worker_eviction_cancels_drain_without_touching_redeployment(reply):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    original = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    worker.get_model = AsyncMock(return_value=original)
    worker.get_model_launch_status = AsyncMock(
        side_effect=ConnectionError("Worker exited")
    )
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )
    entered = asyncio.Event()
    resume = asyncio.Event()

    async def terminate(model_uid):
        entered.set()
        if reply != "early_error":
            await resume.wait()
        if reply != "late_success":
            raise ConnectionError("Worker exited during deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    delete = asyncio.create_task(
        supervisor.terminate_drained_model_replica("demo", 1, "r1")
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        if reply == "early_error":
            with pytest.raises(ConnectionError, match="Worker exited"):
                await delete
            assert (
                supervisor.get_manual_replica_drain("demo", 1, "r1")["status"]
                == "unknown"
            )
        assert not supervisor._upgrade_state.maintenance.idle()
        assert await supervisor._remove_dead_worker(worker.address, worker)
        assert "demo" not in supervisor._model_uid_to_replica_info
        assert (
            supervisor.get_manual_replica_drain("demo", 1, "r1")["status"]
            == "cancelled"
        )
        assert supervisor._upgrade_state.maintenance.idle()

        replacement = SimpleNamespace(
            address="worker-1:9978", terminate_model=AsyncMock()
        )
        model = object()
        replacement.get_model = AsyncMock(return_value=model)
        supervisor._rebuild_worker_replica_state(
            replacement,
            [{"replica_model_uid": f"demo-rep{i}"} for i in (0, 1)],
        )
        for i in (0, 1):
            await supervisor._status_guard_ref.update_replica_status(
                "demo", i, {"status": "READY", "worker_address": replacement.address}
            )

        resume.set()
        if reply == "late_success":
            with pytest.raises(ValueError, match="deployment changed"):
                await delete
        elif reply == "late_error":
            with pytest.raises(ConnectionError, match="Worker exited"):
                await delete
        with pytest.raises(ValueError, match="confirmed replica drain"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        assert (await supervisor.cancel_manual_replica_drain("demo", 1, "r1"))[
            "status"
        ] == "cancelled"
        assert not supervisor._replica_is_draining("demo", 1)
        assert await supervisor._get_replica_model("demo", 1) is model
        statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
        assert [(status.replica_id, status.status) for status in statuses] == [
            (0, "READY"),
            (1, "READY"),
        ]
        worker.get_model_launch_status.assert_not_awaited()
        replacement.terminate_model.assert_not_awaited()
        await asyncio.wait_for(supervisor._upgrade_state.pause(), timeout=1)
        supervisor._upgrade_state.resume()
    finally:
        resume.set()
        await asyncio.gather(delete, return_exceptions=True)


def _make_drain_pair(supervisor, worker, target_load=0):
    survivor = object()
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=target_load),
    )
    replicas = {"demo-rep0": survivor, "demo-rep1": target}
    worker.get_model = AsyncMock(side_effect=lambda model_uid: replicas[model_uid])
    worker.get_model_launch_status = AsyncMock(
        side_effect=lambda uid: "READY" if uid in replicas else None
    )
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )
    return survivor, target, replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_replica", [0, 1])
@pytest.mark.parametrize("phase", ["load_reply", "worker_preparation"])
async def test_worker_rejects_xavier_delete_when_replica_changes_after_verification(
    changed_replica, phase, monkeypatch
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, target, replicas = _make_drain_pair(supervisor, worker)
    local = WorkerActor("test", None, SimpleNamespace(), gpu_devices=[])
    local._model_uid_to_model = replicas
    local._model_uid_to_model_status = {
        uid: ModelStatus(model_state="ready") for uid in replicas
    }
    monkeypatch.setattr(local, "get_supervisor_ref", AsyncMock())
    worker.get_drain_replica_tokens = AsyncMock(
        side_effect=local.get_drain_replica_tokens
    )
    worker.terminate_drained_model = local.terminate_drained_model
    target.stop = AsyncMock()
    paused, resume = asyncio.Event(), asyncio.Event()

    async def pause():
        paused.set()
        await resume.wait()

    async def get_pool_addresses():
        if phase == "worker_preparation":
            await pause()
        return []

    async def get_chat_routing_load():
        if phase == "load_reply" and target.get_chat_routing_load.await_count == 3:
            await pause()
        return 0

    target.get_chat_routing_load.side_effect = get_chat_routing_load
    target.get_pool_addresses = get_pool_addresses
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = target.address = pool.external_address
        tracker, manager, _ = await _create_xavier_drain_actors(address)
        supervisor._block_tracker_mapping["demo"] = tracker
        supervisor._collective_manager_mapping["demo"] = manager
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
        deleted = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
        try:
            await asyncio.wait_for(paused.wait(), 5)
            assert await manager.get_retired_ranks() == {2}
            rank = changed_replica + 1
            await manager.unregister_rank(rank)
            await manager.register_rank(rank, address, update=True)
            # A new launch registration gets a fresh status even if xoscar
            # reuses the same address and UID for the replacement.
            local._model_uid_to_model_status[f"demo-rep{changed_replica}"] = (
                ModelStatus(model_state="ready")
            )
        finally:
            resume.set()
        with pytest.raises(DrainReplicaChanged):
            await asyncio.wait_for(deleted, 5)
        target.stop.assert_not_awaited()
        assert not local._drained_model_terminations
        assert all(
            status.model_state == "ready"
            for status in local._model_uid_to_model_status.values()
        )
        assert (
            supervisor.get_manual_replica_drain("demo", 1, "r1")["status"]
            == "cancelled"
        )
        assert supervisor._upgrade_state.maintenance.idle()
        assert not await manager.get_retired_ranks()


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_worker_handoff_cancellation_restores_retired_live_target(
    interrupted, monkeypatch
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, target, replicas = _make_drain_pair(supervisor, worker)
    retired, resume = asyncio.Event(), asyncio.Event()
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = target.address = pool.external_address
        tracker, manager, transfers = await _create_xavier_drain_actors(address)

        async def retire_rank(rank):
            await manager.retire_rank(rank)
            retired.set()
            await resume.wait()

        supervisor._block_tracker_mapping["demo"] = tracker
        supervisor._collective_manager_mapping["demo"] = SimpleNamespace(
            get_retired_ranks=manager.get_retired_ranks,
            retire_rank=retire_rank,
            restore_retired_rank=manager.restore_retired_rank,
        )
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
        delete = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
        try:
            await asyncio.wait_for(retired.wait(), 5)
            if interrupted:
                delete.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await delete

            replicas["demo-rep0"] = object()
            await manager.unregister_rank(1)
            await manager.register_rank(1, address, update=True)
            target_worker = SimpleNamespace(
                address="worker-1:9978",
                get_extension_resources=AsyncMock(return_value={"extensions": {}}),
                worker_handoff_ready=AsyncMock(return_value=True),
                get_model=AsyncMock(side_effect=lambda model_uid: replicas[model_uid]),
                get_model_launch_status=AsyncMock(return_value="READY"),
                get_replica_drain_status=AsyncMock(return_value="READY"),
                terminate_drained_model=AsyncMock(),
            )
            # Exercise cancellation in the Supervisor's committed-snapshot
            # path. Native Worker handoff preflight rejects Xavier models.
            snapshot = WorkerSnapshot(
                version=PROTOCOL_VERSION,
                ticket="replace-worker",
                source=worker.address,
                target=target_worker.address,
                supervisor=supervisor.address,
                source_incarnation="source-instance",
                target_incarnation="target-instance",
                generation=1,
                devices=[],
                state={"_model_uid_to_model": dict(replicas)},
            )
            with monkeypatch.context() as patch:
                patch.setattr(xo, "actor_ref", AsyncMock(return_value=target_worker))
                assert await supervisor.prepare_worker_handoff(snapshot, 10)
                await supervisor.confirm_worker_handoff(worker.address, snapshot.ticket)
                assert await supervisor.commit_worker_handoff(snapshot)
            assert supervisor._manual_replica_drains["demo"].cleanup_pending
            assert not supervisor._upgrade_state.maintenance.idle()
        finally:
            resume.set()
        if interrupted:
            delete = supervisor.terminate_drained_model_replica("demo", 1, "r1")
        with pytest.raises(ValueError, match="changed during manual"):
            await asyncio.wait_for(delete, 5)
        target_worker.terminate_drained_model.assert_not_awaited()
        assert not worker.terminations
        assert not await manager.get_retired_ranks()
        meshes, _ = await transfers[1].get_state()
        assert meshes == [[address] * 3]
        assert await supervisor._get_replica_model("demo", 1) is target
        assert supervisor._upgrade_state.maintenance.idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_retirement_reply", [False, True])
async def test_xavier_drain_preserves_target_route_during_worker_recovery(
    lost_retirement_reply, monkeypatch
):
    from ...model.llm.xavier.constants import DEFAULT_TRANSFER_ACTOR_UID

    # This fake worker has no GPUs. Recovery would otherwise wait for VRAM
    # on every GPU that NVML discovers on the test host.
    monkeypatch.setitem(sys.modules, "pynvml", None)
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, target, replicas = _make_drain_pair(supervisor, worker)
    native_pool = SimpleNamespace(remove_sub_pool=AsyncMock())
    local = WorkerActor("test", None, native_pool, gpu_devices=[])
    local._model_uid_to_model = replicas
    local._model_uid_to_model_status = {
        uid: ModelStatus(model_state="ready") for uid in replicas
    }
    worker.get_drain_replica_tokens = AsyncMock(
        side_effect=local.get_drain_replica_tokens
    )
    worker.get_replica_drain_status = AsyncMock(
        side_effect=local.get_replica_drain_status
    )
    worker.terminate_drained_model = local.terminate_drained_model
    monkeypatch.setattr(local, "get_supervisor_ref", AsyncMock(return_value=supervisor))
    uid = "demo-rep1"
    checking_load, reply_to_delete = asyncio.Event(), asyncio.Event()
    launching, resume_launch = asyncio.Event(), asyncio.Event()

    async def get_chat_routing_load():
        if target.get_chat_routing_load.await_count == 3:
            checking_load.set()
            await reply_to_delete.wait()
        return 0

    target.get_chat_routing_load.side_effect = get_chat_routing_load
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = target.address = pool.external_address
        tracker, manager, transfers = await _create_xavier_drain_actors(address)

        async def retire_rank(rank):
            await manager.retire_rank(rank)
            if lost_retirement_reply:
                raise ConnectionResetError("retirement reply lost")

        supervisor._block_tracker_mapping["demo"] = tracker
        supervisor._collective_manager_mapping["demo"] = SimpleNamespace(
            get_retired_ranks=manager.get_retired_ranks,
            retire_rank=retire_rank,
            restore_retired_rank=manager.restore_retired_rank,
            unregister_rank=manager.unregister_rank,
            register_rank=manager.register_rank,
        )
        local._model_uid_to_addr[uid] = address
        local._model_uid_to_launch_args[uid] = {
            "model_uid": uid,
            "xavier_config": {"rank": 2},
        }

        async def reap_crashed_model(model_uid, is_model_die=False):
            assert is_model_die and model_uid == uid
            replicas.pop(uid)
            local._model_uid_to_addr.pop(uid)
            local._model_uid_to_model_status[uid].model_state = "error"
            await xo.destroy_actor(transfers.pop(2))

        async def start_transfer_for_vllm(_):
            await xo.create_actor(
                _FakeTransferActor,
                address=address,
                uid=f"{DEFAULT_TRANSFER_ACTOR_UID}-2",
            )

        replacement = SimpleNamespace(
            address=address, start_transfer_for_vllm=start_transfer_for_vllm
        )

        async def launch_builtin_model(**kwargs):
            launching.set()
            await resume_launch.wait()
            replicas[uid] = replacement
            local._model_uid_to_addr[uid] = address
            local._model_uid_to_model_status[uid] = ModelStatus(model_state="loading")
            return address

        async def wait_for_load(model_uid):
            local._model_uid_to_model_status[model_uid].model_state = "ready"

        monkeypatch.setattr(local, "terminate_model", reap_crashed_model)
        monkeypatch.setattr(local, "launch_builtin_model", launch_builtin_model)
        monkeypatch.setattr(local, "wait_for_load", wait_for_load)
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
        delete = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
        if lost_retirement_reply:
            with pytest.raises(ConnectionResetError, match="retirement reply lost"):
                await delete
        else:
            await asyncio.wait_for(checking_load.wait(), 5)
        assert await manager.get_retired_ranks() == {2}

        recovery = asyncio.create_task(local.recover_sub_pool(address))
        try:
            await asyncio.wait_for(launching.wait(), 5)
            assert local.get_model_launch_status(uid) is None
            assert local.get_replica_drain_status(uid) == "CREATING"
            if lost_retirement_reply:
                delete = asyncio.create_task(
                    supervisor.terminate_drained_model_replica("demo", 1, "r1")
                )
            reply_to_delete.set()
            with pytest.raises(ValueError, match="still recovering"):
                await asyncio.wait_for(delete, 5)

            drain = supervisor.get_manual_replica_drain("demo", 1, "r1")
            assert drain["status"] == "unknown"
            assert uid in supervisor._replica_model_uid_to_worker
        finally:
            reply_to_delete.set()
            resume_launch.set()
            await asyncio.wait_for(recovery, 5)

        with pytest.raises(ValueError, match="changed during manual drain"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        assert not worker.terminations
        assert await supervisor._get_replica_model("demo", 1) is replacement
        assert not await manager.get_retired_ranks()
        assert supervisor._upgrade_state.maintenance.idle()


@pytest.mark.asyncio
@pytest.mark.parametrize("survivor_died", [False, True])
@pytest.mark.parametrize("reset_restore", [False, True])
async def test_xavier_delete_preserves_target_if_survivor_changes_during_retirement(
    survivor_died, reset_restore
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, target, replicas = _make_drain_pair(supervisor, worker)
    retired, resume_delete = asyncio.Event(), asyncio.Event()

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = target.address = pool.external_address
        tracker, manager, transfers = await _create_xavier_drain_actors(address)

        async def retire_rank(rank):
            await manager.retire_rank(rank)
            retired.set()
            await resume_delete.wait()

        restore_attempts = []

        async def restore_retired_rank(*args):
            restore_attempts.append(args)
            if reset_restore and len(restore_attempts) == 1:
                raise ConnectionResetError("restore interrupted")
            await manager.restore_retired_rank(*args)

        supervisor._block_tracker_mapping["demo"] = tracker
        supervisor._collective_manager_mapping["demo"] = SimpleNamespace(
            get_retired_ranks=manager.get_retired_ranks,
            retire_rank=retire_rank,
            restore_retired_rank=restore_retired_rank,
        )
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
        delete = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
        try:
            await asyncio.wait_for(retired.wait(), timeout=5)
            assert await manager.get_retired_ranks() == {2}
            if survivor_died:
                replicas.pop("demo-rep0")
                await xo.destroy_actor(transfers[1])
                await supervisor.mark_replica_dead("demo-rep0")
            else:
                replicas["demo-rep0"] = object()
                await manager.unregister_rank(1)
                await manager.register_rank(1, address, update=True)
        finally:
            resume_delete.set()
        if reset_restore:
            with pytest.raises(ConnectionResetError, match="restore interrupted"):
                await delete
            assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
                "unknown"
            )
            delete = supervisor.terminate_drained_model_replica("demo", 1, "r1")
        with pytest.raises(ValueError, match="changed during manual drain"):
            await delete

        assert not worker.terminations
        assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
            "cancelled"
        )
        await asyncio.gather(*supervisor._manual_drain_fence_tasks)
        assert supervisor._upgrade_state.maintenance.idle()
        assert not supervisor._replica_is_draining("demo", 1)
        assert await supervisor._get_replica_model("demo", 1) is target
        assert await manager.get_retired_ranks() == ({1} if survivor_died else set())
        await tracker.register_snapshot_blocks(0, [5], 2)
        assert await tracker.query_blocks(0, [(5, 0)]) == {2: {(5, 5, 0)}}
        meshes, released = await transfers[2].get_state()
        if survivor_died:
            assert meshes == []
            assert 1 in released
        else:
            assert meshes == [[address] * 3]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["draining", "drained", "unknown"])
async def test_unrenewed_manual_drain_expires(monkeypatch, stage):
    from .. import supervisor as supervisor_module

    monkeypatch.setattr(supervisor_module, "MANUAL_DRAIN_POLL_LEASE", 0.05)
    monkeypatch.setattr(supervisor_module, "MANUAL_DRAIN_DELETE_LEASE", 0.05)
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    survivor, target, _ = _make_drain_pair(
        supervisor, worker, target_load=1 if stage == "draining" else 0
    )
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    if stage == "draining":
        # Each poll renews the lease while the target still has work.
        for _ in range(4):
            assert not await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
            await asyncio.sleep(0.02)
    else:
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    if stage == "unknown":
        worker.terminate_model = AsyncMock(side_effect=RuntimeError("Worker failed"))
        with pytest.raises(RuntimeError, match="Worker failed"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == stage
    assert supervisor._replica_is_draining("demo", 1)

    await asyncio.sleep(0.1)
    if stage == "unknown":
        # The deletion outcome must be reconciled, so it never expires.
        assert (
            supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == "unknown"
        )
        assert not supervisor._upgrade_state.maintenance.idle()
        return
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
        "cancelled"
    )
    assert supervisor._upgrade_state.maintenance.idle()
    assert not supervisor._replica_is_draining("demo", 1)
    assert await supervisor._get_replica_model("demo", 1) is target
    with pytest.raises(ValueError, match="confirmed replica drain"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert worker.terminations == []


@pytest.mark.asyncio
async def test_api_renews_drain_while_a_long_request_holds_target(monkeypatch):
    import json

    from ...api.replica_drain import (
        ReplicaDrainMiddleware,
        ReplicaDrainRequests,
        track_model_lookup,
    )
    from ...api.restful_api import RESTfulAPI
    from .. import supervisor as supervisor_module

    monkeypatch.setattr(supervisor_module, "MANUAL_DRAIN_POLL_LEASE", 1.5)
    monkeypatch.delenv("XINFERENCE_API_HOST", raising=False)
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _make_drain_pair(supervisor, worker)
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._replica_drain_requests = tracker = ReplicaDrainRequests()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    selected = asyncio.Event()

    async def stream(_scope, _receive, _send):
        # A stream on the target outlives one lease period.
        track_model_lookup("demo").selected(SimpleNamespace(uid=b"demo-rep1"))
        selected.set()
        await asyncio.sleep(2.5)

    request = asyncio.create_task(
        ReplicaDrainMiddleware(stream, tracker)(
            {"type": "http", "method": "POST"}, AsyncMock(), AsyncMock()
        )
    )
    await selected.wait()
    response = await api.begin_model_replica_drain("demo", 1, "r1", timeout=10)
    assert request.done()
    assert json.loads(response.body)["status"] == "drained"
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == ("drained")
    assert not supervisor._upgrade_state.maintenance.idle()
    await supervisor.cancel_manual_replica_drain("demo", 1, "r1")


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", ["succeeded", "cancelled"])
async def test_finished_drain_request_id_cannot_be_reused(finished):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _make_drain_pair(supervisor, worker)
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    if finished == "cancelled":
        await supervisor.cancel_manual_replica_drain("demo", 1, "r1")
    else:
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
        assert await supervisor.terminate_drained_model_replica("demo", 1, "r1") == 1
        # A lost reply can still be retried before the ID is reused.
        assert await supervisor.terminate_drained_model_replica("demo", 1, "r1") == 1
        await supervisor.add_model_replica("demo")
        assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [
            0,
            1,
        ]

    with pytest.raises(ValueError, match=f"already finished as {finished}"):
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    if finished == "succeeded":
        # The replica now named 1 is a new one; the old ID must not report it
        # as removed.
        with pytest.raises(ValueError, match="already removed an earlier replica"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert worker.terminations == (["demo-rep1"] if finished == "succeeded" else [])
    assert (await supervisor.begin_manual_replica_drain("demo", 1, "r2"))[
        "status"
    ] == "draining"


class _LaunchAdmitted(Exception):
    pass


async def _launch_demo(supervisor, n_worker):
    for worker in supervisor._worker_address_to_worker.values():
        # The sharded path checks Worker registrations before admission.
        worker.get_model_registration = AsyncMock(return_value=True)
    return await supervisor.launch_builtin_model(
        model_uid="demo",
        model_name="qwen2.5-instruct",
        model_size_in_billions="0_5",
        model_format="pytorch",
        quantization="none",
        model_engine="vLLM",
        model_type="LLM",
        replica=2,
        n_worker=n_worker,
    )


async def _register_same_worker(supervisor, worker, monkeypatch):
    # The same Worker incarnation registers again with nothing left to report.
    supervisor._ownership_registry().incarnations[worker.address] = "original"
    worker.worker_incarnation = AsyncMock(return_value="original")
    worker.get_extension_resources = AsyncMock(return_value={"extensions": {}})
    worker.get_node_metadata = AsyncMock(return_value={"software_version": "4.2.1"})
    worker.update_system_settings = AsyncMock()
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=worker))
    monkeypatch.delenv("XINFERENCE_API_HOST", raising=False)
    await supervisor.add_worker(
        worker.address, replica_states=[], incarnation="original"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ordering", "callback"),
    [
        ("retry_rank0", None),
        ("retry_rank0", "registration"),
        ("retry_rank0", "eviction"),
        ("failed_terminated", None),
        ("failed_terminated", "registration"),
        ("failed_terminated", "eviction"),
        ("death_rank0", None),
    ],
)
async def test_drain_cleanup_reserves_model_uid_until_finished(
    monkeypatch, ordering, callback
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, _, replicas = _make_drain_pair(supervisor, worker)
    supervisor._schedule_autostart = lambda delay=0.0: autostarts.append(delay)
    autostarts: list = []

    async def terminate(model_uid):
        # The Worker removes the target and the DELETE reply is lost. Except
        # for death_rank0, the survivor also dies while the DELETE is open.
        replicas.pop(model_uid)
        if ordering != "death_rank0":
            replicas.pop("demo-rep0")
            await supervisor.mark_replica_dead("demo-rep0")
        raise RuntimeError("Worker reply lost after deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    status_guard = supervisor._status_guard_ref
    update_instance = status_guard.update_instance_info
    held, release = asyncio.Event(), asyncio.Event()
    cleanup_distributed = supervisor._cleanup_distributed_actors
    rank0_cleanups = []
    failed: list = []

    async def hold_rank0(model_uid, **kwargs):
        rank0_cleanups.append(model_uid)
        held.set()
        await release.wait()
        return await cleanup_distributed(model_uid, **kwargs)

    async def update_once(model_uid, updates):
        if updates == {"status": "TERMINATED"} and not failed:
            failed.append(updates)
            raise RuntimeError("StatusGuard unavailable")
        return await update_instance(model_uid, updates)

    async def run_callback():
        if callback == "registration":
            await _register_same_worker(supervisor, worker, monkeypatch)
        elif callback == "eviction":
            assert await supervisor._remove_dead_worker(worker.address, worker)
        if callback is not None:
            # The callback may end the drain, but not the cleanup it owes.
            assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] in (
                "unknown",
                "cancelled",
            )

    spares = [
        _FakeScaleWorker(f"worker-{index}:9978", {"n_gpu": None}) for index in (1, 2)
    ]

    async def assert_uid_reserved():
        # Enough Workers remain for the sharded path to reach admission.
        for spare in spares:
            supervisor._worker_address_to_worker[spare.address] = spare
        for n_worker in (1, 2):
            with pytest.raises(ValueError, match="r1 of model demo has not finished"):
                await _launch_demo(supervisor, n_worker)
        assert not supervisor._upgrade_state.maintenance.idle()

    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    with pytest.raises(RuntimeError, match="reply lost"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")

    if ordering == "retry_rank0":
        supervisor._cleanup_distributed_actors = hold_rank0
        owner = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
        await asyncio.wait_for(held.wait(), timeout=2)
        await run_callback()
        await assert_uid_reserved()
        release.set()
        with pytest.raises(ValueError, match="original replicas changed"):
            await owner
    elif ordering == "failed_terminated":
        status_guard.update_instance_info = update_once
        with pytest.raises(RuntimeError, match="StatusGuard unavailable"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        await run_callback()
        await assert_uid_reserved()
        # The original drain ID resumes the cleanup the callback left behind.
        with pytest.raises(ValueError, match="original replicas changed"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    else:
        supervisor._cleanup_distributed_actors = hold_rank0
        replicas.pop("demo-rep0")
        death = asyncio.create_task(supervisor.mark_replica_dead("demo-rep0"))
        await asyncio.wait_for(held.wait(), timeout=2)
        retry = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
        await asyncio.sleep(0.05)
        # The retry joins the death callback's cleanup instead of finishing
        # a second cleanup and releasing the UID early.
        assert not retry.done()
        await assert_uid_reserved()
        release.set()
        await death
        with pytest.raises(ValueError, match="original replicas changed"):
            await retry
    if ordering != "failed_terminated":
        assert rank0_cleanups == ["demo"]

    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
        "cancelled"
    )
    assert supervisor._upgrade_state.maintenance.idle()
    assert status_guard.instance_updates[-1] == ("demo", {"status": "TERMINATED"})
    assert autostarts
    worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")

    # The UID is released: a replacement passes admission. Stand in for the
    # rest of its launch with the state it publishes.
    supervisor._worker_address_to_worker[worker.address] = worker
    status_guard.set_instance_info = AsyncMock(side_effect=_LaunchAdmitted)
    with pytest.raises(_LaunchAdmitted):
        await _launch_demo(supervisor, 1)
    supervisor._model_uid_to_replica_info["demo"] = supervisor._build_replica_info(2)
    for replica_id in (0, 1):
        supervisor._replica_model_uid_to_worker[f"demo-rep{replica_id}"] = worker
        await status_guard.update_replica_status(
            "demo", replica_id, {"status": "READY", "worker_address": worker.address}
        )
    await status_guard.update_instance_info("demo", {"replica": 2, "status": "READY"})
    updates = len(status_guard.instance_updates)

    # Nothing from the old drain touches the replacement afterwards.
    with pytest.raises(ValueError, match="confirmed replica drain"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    await asyncio.sleep(0)
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0, 1]
    assert {"demo-rep0", "demo-rep1"} <= set(supervisor._replica_model_uid_to_worker)
    statuses = await status_guard.get_replica_statuses("demo")
    assert [(status.replica_id, status.status) for status in statuses] == [
        (0, "READY"),
        (1, "READY"),
    ]
    assert len(status_guard.instance_updates) == updates
    assert status_guard.instance_updates[-1] == (
        "demo",
        {"replica": 2, "status": "READY"},
    )
    worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupted", "phase", "callback", "hold_callback"),
    [
        (False, "row", "eviction", False),
        (False, "ready", "eviction", False),
        (False, "row", "registration", True),
        (True, "ready", "eviction", False),
        (True, "ready", "registration", False),
    ],
)
async def test_replica_drain_status_writes_finish_before_uid_reuse(
    monkeypatch, interrupted, phase, callback, hold_callback
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, _, replicas = _make_drain_pair(supervisor, worker)
    spare = _FakeScaleWorker("worker-1:9978", {"n_gpu": None})
    supervisor._worker_address_to_worker[spare.address] = spare
    autostarts = []
    supervisor._schedule_autostart = lambda delay=0.0: autostarts.append(delay)

    async def terminate(model_uid):
        replicas.pop(model_uid)
        if interrupted:
            raise ConnectionError("Worker reply lost after deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    guard = supervisor._status_guard_ref
    guard.set_instance_info = AsyncMock(side_effect=_LaunchAdmitted)
    remove_status, update_instance = (
        guard.remove_replica_status,
        guard.update_instance_info,
    )
    writing, release, callback_writing, release_callback = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def pause_remove(model_uid, replica_id):
        if phase == "row" and replica_id == 1 and not writing.is_set():
            writing.set()
            await release.wait()
        return await remove_status(model_uid, replica_id)

    async def pause_update(model_uid, updates):
        if phase == "ready" and updates == {"replica": 1, "status": "READY"}:
            writing.set()
            await release.wait()
        if hold_callback and updates == {"replica": 0, "status": "TERMINATED"}:
            callback_writing.set()
            await release_callback.wait()
        return await update_instance(model_uid, updates)

    guard.remove_replica_status = pause_remove
    guard.update_instance_info = pause_update
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    if interrupted:
        with pytest.raises(ConnectionError, match="reply lost"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        replicas["demo-rep0"] = object()
    delete = asyncio.create_task(
        supervisor.terminate_drained_model_replica("demo", 1, "r1")
    )
    worker_update = None
    try:
        await asyncio.wait_for(writing.wait(), timeout=2)
        replicas.clear()
        if callback == "registration":
            worker_update = asyncio.create_task(
                _register_same_worker(supervisor, worker, monkeypatch)
            )
        else:
            worker_update = asyncio.create_task(
                supervisor._remove_dead_worker(worker.address, worker)
            )
        if hold_callback:
            await asyncio.wait_for(callback_writing.wait(), timeout=2)
        else:
            await asyncio.wait_for(worker_update, timeout=2)
        assert "demo" not in supervisor._model_uid_to_replica_info
        with pytest.raises(ValueError, match="r1 of model demo has not finished"):
            await _launch_demo(supervisor, 1)
        assert not supervisor._upgrade_state.maintenance.idle()

        release.set()
        with pytest.raises(ValueError, match="deployment changed|drain was cancelled"):
            await asyncio.wait_for(delete, timeout=2)
        if hold_callback:
            # Both the original cleanup and the Worker lifecycle writer
            # must finish before the UID and maintenance hold are released.
            assert not supervisor._upgrade_state.maintenance.idle()
            with pytest.raises(ValueError, match="r1 of model demo has not finished"):
                await _launch_demo(supervisor, 1)
            release_callback.set()
            await asyncio.wait_for(worker_update, timeout=2)

        assert not supervisor._replica_model_uid_to_worker
        assert guard.instance_updates[-1][1]["status"] == "TERMINATED"
        assert supervisor._upgrade_state.maintenance.idle()
        assert autostarts
        with pytest.raises(_LaunchAdmitted):
            await _launch_demo(supervisor, 1)
        worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")
    finally:
        release.set()
        release_callback.set()
        await asyncio.gather(delete, return_exceptions=True)
        if worker_update is not None:
            await asyncio.gather(worker_update, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ready_written", "fail_survivor_status"),
    [(False, False), (True, False), (True, True)],
)
async def test_drain_cleanup_publishes_survivor_death(
    ready_written, fail_survivor_status
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, _, replicas = _make_drain_pair(supervisor, worker)
    autostarts = []
    supervisor._schedule_autostart = lambda delay=0.0: autostarts.append(delay)
    cleanup_distributed = AsyncMock(wraps=supervisor._cleanup_distributed_actors)
    supervisor._cleanup_distributed_actors = cleanup_distributed

    async def terminate(model_uid):
        replicas.pop(model_uid)
        raise RuntimeError("Worker reply lost after deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    status_guard = supervisor._status_guard_ref
    update_instance = status_guard.update_instance_info
    remove_status = status_guard.remove_replica_status
    publishing, release = asyncio.Event(), asyncio.Event()
    failed = False

    async def pause_ready(model_uid, updates):
        if updates != {"replica": 1, "status": "READY"}:
            return await update_instance(model_uid, updates)
        if ready_written:
            await update_instance(model_uid, updates)
        publishing.set()
        await release.wait()
        if not ready_written:
            await update_instance(model_uid, updates)

    async def remove_once(model_uid, replica_id):
        nonlocal failed
        if fail_survivor_status and replica_id == 0 and not failed:
            failed = True
            raise RuntimeError("StatusGuard unavailable")
        return await remove_status(model_uid, replica_id)

    status_guard.remove_replica_status = remove_once
    status_guard.update_instance_info = pause_ready
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    with pytest.raises(RuntimeError, match="reply lost"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")

    # The survivor was recreated, so the retry abandons the original drain
    # and publishes the new actor as the only live replica.
    replicas["demo-rep0"] = object()
    retry = asyncio.create_task(
        supervisor.terminate_drained_model_replica("demo", 1, "r1")
    )
    await asyncio.wait_for(publishing.wait(), timeout=2)
    replicas.pop("demo-rep0")
    try:
        # The callback hands off the eviction without waiting for publication.
        await asyncio.wait_for(supervisor.mark_replica_dead("demo-rep0"), timeout=2)
        assert not supervisor._replica_model_uid_to_worker
        assert not supervisor._upgrade_state.maintenance.idle()
    finally:
        release.set()
    if fail_survivor_status:
        with pytest.raises(RuntimeError, match="StatusGuard unavailable"):
            await asyncio.wait_for(retry, timeout=2)
        assert not supervisor._upgrade_state.maintenance.idle()
        retry = asyncio.create_task(
            supervisor.terminate_drained_model_replica("demo", 1, "r1")
        )
    with pytest.raises(ValueError, match="original replicas changed"):
        await asyncio.wait_for(retry, timeout=2)

    assert "demo" not in supervisor._model_uid_to_replica_info
    assert not supervisor._replica_model_uid_to_worker
    assert await status_guard.get_replica_statuses("demo") == []
    assert status_guard.instance_updates[-1] == ("demo", {"status": "TERMINATED"})
    assert supervisor._upgrade_state.maintenance.idle()
    assert autostarts == [0.0]
    cleanup_distributed.assert_awaited_once_with("demo", terminate_rank0_on_worker=True)
    worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")
    status_guard.set_instance_info = AsyncMock(side_effect=_LaunchAdmitted)
    with pytest.raises(_LaunchAdmitted):
        await _launch_demo(supervisor, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["replica_status", "terminated_status"])
async def test_drain_cleanup_stays_retryable_after_status_failure(failure):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, _, replicas = _make_drain_pair(supervisor, worker)
    autostarts = []
    supervisor._schedule_autostart = lambda delay=0.0: autostarts.append(delay)

    async def terminate(model_uid):
        # The Worker removes the target, then the survivor dies while the
        # DELETE is still in flight, and the DELETE reply is lost.
        replicas.pop(model_uid)
        replicas.pop("demo-rep0")
        await supervisor.mark_replica_dead("demo-rep0")
        raise RuntimeError("Worker reply lost after deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    status_guard = supervisor._status_guard_ref
    remove_status = status_guard.remove_replica_status
    update_instance = status_guard.update_instance_info
    failed = []

    async def remove_once(model_uid, replica_id):
        if failure == "replica_status" and replica_id == 1 and not failed:
            failed.append(replica_id)
            raise RuntimeError("StatusGuard unavailable")
        return await remove_status(model_uid, replica_id)

    async def update_once(model_uid, updates):
        # Only the final write that takes the model offline fails once.
        if failure == "terminated_status" and updates == {"status": "TERMINATED"}:
            if not failed:
                failed.append(updates)
                raise RuntimeError("StatusGuard unavailable")
        return await update_instance(model_uid, updates)

    status_guard.remove_replica_status = remove_once
    status_guard.update_instance_info = update_once
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    with pytest.raises(RuntimeError, match="reply lost"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    with pytest.raises(RuntimeError, match="StatusGuard unavailable"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == "unknown"
    assert not supervisor._upgrade_state.maintenance.idle()
    assert not autostarts
    assert ("demo", {"status": "TERMINATED"}) not in status_guard.instance_updates

    with pytest.raises(ValueError, match="original replicas changed"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
        "cancelled"
    )
    assert supervisor._upgrade_state.maintenance.idle()
    assert "demo" not in supervisor._model_uid_to_replica_info
    assert await status_guard.get_replica_statuses("demo") == []
    assert status_guard.instance_updates[-1] == ("demo", {"status": "TERMINATED"})
    assert autostarts
    worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "survivor_dead",
        "survivor_dead_after_deletion",
        "survivor_dead_probe_failed",
        "target_dead",
        "target_recreated",
    ],
)
async def test_online_worker_replica_change_releases_interrupted_drain(change):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    survivor = object()
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    replicas = {"demo-rep0": survivor, "demo-rep1": target}
    worker.get_model = AsyncMock(side_effect=lambda model_uid: replicas[model_uid])
    worker.get_model_launch_status = AsyncMock(
        side_effect=lambda uid: "READY" if uid in replicas else None
    )
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )
    autostarts = []
    supervisor._schedule_autostart = lambda delay=0.0: autostarts.append(delay)
    target_deleted = change in (
        "survivor_dead_after_deletion",
        "survivor_dead_probe_failed",
    )

    async def terminate(model_uid):
        if target_deleted:
            replicas.pop(model_uid)
            raise RuntimeError("Worker reply lost after deletion")
        raise RuntimeError("Worker failed before deletion")

    worker.terminate_model = AsyncMock(side_effect=terminate)
    await supervisor.begin_manual_replica_drain("demo", 1, "r1")
    assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
    with pytest.raises(RuntimeError, match="deletion"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == "unknown"
    assert not supervisor._upgrade_state.maintenance.idle()

    if change == "target_recreated":
        # The Worker recovered the target's subpool as a new actor and kept
        # its route; the Supervisor learns of it only on retry.
        replicas["demo-rep1"] = recreated = SimpleNamespace(
            fence_peer_cache_leases=AsyncMock(return_value=0),
            get_chat_routing_load=AsyncMock(return_value=0),
        )
        with pytest.raises(ValueError, match="replica changed"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        assert await supervisor.get_model("demo") in (survivor, recreated)
        assert await supervisor._get_replica_model("demo", 1) is recreated
    else:
        dead = "demo-rep1" if change == "target_dead" else "demo-rep0"
        replicas.pop(dead, None)
        if change == "survivor_dead_probe_failed":
            worker.get_model_launch_status.side_effect = ConnectionError(
                "Worker status probe failed"
            )
        await supervisor.mark_replica_dead(dead)
        if change == "survivor_dead_probe_failed":
            assert (
                supervisor.get_manual_replica_drain("demo", 1, "r1")["status"]
                == "unknown"
            )
            worker.get_model_launch_status.side_effect = lambda uid: (
                "READY" if uid in replicas else None
            )
            with pytest.raises(ValueError, match="original replicas changed"):
                await supervisor.terminate_drained_model_replica("demo", 1, "r1")

    assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
        "cancelled"
    )
    assert supervisor._upgrade_state.maintenance.idle()
    # Resuming after the pause below schedules Autostart on its own.
    scheduled = list(autostarts)
    await asyncio.wait_for(supervisor._upgrade_state.pause(), timeout=1)
    supervisor._upgrade_state.resume()
    with pytest.raises(ValueError, match="confirmed replica drain"):
        await supervisor.terminate_drained_model_replica("demo", 1, "r1")
    assert (await supervisor.cancel_manual_replica_drain("demo", 1, "r1"))[
        "status"
    ] == "cancelled"
    worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")

    statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
    if target_deleted:
        # Neither replica of the original pair is left, so the model goes
        # offline and Autostart owns relaunching it.
        assert "demo" not in supervisor._model_uid_to_replica_info
        assert "demo-rep1" not in supervisor._replica_model_uid_to_worker
        assert statuses == []
        assert supervisor._status_guard_ref.instance_updates[-1] == (
            "demo",
            {"status": "TERMINATED"},
        )
        assert scheduled
        return
    live = {"survivor_dead": 1, "target_dead": 0, "target_recreated": None}[change]
    if live is None:
        assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [
            0,
            1,
        ]
    else:
        assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [
            live
        ]
        # The remaining replica is routable again, not held out as draining.
        assert not supervisor._replica_is_draining("demo", live)
        assert await supervisor.get_model("demo") is replicas[f"demo-rep{live}"]
        assert [status.replica_id for status in statuses] == [live]
    assert not scheduled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registration", ["replay", "replay_unverified", "restart", "recreated_target"]
)
async def test_worker_registration_reconciles_interrupted_drain(
    monkeypatch, registration
):
    import json

    from fastapi import HTTPException

    from ...api.replica_drain import ReplicaDrainRequests
    from ...api.restful_api import RESTfulAPI

    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    survivor = object()
    target = SimpleNamespace(
        fence_peer_cache_leases=AsyncMock(return_value=0),
        get_chat_routing_load=AsyncMock(return_value=0),
    )
    models = {"demo-rep0": survivor, "demo-rep1": target}
    worker.get_model = AsyncMock(side_effect=lambda model_uid: models[model_uid])
    worker.get_model_launch_status = AsyncMock(
        side_effect=lambda uid: "READY" if uid in models else None
    )
    supervisor.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_engine": "vLLM"}
    )
    supervisor._schedule_autostart = lambda: None
    supervisor._ownership_registry().incarnations[worker.address] = "original"
    replacement = SimpleNamespace(address=worker.address, terminate_model=AsyncMock())
    replacement_model = object()
    replacement.get_model = AsyncMock(return_value=replacement_model)
    replacement.get_model_launch_status = AsyncMock(return_value=None)
    registering = replacement if registration == "restart" else worker
    incarnation = "replacement" if registration == "restart" else "original"
    registering.worker_incarnation = AsyncMock(return_value=incarnation)
    registering.get_extension_resources = AsyncMock(return_value={"extensions": {}})
    registering.get_node_metadata = AsyncMock(
        return_value={"software_version": "4.2.1"}
    )
    registering.update_system_settings = AsyncMock()
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=registering))
    monkeypatch.delenv("XINFERENCE_API_HOST", raising=False)
    inventory = [{"replica_model_uid": uid} for uid in models]

    async def terminate(model_uid):
        lookup = worker.get_model.side_effect
        if registration == "replay_unverified":
            # The replay cannot confirm the survivor in time, but the DELETE
            # in flight still owns the drain and confirms the target is gone.
            worker.get_model.side_effect = asyncio.TimeoutError
        await supervisor.add_worker(
            worker.address,
            replica_states=[] if registration == "restart" else inventory,
            incarnation=incarnation,
        )
        worker.get_model.side_effect = lookup
        if registration == "restart":
            raise ConnectionError("Worker exited during deletion")
        models.pop(model_uid)
        if registration == "recreated_target":
            models[model_uid] = replacement_model

    worker.terminate_model = AsyncMock(side_effect=terminate)
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._app = SimpleNamespace()
    api._replica_drain_requests = ReplicaDrainRequests()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    response = await api.begin_model_replica_drain("demo", 1, "r1", timeout=1)
    assert json.loads(response.body)["status"] == "drained"

    if registration in ("replay", "replay_unverified"):
        for _ in range(2):
            response = await asyncio.wait_for(
                api.terminate_model_replica("demo", 1, "r1"), timeout=2
            )
            assert json.loads(response.body) == {"remaining_replicas": 1}
        assert (
            supervisor.get_manual_replica_drain("demo", 1, "r1")["status"]
            == "succeeded"
        )
        assert await supervisor.get_model("demo") is survivor
        assert "demo-rep1" not in supervisor._replica_model_uid_to_worker
        assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    else:
        with pytest.raises(HTTPException) as failure:
            await asyncio.wait_for(api.terminate_model_replica("demo", 1, "r1"), 2)
        if registration == "restart":
            assert failure.value.status_code == 500
            assert "demo" not in supervisor._model_uid_to_replica_info
            await supervisor.add_worker(
                worker.address, replica_states=inventory, incarnation=incarnation
            )
        else:
            assert failure.value.status_code == 400
        assert (
            supervisor.get_manual_replica_drain("demo", 1, "r1")["status"]
            == "cancelled"
        )
        with pytest.raises(HTTPException) as retry:
            await api.terminate_model_replica("demo", 1, "r1")
        assert retry.value.status_code == 400
        assert await supervisor._get_replica_model("demo", 1) is replacement_model
        replacement.terminate_model.assert_not_awaited()
        replacement.get_model_launch_status.assert_not_awaited()
    worker.terminate_model.assert_awaited_once_with(model_uid="demo-rep1")
    assert supervisor._upgrade_state.maintenance.idle()
    await asyncio.wait_for(supervisor._upgrade_state.pause(), timeout=1)
    supervisor._upgrade_state.resume()


@pytest.mark.asyncio
@pytest.mark.parametrize("replay_phase", ["cancel", "cleanup", "after_worker_eviction"])
async def test_worker_reregistration_keeps_xavier_rank_cleanup(
    monkeypatch, replay_phase
):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor.add_model_replica("demo")
    _, target, replicas = _make_drain_pair(supervisor, worker)
    supervisor._schedule_autostart = lambda: None
    supervisor._ownership_registry().incarnations[worker.address] = "original"
    worker.worker_incarnation = AsyncMock(return_value="original")
    worker.get_extension_resources = AsyncMock(return_value={"extensions": {}})
    worker.get_node_metadata = AsyncMock(return_value={"software_version": "5.0.1"})
    worker.update_system_settings = AsyncMock()
    monkeypatch.delenv("XINFERENCE_API_HOST", raising=False)

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        address = target.address = pool.external_address
        tracker, manager, transfers = await _create_xavier_drain_actors(address)

        async def retire_rank(rank):
            await manager.retire_rank(rank)
            raise ConnectionResetError("retirement reply lost")

        supervisor._block_tracker_mapping["demo"] = tracker
        supervisor._collective_manager_mapping["demo"] = SimpleNamespace(
            get_retired_ranks=manager.get_retired_ranks,
            retire_rank=retire_rank,
            restore_retired_rank=manager.restore_retired_rank,
            unregister_rank=manager.unregister_rank,
            register_rank=manager.register_rank,
        )
        await supervisor.begin_manual_replica_drain("demo", 1, "r1")
        assert await supervisor.confirm_manual_replica_drain("demo", 1, "r1")
        with pytest.raises(ConnectionResetError, match="retirement reply lost"):
            await supervisor.terminate_drained_model_replica("demo", 1, "r1")
        assert await manager.get_retired_ranks() == {2}

        survivor = SimpleNamespace(address=address, start_transfer_for_vllm=AsyncMock())

        async def launch_builtin_model(**kwargs):
            replicas["demo-rep0"] = survivor
            return address

        recovery_worker = SimpleNamespace(
            _model_uid_to_model=replicas,
            get_supervisor_ref=AsyncMock(return_value=supervisor),
            launch_builtin_model=launch_builtin_model,
            wait_for_load=AsyncMock(),
        )
        await WorkerActor.recover_model(
            recovery_worker, {"model_uid": "demo-rep0", "xavier_config": {"rank": 1}}
        )
        assert (await transfers[1].get_state())[0] == []

        checking_old_inventory, resume_cleanup = asyncio.Event(), asyncio.Event()
        publishing_inventory, resume_publication = asyncio.Event(), asyncio.Event()
        registration = None
        status = worker.get_replica_drain_status

        async def get_replica_drain_status(model_uid):
            if not checking_old_inventory.is_set():
                checking_old_inventory.set()
                await resume_cleanup.wait()
            return await status(model_uid)

        if replay_phase == "after_worker_eviction":
            assert await supervisor._remove_dead_worker(worker.address, worker)
            assert supervisor.get_manual_replica_drain("demo", 1, "r1")["status"] == (
                "cancelled"
            )
            assert supervisor._upgrade_state.maintenance.idle()
            publish = supervisor._rebuild_worker_status_guard_state

            async def publish_status(*args, **kwargs):
                publishing_inventory.set()
                await resume_publication.wait()
                await publish(*args, **kwargs)

            monkeypatch.setattr(
                supervisor, "_rebuild_worker_status_guard_state", publish_status
            )
        if replay_phase == "cleanup":
            worker.get_replica_drain_status = get_replica_drain_status
            retry = asyncio.create_task(
                supervisor.terminate_drained_model_replica("demo", 1, "r1")
            )
        try:
            if replay_phase == "cleanup":
                await asyncio.wait_for(checking_old_inventory.wait(), 5)
            inventory = [{"replica_model_uid": uid} for uid in replicas]
            with monkeypatch.context() as patch:
                patch.setattr(xo, "actor_ref", AsyncMock(return_value=worker))
                for _ in range(1 if replay_phase == "after_worker_eviction" else 2):
                    replay = supervisor.add_worker(
                        worker.address, replica_states=inventory, incarnation="original"
                    )
                    if replay_phase == "after_worker_eviction":
                        registration = asyncio.create_task(replay)
                        await asyncio.wait_for(publishing_inventory.wait(), 5)
                    else:
                        await replay
                    drain = supervisor._manual_replica_drains["demo"]
                    assert drain.status == "cancelled"
                    assert drain.cleanup_pending
                    assert (
                        drain.topology is supervisor._model_uid_to_replica_info["demo"]
                    )
                    assert not supervisor._upgrade_state.maintenance.idle()
            resume_cleanup.set()
            if replay_phase != "cleanup":
                retry = supervisor.terminate_drained_model_replica("demo", 1, "r1")
            with pytest.raises(ValueError, match="changed during manual drain"):
                await asyncio.wait_for(retry, 5)
            if registration is not None:
                assert not supervisor._upgrade_state.maintenance.idle()
        finally:
            resume_cleanup.set()
            resume_publication.set()
            if registration is not None:
                await asyncio.wait_for(registration, 5)
        assert not drain.cleanup_pending
        assert supervisor._upgrade_state.maintenance.idle()
        assert not worker.terminations
        assert await supervisor._get_replica_model("demo", 1) is target
        assert not await manager.get_retired_ranks()
        assert (await transfers[1].get_state())[0] == [[address] * 3]
        await tracker.register_snapshot_blocks(0, [7], 2)
        assert await tracker.query_blocks(0, [(7, 0)], exclude_rank=1) == {
            2: {(7, 7, 0)}
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [False, True])
async def test_delete_terminated_replica_without_route(active):
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    await supervisor._status_guard_ref.update_replica_status(
        "demo", 2, {"status": "TERMINATED", "replica_model_uid": "demo-rep2"}
    )
    # Another retained terminal record must not inflate the running count.
    await supervisor._status_guard_ref.update_replica_status(
        "demo", 3, {"status": "TERMINATED", "replica_model_uid": "demo-rep3"}
    )
    if active:
        supervisor._model_uid_to_replica_info["demo"].active_replica_ids.append(2)
    supervisor._unexpected_down_replicas[("demo", 2)] = "demo"

    assert await supervisor.terminate_model_replica("demo", 2) == 1
    assert supervisor._model_uid_to_replica_info["demo"].active_replica_ids == [0]
    statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
    assert [status.replica_id for status in statuses] == [0, 3]
    assert supervisor._status_guard_ref.instance_updates[-1] == (
        "demo",
        {"replica": 1, "status": "READY"},
    )
    assert ("demo", 2) not in supervisor._unexpected_down_replicas
    assert worker.terminations == []


@pytest.mark.asyncio
async def test_delete_terminal_record_without_active_model():
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    supervisor._model_uid_to_replica_info.clear()
    supervisor._replica_model_uid_to_worker.clear()
    await supervisor._status_guard_ref.update_replica_status(
        "demo", 0, {"status": "TERMINATED"}
    )

    assert await supervisor.terminate_model_replica("demo", 0) == 0
    assert await supervisor._status_guard_ref.get_replica_statuses("demo") == []
    assert supervisor._status_guard_ref.instance_updates[-1] == (
        "demo",
        {"replica": 0, "status": "TERMINATED"},
    )


@pytest.mark.asyncio
async def test_delete_missing_ready_replica_still_rejects():
    worker = _FakeScaleWorker("worker-0:9978", {"n_gpu": None})
    supervisor = _make_supervisor([worker], worker.launch_args)
    supervisor._replica_model_uid_to_worker.clear()

    with pytest.raises(ValueError, match="Model not found"):
        await supervisor.terminate_model_replica("demo", 0)
    statuses = await supervisor._status_guard_ref.get_replica_statuses("demo")
    assert [status.replica_id for status in statuses] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
@pytest.mark.parametrize("enabled", [True, False])
async def test_scale_up_preserves_auto_cache_policy(engine, enabled):
    launch_args = {
        "n_worker": 1,
        "n_gpu": None,
        "model_engine": engine,
        "enable_weight_cache": None,
    }
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    worker.cache_enabled = enabled
    supervisor = _make_supervisor([worker], launch_args)
    await supervisor.add_model_replica("demo")
    assert worker.launches[0]["enable_weight_cache"] is None
    assert worker.launch_args["enable_weight_cache"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["embedding", "rerank"])
@pytest.mark.parametrize("cache_kwargs", [{}, {"enable_weight_cache": None}])
async def test_non_llm_scale_up_does_not_query_weight_retention(
    model_type, cache_kwargs
):
    launch_args = {
        "model_type": model_type,
        "model_engine": "vLLM",
        "n_worker": 1,
        "n_gpu": None,
        **cache_kwargs,
    }
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    worker.get_model_reload_config = AsyncMock(
        side_effect=ValueError("Requires WeightCachedModel")
    )
    supervisor = _make_supervisor([worker], launch_args)
    await supervisor.add_model_replica("demo")
    worker.get_model_reload_config.assert_not_called()
    assert len(worker.launches) == 1
    assert "enable_weight_cache" not in worker.launches[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vLLM", "SGLang"])
async def test_cross_engine_scale_up_remains_scalable_after_source_removal(engine):
    launch_args = {
        "model_type": "LLM",
        "model_engine": "Transformers",
        "n_worker": 1,
        "n_gpu": None,
    }
    worker = _FakeScaleWorker("worker-0:9978", launch_args)
    supervisor = _make_supervisor([worker], launch_args)
    first = await supervisor.add_model_replica("demo", model_engine=engine)
    assert first["replica_id"] == 1
    await supervisor.terminate_model_replica("demo", 0)
    # The surviving replica now supplies the saved launch args. On a supported
    # model host Auto would enable retention unless scale-up explicitly opts out.
    worker.launch_args = dict(worker.launches[0])
    worker.cache_enabled = worker.launch_args.get("enable_weight_cache") is not False
    second = await supervisor.add_model_replica("demo")
    assert second["replica_id"] == 2
    assert all(args["enable_weight_cache"] is None for args in worker.launches)
