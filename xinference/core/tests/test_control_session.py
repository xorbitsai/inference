# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import contextlib
import copy
import json
import os
import pickle
import sys
import threading
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import xoscar as xo
from xoscar.backends.router import Router

from xinference import extensions

from .. import model as model_module
from .. import supervisor as supervisor_module
from .. import worker as worker_module
from ..cache_tracker import CacheTrackerActor
from ..control_session import (
    CONTROL_CONTEXT_KEY,
    READ_ONLY_WORKER_RPCS,
    ControlContext,
    ControllerSession,
    ControlSessionRejected,
    WorkerControlFence,
    check_control_session,
    run_worker_control_callback,
)
from ..lifecycle import (
    WorkerLifecycle,
    WorkerPhase,
    management_cleanup,
    management_operation,
    spawn_management_task,
)
from ..model import ModelActor
from ..supervisor import SupervisorActor, WorkerStatus
from ..worker import ModelStatus, WorkerActor
from .test_worker_handoff import CounterModel, HandoffSupervisor, HandoffWorker


@pytest.mark.asyncio
async def test_catalog_replacement_does_not_yield_after_ready_publication(monkeypatch):
    from ..worker_handoff import CustomModelState

    fence, authority = setup_fence()
    worker = WorkerActor("supervisor:1234", None, SimpleNamespace(), [])
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    restored, exposed = [], []
    validate = fence._validate

    async def observed(owner, phases):
        await validate(owner, phases)
        if fence.ready:
            # A validation await after readiness would let queued commands see
            # the catalog before its replacement.
            await asyncio.sleep(0)
            exposed.append(bool(restored))

    def restore(owner, models, **kwargs):
        assert fence.ready and asyncio.current_task() in fence.lifecycle._tasks
        restored.append(models)

    monkeypatch.setattr(fence, "_validate", observed)
    monkeypatch.setattr(CustomModelState, "restore", restore)
    assert (
        await worker.install_controller_session(
            authority.owner.to_dict(), custom_models={}
        )
    )["ready"]
    assert restored == [{}]
    assert all(exposed)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_session", [False, True])
async def test_failed_catalog_install_closes_admission(same_session):
    fence, authority = setup_fence()
    worker = WorkerActor("supervisor:1234", None, SimpleNamespace(), [])
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    if same_session:
        await worker.install_controller_session(authority.owner.to_dict())
    with pytest.raises(ValueError, match="custom model catalog"):
        await worker.install_controller_session(
            authority.owner.to_dict(), custom_models={"unknown": {}}
        )
    assert not worker.controller_session_status()["ready"]
    with pytest.raises(ControlSessionRejected, match="fence_pending"):
        async with fence.command(command(authority.owner)):
            pytest.fail("A failed catalog install must close command admission")


def session(term=1, **changes):
    return replace(
        ControllerSession("cluster", "candidate", f"boot-{term}", term), **changes
    )


def command(owner, operation="operation"):
    return ControlContext(owner, operation)


class Authority:
    def __init__(self, owner, phase="active"):
        self.owner, self.phase = owner, phase
        self.unavailable = False
        self.calls = 0

    async def validate(self, owner, *, phases):
        self.calls += 1
        if self.unavailable:
            raise RuntimeError("private-database-url-do-not-expose")
        if owner != self.owner or self.phase not in phases:
            raise ControlSessionRejected("authority_rejected")


def setup_fence(owner=None, phase="active"):
    authority = Authority(owner or session(), phase)
    return WorkerControlFence(authority, WorkerLifecycle(active=True)), authority


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase", ["reserved", "admitted", "prepared", "exporting", "exported"]
)
async def test_takeover_fences_only_previous_registration_drain(phase):
    from ..exceptions import DrainReplicaChanged

    fence, authority = setup_fence()
    worker = WorkerActor("supervisor:1234", None, SimpleNamespace(), [])
    worker.address = "worker:1234"
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    uid = "model-rep1"
    actor = ModelActor.__new__(ModelActor)
    started, finish = asyncio.Event(), asyncio.Event()
    cache = SimpleNamespace(
        release_scale_in=AsyncMock(), renew_scale_in=AsyncMock(return_value=True)
    )

    async def export(lease):
        started.set()
        await finish.wait()

    actor._model = SimpleNamespace(
        model_uid="model", preserve_replica_prefix_cache=export
    )
    actor._replica_model_uid = uid
    actor._model_state = "ready"
    actor._replica_idle_since = 0
    actor._replica_concurrency = 2
    actor._request_limits = float("inf")
    actor._serve_count = 0
    worker._model_uid_to_model[uid] = actor
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")

    async def reserve():
        return await worker.reserve_scale_in_drain(
            uid,
            actor,
            await actor.scale_in_registration(),
            **{CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()},
        )

    await worker.install_controller_session(authority.owner.to_dict())
    assert not worker.controller_session_status().get("scale_in_reserved")
    old = await reserve()
    assert worker.controller_session_status()["scale_in_reserved"]
    tokens = worker.get_drain_replica_tokens({uid: actor}, drain_ticket=old)
    if phase != "reserved":
        assert await actor.begin_replica_drain(0, old)
        await worker.install_controller_session(authority.owner.to_dict())
        assert not actor._can_accept_chat_request()
    if phase in {"prepared", "exporting", "exported"}:
        await worker.prepare_scale_in_handoff(
            uid,
            actor,
            old,
            cache,
            "lease",
            **{CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()},
        )
    if phase in {"exporting", "exported"}:
        task = asyncio.create_task(
            actor.preserve_replica_prefix_cache("lease", old, cache)
        )
        await asyncio.wait_for(started.wait(), 2)
        if phase == "exported":
            finish.set()
            await task
        drain = worker._scale_in_drains[uid]
        with pytest.raises(DrainReplicaChanged):
            await reserve()
        assert worker._scale_in_drains[uid] is drain
        assert drain.renewal is not None and not drain.renewal.done()
        worker._check_drain_replica_tokens(tokens)
    authority.owner = session(2)
    takeover = asyncio.create_task(
        worker.install_controller_session(authority.owner.to_dict())
    )
    if phase == "exporting":

        async def wait_for_fence():
            while not worker.controller_session_status().get("settling_scale_in"):
                await asyncio.sleep(0)

        try:
            await asyncio.wait_for(wait_for_fence(), 2)
            assert not fence.ready and not takeover.done()
            cache.release_scale_in.assert_not_awaited()
            assert await actor.get_replica_load() is None
            actor.cancel_replica_drain()
            assert not actor._can_accept_chat_request()
        finally:
            finish.set()
        await task
    assert (await takeover)["ready"]
    assert not worker.controller_session_status().get("scale_in_reserved")
    if phase in {"prepared", "exporting", "exported"}:
        cache.release_scale_in.assert_awaited_once_with("lease")
    else:
        cache.release_scale_in.assert_not_awaited()
    assert actor._can_accept_chat_request()
    assert (await actor.get_replica_load()).spare == 2
    with pytest.raises(DrainReplicaChanged):
        worker._check_drain_replica_tokens(tokens)
    assert not await actor.begin_replica_drain(0, old)
    new = await reserve()
    assert await actor.begin_replica_drain(0, new)
    with pytest.raises(DrainReplicaChanged):
        worker.get_drain_replica_tokens({uid: actor}, drain_ticket=old)
    with pytest.raises(RuntimeError, match="draining"):
        await actor.preserve_replica_prefix_cache("late", old)
    assert not await actor.settle_scale_in_drain(old)
    assert not actor._can_accept_chat_request()
    context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
    if phase in {"prepared", "exported"}:
        await worker.prepare_scale_in_handoff(uid, actor, new, cache, "next", **context)
    if phase == "exported":
        await actor.preserve_replica_prefix_cache("next", new, cache)
    await worker.release_scale_in_drain(uid, actor, old, **context)
    await worker.release_scale_in_drain(uid, object(), new, **context)
    assert uid in worker._scale_in_drains
    assert not actor._can_accept_chat_request()
    # Release must work both with and without an earlier actor settlement.
    if phase == "admitted":
        assert await actor.settle_scale_in_drain(new)
        assert not actor._can_accept_chat_request()
    await worker.release_scale_in_drain(uid, actor, new, **context)
    assert actor._can_accept_chat_request()
    if phase in {"prepared", "exported"}:
        cache.release_scale_in.assert_awaited_with("next")
        assert cache.release_scale_in.await_count == 2
        assert "_scale_in_lease" not in actor.__dict__
    assert uid not in worker._scale_in_drains
    assert worker._model_uid_to_model_status[uid].scale_in_owner is None
    later = await reserve()
    assert later[1] > new[1]
    actor._serve_count = 1
    assert not await actor.begin_replica_drain(0, later)
    actor._serve_count = 0
    assert actor._replica_is_idle(0)
    assert not await actor.begin_replica_drain(0, later)
    await worker.release_scale_in_drain(uid, actor, later, **context)
    assert not worker.controller_session_status().get("scale_in_reserved")
    authority.owner = session(3)
    await worker.install_controller_session(authority.owner.to_dict())
    assert not worker._exited_scale_in_replicas
    replacement = ModelActor.__new__(ModelActor)
    assert not await replacement.settle_scale_in_drain(new)
    assert not await replacement.begin_replica_drain(0, new)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        "dead",
        "timeout",
        "refused",
        "refused_then_exit",
        "reused",
        "replaced",
        "rank",
        "rank_fault",
        "rank_takeover",
        "missing_handle",
        "child",
        "before_prepare",
        "monitor",
        "hung_sync",
        "fault_teardown",
        "fault_exited",
        "reregister",
        "rolled_back",
        "stale_fault",
    ],
)
async def test_takeover_requires_exact_export_process_exit(monkeypatch, outcome):
    from ..exceptions import DrainReplicaChanged

    fence, authority = setup_fence()
    uid, survivor = "model-rep1", "model-rep0"
    primary, rank, healthy = (SimpleNamespace(returncode=None) for _ in range(3))
    pools = {"actor": primary, "rank": rank, "other": healthy}
    removed, resume = asyncio.Event(), asyncio.Event()
    teardown = outcome in {"fault_teardown", "fault_exited", "hung_sync"}

    async def remove(address, *, force=False):
        if outcome in {"reregister", "rank_fault", "rank_takeover"}:
            if address in pools:
                pools.pop(address).returncode = -9
                if outcome == "rank_takeover" and address == "rank":
                    # The monitor detached the rank but a sibling never
                    # acknowledged sync_config.
                    removed.set()
                    await asyncio.Event().wait()
            return
        if outcome == "hung_sync" and address == "actor":
            # The donor has exited and been detached, but a sibling never
            # acknowledges Xoscar's configuration update.
            pools.pop(address)
            removed.set()
            await asyncio.Event().wait()
        if not force or (outcome in {"monitor", "stale_fault"} and address == "actor"):
            assert address == "actor" and pools.pop(address) is primary
            if teardown:
                return
            removed.set()
            await resume.wait()
            return
        if teardown:
            if address == "actor":
                assert pools.pop(address) is primary
                return
            if outcome == "hung_sync":
                assert pools.pop(address) is rank
                return
            # Ordinary fault teardown is already admitted. Change term only
            # after the monitor has advanced past its first checkpoint.
            assert fence.ready
            removed.set()
            await resume.wait()
            assert not fence.ready
            assert address == "rank" and pools.pop(address) is rank
            if outcome == "fault_exited":
                rank.returncode = -9
            return
        assert not fence.ready or outcome in {"monitor", "stale_fault"}
        process = pools.pop(address)
        if address != "rank" or outcome != "rank":
            process.returncode = -9

    pool = SimpleNamespace(
        sub_processes=pools, remove_sub_pool=AsyncMock(side_effect=remove)
    )
    worker = WorkerActor("supervisor:1234", None, pool, [0, 1])
    worker.address = "worker:1234"
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    monkeypatch.setattr(worker, "_remove_persisted_launch_args", MagicMock())
    await worker.install_controller_session(authority.owner.to_dict())
    actor = SimpleNamespace(
        scale_in_registration=AsyncMock(return_value="reg"),
        settle_scale_in_drain=AsyncMock(side_effect=asyncio.TimeoutError()),
        resume_scale_in_drain=AsyncMock(return_value=True),
    )
    worker._model_uid_to_model.update({uid: actor, survivor: object()})
    worker._model_uid_to_addr.update({uid: "actor", survivor: "other"})
    worker._model_uid_to_subpool_addresses[uid] = {"actor", "rank"}
    for name in (uid, survivor):
        worker._model_uid_to_model_status[name] = ModelStatus(model_state="ready")
        worker._model_uid_to_model_spec[name] = {}
        worker._model_uid_to_launch_args[name] = {"model_uid": name}
        worker._gpu_to_model_uids[0].add(name)
    worker._gpu_to_model_uids[1].add(uid)
    primary.pid = 1234
    child = MagicMock()
    context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
    if outcome == "missing_handle":
        del pools["rank"]
        with pytest.raises(DrainReplicaChanged):
            await worker.reserve_scale_in_drain(uid, actor, "reg", **context)
        assert uid not in worker._scale_in_drains
        assert worker._model_uid_to_model_status[uid].scale_in_ticket is None
        return
    with monkeypatch.context() as scoped:
        capture = MagicMock(return_value=[child])
        scoped.setattr(worker_module, "_scale_in_children", capture)
        ticket = await worker.reserve_scale_in_drain(uid, actor, "reg", **context)
        capture.assert_called_once_with(primary)
    if outcome == "before_prepare":
        primary.returncode = 1
        authority.owner = session(2)
        reap = MagicMock(side_effect=[False, True])
        monkeypatch.setattr(worker_module, "_stop_reload_children", reap)
        with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
            await worker.install_controller_session(authority.owner.to_dict())
        reap.assert_called_once_with([child])
        assert worker._gpu_to_model_uids[1] == {uid}
        assert not worker._exited_scale_in_replicas and not fence.ready
        await worker.install_controller_session(authority.owner.to_dict())
        assert fence.ready and worker._exited_scale_in_replicas == {uid: 0}
        assert worker._gpu_to_model_uids == {0: {survivor}}
        return
    stop = MagicMock(
        side_effect=[False, True] if outcome in {"child", "reused"} else [True]
    )
    monkeypatch.setattr(worker_module, "_stop_reload_children", stop)
    monkeypatch.setattr(worker_module, "_SCALE_IN_RENEW_INTERVAL", 0.01)
    renewed = asyncio.Event()

    def renew(lease):
        renewed.set()
        return True

    cache = SimpleNamespace(
        release_scale_in=AsyncMock(),
        renew_scale_in=AsyncMock(side_effect=renew),
    )
    with monkeypatch.context() as scoped:
        parent = MagicMock()
        parent.children.return_value = [child]
        scoped.setattr("psutil.Process", MagicMock(return_value=parent))
        if outcome == "child":
            # A lost export reply after reservation cannot release pages while
            # one of the captured native ranks is still running.
            cache.reserve_scale_in = AsyncMock(return_value=True)

            async def export(lease):
                assert await cache.reserve_scale_in("namespace", ["page"], lease)
                raise ConnectionError("lost export reply")

            actor._model = SimpleNamespace(preserve_replica_prefix_cache=export)
            actor._replica_draining = True
            actor._scale_in_ticket = ticket
            await worker.prepare_scale_in_handoff(
                uid, actor, ticket, cache, "lease", **context
            )
            with pytest.raises(ConnectionError, match="lost export reply"):
                await ModelActor.preserve_replica_prefix_cache(
                    actor, "lease", ticket, cache
                )
            assert actor._scale_in_lease == (cache, "lease")
            cache.reserve_scale_in.assert_awaited_once_with(
                "namespace", ["page"], "lease"
            )
            cache.release_scale_in.assert_not_awaited()
        else:
            token = await worker.prepare_scale_in_handoff(
                uid, actor, ticket, cache, "lease", **context
            )
            assert token == worker._model_uid_to_model_status[uid].drain_instance
        parent.children.assert_called_once_with(recursive=True)
        with pytest.raises(DrainReplicaChanged):
            await worker.prepare_scale_in_handoff(
                uid, actor, ticket, cache, "other", **context
            )
    renewal = worker._scale_in_drains[uid].renewal
    assert renewal is not None
    if outcome in {"rank_fault", "rank_takeover"}:
        actor.handle_generation_pool_exit = AsyncMock(return_value="unpublished")
        rank.returncode = 1
        monkeypatch.setattr(worker_module, "_SCALE_IN_POOL_TIMEOUT", 0.05)
        pool._monitor_task = asyncio.create_task(worker._recover_sub_pool_event("rank"))
        await asyncio.wait_for(pool._monitor_task, 2)
        if outcome == "rank_takeover":
            assert removed.is_set() and not renewal.done()
        assert worker._model_uid_to_subpool_addresses[uid] == {"actor"}
        assert worker._scale_in_drains[uid].pools["rank"] is rank
        cache.release_scale_in.assert_not_awaited()
        if outcome == "rank_fault":
            primary.returncode = 1
            worker._model_uid_to_recover_count[uid] = 0
            worker._evict_replica_from_supervisor = AsyncMock()
            await worker.recover_sub_pool("actor", **context)
            assert worker._exited_scale_in_replicas == {uid: 0}
    if outcome == "reregister":
        # Keep a native child alive across monitor cleanup and status retry.
        stop.side_effect = [False, False, True]
        primary.returncode = 1
        pool._monitor_task = asyncio.create_task(
            worker._recover_sub_pool_event("actor")
        )
        await pool._monitor_task
        assert uid in worker._pending_control_faults["actor"]
        supervisor = SimpleNamespace(
            add_worker=AsyncMock(), report_worker_status=AsyncMock()
        )
        worker._supervisor_ref = supervisor
        worker._supervisor_ref_address = worker._supervisor_address
        worker._record_model_versions_best_effort = AsyncMock()
        monkeypatch.setattr(xo, "actor_ref", AsyncMock())
        monkeypatch.setattr(worker_module, "gather_node_info", lambda: {})
        assert not worker._registered
        worker._pending_control_faults["other-fault"] = {}
        await worker.report_status(**context)
        await asyncio.wait_for(worker._control_fault_task, 2)
        assert "other-fault" not in worker._pending_control_faults
        pool.remove_sub_pool.assert_awaited_with("other-fault")
        assert worker._registered
        rows = supervisor.add_worker.await_args.kwargs["replica_states"]
        assert [row["replica_model_uid"] for row in rows] == [survivor]
        supervisor.report_worker_status.assert_awaited_once()
        assert uid in worker._pending_control_faults["actor"]
        cache.release_scale_in.assert_not_awaited()
        renewed.clear()
        await asyncio.wait_for(renewed.wait(), 1)

        async def recover(args):
            removed.set()
            await asyncio.wait_for(resume.wait(), 3)
            worker._model_uid_to_model[uid] = object()
            worker._model_uid_to_model_spec[uid] = {}
            worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")

        monkeypatch.setitem(sys.modules, "pynvml", None)
        worker.recover_model = recover
        # Lose authority once, after releasing the lease but before relaunch.
        check = worker_module.check_control_session

        async def fail_after_exit(owner):
            if uid not in worker._model_uid_to_model:
                raise ControlSessionRejected("authority_unavailable")
            await check(owner)

        with monkeypatch.context() as scoped:
            scoped.setattr(worker_module, "check_control_session", fail_after_exit)
            async with fence.command(command(authority.owner)):
                with pytest.raises(
                    ControlSessionRejected, match="authority_unavailable"
                ):
                    await worker._retry_control_faults()
        assert uid not in worker._model_uid_to_model
        assert (
            await worker.reconcile_scaled_in_model(uid, token, **context) == "retiring"
        )
        assert uid in worker._pending_control_faults["actor"]
        assert not worker.controller_inventory(include_services=True).get(
            "exited_scale_in_replicas"
        )
        cache.release_scale_in.assert_awaited_once_with("lease")
        # add_worker can install the current session while it still owns
        # the lock that cold recovery needs for its Supervisor lookup.
        async with worker._supervisor_init_lock:
            await asyncio.wait_for(
                worker.install_controller_session(authority.owner.to_dict()), 2
            )
            assert (
                not removed.is_set() and uid in worker._pending_control_faults["actor"]
            )
        await asyncio.wait_for(worker.report_status(**context), 2)
        await asyncio.wait_for(removed.wait(), 2)
        retry = worker._control_fault_task
        try:
            await worker.report_status(**context)
            assert worker._control_fault_task is retry and not retry.done()
            assert supervisor.report_worker_status.await_count == 3
        finally:
            resume.set()
        await asyncio.wait_for(retry, 2)
        await worker.report_status(**context)
        assert supervisor.add_worker.await_count == 2
        rows = supervisor.add_worker.await_args.kwargs["replica_states"]
        assert {row["replica_model_uid"] for row in rows} == {uid, survivor}
        cache.release_scale_in.assert_awaited_once_with("lease")
        assert not worker._pending_control_faults
        return
    if outcome == "rolled_back":
        with pytest.raises(asyncio.TimeoutError):
            await worker.release_scale_in_drain(uid, actor, ticket, **context)
        assert worker._model_uid_to_model_status[uid].scale_in_ticket == ticket
        assert not renewal.done()
        with pytest.raises(DrainReplicaChanged):
            worker._check_drain_replica_tokens({uid: token})
        with pytest.raises(DrainReplicaChanged):
            worker.get_drain_replica_tokens({uid: actor}, drain_ticket=ticket)
        actor.settle_scale_in_drain.side_effect = None
        actor.settle_scale_in_drain.return_value = True
        await worker.release_scale_in_drain(uid, actor, ticket, **context)
        worker._retry_control_faults = AsyncMock()
    monitor = None
    if teardown or outcome in {"monitor", "stale_fault", "rolled_back"}:
        if outcome == "hung_sync":
            monkeypatch.setattr(worker_module, "_SCALE_IN_POOL_TIMEOUT", 0.05)
        worker.get_supervisor_ref = AsyncMock()
        monkeypatch.setattr(xo, "destroy_actor", AsyncMock())
        primary.returncode = 1
        monitor = pool._monitor_task = asyncio.create_task(
            worker._recover_sub_pool_event("actor")
        )
        await asyncio.wait_for(removed.wait(), 2)
        fault = worker._pending_control_faults["actor"][uid]
        assert fault.model_ref is actor
        if outcome == "stale_fault":
            fault.model_ref = object()
    authority.owner = session(2)

    async def install():
        return await worker.install_controller_session(authority.owner.to_dict())

    if monitor is not None:
        if outcome == "fault_teardown":
            with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
                await worker.install_controller_session(
                    authority.owner.to_dict(), timeout=0.01
                )
            assert not fence.ready and not renewal.done()
        takeover = asyncio.create_task(install())
        try:

            async def wait_for_drain():
                while fence.ready:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_drain(), 2)
        finally:
            resume.set()
            await asyncio.wait_for(monitor, 2)
        if outcome == "stale_fault":
            with pytest.raises(DrainReplicaChanged):
                await takeover
            assert worker._pending_control_faults["actor"][uid] is fault
            assert uid in worker._gpu_to_model_uids[1] and not fence.ready
            renewal.cancel()
            return
        if outcome in {"fault_teardown", "hung_sync"}:
            with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
                await takeover
            assert not fence.ready and rank.returncode is None
            assert worker._gpu_to_model_uids[1] == {uid}
            assert not worker._exited_scale_in_replicas
            assert worker._pending_control_faults["actor"][uid] is fault
            cache.release_scale_in.assert_not_awaited()
            renewed.clear()
            await asyncio.wait_for(renewed.wait(), 1)
            rank.returncode = -9
            takeover = asyncio.create_task(install())
        assert (await takeover)["ready"]
        if outcome == "rolled_back":
            # The fault belongs to ordinary recovery, not the old handoff.
            worker._retry_control_faults.assert_awaited_once()
            assert worker._pending_control_faults["actor"][uid] is fault
            assert not worker._exited_scale_in_replicas
            assert renewal.cancelled()
            return
        assert not worker._pending_control_faults
        await worker._retry_control_faults()
        assert uid not in worker._model_uid_to_model

    if outcome in {"refused", "refused_then_exit"}:

        async def refuse(_):
            if outcome == "refused_then_exit":
                primary.returncode = 1
            return False

        actor.settle_scale_in_drain.side_effect = refuse
        with pytest.raises(DrainReplicaChanged):
            await install()
    if outcome == "timeout":
        with pytest.raises(ControlSessionRejected, match="scale_in_unconfirmed"):
            await install()
    if outcome in {"timeout", "refused", "refused_then_exit"}:
        assert not fence.ready
        assert worker._model_uid_to_model_status[uid].scale_in_ticket == ticket
        assert worker._gpu_to_model_uids[1] == {uid}
        pool.remove_sub_pool.assert_not_called()
        stop.assert_not_called()
        cache.release_scale_in.assert_not_awaited()
    if outcome != "rank_takeover":
        primary.returncode = 1
    if outcome == "reused":
        replacement = pools["rank"] = SimpleNamespace(returncode=None)
    if outcome == "replaced":
        primary.returncode = None

        async def replace_actor(_):
            worker._model_uid_to_model[uid] = object()
            primary.returncode = 1
            raise ConnectionError

        actor.settle_scale_in_drain.side_effect = replace_actor
        with pytest.raises(DrainReplicaChanged):
            await install()
        assert not fence.ready
        pool.remove_sub_pool.assert_not_called()
        assert uid in worker._model_uid_to_model
        stop.assert_not_called()
        cache.release_scale_in.assert_not_awaited()
        renewal.cancel()
        return

    if outcome == "reused":
        # The address belongs to another model. The detached rank and
        # its native children still have to exit independently.
        with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
            await install()
        stop.assert_not_called()
        cache.release_scale_in.assert_not_awaited()
        rank.returncode = -9
    if outcome in {"rank", "child", "reused"}:
        with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
            await install()
        assert not fence.ready and pools["other"] is healthy
        assert worker._gpu_to_model_uids[1] == {uid}
        cache.release_scale_in.assert_not_awaited()
        assert not renewal.done()
        # Another renewal must occur between installation attempts, while
        # the Worker is still waiting for the retained process to exit.
        renewed.clear()
        await asyncio.wait_for(renewed.wait(), timeout=1)
        cache.renew_scale_in.assert_awaited_with("lease")
        rank.returncode = -9
    assert (await install())["ready"]
    if outcome == "rank_takeover":
        actor.settle_scale_in_drain.assert_not_awaited()
        assert primary.returncode is not None
    await asyncio.wait({renewal}, timeout=1)
    assert renewal.cancelled()
    stop.assert_called_with([child])
    cache.release_scale_in.assert_awaited_once_with("lease")
    if outcome == "reused":
        pool.remove_sub_pool.assert_awaited_once_with("actor", force=True)
        assert pools.pop("rank") is replacement and replacement.returncode is None
    else:
        assert pool.remove_sub_pool.await_count == 2
    assert worker.controller_resource_state(uid)["empty"]
    assert worker._gpu_to_model_uids == {0: {survivor}}
    assert pools == {"other": healthy}
    assert rank.returncode == -9
    inventory = worker.controller_inventory(include_services=True)
    assert inventory["models"] == [survivor]
    assert inventory["exited_scale_in_replicas"] == {uid: 0}
    assert uid not in worker._scale_in_drains
    worker._remove_persisted_launch_args.assert_called_once_with(uid)


@pytest.mark.asyncio
async def test_reserve_rejects_reused_actor_address():
    from ..exceptions import DrainReplicaChanged

    class Donor(xo.StatelessActor):
        scale_in_registration = ModelActor.scale_in_registration

    uid = "model-rep1"
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        original = await xo.create_actor(Donor, address=pool.external_address, uid=uid)
        expected = await original.scale_in_registration()
        await xo.destroy_actor(original)
        replacement = await xo.create_actor(
            Donor, address=pool.external_address, uid=uid
        )
        current = await replacement.scale_in_registration()
        assert original == replacement and expected != current
        fence, authority = setup_fence()
        worker = WorkerActor("supervisor:1234", None, pool, [])
        worker.address = pool.external_address
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        await worker.install_controller_session(authority.owner.to_dict())
        context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
        worker._model_uid_to_model[uid] = replacement
        status = worker._model_uid_to_model_status[uid] = ModelStatus(
            model_state="ready"
        )
        with pytest.raises(DrainReplicaChanged):
            await worker.reserve_scale_in_drain(uid, original, expected, **context)
        assert not worker._scale_in_drains and status.scale_in_ticket is None
        ticket = await worker.reserve_scale_in_drain(
            uid, replacement, current, **context
        )
        assert ticket == (current, 1)
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "stopping",
        "error",
        "rank",
        "child",
        "detached",
        "reused",
        "new_actor",
        "late_rank",
        "late_child",
        "unconfirmed",
    ],
)
async def test_scale_in_uses_original_processes(monkeypatch, case):
    fence, authority = setup_fence()
    uid = "model-rep1"
    primary, rank, replacement = (SimpleNamespace(returncode=None) for _ in range(3))
    pools = {"actor": primary, "rank": rank}

    async def remove(addr, *, force=False):
        pools.pop(addr).returncode = -9

    pool = SimpleNamespace(
        sub_processes=pools, remove_sub_pool=AsyncMock(side_effect=remove)
    )
    worker = WorkerActor("supervisor:1234", None, pool, [])
    worker.address = "worker:1234"
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    await worker.install_controller_session(authority.owner.to_dict())
    context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
    actor, cache = AsyncMock(), AsyncMock()
    actor.scale_in_registration.return_value = "original"
    actor.settle_scale_in_drain.return_value = True
    worker._model_uid_to_model[uid] = actor
    worker._model_uid_to_addr[uid] = "actor"
    worker._model_uid_to_subpool_addresses[uid] = set(pools)
    worker._model_uid_to_launch_args[uid] = {"model_uid": uid}
    status = worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    child = MagicMock()
    monkeypatch.setattr(worker_module, "_scale_in_children", lambda _: [child])
    monkeypatch.setattr(
        worker_module, "_stop_reload_children", MagicMock(return_value=True)
    )
    monkeypatch.setattr(worker, "_remove_persisted_launch_args", MagicMock())
    ticket = await worker.reserve_scale_in_drain(uid, actor, "original", **context)
    token = await worker.prepare_scale_in_handoff(
        uid, actor, ticket, cache, "lease", **context
    )
    renewal = worker._scale_in_drains[uid].renewal

    if case in {"late_rank", "late_child", "unconfirmed"}:

        async def settle(_):
            if case == "late_child":
                child.is_running.return_value = False
            else:
                pools["rank"] = replacement
                if case == "late_rank":
                    rank.returncode = 1
            return True

        actor.settle_scale_in_drain.side_effect = settle
        if case == "unconfirmed":
            with pytest.raises(ControlSessionRejected, match="scale_in_unconfirmed"):
                await worker.release_scale_in_drain(uid, actor, ticket, **context)
            actor.resume_scale_in_drain.assert_not_awaited()
            assert not renewal.done() and not status.drain_instance
            cache.release_scale_in.assert_not_awaited()
            rank.returncode = 1
        await worker.release_scale_in_drain(uid, actor, ticket, **context)
        actor.settle_scale_in_drain.assert_awaited_once_with(ticket)
        actor.resume_scale_in_drain.assert_not_awaited()
        assert (
            await worker.reconcile_scaled_in_model(uid, token, **context) == "retired"
        )
        await worker.release_scale_in_drain(uid, actor, ticket, **context)
    elif case in {"detached", "reused", "new_actor"}:
        # Detachment and address reuse can race the lease check or stop().
        def replace(addr):
            pools.pop(addr).returncode = 1
            if case != "detached":
                pools[addr] = replacement
            return True

        cache.renew_scale_in.return_value = True
        if case == "new_actor":
            actor.stop.side_effect = lambda: replace("actor")
        else:
            cache.renew_scale_in.side_effect = lambda _: replace("rank")
        monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=cache))
        monkeypatch.setattr(xo, "destroy_actor", AsyncMock())
        await worker.terminate_scaled_in_model(
            uid, token, "cache:1234", b"cache", "lease", **context
        )
        if case == "new_actor":
            xo.destroy_actor.assert_not_awaited()
    else:
        if case in {"stopping", "error"}:
            status.model_state = case
        else:
            if case == "rank":
                pools.pop("rank").returncode = 1
            else:
                child.is_running.return_value = False
            with pytest.raises(ControlSessionRejected, match="scale_in_unconfirmed"):
                await worker.reconcile_scaled_in_model(uid, token, **context)
            assert status.scale_in_ticket == ticket and not renewal.done()
            cache.release_scale_in.assert_not_awaited()
            await worker.release_scale_in_drain(uid, actor, ticket, **context)
            assert uid not in worker._scale_in_drains
        authority.owner = session(2)
        assert (await worker.install_controller_session(authority.owner.to_dict()))[
            "ready"
        ]
        assert worker._exited_scale_in_replicas == {uid: 0}
    if case not in {"late_rank", "late_child", "unconfirmed"}:
        actor.settle_scale_in_drain.assert_not_awaited()
    assert primary.returncode is not None and rank.returncode is not None
    reused = {
        "reused": "rank",
        "new_actor": "actor",
        "late_rank": "rank",
        "unconfirmed": "rank",
    }.get(case)
    assert pools == ({reused: replacement} if reused else {})
    assert replacement.returncode is None
    assert uid not in worker._scale_in_drains
    cache.release_scale_in.assert_awaited_once_with("lease")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["delete", "manual_drain", "recovery", "late_recovery"]
)
async def test_prepared_handoff_keeps_its_owner(monkeypatch, operation):
    from ..exceptions import DrainReplicaChanged

    fence, authority = setup_fence()
    worker = WorkerActor("supervisor:1234", None, SimpleNamespace(), [])
    worker.address = "worker:1234"
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    await worker.install_controller_session(authority.owner.to_dict())
    context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
    uid, peer = "model-rep1", "model-rep0"
    actor, survivor = AsyncMock(), object()
    actor.scale_in_registration.return_value = "donor"
    actor.settle_scale_in_drain.return_value = True
    worker._model_uid_to_model.update({uid: actor, peer: survivor})
    for name in (uid, peer):
        worker._model_uid_to_model_status[name] = ModelStatus(model_state="ready")
    ticket = await worker.reserve_scale_in_drain(uid, actor, "donor", **context)
    cache = AsyncMock()
    await worker.prepare_scale_in_handoff(uid, actor, ticket, cache, "lease", **context)
    drain = worker._scale_in_drains[uid]
    if operation in {"recovery", "late_recovery"}:

        def recover(_):
            worker._recovering_models_by_pool["rank"] = {uid}
            return True

        if operation == "recovery":
            recover(ticket)
        else:
            actor.settle_scale_in_drain.side_effect = recover
        with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
            await worker.release_scale_in_drain(uid, actor, ticket, **context)
        actor.settle_scale_in_drain.side_effect = None
        worker._recovering_models_by_pool.clear()
    else:
        worker.get_supervisor_ref = AsyncMock()
        monkeypatch.setattr(xo, "destroy_actor", AsyncMock())
        with pytest.raises(DrainReplicaChanged):
            if operation == "delete":
                await worker.terminate_model(uid, **context)
            else:
                tokens = worker.get_drain_replica_tokens({uid: actor, peer: survivor})
                await worker.terminate_drained_model(uid, tokens, **context)
    actor.stop.assert_not_awaited()
    if operation == "late_recovery":
        actor.settle_scale_in_drain.assert_awaited_once_with(ticket)
    else:
        actor.settle_scale_in_drain.assert_not_awaited()
    assert worker._scale_in_drains[uid] is drain
    assert drain.renewal is not None and not drain.renewal.done()
    cache.release_scale_in.assert_not_awaited()
    await worker.release_scale_in_drain(uid, actor, ticket, **context)
    cache.release_scale_in.assert_awaited_once_with("lease")
    assert uid not in worker._scale_in_drains


@pytest.mark.asyncio
async def test_scale_in_release_timeout_and_cancellation():
    fence, authority = setup_fence()
    worker = WorkerActor("supervisor:1234", None, SimpleNamespace(), [])
    worker.address = "worker:1234"
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    await worker.install_controller_session(authority.owner.to_dict())
    uid = "model-rep1"
    actor = worker._model_uid_to_model[uid] = ModelActor.__new__(ModelActor)
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
    context = {CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()}
    actor._model = SimpleNamespace(model_uid="demo")
    actor._model_state = "ready"
    actor._replica_idle_since = 0
    actor._replica_concurrency = 1
    actor._request_limits = float("inf")
    actor._serve_count = 0
    ticket = await worker.reserve_scale_in_drain(
        uid, actor, await actor.scale_in_registration(), **context
    )
    assert await actor.begin_replica_drain(0, ticket)
    entered, resume = asyncio.Event(), asyncio.Event()
    releasing, finish = asyncio.Event(), asyncio.Event()

    async def settle(ticket):
        entered.set()
        await resume.wait()
        return await ModelActor.settle_scale_in_drain(actor, ticket)

    async def release(lease):
        releasing.set()
        await finish.wait()

    actor.settle_scale_in_drain = settle
    cache = SimpleNamespace(release_scale_in=AsyncMock(side_effect=release))
    await worker.prepare_scale_in_handoff(uid, actor, ticket, cache, "old", **context)
    task = asyncio.create_task(
        worker.release_scale_in_drain(uid, actor, ticket, **context)
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        authority.owner = session(2)
        with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
            await worker.install_controller_session(
                authority.owner.to_dict(), timeout=0.01
            )
        assert not fence.ready and uid in worker._scale_in_drains
        cache.release_scale_in.assert_not_awaited()
        resume.set()
        await asyncio.wait_for(releasing.wait(), 2)
        assert actor._can_accept_chat_request()
        assert actor._scale_in_ticket is None
        task.cancel()
    finally:
        resume.set()
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert (await worker.install_controller_session(authority.owner.to_dict()))["ready"]
    assert not worker._scale_in_releases
    cache.release_scale_in.assert_awaited_once_with("old")
    assert actor._can_accept_chat_request()


def test_scale_in_donor_exits_during_child_capture(monkeypatch):
    import psutil

    from ..exceptions import DrainReplicaChanged

    parent = MagicMock()
    parent.children.side_effect = psutil.NoSuchProcess(1234)
    monkeypatch.setattr(psutil, "Process", MagicMock(return_value=parent))
    with pytest.raises(DrainReplicaChanged):
        worker_module._scale_in_children(SimpleNamespace(pid=1234, returncode=None))


def test_inaccessible_engine_child_is_not_exit_evidence():
    import psutil

    child = MagicMock()
    child.status.side_effect = psutil.AccessDenied()
    assert not worker_module._stop_reload_children([child])
    child.terminate.assert_not_called()
    child.kill.assert_not_called()


def test_strict_immutable_protocol_and_remote_diagnostic():
    owner = session()
    context = command(owner)
    assert ControllerSession.from_dict(owner.to_dict()) == owner
    assert ControlContext.from_dict(context.to_dict()) == context
    with pytest.raises(FrozenInstanceError):
        owner.term = 3
    for change in (
        {"term": True},
        {"term": 0},
        {"term": 1 << 63},
        {"owner_session": "bad/value"},
    ):
        with pytest.raises(ValueError):
            replace(owner, **change)
    error = pickle.loads(pickle.dumps(ControlSessionRejected("stale_session")))
    assert error.reason == "stale_session"
    assert str(error) == "Worker control rejected: stale_session"


@pytest.mark.parametrize("value", [None, {}, {"version": True}, {"version": 2}])
def test_protocol_rejects_missing_and_unknown_versions(value):
    for parser in (ControllerSession.from_dict, ControlContext.from_dict):
        with pytest.raises(ValueError):
            parser(value)


@pytest.mark.asyncio
async def test_installation_does_not_activate_a_controller_or_cache_authority():
    fence, authority = setup_fence(phase="fencing")
    with pytest.raises(ControlSessionRejected):
        async with fence.command(command(authority.owner)):
            pytest.fail("uninstalled session admitted")
    assert (await fence.install(authority.owner, 1))["ready"]
    with pytest.raises(ControlSessionRejected, match="authority_rejected"):
        async with fence.command(command(authority.owner)):
            pytest.fail("merely elected controller admitted")
    authority.phase = "active"
    for _ in range(2):
        async with fence.command(command(authority.owner)):
            pass
    count = authority.calls
    authority.unavailable = True
    with pytest.raises(ControlSessionRejected, match="authority_unavailable") as error:
        async with fence.command(command(authority.owner)):
            pass
    assert "private-database" not in str(error.value)
    assert authority.calls == count + 1


@pytest.mark.asyncio
async def test_new_session_drains_old_work_and_rejects_delayed_commit_and_callback():
    fence, authority = setup_fence()
    old = authority.owner
    await fence.install(old, 1)
    entered, release = asyncio.Event(), asyncio.Event()
    committed = []

    async def old_work():
        async with fence.command(command(old)):
            entered.set()
            await release.wait()
            await check_control_session(SimpleNamespace(_control_fence=fence))
            committed.append("late completion")

    task = asyncio.create_task(old_work())
    await entered.wait()
    authority.owner = new = session(2)
    installing = asyncio.create_task(fence.install(new, 1))
    while fence.session != new:
        await asyncio.sleep(0)
    assert not installing.done() and not fence.ready
    with pytest.raises(ControlSessionRejected, match="stale_session"):
        async with fence.command(command(old)):
            pass
    with pytest.raises(ControlSessionRejected, match="fence_pending"):
        async with fence.command(command(new)):
            pass
    release.set()
    with pytest.raises(ControlSessionRejected, match="stale_session"):
        await task
    assert (await installing)["ready"]
    assert not committed
    async with fence.command(command(new)):
        pass


@pytest.mark.asyncio
async def test_failed_drain_never_restores_old_authority():
    fence, authority = setup_fence()
    old = authority.owner
    await fence.install(old, 1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def old_work():
        async with fence.command(command(old)):
            entered.set()
            await release.wait()

    task = asyncio.create_task(old_work())
    await entered.wait()
    authority.owner = new = session(2)
    with pytest.raises(asyncio.TimeoutError):
        await fence.install(new, 0.01)
    assert fence.session == new and not fence.ready
    assert fence.lifecycle.phase == WorkerPhase.ACTIVE
    for owner in (old, new):
        with pytest.raises(ControlSessionRejected):
            async with fence.command(command(owner)):
                pass
    release.set()
    await task
    assert (await fence.install(new, 1))["ready"]


@pytest.mark.asyncio
async def test_install_order_rejects_old_term_reused_session_and_changed_cluster():
    fence, authority = setup_fence(session(2))
    await fence.install(authority.owner, 1)
    for stale in (
        session(),
        session(2, owner_session="another-boot"),
        session(3, cluster_id="other"),
    ):
        with pytest.raises(ControlSessionRejected):
            await fence.install(stale, 1)
    assert (await fence.install(authority.owner, 1))["term"] == 2


@pytest.mark.asyncio
async def test_authority_failure_after_drain_keeps_admission_closed():
    fence, authority = setup_fence()
    original = fence.lifecycle.drain

    async def fail_after_drain(timeout):
        await original(timeout)
        authority.unavailable = True

    fence.lifecycle.drain = fail_after_drain
    with pytest.raises(ControlSessionRejected, match="authority_unavailable"):
        await fence.install(authority.owner, 1)
    assert not fence.ready
    with pytest.raises(ControlSessionRejected, match="fence_pending"):
        async with fence.command(command(authority.owner)):
            pass
    fence.lifecycle.drain = original
    authority.unavailable = False
    assert (await fence.install(authority.owner, 1))["ready"]


@pytest.mark.asyncio
async def test_cancelled_installation_finishes_without_rolling_back_the_term():
    fence, authority = setup_fence()
    old = authority.owner
    await fence.install(old, 1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def work():
        async with fence.command(command(old)):
            entered.set()
            await release.wait()

    task = asyncio.create_task(work())
    await entered.wait()
    authority.owner = new = session(2)
    owner = WorkerActor("supervisor", None, SimpleNamespace(), [])
    owner._control_fence = fence
    owner._lifecycle = fence.lifecycle
    installing = asyncio.create_task(
        WorkerActor.install_controller_session(owner, new.to_dict(), 1)
    )
    while fence.session != new:
        if installing.done():
            await installing
        await asyncio.sleep(0)
    installing.cancel()
    await asyncio.sleep(0)
    installing.cancel()
    assert not installing.done()
    release.set()
    await task
    with pytest.raises(asyncio.CancelledError):
        await installing
    assert fence.session == new and fence.ready


@pytest.mark.asyncio
async def test_scheduled_management_tasks_keep_the_original_context():
    fence, authority = setup_fence()
    old = authority.owner
    await fence.install(old, 1)
    owner = SimpleNamespace(_control_fence=fence, _lifecycle=fence.lifecycle)
    ran = []

    async def callback():
        ran.append(True)

    async with fence.command(command(old)):
        task = spawn_management_task(owner, callback())
        # No await: the child has not run but already participates in drain.
        fence.session = session(2)
        fence.ready = False
    with pytest.raises(ControlSessionRejected, match="stale_session"):
        await task
    await asyncio.sleep(0)
    assert not ran and not fence.lifecycle._tasks


@pytest.mark.asyncio
async def test_local_management_tasks_validate_authority_and_nested_release():
    fence, authority = setup_fence()
    await fence.install(authority.owner, 1)

    class Owner:
        _control_fence = fence
        _lifecycle = fence.lifecycle
        released = False

        @management_operation
        def release(self):
            self.released = True

        @management_operation
        async def work(self):
            self.release()

    owner = Owner()
    with pytest.raises(ControlSessionRejected, match="missing_context"):
        owner.release()
    with pytest.raises(ControlSessionRejected, match="missing_context"):
        await owner.work()
    with fence.local_scope(command(authority.owner)):
        await owner.work()
    assert owner.released
    authority.unavailable = True
    with fence.local_scope(command(authority.owner)):
        with pytest.raises(ControlSessionRejected, match="authority_unavailable"):
            await owner.work()


@pytest.mark.asyncio
async def test_failed_old_work_cleans_up_before_new_owner_is_acknowledged():
    fence, authority = setup_fence()
    old = authority.owner
    await fence.install(old, 1)
    entered, release = asyncio.Event(), asyncio.Event()

    class Owner:
        _control_fence = fence
        _lifecycle = fence.lifecycle
        allocations = 1

        @management_cleanup
        def cleanup(self):
            self.allocations -= 1

    owner = Owner()

    async def work():
        async with fence.command(command(old)):
            entered.set()
            try:
                await release.wait()
                await check_control_session(owner)
            finally:
                owner.cleanup()

    task = asyncio.create_task(work())
    await entered.wait()
    authority.owner = new = session(2)
    installing = asyncio.create_task(fence.install(new, 1))
    while fence.session != new:
        await asyncio.sleep(0)
    assert not installing.done() and owner.allocations == 1
    release.set()
    with pytest.raises(ControlSessionRejected, match="stale_session"):
        await task
    assert (await installing)["ready"]
    assert owner.allocations == 0
    # This models a delayed cleanup after a replacement already owns resources.
    owner.allocations = 1
    with fence.local_scope(command(old)):
        with pytest.raises(ControlSessionRejected, match="cleanup_not_admitted"):
            owner.cleanup()
    assert owner.allocations == 1


def test_worker_control_authority_hook_is_optional_exclusive_and_fail_closed(
    monkeypatch,
):
    monkeypatch.delenv("XINFERENCE_EXTENSIONS", raising=False)
    monkeypatch.setattr(extensions, "_loaded", None)
    context = extensions.WorkerControlAuthorityContext("127.0.0.1:1234", "worker-boot")
    assert extensions.resolve_worker_control_authority(context) is None
    module = ModuleType("test_control_authority_extension")
    seen = []

    def factory():
        def provider(context):
            seen.append(context)
            return Authority(session())

        return SimpleNamespace(
            name="control", api_version=1, create_worker_control_authority=provider
        )

    module.factory = factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("XINFERENCE_EXTENSIONS", module.__name__ + ":factory")
    assert isinstance(extensions.resolve_worker_control_authority(context), Authority)
    assert seen == [context]
    monkeypatch.setattr(extensions, "_loaded", None)
    duplicate = factory()
    duplicate.name = "other"
    module.other = lambda: duplicate
    monkeypatch.setenv(
        "XINFERENCE_EXTENSIONS",
        module.__name__ + ":factory," + module.__name__ + ":other",
    )
    with pytest.raises(ValueError, match="Multiple"):
        extensions.resolve_worker_control_authority(context)
    assert seen == [context]


@pytest.mark.asyncio
async def test_sync_authority_runs_off_loop_and_never_falls_back():
    actor_thread = threading.get_ident()
    calls = []

    class SyncAuthority:
        available = True

        def validate(self, owner, *, phases):
            calls.append(threading.get_ident())
            if not self.available:
                raise RuntimeError("private-connection-string")

    authority = SyncAuthority()
    fence = WorkerControlFence(authority, WorkerLifecycle(active=True))
    await fence.install(session(), 1)
    async with fence.command(command(session())):
        pass
    assert calls and all(identity != actor_thread for identity in calls)
    authority.available = False
    with pytest.raises(ControlSessionRejected, match="authority_unavailable") as error:
        async with fence.command(command(session())):
            pass
    assert "private-connection" not in str(error.value)


@pytest.mark.asyncio
async def test_hung_authority_check_has_a_bounded_failure():
    class HangingAuthority:
        async def validate(self, owner, *, phases):
            await asyncio.Event().wait()

    fence = WorkerControlFence(
        HangingAuthority(), WorkerLifecycle(active=True), validation_timeout=0.01
    )
    with pytest.raises(ControlSessionRejected, match="authority_unavailable"):
        await asyncio.wait_for(fence.install(session(), 1), 1)
    assert fence.session is None and not fence.ready


@pytest.mark.asyncio
async def test_stopped_worker_never_acknowledges_a_retried_install():
    fence, authority = setup_fence()
    await fence.install(authority.owner, 1)
    fence.lifecycle.phase = WorkerPhase.STOPPED
    with pytest.raises(ControlSessionRejected, match="worker_not_active"):
        await fence.install(authority.owner, 1)


@pytest.mark.parametrize("invalid", ["object", "error", "async"])
def test_invalid_or_failed_authority_factory_never_selects_legacy_admission(
    monkeypatch, invalid
):
    monkeypatch.setattr(extensions, "_loaded", None)
    module = ModuleType("test_failed_control_authority")

    def provider(context):
        if invalid == "error":
            raise RuntimeError("configured authority failed")
        if invalid == "async":

            async def coroutine():
                return None

            return coroutine()
        return object()

    module.factory = lambda: SimpleNamespace(
        name="failed", api_version=1, create_worker_control_authority=provider
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("XINFERENCE_EXTENSIONS", module.__name__ + ":factory")
    with pytest.raises((RuntimeError, TypeError)):
        extensions.resolve_worker_control_authority(
            extensions.WorkerControlAuthorityContext("worker:1234", "boot")
        )


class AuthorityActor(xo.StatelessActor):
    def __init__(self):
        self.owner = session()
        self.phase = "active"

    def select(self, value, phase="active"):
        self.owner = ControllerSession.from_dict(value)
        self.phase = phase

    def validate(self, value, phases):
        if self.phase == "unavailable":
            raise RuntimeError("private-database-url")
        if ControllerSession.from_dict(value) != self.owner or self.phase not in phases:
            raise ControlSessionRejected("authority_rejected")


@pytest.mark.parametrize("value", [None, {}, {"version": True}, {"version": 2}])
@pytest.mark.asyncio
async def test_mutating_rpc_rejects_invalid_context_before_business_code(value):
    fence, authority = setup_fence()
    await fence.install(authority.owner, 1)
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    worker._control_fence = fence
    with pytest.raises(ControlSessionRejected) as rejected:
        await worker.__on_receive__(
            ("unknown_mutation", 0, (), {CONTROL_CONTEXT_KEY: value})
        )
    assert rejected.value.reason in {"missing_context", "invalid_context"}
    with pytest.raises(ControlSessionRejected, match="unsupported_batch"):
        await worker.__on_receive__(("unknown_mutation", 1, (), {}))


@pytest.mark.asyncio
async def test_context_never_silently_selects_an_unprotected_worker():
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    with pytest.raises(ControlSessionRejected, match="authority_not_configured"):
        await worker.__on_receive__(
            (
                "unknown_mutation",
                0,
                (),
                {CONTROL_CONTEXT_KEY: command(session()).to_dict()},
            )
        )

    class LocalWorker(WorkerActor):
        async def mutation(self, **kwargs):
            return "legacy"

    local_worker = LocalWorker("supervisor", None, SimpleNamespace(), [])
    assert await local_worker.mutation() == "legacy"
    with pytest.raises(ControlSessionRejected, match="authority_not_configured"):
        await local_worker.mutation(
            **{CONTROL_CONTEXT_KEY: command(session()).to_dict()}
        )


@pytest.mark.asyncio
async def test_instance_callable_keeps_its_interface_but_cannot_bypass_a_fence():
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    mutation = AsyncMock(return_value="mutated")
    worker.future_mutation = mutation
    assert worker.future_mutation.__wrapped__ is mutation
    assert worker.future_mutation.__self__ is worker
    assert await worker.future_mutation("legacy") == "mutated"
    worker.future_mutation.assert_awaited_once_with("legacy")
    worker.future_mutation.reset_mock()

    fence, authority = setup_fence()
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    old = authority.owner
    await worker.install_controller_session(old.to_dict())
    with pytest.raises(ControlSessionRejected, match="missing_context"):
        await worker.future_mutation("missing")
    mutation.assert_not_awaited()
    assert (
        await worker.future_mutation(
            "current", **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
        )
        == "mutated"
    )
    mutation.assert_awaited_once_with("current")

    async with fence.command(command(old)):
        authority.owner = session(2)
        installing = asyncio.create_task(
            worker.install_controller_session(authority.owner.to_dict())
        )
        while fence.session != authority.owner:
            if installing.done():
                await installing
            await asyncio.sleep(0)
        with pytest.raises(ControlSessionRejected, match="stale_session"):
            # A dynamic attribute on an ordinary callable is not a cleanup tag.
            await worker.future_mutation("stale-bound")
    await installing
    with pytest.raises(ControlSessionRejected, match="stale_session"):
        await worker.future_mutation(
            "stale", **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
        )
    mutation.assert_awaited_once_with("current")


@pytest.mark.asyncio
async def test_false_authority_result_is_a_rejection():
    class Denied:
        def validate(self, owner, *, phases):
            return False

    fence = WorkerControlFence(Denied(), WorkerLifecycle(active=True))
    with pytest.raises(ControlSessionRejected, match="authority_rejected"):
        await fence.install(session(), 1)
    assert not fence.ready and fence.session is None


class ActorAuthority:
    def __init__(self, ref):
        self.ref = ref

    async def validate(self, owner, *, phases):
        await self.ref.validate(owner.to_dict(), phases)


class FencedWorker(HandoffWorker):
    def __init__(self, authority, **kwargs):
        super().__init__(**kwargs)
        self._control_fence = WorkerControlFence(
            ActorAuthority(authority), self._lifecycle
        )

    async def future_mutation(self):
        # Deliberately undecorated: unclassified RPCs must still be guarded.
        return "mutated"

    def future_sync_mutation(self, value):
        self._test_value = value
        return value

    @staticmethod
    def future_static_mutation(value):
        return value

    async def callback_mutation(self):
        return await spawn_management_task(self, self.future_mutation())


@pytest.mark.asyncio
async def test_real_worker_rejects_old_controller_and_retains_model_process(tmp_path):
    pools = [await xo.create_actor_pool("127.0.0.1", n_process=0) for _ in range(2)]
    try:
        supervisor = await xo.create_actor(
            HandoffSupervisor,
            uid="supervisor",
            address=pools[0].external_address,
            ownership_path=tmp_path / "handoffs.json",
        )
        authority = await xo.create_actor(
            AuthorityActor, uid="authority", address=pools[0].external_address
        )
        worker = await xo.create_actor(
            FencedWorker,
            authority,
            uid="worker",
            address=pools[1].external_address,
            supervisor_address=supervisor.address,
            supervisor_endpoint=None,
            main_pool=pools[1],
            gpu_devices=[],
        )
        old = session()
        await worker.install_controller_session(old.to_dict())
        local = await xo.actor_ref(address=worker.address, uid=worker.uid)
        assert type(local).__name__ == "LocalActorRef"
        old_kwargs = {CONTROL_CONTEXT_KEY: command(old, "launch").to_dict()}
        model = await worker.install_model(**old_kwargs)
        value, pid, _ = await model.add(5)
        new = session(2)
        await authority.select(new.to_dict(), "fencing")
        await worker.install_controller_session(new.to_dict())
        assert await worker.ping()
        assert (await model.add(1))[:2] == (value + 1, pid)
        for ref in (worker, local):
            for kwargs, reason in (
                ({}, "missing_context"),
                (old_kwargs, "stale_session"),
            ):
                for name, args in (
                    ("terminate_model", ("counter-rep0",)),
                    ("future_mutation", ()),
                    ("future_sync_mutation", (7,)),
                    ("future_static_mutation", (7,)),
                    ("callback_mutation", ()),
                    ("release_devices", ("counter-rep0",)),
                ):
                    with pytest.raises(ControlSessionRejected) as rejected:
                        await getattr(ref, name)(*args, **kwargs)
                    assert rejected.value.reason == reason
        assert (await model.add(1))[:2] == (value + 2, pid)
        current = {CONTROL_CONTEXT_KEY: command(new, "terminate").to_dict()}
        with pytest.raises(ControlSessionRejected, match="authority_rejected"):
            await worker.future_mutation(**current)
        await authority.select(new.to_dict())
        assert await worker.future_mutation(**current) == "mutated"
        assert await local.future_mutation(**current) == "mutated"
        assert await local.future_sync_mutation(7, **current) == 7
        assert await local.future_static_mutation(7, **current) == 7
        assert await local.callback_mutation(**current) == "mutated"
        for method, args in (
            ("replace_worker", (worker.address,)),
            ("preflight_model_reload", ("counter-rep0", "/new/python")),
            ("reload_model", ("counter-rep0", {}, 30, "reload")),
        ):
            with pytest.raises(
                ControlSessionRejected, match="handoff_requires_session_transfer"
            ):
                await getattr(worker, method)(*args, **current)
        assert (await model.add(0))[:2] == (value + 2, pid)
        await authority.select(new.to_dict(), "unavailable")
        with pytest.raises(
            ControlSessionRejected, match="authority_unavailable"
        ) as rejected:
            await worker.terminate_model("counter-rep0", **current)
        assert "private-database" not in str(rejected.value)
        assert (await model.add(1))[:2] == (value + 3, pid)
        await authority.select(new.to_dict())
        await worker.terminate_model("counter-rep0", **current)
        assert "counter-rep0" not in await worker.list_models()
    finally:
        for pool in reversed(pools):
            with contextlib.suppress(Exception):
                await pool.stop()
            pool._actors.clear()
        Router.set_instance(None)


def test_read_only_allowlist_cannot_accidentally_name_missing_worker_methods():
    assert all(
        callable(getattr(WorkerActor, method, None)) for method in READ_ONLY_WORKER_RPCS
    )


@pytest.mark.parametrize("phase", ["uninstalled", "draining", "timeout", "finished"])
@pytest.mark.asyncio
async def test_heartbeats_preserve_worker_liveness_while_control_is_fenced(
    monkeypatch, phase
):
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    worker.address = "worker:1234"
    worker._actor_loop = asyncio.get_running_loop()
    fence, authority = setup_fence()
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    supervisor = HandoffSupervisor()
    supervisor.receive_heartbeat = MethodType(
        SupervisorActor.receive_heartbeat, supervisor
    )
    supervisor._worker_address_to_worker[worker.address] = worker
    supervisor._worker_ownership.incarnations[worker.address] = worker._incarnation
    worker._supervisor_ownership_supported = True
    status = WorkerStatus(update_time=0, failure_remaining_count=5, status={})
    supervisor._worker_status[worker.address] = status
    supervisor._replica_model_uid_to_worker["counter-rep0"] = worker
    supervisor._remove_dead_worker = AsyncMock(return_value=False)
    worker._supervisor_ref = supervisor
    worker._registered = True
    recover = AsyncMock()
    publish = AsyncMock()
    monkeypatch.setattr(worker, "_retry_control_faults", recover)
    monkeypatch.setattr(worker, "_record_model_versions_best_effort", publish)
    monkeypatch.setattr(supervisor, "add_worker", AsyncMock())
    release, entered = asyncio.Event(), asyncio.Event()
    held = installing = None
    old = authority.owner

    async def hold():
        async with fence.command(command(old)):
            entered.set()
            await release.wait()

    try:
        if phase != "uninstalled":
            await fence.install(old, 1)
            held = asyncio.create_task(hold())
            await entered.wait()
            authority.owner = session(2)
            installing = asyncio.create_task(
                fence.install(authority.owner, 10 if phase == "draining" else 0.02)
            )
            while fence.ready:
                await asyncio.sleep(0)
            if phase in {"timeout", "finished"}:
                with pytest.raises(asyncio.TimeoutError):
                    await installing
            if phase == "finished":
                release.set()
                await held
        assert not fence.ready
        validations = authority.calls
        clock = [0.0]
        original_sleep = asyncio.sleep

        async def one_tick(delay):
            if delay == worker_module.XINFERENCE_HEALTH_CHECK_INTERVAL:
                raise asyncio.CancelledError
            await original_sleep(delay)

        monkeypatch.setattr(supervisor_module.time, "time", lambda: clock[0])
        monkeypatch.setattr(worker_module.asyncio, "sleep", one_tick)
        for _ in range(8):
            clock[0] += worker_module.XINFERENCE_HEALTH_CHECK_INTERVAL
            # Production schedules this loop on a separate status-isolation loop.
            await asyncio.to_thread(
                lambda: asyncio.run(worker._periodical_report_status())
            )
            assert status.update_time == clock[0]
            # A stale inherited binding must not turn liveness into management.
            with fence.local_scope(command(old)):
                await worker.heartbeat()
            with pytest.raises(asyncio.CancelledError):
                await supervisor._check_dead_nodes()
        supervisor._remove_dead_worker.assert_not_awaited()
        assert supervisor._replica_model_uid_to_worker["counter-rep0"] is worker
        assert authority.calls == validations
        supervisor.add_worker.assert_not_awaited()
        recover.assert_not_awaited()
        publish.assert_not_awaited()
        with pytest.raises(ControlSessionRejected, match="missing_context"):
            await worker.report_status()
    finally:
        release.set()
        if held is not None:
            await held
        if installing is not None:
            await asyncio.gather(installing, return_exceptions=True)


@pytest.mark.parametrize("dispatch", ["local", "receive"])
@pytest.mark.asyncio
async def test_heartbeat_dispatch_needs_no_controller_or_registration(
    monkeypatch, dispatch
):
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    worker.address = "worker:1234"
    worker._control_fence, _ = setup_fence()
    call = AsyncMock()
    monkeypatch.setattr(worker, "_call_supervisor", call)
    if dispatch == "local":
        await worker.heartbeat()
    else:
        await worker.__on_receive__(("heartbeat", 0, (), {}))
    call.assert_awaited_once_with("receive_heartbeat", worker.address, add_worker=False)


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.asyncio
async def test_failed_launch_status_cleanup_preserves_legacy_behavior(
    monkeypatch, configured
):
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
    ref = object()
    uid = "counter-rep0"
    worker._model_uid_to_model[uid] = ref
    worker._model_uid_to_model_status[uid] = ModelStatus(model_state="loading")
    monkeypatch.setattr(
        worker, "terminate_model", AsyncMock(side_effect=RuntimeError("failed cleanup"))
    )
    monkeypatch.setattr(
        worker,
        "_terminate_model",
        AsyncMock(side_effect=RuntimeError("failed cleanup")),
    )
    scope = contextlib.nullcontext()
    if configured:
        fence, authority = setup_fence()
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        await fence.install(authority.owner, 1)
        scope = fence.command(command(authority.owner))
    async with scope:
        await worker._clean_up_failed_launch(uid, ref)
    assert (uid in worker._model_uid_to_model_status) == configured
    assert worker._model_uid_to_model[uid] is ref


@pytest.mark.parametrize("dispatch", ["local", "receive"])
@pytest.mark.parametrize(
    "method", ["get_gpu_allocation_status", "is_model_vllm_backend"]
)
@pytest.mark.asyncio
async def test_gpu_reads_need_no_control_context_or_worker_registration(
    monkeypatch, dispatch, method
):
    worker = WorkerActor("supervisor", None, SimpleNamespace(), [0, 1])
    fence, authority = setup_fence()
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    await worker.install_controller_session(authority.owner.to_dict())
    supervisor = SimpleNamespace(
        get_worker_resource_policy=AsyncMock(return_value=[1]),
        get_model=AsyncMock(
            return_value=SimpleNamespace(is_vllm_backend=AsyncMock(return_value=True))
        ),
        add_worker=AsyncMock(),
    )
    lookup = AsyncMock(return_value=(supervisor, 1))
    monkeypatch.setattr(worker, "_get_supervisor_ref_with_generation", lookup)
    monkeypatch.setattr(extensions, "get_extensions", lambda: (object(),))
    args = ("counter-rep0",) if method == "is_model_vllm_backend" else ()
    if dispatch == "local":
        result = await getattr(worker, method)(*args)
    else:
        result = await worker.__on_receive__((method, 0, args, {}))
    assert result is True if args else result["total"] == [1]
    lookup.assert_awaited_once_with(add_worker=False)
    supervisor.add_worker.assert_not_awaited()
    with pytest.raises(ControlSessionRejected, match="missing_context"):
        await worker.get_supervisor_ref()


@pytest.mark.asyncio
async def test_native_monitor_captures_each_fault_and_drains_inflight_recovery(
    monkeypatch,
):
    pool = SimpleNamespace(remove_sub_pool=AsyncMock())
    worker = WorkerActor("supervisor", None, pool, [])
    fence, authority = setup_fence()
    worker._control_fence, worker._lifecycle = fence, fence.lifecycle
    old = authority.owner
    await worker.install_controller_session(old.to_dict())
    faults = asyncio.Queue()
    seen = []

    async def monitor():
        while True:
            address, done = await faults.get()
            try:
                await pool.recover_sub_pool(address)
            except Exception as error:
                done.set_exception(error)
            else:
                done.set_result(True)

    monitor_task = None

    async def start_monitor():
        nonlocal monitor_task
        monitor_task = asyncio.create_task(monitor())
        pool._monitor_task = monitor_task

    pool.start_monitor = start_monitor
    worker._model_uid_to_model = {"counter-rep0": SimpleNamespace()}
    worker._model_uid_to_addr = {"counter-rep0": "dead"}
    worker._model_uid_to_launch_args = {"counter-rep0": {"model_uid": "counter-rep0"}}
    worker._model_uid_to_recover_count = {"counter-rep0": 0}

    async def record(*args, **kwargs):
        seen.append(fence.bound_context().session)

    terminate = AsyncMock(side_effect=record)
    evict = AsyncMock(side_effect=record)
    monkeypatch.setattr(worker, "terminate_model", terminate)
    monkeypatch.setattr(worker, "_evict_replica_from_supervisor", evict)
    try:
        async with fence.command(command(old)):
            await worker._ensure_subpool_monitor()
        authority.owner = second = session(2)
        await worker.install_controller_session(second.to_dict())
        completed = asyncio.get_running_loop().create_future()
        await faults.put(("dead", completed))
        assert await asyncio.wait_for(completed, 2)
        terminate.assert_awaited_once_with("counter-rep0", is_model_die=True)
        evict.assert_awaited_once_with("counter-rep0")
        assert seen == [second, second]

        entered, release = asyncio.Event(), asyncio.Event()

        async def recover(address):
            seen.append(fence.bound_context().session)
            entered.set()
            await release.wait()

        monkeypatch.setattr(worker, "recover_sub_pool", recover)
        completed = asyncio.get_running_loop().create_future()
        await faults.put(("another-dead-process", completed))
        await asyncio.wait_for(entered.wait(), 2)
        authority.owner = third = session(3)
        installing = asyncio.create_task(
            worker.install_controller_session(third.to_dict())
        )
        while fence.session != third:
            if installing.done():
                await installing
            await asyncio.sleep(0)
        assert not installing.done()
        release.set()
        assert await asyncio.wait_for(completed, 2)
        assert (await asyncio.wait_for(installing, 2))["ready"]
        assert seen[-1] == second
        with fence.local_scope(command(old)):
            with pytest.raises(ControlSessionRejected, match="stale_session"):
                await worker.recover_sub_pool("stale-callback")
        with pytest.raises(ControlSessionRejected, match="untrusted_recovery_event"):
            await pool.recover_sub_pool("forged-fault")
        completed = asyncio.get_running_loop().create_future()
        await faults.put(("third-fault", completed))
        assert await asyncio.wait_for(completed, 2)
        assert seen[-1] == third
    finally:
        if monitor_task is not None:
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)


@pytest.mark.parametrize("phase", ["fencing", "reconciling", "queued"])
@pytest.mark.asyncio
async def test_startup_cache_inventory_survives_until_active_callback(
    monkeypatch, phase
):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        tracker = await xo.create_actor(
            CacheTrackerActor, address=pool.external_address
        )
        worker = WorkerActor("supervisor", None, SimpleNamespace(), [])
        worker.address = "worker:1234"
        worker._actor_loop = asyncio.get_running_loop()
        fence, authority = setup_fence(phase="active" if phase == "queued" else phase)
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        supervisor = SimpleNamespace(
            add_worker=AsyncMock(), report_worker_status=AsyncMock()
        )
        worker._supervisor_ref = supervisor
        worker._supervisor_ref_address = "supervisor"

        async def actor_ref(*, address, uid):
            return (
                tracker if uid == CacheTrackerActor.default_uid() else SimpleNamespace()
            )

        monkeypatch.setattr(xo, "actor_ref", actor_ref)
        inventory = {
            "cached-model": [
                {
                    "model_version": "cached-v1",
                    "model_type": "embedding",
                    "cache_status": True,
                    "model_file_location": "/cache/existing",
                }
            ]
        }
        versions = MagicMock(side_effect=lambda: copy.deepcopy(inventory))
        monkeypatch.setattr(worker_module, "get_model_version_infos", versions)
        monkeypatch.setattr(worker_module, "gather_node_info", lambda: {})
        if phase == "queued":
            await fence.install(authority.owner, 1)
            async with fence.command(command(authority.owner)):
                await worker._get_supervisor_ref_with_generation(add_worker=True)
                versions.assert_not_called()
                authority.owner, authority.phase = session(2), "fencing"
        else:
            await worker._get_supervisor_ref_with_generation(add_worker=True)
        supervisor.add_worker.assert_awaited_once()
        assert not await tracker.get_model_versions("cached-model")
        await worker.install_controller_session(authority.owner.to_dict())
        assert not await tracker.get_model_versions("cached-model")
        authority.phase = "active"
        await run_worker_control_callback(worker, worker.report_status)
        entries = await tracker.get_model_versions("cached-model")
        assert entries[0]["model_file_location"] == {worker.address: "/cache/existing"}
        cached = await tracker.list_cached_models(worker.address)
        assert cached[0]["model_file_location"] == "/cache/existing"
        assert (
            await tracker.list_deletable_models("cached-v1", worker.address)
            == "/cache/existing"
        )
        versions.assert_called_once()
        await worker.install_controller_session(authority.owner.to_dict())
        await run_worker_control_callback(worker, worker.report_status)
        versions.assert_called_once()
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.parametrize("local_ref", [False, True])
@pytest.mark.asyncio
async def test_model_oom_report_checks_current_incarnation_without_controller_context(
    monkeypatch, local_ref
):
    async def post_create(self):
        pass

    monkeypatch.setattr(WorkerActor, "__post_create__", post_create)
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        ref = await xo.create_actor(
            WorkerActor, "supervisor", None, pool, [], address=pool.external_address
        )
        worker = pool._actors[ref.uid]
        fence, authority = setup_fence()
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        await ref.install_controller_session(authority.owner.to_dict())
        uid, token = "counter-rep0", "1" * 32
        worker._model_uid_to_model[uid] = SimpleNamespace()
        worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
        worker._model_uid_to_status_token = {uid: token}
        authority.owner = session(2)
        await ref.install_controller_session(authority.owner.to_dict())
        if local_ref:
            ref = await xo.actor_ref(address=ref.address, uid=ref.uid)
        model = ModelActor.__new__(ModelActor)
        model._model = object()
        model._replica_model_uid = uid
        model._worker_status_token = token
        model.model_uid = lambda: uid
        model._get_worker_ref = AsyncMock(return_value=ref)
        model.stop = AsyncMock()
        exits = []
        monkeypatch.setattr(model_module.os, "_exit", exits.append)
        await model._handle_oom_error(MemoryError("diagnostic-test"))
        status = await ref.get_model_status(uid)
        assert "out of memory" in status.last_error
        assert "diagnostic-test" in status.last_error
        assert exits == [1]
        model.stop.assert_awaited_once()
        with pytest.raises(Exception, match="out of memory"):
            await ref.get_model(uid)
        worker._model_uid_to_status_token[uid] = "2" * 32
        worker._model_uid_to_model_status[uid] = ModelStatus(model_state="ready")
        assert not await ref.report_model_oom(uid, token, "late old-model OOM")
        assert not await ref.report_model_oom(uid, "\u00e9" * 32, "invalid token")
        assert (await ref.get_model_status(uid)).last_error == ""
        with pytest.raises(ControlSessionRejected, match="missing_context"):
            await ref.update_model_status(uid, last_error="unscoped setter")
        assert await ref.report_model_oom(uid, "2" * 32, "current model OOM")
        assert (await ref.get_model_status(uid)).model_state == "ready"
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


class LaunchCounterModel(CounterModel):
    """Real subprocess actor without a model engine/download dependency."""

    def __init__(self, worker_address, model, **kwargs):
        super().__init__(worker_address)
        self.cleanup_path = model.cleanup_path
        self._test_status_token = kwargs.get("worker_status_token")

    def get_status_token_for_test(self):
        return self._test_status_token

    async def load(self):
        pass

    async def wait_for_load(self):
        pass

    def need_create_pools(self):
        return False

    def get_pool_addresses(self):
        return []

    async def stop(self):
        if self.cleanup_path:
            Path(self.cleanup_path + ".entered").touch()
            while not Path(self.cleanup_path + ".release").exists():
                await asyncio.sleep(0.01)


class LaunchProgress(contextlib.AbstractContextManager):
    def __exit__(self, *args):
        pass

    def split_stages(self, *args, **kwargs):
        pass

    def activate_stage(self):
        pass

    def set_progress(self, *args, **kwargs):
        pass


def make_launch_worker(pool, tmp_path, monkeypatch, *, cleanup=False):
    """Retain production launch/terminate/persistence; replace engine I/O only."""
    worker = WorkerActor("supervisor", None, pool, [])
    worker.address = pool.external_address
    worker._actor_loop = asyncio.get_running_loop()
    fence, authority = setup_fence()
    worker._lifecycle = fence.lifecycle
    worker._control_fence = fence
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_name": "counter"}),
        can_recover_model=AsyncMock(return_value=True),
    )
    worker._supervisor_ref = supervisor
    worker._status_guard_ref = SimpleNamespace(
        update_instance_info=AsyncMock(), update_replica_info=AsyncMock()
    )
    monkeypatch.setattr(worker_module, "ModelActor", LaunchCounterModel)
    monkeypatch.setattr(worker, "_check_model_is_valid", lambda *args: None)
    monkeypatch.setattr(worker, "_create_virtual_env_manager", lambda *args: None)
    monkeypatch.setattr(
        worker, "_get_progressor", AsyncMock(return_value=LaunchProgress())
    )
    monkeypatch.setattr(
        worker, "_get_recovery_file_path", lambda: str(tmp_path / "models.json")
    )
    monkeypatch.setattr(
        worker,
        "_get_supervisor_ref_with_generation",
        AsyncMock(return_value=(supervisor, 1)),
    )
    monkeypatch.setattr(worker, "_get_model_ability", AsyncMock(return_value=["chat"]))
    family = SimpleNamespace(
        to_description=lambda: {"model_name": "counter", "model_type": "LLM"}
    )
    model = SimpleNamespace(
        model_family=family,
        cleanup_path=str(tmp_path / "cleanup") if cleanup else None,
    )
    monkeypatch.setattr(
        worker,
        "_download_model_files",
        AsyncMock(return_value=(model, SimpleNamespace(cancelled=False))),
    )

    async def allocate(model_uid, *args, **kwargs):
        # Exercise reservation release without requiring a physical GPU.
        worker._gpu_to_model_uids[0].add(model_uid)
        return {}, []

    monkeypatch.setattr(worker, "_allocate_subpool_devices", allocate)
    return worker, authority


def counter_launch_args(uid="counter-rep0"):
    return dict(
        model_uid=uid,
        model_name="counter",
        model_size_in_billions=None,
        model_format=None,
        quantization=None,
        model_engine=None,
        n_gpu=None,
        enable_virtual_env=False,
    )


@pytest.mark.parametrize("pause", ["status", "stop", "guarded_stop", "scale_in"])
@pytest.mark.asyncio
async def test_admitted_termination_finishes_cleanup_during_handoff(
    tmp_path, monkeypatch, pause
):
    import psutil

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    release = asyncio.Event()
    try:
        worker, authority = make_launch_worker(
            pool, tmp_path, monkeypatch, cleanup=pause != "status"
        )
        old, new = authority.owner, session(2)
        await worker.install_controller_session(old.to_dict())
        await worker.launch_builtin_model(
            **counter_launch_args(), **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
        )
        uid = "counter-rep0"
        pid = worker._model_uid_to_pid[uid]
        entered = asyncio.Event()

        async def status(*args):
            entered.set()
            await release.wait()

        if pause == "status":
            worker._status_guard_ref.update_instance_info = status
        context = {CONTROL_CONTEXT_KEY: command(old).to_dict()}
        if pause == "scale_in":
            cache = SimpleNamespace(
                release_scale_in=AsyncMock(),
                renew_scale_in=AsyncMock(return_value=True),
            )
            actor_ref = xo.actor_ref

            async def lookup(*args, **kwargs):
                if kwargs.get("uid") == b"cache":
                    return cache
                return await actor_ref(*args, **kwargs)

            monkeypatch.setattr(xo, "actor_ref", lookup)
            worker._model_uid_to_model_status[uid].model_state = "ready"
            token = worker.get_drain_replica_tokens(
                {uid: worker._model_uid_to_model[uid]}
            )[uid]
            terminating = asyncio.create_task(
                worker.terminate_scaled_in_model(
                    uid, token, "cache:1234", b"cache", "lease", **context
                )
            )
        elif pause == "guarded_stop":
            worker._model_uid_to_model_status[uid].model_state = "ready"
            survivor_uid = "counter-rep1"
            survivor = worker._model_uid_to_model[survivor_uid] = object()
            worker._model_uid_to_model_status[survivor_uid] = ModelStatus(
                model_state="ready"
            )
            pair = {uid: worker._model_uid_to_model[uid], survivor_uid: survivor}
            tokens = worker.get_drain_replica_tokens(pair)
            terminating = asyncio.create_task(
                worker.terminate_drained_model(uid, tokens, **context)
            )
        else:
            terminating = asyncio.create_task(worker.terminate_model(uid, **context))
        if pause == "status":
            await asyncio.wait_for(entered.wait(), 10)
        else:

            async def stopping():
                while not (tmp_path / "cleanup.entered").exists():
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(stopping(), 10)
        authority.owner = new
        if pause == "scale_in":
            with pytest.raises(ControlSessionRejected, match="scale_in_pending"):
                await worker.install_controller_session(new.to_dict(), timeout=0.01)
            assert not worker.controller_session_status()["ready"]
            assert uid in worker._drained_model_terminations
            assert uid in worker._gpu_to_model_uids[0]
            cache.renew_scale_in.assert_awaited_once_with("lease")
            cache.release_scale_in.assert_not_awaited()
        installing = asyncio.create_task(
            worker.install_controller_session(new.to_dict())
        )
        while worker._control_fence.session != new:
            await asyncio.sleep(0)
        assert not installing.done()
        with pytest.raises(ControlSessionRejected, match="stale_session"):
            await worker.terminate_model(
                uid, **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
            )
        release.set()
        (tmp_path / "cleanup.release").touch()
        await asyncio.wait_for(terminating, 10)
        assert (await asyncio.wait_for(installing, 10))["ready"]
        if pause == "scale_in":
            cache.release_scale_in.assert_awaited_once_with("lease")
        assert not psutil.pid_exists(pid) and not pool.sub_processes
        for name in (
            "model",
            "addr",
            "launch_args",
            "model_spec",
            "model_status",
            "status_token",
            "pid",
            "subpool_addresses",
            "subpool_pids",
        ):
            assert uid not in getattr(worker, f"_model_uid_to_{name}")
        assert uid not in worker._gpu_to_model_uids[0]
        assert uid not in json.loads((tmp_path / "models.json").read_text())
        current = {CONTROL_CONTEXT_KEY: command(new).to_dict()}
        await worker.launch_builtin_model(**counter_launch_args(), **current)
        await worker.terminate_model(uid, **current)
    finally:
        release.set()
        (tmp_path / "cleanup.release").touch()
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.parametrize(
    "pause,recover,continuation",
    [
        ("remove", False, None),
        ("remove", True, None),
        ("cleanup", False, None),
        ("cleanup", True, None),
        ("launch", True, None),
        ("cleanup", True, "delete"),
        ("cleanup", True, "replace"),
        ("cleanup", True, "status"),
    ],
)
@pytest.mark.asyncio
async def test_native_fault_intent_survives_inflight_handoff(
    tmp_path, monkeypatch, pause, recover, continuation
):
    import psutil

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    release = asyncio.Event()
    try:
        worker, authority = make_launch_worker(pool, tmp_path, monkeypatch)
        old, new = authority.owner, session(2)
        await worker.install_controller_session(old.to_dict())
        await worker.launch_builtin_model(
            **counter_launch_args(), **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
        )
        uid = "counter-rep0"
        pid = worker._model_uid_to_pid[uid]
        address = worker._model_uid_to_addr[uid]
        worker._model_uid_to_recover_count[uid] = 1 if recover else 0
        worker._supervisor_ref.mark_replica_dead = AsyncMock()
        entered = asyncio.Event()
        target, name = {
            "remove": (pool, "remove_sub_pool"),
            "cleanup": (worker, "_terminate_model"),
            "launch": (worker, "_get_model_ability"),
        }[pause]
        original = getattr(target, name)

        async def paused(*args, **kwargs):
            result = await original(*args, **kwargs)
            if not entered.is_set():
                entered.set()
                await release.wait()
            return result

        monkeypatch.setattr(target, name, paused)
        psutil.Process(pid).kill()
        await asyncio.wait_for(entered.wait(), 20)
        assert address not in pool.sub_processes
        authority.owner = new
        if continuation is not None:
            authority.phase = "fencing"
        installing = asyncio.create_task(
            worker.install_controller_session(new.to_dict())
        )
        while worker._control_fence.session != new:
            await asyncio.sleep(0)
        assert not installing.done()
        release.set()
        assert (await asyncio.wait_for(installing, 20))["ready"]
        if continuation is not None:
            assert worker._pending_control_faults
            authority.phase = "active"
            current = {CONTROL_CONTEXT_KEY: command(new).to_dict()}
            if continuation == "delete":
                await worker.terminate_model(uid, **current)
            elif continuation == "replace":
                await worker.launch_builtin_model(**counter_launch_args(), **current)
                await worker.wait_for_load(uid, **current)
                replacement = worker._model_uid_to_model[uid]
            if continuation == "status":
                monkeypatch.setattr(worker, "_call_supervisor", AsyncMock())
                monkeypatch.setattr(worker_module, "gather_node_info", lambda: {})
                await worker.report_status(**current)
            else:
                await worker.install_controller_session(new.to_dict())
            if continuation == "delete":
                assert uid not in worker._model_uid_to_model
                assert not worker._pending_control_faults and not pool.sub_processes
                worker._supervisor_ref.mark_replica_dead.assert_not_awaited()
                return
            if continuation == "replace":
                assert worker._model_uid_to_model[uid] is replacement
        if recover:
            restored = worker._model_uid_to_model[uid]
            value, new_pid, _ = await restored.add(1)
            assert value == 1 and new_pid != pid
            assert worker._model_uid_to_model_status[uid].model_state == "ready"
            worker._supervisor_ref.mark_replica_dead.assert_not_awaited()
        else:
            assert uid not in worker._model_uid_to_model
            assert uid not in worker._gpu_to_model_uids[0]
            assert not pool.sub_processes
            worker._supervisor_ref.mark_replica_dead.assert_awaited_once_with(uid)
        assert not worker._pending_control_faults
    finally:
        release.set()
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.parametrize("recover", [False, True], ids=["evict", "recover"])
@pytest.mark.asyncio
async def test_real_native_monitor_handles_fault_after_session_change(
    tmp_path, monkeypatch, recover
):
    import psutil

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        worker, authority = make_launch_worker(pool, tmp_path, monkeypatch)
        old = authority.owner
        await worker.install_controller_session(old.to_dict())
        await worker.launch_builtin_model(
            **counter_launch_args(), **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
        )
        uid = "counter-rep0"
        worker._model_uid_to_recover_count[uid] = 1 if recover else 0
        old_token = worker._model_uid_to_status_token[uid]
        pid = worker._model_uid_to_pid[uid]
        assert pid != os.getpid()
        event = asyncio.Event()
        sessions = []

        async def mark_dead(model_uid):
            assert model_uid == uid
            sessions.append(worker._control_fence.bound_context().session)
            event.set()

        worker._supervisor_ref.mark_replica_dead = AsyncMock(side_effect=mark_dead)
        authority.owner = current = session(2)
        await worker.install_controller_session(current.to_dict())
        psutil.Process(pid).kill()
        if recover:

            async def ready():
                while (
                    worker._model_uid_to_pid.get(uid) in (None, pid)
                    or getattr(
                        worker._model_uid_to_model_status.get(uid), "model_state", None
                    )
                    != "ready"
                ):
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(ready(), 20)
            restored = worker._model_uid_to_model[uid]
            value, new_pid, _ = await restored.add(1)
            assert value == 1 and new_pid != pid
            assert worker._model_uid_to_status_token[uid] != old_token
            assert (
                await restored.get_status_token_for_test()
                == worker._model_uid_to_status_token[uid]
            )
            assert not worker.report_model_oom(uid, old_token, "late old-model OOM")
            worker._supervisor_ref.mark_replica_dead.assert_not_awaited()
        else:
            await asyncio.wait_for(event.wait(), 20)
            assert sessions == [current]
            assert uid not in worker._model_uid_to_model
            assert uid not in worker._model_uid_to_status_token
            assert not pool.sub_processes
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
async def test_production_launch_rolls_back_before_new_session_ack(
    tmp_path, monkeypatch
):
    import psutil

    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        worker, authority = make_launch_worker(
            pool, tmp_path, monkeypatch, cleanup=True
        )
        old, new = authority.owner, session(2)
        await worker.install_controller_session(old.to_dict())
        entered, release = asyncio.Event(), asyncio.Event()

        async def ability(*args):
            entered.set()
            await release.wait()
            return ["chat"]

        monkeypatch.setattr(worker, "_get_model_ability", ability)
        uid = "counter-rep0"
        worker._exited_scale_in_replicas[uid] = 0
        launching = asyncio.create_task(
            worker.launch_builtin_model(
                **counter_launch_args(),
                **{CONTROL_CONTEXT_KEY: command(old).to_dict()},
            )
        )
        await asyncio.wait_for(entered.wait(), 20)
        ref = worker._model_uid_to_model[uid]
        old_status_token = worker._model_uid_to_status_token[uid]
        assert await ref.get_status_token_for_test() == old_status_token
        pid = await ref.get_pid()
        assert pid != os.getpid() and psutil.pid_exists(pid)
        assert uid in json.loads((tmp_path / "models.json").read_text())
        authority.owner = new
        installing = asyncio.create_task(
            worker.install_controller_session(new.to_dict())
        )
        while worker._control_fence.session != new:
            await asyncio.sleep(0)
        release.set()

        async def wait_cleanup():
            while not (tmp_path / "cleanup.entered").exists():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_cleanup(), 10)
        assert not installing.done()
        assert worker._model_uid_to_model[uid] is ref
        assert uid in worker._gpu_to_model_uids[0]
        # Normal stale termination cannot acquire the rollback privilege.
        with pytest.raises(ControlSessionRejected, match="stale_session"):
            await worker.terminate_model(
                uid, **{CONTROL_CONTEXT_KEY: command(old).to_dict()}
            )
        (tmp_path / "cleanup.release").touch()
        with pytest.raises(ControlSessionRejected, match="stale_session"):
            await asyncio.wait_for(launching, 10)
        assert (await asyncio.wait_for(installing, 10))["ready"]
        assert not psutil.pid_exists(pid)
        assert not pool.sub_processes
        for table in (
            worker._model_uid_to_model,
            worker._model_uid_to_addr,
            worker._model_uid_to_launch_args,
            worker._model_uid_to_model_spec,
            worker._model_uid_to_model_status,
            worker._model_uid_to_status_token,
            worker._model_uid_to_pid,
            worker._model_uid_to_subpool_addresses,
            worker._model_uid_to_subpool_pids,
        ):
            assert uid not in table
        assert uid not in worker._gpu_to_model_uids[0]
        assert uid not in json.loads((tmp_path / "models.json").read_text())
        assert worker.controller_inventory(include_services=True)[
            "exited_scale_in_replicas"
        ] == {uid: 0}
        current = {CONTROL_CONTEXT_KEY: command(new).to_dict()}
        await worker.launch_builtin_model(**counter_launch_args(), **current)
        assert worker._exited_scale_in_replicas == {uid: 0}
        await worker.wait_for_load(uid, **current)
        assert uid not in worker._exited_scale_in_replicas
        assert worker._model_uid_to_status_token[uid] != old_status_token
        assert not worker.report_model_oom(uid, old_status_token, "late OOM")
        # A delayed cleanup must not touch this newer registration.
        async with worker._control_fence.command(command(new)):
            with pytest.raises(
                ControlSessionRejected, match="cleanup_resource_changed"
            ):
                await worker._terminate_model(uid, True, failed_launch_ref=ref)
        await worker.terminate_model(uid, True, **current)
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.parametrize("interruption", ["none", "fence", "cancel"])
@pytest.mark.asyncio
async def test_startup_recovery_waits_for_explicit_active_session(
    tmp_path, monkeypatch, interruption
):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        worker, authority = make_launch_worker(pool, tmp_path, monkeypatch)
        saved = {
            "counter-rep0": counter_launch_args(),
            "other-rep0": counter_launch_args("other-rep0"),
        }
        path = tmp_path / "models.json"
        path.write_text(json.dumps(saved))
        monkeypatch.setattr(worker, "_start_metrics_service", lambda: None)
        monkeypatch.setattr(worker_module, "purge_dir", lambda *args: None)
        monkeypatch.setattr(worker_module, "XINFERENCE_DISABLE_HEALTH_CHECK", True)
        monkeypatch.setattr(
            asyncio.get_running_loop(), "add_signal_handler", lambda *args: None
        )
        await worker._activate_worker(recover=True)
        assert worker._pending_recovery_launch_args == saved
        assert not worker.controller_resource_state(
            "counter-rep0", include_recovery=True
        )["empty"]
        assert json.loads(path.read_text()) == saved
        assert not pool.sub_processes
        # A different persistence trigger must retain the pending snapshot.
        worker._persist_launch_args()
        assert json.loads(path.read_text()) == saved
        authority.phase = "fencing"
        assert (await worker.install_controller_session(authority.owner.to_dict()))[
            "ready"
        ]
        assert not pool.sub_processes and json.loads(path.read_text()) == saved
        authority.phase = "active"
        if interruption != "none":
            entered, release = asyncio.Event(), asyncio.Event()

            async def ability(*args):
                entered.set()
                await release.wait()
                return ["chat"]

            monkeypatch.setattr(worker, "_get_model_ability", ability)
            resuming = asyncio.create_task(
                worker.install_controller_session(authority.owner.to_dict())
            )
            await asyncio.wait_for(entered.wait(), 20)
            if interruption == "cancel":
                resuming.cancel()
                await asyncio.sleep(0)
                assert not resuming.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(resuming, 20)
                assert not worker._pending_recovery_launch_args
                assert set(worker._model_uid_to_model) == set(saved)
            else:
                authority.owner, authority.phase = session(2), "fencing"
                fencing = asyncio.create_task(
                    worker.install_controller_session(authority.owner.to_dict())
                )
                while worker._control_fence.session != authority.owner:
                    await asyncio.sleep(0)
                release.set()
                await asyncio.wait_for(resuming, 10)
                await asyncio.wait_for(fencing, 10)
                assert not pool.sub_processes
                assert worker._pending_recovery_launch_args == saved
                assert json.loads(path.read_text()) == saved
                authority.phase = "active"
        await worker.install_controller_session(authority.owner.to_dict())
        assert not worker._pending_recovery_launch_args
        assert "counter-rep0" in await worker.list_models()
        assert worker._model_uid_to_model_status["counter-rep0"].model_state == "ready"
        assert "counter-rep0" in json.loads(path.read_text())
        await worker.terminate_model(
            "counter-rep0",
            True,
            **{CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()},
        )
        await worker.terminate_model(
            "other-rep0",
            True,
            **{CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()},
        )
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
async def test_ready_registration_recovers_persisted_models_after_releasing_lock(
    tmp_path, monkeypatch
):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    worker = None
    try:
        worker, authority = make_launch_worker(pool, tmp_path, monkeypatch)
        saved = {"counter-rep0": counter_launch_args()}
        path = tmp_path / "models.json"
        path.write_text(json.dumps(saved))
        supervisor = worker._supervisor_ref
        # Registration can remove the last live route. Recovery still consults
        # the real Supervisor's retained unexpected-loss record, not inference.
        live = SupervisorActor()
        live._unexpected_down_replicas[("counter", 0)] = "counter"
        from ..supervisor_control import SupervisorControl

        provider = SimpleNamespace(session=authority.owner, validate=authority.validate)
        live._controller_control = SupervisorControl(live, provider)
        live._controller_control.fence.ready = True
        live._controller_control.has_served = True
        supervisor.describe_model = live.describe_model
        supervisor.can_recover_model = live.can_recover_model
        worker._supervisor_init_lock = asyncio.Lock()
        monkeypatch.setattr(worker, "_start_metrics_service", lambda: None)
        monkeypatch.setattr(worker, "_cleanup_gpu_orphans_on_startup", AsyncMock())
        monkeypatch.setattr(worker_module, "purge_dir", lambda *args: None)
        monkeypatch.setattr(worker_module, "XINFERENCE_DISABLE_HEALTH_CHECK", True)
        monkeypatch.setattr(
            asyncio.get_running_loop(), "add_signal_handler", lambda *args: None
        )

        async def connect(add_worker):
            if not worker._registered:
                async with worker._supervisor_init_lock:
                    await worker.install_controller_session(authority.owner.to_dict())
                    assert not worker._pending_recovery_launch_args
                    assert not worker.controller_resource_state(
                        "counter-rep0", include_recovery=True
                    )["empty"]
                    worker._registered = True
            return supervisor, 1

        monkeypatch.setattr(worker, "_get_supervisor_ref_with_generation", connect)
        await asyncio.wait_for(worker._activate_worker(recover=True), 15)
        assert worker._registered
        assert not worker._pending_recovery_launch_args
        assert worker._model_uid_to_model_status["counter-rep0"].model_state == "ready"
        assert "counter-rep0" in json.loads(path.read_text())
        await worker.terminate_model(
            "counter-rep0",
            True,
            **{CONTROL_CONTEXT_KEY: command(authority.owner).to_dict()},
        )
    finally:
        if worker is not None:
            worker._lifecycle.stop_background()
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


@pytest.mark.asyncio
async def test_fenced_description_keeps_recovery_intent_for_retry(
    tmp_path, monkeypatch
):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    try:
        worker, authority = make_launch_worker(pool, tmp_path, monkeypatch)
        saved = {"counter-rep0": counter_launch_args()}
        path = tmp_path / "models.json"
        path.write_text(json.dumps(saved))
        worker._pending_recovery_launch_args = saved.copy()
        await worker._control_fence.install(authority.owner, 1)
        worker._supervisor_ref.describe_model.side_effect = ControlSessionRejected(
            "fence_pending"
        )
        await worker._resume_pending_recovery()
        assert worker._pending_recovery_launch_args == saved
        assert json.loads(path.read_text()) == saved
        assert not pool.sub_processes
    finally:
        await pool.stop()
        pool._actors.clear()
        Router.set_instance(None)


async def _worker_with_recovery_fault(monkeypatch, *, configured=True):
    pool = SimpleNamespace(remove_sub_pool=AsyncMock())
    worker = WorkerActor("supervisor", None, pool, [])
    if configured:
        fence, authority = setup_fence()
        worker._control_fence, worker._lifecycle = fence, fence.lifecycle
        await worker.install_controller_session(authority.owner.to_dict())
    uid = "m-rep0"
    worker._model_uid_to_model[uid] = SimpleNamespace()
    worker._model_uid_to_addr[uid] = "dead:1"
    worker._model_uid_to_launch_args[uid] = {"model_uid": uid}

    async def terminate(model_uid, is_model_die=False):
        worker._model_uid_to_model.pop(model_uid, None)
        worker._model_uid_to_addr.pop(model_uid, None)

    evict = AsyncMock()
    monkeypatch.setattr(worker, "terminate_model", AsyncMock(side_effect=terminate))
    monkeypatch.setattr(worker, "_evict_replica_from_supervisor", evict)
    monkeypatch.setattr(worker, "_call_supervisor", AsyncMock())
    monkeypatch.setattr(worker_module, "gather_node_info", lambda: {})
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlDeviceGetCount=lambda: 0,
            nvmlShutdown=lambda: None,
        ),
    )
    return worker, evict


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [True, False])
async def test_xavier_sibling_recovers_after_empty_registration(monkeypatch, handoff):
    worker, evict = await _worker_with_recovery_fault(monkeypatch)
    fence = worker._control_fence
    fence.authority.include_model_services = True
    context = {CONTROL_CONTEXT_KEY: command(fence.session).to_dict()}
    uid = "m-rep0"
    worker._model_uid_to_launch_args[uid]["xavier_config"] = {
        "autoscaling_lmcache": handoff
    }
    worker._supervisor_ref_address = worker._supervisor_address
    supervisor = worker._supervisor_ref = SimpleNamespace(
        add_worker=AsyncMock(), report_worker_status=AsyncMock()
    )
    monkeypatch.delattr(worker, "_call_supervisor")
    monkeypatch.setattr(xo, "actor_ref", AsyncMock())
    worker._record_model_versions_best_effort = AsyncMock()
    entered, release = asyncio.Event(), asyncio.Event()

    async def recover(launch_args):
        entered.set()
        await release.wait()
        worker._model_uid_to_model[uid] = object()
        worker._model_uid_to_addr[uid] = "live:1"
        worker._model_uid_to_model_spec[uid] = {}

    worker.recover_model = recover
    task = asyncio.create_task(worker._recover_sub_pool_event("dead:1"))
    worker._main_pool._monitor_task = task
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await worker.report_status(**context)
        assert worker._registered
        assert supervisor.add_worker.await_args.kwargs["replica_states"] == []
    finally:
        release.set()
        await asyncio.wait_for(task, 2)
    evict.assert_not_awaited()
    await worker.report_status(**context)
    await worker.report_status(**context)
    assert supervisor.add_worker.await_count == (2 if handoff else 1)
    if handoff:
        (row,) = supervisor.add_worker.await_args.kwargs["replica_states"]
        assert row["replica_model_uid"] == uid


@pytest.mark.parametrize("retry", ["status", "install"])
@pytest.mark.asyncio
async def test_control_fault_retry_does_not_duplicate_active_recovery(
    monkeypatch, retry
):
    worker, evict = await _worker_with_recovery_fault(monkeypatch)
    fence = worker._control_fence
    entered, release = asyncio.Event(), asyncio.Event()
    launches = []

    async def recover_model(launch_args):
        launches.append(launch_args["model_uid"])
        if len(launches) > 1:
            raise ValueError(f"{launch_args['model_uid']} is running")
        entered.set()
        await release.wait()

    monkeypatch.setattr(worker, "recover_model", recover_model)
    first = asyncio.create_task(worker._recover_sub_pool_event("dead:1"))
    worker._main_pool._monitor_task = first
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert "dead:1" in worker._pending_control_faults
        if retry == "status":
            await asyncio.wait_for(
                worker.report_status(
                    **{CONTROL_CONTEXT_KEY: command(fence.session).to_dict()}
                ),
                2,
            )
        else:
            assert (
                await asyncio.wait_for(
                    worker.install_controller_session(fence.session.to_dict()), 2
                )
            )["ready"]
        assert not first.done()
    finally:
        release.set()
        await asyncio.wait_for(first, 2)

    assert launches == ["m-rep0"]
    evict.assert_not_awaited()
    assert worker._pending_control_faults == {}
    assert not worker._recovering_models_by_pool


@pytest.mark.asyncio
async def test_interrupted_recovery_releases_guard_and_remains_retryable(monkeypatch):
    worker, evict = await _worker_with_recovery_fault(monkeypatch)
    fence = worker._control_fence
    recover = AsyncMock(
        side_effect=[ControlSessionRejected("authority_rejected"), None]
    )
    monkeypatch.setattr(worker, "recover_model", recover)

    with pytest.raises(ControlSessionRejected, match="authority_rejected"):
        async with fence.command(fence.capture_event()):
            await worker.recover_sub_pool("dead:1")

    assert "dead:1" in worker._pending_control_faults
    assert not worker._recovering_models_by_pool
    await worker.report_status(
        **{CONTROL_CONTEXT_KEY: command(fence.session).to_dict()}
    )

    assert recover.await_count == 2
    evict.assert_not_awaited()
    assert worker._pending_control_faults == {}
    assert not worker._recovering_models_by_pool


@pytest.mark.asyncio
async def test_status_report_does_not_wait_for_startup_recovery(monkeypatch):
    worker, _ = await _worker_with_recovery_fault(monkeypatch)
    worker._pending_recovery_launch_args = {"n-rep0": {"model_uid": "n-rep0"}}
    context = command(worker._control_fence.session).to_dict()

    # The loop that sends the reports also sends the heartbeats.
    async with worker._startup_recovery_lock:
        await asyncio.wait_for(
            worker.report_status(**{CONTROL_CONTEXT_KEY: context}), 2
        )

    assert "n-rep0" in worker._pending_recovery_launch_args


@pytest.mark.asyncio
async def test_recovery_without_control_fence_is_unchanged(monkeypatch):
    worker, evict = await _worker_with_recovery_fault(monkeypatch, configured=False)
    recover = AsyncMock()
    monkeypatch.setattr(worker, "recover_model", recover)

    await worker._main_pool.recover_sub_pool("dead:1")
    await worker.report_status()

    recover.assert_awaited_once_with({"model_uid": "m-rep0"})
    evict.assert_not_awaited()
    assert worker._pending_control_faults == {}
    assert not worker._recovering_models_by_pool
