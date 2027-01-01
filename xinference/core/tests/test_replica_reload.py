# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# CI: linux
"""Replica orchestration uses real model/Worker commit and rollback paths."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ..launch_history_store import LaunchHistoryStore
from ..utils import build_replica_model_uid
from .test_model_reload import make_actor, make_pipeline


def make_replicas(count=2):
    actors, workers = [], []
    uids = [build_replica_model_uid("test", index) for index in range(count)]
    for uid in uids:
        actor = make_actor()
        owner, worker = make_pipeline(actor)
        for name in (
            "_model_uid_to_model",
            "_model_uid_to_launch_args",
            "_model_uid_to_model_status",
        ):
            mapping = getattr(worker, name)
            mapping[uid] = mapping.pop("test-replica")
        worker._model_uid_to_launch_args[uid]["model_uid"] = uid
        actor.address, actor.uid = f"anchor-{uid}", uid.encode()
        worker.address = "worker"
        worker._total_gpu_devices = [0, 1]
        worker._gpu_to_model_uids = {}
        worker._user_specified_gpu_to_model_uids = {
            0: {(replica_uid, "LLM") for replica_uid in uids}
        }
        worker._allow_multi_replica_per_gpu = True
        worker._get_allowed_gpu_devices = AsyncMock(return_value=None)
        ref = worker.get_model(uid)
        ref.address, ref.uid = actor.address, actor.uid
        ref.wait_for_generation_retirement = actor.wait_for_generation_retirement
        worker.get_model = AsyncMock(return_value=ref)
        worker.preflight_model_reload = AsyncMock(return_value=None)
        actors.append(actor)
        workers.append(worker)
    owner._iter_active_replica_model_uids = lambda model_uid: iter(uids)
    owner._replica_model_uid_to_worker = dict(zip(uids, workers))
    return owner, workers, actors, uids


@pytest.mark.asyncio
async def test_reload_refuses_llm_with_replica_autoscaling():
    owner, workers, _, _ = make_replicas()
    owner._replica_autoscalers = {"test": SimpleNamespace(model_type="LLM")}
    workers[0].validate_model_reload = AsyncMock()
    with pytest.raises(ValueError, match="fixed-replica LLM deployment"):
        await owner.reload_model("test", {"max_num_seqs": 32})
    workers[0].validate_model_reload.assert_not_awaited()
    assert not owner._model_reload_tasks


@pytest.mark.asyncio
async def test_all_replicas_preflight_before_any_engine_changes():
    owner, workers, actors, _ = make_replicas()
    workers[1].validate_model_reload = AsyncMock(
        side_effect=ValueError("unsupported patch")
    )
    engines = [actor._model.engine for actor in actors]
    for actor in actors:
        actor._reload_status = {"operation_id": "previous", "status": "ready"}
    with pytest.raises(ValueError, match="unsupported patch"):
        await owner.reload_model("test", {"max_num_seqs": 32})
    assert not owner._model_reload_tasks
    assert [actor._model.engine for actor in actors] == engines
    assert all(not actor._model.stops for actor in actors)
    assert all(
        actor._reload_status == {"operation_id": "previous", "status": "ready"}
        for actor in actors
    )


@pytest.mark.asyncio
async def test_reload_is_sequential_and_fences_scale():
    owner, workers, actors, uids = make_replicas()
    entered, release = asyncio.Event(), asyncio.Event()
    replace = workers[0]._replace_model_generation

    async def gated(*args, **kwargs):
        entered.set()
        await release.wait()
        return await replace(*args, **kwargs)

    workers[0]._replace_model_generation = gated
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    await entered.wait()
    assert actors[1]._model._reload_config["max_num_seqs"] == 16
    assert actors[1]._model.stops == 0
    assert (await owner.get_model_reload_status("test"))["completed_replicas"] == 0
    with pytest.raises(RuntimeError, match="reload in progress"):
        await owner.add_model_replica("test")
    with pytest.raises(RuntimeError, match="reload in progress"):
        await owner.terminate_model_replica("test", 1)
    release.set()
    await task
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "ready"
    assert status["completed_replicas"] == status["replica_count"] == 2
    assert [row["replica_uid"] for row in status["replicas"]] == uids
    assert all(row["status"] == "ready" for row in status["replicas"])
    assert all(actor._model._reload_config["max_num_seqs"] == 32 for actor in actors)
    owner._launch_history_store.update_autostart_launch_config.assert_called_once()


def _simulate_older_anchor(monkeypatch, ref, support):
    from .. import model_generation
    from .test_model_generation import ServingGeneration

    if support == "missing":
        del ref.wait_for_generation_retirement
    elif support == "old_signature":

        async def wait_without_check_only(address, uid):
            pytest.fail("Preflight must not start a blocking retirement wait")

        ref.wait_for_generation_retirement = wait_without_check_only
    else:
        assert support == "forwarded"
        monkeypatch.setattr(
            model_generation,
            "LOCAL_METHODS",
            model_generation.LOCAL_METHODS - {"wait_for_generation_retirement"},
        )
        anchor = ServingGeneration("old")
        anchor.address, anchor.uid = ref.address, ref.uid
        target = ServingGeneration("new")
        target.address, target.uid = "new-pool", b"new"
        anchor._serving_generation = target

        async def forwarded(*args, **kwargs):
            return await anchor.__on_receive__(
                ("wait_for_generation_retirement", 0, args, kwargs)
            )

        ref.wait_for_generation_retirement = forwarded


@pytest.mark.asyncio
@pytest.mark.parametrize("older_index", [0, 1])
@pytest.mark.parametrize("support", ["missing", "forwarded", "old_signature"])
async def test_rolling_reload_stops_if_anchor_lacks_retirement_wait(
    monkeypatch, older_index, support
):
    owner, workers, actors, uids = make_replicas(older_index + 2)
    ref = await workers[older_index].get_model(uids[older_index])
    _simulate_older_anchor(monkeypatch, ref, support)
    engines = [actor._model.engine for actor in actors]
    for worker in workers:
        worker.reload_model = AsyncMock(wraps=worker.reload_model)
    with pytest.raises(RuntimeError, match="restart.*supporting Xinference"):
        await owner.reload_model("test", {"max_num_seqs": 32})
    assert not owner._model_reload_tasks
    assert not owner._model_reload_status
    assert [actor._model.engine for actor in actors] == engines
    assert all(actor._model._reload_config["max_num_seqs"] == 16 for actor in actors)
    assert all(not actor._model.stops for actor in actors)
    for worker in workers:
        worker.reload_model.assert_not_awaited()
        worker._persist_launch_args.assert_not_called()
    owner._launch_history_store.update_autostart_launch_config.assert_not_called()


@pytest.fixture
def retiring_replicas(monkeypatch):
    import os

    import psutil

    from ...model.llm import weight_cache
    from .. import model_generation
    from ..model_generation import _check_generation_capacity

    owner, workers, actors, uids = make_replicas()
    state = SimpleNamespace(
        entered=asyncio.Event(),
        release=asyncio.Event(),
        launching=asyncio.Event(),
        capacity_checked=asyncio.Event(),
        freed=False,
        fail=False,
    )

    async def stop_old_engine():
        state.entered.set()
        await state.release.wait()
        if state.fail:
            raise RuntimeError("stop failed")
        state.freed = True

    anchor = actors[0]
    actors[1].retire_generation_engine = stop_old_engine
    anchor._replica_model_uid = uids[0]
    anchor._serving_generation = SimpleNamespace(
        uid=b"old",
        address="old-pool",
        generation_serve_count=AsyncMock(return_value=0),
        retire_generation_engine=stop_old_engine,
    )
    candidate = SimpleNamespace(uid=b"new", generation_ready=AsyncMock())
    anchor._get_worker_ref = AsyncMock(
        return_value=SimpleNamespace(retire_model_generation_pool=AsyncMock())
    )

    async def replace_first(
        uid, config, python_executable, operation_id, drain_timeout
    ):
        await anchor.commit_model_generation(candidate, operation_id, True, "cache")
        return True

    workers[0]._replace_model_generation = replace_first
    model = actors[1]._model
    model._weight_cache.process = SimpleNamespace(pid=12345)
    model._weight_cache.config = {}
    model._reload_config["gpu_memory_utilization"] = 0.3
    gib = 1024**3
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )

    def snapshot():
        processes = {os.getpid(): 4 * gib, 12345: 2 * gib, 67890: 6 * gib}
        if not state.freed:
            processes[67891] = 8 * gib
        return {0: (30 * gib, 30 * gib - sum(processes.values()), processes)}

    monkeypatch.setattr(weight_cache, "_gpu_memory_snapshot", snapshot)
    # Exercise the real Worker preflight as well as the launch-time check.
    del workers[1].preflight_model_reload
    ref = workers[1]._model_uid_to_model[uids[1]]
    ref.model_generation_protocol = AsyncMock(return_value=1)
    ref.export_model_generation = AsyncMock(
        return_value={"config": model._reload_config}
    )
    ref.check_generation_capacity = AsyncMock(wraps=actors[1].check_generation_capacity)
    state.environment = AsyncMock(return_value=("/model/python", {}, True))
    monkeypatch.setattr(
        model_generation, "_prepare_generation_environment", state.environment
    )
    state.preflight = ref
    replace_second = workers[1]._replace_model_generation

    async def check_then_replace(
        uid, config, python_executable, operation_id, drain_timeout
    ):
        state.launching.set()
        await actors[1].begin_generation_reload(operation_id, drain_timeout)
        state.capacity_checked.set()
        _check_generation_capacity(model, [], model._reload_config, True)
        return await replace_second(
            uid, config, python_executable, operation_id, drain_timeout
        )

    workers[1]._replace_model_generation = check_then_replace
    assert all(
        worker._model_uid_to_launch_args[uid]["gpu_idx"] == [0]
        for worker, uid in zip(workers, uids)
    )
    return owner, actors, state


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", ["explicit", "auto", "different_worker"])
async def test_independent_replicas_cut_over_while_old_request_runs(
    retiring_replicas, placement
):
    from ..model import request_limit
    from .test_model_generation import ServingGeneration

    owner, actors, state = retiring_replicas
    uids = list(owner._replica_model_uid_to_worker)
    workers = list(owner._replica_model_uid_to_worker.values())
    if placement == "different_worker":
        workers[1].address = "other-worker"
        workers[1].get_gpu_allocation_status = AsyncMock(
            side_effect=AttributeError("old worker has no allocation snapshot")
        )
    else:
        for worker, uid, device in zip(workers, uids, [0, 1]):
            if placement == "auto":
                worker._model_uid_to_launch_args[uid].update(gpu_idx=None, n_gpu="auto")
                worker._user_specified_gpu_to_model_uids = {}
                worker._gpu_to_model_uids = {0: {uids[0]}, 1: {uids[1]}}
            else:
                worker._model_uid_to_launch_args[uid]["gpu_idx"] = [device]
                worker._user_specified_gpu_to_model_uids = {
                    0: {(uids[0], "LLM")},
                    1: {(uids[1], "LLM")},
                }
    # The second GPU has room even while GPU 0 retains the old engine.
    from ...model.llm import weight_cache

    snapshot = weight_cache._gpu_memory_snapshot

    def independent_snapshot():
        total, _, processes = snapshot()[0]
        processes.pop(67891, None)
        return {1: (total, total - sum(processes.values()), processes)}

    # Use the fixture's monkeypatch lifetime through a local context.
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(weight_cache, "_gpu_memory_snapshot", independent_snapshot)
        old = ServingGeneration("old")
        request_entered, request_release = asyncio.Event(), asyncio.Event()

        @request_limit
        async def held_request(self):
            request_entered.set()
            await request_release.wait()
            assert not self.stopped
            return "old-result"

        request = asyncio.create_task(held_request(old))
        await request_entered.wait()
        actors[0]._serving_generation.generation_serve_count = AsyncMock(
            side_effect=old.generation_serve_count
        )
        await owner.reload_model("test", {"max_num_seqs": 32})
        task = owner._model_reload_tasks["test"]
        try:
            await asyncio.wait_for(asyncio.shield(task), 1)
            status = await owner.get_model_reload_status("test")
            assert status["status"] == "ready" and status["completed_replicas"] == 2
            state.preflight.check_generation_capacity.assert_awaited_once()
            assert state.capacity_checked.is_set()
            assert not request.done() and old._serve_count == 1
            assert not state.entered.is_set() and not state.freed
            assert actors[0]._serving_generation.uid == b"new"
            assert actors[1]._model._reload_config["max_num_seqs"] == 32
            request_release.set()
            assert await asyncio.wait_for(request, 1) == "old-result"
            await asyncio.wait_for(state.entered.wait(), 1)
        finally:
            request_release.set()
            state.release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(request, task, return_exceptions=True)
            await asyncio.wait_for(
                asyncio.gather(*actors[0]._generation_retirement_tasks), 1
            )


@pytest.mark.asyncio
async def test_unknown_placement_bounds_wait_and_preserves_retirement(
    retiring_replicas, monkeypatch
):
    from .. import model_reload

    owner, actors, state = retiring_replicas
    workers = list(owner._replica_model_uid_to_worker.values())
    workers[1].get_gpu_allocation_status = AsyncMock(return_value={})
    monkeypatch.setattr(
        model_reload, "UNKNOWN_PLACEMENT_RETIREMENT_TIMEOUT", 0, raising=False
    )
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(asyncio.shield(task), 1)
        status = await owner.get_model_reload_status("test")
        assert status["status"] == "error" and status["partial"]
        assert "retirement" in status["error"] and "retry" in status["error"]
        assert [row["status"] for row in status["replicas"]] == ["ready", "skipped"]
        assert not state.capacity_checked.is_set() and not state.freed
        assert actors[0]._serving_generation.uid == b"new"
        assert actors[1]._model._reload_config["max_num_seqs"] == 16
        assert all(
            not cleanup.cancelled()
            for cleanup in actors[0]._generation_retirement_tasks
        )
        owner._launch_history_store.update_autostart_launch_config.assert_not_called()
    finally:
        state.release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(
            asyncio.gather(*actors[0]._generation_retirement_tasks), 1
        )
    assert state.freed and not actors[0]._retiring_generations


@pytest.mark.asyncio
async def test_independent_replica_precedes_wait_for_nonadjacent_gpu_peer():
    owner, workers, actors, uids = make_replicas(3)
    entered, release = asyncio.Event(), asyncio.Event()
    for worker in workers:
        worker._user_specified_gpu_to_model_uids = {
            0: {(uids[0], "LLM"), (uids[2], "LLM")},
            1: {(uids[1], "LLM")},
        }
    ref = await workers[0].get_model(uids[0])

    async def wait_for_retirement(address, uid, check_only=False):
        assert (address, uid) == (ref.address, ref.uid)
        if not check_only:
            entered.set()
            await release.wait()

    ref.wait_for_generation_retirement = wait_for_retirement
    # Neither independent nor final replicas need retirement-wait support.
    for index in [1, 2]:
        del (await workers[index].get_model(uids[index])).wait_for_generation_retirement
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert [actor._model._reload_config["max_num_seqs"] for actor in actors] == [
            32,
            32,
            16,
        ]
        status = await owner.get_model_reload_status("test")
        assert [row["status"] for row in status["replicas"]] == [
            "ready",
            "ready",
            "queued",
        ]
        release.set()
        await asyncio.wait_for(task, 1)
        assert (await owner.get_model_reload_status("test"))["status"] == "ready"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_rollback_during_retirement_wait_skips_next_replica():
    owner, workers, actors, uids = make_replicas(3)
    entered, release = asyncio.Event(), asyncio.Event()
    for worker in workers:
        worker._user_specified_gpu_to_model_uids = {
            0: {(uids[0], "LLM"), (uids[2], "LLM")},
            1: {(uids[1], "LLM")},
        }
    ref = await workers[0].get_model(uids[0])

    async def wait_for_retirement(address, uid, check_only=False):
        assert (address, uid) == (ref.address, ref.uid)
        if not check_only:
            entered.set()
            await release.wait()

    ref.wait_for_generation_retirement = wait_for_retirement
    workers[2].reload_model = AsyncMock(wraps=workers[2].reload_model)
    job = await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        status = await owner.get_model_reload_status("test")
        assert [row["status"] for row in status["replicas"]] == [
            "ready",
            "ready",
            "queued",
        ]
        observed = {
            "operation_id": job["operation_id"],
            "status": "error",
            "stage": "error",
            "restored": True,
            "error": "candidate exited",
        }
        actors[1]._reload_status = observed
        await owner.restore_model_reload_config(uids[1], {"max_num_seqs": 16}, observed)
        release.set()
        await asyncio.wait_for(task, 1)
        status = await owner.get_model_reload_status("test")
        assert [row["status"] for row in status["replicas"]] == [
            "ready",
            "error",
            "skipped",
        ]
        assert status["status"] == "error" and status["partial"]
        assert status["completed_replicas"] == 1
        assert "candidate exited" in status["error"]
        assert status["replicas"][1]["restored"]
        workers[2].reload_model.assert_not_called()
        assert actors[2]._model._reload_config["max_num_seqs"] == 16
        assert actors[2]._model.stops == 0
        owner._launch_history_store.update_autostart_launch_config.assert_not_called()
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "error", "cancel"])
@pytest.mark.parametrize("placement", ["same_gpu", "shared_process"])
async def test_rolling_reload_waits_for_retirement_before_next_capacity_check(
    retiring_replicas, outcome, placement
):
    owner, actors, state = retiring_replicas
    if placement == "shared_process":
        uids = list(owner._replica_model_uid_to_worker)
        workers = list(owner._replica_model_uid_to_worker.values())
        ref = await workers[0].get_model(uids[0])
        (await workers[1].get_model(uids[1])).address = ref.address
        for worker in workers:
            worker._user_specified_gpu_to_model_uids = {
                0: {(uids[0], "LLM")},
                1: {(uids[1], "LLM")},
            }
    state.fail = outcome == "error"
    # This is not a deadline for retirement of the replacement's predecessor.
    await owner.reload_model("test", {"max_num_seqs": 32}, drain_timeout=0)
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(state.entered.wait(), 1)
        await asyncio.sleep(0)
        assert not state.capacity_checked.is_set()
        assert not task.done()
        state.environment.assert_awaited_once()
        state.preflight.check_generation_capacity.assert_not_awaited()
        assert actors[0]._serving_generation.uid == b"new"
        assert actors[1]._model.stops == 0
        status = await owner.get_model_reload_status("test")
        assert status["status"] == "reloading"
        assert [row["status"] for row in status["replicas"]] == ["ready", "queued"]
        if outcome == "cancel":
            retiring = tuple(actors[0]._generation_retirement_tasks)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert all(not cleanup.cancelled() for cleanup in retiring)
            assert not state.capacity_checked.is_set()
            assert (await owner.get_model_reload_status("test"))[
                "status"
            ] == "cancelled"
        else:
            state.release.set()
            await asyncio.wait_for(task, 1)
            status = await owner.get_model_reload_status("test")
            if outcome == "error":
                assert status["status"] == "error" and status["partial"]
                assert "cleanup failed" in status["error"]
                assert [row["status"] for row in status["replicas"]] == [
                    "ready",
                    "skipped",
                ]
                assert not state.capacity_checked.is_set()
                owner._launch_history_store.update_autostart_launch_config.assert_not_called()
            else:
                assert status["status"] == "ready"
                assert status["completed_replicas"] == 2
                assert state.freed and state.capacity_checked.is_set()
                owner._launch_history_store.update_autostart_launch_config.assert_called_once()
    finally:
        state.release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(
            asyncio.gather(*actors[0]._generation_retirement_tasks), 1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "anchor", ["current", "legacy", "missing", "old_signature", "forwarded"]
)
async def test_preflight_defers_capacity_while_own_previous_engine_drains(
    monkeypatch, retiring_replicas, anchor
):
    owner, actors, state = retiring_replicas
    first, second = owner._replica_model_uid_to_worker.values()
    second.address = "other-worker"
    first._replace_model_generation = AsyncMock(return_value=True)
    if anchor == "legacy":
        state.preflight.wait_for_generation_retirement = AsyncMock(return_value=None)
    elif anchor != "current":
        _simulate_older_anchor(monkeypatch, state.preflight, anchor)
    actor = actors[1]
    actor._retiring_generations = [None]
    actor._start_generation_retirement(None)
    await asyncio.wait_for(state.entered.wait(), 1)
    try:
        await owner.reload_model("test", {"max_num_seqs": 32})
        task = owner._model_reload_tasks["test"]
        await asyncio.wait_for(state.launching.wait(), 1)
        state.environment.assert_awaited_once()
        state.preflight.check_generation_capacity.assert_not_awaited()
        assert not state.capacity_checked.is_set()
        state.release.set()
        await asyncio.wait_for(task, 1)
        assert state.freed and state.capacity_checked.is_set()
        assert (await owner.get_model_reload_status("test"))["status"] == "ready"
    finally:
        state.release.set()
        await asyncio.gather(*actor._generation_retirement_tasks)


@pytest.mark.asyncio
async def test_failed_replica_stops_rollout_and_retry_commits_desired_config(tmp_path):
    owner, workers, actors, uids = make_replicas(3)
    store = LaunchHistoryStore(str(tmp_path / "history.db"))
    store.upsert_autostart(
        {
            "launch": {
                "model_uid": "test",
                "model_name": "qwen",
                "replica": 3,
                "max_num_seqs": 16,
            }
        },
        "owner",
    )
    owner._launch_history_store = store
    load = actors[1]._model.load

    def fail_candidate():
        if actors[1]._model._model_config["max_num_seqs"] == 32:
            raise RuntimeError("candidate failed")
        load()

    actors[1]._model.load = fail_candidate
    await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["partial"]
    assert status["completed_replicas"] == 1
    assert [row["status"] for row in status["replicas"]] == [
        "ready",
        "error",
        "skipped",
    ]
    assert status["replicas"][1]["restored"]
    assert [
        workers[i]._model_uid_to_launch_args[uid]["max_num_seqs"]
        for i, uid in enumerate(uids)
    ] == [32, 16, 16]
    assert actors[2]._model.stops == 0
    assert store.list_autostart()[0]["launch"]["max_num_seqs"] == 16
    actors[1]._model.load = load
    await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    assert (await owner.get_model_reload_status("test"))["status"] == "ready"
    assert store.list_autostart()[0]["launch"]["max_num_seqs"] == 32


@pytest.mark.asyncio
async def test_metadata_exposes_common_and_mixed_values_without_nested_python_paths():
    owner, _, actors, uids = make_replicas()
    actors[1]._model._reload_config["max_num_seqs"] = 32
    metadata = await owner.get_model_reload_config("test")
    assert metadata["enabled"]
    assert "max_num_seqs" not in metadata["model_config"]
    assert metadata["mixed_parameters"] == ["max_num_seqs"]
    assert [row["replica_uid"] for row in metadata["replicas"]] == uids
    assert all("python_executable" not in row for row in metadata["replicas"])


@pytest.mark.asyncio
async def test_mixed_engines_accept_shared_parser_changes_through_rest():
    from unittest.mock import MagicMock

    from ...api.restful_api import RESTfulAPI
    from ...model.llm.reasoning_parser import ReasoningParser

    owner, _, actors, _ = make_replicas()
    actors[1]._model._weight_cache_engine = "sglang"
    for actor in actors:
        actor._model.reasoning_parser = ReasoningParser(False, "<think>", "</think>")
    metadata = await owner.get_model_reload_config("test")
    assert metadata["engine"] == "vllm"
    assert metadata["parameters"] == {"reasoning_content": "bool"}
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=owner)
    response = await api.reload_model(
        "test",
        MagicMock(
            json=AsyncMock(return_value={"model_config": {"reasoning_content": True}})
        ),
    )
    assert response.status_code == 202
    await owner._model_reload_tasks["test"]
    assert (await owner.get_model_reload_status("test"))["completed_replicas"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("protocol", [None, 1])
async def test_supervisor_hides_incompatible_worker_reload(count, protocol):
    owner, workers, _, uids = make_replicas(count)
    config = await workers[-1].get_model_reload_config(uids[-1])
    if protocol is None:
        config.pop("kv_handoff_protocol")
    else:
        config["kv_handoff_protocol"] = protocol
    # A retained Worker can still advertise the old replacement path.
    workers[-1].get_model_reload_config = AsyncMock(return_value=config)
    metadata = await owner.get_model_reload_config("test")
    assert not metadata["enabled"]
    assert "kv_cache_handoff" not in metadata
    assert config["enabled"] and config["kv_cache_handoff"]
    if count > 1:
        assert [item["enabled"] for item in metadata["replicas"]] == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("protocol", [None, 1])
async def test_old_worker_with_current_actor_blocks_rollout(count, protocol):
    owner, workers, actors, uids = make_replicas(count)
    # The old Worker returns the retained actor's current metadata unchanged.
    config = await workers[-1]._model_uid_to_model[uids[-1]].get_reload_config()
    assert config["kv_handoff_protocol"] == actors[-1].kv_handoff_protocol
    if protocol is not None:
        config["worker_kv_handoff_protocol"] = protocol
    workers[-1].get_model_reload_config = AsyncMock(
        side_effect=lambda uid: config.copy()
    )
    metadata = await owner.get_model_reload_config("test")
    assert not metadata["enabled"]
    assert "kv_cache_handoff" not in metadata
    assert "worker_kv_handoff_protocol" not in metadata
    assert metadata["kv_handoff_disabled_reason"] == "worker_protocol"
    if count > 1:
        assert [item["enabled"] for item in metadata["replicas"]] == [True, False]
    with pytest.raises(ValueError, match="compatible shared GPU KV pool"):
        await owner.reload_model("test", {"max_num_seqs": 32})
    assert not owner._model_reload_tasks
    assert all(actor._model.stops == 0 for actor in actors)


@pytest.mark.asyncio
@pytest.mark.parametrize("python_only", [False, True])
@pytest.mark.parametrize("legacy", ["weights", "old_protocol", "no_protocol"])
async def test_retained_actor_blocks_rollout_before_any_replica_changes(
    python_only, legacy
):
    from ...model.llm.reasoning_parser import ReasoningParser

    owner, workers, actors, uids = make_replicas()
    second = workers[1]._model_uid_to_model[uids[1]]
    config = await second.get_reload_config()
    if legacy == "weights":
        config.pop("kv_cache_handoff")
    elif legacy == "old_protocol":
        config["kv_handoff_protocol"] -= 1
    else:
        config.pop("kv_handoff_protocol")
    second.get_reload_config = AsyncMock(side_effect=config.copy)
    assert not (await owner.get_model_reload_config("test"))["enabled"]
    with pytest.raises(ValueError, match="test-rep1.*compatible shared GPU KV pool"):
        await owner.reload_model(
            "test",
            {} if python_only else {"max_num_seqs": 32},
            python_executable="/new/python" if python_only else None,
        )
    assert not owner._model_reload_tasks
    assert all(actor._model.stops == 0 for actor in actors)
    for actor in actors:
        actor._model.reasoning_parser = ReasoningParser(False, "<think>", "</think>")
    await owner.reload_model("test", {"reasoning_content": True})
    await owner._model_reload_tasks["test"]
    assert all(actor._model.reasoning_parser.reasoning_content for actor in actors)


@pytest.mark.asyncio
async def test_environment_upgrade_preflights_retention_on_every_replica():
    owner, _, actors, _ = make_replicas()
    actors[1]._model._enable_weight_cache = False
    actors[1]._model._weight_cache = None
    with pytest.raises(ValueError, match="no retained GPU weights"):
        await owner.reload_model("test", {}, python_executable="/new/python")
    assert not owner._model_reload_tasks
    assert all(actor._model.stops == 0 for actor in actors)


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize(
    "failure",
    ["missing", "vllm", "torch", "kv_handoff_protocol", "capacity", "retirement"],
)
async def test_bad_replica_preflight_stops_before_first_cutover(
    monkeypatch, explicit, failure
):
    from .. import model_generation

    owner, workers, actors, uids = make_replicas()
    protocol = model_generation.ModelGenerationMixin.kv_handoff_protocol
    versions = {"vllm": "1", "torch": "2", "kv_handoff_protocol": protocol}
    for index, (worker, actor, uid) in enumerate(zip(workers, actors, uids)):
        del worker.preflight_model_reload  # Exercise the real Worker probe.
        worker.address = f"worker-{index}"
        worker.reload_model = AsyncMock()
        ref = worker._model_uid_to_model[uid]
        ref.model_generation_protocol = AsyncMock(return_value=1)
        ref.check_generation_capacity = AsyncMock()
        if index == 1 and failure == "capacity":
            ref.check_generation_capacity.side_effect = ValueError(
                "Insufficient GPU memory on GPU 1"
            )
        if index == 1 and failure == "retirement":
            ref.wait_for_generation_retirement = AsyncMock(
                side_effect=RuntimeError("retirement probe failed")
            )
        ref.export_model_generation = AsyncMock(
            return_value={
                "engine": "vllm",
                "config": {"max_num_seqs": 16, "gpu_memory_utilization": 0.8},
                "engine_version": versions["vllm"],
                "torch_version": versions["torch"],
                "kv_source": "source",
                "kv_handoff_protocol": protocol,
                "env": {"CUDA_VISIBLE_DEVICES": str(index)},
                "python_executable": f"/current/{uid}/python",
                "runtime_env": {"PYTHONPATH": "serving"},
            }
        )
        actor._reload_status = {"status": "ready"}

    async def probe(executable, engine, env):
        uid = env["XINFERENCE_MODEL_UID"]
        assert executable == ("/new/python" if explicit else f"/current/{uid}/python")
        assert engine == "vllm"
        assert env["CUDA_VISIBLE_DEVICES"] == str(uids.index(uid))
        assert env["PYTHONPATH"] == ("" if explicit else "serving")
        if uid == uids[0] or failure in {"capacity", "retirement"}:
            return versions
        if failure == "missing":
            raise FileNotFoundError("missing interpreter")
        return {**versions, failure: "incompatible"}

    monkeypatch.setattr(model_generation, "probe_environment", probe)
    await owner.reload_model(
        "test",
        {} if explicit else {"max_num_seqs": 32},
        python_executable="/new/python" if explicit else None,
    )
    await owner._model_reload_tasks["test"]
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and uids[1] in status["error"]
    reason = {
        "missing": "missing interpreter",
        "capacity": "Insufficient GPU memory on GPU 1",
        "retirement": "retirement probe failed",
    }.get(failure, "KV handoff requires")
    assert reason in status["error"]
    assert status["completed_replicas"] == 0 and not status["partial"]
    assert [row["status"] for row in status["replicas"]] == ["skipped", "error"]
    assert "restored" not in status and "restored" not in status["replicas"][1]
    for worker, actor, uid in zip(workers, actors, uids):
        ref = worker._model_uid_to_model[uid]
        ref.export_model_generation.assert_awaited_once_with({})
        if uid == uids[0] or failure == "capacity":
            ref.check_generation_capacity.assert_awaited_once_with(
                {"max_num_seqs": 16 if explicit else 32, "gpu_memory_utilization": 0.8},
                True,
            )
        else:
            ref.check_generation_capacity.assert_not_awaited()
        worker.reload_model.assert_not_awaited()
        worker._persist_launch_args.assert_not_called()
        assert actor._reload_status == {"status": "ready"}
    owner._launch_history_store.update_autostart_launch_config.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, expected",
    [
        (
            AttributeError("Worker has no attribute 'preflight_model_reload'"),
            "Upgrade the Worker to support replica environment and GPU memory checks",
        ),
        (
            TypeError(
                "WorkerActor.preflight_model_reload() got an unexpected keyword argument 'patch'"
            ),
            "Upgrade the Worker to support replica environment and GPU memory checks",
        ),
        (AttributeError("unrelated"), "unrelated"),
        (TypeError("invalid capacity input"), "invalid capacity input"),
    ],
)
async def test_preflight_reports_each_incompatible_worker(error, expected):
    owner, workers, actors, uids = make_replicas(3)
    workers[1].preflight_model_reload = AsyncMock(side_effect=error)
    workers[2].preflight_model_reload = AsyncMock(side_effect=asyncio.TimeoutError)
    await owner.reload_model("test", {}, python_executable="/new/python")
    await owner._model_reload_tasks["test"]
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error"
    assert status["error"] == f"Replica {uids[1]}: {expected}"
    assert [row["status"] for row in status["replicas"]] == [
        "skipped",
        "error",
        "error",
    ]
    assert status["replicas"][1]["error"] == expected
    assert "timed out" in status["replicas"][2]["error"]
    assert all(actor._model.stops == 0 for actor in actors)


@pytest.mark.asyncio
async def test_placement_change_during_preflight_prevents_dispatch():
    owner, workers, _, uids = make_replicas()
    entered, release = asyncio.Event(), asyncio.Event()

    async def probe(uid, python_executable, *, patch):
        entered.set()
        await release.wait()

    workers[1].preflight_model_reload = probe
    for worker in workers:
        worker.reload_model = AsyncMock()
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(entered.wait(), 2)
        uids.pop(0)
    finally:
        release.set()
        await task
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and "placement changed" in status["error"]
    assert [row["status"] for row in status["replicas"]] == ["skipped", "skipped"]
    for worker in workers:
        worker.reload_model.assert_not_awaited()
    owner._launch_history_store.update_autostart_launch_config.assert_not_called()


@pytest.mark.asyncio
async def test_reload_probes_one_interpreter_per_worker_before_first_replacement():
    owner, workers, _, uids = make_replicas(3)
    workers[2].address = "other-worker"
    entered = [asyncio.Event() for _ in workers]
    first, release = asyncio.Event(), asyncio.Event()

    async def probe(uid, python_executable, *, patch):
        entered[uids.index(uid)].set()
        await (first if uid == uids[0] else release).wait()

    for worker in workers:
        worker.preflight_model_reload = AsyncMock(side_effect=probe)
    workers[0].reload_model = AsyncMock(wraps=workers[0].reload_model)
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(asyncio.gather(entered[0].wait(), entered[2].wait()), 2)
        assert not entered[1].is_set()
        first.set()
        await asyncio.wait_for(entered[1].wait(), 2)
        workers[0].reload_model.assert_not_awaited()
        assert (await owner.get_model_reload_status("test"))["completed_replicas"] == 0
    finally:
        first.set()
        release.set()
        await task
    for worker, uid in zip(workers, uids):
        worker.preflight_model_reload.assert_awaited_once_with(
            uid, None, patch=None if uid == uids[1] else {"max_num_seqs": 32}
        )
    assert (await owner.get_model_reload_status("test"))["completed_replicas"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("count, parser_only", [(1, False), (2, True)])
async def test_no_extra_environment_probe_for_single_replica_or_hot_reload(
    count, parser_only
):
    from ...model.llm.reasoning_parser import ReasoningParser

    owner, workers, actors, _ = make_replicas(count)
    for actor in actors:
        actor._model.reasoning_parser = ReasoningParser(False, "<think>", "</think>")
    patch = {"reasoning_content": True} if parser_only else {"max_num_seqs": 32}
    await owner.reload_model("test", patch)
    await owner._model_reload_tasks["test"]
    assert (await owner.get_model_reload_status("test"))["status"] == "ready"
    for worker in workers:
        worker.preflight_model_reload.assert_not_awaited()


@pytest.mark.asyncio
async def test_normalized_replica_limits_and_model_autostart_preserve_other_modalities(
    tmp_path,
):
    owner, workers, _, uids = make_replicas()
    field = "limit_mm_per_prompt"
    store = LaunchHistoryStore(str(tmp_path / "history.db"))
    store.upsert_autostart(
        {
            "launch": {
                "model_uid": "test",
                "model_name": "qwen",
                field: {"image": 2, "video": 3},
            }
        },
        "owner",
    )
    owner._launch_history_store = store
    for index, worker in enumerate(workers):
        worker.address = f"worker-{index}"
        worker.validate_model_reload = AsyncMock(
            return_value={field: {"image": 8, "video": index}}
        )
        worker._replace_model_generation = AsyncMock(return_value=True)
    await owner.reload_model("test", {field: {"image": 8}})
    await owner._model_reload_tasks["test"]
    assert (await owner.get_model_reload_status("test"))["status"] == "ready"
    for index, (worker, uid) in enumerate(zip(workers, uids)):
        worker.preflight_model_reload.assert_awaited_once_with(
            uid, None, patch={field: {"image": 8, "video": index}}
        )
        assert worker._model_uid_to_launch_args[uid][field] == {
            "image": 8,
            "video": index,
        }
    assert store.list_autostart()[0]["launch"][field] == {"image": 8, "video": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,field",
    [("vllm", "limit_mm_per_prompt"), ("sglang", "limit_mm_data_per_request")],
)
@pytest.mark.parametrize(
    "stored", [None, '{"image": 2, "video": 2, "audio": 1}', ["legacy"]]
)
async def test_replica_reload_persists_normalized_defaults_when_autostart_limits_are_not_a_dict(
    monkeypatch, tmp_path, backend, field, stored
):
    from ...model.llm.tests.test_runtime_settings import make_vision_model

    owner, workers, actors, uids = make_replicas()
    launch = {"model_uid": "test", "model_name": "vision", "replica": 2}
    if stored is not None:
        launch[field] = stored
    store = LaunchHistoryStore(str(tmp_path / "history.db"))
    store.upsert_autostart({"launch": launch}, "owner")
    owner._launch_history_store = store
    for actor in actors:
        actor._model = make_vision_model(monkeypatch, backend)
        actor._model._reload_config[field] = {"image": 2, "video": 2, "audio": 1}
    await owner.reload_model("test", {field: {"image": 8}})
    await owner._model_reload_tasks["test"]
    expected = {"image": 8, "video": 2, "audio": 1}
    assert (await owner.get_model_reload_status("test"))["status"] == "ready"
    assert store.list_autostart()[0]["launch"][field] == expected
    assert all(
        worker._model_uid_to_launch_args[uid][field] == expected
        for worker, uid in zip(workers, uids)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_status", [False, True])
async def test_late_rollback_after_scale_out_does_not_replace_model_autostart(
    lose_status,
):
    owner, _, actors, uids = make_replicas()
    owner._iter_active_replica_model_uids = lambda model_uid: iter(uids[:1])
    job = await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    owner._iter_active_replica_model_uids = lambda model_uid: iter(uids)
    actors[1]._model._reload_config["max_num_seqs"] = 32
    if lose_status:
        owner._model_reload_status.clear()
    observed = {
        "operation_id": job["operation_id"],
        "status": "error",
        "restored": True,
        "error": "candidate exited",
    }
    actors[0]._reload_status = observed
    await owner.restore_model_reload_config(uids[0], {"max_num_seqs": 16}, observed)
    owner._launch_history_store.update_autostart_launch_config.assert_called_once_with(
        "test", {"max_num_seqs": 32}
    )
    assert actors[1]._model._reload_config["max_num_seqs"] == 32


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [0, 1])
async def test_late_rollback_after_scale_down_updates_remaining_model_autostart(
    remaining,
):
    owner, _, actors, uids = make_replicas()
    job = await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    original_uids = uids.copy()
    uids[:] = [uids[remaining]]
    observed = {
        "operation_id": job["operation_id"],
        "status": "error",
        "restored": True,
        "error": "candidate exited",
    }
    actors[remaining]._reload_status = observed
    await owner.restore_model_reload_config(uids[0], {"max_num_seqs": 16}, observed)
    owner._launch_history_store.update_autostart_launch_config.assert_called_with(
        "test", {"max_num_seqs": 16}
    )
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["partial"]
    assert status["completed_replicas"] == 1
    assert [row["replica_uid"] for row in status["replicas"]] == original_uids
    assert status["replicas"][remaining]["status"] == "error"
    assert status["replicas"][1 - remaining]["status"] == "ready"


@pytest.mark.asyncio
async def test_generation_commit_preserves_operation_order_for_reconstruction(
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from ...model.llm.reasoning_parser import ReasoningParser

    owner, _, actors, uids = make_replicas()
    actors[1]._model.reasoning_parser = ReasoningParser(False, "<think>", "</think>")
    monkeypatch.setattr("xinference.core.model.time.time", lambda: 10)
    await actors[1].reload({"reasoning_content": True}, 1, "older-parser")
    monkeypatch.setattr("xinference.core.model_generation.time.time", lambda: 20)
    anchor = actors[0]
    anchor._start_generation_retirement = MagicMock()
    anchor._serving_generation = SimpleNamespace(uid="previous")
    candidate = SimpleNamespace(uid="candidate", generation_ready=AsyncMock())
    await anchor.begin_generation_reload("newer-engine")
    monkeypatch.setattr("xinference.core.model_generation.time.time", lambda: 30)
    await anchor.commit_model_generation(candidate, "newer-engine", True, "cache")
    assert anchor.get_reload_status()["started_at"] == 20
    anchor._reload_status.update(kv_cache_reused_blocks=7, kv_cache_ranks=2)
    # The peer has not received the new rollout yet when the Supervisor is lost.
    status = await owner.get_model_reload_status("test")
    assert status["operation_id"] == "newer-engine"
    assert status["status"] == "error" and status["outcome_unknown"]
    assert [row["replica_uid"] for row in status["replicas"]] == uids[:1]
    assert "kv_cache_reused_blocks" not in status and "kv_cache_ranks" not in status
    assert status["replicas"][0]["kv_cache_reused_blocks"] == 7
    assert status["replicas"][0]["kv_cache_ranks"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("after_commit", [False, True])
async def test_placement_change_preserves_committed_rows_and_skips_untouched_replicas(
    after_commit,
):
    owner, workers, actors, uids = make_replicas()
    first_uid = uids[0]
    if after_commit:
        replace = workers[0]._replace_model_generation

        async def move_after_replace(*args, **kwargs):
            result = await replace(*args, **kwargs)
            uids.pop(0)
            return result

        workers[0]._replace_model_generation = move_after_replace
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    if not after_commit:
        uids.pop(0)
    await task
    if not after_commit:
        for worker in workers:
            worker.preflight_model_reload.assert_not_awaited()
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and "placement changed" in status["error"]
    assert [row["status"] for row in status["replicas"]] == [
        "ready" if after_commit else "skipped",
        "skipped",
    ]
    assert status["completed_replicas"] == int(after_commit)
    assert status["partial"] is after_commit
    assert workers[0]._model_uid_to_launch_args[first_uid]["max_num_seqs"] == (
        32 if after_commit else 16
    )
    assert actors[1]._model.stops == 0
    owner._launch_history_store.update_autostart_launch_config.assert_not_called()


@pytest.mark.asyncio
async def test_one_late_rollback_does_not_overwrite_other_replicas_or_desired_config():
    owner, _, actors, uids = make_replicas()
    job = await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    observed = {
        "operation_id": job["operation_id"],
        "status": "error",
        "stage": "error",
        "restored": True,
        "error": "candidate exited",
    }
    actors[0]._reload_status = observed
    await owner.restore_model_reload_config(uids[0], {"max_num_seqs": 16}, observed)
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["partial"]
    assert status["replicas"][1]["status"] == "ready"
    owner._launch_history_store.update_autostart_launch_config.assert_called_once_with(
        "test", {"max_num_seqs": 32}
    )


@pytest.mark.asyncio
async def test_ready_actors_do_not_prove_modelwide_commit_after_supervisor_cache_loss():
    owner, _, actors, _ = make_replicas()
    job = await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    for actor in actors:
        actor._reload_status = {
            "operation_id": job["operation_id"],
            "status": "ready",
            "stage": "ready",
            "weights_reused": True,
        }
    owner._model_reload_status.clear()
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["outcome_unknown"]
    assert not status["weights_reused"]
    assert not status["partial"]
    assert status["completed_replicas"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other_status", [{}, {"operation_id": "older", "started_at": 1, "status": "ready"}]
)
async def test_reconstructed_status_excludes_new_or_recreated_non_participants(
    other_status,
):
    owner, _, actors, uids = make_replicas()
    actors[0]._reload_status = {
        "operation_id": "latest",
        "started_at": 2,
        "status": "ready",
        "weights_reused": True,
    }
    actors[1]._reload_status = other_status
    for _ in range(2):
        status = await owner.get_model_reload_status("test")
        assert status["status"] == "error" and status["outcome_unknown"]
        assert not status["partial"]
        assert status["completed_replicas"] == status["replica_count"] == 1
        assert [row["replica_uid"] for row in status["replicas"]] == uids[:1]


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [1, 2])
@pytest.mark.parametrize(
    "previous", [{}, {"operation_id": "older", "started_at": 1, "status": "ready"}]
)
async def test_supervisor_loss_before_an_admitted_target_runs_never_reports_success(
    registered, previous
):
    owner, workers, actors, uids = make_replicas()
    actors[1]._reload_status = previous
    entered = asyncio.Event()
    replace = workers[0]._replace_model_generation

    async def commit_with_operation(
        uid, patch, python_executable, operation_id, drain_timeout
    ):
        result = await replace(
            uid, patch, python_executable, operation_id, drain_timeout
        )
        actors[0]._reload_status["operation_id"] = operation_id
        return result

    async def undispatched(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    workers[0]._replace_model_generation = commit_with_operation
    workers[1].reload_model = AsyncMock(side_effect=undispatched)
    operation = await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        recovered, _, _, _ = make_replicas()
        recovered._model_uid_to_replica_info = owner._model_uid_to_replica_info
        recovered._replica_model_uid_to_worker = owner._replica_model_uid_to_worker
        recovered._iter_active_replica_model_uids = lambda model_uid: iter(
            uids[:registered]
        )
        for _ in range(2):
            status = await recovered.get_model_reload_status("test")
            assert status["operation_id"] == operation["operation_id"]
            assert status["status"] == "error" and status["outcome_unknown"]
            assert not status["partial"] and not status["weights_reused"]
            assert [row["replica_uid"] for row in status["replicas"]] == uids[:1]
            assert status["replicas"][0]["status"] == "ready"
        assert [actor._model._reload_config["max_num_seqs"] for actor in actors] == [
            32,
            16,
        ]
        assert all(actor._model_state == "ready" for actor in actors)
        owner._launch_history_store.update_autostart_launch_config.assert_not_called()
        workers[1].reload_model.assert_awaited_once()
        assert actors[1]._model.stops == 0
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_recovered_inflight_actor_finishes_without_claiming_modelwide_success():
    owner, _, actors, _ = make_replicas()
    actors[0]._reload_status = {
        "operation_id": "interrupted",
        "started_at": 1,
        "status": "reloading",
        "stage": "loading",
    }
    assert (await owner.get_model_reload_status("test"))["status"] == "reloading"
    actors[0]._reload_status.update(status="ready", stage="ready", weights_reused=True)
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["outcome_unknown"]
    assert not status["weights_reused"]


@pytest.mark.asyncio
async def test_reconstructed_idle_status_does_not_invent_an_operation():
    owner, _, _, _ = make_replicas()
    assert await owner.get_model_reload_status("test") == {"status": "idle"}


@pytest.mark.asyncio
async def test_recovered_member_restoration_does_not_prove_modelwide_restoration():
    owner, _, actors, _ = make_replicas()
    actors[0]._reload_status = {
        "operation_id": "interrupted",
        "status": "error",
        "restored": True,
        "error": "candidate failed",
    }
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["outcome_unknown"]
    assert status["replicas"][0]["restored"]
    assert not status["restored"]


@pytest.mark.asyncio
async def test_failed_rollout_after_supervisor_cache_loss_reports_partial_error():
    owner, _, actors, _ = make_replicas()
    actors[0]._reload_status = {
        "operation_id": "interrupted",
        "started_at": 1,
        "status": "ready",
        "stage": "ready",
        "weights_reused": True,
    }
    actors[1]._reload_status = {
        "operation_id": "interrupted",
        "started_at": 1,
        "status": "error",
        "stage": "error",
        "restored": True,
        "error": "Reload interrupted",
    }
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["partial"]
    assert status["completed_replicas"] == 1
    assert "interrupted" in status["error"].lower()


@pytest.mark.asyncio
async def test_autostart_failure_does_not_misreport_a_committed_replica_as_failed():
    owner, _, _, _ = make_replicas()
    owner._launch_history_store.update_autostart_launch_config.side_effect = (
        RuntimeError("database unavailable")
    )
    await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and "database unavailable" in status["error"]
    assert status["completed_replicas"] == 2
    assert all(row["status"] == "ready" for row in status["replicas"])


@pytest.mark.asyncio
@pytest.mark.parametrize("in_preflight", [False, True])
async def test_force_termination_cancels_rollout_before_later_replicas_start(
    in_preflight,
):
    owner, workers, _, _ = make_replicas()
    entered = asyncio.Event()

    async def blocked(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    if in_preflight:
        workers[0].preflight_model_reload = blocked
        workers[0]._replace_model_generation = AsyncMock()
    else:
        workers[0]._replace_model_generation = blocked
    workers[1]._replace_model_generation = AsyncMock(return_value=True)
    owner._terminate_model = AsyncMock()
    await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    await entered.wait()
    await asyncio.wait_for(owner.terminate_model("test"), 1)
    with pytest.raises(asyncio.CancelledError):
        await task
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "cancelled"
    assert [member["status"] for member in status["replicas"]] == [
        "cancelled",
        "cancelled",
    ]
    workers[1]._replace_model_generation.assert_not_called()
    if in_preflight:
        workers[0]._replace_model_generation.assert_not_called()
    owner._terminate_model.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_preflight_rejects_an_existing_reload_without_resetting_status():
    _, workers, actors, uids = make_replicas()
    workers[0]._model_reload_active = {uids[0]}
    actors[0]._reload_status = {"operation_id": "active", "status": "reloading"}
    from ..exceptions import ModelReloadInProgress

    with pytest.raises(ModelReloadInProgress, match="reload in progress"):
        await workers[0].validate_model_reload(uids[0], {"max_num_seqs": 32})
    del workers[0].preflight_model_reload
    with pytest.raises(ModelReloadInProgress, match="reload in progress"):
        await workers[0].preflight_model_reload(uids[0], "/new/python")
    assert actors[0]._reload_status["operation_id"] == "active"


@pytest.mark.asyncio
async def test_late_failure_stops_remaining_members_and_waits_for_current_member():
    owner, workers, actors, uids = make_replicas(3)
    entered, release = asyncio.Event(), asyncio.Event()
    replace = workers[1]._replace_model_generation

    async def gated(*args, **kwargs):
        entered.set()
        await release.wait()
        return await replace(*args, **kwargs)

    workers[1]._replace_model_generation = gated
    job = await owner.reload_model("test", {"max_num_seqs": 32})
    task = owner._model_reload_tasks["test"]
    await entered.wait()
    observed = {
        "operation_id": job["operation_id"],
        "status": "error",
        "stage": "error",
        "restored": True,
        "error": "candidate exited",
    }
    actors[0]._reload_status = observed
    await owner.restore_model_reload_config(uids[0], {"max_num_seqs": 16}, observed)
    assert (await owner.get_model_reload_status("test"))["status"] == "reloading"
    release.set()
    await task
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["partial"]
    assert [member["status"] for member in status["replicas"]] == [
        "error",
        "ready",
        "skipped",
    ]
    assert actors[2]._model.stops == 0
    owner._launch_history_store.update_autostart_launch_config.assert_not_called()


@pytest.mark.asyncio
async def test_parser_reload_keeps_operation_identity_on_each_replica():
    from ...model.llm.reasoning_parser import ReasoningParser

    owner, _, actors, _ = make_replicas()
    for actor in actors:
        actor._model.reasoning_parser = ReasoningParser(False, "<think>", "</think>")
    job = await owner.reload_model("test", {"reasoning_content": True})
    await owner._model_reload_tasks["test"]
    assert all(
        actor._reload_status["operation_id"] == job["operation_id"] for actor in actors
    )
    owner._model_reload_status.clear()
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "error" and status["outcome_unknown"]
    assert status["completed_replicas"] == 2
    assert not status["weights_reused"]


@pytest.mark.asyncio
async def test_kv_counts_survive_replica_recovery_before_first_poll():
    owner, workers, actors, uids = make_replicas()

    async def commit(uid, patch, python_executable, operation_id, drain_timeout):
        index = uids.index(uid)
        actors[index]._reload_status = dict(
            operation_id=operation_id,
            status="ready",
            kv_cache_reused_blocks=7 + index,
            kv_cache_ranks=2,
        )
        return True

    for worker in workers:
        worker._replace_model_generation = commit
    await owner.reload_model("test", {"max_num_seqs": 32})
    await owner._model_reload_tasks["test"]
    # Fresh replicas have no actor-local record of the completed operation.
    for actor in actors:
        actor._reload_status = {}
    status = await owner.get_model_reload_status("test")
    assert status["status"] == "ready" and status["weights_reused"]
    assert [r["kv_cache_reused_blocks"] for r in status["replicas"]] == [7, 8]
    assert status["kv_cache_reused_blocks"] == 15
    assert status["kv_cache_ranks"] == 4


def test_handoff_progress_aggregates_only_complete_sets():
    from ..model_reload import _update_progress

    first = dict(status="ready", kv_cache_reused_blocks=7, kv_cache_ranks=2)
    second = dict(status="reloading")
    status = dict(status="reloading", replicas=[first, second])
    _update_progress(status, active=True)
    assert "kv_cache_reused_blocks" not in status
    second.update(status="ready", kv_cache_reused_blocks=5, kv_cache_ranks=4)
    _update_progress(status)
    assert status["kv_cache_reused_blocks"] == 12
    assert status["kv_cache_ranks"] == 6
