# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Real actor transport verifies that iterators remain on their admitting engine."""

import asyncio
import subprocess
import sys
import uuid
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import xoscar as xo

from ...api.restful_api import _release_model_stream
from ..model import ModelActor, ModelGenerationActor, request_limit
from ..model_generation import (
    ModelGenerationMixin,
    _KVRequest,
    replace_model_generation,
)
from ..utils import CancelMixin


class ServingGeneration(ModelGenerationMixin, xo.StatelessActor):
    def __init__(self, name, healthy=True):
        super().__init__()
        self.name = name
        self.healthy = healthy
        self._serve_count = 0
        self._request_limits = 2
        self._metrics_labels = {}
        self._replica_model_uid = "model-rep0"
        self.stopped = False
        self._reload_status = {}
        self._last_request_id = None
        self._model = SimpleNamespace(
            _stop_engine=self.stop_engine,
            _weight_cache=SimpleNamespace(directory="cache", client_config=lambda: {}),
        )

    async def get_last_request_id(self):
        return self._last_request_id

    async def hold_next_chat(self):
        self.admission_entered = asyncio.Event()
        self.admission_gate = asyncio.Event()

    async def wait_for_pending_chat(self):
        await self.admission_entered.wait()

    def release_pending_chat(self):
        self.admission_gate.set()

    async def __on_receive__(self, message):
        if message[0] == "chat" and hasattr(self, "admission_gate"):
            self.admission_entered.set()
            await self.admission_gate.wait()
        return await super().__on_receive__(message)

    def _require_ready(self):
        if not self.healthy:
            raise ValueError("Candidate failed health check")

    def _get_weight_cached_model(self):
        return self._model

    def stop_engine(self):
        self.stopped = True

    def model_uid(self):
        return self.name

    async def record_metrics(self, *args):
        pass

    decrease_serve_count = ModelActor.decrease_serve_count

    def get_reload_status(self):
        return {**self._reload_status, "engine_stopped": self.stopped}

    async def _get_worker_ref(self):
        return SimpleNamespace(retire_model_generation_pool=AsyncMock())

    @request_limit
    @xo.generator
    async def chat(self, stream=False, request_id=None):
        self._last_request_id = request_id
        if self.stopped:
            raise RuntimeError("Engine is stopped")
        if not stream:
            return self.name

        async def chunks():
            for index in range(10):
                if self.stopped:
                    raise RuntimeError("Engine is stopped")
                await asyncio.sleep(0.01)
                yield f"{self.name}:{index}"

        return chunks()


GAUGES = {}


class GaugeGeneration(ServingGeneration):
    """Run the real scheduler exporter with synthetic engine samples."""

    def __init__(self, name, waiting, private):
        super().__init__(name)
        self.sample = {
            "engine_index": 0,
            "generation": 1,
            "fresh": True,
            "waiting": waiting,
            "skipped_waiting": 0,
            "running": 1,
            "kv_cache_usage": 0.1,
        }
        self._model.scheduler_metrics = lambda: [dict(self.sample)]
        self._model_state = "ready"
        self._metrics_labels = {"model": "model-rep0"}
        self._publishes_scheduler_metrics = (
            ModelGenerationActor._publishes_scheduler_metrics
            if private
            else ModelActor._publishes_scheduler_metrics
        )
        self.write_gate = None

    # Exercise the local exporter and cleanup even after this actor forwards
    # inference requests.
    _LOCAL_TEST_METHODS = {
        "hold_writes",
        "wait_for_held_write",
        "release_writes",
        "set_sample",
        "export_once",
        "stop_metrics",
    }

    async def __on_receive__(self, message):
        if message[0] in self._LOCAL_TEST_METHODS:
            return await xo.StatelessActor.__on_receive__(self, message)
        return await super().__on_receive__(message)

    __post_create__ = ModelActor.__post_create__

    async def __pre_destroy__(self):
        await self._stop_scheduler_metrics()

    async def _handle_pending_requests(self):
        pass

    async def _get_worker_ref(self):
        worker = await super()._get_worker_ref()
        worker.record_vllm_scheduler_gauges = self.record_vllm_scheduler_gauges
        return worker

    async def record_vllm_scheduler_gauges(self, uid, address, pid, labels, values):
        GAUGES[WAITING_GAUGE, labels["engine_index"]] = values["waiting"]
        if self.write_gate is not None:
            self.write_entered.set()
            await self.write_gate.wait()

    def hold_writes(self):
        self.write_entered = asyncio.Event()
        self.write_gate = asyncio.Event()

    async def wait_for_held_write(self):
        await self.write_entered.wait()

    def release_writes(self):
        self.write_gate.set()
        self.write_gate = None

    def set_sample(self, **values):
        self.sample.update(values)

    async def export_once(self):
        await self._export_scheduler_metrics()

    async def stop_metrics(self):
        await self._stop_scheduler_metrics()

    _report_scheduler_metrics = ModelActor._report_scheduler_metrics
    get_scheduler_metrics = ModelActor.get_scheduler_metrics
    _export_scheduler_metrics = ModelActor._export_scheduler_metrics
    _set_scheduler_gauges = ModelActor._set_scheduler_gauges
    _stop_scheduler_metrics = ModelActor._stop_scheduler_metrics


async def _create_gauge_generation(stack, name, waiting, *, private=False):
    pool = await stack.enter_async_context(
        await xo.create_actor_pool("127.0.0.1", n_process=0)
    )
    return await xo.create_actor(
        GaugeGeneration, name, waiting, private, uid=name, address=pool.external_address
    )


async def _wait_for_retirement(anchor):
    await asyncio.wait_for(
        anchor.wait_for_generation_retirement(anchor.address, anchor.uid), 3
    )


WAITING_GAUGE = "vllm_num_requests_waiting"


@pytest.mark.asyncio
async def test_public_actor_exports_the_serving_generations_gauges():
    GAUGES.clear()
    async with AsyncExitStack() as stack:
        anchor = await _create_gauge_generation(stack, "anchor", 7)
        target = await _create_gauge_generation(stack, "target", 5, private=True)
        await anchor.export_once()
        assert GAUGES[WAITING_GAUGE, "0"] == 7
        await target.export_once()
        assert GAUGES[WAITING_GAUGE, "0"] == 7

        await anchor.commit_model_generation(target, "upgrade", True, "cache")
        await _wait_for_retirement(anchor)
        await anchor.set_sample(fresh=False, waiting=0, running=0)
        await anchor.export_once()
        assert GAUGES[WAITING_GAUGE, "0"] == 5

        # A private actor has no series to clear when it stops.
        await target.stop_metrics()
        assert GAUGES[WAITING_GAUGE, "0"] == 5
        await anchor.stop_metrics()
        assert GAUGES[WAITING_GAUGE, "0"] == 0


@pytest.mark.asyncio
async def test_stalled_metrics_write_does_not_block_cutover_or_retirement():
    GAUGES.clear()
    async with AsyncExitStack() as stack:
        anchor = await _create_gauge_generation(stack, "anchor", 7)
        old = await _create_gauge_generation(stack, "old", 6, private=True)
        new = await _create_gauge_generation(stack, "new", 5, private=True)
        for operation, target in (("first", old), ("second", new)):
            await anchor.hold_writes()
            export = asyncio.create_task(anchor.export_once())
            try:
                await asyncio.wait_for(anchor.wait_for_held_write(), 3)
                await asyncio.wait_for(
                    anchor.commit_model_generation(target, operation, True, "cache"), 3
                )
                await _wait_for_retirement(anchor)
                assert not export.done()
            finally:
                await anchor.release_writes()
                await asyncio.wait_for(export, 3)
            await anchor.export_once()

        await old.export_once()
        await old.stop_metrics()
        assert GAUGES[WAITING_GAUGE, "0"] == 5
        await anchor.stop_metrics()


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement_index", [0, 1])
async def test_rollback_clears_gauges_left_by_a_dead_generation(replacement_index):
    GAUGES.clear()
    async with AsyncExitStack() as stack:
        anchor = await _create_gauge_generation(stack, "anchor", 7)
        target = await _create_gauge_generation(stack, "target", 5, private=True)
        stream = await anchor.chat(stream=True)
        assert await stream.__anext__() == "anchor:0"
        try:
            await anchor.export_once()
            await anchor.commit_model_generation(target, "upgrade", True, "cache")
            await target.set_sample(engine_index=replacement_index)
            await anchor.export_once()
            index = str(replacement_index)
            assert GAUGES[WAITING_GAUGE, index] == 5

            await xo.destroy_actor(target)
            assert (
                await anchor.handle_generation_pool_exit(target.address) == "restored"
            )
            await _wait_for_retirement(anchor)
            # A busy restored engine with a stale sample must not keep the
            # dead replacement's value, even for a shared engine index.
            await anchor.set_sample(fresh=False)
            await anchor.export_once()
            assert GAUGES[WAITING_GAUGE, index] == 0
        finally:
            await _release_model_stream(anchor, stream)
            await stream.destroy()
            stream._gc_destroy = False
            await anchor.stop_metrics()


@pytest.mark.asyncio
async def test_another_replacement_waits_for_previous_generation_to_finish():
    actor = ServingGeneration("current")
    actor._retiring_generations = [None]

    async def retire():
        await asyncio.sleep(0.02)
        actor._retiring_generations.clear()

    actor._generation_retirement_tasks = {asyncio.create_task(retire())}
    preparing = asyncio.create_task(actor.begin_generation_reload("another-upgrade"))
    await asyncio.sleep(0)
    assert actor._reload_status["stage"] == "draining" and not preparing.done()
    assert not actor.stopped
    await preparing
    assert actor._reload_status["stage"] == "loading"


@pytest.mark.asyncio
async def test_cancelling_next_upgrade_does_not_cancel_previous_retirement():
    actor = ServingGeneration("current")
    actor._retiring_generations = [None]
    release = asyncio.Event()
    retiring = asyncio.create_task(release.wait())
    actor._generation_retirement_tasks = {retiring}
    preparing = asyncio.create_task(actor.begin_generation_reload("cancelled"))
    await asyncio.sleep(0)
    preparing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await preparing
    assert not retiring.cancelled() and not actor.stopped
    assert actor._reload_status["restored"]
    release.set()
    await retiring


def test_prepared_environment_is_isolated_on_upgrade_and_recovery():
    from ..utils import build_subpool_envs_for_python

    original = {
        "PYTHONPATH": "/old/source",
        "PYTHONHOME": "/old",
        "CUDA_VISIBLE_DEVICES": "1",
        "PATH": "/usr/bin",
    }
    env = build_subpool_envs_for_python(original, "/new/bin/python")
    assert env["PYTHONPATH"] == env["PYTHONHOME"] == env["VIRTUAL_ENV"] == ""
    assert env["PATH"] == "/new/bin:/usr/bin"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert original["PYTHONPATH"] == "/old/source"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="PYTHONSAFEPATH requires 3.11")
@pytest.mark.parametrize("args", [["-c", "import json"], ["-m", "json.tool", "--help"]])
def test_prepared_python_ignores_worker_checkout(tmp_path, args):
    import os

    from ..utils import build_subpool_envs_for_python

    # Model environment probes use -c and Xoscar starts a subpool with -m.
    (tmp_path / "json.py").write_text("raise RuntimeError('loaded worker checkout')")
    parent = dict(os.environ, PYTHONPATH=str(tmp_path), PYTHONSAFEPATH="")
    env = build_subpool_envs_for_python(parent, sys.executable)
    subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, check=True)


@pytest.mark.asyncio
async def test_abort_reaches_new_generation_while_old_stream_is_still_serving():
    from ..model import ModelActor
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._replica_model_uid = "test-replica"
    actor._serve_count = 1
    actor._running_tasks = {}
    actor._cancel_running_task = MagicMock()
    actor._model.abort_request = AsyncMock(return_value="NO_OP")
    actor._serving_generation = SimpleNamespace(
        abort_request=AsyncMock(return_value="DONE")
    )
    assert await ModelActor.abort_request(actor, "new-request") == "DONE"


@pytest.mark.asyncio
async def test_retirement_removes_only_private_generation_pool():
    from .test_model_reload import make_actor, make_pipeline

    _, worker = make_pipeline(make_actor())
    worker._model_uid_to_addr = {"test-replica": "public"}
    worker._model_uid_to_subpool_addresses = {"test-replica": {"public", "retired"}}
    worker._main_pool = SimpleNamespace(remove_sub_pool=AsyncMock())
    await worker.retire_model_generation_pool("test-replica", "retired")
    worker._main_pool.remove_sub_pool.assert_awaited_once_with("retired", force=True)
    assert worker._model_uid_to_subpool_addresses["test-replica"] == {"public"}
    with pytest.raises(ValueError, match="public model"):
        await worker.retire_model_generation_pool("test-replica", "public")


@pytest.mark.asyncio
@pytest.mark.parametrize("check_only", [False, True])
async def test_retirement_wait_rejects_forwarding_from_an_older_anchor(
    monkeypatch, check_only
):
    from .. import model_generation

    monkeypatch.setattr(
        model_generation,
        "LOCAL_METHODS",
        model_generation.LOCAL_METHODS - {"wait_for_generation_retirement"},
    )
    anchor = ServingGeneration("old")
    anchor.address, anchor.uid = "old-pool", b"model"
    target = ServingGeneration("new")
    target.address, target.uid = "new-pool", b"model"
    anchor._serving_generation = target
    anchor._retiring_generations = [None]

    with pytest.raises(RuntimeError, match="original model actor"):
        await anchor.__on_receive__(
            (
                "wait_for_generation_retirement",
                0,
                (anchor.address, anchor.uid),
                {"check_only": True} if check_only else {},
            )
        )
    assert anchor._retiring_generations == [None]


@pytest.mark.asyncio
async def test_retirement_support_check_leaves_pending_requests_and_cleanup_running():
    actor = ServingGeneration("current")
    actor.address, actor.uid = "anchor", b"model"
    actor._retiring_generations = [None]
    actor._serve_count = 1
    release = asyncio.Event()
    retiring = asyncio.create_task(release.wait())
    actor._generation_retirement_tasks = {retiring}
    try:
        await actor.wait_for_generation_retirement(
            actor.address, actor.uid, check_only=True
        )
        assert not retiring.done() and actor._serve_count == 1
        assert not actor.stopped and actor._retiring_generations == [None]
    finally:
        release.set()
        await retiring


@pytest.mark.asyncio
async def test_cutover_keeps_stream_on_old_generation_and_new_calls_on_ready_generation():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0):
        # Use separate actor addresses, as production generations do.
        async with await xo.create_actor_pool("127.0.0.1", n_process=0) as target_pool:
            async with await xo.create_actor_pool(
                "127.0.0.1", n_process=0
            ) as source_pool:
                source = await xo.create_actor(
                    ServingGeneration,
                    "old",
                    uid="model",
                    address=source_pool.external_address,
                )
                target = await xo.create_actor(
                    ServingGeneration,
                    "new",
                    uid="model",
                    address=target_pool.external_address,
                )
                stream = await source.chat(stream=True)
                first = await stream.__anext__()
                assert first == "old:0"
                await source.commit_model_generation(target, "upgrade", True, "cache")
                # A retry must not retire the active target.
                await source.commit_model_generation(target, "upgrade", True, "cache")
                retirement = asyncio.create_task(
                    source.wait_for_generation_retirement(source.address, source.uid)
                )
                assert await source.chat() == "new"
                assert await source.generation_serve_count() == 1
                new_stream = await source.chat(stream=True)
                assert len([chunk async for chunk in new_stream]) == 10
                await _release_model_stream(source, new_stream)
                await new_stream.destroy()
                new_stream._gc_destroy = False
                assert await target.generation_serve_count() == 0
                assert await source.generation_serve_count() == 1
                assert not retirement.done()
                assert not await source.wait_for_generation_retirement(
                    source.address, source.uid, check_only=True
                )
                assert not (await source.get_reload_status())["engine_stopped"]
                with pytest.raises(asyncio.TimeoutError):
                    await source.begin_generation_reload("waiting", 0.01)
                assert [chunk async for chunk in stream] == [
                    f"old:{i}" for i in range(1, 10)
                ]
                await _release_model_stream(source, stream)
                await stream.destroy()
                stream._gc_destroy = False
                await asyncio.wait_for(retirement, 1)
                assert await source.wait_for_generation_retirement(
                    source.address, source.uid, check_only=True
                )
                assert (await source.get_reload_status())["engine_stopped"]
                assert await source.chat() == "new"
                await source.begin_generation_reload("second-upgrade", 1)
                third = await xo.create_actor(
                    ServingGeneration,
                    "third",
                    uid="third",
                    address=target_pool.external_address,
                )
                await source.commit_model_generation(
                    third, "second-upgrade", True, "cache"
                )
                await asyncio.sleep(0.1)
                assert (await target.get_reload_status())["engine_stopped"]
                assert await source.chat() == "third"
                assert (await source.get_reload_status())["status"] == "ready"


@pytest.mark.asyncio
async def test_unhealthy_candidate_does_not_change_route():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        source = await xo.create_actor(
            ServingGeneration, "old", uid="old", address=pool.external_address
        )
        candidate = await xo.create_actor(
            ServingGeneration, "bad", False, uid="bad", address=pool.external_address
        )
        with pytest.raises(ValueError, match="health"):
            await source.commit_model_generation(candidate, "upgrade", True, "cache")
        assert await source.chat() == "old"


@pytest.mark.asyncio
async def test_candidate_exit_preserves_old_stream_and_cancels_its_retirement():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as source_pool:
        async with await xo.create_actor_pool("127.0.0.1", n_process=0) as target_pool:
            source = await xo.create_actor(
                ServingGeneration,
                "old",
                uid="old",
                address=source_pool.external_address,
            )
            target = await xo.create_actor(
                ServingGeneration,
                "new",
                uid="new",
                address=target_pool.external_address,
            )
            stream = await source.chat(stream=True)
            assert await stream.__anext__() == "old:0"
            await source.commit_model_generation(target, "upgrade", True, "cache")
            await xo.destroy_actor(target)
            assert (
                await source.handle_generation_pool_exit(target.address) == "restored"
            )
            assert await source.chat() == "old"
            assert len([chunk async for chunk in stream]) == 9
            await _release_model_stream(source, stream)
            await asyncio.sleep(0.1)
            # Finishing the old stream must not run the cancelled retirement
            # and stop the engine that now serves all requests again.
            assert await source.chat() == "old"
            assert (await source.get_reload_status())["restored"]
            await source.close_model_generations()


@pytest.mark.asyncio
async def test_new_cache_receives_engine_config_without_wrapper_options(
    monkeypatch, tmp_path
):
    from ...model.llm import weight_cache

    cache = SimpleNamespace(
        directory=tmp_path,
        start=MagicMock(),
        stop=MagicMock(),
        export=lambda: {"directory": str(tmp_path)},
    )
    constructor = MagicMock(return_value=cache)
    monkeypatch.setattr(weight_cache, "WeightCacheDaemon", constructor)
    actor = ServingGeneration("old")
    snapshot = {
        "engine": "sglang",
        "model_path": "/models/test",
        "cache": {"config": {"tp_size": 1, "max_running_requests": 4}},
        "config": {"enable_thinking": False, "max_running_requests": 8},
    }
    await actor.create_generation_cache(snapshot, "/new/python", {})
    assert constructor.call_args.args[2] == {"tp_size": 1, "max_running_requests": 8}


@pytest.mark.asyncio
async def test_in_place_parser_reload_queues_new_requests_instead_of_rejecting():
    from ..model import request_limit
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._serve_count = 1
    actor._request_limits = float("inf")
    actor._metrics_labels = {}
    actor.record_metrics = AsyncMock()
    task = asyncio.create_task(actor.reload({"max_num_seqs": 32}, 2))
    for _ in range(100):
        if actor._model_state == "reloading":
            break
        await asyncio.sleep(0.01)
    called = False

    @request_limit
    async def serve(self):
        nonlocal called
        called = True
        return "ok"

    queued = asyncio.create_task(serve(actor))
    await asyncio.sleep(0.02)
    assert not called and not queued.done()
    actor._serve_count = 0
    await task
    assert await queued == "ok"
    assert actor._serve_count == 0


def test_supports_execution_handle_while_reloading():
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._model_state = "reloading"
    assert actor.supports_execution_handle() is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reused,handoff,failure",
    [
        (reused, handoff, failure)
        for reused, handoff in [(False, False), (True, False), (True, True)]
        for failure in ["environment", "capacity", "load", "cancel", "ownership", None]
    ]
    + [(True, True, "fence")],
)
async def test_private_preparation_never_stops_public_engine(
    monkeypatch, failure, reused, handoff
):
    from .. import model_generation as module
    from ..worker import WorkerActor

    monkeypatch.setenv("INHERITED_TEST_VARIABLE", "inherited" * 1000)
    snapshot = {
        "generation_uid": b"source",
        "engine": "vllm" if handoff else "sglang",
        "engine_version": "0.31.0",
        "torch_version": "2.13.0",
        "python_executable": "/python",
        "runtime_env": {"VIRTUAL_ENV": "/model-env", "PYTHONPATH": "/model-env/site"},
        "env": {"CUDA_VISIBLE_DEVICES": "0"},
        "config": {},
        "cache": {"directory": "/cache"},
    }
    if handoff:
        snapshot.update(
            kv_source="old",
            kv_handoff_protocol=ModelGenerationMixin.kv_handoff_protocol,
        )
    status = {}

    async def commit(*args):
        if failure == "fence":
            status.update(operation_id="job", status="error", restored=False)
            raise RuntimeError("Source executor failed")
        status.update(operation_id="job", status="ready")

    rollbacks = []

    async def reclaim(operation, candidate=None):
        if candidate is not None:
            rollbacks.append((candidate, worker._main_pool.remove_sub_pool.await_count))

    anchor = SimpleNamespace(
        address="anchor",
        uid=b"model",
        wait_for_generation_retirement=AsyncMock(return_value=True),
        model_generation_protocol=AsyncMock(return_value=1),
        export_model_generation=AsyncMock(return_value=snapshot),
        begin_generation_reload=AsyncMock(),
        check_generation_capacity=AsyncMock(
            side_effect=(
                ValueError("Insufficient GPU memory") if failure == "capacity" else None
            )
        ),
        commit_model_generation=AsyncMock(side_effect=commit),
        replace_kv_generation=AsyncMock(side_effect=commit),
        kv_overlap_operation=AsyncMock(side_effect=reclaim),
        fail_generation_reload=AsyncMock(),
        get_reload_status=AsyncMock(side_effect=lambda: status),
        discard_generation_cache=AsyncMock(),
        create_generation_cache=AsyncMock(return_value={"directory": "/new-cache"}),
        stop=AsyncMock(),
    )
    worker = SimpleNamespace(
        address="worker",
        _supervisor_address="supervisor",
        _model_uid_to_model={"model": anchor},
        _model_uid_to_launch_args={"model": {}},
        _model_uid_to_subpool_addresses={},
        _append_sub_pool_protected=AsyncMock(return_value="candidate-pool"),
        _main_pool=SimpleNamespace(remove_sub_pool=AsyncMock(), sub_processes={}),
        _ensure_subpool_monitor=AsyncMock(),
    )

    worker._model_uid_to_launch_args["model"]["envs"] = {
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"
    }

    async def load():
        if failure == "load":
            raise RuntimeError("Candidate OOM")
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "ownership":
            worker._model_uid_to_model.clear()

    candidate = SimpleNamespace(
        load=AsyncMock(side_effect=load), wait_for_load=AsyncMock()
    )
    monkeypatch.setattr(
        module,
        "probe_environment",
        AsyncMock(
            side_effect=(
                ValueError("Missing environment") if failure == "environment" else None
            ),
            return_value={
                snapshot["engine"]: "0.31.0" if reused else "0.32.0",
                "torch": "2.13.0",
                "kv_handoff_protocol": ModelGenerationMixin.kv_handoff_protocol,
            },
        ),
    )
    monkeypatch.setattr(xo, "create_actor", AsyncMock(return_value=candidate))
    if failure:
        if failure == "capacity":
            # Legacy Supervisors omit the target patch and only probe the environment.
            await WorkerActor.preflight_model_reload(worker, "model", None)
            module.probe_environment.assert_awaited_once()
            anchor.wait_for_generation_retirement.assert_not_awaited()
            anchor.check_generation_capacity.assert_not_awaited()
        expected = (
            asyncio.CancelledError
            if failure == "cancel"
            else (RuntimeError, ValueError)
        )
        with pytest.raises(expected):
            await replace_model_generation(worker, "model", {}, operation_id="job")
        anchor.commit_model_generation.assert_not_called()
        anchor.fail_generation_reload.assert_awaited_once()
        assert anchor.fail_generation_reload.await_args.args[0] == "job"
        if failure not in {"environment", "capacity"}:
            worker._main_pool.remove_sub_pool.assert_awaited_once_with(
                "candidate-pool", force=True
            )
            if failure == "fence":
                assert not rollbacks
            elif handoff:
                assert rollbacks == [(snapshot["kv_target"], 1)]
            if not reused:
                anchor.discard_generation_cache.assert_awaited_once_with("/new-cache")
        else:
            worker._append_sub_pool_protected.assert_not_called()
    else:
        await module.preflight_model_generation(worker, "model", None, patch={})
        anchor.begin_generation_reload.assert_not_awaited()
        anchor.check_generation_capacity.assert_awaited_once_with({}, reused)
        anchor.check_generation_capacity.reset_mock()
        anchor.create_generation_cache.assert_not_awaited()
        anchor.kv_overlap_operation.assert_not_awaited()
        worker._append_sub_pool_protected.assert_not_awaited()
        assert (
            await replace_model_generation(worker, "model", {}, operation_id="job")
            is reused
        )
        assert module.probe_environment.await_count == 2
        assert anchor.export_model_generation.await_count == 2
        anchor.check_generation_capacity.assert_awaited_once_with({}, reused)
        worker._main_pool.remove_sub_pool.assert_not_called()
        anchor.fail_generation_reload.assert_not_called()
        # After a prior upgrade, the active model's interpreter can differ
        # from the Worker's even when this request omits python_executable.
        assert (
            module.probe_environment.call_args.args[2]["PYTHONPATH"]
            == "/model-env/site"
        )
        assert module.probe_environment.call_args.args[2]["VIRTUAL_ENV"] == "/model-env"
        overrides = worker._append_sub_pool_protected.call_args.kwargs["env"]
        assert "INHERITED_TEST_VARIABLE" not in overrides
        assert overrides["XINFERENCE_MODEL_UID"] == "model"
        assert overrides["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] == "1"
    anchor.stop.assert_not_called()


@pytest.mark.asyncio
async def test_unpublished_pool_cleanup_reaps_native_child_before_later_termination():
    import psutil

    from ..model_generation import _remove_unpublished_generation_pool

    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time; "
            "child = subprocess.Popen(sys.argv[1:]); "
            "print(child.pid, flush=True); time.sleep(60)",
            *command,
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    unrelated = subprocess.Popen(command)
    child = None
    try:
        child = psutil.Process(int(parent.stdout.readline()))
        pool = SimpleNamespace(sub_processes={"candidate": parent})

        async def remove(address, force):
            assert address == "candidate" and force
            assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
            parent.kill()
            parent.wait(timeout=5)
            pool.sub_processes.pop(address)

        pool.remove_sub_pool = remove
        worker = SimpleNamespace(
            _main_pool=pool,
            _model_uid_to_subpool_addresses={"model": {"candidate"}},
        )
        # Candidate cleanup wins the race: later Worker termination can no
        # longer find this parent in either pool-address registry.
        await _remove_unpublished_generation_pool(worker, "model", "candidate")
        assert not pool.sub_processes
        assert not worker._model_uid_to_subpool_addresses["model"]
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
        assert unrelated.poll() is None
    finally:
        if child is not None and child.is_running():
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=5)
        parent.stdout.close()
        unrelated.terminate()
        unrelated.wait(timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pool_error", [KeyError("already removed"), RuntimeError("remove failed")]
)
async def test_failed_candidate_cache_cleanup_survives_pool_and_status_errors(
    monkeypatch, pool_error
):
    from .. import model_generation as module

    anchor = SimpleNamespace(
        model_generation_protocol=AsyncMock(return_value=1),
        export_model_generation=AsyncMock(
            return_value={
                "generation_uid": b"source",
                "engine": "sglang",
                "engine_version": "old",
                "torch_version": "old",
                "python_executable": "/python",
                "env": {},
                "config": {},
                "cache": {},
            }
        ),
        begin_generation_reload=AsyncMock(),
        check_generation_capacity=AsyncMock(),
        create_generation_cache=AsyncMock(return_value={"directory": "/new-cache"}),
        get_reload_status=AsyncMock(return_value={}),
        fail_generation_reload=AsyncMock(),
        discard_generation_cache=AsyncMock(),
    )
    worker = SimpleNamespace(
        address="worker",
        _supervisor_address="supervisor",
        _model_uid_to_model={"model": anchor},
        _model_uid_to_launch_args={"model": {}},
        _model_uid_to_subpool_addresses={},
        _append_sub_pool_protected=AsyncMock(return_value="candidate"),
        _main_pool=SimpleNamespace(
            remove_sub_pool=AsyncMock(side_effect=pool_error), sub_processes={}
        ),
    )

    async def load():
        anchor.get_reload_status.side_effect = ConnectionError("anchor unreachable")
        raise RuntimeError("original load error")

    monkeypatch.setattr(
        module,
        "probe_environment",
        AsyncMock(return_value={"sglang": "new", "torch": "new"}),
    )
    monkeypatch.setattr(
        xo, "create_actor", AsyncMock(return_value=SimpleNamespace(load=load))
    )
    with pytest.raises(RuntimeError, match="original load error"):
        await replace_model_generation(worker, "model", {}, operation_id="job")
    anchor.discard_generation_cache.assert_awaited_once_with("/new-cache")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["engine", "cache"])
async def test_failed_retirement_retries_and_releases_only_unused_cache(failure):
    actor = ServingGeneration("current")
    actor.address, actor.uid = "anchor", b"model"
    old = SimpleNamespace(
        uid=b"old",
        address="old-pool",
        generation_serve_count=AsyncMock(return_value=0),
        retire_generation_engine=AsyncMock(
            side_effect=(
                [RuntimeError("stop failed"), None] if failure == "engine" else None
            )
        ),
    )
    cache = SimpleNamespace(
        stop=MagicMock(
            side_effect=(
                [RuntimeError("cache stop failed"), None]
                if failure == "cache"
                else None
            )
        )
    )
    actor._retiring_generations = [old]
    actor._generation_caches = {"old-cache": cache}
    actor._generation_cache_leases = {b"old": "old-cache", b"new": "new-cache"}
    actor._start_generation_retirement(old)
    await asyncio.gather(*actor._generation_retirement_tasks)
    assert not actor._generation_retirement_tasks
    assert old in actor._retiring_generations
    ready = await actor.wait_for_generation_retirement(
        actor.address, actor.uid, check_only=True
    )
    assert ready is False
    if failure == "engine":
        cache.stop.assert_not_called()
    assert actor._generation_cache_leases[b"old"] == "old-cache"
    await actor.begin_generation_reload("retry", 1)
    assert not actor._retiring_generations
    assert await actor.wait_for_generation_retirement(
        actor.address, actor.uid, check_only=True
    )
    assert actor._generation_cache_leases == {b"new": "new-cache"}
    assert cache.stop.call_count == (2 if failure == "cache" else 1)


@pytest.mark.asyncio
async def test_generation_exit_recovery_retirement_and_worker_rebinding():
    actor = ServingGeneration("current")
    active = SimpleNamespace(uid=b"active", address="active", rebind_worker=AsyncMock())
    old = SimpleNamespace(uid=b"old", address="old", rebind_worker=AsyncMock())
    actor._serving_generation = active
    actor._retiring_generations = [old]
    actor._start_generation_retirement = MagicMock()
    await actor.rebind_model_generations("source", "target", 2)
    active.rebind_worker.assert_awaited_once_with("source", "target", 2)
    old.rebind_worker.assert_awaited_once_with("source", "target", 2)
    assert await actor.handle_generation_pool_exit("old") == "retiring"
    actor._start_generation_retirement.assert_called_once_with(old)
    assert await actor.handle_generation_pool_exit("active") == "recover"


@pytest.mark.asyncio
async def test_retiring_abort_failure_does_not_hide_active_result():
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._replica_model_uid = "test-rep0"
    actor._serving_generation = SimpleNamespace(
        abort_request=AsyncMock(return_value="DONE")
    )
    actor._retiring_generations = [
        SimpleNamespace(
            abort_request=AsyncMock(side_effect=ValueError("retired engine"))
        )
    ]
    assert await ModelActor.abort_request(actor, "active-request") == "DONE"


@pytest.mark.asyncio
@pytest.mark.parametrize("local_result", ["DONE", "NO_OP"])
async def test_active_abort_failure_does_not_hide_anchor_request(local_result):
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._replica_model_uid = "test-rep0"
    actor._serve_count = 1
    actor._running_tasks = {}
    actor._cancel_running_task = MagicMock()
    actor._model.abort_request = AsyncMock(return_value=local_result)
    error = ConnectionError("active engine unavailable")
    actor._serving_generation = SimpleNamespace(
        abort_request=AsyncMock(side_effect=error)
    )
    if local_result == "DONE":
        assert await ModelActor.abort_request(actor, "old-request") == "DONE"
    else:
        with pytest.raises(ConnectionError, match="active engine unavailable"):
            await ModelActor.abort_request(actor, "unknown-request")
    actor._model.abort_request.assert_awaited_once()


@pytest.mark.asyncio
async def test_abort_request_with_live_matching_execution_handle():
    import asyncio

    from ..utils import CancelMixin
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "test-rep0"
    actor._serving_generation = None
    actor._retiring_generations = []
    actor._serve_count = 0
    actor._model.abort_request = AsyncMock(return_value="DONE")
    request_id = "ordinary-request"
    registered = asyncio.get_running_loop().create_future()
    finish = asyncio.Event()

    async def run_request():
        registered.set_result(actor._add_running_task(request_id))
        await finish.wait()

    task = asyncio.create_task(run_request())
    try:
        done, _ = await asyncio.wait(
            {registered, task}, timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            task.result()
            raise RuntimeError("request task completed before registration")
        handle = registered.result()
        result = await ModelActor.abort_request(
            actor, request_id, block_duration=0, execution_handle=handle
        )
        assert result == "DONE"
        actor._model.abort_request.assert_awaited_once()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            finish.set()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("execution_handle", ("mismatched-handle", "", 1, [], {}))
@pytest.mark.asyncio
async def test_abort_request_rejects_mismatched_execution_handle(execution_handle):
    import asyncio

    from ..utils import CancelMixin
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._replica_model_uid = "test-rep0"
    CancelMixin.__init__(actor)
    actor._model.abort_request = AsyncMock(return_value="DONE")
    request_id = "ordinary-request"
    registered = asyncio.get_running_loop().create_future()
    finish = asyncio.Event()

    async def run_request():
        registered.set_result(actor._add_running_task(request_id))
        await finish.wait()

    task = asyncio.create_task(run_request())
    try:
        done, _ = await asyncio.wait(
            {registered, task}, timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            task.result()
            raise RuntimeError("request task completed before registration")
        handle = registered.result()
        result = await ModelActor.abort_request(
            actor, request_id, block_duration=0, execution_handle=execution_handle
        )
        assert result == "NO_OP"
        assert not task.done()
        assert actor._is_execution_handle_valid(request_id, handle)
        actor._model.abort_request.assert_not_awaited()
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_abort_request_rejects_expired_reused_execution_handle():
    import asyncio

    from ..utils import CancelMixin
    from .test_model_reload import make_actor

    actor = make_actor()
    actor._replica_model_uid = "test-rep0"
    CancelMixin.__init__(actor)
    actor._model.abort_request = AsyncMock(return_value="DONE")
    request_id = "ordinary-request"
    first_registered = asyncio.get_running_loop().create_future()
    first_finish = asyncio.Event()

    async def run_first_request():
        first_registered.set_result(actor._add_running_task(request_id))
        await first_finish.wait()

    first_task = asyncio.create_task(run_first_request())
    try:
        done, _ = await asyncio.wait(
            {first_registered, first_task},
            timeout=3,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if first_task in done:
            first_task.result()
            raise RuntimeError("request task completed before registration")
        first_handle = first_registered.result()
    finally:
        first_finish.set()
        await asyncio.gather(first_task, return_exceptions=True)
    second_registered = asyncio.get_running_loop().create_future()
    second_finish = asyncio.Event()

    async def run_second_request():
        second_registered.set_result(actor._add_running_task(request_id))
        await second_finish.wait()

    second_task = asyncio.create_task(run_second_request())
    try:
        done, _ = await asyncio.wait(
            {second_registered, second_task},
            timeout=3,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if second_task in done:
            second_task.result()
            raise RuntimeError("request task completed before registration")
        second_handle = second_registered.result()
        assert second_handle != first_handle
        result = await ModelActor.abort_request(
            actor, request_id, block_duration=0, execution_handle=first_handle
        )
        assert result == "NO_OP"
        assert not second_task.done()
        actor._model.abort_request.assert_not_awaited()
    finally:
        second_finish.set()
        await asyncio.gather(second_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_abort_request_execution_handle_is_scoped_to_replica_actor():
    import asyncio

    from ..utils import CancelMixin
    from .test_model_reload import make_actor

    actors = []
    for replica_uid in ("test-rep0", "test-rep1"):
        actor = make_actor()
        CancelMixin.__init__(actor)
        actor._replica_model_uid = replica_uid
        actor._serving_generation = None
        actor._retiring_generations = []
        actor._serve_count = 0
        actor._model.abort_request = AsyncMock(return_value="DONE")
        actors.append(actor)
    actor0, actor1 = actors
    model_refs = {
        actor0._replica_model_uid: actor0,
        actor1._replica_model_uid: actor1,
    }

    async def actor_call(model_ref, request_id, block_duration, execution_handle=None):
        actor = model_refs[model_ref]
        return await ModelActor.abort_request(
            actor, request_id, block_duration, execution_handle=execution_handle
        )

    request_id = "ordinary-request"
    tasks = []
    finishes = []

    async def start_live_request(actor):
        registered = asyncio.get_running_loop().create_future()
        finish = asyncio.Event()
        finishes.append(finish)

        async def run_request():
            registered.set_result(actor._add_running_task(request_id))
            await finish.wait()

        task = asyncio.create_task(run_request())
        tasks.append(task)
        done, _ = await asyncio.wait(
            {registered, task}, timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            task.result()
            raise RuntimeError("request task completed before registration")
        if registered not in done:
            raise TimeoutError("request task registration timed out")
        return registered.result(), task

    try:
        handle0, task0 = await start_live_request(actor0)
        handle1, task1 = await start_live_request(actor1)
        assert handle0 != handle1

        assert (
            await asyncio.wait_for(
                actor_call(actor0._replica_model_uid, request_id, 0, handle0), timeout=3
            )
            == "DONE"
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task0, 3)
        assert not task1.done()
        actor0._model.abort_request.assert_awaited_once()
        actor1._model.abort_request.assert_not_awaited()

        replacement_handle, replacement_task = await start_live_request(actor0)
        assert replacement_handle != handle0
        result = await asyncio.wait_for(
            actor_call(actor0._replica_model_uid, request_id, 0, handle0), timeout=3
        )
        assert result == "NO_OP"
        assert not replacement_task.done()
    finally:
        for finish in finishes:
            finish.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_abort_request_execution_handle_is_scoped_to_owning_generation_actor():
    import asyncio

    from ..utils import CancelMixin
    from .test_model_reload import make_actor

    request_id = "test-shared-request"
    tracked_tasks = []

    async def start_live_request(actor):
        registered = asyncio.get_running_loop().create_future()
        finish = asyncio.Event()

        async def run_request():
            registered.set_result(actor._add_running_task(request_id))
            await finish.wait()

        task = asyncio.create_task(run_request())
        done, _ = await asyncio.wait(
            {registered, task}, timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        if registered not in done:
            raise TimeoutError("request task registration timed out")
        return registered.result(), task

    def make_runtime_actor(replica_uid, serve_count):
        actor = make_actor()
        CancelMixin.__init__(actor)
        actor._replica_model_uid = replica_uid
        actor._serving_generation = None
        actor._retiring_generations = []
        actor._serve_count = serve_count
        actor._model.abort_request = AsyncMock(return_value="DONE")
        return actor

    async def make_anchor():
        active = make_runtime_actor("test-rep0", 1)
        retiring = make_runtime_actor("test-rep0", 0)
        anchor = make_runtime_actor("test-rep0", 1)
        anchor._serving_generation = active
        anchor._retiring_generations = [retiring]
        active_handle, active_task = await start_live_request(active)
        retiring_handle, retiring_task = await start_live_request(retiring)
        tracked_tasks.extend((active_task, retiring_task))
        return (
            anchor,
            active,
            retiring,
            active_handle,
            retiring_handle,
            active_task,
            retiring_task,
        )

    async def actor_call(actor, request_id, block_duration, execution_handle=None):
        return await ModelActor.abort_request(
            actor, request_id, block_duration, execution_handle=execution_handle
        )

    unrelated = make_runtime_actor("test-rep-unrelated", 0)
    unrelated_handle, unrelated_task = await start_live_request(unrelated)
    tracked_tasks.append(unrelated_task)

    try:
        (
            anchor,
            active,
            retiring,
            active_handle,
            retiring_handle,
            active_task,
            retiring_task,
        ) = await make_anchor()
        assert active_handle != retiring_handle
        assert active_handle != unrelated_handle
        assert retiring_handle != unrelated_handle

        result = await actor_call(
            anchor, request_id, 0, execution_handle=unrelated_handle
        )
        assert result == "NO_OP"
        active._model.abort_request.assert_not_awaited()
        retiring._model.abort_request.assert_not_awaited()
        anchor._model.abort_request.assert_not_awaited()
        await asyncio.sleep(0)
        assert not active_task.done()
        assert not retiring_task.done()

        result = await actor_call(anchor, request_id, 0, execution_handle=active_handle)
        assert result == "DONE"
        active._model.abort_request.assert_awaited_once()
        retiring._model.abort_request.assert_not_awaited()
        anchor._model.abort_request.assert_not_awaited()
        await asyncio.wait({active_task}, timeout=3)
        assert active_task.done()
        assert active_task.cancelled()
        await asyncio.sleep(0)
        assert not retiring_task.done()

        (
            anchor2,
            active2,
            retiring2,
            active_handle2,
            retiring_handle2,
            active_task2,
            retiring_task2,
        ) = await make_anchor()
        assert active_handle2 != retiring_handle2

        result = await actor_call(
            anchor2, request_id, 0, execution_handle=retiring_handle2
        )
        assert result == "DONE"
        await asyncio.wait({retiring_task2}, timeout=3)
        assert retiring_task2.done()
        assert retiring_task2.cancelled()
        await asyncio.sleep(0)
        assert not active_task2.done()

        (
            anchor3,
            active3,
            retiring3,
            active_handle3,
            retiring_handle3,
            active_task3,
            retiring_task3,
        ) = await make_anchor()
        anchor_handle3, anchor_task3 = await start_live_request(anchor3)
        tracked_tasks.extend((anchor_task3, active_task3, retiring_task3))

        assert (
            await actor_call(anchor3, request_id, 0, execution_handle=unrelated_handle)
            == "NO_OP"
        )
        anchor3._model.abort_request.assert_not_awaited()
        active3._model.abort_request.assert_not_awaited()
        retiring3._model.abort_request.assert_not_awaited()
        assert not anchor_task3.done()
        assert not active_task3.done()
        assert not retiring_task3.done()

        assert (
            await actor_call(anchor3, request_id, 0, execution_handle=anchor_handle3)
            == "DONE"
        )
        anchor3._model.abort_request.assert_awaited_once()
        active3._model.abort_request.assert_not_awaited()
        retiring3._model.abort_request.assert_not_awaited()
        await asyncio.wait({anchor_task3}, timeout=3)
        assert anchor_task3.cancelled()
        assert not active_task3.done()
        assert not retiring_task3.done()

        (
            anchor4,
            active4,
            retiring4,
            active_handle4,
            retiring_handle4,
            active_task4,
            retiring_task4,
        ) = await make_anchor()
        anchor4._request_streams = {}
        anchor_handle4, anchor_task4 = await start_live_request(anchor4)
        tracked_tasks.extend((anchor_task4, active_task4, retiring_task4))
        assert anchor_handle4 != active_handle4

        async def anchor_source4():
            yield "chunk"
            yield "next-chunk"

        stream4 = await ModelActor._track_stream(anchor4, anchor_source4(), request_id)
        assert await stream4.__anext__() == "chunk"
        assert request_id in anchor4._request_streams

        assert (
            await actor_call(anchor4, request_id, 0, execution_handle=active_handle4)
            == "DONE"
        )
        active4._model.abort_request.assert_awaited_once()
        anchor4._model.abort_request.assert_not_awaited()
        retiring4._model.abort_request.assert_not_awaited()
        await asyncio.wait({active_task4}, timeout=3)
        assert active_task4.done()
        assert active_task4.cancelled()
        await asyncio.sleep(0)
        assert not anchor_task4.done()
        assert not retiring_task4.done()
        assert request_id in anchor4._request_streams
        assert await stream4.__anext__() == "next-chunk"
        await stream4.aclose()
    finally:
        for task in tracked_tasks:
            if not task.done():
                task.cancel()
        if tracked_tasks:
            await asyncio.gather(*tracked_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_probe_rejects_ignored_safe_path_before_import(monkeypatch, tmp_path):
    import os

    from ..model_generation import probe_environment
    from ..utils import build_subpool_envs_for_python

    monkeypatch.chdir(tmp_path)
    (tmp_path / "xinference.py").write_text("open('checkout-imported', 'w').close()")
    spawn = asyncio.create_subprocess_exec

    # -E reproduces an older interpreter ignoring PYTHONSAFEPATH.
    def ignore_python_env(executable, *args, **kwargs):
        return spawn(executable, "-E", "-S", *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", ignore_python_env)
    env = build_subpool_envs_for_python(dict(os.environ), sys.executable)
    with pytest.raises(ValueError, match=r"Python 3\.11.*PYTHONSAFEPATH"):
        await probe_environment(sys.executable, "vllm", env)
    assert not (tmp_path / "checkout-imported").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "xoscar_version,protocol", [("0.12.1", 1), ("0.12.0", 1), ("0.12.1", 0)]
)
async def test_environment_probe_accepts_startup_output_and_validates_protocol(
    monkeypatch, xoscar_version, protocol
):
    import json

    from ..model_generation import probe_environment

    versions = {
        "xinference": "4.99.0",
        "xoscar": xoscar_version,
        "torch": "2.13.0",
        "vllm": "0.32.0",
        "generation_protocol": protocol,
    }
    process = SimpleNamespace(
        returncode=0,
        communicate=AsyncMock(
            return_value=(
                b"sitecustomize output\n" + json.dumps(versions).encode() + b"\n",
                b"",
            )
        ),
    )
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=process)
    )
    if xoscar_version == "0.12.1" and protocol == 1:
        assert await probe_environment("/python", "vllm", {}) == versions
    else:
        with pytest.raises(ValueError, match="compatible Xinference"):
            await probe_environment("/python", "vllm", {})


@pytest.mark.parametrize(
    "reused,free,allowed",
    [(True, 9, True), (False, 9, False), (False, 12, True), (True, 7, False)],
)
def test_capacity_preserves_old_runtime_headroom_and_counts_shared_weights_once(
    monkeypatch, reused, free, allowed
):
    import os

    import psutil

    from ...model.llm import weight_cache
    from ..model_generation import _check_generation_capacity

    gib = 1024**3
    # Current runtime uses 4 GiB and cache uses 2 GiB. Its configured 8 GiB
    # budget needs another 2 GiB left free even if the current workload is small.
    model = SimpleNamespace(
        _weight_cache=SimpleNamespace(process=SimpleNamespace(pid=12345), config={}),
        _weight_cache_engine="vllm",
        _reload_config={"gpu_memory_utilization": 0.4},
    )
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )
    monkeypatch.setattr(
        weight_cache,
        "_gpu_memory_snapshot",
        lambda: {0: (20 * gib, free * gib, {os.getpid(): 4 * gib, 12345: 2 * gib})},
    )
    if allowed:
        _check_generation_capacity(model, [], {"gpu_memory_utilization": 0.4}, reused)
    else:
        with pytest.raises(ValueError, match="Insufficient GPU memory"):
            _check_generation_capacity(
                model, [], {"gpu_memory_utilization": 0.4}, reused
            )


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("reused", [False, True])
def test_capacity_requires_shared_gpu_peer_retirement(monkeypatch, engine, reused):
    import os

    import psutil

    from ...model.llm import weight_cache
    from ..model_generation import _check_generation_capacity

    gib = 1024**3
    field = "gpu_memory_utilization" if engine == "vllm" else "mem_fraction_static"
    model = SimpleNamespace(
        _weight_cache=SimpleNamespace(process=SimpleNamespace(pid=12345), config={}),
        _weight_cache_engine=engine,
        _reload_config={field: 0.3},
    )
    # Both replicas fit at rest. The peer's old engine still owns another 8 GiB
    # until retirement completes; its allocations cannot be counted as free.
    processes = {
        os.getpid(): 4 * gib,
        12345: 2 * gib,
        67890: 6 * gib,
        67891: 8 * gib,
    }
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )
    monkeypatch.setattr(
        weight_cache,
        "_gpu_memory_snapshot",
        lambda: {0: (30 * gib, 30 * gib - sum(processes.values()), processes)},
    )
    with pytest.raises(ValueError, match="Insufficient GPU memory"):
        _check_generation_capacity(model, [], model._reload_config, reused)
    processes.pop(67891)
    _check_generation_capacity(model, [], model._reload_config, reused)
    if engine == "sglang":
        # The weight daemon can span PP stages even with native KV buffers.
        model._weight_cache.config.update(tp_size=1, pp_size=2)
        with pytest.raises(ValueError, match="every serving GPU"):
            _check_generation_capacity(model, [], model._reload_config, reused)
        snapshot = weight_cache._gpu_memory_snapshot()
        snapshot[1] = snapshot[0]
        monkeypatch.setattr(weight_cache, "_gpu_memory_snapshot", lambda: snapshot)
        _check_generation_capacity(model, [], model._reload_config, reused)


def test_capacity_refuses_unknown_driver_pid_namespace(monkeypatch):
    import psutil

    from ...model.llm import weight_cache
    from ..model_generation import _check_generation_capacity

    model = SimpleNamespace(
        _weight_cache=SimpleNamespace(process=SimpleNamespace(pid=12345), config={}),
        _weight_cache_engine="sglang",
        _reload_config={},
    )
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )
    monkeypatch.setattr(
        weight_cache,
        "_gpu_memory_snapshot",
        lambda: {0: (24 * 1024**3, 20 * 1024**3, {99999: 1024**3})},
    )
    with pytest.raises(ValueError, match="every serving GPU"):
        _check_generation_capacity(model, [], {}, False)


@pytest.mark.parametrize("unknown", [None, 2**64 - 1, 0])
def test_capacity_refuses_unavailable_driver_memory(monkeypatch, unknown):
    import os

    import psutil

    from ...model.llm import weight_cache
    from ..model_generation import _check_generation_capacity

    model = SimpleNamespace(
        _weight_cache=SimpleNamespace(process=SimpleNamespace(pid=12345), config={}),
        _weight_cache_engine="vllm",
        _reload_config={},
    )
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )
    monkeypatch.setattr(
        weight_cache,
        "_gpu_memory_snapshot",
        lambda: {
            0: (
                24 * 1024**3,
                20 * 1024**3,
                {os.getpid(): 1024**3, 12345: unknown},
            )
        },
    )
    with pytest.raises(ValueError, match="Cannot safely account"):
        _check_generation_capacity(model, [], {}, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_forwarded_request_before_target_admission_prevents_retirement(handoff):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, old, new = [
            await xo.create_actor(
                KVGeneration if handoff else ServingGeneration,
                name,
                uid=name,
                address=pool.external_address,
            )
            for name in ("anchor", "old", "new")
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await anchor.begin_generation_reload("second", 1)
        stream = await anchor.chat(stream=True) if handoff else None
        await old.hold_next_chat()
        pending = asyncio.create_task(anchor.chat())
        try:
            await asyncio.wait_for(old.wait_for_pending_chat(), 1)
            assert await old.generation_serve_count() == int(handoff)
            await anchor.commit_model_generation(new, "second", True, "cache")
            await asyncio.sleep(0.1)
            assert not (await old.get_reload_status())["engine_stopped"]
            if stream is not None:
                with pytest.raises(RuntimeError, match="Rate limit reached"):
                    await anchor.chat()
                await stream.destroy()
                stream._gc_destroy = False
                await _release_model_stream(anchor, stream)
            assert await anchor.chat() == "new"
            await old.release_pending_chat()
            assert await pending == "old"
            await anchor.begin_generation_reload("third", 1)
            assert (await old.get_reload_status())["engine_stopped"]
        finally:
            await old.release_pending_chat()
            await asyncio.gather(pending, return_exceptions=True)
            await anchor.close_model_generations()


@pytest.mark.asyncio
async def test_commit_refuses_snapshot_from_another_serving_generation():
    actor = ServingGeneration("anchor")
    previous = SimpleNamespace(uid=b"restored")
    actor._serving_generation = previous
    candidate = SimpleNamespace(generation_ready=AsyncMock())
    with pytest.raises(RuntimeError, match="Serving generation changed"):
        await actor.commit_model_generation(
            candidate, "upgrade", True, "cache", b"failed"
        )
    assert actor._serving_generation is previous
    assert not actor.__dict__.get("_generation_retirement_tasks")


@pytest.mark.asyncio
async def test_snapshot_is_exported_after_waiting_for_previous_retirement():
    anchor = SimpleNamespace(
        model_generation_protocol=AsyncMock(return_value=1),
        get_reload_status=AsyncMock(return_value={}),
        fail_generation_reload=AsyncMock(),
    )
    ready = asyncio.Event()
    restored = asyncio.Event()

    async def begin(*args):
        ready.set()
        await restored.wait()

    async def export(patch):
        assert restored.is_set()
        raise ValueError("restored snapshot")

    anchor.begin_generation_reload = begin
    anchor.export_model_generation = AsyncMock(side_effect=export)
    worker = SimpleNamespace(_model_uid_to_model={"model": anchor})
    replacing = asyncio.create_task(
        replace_model_generation(worker, "model", {}, operation_id="job")
    )
    await ready.wait()
    anchor.export_model_generation.assert_not_called()
    restored.set()
    with pytest.raises(ValueError, match="restored snapshot"):
        await replacing
    anchor.fail_generation_reload.assert_awaited_once_with("job", "restored snapshot")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", [False, "false", {"max_long": 1, "long_tokens": 8192}, True, None]
)
async def test_replacement_preserves_vllm_prefill_policy(monkeypatch, tmp_path, policy):
    import importlib.metadata

    from ...model.llm import weight_cache
    from ...model.llm.llm_family import match_llm
    from ...model.llm.vllm import core
    from ..model_generation import build_generation_model
    from .test_model_reload import make_actor

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.0")
    cache = SimpleNamespace(export=lambda: {})
    monkeypatch.setattr(weight_cache, "BorrowedWeightCache", lambda descriptor: cache)
    actor = make_actor()
    actor._n_worker = 1
    actor._request_limits = float("inf")
    actor._metrics_labels = {"engine": "vLLM"}
    actor.validate_reload = AsyncMock()
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.34.0"))
    monkeypatch.setattr(
        core, "vllm", SimpleNamespace(__version__="0.34.0"), raising=False
    )
    monkeypatch.setattr(sys, "platform", "linux")
    model = actor._model = core.VLLMChatModel(
        "example-rep0",
        match_llm("glm-4.5", "fp8", 106, "FP8", "huggingface"),
        str(tmp_path),
        {"enable_weight_cache": True, "prefill_admission": policy},
    )
    model._weight_cache = cache
    if isinstance(policy, dict):
        policy["max_long"] = 8  # The caller must not mutate the snapshot.
    with pytest.raises(ValueError, match="shared GPU KV pool"):
        await actor.export_model_generation({})
    model._kv_handoff = True
    for patch in ({"max_num_seqs": 8}, {}):
        actor._model._kv_generation = SimpleNamespace(name="source")
        snapshot = await actor.export_model_generation(patch)
        snapshot["kv_target"] = "target"
        with pytest.raises(ValueError, match="shared GPU KV pool"):
            build_generation_model({**snapshot, "kv_source": None})
        replacement = actor._model = build_generation_model(snapshot)
        assert replacement._kv_handoff
        assert replacement._model_config["max_num_seqs"] == 8
        assert "prefill_admission" not in replacement._model_config
        candidate = replacement._sanitize_model_config(snapshot["config"].copy())
        assert "prefill_admission" not in candidate
        assert replacement._automatic_prefill == model._automatic_prefill
        if model._prefill is None:
            assert replacement._prefill is None
        else:
            assert replacement._prefill.policy == model._prefill.policy


@pytest.mark.asyncio
@pytest.mark.parametrize("setup_id", [None, "a" * 32])
async def test_snapshot_preserves_replica_uid_interpreter_and_assistant_owner(
    monkeypatch, setup_id
):
    import importlib.metadata

    from ..exceptions import AssistantModelUnavailableError
    from .test_model_reload import make_actor

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.0")
    actor = make_actor()
    actor._n_worker = 1
    actor._assistant_setup_id = setup_id
    actor._request_limits = float("inf")
    actor._model.raw_model_uid = "model-rep3"
    actor._model._kv_handoff = True
    actor._model._kv_generation = SimpleNamespace(name="source")
    actor._model.model_uid = "model"
    actor._model.model_family = SimpleNamespace(
        dict=lambda: {}, to_description=lambda: {}
    )
    actor._model.model_path = "/model"
    actor._model._weight_cache.export = lambda: {}
    actor._metrics_labels = {"engine": "vLLM"}
    snapshot = await actor.export_model_generation({})
    assert snapshot["model_uid"] == "model-rep3"
    assert snapshot["model_python_executable"] is None
    assert snapshot["model_engine"] == "vLLM"
    assert snapshot["assistant_setup_id"] == setup_id
    actor._generation_python_executable = "/explicit/python"
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    explicit = await actor.export_model_generation({})
    assert explicit["model_python_executable"] == "/explicit/python"
    assert explicit["runtime_env"]["PYTHONSAFEPATH"] == "1"
    from .. import model_generation
    from ..model import ModelGenerationActor

    flag = "VLLM_ALLOW_LONG_MAX_MODEL_LEN"
    monkeypatch.delenv(flag, raising=False)
    model = actor._model
    model._auto_yarn_env = flag
    model.async_chat = AsyncMock(return_value={"choices": []})
    monkeypatch.setattr(model_generation, "build_generation_model", lambda _: model)
    for _ in range(2):
        generation = ModelGenerationActor(snapshot, "supervisor", "worker")
        assert generation._metrics_labels["engine"] == "vLLM"
        generation._model_state = "ready"
        generation.record_metrics = AsyncMock()
        await generation.chat([], {}, _expected_assistant_setup_id=setup_id)
        with pytest.raises(AssistantModelUnavailableError, match="does not belong"):
            await generation.chat([], {}, _expected_assistant_setup_id="b" * 32)
        snapshot = await generation.export_model_generation({})
        assert snapshot["assistant_setup_id"] == setup_id
    assert model.async_chat.await_count == 2
    import os

    assert os.environ[flag] == "1"


@pytest.mark.asyncio
async def test_kv_snapshot_probes_daemon_once_off_loop(monkeypatch):
    import importlib.metadata
    import threading

    from ...model.llm.vllm.kv_handoff import PROTOCOL
    from .test_model_reload import make_actor

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.0")
    actor = make_actor()
    actor._n_worker = 1
    actor._request_limits = 2
    actor._metrics_labels = {"engine": "vLLM"}
    model = actor._model
    model._kv_handoff = True
    model._kv_generation = SimpleNamespace(name="old")
    model.raw_model_uid = "model-rep0"
    model.model_family = SimpleNamespace(dict=lambda: {})
    model.model_path = "/model"
    cache = model._weight_cache
    cache.client_config = MagicMock(side_effect=threading.get_ident)
    cache.export = lambda: {"thread": cache.client_config()}
    options = dict(read_timeout=45, mooncake_config={"master_server_addr": "server"})
    model._xavier_config = dict(
        rank_address="replica",
        rank=1,
        cache_backend=dict(name="lmcache", config=options),
    )
    snapshot = await actor.export_model_generation({})
    assert snapshot["xavier_config"] == dict(
        rank_address="replica",
        rank=1,
        cache_backend=dict(name="lmcache", config={"read_timeout": 45}),
    )
    assert "mooncake_config" in model._xavier_config["cache_backend"]["config"]
    cache.client_config.assert_called_once_with()
    assert snapshot["cache"]["thread"] != threading.get_ident()
    assert snapshot["kv_handoff_protocol"] == PROTOCOL
    assert "enable_kv_cache_handoff" not in snapshot["config"]
    assert snapshot["kv_source"] == "old"


class KVGeneration(ServingGeneration, CancelMixin):
    def __init__(self, name, healthy=True, limit=2, capacity=None):
        super().__init__(name, healthy)
        self._request_limits = limit
        self._model_state = "ready"
        self._chat_reservations = {}
        self._chat_preflight_reservations = set()
        CancelMixin.__init__(self)
        self._model._kv_handoff = True
        self._model._engine = SimpleNamespace(check_health=AsyncMock())
        self._model.get_max_concurrent_requests = lambda: capacity
        self._model._device_count = 4
        self._routing_timings = SimpleNamespace(snapshot=lambda: (0.5, 1.0))
        self.reclaims = 0

    async def kv_overlap_operation(self, operation, payload=None):
        if operation == "identity":
            return self.name
        if operation == "lend":
            assert self._serve_count == 1
            return {"blocks": 2, "target": payload}
        if operation == "accept":
            assert payload["target"] == self.name
            if hasattr(self, "admission_gate"):
                self.admission_entered.set()
                await self.admission_gate.wait()
            if self.name == "reject":
                raise ValueError("Invalid partition")
            return payload["blocks"]
        assert operation == "reclaim"
        self.reclaims += 1

    def get_reload_status(self):
        return {**super().get_reload_status(), "reclaims": self.reclaims}

    generate = ServingGeneration.chat
    prepare_anthropic_request = ModelActor.prepare_anthropic_request
    count_tokens = ModelActor.count_tokens
    decision = ModelActor.decision
    abort_request = ModelActor.abort_request
    _can_accept_chat_request = ModelActor._can_accept_chat_request
    get_chat_routing_load = ModelActor.get_chat_routing_load
    get_chat_routing_cost = ModelActor.get_chat_routing_cost
    get_chat_prefill_load = ModelActor.get_chat_prefill_load

    def get_prefill_metrics(self):
        return {"pending_prefill_tokens": len(self.name)}

    reserve_chat_request = ModelActor.reserve_chat_request
    release_chat_reservation = ModelActor.release_chat_reservation
    get_assistant_runtime_context_length = (
        ModelActor.get_assistant_runtime_context_length
    )

    def get_reload_config(self):
        return {"generation": self.name}

    def is_vllm_backend(self):
        return True

    def supports_chat_priority(self):
        return self.name == "old"

    async def get_reasoning_capabilities(self):
        return {"supports_thinking_budget": self.name == "new"}

    async def get_runtime_context_length(self):
        return 4096 if self.name == "old" else 8192


@pytest.mark.asyncio
async def test_kv_handoff_keeps_preflight_live_and_preserves_abort_window():
    from ..exceptions import RequestIdConflictError
    from ..model_runtime import check_assistant_chat_admission

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        source, target, last = [
            await xo.create_actor(
                KVGeneration, name, uid=name, address=pool.external_address
            )
            for name in ("old", "new", "last")
        ]
        for current, candidate, name, context in (
            (source, target, "old", 4096),
            (target, last, "new", 8192),
        ):
            stream = await source.chat(stream=True)
            await stream.__anext__()
            blocked = f"pre-{name}"
            await source.abort_request(blocked, block_duration=30)
            await source.begin_generation_reload(name)
            try:
                with pytest.raises(RequestIdConflictError, match="aborted"):
                    await asyncio.wait_for(source.chat(request_id=blocked), 1)
                preflight = asyncio.gather(
                    check_assistant_chat_admission(source, "model"),
                    source.get_runtime_context_length(),
                    source.get_assistant_runtime_context_length(),
                    source.get_reload_config(),
                    source.is_vllm_backend(),
                    source.supports_chat_priority(),
                    source.get_reasoning_capabilities(),
                )
                assert await asyncio.wait_for(preflight, 1) == [
                    None,
                    context,
                    context,
                    {"generation": name},
                    True,
                    name == "old",
                    {"supports_thinking_budget": name == "new"},
                ]
                assert await source.chat(request_id="before") == name
                await candidate.hold_next_chat()
                cutover = asyncio.ensure_future(
                    source.replace_kv_generation(candidate, name, "cache", current.uid)
                )
                try:
                    await asyncio.wait_for(candidate.wait_for_pending_chat(), 3)
                    # The source has lent pages and the target has not committed.
                    assert (
                        await asyncio.wait_for(source.chat(request_id="during"), 3)
                        == name
                    )
                finally:
                    await candidate.release_pending_chat()
                    await cutover
                assert len([item async for item in stream]) == 9
                await _release_model_stream(source, stream)
                with pytest.raises(RequestIdConflictError, match="aborted"):
                    await source.chat(request_id=blocked)
                assert (
                    await source.chat(request_id="unrelated") == candidate.uid.decode()
                )
                await _wait_for_retirement(source)
            finally:
                await stream.destroy()
                stream._gc_destroy = False


@pytest.mark.asyncio
@pytest.mark.parametrize("forwarded", [False, True])
async def test_kv_abort_reaches_live_stream_during_reload(forwarded):
    from .test_request_priority import _actor

    owner, model = _actor()
    owner._lock = None
    model.supports_native_request_priority = True
    closed = asyncio.Event()

    async def chunks():
        try:
            yield {"choices": []}
            await asyncio.Event().wait()
        finally:
            closed.set()

    model.async_generate = AsyncMock(return_value=chunks())
    model.abort_request = AsyncMock(return_value="DONE")
    stream = await owner.generate("prompt", {"stream": True}, request_id="live")
    stream._actor_ref = owner
    anchor = owner
    if forwarded:
        anchor, _ = _actor()
        anchor._serving_generation = owner
    anchor._model._kv_handoff = True
    await anchor.begin_generation_reload("upgrade")
    try:
        await stream.__anext__()
        assert await anchor.abort_request("live", block_duration=0) == "DONE"
        assert closed.is_set()
        model.abort_request.assert_awaited_once_with("live")
        model.async_generate.assert_awaited_once()
    finally:
        stream._gc_destroy = False
        await stream.destroy()
        await _release_model_stream(anchor, stream)
    assert owner._serve_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["torch", "vllm", "kv_handoff_protocol", "legacy_source", "capacity", "no_pool"],
)
async def test_unsafe_replacement_rejected_before_handoff(monkeypatch, change):
    from .. import model_generation

    versions = dict(
        vllm="0.34.0",
        torch="2.14.0",
        kv_handoff_protocol=ModelGenerationMixin.kv_handoff_protocol,
    )
    snapshot = dict(
        engine="vllm",
        engine_version=versions["vllm"],
        torch_version=versions["torch"],
        generation_uid=b"source",
        kv_source="old",
        config={},
        kv_handoff_protocol=versions["kv_handoff_protocol"],
        env={},
        python_executable=sys.executable,
    )
    if change == "legacy_source":
        del snapshot["kv_handoff_protocol"]
    elif change == "no_pool":
        del snapshot["kv_source"]
    elif change != "capacity":
        versions[change] = {
            "torch": "2.15.0",
            "vllm": "0.35.0",
            "kv_handoff_protocol": 0,
        }[change]
    monkeypatch.setattr(
        model_generation, "probe_environment", AsyncMock(return_value=versions)
    )
    anchor = SimpleNamespace(
        model_generation_protocol=AsyncMock(return_value=1),
        get_reload_status=AsyncMock(return_value={}),
        begin_generation_reload=AsyncMock(),
        export_model_generation=AsyncMock(return_value=snapshot),
        fail_generation_reload=AsyncMock(),
        replace_kv_generation=AsyncMock(),
        kv_overlap_operation=AsyncMock(),
        check_generation_capacity=AsyncMock(
            side_effect=ValueError("Insufficient GPU memory")
        ),
    )
    worker = SimpleNamespace(
        _model_uid_to_model={"model": anchor},
        _model_uid_to_launch_args={"model": {}},
        _append_sub_pool_protected=AsyncMock(),
    )
    reason = "Insufficient GPU memory" if change == "capacity" else "matching vLLM"
    if change == "no_pool":
        reason = "shared GPU KV pool"
    with pytest.raises(ValueError, match=reason) as exc:
        await replace_model_generation(worker, "model", {}, operation_id="job")
    if change not in {"capacity", "no_pool"}:
        message = str(exc.value)
        assert "source vLLM 0.34.0, Torch 2.14.0" in message
        source_protocol = snapshot.get("kv_handoff_protocol", "missing")
        assert f"KV protocol {source_protocol}, worker KV protocol" in message
        target = (
            f"target vLLM {versions['vllm']}, Torch {versions['torch']}, "
            f"KV protocol {versions['kv_handoff_protocol']}"
        )
        assert target in message
    if change == "capacity":
        anchor.check_generation_capacity.assert_awaited_once_with({}, True)
    else:
        anchor.check_generation_capacity.assert_not_awaited()
    worker._append_sub_pool_protected.assert_not_called()
    anchor.replace_kv_generation.assert_not_called()
    anchor.fail_generation_reload.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reject", [False, True])
async def test_overlap_switches_before_old_stream_retires(reject):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        target_name = "reject" if reject else "new"
        source, target = [
            await xo.create_actor(
                KVGeneration, name, uid=name, address=pool.external_address
            )
            for name in ("old", target_name)
        ]
        stream = await source.chat(stream=True)
        try:
            assert await anext(stream) == "old:0"
            await source.begin_generation_reload("overlap")
            switch = source.replace_kv_generation(
                target, "overlap", "cache", source.uid
            )
            if reject:
                with pytest.raises(ValueError, match="Invalid partition"):
                    await switch
                assert (await target.get_reload_status())["engine_stopped"]
                # The Worker fences the peer after forced pool removal.
                assert (await source.get_reload_status())["reclaims"] == 0
                assert await source.chat() == "old"
            else:
                await asyncio.wait_for(switch, 2)
                assert await source.chat() == "new"
                assert await target.get_chat_routing_load() == 0
                assert await source.get_chat_routing_load() != 0
                assert (await target.get_reload_status())["reclaims"] == 0
                status = await source.get_reload_status()
                assert status["kv_cache_reused_blocks"] == 2
                assert status["kv_cache_ranks"] == 4
            assert not (await source.get_reload_status())["engine_stopped"]
            assert [i async for i in stream] == [f"old:{i}" for i in range(1, 10)]
        finally:
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(source, stream)
        if not reject:
            await _wait_for_retirement(source)
            assert (await source.get_reload_status())["engine_stopped"]
            assert (await target.get_reload_status())["reclaims"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,fraction,kv,execution",
    [("vllm", 0.9, 2, 2), ("vllm", 0.625, 6, 6), ("sglang", 0.9, 2, 2)],
)
async def test_overlap_capacity_counts_shared_pool_once_on_all_ranks(
    monkeypatch, tmp_path, engine, fraction, kv, execution
):
    import os

    import psutil

    from ...model.llm import weight_cache

    gib = 1024**3
    config = dict(
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        gpu_memory_utilization=fraction,
        kv_cache_memory_bytes=kv * gib,
    )
    if engine == "sglang":
        config = dict(tp_size=2, pp_size=2, mem_fraction_static=fraction)
    anchor, target = KVGeneration("old"), KVGeneration("new")
    for actor in (anchor, target):
        actor._model._weight_cache = SimpleNamespace(
            process=SimpleNamespace(pid=12345), config=config
        )
        actor._model._weight_cache_engine = engine
        actor._model._reload_config = config
        actor._model._kv_generation = tmp_path
    anchor._model._kv_pool = object()
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )
    devices = {}
    record = tmp_path / f"{os.getpid()}.startup"
    record.write_text(f"[0, {kv*gib}]")
    monkeypatch.setattr(weight_cache, "_gpu_memory_snapshot", lambda: devices)
    for serving in (None, target):
        anchor._serving_generation = serving
        # On the second check the allocator is outside the serving PID tree.
        current = execution + (kv if serving is None else 0)
        free = 24 - 2 - kv - execution
        for i in range(4):
            devices[i] = (
                24 * gib,
                free * gib,
                {os.getpid(): current * gib, 12345: 2 * gib},
            )
        message = ("check_generation_capacity", 0, (config, True), {})
        await anchor.__on_receive__(message)
        if engine == "vllm" and fraction == 0.9:
            # Two GiB of weights, two of KV and five of serving runtime.
            devices[3] = (
                24 * gib,
                15 * gib,
                {os.getpid(): (current + 3) * gib, 12345: 2 * gib},
            )
            with pytest.raises(ValueError, match="gpu_memory_utilization=0.9"):
                await anchor.__on_receive__(message)
            devices[3] = devices[0]
            # Native IPC credit and the rank's startup baseline can make
            # the true requirement higher than the daemon-PID estimate.
            record.write_text(f"[{21*gib}, {kv*gib}]")
            with pytest.raises(ValueError, match="gpu_memory_utilization=0.9"):
                await anchor.__on_receive__(message)
            record.write_text(f"[0, {kv*gib}]")
        devices[3] = (24 * gib, execution * gib, devices[3][2])
        with pytest.raises(ValueError, match="Insufficient GPU memory"):
            await anchor.__on_receive__(message)
        del devices[3]
        with pytest.raises(ValueError, match="every serving GPU"):
            await anchor.__on_receive__(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("local_count", [0, 1])
async def test_kv_abort_prefers_retiring_owner_acknowledgement(local_count):
    anchor = KVGeneration("old")
    anchor._serve_count = local_count
    anchor._model.abort_request = AsyncMock(return_value="NOT_FOUND")
    anchor._serving_generation = SimpleNamespace(
        abort_request=AsyncMock(return_value="NOT_FOUND")
    )
    owner = SimpleNamespace(abort_request=AsyncMock(return_value="DONE"))
    anchor._retiring_generations = [owner]
    assert await anchor.abort_request("retiring", block_duration=0) == "DONE"
    owner.abort_request.assert_awaited_once_with("retiring", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_kv_request_limit_spans_first_and_forwarded_cutovers(limit):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, second, third = [
            await xo.create_actor(
                KVGeneration, name, limit=limit, uid=name, address=pool.external_address
            )
            for name in ("old", "new", "last")
        ]

        async def close_stream(stream):
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(anchor, stream)

        for previous, target in ((anchor, second), (second, third)):
            async with AsyncExitStack() as stack:
                stream = await anchor.chat(stream=True)
                stack.push_async_callback(close_stream, stream)
                await anext(stream)
                await anchor.begin_generation_reload("upgrade")
                assert await anchor.reserve_chat_request("chat") is (limit == 2)
                await anchor.replace_kv_generation(
                    target, "upgrade", "cache", previous.uid
                )
                with pytest.raises(RuntimeError, match="Rate limit reached"):
                    await anchor.generate(request_id="unreserved")
                if limit == 2:
                    new_stream = await anchor.chat(
                        stream=True, _chat_reservation_id="chat"
                    )
                    stack.push_async_callback(close_stream, new_stream)
                    assert await anext(new_stream) == target.uid.decode() + ":0"
                for method, args in (
                    ("generate", ()),
                    ("prepare_anthropic_request", ([], {})),
                    ("count_tokens", ([],)),
                    ("decision", ({}, "distinct")),
                ):
                    with pytest.raises(RuntimeError, match="Rate limit reached"):
                        await getattr(anchor, method)(*args)
                assert not await anchor.reserve_chat_request("full")
            assert await anchor.generate(request_id="next") == target.uid.decode()
            await _wait_for_retirement(anchor)


class TrackedKVGeneration(KVGeneration):
    _track_stream = ModelActor._track_stream

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._request_streams = {}
        self._model.abort_request = AsyncMock(return_value="DONE")

    @request_limit
    @xo.generator
    async def chat(self, stream=False, request_id=None, raw_params=None):
        if not stream:
            return self.name

        async def chunks():
            for index in range(3):
                yield f"{self.name}:{index}"

        return await self._track_stream(chunks(), request_id)


@pytest.mark.asyncio
async def test_finished_registration_task_retains_stream_with_invalid_execution_handle():
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "test-rep0"
    actor._request_streams = {}
    request_id = "request-with-live-stream"
    execution_handle = "literal-execution-handle"

    async def source():
        yield "chunk"
        yield "next-chunk"

    async def register_stream():
        actor._add_running_task(request_id, execution_handle)
        return await ModelActor._track_stream(actor, source(), request_id)

    helper = None
    stream = None
    try:
        helper = asyncio.create_task(register_stream())
        stream = await asyncio.wait_for(helper, timeout=3)
        assert helper.done()
        with pytest.raises(RuntimeError, match="internal execution handle collision"):
            actor._add_running_task("different-request-id", execution_handle)
        assert await stream.__anext__() == "chunk"
        assert request_id in actor._request_streams
        assert (
            await actor.abort_request(
                request_id,
                block_duration=0,
                execution_handle="wrong-execution-handle",
            )
            == "NO_OP"
        )
        assert await asyncio.wait_for(stream.__anext__(), timeout=3) == "next-chunk"
        assert request_id in actor._request_streams
        assert (
            await actor.abort_request(
                request_id,
                block_duration=0,
                execution_handle=execution_handle,
            )
            == "DONE"
        )
        await asyncio.wait_for(stream.aclose(), timeout=3)
        assert request_id not in actor._request_streams
    finally:
        if stream is not None and request_id in actor._request_streams:
            await asyncio.wait_for(stream.aclose(), timeout=3)
        if helper is not None and not helper.done():
            helper.cancel()
            await asyncio.gather(helper, return_exceptions=True)


@pytest.mark.parametrize("block_duration", [0, 30])
@pytest.mark.parametrize("cancel_target", ["stream", "kv_request"])
@pytest.mark.asyncio
async def test_abort_request_disambiguates_same_request_id_by_execution_handle_with_blocking(
    cancel_target, block_duration
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ..exceptions import RequestIdConflictError
    from .test_request_tracking import _streaming_actor

    actor, _closed, _entered = _streaming_actor("chat", native=True)
    actor._model._kv_handoff = False
    real_async_chat = actor._model.async_chat
    async_chat_spy = AsyncMock(wraps=real_async_chat)
    actor._model.async_chat = async_chat_spy
    actor._request_limits = 1
    actor._request_streams = {}
    actor._kv_requests = {}
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=AsyncMock())
    request_id = "shared-reload-bound"
    handle_a = "stream-exec-handle"
    handle_b = "kv-exec-handle"
    gate = asyncio.Event()
    actor._reload_admission = gate
    actor._model_state = "ready"
    payload_b = (
        "chat",
        0,
        ("hello", {"stream": True}),
        {"request_id": request_id, "inference_execution_handle": handle_b},
    )
    stream_a = None
    stream_b = None
    task_b = None
    record_b = None
    try:
        iterator_a = await actor._model.async_chat("hello", {"stream": True})

        async def register_stream():
            actor._add_running_task(request_id, handle_a)
            return await ModelActor._track_stream(actor, iterator_a, request_id)

        register_task = asyncio.create_task(register_stream())
        stream_a = await asyncio.wait_for(register_task, timeout=1.0)
        actor._generators = {"uid-a": stream_a}
        await asyncio.wait_for(stream_a.__anext__(), timeout=1.0)
        assert async_chat_spy.await_count == 1
        actor._model_state = "reloading"
        task_b = asyncio.create_task(actor.__on_receive__(payload_b))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.0
        record_b = None
        while record_b is None or record_b.execution_handle != handle_b:
            record_b = actor._kv_requests.get(request_id)
            if record_b is not None and record_b.execution_handle != handle_b:
                record_b = None
            if task_b.done():
                task_b.result()
                pytest.fail("B finished before registering _KVRequest")
            if loop.time() >= deadline:
                pytest.fail("timed out waiting for B _KVRequest registration")
            await asyncio.sleep(0.01)
        assert record_b.target is None

        if cancel_target == "stream":
            stream_uid = "uid-a"
            execution_handle = handle_a
        else:
            stream_uid = None
            execution_handle = handle_b

        assert (
            await actor.abort_request(
                request_id,
                stream_uid=stream_uid,
                execution_handle=execution_handle,
                block_duration=block_duration,
            )
            == "DONE"
        )

        if cancel_target == "stream":
            assert _closed.is_set()
            assert actor._kv_requests.get(request_id) is record_b
            assert record_b.target is None
            assert record_b.cancelled is False
            actor._model_state = "ready"
            gate.set()
            stream_b = await asyncio.wait_for(task_b, timeout=1.0)
            assert async_chat_spy.await_count == 2
        else:
            a_record = actor._request_streams[request_id]
            assert a_record.execution_handle == handle_a
            assert not _closed.is_set()
            assert record_b.cancelled is True
            actor._model_state = "ready"
            gate.set()
            with pytest.raises(RequestIdConflictError):
                await asyncio.wait_for(task_b, timeout=1.0)
            assert async_chat_spy.await_count == 1
    finally:
        if task_b is not None:
            if not task_b.done():
                task_b.cancel()
            await asyncio.gather(task_b, return_exceptions=True)
        if stream_a is not None:
            await stream_a.aclose()
        if stream_b is not None:
            if type(stream_b).__name__ == "IteratorWrapper" and type(
                stream_b
            ).__module__.startswith("xoscar"):
                stream_b._gc_destroy = False
                stream_b._actor_ref = actor
                await stream_b.destroy()
        kv_blocked = getattr(actor, "_kv_blocked", None)
        if isinstance(kv_blocked, dict):
            for timer in list(kv_blocked.values()):
                cancel = getattr(timer, "cancel", None)
                if callable(cancel):
                    cancel()
            kv_blocked.clear()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.asyncio
@pytest.mark.parametrize("realtime", [False, True])
async def test_abort_matching_live_stream_over_same_handle_kv_record(realtime):
    from ..model import _RealtimeFileStream
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "test-rep0"
    actor._request_streams = {}
    actor._kv_requests = {}
    actor._serving_generation = None
    actor._retiring_generations = []
    actor._model.abort_request = AsyncMock(return_value="DONE")
    request_id = "request-with-live-stream"

    async def source():
        yield "chunk"
        yield "next-chunk"

    async def register_stream():
        actor._add_running_task(request_id, "handle-a")
        return await ModelActor._track_stream(actor, source(), request_id)

    stream = None
    lease = None
    try:
        if realtime:
            lease = _RealtimeFileStream(None, request_id, "handle-a")
            actor._realtime_file_streams = {lease}
        else:
            stream = await asyncio.create_task(register_stream())
            assert await stream.__anext__() == "chunk"

        request = _KVRequest(request_id, None, None, execution_handle="handle-a")
        actor._kv_requests[request_id] = request
        result = await actor.abort_request(
            request_id, execution_handle="handle-a", block_duration=0
        )
        assert result == "DONE"
        assert request.cancelled is True
        if realtime:
            assert lease.cancelled.is_set()
        else:
            with pytest.raises(StopAsyncIteration):
                await stream.__anext__()
    finally:
        if stream is not None:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
        actor._request_streams.clear()
        actor._kv_requests.clear()
        actor.__dict__.pop("_realtime_file_streams", None)


@pytest.mark.asyncio
async def test_rebound_kv_request_retains_matching_handle():
    import asyncio
    from unittest.mock import AsyncMock

    from .test_request_tracking import _streaming_actor

    actor, _closed, entered = _streaming_actor("chat", native=True)
    actor._model._kv_handoff = False
    actor._request_limits = 1
    request_id, handle = "rebound-kv", "matching-handle"
    wake_b, b_waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    def payload():
        return (
            "chat",
            0,
            ("hello", {}),
            {"request_id": request_id, "inference_execution_handle": handle},
        )

    async def fake_async_chat(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"choices": [{"message": {"content": "ok"}}]}
        entered.set()
        await release.wait()
        return {"choices": []}

    actor._model.async_chat = AsyncMock(side_effect=fake_async_chat)
    a_task = b_task = entered_task = None

    async def run_b():
        b_waiting.set()
        await wake_b.wait()
        assert a_task is not None and a_task.done()
        assert actor._execution_handles[handle] == (request_id, a_task)
        await actor.__on_receive__(payload())

    async def run_a():
        await actor.__on_receive__(payload())
        wake_b.set()

    b_task = asyncio.create_task(run_b())
    try:
        await asyncio.wait_for(b_waiting.wait(), timeout=5)
        a_task = asyncio.create_task(run_a())
        await asyncio.wait_for(a_task, timeout=5)
        entered_task = asyncio.create_task(entered.wait())
        done, _ = await asyncio.wait(
            {b_task, entered_task}, timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        assert done, "B neither entered nor completed"
        if b_task in done and not entered.is_set():
            await b_task
        assert entered.is_set()
        await asyncio.sleep(0)
        current_handle = actor._kv_requests[request_id].execution_handle
        assert actor._is_execution_handle_valid(request_id, handle)
        assert actor._execution_handles[handle] == (request_id, b_task)
        result = await actor.abort_request(
            request_id, block_duration=0, execution_handle=handle
        )
        assert result == "DONE"
        assert current_handle == handle
        actor._model.abort_request.assert_awaited_once_with(request_id)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(b_task, timeout=5)
    finally:
        release.set()
        wake_b.set()
        tasks = [t for t in (a_task, b_task, entered_task) if t is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("block_duration", [0, 30])
@pytest.mark.asyncio
async def test_realtime_abort_allows_parked_foreign_handle(block_duration):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ..model import _RealtimeFileStream
    from .test_request_tracking import _streaming_actor

    actor, _closed, _entered = _streaming_actor("chat", native=True)
    actor._model._kv_handoff = False
    real_async_chat = actor._model.async_chat
    async_chat_spy = AsyncMock(wraps=real_async_chat)
    actor._model.async_chat = async_chat_spy
    actor._request_limits = 1
    actor._request_streams = {}
    actor._kv_requests = {}
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=AsyncMock())
    request_id = "shared-reload-bound"
    handle_a = "stream-exec-handle"
    handle_b = "kv-exec-handle"
    gate = asyncio.Event()
    actor._reload_admission = gate
    actor._model_state = "ready"
    payload_b = (
        "chat",
        0,
        ("hello", {"stream": True}),
        {"request_id": request_id, "inference_execution_handle": handle_b},
    )
    stream_b = None
    task_b = None
    record_b = None
    try:
        lease = _RealtimeFileStream(None, request_id, handle_a)
        actor._realtime_file_streams = {lease}
        actor._model_state = "reloading"
        task_b = asyncio.create_task(actor.__on_receive__(payload_b))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.0
        record_b = None
        while record_b is None or record_b.execution_handle != handle_b:
            record_b = actor._kv_requests.get(request_id)
            if record_b is not None and record_b.execution_handle != handle_b:
                record_b = None
            if task_b.done():
                task_b.result()
                pytest.fail("B finished before registering _KVRequest")
            if loop.time() >= deadline:
                pytest.fail("timed out waiting for B _KVRequest registration")
            await asyncio.sleep(0.01)
        assert record_b.target is None

        assert (
            await actor.abort_request(
                request_id,
                execution_handle=handle_a,
                block_duration=block_duration,
            )
            == "DONE"
        )
        assert lease.cancelled.is_set()
        assert actor._kv_requests.get(request_id) is record_b
        assert record_b.cancelled is False
        actor._realtime_file_streams.discard(lease)
        lease.done.set_result(None)
        actor._model_state = "ready"
        gate.set()
        stream_b = await asyncio.wait_for(task_b, timeout=1.0)
        assert async_chat_spy.await_count == 1
        assert "inference_execution_handle" not in async_chat_spy.await_args.kwargs
    finally:
        if task_b is not None:
            if not task_b.done():
                task_b.cancel()
            await asyncio.gather(task_b, return_exceptions=True)
        if stream_b is not None:
            if type(stream_b).__name__ == "IteratorWrapper" and type(
                stream_b
            ).__module__.startswith("xoscar"):
                stream_b._gc_destroy = False
                stream_b._actor_ref = actor
                await stream_b.destroy()
        kv_blocked = getattr(actor, "_kv_blocked", None)
        if isinstance(kv_blocked, dict):
            for timer in list(kv_blocked.values()):
                cancel = getattr(timer, "cancel", None)
                if callable(cancel):
                    cancel()
            kv_blocked.clear()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [True, False])
async def test_call_generation_forwards_request_id_and_filters_handle(supported):
    actor = ServingGeneration("old")
    target = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=supported),
        chat=AsyncMock(return_value="ok"),
    )
    kwargs = {
        "request_id": "public-id",
        "inference_execution_handle": "private-handle",
    }
    expected = {"request_id": "public-id"}
    if supported:
        expected["inference_execution_handle"] = "private-handle"
    assert await actor._call_generation(target, "chat", (), kwargs, None) == "ok"
    target.supports_execution_handle.assert_awaited_once()
    target.chat.assert_awaited_once_with(**expected)
    assert kwargs == {
        "request_id": "public-id",
        "inference_execution_handle": "private-handle",
    }


@pytest.mark.asyncio
async def test_supported_target_done():
    from .test_model_reload import make_actor

    request_id = "kv-f2-supported-target-done"
    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-f2-replica"
    actor._model_state = "ready"
    actor._model._kv_handoff = True
    target = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=True),
        abort_request=AsyncMock(return_value="DONE"),
    )
    request = _KVRequest(
        request_id=request_id,
        pending_stream_id=None,
        target=target,
        execution_handle="trusted-handle",
    )
    actor._kv_requests = {request_id: request}
    try:
        result = await actor.abort_request(
            request_id,
            execution_handle="trusted-handle",
            block_duration=30,
        )
        assert result == "DONE"
        target.supports_execution_handle.assert_awaited_once()
        target.abort_request.assert_awaited_once_with(
            request_id,
            30,
            pending_stream_id=None,
            execution_handle="trusted-handle",
        )
        timer = actor._kv_blocked[request_id]
        assert not timer.cancelled()
        remaining = timer.when() - asyncio.get_running_loop().time()
        assert 29 <= remaining <= 31
    finally:
        for timer in actor.__dict__.get("_kv_blocked", {}).values():
            timer.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial_duration", "retry_duration"), [(0, 30), (30, 0), (30, 30)]
)
async def test_abort_live_target_none_request_retains_kv_handoff_for_stale_handle(
    initial_duration, retry_duration
):
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "replica-model-uid"
    actor._kv_blocked = {}
    actor._model.abort_request = AsyncMock(return_value="DONE")
    finishes = []
    tasks = []

    async def start_live_request(request_id):
        registered = asyncio.get_running_loop().create_future()
        finish = asyncio.Event()

        async def run_request():
            registered.set_result(actor._add_running_task(request_id))
            await finish.wait()

        task = asyncio.create_task(run_request())
        finishes.append(finish)
        tasks.append(task)
        await asyncio.wait(
            {registered, task}, timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        assert registered.done()
        return registered.result(), task

    try:
        request_id = "engine-done-request"
        handle, _ = await start_live_request(request_id)
        request = _KVRequest(
            request_id=request_id,
            pending_stream_id=None,
            target=None,
            execution_handle=handle,
        )
        actor._kv_requests = {request_id: request}
        actor._model._kv_handoff = True
        result = await ModelActor.abort_request(
            actor, request_id, block_duration=initial_duration
        )
        assert result == "DONE"
        actor._model.abort_request.assert_awaited_once_with(request_id)
        assert actor._kv_requests.get(request_id) is request
        await asyncio.sleep(0)
        assert tasks[0].cancelled() or tasks[0].done()

        timer_identity = actor._kv_blocked.get(request_id)
        sentinel_identity = actor._running_tasks.get(request_id)
        if initial_duration > 0:
            assert timer_identity is not None
            assert not timer_identity.cancelled()
        else:
            assert timer_identity is None
        if sentinel_identity is not None and sentinel_identity is not tasks[0]:
            assert isinstance(sentinel_identity, asyncio.Task)
            assert sentinel_identity.get_name() == actor._CANCEL_TASK_NAME
            assert not sentinel_identity.cancelled()

        retry = await ModelActor.abort_request(
            actor,
            request_id,
            block_duration=retry_duration,
            execution_handle=handle,
        )
        assert retry == "NO_OP"
        actor._model.abort_request.assert_awaited_once_with(request_id)
        assert actor._kv_requests.get(request_id) is request
        assert actor._running_tasks.get(request_id) is sentinel_identity
        assert actor._kv_blocked.get(request_id) is timer_identity
        if timer_identity is not None:
            assert not timer_identity.cancelled()
        if sentinel_identity is not None and sentinel_identity is not tasks[0]:
            assert not sentinel_identity.cancelled()
    finally:
        for finish in finishes:
            finish.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for timer in actor._kv_blocked.values():
            timer.cancel()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.asyncio
async def _cancel_running_cancel_tasks(actor) -> None:
    cancel_tasks = [
        task
        for task in actor._running_tasks.values()
        if task is not asyncio.current_task()
        and task.get_name() == actor._CANCEL_TASK_NAME
    ]
    for task in cancel_tasks:
        task.cancel()
    await asyncio.gather(*cancel_tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_duration", [0, 30])
async def test_parked_abort_preserves_existing_sentinel(retry_duration):
    from .test_model_reload import make_actor

    request_id = "kv-parked-sentinel"
    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-parked-sentinel-replica"
    actor._model_state = "ready"
    actor._model._kv_handoff = True
    engine_abort = AsyncMock(return_value="NO_OP")
    actor._model.abort_request = engine_abort
    request = _KVRequest(
        request_id, None, None, lease=None, execution_handle="trusted-handle"
    )
    actor._kv_requests = {request_id: request}
    actor._kv_blocked = {}
    try:
        actor._cancel_running_task(request_id, block_duration=30)
        sentinel = actor._running_tasks[request_id]
        result = await actor.abort_request(
            request_id, block_duration=retry_duration, execution_handle="wrong-handle"
        )
        assert result == "NO_OP"
        assert request.cancelled is False
        assert actor._running_tasks[request_id] is sentinel
        assert sentinel.cancelling() == 0
        engine_abort.reset_mock()
        result = await actor.abort_request(
            request_id, block_duration=30, execution_handle="trusted-handle"
        )
        assert result == "DONE"
        assert request.cancelled is True
        engine_abort.assert_not_called()
        assert actor._running_tasks[request_id] is sentinel
        timer = actor._kv_blocked[request_id]
        result = await actor.abort_request(
            request_id, block_duration=retry_duration, execution_handle="trusted-handle"
        )
        assert result == "NO_OP"
        assert actor._running_tasks[request_id] is sentinel
        assert actor._kv_blocked[request_id] is timer
    finally:
        for timer in actor._kv_blocked.values():
            timer.cancel()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_result", ["NO_OP", "NOT_FOUND"])
@pytest.mark.parametrize("retry_duration", [0, 30])
async def test_leased_abort_preserves_existing_sentinel(engine_result, retry_duration):
    from .test_model_reload import make_actor

    request_id = "kv-leased-abort-sentinel"
    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-leased-abort-sentinel-replica"
    actor._model_state = "ready"
    actor._model._kv_handoff = True
    engine_abort = AsyncMock(return_value=engine_result)
    actor._model.abort_request = engine_abort
    request = _KVRequest(
        request_id, None, None, lease="uid", execution_handle="trusted-handle"
    )
    actor._kv_requests = {request_id: request}
    actor._kv_blocked = {}
    try:
        actor._cancel_running_task(request_id, block_duration=30)
        sentinel = actor._running_tasks[request_id]
        result = await actor.abort_request(
            request_id,
            block_duration=retry_duration,
            execution_handle="trusted-handle",
        )
        assert result == engine_result
        engine_abort.assert_awaited_once_with(request_id)
        assert request.cancelled is False
        assert request_id not in actor._kv_blocked
        assert actor._running_tasks[request_id] is sentinel
        assert sentinel.cancelling() == 0
    finally:
        for timer in actor._kv_blocked.values():
            timer.cancel()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.parametrize("limit", [3, float("inf")])
async def test_kv_request_id_follows_the_stream_across_cutovers(limit):
    from ..exceptions import RequestIdConflictError

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, second, third = [
            await xo.create_actor(
                TrackedKVGeneration,
                name,
                limit=limit,
                uid=name,
                address=pool.external_address,
            )
            for name in ("old", "new", "last")
        ]

        async def close(stream):
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(anchor, stream)

        for target in (second, third):
            async with AsyncExitStack() as stack:
                stream = await anchor.chat(stream=True, request_id="same")
                stack.push_async_callback(close, stream)
                await anext(stream)
                await anchor.commit_model_generation(target, "upgrade", True, "cache")
                for streaming in (False, True):
                    with pytest.raises(
                        RequestIdConflictError, match="Duplicate request id: same"
                    ):
                        duplicate = await anchor.generate(
                            stream=streaming, request_id="same"
                        )
                        if streaming:
                            stack.push_async_callback(close, duplicate)
                assert (await anext(stream)).endswith(":1")
            await _wait_for_retirement(anchor)
            assert await anchor.chat(request_id="same") == target.uid.decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("forwarded", [False, True])
async def test_pending_disconnect_cannot_abort_reused_kv_request_id(forwarded):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, second, third = [
            await xo.create_actor(
                TrackedKVGeneration,
                name,
                limit=3,
                uid=name,
                address=pool.external_address,
            )
            for name in ("old", "new", "last")
        ]
        if forwarded:
            await anchor.commit_model_generation(second, "first", True, "cache")
            await _wait_for_retirement(anchor)

        async def start(token):
            stream = await anchor.chat(
                stream=True, request_id="same", raw_params={"_pending_stream_id": token}
            )
            stream._gc_destroy = False
            return stream

        async def close(stream):
            await stream.destroy()
            await _release_model_stream(anchor, stream)

        first = await start("A")
        try:
            await anchor.commit_model_generation(third, "next", True, "cache")
            assert await anchor.abort_request("same", block_duration=0) == "DONE"
            second_stream = await start("B")
        finally:
            await close(first)
        try:
            assert await anchor.abort_request("same", pending_stream_id="A") == "NO_OP"
            assert await anext(second_stream) == "last:0"
            assert (
                await anchor.abort_request(
                    "same", block_duration=0, pending_stream_id="B"
                )
                == "DONE"
            )
            with pytest.raises(StopAsyncIteration):
                await anext(second_stream)
        finally:
            await close(second_stream)
        await _wait_for_retirement(anchor)
        assert await anchor.chat(request_id="same") == "last"


@pytest.mark.asyncio
@pytest.mark.parametrize("forwarded", [False, True])
@pytest.mark.parametrize("limit", [1, float("inf")])
async def test_kv_stream_eof_allows_id_reuse_before_rest_cleanup(forwarded, limit):
    from ..exceptions import RequestIdConflictError

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, target = [
            await xo.create_actor(
                TrackedKVGeneration,
                name,
                limit=limit,
                uid=name,
                address=pool.external_address,
            )
            for name in ("old", "new")
        ]
        if forwarded:
            await anchor.commit_model_generation(target, "first", True, "cache")
        owner = target if forwarded else anchor
        first = await anchor.chat(stream=True, request_id="same")
        first._gc_destroy = False
        assert first._actor_ref.address == owner.address
        assert first._actor_ref.uid == owner.uid
        assert len([chunk async for chunk in first]) == 3
        assert await owner.generation_serve_count() == 0
        second = await anchor.chat(stream=True, request_id="same")
        second._gc_destroy = False
        try:
            await _release_model_stream(anchor, first)
            await _release_model_stream(anchor, first)
            assert await owner.generation_serve_count() == 1
            with pytest.raises(RequestIdConflictError, match="Duplicate"):
                await anchor.chat(request_id="same")
            assert (await anext(second)).endswith(":0")
        finally:
            await second.destroy()
            await _release_model_stream(anchor, second)
        assert await owner.generation_serve_count() == 0


@pytest.mark.asyncio
async def test_duplicate_kv_cleanup_waits_for_native_close():
    from .test_request_tracking import _start, _streaming_actor

    actor, _, _ = _streaming_actor("chat", native=True)
    actor._model._kv_handoff = True
    closing, resume = asyncio.Event(), asyncio.Event()

    async def chunks():
        try:
            yield {"choices": []}
        finally:
            closing.set()
            await resume.wait()

    actor._model.async_chat = AsyncMock(return_value=chunks())
    stream = await _start(actor, "chat")
    await anext(stream)
    destroy = asyncio.create_task(stream.destroy())
    try:
        await asyncio.wait_for(closing.wait(), 2)
        await actor.__xoscar_destroy_generator__(stream._uid)
        await actor.decrease_serve_count()
        assert actor._serve_count == 1
        actor.record_metrics.side_effect = xo.ServerClosed("worker unavailable")
    finally:
        resume.set()
        await destroy
    assert actor._serve_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_first", [False, True])
async def test_mixed_rest_cleanup_cannot_take_another_kv_slot(legacy_first):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, owner, new = [
            await xo.create_actor(
                TrackedKVGeneration,
                name,
                limit=2,
                uid=name,
                address=pool.external_address,
            )
            for name in ("anchor", "old", "new")
        ]
        await anchor.commit_model_generation(owner, "first", True, "cache")
        await _wait_for_retirement(anchor)
        exact = await anchor.chat(stream=True, request_id="A")
        legacy = await anchor.chat(stream=True, request_id="B")
        for stream in (exact, legacy):
            stream._gc_destroy = False
            assert len([item async for item in stream]) == 3
        if legacy_first:
            await owner.decrease_serve_count()
        await _release_model_stream(anchor, exact)
        if not legacy_first:
            await owner.decrease_serve_count()
        assert await owner.generation_serve_count() == 0
        assert await anchor.reserve_chat_request("one")
        assert await anchor.reserve_chat_request("two")
        for key in ("one", "two"):
            await anchor.release_chat_reservation(key)
        await anchor.commit_model_generation(new, "second", True, "cache")
        await _wait_for_retirement(anchor)
        assert (await new.get_reload_status())["reclaims"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("forwarded", [False, True])
@pytest.mark.parametrize("abort", [False, True])
async def test_kv_retirement_survives_lost_rest_cleanup(forwarded, abort):
    from ...api.restful_api import _finish_model_stream_cleanup

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, owner, new = [
            await xo.create_actor(
                TrackedKVGeneration,
                name,
                limit=1,
                uid=name,
                address=pool.external_address,
            )
            for name in ("anchor", "old", "new")
        ]
        if forwarded:
            await anchor.commit_model_generation(owner, "first", True, "cache")
            await _wait_for_retirement(anchor)
        stream = await anchor.chat(stream=True, request_id="old")
        stream._gc_destroy = False
        await anext(stream)
        await anchor.commit_model_generation(new, "switch", True, "cache")
        if abort:
            # An explicitly aborted client can stay backpressured forever.
            assert await anchor.abort_request("old", block_duration=0) == "DONE"
            assert await anchor.chat(request_id="next") == "new"
            await _wait_for_retirement(anchor)
            assert (await new.get_reload_status())["reclaims"] == 1
            return
        assert len([item async for item in stream]) == 2
        # The RPC fails before reaching the actor. No REST retry is possible.
        stream._actor_ref = SimpleNamespace(
            __xoscar_destroy_generator__=AsyncMock(),
            decrease_serve_count=AsyncMock(
                side_effect=xo.ServerClosed("lost before send")
            ),
        )
        stream._xinference_kv_anchor = stream._actor_ref
        await _finish_model_stream_cleanup(
            abort_controller=None,
            interrupted=False,
            observed_iterator=stream,
            model_iterator=stream,
            model=anchor,
            request_id="old",
            kind="chat",
        )
        stream._actor_ref.decrease_serve_count.assert_awaited_once_with(
            kv_lease=stream._uid
        )
        assert await anchor.chat(request_id="next") == "new"
        await _wait_for_retirement(anchor)
        assert (await new.get_reload_status())["reclaims"] == 1


class DelayedCompletionMetrics(TrackedKVGeneration):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reporting = asyncio.Event()
        self.resume = asyncio.Event()

    async def record_metrics(self, name, op, kwargs):
        if name == "model_serve_count" and kwargs["value"] == 0:
            self.reporting.set()
            await self.resume.wait()

    async def wait_for_metrics(self):
        await self.reporting.wait()

    def resume_metrics(self):
        self.resume.set()


@pytest.mark.asyncio
async def test_private_kv_lender_returns_eof_before_metrics_reply():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, owner, new = [
            await xo.create_actor(
                cls, name, limit=1, uid=name, address=pool.external_address
            )
            for cls, name in (
                (TrackedKVGeneration, "anchor"),
                (DelayedCompletionMetrics, "old"),
                (TrackedKVGeneration, "new"),
            )
        ]
        await anchor.commit_model_generation(owner, "first", True, "cache")
        await _wait_for_retirement(anchor)
        stream = await anchor.chat(stream=True, request_id="old")
        stream._gc_destroy = False
        for _ in range(3):
            await anext(stream)
        await anchor.commit_model_generation(new, "second", True, "cache")
        eof = asyncio.ensure_future(anext(stream, None))
        try:
            await asyncio.wait_for(owner.wait_for_metrics(), 2)
            await _wait_for_retirement(anchor)
            assert eof.done() and await eof is None
            assert (await new.get_reload_status())["reclaims"] == 1
        finally:
            await owner.resume_metrics()
            await eof


@pytest.mark.asyncio
async def test_bound_kv_abort_frees_capacity_without_another_iterator_rpc():
    from .test_request_tracking import _streaming_actor

    actor, closed, _ = _streaming_actor("chat", native=True)
    actor._model._kv_handoff = True
    actor._request_limits = 1
    release = AsyncMock()
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=release)
    stream = await actor.__on_receive__(
        ("chat", 0, ("hello", {"stream": True}), {"request_id": "bound"})
    )
    stream._actor_ref = actor
    stream._gc_destroy = False
    await anext(stream)
    assert await actor.abort_request("bound", block_duration=0) == "DONE"
    assert closed.is_set()
    assert actor.generation_serve_count() == 0
    release.assert_awaited_once_with(actor.uid, stream._uid)
    assert actor._can_accept_chat_request()
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    release.assert_awaited_once()


@pytest.mark.asyncio
async def test_bound_kv_abort_requires_matching_execution_handle():
    from .test_request_tracking import _streaming_actor

    actor, closed, _ = _streaming_actor("chat", native=True)
    actor._model._kv_handoff = True
    actor._request_limits = 1
    release = AsyncMock()
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=release)
    handle = "exec-handle"
    stream = await actor.__on_receive__(
        (
            "chat",
            0,
            ("hello", {"stream": True}),
            {"request_id": "bound", "inference_execution_handle": handle},
        )
    )
    stream._actor_ref = actor
    stream._gc_destroy = False
    await anext(stream)
    assert actor._kv_requests["bound"].execution_handle == handle
    assert (
        await actor.abort_request("bound", block_duration=0, execution_handle="wrong")
        == "NO_OP"
    )
    assert not closed.is_set()
    assert release.await_count == 0
    assert (
        await actor.abort_request("bound", block_duration=0, execution_handle=handle)
        == "DONE"
    )
    assert closed.is_set()
    release.assert_awaited_once_with(actor.uid, stream._uid)


class ParserGeneration(TrackedKVGeneration):
    reload = ModelActor.reload

    async def validate_reload(self, config):
        self._model.reload = MagicMock()
        self._model._is_hot_patch = lambda patch: True
        return config


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, float("inf")])
@pytest.mark.parametrize("disconnect", [None, "abort", "cancel"])
async def test_forwarded_chat_waits_for_parser_reload_before_charging_slot(
    disconnect, limit
):
    from ..exceptions import RequestIdConflictError

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, target = [
            await xo.create_actor(
                ParserGeneration,
                name,
                limit=limit,
                uid=name,
                address=pool.external_address,
            )
            for name in ("old", "new")
        ]
        await anchor.commit_model_generation(target, "first", True, "cache")
        stream = await anchor.chat(stream=True)
        try:
            assert await anext(stream) == "new:0"
            reload_task = asyncio.create_task(
                anchor.reload({"reasoning_content": True}, 3)
            )
            for _ in range(100):
                if (await target.get_reload_status()).get("stage") == "draining":
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("Parser reload did not start draining")
            request_id = uuid.uuid4().hex
            queued = asyncio.create_task(
                anchor.chat(
                    stream=bool(disconnect),
                    request_id=request_id,
                    raw_params={"_pending_stream_id": "attempt"},
                )
            )
            await asyncio.sleep(0.05)
            assert not queued.done()
            assert (
                await anchor.abort_request(request_id, pending_stream_id="stale")
                == "NO_OP"
            )
            if disconnect:
                await anchor.abort_request(
                    request_id, pending_stream_id="attempt", block_duration=0
                )
            if disconnect == "cancel":
                # SSE joins its cancelled task while the older stream is still live.
                queued.cancel()
                done, _ = await asyncio.wait({queued}, timeout=1)
                assert done
        finally:
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(anchor, stream)
        assert not await reload_task
        if disconnect:
            error = (
                asyncio.CancelledError
                if disconnect == "cancel"
                else RequestIdConflictError
            )
            with pytest.raises(error):
                await asyncio.wait_for(queued, 2)
            assert await target.generation_serve_count() == 0
            assert await anchor.chat(request_id=request_id) == "new"
        else:
            assert await asyncio.wait_for(queued, 2) == "new"


@pytest.mark.asyncio
async def test_local_stream_slot_is_free_before_anchor_release_returns():
    target = KVGeneration("new", limit=1)

    async def release(key, lease):
        assert lease == stream._uid
        # A second connection can deliver the next request before the reply.
        assert await target.chat() == "new"

    target._kv_slot_owner = SimpleNamespace(release_generation_slot=release)
    stream = await target.chat(stream=True)
    stream._gc_destroy = False
    await target.__xoscar_destroy_generator__(stream._uid)
    # A retained REST process uses the original no-argument RPC.
    await target.decrease_serve_count()
    assert target.generation_serve_count() == 0


class LossySlotGeneration(KVGeneration):
    async def generation_ready(self, slot_owner=None):
        capacity = await super().generation_ready(slot_owner)
        if slot_owner is None:
            return capacity
        self._model.abort_request = AsyncMock(return_value="DONE")
        self.attempts = 0
        self.connected = self.name != "disconnected"

        async def release(key, *leases):
            self.attempts += 1
            if not self.connected or (self.name == "before" and self.attempts == 1):
                raise xo.ServerClosed("Request lost")
            await slot_owner.release_generation_slot(key, *leases)
            if self.name == "after" and self.attempts == 1:
                raise ConnectionResetError("Reply lost")

        self._kv_slot_owner = SimpleNamespace(release_generation_slot=release)
        return capacity

    def reconnect(self):
        self.connected = True

    def get_reload_status(self):
        return {**super().get_reload_status(), "attempts": self.attempts}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,limit", [("before", 1), ("after", 2)])
async def test_kv_slot_retry_only_releases_the_finished_stream(failure, limit):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor = await xo.create_actor(
            KVGeneration,
            "anchor",
            limit=limit,
            uid="anchor",
            address=pool.external_address,
        )
        target = await xo.create_actor(
            LossySlotGeneration,
            failure,
            limit=limit,
            uid="target",
            address=pool.external_address,
        )
        await anchor.commit_model_generation(target, "first", True, "cache")
        streams = [await anchor.chat(stream=True) for _ in range(limit)]
        try:
            closed = streams.pop()
            closed._gc_destroy = False
            await closed.destroy()
            await _release_model_stream(anchor, closed)
            assert (await target.get_reload_status())["attempts"] == 2
            # Replaying the REST cleanup must also leave the other stream intact.
            await _release_model_stream(anchor, closed)
            assert await target.generation_serve_count() == limit - 1
            assert await anchor.chat() == failure
            assert await anchor.reserve_chat_request("available")
            assert not await anchor.reserve_chat_request("extra")
            await anchor.release_chat_reservation("available")
            if streams:
                assert await anext(streams[0]) == "after:0"
        finally:
            for stream in streams:
                stream._gc_destroy = False
                await stream.destroy()
                await _release_model_stream(anchor, stream)
        assert await target.generation_serve_count() == 0


@pytest.mark.asyncio
async def test_kv_drain_waits_for_aborted_stream_and_unconfirmed_release():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, old, new = [
            await xo.create_actor(cls, name, uid=name, address=pool.external_address)
            for cls, name in (
                (KVGeneration, "anchor"),
                (LossySlotGeneration, "disconnected"),
                (KVGeneration, "new"),
            )
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await _wait_for_retirement(anchor)
        stream = await anchor.chat(stream=True, request_id="aborted")
        stream._gc_destroy = False
        try:
            await anext(stream)
            await anchor.commit_model_generation(new, "second", True, "cache")
            assert await anchor.abort_request("aborted", block_duration=0) == "DONE"
            await stream.destroy()
            assert await new.get_chat_routing_load() == 0
            assert await anchor.get_chat_routing_load() != 0
            await _release_model_stream(anchor, stream)
            assert await old.generation_serve_count() == 1
            assert await anchor.get_chat_routing_load() != 0
            assert await anchor.chat() == "new"
        finally:
            await old.reconnect()
        await _wait_for_retirement(anchor)
        assert (await new.get_reload_status())["reclaims"] == 1
        assert await anchor.get_chat_routing_load() == 0


@pytest.mark.asyncio
async def test_kv_routing_counts_unlimited_unary_calls_during_retirement():
    class HeldUnary(KVGeneration):
        def hold_calls(self):
            self.gate = asyncio.Event()

        def release_calls(self):
            self.gate.set()

        @request_limit
        async def chat(self, request_id=None):
            await self.gate.wait()
            return self.name

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, old, new = [
            await xo.create_actor(
                cls, name, limit=float("inf"), uid=name, address=pool.external_address
            )
            for cls, name in (
                (KVGeneration, "anchor"),
                (HeldUnary, "old"),
                (KVGeneration, "new"),
            )
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await _wait_for_retirement(anchor)
        await old.hold_calls()
        calls = asyncio.gather(anchor.chat(request_id="one"), anchor.chat())
        try:

            async def admitted():
                while await old.generation_serve_count() != 2:
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(admitted(), 2)
            assert await anchor.get_chat_routing_load() == 2
            await anchor.commit_model_generation(new, "second", True, "cache")
            assert await anchor.get_chat_routing_load() == 2
            assert (await anchor.get_chat_routing_cost())[0] == 2
            assert (await anchor.get_chat_prefill_load())[0] == 2
        finally:
            await old.release_calls()
            assert await calls == ["old", "old"]
        await _wait_for_retirement(anchor)
        assert await anchor.get_chat_routing_load() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [3, float("inf")])
async def test_kv_routing_probes_count_both_generations(limit):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, old, new = [
            await xo.create_actor(
                KVGeneration, name, limit=limit, uid=name, address=pool.external_address
            )
            for name in ("anchor", "old", "next")
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await _wait_for_retirement(anchor)
        streams = []
        try:
            for i in range(2):
                streams.append(await anchor.chat(stream=True, request_id=f"old-{i}"))
            await anchor.commit_model_generation(new, "second", True, "cache")
            assert await new.get_chat_routing_load() == 0
            assert await anchor.get_chat_routing_cost() == (2, (0.5, 1.0))
            assert await anchor.get_chat_prefill_load() == (
                2,
                {"pending_prefill_tokens": 4},
                None,
            )
            assert await anchor.get_chat_routing_load() == 2
            streams.append(await anchor.chat(stream=True, request_id="live"))
            load = None if limit == 3 else 3
            assert await anchor.get_chat_routing_load() == load
            assert await anchor.get_chat_prefill_load(include_timings=True) == (
                load,
                {"pending_prefill_tokens": 4},
                (0.5, 1.0),
            )
        finally:
            for stream in streams:
                stream._gc_destroy = False
                await stream.destroy()
                await _release_model_stream(anchor, stream)
        await _wait_for_retirement(anchor)
        assert await anchor.get_chat_routing_load() == 0


@pytest.mark.asyncio
async def test_kv_reservation_uses_published_capacity_and_forwarded_slots():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, target = [
            await xo.create_actor(
                KVGeneration,
                name,
                limit=4,
                capacity=capacity,
                uid=name,
                address=pool.external_address,
            )
            for name, capacity in (("old", 4), ("new", 2))
        ]
        await anchor.commit_model_generation(target, "first", True, "cache")
        stream = await anchor.chat(stream=True)
        try:
            assert await anchor.reserve_chat_request("first")
            assert not await anchor.reserve_chat_request("second")
        finally:
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(anchor, stream)
        assert await anchor.reserve_chat_request("second")
        for key in ("first", "second"):
            await anchor.release_chat_reservation(key)


class DelayedStreamReply(TrackedKVGeneration):
    async def __on_receive__(self, message):
        result = await super().__on_receive__(message)
        if message[0] == "chat":
            self.ready.set()
            await self.resume.wait()
        return result

    async def record_metrics(self, name, *args):
        if name == "model_request_total" and self.hold_registration:
            self.ready.set()
            await self.resume.wait()

    def hold_reply(self, registration=False):
        self.hold_registration = registration
        self.ready, self.resume = asyncio.Event(), asyncio.Event()

    async def wait_for_reply(self):
        await self.ready.wait()

    def release_reply(self):
        self.resume.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["registration", "reply", "cancel_call", "explicit"])
async def test_pending_disconnect_during_kv_iterator_reply(phase):
    from ..exceptions import RequestIdConflictError

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, target = [
            await xo.create_actor(
                cls, name, limit=1, uid=name, address=pool.external_address
            )
            for cls, name in (
                (TrackedKVGeneration, "anchor"),
                (DelayedStreamReply, "new"),
            )
        ]
        await anchor.commit_model_generation(target, "first", True, "cache")
        await target.hold_reply(registration=phase == "registration")
        pending = asyncio.create_task(
            anchor.chat(
                stream=True,
                request_id="same",
                raw_params={"_pending_stream_id": "token"},
            )
        )
        try:
            await asyncio.wait_for(target.wait_for_reply(), 2)
            assert await target.generation_serve_count() == 1
            assert (
                await anchor.abort_request(
                    "same",
                    pending_stream_id=None if phase == "explicit" else "token",
                    block_duration=0,
                )
                == "DONE"
            )
            if phase == "cancel_call":
                pending.cancel()
                await asyncio.sleep(0.02)
        finally:
            await target.release_reply()
        with pytest.raises((asyncio.CancelledError, RequestIdConflictError)):
            await asyncio.wait_for(pending, 2)
        assert await target.generation_serve_count() == 0
        assert await anchor.chat(request_id="same") == "new"


@pytest.mark.asyncio
async def test_kv_forwarded_iterator_in_transit_occupies_exactly_one_slot():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor, old, new = [
            await xo.create_actor(cls, name, uid=name, address=pool.external_address)
            for cls, name in (
                (KVGeneration, "anchor"),
                (DelayedStreamReply, "old"),
                (KVGeneration, "new"),
            )
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await anchor.begin_generation_reload("second", 1)
        await old.hold_reply()
        pending = asyncio.create_task(anchor.chat(stream=True))
        try:
            await asyncio.wait_for(old.wait_for_reply(), 2)
            assert await old.generation_serve_count() == 1
            await anchor.commit_model_generation(new, "second", True, "cache")
            assert await anchor.generate() == "new"
            assert await anchor.reserve_chat_request("one")
            assert not await anchor.reserve_chat_request("two")
            await anchor.release_chat_reservation("one")
        finally:
            await old.release_reply()
            stream = await pending
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(anchor, stream)
        await _wait_for_retirement(anchor)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["dead", "retiring", "superseded", None])
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
async def test_restore_rechecks_native_health_and_route_after_probe(
    failure, engine, monkeypatch
):
    actor = KVGeneration("old")
    actor._model._kv_retired = True
    actor._serve_count = 1
    actor._retiring_generations = [None]
    actor._serving_generation = SimpleNamespace(uid=b"new", address="new")
    actor._generation_operation_ids = {b"new": "upgrade"}
    actor._reload_status = {"operation_id": "upgrade", "status": "ready"}
    actor._start_generation_retirement = MagicMock()

    async def check_health():
        if failure == "dead":
            raise RuntimeError("EngineCore died")
        if failure == "retiring":
            actor._generation_retirement_started.add("initial")
        if failure == "superseded":
            actor._serving_generation = SimpleNamespace(uid=b"last", address="last")

    actor._model._weight_cache_engine = engine
    health = actor._model._engine.check_health
    if engine == "sglang":
        health = actor._model.check_kv_health = AsyncMock()
    health.side_effect = check_health
    wait_for = AsyncMock(wraps=xo.wait_for)
    monkeypatch.setattr(xo, "wait_for", wait_for)
    action = await actor.handle_generation_pool_exit("new")
    health.assert_awaited_once()
    if engine == "sglang":
        from ...model.llm.sglang.kv_handoff import health_timeout

        assert wait_for.await_args_list[0].kwargs["timeout"] > health_timeout()
    if failure:
        assert action == ("retiring" if failure == "superseded" else "recover")
        assert actor._serving_generation is not None and actor._model._kv_retired
        assert not actor._reload_status.get("restored")
    else:
        assert action == "restored"
        assert actor._serving_generation is None and not actor._model._kv_retired
        assert actor._reload_status["restored"]


class InterruptibleLender(KVGeneration):
    async def kv_overlap_operation(self, operation, payload=None):
        if operation == "lend":
            self.admission_entered.set()
            await self.admission_gate.wait()
            raise ValueError("offer rejected")
        return await super().kv_overlap_operation(operation, payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_lender", [True, False])
async def test_private_lender_failure_checks_exact_source_health(exit_lender):
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        private = await pool.append_sub_pool() if exit_lender else pool.external_address
        anchor, old, new = [
            await xo.create_actor(cls, name, uid=name, address=address)
            for cls, name, address in (
                (KVGeneration, "anchor", pool.external_address),
                (InterruptibleLender, "old", private),
                (KVGeneration, "new", pool.external_address),
            )
        ]
        await anchor.commit_model_generation(old, "first", True, "cache")
        await anchor.begin_generation_reload("second", 2)
        await old.hold_next_chat()
        pending = asyncio.ensure_future(
            anchor.replace_kv_generation(new, "second", "cache", old.uid)
        )
        await asyncio.wait_for(old.wait_for_pending_chat(), 3)
        if exit_lender:
            await pool.remove_sub_pool(private, force=True)
            with pytest.raises((xo.ServerClosed, ConnectionError, EOFError)):
                await asyncio.wait_for(pending, 5)
        else:
            await old.release_pending_chat()
            with pytest.raises(ValueError, match="offer rejected"):
                await asyncio.wait_for(pending, 5)
        await anchor.fail_generation_reload("second", "worker fallback")
        assert (await anchor.get_reload_status())["restored"] is not exit_lender
        assert (await new.get_reload_status())["engine_stopped"]


class FailedFenceGeneration(KVGeneration):
    kv_overlap_operation = ModelGenerationMixin.kv_overlap_operation

    def __init__(self, name):
        super().__init__(name)
        self._model._engine.engine_core = SimpleNamespace(
            call_utility_async=self.call_utility_async
        )

    async def call_utility_async(self, method, operation, payload):
        if operation == "lend":
            return {"fence_error": "rank timed out"}
        assert operation == "reclaim"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "return", "error", "timeout"])
async def test_retire_seals_prefixes_before_stopping_old_engine(mode):
    source = FailedFenceGeneration("source")
    events = []
    reply = asyncio.get_running_loop().create_future()

    async def utility(method, operation, payload):
        assert method == "xinference_kv_overlap"
        events.append(operation)
        if operation == "lend":
            return {} if mode == "legacy" else {"return_key": "01" * 32}
        if mode == "error":
            raise RuntimeError("EngineCore is exiting")
        if mode == "timeout":
            await reply

    source._model._engine.engine_core.call_utility_async = utility
    source._model._stop_engine = lambda: events.append("stop")
    await source.kv_overlap_operation("lend", "candidate")
    # Bound the test independently in case the retirement deadline is lost.
    await asyncio.wait_for(source.retire_generation_engine(), timeout=5)
    if mode == "timeout":
        assert reply.cancelled()
    assert events == (
        ["lend", "stop"] if mode == "legacy" else ["lend", "retire", "stop"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("forwarded", [False, True])
async def test_failed_source_fence_is_not_reported_as_restored(forwarded):
    from ...model.llm.weight_cache import ModelReloadError

    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        source, target = [
            await xo.create_actor(cls, name, uid=name, address=pool.external_address)
            for cls, name in (
                (FailedFenceGeneration, "source"),
                (KVGeneration, "target"),
            )
        ]
        anchor = source
        if forwarded:
            anchor = await xo.create_actor(
                KVGeneration, "anchor", uid="anchor", address=pool.external_address
            )
            await anchor.commit_model_generation(source, "first", True, "cache")
        await anchor.begin_generation_reload("upgrade", 2)
        with pytest.raises(
            ModelReloadError, match="terminating.*rank timed out"
        ) as exc:
            await anchor.replace_kv_generation(target, "upgrade", "cache", source.uid)
        assert not exc.value.restored
        await anchor.fail_generation_reload("upgrade", str(exc.value))
        status = await anchor.get_reload_status()
        assert status["status"] == "error" and status["restored"] is False
        assert (await target.get_reload_status())["engine_stopped"]


@pytest.mark.asyncio
@pytest.mark.parametrize("dead", [True, False])
@pytest.mark.parametrize("stage", ["ready", "identity", "lend", "accept", "commit"])
async def test_sglang_handoff_failure_checks_source_health(monkeypatch, dead, stage):
    from ...model.llm.sglang import kv_handoff
    from ...model.llm.weight_cache import ModelReloadError
    from .. import model_generation
    from .test_model_reload import make_actor, make_pipeline

    source = make_actor()
    source._model._weight_cache_engine = "sglang"
    source._model._kv_handoff = True
    source._model.check_kv_health = AsyncMock(
        side_effect=ConnectionError("source unreachable") if dead else None
    )
    _, worker = make_pipeline(source)
    uid = "test-replica"
    ref = worker._model_uid_to_model[uid]
    ref.model_generation_protocol = AsyncMock(return_value=1)
    ref.begin_generation_reload = source.begin_generation_reload
    ref.replace_kv_generation = source.replace_kv_generation
    ref.fail_generation_reload = AsyncMock(side_effect=source.fail_generation_reload)
    ref.kv_overlap_operation = source.kv_overlap_operation
    ref.check_generation_capacity = AsyncMock()
    snapshot = dict(
        generation_uid=source.uid,
        engine="sglang",
        kv_source="old",
        config={},
        cache={"directory": "/cache"},
    )
    ref.export_model_generation = AsyncMock(return_value=snapshot)
    del worker._replace_model_generation
    worker._supervisor_address = "supervisor"
    worker._model_uid_to_subpool_addresses = {}
    worker._append_sub_pool_protected = AsyncMock(return_value="pool")
    worker._main_pool = SimpleNamespace(remove_sub_pool=AsyncMock(), sub_processes={})
    monkeypatch.setattr(
        model_generation,
        "_prepare_generation_environment",
        AsyncMock(return_value=(sys.executable, {}, True)),
    )
    target = KVGeneration("target")
    target.load = target.wait_for_load = AsyncMock()
    monkeypatch.setattr(xo, "create_actor", AsyncMock(return_value=target))
    error = ConnectionError("lost reply") if dead else RuntimeError("handoff rejected")
    offer = {"target": target.name, "blocks": 2}
    operate = AsyncMock(side_effect=[None, error if stage == "lend" else offer, None])
    monkeypatch.setattr(kv_handoff, "operate", operate)
    if stage == "ready":
        target.generation_ready = AsyncMock(side_effect=error)
    elif stage == "identity":
        target.kv_overlap_operation = AsyncMock(side_effect=error)
    elif stage == "accept":
        target.kv_overlap_operation = AsyncMock(side_effect=[target.name, error])
    elif stage == "commit":
        source.commit_model_generation = AsyncMock(side_effect=error)
    with pytest.raises(
        ModelReloadError if dead else RuntimeError, match=str(error)
    ) as exc:
        await worker.reload_model(
            uid, {"max_running_requests": 8}, 30, operation_id="job"
        )
    source._model.check_kv_health.assert_awaited_once()
    assert target.stopped
    assert source.get_reload_status()["restored"] is not dead
    assert worker._model_uid_to_model_status[uid].model_state == (
        "error" if dead else "ready"
    )
    operations = [call.args[1] for call in operate.await_args_list]
    expected = ["reclaim"]  # Preflight clears any stale generation.
    if stage not in ("ready", "identity"):
        expected.append("lend")
    if not dead:
        expected.append("reclaim")
    assert operations == expected
    if dead:
        assert exc.value.restored is False
    else:
        assert exc.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize("died", [False, True])
async def test_lend_waits_for_live_engine_but_detects_lost_utility_reply(died):
    from ...model.llm.weight_cache import ModelReloadError

    source = FailedFenceGeneration("source")
    target = KVGeneration("target")
    core = source._model._engine.engine_core
    core.resources = SimpleNamespace(engine_dead=False)
    reply = asyncio.get_running_loop().create_future()
    started = asyncio.Event()

    async def lend(method, operation, payload):
        assert operation == "lend"
        started.set()
        return await reply

    core.call_utility_async = lend
    await source.begin_generation_reload("upgrade", 2)
    pending = asyncio.create_task(
        source.replace_kv_generation(target, "upgrade", "cache", source.uid)
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        if died:
            core.resources.engine_dead = True
            with pytest.raises(ModelReloadError, match="EngineCore died"):
                await asyncio.wait_for(pending, 2)
            assert reply.cancelled()
            assert source.get_reload_status()["restored"] is False
            assert target.stopped
        else:
            await asyncio.sleep(0.25)
            assert not pending.done()
            reply.set_result({"blocks": 2, "target": "target"})
            await pending
            assert source.get_reload_status()["status"] == "ready"
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await source.close_model_generations()


class DyingInitialGeneration(KVGeneration):
    @request_limit
    @xo.generator
    async def generate(self):
        from ...model.llm.vllm import utils

        @utils.vllm_check
        async def generate(model):
            async def chunks():
                yield "first"
                raise utils.VLLM_ENGINE_DEAD_ERRORS[0]("EngineCore died")

            return chunks()

        return await generate(self._model)


@pytest.mark.asyncio
async def test_retiring_initial_engine_death_keeps_anchor_and_successor(monkeypatch):
    from ...model.llm.vllm import utils

    exit_process = MagicMock()
    monkeypatch.setattr(utils, "os", SimpleNamespace(_exit=exit_process))
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as pool:
        anchor = await xo.create_actor(
            DyingInitialGeneration, "old", uid="old", address=pool.external_address
        )
        target = await xo.create_actor(
            KVGeneration, "new", uid="new", address=pool.external_address
        )
        stream = await anchor.generate()
        try:
            assert await anext(stream) == "first"
            await anchor.begin_generation_reload("upgrade")
            await anchor.replace_kv_generation(target, "upgrade", "cache", anchor.uid)
            with pytest.raises(RuntimeError, match="Retiring vLLM EngineCore died"):
                await anext(stream)
            exit_process.assert_not_called()
            assert await anchor.chat() == "new"
        finally:
            stream._gc_destroy = False
            await stream.destroy()
            await _release_model_stream(anchor, stream)
        await _wait_for_retirement(anchor)
        assert (await anchor.get_reload_status())["engine_stopped"]
        assert await anchor.chat() == "new"


@pytest.mark.asyncio
async def test_cutover_rpc_removes_unsupported_internal_handle_but_keeps_request_id():
    async with await xo.create_actor_pool("127.0.0.1", n_process=0) as target_pool:
        async with await xo.create_actor_pool("127.0.0.1", n_process=0) as source_pool:
            source = await xo.create_actor(
                ServingGeneration,
                "old",
                uid="model",
                address=source_pool.external_address,
            )
            target = await xo.create_actor(
                ServingGeneration,
                "new",
                uid="model",
                address=target_pool.external_address,
            )
            assert await source.chat() == "old"
            await source.commit_model_generation(target, "upgrade", True, "cache")
            assert (
                await source.chat(
                    request_id="public-id",
                    inference_execution_handle="private-handle",
                )
                == "new"
            )
            assert await target.get_last_request_id() == "public-id"
            assert await source.chat() == "new"


@pytest.mark.asyncio
async def test_abort_request_noop_preserves_existing_kv_block_timer():
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-f2-replica"
    target = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=True),
        abort_request=AsyncMock(return_value="NO_OP"),
    )
    request = _KVRequest(
        request_id="kv-f2",
        pending_stream_id=None,
        target=target,
        execution_handle="trusted-handle",
    )
    actor._kv_requests = {"kv-f2": request}
    actor._kv_blocked = {}
    actor._model_state = "ready"
    actor._model._kv_handoff = True

    timer = None
    try:
        result = await actor.abort_request(
            "kv-f2", block_duration=30, execution_handle="trusted-handle"
        )
        assert result == "NO_OP"
        target.abort_request.assert_awaited_once()
        assert (
            target.abort_request.await_args.kwargs.get("execution_handle")
            == "trusted-handle"
        )
        assert request.cancelled is True
        assert actor._kv_requests.get("kv-f2") is request
        assert "kv-f2" not in actor._kv_blocked

        timer = asyncio.get_running_loop().call_later(30, lambda: None)
        actor._kv_blocked["kv-f2"] = timer
        result2 = await actor.abort_request(
            "kv-f2", block_duration=0, execution_handle="trusted-handle"
        )
        assert result2 == "NO_OP"
        assert actor._kv_blocked.get("kv-f2") is timer

        trusted_kv_handle = "test-kv-reload-gate-trusted-handle"
        wrong_kv_handle = "test-kv-reload-gate-wrong-handle"

        kv_gate_request_id = "test-kv-reload-gate-request"
        kv_gate_request = _KVRequest(
            request_id=kv_gate_request_id,
            pending_stream_id=None,
            target=None,
            execution_handle=trusted_kv_handle,
        )
        actor._kv_requests[kv_gate_request_id] = kv_gate_request
        actor.__dict__["_kv_reload_gate"] = asyncio.Event()

        assert (
            await actor.abort_request(
                kv_gate_request_id,
                block_duration=0,
                execution_handle=trusted_kv_handle,
            )
            == "DONE"
        )
        assert kv_gate_request.cancelled is True

        wrong_kv_request_id = "test-kv-reload-gate-wrong-handle-request"
        wrong_kv_request = _KVRequest(
            request_id=wrong_kv_request_id,
            pending_stream_id=None,
            target=None,
            execution_handle=wrong_kv_handle,
        )
        actor._kv_requests[wrong_kv_request_id] = wrong_kv_request
        assert (
            await actor.abort_request(
                wrong_kv_request_id,
                block_duration=0,
                execution_handle=trusted_kv_handle,
            )
            == "NO_OP"
        )
        assert wrong_kv_request.cancelled is False

        before = target.abort_request.await_count
        mismatch = await actor.abort_request(
            "kv-f2", block_duration=0, execution_handle="wrong-handle"
        )
        assert mismatch == "NO_OP"
        assert target.abort_request.await_count == before
    finally:
        if timer is not None:
            timer.cancel()
        for pending_timer in list(getattr(actor, "_kv_blocked", {}).values()):
            pending_timer.cancel()


@pytest.mark.asyncio
async def test_abort_local_owner_none_target_done_blocks_before_running_task():
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-f3-replica"
    request = _KVRequest(
        request_id="kv-f3",
        pending_stream_id=None,
        target=None,
        execution_handle="trusted-handle",
    )
    actor._kv_requests = {"kv-f3": request}
    actor._kv_blocked = {}
    actor._model_state = "ready"
    actor._model._kv_handoff = True

    result = await actor.abort_request(
        "kv-f3", block_duration=30, execution_handle="trusted-handle"
    )

    assert result == "DONE"
    assert request.cancelled is True
    assert "kv-f3" in actor._kv_blocked
    assert "kv-f3" not in actor._running_tasks
    for pending_timer in actor._kv_blocked.values():
        pending_timer.cancel()


@pytest.mark.asyncio
async def test_matching_target_without_handle_support_is_noop():
    from .test_model_reload import make_actor

    request_id = "kv-f2-matching-target-no-handle-support"
    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-f2-replica"
    actor._model_state = "ready"
    actor._model._kv_handoff = True
    target = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=False),
        abort_request=AsyncMock(return_value="DONE"),
    )
    request = _KVRequest(
        request_id=request_id,
        pending_stream_id=None,
        target=target,
        execution_handle="trusted-handle",
    )
    actor._kv_requests = {request_id: request}
    try:
        result = await actor.abort_request(
            request_id,
            execution_handle="trusted-handle",
            block_duration=0,
        )
        assert result == "NO_OP"
        target.supports_execution_handle.assert_awaited_once()
        target.abort_request.assert_not_awaited()
        assert request.cancelled is False
        assert actor._kv_requests[request_id] is request
    finally:
        actor._kv_requests.clear()


@pytest.mark.asyncio
async def test_abort_request_omits_unpassed_execution_handle_and_pending_stream_id():
    from .test_model_reload import make_actor

    request_id = "kv-f2-omitted-optionals"
    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "kv-f2-replica"
    actor._model_state = "ready"
    actor._model._kv_handoff = True
    target = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=True),
        abort_request=AsyncMock(return_value="NO_OP"),
    )
    request = _KVRequest(
        request_id=request_id,
        pending_stream_id=None,
        target=target,
        execution_handle="trusted-handle",
    )
    actor._kv_requests = {request_id: request}
    try:
        result = await actor.abort_request(request_id, block_duration=0)
        assert result == "NO_OP"
        target.abort_request.assert_awaited_once()
        _, kwargs = target.abort_request.await_args
        assert "execution_handle" not in kwargs
        assert kwargs.get("pending_stream_id") is None
        assert request.cancelled is True
    finally:
        actor._kv_requests.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine_result, block_duration, expect_timer",
    [
        ("DONE", 30, True),
        ("NO_OP", 30, True),
        ("NOT_FOUND", 30, True),
        ("DONE", 0, False),
    ],
)
async def test_abort_engine_result_controls_kv_block_timer(
    engine_result, block_duration, expect_timer
):
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "replica-model-uid"
    actor._kv_blocked = {}
    actor._model.abort_request = AsyncMock(return_value=engine_result)
    finishes = []
    tasks = []

    async def start_live_request(request_id):
        registered = asyncio.get_running_loop().create_future()
        finish = asyncio.Event()

        async def run_request():
            registered.set_result(actor._add_running_task(request_id))
            await finish.wait()

        task = asyncio.create_task(run_request())
        finishes.append(finish)
        tasks.append(task)
        await asyncio.wait(
            {registered, task},
            timeout=3,
            return_when=asyncio.FIRST_COMPLETED,
        )
        assert registered.done()
        return registered.result(), task

    try:
        request_id = "engine-done-request"
        handle, _ = await start_live_request(request_id)
        result = await ModelActor.abort_request(
            actor,
            request_id,
            execution_handle=handle,
            block_duration=block_duration,
        )
        assert result == "DONE"
        if expect_timer:
            timer = actor._kv_blocked[request_id]
            assert not timer.cancelled()
            remaining = timer.when() - asyncio.get_running_loop().time()
            assert 29 <= remaining <= 31
        else:
            assert request_id not in actor._kv_blocked
    finally:
        for finish in finishes:
            finish.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for timer in actor._kv_blocked.values():
            timer.cancel()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_result", ["DONE", "NO_OP", "NOT_FOUND"])
async def test_abort_live_target_none_request_cancels_registered_task(engine_result):
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "replica-model-uid"
    actor._kv_blocked = {}
    actor._model.abort_request = AsyncMock(return_value=engine_result)
    finishes = []
    tasks = []

    async def start_live_request(request_id):
        registered = asyncio.get_running_loop().create_future()
        finish = asyncio.Event()

        async def run_request():
            registered.set_result(actor._add_running_task(request_id))
            await finish.wait()

        task = asyncio.create_task(run_request())
        finishes.append(finish)
        tasks.append(task)
        await asyncio.wait(
            {registered, task}, timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        assert registered.done()
        return registered.result(), task

    try:
        request_id = "engine-done-request"
        handle, _ = await start_live_request(request_id)
        request = _KVRequest(
            request_id=request_id,
            pending_stream_id=None,
            target=None,
            execution_handle=handle,
        )
        actor._kv_requests = {request_id: request}
        result = await ModelActor.abort_request(
            actor, request_id, block_duration=30, execution_handle=handle
        )
        assert result == "DONE"
        actor._model.abort_request.assert_awaited_once_with(request_id)
        timer = actor._kv_blocked[request_id]
        assert not timer.cancelled()
        remaining = timer.when() - asyncio.get_running_loop().time()
        assert 29 <= remaining <= 31
        assert request.cancelled is True
        await asyncio.sleep(0)
        assert tasks[0].cancelled() or tasks[0].done()
        if engine_result in ("NO_OP", "NOT_FOUND"):
            cancel_sentinel = actor._running_tasks[request_id]
            assert isinstance(cancel_sentinel, asyncio.Task)
            assert cancel_sentinel.get_name() == actor._CANCEL_TASK_NAME
            retry = await ModelActor.abort_request(
                actor, request_id, block_duration=0, execution_handle=handle
            )
            assert retry in ("NO_OP", "NOT_FOUND")
            assert actor._kv_blocked[request_id] is timer
            assert not timer.cancelled()
    finally:
        for finish in finishes:
            finish.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for timer in actor._kv_blocked.values():
            timer.cancel()
        await _cancel_running_cancel_tasks(actor)


@pytest.mark.parametrize("handoff", [True, False])
@pytest.mark.parametrize("request_key", ["request_id", "_priority_request_id"])
@pytest.mark.parametrize("post_wait_state", ["ready", "error", "reloading"])
@pytest.mark.asyncio
async def test_reload_admission_kv_abort_matches_execution_handle(
    handoff, request_key, post_wait_state
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ..exceptions import RequestIdConflictError
    from .test_request_tracking import _streaming_actor

    actor, _closed, _entered = _streaming_actor("chat", native=True)
    real_async_chat = actor._model.async_chat
    async_chat_spy = AsyncMock(wraps=real_async_chat)
    actor._model.async_chat = async_chat_spy
    actor._model._kv_handoff = handoff
    actor._request_limits = 1
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=AsyncMock())
    gate = asyncio.Event()
    actor._reload_admission = gate
    actor._model_state = "reloading"
    request_id = "reload-bound"
    handle = "exec-handle"
    payload = (
        "chat",
        0,
        ("hello", {"stream": True}),
        {request_key: request_id, "inference_execution_handle": handle},
    )
    task = asyncio.create_task(actor.__on_receive__(payload))
    stream = None
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.0
        while request_id not in getattr(actor, "_kv_requests", {}):
            if task.done():
                task.result()
                pytest.fail(
                    "__on_receive__ finished before creating _kv_requests record"
                )
            if loop.time() >= deadline:
                pytest.fail("timed out waiting for _kv_requests record")
            await asyncio.sleep(0.01)
        record = actor._kv_requests[request_id]
        assert record.execution_handle == handle
        assert not task.done()
        abort_result = await actor.abort_request(
            request_id, block_duration=0, execution_handle=handle
        )
        assert abort_result == "DONE"
        actor._model_state = post_wait_state
        gate.set()
        done, _ = await asyncio.wait({task}, timeout=1.0)
        assert task in done, "__on_receive__ did not finish after admission release"
        assert async_chat_spy.await_count == 0
        exc = task.exception()
        assert isinstance(exc, RequestIdConflictError)
    finally:
        if not gate.is_set():
            actor._model_state = "ready"
            gate.set()
        if task is not None and not task.done():
            await asyncio.wait({task}, timeout=1.0)
        if task is not None and task.done() and not task.cancelled():
            task_exc = task.exception()
            if task_exc is None:
                stream = task.result()
                if stream is not None:
                    aclose = getattr(stream, "aclose", None)
                    if aclose is not None:
                        await aclose()
        actor._reload_admission = None


@pytest.mark.parametrize("handoff", [True, False])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("request_key", ["request_id", "_priority_request_id"])
@pytest.mark.parametrize(
    "pause_metric",
    ["model_serve_count", "model_request_total", "model_request_errors_total"],
)
@pytest.mark.asyncio
async def test_reload_admission_kv_abort_waits_for_record_metrics_release_matches_execution_handle(
    handoff, request_key, stream, pause_metric
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ..exceptions import RequestIdConflictError
    from .test_request_tracking import _streaming_actor

    actor, _closed, _entered = _streaming_actor("chat", native=True)
    real_async_chat = actor._model.async_chat
    async_chat_spy = AsyncMock(wraps=real_async_chat)
    actor._model.async_chat = async_chat_spy
    actor._model._kv_handoff = handoff
    actor._request_limits = 1
    if pause_metric in ("model_request_total", "model_request_errors_total"):
        actor._serve_count = 1
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=AsyncMock())
    gate = asyncio.Event()
    actor._reload_admission = gate
    actor._model_state = "reloading"
    record_metrics_paused = asyncio.Event()
    record_metrics_release = asyncio.Event()

    async def wait_for_record_metrics_release(*args, **kwargs):
        if args and args[0] == pause_metric:
            record_metrics_paused.set()
            await record_metrics_release.wait()

    actor.record_metrics = AsyncMock(side_effect=wait_for_record_metrics_release)
    request_id = "reload-bound"
    handle = "exec-handle"
    payload = (
        "chat",
        0,
        ("hello", {"stream": stream}),
        {request_key: request_id, "inference_execution_handle": handle},
    )
    task = asyncio.create_task(actor.__on_receive__(payload))
    stream = None
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.0
        while request_id not in getattr(actor, "_kv_requests", {}):
            if task.done():
                task.result()
                pytest.fail(
                    "__on_receive__ finished before creating _kv_requests record"
                )
            if loop.time() >= deadline:
                pytest.fail("timed out waiting for _kv_requests record")
            await asyncio.sleep(0.01)
        record = actor._kv_requests[request_id]
        assert record.execution_handle == handle
        assert not task.done()
        actor._model_state = "ready"
        gate.set()
        await asyncio.wait_for(record_metrics_paused.wait(), timeout=1.0)
        assert not task.done()
        abort_result = await actor.abort_request(
            request_id, block_duration=0, execution_handle=handle
        )
        assert abort_result == "DONE"
        record_metrics_release.set()
        done, _ = await asyncio.wait({task}, timeout=1.0)
        assert task in done
        assert async_chat_spy.await_count == 0
        assert isinstance(task.exception(), RequestIdConflictError)
    finally:
        if not gate.is_set():
            actor._model_state = "ready"
            gate.set()
        record_metrics_release.set()
        if task is not None and not task.done():
            await asyncio.wait({task}, timeout=1.0)
        if task is not None and task.done() and not task.cancelled():
            task_exc = task.exception()
            if task_exc is None:
                stream = task.result()
                if stream is not None and getattr(stream, "aclose", None) is not None:
                    await stream.aclose()
        actor._reload_admission = None


@pytest.mark.parametrize("handoff", [True, False])
@pytest.mark.parametrize("request_key", ["request_id", "_priority_request_id"])
@pytest.mark.parametrize("capacity", [4096, None, 2048])
@pytest.mark.asyncio
async def test_reload_admission_kv_abort_waits_for_context_length_release_matches_execution_handle(
    handoff, request_key, capacity
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ..exceptions import RequestIdConflictError
    from .test_request_tracking import _streaming_actor

    actor, _closed, _entered = _streaming_actor("chat", native=True)
    async_chat_spy = AsyncMock(wraps=actor._model.async_chat)
    actor._model.async_chat = async_chat_spy
    actor._model._kv_handoff = handoff
    actor._request_limits = 1
    actor._kv_slot_owner = SimpleNamespace(release_generation_slot=AsyncMock())
    gate = asyncio.Event()
    actor._reload_admission = gate
    actor._model_state = "reloading"
    context_paused = asyncio.Event()
    context_release = asyncio.Event()

    async def wait_for_context_release(*args, **kwargs):
        context_paused.set()
        await context_release.wait()
        return capacity

    actor.get_runtime_context_length = AsyncMock(side_effect=wait_for_context_release)
    request_id = "reload-context-bound"
    handle = "exec-context-handle"
    payload = (
        "chat",
        0,
        ("hello", {"stream": False}),
        {
            request_key: request_id,
            "inference_execution_handle": handle,
            "_minimum_context_window": 4096,
        },
    )
    task = asyncio.create_task(actor.__on_receive__(payload))
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.0
        while request_id not in getattr(actor, "_kv_requests", {}):
            if task.done():
                task.result()
                pytest.fail(
                    "__on_receive__ finished before creating _kv_requests record"
                )
            if loop.time() >= deadline:
                pytest.fail("timed out waiting for _kv_requests record")
            await asyncio.sleep(0.01)
        record = actor._kv_requests[request_id]
        assert record.execution_handle == handle
        actor._model_state = "ready"
        gate.set()
        await asyncio.wait_for(context_paused.wait(), timeout=1.0)
        assert not task.done()
        assert (
            await actor.abort_request(
                request_id, block_duration=0, execution_handle=handle
            )
            == "DONE"
        )
        context_release.set()
        done, _ = await asyncio.wait({task}, timeout=1.0)
        assert task in done
        assert async_chat_spy.await_count == 0
        assert isinstance(task.exception(), RequestIdConflictError)
    finally:
        if not gate.is_set():
            actor._model_state = "ready"
            gate.set()
        context_release.set()
        if not task.done():
            await asyncio.wait({task}, timeout=1.0)
        actor._reload_admission = None


@pytest.mark.asyncio
async def test_native_assistant_nonstream_chat_minimum_context_without_kv_requests():
    from .test_request_priority import _actor

    actor, model = _actor()
    model.async_chat = AsyncMock(return_value={"choices": []})
    actor.get_runtime_context_length = AsyncMock(return_value=4096)

    await actor.__on_receive__(
        (
            "chat",
            0,
            ("hello", {"stream": False}),
            {
                "request_id": "native-assistant-context-window",
                "_minimum_context_window": 4096,
            },
        )
    )

    model.async_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_finished_registration_task_retains_stream_after_generation_cutover():
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "test-rep0"
    actor._request_streams = {}
    actor._serving_generation = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=True),
        abort_request=AsyncMock(return_value="NO_OP"),
    )
    actor._retiring_generations = []
    request_id = "request-with-live-stream"
    execution_handle = "literal-execution-handle"

    async def source():
        yield "chunk"
        yield "next-chunk"

    async def register_stream():
        actor._add_running_task(request_id, execution_handle)
        return await ModelActor._track_stream(actor, source(), request_id)

    helper = None
    stream = None
    try:
        helper = asyncio.create_task(register_stream())
        stream = await asyncio.wait_for(helper, timeout=3)
        assert helper.done()
        assert await stream.__anext__() == "chunk"
        assert (
            await actor.abort_request(
                request_id, block_duration=0, execution_handle="wrong-execution-handle"
            )
            == "NO_OP"
        )
        assert await stream.__anext__() == "next-chunk"
        assert (
            await actor.abort_request(
                request_id, block_duration=0, execution_handle=execution_handle
            )
            == "DONE"
        )
        await asyncio.wait_for(stream.aclose(), timeout=3)
        assert request_id not in actor._request_streams
    finally:
        if stream is not None and request_id in actor._request_streams:
            await asyncio.wait_for(stream.aclose(), timeout=3)
        if helper is not None and not helper.done():
            helper.cancel()
            await asyncio.gather(helper, return_exceptions=True)


@pytest.mark.parametrize("forwarded", (False, True))
@pytest.mark.asyncio
async def test_stream_dispatch_does_not_publish_kv_lease_before_first_token(forwarded):
    from .test_request_tracking import _streaming_actor

    source, _, _ = _streaming_actor("chat", native=True)
    destination, _, _ = _streaming_actor("chat", native=True)
    source._model._kv_handoff = False
    destination._model._kv_handoff = False
    source._serving_generation = destination if forwarded else None
    owner = destination if forwarded else source

    stream = None
    try:
        stream = await source.__on_receive__(
            (
                "chat",
                0,
                ("hello", {"stream": True}),
                {
                    "request_id": "bound",
                    "inference_execution_handle": "exec-handle",
                },
            )
        )
        stream._gc_destroy = False
        assert not hasattr(stream, "_xinference_kv_anchor")
        assert not hasattr(stream, "_xinference_kv_lease")
        for actor in (source, destination):
            assert not actor.__dict__.get("_kv_requests")
            assert not actor.__dict__.get("_kv_forwarded")
            assert not actor.__dict__.get("_kv_stream_leases")

    finally:
        if stream is not None:
            stream._actor_ref = owner
            await stream.destroy()
    if stream is not None:
        await _release_model_stream(source, stream)
    assert owner.generation_serve_count() == 0

    for payload in (
        {"request_id": "bound", "inference_execution_handle": "exec-handle-2"},
        {"request_id": "bound"},
    ):
        stream = await source.__on_receive__(
            ("chat", 0, ("hello", {"stream": True}), payload)
        )
        stream._gc_destroy = False
        stream._actor_ref = owner
        await stream.destroy()
        await _release_model_stream(source, stream)
        assert owner.generation_serve_count() == 0


@pytest.mark.parametrize("seed_forwarded", [False, True])
@pytest.mark.asyncio
async def test_stream_dispatch_rejects_duplicate_execution_handle_at_old_anchor(
    seed_forwarded,
):
    from .test_request_tracking import _streaming_actor

    source, _, _ = _streaming_actor("chat", native=True)
    destination, _, _ = _streaming_actor("chat", native=True)
    source._model._kv_handoff = False
    destination._model._kv_handoff = False
    source._serving_generation = destination
    owner = destination

    record = _KVRequest("r1", None, source, execution_handle="exec-handle")
    if seed_forwarded:
        record.lease = "lease"
        source._kv_forwarded = {b"old": {"lease": record}}
    else:
        source._kv_requests = {"r1": record}

    stream = None
    try:
        with pytest.raises(RuntimeError, match="internal execution handle collision"):
            stream = await source.__on_receive__(
                (
                    "chat",
                    0,
                    ("hello", {"stream": True}),
                    {
                        "request_id": "bound",
                        "inference_execution_handle": "exec-handle",
                    },
                )
            )
        assert stream is None
        assert "bound" not in source.__dict__.get("_kv_requests", {})
        assert not source.__dict__.get("_kv_stream_leases")
        assert record.execution_handle == "exec-handle"
        if seed_forwarded:
            assert source._kv_forwarded == {b"old": {"lease": record}}
            assert source._kv_forwarded[b"old"]["lease"] is record
            assert record.lease == "lease"
        else:
            assert source._kv_requests == {"r1": record}
            assert source._kv_requests["r1"] is record
            assert not source.__dict__.get("_kv_forwarded")
            assert record.lease is None
        assert owner.generation_serve_count() == 0
    finally:
        if stream is not None:
            stream._gc_destroy = False
            stream._actor_ref = owner
            await stream.destroy()
            await _release_model_stream(source, stream)
    assert owner.generation_serve_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handle", "expected_result", "expect_a_terminated", "stream_uid"),
    [
        ("handle-a", "DONE", True, None),
        ("handle-a", "DONE", True, "uid-a"),
        ("handle-b", "DONE", False, None),
        ("handle-b", "NO_OP", False, "uid-a"),
    ],
)
async def test_abort_request_selects_stream_or_target_by_execution_handle(
    handle, expected_result, expect_a_terminated, stream_uid
):
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "test-rep0"
    actor._request_streams = {}
    actor._kv_requests = {}
    target_abort_request = AsyncMock(
        return_value="NO_OP" if expect_a_terminated else "DONE"
    )
    actor._serving_generation = SimpleNamespace(
        supports_execution_handle=AsyncMock(return_value=True),
        abort_request=target_abort_request,
    )
    actor._retiring_generations = []
    request_id = "request-with-live-stream"

    async def source():
        yield "chunk"
        yield "next-chunk"

    async def register_stream():
        actor._add_running_task(request_id, "handle-a")
        return await ModelActor._track_stream(actor, source(), request_id)

    helper = None
    stream = None
    try:
        helper = asyncio.create_task(register_stream())
        stream = await asyncio.wait_for(helper, timeout=3)
        actor._generators = {"uid-a": stream}
        assert await asyncio.wait_for(stream.__anext__(), timeout=3) == "chunk"
        actor._kv_requests[request_id] = _KVRequest(
            request_id, None, actor._serving_generation, execution_handle="handle-b"
        )
        result = await actor.abort_request(
            request_id,
            block_duration=0,
            stream_uid=stream_uid,
            execution_handle=handle,
        )
        assert result == expected_result
        if expect_a_terminated:
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(stream.__anext__(), timeout=3)
            assert request_id in actor._kv_requests
            assert actor._kv_requests[request_id].cancelled is False
            actor._serving_generation.abort_request.assert_not_awaited()
        elif expected_result == "NO_OP":
            actor._serving_generation.abort_request.assert_not_awaited()
            assert request_id in actor._kv_requests
            assert actor._kv_requests[request_id].cancelled is False
            assert await asyncio.wait_for(stream.__anext__(), timeout=3) == "next-chunk"
            await asyncio.wait_for(stream.aclose(), timeout=3)
        else:
            actor._serving_generation.abort_request.assert_awaited_once_with(
                request_id, 0, pending_stream_id=None, execution_handle="handle-b"
            )
            assert request_id not in actor._kv_requests
            assert await asyncio.wait_for(stream.__anext__(), timeout=3) == "next-chunk"
            await asyncio.wait_for(stream.aclose(), timeout=3)
    finally:
        if stream is not None and request_id in actor._request_streams:
            await asyncio.wait_for(stream.aclose(), timeout=3)
        if helper is not None and not helper.done():
            helper.cancel()
            await asyncio.gather(helper, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handle", "expected_result", "expect_a_terminated", "stream_uid"),
    [
        ("handle-a", "DONE", True, None),
        ("handle-a", "DONE", True, "uid-a"),
        ("handle-b", "DONE", False, None),
        ("handle-b", "NO_OP", False, "uid-a"),
    ],
)
async def test_abort_request_selects_stream_or_parked_owner(
    handle, expected_result, expect_a_terminated, stream_uid
):
    from .test_model_reload import make_actor

    actor = make_actor()
    CancelMixin.__init__(actor)
    actor._replica_model_uid = "test-rep0"
    actor._request_streams = {}
    actor._kv_requests = {}
    actor._retiring_generations = []
    request_id = "request-with-live-stream"

    async def source():
        yield "chunk"
        yield "next-chunk"

    async def register_stream():
        actor._add_running_task(request_id, "handle-a")
        return await ModelActor._track_stream(actor, source(), request_id)

    helper = None
    stream = None
    try:
        helper = asyncio.create_task(register_stream())
        stream = await asyncio.wait_for(helper, timeout=3)
        actor._generators = {"uid-a": stream}
        assert await asyncio.wait_for(stream.__anext__(), timeout=3) == "chunk"
        parked_request = _KVRequest(request_id, None, None, execution_handle="handle-b")
        actor._kv_requests[request_id] = parked_request
        result = await actor.abort_request(
            request_id,
            block_duration=0,
            stream_uid=stream_uid,
            execution_handle=handle,
        )
        assert result == expected_result
        if expect_a_terminated:
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(stream.__anext__(), timeout=3)
            assert actor._kv_requests[request_id] is parked_request
            assert parked_request.cancelled is False
        else:
            assert actor._kv_requests[request_id] is parked_request
            assert parked_request.cancelled is (expected_result == "DONE")
            assert await asyncio.wait_for(stream.__anext__(), timeout=3) == "next-chunk"
            await asyncio.wait_for(stream.aclose(), timeout=3)
    finally:
        if stream is not None and request_id in actor._request_streams:
            await asyncio.wait_for(stream.aclose(), timeout=3)
        if helper is not None and not helper.done():
            helper.cancel()
            await asyncio.gather(helper, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("target_result", ["DONE", "NO_OP", "NOT_FOUND"])
async def test_forwarded_full_admission_preserves_matching_cancellation(target_result):
    from ..exceptions import RequestIdConflictError
    from ..utils import _ExecutionHandleConflictError
    from .test_request_tracking import _streaming_actor

    actor, _closed, _entered = _streaming_actor("chat", native=True)
    target = SimpleNamespace(
        uid=b"new",
        address="test",
        supports_execution_handle=AsyncMock(return_value=True),
        abort_request=AsyncMock(return_value=target_result),
        chat=AsyncMock(),
    )
    actor._model._kv_handoff = True
    actor._request_limits = 1
    actor._serve_count = 1
    actor._serving_generation = target
    paused, release = asyncio.Event(), asyncio.Event()

    async def pause_on_rate_limit_metric(*args, **kwargs):
        if args and args[0] == "model_request_errors_total":
            paused.set()
            await release.wait()

    actor.record_metrics = AsyncMock(side_effect=pause_on_rate_limit_metric)
    rid, handle = "request-id", "execution-handle"
    task = asyncio.create_task(
        actor.__on_receive__(
            (
                "chat",
                0,
                ("hello", {}),
                {"request_id": rid, "inference_execution_handle": handle},
            )
        )
    )
    try:
        await asyncio.wait_for(paused.wait(), timeout=3)
        assert rid in actor._kv_requests
        assert (
            await asyncio.wait_for(
                actor.abort_request(rid, block_duration=0, execution_handle=handle),
                timeout=3,
            )
            == target_result
        )
        if target_result == "DONE":
            assert rid not in actor._kv_requests
        else:
            assert rid in actor._kv_requests
            assert actor._kv_requests[rid].cancelled

            async def add_conflicting_task():
                actor._add_running_task("different", handle)

            conflict_task = asyncio.create_task(add_conflicting_task())
            with pytest.raises(_ExecutionHandleConflictError):
                await asyncio.wait_for(conflict_task, timeout=3)
        release.set()
        with pytest.raises(RequestIdConflictError):
            await asyncio.wait_for(task, timeout=3)
        assert rid not in actor._kv_requests
        target.chat.assert_not_awaited()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=3)
