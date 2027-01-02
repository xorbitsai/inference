# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import functools
import itertools
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ..exceptions import InvalidModelRequestError, ModelNotReadyError
from ..replica_capabilities import eligible_replicas, routing_options
from ..replica_load import LoadPlan, RuntimeLoad
from ..supervisor import SupervisorActor

# Synthetic replicas: these sets are independent of the registered engine names.
BASIC = frozenset({"tools", "cache_salt", "text_response_format", "zero_priority"})
STRUCTURED = BASIC | {
    "forced_tool_choice",
    "response_format",
    "logprobs",
    "thinking_budget",
}
CAPABILITIES = {
    0: frozenset(),
    1: BASIC,
    2: STRUCTURED | {"n", "guided_decoding", "prompt_logprobs"},
    3: STRUCTURED | {"priority"},
}


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"tools": [{"type": "function"}]}, {1, 2, 3}),
        ({"tool_choice": "required"}, {2, 3}),
        ({"tool_choice": {"type": "function"}}, {2, 3}),
        ({"response_format": {"type": "json_schema"}}, {2, 3}),
        ({"response_format": {"type": "json_object"}}, {2, 3}),
        ({"response_format": {"type": "text"}}, {1, 2, 3}),
        ({"logprobs": True}, {2, 3}),
        ({"priority": -2}, {3}),
        ({"priority": 0}, {1, 2, 3}),
        ({"logprobs": 0}, {2, 3}),
        ({"prompt_logprobs": 0}, {2}),
        ({"guided_json": {}}, {2}),
        ({"guided_regex": "secret"}, {2}),
        ({"thinking_budget": 128}, {2, 3}),
        ({"chat_template_kwargs": '{"thinking_budget":128}'}, {2, 3}),
        ({"cache_salt": "secret"}, {1, 2, 3}),
        ({"tools": [1], "cache_salt": "secret", "logprobs": True}, {2, 3}),
    ],
)
def test_feature_matrix(config, expected):
    options = routing_options(config)
    assert "secret" not in str(options)
    assert (
        eligible_replicas(
            CAPABILITIES, list(CAPABILITIES), options["required_features"]
        )
        == expected
    )


def test_unconstrained_request_does_not_add_lookup_options():
    assert not routing_options(
        dict(
            tools=[], tool_choice="auto", logprobs=False, echo=False, thinking_budget=0
        ),
        n=1,
        messages=[{"role": "user", "content": [{"type": "text", "text": "ok"}]}],
    )


def _deployment():
    sup = SupervisorActor.__new__(SupervisorActor)
    sup._pd_model_mapping = {}
    sup._xavier_cache_mapping = {"mix": object()}
    info = sup._build_replica_info(len(CAPABILITIES))
    info.replica_capabilities = CAPABILITIES.copy()
    sup._model_uid_to_replica_info = {"mix": info}
    models = [
        SimpleNamespace(
            uid=f"mix-rep{idx}".encode(),
            get_chat_routing_load=AsyncMock(return_value=load),
            reserve_chat_request=AsyncMock(return_value=True),
            reserve_reroutable_chat=AsyncMock(return_value=True),
            release_chat_reservation=AsyncMock(),
        )
        for idx, load in enumerate((0, 1, 4, 2))
    ]
    sup._replica_model_uid_to_worker = {
        model.uid.decode(): SimpleNamespace(get_model=AsyncMock(return_value=model))
        for model in models
    }
    return sup, info, models


@pytest.mark.asyncio
async def test_filtered_round_robin_and_unconstrained_lookups():
    sup, info, models = _deployment()
    opts = routing_options({"logprobs": True})
    for idx in [2, 3, 2, 3]:
        assert await sup.get_model("mix", **opts) is models[idx]
    assert await sup.get_model("mix", **routing_options({}, n=2)) is models[2]
    assert await sup.get_model("mix") is models[3]
    assert await sup.get_model("mix") is models[0]
    info.replica_capabilities.clear()
    assert await sup.get_model("mix", **opts) is models[1]
    sup._pd_model_mapping["mix"] = pd = object()
    sup._pd_roles = {"mix": {0: "prefill", 1: "decode"}}
    assert await sup.get_model("mix", **opts) is pd


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "session"])
async def test_filter_precedes_affinity_probes_reservations_and_reselection(key):
    sup, info, models = _deployment()
    info.routing_keys["session"] = 0
    request = dict(
        routing_options({"response_format": {"type": "json_object"}}),
        prefix_hint="same",
        return_prefill_status=True,
        allow_prefill_reselect=True,
    )
    selected, reserved, owner = await sup.get_chat_model("mix", key, "rid", request)
    assert selected is models[3] and reserved and not owner
    if key:
        assert info.routing_keys[key] == 3
    for idx in (0, 1):
        sup._replica_model_uid_to_worker[f"mix-rep{idx}"].get_model.assert_not_awaited()
    models[3].reserve_chat_request.assert_awaited_once_with("rid")
    models[3].reserve_reroutable_chat.assert_not_awaited()
    assert not info.flights.owns("same", "rid")


@pytest.mark.asyncio
async def test_busy_or_draining_replica_never_falls_back_to_incompatible_engine():
    sup, info, models = _deployment()
    opts = routing_options({}, n=3)
    models[2].reserve_chat_request.return_value = False
    selected, reserved = await sup.get_chat_model("mix", "key", "rid", opts)
    assert selected is models[2] and not reserved
    sup._manual_replica_drains = {
        "mix": SimpleNamespace(replica_id=2, status="draining")
    }
    with pytest.raises(ModelNotReadyError):
        await sup.get_model("mix", **opts)
    with pytest.raises(ModelNotReadyError):
        await sup.get_chat_model("mix", "key", "rid", opts)
    info.active_replica_ids.remove(2)
    sup._refresh_replica_scheduler(info)
    with pytest.raises(ModelNotReadyError):
        await sup.get_model("mix", **opts)
    del info.replica_capabilities[2]
    with pytest.raises(InvalidModelRequestError, match="No replica"):
        await sup.get_model("mix", **opts)


@pytest.mark.asyncio
async def test_timed_out_ranking_and_concurrent_replacement():
    sup, info, models = _deployment()
    opts = routing_options({}, n=3)
    sup._rank_chat_replicas = AsyncMock(side_effect=asyncio.TimeoutError)
    info.routing_keys["sticky"] = 0
    assert await sup.get_chat_model("mix", "sticky", "rid", opts) == (models[2], True)

    async def replace(*args, **kwargs):
        sup._model_uid_to_replica_info["mix"] = sup._build_replica_info(4)
        return models[2]

    sup._get_replica_model = replace
    with pytest.raises(ModelNotReadyError):
        await sup.get_model("mix", **opts)


def test_loaded_adapters_declare_features_without_a_routing_registry(monkeypatch):
    from ...model.llm.llm_family import LLMFamilyV2
    from ...model.llm.mlx.core import MLXChatModel
    from ...model.llm.sglang.core import SGLANGChatModel
    from ...model.llm.trt_llm.core import TRTLLMModel
    from ...model.llm.vllm import core as vllm
    from ..model import ModelActor

    family = LLMFamilyV2.construct(model_name="test")
    family._matched_chat_tools = True

    def adapter(cls):
        model = cls.__new__(cls)
        model.model_family = family
        model._model_config = {}
        model.get_reasoning_capabilities = lambda: {"supports_thinking_budget": True}
        return model

    sg = adapter(SGLANGChatModel)
    assert sg.get_inference_capabilities() == STRUCTURED
    sg._model_config["enable_priority_scheduling"] = True
    assert sg.get_inference_capabilities() == STRUCTURED | {"priority"}

    mlx = adapter(MLXChatModel)
    mlx._xavier = object()
    assert mlx.get_inference_capabilities() == BASIC | {"priority"}

    v = adapter(vllm.VLLMChatModel)
    monkeypatch.setattr(vllm, "GuidedDecodingParams", None)
    monkeypatch.setattr(vllm, "StructuredOutputsParams", None)
    assert v.get_inference_capabilities() == BASIC | {
        "logprobs",
        "n",
        "prompt_logprobs",
        "thinking_budget",
    }
    monkeypatch.setattr(vllm, "StructuredOutputsParams", object)
    assert v.get_inference_capabilities() == CAPABILITIES[2]

    trt = adapter(TRTLLMModel)
    trt._priority_waiting_queue_policy = "fcfs"
    trt.get_reasoning_capabilities = lambda: {"supports_thinking_budget": False}
    actor = ModelActor.__new__(ModelActor)
    actor._model_state = "ready"
    actor._model = trt
    assert actor.get_inference_capabilities() == frozenset()
    # A future adapter enabling its existing controls needs no router change.
    trt.supports_tool_controls = True
    assert actor.get_inference_capabilities() == {"tools"}
    trt.supports_forced_tool_choice = True
    assert actor.get_inference_capabilities() == {"tools", "forced_tool_choice"}
    family._matched_chat_tools = False
    assert "tools" not in sg.get_inference_capabilities()
    assert "forced_tool_choice" not in v.get_inference_capabilities()
    assert not actor.get_inference_capabilities()


@pytest.mark.asyncio
async def test_snapshot_does_not_probe_on_the_request_path():
    sup, info, models = _deployment()
    for model in models:
        model.get_inference_capabilities = AsyncMock(side_effect=AssertionError)
    opts = routing_options({}, n=2)
    info.replica_capabilities[2] = None
    with pytest.raises(ModelNotReadyError):
        await sup.get_model("mix", **opts)
    worker = sup._replica_model_uid_to_worker["mix-rep2"]
    worker.address = "live"
    worker.get_model_status = AsyncMock(
        return_value=SimpleNamespace(
            registration_id="new", inference_capabilities=frozenset({"n"})
        )
    )
    assert not await sup.update_replica_capabilities("mix-rep2", "dead", "new")
    assert not await sup.update_replica_capabilities("mix-rep2", "live", "old")
    assert info.replica_capabilities[2] is None
    assert await sup.update_replica_capabilities("mix-rep2", "live", "new")
    worker.get_model_status.reset_mock()
    for _ in range(5):
        assert await sup.get_model("mix", **opts) is models[2]
    assert worker.get_model.await_count == 5
    worker.get_model_status.assert_not_awaited()
    assert await sup.get_chat_model("mix", "key", "rid", opts) == (models[2], True)
    for model in models:
        model.get_inference_capabilities.assert_not_awaited()
        model.get_chat_routing_load.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_priority_with_affinity_does_not_enable_load_rpcs(mixed):
    sup, info, models = _deployment()
    info.replica_capabilities = (
        {idx: frozenset({"priority"}) for idx in range(4)} if mixed else {}
    )
    info.routing_keys["key"] = 2
    request = {"interactive": False, **routing_options({"priority": -1})}
    assert await sup.get_chat_model("mix", "key", "rid", request) == (models[2], True)
    for idx, model in enumerate(models):
        model.get_chat_routing_load.assert_not_awaited()
        worker = sup._replica_model_uid_to_worker[f"mix-rep{idx}"]
        assert worker.get_model.await_count == (1 if idx == 2 else 0)
    models[2].reserve_chat_request.assert_awaited_once_with("rid")


@pytest.mark.asyncio
@pytest.mark.parametrize("reserve", [True, False])
async def test_recheck_capabilities_after_concurrent_reload(reserve):
    sup, info, models = _deployment()
    opts = routing_options({}, n=2)
    model = models[2]

    async def replace(*args, **kwargs):
        info.replica_capabilities[2] = frozenset()
        return True if reserve else model

    if reserve:
        model.reserve_chat_request.side_effect = replace
        with pytest.raises(ModelNotReadyError):
            await sup.get_chat_model("mix", "key", "rid", opts)
        model.release_chat_reservation.assert_awaited_once_with("rid")
    else:
        sup._replica_model_uid_to_worker["mix-rep2"].get_model.side_effect = replace
        with pytest.raises(ModelNotReadyError):
            await sup.get_model("mix", **opts)


@pytest.mark.asyncio
async def test_worker_load_reload_rollback_and_recovery():
    from unittest.mock import Mock

    from ..worker import ModelStatus, WorkerActor

    uid = "mix-rep2"
    worker = WorkerActor.__new__(WorkerActor)
    worker.address = "worker:1234"
    ref = SimpleNamespace(
        wait_for_load=AsyncMock(return_value=False),
        get_inference_capabilities=AsyncMock(return_value={"tools"}),
        get_reload_config=AsyncMock(return_value={}),
        reload=AsyncMock(return_value=True),
    )
    status = ModelStatus(model_state="loading")
    worker._model_uid_to_model_status = {uid: status}
    worker._model_uid_to_model = {uid: ref}
    worker._status_guard_ref = None
    worker._persist_launch_args = Mock()
    args = {"model_uid": uid, "_xavier_cache_config": {"shared_prefix": True}}
    worker._model_uid_to_launch_args = {uid: args}
    supervisor = SimpleNamespace(
        update_replica_capabilities=AsyncMock(),
        restore_model_reload_config=AsyncMock(),
    )
    worker.get_supervisor_ref = AsyncMock(return_value=supervisor)
    publish = supervisor.update_replica_capabilities
    changes = []

    def observe(replica_uid, address, registration_id):
        assert (replica_uid, address, registration_id) == (
            uid,
            worker.address,
            status.registration_id,
        )
        changes.append(status.inference_capabilities)
        return True

    publish.side_effect = observe
    assert await worker.wait_for_load(uid) == {"tools"}
    assert status.inference_capabilities == {"tools"}
    publish.assert_not_awaited()

    ref.get_inference_capabilities.return_value = {"logprobs"}
    await worker.reload_model(uid, {"reasoning_content": True}, 1)
    assert changes == [None, {"logprobs"}]
    assert status.inference_capabilities == {"logprobs"}

    ref.export_model_generation = AsyncMock(return_value={"config": {}})
    ref.get_reload_status = AsyncMock(return_value={"restored": True})
    ref.get_inference_capabilities.return_value = {"tools"}
    await worker._restore_model_generation_config(uid, ref)
    assert changes[-2:] == [None, {"tools"}]
    assert status.inference_capabilities == {"tools"}

    publish.reset_mock()
    worker.launch_builtin_model = AsyncMock()
    ref.get_inference_capabilities.return_value = set()
    await worker.recover_model(args)
    assert changes[-2:] == [None, set()]
    assert status.inference_capabilities == frozenset()
    assert ref.get_inference_capabilities.await_count == 4

    worker._model_uid_to_launch_args[uid] = {}
    assert await worker.wait_for_load(uid) is None
    assert ref.get_inference_capabilities.await_count == 4


@pytest.mark.asyncio
async def test_late_capability_reply_cannot_overwrite_relaunched_model():
    from ..worker import ModelStatus, WorkerActor

    uid = "mix-rep2"
    worker = WorkerActor.__new__(WorkerActor)
    current = ModelStatus(inference_capabilities=frozenset({"n"}))

    async def replace():
        worker._model_uid_to_model_status[uid] = current
        return frozenset({"tools"})

    ref = SimpleNamespace(get_inference_capabilities=replace)
    worker._model_uid_to_model = {uid: ref}
    worker._model_uid_to_model_status = {uid: ModelStatus()}
    with pytest.raises(RuntimeError, match="changed"):
        await worker._read_inference_capabilities(uid, ref)
    assert current.inference_capabilities == {"n"}


@pytest.mark.asyncio
async def test_description_uses_active_replica_snapshots():
    sup, info, _ = _deployment()
    desc = {"model_ability": ["chat"]}
    assert await sup._supports_chat_priority("mix", desc)
    assert await sup._supports_thinking_budget("mix")
    info.active_replica_ids = [0, 1]
    assert not await sup._supports_chat_priority("mix", desc)
    assert not await sup._supports_thinking_budget("mix")
    for worker in sup._replica_model_uid_to_worker.values():
        worker.get_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_delayed_notification_cannot_publish_to_reused_address():
    from ..worker import ModelStatus

    sup, info, _ = _deployment()
    uid = "mix-rep2"
    worker = sup._replica_model_uid_to_worker[uid]
    worker.address = "same:1234"
    old = ModelStatus(inference_capabilities=frozenset({"n"}))
    current = ModelStatus(inference_capabilities=frozenset())
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed_status(replica_uid):
        started.set()
        await release.wait()
        return old

    worker.get_model_status = delayed_status
    task = asyncio.create_task(
        sup.update_replica_capabilities(uid, worker.address, old.registration_id)
    )
    await started.wait()
    replacement = SimpleNamespace(
        address=worker.address, get_model_status=AsyncMock(return_value=current)
    )
    sup._replica_model_uid_to_worker[uid] = replacement
    info.replica_capabilities[2] = current.inference_capabilities
    release.set()
    assert not await task
    assert not await sup.update_replica_capabilities(
        uid, worker.address, old.registration_id
    )
    assert info.replica_capabilities[2] == frozenset()
    with pytest.raises(InvalidModelRequestError):
        await sup.get_model("mix", **routing_options({}, n=2))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["once", "persist", "read"])
async def test_reload_publication_retries_and_reconciles_on_status_report(failure):
    from unittest.mock import Mock

    from ..worker import ModelStatus, WorkerActor

    uid = "mix-rep2"
    sup, info, _ = _deployment()
    worker = WorkerActor.__new__(WorkerActor)
    worker.address = "worker:1234"
    status = ModelStatus(model_state="ready", inference_capabilities=frozenset({"n"}))
    worker._model_uid_to_model_status = {uid: status}
    ref = SimpleNamespace(
        get_reload_config=AsyncMock(return_value={}),
        reload=AsyncMock(return_value=True),
        get_inference_capabilities=AsyncMock(return_value={"priority"}),
    )
    worker._model_uid_to_model = {uid: ref}
    worker._model_uid_to_launch_args = {
        uid: {"_xavier_cache_config": {"shared_prefix": True}}
    }
    worker._persist_launch_args = Mock()
    sup._replica_model_uid_to_worker[uid] = SimpleNamespace(
        address=worker.address,
        get_model_status=AsyncMock(side_effect=worker.get_model_status),
    )
    failures = {"once": 1, "persist": 2, "read": 0}[failure]

    async def notify(*args):
        nonlocal failures
        if status.inference_capabilities is not None and failures:
            failures -= 1
            raise ConnectionError("test publication loss")
        return await sup.update_replica_capabilities(*args)

    if failure == "read":
        ref.get_inference_capabilities.side_effect = [
            ConnectionError("lost"),
            {"priority"},
        ]
    publish = AsyncMock(side_effect=notify)
    worker.get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(update_replica_capabilities=publish)
    )
    assert await worker.reload_model(uid, {"reasoning_content": True}, 1)
    if failure == "once":
        assert publish.await_count == 3
    else:
        assert (
            info.replica_capabilities[2] is None and status.capability_refresh_pending
        )
        with pytest.raises(ModelNotReadyError):
            await sup.get_model("mix", **routing_options({}, n=2))
        await worker._retry_pending_capabilities()
    assert info.replica_capabilities[2] == {"priority"}
    assert not status.capability_refresh_pending
    calls = publish.await_count
    await worker._retry_pending_capabilities()
    assert publish.await_count == calls
    ref.reload.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_handles_supervisor_without_capability_callbacks():
    from ..worker import ModelStatus, WorkerActor

    worker = WorkerActor.__new__(WorkerActor)
    worker.address = "worker:1"
    status = ModelStatus(model_state="ready")
    worker._model_uid_to_model_status = {"uid": status}
    await worker._notify_capabilities(SimpleNamespace(), "uid")
    assert not status.capability_refresh_pending


def _plan(*counts):
    rows = {i: {"in_flight": count} for i, count in enumerate(counts)}
    return LoadPlan.build(rows, time.monotonic())


@pytest.mark.asyncio
async def test_load_routing_uses_one_existing_lookup_after_feature_filtering():
    sup, info, models = _deployment()
    info.load_plan = _plan(0, 0, 6, 2)
    request = routing_options({"logprobs": True})
    # First move two turns from 2 to 3. Once the sampled skew has been
    # consumed, retain the original rotation even within the same burst.
    for expected in [3, 3, 3, 3, 2, 3]:
        selected = await sup.get_model("mix", **request)
        assert selected is models[expected]
    for i, model in enumerate(models):
        calls = sup._replica_model_uid_to_worker[f"mix-rep{i}"].get_model
        assert calls.await_count == [0, 0, 1, 5][i]
        model.get_chat_routing_load.assert_not_awaited()
        model.reserve_chat_request.assert_not_awaited()
    assert info.load_requested

    # A sole capable replica is used even under pressure.
    info.load_requested = False
    info.load_plan = _plan(0, 0, 8, 1)
    assert await sup.get_model("mix", **routing_options({}, n=2)) is models[2]
    assert not info.load_requested


def test_load_plan_keeps_filtered_order_for_equal_cost_peers():
    plan = _plan(0, 1, 1, 9, 3)
    candidates = [3, 4, 2, 1]
    plan.prefer(candidates)
    assert candidates == [2, 3, 4, 1]
    plan.charge(2)
    candidates = [3, 4, 2, 1]
    plan.prefer(candidates)
    assert candidates == [1, 3, 4, 2]


def test_load_plan_accepts_only_fresh_complete_candidate_evidence():
    now = time.monotonic()
    assert LoadPlan.build({0: {"in_flight": 4}, 1: {"in_flight": 0}}, now - 2) is None
    assert _plan(0, 1) is None
    plan = _plan(5, 0)
    candidates = [0, 1, 2]
    plan.prefer(candidates)
    assert candidates == [0, 1, 2]
    plan.expires = now - 1
    candidates = [0, 1]
    plan.prefer(candidates)
    assert candidates == [0, 1]


@pytest.mark.parametrize(
    "native",
    [
        RuntimeLoad("scheduler", waiting=2, running=1),
        RuntimeLoad("adapter", owned=4),
        RuntimeLoad("scheduler", running=2, kv_usage=0.95),
    ],
)
def test_native_work_and_pressure_do_not_double_count(native):
    rows = {0: {"in_flight": 2, "native": native.as_dict()}, 1: {"in_flight": 1}}
    plan = LoadPlan.build(rows, time.monotonic())
    candidates = [0, 1]
    plan.prefer(candidates)
    assert candidates == [1, 0]
    rows[0]["native"]["age_seconds"] = 10
    assert LoadPlan.build(rows, time.monotonic()) is None
    rows[0]["native"] = RuntimeLoad("scheduler", waiting=0, running=2).as_dict()
    assert LoadPlan.build(rows, time.monotonic()) is None


def test_prefill_work_cannot_overfill_peer():
    rows = {
        0: {"in_flight": 1, "prefill": {"pending_prefill_tokens": 65536}},
        1: {"in_flight": 1, "request_limit": 2},
        2: {"in_flight": 1, "request_limit": 1},
    }
    plan = LoadPlan.build(rows, time.monotonic())
    for expected in [1, 0, 0]:
        candidates = [0, 1, 2]
        plan.prefer(candidates)
        assert candidates[0] == expected
        plan.charge(candidates[0])


@pytest.mark.asyncio
async def test_load_routing_does_not_override_sticky_live_or_admin_selection():
    sup, info, models = _deployment()
    info.load_plan = _plan(0, 0, 6, 1)
    info.routing_keys["key"] = 2
    request = routing_options({"logprobs": True})
    assert await sup.get_model("mix", "key", **request) is models[2]
    assert await sup.get_model("mix", for_inference=False) is models[0]
    models[2].get_chat_routing_load.return_value = 0
    selected, reserved = await sup.get_chat_model(
        "mix", None, "first", dict(request, interactive=True)
    )
    assert selected is models[2] and reserved
    # With equal live costs, use cached load without adding a probe.
    models[2].get_chat_routing_load.return_value = 2
    info.scheduler = itertools.cycle(info.active_replica_ids)
    selected, reserved = await sup.get_chat_model(
        "mix", None, "second", dict(request, interactive=True)
    )
    assert selected is models[3] and reserved
    for i, model in enumerate(models):
        assert model.get_chat_routing_load.await_count == (2 if i in (2, 3) else 0)


@pytest.mark.asyncio
async def test_sampler_is_independent_of_dispatch_and_stops_when_idle(monkeypatch):
    from .. import supervisor
    from ..supervisor_upgrade import SupervisorMaintenance

    monkeypatch.setattr(supervisor, "LOAD_SAMPLE_INTERVAL", 0.1)
    sup, info, models = _deployment()
    sup._model_reload_tasks = {}
    sup._replica_instances = {}
    sup._pd_roles = {}
    sup._upgrade_state = SimpleNamespace(maintenance=SupervisorMaintenance())
    started = asyncio.Event()
    release = asyncio.Event()

    async def read(count):
        started.set()
        await release.wait()
        return {"in_flight": count}

    for i, model in enumerate(models):
        model.get_runtime_load = AsyncMock(
            side_effect=functools.partial(read, 6 if i == 2 else 0)
        )
    request = routing_options({"logprobs": True})
    task = asyncio.create_task(sup._sample_routing_load())
    try:
        assert await sup.get_model("mix", **request) is models[2]
        await asyncio.wait_for(started.wait(), 2)
        # A blocked sample does not prevent a normal selection.
        assert await sup.get_model("mix", **request) is models[3]
        assert not release.is_set()
        release.set()
        async with asyncio.timeout(2):
            while info.load_plan is None:
                await asyncio.sleep(0)
        assert await sup.get_model("mix", **request) is models[3]
        for model in models:
            model.get_runtime_load.side_effect = None
            model.get_runtime_load.return_value = {"in_flight": 0}
        async with asyncio.timeout(2):
            while info.load_plan is not None:
                await asyncio.sleep(0.01)
        observed = [model.get_runtime_load.await_count for model in models]
        await asyncio.sleep(0.25)
        assert all(
            model.get_runtime_load.await_count == count
            for model, count in zip(models, observed)
        )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert sup._upgrade_state.maintenance.idle()


@pytest.mark.asyncio
async def test_load_plan_invalidated_on_route_change_or_sampling_error():
    sup, info, models = _deployment()
    sup._model_reload_tasks = {}
    limit = asyncio.Semaphore(1)
    info.load_plan = _plan(0, 0, 5, 0)
    sup._get_replica_runtime_load = AsyncMock(side_effect=OSError)
    await sup._refresh_routing_load("mix", info, limit)
    assert info.load_plan is None

    async def change(*args, **kwargs):
        sup._refresh_replica_scheduler(info)
        return {i: {"in_flight": i} for i in range(4)}

    sup._get_replica_runtime_load = change
    await sup._refresh_routing_load("mix", info, limit)
    assert info.load_plan is None
    info.load_plan = _plan(0, 0, 6, 1)
    sup._model_reload_tasks["mix"] = object()
    assert (
        await sup.get_model("mix", **routing_options({"logprobs": True})) is models[2]
    )
    await sup._refresh_routing_load("mix", info, limit)
    assert info.load_plan is None


@pytest.mark.asyncio
async def test_load_sampling_scope_and_kill_switch(monkeypatch):
    from .. import supervisor

    sup, info, models = _deployment()
    info.replica_capabilities.clear()
    assert await sup.get_model("mix") is models[0]
    assert not info.load_requested
    info.is_llm = True
    assert await sup.get_model("mix", for_inference=False) is models[1]
    assert not info.load_requested
    monkeypatch.setattr(supervisor, "XINFERENCE_LOAD_ROUTING", False)
    assert await sup.get_model("mix") is models[1]
    assert not info.load_requested
    monkeypatch.setattr(supervisor, "XINFERENCE_LOAD_ROUTING", True)
    assert await sup.get_model("mix") is models[2]
    assert info.load_requested
    info.load_requested = False
    sup._pd_model_mapping["mix"] = pd = object()
    sup._pd_roles = {"mix": {0: "prefill", 1: "decode"}}
    assert await sup.get_model("mix") is pd
    assert not info.load_requested
    sup._pd_model_mapping.clear()
    info.active_replica_ids = [0]
    sup._refresh_replica_scheduler(info)
    assert await sup.get_model("mix") is models[0]
    assert not info.load_requested


@pytest.mark.asyncio
async def test_load_plan_keeps_drain_and_policy_ordering():
    sup, info, models = _deployment()
    info.load_plan = _plan(8, 3, 0, 0)
    sup._manual_replica_drains = {
        "mix": SimpleNamespace(status="draining", replica_id=2)
    }
    assert await sup.get_model("mix") is models[0]
    sup._manual_replica_drains["mix"].status = "cancelled"
    sup._replica_autoscalers = {
        "mix": SimpleNamespace(draining=set(), should_avoid=lambda i: i != 3)
    }
    assert await sup.get_model("mix") is models[3]
    sup._replica_autoscalers.clear()
    info.scheduler = itertools.cycle(info.active_replica_ids)
    assert await sup.get_model("mix") is models[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("sticky", [True, False])
async def test_ordinary_placement_spends_spare_before_diversion(sticky):
    sup, info, models = _deployment()
    info.load_plan = LoadPlan.build(
        {
            2: {"in_flight": 10, "request_limit": 12},
            3: {"in_flight": 0, "request_limit": 1},
        },
        time.monotonic(),
    )
    req = routing_options({"logprobs": True})
    if sticky:
        info.routing_keys["session"] = 3
        assert await sup.get_model("mix", "session", **req) is models[3]
    else:
        info.scheduler = itertools.cycle([3, 0, 1, 2])
        assert await sup.get_model("mix", **req) is models[3]
    assert await sup.get_model("mix", **req) is models[2]


@pytest.mark.asyncio
async def test_refresh_during_capability_publication_cannot_restore_stale_plan():
    sup, info, models = _deployment()
    sup._model_reload_tasks = {}
    worker = sup._replica_model_uid_to_worker["mix-rep2"]
    worker.address = "worker"
    worker.get_model_status = AsyncMock(
        return_value=SimpleNamespace(
            registration_id="new", inference_capabilities=STRUCTURED
        )
    )

    async def read(*args, **kwargs):
        assert await sup.update_replica_capabilities("mix-rep2", "worker", "new")
        return {2: {"in_flight": 6}, 3: {"in_flight": 0}}

    sup._get_replica_runtime_load = read
    await sup._refresh_routing_load("mix", info, asyncio.Semaphore(1))
    assert info.load_plan is None
    assert (
        await sup.get_model("mix", **routing_options({"logprobs": True})) is models[2]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_round", [False, True])
async def test_load_sampler_cancels_stalled_rpc_and_isolates_cancelled_peer(
    monkeypatch, cancel_round
):
    from .. import supervisor

    sup, _, models = _deployment()
    sup._replica_instances = {}
    sup._pd_roles = {}
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def stalled():
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    models[0].get_runtime_load = stalled
    models[1].get_runtime_load = AsyncMock(side_effect=asyncio.CancelledError)
    models[2].get_runtime_load = AsyncMock(return_value={"in_flight": 1})
    monkeypatch.setattr(supervisor, "LOAD_SAMPLE_INTERVAL", 0.2)
    task = asyncio.create_task(sup._get_replica_runtime_load("mix", [0, 1, 2]))
    await asyncio.wait_for(started.wait(), 2)
    if cancel_round:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await task == {2: {"in_flight": 1, "role": "hybrid"}}
    await asyncio.wait_for(stopped.wait(), 1)


def test_disabled_prefill_routing_and_old_native_sample(monkeypatch):
    from .. import replica_load

    monkeypatch.setattr(replica_load, "XINFERENCE_PREFILL_ROUTING", False)
    rows = {
        0: {"in_flight": 1, "prefill": {"pending_prefill_tokens": 65536}},
        1: {"in_flight": 0},
    }
    assert LoadPlan.build(rows, time.monotonic()) is None
    rows[0]["native"] = RuntimeLoad("test", owned=5, age_seconds=0.8).as_dict()
    now = time.monotonic()
    plan = LoadPlan.build(rows, now)
    assert plan is not None and plan.expires == pytest.approx(now + 0.2, abs=1e-6)
