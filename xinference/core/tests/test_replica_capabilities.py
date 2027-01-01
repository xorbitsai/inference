# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ..exceptions import InvalidModelRequestError, ModelNotReadyError
from ..replica_capabilities import eligible_replicas, routing_options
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
