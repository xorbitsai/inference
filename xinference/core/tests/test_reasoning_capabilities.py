# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
import asyncio
import json
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import xoscar as xo

from .. import supervisor as supervisor_module
from ..rpc_context import actor_call
from ..supervisor import SupervisorActor


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [True, False, "legacy", "unavailable"])
async def test_running_model_budget_capability_requires_every_replica(
    monkeypatch, second
):
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner._pd_model_mapping = {}
    owner._iter_active_replica_model_uids = lambda _: ["rep0", "rep1"]
    owner._replica_model_uid_to_worker = {"rep0": object(), "rep1": [object()]}
    owner.describe_model = AsyncMock(
        return_value={
            "model_type": "LLM",
            "model_ability": ["chat"],
            "reasoning_effort": None,
        }
    )
    models = [
        SimpleNamespace(
            get_reasoning_capabilities=AsyncMock(
                return_value=json.dumps({"supports_thinking_budget": True}).encode()
            ),
            supports_chat_priority=AsyncMock(return_value=True),
        ),
        SimpleNamespace(
            get_reasoning_capabilities=AsyncMock(
                return_value={"supports_thinking_budget": second}
            ),
            supports_chat_priority=AsyncMock(return_value=second),
        ),
    ]
    if second == "legacy":
        models[1] = SimpleNamespace()
    elif second == "unavailable":
        models[1].get_reasoning_capabilities.side_effect = RuntimeError("loading")
        models[1].supports_chat_priority.side_effect = RuntimeError("loading")

    async def get_model(owner, uid, worker, operation, **kwargs):
        assert operation == "get_model"
        return models[int(uid[-1])]

    monkeypatch.setattr(supervisor_module, "call_worker_route", get_model)
    description = await owner.describe_running_model("model")
    assert description["supports_thinking_budget"] is (second is True)
    assert (description.get("supports_chat_priority") is True) is (second is True)
    assert description["supports_chat_session_affinity"] is True
    assert description["reasoning_effort"] is None


@pytest.mark.asyncio
async def test_chat_priority_is_not_advertised_if_active_replicas_change(monkeypatch):
    owner = SupervisorActor.__new__(SupervisorActor)
    owner._pd_model_mapping = {}
    active_replicas = ["rep0"]
    owner._iter_active_replica_model_uids = lambda _: active_replicas.copy()
    owner._replica_model_uid_to_worker = {"rep0": object(), "rep1": object()}

    async def supports_chat_priority():
        active_replicas.append("rep1")
        return True

    model = SimpleNamespace(
        supports_chat_priority=AsyncMock(side_effect=supports_chat_priority)
    )
    monkeypatch.setattr(
        supervisor_module, "call_worker_route", AsyncMock(return_value=model)
    )
    assert not await owner._supports_chat_priority("model", {"model_ability": ["chat"]})
    model.supports_chat_priority.assert_awaited_once()


@pytest.mark.asyncio
async def test_other_model_types_do_not_probe_reasoning(monkeypatch):
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner.describe_model = AsyncMock(return_value={"model_type": "image"})
    owner._supports_thinking_budget = AsyncMock()
    assert await owner.describe_running_model("image") == {"model_type": "image"}
    owner._supports_thinking_budget.assert_not_called()


@pytest.mark.asyncio
async def test_pd_description_probes_router_without_selecting_a_replica(monkeypatch):
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_ability": ["chat"]}
    )
    owner._pd_model_mapping = {
        "pd": SimpleNamespace(
            get_reasoning_capabilities=AsyncMock(
                return_value={"supports_thinking_budget": True}
            ),
            supports_chat_priority=AsyncMock(return_value=True),
        )
    }
    description = await owner.describe_running_model("pd")
    assert description["supports_thinking_budget"] is True
    assert description["supports_chat_priority"] is True
    assert "supports_chat_session_affinity" not in description


@pytest.fixture
def discovery(monkeypatch):
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner._pd_model_mapping = {}
    owner._initial_model_launches = {}
    owner._model_reload_tasks = {}
    owner._model_reload_status = {}
    owner._model_uid_to_replica_info = {"model": owner._build_replica_info(2)}
    owner.describe_model = AsyncMock(
        side_effect=lambda _: {"model_type": "LLM", "model_ability": ["chat"]}
    )
    owner._supports_agent_cache_lifecycle = AsyncMock(return_value=True)
    owner._supports_chat_priority = AsyncMock(return_value=True)
    owner._all_replicas_support = AsyncMock(return_value=True)
    return owner


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [2, 3])
@pytest.mark.parametrize("legacy", [False, True])
async def test_one_busy_replica_does_not_drop_confirmed_priority(
    discovery, monkeypatch, replicas, legacy
):
    del discovery._supports_chat_priority
    del discovery._all_replicas_support
    info = discovery._build_replica_info(replicas)
    discovery._model_uid_to_replica_info["model"] = info
    routes = discovery._iter_active_replica_model_uids("model")
    discovery._replica_model_uid_to_worker = {uid: object() for uid in routes}
    models = {
        uid: SimpleNamespace(
            supports_chat_priority=AsyncMock(return_value=True),
            get_reasoning_capabilities=AsyncMock(return_value={}),
        )
        for uid in routes
    }

    async def get_model(owner, uid, worker, operation, **kwargs):
        return models[uid]

    monkeypatch.setattr(supervisor_module, "call_worker_route", get_model)
    describe = discovery.describe_running_model
    assert (await describe("model"))["supports_chat_priority"]
    hook = models[routes[-1]].supports_chat_priority
    hook.side_effect = TimeoutError("busy")
    assert (await describe("model"))["supports_chat_priority"]
    hook.assert_awaited_once()

    priority = partial(
        discovery._supports_chat_priority, "model", {"model_ability": ["chat"]}
    )
    state = info.chat_priority
    expiry = state.valid_until
    state.refresh_at = 0
    assert await priority()
    await state.pending
    assert state.valid_until == expiry
    assert (await describe("model"))["supports_chat_priority"]
    assert hook.await_count == 2
    state.valid_until = 0
    assert "supports_chat_priority" not in await describe("model")
    hook.side_effect = None
    assert (await describe("model"))["supports_chat_priority"]

    # A definite refusal by one replica overrides the previous success.
    if legacy:
        del models[routes[-1]].supports_chat_priority
    else:
        hook.return_value = False
    state.refresh_at = 0
    assert await priority()
    await state.pending
    assert "supports_chat_priority" not in await describe("model")
    for model in models.values():
        model.get_reasoning_capabilities.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("launching", [True, False])
async def test_missing_replica_route_does_not_cache_rejection(
    discovery, monkeypatch, launching
):
    # Exercise the actual route lookup and per-replica probe.
    del discovery._all_replicas_support
    del discovery.describe_model
    del discovery._supports_chat_priority
    worker = SimpleNamespace(
        describe_model=AsyncMock(
            side_effect=lambda **_: {"model_type": "LLM", "model_ability": ["chat"]}
        )
    )
    model = SimpleNamespace(
        get_reasoning_capabilities=AsyncMock(
            return_value={"supports_thinking_budget": True}
        ),
        supports_chat_priority=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        supervisor_module, "call_worker_route", AsyncMock(return_value=model)
    )
    if launching:
        discovery._initial_model_launches["model"] = object()
    discovery._replica_model_uid_to_worker = {"model-rep0": worker}
    partial = await discovery.describe_running_model("model")
    assert not partial["supports_thinking_budget"]
    assert "supports_chat_priority" not in partial
    discovery._replica_model_uid_to_worker["model-rep1"] = [worker]
    discovery._initial_model_launches.clear()
    ready = await discovery.describe_running_model("model")
    assert ready["supports_thinking_budget"]
    assert ready["supports_chat_priority"]
    assert model.get_reasoning_capabilities.await_count == 3
    assert model.supports_chat_priority.await_count == 3


@pytest.fixture(params=["thinking_budget", "chat_priority"])
def capability_probe(request, discovery):
    if request.param == "chat_priority":
        del discovery._supports_chat_priority
        return request.param, partial(
            discovery._supports_chat_priority, description={"model_ability": ["chat"]}
        )
    return request.param, discovery._supports_thinking_budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mapping", ["_model_reload_tasks", "_pd_model_mapping", "_initial_model_launches"]
)
async def test_changing_routes_bypass_and_clear_cached_capability(
    discovery, mapping, capability_probe
):
    info = discovery._model_uid_to_replica_info["model"]
    capability, probe = capability_probe
    assert await probe("model")
    assert getattr(info, capability) is not None
    getattr(discovery, mapping)["model"] = object()
    discovery._all_replicas_support.side_effect = [False, True]
    assert not await probe("model")
    assert getattr(info, capability) is None
    assert await probe("model")
    assert getattr(info, capability) is None
    assert discovery._all_replicas_support.await_count == 3


@pytest.mark.asyncio
async def test_slow_capability_does_not_block_agent_discovery(
    discovery, monkeypatch, capability_probe
):
    capability, _ = capability_probe
    if capability == "chat_priority":
        discovery._supports_thinking_budget = AsyncMock(return_value=True)
    monkeypatch.setattr(supervisor_module, "_CAPABILITY_DISCOVERY_WAIT", 0.02)
    release = asyncio.Event()

    async def slow(*args, **kwargs):
        await release.wait()
        return True

    discovery._all_replicas_support.side_effect = slow
    try:
        results = await asyncio.wait_for(
            asyncio.gather(
                *(discovery.describe_running_model("model") for _ in range(2))
            ),
            1,
        )
        for result in results:
            assert result["supports_chat_session_affinity"]
            assert result["supports_agent_cache_lifecycle"]
            assert result.get("supports_chat_priority", False) is (
                capability != "chat_priority"
            )
            assert result["supports_thinking_budget"] is (
                capability != "thinking_budget"
            )
        info = discovery._model_uid_to_replica_info["model"]
        pending = getattr(info, capability).pending
        assert pending is not None
    finally:
        release.set()
    await pending
    assert (await discovery.describe_running_model("model"))[f"supports_{capability}"]
    discovery._all_replicas_support.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_caller_leaves_shared_capability_probe_running(
    discovery, monkeypatch, capability_probe
):
    monkeypatch.setattr(supervisor_module, "_CAPABILITY_DISCOVERY_WAIT", 5)
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(*args, **kwargs):
        started.set()
        await release.wait()
        return True

    discovery._all_replicas_support.side_effect = slow
    _, probe = capability_probe
    first = asyncio.create_task(probe("model"))
    second = asyncio.create_task(probe("model"))
    try:
        await asyncio.wait_for(started.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not second.done()
    finally:
        release.set()
    assert await second
    assert await probe("model")
    discovery._all_replicas_support.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "scale",
        "remove_shard",
        "partial_termination",
        "register_rank",
        "unregister_rank",
    ],
)
async def test_route_changes_clear_cached_capability(
    discovery, change, capability_probe
):
    capability, probe = capability_probe
    info = discovery._model_uid_to_replica_info["model"]
    assert await probe("model")
    assert getattr(info, capability) is not None

    if change == "scale":
        info.active_replica_ids.pop()
        discovery._refresh_replica_scheduler(info)
    elif change == "remove_shard":
        # Keep the replica routed so scheduler refresh cannot mask a missed reset.
        shards = [SimpleNamespace(address=name) for name in ("left", "right")]
        info.replica_to_worker_refs[0] = shards
        discovery._replica_model_uid_to_worker = {"model-rep0": shards}
        discovery._replica_model_uid_to_worker_shards = {}
        discovery._remove_worker_from_replica_mappings("left")
        assert discovery._replica_model_uid_to_worker["model-rep0"] is shards[1]
    elif change == "partial_termination":
        # A failed sibling keeps the group alive after the first route is gone.
        discovery._replica_model_uid_to_worker = {
            "model-rep0": SimpleNamespace(terminate_model=AsyncMock()),
            "model-rep1": SimpleNamespace(
                terminate_model=AsyncMock(side_effect=RuntimeError("busy"))
            ),
        }
        with pytest.raises(RuntimeError, match="busy"):
            await discovery._terminate_model("model")
        assert set(discovery._replica_model_uid_to_worker) == {"model-rep1"}
    else:
        discovery._pd_roles = {}
        discovery._collective_manager_mapping = {"model": AsyncMock()}
        await discovery.call_collective_manager("model", change, 1)

    assert discovery._model_uid_to_replica_info["model"] is info
    assert getattr(info, capability) is None
    discovery._all_replicas_support.return_value = False
    assert not await probe("model")
    assert discovery._all_replicas_support.await_count == 2


@pytest.mark.asyncio
async def test_refresh_is_bounded_and_honors_explicit_rejection(discovery, monkeypatch):
    del discovery._all_replicas_support
    discovery._replica_model_uid_to_worker = {
        "model-rep0": object(),
        "model-rep1": object(),
    }
    hook = AsyncMock(return_value={"supports_thinking_budget": True})
    monkeypatch.setattr(
        supervisor_module,
        "call_worker_route",
        AsyncMock(return_value=SimpleNamespace(get_reasoning_capabilities=hook)),
    )
    probe = discovery._supports_thinking_budget
    assert await probe("model")
    state = discovery._model_uid_to_replica_info["model"].thinking_budget
    hook.side_effect = RuntimeError("busy")
    state.refresh_at = 0
    assert await probe("model")
    await state.pending
    assert await probe("model")
    assert hook.await_count == 4
    # A transient error cannot extend the last success beyond its hard expiry.
    state.valid_until = 0
    assert not await probe("model")
    hook.side_effect = None
    assert await probe("model")
    hook.return_value = {"supports_thinking_budget": False}
    state.refresh_at = 0
    assert await probe("model")
    await state.pending
    hook.return_value = {"supports_thinking_budget": True}
    assert not await probe("model")
    discovery._model_reload_status["model"] = {"operation_id": "new"}
    assert await probe("model")
    assert hook.await_count == 12


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "reload",
        "scale",
        "replace",
        "_model_reload_tasks",
        "_pd_model_mapping",
        "_initial_model_launches",
    ],
)
async def test_obsolete_probe_cannot_publish_capability(
    discovery, change, capability_probe
):
    _, probe = capability_probe
    info = discovery._model_uid_to_replica_info["model"]

    async def obsolete(*args, **kwargs):
        if change == "reload":
            discovery._model_reload_status["model"] = {"operation_id": "reload"}
        elif change == "scale":
            discovery._refresh_replica_scheduler(info)
        elif change == "replace":
            discovery._model_uid_to_replica_info["model"] = (
                discovery._build_replica_info(2)
            )
        else:
            getattr(discovery, change)["model"] = object()
        return True

    discovery._all_replicas_support.side_effect = obsolete
    assert not await probe("model")
    discovery._model_reload_tasks.clear()
    discovery._pd_model_mapping.clear()
    discovery._initial_model_launches.clear()
    discovery._all_replicas_support.side_effect = None
    discovery._all_replicas_support.return_value = False
    assert not await probe("model")
    assert discovery._all_replicas_support.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("pd", [False, True])
async def test_description_does_not_wait_for_stalled_capability_probes(monkeypatch, pd):
    from xoscar.backends.context import IndigenActorContext
    from xoscar.backends.message import CancelMessage, ResultMessage

    loop = asyncio.get_running_loop()
    cancellations = []
    release_cancellation = asyncio.Event()

    def stalled_call(method, result):
        # The replica never acknowledges cancellation until released.
        reply = loop.create_future()

        class StalledContext(IndigenActorContext):
            async def _call(self, address, message, **kwargs):
                if isinstance(message, CancelMessage):
                    cancellations.append(method)
                    await release_cancellation.wait()
                    reply.set_result(ResultMessage(message.message_id, result=result))
                    return ResultMessage(message.message_id, result=True)
                return reply

        return StalledContext().send(
            xo.ActorRef("stalled:1234", "model-rep0"), (method, 0, (), {})
        )

    model = SimpleNamespace(
        get_reasoning_capabilities=lambda **_: stalled_call(
            "get_reasoning_capabilities", {"supports_thinking_budget": True}
        ),
        supports_chat_priority=lambda **_: stalled_call("supports_chat_priority", True),
        supports_agent_cache_lifecycle=lambda: stalled_call(
            "supports_agent_cache_lifecycle", True
        ),
    )
    tracker = SimpleNamespace(
        get_cache_sessions=lambda _: stalled_call("get_cache_sessions", {})
    )
    monkeypatch.setattr(supervisor_module, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    owner = SupervisorActor.__new__(SupervisorActor)
    owner.describe_model = AsyncMock(
        return_value={"model_type": "LLM", "model_ability": ["chat"]}
    )
    # P/D models skip the agent cache probe.
    owner._block_tracker_mapping = {"model": tracker}
    owner._xavier_cache_mapping = {}
    owner._model_reload_tasks = {}
    owner._model_reload_status = {}
    owner._pd_model_mapping = {"model": model} if pd else {}
    owner._model_uid_to_replica_info = {"model": owner._build_replica_info(1)}
    owner._replica_model_uid_to_worker = {"model-rep0": object()}
    monkeypatch.setattr(
        supervisor_module, "call_worker_route", AsyncMock(return_value=model)
    )
    wait_for = asyncio.wait_for
    monkeypatch.setattr(
        supervisor_module.asyncio, "wait_for", lambda fut, timeout: wait_for(fut, 0.01)
    )

    expected = {"get_reasoning_capabilities", "supports_chat_priority"}
    if not pd:
        expected |= {"get_cache_sessions", "supports_agent_cache_lifecycle"}

    task = asyncio.create_task(owner.describe_running_model("model"))
    try:
        done, _ = await asyncio.wait({task}, timeout=0.5)
        assert task in done, "Model description waited for a stalled replica"
        description = task.result()
        assert description["supports_thinking_budget"] is False
        assert "supports_chat_priority" not in description
        assert "supports_agent_cache_lifecycle" not in description
        # Every timed-out probe, tracker and replica alike, must be cancelled
        # on its actor even though nothing acknowledges the cancellation.
        for _ in range(50):
            if expected <= set(cancellations):
                break
            await asyncio.sleep(0.01)
        assert set(cancellations) == expected
    finally:
        release_cancellation.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_actor_capability_query_serializes_without_reserving_generation():
    from ..model import ModelActor

    model = SimpleNamespace(
        model_family=SimpleNamespace(to_description=lambda: {"model_type": "LLM"}),
        get_reasoning_capabilities=lambda: {"supports_thinking_budget": True},
        supports_chat_priority=lambda: True,
    )
    actor = ModelActor("test:123", "test:345", model, "reasoning-test")
    actor._model_state = "ready"
    assert json.loads(await actor.get_reasoning_capabilities()) == {
        "supports_thinking_budget": True
    }
    assert (
        actor_call(
            actor, "supports_chat_priority", _rpc_correlation_id="describe-model"
        )
        is True
    )
    assert actor._serve_count == 0
