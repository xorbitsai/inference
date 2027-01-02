# CI: linux
"""Chat routing through the management and OpenAI-compatible APIs."""

import asyncio
import json
import logging
import sys
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aioprometheus import Counter, Histogram, Registry
from fastapi import APIRouter, FastAPI, HTTPException, Response

from xinference import constants
from xinference.api import model_request_logging, routing_observability
from xinference.api.routers import routed_models
from xinference.api.routers.providers import commit_local_claim
from xinference.api.tests import test_gateway
from xinference.api.tests.test_gateway import BODY, UID, client_for
from xinference.api.utils import invalidate_model_not_found_cache
from xinference.core.exceptions import (
    InvalidModelRequestError,
    ModelNotReadyError,
    PrefillRedirect,
)

pytestmark = pytest.mark.asyncio
config = test_gateway.config
gateway = test_gateway.gateway
management = test_gateway.management

ROUTES = "/v1/routed_models"
CHAT = "/v1/chat/completions"
ROUTE = {
    "id": "smart-chat",
    "strategy": "local_first",
    "primary": "local",
    "fallback": UID,
    "allow_external": True,
}
PUBLIC = "routed:smart-chat"
PAYLOAD = {**BODY, "model": PUBLIC}


@pytest.fixture
def routing(management):
    api, app = management
    api._router = APIRouter()
    routed_models.register_routes(api)
    app.include_router(api._router)
    api._report_error_event = AsyncMock()
    api._gateway_client = AsyncMock()
    supervisor = api._supervisor_ref
    model = AsyncMock(uid=b"local-0")
    model.is_vllm_backend.return_value = False
    model.chat.return_value = b'{"model":"local","choices":[]}'
    supervisor.get_chat_model.return_value = (model, False)
    supervisor.describe_model.return_value = {"model_family": "llama-3"}
    invalidate_model_not_found_cache("local")
    yield api, app, supervisor, model
    invalidate_model_not_found_cache("local")


async def create(client, **changes):
    response = await client.post(ROUTES, json={**ROUTE, **changes})
    assert response.status_code == 201, response.text
    return response.json()


async def test_unsupported_replica_options_do_not_trigger_external_fallback(routing):
    api, app, supervisor, _ = routing
    supervisor.get_chat_model.side_effect = InvalidModelRequestError(
        "Unsupported combination"
    )
    async with client_for(app) as client:
        await create(client, fallback_on_overload=True)
        response = await client.post(
            "/v1/chat/completions", json={**PAYLOAD, "logprobs": True}
        )
    assert response.status_code == 400
    request = supervisor.get_chat_model.await_args.kwargs["routing_request"]
    assert request["required_features"] == ("logprobs",)
    api._gateway_client.send.assert_not_awaited()


async def test_admin_and_ownership(routing):
    api, app, supervisor, _ = routing
    async with client_for(app) as client:
        assert (
            await client.get(ROUTES, headers={"authorization": "invalid"})
        ).status_code == 403
        supervisor.list_models.return_value = {PUBLIC: {}}
        assert (await client.post(ROUTES, json=ROUTE)).status_code == 409
        supervisor.list_models.return_value = {}
        saved = await create(client)
        assert saved["fallback_on_overload"] is False
        assert (await client.get(ROUTES)).json()["data"] == [saved]
        assert (await client.post(ROUTES, json=ROUTE)).status_code == 409
        launch = AsyncMock()
        with pytest.raises(HTTPException) as error:
            await commit_local_claim(api, PUBLIC, launch)
        assert error.value.status_code == 409
        launch.assert_not_awaited()
        listing = (await client.get("/v1/models")).json()["data"]
        info = (await client.get("/v1/models/" + PUBLIC)).json()
        assert info["virtual_model_type"] == "routed"
        assert info["strategy"] == "local_first"
        assert "fallback" not in info and "primary" not in info
        assert any(m["id"] == PUBLIC for m in listing)

        path = ROUTES + "/smart-chat"
        updated = await client.put(path, json={**saved, "enabled": False})
        assert updated.status_code == 200
        assert (await client.put(path, json=saved)).status_code == 409
        assert (
            await client.delete(path, params={"revision": saved["revision"]})
        ).status_code == 409
        assert PUBLIC not in (await client.get("/v1/models")).text
        await commit_local_claim(api, PUBLIC, launch)
        launch.assert_awaited_once()
        assert (
            await client.delete(path, params={"revision": updated.json()["revision"]})
        ).status_code == 200
        assert (await client.get(ROUTES)).json()["data"] == []


@pytest.mark.parametrize(
    "update",
    [
        {"primary": PUBLIC},
        {"primary": "external:foo"},
        {"fallback": "local"},
        {"fallback": "external:missing"},
        {"allow_external": False},
        {"allow_external": 1},
        {"fallback_on_overload": "false"},
        {"strategy": "other"},
        {"id": "../bad"},
        {"api_key": "private"},
    ],
)
async def test_requires_explicit_valid_configuration(routing, update):
    _, app, _, _ = routing
    async with client_for(app) as client:
        response = await client.post(ROUTES, json={**ROUTE, **update})
        assert response.status_code == 422
        assert "private" not in response.text


async def test_local_preferred_and_authorized(routing):
    api, app, supervisor, local = routing
    async with client_for(app) as client:
        await create(client)
        api._gateway_models = {}
        res = await client.post(CHAT, json={**PAYLOAD, "routing_key": "session"})
        assert res.status_code == 200, res.text
        assert res.json()["model"] == "local"
        assert supervisor.get_chat_model.await_args.args[0] == "local"
        assert supervisor.get_chat_model.await_args.args[1] not in (None, "session")
        local.chat.assert_awaited_once()
        local.can_accept_chat_request.assert_not_awaited()
        api._gateway_client.send.assert_not_awaited()
        checks = api._advanced_auth_service.validate_model_access.call_args_list
        assert [call.args[1] for call in checks] == [PUBLIC, "local"]


@pytest.mark.parametrize("reason", ["missing", "loading", "busy"])
@pytest.mark.parametrize("stream", [False, True])
async def test_pre_dispatch_fallback(routing, reason, stream, caplog):
    api, app, supervisor, local = routing
    expected = b"data: [DONE]\n\n" if stream else b'{"choices":[]}'
    api._gateway_client.send.return_value = httpx.Response(
        200, stream=httpx.ByteStream(expected)
    )
    async with client_for(app) as client:
        await create(client, fallback_on_overload=reason == "busy")
        if reason == "missing":
            supervisor.get_chat_model.side_effect = ValueError("missing")
            supervisor.list_models.return_value = {}
        elif reason == "loading":
            supervisor.get_chat_model.side_effect = ModelNotReadyError("loading")
        else:
            local.can_accept_chat_request.return_value = False
        payload = {**PAYLOAD, "stream": stream, "max_completion_tokens": 16}
        res = await client.post(
            CHAT,
            json={
                **payload,
                "routing_key": "key",
                "cache_session": "private",
                "request_id": "request",
            },
        )
        assert res.status_code == 200, res.text
        assert res.content == expected
        api._report_error_event.assert_not_awaited()
        assert not any(record.levelname == "ERROR" for record in caplog.records)
        if reason == "busy":
            assert supervisor.get_chat_model.await_args.kwargs["routing_request"][
                "check_capacity"
            ]
        local.chat.assert_not_awaited()
        api._gateway_client.send.assert_awaited_once()
        upstream = api._gateway_client.send.await_args.args[0]
        assert json.loads(upstream.content) == {**payload, "model": "vendor/model-1"}
        assert upstream.headers["authorization"] == "Bearer test-provider-key"
        checks = api._advanced_auth_service.validate_model_access.call_args_list
        assert [call.args[1] for call in checks] == [PUBLIC, "local", UID]


async def test_rejections_are_never_retried(routing, monkeypatch):
    api, app, supervisor, _ = routing
    async with client_for(app) as client:
        await create(client)
        supervisor.get_chat_model.side_effect = ModelNotReadyError("loading")
        for denied in (PUBLIC, "local", UID):
            api._advanced_auth_service.validate_model_access.side_effect = (
                lambda token, uid, kind: uid != denied
            )
            assert (await client.post(CHAT, json=PAYLOAD)).status_code == 403
        api._advanced_auth_service.validate_model_access.side_effect = None
        for header, expected in (("true", 503), ("maybe", 400)):
            res = await client.post(
                CHAT, json=PAYLOAD, headers={"X-Xinference-Local-Only": header}
            )
            assert res.status_code == expected
        assert (
            await client.post(CHAT, json={**PAYLOAD, "cache_salt": "tenant"})
        ).status_code == 400
        supervisor.get_chat_model.side_effect = RuntimeError("unknown")
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 500
        supervisor.get_chat_model.side_effect = ValueError(
            "other error for existing model"
        )
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 404
        deny = AsyncMock(return_value=Response(status_code=429))
        monkeypatch.setattr(
            "xinference.api.handlers.chat._run_inference_admission", deny
        )
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 429
        assert deny.await_args.args[1] == PUBLIC
    api._gateway_client.send.assert_not_awaited()


async def test_conflict_and_disabled_provider_fail_closed(routing):
    api, app, supervisor, _ = routing
    async with client_for(app) as client:
        await create(client)
        supervisor.get_chat_model.side_effect = ModelNotReadyError("loading")
        for collision in (PUBLIC, "local", UID):
            supervisor.resolve_token_router_runtime.side_effect = lambda uid: (
                {} if uid == collision else None
            )
            assert (await client.post(CHAT, json=PAYLOAD)).status_code == 409
        supervisor.resolve_token_router_runtime.side_effect = None
        api._gateway_models = {}
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 503
    api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize("stream", [False, True])
async def test_do_not_replay_after_dispatch(routing, stream):
    api, app, supervisor, local = routing

    async def partial():
        yield '{"choices":[{"delta":{"content":"partial"}}]}'
        raise RuntimeError("failed after first chunk")

    if stream:
        local.chat.return_value = partial()
    else:
        local.chat.side_effect = RuntimeError("failed during dispatch")
    supervisor.get_chat_model.return_value = (local, True)
    async with client_for(app) as client:
        await create(client, fallback_on_overload=True)
        res = await client.post(CHAT, json={**PAYLOAD, "stream": stream})
        if stream:
            assert "partial" in res.text and "error" in res.text
        else:
            assert res.status_code == 500
        local.can_accept_chat_request.assert_not_awaited()
        local.chat.assert_awaited_once()
        api._gateway_client.send.assert_not_awaited()


async def test_disabled_during_lookup_revokes_fallback(routing):
    api, app, supervisor, _ = routing
    async with client_for(app) as client:
        saved = await create(client)

        async def disable(*args, **kwargs):
            response = await client.put(
                ROUTES + "/smart-chat", json={**saved, "enabled": False}
            )
            assert response.status_code == 200
            raise ModelNotReadyError("loading")

        supervisor.get_chat_model.side_effect = disable
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 409
    api._gateway_client.send.assert_not_awaited()


async def test_reject_non_chat_primary_and_direct_egress(routing):
    api, app, supervisor, _ = routing
    async with client_for(app) as client:
        for info in (
            {"model_type": "embedding"},
            {"model_type": "LLM", "model_ability": ["generate"]},
        ):
            supervisor.list_models.return_value = {"local": info}
            assert (await client.post(ROUTES, json=ROUTE)).status_code == 422
        response = await client.post(
            CHAT, json=BODY, headers={"X-Xinference-Local-Only": "true"}
        )
        assert response.status_code == 403
    api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize("failure", [TimeoutError(), AttributeError()])
async def test_unknown_capacity_keeps_request_local(routing, failure):
    api, app, _, local = routing
    local.can_accept_chat_request.side_effect = failure
    async with client_for(app) as client:
        await create(client, fallback_on_overload=True)
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 200
        local.can_accept_chat_request.assert_awaited_once()
        local.chat.assert_awaited_once()
    api._gateway_client.send.assert_not_awaited()


async def test_corrupt_route_is_isolated_until_file_changes(routing, caplog):
    api, app, _, _ = routing
    async with client_for(app) as client:
        saved = await create(client)
        healthy = await create(client, id="healthy")
        assert (await client.get("/v1/models/" + PUBLIC)).status_code == 200
        path = api._routed_model_store._path(PUBLIC)
        for count, content in enumerate(("{", json.dumps(healthy)), 1):
            path.write_text(content, encoding="utf-8")
            for _ in range(2):
                assert (await client.get(ROUTES)).json()["data"] == [healthy]
                listing = (await client.get("/v1/models")).json()["data"]
                ids = {model["id"] for model in listing}
                assert "routed:healthy" in ids and PUBLIC not in ids
                assert (await client.post(CHAT, json=PAYLOAD)).status_code == 503
                assert (await client.post(ROUTES, json=ROUTE)).status_code == 503
            assert caplog.text.count("Cannot read routed model configuration") == count
        path.write_text(json.dumps(saved), encoding="utf-8")
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 200
    api._gateway_client.send.assert_not_awaited()


async def test_full_replacement_requires_consent_and_applies_defaults(routing):
    _, app, _, _ = routing
    async with client_for(app) as client:
        for field in ("allow_external", "fallback"):
            incomplete = {k: v for k, v in ROUTE.items() if k != field}
            assert (await client.post(ROUTES, json=incomplete)).status_code == 422
        saved = await create(client, enabled=False, fallback_on_overload=True)
        payload = {**ROUTE, "revision": saved["revision"]}
        path = ROUTES + "/smart-chat"
        assert (
            await client.put(path, json={**payload, "allow_external": False})
        ).status_code == 422
        updated = (await client.put(path, json=payload)).json()
        assert updated["enabled"] is True
        assert updated["fallback_on_overload"] is False


@pytest.mark.parametrize("stage", ["is_vllm_backend", "describe_model"])
@pytest.mark.parametrize("failure", ["missing", "loading", "invalid", "unknown"])
async def test_metadata_failure_before_dispatch(observed, caplog, stage, failure):
    api, app, supervisor, local, _ = observed
    supervisor.get_chat_model.return_value = (local, True)
    probe = (
        local.is_vllm_backend
        if stage == "is_vllm_backend"
        else supervisor.describe_model
    )
    async with client_for(app) as client:
        await create(client)
        probe.side_effect = (
            ModelNotReadyError("loading")
            if failure == "loading"
            else ValueError("missing")
        )
        if failure == "missing":
            supervisor.list_models.return_value = {}
        if failure == "unknown":
            probe.side_effect = RuntimeError("metadata lookup failed")

        async def send(*args, **kwargs):
            assert (
                local.release_chat_reservation.await_count
                == supervisor.get_chat_model.await_count
            )
            return httpx.Response(200, stream=httpx.ByteStream(b'{"choices":[]}'))

        api._gateway_client.send.side_effect = send
        response = await client.post(CHAT, json=PAYLOAD)
        local.chat.assert_not_awaited()
        if failure in ("invalid", "unknown"):
            assert response.status_code == (400 if failure == "invalid" else 500)
            (event,) = route_events(caplog)
            assert event["backend"] is None
            if failure == "invalid":
                assert event["reason"] == "lookup_failed"
            api._report_error_event.assert_awaited_once()
            api._gateway_client.send.assert_not_awaited()
        else:
            api._report_error_event.assert_not_awaited()
            assert response.status_code == 200
            api._gateway_client.send.assert_awaited_once()
        assert local.release_chat_reservation.await_count == (
            2 if failure == "loading" else 1
        )


async def test_routed_prefill_handoff_stays_on_selected_model(observed, monkeypatch):
    monkeypatch.setenv("XINFERENCE_XL_PREFILL_ROUTING", "1")
    monkeypatch.setenv("XINFERENCE_XL_PREFILL_RESELECT", "1")
    api, app, supervisor, first, _ = observed
    first.is_vllm_backend.return_value = True
    first.preflight_multimodal_request.return_value = {}
    sibling = AsyncMock(uid=b"local-1")
    sibling.chat.return_value = b'{"choices":[]}'
    first.chat.side_effect = PrefillRedirect(sibling, "pr-sibling")
    supervisor.get_chat_model.return_value = (first, True, False)
    async with client_for(app) as client:
        await create(client, fallback_on_overload=True)
        response = await client.post(
            CHAT,
            json={**PAYLOAD, "messages": [{"role": "user", "content": "x" * 9000}]},
        )
    assert response.status_code == 200
    assert response.headers["x-xinference-router-backend"] == "local"
    assert response.headers["x-xinference-router-attempts"] == "1"
    supervisor.get_chat_model.assert_awaited_once()
    selection = supervisor.get_chat_model.await_args
    options = selection.kwargs["routing_request"]
    assert options["allow_prefill_reselect"] and options["check_capacity"]
    assert first.chat.await_args.kwargs["_chat_reservation_id"] == selection.args[2]
    assert sibling.chat.await_args.kwargs["_chat_reservation_id"] == "pr-sibling"
    api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize(
    "options",
    [{"routing_key": "abc"}, {"messages": [{"role": "user", "content": "x" * 9000}]}],
)
async def test_reselect_local_sibling_before_external_fallback(routing, options):
    api, app, supervisor, first = routing
    sibling = AsyncMock(uid=b"local-1")
    sibling.is_vllm_backend.return_value = False
    sibling.chat.return_value = b'{"choices":[]}'
    supervisor.get_chat_model.side_effect = [(first, True), (sibling, True)]
    supervisor.describe_model.side_effect = [
        ModelNotReadyError("stopped"),
        {"model_family": "llama-3"},
    ]
    async with client_for(app) as client:
        await create(client)
        response = await client.post(CHAT, json={**PAYLOAD, **options})
        assert response.status_code == 200
        initial, retry = supervisor.get_chat_model.await_args_list
        assert initial.args[1] == retry.args[1]
        assert initial.args[2] != retry.args[2]
        assert "prefix_hint" not in retry.kwargs["routing_request"]
        assert "allow_prefill_reselect" not in retry.kwargs["routing_request"]
        first.release_chat_reservation.assert_awaited_once_with(initial.args[2])
        first.chat.assert_not_awaited()
        assert sibling.chat.await_args.kwargs["_chat_reservation_id"] == retry.args[2]
        api._gateway_client.send.assert_not_awaited()


def ordered(*uids, **options):
    return {
        "id": "smart-chat",
        "strategy": "fallback",
        "targets": [{"model": uid} for uid in uids],
        **options,
    }


async def test_ordered_replacement_at_target_limit_and_delete(routing):
    _, app, _, _ = routing
    path = ROUTES + "/smart-chat"
    async with client_for(app) as client:
        config = ordered(
            "local", UID, allow_external=True, fallback_on_overload=True, enabled=False
        )
        created = await client.post(ROUTES, json=config)
        assert created.status_code == 201
        stale = {"revision": created.json()["revision"]}
        replacement = ordered(*(f"model-{i}" for i in range(8)), **stale)
        updated = await client.put(path, json=replacement)
        assert updated.status_code == 200
        saved = updated.json()
        assert saved["targets"] == replacement["targets"]
        assert saved["enabled"] is True
        assert saved["allow_external"] is False
        assert saved["fallback_on_overload"] is False
        assert (await client.put(path, json=replacement)).status_code == 409
        assert (await client.delete(path, params=stale)).status_code == 409
        assert (await client.get(ROUTES)).json()["data"] == [saved]
        current = {"revision": saved["revision"]}
        assert (await client.delete(path, params=current)).status_code == 200
        assert (await client.get(ROUTES)).json()["data"] == []


async def test_ordered_edit_during_selection_stops_before_next_local(routing):
    api, app, supervisor, _ = routing
    async with client_for(app) as client:
        config = ordered("loading", "local", UID, allow_external=True)
        created = await client.post(ROUTES, json=config)
        assert created.status_code == 201

        async def edit(*args, **kwargs):
            replacement = ordered(
                "loading", "other", revision=created.json()["revision"]
            )
            updated = await client.put(ROUTES + "/smart-chat", json=replacement)
            assert updated.status_code == 200
            raise ModelNotReadyError("loading")

        supervisor.get_chat_model.side_effect = edit
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 409
        supervisor.get_chat_model.assert_awaited_once()
        api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize("reason", ["missing", "loading", "mid_chain_overload"])
async def test_ordered_logit_bias_reaches_external_after_local_fallback(
    routing, reason
):
    api, app, supervisor, local = routing
    targets = ["local", UID]
    if reason == "missing":
        supervisor.list_models.return_value = {}
        supervisor.get_chat_model.side_effect = ValueError("missing")
    elif reason == "loading":
        supervisor.get_chat_model.side_effect = ModelNotReadyError("loading")
    else:
        targets.insert(0, "loading")
        supervisor.get_chat_model.side_effect = [
            ModelNotReadyError("loading"),
            (local, False),
        ]
        local.can_accept_chat_request.return_value = False
    config = ordered(
        *targets,
        allow_external=True,
        fallback_on_overload=reason == "mid_chain_overload",
    )
    api._gateway_client.send.return_value = httpx.Response(
        200, stream=httpx.ByteStream(b'{"choices":[]}')
    )
    async with client_for(app) as client:
        assert (await client.post(ROUTES, json=config)).status_code == 201
        payload = {**PAYLOAD, "logit_bias": {"10": 1}}
        result = await client.post(CHAT, json=payload)
        assert result.status_code == 200, result.text
        assert [
            c.args[0] for c in supervisor.get_chat_model.await_args_list
        ] == targets[:-1]
        if reason == "mid_chain_overload":
            local.can_accept_chat_request.assert_awaited_once()
        local.chat.assert_not_awaited()
        api._gateway_client.send.assert_awaited_once()
        sent = api._gateway_client.send.await_args.args[0]
        assert json.loads(sent.content)["logit_bias"] == payload["logit_bias"]


@pytest.mark.parametrize(
    "route_config", [ROUTE, ordered("local", UID, allow_external=True)]
)
async def test_logit_bias_never_bypasses_available_local(routing, route_config):
    api, app, supervisor, local = routing
    supervisor.get_chat_model.return_value = (local, True)
    async with client_for(app) as client:
        assert (await client.post(ROUTES, json=route_config)).status_code == 201
        result = await client.post(CHAT, json={**PAYLOAD, "logit_bias": {"10": 1}})
        assert result.status_code == 501
        if route_config["strategy"] == "fallback":
            supervisor.get_chat_model.assert_awaited_once()
            reservation = supervisor.get_chat_model.await_args.args[2]
            local.release_chat_reservation.assert_awaited_once_with(reservation)
        else:
            supervisor.get_chat_model.assert_not_awaited()
        local.chat.assert_not_awaited()
        api._gateway_client.send.assert_not_awaited()


async def test_ordered_local_configuration_and_dispatch(routing):
    api, app, supervisor, local = routing
    config = ordered("loading", "local", "unused")
    async with client_for(app) as client:
        response = await client.post(ROUTES, json=config)
        assert response.status_code == 201
        saved = response.json()
        assert saved["allow_external"] is False
        assert saved["targets"] == config["targets"]
        api._routed_model_store = None
        assert (await client.get(ROUTES)).json()["data"] == [saved]
        info = (await client.get("/v1/models/" + PUBLIC)).json()
        assert info["strategy"] == "fallback" and "targets" not in info
        supervisor.get_chat_model.side_effect = [
            ModelNotReadyError("loading"),
            (local, True),
        ]
        res = await client.post(CHAT, json={**PAYLOAD, "routing_key": "session"})
        assert res.status_code == 200
        first, second = supervisor.get_chat_model.await_args_list
        assert [first.args[0], second.args[0]] == ["loading", "local"]
        assert first.args[1] == second.args[1] and first.args[2] != second.args[2]
        assert local.chat.await_args.kwargs["_chat_reservation_id"] == second.args[2]
        assert supervisor.describe_model.await_args.args[0] == "local"
        api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize(
    "config",
    [
        ordered("local"),
        ordered(*map(str, range(9))),
        ordered("local", "local"),
        ordered("local", PUBLIC),
        ordered("local", None),
        ordered("local", "external:"),
        ordered("local", UID),
        ordered(UID, "local", allow_external=1),
        ordered("external:unknown", "local", allow_external=True),
        ordered("local", "other", primary="local"),
        ordered(
            "local",
            "other",
            targets=[{"model": "local"}, {"model": "other", "url": "private"}],
        ),
        ordered("local", "embed"),
        ordered("local", "router"),
    ],
)
async def test_reject_invalid_ordered_targets(routing, config):
    _, app, supervisor, _ = routing
    supervisor.list_models.return_value["embed"] = {"model_type": "embedding"}
    supervisor.resolve_token_router_runtime.side_effect = lambda uid: (
        {} if uid == "router" else None
    )
    async with client_for(app) as client:
        response = await client.post(ROUTES, json=config)
        assert response.status_code == 422, response.text
        assert "private" not in response.text


@pytest.mark.parametrize("isolation", ["header", "salt", "disabled"])
async def test_mixed_targets_skip_unavailable_external(observed, caplog, isolation):
    api, app, supervisor, local, _ = observed
    busy = AsyncMock()
    busy.can_accept_chat_request.return_value = False
    supervisor.get_chat_model.side_effect = [(busy, False), (local, False)]
    async with client_for(app) as client:
        config = ordered(
            "busy", UID, "local", allow_external=True, fallback_on_overload=True
        )
        assert (await client.post(ROUTES, json=config)).status_code == 201
        if isolation == "disabled":
            api._gateway_models = {}
        headers = {"X-Xinference-Local-Only": "true"} if isolation == "header" else {}
        data = {**PAYLOAD, "cache_salt": "tenant"} if isolation == "salt" else PAYLOAD
        result = await client.post(CHAT, json=data, headers=headers)
        assert result.status_code == 200, result.text
        assert [c.args[0] for c in supervisor.get_chat_model.await_args_list] == [
            "busy",
            "local",
        ]
        (event,) = route_events(caplog)
        if isolation == "disabled":
            assert event["reason"] == "alias_unavailable"
        else:
            assert event["reason"] == "overloaded"
            assert UID not in str(event) and "tenant" not in str(event)
        busy.chat.assert_not_awaited()
        local.chat.assert_awaited_once()
        api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize(
    "failure", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout]
)
async def test_external_chain_uses_distinct_credentials_before_dispatch(
    routing, failure, monkeypatch
):
    api, app, supervisor, _ = routing
    api._gateway_models["external:next"] = replace(
        api._gateway_models[UID],
        url="https://second.example/v1/chat/completions",
        api_key="second-key",
    )
    async with client_for(app) as client:
        config = ordered(UID, "external:next", allow_external=True)
        assert (await client.post(ROUTES, json=config)).status_code == 201
        res = await client.post(
            CHAT, json=PAYLOAD, headers={"X-Xinference-Local-Only": "true"}
        )
        assert res.status_code == 403
        assert (
            await client.post(CHAT, json={**PAYLOAD, "cache_salt": "tenant"})
        ).status_code == 400
        api._gateway_client.send.assert_not_awaited()
        admission = AsyncMock(return_value=None)
        monkeypatch.setattr(
            "xinference.api.handlers.chat._run_inference_admission", admission
        )
        api._gateway_client.send.side_effect = [
            failure("not connected"),
            httpx.Response(200, stream=httpx.ByteStream(b'{"choices":[]}')),
        ]
        res = await client.post(CHAT, json={**PAYLOAD, "max_completion_tokens": 8})
        assert res.status_code == 200
        admission.assert_awaited_once()
        assert admission.await_args.args[1] == PUBLIC
        first, second = [c.args[0] for c in api._gateway_client.send.await_args_list]
        assert first.headers["authorization"] == "Bearer test-provider-key"
        assert second.url.host == "second.example"
        assert second.headers["authorization"] == "Bearer second-key"
        assert (
            json.loads(first.content)
            == json.loads(second.content)
            == {**BODY, "model": "vendor/model-1", "max_completion_tokens": 8}
        )
        supervisor.get_chat_model.assert_not_awaited()


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (httpx.ConnectError("offline"), 200),
        (httpx.ReadTimeout("timeout"), 504),
        (httpx.WriteTimeout("timeout"), 504),
        (httpx.WriteError("write"), 502),
        (httpx.Response(429), 429),
        (httpx.Response(503), 503),
    ],
)
async def test_external_to_local_only_on_connection_failure(routing, outcome, status):
    api, app, _, local = routing
    async with client_for(app) as client:
        config = ordered(UID, "local", allow_external=True)
        assert (await client.post(ROUTES, json=config)).status_code == 201
        api._gateway_client.send.side_effect = [outcome]
        res = await client.post(CHAT, json=PAYLOAD)
        assert res.status_code == status
        assert local.chat.await_count == (1 if status == 200 else 0)
        api._gateway_client.send.assert_awaited_once()


async def test_deny_middle_target_stops_chain(routing):
    api, app, supervisor, local = routing
    async with client_for(app) as client:
        config = ordered("loading", UID, "local", allow_external=True)
        assert (await client.post(ROUTES, json=config)).status_code == 201
        supervisor.get_chat_model.side_effect = [
            ModelNotReadyError("loading"),
            (local, False),
        ]
        api._advanced_auth_service.validate_model_access.side_effect = (
            lambda token, uid, kind: uid != UID
        )
        assert (await client.post(CHAT, json=PAYLOAD)).status_code == 403
        supervisor.get_chat_model.assert_awaited_once()
        api._gateway_client.send.assert_not_awaited()


@pytest.mark.parametrize("stream", [False, True])
async def test_partial_provider_response_is_never_replayed(observed, caplog, stream):
    class BrokenBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: partial\n\n"
            raise httpx.ReadError("disconnected")

    api, app, supervisor, _, _ = observed
    upstream = httpx.Response(200, stream=BrokenBody())
    api._gateway_client.send.return_value = upstream
    # A streaming response has already sent the status line when its body fails.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://xinference",
        headers={"authorization": "Bearer client-key"},
    ) as client:
        config = ordered(UID, "local", allow_external=True)
        assert (await client.post(ROUTES, json=config)).status_code == 201
        result = await client.post(CHAT, json={**PAYLOAD, "stream": stream})
        if stream:
            assert result.status_code == 200 and "partial" in result.text
        else:
            assert result.status_code == 502 and "partial" not in result.text
        (event,) = route_events(caplog)
        assert event["outcome"] == "failed" and event["backend"] == UID
        assert event["status_code"] == result.status_code
        assert upstream.is_closed
        api._gateway_client.send.assert_awaited_once()
        supervisor.get_chat_model.assert_not_awaited()


async def test_release_failed_local_before_selecting_next_model(routing):
    api, app, supervisor, local = routing
    departed = AsyncMock(uid=b"departed-0")
    departed.is_vllm_backend.side_effect = ValueError("gone")

    async def select(uid, key, reservation, **kwargs):
        if uid == "departed":
            return departed, True, True
        initial = supervisor.get_chat_model.await_args_list[0].args[2]
        departed.release_chat_reservation.assert_awaited_once_with(initial)
        assert uid == "local" and reservation != initial
        return local, True, True

    supervisor.get_chat_model.side_effect = select
    async with client_for(app) as client:
        config = ordered("departed", "local", UID, allow_external=True)
        assert (await client.post(ROUTES, json=config)).status_code == 201
        result = await client.post(
            CHAT, json={**PAYLOAD, "routing_key": "conversation"}
        )
        assert result.status_code == 200
        departed.chat.assert_not_awaited()
        local.chat.assert_awaited_once()
        api._gateway_client.send.assert_not_awaited()


@pytest.fixture
def observed(routing, monkeypatch, caplog):
    """Exercise the production response lifecycle with an isolated metrics registry."""
    from xinference.core import metrics

    api, _, supervisor, local = routing
    app = FastAPI()
    app.state.api = api
    app.include_router(api._router)
    app.router.route_class = model_request_logging.ModelRequestLoggingRoute
    app.post(CHAT)(api.create_chat_completion)
    monkeypatch.setattr(
        model_request_logging, "XINFERENCE_MODEL_REQUEST_LOG_ENABLED", False
    )
    monkeypatch.setenv("XINFERENCE_DISABLE_METRICS", "0")
    registry = Registry()
    for name, cls in (
        ("routed_chat_requests_total", Counter),
        ("routed_chat_fallbacks_total", Counter),
        ("routed_chat_duration_seconds", Histogram),
    ):
        collector = getattr(metrics, name)
        monkeypatch.setattr(metrics, name, cls(collector.name, name, registry=registry))
    caplog.set_level(logging.INFO, logger=routing_observability.__name__)
    return api, app, supervisor, local, metrics


def route_events(caplog):
    return [
        json.loads(record.getMessage().removeprefix("routed_chat "))
        for record in caplog.records
        if record.name == routing_observability.__name__
        and record.levelno == logging.INFO
    ]


@pytest.mark.parametrize(
    "metadata_error, status",
    [(None, 501), (ModelNotReadyError("loading"), 503), (ValueError("invalid"), 400)],
)
async def test_local_selection_survives_preflight_failure(
    observed, caplog, metadata_error, status
):
    api, app, supervisor, local, metrics = observed
    supervisor.get_chat_model.side_effect = [
        ModelNotReadyError("loading"),
        (local, True),
    ]
    supervisor.describe_model.side_effect = metadata_error
    payload = (
        PAYLOAD if metadata_error is not None else {**PAYLOAD, "logit_bias": {"10": 1}}
    )
    async with client_for(app) as client:
        config = ordered("loading", "local")
        assert (await client.post(ROUTES, json=config)).status_code == 201
        response = await client.post(CHAT, json=payload)

    assert response.status_code == status
    assert "x-xinference-router-backend" not in response.headers
    local.chat.assert_not_awaited()
    local.release_chat_reservation.assert_awaited_once()
    api._gateway_client.send.assert_not_awaited()
    (event,) = route_events(caplog)
    assert event["backend"] == "local" and event["reason"] == "not_ready"
    assert [a["result"] for a in event["attempts"]] == ["not_ready", "selected"]
    assert event["outcome"] == "failed" and event["status_code"] == status
    labels = {
        "strategy": "fallback",
        "target_type": "local",
        "stream": "false",
        "outcome": "failed",
    }
    assert metrics.routed_chat_requests_total.get_all() == [(labels, 1)]


@pytest.mark.parametrize("stream", [False, True])
async def test_ordered_trace_and_metrics(observed, caplog, stream):
    api, app, supervisor, busy, metrics = observed
    api._gateway_models["external:next"] = replace(
        api._gateway_models[UID], provider_name="云 API 100%"
    )
    supervisor.get_chat_model.side_effect = [
        ModelNotReadyError("private"),
        (busy, False),
    ]
    busy.can_accept_chat_request.return_value = False
    expected = b"data: [DONE]\n\n" if stream else b'{"choices":[]}'
    api._gateway_client.send.side_effect = [
        httpx.ConnectError("private"),
        httpx.Response(200, stream=httpx.ByteStream(expected)),
    ]
    async with client_for(app) as client:
        config = ordered(
            "loading",
            "local",
            UID,
            "external:next",
            allow_external=True,
            fallback_on_overload=True,
        )
        assert (await client.post(ROUTES, json=config)).status_code == 201
        response = await client.post(
            CHAT,
            json={**PAYLOAD, "stream": stream, "routing_key": "private"},
            headers={"X-Request-ID": "req-ordered"},
        )
    assert response.content == expected
    assert response.headers["x-request-id"] == "req-ordered"
    assert response.headers["x-xinference-router-strategy"] == "fallback"
    assert response.headers["x-xinference-router-backend"] == "external:next"
    assert (
        response.headers["x-xinference-router-provider"] == "%E4%BA%91%20API%20100%25"
    )
    assert response.headers["x-xinference-router-reason"] == "connect_failed"
    assert response.headers["x-xinference-router-attempts"] == "4"
    (event,) = route_events(caplog)
    assert event["request_id"] == "req-ordered" and event["route"] == PUBLIC
    assert event["backend"] == "external:next" and event["provider"] == "云 API 100%"
    assert event["outcome"] == "success" and event["stream"] is stream
    assert event["elapsed_ms"] >= 0
    assert [a["target"] for a in event["attempts"]] == [
        "loading",
        "local",
        UID,
        "external:next",
    ]
    reasons = ["not_ready", "overloaded", "connect_failed"]
    assert [a["result"] for a in event["attempts"]] == [*reasons, "selected"]
    for secret in (
        "hello",
        "private",
        "test-provider-key",
        "vendor/model-1",
        "provider.example",
    ):
        assert secret not in str(event) and secret not in str(response.headers)
    labels = {
        "strategy": "fallback",
        "target_type": "external",
        "stream": str(stream).lower(),
    }
    assert metrics.routed_chat_requests_total.get({**labels, "outcome": "success"}) == 1
    histogram = metrics.routed_chat_duration_seconds.get(labels)
    assert histogram["count"] == 1
    assert round(histogram["sum"] * 1000, 3) == event["elapsed_ms"]
    for reason in reasons:
        assert (
            metrics.routed_chat_fallbacks_total.get(
                {"strategy": "fallback", "reason": reason}
            )
            == 1
        )


@pytest.mark.parametrize("log_body", [False, True])
async def test_local_stream_failure_counted_once(
    observed, caplog, monkeypatch, log_body
):
    api, app, _, local, metrics = observed
    monkeypatch.setattr(
        model_request_logging, "XINFERENCE_MODEL_REQUEST_LOG_ENABLED", log_body
    )
    monkeypatch.setattr(model_request_logging, "_write_event", Mock())
    before_failure = []

    async def partial():
        yield '{"choices":[{"delta":{"content":"partial"}}]}'
        before_failure.extend(route_events(caplog))
        raise RuntimeError("generation failed")

    local.chat.return_value = partial()
    async with client_for(app) as client:
        await create(client)
        response = await client.post(CHAT, json={**PAYLOAD, "stream": True})
    assert (
        response.status_code == 200
        and "partial" in response.text
        and "error" in response.text
    )
    assert not before_failure
    assert response.headers["x-xinference-router-strategy"] == "local_first"
    assert response.headers["x-xinference-router-backend"] == "local"
    assert response.headers["x-xinference-router-reason"] == "primary"
    assert "x-xinference-router-provider" not in response.headers
    (event,) = route_events(caplog)
    assert event["status_code"] == 200 and event["outcome"] == "failed"
    assert "partial" not in str(event) and "generation failed" not in str(event)
    assert metrics.routed_chat_requests_total.get_all() == [
        (
            {
                "strategy": "local_first",
                "target_type": "local",
                "stream": "true",
                "outcome": "failed",
            },
            1,
        )
    ]
    assert not metrics.routed_chat_fallbacks_total.get_all()
    api._gateway_client.send.assert_not_awaited()


async def test_denial_hides_unauthorized_target(observed, caplog):
    api, app, supervisor, _, metrics = observed
    supervisor.get_chat_model.side_effect = ModelNotReadyError("private")
    async with client_for(app) as client:
        await create(client)
        api._advanced_auth_service.validate_model_access.side_effect = (
            lambda token, uid, kind: uid != UID
        )
        response = await client.post(CHAT, json=PAYLOAD)
    assert response.status_code == 403
    assert not any(k.startswith("x-xinference-router-") for k in response.headers)
    (event,) = route_events(caplog)
    assert event["backend"] is None and event["outcome"] == "failed"
    assert UID not in str(event) and "private" not in str(event)
    assert not metrics.routed_chat_fallbacks_total.get_all()
    api._gateway_client.send.assert_not_awaited()


async def test_primary_local_trace_and_direct_call_isolation(
    observed, caplog, monkeypatch
):
    api, app, _, _, metrics = observed
    span = Mock()
    monkeypatch.setattr(constants, "XINFERENCE_ENABLE_OTEL", True)
    monkeypatch.setitem(
        sys.modules, "opentelemetry.trace", Mock(get_current_span=lambda: span)
    )
    monkeypatch.setenv("XINFERENCE_DISABLE_METRICS", "1")
    async with client_for(app) as client:
        await create(client)
        response = await client.post(CHAT, json=PAYLOAD)
        assert response.status_code == 200
        span.set_attribute.assert_any_call("xinference.router.backend", "local")
        span.set_attribute.assert_any_call(
            "xinference.router.request_id", response.headers["x-request-id"]
        )
        span.add_event.assert_called_once_with(
            "xinference.router.attempt", {"target": "local", "result": "selected"}
        )
        api._gateway_client.send.return_value = httpx.Response(
            200, stream=httpx.ByteStream(b'{"choices":[]}')
        )
        direct = await client.post(CHAT, json=BODY)
        assert direct.status_code == 200
        assert not any(k.startswith("x-xinference-router-") for k in direct.headers)
    assert len(route_events(caplog)) == 1
    assert not metrics.routed_chat_requests_total.get_all()


async def test_routed_stream_disconnect_without_body_logging(observed, caplog):
    api, app, _, local, metrics = observed
    first = asyncio.Event()
    body = json.dumps({**PAYLOAD, "stream": True}).encode()
    sent = False

    async def chunks():
        yield '{"choices":[]}'
        await asyncio.Event().wait()

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body}
        await first.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first.set()

    local.chat.return_value = chunks()
    async with client_for(app) as client:
        await create(client)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "method": "POST",
        "path": CHAT,
        "query_string": b"",
        "client": ("127.0.0.1", 123),
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer client-key"),
        ],
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert first.is_set()
    (event,) = route_events(caplog)
    assert event["outcome"] == "client_disconnected"
    assert (
        metrics.routed_chat_requests_total.get_all()[0][0]["outcome"]
        == "client_disconnected"
    )
    api._gateway_client.send.assert_not_awaited()


async def test_exhausted_chain_and_telemetry_failure(observed, caplog, monkeypatch):
    api, app, supervisor, _, metrics = observed
    supervisor.get_chat_model.side_effect = ModelNotReadyError("loading")
    api._gateway_client.send.side_effect = httpx.ConnectTimeout("private")
    async with client_for(app) as client:
        await create(client)
        result = await client.post(CHAT, json=PAYLOAD)
        assert result.status_code == 504
        assert "x-xinference-router-backend" not in result.headers
        (event,) = route_events(caplog)
        assert event["outcome"] == "failed" and event["backend"] is None
        assert event["reason"] == "connect_failed"
        assert metrics.routed_chat_fallbacks_total.get_all() == [
            ({"strategy": "local_first", "reason": "not_ready"}, 1)
        ]
        monkeypatch.setattr(
            metrics.routed_chat_requests_total, "inc", Mock(side_effect=RuntimeError)
        )
        supervisor.get_chat_model.side_effect = None
        result = await client.post(CHAT, json=PAYLOAD)
        assert result.status_code == 200 and result.json()["model"] == "local"
        api._gateway_client.send.assert_awaited_once()
