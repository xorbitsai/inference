# CI: linux
"""Local-first routing through the management and OpenAI-compatible APIs."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import APIRouter, HTTPException, Response

from xinference.api.routers import routed_models
from xinference.api.routers.providers import commit_local_claim
from xinference.api.tests import test_gateway
from xinference.api.tests.test_gateway import BODY, UID, client_for
from xinference.api.utils import invalidate_model_not_found_cache
from xinference.core.exceptions import ModelNotReadyError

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
        monkeypatch.setattr("xinference.api.restful_api._run_inference_admission", deny)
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
async def test_metadata_failure_before_dispatch(routing, stage, failure):
    api, app, supervisor, local = routing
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
            api._report_error_event.assert_awaited_once()
            api._gateway_client.send.assert_not_awaited()
        else:
            api._report_error_event.assert_not_awaited()
            assert response.status_code == 200
            api._gateway_client.send.assert_awaited_once()
        assert local.release_chat_reservation.await_count == (
            2 if failure == "loading" else 1
        )


async def test_reselect_local_sibling_before_external_fallback(routing):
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
        response = await client.post(CHAT, json={**PAYLOAD, "routing_key": "abc"})
        assert response.status_code == 200
        initial, retry = supervisor.get_chat_model.await_args_list
        assert initial.args[1] == retry.args[1]
        assert initial.args[2] != retry.args[2]
        first.release_chat_reservation.assert_awaited_once_with(initial.args[2])
        first.chat.assert_not_awaited()
        assert sibling.chat.await_args.kwargs["_chat_reservation_id"] == retry.args[2]
        api._gateway_client.send.assert_not_awaited()
