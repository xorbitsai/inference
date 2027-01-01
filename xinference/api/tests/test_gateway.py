# CI: linux
"""Exercise the gateway through the public Xinference routes."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, Response

from xinference.api.restful_api import RESTfulAPI
from xinference.router.gateway import load_gateway_models

UID = "external:fast"
BODY = {"model": UID, "messages": [{"role": "user", "content": "hello"}]}
CONFIG = {
    "model": "vendor/model-1",
    "base_url": "https://provider.example/openai/v1/",
    "api_key_env": "TEST_GATEWAY_KEY",
}


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "gateway.json"
    path.write_text(json.dumps({"fast": CONFIG}))
    monkeypatch.setenv("XINFERENCE_GATEWAY_CONFIG", str(path))
    monkeypatch.setenv("TEST_GATEWAY_KEY", "test-provider-key")
    monkeypatch.setenv("XINFERENCE_TOKEN_ROUTER_DATA_PLANE_TOKEN", "test-internal")
    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "0")
    return path


def test_config(config, monkeypatch):
    assert "test-provider-key" not in repr(load_gateway_models())
    assert "provider_name" not in load_gateway_models()[UID].info(UID)
    config.write_text(json.dumps({"fast": {**CONFIG, "provider_name": "Example"}}))
    assert load_gateway_models()[UID].info(UID)["provider_name"] == "Example"
    monkeypatch.delenv("TEST_GATEWAY_KEY")
    with pytest.raises(ValueError, match="API key"):
        load_gateway_models()
    monkeypatch.setenv("TEST_GATEWAY_KEY", "test-provider-key")
    for host in ("localhost", "127.0.0.1", "[::1]"):
        url = f"http://{host}:8000/v1"
        config.write_text(json.dumps({"fast": {**CONFIG, "base_url": url}}))
        assert load_gateway_models()[UID].url == url + "/chat/completions"
    for change in (
        {"base_url": "http://provider.example/v1"},
        {"base_url": "https://user:password@provider.example/v1"},
        {"base_url": "https://provider.example/v1?token=secret"},
        {"api_key": "secret"},
        {"model": ""},
        {"provider_name": "a" * 81},
        {"provider_name": "bad\nname"},
    ):
        config.write_text(json.dumps({"fast": {**CONFIG, **change}}))
        with pytest.raises(ValueError) as error:
            load_gateway_models()
        assert "secret" not in str(error.value)
    config.write_text('{"fast": {}, "fast": {}}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_gateway_models()
    monkeypatch.delenv("XINFERENCE_GATEWAY_CONFIG")
    assert not load_gateway_models()


@pytest.fixture
def gateway(config):
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._uid_to_model_name = {}
    api._advanced_auth_service = Mock()
    api._gateway_models = load_gateway_models()
    supervisor = api._supervisor_ref = AsyncMock()
    supervisor.list_models.return_value = {"local": {"model_type": "LLM"}}
    supervisor.list_virtual_models.return_value = {}
    supervisor.list_token_routers.return_value = []
    supervisor.get_instance_info.return_value = []
    supervisor.get_autostart_model_summary.return_value = {"models": []}
    supervisor.resolve_token_router_runtime.return_value = None
    supervisor.can_launch_model_uid.return_value = True
    app = FastAPI(lifespan=api._lifespan)
    app.get("/v1/models")(api.list_models)
    app.get("/v1/models/{model_uid}")(api.describe_model)
    app.post("/v1/chat/completions")(api.create_chat_completion)
    return api, app


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://xinference",
        headers={"authorization": "Bearer client-key", "cookie": "private=1"},
    )


@pytest.mark.asyncio
async def test_chat_gateway(gateway):
    api, app = gateway
    calls = []
    events = b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n'
    result = b'{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}'

    async def provider(request):
        assert request.url == "https://provider.example/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-provider-key"
        assert "cookie" not in request.headers
        assert "test-internal" not in str(request.headers)
        body = json.loads(request.content)
        assert isinstance(body["stream"], bool)
        assert request.headers["accept"] == (
            "text/event-stream" if body["stream"] else "application/json"
        )
        calls.append(body)
        return httpx.Response(
            200,
            stream=httpx.ByteStream(events if body["stream"] else result),
            headers={"set-cookie": "upstream=2", "x-secret": "hidden"},
        )

    pool = api._gateway_client = httpx.AsyncClient(
        transport=httpx.MockTransport(provider)
    )
    async with app.router.lifespan_context(app), client_for(app) as client:
        models = (await client.get("/v1/models")).json()["data"]
        assert {model["id"] for model in models} == {"local", UID}
        details = (await client.get(f"/v1/models/{UID}")).json()
        assert details["model_ability"] == ["chat"]
        for secret in ("provider.example", "test-provider-key", "TEST_GATEWAY_KEY"):
            assert secret not in str([models, details])
        for raw_stream, stream in (
            (False, False),
            (True, True),
            ("false", False),
            ("0", False),
            ("1", True),
        ):
            payload = {
                **BODY,
                "stream": raw_stream,
                "max_completion_tokens": 20,
                "logit_bias": {"10": 1},
                "thinking": {"type": "disabled"},
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
            }
            response = await client.post(
                "/v1/chat/completions",
                json={
                    **payload,
                    "cache_session": {"id": "private"},
                    "routing_key": "a",
                    "priority_hint": "interactive",
                    "request_id": "private",
                },
            )
            assert response.status_code == 200, response.text
            assert response.content == (events if stream else result)
            assert response.headers["content-type"].startswith(
                "text/event-stream" if stream else "application/json"
            )
            assert "set-cookie" not in response.headers
            assert "x-secret" not in response.headers
            assert calls[-1] == {**payload, "model": CONFIG["model"], "stream": stream}
            api._advanced_auth_service.validate_model_access.assert_called_with(
                "client-key", UID, "LLM"
            )
    assert len(calls) == 5
    assert pool.is_closed


@pytest.mark.asyncio
async def test_external_chat_pool_timeout(gateway, monkeypatch):
    api, app = gateway
    transport = AsyncMock(side_effect=httpx.PoolTimeout("no slots"))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport)
    async with app.router.lifespan_context(app), client_for(app) as client:
        factory = Mock(wraps=httpx.AsyncClient)
        monkeypatch.setattr(httpx, "AsyncClient", factory)
        res = await client.post("/v1/chat/completions", json=BODY)
        assert res.status_code == 504
        assert "no slots" not in res.text
        limits = factory.call_args.kwargs["limits"]
        assert (limits.max_connections, limits.max_keepalive_connections) == (100, 20)
        assert transport.await_args.args[0].extensions["timeout"]["pool"] == 5


@pytest.mark.asyncio
async def test_external_chat_rejects_oversized_body(gateway):
    class OversizedBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b" " * (8 * 1024 * 1024)
            yield b"private"
            pytest.fail("read past the size limit")

    api, app = gateway
    api._gateway_client = AsyncMock()
    upstream = httpx.Response(200, stream=OversizedBody())
    api._gateway_client.send.return_value = upstream
    async with client_for(app) as client:
        res = await client.post("/v1/chat/completions", json=BODY)
        assert res.status_code == 502
        assert "private" not in res.text
        assert upstream.is_closed


@pytest.mark.asyncio
async def test_gateway_rejection_precedes_egress(gateway):
    api, app = gateway
    api._gateway_client = AsyncMock()
    auth = api._advanced_auth_service.validate_model_access
    supervisor = api._supervisor_ref

    @app.middleware("http")
    async def admission(request: Request, call_next):
        if request.headers.get("x-deny"):

            async def deny(request, model_uid):
                assert model_uid == UID
                return Response(status_code=429)

            request.state.inference_admission = deny
        return await call_next(request)

    async with client_for(app) as client:
        path = "/v1/chat/completions"
        auth.return_value = False
        assert (await client.post(path, json=BODY)).status_code == 403
        auth.return_value = True
        denied = await client.post(path, json=BODY, headers={"x-deny": "1"})
        assert denied.status_code == 429
        isolated = await client.post(path, json={**BODY, "cache_salt": "org"})
        assert isolated.status_code == 400
        supervisor.can_launch_model_uid.return_value = False
        assert (await client.post(path, json=BODY)).status_code == 409
        supervisor.can_launch_model_uid.return_value = True
        supervisor.resolve_token_router_runtime.return_value = {"available": False}
        assert (await client.post(path, json=BODY)).status_code == 409
    api._gateway_client.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, expected", [(429, 429), (401, 502), (403, 502), (307, 502), (None, 504)]
)
async def test_upstream_failure(gateway, status, expected):
    api, app = gateway
    api._gateway_client = AsyncMock()
    if status is None:
        api._gateway_client.send.side_effect = httpx.ReadTimeout("secret")
    else:
        upstream = httpx.Response(
            status,
            headers={"location": "https://secret", "retry-after": "2"},
            stream=httpx.ByteStream(b"secret"),
        )
        api._gateway_client.send.return_value = upstream
    async with client_for(app) as client:
        res = await client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert res.status_code == expected
    assert "secret" not in res.text and "location" not in res.headers
    if status is not None:
        assert upstream.is_closed
        assert res.headers["retry-after"] == "2"
    api._gateway_client.send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("uid", ["local", "external:unconfigured"])
async def test_no_implicit_external_fallback(gateway, monkeypatch, uid):
    api, app = gateway
    api._gateway_client = AsyncMock()
    lookup = AsyncMock(side_effect=HTTPException(404, "Local model not found"))
    monkeypatch.setattr("xinference.api.restful_api.require_model", lookup)
    async with client_for(app) as client:
        res = await client.post("/v1/chat/completions", json={**BODY, "model": uid})
    assert res.status_code == 404
    assert lookup.await_args.args[1] == uid
    api._gateway_client.send.assert_not_awaited()


MANAGED = {
    "name": "Example",
    "base_url": "https://catalog.example/v1",
    "api_key": "sensitive-example-only",
    "models": [{"model": "vendor/model", "alias": "managed", "enabled": True}],
}


@pytest.fixture
def management(gateway, tmp_path):
    from fastapi import APIRouter
    from fastapi.security import SecurityScopes

    from xinference.api.provider_store import ProviderStore
    from xinference.api.routers import providers

    async def admin(request: Request, security_scopes: SecurityScopes):
        assert security_scopes.scopes == ["admin"]
        if request.headers.get("authorization") != "Bearer client-key":
            raise HTTPException(403)

    api, app = gateway
    app.state.api = api
    api._auth_service = admin
    api._router = APIRouter()
    api._provider_store = ProviderStore(
        tmp_path / "nested" / "providers.enc", "unit-test", set(api._gateway_models)
    )
    providers.register_routes(api)
    app.include_router(api._router)
    return api, app


@pytest.mark.asyncio
async def test_live_management_and_persistence(management):
    from xinference.api.provider_store import ProviderStore

    api, app = management
    store = api._provider_store
    reader = ProviderStore(store.path, "unit-test", set(api._gateway_models))
    path = "/v1/providers"
    uid = "external:managed"
    async with client_for(app) as client:
        initial = await client.get(path)
        assert initial.json() == {"data": [], "file_models": [UID]}
        assert not reader.models()
        res = await client.post(path, json=MANAGED)
        assert res.status_code == 201
        assert "api_key" not in res.text
        assert MANAGED["api_key"].encode() not in store.path.read_bytes()
        assert MANAGED["api_key"] not in (await client.get(path)).text
        assert MANAGED["api_key"] not in repr(reader.models())
        assert reader.models()[uid].api_key == MANAGED["api_key"]
        assert uid in (await client.get("/v1/models")).text
        saved = res.json()
        key_path = path + "/" + saved["id"]
        body = {k: v for k, v in saved.items() if k != "id"}
        api._provider_store = reader
        body["models"][0]["enabled"] = False
        updated = await client.put(key_path, json=body)
        assert updated.status_code == 200
        assert uid not in store.models()
        assert uid not in (await client.get("/v1/models")).text
        assert (await client.put(key_path, json=body)).status_code == 409
        assert (
            await client.delete(key_path, params={"revision": saved["revision"]})
        ).status_code == 409
        assert (
            await client.delete(
                key_path, params={"revision": updated.json()["revision"]}
            )
        ).status_code == 200
        assert not store.providers()
        assert UID in (await client.get("/v1/models")).text


@pytest.mark.asyncio
async def test_gateway_provider_display_name(management):
    _, app = management
    uid = "external:managed"
    async with client_for(app) as client:
        saved = (await client.post("/v1/providers", json=MANAGED)).json()
        for name in (MANAGED["name"], "Renamed"):
            if name != saved["name"]:
                body = {**MANAGED, "revision": saved["revision"], "name": name}
                updated = await client.put("/v1/providers/" + saved["id"], json=body)
                assert updated.status_code == 200
            models = (await client.get("/v1/models")).json()["data"]
            listed = {item["id"]: item for item in models}
            assert "provider_name" not in listed["local"]
            assert "provider_name" not in listed[UID]
            detail = (await client.get(f"/v1/models/{uid}")).json()
            for item in (listed[uid], detail):
                assert item["provider_name"] == name
                assert item["model_name"] == uid
                for private in (
                    MANAGED["api_key"],
                    "catalog.example",
                    "vendor/model",
                    saved["id"],
                ):
                    assert private not in str(item)


@pytest.mark.asyncio
async def test_providers_admin_only(management):
    from fastapi import APIRouter

    from xinference.api.routers import providers

    api, app = management
    async with client_for(app) as client:
        for method, path in (
            ("GET", ""),
            ("POST", ""),
            ("POST", "/discover"),
            ("DELETE", "/a"),
            ("PUT", "/a"),
        ):
            res = await client.request(
                method, "/v1/providers" + path, headers={"Authorization": "Bearer user"}
            )
            assert res.status_code == 403
    api._advanced_auth_service = None
    api._router = APIRouter()
    providers.register_routes(api)
    assert not api._router.routes


@pytest.mark.asyncio
async def test_provider_rejects_unsafe_edits_and_collisions(management):
    api, app = management
    path = "/v1/providers"
    async with client_for(app) as client:
        for alias, status in (("fast", 409), ("has/slash", 422), ("taken", 409)):
            api._supervisor_ref.list_models.return_value = {"external:taken": {}}
            invalid = {**MANAGED, "models": [{**MANAGED["models"][0], "alias": alias}]}
            res = await client.post(path, json=invalid)
            assert res.status_code == status
            assert MANAGED["api_key"] not in res.text
        created = (await client.post(path, json=MANAGED)).json()
        assert (await client.post(path, json=MANAGED)).status_code == 409
        key_path = path + "/" + created["id"]
        other = "https://different.example/v1"
        body = {**created, "base_url": other}
        assert (await client.post(path + "/discover", json=body)).status_code == 422
        body.pop("id")
        assert (await client.put(key_path, json=body)).status_code == 422
        assert (
            await client.put(key_path, json={**body, "api_key": "rotated"})
        ).status_code == 200
        target = api._provider_store.models()["external:managed"]
        assert target.api_key == "rotated"
        assert target.url == other + "/chat/completions"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 301, 401])
async def test_provider_discovery_isolated(management, monkeypatch, status):
    api, app = management
    requests = []

    async def upstream(_self, request):
        requests.append(request)
        assert "cookie" not in request.headers
        assert request.headers["authorization"] == "Bearer " + MANAGED["api_key"]
        assert request.method == "GET"
        assert str(request.url) == MANAGED["base_url"] + "/models"
        return httpx.Response(
            status,
            headers={"location": "https://elsewhere.example/"},
            json={
                "data": [{"id": "b"}, {"id": "a"}, {"id": "b"}],
                "debug": MANAGED["api_key"],
            },
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    async with client_for(app) as client:
        created = (await client.post("/v1/providers", json=MANAGED)).json()
        res = await client.post(
            "/v1/providers/discover",
            json={k: created[k] for k in ("id", "base_url", "revision")},
        )
        assert len(requests) == 1
        assert MANAGED["api_key"] not in res.text
        if status == 200:
            assert res.json() == {"models": ["a", "b"]}
        else:
            assert res.status_code == 502


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure, status, detail",
    [
        ("read", 504, "timed out"),
        ("deadline", 504, "timed out"),
        ("oversized", 502, "too large"),
        ("stale", 409, "changed"),
    ],
)
async def test_provider_discovery_failure(
    management, monkeypatch, failure, status, detail
):
    _, app = management

    class Catalog(httpx.AsyncByteStream):
        async def __aiter__(self):
            if failure == "read":
                raise httpx.ReadTimeout("upstream read failed")
            if failure == "deadline":
                # A stalled stream must be interrupted by the overall deadline.
                await asyncio.sleep(0.2)
                yield b'{"data": []}'
                return
            yield b" " * (8 * 1024 * 1024)
            yield b" "

    upstream = AsyncMock(return_value=httpx.Response(200, stream=Catalog()))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    async with client_for(app) as client:
        saved = (await client.post("/v1/providers", json=MANAGED)).json()
        data = {k: saved[k] for k in ("id", "base_url", "revision")}
        if failure == "stale":
            data["revision"] = "old"
        if failure == "deadline":
            monkeypatch.setattr(
                "xinference.api.routers.providers._DISCOVERY_TIMEOUT", 0.01
            )
        res = await client.post("/v1/providers/discover", json=data)
        assert res.status_code == status
        assert detail in res.json()["detail"]
        assert MANAGED["api_key"] not in res.text
        assert upstream.await_count == (0 if failure == "stale" else 1)


@pytest.mark.asyncio
async def test_discover_with_fresh_key_ignores_missing_provider(
    management, monkeypatch
):
    _, app = management
    catalog = [{"id": name} for name in ("", " ", " bad", "bad ", "valid")]
    upstream = AsyncMock(return_value=httpx.Response(200, json={"data": catalog}))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    async with client_for(app) as client:
        data = {**MANAGED, "id": "deleted", "revision": "old"}
        res = await client.post("/v1/providers/discover", json=data)
        assert res.json() == {"models": ["valid"]}
        assert (
            upstream.await_args.args[0].headers["authorization"]
            == "Bearer " + MANAGED["api_key"]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows, expected",
    [
        (
            [
                {"id": model, "owned_by": "hosted", "object": "model"}
                for model in (
                    "deepseek-v4.1-flash",
                    "glm-5.3",
                    "minimax-h3",
                    "qwen3-embedding-0.6b",
                    "qwen3-embedding-8b",
                )
            ],
            ["deepseek-v4.1-flash", "glm-5.3"],
        ),
        (
            [
                {"id": "opaque-1", "model_type": "embedding"},
                {"id": "opaque-2", "model_type": "video"},
                {"id": "base", "model_type": "LLM", "model_ability": ["generate"]},
                {
                    "id": "vision",
                    "model_type": "LLM",
                    "model_ability": ["chat", "vision"],
                },
                {"id": "vendor/embedding-chat", "model_ability": ["chat"]},
                {"id": "image", "architecture": {"output_modalities": ["image"]}},
                {
                    "id": "mixed",
                    "architecture": {"output_modalities": ["text", "audio"]},
                },
                {"id": "vendor/new-model"},
                {"id": "vendor/new-model"},
                {"id": "vendor/Qwen3-Reranker-8B"},
                {"id": "text-embedding-3-small"},
                {"id": "whisper-1"},
                {"id": "gpt-image-1"},
            ],
            ["mixed", "vendor/embedding-chat", "vendor/new-model", "vision"],
        ),
        ([{"id": "deepdoc"}, {"id": "d3-flash"}, {"id": "tts-1"}], []),
        ([{"not_an_id": "invalid"}], None),
    ],
)
async def test_provider_discovery_chat_models(management, monkeypatch, rows, expected):
    _, app = management

    async def upstream(_self, request):
        return httpx.Response(200, json={"data": rows})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    async with client_for(app) as client:
        res = await client.post("/v1/providers/discover", json=MANAGED)
    if expected is None:
        assert res.status_code == 502
    else:
        assert res.status_code == 200
        assert res.json() == {"models": expected}


@pytest.mark.asyncio
async def test_provider_store_os_error_is_logged(management, monkeypatch, caplog):
    api, app = management
    store = api._provider_store
    async with client_for(app) as client:
        saved = (await client.post("/v1/providers", json=MANAGED)).json()
        monkeypatch.setattr(
            store, "_refresh", Mock(side_effect=OSError("disk offline"))
        )
        for method, path, body in (
            ("GET", "/v1/providers", None),
            ("POST", "/v1/providers", MANAGED),
            ("POST", "/v1/providers/discover", saved),
            ("GET", f"/v1/models/{UID}", None),
            ("GET", "/v1/models", None),
        ):
            caplog.clear()
            res = await client.request(method, path, json=body)
            if path == "/v1/models":
                assert res.status_code == 200
                assert [row["id"] for row in res.json()["data"]] == ["local"]
            else:
                assert res.status_code == 503
            assert "disk offline" in caplog.text
            assert "disk offline" not in res.text
            assert MANAGED["api_key"] not in caplog.text


@pytest.mark.asyncio
async def test_provider_store_fails_closed_on_wrong_key(management, monkeypatch):
    from xinference.api import provider_store
    from xinference.api.provider_store import ProviderStore

    api, app = management
    async with client_for(app) as client:
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 201
        path = api._provider_store.path
        encrypted = path.read_bytes()
        api._provider_store = ProviderStore(path, "wrong", set())
        decrypt = Mock(wraps=provider_store.aes_decrypt)
        monkeypatch.setattr(provider_store, "aes_decrypt", decrypt)
        assert (await client.get("/v1/providers")).status_code == 503
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 503
        assert (
            await client.post(
                "/v1/chat/completions", json={**BODY, "model": "external:managed"}
            )
        ).status_code == 503
        assert "local" in (await client.get("/v1/models")).text
        api._advanced_auth_service.validate_model_access.return_value = False
        assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 403
        assert path.read_bytes() == encrypted
        decrypt.assert_called_once()
        path.unlink()
        assert (await client.get("/v1/providers")).json()["data"] == []
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 201
        assert len((await client.get("/v1/providers")).json()["data"]) == 1
        assert decrypt.call_count == 2


@pytest.mark.asyncio
async def test_file_alias_added_after_management_save(management):
    from xinference.api.provider_store import ProviderStore

    api, app = management
    async with client_for(app) as client:
        item = (await client.post("/v1/providers", json=MANAGED)).json()
        api._gateway_models["external:managed"] = api._gateway_models[UID]
        api._provider_store = ProviderStore(
            api._provider_store.path, "unit-test", set(api._gateway_models)
        )
        response = await client.post(
            "/v1/chat/completions", json={**BODY, "model": "external:managed"}
        )
        assert response.status_code == 409
        assert "external:managed" not in (await client.get("/v1/models")).text
        assert (await client.get("/v1/providers")).json()["data"] == [item]
        other = {**MANAGED, "models": [{**MANAGED["models"][0], "alias": "other"}]}
        created = (await client.post("/v1/providers", json=other)).json()
        assert (
            await client.delete(
                "/v1/providers/" + created["id"],
                params={"revision": created["revision"]},
            )
        ).status_code == 200

        path = "/v1/providers/" + item.pop("id")
        item["name"] = "Renamed"
        edited = await client.put(path, json=item)
        assert edited.status_code == 200
        item["revision"] = edited.json()["revision"]
        assert (await client.get("/v1/models/external:managed")).status_code == 409
        item["models"][0]["enabled"] = False
        disabled = await client.put(path, json=item)
        assert disabled.status_code == 200
        assert "external:managed" in (await client.get("/v1/models")).text
        item["revision"] = disabled.json()["revision"]
        item["models"][0]["enabled"] = True
        assert (await client.put(path, json=item)).status_code == 409
        item["models"][0]["alias"] = "renamed"
        assert (await client.put(path, json=item)).status_code == 200
        assert "external:renamed" in (await client.get("/v1/models")).text


@pytest.mark.asyncio
async def test_gateway_uid_claims(management):
    from xinference.api.tests.test_token_router_api import create_app, router_payload

    api, app = management
    supervisor = api._supervisor_ref
    app.post("/v1/models")(api.launch_model)
    app.post("/v1/models/instance")(api.launch_model_by_version)
    routers = create_app(supervisor)
    routers.state.api = api
    async with client_for(app) as client, client_for(routers) as control:
        saved = await client.post("/v1/providers", json=MANAGED)
        assert saved.status_code == 201
        for uid in (UID, "external:managed"):
            model = {"model_name": "local", "model_engine": "vLLM", "model_uid": uid}
            assert (await client.post("/v1/models", json=model)).status_code == 409
            by_version = {"model_version": "local--7B--pytorch--none", "model_uid": uid}
            assert (
                await client.post("/v1/models/instance", json=by_version)
            ).status_code == 409
            path = "/v1/token_routers"
            create = {**router_payload(), "virtual_model_uid": uid}
            assert (await control.post(path, json=create)).status_code == 409
            create.pop("router_uid")
            update = {**create, "revision": 1}
            assert (
                await control.put(path + "/router-a", json=update)
            ).status_code == 409
            supervisor.get_token_router.return_value = create
            assert (await control.post(path + "/router-a/enable")).status_code == 409
        supervisor.create_token_router.assert_not_awaited()
        supervisor.update_token_router.assert_not_awaited()
        supervisor.set_token_router_enabled.assert_not_awaited()
        supervisor.launch_builtin_model.assert_not_awaited()
        supervisor.launch_model_by_version.assert_not_awaited()
        # Existing local UIDs with this prefix still work when no alias claims them.
        model["model_uid"] = "external:legacy"
        supervisor.launch_builtin_model.return_value = model["model_uid"]
        assert (await client.post("/v1/models", json=model)).status_code == 200


@pytest.mark.asyncio
async def test_autostart_checks_normalized_gateway_uid(management):
    api, app = management
    path = "/v1/autostart/models"
    app.post(path)(api.upsert_autostart_model)
    upsert = api._supervisor_ref.upsert_autostart_model
    upsert.return_value = {"models": []}
    async with client_for(app) as client:
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 201
        for entry in (
            {"launch": {"model_name": "local", "model_uid": " external:managed "}},
            {"model_name": UID},
            {"launch": {"model_name": UID, "model_uid": ""}},
        ):
            assert (await client.post(path, json=entry)).status_code == 409
        upsert.assert_not_awaited()
        # Disabling a legacy conflict must remain possible.
        for entry in (
            {"enabled": False, "launch": {"model_name": "local", "model_uid": UID}},
            {"launch": {"model_name": "local", "model_uid": "external:legacy"}},
        ):
            assert (await client.post(path, json=entry)).status_code == 200
            upsert.assert_awaited_with(entry, username="")


@pytest.mark.asyncio
async def test_provider_checks_pending_autostart_uid(management):
    api, app = management
    entry = {"model_uid": "external:managed", "enabled": True}
    api._supervisor_ref.get_autostart_model_summary.return_value = {"models": [entry]}
    async with client_for(app) as client:
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 409
        entry["enabled"] = False
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 201


@pytest.mark.asyncio
async def test_startup_alias_blocked_by_pending_autostart(gateway, caplog):
    api, app = gateway
    api._gateway_client = AsyncMock()
    entry = {"model_uid": UID, "enabled": True}
    summary = api._supervisor_ref.get_autostart_model_summary
    summary.return_value = {"models": [entry]}
    async with app.router.lifespan_context(app), client_for(app) as client:
        summary.assert_awaited_once()
        assert "Startup gateway aliases blocked" in caplog.text
        models = (await client.get("/v1/models")).json()["data"]
        assert [row["id"] for row in models] == ["local"]
        assert (await client.get(f"/v1/models/{UID}")).status_code == 409
        for stream in (False, True):
            res = await client.post(
                "/v1/chat/completions", json={**BODY, "stream": stream}
            )
            assert res.status_code == 409
        api._gateway_client.send.assert_not_awaited()
        entry["enabled"] = False
        assert UID in (await client.get("/v1/models")).text
        assert (await client.get(f"/v1/models/{UID}")).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_first", [True, False])
@pytest.mark.parametrize(
    "mutation",
    [
        "upsert_autostart_model",
        "launch_builtin_model",
        "launch_model_by_version",
        "create_token_router",
        "update_token_router",
        "set_token_router_enabled",
    ],
)
async def test_concurrent_gateway_claims(management, provider_first, mutation):
    from xinference.api.provider_store import ProviderStore
    from xinference.api.tests.test_token_router_api import create_app, router_payload

    api, app = management
    supervisor = api._supervisor_ref
    # Use independent store objects as in two API processes on the same host.
    other = RESTfulAPI.__new__(RESTfulAPI)
    other._supervisor_ref = supervisor
    other._uid_to_model_name = {}
    other._provider_store = ProviderStore(api._provider_store.path, "unit-test", set())
    local = create_app(supervisor)
    local.state.api = other
    local.post("/v1/autostart/models")(other.upsert_autostart_model)
    local.post("/v1/models")(other.launch_model)
    local.post("/v1/models/instance")(other.launch_model_by_version)
    uid = "external:managed"
    model = {"model_name": "local", "model_uid": uid}
    router = {**router_payload(), "virtual_model_uid": uid}
    supervisor.get_token_router.return_value = router
    update = {**router, "revision": 1}
    update.pop("router_uid")
    method, path, body = {
        "upsert_autostart_model": ("POST", "/v1/autostart/models", model),
        "launch_builtin_model": (
            "POST",
            "/v1/models",
            {**model, "model_engine": "vLLM"},
        ),
        "launch_model_by_version": (
            "POST",
            "/v1/models/instance",
            {"model_uid": uid, "model_version": "local--7B--pytorch--none"},
        ),
        "create_token_router": ("POST", "/v1/token_routers", router),
        "update_token_router": ("PUT", "/v1/token_routers/router-a", update),
        "set_token_router_enabled": ("POST", "/v1/token_routers/router-a/enable", None),
    }[mutation]
    entered = asyncio.Event()
    release = asyncio.Event()
    conflicts = api._gateway_conflicts

    # Hold the winner between its ownership check and its write.
    async def check(aliases):
        snapshot = await conflicts(aliases)
        if provider_first:
            entered.set()
            await release.wait()
        return snapshot

    async def commit(*args, **kwargs):
        if not provider_first:
            entered.set()
            await release.wait()
        if mutation.startswith("launch"):
            supervisor.get_instance_info.return_value = [
                {"model_uid": uid, "status": "CREATING"}
            ]
            return uid
        if mutation == "upsert_autostart_model":
            supervisor.get_autostart_model_summary.return_value = {
                "models": [{**model, "enabled": True}]
            }
            return supervisor.get_autostart_model_summary.return_value
        supervisor.list_token_routers.return_value = [router]
        return router

    api._gateway_conflicts = check
    rpc = getattr(supervisor, mutation)
    rpc.side_effect = commit
    async with (
        client_for(app) as client,
        client_for(local) as control,
        asyncio.timeout(10),
    ):
        provider = client.post("/v1/providers", json=MANAGED)
        claim = control.request(method, path, json=body)
        first, second = (provider, claim) if provider_first else (claim, provider)
        winner = asyncio.create_task(first)
        await entered.wait()
        contender = asyncio.create_task(second)
        try:
            done, _ = await asyncio.wait([contender], timeout=0.1)
        finally:
            release.set()
        success, conflict = await asyncio.gather(winner, contender)
        assert not done
        assert success.status_code == (
            201 if provider_first or mutation == "create_token_router" else 200
        )
        assert conflict.status_code == 409
        assert (uid in api._provider_store.models()) == provider_first
        assert rpc.await_count == (0 if provider_first else 1)


@pytest.mark.asyncio
async def test_pending_launch_does_not_block_other_aliases(management):
    api, app = management
    entered, ready = asyncio.Event(), asyncio.Event()

    async def launch(model_uid, wait_ready, **kwargs):
        assert wait_ready is True
        entered.set()
        await ready.wait()
        return model_uid

    api._supervisor_ref.launch_builtin_model.side_effect = launch
    app.post("/v1/models")(api.launch_model)
    async with client_for(app) as client:
        model = {
            "model_uid": "external:slow",
            "model_engine": "vLLM",
            "model_name": "slow",
        }
        pending = asyncio.create_task(client.post("/v1/models", json=model))
        try:
            async with asyncio.timeout(2):
                await entered.wait()
                res = await client.post("/v1/providers", json=MANAGED)
                assert res.status_code == 201
                assert not pending.done()
        finally:
            ready.set()
            await pending


@pytest.mark.asyncio
async def test_gateway_claim_survives_repeated_cancellation(management):
    from xinference.api.routers.providers import commit_gateway_claim

    api, _ = management
    store = api._provider_store
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def commit():
        entered.set()
        await release.wait()
        finished.set()

    contender = AsyncMock()
    async with asyncio.timeout(5):
        owner = asyncio.create_task(
            commit_gateway_claim(store, {"external:a", "external:b"}, commit)
        )
        await entered.wait()
        for _ in range(3):
            owner.cancel()
            await asyncio.sleep(0)
        waiting = asyncio.create_task(
            commit_gateway_claim(store, {"external:b"}, contender)
        )
        try:
            done, _ = await asyncio.wait([owner, waiting], timeout=0.1)
            assert not done
            contender.assert_not_awaited()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert finished.is_set()
        await waiting
        contender.assert_awaited_once()


@pytest.mark.asyncio
async def test_gateway_lock_only_for_external_router_enable(
    management, monkeypatch, caplog
):
    from filelock import AsyncFileLock, Timeout

    from xinference.api.tests.test_token_router_api import create_app

    api, app = management
    supervisor = api._supervisor_ref
    routers = create_app(supervisor)
    routers.state.api = api
    supervisor.get_token_router.return_value = {"virtual_model_uid": "external:managed"}
    lock = AsyncMock(side_effect=Timeout("busy.claims.lock"))
    monkeypatch.setattr(AsyncFileLock, "acquire", lock)
    async with client_for(app) as client, client_for(routers) as control:
        path = "/v1/token_routers/router-a"
        for res in (
            await client.post("/v1/providers", json=MANAGED),
            await control.post(path + "/enable"),
        ):
            assert res.status_code == 503
            assert "busy.claims.lock" not in res.text
        assert "busy.claims.lock" in caplog.text
        supervisor.get_token_router.assert_awaited_once()
        supervisor.set_token_router_enabled.assert_not_awaited()

        # Releasing a UID and launching an unrelated model do not need this lock.
        supervisor.set_token_router_enabled.return_value = {"enabled": False}
        assert (await control.post(path + "/disable")).status_code == 200
        supervisor.get_token_router.return_value = {"virtual_model_uid": "local"}
        supervisor.set_token_router_enabled.return_value = {"enabled": True}
        assert (await control.post(path + "/enable")).status_code == 200
        app.post("/v1/models")(api.launch_model)
        supervisor.launch_builtin_model.return_value = "local"
        model = {"model_name": "local", "model_engine": "vLLM"}
        assert (await client.post("/v1/models", json=model)).status_code == 200
        assert lock.await_count == 2


@pytest.mark.asyncio
async def test_router_enable_rechecks_uid_after_lock(management):
    from xinference.api.tests.test_token_router_api import create_app

    api, _ = management
    supervisor = api._supervisor_ref
    routers = create_app(supervisor)
    routers.state.api = api
    supervisor.get_token_router.side_effect = [
        {"virtual_model_uid": "external:old"},
        {"virtual_model_uid": "external:new"},
    ]
    async with client_for(routers) as control:
        res = await control.post("/v1/token_routers/router-a/enable")
        assert res.status_code == 409
        supervisor.set_token_router_enabled.assert_not_awaited()


@pytest.mark.asyncio
async def test_loading_local_model_owns_gateway_uid(management):
    api, app = management
    api._supervisor_ref.get_instance_info.return_value = [
        {"model_uid": uid, "status": "LOADING"} for uid in (UID, "external:managed")
    ]
    async with client_for(app) as client:
        assert UID not in (await client.get("/v1/models")).text
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 409


@pytest.mark.asyncio
async def test_disabled_router_owns_uid_even_if_feature_is_off(management, monkeypatch):
    api, app = management
    supervisor = api._supervisor_ref
    monkeypatch.setattr(
        "xinference.api.restful_api.XINFERENCE_TOKEN_ROUTER_ENABLED", False
    )
    supervisor.list_token_routers.return_value = [
        {"virtual_model_uid": uid, "enabled": False}
        for uid in (UID, "external:managed")
    ]
    supervisor.resolve_token_router_runtime.return_value = {"available": False}
    async with client_for(app) as client:
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 409
        assert UID not in (await client.get("/v1/models")).text
        assert (await client.get(f"/v1/models/{UID}")).status_code == 409
        assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["resolve_token_router_runtime", "get_autostart_model_summary"]
)
async def test_gateway_supervisor_unavailable(gateway, method, caplog):
    api, app = gateway
    api._gateway_client = AsyncMock()
    getattr(api._supervisor_ref, method).side_effect = TimeoutError(
        "supervisor offline"
    )
    async with client_for(app) as client:
        if method == "get_autostart_model_summary":
            models = (await client.get("/v1/models")).json()["data"]
            assert [row["id"] for row in models] == ["local"]
            assert "supervisor offline" in caplog.text
            caplog.clear()
        res = await client.get(f"/v1/models/{UID}")
        assert res.status_code == 503
        assert "supervisor offline" not in res.text
        assert "supervisor offline" in caplog.text
        assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 503
        api._gateway_client.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_malformed_provider_file_keeps_local_models_visible(management, caplog):
    from xinference.api.oauth2.advanced.crypto import aes_encrypt

    api, app = management
    store = api._provider_store
    store.path.parent.mkdir()
    malformed = aes_encrypt('[{"models": [{}]}]', store._key)
    store.path.write_bytes(malformed)
    async with client_for(app) as client:
        assert (await client.get("/v1/providers")).status_code == 503
        assert (await client.post("/v1/providers", json=MANAGED)).status_code == 503
        assert (await client.post("/v1/chat/completions", json=BODY)).status_code == 503
        assert "local" in (await client.get("/v1/models")).text
        assert store.path.read_bytes() == malformed
        assert caplog.messages.count("Invalid provider configuration") == 1
        replacement = store.path.with_suffix(".new")
        replacement.write_bytes(aes_encrypt("[]", store._key))
        replacement.replace(store.path)
        assert (await client.get("/v1/providers")).json()["data"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, status", [(httpx.ReadTimeout, 504), (httpx.ReadError, 502)]
)
async def test_gateway_non_stream_body_failure(gateway, error, status):
    class FailedBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"private"
            raise error("secret")

    api, app = gateway
    api._gateway_client = AsyncMock()
    upstream = httpx.Response(
        200, stream=FailedBody(), headers={"content-encoding": "gzip"}
    )
    api._gateway_client.send.return_value = upstream
    async with client_for(app) as client:
        res = await client.post("/v1/chat/completions", json=BODY)
    assert res.status_code == status
    assert "content-encoding" not in res.headers
    assert res.json()["error"]["type"] == "upstream_error"
    assert "private" not in res.text and "secret" not in res.text
    assert upstream.is_closed
