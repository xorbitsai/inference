# CI: linux
import hashlib
import hmac
import json
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import APIRouter, FastAPI, Request, Security
from jose import jwt

from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.api.routers import assistant


@pytest.mark.asyncio
@pytest.mark.parametrize("use_binding", [False, True])
async def test_assistant_uses_live_xinference_permissions(
    monkeypatch, tmp_path, use_binding
):
    secret = "separate-widget-key-" + "x" * 32
    monkeypatch.setenv("XINFERENCE_ASSISTANT_SHARED_SECRET", secret)
    monkeypatch.setenv("XINFERENCE_ASSISTANT_XAGENT_URL", "https://xagent.example")
    monkeypatch.setenv("XINFERENCE_ASSISTANT_XAGENT_API_URL", "http://xagent:8000")
    exchanges = []

    async def exchange(xagent_url, grant):
        assert xagent_url == "http://xagent:8000"
        claims = jwt.decode(
            grant, secret, algorithms=["HS256"], audience="xagent:xinference-widget"
        )
        exchanges.append(claims)
        return "standard-embed-ticket"

    monkeypatch.setattr(assistant, "_request_widget_ticket", exchange)
    now = int(time.time())
    monkeypatch.setattr(assistant, "time", SimpleNamespace(time=lambda: now))
    binding = tmp_path / "binding.json"
    monkeypatch.delenv("XINFERENCE_ASSISTANT_AGENT_ID", raising=False)
    monkeypatch.delenv("XINFERENCE_ASSISTANT_BINDING_FILE", raising=False)
    if use_binding:
        monkeypatch.setenv("XINFERENCE_ASSISTANT_BINDING_FILE", str(binding))
    else:
        monkeypatch.setenv("XINFERENCE_ASSISTANT_AGENT_ID", "7")
    auth = AdvancedAuthService(str(tmp_path / "auth.db"), "login-secret", "encryption")
    app = FastAPI()
    router = APIRouter()
    launches = []

    @app.get(
        "/v1/model_registrations/LLM",
        dependencies=[Security(auth, scopes=["models:list"])],
    )
    async def registrations():
        return [{"model_name": "qwen3", "is_builtin": True}]

    running = {
        "object": "list",
        "data": [
            {
                "id": "large-qwen",
                "model_name": "qwen3",
                "model_size_in_billions": 4,
                "model_path": "/models/weights.gguf",
            },
            {
                "id": "small-qwen",
                "model_name": "qwen3",
                "model_size_in_billions": "0_6",
            },
        ],
    }

    @app.get("/v1/models", dependencies=[Security(auth, scopes=["models:list"])])
    async def list_models():
        return running

    @app.post("/v1/models")
    async def launch(request: Request, caller=Security(auth, scopes=["models:write"])):
        launches.append((caller["username"], await request.json()))
        return {"model_uid": "test-qwen"}

    assistant.register_routes(
        SimpleNamespace(_router=router, _app=app, _auth_service=auth)
    )
    app.include_router(router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        if use_binding:
            initializing = (await client.get("/v1/assistant")).json()
            assert initializing == {"enabled": False, "initializing": True}
            available = await client.post(
                "/v1/assistant/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert available.json()["result"]["tools"]
            binding.write_text('{"agent_id": 7}')
        ready = (await client.get("/v1/assistant")).json()
        assert ready == {"enabled": True, "initializing": False}

        sessions = {}
        tokens = {}
        for username, permissions in (
            ("viewer", ["models:list", "models:read"]),
            ("operator", ["models:list", "models:read", "models:write"]),
        ):
            user_id = auth.db.create_user(
                username=username, password_hash="unused", permissions=permissions
            )
            token = auth.create_access_token(user_id, username, permissions)
            tokens[username] = token
            response = await client.post(
                "/v1/assistant/session",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Origin": "https://xinference.example",
                },
            )
            assert response.status_code == 200
            assert response.headers["Cache-Control"] == "no-store"
            url = response.json()["widget_url"]
            assert token not in url
            parsed = urlsplit(url)
            assert parsed.netloc == "xagent.example"
            assert not parsed.query
            assert parse_qs(parsed.fragment) == {
                "embed_ticket": ["standard-embed-ticket"]
            }
            claims = exchanges[-1]
            assert claims["agent_id"] == 7
            assert claims["origin"] == "https://xinference.example"
            assert response.json()["session_id"] == claims["sub"]
            sessions[username] = (claims["sub"], user_id)

        async def call_as(username, connector_key, name, arguments):
            response = await client.post(
                "/v1/assistant/mcp",
                headers={
                    "x-xinference-connector": connector_key,
                    "x-xinference-session": sessions[username][0],
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
            )
            result = response.json()["result"]
            return result["isError"], json.loads(result["content"][0]["text"])

        key = hmac.new(
            secret.encode(), b"xinference-assistant-mcp-v1", hashlib.sha256
        ).hexdigest()

        async def launch_as(username, connector_key):
            return await call_as(
                username, connector_key, "launch_model", {"model_name": "qwen3"}
            )

        assert await call_as("viewer", key, "list_running_models", {}) == (
            False,
            {
                "models": [
                    {"id": "large-qwen", "model_name": "qwen3", "parameter_size": "4B"},
                    {
                        "id": "small-qwen",
                        "model_name": "qwen3",
                        "parameter_size": "0.6B",
                    },
                ]
            },
        )
        auth.db.set_user_permissions(sessions["viewer"][1], ["models:read"])
        error, result = await call_as("viewer", key, "list_running_models", {})
        assert error and result["status"] == 403
        auth.db.set_user_permissions(
            sessions["viewer"][1], ["models:list", "models:read"]
        )

        assert (await launch_as("operator", "wrong-key"))[1]["status"] == 401
        assert (await launch_as("viewer", key))[1]["status"] == 403
        assert launches == []
        assert await launch_as("operator", key) == (False, {"model_uid": "test-qwen"})
        assert launches == [("operator", {"model_name": "qwen3"})]
        auth.db.set_user_permissions(sessions["operator"][1], ["models:list"])
        assert (await launch_as("operator", key))[1]["status"] == 403
        assert len(launches) == 1

        async def renew_as(username):
            return await client.post(
                "/v1/assistant/session/renew",
                headers={"Authorization": f"Bearer {tokens[username]}"},
                json={"session_id": sessions["viewer"][0]},
            )

        now += assistant._SESSION_TTL
        assert (await call_as("viewer", key, "list_running_models", {}))[1][
            "status"
        ] == 401
        assert (await renew_as("operator")).status_code == 404
        auth.db.set_user_permissions(sessions["viewer"][1], ["models:read"])
        assert (await renew_as("viewer")).status_code == 403
        assert (await call_as("viewer", key, "list_running_models", {}))[1][
            "status"
        ] == 401
        auth.db.set_user_permissions(
            sessions["viewer"][1], ["models:list", "models:read"]
        )
        assert (await renew_as("viewer")).status_code == 204
        assert len(exchanges) == 2
        assert not (await call_as("viewer", key, "list_running_models", {}))[0]

        if use_binding:
            binding.write_text('{"failed": true}')
            assert (await client.get("/v1/assistant")).json() == {
                "enabled": False,
                "initializing": False,
            }
            assert (await call_as("viewer", key, "list_running_models", {}))[1][
                "status"
            ] == 401
