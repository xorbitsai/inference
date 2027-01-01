# CI: linux
import asyncio
import hashlib
import hmac
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import pytest_asyncio
from fastapi import APIRouter, FastAPI, Request, Security
from jose import jwt

from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.api.restful_api import RESTfulAPI
from xinference.api.routers import assistant, models
from xinference.core import supervisor as supervisor_module
from xinference.core.model_recommendation import (
    ModelRecommendationRequest,
    select_recommendation,
    spec_key,
)
from xinference.core.status_guard import InstanceInfo, LaunchStatus, StatusGuardActor

from .deep_json import too_deeply_nested


async def call_tool(client, session_id, connector_key, name, arguments):
    response = await client.post(
        "/v1/assistant/mcp",
        headers={
            "x-xinference-connector": connector_key,
            "x-xinference-session": session_id,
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
    monkeypatch.setattr(assistant, "_SESSION_LIMIT", 3)
    monkeypatch.setattr(assistant, "_SESSION_RENEWAL_GRACE", 120)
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

        async def create_session(token):
            return await client.post(
                "/v1/assistant/session",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Origin": "https://xinference.example",
                },
            )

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
            response = await create_session(token)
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
            return await call_tool(
                client, sessions[username][0], connector_key, name, arguments
            )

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

        async def renew_as(username, session_owner="viewer"):
            return await client.post(
                "/v1/assistant/session/renew",
                headers={"Authorization": f"Bearer {tokens[username]}"},
                json={"session_id": sessions[session_owner][0]},
            )

        now += assistant._SESSION_TTL
        assert (await call_as("viewer", key, "list_running_models", {}))[1][
            "status"
        ] == 401
        assert (await create_session(tokens["operator"])).status_code == 200
        assert (await create_session(tokens["operator"])).status_code == 429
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
        assert len(exchanges) == 3
        assert not (await call_as("viewer", key, "list_running_models", {}))[0]

        now += assistant._SESSION_RENEWAL_GRACE
        assert (await renew_as("operator", "operator")).status_code == 404
        assert (await create_session(tokens["operator"])).status_code == 200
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


@pytest.mark.asyncio
async def test_assistant_settings_are_admin_only_and_disable_existing_sessions(
    monkeypatch, tmp_path
):
    secret = "x" * 32
    monkeypatch.setenv("XINFERENCE_ASSISTANT_SHARED_SECRET", secret)
    monkeypatch.setenv("XINFERENCE_ASSISTANT_XAGENT_URL", "https://xagent.example")
    monkeypatch.delenv("XINFERENCE_ASSISTANT_AGENT_ID", raising=False)
    binding = tmp_path / "binding.json"
    inference_headers = {"Authorization": "Bearer assistant-model-key"}
    binding.write_text(
        json.dumps(
            {
                "agent_id": 7,
                "model_uid": "assistant-model",
                "model_setup_id": "a" * 32,
                "model_alias": "cluster-assistant",
                "inference_key_hash": hashlib.sha256(
                    b"assistant-model-key"
                ).hexdigest(),
                "context_window": 32768,
                "verify_default_context": True,
            }
        )
    )
    monkeypatch.setenv("XINFERENCE_ASSISTANT_BINDING_FILE", str(binding))
    system_settings_path = tmp_path / "system-settings.json"
    monkeypatch.setattr(
        assistant, "XINFERENCE_SYSTEM_SETTINGS_PATH", str(system_settings_path)
    )
    monkeypatch.setattr(
        assistant, "_request_widget_ticket", AsyncMock(return_value="ticket")
    )
    monkeypatch.setattr(assistant, "_probe_xagent", AsyncMock(return_value=True))

    auth = AdvancedAuthService(str(tmp_path / "auth.db"), "login-secret", "encryption")
    headers = {}
    for username, permissions in (
        ("operator", ["models:list", "models:write"]),
        ("admin", ["admin", "models:list"]),
    ):
        user_id = auth.db.create_user(
            username=username, password_hash="unused", permissions=permissions
        )
        headers[username] = {
            "Authorization": f"Bearer {auth.create_access_token(user_id, username, permissions)}"
        }

    async def reconcile(model_uid, reuse_uid, setup_id):
        assistant.update_assistant_preferences(
            system_settings_path,
            dedicated_model_uid=model_uid,
            dedicated_setup_id=setup_id,
            reuse_model_uid=reuse_uid,
        )

    supervisor = SimpleNamespace(
        get_assistant_model_settings=AsyncMock(
            return_value={
                "model_name": "qwen3.5",
                "status": "ready",
                "size": "0_8",
                "context_window": 65536,
            }
        ),
        list_assistant_reusable_models=AsyncMock(
            return_value={
                "shared-qwen": {"model_uid": "shared-qwen", "model_name": "qwen3.5"}
            }
        ),
        get_model_runtime_info=AsyncMock(
            return_value={"runtime_context_length": 32768}
        ),
        get_launch_builtin_model_progress_details=AsyncMock(
            return_value={"assistant_setup_verified": True}
        ),
        reconcile_assistant_default=AsyncMock(side_effect=reconcile),
    )

    async def describe_model(target):
        return assistant.JSONResponse({"model_uid": target, "model_type": "LLM"})

    async def chat(
        request,
        reservations,
        resolve_model,
        minimum_context_window,
        expected_assistant_setup_id,
    ):
        target = await resolve_model((await request.json())["model"])
        return assistant.JSONResponse({"model": target})

    model_path = "/v1/assistant/inference/v1/models/cluster-assistant"
    chat_path = "/v1/assistant/inference/v1/chat/completions"

    def create_app():
        app, router = FastAPI(), APIRouter()
        assistant.register_routes(
            SimpleNamespace(
                _router=router,
                _app=app,
                _auth_service=auth,
                describe_model=describe_model,
                _create_chat_completion=chat,
                _get_supervisor_ref=AsyncMock(return_value=supervisor),
            )
        )
        app.include_router(router)
        return app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        assert (
            await client.get("/v1/assistant/settings", headers=headers["operator"])
        ).status_code == 403
        assert (
            await client.put(
                "/v1/assistant/settings",
                headers=headers["operator"],
                json={"enabled": False},
            )
        ).status_code == 403
        session = (
            await client.post("/v1/assistant/session", headers=headers["operator"])
        ).json()["session_id"]
        managed = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        assert managed["xagent_status"] == "ready"
        assert managed["model"]["size"] == "0_8"
        assert managed["reusable_models"] == [
            {"model_uid": "shared-qwen", "model_name": "qwen3.5"}
        ]

        assert (await client.get(model_path)).status_code == 401
        assert (
            await client.get(model_path, headers=headers["admin"])
        ).status_code == 401
        assert (await client.get(model_path, headers=inference_headers)).json()[
            "context_length"
        ] == 32768
        default_binding = binding.read_text()
        binding.write_text(
            json.dumps({**json.loads(default_binding), "verify_default_context": False})
        )
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": None,
            "assistant_admission_verified": False,
            "replicas": [
                {
                    "replica_uid": "assistant-model-rep0",
                    "runtime_context_length": 32768,
                },
                {"replica_uid": "assistant-model-rep1", "runtime_context_length": None},
            ],
        }
        assert (
            await client.get(model_path, headers=inference_headers)
        ).status_code == 200
        assert (
            await client.post("/v1/assistant/session", headers=headers["operator"])
        ).status_code == 200

        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": None,
            "assistant_admission_unsupported": True,
            "assistant_admission_verified": False,
        }
        retained_default = await client.get(model_path, headers=inference_headers)
        assert retained_default.status_code == 503
        assert "Relaunch" in retained_default.json()["detail"]
        supervisor.get_model_runtime_info.assert_awaited_with(
            "assistant-model", require_assistant_admission=True
        )
        binding.write_text(default_binding)
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": 32768
        }
        assert (
            await client.post(
                chat_path, headers=inference_headers, json={"model": "other"}
            )
        ).status_code == 404
        assert (
            await client.post(
                chat_path,
                headers=inference_headers,
                json={"model": "cluster-assistant"},
            )
        ).json()["model"] == "assistant-model"

        rejected = await client.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": "not-running"},
        )
        assert rejected.status_code == 409

        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": 4096
        }
        too_small = await client.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": "shared-qwen"},
        )
        assert too_small.status_code == 409
        assert too_small.json()["detail"]["code"] == "assistant_model_context_too_small"
        supervisor.reconcile_assistant_default.assert_not_awaited()
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": None,
            "assistant_admission_unsupported": True,
        }
        retained = await client.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": "shared-qwen"},
        )
        assert retained.status_code == 409
        assert "Relaunch" in retained.json()["detail"]
        supervisor.get_model_runtime_info.assert_awaited_with(
            "shared-qwen", require_assistant_admission=True
        )
        supervisor.reconcile_assistant_default.assert_not_awaited()
        assert not assistant.assistant_preferences(system_settings_path).get(
            "reuse_model_uid"
        )
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": 32768
        }

        saved = await client.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": "shared-qwen"},
        )
        assert (
            saved.status_code == 200
            and saved.json()["reuse_model_uid"] == "shared-qwen"
        )
        supervisor.reconcile_assistant_default.assert_awaited_once_with(
            "assistant-model", "shared-qwen", "a" * 32
        )

        with monkeypatch.context() as patch:
            for setting, path in (
                ("XINFERENCE_SYSTEM_SETTINGS_PATH", system_settings_path),
                ("XINFERENCE_DOWNLOAD_TASK_DB_PATH", tmp_path / "downloads.db"),
                ("XINFERENCE_LAUNCH_HISTORY_DB_PATH", tmp_path / "history.db"),
                ("XINFERENCE_TOKEN_ROUTER_DB_PATH", tmp_path / "router.db"),
            ):
                patch.setattr(supervisor_module, setting, str(path))

            owner = supervisor_module.SupervisorActor(standby=True)
            patch.setattr(
                supervisor.reconcile_assistant_default,
                "side_effect",
                owner.reconcile_assistant_default,
            )
            reusable = supervisor.list_assistant_reusable_models.return_value
            patch.setitem(
                reusable,
                "second-qwen",
                {"model_uid": "second-qwen", "model_name": "qwen3.5"},
            )
            worker = SimpleNamespace(
                get_launch_args=AsyncMock(return_value={}), terminate_model=AsyncMock()
            )
            for uid in reusable:
                owner._model_uid_to_replica_info[uid] = owner._build_replica_info(1)
                owner._replica_model_uid_to_worker[f"{uid}-rep0"] = worker

            # The dedicated model is already stopped after the first selection.
            for uid in ("second-qwen", "shared-qwen"):
                response = await client.put(
                    "/v1/assistant/settings",
                    headers=headers["admin"],
                    json={"reuse_model_uid": uid},
                )
                assert response.status_code == 200, response.text
                assert response.json()["reuse_model_uid"] == uid
                saved = await client.get(
                    "/v1/assistant/settings", headers=headers["admin"]
                )
                assert saved.status_code == 200, saved.text
                assert saved.json()["reuse_model_uid"] == uid
                preferences = assistant.assistant_preferences(system_settings_path)
                assert preferences["reuse_model_uid"] == uid

            worker.terminate_model.assert_not_awaited()
            assert set(owner._model_uid_to_replica_info) == set(reusable)

        ready_binding = binding.read_text()
        binding.write_text(json.dumps({**json.loads(ready_binding), "ready": False}))
        assert (await client.get("/v1/assistant")).json() == {
            "enabled": False,
            "initializing": True,
            "reuses_model": True,
        }
        binding.write_text(ready_binding)
        assert (
            await client.post(
                chat_path,
                headers=inference_headers,
                json={"model": "cluster-assistant"},
            )
        ).json()["model"] == "shared-qwen"
        for capacity in (4096, None):
            supervisor.get_model_runtime_info.return_value = {
                "runtime_context_length": capacity
            }
            assert (
                await client.get(model_path, headers=inference_headers)
            ).status_code == 503
            assert (
                await client.post("/v1/assistant/session", headers=headers["operator"])
            ).status_code == 503
            settings = (
                await client.get("/v1/assistant/settings", headers=headers["admin"])
            ).json()
            assert settings["model"]["status"] == "unavailable"
            assert (
                await client.put(
                    "/v1/assistant/settings",
                    headers=headers["admin"],
                    json={"reuse_model_uid": "shared-qwen"},
                )
            ).status_code == 409
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": 32768
        }
        disabled = await client.put(
            "/v1/assistant/settings", headers=headers["admin"], json={"enabled": False}
        )
        assert disabled.json()["enabled"] is False
        assert (
            await client.get(model_path, headers=inference_headers)
        ).status_code == 503
        assert (
            await client.post("/v1/assistant/session", headers=headers["operator"])
        ).status_code == 503
        key = hmac.new(
            secret.encode(), assistant._CONNECTOR_CONTEXT, hashlib.sha256
        ).hexdigest()
        assert (await call_tool(client, session, key, "list_running_models", {}))[1][
            "status"
        ] == 401

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as restarted:
        assert (await restarted.get("/v1/assistant")).json() == {
            "enabled": False,
            "initializing": False,
            "configured": True,
            "reuses_model": True,
        }
        updated = await restarted.put(
            "/v1/assistant/settings", headers=headers["admin"], json={"enabled": True}
        )
        assert updated.json()["enabled"] is True
        assert (
            await restarted.post("/v1/assistant/session", headers=headers["operator"])
        ).status_code == 200
        supervisor.list_assistant_reusable_models.return_value = {}
        assert (
            await restarted.post("/v1/assistant/session", headers=headers["operator"])
        ).status_code == 503
        restored = await restarted.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": None},
        )
        assert restored.status_code == 200
        assert restored.json()["reuse_model_uid"] is None
        assert (
            await restarted.post(
                chat_path,
                headers=inference_headers,
                json={"model": "cluster-assistant"},
            )
        ).json()["model"] == "assistant-model"
        supervisor.reconcile_assistant_default.assert_awaited_with(
            "assistant-model", None, "a" * 32
        )
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": 16384
        }
        assert (
            await restarted.get(model_path, headers=inference_headers)
        ).status_code == 503
        assert (
            await restarted.post("/v1/assistant/session", headers=headers["operator"])
        ).status_code == 503
        supervisor.get_model_runtime_info.return_value = {
            "runtime_context_length": 32768
        }
        supervisor.get_launch_builtin_model_progress_details.side_effect = (
            assistant.AssistantAutostartConflict("different owner")
        )
        assert (
            await restarted.get(model_path, headers=inference_headers)
        ).status_code == 503
        assert (
            await restarted.post("/v1/assistant/session", headers=headers["operator"])
        ).status_code == 503

        supervisor.list_assistant_reusable_models.return_value = {
            "shared-qwen": {"model_uid": "shared-qwen"}
        }
        committing, commit = asyncio.Event(), asyncio.Event()

        async def delayed_reconcile(model_uid, reuse_uid, setup_id):
            committing.set()
            await commit.wait()
            await reconcile(model_uid, reuse_uid, setup_id)

        supervisor.reconcile_assistant_default.side_effect = delayed_reconcile
        update = asyncio.create_task(
            restarted.put(
                "/v1/assistant/settings",
                headers=headers["admin"],
                json={"reuse_model_uid": "shared-qwen"},
            )
        )
        current = json.loads(binding.read_text())
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        ) as other_api:
            try:
                await asyncio.wait_for(committing.wait(), timeout=5)
                binding.write_text(json.dumps({**current, "ready": False}))
                status = asyncio.create_task(other_api.get("/v1/assistant"))
                # Setup must drain the selection even if its caller disconnects.
                update.cancel()
                done, _ = await asyncio.wait((status, update), timeout=0.05)
                assert not done
            finally:
                commit.set()
                with pytest.raises(asyncio.CancelledError):
                    await update
            assert (await asyncio.wait_for(status, timeout=5)).json()["reuses_model"]
            rejected = await other_api.put(
                "/v1/assistant/settings",
                headers=headers["admin"],
                json={"reuse_model_uid": None},
            )
            assert rejected.status_code == 409
            assert "setup is in progress" in rejected.json()["detail"]


@pytest_asyncio.fixture
async def managed_assistant(monkeypatch, tmp_path):
    model_uid = "xinference-assistant"
    setup_id = "a" * 32
    binding = tmp_path / "binding.json"
    binding.write_text(
        json.dumps(
            {
                "agent_id": 7,
                "model_uid": model_uid,
                "model_setup_id": setup_id,
                "model_alias": model_uid,
                "context_window": 65536,
            }
        )
    )
    monkeypatch.setenv("XINFERENCE_ASSISTANT_SHARED_SECRET", "x" * 32)
    monkeypatch.setenv("XINFERENCE_ASSISTANT_XAGENT_URL", "https://xagent.example")
    monkeypatch.setenv("XINFERENCE_ASSISTANT_BINDING_FILE", str(binding))
    monkeypatch.delenv("XINFERENCE_ASSISTANT_AGENT_ID", raising=False)
    monkeypatch.delenv(supervisor_module.ASSISTANT_AUTOSTART_HOLD_ENV, raising=False)
    monkeypatch.setattr(assistant, "_probe_xagent", AsyncMock(return_value=True))
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(
        assistant, "XINFERENCE_SYSTEM_SETTINGS_PATH", str(settings_path)
    )
    for setting, path in (
        ("XINFERENCE_SYSTEM_SETTINGS_PATH", settings_path),
        ("XINFERENCE_DOWNLOAD_TASK_DB_PATH", tmp_path / "downloads.db"),
        ("XINFERENCE_LAUNCH_HISTORY_DB_PATH", tmp_path / "history.db"),
        ("XINFERENCE_TOKEN_ROUTER_DB_PATH", tmp_path / "router.db"),
    ):
        monkeypatch.setattr(supervisor_module, setting, str(path))

    supervisor = supervisor_module.SupervisorActor()
    supervisor._local_deployment = False
    supervisor._collective_manager_mapping = {}
    supervisor._block_tracker_mapping = {}
    guard = StatusGuardActor()
    supervisor._status_guard_ref = SimpleNamespace(
        get_instance_info=AsyncMock(side_effect=guard.get_instance_info),
    )
    monkeypatch.setattr(
        supervisor,
        "get_launch_builtin_model_progress_details",
        AsyncMock(return_value={"assistant_setup_verified": True}),
    )
    worker_models = {}

    async def terminate(model_uid):
        model = worker_models.pop(model_uid)
        guard.update_instance_info(model["model_uid"], {"status": "TERMINATED"})

    worker = SimpleNamespace(
        address="127.0.0.1:12345",
        list_models=AsyncMock(side_effect=worker_models.copy),
        terminate_model=AsyncMock(side_effect=terminate),
        get_model=AsyncMock(
            return_value=SimpleNamespace(
                get_assistant_runtime_context_length=AsyncMock(return_value=65536)
            )
        ),
    )

    def add_model(uid):
        replica_uid = f"{uid}-rep0"
        supervisor._worker_address_to_worker[worker.address] = worker
        supervisor._model_uid_to_replica_info[uid] = supervisor._build_replica_info(1)
        supervisor._replica_model_uid_to_worker[replica_uid] = worker
        worker_models[replica_uid] = {
            "model_uid": uid,
            "model_name": "qwen3.5",
            "model_type": "LLM",
            "model_ability": ["chat", "tools"],
        }
        instance = InstanceInfo(
            model_name="qwen3.5",
            model_uid=uid,
            model_version=None,
            model_ability=["chat", "tools"],
            replica=1,
            status=LaunchStatus.READY.name,
            instance_created_ts=0,
        )
        guard.set_instance_info(uid, instance)
        supervisor._invalidate_list_models_debounce_cache()
        return instance

    launch = {"model_uid": model_uid, "model_name": "qwen3.5", "n_ctx": 65536}
    supervisor._launch_history_store.claim_assistant_autostart(
        {"launch": launch, "max_retries": 2, "retry_interval_seconds": 1},
        "admin",
        setup_id,
        False,
    )
    auth = AdvancedAuthService(str(tmp_path / "auth.db"), "login-secret", "encryption")
    permissions = ["admin", "models:list", "models:write"]
    user_id = auth.db.create_user("admin", "unused", permissions=permissions)
    token = auth.create_access_token(user_id, "admin", permissions)
    api = object.__new__(RESTfulAPI)
    api._app, api._router = FastAPI(), APIRouter()
    api._auth_service = api._advanced_auth_service = auth
    api._supervisor_ref = supervisor
    api._uid_to_model_name = {}
    assistant.register_routes(api)
    models.register_routes(api)
    api._app.include_router(api._router)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api._app),
            base_url="http://test",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            yield client, supervisor, add_model
    finally:
        task = supervisor._autostart_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _get_assistant_settings(client):
    response = await client.get("/v1/assistant/settings")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_assistant_settings_report_deleted_default_unavailable(
    managed_assistant, monkeypatch
):
    client, supervisor, add_model = managed_assistant
    uid = "xinference-assistant"
    supervisor._schedule_autostart()
    await asyncio.wait_for(supervisor._autostart_task, timeout=10)
    assert (await _get_assistant_settings(client))["model"]["status"] == "starting"

    instance = add_model(uid)
    supervisor._launch_history_store.upsert_autostart(
        {"launch": {"model_uid": "other", "model_name": "other"}, "priority": 200},
        "admin",
    )
    launching, finish = asyncio.Event(), asyncio.Event()

    async def launch_other(launch):
        launching.set()
        await finish.wait()
        return launch["model_uid"]

    monkeypatch.setattr(supervisor, "_launch_autostart_model", launch_other)
    supervisor._schedule_autostart()
    await asyncio.wait_for(launching.wait(), timeout=10)
    instance.status = LaunchStatus.ERROR.name  # Worker recovery retains the route.
    assert (await _get_assistant_settings(client))["model"]["status"] == "starting"
    instance.status = LaunchStatus.READY.name
    assert (await _get_assistant_settings(client))["model"]["status"] == "ready"

    response = await client.delete(f"/v1/models/{uid}")
    assert response.status_code == 200, response.text
    running = await client.get("/v1/models")
    assert running.status_code == 200, running.text
    assert uid not in {model["id"] for model in running.json()["data"]}
    after = await _get_assistant_settings(client)
    finish.set()
    await asyncio.wait_for(supervisor._autostart_task, timeout=10)
    assert after["default_model"] == after["model"]
    assert after["model"]["status"] == "unavailable"
    assert after["model"]["detail"] is None
    assert (await _get_assistant_settings(client))["model"]["status"] == "unavailable"


@pytest.mark.asyncio
async def test_assistant_settings_keep_polling_deleted_default_when_retry_scheduled(
    managed_assistant, monkeypatch
):
    client, supervisor, add_model = managed_assistant
    uid = "xinference-assistant"
    add_model(uid)
    for model_uid, priority in (("retry-first", 50), ("other", 200)):
        supervisor._launch_history_store.upsert_autostart(
            {
                "launch": {"model_uid": model_uid, "model_name": model_uid},
                "priority": priority,
                "retry_interval_seconds": 1,
            },
            "admin",
        )

    launching, finish = asyncio.Event(), asyncio.Event()
    attempts = 0

    async def launch_model(launch: dict) -> str:
        nonlocal attempts
        model_uid = launch["model_uid"]
        if model_uid == "retry-first":
            attempts += 1
            if attempts == 1:
                raise RuntimeError("worker launch failed")
        elif model_uid == "other":
            launching.set()
            await finish.wait()
        add_model(model_uid)
        return model_uid

    monkeypatch.setattr(supervisor, "_launch_autostart_model", launch_model)
    supervisor._schedule_autostart()
    task = supervisor._autostart_task
    await asyncio.wait_for(launching.wait(), timeout=10)
    assert attempts == 1
    assert uid in supervisor._autostart_completed_uids

    response = await client.delete(f"/v1/models/{uid}")
    assert response.status_code == 200, response.text
    after = await _get_assistant_settings(client)
    assert after["xagent_status"] == "ready"
    assert after["model"]["status"] == "starting"
    assert after["default_model"] == after["model"]

    finish.set()
    await asyncio.wait_for(task, timeout=10)
    assert attempts == 2
    assert (await _get_assistant_settings(client))["model"]["status"] == "ready"


@pytest.mark.asyncio
async def test_assistant_settings_keep_starting_until_autostart_retry_is_exhausted(
    managed_assistant, monkeypatch
):
    client, supervisor, add_model = managed_assistant
    add_model("shared-qwen")
    observed = {}
    wait = supervisor._wait_for_autostart_wakeup

    async def launch(_):
        observed["launch"] = (await _get_assistant_settings(client))["model"]["status"]
        raise RuntimeError("worker launch failed")

    async def backoff(delay):
        observed["retry"] = (await _get_assistant_settings(client))["model"]["status"]
        await wait(delay)

    monkeypatch.setattr(supervisor, "_launch_autostart_model", launch)
    monkeypatch.setattr(supervisor, "_wait_for_autostart_wakeup", backoff)
    supervisor._schedule_autostart()
    await asyncio.wait_for(supervisor._autostart_task, timeout=10)
    assert observed["launch"] == "starting"
    assert observed["retry"] == "starting"
    failed = await _get_assistant_settings(client)
    assert failed["model"]["status"] == "error"
    assert failed["model"]["detail"] == "worker launch failed"

    response = await client.put(
        "/v1/assistant/settings", json={"reuse_model_uid": "shared-qwen"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["model"]["status"] == "ready"
    assert response.json()["default_model"]["status"] == "unavailable"


@pytest.mark.asyncio
async def test_assistant_launches_recommended_config(monkeypatch, tmp_path):
    secret = "x" * 32
    monkeypatch.setenv("XINFERENCE_ASSISTANT_SHARED_SECRET", secret)
    monkeypatch.setenv("XINFERENCE_ASSISTANT_XAGENT_URL", "https://xagent.example")
    monkeypatch.setenv("XINFERENCE_ASSISTANT_AGENT_ID", "7")
    monkeypatch.delenv("XINFERENCE_ASSISTANT_BINDING_FILE", raising=False)
    monkeypatch.setattr(
        assistant, "_request_widget_ticket", AsyncMock(return_value="ticket")
    )
    gguf = {
        "model_format": "ggufv2",
        "model_size_in_billions": "0_8",
        "quantizations": ["q4_k_m"],
    }
    pytorch = {
        "model_format": "pytorch",
        "model_size_in_billions": "0_8",
        "quantizations": ["none"],
    }
    engines = {"llama.cpp": [gguf], "vLLM": [pytorch]}
    worker = {
        "worker_ip": "worker:1234",
        "platform": "Linux",
        "device": "cuda",
        "gpu_indices": [1],
        "gpu_count": 1,
        "enable_virtual_env": False,
        "engines": engines,
        "installed_engines": engines,
        "launch_specs": {spec_key(gguf, "q4_k_m"), spec_key(pytorch, "none")},
        "cached_specs": set(),
    }

    async def recommend(body):
        return select_recommendation(
            ModelRecommendationRequest.parse_obj(body), [worker], []
        )

    auth = AdvancedAuthService(str(tmp_path / "auth.db"), "login-secret", "encryption")
    permissions = ["models:list", "models:write"]
    user_id = auth.db.create_user(
        username="operator", password_hash="unused", permissions=permissions
    )
    token = auth.create_access_token(user_id, "operator", permissions)
    supervisor = SimpleNamespace(
        recommend_model=AsyncMock(side_effect=recommend),
        launch_builtin_model=AsyncMock(return_value="test-qwen"),
    )
    app = FastAPI()
    router = APIRouter()
    api = SimpleNamespace(
        _router=router,
        _app=app,
        _auth_service=auth,
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        _uid_to_model_name={},
    )
    app.add_api_route(
        "/v1/models/recommend",
        RESTfulAPI.recommend_model.__get__(api),
        methods=["POST"],
        dependencies=[Security(auth, scopes=["models:list"])],
    )
    app.add_api_route(
        "/v1/models",
        RESTfulAPI.launch_model.__get__(api),
        methods=["POST"],
        dependencies=[Security(auth, scopes=["models:write"])],
    )

    @app.get(
        "/v1/model_registrations/LLM",
        dependencies=[Security(auth, scopes=["models:list"])],
    )
    async def registrations():
        return [{"model_name": "qwen3.5", "is_builtin": True}]

    assistant.register_routes(api)
    app.include_router(router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        session = await client.post(
            "/v1/assistant/session", headers={"Authorization": f"Bearer {token}"}
        )
        assert session.status_code == 200
        session_id = session.json()["session_id"]
        key = hmac.new(
            secret.encode(), b"xinference-assistant-mcp-v1", hashlib.sha256
        ).hexdigest()
        model = {"model_name": "qwen3.5"}
        workload = {"context_length": 4096, "concurrency": 2}
        for constraints, expected_engine in (
            ({}, "vLLM"),
            ({"n_gpu": None}, "llama.cpp"),
            ({"gpu_idx": [1]}, "vLLM"),
        ):
            request = {**model, "constraints": {**workload, **constraints}}
            error, recommendation = await call_tool(
                client, session_id, key, "recommend_model", request
            )
            assert not error and recommendation["status"] == "recommended"
            supervisor.recommend_model.assert_awaited_with(request)
            config = recommendation["config"]
            assert config["model_engine"] == expected_engine
            assert config["context_length"] == 4096
            if expected_engine == "llama.cpp":
                assert config["n_parallel"] == 2
            assert await call_tool(
                client, session_id, key, "launch_model", {**model, **config}
            ) == (False, {"model_uid": "test-qwen"})
            launch = supervisor.launch_builtin_model.call_args.kwargs
            assert {key: launch[key] for key in config} == config
            assert launch["n_gpu"] == constraints.get("n_gpu", "auto")
            assert launch["wait_ready"] is False

        cpu_launch = {**model, "model_engine": "llama.cpp", "n_gpu": "cpu"}
        assert await call_tool(client, session_id, key, "launch_model", cpu_launch) == (
            False,
            {"model_uid": "test-qwen"},
        )
        assert supervisor.launch_builtin_model.call_args.kwargs["n_gpu"] is None
        error, rejected = await call_tool(
            client,
            session_id,
            key,
            "launch_model",
            {**model, **config, "model_path": "/tmp/example"},
        )
        assert error and rejected["status"] == 422
        assert supervisor.launch_builtin_model.await_count == 4


@pytest.mark.asyncio
async def test_manual_assistant_setup_reuses_models_without_managed_startup(
    monkeypatch, tmp_path
):
    from xinference.deploy import assistant_stack

    for name in (
        "XINFERENCE_ASSISTANT_SHARED_SECRET",
        "XINFERENCE_ASSISTANT_XAGENT_URL",
        "XINFERENCE_ASSISTANT_XAGENT_API_URL",
        "XINFERENCE_ASSISTANT_AGENT_ID",
        "XINFERENCE_ASSISTANT_BINDING_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        assistant, "XINFERENCE_SYSTEM_SETTINGS_PATH", str(tmp_path / "settings.json")
    )
    binding = tmp_path / "assistant" / "widget" / "binding.json"
    secret = "s" * 48
    calls = []

    def prepare(path, state_path, **config):
        assert path == binding
        assert state_path == binding.parent.parent / "web-setup.json"
        assert config["credentials"] == {"username": "owner", "password": "temporary"}
        calls.append(config["model_uid"])
        path.parent.mkdir(parents=True, exist_ok=True)
        assistant_stack._write(
            path,
            {
                "agent_id": 7,
                "manual_model_uid": config["model_uid"],
                "context_window": config["context_window"],
                "model_alias": "xinference-assistant",
                "xagent_url": config["xagent_url"],
                "widget_url": config["widget_url"],
                "shared_secret": secret,
                "ready": False,
            },
        )
        return 7, secret

    async def issue_ticket(url, grant, *, agent_id):
        assert url == "http://xagent:8000"
        assert agent_id == 7
        assert (
            jwt.decode(
                grant, secret, algorithms=["HS256"], audience="xagent:xinference-widget"
            )["agent_id"]
            == 7
        )
        if len(calls) == 1:
            raise assistant.HTTPException(502, "Ticket failed")
        return "signed-ticket"

    monkeypatch.setattr(assistant_stack, "prepare_manual_assistant", prepare)
    monkeypatch.setattr(assistant, "_request_widget_ticket", issue_ticket)
    monkeypatch.setattr(assistant, "_probe_xagent", AsyncMock(return_value=True))
    auth = AdvancedAuthService(str(tmp_path / "auth.db"), "login-secret", "encryption")
    headers = {}
    for username, permissions in (
        ("operator", ["models:list"]),
        ("admin", ["admin", "models:list"]),
    ):
        uid = auth.db.create_user(
            username=username, password_hash="unused", permissions=permissions
        )
        headers[username] = {
            "Authorization": f"Bearer {auth.create_access_token(uid, username, permissions)}"
        }

    supervisor = SimpleNamespace(
        list_assistant_reusable_models=AsyncMock(
            return_value={
                uid: {"model_uid": uid, "model_name": "qwen3.5"}
                for uid in ("existing", "replacement")
            }
        ),
        can_launch_model_uid=AsyncMock(return_value=True),
        get_model_runtime_info=AsyncMock(
            return_value={"runtime_context_length": 16384}
        ),
    )

    def create_app():
        app, router = FastAPI(), APIRouter()
        assistant.register_routes(
            SimpleNamespace(
                _router=router,
                _app=app,
                _auth_service=auth,
                _get_supervisor_ref=AsyncMock(return_value=supervisor),
            )
        )
        app.include_router(router)
        return app

    payload = {
        "model_uid": "existing",
        "xagent_url": "http://xagent:8000",
        "widget_url": "https://xagent.example",
        "xinference_url": "http://xinference:9997",
        "username": "owner",
        "password": "temporary",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        reusable_models = supervisor.list_assistant_reusable_models.return_value
        supervisor.list_assistant_reusable_models.return_value = {}
        empty = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        default_launch = empty["setup_model_launch"]
        expected_launch = assistant_stack.AssistantSettings().launch()
        default_uid = default_launch.pop("model_uid")
        assert default_uid != expected_launch.pop("model_uid")
        assert default_launch == expected_launch
        supervisor.list_assistant_reusable_models.return_value = reusable_models
        settings = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        assert settings["can_setup"] and not settings["configured"]
        assert "binding_file" not in settings
        assert "setup_model_launch" not in settings
        assert [item["model_uid"] for item in settings["reusable_models"]] == [
            "existing",
            "replacement",
        ]
        assert (
            await client.post(
                "/v1/assistant/setup", json=payload, headers=headers["operator"]
            )
        ).status_code == 403
        assert (
            await client.post(
                "/v1/assistant/setup",
                json={**payload, "model_uid": "unknown"},
                headers=headers["admin"],
            )
        ).status_code == 409

        assert not calls
        failed = await client.post(
            "/v1/assistant/setup", json=payload, headers=headers["admin"]
        )
        assert failed.status_code == 502
        assert not (await client.get("/v1/assistant")).json()["enabled"]
        assert json.loads(binding.read_text())["failed"]

        response = await client.post(
            "/v1/assistant/setup", json=payload, headers=headers["admin"]
        )
        assert response.status_code == 200, response.text
        settings = response.json()
        assert settings["enabled"] and settings["can_select_model"]
        assert not settings["can_setup"]
        assert settings["reuse_model_uid"] == "existing"
        assert "temporary" not in binding.read_text()
        assert (await client.get("/v1/assistant")).json()["enabled"]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        response = await client.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": "replacement"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["reuse_model_uid"] == "replacement"
        session = await client.post(
            "/v1/assistant/session", headers=headers["operator"]
        )
        assert session.status_code == 200, session.text
        assert (
            session.json()["widget_url"]
            == "https://xagent.example/widget/chat/7#embed_ticket=signed-ticket"
        )
        assert (
            await client.post(
                "/v1/assistant/setup", json=payload, headers=headers["admin"]
            )
        ).status_code == 409

        supervisor.list_assistant_reusable_models.return_value = {}
        unavailable = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        assert unavailable["model"]["status"] == "unavailable"
        assert "setup_model_launch" not in unavailable

        supervisor.list_assistant_reusable_models.return_value = {
            default_uid: {"model_uid": default_uid, "model_name": "qwen3.5"}
        }
        selected = await client.put(
            "/v1/assistant/settings",
            headers=headers["admin"],
            json={"reuse_model_uid": default_uid},
        )
        assert selected.status_code == 200, selected.text
        assert "setup_model_launch" not in selected.json()

        supervisor.list_assistant_reusable_models.return_value = {}
        stopped = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        assert stopped["model"]["status"] == "unavailable"
        assert stopped["setup_model_launch"] == {
            **expected_launch,
            "model_uid": default_uid,
        }

        supervisor.can_launch_model_uid.return_value = False
        busy = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        assert "setup_model_launch" not in busy

    supervisor.can_launch_model_uid.return_value = True
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        retry = (
            await client.get("/v1/assistant/settings", headers=headers["admin"])
        ).json()
        assert retry["setup_model_launch"] == stopped["setup_model_launch"]
    supervisor.can_launch_model_uid.assert_awaited_with(default_uid)


@pytest.mark.parametrize("supports_pairing", [False, True])
def test_xagent_setup_checks_version_and_admin_before_creating_resources(
    tmp_path, supports_pairing
):
    from click import ClickException

    from xinference.deploy.assistant_stack import _ensure_xagent

    requests = []

    def respond(request):
        requests.append((request.method, request.url.path))
        if request.url.path == "/api/integrations/xinference/capabilities":
            return httpx.Response(
                200 if supports_pairing else 404,
                json={"agent_binding": supports_pairing},
            )
        if request.url.path == "/api/auth/setup-status":
            return httpx.Response(200, json={"needs_setup": False})
        if request.url.path == "/api/auth/login":
            return httpx.Response(
                200, json={"user": {"is_admin": False}, "access_token": "example"}
            )
        pytest.fail(f"Unexpected setup request: {request.method} {request.url.path}")

    state = tmp_path / "setup.json"
    detail = "administrator access" if supports_pairing else "Upgrade Xagent"
    with httpx.Client(
        base_url="http://xagent", transport=httpx.MockTransport(respond)
    ) as client:
        with pytest.raises(ClickException, match=detail):
            _ensure_xagent(
                client,
                False,
                {},
                state,
                "xinference-assistant",
                "model-key",
                "http://xinference",
                8192,
                lambda agent_id: pytest.fail(f"Unexpected Agent {agent_id}"),
                credentials={"username": "user", "password": "sample"},
                widget_secret="x" * 43,
            )
    assert not state.exists()
    expected = [("GET", "/api/integrations/xinference/capabilities")]
    if supports_pairing:
        expected += [("GET", "/api/auth/setup-status"), ("POST", "/api/auth/login")]
    assert requests == expected


@pytest.mark.asyncio
async def test_assistant_mcp_rejects_a_too_deeply_nested_body(monkeypatch, tmp_path):
    monkeypatch.setenv("XINFERENCE_ASSISTANT_SHARED_SECRET", "s" * 32)
    monkeypatch.setenv("XINFERENCE_ASSISTANT_XAGENT_URL", "https://xagent.example")
    monkeypatch.setenv("XINFERENCE_ASSISTANT_AGENT_ID", "7")
    monkeypatch.delenv("XINFERENCE_ASSISTANT_XAGENT_API_URL", raising=False)
    monkeypatch.delenv("XINFERENCE_ASSISTANT_BINDING_FILE", raising=False)
    auth = AdvancedAuthService(str(tmp_path / "auth.db"), "login-secret", "encryption")
    app = FastAPI()
    router = APIRouter()
    assistant.register_routes(
        SimpleNamespace(_router=router, _app=app, _auth_service=auth)
    )
    app.include_router(router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/assistant/mcp",
            content=too_deeply_nested(),
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 400
    assert response.json() == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32600, "message": "Invalid request"},
    }
