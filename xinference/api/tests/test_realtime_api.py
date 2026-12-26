# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import asyncio
import json
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from itertools import cycle
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import aiohttp
import pytest
from fastapi import APIRouter, FastAPI, HTTPException, WebSocketDisconnect
from fastapi.testclient import TestClient
from starlette.requests import Request

from ...core.realtime.protocol import RealtimeError, RealtimeLimits
from ...core.supervisor import ReplicaInfo, SupervisorActor
from ...core.tests.test_realtime_runtime import (
    CONFIG,
    FakeModel,
    FakeSession,
    RealtimeRuntime,
    wait_empty,
)
from .. import realtime as gateway
from ..routers.realtime import register_routes
from .test_audio_capabilities import replicated_audio


@asynccontextmanager
async def serve_gateway(authenticated=False, backend_model=None, api_instance=None):
    import socket

    import uvicorn

    model = backend_model or FakeModel()
    if backend_model is None:
        model.load()
    runtime = RealtimeRuntime(model, "fake", "fake-0")
    await runtime.start("127.0.0.1")
    actor = SimpleNamespace(
        get_realtime_endpoint=AsyncMock(side_effect=runtime.issue_ticket)
    )
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(return_value={"model_type": "audio"}),
        get_model=AsyncMock(return_value=actor),
    )
    supervisor._replica_autoscalers = {}
    supervisor.get_realtime_endpoint = SupervisorActor.get_realtime_endpoint.__get__(
        supervisor
    )
    api = SimpleNamespace(
        _router=APIRouter(),
        _get_supervisor_ref=AsyncMock(return_value=supervisor),
        is_authenticated=lambda: authenticated,
        _check_model_access=lambda *args, **kwargs: None,
        _is_ip_allowed=lambda ip: True,
        _auth_service=AsyncMock(return_value={"id": 7}),
    )
    if api_instance is None:
        register_routes(api)
        app = FastAPI()
        app.include_router(api._router)
    else:
        api = api_instance
        api._get_supervisor_ref = AsyncMock(return_value=supervisor)
        api.serve(server_factory=lambda config: SimpleNamespace(run=lambda: None))
        app = api._app
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical", ws="websockets"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        if task.done():
            await task
        await asyncio.sleep(0.01)
    try:
        yield SimpleNamespace(
            api=api,
            runtime=runtime,
            actor=actor,
            supervisor=supervisor,
            url=f"ws://127.0.0.1:{sock.getsockname()[1]}/v1/models/fake/realtime",
        )
    finally:
        server.should_exit = True
        await task
        await runtime.stop()


@pytest.mark.parametrize("task_name", ["binary.echo", "audio.transcription"])
async def test_gateway_common_protocol(task_name):
    async with serve_gateway() as service:
        async with aiohttp.ClientSession() as client:
            ws = await client.ws_connect(service.url)
            await ws.send_json({**CONFIG, "task": task_name})
            assert (await ws.receive_json())["event"] == "session.started"
            await ws.send_bytes(b"1234")
            assert (await ws.receive_json())["data"]["received_bytes"] == 4
            await ws.send_json({"event": "input.end"})
            assert (await ws.receive_json())["data"]["done"]
            assert (await ws.receive_json())["event"] == "session.closed"
            await ws.close()
        await wait_empty(service.runtime)
        service.supervisor.get_model.assert_awaited_once_with("fake")
        service.actor.get_realtime_endpoint.assert_awaited_once()


async def test_capabilities_then_connect_uses_both_replicas():
    async with replicated_audio() as audio:
        register_routes(audio.api)
        app = FastAPI()
        app.include_router(audio.api._router)

        def connect():
            with TestClient(app) as client, ExitStack() as connections:
                for _ in range(2):
                    response = client.get("/v1/models/custom/audio/capabilities")
                    assert response.status_code == 200
                    assert response.json() == audio.capabilities
                    ws = connections.enter_context(
                        client.websocket_connect("/v1/models/custom/realtime")
                    )
                    ws.send_json(CONFIG)
                    event = ws.receive_json()
                    assert event["event"] == "session.started", event
                assert [runtime.active_count for runtime in audio.runtimes] == [1, 1]

        # Keep the backend runtimes' event loop running while TestClient blocks.
        await asyncio.wait_for(asyncio.to_thread(connect), 10)
        for runtime in audio.runtimes:
            await wait_empty(runtime)


async def test_autoscaled_realtime_skips_full_or_draining_replica():
    async with serve_gateway() as service:
        supervisor = service.supervisor
        supervisor._replica_autoscalers["fake"] = SimpleNamespace(
            draining={1}, should_avoid=lambda replica: False
        )
        supervisor._replica_model_uid_to_worker = {
            f"fake-rep{i}": object() for i in range(3)
        }
        supervisor._model_uid_to_replica_info = {
            "fake": ReplicaInfo(3, cycle([0, 1, 2]), active_replica_ids=[0, 1, 2])
        }
        full = SimpleNamespace(
            get_realtime_endpoint=AsyncMock(
                side_effect=RealtimeError("capacity_exceeded", "Full", 1013)
            )
        )
        supervisor._get_replica_model = AsyncMock(
            side_effect=lambda uid, replica: {0: full, 2: service.actor}[replica]
        )
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(service.url) as ws:
                await ws.send_json(CONFIG)
                assert (await ws.receive_json())["event"] == "session.started"
                await ws.send_bytes(b"1234")
                assert (await ws.receive_json())["data"]["received_bytes"] == 4
        assert [
            call.args[1] for call in supervisor._get_replica_model.await_args_list
        ] == [
            0,
            2,
        ]


@pytest.mark.parametrize("error", [aiohttp.ClientConnectionError, asyncio.TimeoutError])
async def test_gateway_releases_duplex_slot_on_connect_failure(error):
    from ...core.model import ModelActor

    async with serve_gateway() as service:
        runtime = service.runtime
        runtime.replica_model_uid = "fake-rep3"
        runtime.capabilities["tasks"]["full_duplex"] = {}
        model = SimpleNamespace(_realtime_runtime=runtime, _require_ready=lambda: None)
        service.actor.get_realtime_endpoint.side_effect = (
            ModelActor.get_realtime_endpoint.__get__(model)
        )
        service.actor.release_realtime_ticket = AsyncMock(
            side_effect=ModelActor.release_realtime_ticket.__get__(model)
        )
        supervisor = service.supervisor
        supervisor._get_replica_model = AsyncMock(return_value=service.actor)
        supervisor.release_realtime_ticket = (
            SupervisorActor.release_realtime_ticket.__get__(supervisor)
        )
        config = {**CONFIG, "task": "full_duplex"}
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(service.url) as ws:
                # Fail only the gateway's internal handshake, before the
                # worker has received the single-use ticket.
                with patch.object(aiohttp.ClientSession, "ws_connect") as connect:
                    connect.return_value.__aenter__.side_effect = error()
                    await ws.send_json(config)
                    event = await ws.receive_json(timeout=3)
                    assert event["code"] == "endpoint_unavailable"
                    connect.assert_called_once()
            assert runtime.active_count == runtime.pending_admissions == 0
            supervisor._get_replica_model.assert_awaited_once_with("fake", 3)
            async with client.ws_connect(service.url) as ws:
                await ws.send_json(config)
                assert (await ws.receive_json(timeout=3))["event"] == "session.started"
        await wait_empty(runtime)
        supervisor._get_replica_model.assert_awaited_once()


async def test_cancelled_backend_handshake_releases_ticket():
    connecting = asyncio.Event()

    async def pending():
        connecting.set()
        await asyncio.Future()

    client = MagicMock()
    client.ws_connect.return_value.__aenter__.side_effect = pending
    supervisor = SimpleNamespace(release_realtime_ticket=AsyncMock())
    async with serve_gateway() as service:
        descriptor = service.runtime.issue_ticket("u", "binary.echo", reserve=True)

        async def connect():
            async with gateway._connect_backend(
                client, supervisor, descriptor, "fake", RealtimeLimits()
            ):
                pytest.fail("The cancelled connection must not reach the worker")

        task = asyncio.create_task(connect())
        await asyncio.wait_for(connecting.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        supervisor.release_realtime_ticket.assert_awaited_once_with(
            descriptor["replica_model_uid"], descriptor["ticket"]
        )


async def test_gateway_media_frame_below_limit_completes():
    size = 65535
    async with serve_gateway() as service:
        async with aiohttp.ClientSession() as client:
            ws = await client.ws_connect(service.url)
            await ws.send_json(CONFIG)
            assert (await ws.receive_json(timeout=2))["event"] == "session.started"
            await ws.send_bytes(b"\x00" * size)
            assert (await ws.receive_json(timeout=2))["data"] == {
                "received_bytes": size
            }
            await ws.send_json({"event": "input.end"})
            assert (await ws.receive_json(timeout=2))["data"]["done"]
            assert (await ws.receive_json(timeout=2))["reason"] == "completed"
            await ws.close()
        await wait_empty(service.runtime)


@pytest.mark.parametrize("extra_bytes", [0, 1], ids=["at-limit", "over-limit"])
async def test_gateway_output_message_size_boundary(monkeypatch, extra_bytes):
    limit = 512

    async def echo_text(session, frame):
        await session.emit({"text": frame.decode("ascii")})

    monkeypatch.setattr(FakeSession, "receive_input", echo_text)
    monkeypatch.setattr(
        gateway,
        "RealtimeLimits",
        lambda: replace(RealtimeLimits(), max_output_bytes=limit),
    )
    async with replicated_audio(replica_count=1) as audio:
        # The backend may send exactly what the gateway accepts, or one byte more.
        runtime = audio.runtimes[0]
        runtime.limits = replace(runtime.limits, max_output_bytes=limit + extra_bytes)
        register_routes(audio.api)
        app = FastAPI()
        app.include_router(audio.api._router)

        def connect():
            with (
                TestClient(app) as client,
                client.websocket_connect("/v1/models/custom/realtime") as ws,
            ):
                ws.send_json(CONFIG)
                assert ws.receive_json()["event"] == "session.started"
                # Measure the output envelope with a one-byte frame, then size the
                # next frame so the output message is exactly limit + extra_bytes.
                ws.send_bytes(b"x")
                envelope = len(ws.receive_text().encode("utf-8")) - 1
                ws.send_bytes(b"x" * (limit + extra_bytes - envelope))
                message = ws.receive_text()
                event = json.loads(message)
                if extra_bytes == 0:
                    assert event["event"] == "output", event
                    assert len(message.encode("utf-8")) == limit
                else:
                    assert event["event"] == "error", event
                    assert event["code"] == "endpoint_unavailable"
                    with pytest.raises(WebSocketDisconnect) as error:
                        ws.receive_text()
                    assert error.value.code == 1011

        await asyncio.wait_for(asyncio.to_thread(connect), 10)
        await wait_empty(runtime)


@pytest.mark.parametrize(
    "payload,code,close_code",
    [
        pytest.param(b"\x00" * 200000, "message_too_large", 1009, id="oversized-media"),
        pytest.param("hello", "invalid_event", 1008, id="invalid-json"),
        pytest.param("[1]", "invalid_event", 1008, id="non-object"),
        pytest.param('{"event": 1}', "invalid_event", 1008, id="non-string-event"),
    ],
)
async def test_gateway_reports_upload_error_before_close(payload, code, close_code):
    async with serve_gateway() as service:
        async with aiohttp.ClientSession() as client:
            ws = await client.ws_connect(service.url)
            await ws.send_json(CONFIG)
            assert (await ws.receive_json(timeout=2))["event"] == "session.started"
            if isinstance(payload, bytes):
                await ws.send_bytes(payload)
            else:
                await ws.send_str(payload)
            message = await ws.receive(timeout=2)
            assert message.type == aiohttp.WSMsgType.TEXT
            event = message.json()
            assert event["event"] == "error"
            assert event["code"] == code
            message = await ws.receive(timeout=2)
            assert message.type == aiohttp.WSMsgType.CLOSE
            assert ws.close_code == close_code
            await ws.close()
        await wait_empty(service.runtime)


async def test_auth_reuses_http_policy_and_model_permissions():
    async with serve_gateway(authenticated=True) as service:
        async with aiohttp.ClientSession() as client:
            ws = await client.ws_connect(
                service.url, headers={"Authorization": "Bearer secret"}
            )
            await ws.send_json(CONFIG)
            await ws.receive_json()
            call = service.api._auth_service.call_args.kwargs
            assert isinstance(call["request"], Request)
            assert call["request"].method == "GET"
            assert call["token"] == "secret"
            assert call["security_scopes"].scopes == ["models:read"]
            await ws.close()
            service.actor.get_realtime_endpoint.assert_awaited_once_with(
                "7", "binary.echo"
            )


@pytest.mark.parametrize("failure", ["auth", "permission", "origin"])
async def test_reject_before_routing(failure, monkeypatch):
    monkeypatch.delenv("XINFERENCE_REALTIME_ALLOWED_ORIGINS", raising=False)
    async with serve_gateway(authenticated=True) as service:
        if failure == "auth":
            service.api._auth_service.side_effect = HTTPException(401, "denied")
        if failure == "permission":

            def deny(*args, **kwargs):
                raise HTTPException(403, "denied")

            service.api._check_model_access = deny
        headers = {"Origin": "https://evil.invalid"} if failure == "origin" else {}
        async with aiohttp.ClientSession() as client:
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await client.ws_connect(service.url, headers=headers)
        service.supervisor.get_model.assert_not_awaited()


async def test_gateway_disconnect_releases_runtime():
    async with serve_gateway() as service:
        async with aiohttp.ClientSession() as client:
            ws = await client.ws_connect(service.url)
            await ws.send_json(CONFIG)
            await ws.receive_json()
            await ws.close()
        await wait_empty(service.runtime)


@pytest.mark.usefixtures("isolated_system_settings")
@pytest.mark.parametrize("allowed", [False, True])
async def test_ip_allowlist_through_real_api_stack(monkeypatch, tmp_path, allowed):
    from .. import restful_api

    monkeypatch.setattr(restful_api, "is_auth_advanced", lambda: False)
    monkeypatch.setattr(restful_api, "is_metrics_disabled", lambda: True)
    monkeypatch.setenv("XINFERENCE_GUARD_ENABLED", "false")
    for name, filename in (
        ("XINFERENCE_AUTH_DB_PATH", "auth.db"),
        ("XINFERENCE_LAUNCH_HISTORY_DB_PATH", "history.db"),
        ("XINFERENCE_MONITOR_CONFIG_DB_PATH", "monitor.db"),
    ):
        monkeypatch.setattr(restful_api, name, str(tmp_path / filename))
    monkeypatch.setattr(restful_api.RESTfulAPI, "_allowed_ip_list", None)
    monkeypatch.setattr(
        restful_api,
        "XINFERENCE_ALLOWED_IPS",
        "127.0.0.0/8" if allowed else "192.0.2.0/24",
    )
    api = restful_api.RESTfulAPI("127.0.0.1:1", "127.0.0.1", 0)
    async with serve_gateway(api_instance=api) as service:
        async with aiohttp.ClientSession() as client:
            # Use the HTTP middleware as a control, not a simplified route-only app.
            http_url = service.url.replace("ws://", "http://").split("/v1/")[0]
            async with client.get(http_url + "/docs") as response:
                assert response.status == (200 if allowed else 403)
            if allowed:
                ws = await client.ws_connect(service.url)
                await ws.send_json(CONFIG)
                assert (await ws.receive_json())["event"] == "session.started"
                await ws.close()
                await wait_empty(service.runtime)
            else:
                with pytest.raises(aiohttp.WSServerHandshakeError) as error:
                    await client.ws_connect(service.url)
                assert error.value.status == 403
                service.api._get_supervisor_ref.assert_not_awaited()
                service.supervisor.describe_model.assert_not_awaited()
                service.supervisor.get_model.assert_not_awaited()
                assert service.runtime.active_count == 0


@pytest.mark.parametrize("authenticated", [True, False])
async def test_browser_auth_before_session(monkeypatch, authenticated):
    monkeypatch.delenv("XINFERENCE_REALTIME_ALLOWED_ORIGINS", raising=False)
    async with serve_gateway(authenticated=authenticated) as service:
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                service.url,
                protocols=[gateway.BROWSER_PROTOCOL],
                origin=service.url.replace("ws:", "http:").split("/v1/")[0],
            ) as ws:
                assert ws.protocol == gateway.BROWSER_PROTOCOL
                await ws.send_json(
                    {
                        "event": "session.authenticate",
                        "token": "test" if authenticated else None,
                    }
                )
                await ws.send_json(CONFIG)
                assert (await ws.receive_json())["event"] == "session.started"
                if authenticated:
                    assert service.api._auth_service.call_args.kwargs["token"] == "test"
                else:
                    service.api._auth_service.assert_not_awaited()
                await ws.send_bytes(b"1234")
                assert (await ws.receive_json())["data"]["received_bytes"] == 4
        await wait_empty(service.runtime)


@pytest.mark.parametrize(
    "permission,value,allowed",
    [
        ("model_id", "other", False),
        ("model_type", "LLM", False),
        ("model_id", "fake", True),
        ("model_type", "audio", True),
        ("jwt", None, True),
    ],
)
async def test_browser_model_permissions(
    monkeypatch, tmp_path, permission, value, allowed
):
    from ..oauth2.advanced import audit
    from ..oauth2.advanced.auth_service import AdvancedAuthService
    from ..restful_api import RESTfulAPI

    monkeypatch.delenv("XINFERENCE_REALTIME_ALLOWED_ORIGINS", raising=False)
    auth = AdvancedAuthService(
        db_path=str(tmp_path / "auth.db"),
        jwt_secret_key="test-secret",
        encryption_key="test-encryption-key",
    )
    user = auth.db.create_user(
        username="voice",
        password_hash="unused",
        source="local",
        enabled=1,
        must_change_password=0,
        permissions=["models:read"],
    )
    if permission == "jwt":
        token = auth.create_access_token(user, "voice", ["models:read"])
    else:
        token = auth.create_api_key_for_user(
            user,
            "browser",
            model_permissions=[
                {"permission_type": permission, "permission_value": value}
            ],
        )["key"]
    validate = Mock(wraps=auth.validate_model_access)
    monkeypatch.setattr(auth, "validate_model_access", validate)
    record = Mock()
    monkeypatch.setattr(audit, "record_audit_event", record)
    async with serve_gateway(authenticated=True) as service:
        api = service.api
        api._advanced_auth_service = api._auth_service = auth
        api._uid_to_model_name = {}
        api._check_model_access = RESTfulAPI._check_model_access.__get__(api)
        api._record_audit = RESTfulAPI._record_audit.__get__(api)
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                service.url,
                protocols=[gateway.BROWSER_PROTOCOL],
                origin=service.url.replace("ws:", "http:").split("/v1/")[0],
            ) as ws:
                await ws.send_json({"event": "session.authenticate", "token": token})
                await ws.send_json(CONFIG)
                if allowed:
                    event = await ws.receive_json(timeout=3)
                    assert event["event"] == "session.started"
                    service.actor.get_realtime_endpoint.assert_awaited_once()
                else:
                    assert (await ws.receive(timeout=3)).data == 1008
                    service.supervisor.get_model.assert_not_awaited()
                    service.actor.get_realtime_endpoint.assert_not_awaited()
                    record.assert_called_once()
                    assert record.call_args.kwargs["model_id"] == "fake"
                    assert record.call_args.kwargs["status"] == "denied"
                    assert record.call_args.kwargs["status_code"] == 403
                if permission == "jwt":
                    validate.assert_called_once_with(token, "fake", "audio")
                else:
                    validate.assert_not_called()


async def test_browser_rejects_before_model_lookup(monkeypatch):
    monkeypatch.setenv("XINFERENCE_REALTIME_ALLOWED_ORIGINS", "https://ui.test")
    async with serve_gateway(authenticated=True) as service:
        service.api._auth_service.side_effect = HTTPException(401, "denied")
        async with aiohttp.ClientSession() as client:
            for origin in (None, "https://other.test"):
                with pytest.raises(aiohttp.WSServerHandshakeError):
                    await client.ws_connect(
                        service.url, protocols=[gateway.BROWSER_PROTOCOL], origin=origin
                    )
            for event in (
                CONFIG,
                {"event": "session.authenticate", "token": "invalid"},
            ):
                async with client.ws_connect(
                    service.url,
                    protocols=[gateway.BROWSER_PROTOCOL],
                    origin="https://ui.test",
                ) as ws:
                    await ws.send_json(event)
                    assert (await ws.receive(timeout=3)).data == 1008
        service.api._auth_service.assert_awaited_once()
        service.api._get_supervisor_ref.assert_not_awaited()
        service.actor.get_realtime_endpoint.assert_not_awaited()
