# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from .. import restful_api
from ..handlers import chat as chat_handler
from ..restful_api import RESTfulAPI
from .test_llm_request_abort import _new_api
from .test_model_request_logging import _app


class _Request:
    client = "test-client"

    def __init__(self, body, credential="one"):
        self.headers = {"Authorization": f"Bearer {credential}"} if credential else {}
        self.body = body
        self.state = SimpleNamespace()

    async def json(self):
        return self.body


def test_cache_session_scope_matches_chat_and_control_and_isolates_credentials():
    body = {"id": "agent", "revision": 1, "phase": "waiting"}
    chat = RESTfulAPI._cache_session_tag(_Request(body), body)
    control = RESTfulAPI._cache_session_tag(_Request(body), body, control=True)
    other = RESTfulAPI._cache_session_tag(_Request(body, "two"), body, control=True)
    assert chat.id == control.id != other.id
    assert "agent" not in chat.id and "one" not in chat.id
    assert chat.phase == "active" and control.phase == "waiting"
    assert chat.scope == control.scope != other.scope
    assert "expected_wait_ms" not in control.to_dict()


@pytest.mark.parametrize("wait", [0, 299_000, None])
def test_expected_wait_only_reaches_waiting_controls(wait):
    body = {"id": "agent", "revision": 1, "phase": "waiting", "expected_wait_ms": wait}
    tag = RESTfulAPI._cache_session_tag(_Request(body), body, control=True)
    if wait is None:
        assert "expected_wait_ms" not in tag.to_dict()
    else:
        assert tag.to_dict()["expected_wait_ms"] == wait
    chat = RESTfulAPI._cache_session_tag(_Request(body), body)
    assert chat.phase == "active"
    assert "expected_wait_ms" not in chat.to_dict()


def test_anonymous_clients_share_scope_and_session_ids_must_be_unique():
    body = {"id": "agent", "revision": 0}
    first = RESTfulAPI._cache_session_tag(_Request({}, credential=None), body)
    second = RESTfulAPI._cache_session_tag(_Request({}, credential=None), body)
    other = RESTfulAPI._cache_session_tag(
        _Request({}, credential=None), dict(body, id="other")
    )
    assert first.id == second.id != other.id
    assert first.scope == second.scope == other.scope


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session",
    [False, 42, {}, {"id": "a", "revision": True}, {"id": " ", "revision": 0}],
)
async def test_chat_invalid_cache_session_returns_400(monkeypatch, session):
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    supervisor = SimpleNamespace(update_cache_session=AsyncMock())
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    model = SimpleNamespace(
        is_vllm_backend=AsyncMock(return_value=True), chat=AsyncMock()
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    with pytest.raises(HTTPException) as caught:
        await api.create_chat_completion(
            _Request(
                {
                    "model": "model",
                    "messages": [{"role": "user", "content": "OK"}],
                    "cache_session": session,
                }
            )
        )
    assert caught.value.status_code == 400
    supervisor.update_cache_session.assert_not_awaited()
    model.chat.assert_not_awaited()


@pytest.fixture
async def control_client():
    api = _new_api()
    get_supervisor = AsyncMock()
    api._get_supervisor_ref = get_supervisor
    app = _app("/v1/models/{model_uid}/cache_sessions", api.update_cache_session)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
        headers={"content-type": "application/json"},
    ) as client:
        yield client, get_supervisor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b'{"id": "agent"', id="malformed-json"),
        pytest.param(b"", id="empty-body"),
        pytest.param(b"\xff", id="invalid-utf8"),
    ],
)
async def test_control_unreadable_json_returns_400(control_client, body: bytes):
    client, get_supervisor = control_client
    response = await client.post("/v1/models/model/cache_sessions", content=body)

    assert response.status_code == 400
    assert response.json() == {"detail": "Request body must be valid JSON"}
    get_supervisor.assert_not_awaited()


@pytest.mark.asyncio
async def test_control_invalid_cache_session_returns_400(control_client):
    client, get_supervisor = control_client
    response = await client.post("/v1/models/model/cache_sessions", content=b"[]")

    assert response.status_code == 400
    assert response.json() == {"detail": "cache_session must be an object"}
    get_supervisor.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase,wait",
    [("active", 1), ("finished", 1)]
    + [("waiting", value) for value in (True, 3.5, "4", -1, 299_001, 300_000)],
)
async def test_invalid_wait_does_not_reach_supervisor(control_client, phase, wait):
    client, get_supervisor = control_client
    response = await client.post(
        "/v1/models/model/cache_sessions",
        json={"id": "agent", "revision": 1, "phase": phase, "expected_wait_ms": wait},
    )
    assert response.status_code == 400
    assert "expected_wait_ms" in response.json()["detail"]
    get_supervisor.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", [0, 10])
async def test_zero_width_window_does_not_reach_supervisor(control_client, wait):
    client, get_supervisor = control_client
    response = await client.post(
        "/v1/models/model/cache_sessions",
        json={
            "id": "agent",
            "revision": 1,
            "phase": "waiting",
            "expected_wait_ms": wait,
            "wait_window_ms": [wait, wait],
        },
    )
    assert response.status_code == 400
    assert "wait_window_ms" in response.json()["detail"]
    get_supervisor.assert_not_awaited()


@pytest.mark.asyncio
async def test_control_authorizes_model_and_reports_stale_revision():
    api = object.__new__(RESTfulAPI)
    api._check_model_access = Mock()
    supervisor = SimpleNamespace(update_cache_session=AsyncMock(return_value=False))
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    request = _Request(
        {
            "id": "agent",
            "revision": 1,
            "phase": "waiting",
            "expected_wait_ms": 800,
            "wait_window_ms": [250, 1100],
        }
    )
    response = await api.update_cache_session("model", request)
    assert json.loads(response.body) == {"accepted": False}
    api._check_model_access.assert_called_once_with(request, "model", "LLM")
    sent = supervisor.update_cache_session.call_args.args
    assert sent[0] == "model" and sent[1]["id"] != "agent"
    assert sent[1]["phase"] == "waiting"
    assert sent[1]["expected_wait_ms"] == 800
    assert sent[1]["wait_window_ms"] == [250, 1100]


@pytest.mark.asyncio
async def test_unauthorized_control_never_reaches_tracker():
    api = object.__new__(RESTfulAPI)
    api._check_model_access = Mock(side_effect=HTTPException(403, "Denied"))
    api._get_supervisor_ref = AsyncMock()
    with pytest.raises(HTTPException) as exc:
        await api.update_cache_session(
            "model", _Request({"id": "a", "revision": 0, "phase": "finished"})
        )
    assert exc.value.status_code == 403
    api._get_supervisor_ref.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("routing_key", [None, "same-agent"])
@pytest.mark.parametrize("vllm", [True, False])
@pytest.mark.parametrize(
    "hint_error", [None, asyncio.TimeoutError(), ConnectionError("unavailable")]
)
async def test_chat_scopes_metadata_and_continues_when_hints_are_unavailable(
    monkeypatch, hint_error, routing_key, vllm
):
    from ...model.llm.xavier.cache_lifecycle import CACHE_SESSION_ARG, CacheSessionTag

    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    supervisor = SimpleNamespace(
        describe_model=AsyncMock(
            return_value={"model_family": "test", "model_engine": "vLLM"}
        ),
        update_cache_session=AsyncMock(return_value=True, side_effect=hint_error),
    )
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    model = SimpleNamespace(
        uid=b"model-rep0",
        is_vllm_backend=AsyncMock(return_value=vllm),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=b"{}"),
    )
    require_model = AsyncMock(return_value=model)
    require_chat_model = AsyncMock(return_value=(model, False, False))

    monkeypatch.setattr(restful_api, "require_model", require_model)
    monkeypatch.setattr(chat_handler, "require_chat_model", require_chat_model)
    request = _Request(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "OK"}],
            "cache_session": {"id": "agent", "revision": 0},
            "routing_key": routing_key,
            CACHE_SESSION_ARG: {"id": "spoofed", "revision": 99},
        }
    )
    request.receive = asyncio.Event().wait
    response = await api.create_chat_completion(request)
    assert response.status_code == 200
    assert response.body == b"{}"
    update = supervisor.update_cache_session.await_args.args[1]
    diagnostics = chat_handler.inference_diagnostics
    if diagnostics.ENABLED:
        assert update["diagnostic_id"] == diagnostics.chat_inference_id(
            model.chat.call_args.kwargs["request_id"]
        )
    else:
        assert "diagnostic_id" not in update
    config = model.chat.call_args.args[1]
    raw = model.chat.call_args.kwargs["raw_params"]
    assert "cache_session" not in config and "cache_session" not in raw
    assert "routing_key" not in config and "routing_key" not in raw
    if routing_key is not None:
        assert require_chat_model.await_args.kwargs["routing_key"] != routing_key
        supervisor.describe_model.assert_awaited_once_with(
            "model", selected_replica_uid="model-rep0"
        )
    else:
        assert require_model.await_args.kwargs == {}
    if hint_error is None:
        assert isinstance(config[CACHE_SESSION_ARG], CacheSessionTag)
        assert config[CACHE_SESSION_ARG].id != "agent"
        assert config[CACHE_SESSION_ARG] == raw[CACHE_SESSION_ARG]
        assert "diagnostic_id" not in config[CACHE_SESSION_ARG].to_dict()
    else:
        assert CACHE_SESSION_ARG not in config and CACHE_SESSION_ARG not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_resume_otel_counts_final_usage_once_without_changing_reply(
    monkeypatch, stream
):
    from ...core import agent_telemetry

    metrics = {}
    monkeypatch.setattr(
        agent_telemetry, "_counter", lambda name: metrics.setdefault(name, Mock())
    )
    monkeypatch.setattr(chat_handler, "is_otel_initialized", lambda: True)
    monkeypatch.setattr(chat_handler.inference_diagnostics, "ENABLED", False)
    monkeypatch.setattr(restful_api, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    api = _new_api()
    update = AsyncMock(return_value="late")
    api._get_supervisor_ref = AsyncMock(
        return_value=SimpleNamespace(
            update_cache_session=update,
            describe_model=AsyncMock(
                return_value={"model_family": "test", "model_engine": "SGLang"}
            ),
        )
    )

    def payload(n):
        return json.dumps(
            {
                "usage": {
                    "prompt_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": n},
                }
            }
        ).encode()

    async def chunks():
        for n in (10, 25, 25):
            yield b"data: " + payload(n) + b"\r\n\r\n"

    model = SimpleNamespace(
        uid=b"model-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        is_transformers_batching_enabled=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=chunks() if stream else payload(25)),
    )
    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=model))
    request = _Request(
        {
            "model": "model",
            "messages": [{"role": "user", "content": "private"}],
            "cache_session": {"id": "private", "revision": 2},
            "stream": stream,
        }
    )
    request.receive = asyncio.Event().wait
    response = await api.create_chat_completion(request)
    if stream:
        received = [item async for item in response.body_iterator]
        assert received[:-1] == [item async for item in chunks()]
    else:
        assert response.body == payload(25)
    internal = update.await_args.args[1]
    assert internal["report_resume"] is True and "diagnostic_id" not in internal
    for key, n in (
        ("resumes", 1),
        ("measured_resumes", 1),
        ("input_tokens", 100),
        ("cached_tokens", 25),
    ):
        metrics[key].add.assert_called_once_with(n, {"window": "late"})


def test_resume_otel_rejects_unknown_usage_and_tolerates_export_errors(monkeypatch):
    from ...core import agent_telemetry

    metrics = {}
    monkeypatch.setattr(
        agent_telemetry, "_counter", lambda name: metrics.setdefault(name, Mock())
    )
    sample = agent_telemetry.CacheResume("within")
    for value in (None, -1, True, 11):
        sample.observe(
            {
                "usage": {
                    "prompt_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": value},
                }
            }
        )
    sample.observe(b'data: {"usage":invalid}')
    sample.finish()
    assert set(metrics) == {"resumes"}
    sample.observe(
        {"usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}}
    )
    sample.finish()
    metrics["cached_tokens"].add.assert_called_once_with(0, {"window": "within"})
    monkeypatch.setattr(agent_telemetry, "_counter", Mock(side_effect=RuntimeError))
    sample = agent_telemetry.CacheResume("late")
    sample.observe(
        {"usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 1}}}
    )
    sample.finish()
