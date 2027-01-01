# CI: linux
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

"""Inference 4xx responses leave one content-free WARNING line."""

import json
import logging
from types import MethodType, SimpleNamespace
from typing import Dict, List, TypedDict
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import APIRouter, FastAPI, HTTPException, Request
from starlette.responses import JSONResponse, Response

from ...core.model import ModelActor
from ...core.rpc_context import RPC_METADATA_KEY
from .. import model_request_logging, restful_api
from ..model_request_logging import schema_error_fields
from ..routers import llm
from .test_llm_request_abort import _new_api
from .test_model_request_logging import _app

# Placed in every request's content.  It must never reach the log.
SENTINEL = "SENTINEL-c0ntent 7f3a9e"
REQUEST_ID = "saas-" + "a" * 64
LOGGER = model_request_logging.logger.name
CHAT = "/v1/chat/completions"


def _messages():
    return [{"role": "user", "content": f"secret prompt {SENTINEL}"}]


def _chat_body(**overrides):
    body = {"model": "m", "request_id": REQUEST_ID, "messages": _messages()}
    body.update(overrides)
    return body


def _api(monkeypatch, *, token_router_runtime=None):
    model = SimpleNamespace(
        uid=b"m-rep0",
        is_vllm_backend=AsyncMock(return_value=False),
        chat=AsyncMock(return_value=b'{"choices": []}'),
        generate=AsyncMock(return_value=b'{"choices": []}'),
    )
    supervisor = SimpleNamespace(
        get_model=AsyncMock(return_value=model),
        describe_model=AsyncMock(return_value={"model_family": "test-family"}),
        resolve_token_router_runtime=AsyncMock(return_value=token_router_runtime),
    )
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    monkeypatch.setattr(
        restful_api,
        "XINFERENCE_TOKEN_ROUTER_ENABLED",
        token_router_runtime is not None,
    )
    return api


async def _post(app, path, content, headers=None):
    if not isinstance(content, (str, bytes)):
        content = json.dumps(content)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        return await client.post(
            path,
            content=content,
            headers={"content-type": "application/json", **(headers or {})},
        )


def _rejections(caplog):
    return [
        record
        for record in caplog.records
        if record.name == LOGGER
        and record.getMessage().startswith("Inference request rejected:")
    ]


def _fields(record):
    message = record.getMessage().split(": ", 1)[1]
    return dict(part.split("=", 1) for part in message.split(" "))


CHAT_CASES = {
    "invalid_json": (
        '{"model": "m", "messages": [{"role": "user", "content": "' + SENTINEL,
        400,
        "JSONDecodeError",
    ),
    "body_not_object": ([SENTINEL], 400, None),
    "schema_validation": (
        _chat_body(messages=SENTINEL, max_tokens=SENTINEL),
        422,
        "ValidationError",
    ),
    "empty_messages": (_chat_body(messages=[]), 400, None),
    "invalid_routing_key": (_chat_body(routing_key=" "), 400, None),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", CHAT_CASES)
async def test_chat_rejection_logs_one_tagged_line(monkeypatch, caplog, reason):
    content, status, cause = CHAT_CASES[reason]
    api = _api(monkeypatch)
    caplog.set_level(logging.DEBUG)

    response = await _post(_app(CHAT, api.create_chat_completion), CHAT, content)

    assert response.status_code == status
    records = _rejections(caplog)
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.WARNING
    fields = _fields(record)
    assert fields["reason"] == reason
    assert fields["status"] == str(status)
    assert fields["endpoint"] == json.dumps(CHAT)
    assert fields.get("cause") == cause
    if isinstance(content, dict):
        assert fields["request_id"] == json.dumps(REQUEST_ID)
        assert fields["model_uid"] == '"m"'
    else:
        # No parsed body: fall back to the HTTP correlation ID.
        assert fields["request_id"] == json.dumps(response.headers["x-request-id"])
    assert SENTINEL not in caplog.text


@pytest.mark.asyncio
async def test_schema_rejection_logs_only_location_and_type(monkeypatch, caplog):
    api = _api(monkeypatch)
    caplog.set_level(logging.DEBUG)
    body = _chat_body(messages=SENTINEL, max_tokens=SENTINEL)

    response = await _post(_app(CHAT, api.create_chat_completion), CHAT, body)

    # The response body still carries the full validation detail.
    assert response.status_code == 422
    assert {tuple(error["loc"]) for error in response.json()["detail"]} >= {
        ("messages",),
        ("max_tokens",),
    }
    fields = _fields(_rejections(caplog)[0])
    errors = fields["schema_errors"].split(",")
    # Error types differ between pydantic v1 and v2; both are identifiers.
    assert {error.split(":")[0] for error in errors} >= {"messages", "max_tokens"}
    assert all(not error.endswith(":*") for error in errors)
    for forbidden in ("input", "msg", "ctx", "detail", SENTINEL):
        assert forbidden not in caplog.text


@pytest.mark.asyncio
async def test_chat_template_kwargs_rejection_is_tagged(monkeypatch, caplog):
    api = _api(monkeypatch, token_router_runtime={"available": True})
    api._proxy_token_router_chat_completion = AsyncMock()
    caplog.set_level(logging.DEBUG)
    body = _chat_body(chat_template_kwargs=f"not json {SENTINEL}")

    response = await _post(_app(CHAT, api.create_chat_completion), CHAT, body)

    assert response.status_code == 400
    api._proxy_token_router_chat_completion.assert_not_awaited()
    records = _rejections(caplog)
    assert len(records) == 1
    fields = _fields(records[0])
    assert fields["reason"] == "chat_template_kwargs"
    assert fields["cause"] == "JSONDecodeError"
    api._get_supervisor_ref.assert_not_awaited()
    assert SENTINEL not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [CHAT, "/v1/completions"])
async def test_duplex_only_model_rejected_before_dispatch(
    monkeypatch, caplog, stream, path
):
    api = _api(monkeypatch)
    supervisor = await api._get_supervisor_ref()
    model = supervisor.get_model.return_value
    supervisor.describe_model.return_value = {
        "model_ability": ["full_duplex", "vision"]
    }
    if path == CHAT:
        handler, body = api.create_chat_completion, _chat_body(stream=stream)
    else:
        handler, body = api.create_completion, {
            "model": "m",
            "prompt": SENTINEL,
            "stream": stream,
        }
    response = await _post(_app(path, handler), path, body)
    assert response.status_code == 400
    assert "/realtime" in response.json()["detail"]
    assert [_fields(record)["reason"] for record in _rejections(caplog)] == [
        "full_duplex_only"
    ]
    model.chat.assert_not_awaited()
    model.generate.assert_not_awaited()
    api._report_error_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_value_error_detail_is_not_logged_by_the_rejection_line(
    monkeypatch, caplog
):
    api = _api(monkeypatch)
    supervisor = await api._get_supervisor_ref()
    supervisor.describe_model.side_effect = ValueError(f"bad model {SENTINEL}")
    caplog.set_level(logging.DEBUG)

    response = await _post(_app(CHAT, api.create_chat_completion), CHAT, _chat_body())

    assert response.status_code == 400
    record = _rejections(caplog)[0]
    fields = _fields(record)
    assert fields["reason"] == "describe_model"
    assert fields["cause"] == "ValueError"
    assert SENTINEL not in record.getMessage()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,reason",
    [
        ('{"model": "m", "prompt": "' + SENTINEL, "invalid_json"),
        (
            {"model": "m", "prompt": SENTINEL, "max_tokens": SENTINEL},
            "schema_validation",
        ),
    ],
)
async def test_completion_rejection_is_tagged(monkeypatch, caplog, content, reason):
    api = _api(monkeypatch)
    caplog.set_level(logging.DEBUG)
    path = "/v1/completions"

    response = await _post(_app(path, api.create_completion), path, content)

    assert response.status_code in (400, 422)
    records = _rejections(caplog)
    assert len(records) == 1
    assert _fields(records[0])["reason"] == reason
    assert SENTINEL not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,reason",
    [
        pytest.param('{"option": "' + SENTINEL, "invalid_json", id="malformed-json"),
        pytest.param(b'"\xff"', "invalid_json", id="invalid-utf8"),
        pytest.param([SENTINEL], "body_not_object", id="array"),
    ],
)
async def test_flexible_infer_rejects_invalid_body_before_lookup(
    caplog, content, reason
):
    def echo(*args, **kwargs):
        return {"args": list(args), "options": kwargs}

    model_uid = "flexible-body-test"
    backend = SimpleNamespace(
        model_uid=model_uid,
        model_family=SimpleNamespace(to_description=lambda: {"model_type": "flexible"}),
        infer=Mock(side_effect=echo),
    )
    actor = ModelActor("test:123", "test:456", backend, f"{model_uid}-0")  # type: ignore[arg-type]
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    model = SimpleNamespace(uid=b"flexible-body-test-0", infer=actor.infer)
    supervisor = SimpleNamespace(get_model=AsyncMock(return_value=model))
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._auth_service = api._advanced_auth_service = None
    api._router = APIRouter(route_class=model_request_logging.ModelRequestLoggingRoute)
    llm.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)
    path = "/v1/flexible/infers"

    options = {
        "engine_options": {"labels": ["positive"], "threshold": 0},
        "batch": False,
    }
    for args in ([], ["sample", 2]):
        valid = await _post(app, path, {"model": model_uid, "args": args, **options})
        assert valid.status_code == 200, valid.text
        assert valid.json() == {"args": args, "options": options}

    api._check_model_access.reset_mock()
    api._get_supervisor_ref.reset_mock()
    supervisor.get_model.reset_mock()
    backend.infer.reset_mock()
    caplog.set_level(logging.WARNING, logger=LOGGER)

    response = await _post(app, path, content)

    assert response.status_code == 400, response.text
    details = {
        "invalid_json": "Request body must be valid JSON",
        "body_not_object": "Request body must be a JSON object",
    }
    assert response.json() == {"detail": details[reason]}
    api._check_model_access.assert_not_called()
    api._get_supervisor_ref.assert_not_awaited()
    supervisor.get_model.assert_not_awaited()
    backend.infer.assert_not_called()
    api._report_error_event.assert_not_awaited()
    [record] = _rejections(caplog)
    assert _fields(record)["reason"] == reason
    assert SENTINEL not in record.getMessage()


@pytest.mark.asyncio
@pytest.mark.parametrize("args", ["omitted", None])
async def test_flexible_infer_accepts_keyword_only_body(args):
    def echo(*args, **kwargs):
        return {"args": list(args), "options": kwargs}

    model_uid = "flexible-kwargs-test"
    backend = SimpleNamespace(
        model_uid=model_uid,
        model_family=SimpleNamespace(to_description=lambda: {"model_type": "flexible"}),
        infer=Mock(side_effect=echo),
    )
    actor = ModelActor("test:123", "test:456", backend, f"{model_uid}-0")  # type: ignore[arg-type]
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    model = SimpleNamespace(
        uid=b"flexible-kwargs-test-0", infer=AsyncMock(wraps=actor.infer)
    )
    supervisor = SimpleNamespace(get_model=AsyncMock(return_value=model))
    api = _new_api()
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    api._auth_service = api._advanced_auth_service = None
    api._router = APIRouter(route_class=model_request_logging.ModelRequestLoggingRoute)
    llm.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)

    body = {
        "model": model_uid,
        "source": "image-data",
        "inference_execution_handle": "fake-handle",
        "_priority_request_id": "fake-priority-id",
        "_request_priority": 7,
        "_embedding_admitted": True,
        "_minimum_context_window": 2048,
    }
    if args != "omitted":
        body["args"] = args
    response = await _post(app, "/v1/flexible/infers", body)

    model.infer.assert_awaited_once()
    positional_args, call_kwargs = model.infer.await_args
    assert positional_args == ()
    assert set(call_kwargs) == {"source", RPC_METADATA_KEY}
    assert call_kwargs["source"] == "image-data"
    assert response.status_code == 200, response.text
    assert response.json() == {"args": [], "options": {"source": "image-data"}}


@pytest.mark.asyncio
async def test_returned_responses_rejection_is_tagged(monkeypatch, caplog):
    api = _api(monkeypatch)
    caplog.set_level(logging.DEBUG)
    path = "/v1/responses"

    response = await _post(
        _app(path, api.create_response), path, '{"input": "' + SENTINEL
    )

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Request body must be valid JSON"
    records = _rejections(caplog)
    assert len(records) == 1
    fields = _fields(records[0])
    assert fields["reason"] == "invalid_json"
    assert "exception" not in fields
    assert SENTINEL not in caplog.text


@pytest.mark.asyncio
async def test_untagged_http_exception_is_still_logged(caplog):
    async def endpoint(request: Request):
        raise HTTPException(status_code=400, detail=SENTINEL)

    caplog.set_level(logging.DEBUG)
    response = await _post(_app(CHAT, endpoint), CHAT, "{}")

    assert response.status_code == 400
    assert response.json() == {"detail": SENTINEL}
    fields = _fields(_rejections(caplog)[0])
    assert fields["reason"] == "untagged"
    assert fields["exception"] == "HTTPException"
    assert SENTINEL not in caplog.text


@pytest.mark.asyncio
async def test_route_parameter_validation_is_logged_as_422(caplog):
    async def endpoint(request: Request, limit: int):
        return Response()

    caplog.set_level(logging.DEBUG)
    response = await _post(_app(CHAT, endpoint), CHAT + f"?limit={SENTINEL}", "{}")

    assert response.status_code == 422
    fields = _fields(_rejections(caplog)[0])
    assert fields["status"] == "422"
    assert fields["reason"] == "request_validation"
    assert fields["schema_errors"] == "query.limit:int_parsing"
    assert SENTINEL not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 499, 500, 503])
async def test_non_rejections_are_not_logged(caplog, status):
    async def endpoint(request: Request):
        if status >= 500:
            raise HTTPException(status_code=status, detail="x")
        return JSONResponse({}, status_code=status)

    caplog.set_level(logging.DEBUG)
    response = await _post(_app(CHAT, endpoint), CHAT, "{}")

    assert response.status_code == status
    assert _rejections(caplog) == []


@pytest.mark.asyncio
async def test_untrusted_identifiers_are_quoted(caplog):
    async def endpoint(request: Request):
        model_request_logging.note_inference_request_identity(
            request, {"model": 'm" reason=forged', "request_id": "id x=1"}
        )
        raise HTTPException(status_code=400)

    caplog.set_level(logging.DEBUG)
    await _post(_app(CHAT, endpoint), CHAT, "{}")

    message = _rejections(caplog)[0].getMessage()
    assert 'model_uid="m\\" reason=forged"' in message
    assert 'request_id="id x=1"' in message
    assert message.count(" reason=") == 2  # the forged one stays inside quotes
    assert message.endswith("exception=HTTPException")


class _Message(TypedDict):
    content: str


class _Body(TypedDict):
    metadata: Dict[str, List[str]]
    messages: List[_Message]
    max_tokens: int
    tools: List[str]


def test_schema_error_fields_drop_content_and_mask_untrusted_keys():
    errors = [
        {
            "loc": ("metadata", f"key {SENTINEL}", 0),
            "type": "string_type",
            "msg": SENTINEL,
            "input": SENTINEL,
            "ctx": {"error": SENTINEL},
        },
        # A map key that is also a field name elsewhere in the schema.
        {"loc": ("metadata", "max_tokens", 0), "type": "string_type"},
        {"loc": ("messages", 0, "content"), "type": SENTINEL},
        {"loc": ("messages", 0, "max_tokens"), "type": "extra_forbidden"},
        {"loc": ["max_tokens"], "type": "type_error.integer"},
        {"loc": ("tools\n", 1), "type": "missing\n"},
        {"loc": None},
        "not a dict",
    ]

    fields = schema_error_fields(errors, _Body)

    assert fields == [
        "metadata.*.0:string_type",
        "metadata.*.0:string_type",
        "messages.0.content:*",
        "messages.0.*:extra_forbidden",
        "max_tokens:type_error.integer",
        "*.1:*",
        "*:*",
    ]


def test_schema_locations_are_read_at_their_own_position():
    errors = [
        {"loc": loc, "type": "t"}
        for loc in [
            ("logit_bias", "user"),
            ("logit_bias", "model"),
            ("model",),
            ("tools", 1, "function", "name"),
            ("tools", 1, "function", "parameters", "user"),
            ("tool_choice", "function", "name"),
            ("tool_choice", "function", "user"),
        ]
    ]

    assert schema_error_fields(errors, restful_api.CreateChatCompletion) == [
        "logit_bias.*:t",
        "logit_bias.*:t",
        "model:t",
        "tools.1.function.name:t",
        "tools.1.function.parameters.*:t",
        "tool_choice.function.name:t",
        "tool_choice.function.*:t",
    ]


def test_unwalkable_schema_masks_the_whole_location(monkeypatch):
    def broken(*args):
        raise RuntimeError("unexpected annotation")

    monkeypatch.setattr(model_request_logging, "_flatten_annotation", broken)

    assert schema_error_fields(
        [{"loc": ("max_tokens",), "type": "int_type"}], _Body
    ) == ["*:int_type"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,handler,body",
    [
        (CHAT, "create_chat_completion", _chat_body()),
        (
            "/v1/completions",
            "create_completion",
            {"model": "m", "request_id": REQUEST_ID, "prompt": SENTINEL},
        ),
    ],
)
@pytest.mark.parametrize(
    "key",
    # An identifier-shaped key, and keys that collide with top-level fields.
    ["SamplePrivateLabel", "user", "model"],
)
async def test_identifier_shaped_dict_keys_are_masked(
    monkeypatch, caplog, path, handler, body, key
):
    api = _api(monkeypatch)
    caplog.set_level(logging.DEBUG)
    body = dict(body, logit_bias={key: "not-an-int"})

    response = await _post(_app(path, getattr(api, handler)), path, body)

    # The response keeps pydantic's original location.
    assert response.status_code == 422
    assert ["logit_bias", key] in [error["loc"] for error in response.json()["detail"]]
    record = _rejections(caplog)[0]
    errors = _fields(record)["schema_errors"].split(",")
    assert any(error.startswith("logit_bias.*:") for error in errors)
    assert f"logit_bias.{key}" not in caplog.text
    assert "SamplePrivateLabel" not in caplog.text


@pytest.mark.asyncio
async def test_model_access_denial_bounds_the_logged_model_id(monkeypatch, caplog):
    api = _api(monkeypatch)
    api._advanced_auth_service = SimpleNamespace(
        validate_model_access=lambda *args: False
    )
    api._check_model_access = MethodType(
        restful_api.RESTfulAPI._check_model_access, api
    )
    long_model = "m" * 300 + "TAIL"
    caplog.set_level(logging.DEBUG)

    response = await _post(
        _app(CHAT, api.create_chat_completion),
        CHAT,
        _chat_body(model=long_model),
        headers={"authorization": "Bearer test-key"},
    )

    assert response.status_code == 403
    records = _rejections(caplog)
    assert len(records) == 1
    fields = _fields(records[0])
    assert fields["reason"] == "model_access_denied"
    assert fields["model_uid"] == '""'
    assert fields["request_id"] == json.dumps(REQUEST_ID)
    assert "TAIL" not in records[0].getMessage()


@pytest.mark.parametrize(
    "error, reason, detail",
    [
        (
            ValueError("x: This vLLM V1 version does not support cache_salt"),
            "cache_salt_unsupported",
            "The model backend does not support cache_salt for this request.",
        ),
        (
            restful_api.InvalidModelRequestError("bad sampling value"),
            "invalid_model_request",
            "bad sampling value",
        ),
    ],
)
def test_model_request_errors_carry_their_own_reason(error, reason, detail):
    with pytest.raises(model_request_logging.InferenceRequestRejected) as raised:
        restful_api.RESTfulAPI.handle_request_limit_error(error)

    assert raised.value.status_code == 400
    assert raised.value.detail == detail
    assert raised.value.reason == reason
