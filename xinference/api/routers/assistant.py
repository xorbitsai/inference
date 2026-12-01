"""The Xinference management connector and its authenticated widget bootstrap."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, urlencode, urlsplit

import httpx
from fastapi import Body, Depends, HTTPException, Request, Response, Security
from jose import jwt

from ..._compat import BaseModel, Field, StrictInt, ValidationError
from ...core.model_recommendation import ModelRecommendationRequest
from ..oauth2.advanced.auth_service import oauth2_scheme
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI

_SESSION_TTL = 900
_SESSION_RENEWAL_GRACE = 3600
_SESSION_LIMIT = 2048
_CONNECTOR_CONTEXT = b"xinference-assistant-mcp-v1"
_PROTOCOL_VERSIONS = {"2025-03-26", "2025-06-18", "2025-11-25"}


class _Arguments(BaseModel):
    class Config:
        extra = "forbid"


class _ModelUID(_Arguments):
    model_uid: str = Field(
        ..., min_length=1, max_length=200, regex=r"^[a-zA-Z0-9_.:-]+$"
    )


class _Launch(_Arguments):
    model_name: str = Field(..., min_length=1, max_length=200)
    model_uid: str | None = Field(None, max_length=200, regex=r"^[a-zA-Z0-9_.:-]+$")
    model_type: Literal["LLM", "embedding", "rerank", "audio"] = "LLM"
    model_engine: str | None = None
    model_format: str | None = None
    model_size_in_billions: StrictInt | str | None = None
    quantization: str | None = None
    n_gpu: StrictInt | Literal["auto", "cpu"] | None = "auto"
    worker_ip: str | None = None
    enable_virtual_env: bool | None = None
    gpu_idx: StrictInt | list[StrictInt] | None = None
    context_length: StrictInt | None = None
    n_parallel: StrictInt | None = None


@dataclass(frozen=True)
class _Tool:
    description: str
    arguments: type[BaseModel]
    method: str
    path: str


_TOOLS = {
    "list_running_models": _Tool(
        "List the models currently running in Xinference. Use for questions "
        "such as 'Which models are running?' No model UID is required. "
        "Report each model's ID and, when available, quote parameter_size "
        "as returned (for example 4B or 0.6B).",
        _Arguments,
        "GET",
        "/v1/models",
    ),
    "get_cluster_devices": _Tool(
        "Get the available accelerator count in this Xinference cluster.",
        _Arguments,
        "GET",
        "/v1/cluster/devices",
    ),
    "recommend_model": _Tool(
        "Get compatible launch settings for a named model and the current cluster.",
        ModelRecommendationRequest,
        "POST",
        "/v1/models/recommend",
    ),
    "launch_model": _Tool(
        "Start a named built-in model. Pass the model name, model type, and the config from recommend_model. "
        "Returns the model UID immediately. Check get_launch_progress before reporting readiness.",
        _Launch,
        "POST",
        "/v1/models?wait_ready=false",
    ),
    "get_launch_progress": _Tool(
        "Get launch progress and status for the exact model UID returned by launch_model.",
        _ModelUID,
        "GET",
        "/v1/models/{model_uid}/progress",
    ),
}


@dataclass(frozen=True)
class _ToolAccess:
    bearer: str
    client: tuple[str, int]
    expires_at: int


@dataclass
class _Session:
    agent_id: int
    user_id: int
    renew_until: int
    access: _ToolAccess | None

    def active_access(self, now: float) -> _ToolAccess | None:
        if self.access is not None and self.access.expires_at <= now:
            self.access = None
        return self.access


def _xagent_url(setting: str) -> str | None:
    value = os.environ.get(setting, "").rstrip("/")
    parsed = urlsplit(value)
    if (
        parsed.scheme in {"http", "https"}
        and parsed.hostname
        and not (parsed.username or parsed.password or parsed.query or parsed.fragment)
    ):
        return value
    return None


async def _request_widget_ticket(xagent_url: str, grant: str) -> str:
    try:
        async with httpx.AsyncClient(
            base_url=xagent_url, timeout=10, trust_env=False
        ) as client:
            response = await client.post(
                "/api/integrations/xinference/widget-ticket", json={"grant": grant}
            )
            response.raise_for_status()
            ticket = response.json().get("ticket")
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise HTTPException(
            502, "Xagent could not issue an assistant embed ticket"
        ) from error
    if not isinstance(ticket, str) or not ticket or len(ticket) > 4096:
        raise HTTPException(502, "Xagent returned an invalid assistant embed ticket")
    return ticket


def _configured_agent_id(binding: str | None) -> int | None:
    value = os.environ.get("XINFERENCE_ASSISTANT_AGENT_ID", "")
    if not value and binding:
        try:
            data = json.loads(Path(binding).read_text())
            if data.get("ready") is False or data.get("failed") is True:
                return None
            value = str(data["agent_id"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
    if re.fullmatch(r"[1-9][0-9]{0,9}", value) and int(value) < 2**31:
        return int(value)
    return None


def _tool_result(data: object, *, error: bool = False) -> dict:
    return {
        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
        "isError": error,
    }


def register_routes(api: RESTfulAPI) -> None:
    auth = api._auth_service
    widget_url = _xagent_url("XINFERENCE_ASSISTANT_XAGENT_URL")
    xagent_url = _xagent_url("XINFERENCE_ASSISTANT_XAGENT_API_URL") or widget_url
    secret = os.environ.get("XINFERENCE_ASSISTANT_SHARED_SECRET", "").encode("utf-8")
    binding = os.environ.get("XINFERENCE_ASSISTANT_BINDING_FILE")
    configured = bool(auth and widget_url and len(secret) >= 32)
    active = configured and bool(binding or _configured_agent_id(None))

    @api._router.get("/v1/assistant", include_in_schema=False)
    async def get_assistant_config() -> JSONResponse:
        enabled = active and _configured_agent_id(binding) is not None
        failed = False
        if binding and not enabled:
            try:
                failed = json.loads(Path(binding).read_text()).get("failed") is True
            except (OSError, ValueError, AttributeError):
                pass
        return JSONResponse(
            {"enabled": enabled, "initializing": active and not (enabled or failed)}
        )

    if not active:
        return

    sessions: dict[str, _Session] = {}
    connector_key = hmac.new(secret, _CONNECTOR_CONTEXT, hashlib.sha256).hexdigest()

    def get_session_claims(bearer: str | None) -> dict[str, Any]:
        claims = auth.verify_access_token(bearer) if bearer else None
        if claims is None or type(claims.get("user_id")) is not int:
            raise HTTPException(401, "Sign in to Xinference to open the assistant")
        return claims

    def client_address(request: Request) -> tuple[str, int]:
        address = request.client
        return (address.host, address.port) if address else ("127.0.0.1", 0)

    @api._router.post(
        "/v1/assistant/session",
        dependencies=[Security(auth, scopes=["models:list"])],
        include_in_schema=False,
    )
    async def create_widget_session(
        request: Request, bearer: str | None = Depends(oauth2_scheme)
    ) -> JSONResponse:
        agent_id = _configured_agent_id(binding)
        if agent_id is None:
            raise HTTPException(503, "The assistant is initializing")
        claims = get_session_claims(bearer)
        assert bearer is not None
        now = int(time.time())
        for session_id, session in list(sessions.items()):
            if session.renew_until <= now:
                del sessions[session_id]
            else:
                session.active_access(now)
        if len(sessions) >= _SESSION_LIMIT:
            raise HTTPException(429, "Too many open assistant sessions")
        session_id = f"widget-session:{secrets.token_urlsafe(32)}"
        expires_at = min(int(claims["exp"]), now + _SESSION_TTL)
        sessions[session_id] = _Session(
            agent_id,
            claims["user_id"],
            expires_at + _SESSION_RENEWAL_GRACE,
            _ToolAccess(bearer, client_address(request), expires_at),
        )
        grant = jwt.encode(
            {
                "sub": session_id,
                "aud": "xagent:xinference-widget",
                "exp": min(expires_at, now + 60),
                "agent_id": agent_id,
                "origin": request.headers.get("origin")
                or request.headers.get("referer", ""),
            },
            secret,
            algorithm="HS256",
        )
        ticket = None
        try:
            assert xagent_url is not None
            ticket = await _request_widget_ticket(xagent_url, grant)
        finally:
            if ticket is None:
                sessions.pop(session_id, None)
        fragment = urlencode({"embed_ticket": ticket})
        return JSONResponse(
            {
                "widget_url": f"{widget_url}/widget/chat/{agent_id}#{fragment}",
                "session_id": session_id,
            },
            headers={"Cache-Control": "no-store"},
        )

    @api._router.post(
        "/v1/assistant/session/renew",
        dependencies=[Security(auth, scopes=["models:list"])],
        include_in_schema=False,
    )
    async def renew_widget_session(
        request: Request,
        session_id: str = Body(
            ..., embed=True, pattern=r"^widget-session:[a-zA-Z0-9_-]{43}$"
        ),
        bearer: str | None = Depends(oauth2_scheme),
    ) -> Response:
        claims = get_session_claims(bearer)
        assert bearer is not None
        session = sessions.get(session_id)
        now = int(time.time())
        if (
            session is None
            or session.renew_until <= now
            or session.user_id != claims["user_id"]
            or session.agent_id != _configured_agent_id(binding)
        ):
            raise HTTPException(404, "Open a fresh assistant session in Xinference.")
        expires_at = min(int(claims["exp"]), now + _SESSION_TTL)
        session.renew_until = expires_at + _SESSION_RENEWAL_GRACE
        session.access = _ToolAccess(bearer, client_address(request), expires_at)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    async def call_tool(request: Request, params: dict) -> dict:
        provided_key = request.headers.get("x-xinference-connector", "")
        session = sessions.get(request.headers.get("x-xinference-session", ""))
        access = (
            session.active_access(time.time())
            if session is not None
            and hmac.compare_digest(
                provided_key.encode("utf-8"), connector_key.encode()
            )
            and session.agent_id == _configured_agent_id(binding)
            else None
        )
        if access is None:
            return _tool_result(
                {
                    "status": 401,
                    "detail": "Open a fresh assistant session in Xinference.",
                },
                error=True,
            )

        name = params.get("name")
        tool = _TOOLS.get(name) if isinstance(name, str) else None
        if tool is None:
            return _tool_result({"status": 404, "detail": "Unknown tool"}, error=True)
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _tool_result(
                {"status": 422, "detail": "Expected an arguments object"}, error=True
            )
        try:
            values = tool.arguments.parse_obj(arguments).dict(exclude_unset=True)
        except ValidationError as exc:
            return _tool_result({"status": 422, "detail": exc.errors()}, error=True)
        path = tool.path
        if name == "get_launch_progress":
            path = path.format(model_uid=quote(values["model_uid"], safe=""))
        if name == "launch_model" and values.get("n_gpu") == "cpu":
            values["n_gpu"] = None
        headers = {"Authorization": f"Bearer {access.bearer}"}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api._app, client=access.client),
            base_url="http://xinference",
            headers=headers,
        ) as client:
            if name == "launch_model":
                model_type = values.get("model_type", "LLM")
                registration = await client.get(f"/v1/model_registrations/{model_type}")
                if registration.is_error:
                    return _tool_result(registration.json(), error=True)
                if not any(
                    item["is_builtin"] and item["model_name"] == values["model_name"]
                    for item in registration.json()
                ):
                    return _tool_result(
                        {
                            "status": 400,
                            "detail": "Select a built-in model from the catalog.",
                        },
                        error=True,
                    )
            response = await client.request(
                tool.method, path, json=values if tool.method == "POST" else None
            )
        if response.is_error:
            return _tool_result(
                {"status": response.status_code, **response.json()}, error=True
            )
        data = response.json()
        if name == "list_running_models":
            fields = ("id", "model_name", "model_type", "model_engine", "quantization")
            models = []
            for model in data["data"]:
                summary = {field: model[field] for field in fields if field in model}
                size = model.get("model_size_in_billions")
                if size is not None:
                    size_label = str(size).replace("_", ".")
                    summary["parameter_size"] = f"{size_label}B"
                models.append(summary)
            return _tool_result({"models": models})
        return _tool_result(data)

    @api._router.post("/v1/assistant/mcp", include_in_schema=False)
    async def assistant_mcp(request: Request) -> Response:
        try:
            message = await request.json()
        except ValueError:
            message = None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid request"},
                },
                status_code=400,
            )
        method = message.get("method")
        if "id" not in message:
            return Response(status_code=202)
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return JSONResponse(
                {**reply, "error": {"code": -32602, "message": "Invalid params"}}
            )
        result: dict[str, Any]
        if method == "initialize":
            requested = params.get("protocolVersion")
            result = {
                "protocolVersion": (
                    requested
                    if isinstance(requested, str) and requested in _PROTOCOL_VERSIONS
                    else "2025-11-25"
                ),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "xinference", "version": "1.0.0"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": name,
                        "description": tool.description,
                        "inputSchema": tool.arguments.schema(),
                    }
                    for name, tool in _TOOLS.items()
                ]
            }
        elif method == "tools/call":
            result = await call_tool(request, params)
        elif method == "ping":
            result = {}
        else:
            return JSONResponse(
                {**reply, "error": {"code": -32601, "message": "Method not found"}}
            )
        return JSONResponse({**reply, "result": result})
