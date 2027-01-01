"""The Xinference management connector and its authenticated widget bootstrap."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, urlencode, urlsplit

import httpx
from click import ClickException
from fastapi import Body, Depends, HTTPException, Request, Response, Security
from filelock import AsyncFileLock
from jose import jwt

from ..._compat import BaseModel, Field, StrictBool, StrictInt, ValidationError
from ...constants import XINFERENCE_SYSTEM_SETTINGS_PATH
from ...core.assistant_settings import (
    ASSISTANT_INFERENCE_PATH,
    ASSISTANT_MIN_CONTEXT,
    ASSISTANT_RELAUNCH_MODEL,
    assistant_context_issue,
    assistant_enabled,
    assistant_preferences,
    update_assistant_preferences,
)
from ...core.exceptions import ModelNotReadyError
from ...core.launch_history_store import AssistantAutostartConflict
from ...core.lifecycle import finish_before_cancelling
from ...core.model_recommendation import ModelRecommendationRequest
from ...core.utils import is_valid_model_uid
from ..oauth2.advanced.auth_service import oauth2_scheme
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI

_SESSION_TTL = 900
_SESSION_RENEWAL_GRACE = 3600
_SESSION_LIMIT = 2048
_SETUP_MODEL_UID = "xinference-assistant-default"
_CONNECTOR_CONTEXT = b"xinference-assistant-mcp-v1"
_PROTOCOL_VERSIONS = {"2025-03-26", "2025-06-18", "2025-11-25"}


class _Arguments(BaseModel):
    class Config:
        extra = "forbid"


class _ModelUID(_Arguments):
    model_uid: str = Field(
        ..., min_length=1, max_length=200, regex=r"^[a-zA-Z0-9_.:-]+$"
    )


class _AssistantSettingsPatch(_Arguments):
    enabled: StrictBool | None = None
    reuse_model_uid: str | None = Field(None, min_length=1, max_length=100)


class _AssistantSetup(_ModelUID):
    xagent_url: str = Field(..., min_length=1, max_length=2048)
    widget_url: str | None = Field(None, max_length=2048)
    xinference_url: str = Field(..., min_length=1, max_length=2048)
    username: str = Field(..., min_length=1, max_length=320)
    password: str = Field(..., min_length=1, max_length=4096)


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


def _service_url(value: object) -> str | None:
    if not isinstance(value, str) or any(c.isspace() or c == "\\" for c in value):
        return None
    value = value.rstrip("/")
    try:
        parsed = urlsplit(value)
        parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme in {"http", "https"}
        and parsed.hostname
        and parsed.username is None
        and parsed.password is None
        and not (parsed.query or parsed.fragment)
    ):
        return value
    return None


async def _request_widget_ticket(
    xagent_url: str, grant: str, *, agent_id: int | None = None
) -> str:
    payload: dict[str, Any] = {"grant": grant}
    if agent_id is not None:
        payload["agent_id"] = agent_id
    try:
        async with httpx.AsyncClient(
            base_url=xagent_url, timeout=10, trust_env=False
        ) as client:
            response = await client.post(
                "/api/integrations/xinference/widget-ticket", json=payload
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


def _widget_grant(
    agent_id: int, session_id: str, expires_at: int, origin: str, secret: bytes
) -> str:
    return jwt.encode(
        {
            "sub": session_id,
            "aud": "xagent:xinference-widget",
            "exp": expires_at,
            "agent_id": agent_id,
            "origin": origin,
        },
        secret,
        algorithm="HS256",
    )


def _configured_agent_id(binding: str | None) -> int | None:
    value = os.environ.get("XINFERENCE_ASSISTANT_AGENT_ID", "")
    if not value and binding:
        data = _read_binding(binding)
        if data.get("ready") is False or data.get("failed") is True:
            return None
        value = str(data.get("agent_id", ""))
    if re.fullmatch(r"[1-9][0-9]{0,9}", value) and int(value) < 2**31:
        return int(value)
    return None


def _read_binding(binding: str | None) -> dict:
    if binding:
        try:
            data = json.loads(Path(binding).read_text())
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def _bound_model_uid(binding: str | None) -> str | None:
    model_uid = _read_binding(binding).get("model_uid")
    return (
        model_uid
        if isinstance(model_uid, str) and is_valid_model_uid(model_uid)
        else None
    )


async def _probe_xagent(xagent_url: str, *, manual: bool = False) -> bool:
    try:
        async with httpx.AsyncClient(
            base_url=xagent_url, timeout=3, trust_env=False
        ) as client:
            path = "/api/auth/setup-status" if manual else "/ready"
            return (await client.get(path)).is_success
    except httpx.HTTPError:
        return False


def _tool_result(data: object, *, error: bool = False) -> dict:
    return {
        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
        "isError": error,
    }


def register_routes(api: RESTfulAPI) -> None:
    auth = api._auth_service
    env_widget_url = _service_url(os.getenv("XINFERENCE_ASSISTANT_XAGENT_URL"))
    env_xagent_url = (
        _service_url(os.getenv("XINFERENCE_ASSISTANT_XAGENT_API_URL")) or env_widget_url
    )
    env_secret = os.environ.get("XINFERENCE_ASSISTANT_SHARED_SECRET", "").encode(
        "utf-8"
    )
    env_binding = os.getenv("XINFERENCE_ASSISTANT_BINDING_FILE")
    env_active = bool(
        auth
        and env_widget_url
        and len(env_secret) >= 32
        and (env_binding or _configured_agent_id(None))
    )
    manual_allowed = bool(
        auth
        and not (
            env_binding or env_xagent_url or env_secret or _configured_agent_id(None)
        )
    )
    settings_path = Path(XINFERENCE_SYSTEM_SETTINGS_PATH)
    assistant_home = settings_path.parent / "assistant"
    web_binding = assistant_home / "widget" / "binding.json"
    binding = str(web_binding) if manual_allowed else env_binding
    sessions: dict[str, _Session] = {}

    def connection() -> tuple[str, str, bytes] | None:
        if env_active:
            assert env_xagent_url is not None and env_widget_url is not None
            return env_xagent_url, env_widget_url, env_secret
        if manual_allowed:
            data = _read_binding(binding)
            xagent_url = _service_url(data.get("xagent_url"))
            widget_url = _service_url(data.get("widget_url"))
            secret = data.get("shared_secret")
            if (
                xagent_url
                and widget_url
                and isinstance(secret, str)
                and len(secret) >= 32
            ):
                return xagent_url, widget_url, secret.encode("utf-8")
        return None

    def selected_model(data: dict) -> str | None:
        if manual_allowed:
            return data.get("manual_model_uid")
        return assistant_preferences(settings_path).get("reuse_model_uid")

    def model_selection_lock() -> AsyncFileLock:
        path = settings_path.resolve()
        return AsyncFileLock(
            path.with_name(path.name + ".assistant-selection.lock"),
            preserve_lock_file=True,
        )

    async def managed_model_settings() -> dict[str, Any]:
        model_uid = _bound_model_uid(binding)
        if not model_uid:
            return {"status": "unmanaged"}
        supervisor = await api._get_supervisor_ref()
        return {
            "model_uid": model_uid,
            **await supervisor.get_assistant_model_settings(model_uid),
        }

    async def reusable_models() -> dict[str, dict[str, Any]]:
        dedicated_uid = "" if manual_allowed else _bound_model_uid(binding)
        if dedicated_uid is None:
            return {}
        supervisor = await api._get_supervisor_ref()
        return await supervisor.list_assistant_reusable_models(dedicated_uid)

    async def runtime_context_issue(
        model_uid: str, minimum: int | None
    ) -> str | dict | None:
        supervisor = await api._get_supervisor_ref()
        try:
            runtime = await supervisor.get_model_runtime_info(
                model_uid, require_assistant_admission=True
            )
        except (ValueError, ModelNotReadyError):
            runtime = {}
        if runtime.get("assistant_admission_unsupported"):
            return ASSISTANT_RELAUNCH_MODEL
        if minimum is not None:
            return assistant_context_issue(
                runtime.get("runtime_context_length"), minimum
            )
        return None

    async def default_model_issue(configured_model: dict) -> str | dict | None:
        setup_id = configured_model.get("model_setup_id")
        uid = configured_model.get("model_uid")
        if setup_id and uid:
            supervisor = await api._get_supervisor_ref()
            try:
                progress = await supervisor.get_launch_builtin_model_progress_details(
                    uid, setup_id
                )
            except AssistantAutostartConflict:
                return "The running model does not belong to this assistant setup."
            if progress.get("assistant_setup_verified") is not True:
                return "The dedicated assistant model is not ready."
        verify_context = configured_model.get("verify_default_context")
        if uid and (setup_id or verify_context):
            minimum = (
                configured_model.get("context_window", ASSISTANT_MIN_CONTEXT)
                if verify_context
                else None
            )
            return await runtime_context_issue(uid, minimum)
        return None

    @api._router.get("/v1/assistant", include_in_schema=False)
    async def get_assistant_config() -> JSONResponse:
        active = connection() is not None
        provisioned = active and _configured_agent_id(binding) is not None
        binding_data = _read_binding(binding)
        if (
            active
            and binding_data.get("model_alias")
            and binding_data.get("ready") is False
        ):
            # Setup has closed selection admission. Read only after any
            # earlier selection has finished committing its preferences.
            async with model_selection_lock():
                preferences = assistant_preferences(settings_path)
        else:
            preferences = assistant_preferences(settings_path)
        reuse = (
            active
            and _bound_model_uid(binding) is not None
            and bool(preferences.get("reuse_model_uid"))
        )
        if active and not assistant_enabled(settings_path):
            return JSONResponse(
                {
                    "enabled": False,
                    "initializing": False,
                    "configured": provisioned,
                    **({"reuses_model": True} if reuse else {}),
                }
            )
        failed = _read_binding(binding).get("failed") is True
        return JSONResponse(
            {
                "enabled": provisioned,
                "initializing": active and not (provisioned or failed),
                **({"reuses_model": True} if reuse else {}),
            }
        )

    if auth:

        @api._router.get(
            "/v1/assistant/settings",
            dependencies=[Security(auth, scopes=["admin"])],
        )
        async def get_assistant_settings() -> JSONResponse:
            deployment = connection()
            active = deployment is not None
            binding_data = _read_binding(binding)
            default_model = (
                await managed_model_settings() if active else {"status": "unmanaged"}
            )
            model = default_model
            reuse_model_uid = selected_model(binding_data) if active else None
            candidates = await reusable_models() if active or manual_allowed else {}
            if reuse_model_uid:
                reused = candidates.get(reuse_model_uid)
                context_window = _read_binding(binding).get(
                    "context_window", ASSISTANT_MIN_CONTEXT
                )
                usable = reused and not await runtime_context_issue(
                    reuse_model_uid, context_window
                )
                model = {
                    **(reused or {"model_uid": reuse_model_uid}),
                    "status": "ready" if usable else "unavailable",
                }
            elif model.get("status") == "ready":
                issue = await default_model_issue(_read_binding(binding))
                if issue:
                    model = {
                        **model,
                        "status": "unavailable",
                        "detail": (
                            issue
                            if isinstance(issue, str)
                            else "The dedicated model cannot serve the configured context window."
                        ),
                    }
            if deployment is None:
                xagent_status = "not_configured"
            elif binding_data.get("failed") is True:
                xagent_status = "setup_failed"
            elif not await _probe_xagent(deployment[0], manual=manual_allowed):
                xagent_status = "unreachable"
            else:
                xagent_status = "ready" if _configured_agent_id(binding) else "starting"
            has_agent = _configured_agent_id(binding) is not None
            can_setup = manual_allowed and not has_agent
            can_reload_default = False
            if (
                manual_allowed
                and active
                and has_agent
                and binding_data.get("ready") is not False
                and reuse_model_uid == _SETUP_MODEL_UID
                and reuse_model_uid not in candidates
            ):
                supervisor = await api._get_supervisor_ref()
                can_reload_default = await supervisor.can_launch_model_uid(
                    _SETUP_MODEL_UID
                )
            setup_model_launch = None
            if (can_setup and not candidates) or can_reload_default:
                from ...deploy.assistant_stack import AssistantSettings

                # The Web UI starts an ordinary reusable instance. Keep its UID
                # distinct from the model managed by the assistant launcher.
                setup_model_launch = {
                    **AssistantSettings().launch(),
                    "model_uid": _SETUP_MODEL_UID,
                }
            return JSONResponse(
                {
                    "configured": active and not can_setup,
                    "enabled": active
                    and not can_setup
                    and assistant_enabled(settings_path),
                    **(
                        {
                            "manual": True,
                            "can_setup": can_setup,
                        }
                        if manual_allowed
                        else {}
                    ),
                    "default_model": default_model,
                    **(
                        {"setup_model_launch": setup_model_launch}
                        if setup_model_launch is not None
                        else {}
                    ),
                    "model": model,
                    "reuse_model_uid": reuse_model_uid,
                    "reusable_models": list(candidates.values()),
                    "can_select_model": active
                    and has_agent
                    and binding_data.get("ready") is not False
                    and binding_data.get("model_alias") is not None
                    and (
                        manual_allowed
                        or (
                            _bound_model_uid(binding) is not None
                            and binding_data.get("model_setup_id") is not None
                        )
                    ),
                    "xagent_status": xagent_status,
                },
                headers={"Cache-Control": "no-store"},
            )

        @api._router.put("/v1/assistant/settings")
        async def update_assistant_settings(
            payload: dict = Body(...), _=Security(auth, scopes=["admin"])
        ) -> JSONResponse:
            try:
                settings = _AssistantSettingsPatch.parse_obj(payload)
            except ValidationError as error:
                raise HTTPException(422, error.errors()) from error
            if connection() is None or (
                manual_allowed and _configured_agent_id(binding) is None
            ):
                raise HTTPException(
                    409, "Configure the Xinference Assistant deployment first."
                )
            if "reuse_model_uid" in settings.__fields_set__:
                async with model_selection_lock():
                    await apply_model_selection(settings.reuse_model_uid)
            if settings.enabled is not None:
                await asyncio.to_thread(
                    update_assistant_preferences,
                    settings_path,
                    enabled=settings.enabled,
                )
                if not settings.enabled:
                    sessions.clear()
            return await get_assistant_settings()

        @api._router.post(
            "/v1/assistant/setup",
            dependencies=[Security(auth, scopes=["admin"])],
        )
        async def setup_assistant(
            request: Request, payload: dict = Body(...)
        ) -> JSONResponse:
            from ...deploy.assistant_stack import (
                _update_binding,
                prepare_manual_assistant,
            )

            try:
                settings = _AssistantSetup.parse_obj(payload)
            except ValidationError as error:
                raise HTTPException(
                    422, "Invalid assistant setup parameters."
                ) from error
            xagent_url = _service_url(settings.xagent_url)
            widget_url = _service_url(settings.widget_url or settings.xagent_url)
            xinference_url = _service_url(settings.xinference_url)
            if not xagent_url or not widget_url or not xinference_url:
                raise HTTPException(422, "Enter valid HTTP(S) service URLs.")

            async def provision(
                xagent_url: str, widget_url: str, xinference_url: str
            ) -> None:
                async with model_selection_lock():
                    if not manual_allowed or _configured_agent_id(binding) is not None:
                        raise HTTPException(
                            409, "The assistant deployment is already configured."
                        )
                    if settings.model_uid not in await reusable_models():
                        raise HTTPException(
                            409, "Select a running language model with tool calling."
                        )
                    supervisor = await api._get_supervisor_ref()
                    try:
                        runtime = await supervisor.get_model_runtime_info(
                            settings.model_uid, require_assistant_admission=True
                        )
                    except (ValueError, ModelNotReadyError) as error:
                        raise HTTPException(
                            409, "The selected model is no longer ready."
                        ) from error
                    if runtime.get("assistant_admission_unsupported"):
                        raise HTTPException(409, ASSISTANT_RELAUNCH_MODEL)
                    context_window = runtime.get("runtime_context_length")
                    issue = assistant_context_issue(
                        context_window, ASSISTANT_MIN_CONTEXT
                    )
                    if issue:
                        raise HTTPException(409, issue)
                    try:
                        agent_id, shared_secret = await asyncio.to_thread(
                            prepare_manual_assistant,
                            web_binding,
                            assistant_home / "web-setup.json",
                            xagent_url=xagent_url,
                            widget_url=widget_url,
                            xinference_url=xinference_url,
                            credentials={
                                "username": settings.username,
                                "password": settings.password,
                            },
                            model_uid=settings.model_uid,
                            context_window=context_window,
                        )
                        grant = _widget_grant(
                            agent_id,
                            f"widget-session:{secrets.token_urlsafe(32)}",
                            int(time.time()) + 60,
                            request.headers.get("origin")
                            or str(request.base_url).rstrip("/"),
                            shared_secret.encode("utf-8"),
                        )
                        await _request_widget_ticket(
                            xagent_url, grant, agent_id=agent_id
                        )
                    except (
                        ClickException,
                        httpx.HTTPError,
                        HTTPException,
                        OSError,
                        ValueError,
                        KeyError,
                        StopIteration,
                    ) as error:
                        if _read_binding(binding):
                            _update_binding(web_binding, ready=False, failed=True)
                        detail = (
                            error.format_message()
                            if isinstance(error, ClickException)
                            else "Assistant setup failed. Check Xagent connectivity and its Widget binding settings."
                        )
                        raise HTTPException(502, detail) from error
                    await asyncio.to_thread(
                        update_assistant_preferences, settings_path, enabled=True
                    )
                    _update_binding(web_binding, ready=True, failed=False)

            await finish_before_cancelling(
                provision(xagent_url, widget_url, xinference_url)
            )
            return await get_assistant_settings()

        async def apply_model_selection(reuse_uid: str | None) -> None:
            configured_model = _read_binding(binding)
            if manual_allowed:
                from ...deploy.assistant_stack import _update_binding

                if not reuse_uid or reuse_uid not in await reusable_models():
                    raise HTTPException(
                        409, "Select a running language model with tool calling."
                    )
                issue = await runtime_context_issue(
                    reuse_uid, configured_model["context_window"]
                )
                if issue:
                    raise HTTPException(409, issue)
                _update_binding(web_binding, manual_model_uid=reuse_uid)
                return
            dedicated_uid = _bound_model_uid(binding)
            setup_id = configured_model.get("model_setup_id")
            if (
                configured_model.get("ready") is False
                and configured_model.get("failed") is not True
            ):
                raise HTTPException(
                    409, "Assistant setup is in progress. Try again after it finishes."
                )
            if (
                not dedicated_uid
                or not configured_model.get("model_alias")
                or configured_model.get("ready") is False
                or _configured_agent_id(binding) is None
                or (reuse_uid and not setup_id)
            ):
                raise HTTPException(
                    409, "Run assistant setup to configure its model endpoint."
                )
            supervisor = await api._get_supervisor_ref()
            if reuse_uid:
                if reuse_uid not in await reusable_models():
                    raise HTTPException(
                        409, "Select a running language model with tool calling."
                    )
                minimum = configured_model.get("context_window", ASSISTANT_MIN_CONTEXT)
                issue = await runtime_context_issue(reuse_uid, minimum)
                if issue:
                    raise HTTPException(409, issue)

            try:
                await finish_before_cancelling(
                    supervisor.reconcile_assistant_default(
                        dedicated_uid, reuse_uid, setup_id
                    )
                )
            except ValueError as error:
                raise HTTPException(409, str(error)) from error

    if not auth:
        return

    @api._router.get(
        ASSISTANT_INFERENCE_PATH + "/v1/cluster/auth", include_in_schema=False
    )
    async def assistant_model_auth() -> JSONResponse:
        return JSONResponse({"auth": True})

    def assistant_model_binding(request: Request) -> dict[str, Any]:
        if connection() is None:
            raise HTTPException(404, "The assistant is not configured.")
        configured_model = _read_binding(binding)
        key_hash = configured_model.get("inference_key_hash")
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        if (
            not isinstance(key_hash, str)
            or scheme.lower() != "bearer"
            or not key
            or not hmac.compare_digest(
                key_hash, hashlib.sha256(key.encode()).hexdigest()
            )
        ):
            raise HTTPException(401, "Invalid assistant model credential")
        if not assistant_enabled(settings_path):
            raise HTTPException(503, "The assistant is disabled.")
        return configured_model

    def assistant_model_target(
        model_uid: str, configured_model: dict[str, Any], reuse_uid: str | None
    ) -> str:
        if model_uid != configured_model.get("model_alias"):
            raise HTTPException(404, "Unknown assistant model")
        target = reuse_uid or configured_model.get("model_uid")
        if not isinstance(target, str):
            raise HTTPException(503, "The assistant model is not configured.")
        return target

    @api._router.get(
        ASSISTANT_INFERENCE_PATH + "/v1/models/{model_uid}", include_in_schema=False
    )
    async def describe_assistant_model(
        model_uid: str, request: Request
    ) -> JSONResponse:
        configured_model = assistant_model_binding(request)
        reuse_uid = selected_model(configured_model)
        target = assistant_model_target(model_uid, configured_model, reuse_uid)
        if reuse_uid:
            minimum = configured_model.get("context_window", ASSISTANT_MIN_CONTEXT)
            issue = await runtime_context_issue(reuse_uid, minimum)
        else:
            issue = await default_model_issue(configured_model)
        if issue:
            raise HTTPException(503, issue)
        response = await api.describe_model(target)
        metadata = json.loads(response.body)
        metadata.update(
            id=model_uid,
            model_uid=model_uid,
            context_length=configured_model.get("context_window"),
            supports_agent_cache_lifecycle=False,
        )
        return JSONResponse(metadata)

    @api._router.post(
        ASSISTANT_INFERENCE_PATH + "/v1/chat/completions", include_in_schema=False
    )
    async def assistant_chat(request: Request) -> Response:
        configured_model = assistant_model_binding(request)
        reuse_uid = selected_model(configured_model)
        minimum = (
            configured_model.get("context_window", ASSISTANT_MIN_CONTEXT)
            if reuse_uid or configured_model.get("verify_default_context")
            else None
        )

        async def resolve_model(model_uid: str) -> str:
            return assistant_model_target(model_uid, configured_model, reuse_uid)

        async with AsyncExitStack() as reservations:
            return await api._create_chat_completion(
                request,
                reservations,
                resolve_model=resolve_model,
                minimum_context_window=minimum,
                expected_assistant_setup_id=(
                    None if reuse_uid else configured_model.get("model_setup_id")
                ),
            )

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
        deployment = connection()
        if deployment is None:
            raise HTTPException(404, "The assistant is not configured.")
        xagent_url, widget_url, secret = deployment
        if not assistant_enabled(settings_path):
            raise HTTPException(503, "The assistant is disabled.")
        agent_id = _configured_agent_id(binding)
        if agent_id is None:
            raise HTTPException(503, "The assistant is initializing")
        configured_model = _read_binding(binding)
        reuse_model_uid = selected_model(configured_model)
        if reuse_model_uid:
            if reuse_model_uid not in await reusable_models():
                raise HTTPException(
                    503, f"The selected assistant model {reuse_model_uid} is not ready."
                )
            minimum = configured_model.get("context_window", ASSISTANT_MIN_CONTEXT)
            issue = await runtime_context_issue(reuse_model_uid, minimum)
        else:
            issue = await default_model_issue(configured_model)
        if issue:
            raise HTTPException(503, issue)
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
        grant = _widget_grant(
            agent_id,
            session_id,
            min(expires_at, now + 60),
            request.headers.get("origin") or request.headers.get("referer", ""),
            secret,
        )
        ticket = None
        try:
            if manual_allowed:
                ticket = await _request_widget_ticket(
                    xagent_url, grant, agent_id=agent_id
                )
            else:
                ticket = await _request_widget_ticket(xagent_url, grant)
        finally:
            if ticket is None:
                sessions.pop(session_id, None)
        if not assistant_enabled(settings_path):
            sessions.pop(session_id, None)
            raise HTTPException(503, "The assistant is disabled.")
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
        if connection() is None:
            raise HTTPException(404, "The assistant is not configured.")
        claims = get_session_claims(bearer)
        assert bearer is not None
        session = sessions.get(session_id)
        now = int(time.time())
        if (
            session is None
            or session.renew_until <= now
            or session.user_id != claims["user_id"]
            or session.agent_id != _configured_agent_id(binding)
            or not assistant_enabled(settings_path)
        ):
            raise HTTPException(404, "Open a fresh assistant session in Xinference.")
        expires_at = min(int(claims["exp"]), now + _SESSION_TTL)
        session.renew_until = expires_at + _SESSION_RENEWAL_GRACE
        session.access = _ToolAccess(bearer, client_address(request), expires_at)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    async def call_tool(request: Request, params: dict) -> dict:
        deployment = connection()
        provided_key = request.headers.get("x-xinference-connector", "")
        session = sessions.get(request.headers.get("x-xinference-session", ""))
        access = (
            session.active_access(time.time())
            if session is not None
            and deployment is not None
            and hmac.compare_digest(
                provided_key.encode("utf-8"),
                hmac.new(deployment[2], _CONNECTOR_CONTEXT, hashlib.sha256)
                .hexdigest()
                .encode(),
            )
            and session.agent_id == _configured_agent_id(binding)
            and assistant_enabled(settings_path)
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
        if connection() is None:
            raise HTTPException(404, "The assistant is not configured.")
        try:
            message = await request.json()
        except (ValueError, RecursionError):
            # A body nested past the decoder's depth limit raises RecursionError.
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
