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

"""HTTP forwarding, gateway model discovery and routed chat selection."""

import asyncio
import json
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Optional, Union

import httpx
from fastapi import HTTPException, Request, Response
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

from ..router.constants import TOKEN_ROUTER_BACKEND_AUTHORIZATION_HEADER
from ..router.credentials import token_router_data_plane_token
from ..router.gateway import GatewayModel
from .dependencies import APIHost, _request_credential
from .model_request_logging import InferenceRequestRejected, get_model_request_id
from .provider_store import ProviderUnavailable
from .responses import JSONResponse
from .routed_model_store import RoutedModel
from .routers import routed_models
from .routing_observability import ChatRouteTrace, RouteAttempt
from .streaming_outcome import (
    FailureOrigin,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
    report_stream_failure,
)

logger = logging.getLogger("xinference.api.restful_api")


_TOKEN_ROUTER_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_TOKEN_ROUTER_REQUEST_HEADERS = {
    "accept",
    "authorization",
    "content-type",
    "traceparent",
    "tracestate",
    "user-agent",
    "x-request-id",
}


def _token_router_request_headers(
    request: Request,
    request_id: str,
    *,
    forward_external_credential: bool = True,
) -> Dict[str, str]:
    headers = {
        key.lower(): value
        for key, value in request.headers.items()
        if key.lower() in _TOKEN_ROUTER_REQUEST_HEADERS
        and key.lower() != "authorization"
    }
    internal_token = token_router_data_plane_token()
    external_credential = (
        _request_credential(request) if forward_external_credential else ""
    )
    if internal_token:
        headers["authorization"] = f"Bearer {internal_token}"
        if external_credential:
            headers[TOKEN_ROUTER_BACKEND_AUTHORIZATION_HEADER] = (
                f"Bearer {external_credential}"
            )
    elif external_credential:
        headers["authorization"] = f"Bearer {external_credential}"
    headers["content-type"] = "application/json"
    headers["x-request-id"] = request_id
    return headers


def _token_router_response_headers(response: httpx.Response) -> Dict[str, str]:
    excluded = _TOKEN_ROUTER_HOP_BY_HOP_HEADERS | {"content-length"}
    return {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in excluded
    }


def _normalize_token_router_chat_payload(
    raw_body: Dict[str, Any],
) -> Dict[str, Any]:
    """Mirror Chat API normalization before forwarding to the Token Router."""
    normalized = dict(raw_body)
    enable_thinking = raw_body.get("enable_thinking")
    if enable_thinking is None:
        extra_body = raw_body.get("extra_body")
        if isinstance(extra_body, dict):
            enable_thinking = extra_body.get("enable_thinking")
    if isinstance(enable_thinking, bool):
        chat_template_kwargs = raw_body.get("chat_template_kwargs") or {}
        if isinstance(chat_template_kwargs, str):
            try:
                chat_template_kwargs = json.loads(chat_template_kwargs)
            except json.JSONDecodeError:
                chat_template_kwargs = {}
        if not isinstance(chat_template_kwargs, dict):
            chat_template_kwargs = {}
        chat_template_kwargs = dict(chat_template_kwargs)
        chat_template_kwargs["enable_thinking"] = enable_thinking
        chat_template_kwargs["thinking"] = enable_thinking
        normalized["chat_template_kwargs"] = chat_template_kwargs

    max_completion_tokens = raw_body.get("max_completion_tokens")
    if max_completion_tokens is not None:
        normalized["max_tokens"] = max_completion_tokens
    return normalized


class _GatewayNotConnected(Exception):
    """The provider connection failed before sending the request."""


def _get_token_router_client(api: APIHost) -> httpx.AsyncClient:
    client = getattr(api, "_token_router_client", None)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(timeout=None, follow_redirects=False)
        api._token_router_client = client
    return client


async def _close_token_router_client(api: APIHost) -> None:
    client = getattr(api, "_token_router_client", None)
    if client is not None:
        await client.aclose()
        api._token_router_client = None


async def _open_token_router_chat_completion(
    api: APIHost,
    request: Request,
    raw_body: Dict[str, Any],
    runtime: Dict[str, Any],
    *,
    forward_external_credential: bool = True,
) -> tuple[httpx.Response, str]:
    request_id = get_model_request_id(request)
    upstream_url = f"{runtime['endpoint']}/v1/chat/completions"
    client = api._get_token_router_client()
    upstream_request = client.build_request(
        "POST",
        upstream_url,
        headers=_token_router_request_headers(
            request,
            request_id,
            forward_external_credential=forward_external_credential,
        ),
        json=raw_body,
    )
    upstream_response = await client.send(upstream_request, stream=True)
    return upstream_response, request_id


async def _proxy_token_router_chat_completion(
    api: APIHost,
    request: Request,
    raw_body: Dict[str, Any],
    runtime: Dict[str, Any],
) -> Response:
    request_id = get_model_request_id(request)
    endpoint = runtime["endpoint"]
    upstream_url = f"{endpoint}/v1/chat/completions"
    client = api._get_token_router_client()
    try:
        upstream_request = client.build_request(
            "POST",
            upstream_url,
            headers=_token_router_request_headers(request, request_id),
            json=raw_body,
        )
        upstream_response = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        logger.warning(
            "Token Router connection failed: virtual_model_uid=%s "
            "router_uid=%s instance_id=%s error=%s",
            runtime.get("virtual_model_uid"),
            runtime.get("router_uid"),
            runtime.get("instance_id"),
            exc,
        )
        return JSONResponse(
            content={
                "error": {
                    "message": "Token Router runtime is temporarily unavailable",
                    "type": "router_unavailable",
                }
            },
            status_code=502,
            headers={"Retry-After": "1", "X-Request-ID": request_id},
        )

    is_stream = bool(raw_body.get("stream", False))
    response_headers = _token_router_response_headers(upstream_response)
    response_headers.setdefault("x-request-id", request_id)
    return await _relay_chat_response(
        request, upstream_response, response_headers, is_stream, runtime
    )


async def forward_token_router_chat(
    api: APIHost,
    request: Request,
    model_uid: str,
    raw_body: dict,
    token_router_runtime: dict,
    *,
    require_assistant_admission: bool,
) -> Response:
    if require_assistant_admission:
        raise HTTPException(
            503, "The selected model's runtime context size is unavailable."
        )
    if not token_router_runtime.get("available"):
        return JSONResponse(
            content={
                "error": {
                    "message": (
                        "No ready Token Router runtime is available for "
                        f"virtual model {model_uid}"
                    ),
                    "type": "router_unavailable",
                }
            },
            status_code=503,
            headers={"Retry-After": "1"},
        )
    from ..router.tokenizer import TokenizationError, normalize_chat_template_kwargs

    try:
        template_kwargs = normalize_chat_template_kwargs(raw_body)
    except TokenizationError as exc:
        raise InferenceRequestRejected(
            400, str(exc), reason="chat_template_kwargs"
        ) from exc
    if template_kwargs:
        raw_body["chat_template_kwargs"] = template_kwargs
    return await api._proxy_token_router_chat_completion(
        request, raw_body, token_router_runtime
    )


async def list_visible_models(api: APIHost, supervisor_ref: Any) -> dict:
    """Merge local and virtual model metadata, omitting ambiguous aliases."""
    physical_models = await supervisor_ref.list_models()
    if api._token_router_enabled:
        virtual_models = await supervisor_ref.list_virtual_models()
        models = {**physical_models, **virtual_models}
    else:
        models = physical_models
    targets = {
        uid: target.info(uid) for uid, target in (await api._gateway_targets()).items()
    }
    targets.update(await routed_models.active_models(api))
    if targets:
        try:
            conflicts = await api._gateway_conflicts(set(targets), physical_models)
        except HTTPException:
            # The failed check was logged. Keep local models visible.
            pass
        else:
            # A startup change or concurrent registration can cause an
            # ambiguous UID. Do not advertise a model that returns 409.
            models = {**targets, **models}
            for uid in conflicts:
                models.pop(uid, None)
    return models


async def describe_gateway_model(api: APIHost, model_uid: str) -> Optional[dict]:
    """Return public metadata only for a configured, unambiguous gateway UID."""
    route = await routed_models.lookup(api, model_uid)
    if route is not None:
        await api._check_gateway_alias(model_uid)
        return route.info()
    if model_uid.startswith("external:"):
        target = (await api._gateway_targets(model_uid)).get(model_uid)
        if target is not None:
            await api._check_gateway_alias(model_uid)
            return target.info(model_uid)
    return None


async def _gateway_targets(
    api: APIHost, uid: Optional[str] = None
) -> dict[str, GatewayModel]:
    configured = api._gateway_models or {}
    if api._provider_store is None:
        return configured
    try:
        managed = await asyncio.to_thread(api._provider_store.models)
    except (ProviderUnavailable, ValueError, OSError) as exc:
        if not isinstance(exc, ProviderUnavailable):
            logger.exception("Cannot load gateway models")
        if uid is None:
            # Local model discovery must survive an unreadable provider store.
            return {}
        raise HTTPException(503, "Cannot load the provider configuration") from None
    if not configured or not managed:
        return managed or configured
    # Never silently switch a UID to a different endpoint after a restart.
    conflicts = configured.keys() & managed.keys()
    if uid in conflicts:
        raise HTTPException(409, "Gateway alias is also defined in the startup file")
    return {k: v for k, v in {**configured, **managed}.items() if k not in conflicts}


async def _gateway_autostart_uids(api: APIHost) -> set[str]:
    # Waiting for a worker or retrying a launch still reserves the UID.
    supervisor = await api._get_supervisor_ref()
    summary = await supervisor.get_autostart_model_summary()
    return {row["model_uid"] for row in summary["models"] if row["enabled"]}


async def _gateway_conflicts(
    api: APIHost, aliases: set[str], physical: Optional[dict] = None
) -> set[str]:
    # list_virtual_models skips disabled routers, but they still own the UID.
    try:
        async with asyncio.timeout(5):
            supervisor = await api._get_supervisor_ref()
            if physical is None:
                physical = await supervisor.list_models()
            # Loading models can already own a UID before list_models
            # advertises it. Query in bulk, not once per provider binding.
            claimed, routers, instances = await asyncio.gather(
                api._gateway_autostart_uids(),
                supervisor.list_token_routers(),
                supervisor.get_instance_info(None, None),
            )
            claimed.update(physical)
            claimed.update(row["virtual_model_uid"] for row in routers)
            claimed.update(
                row["model_uid"] for row in instances if row["status"] != "ERROR"
            )
            return aliases & claimed
    except Exception:
        logger.exception(
            "Cannot check gateway aliases against local models and routers"
        )
        raise HTTPException(503, "Cannot verify gateway model ownership") from None


async def _check_gateway_alias(api: APIHost, model_uid: str) -> None:
    # Recheck before egress, including pending local launches and router
    # configurations added on another API host since the provider was saved.
    try:
        async with asyncio.timeout(5):
            supervisor = await api._get_supervisor_ref()
            autostart, runtime, available = await asyncio.gather(
                api._gateway_autostart_uids(),
                supervisor.resolve_token_router_runtime(model_uid),
                supervisor.can_launch_model_uid(model_uid),
            )
    except Exception:
        logger.exception("Cannot verify gateway model ownership for %s", model_uid)
        raise HTTPException(503, "Cannot verify gateway model ownership") from None
    if model_uid in autostart or runtime is not None or not available:
        raise HTTPException(
            409, "Gateway alias conflicts with a local or virtual model"
        )


def _local_only(request: Request) -> bool:
    values = request.headers.getlist("X-Xinference-Local-Only")
    if not values:
        return False
    if len(values) != 1 or values[0].lower() not in ("true", "false"):
        raise HTTPException(400, "Expected X-Xinference-Local-Only: true or false")
    return values[0].lower() == "true"


def _check_route_target(
    api: APIHost, request: Request, route: RoutedModel, uid: str
) -> None:
    api._check_model_access(request, uid, "LLM")
    # Attribute successful calls to the public model, denials to the failed check.
    request.state._audit_model_uid = route.uid


async def forward_external_chat(
    api: APIHost,
    request: Request,
    model_uid: str,
    payload: dict,
    provider: GatewayModel,
    *,
    stream: bool,
) -> Response:
    if "stream" in payload:
        payload["stream"] = stream
    if _local_only(request):
        raise HTTPException(403, "This request requires a local model")
    api._apply_cache_salt(request, payload)
    return await _proxy_gateway_chat(api, request, model_uid, payload, provider)


@dataclass
class RoutedChat:
    """Per-request candidate list, trace and original payload for a routed chat."""

    model: RoutedModel
    trace: ChatRouteTrace
    payload: dict = field(repr=False)
    _remaining: Optional[deque[str]] = field(default=None, init=False)

    @classmethod
    async def lookup(
        cls, api: APIHost, request: Request, uid: str, payload: dict, *, stream: bool
    ) -> Optional["RoutedChat"]:
        model = await routed_models.lookup(api, uid)
        if model is None:
            return None
        trace = ChatRouteTrace(model.uid, model.strategy, stream)
        request.state.chat_route_trace = trace
        if "stream" in payload:
            payload["stream"] = stream
        return cls(model, trace, payload)

    @property
    def has_next(self) -> bool:
        return bool(self._remaining)

    async def next_target(self, api: APIHost, request: Request) -> Union[str, Response]:
        """Advance until a local UID needs placement or a provider responds."""
        route, payload = self.model, self.payload
        if self._remaining is None:
            self._remaining = deque(route.candidates(local_only=_local_only(request)))
            if not self._remaining:
                raise HTTPException(403, "This request requires a local model")
        remaining = self._remaining
        while remaining:
            uid = remaining.popleft()
            external = uid.startswith("external:")
            if external and "cache_salt" in payload:
                continue
            _check_route_target(api, request, route, uid)
            # Earlier attempts can wait for replicas or connections. Recheck
            # ownership and consent before using another target.
            await api._check_gateway_alias(route.uid)
            if external or uid != route.targets[0]:
                if await routed_models.lookup(api, route.uid) != route:
                    raise HTTPException(409, "Routed model changed during selection")
            attempt = self.trace.start(uid)
            if not external:
                return uid

            provider = (await api._gateway_targets(uid)).get(uid)
            if provider is None:
                attempt.result = "alias_unavailable"
                continue
            try:
                return await _proxy_gateway_chat(
                    api,
                    request,
                    uid,
                    payload,
                    provider,
                    allow_next=bool(remaining),
                    attempt=attempt,
                )
            except _GatewayNotConnected:
                continue
        if "cache_salt" in payload:
            raise InferenceRequestRejected(
                400,
                "External models cannot enforce cache_salt",
                reason="invalid_cache_salt",
            )
        raise HTTPException(503, "No routed chat target is available")


async def _proxy_gateway_chat(
    api: APIHost,
    request: Request,
    model_uid: str,
    payload: dict,
    provider: GatewayModel,
    *,
    allow_next: bool = False,
    attempt: Optional[RouteAttempt] = None,
) -> Response:
    if "cache_salt" in payload:
        raise InferenceRequestRejected(
            400,
            "External models cannot enforce cache_salt",
            reason="invalid_cache_salt",
        )
    await api._check_gateway_alias(model_uid)
    if api._gateway_client is None:
        api._gateway_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            timeout=httpx.Timeout(300, connect=10, pool=5),
            follow_redirects=False,
            trust_env=False,
        )
    headers = {"x-request-id": get_model_request_id(request)}
    if attempt is not None:
        attempt.provider = provider.provider_name
        attempt.result = "selected"
    try:
        try:
            upstream = await api._gateway_client.send(
                provider.request(payload), stream=True
            )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            # No request bytes were sent. Never replay a write, read or HTTP error.
            if attempt is not None:
                attempt.result = "connect_failed"
            if allow_next:
                raise _GatewayNotConnected from exc
            raise
        if upstream.is_success:
            streaming = bool(payload.get("stream"))
            relay_headers = headers.copy()
            relay_headers["content-type"] = (
                "text/event-stream" if streaming else "application/json"
            )
            if "content-encoding" in upstream.headers:
                relay_headers["content-encoding"] = upstream.headers["content-encoding"]
            return await _relay_chat_response(
                request,
                upstream,
                relay_headers,
                streaming,
                {"virtual_model_uid": model_uid},
                max_body_bytes=8 * 1024 * 1024,
            )
        # Provider errors may echo credentials or prompts. Never relay their
        # body, cookies, auth challenges or redirects to the calling client.
        # An expired provider credential must not trigger client re-login.
        status = (
            upstream.status_code
            if upstream.is_error and upstream.status_code not in (401, 403)
            else 502
        )
        if "retry-after" in upstream.headers:
            headers["retry-after"] = upstream.headers["retry-after"]
        await upstream.aclose()
    except httpx.TimeoutException:
        status = 504
    except httpx.HTTPError:
        status = 502
    return JSONResponse(
        content={
            "error": {
                "message": "External chat provider request failed",
                "type": "upstream_error",
            }
        },
        status_code=status,
        headers=headers,
    )


async def _relay_chat_response(
    request: Request,
    upstream_response: httpx.Response,
    response_headers: dict[str, str],
    is_stream: bool,
    runtime: dict,
    *,
    max_body_bytes: Optional[int] = None,
) -> Response:
    if is_stream and upstream_response.status_code < 400:
        cleanup_task: asyncio.Task[None] | None = None

        async def release_resources() -> None:
            nonlocal cleanup_task
            if cleanup_task is None:
                cleanup_task = asyncio.create_task(upstream_response.aclose())
            await asyncio.shield(cleanup_task)

        async def body_stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in observe_stream(
                    upstream_response.aiter_raw(),
                    get_stream_outcome_reporter(request),
                    failure_origin=FailureOrigin.UPSTREAM,
                ):
                    if await request.is_disconnected():
                        report_client_disconnect(request)
                        break
                    yield chunk
            except asyncio.CancelledError as exc:
                report_client_disconnect(request, exc)
                raise
            except Exception as exc:
                report_stream_failure(request, exc, FailureOrigin.UPSTREAM)
                logger.exception(
                    "Upstream chat stream failed: virtual_model_uid=%s "
                    "router_uid=%s instance_id=%s",
                    runtime.get("virtual_model_uid"),
                    runtime.get("router_uid"),
                    runtime.get("instance_id"),
                )
                raise
            finally:
                await release_resources()

        response_headers.setdefault("cache-control", "no-cache")
        response_headers.setdefault("x-accel-buffering", "no")
        return StreamingResponse(
            body_stream(),
            status_code=upstream_response.status_code,
            headers=response_headers,
            background=BackgroundTask(release_resources),
        )

    try:
        response_body = bytearray()
        async for chunk in upstream_response.aiter_raw():
            if (
                max_body_bytes is not None
                and len(response_body) + len(chunk) > max_body_bytes
            ):
                raise httpx.RemoteProtocolError("External chat response is too large")
            response_body.extend(chunk)
    finally:
        await upstream_response.aclose()
    return Response(
        content=bytes(response_body),
        status_code=upstream_response.status_code,
        headers=response_headers,
    )
