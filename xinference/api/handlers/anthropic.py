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

"""Anthropic models, token counts and messages."""

import asyncio
import inspect
import json
import logging
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

import anyio
import httpx
from fastapi import HTTPException, Request, Response
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from ...constants import XINFERENCE_SSE_PING_ATTEMPTS_SECONDS
from ...core.exceptions import RequestIdConflictError
from ...core.replica_capabilities import routing_options
from .. import streaming
from ..dependencies import APIHost, get_model
from ..protocols import (
    AnthropicProtocolError,
    anthropic_error_response,
    anthropic_request_model,
    anthropic_stream_events,
    openai_to_anthropic,
    parse_anthropic_request,
)
from ..responses import JSONResponse
from ..streaming_outcome import (
    FailureOrigin,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
    report_stream_failure,
)
from ..utils import get_request_route_path
from .llm import _run_inference_admission

logger = logging.getLogger("xinference.api.restful_api")


# Anthropic model objects carry an RFC 3339 ``created_at``; local models have none.
_ANTHROPIC_UNKNOWN_CREATED_AT = "1970-01-01T00:00:00Z"


_SUPPORTED_ANTHROPIC_VERSIONS = {"2023-06-01", "2026-10-21"}


async def anthropic_list_models(api: APIHost) -> JSONResponse:
    """Anthropic-compatible models endpoint"""
    try:
        # Get running models from xinference
        running_models = await (await api._get_supervisor_ref()).list_models()

        # For backward compatibility with tests, only return running models by default
        model_list = []

        # Add running models to the list
        for model_id, model_info in running_models.items():
            anthropic_model = {
                "id": model_id,
                "object": "model",
                "created": 0,
                "created_at": _ANTHROPIC_UNKNOWN_CREATED_AT,
                "display_name": model_info.get("model_name", model_id),
                "type": "model",
                "lifecycle": "active",
                "max_tokens": model_info.get("context_length", 4096),
            }
            model_list.append(anthropic_model)

        # Anthropic's List Models returns a page object, not a bare array.
        return JSONResponse(
            content={
                "data": model_list,
                "first_id": model_list[0]["id"] if model_list else None,
                "last_id": model_list[-1]["id"] if model_list else None,
                "has_more": False,
            }
        )
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def anthropic_get_model(api: APIHost, model_id: str) -> JSONResponse:
    """Anthropic-compatible model retrieval endpoint"""
    try:
        models = await (await api._get_supervisor_ref()).list_models()

        if model_id not in models:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        model_info = models[model_id]

        # Convert to Anthropic format
        anthropic_model = {
            "id": model_id,  # Return the original requested ID
            "object": "model",
            "created": 0,
            "created_at": _ANTHROPIC_UNKNOWN_CREATED_AT,
            "display_name": model_info.get("model_name", model_id),
            "type": "model",
            "lifecycle": "active",
            "max_tokens": model_info.get("context_length", 4096),
            **model_info,
        }

        return JSONResponse(content=anthropic_model)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _normalize_anthropic_messages(
    raw_system: Any, messages: Optional[List[dict]]
) -> List[dict]:
    """Fold the Anthropic top-level ``system`` prompt and any inline
    ``role: system`` messages into a single leading OpenAI-style system
    message.

    Anthropic's Messages API carries the system prompt in a top-level
    ``system`` field, and some clients (notably Claude Code >= 2.1.154)
    additionally place ``role: system`` entries inside the ``messages``
    array. xinference dispatches to an OpenAI-style ``chat`` backend, which
    expects the system prompt as a leading ``{"role": "system"}`` message
    and only accepts ``user``/``assistant`` roles in the array. Without this
    normalization the top-level ``system`` prompt is silently dropped (the
    ``raw_params`` carrying it are discarded before the model is called) and
    inline system messages trip the role validation below.
    """

    def _collect(content: Any, parts: List[str]) -> None:
        if isinstance(content, str):
            if content:
                parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                text = block.get("text") or ""
                # Strip Claude Code's per-request billing header; it carries
                # a changing hash that would otherwise defeat prefix caching.
                if text.startswith("x-anthropic-billing-header"):
                    continue
                parts.append(text)

    system_parts: List[str] = []
    _collect(raw_system, system_parts)

    normalized: List[dict] = []
    for msg in messages or []:
        if msg.get("role") == "system":
            _collect(msg.get("content"), system_parts)
            continue
        normalized.append(msg)

    if system_parts:
        normalized.insert(0, {"role": "system", "content": "\n".join(system_parts)})
    return normalized


def _anthropic_error_type(status_code: int, exc: Optional[Exception] = None) -> str:
    from ...model.llm.context_length import ContextLengthExceeded

    if isinstance(exc, ContextLengthExceeded):
        return "invalid_request_error"
    return {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        409: "invalid_request_error",
        413: "request_too_large",
        429: "rate_limit_error",
        504: "timeout_error",
        529: "overloaded_error",
    }.get(status_code, "api_error")


def _anthropic_error(
    cls: type[APIHost],
    status_code: int,
    message: str,
    request_id: str,
    *,
    error_type: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    exc: Optional[Exception] = None,
) -> JSONResponse:
    from ...model.llm.context_length import CONTEXT_LENGTH_EXCEEDED_DETAIL

    request_error = cls._model_request_error_detail(exc) if exc is not None else None
    if request_error is not None:
        status_code = 400
        message = request_error
        error_type = "invalid_request_error"
    elif exc is not None and cls._is_context_length_error(exc):
        status_code = 400
        message = CONTEXT_LENGTH_EXCEEDED_DETAIL
        error_type = "invalid_request_error"
    response_headers = {"request-id": request_id}
    if headers:
        response_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        headers=response_headers,
        content=anthropic_error_response(
            error_type or cls._anthropic_error_type(status_code),
            message,
            request_id,
        ),
    )


def _anthropic_model_operation_error(
    cls: type[APIHost], error: Dict[str, Any], request_id: str
) -> JSONResponse:
    from ...model.llm.context_length import (
        CONTEXT_LENGTH_EXCEEDED_DETAIL,
        INVALID_MULTIMODAL_INPUT_DETAIL,
    )

    kind = error.get("kind")
    if kind == "context_length_exceeded":
        return cls._anthropic_error(
            400,
            CONTEXT_LENGTH_EXCEEDED_DETAIL,
            request_id,
            error_type="invalid_request_error",
        )
    if kind == "invalid_multimodal_input":
        return cls._anthropic_error(
            400,
            INVALID_MULTIMODAL_INPUT_DETAIL,
            request_id,
            error_type="invalid_request_error",
        )
    if kind in ("multimodal_limit_exceeded", "invalid_model_request"):
        message = error.get("message")
        if not isinstance(message, str):
            message = INVALID_MULTIMODAL_INPUT_DETAIL
        return cls._anthropic_error(
            400,
            message,
            request_id,
            error_type="invalid_request_error",
        )
    if kind == "unsupported":
        return cls._anthropic_error(
            501,
            "The requested model operation is not supported by this model backend.",
            request_id,
        )
    if kind == "preflight_unavailable":
        return cls._anthropic_error(
            503,
            "Multimodal request preflight is temporarily unavailable.",
            request_id,
        )
    operation = error.get("operation")
    message = (
        "Model token counting failed."
        if operation == "token_count"
        else "Multimodal request preparation failed."
    )
    return cls._anthropic_error(500, message, request_id)


async def count_anthropic_tokens(api: APIHost, request: Request) -> Response:
    request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex}"
    version = request.headers.get("anthropic-version")
    if get_request_route_path(request) == "/v1/messages/count_tokens" and not version:
        return api._anthropic_error(
            400, "The anthropic-version header is required", request_id
        )
    if version is not None and version not in _SUPPORTED_ANTHROPIC_VERSIONS:
        return api._anthropic_error(
            400, f"Unsupported anthropic-version header: {version}", request_id
        )
    try:
        try:
            body = await request.json()
        except RecursionError:
            # A body nested past the decoder's depth limit is malformed JSON
            # too; without this it reaches the catch-all below as a 500.
            raise ValueError("Request body must be valid JSON") from None
        if not isinstance(body, dict):
            raise AnthropicProtocolError(
                400, "invalid_request_error", "Request body must be an object"
            )
        body = dict(body)
        thinking = body.get("thinking") or {}
        budget = thinking.get("budget_tokens", 0) if isinstance(thinking, dict) else 0
        body["max_tokens"] = max(1, budget + 1) if isinstance(budget, int) else 1
        body["stream"] = False
        api._check_model_access(request, anthropic_request_model(body), "LLM")
        canonical = await asyncio.to_thread(parse_anthropic_request, body)
        api._set_trace_model(canonical.requested_model)
        api._set_trace_model_type("llm")
        token_router_runtime = None
        if api._token_router_enabled:
            supervisor = await api._get_supervisor_ref()
            token_router_runtime = await supervisor.resolve_token_router_runtime(
                canonical.requested_model
            )
        if token_router_runtime is not None:
            raise NotImplementedError(
                "Token counting for Token Router virtual models is not available"
            )
        config = canonical.to_openai_body()
        model = await get_model(
            api,
            canonical.requested_model,
            options=routing_options(config, messages=canonical.messages),
        )
        config.pop("model", None)
        config.pop("messages", None)
        # Use the identical backend preparation as generation (including effort).
        prepared = await model.prepare_anthropic_request(canonical.messages, config)
        if isinstance(prepared, (str, bytes)):
            prepared = json.loads(prepared)
        operation_error = api._get_model_operation_error(prepared)
        if operation_error is not None:
            return api._anthropic_model_operation_error(operation_error, request_id)
        count = prepared["input_tokens"]
        if count == 0:
            # Preparation uses zero when counting is unavailable. Preserve
            # the backend's explicit unsupported/rate-limit error in that case.
            count = await model.count_tokens(
                prepared["messages"], prepared["generate_config"]
            )
        if isinstance(count, (str, bytes)):
            count = json.loads(count)
        operation_error = api._get_model_operation_error(count)
        if operation_error is not None:
            return api._anthropic_model_operation_error(operation_error, request_id)
        return JSONResponse({"input_tokens": count}, headers={"request-id": request_id})
    except AnthropicProtocolError as exc:
        return api._anthropic_error(
            exc.status_code, exc.message, request_id, error_type=exc.error_type
        )
    except NotImplementedError as exc:
        return api._anthropic_error(501, str(exc), request_id)
    except HTTPException as exc:
        return api._anthropic_error(
            exc.status_code, str(exc.detail), request_id, headers=exc.headers
        )
    except ValueError as exc:
        return api._anthropic_error(400, str(exc), request_id, exc=exc)
    except Exception as exc:
        logger.exception("Anthropic token counting failed")
        status_code = (
            400
            if api._is_context_length_error(exc)
            else 429 if "Rate limit reached" in str(exc) else 500
        )
        return api._anthropic_error(status_code, str(exc), request_id, exc=exc)


async def create_message(api: APIHost, request: Request) -> Response:
    # Keep Anthropic protocol response IDs backward compatible. The route-level
    # correlation ID is exposed separately through ``X-Request-ID``.
    request_id = (
        request.headers.get("request-id")
        or request.headers.get("x-request-id")
        or f"req_{uuid.uuid4().hex}"
    )
    anthropic_version = request.headers.get("anthropic-version")
    if get_request_route_path(request) == "/v1/messages" and not anthropic_version:
        return api._anthropic_error(
            400, "The anthropic-version header is required", request_id
        )
    if (
        anthropic_version is not None
        and anthropic_version not in _SUPPORTED_ANTHROPIC_VERSIONS
    ):
        return api._anthropic_error(
            400,
            f"Unsupported anthropic-version header: {anthropic_version}",
            request_id,
        )

    try:
        body = await request.json()
        api._check_model_access(request, anthropic_request_model(body), "LLM")
        api._apply_cache_salt(request, body)
        canonical = await asyncio.to_thread(parse_anthropic_request, body)
    except HTTPException as exc:
        return api._anthropic_error(
            exc.status_code, str(exc.detail), request_id, headers=exc.headers
        )
    except AnthropicProtocolError as exc:
        return api._anthropic_error(
            exc.status_code,
            exc.message,
            request_id,
            error_type=exc.error_type,
            headers=exc.headers,
        )
    except Exception:
        return api._anthropic_error(400, "Request body must be valid JSON", request_id)

    model_uid = canonical.requested_model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("llm")
    try:
        admission_response = await _run_inference_admission(request, model_uid)
    except HTTPException as exc:
        return api._anthropic_error(
            exc.status_code, str(exc.detail), request_id, headers=exc.headers
        )
    if admission_response is not None:
        return admission_response

    token_router_runtime = None
    try:
        if api._token_router_enabled:
            supervisor_ref = await api._get_supervisor_ref()
            token_router_runtime = await supervisor_ref.resolve_token_router_runtime(
                model_uid
            )
    except Exception:
        logger.exception("Failed to resolve Anthropic model target: %s", model_uid)
        return api._anthropic_error(
            500, "Failed to resolve the requested model", request_id
        )

    openai_body = canonical.to_openai_body()
    if body.get("cache_salt") is not None:
        openai_body["cache_salt"] = body["cache_salt"]
    if token_router_runtime is not None:
        if canonical.parallel_tool_calls is False:
            return api._anthropic_error(
                501,
                "disable_parallel_tool_use is not supported by Token Router",
                request_id,
            )
        # This worker-local hint is not an OpenAI wire field. Router models
        # retain their upstream engine's automatic prefix caching.
        openai_body.pop("_anthropic_cache_control", None)
        openai_body.pop("_anthropic_content_metrics", None)
        openai_body.pop("_anthropic_requested_features", None)
        if not token_router_runtime.get("available"):
            return api._anthropic_error(
                503,
                f"No ready Token Router runtime is available for virtual model {model_uid}",
                request_id,
                headers={"Retry-After": "1"},
            )
        try:
            (
                upstream_response,
                request_id,
            ) = await api._open_token_router_chat_completion(
                request,
                openai_body,
                token_router_runtime,
                forward_external_credential=False,
            )
        except httpx.HTTPError:
            logger.exception(
                "Anthropic Token Router connection failed: virtual_model_uid=%s",
                model_uid,
            )
            return api._anthropic_error(
                502,
                "Token Router runtime is temporarily unavailable",
                request_id,
                headers={"Retry-After": "1"},
            )

        if upstream_response.status_code >= 400:
            retry_after = upstream_response.headers.get("retry-after")
            try:
                raw_error = await upstream_response.aread()
                error_payload = json.loads(raw_error) if raw_error else {}
            except Exception:
                error_payload = {}
            finally:
                await upstream_response.aclose()
            error = error_payload.get("error") or {}
            error_message = (
                error.get("message") if isinstance(error, dict) else str(error)
            )
            return api._anthropic_error(
                upstream_response.status_code,
                error_message or "Token Router request failed",
                request_id,
                headers={"Retry-After": retry_after} if retry_after else None,
            )

        router_response_headers = {"request-id": request_id}
        if canonical.cache_control:
            router_response_headers["x-xinference-cache-control"] = "automatic"
        if canonical.stream:
            cleanup_task: asyncio.Task[None] | None = None

            async def release_resources() -> None:
                nonlocal cleanup_task
                if cleanup_task is None:
                    cleanup_task = asyncio.create_task(upstream_response.aclose())
                await asyncio.shield(cleanup_task)

            async def router_chunks() -> AsyncIterator[Dict[str, Any]]:
                reporter = get_stream_outcome_reporter(request)
                upstream_chunks = observe_stream(
                    upstream_response.aiter_raw(),
                    reporter,
                    failure_origin=FailureOrigin.UPSTREAM,
                )
                protocol_chunks = observe_stream(
                    streaming._iter_openai_sse_bytes(upstream_chunks),
                    reporter,
                    failure_origin=FailureOrigin.PROTOCOL,
                )
                try:
                    async for chunk in protocol_chunks:
                        if await request.is_disconnected():
                            report_client_disconnect(request)
                            break
                        yield chunk
                except asyncio.CancelledError as exc:
                    report_client_disconnect(request, exc)
                    raise
                except Exception as exc:
                    report_stream_failure(request, exc, FailureOrigin.PROTOCOL)
                    logger.exception("Anthropic Token Router stream failed")
                    yield {
                        "error": {
                            "type": api._anthropic_error_type(500, exc),
                            "message": str(exc),
                        }
                    }
                finally:
                    await release_resources()

            anthropic_events = anthropic_stream_events(
                router_chunks(),
                model_uid,
                request_id,
                include_thinking=canonical.thinking_enabled is True,
                stop_sequences=canonical.stop or [],
            )
            return EventSourceResponse(
                observe_stream(
                    anthropic_events,
                    get_stream_outcome_reporter(request),
                    failure_origin=FailureOrigin.PROTOCOL,
                ),
                ping=XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
                headers=router_response_headers,
                background=BackgroundTask(release_resources),
            )

        try:
            raw_response = await upstream_response.aread()
            openai_response = json.loads(raw_response)
            return JSONResponse(
                content=openai_to_anthropic(
                    openai_response,
                    model_uid,
                    include_thinking=canonical.thinking_enabled is True,
                    stop_sequences=canonical.stop or [],
                ),
                headers=router_response_headers,
            )
        except (json.JSONDecodeError, AnthropicProtocolError) as exc:
            logger.error("Invalid Token Router response: %s", exc)
            return api._anthropic_error(502, str(exc), request_id)
        finally:
            await upstream_response.aclose()

    try:
        model = await get_model(
            api,
            model_uid,
            options=routing_options(openai_body, messages=canonical.messages),
        )
        is_vllm_backend = (
            hasattr(model, "is_vllm_backend") and await model.is_vllm_backend()
        )
    except HTTPException as exc:
        return api._anthropic_error(
            exc.status_code, str(exc.detail), request_id, headers=exc.headers
        )
    except Exception as exc:
        logger.error(exc, exc_info=True)
        return api._anthropic_error(500, str(exc), request_id)

    kwargs = {
        key: value
        for key, value in openai_body.items()
        if key not in {"model", "messages"}
    }
    raw_kwargs = dict(kwargs)
    messages = canonical.messages
    response_headers = {"request-id": request_id}
    input_tokens = 0
    if hasattr(model, "prepare_anthropic_request"):
        try:
            prepared = await model.prepare_anthropic_request(messages, kwargs)
            if isinstance(prepared, (str, bytes)):
                prepared = json.loads(prepared)
            operation_error = api._get_model_operation_error(prepared)
            if operation_error is not None:
                return api._anthropic_model_operation_error(operation_error, request_id)
            messages = prepared["messages"]
            kwargs = prepared["generate_config"]
            raw_kwargs = dict(kwargs)
            input_tokens = prepared["input_tokens"]
            if canonical.cache_control is not None:
                response_headers["x-xinference-cache-control"] = (
                    "breakpoint"
                    if prepared.get("cache_control_applied")
                    else "automatic"
                )
        except NotImplementedError as exc:
            return api._anthropic_error(501, str(exc), request_id)
        except ValueError as exc:
            return api._anthropic_error(400, str(exc), request_id, exc=exc)
        except Exception as exc:
            logger.exception("Anthropic backend preparation failed")
            status_code = (
                400
                if api._is_context_length_error(exc)
                else 429 if "Rate limit reached" in str(exc) else 500
            )
            return api._anthropic_error(status_code, str(exc), request_id, exc=exc)
    else:
        kwargs.pop("_anthropic_content_metrics", None)
        kwargs.pop("_anthropic_requested_features", None)
        raw_kwargs = dict(kwargs)

    model_call_kwargs: Dict[str, Any] = {"raw_params": raw_kwargs}
    # A caller's correlation ID may be reused across concurrent requests.
    model_request_id = uuid.uuid4().hex
    if is_vllm_backend:
        model_call_kwargs["request_id"] = model_request_id
        logger.debug(
            "Anthropic request: request-id=%s engine_request_id=%s model=%s",
            request_id,
            model_request_id,
            model_uid,
        )

    if canonical.stream:
        iterator: Optional[AsyncIterator[Any]] = None
        abort_controller = (
            streaming._SSERequestAbortController(
                model, model_request_id, request, "chat", abort_timeout=5
            )
            if is_vllm_backend
            else None
        )
        protocol_chunks: Optional[AsyncIterator[Any]] = None
        completed = False
        stream_cleanup_task: Optional[asyncio.Task[None]] = None

        # Startup may acquire a stream that the response never consumes.
        async def release_stream_resources() -> None:
            nonlocal stream_cleanup_task
            if iterator is None or abort_controller is None:
                return
            with anyio.CancelScope(shield=True):
                if stream_cleanup_task is None:
                    stream_cleanup_task = asyncio.create_task(
                        streaming._cleanup_model_stream(
                            abort_controller=abort_controller,
                            interrupted=not completed,
                            observed_iterator=(
                                protocol_chunks
                                if protocol_chunks is not None
                                else iterator
                            ),
                            model_iterator=iterator,
                            model=model,
                            request_id=model_request_id,
                            kind="chat",
                        )
                    )
                await asyncio.shield(stream_cleanup_task)

        async def physical_chunks() -> AsyncIterator[Dict[str, Any]]:
            nonlocal protocol_chunks, completed
            if abort_controller is not None:
                abort_controller.bind_stream_task()
            reporter = get_stream_outcome_reporter(request)
            try:
                assert iterator is not None
                model_chunks = observe_stream(
                    iterator,
                    reporter,
                    failure_origin=FailureOrigin.MODEL_GENERATOR,
                )
                chunks = observe_stream(
                    streaming._iter_model_openai_chunks(model_chunks),
                    reporter,
                    failure_origin=FailureOrigin.PROTOCOL,
                )
                protocol_chunks = chunks
                async for chunk in chunks:
                    if abort_controller is None and await request.is_disconnected():
                        report_client_disconnect(request)
                        break
                    yield chunk
                completed = True
            except asyncio.CancelledError as exc:
                report_client_disconnect(request, exc)
                raise
            except Exception as exc:
                report_stream_failure(request, exc, FailureOrigin.MODEL_GENERATOR)
                model_error = await api._get_model_last_error(model.uid, exc)
                logger.exception("Anthropic physical model stream failed")
                await api._report_error_event(model_uid, str(model_error))
                request_error = api._model_request_error_detail(model_error)
                yield {
                    "error": {
                        "type": api._anthropic_error_type(
                            400 if request_error is not None else 500, model_error
                        ),
                        "message": request_error or str(model_error),
                    }
                }
            finally:
                if abort_controller is not None:
                    await release_stream_resources()
                elif iterator is not None:
                    from xoscar.api import IteratorWrapper

                    if (
                        inspect.isasyncgen(iterator)
                        or inspect.isgenerator(iterator)
                        or isinstance(iterator, IteratorWrapper)
                    ):
                        await streaming._release_model_stream(model, iterator)

        anthropic_events = anthropic_stream_events(
            physical_chunks(),
            model_uid,
            request_id,
            input_tokens=input_tokens,
            include_thinking=canonical.thinking_enabled is True,
            stop_sequences=canonical.stop or [],
        )
        body_iterator = observe_stream(
            anthropic_events,
            get_stream_outcome_reporter(request),
            failure_origin=FailureOrigin.PROTOCOL,
        )
        response = EventSourceResponse(
            body_iterator,
            ping=XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
            headers=response_headers,
            background=(
                BackgroundTask(release_stream_resources)
                if abort_controller is not None
                else None
            ),
        )
        if abort_controller is not None:
            abort_controller.bind_body_iterator(body_iterator)
            on_disconnect = abort_controller.handle_disconnect

            async def handle_disconnect(message: Dict[str, Any]) -> None:
                try:
                    await on_disconnect(message)
                finally:
                    await release_stream_resources()

            streaming._observe_sse_disconnect(response, handle_disconnect)

        async def start_streaming_response() -> Response:
            nonlocal iterator
            iterator = await model.chat(messages, kwargs, **model_call_kwargs)
            if abort_controller is not None:
                abort_controller.bind_model_iterator(iterator)
            return response

        # Commit SSE headers only after model admission/startup succeeds.
        stream_transferred = False
        try:
            if is_vllm_backend:
                result = await streaming._run_non_streaming_request(
                    request,
                    model,
                    model_request_id,
                    "chat",
                    start_streaming_response(),
                    abort_controller=abort_controller,
                )
                stream_transferred = result is response
                return result
            return await start_streaming_response()
        except NotImplementedError as exc:
            return api._anthropic_error(501, str(exc), request_id)
        except RequestIdConflictError as exc:
            return api._anthropic_error(409, exc.client_message, request_id)
        except Exception as exc:
            model_error = await api._get_model_last_error(model.uid, exc)
            logger.error(model_error, exc_info=True)
            await api._report_error_event(model_uid, str(model_error))
            status_code = 429 if "Rate limit reached" in str(model_error) else 500
            return api._anthropic_error(
                status_code, str(model_error), request_id, exc=model_error
            )
        finally:
            if is_vllm_backend and not stream_transferred:
                await release_stream_resources()

    async def generate_message_response() -> Response:
        data = await model.chat(messages, kwargs, **model_call_kwargs)
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        openai_response = json.loads(data) if isinstance(data, str) else data
        return JSONResponse(
            content=openai_to_anthropic(
                openai_response,
                model_uid,
                include_thinking=canonical.thinking_enabled is True,
                stop_sequences=canonical.stop or [],
            ),
            headers=response_headers,
        )

    try:
        if is_vllm_backend:
            return await streaming._run_non_streaming_request(
                request,
                model,
                model_request_id,
                "chat",
                generate_message_response(),
            )
        return await generate_message_response()
    except AnthropicProtocolError as exc:
        return api._anthropic_error(
            exc.status_code,
            exc.message,
            request_id,
            error_type=exc.error_type,
        )
    except NotImplementedError as exc:
        return api._anthropic_error(501, str(exc), request_id)
    except RequestIdConflictError as exc:
        return api._anthropic_error(409, exc.client_message, request_id)
    except Exception as exc:
        model_error = await api._get_model_last_error(model.uid, exc)
        logger.error(model_error, exc_info=True)
        await api._report_error_event(model_uid, str(model_error))
        status_code = 429 if "Rate limit reached" in str(model_error) else 500
        return api._anthropic_error(
            status_code, str(model_error), request_id, exc=model_error
        )


def _convert_openai_to_anthropic(
    api: APIHost, openai_response: dict, model: str
) -> dict:
    """Compatibility wrapper for existing callers and tests."""
    response = dict(openai_response)
    try:
        result = openai_to_anthropic(response, model)
    except AnthropicProtocolError:
        # Preserve the historical helper behavior for malformed tool JSON.
        for choice in response.get("choices", []):
            message = choice.get("message") or {}
            for tool_call in message.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                try:
                    json.loads(function.get("arguments", "{}"))
                except (TypeError, json.JSONDecodeError):
                    function["arguments"] = "{}"
        result = openai_to_anthropic(response, model)

    # Keep the private helper's historical shape while the public endpoint
    # uses the canonical Anthropic representation from the protocol module.
    if result["stop_reason"] == "end_turn":
        result["stop_reason"] = "stop"
    for block in result["content"]:
        if block.get("type") == "tool_use":
            block["cache_control"] = {"type": "ephemeral"}
    result["usage"].setdefault("cache_creation_input_tokens", 0)
    result["usage"].setdefault("cache_read_input_tokens", 0)
    return result
