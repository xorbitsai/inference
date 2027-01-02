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

"""OpenAI Responses requests and streaming adaptation."""

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncIterator, Dict, Optional, Union

import anyio
import httpx
from fastapi import HTTPException, Request, Response
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from ...constants import XINFERENCE_SSE_PING_ATTEMPTS_SECONDS
from ...core.exceptions import ModelNotReadyError, RequestIdConflictError
from ...core.replica_capabilities import routing_options
from .. import streaming
from ..dependencies import APIHost, get_model
from ..model_request_logging import (
    mark_inference_rejection,
    note_inference_request_identity,
)
from ..protocols.openai_responses import (
    ResponsesProtocolError,
    ResponsesRequest,
    chat_to_response,
    parse_responses_request,
    responses_error,
    responses_error_code,
    responses_stream_events,
)
from ..responses import JSONResponse
from ..streaming_outcome import (
    FailureOrigin,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
    report_stream_failure,
)
from .llm import (
    _load_reasoning_preflight,
    _needs_vllm_forced_tool_preflight,
    _run_inference_admission,
)

logger = logging.getLogger("xinference.api.restful_api")


def _responses_error(
    status_code: int,
    message: str,
    *,
    param: Optional[str] = None,
    code: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    error_type = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        409: "invalid_request_error",
        429: "rate_limit_error",
    }.get(status_code, "server_error")
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content=responses_error(message, error_type, param, code),
    )


def _responses_model_error(cls: type[APIHost], exc: Exception) -> JSONResponse:
    if isinstance(exc, RequestIdConflictError):
        return cls._responses_error(409, exc.client_message)
    request_error = cls._model_request_error_detail(exc)
    if request_error is not None:
        return cls._responses_error(400, request_error)
    message = str(exc)
    code = responses_error_code(message, exc)
    # A 400 keeps clients from retrying a request that can never fit.
    if code == "context_length_exceeded":
        return cls._responses_error(400, message, code=code)
    status_code = 429 if "Rate limit reached" in message else 500
    return cls._responses_error(status_code, message, code=code)


async def _preflight_responses_forced_tools(
    api: APIHost,
    request: Request,
    model: Any,
    model_uid: str,
    kwargs: Dict[str, Any],
) -> Union[Dict[str, Any], JSONResponse, None]:
    """Run the same forced-tool preflight as Chat Completions.

    Returns the prepared config, an error response, or None when the
    request does not need the preflight.
    """
    from ...model.llm.tool_controls import is_forced_tool_choice

    if not is_forced_tool_choice(kwargs):
        return None
    try:
        supervisor_ref = await api._get_supervisor_ref()
        desc = await supervisor_ref.describe_model(
            model_uid, selected_replica_uid=model.uid.decode()
        )
        if not _needs_vllm_forced_tool_preflight(
            desc, kwargs, await model.is_vllm_backend()
        ):
            return None
        prepared = _load_reasoning_preflight(
            await model.prepare_reasoning_request(kwargs)
        )
    except ModelNotReadyError:
        return api._responses_error(
            503,
            "Model is loading, please retry later",
            headers={"Retry-After": "30"},
        )
    except Exception as exc:
        if (
            "Rate limit reached" in str(exc)
            or api._model_request_error_detail(exc) is not None
        ):
            return api._responses_model_error(exc)
        logger.exception("Responses forced-tool preflight failed")
        return api._responses_error(
            503, "Reasoning request preflight is temporarily unavailable"
        )
    if "error" not in prepared:
        return prepared
    mark_inference_rejection(request, "reasoning_preflight")
    return api._responses_error(
        prepared["error"]["status"], prepared["error"]["message"]
    )


async def create_response(api: APIHost, request: Request) -> Response:
    try:
        raw_body = await request.json()
    except Exception:
        mark_inference_rejection(request, "invalid_json")
        return api._responses_error(400, "Request body must be valid JSON")
    note_inference_request_identity(request, raw_body)
    try:
        req = parse_responses_request(raw_body)
    except ResponsesProtocolError as exc:
        mark_inference_rejection(request, "responses_protocol")
        return api._responses_error(
            exc.status_code, exc.message, param=exc.param, code=exc.code
        )
    except (AttributeError, KeyError, TypeError) as exc:
        mark_inference_rejection(request, "invalid_request")
        return api._responses_error(400, f"Invalid request: {exc}")

    model_uid = req.model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("llm")
    try:
        api._check_model_access(request, model_uid, "LLM")
        api._apply_cache_salt(request, raw_body, req.chat_body)
        admission_response = await _run_inference_admission(request, model_uid)
    except HTTPException as exc:
        mark_inference_rejection(request, getattr(exc, "reason", "untagged"))
        return api._responses_error(
            exc.status_code, str(exc.detail), headers=exc.headers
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
        logger.exception("Failed to resolve Responses model target: %s", model_uid)
        return api._responses_error(500, "Failed to resolve the requested model")
    if token_router_runtime is not None:
        req.chat_body.pop("reasoning_effort", None)
        return await _create_response_via_token_router(
            api, request, req, token_router_runtime
        )

    try:
        model = await get_model(
            api,
            model_uid,
            options=routing_options(req.chat_body, messages=req.chat_body["messages"]),
        )
    except HTTPException as exc:
        mark_inference_rejection(request, getattr(exc, "reason", "untagged"))
        return api._responses_error(
            exc.status_code, str(exc.detail), headers=exc.headers
        )
    except Exception as exc:
        logger.error(exc, exc_info=True)
        return api._responses_error(500, str(exc))

    messages = req.chat_body["messages"]
    kwargs = {
        key: value
        for key, value in req.chat_body.items()
        if key not in {"model", "messages"}
    }
    if "reasoning_effort" in kwargs:
        from ...model.llm.reasoning_controls import (
            ReasoningEffortConfig,
            normalize_reasoning_controls,
        )

        try:
            desc = await (await api._get_supervisor_ref()).describe_model(
                model_uid, selected_replica_uid=model.uid.decode()
            )
        except ModelNotReadyError as exc:
            return api._responses_error(
                503,
                f"Model is loading, please retry later: {exc}",
                headers={"Retry-After": "30"},
            )
        except Exception as exc:
            logger.error(exc, exc_info=True)
            await api._report_error_event(model_uid, str(exc))
            if isinstance(exc, ValueError):
                mark_inference_rejection(request, "describe_model")
                return api._responses_error(400, str(exc))
            return api._responses_error(500, str(exc))

        capability = desc.get("reasoning_effort")
        try:
            if capability:
                kwargs = normalize_reasoning_controls(
                    kwargs, ReasoningEffortConfig.parse_obj(capability)
                )
            else:
                kwargs.pop("reasoning_effort", None)
        except (ValueError, TypeError) as exc:
            mark_inference_rejection(request, "reasoning_controls")
            return api._responses_error(400, str(exc), param="reasoning.effort")
    raw_kwargs = dict(kwargs)
    preflight = await _preflight_responses_forced_tools(
        api, request, model, model_uid, kwargs
    )
    if isinstance(preflight, JSONResponse):
        return preflight
    if preflight is not None:
        kwargs = preflight
        if "chat_template_kwargs" in kwargs:
            raw_kwargs["chat_template_kwargs"] = kwargs["chat_template_kwargs"]

    model_request_id = uuid.uuid4().hex
    if not req.stream:
        model_call_kwargs: Dict[str, Any] = {"raw_params": raw_kwargs}

        async def generate_response() -> Response:
            data = await model.chat(messages, kwargs, **model_call_kwargs)
            if isinstance(data, bytes):
                data = data.decode("utf-8")
            chat = json.loads(data) if isinstance(data, str) else data
            return JSONResponse(content=chat_to_response(chat, req))

        try:
            if hasattr(model, "is_vllm_backend") and await model.is_vllm_backend():
                # Name the engine request so that a disconnect can abort it.
                model_call_kwargs["request_id"] = model_request_id
                return await streaming._run_non_streaming_request(
                    request,
                    model,
                    model_request_id,
                    "responses",
                    generate_response(),
                )
            return await generate_response()
        except RequestIdConflictError as exc:
            return api._responses_model_error(exc)
        except Exception as exc:
            model_error = await api._get_model_last_error(model.uid, exc)
            logger.error(model_error, exc_info=True)
            await api._report_error_event(model_uid, str(model_error))
            return api._responses_model_error(model_error)

    try:
        iterator = await model.chat(
            messages, kwargs, raw_params=raw_kwargs, request_id=model_request_id
        )
    except RequestIdConflictError as exc:
        return api._responses_model_error(exc)
    except Exception as exc:
        model_error = await api._get_model_last_error(model.uid, exc)
        logger.error(model_error, exc_info=True)
        await api._report_error_event(model_uid, str(model_error))
        return api._responses_model_error(model_error)

    abort_controller = streaming._SSERequestAbortController(
        model, model_request_id, request, "responses", abort_timeout=5
    )
    abort_controller.bind_model_iterator(iterator)
    model_chunks: Optional[AsyncIterator[Any]] = None
    completed = False
    cleanup_task: asyncio.Task[None] | None = None

    # Also run as the response's background task: a client that disconnects
    # before the body starts never enters the generator's finally block.
    async def release_resources() -> None:
        nonlocal cleanup_task
        if cleanup_task is None:
            cleanup_task = asyncio.create_task(
                streaming._cleanup_model_stream(
                    abort_controller=abort_controller,
                    interrupted=not completed,
                    observed_iterator=(
                        model_chunks if model_chunks is not None else iterator
                    ),
                    model_iterator=iterator,
                    model=model,
                    request_id=model_request_id,
                    kind="responses",
                )
            )
        cancellation = None
        with anyio.CancelScope(shield=True):
            while True:
                try:
                    await asyncio.shield(cleanup_task)
                    break
                except asyncio.CancelledError as exc:
                    cancellation = exc
                    if cleanup_task.cancelled():
                        break
        if cancellation is not None:
            raise cancellation

    async def physical_chunks() -> AsyncIterator[Dict[str, Any]]:
        nonlocal model_chunks, completed
        abort_controller.bind_stream_task()
        reporter = get_stream_outcome_reporter(request)
        model_chunks = observe_stream(
            iterator, reporter, failure_origin=FailureOrigin.MODEL_GENERATOR
        )
        protocol_chunks = observe_stream(
            streaming._iter_model_openai_chunks(model_chunks),
            reporter,
            failure_origin=FailureOrigin.PROTOCOL,
        )
        try:
            async for chunk in protocol_chunks:
                yield chunk
            completed = True
            abort_controller.mark_completed()
        except asyncio.CancelledError as exc:
            report_client_disconnect(request, exc)
            raise
        except Exception as exc:
            report_stream_failure(request, exc, FailureOrigin.MODEL_GENERATOR)
            model_error = await api._get_model_last_error(model.uid, exc)
            logger.exception("Responses physical model stream failed")
            await api._report_error_event(model_uid, str(model_error))
            yield {"error": api._model_request_error_detail(model_error) or model_error}
        finally:
            await release_resources()

    async def handle_disconnect(message: Dict[str, Any]) -> None:
        try:
            await abort_controller.handle_disconnect(message)
        finally:
            await release_resources()

    body_iterator = observe_stream(
        responses_stream_events(physical_chunks(), req),
        get_stream_outcome_reporter(request),
        failure_origin=FailureOrigin.PROTOCOL,
    )
    response = EventSourceResponse(
        body_iterator,
        ping=XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
        background=BackgroundTask(release_resources),
    )
    abort_controller.bind_body_iterator(body_iterator)
    streaming._observe_sse_disconnect(response, handle_disconnect)
    return response


async def _create_response_via_token_router(
    api: APIHost,
    request: Request,
    req: ResponsesRequest,
    runtime: Dict[str, Any],
) -> Response:
    if not runtime.get("available"):
        return api._responses_error(
            503,
            f"No ready Token Router runtime is available for virtual model {req.model}",
            headers={"Retry-After": "1"},
        )
    try:
        upstream_response, _ = await api._open_token_router_chat_completion(
            request, req.chat_body, runtime, forward_external_credential=False
        )
    except httpx.HTTPError:
        logger.exception(
            "Responses Token Router connection failed: virtual_model_uid=%s",
            req.model,
        )
        return api._responses_error(
            502,
            "Token Router runtime is temporarily unavailable",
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
        message = error.get("message") if isinstance(error, dict) else str(error)
        return api._responses_error(
            upstream_response.status_code,
            message or "Token Router request failed",
            headers={"Retry-After": retry_after} if retry_after else None,
        )

    if not req.stream:
        try:
            chat = json.loads(await upstream_response.aread())
            return JSONResponse(content=chat_to_response(chat, req))
        except json.JSONDecodeError as exc:
            logger.error("Invalid Token Router response: %s", exc)
            return api._responses_error(502, str(exc))
        finally:
            await upstream_response.aclose()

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
            logger.exception("Responses Token Router stream failed")
            yield {"error": exc}
        finally:
            await release_resources()

    return EventSourceResponse(
        observe_stream(
            responses_stream_events(router_chunks(), req),
            get_stream_outcome_reporter(request),
            failure_origin=FailureOrigin.PROTOCOL,
        ),
        ping=XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
        background=BackgroundTask(release_resources),
    )
