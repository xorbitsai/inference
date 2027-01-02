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

"""Chat completions, local placement and inference dispatch."""

import asyncio
import hashlib
import json
import logging
import uuid
from contextlib import AsyncExitStack
from typing import Any, Awaitable, Callable, Dict, Optional

import anyio
import xoscar as xo
from fastapi import HTTPException, Request, Response
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from ... import inference_diagnostics
from ...constants import (
    XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
    xl_prefill_reselect_enabled,
)
from ...core.agent_telemetry import CacheResume, is_otel_initialized
from ...core.assistant_settings import ASSISTANT_RELAUNCH_MODEL
from ...core.exceptions import (
    AssistantModelUnavailableError,
    InvalidModelRequestError,
    ModelNotReadyError,
    PrefillRedirect,
    RequestIdConflictError,
)
from ...core.model_runtime import check_assistant_chat_admission
from ...core.replica_capabilities import routing_options
from ...core.rpc_context import correlate_model_ref
from ...request_priority import CHAT_PRIORITY_HINT, is_interactive_priority_hint
from ...types import CreateChatCompletion, max_tokens_field
from .. import streaming
from ..dependencies import APIHost, _request_credential, get_model
from ..gateway import (
    RoutedChat,
    _normalize_token_router_chat_payload,
    forward_external_chat,
    forward_token_router_chat,
)
from ..model_request_logging import (
    InferenceRequestRejected,
    get_current_model_request_id,
)
from ..openai_stream_usage import null_choice_usage, nulls_choice_usage
from ..protocols.openai_chat import expand_chat_pdfs
from ..streaming_outcome import (
    FailureOrigin,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
    report_stream_failure,
)
from ..utils import require_chat_model
from .llm import (
    _apply_multiple_choice_count,
    _cache_session_tag,
    _count_multimodal_items,
    _is_vllm_reasoning_backend,
    _load_reasoning_preflight,
    _needs_vllm_forced_tool_preflight,
    _parse_llm_request,
    _read_llm_request_body,
    _reject_duplex_only_completion,
    _reject_unknown_lora,
    _run_inference_admission,
    _supports_execution_handle,
)

logger = logging.getLogger("xinference.api.restful_api")


_PREFILL_CLEANUPS: set[asyncio.Task] = set()


async def _release_chat_reservation(model, reservation_id: str) -> None:
    with anyio.CancelScope(shield=True):
        try:
            await xo.wait_for(model.release_chat_reservation(reservation_id), timeout=1)
        except Exception:
            logger.debug("Chat reservation cleanup failed", exc_info=True)


_CHAT_PREFIX_SAMPLES = (8192, 16384, 32768)


def _plain_chat_text(message: dict) -> bool:
    if not isinstance(message, dict):
        return False
    if message.get("role") not in ("user", "system", "developer", "assistant") or (
        message.get("tool_calls")
        or message.get("function_call")
        or message.get("audio")
    ):
        return False
    content = message.get("content")
    return isinstance(content, str) or (
        isinstance(content, list)
        and bool(content)
        and all(
            isinstance(part, dict)
            and part.keys() == {"type", "text"}
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            for part in content
        )
    )


def _chat_prefix_hint(
    request: Request, messages: Optional[list], config: dict
) -> Optional[str]:
    """Group long text prompts for placement only. Engines own actual KV keys."""
    if (
        not messages
        or config.get("lora_name")
        or config.get("truncate_prompt_tokens") is not None
    ):
        return None
    # Use an ordered, bounded sample of the leading instructions, tools and
    # text. Never fetch media, render templates or tokenize in the API process.
    leading = []
    for message in messages[:2]:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and len(content) == 1:
            part = content[0]
            if isinstance(part, dict) and part.get("type") == "text":
                content = part.get("text")
        if not isinstance(content, str):
            return None
        leading.append((message.get("role"), content[: _CHAT_PREFIX_SAMPLES[-1]]))
    if (
        not config.get("tools")
        and sum(len(text) for _, text in leading) < _CHAT_PREFIX_SAMPLES[0] // 4
    ):
        return None
    instructions = leading.pop(0) if leading[0][0] in ("system", "developer") else None
    sample = bytearray()
    try:
        parts = [instructions, config.get("tools"), leading]
        for chunk in json.JSONEncoder(ensure_ascii=False).iterencode(parts):
            remaining = _CHAT_PREFIX_SAMPLES[-1] - len(sample)
            sample.extend(chunk[:remaining].encode()[:remaining])
            if len(sample) == _CHAT_PREFIX_SAMPLES[-1]:
                break
    except (TypeError, ValueError, RecursionError):
        return None  # Unsupported tool metadata cannot prevent a normal request.

    if len(sample) < _CHAT_PREFIX_SAMPLES[0]:
        return None
    # Keep the original digest first so shorter, overlapping prefixes still match.
    scope = json.dumps([_request_credential(request), config.get("cache_salt")])
    digest = hashlib.sha256(scope.encode())
    levels = []
    start = 0
    for end in _CHAT_PREFIX_SAMPLES:
        if len(sample) < end:
            break
        digest.update(memoryview(sample)[start:end])
        levels.append(digest.hexdigest())
        start = end
    return "".join(levels)


def _coerce_chat_template_kwargs(value: Any) -> dict:
    if not value:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    if isinstance(value, dict):
        return dict(value)
    return {}


async def create_chat_completion(api: APIHost, request: Request) -> Response:
    """
    Create a chat completion.

    Returns a chat completion for the supplied messages.
    """
    async with AsyncExitStack() as reservations:
        return await api._create_chat_completion(request, reservations)


async def _create_chat_completion(
    api: APIHost,
    request: Request,
    reservations: AsyncExitStack,
    *,
    resolve_model: Optional[Callable[[str], Awaitable[str]]] = None,
    minimum_context_window: Optional[int] = None,
    expected_assistant_setup_id: Optional[str] = None,
) -> Response:
    raw_body = await _read_llm_request_body(request)
    template_kwargs = raw_body.get("chat_template_kwargs")
    # Pydantic accepts raw lists of pairs, including the empty list.
    if template_kwargs is not None and not isinstance(template_kwargs, list):
        if isinstance(template_kwargs, str):
            try:
                template_kwargs = json.loads(template_kwargs)
            except (ValueError, RecursionError) as exc:
                raise InferenceRequestRejected(
                    400, str(exc), reason="chat_template_kwargs"
                ) from exc
        if not isinstance(template_kwargs, dict):
            raise InferenceRequestRejected(
                400,
                "chat_template_kwargs must be an object",
                reason="chat_template_kwargs",
            )
    routing_key = raw_body.pop("routing_key", None)
    cache_session = raw_body.pop("cache_session", None)
    priority_hint = raw_body.pop(CHAT_PRIORITY_HINT, None)
    body = _parse_llm_request(CreateChatCompletion, raw_body)
    # Keep the original OpenAI parameters for external targets. The local
    # path adds engine-specific fields such as max_tokens and template kwargs.
    provider = None
    external_uid = resolve_model is None and body.model.startswith("external:")
    if external_uid:
        api._check_model_access(request, body.model, "LLM")
        provider = (await api._gateway_targets(body.model)).get(body.model)
    gateway_payload = raw_body
    if provider is None:
        raw_body = _normalize_token_router_chat_payload(raw_body)
    exclude = {
        "prompt",
        "model",
        "n",
        "messages",
        "logit_bias",
        "logit_bias_type",
        "user",
        "max_completion_tokens",
    }

    raw_kwargs = {k: v for k, v in raw_body.items() if k not in exclude}
    kwargs = body.dict(exclude_unset=True, exclude=exclude)
    # pydantic validates the OpenAI ``Iterable[...]`` tools field lazily:
    # ``body.tools`` and the dumped value share one single-use iterator.
    # Materialize it once and use only ``kwargs`` from here on.
    if kwargs.get("tools") is not None:
        kwargs["tools"] = list(kwargs["tools"])
    has_tools = bool(kwargs.get("tools"))
    request_id = str(kwargs.get("request_id") or uuid.uuid4().hex)

    enable_thinking = raw_body.get("enable_thinking")
    if enable_thinking is None:
        extra_body = raw_body.get("extra_body")
        if isinstance(extra_body, dict):
            enable_thinking = extra_body.get("enable_thinking")
    if isinstance(enable_thinking, bool):
        raw_kwargs.pop("enable_thinking", None)
        chat_template_kwargs = raw_kwargs.get("chat_template_kwargs") or {}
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
        raw_kwargs["chat_template_kwargs"] = chat_template_kwargs
        kwargs["chat_template_kwargs"] = chat_template_kwargs

    # guided_decoding params
    kwargs.update(api.extract_guided_params(raw_body=raw_body))

    # TODO: Decide if this default value override is necessary #1061
    if body.max_tokens is None:
        kwargs["max_tokens"] = max_tokens_field.default

    if body.max_completion_tokens is not None:
        kwargs["max_tokens"] = body.max_completion_tokens

    messages = body.messages and list(body.messages) or None

    if not messages:
        raise InferenceRequestRejected(
            400,
            "Invalid input. Please specify the prompt.",
            reason="empty_messages",
        )

    has_tool_message = messages[-1].get("role") == "tool"
    model_uid = body.model
    if resolve_model is not None:
        model_uid = await resolve_model(model_uid)
    api._set_trace_model(model_uid)
    api._set_trace_model_type("llm")
    if resolve_model is None and not external_uid:
        api._check_model_access(request, model_uid, "LLM")
    admission_response = await _run_inference_admission(request, model_uid)
    if admission_response is not None:
        return admission_response
    if provider is not None:
        return await forward_external_chat(
            api, request, model_uid, gateway_payload, provider, stream=bool(body.stream)
        )
    route = None
    if resolve_model is None and model_uid.startswith("routed:"):
        route = await RoutedChat.lookup(
            api, request, model_uid, gateway_payload, stream=bool(body.stream)
        )
    # Resolve extension-provided isolation once for all candidates.
    api._apply_cache_salt(request, raw_body, kwargs, raw_kwargs, gateway_payload)
    if routing_key is not None:
        if (
            not isinstance(routing_key, str)
            or len(routing_key) > 128
            or not routing_key.strip()
        ):
            raise InferenceRequestRejected(
                400,
                "routing_key must be a non-blank string of at most 128 characters",
                reason="invalid_routing_key",
            )
        scope = json.dumps([_request_credential(request), routing_key])
        routing_key = hashlib.sha256(scope.encode()).hexdigest()

    if route is not None:
        target = await route.next_target(api, request)
        if isinstance(target, Response):
            return target
        model_uid = target
    # Ordered fallback may still reach a provider that accepts logit_bias.
    # Keep the early rejection for direct local calls and local_first.
    if body.logit_bias is not None and (
        route is None or route.model.strategy != "fallback"
    ):
        raise HTTPException(status_code=501, detail="Not implemented")
    try:
        expanded_messages = await expand_chat_pdfs(messages)
    except ValueError as exc:
        raise InferenceRequestRejected(
            400, str(exc), reason="invalid_pdf_input"
        ) from exc
    has_pdf = expanded_messages is not messages
    if has_pdf:
        messages = raw_body["messages"] = expanded_messages

    supervisor_ref = await api._get_supervisor_ref()
    if api._token_router_enabled and route is None:
        runtime = await supervisor_ref.resolve_token_router_runtime(model_uid)
        if runtime is not None:
            return await forward_token_router_chat(
                api,
                request,
                model_uid,
                raw_body,
                runtime,
                require_assistant_admission=(
                    minimum_context_window is not None
                    or expected_assistant_setup_id is not None
                ),
            )

    from ...model.llm.xavier.cache_lifecycle import CACHE_SESSION_ARG

    for config in (kwargs, raw_kwargs):
        config.pop(CACHE_SESSION_ARG, None)
        config.pop("allow_prefill_reselect", None)
        config.pop("_chat_reservation_id", None)
        config.pop("_prefill_route", None)
    reserved = False
    allow_reselect = False
    interactive = kwargs.get("priority") is None and is_interactive_priority_hint(
        priority_hint
    )
    # Long prompts can share a prefix across independent requests. Only
    # an explicit routing key establishes session affinity.
    prefix = None
    if not interactive and kwargs.get("priority") is None:
        prefix = _chat_prefix_hint(request, messages, kwargs)

    async def release_prefill(uid: str, key: str, reservation_id: str) -> None:
        try:
            await xo.wait_for(
                supervisor_ref.finish_chat_prefill.tell(uid, key, reservation_id),
                timeout=0.05,
            )
        except Exception:
            logger.debug("Could not release prefill hint", exc_info=True)

    def finish_prefill() -> None:
        nonlocal prefix
        if prefix is None:
            return
        # Keep the bounded notification off the first chunk's critical path.
        task = asyncio.create_task(release_prefill(model_uid, prefix, reservation_id))
        prefix = None
        _PREFILL_CLEANUPS.add(task)
        task.add_done_callback(_PREFILL_CLEANUPS.discard)

    constraints = routing_options(kwargs, n=body.n, messages=messages)
    placement = routing_key is not None or interactive or prefix is not None
    prefix_hint = prefix
    reservation_id: str = ""

    async def select_local(
        model_uid: str, allow_fallback: bool
    ) -> Optional[tuple[Any, bool, Optional[tuple[bool, dict]]]]:
        """Return None only when it is safe to try another target before dispatch."""
        nonlocal prefix, reservation_id, allow_reselect
        prefix = prefix_hint
        candidate = route.trace.attempts[-1] if route else None
        check_capacity = (
            allow_fallback and route is not None and route.model.fallback_on_overload
        )
        routed_metadata = None
        routing_request: Dict[str, Any] = {
            "interactive": interactive,
            **constraints,
        }
        if inference_diagnostics.ENABLED:
            routing_request["diagnostic_id"] = inference_diagnostics.chat_inference_id(
                request_id
            )
        # Reuse normalized, tenant-scoped prompt settings. Bulk prefill
        # requests with explicit priority keep their requested placement.
        if placement and not interactive and not kwargs.get("priority"):
            routing_request.update(messages=messages, config=kwargs)
            if prefix is not None:
                routing_request["prefix_hint"] = prefix
                routing_request["return_prefill_status"] = True
                if (
                    xl_prefill_reselect_enabled()
                    and routing_key is None
                    and cache_session is None
                    and resolve_model is None
                    and minimum_context_window is None
                    and expected_assistant_setup_id is None
                    and not has_tools
                    and not raw_kwargs.get("functions")
                    and not has_pdf
                    and getattr(body, "n", None) in (None, 1)
                    and messages is not None
                    and all(_plain_chat_text(m) for m in messages)
                ):
                    routing_request["allow_prefill_reselect"] = True
        if allow_fallback:
            routing_request["allow_missing"] = True
        if check_capacity:
            routing_request["check_capacity"] = True
        for attempt in range(2):
            reservation_id = uuid.uuid4().hex
            try:
                model, reserved, owns_prefill = await require_chat_model(
                    api._get_supervisor_ref,
                    model_uid,
                    api._report_error_event,
                    routing_key=routing_key,
                    reservation_id=reservation_id,
                    routing_request=(
                        routing_request
                        if interactive
                        or constraints
                        or allow_fallback
                        or "messages" in routing_request
                        else None
                    ),
                )
            except HTTPException as exc:
                # Only missing or not-yet-ready models permit fallback.
                # Never replay a dispatch, even if no output has arrived yet.
                missing = (
                    isinstance(exc, InferenceRequestRejected)
                    and exc.reason == "model_not_found"
                )
                if candidate is not None:
                    if isinstance(exc.__cause__, ModelNotReadyError):
                        candidate.result = "not_ready"
                    elif missing:
                        candidate.result = "lookup_failed"
                if not allow_fallback:
                    raise
                if missing:
                    # Negative cache hits and other lookup ValueErrors also
                    # map to 404. Confirm absence before sending data off host.
                    if model_uid in await supervisor_ref.list_models():
                        if isinstance(exc.__cause__, ValueError):
                            logger.error(str(exc.__cause__), exc_info=True)
                            await api._report_error_event(model_uid, str(exc.__cause__))
                        raise
                    if candidate is not None:
                        candidate.result = "not_found"
                elif not isinstance(exc.__cause__, ModelNotReadyError):
                    raise
                return None
            if check_capacity and not reserved:
                try:
                    async with asyncio.timeout(1):
                        available = await model.can_accept_chat_request()
                except (AttributeError, TimeoutError):
                    # Older or slow actors can still handle local inference.
                    # Only an explicit capacity refusal permits egress.
                    available = None
                if available is False:
                    if candidate is not None:
                        candidate.result = "overloaded"
                    return None
            if not owns_prefill:
                prefix = None
            if reserved:
                reservations.push_async_callback(
                    _release_chat_reservation, model, reservation_id
                )
                if prefix is not None:
                    reservations.callback(finish_prefill)

            if not allow_fallback:
                break
            try:
                # Check the actual actor before dispatch. A description
                # from a sibling cannot make a departed actor usable.
                routed_metadata = (
                    await model.is_vllm_backend(),
                    await supervisor_ref.describe_model(
                        model_uid, selected_replica_uid=model.uid.decode()
                    ),
                )
                break
            except ModelNotReadyError:
                await reservations.aclose()
                if attempt == 0:
                    # Give a live sibling one chance, without reusing
                    # the first selection's prefill ownership.
                    routing_request.pop("prefix_hint", None)
                    routing_request.pop("return_prefill_status", None)
                    routing_request.pop("allow_prefill_reselect", None)
                    continue
                if candidate is not None:
                    candidate.result = "not_ready"
            except ValueError as exc:
                if model_uid in await supervisor_ref.list_models():
                    if candidate is not None:
                        candidate.result = "lookup_failed"
                    logger.error(str(exc), exc_info=True)
                    await api._report_error_event(model_uid, str(exc))
                    raise InferenceRequestRejected(
                        400, str(exc), reason="describe_model"
                    ) from exc
                await reservations.aclose()
                if candidate is not None:
                    candidate.result = "not_found"
            except Exception as exc:
                logger.error(str(exc), exc_info=True)
                await api._report_error_event(model_uid, str(exc))
                raise HTTPException(500, "Cannot read local model metadata") from exc
            return None
        # Only the selected replica's request can authorize a prefill handoff.
        allow_reselect = routing_request.get("allow_prefill_reselect") is True
        # Preserve the selected target even if a later preflight check fails.
        if candidate is not None:
            candidate.result = "selected"
        return model, reserved, routed_metadata

    routed_metadata = None
    if placement or route is not None:
        while True:
            if (
                route is not None
                and await supervisor_ref.resolve_token_router_runtime(model_uid)
                is not None
            ):
                raise HTTPException(409, "Routed target must be a local chat model")
            selected = await select_local(
                model_uid, route is not None and route.has_next
            )
            if selected is not None:
                # An unsupported option must never cause external dispatch.
                if body.logit_bias is not None:
                    raise HTTPException(501, "Local chat does not support logit_bias")
                model, reserved, routed_metadata = selected
                break
            assert route is not None
            target = await route.next_target(api, request)
            if isinstance(target, Response):
                return target
            model_uid = target
    else:
        model = await get_model(api, model_uid, options=constraints)
    if minimum_context_window is not None or expected_assistant_setup_id is not None:
        try:
            # The serving actor checks context again after chat admission
            # pins the generation that will actually handle the request.
            await xo.wait_for(
                check_assistant_chat_admission(model, model_uid), timeout=3
            )
        except AttributeError as admission_error:
            raise HTTPException(503, ASSISTANT_RELAUNCH_MODEL) from admission_error
        except Exception as admission_error:
            logger.debug("Assistant chat admission check failed", exc_info=True)
            raise HTTPException(
                503, "The selected assistant model is not ready."
            ) from admission_error
    is_vllm_backend = (
        routed_metadata[0]
        if routed_metadata is not None
        else await model.is_vllm_backend()
    )
    resume = None
    if cache_session is not None:
        tag = _cache_session_tag(request, cache_session)
        update = tag.to_dict()
        if is_otel_initialized():
            update["report_resume"] = True
        if inference_diagnostics.ENABLED:
            update["diagnostic_id"] = inference_diagnostics.chat_inference_id(
                request_id
            )
        try:
            arrival = await asyncio.wait_for(
                supervisor_ref.update_cache_session(model_uid, update),
                timeout=1,
            )
        except Exception:
            logger.debug("Agent cache hint unavailable; continuing chat", exc_info=True)
        else:
            if update.get("report_resume") and arrival in (
                "early",
                "within",
                "late",
                "untimed",
            ):
                resume = CacheResume(arrival)
            for config in (kwargs, raw_kwargs):
                config[CACHE_SESSION_ARG] = tag
    model_call_kwargs: Dict[str, Any] = {
        "raw_params": raw_kwargs,
        "request_id": request_id,
    }
    reservation_options = {"_chat_reservation_id": reservation_id} if reserved else {}
    model_call_kwargs.update(reservation_options)
    if minimum_context_window is not None:
        model_call_kwargs["_minimum_context_window"] = minimum_context_window
    if expected_assistant_setup_id is not None:
        model_call_kwargs["_expected_assistant_setup_id"] = expected_assistant_setup_id
    execution_handle = getattr(request.state, "inference_execution_handle", None)
    if execution_handle is not None and await _supports_execution_handle(model):
        model_call_kwargs["inference_execution_handle"] = execution_handle
    if is_vllm_backend:
        kwargs.pop("request_id", None)
        raw_kwargs.pop("request_id", None)

    try:
        try:
            if routed_metadata is not None:
                desc = routed_metadata[1]
            else:
                desc = await supervisor_ref.describe_model(
                    model_uid, selected_replica_uid=model.uid.decode()
                )
        except ModelNotReadyError:
            if (
                has_tools
                or has_tool_message
                or (routing_key is None and not interactive)
            ):
                raise
            # Scaling may remove the selected replica after lookup. Model
            # metadata is still available from another live replica.
            desc = await supervisor_ref.describe_model(model_uid)
    except ModelNotReadyError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model is loading, please retry later: {e}",
            headers={"Retry-After": "30"},
        )
    except ValueError as ve:
        logger.error(str(ve), exc_info=True)
        await api._report_error_event(model_uid, str(ve))
        raise InferenceRequestRejected(400, str(ve), reason="describe_model") from ve
    except Exception as e:
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        raise HTTPException(status_code=500, detail=str(e))

    _reject_duplex_only_completion(desc)
    from ...model.llm.reasoning_controls import (
        TEMPLATE_THINKING_BUDGET_FAMILIES,
        ReasoningEffortConfig,
        has_reasoning_controls,
        normalize_reasoning_controls,
    )
    from ...model.llm.utils import ChatModelMixin, supports_chat_tools

    try:
        controls_requested = has_reasoning_controls(raw_kwargs)
        if controls_requested:
            capability = desc.get("reasoning_effort")
            control_config = dict(kwargs)
            for key in (
                "reasoning_effort",
                "thinking_budget",
                "chat_template_kwargs",
            ):
                if key in raw_kwargs:
                    control_config[key] = raw_kwargs[key]
            kwargs = normalize_reasoning_controls(
                control_config,
                ReasoningEffortConfig.parse_obj(capability) if capability else None,
                template_zero_budget=desc.get("model_family")
                in TEMPLATE_THINKING_BUDGET_FAMILIES,
            )
            raw_kwargs.pop("reasoning_effort", None)
            raw_kwargs.pop("thinking_budget", None)
            raw_kwargs["chat_template_kwargs"] = kwargs["chat_template_kwargs"]
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc))
    except (ValueError, TypeError) as exc:
        raise InferenceRequestRejected(
            400, str(exc), reason="reasoning_controls"
        ) from exc

    model_family = desc.get("model_family", "")
    _apply_multiple_choice_count(
        kwargs,
        getattr(body, "n", None),
        desc.get("model_engine"),
        is_vllm_backend,
        stream=bool(body.stream),
        tools=has_tools,
        supports_multiple_choices=desc.get("supports_multiple_choices"),
    )
    await _reject_unknown_lora(model, kwargs.get("lora_name"))

    supports_tools = desc.get("supports_chat_tools")
    if supports_tools is None:
        supports_tools = supports_chat_tools(model_family)
    if not supports_tools:
        if has_tools:
            raise InferenceRequestRejected(
                400,
                f"Model family {model_family} does not support tool calls",
                reason="tools_unsupported",
            )
        if has_tool_message:
            raise InferenceRequestRejected(
                400,
                f"Model family {model_family} does not support tool messages",
                reason="tool_messages_unsupported",
            )

    # Reject invalid Muse tools and response formats before opening the SSE response.
    if (model_family or desc.get("model_name")) == "Muse-Spark-Open":
        from ...model.llm.tool_parsers.muse_tool_parser import (
            validate_muse_response_format,
            validate_muse_tools,
        )

        try:
            validate_muse_tools(kwargs)
        except InvalidModelRequestError as exc:
            raise InferenceRequestRejected(
                400, str(exc), reason="invalid_tools"
            ) from exc

        try:
            validate_muse_response_format(dict(kwargs))
        except InvalidModelRequestError as exc:
            raise InferenceRequestRejected(
                400, str(exc), reason="invalid_response_format"
            ) from exc

    # Reject misplaced ``system`` messages before entering the worker for
    # models whose chat template requires system-first ordering (Qwen3
    # family: Ornith-1.0-35B / qwen3.5 / qwen3.6). Placed before
    # the stream/non-stream split so BOTH paths return a clean 400 instead
    # of the worker raising mid-render (non-stream 500 / stream 200+SSE).
    if desc.get("strict_system_first"):
        from ...model.llm.utils import MessageRoleOrderError, check_system_role_order

        try:
            check_system_role_order(messages or [])
        except MessageRoleOrderError as ve:
            raise InferenceRequestRejected(
                400, str(ve), reason="system_role_order"
            ) from ve

    # PDF pages reach the model as images, and a model without vision
    # turns list content into plain text, which drops them silently.
    if has_pdf and "vision" not in (desc.get("model_ability") or []):
        raise InferenceRequestRejected(
            400,
            "PDF input requires a model with vision support",
            reason="invalid_pdf_input",
        )

    raw_kwargs.pop("_mm_shadow_handle", None)
    media_counts = {
        item_type: _count_multimodal_items(messages or [], item_type)
        for item_type in ("image", "video", "audio")
    }
    preflight = None
    if is_vllm_backend and any(media_counts.values()):
        try:
            raw_preflight = await model.preflight_multimodal_request(
                messages, kwargs, **reservation_options
            )
            if isinstance(raw_preflight, (str, bytes)):
                try:
                    raw_preflight = json.loads(raw_preflight)
                except (TypeError, ValueError):
                    logger.error(
                        "Model returned an invalid multimodal preflight response."
                    )
                    raise HTTPException(
                        status_code=500,
                        detail="Multimodal request preflight failed.",
                    )
            if not isinstance(raw_preflight, dict):
                logger.error(
                    "Model returned a non-object multimodal preflight response."
                )
                raise HTTPException(
                    status_code=500,
                    detail="Multimodal request preflight failed.",
                )
            operation_error = api._get_model_operation_error(raw_preflight)
            if operation_error is not None:
                preflight = api._handle_structured_preflight_error(operation_error)
            else:
                preflight = raw_preflight
                if "_mm_shadow_handle" in preflight:
                    raw_kwargs["_mm_shadow_handle"] = preflight.pop("_mm_shadow_handle")
        except HTTPException:
            raise
        except Exception as exc:
            try:
                api.handle_request_limit_error(exc, sanitize=True)
            except HTTPException:
                raise
            if isinstance(exc, ValueError) or (
                type(exc).__module__ == "vllm.exceptions"
                and type(exc).__name__ == "VLLMValidationError"
            ):
                raise InferenceRequestRejected(
                    400,
                    "Invalid multimodal input or processing parameters.",
                    reason="multimodal_input",
                ) from exc
            logger.error(
                "Multimodal preflight is temporarily unavailable; rejecting "
                "the request before generation.",
                exc_info=True,
            )
            raise HTTPException(
                status_code=503,
                detail="Multimodal request preflight is temporarily unavailable.",
            )

    limits = preflight.get("limits") if isinstance(preflight, dict) else None
    for item_type, limit in (limits if isinstance(limits, dict) else {}).items():
        if type(limit) is not int or limit < 0:
            continue
        count = media_counts.get(item_type, 0)
        if count > limit:
            raise InferenceRequestRejected(
                400,
                (
                    f"At most {limit} {item_type}(s) may be provided in one prompt; "
                    f"received {count}."
                ),
                reason="multimodal_limit",
            )
    if isinstance(preflight, dict):
        effective_max_tokens = preflight.get("effective_max_tokens")
        if type(effective_max_tokens) is int and effective_max_tokens > 0:
            requested_max_tokens = kwargs.get("max_tokens")
            if type(requested_max_tokens) is int and requested_max_tokens > 0:
                effective_max_tokens = min(requested_max_tokens, effective_max_tokens)
            kwargs["max_tokens"] = effective_max_tokens
            raw_kwargs["max_tokens"] = effective_max_tokens
            logger.debug(
                "vLLM multimodal preflight mode=%s input_tokens=%s "
                "max_model_len=%s requested_max_tokens=%s "
                "effective_max_tokens=%s counts=%s",
                preflight.get("mode"),
                preflight.get("input_tokens"),
                preflight.get("max_model_len"),
                requested_max_tokens,
                effective_max_tokens,
                media_counts,
            )

    from ...model.llm.tool_controls import is_forced_tool_choice

    hy4_sglang = (
        (model_family or desc.get("model_name")) == "Hy4"
        and (desc.get("model_engine") or "").lower() == "sglang"
        and (
            is_forced_tool_choice(kwargs)
            or (kwargs.get("response_format") or {}).get("type")
            in ("json_object", "json_schema")
        )
    )
    if (
        hy4_sglang
        or _needs_vllm_forced_tool_preflight(desc, kwargs, is_vllm_backend)
        or (
            controls_requested
            and (kwargs.get("chat_template_kwargs") or {}).get("thinking_budget")
            is not None
        )
        or (
            _is_vllm_reasoning_backend(desc, is_vllm_backend)
            and ChatModelMixin.get_json_schema_thinking_context(kwargs, model_family)
            is not None
        )
    ):
        try:
            preflight_config = kwargs
            if hy4_sglang:
                # Only an assistant continuation can override the template default.
                assistant = (
                    messages[-1]
                    if messages and messages[-1].get("role") == "assistant"
                    else None
                )
                preflight_config = {**kwargs, "_hy4_preflight_assistant": assistant}
            prepared = _load_reasoning_preflight(
                await model.prepare_reasoning_request(
                    preflight_config, **reservation_options
                )
            )
            if hy4_sglang:
                prepared.pop("_hy4_preflight_assistant", None)
            if "error" in prepared:
                error = prepared["error"]
                raise InferenceRequestRejected(
                    error["status"],
                    error["message"],
                    reason="reasoning_preflight",
                )
        except HTTPException:
            raise
        except ModelNotReadyError as exc:
            raise HTTPException(
                503,
                "Model is loading, please retry later",
                headers={"Retry-After": "30"},
            ) from exc
        except Exception as exc:
            api.handle_request_limit_error(exc, sanitize=True)
            logger.exception("Reasoning request preflight failed")
            raise HTTPException(
                503, "Reasoning request preflight is temporarily unavailable"
            ) from exc
        kwargs = prepared
        # A retained older model actor may omit the key when the request
        # sets no template kwargs.
        if "chat_template_kwargs" in kwargs:
            raw_kwargs["chat_template_kwargs"] = kwargs["chat_template_kwargs"]

    if "skip_special_tokens" in raw_kwargs and is_vllm_backend:
        kwargs["skip_special_tokens"] = raw_kwargs["skip_special_tokens"]
    if is_interactive_priority_hint(priority_hint):
        # Older ModelActors discard raw_params. Only the selected actor
        # translates a hint, after checking its own scheduling support.
        raw_kwargs[CHAT_PRIORITY_HINT] = priority_hint

    allow_reselect = allow_reselect and reserved and is_vllm_backend

    abort_controller: streaming._SSERequestAbortController

    async def reselect(
        redirect: PrefillRedirect,
        stack: AsyncExitStack,
        previous=None,
        emitted=False,
    ) -> None:
        nonlocal model, allow_reselect
        target, ticket = redirect.model, redirect.reservation_id
        accepted = (
            allow_reselect
            and not emitted
            and target.uid != model.uid
            and ticket.startswith("pr-")
        )
        if accepted:
            # Only a source which consumed its original reservation and
            # withdrew the local waiter can issue this handoff.
            stack.pop_all()
            finish_prefill()
        stack.push_async_callback(_release_chat_reservation, target, ticket)
        if previous is not None:
            await streaming._cleanup_model_stream(
                abort_controller=abort_controller,
                interrupted=False,
                observed_iterator=None,
                model_iterator=previous,
                model=model,
                request_id=request_id,
                kind="chat",
            )
        if not accepted:
            raise RuntimeError("Unexpected prefill redirect") from None
        allow_reselect = False
        target = correlate_model_ref(target, get_current_model_request_id())
        abort_controller.rebind_before_submit(target)
        model = target
        model_call_kwargs["_chat_reservation_id"] = ticket
        if body.stream:
            abort_controller.bind_pending_stream(raw_kwargs)

    if body.stream:
        abort_controller = streaming._SSERequestAbortController(
            model, request_id, request, "chat"
        )
        if is_vllm_backend:
            abort_controller.bind_pending_stream(raw_kwargs)
        null_usage = nulls_choice_usage(raw_body)

        stream_reservations: AsyncExitStack

        async def release_stream_reservation() -> None:
            await stream_reservations.aclose()

        async def stream_results():
            abort_controller.bind_stream_task()
            iterator = None
            observed_iterator = None
            completed = False

            async def open_stream():
                nonlocal iterator
                iterator = await model.chat(messages, kwargs, **model_call_kwargs)
                # Admission consumed the reservation before returning the iterator.
                stream_reservations.pop_all()
                abort_controller.bind_model_iterator(iterator)
                return streaming._model_stream_source(iterator)

            async def read_with_reselect():
                # vLLM queues lazily on the first iterator read. Keep the
                # pre-submit signal inside the stream outcome observer.
                nonlocal iterator
                emitted = False
                while True:
                    try:
                        source = await open_stream()
                        try:
                            async for chunk in source:
                                emitted = True
                                yield chunk
                        finally:
                            close = getattr(source, "aclose", None)
                            if close is not None:
                                await close()
                        return
                    except PrefillRedirect as redirect:
                        previous, iterator = iterator, None
                        await reselect(redirect, stream_reservations, previous, emitted)

            try:
                observed_iterator = observe_stream(
                    read_with_reselect() if allow_reselect else await open_stream(),
                    get_stream_outcome_reporter(request),
                    failure_origin=FailureOrigin.MODEL_GENERATOR,
                )
                async for item in observed_iterator:
                    if prefix is not None:
                        finish_prefill()
                    if resume is not None:
                        resume.observe(item)
                    yield null_choice_usage(item) if null_usage else item
                if resume is not None:
                    resume.finish()
                completed = True
                abort_controller.mark_completed()
                yield "[DONE]"
            except RequestIdConflictError as ex:
                if iterator is None:
                    abort_controller.mark_completed()
                report_stream_failure(request, ex, FailureOrigin.MODEL_GENERATOR)
                yield dict(data=json.dumps({"error": ex.client_message}))
                return
            except AssistantModelUnavailableError as ex:
                if iterator is None:
                    abort_controller.mark_completed()
                report_stream_failure(request, ex, FailureOrigin.MODEL_GENERATOR)
                yield dict(data=json.dumps({"error": ex.detail}))
                return
            # Note that asyncio.CancelledError does not inherit from Exception.
            # When the user uses ctrl+c to cancel the streaming chat, asyncio.CancelledError would be triggered.
            # See https://github.com/sysid/sse-starlette/blob/main/examples/example.py#L48
            except asyncio.CancelledError as exc:
                report_client_disconnect(request, exc)
                logger.info(
                    f"Disconnected from client (via refresh/close) {request.client} during chat."
                )
                await abort_controller.abort()
                # See https://github.com/sysid/sse-starlette/blob/main/examples/error_handling.py#L13
                # Use return to stop the generator from continuing.
                # TODO: Cannot yield here. Yield here would leads to error for the next streaming request.
                return
            except Exception as ex:
                if iterator is None:
                    # Failed setup did not acquire a stream to abort.
                    abort_controller.mark_completed()
                report_stream_failure(request, ex, FailureOrigin.MODEL_GENERATOR)
                model_error = await api._get_model_last_error(model.uid, ex)
                logger.exception("Chat completion stream got an error: %s", model_error)
                await api._report_error_event(model_uid, str(model_error))
                try:
                    api.handle_request_limit_error(model_error, sanitize=True)
                except HTTPException as safe_error:
                    detail = safe_error.detail
                else:
                    detail = api._chat_completion_error_detail(model_error)
                # https://github.com/openai/openai-python/blob/e0aafc6c1a45334ac889fe3e54957d309c3af93f/src/openai/_streaming.py#L107
                yield dict(data=json.dumps({"error": detail}))
                return
            finally:
                try:
                    await streaming._cleanup_model_stream(
                        abort_controller=abort_controller,
                        interrupted=not completed,
                        observed_iterator=observed_iterator,
                        model_iterator=iterator,
                        model=model,
                        request_id=request_id,
                        kind="chat",
                    )
                finally:
                    await release_stream_reservation()
                    finish_prefill()

        body_iterator = stream_results()
        response = EventSourceResponse(
            body_iterator,
            ping=XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
            background=(
                BackgroundTask(release_stream_reservation) if reserved else None
            ),
        )
        abort_controller.bind_body_iterator(body_iterator)
        streaming._observe_sse_disconnect(response, abort_controller.handle_disconnect)
        stream_reservations = reservations.pop_all()
        return response
    else:

        async def run_chat():
            try:
                while True:
                    try:
                        result = await model.chat(messages, kwargs, **model_call_kwargs)
                        reservations.pop_all()
                        if resume is not None:
                            resume.observe(result)
                            resume.finish()
                        return result
                    except PrefillRedirect as redirect:
                        await reselect(redirect, reservations)
            finally:
                finish_prefill()

        try:
            if is_vllm_backend:
                abort_controller = streaming._SSERequestAbortController(
                    model, request_id, request, "chat", abort_timeout=5
                )
                return await streaming._run_non_streaming_request(
                    request,
                    model,
                    request_id,
                    "chat",
                    run_chat(),
                    abort_controller=abort_controller,
                )
            data = await run_chat()
            return Response(content=data, media_type="application/json")
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except AssistantModelUnavailableError as e:
            raise HTTPException(503, e.detail) from e
        except Exception as e:
            model_error = await api._get_model_last_error(model.uid, e)
            logger.error(model_error, exc_info=True)
            await api._report_error_event(model_uid, str(model_error))
            api.handle_request_limit_error(model_error, sanitize=True)
            raise HTTPException(
                status_code=500, detail=api._chat_completion_error_detail(model_error)
            )
