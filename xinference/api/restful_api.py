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
import base64
import gc
import hashlib
import inspect
import ipaddress
import json
import logging
import math
import multiprocessing
import os
import pprint
import re
import socket
import struct
import time
import uuid
import warnings
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import (
    Annotated,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
    get_type_hints,
)

import aiohttp
import anyio
import httpx
import xoscar as xo
from aioprometheus import REGISTRY, MetricsMiddleware
from aioprometheus.asgi.starlette import metrics
from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.utils import is_body_allowed_for_status_code
from PIL import Image
from python_multipart.exceptions import MultipartParseError
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.responses import PlainTextResponse, StreamingResponse
from starlette.types import Message, Receive, Scope, Send
from uvicorn import Config, Server
from xoscar.utils import get_next_port

from .. import inference_diagnostics
from .._compat import ValidationError
from ..constants import (
    XINFERENCE_ALLOWED_IPS,
    XINFERENCE_AUTH_DB_PATH,
    XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION,
    XINFERENCE_DEFAULT_ENDPOINT_PORT,
    XINFERENCE_HOME,
    XINFERENCE_HTTP_LIMIT_CONCURRENCY,
    XINFERENCE_HTTP_REQUEST_TIMEOUT,
    XINFERENCE_HTTP_TIMEOUT_KEEP_ALIVE,
    XINFERENCE_LAUNCH_HISTORY_DB_PATH,
    XINFERENCE_MONITOR_CONFIG_DB_PATH,
    XINFERENCE_REQUIRE_CACHE_SALT,
    XINFERENCE_SSE_PING_ATTEMPTS_SECONDS,
    XINFERENCE_SYSTEM_SETTINGS_PATH,
    XINFERENCE_TOKEN_ROUTER_ENABLED,
    get_auth_encryption_key,
    get_auth_jwt_secret_key,
    is_auth_advanced,
    is_metrics_disabled,
    xl_prefill_reselect_enabled,
)
from ..core.assistant_settings import (
    ASSISTANT_ADMISSION_HEADER,
    ASSISTANT_RELAUNCH_MODEL,
)
from ..core.event import Event, EventCollectorActor, EventType
from ..core.exceptions import (
    AssistantModelUnavailableError,
    InvalidAudioInputError,
    InvalidModelRequestError,
    ModelNotReadyError,
    ModelReloadInProgress,
    PrefillRedirect,
    RequestIdConflictError,
    RequestQueueFullError,
)
from ..core.http_protocol import create_hardened_http_protocol
from ..core.model_runtime import check_assistant_chat_admission
from ..core.replica_capabilities import routing_options
from ..core.replica_config import ReplicaConfig
from ..core.rpc_context import actor_call, correlate_model_ref
from ..core.supervisor import (
    InitialModelLaunchStopping,
    LaunchDeletePreconditionFailed,
    ModelAlreadyAbsent,
    SupervisorActor,
)
from ..core.utils import CancelMixin, list_model_registrations_compat
from ..request_priority import CHAT_PRIORITY_HINT, is_interactive_priority_hint
from ..router.constants import TOKEN_ROUTER_BACKEND_AUTHORIZATION_HEADER
from ..router.credentials import token_router_data_plane_token
from ..router.gateway import GatewayModel, load_gateway_models
from ..types import CreateChatCompletion, PeftModelConfig, max_tokens_field
from .frontend_static import mount_frontend
from .model_request_logging import (
    InferenceRequestRejected,
    ModelRequestLoggingRoute,
    get_current_model_request_id,
    get_model_request_id,
    mark_inference_rejection,
    note_inference_request_identity,
    schema_error_fields,
)
from .openai_stream_usage import null_choice_usage, nulls_choice_usage
from .pdf_ocr import (
    DEFAULT_PDF_OCR_DPI,
    PDF_MAGIC,
    WHOLE_DOCUMENT_OCR_TASKS,
    is_pdf_upload,
    merge_ocr_page_results,
    rasterize_pdf,
    validate_pdf_for_parse,
)
from .protocols import (
    AnthropicProtocolError,
    anthropic_error_response,
    anthropic_request_model,
    anthropic_stream_events,
    openai_to_anthropic,
    parse_anthropic_request,
)
from .protocols.openai_chat import expand_chat_pdfs
from .protocols.openai_responses import (
    ResponsesProtocolError,
    ResponsesRequest,
    chat_to_response,
    parse_responses_request,
    responses_error,
    responses_error_code,
    responses_stream_events,
)
from .provider_store import ProviderStore, ProviderUnavailable
from .replica_drain import ReplicaDrainMiddleware, ReplicaDrainRequests
from .responses import JSONResponse
from .routed_model_store import RoutedModel, RoutedModelStore
from .routers import routed_models
from .routing_observability import ROUTER_HEADERS, ChatRouteTrace, RouteAttempt
from .schemas import (
    AutoConfigLLMRequest,
    CreateCompletionRequest,
    CreateEmbeddingRequest,
    RegisterModelRequest,
    RerankRequest,
    SDAPIControlNetDetect,
    SDAPIImg2imgRequst,
    SDAPIInterrupt,
    SDAPIOptionsRequest,
    SDAPIProgress,
    SDAPITxt2imgRequst,
    SpeechRequest,
    TextToImageRequest,
    TextToVideoRequest,
    UpdateModelRequest,
    UpdateModelSpecRequest,
    WorldGenerationRequest,
)
from .streaming_outcome import (
    FailureOrigin,
    StreamState,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
    report_stream_failure,
)
from .transcription import model_response_format, transcription_response
from .utils import get_request_route_path, require_chat_model, require_model

try:
    from pydantic_core import from_json as _embedding_from_json
except ImportError:  # Pydantic v1 or an older pydantic-core
    _embedding_from_json = None

logger = logging.getLogger(__name__)


async def _supports_execution_handle(model) -> bool:
    try:
        supports = getattr(model, "supports_execution_handle", None)
        if not callable(supports):
            logger.debug("Execution handle support probe skipped: method unavailable")
            return False
        result = await xo.wait_for(supports(), timeout=1.0)
        return result is True
    except asyncio.TimeoutError:
        logger.debug("Execution handle support probe timed out; failing closed")
        return False
    except Exception:
        logger.debug("Execution handle support probe failed; failing closed")
        return False


INFERENCE_ADMISSION_VERSION = 1
# Anthropic model objects carry an RFC 3339 ``created_at``; local models have none.
_ANTHROPIC_UNKNOWN_CREATED_AT = "1970-01-01T00:00:00Z"


class _InferenceAdmissionReceiveError(Exception):
    pass


async def _await_admission(request: Request, model_uid: str, callback) -> Any:
    """Run an optional middleware-installed callback until admission or disconnect."""
    inference = asyncio.create_task(callback(request, model_uid))
    listener = asyncio.create_task(_wait_for_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {inference, listener}, return_when=asyncio.FIRST_COMPLETED
        )
        if listener in done:
            exc = listener.exception()
            if exc is not None:
                raise _InferenceAdmissionReceiveError() from exc
            return Response(status_code=499)
        return inference.result()
    finally:
        inference.cancel()
        listener.cancel()
        await asyncio.gather(inference, listener, return_exceptions=True)


async def _run_inference_admission(
    request: Request, model_uid: str
) -> Optional[Response]:
    """
    Run the optional async admission hook installed by synchronous
    ``configure_api`` middleware.  The hook is available to Completions, Chat
    Completions, Responses, and Anthropic Messages after authorization and
    before dispatch.  ``None`` proceeds unchanged; a Starlette ``Response``
    is returned unchanged; ``HTTPException`` is handled by the route protocol;
    other errors and invalid results fail closed with 500.  Disconnects cancel
    pending admission work.
    """
    callback = getattr(request.state, "inference_admission", None)
    if callback is None:
        return None
    try:
        response = await _await_admission(request, model_uid, callback)
    except _InferenceAdmissionReceiveError:
        logger.exception(
            "Inference admission receive/disconnect failed for model %s", model_uid
        )
        raise HTTPException(500, "Inference admission check failed")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference admission callback failed for model %s", model_uid)
        raise HTTPException(500, "Inference admission check failed") from exc
    if response is not None and not isinstance(response, Response):
        raise HTTPException(500, "Inference admission check failed")
    return response


_PREFILL_CLEANUPS: set[asyncio.Task] = set()

_MULTIMODAL_PREFLIGHT_OPERATIONS = frozenset(
    {"multimodal_preflight", "anthropic_prepare", "token_count"}
)
_MULTIMODAL_PREFLIGHT_KINDS = frozenset(
    {
        "context_length_exceeded",
        "invalid_multimodal_input",
        "multimodal_limit_exceeded",
        "unsupported",
        "preflight_unavailable",
        "internal_error",
    }
)
_MULTIMODAL_PREFLIGHT_STAGES = frozenset(
    {"base_prompt_budget", "multimodal_process", "expanded_prompt_budget"}
)
_MULTIMODAL_PREFLIGHT_DIAGNOSTIC_CODES = frozenset(
    {
        "BASE_PROMPT_EXHAUSTS_CONTEXT",
        "EXPANDED_PROMPT_EXHAUSTS_CONTEXT",
        "VLLM_PROMPT_LENGTH_REJECTED",
        "VLLM_MM_PROCESS_REJECTED",
        "MM_PREFLIGHT_INTERNAL_ERROR",
    }
)
_ENGINE_ERROR_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,127}$")


def _check_media_count(n: Optional[int], *, video: bool = False) -> None:
    if n is None or n < 1:
        detail = "n must be at least 1" if video else "n must be a positive integer"
        raise HTTPException(status_code=400, detail=detail)


def _check_image_response_format(response_format: Optional[str]) -> None:
    """Reject an image response_format before the model is asked to generate.

    Every image backend returns its result through ``handle_image_result``,
    which accepts only these two values. Checked there, a bad value is found
    after a full generation and answered with 500.
    """
    if response_format not in ("url", "b64_json"):
        raise HTTPException(
            status_code=400, detail="response_format must be 'url' or 'b64_json'"
        )


def _decode_upload_image(fp: Any, field: str) -> Tuple[Image.Image, bool]:
    """Return upright pixels and whether the original upload was animated."""
    from ..model.llm.media import apply_exif_orientation

    try:
        image = Image.open(fp)
        # Image.open only reads the header; decode now so that truncated or
        # corrupt pixel data fails here instead of inside the model.
        image.load()
        # EXIF transposition can return a single-frame copy without this flag.
        is_animated = getattr(image, "is_animated", False)
    # UnidentifiedImageError is an OSError, and Pillow raises OSError for
    # truncated or otherwise undecodable data.
    except OSError as e:
        raise InvalidModelRequestError(f"{field} must be a valid image file") from e
    return apply_exif_orientation(image), is_animated


def _open_upload_image(fp: Any, field: str) -> Image.Image:
    image, _ = _decode_upload_image(fp, field)
    return image


def _has_transparency(image: Image.Image) -> bool:
    # Pillow before 10.1 has no has_transparency_data.
    return getattr(
        image,
        "has_transparency_data",
        "A" in image.getbands() or "transparency" in image.info,
    )


def _check_animated_image_support(description: Dict[str, Any]) -> None:
    if (
        description.get("model_name", "").lower() == "minimax-h3-image"
        and (description.get("model_engine") or "").lower() == "vllm"
    ):
        raise InvalidModelRequestError("Image references must not be animated")


_INTERNAL_RESERVED_KWARGS = frozenset(
    {
        "inference_execution_handle",
        "_priority_request_id",
        "_request_priority",
        "_request_priority_capacity",
        "_chat_reservation_id",
        "_priority_managed",
        "_cancel_async_on_abort",
        "_wait_for_sync_on_cancel",
        "_minimum_context_window",
        "_expected_assistant_setup_id",
        "_embedding_reservation_id",
        "_embedding_admitted",
        "_embedding_queue_budget",
        "_replica_queue_budget",
        "_batch_queue_budget",
        "_speech_call_id",
        "_ocr_call_id",
    }
)


def _sanitize_public_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in kwargs.items()
        if key not in _INTERNAL_RESERVED_KWARGS
    }


def _parse_kwargs(kwargs: Optional[str]) -> Dict[str, Any]:
    if kwargs is None:
        return {}
    try:
        parsed_kwargs = json.loads(kwargs)
    # A value nested past the decoder's depth limit raises RecursionError.
    except (TypeError, ValueError, RecursionError) as e:
        raise HTTPException(
            status_code=400, detail="kwargs must be a valid JSON object"
        ) from e
    if not isinstance(parsed_kwargs, dict):
        raise HTTPException(status_code=400, detail="kwargs must be a JSON object")
    return _sanitize_public_kwargs(parsed_kwargs)


# One base64-encoded 512 MiB media reference plus bounded JSON/config overhead.
_MAX_WORLD_REQUEST_BYTES = ((512 * 1024 * 1024 + 2) // 3) * 4 + 1024 * 1024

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


async def _read_json(request: Request) -> Any:
    """``request.json()``, reporting a body nested past the decoder's depth limit
    as the ``ValueError`` any other malformed body raises, so each route keeps
    answering it with its usual client error instead of a 500."""
    try:
        return await request.json()
    except RecursionError:
        raise ValueError("Request body must be valid JSON") from None


def _json_safe_errors(value: Any) -> Any:
    """Replace NaN and Infinity so a validation error can be sent as JSON.

    Python's JSON decoder accepts ``NaN`` and ``Infinity``, and validation
    errors repeat the rejected value. Serializing that error failed with
    "Out of range float values are not JSON compliant", so the client got a
    500 instead of the 422.
    """
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _json_safe_errors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_errors(item) for item in value]
    return value


async def _read_json_object(request: Request) -> dict:
    """Read a JSON object body, answering 400 for anything else."""
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        # A body nested past the decoder's depth limit raises RecursionError.
        raise HTTPException(
            status_code=400, detail="Request body must be valid JSON"
        ) from None
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )
    return body


def _reject_duplex_only_completion(desc: Dict[str, Any]) -> None:
    abilities = desc.get("model_ability") or ()
    if "full_duplex" in abilities and not (
        "chat" in abilities or "generate" in abilities
    ):
        raise InferenceRequestRejected(
            400,
            "This model requires a full-duplex session. Use WS /v1/models/{model_uid}/realtime.",
            reason="full_duplex_only",
        )


async def _reject_unknown_lora(model: Any, lora_name: Optional[str]) -> None:
    """Return 400 for an unknown LoRA before the request is queued."""
    if not lora_name:
        return
    try:
        await model.check_lora_name(lora_name)
    except InvalidModelRequestError as exc:
        raise InferenceRequestRejected(
            400, exc.client_message, reason="invalid_model_request"
        ) from exc
    except AttributeError:
        pass  # Model actors of an older release do not have this check.


async def _read_llm_request_body(request: Request) -> dict:
    try:
        raw_body = await request.json()
    except (ValueError, RecursionError) as exc:
        # A body nested past the decoder's depth limit raises RecursionError.
        raise InferenceRequestRejected(
            400, "Request body must be valid JSON", reason="invalid_json"
        ) from exc
    if not isinstance(raw_body, dict):
        raise InferenceRequestRejected(
            400, "Request body must be a JSON object", reason="body_not_object"
        )
    note_inference_request_identity(request, raw_body)
    return raw_body


# Nullable in the OpenAI API but typed without ``None`` in our schema (or, for
# the penalties and reasoning_effort, forwarded as an explicit ``None``);
# ``null`` means "not given".
_NULLABLE_OPENAI_PARAMS = (
    "temperature",
    "top_p",
    "stream",
    "echo",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
)


def _drop_null_openai_params(raw_body: dict) -> None:
    """Treat ``"temperature": null`` and similar as "not given".

    Many OpenAI clients send ``null`` for unset sampling parameters. The schema
    gives these fields a default but no ``None`` type, so ``null`` was rejected
    with a 422 instead of falling back to the default.
    """
    for name in _NULLABLE_OPENAI_PARAMS:
        if name in raw_body and raw_body[name] is None:
            del raw_body[name]


def _parse_llm_request(schema, raw_body: dict):
    _drop_null_openai_params(raw_body)
    # Resolve/validate the raw salt after authorization, allowing provider overrides.
    try:
        params = {key: value for key, value in raw_body.items() if key != "cache_salt"}
        extra = params.get("extra_body")
        if isinstance(extra, dict) and "prompt_logprobs" in extra:
            params.setdefault("prompt_logprobs", extra["prompt_logprobs"])
        return schema.parse_obj(params)
    except ValidationError as exc:
        errors = exc.errors()
        raise InferenceRequestRejected(
            422,
            errors,
            reason="schema_validation",
            schema_errors=schema_error_fields(errors, schema),
        ) from exc


_STREAM_CLEANUP_WAIT_TIMEOUT = 1.0
_pending_stream_cleanups: set[asyncio.Task[None]] = set()


class _SSERequestAbortController:
    """Abort and close an interrupted model stream exactly once."""

    def __init__(
        self,
        model: Any,
        request_id: str,
        request: Request,
        kind: str,
        abort_timeout: Optional[float] = None,
    ):
        self._model = model
        self._request_id = request_id
        self._request = request
        self._kind = kind
        self._abort_timeout = abort_timeout
        self._abort_task: Optional[asyncio.Task] = None
        self._abort_deadline: Optional[float] = None
        self._abort_timed_out = False
        self._body_iterator: Optional[AsyncIterator[Any]] = None
        self._stream_task: Optional[asyncio.Task] = None
        self._completed = False
        self._model_iterator: Any = None
        self._pending_stream_id: Optional[str] = None
        self.disconnect_cleanup_deadline: asyncio.Future[float] = (
            asyncio.get_running_loop().create_future()
        )

    def bind_pending_stream(self, raw_params: Dict[str, Any]) -> None:
        # Track the attempt until the iterator arrives, even for generated IDs.
        # Older actors discard raw_params before invoking the engine.
        self._pending_stream_id = raw_params["_pending_stream_id"] = uuid.uuid4().hex

    def rebind_before_submit(self, model: Any) -> None:
        # Disconnect cleanup and the ownership change run on the same loop.
        # Never transfer to another actor after the abort RPC has started.
        if (
            self._completed
            or self._abort_task is not None
            or self.disconnect_cleanup_deadline.done()
        ):
            raise asyncio.CancelledError
        self._model = model
        self._model_iterator = None
        self._pending_stream_id = None

    def bind_model_iterator(self, iterator: Any) -> None:
        self._pending_stream_id = None
        # ModelActor and PDModelActor advertise the streams they can cancel by UID.
        from xoscar.api import IteratorWrapper

        if (
            isinstance(iterator, IteratorWrapper)
            and getattr(iterator, "_xinference_stream_uid", None) == iterator._uid
        ):
            self._model_iterator = iterator

    def bind_body_iterator(self, body_iterator: AsyncIterator[Any]) -> None:
        self._body_iterator = body_iterator

    def bind_stream_task(self) -> None:
        self._stream_task = asyncio.current_task()

    def mark_completed(self) -> None:
        self._completed = True

    async def abort(self) -> None:
        if self._completed or self._abort_timed_out:
            return
        if self._abort_task is None:

            async def abort_model() -> None:
                model = self._model
                kwargs = {}
                if self._model_iterator is not None:
                    iterator = self._model_iterator
                    # The selected model can forward into a serving generation.
                    # Its iterator identifies the actor that admitted this stream.
                    model = iterator._actor_ref
                    if model is None:
                        model = await xo.actor_ref(
                            address=iterator._actor_addr, uid=iterator._actor_uid
                        )
                    kwargs["stream_uid"] = iterator._uid
                elif self._pending_stream_id is not None:
                    try:
                        await model.abort_request(
                            self._request_id, pending_stream_id=self._pending_stream_id
                        )
                        return
                    except TypeError as exc:
                        # Retained actors predating the handoff queue.
                        if (
                            "unexpected keyword argument 'pending_stream_id'"
                            not in str(exc)
                        ):
                            raise
                await model.abort_request(self._request_id, **kwargs)

            def observe_abort(task: asyncio.Task) -> None:
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(
                        "Failed to abort disconnected %s request %s",
                        self._kind,
                        self._request_id,
                    )

            if self._abort_timeout is not None:
                self._abort_deadline = (
                    asyncio.get_running_loop().time() + self._abort_timeout
                )
            self._abort_task = asyncio.create_task(abort_model())
            self._abort_task.add_done_callback(observe_abort)
        waiter = asyncio.shield(self._abort_task)
        # Keep the shield alive after timeout/cancellation and consume its copy
        # of any exception; the task's callback owns logging the RPC outcome.
        waiter.add_done_callback(
            lambda future: future.exception() if not future.cancelled() else None
        )
        try:
            # All callers share one deadline, including disconnect cleanup.
            timeout = None
            if self._abort_deadline is not None:
                timeout = max(
                    0.0, self._abort_deadline - asyncio.get_running_loop().time()
                )
            # Unlike wait_for, wait does not cancel the shield at the deadline.
            done, _ = await asyncio.wait([waiter], timeout=timeout)
            if not done:
                if self._abort_timed_out:
                    return
                self._abort_timed_out = True
                raise asyncio.TimeoutError
            await waiter
        except asyncio.CancelledError:
            raise
        except Exception:
            if self._abort_task.done():
                # The done callback retrieves and logs the RPC's exception.
                return
            logger.exception(
                "Failed to abort disconnected %s request %s",
                self._kind,
                self._request_id,
            )

    async def handle_disconnect(self, _message: Dict[str, Any]) -> None:
        if not self.disconnect_cleanup_deadline.done():
            self.disconnect_cleanup_deadline.set_result(
                asyncio.get_running_loop().time() + _STREAM_CLEANUP_WAIT_TIMEOUT
            )
        with anyio.CancelScope(shield=True):
            if not self._completed:
                report_client_disconnect(self._request)
                logger.info(
                    "Disconnected from client (via refresh/close) %s during %s.",
                    self._request.client,
                    self._kind,
                )
                await self.abort()

            # Cancel and join the response's stream task before the disconnect
            # listener returns. EventSourceResponse cancels its AnyIO task
            # group after this callback, which is too late for cleanup code
            # containing cancellation checkpoints.
            stream_task = self._stream_task
            if (
                stream_task is not None
                and stream_task is not asyncio.current_task()
                and not stream_task.done()
            ):
                stream_task.cancel()
                try:
                    await stream_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.debug(
                        "Disconnected %s stream task %s failed during cleanup",
                        self._kind,
                        self._request_id,
                        exc_info=True,
                    )

            # During an ASGI send the generator is suspended at ``yield``, so
            # the response task itself never receives CancelledError. Close it
            # here to run its finally block and release the remote iterator.
            close = getattr(self._body_iterator, "aclose", None)
            if close is not None:
                try:
                    await close()
                except RuntimeError:
                    # The generator may instead be running in __anext__. The
                    # task-group cancellation closes it after this returns.
                    pass
                except Exception:
                    logger.debug(
                        "Failed to close disconnected %s response iterator %s",
                        self._kind,
                        self._request_id,
                        exc_info=True,
                    )


async def _wait_for_disconnect(request: Request) -> None:
    while True:
        if (await request.receive())["type"] == "http.disconnect":
            return


async def _run_non_streaming_request(
    request: Request,
    model: Any,
    request_id: str,
    kind: str,
    operation: Awaitable[Any],
    *,
    abort_controller: Optional[_SSERequestAbortController] = None,
    listener: Optional[asyncio.Task[None]] = None,
) -> Response:
    """Race a model call against disconnect and join owned tasks."""

    generation = asyncio.ensure_future(operation)
    owned_tasks = [generation]
    if listener is None:
        listener = asyncio.create_task(_wait_for_disconnect(request))
        owned_tasks.append(listener)
    if abort_controller is None:
        abort_controller = _SSERequestAbortController(
            model, request_id, request, kind, abort_timeout=5
        )
    interrupted = True
    cancellation: Optional[asyncio.CancelledError] = None

    async def cleanup() -> None:
        with anyio.CancelScope(shield=True):
            try:
                if interrupted:
                    await abort_controller.abort()
            except asyncio.CancelledError:
                logger.exception("Abort cancelled for %s request %s", kind, request_id)
            finally:
                # Non-stream results retain actor-owned serve counts; callers
                # returning a stream must release it if the response is discarded.
                # A caller-supplied listener can span multiple model calls.
                for task in owned_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*owned_tasks, return_exceptions=True)

    try:
        try:
            await asyncio.wait(
                (generation, listener), return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError as exc:
            cancellation = exc
            get_stream_outcome_reporter(request).cancelled(exc)
            raise
        # Prefer generation even when both tasks are ready. Its own
        # cancellation is a result, not cancellation of the handler's wait.
        if generation.done():
            interrupted = False
            result = generation.result()
            return (
                result
                if isinstance(result, Response)
                else Response(result, media_type="application/json")
            )
        listener.result()  # Propagate receive failures without claiming disconnect.
        report_client_disconnect(request)
        logger.info(
            "Disconnected from client (via refresh/close) %s during %s.",
            request.client,
            kind,
        )
        return Response(status_code=499)
    finally:
        cleanup_task = asyncio.create_task(cleanup())
        with anyio.CancelScope(shield=True):
            while True:
                try:
                    await asyncio.shield(cleanup_task)
                    break
                except asyncio.CancelledError as exc:
                    # Repeated handler cancellations must not abandon cleanup.
                    if cancellation is None:
                        cancellation = exc
                        get_stream_outcome_reporter(request).cancelled(exc)
                    if cleanup_task.cancelled():
                        break
        if cancellation is not None:
            raise cancellation


def _observe_sse_disconnect(
    response: EventSourceResponse,
    handler: Callable[[Dict[str, Any]], Awaitable[None]],
) -> None:
    """Attach a disconnect handler across supported sse-starlette versions."""

    # sse-starlette 4 runs the close handler after cancelling the stream's
    # task group. Observe the disconnect in the listener in that case so
    # async generator cleanup can finish before AnyIO cancels its awaits.
    if hasattr(response, "client_close_handler_callable") and not hasattr(
        response, "_run_close_handler"
    ):
        previous_handler = response.client_close_handler_callable

        async def chained_handler(message: Dict[str, Any]) -> None:
            await handler(message)
            if previous_handler is not None:
                await previous_handler(message)

        response.client_close_handler_callable = chained_handler
        return

    listener_name = next(
        (
            name
            for name in ("listen_for_disconnect", "_listen_for_disconnect")
            if hasattr(response, name)
        ),
        None,
    )
    if listener_name is None:
        logger.warning(
            "Cannot abort model requests on SSE disconnects with this sse-starlette version."
        )
        return

    previous_listener = getattr(response, listener_name)

    async def listen_for_disconnect(
        receive: Callable[[], Awaitable[Dict[str, Any]]],
    ) -> None:
        async def receive_and_abort() -> Dict[str, Any]:
            message = await receive()
            if message.get("type") == "http.disconnect":
                await handler(message)
            return message

        await previous_listener(receive_and_abort)

    setattr(response, listener_name, listen_for_disconnect)


def _model_stream_source(iterator):
    from xoscar.api import IteratorWrapper

    if not isinstance(iterator, IteratorWrapper):
        return iterator
    anchor = getattr(iterator, "_xinference_kv_anchor", None)
    if anchor is None:
        return iterator

    async def read():
        try:
            async for chunk in iterator:
                yield chunk
        except (
            OSError,
            EOFError,
            xo.ServerClosed,
            xo.SendMessageFailed,
            xo.ActorNotExist,
        ):
            # Only a confirmed abort of this exact iterator is a clean EOF.
            # The request ID may already be in use by the replacement engine.
            if not await anchor.kv_stream_aborted(iterator._uid):
                raise

    return read()


async def _close_async_iterator(iterator: Any) -> None:
    from xoscar.api import IteratorWrapper

    close = getattr(iterator, "aclose", None)
    if close is None and isinstance(iterator, IteratorWrapper):
        # This await owns cleanup; __del__ would synchronously join a thread
        # on the API event loop and retry even after an explicit destroy.
        iterator._gc_destroy = False
        # Even after a confirmed abort a read fault can leave the owner live.
        close = iterator.destroy
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


async def _cleanup_model_stream(
    *,
    abort_controller: _SSERequestAbortController,
    interrupted: bool,
    observed_iterator: Any,
    model_iterator: Any,
    model: Any,
    request_id: str,
    kind: str,
) -> None:
    """Finish stream cleanup while bounding the wait after disconnect.

    An AnyIO shield does not stop ``Task.cancel()``. Run the cleanup in its own
    task to protect in-flight RPCs. The disconnect deadline also applies when
    the disconnect handler closes a generator suspended in an ASGI send.
    """

    cleanup_task = asyncio.create_task(
        _finish_model_stream_cleanup(
            abort_controller=abort_controller,
            interrupted=interrupted,
            observed_iterator=observed_iterator,
            model_iterator=model_iterator,
            model=model,
            request_id=request_id,
            kind=kind,
        )
    )
    disconnect_deadline = abort_controller.disconnect_cleanup_deadline
    cancellation = None
    with anyio.CancelScope(shield=True):
        try:
            await asyncio.wait(
                (cleanup_task, disconnect_deadline),
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError as exc:
            cancellation = exc

        if not cleanup_task.done():
            loop = asyncio.get_running_loop()
            deadline = (
                disconnect_deadline.result()
                if disconnect_deadline.done()
                else loop.time() + _STREAM_CLEANUP_WAIT_TIMEOUT
            )
            # asyncio.wait leaves the cleanup running when the wait times out.
            while not cleanup_task.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait((cleanup_task,), timeout=remaining)
                    break
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc

    if cleanup_task.done():
        cleanup_task.result()
    else:
        # The response can exit now. Retain the task and observe failures until
        # the original cleanup completes.
        _pending_stream_cleanups.add(cleanup_task)

        def cleanup_finished(task: asyncio.Task[None]) -> None:
            _pending_stream_cleanups.discard(task)
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Failed to clean up %s stream %s", kind, request_id)

        cleanup_task.add_done_callback(cleanup_finished)
    if cancellation is not None:
        raise cancellation


async def _finish_model_stream_cleanup(
    *,
    abort_controller: _SSERequestAbortController,
    interrupted: bool,
    observed_iterator: Any,
    model_iterator: Any,
    model: Any,
    request_id: str,
    kind: str,
) -> None:
    from xoscar.api import IteratorWrapper

    with anyio.CancelScope(shield=True):
        if interrupted:
            try:
                await abort_controller.abort()
            except (asyncio.CancelledError, Exception):
                logger.exception(
                    "Failed to abort interrupted %s request %s", kind, request_id
                )

        try:
            if observed_iterator is not None:
                await _close_async_iterator(observed_iterator)
        except (asyncio.CancelledError, Exception):
            logger.debug(
                "Failed to close %s stream %s",
                kind,
                request_id,
                exc_info=True,
            )
        finally:
            if model_iterator is not observed_iterator and isinstance(
                model_iterator, IteratorWrapper
            ):
                try:
                    await _close_async_iterator(model_iterator)
                except (asyncio.CancelledError, Exception):
                    logger.debug(
                        "Failed to destroy %s stream %s",
                        kind,
                        request_id,
                        exc_info=True,
                    )
            if model_iterator is not None and (
                inspect.isasyncgen(model_iterator)
                or inspect.isgenerator(model_iterator)
                or isinstance(model_iterator, IteratorWrapper)
            ):
                try:
                    await _release_model_stream(model, model_iterator)
                except (asyncio.CancelledError, Exception):
                    logger.exception(
                        "Failed to release serve count for %s request %s",
                        kind,
                        request_id,
                    )


async def _release_chat_reservation(model, reservation_id: str) -> None:
    with anyio.CancelScope(shield=True):
        try:
            await xo.wait_for(model.release_chat_reservation(reservation_id), timeout=1)
        except Exception:
            logger.debug("Chat reservation cleanup failed", exc_info=True)


async def _release_model_stream(model, iterator) -> None:
    """Release the slot on the actor that actually admitted this iterator."""
    from xoscar.api import IteratorWrapper

    if isinstance(iterator, IteratorWrapper):
        anchor = getattr(iterator, "_xinference_kv_anchor", None)
        if anchor is not None:
            await anchor.decrease_serve_count(kv_lease=iterator._uid)
            return
        model = iterator._actor_ref
        if model is None:
            model = await xo.actor_ref(
                address=iterator._actor_addr, uid=iterator._actor_uid
            )
        lease = getattr(iterator, "_xinference_kv_lease", None)
        if lease is not None:
            await model.decrease_serve_count(kv_lease=lease)
            return
    await model.decrease_serve_count()


async def _close_speech_stream(model, iterator) -> None:
    """Keep speech admission until remote native abort acknowledgement."""

    async def close():
        try:
            await _close_async_iterator(iterator)
        finally:
            await _release_model_stream(model, iterator)

    cleanup = asyncio.create_task(close())
    cancellation = None
    with anyio.CancelScope(shield=True):
        while True:
            try:
                await asyncio.shield(cleanup)
                break
            except asyncio.CancelledError as exc:
                cancellation = exc
                if cleanup.cancelled():
                    raise
    if cancellation is not None:
        raise cancellation


class _SpeechStreamResponse(StreamingResponse):
    """Send raw speech bytes and release the model when streaming stops."""

    def __init__(self, request: Request, model: Any, iterator: AsyncIterator[bytes]):
        self._request = request
        self._model = model
        self._iterator = iterator
        self._released = False
        super().__init__(
            self._stream_audio(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def _release(self) -> None:
        if not self._released:
            self._released = True
            await _close_speech_stream(self._model, self._iterator)

    async def _stream_audio(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in observe_stream(
                self._iterator,
                get_stream_outcome_reporter(self._request),
                failure_origin=FailureOrigin.MODEL_GENERATOR,
            ):
                yield chunk
        finally:
            await self._release()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as group:

                def disconnect() -> None:
                    report_client_disconnect(self._request)
                    group.cancel_scope.cancel()

                async def send_audio(message: Message) -> None:
                    try:
                        await send(message)
                    except OSError:
                        disconnect()
                        await anyio.lowlevel.checkpoint()

                async def stream() -> None:
                    await self.stream_response(send_audio)
                    group.cancel_scope.cancel()

                group.start_soon(stream)
                # Listen even when the ASGI server can signal disconnects on send.
                # A model can be waiting to produce its first chunk.
                await self.listen_for_disconnect(receive)
                disconnect()
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await _close_async_iterator(self.body_iterator)
                finally:
                    # Closing an unstarted generator does not run its finally.
                    await self._release()
        if self.background is not None:
            await self.background()


def _guard_speech_stream_failure(request: Request, response: Response) -> Response:
    """Do not let BaseHTTPMiddleware finalize failed PCM as a successful body."""
    iterator = getattr(response, "body_iterator", None)
    if request.url.path != "/v1/audio/speech" or iterator is None:
        return response
    if not response.headers.get("content-type", "").startswith(
        "application/octet-stream"
    ):
        return response

    async def body():
        async for chunk in iterator:
            yield chunk
        if get_stream_outcome_reporter(request).outcome.state is StreamState.FAILED:
            raise RuntimeError("Speech stream did not complete")

    setattr(response, "body_iterator", body())
    return response


class _MeshStreamResponse(StreamingResponse):
    """Stream a GLB after validating its header and advertised length."""

    def __init__(self, request: Request, model: Any, iterator: AsyncIterator[bytes]):
        self._request = request
        self._model = model
        self._iterator = iterator
        self._released = False
        self._prefix = b""
        self._length = 0
        super().__init__(
            self._stream_mesh(),
            media_type="model/gltf-binary",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="mesh.glb"',
                "X-Accel-Buffering": "no",
            },
        )

    async def read_header(self) -> None:
        try:
            while len(self._prefix) < 12:
                self._prefix += await anext(self._iterator)
        except StopAsyncIteration as e:
            raise RuntimeError("Mesh output has a truncated GLB header") from e
        magic, version, length = struct.unpack_from("<4sII", self._prefix)
        if magic != b"glTF" or version != 2 or length < len(self._prefix):
            raise RuntimeError("Mesh output has an invalid GLB header")
        self._length = length
        self.headers["Content-Length"] = str(length)

    async def _chunks(self) -> AsyncIterator[bytes]:
        size = len(self._prefix)
        yield self._prefix
        async for chunk in self._iterator:
            size += len(chunk)
            if size > self._length:
                raise RuntimeError("Mesh output exceeds its GLB length")
            yield chunk
        if size != self._length:
            raise RuntimeError("Mesh output is truncated")

    async def _release(self) -> None:
        if self._released:
            return
        self._released = True

        async def close() -> None:
            try:
                await _close_async_iterator(self._iterator)
            finally:
                await _release_model_stream(self._model, self._iterator)

        # Keep admission until the actor acknowledges closing its iterator,
        # even if the HTTP task is repeatedly cancelled in the meantime.
        cleanup = asyncio.create_task(close())
        cancellation = None
        with anyio.CancelScope(shield=True):
            while True:
                try:
                    await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError as exc:
                    cancellation = exc
                    if cleanup.cancelled():
                        raise
        if cancellation is not None:
            raise cancellation

    async def _stream_mesh(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in observe_stream(
                self._chunks(),
                get_stream_outcome_reporter(self._request),
                failure_origin=FailureOrigin.MODEL_GENERATOR,
            ):
                yield chunk
        finally:
            await self._release()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as group:

                def disconnect() -> None:
                    report_client_disconnect(self._request)
                    group.cancel_scope.cancel()

                async def send_mesh(message: Message) -> None:
                    try:
                        await send(message)
                    except OSError:
                        disconnect()
                        await anyio.lowlevel.checkpoint()

                async def stream() -> None:
                    await self.stream_response(send_mesh)
                    group.cancel_scope.cancel()

                group.start_soon(stream)
                # Confirm disconnect even on ASGI servers that signal send errors.
                await self.listen_for_disconnect(receive)
                disconnect()
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await _close_async_iterator(self.body_iterator)
                finally:
                    # Closing an unstarted generator does not run its finally.
                    await self._release()
        if self.background is not None:
            await self.background()


def _guard_mesh_stream_failure(request: Request, response: Response) -> Response:
    """Prevent middleware from finishing a failed GLB download successfully."""
    iterator = getattr(response, "body_iterator", None)
    if iterator is None or not response.headers.get("content-type", "").startswith(
        "model/gltf-binary"
    ):
        return response

    async def body():
        async for chunk in iterator:
            yield chunk
        if get_stream_outcome_reporter(request).outcome.state is StreamState.FAILED:
            raise RuntimeError("Mesh download did not complete")

    setattr(response, "body_iterator", body())
    return response


class _MeshRequestTooLarge(MultiPartException):
    pass


def _parse_mesh_integer(
    name: str, value: Any, minimum: int, maximum: int
) -> Optional[int]:
    if value is None:
        return None
    try:
        if isinstance(value, str):
            number = int(value)
            if minimum <= number <= maximum:
                return number
    except ValueError:
        pass
    raise HTTPException(
        status_code=400, detail=f"{name} must be an integer from {minimum} to {maximum}"
    )


async def _read_mesh_generation_form(
    request: Request,
) -> Tuple[str, bytes, Optional[int], Optional[int], Optional[str], bool]:
    from ..model.three_d import MAX_MESH_IMAGE_BYTES, MAX_MESH_INFERENCE_STEPS
    from ..model.utils import MAX_MEDIA_SEED

    max_body_bytes = MAX_MESH_IMAGE_BYTES + 1024 * 1024
    content_type = request.headers.get("content-type", "").split(";", 1)[0]
    if content_type.strip().lower() != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Expected multipart/form-data")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            size = int(content_length)
        except ValueError:
            size = -1
        if size < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header")
        if size > max_body_bytes:
            raise HTTPException(status_code=413, detail="Mesh request is too large")

    async def bounded_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > max_body_bytes:
                raise _MeshRequestTooLarge("Mesh request is too large")
            yield chunk

    try:
        form = await MultiPartParser(
            request.headers, bounded_stream(), max_files=1, max_fields=5
        ).parse()
    except _MeshRequestTooLarge as e:
        raise HTTPException(status_code=413, detail=e.message) from e
    except (MultiPartException, MultipartParseError) as e:
        raise HTTPException(
            status_code=400, detail="Invalid mesh multipart data"
        ) from e
    except ClientDisconnect as e:
        report_client_disconnect(request, e)
        raise HTTPException(status_code=499, detail="Client disconnected") from e

    try:
        values = dict(form)
        if len(values) != len(form.multi_items()) or values.keys() - {
            "model",
            "image",
            "seed",
            "num_inference_steps",
            "request_id",
            "textured",
        }:
            raise HTTPException(status_code=400, detail="Unexpected mesh form fields")
        model_uid = values.get("model")
        if (
            not isinstance(model_uid, str)
            or not model_uid.strip()
            or len(model_uid) > 100
        ):
            raise HTTPException(status_code=400, detail="A valid model UID is required")
        request_id = values.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str)
            or not request_id
            or len(request_id) > 256
            or any(ord(char) < 32 or ord(char) == 127 for char in request_id)
        ):
            raise HTTPException(status_code=400, detail="Invalid request_id")
        seed = _parse_mesh_integer("seed", values.get("seed"), -1, MAX_MEDIA_SEED)
        steps = _parse_mesh_integer(
            "num_inference_steps",
            values.get("num_inference_steps"),
            1,
            MAX_MESH_INFERENCE_STEPS,
        )
        textured = values.get("textured")
        if textured not in (None, "true", "false"):
            raise HTTPException(
                status_code=400, detail="textured must be true or false"
            )
        image = values.get("image")
        if not isinstance(image, StarletteUploadFile):
            raise HTTPException(status_code=400, detail="An image upload is required")
        image_bytes = await image.read(MAX_MESH_IMAGE_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The image upload is empty")
        if len(image_bytes) > MAX_MESH_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="The image upload is too large")
        return model_uid, image_bytes, seed, steps, request_id, textured == "true"
    finally:
        await form.close()


def _request_credential(request: Request) -> str:
    headers = {key.lower(): value for key, value in request.headers.items()}
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        bearer_token = authorization[7:].strip()
        if bearer_token:
            return bearer_token
    return headers.get("x-api-key", "").strip()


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


_SUPPORTED_ANTHROPIC_VERSIONS = {"2023-06-01", "2026-10-21"}


_AUDIO_RESPONSE_MEDIA_TYPES = {
    "aac": "audio/aac",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "pcm": "audio/pcm",
    "wav": "audio/wav",
    "wave": "audio/wav",
    "webm": "audio/webm",
}


def _audio_response_media_type(response_format: Optional[str]) -> str:
    normalized_format = (response_format or "mp3").lower().lstrip(".")
    return _AUDIO_RESPONSE_MEDIA_TYPES.get(
        normalized_format, "application/octet-stream"
    )


def _apply_groovamusic_options(
    body: SpeechRequest, fields: Mapping[str, Any], kwargs: Dict[str, Any]
) -> None:
    # SpeechRequest accepts coerced strings and booleans for legacy TTS clients.
    if not isinstance(fields["input"], str):
        raise InvalidModelRequestError("GroovaMusic input must be a lyrics string.")
    if not isinstance(fields.get("stream", False), bool):
        raise InvalidModelRequestError("GroovaMusic stream must be a boolean.")
    if fields.get("response_format") is None:
        body.response_format = "wav"
    for name in ("instruct", "cot"):
        if name in fields:
            if name in kwargs:
                raise InvalidModelRequestError(
                    f"Provide {name} either at the top level or in kwargs, only once."
                )
            kwargs[name] = fields[name]


def _encode_embeddings_base64(embedding: Union[bytes, str]) -> str:
    """Encode dense vectors as base64 little-endian float32, as OpenAI does.

    Preserve token boundaries by encoding each row of a multi-vector embedding
    separately. Sparse embeddings and optional query weights stay unchanged.
    """

    def encode_row(row: List[float]) -> str:
        packed = struct.pack(f"<{len(row)}f", *row)
        return base64.b64encode(packed).decode("ascii")

    # Parsing the model's JSON dominates base64 encoding for batched vectors.
    if _embedding_from_json is None:
        result = json.loads(embedding)
    else:
        try:
            result = _embedding_from_json(embedding)
        except ValueError:
            # Preserve inputs accepted by the standard library.
            result = json.loads(embedding)
    for item in result.get("data") or []:
        vector = item.get("embedding")
        if isinstance(vector, list):
            if vector and isinstance(vector[0], list):
                item["embedding"] = [encode_row(row) for row in vector]
            else:
                item["embedding"] = encode_row(vector)
    return json.dumps(result)


def _validate_launch_string_fields(payload: dict) -> None:
    """Answer 400 when a launch field that must be a string is something else.

    A non-string ``model_uid`` reached ``strip()`` or a dict lookup and failed
    with a 500 that repeated the Python error.
    """
    for name in ("model_uid", "model_name", "model_type", "model_engine"):
        value = payload.get(name)
        if value is not None and not isinstance(value, str):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid input. The `{name}` field must be a string.",
            )


def _validate_replica(value: Any) -> int:
    """Validate and convert the ``replica`` field from a JSON payload.

    Accepts:
      - ``int`` (but not ``bool``, which is an ``int`` subclass in Python)
      - ``str`` representing a valid integer

    Rejects:
      - ``bool`` (``True`` / ``False``)
      - ``float`` (fractional values, ``Infinity``, ``NaN``)
      - ``None``
      - any other non-integral type

    Returns an ``int >= 1``.
    Raises ``HTTPException(400)`` on invalid input.
    """
    if isinstance(value, bool):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be an integer, "
            "got a boolean.",
        )
    if isinstance(value, float):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be an integer, "
            "got a float.",
        )
    try:
        replica = int(value)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be a valid integer.",
        )
    if replica < 1:
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `replica` field must be at least 1.",
        )
    return replica


def _validate_envs(value: Any) -> Optional[Dict[str, str]]:
    """Check the ``envs`` field of a launch payload."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `envs` field must be a JSON object "
            "mapping variable names to values.",
        )
    for key, val in value.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise HTTPException(
                status_code=400,
                detail="Invalid input. The `envs` field must map string "
                "variable names to string values.",
            )
    return value


def _validate_virtual_env_packages(value: Any) -> Optional[List[str]]:
    """Check the ``virtual_env_packages`` field of a launch payload."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `virtual_env_packages` field must be "
            "a list of strings.",
        )
    return value


def _validate_n_gpu(value: Any) -> Optional[Union[int, str]]:
    """Validate the ``n_gpu`` field from a JSON launch payload.

    Accepts ``None`` (CPU only), ``"auto"``, a non-negative ``int`` or a
    string holding one. Anything else is rejected with a 400: the worker only
    allocates GPUs for an ``int`` or ``"auto"``, so other values would launch
    the model without restricting its visible devices.
    """
    if value is None or value == "auto":
        return value
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            value = None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `n_gpu` field must be a non-negative "
            "integer, 'auto' or null.",
        )
    return value


def _parse_replica_config(payload: dict) -> Optional[List[ReplicaConfig]]:
    """Validate and parse per-replica placement from a launch payload."""
    replica_config_data = payload.get("replica_config")
    if replica_config_data is None:
        return None

    if (
        payload.get("worker_ip") is not None
        or payload.get("gpu_idx") is not None
        or payload.get("n_gpu", "auto") != "auto"
    ):
        raise HTTPException(
            status_code=400,
            detail="Cannot specify worker_ip / n_gpu / gpu_idx together with "
            "replica_config.",
        )

    try:
        return [ReplicaConfig.from_dict(item) for item in replica_config_data]
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid replica_config: {e}",
        )


def _validate_gpu_idx(value: Any, replica: int) -> Optional[List[int]]:
    """Validate the top-level ``gpu_idx`` field from a JSON launch payload.

    GPU indices must be distinct within each replica's slice. Different
    workers can use the same local indices.
    """
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, list) or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in value
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid input. The `gpu_idx` field must be a non-negative "
            "integer or a list of non-negative integers.",
        )
    if value:
        size, remainder = divmod(len(value), replica)
        if remainder:
            raise HTTPException(
                status_code=400,
                detail="Invalid input. Allocated gpu must be a multiple of replica.",
            )
        for start in range(0, len(value), size):
            if len(set(value[start : start + size])) != size:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid input. `gpu_idx` must be distinct within each replica.",
                )
    return value


def _log_setup_required_notice(setup_token: str) -> None:
    """Show the operator's bootstrap secret only while initial setup is pending."""
    logger.warning(
        "\n"
        + "=" * 60
        + "\n"
        + "  FIRST-RUN SETUP REQUIRED\n"
        + "  Setup token: %s\n"
        + "  Create the initial admin account at POST /v1/admin/setup\n"
        + "  (or via the web UI's setup page).\n"
        + "=" * 60,
        setup_token,
    )


class _GatewayNotConnected(Exception):
    """The provider connection failed before sending the request."""


class RESTfulAPI(CancelMixin):
    _gateway_models: Optional[dict[str, GatewayModel]] = None
    _gateway_client: Optional[httpx.AsyncClient] = None
    _provider_store: Optional[ProviderStore] = None
    _routed_model_store: Optional[RoutedModelStore] = None
    _allowed_ip_list: Optional[List[ipaddress.IPv4Network]] = None
    _cluster_metrics_task: Optional[asyncio.Task[None]] = None

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI) -> AsyncIterator[None]:
        # Keep the large startup heap out of full collections while continuing
        # to collect cycles created by requests. Extend any existing freeze
        # with the API startup graph; unfreeze only when this lifespan owns it.
        owns_gc_freeze = gc.get_freeze_count() == 0
        # A runtime may already have frozen a small startup graph. Include the
        # libraries initialized for this API even then; only undo a freeze that
        # this lifespan owns, keeping the pre-existing owner's policy intact.
        gc.collect()
        gc.freeze()
        jobs = getattr(getattr(_app, "state", None), "generation_tasks", None)
        try:
            if self._gateway_models:
                # Keep the API available to resolve a conflict. Discovery and
                # inference recheck ownership, including after an admin edit.
                try:
                    async with asyncio.timeout(5):
                        autostart = await self._gateway_autostart_uids()
                    conflicts = self._gateway_models.keys() & autostart
                    if conflicts:
                        logger.warning(
                            "Startup gateway aliases blocked by enabled autostart models: %s",
                            sorted(conflicts),
                        )
                except Exception:
                    logger.warning(
                        "Cannot verify startup gateway aliases against autostart",
                        exc_info=True,
                    )
            if jobs is not None and (jobs.root / "tasks.db").is_file():
                try:
                    await jobs.start()
                except Exception:
                    logger.exception("Unable to initialize generation history")
            if not is_metrics_disabled():
                self._cluster_metrics_task = asyncio.create_task(
                    self._cluster_metrics_update_loop(),
                    name="cluster-metrics-updater",
                )
            yield
        finally:
            if jobs is not None:
                await jobs.close()
            if owns_gc_freeze:
                gc.unfreeze()
            if getattr(self, "_benchmark_service", None) is not None:
                await self._benchmark_service.close()
            try:
                task = self._cluster_metrics_task
                self._cluster_metrics_task = None
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.warning(
                            "Cluster metrics updater failed during shutdown",
                            exc_info=True,
                        )
            finally:
                async with AsyncExitStack() as clients:
                    if self._gateway_client is not None:
                        clients.push_async_callback(self._gateway_client.aclose)
                        self._gateway_client = None
                    clients.push_async_callback(self._close_token_router_client)
                    clients.push_async_callback(self._close_elasticsearch_client)

    def __init__(
        self,
        supervisor_address: str,
        host: str,
        port: int,
        *,
        api_key_cache_enabled: bool = True,
    ):
        super().__init__()
        self._gateway_models = load_gateway_models()
        self._supervisor_address = supervisor_address
        self._host = host
        self._port = port
        self._supervisor_ref = None
        self._event_collector_ref = None
        self._advanced_auth_service = None
        self._auth_service: Any = None
        self._uid_to_model_name: dict = {}
        self._benchmark_service: Any = None

        # Authentication has two modes: the database-backed advanced auth
        # (enabled by default via XINFERENCE_AUTH_ADVANCED), and no auth at
        # all (XINFERENCE_AUTH_ADVANCED=0/false/no). When advanced auth is
        # disabled, _advanced_auth_service stays None and every endpoint is
        # served without authentication.
        #
        # These are resolved at construction time (not from module-level
        # constants) so a server started in a forked subprocess honors the
        # XINFERENCE_AUTH_ADVANCED value in its environment rather than a value
        # frozen when the parent first imported constants.
        if is_auth_advanced():
            jwt_secret_key = get_auth_jwt_secret_key()
            encryption_key = get_auth_encryption_key()
            if not jwt_secret_key:
                raise SystemExit(
                    "ERROR: XINFERENCE_AUTH_JWT_SECRET_KEY must be set when using advanced auth."
                )
            if not encryption_key:
                raise SystemExit(
                    "ERROR: XINFERENCE_AUTH_ENCRYPTION_KEY must be set when using advanced auth."
                )
            from .oauth2.advanced.auth_service import AdvancedAuthService

            self._advanced_auth_service = AdvancedAuthService(
                db_path=XINFERENCE_AUTH_DB_PATH,
                jwt_secret_key=jwt_secret_key,
                encryption_key=encryption_key,
                api_key_cache_enabled=api_key_cache_enabled,
            )
            self._provider_store = ProviderStore(
                Path(XINFERENCE_HOME) / "gateway" / "providers.enc",
                encryption_key,
                set(self._gateway_models or {}),
            )
            self._auth_service = self._advanced_auth_service
            setup_token = self._advanced_auth_service.setup_token
            if setup_token is not None:
                _log_setup_required_notice(setup_token)

        from ..core.launch_history_store import create_launch_history_store
        from ..core.model_favorites_store import create_model_favorites_store

        self._model_favorites_store = create_model_favorites_store(
            XINFERENCE_AUTH_DB_PATH,
            self._advanced_auth_service.db if self._advanced_auth_service else None,
        )

        self._launch_history_store = create_launch_history_store(
            XINFERENCE_LAUNCH_HISTORY_DB_PATH,
            service="api",
            auth_store=(
                self._advanced_auth_service.db if self._advanced_auth_service else None
            ),
        )

        from ..core.monitor_config_store import MonitorConfigStore

        self._monitor_config_store = MonitorConfigStore(
            XINFERENCE_MONITOR_CONFIG_DB_PATH
        )

        from ..core.system_settings_store import initialize_system_settings

        self._system_settings_store = initialize_system_settings(
            XINFERENCE_SYSTEM_SETTINGS_PATH
        )

        from ..core.observability_settings_store import (
            initialize_observability_settings,
        )

        self._observability_settings_store = initialize_observability_settings(
            XINFERENCE_SYSTEM_SETTINGS_PATH
        )

        self._router = APIRouter(route_class=ModelRequestLoggingRoute)
        self._elasticsearch_client: Optional[aiohttp.ClientSession] = None
        self._token_router_client: Optional[httpx.AsyncClient] = None
        self._cluster_metrics_task = None
        self._app = FastAPI(lifespan=self._lifespan)
        self._replica_drain_requests = ReplicaDrainRequests()
        self._app.add_middleware(
            ReplicaDrainMiddleware, tracker=self._replica_drain_requests
        )
        # Initialize allowed IP list once
        self._init_allowed_ip_list()

    def _init_allowed_ip_list(self):
        """Initialize the allowed IP list from environment variable."""
        if RESTfulAPI._allowed_ip_list is None:
            # ie: export XINFERENCE_ALLOWED_IPS=192.168.1.0/24
            allowed_ips = XINFERENCE_ALLOWED_IPS
            if allowed_ips:
                RESTfulAPI._allowed_ip_list = []
                for ip in allowed_ips.split(","):
                    ip = ip.strip()
                    try:
                        # Try parsing as network/CIDR
                        if "/" in ip:
                            RESTfulAPI._allowed_ip_list.append(ipaddress.ip_network(ip))
                        else:
                            # Parse as single IP
                            RESTfulAPI._allowed_ip_list.append(
                                ipaddress.ip_network(f"{ip}/32")
                            )
                    except ValueError:
                        logger.error(
                            f"Invalid IP address or network: {ip}", exc_info=True
                        )
                        continue

    def _is_ip_allowed(self, ip: str) -> bool:
        """Check if an IP is allowed based on configured rules."""
        if not RESTfulAPI._allowed_ip_list:
            return True

        try:
            client_ip = ipaddress.ip_address(ip)
            return any(
                client_ip in allowed_net for allowed_net in RESTfulAPI._allowed_ip_list
            )
        except ValueError:
            return False

    def is_authenticated(self):
        return self._advanced_auth_service is not None

    def _check_model_access(
        self,
        request,
        model_uid: str,
        model_type: Optional[str] = None,
        *,
        token: Optional[str] = None,
    ):
        if not self._advanced_auth_service:
            return
        # An authenticated browser WebSocket can have no credential headers.
        entry = getattr(request.state, "authenticated_api_key", None)
        if entry is not None:
            allowed = entry.has_model_access(model_uid, model_type)
        else:
            token = token or _request_credential(request)
            if not token:
                return
            allowed = self._advanced_auth_service.validate_model_access(
                token, model_uid, model_type
            )
        if not allowed:
            request.state._audit_model_uid = model_uid
            request.state._audit_model_type = model_type or ""
            request.state.audit_status = "denied"
            raise InferenceRequestRejected(
                403,
                f"API key does not have access to model: {model_uid}",
                reason="model_access_denied",
            )
        # Store audit context for deferred recording after request completes
        request.state._audit_model_uid = model_uid
        request.state._audit_model_type = model_type or ""

    def _record_audit(
        self,
        request,
        model_uid: str,
        model_type: str,
        status: str,
        latency_s: float = 0.0,
    ):
        if not self._advanced_auth_service:
            return
        identity = getattr(request.state, "audit_identity", {}) or {}
        if identity.get("auth_type") != "api_key":
            return
        username = identity.get("user", "")
        api_key_name = identity.get("api_key_name", "")
        api_key_prefix = identity.get("api_key_prefix", "")

        model_name = (
            getattr(request.state, "model_name", "")
            or self._uid_to_model_name.get(model_uid, "")
            or ""
        )

        from ..core import metrics as _metrics
        from .oauth2.advanced.audit import record_audit_event

        record_audit_event(
            user=username,
            api_key_name=api_key_name,
            api_key_prefix=api_key_prefix,
            model_id=model_uid,
            model_name=model_name,
            model_type=model_type,
            endpoint=request.url.path,
            status=status,
            latency_ms=round(latency_s * 1000, 1),
            client_ip=request.client.host if request.client else "",
            category="inference",
            auth_type="api_key",
            method=request.method,
            status_code=getattr(request.state, "audit_status_code", 0),
            request_id=str(getattr(request.state, "model_request_id", "") or ""),
        )
        request.state.audit_recorded = True
        _requests_total = getattr(_metrics, "api_key_requests_total", None)
        if _requests_total is not None:
            _requests_total.inc(
                {
                    "user": username,
                    "api_key_name": api_key_name,
                    "model_id": model_uid,
                    "model_name": model_name,
                    "model_type": model_type,
                    "status": status,
                }
            )
        _duration = getattr(_metrics, "api_key_request_duration_seconds", None)
        if _duration is not None:
            _duration.observe(
                {
                    "model_id": model_uid,
                    "model_type": model_type,
                    "model_name": model_name,
                },
                latency_s,
            )

    def _record_admin_audit(
        self,
        request: Request,
        status: str,
        latency_s: float = 0.0,
        status_code: int = 0,
        category: str = "",
    ) -> None:
        if not self._advanced_auth_service:
            return
        identity = getattr(request.state, "audit_identity", {}) or {}
        username = str(identity.get("user", ""))
        api_key_name = str(identity.get("api_key_name", ""))
        api_key_prefix = str(identity.get("api_key_prefix", ""))
        auth_type = str(identity.get("auth_type", ""))
        if not username and not auth_type:
            token = request.headers.get("Authorization", "").replace("Bearer ", "")
            if token:
                payload = self._advanced_auth_service.verify_access_token(token)
                username = payload.get("sub", "") if payload else ""
                auth_type = "jwt" if payload else ""

        from .oauth2.advanced.audit import classify_endpoint, record_audit_event

        record_audit_event(
            user=username,
            api_key_name=api_key_name,
            api_key_prefix=api_key_prefix,
            model_id=str(getattr(request.state, "audit_model_id", "") or ""),
            model_name=str(getattr(request.state, "audit_model_name", "") or ""),
            model_type=str(getattr(request.state, "audit_model_type", "") or ""),
            endpoint=request.url.path,
            status=status,
            latency_ms=round(latency_s * 1000, 1),
            client_ip=request.client.host if request.client else "",
            category=category or classify_endpoint(request.url.path),
            auth_type=auth_type,
            method=request.method,
            status_code=status_code,
            request_id=str(getattr(request.state, "model_request_id", "") or ""),
        )
        request.state.audit_recorded = True

    async def _audit_middleware(self, request: Request, call_next):
        from .oauth2.advanced.audit import (
            classify_endpoint,
            should_skip_audit,
            should_skip_completed_audit,
        )

        started = time.perf_counter()
        request_id = get_model_request_id(request)
        try:
            response = await call_next(request)
        except Exception:
            if (
                self._advanced_auth_service
                and not should_skip_audit(request.url.path)
                and not getattr(request.state, "audit_recorded", False)
            ):
                request.state.audit_status_code = 500
                self._record_admin_audit(
                    request,
                    "error",
                    time.perf_counter() - started,
                    status_code=500,
                )
            raise

        response.headers.setdefault("X-Request-ID", request_id)
        if (
            not self._advanced_auth_service
            or should_skip_audit(request.url.path)
            or getattr(request.state, "audit_recorded", False)
        ):
            return response

        status_code = response.status_code
        if should_skip_completed_audit(request.method, request.url.path, status_code):
            return response

        latency_s = time.perf_counter() - started
        request.state.audit_status_code = status_code
        model_uid = getattr(request.state, "_audit_model_uid", "")
        audit_status = getattr(request.state, "audit_status", "")
        if not audit_status:
            if status_code < 400:
                audit_status = "success"
            elif model_uid and status_code == 404:
                audit_status = "model_not_found"
            elif request.method == "POST" and request.url.path == "/token":
                audit_status = "login_failed"
            else:
                audit_status = "error"

        if model_uid:
            model_type = getattr(request.state, "_audit_model_type", "")
            self._record_audit(request, model_uid, model_type, audit_status, latency_s)
        if not getattr(request.state, "audit_recorded", False):
            if model_uid:
                request.state.audit_model_id = model_uid
                request.state.audit_model_type = getattr(
                    request.state, "_audit_model_type", ""
                )
            self._record_admin_audit(
                request,
                audit_status,
                latency_s,
                status_code=status_code,
                category=classify_endpoint(request.url.path),
            )
        return response

    @staticmethod
    def _is_context_length_error(e: Exception) -> bool:
        from ..model.llm.context_length import (
            ContextLengthExceeded,
            parse_vllm_prompt_length_error,
        )

        message = str(e)
        return (
            isinstance(e, ContextLengthExceeded)
            or bool(
                re.search(
                    r"Multimodal input uses \d+ tokens, leaving no output capacity "
                    r"within max_model_len=\d+",
                    message,
                )
            )
            or parse_vllm_prompt_length_error(message) is not None
        )

    @staticmethod
    def _get_model_operation_error(
        payload: Any,
    ) -> Optional[Dict[str, Any]]:
        from ..model.llm.context_length import (
            MODEL_OPERATION_ERROR_KEY,
            MODEL_OPERATION_ERROR_VERSION,
        )

        if not isinstance(payload, dict) or MODEL_OPERATION_ERROR_KEY not in payload:
            return None
        error = payload.get(MODEL_OPERATION_ERROR_KEY)
        if (
            not isinstance(error, dict)
            or error.get("version") != MODEL_OPERATION_ERROR_VERSION
            or not isinstance(error.get("operation"), str)
            or not isinstance(error.get("kind"), str)
        ):
            return {
                "version": MODEL_OPERATION_ERROR_VERSION,
                "operation": "unknown",
                "kind": "internal_error",
                "message": "The model returned an invalid operation error response.",
            }
        return error

    @staticmethod
    def _compat_multimodal_preflight() -> Dict[str, Any]:
        return {
            "mode": "compat_fallback",
            "limits": {"image": 2, "video": 2, "audio": 2},
            "input_tokens": None,
            "max_model_len": None,
            "effective_max_tokens": None,
        }

    @staticmethod
    def _handle_structured_preflight_error(
        error: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        from ..model.llm.context_length import (
            CONTEXT_LENGTH_EXCEEDED_DETAIL,
            INVALID_MULTIMODAL_INPUT_DETAIL,
            normalize_runtime_positive_int,
        )

        def _enum(value: Any, allowed: frozenset) -> str:
            return value if isinstance(value, str) and value in allowed else "unknown"

        operation = _enum(error.get("operation"), _MULTIMODAL_PREFLIGHT_OPERATIONS)
        kind = _enum(error.get("kind"), _MULTIMODAL_PREFLIGHT_KINDS)
        stage = _enum(error.get("stage"), _MULTIMODAL_PREFLIGHT_STAGES)
        diagnostic_code = _enum(
            error.get("diagnostic_code"),
            _MULTIMODAL_PREFLIGHT_DIAGNOSTIC_CODES,
        )
        engine_error_type = error.get("engine_error_type")
        if not isinstance(
            engine_error_type, str
        ) or not _ENGINE_ERROR_TYPE_RE.fullmatch(engine_error_type):
            engine_error_type = "unknown"
        input_tokens = normalize_runtime_positive_int(error.get("input_tokens"))
        max_model_len = normalize_runtime_positive_int(error.get("max_model_len"))
        log_level = (
            logging.INFO
            if kind in {"context_length_exceeded", "multimodal_limit_exceeded"}
            else (
                logging.WARNING
                if kind
                in {
                    "invalid_multimodal_input",
                    "unsupported",
                    "preflight_unavailable",
                }
                else logging.ERROR
            )
        )
        logger.log(
            log_level,
            "Multimodal preflight result: operation=%s kind=%s stage=%s "
            "diagnostic_code=%s engine_error_type=%s input_tokens=%s "
            "max_model_len=%s",
            operation,
            kind,
            stage,
            diagnostic_code,
            engine_error_type,
            input_tokens,
            max_model_len,
        )
        if kind == "context_length_exceeded":
            raise InferenceRequestRejected(
                400, CONTEXT_LENGTH_EXCEEDED_DETAIL, reason="context_length_exceeded"
            )
        if kind == "invalid_multimodal_input":
            raise InferenceRequestRejected(
                400, INVALID_MULTIMODAL_INPUT_DETAIL, reason="multimodal_input"
            )
        if kind == "multimodal_limit_exceeded":
            detail = error.get("message")
            if not isinstance(detail, str):
                detail = INVALID_MULTIMODAL_INPUT_DETAIL
            raise InferenceRequestRejected(400, detail, reason="multimodal_limit")
        if kind == "unsupported":
            return RESTfulAPI._compat_multimodal_preflight()
        if kind == "preflight_unavailable":
            raise HTTPException(
                status_code=503,
                detail="Multimodal request preflight is temporarily unavailable.",
            )
        raise HTTPException(
            status_code=500,
            detail="Multimodal request preflight failed.",
        )

    @staticmethod
    def _model_request_error_detail(e: Exception) -> Optional[str]:
        if isinstance(e, ValueError) and str(e).endswith(
            (
                "This vLLM V1 version does not support cache_salt",
                "cache_salt on legacy vLLM requires Xavier",
                "cache_salt is not supported by this model engine",
            )
        ):
            return "The model backend does not support cache_salt for this request."
        if isinstance(e, InvalidModelRequestError):
            return e.client_message
        return None

    @staticmethod
    def handle_request_limit_error(e: Exception, *, sanitize: bool = False):
        from ..model.llm.context_length import (
            CONTEXT_LENGTH_EXCEEDED_DETAIL,
            ContextLengthExceeded,
        )
        from ..request_priority import PRIORITY_ERROR_MESSAGES

        request_error = RESTfulAPI._model_request_error_detail(e)
        if request_error is not None:
            raise InferenceRequestRejected(
                400,
                request_error,
                reason=(
                    "invalid_model_request"
                    if isinstance(e, InvalidModelRequestError)
                    else "cache_salt_unsupported"
                ),
            )
        message = str(e)
        if isinstance(e, ValueError):
            for detail in PRIORITY_ERROR_MESSAGES:
                if message.endswith(detail):
                    raise InferenceRequestRejected(
                        400, detail, reason="invalid_priority"
                    )
        context_error = isinstance(e, ContextLengthExceeded)
        if sanitize and RESTfulAPI._is_context_length_error(e):
            context_error = True
        if sanitize:
            multimodal_limit = re.search(
                r"At most \d+ (?:image|video|audio)\(s\) may be provided in one "
                r"prompt; received \d+\.",
                message,
            )
            if multimodal_limit:
                raise InferenceRequestRejected(
                    400, multimodal_limit.group(0), reason="multimodal_limit"
                )
        if sanitize and isinstance(e, ValueError):
            if re.search(
                r"(?:Invalid|Empty) (?:base64 )?data URI"
                r"(?: for (?:image_url|video_url))?$",
                message,
            ):
                raise InferenceRequestRejected(
                    400, "Invalid media data URI.", reason="invalid_media_data_uri"
                )
        if context_error:
            raise InferenceRequestRejected(
                400,
                CONTEXT_LENGTH_EXCEEDED_DETAIL if sanitize else str(e),
                reason="context_length_exceeded",
            )
        if isinstance(e, RequestQueueFullError):
            raise InferenceRequestRejected(
                429,
                "Rate limit reached" if sanitize else message,
                reason="request_queue_full",
                headers={"Retry-After": "1"},
            )
        if "Rate limit reached" in message or (
            sanitize and isinstance(e, HTTPException) and e.status_code == 429
        ):
            raise InferenceRequestRejected(
                429,
                "Rate limit reached" if sanitize else str(e),
                reason="rate_limited",
            )

    @staticmethod
    def _chat_completion_error_detail(exc: Optional[Exception] = None) -> str:
        """Return a client-safe error while preserving the original in logs/events."""
        from ..model.llm.tool_controls import StrictToolArgumentsError

        if isinstance(exc, StrictToolArgumentsError):
            return exc.client_message
        return "The chat completion request failed. Check the server logs for details."

    @staticmethod
    def _count_multimodal_items(messages: List[dict], item_type: str) -> int:
        count = 0
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == f"{item_type}_url" or item_type in item:
                    count += 1
        return count

    @staticmethod
    def _set_trace_model(model_uid: Optional[str]) -> None:
        if not model_uid:
            return

        try:
            from opentelemetry.trace import get_current_span

            span = get_current_span()
            if span is not None and span.is_recording():
                span.set_attribute("xinference.model_uid", model_uid)
        except ImportError:
            return
        except Exception:
            logger.debug("Failed to attach model uid to current trace span.")

    @staticmethod
    def _set_trace_model_type(model_type: Optional[str]) -> None:
        if not model_type:
            return

        try:
            from opentelemetry.trace import get_current_span

            span = get_current_span()
            if span is not None and span.is_recording():
                span.set_attribute("xinference.model_type", model_type)
        except ImportError:
            return
        except Exception:
            logger.debug("Failed to attach model type to current trace span.")

    async def _get_supervisor_ref(self) -> xo.ActorRefType[SupervisorActor]:
        if self._supervisor_ref is None:
            self._supervisor_ref = await xo.actor_ref(
                address=self._supervisor_address, uid=SupervisorActor.default_uid()
            )
        return self._supervisor_ref

    async def _get_event_collector_ref(self) -> xo.ActorRefType[EventCollectorActor]:
        if self._event_collector_ref is None:
            self._event_collector_ref = await xo.actor_ref(
                address=self._supervisor_address, uid=EventCollectorActor.default_uid()
            )
        return self._event_collector_ref

    async def _report_error_event(self, model_uid: Optional[str], content: str) -> None:
        if model_uid is None:
            return
        try:
            event_collector_ref = await self._get_event_collector_ref()
            await event_collector_ref.report_event(
                model_uid,
                Event(
                    event_type=EventType.ERROR,
                    event_ts=int(time.time()),
                    event_content=content,
                ),
            )
        except Exception:
            logger.exception(
                "Report error event failed, model: %s, content: %s", model_uid, content
            )

    def _get_elasticsearch_client(self) -> aiohttp.ClientSession:
        client = getattr(self, "_elasticsearch_client", None)
        if client is None or client.closed:
            client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
            self._elasticsearch_client = client
        return client

    async def _close_elasticsearch_client(self) -> None:
        client = getattr(self, "_elasticsearch_client", None)
        if client is not None:
            await client.close()
            self._elasticsearch_client = None

    def _get_token_router_client(self) -> httpx.AsyncClient:
        client = getattr(self, "_token_router_client", None)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=None, follow_redirects=False)
            self._token_router_client = client
        return client

    async def _close_token_router_client(self) -> None:
        client = getattr(self, "_token_router_client", None)
        if client is not None:
            await client.aclose()
            self._token_router_client = None

    async def _open_token_router_chat_completion(
        self,
        request: Request,
        raw_body: Dict[str, Any],
        runtime: Dict[str, Any],
        *,
        forward_external_credential: bool = True,
    ) -> tuple[httpx.Response, str]:
        request_id = get_model_request_id(request)
        upstream_url = f"{runtime['endpoint']}/v1/chat/completions"
        client = self._get_token_router_client()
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
        self,
        request: Request,
        raw_body: Dict[str, Any],
        runtime: Dict[str, Any],
    ) -> Response:
        request_id = get_model_request_id(request)
        endpoint = runtime["endpoint"]
        upstream_url = f"{endpoint}/v1/chat/completions"
        client = self._get_token_router_client()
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
        return await self._relay_chat_response(
            request, upstream_response, response_headers, is_stream, runtime
        )

    async def _gateway_targets(
        self, uid: Optional[str] = None
    ) -> dict[str, GatewayModel]:
        configured = self._gateway_models or {}
        if self._provider_store is None:
            return configured
        try:
            managed = await asyncio.to_thread(self._provider_store.models)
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
            raise HTTPException(
                409, "Gateway alias is also defined in the startup file"
            )
        return {
            k: v for k, v in {**configured, **managed}.items() if k not in conflicts
        }

    async def _gateway_autostart_uids(self) -> set[str]:
        # Waiting for a worker or retrying a launch still reserves the UID.
        supervisor = await self._get_supervisor_ref()
        summary = await supervisor.get_autostart_model_summary()
        return {row["model_uid"] for row in summary["models"] if row["enabled"]}

    async def _gateway_conflicts(
        self, aliases: set[str], physical: Optional[dict] = None
    ) -> set[str]:
        # list_virtual_models skips disabled routers, but they still own the UID.
        try:
            async with asyncio.timeout(5):
                supervisor = await self._get_supervisor_ref()
                if physical is None:
                    physical = await supervisor.list_models()
                # Loading models can already own a UID before list_models
                # advertises it. Query in bulk, not once per provider binding.
                claimed, routers, instances = await asyncio.gather(
                    self._gateway_autostart_uids(),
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

    async def _check_gateway_alias(self, model_uid: str) -> None:
        # Recheck before egress, including pending local launches and router
        # configurations added on another API host since the provider was saved.
        try:
            async with asyncio.timeout(5):
                supervisor = await self._get_supervisor_ref()
                autostart, runtime, available = await asyncio.gather(
                    self._gateway_autostart_uids(),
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

    @staticmethod
    def _local_only(request: Request) -> bool:
        values = request.headers.getlist("X-Xinference-Local-Only")
        if not values:
            return False
        if len(values) != 1 or values[0].lower() not in ("true", "false"):
            raise HTTPException(400, "Expected X-Xinference-Local-Only: true or false")
        return values[0].lower() == "true"

    def _check_route_target(
        self, request: Request, route: RoutedModel, uid: str
    ) -> None:
        self._check_model_access(request, uid, "LLM")
        # Attribute successful calls to the public model, denials to the failed check.
        request.state._audit_model_uid = route.uid

    async def _next_routed_target(
        self, request: Request, route: RoutedModel, remaining: deque[str], payload: dict
    ) -> Union[str, Response]:
        """Consume candidates until a local UID needs placement or a provider responds."""
        while remaining:
            uid = remaining.popleft()
            external = uid.startswith("external:")
            if external and "cache_salt" in payload:
                continue
            self._check_route_target(request, route, uid)
            # Earlier attempts can wait for replicas or connections. Recheck
            # ownership and consent before using another target.
            await self._check_gateway_alias(route.uid)
            if external or uid != route.targets[0]:
                if await routed_models.lookup(self, route.uid) != route:
                    raise HTTPException(409, "Routed model changed during selection")
            attempt = request.state.chat_route_trace.start(uid)
            if not external:
                return uid

            provider = (await self._gateway_targets(uid)).get(uid)
            if provider is None:
                attempt.result = "alias_unavailable"
                continue
            try:
                return await self._proxy_gateway_chat(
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
        self,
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
        await self._check_gateway_alias(model_uid)
        if self._gateway_client is None:
            self._gateway_client = httpx.AsyncClient(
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
                upstream = await self._gateway_client.send(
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
                    relay_headers["content-encoding"] = upstream.headers[
                        "content-encoding"
                    ]
                return await self._relay_chat_response(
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

    @staticmethod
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
                    raise httpx.RemoteProtocolError(
                        "External chat response is too large"
                    )
                response_body.extend(chunk)
        finally:
            await upstream_response.aclose()
        return Response(
            content=bytes(response_body),
            status_code=upstream_response.status_code,
            headers=response_headers,
        )

    def serve(
        self,
        logging_conf: Optional[dict] = None,
        *,
        server_factory: Optional[Callable[[Config], Server]] = None,
        sockets: Optional[List[socket.socket]] = None,
    ):
        # Optional fastapi-guard security middleware (no-op when disabled).
        # Attached FIRST so it nests INSIDE both CORS and the audited IP
        # middleware (Starlette runs the last-added middleware outermost):
        # the effective chain is audit/IP -> CORS -> guard -> app, so guard's
        # own rejections (403/429) leave with CORS headers (cross-origin
        # browser clients can read them) and still pass through the audit
        # wrapper keeping X-Request-ID, while the XINFERENCE_ALLOWED_IPS
        # allowlist stays first in line on the way in.
        from .guard_integration import attach_guard, uvicorn_forwarded_allow_ips

        attach_guard(self._app)

        self._app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "X-Xinference-Error-Code",
                "Retry-After",
                "X-Request-ID",
                *ROUTER_HEADERS,
            ],
        )

        async def ip_restriction_middleware(request: Request, call_next):
            client_ip = request.client.host
            if not self._is_ip_allowed(client_ip):
                return PlainTextResponse(
                    status_code=403, content=f"Access denied for IP: {client_ip}\n"
                )
            response = await call_next(request)
            return response

        @self._app.middleware("http")
        async def audited_ip_middleware(request: Request, call_next):
            async def check_ip(inner_request):
                return await ip_restriction_middleware(inner_request, call_next)

            response = await self._audit_middleware(request, check_ip)
            if request.url.path == "/v1/meshes/generations":
                return _guard_mesh_stream_failure(request, response)
            return _guard_speech_stream_failure(request, response)

        # Initialise OpenTelemetry tracing & metrics (no-op when disabled)
        from .. import constants as xinference_constants

        if xinference_constants.XINFERENCE_ENABLE_OTEL:
            try:
                from ..core.otel import setup_otel

                setup_otel(self._app, register_worker_metrics=False)
            except Exception:
                logger.exception(
                    "Failed to initialise OpenTelemetry — continuing without OTEL."
                )

        @self._app.exception_handler(RequestValidationError)
        async def validation_exception_handler(
            request: Request, exc: RequestValidationError
        ):
            return JSONResponse(
                status_code=422,
                content={"detail": _json_safe_errors(jsonable_encoder(exc.errors()))},
            )

        @self._app.exception_handler(StarletteHTTPException)
        async def http_exception_handler(request: Request, exc: StarletteHTTPException):
            headers = getattr(exc, "headers", None)
            if not is_body_allowed_for_status_code(exc.status_code):
                return Response(status_code=exc.status_code, headers=headers)
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": _json_safe_errors(exc.detail)},
                headers=headers,
            )

        @self._app.exception_handler(500)
        async def internal_exception_handler(request: Request, exc: Exception):
            logger.exception("Handling request %s failed: %s", request.url, exc)
            return PlainTextResponse(
                status_code=500, content=f"Internal Server Error: {exc}"
            )

        # Attach API instance for dependency injection (Depends(get_api), etc.)
        self._app.state.api = self
        self._app.state.advanced_auth = self._advanced_auth_service
        self._app.state.monitor_config_store = self._monitor_config_store
        self._app.state.system_settings_store = self._system_settings_store
        self._app.state.observability_settings_store = (
            self._observability_settings_store
        )

        # Register all domain routes from routers/ modules
        from .routers import register_all_routes

        register_all_routes(self)

        # Register advanced auth routes if enabled
        if self._advanced_auth_service:
            from .oauth2.advanced.routes import register_advanced_auth_routes

            # Security/rate-limit admin routes are registered by
            # register_advanced_auth_routes; do not register them twice.
            register_advanced_auth_routes(self)

            from ..constants import XINFERENCE_OIDC_ENABLED

            if XINFERENCE_OIDC_ENABLED:
                from .oauth2.advanced.oidc import (
                    register_oidc_routes,
                    validate_oidc_config,
                )

                validate_oidc_config()
                register_oidc_routes(self)

        from ..extensions import APIExtensionContext, configure_api, get_extensions

        if get_extensions():
            configure_api(
                APIExtensionContext(
                    app=self._app,
                    router=self._router,
                    auth_service=self._auth_service,
                    auth_enabled=self.is_authenticated(),
                    get_supervisor_ref=self._get_supervisor_ref,
                )
            )

        if is_metrics_disabled():
            logger.info(
                "Supervisor metrics is disabled due to the environment XINFERENCE_DISABLE_METRICS=1"
            )
            self._app.include_router(self._router)
        else:
            # Only remove MetricsMiddleware's HTTP counters to avoid duplicates
            # on restart; preserve xinference:* custom metrics registered at
            # module level in metrics.py.
            from ..core.metrics import _WORKER_ONLY_METRICS

            for collector in list(REGISTRY.get_all()):
                if not collector.name.startswith("xinference:"):
                    REGISTRY.deregister(collector.name)
                elif collector.name in _WORKER_ONLY_METRICS:
                    REGISTRY.deregister(collector.name)
            self._app.add_middleware(MetricsMiddleware)
            self._app.include_router(self._router)
            self._app.add_route("/metrics", metrics)

        # Check all the routes returns Response.
        # This is to avoid `jsonable_encoder` performance issue:
        # https://github.com/xorbitsai/inference/issues/647
        invalid_routes = []
        try:
            for router in self._router.routes:
                from starlette.routing import WebSocketRoute

                if isinstance(router, WebSocketRoute):
                    continue
                return_annotation = router.endpoint.__annotations__.get("return")
                # Resolve string annotations (e.g. under __future__ annotations)
                if isinstance(return_annotation, str):
                    try:
                        hints = get_type_hints(router.endpoint)
                        return_annotation = hints.get("return")
                    except Exception:
                        pass
                    # Fallback: resolve by name from the endpoint's module globals
                    if isinstance(return_annotation, str):
                        globals = getattr(router.endpoint, "__globals__", {})
                        return_annotation = globals.get(
                            return_annotation, return_annotation
                        )
                if not inspect.isclass(return_annotation) or not issubclass(
                    return_annotation, Response
                ):
                    invalid_routes.append(
                        (router.path, router.endpoint, return_annotation)
                    )
        except Exception:
            pass  # In case that some Python version does not have __annotations__
        if invalid_routes:
            raise Exception(
                f"The return value type of the following routes is not Response: \n"
                f"{pprint.pformat(invalid_routes)}"
            )

        try:
            package_file_path = __import__("xinference").__file__
            assert package_file_path is not None
            lib_location = os.path.abspath(os.path.dirname(package_file_path))
        except ImportError as e:
            raise ImportError(f"Xinference is imported incorrectly: {e}")

        ui_dist_location = os.environ.get(
            "XINFERENCE_FRONTEND_DIST_DIR",
            os.path.join(lib_location, "ui", "web", "dist"),
        )
        if not mount_frontend(self._app, Path(ui_dist_location)):
            warnings.warn(
                f"""
            The Xinference web UI is not built at expected directory: {ui_dist_location}
            The API keeps serving without the web UI. To enable it, build the
            frontend static export from the repository "frontend/" directory with
            "npm ci && npm run build" (this stages the export at the directory
            above), or set XINFERENCE_FRONTEND_DIST_DIR to an export directory,
            and restart. For frontend development, run "npm run dev" instead.
            """
            )

        config = Config(
            app=self._app,
            host=self._host,
            port=self._port,
            log_config=logging_conf,
            proxy_headers=True,
            # With the guard enabled, only explicitly trusted proxies may
            # rewrite the client address from X-Forwarded-For; trusting any
            # peer here would let a direct client forge its identity before
            # guard (or the allowlist above) ever sees the request.
            # No-op ("*") when the guard is disabled.
            forwarded_allow_ips=uvicorn_forwarded_allow_ips(),
            # Slow HTTP DoS (Slowloris) protection, see xinference/core/http_protocol.py
            http=create_hardened_http_protocol(XINFERENCE_HTTP_REQUEST_TIMEOUT),
            timeout_keep_alive=XINFERENCE_HTTP_TIMEOUT_KEEP_ALIVE,
            limit_concurrency=XINFERENCE_HTTP_LIMIT_CONCURRENCY,
        )
        server = (server_factory or Server)(config)
        if sockets is None:
            server.run()
        else:
            server.run(sockets=sockets)

    async def _cluster_metrics_update_loop(self):
        """Periodically refresh Supervisor-side Prometheus Gauges (every 15s)."""
        from ..core.metrics import update_cluster_metrics, update_security_gauges

        while True:
            try:
                supervisor_ref = await self._get_supervisor_ref()
                cluster_data = await supervisor_ref.get_cluster_metrics_data()
                models_data = await supervisor_ref.list_models()
                update_cluster_metrics(
                    cluster_data,
                    models_data,
                    supervisor_address=self._supervisor_address,
                )
                if self._advanced_auth_service:
                    update_security_gauges(self._advanced_auth_service)
            except asyncio.CancelledError:
                raise
            except (ConnectionError, xo.ActorNotExist, xo.ServerClosed) as e:
                logger.warning("Failed to update cluster metrics: %s", e)
            except Exception:
                logger.warning("Failed to update cluster metrics", exc_info=True)

            await asyncio.sleep(15)

    async def _get_builtin_prompts(self) -> JSONResponse:
        """
        For internal usage
        """
        try:
            data = await (await self._get_supervisor_ref()).get_builtin_prompts()
            return JSONResponse(content=data)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def _get_builtin_families(self) -> JSONResponse:
        """
        For internal usage
        """
        try:
            data = await (await self._get_supervisor_ref()).get_builtin_families()
            return JSONResponse(content=data)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def build_llm_registration_from_config(
        self, request: Request
    ) -> JSONResponse:
        try:
            body = AutoConfigLLMRequest.parse_obj(await _read_json(request))
            from ..model.llm.config_parser import (
                build_llm_registration_from_local_config,
            )

            data = build_llm_registration_from_local_config(
                model_path=body.model_path,
                model_family=body.model_family,
            )
            return JSONResponse(content=data)
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def list_models(self) -> JSONResponse:
        from .oauth2.advanced.audit import model_cache_revision, refresh_model_metadata

        revision = model_cache_revision()
        try:
            supervisor_ref = await self._get_supervisor_ref()
            physical_models = await supervisor_ref.list_models()
            if XINFERENCE_TOKEN_ROUTER_ENABLED:
                virtual_models = await supervisor_ref.list_virtual_models()
                models = {**physical_models, **virtual_models}
            else:
                models = physical_models
            targets = {
                uid: target.info(uid)
                for uid, target in (await self._gateway_targets()).items()
            }
            targets.update(await routed_models.active_models(self))
            if targets:
                try:
                    conflicts = await self._gateway_conflicts(
                        set(targets), physical_models
                    )
                except HTTPException:
                    # The failed check was logged. Keep local models visible.
                    pass
                else:
                    # A startup change or concurrent registration can cause an
                    # ambiguous UID. Do not advertise a model that returns 409.
                    models = {**targets, **models}
                    for uid in conflicts:
                        models.pop(uid, None)

            model_list = []
            refresh_cache = revision == model_cache_revision()
            for model_id, model_info in models.items():
                if refresh_cache:
                    name = model_info.get("model_name", model_id)
                    self._uid_to_model_name[model_id] = name
                    refresh_model_metadata(
                        model_id, name, model_info.get("model_type", "")
                    )
                model_list.append(
                    {
                        "id": model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "xinference",
                        **model_info,
                    }
                )
            response = {"object": "list", "data": model_list}

            return JSONResponse(content=response)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def anthropic_list_models(self) -> JSONResponse:
        """Anthropic-compatible models endpoint"""
        try:
            # Get running models from xinference
            running_models = await (await self._get_supervisor_ref()).list_models()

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

    async def anthropic_get_model(self, model_id: str) -> JSONResponse:
        """Anthropic-compatible model retrieval endpoint"""
        try:
            models = await (await self._get_supervisor_ref()).list_models()

            if model_id not in models:
                raise HTTPException(
                    status_code=404, detail=f"Model not found: {model_id}"
                )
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

    async def get_model_runtime_info(
        self,
        model_uid: str,
        require_assistant_admission: Annotated[
            bool, Header(alias=ASSISTANT_ADMISSION_HEADER, include_in_schema=False)
        ] = False,
    ) -> JSONResponse:
        """Xinference metadata; compatibility model and generation schemas stay unchanged."""
        try:
            supervisor = await self._get_supervisor_ref()
            if require_assistant_admission:
                data = await supervisor.get_model_runtime_info(
                    model_uid, require_assistant_admission=True
                )
            else:
                # The unadorned call also works with a retained Supervisor.
                data = await supervisor.get_model_runtime_info(model_uid)
            return JSONResponse(content=data)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    async def describe_model(self, model_uid: str) -> JSONResponse:
        route = await routed_models.lookup(self, model_uid)
        if route is not None:
            await self._check_gateway_alias(model_uid)
            return JSONResponse(content=route.info())
        if model_uid.startswith("external:"):
            target = (await self._gateway_targets(model_uid)).get(model_uid)
            if target is not None:
                await self._check_gateway_alias(model_uid)
                return JSONResponse(content=target.info(model_uid))
        try:
            data = await (await self._get_supervisor_ref()).describe_running_model(
                model_uid
            )
            return JSONResponse(content=data)
        except ModelNotReadyError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Model is loading, please retry later: {e}",
                headers={"Retry-After": "30"},
            )
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))

        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @staticmethod
    def _cache_session_tag(request: Request, value: Any, *, control: bool = False):
        from ..model.llm.xavier.cache_lifecycle import (
            CacheSessionTag,
            validate_cache_session,
        )

        try:
            data = validate_cache_session(value, control=control)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        credential = _request_credential(request)
        data["id"] = hashlib.sha256(
            json.dumps([credential, data["id"]]).encode()
        ).hexdigest()
        data["scope"] = hashlib.sha256(credential.encode()).hexdigest()
        return CacheSessionTag(**data)

    async def update_cache_session(
        self, model_uid: str, request: Request
    ) -> JSONResponse:
        self._check_model_access(request, model_uid, "LLM")
        try:
            raw_body = await request.json()
        except (ValueError, RecursionError):
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(400, "Request body must be valid JSON") from None
        session = self._cache_session_tag(request, raw_body, control=True)
        supervisor = await self._get_supervisor_ref()
        try:
            accepted = await asyncio.wait_for(
                supervisor.update_cache_session(model_uid, session.to_dict()), timeout=1
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except asyncio.TimeoutError:
            raise HTTPException(
                503, "Cache lifecycle hints are temporarily unavailable"
            ) from None
        return JSONResponse({"accepted": accepted})

    async def launch_model(
        self, request: Request, wait_ready: bool = Query(True)
    ) -> JSONResponse:
        payload = await _read_json_object(request)
        _validate_launch_string_fields(payload)
        requested_uid = payload.get("model_uid")
        model_name = payload.get("model_name")
        model_engine = payload.get("model_engine")
        model_size_in_billions = payload.get("model_size_in_billions")
        model_format = payload.get("model_format")
        quantization = payload.get("quantization")
        model_type = payload.get("model_type", "LLM")
        replica = _validate_replica(payload.get("replica", 1))
        n_gpu = _validate_n_gpu(payload.get("n_gpu", "auto"))
        request_limits = payload.get("request_limits", None)
        peft_model_config = payload.get("peft_model_config", None)
        worker_ip = payload.get("worker_ip", None)
        gpu_idx = payload.get("gpu_idx", None)
        download_hub = payload.get("download_hub", None)
        model_path = payload.get("model_path", None)
        enable_virtual_env = payload.get("enable_virtual_env", None)
        virtual_env_packages = payload.get("virtual_env_packages", None)
        virtual_env_find_links = payload.get("virtual_env_find_links", None)
        virtual_env_index_url = payload.get("virtual_env_index_url", None)
        virtual_env_extra_index_urls = payload.get("virtual_env_extra_index_urls", None)
        envs = _validate_envs(payload.get("envs", None))
        virtual_env_packages = _validate_virtual_env_packages(virtual_env_packages)
        replica_config = _parse_replica_config(payload)

        exclude_keys = {
            "model_uid",
            "model_name",
            "model_engine",
            "model_size_in_billions",
            "model_format",
            "quantization",
            "model_type",
            "replica",
            "n_gpu",
            "request_limits",
            "peft_model_config",
            "worker_ip",
            "gpu_idx",
            "download_hub",
            "model_path",
            "enable_virtual_env",
            "virtual_env_packages",
            "model_python_executable",
            "virtual_env_find_links",
            "virtual_env_index_url",
            "virtual_env_extra_index_urls",
            "envs",
            "replica_config",
        }

        kwargs = {
            key: value for key, value in payload.items() if key not in exclude_keys
        }

        if not model_name:
            raise HTTPException(
                status_code=400,
                detail="Invalid input. Please specify the `model_name` field.",
            )
        if not model_engine and model_type == "LLM":
            raise HTTPException(
                status_code=400,
                detail="Invalid input. Please specify the `model_engine` field.",
            )

        gpu_idx = _validate_gpu_idx(gpu_idx, replica)

        if peft_model_config is not None:
            try:
                peft_model_config = PeftModelConfig.from_dict(peft_model_config)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
        else:
            peft_model_config = None

        from .routers.providers import commit_local_claim

        async def launch() -> str:
            return await (await self._get_supervisor_ref()).launch_builtin_model(
                model_uid=requested_uid,
                model_name=model_name,
                model_engine=model_engine,
                model_size_in_billions=model_size_in_billions,
                model_format=model_format,
                quantization=quantization,
                model_type=model_type,
                replica=replica,
                n_gpu=n_gpu,
                request_limits=request_limits,
                wait_ready=wait_ready,
                peft_model_config=peft_model_config,
                worker_ip=worker_ip,
                gpu_idx=gpu_idx,
                download_hub=download_hub,
                model_path=model_path,
                enable_virtual_env=enable_virtual_env,
                virtual_env_packages=virtual_env_packages,
                virtual_env_find_links=virtual_env_find_links,
                virtual_env_index_url=virtual_env_index_url,
                virtual_env_extra_index_urls=virtual_env_extra_index_urls,
                envs=envs,
                replica_config=replica_config,
                **kwargs,
            )

        try:
            model_uid = await commit_local_claim(
                self, requested_uid if requested_uid is not None else model_name, launch
            )
        except HTTPException:
            raise
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except RuntimeError as re:
            logger.error(str(re), exc_info=True)
            raise HTTPException(status_code=503, detail=str(re))
        except asyncio.CancelledError:
            # Cancelled by the user. str() on a CancelledError is empty, so
            # reporting it verbatim surfaces a blank error in the UI.
            logger.info("Launch of %s was cancelled", requested_uid)
            raise HTTPException(status_code=499, detail="Launch cancelled")
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

        # Clear negative cache so that get_model for this uid is not blocked
        # by a stale "Model not found" entry.
        from xinference.api.utils import invalidate_model_not_found_cache

        invalidate_model_not_found_cache(model_uid)

        if model_name and model_uid:
            self._uid_to_model_name[model_uid] = model_name
            from .oauth2.advanced.audit import update_model_cache

            update_model_cache(model_uid, model_name, model_type or "")

        return JSONResponse(content={"model_uid": model_uid})

    async def get_instance_info(
        self,
        model_name: Optional[str] = Query(None),
        model_uid: Optional[str] = Query(None),
    ) -> JSONResponse:
        try:
            infos = await (await self._get_supervisor_ref()).get_instance_info(
                model_name, model_uid
            )
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        return JSONResponse(content=infos)

    async def get_model_replicas(self, model_uid: str) -> JSONResponse:
        """Get detailed status of all replicas for a model"""
        try:
            replicas = await (await self._get_supervisor_ref()).get_replica_statuses(
                model_uid
            )
            return JSONResponse(content=replicas)
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_model_reload_config(
        self, model_uid: str, request: Request
    ) -> JSONResponse:
        try:
            result = await (await self._get_supervisor_ref()).get_model_reload_config(
                model_uid
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        auth = self.__dict__.get("_advanced_auth_service")
        allowed = True
        if auth is not None:
            from fastapi.security import SecurityScopes

            user = await auth(
                request,
                SecurityScopes(scopes=["models:list"]),
                _request_credential(request),
            )
            allowed = "admin" in user.get("permissions", []) and not getattr(
                request.state, "authenticated_api_key", None
            )
        result = dict(result)
        result.pop("supports_reload_operation_id", None)
        result.pop("reload_operation_id", None)
        result["can_upgrade_environment"] = allowed
        if not allowed:
            result.pop("python_executable", None)
        return JSONResponse(content=result)

    async def get_model_reload_status(self, model_uid: str) -> JSONResponse:
        try:
            result = await (await self._get_supervisor_ref()).get_model_reload_status(
                model_uid
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=result)

    async def reload_model(self, model_uid: str, request: Request) -> JSONResponse:
        import math

        from ..model.llm.weight_cache import validate_reload_patch

        try:
            payload = await _read_json(request)
            if not isinstance(payload, dict) or set(payload) - {
                "model_config",
                "drain_timeout",
                "python_executable",
            }:
                raise ValueError(
                    "Expected model_config and optional drain_timeout or python_executable"
                )
            from ..core.worker_relaunch import validate_relaunch_options

            python_executable = payload.get("python_executable")
            validate_relaunch_options(python_executable)
            auth = self.__dict__.get("_advanced_auth_service")
            if python_executable is not None and auth is not None:
                from fastapi.security import SecurityScopes

                await auth(
                    request,
                    SecurityScopes(scopes=["admin"]),
                    _request_credential(request),
                )
            config = payload.get("model_config", {} if python_executable else None)
            metadata = await (await self._get_supervisor_ref()).get_model_reload_config(
                model_uid
            )
            # Validate the request's shape and types before crossing the actor boundary.
            if not isinstance(config, dict) or (not config and not python_executable):
                raise ValueError("model_config must be a non-empty object")
            if set(config) - set(metadata["parameters"]):
                raise ValueError("Unsupported reload parameters")
            engine = metadata["engine"]
            if config:
                validate_reload_patch(engine, config)
            timeout = payload.get("drain_timeout", 300)
            if (
                type(timeout) not in (int, float)
                or not math.isfinite(timeout)
                or not 0 < timeout <= 3600
            ):
                raise ValueError("drain_timeout must be between 0 and 3600 seconds")
            result = await (await self._get_supervisor_ref()).reload_model(
                model_uid, config, timeout, python_executable=python_executable
            )
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(content=result, status_code=202)

    async def get_launch_model_progress(
        self,
        model_uid: str,
        assistant_setup_id: Annotated[
            Optional[str],
            Header(alias="X-Xinference-Assistant-Setup", include_in_schema=False),
        ] = None,
    ) -> JSONResponse:
        from ..core.launch_history_store import AssistantAutostartConflict

        try:
            supervisor = await self._get_supervisor_ref()
            if assistant_setup_id is None:
                progress_details = (
                    await supervisor.get_launch_builtin_model_progress_details(
                        model_uid
                    )
                )
            else:
                progress_details = (
                    await supervisor.get_launch_builtin_model_progress_details(
                        model_uid, assistant_setup_id
                    )
                )
        except AssistantAutostartConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        return JSONResponse(content=progress_details)

    async def cancel_launch_model(self, model_uid: str) -> JSONResponse:
        try:
            await (await self._get_supervisor_ref()).cancel_launch_builtin_model(
                model_uid
            )
        except InitialModelLaunchStopping as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as e:
            # Match the original RPC arguments, which exclude xoscar's prefix.
            if isinstance(e, ValueError) and e.args == (
                f"No initial launch in progress for model {model_uid}",
            ):
                raise HTTPException(status_code=409, detail=str(e)) from e
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        return JSONResponse(content=None)

    async def get_autostart_config(self, user: Optional[Any] = None) -> JSONResponse:
        try:
            if isinstance(user, dict):
                username = user.get("username", "")
            else:
                username = getattr(user, "username", "") if user else ""
            config = await (await self._get_supervisor_ref()).get_autostart_config(
                username=username
            )
            return JSONResponse(content=config)
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_autostart_model_summary(self) -> JSONResponse:
        try:
            summary = await (
                await self._get_supervisor_ref()
            ).get_autostart_model_summary()
            return JSONResponse(content=summary)
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def upsert_autostart_model(
        self,
        request: Request,
        user: Optional[Any] = None,
        *,
        assistant_claim: bool = False,
    ) -> JSONResponse:
        from ..core.autostart import normalize_autostart_model_entry
        from ..core.launch_history_store import AssistantAutostartConflict
        from .routers.providers import commit_local_claim

        try:
            if isinstance(user, dict):
                username = user.get("username", "")
            else:
                username = getattr(user, "username", "") if user else ""
            entry = await _read_json(request)
            if isinstance(entry, dict):
                if assistant_claim:
                    entry["_assistant_setup_id"] = entry.get("setup_id") or ""
                    entry["_assistant_previous_launch"] = entry.get("previous_launch")
                    entry["_assistant_previous_setup_id"] = entry.get(
                        "previous_setup_id"
                    )
                    entry["_assistant_keep_paused"] = entry.get("keep_paused")
                else:
                    entry.pop("_assistant_setup_id", None)
            normalized = normalize_autostart_model_entry(entry)
            uid = normalized["launch"]["model_uid"] if normalized["enabled"] else None

            async def save() -> dict:
                return await (await self._get_supervisor_ref()).upsert_autostart_model(
                    entry, username=username
                )

            config = await commit_local_claim(self, uid, save)
            return JSONResponse(content=config)
        except HTTPException:
            raise
        except AssistantAutostartConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def release_assistant_autostart_model(self, request: Request) -> JSONResponse:
        try:
            payload = await _read_json(request)
            owner = payload.get("owner") if isinstance(payload, dict) else None
            if not isinstance(owner, str) or not re.fullmatch(
                r"(?:setup:[a-f0-9]{32}|launch:[a-f0-9]{64})", owner
            ):
                raise ValueError("Invalid assistant autostart owner.")
            config = await (await self._get_supervisor_ref()).remove_autostart_model(
                payload.get("model_uid"), assistant_owner=owner
            )
            return JSONResponse(content=config)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve)) from ve

    async def remove_autostart_model(self, model_uid: str) -> JSONResponse:
        try:
            config = await (await self._get_supervisor_ref()).remove_autostart_model(
                model_uid
            )
            return JSONResponse(content=config)
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def launch_model_by_version(
        self, request: Request, wait_ready: bool = Query(True)
    ) -> JSONResponse:
        payload = await _read_json_object(request)
        _validate_launch_string_fields(payload)
        requested_uid = payload.get("model_uid")
        model_engine = payload.get("model_engine")
        model_type = payload.get("model_type")
        model_version = payload.get("model_version")
        if not model_version or not isinstance(model_version, str):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Please specify a Decision model version."
                    if model_type == "decision"
                    else "Invalid input. Please specify the `model_version` field."
                ),
            )
        replica = _validate_replica(payload.get("replica", 1))
        n_gpu = _validate_n_gpu(payload.get("n_gpu", "auto"))
        replica_config = _parse_replica_config(payload)
        autoscaling = payload.get("autoscaling")

        from .routers.providers import commit_local_claim

        async def launch() -> str:
            return await (await self._get_supervisor_ref()).launch_model_by_version(
                model_uid=requested_uid,
                model_engine=model_engine,
                model_type=model_type,
                model_version=model_version,
                replica=replica,
                n_gpu=n_gpu,
                wait_ready=wait_ready,
                replica_config=replica_config,
                **({"autoscaling": autoscaling} if autoscaling is not None else {}),
            )

        uid = (
            requested_uid
            if requested_uid is not None
            else model_version.partition("--")[0]
        )
        try:
            model_uid = await commit_local_claim(self, uid, launch)
        except HTTPException:
            raise
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except RuntimeError as e:
            if autoscaling is not None:
                raise HTTPException(status_code=503, detail=str(e)) from None
            raise HTTPException(status_code=500, detail=str(e)) from None
        except Exception as e:
            logger.error(str(e), exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

        # Same as launch_model: a "Model not found" entry cached before the
        # launch would keep answering 404 for the new uid until it expires.
        from xinference.api.utils import invalidate_model_not_found_cache

        invalidate_model_not_found_cache(model_uid)

        return JSONResponse(content={"model_uid": model_uid})

    async def get_model_versions(
        self, model_type: str, model_name: str
    ) -> JSONResponse:
        try:
            content = await (await self._get_supervisor_ref()).get_model_versions(
                model_type, model_name
            )
            return JSONResponse(content=content)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    def _evict_deleted_model(self, model_uid, launch_revision):
        from .oauth2.advanced.audit import evict_model_cache, model_launch_revision

        if model_launch_revision(model_uid) == launch_revision:
            self._uid_to_model_name.pop(model_uid, None)
            evict_model_cache(model_uid)

    async def terminate_model(
        self, model_uid: str, launch_id: Optional[str] = None
    ) -> JSONResponse:
        from .oauth2.advanced.audit import model_launch_revision

        launch_revision = model_launch_revision(model_uid)
        try:
            assert self._app is not None
            supervisor = await self._get_supervisor_ref()
            try:
                await supervisor.terminate_model(
                    model_uid, launch_id=launch_id, require_launch_id=True
                )
            except TypeError as exc:
                if "SupervisorActor.terminate_model() got an unexpected keyword argument" not in str(
                    exc
                ) or not str(
                    exc
                ).endswith(
                    ("'launch_id'", "'require_launch_id'")
                ):
                    raise
                if launch_id is not None:
                    raise LaunchDeletePreconditionFailed(
                        "The connected supervisor does not support launch_id"
                    ) from exc
                await supervisor.terminate_model(model_uid)
        except LaunchDeletePreconditionFailed as exc:
            raise HTTPException(status_code=412, detail=str(exc)) from exc
        except ModelAlreadyAbsent as exc:
            if launch_id is None:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            # A tagged DELETE may have timed out before background cleanup finished.
        except InitialModelLaunchStopping as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        self._evict_deleted_model(model_uid, launch_revision)
        return JSONResponse(content=None)

    async def add_model_replica(
        self, model_uid: str, payload: Optional[dict[str, Any]] = None
    ) -> JSONResponse:
        """Add one or more replicas to a running model (scale-up).

        ``replica`` controls how many replicas are added. ``model_engine`` and
        ``n_gpu`` may override those launch settings for the new replicas only.
        An optional ``replica_config`` dict applies to every new replica, while
        a list can provide individual placement for each one.
        """
        try:
            payload = payload or {}
            replica = payload.get("replica", 1)
            if isinstance(replica, bool) or not isinstance(replica, int) or replica < 1:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid replica: expected a positive integer.",
                )

            model_engine = payload.get("model_engine")
            if model_engine is not None:
                if not isinstance(model_engine, str) or not model_engine.strip():
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid model_engine: expected a non-empty string.",
                    )
                model_engine = model_engine.strip()

            n_gpu = payload.get("n_gpu")
            if (
                n_gpu is not None
                and n_gpu != "auto"
                and (isinstance(n_gpu, bool) or not isinstance(n_gpu, int) or n_gpu < 0)
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid n_gpu: expected a non-negative integer or 'auto'.",
                )

            replica_config_raw = payload.get("replica_config", None)
            replica_configs: Optional[List[ReplicaConfig]] = None
            if replica_config_raw is not None:
                raw_configs = (
                    replica_config_raw
                    if isinstance(replica_config_raw, list)
                    else [replica_config_raw] * replica
                )
                if len(raw_configs) != replica or any(
                    not isinstance(config, dict) for config in raw_configs
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Invalid replica_config: expected a dict or a list "
                            "with one entry per requested replica."
                        ),
                    )
                try:
                    replica_configs = [
                        ReplicaConfig.from_dict(config) for config in raw_configs
                    ]
                except Exception as e:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid replica_config: {e}",
                    )
                if any(len(config.devices) != 1 for config in replica_configs):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Each replica_config must contain exactly one device "
                            "entry for scale-up."
                        ),
                    )
                if n_gpu is not None and n_gpu != "auto":
                    # The placement in replica_config decides the GPU count, so
                    # a separate n_gpu would be ignored without notice.
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "n_gpu cannot be used together with replica_config; "
                            "set n_gpu in replica_config.devices instead."
                        ),
                    )

            results = await (await self._get_supervisor_ref()).add_model_replicas(
                model_uid=model_uid,
                replica=replica,
                replica_configs=replica_configs,
                model_engine=model_engine,
                n_gpu=n_gpu,
            )
            if replica == 1:
                # Preserve the existing response shape for older callers.
                return JSONResponse(content=results[0])
            return JSONResponse(content={"replica": replica, "replicas": results})
        except HTTPException:
            raise
        except ModelReloadInProgress as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except RuntimeError as re:
            logger.error(str(re), exc_info=True)
            raise HTTPException(status_code=503, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def terminate_model_replica(
        self,
        model_uid: str,
        replica_id: int,
        drain_id: Optional[str] = None,
    ) -> JSONResponse:
        from .oauth2.advanced.audit import model_launch_revision

        launch_revision = model_launch_revision(model_uid)
        try:
            assert self._app is not None
            supervisor = await self._get_supervisor_ref()
            if drain_id is None:
                remaining_replicas = await supervisor.terminate_model_replica(
                    model_uid, replica_id
                )
            else:
                remaining_replicas = await supervisor.terminate_drained_model_replica(
                    model_uid, replica_id, drain_id
                )
            if remaining_replicas == 0:
                self._evict_deleted_model(model_uid, launch_revision)
            return JSONResponse(content={"remaining_replicas": remaining_replicas})
        except ModelReloadInProgress as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def begin_model_replica_drain(
        self,
        model_uid: str,
        replica_id: int,
        request_id: str = Query(..., min_length=1, max_length=128),
        timeout: float = Query(300, gt=0, le=3600),
    ) -> JSONResponse:
        from ..core.utils import build_replica_model_uid
        from ..deploy.api_host import API_HOST_ENV, host_request

        supervisor = await self._get_supervisor_ref()
        tracker = self._replica_drain_requests
        try:
            window = tracker.start(model_uid)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        completed = False
        started = False
        try:
            target = build_replica_model_uid(model_uid, replica_id).encode()
            with anyio.fail_after(timeout):
                if os.environ.get(API_HOST_ENV):
                    host_state = await host_request("list", require_single_api=True)
                    # Older hosts ignore the option and return their operation
                    # list. Starting the last relaunch ruled out older live
                    # processes, and success means it waited for its source.
                    if host_state is not True and (
                        not isinstance(host_state, list)
                        or (host_state and host_state[-1]["status"] != "succeeded")
                    ):
                        raise RuntimeError(
                            "Wait for a successful API relaunch before starting a drain"
                        )
                started = True
                result = await supervisor.begin_manual_replica_drain(
                    model_uid, replica_id, request_id
                )
                if result["status"] != "draining":
                    completed = True
                    return JSONResponse(content=result)
                # Requests starting lookups after this acknowledgement can only
                # be assigned to the survivor. Keep the preceding window.
                window.collecting = False
                renewed = time.monotonic()
                while True:
                    if tracker.drained(window, model_uid, target):
                        # Each confirmation also renews the Supervisor lease.
                        if await supervisor.confirm_manual_replica_drain(
                            model_uid, replica_id, request_id
                        ):
                            break
                        renewed = time.monotonic()
                    elif time.monotonic() - renewed >= 1:
                        # Long requests on this API process still hold the
                        # target; keep the drain from expiring meanwhile.
                        await supervisor.renew_manual_replica_drain(
                            model_uid, replica_id, request_id
                        )
                        renewed = time.monotonic()
                    await asyncio.sleep(0.1)
                completed = True
                return JSONResponse(content={**result, "status": "drained"})
        except (ValueError, ModelReloadInProgress) as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except TimeoutError as e:
            raise HTTPException(
                status_code=408, detail="Replica drain timed out"
            ) from e
        except RuntimeError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        finally:
            tracker.stop(model_uid)
            if started and not completed:
                with anyio.move_on_after(5, shield=True):
                    try:
                        await supervisor.cancel_manual_replica_drain(
                            model_uid, replica_id, request_id
                        )
                    except Exception:
                        logger.info(
                            "Could not cancel manual replica drain", exc_info=True
                        )

    async def get_model_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> JSONResponse:
        supervisor = await self._get_supervisor_ref()
        try:
            result = await supervisor.get_manual_replica_drain(
                model_uid, replica_id, request_id
            )
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return JSONResponse(content=result)

    async def cancel_model_replica_drain(
        self, model_uid: str, replica_id: int, request_id: str
    ) -> JSONResponse:
        supervisor = await self._get_supervisor_ref()
        try:
            result = await supervisor.cancel_manual_replica_drain(
                model_uid, replica_id, request_id
            )
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return JSONResponse(content=result)

    @staticmethod
    async def _iter_openai_sse_bytes(
        byte_stream: AsyncIterator[bytes],
    ) -> AsyncIterator[Dict[str, Any]]:
        buffer = b""
        async for chunk in byte_stream:
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                line = line.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == b"[DONE]":
                    continue
                try:
                    value = json.loads(payload)
                except json.JSONDecodeError:
                    logger.warning("Ignoring malformed OpenAI SSE payload")
                    continue
                if isinstance(value, dict):
                    yield value
        line = buffer.strip()
        if line.startswith(b"data:"):
            payload = line[5:].strip()
            if payload and payload != b"[DONE]":
                try:
                    value = json.loads(payload)
                except json.JSONDecodeError:
                    return
                if isinstance(value, dict):
                    yield value

    @classmethod
    async def _iter_model_openai_chunks(
        cls, iterator: Any
    ) -> AsyncIterator[Dict[str, Any]]:
        async def _items() -> AsyncIterator[Any]:
            if hasattr(iterator, "__aiter__"):
                async for item in iterator:
                    yield item
            elif isinstance(iterator, (str, bytes, dict)):
                yield iterator
            else:
                for item in iterator:
                    yield item

        async for item in _items():
            if isinstance(item, dict) and "data" not in item:
                yield item
                continue
            payload = item.get("data") if isinstance(item, dict) else item
            if isinstance(payload, bytes):
                payload_bytes = payload
                payload_text = payload.decode("utf-8", errors="replace")
            elif isinstance(payload, str):
                payload_text = payload
                payload_bytes = payload.encode("utf-8")
            else:
                continue

            if any(
                line.lstrip().startswith("data:") for line in payload_text.splitlines()
            ):

                async def _single_payload() -> AsyncIterator[bytes]:
                    yield payload_bytes

                async for value in cls._iter_openai_sse_bytes(_single_payload()):
                    yield value
                continue

            payload_text = payload_text.strip()
            if not payload_text or payload_text == "[DONE]":
                continue
            try:
                value = json.loads(payload_text)
            except json.JSONDecodeError:
                yield {"choices": [{"delta": {"content": payload_text}}]}
                continue
            if isinstance(value, dict):
                yield value

    async def _get_model_last_error(self, replica_model_uid: bytes, e: Exception):
        if not isinstance(e, xo.ServerClosed):
            return e
        try:
            model_status = await (await self._get_supervisor_ref()).get_model_status(
                replica_model_uid.decode("utf-8")
            )
            if model_status is not None and model_status.last_error:
                return Exception(model_status.last_error)
        except Exception as ex:
            return ex
        return e

    @staticmethod
    def _apply_cache_salt(request: Request, source: dict, *targets: dict) -> None:
        from ..cache_isolation import validate_cache_salt
        from ..extensions import resolve_cache_salt

        try:
            provided = resolve_cache_salt(request)
        except Exception:
            # Extension errors may contain credentials; do not log or echo them.
            raise HTTPException(500, "Cache salt provider failed") from None
        try:
            salt = validate_cache_salt(
                provided.value if provided is not None else source.get("cache_salt")
            )
            if XINFERENCE_REQUIRE_CACHE_SALT and salt is None:
                raise ValueError("cache_salt is required")
        except ValueError as exc:
            raise InferenceRequestRejected(
                400, str(exc), reason="invalid_cache_salt"
            ) from None
        for target in (source, *targets):
            target.pop("cache_salt", None)
            if salt is not None:
                target["cache_salt"] = salt

    async def create_completion(self, request: Request) -> Response:
        """
        Create a completion.

        Returns a completion for the supplied prompt.
        """
        raw_body = await _read_llm_request_body(request)
        body = _parse_llm_request(CreateCompletionRequest, raw_body)
        exclude = {
            "prompt",
            "model",
            "n",
            "best_of",
            "logit_bias",
            "logit_bias_type",
            "user",
        }
        raw_kwargs = {k: v for k, v in raw_body.items() if k not in exclude}
        kwargs = body.dict(exclude_unset=True, exclude=exclude)
        request_id = str(kwargs.get("request_id") or uuid.uuid4().hex)

        # guided_decoding params
        kwargs.update(self.extract_guided_params(raw_body=raw_body))

        # TODO: Decide if this default value override is necessary #1061
        if body.max_tokens is None:
            kwargs["max_tokens"] = max_tokens_field.default

        if body.logit_bias is not None:
            raise HTTPException(status_code=501, detail="Not implemented")

        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("llm")
        self._check_model_access(request, model_uid, "LLM")

        self._apply_cache_salt(request, raw_body, kwargs, raw_kwargs)
        admission_response = await _run_inference_admission(request, model_uid)
        if admission_response is not None:
            return admission_response
        model = await require_model(
            self._get_supervisor_ref,
            model_uid,
            self._report_error_event,
            **routing_options(kwargs, n=body.n),
        )
        is_vllm_backend = await model.is_vllm_backend()
        model_desc = await (await self._get_supervisor_ref()).describe_model(
            model_uid, selected_replica_uid=model.uid.decode()
        )
        _reject_duplex_only_completion(model_desc)
        RESTfulAPI._apply_multiple_choice_count(
            kwargs,
            getattr(body, "n", None),
            model_desc.get("model_engine"),
            is_vllm_backend,
            stream=bool(body.stream),
            supports_multiple_choices=model_desc.get("supports_multiple_choices"),
        )
        if not is_vllm_backend:
            await _reject_unknown_lora(model, kwargs.get("lora_name"))
        model_call_kwargs: Dict[str, Any] = {
            "raw_params": raw_kwargs,
            "request_id": request_id,
        }
        if is_vllm_backend:
            kwargs.pop("request_id", None)
            raw_kwargs.pop("request_id", None)

        execution_handle = getattr(request.state, "inference_execution_handle", None)
        if execution_handle is not None and await _supports_execution_handle(model):
            model_call_kwargs["inference_execution_handle"] = execution_handle

        if body.stream:
            abort_controller = _SSERequestAbortController(
                model, request_id, request, "generate"
            )
            if is_vllm_backend:
                abort_controller.bind_pending_stream(raw_kwargs)
            null_usage = nulls_choice_usage(raw_body)

            async def stream_results():
                abort_controller.bind_stream_task()
                iterator = None
                observed_iterator = None
                completed = False
                try:
                    try:
                        iterator = await model.generate(
                            body.prompt,
                            kwargs,
                            **model_call_kwargs,
                        )
                    except RuntimeError as re:
                        self.handle_request_limit_error(re)
                        raise
                    abort_controller.bind_model_iterator(iterator)
                    observed_iterator = observe_stream(
                        _model_stream_source(iterator),
                        get_stream_outcome_reporter(request),
                        failure_origin=FailureOrigin.MODEL_GENERATOR,
                    )
                    async for item in observed_iterator:
                        yield null_choice_usage(item) if null_usage else item
                    completed = True
                    abort_controller.mark_completed()
                    yield "[DONE]"
                except RequestIdConflictError as ex:
                    if iterator is None:
                        abort_controller.mark_completed()
                    report_stream_failure(request, ex, FailureOrigin.MODEL_GENERATOR)
                    yield dict(data=json.dumps({"error": ex.client_message}))
                    return
                except asyncio.CancelledError as exc:
                    report_client_disconnect(request, exc)
                    logger.info(
                        f"Disconnected from client (via refresh/close) {request.client} during generate."
                    )
                    await abort_controller.abort()
                    return
                except Exception as ex:
                    if iterator is None:
                        # Failed setup did not acquire a stream to abort.
                        abort_controller.mark_completed()
                    report_stream_failure(request, ex, FailureOrigin.MODEL_GENERATOR)
                    ex = await self._get_model_last_error(model.uid, ex)
                    logger.exception("Completion stream got an error: %s", ex)
                    await self._report_error_event(model_uid, str(ex))
                    # https://github.com/openai/openai-python/blob/e0aafc6c1a45334ac889fe3e54957d309c3af93f/src/openai/_streaming.py#L107
                    detail = self._model_request_error_detail(ex) or str(ex)
                    yield dict(data=json.dumps({"error": detail}))
                    return
                finally:
                    await _cleanup_model_stream(
                        abort_controller=abort_controller,
                        interrupted=not completed,
                        observed_iterator=observed_iterator,
                        model_iterator=iterator,
                        model=model,
                        request_id=request_id,
                        kind="completion",
                    )

            body_iterator = stream_results()
            response = EventSourceResponse(
                body_iterator, ping=XINFERENCE_SSE_PING_ATTEMPTS_SECONDS
            )
            abort_controller.bind_body_iterator(body_iterator)
            _observe_sse_disconnect(response, abort_controller.handle_disconnect)
            return response
        else:
            try:
                if is_vllm_backend:
                    return await _run_non_streaming_request(
                        request,
                        model,
                        request_id,
                        "generate",
                        model.generate(body.prompt, kwargs, **model_call_kwargs),
                    )
                data = await model.generate(
                    body.prompt,
                    kwargs,
                    **model_call_kwargs,
                )
                return Response(data, media_type="application/json")
            except RequestIdConflictError as e:
                raise InferenceRequestRejected(
                    409, e.client_message, reason="request_id_conflict"
                ) from e
            except Exception as e:
                e = await self._get_model_last_error(model.uid, e)
                logger.error(e, exc_info=True)
                await self._report_error_event(model_uid, str(e))
                self.handle_request_limit_error(e)
                raise HTTPException(status_code=500, detail=str(e))

    @staticmethod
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

    @staticmethod
    def _anthropic_error_type(status_code: int, exc: Optional[Exception] = None) -> str:
        from ..model.llm.context_length import ContextLengthExceeded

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

    @classmethod
    def _anthropic_error(
        cls,
        status_code: int,
        message: str,
        request_id: str,
        *,
        error_type: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        exc: Optional[Exception] = None,
    ) -> JSONResponse:
        from ..model.llm.context_length import CONTEXT_LENGTH_EXCEEDED_DETAIL

        request_error = (
            cls._model_request_error_detail(exc) if exc is not None else None
        )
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

    @classmethod
    def _anthropic_model_operation_error(
        cls, error: Dict[str, Any], request_id: str
    ) -> JSONResponse:
        from ..model.llm.context_length import (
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

    async def count_anthropic_tokens(self, request: Request) -> Response:
        request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex}"
        version = request.headers.get("anthropic-version")
        if (
            get_request_route_path(request) == "/v1/messages/count_tokens"
            and not version
        ):
            return self._anthropic_error(
                400, "The anthropic-version header is required", request_id
            )
        if version is not None and version not in _SUPPORTED_ANTHROPIC_VERSIONS:
            return self._anthropic_error(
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
            budget = (
                thinking.get("budget_tokens", 0) if isinstance(thinking, dict) else 0
            )
            body["max_tokens"] = max(1, budget + 1) if isinstance(budget, int) else 1
            body["stream"] = False
            self._check_model_access(request, anthropic_request_model(body), "LLM")
            canonical = await asyncio.to_thread(parse_anthropic_request, body)
            self._set_trace_model(canonical.requested_model)
            self._set_trace_model_type("llm")
            token_router_runtime = None
            if XINFERENCE_TOKEN_ROUTER_ENABLED:
                supervisor = await self._get_supervisor_ref()
                token_router_runtime = await supervisor.resolve_token_router_runtime(
                    canonical.requested_model
                )
            if token_router_runtime is not None:
                raise NotImplementedError(
                    "Token counting for Token Router virtual models is not available"
                )
            config = canonical.to_openai_body()
            model = await require_model(
                self._get_supervisor_ref,
                canonical.requested_model,
                self._report_error_event,
                **routing_options(config, messages=canonical.messages),
            )
            config.pop("model", None)
            config.pop("messages", None)
            # Use the identical backend preparation as generation (including effort).
            prepared = await model.prepare_anthropic_request(canonical.messages, config)
            if isinstance(prepared, (str, bytes)):
                prepared = json.loads(prepared)
            operation_error = self._get_model_operation_error(prepared)
            if operation_error is not None:
                return self._anthropic_model_operation_error(
                    operation_error, request_id
                )
            count = prepared["input_tokens"]
            if count == 0:
                # Preparation uses zero when counting is unavailable. Preserve
                # the backend's explicit unsupported/rate-limit error in that case.
                count = await model.count_tokens(
                    prepared["messages"], prepared["generate_config"]
                )
            if isinstance(count, (str, bytes)):
                count = json.loads(count)
            operation_error = self._get_model_operation_error(count)
            if operation_error is not None:
                return self._anthropic_model_operation_error(
                    operation_error, request_id
                )
            return JSONResponse(
                {"input_tokens": count}, headers={"request-id": request_id}
            )
        except AnthropicProtocolError as exc:
            return self._anthropic_error(
                exc.status_code, exc.message, request_id, error_type=exc.error_type
            )
        except NotImplementedError as exc:
            return self._anthropic_error(501, str(exc), request_id)
        except HTTPException as exc:
            return self._anthropic_error(
                exc.status_code, str(exc.detail), request_id, headers=exc.headers
            )
        except ValueError as exc:
            return self._anthropic_error(400, str(exc), request_id, exc=exc)
        except Exception as exc:
            logger.exception("Anthropic token counting failed")
            status_code = (
                400
                if self._is_context_length_error(exc)
                else 429 if "Rate limit reached" in str(exc) else 500
            )
            return self._anthropic_error(status_code, str(exc), request_id, exc=exc)

    async def create_message(self, request: Request) -> Response:
        # Keep Anthropic protocol response IDs backward compatible. The route-level
        # correlation ID is exposed separately through ``X-Request-ID``.
        request_id = (
            request.headers.get("request-id")
            or request.headers.get("x-request-id")
            or f"req_{uuid.uuid4().hex}"
        )
        anthropic_version = request.headers.get("anthropic-version")
        if get_request_route_path(request) == "/v1/messages" and not anthropic_version:
            return self._anthropic_error(
                400, "The anthropic-version header is required", request_id
            )
        if (
            anthropic_version is not None
            and anthropic_version not in _SUPPORTED_ANTHROPIC_VERSIONS
        ):
            return self._anthropic_error(
                400,
                f"Unsupported anthropic-version header: {anthropic_version}",
                request_id,
            )

        try:
            body = await request.json()
            self._check_model_access(request, anthropic_request_model(body), "LLM")
            self._apply_cache_salt(request, body)
            canonical = await asyncio.to_thread(parse_anthropic_request, body)
        except HTTPException as exc:
            return self._anthropic_error(
                exc.status_code, str(exc.detail), request_id, headers=exc.headers
            )
        except AnthropicProtocolError as exc:
            return self._anthropic_error(
                exc.status_code,
                exc.message,
                request_id,
                error_type=exc.error_type,
                headers=exc.headers,
            )
        except Exception:
            return self._anthropic_error(
                400, "Request body must be valid JSON", request_id
            )

        model_uid = canonical.requested_model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("llm")
        try:
            admission_response = await _run_inference_admission(request, model_uid)
        except HTTPException as exc:
            return self._anthropic_error(
                exc.status_code, str(exc.detail), request_id, headers=exc.headers
            )
        if admission_response is not None:
            return admission_response

        token_router_runtime = None
        try:
            if XINFERENCE_TOKEN_ROUTER_ENABLED:
                supervisor_ref = await self._get_supervisor_ref()
                token_router_runtime = (
                    await supervisor_ref.resolve_token_router_runtime(model_uid)
                )
        except Exception:
            logger.exception("Failed to resolve Anthropic model target: %s", model_uid)
            return self._anthropic_error(
                500, "Failed to resolve the requested model", request_id
            )

        openai_body = canonical.to_openai_body()
        if body.get("cache_salt") is not None:
            openai_body["cache_salt"] = body["cache_salt"]
        if token_router_runtime is not None:
            if canonical.parallel_tool_calls is False:
                return self._anthropic_error(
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
                return self._anthropic_error(
                    503,
                    f"No ready Token Router runtime is available for virtual model {model_uid}",
                    request_id,
                    headers={"Retry-After": "1"},
                )
            try:
                (
                    upstream_response,
                    request_id,
                ) = await self._open_token_router_chat_completion(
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
                return self._anthropic_error(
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
                return self._anthropic_error(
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
                        self._iter_openai_sse_bytes(upstream_chunks),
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
                                "type": self._anthropic_error_type(500, exc),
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
                return self._anthropic_error(502, str(exc), request_id)
            finally:
                await upstream_response.aclose()

        try:
            model = await require_model(
                self._get_supervisor_ref,
                model_uid,
                self._report_error_event,
                **routing_options(openai_body, messages=canonical.messages),
            )
            is_vllm_backend = (
                hasattr(model, "is_vllm_backend") and await model.is_vllm_backend()
            )
        except HTTPException as exc:
            return self._anthropic_error(
                exc.status_code, str(exc.detail), request_id, headers=exc.headers
            )
        except Exception as exc:
            logger.error(exc, exc_info=True)
            return self._anthropic_error(500, str(exc), request_id)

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
                operation_error = self._get_model_operation_error(prepared)
                if operation_error is not None:
                    return self._anthropic_model_operation_error(
                        operation_error, request_id
                    )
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
                return self._anthropic_error(501, str(exc), request_id)
            except ValueError as exc:
                return self._anthropic_error(400, str(exc), request_id, exc=exc)
            except Exception as exc:
                logger.exception("Anthropic backend preparation failed")
                status_code = (
                    400
                    if self._is_context_length_error(exc)
                    else 429 if "Rate limit reached" in str(exc) else 500
                )
                return self._anthropic_error(status_code, str(exc), request_id, exc=exc)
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
                _SSERequestAbortController(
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
                            _cleanup_model_stream(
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
                        self._iter_model_openai_chunks(model_chunks),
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
                    exc = await self._get_model_last_error(model.uid, exc)
                    logger.exception("Anthropic physical model stream failed")
                    await self._report_error_event(model_uid, str(exc))
                    request_error = self._model_request_error_detail(exc)
                    yield {
                        "error": {
                            "type": self._anthropic_error_type(
                                400 if request_error is not None else 500, exc
                            ),
                            "message": request_error or str(exc),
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
                            await _release_model_stream(model, iterator)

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

                async def handle_disconnect(message: Dict[str, Any]) -> None:
                    try:
                        await abort_controller.handle_disconnect(message)
                    finally:
                        await release_stream_resources()

                _observe_sse_disconnect(response, handle_disconnect)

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
                    result = await _run_non_streaming_request(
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
                return self._anthropic_error(501, str(exc), request_id)
            except RequestIdConflictError as exc:
                return self._anthropic_error(409, exc.client_message, request_id)
            except Exception as exc:
                exc = await self._get_model_last_error(model.uid, exc)
                logger.error(exc, exc_info=True)
                await self._report_error_event(model_uid, str(exc))
                status_code = 429 if "Rate limit reached" in str(exc) else 500
                return self._anthropic_error(status_code, str(exc), request_id, exc=exc)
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
                return await _run_non_streaming_request(
                    request,
                    model,
                    model_request_id,
                    "chat",
                    generate_message_response(),
                )
            return await generate_message_response()
        except AnthropicProtocolError as exc:
            return self._anthropic_error(
                exc.status_code,
                exc.message,
                request_id,
                error_type=exc.error_type,
            )
        except NotImplementedError as exc:
            return self._anthropic_error(501, str(exc), request_id)
        except RequestIdConflictError as exc:
            return self._anthropic_error(409, exc.client_message, request_id)
        except Exception as exc:
            exc = await self._get_model_last_error(model.uid, exc)
            logger.error(exc, exc_info=True)
            await self._report_error_event(model_uid, str(exc))
            status_code = 429 if "Rate limit reached" in str(exc) else 500
            return self._anthropic_error(status_code, str(exc), request_id, exc=exc)

    @staticmethod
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

    @classmethod
    def _responses_model_error(cls, exc: Exception) -> JSONResponse:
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

    @staticmethod
    def _is_vllm_reasoning_backend(desc: Dict[str, Any], is_vllm_backend: bool) -> bool:
        # The P/D router reports vLLM compatibility for non-vLLM engines too.
        return (
            is_vllm_backend and (desc.get("model_engine") or "vllm").lower() == "vllm"
        )

    @staticmethod
    def _needs_vllm_forced_tool_preflight(
        desc: Dict[str, Any], kwargs: Dict[str, Any], is_vllm_backend: bool
    ) -> bool:
        """Whether vLLM will use constrained decoding for this tool choice."""
        from ..model.llm.tool_controls import is_vllm_forced_tool_choice

        return RESTfulAPI._is_vllm_reasoning_backend(
            desc, is_vllm_backend
        ) and is_vllm_forced_tool_choice(kwargs, desc.get("model_family"))

    @staticmethod
    def _load_reasoning_preflight(prepared: Any) -> Dict[str, Any]:
        """Decode a reasoning preflight result and validate any error entry."""
        if isinstance(prepared, (str, bytes)):
            prepared = json.loads(prepared)
        if not isinstance(prepared, dict):
            raise ValueError("Invalid reasoning preflight response")
        if "error" in prepared:
            error = prepared["error"]
            if (
                not isinstance(error, dict)
                or error.get("status") not in {400, 501}
                or not isinstance(error.get("message"), str)
            ):
                raise ValueError("Invalid reasoning preflight error")
        return prepared

    async def _preflight_responses_forced_tools(
        self, request: Request, model: Any, model_uid: str, kwargs: Dict[str, Any]
    ) -> Union[Dict[str, Any], JSONResponse, None]:
        """Run the same forced-tool preflight as Chat Completions.

        Returns the prepared config, an error response, or None when the
        request does not need the preflight.
        """
        from ..model.llm.tool_controls import is_forced_tool_choice

        if not is_forced_tool_choice(kwargs):
            return None
        try:
            supervisor_ref = await self._get_supervisor_ref()
            desc = await supervisor_ref.describe_model(
                model_uid, selected_replica_uid=model.uid.decode()
            )
            if not self._needs_vllm_forced_tool_preflight(
                desc, kwargs, await model.is_vllm_backend()
            ):
                return None
            prepared = self._load_reasoning_preflight(
                await model.prepare_reasoning_request(kwargs)
            )
        except ModelNotReadyError:
            return self._responses_error(
                503,
                "Model is loading, please retry later",
                headers={"Retry-After": "30"},
            )
        except Exception as exc:
            if (
                "Rate limit reached" in str(exc)
                or self._model_request_error_detail(exc) is not None
            ):
                return self._responses_model_error(exc)
            logger.exception("Responses forced-tool preflight failed")
            return self._responses_error(
                503, "Reasoning request preflight is temporarily unavailable"
            )
        if "error" not in prepared:
            return prepared
        mark_inference_rejection(request, "reasoning_preflight")
        return self._responses_error(
            prepared["error"]["status"], prepared["error"]["message"]
        )

    async def create_response(self, request: Request) -> Response:
        try:
            raw_body = await request.json()
        except Exception:
            mark_inference_rejection(request, "invalid_json")
            return self._responses_error(400, "Request body must be valid JSON")
        note_inference_request_identity(request, raw_body)
        try:
            req = parse_responses_request(raw_body)
        except ResponsesProtocolError as exc:
            mark_inference_rejection(request, "responses_protocol")
            return self._responses_error(
                exc.status_code, exc.message, param=exc.param, code=exc.code
            )
        except (AttributeError, KeyError, TypeError) as exc:
            mark_inference_rejection(request, "invalid_request")
            return self._responses_error(400, f"Invalid request: {exc}")

        model_uid = req.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("llm")
        try:
            self._check_model_access(request, model_uid, "LLM")
            self._apply_cache_salt(request, raw_body, req.chat_body)
            admission_response = await _run_inference_admission(request, model_uid)
        except HTTPException as exc:
            mark_inference_rejection(request, getattr(exc, "reason", "untagged"))
            return self._responses_error(
                exc.status_code, str(exc.detail), headers=exc.headers
            )
        if admission_response is not None:
            return admission_response

        token_router_runtime = None
        try:
            if XINFERENCE_TOKEN_ROUTER_ENABLED:
                supervisor_ref = await self._get_supervisor_ref()
                token_router_runtime = (
                    await supervisor_ref.resolve_token_router_runtime(model_uid)
                )
        except Exception:
            logger.exception("Failed to resolve Responses model target: %s", model_uid)
            return self._responses_error(500, "Failed to resolve the requested model")
        if token_router_runtime is not None:
            req.chat_body.pop("reasoning_effort", None)
            return await self._create_response_via_token_router(
                request, req, token_router_runtime
            )

        try:
            model = await require_model(
                self._get_supervisor_ref,
                model_uid,
                self._report_error_event,
                **routing_options(req.chat_body, messages=req.chat_body["messages"]),
            )
        except HTTPException as exc:
            mark_inference_rejection(request, getattr(exc, "reason", "untagged"))
            return self._responses_error(
                exc.status_code, str(exc.detail), headers=exc.headers
            )
        except Exception as exc:
            logger.error(exc, exc_info=True)
            return self._responses_error(500, str(exc))

        messages = req.chat_body["messages"]
        kwargs = {
            key: value
            for key, value in req.chat_body.items()
            if key not in {"model", "messages"}
        }
        if "reasoning_effort" in kwargs:
            from ..model.llm.reasoning_controls import (
                ReasoningEffortConfig,
                normalize_reasoning_controls,
            )

            try:
                desc = await (await self._get_supervisor_ref()).describe_model(
                    model_uid, selected_replica_uid=model.uid.decode()
                )
            except ModelNotReadyError as exc:
                return self._responses_error(
                    503,
                    f"Model is loading, please retry later: {exc}",
                    headers={"Retry-After": "30"},
                )
            except Exception as exc:
                logger.error(exc, exc_info=True)
                await self._report_error_event(model_uid, str(exc))
                if isinstance(exc, ValueError):
                    mark_inference_rejection(request, "describe_model")
                    return self._responses_error(400, str(exc))
                return self._responses_error(500, str(exc))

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
                return self._responses_error(400, str(exc), param="reasoning.effort")
        raw_kwargs = dict(kwargs)
        preflight = await self._preflight_responses_forced_tools(
            request, model, model_uid, kwargs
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
                    return await _run_non_streaming_request(
                        request,
                        model,
                        model_request_id,
                        "responses",
                        generate_response(),
                    )
                return await generate_response()
            except RequestIdConflictError as exc:
                return self._responses_model_error(exc)
            except Exception as exc:
                exc = await self._get_model_last_error(model.uid, exc)
                logger.error(exc, exc_info=True)
                await self._report_error_event(model_uid, str(exc))
                return self._responses_model_error(exc)

        try:
            iterator = await model.chat(
                messages, kwargs, raw_params=raw_kwargs, request_id=model_request_id
            )
        except RequestIdConflictError as exc:
            return self._responses_model_error(exc)
        except Exception as exc:
            exc = await self._get_model_last_error(model.uid, exc)
            logger.error(exc, exc_info=True)
            await self._report_error_event(model_uid, str(exc))
            return self._responses_model_error(exc)

        abort_controller = _SSERequestAbortController(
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
                    _cleanup_model_stream(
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
                self._iter_model_openai_chunks(model_chunks),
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
                exc = await self._get_model_last_error(model.uid, exc)
                logger.exception("Responses physical model stream failed")
                await self._report_error_event(model_uid, str(exc))
                yield {"error": self._model_request_error_detail(exc) or exc}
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
        _observe_sse_disconnect(response, handle_disconnect)
        return response

    async def _create_response_via_token_router(
        self,
        request: Request,
        req: ResponsesRequest,
        runtime: Dict[str, Any],
    ) -> Response:
        if not runtime.get("available"):
            return self._responses_error(
                503,
                f"No ready Token Router runtime is available for virtual model {req.model}",
                headers={"Retry-After": "1"},
            )
        try:
            upstream_response, _ = await self._open_token_router_chat_completion(
                request, req.chat_body, runtime, forward_external_credential=False
            )
        except httpx.HTTPError:
            logger.exception(
                "Responses Token Router connection failed: virtual_model_uid=%s",
                req.model,
            )
            return self._responses_error(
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
            return self._responses_error(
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
                return self._responses_error(502, str(exc))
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
                self._iter_openai_sse_bytes(upstream_chunks),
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

    async def create_embedding(self, request: Request) -> Response:
        try:
            payload = await request.json()
            body = CreateEmbeddingRequest.parse_obj(payload)
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        encoding_format = payload.get("encoding_format")
        if encoding_format is not None and encoding_format not in ("float", "base64"):
            raise HTTPException(
                status_code=400, detail="encoding_format must be 'float' or 'base64'"
            )
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("embedding")
        self._check_model_access(request, model_uid, "embedding")
        exclude = {
            "model",
            "input",
            "user",
            "encoding_format",
        }
        kwargs = _sanitize_public_kwargs(
            {key: value for key, value in payload.items() if key not in exclude}
        )
        if "truncate_prompt_tokens" in kwargs:
            # Forward the integer the schema validated, not the raw JSON value.
            kwargs["truncate_prompt_tokens"] = body.truncate_prompt_tokens

        from ..extensions import resolve_replica_policy_provider

        provider = resolve_replica_policy_provider()

        embedding_input = body.input
        if (
            isinstance(embedding_input, list)
            and len(embedding_input) > 0
            and all(
                isinstance(t, int) and not isinstance(t, bool) for t in embedding_input
            )
        ):
            # A flat list of ints is ONE token array (OpenAI ``input: [1, 2]``).
            # Wrap it before batching, which would merge it with other requests.
            embedding_input = [embedding_input]

        async def serve():
            model = await require_model(
                self._get_supervisor_ref, model_uid, self._report_error_event
            )
            try:
                kwargs["model_uid"] = model_uid
                embedding = await model.create_embedding(embedding_input, **kwargs)
                if encoding_format == "base64":
                    embedding = _encode_embeddings_base64(embedding)
                return Response(embedding, media_type="application/json")
            except InvalidModelRequestError as e:
                raise HTTPException(status_code=400, detail=e.client_message) from e
            except RequestQueueFullError as e:
                raise HTTPException(
                    status_code=429, detail=e.args[0], headers={"Retry-After": "1"}
                ) from None
            except ModelNotReadyError as e:
                raise HTTPException(
                    status_code=503, detail=str(e), headers={"Retry-After": "1"}
                ) from None
            except Exception as e:
                e = await self._get_model_last_error(model.uid, e)
                logger.error(e, exc_info=True)
                await self._report_error_event(model_uid, str(e))
                self.handle_request_limit_error(e)
                raise HTTPException(status_code=500, detail=str(e))

        if provider is None:
            return await serve()

        async def wait_for_disconnect():
            while (await request.receive())["type"] != "http.disconnect":
                pass

        generation = asyncio.create_task(serve())
        listener = asyncio.create_task(wait_for_disconnect())
        try:
            await asyncio.wait(
                (generation, listener), return_when=asyncio.FIRST_COMPLETED
            )
            if generation.done():
                return generation.result()
            listener.result()
            report_client_disconnect(request)
            return Response(status_code=499)
        finally:
            for task in (generation, listener):
                if not task.done():
                    task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(generation, listener, return_exceptions=True)

    async def convert_ids_to_tokens(self, request: Request) -> Response:
        try:
            payload = await request.json()
            body = CreateEmbeddingRequest.parse_obj(payload)
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("embedding")
        self._check_model_access(request, model_uid, "embedding")
        exclude = {
            "model",
            "input",
            "user",
        }
        kwargs = _sanitize_public_kwargs(
            {key: value for key, value in payload.items() if key not in exclude}
        )

        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            decoded_texts = await model.convert_ids_to_tokens(body.input, **kwargs)
            return Response(decoded_texts, media_type="application/json")
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_systemone(self, request: Request) -> Response:
        from .schemas.decisions import SystemOneRequest

        payload = await _read_llm_request_body(request)
        model_uid = payload.get("model")
        if not isinstance(model_uid, str) or not model_uid.strip():
            raise HTTPException(
                status_code=400, detail="model must be a non-empty string"
            )
        self._set_trace_model(model_uid)
        description = await self.describe_model(model_uid)
        model_type = json.loads(description.body).get("model_type")
        if isinstance(model_type, str) and model_type.lower() == "llm":
            return await self._create_llm_systemone(request, model_uid, payload)

        try:
            body = SystemOneRequest.parse_obj(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        self._set_trace_model_type("decision")
        self._check_model_access(request, body.model, "decision")
        model = await require_model(
            self._get_supervisor_ref, body.model, self._report_error_event
        )
        request_id = f"decision-{uuid.uuid4().hex}"
        try:
            return await _run_non_streaming_request(
                request,
                model,
                request_id,
                "decision",
                model.decide(body.dict(exclude_none=True), request_id=request_id),
            )
        except HTTPException:
            raise
        except ModelNotReadyError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Model is loading, please retry later: {exc}",
                headers={"Retry-After": "30"},
            ) from exc
        except InvalidModelRequestError as exc:
            raise HTTPException(status_code=400, detail=exc.client_message) from exc
        except Exception as exc:
            self.handle_request_limit_error(exc)
            logger.warning(
                "Decision inference failed for %s (%s)",
                body.model,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=500, detail="Decision inference failed."
            ) from exc

    async def _create_llm_systemone(
        self, request: Request, model_uid: str, payload: Dict[str, Any]
    ) -> Response:
        from ..model.llm.decision import DecisionRequest, DecisionScoringError

        self._set_trace_model_type("LLM")
        self._check_model_access(request, model_uid, "LLM")
        try:
            self._apply_cache_salt(request, payload)
            body = DecisionRequest.model_validate(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )
        request_id = f"decision-{uuid.uuid4().hex}"
        try:
            return await _run_non_streaming_request(
                request,
                model,
                request_id,
                "decision",
                model.decision(body.model_dump(), request_id=request_id),
            )
        except HTTPException:
            raise
        except ModelNotReadyError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Model is loading, please retry later: {exc}",
                headers={"Retry-After": "30"},
            ) from exc
        except RequestIdConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except DecisionScoringError as exc:
            raise HTTPException(
                status_code=500,
                detail="Model returned no usable decision probabilities",
            ) from exc
        except ValueError as exc:
            self.handle_request_limit_error(exc, sanitize=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            self.handle_request_limit_error(exc, sanitize=True)
            await self._report_error_event(model_uid, str(exc))
            raise

    async def rerank(self, request: Request) -> Response:
        try:
            payload = await request.json()
            body = RerankRequest.parse_obj(payload)
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("rerank")
        self._check_model_access(request, model_uid, "rerank")
        parsed_kwargs = _parse_kwargs(body.kwargs)

        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            scores = await model.rerank(
                body.documents,
                body.query,
                top_n=body.top_n,
                max_chunks_per_doc=body.max_chunks_per_doc,
                return_documents=body.return_documents,
                return_len=body.return_len,
                **parsed_kwargs,
            )
            return Response(scores, media_type="application/json")
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_audio_embedding(
        self,
        request: Request,
        model: str = Form(...),
        file: UploadFile = File(media_type="application/octet-stream"),
    ) -> Response:
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("audio")
        self._check_model_access(request, model_uid, "audio")
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            embedding = await model_ref.create_audio_embedding(
                audio=await file.read(), model_uid=model_uid
            )
            return Response(content=embedding, media_type="application/json")
        except (InvalidAudioInputError, InvalidModelRequestError) as e:
            logger.warning(
                "Invalid audio embedding request for model %s: %s", model_uid, e
            )
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_transcriptions(
        self,
        request: Request,
        model: str = Form(...),
        file: UploadFile = File(media_type="application/octet-stream"),
        language: Optional[str] = Form(None),
        prompt: Optional[str] = Form(None),
        response_format: Optional[str] = Form("json"),
        temperature: Optional[float] = Form(0),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        form = await request.form()
        timestamp_granularities = form.getlist("timestamp_granularities[]") or None
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("audio")
        self._check_model_access(request, model_uid, "audio")
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            transcription = await model_ref.transcriptions(
                audio=await file.read(),
                language=language,
                prompt=prompt,
                response_format=model_response_format(
                    response_format, timestamp_granularities
                ),
                temperature=temperature,
                timestamp_granularities=timestamp_granularities,
                **parsed_kwargs,
            )
            return transcription_response(transcription, response_format)
        except (InvalidAudioInputError, InvalidModelRequestError) as e:
            logger.warning(
                "Invalid transcription request for model %s: %s", model_uid, e
            )
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_translations(
        self,
        request: Request,
        model: str = Form(...),
        file: UploadFile = File(media_type="application/octet-stream"),
        language: Optional[str] = Form(None),
        prompt: Optional[str] = Form(None),
        response_format: Optional[str] = Form("json"),
        temperature: Optional[float] = Form(0),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        form = await request.form()
        timestamp_granularities = form.getlist("timestamp_granularities[]") or None
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("audio")
        self._check_model_access(request, model_uid, "audio")
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            translation = await model_ref.translations(
                audio=await file.read(),
                language=language,
                prompt=prompt,
                response_format=model_response_format(
                    response_format, timestamp_granularities
                ),
                temperature=temperature,
                timestamp_granularities=timestamp_granularities,
                **parsed_kwargs,
            )
            return transcription_response(translation, response_format)
        except (InvalidAudioInputError, InvalidModelRequestError) as e:
            logger.warning("Invalid translation request for model %s: %s", model_uid, e)
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_speech(
        self,
        request: Request,
        prompt_speech: Optional[UploadFile] = File(
            None, media_type="application/octet-stream"
        ),
        prompt_latent: Optional[UploadFile] = File(
            None, media_type="application/octet-stream"
        ),
    ) -> Response:
        content_type = request.headers.get("content-type", "").split(";", 1)[0]
        media_type = content_type.strip().lower()
        try:
            if media_type == "multipart/form-data":
                if prompt_speech is None and prompt_latent is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Upload a prompt_speech or prompt_latent file",
                    )
                f = await request.form()
            elif media_type == "application/x-www-form-urlencoded":
                raise HTTPException(
                    status_code=415,
                    detail="Expected application/json or multipart/form-data",
                )
            else:
                f = await request.json()
            body = SpeechRequest.parse_obj(f)
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("audio")
        self._check_model_access(request, model_uid, "audio")
        parsed_kwargs = _parse_kwargs(body.kwargs)
        if body.seed is not None:
            if "seed" in parsed_kwargs:
                raise HTTPException(
                    status_code=400,
                    detail="seed is specified in both the top-level field and kwargs; provide only one.",
                )
            seed = body.seed
            if media_type == "multipart/form-data":
                if not isinstance(seed, str) or not re.fullmatch(r"-?[0-9]+", seed):
                    raise HTTPException(
                        status_code=400, detail="Seed must be an integer"
                    )
                try:
                    seed = int(seed)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail="Invalid seed") from exc
            parsed_kwargs["seed"] = seed
        parsed_kwargs.pop("_speech_call_id", None)
        for name in ("input", "voice", "speed", "stream", "response_format"):
            if name in parsed_kwargs:
                raise HTTPException(
                    status_code=400, detail=f"Provide {name} at the top level."
                )
        for field in ("source_audio_path", "prompt_audio_path"):
            if field in f or field in parsed_kwargs:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{field} is not allowed in speech requests. "
                        "Upload reference audio with prompt_speech instead."
                    ),
                )
        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            if (
                "instruct" in f
                or "cot" in f
                or (
                    "instruct" in parsed_kwargs
                    and (
                        f.get("response_format") is None
                        or not isinstance(f["input"], str)
                        or not isinstance(f.get("stream", False), bool)
                    )
                )
            ):
                description = await (await self._get_supervisor_ref()).describe_model(
                    model_uid, selected_replica_uid=model.uid.decode()
                )
                if description.get("model_family") == "groovamusic":
                    _apply_groovamusic_options(body, f, parsed_kwargs)
            if prompt_speech is not None:
                parsed_kwargs["prompt_speech"] = await prompt_speech.read()
            if prompt_latent is not None:
                parsed_kwargs["prompt_latent"] = await prompt_latent.read()

            async def generate() -> Response:
                out = await model.speech(
                    input=body.input,
                    voice=body.voice,
                    response_format=body.response_format,
                    speed=body.speed,
                    stream=body.stream,
                    **parsed_kwargs,
                )
                if body.stream:
                    return _SpeechStreamResponse(request, model, out)
                return Response(
                    media_type=_audio_response_media_type(body.response_format),
                    content=out,
                )

            if body.stream:
                return await generate()

            # A disconnect can race ahead of actor admission. Never abort a
            # public ID that may still belong to another caller.
            call_id = f"speech-{uuid.uuid4().hex}"
            if parsed_kwargs.get("request_id"):
                parsed_kwargs["request_id"] = str(parsed_kwargs["request_id"])
                parsed_kwargs["_speech_call_id"] = call_id
            else:
                parsed_kwargs["request_id"] = call_id
            return await _run_non_streaming_request(
                request, model, call_id, "speech", generate()
            )
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except (InvalidAudioInputError, InvalidModelRequestError) as e:
            logger.warning("Invalid speech request for model %s: %s", model_uid, e)
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_images(self, request: Request) -> Response:
        """Generate images for a direct call or a detached generation task.

        ``GenerationTasks`` reuses this handler with a synthetic ASGI request
        whose path is rewritten to ``/v1/images/generations`` and whose state
        carries the model request id and audit identity. Keep the request-scoped
        reads (``request.json()``, ``request.state``) and the response shape
        compatible with that reuse.
        """
        try:
            body = TextToImageRequest.parse_obj(await request.json())
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        _check_media_count(body.n)
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")
        self._check_model_access(request, model_uid, "image")
        _check_image_response_format(body.response_format)
        kwargs = _parse_kwargs(body.kwargs or None)
        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = kwargs.get("request_id")
            self._add_running_task(request_id)
            image_list = await model.text_to_image(
                prompt=body.prompt,
                n=body.n,
                size=body.size,
                response_format=body.response_format,
                **kwargs,
            )
            return Response(content=image_list, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    @staticmethod
    async def _parse_sdapi_request(schema, request, query=False):
        try:
            return schema.parse_obj(
                request.query_params if query else await _read_json(request)
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def sdapi_options(self, request: Request) -> Response:
        body = await self._parse_sdapi_request(SDAPIOptionsRequest, request)
        model_uid = body.sd_model_checkpoint
        if model_uid:
            self._check_model_access(request, model_uid, "image")
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")

        try:
            if not model_uid:
                raise ValueError("Unknown model")
            await actor_call(
                await self._get_supervisor_ref(),
                "get_model",
                model_uid,
                _rpc_correlation_id=get_model_request_id(request),
            )
            return Response()
        except ModelNotReadyError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Model is loading, please retry later: {e}",
                headers={"Retry-After": "30"},
            )
        except ValueError as ve:
            logger.error(str(ve), exc_info=True)
            await self._report_error_event(model_uid, str(ve))
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_sd_models(self, request: Request) -> Response:
        try:
            models = await (await self._get_supervisor_ref()).list_models()
            sd_models = []
            for model_name, info in models.items():
                if info["model_type"] != "image":
                    continue
                try:
                    self._check_model_access(request, model_name, "image")
                except HTTPException as exc:
                    if exc.status_code == 403:
                        continue
                    raise
                sd_models.append({"model_name": model_name, "config": None})
            return JSONResponse(content=sd_models)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_samplers(self, request: Request) -> Response:
        try:
            from ..model.image.stable_diffusion.core import SAMPLING_METHODS

            samplers = [
                {"name": sample_method, "alias": [], "options": {}}
                for sample_method in SAMPLING_METHODS
            ]
            return JSONResponse(content=samplers)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_txt2img(self, request: Request) -> Response:
        body = await self._parse_sdapi_request(SDAPITxt2imgRequst, request)
        extra_kwargs = _parse_kwargs(body.kwargs or None)
        model_uid = body.model or body.override_settings.get("sd_model_checkpoint")
        self._check_model_access(request, model_uid, "image")
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")

        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            kwargs = body.dict(exclude_none=True, exclude={"kwargs"})
            kwargs.update(extra_kwargs)
            image_list = await model.txt2img(
                **kwargs,
            )
            return Response(content=image_list, media_type="application/json")
        except asyncio.CancelledError:
            raise HTTPException(
                status_code=409,
                detail=f"The request has been cancelled: {kwargs.get('request_id')}",
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_img2img(self, request: Request) -> Response:
        body = await self._parse_sdapi_request(SDAPIImg2imgRequst, request)
        extra_kwargs = _parse_kwargs(body.kwargs or None)
        model_uid = body.model or body.override_settings.get("sd_model_checkpoint")
        self._check_model_access(request, model_uid, "image")
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")

        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            kwargs = body.dict(exclude_none=True, exclude={"kwargs"})
            kwargs.update(extra_kwargs)
            image_list = await model.img2img(
                **kwargs,
            )
            return Response(content=image_list, media_type="application/json")
        except asyncio.CancelledError:
            raise HTTPException(
                status_code=409,
                detail=f"The request has been cancelled: {kwargs.get('request_id')}",
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_variations(
        self,
        request: Request,
        model: str = Form(...),
        image: List[UploadFile] = File(media_type="application/octet-stream"),
        prompt: Optional[Union[str, List[str]]] = Form(None),
        negative_prompt: Optional[Union[str, List[str]]] = Form(None),
        n: Optional[int] = Form(1),
        response_format: Optional[str] = Form("url"),
        size: Optional[str] = Form(None),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        _check_media_count(n)
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")
        self._check_model_access(request, model_uid, "image")
        _check_image_response_format(response_format)
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)

            uploads = [_decode_upload_image(img.file, "image") for img in image]
            if any(animated for _, animated in uploads):
                description = await (await self._get_supervisor_ref()).describe_model(
                    model_uid, selected_replica_uid=model_ref.uid.decode()
                )
                _check_animated_image_support(description)

            images = [img for img, _ in uploads]
            image_list = await model_ref.image_to_image(
                image=images[0] if len(images) == 1 else images,
                prompt=prompt,
                negative_prompt=negative_prompt,
                n=n,
                size=size,
                response_format=response_format,
                **parsed_kwargs,
            )
            return Response(content=image_list, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_inpainting(
        self,
        request: Request,
        model: str = Form(...),
        image: UploadFile = File(media_type="application/octet-stream"),
        mask_image: UploadFile = File(media_type="application/octet-stream"),
        prompt: Optional[Union[str, List[str]]] = Form(None),
        negative_prompt: Optional[Union[str, List[str]]] = Form(None),
        n: Optional[int] = Form(1),
        response_format: Optional[str] = Form("url"),
        size: Optional[str] = Form(None),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        _check_media_count(n)
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")
        self._check_model_access(request, model_uid, "image")
        _check_image_response_format(response_format)
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)
            im = _open_upload_image(image.file, "image")
            mask_im = _open_upload_image(mask_image.file, "mask_image")
            if not size:
                w, h = im.size
                size = f"{w}*{h}"
            image_list = await model_ref.inpainting(
                image=im,
                mask_image=mask_im,
                prompt=prompt,
                negative_prompt=negative_prompt,
                n=n,
                size=size,
                response_format=response_format,
                **parsed_kwargs,
            )
            return Response(content=image_list, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_ocr(
        self,
        request: Request,
        model: str = Form(...),
        image: UploadFile = File(media_type="application/octet-stream"),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")
        self._check_model_access(request, model_uid, "image")
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)
            head = image.file.read(len(PDF_MAGIC))
            image.file.seek(0)
            is_pdf = is_pdf_upload(image.content_type, head)
            # Whole-document tasks parse the PDF themselves and need the
            # original bytes plus every page at once, so they bypass the
            # per-page rasterizing path below.
            requested_task = parsed_kwargs.get("task")
            if (
                isinstance(requested_task, str)
                and requested_task in WHOLE_DOCUMENT_OCR_TASKS
            ):
                task = requested_task
                if not is_pdf:
                    raise HTTPException(
                        status_code=400,
                        detail=f"OCR task {task!r} requires a PDF upload",
                    )
                for unsupported in ("pages", "dpi"):
                    if unsupported in parsed_kwargs:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                f"`{unsupported}` is not supported for OCR task "
                                f"{task!r}, which parses the whole document"
                            ),
                        )
                from ..model.image.ocr.deepdoc import MAX_PARSE_ZOOMIN, parse_zoomin

                data = image.file.read()
                try:
                    # The model validates this too; it is needed here to
                    # budget the raster before the bytes are handed over.
                    zoomin = parse_zoomin(parsed_kwargs.get("zoomin"))
                    await asyncio.to_thread(
                        validate_pdf_for_parse, data, zoomin, MAX_PARSE_ZOOMIN
                    )
                except ValueError as ve:
                    raise HTTPException(status_code=400, detail=str(ve))
                try:
                    result = await model_ref.ocr(
                        image=data,
                        **parsed_kwargs,
                    )
                except ValueError as ve:
                    # Bad `zoomin`/`image_scope` and friends are user input,
                    # not a server fault.
                    raise HTTPException(status_code=400, detail=str(ve))
                return Response(content=result, media_type="application/json")

            async def ocr_page(
                page: Image.Image, listener: Optional[asyncio.Task[None]] = None
            ) -> Response:
                # An RPC can still be sending the image when the client leaves.
                # Abort by a per-call ID, independent of reusable caller IDs.
                call_id = f"ocr-{uuid.uuid4().hex}"
                page_kwargs = dict(parsed_kwargs, _ocr_call_id=call_id)
                return await _run_non_streaming_request(
                    request,
                    model_ref,
                    call_id,
                    "ocr",
                    model_ref.ocr(image=page, **page_kwargs),
                    listener=listener,
                )

            if is_pdf:
                pages = parsed_kwargs.pop("pages", None)
                dpi = parsed_kwargs.pop("dpi", DEFAULT_PDF_OCR_DPI)
                try:
                    page_iter = await asyncio.to_thread(
                        rasterize_pdf, image.file.read(), pages=pages, dpi=dpi
                    )
                except ValueError as ve:
                    raise HTTPException(status_code=400, detail=str(ve))
                # Pages are rendered lazily, one at a time, so peak memory
                # stays at a single page regardless of document size.
                page_results = []
                # Page completion wins ties with disconnect. Keep the same
                # listener so the next page still sees a consumed disconnect.
                listener = asyncio.create_task(_wait_for_disconnect(request))
                try:
                    while not listener.done():
                        item = await asyncio.to_thread(next, page_iter, None)
                        if item is None:
                            break
                        page_number, page_image = item
                        try:
                            if listener.done():
                                break
                            response = await ocr_page(page_image, listener)
                        finally:
                            page_image.close()
                        if response.status_code != 200:
                            return response
                        page_results.append((page_number, json.loads(response.body)))
                    if listener.done():
                        listener.result()  # Propagate receive errors.
                        report_client_disconnect(request)
                        return Response(status_code=499)
                finally:
                    listener.cancel()
                    try:
                        page_iter.close()
                    finally:
                        with anyio.CancelScope(shield=True):
                            await asyncio.gather(listener, return_exceptions=True)
                body = merge_ocr_page_results(page_results)
                return Response(content=body, media_type="application/json")
            with _open_upload_image(image.file, "image") as im:
                return await ocr_page(im)
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except HTTPException:
            raise
        except InvalidModelRequestError as e:
            raise InferenceRequestRejected(
                400, e.client_message, reason="invalid_model_request"
            ) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_doc_analyze(
        self,
        request: Request,
        model: str = Form(...),
        file: UploadFile = File(media_type="application/octet-stream"),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        if not file.filename or file.size == 0:
            raise HTTPException(status_code=400, detail="File can't be empty")
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")
        self._check_model_access(request, model_uid, "image")
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)
            file_bytes = await file.read()
            if not file_bytes:
                raise HTTPException(status_code=400, detail="File can't be empty")
            file_name = file.filename
            data = await model_ref.docanalyze(
                file_bytes=file_bytes,
                file_name=file_name,
                **parsed_kwargs,
            )
            return Response(content=data, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except HTTPException:
            raise
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_image_edits(
        self,
        request: Request,
        prompt: str = Form(...),
        images: Optional[List[UploadFile]] = File(
            None, media_type="application/octet-stream"
        ),
        mask: Optional[UploadFile] = File(None, media_type="application/octet-stream"),
        model: Optional[str] = Form(None),
        n: Optional[int] = Form(1),
        size: Optional[str] = Form("original"),
        response_format: Optional[str] = Form("url"),
        stream: Optional[bool] = Form(False),
        use_lightning: Optional[bool] = Form(None),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        """OpenAI-compatible image edit endpoint.

        Accepts multiple image files via:
            -F "image=@image1.jpeg" -F "image=@image2.jpeg"
        The first image is used as the primary input; additional images
        are passed as reference images to the model.
        """
        import io

        _check_media_count(n)

        # If FastAPI didn't bind any files (e.g. client used "image[]" key),
        # fall back to manual form parsing.
        image_files: List[UploadFile] = images or []
        if not image_files:
            form = await request.form()
            image_files = (
                form.getlist("images[]")
                or form.getlist("images")
                or form.getlist("image[]")
                or form.getlist("image")
            )

        if not image_files:
            raise HTTPException(
                status_code=400, detail="At least one image file is required"
            )

        _check_image_response_format(response_format)
        parsed_kwargs = _parse_kwargs(kwargs)

        # Resolve model when the caller didn't specify one.
        if not model:
            try:
                models = await (await self._get_supervisor_ref()).list_models()
                required_ability = "inpainting" if mask is not None else "image2image"
                image_models = [
                    name
                    for name, info in models.items()
                    if info.get("model_type") == "image"
                    and required_ability in (info.get("model_ability") or [])
                ]
                if not image_models:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "No available image models found that support "
                            f"{required_ability}"
                        ),
                    )
                model = image_models[0]
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Failed to get available models: {e}", exc_info=True)
                raise HTTPException(
                    status_code=500, detail="Failed to get available models"
                )

        assert model is not None
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("image")
        self._check_model_access(request, model_uid, "image")
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)

            description = await (await self._get_supervisor_ref()).describe_model(
                model_uid, selected_replica_uid=model_ref.uid.decode()
            )
            model_name = description.get("model_name", "").lower()
            if mask is not None and description.get("model_family") == "ideogram46":
                raise InvalidModelRequestError(
                    "Ideogram-4.6-dev does not support masked editing"
                )
            minimax_engine = (
                (description.get("model_engine") or "").lower()
                if model_name == "minimax-h3-image"
                else None
            )
            if mask is not None and minimax_engine in ("sglang", "vllm"):
                engine_name = "SGLang" if minimax_engine == "sglang" else "vLLM"
                raise InvalidModelRequestError(
                    f"MiniMax-H3-Image does not support masked editing with {engine_name}"
                )
            preserve_alpha = model_name in {
                "qwen-image-2.1",
                "qwen-image-2.1-turbo",
                "ming-image-0.1-design",
                "ming-image-0.1-design-layer",
            }

            # Preserve transparent references for models with RGBA inputs.
            pil_images: list[Image.Image] = []
            for img_file in image_files:
                image_content = await img_file.read()
                pil_image, is_animated = _decode_upload_image(
                    io.BytesIO(image_content), "image"
                )
                if is_animated:
                    _check_animated_image_support(description)
                if preserve_alpha:
                    pil_image = pil_image.convert("RGBA")
                elif _has_transparency(pil_image):
                    # Palette and grayscale images can be transparent as well.
                    pil_image = pil_image.convert("RGBA")
                    background = Image.new("RGB", pil_image.size, (255, 255, 255))
                    background.paste(pil_image, mask=pil_image.split()[3])
                    pil_image = background
                elif pil_image.mode != "RGB":
                    pil_image = pil_image.convert("RGB")

                pil_images.append(pil_image)

            primary_image = pil_images[0]
            reference_images = pil_images[1:] if len(pil_images) > 1 else []

            # Normalise the size parameter.
            if size and size != "original":
                model_size = size.replace("x", "*")
            else:
                model_size = ""

            # The uploaded files are passed as image and mask_image below, and
            # the form's n becomes num_images_per_prompt in the model, so the
            # same names in the extra options must not reach the model.
            extra_options = {
                k: v
                for k, v in parsed_kwargs.items()
                if k not in ("image", "mask_image", "num_images_per_prompt")
            }
            model_params: dict[str, Any] = {
                "denoising_strength": 0.75,
                "negative_prompt": " ",
                **extra_options,
                "prompt": prompt,
                "n": n,
                "size": model_size,
                "response_format": response_format,
            }
            if reference_images:
                model_params["reference_images"] = reference_images
            if use_lightning is not None:
                model_params["use_lightning"] = use_lightning

            # DEBUG: Log the number of files and model params before processing
            logger.debug(
                f"Processing image edit with {len(image_files)} image(s), "
                f"model: {model_uid}, stream: {stream}, mask: {'yes' if mask else 'no'}, "
                f"model_params: {model_params}"
            )

            # Validate the mask before a streaming response is started.
            mask_image: Optional[Image.Image] = None
            if mask:
                mask_content = await mask.read()
                mask_image = _open_upload_image(io.BytesIO(mask_content), "mask")

            if stream:
                return EventSourceResponse(
                    self._stream_image_edit(
                        request,
                        model_ref,
                        primary_image,
                        reference_images,
                        mask_image,
                        model_params,
                    )
                )

            if mask_image is not None:
                result = await model_ref.inpainting(
                    image=primary_image,
                    mask_image=mask_image,
                    **model_params,
                )
            else:
                result = await model_ref.image_to_image(
                    image=primary_image,
                    **model_params,
                )

            return Response(content=result, media_type="application/json")

        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id or 'unknown'}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def _stream_image_edit(
        self,
        request: Request,
        model_ref,
        primary_image: Image.Image,
        reference_images: list,
        mask_image: Optional[Image.Image],
        model_params: dict,
    ):
        """Stream image editing progress and results."""
        import json
        from datetime import datetime

        try:
            yield {
                "event": "start",
                "data": json.dumps(
                    {
                        "type": "image_edit_started",
                        "timestamp": datetime.now().isoformat(),
                        "prompt": model_params.get("prompt", ""),
                        "image_count": 1 + len(reference_images),
                    }
                ),
            }

            if mask_image is not None:
                yield {
                    "event": "processing",
                    "data": json.dumps(
                        {
                            "type": "mask_loaded",
                            "timestamp": datetime.now().isoformat(),
                            "mask_size": mask_image.size,
                        }
                    ),
                }
                result = await model_ref.inpainting(
                    image=primary_image,
                    mask_image=mask_image,
                    **model_params,
                )
            else:
                yield {
                    "event": "processing",
                    "data": json.dumps(
                        {
                            "type": "starting_generation",
                            "timestamp": datetime.now().isoformat(),
                        }
                    ),
                }
                result = await model_ref.image_to_image(
                    image=primary_image,
                    **model_params,
                )

            result_data = json.loads(result)
            yield {
                "event": "complete",
                "data": json.dumps(result_data),
            }

        except RequestIdConflictError as e:
            # Another API instance can hold the same request_id on a shared
            # replica, so replica admission can still fail after the SSE
            # headers are sent. Report it as a conflict without the actor
            # address that str(e) carries.
            report_stream_failure(request, e, FailureOrigin.CLIENT)
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "type": "request_id_conflict",
                        "timestamp": datetime.now().isoformat(),
                        "error": e.client_message,
                    }
                ),
            }
        except Exception as e:
            report_stream_failure(
                request,
                e,
                (
                    FailureOrigin.CLIENT
                    if isinstance(e, InvalidModelRequestError)
                    else FailureOrigin.MODEL_GENERATOR
                ),
            )
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "type": "image_edit_error",
                        "timestamp": datetime.now().isoformat(),
                        "error": str(e),
                    }
                ),
            }

    async def create_flexible_infer(self, request: Request) -> Response:
        payload = await _read_llm_request_body(request)

        model_uid: Any = payload.get("model")
        self._set_trace_model(model_uid)
        self._set_trace_model_type("flexible")
        self._check_model_access(request, model_uid, None)
        # Launchers such as YOLO take keyword arguments only, so "args" may be
        # omitted or null.
        args = payload.get("args")
        if args is None:
            args = []

        exclude = {"model", "args"}
        kwargs = _sanitize_public_kwargs(
            {key: value for key, value in payload.items() if key not in exclude}
        )

        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        try:
            result = await model.infer(*args, **kwargs)
            return Response(result, media_type="application/json")
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_videos(self, request: Request) -> Response:
        """Generate videos for a direct call or a detached generation task.

        Same contract as :meth:`create_images`: the generation task store reuses
        this handler through a synthetic request whose path is
        ``/v1/video/generations``.
        """
        try:
            body = TextToVideoRequest.parse_obj(await request.json())
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        _check_media_count(body.n, video=True)
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("video")
        self._check_model_access(request, model_uid, "video")
        kwargs = _parse_kwargs(body.kwargs or None)
        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = kwargs.get("request_id")
            self._add_running_task(request_id)
            video_list = await model.text_to_video(
                prompt=body.prompt,
                n=body.n,
                **kwargs,
            )
            return Response(content=video_list, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id or 'unknown'}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            logger.warning("Invalid video request for model %s: %s", model_uid, e)
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_videos_from_images(
        self,
        request: Request,
        model: str = Form(...),
        image: UploadFile = File(media_type="application/octet-stream"),
        video: Optional[UploadFile] = File(None, media_type="application/octet-stream"),
        prompt: Optional[Union[str, List[str]]] = Form(None),
        negative_prompt: Optional[Union[str, List[str]]] = Form(None),
        n: Optional[int] = Form(1),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        _check_media_count(n, video=True)
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("video")
        self._check_model_access(request, model_uid, "video")
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            if video is not None:
                parsed_kwargs["video"] = await video.read()
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)
            video_list = await model_ref.image_to_video(
                image=_open_upload_image(image.file, "image"),
                prompt=prompt,
                negative_prompt=negative_prompt,
                n=n,
                **parsed_kwargs,
            )
            return Response(content=video_list, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id or 'unknown'}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            logger.warning("Invalid video request for model %s: %s", model_uid, e)
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_videos_from_first_last_frame(
        self,
        request: Request,
        model: str = Form(...),
        first_frame: UploadFile = File(media_type="application/octet-stream"),
        last_frame: UploadFile = File(media_type="application/octet-stream"),
        prompt: Optional[Union[str, List[str]]] = Form(None),
        negative_prompt: Optional[Union[str, List[str]]] = Form(None),
        n: Optional[int] = Form(1),
        kwargs: Optional[str] = Form(None),
    ) -> Response:
        _check_media_count(n, video=True)
        model_uid = model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("video")
        self._check_model_access(request, model_uid, "video")
        parsed_kwargs = _parse_kwargs(kwargs)
        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        request_id = None
        try:
            request_id = parsed_kwargs.get("request_id")
            self._add_running_task(request_id)
            video_list = await model_ref.flf_to_video(
                first_frame=_open_upload_image(first_frame.file, "first_frame"),
                last_frame=_open_upload_image(last_frame.file, "last_frame"),
                prompt=prompt,
                negative_prompt=negative_prompt,
                n=n,
                **parsed_kwargs,
            )
            return Response(content=video_list, media_type="application/json")
        except asyncio.CancelledError:
            err_str = f"The request has been cancelled: {request_id or 'unknown'}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except InvalidModelRequestError as e:
            logger.warning("Invalid video request for model %s: %s", model_uid, e)
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    async def create_mesh(self, request: Request) -> Response:
        model_uid, image, seed, steps, request_id, textured = (
            await _read_mesh_generation_form(request)
        )
        request_id = request_id or get_model_request_id(request)
        note_inference_request_identity(
            request, {"model": model_uid, "request_id": request_id}
        )
        self._set_trace_model(model_uid)
        self._set_trace_model_type("3d")
        self._check_model_access(request, model_uid, "3d")
        model = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )

        stream: Optional[_MeshStreamResponse] = None
        handed_off = False

        async def generate() -> Response:
            nonlocal stream
            iterator = await model.image_to_mesh(
                image=image,
                seed=seed,
                num_inference_steps=steps,
                request_id=request_id,
                **({"textured": True} if textured else {}),
            )
            stream = _MeshStreamResponse(request, model, iterator)
            await stream.read_header()
            return stream

        try:
            self._add_running_task(request_id)
            response = await _run_non_streaming_request(
                request, model, request_id, "mesh generation", generate()
            )
            handed_off = response is stream
            return response
        except InvalidModelRequestError as e:
            raise HTTPException(status_code=400, detail=e.client_message) from e
        except RequestIdConflictError as e:
            raise HTTPException(status_code=409, detail=e.client_message) from e
        except asyncio.CancelledError as e:
            raise HTTPException(
                status_code=409, detail=f"The request has been cancelled: {request_id}"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            if stream is not None and not handed_off:
                await stream._release()

    async def create_world(self, request: Request) -> Response:
        try:
            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > _MAX_WORLD_REQUEST_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="World generation request is too large",
                        )
                except ValueError:
                    raise HTTPException(
                        status_code=400, detail="Invalid Content-Length header"
                    ) from None

            raw_body = bytearray()
            async for chunk in request.stream():
                if len(raw_body) + len(chunk) > _MAX_WORLD_REQUEST_BYTES:
                    raise HTTPException(
                        status_code=413, detail="World generation request is too large"
                    )
                raw_body.extend(chunk)
            body = WorldGenerationRequest.parse_obj(json.loads(raw_body))
        except RecursionError:
            # A body nested past the decoder's depth limit raises RecursionError.
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"Invalid request body: {e}")
        model_uid = body.model
        self._set_trace_model(model_uid)
        self._set_trace_model_type("world")
        self._check_model_access(request, model_uid, "world")
        if body.image is not None and body.video is not None:
            raise HTTPException(
                status_code=400,
                detail="Only one of image and video may be provided",
            )
        for media_type, reference in (("image", body.image), ("video", body.video)):
            if reference is None:
                continue
            header, separator, _ = reference.partition(",")
            if (
                not separator
                or not header.startswith(f"data:{media_type}/")
                or ";base64" not in header
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"World generation {media_type} must be a base64 data URL. "
                        "Use the Xinference client to encode local files."
                    ),
                )

        model_ref = await require_model(
            self._get_supervisor_ref, model_uid, self._report_error_event
        )
        generation_config = dict(body.generation_config)
        model_kwargs = dict(body.extra_body)
        kwargs_request_id = model_kwargs.pop("request_id", None)
        config_request_id = generation_config.pop("request_id", None)
        request_id = kwargs_request_id or config_request_id or uuid.uuid4().hex
        try:
            self._add_running_task(request_id)
            result = await model_ref.world_generate(
                prompt=body.prompt,
                image=body.image,
                video=body.video,
                generation_config=generation_config,
                model_kwargs=model_kwargs,
                request_id=request_id,
            )
            return Response(content=result, media_type="application/json")
        except asyncio.CancelledError:
            if request_id:
                try:
                    await asyncio.shield(model_ref.abort_request(request_id))
                except Exception:
                    logger.exception(
                        "Failed to stop cancelled world request %s", request_id
                    )
            err_str = f"The request has been cancelled: {request_id or 'unknown'}"
            logger.error(err_str)
            await self._report_error_event(model_uid, err_str)
            raise HTTPException(status_code=409, detail=err_str)
        except ValueError as e:
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            raise HTTPException(status_code=400, detail=str(e))
        except RequestIdConflictError as e:
            raise InferenceRequestRejected(
                409, e.client_message, reason="request_id_conflict"
            ) from e
        except Exception as e:
            e = await self._get_model_last_error(model_ref.uid, e)
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            self.handle_request_limit_error(e)
            raise HTTPException(status_code=500, detail=str(e))

    @staticmethod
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

    async def create_chat_completion(self, request: Request) -> Response:
        """
        Create a chat completion.

        Returns a chat completion for the supplied messages.
        """
        async with AsyncExitStack() as reservations:
            return await self._create_chat_completion(request, reservations)

    async def _create_chat_completion(
        self,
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
            self._check_model_access(request, body.model, "LLM")
            provider = (await self._gateway_targets(body.model)).get(body.model)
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
        kwargs.update(self.extract_guided_params(raw_body=raw_body))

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
        self._set_trace_model(model_uid)
        self._set_trace_model_type("llm")
        if resolve_model is None and not external_uid:
            self._check_model_access(request, model_uid, "LLM")
        admission_response = await _run_inference_admission(request, model_uid)
        if admission_response is not None:
            return admission_response
        route = None
        route_trace = None
        if resolve_model is None and model_uid.startswith("routed:"):
            route = await routed_models.lookup(self, model_uid)
            if route is not None:
                route_trace = ChatRouteTrace(
                    route.uid, route.strategy, bool(body.stream)
                )
                request.state.chat_route_trace = route_trace
        if provider is not None or route is not None:
            if "stream" in gateway_payload:
                gateway_payload["stream"] = bool(body.stream)
        if provider is not None:
            if self._local_only(request):
                raise HTTPException(403, "This request requires a local model")
            self._apply_cache_salt(request, gateway_payload)
            return await self._proxy_gateway_chat(
                request, model_uid, gateway_payload, provider
            )
        # Resolve extension-provided isolation once for all candidates.
        self._apply_cache_salt(request, raw_body, kwargs, raw_kwargs, gateway_payload)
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
            remaining = deque(route.candidates(local_only=self._local_only(request)))
            if not remaining:
                raise HTTPException(403, "This request requires a local model")
            target = await self._next_routed_target(
                request, route, remaining, gateway_payload
            )
            if isinstance(target, Response):
                return target
            model_uid = target
        # Ordered fallback may still reach a provider that accepts logit_bias.
        # Keep the early rejection for direct local calls and local_first.
        if body.logit_bias is not None and (
            route is None or route.strategy != "fallback"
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

        supervisor_ref = await self._get_supervisor_ref()
        token_router_runtime = None
        if XINFERENCE_TOKEN_ROUTER_ENABLED and route is None:
            token_router_runtime = await supervisor_ref.resolve_token_router_runtime(
                model_uid
            )
        if token_router_runtime is not None:
            if (
                minimum_context_window is not None
                or expected_assistant_setup_id is not None
            ):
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
            from ..router.tokenizer import (
                TokenizationError,
                normalize_chat_template_kwargs,
            )

            try:
                template_kwargs = normalize_chat_template_kwargs(raw_body)
            except TokenizationError as exc:
                raise InferenceRequestRejected(
                    400, str(exc), reason="chat_template_kwargs"
                ) from exc
            if template_kwargs:
                raw_body["chat_template_kwargs"] = template_kwargs
            return await self._proxy_token_router_chat_completion(
                request, raw_body, token_router_runtime
            )

        from ..model.llm.xavier.cache_lifecycle import CACHE_SESSION_ARG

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
            task = asyncio.create_task(
                release_prefill(model_uid, prefix, reservation_id)
            )
            prefix = None
            _PREFILL_CLEANUPS.add(task)
            task.add_done_callback(_PREFILL_CLEANUPS.discard)

        constraints = routing_options(kwargs, n=body.n, messages=messages)
        placement = routing_key is not None or interactive or prefix is not None
        prefix_hint = prefix
        reservation_id = ""

        async def select_local(
            model_uid: str, allow_fallback: bool
        ) -> Optional[tuple[Any, bool, Optional[tuple[bool, dict]]]]:
            """Return None only when it is safe to try another target before dispatch."""
            nonlocal prefix, reservation_id, allow_reselect
            prefix = prefix_hint
            candidate = route_trace.attempts[-1] if route_trace else None
            check_capacity = (
                allow_fallback and route is not None and route.fallback_on_overload
            )
            routed_metadata = None
            routing_request: Dict[str, Any] = {
                "interactive": interactive,
                **constraints,
            }
            if inference_diagnostics.ENABLED:
                routing_request["diagnostic_id"] = (
                    inference_diagnostics.chat_inference_id(request_id)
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
                        self._get_supervisor_ref,
                        model_uid,
                        self._report_error_event,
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
                                await self._report_error_event(
                                    model_uid, str(exc.__cause__)
                                )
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
                        await self._report_error_event(model_uid, str(exc))
                        raise InferenceRequestRejected(
                            400, str(exc), reason="describe_model"
                        ) from exc
                    await reservations.aclose()
                    if candidate is not None:
                        candidate.result = "not_found"
                except Exception as exc:
                    logger.error(str(exc), exc_info=True)
                    await self._report_error_event(model_uid, str(exc))
                    raise HTTPException(
                        500, "Cannot read local model metadata"
                    ) from exc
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
                    model_uid, route is not None and bool(remaining)
                )
                if selected is not None:
                    # An unsupported option must never cause external dispatch.
                    if body.logit_bias is not None:
                        raise HTTPException(
                            501, "Local chat does not support logit_bias"
                        )
                    model, reserved, routed_metadata = selected
                    break
                assert route is not None
                target = await self._next_routed_target(
                    request, route, remaining, gateway_payload
                )
                if isinstance(target, Response):
                    return target
                model_uid = target
        else:
            model = await require_model(
                self._get_supervisor_ref,
                model_uid,
                self._report_error_event,
                **constraints,
            )
        if (
            minimum_context_window is not None
            or expected_assistant_setup_id is not None
        ):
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
        if cache_session is not None:
            tag = self._cache_session_tag(request, cache_session)
            try:
                await asyncio.wait_for(
                    supervisor_ref.update_cache_session(model_uid, tag.to_dict()),
                    timeout=1,
                )
            except Exception:
                logger.debug(
                    "Agent cache hint unavailable; continuing chat", exc_info=True
                )
            else:
                for config in (kwargs, raw_kwargs):
                    config[CACHE_SESSION_ARG] = tag
        model_call_kwargs: Dict[str, Any] = {
            "raw_params": raw_kwargs,
            "request_id": request_id,
        }
        reservation_options = (
            {"_chat_reservation_id": reservation_id} if reserved else {}
        )
        model_call_kwargs.update(reservation_options)
        if minimum_context_window is not None:
            model_call_kwargs["_minimum_context_window"] = minimum_context_window
        if expected_assistant_setup_id is not None:
            model_call_kwargs["_expected_assistant_setup_id"] = (
                expected_assistant_setup_id
            )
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
            await self._report_error_event(model_uid, str(ve))
            raise InferenceRequestRejected(
                400, str(ve), reason="describe_model"
            ) from ve
        except Exception as e:
            logger.error(e, exc_info=True)
            await self._report_error_event(model_uid, str(e))
            raise HTTPException(status_code=500, detail=str(e))

        _reject_duplex_only_completion(desc)
        from ..model.llm.reasoning_controls import (
            TEMPLATE_THINKING_BUDGET_FAMILIES,
            ReasoningEffortConfig,
            has_reasoning_controls,
            normalize_reasoning_controls,
        )
        from ..model.llm.utils import ChatModelMixin, supports_chat_tools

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
        RESTfulAPI._apply_multiple_choice_count(
            kwargs,
            getattr(body, "n", None),
            desc.get("model_engine"),
            is_vllm_backend,
            stream=bool(body.stream),
            tools=has_tools,
            supports_multiple_choices=desc.get("supports_multiple_choices"),
        )
        if not is_vllm_backend:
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
            from ..model.llm.tool_parsers.muse_tool_parser import (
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
            from ..model.llm.utils import MessageRoleOrderError, check_system_role_order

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
            item_type: self._count_multimodal_items(messages or [], item_type)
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
                operation_error = self._get_model_operation_error(raw_preflight)
                if operation_error is not None:
                    preflight = self._handle_structured_preflight_error(operation_error)
                else:
                    preflight = raw_preflight
                    if "_mm_shadow_handle" in preflight:
                        raw_kwargs["_mm_shadow_handle"] = preflight.pop(
                            "_mm_shadow_handle"
                        )
            except HTTPException:
                raise
            except Exception as exc:
                try:
                    self.handle_request_limit_error(exc, sanitize=True)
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
                    effective_max_tokens = min(
                        requested_max_tokens, effective_max_tokens
                    )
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

        from ..model.llm.tool_controls import is_forced_tool_choice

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
            or self._needs_vllm_forced_tool_preflight(desc, kwargs, is_vllm_backend)
            or (
                controls_requested
                and (kwargs.get("chat_template_kwargs") or {}).get("thinking_budget")
                is not None
            )
            or (
                self._is_vllm_reasoning_backend(desc, is_vllm_backend)
                and ChatModelMixin.get_json_schema_thinking_context(
                    kwargs, model_family
                )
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
                prepared = self._load_reasoning_preflight(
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
                self.handle_request_limit_error(exc, sanitize=True)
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
                await _cleanup_model_stream(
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
            abort_controller = _SSERequestAbortController(
                model, request_id, request, "chat"
            )
            if is_vllm_backend:
                abort_controller.bind_pending_stream(raw_kwargs)
            null_usage = nulls_choice_usage(raw_body)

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
                    return _model_stream_source(iterator)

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
                            await reselect(
                                redirect, stream_reservations, previous, emitted
                            )

                try:
                    observed_iterator = observe_stream(
                        read_with_reselect() if allow_reselect else await open_stream(),
                        get_stream_outcome_reporter(request),
                        failure_origin=FailureOrigin.MODEL_GENERATOR,
                    )
                    async for item in observed_iterator:
                        if prefix is not None:
                            finish_prefill()
                        yield null_choice_usage(item) if null_usage else item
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
                    ex = await self._get_model_last_error(model.uid, ex)
                    logger.exception("Chat completion stream got an error: %s", ex)
                    await self._report_error_event(model_uid, str(ex))
                    try:
                        self.handle_request_limit_error(ex, sanitize=True)
                    except HTTPException as safe_error:
                        detail = safe_error.detail
                    else:
                        detail = self._chat_completion_error_detail(ex)
                    # https://github.com/openai/openai-python/blob/e0aafc6c1a45334ac889fe3e54957d309c3af93f/src/openai/_streaming.py#L107
                    yield dict(data=json.dumps({"error": detail}))
                    return
                finally:
                    try:
                        await _cleanup_model_stream(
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
            _observe_sse_disconnect(response, abort_controller.handle_disconnect)
            stream_reservations = reservations.pop_all()
            return response
        else:

            async def run_chat():
                try:
                    while True:
                        try:
                            result = await model.chat(
                                messages, kwargs, **model_call_kwargs
                            )
                            reservations.pop_all()
                            return result
                        except PrefillRedirect as redirect:
                            await reselect(redirect, reservations)
                finally:
                    finish_prefill()

            try:
                if is_vllm_backend:
                    abort_controller = _SSERequestAbortController(
                        model, request_id, request, "chat", abort_timeout=5
                    )
                    return await _run_non_streaming_request(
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
                e = await self._get_model_last_error(model.uid, e)
                logger.error(e, exc_info=True)
                await self._report_error_event(model_uid, str(e))
                self.handle_request_limit_error(e, sanitize=True)
                raise HTTPException(
                    status_code=500, detail=self._chat_completion_error_detail(e)
                )

    @staticmethod
    def _apply_multiple_choice_count(
        kwargs: Dict[str, Any],
        n: Optional[int],
        model_engine: Optional[str],
        is_vllm_backend: bool,
        stream: bool = False,
        tools: bool = False,
        supports_multiple_choices: Optional[bool] = None,
    ) -> None:
        if n is None or n == 1:
            return
        if n < 1:
            raise InferenceRequestRejected(
                400, "n must be at least 1", reason="invalid_n"
            )
        if stream:
            raise InferenceRequestRejected(
                400, "n > 1 is not supported with streaming", reason="invalid_n"
            )
        if tools:
            raise InferenceRequestRejected(
                400, "n > 1 is not supported with tools", reason="invalid_n"
            )
        if is_vllm_backend and kwargs.get("temperature") == 0:
            raise InferenceRequestRejected(
                400, "vLLM requires temperature > 0 for n > 1", reason="invalid_n"
            )
        if supports_multiple_choices is None:
            # Homogeneous deployments and retained Supervisors have no snapshot.
            supports_multiple_choices = is_vllm_backend or model_engine in {
                "llama.cpp",
                "llama_cpp",
            }
        if not supports_multiple_choices:
            raise InferenceRequestRejected(
                400,
                "n > 1 is not supported by this model backend",
                reason="invalid_n",
            )
        kwargs["n"] = n

    async def recommend_model(self, request: Request) -> JSONResponse:
        from .._compat import ValidationError
        from ..core.model_recommendation import (
            ModelRecommendationRequest,
            RecommendationModelNotFound,
        )

        try:
            body = ModelRecommendationRequest.parse_obj(await _read_json(request))
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            result = await (await self._get_supervisor_ref()).recommend_model(
                body.dict(exclude_unset=True)
            )
            return JSONResponse(content=result)
        except RecommendationModelNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Model recommendation failed", exc_info=True)
            raise HTTPException(
                status_code=500, detail="Model recommendation failed"
            ) from exc

    async def query_engines_by_model_name(
        self, request: Request, model_name: str, model_type: Optional[str] = None
    ) -> JSONResponse:
        try:
            model_type = model_type or request.path_params.get("model_type", "LLM")
            enable_virtual_env = request.query_params.get("enable_virtual_env")
            if enable_virtual_env is not None:
                enable_virtual_env = enable_virtual_env.lower() in ("1", "true", "yes")
            content = await (
                await self._get_supervisor_ref()
            ).query_engines_by_model_name(
                model_name,
                model_type=model_type,
                enable_virtual_env=enable_virtual_env,
            )
            return JSONResponse(content=content)
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def register_model(self, model_type: str, request: Request) -> JSONResponse:
        try:
            # A malformed body is a ValueError (bad JSON or schema), so 400.
            payload = await _read_json(request)
            # Pydantic v1 would coerce a list of pairs into a dict and a number
            # into a string, so check both before parse_obj.
            if not isinstance(payload, dict) or not isinstance(
                payload.get("model"), str
            ):
                raise ValueError(
                    "Invalid input. The body must be a JSON object "
                    "with a string `model` field."
                )
            body = RegisterModelRequest.parse_obj(payload)
            await (await self._get_supervisor_ref()).register_model(
                model_type, body.model, body.persist, body.worker_ip
            )
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        return JSONResponse(content=None)

    async def unregister_model(self, model_type: str, model_name: str) -> JSONResponse:
        try:
            await (await self._get_supervisor_ref()).unregister_model(
                model_type, model_name
            )
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))
        return JSONResponse(content=None)

    async def update_model_type(self, request: Request) -> JSONResponse:
        return await self._update_model_catalog(request, single_model=False)

    async def update_model_spec(self, request: Request) -> JSONResponse:
        return await self._update_model_catalog(request, single_model=True)

    async def _update_model_catalog(
        self, request: Request, *, single_model: bool
    ) -> JSONResponse:
        from .._model_catalog import MODEL_KINDS, model_filename
        from ..core.exceptions import (
            ModelCatalogUnavailableError,
            ModelCatalogUpdateError,
        )

        try:
            schema = UpdateModelSpecRequest if single_model else UpdateModelRequest
            body = schema.parse_obj(await _read_json(request))
            model_type = body.model_type
            model_name = (
                body.model_name if isinstance(body, UpdateModelSpecRequest) else None
            )
            if model_type.lower() not in MODEL_KINDS:
                raise ValueError("Unsupported catalog type")
            if model_name is not None:
                model_filename(model_name)
        except (ValueError, TypeError):
            raise HTTPException(400, "Invalid request body") from None

        try:
            supervisor_ref = await self._get_supervisor_ref()
            options: Dict[str, Any] = {}
            if model_name is not None:
                options["model_name"] = model_name
            await supervisor_ref.update_model_type(model_type, **options)
        except ModelCatalogUnavailableError:
            raise HTTPException(
                503, "No workers available to update model catalog"
            ) from None
        except ModelCatalogUpdateError:
            raise HTTPException(502, "Failed to update model catalog") from None
        except Exception as e:
            logger.error("Model catalog supervisor unavailable (%s)", type(e).__name__)
            raise HTTPException(503, "Model catalog supervisor unavailable") from None

        response_data = {
            "data": {
                "model_type": model_type,
                "message": f"Successfully updated model type: {model_type}",
            }
        }

        if model_name is not None:
            response_data["data"].update(
                model_name=model_name,
                message=f"Successfully updated model: {model_name}",
            )

        return JSONResponse(content=response_data)

    async def list_model_registrations(
        self,
        model_type: str,
        detailed: bool = Query(False),
        is_builtin: Optional[bool] = None,
    ) -> JSONResponse:
        try:
            data = await list_model_registrations_compat(
                await self._get_supervisor_ref(),
                model_type,
                detailed=detailed,
                is_builtin=is_builtin,
            )
            # Remove duplicate model names.
            model_names = set()
            final_data = []
            for item in data:
                if item["model_name"] not in model_names:
                    model_names.add(item["model_name"])
                    final_data.append(item)
            return JSONResponse(content=final_data)
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_model_registrations(
        self, model_type: str, model_name: str
    ) -> JSONResponse:
        try:
            data = await (await self._get_supervisor_ref()).get_model_registration(
                model_type, model_name
            )
            return JSONResponse(content=data)
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def get_model_events(self, model_uid: str) -> JSONResponse:
        try:
            event_collector_ref = await self._get_event_collector_ref()
            events = await event_collector_ref.get_model_events(model_uid)
            return JSONResponse(content=events)
        except ValueError as re:
            logger.error(re, exc_info=True)
            raise HTTPException(status_code=400, detail=str(re))
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def abort_request(
        self, request: Request, model_uid: str, request_id: str
    ) -> JSONResponse:
        try:
            payload = await request.json()
        except (ValueError, RecursionError) as exc:
            # The body is optional; without one, block_duration keeps its default.
            # A body nested past the decoder's depth limit raises RecursionError.
            if (await request.body()).strip():
                raise HTTPException(
                    status_code=400, detail="Request body must be valid JSON"
                ) from exc
            payload = {}
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400, detail="Request body must be a JSON object"
            )
        block_duration = payload.get(
            "block_duration", XINFERENCE_DEFAULT_CANCEL_BLOCK_DURATION
        )
        # Checked before the abort is forwarded: the model compares it with 0
        # after cancelling the running task, so a non-number failed part-way.
        # A JSON true/false is a bool, which Python counts as an int.
        if isinstance(block_duration, bool) or not isinstance(
            block_duration, (int, float)
        ):
            raise HTTPException(
                status_code=400, detail="block_duration must be a number"
            )
        # A detached generation owns its local invocation until its own Stop, or
        # the engine, settles it. Probe ownership *before* forwarding the abort:
        # the engine abort cancels the worker-side RPC task, so a public abort of
        # a task-owned request id would drop the task's waiter and settle a
        # running text-to-image task as interrupted with no artifacts.
        aborting_task = getattr(request.state, "generation_abort", False)
        # Tests build RESTfulAPI instances with object.__new__, so neither `_app`
        # nor its state can be assumed to exist here.
        generations = getattr(
            getattr(getattr(self, "_app", None), "state", None),
            "generation_tasks",
            None,
        )
        owned = False
        if not aborting_task and generations is not None:
            # An in-memory lookup: no database connection, so an abort of an
            # LLM/audio/embedding request can neither wait on nor fail because of
            # the generation history store.
            owned = generations.owns_request(request_id, model_uid)
        if owned:
            raise HTTPException(
                status_code=409,
                detail=(
                    "The request belongs to a generation task; stop the task "
                    "instead of aborting its request id"
                ),
            )
        try:
            logger.info(
                "Abort request with model uid: %s, request id: %s, block duration: %s",
                model_uid,
                request_id,
                block_duration,
            )
            supervisor_ref = await self._get_supervisor_ref()
            res = await actor_call(
                supervisor_ref,
                "abort_request",
                model_uid,
                request_id,
                block_duration,
                _rpc_correlation_id=get_model_request_id(request),
                _rpc_operation_request_id=request_id,
            )
            # Other callers keep the existing API behavior.
            if (not aborting_task and not owned) or (
                aborting_task and res.get("msg") == "DONE"
            ):
                self._cancel_running_task(request_id, block_duration)
            return JSONResponse(content=res)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def list_vllm_supported_model_families(self) -> JSONResponse:
        try:
            from ..model.llm.vllm.core import (
                VLLM_SUPPORTED_CHAT_MODELS,
                VLLM_SUPPORTED_MODELS,
            )

            data = {
                "chat": VLLM_SUPPORTED_CHAT_MODELS,
                "generate": VLLM_SUPPORTED_MODELS,
            }
            return JSONResponse(content=data)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @staticmethod
    def extract_guided_params(raw_body: dict) -> dict:
        kwargs = {}
        raw_extra_body: dict = raw_body.get("extra_body")  # type: ignore
        if raw_body.get("guided_json") is not None:
            kwargs["guided_json"] = raw_body.get("guided_json")
        if raw_body.get("guided_regex") is not None:
            kwargs["guided_regex"] = raw_body.get("guided_regex")
        if raw_body.get("guided_choice") is not None:
            kwargs["guided_choice"] = raw_body.get("guided_choice")
        if raw_body.get("guided_grammar") is not None:
            kwargs["guided_grammar"] = raw_body.get("guided_grammar")
        if raw_body.get("guided_json_object") is not None:
            kwargs["guided_json_object"] = raw_body.get("guided_json_object")
        if raw_body.get("guided_decoding_backend") is not None:
            kwargs["guided_decoding_backend"] = raw_body.get("guided_decoding_backend")
        if raw_body.get("guided_whitespace_pattern") is not None:
            kwargs["guided_whitespace_pattern"] = raw_body.get(
                "guided_whitespace_pattern"
            )
        # Parse OpenAI extra_body
        if raw_extra_body is not None and not isinstance(raw_extra_body, dict):
            raise InferenceRequestRejected(
                400, "extra_body must be an object", reason="extra_body"
            )
        if raw_extra_body is not None:
            if raw_extra_body.get("guided_json") is not None:
                kwargs["guided_json"] = raw_extra_body.get("guided_json")
            if raw_extra_body.get("guided_regex") is not None:
                kwargs["guided_regex"] = raw_extra_body.get("guided_regex")
            if raw_extra_body.get("guided_choice") is not None:
                kwargs["guided_choice"] = raw_extra_body.get("guided_choice")
            if raw_extra_body.get("guided_grammar") is not None:
                kwargs["guided_grammar"] = raw_extra_body.get("guided_grammar")
            if raw_extra_body.get("guided_json_object") is not None:
                kwargs["guided_json_object"] = raw_extra_body.get("guided_json_object")
            if raw_extra_body.get("guided_decoding_backend") is not None:
                kwargs["guided_decoding_backend"] = raw_extra_body.get(
                    "guided_decoding_backend"
                )
            if raw_extra_body.get("guided_whitespace_pattern") is not None:
                kwargs["guided_whitespace_pattern"] = raw_extra_body.get(
                    "guided_whitespace_pattern"
                )
            if raw_extra_body.get("platform") is not None:
                kwargs["platform"] = raw_extra_body.get("platform")
            if raw_extra_body.get("format") is not None:
                kwargs["format"] = raw_extra_body.get("format")

        return kwargs

    def _convert_openai_to_anthropic(self, openai_response: dict, model: str) -> dict:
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

    async def sdapi_upscalers(self, request: Request) -> Response:
        try:
            from ..model.image.upscaler.core import SCALER_INFO

            upscalers = [
                {
                    "name": upscaler.value,
                    "model_name": info.get("model_name", None),
                    "model_path": None,
                    "model_url": None,
                    "scale": info["scale"],
                }
                for upscaler, info in SCALER_INFO.items()
            ]
            from ..model.image.upscaler.latent import latent_upscale_modes

            upscalers.extend(
                {
                    "name": name,
                    "model_name": None,
                    "model_path": None,
                    "model_url": None,
                    "scale": 1,
                }
                for name in [*latent_upscale_modes, "Lanczos", "Nearest"]
            )
            # follow behavior of SD webui
            upscalers.insert(
                0,
                {
                    "name": "None",
                    "model_name": None,
                    "model_path": None,
                    "model_url": None,
                    "scale": 4,
                },
            )
            return JSONResponse(content=upscalers)
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_progress(self, request: Request) -> Response:
        body = await self._parse_sdapi_request(SDAPIProgress, request, query=True)
        request_id = body.request_id

        try:
            result = {
                "progress": float(
                    await actor_call(
                        await self._get_supervisor_ref(),
                        "get_progress",
                        request_id,
                        _rpc_correlation_id=get_model_request_id(request),
                        _rpc_operation_request_id=request_id,
                    )
                )
            }
            return JSONResponse(content=result)
        except KeyError as e:
            raise HTTPException(
                status_code=404, detail=f"Request operation {request_id} not found"
            ) from e
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_controlnet_model_list(self, request: Request) -> Response:
        try:
            supervisor_ref = await self._get_supervisor_ref()
            sd_models = await self._get_sd_models(supervisor_ref, request)

            if not sd_models:
                raise ValueError("No running sd models")

            correlation_id = get_model_request_id(request)
            model_list = []
            for model_uid in sd_models:
                model = correlate_model_ref(
                    await actor_call(
                        supervisor_ref,
                        "get_model",
                        model_uid,
                        _rpc_correlation_id=correlation_id,
                    ),
                    correlation_id,
                )
                result = json.loads(await model.controlnet_model_list())
                model_list.extend(result["model_list"])
            return Response(
                content=json.dumps({"model_list": model_list}),
                media_type="application/json",
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def _get_sd_models(self, supervisor_ref, request):
        models = await supervisor_ref.list_models()
        sd_models = []
        for name, info in models.items():
            if info.get("model_type") != "image":
                continue
            if not info.get("controlnet") and info.get("model_base") not in (
                "SD 1.5",
                "SD 2.0",
                "SD 2.1",
                "SDXL",
            ):
                continue
            try:
                self._check_model_access(request, name, "image")
            except HTTPException as exc:
                if exc.status_code == 403:
                    continue
                raise
            sd_models.append(name)
        return sd_models

    async def sdapi_controlnet_module_list(self, request: Request) -> Response:
        try:
            supervisor_ref = await self._get_supervisor_ref()
            sd_models = await self._get_sd_models(supervisor_ref, request)

            if not sd_models:
                raise ValueError("No running sd models")

            # random pick one model to process detect
            correlation_id = get_model_request_id(request)
            model = correlate_model_ref(
                await actor_call(
                    supervisor_ref,
                    "get_model",
                    sd_models[0],
                    _rpc_correlation_id=correlation_id,
                ),
                correlation_id,
            )
            result = await model.controlnet_module_list()
            return Response(content=result, media_type="application/json")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_controlnet_control_types(self, request: Request) -> Response:
        try:
            supervisor_ref = await self._get_supervisor_ref()
            sd_models = await self._get_sd_models(supervisor_ref, request)

            if not sd_models:
                raise ValueError("No running sd models")

            # random pick one model to process detect
            correlation_id = get_model_request_id(request)
            model = correlate_model_ref(
                await actor_call(
                    supervisor_ref,
                    "get_model",
                    sd_models[0],
                    _rpc_correlation_id=correlation_id,
                ),
                correlation_id,
            )
            result = await model.controlnet_control_types()
            return Response(content=result, media_type="application/json")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_controlnet_detect(self, request: Request) -> Response:
        body = await self._parse_sdapi_request(SDAPIControlNetDetect, request)
        if body.controlnet_images and not body.controlnet_input_images:
            body.controlnet_input_images = body.controlnet_images

        try:
            supervisor_ref = await self._get_supervisor_ref()

            sd_models = await self._get_sd_models(supervisor_ref, request)

            if not sd_models:
                raise ValueError("No running sd models")

            # random pick one model to process detect
            correlation_id = get_model_request_id(request)
            model = correlate_model_ref(
                await actor_call(
                    supervisor_ref,
                    "get_model",
                    sd_models[0],
                    _rpc_correlation_id=correlation_id,
                ),
                correlation_id,
            )

            kwargs = dict(body)
            kwargs.pop("controlnet_images", None)
            result = await model.controlnet_detect(**kwargs)
            return Response(content=result, media_type="application/json")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.error(e, exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def sdapi_loras(self, request: Request) -> Response:
        specs = await (await self._get_supervisor_ref()).list_model_registrations(
            "image", detailed=True
        )
        loras = {}
        for spec in specs:
            if spec.get("model_family") != "lora":
                continue
            name = spec["model_name"]
            loras[name] = {
                "name": name,
                "alias": (spec.get("metadata") or {}).get("ss_output_name", name),
                "path": None,
                "metadata": spec.get("metadata") or {},
            }
        return JSONResponse(content=list(loras.values()))

    async def sdapi_interrupt(self, request: Request) -> Response:
        body = await self._parse_sdapi_request(SDAPIInterrupt, request)
        self._check_model_access(request, body.model, "image")
        model = await require_model(
            self._get_supervisor_ref, body.model, self._report_error_event
        )
        result = await actor_call(
            model,
            "abort_request",
            body.request_id,
            _rpc_correlation_id=get_model_request_id(request),
            _rpc_operation_request_id=body.request_id,
        )
        return JSONResponse(content={"status": result})


def run(
    supervisor_address: str,
    host: str,
    port: int,
    logging_conf: Optional[dict] = None,
    api_role: str = "supervisor",
):
    from ..deploy.utils import (
        update_all_formatter_addresses,
        update_logging_config_addresses,
    )

    update_all_formatter_addresses(api_role, supervisor_address)
    update_logging_config_addresses(logging_conf, api_role, supervisor_address)
    logger.info("Starting Xinference at endpoint: http://%s:%s", host, port)
    try:
        api = RESTfulAPI(
            supervisor_address=supervisor_address,
            host=host,
            port=port,
        )
        api.serve(logging_conf=logging_conf)
    except SystemExit:
        logger.warning("Failed to create socket with port %d", port)
        # compare the reference to differentiate between the cases where the user specify the
        # default port and the user does not specify the port.
        if port is XINFERENCE_DEFAULT_ENDPOINT_PORT:
            port = get_next_port()
            logger.info(f"Found available port: {port}")
            logger.info("Starting Xinference at endpoint: http://%s:%s", host, port)
            api = RESTfulAPI(
                supervisor_address=supervisor_address,
                host=host,
                port=port,
            )
            api.serve(logging_conf=logging_conf)
        else:
            raise


def run_in_subprocess(
    supervisor_address: str,
    host: str,
    port: int,
    logging_conf: Optional[dict] = None,
    environment: Optional[Dict[str, str]] = None,
    api_role: str = "supervisor",
) -> multiprocessing.Process:
    p = multiprocessing.Process(
        target=_run_with_environment,
        args=(supervisor_address, host, port, logging_conf, environment, api_role),
    )
    p.daemon = True
    p.start()
    return p


def _run_with_environment(
    supervisor_address: str,
    host: str,
    port: int,
    logging_conf: Optional[dict],
    environment: Optional[Dict[str, str]],
    api_role: str = "supervisor",
):
    if environment:
        os.environ.update(environment)
    run(supervisor_address, host, port, logging_conf, api_role=api_role)
