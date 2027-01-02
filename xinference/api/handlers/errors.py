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

"""Error translation for inference requests and model preflight checks."""

import logging
import math
import re
from typing import Any, Dict, Optional

from fastapi import HTTPException

from ...core.exceptions import InvalidModelRequestError, RequestQueueFullError
from ..model_request_logging import InferenceRequestRejected

logger = logging.getLogger("xinference.api.restful_api")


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


def _is_context_length_error(e: Exception) -> bool:
    from ...model.llm.context_length import (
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


def _get_model_operation_error(
    payload: Any,
) -> Optional[Dict[str, Any]]:
    from ...model.llm.context_length import (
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


def _compat_multimodal_preflight() -> Dict[str, Any]:
    return {
        "mode": "compat_fallback",
        "limits": {"image": 2, "video": 2, "audio": 2},
        "input_tokens": None,
        "max_model_len": None,
        "effective_max_tokens": None,
    }


def _handle_structured_preflight_error(
    error: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    from ...model.llm.context_length import (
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
    if not isinstance(engine_error_type, str) or not _ENGINE_ERROR_TYPE_RE.fullmatch(
        engine_error_type
    ):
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
        return _compat_multimodal_preflight()
    if kind == "preflight_unavailable":
        raise HTTPException(
            status_code=503,
            detail="Multimodal request preflight is temporarily unavailable.",
        )
    raise HTTPException(
        status_code=500,
        detail="Multimodal request preflight failed.",
    )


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


def handle_request_limit_error(e: Exception, *, sanitize: bool = False):
    from ...model.llm.context_length import (
        CONTEXT_LENGTH_EXCEEDED_DETAIL,
        ContextLengthExceeded,
    )
    from ...request_priority import PRIORITY_ERROR_MESSAGES

    request_error = _model_request_error_detail(e)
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
                raise InferenceRequestRejected(400, detail, reason="invalid_priority")
    context_error = isinstance(e, ContextLengthExceeded)
    if sanitize and _is_context_length_error(e):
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


def _chat_completion_error_detail(exc: Optional[Exception] = None) -> str:
    """Return a client-safe error while preserving the original in logs/events."""
    from ...model.llm.tool_controls import StrictToolArgumentsError

    if isinstance(exc, StrictToolArgumentsError):
        return exc.client_message
    return "The chat completion request failed. Check the server logs for details."
