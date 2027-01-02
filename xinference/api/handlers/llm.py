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

"""Shared validation, admission and generation parameters for LLM requests."""

import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

import xoscar as xo
from fastapi import HTTPException, Request, Response

from ..._compat import ValidationError
from ...core.exceptions import InvalidModelRequestError
from ..dependencies import _request_credential
from ..model_request_logging import (
    InferenceRequestRejected,
    note_inference_request_identity,
    schema_error_fields,
)
from ..streaming import _wait_for_disconnect

logger = logging.getLogger("xinference.api.restful_api")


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


def _cache_session_tag(request: Request, value: Any, *, control: bool = False):
    from ...model.llm.xavier.cache_lifecycle import (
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


def _is_vllm_reasoning_backend(desc: Dict[str, Any], is_vllm_backend: bool) -> bool:
    # The P/D router reports vLLM compatibility for non-vLLM engines too.
    return is_vllm_backend and (desc.get("model_engine") or "vllm").lower() == "vllm"


def _needs_vllm_forced_tool_preflight(
    desc: Dict[str, Any], kwargs: Dict[str, Any], is_vllm_backend: bool
) -> bool:
    """Whether vLLM will use constrained decoding for this tool choice."""
    from ...model.llm.tool_controls import is_vllm_forced_tool_choice

    return _is_vllm_reasoning_backend(
        desc, is_vllm_backend
    ) and is_vllm_forced_tool_choice(kwargs, desc.get("model_family"))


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
        raise InferenceRequestRejected(400, "n must be at least 1", reason="invalid_n")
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
        kwargs["guided_whitespace_pattern"] = raw_body.get("guided_whitespace_pattern")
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
