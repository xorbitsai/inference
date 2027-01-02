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

"""OpenAI text completion requests."""

import asyncio
import json
import logging
import uuid
from typing import Any, Dict

from fastapi import HTTPException, Request, Response
from sse_starlette.sse import EventSourceResponse

from ...constants import XINFERENCE_SSE_PING_ATTEMPTS_SECONDS
from ...core.exceptions import RequestIdConflictError
from ...core.replica_capabilities import routing_options
from ...types import max_tokens_field
from .. import streaming
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected
from ..openai_stream_usage import null_choice_usage, nulls_choice_usage
from ..schemas import CreateCompletionRequest
from ..streaming_outcome import (
    FailureOrigin,
    get_stream_outcome_reporter,
    observe_stream,
    report_client_disconnect,
    report_stream_failure,
)
from .llm import (
    _apply_multiple_choice_count,
    _parse_llm_request,
    _read_llm_request_body,
    _reject_duplex_only_completion,
    _reject_unknown_lora,
    _run_inference_admission,
    _supports_execution_handle,
)

logger = logging.getLogger("xinference.api.restful_api")


async def create_completion(api: APIHost, request: Request) -> Response:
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
    kwargs.update(api.extract_guided_params(raw_body=raw_body))

    # TODO: Decide if this default value override is necessary #1061
    if body.max_tokens is None:
        kwargs["max_tokens"] = max_tokens_field.default

    if body.logit_bias is not None:
        raise HTTPException(status_code=501, detail="Not implemented")

    model_uid = body.model
    api._set_trace_model(model_uid)
    api._set_trace_model_type("llm")
    api._check_model_access(request, model_uid, "LLM")

    api._apply_cache_salt(request, raw_body, kwargs, raw_kwargs)
    admission_response = await _run_inference_admission(request, model_uid)
    if admission_response is not None:
        return admission_response
    model = await get_model(api, model_uid, options=routing_options(kwargs, n=body.n))
    is_vllm_backend = await model.is_vllm_backend()
    model_desc = await (await api._get_supervisor_ref()).describe_model(
        model_uid, selected_replica_uid=model.uid.decode()
    )
    _reject_duplex_only_completion(model_desc)
    _apply_multiple_choice_count(
        kwargs,
        getattr(body, "n", None),
        model_desc.get("model_engine"),
        is_vllm_backend,
        stream=bool(body.stream),
        supports_multiple_choices=model_desc.get("supports_multiple_choices"),
    )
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
        abort_controller = streaming._SSERequestAbortController(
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
                    api.handle_request_limit_error(re)
                    raise
                abort_controller.bind_model_iterator(iterator)
                observed_iterator = observe_stream(
                    streaming._model_stream_source(iterator),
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
                model_error = await api._get_model_last_error(model.uid, ex)
                logger.exception("Completion stream got an error: %s", model_error)
                await api._report_error_event(model_uid, str(model_error))
                # https://github.com/openai/openai-python/blob/e0aafc6c1a45334ac889fe3e54957d309c3af93f/src/openai/_streaming.py#L107
                detail = api._model_request_error_detail(model_error) or str(
                    model_error
                )
                yield dict(data=json.dumps({"error": detail}))
                return
            finally:
                await streaming._cleanup_model_stream(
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
        streaming._observe_sse_disconnect(response, abort_controller.handle_disconnect)
        return response
    else:
        try:
            if is_vllm_backend:
                return await streaming._run_non_streaming_request(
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
            model_error = await api._get_model_last_error(model.uid, e)
            logger.error(model_error, exc_info=True)
            await api._report_error_event(model_uid, str(model_error))
            api.handle_request_limit_error(model_error)
            raise HTTPException(status_code=500, detail=str(model_error))
