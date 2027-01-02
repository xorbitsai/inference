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

"""SystemOne and flexible inference requests."""

import json
import logging
import uuid
from typing import Any, Dict

from fastapi import HTTPException, Request, Response

from ...core.exceptions import (
    InvalidModelRequestError,
    ModelNotReadyError,
    RequestIdConflictError,
)
from ..dependencies import APIHost, get_model
from ..streaming import _run_non_streaming_request
from .common import _sanitize_public_kwargs
from .llm import _read_llm_request_body

logger = logging.getLogger("xinference.api.restful_api")


async def create_systemone(api: APIHost, request: Request) -> Response:
    from ..schemas.decisions import SystemOneRequest

    payload = await _read_llm_request_body(request)
    model_uid = payload.get("model")
    if not isinstance(model_uid, str) or not model_uid.strip():
        raise HTTPException(status_code=400, detail="model must be a non-empty string")
    api._set_trace_model(model_uid)
    description = await api.describe_model(model_uid)
    model_type = json.loads(description.body).get("model_type")
    if isinstance(model_type, str) and model_type.lower() == "llm":
        return await _create_llm_systemone(api, request, model_uid, payload)

    try:
        body = SystemOneRequest.parse_obj(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    api._set_trace_model_type("decision")
    api._check_model_access(request, body.model, "decision")
    model = await get_model(api, body.model)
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
        api.handle_request_limit_error(exc)
        logger.warning(
            "Decision inference failed for %s (%s)",
            body.model,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500, detail="Decision inference failed."
        ) from exc


async def _create_llm_systemone(
    api: APIHost, request: Request, model_uid: str, payload: Dict[str, Any]
) -> Response:
    from ...model.llm.decision import DecisionRequest, DecisionScoringError

    api._set_trace_model_type("LLM")
    api._check_model_access(request, model_uid, "LLM")
    try:
        api._apply_cache_salt(request, payload)
        body = DecisionRequest.model_validate(payload)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = await get_model(api, model_uid)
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
        api.handle_request_limit_error(exc, sanitize=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        api.handle_request_limit_error(exc, sanitize=True)
        await api._report_error_event(model_uid, str(exc))
        raise


async def create_flexible_infer(api: APIHost, request: Request) -> Response:
    payload = await _read_llm_request_body(request)

    model_uid: Any = payload.get("model")
    api._set_trace_model(model_uid)
    api._set_trace_model_type("flexible")
    api._check_model_access(request, model_uid, None)
    # Launchers such as YOLO take keyword arguments only, so "args" may be
    # omitted or null.
    args = payload.get("args")
    if args is None:
        args = []

    exclude = {"model", "args"}
    kwargs = _sanitize_public_kwargs(
        {key: value for key, value in payload.items() if key not in exclude}
    )

    model = await get_model(api, model_uid)

    try:
        result = await model.infer(*args, **kwargs)
        return Response(result, media_type="application/json")
    except Exception as e:
        e = await api._get_model_last_error(model.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))
