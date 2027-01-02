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

"""World generation requests."""

import asyncio
import json
import logging
import uuid

from fastapi import HTTPException, Request, Response

from ...core.exceptions import RequestIdConflictError
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected
from ..schemas import WorldGenerationRequest

logger = logging.getLogger("xinference.api.restful_api")


# One base64-encoded 512 MiB media reference plus bounded JSON/config overhead.
_MAX_WORLD_REQUEST_BYTES = ((512 * 1024 * 1024 + 2) // 3) * 4 + 1024 * 1024


async def create_world(api: APIHost, request: Request) -> Response:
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("world")
    api._check_model_access(request, model_uid, "world")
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

    model_ref = await get_model(api, model_uid)
    generation_config = dict(body.generation_config)
    model_kwargs = dict(body.extra_body)
    kwargs_request_id = model_kwargs.pop("request_id", None)
    config_request_id = generation_config.pop("request_id", None)
    request_id = kwargs_request_id or config_request_id or uuid.uuid4().hex
    try:
        api._add_running_task(request_id)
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except ValueError as e:
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except RequestIdConflictError as e:
        raise InferenceRequestRejected(
            409, e.client_message, reason="request_id_conflict"
        ) from e
    except Exception as e:
        e = await api._get_model_last_error(model_ref.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))
