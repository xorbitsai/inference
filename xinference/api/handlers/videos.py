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

"""Video generation requests."""

import asyncio
import logging
from typing import List, Optional, Union

from fastapi import File, Form, HTTPException, Request, Response, UploadFile

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected
from ..schemas import TextToVideoRequest
from .common import _check_media_count, _open_upload_image, _parse_kwargs

logger = logging.getLogger("xinference.api.restful_api")


async def create_videos(api: APIHost, request: Request) -> Response:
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("video")
    api._check_model_access(request, model_uid, "video")
    kwargs = _parse_kwargs(body.kwargs or None)
    model = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = kwargs.get("request_id")
        api._add_running_task(request_id)
        video_list = await model.text_to_video(
            prompt=body.prompt,
            n=body.n,
            **kwargs,
        )
        return Response(content=video_list, media_type="application/json")
    except asyncio.CancelledError:
        err_str = f"The request has been cancelled: {request_id or 'unknown'}"
        logger.error(err_str)
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
        logger.warning("Invalid video request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except RequestIdConflictError as e:
        raise InferenceRequestRejected(
            409, e.client_message, reason="request_id_conflict"
        ) from e
    except Exception as e:
        e = await api._get_model_last_error(model.uid, e)
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        api.handle_request_limit_error(e)
        raise HTTPException(status_code=500, detail=str(e))


async def create_videos_from_images(
    api: APIHost,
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("video")
    api._check_model_access(request, model_uid, "video")
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        if video is not None:
            parsed_kwargs["video"] = await video.read()
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
        logger.warning("Invalid video request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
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


async def create_videos_from_first_last_frame(
    api: APIHost,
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("video")
    api._check_model_access(request, model_uid, "video")
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
        logger.warning("Invalid video request for model %s: %s", model_uid, e)
        raise HTTPException(status_code=400, detail=e.client_message) from e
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
