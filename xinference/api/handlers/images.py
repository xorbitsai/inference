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

"""Image generation, variation, inpainting and edits."""

import asyncio
import json
import logging
from typing import Any, List, Optional, Union

from fastapi import File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image
from sse_starlette.sse import EventSourceResponse

from ...core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected
from ..schemas import TextToImageRequest
from ..streaming_outcome import FailureOrigin, report_stream_failure
from .common import (
    _check_animated_image_support,
    _check_image_response_format,
    _check_media_count,
    _decode_upload_image,
    _open_upload_image,
    _parse_kwargs,
)

logger = logging.getLogger("xinference.api.restful_api")


def _has_transparency(image: Image.Image) -> bool:
    has_transparency = getattr(image, "has_transparency_data", None)
    if has_transparency is not None:
        return has_transparency
    # Before Pillow 10.1, check the palette too. Its alpha can be the only
    # transparency data on a P image.
    return (
        "A" in image.getbands()
        or "transparency" in image.info
        or (
            image.mode == "P"
            and image.palette is not None
            and image.palette.mode.endswith("A")
        )
    )


async def create_images(api: APIHost, request: Request) -> Response:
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")
    api._check_model_access(request, model_uid, "image")
    _check_image_response_format(body.response_format)
    kwargs = _parse_kwargs(body.kwargs or None)
    model = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = kwargs.get("request_id")
        api._add_running_task(request_id)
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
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


async def create_variations(
    api: APIHost,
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")
    api._check_model_access(request, model_uid, "image")
    _check_image_response_format(response_format)
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)

        uploads = [_decode_upload_image(img.file, "image") for img in image]
        if any(animated for _, animated in uploads):
            description = await (await api._get_supervisor_ref()).describe_model(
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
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


async def create_inpainting(
    api: APIHost,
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")
    api._check_model_access(request, model_uid, "image")
    _check_image_response_format(response_format)
    parsed_kwargs = _parse_kwargs(kwargs)
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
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


async def create_image_edits(
    api: APIHost,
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
            models = await (await api._get_supervisor_ref()).list_models()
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
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")
    api._check_model_access(request, model_uid, "image")
    model_ref = await get_model(api, model_uid)

    request_id = None
    try:
        request_id = parsed_kwargs.get("request_id")
        api._add_running_task(request_id)

        description = await (await api._get_supervisor_ref()).describe_model(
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
                _stream_image_edit(
                    api,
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
        await api._report_error_event(model_uid, err_str)
        raise HTTPException(status_code=409, detail=err_str)
    except InvalidModelRequestError as e:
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


async def _stream_image_edit(
    api: APIHost,
    request: Request,
    model_ref,
    primary_image: Image.Image,
    reference_images: list,
    mask_image: Optional[Image.Image],
    model_params: dict,
):
    """Stream image editing progress and results."""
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
