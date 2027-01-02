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

"""Stable Diffusion WebUI compatible endpoints."""

import asyncio
import json
import logging

from fastapi import HTTPException, Request, Response

from ...core.exceptions import (
    InvalidModelRequestError,
    ModelNotReadyError,
    RequestIdConflictError,
)
from ...core.rpc_context import actor_call, correlate_model_ref
from ..dependencies import APIHost, get_model
from ..model_request_logging import InferenceRequestRejected, get_model_request_id
from ..responses import JSONResponse
from ..schemas import (
    SDAPIControlNetDetect,
    SDAPIImg2imgRequst,
    SDAPIInterrupt,
    SDAPIOptionsRequest,
    SDAPIProgress,
    SDAPITxt2imgRequst,
)
from .common import _parse_kwargs, _read_json

logger = logging.getLogger("xinference.api.restful_api")


async def _parse_sdapi_request(schema, request, query=False):
    try:
        return schema.parse_obj(
            request.query_params if query else await _read_json(request)
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def sdapi_options(api: APIHost, request: Request) -> Response:
    body = await api._parse_sdapi_request(SDAPIOptionsRequest, request)
    model_uid = body.sd_model_checkpoint
    if model_uid:
        api._check_model_access(request, model_uid, "image")
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")

    try:
        if not model_uid:
            raise ValueError("Unknown model")
        await actor_call(
            await api._get_supervisor_ref(),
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
        await api._report_error_event(model_uid, str(ve))
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(e, exc_info=True)
        await api._report_error_event(model_uid, str(e))
        raise HTTPException(status_code=500, detail=str(e))


async def sdapi_sd_models(api: APIHost, request: Request) -> Response:
    try:
        models = await (await api._get_supervisor_ref()).list_models()
        sd_models = []
        for model_name, info in models.items():
            if info["model_type"] != "image":
                continue
            try:
                api._check_model_access(request, model_name, "image")
            except HTTPException as exc:
                if exc.status_code == 403:
                    continue
                raise
            sd_models.append({"model_name": model_name, "config": None})
        return JSONResponse(content=sd_models)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def sdapi_samplers(api: APIHost, request: Request) -> Response:
    try:
        from ...model.image.stable_diffusion.core import SAMPLING_METHODS

        samplers = [
            {"name": sample_method, "alias": [], "options": {}}
            for sample_method in SAMPLING_METHODS
        ]
        return JSONResponse(content=samplers)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def sdapi_txt2img(api: APIHost, request: Request) -> Response:
    body = await api._parse_sdapi_request(SDAPITxt2imgRequst, request)
    extra_kwargs = _parse_kwargs(body.kwargs or None)
    model_uid = body.model or body.override_settings.get("sd_model_checkpoint")
    api._check_model_access(request, model_uid, "image")
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")

    model = await get_model(api, model_uid)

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
    except InvalidModelRequestError as e:
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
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


async def sdapi_img2img(api: APIHost, request: Request) -> Response:
    body = await api._parse_sdapi_request(SDAPIImg2imgRequst, request)
    extra_kwargs = _parse_kwargs(body.kwargs or None)
    model_uid = body.model or body.override_settings.get("sd_model_checkpoint")
    api._check_model_access(request, model_uid, "image")
    api._set_trace_model(model_uid)
    api._set_trace_model_type("image")

    model = await get_model(api, model_uid)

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
    except InvalidModelRequestError as e:
        raise HTTPException(status_code=400, detail=e.client_message) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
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


async def sdapi_upscalers(api: APIHost, request: Request) -> Response:
    try:
        from ...model.image.upscaler.core import SCALER_INFO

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
        from ...model.image.upscaler.latent import latent_upscale_modes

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


async def sdapi_progress(api: APIHost, request: Request) -> Response:
    body = await api._parse_sdapi_request(SDAPIProgress, request, query=True)
    request_id = body.request_id

    try:
        result = {
            "progress": float(
                await actor_call(
                    await api._get_supervisor_ref(),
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


async def sdapi_controlnet_model_list(api: APIHost, request: Request) -> Response:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        sd_models = await _get_sd_models(api, supervisor_ref, request)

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


async def _get_sd_models(api: APIHost, supervisor_ref, request):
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
            api._check_model_access(request, name, "image")
        except HTTPException as exc:
            if exc.status_code == 403:
                continue
            raise
        sd_models.append(name)
    return sd_models


async def sdapi_controlnet_module_list(api: APIHost, request: Request) -> Response:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        sd_models = await _get_sd_models(api, supervisor_ref, request)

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


async def sdapi_controlnet_control_types(api: APIHost, request: Request) -> Response:
    try:
        supervisor_ref = await api._get_supervisor_ref()
        sd_models = await _get_sd_models(api, supervisor_ref, request)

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


async def sdapi_controlnet_detect(api: APIHost, request: Request) -> Response:
    body = await api._parse_sdapi_request(SDAPIControlNetDetect, request)
    if body.controlnet_images and not body.controlnet_input_images:
        body.controlnet_input_images = body.controlnet_images

    try:
        supervisor_ref = await api._get_supervisor_ref()

        sd_models = await _get_sd_models(api, supervisor_ref, request)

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


async def sdapi_loras(api: APIHost, request: Request) -> Response:
    specs = await (await api._get_supervisor_ref()).list_model_registrations(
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


async def sdapi_interrupt(api: APIHost, request: Request) -> Response:
    body = await api._parse_sdapi_request(SDAPIInterrupt, request)
    api._check_model_access(request, body.model, "image")
    model = await get_model(api, body.model)
    result = await actor_call(
        model,
        "abort_request",
        body.request_id,
        _rpc_correlation_id=get_model_request_id(request),
        _rpc_operation_request_id=body.request_id,
    )
    return JSONResponse(content={"status": result})
