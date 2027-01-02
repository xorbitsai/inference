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

"""Built-in model metadata, engine selection and registration."""

import logging
from typing import Any, Dict, Optional

from fastapi import HTTPException, Query, Request

from ..._compat import ValidationError
from ...core.utils import list_model_registrations_compat
from ..dependencies import APIHost
from ..responses import JSONResponse
from ..schemas import (
    AutoConfigLLMRequest,
    RegisterModelRequest,
    UpdateModelRequest,
    UpdateModelSpecRequest,
)
from .common import _read_json

logger = logging.getLogger("xinference.api.restful_api")


async def _get_builtin_prompts(api: APIHost) -> JSONResponse:
    """
    For internal usage
    """
    try:
        data = await (await api._get_supervisor_ref()).get_builtin_prompts()
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def _get_builtin_families(api: APIHost) -> JSONResponse:
    """
    For internal usage
    """
    try:
        data = await (await api._get_supervisor_ref()).get_builtin_families()
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def build_llm_registration_from_config(
    api: APIHost, request: Request
) -> JSONResponse:
    try:
        body = AutoConfigLLMRequest.parse_obj(await _read_json(request))
        from ...model.llm.config_parser import build_llm_registration_from_local_config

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


async def get_model_versions(
    api: APIHost, model_type: str, model_name: str
) -> JSONResponse:
    try:
        content = await (await api._get_supervisor_ref()).get_model_versions(
            model_type, model_name
        )
        return JSONResponse(content=content)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def recommend_model(api: APIHost, request: Request) -> JSONResponse:
    from ...core.model_recommendation import (
        ModelRecommendationRequest,
        RecommendationModelNotFound,
    )

    try:
        body = ModelRecommendationRequest.parse_obj(await _read_json(request))
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        result = await (await api._get_supervisor_ref()).recommend_model(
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
    api: APIHost,
    request: Request,
    model_name: str,
    model_type: Optional[str] = None,
) -> JSONResponse:
    try:
        model_type = model_type or request.path_params.get("model_type", "LLM")
        enable_virtual_env = request.query_params.get("enable_virtual_env")
        if enable_virtual_env is not None:
            enable_virtual_env = enable_virtual_env.lower() in ("1", "true", "yes")
        content = await (await api._get_supervisor_ref()).query_engines_by_model_name(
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


async def register_model(
    api: APIHost, model_type: str, request: Request
) -> JSONResponse:
    try:
        # A malformed body is a ValueError (bad JSON or schema), so 400.
        payload = await _read_json(request)
        # Pydantic v1 would coerce a list of pairs into a dict and a number
        # into a string, so check both before parse_obj.
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
            raise ValueError(
                "Invalid input. The body must be a JSON object "
                "with a string `model` field."
            )
        body = RegisterModelRequest.parse_obj(payload)
        await (await api._get_supervisor_ref()).register_model(
            model_type, body.model, body.persist, body.worker_ip
        )
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(content=None)


async def unregister_model(
    api: APIHost, model_type: str, model_name: str
) -> JSONResponse:
    try:
        await (await api._get_supervisor_ref()).unregister_model(model_type, model_name)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(content=None)


async def update_model_type(api: APIHost, request: Request) -> JSONResponse:
    return await _update_model_catalog(api, request, single_model=False)


async def update_model_spec(api: APIHost, request: Request) -> JSONResponse:
    return await _update_model_catalog(api, request, single_model=True)


async def _update_model_catalog(
    api: APIHost, request: Request, *, single_model: bool
) -> JSONResponse:
    from ..._model_catalog import MODEL_KINDS, model_filename
    from ...core.exceptions import ModelCatalogUnavailableError, ModelCatalogUpdateError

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
        supervisor_ref = await api._get_supervisor_ref()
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
    api: APIHost,
    model_type: str,
    detailed: bool = Query(False),
    is_builtin: Optional[bool] = None,
) -> JSONResponse:
    try:
        data = await list_model_registrations_compat(
            await api._get_supervisor_ref(),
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
    api: APIHost, model_type: str, model_name: str
) -> JSONResponse:
    try:
        data = await (await api._get_supervisor_ref()).get_model_registration(
            model_type, model_name
        )
        return JSONResponse(content=data)
    except ValueError as re:
        logger.error(re, exc_info=True)
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def list_vllm_supported_model_families(api: APIHost) -> JSONResponse:
    try:
        from ...model.llm.vllm.core import (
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
