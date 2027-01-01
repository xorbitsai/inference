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
"""Launch history route registration and handlers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Awaitable, Callable, Literal, Optional

from fastapi import Depends, HTTPException, Query, Request, Security
from starlette.concurrency import run_in_threadpool

from ..dependencies import get_api
from ..responses import JSONResponse

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI

logger = logging.getLogger(__name__)


def list_launch_history(
    model_name: Optional[str] = Query(None),
    scope: Optional[Literal["mine"]] = Query(None),
    api: "RESTfulAPI" = Depends(get_api),
    user: Optional[dict] = None,
) -> JSONResponse:
    try:
        username = user.get("username", "") if user else ""
        data = api._launch_history_store.list(
            model_name=model_name,
            username=username,
            owner_only=scope == "mine",
        )
        for item in data:
            item["is_owner"] = (item.get("created_by") or "") == username
        return JSONResponse(content=data)
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def create_launch_history(
    request: Request,
    api: "RESTfulAPI" = Depends(get_api),
    user: Optional[dict] = None,
) -> JSONResponse:
    try:
        try:
            body = await request.json()
        except (ValueError, RecursionError):
            raise HTTPException(
                status_code=400, detail="Request body must be valid JSON"
            ) from None
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="Request body must be a JSON object"
            )
        model_name = body.get("model_name")
        model_uid = body.get("model_uid")
        data = body.get("data", {})
        ui_data = body.get("ui_data")
        if not model_name:
            raise HTTPException(status_code=400, detail="model_name is required")
        if not isinstance(model_name, str):
            raise HTTPException(status_code=400, detail="model_name must be a string")
        if model_uid is None:
            model_uid = ""
        elif not isinstance(model_uid, str):
            raise HTTPException(status_code=400, detail="model_uid must be a string")
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="data must be a JSON object")
        if "model_python_executable" in data:
            raise HTTPException(
                status_code=400,
                detail="model_python_executable is reserved for internal recovery",
            )
        username = user.get("username", "") if user else ""
        await run_in_threadpool(
            api._launch_history_store.upsert,
            model_name=model_name,
            model_uid=model_uid,
            data=data,
            username=username,
            ui_data=ui_data,
        )
        return JSONResponse(content={"status": "ok"})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def delete_launch_history(
    model_name: str,
    model_uid: str = "",
    api: "RESTfulAPI" = Depends(get_api),
    user: Optional[dict] = None,
) -> JSONResponse:
    try:
        username = user.get("username", "") if user else ""
        deleted = api._launch_history_store.delete(model_name, model_uid, username)
        if not deleted:
            raise HTTPException(status_code=404, detail="Record not found")
        return JSONResponse(content={"status": "ok"})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def register_routes(api: "RESTfulAPI") -> None:
    router = api._router
    auth = api._auth_service
    is_auth = api.is_authenticated()

    create_handler: Callable[..., Awaitable[JSONResponse]]
    list_handler: Callable[..., JSONResponse]
    delete_handler: Callable[..., JSONResponse]
    if is_auth:

        async def create_handler_authed(
            request: Request,
            user: dict = Security(auth, scopes=["models:write"]),
            api_: "RESTfulAPI" = Depends(get_api),
        ) -> JSONResponse:
            return await create_launch_history(request, api_, user)

        create_handler = create_handler_authed

        def list_handler_authed(
            model_name: Optional[str] = Query(None),
            scope: Optional[Literal["mine"]] = Query(None),
            user: dict = Security(auth, scopes=["models:list"]),
            api_: "RESTfulAPI" = Depends(get_api),
        ) -> JSONResponse:
            return list_launch_history(model_name, scope, api_, user)

        list_handler = list_handler_authed

        def delete_handler_authed(
            model_name: str,
            model_uid: str = "",
            user: dict = Security(auth, scopes=["models:write"]),
            api_: "RESTfulAPI" = Depends(get_api),
        ) -> JSONResponse:
            return delete_launch_history(model_name, model_uid, api_, user)

        delete_handler = delete_handler_authed
    else:

        async def create_handler_anon(
            request: Request,
            api_: "RESTfulAPI" = Depends(get_api),
        ) -> JSONResponse:
            return await create_launch_history(request, api_, None)

        create_handler = create_handler_anon

        def list_handler_anon(
            model_name: Optional[str] = Query(None),
            scope: Optional[Literal["mine"]] = Query(None),
            api_: "RESTfulAPI" = Depends(get_api),
        ) -> JSONResponse:
            return list_launch_history(model_name, scope, api_, None)

        list_handler = list_handler_anon

        def delete_handler_anon(
            model_name: str,
            model_uid: str = "",
            api_: "RESTfulAPI" = Depends(get_api),
        ) -> JSONResponse:
            return delete_launch_history(model_name, model_uid, api_, None)

        delete_handler = delete_handler_anon

    router.add_api_route(
        "/v1/launch_history",
        list_handler,
        methods=["GET"],
    )
    router.add_api_route(
        "/v1/launch_history",
        create_handler,
        methods=["POST"],
    )
    router.add_api_route(
        "/v1/launch_history/{model_name}/{model_uid}",
        delete_handler,
        methods=["DELETE"],
    )
    # Variant for the common case of an empty model_uid, which cannot be
    # expressed as a non-empty path segment.
    router.add_api_route(
        "/v1/launch_history/{model_name}",
        delete_handler,
        methods=["DELETE"],
    )
