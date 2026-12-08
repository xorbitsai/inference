"""Audio route registration (embeddings, transcriptions, translations, speech)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Request, Security
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import Receive, Scope, Send

from ..model_request_logging import ModelRequestLoggingRoute
from ..utils import require_model

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI


class _SpeechRoute(ModelRequestLoggingRoute):
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        # FastAPI binds File arguments before create_speech sees the request.
        headers = MutableHeaders(scope=scope)
        media_type, sep, params = headers.get("content-type", "").partition(";")
        normalized = media_type.strip().lower()
        if normalized == "multipart/form-data" and media_type != normalized:
            headers["content-type"] = normalized + sep + params
        await super().handle(scope, receive, send)


def register_routes(api: "RESTfulAPI") -> None:
    router = api._router
    auth = api._auth_service
    is_auth = api.is_authenticated()

    async def capabilities(request: Request, model_uid: str) -> JSONResponse:
        api._check_model_access(request, model_uid, "audio")
        model = await require_model(
            api._get_supervisor_ref,
            model_uid,
            api._report_error_event,
            for_inference=False,
        )
        return JSONResponse(content=await model.get_audio_capabilities())

    for path in (
        "/v1/models/{model_uid}/audio/capabilities",
        "/v1/model-instances/audio/capabilities",
    ):
        router.add_api_route(
            path,
            capabilities,
            methods=["GET"],
            dependencies=(
                [Security(auth, scopes=["models:read"])] if is_auth else None
            ),
        )

    router.add_api_route(
        "/v1/audio/embeddings",
        api.create_audio_embedding,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/audio/transcriptions",
        api.create_transcriptions,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/audio/translations",
        api.create_translations,
        methods=["POST"],
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )
    router.add_api_route(
        "/v1/audio/speech",
        api.create_speech,
        methods=["POST"],
        route_class_override=_SpeechRoute,
        dependencies=([Security(auth, scopes=["models:read"])] if is_auth else None),
    )
