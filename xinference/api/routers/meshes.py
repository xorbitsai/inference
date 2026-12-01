"""Mesh generation route registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Response, Security

if TYPE_CHECKING:
    from ..restful_api import RESTfulAPI


def register_routes(api: RESTfulAPI) -> None:
    from ...model.three_d import MAX_MESH_INFERENCE_STEPS
    from ...model.utils import MAX_MEDIA_SEED

    api._router.add_api_route(
        "/v1/meshes/generations",
        api.create_mesh,
        methods=["POST"],
        response_class=Response,
        responses={
            200: {
                "description": "Generated mesh",
                "content": {
                    "model/gltf-binary": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            },
        },
        dependencies=(
            [Security(api._auth_service, scopes=["models:read"])]
            if api.is_authenticated()
            else None
        ),
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["model", "image"],
                            "additionalProperties": False,
                            "properties": {
                                "model": {"type": "string"},
                                "image": {"type": "string", "format": "binary"},
                                "seed": {
                                    "type": "integer",
                                    "minimum": -1,
                                    "maximum": MAX_MEDIA_SEED,
                                },
                                "num_inference_steps": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": MAX_MESH_INFERENCE_STEPS,
                                },
                                "request_id": {"type": "string", "maxLength": 256},
                                "textured": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": "Generate textures on models that support it.",
                                },
                            },
                        },
                    },
                },
            },
        },
    )
