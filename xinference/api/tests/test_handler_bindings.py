# CI: linux
"""Contract between domain handlers, the API host and FastAPI."""

import inspect
from typing import get_type_hints

from fastapi import FastAPI, Response
from fastapi.routing import APIRoute

from ..restful_api import RESTfulAPI
from ..routers import (
    audio,
    embeddings,
    images,
    llm,
    meshes,
    models,
    rerank,
    videos,
    worlds,
)


def test_domain_handlers_keep_the_host_out_of_the_http_contract():
    app = FastAPI()
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._router = app.router
    api._advanced_auth_service = api._auth_service = None
    for domain in (
        models,
        llm,
        embeddings,
        rerank,
        audio,
        images,
        videos,
        meshes,
        worlds,
    ):
        domain.register_routes(api)

    operations = app.openapi()["paths"]
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        for method in route.methods:
            operation = operations.get(route.path_format, {}).get(method.lower(), {})
            assert not any(
                param["name"] in {"self", "api"}
                for param in operation.get("parameters", [])
            ), route.path
        if inspect.ismethod(route.endpoint):
            assert route.endpoint.__self__ is api
            assert issubclass(get_type_hints(route.endpoint)["return"], Response)

    assert operations["/v1/chat/completions"]["post"]["operationId"] == (
        "create_chat_completion_v1_chat_completions_post"
    )
    assert operations["/v1/audio/transcriptions"]["post"]["requestBody"][
        "content"
    ].keys() == {"multipart/form-data"}
