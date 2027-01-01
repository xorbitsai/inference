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

# CI: linux
import inspect
from typing import get_type_hints
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, Response
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient

from xinference.api.restful_api import RESTfulAPI
from xinference.api.routers import audio, models, realtime


def _register_and_capture(is_auth):
    captured = {}

    def add_api_route(path, endpoint, methods=None, **kwargs):
        captured[(path, tuple(methods or []))] = endpoint

    api = MagicMock()
    api._router.add_api_route.side_effect = add_api_route
    api._auth_service = MagicMock()
    api.is_authenticated.return_value = is_auth
    models.register_routes(api)
    return api, captured


def test_auth_off_autostart_post_handler_exposes_no_user_param():
    _, captured = _register_and_capture(is_auth=False)
    post_handler = captured[("/v1/autostart/models", ("POST",))]
    assert "user" not in inspect.signature(post_handler).parameters


def test_auth_off_autostart_get_handler_exposes_no_user_param():
    _, captured = _register_and_capture(is_auth=False)
    get_handler = captured[("/v1/autostart/models", ("GET",))]
    assert "user" not in inspect.signature(get_handler).parameters


@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("is_auth", [False, True])
def test_autostart_model_handlers_return_type_is_response(is_auth, method):
    _, captured = _register_and_capture(is_auth=is_auth)
    handler = captured[("/v1/autostart/models", (method,))]

    return_type = get_type_hints(handler)["return"]

    assert issubclass(return_type, Response)


@pytest.mark.asyncio
async def test_auth_off_autostart_get_handler_forwards_none_user():
    api, captured = _register_and_capture(is_auth=False)
    api.get_autostart_config = AsyncMock(return_value={"models": []})
    get_handler = captured[("/v1/autostart/models", ("GET",))]

    response = await get_handler()

    assert response == {"models": []}
    api.get_autostart_config.assert_awaited_once_with(None)


@pytest.mark.asyncio
async def test_auth_on_autostart_get_handler_forwards_user():
    api, captured = _register_and_capture(is_auth=True)
    api.get_autostart_config = AsyncMock(return_value={"models": []})
    get_handler = captured[("/v1/autostart/models", ("GET",))]

    response = await get_handler(user={"username": "alice"})

    assert response == {"models": []}
    api.get_autostart_config.assert_awaited_once_with({"username": "alice"})


@pytest.mark.asyncio
async def test_auth_off_autostart_post_handler_forwards_none_user():
    api, captured = _register_and_capture(is_auth=False)
    api.upsert_autostart_model = AsyncMock(return_value={"models": []})
    post_handler = captured[("/v1/autostart/models", ("POST",))]
    request = MagicMock()

    response = await post_handler(request=request)

    assert response == {"models": []}
    api.upsert_autostart_model.assert_awaited_once_with(request, None)


@pytest.mark.asyncio
async def test_auth_on_autostart_post_handler_forwards_user():
    api, captured = _register_and_capture(is_auth=True)
    api.upsert_autostart_model = AsyncMock(return_value={"models": []})
    post_handler = captured[("/v1/autostart/models", ("POST",))]
    request = MagicMock()

    response = await post_handler(request=request, user={"username": "alice"})

    assert response == {"models": []}
    api.upsert_autostart_model.assert_awaited_once_with(request, {"username": "alice"})


@pytest.fixture
def model_instance_test_app():
    app = FastAPI()
    api = RESTfulAPI.__new__(RESTfulAPI)
    api._advanced_auth_service = None
    api._auth_service = None
    api._router = app.router
    models.register_routes(api)
    audio.register_routes(api)
    realtime.register_routes(api)
    return app, api


@pytest.mark.parametrize(
    "method, suffix, path_params",
    [
        ("GET", "", set()),
        ("DELETE", "", set()),
        ("GET", "/progress", set()),
        ("GET", "/runtime", set()),
        ("GET", "/replicas", set()),
        ("POST", "/replicas", set()),
        ("DELETE", "/replicas/{replica_id}", {"replica_id"}),
        ("GET", "/replicas/{replica_id}/drain", {"replica_id"}),
        ("POST", "/replicas/{replica_id}/drain", {"replica_id"}),
        ("DELETE", "/replicas/{replica_id}/drain", {"replica_id"}),
        ("POST", "/cancel", set()),
        ("GET", "/reload", set()),
        ("POST", "/reload", set()),
        ("GET", "/reload/config", set()),
        ("GET", "/events", set()),
        ("POST", "/cache_sessions", set()),
        ("POST", "/requests/{request_id:path}/abort", {"request_id"}),
        ("GET", "/audio/capabilities", set()),
        ("WEBSOCKET", "/realtime", set()),
    ],
)
def test_model_instance_routes_bind_query_uid(
    model_instance_test_app, method, suffix, path_params
):
    app, _ = model_instance_test_app
    path = f"/v1/model-instances{suffix}"
    route = next(
        route
        for route in app.routes
        if route.path == path
        and (
            (isinstance(route, APIRoute) and method in route.methods)
            or (isinstance(route, APIWebSocketRoute) and method == "WEBSOCKET")
        )
    )
    assert set(route.param_convertors) == path_params
    if method == "WEBSOCKET":
        uid = inspect.signature(route.endpoint).parameters["model_uid"]
        assert uid.default is inspect.Parameter.empty
    else:
        operation = app.openapi()["paths"][route.path_format][method.lower()]
        assert any(
            parameter["name"] == "model_uid"
            and parameter["in"] == "query"
            and parameter["required"]
            for parameter in operation["parameters"]
        )


@pytest.mark.parametrize("model_uid", [".", ".."])
def test_autostart_query_delete_preserves_legacy_dot_uid(
    model_instance_test_app, model_uid
):
    app, api = model_instance_test_app
    supervisor = MagicMock()
    supervisor.remove_autostart_model = AsyncMock(return_value={"models": []})
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    with TestClient(app) as client:
        result = client.delete("/v1/autostart/models", params={"model_uid": model_uid})
    assert result.status_code == 200
    assert result.json() == {"models": []}
    supervisor.remove_autostart_model.assert_awaited_once_with(model_uid)


def test_autostart_full_config_put_route_is_not_registered():
    _, captured = _register_and_capture(is_auth=False)
    assert ("/v1/autostart/models", ("PUT",)) not in captured
