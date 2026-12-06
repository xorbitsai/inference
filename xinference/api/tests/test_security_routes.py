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
"""The advanced-auth security/rate-limit admin routes must be registered once.

``RESTfulAPI`` registers advanced auth routes when ``XINFERENCE_AUTH_ADVANCED``
is enabled. ``register_advanced_auth_routes`` already registers the brute-force
protection routes from ``security_routes``; registering them again from
``RESTfulAPI`` duplicates every route and makes FastAPI emit
``Duplicate Operation ID`` warnings while building the OpenAPI schema.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import APIRouter, FastAPI

import xinference.api.oauth2.advanced.security_routes as security_routes
from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.api.oauth2.advanced.routes import register_advanced_auth_routes

_SECURITY_HANDLERS = {
    id(getattr(security_routes, name))
    for name in dir(security_routes)
    if not name.startswith("_")
    and name != "register_security_routes"
    and callable(getattr(security_routes, name, None))
    and getattr(getattr(security_routes, name), "__module__", None)
    == security_routes.__name__
}


def _security_route_keys(app: FastAPI):
    """(path, methods) of every route handled by ``security_routes``."""
    return [
        (route.path, tuple(sorted(route.methods)))
        for route in app.routes
        if id(getattr(route, "endpoint", None)) in _SECURITY_HANDLERS
    ]


@pytest.fixture
def auth_service(tmp_path):
    return AdvancedAuthService(
        db_path=str(tmp_path / "auth.db"),
        jwt_secret_key="unit-test-secret",
        encryption_key="unit-test-encryption-key",
    )


def test_advanced_auth_routes_register_each_security_route_once(auth_service):
    app = FastAPI()
    router = APIRouter()
    app.state.advanced_auth = auth_service
    register_advanced_auth_routes(SimpleNamespace(_app=app, _router=router))
    app.include_router(router)

    keys = _security_route_keys(app)
    # Every handler in security_routes is wired up, and only once.
    assert {id(route.endpoint) for route in app.routes} >= _SECURITY_HANDLERS
    assert len(keys) == len(set(keys))


def test_restful_api_does_not_duplicate_security_routes(
    auth_service, monkeypatch, recwarn
):
    from xinference.api import restful_api

    monkeypatch.setattr(restful_api, "is_auth_advanced", lambda: True)
    monkeypatch.setattr(
        restful_api, "get_auth_jwt_secret_key", lambda: "unit-test-secret"
    )
    monkeypatch.setattr(
        restful_api, "get_auth_encryption_key", lambda: "unit-test-encryption-key"
    )
    monkeypatch.setattr(
        restful_api, "XINFERENCE_AUTH_DB_PATH", str(auth_service.db.path)
    )
    monkeypatch.setattr(restful_api.RESTfulAPI, "_allowed_ip_list", [])
    # Leave process-wide state alone: constructing RESTfulAPI initialises
    # the global observability settings (and OpenTelemetry environment), and
    # serve() would otherwise deregister worker collectors from the shared
    # Prometheus registry.
    monkeypatch.setenv("XINFERENCE_DISABLE_METRICS", "1")
    with (
        patch("xinference.core.launch_history_store.LaunchHistoryStore"),
        patch("xinference.core.monitor_config_store.MonitorConfigStore"),
        patch("xinference.core.system_settings_store.initialize_system_settings"),
        patch(
            "xinference.core.observability_settings_store."
            "initialize_observability_settings"
        ),
    ):
        api = restful_api.RESTfulAPI("127.0.0.1:1", "127.0.0.1", 9997)
        # serve() wires the router into the app; skip actually listening.
        api.serve(server_factory=lambda config: SimpleNamespace(run=lambda: None))

    keys = _security_route_keys(api._app)
    assert keys, "security routes were not registered at all"
    assert len(keys) == len(set(keys))

    # FastAPI reports two operations sharing an id through ``warnings`` when
    # the OpenAPI schema is generated.
    api._app.openapi()
    assert not [w for w in recwarn if "Duplicate Operation ID" in str(w.message)]
