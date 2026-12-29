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
"""The Compose proxy grants only the same access as the monitoring UI."""

from types import SimpleNamespace

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

from xinference.api.oauth2.advanced.audit import (
    should_skip_audit,
    should_skip_completed_audit,
)
from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.api.oauth2.advanced.routes import advanced_logout
from xinference.api.routers import grafana


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", "/grafana")
    auth = AdvancedAuthService(
        db_path=str(tmp_path / "auth.db"),
        jwt_secret_key="test-only",
        encryption_key="test-only",
    )
    uid = auth.db.create_user("viewer", None, permissions=["monitor:view"])
    token = auth.create_access_token(uid, "viewer", ["monitor:view"])
    app = FastAPI()
    app.state.advanced_auth = auth
    app.add_api_route("/v1/auth/logout", advanced_logout, methods=["POST"])
    grafana.register_routes(
        SimpleNamespace(_router=app, _auth_service=auth, is_authenticated=lambda: True)
    )
    requests = []

    def serve(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True}, headers={"Set-Cookie": "admin=1"})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original_client(
            **kwargs, transport=httpx.MockTransport(serve)
        ),
    )
    with TestClient(app) as browser:
        yield browser, {"Authorization": f"Bearer {token}"}, auth, uid, requests


def test_only_successful_monitor_session_renewals_skip_audit():
    session = "/v1/cluster/monitor_session"
    assert should_skip_completed_audit("POST", session, 204)
    assert not should_skip_completed_audit("POST", session, 403)
    assert not should_skip_completed_audit("PUT", "/v1/cluster/monitor_config", 200)


def test_failed_grafana_proxy_requests_stay_auditable():
    path = "/grafana/api/ds/query"
    assert not should_skip_audit(path)
    assert should_skip_completed_audit("POST", path, 200)
    for status in (401, 403, 404, 502):
        assert not should_skip_completed_audit("GET", path, status)


def test_monitor_session_and_live_permissions(monitor):
    browser, headers, auth, uid, requests = monitor
    session = "/v1/cluster/monitor_session"
    dashboard = "/grafana/d/xinference-overview"
    assert browser.get(dashboard).status_code == 401
    assert browser.post(session).status_code == 401
    assert not requests
    response = browser.post(session, headers=headers)
    assert response.status_code == 204
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Path=/grafana/" in cookie
    assert headers["Authorization"].split()[1] not in cookie
    response = browser.get(dashboard + "?orgId=1&kiosk")
    assert response.status_code == 200
    assert (
        str(requests[-1].url)
        == "http://grafana:3000/grafana/d/xinference-overview?orgId=1&kiosk"
    )
    assert "set-cookie" not in response.headers

    for path in (
        "api/ds/query",
        "api/frontend-metrics",
        "api/datasources/uid/prometheus/resources/api/v1/query",
    ):
        assert (
            browser.post("/grafana/" + path, json={}, headers=headers).status_code
            == 200
        )
        assert "cookie" not in requests[-1].headers
        assert "authorization" not in requests[-1].headers
    assert browser.post("/grafana/api/admin/users", json={}).status_code == 404
    assert (
        browser.get(dashboard, headers={"sec-fetch-site": "cross-site"}).status_code
        == 403
    )
    auth.db.set_user_permissions(uid, ["models:list"])
    assert browser.get(dashboard).status_code == 403
    assert browser.post(session, headers=headers).status_code == 403


@pytest.mark.parametrize(
    "path",
    [
        "/grafana/admin",
        "/grafana/api/%2E%2E/admin",
        "/grafana/api/folder%5Cfile",
    ],
)
def test_proxy_rejects_invalid_get_paths_before_forwarding(monitor, path):
    browser, headers, _, _, requests = monitor
    assert (
        browser.post("/v1/cluster/monitor_session", headers=headers).status_code == 204
    )
    requests.clear()
    assert browser.get(path).status_code == 404
    assert not requests


def test_monitor_session_expires_on_server(monitor, monkeypatch):
    browser, headers, _, _, requests = monitor
    response = browser.post("/v1/cluster/monitor_session", headers=headers)
    assert response.status_code == 204
    assert "Max-Age=120" in response.headers["set-cookie"]

    # Use the proxy's TTL and the real issue time without advancing the browser clock.
    def decrypt_at_age(self: Fernet, token: bytes, ttl: int) -> bytes:
        return self.decrypt_at_time(token, ttl, self.extract_timestamp(token) + age)

    age = 120
    monkeypatch.setattr(Fernet, "decrypt", decrypt_at_age)
    assert browser.get("/grafana/api/search").status_code == 200
    requests.clear()
    age = 121
    expired = browser.get("/grafana/api/search")
    assert grafana.SESSION_COOKIE in expired.request.headers["cookie"]
    assert expired.status_code == 401
    assert not requests


def test_monitor_session_logout(monitor):
    browser, headers, auth, uid, _ = monitor
    assert (
        browser.post("/v1/cluster/monitor_session", headers=headers).status_code == 204
    )
    response = browser.post(
        "/v1/auth/logout", json={"refresh_token": auth.create_refresh_token(uid)}
    )
    assert response.status_code == 200
    assert browser.get("/grafana/api/search").status_code == 401


@pytest.mark.parametrize("url", ["https://example.org", "/grafana", "/grafana/"])
def test_no_proxy_for_external_grafana(monkeypatch, url):
    monkeypatch.delenv("XINFERENCE_GRAFANA_BUNDLED", raising=False)
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", url)
    app = FastAPI()
    grafana.register_routes(SimpleNamespace(_router=app))
    with TestClient(app) as browser:
        assert browser.get("/grafana/api/search").status_code == 404
        assert browser.post("/v1/cluster/monitor_session").status_code == 404
