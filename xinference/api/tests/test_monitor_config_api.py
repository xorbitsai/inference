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

"""Integration tests for monitor config API endpoints."""

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from xinference.api.routers import admin
from xinference.core.monitor_config_store import MonitorConfigStore


def _json_body(response):
    return json.loads(response.body.decode())


@pytest.fixture
def store(tmp_path):
    return MonitorConfigStore(str(tmp_path / "monitor_config.db"))


@pytest.fixture
def mock_request(store):
    request = MagicMock()
    request.app.state.monitor_config_store = store
    request.app.state.advanced_auth = None
    request.headers = {}
    return request


@pytest.mark.asyncio
async def test_get_ui_config_returns_defaults(mock_request):
    response = await admin.get_ui_config(request=mock_request)
    assert response.status_code == 200
    data = _json_body(response)
    assert data["grafana_url"] == ""
    assert data["grafana_dashboard_uid"] == "xinference-overview"
    assert "grafana_dashboards" in data
    assert data["grafana_dashboards"]["overview"] == "xinference-overview"
    assert data["token_router_enabled"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["/grafana", "/grafana/"])
async def test_same_origin_grafana_does_not_enable_compose(
    mock_request, monkeypatch, url
):
    monkeypatch.delenv("XINFERENCE_GRAFANA_BUNDLED", raising=False)
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", url)
    monkeypatch.setenv("XINFERENCE_GRAFANA_DATASOURCE", "legacy")
    data = _json_body(await admin.get_ui_config(mock_request))
    assert not data["grafana_bundled"]
    assert data["grafana_url"] == url
    assert data["grafana_datasource"] == "legacy"
    assert data["grafana_dashboards_configured"] == ["overview"]
    assert not _json_body(await admin.get_monitor_config(mock_request))[
        "grafana_bundled_url"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("env_url", ["/grafana", "/grafana/"])
async def test_bundled_grafana_test_and_save_trailing_slash(
    mock_request, store, monkeypatch, env_url
):
    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", env_url)
    health = AsyncMock(return_value=MagicMock(json=lambda: {"database": "ok"}))
    monkeypatch.setattr(httpx.AsyncClient, "get", health)
    url = "/grafana/"
    result = await admin.check_grafana(
        mock_request, admin.CheckGrafanaRequest(grafana_url=url)
    )
    assert _json_body(result)["ok"]
    health.assert_awaited_once_with("http://grafana:3000/grafana/api/health")

    await admin.update_monitor_config(
        mock_request, admin.MonitorConfigUpdate(grafana_url=url)
    )
    settings = _json_body(await admin.get_monitor_config(mock_request))
    assert settings["grafana_url"] == settings["grafana_bundled_url"] == "/grafana"
    data = _json_body(await admin.get_ui_config(mock_request))
    assert data["grafana_bundled"]
    assert data["grafana_url"] == "/grafana"
    assert data["grafana_dashboard_locales"]["xinference-overview"]["zh"] == (
        "xinference-overview-zh-CN"
    )
    assert set(data["grafana_dashboards_configured"]) == set(data["grafana_dashboards"])
    assert set(store.get_configured_dashboard_keys()) == set(data["grafana_dashboards"])


@pytest.mark.asyncio
async def test_bundled_grafana_ignores_legacy_overrides(
    mock_request, store, monkeypatch
):
    monkeypatch.delenv("XINFERENCE_GRAFANA_BUNDLED", raising=False)
    monkeypatch.setenv("XINFERENCE_CLUSTER_NAME", "other-cluster")
    store.update(
        {
            "grafana_url": "/grafana/",
            "grafana_datasource": "other-source",
            "grafana_alert_datasource": "other-alerts",
        }
    )
    assert not _json_body(await admin.get_ui_config(mock_request))["grafana_bundled"]
    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", "/grafana")
    data = _json_body(await admin.get_ui_config(mock_request))
    assert data["grafana_bundled"]
    assert data["grafana_url"] == "/grafana"
    assert data["grafana_datasource"] == data["grafana_alert_datasource"] == ""
    assert data["cluster_name"] == ""

    store.update({"grafana_url": "https://external.example/grafana/"})
    data = _json_body(await admin.get_ui_config(mock_request))
    assert not data["grafana_bundled"]
    assert data["grafana_url"] == "https://external.example/grafana/"
    assert data["grafana_datasource"] == "other-source"
    assert data["grafana_alert_datasource"] == "other-alerts"
    assert data["cluster_name"] == "other-cluster"


@pytest.mark.asyncio
async def test_dashboard_translations_only_for_bundled_uids(
    mock_request, store, monkeypatch
):
    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", "/grafana")
    store.update({"dashboard_gpu": "custom-gpu"})
    data = _json_body(await admin.get_ui_config(request=mock_request))
    locales = data["grafana_dashboard_locales"]
    assert locales[data["grafana_dashboard_uid"]] == {
        "en": "xinference-overview",
        "zh": "xinference-overview-zh-CN",
        "ja": "xinference-overview-ja",
        "ko": "xinference-overview-ko",
    }
    assert data["grafana_dashboards"]["gpu"] == "custom-gpu"
    assert "custom-gpu" not in locales

    store.update({"grafana_url": "https://external.example"})
    data = _json_body(await admin.get_ui_config(request=mock_request))
    assert not data["grafana_bundled"]
    assert not data["grafana_dashboard_locales"]


@pytest.mark.asyncio
async def test_get_ui_config_after_update(mock_request, store):
    store.update(
        {"grafana_url": "http://grafana.test:3000", "dashboard_overview": "custom-uid"},
        username="admin",
    )
    response = await admin.get_ui_config(request=mock_request)
    data = _json_body(response)
    assert data["grafana_url"] == "http://grafana.test:3000"
    assert data["grafana_dashboard_uid"] == "custom-uid"
    assert data["grafana_dashboards"]["overview"] == "custom-uid"


@pytest.mark.asyncio
async def test_get_monitor_config_returns_sources(mock_request):
    response = await admin.get_monitor_config(request=mock_request)
    assert response.status_code == 200
    data = _json_body(response)
    assert "sources" in data
    assert data["sources"]["grafana_url"] == "default"
    assert "grafana_dashboards" in data


@pytest.mark.asyncio
async def test_update_monitor_config(mock_request):
    body = admin.MonitorConfigUpdate(
        grafana_url="http://new.url",
        cluster_name="test-cluster",
        grafana_dashboards={"overview": "new-overview", "model_load": "new-ml"},
    )
    response = await admin.update_monitor_config(request=mock_request, body=body)
    assert response.status_code == 200
    assert _json_body(response) == {"status": "ok"}

    store = mock_request.app.state.monitor_config_store
    all_cfg = store.get_all()
    assert all_cfg["grafana_url"] == "http://new.url"
    assert all_cfg["cluster_name"] == "test-cluster"
    dashboards = store.get_dashboards()
    assert dashboards["overview"] == "new-overview"
    assert dashboards["model_load"] == "new-ml"


@pytest.mark.asyncio
async def test_update_monitor_config_partial(mock_request, store):
    store.update({"grafana_url": "http://first.url"}, username="admin")
    body = admin.MonitorConfigUpdate(cluster_name="new-cluster")
    response = await admin.update_monitor_config(request=mock_request, body=body)
    assert response.status_code == 200

    all_cfg = store.get_all()
    assert all_cfg["grafana_url"] == "http://first.url"
    assert all_cfg["cluster_name"] == "new-cluster"


@pytest.mark.asyncio
async def test_check_grafana_empty_url(mock_request):
    body = admin.CheckGrafanaRequest(grafana_url="")
    response = await admin.check_grafana(request=mock_request, body=body)
    assert response.status_code == 400
    data = _json_body(response)
    assert data["ok"] is False
    assert "empty" in data["error"].lower()


@pytest.mark.asyncio
async def test_check_grafana_unreachable(mock_request):
    body = admin.CheckGrafanaRequest(grafana_url="http://192.0.2.1:9999")
    response = await admin.check_grafana(request=mock_request, body=body)
    assert response.status_code == 200
    data = _json_body(response)
    assert data["ok"] is False


@pytest.mark.asyncio
async def test_reset_monitor_config(mock_request, store):
    store.update({"grafana_url": "http://db.url"}, username="admin")
    response = await admin.reset_monitor_config(request=mock_request)
    assert response.status_code == 200
    assert _json_body(response) == {"status": "ok"}

    all_cfg = store.get_all()
    assert all_cfg["grafana_url"] == ""
    sources = store.get_sources()
    assert sources["grafana_url"] == "default"


@pytest.mark.asyncio
async def test_full_flow(mock_request, store):
    # 1. Initial state: defaults
    response = await admin.get_ui_config(request=mock_request)
    data = _json_body(response)
    assert data["grafana_url"] == ""

    # 2. Update via API
    body = admin.MonitorConfigUpdate(grafana_url="http://updated.url")
    response = await admin.update_monitor_config(request=mock_request, body=body)
    assert response.status_code == 200

    # 3. Verify update
    response = await admin.get_ui_config(request=mock_request)
    data = _json_body(response)
    assert data["grafana_url"] == "http://updated.url"

    # 4. Reset
    response = await admin.reset_monitor_config(request=mock_request)
    assert response.status_code == 200

    # 5. Verify reset falls back to defaults
    response = await admin.get_ui_config(request=mock_request)
    data = _json_body(response)
    assert data["grafana_url"] == ""


# All six dashboard tab keys, matching MONITOR_DASHBOARD_TABS in the frontend.
ALL_DASHBOARD_KEYS = ("overview", "model_load", "llm_slo", "gpu", "host", "security")


@pytest.mark.asyncio
async def test_get_monitor_config_returns_configured_keys(mock_request):
    response = await admin.get_monitor_config(request=mock_request)
    assert response.status_code == 200
    data = _json_body(response)
    # Fresh store: only overview is configured (always-on default). The other
    # five resolve to code-default UIDs but must NOT be reported as configured.
    assert data["grafana_dashboards_configured"] == ["overview"]


@pytest.mark.asyncio
async def test_put_unchanged_dashboards_does_not_expand_configured(mock_request):
    """Regression for the GET->PUT round-trip. The config dialog submits all
    six dashboard keys: the resolved UID for enabled tabs and an empty string
    for disabled ones. An unchanged save must not persist fallback UIDs for
    disabled tabs, otherwise every tab would become "configured" and the
    backward-compatible single-dashboard UX would break."""
    get_resp = await admin.get_monitor_config(request=mock_request)
    dashboards = _json_body(get_resp)["grafana_dashboards"]

    # Mirror the dialog payload: enabled tab (overview) keeps its UID, rest empty.
    payload = {key: "" for key in ALL_DASHBOARD_KEYS}
    payload["overview"] = dashboards["overview"]
    body = admin.MonitorConfigUpdate(grafana_dashboards=payload)
    put_resp = await admin.update_monitor_config(request=mock_request, body=body)
    assert put_resp.status_code == 200

    after = await admin.get_monitor_config(request=mock_request)
    assert _json_body(after)["grafana_dashboards_configured"] == ["overview"]


@pytest.mark.asyncio
async def test_enable_then_disable_dashboard_via_empty_string(mock_request, store):
    # Enable model_load with an explicit UID.
    enabled = {key: "" for key in ALL_DASHBOARD_KEYS}
    enabled["model_load"] = "ml-uid"
    await admin.update_monitor_config(
        request=mock_request, body=admin.MonitorConfigUpdate(grafana_dashboards=enabled)
    )
    assert "model_load" in store.get_configured_dashboard_keys()

    # Disable it again by submitting an explicit empty string, which must
    # overwrite the stale DB value so the tab falls back to "default".
    disabled = {key: "" for key in ALL_DASHBOARD_KEYS}
    await admin.update_monitor_config(
        request=mock_request,
        body=admin.MonitorConfigUpdate(grafana_dashboards=disabled),
    )
    configured = store.get_configured_dashboard_keys()
    assert "model_load" not in configured
    assert configured == ["overview"]


@pytest.mark.asyncio
async def test_bundled_dashboard_defaults_and_explicit_clears(
    mock_request, store, monkeypatch
):
    # A save in an older deployment persisted the default overview UID.
    defaults = store.get_dashboards()
    store.update({"dashboard_overview": defaults["overview"]})
    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", "/grafana")
    assert set(store.get_configured_dashboard_keys()) == set(defaults)

    async def save(dashboards):
        await admin.update_monitor_config(
            mock_request, admin.MonitorConfigUpdate(grafana_dashboards=dashboards)
        )
        return _json_body(await admin.get_monitor_config(mock_request))

    unchanged = await save(defaults)
    assert set(unchanged["grafana_dashboards_configured"]) == set(defaults)
    assert all(
        unchanged["sources"]["dashboard_" + key] == "default" for key in defaults
    )
    partial = await save({"gpu": "", "model_load": "custom"})
    assert set(partial["grafana_dashboards_configured"]) == set(defaults) - {"gpu"}
    assert partial["grafana_dashboards"]["model_load"] == "custom"
    cleared = await save(dict.fromkeys(defaults, ""))
    assert cleared["grafana_dashboards_configured"] == ["overview"]
    restored = await save({"gpu": defaults["gpu"]})
    assert restored["grafana_dashboards_configured"] == ["overview", "gpu"]
    assert restored["sources"]["dashboard_gpu"] == "default"
    store.reset()
    assert set(store.get_configured_dashboard_keys()) == set(defaults)


@pytest.mark.asyncio
async def test_get_ui_config_reports_disabled_token_router(
    mock_request, store, monkeypatch
):
    monkeypatch.setattr(admin, "XINFERENCE_TOKEN_ROUTER_ENABLED", False)
    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", "/grafana")

    ui = _json_body(await admin.get_ui_config(mock_request))
    settings = _json_body(await admin.get_monitor_config(mock_request))
    assert ui["token_router_enabled"] is False
    tabs = ui["grafana_dashboards_configured"]
    assert settings["grafana_dashboards_configured"] == tabs
    assert "token_router" not in tabs and "gpu" in tabs

    store.update(
        {"grafana_url": "https://external.example", "dashboard_token_router": "custom"}
    )
    for endpoint in (admin.get_ui_config, admin.get_monitor_config):
        assert (
            "token_router"
            in _json_body(await endpoint(mock_request))["grafana_dashboards_configured"]
        )
