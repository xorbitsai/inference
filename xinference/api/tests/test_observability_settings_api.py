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

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import APIRouter, FastAPI, Header, HTTPException
from fastapi.security import SecurityScopes
from fastapi.testclient import TestClient

from xinference.api.routers import observability_settings, system_settings
from xinference.core.observability_settings_store import ObservabilitySettingsStore
from xinference.core.system_settings_store import SystemSettingsStore
from xinference.deploy import api_host

OTEL_INT_FIELDS = (
    "otel_batch_export_schedule_delay",
    "otel_max_queue_size",
    "otel_max_export_batch_size",
    "otel_metric_export_interval",
    "otel_batch_export_timeout",
    "otel_metric_export_timeout",
)


@pytest.fixture
def stores(tmp_path):
    path = tmp_path / "system-settings.json"
    return (
        SystemSettingsStore(str(path), environ={}),
        ObservabilitySettingsStore(
            str(path),
            environ={"XINFERENCE_OTLP_API_KEY": "otel_abcdefgh12345678"},
        ),
    )


@pytest.fixture
def scoped_client(stores, monkeypatch):
    download_store, observability_store = stores
    monkeypatch.delenv(api_host.API_HOST_ENV, raising=False)
    token_scopes = {
        "reader": {"settings:read"},
        "writer": {"settings:write"},
    }

    async def auth_service(
        security_scopes: SecurityScopes,
        authorization: str = Header(default=""),
    ):
        token = authorization.removeprefix("Bearer ")
        scopes = token_scopes.get(token)
        if scopes is None:
            raise HTTPException(status_code=401, detail="Unauthorized")
        if not set(security_scopes.scopes).issubset(scopes):
            raise HTTPException(status_code=403, detail="Forbidden")
        return {"username": token}

    router = APIRouter()
    api = SimpleNamespace(
        _router=router,
        _auth_service=auth_service,
        _get_supervisor_ref=AsyncMock(return_value=AsyncMock()),
        is_authenticated=lambda: True,
    )
    app = FastAPI()
    app.state.api = api
    app.state.system_settings_store = download_store
    app.state.observability_settings_store = observability_store
    system_settings.register_routes(api)
    observability_settings.register_routes(api)
    app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


def _auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize(
    ("previous_key", "previous_mask", "literal_key", "literal_mask"),
    [
        ("plain5678", "plai********5678", "a*b", "********"),
        ("abcdefgh", "********", "abc********vwxyz", "abc*********wxyz"),
    ],
)
def test_observability_otlp_key_round_trip(
    scoped_client: TestClient,
    stores: tuple[SystemSettingsStore, ObservabilitySettingsStore],
    monkeypatch: pytest.MonkeyPatch,
    previous_key: str,
    previous_mask: str,
    literal_key: str,
    literal_mask: str,
) -> None:
    monkeypatch.setitem(sys.modules, "xinference.constants", SimpleNamespace())
    _, store = stores
    settings_file = Path(store.path)
    path = "/v1/cluster/observability_settings"
    reader, writer = _auth_headers("reader"), _auth_headers("writer")
    payload = scoped_client.get(path, headers=reader).json()
    otel = payload["opentelemetry"]

    def save_key(key: str) -> tuple[str, str]:
        otel["otlp_api_key"] = key
        response = scoped_client.put(path, headers=writer, json=payload)
        assert response.status_code == 200, response.text
        document = json.loads(settings_file.read_text(encoding="utf-8"))
        saved = document["observability"]["opentelemetry"]
        assert saved["otel_sampling_rate"] == otel["otel_sampling_rate"]
        return saved["otlp_api_key"], response.json()["opentelemetry"]["otlp_api_key"]

    assert save_key(previous_key) == (previous_key, previous_mask)
    assert save_key(literal_key) == (literal_key, literal_mask)
    response = scoped_client.get(path, headers=reader)
    assert response.status_code == 200, response.text
    readback = response.json()["opentelemetry"]["otlp_api_key"]
    assert readback == literal_mask
    assert save_key(readback) == (literal_key, literal_mask)
    otel["otel_sampling_rate"] = 0.75
    assert save_key(previous_mask) == (literal_key, literal_mask)
    assert save_key("") == ("", "")
    assert save_key(f" {previous_mask} ") == ("", "")


def test_old_service_host_keeps_settings_available_without_restart(
    scoped_client, monkeypatch
):
    monkeypatch.setenv(api_host.API_HOST_ENV, "older-host")
    monkeypatch.setattr(
        api_host,
        "host_request",
        AsyncMock(side_effect=ValueError("Unknown API host command")),
    )
    response = scoped_client.get(
        "/v1/cluster/observability_settings", headers=_auth_headers("reader")
    )
    assert response.status_code == 200
    assert response.json()["restart_supported"] is False


def test_observability_routes_use_settings_scopes(scoped_client):
    path = "/v1/cluster/observability_settings"
    assert scoped_client.get(path).status_code == 401
    assert scoped_client.get(path, headers=_auth_headers("writer")).status_code == 403
    assert scoped_client.get(path, headers=_auth_headers("reader")).status_code == 200

    payload = scoped_client.get(path, headers=_auth_headers("reader")).json()
    assert payload["runtime_enable_otel"] is False
    assert (
        scoped_client.put(
            path, headers=_auth_headers("reader"), json=payload
        ).status_code
        == 403
    )
    assert (
        scoped_client.put(
            path, headers=_auth_headers("writer"), json=payload
        ).status_code
        == 200
    )


def test_download_and_observability_apis_save_independently(scoped_client, stores):
    download_store, observability_store = stores
    download_path = "/v1/cluster/system_settings"
    observability_path = "/v1/cluster/observability_settings"

    download_payload = download_store.get_public()
    download_payload["download_source"] = "modelscope"
    response = scoped_client.put(
        download_path,
        headers=_auth_headers("writer"),
        json=download_payload,
    )
    assert response.status_code == 200
    assert download_store.get().download_source == "modelscope"
    assert observability_store.get().opentelemetry.enable_otel is False

    observability_payload = observability_store.get_public()
    observability_payload["opentelemetry"]["enable_otel"] = True
    response = scoped_client.put(
        observability_path,
        headers=_auth_headers("writer"),
        json=observability_payload,
    )
    assert response.status_code == 200
    assert response.json()["opentelemetry"]["otlp_api_key"] == "otel********5678"
    assert response.json()["runtime_enable_otel"] is False
    assert response.json()["restart_required"] is True
    assert response.json()["restart_supported"] is False
    assert observability_store.get().opentelemetry.enable_otel is True
    assert download_store.get().download_source == "modelscope"
    document = json.loads(Path(download_store.path).read_text(encoding="utf-8"))
    assert document["settings"]["download_source"] == "modelscope"
    assert document["observability"]["opentelemetry"]["enable_otel"] is True
    assert "restart_required" not in document["observability"]


def test_entities_reject_fields_from_the_other_section(scoped_client, stores):
    download_store, observability_store = stores
    download_payload = download_store.get_public()
    download_payload["enable_otel"] = True
    assert (
        scoped_client.put(
            "/v1/cluster/system_settings",
            headers=_auth_headers("writer"),
            json=download_payload,
        ).status_code
        == 422
    )

    observability_payload = observability_store.get_public()
    observability_payload["download_source"] = "modelscope"
    assert (
        scoped_client.put(
            "/v1/cluster/observability_settings",
            headers=_auth_headers("writer"),
            json=observability_payload,
        ).status_code
        == 422
    )


def test_observability_reset_does_not_reset_download(scoped_client, stores):
    download_store, observability_store = stores
    download_payload = download_store.get_public()
    download_payload["download_source"] = "modelscope"
    download_store.save_public(download_payload)
    observability_payload = observability_store.get_public()
    observability_payload["opentelemetry"]["enable_otel"] = True
    observability_store.save_public(observability_payload)

    response = scoped_client.post(
        "/v1/cluster/observability_settings/reset",
        headers=_auth_headers("writer"),
    )

    assert response.status_code == 200
    assert response.json()["opentelemetry"]["enable_otel"] is False
    assert download_store.get().download_source == "modelscope"
    document = json.loads(Path(download_store.path).read_text(encoding="utf-8"))
    assert document["settings"]["download_source"] == "modelscope"
    assert "observability" not in document


def test_observability_rejects_oversized_integer_without_changing_settings(
    scoped_client: TestClient,
    stores: tuple[SystemSettingsStore, ObservabilitySettingsStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, store = stores
    applied = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "xinference.constants", applied)
    path = "/v1/cluster/observability_settings"
    settings_file = Path(store.path)
    writer = _auth_headers("writer")
    reader = _auth_headers("reader")
    limit = 2**53 - 1
    payload = store.get_public()
    payload["opentelemetry"].update(dict.fromkeys(OTEL_INT_FIELDS, limit))
    saved = scoped_client.put(path, headers=writer, json=payload)
    assert saved.status_code == 200, saved.text
    for name in OTEL_INT_FIELDS:
        assert saved.json()["opentelemetry"][name] == limit
    assert scoped_client.get(path, headers=reader).json() == saved.json()
    disk = settings_file.read_bytes()
    current, runtime = store.get(), store.get_runtime()
    applied_before = vars(applied).copy()
    assert ObservabilitySettingsStore(store.path, environ={}).get() == current

    payload["opentelemetry"].update(dict.fromkeys(OTEL_INT_FIELDS, limit + 1))
    rejected = scoped_client.put(path, headers=writer, json=payload)

    assert rejected.status_code == 422, rejected.text
    assert {tuple(error["loc"]) for error in rejected.json()["detail"]} == {
        ("body", "opentelemetry", name) for name in OTEL_INT_FIELDS
    }
    assert settings_file.read_bytes() == disk
    assert store.get() == current
    assert store.get_runtime() == runtime
    assert vars(applied) == applied_before
    readback = scoped_client.get(path, headers=reader)
    assert readback.status_code == 200
    assert readback.json() == saved.json()


@pytest.mark.parametrize("name", OTEL_INT_FIELDS)
def test_openapi_describes_exact_observability_integer_limit(
    scoped_client: TestClient, name: str
) -> None:
    schemas = scoped_client.get("/openapi.json").json()["components"]["schemas"]
    field = schemas["OpenTelemetrySettingsPayload"]["properties"][name]
    assert (field["minimum"], field.get("maximum"), field["description"]) == (
        1,
        2**53 - 1,
        "Must be at most 9007199254740991.",
    )


def test_browser_round_trip_preserves_maximum_observability_integers(
    scoped_client: TestClient,
    stores: tuple[SystemSettingsStore, ObservabilitySettingsStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, store = stores
    monkeypatch.setitem(sys.modules, "xinference.constants", SimpleNamespace())
    schemas = scoped_client.get("/openapi.json").json()["components"]["schemas"]
    properties = schemas["OpenTelemetrySettingsPayload"]["properties"]
    description = properties["otel_metric_export_timeout"]["description"]
    limit = int(description.removeprefix("Must be at most ").removesuffix("."))
    path = "/v1/cluster/observability_settings"
    writer = _auth_headers("writer")
    payload = store.get_public()
    payload["opentelemetry"].update(dict.fromkeys(OTEL_INT_FIELDS, limit))
    scoped_client.put(path, headers=writer, json=payload).raise_for_status()
    loaded = scoped_client.get(path, headers=_auth_headers("reader"))
    loaded.raise_for_status()
    assert loaded.json()["opentelemetry"] == payload["opentelemetry"]

    # Model JavaScript's IEEE 754 parsing before re-encoding integer fields.
    form = json.loads(loaded.content, parse_int=float)["opentelemetry"]
    for name in OTEL_INT_FIELDS:
        form[name] = int(form[name])
    form["otel_sampling_rate"] = 0.25
    updated = scoped_client.put(path, headers=writer, json={"opentelemetry": form})

    assert updated.status_code == 200, updated.text
    assert updated.json()["opentelemetry"] == {
        **payload["opentelemetry"],
        "otel_sampling_rate": 0.25,
    }


@pytest.mark.parametrize("flat", [False, True], ids=["nested", "legacy-flat"])
def test_observability_get_recovers_from_oversized_saved_settings(
    scoped_client: TestClient,
    stores: tuple[SystemSettingsStore, ObservabilitySettingsStore],
    flat: bool,
) -> None:
    _, store = stores
    settings_file = Path(store.path)
    path = "/v1/cluster/observability_settings"
    reader = _auth_headers("reader")
    field = "otel_batch_export_schedule_delay"
    saved: dict[str, object] = {field: 2**53, "otlp_api_key": "save-secret-9876"}
    section = saved if flat else {"opentelemetry": saved}
    document = {"version": 1, "settings": {}, "observability": section}
    startup = {"XINFERENCE_OTEL_BATCH_EXPORT_SCHEDULE_DELAY": "7000"}
    settings_file.write_text(json.dumps(document), encoding="utf-8")
    disk = settings_file.read_bytes()
    restarted = ObservabilitySettingsStore(str(settings_file), environ=startup)
    scoped_client.app.state.observability_settings_store = restarted
    response = scoped_client.get(path, headers=reader)

    assert response.status_code == 200, response.text
    assert response.json()["opentelemetry"][field] == 7000
    assert response.json()["opentelemetry"]["otlp_api_key"] == "save********9876"
    assert (
        restarted.get_runtime().opentelemetry.otel_batch_export_schedule_delay == 7000
    )
    assert settings_file.read_bytes() == disk


def test_hosted_observability_get_recovers_from_oversized_legacy_saved_settings(
    scoped_client: TestClient,
    legacy_observability_host,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    startup = {
        "XINFERENCE_ENABLE_OTEL": "false",
        "XINFERENCE_OTEL_BATCH_EXPORT_SCHEDULE_DELAY": "7000",
        "XINFERENCE_OTLP_BASE_ENDPOINT": "http://startup:4317",
        "XINFERENCE_OTLP_API_KEY": "base-secret-1234",
        "XINFERENCE_OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
    }
    with legacy_observability_host(startup) as host:
        store = host.observability_store
        field = "otel_batch_export_schedule_delay"
        payload = store.get_public()
        payload["opentelemetry"].update(
            {
                field: 2**53,
                "otlp_base_endpoint": "http://saved:4318",
                "otlp_api_key": "save-secret-9876",
                "otel_exporter_otlp_protocol": "http/protobuf",
            }
        )
        with monkeypatch.context() as host_environment:
            host_environment.setitem(
                sys.modules, "xinference.constants", SimpleNamespace()
            )
            host.observability_settings("save", payload)
        disk = Path(store.path).read_bytes()
        current, runtime = store.get(), store.get_runtime()
        assert current.opentelemetry.otel_batch_export_schedule_delay == 2**53

        restarted = ObservabilitySettingsStore(store.path, environ=startup)
        scoped_client.app.state.observability_settings_store = restarted
        path = "/v1/cluster/observability_settings"
        reader = _auth_headers("reader")
        response = scoped_client.get(path, headers=reader)

        assert response.status_code == 200, response.text
        assert response.json()["opentelemetry"][field] == 7000
        expected = host.observability_settings("get")
        expected["opentelemetry"][field] = 7000
        assert response.json() == expected
        assert Path(store.path).read_bytes() == disk
        assert store.get() == current

        rejected = scoped_client.put(
            path, headers=_auth_headers("writer"), json=payload
        )
        assert rejected.status_code == 422, rejected.text
        assert rejected.json()["detail"][0]["loc"] == ["body", "opentelemetry", field]
        assert Path(store.path).read_bytes() == disk
        assert store.get() == current
        assert store.get_runtime() == runtime

        form = response.json()["opentelemetry"]
        form["otel_sampling_rate"] = 0.25
        with monkeypatch.context() as host_environment:
            host_environment.setitem(
                sys.modules, "xinference.constants", SimpleNamespace()
            )
            updated = scoped_client.put(
                path, headers=_auth_headers("writer"), json={"opentelemetry": form}
            )
        assert updated.status_code == 200, updated.text
        assert updated.json()["opentelemetry"] == form
        assert store.get().opentelemetry.otlp_api_key == "save-secret-9876"


def test_hosted_observability_reset_recovers_from_oversized_legacy_baseline(
    scoped_client: TestClient,
    legacy_observability_host,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    field = "otel_batch_export_schedule_delay"
    startup = {
        "XINFERENCE_ENABLE_OTEL": "false",
        "XINFERENCE_OTEL_BATCH_EXPORT_SCHEDULE_DELAY": str(2**53),
        "XINFERENCE_OTLP_API_KEY": "base-secret-1234",
    }
    with legacy_observability_host(startup) as host:
        store = host.observability_store
        baseline = store.get_startup()
        assert baseline.opentelemetry.otel_batch_export_schedule_delay == 2**53
        payload = store.get_public()
        payload["opentelemetry"].update({field: 7000, "otlp_api_key": "saved-secret"})
        monkeypatch.setitem(sys.modules, "xinference.constants", SimpleNamespace())
        host.observability_settings("save", payload)
        assert Path(store.path).is_file()
        scoped_client.app.state.observability_settings_store = (
            ObservabilitySettingsStore(store.path, environ=startup)
        )

        response = scoped_client.post(
            "/v1/cluster/observability_settings/reset", headers=_auth_headers("writer")
        )

        assert response.status_code == 200, response.text
        assert response.json()["opentelemetry"][field] == 5000
        expected = store.public_dict(baseline)["opentelemetry"]
        expected[field] = 5000
        assert response.json()["opentelemetry"] == expected
        assert store.get() == baseline
        assert not Path(store.path).exists()
