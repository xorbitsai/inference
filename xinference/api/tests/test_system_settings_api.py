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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from fastapi import APIRouter, FastAPI, Header, HTTPException
from fastapi.security import SecurityScopes
from fastapi.testclient import TestClient

from xinference.api.oauth2.advanced.auth_service import INITIAL_ADMIN_PERMISSIONS
from xinference.api.routers import system_settings
from xinference.core.system_settings_store import SystemSettingsStore


def _json_body(response):
    return json.loads(response.body.decode())


@pytest.fixture
def store(tmp_path):
    return SystemSettingsStore(
        str(tmp_path / "system-settings.json"),
        environ={
            "XINFERENCE_MODEL_SRC": "auto",
            "HUGGING_FACE_HUB_TOKEN": "hf_abcdefgh12345678",
        },
    )


@pytest.fixture
def mock_request(store):
    request = MagicMock()
    request.app.state.system_settings_provider = None
    request.app.state.system_settings_store = store
    supervisor_ref = AsyncMock()
    request.app.state.api._get_supervisor_ref = AsyncMock(return_value=supervisor_ref)
    return request


@pytest.mark.asyncio
async def test_configured_provider_owns_settings_without_local_persistence(
    mock_request,
):
    provider = AsyncMock(return_value={"hf_token": "masked"})
    mock_request.app.state.system_settings_provider = provider
    assert _json_body(await system_settings.get_system_settings(mock_request)) == {
        "hf_token": "masked"
    }
    provider.assert_awaited_once_with("get", None)
    mock_request.app.state.api._get_supervisor_ref.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["save", "reset", "invalid_save"])
async def test_settings_provider_write_and_validation_contract(
    mock_request, store, operation
):
    from fastapi import HTTPException

    before = store.get().to_dict()
    provider = AsyncMock(return_value={"hf_token": "masked"})
    mock_request.app.state.system_settings_provider = provider
    body = system_settings.SystemSettingsPayload(**store.get_public())
    if operation == "invalid_save":
        provider.side_effect = ValueError("invalid provider settings")
        with pytest.raises(HTTPException) as error:
            await system_settings.update_system_settings(mock_request, body)
        assert error.value.status_code == 422
    elif operation == "save":
        assert _json_body(
            await system_settings.update_system_settings(mock_request, body)
        ) == {"hf_token": "masked"}
        provider.assert_awaited_once_with("save", body.dict())
    else:
        assert _json_body(
            await system_settings.reset_system_settings(mock_request)
        ) == {"hf_token": "masked"}
        provider.assert_awaited_once_with("reset", None)
    assert store.get().to_dict() == before
    mock_request.app.state.api._get_supervisor_ref.assert_not_awaited()


@pytest.fixture
def scoped_client(store):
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
    app.state.system_settings_store = store
    system_settings.register_routes(api)
    app.include_router(router)
    return TestClient(app)


def _auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


def test_initial_admin_permissions_include_system_settings():
    assert "settings:read" in INITIAL_ADMIN_PERMISSIONS
    assert "settings:write" in INITIAL_ADMIN_PERMISSIONS


def test_get_requires_settings_read(scoped_client):
    assert scoped_client.get("/v1/cluster/system_settings").status_code == 401
    assert (
        scoped_client.get(
            "/v1/cluster/system_settings", headers=_auth_headers("writer")
        ).status_code
        == 403
    )
    assert (
        scoped_client.get(
            "/v1/cluster/system_settings", headers=_auth_headers("reader")
        ).status_code
        == 200
    )


def test_update_and_reset_require_settings_write(scoped_client, store):
    payload = store.get_public()
    payload["download_source"] = "modelscope"

    assert (
        scoped_client.put(
            "/v1/cluster/system_settings",
            headers=_auth_headers("reader"),
            json=payload,
        ).status_code
        == 403
    )
    response = scoped_client.put(
        "/v1/cluster/system_settings",
        headers=_auth_headers("writer"),
        json=payload,
    )
    assert response.status_code == 200
    assert response.json()["download_source"] == "modelscope"

    assert (
        scoped_client.post(
            "/v1/cluster/system_settings/reset", headers=_auth_headers("reader")
        ).status_code
        == 403
    )
    response = scoped_client.post(
        "/v1/cluster/system_settings/reset", headers=_auth_headers("writer")
    )
    assert response.status_code == 200
    assert response.json()["download_source"] == "auto"


def test_put_rejects_oversized_integers_without_changing_settings(
    scoped_client: TestClient,
    store: SystemSettingsStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TestClient(scoped_client.app, raise_server_exceptions=False)
    apply = Mock()
    monkeypatch.setattr(store, "apply_to_environment", apply)
    path = "/v1/cluster/system_settings"
    writer = _auth_headers("writer")
    limit = 2**53 - 1
    fields = ("download_max_attempts", "model_download_workers")
    accepted = {**store.get_public(), **dict.fromkeys(fields, limit)}
    response = client.put(path, headers=writer, json=accepted)
    assert response.status_code == 200, response.text
    assert response.json() == accepted
    disk = Path(store.path).read_bytes()
    current = store.get()

    response = client.put(
        path, headers=writer, json={**accepted, **dict.fromkeys(fields, limit + 1)}
    )
    assert response.status_code == 422, response.text
    assert [error["loc"] for error in response.json()["detail"]] == [
        ["body", field] for field in fields
    ]
    assert store.get() == current
    assert Path(store.path).read_bytes() == disk
    apply.assert_called_once_with(current)
    scoped_client.app.state.api._get_supervisor_ref.assert_awaited_once()
    response = client.get(path, headers=_auth_headers("reader"))
    assert response.status_code == 200, response.text
    assert response.json() == accepted


def test_browser_round_trip_preserves_maximum_system_settings_integers(
    scoped_client: TestClient,
    store: SystemSettingsStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store, "apply_to_environment", Mock())
    schema = scoped_client.get("/openapi.json").json()
    properties = schema["components"]["schemas"]["SystemSettingsPayload"]["properties"]
    fields = ("download_max_attempts", "model_download_workers")
    description = properties[fields[0]]["description"]
    limit = int(description.removeprefix("Must be at most ").removesuffix("."))
    accepted = {**store.get_public(), **dict.fromkeys(fields, limit)}
    path = "/v1/cluster/system_settings"
    writer = _auth_headers("writer")
    scoped_client.put(path, headers=writer, json=accepted).raise_for_status()
    response = scoped_client.get(path, headers=_auth_headers("reader"))
    response.raise_for_status()

    # Model JavaScript's IEEE 754 parsing before re-encoding integer fields.
    settings = json.loads(response.content, parse_int=float)
    for field in fields:
        settings[field] = int(settings[field])
    settings["hub_detect_timeout"] = 4.5
    saved = scoped_client.put(path, headers=writer, json=settings)

    assert (saved.status_code, saved.json()) == (
        200,
        {**accepted, "hub_detect_timeout": 4.5},
    )


@pytest.mark.parametrize("field", ["download_max_attempts", "model_download_workers"])
def test_openapi_describes_exact_system_settings_integer_limit(
    scoped_client: TestClient, field: str
) -> None:
    schema = scoped_client.get("/openapi.json").json()
    properties = schema["components"]["schemas"]["SystemSettingsPayload"]["properties"]
    limit = 2**53 - 1
    assert (properties[field].get("maximum"), properties[field]["description"]) == (
        limit,
        f"Must be at most {limit}.",
    )


@pytest.mark.parametrize("operation", ["get", "reset"])
def test_hosted_settings_recovers_from_oversized_legacy_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scoped_client: TestClient,
    legacy_system_settings_store,
    settings_api_host,
    operation: str,
) -> None:
    settings_file = tmp_path / "legacy-settings.json"
    saved_token = "legacy-secret"
    document = {
        "version": 1,
        "settings": {
            "download_max_attempts": 2**64,
            "download_source": "modelscope",
            "model_download_workers": 6,
            "hf_endpoint": "https://mirror.example.com",
            "hf_token": saved_token,
            "pip_index_url": "https://pip.example.com/simple",
        },
        "assistant": {"enabled": True},
    }
    settings_file.write_text(json.dumps(document), encoding="utf-8")
    disk = settings_file.read_bytes()
    startup = {
        "XINFERENCE_DOWNLOAD_MAX_ATTEMPTS": "7",
        "XINFERENCE_MODEL_DOWNLOAD_WORKERS": str(2**53 if operation == "reset" else 2),
        "HF_TOKEN": "startup-secret" if operation == "reset" else "",
    }
    legacy_store = legacy_system_settings_store(str(settings_file), environ=startup)
    assert legacy_store.get().download_max_attempts == 2**64
    monkeypatch.setattr(legacy_store, "apply_to_environment", Mock())
    supervisor = SimpleNamespace(update_system_settings=AsyncMock())
    monkeypatch.setattr("xoscar.actor_ref", AsyncMock(return_value=supervisor))
    scoped_client.app.state.system_settings_store = SystemSettingsStore(
        str(settings_file), environ=startup
    )

    path = "/v1/cluster/system_settings"
    writer = _auth_headers("writer")
    with settings_api_host(legacy_store):
        client = TestClient(scoped_client.app, raise_server_exceptions=False)
        if operation == "get":
            expected = {**legacy_store.get_public(), "download_max_attempts": 3}
            response = client.get(path, headers=_auth_headers("reader"))
        else:
            expected = {
                **legacy_store.public_dict(legacy_store.get_startup()),
                "model_download_workers": 2,
            }
            response = client.post(f"{path}/reset", headers=writer)
        assert response.status_code == 200, response.text
        settings = response.json()

        if operation == "get":
            rejected = client.put(
                path, headers=writer, json={**settings, "download_max_attempts": 2**64}
            )
            assert rejected.status_code == 422, rejected.text
            assert settings_file.read_bytes() == disk
            supervisor.update_system_settings.assert_not_awaited()

            saved = client.put(
                path, headers=writer, json={**settings, "hub_detect_timeout": 4.5}
            )
            expected_update = {**expected, "hub_detect_timeout": 4.5}
            assert (
                settings,
                saved.status_code,
                saved.json(),
                json.loads(settings_file.read_bytes()),
            ) == (
                expected,
                200,
                expected_update,
                {**document, "settings": {**expected_update, "hf_token": saved_token}},
            )
        else:
            assert settings == expected
            assert json.loads(settings_file.read_bytes()) == {
                **document,
                "settings": {},
            }
            supervisor.update_system_settings.assert_awaited_once_with(
                legacy_store.get_startup().to_dict()
            )


@pytest.mark.asyncio
async def test_get_returns_full_masked_settings(mock_request):
    response = await system_settings.get_system_settings(request=mock_request)

    assert response.status_code == 200
    assert _json_body(response) == {
        "download_source": "auto",
        "hf_endpoint": "",
        "hf_token": "hf_a********5678",
        "pip_index_url": "",
        "download_max_attempts": 3,
        "hub_detect_timeout": 3.0,
        "model_download_workers": 2,
    }


@pytest.mark.asyncio
async def test_put_full_get_payload_preserves_token(mock_request, store):
    current = _json_body(
        await system_settings.get_system_settings(request=mock_request)
    )
    current["download_source"] = "modelscope"
    current["download_max_attempts"] = 5
    body = system_settings.SystemSettingsPayload(**current)

    response = await system_settings.update_system_settings(
        request=mock_request, body=body
    )

    assert response.status_code == 200
    assert _json_body(response)["hf_token"] == "hf_a********5678"
    assert store.get().hf_token == "hf_abcdefgh12345678"
    assert store.get().download_source == "modelscope"
    assert store.get().download_max_attempts == 5
    supervisor_ref = mock_request.app.state.api._get_supervisor_ref.return_value
    supervisor_ref.update_system_settings.assert_awaited_once_with(
        store.get().to_dict()
    )


@pytest.mark.parametrize("download_source", ["openmind_hub", "csghub"])
def test_payload_accepts_existing_download_sources(store, download_source):
    payload = store.get_public()
    payload["download_source"] = download_source

    body = system_settings.SystemSettingsPayload(**payload)

    assert body.download_source == download_source


@pytest.mark.asyncio
async def test_put_replaces_and_clears_token(mock_request, store):
    payload = store.get_public()
    payload["hf_token"] = "hf_newtoken12345678"
    response = await system_settings.update_system_settings(
        request=mock_request,
        body=system_settings.SystemSettingsPayload(**payload),
    )
    assert _json_body(response)["hf_token"] == "hf_n********5678"
    assert store.get().hf_token == "hf_newtoken12345678"

    payload = _json_body(response)
    payload["hf_token"] = ""
    await system_settings.update_system_settings(
        request=mock_request,
        body=system_settings.SystemSettingsPayload(**payload),
    )
    assert store.get().hf_token == ""


@pytest.mark.asyncio
async def test_reset_returns_startup_settings(mock_request, store):
    payload = store.get_public()
    payload["download_source"] = "huggingface"
    store.save_public(payload)

    response = await system_settings.reset_system_settings(request=mock_request)

    assert response.status_code == 200
    restored = _json_body(response)
    assert restored["download_source"] == "auto"
    assert restored["hf_token"] == "hf_a********5678"
    supervisor_ref = mock_request.app.state.api._get_supervisor_ref.return_value
    supervisor_ref.update_system_settings.assert_awaited_once_with(
        store.get_startup().to_dict()
    )
