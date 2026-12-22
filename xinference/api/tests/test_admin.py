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

"""Unit tests for admin router handlers."""

import asyncio
import json
from contextlib import AsyncExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import APIRouter, FastAPI, HTTPException, Request
from xoscar.backends.message import ErrorMessage

from xinference.api.routers import admin, models
from xinference.core.supervisor import SupervisorActor
from xinference.core.tests.test_cache_removal import cache_cluster as cache_cluster
from xinference.core.virtual_env_manager import VirtualEnvConflictError


def _json_body(response):
    return json.loads(response.body.decode())


def _request(request_id: str = "http-request-id") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/v1/requests/req-123/progress",
            "headers": [(b"x-request-id", request_id.encode())],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )


@pytest.fixture
def mock_supervisor():
    supervisor = AsyncMock()
    supervisor.get_status = AsyncMock(return_value={"running_models": 0})
    supervisor.get_cluster_device_info = AsyncMock(
        return_value={"devices": [], "workers": []}
    )
    supervisor.get_devices_count = AsyncMock(return_value={"cpu": 8, "gpu": 0})
    supervisor.get_workers_info = AsyncMock(return_value=[])
    supervisor.get_supervisor_info = AsyncMock(
        return_value={"supervisor_address": "127.0.0.1:9999"}
    )
    supervisor.abort_cluster = AsyncMock(return_value=True)
    supervisor.list_cached_models = AsyncMock(return_value=[])
    supervisor.cache_builtin_model = AsyncMock(
        return_value={"cache_uid": "cache-1", "model_name": "qwen"}
    )
    supervisor.get_cache_builtin_model_progress_details = AsyncMock(
        return_value={"progress": 0.5, "stage": "downloading"}
    )
    supervisor.cancel_cache_builtin_model = AsyncMock()
    supervisor.delete_cache_builtin_model = AsyncMock(
        return_value={"removed_bytes": 1024}
    )
    supervisor.pause_cache_builtin_model = AsyncMock(
        return_value={"cache_uid": "cache-1", "status": "paused"}
    )
    supervisor.resume_cache_builtin_model = AsyncMock(
        return_value={"cache_uid": "cache-1", "status": "resuming"}
    )
    supervisor.list_model_downloads = AsyncMock(return_value=[])
    supervisor.list_deletable_models = AsyncMock(return_value=[])
    supervisor.confirm_and_remove_model = AsyncMock(return_value=True)
    supervisor.list_virtual_envs = AsyncMock(return_value=[])
    supervisor.list_virtual_env_packages = AsyncMock(return_value={"packages": []})
    supervisor.remove_virtual_env = AsyncMock(return_value=True)
    supervisor.get_progress_snapshot = AsyncMock(return_value={"progress": 0.5})
    return supervisor


@pytest.fixture
def mock_api(mock_supervisor):
    api = MagicMock()
    api._supervisor_address = "127.0.0.1:9999"
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    api._auth_service = MagicMock()
    api._auth_service.generate_token_for_user = MagicMock(
        return_value={"access_token": "test-token", "token_type": "bearer"}
    )
    api.is_authenticated = MagicMock(return_value=False)
    return api


@pytest.mark.asyncio
async def test_get_status_returns_200_and_data(mock_api, mock_supervisor):
    mock_supervisor.get_status.return_value = {"running_models": 2}
    response = await admin.get_status(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == {"running_models": 2}


@pytest.mark.asyncio
async def test_get_status_raises_500_on_supervisor_error(mock_api, mock_supervisor):
    mock_supervisor.get_status.side_effect = RuntimeError("supervisor down")
    with pytest.raises(HTTPException) as exc_info:
        await admin.get_status(api=mock_api)
    assert exc_info.value.status_code == 500
    assert "supervisor down" in exc_info.value.detail


@pytest.mark.asyncio
async def test_get_address_returns_supervisor_address(mock_api):
    mock_api._supervisor_address = "10.0.0.1:12345"
    response = await admin.get_address(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == "10.0.0.1:12345"


@pytest.mark.asyncio
async def test_get_cluster_version_returns_version():
    response = await admin.get_cluster_version()
    assert response.status_code == 200
    data = _json_body(response)
    assert "version" in data or "git" in data or len(data) >= 1


@pytest.mark.asyncio
async def test_get_cluster_version_full_revisionid():
    import re

    from xinference import __version__

    response = await admin.get_cluster_version()
    assert response.status_code == 200
    data = _json_body(response)
    assert data["version"] == __version__
    try:
        from xinference._commit import full_revisionid
    except ImportError:
        pytest.skip("no build-time commit metadata (plain source tree)")
    # normal VCS builds must expose the full 40-character SHA, matching the
    # versioneer-era full-revisionid contract
    assert data["full-revisionid"] == full_revisionid
    assert re.fullmatch(r"[0-9a-f]{40}", data["full-revisionid"])


@pytest.mark.asyncio
async def test_is_cluster_authenticated_returns_auth_flag(mock_api):
    mock_api.is_authenticated.return_value = True
    response = await admin.is_cluster_authenticated(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == {"auth": True}

    mock_api.is_authenticated.return_value = False
    response = await admin.is_cluster_authenticated(api=mock_api)
    assert _json_body(response) == {"auth": False}


@pytest.mark.parametrize("is_auth", [False, True])
def test_cache_model_reuses_launch_model_permission(is_auth):
    def capture_routes(register_routes):
        captured = {}

        def add_api_route(path, endpoint, methods=None, **kwargs):
            captured[(path, tuple(methods or []))] = kwargs

        api = MagicMock()
        api._router.add_api_route.side_effect = add_api_route
        api._auth_service = MagicMock()
        api.is_authenticated.return_value = is_auth
        register_routes(api)
        return captured

    model_routes = capture_routes(models.register_routes)
    admin_routes = capture_routes(admin.register_routes)
    launch_dependencies = model_routes[("/v1/models", ("POST",))]["dependencies"]
    cache_dependencies = admin_routes[("/v1/cache/models", ("POST",))]["dependencies"]
    download_delete_dependencies = admin_routes[
        ("/v1/downloads/{cache_uid}", ("DELETE",))
    ]["dependencies"]

    if not is_auth:
        assert launch_dependencies is None
        assert cache_dependencies is None
        assert download_delete_dependencies is None
        return

    assert launch_dependencies[0].scopes == ["models:write"]
    assert cache_dependencies[0].scopes == launch_dependencies[0].scopes
    assert download_delete_dependencies[0].scopes == ["cache:delete"]


@pytest.mark.asyncio
async def test_get_cluster_device_info_returns_data(mock_api, mock_supervisor):
    mock_supervisor.get_cluster_device_info.return_value = {
        "devices": ["gpu-0"],
        "workers": [{"ip": "127.0.0.1"}],
    }
    response = await admin.get_cluster_device_info(
        api=mock_api, detailed=True, include_routers=True
    )
    assert response.status_code == 200
    data = _json_body(response)
    assert data["devices"] == ["gpu-0"]
    mock_supervisor.get_cluster_device_info.assert_called_once_with(
        detailed=True, include_routers=True
    )


@pytest.mark.asyncio
async def test_get_devices_count_returns_data(mock_api, mock_supervisor):
    mock_supervisor.get_devices_count.return_value = {"cpu": 16, "gpu": 2}
    response = await admin.get_devices_count(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == {"cpu": 16, "gpu": 2}


@pytest.mark.asyncio
async def test_get_workers_info_returns_data(mock_api, mock_supervisor):
    mock_supervisor.get_workers_info.return_value = [
        {"worker_id": "w1", "status": "running"}
    ]
    response = await admin.get_workers_info(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == [{"worker_id": "w1", "status": "running"}]


@pytest.mark.asyncio
async def test_get_supervisor_info_returns_data(mock_api, mock_supervisor):
    mock_supervisor.get_supervisor_info.return_value = {"address": "0.0.0.0"}
    response = await admin.get_supervisor_info(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == {"address": "0.0.0.0"}


@pytest.mark.asyncio
async def test_abort_cluster_returns_result_and_does_not_kill_in_test(
    mock_api, mock_supervisor
):
    mock_supervisor.abort_cluster.return_value = True
    with patch("xinference.api.routers.admin.os.kill", MagicMock()):
        response = await admin.abort_cluster(api=mock_api)
    assert response.status_code == 200
    assert _json_body(response) == {"result": True}


@pytest.mark.asyncio
async def test_list_cached_models_returns_list(mock_api, mock_supervisor):
    known = {
        "model_name": "qwen",
        "model_type": "LLM",
        "model_engine": ["vLLM"],
        "path": "/models/qwen-pytorch",
    }
    legacy = {"model_name": "qwen", "path": "/models/qwen-gguf"}
    mock_supervisor.list_cached_models.return_value = [known, legacy]
    response = await admin.list_cached_models(
        api=mock_api, model_name="qwen", worker_ip=None
    )
    assert response.status_code == 200
    assert _json_body(response) == {
        "list": [known, {**legacy, "model_type": None, "model_engine": None}]
    }
    assert "model_type" not in legacy
    assert "model_engine" not in legacy
    mock_supervisor.list_cached_models.assert_called_once_with("qwen", None)


@pytest.mark.asyncio
async def test_cache_model_forwards_only_download_inputs(mock_api, mock_supervisor):
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "cache_uid": "cache-1",
            "model_name": "qwen",
            "model_type": "LLM",
            "model_engine": "transformers",
            "model_format": "pytorch",
            "quantization": "none",
            "n_gpu": 2,
            "replica": 3,
            "enable_mtp": True,
            "draft_quantization": "q4_k_m",
        }
    )

    response = await admin.cache_model(request=request, api=mock_api)

    assert response.status_code == 200
    assert _json_body(response)["cache_uid"] == "cache-1"
    call_kwargs = mock_supervisor.cache_builtin_model.await_args.kwargs
    assert "n_gpu" not in call_kwargs
    assert "replica" not in call_kwargs
    assert call_kwargs["enable_mtp"] is True
    assert call_kwargs["draft_quantization"] == "q4_k_m"


@pytest.mark.parametrize(
    ("internal_key", "value"),
    [
        ("_resume", True),
        ("_download_repositories", [{"path": "/tmp/client-controlled"}]),
    ],
)
@pytest.mark.asyncio
async def test_cache_model_rejects_internal_fields(
    mock_api, mock_supervisor, internal_key, value
):
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "model_name": "qwen",
            "model_type": "LLM",
            "model_engine": "transformers",
            internal_key: value,
        }
    )

    with pytest.raises(HTTPException) as exc_info:
        await admin.cache_model(request=request, api=mock_api)

    assert exc_info.value.status_code == 400
    assert internal_key in exc_info.value.detail
    mock_supervisor.cache_builtin_model.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_model_progress_and_cancel(mock_api, mock_supervisor):
    response = await admin.get_cache_model_progress(cache_uid="cache-1", api=mock_api)
    assert _json_body(response) == {"progress": 0.5, "stage": "downloading"}

    cancel_response = await admin.cancel_cache_model(cache_uid="cache-1", api=mock_api)
    assert cancel_response.status_code == 200
    mock_supervisor.cancel_cache_builtin_model.assert_awaited_once_with("cache-1")

    delete_response = await admin.delete_cache_download(
        cache_uid="cache-1", api=mock_api
    )
    assert _json_body(delete_response) == {"removed_bytes": 1024}
    mock_supervisor.delete_cache_builtin_model.assert_awaited_once_with("cache-1")


@pytest.mark.asyncio
async def test_list_model_downloads_returns_list(mock_api, mock_supervisor):
    downloads = [{"model_uid": "qwen", "stage": "downloading"}]
    mock_supervisor.list_model_downloads.return_value = downloads

    response = await admin.list_model_downloads(api=mock_api)

    assert response.status_code == 200
    assert _json_body(response) == {"list": downloads}
    mock_supervisor.list_model_downloads.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_pause_and_resume_cache_model(mock_api, mock_supervisor):
    pause_response = await admin.pause_cache_model(cache_uid="cache-1", api=mock_api)
    assert _json_body(pause_response)["status"] == "paused"
    mock_supervisor.pause_cache_builtin_model.assert_awaited_once_with("cache-1")

    resume_response = await admin.resume_cache_model(cache_uid="cache-1", api=mock_api)
    assert _json_body(resume_response)["status"] == "resuming"
    mock_supervisor.resume_cache_builtin_model.assert_awaited_once_with("cache-1")


@pytest.mark.asyncio
async def test_list_model_files_returns_paths(mock_api, mock_supervisor):
    mock_supervisor.list_deletable_models.return_value = ["/path/a", "/path/b"]
    response = await admin.list_model_files(
        api=mock_api,
        model_version="1.0",
        worker_ip="10.0.0.1",
    )
    assert response.status_code == 200
    data = _json_body(response)
    assert data["model_version"] == "1.0"
    assert data["worker_ip"] == "10.0.0.1"
    assert data["paths"] == ["/path/a", "/path/b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [True, False])
async def test_confirm_and_remove_model_returns_result(
    mock_api, mock_supervisor, result
):
    mock_supervisor.confirm_and_remove_model.return_value = result
    response = await admin.confirm_and_remove_model(
        api=mock_api, model_version="1.0", worker_ip=None
    )
    assert response.status_code == 200
    assert _json_body(response) == {"result": result}


@pytest.mark.asyncio
async def test_list_virtual_envs_returns_list(mock_api, mock_supervisor):
    mock_supervisor.list_virtual_envs.return_value = [{"name": "venv1"}]
    response = await admin.list_virtual_envs(
        api=mock_api,
        model_name="qwen",
        model_engine="vllm",
        worker_ip=None,
    )
    assert response.status_code == 200
    assert _json_body(response) == {"list": [{"name": "venv1"}]}
    mock_supervisor.list_virtual_envs.assert_called_once_with("qwen", "vllm", None)


@pytest.mark.asyncio
async def test_list_virtual_env_packages_forwards_exact_environment(
    mock_api, mock_supervisor
):
    mock_supervisor.list_virtual_env_packages.return_value = {
        "packages": [{"name": "vllm", "version": "0.11.2", "size_bytes": 1024}]
    }

    response = await admin.list_virtual_env_packages(
        api=mock_api,
        model_name="Qwen3",
        model_engine="vllm",
        python_version="3.12",
        worker_ip="10.0.0.1",
    )

    assert response.status_code == 200
    assert _json_body(response)["packages"][0]["name"] == "vllm"
    mock_supervisor.list_virtual_env_packages.assert_awaited_once_with(
        "Qwen3", "vllm", "3.12", "10.0.0.1"
    )


@pytest.mark.asyncio
async def test_list_virtual_env_packages_returns_404_for_missing_environment(
    mock_api, mock_supervisor
):
    mock_supervisor.list_virtual_env_packages.side_effect = ValueError(
        "Virtual environment not found"
    )

    with pytest.raises(HTTPException) as exc_info:
        await admin.list_virtual_env_packages(
            api=mock_api,
            model_name="Qwen3",
            model_engine="vllm",
            python_version="3.12",
            worker_ip="10.0.0.1",
        )

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_remove_virtual_env_requires_model_name(mock_api):
    with pytest.raises(HTTPException) as exc_info:
        await admin.remove_virtual_env(
            api=mock_api,
            model_name=None,
            model_engine=None,
            python_version=None,
            worker_ip=None,
        )
    assert exc_info.value.status_code == 400
    assert "model_name" in exc_info.value.detail


@pytest.mark.asyncio
async def test_remove_virtual_env_returns_result(mock_api, mock_supervisor):
    mock_supervisor.remove_virtual_env.return_value = True
    response = await admin.remove_virtual_env(
        api=mock_api,
        model_name="qwen",
        model_engine=None,
        python_version=None,
        worker_ip=None,
    )
    assert response.status_code == 200
    assert _json_body(response) == {"result": True}


@pytest.mark.asyncio
async def test_remove_virtual_env_returns_conflict_for_active_model(
    mock_api, mock_supervisor
):
    mock_supervisor.remove_virtual_env.side_effect = VirtualEnvConflictError(
        "environment is used by qwen-rep0"
    )

    with pytest.raises(HTTPException) as exc_info:
        await admin.remove_virtual_env(
            api=mock_api,
            model_name="Qwen3.8-Flash-Next",
            model_engine="vllm",
            python_version="3.12",
            worker_ip=None,
        )

    assert exc_info.value.status_code == 409
    assert "qwen-rep0" in exc_info.value.detail


@pytest.mark.asyncio
async def test_get_progress_returns_progress(mock_api, mock_supervisor):
    snapshot = {
        "progress": 0.75,
        "elapsed_seconds": 30.0,
        "eta_seconds": 10.0,
    }
    mock_supervisor.get_progress_snapshot.return_value = snapshot
    response = await admin.get_progress(
        request=_request(), request_id="req-123", api=mock_api
    )
    assert response.status_code == 200
    assert _json_body(response) == snapshot
    mock_supervisor.get_progress_snapshot.assert_called_once()
    args, kwargs = mock_supervisor.get_progress_snapshot.call_args
    assert args == ("req-123",)
    metadata = kwargs["__xinf_rpc_metadata__"]
    assert metadata["correlation_id"] == "http-request-id"
    assert metadata["operation_request_id"] == "req-123"


@pytest.mark.asyncio
async def test_get_progress_returns_404_for_unknown_request(mock_api, mock_supervisor):
    mock_supervisor.get_progress_snapshot.side_effect = KeyError("req-missing")
    with pytest.raises(HTTPException) as exc_info:
        await admin.get_progress(
            request=_request(), request_id="req-missing", api=mock_api
        )
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Request operation req-missing not found"


_CACHE_OPERATIONS = [
    ("cancel_cache_model", "cancel_cache_builtin_model", "is not running"),
    ("delete_cache_download", "delete_cache_builtin_model", "does not exist"),
    ("pause_cache_model", "pause_cache_builtin_model", "does not exist"),
    ("resume_cache_model", "resume_cache_builtin_model", "does not exist"),
]
_CACHE_ROUTES = [
    ("cancel_cache_builtin_model", "POST", "/v1/cache/models/{uid}/cancel"),
    ("delete_cache_builtin_model", "DELETE", "/v1/downloads/{uid}"),
    ("pause_cache_builtin_model", "POST", "/v1/downloads/{uid}/pause"),
    ("resume_cache_builtin_model", "POST", "/v1/downloads/{uid}/resume"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler,method_name,suffix", _CACHE_OPERATIONS)
async def test_cache_operations_return_404_for_unknown_uid(
    mock_api, mock_supervisor, handler, method_name, suffix
):
    # The Supervisor keeps raising the built-in RuntimeError (see the RPC
    # tests below); the REST layer matches its message for the requested UID.
    getattr(mock_supervisor, method_name).side_effect = RuntimeError(
        f"Cache operation cache-missing {suffix}"
    )
    with pytest.raises(HTTPException) as exc_info:
        await getattr(admin, handler)(cache_uid="cache-missing", api=mock_api)
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Cache operation cache-missing not found"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler,method_name,error",
    [
        (
            "cancel_cache_model",
            "cancel_cache_builtin_model",
            RuntimeError("Cache operation cache-missing is still running"),
        ),
        (
            "delete_cache_download",
            "delete_cache_builtin_model",
            RuntimeError("Cache operation other does not exist"),
        ),
        (
            "pause_cache_model",
            "pause_cache_builtin_model",
            RuntimeError(
                "Cache operation cache-missing cannot be paused from state paused"
            ),
        ),
        (
            "resume_cache_model",
            "resume_cache_builtin_model",
            RuntimeError("Cache operation cache-missing has no resume payload"),
        ),
    ],
)
async def test_cache_operation_conflicts_still_return_409(
    mock_api, mock_supervisor, handler, method_name, error
):
    getattr(mock_supervisor, method_name).side_effect = error
    with pytest.raises(HTTPException) as exc_info:
        await getattr(admin, handler)(cache_uid="cache-missing", api=mock_api)
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == str(error)


def _empty_supervisor() -> SupervisorActor:
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._download_task_store = MagicMock()
    supervisor._download_task_store.get.return_value = None
    supervisor._download_task_store.delete.return_value = False
    supervisor._cache_uid_to_worker = {}
    supervisor._cache_uid_to_task = {}
    supervisor._cache_cancel_requested = set()
    return supervisor


def _supervisor_over_rpc(supervisor: SupervisorActor) -> SimpleNamespace:
    """Call the real Supervisor methods and re-raise their errors the way xoscar
    delivers them to the API process (``ErrorMessage.as_instanceof_cause``)."""

    async def call(method_name: str, cache_uid: str):
        try:
            await getattr(SupervisorActor, method_name)(supervisor, cache_uid)
        except Exception as exc:
            raise ErrorMessage(
                address="127.0.0.1:9999",
                pid=1234,
                error_type=type(exc),
                error=exc,
            ).as_instanceof_cause() from exc

    return SimpleNamespace(
        **{method: partial(call, method) for method, _, _ in _CACHE_ROUTES}
    )


@pytest.fixture
def cache_api_client(mock_supervisor):
    api = MagicMock()
    api._auth_service = None
    api.is_authenticated = MagicMock(return_value=False)
    api._router = APIRouter()
    api._get_supervisor_ref = AsyncMock(return_value=mock_supervisor)
    admin.register_routes(api)
    app = FastAPI()
    app.include_router(api._router)
    app.state.api = api
    return api, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name,http_method,route", _CACHE_ROUTES)
async def test_missing_cache_operation_over_rpc_returns_404(
    method_name, http_method, route, cache_api_client
):
    # A SupervisorGateway from an older release cannot deserialize a custom
    # exception class during a rolling upgrade, so the Supervisor must keep
    # raising the built-in RuntimeError with its original message.
    api, client = cache_api_client
    api._get_supervisor_ref = AsyncMock(
        return_value=_supervisor_over_rpc(_empty_supervisor())
    )
    async with client:
        response = await client.request(http_method, route.format(uid="cache-missing"))
    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "Cache operation cache-missing not found"}


@pytest.mark.asyncio
async def test_cache_state_conflict_over_rpc_returns_409(cache_api_client):
    api, client = cache_api_client
    supervisor = _empty_supervisor()
    supervisor._download_task_store.get.return_value = {
        "cache_uid": "cache-conflict",
        "status": "paused",
    }
    api._get_supervisor_ref = AsyncMock(return_value=_supervisor_over_rpc(supervisor))
    async with client:
        response = await client.post("/v1/downloads/cache-conflict/pause")
    assert response.status_code == 409, response.text
    assert response.json()["detail"].endswith(
        "Cache operation cache-conflict cannot be paused from state paused"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,kind",
    [
        ("get", "API relaunch"),
        ("supervisor-get", "Supervisor relaunch"),
    ],
)
async def test_get_service_relaunch_404_hides_key_error_repr(command, kind):
    with patch(
        "xinference.deploy.api_host.host_request",
        new=AsyncMock(side_effect=KeyError("missing")),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await admin._get_service_relaunch("missing", command)
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == f"{kind} operation missing not found"


@pytest.mark.asyncio
async def test_list_audit_filter_options_from_file(tmp_path, monkeypatch):
    to_thread = AsyncMock(wraps=admin.asyncio.to_thread)
    monkeypatch.setattr(admin.asyncio, "to_thread", to_thread)
    audit_entries = [
        {
            "@timestamp": "2026-08-03T08:24:16+00:00",
            "user": "zoe",
            "api_key_name": "robot",
            "model_id": "sense-voice",
            "model_name": "SenseVoiceSmall",
            "client_ip": "192.168.1.10",
        },
        {
            "@timestamp": "2026-08-03T08:25:16+00:00",
            "user": "Admin",
            "api_key_name": "assistant",
            "model_id": "qwen",
            "model_name": "Qwen3",
            "client_ip": "10.0.0.2",
        },
    ]
    (tmp_path / "audit.log").write_text(
        "\n".join(
            [
                json.dumps(audit_entries[0]),
                "null",
                "[1, 2]",
                json.dumps(audit_entries[1]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("xinference.constants.XINFERENCE_LOG_DIR", str(tmp_path))

    response = await admin._list_audit_filter_options_from_file(
        time_from="", time_to=""
    )

    assert _json_body(response) == {
        "user": ["Admin", "zoe"],
        "api_key_name": ["assistant", "robot"],
        "model_id": ["qwen", "sense-voice"],
        "model_name": ["Qwen3", "SenseVoiceSmall"],
        "client_ip": ["10.0.0.2", "192.168.1.10"],
    }
    to_thread.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_audit_filter_options_from_file_is_bounded_and_sorted(
    tmp_path, monkeypatch
):
    entries = [
        json.dumps({"user": f"user-{index:03d}"})
        for index in reversed(range(admin._AUDIT_FILTER_OPTION_LIMIT + 100))
    ]
    (tmp_path / "audit.log").write_text("\n".join(entries) + "\n", encoding="utf-8")
    monkeypatch.setattr("xinference.constants.XINFERENCE_LOG_DIR", str(tmp_path))

    response = await admin._list_audit_filter_options_from_file(
        time_from="", time_to=""
    )

    users = _json_body(response)["user"]
    assert len(users) == admin._AUDIT_FILTER_OPTION_LIMIT
    assert users == [
        f"user-{index:03d}" for index in range(admin._AUDIT_FILTER_OPTION_LIMIT)
    ]


def _audit_field_caps(direct_indices=(), keyword_indices=()):
    all_indices = [*direct_indices, *keyword_indices]
    fields = {}
    for field_name in admin._AUDIT_TEXT_FILTER_FIELDS:
        base_capabilities = {}
        if direct_indices:
            base_capabilities["keyword"] = {
                "aggregatable": True,
                "indices": list(direct_indices),
            }
        if keyword_indices:
            base_capabilities["text"] = {
                "aggregatable": False,
                "indices": list(keyword_indices),
            }
        fields[field_name] = base_capabilities
        if keyword_indices:
            fields[f"{field_name}.keyword"] = {
                "keyword": {
                    "aggregatable": True,
                    "indices": list(keyword_indices),
                }
            }
    return {"indices": all_indices, "fields": fields}


@pytest.mark.asyncio
async def test_list_audit_filter_options_from_elasticsearch(monkeypatch):
    captured = []
    responses = [
        _audit_field_caps(direct_indices=("audit-direct",)),
        {
            "aggregations": {
                field_name: {"buckets": [{"key": f"{field_name}-value"}]}
                for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
            }
        },
    ]

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return responses.pop(0)

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured.append({"url": url, "body": json})
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    response = await admin.list_audit_filter_options(time_from="now-6h", time_to="now")

    assert _json_body(response) == {
        field_name: [f"{field_name}-value"]
        for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
    }
    assert captured[0]["url"].startswith(
        "http://elasticsearch:9200/xinference-audit-*/_field_caps?"
    )
    assert captured[0]["body"] is None
    assert captured[1] == {
        "url": "http://elasticsearch:9200/audit-direct/_search",
        "body": {
            "size": 0,
            "query": {"range": {"@timestamp": {"gte": "now-6h", "lte": "now"}}},
            "aggs": {
                field_name: {
                    "terms": {
                        "field": field_name,
                        "size": admin._AUDIT_FILTER_OPTION_LIMIT,
                    }
                }
                for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
            },
        },
    }


@pytest.mark.asyncio
async def test_list_audit_filter_options_merges_mixed_mapping_indices(monkeypatch):
    captured = []
    responses = [
        _audit_field_caps(
            direct_indices=("audit-direct",), keyword_indices=("audit-dynamic",)
        ),
        {
            "aggregations": {
                field_name: {"buckets": [{"key": "common"}, {"key": "recent-direct"}]}
                for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
            }
        },
        {
            "aggregations": {
                field_name: {"buckets": [{"key": "common"}, {"key": "legacy-dynamic"}]}
                for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
            }
        },
    ]

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return responses.pop(0)

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured.append({"url": url, "body": json})
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    response = await admin.list_audit_filter_options()

    assert _json_body(response) == {
        field_name: ["common", "legacy-dynamic", "recent-direct"]
        for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
    }
    assert [request["url"] for request in captured[1:]] == [
        "http://elasticsearch:9200/audit-direct/_search",
        "http://elasticsearch:9200/audit-dynamic/_search",
    ]
    assert captured[1]["body"]["aggs"] == {
        field_name: {
            "terms": {
                "field": field_name,
                "size": admin._AUDIT_FILTER_OPTION_LIMIT,
            }
        }
        for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
    }
    assert captured[2]["body"]["aggs"] == {
        field_name: {
            "terms": {
                "field": f"{field_name}.keyword",
                "size": admin._AUDIT_FILTER_OPTION_LIMIT,
            }
        }
        for field_name in admin._AUDIT_TEXT_FILTER_FIELDS
    }


@pytest.mark.asyncio
async def test_list_audit_filter_options_returns_502_when_field_caps_fails(monkeypatch):
    captured_urls = []

    class FakeResponse:
        status = 503

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def text(self):
            return '{"error":{"reason":"all shards failed"}}'

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured_urls.append(url)
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    with pytest.raises(HTTPException) as exc_info:
        await admin.list_audit_filter_options()

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Elasticsearch query failed"
    assert len(captured_urls) == 1


@pytest.mark.asyncio
async def test_list_audit_filter_options_returns_502_when_group_search_fails(
    monkeypatch,
):
    captured_urls = []
    responses = [
        (200, "", _audit_field_caps(direct_indices=("audit-direct",))),
        (503, '{"error":{"reason":"all shards failed"}}', {}),
    ]

    class FakeResponse:
        def __init__(self, status, text, data):
            self.status = status
            self._text = text
            self._data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def text(self):
            return self._text

        async def json(self):
            return self._data

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured_urls.append(url)
            return FakeResponse(*responses.pop(0))

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    with pytest.raises(HTTPException) as exc_info:
        await admin.list_audit_filter_options()

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Elasticsearch query failed"
    assert len(captured_urls) == 2
    assert captured_urls[1] == "http://elasticsearch:9200/audit-direct/_search"


@pytest.mark.asyncio
async def test_list_log_nodes_prefers_address_and_returns_structured_roles(monkeypatch):
    captured = []
    buckets = [
        {
            "key": "supervisor-a",
            "latest_identity": {
                "hits": {
                    "hits": [
                        {"_source": {"node_role": "supervisor"}},
                    ]
                }
            },
        },
        {
            "key": "worker-a",
            "latest_identity": {
                "hits": {
                    "hits": [
                        {"_source": {"message": "no role in latest log"}},
                        {"_source": {"role": "WORKER"}},
                    ]
                }
            },
        },
        {
            "key": "local-a",
            "latest_identity": {
                "hits": {"hits": [{"_source": {"log_type": "local_log"}}]}
            },
        },
        {
            "key": "unclassified-a",
            "latest_identity": {"hits": {"hits": [{"_source": {"role": "scheduler"}}]}},
        },
    ]

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {"aggregations": {"nodes": {"buckets": buckets}}}

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured.append({"url": url, "body": json})
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    response = await admin.list_log_nodes()

    assert _json_body(response) == {
        "nodes": ["supervisor-a", "worker-a", "local-a", "unclassified-a"],
        "node_field": "address",
        "node_roles": {
            "supervisor-a": "supervisor",
            "worker-a": "worker",
            "local-a": "local",
        },
    }
    assert captured[0]["body"]["aggs"]["nodes"] == {
        "terms": {"field": "address", "size": 200},
        "aggs": {
            "latest_identity": {
                "top_hits": {
                    "size": 5,
                    "sort": [{"@timestamp": {"order": "desc"}}],
                    "_source": {"includes": ["node_role", "role", "log_type"]},
                }
            }
        },
    }


@pytest.mark.asyncio
async def test_list_log_nodes_falls_back_to_address_keyword_field(monkeypatch):
    captured = []
    responses = [
        (400, {}),
        (
            200,
            {
                "aggregations": {
                    "nodes": {
                        "buckets": [
                            {
                                "key": "worker-b",
                                "latest_identity": {
                                    "hits": {
                                        "hits": [{"_source": {"node_role": "worker"}}]
                                    }
                                },
                            }
                        ]
                    }
                }
            },
        ),
    ]

    class FakeResponse:
        def __init__(self, status, data):
            self.status = status
            self._data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return self._data

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured.append(json)
            return FakeResponse(*responses.pop(0))

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    response = await admin.list_log_nodes()

    assert _json_body(response) == {
        "nodes": ["worker-b"],
        "node_field": "address.keyword",
        "node_roles": {"worker-b": "worker"},
    }
    assert [body["aggs"]["nodes"]["terms"]["field"] for body in captured] == [
        "address",
        "address.keyword",
    ]


@pytest.mark.asyncio
async def test_list_log_nodes_falls_back_to_legacy_node_when_address_is_empty(
    monkeypatch,
):
    captured = []
    responses = [
        (200, {"aggregations": {"nodes": {"buckets": []}}}),
        (400, {}),
        (
            200,
            {
                "aggregations": {
                    "nodes": {
                        "buckets": [
                            {
                                "key": "legacy-worker",
                                "latest_identity": {
                                    "hits": {"hits": [{"_source": {"role": "worker"}}]}
                                },
                            }
                        ]
                    }
                }
            },
        ),
    ]

    class FakeResponse:
        def __init__(self, status, data):
            self.status = status
            self._data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return self._data

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, headers, json=None):
            captured.append(json)
            return FakeResponse(*responses.pop(0))

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin.aiohttp, "ClientSession", FakeClientSession)

    response = await admin.list_log_nodes()

    assert _json_body(response) == {
        "nodes": ["legacy-worker"],
        "node_field": "node",
        "node_roles": {"legacy-worker": "worker"},
    }
    assert [body["aggs"]["nodes"]["terms"]["field"] for body in captured] == [
        "address",
        "address.keyword",
        "node",
    ]


def test_normalize_log_node_field_accepts_only_supported_fields():
    for field in ("address", "address.keyword", "node", "node.keyword"):
        assert admin._normalize_log_node_field(field) == field
    assert admin._normalize_log_node_field("host.name") == "node"


@pytest.mark.asyncio
async def test_search_logs_keeps_physical_node_filters_with_address_aggregation(
    monkeypatch,
):
    search_page = AsyncMock(return_value=([], 0))
    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setattr(admin, "_search_es_page", search_page)

    await admin.search_logs(
        node="xinference-worker:30001",
        node_field="address",
        filters=["+node:worker-host", "-node:excluded-host"],
    )

    query = search_page.await_args.kwargs["query"]["bool"]
    assert {"terms": {"address": ["xinference-worker:30001"]}} in query["filter"]
    assert {
        "bool": {
            "should": [
                {"terms": {"node": ["worker-host"]}},
                {"terms": {"node.keyword": ["worker-host"]}},
            ],
            "minimum_should_match": 1,
        }
    } in query["filter"]
    assert query["must_not"] == [
        {
            "bool": {
                "should": [
                    {"term": {"node": "excluded-host"}},
                    {"term": {"node.keyword": "excluded-host"}},
                ],
                "minimum_should_match": 1,
            }
        }
    ]


def test_log_search_uses_prefix_queries_for_high_cardinality_ids():
    clause = admin._build_log_search_clause("xinf-123")
    should = clause["bool"]["should"]

    for field in ("request_id", "correlation_id"):
        assert {
            "prefix": {field: {"value": "xinf-123", "case_insensitive": True}}
        } in should
        assert all(field not in item.get("wildcard", {}) for item in should)


def test_model_request_routes_use_separate_metadata_and_body_permissions():
    captured = {}

    def add_api_route(path, endpoint, methods=None, **kwargs):
        captured[(path, tuple(methods or []))] = kwargs

    api = MagicMock()
    api._router.add_api_route.side_effect = add_api_route
    api._auth_service = MagicMock()
    api.is_authenticated.return_value = True

    admin.register_routes(api)

    correlated = captured[("/v1/cluster/logs/correlated", ("GET",))]
    body = captured[("/v1/cluster/model-requests/{request_id}/body", ("GET",))]
    audit = captured[("/v1/audit/search", ("GET",))]
    assert correlated["dependencies"][0].scopes == ["logs:list"]
    assert audit["dependencies"][0].scopes == ["admin"]
    assert body["dependencies"][0].scopes == [
        "logs:list",
        "model_requests:read_body",
    ]


@pytest.mark.asyncio
async def test_model_request_body_denied_when_authentication_is_disabled(mock_api):
    mock_api.is_authenticated.return_value = False
    with pytest.raises(HTTPException) as exc_info:
        await admin.get_model_request_body("xinf-123", api=mock_api)

    assert exc_info.value.status_code == 403


def test_log_source_excludes_protected_request_body():
    assert "request_body" in admin._LOG_SOURCE_EXCLUDES
    assert "request_body_raw" in admin._LOG_SOURCE_EXCLUDES


@pytest.mark.asyncio
async def test_search_correlated_logs_excludes_protected_body(monkeypatch, mock_api):
    captured = {}

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {
                "hits": {
                    "total": {"value": 1},
                    "hits": [{"_source": {"request_id": "xinf-123"}}],
                }
            }

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, json=None, headers=None, auth=None):
            captured.update(url=url, body=json, headers=headers, auth=auth)
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    monkeypatch.setenv("XINFERENCE_ES_INDEX", "xinference-log-search")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    response = await admin.search_correlated_logs(
        request_id="xinf-123",
        time_from="2026-09-19T00:00:00Z",
        time_to="2026-09-20T00:00:00Z",
        api=mock_api,
    )

    assert captured["url"] == (
        "http://elasticsearch:9200/xinference-log-search/_search"
    )
    query = captured["body"]["query"]["bool"]
    assert query["filter"] == [
        {
            "range": {
                "@timestamp": {
                    "gte": "2026-09-19T00:00:00Z",
                    "lte": "2026-09-20T00:00:00Z",
                }
            }
        }
    ]
    assert query["should"] == [
        {"term": {"request_id": "xinf-123"}},
        {"term": {"correlation_id": "xinf-123"}},
        {"wildcard": {"message.keyword": {"value": "*[request xinf-123]*"}}},
    ]
    assert query["minimum_should_match"] == 1
    assert query["must_not"] == [{"term": {"module": "uvicorn.access"}}]
    assert captured["body"]["_source"]["excludes"] == admin._LOG_SOURCE_EXCLUDES
    assert captured["body"]["sort"] == [{"@timestamp": "asc"}]
    assert _json_body(response) == {
        "hits": [{"request_id": "xinf-123"}],
        "total": 1,
        "truncated": False,
        "request_id": "xinf-123",
    }


def test_correlated_request_id_candidates_support_legacy_uuid_prefix():
    request_id = "0b359038-38eb-4361-ab5a-b82c0472685d"

    assert admin._correlated_request_id_candidates(request_id) == [
        request_id,
        f"xinf-{request_id}",
    ]
    assert admin._correlated_request_id_candidates(f"xinf-{request_id}") == [
        f"xinf-{request_id}",
        request_id,
    ]
    assert admin._correlated_request_id_candidates("external-request-id") == [
        "external-request-id"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", [" ", "bad\nrequest", "x" * 257])
async def test_search_audit_logs_rejects_invalid_request_id_before_query(
    monkeypatch, request_id
):
    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")

    with pytest.raises(HTTPException) as exc_info:
        await admin.search_audit_logs(request_id=request_id)

    assert exc_info.value.status_code == 400


def test_parse_relative_time_rejects_compound_date_math():
    now = admin.datetime(2026, 9, 21, 0, 0, tzinfo=admin.timezone.utc)

    assert admin._parse_relative_time("now-1d-30d", now=now) is None
    assert admin._parse_relative_time("now-1d/d", now=now) is None


@pytest.mark.parametrize(
    "expr",
    [
        "now-99999999999999999m",
        "now-9999999999w",
        "now-99999999d",
        "99999999999999999999",
        "99999999999999999",
        "\N{SUPERSCRIPT TWO}",
    ],
)
def test_parse_relative_time_returns_none_for_out_of_range_values(expr):
    now = admin.datetime(2026, 9, 21, 0, 0, tzinfo=admin.timezone.utc)

    assert admin._parse_relative_time(expr, now=now) is None
    assert admin._freeze_es_time_bounds(expr, "now", now=now)[0] == expr


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("time_from", "time_to"),
    [
        ("now-1d-30d", "now"),
        ("now-1d", "now-1h+30d"),
        ("now-99999999999999999m", "now"),
        ("99999999999999999999", "now"),
        ("now-1h", "\N{SUPERSCRIPT TWO}"),
    ],
)
async def test_search_correlated_logs_rejects_invalid_bounds_before_query(
    monkeypatch, mock_api, time_from, time_to
):
    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")

    with pytest.raises(HTTPException) as exc_info:
        await admin.search_correlated_logs(
            request_id="xinf-123",
            time_from=time_from,
            time_to=time_to,
            api=mock_api,
        )

    assert exc_info.value.status_code == 400
    mock_api._get_elasticsearch_client.assert_not_called()


@pytest.mark.asyncio
async def test_search_correlated_logs_normalizes_epoch_and_offset_bounds(
    monkeypatch, mock_api
):
    captured = {}

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {"hits": {"total": {"value": 0}, "hits": []}}

    class FakeClientSession:
        def post(self, url, json=None, headers=None, auth=None):
            captured["body"] = json
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    await admin.search_correlated_logs(
        request_id="xinf-123",
        time_from="1789948800000",
        time_to="2026-09-21T08:00:00+08:00",
        api=mock_api,
    )

    bounds = captured["body"]["query"]["bool"]["filter"][0]["range"]["@timestamp"]
    assert bounds == {
        "gte": "2026-09-21T00:00:00Z",
        "lte": "2026-09-21T00:00:00Z",
    }


@pytest.mark.asyncio
async def test_search_correlated_logs_accepts_exact_seven_day_boundary(
    monkeypatch, mock_api
):
    captured = {}

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {"hits": {"total": {"value": 0}, "hits": []}}

    class FakeClientSession:
        def post(self, url, json=None, headers=None, auth=None):
            captured["body"] = json
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    await admin.search_correlated_logs(
        request_id="xinf-123",
        time_from="2026-09-14T00:00:00Z",
        time_to="2026-09-21T00:00:00Z",
        api=mock_api,
    )

    assert captured["body"]["query"]["bool"]["filter"][0] == {
        "range": {
            "@timestamp": {
                "gte": "2026-09-14T00:00:00Z",
                "lte": "2026-09-21T00:00:00Z",
            }
        }
    }


@pytest.mark.asyncio
async def test_search_correlated_logs_deduplicates_documents_and_sorts_ties(
    monkeypatch, mock_api
):
    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {
                "hits": {
                    "total": {"value": 3},
                    "hits": [
                        {
                            "_index": "logs-b",
                            "_id": "2",
                            "_source": {
                                "@timestamp": "2026-09-20T00:00:00Z",
                                "message": "worker",
                            },
                        },
                        {
                            "_index": "logs-a",
                            "_id": "1",
                            "_source": {
                                "@timestamp": "2026-09-20T00:00:00Z",
                                "message": "supervisor",
                            },
                        },
                        {
                            "_index": "logs-a",
                            "_id": "1",
                            "_source": {
                                "@timestamp": "2026-09-20T00:00:00Z",
                                "message": "duplicate",
                            },
                        },
                    ],
                }
            }

    class FakeClientSession:
        def post(self, url, json=None, headers=None, auth=None):
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    response = await admin.search_correlated_logs(
        request_id="request-id",
        time_from="2026-09-19T00:00:00Z",
        time_to="2026-09-20T00:00:00Z",
        api=mock_api,
    )

    assert _json_body(response)["hits"] == [
        {"@timestamp": "2026-09-20T00:00:00Z", "message": "supervisor"},
        {"@timestamp": "2026-09-20T00:00:00Z", "message": "worker"},
    ]


@pytest.mark.asyncio
async def test_search_correlated_logs_rejects_oversized_time_range(
    monkeypatch, mock_api
):
    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")

    with pytest.raises(HTTPException) as exc_info:
        await admin.search_correlated_logs(
            request_id="xinf-123",
            time_from="2026-09-01T00:00:00Z",
            time_to="2026-09-20T00:00:00Z",
            api=mock_api,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Correlated log time range must not exceed 7 days"


@pytest.mark.asyncio
async def test_get_model_request_body_queries_only_started_event(monkeypatch, mock_api):
    captured = {}
    mock_api.is_authenticated.return_value = True

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {
                "hits": {
                    "hits": [
                        {
                            "_source": {
                                "request_id": "xinf-123",
                                "event_type": "model_request_started",
                                "request_body": {"model": "Qwen3.8-27B"},
                            }
                        }
                    ]
                }
            }

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, json=None, headers=None, auth=None):
            captured.update(url=url, body=json, headers=headers, auth=auth)
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    response = await admin.get_model_request_body("xinf-123", api=mock_api)

    assert captured["url"] == (
        "http://elasticsearch:9200/xinference-model-request-*/_search"
    )
    assert captured["body"]["size"] == 1
    assert captured["body"]["query"]["bool"]["filter"] == [
        {"term": {"request_id": "xinf-123"}}
    ]
    should = captured["body"]["query"]["bool"]["should"]
    assert {"term": {"event_type": "model_request_started"}} in should
    assert {"term": {"event": "model_request_started"}} in should
    assert {"exists": {"field": "request_body"}} in should
    assert {"exists": {"field": "request_body_raw"}} in should
    assert {"exists": {"field": "request_body_omitted"}} in should
    assert "request_body" in captured["body"]["_source"]["includes"]
    assert "request_body_raw" in captured["body"]["_source"]["includes"]
    assert _json_body(response)["request_body"] == {"model": "Qwen3.8-27B"}


@pytest.mark.asyncio
async def test_get_model_request_body_returns_404_when_started_event_is_missing(
    monkeypatch, mock_api
):
    mock_api.is_authenticated.return_value = True

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {"hits": {"hits": []}}

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        def post(self, url, json=None, headers=None, auth=None):
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    with pytest.raises(HTTPException) as exc_info:
        await admin.get_model_request_body("xinf-missing", api=mock_api)

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_get_model_request_body_accepts_historical_body_without_event(
    monkeypatch, mock_api
):
    mock_api.is_authenticated.return_value = True

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {
                "hits": {
                    "hits": [
                        {
                            "_source": {
                                "request_id": "xinf-historical",
                                "request_body_raw": "historical body",
                            }
                        }
                    ]
                }
            }

    class FakeClientSession:
        def post(self, url, json=None, headers=None, auth=None):
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    response = await admin.get_model_request_body("xinf-historical", api=mock_api)
    assert _json_body(response)["request_body_raw"] == "historical body"


@pytest.mark.asyncio
async def test_get_model_request_body_rejects_hit_without_body_fields(
    monkeypatch, mock_api
):
    mock_api.is_authenticated.return_value = True

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def json(self):
            return {
                "hits": {
                    "hits": [
                        {
                            "_source": {
                                "request_id": "xinf-finished",
                                "event_type": "model_request_finished",
                            }
                        }
                    ]
                }
            }

    class FakeClientSession:
        def post(self, url, json=None, headers=None, auth=None):
            return FakeResponse()

    monkeypatch.setenv("XINFERENCE_ES_URL", "http://elasticsearch:9200")
    mock_api._get_elasticsearch_client.return_value = FakeClientSession()

    with pytest.raises(HTTPException) as exc_info:
        await admin.get_model_request_body("xinf-finished", api=mock_api)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "projectors", [0, 2], ids=["text-only", "shared-projector-directory"]
)
async def test_gguf_cache_routes_after_inventory_rebuild(
    tmp_path, monkeypatch, cache_cluster, cache_api_client, projectors
):
    from xinference import constants
    from xinference.core.cache_metadata import tag_model_type
    from xinference.core.worker import WorkerActor
    from xinference.model.llm.core import generate_llm_version_info
    from xinference.model.llm.llm_family import get_llm_family_by_name

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    name = "qwen3.5"
    version = "qwen3.5--0_8B--ggufv2--Q4_K_M"
    cache = tmp_path / "v2" / "qwen3_5-ggufv2-0_8b-Q4_K_M"
    cache.mkdir(parents=True)
    weights = cache / "Qwen3.5-0.8B-Q4_K_M.gguf"
    weights.write_bytes(b"GGUF")
    for projector in ("mmproj-BF16.gguf", "mmproj-F16.gguf")[:projectors]:
        (cache / projector).write_bytes(b"GGUF")

    supervisor, tracker, make_worker = cache_cluster
    worker = make_worker(str(tmp_path))
    worker.list_cached_models = partial(WorkerActor.list_cached_models, worker)
    rows = generate_llm_version_info(get_llm_family_by_name(name))
    tracker.record_model_version(tag_model_type(rows, "LLM"), worker.address)

    api, client = cache_api_client
    api._get_supervisor_ref.return_value = supervisor
    params = {"model_version": version}
    async with client:
        listing = await client.get("/v1/cache/models", params={"model_name": name})
        preview = await client.get("/v1/cache/models/files", params=params)
        deletion = await client.delete("/v1/cache/models", params=params)

    for response in (listing, preview, deletion):
        assert response.status_code == 200, response.text
    assert deletion.json() == {"result": True}
    listed = [(row["model_version"], row["path"]) for row in listing.json()["list"]]
    assert listed == [(version, str(cache))]
    assert preview.json()["paths"] == [str(cache)]
    assert not weights.exists()
    worker.confirm_and_remove_model.assert_awaited_once()
    assert not tracker.list_cached_models(worker.address, name)


@pytest.mark.asyncio
async def test_cache_preview_and_delete_return_400_for_multiple_owners(
    cache_api_client,
):
    from xinference.core.cache_tracker import CacheTrackerActor
    from xinference.core.tests.test_cache_removal import cache_row, cache_tracker_ref

    api, client = cache_api_client
    tracker = CacheTrackerActor()
    tracker.record_model_version({"shared": [cache_row("/rerank/shared")]}, "a")
    tracker.record_model_version(
        {"shared": [cache_row("/rerank/shared"), cache_row("/image/shared", "image")]},
        "b",
    )
    worker = SimpleNamespace(
        list_deletable_models=AsyncMock(return_value=[]),
        confirm_and_remove_model=AsyncMock(return_value=True),
    )
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._cache_tracker_ref = cache_tracker_ref(tracker)
    supervisor._worker_address_to_worker = {"a": worker, "b": worker}
    api._get_supervisor_ref.return_value = supervisor
    async with client:
        preview = await client.get(
            "/v1/cache/models/files", params={"model_version": "shared"}
        )
        deletion = await client.delete(
            "/v1/cache/models", params={"model_version": "shared"}
        )

    for response in (preview, deletion):
        assert response.status_code == 400
        assert (
            response.json()["detail"]
            == "Cache version 'shared' has multiple owners on the selected workers."
        )
    worker.confirm_and_remove_model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing_path", [False, True], ids=["no-artifact", "missing-path"]
)
async def test_flexible_registration_does_not_block_cache_deletion(
    tmp_path, cache_cluster, cache_api_client, missing_path
):
    from xinference.core.tests.test_cache_removal import cache_row
    from xinference.core.worker import WorkerActor
    from xinference.model.flexible.core import (
        FlexibleModelSpec,
        generate_flexible_model_description,
    )
    from xinference.model.flexible.custom import (
        register_flexible_model,
        unregister_flexible_model,
    )

    supervisor, tracker, make_worker = cache_cluster
    api, client = cache_api_client
    api._get_supervisor_ref.return_value = supervisor
    path = tmp_path / "unique"
    worker = make_worker("flexible-worker", path)
    name = "admin-no-artifact"
    worker._custom_register_type_to_cls = {
        "flexible": (
            FlexibleModelSpec,
            register_flexible_model,
            unregister_flexible_model,
            generate_flexible_model_description,
        )
    }
    try:
        if missing_path:
            real_report = {
                **cache_row(path, "image", name),
                "model_file_location": None,
            }
            tracker.record_model_version({name: [real_report]}, worker.address)
        else:
            await WorkerActor.register_model(
                worker,
                "flexible",
                json.dumps({"model_name": name, "launcher": "demo.run"}),
                False,
            )
            [version] = tracker.get_model_versions(name, "flexible")
            assert version["cache_status"] is True
            assert version["model_file_location"] == {worker.address: None}

        params = {"model_version": "shared"}
        async with client:
            preview = await client.get("/v1/cache/models/files", params=params)
            deletion = await client.delete("/v1/cache/models", params=params)
        if missing_path:
            for response in (preview, deletion):
                assert response.status_code == 400
                assert "incomplete cache report" in response.json()["detail"]
            worker.confirm_and_remove_model.assert_not_awaited()
            assert path.read_text(encoding="utf-8") == worker.address
        else:
            assert preview.status_code == 200
            assert preview.json()["paths"] == [str(path)]
            assert deletion.status_code == 200
            assert deletion.json() == {"result": True}
            assert not path.exists()
    finally:
        if not missing_path:
            unregister_flexible_model(name, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage",
    [
        "preflight",
        "preflight-busy",
        "final-check",
        "final-check-busy",
        "final-check-active-producer",
        "final-check-producer-lock",
        "unexpected-error",
    ],
)
async def test_cache_delete_continues_after_late_refusal(
    tmp_path, cache_cluster, cache_api_client, stage
):
    from filelock import FileLock, Timeout

    from xinference.core.cache_metadata import cache_operation_lock
    from xinference.core.tests.test_cache_removal import cache_locations, cache_row
    from xinference.core.worker import WorkerActor

    supervisor, tracker, make_worker = cache_cluster
    api, client = cache_api_client
    api._get_supervisor_ref.return_value = supervisor
    a, b, c = (tmp_path / address for address in ("a", "b", "c"))
    first, second, third = (make_worker(path.name, path) for path in (a, b, c))
    extra = tmp_path / "second-owner"
    lock_path = b.with_suffix(".mlx-video.lock")
    expected_b = cache_locations(tracker, "b")

    async def add_owner():
        extra.write_text("image", encoding="utf-8")
        await WorkerActor.update_cache_status(
            second, "shared", cache_row(extra, "image")
        )
        expected_b.add(("shared", "image", "shared", str(extra)))

    def check_ownership(address, target):
        if address == "b":
            raise RuntimeError("unexpected tracker failure")
        return tracker.get_other_cache_paths(address, target)

    async def remove_first(**kwargs):
        assert await WorkerActor.confirm_and_remove_model(first, **kwargs) is True
        assert not a.exists()
        if stage == "final-check":
            await add_owner()
        elif stage == "final-check-busy":
            await stack.enter_async_context(cache_operation_lock(second.address))
        elif stage == "final-check-active-producer":
            second._cache_uid_to_download_info = {"producer": object()}
        elif stage == "final-check-producer-lock":
            stack.enter_context(FileLock(lock_path, preserve_lock_file=True))
        elif stage == "unexpected-error":
            second._cache_tracker_ref.get_other_cache_paths.side_effect = (
                check_ownership
            )
        return True

    params = {"model_version": "shared"}
    async with AsyncExitStack() as stack, client:
        if stage == "preflight":
            await add_owner()
        elif stage == "preflight-busy":
            await stack.enter_async_context(cache_operation_lock(second.address))
        else:
            first.confirm_and_remove_model.side_effect = remove_first
        preview = await client.get("/v1/cache/models/files", params=params)
        deletion = await client.delete("/v1/cache/models", params=params)
        if stage == "final-check-producer-lock":
            assert lock_path.is_file()
            with pytest.raises(Timeout):
                with FileLock(lock_path, timeout=0, preserve_lock_file=True):
                    pytest.fail("Producer lock was released during deletion")

    if stage.startswith("preflight"):
        detail = (
            "multiple owners" if stage == "preflight" else "Cache operations are active"
        )
        for response in (preview, deletion):
            assert response.status_code == 400
            assert detail in response.json()["detail"]
        for worker in (first, second, third):
            worker.confirm_and_remove_model.assert_not_awaited()
        assert a.exists() and c.exists()
    else:
        assert preview.status_code == 200
        assert set(preview.json()["paths"]) == {str(a), str(b), str(c)}
        assert not a.exists() and not cache_locations(tracker, "a")
        second.confirm_and_remove_model.assert_awaited_once()
        if stage == "unexpected-error":
            assert deletion.status_code == 500
            assert deletion.json() == {"detail": "unexpected tracker failure"}
            third.confirm_and_remove_model.assert_not_awaited()
            assert c.exists() and cache_locations(tracker, "c")
        else:
            assert deletion.status_code == 200, deletion.text
            assert deletion.json() == {"result": False}
            third.confirm_and_remove_model.assert_awaited_once()
            assert not c.exists() and not cache_locations(tracker, "c")
    assert b.read_text(encoding="utf-8") == "b"
    if stage in ("preflight", "final-check"):
        assert extra.read_text(encoding="utf-8") == "image"
    assert cache_locations(tracker, "b") == expected_b


@pytest.mark.asyncio
@pytest.mark.parametrize("producer", ["phai", "wan"])
async def test_producer_lock_on_second_worker_blocks_all_removals(
    tmp_path, monkeypatch, cache_cluster, cache_api_client, producer
):
    from filelock import FileLock

    from xinference.core import worker as worker_module
    from xinference.core.tests.test_cache_removal import cache_locations, cache_row
    from xinference.model.video.cache_manager import phai_m1_base_lock_path

    supervisor, tracker, make_worker = cache_cluster
    api, client = cache_api_client
    api._get_supervisor_ref.return_value = supervisor
    version = "Phai-M1-dev" if producer == "phai" else "Wan2.1-1.3B-mlx"
    checkpoints = {}
    workers = []

    def on_worker(root, method):
        async def call(*args, **kwargs):
            with monkeypatch.context() as patch:
                patch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(root))
                return await method(*args, **kwargs)

        return call

    for address in ("a", "b"):
        root = tmp_path / address
        path = root / "v2" / version
        path.parent.mkdir(parents=True)
        path.write_text(address, encoding="utf-8")
        worker = make_worker(address)
        tracker.record_model_version(
            {version: [cache_row(path, "video", version)]}, address
        )
        worker.list_deletable_models.side_effect = on_worker(
            root, partial(worker_module.WorkerActor.list_deletable_models, worker)
        )
        worker.confirm_and_remove_model.side_effect = on_worker(
            root, partial(worker_module.WorkerActor.confirm_and_remove_model, worker)
        )
        checkpoints[address] = path
        workers.append(worker)

    second_path = checkpoints["b"]
    if producer == "phai":
        lock_path = phai_m1_base_lock_path(second_path.parent, "modelscope")
    else:
        lock_path = second_path.with_name(f"{second_path.name}.mlx-video.lock")
    lock_path.write_bytes(b"existing producer lock contents")
    lock = FileLock(lock_path, preserve_lock_file=True)
    before = {address: cache_locations(tracker, address) for address in checkpoints}
    second = workers[1]
    dispatch = second.confirm_and_remove_model.side_effect
    release = None

    async def finish_legacy_request(*args, **kwargs):
        # Older workers wait for the lock after dispatch. Keep it held through
        # preflight, then allow the baseline request to finish.
        nonlocal release
        release = asyncio.get_running_loop().call_later(0.25, lock.release)
        return await dispatch(*args, **kwargs)

    second.confirm_and_remove_model.side_effect = finish_legacy_request
    params = {"model_version": version}
    async with client:
        preview = await client.get("/v1/cache/models/files", params=params)
        assert preview.status_code == 200
        assert lock_path.read_bytes() == b"existing producer lock contents"
        try:
            with lock:
                held_preview = await client.get("/v1/cache/models/files", params=params)
                deletion = await client.delete("/v1/cache/models", params=params)
        finally:
            if release is not None:
                release.cancel()

    dispatches = [worker.confirm_and_remove_model.await_count for worker in workers]
    surviving = {address: path.exists() for address, path in checkpoints.items()}
    assert (held_preview.status_code, deletion.status_code, dispatches, surviving) == (
        400,
        400,
        [0, 0],
        {"a": True, "b": True},
    )
    for response in (held_preview, deletion):
        assert response.json()["detail"] == "Cache producers are active on b."
    for address, path in checkpoints.items():
        assert path.read_text(encoding="utf-8") == address
        assert cache_locations(tracker, address) == before[address]
