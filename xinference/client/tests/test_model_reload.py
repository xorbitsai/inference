# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# CI: linux

from unittest.mock import AsyncMock, MagicMock

import pytest

from ..restful.async_restful_client import AsyncClient
from ..restful.restful_client import Client


def test_reload_client_keeps_auth_and_encodes_uid():
    client = Client.__new__(Client)
    client.base_url = "http://localhost:9997"
    client._headers = {"Authorization": "Bearer test"}
    client.session = MagicMock()
    response = MagicMock(status_code=202)
    response.json.return_value = {"operation_id": "one"}
    client.session.post.return_value = response
    assert client.reload_model("model/name", {"max_num_seqs": 8}) == {
        "operation_id": "one"
    }
    client.session.post.assert_called_once_with(
        "http://localhost:9997/v1/model-instances/reload?model_uid=model%2Fname",
        json={"model_config": {"max_num_seqs": 8}, "drain_timeout": 300},
        headers=client._headers,
    )
    response.status_code = 200
    client.session.get.return_value = response
    client.get_model_reload_status("test")
    client.get_model_reload_config("test")
    assert client.session.get.call_args.args[0].endswith("/test/reload/config")
    response.status_code = 202
    client.reload_model("test", {}, python_executable="/opt/new/bin/python")
    assert client.session.post.call_args.kwargs["json"] == {
        "model_config": {},
        "drain_timeout": 300,
        "python_executable": "/opt/new/bin/python",
    }


@pytest.mark.asyncio
async def test_async_reload_client_releases_responses():
    client = AsyncClient.__new__(AsyncClient)
    client.base_url = "http://localhost:9997"
    client._headers = {"Authorization": "Bearer test"}
    client._cluster_authed = True
    client.session = MagicMock()
    client.session.closed = True
    response = MagicMock(status=202)
    response.wait_for_close = AsyncMock()
    response.json = AsyncMock(return_value={"operation_id": "one"})
    client.session.post = AsyncMock(return_value=response)
    client.session.get = AsyncMock(return_value=response)
    assert await client.reload_model("model/name", {"max_num_seqs": 8}) == {
        "operation_id": "one"
    }
    client.session.post.assert_awaited_once_with(
        "http://localhost:9997/v1/model-instances/reload?model_uid=model%2Fname",
        json={"model_config": {"max_num_seqs": 8}, "drain_timeout": 300},
        headers=client._headers,
    )
    assert response.release.called
    response.status = 200
    await client.get_model_reload_status("test")
    await client.get_model_reload_config("test")
    assert client.session.get.call_args.args[0].endswith("/test/reload/config")
    response.status = 202
    await client.reload_model("test", {}, python_executable="/opt/new/bin/python")
    assert client.session.post.call_args.kwargs["json"] == {
        "model_config": {},
        "drain_timeout": 300,
        "python_executable": "/opt/new/bin/python",
    }


def test_reload_cli_preserves_json_types(monkeypatch):
    from click.testing import CliRunner

    from ...deploy import cmdline

    client = MagicMock()
    client.reload_model.return_value = {"operation_id": "one", "status": "reloading"}
    monkeypatch.setattr(cmdline, "RESTfulClient", lambda **kwargs: client)
    result = CliRunner().invoke(
        cmdline.cli,
        [
            "reload",
            "--model-uid",
            "test",
            "--api-key",
            "key",
            "--model-config",
            '{"max_num_seqs": 32, "enforce_eager": false}',
        ],
    )
    assert result.exit_code == 0, result.output
    client.reload_model.assert_called_once_with(
        "test",
        {"max_num_seqs": 32, "enforce_eager": False},
        300.0,
        python_executable=None,
    )
    assert "one" in result.output


def test_reload_cli_can_select_an_installed_model_environment(monkeypatch):
    from click.testing import CliRunner

    from ...deploy import cmdline

    client = MagicMock()
    client.reload_model.return_value = {"operation_id": "one", "status": "reloading"}
    monkeypatch.setattr(cmdline, "RESTfulClient", lambda **kwargs: client)
    result = CliRunner().invoke(
        cmdline.cli,
        [
            "reload",
            "--model-uid",
            "test",
            "--api-key",
            "key",
            "--python-executable",
            "/opt/new/bin/python",
        ],
    )
    assert result.exit_code == 0, result.output
    client.reload_model.assert_called_once_with(
        "test", {}, 300.0, python_executable="/opt/new/bin/python"
    )


def test_runtime_client_keeps_auth_and_reports_unknown():
    client = Client.__new__(Client)
    client.base_url = "http://localhost:9997"
    client._headers = {"Authorization": "Bearer test"}
    client.session = MagicMock()
    response = client.session.get.return_value
    response.status_code = 200
    response.json.return_value = {"runtime_context_length": None, "replicas": []}
    assert client.get_model_runtime_info("model/name")["runtime_context_length"] is None
    client.session.get.assert_called_once_with(
        "http://localhost:9997/v1/models/model%2Fname/runtime", headers=client._headers
    )
    client.session.get.reset_mock()
    response.json.return_value = {"progress": 0.5}
    assert client.get_launch_model_progress("model/name") == {"progress": 0.5}
    client.session.get.assert_called_once_with(
        "http://localhost:9997/v1/models/model%2Fname/progress", headers=client._headers
    )
    response.status_code = 404
    response.json.return_value = {"detail": "Model not found"}
    with pytest.raises(RuntimeError, match="Model not found"):
        client.get_model_runtime_info("missing")


@pytest.mark.asyncio
async def test_async_runtime_client_releases_success_and_error_responses():
    client = AsyncClient.__new__(AsyncClient)
    client.base_url = "http://localhost:9997"
    client._headers = {"Authorization": "Bearer test"}
    client._cluster_authed = True
    client.session = MagicMock()
    client.session.closed = True
    response = MagicMock(status=200)
    response.wait_for_close = AsyncMock()
    response.json = AsyncMock(return_value={"runtime_context_length": 4096})
    client.session.get = AsyncMock(return_value=response)
    assert (await client.get_model_runtime_info("model/name"))[
        "runtime_context_length"
    ] == 4096
    client.session.get.assert_awaited_once_with(
        "http://localhost:9997/v1/models/model%2Fname/runtime", headers=client._headers
    )
    response.release.assert_called_once()
    response.json.return_value = {"progress": 0.5}
    assert await client.get_launch_model_progress("model/name") == {"progress": 0.5}
    client.session.get.assert_awaited_with(
        "http://localhost:9997/v1/models/model%2Fname/progress", headers=client._headers
    )
    response.status = 404
    response.json.return_value = {"detail": "Model not found"}
    with pytest.raises(RuntimeError, match="Model not found"):
        await client.get_model_runtime_info("missing")
    assert response.release.call_count == 3
