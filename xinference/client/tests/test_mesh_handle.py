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

from unittest.mock import AsyncMock, MagicMock

import pytest

from .. import AsyncClient, Client
from ..handlers import AsyncMeshModelHandle, MeshModelHandle

BASE_URL = "http://127.0.0.1:9997"
GLB = b"glTF\0\1\2\3"
AUTH_HEADERS = {"Authorization": "Bearer token"}


@pytest.mark.parametrize("abilities", [["image_to_mesh"], []])
def test_sync_3d_client_dispatches_by_model_ability(abilities, monkeypatch):
    monkeypatch.setattr(Client, "_check_cluster_authenticated", MagicMock())
    client = Client(BASE_URL)
    response = MagicMock(status_code=200)
    response.json.return_value = {"model_type": "3d", "model_ability": abilities}
    monkeypatch.setattr(client.session, "get", MagicMock(return_value=response))
    try:
        if abilities:
            handle = client.get_model("mesh-model")
            try:
                assert isinstance(handle, MeshModelHandle)
            finally:
                handle.close()
        else:
            with pytest.raises(ValueError, match="Unrecognized model ability"):
                client.get_model("mesh-model")
    finally:
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("abilities", [["image_to_mesh"], []])
async def test_async_3d_client_dispatches_by_model_ability(abilities, monkeypatch):
    monkeypatch.setattr(AsyncClient, "_ensure_initialized", AsyncMock())
    client = AsyncClient(BASE_URL)
    response = MagicMock(
        status=200,
        json=AsyncMock(return_value={"model_type": "3d", "model_ability": abilities}),
        wait_for_close=AsyncMock(),
    )
    monkeypatch.setattr(client.session, "get", AsyncMock(return_value=response))
    try:
        if abilities:
            handle = await client.get_model("mesh-model")
            try:
                assert isinstance(handle, AsyncMeshModelHandle)
            finally:
                await handle.close()
        else:
            with pytest.raises(ValueError, match="Unrecognized model ability"):
                await client.get_model("mesh-model")
    finally:
        await client.close()


@pytest.mark.parametrize("texture_options", [{}, {"textured": True}])
def test_sync_mesh_handle_uploads_local_image_and_returns_glb(
    tmp_path, monkeypatch, texture_options
):
    path = tmp_path / "reference.png"
    path.write_bytes(b"reference-image")
    handle = MeshModelHandle("mesh-model", BASE_URL, AUTH_HEADERS)
    response = MagicMock(status_code=200, content=GLB)
    post = MagicMock()
    post.return_value.__enter__.return_value = response
    monkeypatch.setattr(handle.session, "post", post)
    try:
        result = handle.image_to_mesh(
            str(path),
            seed=0,
            num_inference_steps=7,
            request_id="test-mesh-request",
            **texture_options,
        )
    finally:
        handle.close()

    assert result == GLB
    post.assert_called_once_with(
        BASE_URL + "/v1/meshes/generations",
        data={
            "model": "mesh-model",
            "seed": 0,
            "num_inference_steps": 7,
            "request_id": "test-mesh-request",
            **({"textured": "true"} if texture_options else {}),
        },
        files={"image": ("image", b"reference-image", "application/octet-stream")},
        headers=AUTH_HEADERS,
        stream=False,
    )
    post.return_value.__exit__.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("texture_options", [{}, {"textured": True}])
async def test_async_mesh_handle_uploads_image_bytes_and_releases_response(
    monkeypatch, texture_options
):
    handle = AsyncMeshModelHandle("mesh-model", BASE_URL, AUTH_HEADERS)
    response = MagicMock(status=200, read=AsyncMock(return_value=GLB))
    post = MagicMock()
    post.return_value.__aenter__.return_value = response
    monkeypatch.setattr(handle.session, "post", post)
    try:
        result = await handle.image_to_mesh(
            b"reference-image", seed=-1, **texture_options
        )
    finally:
        await handle.close()

    assert result == GLB
    args, kwargs = post.call_args
    assert args == (BASE_URL + "/v1/meshes/generations",)
    assert kwargs["headers"] == AUTH_HEADERS
    assert {
        field_options["name"]: value
        for field_options, _, value in kwargs["data"]._fields
    } == {
        "model": "mesh-model",
        "image": b"reference-image",
        "seed": "-1",
        **({"textured": "true"} if texture_options else {}),
    }
    post.return_value.__aexit__.assert_awaited_once()


def test_sync_mesh_handle_preserves_api_error_details(monkeypatch):
    handle = MeshModelHandle("mesh-model", BASE_URL, AUTH_HEADERS)
    response = MagicMock(status_code=400, content=b"Bad image")
    response.json.return_value = {"detail": "Invalid mesh reference image"}
    post = MagicMock()
    post.return_value.__enter__.return_value = response
    monkeypatch.setattr(handle.session, "post", post)
    try:
        with pytest.raises(RuntimeError, match="Invalid mesh reference image"):
            handle.image_to_mesh(b"invalid")
    finally:
        handle.close()

    post.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("fail", [False, True])
def test_sync_mesh_output_path_is_atomic(tmp_path, monkeypatch, fail):
    destination = tmp_path / "mesh.glb"
    destination.write_bytes(b"previous mesh")
    handle = MeshModelHandle("mesh-model", BASE_URL, AUTH_HEADERS)
    response = MagicMock(status_code=200)

    def chunks(chunk_size):
        assert chunk_size > 0
        yield GLB[:4]
        if fail:
            raise OSError("Download interrupted")
        yield GLB[4:]

    response.iter_content.side_effect = chunks
    post = MagicMock()
    post.return_value.__enter__.return_value = response
    monkeypatch.setattr(handle.session, "post", post)
    try:
        if fail:
            with pytest.raises(OSError, match="Download interrupted"):
                handle.image_to_mesh(b"image", output_path=destination)
        else:
            assert (
                handle.image_to_mesh(b"image", output_path=destination) == destination
            )
    finally:
        handle.close()

    assert destination.read_bytes() == (b"previous mesh" if fail else GLB)
    assert list(tmp_path.iterdir()) == [destination]
    assert post.call_args.kwargs["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_async_mesh_output_path_is_atomic(tmp_path, monkeypatch, fail):
    destination = tmp_path / "mesh.glb"
    destination.write_bytes(b"previous mesh")
    handle = AsyncMeshModelHandle("mesh-model", BASE_URL, AUTH_HEADERS)
    response = MagicMock(status=200, read=AsyncMock())

    async def chunks(size):
        assert size > 0
        yield GLB[:4]
        if fail:
            raise OSError("Download interrupted")
        yield GLB[4:]

    response.content.iter_chunked.side_effect = chunks
    post = MagicMock()
    post.return_value.__aenter__.return_value = response
    monkeypatch.setattr(handle.session, "post", post)
    try:
        if fail:
            with pytest.raises(OSError, match="Download interrupted"):
                await handle.image_to_mesh(b"image", output_path=destination)
        else:
            assert (
                await handle.image_to_mesh(b"image", output_path=destination)
                == destination
            )
    finally:
        await handle.close()

    assert destination.read_bytes() == (b"previous mesh" if fail else GLB)
    assert list(tmp_path.iterdir()) == [destination]
    response.read.assert_not_awaited()
