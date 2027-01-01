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

import base64
import json
import struct
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from xinference.api import restful_api
from xinference.api.handlers import embeddings
from xinference.model.llm.context_length import ContextLengthExceeded


async def _create_embedding(
    embeddings: list, encoding_format: Optional[str], weights=None, **options
) -> tuple[Dict[str, Any], MagicMock]:
    api = MagicMock()
    api._report_error_event = AsyncMock()
    model = MagicMock(uid="replica-uid")
    data = [
        {"index": i, "object": "embedding", "embedding": embedding}
        for i, embedding in enumerate(embeddings)
    ]
    if weights is not None:
        for item, row_weights in zip(data, weights):
            item["weights"] = row_weights
    model.create_embedding = AsyncMock(
        return_value=json.dumps(
            {
                "object": "list",
                "model": "embed-model",
                "model_replica": "replica-uid",
                "data": data,
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }
        ).encode()
    )
    payload: Dict[str, Any] = {"model": "embed-model", "input": ["a", "b"]}
    payload.update(options)
    if encoding_format is not None:
        payload["encoding_format"] = encoding_format
    request = MagicMock()
    request.json = AsyncMock(return_value=payload)

    with patch.object(restful_api, "require_model", AsyncMock(return_value=model)):
        response = await restful_api.RESTfulAPI.create_embedding(api, request)

    assert response.media_type == "application/json"
    return json.loads(response.body), model


@pytest.mark.asyncio
async def test_create_embedding_base64_encodes_float32_vectors():
    vectors = [[0.5, -1.0, 2.0], [0.1, 0.2, 0.3]]
    body, model = await _create_embedding(vectors, "base64")

    for item, vector in zip(body["data"], vectors):
        assert isinstance(item["embedding"], str)
        raw = base64.b64decode(item["embedding"])
        decoded = struct.unpack(f"<{len(vector)}f", raw)
        assert decoded == pytest.approx(vector)
    assert body["usage"] == {"prompt_tokens": 2, "total_tokens": 2}
    # encoding_format is applied by the API layer, not forwarded to the model.
    assert "encoding_format" not in model.create_embedding.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding_format", [None, "float"])
async def test_create_embedding_float_keeps_lists(encoding_format):
    vectors = [[0.5, -1.0, 2.0], [0.1, 0.2, 0.3]]
    body, _ = await _create_embedding(vectors, encoding_format)

    assert [item["embedding"] for item in body["data"]] == vectors


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding_format", [None, "float", "base64"])
async def test_create_embedding_preserves_token_rows_and_weights(encoding_format):
    matrices = [[[0.5, -1.0]], [[0.0, 1.0], [1.0, 0.0]]]
    weights = [[1.0], [0.25, 0.75]]
    inputs = ["text", {"image": "photo.jpg", "text": "caption"}]
    options = dict(
        input_type="query", mode="compressed", target_modality="image", dimensions=2
    )
    body, model = await _create_embedding(
        matrices, encoding_format, weights=weights, input=inputs, **options
    )
    model.create_embedding.assert_awaited_once_with(
        inputs, model_uid="embed-model", **options
    )
    assert [item["index"] for item in body["data"]] == [0, 1]
    assert [item["weights"] for item in body["data"]] == weights
    for item, rows in zip(body["data"], matrices):
        encoded = item["embedding"]
        if encoding_format == "base64":
            encoded = [
                list(struct.unpack("<2f", base64.b64decode(row))) for row in encoded
            ]
        assert encoded == rows


@pytest.mark.asyncio
async def test_create_embedding_null_encoding_format_keeps_lists():
    # Clients that serialize unset fields send JSON null; use the default.
    vectors = [[0.5, -1.0, 2.0], [0.1, 0.2, 0.3]]
    api = MagicMock()
    api._report_error_event = AsyncMock()
    model = MagicMock(uid="replica-uid")
    model.create_embedding = AsyncMock(
        return_value=json.dumps(
            {
                "object": "list",
                "model": "embed-model",
                "data": [
                    {"index": i, "object": "embedding", "embedding": vector}
                    for i, vector in enumerate(vectors)
                ],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }
        ).encode()
    )
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "model": "embed-model",
            "input": ["a", "b"],
            "encoding_format": None,
        }
    )

    with patch.object(restful_api, "require_model", AsyncMock(return_value=model)):
        response = await restful_api.RESTfulAPI.create_embedding(api, request)

    body = json.loads(response.body)
    assert [item["embedding"] for item in body["data"]] == vectors
    assert "encoding_format" not in model.create_embedding.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding_format", ["base_64", "Base64", "float32", ""])
async def test_create_embedding_unknown_encoding_format_is_400(encoding_format):
    api = MagicMock()
    api._report_error_event = AsyncMock()
    model = MagicMock(uid="replica-uid")
    model.create_embedding = AsyncMock()
    request = MagicMock()
    request.json = AsyncMock(
        return_value={
            "model": "embed-model",
            "input": "x",
            "encoding_format": encoding_format,
        }
    )

    with patch.object(restful_api, "require_model", AsyncMock(return_value=model)):
        with pytest.raises(HTTPException) as raised:
            await restful_api.RESTfulAPI.create_embedding(api, request)

    assert raised.value.status_code == 400
    assert "encoding_format" in raised.value.detail
    # Rejected before any inference is requested.
    model.create_embedding.assert_not_awaited()


def test_base64_preserves_float32_bytes_and_metadata():
    from xinference.core.utils import json_dumps

    vector = [-0.0, 0.1, 2**-149, -3.5]
    usage = {"prompt_tokens": 2**63, "total_tokens": 2**64 - 1}
    item = {"embedding": vector, "weights": [0.25, 0.75]}
    payload = json_dumps({"data": [item], "model": "向量", "usage": usage})

    encoded = embeddings._encode_embeddings_base64(payload)
    result = json.loads(encoded)
    assert base64.b64decode(result["data"][0]["embedding"]) == struct.pack(
        f"<{len(vector)}f", *vector
    )
    assert result["data"][0]["weights"] == item["weights"]
    assert result["model"] == "向量"
    assert result["usage"] == usage

    for parser in (None, MagicMock(side_effect=ValueError)):
        with patch.object(embeddings, "_embedding_from_json", parser):
            assert embeddings._encode_embeddings_base64(payload) == encoded


@pytest.mark.asyncio
async def test_create_embedding_base64_keeps_sparse_embeddings():
    sparse = {"hello": 0.25, "world": 0.5}
    body, _ = await _create_embedding([sparse], "base64")

    assert body["data"][0]["embedding"] == sparse


@pytest.mark.asyncio
async def test_create_embedding_context_length_error_is_400():
    api = MagicMock()
    api._report_error_event = AsyncMock()
    api._get_model_last_error = AsyncMock(side_effect=lambda uid, e: e)
    api.handle_request_limit_error = restful_api.RESTfulAPI.handle_request_limit_error
    model = MagicMock(uid="replica-uid")
    model.create_embedding = AsyncMock(
        side_effect=ContextLengthExceeded(
            "Embedding input uses at least 32769 tokens, exceeding "
            "max_model_len=32768",
            input_tokens=32769,
            max_model_len=32768,
        )
    )
    request = MagicMock()
    request.json = AsyncMock(return_value={"model": "embed-model", "input": "x"})

    with patch.object(restful_api, "require_model", AsyncMock(return_value=model)):
        with pytest.raises(HTTPException) as raised:
            await restful_api.RESTfulAPI.create_embedding(api, request)

    assert raised.value.status_code == 400
    assert "max_model_len=32768" in raised.value.detail
