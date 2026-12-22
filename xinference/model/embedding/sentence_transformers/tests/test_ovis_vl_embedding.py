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
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from .....core.exceptions import InvalidModelRequestError
from ....llm import media as media_loader
from ..core import SentenceTransformerEmbeddingModel


@pytest.fixture
def model(monkeypatch):
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = object
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    model = SentenceTransformerEmbeddingModel.__new__(SentenceTransformerEmbeddingModel)
    model.model_family = SimpleNamespace(model_name="Ovis-VL-Embedding-2B")
    model._model_name = model.model_family.model_name
    model._model_uid = "ovis"
    model._embedder = None
    model._native_embedding_dimensions = 2048
    model._model = MagicMock()
    model._clean_cache_if_needed = lambda *args: None
    return model


def test_ovis_vl_sentence_transformers_preserves_modalities_and_batch_order(
    model, monkeypatch
):
    monkeypatch.setenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", "true")
    media = b"video bytes"
    video_data_url = "data:video/mp4;base64," + base64.b64encode(media).decode()
    video_path = None

    def encode(inputs, **kwargs):
        nonlocal video_path
        assert kwargs["normalize_embeddings"] is True
        assert kwargs["convert_to_numpy"] is True
        assert [
            [part["type"] for part in sample[0]["content"]] for sample in inputs
        ] == [
            ["text"],
            ["image"],
            ["image", "text"],
            ["video"],
        ]
        assert inputs[1][0]["content"][0]["image"] == "/test/white space.png"
        video_path = Path(inputs[3][0]["content"][0]["video"])
        assert video_path.read_bytes() == media
        return np.eye(4, 2048, dtype=np.float32) * 0.997

    model._model.encode.side_effect = encode
    result = model._create_embedding(
        [
            "sentence",
            {"image": "file:///test/white%20space.png"},
            {"image": "image.jpg", "text": "caption"},
            {"video": video_data_url},
        ],
        dimensions=2048,
        normalize_embedding=False,
    )

    assert [item["index"] for item in result["data"]] == [0, 1, 2, 3]
    assert [np.argmax(item["embedding"]) for item in result["data"]] == [0, 1, 2, 3]
    assert np.linalg.norm(
        [item["embedding"] for item in result["data"]], axis=1
    ) == pytest.approx([1.0] * 4)
    assert result["usage"] == {"prompt_tokens": -1, "total_tokens": -1}
    assert video_path is not None and not video_path.exists()
    with pytest.raises(InvalidModelRequestError, match="native dimension 2048"):
        model._create_embedding("sentence", dimensions=256)


@pytest.mark.parametrize(
    "source,error",
    [
        ({"image": "file:///test/fixture.png"}, "Local file media urls are rejected"),
        ({"audio": "fixture.wav"}, "does not support audio input"),
        ({"video": "data:video/mp4;base64,%%"}, "Invalid base64 data URI"),
    ],
)
def test_ovis_vl_rejects_invalid_media_before_encoding(
    model, monkeypatch, source, error
):
    monkeypatch.delenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", raising=False)
    with pytest.raises(InvalidModelRequestError, match=error):
        model._create_embedding(source)
    model._model.encode.assert_not_called()


def test_ovis_vl_materializes_remote_media(model, monkeypatch):
    monkeypatch.setenv("XINFERENCE_MEDIA_BLOCK_PRIVATE_ADDRESS", "false")
    monkeypatch.setattr(
        media_loader, "fetch_media", lambda source, deadline: source.encode()
    )
    remote = "https://example.com/clip.mp4"
    media_path = None

    def encode(inputs, **kwargs):
        nonlocal media_path
        media_path = Path(inputs[0][0]["content"][0]["video"])
        assert media_path.read_bytes() == remote.encode()
        return np.eye(1, 2048, dtype=np.float32)

    model._model.encode.side_effect = encode
    model._create_embedding({"video": remote})
    assert media_path is not None and not media_path.exists()
