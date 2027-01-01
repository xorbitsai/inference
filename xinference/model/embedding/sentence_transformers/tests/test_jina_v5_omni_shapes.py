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

"""Regression tests for jina-embeddings-v5-omni input/output shape handling.

These tests exercise the dict/str dispatch path and the tail re-wrap
interaction without spinning up a real SentenceTransformer model.
"""

# CI: linux

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


@pytest.fixture
def omni_model():
    """Build a minimal SentenceTransformerEmbeddingModel-like object.

    Only the bits exercised by ``_create_embedding`` are populated; everything
    else stays as ``MagicMock`` so unrelated attribute access does not blow up.
    """
    from ..core import SentenceTransformerEmbeddingModel

    inst = SentenceTransformerEmbeddingModel.__new__(SentenceTransformerEmbeddingModel)
    inst.model_family = SimpleNamespace(model_name="jina-embeddings-v5-omni-nano")
    inst._model_name = "jina-embeddings-v5-omni-nano"
    inst._model_uid = "uid"
    inst._embedder = None
    inst._kwargs = {}
    # mock the underlying SentenceTransformer.encode
    inst._model = MagicMock()
    # default behavior: return (1, 4) ndarray to simulate single-item batch
    inst._model.encode = MagicMock(
        side_effect=lambda objs, **kw: np.ones((len(objs), 4), dtype=np.float32)
    )
    inst._fix_langchain_openai_inputs = lambda x: x
    inst._clean_cache_if_needed = lambda *a, **kw: None
    inst._text_length = lambda s: 1
    return inst


class TestOmniSingleString:
    """Single ``str`` input must produce a flat 1-D vector, not nested."""

    def test_single_string_returns_flat_vector(self, omni_model):
        out = omni_model._create_embedding("hello")
        assert len(out["data"]) == 1
        emb = out["data"][0]["embedding"]
        assert isinstance(emb, list)
        # must be flat list of floats, not nested
        assert all(isinstance(v, float) for v in emb)
        assert len(emb) == 4


class TestOmniSingleDict:
    """Single ``dict`` input (e.g. {"image": "..."}) must not iterate keys."""

    def test_single_image_dict_returns_flat_vector(self, omni_model):
        out = omni_model._create_embedding({"image": "/tmp/x.jpg"})
        assert len(out["data"]) == 1
        emb = out["data"][0]["embedding"]
        assert all(isinstance(v, float) for v in emb)
        # the underlying encode received the URL, not the dict key
        called_with = omni_model._model.encode.call_args.args[0]
        assert called_with == ["/tmp/x.jpg"]


class TestOmniList:
    """List inputs preserve cardinality and ordering."""

    def test_list_of_strings(self, omni_model):
        out = omni_model._create_embedding(["a", "b", "c"])
        assert len(out["data"]) == 3
        for d in out["data"]:
            assert all(isinstance(v, float) for v in d["embedding"])

    def test_mixed_list_text_and_image_dict(self, omni_model):
        out = omni_model._create_embedding([{"text": "hello"}, {"image": "/tmp/y.jpg"}])
        assert len(out["data"]) == 2
        called_with = omni_model._model.encode.call_args.args[0]
        assert called_with == ["hello", "/tmp/y.jpg"]


@pytest.fixture(params=["nano", "small"])
def v51_model(omni_model, request):
    name = f"jina-embeddings-v5.1-omni-{request.param}"
    omni_model.model_family.model_name = name
    omni_model._model_name = name
    omni_model._native_embedding_dimensions = 4
    omni_model._model.prompts = {"query": "Query: ", "document": "Document: "}
    return omni_model


@pytest.mark.parametrize(
    "task, expected_task, prefix",
    [
        (None, "retrieval", "Document: "),
        ("retrieval.query", "retrieval", "Query: "),
        ("document", "retrieval", "Document: "),
        ("text-matching", "text-matching", "Document: "),
        ("classification", "classification", "Document: "),
        ("clustering", "clustering", "Document: "),
    ],
)
def test_v51_adapters_and_literal_text(v51_model, task, expected_task, prefix):
    # The official wrapper treats unprefixed URLs as media, even for text.
    text = "https://example.com/photo.jpg"
    v51_model._create_embedding({"text": text}, task=task)
    call = v51_model._model.encode.call_args
    assert call.args[0] == [prefix + text]
    assert call.kwargs["task"] == expected_task
    assert "prompt_name" not in call.kwargs


def test_v51_load_default_and_request_override(v51_model):
    adapter = v51_model._adapter
    assert adapter.model_kwargs(None) == {"default_task": "retrieval"}
    v51_model._kwargs.update(default_task="clustering", dimensions=3)
    assert adapter.model_kwargs(None) == {"default_task": "clustering"}
    v51_model._create_embedding("cat")
    options = v51_model._model.encode.call_args.kwargs
    assert (options["task"], options["truncate_dim"]) == ("clustering", 3)
    v51_model._create_embedding("cat", task="retrieval", prompt_name="query")
    call = v51_model._model.encode.call_args
    assert call.args[0] == ["Query: cat"]
    assert call.kwargs["task"] == "retrieval"


def test_v51_launch_dimensions_allow_wider_unnormalized_request(v51_model):
    v51_model._model_path = "/model"
    v51_model._device = "cpu"
    v51_model._kwargs["dimensions"] = 2
    model_cls = MagicMock(return_value=v51_model._model)
    v51_model._adapter.load_model(model_cls, None, 2)
    assert model_cls.call_args.kwargs["truncate_dim"] is None

    for options, width in [({}, 2), ({"dimensions": 3}, 3)]:
        result = v51_model._create_embedding(
            "cat", normalize_embedding=False, **options
        )
        assert result["data"][0]["embedding"] == [1.0] * width
        assert "truncate_dim" not in v51_model._model.encode.call_args.kwargs


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, [0.6, 0.8]),
        ({"normalize_embeddings": True}, [0.6, 0.8]),
        ({"normalize_embeddings": False}, [3, 4]),
    ],
)
def test_v51_multimodal_fusion_and_order(v51_model, options, expected):
    from PIL import Image

    image_url = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAA"
        "DElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    )
    text = "https://example.com/literal-text"
    paths = []

    def encode(samples, **kwargs):
        assert kwargs["task"] == "retrieval"
        if options.get("normalize_embeddings", True):
            assert kwargs["truncate_dim"] == 2
        else:
            # Jina's wrapper would normalize the prefix even with the opt-out.
            assert "truncate_dim" not in kwargs
        width = kwargs.get("truncate_dim")
        if isinstance(samples[0], str):
            assert samples == ["Query: sky"]
            return np.array([3.0, 4.0, 12.0, 0.0])[:width]
        assert kwargs["prompt_name"] == "query"
        image, fused, av = samples
        assert isinstance(image[0], Image.Image)
        assert not isinstance(fused[0], str) and str(fused[0]) == text
        assert isinstance(fused[1], Image.Image)
        paths.extend(Path(part) for part in av)
        assert [p.read_bytes() for p in paths] == [b"audio", b"video"]
        return np.array([[1, 0, 2, 0], [4, 3, 12, 0], [-1, 0, 3, 0]])[:, :width]

    v51_model._model.encode.side_effect = encode
    result = v51_model._create_embedding(
        [
            {"image_url": {"url": image_url}},
            "sky",
            {"text": text, "image": image_url},
            {
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"format": "wav", "data": "YXVkaW8="},
                    },
                    {
                        "type": "video_url",
                        "video_url": {"url": "data:video/mp4;base64,dmlkZW8="},
                    },
                ]
            },
        ],
        dimensions=2,
        task="query",
        **options,
    )
    assert [d["index"] for d in result["data"]] == [0, 1, 2, 3]
    assert [d["embedding"] for d in result["data"]] == [
        [1, 0],
        expected,
        expected[::-1],
        [-1, 0],
    ]
    assert result["usage"]["total_tokens"] == 4
    assert all(not path.exists() for path in paths)


def test_v51_single_fused_input_and_invalid_requests(v51_model, monkeypatch):
    from .....core.exceptions import InvalidModelRequestError

    result = v51_model._create_embedding(
        {"text": "music", "audio": "data:audio/wav;base64,YXVkaW8="},
        task="classification",
    )
    assert len(result["data"]) == 1
    call = v51_model._model.encode.call_args
    assert call.kwargs["task"] == "classification"
    assert call.kwargs["prompt_name"] == "document"
    assert len(call.args[0]) == 1 and len(call.args[0][0]) == 2

    monkeypatch.delenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", raising=False)
    for sample, options in [
        ([], {}),
        ({"content": []}, {}),
        ("cat", {"dimensions": 0}),
        ("cat", {"dimensions": 5}),
        ({"audio": "/tmp/not-permitted.wav"}, {}),
        ("cat", {"task": "unknown"}),
        ("cat", {"task": "classification", "prompt_name": "query"}),
        ("cat", {"task": "document", "prompt_name": "query"}),
        ("cat", {"prompt": "https://example.com/"}),
    ]:
        with pytest.raises(InvalidModelRequestError):
            v51_model._create_embedding(sample, **options)
    v51_model._model.encode.assert_called_once()


@pytest.mark.parametrize("options", [{"default_task": "invalid"}, {"dimensions": -1}])
def test_v51_invalid_launch_options(v51_model, options):
    from .....core.exceptions import InvalidModelRequestError

    v51_model._kwargs.update(options)
    with pytest.raises(InvalidModelRequestError):
        v51_model._adapter.validate_launch_options()
