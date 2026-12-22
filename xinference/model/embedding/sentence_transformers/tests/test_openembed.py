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

import asyncio
import base64
import sys
from io import BytesIO
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

from .....core.exceptions import InvalidModelRequestError
from ....batch import BatchMixin
from ..adapters import openembed as openembed_adapter
from ..core import SentenceTransformerEmbeddingModel


@pytest.fixture
def openembed(monkeypatch):
    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.__version__ = "6.3.0"
    sentence_transformers.SentenceTransformer = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)

    model = SentenceTransformerEmbeddingModel.__new__(SentenceTransformerEmbeddingModel)
    model.model_family = SimpleNamespace(model_name="OpenEmbed-0.8B", dimensions=1024)
    model._model_name = model.model_family.model_name
    model._model_uid = "openembed"
    model._model_path = "openembed-files"
    model._device = "cpu"
    model._embedder = None
    model._kwargs = {}
    model._model = sentence_transformers.SentenceTransformer.return_value
    model._fix_langchain_openai_inputs = lambda value: value
    model._clean_cache_if_needed = lambda *args, **kwargs: None
    return model


def test_load_uses_official_st_configuration(openembed, monkeypatch):
    import sentence_transformers

    from .... import utils as model_utils

    monkeypatch.setattr(openembed_adapter, "_openembed_version_error", lambda: None)
    monkeypatch.setattr(model_utils, "neutralize_broken_torchcodec", lambda: None)
    openembed._model.get_embedding_dimension.return_value = 1024
    openembed.load()

    sentence_transformers.SentenceTransformer.assert_called_once_with(
        "openembed-files",
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"dtype": torch.bfloat16},
        processor_kwargs={"use_fast": False},
    )
    assert openembed._native_embedding_dimensions == 1024


async def test_batch_image_and_text_then_text_only(openembed):
    buffer = BytesIO()
    Image.new("L", (8, 8), 37).save(buffer, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    openembed._model.encode.side_effect = [
        torch.tensor([[3.0, 4.0, 0.0], [0.0, 3.0, 4.0], [0.0, 0.0, 2.0]]),
        torch.tensor([[0.0, 2.0, 0.0]]),
    ]

    BatchMixin.__init__(
        openembed, openembed.create_embedding, batch_size=8, batch_interval=0.01
    )
    try:
        result = await openembed.create_embedding(
            [
                {"image": image},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": image}},
                        {"type": "text", "text": "this image"},
                    ],
                },
                "text within the image batch",
            ],
            batch_size=3,
        )
        text_result = await openembed.create_embedding("text after the image batch")
    finally:
        if openembed._process_batch_task is not None:
            openembed._process_batch_task.cancel()
            await asyncio.gather(openembed._process_batch_task, return_exceptions=True)

    (image_args, image_kwargs), (text_args, text_kwargs) = (
        openembed._model.encode.call_args_list
    )
    image_only, mixed, text_only = [entry[0]["content"] for entry in image_args[0]]
    assert [item["type"] for item in image_only] == ["image"]
    assert [item["type"] for item in mixed] == ["image", "text"]
    for item in [image_only[0], mixed[0]]:
        assert item["image"].mode == "RGB"
        assert item["image"].getpixel((0, 0)) == (37, 37, 37)
    assert mixed[1]["text"] == "describe this image"
    assert text_only == [{"type": "text", "text": "text within the image batch"}]
    assert text_args[0] == [
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "text after the image batch"}],
            }
        ]
    ]
    assert image_kwargs["batch_size"] == 3
    assert text_kwargs["batch_size"] == 32
    assert [row["index"] for row in result["data"]] == [0, 1, 2]
    assert result["data"][0]["embedding"] == pytest.approx([0.6, 0.8, 0.0])
    assert result["data"][1]["embedding"] == pytest.approx([0.0, 0.6, 0.8])
    assert result["data"][2]["embedding"] == [0.0, 0.0, 1.0]
    assert text_result["data"][0]["embedding"] == [0.0, 1.0, 0.0]
    assert (
        result["usage"]
        == text_result["usage"]
        == {
            "prompt_tokens": -1,
            "total_tokens": -1,
        }
    )


def test_rejects_non_native_dimension(openembed):
    with pytest.raises(InvalidModelRequestError, match="dimensions=1024"):
        openembed._create_embedding("text", dimensions=512)

    openembed._model.encode.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, None])
def test_rejects_invalid_batch_sizes_before_encoding(openembed, batch_size):
    with pytest.raises(InvalidModelRequestError, match="batch_size"):
        openembed._create_embedding("text", batch_size=batch_size)

    openembed._model.encode.assert_not_called()
