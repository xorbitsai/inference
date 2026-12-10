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
from unittest.mock import Mock, call

import pytest
from PIL import Image

from .....core.exceptions import InvalidModelRequestError
from ....llm.media import XINFERENCE_ENV_MEDIA_ALLOW_LOCAL_PATH
from ..core import VLLMEmbeddingModel


@pytest.fixture
def model(monkeypatch, tmp_path):
    template = tmp_path / "embedding_chat_template.jinja"
    template.write_text("{{ messages }}<embedding>", encoding="utf-8")
    vllm = ModuleType("vllm")
    vllm.__version__ = "0.34.0"
    vllm.PoolingParams = SimpleNamespace
    vllm.LLM = Mock()
    config = ModuleType("vllm.config")
    config.PoolerConfig = SimpleNamespace
    for name, module in {
        "vllm": vllm,
        "vllm.config": config,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        "xinference.model.embedding.vllm.core.is_vacc_available", lambda: False
    )
    family = SimpleNamespace(
        model_name="OpenEmbed-0.8B", dimensions=1024, model_specs=[None]
    )
    embedding_model = VLLMEmbeddingModel(
        "replica", str(tmp_path), family, limit_mm_per_prompt={"image": 1}
    )
    embedding_model.load()
    mm_config = embedding_model._model.model_config.get_multimodal_config()
    mm_config.get_limit_per_prompt.return_value = 1
    embedding_model._clean_cache_if_needed = Mock()
    return embedding_model


def test_openembed_vllm_load_configures_last_token_pooling(model):
    sys.modules["vllm"].LLM.assert_called_once_with(
        model=model._model_path,
        runner="pooling",
        pooler_config=SimpleNamespace(
            task="embed", seq_pooling_type="LAST", use_activation=True
        ),
        gpu_memory_utilization=0.6,
        max_model_len=16384,
        limit_mm_per_prompt={"image": 1, "video": 0},
    )
    assert not model._native_pooling
    assert model._adapter._chat_template == "{{ messages }}<embedding>"


def test_openembed_vllm_batches_modalities_and_keeps_result_order(model):
    def image_url(image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    red_image = Image.new("RGB", (8, 8), "red")
    blue_image = Image.new("RGB", (8, 8), "blue")
    red, blue = image_url(red_image), image_url(blue_image)
    model._tokenizer.apply_chat_template.side_effect = [
        "red<embedding>",
        "blue and caption<embedding>",
        "text<embedding>",
    ]
    model._model.embed.side_effect = [
        [
            SimpleNamespace(
                outputs=SimpleNamespace(embedding=[1.0, 0.0]),
                prompt_token_ids=[11, 12, 248077],
            ),
            SimpleNamespace(
                outputs=SimpleNamespace(embedding=[0.0, 1.0]),
                prompt_token_ids=[21, 22, 23, 248077],
            ),
        ],
        [
            SimpleNamespace(
                outputs=SimpleNamespace(embedding=[-1.0, 0.0]),
                prompt_token_ids=[31, 248077],
            )
        ],
    ]

    image_batch = model._create_embedding(
        [{"image": red}, {"text": "caption", "image": blue}]
    )
    text_batch = model._create_embedding(
        ["text"], dimensions=1024, normalize_embedding=False
    )

    expected_contents = [
        [{"type": "image", "image": red}],
        [{"type": "image", "image": blue}, {"type": "text", "text": "caption"}],
        [{"type": "text", "text": "text"}],
    ]
    assert model._tokenizer.apply_chat_template.call_args_list == [
        call(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=False,
            chat_template=model._adapter._chat_template,
        )
        for content in expected_contents
    ]
    assert model._model.embed.call_args_list == [
        call(
            prompts,
            use_tqdm=False,
            pooling_params=SimpleNamespace(dimensions=None, use_activation=True),
            tokenization_kwargs={"add_special_tokens": False},
        )
        for prompts in (
            [
                {
                    "prompt": "red<embedding>",
                    "multi_modal_data": {"image": red_image},
                },
                {
                    "prompt": "blue and caption<embedding>",
                    "multi_modal_data": {"image": blue_image},
                },
            ],
            [{"prompt": "text<embedding>"}],
        )
    ]
    assert [entry["index"] for entry in image_batch["data"]] == [0, 1]
    assert [entry["embedding"] for entry in image_batch["data"]] == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]
    assert image_batch["usage"]["prompt_tokens"] == 7
    assert text_batch["data"][0]["embedding"] == [-1.0, 0.0]
    assert text_batch["usage"]["prompt_tokens"] == 2


@pytest.mark.parametrize("image_limit", [0, 1])
def test_openembed_vllm_rejects_an_excess_image_per_prompt(model, image_limit):
    mm_config = model._model.model_config.get_multimodal_config()
    mm_config.get_limit_per_prompt.return_value = image_limit

    with pytest.raises(InvalidModelRequestError, match=f"At most {image_limit} image"):
        model._create_embedding({"image": ["unused.png"] * (image_limit + 1)})

    mm_config.get_limit_per_prompt.assert_called_once_with("image")
    model._tokenizer.apply_chat_template.assert_not_called()
    model._model.embed.assert_not_called()


def test_openembed_vllm_rejects_non_native_dimensions(model):
    with pytest.raises(InvalidModelRequestError, match="native embedding dimension"):
        model._create_embedding("text", dimensions=512)
    model._model.embed.assert_not_called()


def test_openembed_vllm_honors_local_media_policy(model, monkeypatch, tmp_path):
    monkeypatch.setenv(XINFERENCE_ENV_MEDIA_ALLOW_LOCAL_PATH, "false")
    image = tmp_path / "local.png"
    Image.new("RGB", (8, 8)).save(image)
    with pytest.raises(InvalidModelRequestError, match="Local file media urls"):
        model._create_embedding({"image": image.as_uri()})
    model._model.embed.assert_not_called()


@pytest.mark.asyncio
async def test_openembed_vllm_invalid_input_does_not_fail_concurrent_request(model):
    model._tokenizer.apply_chat_template.return_value = "text<embedding>"
    model._model.embed.return_value = [
        SimpleNamespace(
            outputs=SimpleNamespace(embedding=[1.0, 0.0]),
            prompt_token_ids=[11, 248077],
        )
    ]
    try:
        invalid, valid = await asyncio.gather(
            model.create_embedding({"video": "clip.mp4"}),
            model.create_embedding("text"),
            return_exceptions=True,
        )
    finally:
        if model._process_batch_task is not None:
            model._process_batch_task.cancel()
            await asyncio.gather(model._process_batch_task, return_exceptions=True)

    assert isinstance(invalid, InvalidModelRequestError)
    assert valid["data"][0]["embedding"] == [1.0, 0.0]
    model._model.embed.assert_called_once()
