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
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from .....core.exceptions import InvalidModelRequestError
from ..core import VLLMEmbeddingModel


@pytest.mark.parametrize("size,dimensions", [("2B", 2048), ("9B", 4096)])
@pytest.mark.parametrize("skip_mm_profiling", [None, False])
def test_ovis_vl_vllm_loads_official_model_subfolder_and_uses_last_pooling(
    monkeypatch, tmp_path, size, dimensions, skip_mm_profiling
):
    subfolder = tmp_path / "model"
    subfolder.mkdir()
    template = "embedding template"
    (subfolder / "sentence_bert_config.json").write_text(
        json.dumps(
            {"processing_kwargs": {"chat_template": {"chat_template": template}}}
        ),
        encoding="utf-8",
    )
    prompt = "Represent the user's input."
    (tmp_path / "config_sentence_transformers.json").write_text(
        json.dumps(
            {"prompts": {"document": prompt}, "default_prompt_name": "document"}
        ),
        encoding="utf-8",
    )
    llm = MagicMock()
    config_module = types.ModuleType("vllm.config")
    config_module.PoolerConfig = SimpleNamespace
    vllm = types.ModuleType("vllm")
    vllm.LLM = llm
    vllm.PoolingParams = SimpleNamespace
    vllm.__version__ = "0.34.0"
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", config_module)

    model = VLLMEmbeddingModel.__new__(VLLMEmbeddingModel)
    model.model_family = SimpleNamespace(
        model_name=f"Ovis-VL-Embedding-{size}", dimensions=dimensions, max_tokens=262144
    )
    model._model_path = str(tmp_path)
    model._context_length = None
    model._kwargs = {"max_model_len": 8192}
    if skip_mm_profiling is not None:
        model._kwargs["skip_mm_profiling"] = skip_mm_profiling
    model.load()

    assert llm.call_args.kwargs == {
        "model": str(subfolder),
        "runner": "pooling",
        "convert": "embed",
        "pooler_config": SimpleNamespace(seq_pooling_type="LAST", use_activation=True),
        "gpu_memory_utilization": 0.6,
        "max_model_len": 8192,
        "skip_mm_profiling": skip_mm_profiling is None,
    }
    assert model._adapter._chat_template == template
    assert model._adapter._prompts == {"document": prompt}
    assert model._adapter._default_prompt_name == "document"
    assert model._prepare_embedding(
        "sentence", dimensions=dimensions, normalize_embedding=False
    )[1] == SimpleNamespace(dimensions=None, use_activation=True)
    with pytest.raises(
        InvalidModelRequestError, match=f"native dimension {dimensions}"
    ):
        model._prepare_embedding("sentence", dimensions=256)


def test_ovis_vl_vllm_renders_official_instruction_and_keeps_modalities(monkeypatch):
    fake_utils = types.ModuleType("vllm.multimodal.utils")
    fake_utils.fetch_image = MagicMock(return_value="decoded image")
    fake_utils.fetch_video = MagicMock(return_value="decoded video")
    monkeypatch.setitem(sys.modules, "vllm.multimodal.utils", fake_utils)
    model = VLLMEmbeddingModel.__new__(VLLMEmbeddingModel)
    model.model_family = SimpleNamespace(model_name="Ovis-VL-Embedding-2B")
    model._adapter._prompts = {"document": "Represent the user's input."}
    model._adapter._default_prompt_name = "document"
    model._model = MagicMock()
    model._tokenizer = MagicMock()
    model._tokenizer.apply_chat_template.side_effect = [
        "text",
        "image",
        "mixed",
        "video",
    ]
    model._adapter._chat_template = "embedding template"
    pool_params = object()
    video_url = "data:video/mp4;base64,dmlkZW8="
    image_url = "data:image/png;base64,aW1hZ2U="

    model._adapter.encode(
        [
            "sentence",
            {"image": image_url},
            {"image": image_url, "text": "caption"},
            {"video": video_url},
        ],
        pool_params,
    )

    assert model._tokenizer.apply_chat_template.call_args_list[2].args[0] == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Represent the user's input."}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_url},
                {"type": "text", "text": "caption"},
            ],
        },
    ]
    assert model._tokenizer.apply_chat_template.call_args.kwargs == {
        "tokenize": False,
        "add_generation_prompt": False,
        "chat_template": "embedding template",
    }
    fake_utils.fetch_video.assert_called_once_with(
        video_url, video_io_kwargs={"num_frames": -1}
    )
    model._model.embed.assert_called_once_with(
        [
            {"prompt": "text"},
            {"prompt": "image", "multi_modal_data": {"image": "decoded image"}},
            {"prompt": "mixed", "multi_modal_data": {"image": "decoded image"}},
            {
                "prompt": "video",
                "multi_modal_data": {"video": ["decoded video"]},
                "mm_processor_kwargs": {"do_sample_frames": True},
            },
        ],
        use_tqdm=False,
        pooling_params=pool_params,
    )

    monkeypatch.delenv("XINFERENCE_MEDIA_ALLOW_LOCAL_PATH", raising=False)
    with pytest.raises(
        InvalidModelRequestError, match="Local file media urls are rejected"
    ):
        model._adapter.encode({"image": "file:///tmp/image.png"}, pool_params)
    assert model._model.embed.call_count == 1
