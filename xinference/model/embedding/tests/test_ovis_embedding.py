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

from pathlib import Path

import pytest

from xinference._model_catalog import load_model_catalog
from xinference.api.schemas.requests import CreateEmbeddingRequest
from xinference.model.embedding import _install
from xinference.model.utils import get_engine_params_by_name_with_virtual_env

from ..core import create_embedding_model_instance
from ..embed_family import match_embedding
from ..multimodal import normalize_embedding_inputs


@pytest.mark.parametrize(
    "name,dimensions,max_tokens,engines,abilities",
    [
        (
            "Ovis-VL-Embedding-2B",
            2048,
            262144,
            {"sentence_transformers", "vllm"},
            ["embed_vision", "embed_video"],
        ),
        (
            "Ovis-VL-Embedding-9B",
            4096,
            262144,
            {"sentence_transformers", "vllm"},
            ["embed_vision", "embed_video"],
        ),
        (
            "Ovis-Omni-Embedding-3B",
            2048,
            32768,
            {"transformers"},
            ["embed_vision", "embed_video", "embed_audio"],
        ),
    ],
)
def test_ovis_catalog_and_engine_discovery(
    name, dimensions, max_tokens, engines, abilities
):
    specs = load_model_catalog(Path(__file__).parents[1] / "models")
    spec = next(item for item in specs if item["model_name"] == name)
    assert spec["dimensions"] == dimensions
    assert spec["max_tokens"] == max_tokens
    assert spec["model_ability"] == abilities
    assert spec["model_specs"] == [
        {
            "model_format": "pytorch",
            "model_src": {
                "huggingface": {
                    "model_id": f"ATH-MaaS/{name}",
                    "model_revision": "main",
                    "quantizations": ["none"],
                },
            },
        }
    ]

    _install()
    params = get_engine_params_by_name_with_virtual_env(
        "embedding", name, enable_virtual_env=True
    )
    assert isinstance(params, dict)
    assert {
        engine for engine, items in params.items() if isinstance(items, list)
    } == engines


def test_ovis_omni_uses_transformers_by_default_and_falls_back_to_huggingface(tmp_path):
    from ..transformers.ovis_omni import OvisOmniEmbeddingModel

    _install()
    name = "Ovis-Omni-Embedding-3B"
    family = match_embedding(name, download_hub="modelscope")
    assert family.model_specs[0].model_hub == "huggingface"
    model = create_embedding_model_instance(
        "ovis-omni", name, None, model_path=str(tmp_path), enable_virtual_env=True
    )
    assert isinstance(model, OvisOmniEmbeddingModel)
    assert model.model_family.model_engine == "transformers"


def test_ovis_omni_normalizes_ordered_media_from_api_inputs():
    model = "Ovis-Omni-Embedding-3B"
    request = CreateEmbeddingRequest(
        model=model,
        input=[
            "text",
            {"image_url": {"url": "frame.png"}, "text": "caption", "video": "clip.mp4"},
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": "sound.wav"}},
                    {
                        "type": "input_audio",
                        "input_audio": {"format": "wav", "data": "abcd"},
                    },
                ],
            },
        ],
    )

    messages = normalize_embedding_inputs(
        request.input, model_name=model, allow_audio=True
    )
    assert [sample[0]["content"] for sample in messages] == [
        [{"type": "text", "text": "text"}],
        [
            {"type": "image", "image": "frame.png"},
            {"type": "text", "text": "caption"},
            {"type": "video", "video": "clip.mp4"},
        ],
        [
            {"type": "audio", "audio": "sound.wav"},
            {"type": "audio", "audio": "data:audio/wav;base64,abcd"},
        ],
    ]


@pytest.mark.parametrize(
    "sample",
    [
        {"audio": "sound.wav"},
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": "sound.wav"}}
                    ],
                }
            ],
        },
    ],
)
def test_ovis_vl_rejects_audio_input(sample):
    with pytest.raises(ValueError, match="Ovis-VL-Embedding-2B does not support audio"):
        normalize_embedding_inputs(sample, model_name="Ovis-VL-Embedding-2B")
