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

import pytest

from xinference.api.schemas.requests import CreateEmbeddingRequest
from xinference.core.exceptions import InvalidModelRequestError
from xinference.model.utils import get_engine_params_by_name_with_virtual_env

from ..embed_family import (
    check_engine_by_model_name_and_engine_with_virtual_env,
    match_embedding,
)
from ..openembed import normalize_openembed_messages
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..vllm.core import VLLMEmbeddingModel
from ..wemm import normalize_wemm_inputs


@pytest.mark.parametrize(
    "size, dimensions", [("0.8B", 1024), ("2B", 2048), ("4B", 2560), ("9B", 4096)]
)
def test_openembed_builtin_sources_and_engines(size, dimensions):
    model_name = f"OpenEmbed-{size}"
    for hub, revision in (("huggingface", "main"), ("modelscope", "master")):
        family = match_embedding(model_name, "pytorch", "none", download_hub=hub)
        assert family.dimensions == dimensions
        assert family.max_tokens == 262144
        assert family.model_ability == ["embed_vision"]
        assert family.is_builtin
        spec = family.model_specs[0]
        assert spec.model_hub == hub
        assert spec.model_id == f"UCSC-VLAA/{model_name}"
        assert spec.model_revision == revision

    engines = get_engine_params_by_name_with_virtual_env(
        "embedding", model_name, enable_virtual_env=True
    )
    assert {
        engine for engine, params in engines.items() if isinstance(params, list)
    } == {
        "sentence_transformers",
        "vllm",
    }
    for engine, model_class in (
        ("sentence_transformers", SentenceTransformerEmbeddingModel),
        ("vllm", VLLMEmbeddingModel),
    ):
        assert (
            check_engine_by_model_name_and_engine_with_virtual_env(
                engine, model_name, "pytorch", "none"
            )
            is model_class
        )


def test_openembed_api_batch_uses_official_message_layout():
    inputs = [
        {"image": "one.png"},
        "some text",
        {
            "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": "two.png"}},
                {"type": "text", "text": "second"},
                {"type": "image", "image": "three.png"},
            ]
        },
    ]
    request = CreateEmbeddingRequest(model="OpenEmbed-0.8B", input=inputs)
    assert request.input == inputs
    assert [normalize_openembed_messages(item)[0]["content"] for item in inputs] == [
        [{"type": "image", "image": "one.png"}],
        [{"type": "text", "text": "some text"}],
        [
            {"type": "image", "image": "two.png"},
            {"type": "image", "image": "three.png"},
            {"type": "text", "text": "first second"},
        ],
    ]


def test_openembed_and_wemm_apply_their_own_message_order():
    sample = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "image_url", "image_url": {"url": "one.png"}},
                    {"type": "text", "text": "second"},
                ],
            }
        ]
    }
    image = {"type": "image", "image": "one.png"}
    assert normalize_openembed_messages(sample, prompt="Find: ") == [
        {
            "role": "user",
            "content": [image, {"type": "text", "text": "Find: first second"}],
        }
    ]
    assert normalize_wemm_inputs(sample) == [
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first"},
                    image,
                    {"type": "text", "text": "second"},
                ],
            }
        ]
    ]


def test_openembed_api_preserves_batch_of_two_key_dicts():
    inputs = [
        {"image": "one.png", "text": "caption"},
        {"role": "user", "content": [{"type": "text", "text": "search query"}]},
    ]
    assert CreateEmbeddingRequest(model="OpenEmbed-0.8B", input=inputs).input == inputs


@pytest.mark.parametrize(
    "sample",
    [
        {"video": "clip.mp4"},
        {"audio_url": {"url": "clip.wav"}},
        {"image_url": {"url": ""}},
        {"content": []},
        {"role": "system", "content": "system prompt"},
        {"messages": [{"content": "first"}, {"content": "second"}]},
    ],
)
def test_openembed_rejects_nonstandard_input(sample):
    with pytest.raises(InvalidModelRequestError, match="OpenEmbed"):
        normalize_openembed_messages(sample)
