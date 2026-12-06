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

from unittest.mock import Mock

import pytest
from PIL import Image

from xinference.api.schemas.requests import CreateEmbeddingRequest
from xinference.core.exceptions import InvalidModelRequestError
from xinference.model.utils import get_engine_params_by_name_with_virtual_env

from ..embed_family import (
    check_engine_by_model_name_and_engine_with_virtual_env,
    match_embedding,
)
from ..openembed import (
    load_openembed_image,
    normalize_openembed_messages,
    truncate_openembed_input,
)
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


@pytest.mark.parametrize("prompt", [0, 42, False])
def test_openembed_rejects_non_string_prompts(prompt):
    with pytest.raises(InvalidModelRequestError, match="prompt must be a string"):
        normalize_openembed_messages("text", prompt=prompt)


@pytest.mark.parametrize("size", [(201, 1), (1, 201), (0, 1)])
def test_openembed_rejects_image_dimensions_outside_processor_limits(size):
    image = Image.new("RGB", size)
    with pytest.raises(InvalidModelRequestError, match="aspect ratio"):
        load_openembed_image(image)


def test_openembed_accepts_the_processor_aspect_ratio_boundary():
    image = Image.new("RGB", (200, 1))
    assert load_openembed_image(image) is image


@pytest.mark.parametrize("limit, expected", [(0, ""), (2, "first second")])
def test_truncate_openembed_spends_one_budget_on_assembled_text(limit, expected):
    sample = {
        "messages": [
            {
                "content": [
                    {"type": "text", "text": "first second"},
                    {"type": "image_url", "image_url": {"url": "one.png"}},
                    {"type": "text", "text": "third fourth"},
                ]
            }
        ]
    }
    truncate_text = Mock(return_value=expected)

    truncated = truncate_openembed_input(sample, limit, truncate_text)

    truncate_text.assert_called_once_with("first second third fourth", limit)
    assert normalize_openembed_messages(truncated, prompt="Find: ") == [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "one.png"},
                {"type": "text", "text": "Find: " + expected},
            ],
        }
    ]
    assert sample["messages"][0]["content"][0]["text"] == "first second"


@pytest.mark.parametrize("content_type", [None, 1])
def test_openembed_strict_content_type_keeps_wemm_aliases(content_type):
    sample = {"content": [{"type": content_type, "text": "caption"}]}
    with pytest.raises(InvalidModelRequestError, match="content type"):
        normalize_openembed_messages(sample)
    assert normalize_wemm_inputs(sample) == [
        [{"role": "user", "content": [{"type": "text", "text": "caption"}]}]
    ]
