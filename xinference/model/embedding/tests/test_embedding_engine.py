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

from typing import Optional
from unittest.mock import Mock, patch

import pytest

from ..cache_manager import EmbeddingCacheManager
from ..core import create_embedding_model_instance
from ..embed_family import EMBEDDING_ENGINES, match_embedding
from ..llama_cpp.core import XllamaCppEmbeddingModel
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..vllm.core import VLLMEmbeddingModel

MODEL = "bge-small-en-v1.5"


@pytest.mark.parametrize(
    "size,revision",
    [
        ("0.6B", "370f27d7550e0def9b39c1f16d3fbaa13aa67728"),
        ("4B", "f4602530db1d980e16da9d7d3a70294cf5c190be"),
        ("8B", "69d0e58a13e463cd99a9b83e3f5fee7c10265fab"),
    ],
)
def test_qwen3_embedding_gguf_uses_eos_fixed_revision(size: str, revision: str):
    name = f"Qwen3-Embedding-{size}"
    family = match_embedding(name, model_format="ggufv2", download_hub="huggingface")
    spec = family.model_specs[0]

    # These official GGUFs declare last-token pooling and automatic EOS.
    assert spec.model_revision == revision


@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_invalid_embedding_engine_is_rejected_before_download(enable_virtual_env):
    cache = Mock(side_effect=AssertionError("An invalid engine reached caching"))
    with patch.object(EmbeddingCacheManager, "cache", cache):
        with pytest.raises(ValueError) as exc_info:
            create_embedding_model_instance(
                "uid", MODEL, "not-an-engine", enable_virtual_env=enable_virtual_env
            )
    assert (
        str(exc_info.value) == f"Model {MODEL} cannot be run on engine not-an-engine."
    )
    cache.assert_not_called()


@pytest.mark.parametrize(
    "model_engine,model_path",
    [
        ("sentence_transformers", None),
        (None, None),
        ("sentence_transformers", "/models/mine"),
    ],
)
def test_valid_embedding_engine_still_caches_the_model(
    model_engine: Optional[str], model_path: Optional[str]
):
    with patch.object(
        EmbeddingCacheManager, "cache", return_value="/cache/model"
    ) as cache:
        model = create_embedding_model_instance(
            "uid",
            MODEL,
            model_engine,
            model_path=model_path,
            enable_virtual_env=False,
        )
    # An explicit model_path is used as given and never cached.
    assert cache.call_count == (0 if model_path else 1)
    assert isinstance(model, SentenceTransformerEmbeddingModel)
    assert model._model_path == (model_path or "/cache/model")
    assert model.model_family.model_engine == "sentence_transformers"


def test_virtualenv_marker_engine_is_still_accepted_and_cached():
    # vLLM is a declared virtualenv engine of this model but not a registered one
    # here: only the virtualenv-aware lookup accepts it.
    model_name = "Qwen3-VL-Embedding-2B"
    engines = dict(EMBEDDING_ENGINES.get(model_name, {}))
    engines.pop("vllm", None)
    with (
        patch.dict(EMBEDDING_ENGINES, {model_name: engines}),
        patch.object(
            EmbeddingCacheManager, "cache", return_value="/cache/model"
        ) as cache,
    ):
        model = create_embedding_model_instance(
            "uid", model_name, "vllm", enable_virtual_env=True
        )
    cache.assert_called_once_with()
    assert isinstance(model, VLLMEmbeddingModel)


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize(
    "model_format,quantization,model_engine,expected_engine",
    [
        ("ggufv2", "Q8_0", None, "llama.cpp"),
        (None, "Q8_0", None, "llama.cpp"),
        ("pytorch", None, None, "sentence_transformers"),
        (None, None, None, "sentence_transformers"),
        ("ggufv2", "Q8_0", "llama.cpp", "llama.cpp"),
        ("pytorch", None, "vllm", "vllm"),
        ("GGUFv2", "Q8_0", None, "llama.cpp"),
        ("GGUFv2", "Q8_0", "llama.cpp", "llama.cpp"),
        ("PyTorch", None, None, "sentence_transformers"),
        ("PyTorch", None, "vllm", "vllm"),
    ],
)
def test_embedding_engine_uses_matched_spec_default(
    model_format, quantization, model_engine, expected_engine, enable_virtual_env
):
    model_name = "Qwen3-Embedding-0.6B"
    classes = {
        "llama.cpp": XllamaCppEmbeddingModel,
        "sentence_transformers": SentenceTransformerEmbeddingModel,
        "vllm": VLLMEmbeddingModel,
    }
    # Register the engines without requiring their optional runtime libraries.
    engines = {
        engine: [
            {
                "model_name": model_name,
                "model_format": "ggufv2" if engine == "llama.cpp" else "pytorch",
                "quantization": "Q8_0" if engine == "llama.cpp" else "none",
                "embedding_class": cls,
            }
        ]
        for engine, cls in classes.items()
    }
    with (
        patch.dict(EMBEDDING_ENGINES, {model_name: engines}),
        patch.object(
            EmbeddingCacheManager, "cache", return_value="/cache/model"
        ) as cache,
    ):
        model = create_embedding_model_instance(
            "uid",
            model_name,
            model_engine,
            model_format=model_format,
            quantization=quantization,
            enable_virtual_env=enable_virtual_env,
        )
    cache.assert_called_once_with()
    assert isinstance(model, classes[expected_engine])
    assert model.model_family.model_engine == expected_engine
    if model_format:
        assert model.model_family.model_specs[0].model_format == model_format.lower()


@pytest.mark.parametrize("enable_virtual_env", [False, True])
@pytest.mark.parametrize("quantization", ["q8_0", "Q8_0", None])
def test_gguf_embedding_uses_matched_spec_quantization(
    quantization, enable_virtual_env
):
    model_name = "Qwen3-Embedding-0.6B"
    engines = {
        "llama.cpp": [
            {
                "model_name": model_name,
                "model_format": "ggufv2",
                "quantization": "Q8_0",
                "embedding_class": XllamaCppEmbeddingModel,
            }
        ]
    }
    with (
        patch.dict(EMBEDDING_ENGINES, {model_name: engines}),
        patch.object(EmbeddingCacheManager, "cache", return_value="/cache/model"),
    ):
        model = create_embedding_model_instance(
            "uid",
            model_name,
            "llama.cpp",
            model_format="ggufv2",
            quantization=quantization,
            enable_virtual_env=enable_virtual_env,
        )
    assert isinstance(model, XllamaCppEmbeddingModel)
    # The GGUF file name is rendered from this value, so it must be the
    # quantization of the matched spec, spelled as registered.
    assert model._quantization == model._model_spec.quantization
    if quantization:
        assert model._quantization == "Q8_0"
