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

from typing import Callable, Tuple, Type

from ...core import EmbeddingSpecV1
from ...embeddinggemma2 import MODEL_NAME as EMBEDDING_GEMMA2_NAME
from ...openembed import is_openembed_model
from ...ovis_vl import is_ovis_vl_model
from ...wemm import is_wemm_model
from .base import EngineMatch, VLLMEmbeddingAdapter
from .gemma import EmbeddingGemma2Adapter
from .jina import JinaOmniAdapter
from .openembed import OpenEmbedAdapter
from .ovis import OvisVLAdapter
from .qwen import Qwen3EmbeddingAdapter, Qwen3VLEmbeddingAdapter
from .wemm import WeMMAdapter

_ADAPTERS: Tuple[Tuple[Callable[[str], bool], Type[VLLMEmbeddingAdapter]], ...] = (
    (lambda name: name == EMBEDDING_GEMMA2_NAME, EmbeddingGemma2Adapter),
    (
        lambda name: name
        in {"jina-embeddings-v5.1-omni-nano", "jina-embeddings-v5.1-omni-small"},
        JinaOmniAdapter,
    ),
    (is_openembed_model, OpenEmbedAdapter),
    (is_ovis_vl_model, OvisVLAdapter),
    (is_wemm_model, WeMMAdapter),
    (lambda name: name.startswith("Qwen3-VL-Embedding"), Qwen3VLEmbeddingAdapter),
    (
        lambda name: name
        in {
            "Qwen3-Embedding-0.6B",
            "Qwen3-Embedding-4B",
            "Qwen3-Embedding-8B",
        },
        Qwen3EmbeddingAdapter,
    ),
)


def get_adapter_class(model_name: str) -> Type[VLLMEmbeddingAdapter]:
    for matches, adapter in _ADAPTERS:
        if matches(model_name):
            return adapter
    return VLLMEmbeddingAdapter


def match_adapter(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
    return get_adapter_class(model_name).match_spec(model_name, model_spec)
