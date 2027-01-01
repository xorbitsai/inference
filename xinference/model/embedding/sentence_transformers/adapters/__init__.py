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
from ...mistral import MODEL_NAME as MISTRAL_EMBED_NAME
from ...omnievie import MODEL_NAME as OMNIEVIE_NAME
from ...openembed import is_openembed_model
from ...ovis_vl import is_ovis_vl_model
from ...wemm import is_wemm_model
from ...wemm_omni import is_wemm_omni_model
from .base import EngineMatch, SentenceTransformerAdapter
from .clip import ClipAdapter, JinaClipAdapter
from .gemma import EmbeddingGemma2Adapter
from .jina import JinaOmniAdapter, JinaTaskAdapter, JinaV4Adapter
from .mistral import MistralAdapter
from .nemotron import NemotronAdapter
from .omnievie import OmniEVIEAdapter
from .openembed import OpenEmbedAdapter
from .ovis import OvisVLAdapter
from .qwen import GTEQwen2Adapter, Qwen3Adapter
from .qwen3_vl import Qwen3VLAdapter
from .wemm import WeMMAdapter
from .wemm_omni import WeMMOmniAdapter

# Keep model selection here so discovery and the loaded engine use the same adapter.
_ADAPTERS: Tuple[
    Tuple[Callable[[str], bool], Type[SentenceTransformerAdapter]], ...
] = (
    (lambda name: name == EMBEDDING_GEMMA2_NAME, EmbeddingGemma2Adapter),
    (lambda name: name.startswith("Nemotron-3.5-Embed-"), NemotronAdapter),
    (lambda name: "gte" in name.lower() and "qwen2" in name.lower(), GTEQwen2Adapter),
    (lambda name: name == "jina-clip-v2", JinaClipAdapter),
    (lambda name: "jina-embeddings-v4" in name.lower(), JinaV4Adapter),
    (lambda name: "clip" in name.lower(), ClipAdapter),
    (lambda name: name == MISTRAL_EMBED_NAME, MistralAdapter),
    (lambda name: name == OMNIEVIE_NAME, OmniEVIEAdapter),
    (is_openembed_model, OpenEmbedAdapter),
    (lambda name: name.startswith("Qwen3-VL-Embedding"), Qwen3VLAdapter),
    (is_ovis_vl_model, OvisVLAdapter),
    (is_wemm_omni_model, WeMMOmniAdapter),
    (is_wemm_model, WeMMAdapter),
    (
        lambda name: "jina-embeddings-v5-omni" in name.lower()
        or "jina-embeddings-v5.1-omni" in name.lower(),
        JinaOmniAdapter,
    ),
    (
        lambda name: "jina-embeddings-v3" in name.lower()
        or "jina-embeddings-v5" in name.lower(),
        JinaTaskAdapter,
    ),
    (
        lambda name: "qwen3" in name.lower() or "r3-embedding" in name.lower(),
        Qwen3Adapter,
    ),
)


def get_adapter_class(model_name: str) -> Type[SentenceTransformerAdapter]:
    for matches, adapter in _ADAPTERS:
        if matches(model_name):
            return adapter
    return SentenceTransformerAdapter


def match_adapter(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
    # Ovis Omni registers a separate Transformers engine.
    if model_name == "Ovis-Omni-Embedding-3B":
        return False, "Ovis-Omni-Embedding requires its Thinker adapter"
    return get_adapter_class(model_name).match_spec(model_name, model_spec)
