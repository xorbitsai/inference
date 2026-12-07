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

import codecs
import json
import os
import warnings
from typing import Any, Dict, List, Optional

from ..._model_catalog import read_model_records
from ...engine_hooks import MODEL_TYPE_EMBEDDING, _run_engine_registration_hooks
from ..utils import extend_classes_once, family_identity_key, flatten_quantizations
from .core import (
    EMBEDDING_MODEL_DESCRIPTIONS,
    EmbeddingModelFamilyV2,
    generate_embedding_description,
    get_embedding_model_descriptions,
)
from .custom import (
    CustomEmbeddingModelFamilyV2,
    get_user_defined_embeddings,
    register_embedding,
    unregister_embedding,
)
from .embed_family import (
    BUILTIN_EMBEDDING_MODELS,
    EMBEDDING_ENGINES,
    FLAG_EMBEDDER_CLASSES,
    LLAMA_CPP_CLASSES,
    SENTENCE_TRANSFORMER_CLASSES,
    SUPPORTED_ENGINES,
    VLLM_CLASSES,
)


def register_builtin_model():
    """Register built-in embedding models."""
    _install()


def register_custom_model():
    from ...constants import XINFERENCE_MODEL_DIR
    from ..custom import migrate_from_v1_to_v2

    # migrate from v1 to v2 first
    migrate_from_v1_to_v2("embedding", CustomEmbeddingModelFamilyV2)

    user_defined_embedding_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "embedding")
    if os.path.isdir(user_defined_embedding_dir):
        for f in os.listdir(user_defined_embedding_dir):
            try:
                with codecs.open(
                    os.path.join(user_defined_embedding_dir, f), encoding="utf-8"
                ) as fd:
                    user_defined_llm_family = CustomEmbeddingModelFamilyV2.parse_obj(
                        json.load(fd)
                    )
                    register_embedding(user_defined_llm_family, persist=False)
                    EMBEDDING_MODEL_DESCRIPTIONS.update(
                        generate_embedding_description(user_defined_llm_family)
                    )
            except Exception as e:
                warnings.warn(f"{user_defined_embedding_dir}/{f} has error, {e}")


def check_format_with_engine(model_format, engine):
    if model_format in ["ggufv2"] and engine not in ["llama.cpp"]:
        return False
    if model_format not in ["ggufv2"] and engine == "llama.cpp":
        return False
    return True


def generate_engine_config_by_model_name(
    model_family: "EmbeddingModelFamilyV2",
    target_engines: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
):
    from ...constants import XINFERENCE_ENABLE_VIRTUAL_ENV

    model_name = model_family.model_name
    if target_engines is None:
        target_engines = EMBEDDING_ENGINES
    engines = target_engines.get(model_name, {})  # structure for engine query
    for spec in [x for x in model_family.model_specs if x.model_hub == "huggingface"]:
        model_format = spec.model_format
        quantization = spec.quantization
        for engine in SUPPORTED_ENGINES:
            if not check_format_with_engine(model_format, engine):
                continue
            CLASSES = SUPPORTED_ENGINES[engine]
            for cls in CLASSES:
                # virtualenv mode: skip import check, only verify format compatibility
                if XINFERENCE_ENABLE_VIRTUAL_ENV:
                    matched = cls.match_json(model_family, spec, quantization)
                else:
                    matched = cls.match(model_family, spec, quantization)
                if matched == True:
                    # we only match the first class for an engine
                    engine_params = engines.setdefault(engine, [])
                    param: Dict[str, Any] = {
                        "model_name": model_name,
                        "model_format": model_format,
                        "quantization": quantization,
                        "embedding_class": cls,
                    }
                    if param not in engine_params:
                        engine_params.append(param)
                    break
    target_engines[model_name] = engines


def has_downloaded_models():
    """Check if downloaded JSON configurations exist."""
    from ...constants import XINFERENCE_MODEL_DIR

    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "embedding")
    json_file_path = os.path.join(builtin_dir, "embedding_models.json")
    return os.path.exists(json_file_path)


def load_downloaded_models():
    """Load downloaded JSON configurations from the builtin directory."""
    from ...constants import XINFERENCE_MODEL_DIR

    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "embedding")
    json_file_path = os.path.join(builtin_dir, "embedding_models.json")

    try:
        load_model_family_from_json(json_file_path, BUILTIN_EMBEDDING_MODELS)
    except Exception as e:
        warnings.warn(
            f"Failed to load downloaded embedding models from {json_file_path}: {e}"
        )
        # Fall back to built-in models if download fails
        load_model_family_from_json("models", BUILTIN_EMBEDDING_MODELS)


def load_model_family_from_json(json_filename, target_families):
    for json_obj in read_model_records(json_filename, __file__):
        flattened = []
        for spec in json_obj["model_specs"]:
            flattened.extend(flatten_quantizations(spec))
        json_obj["model_specs"] = flattened
        model_spec = EmbeddingModelFamilyV2(**json_obj)
        # Dedup by value: this loader reruns on every refresh against the same JSON.
        if json_obj["model_name"] not in target_families:
            target_families[json_obj["model_name"]] = [model_spec]
        else:
            bucket = target_families[json_obj["model_name"]]
            key = family_identity_key(model_spec)
            if not any(family_identity_key(existing) == key for existing in bucket):
                bucket.append(model_spec)


def load_downloaded_models_to_dict(target_dict):
    """Load downloaded JSON configurations into the specified dictionary."""
    from ...constants import XINFERENCE_MODEL_DIR

    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "embedding")
    json_file_path = os.path.join(builtin_dir, "embedding_models.json")

    try:
        load_model_family_from_json(json_file_path, target_dict)
    except Exception as e:
        warnings.warn(
            f"Failed to load downloaded embedding models from {json_file_path}: {e}"
        )


# will be called in xinference/model/__init__.py
def _install(*, restore_custom: bool = True):
    # Install models with intelligent merging based on timestamps
    from ..utils import install_models_with_merge

    install_models_with_merge(
        BUILTIN_EMBEDDING_MODELS,
        "models",
        "embedding",
        "embedding_models.json",
        has_downloaded_models,
        load_model_family_from_json,
    )

    EMBEDDING_MODEL_DESCRIPTIONS.clear()
    for model_spec_list in BUILTIN_EMBEDDING_MODELS.values():
        # model_spec_list is a list containing one or more model specifications
        for model_spec in model_spec_list:
            if model_spec.model_name not in EMBEDDING_MODEL_DESCRIPTIONS:
                EMBEDDING_MODEL_DESCRIPTIONS.update(
                    generate_embedding_description(model_spec)
                )

    from .embeddinggemma2 import (
        SentenceTransformerEmbeddingGemma2Model,
        TransformersEmbeddingGemma2Model,
    )
    from .flag.core import FlagEmbeddingModel
    from .llama_cpp.core import XllamaCppEmbeddingModel
    from .llama_cpp.embeddinggemma2 import XllamaCppEmbeddingGemma2Model
    from .nemotron import (
        SentenceTransformerNemotronEmbeddingModel,
        TransformersNemotronEmbeddingModel,
        VLLMNemotronEmbeddingModel,
    )
    from .sentence_transformers.core import SentenceTransformerEmbeddingModel
    from .transformers.ovis_omni import OvisOmniEmbeddingModel
    from .vllm.core import VLLMEmbeddingModel

    extend_classes_once(
        SENTENCE_TRANSFORMER_CLASSES, [SentenceTransformerEmbeddingModel]
    )
    # Specific modality-aware adapters take precedence over the generic text path.
    if SentenceTransformerEmbeddingGemma2Model not in SENTENCE_TRANSFORMER_CLASSES:
        SENTENCE_TRANSFORMER_CLASSES.insert(0, SentenceTransformerEmbeddingGemma2Model)
    if SentenceTransformerNemotronEmbeddingModel not in SENTENCE_TRANSFORMER_CLASSES:
        SENTENCE_TRANSFORMER_CLASSES.insert(
            0, SentenceTransformerNemotronEmbeddingModel
        )
    extend_classes_once(FLAG_EMBEDDER_CLASSES, [FlagEmbeddingModel])
    extend_classes_once(VLLM_CLASSES, [VLLMEmbeddingModel])
    if VLLMNemotronEmbeddingModel not in VLLM_CLASSES:
        VLLM_CLASSES.insert(0, VLLMNemotronEmbeddingModel)
    extend_classes_once(
        LLAMA_CPP_CLASSES,
        [XllamaCppEmbeddingModel, XllamaCppEmbeddingGemma2Model],
    )

    SUPPORTED_ENGINES["sentence_transformers"] = SENTENCE_TRANSFORMER_CLASSES
    SUPPORTED_ENGINES["flag"] = FLAG_EMBEDDER_CLASSES
    SUPPORTED_ENGINES["vllm"] = VLLM_CLASSES
    SUPPORTED_ENGINES["llama.cpp"] = LLAMA_CPP_CLASSES
    SUPPORTED_ENGINES["transformers"] = [
        TransformersEmbeddingGemma2Model,
        TransformersNemotronEmbeddingModel,
        OvisOmniEmbeddingModel,
    ]

    # Distribution-specific engines are appended after the built-ins.
    _run_engine_registration_hooks(MODEL_TYPE_EMBEDDING, SUPPORTED_ENGINES)

    # Build a complete engine table for this refresh. Accumulating into one
    # fresh table preserves equal-timestamp family variants without retaining
    # entries from an earlier refresh.
    new_embedding_engines: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for model_spec_list in BUILTIN_EMBEDDING_MODELS.values():
        for model_spec in model_spec_list:
            generate_engine_config_by_model_name(model_spec, new_embedding_engines)

    if restore_custom:
        register_custom_model()

    # register model description
    user_defined_embeddings = get_user_defined_embeddings()
    for ud_embedding in user_defined_embeddings:
        generate_engine_config_by_model_name(ud_embedding, new_embedding_engines)
        EMBEDDING_MODEL_DESCRIPTIONS.update(
            generate_embedding_description(ud_embedding)
        )

    EMBEDDING_ENGINES.clear()
    EMBEDDING_ENGINES.update(new_embedding_engines)
