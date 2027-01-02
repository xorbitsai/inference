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
import os
import threading
import warnings
from typing import Any, Dict, List, Optional

from ..._model_catalog import read_model_records
from ...engine_hooks import MODEL_TYPE_LLM, _run_engine_registration_hooks
from ..utils import (
    apply_github_catalog,
    extend_classes_once,
    family_identity_key,
    flatten_quantizations,
    load_github_models,
    model_catalog_priority,
)
from .core import (
    LLM,
    LLM_VERSION_INFOS,
    generate_llm_version_info,
    get_llm_version_infos,
)
from .custom import get_user_defined_llm_families, register_llm, unregister_llm
from .llm_family import (
    BUILTIN_LLM_FAMILIES,
    BUILTIN_LLM_MODEL_CHAT_FAMILIES,
    BUILTIN_LLM_MODEL_GENERATE_FAMILIES,
    BUILTIN_LLM_MODEL_TOOL_CALL_FAMILIES,
    BUILTIN_LLM_PROMPT_STYLE,
    LLAMA_CLASSES,
    LLM_ENGINES,
    MLX_CLASSES,
    SGLANG_CLASSES,
    SUPPORTED_ENGINES,
    TRANSFORMERS_CLASSES,
    TRTLLM_CLASSES,
    VLLM_CLASSES,
    CustomLLMFamilyV2,
    LlamaCppLLMSpecV2,
    LLMFamilyV2,
    LLMSpecV1,
    MLXLLMSpecV2,
    PytorchLLMSpecV2,
    match_llm,
)
from .utils import (
    DEEPSEEK_TOOL_CALL_FAMILY,
    GEMMA_TOOL_CALL_FAMILY,
    GLM4_TOOL_CALL_FAMILY,
    GLM5_TOOL_CALL_FAMILY,
    KIMI_K3_TOOL_CALL_FAMILY,
    LLAMA3_TOOL_CALL_FAMILY,
    MINICPM5_TOOL_CALL_FAMILY,
    MUSE_TOOL_CALL_FAMILY,
    QWEN_TOOL_CALL_FAMILY,
    TOOL_CALL_FAMILIES_BY_PARSER_GROUP,
    get_tool_parser_group,
)

_metadata_lock = threading.RLock()
_metadata_loaded = False


def register_builtin_model():
    """Register built-in LLM models."""
    _install()


def check_format_with_engine(model_format, engine):
    if model_format == "strata" or engine == "Strata":
        return model_format == "strata" and engine == "Strata"
    # only llama-cpp-python support and only support ggufv2
    if model_format in ["ggufv2"] and engine not in ["llama.cpp", "vLLM"]:
        return False
    if model_format not in ["ggufv2"] and engine == "llama.cpp":
        return False
    return True


def generate_engine_config_by_model_family(
    model_family: "LLMFamilyV2",
    target_engines: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
):
    model_name = model_family.model_name
    specs = model_family.model_specs
    if target_engines is None:
        target_engines = LLM_ENGINES
    engines = target_engines.get(model_name, {})  # structure for engine query
    for spec in specs:
        model_format = spec.model_format
        model_size_in_billions = spec.model_size_in_billions
        quantization = spec.quantization
        # traverse all supported engines to match the name, format, size in billions and quantization of model
        for engine in SUPPORTED_ENGINES:
            if not check_format_with_engine(
                model_format, engine
            ):  # match the format of model with engine
                continue
            CLASSES = SUPPORTED_ENGINES[engine]
            for cls in CLASSES:
                if cls.match(model_family, spec, quantization):
                    engine_params = engines.get(engine, [])
                    already_exists = False
                    # if the name, format and size in billions of model already exists in the structure, add the new quantization
                    for param in engine_params:
                        if (
                            model_name == param["model_name"]
                            and model_format == param["model_format"]
                            and model_size_in_billions
                            == param["model_size_in_billions"]
                        ):
                            if quantization not in param["quantizations"]:
                                param["quantizations"].append(quantization)
                            if "multimodal_projectors" not in param and hasattr(
                                spec, "multimodal_projectors"
                            ):
                                param["multimodal_projectors"] = (
                                    spec.multimodal_projectors
                                )
                            already_exists = True
                            break
                    # successfully match the params for the first time, add to the structure
                    if not already_exists:
                        engine_params.append(
                            {
                                "model_name": model_name,
                                "model_format": model_format,
                                "model_size_in_billions": model_size_in_billions,
                                "quantizations": [quantization],
                                "llm_class": cls,
                            }
                        )
                        if hasattr(spec, "multimodal_projectors"):
                            engine_params[-1][
                                "multimodal_projectors"
                            ] = spec.multimodal_projectors
                    engines[engine] = engine_params
                    break
    target_engines[model_name] = engines


def register_custom_model():
    from ...constants import XINFERENCE_MODEL_DIR
    from ..custom import migrate_from_v1_to_v2

    # migrate from v1 to v2 first
    migrate_from_v1_to_v2("llm", CustomLLMFamilyV2)

    user_defined_llm_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "llm")
    if os.path.isdir(user_defined_llm_dir):
        for f in os.listdir(user_defined_llm_dir):
            try:
                with codecs.open(
                    os.path.join(user_defined_llm_dir, f), encoding="utf-8"
                ) as fd:
                    user_defined_llm_family = CustomLLMFamilyV2.parse_raw(fd.read())
                    register_llm(user_defined_llm_family, persist=False)
                    LLM_VERSION_INFOS.update(
                        generate_llm_version_info(user_defined_llm_family)
                    )
            except Exception as e:
                warnings.warn(f"{user_defined_llm_dir}/{f} has error, {e}")


def has_downloaded_models():
    """Check if downloaded JSON configurations exist."""
    from ...constants import XINFERENCE_MODEL_DIR

    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "llm")
    json_file_path = os.path.join(builtin_dir, "llm_models.json")
    return os.path.exists(json_file_path)


def load_downloaded_models():
    """Load downloaded JSON configurations from the builtin directory."""
    from ...constants import XINFERENCE_MODEL_DIR

    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "llm")
    json_file_path = os.path.join(builtin_dir, "llm_models.json")

    try:
        load_model_family_from_json(json_file_path, BUILTIN_LLM_FAMILIES)
    except Exception as e:
        warnings.warn(
            f"Failed to load downloaded llm models from {json_file_path}: {e}"
        )
        # Fall back to built-in models if download fails
        load_model_family_from_json("models", BUILTIN_LLM_FAMILIES)


def _register_model_family_metadata(model_spec: "LLMFamilyV2") -> None:
    if (
        "chat" in model_spec.model_ability
        and isinstance(model_spec.chat_template, str)
        and model_spec.model_name not in BUILTIN_LLM_PROMPT_STYLE
    ):
        # The key is the model name because one prompt style name may have
        # multiple representations in the catalog.
        BUILTIN_LLM_PROMPT_STYLE[model_spec.model_name] = {
            "chat_template": model_spec.chat_template,
            "stop_token_ids": model_spec.stop_token_ids,
            "stop": model_spec.stop,
        }
        if model_spec.reasoning_start_tag and model_spec.reasoning_end_tag:
            BUILTIN_LLM_PROMPT_STYLE[model_spec.model_name][
                "reasoning_start_tag"
            ] = model_spec.reasoning_start_tag
            BUILTIN_LLM_PROMPT_STYLE[model_spec.model_name][
                "reasoning_end_tag"
            ] = model_spec.reasoning_end_tag
        if model_spec.tool_parser:
            BUILTIN_LLM_PROMPT_STYLE[model_spec.model_name][
                "tool_parser"
            ] = model_spec.tool_parser

    if "chat" in model_spec.model_ability:
        BUILTIN_LLM_MODEL_CHAT_FAMILIES.add(model_spec.model_name)
    elif (
        "full_duplex" not in model_spec.model_ability
        or "generate" in model_spec.model_ability
    ):
        BUILTIN_LLM_MODEL_GENERATE_FAMILIES.add(model_spec.model_name)
    if "tools" in model_spec.model_ability:
        BUILTIN_LLM_MODEL_TOOL_CALL_FAMILIES.add(model_spec.model_name)
        if tool_parser := model_spec.tool_parser:
            group = get_tool_parser_group(tool_parser)
            if group is not None:
                TOOL_CALL_FAMILIES_BY_PARSER_GROUP[group].add(model_spec.model_name)
            else:
                warnings.warn(
                    f"Unknown tool parser {tool_parser} for model family "
                    f"{model_spec.model_name}"
                )


def load_model_family_from_json(
    json_filename, target_families, *, register_metadata: bool = True
):
    # Dedup by value against a precomputed key set, O(1) per candidate instead
    # of an O(n) scan of target_families for each of the ~300 catalog entries.
    seen = {family_identity_key(family) for family in target_families}

    for json_obj in read_model_records(json_filename, __file__):
        flattened = []
        for spec in json_obj["model_specs"]:
            flattened.extend(flatten_quantizations(spec))
        json_obj["model_specs"] = flattened
        model_spec = LLMFamilyV2.parse_obj(json_obj)
        # Only the packaged catalog caller can mark a family as bundled.
        model_spec.is_builtin = False
        key = family_identity_key(model_spec)
        if key not in seen:
            target_families.append(model_spec)
            seen.add(key)
        if register_metadata:
            _register_model_family_metadata(model_spec)


def _load_model_metadata():
    # Install models with intelligent merging based on timestamps
    # LLM models use a different structure (list instead of dict), so we need special handling

    # Build the packaged state away from the live list. Reusing the live list
    # here would mark a downloaded family retained from the prior refresh as
    # built-in before the new downloaded catalog is merged.
    freshly_loaded_builtins: List[LLMFamilyV2] = []
    load_model_family_from_json("models", freshly_loaded_builtins)

    # Mark these as vetted built-in models. Loaders may enable trust_remote_code
    # for built-ins without an operator opt-in; user-supplied / downloaded models
    # (merged below) keep is_builtin=False and stay gated (CWE-94).
    for family in freshly_loaded_builtins:
        family.is_builtin = True

    merged_models = freshly_loaded_builtins
    complete, github_models = load_github_models("llm", load_model_family_from_json)
    if not complete and has_downloaded_models():
        downloaded_models: List[LLMFamilyV2] = []
        from ..utils import load_downloaded_models_to_dict

        load_downloaded_models_to_dict(
            {"temp": downloaded_models},
            "llm",
            "llm_models.json",
            lambda path, target: load_model_family_from_json(path, target["temp"]),
        )

        # Stable sorting keeps the vetted built-in on an exact timestamp tie.
        all_models = [
            (model_catalog_priority(model, bundled=True), model)
            for model in freshly_loaded_builtins
        ]
        all_models.extend(
            (model_catalog_priority(model, bundled=False), model)
            for model in downloaded_models
        )
        all_models.sort(key=lambda candidate: candidate[0], reverse=True)
        seen_models = set()
        merged_models = []
        for _, model in all_models:
            if model.model_name not in seen_models:
                seen_models.add(model.model_name)
                merged_models.append(model)

    if complete or github_models:
        current_by_name: Dict[str, List[LLMFamilyV2]] = {}
        for family in merged_models:
            current_by_name.setdefault(family.model_name, []).append(family)
        github_by_name: Dict[str, List[LLMFamilyV2]] = {}
        for family in github_models:
            github_by_name.setdefault(family.model_name, []).append(family)
        bundled_by_name: Dict[str, List[LLMFamilyV2]] = {}
        for family in freshly_loaded_builtins:
            bundled_by_name.setdefault(family.model_name, []).append(family)
        active = apply_github_catalog(
            current_by_name, github_by_name, bundled_by_name, complete=complete
        )
        merged_models = [family for families in active.values() for family in families]

    # Publish a complete replacement even when the downloaded catalog is empty,
    # so models removed from a later refresh cannot survive in the live list.
    BUILTIN_LLM_FAMILIES.clear()
    BUILTIN_LLM_FAMILIES.extend(merged_models)

    # Loading candidates updates these compatibility tables as a side effect.
    # Rebuild them from only the families that won the merge so removed or
    # superseded downloaded entries cannot remain advertised.
    BUILTIN_LLM_PROMPT_STYLE.clear()
    BUILTIN_LLM_MODEL_CHAT_FAMILIES.clear()
    BUILTIN_LLM_MODEL_GENERATE_FAMILIES.clear()
    BUILTIN_LLM_MODEL_TOOL_CALL_FAMILIES.clear()
    for family_set in TOOL_CALL_FAMILIES_BY_PARSER_GROUP.values():
        family_set.clear()
    for family in BUILTIN_LLM_FAMILIES:
        _register_model_family_metadata(family)


def _ensure_model_metadata(*, refresh: bool = False, restore_custom: bool = False):
    # Replicas still need model-family metadata for chat templates, tool calls,
    # inherited capabilities and auxiliary files such as GGUF tokenizers.
    global _metadata_loaded
    with _metadata_lock:
        if refresh or not _metadata_loaded:
            _load_model_metadata()
            if restore_custom:
                register_custom_model()
            _metadata_loaded = True


def _install(*, restore_custom: bool = True):
    from .llama_cpp.core import XllamaCppModel
    from .mlx.amphionlive import AmphionLiveModel
    from .mlx.core import MLXChatModel, MLXModel, MLXVisionModel
    from .omni.sglang import SGLangAmphionLive, SGLangMiniCPMO, SGLangMiniCPMO55
    from .omni.vllm import VLLMMiniCPMO, VLLMMiniCPMO55
    from .sglang.core import SGLANGChatModel, SGLANGModel, SGLANGVisionModel
    from .strata.core import StrataChatModel
    from .transformers.core import PytorchChatModel, PytorchModel
    from .trt_llm.core import TRTLLMModel
    from .vllm.core import VLLMChatModel, VLLMModel, VLLMMultiModel

    # register llm classes.
    extend_classes_once(LLAMA_CLASSES, [XllamaCppModel])
    extend_classes_once(
        SGLANG_CLASSES, [SGLANGModel, SGLANGChatModel, SGLANGVisionModel]
    )
    extend_classes_once(VLLM_CLASSES, [VLLMModel, VLLMChatModel, VLLMMultiModel])
    extend_classes_once(
        MLX_CLASSES, [MLXModel, MLXChatModel, MLXVisionModel, AmphionLiveModel]
    )
    extend_classes_once(TRANSFORMERS_CLASSES, [PytorchChatModel, PytorchModel])
    extend_classes_once(TRTLLM_CLASSES, [TRTLLMModel])

    # Register built-in engines.
    SUPPORTED_ENGINES["vLLM"] = VLLM_CLASSES
    SUPPORTED_ENGINES["SGLang"] = SGLANG_CLASSES
    SUPPORTED_ENGINES["vLLM-Omni"] = [VLLMMiniCPMO, VLLMMiniCPMO55]
    SUPPORTED_ENGINES["SGLang-Omni"] = [
        SGLangMiniCPMO,
        SGLangMiniCPMO55,
        SGLangAmphionLive,
    ]
    SUPPORTED_ENGINES["Transformers"] = TRANSFORMERS_CLASSES
    SUPPORTED_ENGINES["llama.cpp"] = LLAMA_CLASSES
    SUPPORTED_ENGINES["MLX"] = MLX_CLASSES
    SUPPORTED_ENGINES["TRT-LLM"] = TRTLLM_CLASSES
    SUPPORTED_ENGINES["Strata"] = [StrataChatModel]

    # Distribution-specific engines are appended after the built-ins.
    _run_engine_registration_hooks(MODEL_TYPE_LLM, SUPPORTED_ENGINES)
    _ensure_model_metadata(refresh=True, restore_custom=restore_custom)

    # Rebuild the engine and version registries from all currently live families.
    # Custom registration may have populated the old engine table as a side
    # effect; publishing this complete table also makes repeated refreshes exact.
    new_llm_engines: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    new_llm_version_infos: Dict[str, List[Dict[str, Any]]] = {}
    active_families = [*BUILTIN_LLM_FAMILIES, *get_user_defined_llm_families()]
    for family in active_families:
        generate_engine_config_by_model_family(family, new_llm_engines)
        new_llm_version_infos.update(generate_llm_version_info(family))

    LLM_ENGINES.clear()
    LLM_ENGINES.update(new_llm_engines)
    LLM_VERSION_INFOS.clear()
    LLM_VERSION_INFOS.update(new_llm_version_infos)
