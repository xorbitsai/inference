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
import platform
import sys
import warnings
from typing import Dict, Iterable, Iterator, List

from ..._model_catalog import read_model_records
from ...constants import XINFERENCE_MODEL_DIR
from ..utils import (
    _extract_engine_markers_from_packages,
    flatten_model_src,
    flatten_quantizations,
    is_valid_model_name,
)
from .ace_music_cache import FAMILY as ACE_MUSIC_FAMILY
from .core import (
    AUDIO_MODEL_DESCRIPTIONS,
    LEGACY_AUDIO_MODEL_ALIASES,
    AudioModelFamilyV2,
    generate_audio_description,
    get_audio_model_descriptions,
)
from .custom import (
    CustomAudioModelFamilyV2,
    get_user_defined_audios,
    register_audio,
    unregister_audio,
)
from .engine_family import AUDIO_ENGINES, generate_engine_config_by_model_name

BUILTIN_AUDIO_MODELS: Dict[str, List["AudioModelFamilyV2"]] = {}


def register_custom_model():
    from ..custom import migrate_from_v1_to_v2

    # migrate from v1 to v2 first
    migrate_from_v1_to_v2("audio", CustomAudioModelFamilyV2)

    # if persist=True, load them when init
    user_defined_audio_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "audio")
    if os.path.isdir(user_defined_audio_dir):
        for f in os.listdir(user_defined_audio_dir):
            try:
                with codecs.open(
                    os.path.join(user_defined_audio_dir, f), encoding="utf-8"
                ) as fd:
                    user_defined_audio_family = CustomAudioModelFamilyV2.parse_obj(
                        json.load(fd)
                    )
                    register_audio(user_defined_audio_family, persist=False)
                    AUDIO_MODEL_DESCRIPTIONS.update(
                        generate_audio_description(user_defined_audio_family)
                    )
            except Exception as e:
                warnings.warn(f"{user_defined_audio_dir}/{f} has error, {e}")


def _need_filter(spec: dict):
    if (sys.platform != "darwin" or platform.processor() != "arm") and spec.get(
        "engine", ""
    ).upper() == "MLX":
        return True
    return False


def _audio_model_variant_identity(model: "AudioModelFamilyV2"):
    return (
        model.model_name,
        model.engine,
        model.model_format,
        model.quantization,
        model.cache_name,
        model.model_hub,
    )


def _normalize_legacy_audio_model(
    model: "AudioModelFamilyV2",
    built_in_models: Dict[str, List["AudioModelFamilyV2"]],
) -> None:
    """Map pre-multi-engine catalog entries to the current default variant."""
    if model.engine is not None:
        return
    default_model = next(
        (
            candidate
            for candidate in built_in_models.get(model.model_name, [])
            if candidate.engine is not None
        ),
        None,
    )
    if default_model is None:
        return
    model.engine = default_model.engine
    model.model_format = model.model_format or default_model.model_format
    model.cache_name = model.cache_name or default_model.cache_name


def _install(*, restore_custom: bool = True):
    # Install models with intelligent merging based on timestamps
    from ..utils import install_models_with_merge
    from .engine import register_builtin_audio_engines

    # Startup and tests may call the installer more than once in one process.
    # Rebuild these derived registries so model sources and engine variants do
    # not accumulate duplicate entries.
    BUILTIN_AUDIO_MODELS.clear()
    AUDIO_MODEL_DESCRIPTIONS.clear()
    AUDIO_ENGINES.clear()

    install_models_with_merge(
        BUILTIN_AUDIO_MODELS,
        "models",
        "audio",
        "audio_models.json",
        has_downloaded_models,
        load_model_family_from_json,
        model_identity_func=_audio_model_variant_identity,
        model_normalize_func=_normalize_legacy_audio_model,
    )

    # Register one cache/version entry per engine variant. Hugging Face is the
    # preferred representative when the same variant has multiple hubs.
    for model_name, model_specs in BUILTIN_AUDIO_MODELS.items():
        variants: Dict[str, AudioModelFamilyV2] = {}
        for model_spec in model_specs:
            version = model_spec.cache_name or model_spec.model_name
            current = variants.get(version)
            if current is None or model_spec.model_hub == "huggingface":
                variants[version] = model_spec
        AUDIO_MODEL_DESCRIPTIONS[model_name] = [
            model_spec.to_version_info() for model_spec in variants.values()
        ]

    register_builtin_audio_engines()
    for model_specs in BUILTIN_AUDIO_MODELS.values():
        for model_spec in model_specs:
            generate_engine_config_by_model_name(model_spec)

    if restore_custom:
        register_custom_model()

    # register model description
    for ud_audio in get_user_defined_audios():
        AUDIO_MODEL_DESCRIPTIONS.update(generate_audio_description(ud_audio))
        generate_engine_config_by_model_name(ud_audio)


def register_builtin_model():
    """Register built-in audio models."""
    _install()


def has_downloaded_models():
    """Check if downloaded JSON configurations exist."""
    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "audio")
    json_file_path = os.path.join(builtin_dir, "audio_models.json")
    return os.path.exists(json_file_path)


def load_downloaded_models():
    """Load downloaded JSON configurations from the builtin directory."""
    builtin_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", "builtin", "audio")
    json_file_path = os.path.join(builtin_dir, "audio_models.json")

    try:
        load_model_family_from_json(json_file_path, BUILTIN_AUDIO_MODELS)
    except Exception as e:
        warnings.warn(
            f"Failed to load downloaded audio models from {json_file_path}: {e}"
        )
        # Fall back to built-in models if download fails
        load_model_family_from_json("models", BUILTIN_AUDIO_MODELS)


def iter_audio_engine_specs(records: Iterable[dict]) -> Iterator[dict]:
    """Resolve shared audio records for both registration and documentation."""
    for spec in records:
        if "model_specs" in spec:
            shared = {k: v for k, v in spec.items() if k != "model_specs"}
            for variant in spec["model_specs"]:
                yield {**shared, **variant}
            continue
        packages = (spec.get("virtualenv") or {}).get("packages", [])
        if (
            spec.get("model_family") != ACE_MUSIC_FAMILY
            or "quantization" in spec
            or spec.get("engine") != "PyTorch"
            or "vllm" not in _extract_engine_markers_from_packages(packages)
        ):
            yield spec
            continue

        # The native Transformers LM only loads BF16. vLLM also supports
        # the quantized checkpoints and the optional DSpark drafter.
        sources = {
            hub: {**source, "quantizations": ["bf16"]}
            for hub, source in spec["model_src"].items()
            if "bf16" in source["quantizations"]
        }
        if sources:
            defaults = dict(spec.get("default_model_config") or {})
            defaults.pop("use_drafter", None)
            yield {**spec, "model_src": sources, "default_model_config": defaults}
        yield {**spec, "engine": "vLLM"}


def load_model_family_from_json(json_filename, target_families):
    flattened_model_specs = []
    records = read_model_records(json_filename, __file__)
    for spec in iter_audio_engine_specs(records):
        if spec.get("model_family") == ACE_MUSIC_FAMILY and "quantization" not in spec:
            for variant in flatten_quantizations(spec):
                if not is_valid_model_name(variant["quantization"]):
                    raise ValueError(
                        f"Invalid ACE-Music quantization: {variant['quantization']}"
                    )
                variant["cache_name"] = (
                    f"{variant['model_name']}-{variant['quantization']}"
                )
                flattened_model_specs.append(variant)
            continue
        if spec.get("model_format") != "ggufv2" or "quantization" in spec:
            flattened_model_specs.extend(flatten_model_src(spec))
            continue
        for variant in flatten_quantizations(spec):
            filename = variant.pop("model_file_name_template")
            if not is_valid_model_name(filename) or not is_valid_model_name(
                variant["quantization"]
            ):
                raise ValueError(f"Invalid audio GGUF filename: {filename}")
            variant["model_file_name"] = filename
            hub = variant["model_hub"]
            suffix = "" if hub == "huggingface" else f"-{hub}"
            variant["cache_name"] = (
                f"{variant['model_name']}-{variant['quantization']}{suffix}"
            )
            flattened_model_specs.append(variant)

    for spec in flattened_model_specs:
        legacy_name = spec["model_name"]
        alias = LEGACY_AUDIO_MODEL_ALIASES.get(legacy_name)
        if alias is not None:
            canonical_name, alias_engine = alias
            spec["model_name"] = canonical_name
            spec["engine"] = alias_engine
            spec.setdefault("model_format", "mlx")
            spec.setdefault("cache_name", legacy_name)
        if not _need_filter(spec):
            if spec["model_name"] not in target_families:
                target_families[spec["model_name"]] = [AudioModelFamilyV2(**spec)]
            else:
                target_families[spec["model_name"]].append(AudioModelFamilyV2(**spec))
