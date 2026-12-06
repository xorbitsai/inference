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
from typing import Any, Dict, List, Literal, Optional, cast

from ..constants import XINFERENCE_ENABLE_VIRTUAL_ENV


def tag_model_type(
    version_info: Dict[str, List[Dict]], model_type: str
) -> Dict[str, List[Dict]]:
    for versions in version_info.values():
        for version in versions:
            version["model_type"] = model_type
    return version_info


def get_model_version_infos() -> Dict[str, List[Dict]]:
    from ..model.audio import get_audio_model_descriptions
    from ..model.decision import get_decision_model_descriptions
    from ..model.embedding import get_embedding_model_descriptions
    from ..model.flexible import get_flexible_model_descriptions
    from ..model.image import get_image_model_descriptions
    from ..model.llm import get_llm_version_infos
    from ..model.rerank import get_rerank_model_descriptions
    from ..model.three_d import get_three_d_model_descriptions
    from ..model.video import get_video_model_descriptions
    from ..model.world import get_world_model_descriptions

    result: Dict[str, List[Dict]] = {}
    for model_type, get_versions in (
        ("LLM", get_llm_version_infos),
        ("embedding", get_embedding_model_descriptions),
        ("rerank", get_rerank_model_descriptions),
        ("decision", get_decision_model_descriptions),
        ("image", get_image_model_descriptions),
        ("audio", get_audio_model_descriptions),
        ("video", get_video_model_descriptions),
        ("world", get_world_model_descriptions),
        ("3d", get_three_d_model_descriptions),
        ("flexible", get_flexible_model_descriptions),
    ):
        for name, versions in tag_model_type(get_versions(), model_type).items():
            result.setdefault(name, []).extend(versions)
    return result


def get_cached_model_engines(
    model_name: str,
    model_type: str,
    model_version: str,
    engine_params: Optional[Dict[str, Any]],
    *,
    enable_virtual_env: bool = XINFERENCE_ENABLE_VIRTUAL_ENV,
) -> Optional[List[str]]:
    """Match a cached artifact against discovery on the worker owning its files."""
    if engine_params is None:
        return None
    engines = []
    for engine, params in engine_params.items():
        # Unavailable engines contain an explanatory string instead of specs.
        if not isinstance(params, list):
            continue
        for param in params:
            if param.get("model_name") != model_name:
                continue
            if model_type == "LLM":
                from ..model.llm.utils import get_model_version

                versions = [
                    get_model_version(
                        model_name,
                        param["model_format"],
                        param["model_size_in_billions"],
                        quantization,
                    )
                    for quantization in param["quantizations"]
                ]
                matches = model_version in versions
            elif model_type == "embedding":
                # Engine entries identify format and quantization; token limit
                # and vector dimensions belong to the model, not the engine.
                suffix = f"--{param['model_format']}--{param['quantization']}"
                matches = model_version.startswith(
                    f"{model_name}--"
                ) and model_version.endswith(suffix)
            elif model_type == "audio":
                from ..model.audio import BUILTIN_AUDIO_MODELS
                from ..model.audio.core import match_audio
                from ..model.audio.custom import get_user_defined_audios

                families = list(BUILTIN_AUDIO_MODELS.get(model_name, []))
                families.extend(
                    family
                    for family in get_user_defined_audios()
                    if family.model_name == model_name
                )
                matches = False
                for candidate in families:
                    if model_version != (candidate.cache_name or candidate.model_name):
                        continue
                    try:
                        family = match_audio(
                            model_name,
                            download_hub=cast(
                                Literal[
                                    "huggingface",
                                    "modelscope",
                                    "openmind_hub",
                                    "csghub",
                                ],
                                candidate.model_hub,
                            ),
                            model_engine=engine,
                            quantization=candidate.quantization,
                        )
                    except ValueError:
                        # Discovery can offer an engine without this quantization.
                        continue
                    if model_version == (family.cache_name or family.model_name):
                        matches = True
                        break
            elif model_type == "video":
                from ..model.video import BUILTIN_VIDEO_MODELS
                from ..model.video.core import VIDEO_REGISTRY_LOCK

                # Cache metadata must not depend on the selected download hub.
                with VIDEO_REGISTRY_LOCK:
                    families = list(BUILTIN_VIDEO_MODELS.get(model_name, []))
                matches = any(
                    (family.engine or "").lower() == engine.lower()
                    and model_version == (family.cache_name or family.model_name)
                    for family in families
                )
            elif model_type == "image":
                from ..model.image.minimax_h3 import (
                    MINIMAX_H3_IMAGE_NAME,
                    parse_native_cache_version,
                )
                from ..model.image.utils import OCRIA_MODEL_NAMES

                if model_name == MINIMAX_H3_IMAGE_NAME:
                    native_version = parse_native_cache_version(model_version)
                    matches = (
                        native_version[0].lower() == engine.lower()
                        if native_version
                        else model_version == MINIMAX_H3_IMAGE_NAME
                        and engine.lower() == "diffusers"
                    )
                elif model_name in OCRIA_MODEL_NAMES and model_version != model_name:
                    from .utils import parse_model_version

                    _, _, model_format, *quantizations = parse_model_version(
                        model_version, model_type
                    )
                    quantization = quantizations[0] if quantizations else None
                    matches = (
                        param.get("model_format") == model_format
                        and param.get("quantization") == quantization
                    )
                else:
                    # ControlNet versions share the base model's engine.
                    matches = model_version == model_name or model_version.startswith(
                        f"{model_name}--"
                    )
            elif model_type == "decision":
                from ..model.decision.core import (
                    decision_engine_error,
                    get_decision_family,
                )

                decision_family = get_decision_family(model_name)
                matches = decision_family is not None and any(
                    spec.cache_name == model_version
                    and engine in spec.engines
                    and spec.model_format == param.get("model_format")
                    and spec.quantization == param.get("quantization")
                    # Discovery merges MLX rows across different backend packages.
                    and (
                        engine != "MLX"
                        or decision_engine_error(
                            engine, spec, check_package=not enable_virtual_env
                        )
                        is None
                    )
                    for spec in decision_family.model_specs
                )
            elif model_type == "3d":
                from ..model.three_d.core import BUILTIN_THREE_D_MODELS, REGISTRY_LOCK

                with REGISTRY_LOCK:
                    matches = any(
                        family.cache_name == model_version
                        and family.model_engine == engine
                        for family in BUILTIN_THREE_D_MODELS.get(model_name, [])
                    )
            else:
                matches = model_version == model_name
            if matches:
                engines.append(engine)
                break
    return engines
