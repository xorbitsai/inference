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

import copy
import importlib.util
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, Union

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2

logger = logging.getLogger(__name__)


class ImageEngineModel:
    required_libs: Tuple[str, ...] = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        raise NotImplementedError

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        for lib in cls.required_libs:
            if importlib.util.find_spec(lib) is None:
                return False, f"Library '{lib}' is not installed"
        return True


# { image model name -> { engine name -> engine params } }
IMAGE_ENGINES: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
SUPPORTED_ENGINES: Dict[str, List[Type[ImageEngineModel]]] = {}


def filter_image_engine_runtime_params(
    params: List[Dict[str, Any]], *, enable_virtual_env: bool
) -> Union[List[Dict[str, Any]], str]:
    """Filter discovery options without changing the launch registry."""
    if enable_virtual_env:
        return params

    available = []
    unavailable: Dict[Optional[str], Dict[str, str]] = {}
    for param in params:
        check_runtime = getattr(
            param["image_class"], "get_discovery_runtime_failure", None
        )
        failure = check_runtime(param["quantization"]) if check_runtime else None
        if failure is None:
            available.append(param)
            continue
        quantization, reason = failure
        unavailable.setdefault(param["model_format"], {})[quantization] = reason

    if not available and unavailable:
        return "; ".join(
            reason for reasons in unavailable.values() for reason in reasons.values()
        )
    return [
        (
            dict(param, unavailable_quantizations=unavailable[param["model_format"]])
            if param["model_format"] in unavailable
            else param
        )
        for param in available
    ]


def _option_matches(requested: Any, expected: Any) -> bool:
    if isinstance(requested, str) and isinstance(expected, str):
        return requested.lower() == expected.lower()
    return requested == expected


def check_engine_by_model_name_and_engine(
    model_engine: str,
    model_name: str,
    model_format: Optional[str],
    quantization: Optional[str],
) -> Type[ImageEngineModel]:
    def get_model_engine_from_spell(engine_str: str) -> str:
        for engine in IMAGE_ENGINES[model_name].keys():
            if engine.lower() == engine_str.lower():
                return engine
        return engine_str

    if model_name not in IMAGE_ENGINES:
        raise ValueError(f"Image model {model_name} not found.")
    model_engine = get_model_engine_from_spell(model_engine)
    if model_engine not in IMAGE_ENGINES[model_name]:
        raise ValueError(
            f"Image model {model_name} cannot be run on engine {model_engine}."
        )
    match_params = IMAGE_ENGINES[model_name][model_engine]
    for param in match_params:
        if model_name != param["model_name"]:
            continue
        if (
            model_format and not _option_matches(model_format, param["model_format"])
        ) or (
            quantization and not _option_matches(quantization, param["quantization"])
        ):
            continue
        return param["image_class"]
    raise ValueError(
        f"Image model {model_name} cannot be run on engine {model_engine}."
    )


def check_engine_by_model_name_and_engine_with_virtual_env(
    model_engine: str,
    model_name: str,
    model_format: Optional[str],
    quantization: Optional[str],
    model_family: Optional["ImageModelFamilyV2"] = None,
) -> Type[ImageEngineModel]:
    from ..utils import _collect_virtualenv_engine_markers

    def get_model_engine_from_spell(engine_str: str) -> str:
        for engine in IMAGE_ENGINES[model_name].keys():
            if engine.lower() == engine_str.lower():
                return engine
        return engine_str

    if model_family is None:
        raise ValueError(f"Image model {model_name} not found.")

    engine_markers = _collect_virtualenv_engine_markers(model_family)
    if model_name not in IMAGE_ENGINES:
        if model_engine.lower() in engine_markers:
            engine_classes = SUPPORTED_ENGINES.get(model_engine, [])
            if engine_classes:
                logger.warning(
                    "Bypassing engine compatibility checks for %s due to virtualenv marker.",
                    model_engine,
                )
                return engine_classes[0]
        raise ValueError(f"Image model {model_name} not found.")

    model_engine = get_model_engine_from_spell(model_engine)
    if model_engine not in IMAGE_ENGINES[model_name]:
        if model_engine.lower() in engine_markers:
            engine_classes = SUPPORTED_ENGINES.get(model_engine, [])
            if engine_classes:
                logger.warning(
                    "Bypassing engine compatibility checks for %s due to virtualenv marker.",
                    model_engine,
                )
                return engine_classes[0]
        raise ValueError(
            f"Image model {model_name} cannot be run on engine {model_engine}."
        )

    match_params = IMAGE_ENGINES[model_name][model_engine]
    if match_params:
        return match_params[0]["image_class"]

    raise ValueError(
        f"Image model {model_name} cannot be run on engine {model_engine}."
    )


def generate_engine_config_by_model_name(
    model_family: "ImageModelFamilyV2",
    target_engines: Optional[Dict[str, Dict[str, List[Dict[str, Any]]]]] = None,
) -> None:
    model_name = model_family.model_name
    model_format = getattr(model_family, "model_format", None)
    quantization = getattr(model_family, "quantization", None)
    if target_engines is None:
        target_engines = IMAGE_ENGINES
    engines = target_engines.get(model_name, {})
    for engine, classes in SUPPORTED_ENGINES.items():
        for cls in classes:
            if cls.match(model_family):
                engine_model_format = getattr(cls, "engine_model_format", model_format)
                engine_quantization = quantization
                if engine_quantization is None:
                    engine_quantization = getattr(cls, "engine_quantization", None)
                engine_params = engines.setdefault(engine, [])
                param = {
                    "model_name": model_name,
                    "model_format": engine_model_format,
                    "quantization": engine_quantization,
                    "image_class": cls,
                }
                if getattr(model_family, "default_model_config", None):
                    param["default_model_config"] = copy.deepcopy(
                        model_family.default_model_config
                    )
                if param not in engine_params:
                    engine_params.append(param)
                engines[engine] = engine_params
                break
    if engines:
        target_engines[model_name] = engines
