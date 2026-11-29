# Copyright 2022-2026 XProbe Inc.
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
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, Union

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

logger = logging.getLogger(__name__)


def get_model_python_version(
    python_executable: Optional[str], model_name: str
) -> Tuple[int, int]:
    if python_executable is None:
        return sys.version_info[0], sys.version_info[1]
    try:
        result = subprocess.run(
            [
                python_executable,
                "-I",
                "-S",
                "-c",
                "import sys; print(sys.version_info[0], sys.version_info[1])",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        major, minor = map(int, result.stdout.split())
        return major, minor
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(
            f"Cannot determine {model_name} model Python version from "
            f"{python_executable!r}."
        ) from exc


class AudioEngineModel:
    required_libs: Tuple[str, ...] = ()

    @classmethod
    def match(cls, model_family: "AudioModelFamilyV2") -> bool:
        raise NotImplementedError

    @classmethod
    def is_model_family_supported(cls, model_family: "AudioModelFamilyV2") -> bool:
        """Whether this engine implements the model, ignoring host constraints."""

        return cls.match(model_family)

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        """Check non-installable host constraints before virtualenv fallback."""

        return True

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        for lib in cls.required_libs:
            if importlib.util.find_spec(lib) is None:
                return False, f"Library '{lib}' is not installed"
        return True


# { audio model name -> { engine name -> engine params } }
AUDIO_ENGINES: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
SUPPORTED_ENGINES: Dict[str, List[Type[AudioEngineModel]]] = {}


def get_supported_engines_for_model(
    model_families: List["AudioModelFamilyV2"],
) -> Dict[str, List[Type[AudioEngineModel]]]:
    """Return only engines that implement at least one supplied model variant.

    ``SUPPORTED_ENGINES`` is global, while engine discovery is model-specific.
    Filtering here prevents unrelated engines (for example Qwen-ASR's vLLM
    backend on F5-TTS) from being exposed as disabled choices.
    """

    return {
        engine: [
            cls
            for cls in classes
            if any(cls.is_model_family_supported(family) for family in model_families)
        ]
        for engine, classes in SUPPORTED_ENGINES.items()
        if any(
            cls.is_model_family_supported(family)
            for cls in classes
            for family in model_families
        )
    }


def check_engine_by_model_name_and_engine(
    model_engine: str,
    model_name: str,
) -> Type[AudioEngineModel]:
    def get_model_engine_from_spell(engine_str: str) -> str:
        for engine in AUDIO_ENGINES[model_name].keys():
            if engine.lower() == engine_str.lower():
                return engine
        return engine_str

    if model_name not in AUDIO_ENGINES:
        raise ValueError(f"Audio model {model_name} not found.")
    model_engine = get_model_engine_from_spell(model_engine)
    if model_engine not in AUDIO_ENGINES[model_name]:
        raise ValueError(
            f"Audio model {model_name} cannot be run on engine {model_engine}."
        )
    match_params = AUDIO_ENGINES[model_name][model_engine]
    for param in match_params:
        if model_name == param["model_name"]:
            return param["audio_class"]
    raise ValueError(
        f"Audio model {model_name} cannot be run on engine {model_engine}."
    )


def _check_engine_host(
    engine_class: Type[AudioEngineModel],
    model_engine: str,
) -> None:
    host_result = engine_class.check_host()
    if host_result is not True:
        if isinstance(host_result, tuple) and len(host_result) >= 2:
            raise ValueError(str(host_result[1]))
        raise ValueError(
            f"Engine {model_engine} is incompatible with the current host."
        )


def check_engine_by_model_name_and_engine_with_virtual_env(
    model_engine: str,
    model_name: str,
    model_family: Optional["AudioModelFamilyV2"] = None,
) -> Type[AudioEngineModel]:
    from ..utils import _collect_virtualenv_engine_markers

    if model_family is None:
        raise ValueError(f"Audio model {model_name} not found.")

    engine_markers = _collect_virtualenv_engine_markers(model_family)

    def _engine_class_by_marker() -> Optional[Type[AudioEngineModel]]:
        if model_engine.lower() in engine_markers:
            for engine, engine_classes in SUPPORTED_ENGINES.items():
                if engine.lower() != model_engine.lower():
                    continue
                for engine_class in engine_classes:
                    if engine_class.is_model_family_supported(model_family):
                        _check_engine_host(engine_class, model_engine)
                        logger.warning(
                            "Bypassing engine compatibility checks for %s due to "
                            "virtualenv marker.",
                            model_engine,
                        )
                        return engine_class
        return None

    if model_name not in AUDIO_ENGINES:
        engine_cls = _engine_class_by_marker()
        if engine_cls is not None:
            return engine_cls
        raise ValueError(f"Audio model {model_name} not found.")

    try:
        return check_engine_by_model_name_and_engine(model_engine, model_name)
    except ValueError:
        engine_cls = _engine_class_by_marker()
        if engine_cls is not None:
            return engine_cls
        raise


def generate_engine_config_by_model_name(model_family: "AudioModelFamilyV2") -> None:
    model_name = model_family.model_name
    engines: Dict[str, List[Dict[str, Any]]] = AUDIO_ENGINES.get(model_name, {})
    for engine, classes in SUPPORTED_ENGINES.items():
        for cls in classes:
            if cls.match(model_family):
                engine_params = engines.get(engine, [])
                already_exists = any(
                    param["model_name"] == model_name for param in engine_params
                )
                if not already_exists:
                    engine_params.append(
                        {
                            "model_name": model_name,
                            "model_format": getattr(model_family, "model_format", None),
                            "audio_class": cls,
                            **(
                                {
                                    "default_model_config": copy.deepcopy(
                                        model_family.default_model_config
                                    )
                                }
                                if getattr(model_family, "default_model_config", None)
                                else {}
                            ),
                        }
                    )
                engines[engine] = engine_params
                break
    if engines:
        AUDIO_ENGINES[model_name] = engines
