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
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import machine, system
from sys import version_info
from typing import Dict, List, Literal, Optional

from packaging.version import InvalidVersion, Version

from ..._compat import BaseModel
from ...device_utils import gpu_count
from ..cache_manager import CacheManager
from ..core import CacheableModelSpec, VirtualEnvSettings
from ..utils import ModelInstanceInfoMixin, _clean_engine_param

BUILTIN_DECISION_MODELS: Dict[str, List["DecisionFamily"]] = {}
# Engine availability is evaluated on the worker that will run the model.
_ENGINE_REQUIREMENTS = {
    "vLLM": (("vllm", "0.34.0"),),
    "SGLang": (("sglang", "0.5.23"),),
    "llama.cpp": (("xllamacpp", "2026.11.12815"),),
    "MLX": (("mlx-vlm", "0.8.1"),),
    "Transformers": (("transformers", "5.17.0"), ("torch", "2.11.0")),
}


class DecisionSpec(CacheableModelSpec, ModelInstanceInfoMixin):
    model_format: Literal["pytorch", "gguf", "mlx"]
    quantization: str
    transformers_backend: Literal["clef", "clef-flash", "d3"] = "clef"
    reference_sha256: Optional[Dict[str, str]] = None
    mlx_backend: Literal["mlx-vlm", "mlx-decision"] = "mlx-vlm"
    vllm_online_quantization: Optional[Literal["fp8_per_tensor"]] = None
    engines: List[str]
    model_engine: Optional[str] = None
    custom_registration: bool = False
    model_file: Optional[str] = None
    projector_file: Optional[str] = None
    virtualenv: Optional[VirtualEnvSettings] = None

    class Config:
        extra = "allow"

    @property
    def cache_name(self) -> str:
        cache_name = f"{self.model_name}--{self.model_format}--{self.quantization}"
        if self.custom_registration:
            source = (
                self.model_hub,
                self.model_id,
                self.model_revision,
                getattr(self, "model_uri", None),
                self.model_file,
                self.projector_file,
                self.cache_config,
            )
            digest = hashlib.sha256(
                json.dumps(source, sort_keys=True).encode()
            ).hexdigest()
            return f"{cache_name}--{digest[:24]}"
        if self.model_hub == "modelscope":
            return f"{cache_name}--modelscope"
        return cache_name

    def to_description(self) -> dict:
        return {
            "model_type": "decision",
            "model_name": self.model_name,
            "model_engine": self.model_engine,
            "model_format": self.model_format,
            "quantization": self.quantization,
            "model_hub": self.model_hub,
            "model_revision": self.model_revision,
            "model_ability": ["decision", "vision"],
            "address": getattr(self, "address", None),
            "accelerators": getattr(self, "accelerators", None),
        }

    def to_version_info(self) -> dict:
        cache = CacheManager(self)
        return {
            "model_version": self.cache_name,
            "model_file_location": cache.get_cache_dir(),
            "cache_status": cache.get_cache_status(),
            "model_format": self.model_format,
            "quantization": self.quantization,
        }


class DecisionFamily(BaseModel):
    version: Literal[1]
    model_name: str
    model_description: str
    model_family: str = "Clef"
    model_ability: List[str]
    model_size_in_billions: float
    model_specs: List[DecisionSpec]
    is_builtin: bool = False

    def registration(self) -> dict:
        return {
            **self.dict(exclude={"model_specs"}),
            "is_builtin": self.is_builtin,
            "download_hubs": list(
                dict.fromkeys(spec.model_hub for spec in self.model_specs)
            ),
            "model_specs": [
                {**spec.dict(), "cache_status": CacheManager(spec).get_cache_status()}
                for spec in self.model_specs
            ],
        }


def decision_engine_error(
    engine: str,
    spec: DecisionSpec,
    *,
    check_package: bool,
    check_python: bool = True,
) -> Optional[str]:
    if engine == "MLX" and (system() != "Darwin" or machine() != "arm64"):
        return "The MLX decision backend requires Apple Silicon."
    if engine in {"vLLM", "SGLang"}:
        if system() != "Linux":
            return f"The {engine} decision backend requires Linux."
        if not gpu_count():
            return f"The {engine} decision backend requires a visible GPU."
    requirements = _ENGINE_REQUIREMENTS[engine]
    if engine == "Transformers" and spec.transformers_backend == "d3":
        requirements += (("accelerate", "1.10.0"),)
    if engine == "MLX" and spec.mlx_backend == "mlx-decision":
        if check_python and version_info < (3, 12):
            return "The mlx-decision backend requires Python 3.12 or newer."
        requirements = (("mlx-decision", "1.4.0"),)
    if check_package:
        for package, minimum in requirements:
            try:
                if Version(version(package)) >= Version(minimum):
                    continue
            except (PackageNotFoundError, InvalidVersion):
                pass
            return f"The {engine} decision backend requires {package}>={minimum}."
    return None


def get_decision_family(model_name: str) -> Optional[DecisionFamily]:
    from .custom import registry

    families = BUILTIN_DECISION_MODELS.get(model_name)
    return families[0] if families else registry.find_model(model_name)


def get_decision_spec_by_version(model_version: str) -> DecisionSpec:
    from .custom import registry

    if not isinstance(model_version, str) or not model_version:
        raise ValueError("Please specify a Decision model version.")
    families = [entries[0] for entries in BUILTIN_DECISION_MODELS.values()]
    for family in families + registry.get_custom_models():
        if model_version.startswith(f"{family.model_name}--"):
            for spec in family.model_specs:
                if spec.cache_name == model_version:
                    return spec
    raise ValueError(f"Decision model version {model_version!r} is not registered.")


def match_decision_spec(
    model_name: str,
    model_engine: Optional[str] = None,
    model_format: Optional[str] = None,
    quantization: Optional[str] = None,
    download_hub: Optional[str] = None,
    *,
    model_version: Optional[str] = None,
    cpu_only: bool = False,
) -> DecisionSpec:
    family = get_decision_family(model_name)
    if family is None:
        raise ValueError(f"Decision model {model_name!r} is not registered.")

    # Match model formats case-insensitively, as the LLM, embedding and
    # rerank matchers do.
    requested_format = (
        model_format.lower() if isinstance(model_format, str) else model_format
    )
    candidates = [
        (engine, spec)
        for spec in family.model_specs
        for engine in spec.engines
        if (download_hub is None or download_hub == spec.model_hub)
        and (model_format is None or requested_format == spec.model_format.lower())
        and (quantization is None or quantization.lower() == spec.quantization.lower())
        and (model_version is None or model_version == spec.cache_name)
    ]
    for engine, spec in sorted(
        candidates, key=lambda item: tuple(_ENGINE_REQUIREMENTS).index(item[0])
    ):
        if model_engine is not None and engine.lower() == model_engine.lower():
            return spec.copy(update={"model_engine": engine})
        if cpu_only and engine not in {"Transformers", "llama.cpp"}:
            continue
        if (
            model_engine is None
            and decision_engine_error(
                engine, spec, check_package=False, check_python=False
            )
            is None
        ):
            return spec.copy(update={"model_engine": engine})
    raise ValueError(
        f"Decision model {model_name!r} has no matching engine, format, quantization and download source."
    )


def get_decision_engines(
    model_name: str, enable_virtual_env: bool
) -> Optional[Dict[str, object]]:
    family = get_decision_family(model_name)
    if family is None:
        return None
    result: Dict[str, object] = {}
    seen = set()
    for spec in family.model_specs:
        for engine in spec.engines:
            key = (engine, spec.model_format, spec.quantization)
            if key in seen:
                continue
            error = decision_engine_error(
                engine, spec, check_package=not enable_virtual_env
            )
            if error is not None:
                result.setdefault(engine, error)
                continue
            seen.add(key)
            entries = result.get(engine)
            if not isinstance(entries, list):
                entries = []
                result[engine] = entries
            entries.append(
                _clean_engine_param(
                    {
                        "model_name": model_name,
                        "model_format": spec.model_format,
                        "model_size_in_billions": family.model_size_in_billions,
                        "quantization": spec.quantization,
                        "quantizations": [spec.quantization],
                        "decision_class": _decision_adapter(engine, spec),
                    },
                    "decision_class",
                )
            )
    return {
        engine: result[engine] for engine in _ENGINE_REQUIREMENTS if engine in result
    }


def _decision_adapter(engine: str, spec: DecisionSpec) -> type:
    from .runtime import (
        ClefFlashTransformersDecisionModel,
        D3TransformersDecisionModel,
        GGUFDecisionModel,
        HTTPDecisionModel,
        MLXDecisionLibraryModel,
        MLXDecisionModel,
        TransformersDecisionModel,
    )

    return {
        "vLLM": HTTPDecisionModel,
        "SGLang": HTTPDecisionModel,
        "llama.cpp": GGUFDecisionModel,
        "Transformers": {
            "clef": TransformersDecisionModel,
            "clef-flash": ClefFlashTransformersDecisionModel,
            "d3": D3TransformersDecisionModel,
        }[spec.transformers_backend],
        "MLX": (
            MLXDecisionLibraryModel
            if spec.mlx_backend == "mlx-decision"
            else MLXDecisionModel
        ),
    }[engine]


def _validate_max_model_len(max_model_len: object) -> None:
    if (
        isinstance(max_model_len, bool)
        or not isinstance(max_model_len, int)
        or not 1 <= max_model_len <= 16384
    ):
        raise ValueError("Decision max_model_len must be an integer from 1 to 16384.")


def _validate_mem_fraction_static(
    engine: Optional[str], mem_fraction_static: object
) -> None:
    if engine == "SGLang" and (
        isinstance(mem_fraction_static, bool)
        or not isinstance(mem_fraction_static, (int, float))
        or not 0 < mem_fraction_static < 1
    ):
        raise ValueError("SGLang mem_fraction_static must be between 0 and 1.")


def create_decision_model_instance(
    model_uid: str,
    model_name: str,
    model_engine: Optional[str],
    model_format: Optional[str],
    quantization: Optional[str],
    model_path: Optional[str],
    download_hub: Optional[str],
    *,
    _xinference_decision_version: Optional[str] = None,
    **kwargs,
):
    from .runtime import _BatchedDecisionModel

    spec = match_decision_spec(
        model_name,
        model_engine,
        model_format,
        quantization,
        download_hub=download_hub if model_path is None else None,
        model_version=_xinference_decision_version,
        cpu_only=kwargs.get("device") == "cpu",
    )
    assert spec.model_engine is not None
    adapter = _decision_adapter(spec.model_engine, spec)
    if model_path is None:
        if "max_model_len" in kwargs:
            _validate_max_model_len(kwargs["max_model_len"])
        if "mem_fraction_static" in kwargs:
            _validate_mem_fraction_static(
                spec.model_engine, kwargs["mem_fraction_static"]
            )
        if issubclass(adapter, _BatchedDecisionModel):
            adapter._parse_batch_options(
                kwargs.get("batch_size"), kwargs.get("batch_interval")
            )
        model_path = CacheManager(spec).cache()
    if not Path(model_path).exists():
        raise ValueError("The decision model path does not exist.")
    return adapter(model_uid, model_path, spec, **kwargs)
