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

from __future__ import annotations

import collections.abc
import logging
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union, cast

from ...types import PeftModelConfig
from ...utils import get_model_python_version
from ..core import CacheableModelSpec, VirtualEnvSettings
from ..utils import ModelInstanceInfoMixin
from .utils import IDEOGRAM46_MODEL_NAME, OCRIA_MODEL_NAMES

if TYPE_CHECKING:
    from .docanalyze.mineru25 import Mineru2_5Model
    from .engine_family import ImageEngineModel
    from .ocr.ocr_family import OCRModel

logger = logging.getLogger(__name__)

IMAGE_MODEL_DESCRIPTIONS: Dict[str, List[Dict]] = defaultdict(list)
BUILTIN_IMAGE_MODELS: Dict[str, List["ImageModelFamilyV2"]] = {}


def get_image_model_descriptions():
    import copy

    from .minimax_h3 import MINIMAX_H3_IMAGE_NAME

    descriptions = copy.deepcopy(IMAGE_MODEL_DESCRIPTIONS)
    # Workers can register again without reloading the catalog. Re-read the
    # cache state of each source-specific checkpoint at registration time.
    for name in (*OCRIA_MODEL_NAMES, IDEOGRAM46_MODEL_NAME):
        if name in BUILTIN_IMAGE_MODELS:
            descriptions[name] = [
                version
                for spec in BUILTIN_IMAGE_MODELS[name]
                for version in spec.to_version_info()
            ]
    if MINIMAX_H3_IMAGE_NAME in BUILTIN_IMAGE_MODELS:
        descriptions[MINIMAX_H3_IMAGE_NAME] = get_minimax_image_versions(
            BUILTIN_IMAGE_MODELS[MINIMAX_H3_IMAGE_NAME]
        )
    return descriptions


class ImageModelFamilyV2(CacheableModelSpec, ModelInstanceInfoMixin):
    version: Literal[2] = 2
    model_family: str
    model_name: str
    model_id: str
    model_revision: str
    model_hub: str = "huggingface"
    model_ability: Optional[List[str]]
    controlnet: Optional[List["ImageModelFamilyV2"]]
    default_model_config: Optional[dict] = {}
    default_generate_config: Optional[dict] = {}
    gguf_model_id: Optional[str]
    gguf_quantizations: Optional[List[str]]
    gguf_model_file_name_template: Optional[str]
    lightning_model_id: Optional[str]
    lightning_versions: Optional[List[str]]
    lightning_model_file_name_template: Optional[str]
    lightning_model_loaded: bool = False
    lightning_inference_steps: Optional[int] = None

    virtualenv: Optional[VirtualEnvSettings]
    # Provenance: True only for bundled built-in models (gates trust_remote_code).
    is_builtin: bool = False

    class Config:
        extra = "allow"

    def to_description(self):
        if self.controlnet is not None:
            controlnet = [cn.dict() for cn in self.controlnet]
        else:
            controlnet = self.controlnet
        description = {
            "model_type": "image",
            "address": getattr(self, "address", None),
            "accelerators": getattr(self, "accelerators", None),
            "model_name": self.model_name,
            "model_engine": getattr(self, "model_engine", None),
            "model_family": self.model_family,
            "model_revision": self.model_revision,
            "model_ability": self.model_ability,
            "controlnet": controlnet,
            "model_base": getattr(self, "model_base", None),
        }
        if self.lightning_model_loaded:
            description["lightning_inference_steps"] = self.lightning_inference_steps
        if self.model_name == IDEOGRAM46_MODEL_NAME:
            description.update(
                model_format=getattr(self, "model_format", None),
                quantization=getattr(self, "quantization", None),
                model_id=self.model_id,
                model_hub=self.model_hub,
            )
        return description

    def to_version_info(self):
        from .cache_manager import ImageCacheManager
        from .minimax_h3 import parse_native_cache_version
        from .utils import get_model_version

        cache_manager = ImageCacheManager(self)

        if not self.controlnet:
            version_info = {
                "model_version": get_model_version(self, None),
                "model_file_location": cache_manager.get_cache_dir(),
                "cache_status": cache_manager.get_cache_status(),
            }
            quantization = getattr(self, "quantization", None)
            native_version = parse_native_cache_version(version_info["model_version"])
            if native_version and native_version[1]:
                version_info.update(
                    model_hub=self.model_hub,
                    model_revision=self.model_revision,
                    model_format="diffusers",
                )
            elif self.model_name in (*OCRIA_MODEL_NAMES, IDEOGRAM46_MODEL_NAME):
                version_info.update(
                    model_hub=self.model_hub,
                    model_format=getattr(self, "model_format", None),
                    quantization=quantization,
                )
            elif self.model_family == "sensenova_u1" and quantization:
                version_info.update(
                    model_version=f"{version_info['model_version']}--{quantization}",
                    model_format=getattr(self, "model_format", None),
                    quantization=quantization,
                )
            return [version_info]
        else:
            res = []
            for cn in self.controlnet:
                res.append(
                    {
                        "model_version": get_model_version(self, cn),
                        "model_file_location": cache_manager.get_cache_dir(),
                        "cache_status": cache_manager.get_cache_status(),
                        "controlnet": cn.model_name,
                    }
                )
            return res


def _image_cache_variants(
    image_model: ImageModelFamilyV2,
) -> List[Tuple[Optional[str], ImageModelFamilyV2]]:
    from .minimax_h3 import (
        MINIMAX_H3_IMAGE_NAME,
        MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES,
        prepare_native_model_spec,
    )

    if image_model.model_name != MINIMAX_H3_IMAGE_NAME:
        return [(None, image_model)]
    variants: List[Tuple[Optional[str], ImageModelFamilyV2]] = [
        ("diffusers", image_model)
    ]
    variants.extend(
        (engine, prepare_native_model_spec(image_model, cache_name))
        for cache_name, engine in MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES.items()
    )
    return variants


def get_image_registration_specs(
    image_model: ImageModelFamilyV2,
) -> List[Dict[str, Any]]:
    from .cache_manager import ImageCacheManager

    specs = []
    for engine, variant in _image_cache_variants(image_model):
        spec: Dict[str, Any] = {
            "model_format": getattr(variant, "model_format", None)
            or ("diffusers" if engine else "pytorch"),
            "quantization": getattr(variant, "quantization", None),
            "model_hub": variant.model_hub,
            "model_id": variant.model_id,
            "cache_status": ImageCacheManager(variant).get_cache_status(),
        }
        if engine:
            spec["model_engine"] = engine
        if engine in ("vLLM", "SGLang"):
            spec["cache_name"] = variant.cache_name
            spec["model_revision"] = variant.model_revision
        specs.append(spec)
    return specs


def generate_image_description(
    image_model: ImageModelFamilyV2,
) -> Dict[str, List[Dict]]:
    res = defaultdict(list)
    # Register cached artifacts even on workers that cannot launch the engine.
    for _, variant in _image_cache_variants(image_model):
        res[image_model.model_name].extend(variant.to_version_info())
    return res


def get_minimax_image_versions(families: List[ImageModelFamilyV2]) -> List[Dict]:
    from .minimax_h3 import (
        MINIMAX_H3_IMAGE_NAME,
        MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES,
        prepare_native_model_spec,
    )

    versions: Dict[str, Dict] = {}
    for family in families:
        for version in generate_image_description(family)[MINIMAX_H3_IMAGE_NAME]:
            versions.setdefault(version["model_version"], version)

    # Keep old link trees discoverable without assigning them to either hub.
    for cache_name in MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES:
        legacy_spec = prepare_native_model_spec(families[0], cache_name, legacy=True)
        for version in legacy_spec.to_version_info():
            if version["cache_status"]:
                versions[version["model_version"]] = version
    return list(versions.values())


def _is_ocr_gguf(
    model_format: Optional[str],
    gguf_quantization: Optional[str] = None,
    gguf_model_path: Optional[str] = None,
) -> bool:
    return (model_format or "").lower() == "ggufv2" or bool(
        gguf_quantization or gguf_model_path
    )


def _default_ocr_engine(model_name: str) -> str:
    from .ocr.ocr_family import OCR_ENGINES

    # Default to transformers, but fall back to the model's sole engine
    # for models that don't support transformers (e.g. DeepDoc).
    available_engines = OCR_ENGINES.get(model_name, {})
    if "transformers" in available_engines or not available_engines:
        return "transformers"
    return next(iter(available_engines))


def resolve_image_model_engine(
    model_name: str,
    model_engine: Optional[str] = None,
    model_format: Optional[str] = None,
    gguf_quantization: Optional[str] = None,
    gguf_model_path: Optional[str] = None,
) -> Optional[str]:
    from .engine_family import IMAGE_ENGINES
    from .ocr.ocr_family import OCR_ENGINES

    if model_name in OCR_ENGINES:
        if model_engine:
            return model_engine
        # Pick the engine create_image_model_instance would default to, so
        # the launch's virtualenv markers (`#engine# == ...`) match it.
        if _is_ocr_gguf(model_format, gguf_quantization, gguf_model_path):
            return "llama.cpp"
        return _default_ocr_engine(model_name)

    available_engines = IMAGE_ENGINES.get(model_name)
    if not available_engines:
        return model_engine
    if model_engine is None:
        return next(iter(available_engines))
    return next(
        (
            engine
            for engine in available_engines
            if engine.lower() == model_engine.lower()
        ),
        model_engine,
    )


def match_diffusion(
    model_name: str,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ] = None,
    *,
    quantization: Optional[str] = None,
) -> ImageModelFamilyV2:
    from ..utils import download_from_modelscope
    from . import BUILTIN_IMAGE_MODELS
    from .custom import get_user_defined_images

    for model_spec in get_user_defined_images():
        if model_spec.model_name == model_name:
            return model_spec

    candidates = BUILTIN_IMAGE_MODELS.get(model_name)
    if not candidates:
        raise ValueError(
            f"Image model {model_name} not found, available"
            f"model list: {BUILTIN_IMAGE_MODELS.keys()}"
        )

    # OCR selects its own format and quantization in _select_ocr_model_family.
    quantizations = {
        getattr(spec, "quantization")
        for spec in candidates
        if "ocr" not in (spec.model_ability or [])
        and getattr(spec, "quantization", None)
    }
    if quantization and quantizations:
        from .engine_family import _option_matches

        if not any(_option_matches(quantization, q) for q in quantizations):
            raise ValueError(
                f"Image model {model_name} does not support quantization "
                f"{quantization!r}; available: {sorted(quantizations)}."
            )
        candidates = [
            spec
            for spec in candidates
            if _option_matches(quantization, getattr(spec, "quantization", None))
        ]

    if download_hub == "modelscope" or (
        download_hub is None and download_from_modelscope()
    ):
        for spec in candidates:
            if spec.model_hub == "modelscope":
                return spec
    return next(spec for spec in candidates if spec.model_hub == "huggingface")


def create_ocr_model_instance(
    model_uid: str,
    model_spec: ImageModelFamilyV2,
    model_engine: Optional[str] = None,
    model_path: Optional[str] = None,
    **kwargs,
) -> OCRModel:
    from .cache_manager import ImageCacheManager
    from .ocr.ocr_family import (
        check_engine_by_model_name_and_engine,
        check_engine_by_model_name_and_engine_with_virtual_env,
    )

    enable_virtual_env = kwargs.pop("enable_virtual_env", None)
    skip_preflight = kwargs.pop("_xinference_skip_runtime_preflight", False)
    python_executable = kwargs.pop("_xinference_model_python_executable", None)
    if model_spec.model_name == "PaddleOCR-VL-1.8" and not skip_preflight:
        version = get_model_python_version(
            python_executable, model_name=model_spec.model_name
        )
        if version < (3, 11):
            raise ValueError(
                "PaddleOCR-VL-1.8 requires Python 3.11 or newer "
                f"(found {version[0]}.{version[1]})."
            )

    if model_engine is None:
        from .ocr.ocr_family import OCR_ENGINES

        model_engine = _default_ocr_engine(model_spec.model_name)
        available_engines = OCR_ENGINES.get(model_spec.model_name, {})
        if model_engine != "transformers" and len(available_engines) > 1:
            logger.warning(
                "Multiple engines available for model %s (%s); "
                "defaulting to %s. Pass model_engine to choose explicitly.",
                model_spec.model_name,
                ", ".join(available_engines),
                model_engine,
            )

    model_format = getattr(model_spec, "model_format", None)
    quantization = getattr(model_spec, "quantization", None)
    if enable_virtual_env is None:
        from ...constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV

    if enable_virtual_env:
        ocr_cls = check_engine_by_model_name_and_engine_with_virtual_env(
            model_engine,
            model_spec.model_name,
            model_format,
            quantization,
            model_family=model_spec,
        )
    else:
        ocr_cls = check_engine_by_model_name_and_engine(
            model_engine,
            model_spec.model_name,
            model_format,
            quantization,
        )
    if not skip_preflight and (
        not enable_virtual_env or getattr(ocr_cls, "preflight_with_virtualenv", False)
    ):
        preflight = getattr(ocr_cls, "preflight", None)
        if callable(preflight):
            preflight(model_spec, model_engine, python_executable=python_executable)
    if not model_path:
        cache_manager = ImageCacheManager(model_spec)
        if getattr(model_spec, "model_format", None) == "ggufv2":
            model_path = cache_manager.cache_ocr_gguf()
        else:
            model_path = cache_manager.cache()

    # Record the engine actually used (including the default fallback above) on
    # the family object so ``to_description`` can surface it to ``/v1/models``.
    # Copy first to avoid mutating the shared builtin family object.
    model_spec = model_spec.copy()
    model_spec.model_engine = model_engine
    return ocr_cls(
        model_uid,
        model_path,
        model_spec=model_spec,
        **kwargs,
    )


def create_document_parse_model_instance(
    model_uid: str,
    model_spec: ImageModelFamilyV2,
    model_engine: Optional[str] = None,
    model_path: Optional[str] = None,
    **kwargs,
) -> Mineru2_5Model:
    from .cache_manager import ImageCacheManager
    from .docanalyze.mineru25 import Mineru2_5Model

    if not model_path:
        cache_manager = ImageCacheManager(model_spec)
        model_path = cache_manager.cache()

    backend_by_engine = {
        "transformers": "transformers",
        "vllm": "vllm-async-engine",
    }

    normalized_engine = (model_engine or "vLLM").lower()
    if normalized_engine not in backend_by_engine:
        raise ValueError(
            f"MinerU2.5 only supports transformers and vLLM, got {model_engine}"
        )

    model = Mineru2_5Model(
        model_uid,
        model_path,
        model_spec=model_spec,
        backend=backend_by_engine[normalized_engine],
        **kwargs,
    )
    return model


def create_image_model_instance(
    model_uid: str,
    model_name: str,
    peft_model_config: Optional[PeftModelConfig] = None,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ] = None,
    model_path: Optional[str] = None,
    model_engine: Optional[str] = None,
    model_format: Optional[str] = None,
    quantization: Optional[str] = None,
    gguf_quantization: Optional[str] = None,
    gguf_model_path: Optional[str] = None,
    lightning_version: Optional[str] = None,
    lightning_model_path: Optional[str] = None,
    **kwargs,
) -> Union[
    ImageEngineModel,
    OCRModel,
    Mineru2_5Model,
]:
    from .cache_manager import ImageCacheManager

    enable_virtual_env = kwargs.pop("enable_virtual_env", None)
    skip_preflight = kwargs.pop("_xinference_skip_runtime_preflight", False)
    python_executable = kwargs.pop("_xinference_model_python_executable", None)
    model_spec = match_diffusion(model_name, download_hub, quantization=quantization)
    use_legacy_cache = kwargs.pop("_xinference_minimax_legacy_cache", False)
    if model_spec.model_ability and "ocr" in model_spec.model_ability:
        ocr_gguf = _is_ocr_gguf(model_format, gguf_quantization, gguf_model_path)
        ocr_engine = model_engine or (
            "llama.cpp" if ocr_gguf else _default_ocr_engine(model_name)
        )
        model_spec = _select_ocr_model_family(
            model_name,
            ocr_engine,
            download_hub,
            model_format=model_format or ("ggufv2" if ocr_gguf else None),
            quantization=quantization or gguf_quantization,
        )
        return create_ocr_model_instance(
            model_uid=model_uid,
            model_spec=model_spec,
            model_engine=ocr_engine if ocr_gguf else model_engine,
            model_path=(gguf_model_path or model_path) if ocr_gguf else model_path,
            enable_virtual_env=enable_virtual_env,
            _xinference_skip_runtime_preflight=skip_preflight,
            _xinference_model_python_executable=python_executable,
            **kwargs,
        )

    if model_spec.model_ability and "docanalyze" in model_spec.model_ability:
        return create_document_parse_model_instance(
            model_uid=model_uid,
            model_spec=model_spec,
            model_engine=model_engine,
            model_path=model_path,
            **kwargs,
        )

    # Reject an unsupported engine, lightning version or GGUF selection before
    # any cache call below can download.
    from .engine_family import (
        check_engine_by_model_name_and_engine,
        check_engine_by_model_name_and_engine_with_virtual_env,
    )
    from .minimax_h3 import MINIMAX_H3_IMAGE_NAME

    model_engine = resolve_image_model_engine(model_name, model_engine) or "diffusers"
    minimax_sglang = (
        model_spec.model_name == MINIMAX_H3_IMAGE_NAME
        and model_engine.lower() == "sglang"
    )
    if minimax_sglang:
        model_engine = "SGLang"
        if not skip_preflight:
            from .engine import SGLangImageModel

            SGLangImageModel.validate_minimax_h3_launch(python_executable)

    if enable_virtual_env is None:
        from ...constants import XINFERENCE_ENABLE_VIRTUAL_ENV

        enable_virtual_env = XINFERENCE_ENABLE_VIRTUAL_ENV

    # A MiniMax SGLang cache-only call can resolve the catalog engine on a
    # worker without a runnable SGLang environment or an accelerator.
    if enable_virtual_env or (minimax_sglang and skip_preflight):
        model_cls = check_engine_by_model_name_and_engine_with_virtual_env(
            model_engine,
            model_spec.model_name,
            model_format,
            quantization,
            model_family=model_spec,
        )
    else:
        model_cls = check_engine_by_model_name_and_engine(
            model_engine,
            model_spec.model_name,
            model_format,
            quantization,
        )
    from .minimax_h3 import (
        MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES,
        legacy_native_cache_matches,
        prepare_native_model_spec,
    )

    explicit_offload = False
    if model_spec.model_name == MINIMAX_H3_IMAGE_NAME:
        for cache_name, engine in MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES.items():
            if engine.lower() == model_engine.lower():
                if use_legacy_cache and not skip_preflight and model_path is None:
                    legacy_spec = prepare_native_model_spec(
                        model_spec, cache_name, legacy=True
                    )
                    cache_dir = ImageCacheManager(legacy_spec).get_cache_dir()
                    legacy_family = next(
                        (
                            family
                            for family in BUILTIN_IMAGE_MODELS.get(model_name, [])
                            if legacy_native_cache_matches(family, cache_dir)
                        ),
                        None,
                    )
                    if legacy_family is not None:
                        model_spec = prepare_native_model_spec(
                            legacy_family, cache_name, legacy=True
                        )
                        break
                model_spec = prepare_native_model_spec(model_spec, cache_name)
                break
        explicit_offload = (
            model_engine.lower() == "vllm"
            and kwargs.get("diffusion_offload_config") is not None
        )
    model_default_config = (model_spec.default_model_config or {}).copy()
    if explicit_offload:
        # Omni rejects conflicting offload strategies. Drop only the catalog
        # default and let Omni validate explicit launch options.
        model_default_config.pop("cpu_offload", None)
    model_default_config.update(kwargs)
    kwargs = model_default_config

    preflight_batching = getattr(model_cls, "preflight_batching", None)
    if callable(preflight_batching) and not skip_preflight:
        preflight_batching(kwargs)

    preflight = getattr(model_cls, "preflight", None)
    if callable(preflight) and not skip_preflight:
        preflight(
            **{
                **kwargs,
                "quantization": getattr(model_spec, "quantization", None),
                "python_executable": python_executable,
            }
        )
    cache_manager = ImageCacheManager(model_spec)
    if not lightning_model_path and lightning_version:
        cache_manager.check_lightning(lightning_version)
    if not gguf_model_path and gguf_quantization:
        cache_manager.check_gguf(gguf_quantization)

    controlnet = kwargs.get("controlnet")
    local_controlnets = None
    if isinstance(controlnet, collections.abc.Mapping):
        local_controlnets = controlnet
        controlnet = list(local_controlnets)
        if not controlnet:
            kwargs.pop("controlnet")
            controlnet = None
    if controlnet is not None:
        if isinstance(controlnet, str):
            controlnet = [controlnet]
        elif not isinstance(controlnet, collections.abc.Sequence):
            raise ValueError(
                "controlnet should be a str, a list of str, or a mapping of names "
                "to local paths."
            )
        elif len(set(controlnet)) != len(controlnet):
            raise ValueError("controlnet should be a list of unique str.")
        elif not model_spec.controlnet:
            raise ValueError(f"Model {model_name} has empty controlnet list.")

        controlnet_model_paths = []
        assert model_spec.controlnet is not None
        for name in controlnet:
            for cn_model_spec in model_spec.controlnet:
                if cn_model_spec.model_name == name:
                    if local_controlnets is None:
                        cn_cache_manager = ImageCacheManager(cn_model_spec)
                        controlnet_model_path = (
                            cn_cache_manager.cache_for_controlnet_launch()
                        )
                    else:
                        controlnet_model_path = local_controlnets[name]
                        if not isinstance(
                            controlnet_model_path, str
                        ) or not os.path.isdir(controlnet_model_path):
                            raise ValueError(
                                f"Local ControlNet path for {name!r} must be an "
                                f"existing directory: {controlnet_model_path!r}."
                            )
                    controlnet_model_paths.append(controlnet_model_path)
                    break
            else:
                raise ValueError(
                    f"controlnet `{name}` is not supported for model `{model_name}`."
                )
        if len(controlnet_model_paths) == 1:
            kwargs["controlnet"] = (controlnet[0], controlnet_model_paths[0])
        else:
            kwargs["controlnet"] = [
                (n, path) for n, path in zip(controlnet, controlnet_model_paths)
            ]
    if not model_path:
        model_path = cache_manager.cache()
    if not gguf_model_path and gguf_quantization:
        gguf_model_path = cache_manager.cache_gguf(gguf_quantization)
    if not lightning_model_path and lightning_version:
        lightning_model_path = cache_manager.cache_lightning(lightning_version)
    if peft_model_config is not None:
        lora_model = peft_model_config.peft_model
        lora_load_kwargs = peft_model_config.image_lora_load_kwargs
        lora_fuse_kwargs = peft_model_config.image_lora_fuse_kwargs
    else:
        lora_model = None
        lora_load_kwargs = None
        lora_fuse_kwargs = None

    # Record the engine actually used (including the default fallback above) on
    # the family object so ``to_description`` can surface it to ``/v1/models``.
    # Copy first to avoid mutating the shared builtin family object.
    model_spec = model_spec.copy()
    model_spec.model_engine = model_engine
    if lightning_version and model_engine.lower() == "diffusers":
        kwargs["lightning_version"] = lightning_version
    model = model_cls(
        model_uid,
        model_path,
        lora_model=lora_model,
        lora_load_kwargs=lora_load_kwargs,
        lora_fuse_kwargs=lora_fuse_kwargs,
        model_spec=model_spec,
        gguf_model_path=gguf_model_path,
        lightning_model_path=lightning_model_path,
        **kwargs,
    )
    return model


def _select_ocr_model_family(
    model_name: str,
    model_engine: str,
    download_hub: Optional[
        Literal["huggingface", "modelscope", "openmind_hub", "csghub"]
    ],
    model_format: Optional[str] = None,
    quantization: Optional[str] = None,
) -> ImageModelFamilyV2:
    from ..utils import download_from_modelscope
    from . import BUILTIN_IMAGE_MODELS
    from .custom import get_user_defined_images

    candidates: List[ImageModelFamilyV2] = []
    for model_spec in get_user_defined_images():
        if model_spec.model_name == model_name:
            candidates.append(model_spec)

    if not candidates and model_name in BUILTIN_IMAGE_MODELS:
        candidates = BUILTIN_IMAGE_MODELS[model_name]

    if not candidates:
        raise ValueError(
            f"Image model {model_name} not found, available"
            f"model list: {BUILTIN_IMAGE_MODELS.keys()}"
        )

    prefer_modelscope = download_hub == "modelscope" or (
        download_hub is None and download_from_modelscope()
    )
    preferred_hubs = (
        ["modelscope", "huggingface"]
        if prefer_modelscope
        else ["huggingface", "modelscope"]
    )

    def _hub_rank(spec: ImageModelFamilyV2) -> int:
        try:
            return preferred_hubs.index(spec.model_hub)
        except ValueError:
            return len(preferred_hubs)

    engine = model_engine.lower()
    if engine == "mlx":
        filtered = [c for c in candidates if getattr(c, "model_format", None) == "mlx"]
    elif engine == "llama.cpp":
        filtered = [
            c for c in candidates if getattr(c, "model_format", None) == "ggufv2"
        ]
    else:
        filtered = [
            c
            for c in candidates
            if getattr(c, "model_format", None) not in ("mlx", "ggufv2")
        ]
        if not filtered:
            filtered = candidates

    if model_format:
        requested_format = model_format.lower()
        filtered = [
            c
            for c in filtered
            if isinstance(getattr(c, "model_format", None), str)
            and cast(str, getattr(c, "model_format", None)).lower() == requested_format
        ]

    if quantization:
        requested_quant = quantization.lower()
        filtered = [
            c
            for c in filtered
            if isinstance(getattr(c, "quantization", None), str)
            and cast(str, getattr(c, "quantization", None)).lower() == requested_quant
        ]

    if not filtered:
        raise ValueError(
            "Image OCR model not found for "
            f"name={model_name}, engine={model_engine}, "
            f"format={model_format}, quantization={quantization}."
        )

    filtered.sort(key=_hub_rank)
    return filtered[0]
