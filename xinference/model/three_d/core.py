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
from threading import RLock
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from ..core import CacheableModelSpec, VirtualEnvSettings
from ..utils import ModelInstanceInfoMixin, download_from_modelscope

REGISTRY_LOCK = RLock()
BUILTIN_THREE_D_MODELS: Dict[str, List["ThreeDModelFamilyV1"]] = {}


class ThreeDModelFamilyV1(CacheableModelSpec, ModelInstanceInfoMixin):
    version: Literal[1]
    model_family: str
    model_format: str = "pytorch"
    model_hub: Literal["huggingface", "modelscope"] = "huggingface"
    model_engine: str = "native"
    model_ability: List[Literal["image_to_mesh"]]
    supports_mesh_texture: bool = False
    default_generate_config: Optional[dict] = None
    virtualenv: Optional[VirtualEnvSettings] = None

    class Config:
        extra = "allow"

    @property
    def cache_name(self) -> str:
        return f"{self.model_name}--{self.model_hub}"

    def to_description(self) -> dict:
        description = {
            "model_type": "3d",
            "address": getattr(self, "address", None),
            "accelerators": getattr(self, "accelerators", None),
            "model_name": self.model_name,
            "model_family": self.model_family,
            "model_revision": self.model_revision,
            "model_ability": self.model_ability,
            "model_format": self.model_format,
            "model_engine": self.model_engine,
            "model_hub": self.model_hub,
        }
        if self.supports_mesh_texture:
            description["supports_mesh_texture"] = True
        return description

    def to_version_info(self) -> dict:
        from .engine import create_three_d_cache_manager

        cache_manager = create_three_d_cache_manager(self)
        return {
            "model_version": self.cache_name,
            "model_file_location": cache_manager.get_cache_dir(),
            "cache_status": cache_manager.get_cache_status(),
        }


def match_three_d_model(
    model_name: str, download_hub: Optional[str] = None
) -> ThreeDModelFamilyV1:
    if download_hub in (None, "auto"):
        download_hub = "modelscope" if download_from_modelscope() else "huggingface"
    with REGISTRY_LOCK:
        families = BUILTIN_THREE_D_MODELS.get(model_name)
        if not families:
            raise ValueError(f"3D model {model_name} not found")
        for family in families:
            if family.model_hub == download_hub:
                return family
    raise ValueError(f"3D model {model_name} is unavailable on {download_hub}")


def resolve_three_d_model_engine(
    model_name: str, model_engine: Optional[str] = None
) -> str:
    from .engine import THREE_D_ENGINES

    with REGISTRY_LOCK:
        engines = THREE_D_ENGINES.get(model_name, {})
        if not engines:
            raise ValueError(f"3D model {model_name} has no available engine")
        if model_engine is None:
            return next(iter(engines))
        for engine in engines:
            if engine.lower() == model_engine.lower():
                return engine
    raise ValueError(f"3D model {model_name} cannot run on engine {model_engine}")


def configure_native_launch(
    *,
    n_worker: Optional[int],
    n_gpu: Optional[Union[int, str]],
    gpu_idx: Optional[Union[int, List[int]]],
    device: Optional[str],
    request_limits: Optional[int],
) -> int:
    if n_worker != 1 or (n_gpu not in (1, "auto") and gpu_idx is None):
        raise ValueError("3D models require one GPU on one worker per replica")
    if isinstance(gpu_idx, list) and len(gpu_idx) != 1:
        raise ValueError("3D models require exactly one GPU index per replica")
    if device not in (None, "auto", "cuda", "cuda:0"):
        raise ValueError("3D models require an NVIDIA CUDA device")
    if request_limits not in (None, 1):
        raise ValueError("3D models support one concurrent request per replica")
    return 1


def prepare_three_d_model_launch(
    model_name: str,
    model_engine: Optional[str],
    download_hub: Optional[str],
    *,
    n_worker: Optional[int],
    n_gpu: Optional[Union[int, str]],
    gpu_idx: Optional[Union[int, List[int]]],
    device: Optional[str],
    request_limits: Optional[int],
) -> Tuple[str, Optional[int]]:
    from .engine import get_three_d_engine_class

    engine = resolve_three_d_model_engine(model_name, model_engine)
    family = match_three_d_model(model_name, download_hub)
    engine_class = get_three_d_engine_class(family, engine)
    configure = getattr(engine_class, "configure_launch", None)
    if configure is not None:
        request_limits = configure(
            n_worker=n_worker,
            n_gpu=n_gpu,
            gpu_idx=gpu_idx,
            device=device,
            request_limits=request_limits,
        )
    result = engine_class.check_host()
    if result is not True:
        raise ValueError(result[1])
    return engine, request_limits


def create_three_d_model_instance(
    model_uid: str,
    model_name: str,
    download_hub: Optional[str] = None,
    model_path: Optional[str] = None,
    model_engine: Optional[str] = None,
    model_format: Optional[str] = None,
    **kwargs,
) -> Any:
    from .engine import create_three_d_cache_manager, get_three_d_engine_class

    engine = resolve_three_d_model_engine(model_name, model_engine)
    family = match_three_d_model(model_name, download_hub).copy(
        update={"model_engine": engine}
    )
    if model_format is not None and model_format.lower() != family.model_format.lower():
        raise ValueError(
            f"3D model {model_name} uses format {family.model_format}; "
            f"requested format {model_format} is unsupported"
        )
    model_class = get_three_d_engine_class(family, engine).model_class()
    if model_path is None:
        model_path = create_three_d_cache_manager(family).cache()
    return model_class(model_uid, model_path, family)
