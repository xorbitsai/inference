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
import importlib.util
import sys
from typing import TYPE_CHECKING, List, Literal, Optional, Tuple, Type, Union

from ..cache_manager import CacheManager
from .hunyuan3d_runtime import resolve_paint_runtime, resolve_shape_runtime

if TYPE_CHECKING:
    from .core import ThreeDModelFamilyV1
    from .hunyuan3d import Hunyuan3DShapeModel


class Hunyuan3DNativeEngine:
    @classmethod
    def match(cls, family: "ThreeDModelFamilyV1") -> bool:
        return (
            family.model_family == "Hunyuan3D-2.1" and family.model_format == "pytorch"
        )

    is_model_family_supported = match

    @classmethod
    def check_host(cls) -> Union[Literal[True], Tuple[Literal[False], str]]:
        from ..utils import has_cuda_device

        if not sys.platform.startswith("linux") or not has_cuda_device():
            return False, "The native 3D engine requires Linux and an NVIDIA CUDA GPU"
        try:
            resolve_shape_runtime(required=True)
            resolve_paint_runtime()
        except ValueError as error:
            return False, str(error)
        return True

    @staticmethod
    def configure_launch(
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

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        for module in (
            "torch",
            "torchvision",
            "cv2",
            "trimesh",
            "pymeshlab",
            "skimage",
            "timm",
            "omegaconf",
            "diffusers",
            "transformers",
        ):
            if importlib.util.find_spec(module) is None:
                return False, f"Library '{module}' is not installed"
        return True

    @staticmethod
    def model_class() -> Type["Hunyuan3DShapeModel"]:
        from .hunyuan3d import Hunyuan3DShapeModel

        return Hunyuan3DShapeModel

    @staticmethod
    def cache_manager(family: "ThreeDModelFamilyV1") -> CacheManager:
        from .hunyuan3d import Hunyuan3DShapeCacheManager

        return Hunyuan3DShapeCacheManager(family)
