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
from typing import TYPE_CHECKING, Literal, Tuple, Type, Union

from ..cache_manager import CacheManager
from .core import configure_native_launch
from .hunyuan3d_runtime import resolve_shape_runtime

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
        except ValueError as error:
            return False, str(error)
        return True

    configure_launch = staticmethod(configure_native_launch)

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
