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

if TYPE_CHECKING:
    from .core import ThreeDModelFamilyV1
    from .trellis2 import Trellis2Model


class Trellis2NativeEngine:
    @classmethod
    def match(cls, family: "ThreeDModelFamilyV1") -> bool:
        return (
            family.model_family == "TRELLIS.2-4B" and family.model_format == "pytorch"
        )

    configure_launch = staticmethod(configure_native_launch)

    @classmethod
    def check_host(cls) -> Union[Literal[True], Tuple[Literal[False], str]]:
        from ..utils import has_cuda_device

        if not sys.platform.startswith("linux") or not has_cuda_device():
            return False, "The native 3D engine requires Linux and an NVIDIA CUDA GPU"
        from .trellis2 import resolve_trellis2_runtime

        try:
            resolve_trellis2_runtime(required=True)
        except ValueError as error:
            return False, str(error)
        return True

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        for module in (
            "torch",
            "torchvision",
            "transformers",
            "safetensors",
            "trimesh",
            "cv2",
            "easydict",
            "timm",
            "kornia",
            "nvdiffrast",
            "cumesh",
            "flex_gemm",
            "o_voxel",
            "plyfile",
            "zstandard",
        ):
            if importlib.util.find_spec(module) is None:
                return False, f"Library '{module}' is not installed"
        return True

    @staticmethod
    def model_class() -> Type["Trellis2Model"]:
        from .trellis2 import Trellis2Model

        return Trellis2Model

    @staticmethod
    def cache_manager(family: "ThreeDModelFamilyV1") -> CacheManager:
        from .trellis2_cache import Trellis2CacheManager

        return Trellis2CacheManager(family)
