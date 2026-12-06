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
import logging
from typing import Any, List, Optional, Set

from ..._compat import Literal
from ..custom import ModelRegistry
from .core import ImageModelFamilyV2

logger = logging.getLogger(__name__)


class CustomImageModelFamilyV2(ImageModelFamilyV2):
    version: Literal[2] = 2
    model_id: Optional[str]  # type: ignore
    model_revision: Optional[str]  # type: ignore
    model_uri: Optional[str]
    controlnet: Optional[List["CustomImageModelFamilyV2"]]


UD_IMAGES: List[CustomImageModelFamilyV2] = []


class ImageModelRegistry(ModelRegistry):
    model_type = "image"

    def __init__(self):
        from .core import BUILTIN_IMAGE_MODELS

        super().__init__()
        self.models = UD_IMAGES
        self.builtin_models = list(BUILTIN_IMAGE_MODELS.keys())

    def get_builtin_model_families(self) -> List[Any]:
        from ..custom import flatten_builtin_families
        from .core import BUILTIN_IMAGE_MODELS

        return flatten_builtin_families(BUILTIN_IMAGE_MODELS)

    def get_cache_dirs(self, model_family: Any) -> Set[str]:
        from .cache_manager import ImageCacheManager
        from .core import _image_cache_variants
        from .minimax_h3 import (
            MINIMAX_H3_IMAGE_NAME,
            MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES,
            prepare_native_model_spec,
        )

        paths = {
            ImageCacheManager.get_cache_dir_for_family(variant)
            for _, variant in _image_cache_variants(model_family)
        }
        if model_family.model_name == MINIMAX_H3_IMAGE_NAME:
            paths.update(
                ImageCacheManager.get_cache_dir_for_family(
                    prepare_native_model_spec(model_family, cache_name, legacy=True)
                )
                for cache_name in MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES
            )
        return paths

    def remove_ud_model_files(self, model_spec):
        from .cache_manager import ImageCacheManager

        # The cache link is named by ImageCacheManager (it may carry a
        # model_format/quantization suffix), so remove that one and not the
        # base CacheManager path, which can belong to another model.
        cache_manager = ImageCacheManager(model_spec)
        cache_manager.unregister_custom_model(self.model_type)


def get_user_defined_images() -> List[ImageModelFamilyV2]:
    from ..custom import RegistryManager

    registry = RegistryManager.get_registry("image")
    return registry.get_custom_models()


def register_image(model_spec: CustomImageModelFamilyV2, persist: bool):
    from ..custom import RegistryManager

    registry = RegistryManager.get_registry("image")
    registry.register(model_spec, persist)
    if model_spec.model_ability and "ocr" in model_spec.model_ability:
        from .ocr.ocr_family import generate_engine_config_by_model_name

        generate_engine_config_by_model_name(model_spec)
    else:
        from .engine_family import generate_engine_config_by_model_name

        generate_engine_config_by_model_name(model_spec)


def unregister_image(model_name: str, raise_error: bool = True):
    from ..custom import RegistryManager

    registry = RegistryManager.get_registry("image")
    registry.unregister(model_name, raise_error)
    from .engine_family import IMAGE_ENGINES
    from .ocr.ocr_family import OCR_ENGINES

    if model_name in OCR_ENGINES:
        del OCR_ENGINES[model_name]
    if model_name in IMAGE_ENGINES:
        del IMAGE_ENGINES[model_name]
