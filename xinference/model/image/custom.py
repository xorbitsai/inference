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
from typing import Any, Callable, List, Optional, Set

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

    def check_model_uri(self, model_spec: "CustomImageModelFamilyV2"):
        super().check_model_uri(model_spec)
        # ControlNet checkpoints are cached from their own model_uri at launch,
        # so validate them at registration like the main model.
        for controlnet in model_spec.controlnet or ():
            super().check_model_uri(controlnet)

    def get_cache_dirs(self, model_family: Any) -> Set[str]:
        paths = self._get_primary_cache_dirs(model_family)
        if not isinstance(model_family, CustomImageModelFamilyV2):
            paths.update(self._get_shared_cache_dirs(model_family))
        return paths

    def _get_primary_cache_dirs(self, model_family: ImageModelFamilyV2) -> Set[str]:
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

    def _get_shared_cache_dirs(self, model_spec: ImageModelFamilyV2) -> Set[str]:
        from .cache_manager import ImageCacheManager

        return {
            ImageCacheManager.get_cache_dir_for_family(checkpoint)
            for checkpoint in model_spec.controlnet or ()
        }

    def _get_matching_shared_cache_keys(
        self,
        model_spec: ImageModelFamilyV2,
        builtin_family: ImageModelFamilyV2,
        key: Callable[[str], str],
    ) -> Set[str]:
        from .cache_manager import ImageCacheManager

        cache_dir = ImageCacheManager.get_cache_dir_for_family
        requested = [(key(cache_dir(cn)), cn) for cn in model_spec.controlnet or ()]
        matching: Set[str] = set()
        conflicting: Set[str] = set()
        for builtin in builtin_family.controlnet or ():
            path = key(cache_dir(builtin))
            for requested_path, custom in requested:
                if requested_path != path:
                    continue
                if _same_controlnet_checkpoint(custom, builtin):
                    matching.add(path)
                else:
                    conflicting.add(path)
        if matching:
            conflicting.update(
                key(path) for path in self._get_primary_cache_dirs(builtin_family)
            )
        return matching - conflicting


def _same_controlnet_checkpoint(
    custom: ImageModelFamilyV2, builtin: ImageModelFamilyV2
) -> bool:
    return (
        bool(builtin.model_id)
        and custom.model_id == builtin.model_id
        and custom.model_hub == builtin.model_hub
        and custom.model_revision == builtin.model_revision
        and custom.model_family == builtin.model_family == "controlnet"
        and getattr(custom, "model_uri", None) is None
        and getattr(builtin, "model_uri", None) is None
        and (custom.cache_config or {}) == (builtin.cache_config or {})
    )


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
