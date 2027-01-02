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

import codecs
import json
import logging
import os
import tempfile
import threading
import unicodedata
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Set, Tuple, Type

if TYPE_CHECKING:
    from .core import CacheableModelSpec

logger = logging.getLogger(__name__)


def flatten_builtin_families(builtin_models: Dict[str, Any]) -> List[Any]:
    """Families of a ``{model_name: family or [families]}`` built-in table."""
    families: List[Any] = []
    for value in list(builtin_models.values()):
        families.extend(value if isinstance(value, list) else [value])
    return families


def _volume_aliases_unicode(path: str) -> bool:
    """Check whether the cache parent aliases canonical Unicode spellings."""
    parent = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(parent, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".xinference-\u00e9-", dir=parent
        ) as probe:
            alternate = unicodedata.normalize("NFD", os.path.basename(probe))
            try:
                alias_stat = os.lstat(os.path.join(parent, alternate))
            except FileNotFoundError:
                return False
            return os.path.samestat(os.lstat(probe), alias_stat)
    except OSError as exc:
        logger.debug("Cannot probe Unicode aliases in %s: %s", parent, exc)
        return True


# Model types whose caches live side by side in ``XINFERENCE_CACHE_DIR/v2``.
CACHE_SHARING_MODEL_TYPES = ("llm", "embedding", "rerank", "image", "audio", "decision")
# A cache check reads other registries while registration holds this lock.
# Engine matching can also read custom models on the same thread.
_CACHE_REGISTRY_LOCK = threading.RLock()


class ModelRegistry:
    model_type = "unknown"

    def __init__(self) -> None:
        self.lock = (
            _CACHE_REGISTRY_LOCK
            if self.model_type in CACHE_SHARING_MODEL_TYPES
            else threading.Lock()
        )
        self.models: List["CacheableModelSpec"] = []
        self.builtin_models: List[str] = []

    def find_model(self, model_name: str):
        model_spec = None
        for f in self.models:
            if f.model_name == model_name:
                model_spec = f
                break
        return model_spec

    def get_custom_models(self):
        with self.lock:
            return self.models.copy()

    def restore_custom_models(self, models):
        with self.lock:
            self.models[:] = models

    def check_model_uri(self, model_spec: "CacheableModelSpec"):
        from .utils import is_valid_model_uri

        model_uri = model_spec.model_uri
        if model_uri and not is_valid_model_uri(model_uri):
            raise ValueError(f"Invalid model URI {model_uri}.")

    def get_builtin_model_families(self) -> List[Any]:
        """Built-in families with reserved cache directories."""
        return []

    def get_cache_dirs(self, model_spec: Any) -> Set[str]:
        """Cache directories of a model, computed without creating them."""
        return set()

    def _get_shared_cache_dirs(self, model_spec: Any) -> Set[str]:
        """Cache directories that may be shared by multiple registrations."""
        return set()

    def _get_matching_shared_cache_keys(
        self, model_spec: Any, builtin_family: Any, key: Callable[[str], str]
    ) -> Set[str]:
        """Cache keys this registration can share with this built-in family."""
        return set()

    def _iter_cache_owners(self) -> Iterator[Tuple[str, Any, Set[str], bool]]:
        from .cache_manager import CacheManager
        from .three_d.core import BUILTIN_THREE_D_MODELS
        from .video.cache_manager import VideoCacheManager
        from .video.core import BUILTIN_VIDEO_MODELS
        from .world.core import BUILTIN_WORLD_MODELS

        for model_type in CACHE_SHARING_MODEL_TYPES:
            registry = (
                self
                if model_type == self.model_type
                else RegistryManager.get_registry(model_type)
            )
            for is_builtin, families in (
                (True, registry.get_builtin_model_families()),
                (False, registry.get_custom_models()),
            ):
                for family in families:
                    paths = registry.get_cache_dirs(family)
                    yield model_type, family, paths, is_builtin

        for model_type, catalog, cache_manager in (
            ("video", BUILTIN_VIDEO_MODELS, VideoCacheManager),
            ("world", BUILTIN_WORLD_MODELS, CacheManager),
            ("3d", BUILTIN_THREE_D_MODELS, CacheManager),
        ):
            for family in flatten_builtin_families(catalog):
                yield (
                    model_type,
                    family,
                    {cache_manager.get_cache_dir_for_family(family)},
                    True,
                )

    def check_cache_identity(self, model_spec: Any) -> None:
        """Raise ValueError if the model would use another model's reserved cache."""
        from .llm.custom import _volume_ignores_case

        # Cache directory names replace "." with "_" (and may use a
        # ``cache_name``), so distinct model names can map to one directory.
        wanted = self.get_cache_dirs(model_spec)
        shared_dirs = self._get_shared_cache_dirs(model_spec)
        if not wanted and not shared_dirs:
            return
        # Keep case-only variants apart only when the cache parent supplies
        # evidence that its entries are case-sensitive.
        sample = min(wanted or shared_dirs)
        ignores_case = _volume_ignores_case(sample)
        aliases_unicode = _volume_aliases_unicode(sample)

        def key(path: str) -> str:
            path = os.path.normpath(path)
            if ignores_case:
                path = path.casefold()
            return unicodedata.normalize("NFC", path) if aliases_unicode else path

        wanted_keys = {key(path) for path in wanted}
        builtin_keys = wanted_keys | {key(path) for path in shared_dirs}
        for model_type, family, paths, is_builtin in self._iter_cache_owners():
            keys = builtin_keys if is_builtin else wanted_keys
            shared = {path for path in paths if key(path) in keys}
            if shared and shared_dirs and is_builtin and model_type == self.model_type:
                matching = self._get_matching_shared_cache_keys(model_spec, family, key)
                shared = {
                    path
                    for path in shared
                    if key(path) in wanted_keys or key(path) not in matching
                }
            if shared:
                existing = (
                    "existing model"
                    if model_type == self.model_type
                    else f"existing {model_type} model"
                )
                raise ValueError(
                    f"Model name conflicts with {existing} {family.model_name}: "
                    f"{model_spec.model_name} would use the same cache directory, "
                    f"{os.path.basename(min(shared))}."
                )

    def add_ud_model(self, model_spec):
        self.models.append(model_spec)

    def register(self, model_spec: "CacheableModelSpec", persist: bool):
        from .cache_manager import CacheManager
        from .utils import is_valid_model_name

        if not is_valid_model_name(model_spec.model_name):
            raise ValueError(f"Invalid model name {model_spec.model_name}.")

        self.check_model_uri(model_spec)

        with self.lock:
            # A catalog update replaces the built-in families at runtime, so
            # the names captured when this registry was created can be stale.
            builtin_names = set(self.builtin_models)
            builtin_names.update(
                family.model_name for family in self.get_builtin_model_families()
            )
            for model_name in [
                *builtin_names,
                *(spec.model_name for spec in self.models),
            ]:
                if model_spec.model_name == model_name:
                    raise ValueError(
                        f"Model name conflicts with existing model {model_spec.model_name}"
                    )

            self.check_cache_identity(model_spec)
            self.add_ud_model(model_spec)

            if persist:
                cache_manager = CacheManager(model_spec)
                cache_manager.register_custom_model(self.model_type)

    def remove_ud_model(self, model_spec):
        self.models.remove(model_spec)

    def remove_ud_model_files(self, model_spec):
        from .cache_manager import CacheManager

        cache_manager = CacheManager(model_spec)
        cache_manager.unregister_custom_model(self.model_type)

    def unregister(
        self, model_name: str, raise_error: bool = True, remove_file: bool = True
    ):
        with self.lock:
            model_spec = self.find_model(model_name)
            if model_spec:
                self.remove_ud_model(model_spec)
                if remove_file:
                    self.remove_ud_model_files(model_spec)
            else:
                if raise_error:
                    raise ValueError(f"Model {model_name} not found")
                else:
                    logger.warning(
                        f"Custom {self.model_type} model {model_name} not found"
                    )


class RegistryManager:
    _instances: Dict[str, ModelRegistry] = {}

    @classmethod
    def get_registry(cls, model_type: str) -> ModelRegistry:
        if model_type not in cls._instances:
            if model_type == "rerank":
                from .rerank.custom import RerankModelRegistry

                cls._instances[model_type] = RerankModelRegistry()
            elif model_type == "image":
                from .image.custom import ImageModelRegistry

                cls._instances[model_type] = ImageModelRegistry()
            elif model_type == "audio":
                from .audio.custom import AudioModelRegistry

                cls._instances[model_type] = AudioModelRegistry()
            elif model_type == "llm":
                from .llm.custom import LLMModelRegistry

                cls._instances[model_type] = LLMModelRegistry()
            elif model_type == "decision":
                from .decision.custom import registry

                cls._instances[model_type] = registry
            elif model_type == "flexible":
                from .flexible.custom import FlexibleModelRegistry

                cls._instances[model_type] = FlexibleModelRegistry()
            elif model_type == "embedding":
                from .embedding.custom import EmbeddingModelRegistry

                cls._instances[model_type] = EmbeddingModelRegistry()
            else:
                raise ValueError(f"Unknown model type: {model_type}")
        return cls._instances[model_type]


def add_model_specs(model_json: Dict[str, Any]) -> None:
    """Convert an embedding or rerank model that was saved without model_specs.

    Embedding models have had them since 1.8, rerank models since 1.9.
    """
    if "model_specs" in model_json:
        return
    spec = {"model_format": "pytorch", "quantization": "none"}
    for field in ("model_hub", "model_id", "model_revision", "model_uri"):
        if field in model_json:
            spec[field] = model_json.pop(field)
    model_json["model_specs"] = [spec]


def migrate_from_v1_to_v2(model_type: str, model_spec_cls: Type):
    from ..constants import XINFERENCE_MODEL_DIR

    v1_user_defined_model_dir = os.path.join(XINFERENCE_MODEL_DIR, model_type)
    v2_user_defined_model_dir = os.path.join(XINFERENCE_MODEL_DIR, "v2", model_type)
    if os.path.isdir(v1_user_defined_model_dir):
        for f in os.listdir(v1_user_defined_model_dir):
            if os.path.exists(os.path.join(v2_user_defined_model_dir, f)):
                # skip if v2 has already
                continue

            try:
                with codecs.open(
                    os.path.join(v1_user_defined_model_dir, f), encoding="utf-8"
                ) as fd:
                    v1_model_json = json.load(fd)

                    v1_model_json["version"] = 2
                    if model_type in ("embedding", "rerank"):
                        add_model_specs(v1_model_json)
                    if "model_specs" in v1_model_json:
                        # v2 holds one quantization per spec
                        specs = []
                        for spec in v1_model_json["model_specs"]:
                            if "quantizations" not in spec:
                                specs.append(spec)
                                continue
                            # an empty list still fails validation below
                            for quantization in spec.pop("quantizations") or [None]:
                                specs.append({**spec, "quantization": quantization})
                        v1_model_json["model_specs"] = specs

                    user_defined_model_family = model_spec_cls(**v1_model_json)
                    registry = RegistryManager.get_registry(model_type)
                    # register custom model file to v2
                    registry.register(user_defined_model_family, persist=True)
                    # unregister since it will be registered by v2
                    registry.unregister(
                        user_defined_model_family.model_name, remove_file=False
                    )
            except Exception as e:
                warnings.warn(
                    f"Fail to migrate {v1_user_defined_model_dir}/{f}, error: {e}"
                )
