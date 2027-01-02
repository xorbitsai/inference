import os
from typing import TYPE_CHECKING, Any, List

from ..cache_manager import CacheManager

if TYPE_CHECKING:
    from .core import RerankModelFamilyV2


class RerankCacheManager(CacheManager):
    @staticmethod
    def get_cache_dir_for_spec(model_name: str, spec) -> str:
        """Compute a cache path without initializing or creating directories."""
        from ...constants import XINFERENCE_CACHE_DIR

        return os.path.join(
            XINFERENCE_CACHE_DIR,
            "v2",
            f"{model_name}-{spec.model_format}-{spec.quantization}",
        )

    def __init__(self, model_family: "RerankModelFamilyV2"):
        from ..llm.cache_manager import LLMCacheManager

        super().__init__(model_family)
        # Composition design mode for avoiding duplicate code
        self.cache_helper = LLMCacheManager(model_family)

        spec = self._model_family.model_specs[0]
        self._cache_dir = self.get_cache_dir_for_spec(
            self._model_family.model_name, spec
        )
        self.cache_helper._cache_dir = self._cache_dir
        self.cache_helper._owner = self

    @staticmethod
    def get_user_defined_families() -> List[Any]:
        from .custom import get_user_defined_reranks

        return get_user_defined_reranks()

    def cache(self) -> str:
        return self.cache_helper.cache()
