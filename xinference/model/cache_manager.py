import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import CacheableModelSpec


logger = logging.getLogger(__name__)


class CacheManager:
    is_initialized: bool = False

    @staticmethod
    def get_cache_dir_for_family(model_family: "CacheableModelSpec") -> str:
        """Compute a cache path without initializing or creating directories."""
        from ..constants import XINFERENCE_CACHE_DIR

        cache_name = (
            getattr(model_family, "cache_name", None) or model_family.model_name
        )
        return os.path.join(XINFERENCE_CACHE_DIR, "v2", cache_name.replace(".", "_"))

    def __init__(self, model_family: "CacheableModelSpec"):
        from ..constants import XINFERENCE_CACHE_DIR, XINFERENCE_MODEL_DIR

        self._model_family = model_family
        self._v2_cache_dir_prefix = os.path.join(XINFERENCE_CACHE_DIR, "v2")
        self._v2_custom_dir_prefix = os.path.join(XINFERENCE_MODEL_DIR, "v2")
        if not CacheManager.is_initialized:
            os.makedirs(self._v2_cache_dir_prefix, exist_ok=True)
            os.makedirs(self._v2_custom_dir_prefix, exist_ok=True)
            CacheManager.is_initialized = True
        self._cache_dir = self.get_cache_dir_for_family(model_family)

    def get_cache_dir(self):
        return self._cache_dir

    def get_cache_status(self):
        cache_dir = self.get_cache_dir()
        return os.path.exists(cache_dir)

    def _cache_from_uri(self, model_spec: "CacheableModelSpec") -> str:
        from .utils import link_model_uri, resolve_model_uri

        cache_dir = self.get_cache_dir()
        if os.path.exists(cache_dir):
            logger.info("cache %s exists", cache_dir)
            return cache_dir

        assert model_spec.model_uri is not None
        src_root = resolve_model_uri(model_spec.model_uri, model_spec.model_name)
        if os.path.islink(cache_dir):
            # ``os.path.exists`` follows the link, so a dangling symlink (its
            # target was moved or removed) gets here while still occupying
            # ``cache_dir``; drop it so it can be recreated.
            logger.info("Removing stale cache symlink %s", cache_dir)
            os.unlink(cache_dir)
        return link_model_uri(src_root, cache_dir)

    def _link_snapshot(
        self, download_dir: str, cache_dir: str, ignore_patterns=None
    ) -> None:
        from .utils import create_symlink

        create_symlink(download_dir, cache_dir, ignore_patterns=ignore_patterns)

    def _cache(self, *, use_shared_hf_snapshot: bool = False) -> str:
        from .utils import IS_NEW_HUGGINGFACE_HUB, retry_snapshot_download

        if (
            hasattr(self._model_family, "model_uri")
            and getattr(self._model_family, "model_uri", None) is not None
        ):
            logger.info(f"Model caching from URI: {self._model_family.model_uri}")
            return self._cache_from_uri(model_spec=self._model_family)

        cache_dir = self.get_cache_dir()
        if self.get_cache_status():
            return cache_dir

        from_modelscope: bool = self._model_family.model_hub == "modelscope"
        link_snapshot = (
            from_modelscope or IS_NEW_HUGGINGFACE_HUB or use_shared_hf_snapshot
        )
        cache_config = (
            self._model_family.cache_config.copy()
            if self._model_family.cache_config
            else {}
        )
        if from_modelscope:
            from modelscope.hub.snapshot_download import (
                snapshot_download as ms_download,
            )

            if "ignore_file_pattern" not in cache_config:
                cache_config["ignore_file_pattern"] = [".gitkeep"]
            elif isinstance(cache_config["ignore_file_pattern"], list):
                cache_config["ignore_file_pattern"].append(".gitkeep")

            download_dir = retry_snapshot_download(
                ms_download,
                self._model_family.model_name,
                None,
                self._model_family.model_id,
                revision=self._model_family.model_revision,
                **cache_config,
            )
        else:
            from huggingface_hub import snapshot_download as hf_download

            use_symlinks = cache_config
            if not link_snapshot:
                use_symlinks = {
                    **cache_config,
                    "local_dir_use_symlinks": True,
                    "local_dir": cache_dir,
                }
            download_dir = retry_snapshot_download(
                hf_download,
                self._model_family.model_name,
                None,
                self._model_family.model_id,
                revision=self._model_family.model_revision,
                **use_symlinks,
            )
        ignore_patterns = cache_config.get("ignore_patterns") if cache_config else None
        if link_snapshot:
            self._link_snapshot(
                download_dir, cache_dir, ignore_patterns=ignore_patterns
            )
        return cache_dir

    def cache(self) -> str:
        return self._cache()

    def register_custom_model(self, model_type: str):
        persist_path = os.path.join(
            self._v2_custom_dir_prefix,
            model_type,
            f"{self._model_family.model_name}.json",
        )
        os.makedirs(os.path.dirname(persist_path), exist_ok=True)
        with open(persist_path, mode="w") as fd:
            fd.write(self._model_family.json())

    def unregister_custom_model(self, model_type: str, *, remove_cache: bool = True):
        """Remove the persisted custom model definition.

        The remove_cache keyword is accepted for compatibility. Only the worker
        removes cache links after verifying ownership.
        """
        # A definition saved before v2 existed is kept when it is migrated. The
        # next start would migrate it again.
        v1_custom_dir_prefix = os.path.dirname(self._v2_custom_dir_prefix)
        for prefix in (self._v2_custom_dir_prefix, v1_custom_dir_prefix):
            persist_path = os.path.join(
                prefix, model_type, f"{self._model_family.model_name}.json"
            )
            if os.path.exists(persist_path):
                os.remove(persist_path)
