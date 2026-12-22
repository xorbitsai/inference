import os
from typing import TYPE_CHECKING

from ..cache_manager import CacheManager

if TYPE_CHECKING:
    from .core import EmbeddingModelFamilyV2


class EmbeddingCacheManager(CacheManager):
    @staticmethod
    def get_cache_dir_for_spec(model_name: str, spec) -> str:
        """Compute a cache path without initializing or creating directories."""
        from ...constants import XINFERENCE_CACHE_DIR

        return os.path.join(
            XINFERENCE_CACHE_DIR,
            "v2",
            f"{model_name}-{spec.model_format}-{spec.quantization}",
        )

    def __init__(self, model_family: "EmbeddingModelFamilyV2"):
        from ..llm.cache_manager import LLMCacheManager

        super().__init__(model_family)
        # Composition design mode for avoiding duplicate code
        spec = self._model_family.model_specs[0]
        self.cache_helper = LLMCacheManager(
            model_family,
            multimodal_projector=getattr(spec, "multimodal_projector", None),
        )
        self._cache_dir = self.get_cache_dir_for_spec(
            self._model_family.model_name, spec
        )
        self.cache_helper._cache_dir = self._cache_dir

    def get_cache_status(self) -> bool:
        return self.cache_helper.get_cache_status()

    def cache(self) -> str:
        spec = self._model_family.model_specs[0]
        if spec.model_uri is not None:
            return self.cache_helper.cache_uri()
        if getattr(spec, "auxiliary_files", None):
            return self.cache_helper.cache()
        if spec.model_hub == "huggingface":
            return self.cache_helper.cache_from_huggingface()
        if spec.model_hub == "modelscope":
            return self.cache_helper.cache_from_modelscope()
        raise ValueError(f"Unknown model hub: {spec.model_hub}")

    def cache_sentence_transformers_config(self) -> None:
        spec = self._model_family.model_specs[0]
        name = self._model_family.model_name
        if (
            name not in {"Qwen3-VL-Embedding-2B", "Qwen3-VL-Embedding-8B"}
            or spec.model_id != f"Qwen/{name}"
            or spec.model_uri is not None
        ):
            return
        from ..utils import ModelArtifactSource, symlink_local_file

        # Legacy snapshots have the same weights. Fill in the official ST
        # configuration only when the ST engine needs it.
        cache_dir = self.get_cache_dir()
        missing = [
            filename
            for filename in (
                "1_Pooling/config.json",
                "config_sentence_transformers.json",
                "sentence_bert_config.json",
                "modules.json",
            )
            if not os.path.isfile(os.path.join(cache_dir, filename))
        ]
        if not missing:
            return

        source = ModelArtifactSource(
            "modelscope" if spec.model_hub == "modelscope" else "huggingface"
        )
        snapshot = source.snapshot_download(
            spec.model_id, revision=spec.model_revision, allow_patterns=missing
        )
        for filename in missing:
            if not os.path.isfile(os.path.join(snapshot, filename)):
                raise FileNotFoundError(
                    f"{spec.model_id} snapshot is missing {filename}."
                )
        for filename in missing:
            if not os.path.isfile(os.path.join(cache_dir, filename)):
                symlink_local_file(
                    os.path.join(snapshot, filename), cache_dir, filename
                )
