import hashlib
import json
import logging
import os
from typing import Any, Dict, Optional

from ..cache_manager import CacheManager

logger = logging.getLogger(__name__)


def _is_builtin_canny(model_family: Any) -> bool:
    from .core import ImageModelFamilyV2

    return (
        type(model_family) is ImageModelFamilyV2
        and model_family.model_family == "controlnet"
        and model_family.model_name == "canny"
    )


class ImageCacheManager(CacheManager):
    def __init__(self, model_family):
        from .sensenova_u1 import get_sensenova_checkpoint_files

        self._checkpoint_files = get_sensenova_checkpoint_files(model_family)
        if self._checkpoint_files:
            cache_config = dict(model_family.cache_config or {})
            pattern_key = (
                "allow_file_pattern"
                if model_family.model_hub == "modelscope"
                else "allow_patterns"
            )
            cache_config[pattern_key] = self._checkpoint_files
            model_family = model_family.copy(update={"cache_config": cache_config})
        super().__init__(model_family)

    @staticmethod
    def get_cache_dir_for_family(model_family) -> str:
        cache_dir = CacheManager.get_cache_dir_for_family(model_family)
        if _is_builtin_canny(model_family):
            # The old v2/canny may contain either checkpoint. Use checkpoint
            # identity and a separator that is invalid in custom model names.
            checkpoint = json.dumps(
                (
                    model_family.model_hub,
                    model_family.model_id,
                    model_family.model_revision,
                )
            )
            cache_dir = f"{cache_dir}+{hashlib.sha256(checkpoint.encode()).hexdigest()}"
        model_format = getattr(model_family, "model_format", None)
        quantization = getattr(model_family, "quantization", None)
        suffix_parts = []
        if model_format:
            suffix_parts.append(model_format)
        if quantization:
            suffix_parts.append(quantization)
        if suffix_parts:
            suffix = "-".join(suffix_parts)
            return f"{cache_dir}-{suffix}"
        return cache_dir

    def get_cache_status(self):
        if self._model_family.model_name == "DT-OCR-1.0":
            from .ocr.dt_ocr_cache import RECOGNITION_FILES, complete

            return complete(self.get_cache_dir(), RECOGNITION_FILES)
        if self._checkpoint_files:
            return all(
                os.path.isfile(os.path.join(self.get_cache_dir(), filename))
                for filename in self._checkpoint_files
            )
        family = self._model_family
        if getattr(family, "model_format", None) == "ggufv2" and getattr(
            family, "ocr_prompt_file", None
        ):
            return all(
                os.path.isfile(os.path.join(self.get_cache_dir(), filename))
                for filename in self._ocr_gguf_filenames()
            )
        return super().get_cache_status()

    def cache_for_controlnet_launch(self) -> str:
        if _is_builtin_canny(self._model_family) and not self.get_cache_status():
            legacy_dir = CacheManager.get_cache_dir_for_family(self._model_family)
            if os.path.isdir(legacy_dir):
                logger.warning(
                    "Ignoring legacy ControlNet cache %s shared by SD 1.5 and SDXL. "
                    'To use a compatible checkpoint, set controlnet to {"canny": '
                    '"/path/to/checkpoint"} at launch.',
                    legacy_dir,
                )
        return self.cache()

    def cache(self) -> str:
        from .minimax_h3 import parse_native_cache_version

        cache_name = getattr(self._model_family, "cache_name", None)
        # Both native engines link the same hub snapshot, including on older
        # Hugging Face Hub releases whose default path uses a local directory.
        directory = self._cache(
            use_shared_hf_snapshot=bool(
                cache_name and parse_native_cache_version(cache_name)
            )
        )
        # Older hub clients download directly into the destination.
        if (
            self._model_family.model_name == "DT-OCR-1.0"
            and not self.get_cache_status()
        ):
            raise ValueError(f"Incomplete DT-OCR-1.0 checkpoint in {directory}")
        return directory

    def _link_snapshot(
        self, download_dir: str, cache_dir: str, ignore_patterns=None
    ) -> None:
        from ..utils import create_symlink, symlink_local_file
        from .minimax_h3 import MINIMAX_H3_IMAGE_NAME

        if self._model_family.model_name == "DT-OCR-1.0":
            from .ocr.dt_ocr_cache import RECOGNITION_FILES, complete

            if not complete(download_dir, RECOGNITION_FILES):
                raise ValueError(f"Incomplete DT-OCR-1.0 snapshot in {download_dir}")
        if not self._checkpoint_files:
            if self._model_family.model_name == MINIMAX_H3_IMAGE_NAME:
                patterns = (self._model_family.cache_config or {}).get("allow_patterns")
                create_symlink(download_dir, cache_dir, allow_patterns=patterns)
            else:
                super()._link_snapshot(
                    download_dir, cache_dir, ignore_patterns=ignore_patterns
                )
            return

        # Hub download filters do not remove files already in a shared snapshot.
        for filename in self._checkpoint_files:
            source = os.path.join(download_dir, filename)
            if not os.path.isfile(source):
                raise FileNotFoundError(f"Missing required checkpoint file: {source}")
            symlink_local_file(source, cache_dir, filename)

    def _ocr_gguf_filenames(self) -> tuple[str, ...]:
        family = self._model_family
        quantization = getattr(family, "quantization", None)
        template = getattr(family, "model_file_name_template", None)
        projector = getattr(family, "multimodal_projector", None)
        if not quantization or not template or not projector:
            raise ValueError(
                "OCR GGUF requires a quantization and multimodal projector"
            )
        filenames = (template.format(quantization=quantization), projector)
        prompt = getattr(family, "ocr_prompt_file", None)
        return (*filenames, prompt) if prompt else filenames

    def cache_ocr_gguf(self) -> str:
        """Download one OCR GGUF quantization and its companion files."""
        from ..utils import IS_NEW_HUGGINGFACE_HUB, retry_download, symlink_local_file

        family = self._model_family
        filenames = self._ocr_gguf_filenames()
        cache_dir = self.get_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        for filename in filenames:
            local_path = os.path.join(cache_dir, filename)
            if os.path.isfile(local_path):
                continue
            if family.model_hub == "huggingface":
                from huggingface_hub import hf_hub_download

                download_kwargs: Dict[str, Any] = {"revision": family.model_revision}
                if not IS_NEW_HUGGINGFACE_HUB:
                    download_kwargs.update(
                        {"local_dir": cache_dir, "local_dir_use_symlinks": True}
                    )
                downloaded = retry_download(
                    hf_hub_download,
                    family.model_name,
                    None,
                    family.model_id,
                    filename=filename,
                    **download_kwargs,
                )
                if IS_NEW_HUGGINGFACE_HUB:
                    symlink_local_file(downloaded, cache_dir, filename)
            elif family.model_hub == "modelscope":
                from modelscope.hub.file_download import model_file_download

                downloaded = retry_download(
                    model_file_download,
                    family.model_name,
                    None,
                    family.model_id,
                    filename,
                    revision=family.model_revision,
                )
                symlink_local_file(downloaded, cache_dir, filename)
            else:
                raise ValueError(f"Unsupported model hub: {family.model_hub}")
        return os.path.join(cache_dir, filenames[0])

    def check_gguf(self, quantization: str) -> str:
        """Return the GGUF file name for a supported quantization, else raise."""
        from .core import ImageModelFamilyV2

        assert isinstance(self._model_family, ImageModelFamilyV2)
        filename_template = self._model_family.gguf_model_file_name_template
        if not filename_template:
            raise NotImplementedError(
                f"{self._model_family.model_name} does not support GGUF quantization"
            )
        available = self._model_family.gguf_quantizations or []
        matched = quantization if quantization in available else None
        if matched is None and isinstance(quantization, str):
            for q in available:
                if q.lower() == quantization.lower():
                    matched = q
                    break
        if matched is None:
            raise ValueError(
                f"Cannot support quantization {quantization}, "
                f"available quantizations: {self._model_family.gguf_quantizations}"
            )
        return filename_template.format(quantization=matched)

    def cache_gguf(self, quantization: Optional[str] = None):
        from ..utils import IS_NEW_HUGGINGFACE_HUB, retry_download, symlink_local_file
        from .core import ImageModelFamilyV2

        if not quantization:
            return None

        assert isinstance(self._model_family, ImageModelFamilyV2)
        cache_dir = self.get_cache_dir()

        filename = self.check_gguf(quantization)
        full_path = os.path.join(cache_dir, filename)

        if self._model_family.model_hub == "huggingface":
            import huggingface_hub

            use_symlinks = {}
            if not IS_NEW_HUGGINGFACE_HUB:
                use_symlinks = {"local_dir_use_symlinks": True, "local_dir": cache_dir}
            download_file_path = retry_download(
                huggingface_hub.hf_hub_download,
                self._model_family.model_name,
                None,
                self._model_family.gguf_model_id,
                filename=filename,
                **use_symlinks,
            )
            if IS_NEW_HUGGINGFACE_HUB:
                symlink_local_file(download_file_path, cache_dir, filename)
        elif self._model_family.model_hub == "modelscope":
            from modelscope.hub.file_download import model_file_download

            download_file_path = retry_download(
                model_file_download,
                self._model_family.model_name,
                None,
                self._model_family.gguf_model_id,
                filename,
                revision=self._model_family.model_revision,
            )
            symlink_local_file(download_file_path, cache_dir, filename)
        else:
            raise NotImplementedError

        return full_path

    def check_lightning(self, lightning_version: str) -> str:
        """Return the lightning file name for a supported version, else raise.

        Nothing is downloaded, so callers can reject a bad version before
        caching anything.
        """
        from .core import ImageModelFamilyV2

        assert isinstance(self._model_family, ImageModelFamilyV2)
        filename_template = self._model_family.lightning_model_file_name_template
        if not filename_template:
            raise NotImplementedError(
                f"{self._model_family.model_name} does not support lightning"
            )
        if lightning_version not in (self._model_family.lightning_versions or []):
            raise ValueError(
                f"Cannot support lightning version {lightning_version}, "
                f"available lightning version: {self._model_family.lightning_versions}"
            )
        return filename_template.format(lightning_version=lightning_version)

    def cache_lightning(self, lightning_version: Optional[str] = None):
        from ..utils import IS_NEW_HUGGINGFACE_HUB, retry_download, symlink_local_file
        from .core import ImageModelFamilyV2

        if not lightning_version:
            return None

        assert isinstance(self._model_family, ImageModelFamilyV2)
        cache_dir = self.get_cache_dir()

        filename = self.check_lightning(lightning_version)
        full_path = os.path.join(cache_dir, filename)

        if self._model_family.model_hub == "huggingface":
            import huggingface_hub

            use_symlinks = {}
            if not IS_NEW_HUGGINGFACE_HUB:
                use_symlinks = {"local_dir_use_symlinks": True, "local_dir": cache_dir}
            download_file_path = retry_download(
                huggingface_hub.hf_hub_download,
                self._model_family.model_name,
                None,
                self._model_family.lightning_model_id,
                filename=filename,
                **use_symlinks,
            )
            if IS_NEW_HUGGINGFACE_HUB:
                symlink_local_file(download_file_path, cache_dir, filename)
        elif self._model_family.model_hub == "modelscope":
            from modelscope.hub.file_download import model_file_download

            download_file_path = retry_download(
                model_file_download,
                self._model_family.model_name,
                None,
                self._model_family.lightning_model_id,
                filename,
                revision=self._model_family.model_revision,
            )
            symlink_local_file(download_file_path, cache_dir, filename)
        else:
            raise NotImplementedError

        return full_path
