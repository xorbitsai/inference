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
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, cast

from ..cache_manager import CacheManager

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

GGUF_MODEL = "Confucius4-R2T2-GGUF"
PROCESSOR_REPO = "netease-youdao/Confucius4-R2T2"
_PROCESSOR_FILES = (
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
_PROJECTORS = {
    precision: f"mmproj-Confucius4-R2T2-{precision}.gguf"
    for precision in ("f16", "Q8_0")
}


def _present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _projector_name(value: str) -> str:
    for precision, name in _PROJECTORS.items():
        if value == name or str(value).lower() == precision.lower():
            return name
    raise ValueError(f"Unsupported multimodal_projector {value!r}; use f16 or Q8_0.")


def local_processor(
    model_path: Optional[str], processor_path: Optional[str]
) -> Optional[str]:
    if processor_path is not None or model_path is None:
        return processor_path
    root = Path(model_path)
    if root.is_file():
        root = root.parent
    return str(root) if all(_present(root / f) for f in _PROCESSOR_FILES) else None


class R2T2GGUFCacheManager(CacheManager):
    """Keep the selected GGUF pair and small processor files in one cache."""

    _model_family: "AudioModelFamilyV2"

    @property
    def model_filename(self) -> str:
        # Older downloaded catalogs stored just the scalar quantization.
        return getattr(
            self._model_family,
            "model_file_name",
            f"Confucius4-R2T2-{self._model_family.quantization}.gguf",
        )

    def get_cache_status(self) -> bool:
        root = Path(self.get_cache_dir())
        return (
            _present(root / self.model_filename)
            and any(_present(root / name) for name in _PROJECTORS.values())
            and all(_present(root / name) for name in _PROCESSOR_FILES)
        )

    def _cache_files(self, repo_id: str, filenames: tuple[str, ...]) -> None:
        from ..utils import ModelArtifactSource, symlink_local_file

        root = Path(self.get_cache_dir())
        missing = [name for name in filenames if not _present(root / name)]
        if not missing:
            return
        source = ModelArtifactSource(
            cast(Literal["huggingface", "modelscope"], self._model_family.model_hub)
        )
        snapshot = Path(
            source.snapshot_download(
                repo_id,
                revision=self._model_family.model_revision,
                allow_patterns=missing,
            )
        )
        # The Hub snapshot can contain other quants or even the full safetensors.
        for name in missing:
            if not _present(snapshot / name):
                raise FileNotFoundError(f"Missing {name} in {repo_id}")
            symlink_local_file(str(snapshot / name), str(root), name)

    def cache(
        self,
        model_path: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        from filelock import FileLock

        if options is None:
            options = {}
        model = self.model_filename
        if options.get("model_gguf_name", model) != model:
            raise ValueError(f"The selected quantization requires {model}")
        projector = _projector_name(
            options.pop("multimodal_projector", options.get("mmproj_gguf_name", "f16"))
        )
        if _projector_name(options.get("mmproj_gguf_name", projector)) != projector:
            raise ValueError("Conflicting multimodal_projector and mmproj_gguf_name")

        root = Path(self.get_cache_dir())
        gguf_dir = root
        if model_path is not None:
            gguf_dir = Path(model_path)
            if gguf_dir.is_file():
                if gguf_dir.name != model:
                    raise ValueError(f"The selected quantization requires {model}")
                gguf_dir = gguf_dir.parent
            for name in (model, projector):
                if not _present(gguf_dir / name):
                    raise FileNotFoundError(gguf_dir / name)

        processor = local_processor(model_path, options.get("processor_path"))
        if processor is not None and not Path(processor).is_dir():
            raise ValueError(f"processor_path must be a local directory: {processor}")
        if model_path is None or processor is None:
            root.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(f"{root}.lock", preserve_lock_file=True):
                if model_path is None:
                    self._cache_files(self._model_family.model_id, (model, projector))
                if processor is None:
                    self._cache_files(PROCESSOR_REPO, _PROCESSOR_FILES)
                    processor = str(root)

        # Never rely on LlamaNative's first sorted *.gguf match. The directory
        # can contain both projectors after a launch with another precision.
        options.update(
            model_gguf_name=model,
            mmproj_gguf_name=projector,
            processor_path=processor,
        )
        return str(gguf_dir)
