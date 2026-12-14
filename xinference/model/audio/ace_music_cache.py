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
from typing import TYPE_CHECKING, Literal, Optional, cast

from ..cache_manager import CacheManager

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

FAMILY = "ace_music_v1_flash"

# Each LM has its own tokenizer and loop weights. The DiT tokenizer is separate.
_LM_FILES = (
    "config.json",
    "model.safetensors",
    "loop/config.json",
    "loop/weights.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
)
_AUDIO_FILES = (
    "dit/config.json",
    "dit/weights.safetensors",
    "dit/tokenizer/merges.txt",
    "dit/tokenizer/vocab.json",
    "dit/tokenizer/tokenizer.json",
    "dit/tokenizer/tokenizer_config.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
)
_DRAFTER_FILES = ("drafter/config.json", "drafter/model.safetensors")


def lm_directory(quantization: Optional[str]) -> str:
    precision = (quantization or "bf16").lower()
    if precision in {"bf16", "none"}:
        return "lm"
    if precision in {"int4", "int8", "fp8", "mxfp8"}:
        return f"lm-{precision}"
    raise ValueError(f"Unsupported ACE-Music quantization: {quantization}")


def _complete(path: Path) -> bool:
    try:
        if not path.is_file() or not path.stat().st_size:
            return False
        if path.suffix == ".safetensors":
            # Detect interrupted transfers and Git LFS pointers without loading
            # any tensors or requiring safetensors in the supervisor.
            from ..llm.weights_metadata import read_safetensors_size

            with path.open("rb") as stream:
                size, _ = read_safetensors_size(stream)
                return stream.tell() + size == path.stat().st_size
        return True
    except (OSError, ValueError):
        return False


class AceMusicCacheManager(CacheManager):
    """One cache per LM precision, linking shared files from the hub snapshot."""

    _model_family: "AudioModelFamilyV2"

    def _files(self, use_drafter: bool) -> tuple[str, ...]:
        lm = lm_directory(self._model_family.quantization)
        files = tuple(f"{lm}/{name}" for name in _LM_FILES) + _AUDIO_FILES
        return files + _DRAFTER_FILES if use_drafter else files

    def get_cache_status(self) -> bool:
        root = Path(self.get_cache_dir())
        return all(_complete(root / name) for name in self._files(False))

    def _repair(self, name: str) -> Path:
        # A snapshot downloader may trust an existing blob even when truncated.
        # Ask the owning hub to replace only this file, never unlink a shared blob.
        from ..utils import retry_download

        family = self._model_family
        if family.model_hub == "modelscope":
            from modelscope_hub import HubApi

            path = retry_download(
                HubApi().download_file,
                family.model_name,
                None,
                family.model_id,
                "model",
                name,
                revision=family.model_revision,
                force=True,
            )
        else:
            from huggingface_hub import hf_hub_download

            path = retry_download(
                hf_hub_download,
                family.model_name,
                None,
                family.model_id,
                name,
                revision=family.model_revision,
                force_download=True,
            )
        return Path(path)

    def cache(
        self, model_path: Optional[str] = None, *, use_drafter: bool = False
    ) -> str:
        from filelock import FileLock

        from ..utils import ModelArtifactSource, symlink_local_file

        family = self._model_family
        if use_drafter and (family.engine or "").lower() != "vllm":
            raise ValueError("ACE-Music use_drafter requires vLLM.")
        files = self._files(use_drafter)
        if model_path is None and getattr(family, "model_uri", None):
            model_path = self._cache_from_uri(family)
        if model_path is not None:
            root = Path(model_path)
            for name in files:
                if not _complete(root / name):
                    raise FileNotFoundError(f"Missing or incomplete {root / name}")
            return str(root)

        root = Path(self.get_cache_dir())
        root.parent.mkdir(parents=True, exist_ok=True)
        # Serialize downloads for all precisions sharing this hub snapshot.
        with FileLock(
            root.parent / f"{family.model_name}.lock", preserve_lock_file=True
        ):
            missing = [name for name in files if not _complete(root / name)]
            if missing:
                source = ModelArtifactSource(
                    cast(Literal["huggingface", "modelscope"], family.model_hub)
                )
                snapshot = Path(
                    source.snapshot_download(
                        family.model_id,
                        revision=family.model_revision,
                        allow_patterns=missing,
                    )
                )
                # A previously used snapshot can contain several unrelated LMs.
                for name in missing:
                    path = snapshot / name
                    if not _complete(path):
                        if path.is_file() or path.is_symlink():
                            path = self._repair(name)
                        if not _complete(path):
                            raise FileNotFoundError(f"Missing or incomplete {path}")
                    symlink_local_file(str(path), str(root), name)
        return str(root)
