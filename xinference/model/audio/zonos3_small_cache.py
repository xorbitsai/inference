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

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, List, Literal, Optional, Tuple, cast

from ..cache_manager import CacheManager

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

FAMILY = "zonos3_small"
MODEL_NAME = "ZONOS3-Small"

ZAC_MODEL_ID = "Zyphra/ZAC-1"
ZAC_SUBDIR = "zac-1"
ZAC_FILES: Tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)

TRANSFORMERS_BASE_FILES: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "wave_encoder.safetensors",
)
TRANSFORMERS_ALLOW_PATTERNS: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "wave_encoder.safetensors",
)

NATIVE_SHARED_FILES: Tuple[str, ...] = (
    "zonos3/config.json",
    "zonos3/tokenizer.json",
    "zonos3/manifest.json",
    "zonos3/lm_dense.safetensors",
    "zonos3/refcomp.safetensors",
    "zonos3/wave_encoder.safetensors",
    "zonos3/codec_decoder.safetensors",
    "zonos3/codec_encoder.safetensors",
    "zonos3/teacher.safetensors",
)
NATIVE_EXPERT_FILES = {
    "q8": "zonos3/lm_experts_q8.safetensors",
    "nvfp4": "zonos3/lm_experts_nvfp4.safetensors",
    "bf16": "zonos3/lm_experts_bf16.safetensors",
}

SGLANG_MODEL_FILES: Tuple[str, ...] = (
    "lm/zonos3/model.safetensors",
    "lm/zonos3/params.json",
    "lm/zonos3/refcomp_dequantizer.pt",
    "lm/zonos3/wave_encoder.safetensors",
    "lm/zonos3/tokenizer/superbpe_35000_40960.json",
    "autoencoder/generator.pt",
    "autoencoder/heads/full_mr/step_0050000.pt",
    "autoencoder/teacher/config.json",
    "autoencoder/teacher/model.safetensors",
    "registries/codec_registry.json",
    "registries/silence_frame_opus_dual_3n_600k_sched600k_r4096_step600000.json",
)

GGML_SHARED_FILES: Tuple[str, ...] = (
    "gguf/refcomp.gguf",
    "gguf/wave-encoder.gguf",
    "gguf/zac.gguf",
)
GGML_BACKBONE_FILES = {
    "q4_0": "gguf/backbone-q4_0.gguf",
    "q8_0": "gguf/backbone-q8_0.gguf",
}

DEFAULT_QUANTIZATION_BY_ENGINE = {
    "pytorch": "q8",
    "ggml": "q4_0",
}


def default_quantization_for_engine(engine: Optional[str]) -> Optional[str]:
    if not engine:
        return None
    return DEFAULT_QUANTIZATION_BY_ENGINE.get(engine.lower())


def native_precision(quantization: Optional[str]) -> str:
    precision = (quantization or "q8").lower()
    if precision == "none":
        precision = "q8"
    if precision not in NATIVE_EXPERT_FILES:
        raise ValueError(
            f"Unsupported ZONOS3-Small PyTorch (zonos3-serve) quantization: {quantization!r}; "
            f"expected one of {sorted(NATIVE_EXPERT_FILES)}."
        )
    return precision


def ggml_quantization(quantization: Optional[str]) -> str:
    quant = (quantization or "q4_0").lower()
    if quant == "none":
        quant = "q4_0"
    if quant not in GGML_BACKBONE_FILES:
        raise ValueError(
            f"Unsupported ZONOS3-Small GGML quantization: {quantization!r}; "
            f"expected one of {sorted(GGML_BACKBONE_FILES)}."
        )
    return quant


def zac_revision_for_hub(hub: str) -> str:
    return "master" if hub == "modelscope" else "main"


def _complete(path: Path) -> bool:
    try:
        if not path.is_file() or not path.stat().st_size:
            return False
        if path.suffix == ".safetensors":
            from ..llm.weights_metadata import read_safetensors_size

            with path.open("rb") as stream:
                size, _ = read_safetensors_size(stream)
                return stream.tell() + size == path.stat().st_size
        return True
    except (OSError, ValueError):
        return False


def _transformers_shard_files(root: Path) -> Optional[List[str]]:
    index_path = root / "model.safetensors.index.json"
    if not _complete(index_path):
        return None
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return None
        shards = sorted(set(weight_map.values()))
        if any(
            not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".safetensors")
            for name in shards
        ):
            return None
        return shards
    except (OSError, ValueError):
        return None


class Zonos3SmallCacheManager(CacheManager):
    """Engine- and precision-scoped cache manager for ZONOS3-Small.

    Each engine variant downloads only the files it needs from the shared
    ``Zyphra/ZONOS3-Small`` repository. For the ``transformers`` engine, the
    companion ``Zyphra/ZAC-1`` audio codec is also cached from the same hub so
    ModelScope deployments never fall back to Hugging Face.
    """

    _model_family: "AudioModelFamilyV2"

    def _engine_key(self) -> str:
        return (self._model_family.engine or "transformers").lower()

    def _static_files(self) -> Tuple[str, ...]:
        engine = self._engine_key()
        if engine == "pytorch":
            precision = native_precision(self._model_family.quantization)
            return NATIVE_SHARED_FILES + (NATIVE_EXPERT_FILES[precision],)
        if engine == "sglang-omni":
            return SGLANG_MODEL_FILES
        if engine == "ggml":
            quant = ggml_quantization(self._model_family.quantization)
            return GGML_SHARED_FILES + (GGML_BACKBONE_FILES[quant],)
        return TRANSFORMERS_BASE_FILES

    def _zac_ready(self, root: Path) -> bool:
        zac_dir = root / ZAC_SUBDIR
        return all(_complete(zac_dir / name) for name in ZAC_FILES)

    def get_cache_status(self) -> bool:
        root = Path(self.get_cache_dir())
        engine = self._engine_key()
        if engine == "transformers":
            if not all(_complete(root / name) for name in TRANSFORMERS_BASE_FILES):
                return False
            shards = _transformers_shard_files(root)
            if not shards or not all(_complete(root / name) for name in shards):
                return False
            return self._zac_ready(root)
        return all(_complete(root / name) for name in self._static_files())

    @classmethod
    def cache_zac_codec(
        cls,
        hub: str,
        *,
        target_dir: Optional[Path] = None,
        revision: Optional[str] = None,
    ) -> str:
        """Download and symlink the minimal Transformers ZAC-1 files from ``hub``."""
        from filelock import FileLock

        from ...constants import XINFERENCE_CACHE_DIR
        from ..utils import ModelArtifactSource, symlink_local_file

        resolved_hub = cast(Literal["huggingface", "modelscope"], hub)
        resolved_revision = revision or zac_revision_for_hub(resolved_hub)
        if target_dir is None:
            suffix = "-modelscope" if resolved_hub == "modelscope" else ""
            target_dir = Path(XINFERENCE_CACHE_DIR) / "v2" / f"ZONOS3-ZAC-1{suffix}"
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        lock_path = target_dir.parent / f"{target_dir.name}.lock"
        with FileLock(str(lock_path), preserve_lock_file=True):
            missing = [name for name in ZAC_FILES if not _complete(target_dir / name)]
            if missing:
                source = ModelArtifactSource(resolved_hub)
                snapshot = Path(
                    source.snapshot_download(
                        ZAC_MODEL_ID,
                        revision=resolved_revision,
                        allow_patterns=missing,
                    )
                )
                for name in missing:
                    path = snapshot / name
                    if not _complete(path):
                        raise FileNotFoundError(
                            f"Missing or incomplete {ZAC_MODEL_ID}/{name} at {path}"
                        )
                    symlink_local_file(str(path), str(target_dir), name)
        return str(target_dir)

    def _cache_transformers(self, root: Path) -> str:
        from ..utils import ModelArtifactSource, symlink_local_file

        family = self._model_family
        hub = cast(Literal["huggingface", "modelscope"], family.model_hub)
        shards = _transformers_shard_files(root)
        base_missing = [
            name for name in TRANSFORMERS_BASE_FILES if not _complete(root / name)
        ]
        shard_missing = (
            [name for name in shards if not _complete(root / name)]
            if shards is not None
            else None
        )
        if base_missing or shard_missing is None or shard_missing:
            allow_patterns = (
                list(TRANSFORMERS_ALLOW_PATTERNS)
                if shard_missing is None
                else base_missing + shard_missing
            )
            source = ModelArtifactSource(hub)
            snapshot = Path(
                source.snapshot_download(
                    family.model_id,
                    revision=family.model_revision,
                    allow_patterns=allow_patterns,
                )
            )
            for name in TRANSFORMERS_BASE_FILES:
                if not _complete(root / name):
                    path = snapshot / name
                    if not _complete(path):
                        raise FileNotFoundError(f"Missing or incomplete {path}")
                    symlink_local_file(str(path), str(root), name)
            shards = _transformers_shard_files(root)
            if not shards:
                raise FileNotFoundError(
                    f"Invalid or missing shard map in {root / 'model.safetensors.index.json'}"
                )
            for name in shards:
                if not _complete(root / name):
                    path = snapshot / name
                    if not _complete(path):
                        raise FileNotFoundError(f"Missing or incomplete {path}")
                    symlink_local_file(str(path), str(root), name)

        if not self._zac_ready(root):
            self.cache_zac_codec(
                hub,
                target_dir=root / ZAC_SUBDIR,
                revision=zac_revision_for_hub(hub),
            )
        return str(root)

    def cache(self, model_path: Optional[str] = None) -> str:
        from filelock import FileLock

        from ..utils import ModelArtifactSource, symlink_local_file

        family = self._model_family
        if model_path is None and getattr(family, "model_uri", None):
            model_path = self._cache_from_uri(family)
        if model_path is not None:
            return os.path.abspath(model_path)

        root = Path(self.get_cache_dir())
        root.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(root.parent / f"{root.name}.lock"), preserve_lock_file=True):
            if self._engine_key() == "transformers":
                return self._cache_transformers(root)
            files = self._static_files()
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
                for name in missing:
                    path = snapshot / name
                    if not _complete(path):
                        raise FileNotFoundError(f"Missing or incomplete {path}")
                    symlink_local_file(str(path), str(root), name)
        return str(root)
