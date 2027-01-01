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

"""Launch-time configuration for diffusers image continuous batching."""

from __future__ import annotations

import dataclasses
import math
import threading
from typing import Any, Dict

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off", ""}

_ENABLE_KEY = "enable_image_batching"
_MAX_SEQS_KEY = "batching_max_size"
_MAX_IMAGES_KEY = "batching_max_images"
_MAX_PIXELS_KEY = "batching_max_pixels"
_DELAY_MS_KEY = "batching_delay_ms"
_FUSION_WINDOW_MS_KEY = "batching_fusion_window_ms"
_EMBED_CACHE_KEY = "batching_embedding_cache_size"
_COALESCE_TEXT_KEY = "batching_coalesce_text_encoder"
_TEXT_FUSION_WINDOW_MS_KEY = "batching_text_fusion_window_ms"
_VAE_OVERLAP_KEY = "batching_vae_decode_overlap"

# The scheduler and coalescer use Condition.wait(), whose limit is in seconds.
_MAX_WAIT_MS = threading.TIMEOUT_MAX * 1000.0


def _parse_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_VALUES:
            return True
        if lowered in _FALSE_VALUES:
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_float(name: str, value: Any, minimum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        parsed = float(value)
    except OverflowError:
        raise ValueError(f"{name} is out of range") from None
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number, got {parsed}")
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    if parsed > _MAX_WAIT_MS:
        raise ValueError(f"{name} must be <= {_MAX_WAIT_MS}, got {parsed}")
    return parsed


@dataclasses.dataclass(frozen=True)
class ImageBatchingConfig:
    """Validated batching configuration for the diffusers image engine."""

    enabled: bool = True
    max_num_seqs: int = 8
    max_num_images: int = 8
    max_num_pixels: int = 4 * 1024 * 1024
    delay_ms: float = 10.0
    fusion_window_ms: float = 5.0
    embedding_cache_size: int = 16
    coalesce_text_encoder: bool = True
    text_fusion_window_ms: float = 2.0
    vae_decode_overlap: bool = True

    @classmethod
    def from_launch_kwargs(cls, kwargs: Dict[str, Any]) -> "ImageBatchingConfig":
        enabled = _parse_bool(_ENABLE_KEY, kwargs.pop(_ENABLE_KEY, True))
        config = cls(
            enabled=enabled,
            max_num_seqs=_parse_int(_MAX_SEQS_KEY, kwargs.pop(_MAX_SEQS_KEY, 8), 1),
            max_num_images=_parse_int(
                _MAX_IMAGES_KEY, kwargs.pop(_MAX_IMAGES_KEY, 8), 1
            ),
            max_num_pixels=_parse_int(
                _MAX_PIXELS_KEY, kwargs.pop(_MAX_PIXELS_KEY, 4 * 1024 * 1024), 1
            ),
            delay_ms=_parse_float(_DELAY_MS_KEY, kwargs.pop(_DELAY_MS_KEY, 10.0), 0.0),
            fusion_window_ms=_parse_float(
                _FUSION_WINDOW_MS_KEY, kwargs.pop(_FUSION_WINDOW_MS_KEY, 5.0), 0.0
            ),
            embedding_cache_size=_parse_int(
                _EMBED_CACHE_KEY, kwargs.pop(_EMBED_CACHE_KEY, 16), 0
            ),
            coalesce_text_encoder=_parse_bool(
                _COALESCE_TEXT_KEY, kwargs.pop(_COALESCE_TEXT_KEY, True)
            ),
            text_fusion_window_ms=_parse_float(
                _TEXT_FUSION_WINDOW_MS_KEY,
                kwargs.pop(_TEXT_FUSION_WINDOW_MS_KEY, 2.0),
                0.0,
            ),
            vae_decode_overlap=_parse_bool(
                _VAE_OVERLAP_KEY, kwargs.pop(_VAE_OVERLAP_KEY, True)
            ),
        )
        return config

    @property
    def max_fused_rows(self) -> int:
        # A guided (CFG) request contributes two rows per image, and each
        # request is dispatched with at least one image, so this is the
        # coordinator's hard row cap.
        return max(self.max_num_images * 2, 2)

    def describe(self) -> str:
        return (
            "image batching enabled: "
            f"max_num_seqs={self.max_num_seqs}, "
            f"max_num_images={self.max_num_images}, "
            f"max_num_pixels={self.max_num_pixels}, "
            f"delay_ms={self.delay_ms}, fusion_window_ms={self.fusion_window_ms}, "
            f"embedding_cache_size={self.embedding_cache_size}, "
            f"coalesce_text_encoder={self.coalesce_text_encoder}, "
            f"text_fusion_window_ms={self.text_fusion_window_ms}, "
            f"vae_decode_overlap={self.vae_decode_overlap}"
        )

    def static_settings(self) -> Dict[str, Any]:
        return {
            "enable_image_batching": self.enabled,
            "batching_max_size": self.max_num_seqs,
            "batching_max_images": self.max_num_images,
            "batching_max_pixels": self.max_num_pixels,
            "batching_delay_ms": self.delay_ms,
            "batching_fusion_window_ms": self.fusion_window_ms,
            "batching_embedding_cache_size": self.embedding_cache_size,
            "batching_coalesce_text_encoder": self.coalesce_text_encoder,
            "batching_text_fusion_window_ms": self.text_fusion_window_ms,
            "batching_vae_decode_overlap": self.vae_decode_overlap,
        }
