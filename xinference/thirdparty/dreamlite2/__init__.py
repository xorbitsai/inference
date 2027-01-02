# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone DreamLite2 Base and Mobile inference package."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _prefer_installed_diffusers() -> None:
    """Exclude an explicitly configured incompatible Diffusers checkout."""

    configured_root = os.environ.get("DREAMLITE_STALE_DIFFUSERS_ROOT")
    if not configured_root:
        return
    stale_root = Path(configured_root).expanduser().resolve()

    def is_stale_entry(entry: str) -> bool:
        if not entry:
            return False
        try:
            Path(entry).resolve().relative_to(stale_root)
        except (OSError, ValueError):
            return False
        return True

    sys.path[:] = [entry for entry in sys.path if not is_stale_entry(entry)]
    loaded = sys.modules.get("diffusers")
    loaded_path = getattr(loaded, "__file__", "") if loaded else ""
    if loaded_path and str(loaded_path).startswith(str(stale_root)):
        raise RuntimeError(
            "The configured incompatible Diffusers module was imported before "
            "DreamLite2. Start a fresh Python process or remove "
            f"{stale_root} from PYTHONPATH."
        )


_prefer_installed_diffusers()

from .pipelines import DreamLite2MobilePipeline, DreamLite2Pipeline


__version__ = "1.0.0"

__all__ = ["DreamLite2Pipeline", "DreamLite2MobilePipeline", "__version__"]
