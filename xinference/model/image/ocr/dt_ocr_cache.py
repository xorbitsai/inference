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


import json
import logging
import os
from pathlib import Path
from typing import Optional

from ...cache_manager import CacheManager
from ...core import CacheableModelSpec

logger = logging.getLogger(__name__)

# The released checkpoint is a single BF16 safetensors file. Check sizes
# without reading gigabytes on every registry query.
RECOGNITION_FILES = {
    "model.safetensors": 1706030528,
    "tokenizer.json": 19989325,
    "config.json": None,
    "generation_config.json": None,
    "processor_config.json": None,
    "tokenizer_config.json": None,
    "chat_template.jinja": None,
}
LAYOUT_FILES = {
    "inference.pdiparams": 135557882,
    "inference.json": 1277796,
    "inference.yml": 1482,
}


def complete(path: str, files: dict) -> bool:
    try:
        for name, expected in files.items():
            file = Path(path, name)
            if not file.is_file():
                return False
            size = file.stat().st_size
            if not size or (expected is not None and size != expected):
                return False
            if expected is None and name.endswith(".json"):
                if not isinstance(json.loads(file.read_text(encoding="utf-8")), dict):
                    return False
    except (OSError, ValueError):
        return False
    return True


class _LayoutCache(CacheManager):
    def get_cache_status(self) -> bool:
        return complete(self.get_cache_dir(), LAYOUT_FILES)

    def _link_snapshot(self, download_dir: str, cache_dir: str) -> None:
        from ...utils import symlink_local_file

        if not complete(download_dir, LAYOUT_FILES):
            raise ValueError("Incomplete PP-DocLayoutV4 snapshot")
        for name in LAYOUT_FILES:
            symlink_local_file(os.path.join(download_dir, name), cache_dir, name)


def layout_path(path: Optional[str]) -> str:
    """Resolve only on the first document request, sharing one cache across hubs."""
    from filelock import FileLock

    path = path or os.environ.get("DTOCR_LAYOUT_MODEL")
    if path:
        if not complete(path, LAYOUT_FILES):
            raise ValueError(f"Incomplete PP-DocLayoutV4 model in {path}")
        return path

    def source(hub: str, revision: str, pattern: str) -> _LayoutCache:
        return _LayoutCache(
            CacheableModelSpec(
                model_name="PP-DocLayoutV4",
                model_id="PaddlePaddle/PP-DocLayoutV4",
                model_revision=revision,
                model_hub=hub,
                cache_config={pattern: list(LAYOUT_FILES)},
            )
        )

    cache = source("modelscope", "master", "allow_file_pattern")
    directory = cache.get_cache_dir()
    if cache.get_cache_status():
        return directory
    # Keep fallback under the same lock, so another worker sees the completed
    # snapshot even if the preferred hub is missing one of the three files.
    with FileLock(directory + ".lock"):
        if cache.get_cache_status():
            return directory
        try:
            cache.cache()
            if cache.get_cache_status():
                return directory
        except Exception:
            logger.warning(
                "PP-DocLayoutV4 unavailable on ModelScope, trying Hugging Face",
                exc_info=True,
            )
        fallback = source("huggingface", "main", "allow_patterns")
        fallback.cache()
        if not fallback.get_cache_status():
            raise ValueError("Incomplete PP-DocLayoutV4 snapshot from Hugging Face")
        return directory
