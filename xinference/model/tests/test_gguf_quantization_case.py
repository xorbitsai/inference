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

# CI: linux

import os
from pathlib import Path
from typing import Any, Tuple, Union
from unittest.mock import Mock

import pytest

from .. import utils as model_utils
from ..image import BUILTIN_IMAGE_MODELS
from ..image.cache_manager import ImageCacheManager
from ..video import BUILTIN_VIDEO_MODELS
from ..video.cache_manager import VideoCacheManager


@pytest.fixture(params=["image", "video"])
def gguf_manager(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Tuple[Union[ImageCacheManager, VideoCacheManager], str]:
    manager: Union[ImageCacheManager, VideoCacheManager]
    if request.param == "image":
        image = next(
            s
            for s in BUILTIN_IMAGE_MODELS["Z-Image-Turbo"]
            if s.model_hub == "huggingface"
        )
        manager = ImageCacheManager(image)
        expected = "z-image-turbo-Q4_K_M.gguf"
    else:
        video = next(
            s
            for s in BUILTIN_VIDEO_MODELS["HunyuanVideo"]
            if s.model_hub == "huggingface"
        )
        manager = VideoCacheManager(video)
        expected = "hunyuan-video-t2v-720p-Q4_K_M.gguf"
    monkeypatch.setattr(manager, "get_cache_dir", lambda: str(tmp_path))
    return manager, expected


@pytest.mark.parametrize("quantization", ["Q4_K_M", "q4_k_m", "Q4_k_M"])
def test_gguf_quantization_cache_is_case_insensitive(
    gguf_manager: Tuple[Union[ImageCacheManager, VideoCacheManager], str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quantization: str,
) -> None:
    manager, expected = gguf_manager
    download = Mock(return_value=str(tmp_path / "downloaded"))
    link = Mock()
    monkeypatch.setattr(model_utils, "retry_download", download)
    monkeypatch.setattr(model_utils, "IS_NEW_HUGGINGFACE_HUB", True)
    monkeypatch.setattr(model_utils, "symlink_local_file", link)

    assert manager.check_gguf(quantization) == expected
    result: Any = manager.cache_gguf(quantization)

    assert result == os.path.join(str(tmp_path), expected)
    assert download.call_args.kwargs["filename"] == expected
    link.assert_called_once_with(str(tmp_path / "downloaded"), str(tmp_path), expected)


def test_gguf_quantization_cache_rejects_unknown_value(
    gguf_manager: Tuple[Union[ImageCacheManager, VideoCacheManager], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _ = gguf_manager
    download = Mock()
    monkeypatch.setattr(model_utils, "retry_download", download)
    with pytest.raises(ValueError, match="Cannot support quantization"):
        manager.cache_gguf("not-a-quantization")
    download.assert_not_called()
