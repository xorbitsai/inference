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

from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_utils import SizeDict
from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
    Qwen3VLVideoProcessor,
    smart_resize,
)
from transformers.video_utils import VideoMetadata

MAX_FRAME_PIXELS = 786_432
DEFAULT_TOTAL_PIXELS = 10 * MAX_FRAME_PIXELS


class Qwen3VLEmbeddingVideoProcessor(Qwen3VLVideoProcessor):
    def frame_size(
        self, frame_count: int, height: int, width: int, max_pixels: int
    ) -> Tuple[int, int]:
        max_pixels = min(max_pixels, MAX_FRAME_PIXELS * frame_count)
        return smart_resize(
            num_frames=frame_count,
            height=height,
            width=width,
            factor=self.patch_size * self.merge_size,
            temporal_factor=self.temporal_patch_size,
            min_pixels=min(self.size["shortest_edge"], max_pixels),
            max_pixels=max_pixels,
        )

    def sample_frames(
        self,
        metadata: VideoMetadata,
        fps: Optional[float] = None,
        min_frames: Optional[int] = None,
        max_frames: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if max_frames is None:
            max_frames = self.max_frames
        if type(max_frames) is not int or max_frames < 1:
            raise ValueError("`max_frames` must be a positive integer.")
        source_frames = metadata.total_num_frames
        if not source_frames:
            raise ValueError("The video file does not contain any frames.")
        temporal_patch_size = self.temporal_patch_size
        requested = source_frames * (fps or self.fps) / (metadata.fps or 24)
        minimum = self.min_frames if min_frames is None else min_frames
        sample_count = int(min(max(requested, minimum), max_frames, source_frames))
        # Follow Qwen's frame-count alignment. A short clip still needs one patch.
        aligned_count = sample_count - sample_count % temporal_patch_size
        indices = (
            np.linspace(0, source_frames - 1, aligned_count or 1).round().astype(int)
        )
        return np.pad(indices, (0, -len(indices) % temporal_patch_size), mode="edge")

    def fetch_videos(
        self,
        video_url_or_urls: Union[str, List[Any]],
        sample_indices_fn: Optional[Callable[..., np.ndarray]] = None,
    ) -> Any:
        fetched = super().fetch_videos(
            video_url_or_urls, sample_indices_fn=sample_indices_fn
        )
        if isinstance(video_url_or_urls, list):
            # The parent calls this method again for each individual file.
            return fetched

        video, metadata = fetched
        video = self._prepare_input_videos([video])[0]
        frame_count, _, height, width = video.shape
        resized_height, resized_width = self.frame_size(
            frame_count, height, width, self.size["longest_edge"]
        )
        if (height, width) != (resized_height, resized_width):
            video = TorchvisionBackend.resize(
                self,
                video,
                size=SizeDict(height=resized_height, width=resized_width),
                resample=self.resample,
            )
        return video, metadata
