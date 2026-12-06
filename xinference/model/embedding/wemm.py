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

import logging
from typing import Any, Dict, List, Tuple, Union, cast

from .multimodal import normalize_embedding_messages

WeMMInput = Union[str, Dict[str, Any], List[Union[str, Dict[str, Any]]]]
logger = logging.getLogger(__name__)


def is_wemm_model(model_name: str) -> bool:
    return model_name.startswith("WeMM-Embedding-")


def ensure_wemm_video_reader() -> None:
    """Install a PyAV fallback when qwen-vl-utils' torchvision reader is absent.

    torchvision 0.24+ removes ``io.read_video``. qwen-vl-utils 0.0.14 still
    falls back to that function when decord/torchcodec is unavailable or
    unusable. PyAV is already a required dependency of qwen-vl-utils.
    """
    from qwen_vl_utils import vision_process

    if getattr(vision_process, "_xinference_wemm_pyav_fallback", False):
        return
    if callable(getattr(vision_process.io, "read_video", None)):
        return

    def _read_video_pyav(
        item: Dict[str, Any],
    ) -> Tuple[Any, Dict[str, Any], float]:
        import base64
        import io
        from urllib.parse import unquote_to_bytes

        import av
        import numpy as np
        import torch

        source = item["video"]
        if not isinstance(source, str):
            raise TypeError("The PyAV video fallback requires a string source.")
        if source.startswith("file://"):
            source = source[7:]
        elif source.startswith("data:"):
            header, payload = source.split(",", 1)
            raw = (
                base64.b64decode(payload)
                if ";base64" in header
                else unquote_to_bytes(payload)
            )
            source = io.BytesIO(raw)  # type: ignore[assignment]

        start = float(item.get("video_start", 0.0) or 0.0)
        end_value = item.get("video_end")
        end = float(end_value) if end_value is not None else None
        decoded_frames = []
        with av.open(source) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or getattr(stream, "guessed_rate", None)
            video_fps = float(rate) if rate else 2.0
            for frame_index, frame in enumerate(container.decode(stream)):
                timestamp = (
                    float(frame.time)
                    if frame.time is not None
                    else frame_index / video_fps
                )
                if timestamp < start:
                    continue
                if end is not None and timestamp > end:
                    break
                decoded_frames.append(frame.to_ndarray(format="rgb24"))

        if not decoded_frames:
            raise ValueError("No video frames were decoded by the PyAV fallback.")
        total_frames = len(decoded_frames)
        nframes = vision_process.smart_nframes(
            item,
            total_frames=total_frames,
            video_fps=video_fps,
        )
        indices = torch.linspace(0, total_frames - 1, nframes).round().long()
        selected = np.stack([decoded_frames[index] for index in indices.tolist()])
        video = torch.from_numpy(selected).permute(0, 3, 1, 2)
        sample_fps = nframes / total_frames * video_fps
        metadata = {
            "fps": video_fps,
            "frames_indices": indices,
            "total_num_frames": total_frames,
            "video_backend": "pyav",
        }
        return video, metadata, sample_fps

    # qwen-vl-utils hard-codes "torchvision" as its final exception fallback,
    # so replace that unavailable slot rather than changing backend selection.
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = _read_video_pyav
    vision_process._xinference_wemm_pyav_fallback = True
    logger.info("Using PyAV as the WeMM-Embedding video reader fallback.")


def normalize_wemm_messages(
    sample: Union[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return normalize_embedding_messages(sample, model_name="WeMM-Embedding")


def normalize_wemm_inputs(inputs: WeMMInput) -> List[List[Dict[str, Any]]]:
    if isinstance(inputs, (str, dict)):
        samples: List[Union[str, Dict[str, Any]]] = [inputs]
    elif isinstance(inputs, list):
        samples = cast(List[Union[str, Dict[str, Any]]], inputs)
    else:
        raise ValueError("Unsupported input type for WeMM-Embedding.")
    return [normalize_wemm_messages(sample) for sample in samples]
