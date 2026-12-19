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
from typing import Any, Callable, Dict, Iterator, List, Tuple, Union, cast

EmbeddingInput = Union[str, Dict[str, Any], List[Union[str, Dict[str, Any]]]]
_AUDIO_KEYS = ("audio", "audio_url", "input_audio")
_MEDIA_KEYS = ("image", "image_url", "video", "video_url", *_AUDIO_KEYS)
logger = logging.getLogger(__name__)


def load_embedding_image(source: str) -> Any:
    """Load an RGB image through the shared media policy, respecting EXIF rotation."""
    from io import BytesIO

    from PIL import Image, ImageOps

    from ..llm.media import load_media_bytes

    with Image.open(BytesIO(load_media_bytes(source))) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _normalize_content_item(
    item: Dict[str, Any],
    model_name: str,
    *,
    allow_audio: bool,
    strict_content_type: bool,
) -> Dict[str, Any]:
    item = dict(item)
    content_type = item.get("type")
    if strict_content_type and "type" in item and not isinstance(content_type, str):
        raise ValueError(f"{model_name} content type must be a string.")
    if content_type in _AUDIO_KEYS or any(key in item for key in _AUDIO_KEYS):
        if not allow_audio:
            raise ValueError(f"{model_name} does not support audio input.")
        value = item.pop("audio", None)
        if value is None:
            value = item.pop("audio_url", None)
        if value is None:
            value = item.pop("input_audio", None)
        if isinstance(value, dict):
            url, data, audio_format = (
                value.get("url"),
                value.get("data"),
                value.get("format"),
            )
            if isinstance(data, str) and data and isinstance(audio_format, str):
                if not audio_format.isascii() or not audio_format.isalnum():
                    raise ValueError(f"{model_name} input_audio format is invalid.")
                value = f"data:audio/{audio_format};base64,{data}"
            else:
                value = url
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{model_name} audio input cannot be empty.")
        item["type"] = "audio"
        item["audio"] = value
        return item
    if content_type in {"image", "image_url"} or "image" in item or "image_url" in item:
        value = item.pop("image", None)
        if value is None:
            value = item.pop("image_url", None)
        if isinstance(value, dict):
            value = value.get("url")
        if value is None:
            raise ValueError(f"{model_name} image input cannot be empty.")
        item["type"] = "image"
        item["image"] = value
        return item
    if content_type in {"video", "video_url"} or "video" in item or "video_url" in item:
        value = item.pop("video", None)
        if value is None:
            value = item.pop("video_url", None)
        if isinstance(value, dict):
            value = value.get("url")
        if value is None:
            raise ValueError(f"{model_name} video input cannot be empty.")
        item["type"] = "video"
        # Materialization replaces frame URLs in place. Keep the originals for retries.
        item["video"] = value.copy() if isinstance(value, list) else value
        return item
    if content_type == "text" or "text" in item:
        text = item.get("text", "")
        if not isinstance(text, str):
            raise ValueError(f"{model_name} text input must be a string.")
        item["type"] = "text"
        item["text"] = text
        return item
    raise ValueError(f"Unsupported {model_name} content item: {item!r}")


def _normalize_message(
    message: Dict[str, Any],
    model_name: str,
    *,
    allow_audio: bool,
    strict_content_type: bool,
) -> Dict[str, Any]:
    role = message.get("role", "user")
    content = message.get("content", "")
    if isinstance(content, str):
        return {"role": role, "content": content}
    if not isinstance(content, list):
        raise ValueError(f"{model_name} message content must be a string or list.")
    if not all(isinstance(item, dict) for item in content):
        raise ValueError(f"{model_name} message content items must be dictionaries.")
    return {
        "role": role,
        "content": [
            _normalize_content_item(
                cast(Dict[str, Any], item),
                model_name,
                allow_audio=allow_audio,
                strict_content_type=strict_content_type,
            )
            for item in content
        ],
    }


def normalize_embedding_messages(
    sample: Union[str, Dict[str, Any]],
    *,
    model_name: str,
    allow_audio: bool = False,
    strict_content_type: bool = False,
) -> List[Dict[str, Any]]:
    """Parse text, image, video, and optional audio into ordered chat messages.

    A flat dictionary represents one user turn. Role/content and messages
    dictionaries carry explicit turns. Adapters apply their model's input
    ordering and modality rules after parsing. With strict content types,
    an explicitly supplied content type must be a string.
    """
    if isinstance(sample, str):
        return [{"role": "user", "content": [{"type": "text", "text": sample}]}]
    if not isinstance(sample, dict):
        raise ValueError(f"Each {model_name} input must be a string or dictionary.")
    if "messages" in sample:
        messages = sample["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{model_name} `messages` must be a non-empty list.")
        if not all(isinstance(message, dict) for message in messages):
            raise ValueError(f"{model_name} `messages` items must be dictionaries.")
        return [
            _normalize_message(
                cast(Dict[str, Any], msg),
                model_name,
                allow_audio=allow_audio,
                strict_content_type=strict_content_type,
            )
            for msg in messages
        ]
    if "role" in sample or "content" in sample:
        return [
            _normalize_message(
                sample,
                model_name,
                allow_audio=allow_audio,
                strict_content_type=strict_content_type,
            )
        ]

    content: List[Dict[str, Any]] = []
    for key, value in sample.items():
        if key in _AUDIO_KEYS and not allow_audio:
            raise ValueError(f"{model_name} does not support audio input.")
        if key != "text" and key not in _MEDIA_KEYS:
            continue
        values = value if key != "text" and isinstance(value, list) else [value]
        for one_value in values:
            content.append(
                _normalize_content_item(
                    {"type": key, key: one_value},
                    model_name,
                    allow_audio=allow_audio,
                    strict_content_type=strict_content_type,
                )
            )
    if not content:
        modalities = (
            "text, image, video, audio" if allow_audio else "text, image, video"
        )
        raise ValueError(
            f"{model_name} input must contain {modalities}, content, or messages."
        )
    return [{"role": "user", "content": content}]


def normalize_embedding_inputs(
    inputs: EmbeddingInput, *, model_name: str, allow_audio: bool = False
) -> List[List[Dict[str, Any]]]:
    """Normalize a single embedding input or an ordered batch of inputs."""
    if isinstance(inputs, (str, dict)):
        samples: List[Union[str, Dict[str, Any]]] = [inputs]
    elif isinstance(inputs, list):
        samples = cast(List[Union[str, Dict[str, Any]]], inputs)
    else:
        raise ValueError(f"Unsupported input type for {model_name}.")
    return [
        normalize_embedding_messages(
            sample, model_name=model_name, allow_audio=allow_audio
        )
        for sample in samples
    ]


def truncate_embedding_message_text(
    sample: Dict[str, Any], truncate_text: Callable[[str], str]
) -> Dict[str, Any]:
    """Visit text in message order while leaving validation to the adapter."""

    def truncate_message(message: Any) -> Any:
        if not isinstance(message, dict):
            return message
        content = message.get("content")
        if isinstance(content, str):
            return {**message, "content": truncate_text(content)}
        if isinstance(content, list):
            items = [
                (
                    {**item, "text": truncate_text(item["text"])}
                    if isinstance(item, dict)
                    and isinstance(item.get("text"), str)
                    and item.get("type") not in _MEDIA_KEYS
                    and not any(key in item for key in _MEDIA_KEYS)
                    else item
                )
                for item in content
            ]
            return {**message, "content": items}
        return message

    if "messages" in sample:
        messages = sample["messages"]
        if isinstance(messages, list):
            return {**sample, "messages": [truncate_message(msg) for msg in messages]}
        return sample
    return truncate_message(sample)


def iter_message_media(
    messages: List[Dict[str, Any]],
) -> Iterator[Tuple[str, Any]]:
    """Yield image and video payloads in their original message order."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image":
                yield "image", item.get("image")
            elif item.get("type") == "video":
                yield "video", item.get("video")


def ensure_qwen_video_reader(vision_process: Any) -> None:
    """Install a PyAV fallback for Qwen vision readers on torchvision 0.24+.

    Qwen's vision utilities still fall back to torchvision when decord or
    torchcodec is unavailable or unusable. Both Qwen packages require PyAV.
    """
    # Preserve the marker inspected by the WeMM wrapper's callers.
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

    # Qwen hard-codes "torchvision" as its final exception fallback,
    # so replace that unavailable slot rather than changing backend selection.
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = _read_video_pyav
    vision_process._xinference_wemm_pyav_fallback = True
    logger.info("Using PyAV as the Qwen embedding video reader fallback.")
