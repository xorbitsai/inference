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

from typing import Any, Dict, Iterator, List, Tuple, Union, cast


def _normalize_content_item(
    item: Dict[str, Any], model_name: str, strict_content_type: bool
) -> Dict[str, Any]:
    item = dict(item)
    content_type = item.get("type")
    if strict_content_type and "type" in item and not isinstance(content_type, str):
        raise ValueError(f"{model_name} content type must be a string.")
    if content_type in {"audio", "audio_url", "input_audio"} or any(
        key in item for key in ("audio", "audio_url", "input_audio")
    ):
        raise ValueError(f"{model_name} does not support audio input.")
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
        item["video"] = value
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
    message: Dict[str, Any], model_name: str, strict_content_type: bool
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
                cast(Dict[str, Any], item), model_name, strict_content_type
            )
            for item in content
        ],
    }


def normalize_embedding_messages(
    sample: Union[str, Dict[str, Any]],
    *,
    model_name: str,
    strict_content_type: bool = False,
) -> List[Dict[str, Any]]:
    """Parse text, image, and video fields into ordered chat messages.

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
                cast(Dict[str, Any], msg), model_name, strict_content_type
            )
            for msg in messages
        ]
    if "role" in sample or "content" in sample:
        return [_normalize_message(sample, model_name, strict_content_type)]

    content: List[Dict[str, Any]] = []
    for key, value in sample.items():
        if key in {"audio", "audio_url", "input_audio"}:
            raise ValueError(f"{model_name} does not support audio input.")
        if key not in {"text", "image", "image_url", "video", "video_url"}:
            continue
        values = value if key != "text" and isinstance(value, list) else [value]
        for one_value in values:
            content.append(
                _normalize_content_item(
                    {"type": key, key: one_value}, model_name, strict_content_type
                )
            )
    if not content:
        raise ValueError(
            f"{model_name} input must contain text, image, video, content, or messages."
        )
    return [{"role": "user", "content": content}]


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
