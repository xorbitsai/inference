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
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Union

from ...core.exceptions import InvalidModelRequestError
from ..llm.media import decode_data_uri, local_path, materialize_messages_media
from .multimodal import EmbeddingInput, normalize_embedding_messages

_ROLES = {"user": "human", "assistant": "gpt", "system": "system"}
_SUFFIXES = {"image": ".jpg", "audio": ".wav", "video": ".mp4"}


def is_wemm_omni_model(model_name: str) -> bool:
    return model_name.startswith("WeMM-Embedding-Omni-")


def _normalize_sample(
    sample: Union[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if isinstance(sample, dict) and not {"messages", "role", "content"} & sample.keys():
        # A flat video list is one video made of frames.
        sample = {
            key: (
                {"url": value}
                if key in ("video", "video_url") and isinstance(value, list)
                else value
            )
            for key, value in sample.items()
        }
    return normalize_embedding_messages(
        sample,
        model_name="WeMM-Embedding-Omni",
        allow_audio=True,
        strict_content_type=True,
    )


def _local_media(value: str, kind: str, workspace: str) -> str:
    if value.lower().startswith("data:"):
        with NamedTemporaryFile(
            dir=workspace, suffix=_SUFFIXES[kind], delete=False
        ) as f:
            f.write(decode_data_uri(value))
        return f.name
    return str(Path(local_path(value)).absolute())


def _prepare_sample(
    sample: Union[str, Dict[str, Any]], workspace: str
) -> Dict[str, Any]:
    messages = _normalize_sample(sample)
    default_audio = (
        sample.get("use_audio_in_video", False) if isinstance(sample, dict) else False
    )
    if not isinstance(default_audio, bool):
        raise ValueError("use_audio_in_video must be a boolean.")

    media = []
    conversations = []
    for message in messages:
        role = _ROLES.get(message["role"])
        if role is None:
            raise ValueError(
                "WeMM-Embedding-Omni requires a user, assistant, or system role."
            )
        content = message["content"]
        if isinstance(content, str):
            conversations.append({"from": role, "value": content})
            continue
        parts = []
        for item in content:
            kind = item["type"]
            if kind == "text":
                parts.append(item["text"])
                continue

            value = item[kind]
            media_kind = kind
            if kind == "video":
                use_audio = item.get("use_audio_in_video", default_audio)
                if not isinstance(use_audio, bool):
                    raise ValueError("use_audio_in_video must be a boolean.")
                if isinstance(value, list):
                    if use_audio:
                        raise ValueError(
                            "Video with audio requires the original video file."
                        )
                    if not value or not all(isinstance(frame, str) for frame in value):
                        raise ValueError(
                            "Video frames must be a non-empty list of image URLs or paths."
                        )
                    media.append(
                        {
                            "type": "video",
                            "image": value.copy(),
                            **{
                                key: item[key]
                                for key in ("sample_fps", "frame_timestamps")
                                if key in item
                            },
                        }
                    )
                    parts.append("<video>")
                    continue
                if use_audio:
                    media_kind = "video_audio"

            if not isinstance(value, str):
                raise ValueError(f"{kind} input requires a URL or path.")
            media.append({"type": media_kind, kind: value})
            parts.append(f"<{media_kind}>")
        conversations.append({"from": role, "value": "".join(parts)})

    # Send only normalized source fields through the shared, bounded media
    # materializer. The official processors receive only local paths.
    materialize_messages_media([{"content": media}], workspace)
    for item in media:
        kind = item["type"]
        if kind == "video" and "image" in item:
            item["frames"] = [
                _local_media(frame, "image", workspace) for frame in item.pop("image")
            ]
        else:
            source_kind = "video" if kind == "video_audio" else kind
            item["path"] = _local_media(item.pop(source_kind), source_kind, workspace)
    return {"conversations": conversations, "media": media}


def normalize_wemm_omni_inputs(
    inputs: EmbeddingInput, workspace: str
) -> List[Dict[str, Any]]:
    """Prepare ordered official conversations and stage all media locally."""
    samples = inputs if isinstance(inputs, list) else [inputs]
    try:
        return [_prepare_sample(sample, workspace) for sample in samples]
    except (TypeError, ValueError, OSError) as exc:
        raise InvalidModelRequestError(str(exc)) from exc
