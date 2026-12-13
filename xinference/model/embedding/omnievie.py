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

"""Request handling shared by the two official OmniEVIE encoders."""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

import torch
from urllib3.exceptions import HTTPError

from ...core.exceptions import InvalidModelRequestError
from ..llm.media import load_media_bytes
from .multimodal import (
    EmbeddingInput,
    load_embedding_image,
    normalize_embedding_messages,
)

MODEL_NAME = "OmniEVIE-4B"
DIMENSIONS = (64, 128, 256, 512, 1024, 2048)


def validate_dimensions(dimensions: Optional[int]) -> None:
    if dimensions is not None and (
        type(dimensions) is not int or dimensions not in DIMENSIONS
    ):
        raise InvalidModelRequestError(
            f"{MODEL_NAME} dimensions must be one of {DIMENSIONS}."
        )


@dataclass(frozen=True)
class Options:
    query: bool
    compressed: bool
    dimensions: int
    target: str
    prompt: Optional[str]


def options(
    launch: Dict[str, Any], request: Dict[str, Any], *, native: bool
) -> Options:
    default_mode = "compressed" if native else "full"
    mode = request.get("mode", launch.get("mode", default_mode))
    if mode != "full" and not (native and mode == "compressed"):
        raise InvalidModelRequestError(
            f"Unsupported {MODEL_NAME} mode. Use full or select Transformers for compressed."
        )
    role = request.get("input_type", "document")
    if role not in ("query", "document"):
        raise InvalidModelRequestError("input_type must be query or document.")
    target = request.get("target_modality", "image")
    if target not in ("text", "image", "video"):
        raise InvalidModelRequestError("target_modality must be text, image or video.")
    prompt = request.get("prompt")
    if prompt is not None and (role != "query" or not isinstance(prompt, str)):
        raise InvalidModelRequestError("prompt must be a query instruction string.")
    if request.get("prompt_name") is not None:
        if (
            request["prompt_name"] != "query_video"
            or prompt is not None
            or role != "query"
        ):
            raise InvalidModelRequestError(
                "Use prompt or prompt_name=query_video for queries."
            )
        target = "video"
    if request.get("return_sparse"):
        raise InvalidModelRequestError(
            f"{MODEL_NAME} does not support sparse embeddings."
        )
    size = request.get("batch_size", 1)
    if type(size) is not int or size < 1:
        raise InvalidModelRequestError("batch_size must be a positive integer.")
    dim = request.get("dimensions")
    truncate = request.get("truncate_dim")
    validate_dimensions(dim)
    validate_dimensions(truncate)
    if dim is not None and truncate is not None and dim != truncate:
        raise InvalidModelRequestError("dimensions and truncate_dim must agree.")
    dim = dim or truncate
    if dim is None and mode == launch.get("mode", default_mode):
        dim = launch.get("dimensions")
        validate_dimensions(dim)
    if mode == "compressed" and dim not in (None, 64):
        raise InvalidModelRequestError(
            "OmniEVIE QueryGate and ThreeStageIndex require dimensions=64."
        )
    if not native and ("protocol" in request or "max_chars" in request):
        raise InvalidModelRequestError(
            "protocol and max_chars require the Transformers engine."
        )
    return Options(
        role == "query",
        mode == "compressed",
        dim or (64 if mode == "compressed" else 2048),
        target,
        prompt,
    )


def _parse(sample: Any, query: bool) -> Dict[str, Any]:
    error = "OmniEVIE expects one user input with text, one image or one video. Only queries can combine media and text."
    if isinstance(sample, dict):
        modalities = {
            "text",
            "image",
            "image_url",
            "video",
            "video_url",
            "audio",
            "audio_url",
            "input_audio",
        }
        if "messages" in sample:
            turns = sample["messages"]
            if (
                set(sample) != {"messages"}
                or not isinstance(turns, list)
                or len(turns) != 1
                or not isinstance(turns[0], dict)
            ):
                raise ValueError(error)
            sample = turns[0]
        if "content" in sample or "role" in sample:
            if modalities.intersection(sample):
                raise ValueError(error)
            raw = sample.get("content")
        else:
            # A list under video is a single pre-sampled clip.
            raw = [
                {"type": sample.get("type", k), k: v}
                for k, v in sample.items()
                if k != "type"
            ]
            sample = {"content": raw}
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    raise ValueError(error)
                fields = modalities.intersection(item)
                if len(fields) != 1 or (
                    "type" in item and item["type"] != next(iter(fields))
                ):
                    raise ValueError(error)
    messages = normalize_embedding_messages(
        sample, model_name=MODEL_NAME, strict_content_type=True
    )
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError(error)
    content = messages[0]["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    parts: Dict[str, Any] = {}
    for item in content:
        key = item["type"]
        if key in parts:
            raise ValueError(error)
        value = item[key]
        sources = value if key == "video" and isinstance(value, list) else [value]
        if not sources or not all(isinstance(v, str) and v.strip() for v in sources):
            raise ValueError(f"Expected a non-empty {key} input.")
        parts[key] = value
    if (
        not parts
        or ("image" in parts and "video" in parts)
        or (not query and len(parts) > 1)
    ):
        raise ValueError(error)
    return parts


def prepare_batch_inputs(sentences: List[Any], config: Options) -> List[Any]:
    if not sentences:
        raise InvalidModelRequestError("At least one embedding sample is required.")
    # Expose nested user text to EmbeddingModel's truncate_prompt_tokens.
    # Keep OpenAI token arrays intact until the base class has decoded them.
    try:
        return [
            _parse(s, config.query) if isinstance(s, dict) else s for s in sentences
        ]
    except ValueError as exc:
        raise InvalidModelRequestError(str(exc)) from exc


def samples(sentences: EmbeddingInput, query: bool) -> Iterator[Dict[str, Any]]:
    from PIL import Image

    batch = sentences if isinstance(sentences, list) else [sentences]
    if not batch:
        raise InvalidModelRequestError("At least one embedding sample is required.")
    for sample in batch:
        try:
            parts = _parse(sample, query)
            if "image" in parts:
                parts["image"] = load_embedding_image(parts["image"])
            if "video" in parts:
                source = parts["video"]
                parts["video"] = (
                    [load_embedding_image(x) for x in source]
                    if isinstance(source, list)
                    else load_media_bytes(source)
                )
        except (ValueError, OSError, HTTPError, Image.DecompressionBombError) as exc:
            raise InvalidModelRequestError(
                f"Invalid {MODEL_NAME} input: {exc}"
            ) from exc
        yield parts


def check_vectors(vectors: torch.Tensor, dimensions: int) -> torch.Tensor:
    vectors = vectors.float().cpu()
    if vectors.ndim != 2 or not vectors.shape[0] or vectors.shape[1] != dimensions:
        raise RuntimeError(f"Unexpected {MODEL_NAME} embedding shape: {vectors.shape}.")
    norms = vectors.norm(dim=-1)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise RuntimeError(f"{MODEL_NAME} returned invalid embeddings.")
    # Preserve official BF16 rounding, including the norms used by QueryGate.
    return vectors
