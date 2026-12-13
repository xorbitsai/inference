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

"""Shared input handling for the two Mistral Multimodal Embed engines."""

import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from io import BytesIO
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from packaging.version import Version
from urllib3.exceptions import HTTPError

from ...core.exceptions import InvalidModelRequestError
from ..llm.media import load_media_bytes, media_workspace
from .core import _get_sentence_batch_ranges, _is_token_array
from .multimodal import EmbeddingInput, normalize_embedding_messages

MODEL_NAME = "Mistral-Multimodal-Embed-1B"
DIMENSIONS = 1024
VIDEO_FRAMES = 16
_MODALITIES = {"text", "image", "image_url", "video", "video_url"}
_INPUT_KEYS = _MODALITIES | {"messages", "content", "audio", "audio_url", "input_audio"}


def runtime_error() -> Optional[str]:
    # The checkpoint's image_transforms.py imports enum.StrEnum.
    if sys.version_info < (3, 11):
        return f"{MODEL_NAME} requires Python >= 3.11."
    try:
        if Version(version("transformers")) < Version("4.57.0"):
            return f"{MODEL_NAME} requires transformers>=4.57.0."
    except PackageNotFoundError:
        return f"{MODEL_NAME} requires transformers."
    for module in ("torchvision", "cv2"):
        if find_spec(module) is None:
            package = "opencv-python-headless" if module == "cv2" else module
            return f"{MODEL_NAME} requires {package}."
    return None


def resolve_dtype(value: Any, device: str) -> torch.dtype:
    if value in (None, "auto"):
        if device.startswith("cuda") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    if value in ("bfloat16", "bf16", torch.bfloat16):
        return torch.bfloat16
    if value in ("float32", "fp32", torch.float32):
        return torch.float32
    raise ValueError(f"{MODEL_NAME} supports bfloat16 or float32.")


def validate_dimensions(dimensions: Optional[int]) -> None:
    if dimensions is not None and (
        type(dimensions) is not int or dimensions != DIMENSIONS
    ):
        raise InvalidModelRequestError(
            f"{MODEL_NAME} requires dimensions={DIMENSIONS}."
        )


@dataclass(frozen=True)
class Sample:
    modality: str
    value: Any
    max_length: Optional[int] = None


def parse_sample(sample: Any, max_length: Optional[int] = None) -> Sample:
    """Preserve the text budget until tokenization, including for chat-style input."""
    if isinstance(sample, Sample):
        return sample
    error = (
        f"{MODEL_NAME} expects exactly one text, image or video per sample. "
        "Send independent samples as a batch."
    )
    if isinstance(sample, dict):
        if len(_INPUT_KEYS.intersection(sample)) != 1:
            raise InvalidModelRequestError(error)
        if "messages" in sample or "role" in sample or "content" in sample:
            turns = sample.get("messages", [sample])
            if not isinstance(turns, list) or len(turns) != 1:
                raise InvalidModelRequestError(error)
            turn = turns[0]
            if not isinstance(turn, dict) or _INPUT_KEYS.intersection(turn) != {
                "content"
            }:
                raise InvalidModelRequestError(error)
            content = turn["content"]
        else:
            # Keep a flat list of video frames together as a single clip.
            content = [sample]
            sample = {"content": content}
        if isinstance(content, list):
            if len(content) != 1 or not isinstance(content[0], dict):
                raise InvalidModelRequestError(error)
            part = content[0]
            fields = _INPUT_KEYS.intersection(part)
            if len(fields) != 1 or (
                "type" in part and part["type"] != next(iter(fields))
            ):
                raise InvalidModelRequestError(error)
    try:
        messages = normalize_embedding_messages(
            sample, model_name=MODEL_NAME, strict_content_type=True
        )
    except ValueError as exc:
        raise InvalidModelRequestError(str(exc)) from exc
    if messages[0]["role"] != "user":
        raise InvalidModelRequestError(error)
    content = messages[0]["content"]
    if isinstance(content, str):
        return Sample("text", content, max_length)
    item = content[0]
    modality = item["type"]
    value = item[modality]
    if modality == "text":
        return Sample(modality, value, max_length)
    sources = value if modality == "video" and isinstance(value, list) else [value]
    if not sources or not all(isinstance(src, str) and src.strip() for src in sources):
        raise InvalidModelRequestError(
            f"{MODEL_NAME} requires a non-empty {modality} source."
        )
    return Sample(modality, value)


def truncate_value(value: Any, n_tokens: int, decode: Callable[[Any], Any]) -> Any:
    """Keep the native text budget even when the input uses OpenAI token IDs."""
    if isinstance(value, list):
        items = [value] if _is_token_array(value) else value
        # Decode only the cl100k_base prefix checked by validate_input. Its
        # length can differ from the Mistral token count including BOS and EOS.
        value = decode(
            [item[:n_tokens] if _is_token_array(item) else item for item in items]
        )
        if isinstance(value, list):
            return [parse_sample(item, n_tokens) for item in value]
    return parse_sample(value, n_tokens)


def _load_image(source: str) -> Any:
    from PIL import Image, ImageOps

    with Image.open(BytesIO(load_media_bytes(source))) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _frame_indices(count: int) -> List[int]:
    if count <= 0:
        raise ValueError("Video has no decodable frames.")
    # Same inclusive endpoints and rounding as Mistral's video processor.
    return np.linspace(0, count - 1, VIDEO_FRAMES).round().astype(int).tolist()


def _load_video(source: Any) -> torch.Tensor:
    import cv2

    frames = []
    if isinstance(source, list):
        indices = _frame_indices(len(source))
        decoded = {
            i: np.asarray(_load_image(source[i])) for i in dict.fromkeys(indices)
        }
        frames = [decoded[i] for i in indices]
    else:
        # Never let the native decoder fetch a user-provided URL itself.
        with media_workspace() as workspace:
            path = f"{workspace}/video.mp4"
            with open(path, "wb") as file:
                file.write(load_media_bytes(source))
            capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
            try:
                for index in _frame_indices(int(capture.get(cv2.CAP_PROP_FRAME_COUNT))):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot decode video frame {index}.")
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            finally:
                capture.release()
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()


def _load_media(modality: str, values: List[Any]) -> List[Any]:
    import cv2
    from PIL import Image

    loader = _load_image if modality == "image" else _load_video
    try:
        return [loader(value) for value in values]
    except (
        HTTPError,
        OSError,
        ValueError,
        OverflowError,
        Image.DecompressionBombError,
        cv2.error,
    ) as exc:
        raise InvalidModelRequestError(
            f"Cannot load {MODEL_NAME} {modality}: {exc}"
        ) from exc


def prepare_batch_inputs(sentences: List[Any], kwargs: Dict[str, Any]) -> List[Any]:
    if kwargs.get("return_sparse"):
        raise InvalidModelRequestError(f"{MODEL_NAME} only supports dense embeddings.")
    # The batch splitter cannot distinguish an empty request once it is merged.
    if not sentences:
        raise InvalidModelRequestError("At least one embedding sample is required.")
    return sentences


@torch.inference_mode()
def encode_batches(
    sentences: EmbeddingInput,
    kwargs: Dict[str, Any],
    tokenizer: Any,
    encode: Callable[[str, List[Any], Dict[str, Any], Any], torch.Tensor],
) -> Tuple[torch.Tensor, int, List[int]]:
    batch_size = kwargs["batch_size"]
    validate_dimensions(kwargs.get("dimensions"))
    if kwargs.get("prompt") or kwargs.get("prompt_name"):
        raise InvalidModelRequestError(
            f"{MODEL_NAME} does not support joint prompt encoding."
        )
    if type(batch_size) is not int or batch_size < 1:
        raise InvalidModelRequestError("batch_size must be a positive integer.")
    samples = [sentences] if isinstance(sentences, (str, dict, Sample)) else sentences
    prepare_batch_inputs(samples, kwargs)
    groups: Dict[Tuple[str, Optional[int]], List[Tuple[int, Any]]] = defaultdict(list)
    for index, sample in enumerate(samples):
        parsed = parse_sample(sample)
        groups[parsed.modality, parsed.max_length].append((index, parsed.value))

    vectors = torch.empty((len(samples), DIMENSIONS), dtype=torch.float32)
    counts = [-1] * len(samples)
    for (modality, limit), group in groups.items():
        if modality == "text":
            group.sort(key=lambda pair: len(pair[1]), reverse=True)
        ranges = _get_sentence_batch_ranges(
            [value for _, value in group],
            batch_size,
            split_by_length=modality == "text",
        )
        for start, end in ranges:
            batch = group[start:end]
            indices = [index for index, _ in batch]
            values = [value for _, value in batch]
            options: Dict[str, Any] = {}
            tokens = None
            if modality == "text":
                # BOS and EOS are inserted by the official tokenizer. The
                # model pools at EOS, so never slice off the final token.
                if limit is not None:
                    if limit == 1:
                        raise InvalidModelRequestError(
                            f"{MODEL_NAME} requires a positive truncate_prompt_tokens "
                            "budget of at least 2 to fit BOS and EOS."
                        )
                    # Zero explicitly requests empty text. A budget of two
                    # leaves room only for the special tokens.
                    if limit in (0, 2):
                        values = [""] * len(values)
                    options = {"truncation": True, "max_length": limit or 2}
                try:
                    tokens = tokenizer(
                        values, padding=True, return_tensors="pt", **options
                    )
                except (ValueError, OverflowError) as exc:
                    raise InvalidModelRequestError(
                        f"Invalid {MODEL_NAME} text input: {exc}"
                    ) from exc
                lengths = tokens.attention_mask.sum(dim=1)
                if not (
                    tokens.input_ids[torch.arange(len(batch)), lengths - 1]
                    == tokenizer.eos_token_id
                ).all():
                    raise InvalidModelRequestError(
                        f"{MODEL_NAME} requires a final EOS token."
                    )
                for index, length in zip(indices, lengths.tolist()):
                    counts[index] = length
            else:
                values = _load_media(modality, values)
            features = encode(modality, values, options, tokens).float().cpu()
            if features.shape != (len(batch), DIMENSIONS):
                raise RuntimeError(
                    f"Unexpected {MODEL_NAME} feature shape: {features.shape}"
                )
            norms = features.norm(dim=-1, keepdim=True)
            if not (torch.isfinite(norms) & (norms > 0)).all():
                raise RuntimeError(f"{MODEL_NAME} returned invalid embeddings.")
            vectors[indices] = features / norms
    # Vision encoders have no tokenizer. Keep the framework's unknown sentinel.
    return vectors, -1 if -1 in counts else sum(counts), counts
