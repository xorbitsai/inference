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

import os
import tempfile
import unicodedata
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type

import numpy as np
import torch
from jinja2.exceptions import TemplateError
from urllib3.exceptions import HTTPError

from .....core.exceptions import InvalidModelRequestError
from ....llm.media import (
    decode_data_uri,
    local_path,
    materialize_messages_media,
    media_workspace,
)
from ....utils import virtual_env_allows_missing_engine
from ...core import EmbeddingSpecV1
from ...multimodal import (
    EmbeddingInput,
    iter_message_media,
    normalize_embedding_messages,
)
from .base import EncodedEmbeddings, EngineMatch, StructuredInputAdapter, version_error

if TYPE_CHECKING:
    from PIL.Image import Image
    from sentence_transformers import SentenceTransformer


_EMPTY_TEXT_PLACEHOLDER = "NULL"
_EMPTY_VIDEO_FRAMES_ERROR = (
    "Qwen3-VL video frame lists must contain at least one frame."
)


def _qwen3_vl_version_error() -> Optional[str]:
    return version_error(
        "Qwen3-VL-Embedding",
        (("sentence-transformers", "6.3.0"), ("transformers", "5.13.1")),
    )


class Qwen3VLAdapter(StructuredInputAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if model_spec.model_format != "pytorch":
            return False, "Qwen3-VL embedding supports pytorch format only"
        if not virtual_env_allows_missing_engine():
            if error := _qwen3_vl_version_error():
                return False, error
        return True

    def check_runtime(self) -> None:
        if error := _qwen3_vl_version_error():
            raise ImportError(error)
        if not os.path.isfile(os.path.join(self.engine._model_path, "modules.json")):
            raise ValueError(
                "Qwen3-VL-Embedding requires the official Sentence Transformers "
                "snapshot containing modules.json. Update the supplied model directory."
            )

    def _empty_input_placeholder(self, sample: Dict[str, Any]) -> str:
        # Match the empty flat-text path when no media can reach the encoder.
        try:
            messages = self._qwen3_vl_messages(sample)
        except (TypeError, ValueError):
            # Encoding applies the adapter's normal validation and error mapping.
            return ""
        return _EMPTY_TEXT_PLACEHOLDER if not any(iter_message_media(messages)) else ""

    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        from sentence_transformers.sentence_transformer.modules.normalize import (
            Normalize,
        )

        from ..qwen3_vl import Qwen3VLEmbeddingVideoProcessor

        model_kwargs = dict(self.engine._kwargs.get("model_kwargs") or {})
        model_kwargs.setdefault("dtype", torch_dtype or "auto")
        for key in ("attn_implementation", "device_map"):
            if key in self.engine._kwargs:
                model_kwargs.setdefault(key, self.engine._kwargs[key])
        model = model_cls(
            self.engine._model_path,
            device=self.engine._device,
            trust_remote_code=False,
            truncate_dim=dimensions,
            model_kwargs=model_kwargs,
        )
        model.max_seq_length = self.engine._kwargs.get(
            "max_length", self.engine.model_family.max_tokens
        )
        processor = model[0].processor
        min_pixels = self.engine._kwargs.get("min_pixels")
        max_pixels = self.engine._kwargs.get("max_pixels")
        if min_pixels is not None or max_pixels is not None:
            # Qwen's image processor expresses these limits as pixel areas.
            size = processor.image_processor.size
            if min_pixels is None:
                min_pixels = size["shortest_edge"]
            if max_pixels is None:
                max_pixels = max(size["longest_edge"], min_pixels)
            size["shortest_edge"] = min(min_pixels, max_pixels)
            size["longest_edge"] = max_pixels
        processor.video_processor = Qwen3VLEmbeddingVideoProcessor.from_dict(
            processor.video_processor.to_dict(),
            fps=self.engine._kwargs.get("fps", 1),
            max_frames=self.engine._kwargs.get("max_frames", 64),
        )
        # Move normalization to encode() so callers can opt out or truncate first.
        if isinstance(model[-1], Normalize):
            del model[-1]
        return model

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        if isinstance(sentences, (str, dict)):
            sentences = [sentences]
        all_embeddings = self._encode_qwen3_vl(sentences, **kwargs)
        all_token_nums = -1 if sentences else 0
        token_counts = [-1] * len(sentences)
        return all_embeddings, all_token_nums, token_counts

    def _encode_qwen3_vl(self, samples: List[Any], **kwargs: Any) -> List[Any]:
        assert self.engine._model is not None
        model_name = self.engine.model_family.model_name
        batches: Dict[
            Tuple[Optional[str], Optional[float], Optional[int], Optional[str]],
            List[Tuple[int, List[Dict[str, Any]]]],
        ] = {}
        batch_size = kwargs.get("batch_size", 1)
        if type(batch_size) is not int or batch_size <= 0:
            raise InvalidModelRequestError(
                "The `batch_size` argument must be a positive integer."
            )

        try:
            with media_workspace() as workspace:
                for index, sample in enumerate(samples):
                    messages = self._qwen3_vl_messages(sample)
                    materialize_messages_media(messages, workspace)
                    video_file_count = 0
                    has_frame_list = False
                    for message in messages:
                        if not isinstance(message["content"], list):
                            continue
                        for item in message["content"]:
                            if item["type"] == "video":
                                video = item["video"]
                                if isinstance(video, str) and video.startswith("data:"):
                                    with tempfile.NamedTemporaryFile(
                                        dir=workspace, suffix=".mp4", delete=False
                                    ) as video_file:
                                        video_file.write(decode_data_uri(video))
                                    video = video_file.name
                                if isinstance(video, str):
                                    video = local_path(video)
                                    video_file_count += 1
                                elif isinstance(video, list):
                                    has_frame_list = True
                                    frame_cap = (
                                        self.engine._kwargs.get("max_frames") or 64
                                    )
                                    limit = min(
                                        self.engine._kwargs.get("num_frames")
                                        or frame_cap,
                                        frame_cap,
                                    )
                                    if len(video) > limit:
                                        indices = np.linspace(
                                            0, len(video) - 1, limit, dtype=int
                                        )
                                        video = [video[i] for i in indices]
                                    video = self._prepare_qwen3_vl_frame_list(video)
                                item["video"] = video
                    options = sample if isinstance(sample, dict) else {}
                    instruction = options.get("instruction")
                    if instruction is not None and not isinstance(instruction, str):
                        raise ValueError("`instruction` must be a string.")
                    if instruction:
                        instruction = instruction.strip()
                        if instruction and not unicodedata.category(
                            instruction[-1]
                        ).startswith("P"):
                            instruction += "."
                    prompt = instruction or kwargs.get("prompt")
                    if prompt is None and kwargs.get("prompt_name") is None:
                        prompt = self.engine._kwargs.get("default_instruction")

                    fps = options.get("fps") if video_file_count else None
                    max_frames = options.get("max_frames") if video_file_count else None
                    if max_frames is not None and video_file_count != 1:
                        raise ValueError("`max_frames` applies to one video per input.")
                    if has_frame_list and video_file_count:
                        raise ValueError(
                            "Use video files or frame lists within one input."
                        )
                    video_kind = "file" if video_file_count else None
                    if has_frame_list:
                        video_kind = "frames"
                    batches.setdefault(
                        (prompt, fps, max_frames, video_kind), []
                    ).append((index, messages))

                # Per-item instructions and legacy video sampling options must
                # not leak into other samples in a merged Xinference batch.
                embeddings: List[Any] = [None] * len(samples)
                for (prompt, fps, max_frames, video_kind), batch in batches.items():
                    video_options: Dict[str, Any] = {}
                    if video_kind is not None:
                        video_options.update(
                            do_sample_frames=video_kind == "file", do_resize=False
                        )
                    if fps is not None:
                        video_options["fps"] = fps
                    if max_frames is not None:
                        video_options["max_frames"] = max_frames
                    vectors = self.engine._model.encode(
                        [messages for _, messages in batch],
                        prompt=prompt,
                        prompt_name=(
                            kwargs.get("prompt_name") if prompt is None else None
                        ),
                        batch_size=batch_size,
                        truncate_dim=kwargs.get("dimensions"),
                        normalize_embeddings=kwargs.get(
                            "normalize_embedding",
                            kwargs.get("normalize_embeddings", True),
                        ),
                        convert_to_tensor=True,
                        processing_kwargs=(
                            {"video": video_options} if video_options else None
                        ),
                    )
                    for (index, _), vector in zip(batch, vectors):
                        embeddings[index] = vector
                return embeddings
        except (HTTPError, OSError, TemplateError, TypeError, ValueError) as exc:
            raise InvalidModelRequestError(
                f"{model_name} could not process the input: {exc}"
            ) from exc

    def _prepare_qwen3_vl_frame_list(self, frames: List[str]) -> List["Image"]:
        if not frames:
            raise ValueError(_EMPTY_VIDEO_FRAMES_ERROR)

        from transformers.image_utils import load_image

        from ..qwen3_vl import DEFAULT_TOTAL_PIXELS

        assert self.engine._model is not None
        processor = self.engine._model[0].processor.video_processor
        temporal_patch_size = processor.temporal_patch_size
        padding = -len(frames) % temporal_patch_size
        frame_count = len(frames) + padding

        total_pixels = self.engine._kwargs.get("total_pixels")
        if total_pixels is None:
            total_pixels = DEFAULT_TOTAL_PIXELS
        # The legacy budget counts one frame per temporal patch. The native resize
        # uses the pixel area of all padded frames.
        max_pixels = total_pixels * temporal_patch_size

        # Choose one size from the first sampled frame so ST can stack the clip.
        target_size = None
        resized_frames = []
        for frame in frames:
            image = load_image(local_path(frame))
            if target_size is None:
                height, width = processor.frame_size(
                    frame_count, image.height, image.width, max_pixels
                )
                target_size = (width, height)
            if image.size != target_size:
                image = image.resize(target_size, resample=processor.resample)
            resized_frames.append(image)
        return resized_frames + [resized_frames[-1]] * padding

    def _qwen3_vl_messages(self, sample: Any) -> List[Dict[str, Any]]:
        if isinstance(sample, str) and not sample:
            sample = _EMPTY_TEXT_PLACEHOLDER
        if isinstance(sample, dict) and not (
            {"messages", "role", "content"}.intersection(sample)
        ):
            video = sample.get("video")
            if isinstance(video, list) and not video:
                raise ValueError(_EMPTY_VIDEO_FRAMES_ERROR)
            if not {"image_url", "video_url"}.intersection(sample):
                # Keep the legacy media order, and keep a list of frames as one video.
                content = [
                    {"type": key, key: sample[key]}
                    for key in ("video", "image", "text")
                    if sample.get(key) is not None and (key != "text" or sample[key])
                ]
                sample = {
                    "role": "user",
                    "content": content
                    or [{"type": "text", "text": _EMPTY_TEXT_PLACEHOLDER}],
                }
            elif "video" in sample and video is None:
                sample = sample.copy()
                sample.pop("video")
        return normalize_embedding_messages(
            sample, model_name=self.engine.model_family.model_name
        )
