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

from functools import partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type

import numpy as np
import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import select_device, virtual_env_allows_missing_engine
from ... import omnievie
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput
from .base import (
    EncodedEmbeddings,
    EngineMatch,
    SentenceTransformerAdapter,
    version_error,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def _runtime_error() -> Optional[str]:
    return version_error(
        omnievie.MODEL_NAME,
        (("sentence-transformers", "6.3.0"), ("transformers", "5.13.1")),
    )


def _sample_indices(source: bytes, metadata: Any, **kwargs: Any) -> np.ndarray:
    count = metadata.total_num_frames
    if not count:
        # Containers such as Matroska may omit the frame count. Count without
        # keeping decoded frames in memory, then let Transformers sample as usual.
        import av

        with av.open(BytesIO(source)) as video:
            count = sum(1 for _ in video.decode(video=0))
        if not count:
            raise ValueError("No video frames found.")
        metadata.total_num_frames = count
        if metadata.fps:
            metadata.duration = count / metadata.fps
    return np.linspace(0, count - 1, min(count, 16)).round().astype(int)


def _video(source: Any) -> Dict[str, Any]:
    if isinstance(source, list):
        frames = np.stack([np.asarray(frame) for frame in source])
        metadata = {
            "fps": 1.0,
            "total_num_frames": len(frames),
            "frames_indices": list(range(len(frames))),
        }
    else:
        from transformers.video_utils import read_video_pyav

        try:
            frames, info = read_video_pyav(
                BytesIO(source), sample_indices_fn=partial(_sample_indices, source)
            )
        except (TypeError, IndexError) as exc:
            raise ValueError(
                "Video has no readable video stream or frame rate."
            ) from exc
        metadata = dict(info)
    return {"array": frames, "video_metadata": metadata}


class OmniEVIEAdapter(SentenceTransformerAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if (
            model_name != omnievie.MODEL_NAME
            or model_spec.model_format != "pytorch"
            or model_spec.quantization != "none"
        ):
            return False
        if not virtual_env_allows_missing_engine():
            if error := _runtime_error():
                return False, error
        return True

    def check_runtime(self) -> None:
        if error := _runtime_error():
            raise ImportError(error)
        if not (Path(self.engine._model_path) / "modules.json").is_file():
            raise ValueError("OmniEVIE-4B requires the official modules.json.")

    def validate_launch_options(self) -> None:
        omnievie.options(
            self.engine._kwargs, {"batch_size": self.engine.batch_size}, native=False
        )

    def validate_dimensions(self, dimensions: Optional[int]) -> None:
        omnievie.validate_dimensions(dimensions)

    def load(self, model_cls: Type["SentenceTransformer"]) -> None:
        from sentence_transformers import MultiVectorEncoder

        engine = self.engine
        device = select_device(engine._device or "auto")
        engine._device = device
        # MultiVectorEncoder restores the complete Transformer, Dense,
        # Normalize and MultiVectorMask stack, including the MaxSim scorer.
        model = MultiVectorEncoder(
            engine._model_path, device=device, model_kwargs={"dtype": torch.bfloat16}
        )
        engine._model = model
        engine._tokenizer = model[0].processor.tokenizer

    def prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        config = omnievie.options(self.engine._kwargs, kwargs, native=False)
        return omnievie.prepare_batch_inputs(sentences, config)

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        # Native MultiVectorEncoder handles masking and MRL normalization.
        pass

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        config = omnievie.options(self.engine._kwargs, kwargs, native=False)
        model: Any = self.engine._model
        encode = model.encode_query if config.query else model.encode_document
        results = []
        # Keep scheduling across requests, but never pad Qwen3.5 linear attention.
        for sample in omnievie.samples(sentences, config.query):
            prompt_name = (
                "query_video"
                if config.query
                and config.target == "video"
                and config.prompt is None
                and sample.keys() == {"text"}
                else None
            )
            try:
                if "video" in sample:
                    sample["video"] = _video(sample["video"])
                (vectors,) = encode(
                    [sample],
                    batch_size=1,
                    show_progress_bar=False,
                    truncate_dim=config.dimensions,
                    prompt_name=prompt_name,
                    prompt=config.prompt,
                )
            except (OSError, ValueError, IndexError) as exc:
                raise InvalidModelRequestError(
                    f"Invalid OmniEVIE-4B input: {exc}"
                ) from exc
            results.append(omnievie.check_vectors(vectors, config.dimensions))
        counts = [len(row) for row in results]
        return results, sum(counts), counts
