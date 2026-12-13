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

import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from packaging.version import Version

from ....core.exceptions import InvalidModelRequestError
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ...batch import BatchMixin
from ...llm.media import media_workspace
from ...utils import select_device, virtual_env_allows_missing_engine
from .. import omnievie
from ..core import EmbeddingModel, EmbeddingModelFamilyV2, EmbeddingSpecV1


def _encode_video(
    model: Any, source: Any, config: omnievie.Options, protocol: str
) -> Any:
    from ....thirdparty.omnievie import media

    settings = media.protocol_settings(protocol)
    if isinstance(source, list):
        if config.query:
            return source
        if config.compressed:
            return model.encode_clip(source, protocol=protocol)
        return model.video_tokens(
            media.uniform_frames(source, settings["frames"]),
            token_cap=settings["token_cap"],
        )[0]

    # The official decoder and suffix dispatcher only see local files created
    # after Xinference's media checks, never a user-supplied path or URL.
    with media_workspace() as workspace:
        path = Path(workspace) / "clip.mp4"
        path.write_bytes(source)
        if config.query:
            if protocol == "mmeb":
                return media.mmeb_frames(path)
            # A query is a single clip. Limit it to one segment's frame budget
            # before decoding, even if keyframes cluster near the beginning.
            duration = media.probe_duration(path)
            if duration > media.SEGMENT_SECONDS:
                count = media.FRAMES_PER_MINUTE
                times = [duration * (i + 0.5) / count for i in range(count)]
            else:
                times = media.select_frame_times(path, duration)
            return [media.scale_frame(media.extract_frame(path, t)) for t in times]
        if config.compressed:
            return model.encode_document(path, protocol=protocol)[1]
        segments = (
            [media.mmeb_frames(path)]
            if protocol == "mmeb"
            else media.iter_segments(path)
        )
        parts = [
            model.video_tokens(segment, token_cap=settings["token_cap"])[0]
            for segment in segments
        ]
        if not parts:
            raise ValueError("No video frames found.")
        return torch.cat(parts, dim=0)


class OmniEVIEEmbeddingModel(EmbeddingModel, BatchMixin):
    replica_autoscaling = "batch"
    _decodes_token_arrays = True
    _model: Any
    _device: Optional[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        self._defaults = omnievie.options(
            self._kwargs, {"batch_size": self.batch_size}, native=True
        )

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        for package, minimum in (
            ("torch", "2.6.0"),
            ("transformers", "5.13.1"),
            ("flash-attn", "2.7.0"),
            ("scikit-learn", "1.5.0"),
        ):
            try:
                if Version(version(package)) >= Version(minimum):
                    continue
            except PackageNotFoundError:
                pass
            return False, f"OmniEVIE-4B requires {package}>={minimum}."
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        if (
            model_family.model_name != omnievie.MODEL_NAME
            or model_spec.model_format != "pytorch"
            or quantization != "none"
        ):
            return False
        return True if virtual_env_allows_missing_engine() else cls.check_lib()

    def load(self) -> None:
        dependency = self.check_lib()
        if isinstance(dependency, tuple):
            raise ImportError(dependency[1])
        from ....thirdparty.omnievie import OmniEVIE, QueryGate

        device = select_device(self._device or "auto")
        if not device.startswith("cuda") or not torch.cuda.is_bf16_supported():
            raise ValueError(
                "OmniEVIE FlashAttention 2 requires a BF16-capable CUDA device."
            )
        self._device = device
        # Worker sends the unloaded model to a separate xoscar process.
        self._encode_lock = Lock()
        self._model = OmniEVIE.from_pretrained(
            self._model_path, device=device, head_dim=self._defaults.dimensions
        )
        self._gate = QueryGate.from_pretrained(self._model_path)
        self._tokenizer = self._model.processor.tokenizer

    def _prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        config = omnievie.options(self._kwargs, kwargs, native=True)
        return omnievie.prepare_batch_inputs(sentences, config)

    def _encode(
        self, sample: Dict[str, Any], config: omnievie.Options, kwargs: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        model = self._model
        protocol = kwargs.get("protocol", "deploy")
        if "video" in sample:
            if isinstance(sample["video"], bytes) and not (
                shutil.which("ffmpeg") and shutil.which("ffprobe")
            ):
                raise RuntimeError(
                    "OmniEVIE video files require ffmpeg and ffprobe on PATH."
                )
            try:
                video = _encode_video(model, sample["video"], config, protocol)
            except KeyError as exc:
                if exc.args != ("duration",):
                    raise
                raise InvalidModelRequestError(
                    "Missing video duration. Supply pre-sampled frames or protocol=mmeb."
                ) from exc
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and not str(exc).startswith(
                    ("ffmpeg", "ffprobe")
                ):
                    raise
                raise InvalidModelRequestError("Cannot decode OmniEVIE video.") from exc
            if not config.query:
                return video, None
            sample["video"] = video
        if config.query:
            if "max_chars" in kwargs:
                sample["max_chars"] = kwargs["max_chars"]
            query = model.encode_query(
                **sample,
                target=config.target,
                instruction=config.prompt,
                protocol=protocol,
            )
            weights = None
            if config.compressed:
                weights = self._gate.weights(
                    query.vectors, query.vision_mask, query.aug_mask, query.has_text
                )
            return query.vectors, weights
        if "image" in sample:
            image = sample["image"]
            vectors = (
                model.encode_image(image)
                if config.compressed
                else model.image_tokens([image])[0][0]
            )
        else:
            text = sample["text"]
            vectors = (
                model.encode_text(text)
                if config.compressed
                else model.encode_texts([text])[0]
            )
        return vectors, None

    def _create_embedding(self, sentences: Any, **kwargs: Any) -> Embedding:
        config = omnievie.options(self._kwargs, kwargs, native=True)
        if kwargs.get("protocol", "deploy") not in ("deploy", "mmeb"):
            raise InvalidModelRequestError("protocol must be deploy or mmeb.")
        limit = kwargs.get("max_chars")
        if limit is not None and (
            type(limit) is not int or limit < 1 or not config.query
        ):
            raise InvalidModelRequestError(
                "max_chars must be a positive integer or null for queries."
            )
        data: List[EmbeddingData] = []
        counts = []
        sentences = self._fix_langchain_openai_inputs(sentences)
        # set_head_dim and the rotary state are shared by all requests. Keep
        # each unpadded forward and its head selection in the same critical section.
        for index, sample in enumerate(omnievie.samples(sentences, config.query)):
            try:
                with self._encode_lock:
                    self._model.backbone.set_head_dim(config.dimensions)
                    vectors, weights = self._encode(sample, config, kwargs)
            except ValueError as exc:
                raise InvalidModelRequestError(
                    f"Invalid OmniEVIE-4B input: {exc}"
                ) from exc
            matrix = omnievie.check_vectors(vectors, config.dimensions)
            compressed_doc = config.compressed and not config.query
            if compressed_doc and len(matrix) > 128:
                raise RuntimeError("OmniEVIE ST-HAC exceeded its 128-vector budget.")
            entry = EmbeddingData(
                index=index, object="embedding", embedding=matrix.tolist()
            )
            if weights is not None:
                if weights.shape != (len(matrix),) or not torch.isfinite(weights).all():
                    raise RuntimeError("Invalid OmniEVIE QueryGate weights.")
                entry["weights"] = weights.tolist()
            data.append(entry)
            # A cluster count is not an input token count.
            counts.append(-1 if compressed_doc else len(matrix))
        total = -1 if -1 in counts else sum(counts)
        self._clean_cache_if_needed(total)
        return self._with_token_counts(
            Embedding(
                object="list",
                model=kwargs.get("model_uid"),
                model_replica=self._model_uid,
                data=data,
                usage=EmbeddingUsage(prompt_tokens=total, total_tokens=total),
            ),
            counts,
        )
