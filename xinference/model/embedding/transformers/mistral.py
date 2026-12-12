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

from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from ....core.exceptions import InvalidModelRequestError
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ...batch import BatchMixin
from ...utils import (
    allow_trust_remote_code,
    select_device,
    virtual_env_allows_missing_engine,
)
from .. import mistral
from ..core import EmbeddingModel, EmbeddingModelFamilyV2, EmbeddingSpecV1


class MistralEmbeddingModel(EmbeddingModel, BatchMixin):
    replica_autoscaling = "batch"
    _decodes_token_arrays = True
    _device: Optional[str]
    _model: Any
    _tokenizer: Any

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        if self.batch_size < 1:
            raise InvalidModelRequestError("batch_size must be positive.")
        mistral.validate_dimensions(self._kwargs.get("dimensions"))

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        if error := mistral.runtime_error():
            return False, error
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        if model_family.model_name != mistral.MODEL_NAME:
            return False
        if model_spec.model_format != "pytorch" or quantization != "none":
            return False
        return True if virtual_env_allows_missing_engine() else cls.check_lib()

    def load(self) -> None:
        if error := mistral.runtime_error():
            raise ImportError(error)
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        device = select_device(self._device or "auto")
        self._device = device
        self._dtype = mistral.resolve_dtype(self._kwargs.get("torch_dtype"), device)
        trust = allow_trust_remote_code(self.model_family)
        path = self._model_path
        self._tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
        self._tokenizer.padding_side = "right"
        self._image_processor = AutoImageProcessor.from_pretrained(
            path, trust_remote_code=trust
        )
        self._video_processor = AutoImageProcessor.from_pretrained(
            path, trust_remote_code=trust, size=224
        )
        self._model = (
            AutoModel.from_pretrained(path, trust_remote_code=trust, dtype=self._dtype)
            .eval()
            .to(self._device)
        )

    def _prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        return mistral.prepare_batch_inputs(sentences, kwargs)

    def _truncate_value(self, value: Any, n_tokens: int) -> Any:
        if isinstance(value, (str, dict)):
            return mistral.parse_sample(value, n_tokens)
        return super()._truncate_value(value, n_tokens)

    def _encode_batch(
        self, modality: str, values: List[Any], options: Dict[str, Any], tokens: Any
    ) -> torch.Tensor:
        if modality == "text":
            return self._model.get_text_features(
                tokens.input_ids.to(self._device),
                tokens.attention_mask.to(self._device),
            )
        if modality == "image":
            pixels = self._image_processor(values)["pixel_values"]
            return self._model.get_image_features(
                [image.to(device=self._device, dtype=self._dtype) for image in pixels]
            )
        clips = [
            torch.stack(self._video_processor(clip)["pixel_values"]).to(
                device=self._device, dtype=self._dtype
            )
            for clip in values
        ]
        return self._model.get_video_features(clips)

    def _create_embedding(self, sentences: Any, **kwargs: Any) -> Embedding:
        sentences = self._fix_langchain_openai_inputs(sentences)
        kwargs.setdefault("batch_size", self.batch_size)
        vectors, total, counts = mistral.encode_batches(
            sentences, kwargs, self._tokenizer, self._encode_batch
        )
        self._clean_cache_if_needed(total)
        return self._with_token_counts(
            Embedding(
                object="list",
                model=kwargs.get("model_uid"),
                model_replica=self._model_uid,
                data=[
                    EmbeddingData(index=i, object="embedding", embedding=v.tolist())
                    for i, v in enumerate(vectors)
                ],
                usage=EmbeddingUsage(prompt_tokens=total, total_tokens=total),
            ),
            counts,
        )
