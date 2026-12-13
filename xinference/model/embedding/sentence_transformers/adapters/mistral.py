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
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Type

import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import (
    allow_trust_remote_code,
    select_device,
    virtual_env_allows_missing_engine,
)
from ... import mistral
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
    return mistral.runtime_error() or version_error(
        mistral.MODEL_NAME,
        (("sentence-transformers", "6.3.0"), ("transformers", "5.23.0")),
    )


class MistralAdapter(SentenceTransformerAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if model_spec.model_format != "pytorch" or model_spec.quantization != "none":
            return False
        if not virtual_env_allows_missing_engine():
            if error := _runtime_error():
                return False, error
        return True

    def check_runtime(self) -> None:
        if error := _runtime_error():
            raise ImportError(error)
        if not (Path(self.engine._model_path) / "modules.json").is_file():
            raise ValueError(
                f"{mistral.MODEL_NAME} requires the official Sentence Transformers modules.json."
            )

    def validate_launch_options(self) -> None:
        mistral.validate_dimensions(self.engine._kwargs.get("dimensions"))
        if self.engine.batch_size < 1:
            raise InvalidModelRequestError("batch_size must be positive.")

    def validate_dimensions(self, dimensions: Optional[int]) -> None:
        mistral.validate_dimensions(dimensions)

    def load(self, model_cls: Type["SentenceTransformer"]) -> None:
        engine = self.engine
        device = select_device(engine._device or "auto")
        engine._device = device
        dtype = mistral.resolve_dtype(engine._kwargs.get("torch_dtype"), device)
        engine._model = model_cls(
            engine._model_path,
            device=device,
            trust_remote_code=allow_trust_remote_code(engine.model_family),
            model_kwargs={"dtype": dtype},
        )
        tokenizer = getattr(engine._model[0].processor, "tokenizer", None)
        if tokenizer is None:
            raise ValueError(f"{mistral.MODEL_NAME} requires a processor tokenizer.")
        tokenizer.padding_side = "right"
        engine._tokenizer = tokenizer

    def truncate_value(
        self, value: Any, n_tokens: int, fallback: Callable[[Any, int], Any]
    ) -> Any:
        return mistral.truncate_value(
            value, n_tokens, self.engine._fix_langchain_openai_inputs
        )

    def prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        return mistral.prepare_batch_inputs(sentences, kwargs)

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        # Native encode options and validation are shared with Transformers.
        kwargs.setdefault("batch_size", self.engine.batch_size)

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        return mistral.encode_batches(
            sentences,
            kwargs,
            self.engine._tokenizer,
            self._encode_batch,
        )

    def _encode_batch(
        self, modality: str, values: List[Any], options: Dict[str, Any], tokens: Any
    ) -> torch.Tensor:
        model = self.engine._model
        assert model is not None
        if modality == "video":
            options = {"do_sample_frames": False}
        # Explicit modalities also keep URL-like *text* out of ST's media fetcher.
        return model.encode(
            [{modality: value} for value in values],
            batch_size=len(values),
            processing_kwargs={modality: options} if options else None,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
