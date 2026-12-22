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

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Type

import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import virtual_env_allows_missing_engine
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput
from ...openembed import (
    load_openembed_image,
    normalize_openembed_messages,
    truncate_openembed_input,
)
from .base import (
    EncodedEmbeddings,
    EngineMatch,
    SentenceTransformerAdapter,
    version_error,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def _openembed_version_error() -> Optional[str]:
    return version_error(
        "OpenEmbed", (("sentence-transformers", "5.7.0"), ("transformers", "5.15.0"))
    )


def _openembed_sentence_input(
    sample: Any, prompt: Optional[str]
) -> List[Dict[str, Any]]:
    messages = normalize_openembed_messages(sample, prompt=prompt)
    for block in messages[0]["content"]:
        if block["type"] == "image":
            block["image"] = load_openembed_image(block["image"])
    return messages


class OpenEmbedAdapter(SentenceTransformerAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if model_spec.model_format != "pytorch":
            return False, "OpenEmbed supports pytorch format only"
        if not virtual_env_allows_missing_engine():
            error = _openembed_version_error()
            if error is not None:
                return False, error
        return True

    def check_runtime(self) -> None:
        if error := _openembed_version_error():
            raise ImportError(error)

    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        self._validate_openembed_dimensions(dimensions)
        return model_cls(
            self.engine._model_path,
            device=self.engine._device,
            trust_remote_code=False,
            model_kwargs={"dtype": torch_dtype or torch.bfloat16},
            processor_kwargs={"use_fast": False},
        )

    def truncate_value(
        self, value: Any, n_tokens: int, fallback: Callable[[Any, int], Any]
    ) -> Any:
        if isinstance(value, (str, dict)):
            return truncate_openembed_input(
                value,
                n_tokens,
                lambda text, limit: self.engine._truncate_text(
                    text, limit, add_special_tokens=False
                ),
            )
        return fallback(value, n_tokens)

    def _validate_openembed_dimensions(self, dimensions: Optional[int]) -> None:
        if dimensions is not None and dimensions != self.engine.model_family.dimensions:
            raise InvalidModelRequestError(
                f"{self.engine.model_family.model_name} requires dimensions={self.engine.model_family.dimensions}."
            )

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        self._validate_openembed_dimensions(kwargs.get("dimensions"))
        batch_size = kwargs.get("batch_size", 32)
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise InvalidModelRequestError(
                "The `batch_size` argument must be a positive integer."
            )
        if isinstance(sentences, (str, dict)):
            sentences = [sentences]
        openembed_inputs = [
            _openembed_sentence_input(sample, kwargs.get("prompt"))
            for sample in sentences
        ]
        assert self.engine._model is not None
        with torch.inference_mode():
            # The published modules perform last-token pooling. Re-normalize
            # in FP32 to avoid returning BF16-rounded vector norms.
            vectors = self.engine._model.encode(
                openembed_inputs,
                batch_size=batch_size,
                convert_to_tensor=True,
            )
            all_embeddings = torch.nn.functional.normalize(
                vectors.float(), dim=-1
            ).cpu()
        # Sentence Transformers encode does not return token counts.
        all_token_nums = -1 if openembed_inputs else 0
        token_counts = [-1] * len(openembed_inputs)
        return all_embeddings, all_token_nums, token_counts
