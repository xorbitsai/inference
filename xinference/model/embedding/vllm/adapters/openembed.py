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

import json
from typing import Any, Callable, List, Tuple

from .....core.exceptions import InvalidModelRequestError
from ...openembed import (
    load_openembed_image,
    normalize_openembed_messages,
    truncate_openembed_input,
)
from ..chat import build_chat_embedding_inputs, load_embedding_chat_template
from .base import SyncVLLMEmbeddingAdapter


class OpenEmbedAdapter(SyncVLLMEmbeddingAdapter):
    minimum_version = "0.34.0"
    model_label = "OpenEmbed"
    accepts_other_prefixes = True

    def configure_sync(self) -> None:
        self._chat_template = load_embedding_chat_template(
            self.engine._model_path, "OpenEmbed"
        )
        self.engine._kwargs.setdefault("gpu_memory_utilization", 0.6)
        from vllm.config import PoolerConfig

        self.engine._kwargs["pooler_config"] = PoolerConfig(
            task="embed", seq_pooling_type="LAST", use_activation=True
        )
        self.engine._kwargs.setdefault("max_model_len", 16384)
        limits = self.engine._kwargs.get("limit_mm_per_prompt") or {}
        if isinstance(limits, str):
            limits = json.loads(limits)
        self.engine._kwargs["limit_mm_per_prompt"] = {**limits, "video": 0}

    def pooling_options(self, **kwargs: Any) -> Tuple[None, bool]:
        dimensions = kwargs.get("dimensions")
        if dimensions is not None and (
            not isinstance(dimensions, int)
            or dimensions != self.engine.model_family.dimensions
        ):
            raise InvalidModelRequestError(
                f"OpenEmbed only supports its native embedding dimension "
                f"({self.engine.model_family.dimensions})."
            )
        # vLLM's dimensions parameter is reserved for Matryoshka models.
        return None, True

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

    def encode(self, inputs: Any, pool_params: Any, **kwargs: Any) -> List[Any]:
        assert self._chat_template is not None
        prompt = kwargs.get("prompt")
        samples = inputs if isinstance(inputs, list) else [inputs]
        messages_batch = [
            normalize_openembed_messages(sample, prompt=prompt) for sample in samples
        ]
        mm_config = self.engine._model.model_config.get_multimodal_config()
        image_limit = mm_config.get_limit_per_prompt("image")
        if any(
            sum(block["type"] == "image" for block in messages[0]["content"])
            > image_limit
            for messages in messages_batch
        ):
            raise InvalidModelRequestError(
                f"At most {image_limit} image(s) may be provided in one prompt."
            )

        prompts = build_chat_embedding_inputs(
            messages_batch,
            self.engine._tokenizer,
            self._chat_template,
            {"image": load_openembed_image},
        )
        # The template already ends in <embedding>. Tokenizing with special
        # tokens would append a second one via the tokenizer.
        return self.engine._embed_sync(
            prompts,
            pooling_params=pool_params,
            tokenization_kwargs={"add_special_tokens": False},
        )
