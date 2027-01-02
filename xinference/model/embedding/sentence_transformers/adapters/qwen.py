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

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, Type

import torch

from ....utils import is_flash_attn_available
from .base import SentenceTransformerAdapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


def _device_mapped_transformer(model_cls: Any) -> Any:
    class XSentenceTransformer(model_cls):
        def to(self, *args: Any, **kwargs: Any) -> None:
            pass

    return XSentenceTransformer


class GTEQwen2Adapter(SentenceTransformerAdapter):
    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        model_kwargs = {"device_map": self.engine._device or "auto"}
        if torch_dtype:
            model_kwargs["torch_dtype"] = torch_dtype
        return _device_mapped_transformer(model_cls)(
            self.engine._model_path,
            device=self.engine._device,
            model_kwargs=model_kwargs,
            truncate_dim=dimensions,
        )

    def prepare_device(self, model: "SentenceTransformer", device: Any) -> None:
        model.to(device)

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        super().prepare_encode_kwargs(kwargs)
        # A null prompt counts as unset. Callers can still select the document prompt.
        if kwargs.get("prompt") is None:
            kwargs.setdefault("prompt_name", "query")


class Qwen3Adapter(SentenceTransformerAdapter):
    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        # qwen3 embedding (also covers R3-embedding, fine-tuned from Qwen3)
        flash_attn_enabled = self.engine._kwargs.get(
            "enable_flash_attn",
            # It needs a GPU.
            is_flash_attn_available() and self.engine._device != "cpu",
        )
        model_kwargs = {"device_map": self.engine._device or "auto"}
        tokenizer_kwargs = {}
        if flash_attn_enabled:
            model_kwargs["attn_implementation"] = "flash_attention_2"
            model_kwargs["torch_dtype"] = "bfloat16"
            tokenizer_kwargs["padding_side"] = "left"
        if torch_dtype:
            model_kwargs["torch_dtype"] = torch_dtype
        logger.debug(
            "Loading qwen3 embedding with model kwargs: %s, tokenizer kwargs: %s",
            model_kwargs,
            tokenizer_kwargs,
        )
        return _device_mapped_transformer(model_cls)(
            self.engine._model_path,
            device=self.engine._device,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            truncate_dim=dimensions,
        )
