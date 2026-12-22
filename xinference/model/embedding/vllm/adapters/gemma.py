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
import os
from typing import Any, Dict, List, Optional, Tuple

from ....utils import virtual_env_allows_missing_engine
from ...core import EmbeddingSpecV1
from ...embeddinggemma2 import MATRYOSHKA_DIMENSIONS, load_prompts
from ...embeddinggemma2 import normalize_inputs as normalize_embeddinggemma2_inputs
from ...embeddinggemma2 import resolve_dtype, validate_dimensions
from .base import EngineMatch, SyncVLLMEmbeddingAdapter


class EmbeddingGemma2Adapter(SyncVLLMEmbeddingAdapter):
    _dimensions: Optional[int] = None
    _chat_template: Optional[str] = None

    def __init__(self, engine) -> None:
        super().__init__(engine)
        self._prompts: Dict[str, str] = {}

    @classmethod
    def match_spec(cls, model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if model_spec.model_format != "pytorch":
            return False, "EmbeddingGemma 2 vLLM supports pytorch format only"
        if virtual_env_allows_missing_engine():
            return True
        return cls._check_embeddinggemma2_support()

    @staticmethod
    def _check_embeddinggemma2_support() -> EngineMatch:
        try:
            from vllm import ModelRegistry
        except ImportError:
            return (
                False,
                "EmbeddingGemma 2 requires vLLM>=0.32.0 with EmbeddingGemma2Model support.",
            )
        if "EmbeddingGemma2Model" not in ModelRegistry.get_supported_archs():
            return (
                False,
                "EmbeddingGemma 2 requires vLLM>=0.32.0 with EmbeddingGemma2Model support.",
            )
        return True

    def configure_sync(self) -> None:
        supported = self._check_embeddinggemma2_support()
        if isinstance(supported, tuple):
            raise ImportError(supported[1])
        self._dimensions = self.engine._kwargs.pop("dimensions", None)
        validate_dimensions(self._dimensions)
        dtype = self.engine._kwargs.pop("torch_dtype", self.engine._kwargs.get("dtype"))
        self.engine._kwargs["dtype"] = str(
            resolve_dtype(dtype, self.engine._device or "cuda")
        ).split(".")[-1]
        self.engine._kwargs.setdefault(
            "max_model_len", self.engine.model_family.max_tokens
        )
        overrides = self.engine._kwargs.get("hf_overrides", {})
        if isinstance(overrides, str):
            overrides = json.loads(overrides)
        if not isinstance(overrides, dict):
            raise ValueError(
                "EmbeddingGemma 2 hf_overrides must be a dict or JSON object"
            )
        self.engine._kwargs["hf_overrides"] = {
            **overrides,
            "is_matryoshka": True,
            "matryoshka_dimensions": list(MATRYOSHKA_DIMENSIONS),
        }
        self._prompts = load_prompts(self.engine._model_path)
        with open(
            os.path.join(self.engine._model_path, "chat_template.jinja"),
            encoding="utf-8",
        ) as file:
            self._chat_template = file.read()

    def pooling_options(self, **kwargs: Any) -> Tuple[Optional[int], bool]:
        normalize_embedding = kwargs.get("normalize_embedding", True)
        normalize_embedding = kwargs.get("normalize_embeddings", normalize_embedding)
        dimensions = kwargs.get("dimensions", self._dimensions)
        validate_dimensions(dimensions)
        if kwargs.get("return_sparse", False):
            raise ValueError("EmbeddingGemma 2 does not support sparse embeddings.")
        return dimensions, normalize_embedding

    def encode(self, inputs: Any, pool_params: Any, **kwargs: Any) -> List[Any]:
        from vllm.multimodal.utils import fetch_audio, fetch_image, fetch_video

        messages_batch = normalize_embeddinggemma2_inputs(
            inputs, self._prompts, **kwargs
        )
        loaders = {"image": fetch_image, "video": fetch_video, "audio": fetch_audio}
        vllm_inputs = []
        for messages in messages_batch:
            prompt = self.engine._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                chat_template=self._chat_template,
            )
            media: Dict[str, List[Any]] = {}
            for part in messages[0]["content"]:
                modality = part["type"]
                if modality == "text":
                    continue
                value = part[modality]
                if isinstance(value, str):
                    if not value.startswith(
                        ("http://", "https://", "data:", "file://")
                    ):
                        value = f"file://{os.path.abspath(value)}"
                    value = loaders[modality](value)
                media.setdefault(modality, []).append(value)
            item: Dict[str, Any] = {"prompt": prompt}
            if media:
                item["multi_modal_data"] = media
            if kwargs.get("processing_kwargs"):
                item["mm_processor_kwargs"] = kwargs["processing_kwargs"]
            vllm_inputs.append(item)
        if not vllm_inputs:
            return []
        return self.engine._embed_sync(vllm_inputs, pooling_params=pool_params)
