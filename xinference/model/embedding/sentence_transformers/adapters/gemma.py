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

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Type

import torch

from .....device_utils import get_available_device
from ....utils import virtual_env_allows_missing_engine
from ... import embeddinggemma2 as gemma
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput
from .base import EncodedEmbeddings, EngineMatch, SentenceTransformerAdapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingGemma2Adapter(SentenceTransformerAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if model_spec.model_format != "pytorch":
            return False
        return (
            True
            if virtual_env_allows_missing_engine()
            else gemma.check_dependencies("sentence_transformers")
        )

    def check_runtime(self) -> None:
        dependencies = gemma.check_dependencies("sentence_transformers")
        if isinstance(dependencies, tuple):
            raise ImportError(dependencies[1])

    def validate_launch_options(self) -> None:
        gemma.validate_dimensions(self.engine._kwargs.get("dimensions"))

    def validate_request_dimensions(self, dimensions: Optional[int]) -> None:
        gemma.validate_dimensions(dimensions)

    def load(self, model_cls: Type["SentenceTransformer"]) -> None:
        engine = self.engine
        engine._device = engine._device or get_available_device()
        dtype = gemma.resolve_dtype(engine._kwargs.get("torch_dtype"), engine._device)
        model = model_cls(
            engine._model_path,
            device=engine._device,
            model_kwargs={"dtype": dtype},
            config_kwargs=engine._kwargs.get("config_kwargs"),
        )
        model.max_seq_length = engine.model_family.max_tokens
        engine._model = model

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        kwargs.setdefault(
            "normalize_embeddings", kwargs.get("normalize_embedding", True)
        )

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        dimensions = kwargs.get("dimensions", self.engine._kwargs.get("dimensions"))
        gemma.validate_dimensions(dimensions)
        if kwargs.get("return_sparse", False):
            raise ValueError("EmbeddingGemma 2 does not support sparse embeddings.")
        model = self.engine._model
        assert model is not None
        messages = gemma.normalize_inputs(sentences, model.prompts, **kwargs)
        if not messages:
            return [], 0, []

        tokens = 0

        def count_tokens(module: Any, args: Tuple[Any, ...]) -> None:
            nonlocal tokens
            tokens += int(args[0]["attention_mask"].sum().item())

        # Native encode restores the vector order, but the model hook only
        # supplies an aggregate token count for the batch.
        hook = model.register_forward_pre_hook(count_tokens)
        try:
            with torch.inference_mode():
                outputs = model.encode(
                    messages,
                    prompt="",
                    convert_to_tensor=True,
                    convert_to_numpy=False,
                    batch_size=kwargs.get("batch_size", 1),
                    processing_kwargs=kwargs.get("processing_kwargs"),
                )
        finally:
            hook.remove()

        embeddings = [vector.float()[:dimensions] for vector in outputs]
        if kwargs["normalize_embeddings"]:
            embeddings = [
                torch.nn.functional.normalize(vector, p=2, dim=0)
                for vector in embeddings
            ]
        return embeddings, tokens, None
