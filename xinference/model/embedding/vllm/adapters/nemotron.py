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
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import virtual_env_allows_missing_engine
from ... import nemotron
from ...core import EmbeddingModelFamilyV2, EmbeddingSpecV1
from ..core import VLLMEmbeddingModel
from .base import EncodedEmbeddings, EngineMatch, VLLMEmbeddingAdapter


class NemotronAdapter(VLLMEmbeddingAdapter):
    native_pooling = False
    truncate_context = False

    @classmethod
    def match_spec(cls, model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if (
            model_name not in nemotron.MODEL_NAMES
            or model_spec.model_format != "pytorch"
        ):
            return False
        return (
            True
            if virtual_env_allows_missing_engine()
            else cls.check_dependencies(model_name)
        )

    @staticmethod
    def check_dependencies(model_name: Optional[str] = None) -> EngineMatch:
        return nemotron.check_dependencies("vllm", model_name)

    def load(self) -> None:
        dependencies = self.check_dependencies(self.engine.model_family.model_name)
        if isinstance(dependencies, tuple):
            raise ImportError(dependencies[1])
        # Xinference loads models in a thread pool. Forking that thread can
        # inherit locked PyTorch/OpenMP state and hang while cloning weights.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoProcessor
        from vllm import LLM
        from vllm.config import PoolerConfig

        nemotron.validate_dimensions(
            self.engine._kwargs.get("dimensions"), self.engine.model_family.dimensions
        )
        options = dict(self.engine._kwargs)
        for key in ("batch_size", "batch_interval", "dimensions"):
            options.pop(key, None)
        options.setdefault("runner", "pooling")
        options.setdefault("max_model_len", self.engine.model_family.max_tokens)
        options.setdefault(
            "pooler_config",
            PoolerConfig(task="embed", pooling_type="MEAN", use_activation=True),
        )
        if self.engine.model_family.model_name.endswith("NVFP4"):
            options.setdefault("compilation_config", {"compile_mm_encoder": True})
        self._processor = AutoProcessor.from_pretrained(self.engine._model_path)
        self.engine._model = LLM(model=self.engine._model_path, **options)
        self.engine._finish_pooling_load()

    def _validate_request_options(self, kwargs: Dict[str, Any]) -> Optional[int]:
        dimensions = nemotron.validate_common_request_options(
            kwargs,
            self.engine._kwargs.get("dimensions"),
            self.engine.model_family.dimensions,
        )
        processing_kwargs = kwargs.get("processing_kwargs")
        if processing_kwargs:
            nemotron._validate_transformers_processor_options(
                processing_kwargs, "processing_kwargs"
            )
        return dimensions

    def _validate_image_normalization(
        self, samples: List[Dict[str, Any]], options: Optional[Dict[str, Any]]
    ) -> None:
        if not options or not any("image" in sample for sample in samples):
            return
        processor = self._processor
        from vllm.multimodal.processing.context import InputProcessingContext

        context = InputProcessingContext(
            model_config=self.engine._model.model_config,
            tokenizer=self.engine._tokenizer,
        )
        image_options = nemotron._transformers_image_options(
            context.get_merged_mm_kwargs(
                options,
                supported_mm_processor_kwargs={
                    "images_kwargs": set(nemotron._IMAGE_NORMALIZATION_KEYS)
                },
            )
        )
        enabled = getattr(
            getattr(processor, "image_processor", None), "do_normalize", True
        )
        nemotron._validate_normalization_values(image_options, enabled)

    def prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        # Validate before grouping: Python treats True and 1 as equal batch keys.
        self._validate_request_options(kwargs)
        return nemotron.prepare_batch_images(
            sentences, kwargs, self._validate_image_normalization
        )

    def embed(self, inputs: Any, **kwargs: Any) -> EncodedEmbeddings:
        inputs = self.engine._fix_langchain_openai_inputs(inputs)
        samples, prefix = nemotron.normalize_inputs(inputs, **kwargs)
        dimensions = self._validate_request_options(kwargs)
        self._validate_image_normalization(samples, kwargs.get("processing_kwargs"))
        nemotron._prepare_images(samples)
        if not samples:
            return [], []
        vectors, counts = self._encode_samples(samples, prefix, **kwargs)
        return nemotron.finalize_embeddings(vectors, dimensions, **kwargs), counts

    def _encode_samples(
        self, samples: List[Dict[str, Any]], prefix: str, **kwargs: Any
    ) -> Tuple[List[torch.Tensor], List[int]]:
        from vllm import PoolingParams
        from vllm.exceptions import VLLMValidationError

        processing_kwargs = kwargs.get("processing_kwargs")
        prompts = []
        for sample in samples:
            prompt = {
                "prompt": self._processor.apply_chat_template(
                    nemotron.make_messages(sample, prefix), tokenize=False
                )
            }
            if "image" in sample:
                prompt["multi_modal_data"] = {"image": sample["image"]}
            if processing_kwargs:
                prompt["mm_processor_kwargs"] = processing_kwargs
            prompts.append(prompt)
        try:
            outputs = self.engine._embed_sync(
                prompts,
                pooling_params=PoolingParams(use_activation=False),
                tokenization_kwargs={"add_special_tokens": False},
            )
        except VLLMValidationError as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        except ValueError as exc:
            processor_error = (
                nemotron._unwrap_vllm_processor_error(exc)
                if processing_kwargs
                else None
            )
            if processor_error is not None:
                error = nemotron._request_processing_error(processor_error, None)
                # The caller can only retry if the failed batch left no queued work.
                if (
                    error is not None
                    and not self.engine._model.llm_engine.has_unfinished_requests()
                ):
                    raise error from exc
            raise
        return (
            [torch.tensor(output.outputs.embedding) for output in outputs],
            [len(output.prompt_token_ids) for output in outputs],
        )


class VLLMNemotronEmbeddingModel(VLLMEmbeddingModel):
    # The actor reads autoscaling mode from the registered engine class.
    replica_autoscaling = "batch"
    engine = "vllm"

    @cached_property
    def _adapter(self) -> NemotronAdapter:
        return NemotronAdapter(self)

    @classmethod
    def check_lib(cls, model_name: Optional[str] = None) -> EngineMatch:
        return NemotronAdapter.check_dependencies(model_name)

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> EngineMatch:
        return NemotronAdapter.match_spec(model_family.model_name, model_spec)
