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

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type

import torch

from .....core.exceptions import InvalidModelRequestError
from .....device_utils import get_available_device
from ....utils import virtual_env_allows_missing_engine
from ... import nemotron
from ...core import EmbeddingSpecV1
from ...multimodal import EmbeddingInput
from .base import EncodedEmbeddings, EngineMatch, SentenceTransformerAdapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


_SENTENCE_TRANSFORMERS_PROCESSOR_OPTION_GROUPS = (
    "audio",
    "chat_template",
    "common",
    "image",
    "text",
    "video",
)


class NemotronAdapter(SentenceTransformerAdapter):
    @staticmethod
    def match_spec(model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if (
            model_name not in nemotron.MODEL_NAMES
            or model_spec.model_format != "pytorch"
        ):
            return False
        if model_name.endswith("NVFP4"):
            return (
                False,
                "Nemotron 3.5 Embed NVFP4 requires vLLM and NVFP4-capable GPUs.",
            )
        return (
            True
            if virtual_env_allows_missing_engine()
            else nemotron.check_dependencies("sentence_transformers", model_name)
        )

    def check_runtime(self) -> None:
        dependencies = nemotron.check_dependencies("sentence_transformers")
        if isinstance(dependencies, tuple):
            raise ImportError(dependencies[1])

    def validate_launch_options(self) -> None:
        self.validate_request_dimensions(self.engine._kwargs.get("dimensions"))

    def validate_request_dimensions(self, dimensions: Optional[int]) -> None:
        nemotron.validate_dimensions(dimensions, self.engine.model_family.dimensions)

    def load(self, model_cls: Type["SentenceTransformer"]) -> None:
        from sentence_transformers.models import Normalize

        engine = self.engine
        engine._device = engine._device or get_available_device()
        model_kwargs = dict(engine._kwargs.get("model_kwargs", {}))
        model_kwargs.setdefault("dtype", engine._kwargs.get("torch_dtype", "auto"))
        model = model_cls(
            engine._model_path, device=engine._device, model_kwargs=model_kwargs
        )
        engine._model = model
        # Leave pooled vectors raw so the adapter can truncate dimensions
        # and then apply the caller's normalization option.
        if isinstance(model[-1], Normalize):
            del model[-1]
        model.max_seq_length = engine.model_family.max_tokens

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        """Keep native request options for validation and normalization in encode."""

    def _validate_request_options(self, kwargs: Dict[str, Any]) -> Optional[int]:
        dimensions = nemotron.validate_common_request_options(
            kwargs,
            self.engine._kwargs.get("dimensions"),
            self.engine.model_family.dimensions,
        )
        processing_kwargs = kwargs.get("processing_kwargs")
        if processing_kwargs:
            nemotron._validate_processor_option_groups(
                processing_kwargs,
                _SENTENCE_TRANSFORMERS_PROCESSOR_OPTION_GROUPS,
                "processing_kwargs",
            )
            for group in ("image", "common"):
                nemotron._validate_resample(
                    processing_kwargs.get(group, {}), f"processing_kwargs.{group}"
                )
            # Sentence Transformers forwards template options to Transformers.
            nemotron._validate_transformers_processor_options(
                processing_kwargs.get("chat_template", {}),
                "processing_kwargs.chat_template",
            )
        return dimensions

    def _validate_image_normalization(
        self, samples: List[Dict[str, Any]], options: Optional[Dict[str, Any]]
    ) -> None:
        if not options or not any("image" in sample for sample in samples):
            return
        model = self.engine._model
        assert model is not None
        module = model[0]
        processor = module.processor
        defaults = module.processing_kwargs or {}
        common = nemotron._normalization_options(
            defaults.get("common", {}), options.get("common", {})
        )
        image = nemotron._normalization_options(
            defaults.get("image", {}), options.get("image", {})
        )
        template_options = options.get("chat_template", {})
        # Sentence Transformers consumes these options before forwarding the template kwargs.
        template_options = {
            key: value
            for key, value in template_options.items()
            if key
            not in {
                "padding",
                "truncation",
                "max_length",
                "return_tensors",
                "restore_suffix",
            }
        }
        image_options = nemotron._chat_template_image_options(
            processor,
            template_options,
            {"common_kwargs": common, "images_kwargs": image},
        )
        enabled = getattr(
            getattr(processor, "image_processor", None), "do_normalize", True
        )
        nemotron._validate_normalization_values(image_options, enabled)

    def prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        # Validate before grouping so numeric and boolean options stay isolated.
        self._validate_request_options(kwargs)
        return nemotron.prepare_batch_images(
            sentences, kwargs, self._validate_image_normalization
        )

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        samples, prefix = nemotron.normalize_inputs(sentences, **kwargs)
        dimensions = self._validate_request_options(kwargs)
        self._validate_image_normalization(samples, kwargs.get("processing_kwargs"))
        nemotron._prepare_images(samples)
        if not samples:
            return [], 0, []
        vectors, counts = self._encode_samples(samples, prefix, **kwargs)
        embeddings = [vector.float()[:dimensions] for vector in vectors]
        if kwargs.get("normalize_embeddings", kwargs.get("normalize_embedding", True)):
            embeddings = [
                torch.nn.functional.normalize(vector, p=2, dim=0)
                for vector in embeddings
            ]
        return embeddings, sum(counts), counts

    def _encode_samples(
        self, samples: List[Dict[str, Any]], prefix: str, **kwargs: Any
    ):
        loaded_model = self.engine._model
        assert loaded_model is not None
        model = loaded_model
        vectors: List[torch.Tensor] = []
        counts: List[int] = []
        processing_kwargs = kwargs.get("processing_kwargs")
        template_options = (processing_kwargs or {}).get("chat_template", {})
        forward_started = False

        def count_tokens(module: Any, args: Tuple[Any, ...]) -> None:
            nonlocal forward_started
            forward_started = True
            mask = args[0].get("attention_mask")
            if not isinstance(mask, torch.Tensor):
                raise InvalidModelRequestError(
                    "Nemotron 3.5 Embed requires a PyTorch attention mask. "
                    "Use return_attention_mask=True and return_tensors='pt'."
                )
            nemotron.validate_context_length(
                mask.shape[-1], self.engine.model_family.max_tokens
            )
            if template_options.get("chat_template") is not None and "image" in sample:
                nemotron._validate_template_image_tokens(args[0], model[0].model.config)
            counts.append(int(mask.sum().item()))

        hook = model.register_forward_pre_hook(count_tokens)
        try:
            # The model card uses batch_size=1 for mixed image/text documents.
            # Each forward then supplies the exact token count for its input.
            for sample in samples:
                forward_started = False
                try:
                    with torch.inference_mode():
                        vector = model.encode(
                            [sample],
                            prompt_name="query" if prefix == "query:" else "document",
                            batch_size=1,
                            convert_to_tensor=True,
                            convert_to_numpy=False,
                            show_progress_bar=False,
                            processing_kwargs=processing_kwargs,
                        )
                except Exception as exc:
                    # encode() includes inference as well as preprocessing.
                    if not forward_started and processing_kwargs:
                        error = nemotron._request_processing_error(
                            exc, template_options.get("chat_template")
                        )
                        if error is not None:
                            raise error from exc
                    raise
                vectors.append(vector[0])
        finally:
            hook.remove()
        return vectors, counts
