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
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from packaging.version import Version
from urllib3.exceptions import HTTPError

from ....core.exceptions import InvalidModelRequestError
from ....types import Embedding, EmbeddingData, EmbeddingUsage
from ...batch import BatchMixin
from ...llm.media import materialize_messages_media, media_workspace
from ...utils import (
    check_dependency_available,
    select_device,
    virtual_env_allows_missing_engine,
)
from ..core import EmbeddingModel, EmbeddingModelFamilyV2, EmbeddingSpecV1
from ..multimodal import ensure_qwen_video_reader, normalize_embedding_inputs

OVIS_OMNI_MODEL_NAME = "Ovis-Omni-Embedding-3B"


class OvisOmniEmbeddingModel(EmbeddingModel, BatchMixin):
    replica_autoscaling = "batch"
    _decodes_token_arrays = True
    _device: Optional[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        EmbeddingModel.__init__(self, *args, **kwargs)
        BatchMixin.__init__(self, self.create_embedding, **kwargs)  # type: ignore
        if self.batch_size < 1:
            raise InvalidModelRequestError("batch_size must be positive.")
        self._validate_dimensions(self._kwargs.get("dimensions"))

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        for module_name, distribution, minimum in (
            ("transformers", "transformers", "5.13.1"),
            ("qwen_omni_utils", "qwen-omni-utils", "0.0.9"),
        ):
            dependency = check_dependency_available(module_name, distribution)
            if dependency is not True:
                return dependency
            try:
                installed = version(distribution)
            except PackageNotFoundError:
                return False, f"Cannot determine the installed {distribution} version."
            if Version(installed) < Version(minimum):
                return (
                    False,
                    f"{OVIS_OMNI_MODEL_NAME} requires {distribution}>={minimum}, "
                    f"current: {installed}",
                )
        return True

    @classmethod
    def match_json(
        cls,
        model_family: EmbeddingModelFamilyV2,
        model_spec: EmbeddingSpecV1,
        quantization: str,
    ) -> Union[bool, Tuple[bool, str]]:
        if model_family.model_name != OVIS_OMNI_MODEL_NAME:
            return False
        if model_spec.model_format != "pytorch" or quantization != "none":
            return (
                False,
                f"{OVIS_OMNI_MODEL_NAME} requires unquantized PyTorch weights.",
            )
        return True if virtual_env_allows_missing_engine() else cls.check_lib()

    def load(self) -> None:
        dependency = self.check_lib()
        if dependency is not True:
            raise ImportError(dependency[1])  # type: ignore[index]
        import torch
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerConfig,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        class EmbeddingThinker(Qwen2_5OmniThinkerForConditionalGeneration):
            _keys_to_ignore_on_load_unexpected = [
                r"^(thinker\.)?lm_head\.",
                r"^(talker|token2wav)\.",
            ]

            def __init__(self, config: Any) -> None:
                super().__init__(config)
                # Keep the native multimodal forward path without its vocab projection.
                self.lm_head = torch.nn.Identity()

        # The released snapshot stores the actual checkpoint under model/.
        model_path = Path(self._model_path)
        if (model_path / "model" / "config.json").is_file():
            model_path = model_path / "model"
        self._device = select_device(self._device or "auto")
        self._processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        self._tokenizer = self._processor.tokenizer
        with (model_path / "config.json").open(encoding="utf-8") as file:
            config_data = json.load(file)
        config = Qwen2_5OmniThinkerConfig.from_dict(
            config_data.get("thinker_config", config_data)
        )
        model_kwargs = dict(self._kwargs.get("model_kwargs", {}))
        model_kwargs.setdefault("dtype", self._kwargs.get("torch_dtype", "auto"))
        model_kwargs.setdefault("device_map", self._device)
        model, loading_info = EmbeddingThinker.from_pretrained(
            model_path, config=config, output_loading_info=True, **model_kwargs
        )
        if loading_info["missing_keys"]:
            raise ValueError(
                f"Incomplete {OVIS_OMNI_MODEL_NAME} Thinker checkpoint. "
                f"Missing keys: {loading_info['missing_keys']}"
            )
        self._model = model.eval()

    def _validate_dimensions(self, dimensions: Optional[int]) -> None:
        if dimensions is not None and (
            type(dimensions) is not int or dimensions != self.model_family.dimensions
        ):
            raise InvalidModelRequestError(
                f"{OVIS_OMNI_MODEL_NAME} returns vectors with "
                f"{self.model_family.dimensions} dimensions."
            )

    def _prepare_batch_inputs(self, sentences: List[Any], **kwargs: Any) -> List[Any]:
        self._validate_dimensions(kwargs.get("dimensions"))
        return sentences

    def _process_inputs(self, messages: List[List[Dict[str, Any]]]):
        import torch
        from qwen_omni_utils import process_mm_info
        from qwen_omni_utils.v2_5 import vision_process

        ensure_qwen_video_reader(vision_process)
        # Resolve untrusted media with Xinference's bounded fetcher before
        # passing it to Qwen's decoders. Keep the rendered chat order intact.
        with media_workspace() as workspace:
            for sample in messages:
                materialize_messages_media(sample, workspace)
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            audio, images, videos, video_kwargs = process_mm_info(
                messages, use_audio_in_video=False, return_video_kwargs=True
            )
            inputs = self._processor(
                text=text,
                audio=audio,
                images=images,
                videos=videos,
                padding=True,
                return_tensors="pt",
            )
        if videos is not None:
            # Qwen's processor uses a shared default FPS. Restore each video's
            # sampling interval for the Thinker's temporal position embeddings.
            patch_size = self._processor.video_processor.temporal_patch_size
            inputs["video_second_per_grid"] = torch.tensor(
                [patch_size / fps for fps in video_kwargs["fps"]]
            )
        return inputs

    def _create_embedding(self, sentences: Any, **kwargs: Any) -> Embedding:
        import torch

        self._validate_dimensions(kwargs.get("dimensions"))
        sentences = self._fix_langchain_openai_inputs(sentences)
        try:
            messages = normalize_embedding_inputs(
                sentences, model_name=OVIS_OMNI_MODEL_NAME, allow_audio=True
            )
        except (TypeError, ValueError) as exc:
            raise InvalidModelRequestError(str(exc)) from exc

        data: List[EmbeddingData] = []
        token_counts: List[int] = []
        for start in range(0, len(messages), self.batch_size):
            batch = messages[start : start + self.batch_size]
            try:
                inputs = self._process_inputs(batch)
            except (
                AssertionError,
                HTTPError,
                OSError,
                StopIteration,
                TypeError,
                ValueError,
            ) as exc:
                raise InvalidModelRequestError(
                    f"{OVIS_OMNI_MODEL_NAME} could not process the input: {exc}"
                ) from exc
            counts = inputs.attention_mask.sum(dim=-1).tolist()
            max_tokens = max(counts)
            if max_tokens > self.model_family.max_tokens:
                raise InvalidModelRequestError(
                    f"Input has {max_tokens} tokens, exceeding "
                    f"{OVIS_OMNI_MODEL_NAME}'s {self.model_family.max_tokens}-token context."
                )
            assert self._model is not None
            inputs = inputs.to(device=self._model.device)
            with torch.inference_mode():
                # Identity in place of lm_head exposes the final hidden states
                # through the Thinker's output without retaining earlier layers.
                hidden = self._model(**inputs, use_cache=False).logits
                mask = inputs.attention_mask.to(hidden.device).bool()
                positions = torch.arange(hidden.shape[1], device=hidden.device)
                last = positions.masked_fill(~mask, -1).amax(dim=-1)
                pooled = hidden[torch.arange(len(batch), device=hidden.device), last]
                vectors = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            for index, vector in enumerate(vectors.tolist(), start):
                data.append(
                    EmbeddingData(index=index, object="embedding", embedding=vector)
                )
            token_counts.extend(counts)

        tokens = sum(token_counts)
        self._clean_cache_if_needed(tokens)
        return self._with_token_counts(
            Embedding(
                object="list",
                model=kwargs.get("model_uid"),
                model_replica=self._model_uid,
                data=data,
                usage=EmbeddingUsage(prompt_tokens=tokens, total_tokens=tokens),
            ),
            token_counts,
        )
