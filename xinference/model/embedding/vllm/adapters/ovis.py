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
from typing import Any, List, Tuple, Type

from jinja2.exceptions import TemplateError
from packaging.version import Version
from urllib3.exceptions import HTTPError

from .....core.exceptions import InvalidModelRequestError
from ....llm.media import materialize_messages_media, media_workspace
from ...multimodal import EmbeddingInput, normalize_embedding_inputs
from ...ovis_vl import validate_ovis_dimensions
from ..chat import build_chat_embedding_inputs, load_chat_media
from .base import SyncVLLMEmbeddingAdapter


class OvisVLAdapter(SyncVLLMEmbeddingAdapter):
    minimum_version = "0.34.0"
    model_label = "Ovis-VL-Embedding"
    accepts_other_prefixes = True

    def load_sync(self, llm_cls: Type[Any], version: Version) -> Any:
        self.check_runtime_version(version)
        from vllm.config import PoolerConfig

        # The top-level repository contains Sentence Transformers metadata.
        # The base model, its tokenizer and the embedding template live here.
        model_path = os.path.join(self.engine._model_path, "model")
        with open(
            os.path.join(model_path, "sentence_bert_config.json"), encoding="utf-8"
        ) as config_file:
            config = json.load(config_file)
        self._chat_template = config["processing_kwargs"]["chat_template"][
            "chat_template"
        ]
        with open(
            os.path.join(self.engine._model_path, "config_sentence_transformers.json"),
            encoding="utf-8",
        ) as config_file:
            config = json.load(config_file)
        self._prompts = config["prompts"]
        self._default_prompt_name = config["default_prompt_name"]

        self.engine._kwargs.setdefault("gpu_memory_utilization", 0.6)
        self.engine._kwargs.setdefault(
            "max_model_len", min(self.engine.model_family.max_tokens, 16384)
        )
        # The checkpoint's video limits produce a dummy profile much larger
        # than the serving context.
        self.engine._kwargs.setdefault("skip_mm_profiling", True)
        self.engine._kwargs.update(
            runner="pooling",
            convert="embed",
            pooler_config=PoolerConfig(seq_pooling_type="LAST", use_activation=True),
        )
        return llm_cls(model=model_path, **self.engine._kwargs)

    def pooling_options(self, **kwargs: Any) -> Tuple[None, bool]:
        dimensions = kwargs.get("dimensions")
        validate_ovis_dimensions(dimensions, self.engine.model_family.dimensions)
        if kwargs.get("return_sparse", False):
            raise InvalidModelRequestError(
                "Ovis-VL-Embedding does not support sparse embeddings."
            )
        # An explicit native dimension is a no-op for non-Matryoshka models.
        return None, True

    def encode(
        self, inputs: EmbeddingInput, pool_params: Any, **kwargs: Any
    ) -> List[Any]:
        from vllm.multimodal.utils import fetch_image, fetch_video

        assert self.engine._model is not None
        assert self._chat_template is not None

        prompt = kwargs.get("prompt")
        if prompt is None:
            prompt_name = kwargs.get("prompt_name") or self._default_prompt_name
            if not isinstance(prompt_name, str) or prompt_name not in self._prompts:
                raise InvalidModelRequestError(
                    f"Unknown Ovis-VL-Embedding prompt name: {prompt_name!r}"
                )
            prompt = self._prompts[prompt_name]
        if not isinstance(prompt, str):
            raise InvalidModelRequestError("Ovis-VL-Embedding prompt must be a string.")

        def load_video(url: str) -> Any:
            # Decode all frames so the checkpoint's processor can sample at
            # its configured FPS.
            return fetch_video(url, video_io_kwargs={"num_frames": -1})

        try:
            messages_batch = normalize_embedding_inputs(
                inputs, model_name=self.engine.model_family.model_name
            )
            if prompt:
                instruction = {
                    "role": "system",
                    "content": [{"type": "text", "text": prompt}],
                }
                messages_batch = [
                    [instruction, *messages] for messages in messages_batch
                ]
            with media_workspace() as workspace:
                for messages in messages_batch:
                    materialize_messages_media(messages, workspace)
                vllm_inputs = build_chat_embedding_inputs(
                    messages_batch,
                    self.engine._tokenizer,
                    self._chat_template,
                    {
                        "image": lambda value: load_chat_media(
                            value, "image", fetch_image, model_label="Ovis-VL-Embedding"
                        ),
                        "video": lambda value: load_chat_media(
                            value, "video", load_video, model_label="Ovis-VL-Embedding"
                        ),
                    },
                    # An iterable MediaWithBytes must stay wrapped to preserve
                    # the sampled video's metadata in vLLM.
                    batched_modalities=("video",),
                )
        except (HTTPError, OSError, TemplateError, TypeError, ValueError) as exc:
            raise InvalidModelRequestError(
                f"Ovis-VL-Embedding could not process the input: {exc}"
            ) from exc
        for item in vllm_inputs:
            if "video" in item.get("multi_modal_data", {}):
                item["mm_processor_kwargs"] = {"do_sample_frames": True}
        return self.engine._embed_sync(vllm_inputs, pooling_params=pool_params)
