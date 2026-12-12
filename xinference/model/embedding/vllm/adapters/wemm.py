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

from typing import Any, List

from ...core import EmbeddingSpecV1
from ...wemm import WeMMInput, normalize_wemm_inputs
from ...wemm_omni import is_wemm_omni_model
from ..chat import (
    build_chat_embedding_inputs,
    load_chat_media,
    load_embedding_chat_template,
)
from .base import EngineMatch, SyncVLLMEmbeddingAdapter


class WeMMAdapter(SyncVLLMEmbeddingAdapter):
    minimum_version = "0.27.0"
    model_label = "WeMM-Embedding"

    @classmethod
    def match_spec(cls, model_name: str, model_spec: EmbeddingSpecV1) -> EngineMatch:
        if is_wemm_omni_model(model_name):
            return False
        return super().match_spec(model_name, model_spec)

    def configure_sync(self) -> None:
        self._chat_template = load_embedding_chat_template(
            self.engine._model_path, "WeMM-Embedding"
        )
        self.engine._kwargs.setdefault("gpu_memory_utilization", 0.6)

    def encode(self, inputs: WeMMInput, pool_params: Any, **kwargs: Any) -> List[Any]:
        messages_batch = normalize_wemm_inputs(inputs)
        from vllm.multimodal.utils import fetch_image, fetch_video

        assert self.engine._model is not None
        assert self._chat_template is not None

        prompts = build_chat_embedding_inputs(
            messages_batch,
            self.engine._tokenizer,
            self._chat_template,
            {
                "image": lambda value: load_chat_media(
                    value, "image", fetch_image, model_label="WeMM-Embedding"
                ),
                "video": lambda value: load_chat_media(
                    value, "video", fetch_video, model_label="WeMM-Embedding"
                ),
            },
        )
        return self.engine._embed_sync(prompts, pooling_params=pool_params)
