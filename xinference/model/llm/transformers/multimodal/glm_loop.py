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
from typing import Dict, List, Optional, Tuple, Union

import torch

from ....utils import virtual_env_allows_missing_engine
from ...llm_family import LLMFamilyV2, LLMSpecV1, register_transformer
from ...utils import _decode_image
from ..core import register_non_default_model
from .glm4_1v import Glm4_1VModel


def _glm54_runtime_error() -> Optional[str]:
    try:
        from transformers import GlmLoopForConditionalGeneration  # noqa: F401
    except (ImportError, RuntimeError, OSError) as exc:
        return (
            "GLM-5.4 requires Transformers with GlmLoopForConditionalGeneration. "
            f"Enable the model virtual environment or install a compatible build. {exc}"
        )
    return None


@register_transformer
@register_non_default_model("GlmLoopForConditionalGeneration")
class GlmLoopModel(Glm4_1VModel):
    @classmethod
    def match_json(
        cls, model_family: LLMFamilyV2, model_spec: LLMSpecV1, quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if not model_family.has_architecture("GlmLoopForConditionalGeneration"):
            return False, "Expected a GLM Loop checkpoint"
        if model_spec.model_format != "pytorch" or quantization not in (None, "none"):
            return False, "GLM-5.4 Transformers requires the BF16 checkpoint"
        if not virtual_env_allows_missing_engine():
            error = _glm54_runtime_error()
            if error:
                return False, error
        return True

    @classmethod
    def validate_launch(cls, llm_family: LLMFamilyV2) -> None:
        if not virtual_env_allows_missing_engine():
            error = _glm54_runtime_error()
            if error:
                raise ValueError(error)

    def load(self) -> None:
        error = _glm54_runtime_error()
        if error:
            raise ValueError(error)
        super().load()

    def build_inputs_from_messages(self, messages: List[Dict], generate_config: Dict):
        # AutoProcessor renders directly, bypassing ChatModelMixin.get_full_context.
        kwargs = self._get_chat_template_kwargs_from_generate_config(generate_config)
        if kwargs and isinstance(kwargs.get("reasoning_content"), bool):
            kwargs.pop("reasoning_content")
            generate_config = {**generate_config, "chat_template_kwargs": kwargs}
        return super().build_inputs_from_messages(messages, generate_config)

    def _should_use_batching(self) -> bool:
        # Recurrent layers need separate KV state on each pass.
        return False

    def load_multimodal_model(self) -> None:
        from transformers import GlmLoopForConditionalGeneration

        self._model = GlmLoopForConditionalGeneration.from_pretrained(
            self.model_path, device_map="auto", dtype=torch.bfloat16
        ).eval()
        self._device = self._model.device

    @staticmethod
    def _get_processed_msgs(messages: List[Dict]) -> List[Dict]:
        # Keep interleaved image/text order and assistant tool-call history.
        result = []
        for message in GlmLoopModel._normalize_tool_call_arguments_to_dict(messages):
            content = message.get("content")
            if isinstance(content, list):
                content = [
                    (
                        {
                            "type": "image",
                            "image": _decode_image(part["image_url"]["url"]),
                        }
                        if part.get("type") == "image_url"
                        else part
                    )
                    for part in content
                ]
            result.append({**message, "content": content or ""})
        return result
