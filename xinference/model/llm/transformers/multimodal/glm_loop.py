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
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from .....core.exceptions import InvalidModelRequestError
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
        if "vision" not in model_family.model_ability:
            return False, "GLM-5.4 Transformers requires vision capability"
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

    def build_generate_kwargs(self, generate_config: Dict) -> Dict[str, Any]:
        # Leave unspecified sampling parameters to the checkpoint.
        kwargs: Dict[str, Any] = {
            "max_new_tokens": generate_config.get("max_tokens") or 512
        }
        if generate_config.get("repetition_penalty") is not None:
            kwargs["repetition_penalty"] = generate_config["repetition_penalty"]
        kwargs["do_sample"] = (
            generate_config.get("temperature") != 0
            and generate_config.get("do_sample") is not False
        )
        if kwargs["do_sample"]:
            for key in ("temperature", "top_p", "top_k"):
                if generate_config.get(key) is not None:
                    kwargs[key] = generate_config[key]
        return kwargs

    def build_direct_chat_result(self, messages, generate_config=None):
        # Disable tools before both prompt rendering and response parsing.
        if generate_config and generate_config.get("tool_choice") == "none":
            generate_config = generate_config.copy()
            generate_config.pop("tools", None)
            context = self._get_chat_template_kwargs_from_generate_config(
                generate_config
            )
            if context and "tools" in context:
                del context["tools"]
                generate_config["chat_template_kwargs"] = context
        return super().build_direct_chat_result(messages, generate_config)

    def build_inputs_from_messages(self, messages: List[Dict], generate_config: Dict):
        # AutoProcessor renders directly, bypassing ChatModelMixin.get_full_context.
        kwargs = self._get_chat_template_kwargs_from_generate_config(generate_config)
        if (
            kwargs
            and "reasoning_content" in kwargs
            and not isinstance(kwargs["reasoning_content"], str)
        ):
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
                parts = []
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and isinstance(part.get("text"), str)
                    ):
                        parts.append({"type": "text", "text": part["text"]})
                    elif (
                        isinstance(part, dict)
                        and part.get("type") == "image_url"
                        and isinstance(part.get("image_url"), dict)
                        and isinstance(part["image_url"].get("url"), str)
                    ):
                        parts.append(
                            {
                                "type": "image",
                                "image": _decode_image(part["image_url"]["url"]),
                            }
                        )
                    else:
                        raise InvalidModelRequestError(
                            "GLM-5.4 Transformers requires text or image_url content parts"
                        )
                content = parts
            result.append({**message, "content": content or ""})
        return result
