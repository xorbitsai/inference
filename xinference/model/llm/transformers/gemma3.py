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
from typing import Dict, List, Tuple, Union

from ...scheduler.request import InferenceRequest
from ..llm_family import LLMFamilyV2, LLMSpecV1, register_transformer
from .core import PytorchChatModel, register_non_default_model
from .utils import pad_prefill_tokens

logger = logging.getLogger(__name__)


@register_transformer
@register_non_default_model("Gemma3ForCausalLM")
class Gemma3TextChatModel(PytorchChatModel):
    GEMMA3_ARCHITECTURES = {"Gemma3ForCausalLM"}

    @classmethod
    def match_json(
        cls, model_family: "LLMFamilyV2", model_spec: "LLMSpecV1", quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if model_spec.model_format not in ["pytorch", "gptq", "awq", "bnb", "fp4"]:
            return (
                False,
                "Gemma3 transformer supports pytorch/gptq/awq/bnb/fp4 formats only",
            )
        if not model_family.has_architecture(*cls.GEMMA3_ARCHITECTURES):
            return (
                False,
                f"Model architectures {model_family.architectures} are not Gemma-3-1B-it",
            )
        return True

    def _load_model(self, **kwargs):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=kwargs["trust_remote_code"],
            revision=kwargs["revision"],
        )
        kwargs["torch_dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            **kwargs,
        )
        self._device = model.device
        return model, tokenizer

    def _get_full_prompt(self, messages: List[Dict], tools, generate_config: dict):
        # Token ids, as encoding the rendered text would add a second BOS token.
        return self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )

    def build_prompt_token_ids(
        self, prompts: List, req_list: List[InferenceRequest]
    ) -> List[List[int]]:
        # Completion requests keep their plain text prompt.
        return [
            self._tokenizer(prompt).input_ids if isinstance(prompt, str) else prompt
            for prompt in prompts
        ]

    def build_prefill_inputs(self, prompts: List, req_list: List[InferenceRequest]):
        import torch

        token_ids = self.build_prompt_token_ids(prompts, req_list)
        return torch.as_tensor(
            pad_prefill_tokens(token_ids, self.get_context_len(), req_list),
            device=self._device,
        )
