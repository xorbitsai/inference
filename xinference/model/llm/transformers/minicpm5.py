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
from typing import List, Optional, Tuple, Union

from packaging.version import Version

from ....types import PytorchModelConfig
from ...scheduler.request import InferenceRequest
from ..llm_family import (
    MINICPM5_MOE_ARCHITECTURE,
    LLMFamilyV2,
    LLMSpecV1,
    register_transformer,
)
from .core import PytorchChatModel, register_non_default_model
from .utils import _IncrementalDecoder

MINICPM5_MOE_MIN_TRANSFORMERS_VERSION = Version("5.25.0")
_TOOL_TAGS = {"<function", "</function>", "<param", "</param>"}


@register_transformer
@register_non_default_model(MINICPM5_MOE_ARCHITECTURE)
class MiniCPM5MoEChatModel(PytorchChatModel):
    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        result = super().check_lib()
        if result is not True:
            return result

        import transformers

        if Version(transformers.__version__) < MINICPM5_MOE_MIN_TRANSFORMERS_VERSION:
            return (
                False,
                f"MiniCPM5 MoE requires transformers>={MINICPM5_MOE_MIN_TRANSFORMERS_VERSION}",
            )
        return True

    @classmethod
    def match_json(
        cls, model_family: LLMFamilyV2, model_spec: LLMSpecV1, quantization: str
    ) -> Union[bool, Tuple[bool, str]]:
        if not model_family.has_architecture(MINICPM5_MOE_ARCHITECTURE):
            return (
                False,
                "MiniCPM5 MoE requires the MiniCPM5MoEForCausalLM architecture",
            )
        if model_spec.model_format != "pytorch" or quantization != "none":
            return False, "MiniCPM5 MoE requires unquantized PyTorch weights"
        if "chat" not in model_family.model_ability:
            return False, "MiniCPM5 MoE requires chat ability"
        return True

    def load(self) -> None:
        result = self.check_lib()
        if isinstance(result, tuple):
            raise ImportError(result[1])
        super().load()
        self._special_token_ids_to_skip_for_tools = {
            token_id
            for token_id, token in self._tokenizer.added_tokens_decoder.items()
            if token.special and token.content not in _TOOL_TAGS
        }

    def _sanitize_model_config(
        self, pytorch_model_config: Optional[PytorchModelConfig]
    ) -> PytorchModelConfig:
        config = super()._sanitize_model_config(pytorch_model_config)
        config.setdefault("enable_thinking", True)
        config.setdefault("torch_dtype", "auto")
        return config

    def prepare_batch_inference(self, req_list: List[InferenceRequest]) -> None:
        super().prepare_batch_inference(req_list)
        for req in req_list:
            if req.tools and req.decoder is None:
                # The checkpoint marks the function and parameter tags as
                # special tokens. Keep them until the tool parser runs.
                req.decoder = _IncrementalDecoder(
                    self._tokenizer, self._special_token_ids_to_skip_for_tools
                )

    def handle_chat_result_streaming(self, req: InferenceRequest) -> None:
        super().handle_chat_result_streaming(req)
        if not req.tools:
            return

        previous_texts = req.extra_kwargs.setdefault("previous_tool_texts", [""])
        tool_state = req.extra_kwargs.setdefault("tool_call_state", {})
        results = []
        for chunk in req.completion:
            if not chunk["choices"]:
                results.append(chunk)
                continue
            reasoning, content = self._split_reasoning_tool_chunk(chunk)
            if reasoning is not None:
                results.append(reasoning)
            if content is not None:
                parsed = self._post_process_completion_chunk(
                    self.model_family,
                    self.model_uid,
                    content,
                    previous_texts=previous_texts,
                    tool_call_state=tool_state,
                    tools=req.tools,
                )
                if parsed is not None:
                    results.append(parsed)
        req.completion = results
