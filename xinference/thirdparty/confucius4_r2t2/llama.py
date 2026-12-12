# coding=utf-8
# Copyright 2026 The NetEase Youdao team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Native streaming subset of Youdao r2t2_llama, adapted for Xinference."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from qwen_asr.core.transformers_backend import Qwen3ASRConfig, Qwen3ASRProcessor

from .r2t2_asr import R2T2ASRModel


class LlamaEngineAdapter:
    """Supply llama.cpp results in the shape consumed by the shared decoder."""

    def __init__(self, backend: Any, max_new_tokens: int):
        self.backend = backend
        self.max_new_tokens = max_new_tokens

    def generate(self, prompts, sampling_params=None, use_tqdm: bool = False):
        """vLLM-compatible entry point used by the parent's streaming loop."""
        if not prompts:
            raise ValueError("generate() requires exactly one request")
        request = prompts[0]

        prompt = request.get("prompt", "")
        audio_list = (request.get("multi_modal_data") or {}).get("audio") or []
        if not len(audio_list):
            raise ValueError("generate() requires audio in multi_modal_data")
        audio = audio_list[0]

        max_tokens = getattr(sampling_params, "max_tokens", None)
        max_tokens = int(max_tokens) if max_tokens else self.max_new_tokens

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        text = self.backend.generate_once(audio, prompt, max_tokens)["text"]
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text)])]


def _load_processor(processor_path: str) -> Any:
    """Load the HF processor, aligning its window size with the model config.

    The llama.cpp routes deliberately keep tokenization on the HF processor so
    prompts and token boundaries match the vLLM route exactly.
    """
    processor = Qwen3ASRProcessor.from_pretrained(
        processor_path, fix_mistral_regex=True
    )
    config = Qwen3ASRConfig.from_pretrained(processor_path)
    processor.n_window = config.thinker_config.audio_config.n_window
    return processor


class R2T2LlamaASRModel(R2T2ASRModel):
    """:class:`r2t2.R2T2ASRModel` streaming, decoded by llama.cpp.

    ``backend="vllm"`` is reported to the parent because its streaming methods
    assert on that value, and every call it makes under that assumption is
    served by :class:`LlamaEngineAdapter`. The attribute
    :attr:`decode_backend` records what actually performs decoding.
    """

    def __init__(
        self,
        model: LlamaEngineAdapter,
        processor: Any,
        max_inference_batch_size: int = 1,
        max_new_tokens: int = 4096,
    ):
        super().__init__(
            backend="vllm",
            model=model,
            processor=processor,
            sampling_params=None,
            forced_aligner=None,
            max_inference_batch_size=max_inference_batch_size,
            max_new_tokens=max_new_tokens,
        )
        self.decode_backend = "llama"

    def _sampling_params(self, max_new_tokens):
        # Per-call token budgets keep concurrently active sessions independent.
        return SimpleNamespace(max_tokens=max_new_tokens)

    @classmethod
    def LlamaNative(
        cls,
        processor_path: str,
        gguf_dir: str,
        model_gguf_name: str,
        mmproj_gguf_name: str,
        n_ctx: int = 32768,
        n_batch: int = 8192,
        n_threads: int = 32,
        use_gpu: bool = True,
        n_gpu_layers: int = -1,
        max_new_tokens: int = 4096,
    ) -> "R2T2LlamaASRModel":
        """In-process llama.cpp streaming backend (no llama-server needed)."""
        from qwen3asr_native import Qwen3ASRNative

        processor = _load_processor(processor_path)
        root = Path(gguf_dir)
        native = Qwen3ASRNative(
            str(root / model_gguf_name),
            str(root / mmproj_gguf_name),
            n_ctx,
            n_batch,
            n_threads,
            use_gpu,
            n_gpu_layers,
        )
        return cls(
            model=LlamaEngineAdapter(native, max_new_tokens),
            processor=processor,
            max_new_tokens=max_new_tokens,
        )
