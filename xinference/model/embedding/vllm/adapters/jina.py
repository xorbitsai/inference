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
from typing import Any, Dict, List, Optional, Tuple

from .....core.exceptions import InvalidModelRequestError
from ....utils import allow_trust_remote_code
from ...jina_omni import (
    JINA_V5_VALID_TASKS,
    normalize_jina_omni_inputs,
    resolve_jina_omni_task,
)
from ...multimodal import load_embedding_image
from .base import EncodedEmbeddings, SyncVLLMEmbeddingAdapter


def _load_media(kind: str, source: str) -> Any:
    from vllm.multimodal.media import AudioMediaIO, ImageMediaIO, VideoMediaIO

    from ....llm.media import load_media_bytes

    try:
        if kind == "image":
            return load_embedding_image(source)
        data = load_media_bytes(source)
        if kind == "audio":
            return AudioMediaIO().load_bytes(data)
        # Jina samples up to 32 frames, without reading the soundtrack.
        return VideoMediaIO(ImageMediaIO(), num_frames=32).load_bytes(data)
    except (OSError, ValueError) as exc:
        raise InvalidModelRequestError(f"Cannot load Jina {kind}: {exc}") from exc


class JinaOmniAdapter(SyncVLLMEmbeddingAdapter):
    minimum_version = "0.20.1"
    model_label = "jina-embeddings-v5.1-omni"
    accepts_other_prefixes = True
    _task = "retrieval"
    _dimensions: Optional[int] = None

    def configure_sync(self) -> None:
        options = self.engine._kwargs
        overrides = options.get("hf_overrides", {})
        if isinstance(overrides, str):
            overrides = json.loads(overrides)
        if not isinstance(overrides, dict):
            raise ValueError("Jina hf_overrides must be a JSON object.")
        self._task = overrides.get("task", "retrieval")
        if not isinstance(self._task, str) or self._task not in JINA_V5_VALID_TASKS:
            raise ValueError(
                f"Jina hf_overrides.task must be one of {sorted(JINA_V5_VALID_TASKS)}."
            )
        options["hf_overrides"] = {**overrides, "task": self._task}
        self._dimensions = self._validate_dimensions(options.pop("dimensions", None))
        if not allow_trust_remote_code(
            self.engine.model_family
        ) or not options.setdefault("trust_remote_code", True):
            raise ValueError("Jina Omni requires trusted model repository code.")

        from transformers.dynamic_module_utils import get_cached_module_file
        from vllm.config import PoolerConfig

        # The repository dynamically registers its vLLM backend from AutoConfig.
        # Transformers does not discover dynamic imports in local snapshots.
        # Stage the wrapper and its relative imports alongside the config first.
        get_cached_module_file(
            self.engine._model_path, "vllm_jina_v5_omni.py", local_files_only=True
        )
        # Generic Transformers fallback misses the task-specific adapter merge.
        options["model_impl"] = "vllm"
        options["pooler_config"] = PoolerConfig(task="embed", seq_pooling_type="LAST")

    def _validate_dimensions(self, dimensions: Optional[int]) -> Optional[int]:
        native = self.engine.model_family.dimensions
        if dimensions is not None and (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or not 0 < dimensions <= native
        ):
            raise InvalidModelRequestError(
                f"Jina dimensions must be a positive integer of at most {native}."
            )
        return dimensions

    def _prompt(self, parts: List[Tuple[str, str]], prefix: str) -> Dict[str, Any]:
        tokenizer = self.engine._tokenizer
        config = self.engine._model.model_config.hf_config
        content = [prefix]
        media: Dict[str, List[Any]] = {}
        for kind, value in parts:
            if kind == "text":
                content.append(value)
                continue
            media.setdefault(kind, []).append(_load_media(kind, value))
            if kind == "audio":
                token_ids = [
                    config.audio_start_token_id,
                    config.audio_token_id,
                    config.audio_end_token_id,
                ]
                content.extend(tokenizer.convert_ids_to_tokens(token_ids))
            else:
                # Nano's processor strips Qwen's vision wrappers and uses
                # <image> for both images and video. Small keeps both wrappers.
                token_id = getattr(config, "image_token_index", None)
                if token_id is not None:
                    content.append(tokenizer.convert_ids_to_tokens(token_id))
                else:
                    token_id = getattr(config, f"{kind}_token_id")
                    token = tokenizer.convert_ids_to_tokens(token_id)
                    content.append(f"<|vision_start|>{token}<|vision_end|>")

        text = "".join(content)
        if not media:
            return {"prompt": text}
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=False,
        )
        # Token IDs let vLLM expand the audio mask and vision grids even when
        # its multimodal processor cache is disabled. Keep nano's trailing EOS.
        # Both tokenizer.json files default to truncating at 512 tokens.
        # Disable that limit on both the chat prompt and the expanded media.
        processor_kwargs = {"truncation": False}
        if "video" in media:
            # VideoMediaIO already sampled the clip. Qwen3VL would sample it again.
            processor_kwargs["do_sample_frames"] = False
        return {
            "prompt_token_ids": tokenizer.encode(prompt, truncation=False),
            "multi_modal_data": media,
            "mm_processor_kwargs": processor_kwargs,
        }

    def embed(self, inputs: Any, **kwargs: Any) -> EncodedEmbeddings:
        from vllm import PoolingParams

        if kwargs.get("prompt") is not None:
            raise InvalidModelRequestError(
                "Use prompt_name instead of prompt for Jina Omni."
            )
        prompt_name, task = resolve_jina_omni_task(
            kwargs.get("task"), self._task, kwargs.get("prompt_name")
        )
        if task != self._task:
            raise InvalidModelRequestError(
                f"This vLLM instance loaded task {self._task!r}. "
                f"Launch with hf_overrides.task={task!r} to use that task."
            )
        dimensions, normalize = self.pooling_options(**kwargs)
        dimensions = self._validate_dimensions(dimensions) or self._dimensions
        prefix = "Query: " if prompt_name == "query" else "Document: "
        inputs = self.engine._fix_langchain_openai_inputs(inputs)
        samples = normalize_jina_omni_inputs(inputs)
        prompts = [self._prompt(parts, prefix) for parts in samples]
        outputs = self.engine._embed_sync(
            prompts, pooling_params=PoolingParams(use_activation=False)
        )
        if len(outputs) != len(prompts):
            raise RuntimeError("Jina vLLM returned an unexpected number of embeddings.")

        # vLLM only accepts the checkpoint's short list of example dimensions.
        # Apply Matryoshka to the full LAST output for arbitrary prefix lengths.
        import torch

        vectors = torch.tensor(
            [o.outputs.embedding for o in outputs], dtype=torch.float32
        )
        vectors = vectors[:, :dimensions]
        if normalize:
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
        return vectors.tolist(), [len(o.prompt_token_ids) for o in outputs]
