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

from typing import Any, Dict, List, Optional, Tuple, cast

import torch

from .....core.exceptions import InvalidModelRequestError
from ...multimodal import EmbeddingInput
from .base import EncodedEmbeddings, SentenceTransformerAdapter
from .clip import ClipAdapter

# jina-embeddings-v3: the model card encodes with ``task=task, prompt_name=task``;
# ``task`` selects the LoRA adapter in forward(), ``prompt_name`` the instruction.
# v3 model.prompts keys use dot-notation: "retrieval.passage", "retrieval.query", etc.
JINA_V3_TASK_TO_PROMPT_NAME: Dict[str, str] = {
    "retrieval.passage": "retrieval.passage",
    "retrieval.query": "retrieval.query",
    "retrieval": "retrieval.passage",
    "passage": "retrieval.passage",
    "query": "retrieval.query",
    # v3 has no "document" adapter or prompt; documents use the passage one.
    "document": "retrieval.passage",
    # The other LoRA adaptations; their prompts are empty.
    "separation": "separation",
    "classification": "classification",
    "text-matching": "text-matching",
}

# jina-embeddings-v4: custom forward() consumes task param directly, bypasses prompt_name
# This set is only for validation; task value is passed directly to model.forward()
JINA_V4_VALID_TASKS = {
    "retrieval.passage",
    "retrieval.query",
    "retrieval",
    "text-matching",
    "code",
    "passage",
    "query",
    "document",
}

# jina-embeddings-v5 (text-* and omni-*): custom encode() consumes ``task`` directly.
# Valid tasks come from the v5 model cards on HuggingFace.
JINA_V5_VALID_TASKS = {
    "retrieval",
    "text-matching",
    "classification",
    "clustering",
}
# v5 retrieval additionally uses ``prompt_name`` to distinguish query vs document.
JINA_V5_PROMPT_NAME_ALIASES = {
    "query": "query",
    "document": "document",
    "passage": "document",
    "retrieval.query": "query",
    "retrieval.passage": "document",
}


def _resolve_jina_task(
    model_name: str, task: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve Jina API task parameter.

    Returns:
        (prompt_name, task_passthrough)
        - v3: (prompt_name, prompt_name) — prompt template plus the LoRA adapter
              of the same name, passed to model.forward()
        - v4: (None, task) — passes task directly to model.forward()
        - v5: (prompt_name_or_None, task) — passes task directly to model.encode();
              v5 models reject a missing task, so default to ``retrieval`` when the
              caller does not pass one (OpenAI-compatible clients usually omit it)
        - other models: (None, None)
    """
    model_lower = model_name.lower()
    if task is None:
        # v5 mandates a task on every call. Fall back to ``retrieval`` so OpenAI-
        # style clients that have no notion of a task parameter still work.
        if "jina-embeddings-v5" in model_lower:
            return None, "retrieval"
        return None, None
    if "jina-embeddings-v3" in model_lower:
        prompt_name = JINA_V3_TASK_TO_PROMPT_NAME.get(task)
        if prompt_name is None:
            valid = sorted(JINA_V3_TASK_TO_PROMPT_NAME.keys())
            raise InvalidModelRequestError(
                f"Invalid task: {task}. Must be one of {valid} for model {model_name}."
            )
        # The task also selects v3's LoRA adapter in model.forward(); the
        # prompt alone runs the model without it.
        return prompt_name, prompt_name
    elif "jina-embeddings-v4" in model_lower:
        if task not in JINA_V4_VALID_TASKS:
            valid = sorted(JINA_V4_VALID_TASKS)
            raise InvalidModelRequestError(
                f"Invalid task: {task}. Must be one of {valid} for model {model_name}."
            )
        return None, task
    elif "jina-embeddings-v5" in model_lower:
        # ``task`` may carry either a v5 task name or a retrieval-side alias
        # (e.g. ``query`` / ``document``). Aliases imply ``task=retrieval``.
        prompt_name = JINA_V5_PROMPT_NAME_ALIASES.get(task)
        if prompt_name is not None:
            return prompt_name, "retrieval"
        if task not in JINA_V5_VALID_TASKS:
            valid = sorted(
                JINA_V5_VALID_TASKS | set(JINA_V5_PROMPT_NAME_ALIASES.keys())
            )
            raise InvalidModelRequestError(
                f"Invalid task: {task}. Must be one of {valid} for model {model_name}."
            )
        return None, task
    return None, None


class JinaTaskAdapter(SentenceTransformerAdapter):
    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        prompt_name, task = _resolve_jina_task(
            self.engine._model_name, kwargs.pop("task", None)
        )
        super().prepare_encode_kwargs(kwargs)
        if task is not None:
            kwargs["task"] = task
        if prompt_name is not None:
            kwargs["prompt_name"] = prompt_name


class JinaV4Adapter(JinaTaskAdapter, ClipAdapter):
    """Keep CLIP input encoding and the Jina v4 task mapping."""


class JinaOmniAdapter(JinaTaskAdapter):
    def model_kwargs(self, torch_dtype: Optional[torch.dtype]) -> Dict[str, Any]:
        # Media inputs need a task adapter selected at load time.
        return {
            "default_task": "retrieval",
            **(super().model_kwargs(torch_dtype) or {}),
        }

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        # jina-embeddings-v5-omni accepts text, image, video and audio.
        # Per the model card, the SentenceTransformer wrapper auto-detects
        # the modality of each sentence: URLs / file paths / PIL.Image /
        # bytes / np.ndarray / torch.Tensor are routed to the matching
        # tower. We additionally accept dict inputs of the form
        # ``{"text": ...}`` / ``{"image": url_or_b64}`` /
        # ``{"video": url_or_path}`` / ``{"audio": url_or_path}`` so the
        # OpenAI-compatible HTTP API can express multimodal payloads.
        #
        # The shared text encoder goes directly from tokenization to forward().
        # Modality routing runs inside SentenceTransformer.encode().
        import base64
        import re
        from io import BytesIO

        from PIL import Image

        def _b64_to_image(b64: str) -> Image.Image:
            payload = b64.split(",", 1)[1] if "," in b64 else b64
            return Image.open(BytesIO(base64.b64decode(payload)))

        def _coerce_omni_item(item: Any) -> Any:
            if isinstance(item, dict):
                if item.get("text") is not None:
                    return item["text"]
                img = item.get("image")
                if img is not None:
                    if isinstance(img, str) and re.match(
                        r"^data:image/.+;base64,", img
                    ):
                        return _b64_to_image(img)
                    return img
                video = item.get("video")
                if video is not None:
                    return video
                audio = item.get("audio")
                if audio is not None:
                    return audio
                raise ValueError(
                    "jina-embeddings-v5-omni input dict must contain one "
                    "of: text, image, video, audio."
                )
            return item

        # Treat str and dict as single-item inputs; only true sequences
        # should be iterated. ``isinstance(sentences, dict)`` is critical:
        # without it, iterating a dict yields its keys (e.g. "image"),
        # which silently embeds the key name instead of the payload.
        if isinstance(sentences, (str, dict)):
            objs = [_coerce_omni_item(cast(Any, sentences))]
            input_was_single = True
        else:
            objs = [_coerce_omni_item(it) for it in cast(List[Any], sentences)]
            input_was_single = False

        omni_kwargs = dict(kwargs)
        omni_kwargs.pop("convert_to_numpy", None)
        # OpenAI's embedding API uses ``dimensions`` to request Matryoshka
        # truncation; v5-omni's encode() expects ``truncate_dim``.
        if "dimensions" in omni_kwargs and "truncate_dim" not in omni_kwargs:
            omni_kwargs["truncate_dim"] = omni_kwargs.pop("dimensions")
        else:
            omni_kwargs.pop("dimensions", None)
        assert self.engine._model is not None
        with torch.no_grad():
            omni_out = self.engine._model.encode(
                objs,
                convert_to_numpy=True,
                **omni_kwargs,
            )

        # ``encode`` on a single-item list returns either a 2-D ndarray of
        # shape (1, dim) or a 1-D ndarray of shape (dim,). The downstream
        # code below iterates ``all_embeddings`` and calls ``.tolist()`` on
        # each item, expecting a flat 1-D vector per input. Normalise both
        # shapes accordingly so the response stays ``[float, ...]`` rather
        # than the accidentally-nested ``[[float, ...]]``.
        if input_was_single:
            if hasattr(omni_out, "ndim") and getattr(omni_out, "ndim", 0) > 1:
                all_embeddings = [omni_out[0]]
            else:
                all_embeddings = [omni_out]
        elif hasattr(omni_out, "ndim") and getattr(omni_out, "ndim", 0) == 1:
            all_embeddings = [omni_out]
        else:
            all_embeddings = list(omni_out)
        return all_embeddings, len(objs), [1] * len(objs)
