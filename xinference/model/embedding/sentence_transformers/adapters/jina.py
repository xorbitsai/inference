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

from collections import UserString
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, cast

import numpy as np
import torch

from .....core.exceptions import InvalidModelRequestError
from ....llm.media import load_media_bytes, media_workspace
from ...jina_omni import (
    JINA_V5_PROMPT_NAME_ALIASES,
    JINA_V5_VALID_TASKS,
    normalize_jina_omni_inputs,
    resolve_jina_omni_task,
)
from ...multimodal import EmbeddingInput, load_embedding_image
from .base import EncodedEmbeddings, SentenceTransformerAdapter, StructuredInputAdapter
from .clip import ClipAdapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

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


class JinaOmniAdapter(JinaTaskAdapter, StructuredInputAdapter):
    @property
    def _is_v51(self) -> bool:
        return "jina-embeddings-v5.1-omni" in self.engine._model_name.lower()

    def validate_launch_options(self) -> None:
        if not self._is_v51:
            return
        self.validate_request_dimensions(self.engine._kwargs.get("dimensions"))
        default_task = self.engine._kwargs.get("default_task", "retrieval")
        if not isinstance(default_task, str) or default_task not in JINA_V5_VALID_TASKS:
            raise InvalidModelRequestError(
                f"Invalid default_task: {default_task}. Must be one of {sorted(JINA_V5_VALID_TASKS)}."
            )

    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        # Apply the v5.1 launch default per request so ST cannot truncate a
        # wider prefix before we handle an explicit normalization opt-out.
        return super().load_model(
            model_cls, torch_dtype, None if self._is_v51 else dimensions
        )

    def model_kwargs(self, torch_dtype: Optional[torch.dtype]) -> Dict[str, Any]:
        # Media inputs need a task adapter selected at load time.
        default_task = "retrieval"
        if self._is_v51:
            default_task = self.engine._kwargs.get("default_task", default_task)
        return {
            "default_task": default_task,
            **(super().model_kwargs(torch_dtype) or {}),
        }

    def prepare_encode_kwargs(self, kwargs: Dict[str, Any]) -> None:
        if self._is_v51:
            if kwargs.get("prompt") is not None:
                raise InvalidModelRequestError(
                    "Use prompt_name instead of prompt for Jina Omni."
                )
            kwargs["prompt_name"], kwargs["task"] = resolve_jina_omni_task(
                kwargs.get("task"),
                self.engine._kwargs.get("default_task", "retrieval"),
                kwargs.get("prompt_name"),
            )
        super().prepare_encode_kwargs(kwargs)

    @staticmethod
    def _media_part(kind: str, value: str, workspace: str) -> Any:
        # custom_st.py probes every str as a URL or local file. Keep literal
        # text out of the media reader and only give it validated local media.
        if kind == "text":
            return UserString(value)
        if kind == "image":
            return load_embedding_image(value)
        suffix = ".wav" if kind == "audio" else ".mp4"
        with NamedTemporaryFile(dir=workspace, suffix=suffix, delete=False) as f:
            f.write(load_media_bytes(value))
        return f.name

    def _encode_v51(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        model = self.engine._model
        assert model is not None
        samples = normalize_jina_omni_inputs(sentences)
        # Jina's custom_st.py always normalizes truncated text and media.
        # For an opt-out, take the prefix of the full embedding ourselves.
        local_dim = None
        if not kwargs["normalize_embeddings"]:
            local_dim = kwargs.pop("truncate_dim", None)
        outputs: List[Any] = [None] * len(samples)
        # Mixing bare media paths with tuples in custom_st.py nests the
        # tuples and can stringify entire samples. Its mixed batch path also
        # applies the media chat template to plain text. Encode separately.
        text, media = {}, {}
        with media_workspace("xinference-jina-omni-") as workspace:
            for i, parts in enumerate(samples):
                if len(parts) == 1 and parts[0][0] == "text":
                    # Prefix before encode() so text URLs remain literal.
                    text[i] = model.prompts[kwargs["prompt_name"]] + parts[0][1]
                else:
                    try:
                        media[i] = tuple(
                            self._media_part(kind, value, workspace)
                            for kind, value in parts
                        )
                    except (OSError, ValueError) as exc:
                        raise InvalidModelRequestError(str(exc)) from exc

            for group in (text, media):
                if not group:
                    continue
                options = dict(kwargs)
                if group is text:
                    options.pop("prompt_name")
                vectors = self._encode_batch(list(group.values()), options)
                if kwargs["normalize_embeddings"]:
                    # The media wrapper normalizes before casting BF16 to FP32.
                    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
                    vectors = vectors / np.maximum(norms, 1e-12)
                elif local_dim is not None:
                    vectors = vectors[:, :local_dim]
                for index, vector in zip(group, vectors):
                    outputs[index] = vector

        return outputs, len(samples), [1] * len(samples)

    def _encode_batch(self, objs: List[Any], kwargs: Dict[str, Any]) -> np.ndarray:
        assert self.engine._model is not None
        with torch.no_grad():
            result = self.engine._model.encode(objs, convert_to_numpy=True, **kwargs)
        # A single-item batch may return either (dim,) or (1, dim).
        vectors = np.atleast_2d(result)
        if vectors.ndim != 2 or len(vectors) != len(objs):
            raise ValueError("Jina Omni returned an unexpected embedding shape.")
        return vectors

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        kwargs = dict(kwargs)
        kwargs.pop("convert_to_numpy", None)
        dimensions = kwargs.pop("dimensions", None)
        if self._is_v51:
            if dimensions is None:
                dimensions = kwargs.get(
                    "truncate_dim", self.engine._kwargs.get("dimensions")
                )
            self.validate_request_dimensions(dimensions)
            if dimensions is not None:
                kwargs["truncate_dim"] = dimensions
            return self._encode_v51(sentences, kwargs)
        if dimensions is not None:
            kwargs.setdefault("truncate_dim", dimensions)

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
        else:
            objs = [_coerce_omni_item(it) for it in cast(List[Any], sentences)]
        return self._encode_batch(objs, kwargs), len(objs), [1] * len(objs)
