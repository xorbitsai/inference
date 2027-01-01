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

"""Shared task and sample semantics for Jina embeddings v5.1 Omni."""

from typing import List, Optional, Tuple

from ...core.exceptions import InvalidModelRequestError
from .multimodal import EmbeddingInput, normalize_embedding_messages

JINA_V5_VALID_TASKS = {
    "retrieval",
    "text-matching",
    "classification",
    "clustering",
}
JINA_V5_PROMPT_NAME_ALIASES = {
    "query": "query",
    "document": "document",
    "passage": "document",
    "retrieval.query": "query",
    "retrieval.passage": "document",
}


def resolve_jina_omni_task(
    task: Optional[str],
    default_task: str = "retrieval",
    prompt_name: Optional[str] = None,
) -> Tuple[str, str]:
    """Select the LoRA adapter and the prompt for every modality."""
    if task is None:
        task = default_task
    if not isinstance(task, str):
        raise InvalidModelRequestError("Jina task must be a string.")
    side = JINA_V5_PROMPT_NAME_ALIASES.get(task)
    if side is not None:
        task = "retrieval"
    if task not in JINA_V5_VALID_TASKS:
        raise InvalidModelRequestError(
            f"Invalid task: {task}. Must be one of {sorted(JINA_V5_VALID_TASKS)} "
            "or a retrieval alias."
        )
    if prompt_name is not None:
        if (
            not isinstance(prompt_name, str)
            or prompt_name not in JINA_V5_PROMPT_NAME_ALIASES
        ):
            raise InvalidModelRequestError(
                "Jina prompt_name must be query or document."
            )
        prompt_name = JINA_V5_PROMPT_NAME_ALIASES[prompt_name]
        if side and side != prompt_name:
            raise InvalidModelRequestError("Jina task and prompt_name disagree.")
    # The three non-retrieval adapters were trained with Document: only.
    prompt_name = prompt_name or side or "document"
    if task != "retrieval" and prompt_name != "document":
        raise InvalidModelRequestError("Only retrieval supports the query prompt.")
    return prompt_name, task


def normalize_jina_omni_inputs(inputs: EmbeddingInput) -> List[List[Tuple[str, str]]]:
    """Each top-level item is a sample. Its ordered parts form one embedding."""
    samples = inputs if isinstance(inputs, list) else [inputs]
    if not samples:
        raise InvalidModelRequestError("At least one Jina input is required.")
    result: List[List[Tuple[str, str]]] = []
    for sample in samples:
        try:
            messages = normalize_embedding_messages(
                sample,
                model_name="Jina Omni",
                allow_audio=True,
                strict_content_type=True,
            )
        except (TypeError, ValueError) as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        parts: List[Tuple[str, str]] = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                parts.append(("text", content))
                continue
            for item in content:
                kind = item["type"]
                value = item[kind]
                if not isinstance(value, str) or (kind != "text" and not value.strip()):
                    raise InvalidModelRequestError(
                        f"Jina Omni requires a {kind} string."
                    )
                parts.append((kind, value))
        if not parts:
            raise InvalidModelRequestError(
                "Jina Omni requires at least one input part."
            )
        result.append(parts)
    return result
