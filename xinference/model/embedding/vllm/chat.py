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

import os
from typing import Any, Callable, Collection, Dict, List

from ..multimodal import iter_message_media


def load_embedding_chat_template(model_path: str, model_label: str) -> str:
    template_path = os.path.join(model_path, "embedding_chat_template.jinja")
    if not os.path.isfile(template_path):
        raise FileNotFoundError(f"Missing {model_label} chat template: {template_path}")
    with open(template_path, encoding="utf-8") as template_file:
        return template_file.read()


def load_chat_media(
    value: Any, modality: str, fetch: Callable[[str], Any], *, model_label: str
) -> Any:
    """Convert local media paths to file URIs before loading them."""
    if not isinstance(value, str):
        return value
    if not value.startswith(("http://", "https://", "data:", "file://")):
        path = os.path.abspath(value)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{model_label} {modality} not found: {path}")
        value = f"file://{path}"
    return fetch(value)


def build_chat_embedding_inputs(
    messages_batch: List[List[Dict[str, Any]]],
    tokenizer: Any,
    chat_template: str,
    media_loaders: Dict[str, Callable[[Any], Any]],
    *,
    batched_modalities: Collection[str] = (),
) -> List[Dict[str, Any]]:
    """Render normalized messages and attach media using the caller's loaders."""
    inputs: List[Dict[str, Any]] = []
    for messages in messages_batch:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            chat_template=chat_template,
        )
        media: Dict[str, List[Any]] = {modality: [] for modality in media_loaders}
        for modality, value in iter_message_media(messages):
            media[modality].append(media_loaders[modality](value))
        multimodal_data = {
            modality: (
                values[0]
                if len(values) == 1 and modality not in batched_modalities
                else values
            )
            for modality, values in media.items()
            if values
        }
        item: Dict[str, Any] = {"prompt": prompt}
        if multimodal_data:
            item["multi_modal_data"] = multimodal_data
        inputs.append(item)
    return inputs
