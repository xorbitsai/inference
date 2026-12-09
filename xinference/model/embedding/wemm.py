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

from typing import Any, Dict, List, Union

from ...core.exceptions import InvalidModelRequestError
from .multimodal import (
    EmbeddingInput,
    ensure_qwen_video_reader,
    normalize_embedding_inputs,
    normalize_embedding_messages,
)

WeMMInput = EmbeddingInput


def is_wemm_model(model_name: str) -> bool:
    return model_name.startswith("WeMM-Embedding-")


def ensure_wemm_video_reader() -> None:
    from qwen_vl_utils import vision_process

    ensure_qwen_video_reader(vision_process)


def normalize_wemm_messages(
    sample: Union[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return normalize_embedding_messages(sample, model_name="WeMM-Embedding")


def normalize_wemm_inputs(inputs: WeMMInput) -> List[List[Dict[str, Any]]]:
    try:
        return normalize_embedding_inputs(inputs, model_name="WeMM-Embedding")
    except (TypeError, ValueError) as exc:
        # A malformed input is the caller's error. Answer it alone with 400
        # instead of failing every request batched with it.
        raise InvalidModelRequestError(str(exc)) from exc
