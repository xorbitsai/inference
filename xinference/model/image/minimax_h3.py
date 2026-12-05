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

"""MiniMax-H3-Image checkpoint variants and modular Diffusers pipeline."""

from typing import TYPE_CHECKING

from .modular import ModularDiffusionModel

if TYPE_CHECKING:
    from .core import ImageModelFamilyV2


MINIMAX_H3_IMAGE_NAME = "MiniMax-H3-Image"
MINIMAX_H3_IMAGE_NATIVE_CACHE_ENGINES = {
    f"{MINIMAX_H3_IMAGE_NAME}-vllm": "vLLM",
    f"{MINIMAX_H3_IMAGE_NAME}-sglang": "SGLang",
}


def prepare_native_model_spec(
    model_spec: "ImageModelFamilyV2", cache_name: str
) -> "ImageModelFamilyV2":
    """Use an engine-specific link tree for the native hub snapshot."""
    model_spec = model_spec.copy(deep=True)
    model_spec.cache_name = cache_name
    model_spec.cache_config = {
        **(model_spec.cache_config or {}),
        "allow_patterns": [
            "model_index.json",
            "pdd_*",
            "transformer/*",
            "text_encoder/*",
            "tokenizer/*",
            "processor/*",
            "vae/*",
        ],
    }
    return model_spec


class MiniMaxH3ImageModel(ModularDiffusionModel):
    _display_name = _component_label = "MiniMax-H3-Image"
    _pipeline_class_name = "MiniMaxH3ImageModularPipeline"
    _diffusers_requirement = "diffusers>=0.43.0"
    _max_reference_images = 16
    # Both hubs publish the same index, whose component repository IDs use the
    # Hugging Face namespace. Resolve them to the selected hub's local snapshot.
    _component_repositories = (
        "MiniMaxAI/MiniMax-H3-Image",
        "MiniMax/MiniMax-H3-Image",
    )
