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
import os
from typing import Any, Dict, List, Optional, Tuple, cast

from .....core.exceptions import InvalidModelRequestError
from .base import SyncVLLMEmbeddingAdapter, VLLMEmbeddingAdapter


def _enable_dimensions(options: Dict[str, Any]) -> None:
    """Let vLLM accept ``dimensions``: the model configs do not declare support."""
    overrides = options.setdefault("hf_overrides", {})
    if isinstance(overrides, str):
        overrides = json.loads(overrides)
        options["hf_overrides"] = overrides
        overrides.update(is_matryoshka=True)
    elif isinstance(overrides, dict):
        overrides.update(is_matryoshka=True)


class Qwen3EmbeddingAdapter(VLLMEmbeddingAdapter):
    def configure_load(self) -> None:
        _enable_dimensions(self.engine._kwargs)


class Qwen3VLEmbeddingAdapter(SyncVLLMEmbeddingAdapter):
    minimum_version = "0.14.0"
    model_label = "Qwen3-VL embedding"
    truncate_context = True

    def configure_load(self) -> None:
        _enable_dimensions(self.engine._kwargs)

    def pooling_options(self, **kwargs: Any) -> Tuple[Optional[int], bool]:
        dimensions, normalize_embedding = super().pooling_options(**kwargs)
        native = self.engine.model_family.dimensions
        # vLLM before 0.24 silently returns fewer values than requested.
        if dimensions is not None and (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or not 0 < dimensions <= native
        ):
            raise InvalidModelRequestError(
                "The `dimensions` argument must be a positive integer of at most "
                f"{native} for this model."
            )
        return dimensions, normalize_embedding

    def encode(self, inputs: Any, pool_params: Any, **kwargs: Any) -> List[Any]:
        import base64
        import re
        from io import BytesIO

        from PIL import Image
        from vllm.multimodal.utils import fetch_image

        if isinstance(inputs, str):
            normalized: List[Dict[str, Any]] = [{"text": inputs}]
        elif isinstance(inputs, dict):
            normalized = [inputs]
        elif isinstance(inputs, list) and inputs and isinstance(inputs[0], str):
            normalized = [{"text": item} for item in inputs]
        elif isinstance(inputs, list):
            normalized = cast(List[Dict[str, Any]], inputs)
        else:
            raise ValueError("Unsupported input type for Qwen3-VL embedding.")

        vllm_inputs: List[Dict[str, Any]] = []

        def _format_input_to_conversation(
            input_dict: Dict[str, Any], instruction: str = "Represent the user's input."
        ) -> List[Dict]:
            content = []

            text = input_dict.get("text")
            image = input_dict.get("image")

            if image:
                image_content = None
                if isinstance(image, str):
                    if re.match(r"^data:image/.+;base64,", image):
                        image_content = image
                    elif image.startswith(("http", "https", "oss")):
                        image_content = image
                    else:
                        abs_image_path = os.path.abspath(image)
                        image_content = "file://" + abs_image_path
                else:
                    image_content = image

                if image_content:
                    content.append(
                        {
                            "type": "image",
                            "image": image_content,
                        }
                    )

            if text:
                content.append({"type": "text", "text": text})

            if not content:
                content.append({"type": "text", "text": ""})

            conversation = [
                {"role": "system", "content": [{"type": "text", "text": instruction}]},
                {"role": "user", "content": content},
            ]

            return conversation

        def _prepare_vllm_inputs(
            input_dict: Dict[str, Any],
            instruction: str = "Represent the user's input.",
        ) -> Dict[str, Any]:
            image = input_dict.get("image")

            conversation = _format_input_to_conversation(input_dict, instruction)

            assert self.engine._model is not None
            prompt_text = self.engine._model.llm_engine.tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )

            multi_modal_data = None
            if image:
                if isinstance(image, str):
                    if re.match(r"^data:image/.+;base64,", image):
                        base64_data = image.split(",", 1)[1]
                        data = base64.b64decode(base64_data)
                        image_obj = Image.open(BytesIO(data)).convert("RGB")
                        multi_modal_data = {"image": image_obj}
                    elif image.startswith(("http", "https", "oss")):
                        try:
                            image_obj = fetch_image(image)
                            multi_modal_data = {"image": image_obj}
                        except Exception as e:
                            print(f"Warning: Failed to fetch image {image}: {e}")
                    else:
                        abs_image_path = os.path.abspath(image)
                        if os.path.exists(abs_image_path):
                            image_obj = Image.open(abs_image_path)
                            multi_modal_data = {"image": image_obj}
                        else:
                            print(f"Warning: Image file not found: {abs_image_path}")
                else:
                    multi_modal_data = {"image": image}

            result = {"prompt": prompt_text, "multi_modal_data": multi_modal_data}
            return result

        assert self.engine._model is not None
        vllm_inputs = [_prepare_vllm_inputs(item) for item in normalized]
        return self.engine._embed_sync(
            vllm_inputs, use_tqdm=True, pooling_params=pool_params
        )
