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

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import PIL.Image
import torch

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2

from ....device_utils import get_available_device
from ...utils import allow_trust_remote_code
from .ocr_family import OCRModel

logger = logging.getLogger(__name__)


class PaddleOCRVLModel(OCRModel):
    """PaddleOCR-VL model for OCR, table recognition, formula recognition, and chart recognition."""

    required_libs = ("transformers",)

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        model_name = model_family.model_name
        return model_name == "PaddleOCR-VL" or model_name.startswith("PaddleOCR-VL-")

    def __init__(
        self,
        model_uid: str,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        model_spec: Optional["ImageModelFamilyV2"] = None,
        **kwargs,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        # model info when loading
        self._model = None
        self._processor = None
        # info
        self._model_spec = model_spec
        self._abilities = model_spec.model_ability or []  # type: ignore
        self._is_vl_18 = getattr(model_spec, "model_name", None) == "PaddleOCR-VL-1.8"
        self._kwargs = kwargs

    @property
    def model_ability(self):
        return self._abilities

    def load(self):
        from transformers import AutoProcessor

        logger.info(f"Loading PaddleOCR-VL model from {self._model_path}")

        try:
            # Resolve the device the same way the neighbouring OCR models do:
            # honour an explicitly requested device (e.g. "cuda:1") and defer to
            # the accelerator registry otherwise, instead of a CUDA-only check
            # that silently downgrades non-CUDA accelerators to CPU.
            device = self._device or get_available_device()
            if self._is_vl_18:
                from transformers import AutoModelForImageTextToText

                # Use the native implementation for the 1.8 processor and model.
                model_class = AutoModelForImageTextToText
                trust_remote_code = False
                dtype = torch.float32
                if torch.device(device).type == "cuda":
                    with torch.cuda.device(device):
                        if torch.cuda.is_bf16_supported():
                            dtype = torch.bfloat16
                dtype_kwargs = {"dtype": dtype}
            else:
                from transformers import AutoModelForCausalLM

                model_class = AutoModelForCausalLM
                trust_remote_code = allow_trust_remote_code(self.model_family)
                dtype = torch.float32 if device == "cpu" else torch.bfloat16
                dtype_kwargs = {"torch_dtype": dtype}

            self._processor = AutoProcessor.from_pretrained(
                self._model_path,
                trust_remote_code=trust_remote_code,
            )
            self._model = (
                model_class.from_pretrained(
                    self._model_path,
                    trust_remote_code=trust_remote_code,
                    **dtype_kwargs,
                )
                .to(device)
                .eval()
            )

            logger.info(
                f"PaddleOCR-VL model loaded successfully on {device} with dtype {dtype}"
            )
        except Exception as e:
            logger.error(f"Failed to load PaddleOCR-VL model: {e}")
            raise

    def ocr(
        self,
        image: Union[PIL.Image.Image, List[PIL.Image.Image]],
        **kwargs,
    ) -> Union[str, List[str], Dict[str, Any]]:
        """
        Perform OCR, table recognition, formula recognition, or chart recognition.

        Args:
            image: PIL Image or list of PIL Images
            **kwargs: Additional parameters including:
                - task: 'ocr' (default), 'table', 'formula', 'chart', or for 1.8,
                  'spotting' and 'seal'
                - prompt: Custom prompt (optional, overrides task-based prompt)
                - max_new_tokens: Generation limit (default: 512 for 1.8, 1024 otherwise)
                - return_dict: Whether to return a dictionary with metadata (default: False)

        Returns:
            OCR results as string, list of strings, or dict
        """
        logger.info("PaddleOCR-VL kwargs: %s", kwargs)

        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded. Please call load() first.")

        # Extract parameters
        task = kwargs.get("task", "ocr")
        custom_prompt = kwargs.get("prompt", None)
        max_new_tokens = kwargs.get("max_new_tokens", 512 if self._is_vl_18 else 1024)
        return_dict = kwargs.get("return_dict", False)

        # Define task prompts
        PROMPTS = {
            "ocr": "OCR:",
            "table": "Table Recognition:",
            "formula": "Formula Recognition:",
            "chart": "Chart Recognition:",
        }
        if self._is_vl_18:
            PROMPTS.update({"spotting": "Spotting:", "seal": "Seal Recognition:"})

        # Use custom prompt if provided, otherwise use task-based prompt
        if custom_prompt:
            prompt = custom_prompt
        else:
            prompt = PROMPTS.get(task, PROMPTS["ocr"])

        # Handle single image input
        if isinstance(image, PIL.Image.Image):
            result = self._process_single(image, prompt, max_new_tokens, task)
            if return_dict:
                return {
                    "text": result,
                    "model": "paddleocr-vl",
                    "task": task,
                    "success": True,
                }
            return result

        # Handle batch image input
        elif isinstance(image, list):
            results = [
                self._process_single(img, prompt, max_new_tokens, task) for img in image
            ]
            if return_dict:
                return {
                    "text": results,
                    "model": "paddleocr-vl",
                    "task": task,
                    "success": True,
                    "num_images": len(results),
                }
            return results

        else:
            raise ValueError("Input must be a PIL Image or list of PIL Images")

    def _prepare_image(self, image: PIL.Image.Image, task: str) -> PIL.Image.Image:
        if self._is_vl_18 or image.mode in ("RGBA", "CMYK"):
            image = image.convert("RGB")
        width, height = image.size
        if self._is_vl_18 and task == "spotting" and width < 1500 and height < 1500:
            image = image.resize((width * 2, height * 2), PIL.Image.Resampling.LANCZOS)
        return image

    @staticmethod
    def _max_image_pixels(task: str) -> int:
        return (2048 if task == "spotting" else 1280) * 28 * 28

    def _process_single(
        self, image: PIL.Image.Image, prompt: str, max_new_tokens: int, task: str
    ) -> str:
        """Process a single image with the given prompt."""
        # Ensure model and processor are loaded
        assert self._model is not None, "Model not loaded. Call load() first."
        assert self._processor is not None, "Processor not loaded. Call load() first."

        image = self._prepare_image(image, task)
        template_kwargs: Dict[str, Any] = {}
        if self._is_vl_18:
            template_kwargs["processor_kwargs"] = {
                "images_kwargs": {
                    "size": {
                        "shortest_edge": self._processor.image_processor.size[
                            "shortest_edge"
                        ],
                        "longest_edge": self._max_image_pixels(task),
                    }
                }
            }

        # Get device
        device = next(self._model.parameters()).device

        # Prepare messages in the format expected by PaddleOCR-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Apply chat template
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        ).to(device)

        # Generate
        with torch.inference_mode():
            outputs = self._model.generate(**inputs, max_new_tokens=max_new_tokens)

        # Decode output
        # Slice to remove input prompt from output
        generated_ids = outputs[:, inputs.input_ids.shape[1] :]
        if self._is_vl_18:
            # Preserve special tokens used in structured outputs such as tables.
            token_ids = generated_ids[0].tolist()
            if token_ids[-1:] == [self._processor.tokenizer.eos_token_id]:
                token_ids.pop()
            return self._processor.decode(token_ids)
        result = self._processor.batch_decode(generated_ids, skip_special_tokens=True)[
            0
        ]

        return result
