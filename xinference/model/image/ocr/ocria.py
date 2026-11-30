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

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import PIL.Image
import torch
from packaging.version import Version

from ....device_utils import get_available_device
from .ocr_family import OCRModel

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2


class OCRiaModel(OCRModel):
    required_libs = ("transformers", "torchvision")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name == "OCRia-1"
            and model_family.model_format == "pytorch"
        )

    def __init__(
        self,
        model_uid: str,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        model_spec: Optional["ImageModelFamilyV2"] = None,
        **kwargs: Any,
    ) -> None:
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        self._kwargs = kwargs
        self._model: Any = None
        self._processor: Any = None
        self._system_prompt = ""

    @property
    def model_ability(self):
        return self.model_family.model_ability if self.model_family is not None else []

    def load(self) -> None:
        import transformers

        if Version(transformers.__version__) < Version("5.3.0"):
            raise ImportError("OCRia-1 requires transformers>=5.3.0")
        if self._model_path is None:
            raise ValueError("OCRia-1 requires a local model directory")
        prompt_path = Path(self._model_path) / "prompt.txt"
        system_prompt = prompt_path.read_text(encoding="utf-8")
        if not system_prompt.strip():
            raise ValueError(f"OCRia-1 system prompt is empty: {prompt_path}")

        device = torch.device(self._device or get_available_device())
        model_kwargs = self._kwargs.copy()
        model_kwargs.pop("cpu_offload", None)
        model_kwargs["local_files_only"] = True
        if "torch_dtype" not in model_kwargs:
            model_kwargs.setdefault(
                "dtype",
                torch.float32 if device.type in ("cpu", "mps") else torch.bfloat16,
            )
        processor = transformers.AutoProcessor.from_pretrained(
            self._model_path, local_files_only=True
        )
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            self._model_path, **model_kwargs
        )
        if model_kwargs.get("device_map") is None:
            model = model.to(device)
        self._model = model.eval()
        self._processor = processor
        self._system_prompt = system_prompt

    def ocr(
        self, image: PIL.Image.Image, prompt: Optional[str] = None, **kwargs: Any
    ) -> str:
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        if self._model is None or self._processor is None:
            self.load()

        # OCRia-1 is trained with the repository's system prompt and no user text.
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self._system_prompt}],
            },
            {
                "role": "user",
                "content": [{"type": "image", "image": image.convert("RGB")}],
            },
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(device=self._model.device, dtype=self._model.dtype)

        for key in (
            "request_id",
            "model_size",
            "test_compress",
            "save_results",
            "save_dir",
            "eval_mode",
            "filter_imgtags",
            "enable_thinking",
        ):
            kwargs.pop(key, None)
        max_tokens = kwargs.pop("max_tokens", None)
        kwargs.setdefault("max_new_tokens", 24576 if max_tokens is None else max_tokens)
        kwargs.setdefault("do_sample", False)
        with torch.inference_mode():
            output = self._model.generate(**inputs, **kwargs)
        generated_ids = output[0, inputs["input_ids"].shape[-1] :]
        text = self._processor.decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        # Remove the outer Markdown fence while retaining inner code and Mermaid blocks.
        wrapper = re.fullmatch(
            r"[ \t\r\n]*```markdown[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*",
            text,
            flags=re.DOTALL,
        )
        return wrapper.group(1) if wrapper else text
