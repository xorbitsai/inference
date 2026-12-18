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

import asyncio
import base64
import io
import logging
import re
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import PIL.Image
import torch
from packaging.version import Version

from ....core.lifecycle import finish_before_cancelling
from ....device_utils import get_available_device
from ..._llamacpp import configure_gpu_layers
from ...llama_cpp_load import LlamaCppSchedulerLoad
from .ocr_family import OCRModel

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2


logger = logging.getLogger(__name__)


class _OCRiaBase(OCRModel):
    DEFAULT_MAX_TOKENS = 24576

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
        self._system_prompt = ""

    @property
    def model_ability(self):
        return self.model_family.model_ability if self.model_family is not None else []

    def _read_system_prompt(self, model_dir: Path) -> str:
        prompt_file = (
            getattr(self.model_family, "ocr_prompt_file", None) or "prompt.txt"
        )
        prompt_path = model_dir / prompt_file
        system_prompt = prompt_path.read_text(encoding="utf-8")
        if not system_prompt.strip():
            raise ValueError(f"OCRia-1 system prompt is empty: {prompt_path}")
        return system_prompt

    @staticmethod
    def _prepare_image(image: PIL.Image.Image) -> PIL.Image.Image:
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        return image.convert("RGB")

    @staticmethod
    def _unwrap_markdown(text: str) -> str:
        # Remove the outer Markdown fence while retaining inner code and Mermaid blocks.
        wrapper = re.fullmatch(
            r"[ \t\r\n]*```markdown[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*",
            text,
            flags=re.DOTALL,
        )
        return wrapper.group(1) if wrapper else text


class OCRiaModel(_OCRiaBase):
    required_libs = ("transformers", "torchvision")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name == "OCRia-1"
            and model_family.model_format == "pytorch"
        )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._processor: Any = None

    def load(self) -> None:
        import transformers

        if Version(transformers.__version__) < Version("5.3.0"):
            raise ImportError("OCRia-1 requires transformers>=5.3.0")
        if self._model_path is None:
            raise ValueError("OCRia-1 requires a local model directory")
        system_prompt = self._read_system_prompt(Path(self._model_path))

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
        image = self._prepare_image(image)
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
                "content": [{"type": "image", "image": image}],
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
        kwargs.setdefault(
            "max_new_tokens",
            self.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
        )
        kwargs.setdefault("do_sample", False)
        with torch.inference_mode():
            output = self._model.generate(**inputs, **kwargs)
        generated_ids = output[0, inputs["input_ids"].shape[-1] :]
        text = self._processor.decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return self._unwrap_markdown(text)


class LlamaCppOCRiaModel(_OCRiaBase):
    required_libs = ("xllamacpp",)

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name == "OCRia-1"
            and model_family.model_format == "ggufv2"
        )

    def load(self) -> None:
        from xllamacpp import CommonParams, Server, llama_flash_attn_type

        if self._model_path is None:
            raise ValueError("OCRia-1 requires a GGUF model path")
        model_path = Path(self._model_path)
        if model_path.is_dir():
            template = getattr(self.model_family, "model_file_name_template", None)
            quantization = getattr(self.model_family, "quantization", None)
            if not template or not quantization:
                raise ValueError("A GGUF directory requires a quantization")
            model_path = model_path / template.format(quantization=quantization)

        # The cache keeps the prompt and projector beside the GGUF symlink.
        model_dir = model_path.parent
        projector_path = model_dir / (
            self._kwargs.get("multimodal_projector")
            or getattr(self.model_family, "multimodal_projector", None)
            or "mmproj-OCRia-1-f16.gguf"
        )
        for path in (model_path, projector_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        system_prompt = self._read_system_prompt(model_dir)

        params = CommonParams()
        params.model.path = str(model_path)
        params.mmproj.path = str(projector_path)
        params.use_jinja = True
        params.flash_attn_type = llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_ENABLED
        params.n_parallel = 1
        params.endpoint_metrics = True
        params.n_ctx = self._kwargs.get("n_ctx", 32768)
        device = torch.device(self._device or get_available_device())
        params.n_gpu_layers = self._kwargs.get(
            "n_gpu_layers", 0 if device.type == "cpu" else -1
        )
        params.mmproj_use_gpu = params.n_gpu_layers != 0
        for key in ("n_batch", "n_ubatch", "image_max_tokens", "no_extra_bufts"):
            if key in self._kwargs:
                setattr(params, key, self._kwargs[key])
        threads = self._kwargs.get("n_threads")
        if threads is not None:
            params.cpuparams.n_threads = threads
            params.cpuparams_batch.n_threads = threads
        configure_gpu_layers(params, str(model_path), [str(projector_path)])
        self._model = Server(params)
        self._system_prompt = system_prompt

    def stop(self) -> None:
        self._model = None

    async def async_ocr(
        self, image: PIL.Image.Image, prompt: Optional[str] = None, **kwargs: Any
    ) -> str:
        cancelled = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(self._ocr, image, kwargs, cancelled)
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled.set()
            # Keep the actor lock and admission slot until native cleanup finishes.
            with suppress(Exception, asyncio.CancelledError):
                await finish_before_cancelling(worker)
            raise

    def _cancellable_completion(
        self, request: Dict[str, Any], cancelled: threading.Event
    ) -> str:
        if cancelled.is_set():
            raise asyncio.CancelledError
        parts = []
        error = None
        finished = False

        def on_chunk(chunk: Dict[str, Any]) -> bool:
            nonlocal error, finished
            if cancelled.is_set():
                return True
            # xllamacpp does not propagate Python callback exceptions.
            try:
                error = chunk.get("error") or chunk.get("message")
                if error:
                    return True
                choices = chunk.get("choices")
                if choices:
                    choice = choices[0]
                    content = choice.get("delta", {}).get("content")
                    if content:
                        parts.append(content)
                    finished = choice.get("finish_reason") in ("stop", "length")
            except (AttributeError, KeyError, TypeError):
                error = "Invalid OCR response from llama.cpp"
                return True
            return False

        # Prompt progress allows cancellation before the first text token.
        request.update(stream=True, return_progress=True)
        self._model.handle_chat_completions(request, on_chunk)
        if cancelled.is_set() or error or not finished:
            # xllamacpp queues cancellation on early callback exit. This
            # server has a single slot and the actor serializes OCR calls.
            self._wait_for_idle()
            if cancelled.is_set():
                raise asyncio.CancelledError
            raise RuntimeError(
                str(error or "llama.cpp returned an incomplete OCR response")
            )
        return "".join(parts)

    def _wait_for_idle(self) -> None:
        while True:
            try:
                load = LlamaCppSchedulerLoad._read_scheduler_metrics(self._model)
            except Exception:
                logger.warning("Failed to check the OCRia slot", exc_info=True)
                return
            if load is None:
                logger.warning("OCRia slot metrics unavailable after cancellation")
                return
            if load == (0, 0):
                return
            time.sleep(0.01)

    def ocr(
        self, image: PIL.Image.Image, prompt: Optional[str] = None, **kwargs: Any
    ) -> str:
        return self._ocr(image, kwargs, None)

    def _ocr(
        self,
        image: PIL.Image.Image,
        kwargs: Dict[str, Any],
        cancelled: Optional[threading.Event],
    ) -> str:
        image = self._prepare_image(image)
        if self._model is None:
            self.load()

        with io.BytesIO() as image_buffer:
            image.save(image_buffer, format="PNG")
            image_url = "data:image/png;base64," + base64.b64encode(
                image_buffer.getvalue()
            ).decode("ascii")

        max_tokens = kwargs.get("max_new_tokens", kwargs.get("max_tokens"))
        request: Dict[str, Any] = {
            "model": self._model_uid,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": image_url}}],
                },
            ],
            "stream": False,
            "max_tokens": self.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
            "temperature": kwargs.get("temperature", 0),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for key in ("top_p", "top_k", "stop", "repeat_penalty", "seed"):
            if key in kwargs:
                request[key] = kwargs[key]

        if cancelled is not None:
            return self._unwrap_markdown(
                self._cancellable_completion(request, cancelled)
            )
        response = self._model.handle_chat_completions(request)
        error = response.get("error") or response.get("message")
        if error:
            raise RuntimeError(str(error))
        choices = response.get("choices")
        if not choices:
            raise RuntimeError("llama.cpp returned no OCR choices")
        text = choices[0]["message"].get("content") or ""
        return self._unwrap_markdown(text)
