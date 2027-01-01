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
import math
import threading
import uuid
from functools import partial
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ....device_utils import get_available_device
from ....thirdparty.dtocr.recognition.prompts import PROMPTS as _PROMPTS
from .dt_ocr_cache import RECOGNITION_FILES, complete, layout_path
from .dt_ocr_document import DTDocument, format_table, rgb_frame
from .ocr_family import OCRModel

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2

_Regions = List[Tuple[str, Image.Image]]


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise InvalidModelRequestError(f"{name} must be a positive integer")
    return value


def _generation(options: dict) -> dict:
    tokens = options.get("max_new_tokens", options.get("max_tokens", 16384))
    result = {"max_new_tokens": _positive_int("max_new_tokens", tokens)}
    for key, default in (
        ("temperature", 0.0),
        ("top_p", 0.8),
        ("repetition_penalty", 1.0),
    ):
        value = options.get(key, default)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key != "temperature" and value == 0)
            or (key == "top_p" and value > 1)
        ):
            raise InvalidModelRequestError(f"Invalid {key}")
        result[key] = value
    return result


class DTOCRModel(OCRModel):
    required_libs: Tuple[str, ...] = ("transformers",)
    _default_batch_size = 4

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return (
            model_family.model_name == "DT-OCR-1.0"
            and getattr(model_family, "model_format", None) == "pytorch"
        )

    def __init__(
        self,
        model_uid: str,
        model_path: str,
        device: Optional[str] = None,
        model_spec: Optional["ImageModelFamilyV2"] = None,
        layout_model_path: Optional[str] = None,
        layout_device: str = "auto",
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._device = device
        self._layout_device = layout_device
        self._batch_size = _positive_int(
            "batch_size", self._default_batch_size if batch_size is None else batch_size
        )
        self._layout_path = layout_model_path
        self._document: Optional[DTDocument] = None
        self._kwargs = kwargs
        self._model: Any = None
        self._processor: Any = None

    @property
    def model_ability(self):
        return ["ocr"]

    def load(self) -> None:
        if self._model is not None:
            return
        if not complete(self._model_path, RECOGNITION_FILES):
            raise ValueError(f"Incomplete DT-OCR-1.0 checkpoint in {self._model_path}")
        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self._model_path)
        self._load_engine()
        # Model instances cross an actor boundary before load(). Keep locks local.
        self._layout_lock = asyncio.Lock()
        self._document = DTDocument(partial(layout_path, self._layout_path))

    def _load_engine(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText

        device = torch.device(self._device or get_available_device())
        dtype = torch.float32
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        self._processor.tokenizer.padding_side = "left"
        self._model = (
            AutoModelForImageTextToText.from_pretrained(self._model_path, dtype=dtype)
            .to(device)
            .eval()
        )

    def _prompt(self, task: str) -> str:
        return self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _PROMPTS[task]},
                        {"type": "image"},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _generate(
        self, batch: _Regions, options: dict, cancelled: threading.Event
    ) -> List[str]:
        import torch
        from transformers import StoppingCriteriaList

        inputs = self._processor(
            text=[self._prompt(task) for task, _ in batch],
            images=[image for _, image in batch],
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)
        options = options.copy()
        options["do_sample"] = options["temperature"] > 0
        if not options["do_sample"]:
            options.pop("temperature")
            options.pop("top_p")
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                **options,
                stopping_criteria=StoppingCriteriaList(
                    [lambda *args, **kw: cancelled.is_set()]
                ),
            )
        generated = output[:, inputs["input_ids"].shape[1] :]
        return [
            text.strip()
            for text in self._processor.batch_decode(
                generated, skip_special_tokens=True
            )
        ]

    async def _recognize(self, batch: _Regions, options: dict) -> List[str]:
        from ....core.model import _await_owned_task

        cancelled = threading.Event()
        task = asyncio.create_task(
            asyncio.to_thread(self._generate, batch, options, cancelled)
        )
        return await _await_owned_task(task, on_cancel=cancelled.set)

    async def async_ocr(self, image: Image.Image, **kwargs: Any) -> Any:
        from ....core.model import _await_owned_task

        task = kwargs.get("task", "document")
        table_format = kwargs.get("table_format", "html")
        structured = kwargs.get("return_dict", False)
        if not isinstance(task, str) or task not in (*_PROMPTS, "document"):
            raise InvalidModelRequestError(
                "task must be text, table, formula or document"
            )
        if table_format not in ("html", "otsl"):
            raise InvalidModelRequestError("table_format must be html or otsl")
        if not isinstance(structured, bool):
            raise InvalidModelRequestError("return_dict must be a boolean")
        if not isinstance(image, Image.Image):
            raise InvalidModelRequestError("DT-OCR requires an image")
        options = _generation(kwargs)
        if task != "document":
            from ....thirdparty.dtocr.recognition.cropping import fit_image

            with rgb_frame(image) as crop:
                fit_image(crop)
                [raw] = await self._recognize([(task, crop)], options)
            text = format_table(raw, table_format) if task == "table" else raw
            if structured:
                return {"task": task, "text": text, "raw": raw}
            return text

        # PDF rendering, page selection and numbering belong to the OCR API.
        device = kwargs.get("layout_device", self._layout_device)
        document = self._document
        assert document is not None
        regions: _Regions = []

        def prepare() -> dict:
            page, crops = document.prepare(image, device)
            regions.extend(crops)
            return page

        outputs: List[str] = []
        try:
            # Queue in asyncio so disconnected requests never enter Paddle.
            # Drain active native work before closing any crops it produced.
            async with self._layout_lock:
                page = await _await_owned_task(
                    asyncio.create_task(asyncio.to_thread(prepare))
                )
            for start in range(0, len(regions), self._batch_size):
                batch = regions[start : start + self._batch_size]
                outputs.extend(await self._recognize(batch, options))
        finally:
            for _, crop in regions:
                crop.close()
        result = document.finish(page, outputs, table_format)
        result.pop("page_id", None)
        return result if structured else result["markdown"]

    def stop(self) -> None:
        from ....device_utils import empty_cache

        if self._document is not None:
            self._document.close()
            self._document = None
        self._model = self._processor = None
        empty_cache()


class VLLMDTOCRModel(DTOCRModel):
    required_libs = ("vllm", "transformers")
    allow_batch = True
    _default_batch_size = 32

    def _load_engine(self) -> None:
        from ....utils import dependency_import_guard
        from .vllm import _filter_engine_args, _sanitize_vllm_kwargs

        with dependency_import_guard("vllm"):
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

        config = _filter_engine_args(_sanitize_vllm_kwargs(self._kwargs))
        config.update(
            model=self._model_path, limit_mm_per_prompt={"image": 1, "video": 0}
        )
        config.setdefault("max_model_len", 32768)
        config.setdefault("max_num_seqs", self._batch_size)
        config.setdefault("gpu_memory_utilization", 0.8)
        config.setdefault("mm_processor_cache_gb", 0)
        self._model = AsyncLLM.from_engine_args(AsyncEngineArgs(**config))

    async def _generate_one(self, task: str, image: Image.Image, options: dict) -> str:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        template = self._prompt(task)
        params = options.copy()
        # One placeholder in the chat template expands to the merged vision
        # patches. Account for it without running a second vision encoder.
        processor = self._processor.image_processor
        try:
            patches = processor.get_number_of_image_patches(image.height, image.width)
        except ValueError as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        image_tokens = patches // processor.merge_size**2
        ids = self._processor.tokenizer.encode(template, add_special_tokens=False)
        remaining = self._model.model_config.max_model_len - (
            len(ids) - 1 + image_tokens
        )
        if remaining < 1:
            raise InvalidModelRequestError(
                "The image and prompt exceed max_model_len. Reduce the image size or increase max_model_len."
            )
        params["max_tokens"] = min(params.pop("max_new_tokens"), remaining)
        request_id = uuid.uuid4().hex
        prompt = {"prompt": template, "multi_modal_data": {"image": image}}
        stream = self._model.generate(
            prompt,
            SamplingParams(**params, output_kind=RequestOutputKind.FINAL_ONLY),
            request_id,
        )
        text = None
        try:
            async for result in stream:
                if result.outputs:
                    text = result.outputs[0].text.strip()
            if text is None:
                raise RuntimeError("vLLM returned no DT-OCR result")
            return text
        finally:
            await stream.aclose()

    async def _recognize(self, batch: _Regions, options: dict) -> List[str]:
        jobs = [
            asyncio.create_task(self._generate_one(task, image, options))
            for task, image in batch
        ]
        try:
            return await asyncio.gather(*jobs)
        finally:
            # A failed region must not leave siblings using already closed crops.
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

    def stop(self) -> None:
        from .vllm import _shutdown_vllm_model

        try:
            _shutdown_vllm_model(self._model)
        finally:
            super().stop()
