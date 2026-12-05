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

import concurrent.futures
import logging
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import PIL.Image

from ....device_utils import is_vacc_available
from ....thirdparty.navidc_ocr import MODEL_ARCHITECTURE as NAVIDC_MODEL_ARCHITECTURE
from ....utils import dependency_import_guard
from ...utils import allow_trust_remote_code
from .deepseek_ocr import DeepSeekOCRModel
from .got_ocr2 import GotOCR2Model
from .hunyuan_ocr import HunyuanOCRModel
from .lighton_ocr3 import ThreadedLightOnOCR3Model
from .minicpm_ocr import MiniCPMOCRModel
from .navidc_ocr import NaviDCOCRModel
from .ovisocr2 import OvisOCR2Model
from .ovisocr3 import ThreadedOvisOCR3Model
from .paddleocr_vl import PaddleOCRVLModel
from .teleocr import TeleOCRModel
from .unlimited_ocr2 import UnlimitedOCR2Model

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2

logger = logging.getLogger(__name__)
_navidc_vllm_executor_lock = threading.Lock()
_minicpm_vllm_executor_lock = threading.Lock()
_unlimited_vllm_executor_lock = threading.Lock()


def _load_vllm_model(model_path: str, model_kwargs: Dict[str, Any]):
    with dependency_import_guard("vllm"):
        if is_vacc_available():
            import vllm_vacc  # noqa: F401
        from vllm import LLM

    filtered_kwargs = _filter_engine_args(model_kwargs)
    if filtered_kwargs.keys() != model_kwargs.keys():
        dropped = set(model_kwargs) - set(filtered_kwargs)
        logger.info("Dropping unsupported vLLM args: %s", sorted(dropped))
    import inspect

    llm_params = inspect.signature(LLM.__init__).parameters
    if "task" in llm_params:
        return LLM(model=model_path, task="generate", **filtered_kwargs)
    return LLM(model=model_path, **filtered_kwargs)


def _sanitize_vllm_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    vllm_kwargs = dict(kwargs)
    for key in (
        "device",
        "device_map",
        "torch_dtype",
        "attn_implementation",
        "use_fast",
    ):
        vllm_kwargs.pop(key, None)
    if "cpu_offload" in vllm_kwargs and "cpu_offload_gb" not in vllm_kwargs:
        vllm_kwargs["cpu_offload_gb"] = vllm_kwargs.pop("cpu_offload")
    return vllm_kwargs


def _filter_engine_args(model_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception:  # noqa: BLE001
        return model_kwargs

    import inspect

    valid_keys = set(inspect.signature(EngineArgs.__init__).parameters.keys())
    valid_keys.discard("self")
    return {key: value for key, value in model_kwargs.items() if key in valid_keys}


def _build_sampling_params(kwargs: Dict[str, Any]):
    from vllm import SamplingParams

    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens is None:
        max_tokens = kwargs.pop("max_new_tokens", 2048)

    do_sample = kwargs.pop("do_sample", False)
    temperature = kwargs.pop("temperature", None)
    if temperature is None and not do_sample:
        temperature = 0.0

    top_p = kwargs.pop("top_p", None)
    stop = kwargs.pop("stop", None)
    params: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if top_p is not None:
        params["top_p"] = top_p
    if stop is not None:
        params["stop"] = stop
    return SamplingParams(**params)


def _extract_text(outputs: List[Any]) -> List[str]:
    texts: List[str] = []
    for output in outputs:
        if not output.outputs:
            texts.append("")
            continue
        texts.append((output.outputs[0].text or "").strip())
    return texts


def _shutdown_vllm_model(model: Any) -> None:
    if model is None:
        return
    try:
        shutdown = getattr(model, "shutdown", None)
        if callable(shutdown):
            shutdown()
            return
    except Exception:
        logger.debug("Failed to call vLLM model.shutdown()", exc_info=True)

    engine = getattr(model, "llm_engine", None) or getattr(model, "engine", None)
    if engine is None:
        return
    try:
        engine_shutdown = getattr(engine, "shutdown", None)
        if not callable(engine_shutdown):
            engine_shutdown = getattr(
                getattr(engine, "engine_core", None), "shutdown", None
            )
        if callable(engine_shutdown):
            engine_shutdown()
    except Exception:
        logger.debug("Failed to call vLLM engine.shutdown()", exc_info=True)
    try:
        model_executor = getattr(engine, "model_executor", None)
        executor_shutdown = getattr(model_executor, "shutdown", None)
        if callable(executor_shutdown):
            executor_shutdown()
    except Exception:
        logger.debug("Failed to call vLLM executor.shutdown()", exc_info=True)


class VLLMDeepSeekOCRModel(DeepSeekOCRModel):
    required_libs = ("vllm",)

    def load(self):
        vllm_kwargs = _sanitize_vllm_kwargs(self._kwargs)
        self._model = _load_vllm_model(self._model_path, vllm_kwargs)
        self._tokenizer = self._model.get_tokenizer()

    def stop(self):
        _shutdown_vllm_model(self._model)
        self._model = None
        self._tokenizer = None

    def _prepare_inputs(
        self, prompt: str, image: Union[PIL.Image.Image, List[PIL.Image.Image]]
    ) -> List[Dict[str, Any]]:
        images = image if isinstance(image, list) else [image]
        return [
            {"prompt": prompt, "multi_modal_data": {"image": [img]}} for img in images
        ]

    def ocr(
        self,
        image: Union[PIL.Image.Image, List[PIL.Image.Image]],
        **kwargs,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        if self._model is None:
            self.load()
        assert self._model is not None

        prompt = kwargs.pop("prompt", "<image>\nFree OCR.")
        kwargs.pop("model_size", None)
        kwargs.pop("test_compress", None)
        kwargs.pop("save_results", None)
        kwargs.pop("save_dir", None)
        kwargs.pop("eval_mode", None)

        sampling_params = _build_sampling_params(kwargs)
        inputs = self._prepare_inputs(prompt, image)
        outputs = self._model.generate(inputs, sampling_params)
        texts = _extract_text(outputs)

        def _as_response(text: str) -> Dict[str, Any]:
            return {
                "text": text,
                "model": "deepseek-ocr",
                "engine": "vllm",
                "success": True,
            }

        if isinstance(image, list):
            return [_as_response(text) for text in texts]
        return _as_response(texts[0] if texts else "")

    def visualize_ocr(
        self,
        image: Union[PIL.Image.Image, List[PIL.Image.Image]],
        prompt: str = "<image>\n<|grounding|>Convert the document to markdown.",
        model_size: str = "gundam",
        save_results: bool = False,
        save_dir: Optional[str] = None,
        eval_mode: bool = False,
        **kwargs,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        _ = (model_size, save_results, save_dir, eval_mode)
        response = self.ocr(image=image, prompt=prompt, **kwargs)
        if isinstance(response, list):
            return [
                {
                    **item,
                    "visualization": {
                        "has_annotations": False,
                        "num_bounding_boxes": 0,
                        "num_extracted_images": 0,
                    },
                }
                for item in response
            ]
        response["visualization"] = {
            "has_annotations": False,
            "num_bounding_boxes": 0,
            "num_extracted_images": 0,
        }
        return response


class VLLMUnlimitedOCR2Model(UnlimitedOCR2Model):
    required_libs = ("vllm",)
    PAGE_GUARD = (
        "vllm.model_executor.models.unlimited_ocr2:PageCountGuardLogitsProcessor"
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _run_on_vllm_thread(self, fn, *args, **kwargs):
        # The offline vLLM client must be created and used on the same thread.
        with _unlimited_vllm_executor_lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=f"unlimited-ocr2-{self._model_uid}",
                )
            executor = self._executor
        return executor.submit(fn, *args, **kwargs).result()

    def load(self) -> None:
        import torch

        from ....device_utils import get_available_device

        if torch.device(self._device or get_available_device()).type != "cuda":
            raise ValueError("Unlimited-OCR-2 vLLM requires a CUDA device")
        config = _sanitize_vllm_kwargs(self._kwargs)
        config.setdefault(
            "trust_remote_code", allow_trust_remote_code(self.model_family)
        )
        config.setdefault("gpu_memory_utilization", 0.8)
        config.setdefault("max_num_batched_tokens", 2048)
        config.setdefault("enable_prefix_caching", False)
        config.setdefault("limit_mm_per_prompt", {"image": 32})
        processors = list(config.get("logits_processors") or [])
        if self.PAGE_GUARD not in processors:
            processors.append(self.PAGE_GUARD)
        config["logits_processors"] = processors
        try:
            self._model = self._run_on_vllm_thread(
                _load_vllm_model, self._model_path, config
            )
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        try:
            if self._model is not None:
                self._run_on_vllm_thread(_shutdown_vllm_model, self._model)
        finally:
            self._model = None
            with _unlimited_vllm_executor_lock:
                executor, self._executor = self._executor, None
            if executor is not None:
                executor.shutdown(wait=False)

    def ocr(
        self,
        image: Union[PIL.Image.Image, List[PIL.Image.Image]],
        prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        images = image if isinstance(image, list) else [image]
        if not images or not all(isinstance(img, PIL.Image.Image) for img in images):
            raise ValueError(
                "Input must be a PIL Image or a non-empty list of PIL Images"
            )
        model_size = kwargs.pop("model_size", "gundam")
        if model_size not in ("gundam", "base"):
            raise ValueError("model_size must be 'gundam' or 'base'")
        # Preserve the Transformers adapter's non-crop default for page lists.
        crop_mode = kwargs.pop(
            "crop_mode", model_size == "gundam" and not isinstance(image, list)
        )
        text = self._normalize_prompt(prompt)
        prefix = "<PAGE><image>" * len(images)
        if "<image>" in text or "<PAGE>" in text:
            if (
                not text.startswith(prefix)
                or text.count("<image>") != len(images)
                or text.count("<PAGE>") != len(images)
            ):
                raise ValueError("Prompt must contain one <PAGE><image> per image")
        else:
            text = prefix + text

        from vllm import SamplingParams

        max_tokens = kwargs.pop("max_tokens", None)
        if max_tokens is None:
            max_tokens = kwargs.pop("max_new_tokens", 8192 * len(images))
        do_sample = kwargs.pop("do_sample", False)
        temperature = kwargs.pop("temperature", None)
        sampling_kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": (
                temperature if temperature is not None else (1.0 if do_sample else 0.0)
            ),
            "skip_special_tokens": False,
            "extra_args": {"max_page_tokens": kwargs.pop("max_page_tokens", 20000)},
        }
        for key in (
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "stop",
            "seed",
        ):
            if key in kwargs:
                sampling_kwargs[key] = kwargs[key]
        sampling_params = SamplingParams(**sampling_kwargs)
        inputs = [
            {
                "prompt": text,
                "multi_modal_data": {"image": [img.convert("RGB") for img in images]},
                "mm_processor_kwargs": {"crop_mode": crop_mode},
            }
        ]
        if self._model is None:
            self.load()
        assert self._model is not None
        outputs = self._run_on_vllm_thread(
            self._model.generate, inputs, sampling_params
        )
        texts = _extract_text(outputs)
        return texts[0] if texts else ""


class VLLMGotOCR2Model(GotOCR2Model):
    required_libs = ("vllm",)


class VLLMHunyuanOCRModel(HunyuanOCRModel):
    required_libs = ("vllm",)

    def load(self):
        from transformers import AutoProcessor

        vllm_kwargs = _sanitize_vllm_kwargs(self._kwargs)
        self._model = _load_vllm_model(self._model_path, vllm_kwargs)
        self._tokenizer = self._model.get_tokenizer()
        self._processor = AutoProcessor.from_pretrained(
            self._model_path,
            use_fast=False,
            trust_remote_code=allow_trust_remote_code(self.model_family),
        )

    def stop(self):
        _shutdown_vllm_model(self._model)
        self._model = None
        self._tokenizer = None
        self._processor = None

    def _build_prompt(self, image: PIL.Image.Image, prompt: str) -> str:
        processor = self._processor
        assert processor is not None
        messages = [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def ocr(
        self,
        image: Union[PIL.Image.Image, List[PIL.Image.Image]],
        prompt: Optional[str] = None,
        **kwargs,
    ) -> Union[str, List[str]]:
        if self._model is None or self._processor is None:
            self.load()
        assert self._model is not None

        if prompt is None:
            prompt = (
                "Detect and recognize text within images, then output the text "
                "coordinates in a formatted manner."
            )

        if isinstance(image, list):
            prompts = [self._build_prompt(img, prompt) for img in image]
            inputs = [
                {"prompt": text, "multi_modal_data": {"image": [img]}}
                for text, img in zip(prompts, image)
            ]
        else:
            text = self._build_prompt(image, prompt)
            inputs = [{"prompt": text, "multi_modal_data": {"image": [image]}}]

        sampling_params = _build_sampling_params(kwargs)
        outputs = self._model.generate(inputs, sampling_params)
        texts = _extract_text(outputs)

        if isinstance(image, list):
            return texts
        return texts[0] if texts else ""


class VLLMNaviDCOCRModel(NaviDCOCRModel):
    required_libs = ("vllm",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._vllm_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _run_on_vllm_thread(self, fn, *args, **kwargs):
        # The offline client requires creation and inference on the same thread.
        # A dedicated worker preserves that affinity without blocking the actor loop.
        executor = self._vllm_executor
        if executor is None:
            with _navidc_vllm_executor_lock:
                if self._vllm_executor is None:
                    self._vllm_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix=f"navidc-vllm-{self._model_uid}",
                    )
                executor = self._vllm_executor
        return executor.submit(fn, *args, **kwargs).result()

    def load(self):
        from transformers import AutoProcessor

        vllm_kwargs = _sanitize_vllm_kwargs(self._kwargs)
        hf_overrides = vllm_kwargs.pop("hf_overrides", None) or {}
        if not isinstance(hf_overrides, dict):
            raise TypeError("NaviDC-OCR requires hf_overrides to be a dictionary")
        hf_overrides = dict(hf_overrides)
        hf_overrides["architectures"] = [NAVIDC_MODEL_ARCHITECTURE]
        vllm_kwargs["hf_overrides"] = hf_overrides
        vllm_kwargs.setdefault(
            "trust_remote_code", allow_trust_remote_code(self.model_family)
        )
        vllm_kwargs.setdefault("gpu_memory_utilization", 0.7)
        vllm_kwargs.setdefault("max_model_len", 16384)

        try:
            self._model = self._run_on_vllm_thread(
                _load_vllm_model, self._model_path, vllm_kwargs
            )
            self._processor = AutoProcessor.from_pretrained(
                self._model_path,
                trust_remote_code=allow_trust_remote_code(self.model_family),
                use_fast=True,
            )
        except Exception:
            self.stop()
            raise

    def stop(self):
        try:
            self._run_on_vllm_thread(_shutdown_vllm_model, self._model)
        except Exception:
            logger.exception("Failed to shut down NaviDC-OCR vLLM model")
        finally:
            self._model = None
            self._processor = None
            with _navidc_vllm_executor_lock:
                executor = self._vllm_executor
                self._vllm_executor = None
            if executor is not None:
                executor.shutdown(wait=False)

    def _build_prompt(self, prompt: str, system_prompt: str) -> str:
        processor = self._processor
        assert processor is not None
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def ocr(
        self,
        image: PIL.Image.Image,
        prompt: Optional[str] = None,
        **kwargs,
    ) -> str:
        if self._model is None or self._processor is None:
            self.load()
        assert self._model is not None

        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        image = image.convert("RGB")
        normalized_prompt = self._normalize_prompt(prompt)

        system_prompt = kwargs.pop("system_prompt", self.DEFAULT_SYSTEM_PROMPT)
        chat_prompt = self._build_prompt(
            normalized_prompt,
            system_prompt,
        )
        inputs = [
            {
                "prompt": chat_prompt,
                "multi_modal_data": {"image": [image]},
            }
        ]

        kwargs.pop("use_cache", None)
        kwargs.setdefault("max_new_tokens", 4096)
        sampling_params = _build_sampling_params(kwargs)
        outputs = self._run_on_vllm_thread(
            self._model.generate, inputs, sampling_params
        )
        texts = _extract_text(outputs)
        return texts[0] if texts else ""


class VLLMTeleOCRModel(VLLMNaviDCOCRModel, TeleOCRModel):
    """TeleOCR uses the NaviDC architecture and vLLM adapter."""


class VLLMOvisOCR2Model(OvisOCR2Model):
    required_libs = ("vllm",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tokenizer = None

    def load(self):
        vllm_kwargs = _sanitize_vllm_kwargs(self._kwargs)
        self._model = _load_vllm_model(self._model_path, vllm_kwargs)
        self._tokenizer = self._model.get_tokenizer()

    def stop(self):
        _shutdown_vllm_model(self._model)
        self._model = None
        self._tokenizer = None

    def _build_prompt(self, prompt: str) -> str:
        tokenizer = self._tokenizer
        assert tokenizer is not None
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def ocr(
        self,
        image: PIL.Image.Image,
        prompt: Optional[str] = None,
        filter_imgtags: bool = True,
        **kwargs,
    ) -> str:
        if self._model is None or self._tokenizer is None:
            self.load()
        assert self._model is not None

        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        image = image.convert("RGB")
        text = self._build_prompt(prompt or self.DEFAULT_PROMPT)
        inputs = [
            {
                "prompt": text,
                "multi_modal_data": {"image": image},
                "mm_processor_kwargs": {
                    "images_kwargs": {
                        "min_pixels": 448 * 448,
                        "max_pixels": 2880 * 2880,
                    }
                },
            }
        ]

        kwargs.setdefault("max_new_tokens", 16384)
        sampling_params = _build_sampling_params(kwargs)
        outputs = self._model.generate(inputs, sampling_params)
        texts = _extract_text(outputs)
        return self._postprocess_output(texts[0], filter_imgtags) if texts else ""


class VLLMOvisOCR3Model(ThreadedOvisOCR3Model):
    required_libs = ("vllm",)

    def load(self) -> None:
        vllm_kwargs = _sanitize_vllm_kwargs(self._kwargs)
        # These are processor arguments rather than EngineArgs.
        vllm_kwargs.pop("min_pixels", None)
        vllm_kwargs.pop("max_pixels", None)
        vllm_kwargs.setdefault("gpu_memory_utilization", 0.8)
        vllm_kwargs.setdefault("gdn_prefill_backend", "triton")
        vllm_kwargs.setdefault("limit_mm_per_prompt", {"image": 1})
        self._model = self._run_on_engine_thread(
            _load_vllm_model, self._model_path, vllm_kwargs
        )
        try:
            self._processor = self._run_on_engine_thread(self._model.get_tokenizer)
        except Exception:
            self.stop()
            raise

    def _shutdown_model(self) -> None:
        _shutdown_vllm_model(self._model)

    def ocr(
        self,
        image: PIL.Image.Image,
        prompt: Optional[str] = None,
        filter_imgtags: bool = True,
        **kwargs: Any,
    ) -> str:
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
        from vllm import SamplingParams

        if self._model is None or self._processor is None:
            self.load()
        assert self._model is not None
        assert self._processor is not None
        normalized_prompt = self._normalize_prompt(prompt)
        text = self._processor.apply_chat_template(
            self._messages(normalized_prompt),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = [
            {
                "prompt": text,
                "multi_modal_data": {"image": [image.convert("RGB")]},
                "mm_processor_kwargs": {
                    "images_kwargs": {
                        "min_pixels": self._kwargs.get("min_pixels", self.MIN_PIXELS),
                        "max_pixels": self._kwargs.get("max_pixels", self.MAX_PIXELS),
                    }
                },
            }
        ]
        sampling_kwargs = self._generation_kwargs(kwargs)
        sampling_kwargs.pop("use_cache", None)
        do_sample = sampling_kwargs.pop("do_sample", False)
        sampling_kwargs["max_tokens"] = sampling_kwargs.pop("max_new_tokens")
        sampling_kwargs.setdefault("temperature", 1.0 if do_sample else 0.0)
        outputs = self._run_on_engine_thread(
            self._model.generate, inputs, SamplingParams(**sampling_kwargs)
        )
        text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        return self._process_output(text, normalized_prompt, filter_imgtags)


class VLLMPaddleOCRVLModel(PaddleOCRVLModel):
    required_libs = ("vllm",)

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        return model_family.model_name == "PaddleOCR-VL-1.8"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The worker serializes the adapter before load().
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _run_on_engine_thread(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        assert self._executor is not None
        return self._executor.submit(fn, *args, **kwargs).result()

    def load(self) -> None:
        if self._model_path is None:
            raise ValueError("PaddleOCR-VL-1.8 requires a model path.")
        config = _sanitize_vllm_kwargs(self._kwargs)
        # The sizing arguments below use the native processor's size fields.
        config["trust_remote_code"] = False
        config.setdefault("max_model_len", 8192)
        config.setdefault("max_num_batched_tokens", 16384)
        config.setdefault("max_num_seqs", 8)
        config.setdefault("enable_prefix_caching", False)
        config.setdefault("mm_processor_cache_gb", 0)
        config.setdefault("limit_mm_per_prompt", {"image": 1})
        if "gpu_memory_utilization" not in config:
            config["gpu_memory_utilization"] = 0.25
            # Keep the default cache size independent of total device memory.
            config.setdefault("kv_cache_memory_bytes", 1 << 30)

        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            model = self._run_on_engine_thread(
                _load_vllm_model, self._model_path, config
            )
            self._model = model
            self._processor = self._run_on_engine_thread(model.get_tokenizer)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        try:
            if self._model is not None:
                self._run_on_engine_thread(_shutdown_vllm_model, self._model)
        finally:
            self._model = None
            self._processor = None
            executor, self._executor = self._executor, None
            if executor is not None:
                executor.shutdown(wait=True)

    def _process_single(
        self, image: PIL.Image.Image, prompt: str, max_new_tokens: int, task: str
    ) -> str:
        from vllm import SamplingParams

        assert self._processor is not None
        assert self._model is not None
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = [
            {
                "prompt": text,
                "multi_modal_data": {"image": self._prepare_image(image, task)},
                "mm_processor_kwargs": {
                    "size": {
                        "shortest_edge": 144 * 28 * 28,
                        "longest_edge": self._max_image_pixels(task),
                    }
                },
            }
        ]
        outputs = self._run_on_engine_thread(
            self._model.generate,
            inputs,
            SamplingParams(
                max_tokens=max_new_tokens, temperature=0.0, detokenize=False
            ),
        )
        if not outputs or not outputs[0].outputs:
            return ""
        # Keep special tokens used by OTSL and remove only the final EOS.
        token_ids = list(outputs[0].outputs[0].token_ids)
        if token_ids[-1:] == [self._processor.eos_token_id]:
            token_ids.pop()
        return self._processor.decode(token_ids)


class VLLMLightOnOCR3Model(ThreadedLightOnOCR3Model):
    required_libs = ("vllm",)

    def load(self) -> None:
        config = _sanitize_vllm_kwargs(self._kwargs)
        config.setdefault(
            "trust_remote_code", allow_trust_remote_code(self.model_family)
        )
        config.setdefault("max_model_len", self._context_length)
        config.setdefault("limit_mm_per_prompt", {"image": 1, "video": 0})
        config.setdefault("mm_processor_cache_gb", 0)
        config.setdefault("enable_prefix_caching", False)
        try:
            self._model = self._run_on_engine_thread(
                _load_vllm_model, self._model_path, config
            )
            self._processor = self._run_on_engine_thread(self._model.get_tokenizer)
        except Exception:
            self.stop()
            raise

    def _shutdown_model(self) -> None:
        _shutdown_vllm_model(self._model)

    def ocr(
        self, image: PIL.Image.Image, prompt: Optional[str] = None, **kwargs: Any
    ) -> str:
        from vllm import SamplingParams

        image = self._prepare_image(image)
        if self._model is None or self._processor is None:
            self.load()
        assert self._model is not None
        assert self._processor is not None
        text = self._processor.apply_chat_template(
            self._messages(prompt),
            tokenize=False,
            add_generation_prompt=True,
            **self._chat_template_kwargs,
        )
        inputs = [{"prompt": text, "multi_modal_data": {"image": image}}]
        sampling_kwargs = self._generation_kwargs(kwargs)
        sampling_kwargs.pop("use_cache", None)
        sampling_kwargs["max_tokens"] = sampling_kwargs.pop("max_new_tokens")
        if sampling_kwargs.pop("do_sample", True):
            sampling_kwargs.setdefault("temperature", 0.1)
        else:
            sampling_kwargs["temperature"] = 0.0
        outputs = self._run_on_engine_thread(
            self._model.generate, inputs, SamplingParams(**sampling_kwargs)
        )
        texts = _extract_text(outputs)
        return texts[0] if texts else ""


class VLLMMiniCPMOCRModel(MiniCPMOCRModel):
    required_libs = ("vllm",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _run_on_vllm_thread(self, fn, *args, **kwargs):
        # vLLM's offline client must be created and used on the same thread.
        with _minicpm_vllm_executor_lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=f"minicpm-ocr-{self._model_uid}"
                )
            executor = self._executor
        return executor.submit(fn, *args, **kwargs).result()

    def load(self) -> None:
        config = _sanitize_vllm_kwargs(self._kwargs)
        config.setdefault(
            "trust_remote_code", allow_trust_remote_code(self.model_family)
        )
        config.setdefault("max_model_len", 40960)
        config.setdefault("limit_mm_per_prompt", {"image": 1, "video": 0})
        config.setdefault("mm_processor_kwargs", {"downsample_mode": "4x"})
        try:
            self._model = self._run_on_vllm_thread(
                _load_vllm_model, self._model_path, config
            )
            self._tokenizer = self._run_on_vllm_thread(self._model.get_tokenizer)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        try:
            if self._model is not None:
                self._run_on_vllm_thread(_shutdown_vllm_model, self._model)
        finally:
            self._model = None
            self._tokenizer = None
            with _minicpm_vllm_executor_lock:
                executor, self._executor = self._executor, None
            if executor is not None:
                executor.shutdown(wait=False)

    def ocr(
        self, image: PIL.Image.Image, prompt: Optional[str] = None, **kwargs: Any
    ) -> str:
        image = self._prepare_image(image)
        if self._model is None or self._tokenizer is None:
            self.load()
        assert self._model is not None
        assert self._tokenizer is not None
        text = self._tokenizer.apply_chat_template(
            self._messages(image, prompt),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for key in self.NON_GENERATION_KWARGS + ("use_cache",):
            kwargs.pop(key, None)
        kwargs.setdefault("max_new_tokens", 4096)
        inputs = [{"prompt": text, "multi_modal_data": {"image": image}}]
        sampling_params = _build_sampling_params(kwargs)
        outputs = self._run_on_vllm_thread(
            self._model.generate, inputs, sampling_params
        )
        texts = _extract_text(outputs)
        return texts[0] if texts else ""
