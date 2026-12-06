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

import base64
import io
import sys
from typing import TYPE_CHECKING, Any, Optional, Union

import httpx
import PIL.Image
from packaging.version import Version

from ....core.exceptions import InvalidModelRequestError
from ....device_utils import get_available_device
from ....utils import dependency_import_guard, get_model_python_version
from ...utils import allow_trust_remote_code
from .lighton_ocr3 import ThreadedLightOnOCR3Model
from .ovisocr3 import ThreadedOvisOCR3Model
from .unlimited_ocr2 import UnlimitedOCR2Model

if TYPE_CHECKING:
    from ..core import ImageModelFamilyV2


class SGLangLightOnOCR3Model(ThreadedLightOnOCR3Model):
    required_libs = ("sglang", "transformers")

    @classmethod
    def match(cls, model_family: "ImageModelFamilyV2") -> bool:
        # SGLang's LightOnOCR loader expects the older LightOnOCR-2 weights.
        return (
            super().match(model_family) and model_family.model_name != "LightOnOCR-3-1B"
        )

    def load(self) -> None:
        from sglang import Engine
        from transformers import AutoTokenizer

        from ...llm.sglang.runtime import prepare_jit_cache

        prepare_jit_cache()
        config = self._kwargs.copy()
        for key in ("cpu_offload", "device_map", "torch_dtype", "attn_implementation"):
            config.pop(key, None)
        trust_remote_code = allow_trust_remote_code(self.model_family)
        config.setdefault("trust_remote_code", trust_remote_code)
        config.setdefault("context_length", self._context_length)
        config.setdefault("mem_fraction_static", 0.8)
        self._processor = AutoTokenizer.from_pretrained(
            self._model_path, trust_remote_code=trust_remote_code
        )
        try:
            self._model = self._run_on_engine_thread(
                Engine, model_path=self._model_path, **config
            )
        except Exception:
            self.stop()
            raise

    def _validate_sampling_seed(self, sampling_params: dict) -> None:
        server_args = self._model.server_args
        resolved_dict = getattr(server_args, "resolved_dict", None)
        deterministic = (
            resolved_dict()["enable_deterministic_inference"]
            if resolved_dict is not None
            else server_args.enable_deterministic_inference
        )
        if deterministic:
            return

        # Match the scheduler's greedy decision after SGLang applies model
        # defaults and normalizes near-zero temperatures to top_k=1.
        manager = self._model.tokenizer_manager
        defaults = manager.preferred_sampling_params or {}
        effective = manager.sampling_params_class(**{**defaults, **sampling_params})
        if (
            effective.top_k > 1
            and effective.max_new_tokens != 0
            and (getattr(effective, "beam_width", None) or 1) <= 1
        ):
            raise InvalidModelRequestError(
                "Seeded sampling requires deterministic inference in the SGLang engine. "
                "Relaunch the model with enable_deterministic_inference=True, "
                "omit the seed, or use greedy decoding."
            )

    def ocr(
        self, image: PIL.Image.Image, prompt: Optional[str] = None, **kwargs: Any
    ) -> str:
        image = self._prepare_image(image)
        if self._model is None or self._processor is None:
            self.load()
        sampling_params = self._generation_kwargs(kwargs)
        sampling_params.pop("use_cache", None)
        if sampling_params.pop("do_sample", True):
            sampling_params.setdefault("temperature", 0.1)
        else:
            sampling_params["temperature"] = 0.0
        seed = sampling_params.pop("seed", None)
        if seed is not None and sampling_params.get("sampling_seed") is None:
            sampling_params["sampling_seed"] = seed
        if sampling_params.get("sampling_seed") is not None:
            self._validate_sampling_seed(sampling_params)
        text = self._processor.apply_chat_template(
            self._messages(prompt),
            tokenize=False,
            add_generation_prompt=True,
            **self._chat_template_kwargs,
        )
        output = self._run_on_engine_thread(
            self._model.generate,
            prompt=text,
            image_data=image,
            sampling_params=sampling_params,
        )
        return (output.get("text") or "").strip()


class SGLangOvisOCR3Model(ThreadedOvisOCR3Model):
    required_libs = ("sglang", "transformers")  # type: ignore[assignment]

    def load(self) -> None:
        from sglang import Engine
        from transformers import AutoTokenizer

        model_kwargs = self._kwargs.copy()
        for key in ("cpu_offload", "device_map", "torch_dtype", "attn_implementation"):
            model_kwargs.pop(key, None)
        min_pixels = model_kwargs.pop("min_pixels", self.MIN_PIXELS)
        max_pixels = model_kwargs.pop("max_pixels", self.MAX_PIXELS)
        model_kwargs.setdefault(
            "trust_remote_code", allow_trust_remote_code(self.model_family)
        )
        model_kwargs.setdefault("mem_fraction_static", 0.8)
        model_kwargs.setdefault(
            "mm_process_config",
            {"image": {"min_pixels": min_pixels, "max_pixels": max_pixels}},
        )
        # Load the tokenizer before allocating the engine's worker processes.
        self._processor = AutoTokenizer.from_pretrained(
            self._model_path,
            trust_remote_code=allow_trust_remote_code(self.model_family),
        )
        try:
            self._model = self._run_on_engine_thread(
                Engine, model_path=self._model_path, **model_kwargs
            )
        except Exception:
            self.stop()
            raise

    def ocr(
        self,
        image: PIL.Image.Image,
        prompt: Optional[str] = None,
        filter_imgtags: bool = True,
        **kwargs: Any,
    ) -> str:
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Input must be a PIL Image")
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
        sampling_params = self._generation_kwargs(kwargs)
        sampling_params.pop("use_cache", None)
        do_sample = sampling_params.pop("do_sample", False)
        sampling_params.setdefault("temperature", 1.0 if do_sample else 0.0)
        output = self._run_on_engine_thread(
            self._model.generate,
            prompt=text,
            image_data=image.convert("RGB"),
            sampling_params=sampling_params,
        )
        return self._process_output(output["text"], normalized_prompt, filter_imgtags)


class SGLangUnlimitedOCR2Model(UnlimitedOCR2Model):
    required_libs = ("sglang",)
    # Platform and interpreter checks do not need installed model dependencies.
    preflight_with_virtualenv = True

    @classmethod
    def preflight(
        cls,
        model_spec: Optional["ImageModelFamilyV2"],
        model_engine: str,
        *,
        python_executable: Optional[str] = None,
    ) -> None:
        if sys.platform != "linux":
            raise ValueError("Unlimited-OCR-2 SGLang requires Linux with NVIDIA CUDA")
        version = get_model_python_version(
            python_executable, model_name="Unlimited-OCR-2"
        )
        if not (3, 11) <= version < (3, 14):
            raise ValueError(
                "Unlimited-OCR-2 SGLang requires Python 3.11 through 3.13 "
                f"(found {version[0]}.{version[1]})."
            )

    def load(self) -> None:
        import torch

        from ...llm.sglang.runtime import prepare_jit_cache, reserve_runtime_port

        self.preflight(self.model_family, "sglang")
        if (
            torch.device(self._device or get_available_device()).type != "cuda"
            or torch.version.hip is not None
        ):
            raise ValueError("Unlimited-OCR-2 SGLang requires Linux with NVIDIA CUDA")

        prepare_jit_cache()
        with dependency_import_guard("sglang"):
            from sglang import Runtime, __version__

        if Version(__version__) < Version("1.0.0"):
            raise ValueError("Unlimited-OCR-2 requires SGLang 1.0.0 or newer")
        config = self._kwargs.copy()
        for key in ("cpu_offload", "device_map", "torch_dtype", "attn_implementation"):
            config.pop(key, None)
        config.setdefault(
            "trust_remote_code", allow_trust_remote_code(self.model_family)
        )
        config.setdefault("mem_fraction_static", 0.8)
        config.setdefault("served_model_name", self._model_uid)
        config.setdefault("uocr_max_page_tokens", 20000)
        # The Python Engine API does not expose request-level image modes.
        config.update(host="127.0.0.1", chat_template="unlimited-ocr", device="cuda")
        requested_port = config.pop("port", None)
        with reserve_runtime_port(requested_port) as port:
            model = Runtime(model_path=self._model_path, port=port, **config)
            if model.server_args.port != port:
                model.shutdown()
                raise ValueError(
                    f"SGLang Runtime did not bind to the reserved port {port}"
                )
            self._model = model

    def stop(self) -> None:
        model, self._model = self._model, None
        if model is not None:
            model.shutdown()

    def ocr(
        self,
        image: Union[PIL.Image.Image, list[PIL.Image.Image]],
        prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        images = image if isinstance(image, list) else [image]
        if not images or not all(isinstance(img, PIL.Image.Image) for img in images):
            raise InvalidModelRequestError(
                "Input must be a PIL Image or a non-empty list of PIL Images"
            )
        if prompt is not None and not isinstance(prompt, str):
            raise InvalidModelRequestError("`prompt` must be a string or null")
        try:
            text = self._prepare_page_prompt(prompt, len(images))
        except ValueError as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        mode = kwargs.get("model_size", "base" if isinstance(image, list) else "gundam")
        if mode not in ("tiny", "small", "base", "large", "gundam"):
            raise InvalidModelRequestError(
                "model_size must be 'tiny', 'small', 'base', 'large', or 'gundam'"
            )
        if "crop_mode" in kwargs:
            crop_mode = kwargs["crop_mode"]
            if not isinstance(crop_mode, bool):
                raise InvalidModelRequestError("crop_mode must be a boolean")
            mode = "gundam" if crop_mode else "base"

        content: list[dict[str, Any]] = []
        for page in images:
            with io.BytesIO() as buffer, page.convert("RGB") as rgb_page:
                rgb_page.save(buffer, format="PNG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        content.append({"type": "text", "text": text})
        max_tokens = kwargs.get("max_tokens")
        if max_tokens is None:
            max_tokens = kwargs.get("max_new_tokens", 8192 * len(images))
        temperature = kwargs.get("temperature")
        if temperature is None:
            temperature = 1.0 if kwargs.get("do_sample", False) else 0.0
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": content}],
            "images_config": {"image_mode": mode},
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "skip_special_tokens": False,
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
                payload[key] = kwargs[key]
        if kwargs.get("max_page_tokens") is not None:
            payload["doc_split_options"] = {
                "max_page_tokens": kwargs["max_page_tokens"]
            }

        if self._model is None:
            self.load()
        model = self._model
        assert model is not None
        payload["model"] = model.server_args.served_model_name
        api_key = model.server_args.api_key
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with httpx.Client(
            trust_env=False, timeout=httpx.Timeout(None, connect=10.0)
        ) as client:
            response = client.post(
                f"{model.url}/v1/chat/completions", json=payload, headers=headers
            )
        if response.status_code in (400, 422):
            message = f"SGLang rejected the OCR request (HTTP {response.status_code})"
            try:
                error = response.json()
            except ValueError:
                error = None
            if isinstance(error, dict):
                error = error.get("error", error)
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    message = error["message"]
            raise InvalidModelRequestError(message)
        response.raise_for_status()
        result = response.json()
        if (result.get("metadata") or {}).get("doc_split_complete") is False:
            raise RuntimeError("SGLang did not complete OCR for every document window")
        return (result["choices"][0]["message"]["content"] or "").strip()
