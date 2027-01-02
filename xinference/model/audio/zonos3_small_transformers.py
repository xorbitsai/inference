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

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ...core.exceptions import InvalidModelRequestError
from .zonos3_mini import SAMPLE_RATE
from .zonos3_small import Zonos3SmallModel
from .zonos3_small_cache import ZAC_SUBDIR, Zonos3SmallCacheManager

if TYPE_CHECKING:
    import numpy as np

SPEAKER_LABEL_INSTRUCTION = "Label each speaker turn as [speaker:k]."


def _maybe_normalize_text(text: str, language: Optional[str]) -> str:
    if not language:
        return text
    try:
        import zyphra_textnorm
    except ImportError:
        return text
    normalizer = getattr(zyphra_textnorm, "normalize", None)
    if callable(normalizer):
        return normalizer(text, language)
    return text


class TransformersZonos3SmallModel(Zonos3SmallModel):
    """Run Zyphra/ZONOS3-Small through Hugging Face Transformers + local ZAC-1."""

    _model: Any = None
    _processor: Any = None
    _audio_tokenizer: Any = None

    def _resolve_codec_path(self) -> str:
        codec_path = self._kwargs.get("codec_path")
        if codec_path is not None:
            path = Path(codec_path)
            if not path.is_dir():
                raise ValueError(f"ZONOS3-Small codec_path does not exist: {path}")
            return str(path)
        local_zac = Path(self._model_path) / ZAC_SUBDIR
        if local_zac.is_dir():
            return str(local_zac)
        hub = getattr(self.model_family, "model_hub", "huggingface") or "huggingface"
        return Zonos3SmallCacheManager.cache_zac_codec(hub)

    def _load_local_processor(
        self, codec_path: str, codec_device: Any, codec_dtype: Any
    ):
        from transformers import (
            AutoFeatureExtractor,
            AutoTokenizer,
            ZacModel,
            Zonos3SmallProcessor,
        )

        # Load ZAC-1 strictly from the local hub-matched cache so
        # ProcessorMixin.get_processor_dict never falls back to Hugging Face Hub.
        audio_tokenizer = (
            ZacModel.from_pretrained(
                codec_path,
                local_files_only=True,
                dtype=codec_dtype,
            )
            .eval()
            .to(codec_device)
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, local_files_only=True
        )
        try:
            feature_extractor = AutoFeatureExtractor.from_pretrained(
                self._model_path, local_files_only=True
            )
        except OSError:
            feature_extractor = AutoFeatureExtractor.from_pretrained(
                codec_path, local_files_only=True
            )

        model_dir = Path(self._model_path)
        processor_cfg_path = model_dir / "processor_config.json"
        processor_cfg: Dict[str, Any] = (
            json.loads(processor_cfg_path.read_text(encoding="utf-8"))
            if processor_cfg_path.is_file()
            else {}
        )
        chat_template_path = model_dir / "chat_template.jinja"
        chat_template = (
            chat_template_path.read_text(encoding="utf-8")
            if chat_template_path.is_file()
            else processor_cfg.get("chat_template")
        )

        init_params = set(inspect.signature(Zonos3SmallProcessor.__init__).parameters)
        init_kwargs: Dict[str, Any] = {}
        key_aliases = {
            "audio_eos_token_id": "audio_stream_eos_id",
            "audio_pad_token_id": "audio_stream_bos_id",
        }
        for key, value in processor_cfg.items():
            if key in {
                "audio_tokenizer",
                "feature_extractor",
                "processor_class",
                "chat_template",
            }:
                continue
            target = key_aliases.get(key, key)
            if target in init_params:
                init_kwargs[target] = value

        processor = Zonos3SmallProcessor(
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            audio_tokenizer=audio_tokenizer,
            chat_template=chat_template,
            **init_kwargs,
        )
        return processor, audio_tokenizer

    def load(self) -> None:
        import torch

        try:
            from transformers import (
                ZacModel,
                Zonos3SmallForConditionalGeneration,
                Zonos3SmallProcessor,
            )
        except ImportError as exc:
            raise ImportError(
                "ZONOS3-Small Transformers requires a transformers build with "
                "Zonos3SmallForConditionalGeneration, Zonos3SmallProcessor, and ZacModel "
                "(install transformers from main or enable the model virtual environment)."
            ) from exc
        _ = (ZacModel, Zonos3SmallProcessor)

        device = torch.device(
            self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("ZONOS3-Small Transformers supports CPU and CUDA.")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("ZONOS3-Small requires an available CUDA device.")

        codec_path = self._resolve_codec_path()
        model_dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        codec_dtype = torch.float32

        self._processor, self._audio_tokenizer = self._load_local_processor(
            codec_path, device, codec_dtype
        )

        load_kwargs: Dict[str, Any] = {
            "local_files_only": True,
            "dtype": model_dtype,
        }
        device_map = self._kwargs.get("device_map")
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        elif device.type == "cuda":
            load_kwargs["device_map"] = "auto"

        self._model = Zonos3SmallForConditionalGeneration.from_pretrained(
            self._model_path, **load_kwargs
        ).eval()
        if "device_map" not in load_kwargs:
            self._model = self._model.to(device)

    def _validate_engine_speech_request(
        self,
        language: Optional[str],
        instructions: Optional[str],
        prompt_text: Optional[str],
        options: Dict[str, Any],
    ) -> None:
        for cfg in ("reference_cfg", "instruction_cfg", "tag_cfg"):
            if cfg in options and options[cfg] != 1.0:
                raise InvalidModelRequestError(
                    f"ZONOS3-Small Transformers does not support {cfg} > 1.0."
                )

    def _run_seed(self, seed: Optional[int]) -> None:
        if seed is None:
            return
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _generate_speech(
        self,
        text: str,
        reference_path: Optional[Path],
        prompt_text: Optional[str],
        language: Optional[str],
        instructions: Optional[str],
        options: Dict[str, Any],
    ) -> "np.ndarray":
        if self._model is None or self._processor is None:
            raise RuntimeError("ZONOS3-Small Transformers model is not loaded.")

        task = options.get("task", "tts")
        normalized_text = _maybe_normalize_text(text, language)
        conversation: List[Dict[str, Any]] = []
        if task == "generate":
            sys_text = (
                f"{instructions}\n{normalized_text}"
                if instructions
                else normalized_text
            )
            conversation.append(
                {"role": "system", "content": [{"type": "text", "text": sys_text}]}
            )
        else:
            system_content: List[Dict[str, Any]] = []
            if reference_path is not None:
                system_content.append({"type": "text", "text": "[speaker:1]"})
                system_content.append({"type": "audio", "path": str(reference_path)})
                if prompt_text:
                    system_content.append({"type": "text", "text": prompt_text})
            if instructions:
                system_content.append({"type": "text", "text": instructions})
            if system_content:
                conversation.append({"role": "system", "content": system_content})
            conversation.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": normalized_text}],
                }
            )

        template_kwargs: Dict[str, Any] = {
            "task": task,
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
        }
        if options.get("pauses"):
            template_kwargs["pauses"] = True

        inputs = self._processor.apply_chat_template(
            conversation, **template_kwargs
        ).to(self._model.device)

        gen_kwargs: Dict[str, Any] = {"return_dict_in_generate": True}
        self._run_seed(options.get("seed"))
        for key in ("max_new_tokens", "top_k", "top_p", "repetition_penalty"):
            if key in options:
                gen_kwargs[key] = options[key]
        if "temperature" in options:
            temp = options["temperature"]
            if temp == 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temp

        outputs = self._model.generate(**inputs, **gen_kwargs)
        audio = self._processor.decode(outputs.audio_sequences, outputs.sequences)
        codec_sr = getattr(
            getattr(self._audio_tokenizer, "config", None), "sampling_rate", SAMPLE_RATE
        )
        if codec_sr != SAMPLE_RATE:
            raise RuntimeError(f"Unexpected ZONOS3-Small sample rate: {codec_sr}")
        return audio.detach().float().cpu().numpy()

    def _run_text_generation(
        self, inputs: Any, *, temperature: float, options: Dict[str, Any]
    ) -> str:
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": options.get("max_new_tokens", 1024),
        }
        self._run_seed(options.get("seed"))
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            if "top_k" in options:
                gen_kwargs["top_k"] = options["top_k"]
            if "top_p" in options:
                gen_kwargs["top_p"] = options["top_p"]
        outputs = self._model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        text = self._processor.decode_text(outputs[:, prompt_len:])
        if isinstance(text, list):
            return text[0].strip() if text else ""
        return str(text).strip()

    def _transcribe(
        self,
        audio_path: Path,
        prompt: Optional[str],
        instructions: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        if self._model is None or self._processor is None:
            raise RuntimeError("ZONOS3-Small Transformers model is not loaded.")

        instruction_parts: List[str] = []
        if instructions:
            instruction_parts.append(instructions)
        if options.get("speaker_labels"):
            instruction_parts.append(SPEAKER_LABEL_INSTRUCTION)
        if prompt:
            instruction_parts.append(prompt)
        combined_prompt = " ".join(instruction_parts) if instruction_parts else None

        inputs = self._processor.apply_transcription_request(
            audio=str(audio_path),
            prompt=combined_prompt,
            pauses=bool(options.get("pauses", False)),
        ).to(self._model.device)
        return self._run_text_generation(
            inputs, temperature=temperature, options=options
        )

    def _translate(
        self,
        audio_path: Path,
        target_language: str,
        prompt: Optional[str],
        temperature: float,
        options: Dict[str, Any],
    ) -> str:
        if self._model is None or self._processor is None:
            raise RuntimeError("ZONOS3-Small Transformers model is not loaded.")

        instruction = f"Translate the speech into {target_language}."
        if prompt:
            instruction = f"{instruction} {prompt}"
        inputs = self._processor.apply_transcription_request(
            audio=str(audio_path),
            prompt=instruction,
            pauses=False,
        ).to(self._model.device)
        return self._run_text_generation(
            inputs, temperature=temperature, options=options
        )

    def _chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        task: str,
        options: Dict[str, Any],
        stream: bool,
    ) -> str:
        if self._model is None or self._processor is None:
            raise RuntimeError("ZONOS3-Small Transformers model is not loaded.")

        conversation: List[Dict[str, Any]] = []
        for message in messages:
            role = "system" if message["role"] == "developer" else message["role"]
            content: List[Dict[str, Any]] = []
            for part in message["parts"]:
                if part["type"] == "audio":
                    content.append({"type": "audio", "path": str(part["audio_path"])})
                else:
                    content.append({"type": "text", "text": part["text"]})
            conversation.append({"role": role, "content": content})

        template_kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
        }
        if task == "caption":
            template_kwargs["task"] = "caption"
        inputs = self._processor.apply_chat_template(
            conversation, **template_kwargs
        ).to(self._model.device)
        temperature = float(options.get("temperature", 0.0))
        return self._run_text_generation(
            inputs, temperature=temperature, options=options
        )
