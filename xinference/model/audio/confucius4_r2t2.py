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


"""Stable-prefix WebSocket ASR using Youdao's two R2T2 decoders."""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from ...core.exceptions import InvalidModelRequestError
from ...core.realtime.protocol import RealtimeError
from ..realtime import RealtimeSession
from ..utils import has_cuda_device
from .engine_family import AudioEngineModel
from .funasr_realtime import join_sentence_texts
from .vllm import PCM_FORMAT, transcription_language

if TYPE_CHECKING:
    from .core import AudioModelFamilyV2

_FAMILY = "confucius4_r2t2"
_SAMPLE_RATE = 16000
_LOOKAHEAD = 160 * 16
# The auto-language header takes four tokens for Cantonese and Macedonian.
_MAX_AUTO_LANGUAGE_HEADER_TOKENS = 4
# Both SDKs retain audio_accum. Prefer a sentence boundary after one
# minute, with the official server's hard limit for continuous speech.
_SOFT_WINDOW = 60 * _SAMPLE_RATE
_WINDOW = 90 * _SAMPLE_RATE


def _suffix(text: str, prefix: str) -> str:
    """Keep committed characters even if the SDK normalizes punctuation."""
    if text.startswith(prefix):
        return text[len(prefix) :]
    if len(text) <= len(prefix):
        return ""
    # Avoid publishing an unrelated replacement as a new utterance.
    punctuation = "，。！？、；：,.!?;: "
    if all(
        a == b or (a in punctuation and b in punctuation) for a, b in zip(text, prefix)
    ):
        return text[len(prefix) :]
    return ""


def _stream_options(params: Dict[str, Any]) -> Dict[str, Any]:
    if set(params) - {
        "language",
        "hotwords",
        "context",
        "chunk_size_ms",
        "chunk_size_sec",
        "unfixed_token_num",
    }:
        raise RealtimeError("invalid_config", "Unknown transcription parameter")
    chunk = params.get("chunk_size_ms", 160)
    if "chunk_size_sec" in params:
        seconds = params["chunk_size_sec"]
        if (
            "chunk_size_ms" in params
            or type(seconds) not in (int, float)
            or not 0.08 <= seconds <= 2
        ):
            raise RealtimeError(
                "invalid_config", "Specify one chunk duration (80..2000 ms)"
            )
        chunk = round(seconds * 1000)
        if chunk / 1000 != seconds:
            raise RealtimeError(
                "invalid_config", "Expected a whole number of milliseconds"
            )
    if type(chunk) is not int or not 80 <= chunk <= 2000:
        raise RealtimeError("invalid_config", "chunk_size_ms must be 80..2000")
    unfixed = params.get("unfixed_token_num", 1)
    if type(unfixed) is not int or unfixed not in (0, 1):
        raise RealtimeError("invalid_config", "unfixed_token_num must be 0 or 1")
    try:
        language = transcription_language(params.get("language", "auto"))
    except ValueError as exc:
        raise RealtimeError(
            "invalid_config", "Unsupported transcription language"
        ) from exc
    hotwords = params.get("hotwords", [])
    context = params.get("context", "")
    if (
        not isinstance(context, str)
        or len(context) > 4096
        or not isinstance(hotwords, list)
        or len(hotwords) > 100
        or any(not isinstance(w, str) or not 1 <= len(w) <= 128 for w in hotwords)
    ):
        raise RealtimeError("invalid_config", "Invalid context or hotwords")
    return dict(
        context="\n".join(filter(None, [context, ", ".join(hotwords)])),
        language=language,
        unfixed_chunk_num=0,
        unfixed_token_num=unfixed,
        chunk_size_sec=chunk / 1000,
    )


def _configure_mtmd_logging(native: Any) -> None:
    # The native libmtmd logs the prompt and decoded prefix at DEBUG to
    # stderr by default. Register its public callback on the loaded library.
    import ctypes

    handle = ctypes.CDLL(native.__file__)
    callback = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)

    @callback
    def log(level, message, user_data):
        if level in (3, 4):
            logging.getLogger(__name__).warning(
                "%s", message.decode(errors="replace").strip()
            )

    setter = handle.mtmd_helper_log_set
    setter.argtypes = [callback, ctypes.c_void_p]
    setter.restype = None
    setter(log, None)
    # The native library retains only a pointer, not a Python reference.
    native._xinference_log_callback = log


class _R2T2AudioModel(AudioEngineModel):
    realtime_max_sessions = 2
    engine: str
    model_format: str
    required_libs: Tuple[str, ...] = ("qwen_asr", "transformers", "torch", "numpy")
    # Qwen-ASR 0.0.6 pins the Transformers backend it imports.
    _required_versions = {"qwen-asr": "0.0.6", "transformers": "4.57.6"}
    _native_probe = ""
    _native_hint = ""

    def __init__(
        self, model_uid: str, model_path: str, model_spec: AudioModelFamilyV2, **kwargs
    ):
        self.model_family = model_spec
        self._model_uid = model_uid
        self._model_path = model_path
        self._model: Any = None
        options = kwargs.pop("realtime_options", {})
        if not isinstance(options, dict):
            raise ValueError("realtime_options must be an object")
        self._options = dict(options)
        for key in ("chunk_size_ms", "chunk_size_sec", "unfixed_token_num"):
            if key in kwargs:
                self._options[key] = kwargs.pop(key)
        _stream_options(self._options)
        self._kwargs = kwargs

    @property
    def model_ability(self):
        return self.model_family.model_ability

    @classmethod
    def match(cls, model_family: AudioModelFamilyV2) -> bool:
        return (
            model_family.model_family == _FAMILY
            and model_family.model_format == cls.model_format
            and (model_family.engine or "").lower() == cls.engine.lower()
        )

    @classmethod
    def _version_error(
        cls, versions: Optional[Mapping[str, str]] = None
    ) -> Optional[str]:
        from importlib import metadata

        from packaging.specifiers import SpecifierSet
        from packaging.version import InvalidVersion

        for name, required in cls._required_versions.items():
            try:
                installed = (
                    metadata.version(name) if versions is None else versions[name]
                )
                if installed in SpecifierSet(f"=={required}"):
                    continue
            except (metadata.PackageNotFoundError, KeyError):
                installed = "unknown version"
            except InvalidVersion:
                pass
            return (
                f"Confucius4-R2T2 requires {name}=={required}, "
                f"found {installed}. Enable the model virtual environment."
            )
        return None

    @classmethod
    def check_lib(cls) -> Union[bool, Tuple[bool, str]]:
        available = super().check_lib()
        if available is not True:
            return available
        error = cls._version_error()
        return (False, error) if error else True

    @classmethod
    def check_launch(
        cls,
        enable_virtual_env: bool,
        python_executable: Optional[str],
        model_env: Optional[Mapping[str, str]],
    ) -> None:
        # Managed environments install Python packages after caching. Only
        # llama.cpp needs a manually built extension in the target interpreter.
        if enable_virtual_env and not cls._native_probe:
            return
        if python_executable is not None and model_env is None:
            from ...core.utils import build_subpool_envs_for_python

            model_env = build_subpool_envs_for_python({}, python_executable)
        python = python_executable or sys.executable
        probe = cls._native_probe
        if not enable_virtual_env:
            probe += """
import json
import sys
from importlib import metadata
from importlib.util import find_spec

libraries, distributions = json.load(sys.stdin)
missing = next((lib for lib in libraries if find_spec(lib) is None), None)
versions = {}
for dist in distributions:
    try:
        versions[dist] = metadata.version(dist)
    except metadata.PackageNotFoundError:
        pass
print(json.dumps([missing, versions]))
"""
        try:
            result = subprocess.run(
                [python, "-c", probe],
                input=json.dumps([cls.required_libs, list(cls._required_versions)]),
                env={**os.environ, **(model_env or {})},
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if enable_virtual_env:
                return
            missing, versions = json.loads(result.stdout.splitlines()[-1])
        except subprocess.CalledProcessError as exc:
            reason = (
                exc.stderr.strip().rpartition("\n")[2] or f"exit code {exc.returncode}"
            )
            if cls._native_probe:
                raise ValueError(
                    f"Cannot load qwen3asr_native in {python!r}: {reason}. {cls._native_hint}"
                ) from exc
            raise ValueError(
                f"Cannot check {cls.engine} dependencies in {python!r}: {reason}"
            ) from exc
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            raise ValueError(
                f"Cannot check {cls.engine} dependencies in {python!r}: {exc}"
            ) from exc
        if missing:
            raise ValueError(
                f"Library '{missing}' is not installed in {python!r}. "
                f"Install {missing.replace('_', '-')} or enable the model virtual environment."
            )
        error = cls._version_error(versions)
        if error:
            raise ValueError(f"Cannot launch with {python!r}. {error}")

    def get_realtime_capabilities(self) -> Dict[str, Any]:
        if self._model is None:
            return {}
        return {
            "protocol_versions": [1],
            "tasks": {
                "audio.transcription": {
                    "input_modalities": ["audio"],
                    "output_modalities": ["text"],
                    "input_formats": [PCM_FORMAT],
                    "partial_results": True,
                    "execution_mode": "streaming",
                    "server_vad": False,
                    "request_batching": False,
                }
            },
        }

    def create_realtime_session(self, config, runtime):
        if self._model is None:
            raise ValueError("R2T2 engine is not ready")
        if config["task"] != "audio.transcription":
            raise RealtimeError("unsupported_task", "Expected audio.transcription")
        audio = config["input"].get("audio")
        if (
            config["input"] != {"audio": PCM_FORMAT}
            or type(audio["sample_rate"]) is not int
            or type(audio["channels"]) is not int
        ):
            raise RealtimeError("unsupported_format", "Expected 16 kHz mono pcm_s16le")
        options = dict(self._options)
        params = config.get("parameters", {})
        if "chunk_size_ms" in params or "chunk_size_sec" in params:
            options.pop("chunk_size_sec", None)
            options.pop("chunk_size_ms", None)
        options.update(params)
        return R2T2Session(self, _stream_options(options), runtime)

    def transcriptions(self, *args, **kwargs):
        raise InvalidModelRequestError(
            "Confucius4-R2T2 requires the realtime WebSocket endpoint"
        )

    def stop(self):
        self._model = None


class VLLMR2T2AudioModel(_R2T2AudioModel):
    engine = "vLLM"
    model_format = "pytorch"
    required_libs = (*_R2T2AudioModel.required_libs, "vllm")

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        if platform.system() != "Linux" or not has_cuda_device():
            return False, "Confucius4-R2T2 vLLM requires Linux and NVIDIA CUDA."
        return True

    def load(self):
        from ...thirdparty.confucius4_r2t2.r2t2_asr import R2T2ASRModel

        options = {
            "gpu_memory_utilization": 0.4,
            "limit_mm_per_prompt": {"audio": 1},
            "max_new_tokens": 4,
            **self._kwargs,
        }
        model = R2T2ASRModel.LLM(model=self._model_path, **options)
        # vLLM's own profiling does not exercise the SDK's audio preprocessing
        # and first streaming decode. Compile those before accepting short clips.
        warmup = _stream_options({})
        warmup["chunk_size_sec"] += _LOOKAHEAD / _SAMPLE_RATE
        state = model.init_streaming_state(**warmup)
        model.streaming_transcribe(
            np.zeros(state.chunk_size_samples, dtype=np.float32), state, 4
        )
        model.finish_streaming_transcribe(state, 4)
        self._model = model

    def stop(self):
        engine = getattr(getattr(self._model, "model", None), "llm_engine", None)
        shutdown = getattr(engine, "shutdown", None)
        if shutdown:
            shutdown()
        super().stop()


class LlamaR2T2AudioModel(_R2T2AudioModel):
    engine = "llama.cpp"
    model_format = "ggufv2"
    _native_probe = """
import ctypes
import qwen3asr_native
from qwen3asr_native import Qwen3ASRNative

ctypes.CDLL(qwen3asr_native.__file__).mtmd_helper_log_set
"""
    _native_hint = (
        "Build qwen3asr_native in xinference/thirdparty/confucius4_r2t2 for the "
        "model's Python ABI and CUDA runtime, then add the build's native/ "
        "directory to PYTHONPATH."
    )

    @classmethod
    def check_host(cls) -> Union[bool, Tuple[bool, str]]:
        from importlib.util import find_spec

        # Discovery must not offer to install the native extension via pip.
        if find_spec("qwen3asr_native") is None:
            return False, cls._native_hint
        return True

    def load(self):
        from ...thirdparty.confucius4_r2t2.llama import R2T2LlamaASRModel

        try:
            import qwen3asr_native

            _configure_mtmd_logging(qwen3asr_native)
        except (ImportError, OSError, AttributeError) as exc:
            raise ImportError(
                f"Cannot load qwen3asr_native for {sys.implementation.cache_tag} "
                f"on {platform.machine()}: {exc}. {self._native_hint}"
            ) from exc
        options = dict(self._kwargs)
        if not options.setdefault("use_gpu", has_cuda_device()):
            options.setdefault("n_gpu_layers", 0)
        self._model = R2T2LlamaASRModel.LlamaNative(
            gguf_dir=self._model_path, **options
        )


class R2T2Session(RealtimeSession):
    def __init__(self, owner: _R2T2AudioModel, options: Dict[str, Any], runtime):
        super().__init__(runtime.limits.output_queue_size)
        self._runtime = runtime
        self._options = options
        self._step = round(options["chunk_size_sec"] * _SAMPLE_RATE)
        self._first_budget = (self._step + _LOOKAHEAD) // 1280
        # Leave room for text when the auto-language header can fill the budget.
        if (
            self._first_budget <= _MAX_AUTO_LANGUAGE_HEADER_TOKENS
            and options["language"] is None
        ):
            self._first_budget += _MAX_AUTO_LANGUAGE_HEADER_TOKENS
        self._asr = owner._model
        self._state: Any = None
        self._pcm = bytearray()
        self._total = self._window_start = 0
        self._fixed = self._partial = ""
        self._sentences: list[dict] = []
        self._ended = False

    def _decode(self, pcm: bytes, finish: bool) -> Tuple[str, str, bool]:
        if self._state is None:
            self._state = self._asr.init_streaming_state(**self._options)
            self._budget = self._first_budget
            size = self._step + _LOOKAHEAD
        else:
            size = self._step
        state = self._state
        state.chunk_size_samples = size
        state.chunk_size_sec = size / _SAMPLE_RATE
        if pcm:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            text, fixed = self._asr.streaming_transcribe(audio, state, self._budget)
            fixed = fixed.partition("|")[0]
            elapsed = self._total - self._window_start
            finish = (
                finish
                or elapsed >= _WINDOW
                or (
                    elapsed >= _SOFT_WINDOW
                    and text.rstrip().endswith((".", "!", "?", "。", "！", "？"))
                )
            )
            # Match example.py's adaptive token budget after a wait action.
            base = self._step // 1280
            cap = min(32, max(4, 2 * base))
            self._budget = (
                base if len(fixed) > len(self._fixed) else min(cap, self._budget + 1)
            )
        if finish:
            text = self._asr.finish_streaming_transcribe(state, self._first_budget)
            fixed = text.partition("|")[0]
        return text.partition("|")[0], fixed, finish

    def _snapshot(self, final: bool) -> dict:
        data = {
            "sentences": list(self._sentences),
            "partial": self._partial,
            "duration_ms": self._total // 16,
            "is_final": final,
        }
        if final:
            data["text"] = "".join(item["text"] for item in self._sentences)
        return data

    async def _consume(self, size: int, final: bool = False):
        pcm = bytes(self._pcm[:size])
        del self._pcm[:size]
        self._total += len(pcm) // 2
        if self._state is None and not any(pcm):
            self._window_start = self._total
            return
        text, fixed, reset = await self._runtime.invoke(self._decode, pcm, final)
        if self._closed:
            return
        # Both strings are cumulative within this SDK state. Never publish
        # a replacement for a prefix the client has already committed.
        delta = _suffix(fixed, self._fixed)
        if delta:
            if not self._fixed and self._sentences:
                previous = self._sentences[-1]["text"]
                delta = join_sentence_texts([previous, delta])[len(previous) :]
            self._sentences.append(
                {
                    "start": self._sentences[-1]["end"] if self._sentences else 0,
                    "end": self._total // 16,
                    "text": delta,
                }
            )
            self._fixed = fixed
        partial = "" if reset else _suffix(text, self._fixed)
        if partial and not self._fixed and self._sentences:
            previous = self._sentences[-1]["text"]
            partial = join_sentence_texts([previous, partial])[len(previous) :]
        changed = bool(delta) or partial != self._partial
        self._partial = partial
        if not final and changed:
            await self.emit(self._snapshot(False))
        if reset:
            self._state = None
            self._fixed = ""
            self._window_start = self._total

    async def receive_input(self, frame: bytes) -> None:
        if self._ended or self._closed:
            raise RealtimeError("invalid_state", "Session no longer accepts audio")
        self._pcm.extend(frame)
        if (
            self._total + len(self._pcm) // 2
            > self._runtime.limits.max_duration * _SAMPLE_RATE
        ):
            raise RealtimeError("duration_exceeded", "Maximum audio duration exceeded")
        while not self._closed:
            size = 2 * (self._step + (_LOOKAHEAD if self._state is None else 0))
            if len(self._pcm) < size:
                break
            await self._consume(size)

    async def finish_input(self) -> None:
        if self._ended or self._closed:
            raise RealtimeError("invalid_state", "Session no longer accepts audio")
        self._ended = True
        if len(self._pcm) % 2:
            raise RealtimeError("invalid_audio", "Incomplete PCM16 sample at input.end")
        await self._consume(len(self._pcm), final=True)
        if not self._closed:
            await self.emit(self._snapshot(True))
            await self.end_outputs()

    def observations(self) -> Dict[str, Any]:
        return {"processed_samples": self._total}

    async def close(self, reason: str) -> None:
        await super().close(reason)
        self._pcm.clear()
        self._sentences.clear()
        self._state = self._asr = None
