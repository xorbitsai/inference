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


"""Shared framing for models trained to listen and generate on the same clock."""

from __future__ import annotations

import base64
import io
import uuid
from abc import abstractmethod
from typing import Any, AsyncIterator, Dict, List, Tuple

from ...core.realtime.protocol import RealtimeError
from ..audio.realtime import PCM_FORMAT
from ..realtime import DuplexSession
from .core import LLM

TASK = "full_duplex"


class FullDuplexModel(LLM):
    """Session-only checkpoints. No fallback through chat or generate."""

    supports_full_duplex = True
    realtime_session_limit = 1
    initial_text_silence_ms = 0
    unit_ms: int
    output_rate: int
    vision = False
    tools = False
    architecture: str
    family_name: str | None = None
    format_name: str

    def __init__(self, model_uid, model_family, model_path, config=None):
        super().__init__(model_uid, model_family, model_path)
        self.config = config or {}

    @classmethod
    def _supports_weights(cls, model_format: str, quantization: str | None) -> bool:
        return model_format == cls.format_name

    @classmethod
    def match_json(cls, llm_family, llm_spec, quantization):
        # Several MiniCPM-o generations share the same HF architecture.
        if (
            cls.family_name
            and (llm_family.model_family or llm_family.model_name) != cls.family_name
        ):
            return False, f"Requires the {cls.family_name} model family"
        if (
            TASK not in llm_family.model_ability
            or not llm_family.has_architecture(cls.architecture)
            or not cls._supports_weights(llm_spec.model_format, quantization)
        ):
            return False, "Requires a native full-duplex checkpoint and engine"
        return True

    def get_realtime_capabilities(self) -> Dict[str, Any]:
        if TASK not in self.model_family.model_ability:
            return {}
        modalities = ["text", "audio"]
        if self.vision:
            modalities.extend(["image", "video"])
        return {
            "tasks": {
                TASK: {
                    "input": modalities,
                    "input_clock": "audio",
                    "text_trigger": "audio_or_input_end",
                    "initial_text_silence_ms": self.initial_text_silence_ms,
                    "unit_ms": self.unit_ms,
                    "output_audio_rate": self.output_rate,
                    "tools": self.tools,
                    "interrupt": True,
                    "instructions": True,
                }
            }
        }


def decode_image(data: str):
    from PIL import Image

    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as img:
            if (
                img.width * img.height > 1920 * 1080
                or img.width > 4096
                or img.height > 4096
            ):
                raise ValueError
            return img.convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise RealtimeError(
            "invalid_image", "Expected a bounded JPEG or PNG frame"
        ) from exc


class DuplexInputSession(DuplexSession):
    """Validate media and controls and frame PCM at the native unit size."""

    parameters = {"instructions"}

    def __init__(self, model: FullDuplexModel, config: dict, runtime: Any):
        super().__init__(runtime.limits.output_queue_size)
        audio = config["input"].get("audio")
        if config["task"] != TASK or TASK not in model.model_family.model_ability:
            raise RealtimeError("unsupported_task", "Expected full_duplex")
        if (
            config["input"] != {"audio": PCM_FORMAT}
            or type(audio["sample_rate"]) is not int
            or type(audio["channels"]) is not int
        ):
            raise RealtimeError("unsupported_format", "Expected 16 kHz mono pcm_s16le")
        params = config.get("parameters", {})
        instructions = params.get("instructions", "")
        if (
            set(params) - self.parameters
            or not isinstance(instructions, str)
            or len(instructions) > 2048
        ):
            raise RealtimeError("invalid_config", "Invalid full-duplex parameters")
        self.instructions = instructions
        self.runtime = runtime
        self.capabilities = model.get_realtime_capabilities()["tasks"][TASK]
        self.unit_bytes = 32 * model.unit_ms
        self.pcm = bytearray()
        self.inserts: List[Tuple[str, str]] = []
        self.frames: Dict[str, str] = {}
        self.pending: Dict[str, str] = {}
        self.epoch = 0
        self.units = 0
        self._interrupt_pending = False

    async def receive_event(self, event: Dict[str, Any]) -> None:
        kind = event["event"]
        if kind in ("input.image", "input.video"):
            if "image" not in self.capabilities["input"]:
                raise RealtimeError("unsupported_modality", "No visual input")
            if set(event) != {"event", "data"} or not isinstance(event["data"], str):
                raise RealtimeError("invalid_image", "Expected base64 image data")
            # One still and the freshest camera frame per native unit.
            self.frames[kind] = event["data"]
            return
        if kind == "input.text" and "text" not in self.capabilities["input"]:
            raise RealtimeError("unsupported_modality", "No text input")
        if kind == "session.update" and not self.capabilities["instructions"]:
            raise RealtimeError(
                "unsupported_control", "Instructions are fixed at session start"
            )
        if kind == "input.text":
            role, field = "user", "text"
        elif kind == "session.update":
            role, field = "system", "instructions"
        elif kind == "tool.result" and self.capabilities["tools"]:
            role, field = "tool", "result"
        else:
            raise RealtimeError("invalid_event", "Unsupported full-duplex event")
        fields = {"event", field}
        if role == "tool":
            fields.add("call_id")
        text = event.get(field)
        if (
            set(event) != fields
            or not isinstance(text, str)
            or not 0 < len(text) <= 2048
        ):
            raise RealtimeError("invalid_event", "Invalid text or event fields")
        if role == "tool":
            key = event["call_id"]
            if not isinstance(key, str) or key not in self.pending:
                await self.emit({"type": "tool.rejected", "reason": "unknown_call"})
                return
            await self._answer(key, self.pending.pop(key), text)
            return
        await self._insert(role, text)

    async def _answer(self, key: str, name: str, text: str) -> None:
        await self._insert("tool", f"result done\n{name}: {text}")

    async def _insert(self, role: str, text: str) -> None:
        if (
            len(self.inserts) >= 8
            or sum(len(s) for _, s in self.inserts) + len(text) > 4096
        ):
            raise RealtimeError("input_overflow", "Send audio before more text")
        self.inserts.append((role, text))

    async def receive_input(self, frame: bytes) -> None:
        if len(frame) % 2:
            raise RealtimeError("invalid_audio", "Expected whole PCM16 samples")
        self.pcm.extend(frame)
        while len(self.pcm) >= self.unit_bytes:
            block = bytes(self.pcm[: self.unit_bytes])
            del self.pcm[: self.unit_bytes]
            await self._advance(block, False)

    async def interrupt(self) -> None:
        # Reader-side fence. Never touch native state from this task.
        self.epoch += 1
        self._interrupt_pending = True
        self.pcm.clear()
        self.inserts.clear()
        self.frames.clear()
        self.pending.clear()
        await self.emit({"type": "response.interrupted", "epoch": self.epoch})

    async def iter_outputs(self) -> AsyncIterator[Dict[str, Any]]:
        async for item in super().iter_outputs():
            if item.get("epoch", self.epoch) == self.epoch:
                yield item

    @abstractmethod
    async def _advance(self, block: bytes, final: bool) -> None:
        """Submit one native input unit."""

    async def _flush(self) -> None:
        if self.pcm or self.inserts or self.frames:
            await self._advance(bytes(self.pcm).ljust(self.unit_bytes, b"\0"), True)

    def observations(self) -> Dict[str, Any]:
        return {"units": self.units, "interrupts": self.epoch}


class ClockedSession(DuplexInputSession):
    """One processor owns all native state. Microphone samples drive model time."""

    async def start(self) -> None:
        await self.runtime.invoke(self._open)

    @abstractmethod
    def _open(self) -> None:
        """Prepare and validate the native session on the inference thread."""

    async def finish_input(self) -> None:
        await self._flush()
        await self.end_outputs()

    async def _advance(self, block: bytes, final: bool) -> None:
        epoch = self.epoch
        inserts, self.inserts = self.inserts, []
        frames, self.frames = self.frames, {}
        interrupt, self._interrupt_pending = self._interrupt_pending, False
        result = await self.runtime.invoke(
            self.step, block, inserts, frames, interrupt, final
        )
        self.units += 1
        if epoch != self.epoch or self._closed:
            return
        calls = []
        calls_from_model = result.pop("calls", [])
        if calls_from_model and not self.capabilities["tools"]:
            raise RealtimeError(
                "unexpected_tool_call", "Tools disabled in this session", 1011
            )
        for name, arguments in calls_from_model:
            if len(self.pending) >= 16:
                raise RealtimeError("tool_overflow", "Too many outstanding calls")
            key = uuid.uuid4().hex
            self.pending[key] = name
            calls.append({"call_id": key, "name": name, "arguments": arguments})
        if calls:
            result["tool_calls"] = calls
        pcm = result.pop("pcm", None)
        if pcm:
            result["audio"] = base64.b64encode(pcm).decode("ascii")
        await self.emit(
            {"type": "inference.step", "epoch": epoch, "unit": self.units, **result}
        )

    @abstractmethod
    def step(
        self,
        block: bytes,
        inserts: List[Tuple[str, str]],
        frames: Dict[str, str],
        interrupt: bool,
        final: bool,
    ) -> Dict[str, Any]:
        """Execute on the runtime's serialized inference thread."""
