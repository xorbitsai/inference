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


"""Apple Silicon adapter for AmphionLive's native streaming MLX engine."""

from __future__ import annotations

import uuid
from dataclasses import replace
from typing import Any, Dict, List, Tuple

from ....core.realtime.protocol import RealtimeError
from ..duplex import ClockedSession, FullDuplexModel


class AmphionLiveModel(FullDuplexModel):
    architecture = "AmphionLive"
    initial_text_silence_ms = 2000
    format_name = "mlx"
    unit_ms = 80
    output_rate = 48000
    tools = True

    @classmethod
    def check_lib(cls):
        if not cls._is_darwin_and_apple_silicon():
            return False, "AmphionLive MLX requires Apple Silicon"
        return True

    @classmethod
    def match_json(cls, llm_family, llm_spec, quantization):
        if not cls._is_darwin_and_apple_silicon():
            return False, "AmphionLive MLX requires Apple Silicon"
        return super().match_json(llm_family, llm_spec, quantization)

    def load(self) -> None:
        try:
            from amphionlive_mlx.engine import AmphionLiveMLXEngine
        except ImportError as exc:
            raise ImportError(
                "Install the AmphionLive Mac dependencies and add AmphionLive/mac to PYTHONPATH"
            ) from exc

        backend = self.config.get("talker_backend", "dots")
        if backend not in ("dots", "none"):
            raise ValueError("talker_backend must be dots or none")
        self.engine = AmphionLiveMLXEngine(self.model_path, talker_backend=backend)
        if backend == "none":
            self.output_rate = 0

    def create_realtime_session(self, config, runtime):
        return AmphionLiveSession(self, config, runtime)


class AmphionLiveSession(ClockedSession):
    parameters = {"instructions", "mode", "language", "barge_in_ms", "session_tools"}

    def __init__(self, model, config, runtime):
        super().__init__(model, config, runtime)
        params = config.get("parameters", {})
        self.mode = params.get("mode", "qa")
        self.language = params.get("language", "en")
        if self.mode not in ("qa", "delegation") or self.language not in ("en", "zh"):
            raise RealtimeError("invalid_config", "Expected qa/delegation and en/zh")
        self.capabilities["tools"] = self.mode == "delegation"
        self.session_tools = params.get("session_tools", [])
        if (
            not isinstance(self.session_tools, list)
            or len(self.session_tools) > 16
            or (self.session_tools and self.mode != "delegation")
            or not all(
                isinstance(tool, dict)
                and isinstance(tool.get("name"), str)
                and 0 < len(tool["name"]) <= 64
                and isinstance(tool.get("description"), str)
                and isinstance(tool.get("parameters"), dict)
                for tool in self.session_tools
            )
        ):
            raise RealtimeError("invalid_config", "Invalid delegation session_tools")
        self.barge_in_ms = params.get("barge_in_ms", 0)
        if type(self.barge_in_ms) is not int or not 0 <= self.barge_in_ms <= 5000:
            raise RealtimeError("invalid_config", "barge_in_ms must be in [0, 5000]")
        self.context_length = model.model_family.context_length or 40960
        self.engine = model.engine
        self.native = None

    def step(
        self,
        block: bytes,
        inserts: List[Tuple[str, str]],
        frames: Dict[str, str],
        interrupt: bool,
        final: bool,
    ) -> Dict[str, Any]:
        if self.native is None:
            try:
                self.native = self.engine.open_session(
                    session_id=uuid.uuid4().hex,
                    mode=self.mode,
                    language=self.language,
                    instructions=self.instructions,
                    session_tools=self.session_tools,
                    decode_overrides={"force_yield_after": self.barge_in_ms / 1000},
                )
            except ValueError as exc:
                raise RealtimeError(
                    "invalid_config", "AmphionLive rejected session options"
                ) from exc
            available = {
                tool["function"]["name"]
                for tool in self.native.thinker.system_tools or ()
            }
            if any(tool["name"] not in available for tool in self.session_tools):
                raise RealtimeError("invalid_config", "Unsupported session tool")
        state = self.native.thinker
        if interrupt:
            state.pending_inserts.clear()
            state.typed_reply_pending = False
        for role, text in inserts:
            self.engine.queue_text_insert(
                self.native, role, text, respond=role == "user"
            )
        used = state.position_count or len(state.system_ids)
        queued = sum(map(len, state.pending_inserts))
        # Leave room for one native tool burst and the next reply header.
        if used + queued + state.max_tool_tokens + 16 > self.context_length:
            raise RealtimeError("context_length_exceeded", "Open a new duplex session")
        preset = state.decode_preset
        if interrupt:
            # Use the native yield transition (including Talker cleanup) for
            # one slot, without resetting the encoder, history or KV cache.
            if state.active_reply is not None:
                state.active_reply.speech_pending = False
            state.decode_preset = replace(
                preset, yield_threshold=0.0, min_user_speech_frames=0
            )
        try:
            out = self.engine.step_pcm16_frame(self.native, block, eos=final)
        finally:
            state.decode_preset = preset
        return {
            "text": out.text_delta,
            "pcm": b"" if out.yield_fired else b"".join(out.pcm_patches),
            "listening": out.reply_id is None,
            "end_of_turn": out.reply_finished,
            "yielded": out.yield_fired,
            "calls": [(call.name, call.arguments) for call in out.tool_calls],
        }

    async def finish_input(self) -> None:
        # An exact frame boundary has no residual PCM to carry the EOS flag.
        if (
            not (self.pcm or self.inserts or self.frames or self._interrupt_pending)
            and self.native is not None
            and self.native.thinker.active_reply is not None
        ):
            await self._advance(b"", True)
        await super().finish_input()

    async def close(self, reason: str) -> None:
        self.native = None
        await super().close(reason)
