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


"""MiniCPM-o 4.5 with vLLM-Omni's engine-resident duplex sessions."""

from __future__ import annotations

import asyncio
from importlib.resources import files
from typing import AsyncIterator

from ...utils import allow_trust_remote_code
from .core import OmniModel, OmniSession


class VLLMMiniCPMO(OmniModel):
    architecture = "MiniCPMO"
    package = "vllm_omni"
    native_module = "entrypoints/duplex_omni.py"
    vision = True
    unit_ms = 1000
    output_rate = 24000
    capacity = 16

    async def _start_engine(self) -> None:
        from vllm_omni.entrypoints.duplex_omni import DuplexOmni

        preset = files("vllm_omni") / "deploy" / "minicpmo_4_5.yaml"
        self.engine = await asyncio.to_thread(
            DuplexOmni,
            model=self.model_path,
            deploy_config=str(preset),
            trust_remote_code=allow_trust_remote_code(self.model_family),
        )
        await self.engine.check_health()
        caps = self.engine.duplex_capabilities
        if not (
            caps.supports_model_native_turn_policy
            and caps.supports_input_processing_ack
            and caps.supports_barge_in
            and caps.supports_input_append
            and {"text", "audio", "video"} <= caps.optional_input_modalities
            and self.realtime_session_limit
            <= self.engine.duplex_session_config.max_sessions
            and (
                self.realtime_session_limit == 1
                or caps.supports_multi_session_same_replica
            )
        ):
            raise ValueError("Incompatible vLLM-Omni native duplex deployment")

    async def _stop_engine(self) -> None:
        await self.engine.aclose()

    def create_realtime_session(self, config, runtime):
        return VLLMSession(self, config, runtime)


class VLLMSession(OmniSession):
    clear_event = "output_audio_buffer.cleared"

    def __init__(self, model, config, runtime):
        super().__init__(model, config, runtime)
        self.engine = model.engine
        self._audio_end_us = 0

    async def _open(self) -> None:
        from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

        # clock=input disables text. The default clock with unit receipts
        # admits text while speaking and still provides an audio drain boundary.
        options = create_duplex_session_config(
            instructions=self.instructions or None,
            modalities=("audio",),
            playback_commit_policy="commit_all_on_done",
            extra_body={"unit_receipts": True},
        )
        self.native = await self.engine.open_session(
            options.to_session_payload(model=self.engine.model)
        )

    async def _insert(self, role: str, text: str) -> None:
        async with self._submitting:
            await self.native.append_text(text)
            self._needs_clock = True

    async def _append(self, block: bytes, frames: list[str]) -> None:
        await self.native.append_audio(
            block, format="pcm16", sample_rate_hz=16000, video_frames=frames
        )

    async def _cancel_reply(self) -> None:
        # Unlike barge_in(), clear_output_audio always has a native ack,
        # including when the model is only listening.
        await self.native.clear_output_audio()

    async def _events(self) -> AsyncIterator[dict]:
        async for event in self.native.events():
            yield event.to_realtime()

    async def _project(self, event: dict) -> None:
        if event["type"] == "input_audio_buffer.unit_done":
            self._audio_end_us = event["audio_end_us"]
            event["unit"] = self._audio_end_us // 1_000_000
        await super()._project(event)
        if self._ending:
            self._check_drained()

    def _check_drained(self) -> None:
        if self._audio_end_us >= self.units * 1_000_000 and not self._response:
            self._drained.set()

    async def _end(self) -> None:
        self._check_drained()

    async def _close_native(self) -> None:
        await self.native.close()
