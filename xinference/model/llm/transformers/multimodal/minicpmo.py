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


"""OpenBMB MiniCPM-o 4.5 native omni duplex (one stateful stream per replica)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

from .....core.realtime.protocol import RealtimeError
from ....utils import allow_trust_remote_code, check_dependency_available
from ...duplex import ClockedSession, FullDuplexModel, decode_image
from ...llm_family import register_transformer


@register_transformer
class MiniCPMODuplexModel(FullDuplexModel):
    architecture = "MiniCPMO"
    family_name = "MiniCPM-o-4.5"
    format_name = "pytorch"
    vision = True
    unit_ms = 1000
    output_rate = 24000

    @classmethod
    def check_lib(cls):
        return check_dependency_available("transformers")

    def load(self) -> None:
        import torch
        from transformers import AutoModel

        if not torch.cuda.is_available():
            raise ValueError("MiniCPM-o 4.5 duplex requires CUDA")
        import librosa

        self.voice = os.path.join(self.model_path, "assets", "HT_ref_audio.wav")
        if not os.path.isfile(self.voice):
            raise ValueError("MiniCPM-o checkpoint lacks assets/HT_ref_audio.wav")
        self.reference_audio, _ = librosa.load(self.voice, sr=16000, mono=True)
        model = (
            AutoModel.from_pretrained(
                self.model_path,
                trust_remote_code=allow_trust_remote_code(self.model_family),
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .cuda()
        )
        # as_duplex also initializes Token2wav. Reuse it between sessions.
        self.engine = model.as_duplex(sliding_window_mode="basic")

    def create_realtime_session(self, config, runtime):
        return MiniCPMOSession(self, config, runtime)


class MiniCPMOSession(ClockedSession):
    def __init__(self, model, config, runtime):
        super().__init__(model, config, runtime)
        self.native = model.engine
        self.voice = model.voice
        self.reference_audio = model.reference_audio

    def _open(self) -> None:
        import torch

        with torch.inference_mode():
            self.native.prepare(
                prefix_system_prompt=self.instructions or None,
                ref_audio=self.reference_audio,
                prompt_wav_path=self.voice,
            )

    def step(
        self,
        block: bytes,
        inserts: List[Tuple[str, str]],
        frames: Dict[str, str],
        interrupt: bool,
        final: bool,
    ) -> Dict[str, Any]:
        import numpy as np
        import torch

        native = self.native
        images = [decode_image(data) for data in frames.values()]
        with torch.inference_mode():
            if interrupt:
                # Upstream's break flag alone leaves a partially spoken turn
                # active. Stop the vocoder and force a listen unit, keeping KV.
                native.current_turn_ended = True
                native.tts_text_start_pos = 0
                native.tts_current_turn_start_time = None
                native.tts_past_key_values = None
                native._reset_token2wav_for_new_turn()

            status = native.streaming_prefill(
                audio_waveform=np.frombuffer(block, dtype="<i2").astype(np.float32)
                / 32768,
                frame_list=images,
                text_list=[f"{role}: {text}\n" for role, text in inserts],
                max_slice_nums=1,
                batch_vision_feed=True,
            )
            if not status["success"]:
                raise RealtimeError(
                    "prefill_failed", "MiniCPM-o rejected the input unit", 1011
                )
            previous = native.force_listen_count
            if interrupt:
                native.force_listen_count = native._streaming_generate_count + 1
            try:
                out = native.streaming_generate(prompt_wav_path=self.voice)
            finally:
                native.force_listen_count = previous
            # The pinned wrapper retains diagnostic copies (including GPU
            # hidden states) independently of its sliding decoder window.
            native.total_hidden.clear()
            native.total_ids.clear()
            native.res_ids.clear()
            native.prefill_schema_tokens.clear()
        wave = out["audio_waveform"]
        pcm = None
        if wave is not None and not out["is_listen"]:
            pcm = np.clip(wave * 32768, -32768, 32767).astype("<i2").tobytes()
        return {
            "text": out["text"],
            "pcm": pcm,
            "listening": out["is_listen"],
            "end_of_turn": out["end_of_turn"],
        }

    def _reset(self) -> None:
        self.native.set_session_stop()
        self.native.decoder.reset()
        self.native._reset_streaming_state()
        self.native.as_simplex(reset_token2wav_cache=True)

    async def close(self, reason: str) -> None:
        await self.runtime.invoke(self._reset)
        await super().close(reason)
