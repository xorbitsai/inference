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


"""MiniCPM-o with vLLM-Omni's engine-resident duplex sessions."""

from __future__ import annotations

import asyncio
import json
from importlib.resources import files
from pathlib import Path
from typing import AsyncIterator
from uuid import uuid4

from ...utils import allow_trust_remote_code
from .core import OmniModel, OmniSession
from .minicpmo55 import MiniCPMO55Weights


class VLLMMiniCPMO(OmniModel):
    architecture = "MiniCPMO"
    family_name = "MiniCPM-o-4.5"
    package = "vllm_omni"
    native_module = "entrypoints/duplex_omni.py"
    vision = True
    unit_ms = 1000
    output_rate = 24000
    capacity = 16
    _init_options: dict[str, int] = {}
    _presets = {
        1: "minicpmo_4_5.yaml",
        2: "minicpmo_4_5_2device.yaml",
        3: "minicpmo_4_5_3gpu.yaml",
    }

    def _deploy_config(self) -> str:
        # The worker remaps this replica's allocation to logical device IDs.
        devices = getattr(self.model_family, "accelerators", None)
        count = len(devices) if devices else self._get_cuda_count()
        if count not in self._presets:
            raise ValueError(
                f"{self.family_name} on vLLM-Omni requires n_gpu="
                + ", ".join(map(str, self._presets))
            )
        preset = files("vllm_omni") / "deploy" / self._presets[count]
        if not preset.is_file():
            raise ValueError(f"Missing vLLM-Omni duplex deployment preset: {preset}")
        return str(preset)

    def _stage_overrides(self) -> dict[str, dict[str, int | bool]]:
        # Expose memory knobs only. The worker owns device placement and the
        # preset owns the duplex plugin, worker classes and inter-stage IPC.
        stages = self.config.get("stage_overrides", {})
        if not isinstance(stages, dict) or stages.keys() - {"0", "1"}:
            raise ValueError("stage_overrides supports stages '0' and '1'")
        sizes = {
            "max_model_len",
            "max_num_batched_tokens",
            "max_num_seqs",
            "kv_cache_memory_bytes",
        }
        for values in stages.values():
            if not isinstance(values, dict):
                raise ValueError("stage_overrides requires a mapping per stage")
            for key, value in values.items():
                if key == "enforce_eager":
                    if not isinstance(value, bool):
                        raise ValueError(
                            "stage_overrides.enforce_eager must be boolean"
                        )
                elif key not in sizes or type(value) is not int or value <= 0:
                    raise ValueError(
                        f"stage_overrides requires positive integers for {sorted(sizes)}"
                    )
        return stages

    async def _start_engine(self) -> None:
        from vllm_omni.entrypoints.duplex_omni import DuplexOmni

        self.engine = await asyncio.to_thread(
            DuplexOmni,
            model=self.model_path,
            deploy_config=self._deploy_config(),
            stage_overrides=self._stage_overrides(),
            trust_remote_code=allow_trust_remote_code(self.model_family),
            **self._init_options,
        )
        await self.engine.check_health()
        caps = self.engine.duplex_capabilities
        if not (
            caps.supports_model_native_turn_policy
            and caps.supports_input_processing_ack
            and caps.supports_barge_in
            and caps.supports_input_append
            and {"audio", "video"} <= caps.optional_input_modalities
            and (not self.text or "text" in caps.optional_input_modalities)
            and (
                not self.client_tools or getattr(caps, "tool_mode", None) == "declared"
            )
        ):
            raise ValueError("Incompatible vLLM-Omni native duplex deployment")
        slots = self.engine.duplex_session_config.max_sessions
        if not getattr(caps, "supports_multi_session_same_replica", False):
            slots = min(slots, 1)
        self._bind_session_capacity(slots)

    async def _stop_engine(self) -> None:
        await self.engine.aclose()

    def create_realtime_session(self, config, runtime):
        return VLLMSession(self, config, runtime)


class VLLMMiniCPMO55(MiniCPMO55Weights, VLLMMiniCPMO):
    family_name = "MiniCPM-o-5.5"
    native_module = "deploy/minicpmo_5_5_audio.yaml"
    capacity = 8
    text = False
    client_tools = True
    # TP2 Thinker with the Talker on GPU 0 and causal vocoder on GPU 1.
    _presets = {2: "minicpmo_5_5_audio.yaml"}
    _init_options = {"stage_init_timeout": 1800, "init_timeout": 1800}

    @staticmethod
    def _prepare_vision(source: Path, view: Path, index: dict) -> None:
        # As in SGLang-Omni's image_encoder, use the final projection names
        # and omit the obsolete second norm and MLP of the window merger.
        weights = index["weight_map"]
        unused = {
            k
            for k in weights
            if k.startswith(("vit_merger.mlp.", "vit_merger.layer_norm2."))
        }
        renames = {}
        for old, new in (("mlp.0", "linear_1"), ("mlp.2", "linear_2")):
            for suffix in ("weight", "bias"):
                key = f"resampler.mlp.0.{old}.{suffix}"
                if key in weights:
                    renames[key] = f"resampler.mlp.0.{new}.{suffix}"
        if not (renames or unused):
            return
        from safetensors import safe_open
        from safetensors.torch import save_file

        shards = {weights[key] for key in renames.keys() | unused}
        for key in unused:
            del weights[key]
        for old, new in renames.items():
            if new in weights:
                raise ValueError("Conflicting MiniCPM-o resampler weights")
            weights[new] = weights.pop(old)

        # Only materialize the shard containing the vision weights. The hub
        # snapshot stays read-only and all expert shards stay in place.
        for name in shards:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid MiniCPM-o vision shard name")
            with safe_open(str(source / name), framework="pt", device="cpu") as tensors:
                save_file(
                    {
                        renames.get(k, k): tensors.get_tensor(k)
                        for k in tensors.keys()
                        if k not in unused
                    },
                    str(view / name),
                    metadata=tensors.metadata(),
                )
        (view / "model.safetensors.index.json").write_text(
            json.dumps(index), encoding="utf-8"
        )


class VLLMSession(OmniSession):
    clear_event = "output_audio_buffer.cleared"

    def __init__(self, model, config, runtime):
        super().__init__(model, config, runtime)
        self.engine = model.engine
        self._audio_end_us = 0
        self._awaiting_response = False
        self._completed_before_receipt = False

    async def _open(self) -> None:
        from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

        # clock=input disables text. The default clock with unit receipts
        # admits text while speaking and still provides an audio drain boundary.
        extra: dict = {"unit_receipts": True}
        if self.session_tools:
            extra["realtime_tools"] = self.session_tools
        options = create_duplex_session_config(
            instructions=self.instructions or None,
            modalities=("audio",),
            playback_commit_policy="commit_all_on_done",
            extra_body=extra,
        )
        self.native = await self.engine.open_session(
            options.to_session_payload(model=self.engine.model)
        )

    async def _insert(self, role: str, text: str) -> None:
        await self._submit_control(self.native.append_text, text)

    async def _answer(self, key: str, name: str, text: str) -> None:
        # DuplexOmni.create_item expects a new conversation item ID in
        # addition to the call ID that correlates the result with the request.
        await self._submit_control(
            self.native.create_item,
            {
                "id": f"item_{uuid4().hex}",
                "type": "function_call_output",
                "call_id": key,
                "output": text,
            },
        )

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
        kind = event["type"]
        # vLLM's arguments.done lacks the function name. The completed item
        # contains both the name and arguments, including on listening units.
        if self.session_tools and kind == "response.function_call_arguments.done":
            return
        if self.session_tools and kind == "response.output_item.done":
            item = event["item"]
            if (
                item.get("type") == "function_call"
                and item.get("status") == "completed"
            ):
                event = {
                    **event,
                    **item,
                    "type": "response.function_call_arguments.done",
                }
        if kind == "input_audio_buffer.unit_done":
            self._audio_end_us = event["audio_end_us"]
            event["unit"] = self._audio_end_us // 1_000_000
            # A speak receipt can precede response.created or follow
            # response.done. In the latter case there is no new turn to await.
            self._awaiting_response = (
                event.get("decision") == "speak"
                and not self._response
                and not self._completed_before_receipt
                and self._cleared.is_set()
            )
            self._completed_before_receipt = False
        elif kind in ("response.created", self.clear_event):
            self._awaiting_response = self._completed_before_receipt = False
        elif kind == "response.done":
            rid = event.get("response_id") or event.get("response", {}).get("id")
            if rid and rid == self._response and rid != self._cancelled:
                self._completed_before_receipt = (
                    self._audio_end_us < self.units * 1_000_000
                )
        await super()._project(event)
        if self._ending:
            self._check_drained()

    def _check_drained(self) -> None:
        if (
            self._audio_end_us >= self.units * 1_000_000
            and not self._awaiting_response
            and not self._response
        ):
            self._drained.set()

    async def _end(self) -> None:
        self._check_drained()

    async def _close_native(self) -> None:
        await self.native.close()
