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


"""SGLang-Omni native realtime deployments sharing one pipeline per replica."""

from __future__ import annotations

import asyncio
import base64
import json
from abc import abstractmethod
from pathlib import Path
from typing import Any, AsyncIterator

from ....core.realtime.protocol import RealtimeError
from .core import OmniModel, OmniSession
from .minicpmo55 import MiniCPMO55Weights


class SGLangOmniModel(OmniModel):
    package = "sglang_omni"
    python_max = (3, 13)
    tools: bool = False

    def _session_options(self) -> dict[str, int]:
        # Leave preset sizing (KV and speech buffers) to the upstream scheduler.
        if "max_sessions" not in self.config:
            return {}
        return {"max_sessions": self.realtime_session_limit}

    @abstractmethod
    def _pipeline(self):
        """Build a model-specific realtime pipeline."""

    async def _start_engine(self) -> None:
        from sglang_omni.client import Client
        from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
        from sglang_omni.utils.imports import import_string

        config = self._pipeline()
        for stage in config.stages:
            stage.check_launch_inputs()
        self.engine = MultiProcessPipelineRunner(config)
        await self.engine.start(timeout=600)
        factory = import_string(type(config).realtime_deployment_factory)
        self.deployment = factory(Client(self.engine.coordinator), config)
        caps = self.deployment.capabilities
        if (
            caps.interaction != "native"
            or caps.input_sample_rate_hz != 16000
            or caps.native_unit_ms != self.unit_ms
            or ("image" in caps.input_modalities) != self.vision
        ):
            raise ValueError("Incompatible SGLang-Omni native duplex deployment")
        self._bind_session_capacity(self.deployment.max_connections)
        self.output_rate = caps.output_sample_rate_hz
        self.interrupt = caps.supports_cancel
        await asyncio.to_thread(self._bind_tools, caps.function_names)
        if self.deployment.warmup:
            await asyncio.wait_for(self.deployment.warmup(600), 600)

    def _bind_tools(self, names: tuple[str, ...]) -> None:
        self.tool_names = tuple(names or ()) if self.tools else ()
        self.tools = bool(self.tool_names)

    async def _stop_engine(self) -> None:
        await self.engine.stop()

    def create_realtime_session(self, config, runtime):
        if self.engine.fatal_error is not None:
            raise RealtimeError("engine_unavailable", "Omni pipeline failed", 1013)
        return SGLangSession(self, config, runtime)


class SGLangMiniCPMO(SGLangOmniModel):
    architecture = "MiniCPMO"
    family_name = "MiniCPM-o-4.5"
    supported_weights = {**OmniModel.supported_weights, "gptq": ("Int4",)}
    native_module = "models/minicpm_o/native_config.py"
    text = False
    vision = True
    unit_ms = 1000
    output_rate = 24000

    def _bind_tools(self, names: tuple[str, ...]) -> None:
        # The upstream adapter advertises delegate even for OpenBMB weights.
        # Its Thinker can only emit a call if all four span tokens exist.
        self.tools = "delegate" in (names or ()) and self._has_delegate_tokens()
        self.tool_names = ("delegate",) if self.tools else ()

    def _has_delegate_tokens(self) -> bool:
        from sglang_omni.models.minicpm_o.special_tokens import DELEGATE_SPECIAL_TOKENS
        from tokenizers import Tokenizer

        path = Path(self.model_path) / "tokenizer.json"
        if not path.is_file():
            return False
        tokenizer = Tokenizer.from_file(str(path))
        return all(
            tokenizer.token_to_id(token) is not None
            for token in DELEGATE_SPECIAL_TOKENS
        )

    @staticmethod
    def _place_stages(stages: list, placement: dict, device_count: int) -> None:
        by_name = {stage.name: stage for stage in stages}
        if not isinstance(placement, dict) or placement.keys() - by_name.keys():
            raise ValueError(f"stage_gpus must map names in {sorted(by_name)} to GPUs")
        for name, index in placement.items():
            if type(index) is not int or not 0 <= index < device_count:
                raise ValueError(
                    f"stage_gpus.{name} must be an index into the {device_count} "
                    "GPUs visible to this replica"
                )
            by_name[name].gpu = index

    def _pipeline(self):
        from sglang_omni.models.minicpm_o.native_config import (
            MiniCPMODuplexPipelineConfig,
        )

        options = {
            key: self.config[key]
            for key in ("speech", "mps", "sampling")
            if key in self.config
        }
        pool_mb = self.config.get("cuda_ipc_pool_size_mb")
        budgets = self.config.get("stage_kv_cache_bytes", {})
        if not isinstance(budgets, dict) or budgets.keys() - {"thinker", "talker"}:
            raise ValueError("stage_kv_cache_bytes must map thinker or talker to bytes")
        gptq = self.model_spec.model_format == "gptq"
        if gptq or "stage_gpus" in self.config or pool_mb is not None or budgets:
            import torch
            from sglang_omni.models.minicpm_o.native_config import stages

            # Keep the upstream factories, routing and process boundaries.
            pipeline_stages = stages()
            # An explicit shared pool replaces upstream per-session KV sizing.
            # Keep admission and the native sliding window independent of it.
            for stage in pipeline_stages:
                if stage.name in budgets:
                    size = budgets[stage.name]
                    if type(size) is not int or size <= 0:
                        raise ValueError(
                            f"stage_kv_cache_bytes.{stage.name} must be a positive integer"
                        )
                    stage.engine.kv_cache_bytes = size
            if gptq:
                # Both stages read the root config. Only the Thinker has GPTQ
                # tensors. Applying its quantization to the Talker drops weights.
                talker = next(s for s in pipeline_stages if s.name == "talker")
                talker.engine.json_model_override_args = '{"quantization_config": null}'
            self._place_stages(
                pipeline_stages,
                self.config.get("stage_gpus", {}),
                torch.cuda.device_count(),
            )
            if pool_mb is not None:
                from sglang_omni.config import CommConfig

                if type(pool_mb) is not int or pool_mb <= 0:
                    raise ValueError("cuda_ipc_pool_size_mb must be a positive integer")
                for stage in pipeline_stages:
                    stage.comm = stage.comm or CommConfig()
                    stage.comm.cuda_ipc_pool_size_mb = pool_mb
            options["stages"] = pipeline_stages
        return MiniCPMODuplexPipelineConfig(
            model_path=self.model_path,
            reference_audio=str(Path(self.model_path) / "assets" / "HT_ref_audio.wav"),
            **self._session_options(),
            **options,
        )


class SGLangMiniCPMO55(MiniCPMO55Weights, SGLangOmniModel):
    architecture = "MiniCPMO"
    family_name = "MiniCPM-o-5.5"
    native_module = "models/minicpm_o/canvas_positions.py"
    vision = True
    unit_ms = 1000
    output_rate = 24000

    def _pipeline(self):
        from sglang_omni.models.minicpm_o.native_config import (
            MiniCPMODuplexPipelineConfig,
            stages,
        )

        devices = getattr(self.model_family, "accelerators", None)
        if (len(devices) if devices else self._get_cuda_count()) != 2:
            raise ValueError("MiniCPM-o-5.5 on SGLang-Omni requires n_gpu=2")
        for key in ("stage_gpus", "cuda_ipc_pool_size_mb", "stage_kv_cache_bytes"):
            if key in self.config:
                raise ValueError(
                    f"MiniCPM-o-5.5 uses a fixed TP2 profile without {key}"
                )
        if self.config.get("mps", "off") != "off":
            raise ValueError("MiniCPM-o-5.5 requires mps='off' on SGLang-Omni")
        # As in upstream's TP2 profile, perception and speech share rank 0,
        # the Talker shares rank 1. Hybrid recurrent state cannot be restored
        # from the radix cache.
        pipeline = stages()
        by_name = {stage.name: stage for stage in pipeline}
        thinker, talker = by_name["thinker"], by_name["talker"]
        thinker.gpu = [0, 1]
        thinker.tp_size = thinker.engine.ep_size = 2
        # Leave room for perception, speech and the lazily allocated CUDA
        # IPC pools on rank 0 when serving W4A16 on two 24 GiB cards.
        thinker.gpu_memory_fraction = 0.60 if self.quantization == "Int4" else 0.70
        talker.gpu = 1
        thinker.engine.disable_radix_cache = talker.engine.disable_radix_cache = True
        sampling = {
            "listen_speak_decision_mode": "binary",
            "speak_threshold": 0.3,
            "strict_unit": True,
            "log_prob": True,
            **self.config.get("sampling", {}),
        }
        if sampling.get("duplex_protocol") == "fc":
            sampling.setdefault("greedy", True)
            sampling.setdefault("force_listen_count", 0)
            sampling.setdefault("max_new_tokens_per_unit", 24)
        return MiniCPMODuplexPipelineConfig(
            model_path=self.model_path,
            reference_audio=str(Path(self.model_path) / "assets" / "ref_audio_en.wav"),
            stages=pipeline,
            mps="off",
            speech={"dtype": "float16", **self.config.get("speech", {})},
            sampling=sampling,
            **self._session_options(),
        )

    def _bind_tools(self, names: tuple[str, ...]) -> None:
        caps = self.deployment.capabilities
        self.client_tools = (
            self.config.get("sampling", {}).get("duplex_protocol") == "fc"
        )
        if self.client_tools and not getattr(caps, "accepts_client_tools", False):
            raise ValueError("SGLang-Omni deployment lacks MiniCPM-o-5.5 FC support")
        # Only the chat protocol consumes injected text on idle units.
        self.text = self.update_instructions = (
            not self.client_tools and caps.supports_text_injection
        )

    @staticmethod
    def tool_prompt(tools: list[dict]) -> str:
        # Mirror ToolSerializerMiniCPM4Xml as in SGLive's minicpm55 gateway.
        # SGLang validates the flat schemas but needs the prompt separately.
        definitions = json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        k: tool[k]
                        for k in ("name", "description", "parameters")
                        if k in tool
                    },
                }
                for tool in tools
            ],
            ensure_ascii=False,
            allow_nan=False,
        )
        return (
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{definitions}\n</tools>\n\nTool usage guidelines:\n"
            "- You may call zero or more functions. If no function calls are needed, "
            "just answer normally and do not include any <function ... </function>.\n"
            "- When calling a function, return an XML object within <function ... </function> using:\n"
            '<function name="function-name"><param name="param-name">param-value</param></function>\n'
            "- param-value may be multi-line. If it contains <, & or newline characters, "
            "wrap it in a CDATA block: "
            '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
        )


class SGLangAmphionLive(SGLangOmniModel):
    architecture = "AmphionLive"
    initial_text_silence_ms = 2000
    native_module = "models/amphionlive/realtime.py"
    requires_serving_bundle = True
    interrupt = False
    unit_ms = 80
    output_rate = 48000

    def _pipeline(self):
        from sglang_omni.models.amphionlive.config import (
            DEFAULT_VOICE,
            AmphionLive4BPipelineConfig,
            AmphionLive9BPipelineConfig,
            AmphionLive17BPipelineConfig,
        )
        from sglang_omni.models.amphionlive.realtime import discover_packaged_voices

        bundle = Path(self.model_path)
        if DEFAULT_VOICE not in discover_packaged_voices(self.model_path) or not all(
            (bundle / part).exists()
            for part in (
                "amphionlive.json",
                "duplex_heads.safetensors",
                "talker",
            )
        ):
            raise ValueError(
                "Export an AmphionLive serving bundle with --voices-dir before launch"
            )
        pipeline = {
            "1_7": AmphionLive17BPipelineConfig,
            "4": AmphionLive4BPipelineConfig,
            "9": AmphionLive9BPipelineConfig,
        }[str(self.model_spec.model_size_in_billions)]
        mode = self.config.get("mode", "qa")
        self.tools = mode == "delegation"
        return pipeline(
            model_path=self.model_path,
            **self._session_options(),
            default_mode=mode,
            default_prompt_language=self.config.get("language", "en"),
        )


class SGLangSession(OmniSession):
    clear_event = "input_audio_buffer.cleared"

    def __init__(self, model, config, runtime):
        super().__init__(model, config, runtime)
        self.model = model
        self._consumed = 0
        self._progress = asyncio.Event()

    async def _open(self) -> None:
        from sglang_omni.serve.realtime.runtime import SessionRuntime

        deployment = self.model.deployment
        self.native = SessionRuntime(
            self.model.model_family.model_name,
            deployment.capabilities,
            deployment.adapter_factory,
            deployment.limits,
        )
        self.native.start()
        patch: dict[str, Any] = {"output_modalities": ["audio"]}
        if self.instructions:
            patch["instructions"] = self.instructions
        if self.session_tools:
            patch["tools"] = self.session_tools
            patch["sglang"] = {
                "post_audio_instructions": self.model.tool_prompt(self.session_tools)
            }
        await self.native.update(patch, "start")
        if self.native.state != "OPEN":
            raise RuntimeError("SGLang-Omni admission failed")

    async def _append(self, block: bytes, frames: list[str]) -> None:
        for i, frame in enumerate(frames):
            await self.native.append_image(
                base64.b64decode(frame),
                self.units * self.model.unit_ms,
                f"image-{self.units}-{i}",
            )
        await self.native.append(block, self.units, None, f"audio-{self.units}")

    async def _insert(self, role: str, text: str) -> None:
        if self.model.update_instructions:
            # Queue at the current audio boundary. Waiting for audio to drain
            # would hold the submission lock needed by interrupt() to cancel.
            await self._submit_control(
                lambda: self.native.create_item(role, text, wait=False)
            )
            return
        # Wait for prior PCM outside the submission lock so a slow receipt
        # cannot block cancellation. Bound the whole wait, not each receipt.
        epoch = self.epoch
        try:
            async with asyncio.timeout(self.runtime.limits.send_timeout):
                while self._consumed < self.units:
                    self._progress.clear()
                    await self._progress.wait()
                    if self.epoch != epoch:
                        return
        except asyncio.TimeoutError:
            await self.emit(
                {"type": "input.rejected", "reason": "audio_timeout", "epoch": epoch}
            )
            return
        await self._submit_control(self._insert_message, role, text)

    async def _insert_message(self, role: str, text: str) -> None:
        adapter = self.native.adapter
        async with adapter.input_lock:
            await adapter.insert_message({"role": role, "text": text, "spoken": None})
        self.native.mark_activity()

    async def _answer(self, key: str, name: str, text: str) -> None:
        await self._submit_control(self.native.answer_call, key, text)

    async def _cancel_reply(self) -> None:
        self._progress.set()
        await self.native.cancel()
        await self.native.clear(f"clear-{self.epoch}")

    async def _events(self) -> AsyncIterator[dict]:
        from sglang_omni.serve.realtime.control import ControlEvent
        from sglang_omni.serve.realtime.projection import (
            project_control,
            project_output,
        )

        async for envelope in self.native.outputs():
            control = isinstance(envelope.event, ControlEvent)
            if control:
                event = project_control(envelope.event)
            else:
                event = project_output(
                    envelope.event, output_modalities=envelope.output_modalities
                )
            self.native.output_buffer.before_send(envelope)
            yield event
            if not control:
                self.native.mark_activity()
            self.native.output_buffer.sent(envelope)

    async def _project(self, event: dict) -> None:
        if event["type"] == "sglang.unit.done":
            # Some pipelines report an extra empty EOS unit. Do not count
            # it as a receipt for client audio.
            if self._ending and self._consumed >= self.units:
                return
            self._consumed += 1
            event["unit"] = self._consumed
            self._progress.set()
        elif event["type"] == "sglang.input_audio.drained" and self._ending:
            self._drained.set()
        await super()._project(event)

    async def _end(self) -> None:
        await self.native.end("end")

    async def _close_native(self) -> None:
        await self.native.close("client_closed")
