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


"""Native async duplex engines. The replica owns a single shared scheduler."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
from abc import abstractmethod
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from ....core.realtime.protocol import RealtimeError
from ..duplex import TASK, DuplexInputSession, FullDuplexModel, decode_image


class OmniModel(FullDuplexModel):
    supported_weights: dict[str, tuple[str | None, ...]] = {"pytorch": ("none", None)}
    realtime_native_async = True
    package: str
    native_module: str
    text = True
    interrupt = True
    client_tools = False
    update_instructions = False
    tool_names: tuple[str, ...] = ()
    capacity = 128
    python_max = (3, 15)

    @classmethod
    def _supported_runtime(cls) -> bool:
        return cls._is_linux() and (3, 11) <= sys.version_info[:2] < cls.python_max

    @classmethod
    def _runtime_requirement(cls) -> str:
        return (
            f"{cls.package} requires Linux and Python 3.11 to 3.{cls.python_max[1] - 1}"
        )

    @classmethod
    def check_lib(cls):
        if not cls._supported_runtime():
            return False, cls._runtime_requirement()
        # Do not import CUDA or the scheduler in the supervisor. An older
        # installation used for TTS may not ship the duplex implementation.
        spec = importlib.util.find_spec(cls.package)
        if not spec or not spec.submodule_search_locations:
            return False, f"Missing {cls.package}"
        if not any(
            (Path(root) / cls.native_module).is_file()
            for root in spec.submodule_search_locations
        ):
            return False, f"Upgrade {cls.package} to a build with {cls.native_module}"
        return True

    @classmethod
    def _supports_weights(cls, model_format: str, quantization: str | None) -> bool:
        return quantization in cls.supported_weights.get(model_format, ())

    @classmethod
    def match_json(cls, llm_family, llm_spec, quantization):
        if not cls._supported_runtime():
            return False, cls._runtime_requirement()
        return super().match_json(llm_family, llm_spec, quantization)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine: Any = None
        if "max_sessions" in self.config:
            limit = self.config["max_sessions"]
            if isinstance(limit, str) and limit.isdecimal():
                limit = int(limit)
            if type(limit) is not int or not 1 <= limit <= self.capacity:
                raise ValueError(f"max_sessions must be in [1, {self.capacity}]")
            self.realtime_session_limit = self.realtime_max_sessions = limit

    def _bind_session_capacity(self, available: int) -> None:
        """Resolve admission after engine startup, before the WS runtime starts."""
        if type(available) is not int or available < 1:
            raise ValueError("Invalid native duplex session capacity")
        if "max_sessions" in self.config:
            if self.realtime_session_limit > available:
                raise ValueError(f"max_sessions exceeds native capacity ({available})")
        else:
            self.realtime_session_limit = self.realtime_max_sessions = min(
                available, self.capacity
            )

    def get_realtime_capabilities(self):
        capabilities = super().get_realtime_capabilities()
        if capabilities:
            task = capabilities["tasks"][TASK]
            task.update(
                interrupt=self.interrupt,
                instructions=self.update_instructions,
                tool_names=list(self.tool_names),
            )
            if self.client_tools:
                task["accepts_session_tools"] = True
            if not self.text:
                task["input"].remove("text")
                del task["text_trigger"], task["initial_text_silence_ms"]
        return capabilities

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def load(self) -> None:
        # ModelActor calls load/stop in a thread. Keep the scheduler, sessions
        # and all loop-bound primitives on the actor's realtime event loop.
        try:
            asyncio.run_coroutine_threadsafe(self._start_engine(), self._loop).result()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.engine is not None:
            asyncio.run_coroutine_threadsafe(self._stop_engine(), self._loop).result()
            self.engine = None

    @abstractmethod
    async def _start_engine(self) -> None:
        """Load workers, verify native capabilities and warm up."""

    @abstractmethod
    async def _stop_engine(self) -> None:
        """Release workers after session drain."""


class OmniSession(DuplexInputSession):
    """Read native output independently of audio submission and tool results."""

    clear_event: str
    parameters = DuplexInputSession.parameters | {"session_tools"}

    def __init__(self, model: OmniModel, config: dict, runtime: Any):
        super().__init__(model, config, runtime)
        params = config.get("parameters", {})
        self.session_tools: list[dict] = []
        if "session_tools" in params:
            if not model.client_tools:
                raise RealtimeError("invalid_config", "Session tools are unavailable")
            self.session_tools = self._parse_tools(params["session_tools"])
            self.capabilities["tools"] = bool(self.session_tools)
            self.capabilities["tool_names"] = [t["name"] for t in self.session_tools]
        self.native: Any = None
        self._reader: asyncio.Task | None = None
        self._drained = asyncio.Event()
        self._submitting = asyncio.Lock()
        self._cleared = asyncio.Event()
        self._cleared.set()
        self._response: str | None = None
        self._cancelled: str | None = None
        self._ending = False
        self._needs_clock = False
        self._error: Exception | None = None

    @staticmethod
    def _parse_tools(tools: Any) -> list[dict]:
        # Both engines accept flat Realtime function schemas. Keep the
        # allowlist local to this connection, including for shared replicas.
        if not isinstance(tools, list) or len(tools) > 16:
            raise RealtimeError("invalid_config", "Expected at most 16 session tools")
        functions: dict[str, dict] = {}
        for tool in tools:
            if (
                not isinstance(tool, dict)
                or tool.keys() - {"name", "description", "parameters", "type"}
                or tool.get("type", "function") != "function"
                or not isinstance(tool.get("name"), str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool["name"])
                or tool["name"] in functions
                or not isinstance(tool.get("description", ""), str)
                or not isinstance(tool.get("parameters"), dict)
                or tool["parameters"].get("type") != "object"
            ):
                raise RealtimeError("invalid_config", "Invalid session tool definition")
            functions[tool["name"]] = {"type": "function", **tool}
        return list(functions.values())

    async def start(self) -> None:
        await self._open()
        self._reader = asyncio.create_task(self._read())

    @abstractmethod
    async def _open(self) -> None:
        """Create and admit this session."""

    @abstractmethod
    def _events(self) -> AsyncIterator[dict]:
        """Project native events onto the realtime wire schema."""

    @abstractmethod
    async def _append(self, block: bytes, frames: list[str]) -> None:
        """Submit audio with any time-aligned frames."""

    @abstractmethod
    async def _cancel_reply(self) -> None:
        """Stop the reply and request a native clear acknowledgement."""

    @abstractmethod
    async def _end(self) -> None:
        """Request the engine-specific input drain."""

    async def _submit_control(
        self, submit: Callable[..., Awaitable[Any]], *args: Any
    ) -> None:
        # Text and tool results need one more unit, unless an interrupt
        # superseded the submission while it waited for native queue space.
        epoch = self.epoch
        async with self._submitting:
            if epoch != self.epoch:
                return
            await submit(*args)
            if epoch == self.epoch:
                self._needs_clock = True

    async def _advance(self, block: bytes, final: bool) -> None:
        epoch = self.epoch
        frames = list(self.frames.values())
        self.frames.clear()
        for frame in frames:
            await asyncio.to_thread(decode_image, frame)
        async with self._submitting:
            if epoch != self.epoch:
                return
            await self._append(block, frames)
            self.units += 1
            self._needs_clock = False

    async def interrupt(self) -> None:
        # Fence the local queue immediately, then wait for the native boundary
        # before admitting another input or acknowledging the interruption.
        self.epoch += 1
        self.pcm.clear()
        self.frames.clear()
        self.pending.clear()
        self._needs_clock = False
        self._cancelled = self._response
        self._cleared.clear()
        async with self._submitting:
            await self._cancel_reply()
            await self._cleared.wait()

    async def finish_input(self) -> None:
        await self._flush()
        if self._needs_clock:
            await self._advance(bytes(self.unit_bytes), True)
        self._ending = True
        await self._end()
        await self._drained.wait()
        await self.end_outputs()

    async def close(self, reason: str) -> None:
        self._closed = True
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self.native is not None:
            await self._close_native()

    @abstractmethod
    async def _close_native(self) -> None:
        """Release this resident session, including a failed admission."""

    async def iter_outputs(self) -> AsyncIterator[dict]:
        async for item in super().iter_outputs():
            yield item
        if self._error is not None:
            raise self._error

    async def _read(self) -> None:
        try:
            async for event in self._events():
                await self._project(event)
                if self._drained.is_set():
                    return
            raise RuntimeError("Engine closed before input drained")
        except Exception as exc:
            self._error = exc
            await self.end_outputs()

    async def _project(self, event: dict) -> None:
        kind = event["type"]
        response = event.get("response", {})
        rid = event.get("response_id") or response.get("id")
        if kind == "error" or response.get("status") == "failed":
            raise RealtimeError("inference_failed", "Native session failed", 1011)
        if kind == self.clear_event:
            if rid:
                self._cancelled = rid
            if not self._cleared.is_set():
                # Serialize the ack with native output, before the reader can
                # project any buffered chunks belonging to the new epoch.
                await self.emit({"type": "response.interrupted", "epoch": self.epoch})
                self._cleared.set()
            return
        if kind == "response.created":
            self._response = rid
            if not self._cleared.is_set():
                self._cancelled = rid
        elif kind == "response.done" and self._response == rid:
            self._response = None
        if not self._cleared.is_set() or (rid and rid == self._cancelled):
            return
        data: dict[str, Any] = {}
        if kind == "response.output_audio.delta":
            data["audio"] = event["delta"]
        elif kind in (
            "response.output_text.delta",
            "response.output_audio_transcript.delta",
        ):
            data["text"] = event["delta"]
        elif kind == "response.done":
            data["end_of_turn"] = True
            data["yielded"] = response.get("status") == "cancelled"
        elif kind in (
            "sglang.output.stop",
            "sglang.output.pause",
            "sglang.output.resume",
        ):
            data["playback"] = kind.rsplit(".", 1)[1]
        elif kind in ("sglang.unit.done", "input_audio_buffer.unit_done"):
            data["unit_done"] = True
            data["unit"] = event["unit"]
            if "decision" in event:
                data["listening"] = event["decision"] == "listen"
        elif kind == "response.function_call_arguments.done":
            key = event.get("call_id")
            name = event.get("name")
            if (
                not self.capabilities["tools"]
                or not isinstance(name, str)
                or name not in self.capabilities["tool_names"]
                or not isinstance(key, str)
                or not key
                or key in self.pending
                or len(self.pending) >= 16
            ):
                raise RealtimeError(
                    "unexpected_tool_call", "Invalid or excessive native calls", 1011
                )
            try:
                arguments = json.loads(event.get("arguments", ""))
                if not isinstance(arguments, dict):
                    raise ValueError
                if (
                    not self.session_tools
                    and name == "delegate"
                    and (
                        not isinstance(arguments.get("task"), str)
                        or not arguments["task"].strip()
                    )
                ):
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise RealtimeError(
                    "unexpected_tool_call", "Invalid native tool arguments", 1011
                ) from exc
            self.pending[key] = name
            data["tool_calls"] = [
                {"call_id": key, "name": name, "arguments": arguments}
            ]
        if data:
            await self.emit(
                {
                    "type": "inference.step",
                    "epoch": self.epoch,
                    "unit": self.units,
                    **data,
                }
            )
