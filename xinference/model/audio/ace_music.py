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

import argparse
import asyncio
import os
import sysconfig
import tempfile
import threading
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from ...core.exceptions import InvalidModelRequestError
from .ace_music_cache import lm_directory
from .native_async import settle_request

_RATE = 48000
_CODECS = {"wav": "pcm_s16le", "flac": "flac", "mp3": "libmp3lame"}


def _flag(name: str, value: Any) -> bool:
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _options(input: str, stream: bool, kwargs: dict) -> dict:
    from ...thirdparty.ace_music_v1_flash.acemusic.options import (
        SAMPLING_DEFAULTS,
        validate_options,
    )

    values = dict(kwargs)
    caption = values.pop("instruct", None)
    lyrics = values.pop("lyrics", input)
    caption = values.pop("caption", caption)
    if not isinstance(lyrics, str) or not isinstance(caption, str):
        raise ValueError("Provide lyrics as input and a music description as instruct")
    if lyrics.strip().lower() == "[instrumental]":
        lyrics = ""
    sampling = values.pop("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be an object")
    stages = {}
    for stage, overrides in sampling.items():
        if stage not in SAMPLING_DEFAULTS or not isinstance(overrides, dict):
            raise ValueError("sampling stages must be plan, abc or music objects")
        stages[stage] = dict(overrides)
    for key in list(values):
        if key.startswith("sampling."):
            fields = key.split(".")
            if len(fields) != 3 or fields[1] not in SAMPLING_DEFAULTS:
                raise ValueError(f"Invalid sampling option: {key}")
            stages.setdefault(fields[1], {}).setdefault(fields[2], values.pop(key))
        elif key in ("temperature", "top_k", "top_p"):
            stages.setdefault("music", {}).setdefault(key, values.pop(key))
    for stage, settings in stages.items():
        if settings.keys() - SAMPLING_DEFAULTS[stage].keys():
            raise ValueError(f"Unknown sampling option for {stage}")
        if any(isinstance(v, bool) for v in settings.values()):
            raise ValueError(f"Sampling options for {stage} must be numbers")
    allowed = {
        "duration",
        "max_duration",
        "bpm",
        "keyscale",
        "timesignature",
        "seed",
        "abc",
        "score",
        "steps",
        "cfg_scale",
        "sampler",
        "redo",
        "fixed_window",
    }
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"Unsupported ACE-Music options: {sorted(unknown)}")
    for key in ("abc", "fixed_window"):
        if key in values:
            values[key] = _flag(key, values[key])
    for key in ("duration", "max_duration", "bpm", "steps", "cfg_scale", "redo"):
        if isinstance(values.get(key), bool):
            raise ValueError(f"{key} must be a number")
    if "redo" in values and not float(values["redo"]).is_integer():
        raise ValueError("redo must be an integer")
    if values.get("steps") == 0:
        raise ValueError("steps must be positive")
    if values.get("seed") is not None and type(values["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if values.get("score") is not None and not isinstance(values["score"], str):
        raise ValueError("score must be ABC text")
    values.update(caption=caption, lyrics=lyrics, sampling=stages, streaming=stream)
    options = validate_options(values)
    # The generic validator accepts higher guidance, but the Flash DiT rejects
    # it only after the language model has generated the music tokens.
    if options.get("cfg_scale", 1.0) != 1.0:
        raise ValueError("ACE-Music-V1-Flash requires cfg_scale=1.0")
    return options


class _AudioSink:
    """Non-seekable FFmpeg output. Each drain continues the same container."""

    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, data: bytes) -> int:
        self.data.extend(data)
        return len(data)

    def drain(self) -> bytes:
        data = bytes(self.data)
        self.data.clear()
        return data


class _Encoder:
    def __init__(self, fmt: str):
        self.output = None
        self.sink = _AudioSink()
        if fmt != "pcm":
            import av

            self.output = av.open(
                self.sink, "w", format=fmt, options={"flush_packets": "1"}
            )
            self.stream = self.output.add_stream(_CODECS[fmt], rate=_RATE)
            self.stream.layout = "stereo"
            if fmt == "mp3":
                self.stream.bit_rate = 320000

    def encode(self, audio) -> bytes:
        import numpy as np

        if not np.isfinite(audio).all():
            raise RuntimeError("Non-finite decoder PCM")
        pcm = np.rint(audio * 32768).clip(-32768, 32767).astype("<i2")
        if self.output is None:
            return pcm.tobytes()
        import av

        frame = av.AudioFrame.from_ndarray(
            pcm.reshape(1, -1), format="s16", layout="stereo"
        )
        frame.sample_rate = _RATE
        self.output.mux(self.stream.encode(frame))
        return self.sink.drain()

    def finish(self) -> bytes:
        if self.output is not None:
            self.output.mux(self.stream.encode(None))
            self.output.close()
        return self.sink.drain()


class AceMusicModel:
    # ModelActor can cancel an in-flight async read, including before first audio.
    allow_batch = True
    realtime_native_async = True
    _cancel_async_request_on_abort = True
    lm_backend: str

    def __init__(self, model_uid: str, model_path: str, model_spec, **kwargs):
        self._model_uid = model_uid
        self.model_family = self.model_spec = model_spec
        self._path = Path(model_path)
        self._kwargs = kwargs
        self._pipeline: Any = None
        self._root: Optional[tempfile.TemporaryDirectory] = None
        self._active: Any = None
        self._lock = asyncio.Lock()

    @property
    def model_ability(self):
        return self.model_spec.model_ability

    def load(self) -> None:
        # The supervisor serializes the model before the actor loads it.
        self._running = threading.Lock()
        from ...thirdparty import ace_music_v1_flash
        from ...thirdparty.ace_music_v1_flash.acemusic.backend import (
            add_model_arguments,
            checkpoint_scheme,
            worker_commands,
        )
        from ...thirdparty.ace_music_v1_flash.acemusic.pipeline import Pipeline

        config = self._kwargs
        if config.get("lm_backend", self.lm_backend) != self.lm_backend:
            raise ValueError(
                f"{self.model_spec.engine} requires lm_backend={self.lm_backend}"
            )
        staged = _flag("staged", config.get("staged", False))
        low_vram = _flag("low_vram", config.get("low_vram", False))
        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        args = parser.parse_args([])
        args.models = self._path
        args.target = self._path / lm_directory(self.model_spec.quantization)
        if checkpoint_scheme(args.target) != self.model_spec.quantization:
            raise ValueError(
                "ACE-Music LM precision does not match the requested quantization"
            )
        args.backend = "pytorch"
        args.lm_backend = self.lm_backend
        args.audio_device = "cuda"
        args.lm_device = "cuda"
        if self.lm_backend == "vllm":
            if config.get("use_drafter"):
                args.drafter = self._path / "drafter"
            if config.get("gpu_memory_utilization") is not None:
                args.gpu_memory_utilization = float(config["gpu_memory_utilization"])
                if not 0 < args.gpu_memory_utilization <= 1:
                    raise ValueError("gpu_memory_utilization must be in (0, 1]")
            if config.get("kv_cache_memory_bytes") is not None:
                args.kv_cache_memory_bytes = int(config["kv_cache_memory_bytes"])
                if args.kv_cache_memory_bytes <= 0:
                    raise ValueError("kv_cache_memory_bytes must be positive")
        commands = worker_commands(args)
        # Upstream starts python -m acemusic.* and vLLM spawns more workers.
        # Expose the bundled package to these processes without changing the actor.
        vendor = Path(ace_music_v1_flash.__file__).resolve().parent
        pythonpath = os.pathsep.join(
            filter(None, (str(vendor), os.environ.get("PYTHONPATH")))
        )
        env = [
            f"ACEMUSIC_LOW_VRAM={int(low_vram)}",
            "PYTHONSAFEPATH=1",
            f"PYTHONPATH={pythonpath}",
        ]
        # The parent image may put a different cuDNN on LD_LIBRARY_PATH.
        # Resolve all dynamically loaded sublibraries from the worker's wheel.
        nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
        libs = [nvidia / name / "lib" for name in ("cudnn", "cu13", "cusparselt")]
        paths = [str(lib) for lib in libs if lib.is_dir()]
        if paths:
            if os.environ.get("LD_LIBRARY_PATH"):
                paths.append(os.environ["LD_LIBRARY_PATH"])
            env.append(f"LD_LIBRARY_PATH={os.pathsep.join(paths)}")
        commands = {name: ["env", *env, *cmd] for name, cmd in commands.items()}
        self._root = tempfile.TemporaryDirectory(prefix="xinference-ace-music-")
        try:
            self._pipeline = Pipeline(
                commands, Path(self._root.name) / "logs", staged=staged
            )
            self._pipeline.pause_lm = low_vram
            for worker in dict.fromkeys(self._pipeline.workers.values()):
                worker.wait_ready()
        except BaseException:
            self.stop()
            raise

    def _run(self, pipeline, session) -> None:
        # A staged run can replace the LM process with audio workers. Shutdown
        # must wait for the handoff, independently of a slow HTTP reader.
        with self._running:
            if pipeline is not self._pipeline:
                raise RuntimeError("ACE-Music is not loaded")
            pipeline.run(session)

    def stop(self) -> None:
        if self._pipeline is None and self._root is None:
            return
        pipeline, self._pipeline = self._pipeline, None
        active = self._active
        try:
            if active is not None:
                active.request_cancel()
        finally:
            with self._running:
                try:
                    if pipeline is not None:
                        pipeline.close()
                finally:
                    if self._root is not None:
                        self._root.cleanup()
                        self._root = None

    async def async_speech(
        self,
        input: str,
        voice: Optional[str] = None,
        response_format: str = "wav",
        speed: float = 1.0,
        stream: bool = False,
        **kwargs,
    ):
        if voice not in (None, "", "default") or speed != 1.0:
            raise InvalidModelRequestError(
                "Describe vocals in instruct and use speed=1.0"
            )
        fmt = (response_format or "wav").lower()
        if fmt not in (*_CODECS, "pcm"):
            raise InvalidModelRequestError("Choose wav, flac, mp3 or pcm")
        try:
            options = _options(input, stream, kwargs)
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise InvalidModelRequestError(str(exc)) from exc
        chunks = self._generate(options, fmt)
        if stream:
            return chunks
        async with aclosing(chunks):
            return b"".join([chunk async for chunk in chunks])

    speech = async_speech

    async def _generate(self, options: dict, fmt: str) -> AsyncGenerator[bytes, None]:
        from ...thirdparty.ace_music_v1_flash.acemusic.session import Session

        # Pipeline.run owns both workers' JSON lines. Never mix two conversations.
        async with self._lock:
            pipeline = self._pipeline
            if pipeline is None:
                raise RuntimeError("ACE-Music is not loaded")
            loop = asyncio.get_running_loop()
            ready = asyncio.Event()

            class Song(Session):
                def append(self, start, values, **kwargs):
                    super().append(start, values, **kwargs)
                    loop.call_soon_threadsafe(ready.set)

            with tempfile.TemporaryDirectory(
                prefix="xinference-ace-song-"
            ) as directory:
                session = self._active = Song(Path(directory), options)
                job = asyncio.create_task(
                    asyncio.to_thread(self._run, pipeline, session)
                )
                job.add_done_callback(lambda _: ready.set())
                try:
                    async with aclosing(
                        self._audio(session, job, ready, fmt)
                    ) as chunks:
                        async for data in chunks:
                            yield data
                finally:
                    try:
                        if not job.done():
                            try:
                                session.request_cancel()
                            finally:
                                await settle_request(job)
                    finally:
                        self._active = None

    @staticmethod
    async def _audio(session, job, ready, fmt) -> AsyncGenerator[bytes, None]:
        from ...thirdparty.ace_music_v1_flash.acemusic.audio_output import (
            BLOCK,
            CONTEXT,
            committed_pcm,
            processed_range,
            track_gain,
            write_audio,
        )

        cursor = 0
        gain = None
        encoder = None
        try:
            while True:
                await ready.wait()
                ready.clear()
                done = job.done()
                if done:
                    job.result()
                    if session.status != "complete":
                        error = next(
                            (
                                e["message"]
                                for e in reversed(session.events)
                                if e["event"] == "error"
                            ),
                            session.status,
                        )
                        raise RuntimeError(f"ACE-Music generation failed: {error}")
                if not done and not session.options["streaming"]:
                    continue
                with session.lock:
                    pcm = committed_pcm(session.pcm)
                if done and not len(pcm):
                    raise RuntimeError("ACE-Music returned no audio")
                if not session.options["streaming"] and fmt != "pcm":
                    path = session.directory / f"music.{fmt}"
                    await settle_request(asyncio.to_thread(write_audio, pcm, path, fmt))
                    yield path.read_bytes()
                    return
                # Timeline.append already removed editable overlap. Retain only the
                # mastering filter's right context until the next append or EOS.
                end = len(pcm) if done else len(pcm) - CONTEXT
                if cursor < end and gain is None:
                    gain = await asyncio.to_thread(track_gain, pcm)
                    encoder = _Encoder(fmt)
                while cursor < end:
                    stop = min(cursor + BLOCK, end)
                    audio = await asyncio.to_thread(
                        processed_range, pcm, cursor, stop, gain
                    )
                    assert encoder is not None
                    chunk = encoder.encode(audio)
                    cursor = stop
                    if chunk:
                        yield chunk
                if done:
                    assert encoder is not None
                    tail = encoder.finish()
                    if tail:
                        yield tail
                    return
        finally:
            if encoder is not None and encoder.output is not None:
                encoder.output.close()
