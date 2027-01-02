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

# CI: linux

import asyncio
import base64
import io
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
from PIL import Image

from ....client.restful.restful_client import _duplex_start
from ....core.realtime.protocol import RealtimeError, RealtimeLimits
from ....core.realtime.runtime import RealtimeRuntime
from ....core.supervisor import SupervisorActor
from ..duplex import TASK
from ..llm_family import match_llm
from ..mlx.amphionlive import AmphionLiveModel
from ..transformers.multimodal.minicpmo import MiniCPMODuplexModel


def _model(cls=AmphionLiveModel):
    family = match_llm(
        "AmphionLive-1.0" if cls is AmphionLiveModel else "MiniCPM-o-4.5"
    )
    model = cls("live-0", family, "/unused")
    model.engine = MagicMock()
    if cls is MiniCPMODuplexModel:
        model.reference_audio = None
        model.voice = "packaged.wav"
    model.engine.open_session.return_value.thinker = SimpleNamespace(
        active_reply=None,
        system_tools=None,
        position_count=0,
        system_ids=[],
        pending_inserts=[],
        max_tool_tokens=512,
        decode_preset=Preset(),
    )
    return model


@dataclass
class Preset:
    yield_threshold: float = 0.005
    min_user_speech_frames: int = 3


def _result(text="", calls=()):
    return SimpleNamespace(
        text_delta=text,
        pcm_patches=[],
        reply_id=2,
        reply_finished=False,
        yield_fired=False,
        tool_calls=calls,
    )


@asynccontextmanager
async def _connection(model, *, limits=None, **params):
    runtime = RealtimeRuntime(
        model, "live", "live-0", limits=limits or RealtimeLimits(max_sessions=4)
    )
    await runtime.start("127.0.0.1")
    try:
        ticket = runtime.issue_ticket("test", TASK)
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                ticket["endpoint"],
                headers={"Authorization": "Bearer " + ticket["ticket"]},
            ) as ws:
                await ws.send_json(_duplex_start(params))
                started = await ws.receive_json(timeout=5)
                assert started["event"] == "session.started"
                caps = started["capabilities"]
                assert caps["unit_ms"] == model.unit_ms
                assert caps["input_clock"] == "audio"
                if "text" in caps["input"]:
                    assert caps["text_trigger"] == "audio_or_input_end"
                    assert caps["initial_text_silence_ms"] == (
                        2000 if model.architecture == "AmphionLive" else 0
                    )
                else:
                    assert "text_trigger" not in caps
                yield runtime, ws
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_only_native_checkpoints_are_discoverable(monkeypatch):
    families = await SupervisorActor.get_builtin_families()
    for name in ("AmphionLive-1.0", "MiniCPM-o-4.5", "MiniCPM-o-5.5"):
        assert name in families[TASK]
        assert name not in families["generate"]
        assert name not in families["chat"]
    for name in ("qwen2.5-instruct", "Qwen3-Omni-Instruct", "MiniCPM-V-4.5"):
        assert name not in families[TASK]
    monkeypatch.setattr(AmphionLiveModel, "_is_darwin_and_apple_silicon", lambda: True)
    for cls in (MiniCPMODuplexModel, AmphionLiveModel):
        model = _model(cls)
        family = model.model_family
        assert cls.match_json(family, model.model_spec, model.quantization) is True
        family.model_ability = ["audio"]
        assert cls.match_json(family, model.model_spec, model.quantization) is not True
        assert not model.get_realtime_capabilities()
        with pytest.raises(RealtimeError, match="support"):
            runtime = RealtimeRuntime(model, "live", "live-0")
            runtime.endpoint = "unused"
            runtime.issue_ticket("test", TASK)


@pytest.mark.asyncio
async def test_interrupt_during_native_step_and_continue_same_session():
    model = _model()
    engine = model.engine
    native = engine.open_session.return_value
    entered, release = threading.Event(), threading.Event()

    def step(session, pcm, eos):
        assert session is native
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
            return _result("old")
        assert session.thinker.decode_preset.yield_threshold == 0
        return _result("new")

    engine.step_pcm16_frame.side_effect = step
    async with _connection(model) as (runtime, ws):
        try:
            with pytest.raises(RealtimeError, match="capacity"):
                runtime.issue_ticket("second", TASK, reserve=True)
            await ws.send_bytes(bytes(2560 * 2))
            assert await asyncio.to_thread(entered.wait, 5)
            await ws.send_json({"event": "input.text", "text": "stale"})
            await ws.send_json({"event": "response.interrupt"})
            out = await ws.receive_json(timeout=2)
            assert out["data"] == {"type": "response.interrupted", "epoch": 1}
            await ws.send_json({"event": "input.text", "text": "new"})
            await ws.send_bytes(bytes(2560))
        finally:
            release.set()
        new = await ws.receive_json(timeout=5)
        assert new["session_id"] == out["session_id"]
        assert new["seq"] == 2 and new["data"]["text"] == "new"
        assert new["data"]["epoch"] == 1
        assert native.thinker.decode_preset == Preset()
        engine.queue_text_insert.assert_called_once_with(
            native, "user", "new", respond=True
        )
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json())["reason"] == "completed"
    assert engine.open_session.call_count == 1
    assert engine.step_pcm16_frame.call_count == 2
    assert runtime.active_count == 0


@pytest.mark.asyncio
async def test_asynchronous_tool_result_while_speaking_and_partial_frame():
    model = _model()
    engine = model.engine
    native = engine.open_session.return_value
    call = SimpleNamespace(name="delegate", arguments={"text": "get weather"})
    engine.step_pcm16_frame.side_effect = [
        _result("checking", [call]),
        _result("still speaking"),
        _result("sunny"),
    ]
    custom = {
        "name": "clock",
        "description": "Time in UTC",
        "parameters": {"type": "object"},
    }
    native.thinker.system_tools = [{"type": "function", "function": custom}]
    async with _connection(model, mode="delegation", session_tools=[custom]) as (
        runtime,
        ws,
    ):
        await ws.send_bytes(bytes(100))
        await ws.send_bytes(bytes(5020))
        first = (await ws.receive_json())["data"]
        key = first["tool_calls"][0]["call_id"]
        assert first["tool_calls"][0]["arguments"] == call.arguments
        assert (await ws.receive_json())["data"]["text"] == "still speaking"
        result = {"event": "tool.result", "call_id": key, "result": "sunny"}
        await ws.send_json(result)
        await ws.send_json(result)
        assert (await ws.receive_json())["data"]["type"] == "tool.rejected"
        await ws.send_json({"event": "session.update", "instructions": "Be brief"})
        await ws.send_bytes(b"\1\0")
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json())["data"]["text"] == "sunny"
        assert (await ws.receive_json())["reason"] == "completed"
    assert engine.open_session.call_count == 1
    assert engine.open_session.call_args.kwargs["session_tools"] == [custom]
    assert [c.args for c in engine.queue_text_insert.call_args_list] == [
        (native, "tool", "result done\ndelegate: sunny"),
        (native, "system", "Be brief"),
    ]
    engine.step_pcm16_frame.assert_called_with(native, b"\1" + bytes(2559), eos=True)
    assert "sunny" not in str(runtime.recent_summaries)


def _image(color):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.asyncio
async def test_minicpm_native_prefill_interleaved_with_generation():
    import numpy as np

    model = _model(MiniCPMODuplexModel)
    native = model.engine
    native.streaming_prefill.return_value = {"success": True}
    native.streaming_generate.return_value = {
        "is_listen": False,
        "text": "answer",
        "audio_waveform": np.array([-1.0, 1.0]),
        "end_of_turn": False,
    }
    async with _connection(model, instructions="Watch") as (_, ws):
        await ws.send_bytes(bytes(32000))
        first = (await ws.receive_json())["data"]
        assert base64.b64decode(first["audio"]) == b"\0\x80\xff\x7f"
        for kind, color in (("image", "red"), ("video", "green"), ("video", "blue")):
            await ws.send_json({"event": "input." + kind, "data": _image(color)})
        await ws.send_json({"event": "input.text", "text": "now"})
        await ws.send_bytes(b"\0\x40" * 16000)
        assert (await ws.receive_json())["data"]["unit"] == 2
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json())["event"] == "session.closed"
    assert native.prepare.call_count == 1
    assert [c[0] for c in native.mock_calls if c[0].startswith("streaming_")] == [
        "streaming_prefill",
        "streaming_generate",
        "streaming_prefill",
        "streaming_generate",
    ]
    args = native.streaming_prefill.call_args.kwargs
    assert args["text_list"] == ["user: now\n"]
    assert [im.getpixel((0, 0)) for im in args["frame_list"]] == [
        (255, 0, 0),
        (0, 0, 255),
    ]
    assert np.all(args["audio_waveform"] == 0.5)
    native.decoder.reset.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,code",
    [
        ({"event": "input.video", "data": "AA=="}, "unsupported_modality"),
        ({"event": "input.text", "text": "hi", "role": "system"}, "invalid_event"),
        ({"event": "input.text", "text": "a" * 2049}, "invalid_event"),
        ({"event": "response.interrupt", "extra": 1}, "invalid_event"),
        (b"x", "invalid_audio"),
    ],
)
async def test_reject_invalid_input(message, code):
    async with _connection(_model()) as (_, ws):
        if isinstance(message, bytes):
            await ws.send_bytes(message)
        else:
            await ws.send_json(message)
        assert (await ws.receive_json())["code"] == code


def test_ordinary_model_cannot_register_duplex_or_use_chat_engine():
    import json

    from ..llm_family import CustomLLMFamilyV2
    from ..transformers.core import PytorchChatModel

    family = _model(MiniCPMODuplexModel).model_family
    spec = family.dict()
    spec.update(model_name="invalid", model_family="qwen2.5-instruct")
    with pytest.raises(ValueError, match="native full-duplex"):
        CustomLLMFamilyV2.parse_raw(json.dumps(spec))
    family.model_ability.append("chat")
    assert not PytorchChatModel.match(family, family.model_specs[0], "none")


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [AmphionLiveModel, MiniCPMODuplexModel])
async def test_native_session_admission_fails_before_started(backend):
    model = _model(backend)
    params = {}
    if backend is AmphionLiveModel:
        params = dict(
            mode="delegation",
            session_tools=[
                {"name": "unknown", "description": "test", "parameters": {}}
            ],
        )
        code = "invalid_config"
    else:
        model.engine.prepare.side_effect = RuntimeError("prepare failed")
        code = "inference_failed"
    runtime = RealtimeRuntime(model, "live", "live-0")
    await runtime.start("127.0.0.1")
    try:
        ticket = runtime.issue_ticket("test", TASK)
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                ticket["endpoint"],
                headers={"Authorization": "Bearer " + ticket["ticket"]},
            ) as ws:
                await ws.send_json(_duplex_start(params))
                first = await ws.receive_json(timeout=3)
                assert first["event"] == "error" and first["code"] == code
    finally:
        await runtime.stop()
    model.engine.step_pcm16_frame.assert_not_called()
    model.engine.streaming_prefill.assert_not_called()


@pytest.mark.asyncio
async def test_session_options_and_context_bound():
    model = _model()
    runtime = RealtimeRuntime(model, "live", "live-0")
    for params in (
        {"barge_in_ms": True},
        {"mode": "chat"},
        {"language": "xx"},
        {"tools": []},
    ):
        with pytest.raises(RealtimeError, match="barge_in_ms|Expected|parameters"):
            model.create_realtime_session(_duplex_start(params), runtime)
    start = _duplex_start({})
    start["input"]["audio"]["sample_rate"] = 8000
    with pytest.raises(RealtimeError, match="16 kHz"):
        model.create_realtime_session(start, runtime)
    model.engine.open_session.return_value.thinker.position_count = 40960
    async with _connection(model, barge_in_ms=320) as (_, ws):
        await ws.send_bytes(bytes(2560))
        assert (await ws.receive_json())["code"] == "context_length_exceeded"
    opts = model.engine.open_session.call_args.kwargs
    assert opts["decode_overrides"]["force_yield_after"] == 0.32
    model.engine.step_pcm16_frame.assert_not_called()


@pytest.mark.asyncio
async def test_minicpm_interrupt_does_not_affect_next_unit_or_session():
    model = _model(MiniCPMODuplexModel)
    native = model.engine
    native.streaming_prefill.return_value = {"success": True}
    native.force_listen_count = 0
    native._streaming_generate_count = 7
    observed = []

    def generate(**kwargs):
        observed.append(native.force_listen_count)
        native._streaming_generate_count += 1
        return dict(text="", is_listen=True, audio_waveform=None, end_of_turn=False)

    native.streaming_generate.side_effect = generate
    async with _connection(model) as (_, ws):
        await ws.send_bytes(bytes(32000))
        await ws.receive_json()
        await ws.send_json({"event": "response.interrupt"})
        assert (await ws.receive_json())["data"]["type"] == "response.interrupted"
        await ws.send_bytes(bytes(64000))
        for _ in range(2):
            assert (await ws.receive_json())["data"]["listening"]
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json())["reason"] == "completed"
    assert observed == [0, 9, 0]
    assert native.force_listen_count == 0
    native._reset_token2wav_for_new_turn.assert_called_once()
    native.prepare.assert_called_once()
    native.decoder.reset.assert_called_once()
    native._reset_streaming_state.assert_called_once()
    native.as_simplex.assert_called_once_with(reset_token2wav_cache=True)

    async with _connection(model) as (_, ws):
        await ws.send_bytes(bytes(32000))
        assert (await ws.receive_json())["data"]["listening"]
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json())["reason"] == "completed"
    assert observed == [0, 9, 0, 0]
    assert native.prepare.call_count == native.as_simplex.call_count == 2
    native._reset_token2wav_for_new_turn.assert_called_once()


@pytest.mark.asyncio
async def test_bad_frames_rejected_before_model_forward():
    model = _model(MiniCPMODuplexModel)
    async with _connection(model) as (_, ws):
        await ws.send_json({"event": "input.video", "data": "not an image!"})
        await ws.send_bytes(bytes(32000))
        assert (await ws.receive_json())["code"] == "invalid_image"
    model.engine.streaming_prefill.assert_not_called()


@pytest.mark.asyncio
async def test_native_text_insertion_without_interrupt():
    model = _model()
    engine = model.engine
    native = engine.open_session.return_value
    seen = []

    def step(session, pcm, eos):
        seen.append((session, engine.queue_text_insert.call_count))
        return _result("adjusted" if seen[-1][1] else "first")

    engine.step_pcm16_frame.side_effect = step
    async with _connection(model) as (_, ws):
        await ws.send_bytes(bytes(2560))
        first = (await ws.receive_json())["data"]
        assert first["text"] == "first" and not first["end_of_turn"]
        await ws.send_json({"event": "input.text", "text": "A correction"})
        await ws.send_json({"event": "session.update", "instructions": "Be concise"})
        await ws.send_bytes(bytes(2560))
        second = (await ws.receive_json())["data"]
        assert second["text"] == "adjusted" and second["epoch"] == 0
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json())["reason"] == "completed"
    assert seen == [(native, 0), (native, 2)]
    engine.open_session.assert_called_once()


@pytest.mark.asyncio
async def test_exact_boundary_flushes_active_native_audio_once():
    model = _model()
    engine = model.engine
    native = engine.open_session.return_value
    native.thinker.active_reply = SimpleNamespace(speech_pending=False)
    last = _result()
    last.reply_finished = True
    last.pcm_patches = [bytes(10), bytes(16)]
    engine.step_pcm16_frame.side_effect = [_result("reply"), last]
    async with _connection(model) as (_, ws):
        await ws.send_bytes(bytes(2560))
        assert (await ws.receive_json())["data"]["text"] == "reply"
        await ws.send_json({"event": "input.end"})
        end = (await ws.receive_json())["data"]
        assert end["end_of_turn"]
        assert base64.b64decode(end["audio"]) == bytes(26)
        assert (await ws.receive_json())["reason"] == "completed"
    engine.step_pcm16_frame.assert_called_with(native, b"", eos=True)
