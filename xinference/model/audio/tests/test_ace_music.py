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

import asyncio
import io
import json
import os
import pickle
import subprocess
import sys
import threading
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from packaging.requirements import Requirement

from ....core.exceptions import InvalidModelRequestError, RequestIdConflictError
from ....core.utils import filter_virtualenv_packages_by_markers
from ....thirdparty.ace_music_v1_flash import acemusic
from ..ace_music import _Encoder
from ..core import match_audio
from ..engine import PyTorchAceMusicAudioModel, VLLMAceMusicAudioModel


@pytest.fixture
def official(monkeypatch, tmp_path):
    # No GPU, weights, or native dependencies in the registry/stream tests.
    class Session:
        def __init__(self, root, options):
            self.directory = root
            self.options = options
            self.pcm = root / "audio.f32"
            self.pcm.touch()
            self.status = "running"
            self.lock = threading.Lock()
            self.events = []
            self.cancelled = threading.Event()

        def append(self, start, values):
            with self.lock, self.pcm.open("ab") as f:
                assert f.tell() == start * 8
                f.write(values.astype("<f4").tobytes())

        def request_cancel(self):
            self.cancelled.set()

    pipeline = Mock()
    worker = Mock()
    pipeline.workers = {"lm": Mock(), "dit": worker, "decoder": worker}
    factory = Mock(return_value=pipeline)
    commands = Mock(return_value={"lm": ["lm"], "audio": ["audio"]})
    backend = SimpleNamespace(
        add_model_arguments=lambda parser: None,
        checkpoint_scheme=lambda path: "bf16",
        worker_commands=commands,
    )
    for name, module in {
        "session": SimpleNamespace(Session=Session),
        "backend": backend,
        "pipeline": SimpleNamespace(Pipeline=factory),
        "options": SimpleNamespace(
            SAMPLING_DEFAULTS={
                k: {"top_p": 1, "temperature": 1, "top_k": 30}
                for k in ("abc", "plan", "music")
            },
            validate_options=lambda values: values,
        ),
        "audio_output": SimpleNamespace(
            BLOCK=128,
            CONTEXT=5,
            committed_pcm=lambda path: np.fromfile(path, dtype="<f4").reshape(-1, 2),
            processed_range=lambda pcm, start, end, gain: pcm[start:end] * gain,
            track_gain=lambda pcm: 1,
            write_audio=Mock(),
        ),
    }.items():
        monkeypatch.setitem(sys.modules, f"{acemusic.__name__}.{name}", module)
    spec = SimpleNamespace(
        engine="PyTorch", quantization="bf16", model_ability=["text2music"]
    )
    model = PyTorchAceMusicAudioModel("music", str(tmp_path), spec)
    model = pickle.loads(pickle.dumps(model))
    model.load()
    try:
        yield model, pipeline, commands, factory
    finally:
        model.stop()


@pytest.mark.parametrize("engine", [PyTorchAceMusicAudioModel, VLLMAceMusicAudioModel])
def test_runtime_dependencies(engine):
    spec = match_audio("ACE-Music-V1-Flash", "modelscope", engine.engine_name)
    packages = filter_virtualenv_packages_by_markers(
        spec.virtualenv.packages, model_engine=engine.engine_name, cuda_version=None
    )
    assert not any("git+" in package for package in packages)
    names = {Requirement(package).name.lower() for package in packages}
    assert "acemusic" not in names and "acemusic" not in engine.required_libs
    assert {
        "numpy",
        "scipy",
        "pyyaml",
        "loguru",
        "py3langid",
        "torch",
        "transformers",
    } <= names
    assert ("vllm" in names) == (engine is VLLMAceMusicAudioModel)


def test_bundled_workers_and_plugin(official, monkeypatch, tmp_path):
    model, _, _, factory = official
    model.stop()
    other = tmp_path / "other"
    other.mkdir()
    (other / "acemusic.py").write_text("raise ImportError('wrong package')")
    monkeypatch.setenv("PYTHONPATH", str(other))
    model.load()
    assert os.environ["PYTHONPATH"] == str(other)
    package = Path(acemusic.__file__).resolve()
    for cmd in factory.call_args.args[0].values():
        env = os.environ.copy()
        env.update(item.split("=", 1) for item in cmd[1:-1])
        assert env["PYTHONPATH"].split(os.pathsep) == [
            str(package.parent.parent),
            str(other),
        ]
        path = subprocess.check_output(
            [sys.executable, "-S", "-c", "import acemusic; print(acemusic.__file__)"],
            env=env,
            cwd=tmp_path,
            text=True,
        )
        assert Path(path.strip()).resolve() == package

    plugins = package.parent / "backend" / "pytorch" / "vllm_plugins"
    assert any(
        entry.group == "vllm.general_plugins"
        and entry.name == "acemusic_loop"
        and entry.value == "acemusic.backend.pytorch.lm_plugin:register"
        for dist in metadata.distributions(path=[str(plugins)])
        for entry in dist.entry_points
    )


def test_lifecycle_and_lm_backends(official, tmp_path, monkeypatch):
    model, pipeline, commands, factory = official
    assert model.model_ability == ["text2music"]
    assert "ACEMUSIC_LOW_VRAM=0" in factory.call_args.args[0]["lm"]
    args = commands.call_args.args[0]
    assert (args.backend, args.lm_backend, args.target) == (
        "pytorch",
        "transformers",
        tmp_path / "lm",
    )
    pipeline.workers["dit"].wait_ready.assert_called_once()
    root = Path(model._root.name)
    model.stop()
    assert not root.exists()
    pipeline.close.assert_called_once()
    spec = SimpleNamespace(quantization="bf16", engine="vLLM")
    other = VLLMAceMusicAudioModel(
        "v",
        str(tmp_path),
        spec,
        use_drafter=True,
        low_vram=True,
        staged=True,
        gpu_memory_utilization=0.2,
        kv_cache_memory_bytes=1024,
    )
    cudnn = tmp_path / "nvidia" / "cudnn" / "lib"
    cudnn.mkdir(parents=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/parent/lib")
    monkeypatch.setattr("sysconfig.get_path", lambda _: str(tmp_path))
    other.load()
    for cmd in factory.call_args.args[0].values():
        assert f"LD_LIBRARY_PATH={cudnn}:/parent/lib" in cmd
    args = commands.call_args.args[0]
    assert (args.lm_backend, args.drafter) == ("vllm", tmp_path / "drafter")
    assert args.gpu_memory_utilization == 0.2 and args.kv_cache_memory_bytes == 1024
    assert factory.call_args.kwargs["staged"]
    assert "ACEMUSIC_LOW_VRAM=1" in factory.call_args.args[0]["audio"]
    other.stop()
    pipeline.workers["lm"].wait_ready.side_effect = RuntimeError("worker failed")
    with pytest.raises(RuntimeError, match="worker failed"):
        other.load()
    assert other._pipeline is None and other._root is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed": 1.1},
        {"voice": "alice"},
        {"response_format": "ogg"},
        {"abc": "nope"},
        {"sampling": {"song": {}}},
        {"sampling": {"plan": {"foo": 1}}},
        {"top_k_bad": 1},
        {"duration": True},
        {"steps": 0},
        {"top_p": True},
        {"cfg_scale": 1.2},
        {"redo": 16.5},
        {"seed": True},
        {"score": False},
    ],
)
@pytest.mark.asyncio
async def test_reject_invalid_request(official, kwargs):
    model, pipeline, *_ = official
    with pytest.raises(InvalidModelRequestError):
        await model.speech("", instruct="piano", **kwargs)
    pipeline.run.assert_not_called()


def _stereo(frames):
    return (
        np.column_stack([np.arange(frames), -np.arange(frames)]).astype("float32")
        / 32768
    )


@pytest.mark.asyncio
async def test_real_time_pcm_and_tail(official):
    model, pipeline, *_ = official
    release = threading.Event()
    samples = _stereo(325)

    def run(song):
        song.append(0, samples[:135])
        assert release.wait(5)
        song.append(135, samples[135:])
        song.status = "complete"

    pipeline.run.side_effect = run
    stream = await model.speech(
        "[Instrumental]",
        instruct="jazz",
        stream=True,
        response_format="pcm",
        seed=2,
        temperature=0.8,
        top_k=20,
        sampling={"abc": {"top_k": 2}, "music": {"top_k": 4}},
        **{"sampling.plan.top_p": 0.6},
    )
    first = await asyncio.wait_for(anext(stream), 3)
    try:
        session = model._active
        assert session.status == "running"
        assert session.options["sampling"] == {
            "abc": {"top_k": 2},
            "plan": {"top_p": 0.6},
            "music": {"temperature": 0.8, "top_k": 4},
        }
        assert session.options["caption"] == "jazz" and session.options["lyrics"] == ""
        assert session.options["streaming"] and session.options["seed"] == 2
    finally:
        release.set()
    pcm = first + b"".join([data async for data in stream])
    assert pcm == (samples * 32768).astype("<i2").tobytes()
    assert not session.directory.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("before_first", [True, False])
async def test_cancel_and_recover(official, before_first):
    model, pipeline, *_ = official
    started = threading.Event()

    def run(song):
        if not before_first:
            song.append(0, _stereo(35))
        started.set()
        assert song.cancelled.wait(5)
        song.status = "paused"

    pipeline.run.side_effect = run
    stream = await model.speech(
        "", caption="ambient", stream=True, response_format="pcm"
    )
    task = asyncio.create_task(anext(stream))
    assert await asyncio.to_thread(started.wait, 3)
    song = model._active
    if before_first:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await task
        await stream.aclose()
    assert song.cancelled.is_set() and model._active is None
    assert not song.directory.exists()

    def recover(session):
        assert session.options["lyrics"] == "[Verse]\n雨停了"
        session.append(0, _stereo(16))
        session.status = "complete"

    pipeline.run.side_effect = recover
    assert (
        len(
            await model.speech("[Verse]\n雨停了", instruct="pop", response_format="pcm")
        )
        == 64
    )


@pytest.mark.asyncio
async def test_isolated_requests_and_worker_error(official):
    model, pipeline, *_ = official

    def run(song):
        frames = song.options["seed"]
        song.append(0, _stereo(frames))
        song.status = "complete"

    pipeline.run.side_effect = run

    async def request(seed):
        return await model.speech("", caption="rock", response_format="pcm", seed=seed)

    a, b = await asyncio.gather(request(20), request(28))
    assert (len(a), len(b)) == (80, 112)
    assert len({call.args[0].directory for call in pipeline.run.call_args_list}) == 2

    def fail(song):
        song.events.append({"event": "error", "message": "DiT failure"})
        song.status = "failed"

    pipeline.run.side_effect = fail
    with pytest.raises(RuntimeError, match="DiT failure"):
        await request(20)
    assert model._active is None


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3"])
def test_single_stream_container(fmt):
    av = pytest.importorskip("av")
    encoder = _Encoder(fmt)
    chunks = [encoder.encode(_stereo(16000)) for _ in range(3)]
    assert chunks[0]
    chunks.append(encoder.finish())
    with av.open(io.BytesIO(b"".join(chunks))) as output:
        audio = output.streams.audio[0]
        assert (audio.sample_rate, audio.channels) == (48000, 2)
        frames = sum(chunk.samples for chunk in output.decode(audio))
        assert 48000 <= frames <= 48000 + (2304 if fmt == "mp3" else 0)


@pytest.fixture
def music_actor(official):
    from ....core.model import ModelActor

    model = official[0]
    model.model_family.to_description = lambda: {"model_type": "audio"}
    actor = ModelActor("127.0.0.1:1", "127.0.0.1:2", model, "music-rep0")
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    return actor


@pytest.mark.asyncio
async def test_actor_tracks_speech_request_without_passing_id_to_inference(
    official, music_actor
):
    import inspect

    from ....core.model import ModelActor

    model, pipeline, *_ = official
    actor = music_actor
    started = threading.Event()

    def run(song):
        assert "request_id" not in song.options
        started.set()
        assert song.cancelled.wait(5)
        song.status = "paused"

    pipeline.run.side_effect = run
    stream = await inspect.unwrap(ModelActor.speech)(
        actor, "", "", "pcm", stream=True, instruct="ambient", request_id="song"
    )
    reading = asyncio.create_task(anext(stream, None))
    assert await asyncio.to_thread(started.wait, 3)
    await actor._request_streams["song"].abort(model, "song")
    assert await reading is None
    assert not actor._request_streams and model._active is None


def _speech_poster(monkeypatch, ref):
    from fastapi import Request

    from ....api import restful_api

    monkeypatch.setattr(restful_api, "require_model", AsyncMock(return_value=ref))
    api = Mock(spec=restful_api.RESTfulAPI)

    async def post(disconnect=None, **kwargs):
        body = json.dumps(
            dict(
                model="music",
                input="",
                response_format="pcm",
                kwargs=json.dumps(dict(instruct="rock", **kwargs)),
            )
        ).encode()
        messages = [{"type": "http.request", "body": body}]

        async def receive():
            if messages:
                return messages.pop()
            if disconnect is not None:
                assert await asyncio.to_thread(disconnect.wait, 3)
                return {"type": "http.disconnect"}
            await asyncio.Event().wait()

        request = Request(
            {"type": "http", "headers": [(b"x-request-id", b"same")]}, receive
        )
        return await restful_api.RESTfulAPI.create_speech(api, request, None, None)

    return post


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", [None, "song"])
async def test_non_streaming_disconnect_cancels_song_and_allows_next(
    official, music_actor, monkeypatch, request_id
):
    model, pipeline, *_ = official
    started = threading.Event()
    samples = _stereo(32)

    def run(song):
        assert (
            "request_id" not in song.options and "_speech_call_id" not in song.options
        )
        if not started.is_set():
            started.set()
            assert song.cancelled.wait(5)
            assert song.directory.is_dir()
            song.status = "paused"
        else:
            song.append(0, samples)
            song.status = "complete"

    pipeline.run.side_effect = run
    call_ids = []
    tasks = []

    async def speech(**kwargs):
        call_ids.append(kwargs.get("_speech_call_id", kwargs["request_id"]))
        # Cancelling the HTTP caller alone must not stop the remote actor.
        task = asyncio.create_task(music_actor.speech(**kwargs))
        tasks.append(task)
        return await asyncio.shield(task)

    async def abort(request_id):
        return await music_actor.abort_request(request_id, block_duration=0)

    ref = SimpleNamespace(speech=speech, abort_request=AsyncMock(side_effect=abort))
    post = _speech_poster(monkeypatch, ref)
    options = {"request_id": request_id} if request_id else {}
    response = await asyncio.wait_for(post(started, **options), 4)
    assert response.status_code == 499
    ref.abort_request.assert_awaited_once_with(call_ids[0])
    # A public ID can be reused once the actor finishes cancelling the song.
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(tasks[0], 4)
    response = await asyncio.wait_for(post(**options), 4)
    assert call_ids[0] and call_ids[0] not in (request_id, call_ids[1])
    assert response.status_code == 200 and response.media_type == "audio/pcm"
    assert response.body == (samples * 32768).astype("<i2").tobytes()
    first = pipeline.run.call_args_list[0].args[0]
    assert first.cancelled.is_set() and first.status == "paused"
    assert not first.directory.exists()
    assert model._active is None and music_actor._serve_count == 0


@pytest.mark.asyncio
async def test_non_streaming_speech_public_id_conflict_and_abort(
    official, music_actor, monkeypatch
):
    from ....api.model_request_logging import InferenceRequestRejected

    _, pipeline, *_ = official
    started = threading.Event()

    def run(song):
        started.set()
        assert song.cancelled.wait(5)
        song.status = "paused"

    pipeline.run.side_effect = run
    post = _speech_poster(monkeypatch, music_actor)
    first = asyncio.create_task(post(request_id="song"))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        with pytest.raises(InferenceRequestRejected) as exc:
            await asyncio.wait_for(post(request_id="song"), 3)
        assert exc.value.status_code == 409
        assert exc.value.detail == "Duplicate request id: song"
        assert await music_actor.abort_request("song", block_duration=0) == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 3)
        pipeline.run.assert_called_once()
        assert pipeline.run.call_args.args[0].cancelled.is_set()
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_non_streaming_disconnect_before_actor_admission_with_reused_request_id(
    official, music_actor, monkeypatch
):
    _, pipeline, *_ = official
    started = threading.Event()
    release_song = threading.Event()
    delayed = threading.Event()
    release_rpc = asyncio.Event()
    samples = _stereo(32)

    def run(song):
        started.set()
        assert release_song.wait(5)
        song.append(0, samples)
        song.status = "complete"

    pipeline.run.side_effect = run
    calls = []

    async def dispatch(**kwargs):
        if started.is_set():
            delayed.set()
            await release_rpc.wait()
        return await music_actor.speech(**kwargs)

    async def speech(**kwargs):
        # An RPC already sent can reach the actor after its HTTP caller exits.
        task = asyncio.create_task(dispatch(**kwargs))
        calls.append(task)
        return await asyncio.shield(task)

    abort = AsyncMock(wraps=music_actor.abort_request)
    ref = SimpleNamespace(speech=speech, abort_request=abort)
    post = _speech_poster(monkeypatch, ref)
    first = asyncio.create_task(post(request_id="song"))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        response = await asyncio.wait_for(post(delayed, request_id="song"), 4)
        assert response.status_code == 499
        abort.assert_awaited_once()
        assert abort.await_args.args[0] != "song"
        assert not pipeline.run.call_args.args[0].cancelled.is_set()
        release_song.set()
        response = await asyncio.wait_for(first, 4)
        assert response.status_code == 200
        assert response.body == (samples * 32768).astype("<i2").tobytes()

        # Let the delayed call arrive after the first ID is no longer active.
        release_rpc.set()
        with pytest.raises(RequestIdConflictError):
            await asyncio.wait_for(calls[1], 4)
        pipeline.run.assert_called_once()
    finally:
        release_song.set()
        release_rpc.set()
        await asyncio.gather(first, *calls, return_exceptions=True)
        for call in abort.await_args_list:
            await music_actor.abort_request(*call.args, block_duration=0)


@pytest.mark.asyncio
async def test_shutdown_during_staged_worker_switch(official):
    model, pipeline, *_ = official
    started = threading.Event()
    switched = threading.Event()

    def switch_workers(song):
        started.set()
        assert song.cancelled.wait(5)
        assert song.directory.is_dir()
        switched.set()
        song.status = "paused"

    def close():
        assert switched.is_set()

    pipeline.run.side_effect = switch_workers
    pipeline.close.side_effect = close
    request = asyncio.create_task(model.speech("", instruct="jazz"))
    assert await asyncio.to_thread(started.wait, 3)
    queued = asyncio.create_task(model.speech("", instruct="rock"))
    await asyncio.to_thread(model.stop)
    with pytest.raises(RuntimeError, match="paused"):
        await request
    with pytest.raises(RuntimeError, match="not loaded"):
        await queued
    pipeline.close.assert_called_once()
    pipeline.run.assert_called_once()
