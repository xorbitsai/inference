# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.

# CI: linux

import importlib.util
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from xinference.api.tests.test_realtime_api import serve_gateway
from xinference.client.restful.async_restful_client import AsyncRESTfulDuplexModelHandle
from xinference.model.llm.omni.sglang import SGLangMiniCPMO
from xinference.model.llm.tests.test_full_duplex import _model, _result
from xinference.model.llm.tests.test_omni_duplex import _Handle, _sglang, _vllm

spec = importlib.util.spec_from_file_location(
    "full_duplex_probe", Path(__file__).parents[1] / "full_duplex_probe.py"
)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.fixture
def args(tmp_path, monkeypatch):
    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(32000))

    async def get_model(client, uid):
        return AsyncRESTfulDuplexModelHandle(uid, client.base_url, auth_headers={})

    monkeypatch.setattr(probe.AsyncClient, "get_model", get_model)
    return SimpleNamespace(
        endpoint="http://127.0.0.1:9997",
        model="fake",
        wav=str(wav),
        image=None,
        frames=None,
        seconds=1,
        concurrency=1,
        observe=True,
        clock=False,
        delegate_clock=False,
        report=tmp_path / "results.json",
        prompt="unused",
    )


def test_compare_latency_distribution(args):
    sessions = [
        {"first_audio": 0.5, "unit": 1, "latencies": [0.4, 1.1]},
        {"first_audio": 0.9, "unit": 1, "latencies": [1.0, 0.6]},
    ]
    args.seconds = 2
    report = probe.summarize(args, sessions)
    assert report["concurrency"] == 2
    assert report["first_audio_ms"] == {"p50": 500, "p95": 900}
    assert report["unit_receipt_ms"] == {"p50": 600, "p95": 1100}
    assert report["late_percent"] == 25
    assert report["late_receipts"] == 1


@pytest.mark.asyncio
async def test_probe_via_realtime_gateway(monkeypatch, args):
    native = _Handle()
    model, _ = _vllm(monkeypatch, native)

    async def reply(pcm, **kwargs):
        assert pcm == bytes(32000)
        native.publish("response.output_audio.delta", delta="AAAA")
        native.publish("input_audio_buffer.unit_done", audio_end_us=1_000_000)

    native.append_audio = reply
    async with serve_gateway(backend_model=model) as service:
        args.endpoint = service.url.split("/v1/")[0].replace("ws:", "http:")
        report = await probe.run(args)
    assert report == json.loads(args.report.read_text())
    assert report["receipts"] == 1
    assert len(report["wav_sha256"]) == 64


@pytest.mark.asyncio
async def test_clock_sends_silence_before_first_text(args):
    args.observe, args.clock, args.report, args.wav = False, True, None, None
    model = _model()
    engine = model.engine
    engine.open_session.return_value.thinker.system_tools = [{"function": probe.CLOCK}]
    blocks, roles = [], []

    def insert(session, role, text, **kwargs):
        if role == "user":
            assert blocks == [bytes(model.unit_ms * 32)] * (2000 // model.unit_ms)
        roles.append(role)

    def step(session, block, eos):
        blocks.append(block)
        if roles == ["user"] and len(blocks) == 2000 // model.unit_ms + 1:
            return _result(calls=[SimpleNamespace(name="get_time", arguments={})])
        return _result("done" if "tool" in roles else "")

    engine.queue_text_insert.side_effect = insert
    engine.step_pcm16_frame.side_effect = step
    async with serve_gateway(backend_model=model) as service:
        args.endpoint = service.url.split("/v1/")[0].replace("ws:", "http:")
        await probe.run(args)
    assert roles == ["user", "tool"]


@pytest.mark.asyncio
async def test_voice_delegate_via_realtime_gateway(monkeypatch, args):
    args.report = None
    args.observe = False
    args.delegate_clock = True
    model, native = _sglang(monkeypatch, SGLangMiniCPMO, delegate=True)

    async def ask(*args):
        native.publish(
            "response.function_call_arguments.done",
            name="delegate",
            call_id="lookup",
            arguments='{"task":"查询 UTC 时间"}',
        )

    async def answer(key, value):
        assert key == "lookup" and value.endswith(" UTC.")
        native.publish("response.output_audio_transcript.delta", delta=value)

    native.append = ask
    native.answer_call.side_effect = answer
    async with serve_gateway(backend_model=model) as service:
        args.endpoint = service.url.split("/v1/")[0].replace("ws:", "http:")
        await probe.run(args)
    native.answer_call.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_comparison_reuses_gpu_pair_and_cleans_up(monkeypatch, args, fail):
    from unittest.mock import AsyncMock

    launches = []
    active = set()
    measured = []

    async def launch(**kwargs):
        assert not active
        launches.append(kwargs)
        active.add(kwargs["model_uid"])
        return kwargs["model_uid"]

    async def measure(trial):
        assert trial.model in active
        assert trial.wav == args.wav and trial.report is None
        measured.append(trial.concurrency)
        if fail and len(launches) == 1 and trial.concurrency == 4:
            raise RuntimeError("native session refused")
        return {"concurrency": trial.concurrency}

    client = AsyncMock()
    client.launch_model.side_effect = launch
    client.terminate_model.side_effect = active.remove
    monkeypatch.setattr(probe, "AsyncClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(probe, "run", measure)
    args.compare_gpus = [2, 7]
    args.worker_ip = "test-worker"
    args.levels = [1, 4]
    args.sglang_thinker_kv_mib = 3072
    args.vllm_stage_overrides = {"0": {"max_model_len": 8192}}
    if fail:
        with pytest.raises(RuntimeError, match="Incomplete comparison"):
            await probe.compare_engines(args)
    else:
        await probe.compare_engines(args)
    assert not active
    client.close.assert_awaited_once()
    assert [cfg["model_engine"] for cfg in launches] == ["vLLM-Omni", "SGLang-Omni"]
    assert launches[0]["model_uid"] != launches[1]["model_uid"]
    assert measured == [1, 1, 4] * 2
    for cfg in launches:
        assert cfg["gpu_idx"] == [2, 7] and cfg["max_sessions"] == 4
        assert cfg["n_gpu"] == 2 and cfg["worker_ip"] == "test-worker"
        assert cfg["model_format"] == "pytorch" and cfg["quantization"] == "none"
    records = json.loads(args.report.read_text())
    assert len(records) == 4
    assert ("error" in records[1]) == fail
    assert "stage_kv_cache_bytes" not in launches[0]
    assert launches[0]["stage_overrides"] == args.vllm_stage_overrides
    assert "stage_overrides" not in launches[1]
    assert launches[1]["stage_kv_cache_bytes"] == {"thinker": 3 << 30}
    assert launches[1]["speech"]["dtype"] == "float16"
    assert launches[1]["sampling"]["force_listen_count"] == 0
    assert records[-1]["engine"] == "SGLang-Omni" and records[-1]["concurrency"] == 4
    assert records[-1]["options"]["stage_kv_cache_bytes"] == {"thinker": 3 << 30}
