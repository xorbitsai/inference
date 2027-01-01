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
import json
import re
import sys
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from ....client.restful.restful_client import _duplex_start
from ....core.model import ModelActor
from ....core.realtime.protocol import RealtimeError, RealtimeLimits
from ....core.realtime.runtime import RealtimeRuntime
from ....core.supervisor import ReplicaInfo, SupervisorActor
from ...utils import ModelArtifactSource, get_engine_params_by_name_with_virtual_env
from ..core import create_llm_model_instance
from ..duplex import TASK
from ..llm_family import check_engine_by_spec_parameters_with_virtual_env, match_llm
from ..omni.core import OmniModel
from ..omni.sglang import SGLangAmphionLive, SGLangMiniCPMO, SGLangMiniCPMO55
from ..omni.vllm import VLLMMiniCPMO, VLLMMiniCPMO55
from .test_full_duplex import _connection, _image


def _gpu_model(cls, model_format="pytorch", **options):
    family = match_llm(
        cls.family_name or "AmphionLive-1.0",
        model_format=model_format,
    )
    return cls("live-0", family, "/unused", options)


def test_omni_engine_discovery(monkeypatch):
    monkeypatch.setattr(OmniModel, "_supported_runtime", staticmethod(lambda: True))
    for name, size, engines in [
        (
            "MiniCPM-o-4.5",
            9,
            {"vLLM-Omni": VLLMMiniCPMO, "SGLang-Omni": SGLangMiniCPMO},
        ),
        (
            "MiniCPM-o-5.5",
            35,
            {"vLLM-Omni": VLLMMiniCPMO55, "SGLang-Omni": SGLangMiniCPMO55},
        ),
        ("AmphionLive-1.0", "1_7", {"SGLang-Omni": SGLangAmphionLive}),
        ("AmphionLive-1.0", 4, {"SGLang-Omni": SGLangAmphionLive}),
        ("AmphionLive-1.0", 9, {"SGLang-Omni": SGLangAmphionLive}),
        ("Qwen3-Omni-Instruct", 30, {}),
    ]:
        result = get_engine_params_by_name_with_virtual_env("LLM", name, True)
        for engine in ("vLLM-Omni", "SGLang-Omni"):
            params = result.get(engine)
            if engine in engines:
                formats = {"pytorch"}
                if name == "MiniCPM-o-5.5":
                    formats.update({"gptq", "awq"})
                if engines[engine] is SGLangMiniCPMO:
                    formats.add("gptq")
                assert {p["model_format"] for p in params} == formats
                assert any(p["model_size_in_billions"] == size for p in params)
                assert (
                    check_engine_by_spec_parameters_with_virtual_env(
                        engine, name, "pytorch", size, "none"
                    )
                    is engines[engine]
                )
            else:
                assert not isinstance(params, list)
        if name == "MiniCPM-o-5.5":
            assert not isinstance(result.get("Transformers"), list)
        for regular in ("vLLM", "SGLang"):
            if engines:
                assert not isinstance(result.get(regular), list)
    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "SGLang-Omni", "MiniCPM-o-4.5", "gptq", 9, "Int4"
        )
        is SGLangMiniCPMO
    )
    for engine, quant in (
        ("vLLM-Omni", "Int4"),
        ("Transformers", "Int4"),
        ("SGLang-Omni", "Int8"),
    ):
        with pytest.raises(ValueError):
            check_engine_by_spec_parameters_with_virtual_env(
                engine, "MiniCPM-o-4.5", "gptq", 9, quant
            )
    with pytest.raises(ValueError, match="serving bundle"):
        create_llm_model_instance(
            "live-0",
            "AmphionLive-1.0",
            "SGLang-Omni",
            "pytorch",
            9,
            "none",
            enable_virtual_env=True,
        )
    for invalid in (0, 17, True, 1.5):
        with pytest.raises(ValueError, match="max_sessions"):
            _gpu_model(VLLMMiniCPMO, max_sessions=invalid)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fmt,suffix", [("pytorch", "int4"), ("awq", "AWQ"), ("gptq", "GPTQ")]
)
@pytest.mark.parametrize(
    "engine,cls", [("vLLM-Omni", VLLMMiniCPMO55), ("SGLang-Omni", SGLangMiniCPMO55)]
)
async def test_minicpmo55_int4(monkeypatch, tmp_path, fmt, suffix, engine, cls):
    monkeypatch.setattr(OmniModel, "_supported_runtime", staticmethod(lambda: True))
    name = cls.family_name
    assert (
        check_engine_by_spec_parameters_with_virtual_env(engine, name, fmt, 35, "Int4")
        is cls
    )
    for hub in ("huggingface", "modelscope"):
        family = match_llm(name, fmt, 35, "Int4", download_hub=hub)
        spec = family.model_specs[0]
        assert spec.model_id.endswith(f"MiniCPM-o-5_5-{suffix}")
        assert spec.model_hub == hub
        assert spec.quantization_method == "compressed-tensors"
    config = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"g": {"weights": {"num_bits": 4}}},
            "ignore": ["llm.model.layers.0.mlp.shared_expert.down_proj"],
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = cls("live-0", family, str(tmp_path), {})
    model.set_loop(asyncio.get_running_loop())
    index = tmp_path / "model.safetensors.index.json"
    shard = tmp_path / "model.safetensors"
    shard.touch()
    reference = tmp_path / "assets" / "HT_ref_audio.wav"
    reference.parent.mkdir()
    reference.touch()

    def write_index(module):
        index.write_text(
            json.dumps(
                {
                    "weight_map": {
                        f"llm.model.layers.0.mlp.{module}.down_proj.weight_packed": shard.name
                    }
                }
            )
        )

    write_index("experts.0")

    async def start():
        model.engine = Path(model.model_path)

    monkeypatch.setattr(model, "_start_engine", start)
    monkeypatch.setattr(model, "_stop_engine", AsyncMock())
    await asyncio.to_thread(model.load)
    view = model.engine
    try:
        assert model.model_path == str(tmp_path)
        assert (view / shard.name).samefile(shard)
        assert (view / "assets" / "ref_audio_en.wav").samefile(reference)
        assert not (tmp_path / "assets" / "ref_audio_en.wav").exists()
        assert json.loads((tmp_path / "config.json").read_text()) == config
        (ignore,) = json.loads((view / "config.json").read_text())[
            "quantization_config"
        ]["ignore"]
        assert ignore.startswith("re:")
        for prefix in ("model", "language_model.model"):
            assert not re.match(ignore[3:], f"{prefix}.layers.0.mlp.experts")
            assert re.match(
                ignore[3:], f"{prefix}.layers.0.mlp.shared_expert.down_proj"
            )
    finally:
        await asyncio.to_thread(model.stop)
    assert not view.exists()
    write_index("shared_expert")
    with pytest.raises(ValueError, match="expert-only"):
        await asyncio.to_thread(model.load)


def test_minicpmo55_vllm_resampler(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    source = tmp_path / "snapshot"
    source.mkdir()
    config = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"g": {"weights": {"num_bits": 4}}},
        }
    }
    (source / "config.json").write_text(json.dumps(config))
    old = "resampler.mlp.0.mlp.2.weight"
    new = "resampler.mlp.0.linear_2.weight"
    expert = "llm.model.layers.0.mlp.experts.0.down_proj.weight_packed"
    tensor = torch.arange(6).reshape(2, 3)
    shard = "model-2.safetensors"
    index = "model.safetensors.index.json"
    unused = "vit_merger.layer_norm2.weight"
    names = {
        old: shard,
        expert: "model-1.safetensors",
        "tts.keep": shard,
        unused: shard,
    }
    (source / index).write_text(json.dumps({"weight_map": names}))
    (source / names[expert]).touch()
    safetensors.save_file(
        {old: tensor, "tts.keep": tensor + 1, unused: tensor + 2}, str(source / shard)
    )
    for cls in (SGLangMiniCPMO55, VLLMMiniCPMO55):
        view = tmp_path / cls.__name__
        view.mkdir()
        cls._prepare_checkpoint(source, view)
        mapped = json.loads((view / index).read_text())["weight_map"]
        assert (view / names[expert]).samefile(source / names[expert])
        if cls is SGLangMiniCPMO55:
            assert mapped == names and (view / shard).samefile(source / shard)
            continue
        tensors = safetensors.load_file(str(view / shard))
        assert new in mapped and old not in mapped and unused not in mapped
        assert set(tensors) == {new, "tts.keep"}
        assert torch.equal(tensors[new], tensor)
        assert torch.equal(tensors["tts.keep"], tensor + 1)
        assert old in safetensors.load_file(str(source / shard))


@pytest.mark.parametrize("hub", ["huggingface", "modelscope", "local"])
def test_minicpmo55_legacy_rtn_metadata(tmp_path, monkeypatch, hub):
    from ..cache_manager import LLMCacheManager

    source = tmp_path / "rtn"
    processor = tmp_path / "processor"
    for folder in (source, processor):
        folder.mkdir()
    quant = {
        "quant_method": "compressed-tensors",
        "config_groups": {"g": {"weights": {"num_bits": 4}}},
    }
    config = {"version": "4.6", "vocab_size": 248168, "quantization_config": quant}
    (source / "config.json").write_text(json.dumps(config))
    (source / "tokenizer.json").write_text("legacy")
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "llm.model.layers.0.mlp.experts.0.down_proj.weight_packed": "rtn.safetensors"
                }
            }
        )
    )
    (source / "rtn.safetensors").touch()
    (processor / "config.json").write_text(
        json.dumps(
            {"version": "5.5", "vocab_size": 248168, "duplex_slot_protocol": True}
        )
    )
    (processor / "configuration_minicpmo.py").touch()
    (processor / "fc_protocol.py").touch()
    (processor / "tokenizer.json").write_text("duplex")
    (processor / "other.safetensors").touch()

    downloads = []

    def download(self, model_id, *, revision, allow_patterns):
        downloads.append(model_id)
        assert self.hub == hub
        assert model_id.endswith("MiniCPM-o-5_5-GPTQ")
        assert revision and {"tokenizer.json", "fc_protocol.py"} <= set(allow_patterns)
        assert not any("safetensors" in item for item in allow_patterns)
        return str(processor)

    monkeypatch.setattr(ModelArtifactSource, "snapshot_download", download)
    monkeypatch.setattr(OmniModel, "_supported_runtime", staticmethod(lambda: True))
    monkeypatch.setattr(LLMCacheManager, "cache", lambda self: str(source))
    monkeypatch.setattr(OmniModel, "load", lambda self: None)
    options = dict(
        model_name="MiniCPM-o-5.5",
        model_engine="vLLM-Omni",
        model_format="pytorch",
        model_size_in_billions=35,
        quantization="Int4",
        download_hub=hub if hub != "local" else "huggingface",
        model_path=str(source) if hub == "local" else None,
        enable_virtual_env=True,
    )
    if hub != "local":
        cached = create_llm_model_instance(
            "cache-0", _xinference_cache_only=True, **options
        )
        assert len(downloads) == 1
        metadata = Path(cached.config["processor_path"])
        assert not (metadata / "other.safetensors").exists()
        assert (metadata / "fc_protocol.py").samefile(processor / "fc_protocol.py")
    monkeypatch.setattr(
        ModelArtifactSource,
        "snapshot_download",
        MagicMock(side_effect=AssertionError("unexpected processor download")),
    )
    model = create_llm_model_instance("live-0", **options)
    if hub == "local":
        with pytest.raises(ValueError, match="processor_path"):
            model.load()
        model.config["processor_path"] = str(processor)
    model.load()
    view = Path(model._checkpoint.name)
    normalized = json.loads((view / "config.json").read_text())
    assert normalized["version"] == "5.5" and normalized["duplex_slot_protocol"]
    assert normalized["quantization_config"]["config_groups"] == quant["config_groups"]
    assert (view / "tokenizer.json").read_text() == "duplex"
    assert (view / "fc_protocol.py").samefile(processor / "fc_protocol.py")
    assert (source / "tokenizer.json").read_text() == "legacy"
    assert not (view / "other.safetensors").exists()
    assert not (view / ".xinference-processor").exists()
    assert (view / "rtn.safetensors").samefile(source / "rtn.safetensors")
    model.stop()
    assert not view.exists()


class _Handle:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.close = AsyncMock()
        self.append_audio = AsyncMock()
        self.append_text = AsyncMock()
        self.create_item = AsyncMock()
        self.adapter = SimpleNamespace(
            input_lock=asyncio.Lock(), insert_message=AsyncMock()
        )
        self.answer_call = AsyncMock()
        self.state = "OPEN"
        self.update = AsyncMock()
        self.start = MagicMock()
        self.mark_activity = MagicMock()
        self.output_buffer = MagicMock()
        self.append = AsyncMock()
        self.append_image = AsyncMock()
        self.cancel = AsyncMock()

    def publish(self, kind, **data):
        self.incoming.put_nowait({"type": kind, **data})

    async def events(self):
        while True:
            event = await self.incoming.get()
            yield SimpleNamespace(to_realtime=lambda: event)

    async def outputs(self):
        while True:
            yield SimpleNamespace(
                event=await self.incoming.get(), output_modalities=("audio",)
            )

    async def clear_output_audio(self):
        self.publish("output_audio_buffer.cleared")

    async def clear(self, event_id):
        self.publish("input_audio_buffer.cleared")

    async def end(self, event_id):
        self.publish("sglang.input_audio.drained")


def _vllm(monkeypatch, *handles, cls=VLLMMiniCPMO):
    preset = MagicMock()
    preset.return_value.to_session_payload.return_value = {"model": "mini"}
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.clients.minicpmo_4_5",
        SimpleNamespace(create_duplex_session_config=preset),
    )
    model = _gpu_model(cls, max_sessions=len(handles))
    model.engine = SimpleNamespace(
        open_session=AsyncMock(side_effect=handles), model="mini"
    )
    return model, preset


def _sglang(monkeypatch, cls, *, delegate=False, **options):
    handle = _Handle()
    for suffix, attrs in [
        ("control", {"ControlEvent": str}),
        (
            "projection",
            {"project_control": None, "project_output": lambda event, **kwargs: event},
        ),
        ("runtime", {"SessionRuntime": lambda *args: handle}),
    ]:
        monkeypatch.setitem(
            sys.modules,
            f"sglang_omni.serve.realtime.{suffix}",
            SimpleNamespace(**attrs),
        )
    model = _gpu_model(cls, **options)
    if delegate:
        monkeypatch.setattr(model, "_has_delegate_tokens", lambda: True)
        model._bind_tools(("delegate",))
    model.engine = SimpleNamespace(fatal_error=None)
    model.deployment = SimpleNamespace(
        capabilities=None, adapter_factory=None, limits=None
    )
    return model, handle


async def _receive(ws):
    msg = await ws.receive_json(timeout=3)
    assert msg["event"] == "output", msg
    return msg["data"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [VLLMMiniCPMO55, SGLangMiniCPMO55])
async def test_minicpmo55_session_tools(monkeypatch, cls):
    tool = {
        "name": "lookup",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    }
    if cls is VLLMMiniCPMO55:
        handle = _Handle()
        model, preset = _vllm(monkeypatch, handle, cls=cls)
    else:
        model, handle = _sglang(monkeypatch, cls, sampling={"duplex_protocol": "fc"})
        model.deployment.capabilities = SimpleNamespace(accepts_client_tools=False)
        with pytest.raises(ValueError, match="FC support"):
            model._bind_tools(("delegate",))
        model.deployment.capabilities = SimpleNamespace(
            accepts_client_tools=True, supports_text_injection=True
        )
        model._bind_tools(("delegate",))
        caps = model.get_realtime_capabilities()["tasks"][TASK]
        assert not caps["instructions"] and "text" not in caps["input"]
        for command, code in (
            ({"event": "input.text", "text": "hello"}, "unsupported_modality"),
            ({"event": "session.update", "instructions": "x"}, "unsupported_control"),
        ):
            async with _connection(model) as (_, ws):
                await ws.send_json(command)
                assert (await ws.receive_json(timeout=3))["code"] == code
        handle.create_item.assert_not_awaited()
    runtime = SimpleNamespace(limits=RealtimeLimits())
    for invalid in (None, [tool, tool], [{**tool, "parameters": {"type": "array"}}]):
        with pytest.raises(RealtimeError, match="tool"):
            model.create_realtime_session(
                _duplex_start({"session_tools": invalid}), runtime
            )
    async with _connection(model, session_tools=[tool]) as (_, ws):
        expected = [{"type": "function", **tool}]
        if cls is VLLMMiniCPMO55:
            assert preset.call_args.kwargs["extra_body"]["realtime_tools"] == expected
        else:
            patch = handle.update.call_args.args[0]
            assert patch["tools"] == expected
            prompt = patch["sglang"]["post_audio_instructions"]
            assert prompt.startswith("You are provided with function signatures within")
            definitions = prompt.split("\n<tools>\n")[1].split("\n</tools>\n")[0]
            assert json.loads(definitions) == [{"type": "function", "function": tool}]
            assert "Tool usage guidelines:" in prompt
            assert "contains <, & or newline characters" in prompt
            assert "<![CDATA[...multi-line value...]]>" in prompt
        # An unconfigured voice chat on the same model must not inherit tools.
        other = model.create_realtime_session(_duplex_start({}), runtime)
        assert not other.capabilities["tools"]
        assert "text" not in other.capabilities["input"]
        await ws.send_bytes(bytes(32000))
        arguments = {"q": "a < b & c\n第二行"}
        call = {"name": "lookup", "arguments": json.dumps(arguments), "call_id": "c1"}
        if cls is VLLMMiniCPMO55:
            handle.publish(
                "response.function_call_arguments.done",
                call_id="c1",
                arguments=call["arguments"],
            )
            handle.publish(
                "response.output_item.done",
                item={"type": "function_call", "status": "completed", **call},
            )
        else:
            handle.publish("response.function_call_arguments.done", **call)
        assert (await _receive(ws))["tool_calls"] == [{**call, "arguments": arguments}]
        handle.publish("response.output_audio.delta", delta="AAAA")
        assert (await _receive(ws))["audio"] == "AAAA"
        for _ in range(2):
            await ws.send_json(
                {"event": "tool.result", "call_id": "c1", "result": "ok"}
            )
        assert (await _receive(ws))["type"] == "tool.rejected"
        if cls is VLLMMiniCPMO55:
            handle.create_item.assert_awaited_once()
            item = handle.create_item.await_args.args[0]
            assert item["id"] and item["id"] != item["call_id"]
            assert item["type"] == "function_call_output"
            assert item["call_id"] == "c1" and item["output"] == "ok"
        else:
            handle.answer_call.assert_awaited_once_with("c1", "ok")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        {"event": "input.text", "text": "old"},
        {"event": "session.update", "instructions": "old"},
    ],
)
async def test_minicpmo55_interrupt_pending_injection(monkeypatch, command):
    model, handle = _sglang(monkeypatch, SGLangMiniCPMO55)
    model.deployment.capabilities = SimpleNamespace(supports_text_injection=True)
    model._bind_tools(())
    queued, cancelled = asyncio.Event(), asyncio.Event()

    async def create_item(role, text, *, wait=True):
        # Audio ahead of this item has not drained. Only cancel can unblock it.
        queued.set()
        if wait:
            await cancelled.wait()

    handle.create_item.side_effect = create_item
    handle.cancel.side_effect = cancelled.set
    async with _connection(model, limits=RealtimeLimits(queue_timeout=0.5)) as (_, ws):
        handle.publish("response.created", response={"id": "old"})
        await ws.send_bytes(bytes(32000))
        await ws.send_json(command)
        await asyncio.wait_for(queued.wait(), 3)
        handle.append.assert_awaited_once()
        await ws.send_json({"event": "response.interrupt"})
        assert await _receive(ws) == {"type": "response.interrupted", "epoch": 1}
        assert cancelled.is_set()
        handle.publish("response.output_text.delta", response_id="old", delta="stale")
        handle.publish("response.output_text.delta", response_id="new", delta="fresh")
        fresh = await _receive(ws)
        assert fresh["text"] == "fresh" and fresh["epoch"] == 1
        await ws.send_bytes(bytes(32000))
        await ws.send_json({"event": "input.text", "text": "new"})
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json(timeout=3))["reason"] == "completed"
        handle.create_item.assert_awaited_with("user", "new", wait=False)


@pytest.mark.asyncio
async def test_minicpmo55_sglang_chat_injection(monkeypatch):
    model, handle = _sglang(monkeypatch, SGLangMiniCPMO55)
    model.deployment.capabilities = SimpleNamespace(supports_text_injection=True)
    model._bind_tools(("delegate",))
    with pytest.raises(RealtimeError, match="tools are unavailable"):
        model.create_realtime_session(
            _duplex_start({"session_tools": []}),
            SimpleNamespace(limits=RealtimeLimits()),
        )
    async with _connection(model) as (_, ws):
        await ws.send_json({"event": "input.text", "text": "hello"})
        await ws.send_json({"event": "session.update", "instructions": "speak English"})
        await ws.send_bytes(bytes(32000))
        async with asyncio.timeout(3):
            while not handle.append.await_count:
                await asyncio.sleep(0.005)
        assert [call.args for call in handle.create_item.await_args_list] == [
            ("user", "hello"),
            ("system", "speak English"),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", ["before", "during", "after"])
async def test_live_vllm_overlap_and_final_receipt(monkeypatch, receipt):
    handle = _Handle()
    model, preset = _vllm(monkeypatch, handle)
    caps = model.get_realtime_capabilities()["tasks"][TASK]
    assert not caps["tools"] and caps["tool_names"] == []
    async with _connection(model, instructions="watch") as (_, ws):
        opts = preset.call_args.kwargs
        assert opts["extra_body"] == {"unit_receipts": True}
        assert opts["instructions"] == "watch"
        frame = _image("red")
        await ws.send_json({"event": "input.video", "data": frame})
        await ws.send_bytes(bytes(32000))
        handle.publish("response.created", response={"id": "first"})
        handle.publish("response.output_audio.delta", response_id="first", delta="AAAA")
        assert (await _receive(ws))["audio"] == "AAAA"
        await ws.send_json({"event": "input.text", "text": "change"})
        await ws.send_bytes(bytes(32000))
        async with asyncio.timeout(3):
            while handle.append_audio.await_count != 2:
                await asyncio.sleep(0.005)
        assert handle.append_audio.await_args_list[0].kwargs["video_frames"] == [frame]
        handle.append_text.assert_awaited_once_with("change")
        await ws.send_json({"event": "response.interrupt"})
        assert await _receive(ws) == {"type": "response.interrupted", "epoch": 1}
        handle.publish(
            "response.output_audio.delta", response_id="first", delta="stale"
        )
        handle.publish("response.done", response={"id": "first", "status": "cancelled"})
        await ws.send_bytes(bytes(40))
        await ws.send_json({"event": "input.end"})
        async with asyncio.timeout(3):
            while handle.append_audio.await_count != 3:
                await asyncio.sleep(0.005)

        async def publish_receipt():
            handle.publish(
                "input_audio_buffer.unit_done", audio_end_us=3000000, decision="speak"
            )
            assert (await _receive(ws))["unit_done"]

        if receipt == "before":
            await publish_receipt()
        handle.publish("response.created", response={"id": "second"})
        handle.publish(
            "response.output_audio_transcript.delta",
            response_id="second",
            delta="fresh",
        )
        assert (await _receive(ws))["text"] == "fresh"
        if receipt == "during":
            await publish_receipt()
        handle.publish(
            "response.done", response={"id": "second", "status": "completed"}
        )
        assert (await _receive(ws))["end_of_turn"]
        if receipt == "after":
            await publish_receipt()
        assert (await ws.receive_json(timeout=3))["reason"] == "completed"
    handle.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_resident_sessions_share_engine_but_not_turns(monkeypatch):
    a, b = _Handle(), _Handle()
    model, _ = _vllm(monkeypatch, a, b)
    async with _connection(model) as (runtime, one):
        ticket = runtime.issue_ticket("other", TASK, reserve=True)
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                ticket["endpoint"],
                headers={"Authorization": "Bearer " + ticket["ticket"]},
            ) as two:
                await two.send_json(_duplex_start({}))
                assert (await two.receive_json(timeout=3))["event"] == "session.started"
                with pytest.raises(RealtimeError, match="capacity"):
                    runtime.issue_ticket("overflow", TASK, reserve=True)
                b.publish("response.output_audio.delta", delta="two")
                a.publish("response.output_audio.delta", delta="one")
                assert (await _receive(one))["audio"] == "one"
                assert (await _receive(two))["audio"] == "two"
                await one.send_json({"event": "session.cancel"})
                assert (await one.receive_json(timeout=3))["reason"] == "cancelled"
                b.publish("error", error={"message": "sensitive upstream failure"})
                failure = await two.receive_json(timeout=3)
                assert failure["code"] == "inference_failed"
                assert "sensitive" not in str(failure)
    a.close.assert_awaited_once()
    b.close.assert_awaited_once()


@pytest.mark.parametrize("model_format", ["pytorch", "gptq"])
def test_delegate_requires_checkpoint_span_tokens(monkeypatch, tmp_path, model_format):
    tokenizers = pytest.importorskip("tokenizers")
    tokens = ("<delegate>", "</delegate>", "<backend>", "</backend>")
    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.models.minicpm_o.special_tokens",
        SimpleNamespace(DELEGATE_SPECIAL_TOKENS=tokens),
    )
    model = _gpu_model(SGLangMiniCPMO, model_format=model_format)
    model.model_path = str(tmp_path)
    assert not model.tools
    model._bind_tools(("delegate",))
    assert not model.tools
    for count in (0, 3, 4):
        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"unknown": 0}))
        tokenizer.add_special_tokens(list(tokens[:count]))
        tokenizer.save(str(tmp_path / "tokenizer.json"))
        model._bind_tools(("delegate",))
        caps = model.get_realtime_capabilities()["tasks"][TASK]
        assert caps["tools"] is (count == 4)
        assert caps["tool_names"] == (["delegate"] if count == 4 else [])
    model._bind_tools(())
    assert not model.tools


@pytest.mark.asyncio
async def test_sglang_vision_tool_routing_and_cancel(monkeypatch):
    model, handle = _sglang(monkeypatch, SGLangMiniCPMO, delegate=True)
    caps = model.get_realtime_capabilities()["tasks"][TASK]
    assert caps["input"] == ["audio", "image", "video"]
    assert not caps["instructions"]
    assert caps["tools"] and caps["tool_names"] == ["delegate"]
    async with _connection(model) as (_, ws):
        await ws.send_json({"event": "input.image", "data": _image("red")})
        await ws.send_bytes(bytes(32000))
        handle.publish(
            "response.function_call_arguments.done",
            name="delegate",
            arguments='{"task":"check"}',
            call_id="c1",
        )
        call = (await _receive(ws))["tool_calls"][0]
        assert call["arguments"] == {"task": "check"}
        # A pending delegate must not stall either direction.
        await ws.send_bytes(bytes(32000))
        async with asyncio.timeout(3):
            while handle.append.await_count < 2:
                await asyncio.sleep(0.005)
        handle.publish("response.output_audio.delta", delta="AAAA")
        assert (await _receive(ws))["audio"] == "AAAA"
        handle.answer_call.assert_not_awaited()
        for _ in range(2):
            await ws.send_json(
                {"event": "tool.result", "call_id": call["call_id"], "result": "done"}
            )
        assert (await _receive(ws))["type"] == "tool.rejected"
        handle.answer_call.assert_awaited_once_with("c1", "done")
        handle.append_image.assert_awaited_once()
        handle.append.assert_awaited_with(bytes(32000), 1, None, "audio-1")
        handle.publish(
            "response.function_call_arguments.done",
            name="delegate",
            arguments='{"task":"second"}',
            call_id="c2",
        )
        assert (await _receive(ws))["tool_calls"][0]["call_id"] == "c2"
        await ws.send_json({"event": "response.interrupt"})
        assert (await _receive(ws))["epoch"] == 1
        await ws.send_json({"event": "tool.result", "call_id": "c2", "result": "late"})
        assert (await _receive(ws))["type"] == "tool.rejected"
        handle.answer_call.assert_awaited_once()
        handle.cancel.assert_awaited_once()
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json(timeout=3))["reason"] == "completed"
    handle.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,arguments",
    [
        (None, "{}"),
        ("custom", "{}"),
        ("delegate", "{"),
        ("delegate", "[]"),
        ("delegate", '{"task":" "}'),
    ],
)
async def test_minicpm_rejects_invalid_native_calls(monkeypatch, name, arguments):
    model, handle = _sglang(monkeypatch, SGLangMiniCPMO, delegate=True)
    model._bind_tools(("custom", "delegate"))
    assert model.tool_names == ("delegate",)
    async with _connection(model) as (_, ws):
        handle.publish(
            "response.function_call_arguments.done",
            name=name,
            arguments=arguments,
            call_id="invalid",
        )
        assert (await ws.receive_json(timeout=3))["code"] == "unexpected_tool_call"
    model._bind_tools(("custom",))
    caps = model.get_realtime_capabilities()["tasks"][TASK]
    assert not caps["tools"] and caps["tool_names"] == []


@pytest.mark.asyncio
async def test_vllm_interrupt_during_text_submission(monkeypatch):
    handle = _Handle()
    model, _ = _vllm(monkeypatch, handle)
    blocked, resume = asyncio.Event(), asyncio.Event()

    async def append_text(text):
        blocked.set()
        await resume.wait()

    handle.append_text.side_effect = append_text
    runtime = RealtimeRuntime(model, "live", "live-0")
    session = model.create_realtime_session(_duplex_start({}), runtime)
    await session.start()
    try:
        async with asyncio.timeout(3):
            insert = asyncio.create_task(
                session.receive_event({"event": "input.text", "text": "cancel"})
            )
            await blocked.wait()
            interrupt = asyncio.create_task(session.interrupt())
            while not session.epoch:
                await asyncio.sleep(0)
            resume.set()
            await asyncio.gather(insert, interrupt)
            await session.finish_input()
        handle.append_audio.assert_not_awaited()
    finally:
        await session.close("completed")
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [SGLangMiniCPMO, SGLangAmphionLive])
async def test_sglang_aligned_tool_result_before_end(monkeypatch, tmp_path, cls):
    delegate = cls is SGLangMiniCPMO
    model, handle = _sglang(monkeypatch, cls, delegate=delegate)
    if not delegate:
        model.config["mode"] = "delegation"
        await _start_amphion_pipeline(monkeypatch, tmp_path, model)
    unit = bytes(model.unit_ms * 32)

    async def append(block, index, *args):
        if index == 0:
            handle.publish("sglang.unit.done", unit_id="unit_0")
        else:
            handle.answer_call.assert_awaited_once_with("c1", "done")
            handle.publish("response.output_audio_transcript.delta", delta="follow-up")

    handle.append.side_effect = append
    async with _connection(model) as (_, ws):
        await ws.send_bytes(unit)
        assert (await _receive(ws))["unit_done"]
        handle.publish(
            "response.function_call_arguments.done",
            name=model.tool_names[0],
            arguments='{"task":"check"}' if delegate else "{}",
            call_id="c1",
        )
        assert (await _receive(ws))["tool_calls"][0]["call_id"] == "c1"
        await ws.send_json({"event": "tool.result", "call_id": "c1", "result": "done"})
        await ws.send_json({"event": "input.end"})
        assert (await _receive(ws))["text"] == "follow-up"
        assert (await ws.receive_json(timeout=3))["reason"] == "completed"
    assert handle.append.await_count == 2
    handle.append.assert_awaited_with(unit, 1, None, "audio-1")
    handle.adapter.insert_message.assert_not_awaited()
    if not delegate:
        await asyncio.to_thread(model.stop)


@pytest.mark.asyncio
async def test_sglang_interrupt_wakes_pending_text_and_acks_before_fresh_output(
    monkeypatch,
):
    model, handle = _sglang(monkeypatch, SGLangAmphionLive)
    model.interrupt = True
    runtime = RealtimeRuntime(model, "live", "live-0")
    session = model.create_realtime_session(_duplex_start({}), runtime)

    async def clear(event_id):
        handle.publish("input_audio_buffer.cleared")
        handle.publish("response.output_audio_transcript.delta", delta="fresh")

    handle.clear = clear
    await session.start()
    try:
        async with asyncio.timeout(3):
            await session.receive_input(bytes(2560))
            insert = asyncio.create_task(
                session.receive_event({"event": "input.text", "text": "old"})
            )
            await asyncio.sleep(0)
            assert not insert.done()
            await session.interrupt()
            await insert
            handle.adapter.insert_message.assert_not_awaited()
            outputs = session.iter_outputs()
            assert await anext(outputs) == {"type": "response.interrupted", "epoch": 1}
            assert (await anext(outputs))["text"] == "fresh"
    finally:
        await session.close("completed")
        await runtime.stop()


@pytest.mark.asyncio
async def test_sglang_missing_receipt_rejects_only_text(monkeypatch):
    model, handle = _sglang(monkeypatch, SGLangAmphionLive)
    limits = RealtimeLimits(send_timeout=0.1, input_queue_size=1)
    async with _connection(model, limits=limits) as (_, ws):
        await ws.send_bytes(bytes(2560))
        await ws.send_json({"event": "input.text", "text": "skip"})
        await ws.send_bytes(bytes(2560))
        await ws.send_bytes(bytes(2560))
        rejected = await _receive(ws)
        assert rejected["type"] == "input.rejected"
        assert rejected["reason"] == "audio_timeout"
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json(timeout=3))["reason"] == "completed"
        assert handle.append.await_count == 3
        handle.adapter.insert_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_sglang_ordered_text_and_unsupported_controls(monkeypatch):
    model, handle = _sglang(monkeypatch, SGLangAmphionLive)
    limits = RealtimeLimits(queue_timeout=0.05)
    async with _connection(model, limits=limits) as (_, ws):
        await ws.send_bytes(bytes(2560))
        await ws.send_json({"event": "input.text", "text": "next"})
        async with asyncio.timeout(3):
            while not handle.append.await_count:
                await asyncio.sleep(0.005)
        # A receipt can legitimately take longer than queue admission.
        await asyncio.sleep(2 * limits.queue_timeout)
        handle.adapter.insert_message.assert_not_awaited()
        handle.publish("sglang.unit.done", unit_id="unit_0")
        assert (await _receive(ws))["unit_done"]
        await ws.send_json({"event": "input.end"})
        assert (await ws.receive_json(timeout=3))["reason"] == "completed"
        assert handle.append.await_count == 2
        handle.adapter.insert_message.assert_awaited_once_with(
            {"role": "user", "text": "next", "spoken": None}
        )
    for command in (
        {"event": "response.interrupt"},
        {"event": "session.update", "instructions": "x"},
    ):
        async with _connection(model) as (_, ws):
            await ws.send_json(command)
            assert (await ws.receive_json(timeout=3))["code"] == "unsupported_control"
    handle.cancel.assert_not_awaited()


@pytest.mark.asyncio
async def test_engine_admission_and_cleanup(monkeypatch):
    model, handle = _sglang(monkeypatch, SGLangMiniCPMO)
    handle.state = "CLOSING"
    runtime = RealtimeRuntime(model, "live", "live-0")
    await runtime.start("127.0.0.1")
    try:
        ticket = runtime.issue_ticket("test", TASK)
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(
                ticket["endpoint"],
                headers={"Authorization": "Bearer " + ticket["ticket"]},
            ) as ws:
                await ws.send_json(_duplex_start({}))
                assert (await ws.receive_json(timeout=3))["code"] == "inference_failed"
    finally:
        await runtime.stop()
    handle.close.assert_awaited_once()
    model.engine.fatal_error = RuntimeError()
    with pytest.raises(RealtimeError, match="pipeline"):
        model.create_realtime_session(_duplex_start({}), runtime)


def test_minicpmo_native_stage_placement(monkeypatch):
    def stages():
        return [
            SimpleNamespace(
                name=name, gpu=0, process=name, comm=None, engine=SimpleNamespace()
            )
            for name in ("perception", "thinker", "talker", "speech")
        ]

    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.models.minicpm_o.native_config",
        SimpleNamespace(MiniCPMODuplexPipelineConfig=SimpleNamespace, stages=stages),
    )
    monkeypatch.setitem(
        sys.modules, "sglang_omni.config", SimpleNamespace(CommConfig=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2)),
    )
    default = _gpu_model(SGLangMiniCPMO)._pipeline()
    agent = _gpu_model(
        SGLangMiniCPMO55, sampling={"duplex_protocol": "fc"}, max_sessions=4
    )
    agent.model_family.accelerators = ["6", "7"]
    config55 = agent._pipeline()
    perception, thinker, talker, speech = config55.stages
    assert [perception.gpu, thinker.gpu, talker.gpu, speech.gpu] == [0, [0, 1], 1, 0]
    assert thinker.tp_size == thinker.engine.ep_size == 2
    assert thinker.gpu_memory_fraction == 0.70
    int4 = _gpu_model(SGLangMiniCPMO55, model_format="gptq")
    int4.model_family.accelerators = ["6", "7"]
    assert int4._pipeline().stages[1].gpu_memory_fraction == 0.60
    assert thinker.engine.disable_radix_cache and talker.engine.disable_radix_cache
    assert config55.sampling["duplex_protocol"] == "fc" and config55.sampling["greedy"]
    assert config55.max_sessions == 4
    assert config55.reference_audio.endswith("assets/ref_audio_en.wav")
    for key, value in (
        ("stage_gpus", {"talker": 0}),
        ("cuda_ipc_pool_size_mb", 128),
        ("stage_kv_cache_bytes", {"thinker": 3 << 30}),
        ("mps", "on"),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(agent.config, key, value)
            with pytest.raises(ValueError, match=key):
                agent._pipeline()
    agent.model_family.accelerators = ["5"]
    with pytest.raises(ValueError, match="n_gpu=2"):
        agent._pipeline()
    assert not hasattr(default, "max_sessions")
    assert _gpu_model(SGLangMiniCPMO, max_sessions="8")._pipeline().max_sessions == 8
    assert not hasattr(default, "stages")
    assert not hasattr(default, "speech")
    assert not hasattr(default, "sampling")
    shared = _gpu_model(
        SGLangMiniCPMO,
        stage_kv_cache_bytes={"thinker": 3 << 30},
        max_sessions=16,
    )._pipeline()
    assert shared.max_sessions == 16
    assert shared.stages[1].engine.kv_cache_bytes == 3 << 30
    assert not hasattr(shared.stages[2].engine, "kv_cache_bytes")
    for invalid in (None, {"speech": 1}, {"thinker": -1}, {"talker": True}):
        with pytest.raises(ValueError, match="stage_kv_cache_bytes"):
            _gpu_model(SGLangMiniCPMO, stage_kv_cache_bytes=invalid)._pipeline()
    for model_format in ("pytorch", "gptq"):
        model = _gpu_model(
            SGLangMiniCPMO,
            model_format=model_format,
            sampling={"force_listen_count": 1},
        )
        assert model._pipeline().sampling == {"force_listen_count": 1}
    for options in ({}, {"cuda_ipc_pool_size_mb": 128}):
        quant = _gpu_model(SGLangMiniCPMO, model_format="gptq", **options)._pipeline()
        assert {
            stage.name: stage.engine.json_model_override_args
            for stage in quant.stages
            if hasattr(stage.engine, "json_model_override_args")
        } == {"talker": '{"quantization_config": null}'}
    model = _gpu_model(
        SGLangMiniCPMO,
        stage_gpus={"perception": 1, "talker": 1},
        cuda_ipc_pool_size_mb=128,
        speech={"dtype": "float16"},
        mps="off",
    )
    config = model._pipeline()
    assert config.speech == {"dtype": "float16"}
    assert config.mps == "off"
    assert all(s.comm.cuda_ipc_pool_size_mb == 128 for s in config.stages)
    assert not any(hasattr(s.engine, "json_model_override_args") for s in config.stages)
    with pytest.raises(ValueError, match="cuda_ipc_pool_size_mb"):
        _gpu_model(SGLangMiniCPMO, cuda_ipc_pool_size_mb=0)._pipeline()
    assert [(stage.process, stage.gpu) for stage in config.stages] == [
        ("perception", 1),
        ("thinker", 0),
        ("talker", 1),
        ("speech", 0),
    ]
    for value in (
        None,
        [0, 1],
        {"unknown": 0},
        {"speech": 2},
        {"talker": True},
        {"thinker": -1},
    ):
        with pytest.raises(ValueError, match="stage_gpus"):
            _gpu_model(SGLangMiniCPMO, stage_gpus=value)._pipeline()


@pytest.mark.asyncio
async def test_partial_engine_start_stops_workers(monkeypatch):
    model = _gpu_model(SGLangMiniCPMO)
    loop = asyncio.get_running_loop()
    model.set_loop(loop)
    engine = SimpleNamespace(stop=AsyncMock())

    async def start():
        assert asyncio.get_running_loop() is loop
        model.engine = engine
        raise ValueError("warmup failed")

    monkeypatch.setattr(model, "_start_engine", start)
    with pytest.raises(ValueError, match="warmup"):
        await asyncio.to_thread(model.load)
    await asyncio.to_thread(model.stop)
    engine.stop.assert_awaited_once()


@pytest.mark.parametrize("cls", [VLLMMiniCPMO, SGLangMiniCPMO, SGLangAmphionLive])
def test_strict_discovery_needs_native_module(cls, monkeypatch, tmp_path):
    import importlib.util

    monkeypatch.setattr(cls, "_supported_runtime", staticmethod(lambda: True))
    spec = SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert cls.check_lib()[0] is False
    module = tmp_path / cls.native_module
    module.parent.mkdir(parents=True)
    module.touch()
    assert cls.check_lib() is True
    monkeypatch.setattr(cls, "_supported_runtime", staticmethod(lambda: False))
    assert cls.check_lib()[0] is False


@pytest.fixture
def vllm_presets(monkeypatch, tmp_path):
    from ..omni import vllm

    monkeypatch.setattr(vllm, "files", lambda _: tmp_path)
    monkeypatch.setattr(VLLMMiniCPMO, "_get_cuda_count", staticmethod(lambda: 1))
    directory = tmp_path / "deploy"
    directory.mkdir()
    for name in (
        "minicpmo_4_5.yaml",
        "minicpmo_4_5_2device.yaml",
        "minicpmo_4_5_3gpu.yaml",
        "minicpmo_5_5_audio.yaml",
    ):
        (directory / name).touch()
    return directory


def test_vllm_presets_use_replica_local_devices(vllm_presets):
    agent = _gpu_model(VLLMMiniCPMO55)
    with pytest.raises(ValueError, match="n_gpu=2"):
        agent._deploy_config()
    agent.model_family.accelerators = ["1", "2"]
    assert agent._deploy_config() == str(vllm_presets / "minicpmo_5_5_audio.yaml")
    model = _gpu_model(VLLMMiniCPMO)
    model.model_family.accelerators = ["4", "7"]
    dual = vllm_presets / "minicpmo_4_5_2device.yaml"
    assert model._deploy_config() == str(dual)
    dual.unlink()
    with pytest.raises(ValueError, match="Missing vLLM-Omni"):
        model._deploy_config()
    model.model_family.accelerators = ["5", "6", "7"]
    assert model._deploy_config().endswith("minicpmo_4_5_3gpu.yaml")
    model.model_family.accelerators = ["4", "5", "6", "7"]
    with pytest.raises(ValueError, match="n_gpu"):
        model._deploy_config()


@pytest.mark.parametrize(
    "stages",
    [
        {"0": {"devices": "1"}},
        {"1": {"session_mode": "turn"}},
        {"0": {"max_num_seqs": False}},
        {"0": {"enforce_eager": 1}},
        {"1": {"enforce_eager": "false"}},
        {"0": {"max_num_batched_tokens": -1}},
        {"0": None},
        {"3": {}},
        [],
    ],
)
def test_vllm_only_accepts_stage_sizing(stages):
    with pytest.raises(ValueError, match="stage_overrides"):
        _gpu_model(VLLMMiniCPMO, stage_overrides=stages)._stage_overrides()


@pytest.mark.asyncio
async def test_vllm_rejects_turn_based_deploy(monkeypatch, vllm_presets):
    model = _gpu_model(VLLMMiniCPMO)
    model.set_loop(asyncio.get_running_loop())
    engine = SimpleNamespace(
        check_health=AsyncMock(),
        aclose=AsyncMock(),
        duplex_capabilities=SimpleNamespace(supports_model_native_turn_policy=False),
    )
    constructor = MagicMock(return_value=engine)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.entrypoints.duplex_omni",
        SimpleNamespace(DuplexOmni=constructor),
    )
    with pytest.raises(ValueError, match="native duplex"):
        await asyncio.to_thread(model.load)
    assert constructor.call_args.kwargs["deploy_config"].endswith("minicpmo_4_5.yaml")
    engine.check_health.assert_awaited_once()
    engine.aclose.assert_awaited_once()


def _amphion_bundle(monkeypatch, tmp_path, model):
    class Pipeline(SimpleNamespace):
        realtime_deployment_factory = "native"
        stages = [MagicMock()]

    model.model_path = str(tmp_path)
    for name in ("amphionlive.json", "duplex_heads.safetensors"):
        (tmp_path / name).touch()
    (tmp_path / "talker").mkdir()
    (tmp_path / "voices").mkdir()
    (tmp_path / "voices" / "serena_en_ref_16k.wav").touch()
    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.models.amphionlive.config",
        SimpleNamespace(
            DEFAULT_VOICE="serena",
            AmphionLive4BPipelineConfig=Pipeline,
            AmphionLive9BPipelineConfig=Pipeline,
            AmphionLive17BPipelineConfig=Pipeline,
        ),
    )
    discover = MagicMock(return_value=("serena",))
    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.models.amphionlive.realtime",
        SimpleNamespace(discover_packaged_voices=discover),
    )
    return discover


def test_amphionlive_bundle_uses_native_voice_discovery(monkeypatch, tmp_path):
    model = _gpu_model(SGLangAmphionLive)
    discover = _amphion_bundle(monkeypatch, tmp_path, model)
    assert model._pipeline().model_path == str(tmp_path)
    discover.assert_called_once_with(str(tmp_path))
    discover.return_value = ("ryan",)
    with pytest.raises(ValueError, match="voices-dir"):
        model._pipeline()


async def _start_amphion_pipeline(monkeypatch, tmp_path, model):
    _amphion_bundle(monkeypatch, tmp_path, model)
    model.set_loop(asyncio.get_running_loop())
    runner = SimpleNamespace(
        start=AsyncMock(), coordinator=object(), stop=AsyncMock(), fatal_error=None
    )
    caps = SimpleNamespace(
        interaction="native",
        input_sample_rate_hz=16000,
        native_unit_ms=80,
        input_modalities=("audio",),
        output_sample_rate_hz=48000,
        supports_cancel=False,
        function_names=("get_time",),
    )
    deployment = SimpleNamespace(
        capabilities=caps,
        max_connections=8,
        warmup=AsyncMock(),
        adapter_factory=None,
        limits=None,
    )
    factory = MagicMock(return_value=deployment)
    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.client",
        SimpleNamespace(Client=lambda coordinator: coordinator),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.pipeline.mp_runner",
        SimpleNamespace(MultiProcessPipelineRunner=lambda pipeline: runner),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang_omni.utils.imports",
        SimpleNamespace(import_string=lambda path: factory),
    )
    await asyncio.to_thread(model.load)
    cfg = factory.call_args.args[1]
    cfg.stages[0].check_launch_inputs.assert_called_once()
    runner.start.assert_awaited_once()
    factory.assert_called_once_with(runner.coordinator, cfg)
    deployment.warmup.assert_awaited_once()
    return cfg


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,expected", [({}, 8), ({"mode": "delegation", "max_sessions": 2}, 2)]
)
async def test_sglang_pipeline_start_and_shutdown(
    monkeypatch, tmp_path, options, expected
):
    model = _gpu_model(SGLangAmphionLive, **options)
    cfg = await _start_amphion_pipeline(monkeypatch, tmp_path, model)
    runner = model.engine
    assert model.realtime_max_sessions == model.realtime_session_limit == expected
    assert cfg.default_mode == options.get("mode", "qa")
    caps = model.get_realtime_capabilities()["tasks"][TASK]
    assert caps["tools"] is (cfg.default_mode == "delegation")
    assert caps["tool_names"] == (["get_time"] if caps["tools"] else [])
    await asyncio.to_thread(model.stop)
    runner.stop.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls,multi,options,expected",
    [
        (VLLMMiniCPMO, True, {}, 16),
        (VLLMMiniCPMO, True, {"max_sessions": 8}, 8),
        (VLLMMiniCPMO, False, {}, 1),
        (VLLMMiniCPMO, False, {"max_sessions": 2}, None),
        (VLLMMiniCPMO55, True, {}, 8),
        (VLLMMiniCPMO55, True, {"max_sessions": 4}, 4),
    ],
)
async def test_vllm_native_concurrency(
    monkeypatch, vllm_presets, cls, multi, options, expected
):
    stages = {
        "0": {
            "max_model_len": 8192,
            "max_num_batched_tokens": 2048,
            "max_num_seqs": 16,
            "kv_cache_memory_bytes": 3 << 30,
            "enforce_eager": True,
        }
    }
    model = _gpu_model(cls, stage_overrides=stages, **options)
    model.model_family.accelerators = ["4", "7"]
    agent = cls is VLLMMiniCPMO55
    engine = SimpleNamespace(
        check_health=AsyncMock(),
        aclose=AsyncMock(),
        duplex_session_config=SimpleNamespace(max_sessions=8 if agent else 16),
        duplex_capabilities=SimpleNamespace(
            supports_model_native_turn_policy=True,
            supports_input_processing_ack=True,
            supports_barge_in=True,
            supports_input_append=True,
            supports_multi_session_same_replica=multi,
            optional_input_modalities=(
                {"audio", "video"} if agent else {"text", "audio", "video"}
            ),
            tool_mode="declared" if agent else "none",
        ),
    )
    constructor = MagicMock(return_value=engine)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.entrypoints.duplex_omni",
        SimpleNamespace(DuplexOmni=constructor),
    )
    if expected is None:
        with pytest.raises(ValueError, match="native capacity"):
            await model._start_engine()
    else:
        await model._start_engine()
        assert model.realtime_session_limit == model.realtime_max_sessions == expected
    assert constructor.call_args.kwargs["stage_overrides"] == stages
    assert constructor.call_args.kwargs["deploy_config"] == str(
        vllm_presets
        / ("minicpmo_5_5_audio.yaml" if agent else "minicpmo_4_5_2device.yaml")
    )
    if agent:
        assert constructor.call_args.kwargs["stage_init_timeout"] == 1800
        assert constructor.call_args.kwargs["init_timeout"] == 1800
        caps = model.get_realtime_capabilities()["tasks"][TASK]
        assert caps["accepts_session_tools"] and not caps["tools"]
        assert "text" not in caps["input"]
        with pytest.raises(ValueError, match="max_sessions"):
            _gpu_model(cls, max_sessions=9)
    await model._stop_engine()
    if agent:
        engine.duplex_capabilities.tool_mode = "none"
        with pytest.raises(ValueError, match="Incompatible vLLM-Omni"):
            await model._start_engine()
        await model._stop_engine()


@pytest.mark.asyncio
async def test_fixed_duplex_replicas_reserve_and_route_before_handshake(monkeypatch):
    # Two replicas with unequal free capacity. All 16 tickets are issued
    # before opening any WebSocket, just as in a burst of simultaneous calls.
    models = [_sglang(monkeypatch, SGLangMiniCPMO)[0] for _ in range(2)]
    native = sys.modules["sglang_omni.serve.realtime.runtime"]

    def new_handle(*args):
        handle = _Handle()

        async def echo(block, *unused):
            handle.publish("response.output_text.delta", delta=str(block[0]))

        handle.append = echo
        return handle

    monkeypatch.setattr(native, "SessionRuntime", new_handle)
    actors = []
    for idx, model in enumerate(models):
        model._bind_session_capacity((4, 12)[idx])
        actor = ModelActor("127.0.0.1:1", "127.0.0.1:2", model, f"live-rep{idx}")
        actor._model_state = "ready"
        actor._realtime_runtime = RealtimeRuntime(
            model,
            "live",
            f"live-rep{idx}",
            limits=RealtimeLimits(max_sessions=model.realtime_max_sessions),
        )
        actors.append(actor)

    replicas = [
        SimpleNamespace(
            get_realtime_endpoint=AsyncMock(side_effect=a.get_realtime_endpoint)
        )
        for a in actors
    ]
    supervisor = SimpleNamespace(
        _replica_autoscalers={},
        _replica_model_uid_to_worker={f"live-rep{i}": object() for i in range(2)},
        _model_uid_to_replica_info={
            "live": ReplicaInfo(2, cycle([0, 1]), active_replica_ids=[0, 1])
        },
        _get_replica_model=AsyncMock(side_effect=lambda uid, i: replicas[i]),
    )

    async def ticket():
        return await SupervisorActor.get_realtime_endpoint(
            supervisor, "live", "user", TASK
        )

    runtimes = [a._realtime_runtime for a in actors]
    try:
        for runtime in runtimes:
            await runtime.start("127.0.0.1")
        descriptors = await asyncio.gather(*(ticket() for _ in range(16)))
        assert [r.pending_admissions for r in runtimes] == [4, 12]
        with pytest.raises(RealtimeError) as exc:
            await ticket()
        assert exc.value.code == "capacity_exceeded"

        async with aiohttp.ClientSession() as client:

            async def connect(desc):
                ws = await client.ws_connect(
                    desc["endpoint"],
                    headers={"Authorization": "Bearer " + desc["ticket"]},
                )
                await ws.send_json(_duplex_start({}))
                assert (await ws.receive_json(timeout=5))["event"] == "session.started"
                return ws

            sockets = await asyncio.gather(*(connect(d) for d in descriptors))
            assert [r.active_count for r in runtimes] == [4, 12]
            assert not any(r.pending_admissions for r in runtimes)

            async def roundtrip(i, ws):
                await ws.send_bytes(bytes([i]) * 32000)
                assert (await _receive(ws))["text"] == str(i)

            await asyncio.gather(*(roundtrip(i, ws) for i, ws in enumerate(sockets)))
            await sockets[-1].send_json({"event": "session.cancel"})
            await sockets[-1].close()
            async with asyncio.timeout(5):
                while runtimes[1].active_count == 12:
                    await asyncio.sleep(0.01)
            replacement = await ticket()
            assert replacement["replica_model_uid"] == "live-rep1"
            await roundtrip(77, sockets[0])
            await asyncio.gather(*(ws.close() for ws in sockets))
    finally:
        await asyncio.gather(*(r.stop() for r in runtimes))
