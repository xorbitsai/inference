# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Exercise preflight through generation using a local vLLM runtime stub."""

import asyncio
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest
from packaging.version import Version

from ... import inference_diagnostics as diagnostics
from ..llm.llm_family import match_llm
from ..llm.vllm import core
from ..llm.vllm.prefill import PrefillPolicy


def test_reuse_token_ids_switch():
    assert PrefillPolicy.parse({}).mm_reuse_token_ids is None
    for value in (0, 2, True, 1.0, "1", None):
        with pytest.raises(ValueError, match="mm_reuse_token_ids"):
            PrefillPolicy.parse({"mm_reuse_token_ids": value})
    both = PrefillPolicy.parse('{"mm_reuse_token_ids":1, "mm_share_preflight":1}')
    assert both.mm_reuse_token_ids == both.mm_share_preflight == 1


def _model(monkeypatch, policy, prompt):
    def sampling(max_tokens, n=1):
        return NS(max_tokens=max_tokens, n=n)

    runtime = NS(SamplingParams=sampling, TokensPrompt=dict)
    monkeypatch.setitem(sys.modules, "vllm", runtime)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", runtime)
    monkeypatch.setattr(core, "VLLM_VERSION", Version("0.30.0"))
    family = match_llm("DeepSeek-V4.1-Flash", "fp8", "552", "fp8")
    model = core.VLLMMultiModel(
        "front", family, "/models/test", {"prefill_admission": policy}
    )
    model._context_length = 4096
    model._scheduler_generation = 1
    model._xavier_config = {"rank": 1}
    model.lora_requests = [NS(lora_name="adapter")]
    model._prepare_chat_inputs = AsyncMock(
        side_effect=lambda msgs, config: (prompt, [], {}, config)
    )
    tokenizer = Mock(side_effect=lambda text, **kw: NS(input_ids=list(text.encode())))
    image = NS(modality="image", identifier="a", mm_position=NS(offset=1, length=3))
    expanded = NS(prompt_token_ids=[1, 2, 2, 2, 3], mm_features=[image])
    processor = NS(
        renderer=NS(mm_processor=NS()), process_inputs=Mock(return_value=expanded)
    )
    model._prefill_events = NS(
        mm_blocks=NS(match=lambda *args: 4),
        _stop=asyncio.Event(),
        _shadow_meta={0: 4},
        _admission_groups=(0,),
    )

    async def generate(*args, **kwargs):
        output = NS(text="ok", token_ids=[5], index=0, finish_reason="stop")
        yield NS(
            outputs=[output],
            finished=True,
            num_cached_tokens=4,
            prompt_token_ids=expanded.prompt_token_ids,
        )

    model._engine = NS(
        get_tokenizer=lambda: tokenizer,
        get_supported_tasks=AsyncMock(return_value=["generate"]),
        input_processor=processor,
        generate=Mock(side_effect=generate),
        vllm_config=NS(
            cache_config=NS(enable_prefix_caching=True),
            kv_transfer_config=NS(kv_connector="XavierConnector"),
        ),
    )
    return model


@pytest.mark.parametrize("scheduler", [None, "existing.CustomScheduler"])
def test_admission_preserves_engine_scheduler(monkeypatch, scheduler):
    policy = dict(mm_inflight_tokens=32, mm_share_preflight=1, mm_reuse_token_ids=1)
    model = _model(monkeypatch, policy, {})
    model._prefill_events = None
    monkeypatch.setattr(diagnostics, "MM_ADMISSION", True)
    monkeypatch.setattr(diagnostics, "MM_SHADOW", True)
    monkeypatch.setattr(core, "VLLM_VERSION", Version("0.34.0"))
    monkeypatch.setattr(model, "_is_vllm_v1", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.config.kv_events", NS(KVEventsConfig=NS))
    args = NS(scheduler_cls=scheduler, kv_events_config=None, disable_log_stats=False)
    try:
        options = model._scheduler_stat_logger_options(args)
        assert args.scheduler_cls == scheduler
        assert args.kv_events_config.enable_kv_cache_events
        assert options == {"stat_loggers": [model._scheduler_stat_logger]}
    finally:
        model._close_prefill_events()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["off", "share", "reuse", "both", "disabled", "changed", "lora", "late_lora"],
)
async def test_preflight_to_generation(monkeypatch, mode):
    monkeypatch.setattr(diagnostics, "MM_ADMISSION", mode != "disabled")
    monkeypatch.setattr(diagnostics, "MM_SHADOW", True)
    rows = []
    monkeypatch.setattr(
        diagnostics,
        "record",
        lambda stage, **kw: rows.append(kw) if stage == "mm_shadow" else None,
    )
    policy = {}
    if mode not in ("off", "share"):
        policy["mm_reuse_token_ids"] = 1
    if mode in ("both", "share", "disabled"):
        policy["mm_share_preflight"] = 1
    if mode == "both":
        policy.update(long_tokens=4, mm_hot_inflight_tokens=2, mm_replay_tokens=1)
    image = dict(type="image_url", image_url={"url": "data:image/png;base64,AA=="})
    messages = [dict(role="user", content=[image, dict(type="text", text="ask")])]
    prompt = {"prompt": "ask", "multi_modal_data": {"image": [object()]}}
    model = _model(monkeypatch, policy, prompt)
    config = dict(cache_salt="tenant", max_tokens=8)
    if mode == "lora":
        config["lora_name"] = "adapter"

    async def preflight():
        ctx = diagnostics.mm_preflight.set({})
        try:
            result = await model.async_preflight_multimodal_request(messages, config)
            assert result["input_tokens"] == 5 and result["effective_max_tokens"] == 8
            return result["_mm_shadow_handle"]
        finally:
            diagnostics.mm_preflight.reset(ctx)

    handles = await asyncio.gather(preflight(), preflight())
    shared = mode in ("both", "share")
    reused = mode in ("both", "reuse")
    counts = 1 if shared else 2
    engine = model._engine
    assert len(set(handles)) == 2
    assert engine.input_processor.process_inputs.call_count == counts
    assert engine.get_tokenizer().call_count == counts
    for handle in handles:
        assert ("_raw_ids" in model._mm_shadow_pending[handle]) == (
            reused or mode in ("changed", "late_lora")
        )

    if mode == "changed":
        prompt = dict(prompt, prompt="new")
    if mode == "late_lora":
        config["lora_name"] = "adapter"
    for handle in handles:
        ctx = diagnostics.mm_handle.set(handle)
        try:
            result = await model.async_generate(prompt, config.copy())
            assert result["usage"]["prompt_tokens"] == 5
            sent, params = engine.generate.call_args.args[:2]
            assert not getattr(params, "extra_args", None)
            assert (
                sent == dict(prompt, cache_salt="tenant")
                and "prompt_token_ids" not in sent
            )
        finally:
            diagnostics.mm_handle.reset(ctx)

    assert not model._mm_shadow_pending and len(rows) == 2
    if mode == "both":
        assert model._prefill.pending == model._prefill._mm_admission.work.used == 0
        assert all(
            row["hot_work_tokens"] == row["hot_inflight_tokens"] == 2 for row in rows
        )
    assert engine.get_tokenizer().call_count == counts + (0 if reused else 2)
    assert [row.get("mm_joined") for row in rows] == (
        [0, 1] if shared else [None, None]
    )
    for row in rows:
        assert row.get("mm_reused_ids") == (1 if reused else None)
        if mode in ("changed", "lora", "late_lora"):
            assert row["fallback"] == (
                "input_changed" if mode == "changed" else "unsupported"
            )
        else:
            assert row["estimated_cached_tokens"] == row["actual_cached_tokens"] == 4
            assert row["charged_tokens"] == (3 if mode == "disabled" else 1)
