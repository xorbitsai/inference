# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio

import pytest

from ...core.exceptions import RequestQueueFullError
from ..llm.prefill import PrefillMixin


@pytest.mark.asyncio
async def test_incremental_window_reserves_short_and_serves_competing_scope(
    recovery_clock,
):
    model = PrefillMixin()
    config = {"prefill_admission": '{"long_tokens": 10}'}
    model._init_prefill(config)
    assert not config
    gate = model._prefill
    assert gate is not None
    model.limit_prefill_capacity(4)
    model.limit_prefill_capacity(12)
    order = []

    async def run(name, tenant):
        async with model._admit_prefill(name, 30, tenant) as first:
            order.append(name)
            first(30, 0)

    async with model._admit_prefill("running", 30, "a") as first:
        same = asyncio.create_task(run("same", "a"))
        other = asyncio.create_task(run("other", "b"))
        await asyncio.sleep(0)
        assert model.prefill_metrics()["pending_prefill_tokens"] == 90
        assert model.prefill_metrics()["waiting_long_prefills"] == 2
        with pytest.raises(RequestQueueFullError):
            await run("full", "c")
        async with model._admit_prefill("warm", 30, "a", resident=29) as warm:
            assert gate.pending == 91
            warm(30, 29)
        first(30, 0)
        await asyncio.gather(same, other)
        assert order == ["other", "same"]
    assert not gate.pending and not gate.active and not gate.waiting
    assert not gate._service


@pytest.mark.asyncio
async def test_incremental_window_grows_on_probe_without_fast_credit(recovery_clock):
    model = PrefillMixin()
    model._init_prefill({})
    gate = model._prefill
    async with model._admit_prefill("first", 40000, None):

        async def next_request():
            async with model._admit_prefill("next", 32000, None):
                assert gate.active == 2

        task = asyncio.create_task(next_request())
        await asyncio.sleep(0)
        assert gate.active == 1
        recovery_clock.now += 1
        gate._wake()
        assert gate.active == 1
        recovery_clock.now += 1
        gate._wake()
        await asyncio.wait_for(task, 1)
        assert gate.snapshot()["prefill_budget_fast_recoveries"] == 0
        assert gate.snapshot()["prefill_budget_short_cuts"] == 0
    assert gate.pending == 0


@pytest.mark.parametrize("source", ["_xavier_cache_config", "_nixl_config"])
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_disaggregated_roles_skip_automatic_admission(source, role):
    model = PrefillMixin()
    model._init_prefill({source: {"role": role}})
    assert model.prefill_metrics() is None
    with pytest.raises(ValueError, match="ordinary replicas"):
        model._init_prefill({source: {"role": role}, "prefill_admission": True})


@pytest.mark.asyncio
async def test_sglang_admits_before_http_and_aborts_only_queued_request():
    from unittest.mock import AsyncMock

    from ..llm.sglang.core import SGLANGModel

    model = object.__new__(SGLANGModel)
    model.model_uid = "test"
    model._active_request_ids = set()
    model._init_prefill({"prefill_admission": {"long_tokens": 10, "max_long": 1}})
    meta = dict(
        prompt_tokens=20, completion_tokens=1, cached_tokens=17, finish_reason=None
    )

    async def native(prompt, image_data, request_id, **params):
        assert params["cache_salt"] == "tenant"
        assert model._active_request_ids == {"stream"}
        assert model.prefill_metrics()["active_long_prefill_tokens"] == 20
        yield meta, "x"
        yield dict(meta, finish_reason={"type": "stop"}), ""

    model._stream_generate = native
    model._non_stream_generate = AsyncMock(
        return_value={
            "text": "ok",
            "meta_info": dict(
                meta, prompt_tokens=2, cached_tokens=0, finish_reason={"type": "stop"}
            ),
        }
    )
    stream = await model.async_generate(
        [1] * 20, {"stream": True, "cache_salt": "tenant"}, request_id="stream"
    )
    assert model.prefill_metrics()["pending_prefill_tokens"] == 0
    async with model._admit_prefill("busy", 20, None):
        queued = asyncio.create_task(
            model.async_generate([2] * 20, request_id="queued")
        )
        await asyncio.sleep(0)
        assert model.prefill_metrics()["waiting_long_prefills"] == 1
        assert await model.abort_request("queued") == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await queued
        model._non_stream_generate.assert_not_awaited()
        await model.async_generate([3, 4], request_id="short")
        assert model.prefill_metrics()["short_prompt_ttft_seconds"] == 0
    assert (await anext(stream))["choices"][0]["text"] == "x"
    assert model.prefill_metrics()["long_prefill_reclassified_short"] == 1
    assert model.prefill_metrics()["pending_prefill_tokens"] == 0
    assert "stream" in model._active_request_ids
    async for _ in stream:
        pass
    assert not model._active_request_ids


@pytest.mark.parametrize("raw", [False, "false", " false "])
@pytest.mark.asyncio
async def test_explicit_disable_does_not_forward_to_native_engine(raw):
    model = PrefillMixin()
    config = {"prefill_admission": raw, "tp_size": 2, "pp_size": 2}
    model._init_prefill(config)
    assert config == {"tp_size": 2, "pp_size": 2}
    async with model._admit_prefill("cold", 50000, None) as observe:
        assert model.prefill_metrics() is None
        observe(50000, 0)


@pytest.mark.asyncio
async def test_sglang_backlog_sample_only_throttles_while_recent(monkeypatch):
    from types import SimpleNamespace

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from ..llm.llm_family import match_llm
    from ..llm.sglang import core

    model = core.SGLANGModel(
        "test", match_llm("qwen3", "pytorch", "0_6", "none"), "/model", {}
    )
    clock = SimpleNamespace(monotonic=lambda: 12)
    monkeypatch.setattr(core, "time", clock)

    async def metrics(request):
        return web.Response(text="sglang:num_queue_reqs 1\nsglang:num_running_reqs 2\n")

    app = web.Application()
    app.router.add_get("/metrics", metrics)
    async with TestServer(app) as server:
        model._engine = SimpleNamespace(url=str(server.make_url("/")).rstrip("/"))
        assert await model.get_engine_load() is None
        assert model._prefill_pressure().waiting == 0
        model.enable_engine_load_reporting()
        try:
            assert (await model.get_engine_load()).waiting == 1
            async with model._admit_prefill("cold", 30000, None):
                assert model.prefill_metrics()["prefill_budget_backlog_cuts"] == 1
                assert model._prefill_pressure().waiting == 1
                clock.monotonic = lambda: 14
                assert model._prefill_pressure().waiting == 0
        finally:
            await model.close_engine_load_reporting()


@pytest.mark.asyncio
async def test_sglang_prefill_tokenizer_is_built_off_loop_once_per_engine():
    import threading
    from unittest.mock import Mock

    from ..llm.llm_family import match_llm
    from ..llm.sglang.core import SGLANGModel

    model = SGLANGModel(
        "test", match_llm("qwen3", "pytorch", "0_6", "none"), "/model", {}
    )
    loop_thread = threading.get_ident()
    calls = []

    def load():
        calls.append(threading.get_ident())
        return Mock(encode=lambda prompt: range(27000))

    model._engine = Mock(get_tokenizer=load)
    prompt = "x" * 27000
    assert await model._prefill_size("hi", {}) < 16384
    assert await model._prefill_size([1, 2], {}) == 2
    assert not calls
    sizes = await asyncio.gather(*(model._prefill_size(prompt, {}) for _ in range(3)))
    assert sizes == [27000] * 3
    assert len(calls) == 1 and calls[0] != loop_thread
    model._stop_engine()
    model._engine = Mock(get_tokenizer=lambda: Mock(encode=lambda prompt: range(28000)))
    assert await model._prefill_size(prompt, {}) == 28000
    model._stop_engine()


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [False, "false", {"long_tokens": 8192}, None])
async def test_sglang_replacement_preserves_prefill_policy(monkeypatch, policy):
    import importlib.metadata
    from types import SimpleNamespace

    from ...core.model import ModelActor
    from ...core.model_generation import build_generation_model
    from ..llm import weight_cache
    from ..llm.llm_family import match_llm
    from ..llm.sglang.core import SGLANGModel

    cache = SimpleNamespace(export=lambda: {})
    monkeypatch.setattr(weight_cache, "BorrowedWeightCache", lambda descriptor: cache)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.0")
    actor = ModelActor.__new__(ModelActor)
    actor._model_state = "ready"
    actor._n_worker = 1
    actor._request_limits = float("inf")
    actor._metrics_labels = {"engine": "SGLang"}
    model = actor._model = SGLANGModel(
        "test",
        match_llm("qwen3", "pytorch", "0_6", "none"),
        "/model",
        {"enable_weight_cache": True, "prefill_admission": policy},
    )
    model._weight_cache = cache
    if isinstance(policy, dict):
        policy["long_tokens"] = 100
    for _ in range(2):
        snapshot = await actor.export_model_generation({})
        replacement = actor._model = build_generation_model(snapshot)
        assert "prefill_admission" not in replacement._model_config
        candidate = replacement._sanitize_model_config(snapshot["config"].copy())
        assert "prefill_admission" not in candidate
        if model._prefill is None:
            assert replacement._prefill is None
        else:
            assert replacement._prefill.policy == model._prefill.policy
