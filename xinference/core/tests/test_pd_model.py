# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import xoscar as xo

from ..exceptions import InvalidModelRequestError, RequestIdConflictError
from ..pd_model import PDModelActor, RoundRobinSchedulingPolicy
from ..replica_config import ReplicaConfig, validate_pd_replica_configs
from ..rpc_context import actor_call, get_current_rpc_metadata, rpc_context


def test_pd_model_actor_does_not_support_execution_handle():
    assert PDModelActor.supports_execution_handle(None) is False


def test_round_robin_updates():
    policy = RoundRobinSchedulingPolicy([1, 2])
    assert [policy.schedule() for _ in range(5)] == [1, 2, 1, 2, 1]
    policy.update_replicas([3])
    assert policy.schedule() == 3
    policy.update_replicas([])
    with pytest.raises(RuntimeError):
        policy.schedule()


@pytest.mark.parametrize(
    "roles,engine,valid",
    [
        (["prefill", "decode"], "vLLM", True),
        (["prefill", "prefill", "decode"], "vLLM", True),
        (["prefill", "decode"], "SGLang", True),
        (["prefill", "decode"], "MLX", True),
        (["prefill", "decode"], "TRT-LLM", True),
        (["hybrid"], "transformers", False),
        (["prefill"], "vLLM", None),
        (["decode"], "vLLM", None),
        (["prefill", "decode", "hybrid"], "vLLM", None),
        (["prefill", "decode"], "transformers", None),
    ],
)
def test_validate_topology(roles, engine, valid):
    configs = [ReplicaConfig(role=role) for role in roles]
    if valid is None:
        with pytest.raises(ValueError):
            validate_pd_replica_configs(configs, engine, "LLM")
    else:
        assert validate_pd_replica_configs(configs, engine, "LLM") is valid


@pytest.fixture
async def router():
    actor = PDModelActor("pd")
    actor.address = "localhost:1234"
    prefill, decode = MagicMock(), MagicMock()
    for model in (prefill, decode):
        model.chat = AsyncMock(return_value=b'{"choices":[]}')
        model.generate = AsyncMock(return_value=b'{"choices":[]}')
        model.free_model_cache = AsyncMock()
        model.set_unpin_handler = AsyncMock()
        model.decrease_serve_count = AsyncMock()
        model.abort_request = AsyncMock(return_value="DONE")
    await actor.add_prefill_actor("p", prefill)
    await actor.add_decode_actor("d", decode)
    prefill.chat.return_value = prefill.generate.return_value = {
        "_pd_kv_transfer_params": {"do_remote_prefill": True}
    }
    return actor, prefill, decode


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "generate"])
async def test_infer_preserves_decode_config(router, method):
    actor, prefill, decode = router
    config = {"max_tokens": 32, "stream": False, "priority": -10}
    raw = {"max_tokens": 32, "stream": False, "priority": -10}
    if method == "chat":
        raw["priority_hint"] = -1
    result = await actor._infer(
        method, "prompt", config, raw_params=raw, request_id="r"
    )
    assert result == b'{"choices":[]}'
    assert config["max_tokens"] == raw["max_tokens"] == 32
    p_call = getattr(prefill, method).call_args
    d_call = getattr(decode, method).call_args
    assert p_call.args[1]["max_tokens"] == 1
    assert d_call.args[1]["max_tokens"] == 32
    assert p_call.args[1]["priority"] == d_call.args[1]["priority"] == -10
    if method == "chat":
        assert p_call.kwargs["raw_params"]["priority_hint"] == -1
        assert d_call.kwargs["raw_params"]["priority_hint"] == -1
    assert p_call.kwargs["request_id"] == d_call.kwargs["request_id"] == "r"
    assert not actor._request_set
    prefill.free_model_cache.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["xavier", "nixl"])
@pytest.mark.parametrize(
    "outcome", ["success", "prefill_failure", "decode_failure", "stream_close"]
)
async def test_trt_pd_router_releases_source_on_every_exit(router, backend, outcome):
    actor, prefill, decode = router
    actor._model_engine = "trt-llm"
    actor._transport_backend = backend
    actor._direct_handoff = backend == "xavier"
    prefill.release_trt_pd_request = AsyncMock()
    transfer = {"do_remote_prefill": True, "trt_llm": {"backend": backend}}
    prefill.chat.return_value = {"_pd_kv_transfer_params": transfer}
    if outcome == "prefill_failure":
        prefill.chat.side_effect = RuntimeError("prefill failed")
    elif outcome == "decode_failure":
        decode.chat.side_effect = RuntimeError("decode failed")
    elif outcome == "stream_close":

        async def chunks():
            yield b"chunk"

        decode.chat.return_value = chunks()
    config = {"max_tokens": 8, "stream": outcome == "stream_close"}
    if "failure" in outcome:
        with pytest.raises(RuntimeError, match="failed"):
            await actor._infer("chat", [], config, request_id="public-id")
    else:
        result = await actor._infer("chat", [], config, request_id="public-id")
        if outcome == "stream_close":
            assert not prefill.release_trt_pd_request.await_count
            assert await anext(result) == b"chunk"
            await result.aclose()
            decode.decrease_serve_count.assert_awaited_once()
        else:
            assert result == b'{"choices":[]}'
        assert decode.chat.call_args.args[1]["_pd_kv_transfer_params"] == transfer
        assert decode.chat.call_args.kwargs["request_id"] == "public-id"
    prefill.release_trt_pd_request.assert_awaited_once()
    assert prefill.release_trt_pd_request.await_args.args == ("public-id",)
    assert not actor._request_set and not actor._trt_prefill_requests


@pytest.mark.asyncio
async def test_trt_pd_router_abort_during_prefill_releases_source(router):
    actor, prefill, decode = router
    actor._model_engine = "trt-llm"
    prefill.release_trt_pd_request = AsyncMock()
    entered, finish = asyncio.Event(), asyncio.Event()

    async def pending(*args, **kwargs):
        entered.set()
        await finish.wait()
        return {"_pd_kv_transfer_params": {"do_remote_prefill": True}}

    prefill.generate.side_effect = pending
    task = asyncio.create_task(
        actor._infer("generate", "prompt", {}, request_id="abort")
    )
    await entered.wait()
    assert await actor.abort_request("abort") == "DONE"
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    prefill.release_trt_pd_request.assert_awaited_once()
    assert prefill.release_trt_pd_request.await_args.args == ("abort",)
    decode.generate.assert_not_awaited()
    assert not actor._request_set and not actor._trt_prefill_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vllm", "sglang", "mlx", "heterogeneous"])
async def test_pd_preserves_request_salt(router, engine):
    from xinference.cache_isolation import cache_scope

    actor, prefill, decode = router
    actor._model_engine = engine
    actor._transport_backend = "xavier"
    actor._direct_handoff = True
    key = "mlx_xavier" if engine == "mlx" else "xavier_direct"
    prefill.generate.return_value = {
        "_pd_kv_transfer_params": {
            "do_remote_prefill": True,
            key: {"cache_scope": cache_scope("scope")},
        }
    }
    config = {"cache_salt": "scope", "max_tokens": 4}
    raw = dict(config)
    await actor._infer("generate", "prompt", config, raw_params=raw)
    for model in (prefill, decode):
        call = model.generate.call_args
        assert (
            call.args[1]["cache_salt"]
            == call.kwargs["raw_params"]["cache_salt"]
            == "scope"
        )
        if engine in ("sglang", "heterogeneous"):
            assert call.args[1]["_pd_kv_transfer_params"]["sglang_xavier"][
                "cache_scope"
            ] == cache_scope("scope")
    assert config == raw == {"cache_salt": "scope", "max_tokens": 4}


@pytest.mark.asyncio
async def test_pd_rejects_wrong_prefill_scope_before_decode(router):
    actor, prefill, decode = router
    actor._direct_handoff = True
    with pytest.raises(ValueError, match="scope mismatch"):
        await actor._infer("generate", "prompt", {"cache_salt": "scope"})
    decode.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_cross_engine_allows_plain_text_response_format(router):
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    await actor._infer(
        "generate", "prompt", {"response_format": {"type": "text"}}, request_id="r"
    )
    assert prefill.generate.await_count == decode.generate.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,backend",
    [("sglang", "xavier"), ("sglang", "nixl"), ("heterogeneous", "xavier")],
)
async def test_sglang_starts_decode_while_prefill_holds_source_slots(
    router, engine, backend
):
    actor, prefill, decode = router
    actor._model_engine = engine
    actor._transport_backend = backend
    if backend == "nixl":
        actor._sglang_bootstrap["p"] = dict(host="producer", port=12345)
    decode_started = asyncio.Event()

    async def p(*args, **kwargs):
        await asyncio.wait_for(decode_started.wait(), timeout=1)
        return {}

    async def d(*args, **kwargs):
        decode_started.set()
        await asyncio.sleep(0)
        return {"choices": []}

    prefill.generate.side_effect = p
    decode.generate.side_effect = d
    await actor._infer("generate", "prompt", {"max_tokens": 32}, request_id="r")
    p_config = prefill.generate.call_args.args[1]
    d_config = decode.generate.call_args.args[1]
    assert p_config["max_tokens"] == 1 and d_config["max_tokens"] == 32
    key = "sglang_nixl" if backend == "nixl" else "sglang_xavier"
    handoff = p_config["_pd_kv_transfer_params"][key]
    assert handoff == d_config["_pd_kv_transfer_params"][key]
    if backend == "nixl":
        assert handoff["host"] == "producer" and handoff["port"] == 12345
    if engine == "heterogeneous":
        assert handoff["heterogeneous"] is True
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["gpu", "host"])
async def test_cross_engine_preserves_decode_cached_token_usage(
    router, monkeypatch, method, stream, mode
):
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    actor._handoff_mode = mode
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=AsyncMock()))
    usage = dict(
        prompt_tokens=193,
        completion_tokens=2,
        total_tokens=195,
        prompt_tokens_details={"cached_tokens": 192},
    )
    # P's cache hits must not replace D's imported-token count or be added to it.
    getattr(prefill, method).return_value = dict(
        choices=[], usage=dict(usage, prompt_tokens_details={"cached_tokens": 64})
    )
    response = json.dumps(
        dict(choices=[{"finish_reason": "stop"}], usage=usage)
    ).encode()
    usage_chunk = json.dumps(dict(choices=[], usage=usage)).encode()

    async def chunks():
        yield response
        yield usage_chunk

    getattr(decode, method).return_value = chunks() if stream else response
    result = await actor._infer(
        method,
        "prompt",
        {"stream": stream, "stream_options": {"include_usage": True}},
        request_id="r",
    )
    if stream:
        assert [chunk async for chunk in result] == [response, usage_chunk]
        decode.decrease_serve_count.assert_awaited_once()
    else:
        assert result == response
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["xavier", "nixl"])
async def test_sglang_stream_disconnect_aborts_both_roles(router, monkeypatch, backend):
    actor, prefill, decode = router
    actor._model_engine = "sglang"
    actor._transport_backend = backend
    if backend == "nixl":
        actor._sglang_bootstrap["p"] = dict(host="producer", port=12345)
    directory = AsyncMock()
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=directory))

    async def chunks():
        yield b"first"
        await asyncio.Event().wait()

    decode.generate.return_value = chunks()
    stream = await actor._infer("generate", "prompt", {"stream": True}, request_id="r")
    assert await anext(stream) == b"first"
    await stream.aclose()
    prefill.abort_request.assert_awaited_once()
    decode.abort_request.assert_awaited_once()
    decode.decrease_serve_count.assert_awaited_once()
    if backend == "nixl":
        directory.release.assert_not_awaited()
    else:
        directory.release.assert_awaited_once()
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
async def test_native_sglang_bootstrap_refreshed_on_replica_replacement():
    actor = PDModelActor("pd", transport_backend="nixl", model_engine="sglang")
    prefill = MagicMock()
    prefill.get_sglang_pd_bootstrap = AsyncMock(
        return_value=dict(host="producer", port=12345)
    )
    await actor.add_prefill_actor("p", prefill)
    assert actor._sglang_bootstrap["p"]["port"] == 12345
    await actor.remove_prefill_actor("p")
    assert not actor._sglang_bootstrap
    prefill.get_sglang_pd_bootstrap.return_value["port"] = 23456
    await actor.add_prefill_actor("p", prefill)
    assert actor._sglang_bootstrap["p"]["port"] == 23456


@pytest.mark.asyncio
@pytest.mark.parametrize("source_published", [False, True])
@pytest.mark.parametrize(
    "mode,host_source", [("gpu", False), ("host", False), ("host", True)]
)
async def test_cross_engine_cancel_drains_source_before_directory_release(
    router, monkeypatch, source_published, mode, host_source
):
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    actor._handoff_mode = mode
    calls = []
    directory, sender = AsyncMock(), AsyncMock()
    directory.source.return_value = (
        dict(
            address="gpu-host",
            rank=1,
            **({"uid": "host-source"} if host_source else {}),
        )
        if source_published
        else None
    )

    async def drain(room):
        calls.append(("drain", room))

    async def release(room):
        calls.append(("release", room))

    sender.abort.side_effect = drain
    directory.release.side_effect = release
    actor_ref = AsyncMock(side_effect=[directory, sender])
    monkeypatch.setattr(xo, "actor_ref", actor_ref)
    started = asyncio.Event()

    async def pending(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    prefill.generate.side_effect = pending
    decode.generate.side_effect = pending
    task = asyncio.create_task(actor._infer("generate", "prompt", {}, request_id="r"))
    await started.wait()
    handoff = actor._direct_transfers["r"]
    assert handoff["mode"] == mode
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    expected = [("drain", handoff["room"])] if source_published else []
    assert calls == expected + [("release", handoff["room"])]
    if source_published:
        assert actor_ref.await_args_list[-1].kwargs["uid"] == (
            "host-source" if host_source else "xavier-cross-engine-transfer-1"
        )
    prefill.abort_request.assert_awaited_once()
    decode.abort_request.assert_awaited_once()
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        {"logprobs": 0},
        {"prompt_logprobs": 0},
        {"guided_choice": ["yes", "no"]},
        {"json_schema": {"type": "object"}},
        {"response_format": {"type": "json_object"}},
        {"response_format": {"type": "json_schema", "json_schema": {"schema": {}}}},
        {"return_logprob": True},
    ],
)
async def test_cross_engine_rejects_unsupported_sampling_before_scheduling(
    router, config
):
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    with pytest.raises(ValueError, match="structured sampling or logprobs"):
        await actor._infer("generate", "prompt", config, request_id="r")
    prefill.generate.assert_not_awaited()
    decode.generate.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key", ["min_p", "presence_penalty", "frequency_penalty", "seed"]
)
@pytest.mark.parametrize("raw", [False, True])
async def test_mlx_prefill_rejects_first_token_sampling_before_scheduling(
    router, key, raw
):
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    actor._mlx_prefill = True
    parameters = {key: 0}
    with pytest.raises(ValueError, match="MLX cross-engine prefill"):
        await actor._infer(
            "generate",
            "prompt",
            {} if raw else parameters,
            **({"raw_params": parameters} if raw else {}),
            request_id="r",
        )
    prefill.generate.assert_not_awaited()
    decode.generate.assert_not_awaited()
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
@pytest.mark.parametrize("mlx_prefill", [False, True])
async def test_first_token_guard_preserves_other_routes_and_unset_parameters(
    router, mlx_prefill
):
    actor, _, _ = router
    actor._model_engine = "heterogeneous"
    actor._mlx_prefill = mlx_prefill
    actor._infer_sglang = AsyncMock(return_value="result")
    config = dict.fromkeys(
        ("min_p", "presence_penalty", "frequency_penalty", "seed"),
        None if mlx_prefill else 0,
    )
    assert await actor._infer("generate", "prompt", config, request_id="r") == "result"
    actor._infer_sglang.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_cleanup_on_disconnect(router):
    actor, prefill, decode = router
    closed = []

    async def chunks():
        try:
            yield b"first"
            yield b"second"
        finally:
            closed.append(True)

    decode.chat.return_value = chunks()
    stream = await actor._infer(
        "chat", [], {"max_tokens": 32, "stream": True}, request_id="r"
    )
    assert await anext(stream) == b"first"
    await stream.aclose()
    assert closed and not actor._request_set
    prefill.free_model_cache.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["prefill", "decode", "cancel"])
async def test_failure_releases_cache(router, failure):
    actor, prefill, decode = router
    error = asyncio.CancelledError() if failure == "cancel" else RuntimeError("failed")
    target = prefill.chat if failure == "prefill" else decode.chat
    target.side_effect = error
    with pytest.raises(type(error)):
        await actor._infer("chat", [], {"max_tokens": 32}, request_id="r")
    assert not actor._request_set
    assert not actor._prefill_load and not actor._decode_load
    prefill.free_model_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_abort_both_stages(router):
    actor, prefill, decode = router
    actor._request_set.add("r")
    assert await actor.abort_request("r") == "DONE"
    prefill.abort_request.assert_awaited_once()
    decode.abort_request.assert_awaited_once()
    assert not actor._request_set


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("backend", ["xavier", "nixl"])
@pytest.mark.parametrize("close_mode", ["local", "destroy", "abort_destroy"])
async def test_unconsumed_stream_releases_decode_slot(
    router, monkeypatch, method, engine, backend, close_mode
):
    actor, prefill, decode = router
    actor._model_engine = engine
    actor._transport_backend = backend
    actor._direct_handoff = backend == "xavier"
    actor._sglang_bootstrap["p"] = dict(host="producer", port=12345)
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=AsyncMock()))
    source = MagicMock()
    source.aclose = AsyncMock()
    serve_count = 0

    async def start_decode(*args, **kwargs):
        nonlocal serve_count
        serve_count += 1
        return source

    async def decrease(**kwargs):
        nonlocal serve_count
        serve_count -= 1

    getattr(decode, method).side_effect = start_decode
    decode.decrease_serve_count.side_effect = decrease
    config = {"stream": True}
    if close_mode == "local":
        stream = await actor._infer(method, [], config, request_id="r")
        await stream.aclose()
        await stream.aclose()
    else:
        stream = await getattr(actor, method)([], config, request_id="r")
        stream._gc_destroy = False
        stream._actor_ref = actor
        assert stream._uid in actor._generators
        if close_mode == "abort_destroy":
            await actor.abort_request("r")
        await stream.destroy()
        await stream.destroy()
        assert not actor._generators
    assert serve_count == 0
    decode.decrease_serve_count.assert_awaited_once()
    source.aclose.assert_awaited_once()
    source.__aiter__.assert_not_called()
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
async def test_destroy_logs_cleanup_failure_and_releases_slot(router, caplog):
    actor, prefill, decode = router
    source = MagicMock()
    source.aclose = AsyncMock(side_effect=RuntimeError("close failed"))
    decode.chat.return_value = source
    stream = await actor.chat([], {"stream": True}, request_id="r")
    stream._gc_destroy = False
    stream._actor_ref = actor
    await stream.destroy()
    await stream.destroy()
    source.aclose.assert_awaited_once()
    decode.decrease_serve_count.assert_awaited_once()
    assert not actor._generators and not actor._request_set
    assert "Failed to close P/D stream" in caplog.text
    assert "close failed" in caplog.text


@pytest.mark.asyncio
async def test_destroy_during_next_does_not_close_running_generator(router):
    actor, prefill, decode = router
    entered, release, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def chunks():
        entered.set()
        await release.wait()
        yield b"first"

    async def decrease(**kwargs):
        cleaned.set()

    decode.chat.return_value = chunks()
    decode.decrease_serve_count.side_effect = decrease
    stream = await actor.chat([], {"stream": True}, request_id="r")
    stream._gc_destroy = False
    stream._actor_ref = actor
    next_chunk = asyncio.create_task(anext(stream))
    await entered.wait()
    await stream.destroy()
    release.set()
    assert await next_chunk == b"first"
    await asyncio.wait_for(cleaned.wait(), 1)
    decode.decrease_serve_count.assert_awaited_once()
    assert not actor._request_set


class FakeStage(xo.StatelessActor):
    def __init__(self, wait_after_first=False):
        super().__init__()
        self._wait_after_first = wait_after_first
        self._serve_count = 0
        self._released = 0
        self._release_metadata = None

    async def get_stream_counts(self):
        return self._serve_count, self._released

    async def get_release_metadata(self):
        return self._release_metadata

    @rpc_context
    async def abort_request(self, request_id, block_duration=30):
        return "DONE"

    async def prepare_anthropic_request(self, messages, config):
        return json.dumps(
            {"messages": messages, "generate_config": config, "input_tokens": 13}
        ).encode()

    async def count_tokens(self, messages, config):
        return b"13"

    @rpc_context
    async def decrease_serve_count(self):
        await asyncio.sleep(0)
        self._serve_count -= 1
        self._released += 1
        metadata = get_current_rpc_metadata()
        self._release_metadata = (
            (metadata.correlation_id, metadata.operation_request_id)
            if metadata
            else None
        )

    @rpc_context
    async def set_unpin_handler(self, *args):
        pass

    @rpc_context
    async def free_model_cache(self, request_id):
        pass

    async def get_sglang_pd_bootstrap(self):
        return dict(host="producer", port=12345)

    @xo.generator
    @rpc_context
    async def chat(self, messages, config, **kwargs):
        if config.get("_pd_kv_transfer_params", {}).get("do_remote_decode"):
            return {"_pd_kv_transfer_params": {"do_remote_prefill": True}}
        if not config.get("stream"):
            return b"non-stream"
        self._serve_count += 1

        async def chunks():
            yield b"one"
            if self._wait_after_first:
                await asyncio.Event().wait()
            yield b"two"

        return chunks()

    generate = chat


@pytest.mark.asyncio
async def test_nested_actor_streaming():
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        p = await xo.create_actor(FakeStage, address=pool.external_address, uid="p")
        d = await xo.create_actor(FakeStage, address=pool.external_address, uid="d")
        router = await xo.create_actor(
            PDModelActor, "pd", address=pool.external_address
        )
        await router.add_prefill_actor("p", p)
        await router.add_decode_actor("d", d)
        prepared = json.loads(await router.prepare_anthropic_request([], {}))
        assert prepared == {"messages": [], "generate_config": {}, "input_tokens": 13}
        assert await router.count_tokens([], {}) == b"13"
        with pytest.raises(NotImplementedError, match="Forced tool choice"):
            await router.prepare_anthropic_request([], {"tool_choice": "required"})
        assert await router.chat([], {"stream": False}) == b"non-stream"
        stream = await router.chat([], {"stream": True})
        assert [chunk async for chunk in stream] == [b"one", b"two"]


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
async def test_nested_actor_destroys_unconsumed_stream(abort, method, engine):
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        prefill = await xo.create_actor(
            FakeStage, address=pool.external_address, uid="p"
        )
        decode = await xo.create_actor(
            FakeStage, address=pool.external_address, uid="d"
        )
        router = await xo.create_actor(
            PDModelActor,
            "pd",
            model_engine=engine,
            transport_backend="nixl",
            address=pool.external_address,
        )
        await router.add_prefill_actor("p", prefill)
        await router.add_decode_actor("d", decode)
        stream = await actor_call(
            router,
            method,
            [],
            {"stream": True},
            request_id="r",
            _rpc_correlation_id="stream-client",
        )
        stream._gc_destroy = False
        assert await decode.get_stream_counts() == (1, 0)
        if abort:
            await router.abort_request("r")
        await stream.destroy()
        await stream.destroy()
        assert await decode.get_stream_counts() == (0, 1)
        assert await decode.get_release_metadata() == ("stream-client", "r")


@pytest.mark.asyncio
async def test_aborted_prefill_does_not_start_decode(router):
    actor, prefill, decode = router
    started, finish = asyncio.Event(), asyncio.Event()

    async def wait(*args, **kwargs):
        started.set()
        await finish.wait()
        return {"_pd_kv_transfer_params": {"do_remote_prefill": True}}

    prefill.chat.side_effect = wait
    task = asyncio.create_task(actor._infer("chat", [], {}, request_id="r"))
    await started.wait()
    await actor.abort_request("r")
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    decode.chat.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["abort_request", "release_trt_pd_request"])
async def test_pd_reserves_id_while_remote_cleanup_is_pending(router, blocked):
    actor, prefill, decode = router
    actor._model_engine = "trt-llm"
    prefill.release_trt_pd_request = AsyncMock()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def pause(*args, **kwargs):
        entered.set()
        await resume.wait()
        return "DONE"

    getattr(prefill, blocked).side_effect = pause
    decode.generate.return_value = AsyncMock()
    stream = await actor._infer("generate", "old", {}, request_id="r")
    abort = asyncio.create_task(actor.abort_request("r", block_duration=0))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await asyncio.wait_for(stream.aclose(), 2)
        decode.decrease_serve_count.assert_awaited_once()
        with pytest.raises(RequestIdConflictError):
            await actor._infer("generate", "new", {}, request_id="r")
    finally:
        resume.set()
        await abort
    prefill.release_trt_pd_request.assert_awaited_once()
    assert not actor._request_set and not actor._request_owners
    decode.generate.return_value = b"done"
    assert await actor._infer("generate", "new", {}, request_id="r") == b"done"


@pytest.mark.asyncio
async def test_late_prefill_reclaims_only_its_own_handoff(router, monkeypatch):
    actor, prefill, decode = router
    peer = AsyncMock()
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=peer))
    started, finish = asyncio.Event(), asyncio.Event()

    async def run_prefill(prompt, *args, **kwargs):
        if prompt == "old":
            started.set()
            await finish.wait()
        return {
            "_pd_kv_transfer_params": {
                "do_remote_prefill": True,
                "xavier_direct": {"ticket": prompt, "rank": 0, "address": "host"},
            }
        }

    prefill.generate.side_effect = run_prefill
    old = asyncio.create_task(actor._infer("generate", "old", {}, request_id="r"))
    await started.wait()
    await actor.abort_request("r", block_duration=0)
    decode.generate.return_value = AsyncMock()
    new = await actor._infer("generate", "new", {}, request_id="r")
    try:
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await old
        decode.generate.assert_awaited_once()
        peer.abandon_direct_gpu_v1.assert_awaited_once_with("old")
        assert actor._direct_transfers["r"]["ticket"] == "new"
    finally:
        await new.aclose()
    peer.abandon_direct_gpu_v1.assert_awaited_with("new")
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
async def test_recovered_replica_replaces_stale_reference(router):
    actor, prefill, decode = router
    replacement = MagicMock()
    await actor.add_prefill_actor("p", replacement)
    assert actor.get_prefill_actor("p") is replacement
    assert actor._prefill_policy.schedule() is replacement
    assert (await actor.get_pd_info())["prefill_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [[], "invalid", 1])
async def test_invalid_config_rejected_before_inference(router, config):
    actor, prefill, decode = router
    with pytest.raises(TypeError, match="Generation config must be a dict or None"):
        await actor._infer("chat", "prompt", config)
    prefill.chat.assert_not_awaited()
    decode.chat.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_free_model_cache_engine_layout(nested):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ...model.llm.vllm.core import VLLMModel
    from ..model import ModelActor

    scheduler = Mock()
    engine = SimpleNamespace(scheduler=[scheduler])
    model = object.__new__(VLLMModel)
    model._engine = SimpleNamespace(engine=engine) if nested else engine
    actor = SimpleNamespace(_model=model)
    await ModelActor.free_model_cache(actor, "request")
    scheduler.free_seq_cache.assert_called_once_with("request")


@pytest.mark.asyncio
async def test_abort_failure_still_cleans_request(router):
    actor, prefill, decode = router
    actor._request_set.add("r")
    decode.abort_request.side_effect = RuntimeError("replica offline")
    with pytest.raises(RuntimeError, match="replica offline"):
        await actor.abort_request("r")
    assert not actor._request_set
    prefill.free_model_cache.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "generate"])
@pytest.mark.parametrize("backend", ["nixl", "xavier"])
async def test_nixl_handoff_preserves_metadata_and_decode_settings(
    router, backend, method
):
    import json

    actor, prefill, decode = router
    actor._transport_backend = backend
    actor._direct_handoff = backend == "xavier"
    transfer = {
        "do_remote_prefill": True,
        "remote_engine_id": "engine-p",
        "remote_block_ids": [[1, 2]],
        "remote_request_id": "internal-request",
        "remote_host": "10.0.0.1",
        "remote_port": 5000,
    }
    getattr(prefill, method).return_value = json.dumps(
        {"_pd_kv_transfer_params": transfer}
    ).encode()
    config = {"max_tokens": 64, "n": 1, "stream": False, "temperature": 0.7}
    await actor._infer(method, "input", config, request_id="r")
    p_config = getattr(prefill, method).call_args.args[1]
    assert p_config["n"] == p_config["max_tokens"] == 1
    assert p_config["_pd_kv_transfer_params"]["do_remote_decode"]
    d_config = getattr(decode, method).call_args.args[1]
    assert d_config == {**config, "_pd_kv_transfer_params": transfer}
    assert "_pd_kv_transfer_params" not in config
    decode.set_unpin_handler.assert_not_awaited()
    prefill.free_model_cache.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["nixl", "xavier"])
async def test_nixl_parallel_sampling_rejected_before_prefill(router, backend):
    actor, prefill, decode = router
    actor._transport_backend = backend
    actor._direct_handoff = backend == "xavier"
    with pytest.raises(ValueError, match="n=1"):
        await actor._infer("chat", [], {"n": 2})
    prefill.chat.assert_not_awaited()
    decode.chat.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{}, None, b"null", b"[]", b"{}", b"42"])
@pytest.mark.parametrize("backend", ["nixl", "xavier"])
async def test_nixl_missing_metadata_does_not_silently_recompute(
    router, backend, payload
):
    actor, prefill, decode = router
    actor._transport_backend = backend
    actor._direct_handoff = backend == "xavier"
    prefill.chat.return_value = payload
    with pytest.raises(RuntimeError, match="KV transfer metadata"):
        await actor._infer("chat", [], {})
    decode.chat.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
async def test_nixl_multiple_prefillers_and_decoders():
    actor = PDModelActor("pd", transport_backend="nixl")
    actor.address = "localhost:1234"
    prefills, decodes = [], []
    for i in range(2):
        model = MagicMock()
        model.chat = AsyncMock(
            return_value={
                "_pd_kv_transfer_params": {
                    "do_remote_prefill": True,
                    "remote_engine_id": f"p{i}",
                }
            }
        )
        prefills.append(model)
        await actor.add_prefill_actor(f"p{i}", model)
    for i in range(3):
        model = MagicMock()
        model.chat = AsyncMock(return_value=b'{"choices":[]}')
        decodes.append(model)
        await actor.add_decode_actor(f"d{i}", model)
    for i in range(6):
        await actor._infer("chat", [], {}, request_id=str(i))
    assert [p.chat.await_count for p in prefills] == [3, 3]
    for d in decodes:
        sources = {
            call.args[1]["_pd_kv_transfer_params"]["remote_engine_id"]
            for call in d.chat.call_args_list
        }
        assert sources == {"p0", "p1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["nixl", "xavier"])
async def test_nixl_stream_close_releases_decode_slot(router, backend):
    actor, prefill, decode = router
    actor._transport_backend = backend
    actor._direct_handoff = backend == "xavier"
    prefill.chat.return_value = {"_pd_kv_transfer_params": {"do_remote_prefill": True}}
    closed = []

    async def chunks():
        try:
            yield b"first"
            yield b"second"
        finally:
            closed.append(True)

    decode.chat.return_value = chunks()
    stream = await actor._infer(
        "chat", [], generate_config={"stream": True}, request_id="r"
    )
    assert await anext(stream) == b"first"
    await stream.aclose()
    assert closed == [True]
    assert not actor._request_set
    decode.decrease_serve_count.assert_awaited_once()
    prefill.free_model_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_duplicate_generation_config_rejected_before_dispatch(router):
    actor, prefill, decode = router
    with pytest.raises(TypeError, match="Generation config supplied twice"):
        await actor._infer("chat", [], {}, generate_config={})
    prefill.chat.assert_not_awaited()
    decode.chat.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["decode", "cancel", "abort_before_decode"])
@pytest.mark.parametrize("engine", ["vllm", "sglang", "mlx"])
async def test_direct_router_releases_unclaimed_handoff(
    router, monkeypatch, failure, engine
):
    actor, prefill, decode = router
    actor._direct_handoff = True
    transfer = {
        "do_remote_prefill": True,
        "xavier_direct": {"ticket": "t", "rank": 0, "address": "127.0.0.1:1234"},
    }
    if engine in ("sglang", "mlx"):
        transfer = {
            "do_remote_prefill": True,
            f"{engine}_xavier": {
                "engine": engine,
                "ticket": "t",
                "uid": "cache",
                "address": "127.0.0.1:1234",
            },
        }

    async def finish_prefill(*args, **kwargs):
        if failure == "abort_before_decode":
            actor._request_set.discard("r")
        return {"_pd_kv_transfer_params": transfer}

    prefill.chat.side_effect = finish_prefill
    decode.chat.side_effect = (
        RuntimeError("decode failed")
        if failure == "decode"
        else asyncio.CancelledError()
    )
    peer = MagicMock(abandon_direct_gpu_v1=AsyncMock(), release_handoff=AsyncMock())
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=peer))
    with pytest.raises(RuntimeError if failure == "decode" else asyncio.CancelledError):
        await actor._infer("chat", [], {}, request_id="r")
    if engine in ("sglang", "mlx"):
        peer.release_handoff.assert_awaited_once_with("t")
        peer.abandon_direct_gpu_v1.assert_not_awaited()
    else:
        peer.abandon_direct_gpu_v1.assert_awaited_once_with("t")
    assert not actor._direct_transfers and not actor._request_set
    if failure == "abort_before_decode":
        decode.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_completed_direct_request_does_not_send_abandon_rpc(router, monkeypatch):
    actor, prefill, decode = router
    prefill.chat.return_value = {
        "_pd_kv_transfer_params": {
            "do_remote_prefill": True,
            "xavier_direct": {"ticket": "t", "rank": 0, "address": "127.0.0.1:1234"},
        }
    }
    lookup = AsyncMock()
    monkeypatch.setattr(xo, "actor_ref", lookup)
    await actor._infer("chat", [], {}, request_id="r")
    lookup.assert_not_awaited()
    assert not actor._direct_transfers


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [{"ticket": ""}, {"ticket": "", "address": "gpu"}])
async def test_empty_vllm_handoff_needs_no_abandon_rpc(router, monkeypatch, handoff):
    actor, _, _ = router
    actor._request_set.add("r")
    actor._direct_transfers["r"] = handoff
    abandon = AsyncMock()
    monkeypatch.setattr(actor, "_abandon_vllm_handoff", abandon)
    await actor.free_prefill_model_cache("r")
    abandon.assert_not_awaited()
    assert not actor._request_set and not actor._direct_transfers


@pytest.mark.asyncio
async def test_completed_direct_stream_clears_handoff_without_abandon(
    router, monkeypatch
):
    actor, prefill, decode = router
    prefill.chat.return_value = {
        "_pd_kv_transfer_params": {
            "do_remote_prefill": True,
            "xavier_direct": {"ticket": "t", "rank": 0, "address": "127.0.0.1:1234"},
        }
    }

    async def chunks():
        yield b"one"
        yield b"two"

    decode.chat.return_value = chunks()
    lookup = AsyncMock()
    monkeypatch.setattr(xo, "actor_ref", lookup)
    stream = await actor._infer("chat", [], {"stream": True}, request_id="r")
    assert [chunk async for chunk in stream] == [b"one", b"two"]
    assert not actor._direct_transfers and not actor._request_set
    lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_empty_decode_stream_waits_for_prefill_and_propagates_failure(
    router, failure
):
    actor, prefill, decode = router
    actor._model_engine = "sglang"
    actor._transport_backend = "nixl"
    actor._sglang_bootstrap["p"] = dict(host="producer", port=12345)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def produce(*args, **kwargs):
        entered.set()
        await finish.wait()
        if failure:
            raise RuntimeError("late prefill failure")
        return {}

    async def empty():
        if False:
            yield b"unused"

    prefill.generate.side_effect = produce
    decode.generate.return_value = empty()
    stream = await actor._infer("generate", "prompt", {"stream": True}, request_id="r")
    task = asyncio.create_task(anext(stream))
    await entered.wait()
    await asyncio.sleep(0)
    assert not task.done()
    finish.set()
    with pytest.raises(RuntimeError if failure else StopAsyncIteration):
        await task
    decode.decrease_serve_count.assert_awaited_once()
    assert not actor._request_set and not actor._direct_transfers
    if failure:
        prefill.abort_request.assert_awaited_once()
        decode.abort_request.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["xavier", "nixl"])
@pytest.mark.parametrize("finish_together", [False, True])
async def test_prefill_failure_closes_already_returned_decode_stream(
    router, monkeypatch, backend, finish_together
):
    actor, prefill, decode = router
    actor._model_engine = "sglang"
    actor._transport_backend = backend
    actor._sglang_bootstrap["p"] = dict(host="producer", port=12345)
    directory = SimpleNamespace(release=AsyncMock())
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=directory))
    decoded, release_prefill = asyncio.Event(), asyncio.Event()
    stream = MagicMock()
    stream.aclose = AsyncMock()
    serve_count = 0

    async def decrease(**kwargs):
        nonlocal serve_count
        serve_count -= 1

    async def produce(*args, **kwargs):
        await decoded.wait()
        if not finish_together:
            await release_prefill.wait()
        raise RuntimeError("prefill failed after decode stream return")

    async def decode_stream(*args, **kwargs):
        nonlocal serve_count
        serve_count += 1
        decoded.set()
        return stream

    prefill.generate.side_effect = produce
    decode.generate.side_effect = decode_stream
    decode.decrease_serve_count.side_effect = decrease
    task = asyncio.create_task(
        actor._infer("generate", "prompt", {"stream": True}, request_id="r")
    )
    await decoded.wait()
    if not finish_together:
        # Let the router acquire the returned stream and then fail prefill on
        # the first iteration, covering both ownership handoff windows.
        returned = await task
        task = asyncio.create_task(anext(returned))
        release_prefill.set()
    with pytest.raises(RuntimeError, match="prefill failed"):
        await task
    assert serve_count == 0
    stream.aclose.assert_awaited_once()
    decode.decrease_serve_count.assert_awaited_once()
    prefill.abort_request.assert_awaited_once()
    decode.abort_request.assert_awaited_once()
    assert not actor._request_set and not actor._direct_transfers


async def _recover_trt_prefill(actor, prefill):
    from ..supervisor import SupervisorActor
    from ..worker import WorkerActor

    supervisor = SupervisorActor()
    supervisor._pd_model_mapping = {"pd": actor}
    supervisor._pd_roles = {"pd": {0: "prefill"}}
    worker = MagicMock(_control_fence=None)
    worker.get_supervisor_ref = AsyncMock(return_value=supervisor)
    worker.launch_builtin_model = AsyncMock(return_value="replacement:1234")
    worker.wait_for_load = AsyncMock()
    replacement = MagicMock(
        generate=AsyncMock(return_value=prefill.generate.return_value),
        abort_request=AsyncMock(return_value="DONE"),
    )
    worker._model_uid_to_model = {"pd-rep0": replacement}
    await WorkerActor.recover_model(
        worker,
        dict(
            model_uid="pd-rep0",
            model_engine="TRT-LLM",
            _xavier_cache_config=dict(
                role="prefill", heterogeneous=True, rank=1, address="host", uid="cache"
            ),
        ),
    )
    assert actor.get_prefill_actor("pd-rep0") is replacement
    return replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("recovered", [False, True])
async def test_cross_engine_router_releases_trt_source_owner(
    router, monkeypatch, failed, recovered
):
    monkeypatch.setattr("xinference.core.pd_model.XINFERENCE_PD_LOAD_ROUTING", True)
    transfer = AsyncMock()
    transfer.source.return_value = {"address": "host", "uid": "source"}
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=transfer))
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    await actor.remove_prefill_actor("p")
    await actor.add_prefill_actor("pd-rep0", prefill, model_engine="TRT-LLM")
    if recovered:
        prefill = await _recover_trt_prefill(actor, prefill)
    prefill.release_trt_pd_request = AsyncMock()
    if failed:
        decode.generate.side_effect = RuntimeError("transfer failed")
        with pytest.raises(RuntimeError, match="transfer failed"):
            await actor._infer("generate", "prompt", {}, request_id="trt")
    else:
        await actor._infer("generate", "prompt", {}, request_id="trt")
    prefill.release_trt_pd_request.assert_awaited_once()
    assert prefill.release_trt_pd_request.call_args.args == ("trt",)
    assert not actor._pd_load
    assert not actor._trt_prefill_requests and not actor._request_set


@pytest.mark.asyncio
async def test_late_unpin_cannot_release_reused_trt_request(router):
    actor, prefill, decode = router
    actor._model_engine = "trt-llm"
    prefill.release_trt_pd_request = AsyncMock()

    async def chunks():
        yield b"chunk"

    async def start():
        decode.generate.return_value = chunks()
        return await actor._infer(
            "generate", "prompt", {"stream": True}, request_id="r"
        )

    old = await start()
    await actor.abort_request("r", block_duration=0)
    new = await start()
    try:
        await old.aclose()
        await actor.free_prefill_model_cache("r")
        prefill.release_trt_pd_request.assert_awaited_once()
        assert "r" in actor._request_set
        assert await anext(new) == b"chunk"
        await actor.__pre_destroy__()
        assert prefill.release_trt_pd_request.await_count == 2
        assert not actor._request_set and not actor._request_owners
    finally:
        await new.aclose()
    assert prefill.release_trt_pd_request.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("recovered", [False, True])
@pytest.mark.parametrize("finish", [False, True])
async def test_late_stream_cleanup_preserves_reused_pd_request(
    router, monkeypatch, recovered, finish
):
    monkeypatch.setattr("xinference.core.pd_model.XINFERENCE_PD_LOAD_ROUTING", True)
    directory = AsyncMock()
    directory.source.return_value = None
    monkeypatch.setattr(xo, "actor_ref", AsyncMock(return_value=directory))
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    await actor.remove_prefill_actor("p")
    await actor.add_prefill_actor("pd-rep0", prefill, model_engine="TRT-LLM")
    prefill.release_trt_pd_request = AsyncMock()

    async def chunks():
        yield b"first"
        yield b"last"

    async def start():
        decode.generate.return_value = chunks()
        stream = await actor.generate("prompt", {"stream": True}, request_id="r")
        stream._actor_ref = actor
        stream._gc_destroy = False
        assert await anext(stream) == b"first"
        return stream

    old = await start()
    await actor.abort_request("r", block_duration=0)
    prefill.release_trt_pd_request.assert_awaited_once()
    if recovered:
        prefill = await _recover_trt_prefill(actor, prefill)
        prefill.release_trt_pd_request = AsyncMock()
    prefill.release_trt_pd_request.reset_mock()
    decode.abort_request.reset_mock()
    new = await start()
    handoff = actor._direct_transfers["r"]
    try:
        # The old SSE response may disconnect after an explicit zero-block abort.
        assert await actor.abort_request("r", stream_uid=old._uid) == "NO_OP"
        if finish:
            assert [chunk async for chunk in old] == [b"last"]
        else:
            await old.destroy()
        await actor.free_prefill_model_cache("r")
        decode.decrease_serve_count.assert_awaited_once()
        decode.abort_request.assert_not_awaited()
        prefill.release_trt_pd_request.assert_not_awaited()
        assert actor._direct_transfers["r"] is handoff
        assert actor._pd_load["r"] == (prefill, decode, 0)
        assert not actor._prefill_load and actor._decode_load == {decode: 1}
        with pytest.raises(RequestIdConflictError):
            await actor._infer("generate", "duplicate", {}, request_id="r")
    finally:
        await new.destroy()
    prefill.release_trt_pd_request.assert_awaited_once()
    assert decode.decrease_serve_count.await_count == 2
    assert not actor._request_set and not actor._trt_prefill_requests
    assert not actor._pd_load and not actor._direct_transfers
    assert not actor._prefill_load and not actor._decode_load


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported", [False, True])
async def test_reasoning_budget_preflight_checks_all_decoders(router, unsupported):
    actor, prefill, decode = router
    config = {
        "chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 1024},
        "max_tokens": 2048,
    }
    decode.prepare_reasoning_request = AsyncMock(
        return_value={**config, "thinking_token_budget": 1024}
    )
    other = MagicMock()
    error = {"error": {"status": 501, "message": "unsupported budget"}}
    other.prepare_reasoning_request = AsyncMock(
        return_value=json.dumps(error if unsupported else config).encode()
    )
    await actor.add_decode_actor("d2", other)
    result = await actor.prepare_reasoning_request(config)
    assert result == (error if unsupported else config)
    decode_config = {
        **config,
        "_pd_kv_transfer_params": {"do_remote_prefill": True},
    }
    decode.prepare_reasoning_request.assert_awaited_once_with(decode_config)
    other.prepare_reasoning_request.assert_awaited_once_with(decode_config)
    assert "thinking_token_budget" not in config
    assert "_pd_kv_transfer_params" not in config


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [True, False])
async def test_reasoning_capability_requires_all_decoders(router, supported):
    actor, _, decode = router
    decode.get_reasoning_capabilities = AsyncMock(
        return_value=b'{"supports_thinking_budget": true}'
    )
    second = SimpleNamespace(
        get_reasoning_capabilities=AsyncMock(
            return_value={"supports_thinking_budget": supported}
        )
    )
    await actor.add_decode_actor("d2", second)
    assert await actor.get_reasoning_capabilities() == {
        "supports_thinking_budget": supported
    }
    assert decode.get_reasoning_capabilities.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefill_support,decode_support", [(True, True), (False, True), (True, False)]
)
async def test_priority_capability_requires_both_stages(
    router, prefill_support, decode_support
):
    actor, prefill, decode = router
    prefill.supports_chat_priority = AsyncMock(return_value=prefill_support)
    decode.supports_chat_priority = AsyncMock(return_value=decode_support)
    supported = await actor_call(
        actor, "supports_chat_priority", _rpc_correlation_id="describe-model"
    )
    assert supported is (prefill_support and decode_support)

    await actor.remove_decode_actor("d")
    assert not await actor.supports_chat_priority()


@pytest.mark.asyncio
async def test_priority_capability_is_unavailable_if_pd_replicas_change(router):
    actor, prefill, decode = router
    prefill.supports_chat_priority = AsyncMock(return_value=True)

    async def supports_chat_priority():
        await actor.remove_decode_actor("d")
        return True

    decode.supports_chat_priority = AsyncMock(side_effect=supports_chat_priority)
    assert not await actor.supports_chat_priority()
    decode.supports_chat_priority.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config,detail",
    [
        ({"n": 2}, "PD KV handoff currently requires n=1"),
        (
            {"min_p": 0},
            "MLX cross-engine prefill does not support min_p, presence_penalty, frequency_penalty or seed",
        ),
        (
            {"logprobs": True},
            "Cross-engine PD does not yet transfer structured sampling or logprobs",
        ),
    ],
)
async def test_pd_request_validators_raise_client_errors(router, config, detail):
    actor, prefill, decode = router
    actor._model_engine = "heterogeneous"
    actor._mlx_prefill = True
    with pytest.raises(InvalidModelRequestError) as exc:
        await actor._infer("generate", "prompt", config)
    assert exc.value.client_message == detail
    prefill.generate.assert_not_awaited()
    decode.generate.assert_not_awaited()
    assert not actor._request_set


@pytest.mark.asyncio
async def test_sglang_releases_pressure_before_decode_completes(router, monkeypatch):
    monkeypatch.setattr("xinference.core.pd_model.XINFERENCE_PD_LOAD_ROUTING", True)
    actor, prefill, decode = router
    actor._model_engine = "sglang"
    decode_started = asyncio.Event()
    prefill_finished = asyncio.Event()

    async def run_prefill(*args, **kwargs):
        await decode_started.wait()
        assert actor._pd_load["r"] == (prefill, decode, 1)
        prefill_finished.set()
        return {}

    async def run_decode(*args, **kwargs):
        decode_started.set()
        await prefill_finished.wait()
        assert actor._pd_load["r"] == (prefill, decode, 0)
        return {"choices": []}

    prefill.generate.side_effect = run_prefill
    decode.generate.side_effect = run_decode
    await asyncio.wait_for(
        actor._infer("generate", "prompt", {"max_tokens": 32}, request_id="r"), 2
    )
    assert not actor._pd_load


@pytest.mark.asyncio
async def test_role_pressure_is_independent_and_cleared_on_release(monkeypatch):
    monkeypatch.setattr("xinference.core.pd_model.XINFERENCE_PD_LOAD_ROUTING", True)

    class NoScan(dict):
        def values(self):
            pytest.fail("replica selection scanned the live requests")

    router = PDModelActor("pair")
    router._pd_load = NoScan()
    router._prefill_replicas = {"a": "p1", "b": "p2"}
    router._decode_replicas = {"c": "d1", "d": "d2"}
    router._prefill_policy = RoundRobinSchedulingPolicy(["p1", "p2"])
    router._decode_policy = RoundRobinSchedulingPolicy(["d1", "d2"])
    router._request_set.update(["a", "b", "c"])
    router._record_pair("a", "p1", "d2")
    router._record_pair("b", "p2", "d2")
    router._record_pair("c", "p1", "d1")
    assert router._select_pair() == ("p2", "d1")
    router._prefill_done("a", "p1", "d2")
    router._prefill_done("c", "p1", "d1")
    assert router._select_pair() == ("p1", "d1")
    for name in ["a", "b", "c"]:
        await router.free_prefill_model_cache(name)
    assert not router._pd_load
    assert not router._prefill_load and not router._decode_load


@pytest.mark.asyncio
async def test_pd_load_tracks_draining_actors_across_replacement(monkeypatch):
    monkeypatch.setattr("xinference.core.pd_model.XINFERENCE_PD_LOAD_ROUTING", True)
    router = PDModelActor("pd")
    p = xo.ActorRef("host:1", "p")
    d = xo.ActorRef("host:2", "d")
    await router.add_prefill_actor("p", p)
    await router.add_decode_actor("d", d)
    old = router._start_request("old")
    router._record_pair("old", p, d)

    # A replacement can reuse a replica UID while the old prefill is draining.
    replacement = xo.ActorRef("host:3", "p")
    other = xo.ActorRef("host:4", "other-d")
    await router.add_prefill_actor("p", replacement)
    await router.add_prefill_actor("other-p", xo.ActorRef("host:5", "other-p"))
    await router.add_decode_actor("other-d", other)
    assert router._select_pair() == (replacement, other)

    current = router._start_request("current")
    router._record_pair("current", replacement, d)
    await router._finish_request("old", old)
    assert router._prefill_load == {replacement: 1}
    assert router._decode_load == {d: 1}
    router._prefill_done("current", replacement, d)
    router._prefill_done("current", replacement, d)
    assert not router._prefill_load
    assert router._decode_load == {d: 1}
    await router._finish_request("current", current)
    assert not router._prefill_load and not router._decode_load
