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
"""SDPA selection, mask compatibility and continuation retries."""

import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from transformers.cache_utils import DynamicCache

from .. import prefill_sdpa as sdpa
from ._prefill_utils import _config, _continuation_engine, _make_model, _mistral_config

# CI pins transformers 4.57 for some jobs; the chunked path falls back to step
# batching there, so these tests only make sense on transformers >= 5.
if not (
    hasattr(DynamicCache, "get_mask_sizes")
    and hasattr(DynamicCache, "get_query_offset")
):
    pytest.skip(
        "chunked prefill requires the transformers >= 5 layer-based Cache API",
        allow_module_level=True,
    )


@pytest.mark.parametrize("kind", ["full", "sliding", "hybrid"])
def test_prefill_sdpa_scope(monkeypatch, tmp_path, kind):
    from ..prefill_sdpa import (
        _MIN_HYBRID_SDPA_PREFILL_TOKENS,
        MIN_SDPA_PREFILL_TOKENS,
        _PrefillSDPA,
    )

    window = _mistral_config()
    window.sliding_window = 4096
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(),
        hybrid=kind == "hybrid",
        sliding=kind == "sliding",
        mistral_config=window,
    )
    engine = model._chunked_engine
    n = _MIN_HYBRID_SDPA_PREFILL_TOKENS if kind == "hybrid" else MIN_SDPA_PREFILL_TOKENS
    cuda = torch.backends.cuda
    monkeypatch.setattr(
        cuda, "is_flash_attention_available", lambda: False, raising=False
    )
    monkeypatch.setattr(cuda, "mem_efficient_sdp_enabled", lambda: True)
    monkeypatch.setattr(cuda, "flash_sdp_enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(torch, "_fused_sdp_choice", lambda: None, raising=False)
    monkeypatch.setattr(model._model.config, "_attn_implementation", "sdpa")

    def enabled(*lengths, past=0):
        mode = sdpa.prefill_context(
            engine._model,
            engine.traits,
            engine._input_device,
            [range(i) for i in lengths],
            max(lengths),
            past,
        )
        return isinstance(mode, _PrefillSDPA)

    assert not enabled(n)  # CPU
    engine._input_device = torch.device("cuda")
    assert enabled(n)
    assert enabled(n, n)
    assert not enabled(n - 1)
    assert not enabled(1, past=n)
    assert not enabled(n, past=1)
    assert not enabled(n, n - 1)
    if kind == "sliding":
        assert enabled(window.sliding_window - 1)
        assert not enabled(window.sliding_window)
        assert not enabled(window.sliding_window + 1)
        # One full layer is enough to benefit in a mixed stack.
        with monkeypatch.context() as patch:
            patch.setattr(engine.traits.layers[-1], "sliding_window", None)
            assert enabled(window.sliding_window + 1)
    with monkeypatch.context() as patch:
        for layer in engine.traits.layers:
            if layer.attention:
                patch.setattr(
                    layer, "num_heads", model._model.config.num_attention_heads
                )
        assert not enabled(n)
    for obj, name, value in (
        (model._model.config, "_attn_implementation", "eager"),
        (cuda, "is_flash_attention_available", lambda: True),
        (cuda, "is_flash_attention_available", None),
        (cuda, "mem_efficient_sdp_enabled", lambda: False),
        (torch, "_fused_sdp_choice", None),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, value)
            assert not enabled(n)

    # The processor-backed Qwen models carry a separate text configuration.
    engine._model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            _attn_implementation="eager", text_config=model._model.config
        )
    )
    assert enabled(n)
    monkeypatch.setattr(cuda, "is_flash_attention_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert enabled(n)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(cuda, "flash_sdp_enabled", lambda: False)
    assert enabled(n)
    monkeypatch.delattr(torch, "_fused_sdp_choice")
    assert not enabled(n)


class _CaptureSDPA(torch.overrides.TorchFunctionMode):
    """Observe what reaches SDPA after the prefill mode has dispatched."""

    def __init__(self):
        self.calls = []
        self.repeats = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention:
            self.calls.append((args[1], args[2], kwargs.get("enable_gqa", False)))
        elif func is torch.Tensor.repeat_interleave:
            self.repeats += 1
        return func(*args, **kwargs)


@pytest.mark.parametrize(
    "dtype,q_heads,kv_heads,head_dim",
    [
        (torch.float16, 9, 3, 64),  # SmolLM2
        (torch.bfloat16, 8, 2, 256),  # Qwen3.5-0.8B
        (torch.bfloat16, 24, 4, 256),  # Qwen3.8-27B
        (torch.float16, 8, 1, 128),  # multi-query attention
    ],
)
def test_prefill_sdpa_expands_only_temporary_kv(
    monkeypatch, dtype, q_heads, kv_heads, head_dim
):
    from ..prefill_sdpa import _PrefillSDPA

    backend = torch.backends.cuda.SDPBackend
    probes = []

    def choose(q, k, v, **kwargs):
        probes.append((k.shape[1], kwargs["enable_gqa"], k.stride(1) == 0))
        return (
            int(backend.MATH) if kwargs["enable_gqa"] else backend.EFFICIENT_ATTENTION
        )

    monkeypatch.setattr(_PrefillSDPA, "supports_device", lambda device: True)
    monkeypatch.setattr(torch, "_fused_sdp_choice", choose, raising=False)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    generator = torch.Generator().manual_seed(5)
    q, k, v = [
        torch.randn(2, heads, 8, head_dim, generator=generator).to(dtype)
        for heads in (q_heads, kv_heads, kv_heads)
    ]
    original = k.clone(), v.clone()
    # An explicit head mapping also checks ordering and the custom scale.
    heads = [i // (q_heads // kv_heads) for i in range(q_heads)]
    expected = sdpa(q, k[:, heads], v[:, heads], is_causal=True, scale=0.7)
    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        _CaptureSDPA() as capture,
        _PrefillSDPA(),
    ):
        # A concurrent forward on another thread must keep native dispatch.
        worker.submit(sdpa, q, k, v, enable_gqa=True, is_causal=True).result()
        assert not probes
        actual = sdpa(q, k, v, enable_gqa=True, is_causal=True, scale=0.7)
    torch.testing.assert_close(actual, expected)
    assert probes == [
        (kv_heads, True, False),
        (q_heads, False, True),
        (q_heads, False, False),
    ]
    [(actual_k, actual_v, gqa)] = capture.calls
    assert gqa is False
    assert torch.equal(actual_k, k[:, heads]) and torch.equal(actual_v, v[:, heads])
    assert torch.equal(k, original[0]) and torch.equal(v, original[1])


@pytest.mark.parametrize(
    "dispatch", ["flash", "math", "unsupported", "unknown", "error", "layout"]
)
def test_prefill_sdpa_keeps_native_dispatch(monkeypatch, dispatch):
    from ..prefill_sdpa import _PrefillSDPA

    backend = torch.backends.cuda.SDPBackend
    probes = []

    def choose(q, k, v, **kwargs):
        probes.append(kwargs["enable_gqa"])
        if dispatch == "unsupported":
            raise TypeError("unknown keyword enable_gqa")
        if dispatch == "unknown":
            return object()
        if dispatch == "error" and not kwargs["enable_gqa"]:
            raise RuntimeError("no supported kernel")
        if dispatch == "layout" and k.stride(1) == 0:
            return int(backend.EFFICIENT_ATTENTION)
        return int(backend.FLASH_ATTENTION if dispatch == "flash" else backend.MATH)

    monkeypatch.setattr(_PrefillSDPA, "supports_device", lambda device: True)
    monkeypatch.setattr(torch, "_fused_sdp_choice", choose, raising=False)
    q = torch.randn(1, 4, 8, 16).half()
    k, v = q[:, :2], q[:, 2:]
    sdpa = torch.nn.functional.scaled_dot_product_attention
    kwargs = dict(enable_gqa=True, is_causal=True)
    expected = sdpa(q, k, v, **kwargs)
    with _PrefillSDPA():
        sdpa(q, k, v, enable_gqa=True, attn_mask=torch.ones(8, 8, dtype=torch.bool))
        sdpa(q, k, v, enable_gqa=True, is_causal=False)
        sdpa(q, q, q, is_causal=True)
        sdpa(q.float(), k.float(), v.float(), **kwargs)
        assert not probes
    with _CaptureSDPA() as capture, _PrefillSDPA():
        actual = sdpa(q, k, v, **kwargs)
    if dispatch == "layout":
        assert probes == [True, False, False]
        assert capture.repeats == 2
    else:
        assert probes == ([True, False] if dispatch in ("math", "error") else [True])
        assert capture.repeats == 0
    [(actual_k, actual_v, gqa)] = capture.calls
    assert actual_k is k and actual_v is v and gqa is True
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("fatal", [False, True])
def test_prefill_sdpa_launch_failure(monkeypatch, fatal):
    from ..prefill_sdpa import _PrefillSDPA

    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    class RejectExpanded(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is sdpa:
                calls.append(kwargs["enable_gqa"])
                if not calls[-1]:
                    if fatal:
                        raise RuntimeError("CUDA error: illegal memory access")
                    raise RuntimeError("No kernel found to launch!")
            return func(*args, **kwargs)

    q = torch.randn(1, 4, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    mode = _PrefillSDPA()
    monkeypatch.setattr(mode, "_efficient_inputs", lambda *a, **kw: (q, q, q))
    expected = sdpa(q, k, k, enable_gqa=True, is_causal=True)
    with RejectExpanded(), mode:
        if fatal:
            with pytest.raises(RuntimeError, match="illegal memory"):
                sdpa(q, k, k, enable_gqa=True, is_causal=True)
            assert calls == [False]
        else:
            actual = sdpa(q, k, k, enable_gqa=True, is_causal=True)
            assert calls == [False, True]
            torch.testing.assert_close(actual, expected)


def test_prefill_sdpa_guards_actual_layer(monkeypatch):
    from ..prefill_sdpa import _PrefillSDPA

    def fail(*args, **kwargs):
        pytest.fail("ineligible QKV reached the backend selector")

    monkeypatch.setattr(torch, "_fused_sdp_choice", fail, raising=False)
    q = torch.empty(1, 4, 8, 16, dtype=torch.float16)
    k, v = q[:, :2], q[:, 2:]
    probe = _PrefillSDPA._efficient_inputs
    assert probe(q, k, v) is None  # A CPU layer in a model with CUDA inputs.
    monkeypatch.setattr(_PrefillSDPA, "supports_device", lambda device: True)
    assert probe(q, k.float(), v) is None
    assert probe(q, k, v.bfloat16()) is None
    assert probe(q, k.to("meta"), v) is None
    assert probe(q, k, v.to("meta")) is None
    assert probe(q, k[:, :, :-1], v[:, :, :-1]) is None


def test_prefill_sdpa_does_not_hide_oom(monkeypatch):
    from ..prefill_sdpa import _PrefillSDPA

    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("out of memory")

    monkeypatch.setattr(_PrefillSDPA, "supports_device", lambda device: True)
    monkeypatch.setattr(torch, "_fused_sdp_choice", fail, raising=False)
    q = torch.empty(1, 4, 8, 16, dtype=torch.float16)
    with pytest.raises(torch.cuda.OutOfMemoryError), _PrefillSDPA():
        torch.nn.functional.scaled_dot_product_attention(
            q, q[:, :2], q[:, 2:], is_causal=True, enable_gqa=True
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefill_sdpa_cuda_forward(monkeypatch, tmp_path):
    """Exercise the engine and the real selector, including on Flash builds."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not callable(getattr(torch, "_fused_sdp_choice", None)):
        pytest.skip("torch has no SDPA selector")
    torch.manual_seed(7)
    model = _make_model(monkeypatch, tmp_path, _config())
    model._model.half().cuda()
    engine = model._chunked_engine
    assert engine.probe(), engine.disabled_reason
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 64)
    tokens = list(range(64))
    cache = engine.pool.create("cuda-prefill")
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        q = torch.empty(1, 4, 64, 8, device="cuda", dtype=torch.float16)
        params = torch.backends.cuda.SDPAParams(q, q, q, None, 0.0, True, False)
        if not torch.backends.cuda.can_use_efficient_attention(params):
            pytest.skip("efficient attention unavailable for this CUDA device")
        reference = engine._raw_forward_logits(tokens)
        with _CaptureSDPA() as capture:
            logits = engine._forward_arrays([cache], [tokens])
    assert len(capture.calls) == 2
    for i, (k, v, gqa) in enumerate(capture.calls):
        assert not gqa and k.shape[1] == v.shape[1] == 4
        stored_k, stored_v = cache.attention_state(i)
        assert stored_k.shape[1] == stored_v.shape[1] == 2
    torch.testing.assert_close(logits, reference, atol=0.01, rtol=0.01)


@pytest.mark.parametrize(
    "failure",
    [
        "disabled",
        "unsupported",
        "missing",
        "signature",
        "layout",
        "oom",
        "schema",
        "no_kernel",
        "cuda_error",
    ],
)
def test_efficient_continuation_compatibility(monkeypatch, failure):
    from ..prefill_sdpa import ContinuationUnavailable, _efficient_continuation

    cuda = torch.backends.cuda
    monkeypatch.setattr(
        cuda, "mem_efficient_sdp_enabled", lambda: failure != "disabled", raising=False
    )
    monkeypatch.setattr(cuda, "SDPAParams", lambda *args: args, raising=False)
    monkeypatch.setattr(
        cuda,
        "can_use_efficient_attention",
        lambda params: failure != "unsupported",
        raising=False,
    )
    calls = []

    def op(*args, **kwargs):
        calls.append(kwargs)
        if failure == "schema":
            raise RuntimeError(
                "Unknown keyword for aten::_efficient_attention_forward. Schema: ..."
            )
        if failure == "no_kernel":
            raise RuntimeError("No kernel found to launch!")
        if failure == "cuda_error":
            raise RuntimeError("CUDA error: illegal memory access")
        if failure == "oom":
            raise torch.cuda.OutOfMemoryError("injected")
        if failure == "layout":
            return (args[0].transpose(1, 2),)
        raise TypeError("unexpected argument")

    packet = types.SimpleNamespace()
    if failure != "missing":
        packet.default = op
    monkeypatch.setattr(
        torch.ops.aten, "_efficient_attention_forward", packet, raising=False
    )
    q = torch.randn(1, 2, 3, 8, dtype=torch.float16)
    k = torch.randn(1, 2, 9, 8, dtype=torch.float16)
    mask = types.SimpleNamespace(variant=2)
    error = {"oom": torch.cuda.OutOfMemoryError, "cuda_error": RuntimeError}.get(
        failure, ContinuationUnavailable
    )
    with torch.inference_mode(), pytest.raises(error) as exc:
        _efficient_continuation(q, k, k, attn_mask=mask)
    assert type(exc.value) is error
    assert len(calls) == int(failure not in ("disabled", "unsupported", "missing"))


def _instrument_continuation(monkeypatch):
    # Allow these tests to inject failures via hooks and use CPU SDPA.
    monkeypatch.setattr(sdpa, "standard_decoder", lambda model: True)
    monkeypatch.setattr(sdpa, "can_share_kv", lambda model: True)
    monkeypatch.setattr(sdpa, "supports_continuation_bias", lambda *args: True)


def test_continuation_kernel_fallback_is_per_batch(monkeypatch):
    pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    _instrument_continuation(monkeypatch)
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    assert engine.probe() and engine._continuation_mask is not None
    tokens = list(range(3, 25))
    cache = engine.pool.create("retry")
    cache.reserve(len(tokens))
    engine._forward_arrays([cache], [tokens[:6]])
    ranks = []

    def reject_once(model, args, kw, out):
        ranks.append(kw["attention_mask"].ndim)
        if len(ranks) == 1:
            raise sdpa.ContinuationUnavailable("unsupported batch shape")

    with engine._model.register_forward_hook(reject_once, with_kwargs=True):
        engine._forward_arrays([cache], [tokens[6:12]])
        result = engine._forward_arrays([cache], [tokens[12:]])
    assert ranks == [4, 2, 4]
    assert cache.length == len(tokens)
    torch.testing.assert_close(result, engine._raw_forward_logits(tokens))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_linux_continuation_leaves_other_thread_on_flash(monkeypatch):
    import sys
    from threading import Event

    from ..prefill_sdpa import _lower_right_mask_type

    cuda = torch.backends.cuda
    if (
        sys.platform != "linux"
        or not getattr(cuda, "is_flash_attention_available", lambda: False)()
    ):
        pytest.skip("requires Linux CUDA with Flash")
    pytest.importorskip("torch.nn.attention.bias")
    q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 4, 192, 64, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    try:
        params = cuda.SDPAParams(q, k, v, None, 0.0, False, False)
        op = torch.ops.aten._efficient_attention_forward.default
        eligible = cuda.can_use_efficient_attention(params)
    except (AttributeError, TypeError):
        pytest.skip("requires the efficient attention API")
    if not eligible:
        pytest.skip("efficient attention unavailable")
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def peer_uses_flash():
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            sdpa(q, q, q, is_causal=True)
        return any("flash_attention" in event.key for event in profile.key_averages())

    if not peer_uses_flash():
        pytest.skip("the peer request does not select Flash on this system")
    mask = _lower_right_mask_type()(64, 192)
    dense = torch.ones(64, 192, device=q.device, dtype=torch.bool).tril_(128)
    expected = sdpa(q, k, v, attn_mask=dense, scale=0.2)
    entered, resume = Event(), Event()

    def paused(*args, **kwargs):
        entered.set()
        assert resume.wait(30)
        return op(*args, **kwargs)

    @torch.inference_mode()
    def continuation():
        return sdpa(q, k, v, attn_mask=mask, scale=0.2)

    monkeypatch.setattr(torch.ops.aten._efficient_attention_forward, "default", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(continuation)
        try:
            assert entered.wait(30)
            assert cuda.flash_sdp_enabled()
            assert peer_uses_flash()
        finally:
            resume.set()
        torch.testing.assert_close(
            future.result(timeout=30), expected, atol=0.005, rtol=0.005
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_continuation_respects_math_priority():
    import inspect

    from ..prefill_sdpa import ContinuationUnavailable, _lower_right_mask_type

    attention = pytest.importorskip("torch.nn.attention")
    if "set_priority" not in inspect.signature(attention.sdpa_kernel).parameters:
        pytest.skip("requires SDPA priority support")
    pytest.importorskip("torch.nn.attention.bias")
    backend = attention.SDPBackend
    q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 4, 192, 64, device="cuda", dtype=q.dtype)
    with (
        torch.inference_mode(),
        attention.sdpa_kernel(
            [backend.MATH, backend.EFFICIENT_ATTENTION], set_priority=True
        ),
    ):
        with pytest.raises(ContinuationUnavailable):
            torch.nn.functional.scaled_dot_product_attention(
                q, k, k, attn_mask=_lower_right_mask_type()(64, 192)
            )


@pytest.mark.parametrize("fatal", [False, True])
def test_continuation_causal_bias_failure(monkeypatch, fatal):
    bias = pytest.importorskip("torch.nn.attention.bias")
    monkeypatch.setattr(sdpa, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setattr(sdpa, "_uses_masked_efficient_attention", lambda *args: True)

    def fail(*args, **kwargs):
        if fatal:
            raise torch.cuda.OutOfMemoryError("injected")
        raise RuntimeError("No kernel found to launch!")

    monkeypatch.setattr(bias.CausalBias, "__torch_function__", classmethod(fail))
    mask = sdpa._lower_right_mask_type()(5, 12)
    q = types.SimpleNamespace(shape=(1, 2, 5, 8), is_cuda=True)
    k = types.SimpleNamespace(shape=(1, 2, 12, 8), is_cuda=True)
    error = torch.cuda.OutOfMemoryError if fatal else sdpa.ContinuationUnavailable
    with pytest.raises(error):
        type(mask).__torch_function__(
            torch.nn.functional.scaled_dot_product_attention,
            (type(mask),),
            (q, k, k),
            {"attn_mask": mask},
        )


def test_lower_right_symbolic_tensor():
    pytest.importorskip("torch.nn.attention.bias")
    from ..prefill_sdpa import _lower_right_mask_type

    mask = _lower_right_mask_type()(5, 12)
    assert mask.to(torch.device("cpu"), non_blocking=True) is mask
    with pytest.raises(NotImplementedError):
        mask.to(torch.float32)
    assert mask.shape == (1, 1, 5, 12) and mask.ndim == 4
    assert mask.as_subclass(torch.Tensor).untyped_storage().nbytes() == 0
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 4, 12, 8)
    v = torch.randn_like(k)
    dense = torch.ones(5, 12, dtype=torch.bool).tril_(diagonal=7)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    torch.testing.assert_close(
        sdpa(q, k, v, attn_mask=mask), sdpa(q, k, v, attn_mask=dense)
    )
    with pytest.raises(NotImplementedError, match="direct SDPA"):
        sdpa(q, k[:, :, :-1], v[:, :, :-1], attn_mask=mask)


@pytest.mark.parametrize("kind", ["lfm2", "llama"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_continuation_decoders(monkeypatch, kind, device):
    bias = pytest.importorskip("torch.nn.attention.bias")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(17)
    engine = _continuation_engine(kind)
    if device == "cuda":
        engine._model.half().cuda()
    else:
        monkeypatch.setattr(sdpa, "supports_continuation_bias", lambda *args: True)
    assert engine.probe(), engine.disabled_reason
    assert engine._continuation_mask is not None
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    ids = [list(range(3, 22)), list(range(22, 41))]
    requests = [object(), object()]
    caches = [engine.pool.create(r) for r in requests]
    for c in caches:
        c.reserve(19)
    seen = []

    factory = engine._continuation_mask

    def capture(width, total):
        mask = factory(width, total)
        seen.append(mask)
        return mask

    monkeypatch.setattr(engine, "_continuation_mask", capture)
    engine._forward_arrays(caches, [x[:7] for x in ids])
    logits = engine._forward_arrays(caches, [x[7:] for x in ids])
    (mask,) = seen
    if kind == "lfm2":
        assert mask["conv"] is None
        mask = mask["full_attention"]
    assert isinstance(mask, bias.CausalBias) and mask.shape == (1, 1, 12, 19)
    for i, tokens in enumerate(ids):
        torch.testing.assert_close(
            logits[i], engine._raw_forward_logits(tokens)[0], atol=0.01, rtol=0.01
        )
        assert caches[i].length == 19


def test_continuation_tensor_retry_rebuilds_cache(monkeypatch):
    pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    _instrument_continuation(monkeypatch)
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    assert engine.probe() and engine._continuation_mask is not None
    factory = engine._continuation_mask
    tokens = list(range(3, 25))
    cache = engine.pool.create("retry")
    cache.reserve(len(tokens))
    engine._forward_arrays([cache], [tokens[:6]])
    attempts = []

    def slice_after_forward(model, args, kw, out):
        attempts.append(kw[engine._cache_kwarg])
        mask = kw["attention_mask"]
        if mask.ndim == 4:
            mask[..., :1]

    with engine._model.register_forward_hook(slice_after_forward, with_kwargs=True):
        result = engine._forward_arrays([cache], [tokens[6:]])
    assert len(attempts) == 2 and attempts[0] is not attempts[1]
    assert engine._continuation_mask is factory and engine._direct_prefill
    assert cache.length == len(tokens)
    torch.testing.assert_close(result, engine._raw_forward_logits(tokens))


def test_continuation_concurrent_mask_retries(monkeypatch):
    from threading import Barrier

    pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    _instrument_continuation(monkeypatch)
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    assert engine.probe() and engine._continuation_mask is not None
    factory = engine._continuation_mask
    ids = [list(range(3, 19)), list(range(19, 35))]
    caches = [engine.pool.create(owner) for owner in ("first", "second")]
    for cache, tokens in zip(caches, ids):
        cache.reserve(len(tokens))
        engine._forward_arrays([cache], [tokens[:6]])
    barrier = Barrier(2, timeout=15)
    ranks = []

    def reject(model, args, kwargs, output):
        mask = kwargs["attention_mask"]
        ranks.append(mask.ndim)
        if mask.ndim == 4:
            barrier.wait()
            mask[..., :1]

    with engine._model.register_forward_hook(reject, with_kwargs=True):
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(engine._forward_arrays, [cache], [tokens[6:]])
                for cache, tokens in zip(caches, ids)
            ]
    for job, cache, tokens in zip(jobs, caches, ids):
        torch.testing.assert_close(job.result(), engine._raw_forward_logits(tokens))
        assert cache.length == len(tokens)
    assert ranks == [4, 4, 2, 2]
    assert engine._continuation_mask is factory


@pytest.mark.parametrize("late", [False, True])
def test_continuation_length_dependent_mask(monkeypatch, late):
    from ..kv_cache import _ReservedDynamicLayer

    pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    monkeypatch.setattr(sdpa, "supports_continuation_bias", lambda *args: True)
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    if late:
        assert engine.probe() and engine._continuation_mask is not None
    seen = []

    def restrict_history(model, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is not None and mask.shape[-1] > 10:
            seen.append(mask.ndim)
            cache = kwargs.get(engine._cache_kwarg)
            if cache is not None:
                assert not isinstance(cache.layers[0], _ReservedDynamicLayer)
            mask[:, :3] = 0

    tokens = list(range(3, 22))
    with engine._model.register_forward_pre_hook(restrict_history, with_kwargs=True):
        if not late:
            assert engine.probe() and engine._continuation_mask is None
            assert not engine._direct_prefill
        cache = engine.pool.create("custom")
        cache.reserve(len(tokens))
        engine._forward_arrays([cache], [tokens[:6]])
        engine._forward_arrays([cache], [tokens[6:]])
    assert seen == [2]


@pytest.mark.parametrize("error", [RuntimeError, torch.cuda.OutOfMemoryError])
def test_continuation_does_not_retry_model_errors(monkeypatch, error):
    pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    _instrument_continuation(monkeypatch)
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    assert engine.probe() and engine._continuation_mask is not None
    cache = engine.pool.create("failure")
    engine._forward_arrays([cache], [[1, 2, 3]])
    attempts = []

    def fail(model, args, kw):
        attempts.append(kw["attention_mask"])
        raise error("model failure")

    with engine._model.register_forward_pre_hook(fail, with_kwargs=True):
        with pytest.raises(error, match="model failure"):
            engine._forward_arrays([cache], [[4, 5]])
    assert len(attempts) == 1 and cache.length == 3
    assert engine._continuation_mask is not None


def test_continuation_layout_guards(monkeypatch):
    engine = _continuation_engine("llama")
    assert engine.probe()
    assert not sdpa.supports_continuation_bias(
        engine._model, engine.traits, engine._input_device
    )
    engine._input_device = torch.device("cuda")
    for layer in engine.traits.layers:
        layer.kv_device = engine._input_device
        layer.kv_dtype = torch.bfloat16
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: True)
    monkeypatch.setattr(torch, "_fused_sdp_choice", lambda *args: 0, raising=False)
    assert sdpa.supports_continuation_bias(
        engine._model, engine.traits, engine._input_device
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: False)
        assert not sdpa.supports_continuation_bias(
            engine._model, engine.traits, engine._input_device
        )
    for kind in (
        "granite",
        "olmo",
        "mistral",
        "gpt_neox",
        "starcoder2",
        "phi",
        "stablelm",
        "opt",
        "glm",
        "gpt2",
    ):
        with monkeypatch.context() as patch:
            patch.setattr(engine._model.config, "model_type", kind)
            assert sdpa.supports_continuation_bias(
                engine._model, engine.traits, engine._input_device
            )
    for field, value in [
        ("model_type", "unknown"),
        ("layer_types", ["full_attention"]),
        ("layer_types", ["full_attention", "conv"]),
        ("layer_types", ["full_attention", "unknown"]),
        ("is_causal", False),
        ("sliding_window", 4096),
        ("attention_chunk_size", 4096),
        ("_attn_implementation", "eager"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(engine._model.config, field, value, raising=False)
            assert not sdpa.supports_continuation_bias(
                engine._model, engine.traits, engine._input_device
            )
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert not sdpa.supports_continuation_bias(
        engine._model, engine.traits, engine._input_device
    )


def test_continuation_no_scan_for_ineligible_batch(monkeypatch):
    engine = _continuation_engine("llama")
    assert engine.probe() and engine._direct_prefill
    caches = [engine.pool.create(x) for x in ("a", "b")]
    monkeypatch.setattr(
        sdpa, "standard_decoder", lambda model: pytest.fail("module scan")
    )
    monkeypatch.setattr(engine, "_continuation_mask", lambda *args: pytest.fail("mask"))
    engine._forward_arrays(caches, [[1, 2], [3, 4]])
    engine._forward_arrays(caches, [[5, 6], [7, 8]])
    engine._forward_arrays(caches[:1], [[9]])


def test_continuation_output_hook_and_direct_opt_out(monkeypatch, tmp_path):
    model = _make_model(monkeypatch, tmp_path, _config(enable_direct_prefill=False))
    engine = model._chunked_engine
    assert not engine._direct_prefill
    pytest.importorskip("torch.nn.attention.bias")
    monkeypatch.setattr(sdpa, "supports_continuation_bias", lambda *args: True)
    with engine._model.lm_head.register_forward_hook(lambda *args: None):
        assert engine.probe()
        assert engine._continuation_mask is not None and not engine._direct_prefill


@pytest.mark.parametrize("when", ["startup", "runtime", "layer"])
@pytest.mark.parametrize("fail", [False, True])
def test_custom_attention_cannot_write_request_kv(monkeypatch, when, fail):
    from copy import copy

    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    engine = _continuation_engine("llama")
    model = engine._model
    native = ALL_ATTENTION_FUNCTIONS["sdpa"]
    name = "test_inplace_attention"
    calls = []

    def custom(module, query, key, value, *args, **kwargs):
        # The startup probe is short. Only a later continuation changes KV.
        if query.shape[-2] > 1 and key.shape[-2] > 10:
            calls.append(module.layer_idx)
            key[:, :, :6].mul_(0.5)
            value[:, :, :6].mul_(0.25)
            if fail:
                raise RuntimeError("custom attention failed")
        return native(module, query, key, value, *args, **kwargs)

    # Mask construction consults the class-wide registry. Restore both
    # registries on teardown, including on a failed assertion.
    for registry in (ALL_ATTENTION_FUNCTIONS, ALL_MASK_ATTENTION_FUNCTIONS):
        monkeypatch.setattr(type(registry), "_global_mapping", dict(registry))
    ALL_ATTENTION_FUNCTIONS.register(name, custom)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    if when == "startup":
        model.set_attn_implementation(name)
    assert engine.probe(), engine.disabled_reason
    assert engine._direct_prefill == (when != "startup")
    tokens = list(range(3, 19))
    cache = engine.pool.create("candidate")
    cache.reserve(len(tokens) + 1)
    engine._forward_arrays([cache], [tokens[:6]])
    prefix = tuple(t.clone() for t in cache.attention_state(0))
    if when == "runtime":
        model.set_attn_implementation(name)
    elif when == "layer":
        attention = model.model.layers[0].self_attn
        attention.config = copy(attention.config)
        attention.config._attn_implementation = name
    assert not sdpa.standard_decoder(model)
    if fail:
        with pytest.raises(RuntimeError, match="custom attention failed"):
            engine._forward_arrays([cache], [tokens[6:]])
        assert cache.length == 6 and calls == [0]
    else:
        engine._forward_arrays([cache], [tokens[6:]])
        assert calls and cache.length == len(tokens)
        actual = engine._forward_arrays([cache], [[19]])
        # Compare against the same custom backend with ordinary gathered KV.
        ref = engine.pool.create("reference")
        ref.reserve(len(tokens) + 1)
        monkeypatch.setattr(engine, "_direct_prefill", False)
        engine._forward_arrays([ref], [tokens[:6]])
        engine._forward_arrays([ref], [tokens[6:]])
        torch.testing.assert_close(actual, engine._forward_arrays([ref], [[19]]))
    for old, current in zip(prefix, cache.attention_state(0)):
        torch.testing.assert_close(old, current[:, :, :6], atol=0, rtol=0)


@pytest.mark.parametrize("source", ["selector", "capability", "params"])
@pytest.mark.parametrize(
    "message",
    [
        "CUDA error: an illegal memory access was encountered",
        "device-side assert triggered",
        "unexpected failure",
    ],
)
def test_sdpa_probe_propagates_runtime_errors(monkeypatch, source, message):
    def fail(*args, **kwargs):
        raise RuntimeError(message)

    q = torch.randn(1, 2, 4, 8, dtype=torch.float16)
    with torch.inference_mode(), pytest.raises(RuntimeError, match=message):
        if source == "selector":
            monkeypatch.setattr(torch, "_fused_sdp_choice", fail, raising=False)
            sdpa._uses_masked_efficient_attention(q, q, q, None)
        elif source == "capability":
            monkeypatch.setattr(torch, "_fused_sdp_choice", fail, raising=False)
            monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", fail)
            sdpa._PrefillSDPA.supports_device(torch.device("cuda"))
        else:
            monkeypatch.setattr(torch.backends.cuda, "SDPAParams", fail, raising=False)
            sdpa._efficient_continuation(q, q, q)


def test_continuation_registry_overrides(monkeypatch):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    engine = _continuation_engine("llama")
    assert engine.probe() and engine._direct_prefill
    engine._input_device = torch.device("cuda")
    for layer in engine.traits.layers:
        layer.kv_device = engine._input_device
        layer.kv_dtype = torch.float16
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: True)
    monkeypatch.setattr(torch, "_fused_sdp_choice", lambda *args: 0, raising=False)
    assert sdpa.supports_continuation_bias(
        engine._model, engine.traits, engine._input_device
    )
    for registry in (ALL_MASK_ATTENTION_FUNCTIONS, ALL_ATTENTION_FUNCTIONS):
        original = registry["sdpa"]
        try:
            registry.register("sdpa", lambda *args, **kwargs: original(*args, **kwargs))
            if registry is ALL_MASK_ATTENTION_FUNCTIONS:
                assert not sdpa.supports_continuation_bias(
                    engine._model, engine.traits, engine._input_device
                )
                assert sdpa.standard_decoder(engine._model)
            else:
                assert not sdpa.standard_decoder(engine._model)
        finally:
            registry.register("sdpa", original)


def test_continuation_map_rejection_tries_plain_tensor(monkeypatch):
    pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    _instrument_continuation(monkeypatch)
    monkeypatch.setattr(
        engine._model.config, "layer_types", ["full_attention"] * 2, raising=False
    )
    tried = []

    def reject_map(model, args, kw):
        mask = kw.get("attention_mask")
        if isinstance(mask, dict):
            tried.append("map")
            raise TypeError("expected a tensor")
        if mask is not None and mask.ndim == 4:
            tried.append("tensor")

    with engine._model.register_forward_pre_hook(reject_map, with_kwargs=True):
        assert engine.probe(), engine.disabled_reason
    assert tried == ["map", "tensor"]
    assert engine._continuation_mask is not None


@pytest.mark.parametrize("failure", ["ignore", "transform", "missing_api"])
def test_continuation_tensor_probe_fallback(monkeypatch, failure):
    bias = pytest.importorskip("torch.nn.attention.bias")
    engine = _continuation_engine("llama")
    _instrument_continuation(monkeypatch)
    if failure == "missing_api":
        monkeypatch.delattr(bias, "CausalBias")

    def transform(model, args, kw):
        mask = kw.get("attention_mask")
        if mask is not None and mask.ndim == 4:
            if failure == "ignore":
                kw["attention_mask"] = None
            else:
                kw["attention_mask"] = mask.bool()

    with engine._model.register_forward_pre_hook(transform, with_kwargs=True):
        assert engine.probe(), engine.disabled_reason
    assert engine._continuation_mask is None and engine._direct_prefill


def test_continuation_probe_rejects_custom_mask():
    from ..kv_cache import KVStorageError
    from ..prefill_sdpa import _ContinuationMaskProbe

    q = torch.randn(1, 2, 3, 8)
    k = torch.randn(1, 2, 8, 8)
    mask = torch.ones(1, 1, 3, 8, dtype=torch.bool).tril_(diagonal=5)
    with _ContinuationMaskProbe(5, 3, q.device) as probe:
        torch.nn.functional.scaled_dot_product_attention(q, k, k, attn_mask=mask)
        assert probe.calls == 1
        mask[:, :, :, 0] = False
        with pytest.raises(KVStorageError, match="custom continuation mask"):
            torch.nn.functional.scaled_dot_product_attention(q, k, k, attn_mask=mask)


@pytest.mark.parametrize("failure", ["mask", "layer", "logits", "missing"])
def test_continuation_probe_isolates_failure(monkeypatch, tmp_path, failure):
    bias = pytest.importorskip("torch.nn.attention.bias")
    from ..kv_cache import _ReservedDynamicLayer

    engine = _make_model(monkeypatch, tmp_path, _config(), hybrid=True)._chunked_engine
    _instrument_continuation(monkeypatch)
    original = engine._model.forward

    def forward(*args, **kwargs):
        cache = kwargs.get("cache")
        if (
            failure == "layer"
            and cache is not None
            and any(isinstance(layer, _ReservedDynamicLayer) for layer in cache.layers)
        ):
            raise TypeError("only plain layers accepted")
        if isinstance(kwargs.get("attention_mask"), dict):
            if failure == "mask":
                raise TypeError("tensor mask required")
            if failure == "logits":
                out = original(*args, **kwargs)
                out.logits = out.logits + 100
                return out
        return original(*args, **kwargs)

    if failure == "missing":
        monkeypatch.delattr(bias, "CausalVariant")
    monkeypatch.setattr(engine._model, "forward", forward)
    assert engine.probe(), engine.disabled_reason
    assert engine._direct_prefill == (failure != "layer")
    assert (engine._continuation_mask is not None) == (failure == "layer")
    assert len(engine.pool) == 0


def test_continuation_mask_scope(monkeypatch, tmp_path):
    bias = pytest.importorskip("torch.nn.attention.bias")
    engine = _make_model(monkeypatch, tmp_path, _config(), hybrid=True)._chunked_engine
    assert engine._continuation_mask is None  # CPU
    _instrument_continuation(monkeypatch)
    assert engine.probe(), engine.disabled_reason
    assert engine._continuation_mask is not None
    seen = []

    def capture(model, args, kwargs):
        seen.append(kwargs["attention_mask"])

    def run(prefixes, chunks, expected):
        owners = [object() for _ in prefixes]
        caches = [engine.pool.create(owner) for owner in owners]
        for cache, ids in zip(caches, prefixes):
            if ids:
                engine._forward_arrays([cache], [ids])
        with engine._model.register_forward_pre_hook(capture, with_kwargs=True):
            result = engine._forward_arrays(caches, chunks)
        mask = seen.pop()
        if expected:
            assert isinstance(mask["full_attention"], bias.CausalBias)
            assert mask["linear_attention"] is None
            for row, (history, chunk) in enumerate(zip(prefixes, chunks)):
                ref = engine._raw_forward_logits(history + chunk)
                torch.testing.assert_close(result[row], ref[0], atol=1e-4, rtol=1e-4)
        else:
            assert isinstance(mask, torch.Tensor) and mask.ndim == 2
        for owner in owners:
            engine.pool.free(owner)

    run([[1, 2]], [[3, 4, 5]], False)  # small tail
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 2)
    run([[]], [[1, 2, 3]], False)
    run([[1, 2]], [[3]], False)
    run([[1, 2]], [[3, 4, 5]], True)
    run([[1, 2], [6, 7]], [[3, 4], [8, 9]], True)
    run([[1], [6, 7]], [[3, 4], [8, 9]], False)
    run([[1, 2], [6, 7]], [[3], [8, 9]], False)

    def incompatible(q, k):
        raise TypeError("incompatible bias factory")

    monkeypatch.setattr(engine, "_continuation_mask", incompatible)
    run([[1, 2]], [[3, 4, 5]], False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_continuation_cuda(monkeypatch, tmp_path):
    pytest.importorskip("torch.nn.attention.bias")
    torch.manual_seed(7)
    engine = _make_model(monkeypatch, tmp_path, _config(), hybrid=True)._chunked_engine
    engine._model.half().cuda()
    assert engine.probe(), engine.disabled_reason
    assert engine._direct_prefill and engine._continuation_mask is not None
    monkeypatch.setattr(sdpa, "MIN_SDPA_PREFILL_TOKENS", 8)
    tokens = list(range(3, 39))
    cache = engine.pool.create("cuda-continuation")
    cache.reserve(len(tokens))
    engine._forward_arrays([cache], [tokens[:13]])
    result = engine._forward_arrays([cache], [tokens[13:]])
    torch.testing.assert_close(
        result, engine._raw_forward_logits(tokens), atol=0.01, rtol=0.01
    )
    assert cache.length == len(tokens)
    assert cache.attention_state(3)[0].shape == (1, 2, len(tokens), 8)
