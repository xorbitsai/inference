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
"""Tests for the chunked-prefill continuous batching path.

The models are small randomly-initialised checkpoints, so the tests run on CPU
without downloading weights.  The chunked path must produce exactly the same
greedy tokens as the previous step-batching implementation, because both use
the same model and sampling code.
"""

import asyncio
import json
import random
import types
from concurrent.futures import Future, ThreadPoolExecutor
from typing import List

import pytest
import pytest_asyncio
import torch
from transformers import BatchEncoding
from transformers.cache_utils import DynamicCache

from .....api.tests.test_chat_stream_usage import _stream_completion
from .....core.replica_load import EngineLoad, ReplicaLoad
from .....types import LoRA
from ....scheduler.batch import BatchScheduler
from ....scheduler.chunked import ChunkedPrefillScheduler
from ....scheduler.request import InferenceRequest
from ...tool_parsers.minicpm5_tool_parser import MiniCPM5ToolParser
from .. import prefill_sdpa as sdpa
from ..chatglm import ChatglmPytorchChatModel
from ..minicpm5 import (
    _TOOL_TAGS,
    MINICPM5_MOE_MIN_TRANSFORMERS_VERSION,
    MiniCPM5MoEChatModel,
)
from ._prefill_utils import (
    _config,
    _continuation_engine,
    _family,
    _llama_config,
    _make_model,
    _mistral_config,
    _WordTokenizer,
)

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


class _PiecesTokenizer(_WordTokenizer):
    """Decode the n-th generated token to the n-th piece, whatever its id,
    and clean up tokenization spaces like Hugging Face tokenizers do."""

    def __init__(self, pieces):
        self._pieces = pieces

    def decode(self, tokens, **kwargs):
        text = "".join(self._pieces[: len(tokens)])
        if kwargs["clean_up_tokenization_spaces"]:
            # Same replacements, in the same order, as
            # PreTrainedTokenizerBase.clean_up_tokenization.
            for old, new in (
                (" .", "."),
                (" ?", "?"),
                (" !", "!"),
                (" ,", ","),
                (" ' ", "'"),
                (" n't", "n't"),
                (" 'm", "'m"),
                (" 's", "'s"),
                (" 've", "'ve"),
                (" 're", "'re"),
            ):
                text = text.replace(old, new)
        return text


async def _chat(model, prompt, config):
    return await model.chat([{"role": "user", "content": prompt}], dict(config))


async def _stream_text(model, prompt, config):
    stream = await model.chat(
        [{"role": "user", "content": prompt}], dict(config, stream=True)
    )
    chunks: List[dict] = []
    async for chunk in stream:
        chunks.append(chunk)
    text = "".join(
        chunk["choices"][0]["delta"].get("content") or ""
        for chunk in chunks
        if chunk["choices"]
    )
    return text, chunks


@pytest_asyncio.fixture
async def chunked_backlog_model(monkeypatch, tmp_path):
    torch.manual_seed(1)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=True, max_num_seqs=1, max_num_batched_tokens=3),
    )
    assert isinstance(model._batch_scheduler, ChunkedPrefillScheduler)
    try:
        yield model
    finally:
        await model.stop_scheduler()


@pytest.mark.asyncio
async def test_chunked_backlog_allows_replica_drain(chunked_backlog_model):
    from .....core.model import ModelActor

    model = chunked_backlog_model
    await _chat(model, "hello", {"max_tokens": 1, "temperature": 0.0})
    assert model.get_engine_load() == EngineLoad()

    actor = ModelActor.__new__(ModelActor)
    actor._model = actor._engine_load_reporter = model
    actor._model_state = "ready"
    actor._replica_concurrency = 1
    actor._serve_count = 0
    actor._replica_idle_since = 0.0
    load = await actor.get_replica_load()
    assert load == ReplicaLoad(queued=0, oldest_wait=0.0, spare=1)
    assert await actor.begin_replica_drain(0.0)


@pytest.mark.asyncio
async def test_chunked_backlog_tracks_waiting_queue(chunked_backlog_model, monkeypatch):
    model = chunked_backlog_model
    scheduler = model._batch_scheduler
    now = 10.0
    monkeypatch.setattr(
        "xinference.model.scheduler.batch.time",
        types.SimpleNamespace(monotonic=lambda: now),
    )
    messages = [{"role": "user", "content": "hello"}]

    async def enqueue(**overrides):
        future: Future[object] = Future()
        config = {"max_tokens": 1, "temperature": 0.0, **overrides}
        await scheduler.add_request(messages, future, "chat", config)
        return future

    original_prefetch = scheduler._prefetch_request

    async def prefetch(req):
        nonlocal now
        now += 5
        assert model.get_engine_load() == EngineLoad()
        await original_prefetch(req)

    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "_prefetch_request", prefetch)
        await enqueue()
    now += 1
    assert model.get_engine_load() == EngineLoad(waiting=1, backlog_seconds=1.0)
    second = await enqueue()
    for age in (2.0, 3.0, 4.0):
        now += 1
        assert await scheduler.step()
        load = model.get_engine_load()
        assert (load.waiting, load.backlog_seconds) == (1, age)

    # Finish the second request without sampling load during the idle interval.
    for _ in range(3):
        assert await scheduler.step()
    assert second.done()
    now += 10
    await enqueue(request_id="last")
    now += 2
    assert model.get_engine_load() == EngineLoad(waiting=1, backlog_seconds=2.0)

    assert await scheduler.abort_request("last") == "DONE"
    assert not await scheduler.step()
    assert model.get_engine_load() == EngineLoad()


@pytest.mark.parametrize("hybrid", [False, True])
def test_reserved_kv_append_and_retry(monkeypatch, tmp_path, hybrid):
    from ..kv_cache import _ReservedDynamicLayer

    torch.manual_seed(7)
    engine = _make_model(
        monkeypatch, tmp_path, _config(), hybrid=hybrid
    )._chunked_engine
    assert engine._direct_prefill
    ids = list(range(3, 16))
    prefix = engine.pool.create("prefix")
    engine._forward_arrays([prefix], [ids[:5]])
    cache = engine.pool.create("request")
    cache.reserve(len(ids))
    cache.copy_from(prefix, 5)
    layers = [t.idx for t in engine.traits.layers if t.attention]
    before = {i: tuple(x.clone() for x in cache.attention_state(i)) for i in layers}

    # Fail after a layer wrote the tail. No prefix or length should be published.
    update = _ReservedDynamicLayer.update

    def fail(*args, **kwargs):
        update(*args, **kwargs)
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(_ReservedDynamicLayer, "update", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            engine._launch_arrays([cache], [[1, 2, 3]])

    pending = engine._launch_arrays([cache], [ids[5:9]])
    assert cache.length == 5
    for i in layers:
        layer = pending["out_cache"].layers[i]
        assert isinstance(layer, _ReservedDynamicLayer)
        assert layer._storage is cache._kv[i]
        assert layer.get_seq_length() == 9
        torch.testing.assert_close(cache.attention_state(i), before[i])
        torch.testing.assert_close(prefix.attention_state(i), before[i])

    engine._finish_arrays(pending)
    assert cache.length == 9
    for i in layers:
        assert cache.attention_state(i)[0].shape[-2] == 9
    logits = engine._forward_arrays([cache], [ids[9:]])
    torch.testing.assert_close(
        logits, engine._raw_forward_logits(ids), atol=1e-4, rtol=1e-4
    )
    assert cache.length == len(ids)
    for i in layers:
        torch.testing.assert_close(prefix.attention_state(i), before[i])


def test_reserved_kv_requires_exclusive_capacity(monkeypatch, tmp_path):
    from ..kv_cache import RequestKVCache, _ReservedDynamicLayer, gather_batch_cache

    engine = _make_model(monkeypatch, tmp_path, _config())._chunked_engine
    cache = RequestKVCache(engine.traits, block_size=1)
    engine._forward_arrays([cache], [[3, 4, 5]])

    def gather(width, rows=1):
        result, _ = gather_batch_cache(
            engine.traits,
            [cache] * rows,
            engine._model.config,
            engine._input_device,
            prefill_width=width,
        )
        return result.layers[0]

    assert not isinstance(gather(2), _ReservedDynamicLayer)  # no reserve
    cache.reserve(8)
    assert not isinstance(gather(0), _ReservedDynamicLayer)  # persistent decode
    assert not isinstance(gather(1), _ReservedDynamicLayer)
    assert not isinstance(gather(2, 2), _ReservedDynamicLayer)
    layer = gather(2)
    assert isinstance(layer, _ReservedDynamicLayer)
    # A model that appends a different width must use ordinary concatenation.
    one = torch.ones_like(cache.attention_state(0)[0][:, :, :1])
    keys, values = layer.update(one, one)
    assert keys.shape[-2] == values.shape[-2] == 4
    assert not keys.is_set_to(cache._kv[0][0][:, :, :4])
    assert cache.attention_state(0)[0].shape[-2] == 3


def test_continuation_late_hook_cannot_corrupt_prefix():
    engine = _continuation_engine("llama")
    assert engine.probe() and engine._direct_prefill
    tokens = list(range(3, 19))
    cache = engine.pool.create("custom")
    cache.reserve(len(tokens))
    engine._forward_arrays([cache], [tokens[:6]])
    before = tuple(x.clone() for x in cache.attention_state(0))

    def corrupt(model, args, kwargs, output):
        kwargs[engine._cache_kwarg].layers[0].keys[:, :, :6].add_(1)
        raise RuntimeError("custom forward failed")

    with engine._model.register_forward_hook(corrupt, with_kwargs=True):
        with pytest.raises(RuntimeError, match="custom forward failed"):
            engine._forward_arrays([cache], [tokens[6:]])
    assert cache.length == 6
    torch.testing.assert_close(cache.attention_state(0), before, rtol=0, atol=0)
    logits = engine._forward_arrays([cache], [tokens[6:]])
    torch.testing.assert_close(logits, engine._raw_forward_logits(tokens))


@pytest.mark.parametrize("global_hook", [False, True])
def test_continuation_hook_during_gather(monkeypatch, global_hook):
    from threading import Event

    from .. import chunked_prefill as cp
    from ..kv_cache import _ReservedDynamicLayer

    engine = _continuation_engine("llama")
    assert engine.probe() and engine._direct_prefill
    cache = engine.pool.create("late")
    cache.reserve(16)
    engine._forward_arrays([cache], [[1, 2, 3]])
    before = tuple(t.clone() for t in cache.attention_state(0))
    ready, resume = Event(), Event()
    gather = cp.gather_batch_cache

    def pause(*args, **kwargs):
        result = gather(*args, **kwargs)
        if ready.is_set():
            assert not isinstance(result[0].layers[0], _ReservedDynamicLayer)
            return result
        assert isinstance(result[0].layers[0], _ReservedDynamicLayer)
        ready.set()
        assert resume.wait(10)
        return result

    def corrupt(module, args, output):
        if module is engine._model:
            layer = engine._get_output_cache(output).layers[0]
            layer.keys.zero_()
            layer.values.zero_()
            raise RuntimeError("late hook")

    monkeypatch.setattr(cp, "gather_batch_cache", pause)
    register = (
        torch.nn.modules.module.register_module_forward_hook
        if global_hook
        else engine._model.register_forward_hook
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(engine._forward_arrays, [cache], [[4, 5]])
        assert ready.wait(10)
        with register(corrupt):
            resume.set()
            assert not sdpa.standard_decoder(engine._model)
            with pytest.raises(RuntimeError, match="late hook"):
                job.result(timeout=10)
    assert cache.length == 3
    torch.testing.assert_close(cache.attention_state(0), before, rtol=0, atol=0)


def test_continuation_cache_attribute_access_is_isolated():
    from ..kv_cache import _ReservedDynamicLayer

    storage = [torch.randn(1, 2, 8, 4) for _ in range(2)]
    prefix = tuple(t[:, :, :3].clone() for t in storage)
    layer = _ReservedDynamicLayer(storage, 3, 2)
    tail = torch.ones(1, 2, 2, 4)
    result = layer.update(tail, tail)
    assert all(t.is_set_to(s[:, :, :5]) for t, s in zip(result, storage))
    # Even a hook registered after the last module check gets isolated tensors.
    layer.keys.zero_()
    layer.values.zero_()
    assert layer.get_seq_length() == 5
    for original, expected in zip(storage, prefix):
        torch.testing.assert_close(original[:, :, :3], expected, atol=0, rtol=0)
        torch.testing.assert_close(original[:, :, 3:5], tail)


def test_continuation_probe_rejects_modified_prefix(monkeypatch):
    from ..kv_cache import _ReservedDynamicLayer

    engine = _continuation_engine("llama")
    update = _ReservedDynamicLayer.update

    def corrupt(self, *args, **kwargs):
        keys, values = update(self, *args, **kwargs)
        # Keep the logits unchanged so only the prefix check can detect this.
        original = keys.clone()
        keys[:, :, 0].add_(1)
        return original, values

    monkeypatch.setattr(_ReservedDynamicLayer, "update", corrupt)
    assert engine.probe() and not engine._direct_prefill


@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("probe OOM"),
        RuntimeError("CUDA error: device-side assert triggered"),
    ],
)
def test_continuation_probe_propagates_device_error(monkeypatch, tmp_path, error):
    from ..kv_cache import _ReservedDynamicLayer

    model = _make_model(monkeypatch, tmp_path, _config())

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(_ReservedDynamicLayer, "update", fail)
    with pytest.raises(type(error), match=str(error)):
        model._create_chunked_engine()


@pytest.fixture
def sampling_engine():
    from ..chunked_prefill import ChunkedPrefillEngine

    model = types.SimpleNamespace(
        _model=None,
        _tokenizer=_WordTokenizer(),
        get_builtin_stop_token_ids=lambda: (),
        handle_batch_inference_results=lambda reqs: None,
    )
    return ChunkedPrefillEngine(model, {})


def _sampling_request(ids, **config):
    req = InferenceRequest("prompt", None, True, "generate", config)
    req.sanitized_generate_config = {"max_tokens": 10, **config}
    req.prompt_tokens = ids
    return req


@pytest.mark.parametrize("rows", [1, 2])
def test_fp16_small_temperature_sampling(sampling_engine, rows):
    # 8 / 1e-4 exceeds the fp16 maximum. Either maximum is a valid draw.
    params = dict(repetition_penalty=1.0, top_p=1.0, top_k=0)
    requests = [_sampling_request([1], temperature=1e-4, **params)]
    if rows == 2:
        requests.append(_sampling_request([1], temperature=0.0, **params))

    logits = torch.tensor([[8.0, 8.0, 0.0, -1.0]] * rows, dtype=torch.float16)
    tokens = sampling_engine._sample_tokens(requests, logits)

    assert len(tokens) == rows
    assert all(token in (0, 1) for token in tokens)


@pytest.mark.parametrize("top_p", [1.0, 0.95])
def test_fp16_small_temperature_keeps_neighbours_and_order(sampling_engine, top_p):
    # The penalty drops token 10 below each row's own pair of top tokens.
    params = dict(repetition_penalty=1.1, top_p=top_p, top_k=2)
    temperatures = [0.8, 1e-4, 0.0, 0.8, 1e-4]
    reqs = [_sampling_request([10], temperature=t, **params) for t in temperatures]
    logits = torch.zeros((len(reqs), 11), dtype=torch.float16)
    logits[:, 10] = 8.5
    for row in range(len(reqs)):
        logits[row, 2 * row : 2 * row + 2] = 8.0

    tokens = sampling_engine._sample_tokens(reqs, logits)

    assert [token // 2 for token in tokens] == list(range(len(reqs)))


@pytest.mark.parametrize("rows", [1, 2])
def test_fp16_greedy_with_small_temperature_applies_penalty(sampling_engine, rows):
    # In fp16, 8 / 1.0001 rounds back to 8 even before temperature scaling.
    # In float32 the unseen token wins in each row.
    params = dict(temperature=1e-4, top_p=0.0, repetition_penalty=1.0001)
    reqs = [_sampling_request([i], **params) for i in (1, 0)[:rows]]
    logits = torch.tensor([[8.0, 8.0, 0.0, -1.0]] * rows, dtype=torch.float16)

    assert sampling_engine._sample_tokens(reqs, logits) == [0, 1][:rows]


def test_repetition_penalty_below_one_rewards_history(sampling_engine):
    params = dict(temperature=0.0, repetition_penalty=0.8)
    first = _sampling_request([1], **params)
    second = _sampling_request([0, 0], **params)
    second.append_new_token(2)
    reqs = [first, second]
    # Reward the prompt token (4 / 0.8) and the generated token (-5 * 0.8).
    logits = torch.tensor([[4.5, 4.0, 0.0], [-9.0, -4.5, -5.0]])
    assert sampling_engine._sample_tokens(reqs, logits) == [1, 2]
    assert sampling_engine._greedy_token_ids(reqs, logits) is None


@pytest.mark.parametrize("penalty", [0.0, 1.0])
def test_no_repetition_penalty_keeps_greedy_path(sampling_engine, penalty):
    req = _sampling_request([1], temperature=0.0, repetition_penalty=penalty)
    logits = torch.tensor([[4.5, 4.0]])
    assert sampling_engine._greedy_token_ids([req], logits) == [0]
    assert sampling_engine._sample_tokens([req], logits) == [0]


def test_batched_penalty_uses_only_each_rows_history(sampling_engine, mocker):
    from .. import chunked_prefill

    params = dict(temperature=0.0, repetition_penalty=2.0)
    short = _sampling_request([1], **params)
    long = _sampling_request([1, 1, 2, 3], **params)
    long.append_new_token(0)
    # Token 0 wins unless it occurred in the row. Duplicates should only
    # penalise token 1 once, leaving it ahead of the unseen token 4.
    logits = torch.tensor([[5.0, 8.0, 2.0, 1.0, 3.0]] * 2)
    prepare = mocker.spy(chunked_prefill, "prepare_logits_processor")
    assert sampling_engine._sample_tokens([short, long], logits) == [0, 1]
    assert short.prompt_tokens == [1]
    assert long.new_tokens == [0]
    prepare.assert_called_once_with(0.0, 2.0, 1.0, -1)


@pytest.mark.parametrize("top_p", [0.01, 0.85, 0.999])
def test_batched_top_p_matches_single_row_cutoffs(top_p):
    from transformers import TopPLogitsWarper

    from ..chunked_prefill import _batched_top_p

    # Low precision and many ties make rounding near the cutoff observable
    # on CUDA. Always exercise the same mask comparison on CPU as well.
    scores = torch.randn(4, 32768, generator=torch.Generator().manual_seed(5))
    scores = scores.round().half()
    scores[0, 1:] = -torch.inf
    reference = TopPLogitsWarper(top_p)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        batch = scores.to(device)
        expected = torch.cat([reference(None, row[None]) for row in batch])
        assert torch.equal(_batched_top_p(batch, top_p), expected)


def test_sampling_releases_scores_between_windows(sampling_engine, monkeypatch):
    import weakref

    from .. import chunked_prefill

    # Windows count random draws, even with interleaved greedy rows and
    # multiple sampling configurations. Each full window holds three rows.
    monkeypatch.setattr(chunked_prefill, "_MAX_SAMPLING_ELEMENTS", 3 * 32)
    temps = [0.8, 0.0, 1.2, 0.8, 0.0, 0.8, 1.2, 1.2, 0.8]
    reqs = [_sampling_request([1, 2], temperature=t, top_p=0.9) for t in temps]
    logits = torch.randn(len(reqs), 32)
    original = logits.clone()
    process = sampling_engine._process_scores
    windows = []
    refs = []

    def track_scores(requests, scores, rows, params):
        result = process(requests, scores, rows, params)
        if params[0] > 0:
            refs.append(weakref.ref(result))
        return result

    sample = sampling_engine._sample_window

    def check_window(requests, scores, window):
        assert all(ref() is None for ref in refs)
        windows.append([row for row, _ in window])
        return sample(requests, scores, window)

    monkeypatch.setattr(sampling_engine, "_process_scores", track_scores)
    monkeypatch.setattr(sampling_engine, "_sample_window", check_window)
    sampling_engine._sample_tokens(reqs, logits)
    assert windows == [[0, 2, 3], [5, 6, 7], [8]]
    assert refs and all(ref() is None for ref in refs)
    assert torch.equal(logits, original)


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("penalty", [0.8, 1.1])
def test_sampling_isolates_long_penalty_histories(
    sampling_engine, monkeypatch, temperature, penalty
):
    from ..utils import _get_token_from_logits

    # The longest row sits between two short rows with identical settings.
    reqs = [
        _sampling_request([i] * n, temperature=temperature, repetition_penalty=penalty)
        for i, n in enumerate([6, 32768, 8])
    ]
    shapes = []
    history = sampling_engine._penalty_history

    def track_history(*args):
        ids = history(*args)
        shapes.append(tuple(ids.shape))
        return ids

    monkeypatch.setattr(sampling_engine, "_penalty_history", track_history)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        logits = torch.randn(len(reqs), 1, 32)
        state = torch.get_rng_state()
        expected = [
            _get_token_from_logits(req, i, logits, *req.get_generate_configs(2)[5:])
            for i, req in enumerate(reqs)
        ]
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        assert sampling_engine._sample_tokens(reqs, logits) == expected
        assert torch.equal(torch.get_rng_state(), after)
    assert sorted(shapes) == [(1, 32768), (2, 8)]


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16], ids=["float32", "float16"]
)
@pytest.mark.parametrize("max_rows", [1, 2, 16])
def test_batched_sampling_preserves_draw_order(
    sampling_engine, monkeypatch, max_rows, dtype
):
    from .. import chunked_prefill
    from ..utils import _get_token_from_logits

    sample = dict(temperature=0.8, repetition_penalty=1.1, top_k=12, top_p=0.95)
    other = dict(temperature=1.2, top_p=0.75)
    greedy = dict(temperature=0.0)
    configs = [sample, other, greedy, sample, other, sample, dict(top_p=0.0)]
    reqs = [_sampling_request([1, i, 3], **cfg) for i, cfg in enumerate(configs)]
    monkeypatch.setattr(chunked_prefill, "_MAX_SAMPLING_ELEMENTS", 32 * max_rows)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        logits = torch.randn(len(reqs), 2, 32).to(dtype)
        logits[2, -1].zero_()  # a tie must follow topk, not the argmax fast path
        for _ in range(5):
            state = torch.get_rng_state()
            expected = [
                _get_token_from_logits(req, i, logits, *req.get_generate_configs(2)[5:])
                for i, req in enumerate(reqs)
            ]
            after_draws = torch.get_rng_state()
            torch.set_rng_state(state)
            assert sampling_engine._sample_tokens(reqs, logits) == expected
            assert torch.equal(torch.get_rng_state(), after_draws)
            for req, token in zip(reqs, expected):
                req.append_new_token(token)


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("completed", [[1], [0, 2, 3, 4, 5, 6, 7]])
def test_batched_sampling_skips_partial_prefills(
    sampling_engine, monkeypatch, temperature, completed
):
    from .. import chunked_prefill

    reqs = [
        _sampling_request(
            [1, 3] if i in completed else [1, 4, 5], temperature=temperature
        )
        for i in range(8)
    ]
    logits = torch.full((8, 16), -torch.inf)
    for row in range(8):
        logits[row, row + 3] = 1
    monkeypatch.setattr(chunked_prefill, "_MAX_SAMPLING_ELEMENTS", 3 * 16)
    stack = torch.stack
    copies = []

    def track_stack(tensors, *args, **kwargs):
        result = stack(tensors, *args, **kwargs)
        if result.ndim == 2 and result.size(1) == 16:
            copies.append(result.size(0))
        return result

    monkeypatch.setattr(torch, "stack", track_stack)
    monkeypatch.setattr(sampling_engine, "_finish_arrays", lambda arrays: logits)
    pending = {
        "kind": "prefill",
        "arrays": None,
        "group": [(req, 2) for req in reqs],
        "caches": [None] * len(reqs),
        "chunks": [req.prompt_tokens[:2] for req in reqs],
    }
    assert sampling_engine.finish_batch(pending) == [reqs[i] for i in completed]
    for i, req in enumerate(reqs):
        assert req.new_tokens == ([i + 3] if i in completed else [])
        assert req.is_prefill == (i not in completed)
    # Only the first window spans a gap. Contiguous rows use views.
    assert copies == ([3] if len(completed) > 1 else [])


@pytest.mark.asyncio
async def test_chunked_matches_legacy_non_streaming(monkeypatch, tmp_path):
    torch.manual_seed(0)
    legacy = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=False))
    assert isinstance(legacy._batch_scheduler, BatchScheduler)
    assert not isinstance(legacy._batch_scheduler, ChunkedPrefillScheduler)

    torch.manual_seed(0)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    assert isinstance(chunked._batch_scheduler, ChunkedPrefillScheduler)
    capabilities = chunked.chunked_prefill_capabilities()
    assert capabilities is not None
    assert capabilities["prefill_chunk_size"] == 3

    prompts = ["short", "a much longer prompt with many tokens"]
    legacy_results = await asyncio.gather(
        *[
            _chat(legacy, prompt, {"max_tokens": 8, "temperature": 0.0})
            for prompt in prompts
        ]
    )
    chunked_results = await asyncio.gather(
        *[
            _chat(chunked, prompt, {"max_tokens": 8, "temperature": 0.0})
            for prompt in prompts
        ]
    )
    for legacy_result, chunked_result in zip(legacy_results, chunked_results):
        assert (
            legacy_result["choices"][0]["message"]["content"]
            == chunked_result["choices"][0]["message"]["content"]
        )
        assert legacy_result["usage"] == chunked_result["usage"]
        assert (
            legacy_result["choices"][0]["finish_reason"]
            == chunked_result["choices"][0]["finish_reason"]
        )
    assert chunked.chunked_cache_memory_bytes() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "include_usage", [False, True], ids=["omitted", "include_usage"]
)
async def test_chunked_matches_legacy_streaming(monkeypatch, tmp_path, include_usage):
    torch.manual_seed(1)
    legacy = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=False))
    torch.manual_seed(1)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=4,
            max_num_batched_tokens=16,
        ),
    )
    assert isinstance(chunked._batch_scheduler, ChunkedPrefillScheduler)
    config = {"max_tokens": 6, "temperature": 0.0}
    if include_usage:
        config["stream_options"] = {"include_usage": True}
    legacy_text, legacy_chunks = await _stream_text(legacy, "stream me", config)
    chunked_text, chunked_chunks = await _stream_text(chunked, "stream me", config)
    assert legacy_text == chunked_text
    assert len(legacy_chunks) == len(chunked_chunks)
    assert legacy_chunks[-1]["usage"] == chunked_chunks[-1]["usage"]
    if include_usage:
        for chunks in (legacy_chunks, chunked_chunks):
            summary = chunks.pop()
            assert summary["choices"] == []
            assert summary["usage"] == chunks[-1]["usage"]
    assert (
        legacy_chunks[-1]["choices"][0]["finish_reason"]
        == chunked_chunks[-1]["choices"][0]["finish_reason"]
    )


async def _stream_generate(model, prompt, config):
    stream = await model.generate(prompt, dict(config, stream=True))
    return [chunk async for chunk in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True], ids=["batch", "chunked_prefill"])
async def test_generate_stream_keeps_usage_chunk(monkeypatch, tmp_path, chunked):
    torch.manual_seed(1)
    overrides = {"enable_chunked_prefill": chunked}
    if chunked:
        overrides.update(prefill_chunk_size=4, max_num_batched_tokens=16)
    model = _make_model(monkeypatch, tmp_path, _config(**overrides))
    assert isinstance(model._batch_scheduler, ChunkedPrefillScheduler) is chunked
    config = {
        "max_tokens": 3,
        "temperature": 0.0,
        "stream_options": {"include_usage": True},
    }
    chunks = await _stream_generate(model, "stream me", config)

    # What /v1/completions sends for these chunks: the totals once, on the
    # usage-only chunk, and then [DONE].
    items = await _stream_completion(monkeypatch, chunks, {"include_usage": True})
    assert items[-1] == "[DONE]"
    wire = [json.loads(bytes(item)[5:].strip()) for item in items[:-1]]
    totals = [chunk for chunk in wire if chunk["usage"] is not None]
    assert len(totals) == 1
    assert wire[-1] is totals[0]
    assert totals[0]["choices"] == []
    assert totals[0]["usage"]["prompt_tokens"] == 9
    assert totals[0]["usage"]["completion_tokens"] == 3


@pytest.mark.asyncio
async def test_chunked_stop_sequence(monkeypatch, tmp_path):
    torch.manual_seed(2)
    legacy = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=False))
    torch.manual_seed(2)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=True, prefill_chunk_size=2),
    )
    config = {"max_tokens": 8, "temperature": 0.0, "stop": "42"}
    legacy_result = await _chat(legacy, "stop test", config)
    chunked_result = await _chat(chunked, "stop test", config)
    assert (
        legacy_result["choices"][0]["message"]["content"]
        == chunked_result["choices"][0]["message"]["content"]
    )
    assert (
        legacy_result["choices"][0]["finish_reason"]
        == chunked_result["choices"][0]["finish_reason"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True], ids=["batch", "chunked_prefill"])
async def test_stream_leaves_out_stop_token(monkeypatch, tmp_path, chunked):
    """A stop token is left out of the streamed text, as in the
    non-streaming result."""
    torch.manual_seed(2)
    overrides = {"enable_chunked_prefill": chunked}
    if chunked:
        overrides["prefill_chunk_size"] = 2
    model = _make_model(monkeypatch, tmp_path, _config(**overrides))
    assert isinstance(model._batch_scheduler, ChunkedPrefillScheduler) is chunked
    config = {"max_tokens": 8, "temperature": 0.0, "stream_interval": 1}
    tokens = (await _chat(model, "stop test", config))["choices"][0]["message"][
        "content"
    ].split()
    # Stop on the first token that does not appear earlier in the output.
    index = next(i for i in range(2, len(tokens)) if tokens[i] not in tokens[:i])
    config["stop_token_ids"] = [int(tokens[index])]

    result = await _chat(model, "stop test", config)
    text, finish_reason = await _stream_text_and_reason(model, "stop test", config)

    expected = " ".join(tokens[:index])
    assert result["choices"][0]["message"]["content"] == expected
    assert result["choices"][0]["finish_reason"] == "stop"
    assert text == expected
    assert finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True], ids=["batch", "chunked_prefill"])
async def test_scalar_stop_token_id_keeps_batch_alive(monkeypatch, tmp_path, chunked):
    """The API takes a single stop token id as well as a list. One request
    sending it must not fail the requests batched with it."""
    torch.manual_seed(2)
    model = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=chunked))
    config = {"max_tokens": 8, "temperature": 0.0}
    tokens = (await _chat(model, "stop test", config))["choices"][0]["message"][
        "content"
    ].split()
    index = next(i for i in range(2, len(tokens)) if tokens[i] not in tokens[:i])

    plain, scalar, other = await asyncio.gather(
        _chat(model, "stop test", config),
        _chat(model, "stop test", dict(config, stop_token_ids=int(tokens[index]))),
        _chat(model, "stop test", config),
    )

    assert scalar["choices"][0]["message"]["content"] == " ".join(tokens[:index])
    assert scalar["choices"][0]["finish_reason"] == "stop"
    for result in (plain, other):
        assert result["choices"][0]["message"]["content"] == " ".join(tokens)
        assert result["choices"][0]["finish_reason"] == "length"


@pytest.fixture
def lora_model(monkeypatch, tmp_path):
    """Load the same tiny model with the given LoRAs ("first" and "second")."""
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaForCausalLM

    torch.manual_seed(2)
    for name in ("first", "second"):
        lora_config = LoraConfig(
            r=8, lora_alpha=64, target_modules=["q_proj", "v_proj", "up_proj"]
        )
        lora_config.init_lora_weights = False  # Random weights change the output.
        lora = get_peft_model(LlamaForCausalLM(_llama_config()), lora_config)
        lora.save_pretrained(tmp_path / name)

    def load(*names, model_class=None, tokenizer=None, **overrides):
        torch.manual_seed(3)
        return _make_model(
            monkeypatch,
            tmp_path,
            _config(**overrides),
            tokenizer=tokenizer,
            model_class=model_class,
            peft_model=[LoRA(name, str(tmp_path / name)) for name in names],
        )

    return load


async def _lora_answers(model, *requests):
    """Serve ``(lora_name, max_tokens)`` requests together."""
    results = await asyncio.gather(
        *(
            _chat(
                model,
                "lora test",
                {"max_tokens": max_tokens, "temperature": 0.0, "lora_name": name},
            )
            for name, max_tokens in requests
        ),
        return_exceptions=True,
    )
    await model.stop_scheduler()
    return [
        (
            str(result)
            if isinstance(result, Exception)
            else result["choices"][0]["message"]["content"].split()
        )
        for result in results
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True], ids=["batch", "chunked_prefill"])
async def test_lora_name_selects_lora(lora_model, chunked):
    """Requests served together run with the LoRA each of them names, or with
    the first one if they name none."""
    options = {"enable_chunked_prefill": chunked}
    (first,) = await _lora_answers(lora_model("first", **options), (None, 8))
    (second,) = await _lora_answers(lora_model("second", **options), (None, 8))
    assert first != second

    results = await _lora_answers(
        lora_model("first", "second", **options),
        ("second", 8),
        ("first", 3),
        (None, 8),
        ("second", 5),
        ("other", 8),
        ("first", 8),
    )

    unknown = results.pop(4)
    assert results == [second, first[:3], first, second[:5], first]
    assert "LoRA `other` is not loaded" in unknown


@pytest.mark.asyncio
async def test_loras_do_not_share_a_prefix_cache(lora_model):
    options = {"enable_prefix_cache": True, "prefix_cache_min_tokens": 2}
    (second,) = await _lora_answers(lora_model("second", **options), (None, 8))
    model = lora_model("first", "second", **options)
    await _chat(model, "lora test", {"max_tokens": 1, "lora_name": "first"})
    assert await _lora_answers(model, ("second", 8)) == [second]


@pytest.mark.asyncio
async def test_completion_does_not_switch_lora_of_glm_chats(lora_model):
    """GLM chats call generate() themselves, always with the first LoRA."""
    prompt = BatchEncoding({"input_ids": torch.tensor([[3, 10, 17]])})
    tokenizer = _WordTokenizer()
    tokenizer.apply_chat_template = lambda *args, **kwargs: prompt
    model = lora_model(
        "first", "second", model_class=ChatglmPytorchChatModel, tokenizer=tokenizer
    )

    def chat():
        config = {"max_tokens": 8, "do_sample": False}
        answer = model.chat([{"role": "user", "content": "hello"}], config)
        return answer["choices"][0]["message"]["content"]

    before = chat()
    await model.generate("hello", {"max_tokens": 1, "lora_name": "second"})
    after = chat()
    await model.stop_scheduler()
    assert after == before


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True], ids=["batch", "chunked_prefill"])
async def test_ignore_eos_generates_past_end_tokens(monkeypatch, tmp_path, chunked):
    """ignore_eos keeps generating past the EOS token and the family's stop
    token ids, up to max_tokens."""
    torch.manual_seed(2)
    model = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=chunked))
    config = {"max_tokens": 8, "temperature": 0.0, "stream_interval": 1}
    tokens = (await _chat(model, "stop test", config))["choices"][0]["message"][
        "content"
    ].split()
    index = next(i for i in range(2, len(tokens)) if tokens[i] not in tokens[:i])
    end_token = int(tokens[index])
    model._tokenizer.eos_token_id = end_token
    model.model_family.stop_token_ids = [end_token]

    stopped = await _chat(model, "stop test", config)
    assert stopped["choices"][0]["message"]["content"] == " ".join(tokens[:index])
    assert stopped["choices"][0]["finish_reason"] == "stop"

    config["ignore_eos"] = True
    result = await _chat(model, "stop test", config)
    text, finish_reason = await _stream_text_and_reason(model, "stop test", config)

    assert result["choices"][0]["message"]["content"] == " ".join(tokens)
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["usage"]["completion_tokens"] == len(tokens)
    assert text == " ".join(tokens)
    assert finish_reason == "length"


@pytest.mark.asyncio
async def test_chunked_abort(monkeypatch, tmp_path):
    torch.manual_seed(3)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=True, prefill_chunk_size=4),
    )
    stream = await model.chat(
        [{"role": "user", "content": "abort me"}],
        {
            "max_tokens": 300,
            "temperature": 0.0,
            "stream": True,
            "request_id": "chunk-abort",
        },
    )
    assert await model.abort_request("chunk-abort") == "DONE"
    with pytest.raises(RuntimeError, match="aborted"):
        async for _chunk in stream:
            pass
    await model.stop_scheduler()


@pytest.mark.asyncio
async def test_chunked_hybrid_model(monkeypatch, tmp_path):
    """Hybrid linear/full attention caches need equal-length prefill chunks."""
    torch.manual_seed(4)
    legacy = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=False),
        hybrid=True,
    )
    torch.manual_seed(4)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
        hybrid=True,
    )
    capabilities = chunked.chunked_prefill_capabilities()
    assert capabilities is not None
    assert capabilities["uniform_prefill_chunks"] is True
    assert chunked._chunked_engine.traits.has_linear

    prompts = ["hybrid one", "hybrid two"]
    legacy_results = await asyncio.gather(
        *[
            _chat(legacy, prompt, {"max_tokens": 6, "temperature": 0.0})
            for prompt in prompts
        ]
    )
    chunked_results = await asyncio.gather(
        *[
            _chat(chunked, prompt, {"max_tokens": 6, "temperature": 0.0})
            for prompt in prompts
        ]
    )
    for legacy_result, chunked_result in zip(legacy_results, chunked_results):
        assert (
            legacy_result["choices"][0]["message"]["content"]
            == chunked_result["choices"][0]["message"]["content"]
        )
    await chunked.stop_scheduler()


@pytest.mark.asyncio
async def test_chunked_cache_memory_is_exact(monkeypatch, tmp_path):
    torch.manual_seed(5)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=True, prefill_chunk_size=3),
    )
    engine = model._chunked_engine
    result = await _chat(model, "memory check", {"max_tokens": 4, "temperature": 0.0})
    assert result["usage"]["completion_tokens"] == 4
    # Request finished and released its cache.
    assert engine.cache_memory_bytes() == 0

    request = object()
    cache = engine.pool.create(request)
    prompt_len = 7
    cache.reserve(prompt_len)
    cache.set_length(prompt_len)
    expected = 0
    for traits in engine.traits.layers:
        if not traits.attention:
            continue
        per_token = traits.num_heads * traits.head_dim * 2  # key + value
        capacity = engine.pool._block_size * (
            (prompt_len + engine.pool._block_size - 1) // engine.pool._block_size
        )
        expected += capacity * per_token * 2  # 2 bytes for bf16/fp16? see below
    # element size from the actual tensors
    element_size = None
    for traits in engine.traits.layers:
        if traits.attention:
            element_size = torch.tensor([], dtype=traits.kv_dtype).element_size()
            break
    expected *= element_size / 2
    assert cache.memory_bytes() == expected
    engine.pool.free(request)


@pytest.mark.asyncio
async def test_unsupported_cache_keeps_legacy_batching(monkeypatch, tmp_path):
    """A model returning a legacy tuple cache must keep the old scheduler."""
    from transformers import LlamaForCausalLM

    from ..core import PytorchChatModel

    model = PytorchChatModel("test-0", _family(), str(tmp_path), _config())
    inner = LlamaForCausalLM(_llama_config()).eval()
    tokenizer = _WordTokenizer()

    class LegacyCacheModel(torch.nn.Module):
        config = inner.config

        def get_memory_footprint(self):
            return 0

        def get_input_embeddings(self):
            return inner.get_input_embeddings()

        def forward(self, input_ids=None, use_cache=True, **kwargs):
            out = inner(input_ids=input_ids, use_cache=True)
            legacy = tuple((layer.keys, layer.values) for layer in out.cache.layers)
            return types.SimpleNamespace(logits=out.logits, past_key_values=legacy)

    monkeypatch.setattr(
        model, "_load_model", lambda **kwargs: (LegacyCacheModel(), tokenizer)
    )
    monkeypatch.setattr(model, "_get_full_prompt", lambda *args, **kwargs: "hello")
    model.load()
    assert isinstance(model._batch_scheduler, BatchScheduler)
    assert not isinstance(model._batch_scheduler, ChunkedPrefillScheduler)
    assert model.chunked_prefill_capabilities() is None


# ---------------------------------------------------------------------------
# Multimodal (processor based) models: text-only requests use chunked batching
# through the thread bridge, media requests keep the direct chat path.
# ---------------------------------------------------------------------------
class _FakeProcessor:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "hello"


def _make_multimodal_model(monkeypatch, tmp_path):
    from .....core import model as core_model
    from ..multimodal.core import PytorchMultiModalModel

    monkeypatch.setattr(
        core_model,
        "XINFERENCE_BATCHING_ALLOWED_VISION_MODELS",
        list(core_model.XINFERENCE_BATCHING_ALLOWED_VISION_MODELS) + ["test-vision"],
    )
    family = _family()
    family.model_name = "test-vision"
    family.model_ability = ["generate", "chat", "vision"]

    from transformers import LlamaForCausalLM

    inner = LlamaForCausalLM(_llama_config()).eval()

    class Model(PytorchMultiModalModel):
        def decide_device(self):
            self._device = torch.device("cpu")

        def load_processor(self):
            self._processor = _FakeProcessor()
            self._tokenizer = _WordTokenizer()

        def load_multimodal_model(self):
            self._model = inner

        def build_inputs_from_messages(self, messages, generate_config):
            return {}

        def build_generate_kwargs(self, generate_config):
            return {}

        def build_streaming_iter(self, messages, generate_config):
            return iter(()), 0

        def _get_full_prompt(self, messages, tools, generate_config):
            return "hello world"

        def build_prompt_token_ids(self, prompts, req_list):
            return [
                [(3 + sum(p.encode()) + i * 7) % 64 for i in range(9)] for p in prompts
            ]

    model = Model(
        "mm-0",
        family,
        str(tmp_path),
        _config(enable_chunked_prefill=True, prefill_chunk_size=3),
    )
    model.load()
    return model


@pytest.mark.asyncio
async def test_multimodal_text_request_uses_chunked_batching(monkeypatch, tmp_path):
    torch.manual_seed(6)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    try:
        assert isinstance(model._batch_scheduler, ChunkedPrefillScheduler)
        assert model._chunked_engine is not None
        messages = [{"role": "user", "content": "hello"}]
        result = model.chat(messages, {"max_tokens": 5, "temperature": 0.0})
        assert result["choices"][0]["message"]["content"]
        # streaming goes through the same bridge
        chunks = list(
            model.chat(messages, {"max_tokens": 5, "temperature": 0.0, "stream": True})
        )
        text = "".join(
            chunk["choices"][0]["delta"].get("content") or ""
            for chunk in chunks
            if chunk["choices"]
        )
        assert text == result["choices"][0]["message"]["content"]
    finally:
        model.stop()


@pytest.mark.asyncio
async def test_multimodal_media_request_keeps_direct_chat(monkeypatch, tmp_path):
    torch.manual_seed(7)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    direct_calls = []

    def fake_direct(messages, generate_config=None):
        direct_calls.append(messages)
        return {"direct": True}

    model.build_direct_chat_result = fake_direct
    media_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
            ],
        }
    ]
    assert model.chat(media_messages, {"max_tokens": 2}) == {"direct": True}
    assert len(direct_calls) == 1
    model.stop()


@pytest.mark.asyncio
async def test_chunked_sliding_window_model(monkeypatch, tmp_path):
    """Sliding-window layers keep only the last window-1 keys and stay exact."""
    torch.manual_seed(8)
    legacy = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=False),
        sliding=True,
    )
    torch.manual_seed(8)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
        sliding=True,
    )
    assert chunked._chunked_engine is not None
    capabilities = chunked.chunked_prefill_capabilities()
    assert capabilities is not None
    traits = chunked._chunked_engine.traits
    assert traits.has_sliding

    prompts = ["sliding one", "a longer sliding window prompt"]
    legacy_results = await asyncio.gather(
        *[
            _chat(legacy, prompt, {"max_tokens": 6, "temperature": 0.0})
            for prompt in prompts
        ]
    )
    chunked_results = await asyncio.gather(
        *[
            _chat(chunked, prompt, {"max_tokens": 6, "temperature": 0.0})
            for prompt in prompts
        ]
    )
    for legacy_result, chunked_result in zip(legacy_results, chunked_results):
        assert (
            legacy_result["choices"][0]["message"]["content"]
            == chunked_result["choices"][0]["message"]["content"]
        )
    await chunked.stop_scheduler()


def _prompt_ids(prompt: str) -> List[int]:
    length, seed = map(int, prompt.split(":"))
    rng = random.Random(seed * 7919 + length)
    return [rng.randrange(3, 64) for _ in range(length)]


def _sized_prompt_call(self, prompts, padding=False, **kwargs):
    if isinstance(prompts, str):
        prompts = [prompts]
    return types.SimpleNamespace(input_ids=[_prompt_ids(prompt) for prompt in prompts])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sliding, force_uniform",
    [(True, False), (True, True), (False, False)],
    ids=["sliding", "forced_uniform_control", "full_attention"],
)
async def test_mixed_length_prefill_keeps_first_token(
    monkeypatch, tmp_path, sliding, force_uniform
):
    """The short row has three tokens left while its neighbor still has five."""
    torch.manual_seed(0)
    monkeypatch.setattr(_WordTokenizer, "__call__", _sized_prompt_call)
    config = _config(prefill_chunk_size=5, max_num_batched_tokens=64)
    model = _make_model(monkeypatch, tmp_path, config, sliding=sliding)
    monkeypatch.setattr(
        model, "_get_full_prompt", lambda messages, tools, gen: messages[-1]["content"]
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)
    if force_uniform:
        scheduler._uniform_prefill_chunks = True

    original_step = scheduler.step
    original_launch = model._chunked_engine.launch_batch
    prefill_chunks = []

    async def gated_step():
        if len(scheduler._waiting_queue) < 2:
            return False
        scheduler.step = original_step
        return await original_step()

    def launch(group):
        prefill_chunks.append([n for req, n in group if req.is_prefill])
        return original_launch(group)

    long_prompt, short_prompt = "20:31", "13:32"
    generation = {"max_tokens": 1, "temperature": 0.0, "repetition_penalty": 1.0}
    with torch.inference_mode():
        ids = torch.tensor([_prompt_ids(short_prompt)])
        logits = model._model(input_ids=ids, use_cache=False).logits
        token = int(logits[0, -1].argmax())
    expected = "" if token == _WordTokenizer.eos_token_id else str(token)

    try:
        alone = await _chat(model, short_prompt, generation)
        monkeypatch.setattr(model._chunked_engine, "launch_batch", launch)
        scheduler.step = gated_step
        _, shared = await asyncio.wait_for(
            asyncio.gather(
                _chat(model, long_prompt, generation),
                _chat(model, short_prompt, generation),
            ),
            timeout=120,
        )
    finally:
        scheduler.step = original_step
        await model.stop_scheduler()

    assert alone["choices"][0]["message"]["content"] == expected
    assert shared["choices"][0]["message"]["content"] == expected
    assert [5, 5] in prefill_chunks
    assert any(len(set(chunks)) > 1 for chunks in prefill_chunks) == (not sliding)
    if not force_uniform:
        assert model.chunked_prefill_capabilities()["uniform_prefill_chunks"] is sliding


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [32, 33], ids=["at_context", "above_context"])
async def test_sliding_window_covers_context(monkeypatch, mocker, tmp_path, window):
    from ..chunked_prefill import ChunkedPrefillEngine

    probe = mocker.spy(ChunkedPrefillEngine, "_assert_close")
    torch.manual_seed(0)
    config = _mistral_config()
    config.max_position_embeddings = 32
    config.sliding_window = window
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            prefill_chunk_size=20, max_num_batched_tokens=22, enable_prefix_cache=True
        ),
        sliding=True,
        mistral_config=config,
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)
    capabilities = model.chunked_prefill_capabilities()
    assert capabilities["uniform_prefill_chunks"] is False
    assert model._chunked_engine.traits.has_sliding
    assert capabilities["decode_cache"] is False
    assert capabilities["prefix_cache"] is False

    assert all(
        not call.args[1].startswith("equal-chunk") for call in probe.call_args_list
    )

    monkeypatch.setattr(_WordTokenizer, "__call__", _sized_prompt_call)
    monkeypatch.setattr(model, "_get_full_prompt", lambda prompt, *_: prompt)

    async def submit(prompt):
        result = asyncio.get_running_loop().create_future()
        await scheduler.add_request(
            prompt, result, "generate", {"max_tokens": 1, "temperature": 0.0}
        )
        return result

    try:
        cached = await submit("23:31")
        assert await scheduler.step()
        assert not cached.done()
        # (22 cached, 1 new) and (0 cached, 11 new) would occupy 33 columns.
        fresh = await submit("11:32")
        launch = mocker.spy(model._chunked_engine, "launch_batch")
        assert await scheduler.step()
        assert cached.result() and fresh.result()
        assert launch.call_count == (2 if window == 32 else 1)
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("hybrid", [False, True])
async def test_decode_cache_membership_change(monkeypatch, tmp_path, hybrid):
    """One request finishing earlier must not corrupt the others' cache.

    This exercises flushing a persistent decode batch cache back into the
    per-request exact storage and rebuilding it with the remaining requests.
    """
    torch.manual_seed(10)
    legacy = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=False),
        hybrid=hybrid,
    )
    torch.manual_seed(10)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
        hybrid=hybrid,
    )
    assert chunked._chunked_engine is not None
    capabilities = chunked.chunked_prefill_capabilities()
    assert capabilities is not None
    if hybrid:
        # hybrid models must use equal chunks, still fine here
        assert capabilities["uniform_prefill_chunks"] is True

    prompts = ["short finish", "medium finish", "long finish"]
    max_tokens = [2, 5, 8]
    legacy_results = await asyncio.gather(
        *[
            _chat(legacy, prompt, {"max_tokens": n, "temperature": 0.0})
            for prompt, n in zip(prompts, max_tokens)
        ]
    )
    chunked_results = await asyncio.gather(
        *[
            _chat(chunked, prompt, {"max_tokens": n, "temperature": 0.0})
            for prompt, n in zip(prompts, max_tokens)
        ]
    )
    for prompt, legacy_result, chunked_result in zip(
        prompts, legacy_results, chunked_results
    ):
        assert (
            legacy_result["choices"][0]["message"]["content"]
            == chunked_result["choices"][0]["message"]["content"]
        ), prompt
        assert legacy_result["usage"] == chunked_result["usage"], prompt
    await chunked.stop_scheduler()


@pytest.mark.asyncio
async def test_prefix_cache_repeated_prompt(monkeypatch, tmp_path):
    torch.manual_seed(21)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
            enable_prefix_cache=True,
            prefix_cache_min_tokens=4,
        ),
    )
    assert model._chunked_engine is not None
    engine = model._chunked_engine
    assert engine._prefix_cache is not None
    prompt = "repeat this prompt twice"
    first = await _chat(model, prompt, {"max_tokens": 4, "temperature": 0.0})
    second = await _chat(model, prompt, {"max_tokens": 4, "temperature": 0.0})
    stats = model.chunked_prefill_stats()
    assert stats.get("prefix_cache_hits", 0) >= 1
    assert stats.get("prefix_cache_saved_tokens", 0) >= 4
    assert (
        first["choices"][0]["message"]["content"]
        == second["choices"][0]["message"]["content"]
    )
    assert first["usage"] == second["usage"]
    await model.stop_scheduler()


@pytest.mark.parametrize("hybrid", [False, True])
def test_prefix_cache_byte_budget(monkeypatch, tmp_path, hybrid):
    from ..kv_cache import RequestKVCache
    from ..prefix_cache import PrefixCache

    engine = _make_model(
        monkeypatch, tmp_path, _config(), hybrid=hybrid
    )._chunked_engine
    ids = list(range(3, 12))
    src = RequestKVCache(engine.traits, block_size=1)
    src.reserve(len(ids))
    engine._forward_arrays([src], [ids])
    # Include any fixed-size conv/recurrent states, but not unused capacity.
    size = src.memory_bytes()
    src.reserve(len(ids) + 32)
    assert src.memory_bytes() > size

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("allocated a snapshot that cannot fit")

    small = PrefixCache(engine.traits, block_size=64, max_bytes=size - 1, min_tokens=1)
    with monkeypatch.context() as patch:
        patch.setattr(RequestKVCache, "_grow_attention", unexpected_allocation)
        patch.setattr(torch.Tensor, "clone", unexpected_allocation)
        assert not small.add(ids, src)
    assert len(small) == small.memory_bytes == 0

    exact = PrefixCache(engine.traits, block_size=64, max_bytes=size, min_tokens=1)
    assert exact.add(ids, src)
    _, entry = exact.match(ids)
    assert entry.cache.memory_bytes() == exact.memory_bytes == size
    engine._forward_arrays([src], [[12]])
    assert not exact.add(ids + [12], src)
    assert exact.match(ids) == (len(ids), entry)
    assert exact.memory_bytes == size


def test_prefix_cache_partial_snapshot_and_restore(monkeypatch):
    from ..kv_cache import RequestKVCache
    from ..prefix_cache import PrefixCache

    engine = _continuation_engine("llama")
    assert engine.probe()
    ids = list(range(3, 19))
    src = RequestKVCache(engine.traits, block_size=1)
    src.reserve(len(ids))
    engine._forward_arrays([src], [ids])
    size = src.memory_bytes()
    cache = PrefixCache(engine.traits, block_size=64, max_bytes=size, min_tokens=1)
    assert cache.add(ids, src)
    _, first = cache.match(ids)

    # Replacing a full cache must free the old buffers before copying any KV.
    copy_from = RequestKVCache.copy_from

    def check_eviction(dst, source, length):
        assert first.cache.memory_bytes() == cache.memory_bytes == 0
        copy_from(dst, source, length)

    with monkeypatch.context() as patch:
        patch.setattr(RequestKVCache, "copy_from", check_eviction)
        assert cache.add(ids[:12], src)
    matched, entry = cache.match(ids)
    assert matched == 12 and cache.memory_bytes == size * 3 // 4

    # The next eviction removes the entry that is itself the copy source.
    assert cache.add(ids[:8], entry.cache)
    matched, entry = cache.match(ids)
    assert matched == 8 and cache.memory_bytes == size // 2

    dst = RequestKVCache(engine.traits)
    dst.reserve(len(ids))
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", lambda *_: pytest.fail("redundant clone"))
        dst.copy_from(entry.cache, 7)
    for layer in engine.traits.layers:
        for expected, actual in zip(
            src.attention_state(layer.idx), dst.attention_state(layer.idx)
        ):
            assert torch.equal(expected[:, :, :7, :], actual)


@pytest.mark.asyncio
@pytest.mark.parametrize("hybrid", [False, True])
async def test_prefix_cache_copy_states(monkeypatch, tmp_path, hybrid):
    torch.manual_seed(22)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
            enable_prefix_cache=True,
            prefix_cache_min_tokens=2,
        ),
        hybrid=hybrid,
    )
    engine = model._chunked_engine
    assert engine is not None and engine._prefix_cache is not None
    ids = [5, 9, 13, 21, 34, 55, 8, 3, 12]
    tokenizer = model._tokenizer
    src_owner = types.SimpleNamespace()
    src = engine._pool.create(src_owner)
    src.reserve(len(ids))
    engine._forward_arrays([src], [ids])
    tokens = tuple(int(token) for token in ids)
    assert engine._prefix_cache.add(tokens, src)
    matched, entry = engine._prefix_cache.match(tokens)
    assert matched == len(ids) and entry is not None

    dst_owner = types.SimpleNamespace()
    dst = engine._pool.create(dst_owner)
    dst.reserve(len(ids))
    dst.copy_from(entry.cache, len(ids))
    assert dst.length == len(ids)

    def check_copies(original, saved, restored):
        assert torch.equal(original, saved) and torch.equal(saved, restored)
        tensors = (original, saved, restored)
        assert len({t.untyped_storage().data_ptr() for t in tensors}) == 3

    for layer_traits in engine._traits.layers:
        if layer_traits.attention:
            src_state = src.attention_state(layer_traits.idx)
            cached_state = entry.cache.attention_state(layer_traits.idx)
            dst_state = dst.attention_state(layer_traits.idx)
            assert src_state and cached_state and dst_state
            for states in zip(src_state, cached_state, dst_state):
                check_copies(*states)
        if layer_traits.linear:
            src_linear = src.linear_state(layer_traits.idx)
            cached_linear = entry.cache.linear_state(layer_traits.idx)
            dst_linear = dst.linear_state(layer_traits.idx)
            for kind in ("conv", "rec"):
                for state_idx, tensor in src_linear[kind].items():
                    check_copies(
                        tensor,
                        cached_linear[kind][state_idx],
                        dst_linear[kind][state_idx],
                    )

    next_token = 7
    src_logits = engine._forward_arrays([src], [[next_token]])
    dst_logits = engine._forward_arrays([dst], [[next_token]])
    assert torch.allclose(src_logits, dst_logits, atol=1e-6)
    assert tokenizer is not None
    await model.stop_scheduler()


def _fake_req(tokens, seq=0):
    return types.SimpleNamespace(
        extra_kwargs={
            "chunk_prompt_tokens": list(tokens),
            "chunk_accept_seq": seq,
        },
        prompt_tokens=list(tokens),
        is_prefill=True,
        stopped=False,
    )


def _bare_scheduler():
    from ....scheduler.chunked import ChunkedPrefillScheduler

    scheduler = object.__new__(ChunkedPrefillScheduler)
    scheduler._lpm_enabled = True
    scheduler._prefix_min_tokens = 4
    return scheduler


def test_lpm_ranking_and_in_batch_sharing(monkeypatch):
    from ....scheduler.chunked import _MAX_PREFIX_DEFERRALS

    scheduler = _bare_scheduler()
    matches = {}
    monkeypatch.setattr(
        scheduler,
        "_candidate_prefix_match",
        lambda req: matches.get(id(req), 0),
    )

    req_a = _fake_req([1, 2, 3, 4, 5, 6], seq=0)
    req_b = _fake_req([1, 2, 3, 4, 5, 7], seq=1)
    req_c = _fake_req([9, 9, 9], seq=2)
    matches.update({id(req_a): 0, id(req_b): 5, id(req_c): 2})
    ranked = scheduler._rank_candidates([req_a, req_b, req_c])
    assert ranked == [req_b, req_c, req_a]

    # A follower sharing an uncached prefix with a running prefill is deferred
    # for a bounded number of steps, then admitted anyway (no starvation).
    scheduler._lpm_enabled = True
    leader = _fake_req([1, 2, 3, 4, 5, 1, 2])
    follower = _fake_req([1, 2, 3, 4, 5, 8], seq=1)
    matches[id(follower)] = 0
    for step in range(_MAX_PREFIX_DEFERRALS):
        selected = scheduler._select_candidates([follower], 1, [leader])
        assert selected == [], step
        assert follower.extra_kwargs["chunk_prefix_deferrals"] == step + 1
    selected = scheduler._select_candidates([follower], 1, [leader])
    assert selected == [follower]
    assert follower.extra_kwargs["chunk_prefix_deferrals"] == 0

    # Once the prefix is cached the follower is admitted immediately.
    monkeypatch.setattr(scheduler, "_candidate_prefix_match", lambda req: 5)
    follower.extra_kwargs["chunk_prefix_deferrals"] = 0
    assert scheduler._select_candidates([follower], 1, [leader]) == [follower]


def test_prefill_schedule_policy(monkeypatch, tmp_path):
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)
    long_req = _fake_req([], seq=0)
    short_req = _fake_req([], seq=1)
    remaining = {id(long_req): 100, id(short_req): 2}
    monkeypatch.setattr(
        model, "chunked_prefill_remaining", lambda req: remaining[id(req)]
    )
    scheduler._prefill_schedule_policy = "shortest_remaining"
    specs = scheduler._plan_prefill_chunks([long_req, short_req], 16)
    assert [spec[0] for spec in specs][0] is short_req
    scheduler._prefill_schedule_policy = "fcfs"
    specs = scheduler._plan_prefill_chunks([long_req, short_req], 16)
    assert [spec[0] for spec in specs][0] is long_req


@pytest.mark.asyncio
async def test_async_prompt_prefetch(monkeypatch, tmp_path):
    torch.manual_seed(51)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    engine = model._chunked_engine
    assert engine is not None
    calls = []
    original = engine.prefetch_requests

    def counting(reqs):
        calls.append(len(reqs))
        return original(reqs)

    monkeypatch.setattr(engine, "prefetch_requests", counting)
    result = await _chat(
        model, "prefetch this prompt", {"max_tokens": 3, "temperature": 0.0}
    )
    assert calls, "prompt preparation did not run on the worker thread"
    assert result["choices"][0]["message"]["content"]
    await model.stop_scheduler()


@pytest.mark.asyncio
async def test_overlap_multi_batch_equivalence(monkeypatch, tmp_path):
    """A step with several physical batches must not change the outputs."""
    torch.manual_seed(52)
    legacy = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=False))
    torch.manual_seed(52)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=8,
        ),
    )
    prompts = ["overlap one", "overlap two", "overlap three"]
    config = {"max_tokens": 4, "temperature": 0.0}
    legacy_results = await asyncio.gather(*[_chat(legacy, p, config) for p in prompts])
    chunked_results = await asyncio.gather(
        *[_chat(chunked, p, config) for p in prompts]
    )
    for legacy_result, chunked_result in zip(legacy_results, chunked_results):
        assert (
            legacy_result["choices"][0]["message"]["content"]
            == chunked_result["choices"][0]["message"]["content"]
        )
        assert legacy_result["usage"] == chunked_result["usage"]
    await chunked.stop_scheduler()


def test_exact_cache_memory_for_mixed_lengths(monkeypatch, tmp_path):
    """A short request must not pay for a long request's KV padding.

    The previous step batching padded every row of a physical batch to the
    longest prompt.  With exact per-request storage the persistent KV of a long
    (200 tokens) + short (20 tokens) pair is block-rounded exact: 256 + 64
    tokens instead of 2 x 256.
    """
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=64,
            max_num_batched_tokens=512,
            kv_cache_block_size=64,
        ),
    )
    engine = model._chunked_engine
    assert engine is not None and engine.pool is not None
    kv_bytes = engine.kv_bytes_per_token()
    assert kv_bytes > 0
    long_ids = [(i * 7 + 3) % 64 for i in range(200)]
    short_ids = [(i * 5 + 1) % 64 for i in range(20)]
    pool = engine.pool
    long_owner = types.SimpleNamespace()
    long_cache = pool.create(long_owner)
    long_cache.reserve(len(long_ids))
    engine._forward_arrays([long_cache], [long_ids])
    short_owner = types.SimpleNamespace()
    short_cache = pool.create(short_owner)
    short_cache.reserve(len(short_ids))
    engine._forward_arrays([short_cache], [short_ids])

    assert long_cache.length == len(long_ids)
    assert short_cache.length == len(short_ids)
    long_alloc = 256  # ceil(200 / 64) * 64
    short_alloc = 64  # ceil(20 / 64) * 64
    exact_bytes = (long_alloc + short_alloc) * kv_bytes
    legacy_padded_bytes = 2 * long_alloc * kv_bytes
    assert pool.memory_bytes() == exact_bytes
    assert exact_bytes < legacy_padded_bytes
    stats = model.chunked_prefill_stats()
    assert stats["peak_cache_memory_bytes"] == pytest.approx(float(exact_bytes))


def test_mixed_length_padding_is_bounded(monkeypatch, tmp_path):
    """Even when a long and a short request share one forward, the transient
    padding is bounded by ``max_padding_ratio`` (persistent KV stays exact)."""
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=64,
            max_num_batched_tokens=512,
            max_padding_ratio=3.0,
        ),
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)

    def make_req(n: int):
        return types.SimpleNamespace(extra_kwargs={"chunked_cache_len": n})

    long_req, short_req = make_req(200), make_req(20)
    specs = [(long_req, 1), (short_req, 1)]

    # With a generous ratio the pair shares one forward, but the padded slots
    # must stay within (1 + ratio) x real tokens.
    scheduler._max_padding_ratio = 3.0
    batches = scheduler._bucket(
        specs, scheduler._decode_padded_len, max_padded_tokens=100000
    )
    for batch in batches:
        real = sum(
            req.extra_kwargs["chunked_cache_len"] + 1 for req, _tokens in batch.specs
        )
        assert batch.padded_slots <= (1.0 + scheduler._max_padding_ratio) * real

    # Zero tolerance splits the pair: each row only pays for its own tokens.
    scheduler._max_padding_ratio = 0.0
    batches = scheduler._bucket(
        specs, scheduler._decode_padded_len, max_padded_tokens=100000
    )
    assert len(batches) == 2
    for batch in batches:
        real = sum(
            req.extra_kwargs["chunked_cache_len"] + 1 for req, _tokens in batch.specs
        )
        assert batch.padded_slots == real


# ---------------------------------------------------------------------------
# Review findings regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_preparation_failure_delivers_error(monkeypatch, tmp_path):
    """A chat-template failure during async preparation must complete the
    request (error) instead of silently dropping it from the waiting queue."""
    torch.manual_seed(61)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)

    def full_prompt(messages, tools, generate_config):
        if any("boom" in str(message.get("content")) for message in messages):
            raise ValueError("template exploded")
        return "hello"

    monkeypatch.setattr(model, "_get_full_prompt", full_prompt)

    results = await asyncio.gather(
        _chat(model, "boom prompt", {"max_tokens": 2, "request_id": "bad-req"}),
        _chat(model, "fine prompt", {"max_tokens": 2}),
        return_exceptions=True,
    )
    assert isinstance(results[0], Exception)
    assert "template exploded" in str(results[0])
    assert not isinstance(results[1], Exception)
    assert "bad-req" not in scheduler._id_to_req

    # the same request id can be reused after the failure was delivered
    retried = await _chat(
        model, "fine prompt", {"max_tokens": 2, "request_id": "bad-req"}
    )
    assert retried["choices"][0]["message"]["content"]
    assert "bad-req" not in scheduler._id_to_req
    await model.stop_scheduler()


@pytest.mark.asyncio
async def test_prompt_preparation_failure_stream_reports_error(monkeypatch, tmp_path):
    torch.manual_seed(62)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)

    def full_prompt(messages, tools, generate_config):
        raise ValueError("stream template exploded")

    monkeypatch.setattr(model, "_get_full_prompt", full_prompt)
    stream = await model.chat(
        [{"role": "user", "content": "boom"}],
        {"max_tokens": 2, "stream": True, "request_id": "bad-stream"},
    )
    saw_error = False
    try:
        async for _chunk in stream:
            pass
    except Exception as exc:  # the queue surfaces stream errors as exceptions
        saw_error = True
        assert "stream template exploded" in str(exc)
    assert saw_error
    assert "bad-stream" not in scheduler._id_to_req
    await model.stop_scheduler()


def test_adapter_prompt_gate(monkeypatch, tmp_path):
    """Adapters returning message lists (custom prefill inputs) must not select
    chunked batching unless they also override the tokenizer hook."""
    from ..core import PytorchChatModel

    class _MessagesChat(PytorchChatModel):
        def _get_full_prompt(self, messages, tools, generate_config):
            return messages

    class _CustomHookChat(_MessagesChat):
        def build_prompt_token_ids(self, prompts, req_list):
            return [[1]]

    instance = object.__new__(_MessagesChat)
    assert instance.supports_chunked_prompt_preparation() is False
    custom = object.__new__(_CustomHookChat)
    assert custom.supports_chunked_prompt_preparation() is True
    # the plain chat model keeps the default string prompt path
    plain = object.__new__(PytorchChatModel)
    assert plain.supports_chunked_prompt_preparation() is True


@pytest.mark.asyncio
async def test_custom_prompt_adapter_falls_back_to_legacy(monkeypatch, tmp_path):
    from ..core import PytorchChatModel

    class _MessagesAdapter(PytorchChatModel):
        def _get_full_prompt(self, messages, tools, generate_config):
            return messages

    model = _MessagesAdapter(
        "adapter-0",
        _family(),
        str(tmp_path),
        _config(enable_chunked_prefill=True, prefill_chunk_size=3),
    )
    from transformers import LlamaForCausalLM

    inner = LlamaForCausalLM(_llama_config()).eval()

    def _load(**kwargs):
        return inner, _WordTokenizer()

    monkeypatch.setattr(model, "_load_model", _load)
    model.load()
    try:
        assert model._chunked_engine is None
        assert isinstance(model._batch_scheduler, BatchScheduler)
    finally:
        model.stop()


async def _stream_text_and_reason(model, prompt, config):
    stream = await model.chat(
        [{"role": "user", "content": prompt}], dict(config, stream=True)
    )
    deltas = []
    finish_reason = None
    async for chunk in stream:
        choice = chunk["choices"][0] if chunk.get("choices") else {}
        delta = choice.get("delta") or {}
        deltas.append(delta.get("content") or "")
        if choice.get("finish_reason") is not None:
            finish_reason = choice["finish_reason"]
    return "".join(deltas), finish_reason


@pytest.mark.asyncio
async def test_stop_string_at_max_tokens_parity(monkeypatch, tmp_path):
    """A stop string completed on the last allowed token wins over the length
    cap, exactly like the legacy step batching."""
    torch.manual_seed(63)
    legacy = _make_model(monkeypatch, tmp_path, _config(enable_chunked_prefill=False))
    torch.manual_seed(63)
    chunked = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    prompt = "stop boundary prompt"
    base_config = {"max_tokens": 6, "temperature": 0.0}
    baseline = await _chat(legacy, prompt, base_config)
    text = baseline["choices"][0]["message"]["content"]
    assert text

    # choose a suffix that only occurs at the end of the generated text, so the
    # stop string completes exactly on the last allowed token
    stop_str = None
    for length in range(1, min(len(text), 8) + 1):
        candidate = text[-length:]
        if text.find(candidate) == len(text) - length:
            stop_str = candidate
            break
    assert stop_str, f"no unique suffix in {text!r}"
    expected_text = text[: -len(stop_str)]

    stop_config = {"max_tokens": 6, "temperature": 0.0, "stop": [stop_str]}
    legacy_result = await _chat(legacy, prompt, stop_config)
    chunked_result = await _chat(chunked, prompt, stop_config)
    legacy_content = legacy_result["choices"][0]["message"]["content"]
    chunked_content = chunked_result["choices"][0]["message"]["content"]
    assert legacy_content == expected_text, f"legacy={legacy_content!r}"
    assert chunked_content == legacy_content
    assert chunked_result["choices"][0]["finish_reason"] == "stop"
    assert chunked_result["usage"] == legacy_result["usage"]

    legacy_stream = await _stream_text_and_reason(legacy, prompt, stop_config)
    chunked_stream = await _stream_text_and_reason(chunked, prompt, stop_config)
    assert chunked_stream == legacy_stream
    assert chunked_stream[1] == "stop"

    await legacy.stop_scheduler()
    await chunked.stop_scheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_chunked_prefill", [False, True])
async def test_stream_does_not_send_partial_stop_string(
    monkeypatch, tmp_path, enable_chunked_prefill
):
    """A stop string that spans tokens must not leak its start into the
    stream before the later tokens complete it."""
    torch.manual_seed(63)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=enable_chunked_prefill),
    )
    prompt = "partial stop prompt"
    config = {"max_tokens": 6, "temperature": 0.0, "stream_interval": 1}
    text = (await _chat(model, prompt, config))["choices"][0]["message"]["content"]
    # The word tokenizer decodes one number per token, so the last two words
    # come from two tokens.
    words = text.split(" ")
    stop_str = " ".join(words[-2:])
    assert text.find(stop_str) == len(text) - len(stop_str), text

    stream = await _stream_text_and_reason(model, prompt, dict(config, stop=[stop_str]))
    assert stream == (text[: -len(stop_str)], "stop")
    await model.stop_scheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_chunked_prefill", [False, True])
async def test_stream_sends_role_once_while_stop_prefix_is_held(
    monkeypatch, tmp_path, enable_chunked_prefill
):
    """Holding a stop prefix from the first token on must not repeat the
    opening role delta."""
    torch.manual_seed(63)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=enable_chunked_prefill),
        tokenizer=_PiecesTokenizer(["5", "2", "2", "2", "2", "2"]),
    )
    config = {"max_tokens": 6, "temperature": 0.0, "stream_interval": 1}
    text, chunks = await _stream_text(model, "role prompt", dict(config, stop=["522"]))
    roles = [
        chunk["choices"][0]["delta"]["role"]
        for chunk in chunks
        if chunk["choices"] and "role" in chunk["choices"][0]["delta"]
    ]
    assert roles == ["assistant"]
    assert text == ""
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    await model.stop_scheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_chunked_prefill", [False, True])
@pytest.mark.parametrize(
    "pieces,stop,expected",
    [
        # "Hello world", "Hello world " and then "Hello world!": cleanup drops
        # the space before "!".
        (["Hello", " world", " ", "!", " Bye", "."], " world!", ("Hello", "stop")),
        # GPT-2 ids [15496, 995, 705, 220, 0] decode to "Hello world '", then
        # "Hello world'" (" ' " collapses) and then "Hello world '!" (" !" takes
        # the space first, so the one before "'" comes back).
        (["Hello", " world", " '", " ", "!", " Bye"], " world '!", ("Hello", "stop")),
        # The apostrophe sent at "Hello world'" would be repeated once the
        # space before it comes back.
        (
            ["Hello", " world", " '", " ", "!", " Bye"],
            "xyz",
            ("Hello world '! Bye", "length"),
        ),
        # GPT-2 ids [15496, 995, 705, 85, 68] decode to "Hello world '", then
        # "Hello world 'v" and then "Hello world've": the stop appears before
        # the last character once the "e" lets cleanup remove the space.
        (["Hello", " world", " '", "v", "e", " Bye"], "world'", ("Hello ", "stop")),
        # The same with the stop further from the end.
        (["Hello", " world", " '", "v", "e", " Bye"], "rld'", ("Hello wo", "stop")),
        # Cleanup leaves two spaces before the apostrophe until the "!" brings
        # back the third, which completes a stop that ends in spaces.
        (
            ["Hello", " world", "   ' ", "!", " Bye", "."],
            "world   ",
            ("Hello ", "stop"),
        ),
        # "Hello n '" becomes "Hellon't": " ' " collapses and leaves " n't", so
        # the space four characters from the end goes too.
        (["Hello", " n", " '", " t", " Bye", "."], "xyz", ("Hellon't Bye.", "length")),
    ],
)
async def test_stream_holds_stop_prefix_through_space_cleanup(
    monkeypatch, tmp_path, enable_chunked_prefill, pieces, stop, expected
):
    """Space cleanup changes the end of the text when the next token arrives,
    so the start of the stop string must stay held until it completes."""
    torch.manual_seed(63)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=enable_chunked_prefill),
        tokenizer=_PiecesTokenizer(pieces),
    )
    config = {"max_tokens": 6, "temperature": 0.0, "stop": [stop]}
    content = (await _chat(model, "cleanup prompt", config))["choices"][0]["message"][
        "content"
    ]
    assert content == expected[0]
    stream = await _stream_text_and_reason(
        model, "cleanup prompt", dict(config, stream_interval=1)
    )
    assert stream == expected
    await model.stop_scheduler()


def test_qwen2_vl_chunked_prompt_keeps_template_kwargs():
    """The chunked tokenizer hook must forward per-request chat template kwargs
    (e.g. enable_thinking) to the processor, like direct chat does."""
    from ..multimodal.qwen2_vl import Qwen2VLChatModel

    model = object.__new__(Qwen2VLChatModel)
    calls = []

    class _RecordingProcessor:
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, **kwargs
        ):
            calls.append(dict(kwargs))
            return "rendered"

        def __call__(
            self,
            text=None,
            images=None,
            videos=None,
            padding=False,
            return_tensors="pt",
        ):
            return {"input_ids": torch.tensor([[7, 8, 9]])}

    model._processor = _RecordingProcessor()
    model.reasoning_parser = None
    model.model_family = types.SimpleNamespace(model_name="qwen3.5", chat_template=None)
    reqs = [
        types.SimpleNamespace(
            generate_config={"chat_template_kwargs": {"enable_thinking": True}}
        ),
        types.SimpleNamespace(
            generate_config={"chat_template_kwargs": {"enable_thinking": False}}
        ),
    ]
    prompts = [
        [{"role": "user", "content": "think"}],
        [{"role": "user", "content": "no think"}],
    ]
    token_ids = model.build_prompt_token_ids(prompts, reqs)
    assert token_ids == [[7, 8, 9], [7, 8, 9]]
    assert calls[0]["enable_thinking"] is True
    assert calls[1]["enable_thinking"] is False


def test_multimodal_adapter_can_reach_model_actor(tmp_path):
    import pickle

    from ..multimodal.qwen2_vl import Qwen2VLChatModel

    model = Qwen2VLChatModel("mm-0", _family(), str(tmp_path), _config())
    restored = pickle.loads(pickle.dumps(model))
    assert restored.runtime_load() is None


def test_multimodal_runner_is_singleton(monkeypatch, tmp_path):
    """Concurrent first calls must create exactly one runner/loop thread."""
    import concurrent.futures
    import threading

    torch.manual_seed(64)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            runners = list(pool.map(lambda _: model._get_chunked_runner(), range(8)))
        assert len({id(runner) for runner in runners}) == 1
        names = [
            thread.name
            for thread in threading.enumerate()
            if thread.name.startswith("xinference-chunked-")
        ]
        assert names == [f"xinference-chunked-{model.model_uid}"]

        def chat(index):
            return model.chat(
                [{"role": "user", "content": f"hello {index}"}],
                {"max_tokens": 2, "temperature": 0.0},
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(chat, range(2)))
        assert all(result["choices"][0]["message"]["content"] for result in results)
    finally:
        model.stop()


@pytest.mark.asyncio
async def test_multimodal_abort_dispatches_to_runner_loop(monkeypatch, tmp_path):
    """abort_request from the actor loop must be dispatched to the runner loop
    instead of touching its asyncio state from another loop."""
    torch.manual_seed(65)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    try:
        result = model.chat([{"role": "user", "content": "warm up"}], {"max_tokens": 2})
        assert result["choices"][0]["message"]["content"]
        assert model._chunked_runner is not None
        unknown = await model.abort_request("missing-request-id")
        assert unknown in ("NOT_FOUND", None)
    finally:
        model.stop()


@pytest.mark.asyncio
async def test_multimodal_abort_during_prompt_preparation(monkeypatch, tmp_path):
    """Abort while the prompt preparation is still pending: the caller must
    terminate and the scheduler must release the request id and KV cache."""
    import threading
    import time

    torch.manual_seed(66)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    engine = model._chunked_engine
    assert engine is not None
    gate = threading.Event()
    original_prefetch = engine.prefetch_requests

    def slow_prefetch(req_list):
        gate.wait(10.0)
        return original_prefetch(req_list)

    monkeypatch.setattr(engine, "prefetch_requests", slow_prefetch)
    outcome = {}

    def run():
        try:
            outcome["chunks"] = list(
                model.chat(
                    [{"role": "user", "content": "abort prep"}],
                    {"max_tokens": 3, "stream": True, "request_id": "abort-prep"},
                )
            )
        except Exception as exc:  # noqa: BLE001 - abort surfaces as an error
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.3)
    try:
        aborted = await model.abort_request("abort-prep")
        assert aborted is not None
    finally:
        gate.set()
        thread.join(timeout=15)
    try:
        assert not thread.is_alive()
        assert "error" in outcome or outcome.get("chunks") is not None
        scheduler = model._batch_scheduler
        assert scheduler is not None
        assert "abort-prep" not in scheduler._id_to_req
    finally:
        model.stop()


# ---------------------------------------------------------------------------
# Second review round regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_failure_isolated_and_rendered_once(monkeypatch, tmp_path):
    """A template/processor failure belongs to its request only, and a valid
    neighbour admitted in the same step is rendered exactly once."""
    torch.manual_seed(70)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=3,
            max_num_batched_tokens=16,
        ),
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)

    rendered = []

    def full_prompt(messages, tools, generate_config):
        text = messages[0]["content"] if messages else ""
        rendered.append(text)
        if "reject" in text:
            raise ValueError("No user query found in messages")
        return "hello"

    monkeypatch.setattr(model, "_get_full_prompt", full_prompt)

    # Hold the scheduler until both requests are queued so they share one
    # admission step.
    gate = asyncio.Event()
    original_step = scheduler.step

    async def gated_step():
        if not gate.is_set():
            await gate.wait()
        return await original_step()

    monkeypatch.setattr(scheduler, "step", gated_step)

    bad_task = asyncio.create_task(
        _chat(model, "reject me", {"max_tokens": 2, "request_id": "bad-prompt"})
    )
    good_task = asyncio.create_task(
        _chat(model, "fine prompt", {"max_tokens": 2, "request_id": "good-prompt"})
    )
    for _ in range(300):
        if len(scheduler._waiting_queue) >= 2:
            break
        await asyncio.sleep(0.01)
    assert len(scheduler._waiting_queue) == 2
    gate.set()

    results = await asyncio.gather(bad_task, good_task, return_exceptions=True)
    assert isinstance(results[0], Exception)
    assert "No user query found" in str(results[0])
    assert isinstance(results[1], dict)
    assert results[1]["choices"][0]["message"]["content"]
    # the valid prompt was rendered during the async preparation, not again on
    # the scheduler loop
    assert rendered.count("fine prompt") == 1
    assert "bad-prompt" not in scheduler._id_to_req
    assert "good-prompt" not in scheduler._id_to_req
    await model.stop_scheduler()


@pytest.mark.asyncio
async def test_abort_with_canceled_future_completes_siblings(monkeypatch, tmp_path):
    """A cancelled caller future must not interrupt delivery of the other
    requests aborted in the same sweep."""
    import concurrent.futures

    from ....scheduler.core import XINFERENCE_NON_STREAMING_ABORT_FLAG

    torch.manual_seed(71)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=True, prefill_chunk_size=3),
    )
    scheduler = model._batch_scheduler
    assert isinstance(scheduler, ChunkedPrefillScheduler)
    await scheduler.start()

    messages = [{"role": "user", "content": "abort test"}]
    first = concurrent.futures.Future()
    second = concurrent.futures.Future()
    await scheduler.add_request(
        messages, first, "chat", {"max_tokens": 2, "request_id": "abort-a"}
    )
    await scheduler.add_request(
        messages, second, "chat", {"max_tokens": 2, "request_id": "abort-b"}
    )
    first.cancel()
    await scheduler.abort_request("abort-a")
    await scheduler.abort_request("abort-b")

    for _ in range(300):
        if second.done():
            break
        await asyncio.sleep(0.01)
    assert second.done()
    assert second.result() == XINFERENCE_NON_STREAMING_ABORT_FLAG
    assert "abort-a" not in scheduler._id_to_req
    assert "abort-b" not in scheduler._id_to_req
    assert not scheduler._waiting_queue
    assert not scheduler._running_queue
    await model.stop_scheduler()


def test_runner_stop_settles_pending_caller(monkeypatch, tmp_path):
    """Stopping the multimodal model while a request is still preparing its
    prompt must terminate the blocked caller and release the request state."""
    import threading
    import time

    torch.manual_seed(72)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    engine = model._chunked_engine
    scheduler = model._batch_scheduler
    assert engine is not None and scheduler is not None

    gate = threading.Event()
    original_prefetch = engine.prefetch_requests

    def slow_prefetch(req_list):
        gate.wait(10.0)
        return original_prefetch(req_list)

    monkeypatch.setattr(engine, "prefetch_requests", slow_prefetch)
    outcome = {}

    def run():
        try:
            outcome["result"] = model.chat(
                [{"role": "user", "content": "shutdown"}], {"max_tokens": 2}
            )
        except BaseException as exc:  # noqa: BLE001 - caller termination contract
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.3)
    try:
        model.stop()
        thread.join(timeout=10)
        assert not thread.is_alive(), "caller stayed blocked after model.stop()"
        assert "error" in outcome or outcome.get("result") is not None
        assert scheduler._id_to_req == {}
        assert not scheduler._waiting_queue
        assert not scheduler._running_queue
    finally:
        gate.set()


def test_stream_setup_timeout_aborts_request(monkeypatch, tmp_path):
    """A stream setup timeout must cancel the abandoned request so it never
    reaches a model forward and its state is released."""
    import threading
    import time
    from concurrent.futures import TimeoutError as FutureTimeoutError

    import xinference.model.llm.transformers.chunked_runner as runner_module

    torch.manual_seed(73)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    engine = model._chunked_engine
    scheduler = model._batch_scheduler
    assert engine is not None and scheduler is not None
    # warm up so the runner/scheduler are already started
    model.chat([{"role": "user", "content": "warm up"}], {"max_tokens": 2})
    forwards_before = engine._step_stats["forwards"]

    gate = threading.Event()
    original_prefetch = engine.prefetch_requests

    def slow_prefetch(req_list):
        gate.wait(10.0)
        return original_prefetch(req_list)

    monkeypatch.setattr(engine, "prefetch_requests", slow_prefetch)
    monkeypatch.setattr(runner_module, "_START_TIMEOUT", 0.05)
    try:
        with pytest.raises(FutureTimeoutError):
            model.chat(
                [{"role": "user", "content": "timeout"}],
                {"stream": True, "max_tokens": 3, "request_id": "timeout-req"},
            )
    finally:
        gate.set()

    deadline = time.time() + 10.0
    while time.time() < deadline:
        if "timeout-req" not in scheduler._id_to_req and not scheduler._waiting_queue:
            break
        time.sleep(0.02)
    assert "timeout-req" not in scheduler._id_to_req
    assert scheduler._id_to_req == {}
    assert engine._step_stats["forwards"] == forwards_before
    model.stop()


# ---------------------------------------------------------------------------
# Third review round regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stream_chunks_arrive_during_generation(monkeypatch, tmp_path):
    """The scheduler must yield between active steps so stream consumers get
    chunks while generation is still running (not only when it finished)."""
    import time

    torch.manual_seed(75)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=4,
            max_num_batched_tokens=16,
        ),
    )
    original_launch = model.chunked_launch
    original_forward = model.chunked_forward

    def slow_launch(specs):
        result = original_launch(specs)
        time.sleep(0.01)
        return result

    def slow_forward(specs):
        result = original_forward(specs)
        time.sleep(0.01)
        return result

    monkeypatch.setattr(model, "chunked_launch", slow_launch)
    monkeypatch.setattr(model, "chunked_forward", slow_forward)

    stream = await model.chat(
        [{"role": "user", "content": "stream early"}],
        {"stream": True, "max_tokens": 12, "temperature": 0.0},
    )
    chunks: List[dict] = []

    async def consume():
        async for chunk in stream:
            chunks.append(chunk)

    task = asyncio.create_task(consume())
    try:
        deadline = time.time() + 5
        while not chunks and time.time() < deadline:
            await asyncio.sleep(0.005)
        assert chunks, "no stream chunk arrived"
        assert not task.done(), "first chunk only arrived after generation finished"
    finally:
        await asyncio.gather(task, return_exceptions=True)
        await model.stop_scheduler()


@pytest.mark.asyncio
async def test_short_request_completes_before_long_neighbor(monkeypatch, tmp_path):
    """A short request submitted while a long request is decoding must be able
    to finish before that long neighbour (cooperative scheduling)."""
    import time

    torch.manual_seed(76)
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(
            enable_chunked_prefill=True,
            prefill_chunk_size=4,
            max_num_batched_tokens=16,
        ),
    )
    original_launch = model.chunked_launch
    original_forward = model.chunked_forward

    def slow_launch(specs):
        result = original_launch(specs)
        time.sleep(0.01)
        return result

    def slow_forward(specs):
        result = original_forward(specs)
        time.sleep(0.01)
        return result

    monkeypatch.setattr(model, "chunked_launch", slow_launch)
    monkeypatch.setattr(model, "chunked_forward", slow_forward)

    order: List[str] = []
    long_task = asyncio.create_task(
        _chat(model, "long neighbor", {"max_tokens": 20, "temperature": 0.0})
    )
    long_task.add_done_callback(lambda _task: order.append("long"))
    await asyncio.sleep(0.05)
    short_task = asyncio.create_task(
        _chat(model, "short", {"max_tokens": 1, "temperature": 0.0})
    )
    short_task.add_done_callback(lambda _task: order.append("short"))
    try:
        await asyncio.gather(long_task, short_task)
        assert order == ["short", "long"], order
    finally:
        await model.stop_scheduler()


def test_runner_close_racing_submission_is_atomic(monkeypatch, tmp_path):
    """A submission racing ``close()`` must either be included in the shutdown
    snapshot or fail promptly; it must never leave a blocked caller."""
    import threading
    import time

    torch.manual_seed(77)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    runner = model._get_chunked_runner()
    entered = threading.Event()
    release = threading.Event()
    original_ensure = runner._ensure_started

    def gated_ensure():
        entered.set()
        release.wait(5.0)
        original_ensure()

    monkeypatch.setattr(runner, "_ensure_started", gated_ensure)
    outcome = {}

    def submit():
        try:
            outcome["result"] = model.chat(
                [{"role": "user", "content": "race"}], {"max_tokens": 2}
            )
        except BaseException as exc:  # noqa: BLE001 - terminal-error contract
            outcome["error"] = exc

    submit_thread = threading.Thread(target=submit, daemon=True)
    submit_thread.start()
    assert entered.wait(5.0)
    stop_thread = threading.Thread(target=model.stop, daemon=True)
    stop_thread.start()
    time.sleep(0.2)
    release.set()
    submit_thread.join(timeout=10)
    stop_thread.join(timeout=10)
    assert not submit_thread.is_alive(), "submission stayed blocked after close"
    assert not stop_thread.is_alive(), "close stayed blocked on the submission"
    assert "error" in outcome, "the losing submission must fail with a terminal error"
    with runner._lifecycle_lock:
        assert not runner._pending_futures


# ---------------------------------------------------------------------------
# Fourth review round regression tests (stream shutdown lifecycle)
# ---------------------------------------------------------------------------


def _slow_multimodal_model(model, monkeypatch, delay=0.02):
    """Make multimodal generation slow enough to keep a stream read pending."""
    import time

    original_launch = model.chunked_launch
    original_forward = model.chunked_forward

    def slow_launch(specs):
        result = original_launch(specs)
        time.sleep(delay)
        return result

    def slow_forward(specs):
        result = original_forward(specs)
        time.sleep(delay)
        return result

    monkeypatch.setattr(model, "chunked_launch", slow_launch)
    monkeypatch.setattr(model, "chunked_forward", slow_forward)


def _wait_pending(condition, timeout=5.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def test_stream_shutdown_settles_sync_chat(monkeypatch, tmp_path):
    """sync chat stream: an accepted read is settled by shutdown, a late read
    terminates, and generator cleanup does not hang."""
    import threading
    import time

    torch.manual_seed(80)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    engine = model._chunked_engine
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    assert engine is not None and scheduler is not None
    _slow_multimodal_model(model, monkeypatch)

    messages = [{"role": "user", "content": "sync stream"}]
    stream = model.chat(
        messages,
        {
            "stream": True,
            "max_tokens": 20,
            "stream_interval": 1000,
            "request_id": "sync-s",
        },
    )
    late_stream = model.chat(
        messages,
        {
            "stream": True,
            "max_tokens": 20,
            "stream_interval": 1000,
            "request_id": "sync-l",
        },
    )
    # make sure the request-submission future is no longer tracked
    assert _wait_pending(lambda: not runner_pending(runner))
    outcome = {}

    def read():
        try:
            outcome["item"] = next(stream)
        except BaseException as exc:  # noqa: BLE001 - termination contract
            outcome["error"] = exc

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert _wait_pending(lambda: runner_pending(runner)), "read was not accepted"
    model.stop()
    reader.join(timeout=10)
    assert not reader.is_alive(), "reader stayed blocked across shutdown"
    assert "item" in outcome or "error" in outcome
    assert not runner_pending(runner), "pending futures were not settled"
    assert scheduler._id_to_req == {}
    assert not scheduler._waiting_queue and not scheduler._running_queue
    # read arriving after shutdown started terminates instead of hanging
    started = time.time()
    try:
        next(late_stream)
    except BaseException:  # noqa: BLE001 - StopIteration/CancelledError/closed
        pass
    assert time.time() - started < 5.0
    # generator cleanup racing shutdown also returns promptly
    late_stream.close()
    stream.close()


def runner_pending(runner):
    with runner._lifecycle_lock:
        return bool(runner._pending_futures)


@pytest.mark.asyncio
async def test_stream_shutdown_settles_async_generate(monkeypatch, tmp_path):
    """async generate stream: accepted reads settle on shutdown, late reads
    terminate, and generator cleanup racing shutdown returns promptly."""
    import time

    torch.manual_seed(81)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    engine = model._chunked_engine
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    assert engine is not None and scheduler is not None
    _slow_multimodal_model(model, monkeypatch)
    loop = asyncio.get_running_loop()

    config = {
        "stream": True,
        "max_tokens": 20,
        "stream_interval": 1000,
        "request_id": "async-s",
    }
    stream = await model.generate("async stream", dict(config))
    late_stream = await model.generate(
        "async stream late", dict(config, request_id="async-l")
    )
    assert _wait_pending(lambda: not runner_pending(runner))
    read_task = asyncio.create_task(anext(stream))
    for _ in range(500):
        if runner_pending(runner):
            break
        await asyncio.sleep(0.005)
    assert runner_pending(runner), "read was not accepted"

    stop_future = loop.run_in_executor(None, model.stop)
    result = await asyncio.wait_for(
        asyncio.gather(read_task, return_exceptions=True), timeout=15
    )
    await asyncio.wait_for(stop_future, timeout=15)
    assert isinstance(result[0], BaseException)
    assert not runner_pending(runner), "pending futures were not settled"
    assert scheduler._id_to_req == {}
    assert not scheduler._waiting_queue and not scheduler._running_queue
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(late_stream), timeout=5)
    started = time.time()
    await asyncio.wait_for(late_stream.aclose(), timeout=5)
    assert time.time() - started < 5.0


# ---------------------------------------------------------------------------
# Fourth review round (stream lifecycle ownership)
# ---------------------------------------------------------------------------


def test_sync_stream_close_before_first_read_releases_generator(monkeypatch, tmp_path):
    """Closing a sync chat stream before its first read must release the inner
    generator and its buffered output instead of keeping it registered."""
    import time

    torch.manual_seed(90)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    assert scheduler is not None
    _slow_multimodal_model(model, monkeypatch, delay=0.005)
    messages = [{"role": "user", "content": "close before read"}]
    try:
        for iteration in range(3):
            request_id = f"close-sync-{iteration}"
            stream = model.chat(
                messages,
                {
                    "stream": True,
                    "max_tokens": 20,
                    "stream_interval": 2,
                    "request_id": request_id,
                },
            )
            agen = stream._agen
            stream.close()
            assert agen.ag_frame is None, "inner generator was not closed"
            assert not runner._stream_generators, "generator stayed registered"
            deadline = time.time() + 5
            while time.time() < deadline and request_id in scheduler._id_to_req:
                time.sleep(0.01)
        assert scheduler._id_to_req == {}
    finally:
        model.stop()


@pytest.mark.asyncio
async def test_async_stream_close_before_first_read_releases_generator(
    monkeypatch, tmp_path
):
    """``aclose()`` before the first read must release the async generator and
    stay non-blocking for the actor loop."""
    import time

    torch.manual_seed(91)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    assert scheduler is not None
    _slow_multimodal_model(model, monkeypatch, delay=0.005)
    try:
        for iteration in range(3):
            request_id = f"close-async-{iteration}"
            stream = await model.generate(
                "close before read",
                {
                    "stream": True,
                    "max_tokens": 20,
                    "stream_interval": 2,
                    "request_id": request_id,
                },
            )
            agen = stream._agen
            await stream.aclose()
            deadline = time.time() + 5
            while time.time() < deadline and (
                runner._stream_generators or agen.ag_frame is not None
            ):
                await asyncio.sleep(0.01)
            assert agen.ag_frame is None, "inner generator was not closed"
            assert not runner._stream_generators, "generator stayed registered"
            while time.time() < deadline and request_id in scheduler._id_to_req:
                await asyncio.sleep(0.01)
        assert scheduler._id_to_req == {}
    finally:
        model.stop()


def test_sync_stream_cleanup_races_shutdown_without_losing_ownership(
    monkeypatch, tmp_path
):
    """A sync iterator close paused before releasing ownership must not lose the
    generator when shutdown takes its snapshot in between."""
    import threading
    import time

    torch.manual_seed(92)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.01)
    stream = model.chat(
        [{"role": "user", "content": "race cleanup"}],
        {
            "stream": True,
            "max_tokens": 30,
            "stream_interval": 1,
            "request_id": "race-sync",
        },
    )
    next(stream)  # consume one chunk so the iterator is live
    agen = stream._agen
    entered = threading.Event()
    release = threading.Event()
    original_release = runner._release_generator

    def paused_release(generator, *, wait=True):
        if generator is agen:
            entered.set()
            release.wait(5.0)
        return original_release(generator, wait=wait)

    monkeypatch.setattr(runner, "_release_generator", paused_release)
    closer = threading.Thread(target=stream.close, daemon=True)
    closer.start()
    assert entered.wait(5.0)
    stopper = threading.Thread(target=model.stop, daemon=True)
    stopper.start()
    time.sleep(0.2)  # let shutdown take its snapshot while cleanup is paused
    release.set()
    closer.join(timeout=10)
    stopper.join(timeout=10)
    assert not closer.is_alive(), "iterator cleanup stayed blocked"
    assert not stopper.is_alive(), "shutdown stayed blocked"
    assert agen.ag_frame is None, "inner generator kept a live frame after loop stop"
    assert not runner._stream_generators, "generator stayed registered"


@pytest.mark.asyncio
async def test_async_stream_cleanup_races_shutdown_without_losing_ownership(
    monkeypatch, tmp_path
):
    """Async variant of the cleanup/shutdown ownership race."""
    import threading
    import time

    torch.manual_seed(93)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.01)
    stream = await model.generate(
        "race cleanup",
        {
            "stream": True,
            "max_tokens": 30,
            "stream_interval": 1,
            "request_id": "race-async",
        },
    )
    await anext(stream)
    agen = stream._agen
    entered = threading.Event()
    release = threading.Event()
    original_release = runner._release_generator

    def paused_release(generator, *, wait=True):
        if generator is agen:
            entered.set()
            release.wait(5.0)
        return original_release(generator, wait=wait)

    monkeypatch.setattr(runner, "_release_generator", paused_release)
    close_task = asyncio.create_task(stream.aclose())
    loop = asyncio.get_running_loop()
    stop_future = loop.run_in_executor(None, model.stop)
    deadline = time.time() + 5
    while time.time() < deadline and not entered.is_set():
        await asyncio.sleep(0.005)
    assert entered.is_set()
    await asyncio.sleep(0.2)  # shutdown snapshots while cleanup is paused
    release.set()
    await asyncio.wait_for(close_task, timeout=10)
    await asyncio.wait_for(stop_future, timeout=10)
    assert agen.ag_frame is None, "inner generator kept a live frame after loop stop"
    assert not runner._stream_generators, "generator stayed registered"


@pytest.mark.asyncio
async def test_late_stream_registration_keeps_actor_loop_responsive(
    monkeypatch, tmp_path
):
    """A late stream registration racing shutdown must fail promptly and have its
    generator finalized on the runner loop without blocking the actor loop."""
    import threading
    import time

    torch.manual_seed(94)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    runner = model._get_chunked_runner()
    loop = asyncio.get_running_loop()
    closed_event = threading.Event()

    async def make_generator():
        async def _generator():
            try:
                yield 1
            finally:
                closed_event.set()

        return _generator()

    agen = asyncio.run_coroutine_threadsafe(make_generator(), runner._loop).result(
        timeout=10
    )
    # start the generator so its cleanup actually runs (checks the owning loop)
    asyncio.run_coroutine_threadsafe(agen.__anext__(), runner._loop).result(timeout=10)

    drain_entered = threading.Event()
    allow_drain = threading.Event()
    original_drain = runner._drain_shutdown_generators

    def paused_drain():
        if not drain_entered.is_set():
            drain_entered.set()
            allow_drain.wait(5.0)
        return original_drain()

    monkeypatch.setattr(runner, "_drain_shutdown_generators", paused_drain)

    stop_future = loop.run_in_executor(None, model.stop)
    deadline = time.time() + 5
    while time.time() < deadline and not drain_entered.is_set():
        await asyncio.sleep(0.01)
    assert drain_entered.is_set(), "shutdown did not reach the drain point"
    assert runner.closed

    # the actor loop must stay responsive while shutdown waits for the drain
    beats = 0
    beat_deadline = time.time() + 0.2
    while time.time() < beat_deadline:
        await asyncio.sleep(0.01)
        beats += 1
    assert beats >= 5, "actor loop was blocked during late registration"

    started = time.monotonic()
    with pytest.raises(RuntimeError):
        runner._register_generator(agen)
    assert time.monotonic() - started < 0.5, "late registration blocked the actor loop"

    allow_drain.set()
    await asyncio.wait_for(stop_future, timeout=10)
    assert closed_event.wait(5.0), "late generator was not closed on the runner loop"
    assert not runner._stream_generators, "generator stayed registered"


# ---------------------------------------------------------------------------
# Fifth review round (ModelActor stream contract + read/close ownership)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_actor_preserves_chunked_streaming(monkeypatch, tmp_path):
    """The stream wrappers must reach ModelActor's streaming dispatch instead of
    falling through to JSON serialization (TypeError)."""
    from unittest.mock import AsyncMock

    from xinference.core.model import ModelActor

    torch.manual_seed(95)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    _slow_multimodal_model(model, monkeypatch, delay=0.005)
    family = model.model_family
    model.model_family = types.SimpleNamespace(
        to_description=lambda: {
            "model_type": getattr(family, "model_type", "LLM"),
            "model_name": "chunked-actor",
        },
        **vars(family),
    )
    actor = ModelActor("test:123", "test:345", model, "chunked-actor")  # type: ignore[arg-type]
    actor._model_state = "ready"
    actor.record_metrics = AsyncMock()
    try:
        messages = [{"role": "user", "content": "actor stream"}]
        # Exercise ModelActor's own stream dispatch (the @xo.generator methods
        # need a live actor runtime; this is the exact inspect-based path they
        # use).  Before the fix this fell through to JSON serialization.
        chat_stream = await actor._call_wrapper_json(
            model.chat,
            messages,
            {
                "stream": True,
                "max_tokens": 4,
                "stream_interval": 1,
                "request_id": "actor-chat",
            },
        )
        assert not hasattr(chat_stream, "__aiter__")
        chat_chunks = list(chat_stream)
        assert chat_chunks, "actor chat returned no SSE chunks"
        payload = b"".join(
            chunk if isinstance(chunk, bytes) else str(chunk).encode()
            for chunk in chat_chunks
        )
        assert b"content" in payload

        generate_stream = await actor._call_wrapper_json(
            model.generate,
            "actor stream",
            {
                "stream": True,
                "max_tokens": 4,
                "stream_interval": 1,
                "request_id": "actor-generate",
            },
        )
        generate_chunks = [chunk async for chunk in generate_stream]
        assert generate_chunks, "actor generate returned no SSE chunks"
        payload = b"".join(
            chunk if isinstance(chunk, bytes) else str(chunk).encode()
            for chunk in generate_chunks
        )
        assert b"choices" in payload
    finally:
        model.stop()


def test_sync_close_with_pending_read_finalizes_generator(monkeypatch, tmp_path):
    """Closing a sync stream while a read is in flight must wait for the read,
    then close the inner generator on the runner loop (no already-running error,
    no ownership loss)."""
    import threading
    import time

    torch.manual_seed(96)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.02)
    stream = model.chat(
        [{"role": "user", "content": "close with pending read"}],
        {
            "stream": True,
            "max_tokens": 20,
            "stream_interval": 1000,
            "request_id": "pending-sync",
        },
    )
    assert _wait_pending(lambda: not runner_pending(runner))
    agen = stream._agen
    outcome = {}

    def read():
        try:
            outcome["item"] = next(stream)
        except BaseException as exc:  # noqa: BLE001 - termination contract
            outcome["error"] = exc

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert _wait_pending(lambda: runner_pending(runner)), "read was not accepted"

    closer = threading.Thread(target=stream.close, daemon=True)
    closer.start()
    closer.join(timeout=10)
    assert not closer.is_alive(), "close blocked on the in-flight read"
    reader.join(timeout=10)
    assert not reader.is_alive(), "read blocked after close"
    assert "item" in outcome or "error" in outcome
    assert agen.ag_frame is None, "generator kept a live frame after close"
    assert not runner._stream_generators, "generator stayed registered"

    deadline = time.time() + 5
    while time.time() < deadline and scheduler._id_to_req:
        time.sleep(0.01)
    model.stop()
    assert agen.ag_frame is None


@pytest.mark.asyncio
async def test_async_close_with_pending_read_finalizes_generator(monkeypatch, tmp_path):
    """Async variant: aclose while anext is in flight must not hit the
    already-running aclose error and must keep ownership until cleanup runs."""
    import time

    torch.manual_seed(97)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.02)
    stream = await model.generate(
        "close with pending read",
        {
            "stream": True,
            "max_tokens": 20,
            "stream_interval": 1000,
            "request_id": "pending-async",
        },
    )
    assert _wait_pending(lambda: not runner_pending(runner))
    agen = stream._agen
    read_task = asyncio.create_task(anext(stream))
    deadline = time.time() + 5
    while time.time() < deadline and not runner_pending(runner):
        await asyncio.sleep(0.005)
    assert runner_pending(runner), "read was not accepted"

    await asyncio.wait_for(stream.aclose(), timeout=5)
    result = await asyncio.wait_for(
        asyncio.gather(read_task, return_exceptions=True), timeout=10
    )
    # The pending read may complete with one chunk or be settled; either way the
    # close must win afterwards without an already-running aclose error.
    assert result[0] is not None
    deadline = time.time() + 5
    while time.time() < deadline and (
        runner._stream_generators or agen.ag_frame is not None
    ):
        await asyncio.sleep(0.01)
    assert agen.ag_frame is None, "generator kept a live frame after close"
    assert not runner._stream_generators, "generator stayed registered"
    while time.time() < deadline and scheduler._id_to_req:
        await asyncio.sleep(0.01)
    model.stop()


def test_sync_dropped_started_stream_is_released(monkeypatch, tmp_path):
    """Dropping a started sync iterator (no explicit close) must release the
    inner generator and buffered output without stopping the model."""
    import gc
    import time

    torch.manual_seed(98)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.005)
    stream = model.chat(
        [{"role": "user", "content": "dropped stream"}],
        {
            "stream": True,
            "max_tokens": 20,
            "stream_interval": 1,
            "request_id": "dropped-sync",
        },
    )
    next(stream)
    agen = stream._agen
    del stream
    gc.collect()
    deadline = time.time() + 5
    while time.time() < deadline and (
        runner._stream_generators or agen.ag_frame is not None
    ):
        gc.collect()
        time.sleep(0.01)
    assert agen.ag_frame is None, "dropped generator kept a live frame"
    assert not runner._stream_generators, "dropped generator stayed registered"
    while time.time() < deadline and scheduler._id_to_req:
        time.sleep(0.01)
    model.stop()


@pytest.mark.asyncio
async def test_async_dropped_started_stream_is_released(monkeypatch, tmp_path):
    """Dropping a started async iterator (no explicit aclose) must release the
    inner generator and buffered output without stopping the model."""
    import gc
    import time

    torch.manual_seed(99)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    scheduler = model._batch_scheduler
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.005)
    stream = await model.generate(
        "dropped stream",
        {
            "stream": True,
            "max_tokens": 20,
            "stream_interval": 1,
            "request_id": "dropped-async",
        },
    )
    await anext(stream)
    agen = stream._agen
    del stream
    gc.collect()
    deadline = time.time() + 5
    while time.time() < deadline and (
        runner._stream_generators or agen.ag_frame is not None
    ):
        gc.collect()
        await asyncio.sleep(0.01)
    assert agen.ag_frame is None, "dropped generator kept a live frame"
    assert not runner._stream_generators, "dropped generator stayed registered"
    while time.time() < deadline and scheduler._id_to_req:
        await asyncio.sleep(0.01)
    model.stop()


# ---------------------------------------------------------------------------
# Sixth review round (late cleanup after sync wait timeout)
# ---------------------------------------------------------------------------


def test_sync_cleanup_late_success_after_timeout_removes_entry(monkeypatch, tmp_path):
    """A sync close whose wait times out must still remove the generator when
    the cleanup future finishes successfully later, without model shutdown."""
    import threading
    import time

    from .. import chunked_runner as chunked_runner_mod

    torch.manual_seed(100)
    model = _make_multimodal_model(monkeypatch, tmp_path)
    runner = model._get_chunked_runner()
    _slow_multimodal_model(model, monkeypatch, delay=0.25)
    monkeypatch.setattr(chunked_runner_mod, "_STOP_TIMEOUT", 0.05)
    stream = None
    try:
        stream = model.chat(
            [{"role": "user", "content": "late cleanup"}],
            {
                "stream": True,
                "max_tokens": 20,
                "stream_interval": 1000,
                "request_id": "late-cleanup",
            },
        )
        assert _wait_pending(lambda: not runner_pending(runner))
        agen = stream._agen
        outcome = {}

        def read():
            try:
                outcome["item"] = next(stream)
            except BaseException as exc:  # noqa: BLE001 - termination contract
                outcome["error"] = exc

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        assert _wait_pending(lambda: runner_pending(runner)), "read not accepted"

        closer = threading.Thread(target=stream.close, daemon=True)
        closer.start()
        closer.join(timeout=10)
        assert not closer.is_alive(), "close stayed blocked past its timeout"
        # The wait timed out: cleanup is still owned by the completion callback.
        entry = runner._stream_generators.get(agen)
        assert entry is not None and entry.get("state") == "closing", entry
        assert agen.ag_frame is not None

        reader.join(timeout=10)
        assert not reader.is_alive(), "read stayed blocked"
        assert "item" in outcome or "error" in outcome
        deadline = time.time() + 5
        while time.time() < deadline and agen in runner._stream_generators:
            time.sleep(0.01)
        assert (
            agen not in runner._stream_generators
        ), "late successful cleanup did not remove the generator entry"
        assert agen.ag_frame is None
        assert not runner._stream_generators
    finally:
        monkeypatch.setattr(chunked_runner_mod, "_STOP_TIMEOUT", 30.0)
        if stream is not None:
            try:
                stream.close()
            except Exception:  # pragma: no cover - defensive
                pass
        model.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True], ids=["batch", "chunked_prefill"])
@pytest.mark.parametrize("stream", [False, True], ids=["nostream", "stream"])
async def test_empty_stop_string_in_list_is_ignored(
    monkeypatch, tmp_path, chunked, stream
):
    """stop=[""] should behave like stop="", which is ignored, instead of
    ending generation before the first token."""
    torch.manual_seed(2)
    overrides = {"enable_chunked_prefill": chunked}
    if chunked:
        overrides["prefill_chunk_size"] = 2
    model = _make_model(monkeypatch, tmp_path, _config(**overrides))
    config = {"max_tokens": 8, "temperature": 0.0, "stream_interval": 1}

    async def run(stop):
        cfg = dict(config)
        if stop is not None:
            cfg["stop"] = stop
        if stream:
            text, chunks = await _stream_text(model, "stop test", cfg)
            reasons = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
            return text, reasons[-1] if reasons else None
        choice = (await _chat(model, "stop test", cfg))["choices"][0]
        return choice["message"]["content"], choice["finish_reason"]

    try:
        baseline = await run(None)
        assert baseline[0]
        assert await run([""]) == baseline

        # A real stop string next to the empty one still stops.
        words = baseline[0].split()
        stop_word = words[len(words) // 2]
        assert await run(["", stop_word]) == await run([stop_word])
        assert (await run([stop_word]))[1] == "stop"
    finally:
        await model.stop_scheduler()


@pytest.mark.parametrize("stop,expected", [([""], []), (["", "end"], ["end"])])
@pytest.mark.parametrize("endpoint", ["completions", "messages"])
def test_generate_only_empty_stop(endpoint, stop, expected):
    from .....api.restful_api import (
        CreateCompletionRequest,
        _parse_llm_request,
        parse_anthropic_request,
    )
    from ..core import PytorchModel

    if endpoint == "messages":
        body = parse_anthropic_request(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stop_sequences": stop,
            }
        ).to_openai_body()
    else:
        body = _parse_llm_request(
            CreateCompletionRequest, {"model": "test", "prompt": "hi", "stop": stop}
        ).dict(exclude_unset=True)
    model = types.SimpleNamespace(model_uid="generate-only")
    config = PytorchModel._sanitize_generate_config(model, {"stop": body["stop"]})
    assert config["stop"] == expected


class _TagTokenizer(_PiecesTokenizer):
    """The checkpoint of MiniCPM5 marks the tool tags as special tokens."""

    added_tokens_decoder: dict = {}

    def decode(self, tokens, **kwargs):
        pieces = self._pieces[: len(tokens)]
        if kwargs["skip_special_tokens"]:
            pieces = [piece for piece in pieces if piece not in _TOOL_TAGS]
        return "".join(pieces)


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_chunked_prefill", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_minicpm5_tool_tags_reach_the_tool_parser(
    monkeypatch, tmp_path, stream, enable_chunked_prefill
):
    pytest.importorskip(
        "transformers", minversion=str(MINICPM5_MOE_MIN_TRANSFORMERS_VERSION)
    )
    pieces = ["<function", ' name="get_weather">', "<param", ' name="city">']
    pieces += ["Paris", "</param>", "</function>", "\n"]
    parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
    tool = {"name": "get_weather", "parameters": parameters}
    tokenizer = _TagTokenizer(pieces)
    tokenizer.eos_token_id = 64  # never sampled from the 64 token vocabulary
    model = _make_model(
        monkeypatch,
        tmp_path,
        _config(enable_chunked_prefill=enable_chunked_prefill),
        tokenizer=tokenizer,
        model_class=MiniCPM5MoEChatModel,
    )
    assert (model._chunked_engine is not None) == enable_chunked_prefill
    model.tool_parser = MiniCPM5ToolParser()

    config = {
        "max_tokens": len(pieces),
        "temperature": 0.0,
        "stream": stream,
        "tools": [{"type": "function", "function": tool}],
    }
    try:
        result = await model.chat([{"role": "user", "content": "Weather?"}], config)
        if stream:
            messages = [c["delta"] async for chunk in result for c in chunk["choices"]]
        else:
            messages = [result["choices"][0]["message"]]
    finally:
        await model.stop_scheduler()

    calls = [c["function"] for m in messages for c in m.get("tool_calls") or []]
    assert "".join(call.get("name") or "" for call in calls) == "get_weather"
    arguments = "".join(call.get("arguments") or "" for call in calls)
    assert json.loads(arguments or "null") == {"city": "Paris"}
    assert "name=" not in "".join(m.get("content") or "" for m in messages)
