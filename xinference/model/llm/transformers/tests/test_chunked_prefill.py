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
import types
from typing import List

import pytest
import torch
from transformers.cache_utils import DynamicCache

from ....scheduler.batch import BatchScheduler
from ....scheduler.chunked import ChunkedPrefillScheduler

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


class _WordTokenizer:
    padding_side = "left"
    eos_token_id = 2
    pad_token_id = 1
    bos_token_id = 1

    def __call__(self, prompts, padding=False, **kwargs):
        if isinstance(prompts, str):
            prompts = [prompts]
        rows = [
            [(3 + sum(prompt.encode()) + i * 7) % 64 for i in range(9)]
            for prompt in prompts
        ]
        if padding:
            max_len = max(len(row) for row in rows)
            rows = [[1] * (max_len - len(row)) + row for row in rows]
        return types.SimpleNamespace(input_ids=rows)

    def decode(self, tokens, **kwargs):
        return " ".join(str(token) for token in tokens)


def _family():
    return types.SimpleNamespace(
        model_name="test",
        model_family=None,
        model_ability=["generate", "chat"],
        model_specs=[
            types.SimpleNamespace(
                model_revision=None, model_format="pytorch", quantization="none"
            )
        ],
        stop=None,
        stop_token_ids=None,
        reasoning_start_tag=None,
        reasoning_end_tag=None,
        tool_parser=None,
        chat_template=None,
        chat_tool_parser_group=None,
    )


def _llama_config():
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )


class _TinyCausalWrapper(torch.nn.Module):
    """Small Qwen3.5-style hybrid model (linear + full attention layers)."""

    def __init__(self, config, text_model_cls):
        super().__init__()
        self.config = config
        self.model = text_model_cls(config)
        self.lm_head = torch.nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=True,
        logits_to_keep=0,
        past_key_values=None,
        **kwargs,
    ):
        cache = cache if cache is not None else past_key_values
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
        )
        hidden = out.last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:, :]
        return types.SimpleNamespace(
            logits=self.lm_head(hidden),
            cache=out.cache,
            past_key_values=out.cache,
        )


def _mistral_config():
    from transformers import MistralConfig

    return MistralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4,
        max_position_embeddings=256,
    )


def _make_model(monkeypatch, tmp_path, model_config, hybrid=False, sliding=False):
    from ..core import PytorchChatModel

    model = PytorchChatModel("test-0", _family(), str(tmp_path), model_config)

    if sliding:
        from transformers import MistralForCausalLM

        inner = MistralForCausalLM(_mistral_config()).eval()
    elif hybrid:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        layer_types = ["linear_attention"] * 3 + ["full_attention"]
        config = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=len(layer_types),
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=layer_types,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
            max_position_embeddings=256,
        )
        inner = _TinyCausalWrapper(config, Qwen3_5TextModel).eval()
        inner.get_memory_footprint = lambda: 0
    else:
        from transformers import LlamaForCausalLM

        inner = LlamaForCausalLM(_llama_config()).eval()

    tokenizer = _WordTokenizer()

    def _load(**kwargs):
        return inner, tokenizer

    monkeypatch.setattr(model, "_load_model", _load)
    monkeypatch.setattr(model, "_get_full_prompt", lambda *args, **kwargs: "hello")
    model.load()
    return model


def _config(**overrides):
    config = {"device": "cpu", "max_num_seqs": 4, "max_tokens": 8}
    config.update(overrides)
    return config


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
async def test_chunked_matches_legacy_streaming(monkeypatch, tmp_path):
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
    legacy_text, legacy_chunks = await _stream_text(
        legacy, "stream me", {"max_tokens": 6, "temperature": 0.0}
    )
    chunked_text, chunked_chunks = await _stream_text(
        chunked, "stream me", {"max_tokens": 6, "temperature": 0.0}
    )
    assert legacy_text == chunked_text
    assert len(legacy_chunks) == len(chunked_chunks)
    assert legacy_chunks[-1]["usage"] == chunked_chunks[-1]["usage"]
    assert (
        legacy_chunks[-2]["choices"][0]["finish_reason"]
        == chunked_chunks[-2]["choices"][0]["finish_reason"]
    )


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
    for layer_traits in engine._traits.layers:
        if layer_traits.attention:
            src_state = src.attention_state(layer_traits.idx)
            dst_state = dst.attention_state(layer_traits.idx)
            assert src_state is not None and dst_state is not None
            assert torch.equal(src_state[0], dst_state[0])
            assert torch.equal(src_state[1], dst_state[1])
        if layer_traits.linear:
            src_linear = src.linear_state(layer_traits.idx)
            dst_linear = dst.linear_state(layer_traits.idx)
            for kind in ("conv", "rec"):
                for state_idx, tensor in src_linear[kind].items():
                    assert torch.equal(tensor, dst_linear[kind][state_idx])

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
