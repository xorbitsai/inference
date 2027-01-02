# CI: linux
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
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, LlamaConfig

from .. import utils as transformers_utils
from ..core import PytorchModel
from ..utils import (
    convert_to_cache_cls,
    get_batch_size_and_seq_len_from_kv_cache,
    get_kv_cache_layer,
    get_linear_attention_states,
)

_HAS_LAYER_BASED_CACHE = hasattr(DynamicCache(), "layers")


class _LegacyDynamicCache:
    """The DynamicCache layout used by Transformers 4.46 through 4.52."""

    def __init__(self, key_cache, value_cache):
        self.key_cache = key_cache
        self.value_cache = value_cache

    def __len__(self):
        return len(self.key_cache)

    def get_seq_length(self, layer_idx=0):
        if layer_idx >= len(self.key_cache):
            return 0
        key = self.key_cache[layer_idx]
        if key is None or (isinstance(key, (list, tuple)) and not key):
            return 0
        return key.shape[2]


def _model_for_cache_tests(config=None):
    model = object.__new__(PytorchModel)
    model._model = SimpleNamespace(config=config)
    return model


def _cache_with_tensor(value, batch_size=1, seq_len=3, config=None):
    cache = DynamicCache(config=config) if config is not None else DynamicCache()
    key = torch.full((batch_size, 2, seq_len, 4), value, dtype=torch.float32)
    cache.update(key, key.clone(), 0)
    return cache


def test_get_batch_size_supports_legacy_and_layer_cache_layouts():
    key = torch.zeros((2, 3, 5, 7))
    legacy_cache = _LegacyDynamicCache([key], [key.clone()])
    model = _model_for_cache_tests()

    assert get_batch_size_and_seq_len_from_kv_cache(legacy_cache, model) == (2, 5)

    layer_cache = _cache_with_tensor(1, batch_size=3, seq_len=4)
    assert get_batch_size_and_seq_len_from_kv_cache(layer_cache, model) == (3, 4)

    skipped_key = torch.zeros((4, 3, 6, 7))
    cache_with_skipped_layer = DynamicCache()
    cache_with_skipped_layer.update(skipped_key, skipped_key.clone(), 1)
    assert get_batch_size_and_seq_len_from_kv_cache(
        cache_with_skipped_layer, model
    ) == (4, 6)

    legacy_cache_with_skipped_layer = _LegacyDynamicCache(
        [[], skipped_key], [[], skipped_key.clone()]
    )
    assert get_batch_size_and_seq_len_from_kv_cache(
        legacy_cache_with_skipped_layer, model
    ) == (4, 6)


def test_convert_to_cache_cls_supports_tuple_and_list_legacy_cache():
    key = torch.ones((2, 2, 3, 4))
    value = torch.ones((2, 2, 3, 4))

    for legacy_cache in (((key, value),), [(key, value)]):
        converted = convert_to_cache_cls(legacy_cache)

        assert isinstance(converted, DynamicCache)
        converted_key, converted_value = get_kv_cache_layer(converted, 0)
        torch.testing.assert_close(converted_key, key)
        torch.testing.assert_close(converted_value, value)


def test_convert_to_cache_cls_falls_back_to_update(monkeypatch):
    key = torch.ones((2, 2, 3, 4))
    value = torch.ones((2, 2, 3, 4))

    class _DynamicCache:
        def __init__(self):
            self.layers = []

        def update(self, key_states, value_states, layer_idx):
            assert layer_idx == len(self.layers)
            self.layers.append((key_states, value_states))

    monkeypatch.setattr(transformers_utils, "DynamicCache", _DynamicCache)

    converted = transformers_utils.convert_to_cache_cls(((key, value),))

    assert isinstance(converted, _DynamicCache)
    converted_key, converted_value = converted.layers[0]
    torch.testing.assert_close(converted_key, key)
    torch.testing.assert_close(converted_value, value)


def test_empty_cache_layers_are_reported_without_indexing_failures():
    model = _model_for_cache_tests()
    assert get_batch_size_and_seq_len_from_kv_cache(DynamicCache(), model) == (0, 0)
    assert get_batch_size_and_seq_len_from_kv_cache(
        _LegacyDynamicCache([[]], [[]]), model
    ) == (0, 0)


def test_merge_and_reduce_legacy_dynamic_cache_layout():
    model = _model_for_cache_tests()
    past_key = torch.ones((1, 2, 3, 4))
    new_key = torch.full((1, 2, 2, 4), 2, dtype=torch.float32)
    past_cache = _LegacyDynamicCache([past_key], [past_key.clone()])
    new_cache = _LegacyDynamicCache([new_key], [new_key.clone()])

    merged = model.merge_kv_cache(past_cache, new_cache)
    merged_key, _ = get_kv_cache_layer(merged, 0)
    assert merged_key.shape == (2, 2, 3, 4)

    model.build_reduced_kv_cache(merged, {0})
    reduced_key, _ = get_kv_cache_layer(merged, 0)
    torch.testing.assert_close(reduced_key, torch.ones((1, 2, 3, 4)))


def test_merge_and_reduce_layer_based_dynamic_cache():
    model = _model_for_cache_tests()
    past_cache = _cache_with_tensor(1, seq_len=3)
    new_cache = _cache_with_tensor(2, seq_len=2)

    merged = model.merge_kv_cache(past_cache, new_cache)
    key, value = get_kv_cache_layer(merged, 0)

    assert key.shape == value.shape == (2, 2, 3, 4)
    torch.testing.assert_close(key[0, :, 0], torch.zeros((2, 4)))
    torch.testing.assert_close(
        key[0, :, 1:], torch.full((2, 2, 4), 2, dtype=torch.float32)
    )
    torch.testing.assert_close(key[1], torch.ones((2, 3, 4)))

    reduced = model.build_reduced_kv_cache(merged, {0})
    reduced_key, _ = get_kv_cache_layer(reduced, 0)
    torch.testing.assert_close(reduced_key, torch.ones((1, 2, 3, 4)))


def test_merge_mixed_legacy_and_layer_cache_layouts():
    model = _model_for_cache_tests()
    past_key = torch.ones((1, 2, 3, 4))
    past_cache = _LegacyDynamicCache([past_key], [past_key.clone()])
    new_cache = _cache_with_tensor(2, seq_len=2)

    merged = model.merge_kv_cache(past_cache, new_cache)
    merged_key, _ = get_kv_cache_layer(merged, 0)

    assert merged_key.shape == (2, 2, 3, 4)
    torch.testing.assert_close(merged_key[0, :, 0], torch.zeros((2, 4)))
    torch.testing.assert_close(
        merged_key[0, :, 1:], torch.full((2, 2, 4), 2, dtype=torch.float32)
    )
    torch.testing.assert_close(merged_key[1], past_key[0])


@pytest.mark.skipif(
    not _HAS_LAYER_BASED_CACHE,
    reason="Layer-based DynamicCache was introduced after Transformers 4.52",
)
def test_merge_preserves_sliding_cache_state_and_shared_layers():
    config = LlamaConfig(num_hidden_layers=1, sliding_window=4)
    model = _model_for_cache_tests(config)
    past_cache = _cache_with_tensor(1, seq_len=3, config=config)
    new_cache = _cache_with_tensor(2, seq_len=2, config=config)
    past_cache.shared_layers = {1: (torch.ones((1, 2, 3, 4)), torch.ones((1, 2, 3, 4)))}
    new_cache.shared_layers = {
        1: (
            torch.full((1, 2, 2, 4), 2, dtype=torch.float32),
            torch.full((1, 2, 2, 4), 2, dtype=torch.float32),
        )
    }

    merged = model.merge_kv_cache(past_cache, new_cache)

    assert merged.layers[0].is_sliding
    assert merged.layers[0].cumulative_length == 3
    shared_key, _ = merged.shared_layers[1]
    assert shared_key.shape == (2, 2, 3, 4)

    model.build_reduced_kv_cache(merged, {1})
    shared_key, _ = merged.shared_layers[1]
    assert shared_key.shape == (1, 2, 3, 4)
    torch.testing.assert_close(
        shared_key[:, :, 1:],
        torch.full((1, 2, 2, 4), 2, dtype=torch.float32),
    )


def test_get_linear_attention_states_of_older_cache_layers():
    """Transformers 5.5 through 5.13 have one state per layer."""
    state = torch.zeros(1)
    layers = [
        SimpleNamespace(conv_states=state, recurrent_states=None),
        SimpleNamespace(keys=state, values=state),
    ]
    cache = SimpleNamespace(layers=layers)

    assert get_linear_attention_states(cache, 0) == {("conv_states", 0): state}
    assert not get_linear_attention_states(cache, 1)


@torch.inference_mode()
def test_merge_and_reduce_states_of_linear_attention_layers():
    """Requests join and leave a batch of a hybrid model."""
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

    torch.manual_seed(0)
    config = Qwen3NextConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        intermediate_size=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
        initializer_range=0.5,
    )
    network = Qwen3NextForCausalLM(config).eval()
    model = _model_for_cache_tests(config)
    older, newer = [[1, 2, 3, 4, 5]], [[6, 7]]

    def prefill(tokens):
        return network(torch.tensor(tokens), use_cache=True).past_key_values

    def decode(cache, tokens, mask):
        mask = torch.tensor(mask)
        return network(
            torch.tensor(tokens),
            attention_mask=mask,
            position_ids=mask.sum(-1, keepdim=True) - 1,
            past_key_values=cache,
        ).logits

    expected = [
        network(torch.tensor([row + [8, 9]])).logits[:, -2:] for row in newer + older
    ]

    with pytest.raises(ValueError, match="linear attention states at layer 0"):
        model._merge_linear_attention_states(
            prefill(older), 0, prefill(older), DynamicCache()
        )
    cache = model.merge_kv_cache(prefill(older), prefill(newer))
    assert cache.get_seq_length() == 5
    logits = decode(cache, [[8], [8]], [[0, 0, 0, 1, 1, 1], [1] * 6])
    for row in range(2):
        torch.testing.assert_close(logits[row], expected[row][0, :1], atol=1e-3, rtol=0)

    cache = model.build_reduced_kv_cache(cache, {0})
    logits = decode(cache, [[9]], [[1] * 7])
    torch.testing.assert_close(logits, expected[1][:, 1:], atol=1e-3, rtol=0)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not _HAS_LAYER_BASED_CACHE,
    reason="requires at least two CUDA devices and layer-based DynamicCache",
)
def test_dynamic_cache_reduction_supports_layers_on_multiple_cuda_devices():
    model = _model_for_cache_tests()
    cache = DynamicCache()
    cache.update(
        torch.ones((3, 2, 4, 4), device="cuda:0"),
        torch.ones((3, 2, 4, 4), device="cuda:0"),
        0,
    )
    cache.update(
        torch.ones((3, 2, 4, 4), device="cuda:1"),
        torch.ones((3, 2, 4, 4), device="cuda:1"),
        1,
    )

    # Exercise the historical failure mode: without an explicit CPU device,
    # torch.tensor() follows this non-CPU default and produces indices on
    # cuda:0, which cannot be used for the cache layer on cuda:1.
    with torch.device("cuda:0"):
        reduced = model.build_reduced_kv_cache(cache, {1})

    assert [layer.keys.device for layer in reduced.layers] == [
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    ]
    assert all(layer.keys.shape[0] == 2 for layer in reduced.layers)


@pytest.mark.parametrize("padding_side", ["left", "right"])
@pytest.mark.parametrize("tokens", [[[7], [1, 2, 3, 4, 5]], [[7, 8], [1, 2]]])
def test_prefill_mask_matches_left_padded_tokens(padding_side, tokens):
    model = _model_for_cache_tests()
    model._device = "cpu"
    model._tokenizer = SimpleNamespace(padding_side=padding_side)
    requests = [
        SimpleNamespace(sanitized_generate_config={"max_tokens": 1}, extra_kwargs={})
        for _ in tokens
    ]
    input_ids = torch.tensor(
        transformers_utils.pad_prefill_tokens(tokens, 128, requests)
    )

    mask = model.build_prefill_attention_mask(*input_ids.shape, requests)

    torch.testing.assert_close(mask, input_ids.ne(0).long())
    for row, row_mask, request, prompt in zip(input_ids, mask, requests, tokens):
        assert request.extra_kwargs["attention_mask_seq_len"] == len(prompt)
        assert row[row_mask.bool()].tolist() == prompt
    assert model._tokenizer.padding_side == padding_side


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_decode_mask_matches_left_padded_cache_after_later_arrival(padding_side):
    model = _model_for_cache_tests()
    model._device = "cpu"
    model._tokenizer = SimpleNamespace(padding_side=padding_side)
    older = _cache_with_tensor(1, seq_len=5)
    newer = _cache_with_tensor(2, seq_len=1)
    merged = model.merge_kv_cache(older, newer)
    batch_size, seq_len = get_batch_size_and_seq_len_from_kv_cache(merged, model)
    # Cache merging places the new arrival before the already-decoding row.
    requests = [
        SimpleNamespace(extra_kwargs={"attention_mask_seq_len": length})
        for length in (1, 5)
    ]

    mask = model.build_decode_attention_mask(batch_size, seq_len, requests)

    assert mask.tolist() == [[0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1]]
    key, _ = get_kv_cache_layer(merged, 0)
    torch.testing.assert_close(mask[:, :-1], key[:, 0, :, 0].ne(0).long())
    assert [r.extra_kwargs["attention_mask_seq_len"] for r in requests] == [2, 6]
    assert model._tokenizer.padding_side == padding_side


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_decode_mask_keeps_cache_width_after_longest_request_finishes(padding_side):
    model = _model_for_cache_tests()
    model._device = "cpu"
    model._tokenizer = SimpleNamespace(padding_side=padding_side)
    # A later request joins an already-decoding batch. Its cache is padded
    # to the older request's width; removing the older request only removes
    # a batch row, not those sequence positions.
    older = _cache_with_tensor(1, seq_len=124)
    newer = _cache_with_tensor(2, seq_len=60)
    merged = model.merge_kv_cache(older, newer)
    remaining = model.build_reduced_kv_cache(merged, {1})
    batch_size, seq_len = get_batch_size_and_seq_len_from_kv_cache(remaining, model)
    request = SimpleNamespace(extra_kwargs={"attention_mask_seq_len": 60})

    mask = model.build_decode_attention_mask(batch_size, seq_len, [request])

    assert mask.shape == (1, 125)
    assert mask.sum().item() == 61
    assert mask[0, :64].tolist() == [0] * 64
    assert mask[0, 64:].tolist() == [1] * 61
