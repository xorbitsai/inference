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
"""Gemma 3 text model on a tiny, randomly initialised checkpoint."""

import asyncio
from typing import Any, Dict, List

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    DynamicCache,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    PreTrainedTokenizerFast,
)

from ..gemma3 import Gemma3TextChatModel
from ._prefill_utils import _config, _family

_EOS, _BOS, _MODEL, _FIRST_WORD = 1, 2, 3, 4
_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %} {{ message['content'] }}{% endfor %}"
    "{% if add_generation_prompt %} <model>{% endif %}"
)


def _tokenizer() -> PreTrainedTokenizerFast:
    words = ["<pad>", "<eos>", "<bos>", "<model>", *(f"w{i}" for i in range(60))]
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<pad>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Plain text gets a BOS token from the tokenizer, as with the real checkpoint.
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", _BOS)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        padding_side="left",
        chat_template=_CHAT_TEMPLATE,
    )


@pytest.fixture(params=[False, True], ids=["batch", "chunked_prefill"])
def gemma3_model(request, monkeypatch, tmp_path):
    torch.manual_seed(0)
    inner = Gemma3ForCausalLM(
        Gemma3TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            query_pre_attn_scalar=8,
            sliding_window=8,
            layer_types=["sliding_attention", "full_attention"],
            max_position_embeddings=256,
        )
    ).eval()
    model = Gemma3TextChatModel(
        "test-0",
        _family(),
        str(tmp_path),
        _config(enable_chunked_prefill=request.param, prefill_chunk_size=6),
    )
    monkeypatch.setattr(model, "_load_model", lambda **kwargs: (inner, _tokenizer()))
    model.load()
    # Older transformers versions can't prefill in chunks, they batch as before.
    chunked = request.param and hasattr(DynamicCache, "get_query_offset")
    assert model.chunked_prefill_configured() == chunked
    return model


def _words(count: int) -> str:
    return " ".join(f"w{i}" for i in range(count))


def _generate_config(max_tokens: int) -> Dict[str, Any]:
    return {"max_tokens": max_tokens, "temperature": 0, "repetition_penalty": 1.0}


def _greedy_text(model, prompt_ids: List[int], max_tokens: int) -> str:
    """The expected answer, decoded alone and without a KV cache."""
    token_ids = list(prompt_ids)
    with torch.inference_mode():
        for _ in range(max_tokens):
            inputs = torch.tensor([token_ids])
            logits = model._model(input_ids=inputs, use_cache=False).logits
            token_ids.append(int(logits[0, -1].argmax()))
            if token_ids[-1] == _EOS:
                break
    return model._tokenizer.decode(
        token_ids[len(prompt_ids) :], skip_special_tokens=True
    )


@pytest.mark.asyncio
async def test_concurrent_chats_match_greedy_decoding(gemma3_model):
    # Prompts below and above the sliding window that finish at different steps.
    requests = [(2, 12), (5, 4), (20, 8)]
    try:
        results = await asyncio.gather(
            *[
                gemma3_model.chat(
                    [{"role": "user", "content": _words(length)}],
                    _generate_config(max_tokens),
                )
                for length, max_tokens in requests
            ]
        )
        for (length, max_tokens), result in zip(requests, results):
            words = range(_FIRST_WORD, _FIRST_WORD + length)
            prompt_ids = [_BOS, *words, _MODEL]
            assert result["choices"][0]["message"]["content"] == _greedy_text(
                gemma3_model, prompt_ids, max_tokens
            )
            assert result["usage"]["prompt_tokens"] == len(prompt_ids)
    finally:
        await gemma3_model.stop_scheduler()


@pytest.mark.asyncio
async def test_completion_skips_the_chat_template(gemma3_model):
    try:
        result = await gemma3_model.generate(_words(3), _generate_config(6))
        prompt_ids = [_BOS, *range(_FIRST_WORD, _FIRST_WORD + 3)]
        assert result["choices"][0]["text"] == _greedy_text(gemma3_model, prompt_ids, 6)
        assert result["usage"]["prompt_tokens"] == len(prompt_ids)
    finally:
        await gemma3_model.stop_scheduler()
