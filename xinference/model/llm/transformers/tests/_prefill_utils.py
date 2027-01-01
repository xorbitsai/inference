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
"""Small offline model fixtures shared by prefill tests."""

import types

import pytest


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


def _make_model(
    monkeypatch,
    tmp_path,
    model_config,
    hybrid=False,
    sliding=False,
    tokenizer=None,
    *,
    mistral_config=None,
    model_class=None,
    peft_model=None,
):
    from ..core import PytorchChatModel

    model = (model_class or PytorchChatModel)(
        "test-0", _family(), str(tmp_path), model_config, peft_model
    )

    if sliding:
        from transformers import MistralForCausalLM

        inner = MistralForCausalLM(mistral_config or _mistral_config()).eval()
    elif hybrid:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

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
        inner = Qwen3_5ForCausalLM(config).eval()
        inner.get_memory_footprint = lambda: 0
    else:
        from transformers import LlamaForCausalLM

        inner = LlamaForCausalLM(_llama_config()).eval()

    tokenizer = tokenizer or _WordTokenizer()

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


def _continuation_engine(kind):
    from transformers import AutoModelForCausalLM

    from ..chunked_prefill import ChunkedPrefillEngine

    if kind == "lfm2":
        config_cls = pytest.importorskip(
            "transformers.models.lfm2.configuration_lfm2"
        ).Lfm2Config
        config = config_cls(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            layer_types=["conv", "full_attention"],
            block_multiple_of=8,
        )
    else:
        config = _llama_config()
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
    owner = types.SimpleNamespace(
        _model=model,
        _tokenizer=_WordTokenizer(),
        get_runtime_context_length=lambda: 256,
    )
    return ChunkedPrefillEngine(owner, {})
