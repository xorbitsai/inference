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
"""Chat templates write the BOS token; encoding the prompt must not repeat it."""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, Mock

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from .. import BUILTIN_LLM_FAMILIES
from ..mlx.core import MLXChatModel, MLXVisionModel
from ..sglang.core import SGLANGChatModel
from ..transformers.core import PytorchChatModel
from ..utils import drop_repeated_bos
from ..vllm.core import VLLMChatModel, VLLMMultiModel

MESSAGES = [{"role": "user", "content": "Hello"}]
BOS = "<|begin_of_text|>"


def _tokenizer(add_bos=True, chat_template=None):
    """A byte-level tokenizer that adds a BOS like the one of Llama 3."""
    vocab = {char: i for i, char in enumerate(pre_tokenizers.ByteLevel.alphabet())}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.add_special_tokens([BOS])
    if add_bos:
        backend.post_processor = processors.TemplateProcessing(
            single=f"{BOS} $A", special_tokens=[(BOS, backend.token_to_id(BOS))]
        )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token=BOS)
    tokenizer.chat_template = chat_template
    return tokenizer


def _model(model_class, family_name, tokenizer):
    model = object.__new__(model_class)
    model.model_family = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == family_name
    )
    model.model_uid = "bos-test"
    model.model_path = "missing"
    model.reasoning_parser = None
    model.tool_parser = None
    model._context_length = 8192
    model._context_length_limit = None
    model._model_config = {}
    model._model_generation_config = {}
    model.lora_requests = []
    model._tokenizer = tokenizer
    model._get_tokenizer = (
        AsyncMock(return_value=tokenizer)
        if issubclass(model_class, (VLLMChatModel, VLLMMultiModel))
        else lambda *args: tokenizer
    )
    return model


def _expected(model, tokenizer):
    return tokenizer.apply_chat_template(
        MESSAGES,
        chat_template=model.model_family.chat_template or None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )


# The Llama 3 template spells the BOS out, the others use ``bos_token``.
FAMILIES = ["llama-3-instruct", "llama-3.1-instruct", "deepseek-r1-distill-llama"]


@pytest.mark.parametrize("add_bos", [True, False])
@pytest.mark.parametrize("family_name", FAMILIES)
def test_transformers_chat_prompt_has_one_bos(family_name, add_bos):
    tokenizer = _tokenizer(add_bos)
    model = _model(PytorchChatModel, family_name, tokenizer)
    model._device = "cpu"
    request = types.SimpleNamespace(
        prompt=MESSAGES,
        full_prompt=None,
        generate_config={},
        sanitized_generate_config={"max_tokens": 8},
        call_ability="chat",
        is_prefill=True,
        stopped=False,
        stream_interval=1,
    )

    model.prepare_batch_inference([request])

    expected = _expected(model, tokenizer)
    assert expected.count(tokenizer.bos_token_id) == 1
    assert model.build_prompt_token_ids([request.full_prompt], [request]) == [expected]
    assert model.build_prefill_inputs([request.full_prompt], [request]).tolist() == [
        expected
    ]
    assert model.count_tokens(MESSAGES) == len(expected)


async def _chat_prompt(model):
    """Return the prompt that a chat request hands to the engine."""
    model.async_generate = AsyncMock(
        return_value={
            "id": "completion-test",
            "model": model.model_uid,
            "created": 1,
            "choices": [{"index": 0, "text": "Hi", "finish_reason": "stop"}],
            "usage": {},
        }
    )
    await model.async_chat(MESSAGES, {"stream": False})
    return model.async_generate.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("add_bos", [True, False])
@pytest.mark.parametrize("family_name", FAMILIES + ["gemma-3-1b-it"])
async def test_vllm_chat_prompt_has_one_bos(family_name, add_bos, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(TokensPrompt=dict))
    tokenizer = _tokenizer(add_bos)
    model = _model(VLLMChatModel, family_name, tokenizer)

    prompt = await _chat_prompt(model)

    # vLLM encodes a text prompt with the tokenizer's default special tokens.
    expected = _expected(model, tokenizer)
    assert tokenizer(prompt).input_ids == expected
    assert await model.async_count_tokens(MESSAGES) == len(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("add_bos", [True, False])
async def test_mlx_chat_prompt_has_one_bos(add_bos):
    tokenizer = _tokenizer(add_bos)
    model = _model(MLXChatModel, "llama-3-instruct", tokenizer)

    prompt = await _chat_prompt(model)

    expected = _expected(model, tokenizer)
    assert prompt.tokens == tokenizer.encode(prompt) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family_name,add_bos",
    [
        ("llama-3-instruct", True),
        ("llama-3-instruct", False),
        # Rendered without a tokenizer, so only the tokenizer writes the BOS.
        ("llama-3.1-instruct", True),
    ],
)
async def test_sglang_chat_prompt_has_one_bos(family_name, add_bos):
    tokenizer = _tokenizer(add_bos)
    model = _model(SGLANGChatModel, family_name, tokenizer)
    model._engine = object()
    model._prefill_tokenizer = None
    model._prefill_tokenizer_lock = asyncio.Lock()
    model._get_tokenizer = Mock(return_value=tokenizer)

    prompts = [await _chat_prompt(model) for _ in range(2)]

    # SGLang encodes a text prompt with the tokenizer's default special tokens.
    expected = _expected(model, tokenizer)
    assert [tokenizer.encode(prompt) for prompt in prompts] == [expected] * 2
    # Its runtime builds a new tokenizer on every call.
    model._get_tokenizer.assert_called_once()
    assert await model.async_count_tokens(MESSAGES) == len(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family_name, load_error",
    [
        ("llama-3.1-instruct", OSError),
        ("llama-3-instruct", OSError),
        ("llama-3-instruct", None),  # It loads, but it cannot encode.
    ],
)
async def test_sglang_chat_does_not_need_a_local_tokenizer(family_name, load_error):
    tokenizer = _tokenizer()
    tokenizer.encode = Mock(side_effect=RuntimeError)
    model = _model(SGLANGChatModel, family_name, tokenizer)
    model._engine = object()
    model._prefill_tokenizer = None
    model._prefill_tokenizer_lock = asyncio.Lock()
    model._get_tokenizer = Mock(return_value=tokenizer, side_effect=load_error)

    prompt = await _chat_prompt(model)

    # The SGLang server encodes the rendered text.
    chat_template = model.model_family.chat_template
    assert prompt == model.get_full_context(MESSAGES, chat_template)
    model._get_tokenizer.assert_called_once()


@pytest.mark.asyncio
async def test_sglang_chat_prompt_rendered_with_a_tokenizer_has_one_bos():
    tokenizer = _tokenizer()
    model = _model(SGLANGChatModel, "MiniCPM5-15B-A2.5B", tokenizer)

    prompt = await _chat_prompt(model)

    assert tokenizer.encode(prompt) == _expected(model, tokenizer)


# Gemma 4 has no built-in template: engines render the one of its tokenizer.
GEMMA4_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}<|turn>{{ message.role }}\n"
    "{% if message.content is string %}{{ message.content }}{% else %}"
    "{% for part in message.content if part.type == 'text' %}{{ part.text }}"
    "{% endfor %}{% endif %}<turn|>\n{% endfor %}<|turn>model\n"
)


@pytest.fixture(params=[False, True], ids=["text", "image"])
def has_image(request, monkeypatch):
    images = ["data:image/png;base64,AAAA"] if request.param else None
    media = types.SimpleNamespace(
        process_mm_info=None,
        process_audio_info=lambda *args, **kwargs: None,
        process_vision_info=lambda messages, return_video_kwargs=False: (
            (images, None, {}) if return_video_kwargs else (images, None)
        ),
    )
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", media)
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", media)
    return request.param


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family_name,add_bos", [("gemma-3-it", True), ("gemma-4", True), ("gemma-4", False)]
)
async def test_vllm_multimodal_chat_prompt_has_one_bos(
    family_name, add_bos, has_image, monkeypatch
):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(TokensPrompt=dict))
    tokenizer = _tokenizer(add_bos, GEMMA4_TEMPLATE)
    model = _model(VLLMMultiModel, family_name, tokenizer)

    # The path without ``max_tokens``, where Xinference encodes the prompt.
    inputs, *_ = await model._prepare_chat_inputs(MESSAGES, {})
    tokens = await model._gen_tokens_prompt(tokenizer, inputs, {})

    expected = _expected(model, tokenizer)
    assert expected.count(tokenizer.bos_token_id) == 1
    assert tokens["prompt_token_ids"] == expected


@pytest.mark.parametrize("add_bos", [True, False])
def test_mlx_vision_chat_prompt_has_one_bos(add_bos, has_image):
    tokenizer = _tokenizer(add_bos, GEMMA4_TEMPLATE)
    model = _model(MLXVisionModel, "gemma-4", tokenizer)

    inputs, _, _, config = model._prepare_chat_inputs(MESSAGES, {})

    if has_image:
        # The model's processor encodes it and decides about special tokens.
        assert inputs["prompt"] == tokenizer.apply_chat_template(
            MESSAGES, add_generation_prompt=True, tokenize=False
        )
        return
    expected = _expected(model, tokenizer)
    assert tokenizer.encode(inputs["prompt"]) == expected
    # The part before the last message can be reused by the next request.
    prefix = tokenizer.encode(f"{BOS}<|turn>user\n", add_special_tokens=False)
    assert expected[: config["prompt_cache_prefix_len"]] == prefix


def test_bos_is_kept_if_the_tokenizer_only_adds_an_eos_with_the_same_id():
    tokenizer = _tokenizer(add_bos=False)
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single=f"$A {BOS}", special_tokens=[(BOS, tokenizer.bos_token_id)]
    )

    assert drop_repeated_bos(f"{BOS}Hello", tokenizer) == f"{BOS}Hello"
