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

import asyncio
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from packaging.requirements import Requirement
from packaging.version import Version

from xinference._model_catalog import load_model_catalog

from .....core.model import XINFERENCE_BATCHING_ALLOWED_VISION_MODELS
from .....core.utils import filter_virtualenv_packages_by_markers
from .....core.virtual_env_manager import expand_engine_dependency_placeholders
from ....scheduler.batch import BatchScheduler
from ....scheduler.request import InferenceRequest
from ... import generate_engine_config_by_model_family
from ...llm_family import (
    BUILTIN_LLM_FAMILIES,
    LLM_ENGINES,
    SUPPORTED_ENGINES,
    LLMFamilyV2,
    PytorchLLMSpecV2,
    check_engine_by_spec_parameters_with_virtual_env,
)
from ..core import NON_DEFAULT_MODEL_LIST
from ..gemma4 import Gemma4ChatModel
from .test_batch_inference import _make_legacy_cache
from .test_incremental_decode import _byte_level_tokenizer


class _Batch(dict):
    def to(self, device):
        return _Batch({k: v.to(device) for k, v in self.items()})

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(item)


class _Processor:
    def __init__(self):
        self.captured_kwargs = {}

    def apply_chat_template(self, prompts, **kwargs):
        self.captured_kwargs.update(kwargs)
        assert kwargs["tokenize"] is True
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["return_tensors"] == "pt"
        assert kwargs["return_dict"] is True
        assert kwargs["padding"] is True
        assert prompts == [["longer"], ["shorter"]]
        return _Batch(
            {
                "input_ids": torch.tensor([[1, 2, 3, 4], [0, 0, 5, 6]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]]),
            }
        )


class _DirectProcessor:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tokenize"] is True
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["return_tensors"] == "pt"
        assert kwargs["return_dict"] is True
        assert messages == [
            {"role": "user", "content": [{"type": "text", "text": "你好"}]}
        ]
        return _Batch(
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            }
        )


class _Streamer:
    def __init__(self, *args, **kwargs):
        self.items = []
        self.done = Event()

    def __iter__(self):
        self.done.wait(timeout=1)
        return iter(self.items)


class _Model:
    def generate(self, **kwargs):
        assert kwargs["max_new_tokens"] == 8
        assert kwargs["temperature"] == 1
        assert kwargs["input_ids"].tolist() == [[1, 2, 3]]
        kwargs["streamer"].items.extend(["你", "好"])
        kwargs["streamer"].done.set()


def _request(generate_config=None):
    return InferenceRequest([], None, True, "chat", generate_config)


def _family(architectures, model_id="google/gemma-4-E4B-it", model_size_in_billions=4):
    spec = PytorchLLMSpecV2(
        model_format="pytorch",
        model_size_in_billions=model_size_in_billions,
        quantization="none",
        model_id=model_id,
        model_revision=None,
    )
    return LLMFamilyV2(
        version=2,
        context_length=131072,
        model_type="LLM",
        model_name="gemma-4",
        model_lang=["en"],
        model_ability=["chat", "vision"],
        model_specs=[spec],
        chat_template=None,
        stop_token_ids=None,
        stop=None,
        architectures=architectures,
        virtualenv={"packages": ['transformers>=5.10.0 ; #engine# == "Transformers"']},
    )


def test_gemma4_registers_transformers_and_batching_support():
    assert "Gemma4ForConditionalGeneration" in NON_DEFAULT_MODEL_LIST
    assert "Gemma4UnifiedForConditionalGeneration" in NON_DEFAULT_MODEL_LIST
    assert "gemma-4" in XINFERENCE_BATCHING_ALLOWED_VISION_MODELS


def test_gemma4_virtualenv_uses_supported_transformers():
    family_path = Path(__file__).parents[2] / "models"
    families = load_model_catalog(family_path)
    gemma4 = next(x for x in families if x["model_name"] == "gemma-4")

    packages = expand_engine_dependency_placeholders(
        gemma4["virtualenv"]["packages"], "transformers"
    )
    packages = filter_virtualenv_packages_by_markers(packages, "transformers", "13.0")
    requirements = {
        Requirement(package).name: Requirement(package) for package in packages
    }

    transformers_requirement = requirements["transformers"]
    assert Version("5.10.0") in transformers_requirement.specifier
    assert Version("5.9.9") not in transformers_requirement.specifier
    assert "accelerate" in requirements


def test_gemma4_match_json_accepts_gemma4_conditional_generation():
    family = _family(["Gemma4ForConditionalGeneration"])
    spec = family.model_specs[0]

    assert Gemma4ChatModel.match_json(family, spec, "none") is True


def test_gemma4_unified_selection_does_not_depend_on_host_transformers(
    monkeypatch,
):
    import transformers

    family = _family(
        ["Gemma4ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration"],
        model_id="google/gemma-4-12B-it",
    )
    spec = family.model_specs[0]

    monkeypatch.setattr(transformers, "__version__", "5.5.0")
    assert Gemma4ChatModel.match_json(family, spec, "none") is True

    family.model_specs[0].model_size_in_billions = 12
    monkeypatch.setitem(SUPPORTED_ENGINES, "Transformers", [Gemma4ChatModel])
    monkeypatch.setitem(LLM_ENGINES, "gemma-4", {})
    generate_engine_config_by_model_family(family)

    assert (
        check_engine_by_spec_parameters_with_virtual_env(
            "Transformers",
            "gemma-4",
            "pytorch",
            12,
            "none",
            llm_family=family,
        )
        is Gemma4ChatModel
    )


def test_gemma4_unified_checks_transformers_version_before_loading(monkeypatch):
    import transformers

    family = _family(
        ["Gemma4ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration"],
        model_id="google/gemma-4-12B-it",
        model_size_in_billions=12,
    )

    monkeypatch.setattr(transformers, "__version__", "5.9.0")
    with pytest.raises(
        ImportError,
        match="Gemma-4 unified Transformers backend requires transformers>=5.10.0",
    ):
        Gemma4ChatModel._ensure_model_spec_transformers_version(family.model_specs[0])

    monkeypatch.setattr(transformers, "__version__", "5.10.0")
    Gemma4ChatModel._ensure_model_spec_transformers_version(family.model_specs[0])


def test_gemma4_prefill_uses_attention_mask_for_left_padding():
    model = Gemma4ChatModel.__new__(Gemma4ChatModel)
    model._processor = _Processor()
    model._device = torch.device("cpu")

    first = _request()
    second = _request()

    kwargs = model.build_prefill_kwargs([["longer"], ["shorter"]], [first, second])

    assert kwargs["input_ids"].tolist() == [[1, 2, 3, 4], [0, 0, 5, 6]]
    assert kwargs["attention_mask"].tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]
    assert kwargs["position_ids"].tolist() == [[0, 1, 2, 3], [0, 0, 0, 1]]

    assert first.prompt_tokens == [1, 2, 3, 4]
    assert first.padding_len == 0
    assert first.extra_kwargs["attention_mask_seq_len"] == 4
    assert first.extra_kwargs["max_position_id"] == 3

    assert second.prompt_tokens == [5, 6]
    assert second.padding_len == 2
    assert second.extra_kwargs["attention_mask_seq_len"] == 2
    assert second.extra_kwargs["max_position_id"] == 1


def test_gemma4_batching_forwards_tools_and_chat_template_kwargs():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    generate_config = {
        "tools": tools,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    model = Gemma4ChatModel.__new__(Gemma4ChatModel)
    model._processor = _Processor()
    model._tokenizer = object()
    model.model_family = SimpleNamespace(stop_token_ids=None)
    model._device = torch.device("cpu")
    model.reasoning_parser = None

    model.build_prefill_kwargs(
        [["longer"], ["shorter"]],
        [_request(generate_config), _request(dict(generate_config))],
    )

    assert model._processor.captured_kwargs["tools"] == tools
    assert model._processor.captured_kwargs["enable_thinking"] is False


def test_gemma4_scheduler_separates_incompatible_template_kwargs():
    model = Gemma4ChatModel.__new__(Gemma4ChatModel)
    model._pytorch_model_config = {"max_num_seqs": 4}
    scheduler = BatchScheduler(model)
    first = _request({"chat_template_kwargs": {"enable_thinking": False}})
    second = _request({"chat_template_kwargs": {"enable_thinking": False}})
    third = _request({"chat_template_kwargs": {"enable_thinking": True}})
    scheduler._waiting_queue.extend([first, second, third])

    assert scheduler._handle_request() == [first, second]
    assert list(scheduler._waiting_queue) == [third]


def test_gemma4_completions_keep_their_plain_prompts(tmp_path):
    # There is no processor: the chat template only takes messages.
    model = Gemma4ChatModel(
        "gemma-4-0",
        _family(["Gemma4ForConditionalGeneration"]),
        str(tmp_path),
        {"device": "cpu", "max_num_seqs": 4},
    )
    model._tokenizer = _byte_level_tokenizer()
    model._device = torch.device("cpu")
    model._context_length = 1024
    prompts = ["Hello there", "Hi"]
    completions = [
        InferenceRequest(prompt, None, True, "generate", {"max_tokens": 8})
        for prompt in prompts
    ]
    chat = _request({"max_tokens": 8})
    scheduler = BatchScheduler(model)
    scheduler._waiting_queue.extend([*completions, chat])

    assert scheduler._handle_request() == completions
    assert list(scheduler._waiting_queue) == [chat]

    model.prepare_batch_inference(completions)
    kwargs = model.build_prefill_kwargs(prompts, completions)
    for prompt, input_ids, mask in zip(
        prompts, kwargs["input_ids"], kwargs["attention_mask"]
    ):
        assert model._tokenizer.decode(input_ids[mask.bool()]) == prompt


def _direct_model(monkeypatch):
    import transformers

    model = Gemma4ChatModel.__new__(Gemma4ChatModel)
    model.model_uid = "gemma-4"
    model.reasoning_parser = None
    model.tool_parser = None
    model.model_family = _family(["Gemma4ForConditionalGeneration"])
    model._processor = _DirectProcessor()
    model._tokenizer = object()
    model._model = _Model()
    model._device = torch.device("cpu")

    monkeypatch.setattr(transformers, "TextIteratorStreamer", _Streamer)
    return model


def test_gemma4_direct_chat_streaming_returns_iterator(monkeypatch):
    model = _direct_model(monkeypatch)
    generate_config = {
        "stream": True,
        "max_tokens": 8,
        "stream_options": {"include_usage": True},
    }
    iterator = asyncio.run(
        model._direct_chat(
            [{"role": "user", "content": "你好"}],
            generate_config,
        )
    )

    assert iterator is not None
    assert hasattr(iterator, "__iter__")
    chunks = list(iterator)
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"]["content"] == "你"
    assert chunks[1]["choices"][0]["delta"]["content"] == "好"
    assert chunks[2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[3]["choices"] == []
    assert chunks[3]["usage"]["completion_tokens"] == 2
    assert generate_config["stream_options"] == {"include_usage": True}


def test_gemma4_direct_chat_non_streaming_returns_completion(monkeypatch):
    model = _direct_model(monkeypatch)
    completion = asyncio.run(
        model._direct_chat(
            [{"role": "user", "content": "你好"}],
            {"stream": False, "max_tokens": 8},
        )
    )

    assert completion["object"] == "chat.completion"
    assert completion["choices"][0]["message"]["content"] == "你好"
    assert completion["usage"]["prompt_tokens"] == 3
    assert completion["usage"]["completion_tokens"] == 2
    assert completion["usage"]["total_tokens"] == 5


def test_gemma4_direct_inputs_forward_tools_to_chat_template():
    captured = {}

    class _ToolProcessor:
        def apply_chat_template(self, messages, **kwargs):
            captured.update(kwargs)
            return _Batch(
                {
                    "input_ids": torch.tensor([[1, 2, 3]]),
                    "attention_mask": torch.tensor([[1, 1, 1]]),
                }
            )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    model = Gemma4ChatModel.__new__(Gemma4ChatModel)
    model._processor = _ToolProcessor()
    model._device = torch.device("cpu")
    model.reasoning_parser = None

    model.build_inputs_from_messages(
        [{"role": "user", "content": "天气如何？"}], {"tools": tools}
    )

    assert captured["tools"] == tools


# The checkpoint declares all of these as special tokens.
SPECIAL_TOKENS = [
    "<turn|>",
    "<|tool_response>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    '<|"|>',
]


class _ScriptedModel:
    """Generate one fixed text, in a batch or directly."""

    config = SimpleNamespace(max_position_embeddings=1024)

    def __init__(self, tokenizer, text):
        self.token_ids = tokenizer.encode(text, add_special_tokens=False)
        self.vocab_size = len(tokenizer)
        self.steps = 0
        self.cache_len = 0

    def to(self, device):
        return self

    def get_memory_footprint(self):
        return 0

    def __call__(self, input_ids, **kwargs):
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros((batch_size, seq_len, self.vocab_size))
        # A batch goes on for a few rounds after the last token.
        logits[:, :, self.token_ids[min(self.steps, len(self.token_ids) - 1)]] = 1.0
        self.steps += 1
        self.cache_len += seq_len
        return SimpleNamespace(
            logits=logits,
            past_key_values=_make_legacy_cache(batch_size, self.cache_len),
        )

    def generate(self, streamer, input_ids, **kwargs):
        streamer.put(input_ids)
        for token_id in self.token_ids:
            streamer.put(torch.tensor([token_id]))
        streamer.end()


class _PromptProcessor:
    def apply_chat_template(self, messages, **kwargs):
        input_ids = torch.tensor([[1, 2, 3]])
        return _Batch(
            {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_num_seqs", [16, 1], ids=["batch", "direct"])
@pytest.mark.parametrize(
    "text, tools, expected",
    [
        (
            '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:3}<tool_call|>'
            "<|tool_response>",
            [{"type": "function", "function": {"name": "get_weather"}}],
            ("", "", "get_weather", '{"city": "Paris", "days": 3}', "tool_calls"),
        ),
        (
            "<|channel>thought\nThe user says hi.<channel|>Hello!<turn|>",
            None,
            ("Hello!", "The user says hi.", "", "", "stop"),
        ),
    ],
    ids=["tool_call", "thought"],
)
async def test_gemma4_parsers_get_the_special_tokens(
    monkeypatch, tmp_path, text, tools, expected, max_num_seqs, stream
):
    tokenizer = _byte_level_tokenizer(*SPECIAL_TOKENS)
    family = next(f for f in BUILTIN_LLM_FAMILIES if f.model_name == "gemma-4")
    family = family.copy(
        update={
            "model_specs": family.model_specs[:1],
            "stop_token_ids": tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS[:2]),
        }
    )
    model = Gemma4ChatModel(
        "gemma-4-0",
        family,
        str(tmp_path),
        {
            "device": "cpu",
            "max_num_seqs": max_num_seqs,
            "enable_thinking": not tools,
            "reasoning_content": True,
        },
    )
    model._processor = _PromptProcessor()
    monkeypatch.setattr(
        model,
        "_load_model",
        lambda **kwargs: (_ScriptedModel(tokenizer, text), tokenizer),
    )
    model.load()

    config = {"max_tokens": 200, "temperature": 0.0, "stream": stream}
    if tools:
        config["tools"] = tools
    try:
        result = await model.chat([{"role": "user", "content": "Hi"}], config)
        if not stream:
            choices = result["choices"]
        elif max_num_seqs == 1:
            choices = [choice for chunk in result for choice in chunk["choices"]]
        else:
            choices = [c async for chunk in result for c in chunk["choices"]]
    finally:
        await model.stop_scheduler()

    messages = [choice["delta" if stream else "message"] for choice in choices]
    calls = [c["function"] for m in messages for c in m.get("tool_calls") or []]
    assert (
        "".join(message.get("content") or "" for message in messages),
        "".join(message.get("reasoning_content") or "" for message in messages),
        "".join(call.get("name") or "" for call in calls),
        "".join(call.get("arguments") or "" for call in calls),
        choices[-1]["finish_reason"],
    ) == expected
    # Ending at the model's own end token is not a match of a stop string.
    assert not choices[-1].get("stop_sequence")
