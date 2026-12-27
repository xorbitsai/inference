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

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ..transformers.multimodal.qwen2_audio import Qwen2AudioChatModel
from ..transformers.multimodal.qwen2_vl import Qwen2VLChatModel


@pytest.fixture
def adapter():
    from transformers import BatchFeature

    model = object.__new__(Qwen2VLChatModel)
    model._pytorch_model_config = {}
    model.model_uid = "qwen2-vl-test"
    model.reasoning_parser = None
    model._tokenizer = Mock(encode=lambda text, **kwargs: text.split())
    model.build_inputs_from_messages = Mock(
        return_value=BatchFeature({"input_ids": [[1, 2, 3]]})
    )
    model._model = SimpleNamespace(
        generate=Mock(side_effect=lambda **kw: kw["streamer"].end())
    )
    return model


def complete(adapter, stream, config=None):
    result = adapter.build_direct_chat_result([], {"stream": stream, **(config or {})})
    return list(result) if stream else result


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("temperature", [0, 1e-6, 1e-5, 0.7, None])
def test_temperature_reaches_generate(adapter, stream, temperature):
    def generate(**kwargs):
        from transformers import TemperatureLogitsWarper

        if kwargs.get("do_sample", True):
            TemperatureLogitsWarper(float(kwargs["temperature"]))
        kwargs["streamer"].on_finalized_text("answer", stream_end=True)

    adapter._model.generate.side_effect = generate
    config = {} if temperature is None else {"temperature": temperature}
    result = complete(adapter, stream, config)
    text = (
        "".join(c["choices"][0]["delta"].get("content", "") for c in result)
        if stream
        else result["choices"][0]["message"]["content"]
    )
    assert text == "answer"
    kwargs = adapter._model.generate.call_args.kwargs
    assert kwargs["do_sample"] is (temperature != 0)
    if temperature != 0:
        assert kwargs["temperature"] == (1 if temperature is None else temperature)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stage", ["before", "partial", "ended"])
def test_producer_errors_reach_caller(adapter, monkeypatch, stream, stage):
    from transformers import TextIteratorStreamer

    stopped = Event()
    original_next = TextIteratorStreamer.__next__

    def next_text(self):
        try:
            return original_next(self)
        except StopIteration:
            stopped.set()
            raise

    monkeypatch.setattr(TextIteratorStreamer, "__next__", next_text)
    error = RuntimeError("generation failed")

    def generate(**kwargs):
        if stage == "partial":
            kwargs["streamer"].on_finalized_text("partial ")
        if stage == "ended":
            kwargs["streamer"].end()
            assert stopped.wait(5)
        raise error

    adapter._model.generate.side_effect = generate
    chunks = []
    with pytest.raises(RuntimeError) as caught:
        if stream:
            for chunk in adapter.build_direct_chat_result([], {"stream": True}):
                chunks.append(chunk)
        else:
            complete(adapter, False)
    assert caught.value is error
    assert all(c["choices"][0]["finish_reason"] is None for c in chunks)
    if stream and stage == "partial":
        assert chunks[0]["choices"][0]["delta"]["content"] == "partial "


@pytest.mark.parametrize("stream", [False, True])
def test_empty_eos_completes_normally(adapter, stream):
    result = complete(adapter, stream)
    assert (result[-1] if stream else result)["choices"][0]["finish_reason"] == "stop"
    assert (result[-1] if stream else result)["usage"]["completion_tokens"] == 0


def test_request_errors_are_isolated(adapter):
    def generate(**kwargs):
        if kwargs["max_new_tokens"] == 1:
            raise RuntimeError("first request")
        kwargs["streamer"].end()

    adapter._model.generate.side_effect = generate
    failed, _ = adapter.build_streaming_iter([], {"max_tokens": 1})
    succeeded, _ = adapter.build_streaming_iter([], {})
    assert list(succeeded) == [""]
    with pytest.raises(RuntimeError, match="first request"):
        list(failed)


@pytest.mark.parametrize("close", [False, True])
@pytest.mark.timeout(10)
def test_iterator_waits_for_native_exit_after_end_or_close(adapter, close):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError

    release, finished = Event(), Event()

    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text("partial", stream_end=not close)
        release.wait(5)
        finished.set()

    adapter._model.generate.side_effect = generate
    iterator, _ = adapter.build_streaming_iter([], {})
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            assert next(iterator) == "partial"
            completion = executor.submit(
                iterator.close if close else lambda: list(iterator)
            )
            with pytest.raises(TimeoutError):
                completion.result(timeout=0.05)
            assert not finished.is_set()
        finally:
            release.set()
        completion.result(timeout=5)
        assert finished.is_set()


@pytest.fixture
def tiny_adapter(adapter):
    """The adapter on a tiny random model that really generates."""
    import torch
    from transformers import BatchFeature, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=0,
    )
    adapter._model = Qwen2ForCausalLM(config).eval()
    adapter._tokenizer = SimpleNamespace(
        decode=lambda ids, **kwargs: "".join(f"<{int(i)}>" for i in ids),
        encode=lambda text, **kwargs: text.split("><"),
    )
    adapter.build_inputs_from_messages = lambda *args: BatchFeature(
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        }
    )
    return adapter


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "case,expected",
    [
        ("limit", "length"),
        ("eos_before_limit", "stop"),
        ("eos_at_limit", "stop"),
        ("stop_string_at_limit", "stop"),
    ],
)
def test_finish_reason(tiny_adapter, stream, case, expected):
    def finish_reason(**config):
        config = {"temperature": 0, "max_tokens": 4, **config}
        result = complete(tiny_adapter, stream, config)
        return (result[-1] if stream else result)["choices"][0]["finish_reason"]

    import torch

    output = tiny_adapter._model.generate(
        torch.tensor([[1, 2, 3]]), max_new_tokens=4, do_sample=False
    )[0, 3:].tolist()
    config = {}
    if case == "eos_before_limit":
        config["max_tokens"] = 8
    if case.startswith("eos"):
        assert output[-1] not in output[:-1]
        tiny_adapter._model.generation_config.eos_token_id = [63, output[-1]]
    elif case == "stop_string_at_limit":
        config["stop"] = f"<{output[-1]}>"
    assert finish_reason(**config) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "model_limit,max_tokens,eos,expected",
    [
        (4, 32, False, "length"),
        (4, 32, True, "stop"),
        (None, 7, False, "length"),
        (None, 7, True, "stop"),
    ],
)
def test_qwen2_audio_finish_reason(
    tiny_adapter, stream, model_limit, max_tokens, eos, expected
):
    """Qwen2-Audio passes max_length, which the model's max_new_tokens overrides."""
    import torch

    audio = object.__new__(Qwen2AudioChatModel)
    vars(audio).update(vars(tiny_adapter))
    audio._processor = SimpleNamespace(tokenizer=tiny_adapter._tokenizer)
    output = audio._model.generate(
        torch.tensor([[1, 2, 3]]), max_new_tokens=4, do_sample=False
    )[0, 3:].tolist()
    generation_config = audio._model.generation_config
    generation_config.max_new_tokens = model_limit
    if eos:
        assert output[-1] not in output[:-1]
        generation_config.eos_token_id = output[-1]
    result = complete(audio, stream, {"max_tokens": max_tokens})
    result = result[-1] if stream else result
    assert result["usage"]["completion_tokens"] == 4
    assert result["choices"][0]["finish_reason"] == expected


@pytest.mark.timeout(10)
def test_dropped_stream_cancels_generation(adapter):
    cancelled = Event()

    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text("partial")
        while not kwargs["stopping_criteria"][-1](None, None):
            pass
        cancelled.set()
        kwargs["streamer"].end()

    adapter._model.generate.side_effect = generate
    iterator, _ = adapter.build_streaming_iter([], {})
    assert next(iterator) == "partial"
    del iterator
    assert cancelled.wait(5)
