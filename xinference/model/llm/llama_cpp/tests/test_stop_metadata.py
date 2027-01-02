# CI: linux

import json
from concurrent.futures import Future

import pytest

from xinference.api.protocols import anthropic_stream_events, openai_to_anthropic
from xinference.model.llm.context_length import ContextLengthExceeded
from xinference.model.llm.llama_cpp.core import XllamaCppModel, _annotate_stop_sequence


class _InlineExecutor:
    def submit(self, fn):
        future = Future()
        future.set_result(fn())
        return future


class _FakeLlamaCppServer:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []

    def handle_chat_completions(self, data, callback):
        self.requests.append(data.copy())
        for response in self.responses:
            callback(response)

    def handle_completions(self, data, callback):
        self.requests.append(data.copy())
        for response in self.responses:
            callback(response)


def _new_fake_llamacpp_model(responses):
    model = XllamaCppModel.__new__(XllamaCppModel)
    model.model_uid = "test-model"
    model.reasoning_parser = None
    model.tool_parser = None
    model._executor = _InlineExecutor()
    model._llm = _FakeLlamaCppServer(responses)
    return model


def test_annotate_stop_sequence_preserves_backend_marker():
    response = {"choices": [{"finish_reason": "stop", "stop": "HALT"}]}

    assert _annotate_stop_sequence(response, ["HALT"]) == "HALT"
    assert response["choices"][0]["stop_sequence"] == "HALT"


def test_annotate_stop_sequence_uses_matching_text_as_fallback():
    response = {"choices": [{"finish_reason": "stop", "text": "answer HALT"}]}

    assert _annotate_stop_sequence(response, ["HALT"]) == "HALT"
    assert response["choices"][0]["stop_sequence"] == "HALT"


def test_annotate_stop_sequence_accepts_single_string_and_ignores_empty():
    single = {"choices": [{"finish_reason": "stop", "text": "answer HALT"}]}
    assert _annotate_stop_sequence(single, "HALT") == "HALT"
    assert single["choices"][0]["stop_sequence"] == "HALT"

    mixed = {"choices": [{"finish_reason": "stop", "text": "answer HALT"}]}
    assert _annotate_stop_sequence(mixed, ["", "HALT"]) == "HALT"
    assert mixed["choices"][0]["stop_sequence"] == "HALT"

    empty = {"choices": [{"finish_reason": "stop", "text": "answer"}]}
    assert _annotate_stop_sequence(empty, [""]) is None
    assert "stop_sequence" not in empty["choices"][0]


def test_chat_and_generate_handle_string_and_empty_stop_without_mutating_config():
    response_chat = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 123,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4, "},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5},
        "__verbose": {"stopping_word": "5"},
    }
    chat_model = _new_fake_llamacpp_model([response_chat])
    chat_cfg = {"stop": "5"}
    chat_res = chat_model.chat([{"role": "user", "content": "count"}], chat_cfg)
    assert chat_cfg == {"stop": "5"}
    assert chat_model._llm.requests[0]["verbose"] is True
    assert chat_model._llm.requests[0]["stop"] == "5"
    assert chat_res["choices"][0]["stop_sequence"] == "5"

    response_gen = {
        "id": "cmpl-test",
        "object": "text_completion",
        "created": 123,
        "model": "test-model",
        "choices": [{"text": "1, 2, 3, 4, ", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5},
        "__verbose": {"stopping_word": "5"},
    }
    gen_model = _new_fake_llamacpp_model([response_gen])
    gen_cfg = {"stop": ["", "5"]}
    gen_res = gen_model.generate("count", gen_cfg)
    assert gen_cfg == {"stop": ["", "5"]}
    assert gen_model._llm.requests[0]["verbose"] is True
    assert gen_model._llm.requests[0]["stop"] == ["5"]
    assert gen_res["choices"][0]["stop_sequence"] == "5"

    for empty_stop in ("", [""]):
        empty_model = _new_fake_llamacpp_model(
            [
                {
                    "id": "cmpl-empty",
                    "object": "text_completion",
                    "created": 123,
                    "model": "test-model",
                    "choices": [{"text": "hello", "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            ]
        )
        empty_cfg = {"stop": empty_stop}
        empty_res = empty_model.generate("hi", empty_cfg)
        assert empty_cfg == {"stop": empty_stop}
        assert "verbose" not in empty_model._llm.requests[0]
        assert "stop" not in empty_model._llm.requests[0]
        assert "stop_sequence" not in empty_res["choices"][0]


def test_chat_maps_non_streaming_xllamacpp_verbose_stop_marker():
    response = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 123,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4, "},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5},
        "__verbose": {"stopping_word": "5"},
    }
    model = _new_fake_llamacpp_model([response])

    openai_response = model.chat(
        [{"role": "user", "content": "count to 10"}], {"stop": ["5"]}
    )

    assert model._llm.requests[0]["verbose"] is True
    assert "__verbose" not in openai_response
    assert openai_response["choices"][0]["stop_sequence"] == "5"
    anthropic_response = openai_to_anthropic(
        openai_response, "test-model", stop_sequences=["5"]
    )
    assert anthropic_response["stop_reason"] == "stop_sequence"
    assert anthropic_response["stop_sequence"] == "5"


def test_generate_exposes_non_streaming_xllamacpp_verbose_stop_marker():
    response = {
        "id": "cmpl-test",
        "object": "text_completion",
        "created": 123,
        "model": "test-model",
        "choices": [{"text": "1, 2, 3, 4, ", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5},
        "__verbose": {"stopping_word": "5"},
    }
    model = _new_fake_llamacpp_model([response])

    completion = model.generate("count to 10", {"stop": ["5"]})

    assert model._llm.requests[0]["verbose"] is True
    assert "__verbose" not in completion
    assert completion["choices"][0]["stop_sequence"] == "5"


def test_generate_carries_stream_marker_to_empty_final_chunk():
    responses = [
        {
            "id": "cmpl-test",
            "object": "text_completion.chunk",
            "created": 123,
            "model": "test-model",
            "choices": [{"text": "1, 2, 3, 4, ", "finish_reason": None}],
            "__verbose": {"stopping_word": "5"},
        },
        {
            "id": "cmpl-test",
            "object": "text_completion.chunk",
            "created": 123,
            "model": "test-model",
            "choices": [{"text": "", "finish_reason": "stop"}],
        },
    ]
    model = _new_fake_llamacpp_model(responses)
    chunks = list(model.generate("count to 10", {"stream": True, "stop": ["5"]}))

    assert model._llm.requests[0]["verbose"] is True
    assert "__verbose" not in chunks[0]
    assert chunks[-1]["choices"][0]["stop_sequence"] == "5"


@pytest.mark.asyncio
async def test_chat_carries_stream_marker_to_empty_final_chunk():
    responses = [
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "1, 2, 3, 4, "},
                    "finish_reason": None,
                }
            ],
            "__verbose": {"stopping_word": "5"},
        },
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    model = _new_fake_llamacpp_model(responses)
    chunks = list(
        model.chat(
            [{"role": "user", "content": "count to 10"}],
            {"stream": True, "stop": ["5"]},
        )
    )

    assert model._llm.requests[0]["verbose"] is True
    assert "__verbose" not in chunks[0]
    assert chunks[-1]["choices"][0]["stop_sequence"] == "5"

    async def stream_chunks():
        for chunk in chunks:
            yield chunk

    events = [
        json.loads(event["data"])
        async for event in anthropic_stream_events(
            stream_chunks(), "test-model", "req-test", stop_sequences=["5"]
        )
    ]
    message_delta = next(event for event in events if event["type"] == "message_delta")
    assert message_delta["delta"]["stop_reason"] == "stop_sequence"
    assert message_delta["delta"]["stop_sequence"] == "5"


@pytest.mark.parametrize("stream", [False, True])
def test_chat_diagnostics_capture_native_timings_before_conversion(stream):
    from xinference import inference_diagnostics

    response = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "created": 123,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                ("delta" if stream else "message"): {
                    "role": "assistant",
                    "content": "ok",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        "timings": {"prompt_ms": 12.5, "predicted_ms": 0, "prompt_n": 3},
    }
    model = _new_fake_llamacpp_model([response])
    sample = inference_diagnostics.ChatDiagnostics("req", {"engine": "llama.cpp"}, {})
    token = inference_diagnostics.current_chat.set(sample)
    try:
        result = model.chat([{"role": "user", "content": "hi"}], {"stream": stream})
    finally:
        inference_diagnostics.current_chat.reset(token)
    if stream:
        list(result)
    assert sample.fields["prefill_ms"] == 12.5
    assert sample.fields["decode_ms"] == 0
    assert sample.fields["input_tokens"] == 5
    assert "cached_tokens" not in sample.fields
    assert "verbose" not in model._llm.requests[0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("method", ["chat", "generate"])
def test_overlong_prompt_raises_context_length_exceeded(method, stream):
    error = {
        "code": 400,
        "type": "exceed_context_size_error",
        "message": "request (257 tokens) exceeds the available context size (256 tokens)",
        "n_prompt_tokens": 257,
        "n_ctx": 256,
    }
    model = _new_fake_llamacpp_model([{"error": error}])
    prompt = [{"role": "user", "content": "hi"}] if method == "chat" else "hi"

    with pytest.raises(ContextLengthExceeded, match="257 tokens") as raised:
        result = getattr(model, method)(prompt, {"stream": stream})
        if stream:
            list(result)

    assert (raised.value.input_tokens, raised.value.max_model_len) == (257, 256)
