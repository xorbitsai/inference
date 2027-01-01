# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from packaging.version import Version

from ...tool_parsers.glm5_tool_parser import Glm5ToolParser
from ...tool_parsers.qwen_tool_parser import QwenToolParser
from .. import core
from ..core import SGLANGChatModel
from ..streaming import MAX_COALESCED_DELTAS


@pytest.fixture
def stream_model(monkeypatch):
    events = []

    async def iter_any():
        for index, event in enumerate(events):
            if isinstance(event, bytes):
                yield event
                continue
            data = "data: " + json.dumps(event) + "\n\n"
            if index == len(events) - 1:
                data += "data: [DONE]\n\n"
            yield data.encode()

    response = MagicMock()
    response.__aenter__.return_value = response
    response.content.iter_any = iter_any
    session = MagicMock()
    session.__aenter__.return_value = session
    session.post.return_value = response
    monkeypatch.setattr("aiohttp.ClientSession", lambda **kwargs: session)
    model = object.__new__(SGLANGChatModel)
    model.model_uid = "test"
    model.reasoning_parser = None
    model._prefill_tokenizer = None
    model._prefill_tokenizer_lock = asyncio.Lock()
    model._active_request_ids = set()
    model._engine = SimpleNamespace(generate_url="http://unused/generate")
    return model, events


def event(text, tokens, reason=None):
    return {
        "text": text,
        "meta_info": {
            "prompt_tokens": 19,
            "completion_tokens": tokens,
            "finish_reason": {"type": reason} if reason else None,
            "cached_tokens": 7 if reason else 0,
        },
    }


async def chunks(model, chat=False, tools=None):
    config = {"stream": True, "stream_options": {"include_usage": True}}
    if chat:
        model._prepare_chat_inputs = AsyncMock(
            return_value=("prompt", None, None, {}, config)
        )
        result = await model.async_chat([{"role": "user", "content": "prompt"}], config)
    else:
        result = await model.async_generate("prompt", config, tools=tools)
    return [chunk async for chunk in result]


@pytest.mark.parametrize(
    "version,expected",
    [
        (None, None),
        ("0.5.9", None),
        ("0.5.10", None),
        ("0.5.11", True),
        ("1.0.1", True),
    ],
)
def test_incremental_runtime_defaults(stream_model, monkeypatch, version, expected):
    model, _ = stream_model
    model.model_family = SimpleNamespace(has_architecture=lambda *names: False)
    model.model_spec = SimpleNamespace(model_format="pytorch")
    model._n_worker = 1
    monkeypatch.setattr(model, "_get_cuda_count", lambda: 1)
    installed = Version(version) if version else None
    monkeypatch.setattr(core, "_get_sglang_version", lambda: installed)
    config = model._sanitize_model_config({})
    assert config.get("incremental_streaming_output") is expected
    if installed and installed.major == 0:
        assert config["triton_attention_reduce_in_fp32"] is False
    else:
        assert "triton_attention_reduce_in_fp32" not in config
    for explicit in (True, False):
        config = model._sanitize_model_config(
            {"incremental_streaming_output": explicit}
        )
        assert config["incremental_streaming_output"] is explicit


@pytest.mark.asyncio
@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("chat", [False, True])
async def test_runtime_stream_mode_repeated_text_and_split_utf8(
    stream_model, incremental, chat
):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": not incremental}
    model._engine.server_args = SimpleNamespace(
        incremental_streaming_output=incremental
    )
    texts = ["雪", "雪", "山水"] if incremental else ["雪", "雪雪", "雪雪山水"]
    wire = b"".join(
        b"data: " + json.dumps(event(s, count), ensure_ascii=False).encode() + b"\n\n"
        for s, count in zip(texts, (1, 2, 4))
    )
    # One UTF-8 character spans two reads. The second also contains multiple events.
    cut = wire.index("雪".encode()) + 1
    events.extend(
        [wire[:cut], wire[cut:], event("" if incremental else texts[-1], 4, "stop")]
    )
    result = await chunks(model, chat)
    choices = [c["choices"][0] for c in result[:-1]]
    visible = ["雪", "雪山水"] if incremental else ["雪", "雪", "山水"]
    assert [
        c["delta"]["content"] if chat else c["text"] for c in choices
    ] == visible + [""]
    assert [c["finish_reason"] for c in choices] == [None] * len(visible) + ["stop"]
    assert result[-1]["usage"]["completion_tokens"] == 4


def _sse(*events):
    return b"".join(
        b"data: " + json.dumps(item, ensure_ascii=False).encode() + b"\r\n\r\n"
        for item in events
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("started", [False, True])
async def test_queued_abort_preserves_only_observed_usage(
    stream_model, incremental, chat, started
):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    model.abort_request = AsyncMock()
    if started:
        first = event("雪", 1)
        first["meta_info"]["cached_tokens"] = 5
        events.append(first)
    # TokenizerManager._handle_abort_req omits prompt_tokens and can re-send
    # the cumulative text, even with incremental output enabled.
    events.append(
        {
            "text": "雪" if started else "",
            "output_ids": [42] if started else [],
            "meta_info": {
                "finish_reason": {"type": "abort", "message": "Abort in waiting queue"},
                "completion_tokens": int(started),
            },
        }
    )
    output = await chunks(model, chat)
    choices = [ch for item in output for ch in item["choices"]]
    assert [ch["finish_reason"] for ch in choices if ch["finish_reason"]] == ["abort"]
    assert "".join(
        (ch["delta"].get("content") or "") if chat else ch["text"] for ch in choices
    ) == ("雪" if started else "")
    assert output[-1]["choices"] == []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if started:
        usage.update(
            prompt_tokens=19,
            completion_tokens=1,
            total_tokens=20,
            prompt_tokens_details={"cached_tokens": 5},
        )
    assert output[-1]["usage"] == usage
    model.abort_request.assert_not_awaited()
    assert not model._active_request_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("incremental", [False, True])
async def test_abort_after_empty_delta_keeps_usage_without_echo(
    stream_model, chat, sparse, incremental
):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    held = event("" if incremental else "a", 2)
    held["meta_info"]["cached_tokens"] = 5
    abort = event("a", 2, "abort")
    if sparse:
        del abort["meta_info"]["prompt_tokens"]
    events.extend([event("a", 1), held, abort])

    result = await chunks(model, chat)
    choices = [choice for chunk in result for choice in chunk["choices"]]
    assert [choice["finish_reason"] for choice in choices] == [None, "abort"]
    assert (
        "".join(
            (c["delta"].get("content") or "") if chat else c["text"] for c in choices
        )
        == "a"
    )
    assert result[-1]["usage"] == {
        "prompt_tokens": 19,
        "completion_tokens": 2,
        "total_tokens": 21,
        "prompt_tokens_details": {"cached_tokens": 5},
    }


@pytest.mark.asyncio
async def test_advancing_abort_flushes_pending_scores(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    events.extend([event("a", 1), event("", 2), event("bc", 3, "abort")])
    for i, item in enumerate(events):
        item["meta_info"]["output_token_logprobs"] = [[-0.1, i, "abc"[i]]]
    stream = await model.async_generate("prompt", {"stream": True, "logprobs": 1})
    output = [chunk async for chunk in stream]
    choices = [chunk["choices"][0] for chunk in output]
    assert [c["text"] for c in choices] == ["a", "bc", ""]
    assert choices[1]["logprobs"]["tokens"] == ["b", "c"]
    assert choices[2]["finish_reason"] == "abort"
    assert output[-1]["usage"]["completion_tokens"] == 3


@pytest.mark.asyncio
async def test_running_abort_keeps_new_text_and_error_abort_is_not_success(
    stream_model,
):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    model.abort_request = AsyncMock()
    events.extend([event("a", 1), event("b", 2, "abort")])
    out = await chunks(model)
    assert [v["choices"][0]["text"] for v in out[:-1]] == ["a", "b", ""]
    assert out[-2]["choices"][0]["finish_reason"] == "abort"
    assert out[-1]["usage"]["completion_tokens"] == 2
    events[:] = [
        dict(
            text="",
            meta_info=dict(
                finish_reason={
                    "type": "abort",
                    "message": "capacity exceeded",
                    "status_code": 503,
                }
            ),
        )
    ]
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        await chunks(model)
    assert not model._active_request_ids


@pytest.mark.asyncio
async def test_non_stream_queued_abort(stream_model):
    model, _ = stream_model
    model._non_stream_generate = AsyncMock(
        return_value={
            "meta_info": {"finish_reason": "abort", "completion_tokens": 0},
        }
    )
    model.abort_request = AsyncMock()
    response = await model.async_generate("prompt")
    assert response["choices"][0]["finish_reason"] == "abort"
    assert response["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    model.abort_request.assert_not_awaited()
    assert not model._active_request_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("incremental", [False, True])
async def test_chat_keeps_distinct_byte_fragments_and_top_scores(
    stream_model, stream, incremental
):
    from tokenizers import Tokenizer, decoders, models

    # "高" = e9 ab 98. The two candidates at each position decode to the same
    # replacement character, but correspond to distinct byte-level BPE tokens.
    tokenizer = Tokenizer(
        models.BPE(vocab={"é«": 0, "ĺ": 1, "Ļ": 2, "æ": 3}, merges=[])
    )
    tokenizer.decoder = decoders.ByteLevel()
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    model._engine.get_tokenizer = MagicMock(
        return_value=SimpleNamespace(backend_tokenizer=tokenizer)
    )
    rows = [[-0.1, 0, "�"], [-0.2, 1, "�"]]
    top = [[rows[0], [-1.1, 3, "�"]], [rows[1], [-1.2, 2, "�"]]]
    first, last = event("", 1), event("高", 2, "length")
    first["meta_info"].update(
        output_token_logprobs=rows[:1], output_top_logprobs=top[:1]
    )
    start = 1 if stream and incremental else 0
    last["meta_info"].update(
        output_token_logprobs=rows[start:], output_top_logprobs=top[start:]
    )
    config = {"stream": stream, "logprobs": True, "top_logprobs": 2}
    model._prepare_chat_inputs = AsyncMock(
        return_value=("prompt", None, None, {}, config)
    )
    model._non_stream_generate = AsyncMock(return_value=last)
    events.append(_sse(first, last))
    result = await model.async_chat([{"role": "user", "content": "prompt"}], config)
    choices = (
        [c async for part in result for c in part["choices"]]
        if stream
        else result["choices"]
    )
    content = [
        row for c in choices if c.get("logprobs") for row in c["logprobs"]["content"]
    ]
    assert [row["token"] for row in content] == ["�", "�"]
    assert [row["bytes"] for row in content] == [[233, 171], [152]]
    assert [row["logprob"] for row in content] == [-0.1, -0.2]
    for row, expected in zip(content, [[230], [153]]):
        sampled, alternative = row["top_logprobs"]
        assert sampled["token"] == alternative["token"] == "�"
        assert sampled["logprob"] == row["logprob"]
        assert sampled["bytes"] == row["bytes"]
        assert alternative["bytes"] == expected
    assert [row["top_logprobs"][1]["logprob"] for row in content] == [-1.1, -1.2]


@pytest.mark.asyncio
async def test_abort_echo_with_usage_is_not_a_second_delta(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    events.extend([event("abc", 1), event("abc", 1, "abort")])
    result = await chunks(model)
    assert [item["choices"][0]["text"] for item in result[:-1]] == ["abc", ""]
    assert result[-2]["choices"][0]["finish_reason"] == "abort"
    assert result[-1]["usage"]["completion_tokens"] == 1


@pytest.mark.asyncio
async def test_fragment_fallback_preserves_legacy_shape_and_chat_rank(stream_model):
    from ...utils import _completion_logprobs_to_chat_logprobs

    model, _ = stream_model
    model._engine.get_tokenizer = MagicMock(return_value=object())
    meta = {
        "output_token_logprobs": [[-1.0, 5, "�"], [-0.2, 9, "a"]],
        "output_top_logprobs": [
            [[-0.5, 2, "�"], [-1.0, 5, "�"]],
            [[-0.2, 9, "a"], [-10000.0, 10, "a"]],
        ],
    }
    lp = model._build_logprobs(meta)
    await model._resolve_score_bytes(lp)
    legacy = json.loads(json.dumps(lp))
    assert set(legacy) == {"tokens", "text_offset", "top_logprobs", "token_logprobs"}
    assert legacy["top_logprobs"][0] == {"�": -0.5, "token_id:5": -1.0}
    rows = _completion_logprobs_to_chat_logprobs(lp)["content"]
    assert rows[0]["bytes"] is None
    assert rows[0]["top_logprobs"] == [
        {"token": "�", "logprob": -0.5, "bytes": None},
        {"token": "�", "logprob": -1.0, "bytes": None},
    ]
    assert rows[1]["top_logprobs"] == [
        {"token": "a", "logprob": -0.2, "bytes": [97]},
        {"token": "a", "logprob": -9999.0, "bytes": [97]},
    ]


@pytest.mark.asyncio
async def test_fragment_tokenizer_loaded_once_and_only_when_needed(stream_model):
    from tokenizers import Tokenizer, decoders, models

    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    tokenizer = Tokenizer(models.BPE(vocab={"é": 0}, merges=[]))
    tokenizer.decoder = decoders.ByteLevel()
    model._engine.get_tokenizer = MagicMock(return_value=tokenizer)
    part = event("a", 1, "length")
    part["meta_info"]["output_token_logprobs"] = [[-0.1, 9, "a"]]
    events.append(part)
    await chunks(model)
    model._engine.get_tokenizer.assert_not_called()
    scores = [
        model._build_logprobs({"output_token_logprobs": [[-0.1, 0, "�"]]})
        for _ in range(4)
    ]
    await asyncio.gather(*(model._resolve_score_bytes(lp) for lp in scores))
    model._engine.get_tokenizer.assert_called_once()
    assert all(lp.chat_rows[0]["bytes"] == [233] for lp in scores)


@pytest.mark.asyncio
async def test_incremental_coalescing_flushes_before_read_and_on_done(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    # Split inside the next character. Neither the first delta nor the
    # remaining complete lines may wait for the rest of the character.
    part = _sse(event("雪", 4), event("!", 5))
    cut = part.index("雪".encode()) + 1
    events.append(
        _sse(event("", 0), event("a", 1), event("a", 2), event("b", 3)) + part[:cut]
    )
    stream = await model.async_generate("prompt", {"stream": True})
    first = await anext(stream)
    assert first["choices"][0]["text"] == "a"
    second = await anext(stream)
    assert second["choices"][0]["text"] == "ab"
    assert second["usage"]["completion_tokens"] == 3
    events.append(part[cut:] + b"data: [DONE]\n\n" + _sse(event("ignored", 6)))
    rest = [chunk async for chunk in stream]
    assert [chunk["choices"][0]["text"] for chunk in rest] == ["雪!", ""]
    assert rest[-1]["usage"]["completion_tokens"] == 5
    assert not model._active_request_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("last", ["", "z"])
async def test_coalescing_bounds_and_preserves_terminal_usage(stream_model, last):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    limit = MAX_COALESCED_DELTAS
    n = 2 * limit + 3
    events.append(
        _sse(*(event("x", i + 1) for i in range(n)), event(last, n + 1, "length"))
        + b"data: [DONE]\n\n"
    )
    output = await chunks(model)
    visible = output[:-2]
    assert [c["choices"][0]["text"] for c in visible] == [
        "x",
        "x" * limit,
        "x" * limit,
        "xx",
    ] + ([last] if last else [])
    assert [c["usage"]["completion_tokens"] for c in visible] == [
        1,
        1 + limit,
        1 + 2 * limit,
        n,
    ] + ([n + 1] if last else [])
    assert all(c["choices"][0]["finish_reason"] is None for c in visible)
    assert output[-2]["choices"][0]["finish_reason"] == "length"
    assert output[-1]["usage"]["completion_tokens"] == n + 1
    assert output[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["logprobs", "tools", "thinking", "pd", "multi"])
async def test_sensitive_incremental_events_keep_boundaries(stream_model, mode):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    config = {"stream": True}
    if mode == "logprobs":
        config["logprobs"] = 0  # Legacy completion still requests sampled scores.
    elif mode == "thinking":
        model.reasoning_parser = SimpleNamespace(
            reasoning_end_tag="</think>", is_enable_thinking=lambda: True
        )
    elif mode == "multi":
        config["n"] = 2
    elif mode == "pd":
        model._nixl_handoff = SimpleNamespace(role="decode")
    tools = [{"type": "function"}] if mode == "tools" else None
    parts = [event(ch, i) for i, ch in enumerate("abcd", 1)]
    if mode == "logprobs":
        for i, part in enumerate(parts):
            part["meta_info"]["output_token_logprobs"] = [[-0.1, i, part["text"]]]
    events.append(_sse(*parts, event("", 4, "stop")))
    stream = await model.async_generate("prompt", config, tools=tools)
    choices = [chunk["choices"][0] async for chunk in stream]
    assert [c["text"] for c in choices] == [*"abcd", ""]
    if mode == "logprobs":
        assert [c["logprobs"]["text_offset"] for c in choices[:-1]] == [
            [0],
            [1],
            [2],
            [3],
        ]


@pytest.mark.asyncio
async def test_coalescing_flushes_before_malformed_event(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    model.abort_request = AsyncMock()
    events.append(_sse(event("a", 1), event("b", 2), event("c", 3)) + b"data: {\n\n")
    stream = await model.async_generate("prompt", {"stream": True}, request_id="bad")
    assert (await anext(stream))["choices"][0]["text"] == "a"
    assert (await anext(stream))["choices"][0]["text"] == "bc"
    with pytest.raises(json.JSONDecodeError):
        await anext(stream)
    model.abort_request.assert_awaited_once_with("bad")
    assert not model._active_request_ids


@pytest.mark.asyncio
async def test_close_during_buffered_incremental_read(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    model.abort_request = AsyncMock()
    events.append(
        _sse(event("a", 1), event("b", 2), event("c", 3), event("d", 4, "stop"))
    )
    stream = await model.async_generate("prompt", {"stream": True}, request_id="closed")
    assert (await anext(stream))["choices"][0]["text"] == "a"
    assert (await anext(stream))["choices"][0]["text"] == "bc"
    await stream.aclose()
    model.abort_request.assert_awaited_once_with("closed")
    assert not model._active_request_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.5.10", "0.5.11", "1.0.1"])
async def test_incremental_logprobs_survive_empty_and_coalesced_frames(
    stream_model, monkeypatch, version
):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    monkeypatch.setattr(core, "_get_sglang_version", lambda: Version(version))
    rows = [[-0.1, i, token] for i, token in enumerate(["hi", "A", "B", "C", "D"])]
    for text, start, end in [("hi", 0, 1), ("", 1, 2), ("", 2, 3), ("ABCD", 3, 5)]:
        item = event(text, end)
        values = rows[:end] if version == "0.5.10" else rows[start:end]
        item["meta_info"].update(
            output_token_logprobs=values, output_top_logprobs=[[row] for row in values]
        )
        events.append(item)
    events.append(event("", 5, "length"))
    stream = await model.async_generate("prompt", {"stream": True, "logprobs": 1})
    choices = [c["choices"][0] async for c in stream]
    assert [c["text"] for c in choices] == ["hi", "ABCD", ""]
    assert choices[1]["logprobs"]["tokens"] == list("ABCD")
    assert choices[1]["logprobs"]["text_offset"] == [2, 3, 4, 5]
    assert choices[1]["logprobs"]["top_logprobs"] == [{x: -0.1} for x in "ABCD"]


@pytest.mark.asyncio
async def test_missing_top_rows_do_not_shift_the_next_delta(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    a, b, c = [[-0.1, i, ch] for i, ch in enumerate("abc")]
    held = event("", 2)
    held["meta_info"].update(output_token_logprobs=[a, b], output_top_logprobs=[[a]])
    last = event("abc", 3, "length")
    last["meta_info"].update(output_token_logprobs=[c], output_top_logprobs=[[c]])
    events.extend([held, last])
    result = await model.async_generate("prompt", {"stream": True, "logprobs": 1})
    first = await anext(result)
    assert first["choices"][0]["logprobs"]["top_logprobs"] == [
        {"a": -0.1},
        None,
        {"c": -0.1},
    ]
    assert [c["choices"][0]["finish_reason"] async for c in result] == ["length"]


@pytest.mark.asyncio
async def test_incremental_muse_terminal_metadata_keeps_last_id(stream_model):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    model.model_family = SimpleNamespace(model_name="Muse-Spark-Open")
    events.extend(
        [
            dict(event("ok", 1), output_ids=[12]),
            dict(event("", 2), output_ids=[200008]),
            dict(event("", 2, "stop"), output_ids=[]),
        ]
    )
    raw = [item async for item in model._stream_generate("prompt")]
    assert [text for _, text in raw] == ["ok", ""]
    assert raw[-1][0]["_muse_output_ids"] == [200008]


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize(
    "texts,reason",
    [
        (["Hello", "Hello"], "stop"),
        ([""], "stop"),
        ([""], "length"),
        (["Hello", "Hello world"], "length"),
    ],
    ids=["unchanged-stop", "first-stop", "empty-length", "visible-terminal"],
)
async def test_terminal_usage(stream_model, chat, incremental, texts, reason):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    events.append(event("", 0))  # Nonterminal no-growth events stay skipped.
    events.extend(event(text, i + 1) for i, text in enumerate(texts[:-1]))
    last = texts[-1]
    if incremental and len(texts) > 1:
        last = last[len(texts[-2]) :]
    events.append(event(last, len(texts), reason))
    output = await chunks(model, chat)
    expected_usage = {
        "prompt_tokens": 19,
        "completion_tokens": len(texts),
        "total_tokens": 19 + len(texts),
        "prompt_tokens_details": {"cached_tokens": 7},
    }
    assert output[-1]["choices"] == []
    assert all(c["choices"][0]["finish_reason"] is None for c in output[:-2])
    assert output[-2]["choices"][0]["finish_reason"] == reason
    assert output[-1]["usage"] == expected_usage
    if not chat:
        assert output[-2]["usage"] == expected_usage
    content = [
        c["choices"][0]["delta"].get("content", "") if chat else c["choices"][0]["text"]
        for c in output[:-2]
    ]
    expected_content = [texts[0]] if texts[0] else []
    if len(texts) > 1 and texts[1] != texts[0]:
        expected_content.append(texts[1][len(texts[0]) :])
    assert content == expected_content
    assert not model._active_request_ids


@pytest.mark.asyncio
async def test_terminal_logprobs_are_sliced_once(stream_model):
    model, events = stream_model
    logprobs = [[-0.5, 1, "Hello"], [-1.2, 2, " world"]]
    for text, count, reason in [
        ("Hello", 1, None),
        ("Hello world", 2, None),
        ("Hello world", 2, "stop"),
    ]:
        item = event(text, count, reason)
        item["meta_info"].update(
            output_token_logprobs=logprobs[:count],
            output_top_logprobs=[[lp] for lp in logprobs[:count]],
        )
        events.append(item)
    raw = [item async for item in model._stream_generate("prompt")]
    assert [text for _, text in raw] == ["Hello", " world", ""]
    for (meta, _), expected in zip(raw, [logprobs[:1], logprobs[1:], []]):
        assert meta["output_token_logprobs"] == expected
        assert meta["output_top_logprobs"] == [[lp] for lp in expected]
    output = await chunks(model)
    assert [c["choices"][0]["logprobs"]["tokens"] for c in output[:-2]] == [
        ["Hello"],
        [" world"],
    ]
    assert output[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize("incremental", [False, True])
async def test_terminal_metadata_preserves_qwen_tool_buffer(stream_model, incremental):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    text = '<tool_call>\n{"name":"Read","arguments":{}}\n</tool_call>'
    events.extend(
        [
            event("<tool", 1),
            event(text[5:] if incremental else text, 2),
            event("" if incremental else text, 3, "stop"),
        ]
    )
    output = await chunks(model, tools=[{"type": "function"}])
    assert [c["choices"][0]["text"] for c in output[:-2]] == [text]
    assert output[-1]["usage"]["completion_tokens"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("incremental", [False, True])
async def test_buffered_tool_keeps_all_scores(stream_model, incremental):
    from ...utils import _completion_logprobs_to_chat_logprobs

    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    pieces = ["<tool", "_call>", "雪", "</tool_call>"]
    rows = [
        [-0.1, 1, pieces[0]],
        [-0.2, 2, pieces[1]],
        [-0.3, 3, "�"],
        [-0.4, 4, "�"],
        [-0.5, 5, pieces[3]],
    ]
    top = [[row, [-2.0, 10 + row[1], row[2]]] for row in rows]
    start = 0
    for index, end in enumerate((1, 2, 4, 5)):
        text = pieces[index] if incremental else "".join(pieces[: index + 1])
        frame = event(text, end, "stop" if end == 5 else None)
        frame["meta_info"].update(
            output_token_logprobs=rows[start:end], output_top_logprobs=top[start:end]
        )
        events.append(frame)
        if incremental:
            start = end
    result = await chunks(model, tools=[{"type": "function"}])
    assert len(result) == 3
    choice = result[0]["choices"][0]
    assert choice["text"] == "".join(pieces)
    assert choice["logprobs"]["token_logprobs"] == [row[0] for row in rows]
    chat = _completion_logprobs_to_chat_logprobs(choice["logprobs"])
    assert [[v["token"] for v in r["top_logprobs"]] for r in chat["content"]] == [
        [row[2], row[2]] for row in rows
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suffix", [b"", b"data: {", b'data: {"error":{"message":"unavailable"}}\n\n']
)
async def test_incomplete_stream_does_not_report_stop(stream_model, suffix):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    model.abort_request = AsyncMock()
    events.append(_sse(event("a", 1), event("b", 2), event("c", 3)) + suffix)
    stream = await model.async_generate("prompt", {"stream": True}, request_id="bad")
    assert (await anext(stream))["choices"][0]["text"] == "a"
    assert (await anext(stream))["choices"][0]["text"] == "bc"
    with pytest.raises(RuntimeError, match="SGLang"):
        await anext(stream)
    model.abort_request.assert_awaited_once_with("bad")
    assert not model._active_request_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["", "box", "_call>args"])
async def test_split_tool_marker_can_finish_or_be_plain_text(stream_model, tail):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": True}
    events.extend([event("<", 1), event("tool", 2), event(tail, 3, "length")])
    output = await chunks(model, tools=[{"type": "function"}])
    choices = [chunk["choices"][0] for chunk in output[:-1]]
    assert "".join(choice["text"] for choice in choices) == "<tool" + tail
    assert [c["finish_reason"] for c in choices if c["finish_reason"]] == ["length"]


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("reason", [None, "None", {"type": None}, {"type": "None"}])
async def test_nonterminal_finish_sentinels_preserve_logprobs(
    stream_model, chat, reason
):
    model, events = stream_model
    logprobs = [[-0.5, 1, "A"], [-1.2, 2, "B"]]
    first = event("", 1)
    first["meta_info"]["finish_reason"] = reason
    terminal = event("AB", 2, "length")
    for item, count in [(first, 1), (terminal, 2)]:
        item["meta_info"].update(
            output_token_logprobs=logprobs[:count],
            output_top_logprobs=[[lp] for lp in logprobs[:count]],
        )
        events.append(item)
    output = await chunks(model, chat)
    lp = output[0]["choices"][0]["logprobs"]
    tokens = [entry["token"] for entry in lp["content"]] if chat else lp["tokens"]
    assert tokens == ["A", "B"]
    assert output[-2]["choices"][0]["finish_reason"] == "length"
    assert output[-1]["usage"]["completion_tokens"] == 2
    assert [text async for _, text in model._stream_generate("prompt")] == ["AB"]


@pytest.mark.asyncio
@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("parser_type", [QwenToolParser, Glm5ToolParser])
async def test_chat_streams_string_arguments_before_end(
    stream_model, parser_type, incremental
):
    model, events = stream_model
    model._model_config = {"incremental_streaming_output": incremental}
    model.model_family = None
    model.tool_parser = parser_type()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Write",
                "parameters": {
                    "type": "object",
                    "properties": {"body": {"type": "string"}},
                },
            },
        }
    ]
    if parser_type is QwenToolParser:
        first = "<tool_call><function=Write><parameter=body>first"
        full = first + " second</parameter></function></tool_call>"
    else:
        first = "<tool_call>Write<arg_key>body</arg_key><arg_value>first"
        full = first + " second</arg_value></tool_call>"
    events.extend(
        [
            event("<tool", 1),
            event(first[5:] if incremental else first, 2),
            event(full[len(first) :] if incremental else full, 3, "stop"),
        ]
    )
    config = {"stream": True, "stream_options": {"include_usage": True}}
    model._prepare_chat_inputs = AsyncMock(
        return_value=("prompt", None, tools, {}, config)
    )
    stream = await model.async_chat([{"role": "user", "content": "prompt"}], config)

    choice = (await anext(stream))["choices"][0]
    assert choice["finish_reason"] is None
    first_delta = choice["delta"]["tool_calls"][0]
    assert first_delta["function"]["name"] == "Write"
    assert first_delta["function"]["arguments"] == '{"body": "first'
    remaining = [chunk async for chunk in stream]
    assert remaining[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert remaining[-1]["usage"]["completion_tokens"] == 3
    fragments = [first_delta["function"]["arguments"]]
    fragments.extend(
        call["function"]["arguments"]
        for chunk in remaining
        for choice in chunk["choices"]
        for call in choice["delta"].get("tool_calls", [])
    )
    assert json.loads("".join(fragments)) == {"body": "first second"}


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["Hello", ""])
async def test_diagnostics_capture_terminal_usage_without_requesting_a_usage_chunk(
    stream_model,
    text,
):
    from ..... import inference_diagnostics as diag

    model, events = stream_model
    if text:
        events.append(event(text, 1))
    events.append(event(text, 2, "stop"))
    config = {"stream": True}
    model._prepare_chat_inputs = AsyncMock(
        return_value=("prompt", None, None, {}, config)
    )
    sample = diag.ChatDiagnostics("req", {"engine": "SGLang"}, config)
    token = diag.current_chat.set(sample)
    try:
        stream = await model.async_chat([], config, request_id="req")
    finally:
        diag.current_chat.reset(token)
    chunks = [chunk async for chunk in stream]
    assert all(chunk["choices"] for chunk in chunks)
    assert sample.fields["cached_tokens"] == 7
    assert sample.fields["output_tokens"] == 2
