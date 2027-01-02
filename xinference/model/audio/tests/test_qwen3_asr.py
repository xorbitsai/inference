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

import asyncio
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from ..qwen3_asr import Qwen3ASRModel


class _FakeQwenASR:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, language, **kwargs):
        payloads = [Path(path).read_bytes().decode() for path in audio]
        self.calls.append(
            {"payloads": payloads, "language": list(language), "kwargs": kwargs}
        )
        return [
            SimpleNamespace(text=payload, language=lang or "Detected")
            for payload, lang in zip(payloads, language)
        ]


def _new_model(batch_size=8, batch_interval=0.01, **kwargs):
    model_spec = SimpleNamespace(
        model_name="Qwen3-ASR-0.6B",
        model_ability=["audio2text"],
        default_transcription_config={},
    )
    model = Qwen3ASRModel(
        "qwen3-asr",
        "/unused",
        model_spec,
        batch_size=batch_size,
        batch_interval=batch_interval,
        **kwargs,
    )
    model._model = _FakeQwenASR()
    return model


def test_qwen3_asr_uses_audio_batch_interval_default():
    model_spec = SimpleNamespace(
        model_name="Qwen3-ASR-0.6B",
        model_ability=["audio2text"],
        default_transcription_config={},
    )

    model = Qwen3ASRModel("default", "/unused", model_spec)
    overridden = Qwen3ASRModel("overridden", "/unused", model_spec, batch_interval=0.02)

    assert model.batch_interval == pytest.approx(0.1)
    assert overridden.batch_interval == pytest.approx(0.02)


async def _shutdown_batch_processor(model):
    task = model._process_batch_task
    if task is not None:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_qwen3_asr_batches_requests_and_preserves_order():
    model = _new_model()
    try:
        results = await asyncio.gather(
            model.transcriptions(b"first", language="Chinese"),
            model.transcriptions(
                b"second", language="English", response_format="verbose_json"
            ),
            model.transcriptions(b"third"),
        )

        assert results == [
            {"text": "first"},
            {"task": "transcribe", "language": "English", "text": "second"},
            {"text": "third"},
        ]
        assert model._model.calls == [
            {
                "payloads": ["first", "second", "third"],
                "language": ["Chinese", "English", None],
                "kwargs": {},
            }
        ]
    finally:
        await _shutdown_batch_processor(model)


@pytest.mark.asyncio
async def test_qwen3_asr_respects_batch_size():
    model = _new_model(batch_size=2)
    try:
        results = await asyncio.gather(
            model.transcriptions(b"first"),
            model.transcriptions(b"second"),
            model.transcriptions(b"third"),
        )

        assert results == [
            {"text": "first"},
            {"text": "second"},
            {"text": "third"},
        ]
        assert [call["payloads"] for call in model._model.calls] == [
            ["first", "second"],
            ["third"],
        ]
    finally:
        await _shutdown_batch_processor(model)


@pytest.mark.asyncio
async def test_qwen3_asr_groups_model_kwargs_and_survives_cancellation():
    model = _new_model()
    try:
        cancelled = asyncio.create_task(
            model.transcriptions(b"cancelled", language="Chinese", beam_size=1)
        )
        kept = asyncio.create_task(
            model.transcriptions(b"kept", language="English", beam_size=1)
        )
        other_group = asyncio.create_task(
            model.transcriptions(b"other", language="Japanese", beam_size=2)
        )
        await asyncio.sleep(0)
        cancelled.cancel()

        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert await kept == {"text": "kept"}
        assert await other_group == {"text": "other"}

        # A cancelled waiter must not stop the long-lived batch processor.
        assert await model.transcriptions(b"after") == {"text": "after"}

        assert model._model.calls[:2] == [
            {
                "payloads": ["kept"],
                "language": ["English"],
                "kwargs": {"beam_size": 1},
            },
            {
                "payloads": ["other"],
                "language": ["Japanese"],
                "kwargs": {"beam_size": 2},
            },
        ]
        assert model._model.calls[2]["payloads"] == ["after"]
    finally:
        await _shutdown_batch_processor(model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language, expected",
    [
        ("zh", "Chinese"),
        ("en", "English"),
        ("yue", "Cantonese"),
        ("auto", None),
        ("", None),
        ("   ", None),
    ],
)
async def test_qwen3_asr_accepts_openai_language_codes(language, expected):
    # qwen_asr normalizes the language to "Xxxx" and accepts only the names in
    # its SUPPORTED_LANGUAGES list, so an ISO-639-1 code alone is rejected.
    supported = {"Chinese", "English", "Cantonese"}

    class StrictQwenASR(_FakeQwenASR):
        def transcribe(self, audio, language, **kwargs):
            for lang in language:
                if lang is not None:
                    name = lang.strip()[:1].upper() + lang.strip()[1:].lower()
                    if name not in supported:
                        raise ValueError(f"Unsupported language: {name}")
            return super().transcribe(audio, language, **kwargs)

    model = _new_model()
    model._model = StrictQwenASR()
    try:
        result = await model.transcriptions(b"audio", language=language)
    finally:
        await _shutdown_batch_processor(model)

    assert result == {"text": "audio"}
    assert model._model.calls[0]["language"] == [expected]


@pytest.mark.asyncio
async def test_qwen3_asr_rejects_unknown_language_as_invalid_input():
    from ....core.exceptions import InvalidAudioInputError

    model = _new_model()
    try:
        with pytest.raises(InvalidAudioInputError):
            await model.transcriptions(b"audio", language="xx")
    finally:
        await _shutdown_batch_processor(model)
    assert model._model.calls == []


class _DecodeFailingQwenASR(_FakeQwenASR):
    """Like qwen_asr, decode every upload of a batch before inference."""

    def transcribe(self, audio, language, **kwargs):
        for path in audio:
            if Path(path).read_bytes() == b"corrupt":
                raise RuntimeError("Error opening audio file")
        return super().transcribe(audio, language, **kwargs)


@pytest.mark.asyncio
async def test_qwen3_asr_bad_upload_does_not_fail_batched_requests():
    model = _new_model()
    model._model = _DecodeFailingQwenASR()
    try:
        results = await asyncio.gather(
            model.transcriptions(b"first"),
            model.transcriptions(b"corrupt"),
            model.transcriptions(b"third", response_format="verbose_json"),
            return_exceptions=True,
        )
    finally:
        await _shutdown_batch_processor(model)

    assert results[0] == {"text": "first"}
    assert isinstance(results[1], RuntimeError)
    assert "Error opening audio file" in str(results[1])
    assert results[2] == {
        "task": "transcribe",
        "language": "Detected",
        "text": "third",
    }


@pytest.mark.asyncio
async def test_qwen3_asr_failed_group_does_not_fail_other_groups():
    model = _new_model()
    model._model = _DecodeFailingQwenASR()
    try:
        results = await asyncio.gather(
            model.transcriptions(b"corrupt", beam_size=1),
            model.transcriptions(b"other", beam_size=2),
            return_exceptions=True,
        )
    finally:
        await _shutdown_batch_processor(model)

    assert isinstance(results[0], RuntimeError)
    assert results[1] == {"text": "other"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,match",
    [
        ({"response_format": "srt"}, "Unsupported response format"),
        ({"response_format": "text"}, "Unsupported response format"),
        (
            {"response_format": "verbose_json", "timestamp_granularities": ["word"]},
            "timestamp_granularities",
        ),
    ],
    ids=["srt", "text", "word-timestamps"],
)
async def test_qwen3_asr_rejects_unsupported_options_as_invalid_request(options, match):
    from ....core.exceptions import InvalidModelRequestError

    model = _new_model()
    try:
        with pytest.raises(InvalidModelRequestError, match=match):
            await model.transcriptions(b"audio", **options)
        assert model._model.calls == []
    finally:
        await _shutdown_batch_processor(model)


@pytest.mark.asyncio
async def test_qwen3_asr_does_not_retry_cuda_oom():
    from unittest.mock import Mock

    from torch.cuda import OutOfMemoryError

    model = _new_model()
    model._model.transcribe = Mock(side_effect=OutOfMemoryError("out of memory"))
    try:
        results = await asyncio.gather(
            *(model.transcriptions(b"audio") for _ in range(8)),
            return_exceptions=True,
        )
    finally:
        await _shutdown_batch_processor(model)

    model._model.transcribe.assert_called_once()
    assert len(model._model.transcribe.call_args.kwargs["audio"]) == 8
    assert all(isinstance(error, OutOfMemoryError) for error in results)


@pytest.mark.asyncio
async def test_qwen3_asr_separates_equal_options_of_different_types():
    model = _new_model(batch_size=8)
    try:
        results = await asyncio.gather(
            model.transcriptions(b"a", beam_size=1),
            model.transcriptions(b"b", beam_size=True),
            model.transcriptions(b"c", max_new_tokens=1),
            model.transcriptions(b"d", max_new_tokens=1.0),
            model.transcriptions(b"e", beam_size=1),
            model.transcriptions(b"f", stop=[1, 2]),
            model.transcriptions(b"g", stop=(1, 2)),
        )
    finally:
        await _shutdown_batch_processor(model)

    assert [r["text"] for r in results] == ["a", "b", "c", "d", "e", "f", "g"]
    assert [call["payloads"] for call in model._model.calls] == [
        ["a", "e"],
        ["b"],
        ["c"],
        ["d"],
        ["f"],
        ["g"],
    ]
    assert [
        (type(call["kwargs"]["beam_size"]), call["kwargs"]["beam_size"])
        for call in model._model.calls[:2]
    ] == [(int, 1), (bool, True)]
    assert [
        (type(call["kwargs"]["max_new_tokens"]), call["kwargs"]["max_new_tokens"])
        for call in model._model.calls[2:4]
    ] == [(int, 1), (float, 1.0)]
    assert [
        (type(call["kwargs"]["stop"]), call["kwargs"]["stop"])
        for call in model._model.calls[4:]
    ] == [(list, [1, 2]), (tuple, (1, 2))]


@pytest.mark.asyncio
async def test_qwen3_asr_isolates_unhashable_kwargs_from_healthy_peers():
    model = _new_model(batch_size=4)
    try:
        results = await asyncio.gather(
            model.transcriptions(b"good"),
            model.transcriptions(b"bad", extra=bytearray(b"x")),
            return_exceptions=True,
        )
        after = await model.transcriptions(b"after")
    finally:
        await _shutdown_batch_processor(model)

    assert results[0] == {"text": "good"}
    assert isinstance(results[1], TypeError)
    assert after == {"text": "after"}


@pytest.mark.asyncio
async def test_qwen3_asr_isolates_malformed_bindings_and_keeps_first_kwargs():
    from ...batch import BatchRequestError

    class _TaggedInt(int):
        def __new__(cls, value, tag):
            obj = super().__new__(cls, value)
            obj.tag = tag
            return obj

    model = _new_model(batch_size=8)
    first_val = _TaggedInt(2, "first")
    second_val = _TaggedInt(2, "second")

    batch_fn = model._func.batch_func
    results = await batch_fn(
        args_list=[
            (b"good1", "English", "json", {"beam_size": first_val}),
            (b"kw_bad", "English", "json", {}),
            (b"arity_bad",),
            (b"unhashable", "English", "json", {"extra": bytearray(b"x")}),
            (b"good2", "Chinese", "json", {"beam_size": second_val}),
        ],
        kwargs_list=[
            {},
            {"unexpected": True},
            {},
            {},
            {},
        ],
    )

    assert results[0] == {"text": "good1"}
    assert isinstance(results[1], BatchRequestError)
    assert isinstance(results[1].error, TypeError)
    assert isinstance(results[2], BatchRequestError)
    assert isinstance(results[2].error, ValueError)
    assert isinstance(results[3], BatchRequestError)
    assert isinstance(results[3].error, TypeError)
    assert results[4] == {"text": "good2"}

    assert len(model._model.calls) == 1
    assert model._model.calls[0]["payloads"] == ["good1", "good2"]
    assert model._model.calls[0]["kwargs"]["beam_size"] is first_val
    assert model._model.calls[0]["kwargs"]["beam_size"].tag == "first"
