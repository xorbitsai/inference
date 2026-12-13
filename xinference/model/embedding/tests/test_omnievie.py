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
import base64
import shutil
import subprocess
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import cloudpickle
import pytest
import torch
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from .. import omnievie
from ..embed_family import match_embedding
from ..sentence_transformers.adapters import omnievie as st
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..transformers import omnievie as native
from ..transformers.omnievie import OmniEVIEEmbeddingModel


def _matrix(rows, dim):
    return torch.eye(rows, dim).roll(1, dims=-1)


@pytest.fixture
def image():
    buffer = BytesIO()
    Image.new("RGB", (8, 6), "red").save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def st_model(monkeypatch, tmp_path):
    model = SentenceTransformerEmbeddingModel(
        "st", str(tmp_path), match_embedding(omnievie.MODEL_NAME), device="cpu"
    )
    (tmp_path / "modules.json").touch()
    monkeypatch.setattr(st, "_runtime_error", lambda: None)
    constructor = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(
            MultiVectorEncoder=constructor,
            SentenceTransformer=Mock(),
            __version__="6.3.0",
        ),
    )
    model.load()
    constructor.assert_called_once_with(
        str(tmp_path), device="cpu", model_kwargs={"dtype": torch.bfloat16}
    )

    def encode(batch, *, batch_size, truncate_dim, **kwargs):
        assert len(batch) == batch_size == 1
        sample = batch[0]
        return [_matrix(len(sample.get("text", "abc")), truncate_dim)]

    model._model.encode_query.side_effect = encode
    model._model.encode_document.side_effect = encode
    return model


@pytest.fixture
def native_model(monkeypatch, tmp_path):
    model = OmniEVIEEmbeddingModel(
        "native", str(tmp_path), match_embedding(omnievie.MODEL_NAME)
    )
    # xoscar serializes the model between construction and load.
    cloudpickle.dumps(model)
    encoder = MagicMock()
    gate = Mock()
    # Only the vendored implementation is available to the worker.
    monkeypatch.setitem(sys.modules, "omnievie", None)
    versions = {
        "torch": "2.6.0",
        "transformers": "5.13.1",
        "flash-attn": "2.7.0",
        "scikit-learn": "1.5.0",
    }
    monkeypatch.setattr(native, "version", versions.__getitem__)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(native, "select_device", lambda _: "cuda")
    monkeypatch.setitem(
        sys.modules,
        "xinference.thirdparty.omnievie",
        SimpleNamespace(
            OmniEVIE=encoder,
            QueryGate=gate,
            media=SimpleNamespace(
                protocol_settings=lambda _: {"frames": None, "token_cap": 3600}
            ),
        ),
    )
    model.load()
    encoder.from_pretrained.assert_called_once_with(
        str(tmp_path), device="cuda", head_dim=64
    )
    gate.from_pretrained.assert_called_once_with(str(tmp_path))
    m = model._model
    m.backbone.set_head_dim.side_effect = lambda d: setattr(m, "width", d)
    m.encode_texts.side_effect = lambda texts: [
        _matrix(len(text), m.width) for text in texts
    ]
    m.encode_text.return_value = _matrix(2, 64)
    m.encode_image.return_value = _matrix(3, 64)
    m.encode_clip.return_value = _matrix(4, 64)
    m.encode_document.return_value = ("video", _matrix(5, 64))
    m.image_tokens.side_effect = lambda images: [(_matrix(6, m.width), [1, 4, 6])]
    m.encode_query.side_effect = lambda **kwargs: SimpleNamespace(
        vectors=_matrix(2, m.width),
        vision_mask=[False, True],
        aug_mask=[False, False],
        has_text="text" in kwargs,
    )
    model._gate.weights.return_value = torch.tensor([0.75, 1.25])
    return model


def test_vendored_three_stage_index(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "omnievie", None)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_5", None)
    from ....thirdparty.omnievie import ThreeStageIndex

    index = ThreeStageIndex()
    query = _matrix(2, 64)
    index.add("first", query[:1], "text")
    index.add("second", query[1:], "text")
    path = tmp_path / "index.pt"
    index.save(path)
    restored = ThreeStageIndex.load(path)
    hits = restored.search(query, weights=torch.tensor([0.25, 1.75]))
    assert [doc_id for doc_id, _ in hits] == ["second", "first"]


@pytest.mark.parametrize("dim", omnievie.DIMENSIONS)
@pytest.mark.parametrize("engine", ["st_model", "native_model"])
def test_full_unpadded(request, engine, dim):
    model = request.getfixturevalue(engine)
    texts = ["短", "longer", "混合"]
    result = model._create_embedding(texts, mode="full", dimensions=dim, batch_size=8)
    assert result["usage"]["total_tokens"] == sum(map(len, texts))
    for i, item in enumerate(result["data"]):
        assert item["index"] == i
        assert item["embedding"] == _matrix(len(texts[i]), dim).tolist()
        assert "weights" not in item
        assert (
            model._create_embedding(texts[i], mode="full", truncate_dim=dim)["data"][0][
                "embedding"
            ]
            == item["embedding"]
        )


def test_st_multimodal(st_model, image, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "transformers.video_utils", SimpleNamespace(read_video_pyav=Mock())
    )
    result = st_model._create_embedding(
        ["你好", {"image": image}, {"video": [image, image]}]
    )
    assert [len(row["embedding"]) for row in result["data"]] == [2, 3, 3]
    calls = st_model._model.encode_document.call_args_list
    assert calls[1].args[0][0]["image"].getpixel((0, 0)) == (255, 0, 0)
    video = calls[2].args[0][0]["video"]
    assert video["array"].shape == (2, 6, 8, 3)
    assert video["video_metadata"]["frames_indices"] == [0, 1]
    st_model._create_embedding("query", input_type="query", target_modality="video")
    assert st_model._model.encode_query.call_args.kwargs["prompt_name"] == "query_video"
    st_model._create_embedding(
        {
            "content": [
                {"type": "image_url", "image_url": {"url": image}},
                {"text": "a"},
            ]
        },
        input_type="query",
        prompt="Find",
    )
    call = st_model._model.encode_query.call_args
    assert call.args[0][0]["text"] == "a"
    assert call.kwargs["prompt"] == "Find"


@pytest.fixture
def mock_video_tools(monkeypatch):
    # These tests stub encode_document, so no external decoder is invoked.
    tools = {"ffmpeg": "/usr/bin/ffmpeg", "ffprobe": "/usr/bin/ffprobe"}
    monkeypatch.setattr(native, "shutil", SimpleNamespace(which=tools.get))


@pytest.mark.usefixtures("mock_video_tools")
def test_native_compression_and_gate(native_model, image):
    result = native_model._create_embedding(
        [
            "a",
            {"image": image},
            {"video": [image, image]},
            {"video": "data:video/mp4;base64,YWJj"},
        ]
    )
    assert [row["embedding"] for row in result["data"]] == [
        _matrix(i, 64).tolist() for i in range(2, 6)
    ]
    assert result["usage"]["total_tokens"] == -1
    assert not native_model._model.encode_document.call_args.args[0].exists()
    native_model._gate.weights.assert_not_called()
    result = native_model._create_embedding(
        {"text": "a", "image": image},
        input_type="query",
        target_modality="video",
        max_chars=None,
    )
    assert result["data"][0]["weights"] == [0.75, 1.25]
    assert result["data"][0]["embedding"] == _matrix(2, 64).tolist()
    assert native_model._model.encode_query.call_args.kwargs["target"] == "video"
    assert native_model._model.encode_query.call_args.kwargs["max_chars"] is None
    assert native_model._gate.weights.call_args.args[1:] == (
        [False, True],
        [False, False],
        True,
    )
    result = native_model._create_embedding({"image": image}, mode="full")
    assert result["data"][0]["embedding"] == _matrix(6, 2048).tolist()
    native_model._model.encode_text.return_value = torch.ones(129, 64)
    with pytest.raises(RuntimeError, match="128-vector"):
        native_model._create_embedding("bad")


async def test_mixed_requests_keep_modes_and_errors_separate(native_model):
    model = native_model
    model._tokenizer.side_effect = lambda text, max_length, **kw: SimpleNamespace(
        input_ids=text[:max_length]
    )
    model._tokenizer.decode.side_effect = lambda ids, **kw: ids
    try:
        results = await asyncio.gather(
            model.create_embedding("a", input_type="query"),
            model.create_embedding(["bb", "c"], mode="full", dimensions=128),
            model.create_embedding(
                {"messages": [{"content": [{"text": "abc"}]}]},
                mode="full",
                dimensions=256,
                truncate_prompt_tokens=2,
            ),
            model.create_embedding({"video": []}),
            model.create_embedding("a", dimensions=256),
            return_exceptions=True,
        )
        assert results[0]["data"][0]["weights"] == [0.75, 1.25]
        assert [row["index"] for row in results[1]["data"]] == [0, 1]
        assert results[1]["data"][1]["embedding"] == _matrix(1, 128).tolist()
        assert results[2]["data"][0]["embedding"] == _matrix(2, 256).tolist()
        assert all(isinstance(r, InvalidModelRequestError) for r in results[3:])
    finally:
        if model._process_batch_task is not None:
            model._process_batch_task.cancel()
            await asyncio.gather(model._process_batch_task, return_exceptions=True)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {},
        "  ",
        {"audio": "a"},
        {"text": "a", "image": "b"},
        {"video": []},
        {"messages": [{"role": "system", "content": "hi"}]},
        {"content": "a", "video": "b"},
        {"content": [{"image_url": "a", "video_url": "b"}]},
        {"image": "data:image/png;base64,YWJj"},
        {"content": [{"type": "image", "text": "a"}]},
    ],
)
def test_invalid_samples(st_model, bad):
    with pytest.raises(InvalidModelRequestError):
        st_model._create_embedding(bad)
    st_model._model.encode_document.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "compressed"},
        {"mode": "invalid"},
        {"input_type": "invalid"},
        {"dimensions": 0},
        {"dimensions": 65},
        {"truncate_dim": True},
        {"truncate_dim": 128, "dimensions": 64},
        {"target_modality": "audio"},
        {"return_sparse": True},
        {"batch_size": 0},
        {"protocol": "mmeb"},
    ],
)
def test_invalid_options(st_model, kwargs):
    with pytest.raises(InvalidModelRequestError):
        st_model._create_embedding("hi", **kwargs)


@pytest.mark.parametrize(
    "vectors",
    [
        torch.zeros(1, 64),
        torch.full((1, 64), float("nan")),
        torch.ones(64),
        torch.empty(0, 64),
    ],
)
def test_invalid_output(vectors):
    with pytest.raises(RuntimeError):
        omnievie.check_vectors(vectors, 64)


def test_video_without_frame_count(monkeypatch):
    container = MagicMock()
    container.__enter__.return_value.decode.return_value = iter(range(41))
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda _: container))
    metadata = SimpleNamespace(total_num_frames=0, fps=4)
    indices = st._sample_indices(b"clip", metadata)
    assert (len(indices), indices[0], indices[-1]) == (16, 0, 40)
    assert metadata.total_num_frames == 41 and metadata.duration == 10.25
    container.__exit__.assert_called_once()


@pytest.mark.usefixtures("mock_video_tools")
def test_native_missing_duration(native_model):
    native_model._model.encode_document.side_effect = KeyError("duration")
    with pytest.raises(InvalidModelRequestError, match="duration"):
        native_model._create_embedding({"video": "data:video/mp4;base64,YWJj"})


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="Native video decoding requires FFmpeg",
)
def test_native_short_video_end_seek(tmp_path):
    from ....thirdparty.omnievie import media

    encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"])
    if b" libx264 " not in encoders:
        pytest.skip("FFmpeg was built without libx264")
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=10",
            "-t",
            "1",
            "-c:v",
            "libx264",
            str(clip),
        ],
        check=True,
    )
    # The last frame is at 0.9 s, before the final sample at 0.953125 s.
    (frames,) = media.iter_segments(clip)
    assert len(frames) == 16
    assert frames[-1].getpixel((0, 0))[2] > 240


def test_native_video_end_seek_uses_last_presentation_time(monkeypatch):
    from ....thirdparty.omnievie import media

    # Packets may be out of presentation order, with a nonzero container start.
    tail = (
        b'{"packets":[{"pts_time":"3.9009"},{"pts_time":"3.8"}],'
        b'"format":{"start_time":"3"}}'
    )
    buffer = BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, "JPEG")
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, stdout=data, stderr=b"")
            for data in (b"", tail, buffer.getvalue())
        ]
    )
    monkeypatch.setattr(subprocess, "run", run)
    media.extract_frame("clip.mp4", 0.953)
    retry = run.call_args.args[0]
    assert retry[retry.index("-ss") + 1] == "0.900"


@pytest.mark.parametrize("status", [0, 1])
def test_native_video_decode_errors_do_not_retry(monkeypatch, status):
    from ....thirdparty.omnievie import media

    run = Mock(return_value=subprocess.CompletedProcess([], status, b"", b"bad input"))
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="bad input"):
        media.extract_frame("clip.mp4", 0.953)
    run.assert_called_once()


def test_native_video_query_bounds_decoding(monkeypatch):
    from ....thirdparty.omnievie import media

    duration = 3600.0
    monkeypatch.setattr(media, "probe_duration", lambda _: duration)
    monkeypatch.setattr(media, "keyframe_times", lambda _: [0.0])
    extract = Mock(return_value=Image.new("RGB", (32, 32)))
    monkeypatch.setattr(media, "extract_frame", extract)
    config = omnievie.options({}, {"input_type": "query"}, native=True)
    frames = native._encode_video(None, b"clip", config, "deploy")
    times = [call.args[1] for call in extract.call_args_list]
    assert len(times) == len(frames) == 16
    assert all(i <= t * 16 / duration < i + 1 for i, t in enumerate(times))
    assert not extract.call_args.args[0].exists()
