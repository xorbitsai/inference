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

import base64
import json
import subprocess
import sys
import venv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from .....core.exceptions import InvalidModelRequestError
from ..adapters import get_adapter_class, wemm_omni
from ..adapters.wemm_omni import WeMMOmniAdapter


def _make_adapter(*, model_format="pytorch", model_name="WeMM-Embedding-Omni-5B"):
    model = MagicMock()
    model.__getitem__.return_value = SimpleNamespace(
        config=SimpleNamespace(matryoshka_dimensions=[64, 128, 256, 512, 1024, 2560])
    )
    return WeMMOmniAdapter(
        SimpleNamespace(
            _device="cuda:1",
            _model=model,
            _model_path="/model",
            _model_spec=SimpleNamespace(model_format=model_format),
            _native_embedding_dimensions=2560,
            _kwargs={},
            model_family=SimpleNamespace(
                model_name=model_name,
                dimensions=2048 if model_name.endswith("35B-A3B") else 2560,
                is_builtin=True,
            ),
        )
    )


def _write_checkpoint_config(tmp_path, adapter, **overrides):
    family = adapter.engine.model_family
    is_moe = family.model_name.endswith("35B-A3B")
    config = {
        "embedding_dimension": family.dimensions,
        "model_type": "qwen3_5_moe" if is_moe else "qwen3_5",
    }
    if adapter.engine._model_spec.model_format == "fp8":
        if is_moe:
            config["wemm_embedding_block_fp8_reference"] = {"native_fp8_gemm": False}
        else:
            config["wemm_embedding_stage3_fp8"] = {
                "format": "e4m3fn_tensorwise_dynamic"
            }
    (tmp_path / "config.json").write_text(json.dumps(config | overrides))
    adapter.engine._model_path = str(tmp_path)


@pytest.mark.parametrize(
    ("model_format", "quantization", "matches"),
    [
        ("pytorch", "none", True),
        ("pytorch", "fp8", False),
        ("fp8", "fp8", True),
        ("ggufv2", "Q6_K", False),
    ],
)
def test_we_mm_omni_sentence_transformers_matches_only_bf16_or_fp8(
    monkeypatch, model_format, quantization, matches
):
    monkeypatch.setattr(wemm_omni, "virtual_env_allows_missing_engine", lambda: True)
    model_name = "WeMM-Embedding-Omni-5B"
    adapter_cls = get_adapter_class(model_name)
    assert adapter_cls is WeMMOmniAdapter
    result = adapter_cls.match_spec(
        model_name,
        SimpleNamespace(model_format=model_format, quantization=quantization),
    )
    assert (result is True) == matches


def test_we_mm_omni_rejects_unverified_transformers_version(monkeypatch):
    monkeypatch.setattr(wemm_omni, "virtual_env_allows_missing_engine", lambda: False)
    monkeypatch.setattr(wemm_omni, "version", lambda package: "5.12.1")
    result = WeMMOmniAdapter.match_spec(
        "WeMM-Embedding-Omni-5B",
        SimpleNamespace(model_format="pytorch", quantization="none"),
    )
    assert result == (
        False,
        "WeMM-Embedding-Omni requires transformers==5.11.0, current: 5.12.1.",
    )


@pytest.mark.parametrize("missing_sentence_transformers", [False, True])
def test_we_mm_omni_recovery_uses_selected_python_and_subpool_env(
    tmp_path, monkeypatch, missing_sentence_transformers
):
    target = tmp_path / "recovery-venv"
    venv.EnvBuilder(with_pip=False).create(target)
    python = target / "bin/python"
    child_site = Path(
        subprocess.check_output(
            [
                str(python),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
            timeout=10,
        ).strip()
    )
    child_versions = {"transformers": "5.11.0"}
    if not missing_sentence_transformers:
        child_versions["sentence_transformers"] = "5.7.0"
    host_site = tmp_path / "worker-site"
    host_site.mkdir()
    for path, packages in (
        (child_site, child_versions),
        (host_site, {"transformers": "5.5.0", "sentence_transformers": "5.7.0"}),
    ):
        for package, version in packages.items():
            metadata = path / f"{package}-{version}.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text(
                f"Name: {package.replace('_', '-')}\nVersion: {version}\n",
                encoding="utf-8",
            )
    monkeypatch.setenv("PYTHONPATH", str(host_site))
    if missing_sentence_transformers:
        with pytest.raises(
            ValueError, match=r"requires sentence-transformers==5\.7\.0"
        ):
            wemm_omni.check_wemm_omni_recovery_versions(str(python), {"PYTHONPATH": ""})
    else:
        wemm_omni.check_wemm_omni_recovery_versions(str(python), {"PYTHONPATH": ""})
        with pytest.raises(
            ValueError, match=r"requires transformers==5\.11\.0, current: 5\.5\.0"
        ):
            wemm_omni.check_wemm_omni_recovery_versions(
                str(python), {"PYTHONPATH": str(host_site)}
            )


@pytest.mark.parametrize(
    ("model_name", "model_format", "probes", "device_map"),
    [
        ("WeMM-Embedding-Omni-5B", "pytorch", 0, None),
        ("WeMM-Embedding-Omni-5B", "fp8", 1, None),
        ("WeMM-Embedding-Omni-35B-A3B", "fp8", 0, {"": "cuda:1"}),
    ],
)
def test_we_mm_omni_uses_official_checkpoint_loader(
    monkeypatch, tmp_path, model_name, model_format, probes, device_map
):
    adapter = _make_adapter(model_name=model_name, model_format=model_format)
    _write_checkpoint_config(tmp_path, adapter)
    probe = Mock()
    monkeypatch.setattr(wemm_omni, "_check_fp8_matmul", probe)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model_cls = Mock()

    assert adapter.load_model(model_cls, None, 256) is model_cls.return_value

    assert probe.call_count == probes
    if probes:
        probe.assert_called_once_with(torch.device("cuda:1"))
    model_kwargs = {"dtype": torch.bfloat16}
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    model_cls.assert_called_once_with(
        str(tmp_path),
        device="cuda:1",
        model_kwargs=model_kwargs,
        trust_remote_code=True,
    )


def test_we_mm_omni_stages_python_symlinks_until_model_stop(tmp_path):
    source = tmp_path / "snapshot"
    source.mkdir()
    hashed_python = tmp_path / "source-blob"
    hashed_python.write_text("from .embedding_output import EmbeddingOutput")
    (source / "modeling.py").symlink_to(hashed_python)
    (source / "embedding_output.py").write_text("class EmbeddingOutput: pass")
    weights = source / "model.safetensors"
    weights.write_bytes(b"weights")

    adapter = _make_adapter()
    _write_checkpoint_config(source, adapter)
    model_cls = Mock()
    adapter.load_model(model_cls, None, None)

    staged = Path(model_cls.call_args.args[0])
    assert staged.name == source.name
    assert not (staged / "modeling.py").is_symlink()
    assert (staged / "modeling.py").read_text() == hashed_python.read_text()
    assert (staged / "embedding_output.py").is_file()
    assert (staged / weights.name).is_symlink()
    assert (staged / weights.name).resolve() == weights

    adapter.stop()
    adapter.stop()
    assert not staged.exists()
    assert (source / "modeling.py").is_symlink()


def test_we_mm_omni_fp8_rejects_cpu_before_loading(tmp_path):
    adapter = _make_adapter(model_format="fp8")
    _write_checkpoint_config(tmp_path, adapter)
    adapter.engine._device = "cpu"
    model_cls = Mock()
    with pytest.raises(ValueError, match="FP8 requires a CUDA device"):
        adapter.load_model(model_cls, None, None)
    model_cls.assert_not_called()


@pytest.mark.parametrize(
    ("model_name", "model_format", "config", "message"),
    [
        (
            "WeMM-Embedding-Omni-5B",
            "pytorch",
            {"embedding_dimension": 2048},
            "requires a checkpoint with 2560 native dimensions",
        ),
        (
            "WeMM-Embedding-Omni-35B-A3B",
            "pytorch",
            {"model_type": "qwen3_5"},
            "requires checkpoint model_type 'qwen3_5_moe'",
        ),
        (
            "WeMM-Embedding-Omni-5B",
            "pytorch",
            {"wemm_embedding_stage3_fp8": {"format": "e4m3fn_tensorwise_dynamic"}},
            "requires its official BF16 checkpoint",
        ),
        (
            "WeMM-Embedding-Omni-35B-A3B",
            "fp8",
            {"wemm_embedding_stage3_fp8": {"format": "e4m3fn_tensorwise_dynamic"}},
            "requires its official FP8 checkpoint",
        ),
        (
            "WeMM-Embedding-Omni-35B-A3B",
            "fp8",
            {"wemm_embedding_block_fp8_reference": {"native_fp8_gemm": True}},
            "requires the official FP8 checkpoint with BF16 computation",
        ),
    ],
)
def test_we_mm_omni_rejects_mismatched_checkpoint_before_inference(
    monkeypatch, tmp_path, model_name, model_format, config, message
):
    adapter = _make_adapter(model_name=model_name, model_format=model_format)
    _write_checkpoint_config(tmp_path, adapter, **config)
    probe = Mock()
    monkeypatch.setattr(wemm_omni, "_check_fp8_matmul", probe)
    model_cls = Mock()

    with pytest.raises(ValueError, match=message):
        adapter.load_model(model_cls, None, None)

    probe.assert_not_called()
    model_cls.assert_not_called()


def test_we_mm_omni_fp8_rejects_bf16_checkpoint(tmp_path):
    adapter = _make_adapter()
    _write_checkpoint_config(tmp_path, adapter)
    adapter.engine._model_spec.model_format = "fp8"
    model_cls = Mock()

    with pytest.raises(ValueError, match="requires its official FP8 checkpoint"):
        adapter.load_model(model_cls, None, None)

    model_cls.assert_not_called()


def test_we_mm_omni_fp8_requires_e4m3fn_kernel(monkeypatch):
    def missing_kernel(*args, **kwargs):
        raise RuntimeError("E4M3FN kernel unavailable")

    monkeypatch.setattr(torch, "zeros", missing_kernel)
    with pytest.raises(
        ValueError, match="FP8 requires E4M3FN CUDA matrix multiplication"
    ):
        wemm_omni._check_fp8_matmul(torch.device("cuda:0"))


@pytest.mark.parametrize(
    ("default", "requested", "width"),
    [(None, None, 2560), (256, None, 256), (256, 128, 128)],
)
def test_we_mm_omni_native_dimensions_and_order(default, requested, width):
    adapter = _make_adapter()
    adapter.engine._kwargs["dimensions"] = default

    def encode(inputs, *, dimension, **kwargs):
        assert [sample["conversations"][0]["value"] for sample in inputs] == [
            "first",
            "second",
        ]
        assert "truncate_dim" not in kwargs
        assert kwargs["batch_size"] == 1
        assert kwargs["convert_to_numpy"] is True
        outputs = np.zeros((len(inputs), dimension or 2560), dtype=np.float32)
        outputs[0, 0] = 3
        outputs[1, 1] = 4
        return outputs

    adapter.engine._model.encode.side_effect = encode
    vectors, tokens, counts = adapter.encode(
        ["first", "second"], {"dimensions": requested, "truncate_dim": 4}
    )
    assert np.asarray(vectors).shape == (2, width)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1])
    assert [int(vector.argmax()) for vector in vectors] == [0, 1]
    assert tokens == -1 and counts == [-1, -1]
    with pytest.raises(InvalidModelRequestError, match="dimensions must be one of"):
        adapter.encode("unsupported", {"dimensions": 96})


def test_we_mm_omni_passes_official_multimodal_inputs():
    adapter = _make_adapter()
    fixture = {
        "image": "data:image/jpeg;base64,YQ==",
        "audio": "data:audio/wav;base64,Yg==",
        "video": "data:video/mp4;base64,Yw==",
    }
    samples = [
        {"image": fixture["image"]},
        {"text": "caption", "image": fixture["image"]},
        {"input_audio": {"data": "Yg==", "format": "wav"}},
        {"video": [fixture["image"], fixture["image"]]},
        {"video": fixture["video"], "use_audio_in_video": True},
    ]
    paths = []

    def encode(inputs, **kwargs):
        assert [x["conversations"][0]["value"] for x in inputs] == [
            "<image>",
            "caption<image>",
            "<audio>",
            "<video>",
            "<video_audio>",
        ]
        assert [x["media"][0]["type"] for x in inputs] == [
            "image",
            "image",
            "audio",
            "video",
            "video_audio",
        ]
        paths.extend(
            Path(value)
            for x in inputs
            for item in x["media"]
            for value in (item["frames"] if "frames" in item else [item["path"]])
        )
        assert [p.read_bytes() for p in paths] == [b"a", b"a", b"b", b"a", b"a", b"c"]
        return np.ones((len(inputs), 64))

    adapter.engine._model.encode.side_effect = encode
    vectors, *_ = adapter.encode(samples, {"dimensions": 64})
    assert len(vectors) == len(samples)
    assert all(not p.exists() for p in paths)


def _video_url(data: bytes) -> str:
    return "data:video/mp4;base64," + base64.b64encode(data).decode()


_CORRUPT_VIDEO = _video_url(b"x" * 400)


def _missing_module(name):
    return ModuleNotFoundError(f"No module named {name!r}", name=name)


@pytest.fixture
def fake_pyav(monkeypatch):
    class FFmpegError(Exception):
        pass

    class InvalidDataError(FFmpegError, ValueError):
        pass

    def open_(path):
        data = Path(path).read_bytes()
        if data == b"clip":
            return Mock()
        if data == b"busy":
            raise FFmpegError("Cannot allocate memory")
        if data == b"io":
            raise OSError("I/O error")
        raise InvalidDataError("Invalid data found when processing input")

    av = SimpleNamespace(
        open=Mock(side_effect=open_),
        error=SimpleNamespace(
            FFmpegError=FFmpegError, InvalidDataError=InvalidDataError
        ),
    )
    monkeypatch.setitem(sys.modules, "av", av)
    return av


@pytest.mark.parametrize(
    "missing", ["torchcodec", "torchcodec.decoders"], ids=["absent", "disabled"]
)
def test_we_mm_omni_undecodable_video_is_a_request_error(fake_pyav, missing):
    adapter = _make_adapter()
    error = _missing_module(missing)
    adapter.engine._model.encode.side_effect = error
    with pytest.raises(
        InvalidModelRequestError, match="video could not be decoded"
    ) as caught:
        adapter.encode([{"video": _CORRUPT_VIDEO}], {"dimensions": 64})

    assert caught.value.__cause__ is error
    staged = adapter.engine._model.encode.call_args.args[0][0]["media"][0]["path"]
    fake_pyav.open.assert_called_once_with(staged)
    assert not Path(staged).exists()


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("InvalidDataError", InvalidModelRequestError),
        ("MemoryError", ModuleNotFoundError),
    ],
)
def test_we_mm_omni_uses_decoder_note(fake_pyav, failure, expected):
    adapter = _make_adapter()
    error = _missing_module("torchcodec")
    error.__notes__ = [f"PyAV: {failure}: decoder failed"]
    adapter.engine._model.encode.side_effect = error
    with pytest.raises(expected):
        adapter.encode([{"video": _CORRUPT_VIDEO}], {"dimensions": 64})
    fake_pyav.open.assert_not_called()


@pytest.mark.parametrize(
    "sample",
    [
        pytest.param({"video": _video_url(b"clip")}, id="decodable-video"),
        pytest.param({"video": _video_url(b"busy")}, id="other-ffmpeg-error"),
        pytest.param({"video": _video_url(b"io")}, id="probe-io-error"),
        pytest.param("a cat", id="text-only"),
    ],
)
def test_we_mm_omni_unconfirmed_torchcodec_failure_stays_a_server_error(
    fake_pyav, sample
):
    adapter = _make_adapter()
    error = _missing_module("torchcodec")
    adapter.engine._model.encode.side_effect = error
    with pytest.raises(ModuleNotFoundError) as caught:
        adapter.encode([sample], {"dimensions": 64})
    assert caught.value is error


def test_we_mm_omni_torchcodec_failure_stays_a_server_error_without_pyav(monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    adapter = _make_adapter()
    error = _missing_module("torchcodec")
    adapter.engine._model.encode.side_effect = error
    with pytest.raises(ModuleNotFoundError) as caught:
        adapter.encode([{"video": _CORRUPT_VIDEO}], {"dimensions": 64})
    assert caught.value is error


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(_missing_module("flash_attn"), id="other-module"),
        pytest.param(_missing_module("torchcodec._core"), id="other-submodule"),
        pytest.param(
            ImportError("libcudart.so.12: cannot open shared object file"),
            id="import-error",
        ),
        pytest.param(RuntimeError("CUDA out of memory."), id="runtime-error"),
    ],
)
def test_we_mm_omni_unrelated_failures_stay_server_errors(fake_pyav, error):
    adapter = _make_adapter()
    adapter.engine._model.encode.side_effect = error
    with pytest.raises(type(error)) as caught:
        adapter.encode([{"video": _CORRUPT_VIDEO}], {"dimensions": 64})
    assert caught.value is error
    fake_pyav.open.assert_not_called()
