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

import importlib.util
import os
import shutil
import subprocess
import sys
import venv
from importlib import metadata
from pathlib import Path
from shutil import which as find_executable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ...cache_manager import CacheManager
from .. import _install, engine, moss_transcribe_diarize_vllm
from ..core import create_audio_model_instance

MODEL = "MOSS-Transcribe-Diarize"


@pytest.fixture
def compatible_runtime(monkeypatch, tmp_path):
    _install()
    monkeypatch.setattr(engine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(engine, "has_cuda_device", lambda: True)
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.0")
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.2.0" if name == "sglang-omni" else "5.19.0"
    )
    monkeypatch.setattr(moss_transcribe_diarize_vllm, "version", lambda _: "0.34.0")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(CacheManager, "cache", cache)
    return cache


@pytest.fixture
def selected_python_environment(tmp_path):
    target = tmp_path / "model-env"
    venv.EnvBuilder(with_pip=False).create(target)
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = Path(
        subprocess.check_output(
            [
                str(python),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    return str(python), site


@pytest.mark.parametrize(
    "model_engine, missing_library",
    [
        ("transformers", "transformers"),
        ("vLLM", "vllm"),
        ("SGLang-Omni", "sglang_omni"),
    ],
)
def test_missing_unmanaged_library_fails_before_cache(
    compatible_runtime, monkeypatch, model_engine, missing_library
):
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == missing_library else object(),
    )
    with pytest.raises(
        ValueError, match=f"Library '{missing_library}' is not installed"
    ):
        create_audio_model_instance(
            "moss", MODEL, model_engine=model_engine, enable_virtual_env=False
        )
    compatible_runtime.assert_not_called()


@pytest.mark.parametrize(
    "model_engine, installed_version, expected",
    [
        ("transformers", "5.5.0", "requires transformers>=5.6.0"),
        ("vLLM", "0.24.0", "requires vllm>=0.25.0"),
        ("SGLang-Omni", "0.1.0", "requires sglang-omni>=0.2.0"),
    ],
)
def test_unmanaged_version_fails_before_cache(
    compatible_runtime, monkeypatch, model_engine, installed_version, expected
):
    monkeypatch.setattr(metadata, "version", lambda _: installed_version)
    monkeypatch.setattr(
        moss_transcribe_diarize_vllm, "version", lambda _: installed_version
    )
    with pytest.raises(ValueError, match=expected):
        create_audio_model_instance(
            "moss", MODEL, model_engine=model_engine, enable_virtual_env=False
        )
    compatible_runtime.assert_not_called()


@pytest.mark.parametrize("model_engine", ["transformers", "vLLM"])
@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_missing_ffmpeg_fails_before_cache(
    compatible_runtime, monkeypatch, model_engine, enable_virtual_env
):
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    with pytest.raises(ValueError, match="requires the ffmpeg executable"):
        create_audio_model_instance(
            "moss",
            MODEL,
            model_engine=model_engine,
            enable_virtual_env=enable_virtual_env,
        )
    compatible_runtime.assert_not_called()


@pytest.mark.parametrize("model_engine", ["transformers", "vLLM"])
@pytest.mark.parametrize("model_has_ffmpeg", [False, True])
@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_ffmpeg_uses_effective_model_path(
    compatible_runtime,
    monkeypatch,
    tmp_path,
    model_engine,
    model_has_ffmpeg,
    enable_virtual_env,
):
    ffmpeg = tmp_path / "bin" / "ffmpeg"
    ffmpeg.parent.mkdir()
    ffmpeg.touch(mode=0o755)
    empty_path = str(tmp_path)
    ffmpeg_path = str(ffmpeg.parent)
    model_path = ffmpeg_path if model_has_ffmpeg else empty_path
    monkeypatch.setenv("PATH", empty_path if model_has_ffmpeg else ffmpeg_path)
    monkeypatch.setattr(shutil, "which", find_executable)
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    launch_options = {
        "model_engine": model_engine,
        "enable_virtual_env": enable_virtual_env,
        "_xinference_model_env": {"PATH": model_path},
    }

    if not model_has_ffmpeg:
        with pytest.raises(ValueError, match="requires the ffmpeg executable"):
            create_audio_model_instance("moss", MODEL, **launch_options)
        compatible_runtime.assert_not_called()
        return

    model = create_audio_model_instance("moss", MODEL, **launch_options)
    compatible_runtime.assert_called_once_with()
    assert model.model_family.model_engine == model_engine


def test_unmanaged_omni_cuda_fails_before_cache(compatible_runtime, monkeypatch):
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "12.8")
    with pytest.raises(ValueError, match="requires an NVIDIA CUDA 13 device"):
        create_audio_model_instance(
            "moss", MODEL, model_engine="SGLang-Omni", enable_virtual_env=False
        )
    compatible_runtime.assert_not_called()


def test_unmanaged_omni_accepts_cuda_13_minor_build(compatible_runtime, monkeypatch):
    monkeypatch.setattr("xoscar.virtualenv.platform.get_cuda_version", lambda: "13.1")
    create_audio_model_instance(
        "moss", MODEL, model_engine="SGLang-Omni", enable_virtual_env=False
    )
    compatible_runtime.assert_called_once_with()


@pytest.mark.parametrize(
    "model_engine, version, expected",
    [
        ("vLLM", "3 10", "3.11 through 3.14"),
        ("vLLM", "3 15", "3.11 through 3.14"),
        ("SGLang-Omni", "3 10", "3.11 or 3.12"),
        ("SGLang-Omni", "3 13", "3.11 or 3.12"),
    ],
)
def test_managed_checks_selected_interpreter_before_cache(
    compatible_runtime, monkeypatch, model_engine, version, expected
):
    target = "/model-env/bin/python"
    probe = Mock(return_value=SimpleNamespace(stdout=version))
    monkeypatch.setattr(subprocess, "run", probe)
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    with pytest.raises(ValueError, match=f"requires Python {expected}"):
        create_audio_model_instance(
            "moss",
            MODEL,
            model_engine=model_engine,
            enable_virtual_env=True,
            _xinference_model_python_executable=target,
        )
    assert probe.call_args.args[0][0] == target
    compatible_runtime.assert_not_called()


@pytest.mark.parametrize("model_engine", ["vLLM", "SGLang-Omni"])
def test_managed_uses_compatible_selected_interpreter_and_skips_host_libs(
    compatible_runtime, monkeypatch, model_engine
):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(sys, "version_info", (3, 10, 0))
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="3 12")
    )
    model = create_audio_model_instance(
        "moss",
        MODEL,
        model_engine=model_engine,
        enable_virtual_env=True,
        _xinference_model_python_executable="/model-env/bin/python",
    )
    compatible_runtime.assert_called_once_with()
    assert model.model_family.model_engine == model_engine


@pytest.mark.parametrize(
    "selected_version, worker_version, use_pythonpath, expected",
    [
        (None, "5.19.0", False, "Library 'transformers' is not installed"),
        ("5.5.0", "5.19.0", False, r"requires transformers>=5\.6\.0"),
        ("5.19.0", "5.5.0", False, None),
        ("5.19.0", "5.5.0", True, None),
    ],
)
def test_unmanaged_checks_selected_interpreter_before_cache(
    compatible_runtime,
    selected_python_environment,
    monkeypatch,
    tmp_path,
    selected_version,
    worker_version,
    use_pythonpath,
    expected,
):
    python, site = selected_python_environment
    model_env = {}
    if use_pythonpath:
        site = tmp_path / "extra-packages"
        site.mkdir()
        model_env["PYTHONPATH"] = str(site)
    (site / "torch.py").touch()
    if selected_version is not None:
        (site / "transformers.py").touch()
        dist_info = site / f"transformers-{selected_version}.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Name: transformers\nVersion: {selected_version}\n"
        )
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(metadata, "version", lambda _: worker_version)
    launch_options = {
        "model_engine": "transformers",
        "enable_virtual_env": False,
        "_xinference_model_python_executable": python,
        "_xinference_model_env": model_env,
    }

    if expected is not None:
        with pytest.raises(ValueError, match=expected):
            create_audio_model_instance("moss", MODEL, **launch_options)
        compatible_runtime.assert_not_called()
        return

    model = create_audio_model_instance("moss", MODEL, **launch_options)
    compatible_runtime.assert_called_once_with()
    assert model.model_family.model_engine == "transformers"


@pytest.mark.parametrize(
    "selected_cuda, worker_cuda, compatible",
    [(None, "13.0", False), ("12.8", "13.0", False), ("13.1", "12.8", True)],
)
def test_unmanaged_omni_checks_selected_interpreter_cuda_before_cache(
    compatible_runtime,
    selected_python_environment,
    monkeypatch,
    selected_cuda,
    worker_cuda,
    compatible,
):
    python, site = selected_python_environment
    torch = site / "torch"
    torch.mkdir()
    (torch / "__init__.py").write_text("from . import version\n")
    (torch / "version.py").write_text(f"cuda = {selected_cuda!r}\n")
    for module in ("sglang", "sglang_omni", "transformers"):
        (site / f"{module}.py").touch()
    dist_info = site / "sglang_omni-0.2.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: sglang-omni\nVersion: 0.2.0\n")
    monkeypatch.setattr(
        "xoscar.virtualenv.platform.get_cuda_version", lambda: worker_cuda
    )
    launch_options = {
        "model_engine": "SGLang-Omni",
        "enable_virtual_env": False,
        "_xinference_model_python_executable": python,
    }

    if not compatible:
        with pytest.raises(ValueError, match="requires an NVIDIA CUDA 13 device"):
            create_audio_model_instance("moss", MODEL, **launch_options)
        compatible_runtime.assert_not_called()
        return

    model = create_audio_model_instance("moss", MODEL, **launch_options)
    compatible_runtime.assert_called_once_with()
    assert model.model_family.model_engine == "SGLang-Omni"


@pytest.mark.parametrize("model_engine", ["transformers", "vLLM", "SGLang-Omni"])
@pytest.mark.parametrize("enable_virtual_env", [False, True])
def test_cache_only_skips_runtime_preflight(
    compatible_runtime, monkeypatch, model_engine, enable_virtual_env
):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    probe = Mock(side_effect=AssertionError("Cache-only must not probe an interpreter"))
    monkeypatch.setattr(subprocess, "run", probe)
    model = create_audio_model_instance(
        "moss",
        MODEL,
        model_engine=model_engine,
        enable_virtual_env=enable_virtual_env,
        _xinference_model_python_executable="/model-env/bin/python",
        _xinference_cache_only=True,
    )
    compatible_runtime.assert_called_once_with()
    probe.assert_not_called()
    assert model.model_family.model_engine == model_engine
