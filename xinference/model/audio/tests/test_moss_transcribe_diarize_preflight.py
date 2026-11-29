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
import shutil
import subprocess
import sys
from importlib import metadata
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
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.2.0" if name == "sglang-omni" else "5.19.0"
    )
    monkeypatch.setattr(moss_transcribe_diarize_vllm, "version", lambda _: "0.34.0")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(CacheManager, "cache", cache)
    return cache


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
def test_unmanaged_ffmpeg_fails_before_cache(
    compatible_runtime, monkeypatch, model_engine
):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="requires the ffmpeg executable"):
        create_audio_model_instance(
            "moss", MODEL, model_engine=model_engine, enable_virtual_env=False
        )
    compatible_runtime.assert_not_called()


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


def test_explicit_unmanaged_interpreter_does_not_check_worker_libraries(
    compatible_runtime, monkeypatch
):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    model = create_audio_model_instance(
        "moss",
        MODEL,
        model_engine="vLLM",
        enable_virtual_env=False,
        _xinference_model_python_executable="/model-env/bin/python",
    )
    compatible_runtime.assert_called_once_with()
    assert model.model_family.model_engine == "vLLM"


@pytest.mark.parametrize("model_engine", ["transformers", "vLLM", "SGLang-Omni"])
def test_cache_only_skips_runtime_preflight(
    compatible_runtime, monkeypatch, model_engine
):
    monkeypatch.setattr(engine, "has_cuda_device", lambda: False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    probe = Mock(side_effect=AssertionError("Cache-only must not probe an interpreter"))
    monkeypatch.setattr(subprocess, "run", probe)
    model = create_audio_model_instance(
        "moss",
        MODEL,
        model_engine=model_engine,
        enable_virtual_env=True,
        _xinference_model_python_executable="/model-env/bin/python",
        _xinference_cache_only=True,
    )
    compatible_runtime.assert_called_once_with()
    probe.assert_not_called()
    assert model.model_family.model_engine == model_engine
