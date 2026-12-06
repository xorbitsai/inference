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

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ..audio.core import create_audio_model_instance
from ..audio.fireredasr2 import FireRedASR2Model
from ..cache_manager import CacheManager


@pytest.mark.parametrize("model_python", [None, "/selected/bin/python"])
def test_fireredasr2_llm_rejects_python310_before_caching(monkeypatch, model_python):
    monkeypatch.setattr(sys, "version_info", (3, 12, 0) if model_python else (3, 10, 0))
    probe = Mock(return_value=SimpleNamespace(stdout="3 10\n"))
    monkeypatch.setattr(subprocess, "run", probe)
    cache = Mock()
    monkeypatch.setattr(CacheManager, "cache", cache)

    with pytest.raises(ValueError, match=r"FireRedASR2-LLM requires Python 3\.11"):
        create_audio_model_instance(
            "firered-llm",
            "FireRedASR2-LLM",
            download_hub="modelscope",
            _xinference_model_python_executable=model_python,
        )

    cache.assert_not_called()
    if model_python is not None:
        assert probe.call_args.args[0][0] == model_python
    else:
        probe.assert_not_called()


def test_fireredasr2_llm_accepts_selected_python311(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "version_info", (3, 10, 0))
    probe = Mock(return_value=SimpleNamespace(stdout="3 11\n"))
    monkeypatch.setattr(subprocess, "run", probe)
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance(
        "firered-llm",
        "FireRedASR2-LLM",
        download_hub="modelscope",
        _xinference_model_python_executable="/selected/bin/python",
    )

    assert isinstance(model, FireRedASR2Model)
    assert probe.call_args.args[0][0] == "/selected/bin/python"
    cache.assert_called_once_with()


@pytest.mark.parametrize(
    "model_name, cache_only", [("FireRedASR2-AED", False), ("FireRedASR2-LLM", True)]
)
def test_fireredasr2_python310_cache_exemptions(
    monkeypatch, tmp_path, model_name, cache_only
):
    monkeypatch.setattr(sys, "version_info", (3, 10, 0))
    probe = Mock(return_value=SimpleNamespace(stdout="3 10\n"))
    monkeypatch.setattr(subprocess, "run", probe)
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(CacheManager, "cache", cache)

    model = create_audio_model_instance(
        model_name,
        model_name,
        download_hub="modelscope",
        _xinference_cache_only=cache_only,
        _xinference_model_python_executable="/selected/bin/python",
    )

    assert isinstance(model, FireRedASR2Model)
    probe.assert_not_called()
    cache.assert_called_once_with()
