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

from types import SimpleNamespace

import pytest

from ..kokoro_zh import KokoroZHModel


class _Called(Exception):
    pass


def _speak(model_path, voice):
    model = KokoroZHModel("kokoro-zh", str(model_path), SimpleNamespace())
    calls = []

    def pipeline(**kwargs):
        calls.append(kwargs)
        raise _Called  # stop before audio encoding

    model._model = pipeline
    with pytest.raises(_Called):
        model.speech("你好", voice=voice)
    return calls[0]["voice"]


@pytest.mark.parametrize(("voice", "filename"), [("zf_001", "zf_001"), ("", "zf_001")])
def test_kokoro_zh_uses_bundled_voice(tmp_path, voice, filename):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    voice_path = voices_dir / f"{filename}.pt"
    voice_path.write_bytes(b"voice")

    assert _speak(tmp_path, voice) == str(voice_path)


def test_kokoro_zh_keeps_explicit_and_missing_voices(tmp_path):
    assert _speak(tmp_path, "/custom/voice.pt") == "/custom/voice.pt"
    assert _speak(tmp_path, "zf_missing") == "zf_missing"
