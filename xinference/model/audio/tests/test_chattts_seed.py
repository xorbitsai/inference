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

import sys
from types import SimpleNamespace

import pytest

from ....core.exceptions import InvalidModelRequestError


@pytest.mark.parametrize(
    "seed",
    ["not_a_number", -2, 99999999999999],
)
def test_invalid_seed_raises_invalid_model_request_error(monkeypatch, tmp_path, seed):
    """Invalid seeds should raise InvalidModelRequestError, not raw ValueError."""
    from ..chattts import ChatTTSModel

    # Mock ChatTTS so the import inside speech() succeeds; it is never used
    # because the seed validation raises first.
    fake_chattts = SimpleNamespace(ChatTTS=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "ChatTTS", fake_chattts)

    spec = SimpleNamespace(model_ability=["text2audio"])
    model = ChatTTSModel("chattts", str(tmp_path), spec, device="cpu")

    with pytest.raises(InvalidModelRequestError, match="Seed"):
        model.speech("Hello", voice="default", seed=seed)
