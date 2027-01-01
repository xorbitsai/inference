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

import pytest

from ..llm_family import match_llm, match_model_size


@pytest.mark.parametrize(
    "model_size, spec_size",
    [(0.5, "0_5"), (1.5, "1_5"), (7.0, 7), (7.0, "7"), (0.5, "0.5")],
)
def test_match_model_size_accepts_float(model_size, spec_size):
    assert match_model_size(model_size, spec_size)


def test_match_model_size_float_mismatch():
    assert not match_model_size(1.5, "0_5")
    assert not match_model_size(7.5, 7)


@pytest.mark.parametrize("model_size", [0.5, "0_5", "0.5"])
def test_match_llm_float_model_size(model_size):
    # A JSON body such as {"model_size_in_billions": 0.5} reaches the
    # supervisor as a float, unlike the Python client which converts it.
    family = match_llm(
        "qwen2.5-instruct", model_format="pytorch", model_size_in_billions=model_size
    )
    assert family is not None
    assert family.model_specs[0].model_size_in_billions == "0_5"
