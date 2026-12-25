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

from ..llm_family import match_llm


@pytest.mark.parametrize(
    "model_name, model_format",
    [
        ("qwen1.5-chat", "GGUFv2"),
        ("qwen1.5-chat", "PyTorch"),
        ("llama-2-chat", "GPTQ"),
    ],
)
def test_match_llm_model_format_is_case_insensitive(model_name, model_format):
    family = match_llm(model_name, model_format=model_format)
    assert family is not None
    assert family.model_specs[0].model_format == model_format.lower()
