# Copyright 2022-2026 XProbe Inc.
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
from xinference.utils import make_hashable


def test_make_hashable_converts_nested_containers():
    value = {"model": ["qwen", {"quant": "int8"}], "tags": {"a", "b"}}

    result = make_hashable(value)

    # The converted value must be usable as a dict key / set member.
    assert hash(result) == hash(make_hashable(value))
    assert result[0][0] == "model"


def test_make_hashable_dict_order_does_not_matter():
    assert make_hashable({"a": 1, "b": [2, 3]}) == make_hashable({"b": [2, 3], "a": 1})


def test_make_hashable_list_order_matters():
    assert make_hashable([1, 2]) != make_hashable([2, 1])


def test_make_hashable_passes_through_scalars():
    assert make_hashable("model") == "model"
    assert make_hashable(42) == 42
    assert make_hashable(None) is None


def test_make_hashable_mixed_type_keys_and_elements():
    # Mixed-type dict keys / set elements are mutually incomparable;
    # sorting them must not raise TypeError.
    for value in (
        {1: "a", "b": 2},
        {(1, 2): "x", "y": 3},
        {1, "a", None},
        {"a": {1, "x"}},
    ):
        result = make_hashable(value)
        assert hash(result) == hash(make_hashable(value))
    # Equal inputs must keep producing equal keys on the fallback path:
    # 1 == True, but their reprs sort differently.
    assert make_hashable({1, 2, None}) == make_hashable({True, 2, None})
    assert hash(make_hashable({1, 2, None})) == hash(make_hashable({True, 2, None}))
    assert make_hashable({1: "a", "b": 2}) == make_hashable({True: "a", "b": 2})
