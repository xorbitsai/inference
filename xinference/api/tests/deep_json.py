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

"""JSON bodies nested past the decoder's depth limit.

Up to Python 3.13 the decoder stops at the recursion limit, so 100 000 levels
always raise RecursionError. From Python 3.14 the limit comes from the C stack
instead, and with a large enough stack 100 000 levels parse. Use the first
depth this interpreter cannot parse, and skip when it parses them all.
"""

import functools
import json

import pytest

_DEPTHS = (100_000, 1_000_000)


@functools.lru_cache(maxsize=None)
def _unparsable_depth():
    for depth in _DEPTHS:
        try:
            json.loads("[" * depth + "]" * depth)
        except RecursionError:
            return depth
    return None


def too_deeply_nested(prefix: bytes = b"", suffix: bytes = b"") -> bytes:
    """``prefix`` + lists nested past the depth limit + ``suffix``."""
    depth = _unparsable_depth()
    if depth is None:
        pytest.skip(f"this interpreter parses JSON nested {_DEPTHS[-1]} deep")
    return prefix + b"[" * depth + b"]" * depth + suffix
