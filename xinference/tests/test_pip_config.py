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

import subprocess
from unittest import mock

from xinference import utils


def _pip_config_list(stdout: str):
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)
    return mock.patch.object(utils.subprocess, "run", return_value=completed)


def test_get_pip_config_args_splits_multi_line_extra_index_url():
    # `pip config list` prints values with repr, so the newlines of a
    # multi-line pip.conf entry arrive escaped, as in this real output.
    stdout = (
        ":env:.config-file='/etc/pip.conf'\n"
        "global.extra-index-url='\\nhttps://b.example/simple\\nhttps://c.example/simple'\n"
        "global.index-url='https://a.example/simple'\n"
        "global.trusted-host='b.example c.example'\n"
    )
    with _pip_config_list(stdout):
        args = utils.get_pip_config_args()
    assert args == {
        "extra_index_url": ["https://b.example/simple", "https://c.example/simple"],
        "index_url": "https://a.example/simple",
        "trusted_host": ["b.example", "c.example"],
    }


def test_get_pip_config_args_single_values_are_unchanged():
    stdout = (
        "global.extra-index-url='https://b.example/simple'\n"
        "global.find-links='/wheels'\n"
    )
    with _pip_config_list(stdout):
        args = utils.get_pip_config_args()
    assert args == {
        "extra_index_url": "https://b.example/simple",
        "find_links": "/wheels",
    }


def test_get_pip_config_args_keeps_local_find_links_dir_with_spaces(tmp_path):
    wheel_dir = tmp_path / "wheel mirror"
    wheel_dir.mkdir()
    # pip prints the value with repr, which doubles a Windows path's backslashes.
    stdout = f"global.find-links={str(wheel_dir)!r}\n"
    with _pip_config_list(stdout):
        args = utils.get_pip_config_args()
    assert args == {"find_links": str(wheel_dir)}


def test_get_pip_config_args_splits_find_links_list(tmp_path):
    first = tmp_path / "wheels-a"
    second = tmp_path / "wheels-b"
    first.mkdir()
    second.mkdir()
    value = f"\n{first}\n{second}\nhttps://d.example/wheels"
    stdout = f"global.find-links={value!r}\n"
    with _pip_config_list(stdout):
        args = utils.get_pip_config_args()
    assert args == {
        "find_links": [str(first), str(second), "https://d.example/wheels"],
    }
