# CI: linux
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

import base64
import inspect
import io
import sys
from types import SimpleNamespace

import PIL.Image
import pytest


class _FakeYOLO:
    """Mirrors ultralytics.YOLO: the constructor only takes model/task/verbose."""

    instances: "list[_FakeYOLO]" = []

    def __init__(self, model="yolo26n.pt", task=None, verbose=False):
        self.init_args = {"model": model, "task": task, "verbose": verbose}
        self.predict_calls = []
        _FakeYOLO.instances.append(self)

    def predict(self, source=None, stream=False, predictor=None, **kwargs):
        self.predict_calls.append((source, kwargs))
        return [SimpleNamespace(to_json=lambda: "[]")]


@pytest.mark.parametrize("device", [None, "cpu"])
@pytest.mark.parametrize("enable_virtual_env", [None, False, True])
@pytest.mark.parametrize("task", [None, "detect"])
def test_yolo_launch_options(monkeypatch, device, enable_virtual_env, task):
    from ..core import FlexibleModelSpec
    from ..utils import get_launcher

    _FakeYOLO.instances.clear()
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=_FakeYOLO))
    launcher = get_launcher("xinference.model.flexible.launchers.yolo")
    # The worker always adds enable_virtual_env to the launch kwargs.
    config = {"enable_virtual_env": enable_virtual_env}
    if device is not None:
        config["device"] = device
    if task is not None:
        config["task"] = task
    model = launcher(
        "yolo",
        FlexibleModelSpec(
            model_name="yolo",
            model_uri="/local/yolo11n.pt",
            launcher="xinference.model.flexible.launchers.yolo",
        ),
        **config,
    )
    model.load()
    (yolo,) = _FakeYOLO.instances
    assert yolo.init_args == {
        "model": "/local/yolo11n.pt",
        "task": task,
        "verbose": False,
    }

    buf = io.BytesIO()
    PIL.Image.new("RGB", (8, 8)).save(buf, format="PNG")
    image = base64.b64encode(buf.getvalue()).decode()
    assert model.infer(source=image) == [[]]
    ((source, kwargs),) = yolo.predict_calls
    assert isinstance(source, PIL.Image.Image)
    assert kwargs.get("device") == device

    # An explicit per-request device wins over the launch device.
    model.infer(source=image, device="cuda:1")
    assert yolo.predict_calls[-1][1]["device"] == "cuda:1"


def test_fake_yolo_matches_ultralytics_signature():
    ultralytics = pytest.importorskip("ultralytics")
    expected = list(inspect.signature(ultralytics.YOLO.__init__).parameters)
    assert expected == list(inspect.signature(_FakeYOLO.__init__).parameters)
