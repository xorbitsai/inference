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

import ctypes
from types import SimpleNamespace

import pytest

from xinference import device_utils


class _FakeIxML:
    def __init__(self, names, memory, util=17, fail_handles=None):
        self.initialized = False
        self.names = list(names)
        self.memory = list(memory)
        self.util = util
        self.fail_handles = set(fail_handles or [])
        self.get_name = self._get_name
        self.get_memory = self._get_memory
        self.get_utilization = self._get_utilization

    def init(self):
        self.initialized = True
        return 0

    def shutdown(self):
        self.initialized = False
        return 0

    def get_count(self, count_ptr):
        if not self.initialized:
            return 1
        ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_uint))[0] = len(self.names)
        return 0

    def get_handle(self, index, handle_ptr):
        if index in self.fail_handles:
            return 1
        ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = index + 1
        return 0

    def _get_name(self, handle, buf, length):
        name = self.names[handle.value - 1].encode()
        buf.value = name[: length - 1]
        return 0

    def _get_memory(self, handle, mem_ptr):
        total, used, free = self.memory[handle.value - 1]
        mem = ctypes.cast(mem_ptr, ctypes.POINTER(device_utils._IxMLMemory))[0]
        mem.total = total
        mem.used = used
        mem.free = free
        return 0

    def _get_utilization(self, handle, rates_ptr):
        rates = ctypes.cast(rates_ptr, ctypes.POINTER(device_utils._IxMLUtilization))[0]
        rates.gpu = self.util
        rates.memory = 0
        return 0


@pytest.fixture
def reset_iluvatar_state(monkeypatch):
    monkeypatch.setattr(device_utils, "_ixml", None)
    monkeypatch.setattr(device_utils, "_ixml_initialized", False)
    monkeypatch.setattr(device_utils, "_iluvatar_physical", None)
    monkeypatch.setattr(device_utils, "_unqueryable_device_ids", set())
    yield
    device_utils._ixml = None
    device_utils._ixml_initialized = False
    device_utils._iluvatar_physical = None


def _install_fake_ixml(monkeypatch, fake):
    monkeypatch.setattr(device_utils, "_ixml", fake)


def _mock_visible_cuda(monkeypatch, available=True, count=2):
    monkeypatch.setattr(device_utils.torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(device_utils.torch.cuda, "device_count", lambda: count)


def _isolate_backend(monkeypatch, name):
    target = next(spec for spec in device_utils.DEVICE_REGISTRY if spec.name == name)
    for spec in device_utils.DEVICE_REGISTRY:
        monkeypatch.setattr(
            spec, "is_available", (lambda: True) if spec is target else (lambda: False)
        )


def test_ixml_bindings_require_nvml_entry_points():
    with pytest.raises(AttributeError, match="missing required NVML entry points"):
        device_utils._IxML(SimpleNamespace())


def test_iluvatar_unavailable_when_ixml_cannot_be_loaded(
    monkeypatch, reset_iluvatar_state
):
    def _missing():
        raise OSError("libixml.so not found")

    monkeypatch.setattr(device_utils, "_load_ixml", _missing)
    assert device_utils.is_iluvatar_available() is False


def test_iluvatar_unavailable_for_non_iluvatar_device_names(
    monkeypatch, reset_iluvatar_state
):
    fake = _FakeIxML(["NVIDIA H100"], [(8, 1, 7)])
    _install_fake_ixml(monkeypatch, fake)
    _mock_visible_cuda(monkeypatch, available=True, count=1)
    assert device_utils.is_iluvatar_available() is False


def test_iluvatar_backend_is_selected_before_cuda(monkeypatch, reset_iluvatar_state):
    fake = _FakeIxML(
        ["Iluvatar MR-V100", "Iluvatar MR-V100"],
        [(32 * 1024**3, 2 * 1024**3, 30 * 1024**3)] * 2,
    )
    _install_fake_ixml(monkeypatch, fake)
    _mock_visible_cuda(monkeypatch, available=True, count=2)
    monkeypatch.setattr(device_utils, "is_cuda_available", lambda: True)

    assert device_utils.is_iluvatar_available() is True
    assert device_utils.get_available_device() == "cuda"
    assert device_utils.get_available_device_env_name() == "CUDA_VISIBLE_DEVICES"
    spec = device_utils._find_device()
    assert spec is not None
    assert spec.name == "iluvatar"


def test_iluvatar_reinitializes_between_polls(monkeypatch, reset_iluvatar_state):
    fake = _FakeIxML(["Iluvatar MR-V100"], [(4096, 1024, 3072)])
    _install_fake_ixml(monkeypatch, fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _mock_visible_cuda(monkeypatch, count=1)
    _isolate_backend(monkeypatch, "iluvatar")
    for _ in range(2):
        assert device_utils.is_iluvatar_available()
        assert device_utils.get_gpu_info()["gpu-0"]["name"] == "Iluvatar MR-V100"
        assert not fake.initialized


def test_iluvatar_gpu_info_reports_memory_and_utilization(
    monkeypatch, reset_iluvatar_state
):
    mib = 1024**2
    fake = _FakeIxML(
        ["Iluvatar MR-V100", "Iluvatar MR-V100"],
        [
            (32768 * mib, 1024 * mib, 31744 * mib),
            (32768 * mib, 2048 * mib, 30720 * mib),
        ],
        util=41,
    )
    _install_fake_ixml(monkeypatch, fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _isolate_backend(monkeypatch, "iluvatar")

    info = device_utils.get_gpu_info()
    assert list(info) == ["gpu-0", "gpu-1"]
    assert info["gpu-0"]["name"] == "Iluvatar MR-V100"
    assert info["gpu-0"]["total_memory_mib"] == 32768
    assert info["gpu-0"]["used_memory_mib"] == 1024
    assert info["gpu-0"]["util"] == 41
    assert info["gpu-1"]["used"] == 2048 * mib


def test_iluvatar_gpu_info_honors_cuda_visible_devices(
    monkeypatch, reset_iluvatar_state
):
    mib = 1024**2
    fake = _FakeIxML(
        ["Iluvatar MR-V100"] * 4,
        [(32768 * mib, (i + 1) * 1024 * mib, 0) for i in range(4)],
    )
    _install_fake_ixml(monkeypatch, fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    _isolate_backend(monkeypatch, "iluvatar")

    info = device_utils.get_gpu_info()
    assert list(info) == ["gpu-0", "gpu-1"]
    assert info["gpu-0"]["used_memory_mib"] == 2048
    assert info["gpu-1"]["used_memory_mib"] == 4096


def test_cuda_backend_is_unchanged_when_iluvatar_is_absent(
    monkeypatch, reset_iluvatar_state
):
    def _missing():
        raise OSError("libixml.so not found")

    monkeypatch.setattr(device_utils, "_load_ixml", _missing)
    for spec in device_utils.DEVICE_REGISTRY:
        if spec.name == "cuda":
            monkeypatch.setattr(spec, "is_available", lambda: True)
        elif spec.name != "iluvatar":
            monkeypatch.setattr(spec, "is_available", lambda: False)

    spec = device_utils._find_device()
    assert spec is not None
    assert spec.name == "cuda"
    assert device_utils.get_available_device() == "cuda"


@pytest.mark.parametrize("mask", ["-1", ""])
def test_iluvatar_respects_cpu_only_cuda_visible_devices(
    monkeypatch, reset_iluvatar_state, mask
):
    fake = _FakeIxML(
        ["Iluvatar MR-V100", "Iluvatar MR-V100"],
        [(32 * 1024**3, 2 * 1024**3, 30 * 1024**3)] * 2,
    )
    _install_fake_ixml(monkeypatch, fake)
    _mock_visible_cuda(monkeypatch, available=True, count=2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert device_utils.is_iluvatar_available() is True

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    _mock_visible_cuda(monkeypatch, available=False, count=0)
    for spec in device_utils.DEVICE_REGISTRY:
        if spec.name != "iluvatar":
            monkeypatch.setattr(spec, "is_available", lambda: False)

    assert device_utils.is_iluvatar_available() is False
    assert device_utils.get_available_device() == "cpu"
    assert device_utils.gpu_count() == 0
    assert device_utils.get_iluvatar_gpu_info() == {}


def test_iluvatar_detection_skips_inaccessible_invisible_gpu(
    monkeypatch, reset_iluvatar_state
):
    fake = _FakeIxML(
        ["Iluvatar MR-V100", "Iluvatar MR-V100"],
        [(32 * 1024**3, 2 * 1024**3, 30 * 1024**3)] * 2,
        fail_handles={0},
    )
    _install_fake_ixml(monkeypatch, fake)
    _mock_visible_cuda(monkeypatch, available=True, count=1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    assert device_utils.is_iluvatar_available() is True
    info = device_utils.get_iluvatar_gpu_info()
    assert list(info) == ["gpu-0"]
    assert info["gpu-0"]["name"] == "Iluvatar MR-V100"


def test_iluvatar_unknown_memory_omits_normalized_fields(
    monkeypatch, reset_iluvatar_state
):
    fake = _FakeIxML(["Iluvatar MR-V100"], [(0, 0, 0)])
    fake.get_memory = None
    _install_fake_ixml(monkeypatch, fake)
    _mock_visible_cuda(monkeypatch, available=True, count=1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def _fail_mem_get_info(index):
        raise RuntimeError("memory query failed")

    monkeypatch.setattr(device_utils.torch.cuda, "mem_get_info", _fail_mem_get_info)

    info = device_utils.get_iluvatar_gpu_info()
    assert info["gpu-0"]["total"] == 0
    assert info["gpu-0"]["used"] == 0
    assert info["gpu-0"]["free"] == 0
    assert "total_memory_mib" not in info["gpu-0"]
    assert "used_memory_mib" not in info["gpu-0"]
    assert "free_memory_mib" not in info["gpu-0"]


def test_iluvatar_measured_zero_free_memory_is_preserved(
    monkeypatch, reset_iluvatar_state
):
    mib = 1024**2
    fake = _FakeIxML(["Iluvatar MR-V100"], [(32768 * mib, 32768 * mib, 0)])
    _install_fake_ixml(monkeypatch, fake)
    _mock_visible_cuda(monkeypatch, available=True, count=1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    info = device_utils.get_iluvatar_gpu_info()
    assert info["gpu-0"]["free"] == 0
    assert info["gpu-0"]["free_memory_mib"] == 0
    assert info["gpu-0"]["total_memory_mib"] == 32768
