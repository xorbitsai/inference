# CI: linux
"""Tests for device_utils NVML memory fallback logic.

Covers the GB10 / DGX Spark scenario where both NVML v1 and v2
memory-info calls fail and unified memory must not be counted as VRAM.
"""

from unittest import mock

import pytest

from xinference import device_utils


class FakeNVMLError(Exception):
    """Stand-in for pynvml.NVMLError that does not need the pynvml package."""


class FakeNVMLError_NotSupported(FakeNVMLError):
    pass


class FakeNVMLError_FunctionNotFound(FakeNVMLError):
    pass


def _make_fake_pynvml(*, v1_raises=None, v2_raises=None, util=42):
    """Build a fake ``pynvml`` module suitable for monkeypatching."""
    fake = mock.MagicMock()
    fake.NVMLError = FakeNVMLError
    fake.NVMLError_NotSupported = FakeNVMLError_NotSupported
    fake.NVMLError_FunctionNotFound = FakeNVMLError_FunctionNotFound
    fake.nvmlMemory_v2 = mock.sentinel.v2

    def _get_memory_info(handler, version=None):
        if version is None:
            if v1_raises is not None:
                raise v1_raises
            info = mock.MagicMock()
            info.total = 8 * 1024**3
            info.used = 2 * 1024**3
            info.free = 6 * 1024**3
            return info
        else:
            if v2_raises is not None:
                raise v2_raises
            info = mock.MagicMock()
            info.total = 8 * 1024**3
            info.used = 2 * 1024**3
            info.free = 6 * 1024**3
            return info

    fake.nvmlDeviceGetMemoryInfo = _get_memory_info

    def _get_name(handler):
        return "NVIDIA GB10"

    fake.nvmlDeviceGetName = _get_name

    def _get_util(handler):
        rates = mock.MagicMock()
        rates.gpu = util
        return rates

    fake.nvmlDeviceGetUtilizationRates = _get_util
    return fake


def _patch_pynvml(monkeypatch, fake):
    """Install *fake* as the importable ``pynvml`` module."""
    monkeypatch.setitem(__import__("sys").modules, "pynvml", fake)


def test_normal_nvml_memory(monkeypatch):
    """When v1 works, the info dict is populated from NVML directly."""
    fake = _make_fake_pynvml()
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )
    info = device_utils._get_info_by_pynvml(0)
    assert info["name"] == "NVIDIA GB10"
    assert info["total"] == 8 * 1024**3
    assert info["used"] == 2 * 1024**3
    assert info["free"] == 6 * 1024**3
    assert info["util"] == 42
    assert info["total_memory_mib"] == pytest.approx(8 * 1024)


def test_v1_not_supported_v2_works(monkeypatch):
    """When v1 fails but v2 works, memory info comes from v2."""
    fake = _make_fake_pynvml(
        v1_raises=FakeNVMLError_NotSupported(),
    )
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )
    info = device_utils._get_info_by_pynvml(0)
    assert info["total"] == 8 * 1024**3
    assert info["used"] == 2 * 1024**3


@pytest.mark.parametrize("lost_on_v2", [False, True])
def test_gpu_loss_propagates(monkeypatch, lost_on_v2):
    lost = FakeNVMLError("GPU is lost")
    fake = _make_fake_pynvml(
        v1_raises=FakeNVMLError_NotSupported() if lost_on_v2 else lost,
        v2_raises=lost,
    )
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )
    with pytest.raises(FakeNVMLError) as raised:
        device_utils._get_info_by_pynvml(0)
    assert raised.value is lost


def test_gb10_does_not_count_shared_memory_as_vram(monkeypatch):
    fake = _make_fake_pynvml(
        v1_raises=FakeNVMLError_NotSupported(),
        v2_raises=FakeNVMLError_FunctionNotFound(),
    )
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )
    fake_torch = mock.MagicMock()
    fake_torch.cuda.is_available.return_value = True
    monkeypatch.setattr(device_utils, "torch", fake_torch)
    info = device_utils._get_info_by_pynvml(0)
    fake_torch.cuda.mem_get_info.assert_not_called()
    assert info["total"] == info["free"] == info["used"] == 0
    assert "total_memory_mib" not in info
    assert info["util"] == 42


def test_v1_function_not_found_falls_to_v2(monkeypatch):
    """When v1 raises FunctionNotFound (not just NotSupported), v2 is tried."""
    fake = _make_fake_pynvml(
        v1_raises=FakeNVMLError_FunctionNotFound(),
    )
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )
    info = device_utils._get_info_by_pynvml(0)
    assert info["total"] == 8 * 1024**3
