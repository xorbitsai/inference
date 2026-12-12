# CI: linux
"""Tests for device_utils NVML memory fallback logic.

Covers the GB10 / DGX Spark scenario where both NVML v1 and v2
memory-info calls fail and the code falls back to torch.cuda.mem_get_info.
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


def test_gb10_both_nvml_calls_fail_torch_fallback(monkeypatch):
    """GB10: both v1 and v2 NVML memory calls fail; torch fallback fills in."""
    fake = _make_fake_pynvml(
        v1_raises=FakeNVMLError_NotSupported(),
        v2_raises=FakeNVMLError_FunctionNotFound(),
    )
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )

    # Simulate torch.cuda.mem_get_info returning real values for GB10 unified memory
    free_bytes = 14 * 1024**3  # ~14 GiB free
    total_bytes = 121 * 1024**3  # ~121 GiB total (GB10 unified memory)
    fake_torch = mock.MagicMock()
    fake_torch.cuda.is_available.return_value = True
    fake_torch.cuda.mem_get_info.return_value = (free_bytes, total_bytes)
    monkeypatch.setattr(device_utils, "torch", fake_torch)

    info = device_utils._get_info_by_pynvml(0)
    assert info["name"] == "NVIDIA GB10"
    assert info["total"] == total_bytes
    assert info["free"] == free_bytes
    assert info["used"] == total_bytes - free_bytes
    assert info["total_memory_mib"] == pytest.approx(total_bytes / 1024**2)
    assert info["util"] == 42  # utilization still comes from NVML


def test_gb10_both_fail_no_torch(monkeypatch):
    """GB10: both NVML calls fail and torch is unavailable -> zeros, no crash."""
    fake = _make_fake_pynvml(
        v1_raises=FakeNVMLError_NotSupported(),
        v2_raises=FakeNVMLError_FunctionNotFound(),
    )
    _patch_pynvml(monkeypatch, fake)
    monkeypatch.setattr(
        device_utils, "nvml_device_handle", lambda idx: mock.sentinel.handle
    )

    fake_torch = mock.MagicMock()
    fake_torch.cuda.is_available.return_value = False
    monkeypatch.setattr(device_utils, "torch", fake_torch)

    info = device_utils._get_info_by_pynvml(0)
    assert info["name"] == "NVIDIA GB10"
    assert info["total"] == 0
    assert info["used"] == 0
    assert info["free"] == 0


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


def test_torch_mem_get_info_returns_none_when_unavailable(monkeypatch):
    """_torch_mem_get_info returns None when torch.cuda is not available."""
    fake_torch = mock.MagicMock()
    fake_torch.cuda.is_available.return_value = False
    monkeypatch.setattr(device_utils, "torch", fake_torch)
    assert device_utils._torch_mem_get_info(0) is None


def test_torch_mem_get_info_returns_values(monkeypatch):
    """_torch_mem_get_info returns (free, total) when torch.cuda works."""
    fake_torch = mock.MagicMock()
    fake_torch.cuda.is_available.return_value = True
    fake_torch.cuda.mem_get_info.return_value = (1024, 4096)
    monkeypatch.setattr(device_utils, "torch", fake_torch)
    assert device_utils._torch_mem_get_info(0) == (1024, 4096)
