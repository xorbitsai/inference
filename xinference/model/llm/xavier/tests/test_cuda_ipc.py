# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ..backends.torch import cuda_ipc


@pytest.fixture
def runtime(monkeypatch):
    class Handle:
        def __init__(self):
            self.raw = ctypes.create_string_buffer(64)

        def getPtr(self):
            return ctypes.addressof(self.raw)

    runtime = SimpleNamespace(
        cudaIpcMemHandle_t=Handle,
        cudaIpcOpenMemHandle=Mock(return_value=(0, 1024)),
        cudaIpcCloseMemHandle=Mock(return_value=(0,)),
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(
        torch,
        "as_tensor",
        lambda value, device: torch.arange(
            value.__cuda_array_interface__["shape"][0], dtype=torch.uint8
        ),
    )
    return runtime


def descriptor(handle=b"a" * 64):
    return dict(
        handle=handle, offset=0, shape=(2, 4), dtype="uint8", allocation_bytes=16
    )


def test_shared_allocation_is_opened_and_closed_once_for_multiple_layers(runtime):
    caches, pointers = cuda_ipc.import_caches(
        {"k": descriptor(), "v": {**descriptor(), "offset": 8}}, 1
    )
    assert caches["k"].shape == caches["v"].shape == (2, 4)
    runtime.cudaIpcOpenMemHandle.assert_called_once()
    assert pointers == [1024]
    cuda_ipc.close_imports(pointers)
    runtime.cudaIpcCloseMemHandle.assert_called_once_with(1024)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(handle=b"bad"),
        dict(offset=-1),
        dict(offset=9),
        dict(dtype="float32"),
        dict(shape=(0, 4)),
    ],
)
def test_partial_import_failure_closes_previous_allocations(runtime, invalid):
    with pytest.raises(ValueError, match="descriptor|allocation"):
        cuda_ipc.import_caches(
            {"k": descriptor(), "v": {**descriptor(b"b" * 64), **invalid}}, 0
        )
    runtime.cudaIpcOpenMemHandle.assert_called_once()
    runtime.cudaIpcCloseMemHandle.assert_called_once_with(1024)


def test_close_attempts_every_allocation_before_reporting_failure(runtime):
    runtime.cudaIpcCloseMemHandle.side_effect = [(1,), (0,)]
    with pytest.raises(RuntimeError, match="close engine"):
        cuda_ipc.close_imports([1024, 2048])
    assert runtime.cudaIpcCloseMemHandle.call_count == 2
