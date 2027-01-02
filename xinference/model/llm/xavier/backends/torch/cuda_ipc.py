# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""CUDA IPC for engine-owned contiguous allocations outside Torch's allocator."""

import ctypes
import logging
import math
import os
import platform
import uuid
from contextlib import contextmanager

import torch

_DTYPES = {"uint8": torch.uint8, "float16": torch.float16, "bfloat16": torch.bfloat16}
logger = logging.getLogger(__name__)


_local_views: dict[str, tuple[int, dict]] = {}


def needs_local_gpu_views() -> bool:
    # WSL2 can export a CUDA handle that the local transfer subprocess
    # cannot open (cudaErrorInvalidResourceHandle).
    return "microsoft-standard-wsl2" in platform.release().lower()


@contextmanager
def local_gpu_views(caches):
    """Hand views to an actor in this process without serializing CUDA pointers."""
    ticket = uuid.uuid4().hex
    _local_views[ticket] = os.getpid(), caches
    try:
        yield ticket
    finally:
        _local_views.pop(ticket, None)


def take_local_gpu_views(ticket):
    entry = _local_views.pop(ticket, None)
    if entry is None or entry[0] != os.getpid():
        raise RuntimeError("GPU views are only available in the owning process")
    return entry[1]


class _CUDABytes:
    def __init__(self, pointer, size):
        self.__cuda_array_interface__ = dict(
            shape=(size,), typestr="|u1", data=(pointer, False), version=3
        )


def export_caches(caches):
    from cuda.bindings import driver, runtime

    descriptors = {}
    for name, cache in caches.items():
        dtype = str(cache.dtype).removeprefix("torch.")
        if not cache.is_cuda or not cache.is_contiguous() or dtype not in _DTYPES:
            raise ValueError("CUDA IPC requires contiguous supported GPU caches")
        with torch.cuda.device(cache.device):
            result, base, size = driver.cuMemGetAddressRange(cache.data_ptr())
            if int(result) != 0:
                raise RuntimeError(f"Cannot locate engine CUDA allocation: {result}")
            offset = cache.data_ptr() - int(base)
            if offset < 0 or offset + cache.numel() * cache.element_size() > size:
                raise ValueError("Engine KV view exceeds its CUDA allocation")
            result, handle = runtime.cudaIpcGetMemHandle(int(base))
            if int(result) != 0:
                raise RuntimeError(f"Cannot export engine CUDA allocation: {result}")
        descriptors[name] = dict(
            handle=ctypes.string_at(handle.getPtr(), 64),
            offset=offset,
            shape=tuple(cache.shape),
            dtype=dtype,
            allocation_bytes=int(size),
        )
    return descriptors


def import_caches(descriptors, device):
    """Open each allocation once even when many layer views share its handle."""
    from cuda.bindings import runtime

    torch.cuda.set_device(device)
    caches, opened = {}, {}
    try:
        for name, descriptor in descriptors.items():
            raw, shape = descriptor["handle"], descriptor["shape"]
            dtype = _DTYPES.get(descriptor["dtype"])
            offset = descriptor["offset"]
            if (
                type(raw) is not bytes
                or len(raw) != 64
                or dtype is None
                or not shape
                or any(type(size) is not int or size < 1 for size in shape)
                or type(offset) is not int
                or offset < 0
            ):
                raise ValueError("Invalid engine CUDA IPC descriptor")
            nbytes = math.prod(shape) * dtype.itemsize
            if offset + nbytes > descriptor["allocation_bytes"]:
                raise ValueError("Engine CUDA IPC view exceeds its allocation")
            pointer = opened.get(raw)
            if pointer is None:
                handle = runtime.cudaIpcMemHandle_t()
                ctypes.memmove(handle.getPtr(), raw, 64)
                result, pointer = runtime.cudaIpcOpenMemHandle(handle, 1)
                if int(result) != 0:
                    raise RuntimeError(
                        f"Cannot import engine CUDA allocation: {result}"
                    )
                opened[raw] = pointer
            caches[name] = (
                torch.as_tensor(
                    _CUDABytes(int(pointer) + offset, nbytes), device=f"cuda:{device}"
                )
                .view(dtype)
                .reshape(shape)
            )
        return caches, list(opened.values())
    except BaseException:
        caches.clear()
        try:
            close_imports(list(opened.values()))
        except Exception:
            logger.warning("Could not close failed CUDA cache imports", exc_info=True)
        raise


def close_imports(pointers):
    from cuda.bindings import runtime

    errors = []
    for pointer in pointers:
        (result,) = runtime.cudaIpcCloseMemHandle(pointer)
        if int(result) != 0:
            errors.append(result)
    if errors:
        raise RuntimeError(f"Cannot close engine CUDA imports: {errors}")
