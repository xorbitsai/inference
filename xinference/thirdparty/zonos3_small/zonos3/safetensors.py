"""Minimal safetensors reader/writer (format: 8-byte header length, JSON header, raw little-endian data).

``write`` streams tensors one at a time, so files larger than host memory can be produced; ``File.read`` and
``File.read_into`` (to the GPU, through a ring of pinned staging buffers) issue ``_READERS`` reads at once.
"""

from __future__ import annotations

import builtins
import collections
import concurrent.futures
import ctypes
import json
import os
import struct
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

import torch

_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn, "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16,
    "I32": torch.int32, "I64": torch.int64,
}
_NAMES = {v: k for k, v in _DTYPES.items()}
_ALIGN = 8
_CHUNK_BYTES = 64 << 20
# Network file systems serve one sequential reader at ~1.6 GiB/s and several at 3-4.
_READERS = 8
_SLOTS = 2 * _READERS  # staging chunks in flight: being read, or being copied to the GPU
_STAGING_BYTES = _SLOTS * _CHUNK_BYTES


@dataclass(frozen=True)
class Declared:
    """A tensor announced before its data exists: ``write`` emits the header first."""

    dtype: torch.dtype
    shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        n = torch.empty((), dtype=self.dtype).element_size()
        for s in self.shape:
            n *= s
        return n


def write(
    path: str | os.PathLike,
    tensors: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    metadata: Mapping[str, str] | None = None,
    declared: Mapping[str, Declared] | None = None,
) -> None:
    """Write ``tensors``. With ``declared`` (name -> dtype/shape, in file order) the header is written first and
    ``tensors`` may be a lazy iterator yielding exactly those tensors in that order."""
    items = tensors.items() if isinstance(tensors, Mapping) else tensors
    if declared is None:
        materialised = [(n, t) for n, t in items]
        declared = {n: Declared(t.dtype, tuple(t.shape)) for n, t in materialised}
        items = materialised
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, d in declared.items():
        header[name] = {"dtype": _NAMES[d.dtype], "shape": list(d.shape), "data_offsets": [offset, offset + d.nbytes]}
        offset += d.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % _ALIGN)
    tmp = f"{os.fspath(path)}.partial"
    with builtins.open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        names = iter(declared)
        for name, t in items:
            expect = next(names, None)
            if name != expect:
                raise ValueError(f"tensor {name!r} written out of declared order (expected {expect!r})")
            d = declared[name]
            if t.dtype != d.dtype or tuple(t.shape) != d.shape:
                raise ValueError(f"{name}: got {t.dtype}{tuple(t.shape)}, declared {d.dtype}{d.shape}")
            t = t.detach().to("cpu").contiguous()
            if t.numel():
                f.write(_bytes(t))
        if next(names, None) is not None:
            raise ValueError("fewer tensors written than declared")
    os.replace(tmp, path)


def _bytes(t: torch.Tensor) -> memoryview:
    """Raw bytes of a contiguous CPU tensor without numpy."""
    n = t.numel() * t.element_size()
    return memoryview((ctypes.c_char * n).from_address(t.data_ptr())).cast("B")


@dataclass(frozen=True)
class Info:
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int  # absolute byte offset in the file
    nbytes: int


class File:
    """Read-only view of a safetensors file."""

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        with builtins.open(self.path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        self.metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
        base = 8 + n
        self._info = {
            k: Info(_DTYPES[v["dtype"]], tuple(v["shape"]), base + v["data_offsets"][0],
                    v["data_offsets"][1] - v["data_offsets"][0])
            for k, v in header.items()
        }
        self._fd = os.open(self.path, os.O_RDONLY)

    def __enter__(self) -> "File":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def keys(self) -> list[str]:
        return list(self._info)

    def __contains__(self, name: str) -> bool:
        return name in self._info

    def info(self, name: str) -> Info:
        return self._info[name]

    def read(self, name: str) -> torch.Tensor:
        """A CPU tensor holding a copy of ``name``."""
        i = self._info[name]
        out = torch.empty(i.shape, dtype=i.dtype)
        starts = range(0, i.nbytes, _CHUNK_BYTES)
        if len(starts) < 2:
            self._pread(out.data_ptr(), i.nbytes, i.offset, name)
            return out
        _wait([_pool().submit(self._pread, out.data_ptr() + s, min(_CHUNK_BYTES, i.nbytes - s), i.offset + s, name)
               for s in starts])
        return out

    def _pread(self, address: int, nbytes: int, offset: int, name: str) -> None:
        done = 0
        while done < nbytes:
            n = min(nbytes - done, 1 << 30)
            got = os.preadv(self._fd, [(ctypes.c_char * n).from_address(address + done)], offset + done)
            if got <= 0:
                raise IOError(f"{name}: short read at byte {done} of {nbytes}")
            done += got

    def read_into(self, name: str, dst: torch.Tensor, staging: torch.Tensor | None = None) -> torch.Tensor:
        """Copy ``name`` into ``dst`` (any device, same dtype and numel, contiguous): ``_SLOTS`` chunks of ``staging``
        (pinned) in flight, each read by the pool, then copied on ``dst``'s current stream."""
        i = self._info[name]
        if dst.dtype != i.dtype or dst.numel() * dst.element_size() != i.nbytes or not dst.is_contiguous():
            raise ValueError(f"{name}: destination {dst.dtype}{tuple(dst.shape)} does not match {i.dtype}{i.shape}")
        if dst.device.type == "cpu":
            dst.copy_(self.read(name).view(dst.shape))
            return dst
        if staging is None:
            staging = _staging()
        flat = dst.view(torch.uint8).reshape(-1)
        size = staging.numel() // _SLOTS
        slots = [staging[k * size:(k + 1) * size] for k in range(_SLOTS)]
        stream = torch.cuda.current_stream(dst.device)
        copied: list[torch.cuda.Event | None] = [None] * _SLOTS
        pending: collections.deque = collections.deque()  # (slot, start, nbytes, read future), oldest first

        def copy_oldest() -> None:
            k, start, n, read = pending.popleft()
            read.result()
            flat[start:start + n].copy_(slots[k][:n], non_blocking=True)
            copied[k] = torch.cuda.Event()
            copied[k].record(stream)

        try:
            for j, start in enumerate(range(0, i.nbytes, size)):
                if len(pending) == _SLOTS:
                    copy_oldest()
                k = j % _SLOTS  # chunk j - _SLOTS used this slot: its copy is enqueued, wait for it to finish
                if copied[k] is not None:
                    copied[k].synchronize()
                n = min(size, i.nbytes - start)
                pending.append((k, start, n, _pool().submit(self._pread, slots[k].data_ptr(), n, i.offset + start,
                                                            name)))
            while pending:
                copy_oldest()
        finally:
            # on error, no read may still be writing into the shared staging ring
            concurrent.futures.wait([read for *_, read in pending])
            for ev in copied:
                if ev is not None:
                    ev.synchronize()
        return dst

    def iter(self, names: Iterable[str] | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        for n in self.keys() if names is None else names:
            yield n, self.read(n)


_STAGING: torch.Tensor | None = None
_POOL: concurrent.futures.ThreadPoolExecutor | None = None


def _staging() -> torch.Tensor:
    global _STAGING
    if _STAGING is None:
        _STAGING = torch.empty(_STAGING_BYTES, dtype=torch.uint8, pin_memory=True)
    return _STAGING


def _pool() -> concurrent.futures.ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = concurrent.futures.ThreadPoolExecutor(_READERS, thread_name_prefix="zonos3-read")
    return _POOL


def close_readers() -> None:
    """Stop the reader threads once a load is done (idle, they would outlive it); the next large read restarts them."""
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=True)
        _POOL = None


def _wait(reads: list[concurrent.futures.Future]) -> None:
    """Wait for every read, then raise the first failure (none may still write into the destination)."""
    concurrent.futures.wait(reads)
    for r in reads:
        r.result()


def open(path: str | os.PathLike) -> File:  # noqa: A001 - mirrors the safetensors API
    return File(path)
