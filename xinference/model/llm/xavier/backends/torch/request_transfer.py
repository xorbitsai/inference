# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bounded cross-layer Gloo messages for Xavier V1 snapshot reads."""

import ctypes
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

MAX_REQUEST_BYTES = 16 * 1024 * 1024
# Same-host buffers may carry several messages' worth: no socket bounds them.
MAX_SHARED_BUFFER_BYTES = 4 * MAX_REQUEST_BYTES
MAX_REQUEST_BLOCKS = 64


@dataclass
class PackedRead:
    """Whole snapshot rows. Only exchanged with a capable local actor."""

    keys: List[int]
    layout: Tuple[Tuple[str, Tuple[int, ...], torch.dtype], ...]
    read_id: Optional[bytes] = None

    @property
    def row_bytes(self) -> int:
        return sum(math.prod(shape) * dtype.itemsize for _, shape, dtype in self.layout)

    @property
    def nbytes(self) -> int:
        return len(self.keys) * self.row_bytes


@dataclass
class LayerRead:
    layer: str
    keys: List[int]
    destinations: List[int]
    block_shape: Tuple[int, ...]
    dtype: torch.dtype
    logical_dtype: torch.dtype | None = None

    @property
    def nbytes(self) -> int:
        return len(self.keys) * math.prod(self.block_shape) * self.dtype.itemsize


def batch_reads(reads, max_bytes=None):
    max_bytes = MAX_REQUEST_BYTES if max_bytes is None else max_bytes
    batch = []
    size = 0
    for read in reads:
        if batch and read.dtype != batch[0].dtype:
            yield batch
            batch, size = [], 0
        block_bytes = math.prod(read.block_shape) * read.dtype.itemsize
        if block_bytes <= 0:
            raise ValueError("Invalid KV block size")
        offset = 0
        while offset < len(read.keys):
            limit = min(MAX_REQUEST_BLOCKS, len(read.keys) - offset)
            count = max(1, min(limit, (max_bytes - size) // block_bytes))
            if batch and size + count * block_bytes > max_bytes:
                yield batch
                batch, size = [], 0
                continue
            part = LayerRead(
                read.layer,
                read.keys[offset : offset + count],
                read.destinations[offset : offset + count],
                read.block_shape,
                read.dtype,
                read.logical_dtype,
            )
            batch.append(part)
            size += part.nbytes
            offset += count
            if size >= max_bytes:
                yield batch
                batch, size = [], 0
    if batch:
        yield batch


def pack_reads(store, reads):
    buffers = []
    for read in reads:
        if not store.has_layer(read.layer, read.keys):
            raise KeyError("Requested KV snapshots are not published")
        if not store.has_layer(read.layer, read.keys, read.logical_dtype or read.dtype):
            raise ValueError("Xavier logical KV dtype does not match the receiver")
        tensor = store.read(read.layer, read.keys)
        if tensor.dtype != read.dtype or tuple(tensor.shape) != (
            len(read.keys),
            *read.block_shape,
        ):
            raise ValueError("KV snapshot layout does not match the receiver")
        buffers.append(tensor.view(torch.uint8).reshape(-1))
    return torch.cat(buffers)


def collect_reads(store, reads):
    """Validate reads on the store's loop and return their immutable blocks.

    Returns None when a block is not a host tensor of the layout the receiver
    expects block by block; ``pack_reads`` handles those stores.
    """
    sources = []
    rows_for_layer = getattr(store, "contiguous_layer_rows", None)
    for read in reads:
        if not store.has_layer(read.layer, read.keys):
            raise KeyError("Requested KV snapshots are not published")
        if not store.has_layer(read.layer, read.keys, read.logical_dtype or read.dtype):
            raise ValueError("Xavier logical KV dtype does not match the receiver")
        # A strided byte view keeps the whole slab alive until the writer
        # finishes. Avoid building a Tensor and issuing a memcpy per block.
        if rows_for_layer is not None:
            rows = rows_for_layer(read.layer, read.keys, read.block_shape, read.dtype)
            if rows is not None:
                if rows.nbytes != read.nbytes:
                    raise ValueError("Invalid Xavier packed row size")
                sources.append(rows)
                continue
        blocks = [store.blocks[key][read.layer] for key in read.keys]
        for block in blocks:
            if block.device.type != "cpu":
                return None
            if block.dtype != read.dtype or tuple(block.shape) != read.block_shape:
                raise ValueError("KV snapshot layout does not match the receiver")
        sources.append(blocks)
    return sources


class _HostMemory:
    """Read-only strided rows over host memory that the caller keeps alive."""

    def __init__(self, address: int, rows: int, nbytes: int, stride: int):
        self.__array_interface__ = {
            "version": 3,
            "data": (address, True),
            "shape": (rows, nbytes),
            "strides": (stride, 1),
            "typestr": "|u1",
        }


def gather_host_rows(addresses: List[int], nbytes: int, out: torch.Tensor) -> None:
    """Copy ``nbytes`` at each host address into consecutive rows of ``out``.

    One single-threaded NumPy copy for all rows. A torch copy per block hands
    the GIL back once per call, and torch starts an OpenMP team for each
    calling thread; in a busy actor process both made restores copy at about
    100 MB/s. The view spans the addresses, but only the given rows are read,
    so the caller must keep exactly those bytes alive.
    """
    if out.dtype != torch.uint8 or out.numel() != len(addresses) * nbytes:
        raise ValueError("Invalid Xavier host copy size or dtype")
    if not addresses or nbytes == 0:
        return
    target = out.numpy().reshape(len(addresses), nbytes)
    low = min(addresses)
    offsets = np.asarray(addresses, dtype=np.int64) - low
    stride = math.gcd(*offsets.tolist()) or nbytes
    rows = int(offsets.max()) // stride + 1
    source = np.asarray(_HostMemory(low, rows, nbytes, stride))
    index = offsets // stride
    if stride == nbytes:
        np.take(source, index, axis=0, out=target, mode="clip")
    else:
        # Rows a stride apart miss the fast path above: LMCache pages are
        # 4 KiB aligned, and slab rows hold one layer of a wider row. A take
        # from a non-contiguous view copies every row in its span, and a
        # fancy index gathers the rows into a temporary first, which made
        # restores copy twice into freshly faulted memory. Copy each run of
        # consecutive rows from a strided view instead.
        breaks = (np.flatnonzero(np.diff(index) != 1) + 1).tolist()
        for begin, end in zip([0] + breaks, breaks + [len(addresses)]):
            first = int(index[begin])
            np.copyto(target[begin:end], source[first : first + end - begin])


# memmove that keeps the GIL while it copies. Torch and NumPy copies release
# the GIL and must win it back afterwards; in the busy actor process that can
# take a whole switch interval, so a call per row or page held stores of long
# prefixes to about 100 MB/s. Copying one row holds the GIL for microseconds.
_MEMMOVE = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t
)(
    ctypes.cast(ctypes.memmove, ctypes.c_void_p).value  # type: ignore[arg-type]
)

HostBytes = Union[torch.Tensor, np.ndarray]

# Torch copies fewer elements than this (its grain size) on the calling thread.
_SERIAL_COPY_BYTES = 16 * (32768 - 1)
# Below this, winning the GIL back costs more than holding it for the copy.
_MIN_GIL_FREE_BYTES = 256 << 10


def _raw_elements(address: int, nbytes: int) -> torch.Tensor:
    return torch.frombuffer(
        (ctypes.c_uint8 * nbytes).from_address(address), dtype=torch.complex128
    )


def copy_host_ranges(ranges: Sequence[Tuple[int, int, int]]) -> None:
    """Copy ``(target, source, nbytes)`` ranges, giving up the GIL only once.

    A copy per range gives the GIL up each time and must win it back from a
    busy event loop. Holding it instead stops that loop for the whole copy. One
    foreach call does neither. Its pieces stay under torch's grain size, so it
    starts no OpenMP threads, whatever OMP_NUM_THREADS is. They are built one by
    one because ``Tensor.split`` would give the GIL up on every call.
    """
    if sum(nbytes for _, _, nbytes in ranges) < _MIN_GIL_FREE_BYTES:
        for target, source, nbytes in ranges:
            _MEMMOVE(target, source, nbytes)
        return
    targets: List[torch.Tensor] = []
    sources: List[torch.Tensor] = []
    for target, source, nbytes in ranges:
        # The complex128 copy kernel can fault on an unaligned view. Keep
        # the other ranges in the batch on the GIL-free foreach path.
        if (target | source) & 15:
            _MEMMOVE(target, source, nbytes)
            continue
        whole = nbytes // 16 * 16
        for start in range(0, whole, _SERIAL_COPY_BYTES):
            size = min(_SERIAL_COPY_BYTES, whole - start)
            targets.append(_raw_elements(target + start, size))
            sources.append(_raw_elements(source + start, size))
        if nbytes > whole:
            _MEMMOVE(target + whole, source + whole, nbytes - whole)
    if targets:
        torch._foreach_copy_(targets, sources)


def host_bytes_address(part: HostBytes) -> Tuple[int, int]:
    """Address and size of contiguous host bytes, or ValueError."""
    if isinstance(part, torch.Tensor):
        if part.device.type != "cpu" or not part.is_contiguous():
            raise ValueError("Xavier host copies need contiguous CPU tensors")
        return part.data_ptr(), part.nbytes
    if not part.flags.c_contiguous:
        raise ValueError("Xavier host copies need contiguous arrays")
    return part.ctypes.data, part.nbytes


def copy_host_rows(packed: HostBytes, count: int, nbytes: int) -> List[torch.Tensor]:
    """Owned copies of the first ``count`` rows of ``nbytes`` in ``packed``.

    Every row gets storage of its own, so a store that evicts one row frees
    its memory. The copies give the GIL up once (see ``copy_host_ranges``).
    """
    address, size = host_bytes_address(packed)
    if count * nbytes > size:
        raise ValueError("Invalid Xavier host row copy size")
    rows = [np.empty(nbytes, dtype=np.uint8) for _ in range(count)]
    copy_host_ranges(
        [
            (row.ctypes.data, address + index * nbytes, nbytes)
            for index, row in enumerate(rows)
        ]
    )
    return [torch.from_numpy(row) for row in rows]


def _write_host_runs(address: int, size: int, runs: Sequence[Tuple[int, int]]) -> None:
    if sum(nbytes for _, nbytes in runs) != size:
        raise ValueError("Xavier host parts do not fill the destination")
    offset = 0
    for source, nbytes in runs:
        _MEMMOVE(address + offset, source, nbytes)
        offset += nbytes


def _gather_host_runs(out: torch.Tensor, runs: Sequence[Tuple[int, int]]) -> None:
    """Copy ``runs`` back to back into ``out`` with few GIL hand-backs.

    Consecutive runs of one size are one ``gather_host_rows`` call: a single
    NumPy copy that gives the GIL back once, so copies into distinct buffers
    run in parallel. A run of its own size is copied with ``_MEMMOVE``.
    """
    if sum(nbytes for _, nbytes in runs) != out.numel():
        raise ValueError("Xavier host parts do not fill the destination")
    offset = start = 0
    while start < len(runs):
        nbytes = runs[start][1]
        end = start + 1
        while end < len(runs) and runs[end][1] == nbytes:
            end += 1
        count = end - start
        if count == 1 or nbytes == 0:
            _write_host_runs(out.data_ptr() + offset, count * nbytes, runs[start:end])
        else:
            gather_host_rows(
                [source for source, _ in runs[start:end]],
                nbytes,
                out[offset : offset + count * nbytes],
            )
        offset += count * nbytes
        start = end


def _host_runs(part: HostBytes) -> Optional[List[Tuple[int, int]]]:
    """``(address, size)`` of each contiguous run of ``part`` in order, or None.

    Besides contiguous tensors and arrays, this takes the row views that
    ``contiguous_layer_rows`` borrows from packed snapshot slabs: rows of
    contiguous bytes a fixed stride apart.
    """
    if isinstance(part, torch.Tensor):
        if part.device.type != "cpu" or not part.is_contiguous():
            return None
        return [(part.data_ptr(), part.nbytes)]
    if part.flags.c_contiguous:
        return [(part.ctypes.data, part.nbytes)]
    if part.ndim != 2 or part.strides[1] != part.itemsize or part.strides[0] < 0:
        return None
    base, stride = part.ctypes.data, part.strides[0]
    width = part.shape[1] * part.itemsize
    return [(base + row * stride, width) for row in range(part.shape[0])]


def write_reads(sources, reads, out):
    """Copy collected blocks into ``out`` in read order.

    Published blocks are immutable and the caller holds them, so this may run
    off the store's loop while the store keeps serving other requests.
    """
    if out.dtype != torch.uint8 or out.numel() != sum(read.nbytes for read in reads):
        raise ValueError("Invalid Xavier cross-layer payload size or dtype")
    runs: Optional[List[Tuple[int, int]]] = None
    if out.device.type == "cpu" and out.is_contiguous():
        runs = []
        for blocks in sources:
            for part in [blocks] if isinstance(blocks, np.ndarray) else blocks:
                part_runs = _host_runs(part)
                if part_runs is None:
                    runs = None
                    break
                runs.extend(part_runs)
            if runs is None:
                break
    if runs is not None:
        # TP rows are often strided slices of LMCache pages, and restored
        # layers arrive as row views of packed slabs. Copy the runs straight
        # into the leased buffer in a few large copies: one NumPy copy per
        # layer gives the GIL back each time and, in the busy actor, held
        # restores to about 100 MB/s per leased buffer, while a GIL-holding
        # copy per row serializes the buffers that fill in parallel.
        _gather_host_runs(out, runs)
        return
    offset = 0
    for read, blocks in zip(reads, sources):
        end = offset + read.nbytes
        target = out[offset:end]
        if isinstance(blocks, np.ndarray):
            np.copyto(target.numpy().reshape(blocks.shape), blocks)
        else:
            torch.stack(
                blocks,
                out=target.view(read.dtype).view(len(blocks), *read.block_shape),
            )
        offset = end


def unpack_reads(payload, reads):
    expected = sum(read.nbytes for read in reads)
    if payload.dtype != torch.uint8 or payload.numel() != expected:
        raise ValueError("Invalid Xavier cross-layer payload size or dtype")
    offset = 0
    for read in reads:
        end = offset + read.nbytes
        yield read, payload[offset:end].view(read.dtype).reshape(
            len(read.keys), *read.block_shape
        )
        offset = end
