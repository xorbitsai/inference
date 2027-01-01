# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bounded, leased same-host receive buffers; remote actors use normal RPCs."""

import logging
import mmap
import os
import sys
import tempfile
import uuid
from typing import Optional, Tuple

import torch

from ...local_directory import _boot_id
from .request_transfer import MAX_REQUEST_BYTES, MAX_SHARED_BUFFER_BYTES

_HEADER = 64
logger = logging.getLogger(__name__)


def _reserve(fd: int, size: int) -> None:
    # Fail here with ENOSPC rather than with SIGBUS on a later write when the
    # shared memory filesystem is too small.
    if sys.platform == "linux":
        os.posix_fallocate(fd, 0, size)


class SharedReadBuffer:
    def __init__(self, capacity: int = MAX_REQUEST_BYTES, *, reserve: bool = False):
        if not 0 < capacity <= MAX_SHARED_BUFFER_BYTES:
            raise ValueError("Invalid shared receive capacity")
        self.capacity = capacity
        self.token = uuid.uuid4().bytes
        self._file = tempfile.TemporaryFile(
            dir="/dev/shm", prefix="xinference-xavier-read-"
        )
        try:
            os.ftruncate(self._file.fileno(), _HEADER + capacity)
            if reserve:
                _reserve(self._file.fileno(), _HEADER + capacity)
            self._data = mmap.mmap(self._file.fileno(), _HEADER + capacity)
            self._data[:16] = self.token
            self._data[16] = 1
            self._payload: Optional[torch.Tensor] = torch.frombuffer(
                self._data, dtype=torch.uint8, offset=_HEADER
            )
        except BaseException:
            if hasattr(self, "_data"):
                self._data.close()
            self._file.close()
            raise
        self._lease: Optional[bytes] = None
        self._busy_warned = False

    def metadata(self) -> dict:
        return {
            "boot_id": _boot_id(),
            "path": f"/proc/{os.getpid()}/fd/{self._file.fileno()}",
            "token": self.token,
            "capacity": self.capacity,
        }

    def acquire(self, nbytes: int) -> Optional[Tuple[bytes, torch.Tensor]]:
        if self._lease is not None:
            if not self._busy_warned:
                logger.warning(
                    "Xavier shared receive lease is still held; using tensor RPC. "
                    "A lost read or release reply can keep this lease busy."
                )
                self._busy_warned = True
            return None
        if self._payload is None:
            return None
        if not 0 < nbytes <= self.capacity:
            return None
        self._lease = uuid.uuid4().bytes
        self._data[24:40] = self._lease
        return self._lease, self._payload[:nbytes]

    def release(self, lease: bytes) -> None:
        if lease == self._lease and not self._file.closed:
            self._lease = None
            self._busy_warned = False
            self._data[24:40] = bytes(16)

    def close(self) -> None:
        if not self._file.closed:
            self._data[16] = 0
            self._payload = None
            self._data.close()
            self._file.close()


class LocalReadBuffer:
    @classmethod
    def attach(
        cls, metadata: Optional[dict], *, writable: bool = False
    ) -> Optional["LocalReadBuffer"]:
        if metadata is None:
            return None
        try:
            if metadata["boot_id"] != _boot_id():
                return None
            return cls(metadata, writable=writable)
        except (OSError, ValueError):
            return None

    def __init__(self, metadata: dict, *, writable: bool = False):
        capacity = metadata["capacity"]
        if not 0 < capacity <= MAX_SHARED_BUFFER_BYTES:
            raise ValueError("Invalid shared receive capacity")
        self.capacity = capacity
        self.token = metadata["token"]
        self._path = metadata["path"]
        self._fd = os.open(
            self._path, (os.O_RDWR if writable else os.O_RDONLY) | os.O_CLOEXEC
        )
        try:
            stat = os.fstat(self._fd)
            if stat.st_size != _HEADER + capacity:
                raise ValueError("Shared receive buffer size changed")
            self._identity = (stat.st_dev, stat.st_ino)
            # Private writable views let torch read without a read-only-buffer
            # warning. Consumer writes cannot modify the actor's shared payload.
            # A writable attachment fills the owner's payload on its behalf.
            self._data = mmap.mmap(
                self._fd,
                _HEADER + capacity,
                access=mmap.ACCESS_WRITE if writable else mmap.ACCESS_COPY,
            )
            if self._data[:16] != self.token or not self._data[16]:
                raise ValueError("Shared receive owner changed")
            self._payload: Optional[torch.Tensor] = torch.frombuffer(
                self._data, dtype=torch.uint8, offset=_HEADER
            )
        except BaseException:
            if hasattr(self, "_data"):
                self._data.close()
            os.close(self._fd)
            raise

    def valid(self) -> bool:
        if self._fd < 0:
            return False
        try:
            stat = os.stat(self._path)
        except OSError:
            return False
        return (
            (stat.st_dev, stat.st_ino) == self._identity
            and self._data[:16] == self.token
            and bool(self._data[16])
        )

    def view(self, lease: bytes, nbytes: int) -> torch.Tensor:
        """The leased payload itself: valid only until the owner releases it."""
        if (
            not self.valid()
            or self._data[24:40] != lease
            or not 0 < nbytes <= self.capacity
        ):
            raise RuntimeError("Shared receive lease or owner changed")
        assert self._payload is not None
        return self._payload[:nbytes]

    def copy(self, lease: bytes, nbytes: int, *, pin_memory: bool) -> torch.Tensor:
        payload = self.view(lease, nbytes)
        # The actor can reuse its receive slot immediately after the caller's
        # release RPC. H2D must own an independent pinned allocation first.
        if pin_memory:
            return payload.pin_memory()
        return torch.from_numpy(payload.numpy().copy())

    def close(self) -> None:
        if self._fd >= 0:
            self._payload = None
            # A background upload may still hold a slice after the peer
            # restarts. torch.frombuffer retains the mmap until its last view
            # dies. Explicitly unmapping here would invalidate that slice.
            del self._data
            os.close(self._fd)
            self._fd = -1
