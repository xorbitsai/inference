# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""SGLang Runtime startup helpers."""

import os
import socket
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Iterator

from filelock import FileLock, Timeout
from xoscar.utils import get_next_port

from ....constants import XINFERENCE_HOME

_RUNTIME_START_LOCK = threading.Lock()


def prepare_jit_cache() -> None:
    # SGLang compares resolved dependencies against its unresolved staging path.
    cache_dir = os.environ.get("SGLANG_JIT_CACHE_DIR") or "~/.cache/sglang/jit"
    os.environ["SGLANG_JIT_CACHE_DIR"] = os.path.realpath(os.path.expanduser(cache_dir))


@contextmanager
def reserve_runtime_port() -> Iterator[int]:
    """Keep a default HTTP port reserved across worker replica processes."""
    for _ in range(10):
        port = get_next_port()
        # Runtime scans for a port from the requested port up to 40000.
        if port >= 40000:
            continue
        lock = FileLock(
            str(Path(XINFERENCE_HOME) / "sglang-ports" / f"{port}.lock"),
            preserve_lock_file=True,
        )
        try:
            lock.acquire(timeout=0)
        except Timeout:
            continue
        try:
            # A previous holder may have started its server after get_next_port.
            with socket.socket() as probe:
                try:
                    probe.bind(("0.0.0.0", port))
                except OSError:
                    continue
            yield port
            return
        finally:
            lock.release()
    raise ValueError("Failed to find a port for sglang")


def create_runtime(runtime_class, **config):
    prepare_jit_cache()
    api_key = config.get("api_key")
    if not api_key:
        return runtime_class(**config)

    from sglang.lang.backend import runtime_endpoint

    # SGLang 0.5.21 passes api_key to the HTTP server but constructs its
    # RuntimeEndpoint without it. Scope the credential bridge to this startup
    # in the model process; restore the SDK class even when startup fails.
    with _RUNTIME_START_LOCK:
        original = runtime_endpoint.RuntimeEndpoint

        @wraps(original)
        def authenticated_endpoint(*args, **kwargs):
            if len(args) < 2:
                kwargs.setdefault("api_key", api_key)
            return original(*args, **kwargs)

        runtime_endpoint.RuntimeEndpoint = authenticated_endpoint
        try:
            return runtime_class(**config)
        finally:
            runtime_endpoint.RuntimeEndpoint = original
