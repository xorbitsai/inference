"""Compile and launch conventions shared by every CuTe DSL kernel of the package.

* Kernels are compiled for ``sm_90a`` with TVM-FFI enabled and cached on disk by
  ``quack.cache.jit_cache`` under ``$QUACK_CACHE_DIR`` (default
  ``${XDG_CACHE_HOME:-~/.cache}/zonos3/cute``). Our cache keys carry a hash of
  the kernel sources of this package, so editing a kernel invalidates it.
* The launch stream is the TVM-FFI environment stream, which is torch's current
  stream, so ``torch.cuda.graph`` records every launch.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

_DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "zonos3" / "cute"
os.environ.setdefault("QUACK_CACHE_DIR", str(_DEFAULT_CACHE))

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import quack.cache as _qcache  # noqa: E402
import torch  # noqa: E402
from quack.cache import jit_cache  # noqa: E402
from quack.compile_utils import make_fake_tensor  # noqa: E402

_qcache.CACHE_DIR = os.environ["QUACK_CACHE_DIR"]


def _module_sources(module_name: str) -> list[Path]:
    """Source files a kernel module's compiled code depends on: the module itself, this file, and every
    ``zonos3`` module it references by name (helpers imported from sibling files, vendored packages)."""
    import sys
    import types

    files = {Path(__file__).resolve()}
    module = sys.modules.get(module_name)
    if module is None or getattr(module, "__file__", None) is None:
        return sorted(files)
    own = Path(module.__file__).resolve()
    files.add(own)
    if own.parent.name not in ("kernels",):  # a vendored kernel package: all of its files
        files.update(p.resolve() for p in own.parent.rglob("*.py"))
    for value in vars(module).values():
        if isinstance(value, types.ModuleType):
            name = value.__name__
        else:
            name = getattr(value, "__module__", None)
        if not isinstance(name, str) or not name.startswith("zonos3."):
            continue
        dep = sys.modules.get(name)
        if dep is not None and getattr(dep, "__file__", None):
            path = Path(dep.__file__).resolve()
            files.add(path)
            if path.name == "__init__.py":  # a package (e.g. the vendored delta rule): all of its files
                files.update(p.resolve() for p in path.parent.rglob("*.py"))
    return sorted(files)


@functools.lru_cache(maxsize=None)
def source_hash(module_name: str) -> str:
    h = hashlib.sha256()
    for src in _module_sources(module_name):
        h.update(src.name.encode())
        h.update(src.read_bytes())
    return h.hexdigest()[:16]


def kernel_cache(fn):
    """``quack.cache.jit_cache`` whose key also carries a hash of the sources of ``fn``'s module (and of the
    package modules it uses), so editing one kernel file invalidates only the kernels that depend on it."""

    @functools.wraps(fn)
    def keyed(_source_hash, *args, **kwargs):
        return fn(*args, **kwargs)

    cached = jit_cache(keyed)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        return cached(source_hash(fn.__module__), *args, **kwargs)

    call.cache_info = cached.cache_info
    return call


OPTIONS = "--enable-tvm-ffi --gpu-arch sm_90a"

DTYPES = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
    torch.int8: cutlass.Int8,
    torch.int16: cutlass.Int16,
    torch.int32: cutlass.Int32,
    torch.int64: cutlass.Int64,
    torch.uint8: cutlass.Uint8,
}

compiles = 0
"""Number of kernels compiled (not loaded from the disk cache) by this process."""


def compile(kernel, *args, options: str = OPTIONS):
    """``cute.compile`` with the package options; counts real compilations."""
    global compiles
    compiles += 1
    return cute.compile(kernel, *args, options=options)


def fake(dtype, shape, div: int = 1, leading_dim: int | None = -1):
    """Fake tensor for tensor-free compilation; ``None`` dims become symbolic."""
    shape = tuple(cute.sym_int() if s is None else s for s in shape)
    return make_fake_tensor(dtype, shape, divisibility=div, leading_dim=leading_dim)


def fake_stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
