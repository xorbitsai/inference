"""Make the CUDA compiler's builtins visible to Humming's compiler subprocess."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def expose_nvrtc_builtins(quantization):
    """Return a worker-owned directory containing only the matching NVRTC builtins."""
    if sys.platform != "linux" or quantization != "compressed-tensors":
        return None
    try:
        from humming.utils.nvrtc import get_nvrtc_library_path
        compiler = get_nvrtc_library_path()
    except (ImportError, OSError, RuntimeError):
        # Other compressed-tensors kernels can run without Humming or a local toolkit.
        return None
    if not compiler:
        return None
    directory = Path(compiler).resolve().parent
    libraries = [path for path in directory.glob("libnvrtc-builtins.so*") if path.is_file()]
    if not libraries:
        return None

    # Adding all of CUDA's lib64 could change the runtime libraries loaded by PyTorch.
    # Keep the SONAME symlinks alongside the versioned filenames for NVRTC's dlopen.
    scratch = TemporaryDirectory(prefix="acemusic-nvrtc-")
    for library in libraries:
        (Path(scratch.name) / library.name).symlink_to(library.resolve())
    previous = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (scratch.name, previous)))
    return scratch
