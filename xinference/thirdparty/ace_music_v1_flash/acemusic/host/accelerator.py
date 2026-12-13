"""Let Moore Threads GPUs (MUSA) follow this project's CUDA code path.

PyTorch's MUSA build registers the ``musa`` device only when ``torch_musa`` is imported,
and ``torchada`` then redirects ``torch.cuda`` and ``torch.device("cuda")`` onto that
device. Both imports must happen before the first ``import torch`` in the process: once
torch is loaded, the CUDA module cannot be redirected any more. A plain PyTorch worker
therefore calls :func:`enable_gpu_compatibility` at the top of its own module, before any
module that imports torch.

The vLLM worker does not: vLLM's MUSA build activates the device through its own platform
plugin, and it is the authority on ``torch.cuda`` in that process.

On a machine without ``torch_musa`` both imports are skipped and nothing changes: the
ordinary CUDA, ROCm, MPS and CPU paths keep their behavior. On a machine with the package
but no usable MUSA device, the layer is not loaded either, and the worker falls back to
the CPU as it does without a CUDA GPU.

``torchada`` deliberately leaves ``torch.cuda.is_available()`` reporting False on MUSA so
downstream code can detect the platform. This is a CUDA-only code base, so the bootstrap
sets ``TORCHADA_FORCE_CUDA_AVAILABLE=1`` (its documented switch for CUDA-only projects)
and the existing ``torch.cuda`` checks, device selection and memory budgets run unchanged.
"""

from importlib.util import find_spec
import os
import sys


#: ``torch.device.type`` values that name a GPU this project renders on: PyTorch's CUDA
#: spelling (which also covers ROCm) and Moore Threads' MUSA spelling.
GPU_DEVICE_TYPES = ("cuda", "musa")


def is_gpu_type(kind: str) -> bool:
    """Whether a ``torch.device.type`` string names a GPU this project runs on.

    ``torchada`` normalizes ``torch.device("cuda")`` to type ``"musa"`` on a MUSA build,
    so code that branches on ``"cuda"`` must ask this instead. The helper imports nothing
    from torch and is safe to call before the framework is loaded.
    """
    return kind in GPU_DEVICE_TYPES


def enable_gpu_compatibility() -> bool:
    """Load the MUSA compatibility layer when it is installed, before ``import torch``.

    Returns whether the layer was loaded. Call it at the top of an inference entry point,
    before any module that imports torch. Calling it again is harmless, and when torch is
    already loaded it does nothing (the CUDA module can no longer be redirected).
    """
    if "torch" in sys.modules:
        # Too late to redirect torch.cuda; importing the layer now would only half-apply it.
        return False
    if _find_spec("torch_musa") is None:
        # Not a Moore Threads machine: leave every other device path untouched.
        return False
    try:
        import torch_musa  # noqa: F401  (registers torch.musa before torch is imported)
    except Exception:
        # Installed but unusable here (no driver, wrong build): keep the CPU/CUDA path.
        return False
    import torch

    if not torch.musa.is_available():
        # A MUSA build without a usable device; do not redirect torch.cuda to it.
        return False
    if _find_spec("torchada") is None:
        return False
    # This code base uses torch.cuda.* throughout, so ask TorchAda to answer as it does on
    # CUDA. Set before the import because TorchAda reads the switch while patching.
    os.environ.setdefault("TORCHADA_FORCE_CUDA_AVAILABLE", "1")
    try:
        import torchada  # noqa: F401  (redirects torch.cuda and torch.device before use)
    except Exception:
        return False
    allow_transformers_musa_kernels()
    return True


#: Kernel packages whose MUSA support this project relies on. Transformers only calls an
#: installed package on a device it lists for that package, so a Moore Threads card needs
#: ``musa`` added; the packages themselves work there (causal_conv1d builds for MUSA, and
#: flash-linear-attention's Triton kernels compile for it).
MUSA_KERNEL_PACKAGES = ("causal_conv1d", "fla")


def allow_transformers_musa_kernels() -> bool:
    """Let Transformers dispatch its Qwen3.5 GDN kernels to MUSA inputs.

    ``transformers/integrations/hub_kernels.py`` wraps ``causal_conv1d_fn`` and
    ``chunk_gated_delta_rule`` and falls back to a reference PyTorch path whenever the
    inputs' ``device.type`` is absent from ``_PACKAGE_SUPPORTED_DEVICES`` (which lists only
    ``cuda`` and a few other accelerators). The wrapper reads that list once, when the
    model module is imported, so this must run before ``transformers.models.qwen3_5``.
    Without torch_musa nothing changes; a different Transformers layout is skipped.
    """
    if "musa" not in GPU_DEVICE_TYPES:  # pragma: no cover - kept next to GPU_DEVICE_TYPES
        return False
    try:
        from transformers.integrations import hub_kernels
    except Exception:
        # Transformers is not installed, or has no such module: nothing to enable.
        return False
    supported = getattr(hub_kernels, "_PACKAGE_SUPPORTED_DEVICES", None)
    if not isinstance(supported, dict):
        return False
    changed = False
    for package in MUSA_KERNEL_PACKAGES:
        devices = supported.get(package)
        if isinstance(devices, tuple) and "musa" not in devices:
            supported[package] = (*devices, "musa")
            changed = True
    return changed


def _find_spec(name: str):
    """``find_spec`` that treats a broken package as absent instead of raising."""
    try:
        return find_spec(name)
    except (ImportError, ValueError):
        return None
