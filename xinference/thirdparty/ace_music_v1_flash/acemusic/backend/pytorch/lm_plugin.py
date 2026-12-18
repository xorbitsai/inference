"""Register the Flash architecture in the frontend and in vLLM's spawned workers."""

import os
from pathlib import Path
import sys

PACKAGE = __package__
AMD_ARCHITECTURE = "AceAmdFlashLoop"
NATIVE_ARCHITECTURE = "AceNativeFlashLoop2"


# Schemes whose minimum capability is a CUDA number that a MUSA card's own arch number never
# reaches. The fp8 ones cover the released ``lm-fp8``/``lm-mxfp8`` checkpoints and the weights-only
# fallback, the int8 one ``lm-int8``.
MUSA_LOWERED_SCHEMES = (
    "CompressedTensorsW8A8Fp8",
    "CompressedTensorsW8A16Fp8",
    "CompressedTensorsW8A8Int8",
)
# Weight-only 4-bit checkpoints (``lm-int4``, pack-quantized group int4 with zero points) reach
# whichever kernel the platform lists; on MUSA that is the Triton W4A16 one, whose own minimum is
# zero because Triton checks the device itself, so only the scheme's Turing number stands in the
# way. The FP4 schemes keep theirs: this build has no 4-bit FP4 kernels.
MUSA_LOWERED_W4_SCHEMES = ("CompressedTensorsWNA16",)


def _musa_w4a16_kernel_covers_int4():
    """Whether the W4A16 kernel the MUSA platform lists can run a group int4 checkpoint.

    Both zero-point forms have to be there: ``lm-int4`` stores asymmetric weights (``uint4``
    with explicit zeros), while an older symmetric export stores ``uint4b8`` and no zeros.
    """
    try:
        from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
            TRITON_W4A16_SUPPORTED_QUANT_TYPES,
        )
        from vllm.scalar_type import scalar_types
    except ImportError:
        return False
    supported = set(TRITON_W4A16_SUPPORTED_QUANT_TYPES)
    return {scalar_types.uint4, scalar_types.uint4b8}.issubset(supported)


def allow_musa_quantization():
    """Let a compressed-tensors checkpoint reach the quantized kernels this build actually has.

    vLLM compares a checkpoint's minimum capability, a CUDA number (75 for Turing and up, 89 for
    FP8), with the device's; Moore Threads' cards report their own arch there (31 on an MTT
    S5000, torchada's ``mp_31``), so the check refuses the checkpoint before the scheme is even
    chosen. The kernels are not missing: the platform's build registers MUSA ``scaled_mm`` FP8
    linear kernels and lists the Triton W4A16 one for 4-bit weights, and its FP8 hardware is
    what ``supports_fp8()`` reports. Each scheme class carries its own minimum and the scheme
    choice reads the same class, so lowering it there keeps the choice and its final check in
    agreement — and the checkpoint runs quantized instead of being dequantized to BF16, which is
    the memory the quantized checkpoint is loaded to save.

    Each group is lowered only where its kernel exists, so a card or build without FP8 arithmetic
    keeps the FP8 schemes and a build without the W4A16 kernel keeps the 4-bit one. Returns
    whether anything was changed.
    """
    from vllm.platforms import current_platform

    # Only vLLM's MUSA build defines is_musa(). On CUDA and ROCm, current_platform answers the
    # unknown attribute with None (and a warning) rather than raising AttributeError.
    is_musa = getattr(current_platform, "is_musa", None)
    if not callable(is_musa) or not is_musa():
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    number = capability.to_int()

    lowered = []
    supports_fp8 = getattr(current_platform, "supports_fp8", None)
    if supports_fp8 is not None and supports_fp8():
        lowered.extend(MUSA_LOWERED_SCHEMES)
    if _musa_w4a16_kernel_covers_int4():
        lowered.extend(MUSA_LOWERED_W4_SCHEMES)
    if not lowered:
        return False

    try:
        from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors, schemes
    except ImportError:  # A build without the compressed-tensors package loads no such checkpoint.
        return False

    compressed_tensors.CompressedTensorsConfig.get_min_capability = classmethod(lambda cls: number)
    for name in lowered:
        scheme = getattr(schemes, name, None)
        if scheme is not None:
            scheme.get_min_capability = classmethod(lambda cls, value=number: value)
    return True


def register():
    """vLLM general plugin entry point. Model classes are imported on demand."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(AMD_ARCHITECTURE, f"{PACKAGE}.lm_loop_rocm:AceAmdFlashLoop2")
    ModelRegistry.register_model(NATIVE_ARCHITECTURE, f"{PACKAGE}.lm_loop_native:AceNativeFlashLoop2")
    # Every vLLM process that builds or loads the model runs this entry point, so a
    # platform-level quantization gate is lifted where the model is actually built.
    allow_musa_quantization()


def enable_plugin():
    """Make the packaged entry point visible to vLLM, including subprocesses."""
    plugins = str(Path(__file__).with_name("vllm_plugins"))
    if plugins not in sys.path:
        sys.path.insert(0, plugins)
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if plugins not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([plugins, *filter(None, paths)])
    if "VLLM_PLUGINS" in os.environ:
        allowed = os.environ["VLLM_PLUGINS"].split(",")
        if "acemusic_loop" not in allowed:
            os.environ["VLLM_PLUGINS"] = ",".join([*filter(None, allowed), "acemusic_loop"])
