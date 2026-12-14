"""Weight-only quantization of the two text encoders, at a policy measured on this model.

Each encoder tower holds 950 MiB and its embedding table another 485 MiB, so the pair is
2870 MiB of the DiT's 5640 MiB - more than the DiT body itself. The encoders run once per
song, so their weights are the cheapest memory in the pipeline to trade against fidelity.

Two libraries were tried on an RX 9060 XT (ROCm 7.16, torch 2.14). torchao's weight-only path
is unusable here: ``Int8WeightOnlyConfig`` reported an unchanged 7.00 MiB for a 7 MiB layer
and an SNR of -3 dB, and ``Int4WeightOnlyConfig`` needs ``mslk``, which is a Metal library.
bitsandbytes reproduces the same layer at 40 dB (int8) and 21 dB (nf4), so it is the backend.

The policy quantizes every Linear in the tower whose shape the block size divides - 126 of the
tower's 150 at 8 bits, all 150 at 4. Leaving the attention projections out, as an earlier
version did, costs 42 MiB per tower at 8 bits and 63 MiB at 4 without buying measurable
fidelity: the token cosine moves in the third decimal and the latent the sampler produces does
not move at all.

One tower, bfloat16 950.1 MiB, measured on the real prompt and lyric of two shipped examples
(the tokens a song actually feeds the encoders, not a synthetic length): mean cosine of the
encoded tokens against the same tower in bfloat16.

==========  =========  =========  ====================  ====================
bits        tower      saved      prompt 01 / 03         lyric 01 / 03
==========  =========  =========  ====================  ====================
0 (kept)    950.1 MiB  -          -                     -
8           560.1 MiB  390.0 MiB  0.996660 / 0.996614    0.999993 / 0.999991
**4**       **239.1 MiB**  **711.0 MiB**  **0.970387 / 0.967944**  **0.997516 / 0.997532**
==========  =========  =========  ====================  ====================

4 bits is the default, for two reasons that both point the same way. It packs fewer bytes
(239 MiB against 560) and - because nf4 leaves activations in bfloat16 - it is the width with
no failure mode, which is what lets it quantize ``mlp.down_proj`` as well.

Worst single token, same runs, all of them in the prompt tower: 0.9789 and 0.9725 at 8 bits,
0.8799 and 0.8482 at 4; the lyric tower stays above 0.9971 at both. A long lyric is easier than
a short prompt because the error averages over more tokens.

The per-token loss does not survive the sampler, which is what justifies being this aggressive.
From an identical seed on the same 768-frame window, the latent keeps a 0.999975 mean cosine at
8 bits with the worst frame at 0.9981, and 0.999854 at 4 with the worst frame at 0.9876;
relative error 0.7% and 1.7%. The condition reaches the DiT only through cross-attention, which
averages it, so the token cosine above is a pessimistic view of what the song hears.

``mlp.down_proj`` is the exception at 8 bits, which is why 4 is the default. bitsandbytes' int8
path (LLM.int8) also quantizes the *activations*, and the MLP's intermediate product reaches a
row absmax of 22 400 on a 617-token lyric where every other projection stays at or below 73.
The int8 GEMM returns NaN on 610 of that input's 628 rows, and the caller cannot avoid it: the
same layer alone is finite with the default outlier threshold and NaN with ``threshold = 0``, so
the fault is in the kernel rather than in the scales - and it is silent, the tower returns a NaN
condition instead of raising. nf4 does not quantize activations at all (``gemm_4bit``
dequantizes the weight and multiplies in bfloat16), so it has no activation-dependent failure
mode and quantizes ``down_proj`` along with everything else. Both encoders stay finite at either
width for lyrics up to the 2048-token limit; ``dit.py`` checks the result and raises rather than
sampling from it.

The embedding table is not quantized at any width: it stays in host memory and each lookup
uploads only the rows a prompt uses (``dit.py``), which frees 485 MiB per encoder for free.

Measured on the DiT as a whole, tables on the host in every mode: 4749.9 MiB loaded and a
5051.3 MiB peak for a 768-frame window in bfloat16, 4001.0 / 4297.4 at 8 bits, 3329.5 / 3629.5
at 4 bits. Against the 5640 MiB the DiT used to allocate with the tables on the card and the
encoders in bfloat16, the two changes together free 1639 MiB at 8 bits and 2311 MiB at 4.
"""

import os

import torch
from torch import nn

from ...host.logging_setup import get_logger

log = get_logger("dit")

# The widths a caller may request, and the default.
WIDTHS = (0, 4, 8)
DEFAULT_BITS = 4


def requested_bits():
    """The width ``ACEMUSIC_ENCODER_BITS`` asks for: 4 by default, 0 to keep bfloat16.

    8 is offered too. It costs 321 MiB more per tower and buys a token cosine in the third
    decimal that the sampler does not pass on; the module docstring has the numbers.
    """
    raw = os.environ.get("ACEMUSIC_ENCODER_BITS")
    if raw is None or raw.strip() == "":
        return DEFAULT_BITS
    try:
        value = int(raw)
    except ValueError:
        log.warning("ACEMUSIC_ENCODER_BITS={} is not a number; the encoders stay at {} bits", raw, DEFAULT_BITS)
        return DEFAULT_BITS
    if value not in WIDTHS:
        log.warning(
            "ACEMUSIC_ENCODER_BITS={} is not one of {}; the encoders stay at {} bits", value, WIDTHS, DEFAULT_BITS
        )
        return DEFAULT_BITS
    return value


def keep_wide(name, bits=DEFAULT_BITS):
    """Whether this Linear keeps its bfloat16 weights.

    Only ``mlp.down_proj`` at 8 bits, for the reason the module docstring gives: the int8 path
    quantizes activations, and that layer's activation is large enough that the GEMM returns
    NaN. At the default 4 bits nothing is kept wide, because nf4 leaves activations in
    bfloat16.
    """
    return bits == 8 and name.endswith("down_proj")


def eligible(module):
    """Whether a Linear can be quantized at all.

    bitsandbytes packs 64 values per block, and llama-quant.cpp likewise leaves a tensor whose
    row length the block size cannot divide at its source precision.
    """
    return isinstance(module, nn.Linear) and module.in_features % 64 == 0 and module.out_features % 64 == 0


def available():
    """Whether the quantization backend can be imported."""
    try:
        import bitsandbytes  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def quantize(tower, bits=DEFAULT_BITS):
    """Replace the tower's eligible Linear layers with weight-only quantized ones.

    ``bits`` is 8 or 4. Returns the number of layers replaced. The caller must run one
    forward pass before reading the tower's size: bitsandbytes packs the weights on first use.
    """
    import bitsandbytes as bnb

    replaced = 0
    for name, module in list(tower.named_modules()):
        if not eligible(module) or keep_wide(name, bits):
            continue
        bias = module.bias is not None
        if bits == 4:
            new = bnb.nn.Linear4bit(
                module.in_features, module.out_features, bias=bias, quant_type="nf4", compute_dtype=torch.bfloat16
            )
            new.weight = bnb.nn.Params4bit(module.weight.data.clone(), requires_grad=False, quant_type="nf4")
        else:
            new = bnb.nn.Linear8bitLt(module.in_features, module.out_features, bias=bias, has_fp16_weights=False)
            new.weight = bnb.nn.Int8Params(module.weight.data.clone(), requires_grad=False, has_fp16_weights=False)
        if bias:
            new.bias = nn.Parameter(module.bias.data.clone(), requires_grad=False)
        tower.set_submodule(name, new.to(module.weight.device))
        replaced += 1
    return replaced
