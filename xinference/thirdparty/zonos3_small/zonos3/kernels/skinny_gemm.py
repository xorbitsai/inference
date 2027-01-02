# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored from vLLM 0.32.0: vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py; changes: stream taken
# from the TVM-FFI environment (torch's current stream), PDL always on, warm-up registry removed, compilation
# through quack.cache.jit_cache (on-disk cache), optional preallocated output.

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import common


@dataclass(frozen=True, slots=True)
class SkinnyGemmConfig:
    num_rows: int
    block_size: int
    outputs_per_block: int
    k_unroll: int = 1
    vector_width: int = 8
    static_k: int | None = None


def row_stride_ok(a: torch.Tensor, config: SkinnyGemmConfig) -> bool:
    """Whether the vectorized A loads stay aligned for a row-major ``a``.

    The kernel reads A through its layout, so column slices of a wider buffer
    are supported without a copy.
    """
    vector_bytes = config.vector_width * a.element_size()
    return (
        a.stride(1) == 1
        and a.stride(0) % config.vector_width == 0
        and a.data_ptr() % vector_bytes == 0
    )


@common.kernel_cache
def _compile(dtype, config: SkinnyGemmConfig, has_residual: bool):
    import cutlass.cute as cute

    from ._skinny_gemm import CuteSkinnyGemm

    element_type = common.DTYPES[dtype]
    n = cute.sym_int(divisibility=config.outputs_per_block)
    k = (
        config.static_k
        if config.static_k is not None
        else cute.sym_int(divisibility=config.block_size * config.vector_width)
    )
    a = common.make_fake_tensor(element_type, (config.num_rows, k), divisibility=config.vector_width)
    b = common.make_fake_tensor(element_type, (n, k), divisibility=config.vector_width)
    c = common.make_fake_tensor(element_type, (config.num_rows, n), divisibility=1)
    residual = common.make_fake_tensor(element_type, (config.num_rows, n), divisibility=1)
    kernel = CuteSkinnyGemm(
        element_type=element_type,
        num_rows=config.num_rows,
        block_size=config.block_size,
        outputs_per_block=config.outputs_per_block,
        vector_width=config.vector_width,
        k_unroll=config.k_unroll,
        has_residual=has_residual,
        use_pdl=True,
        static_k=config.static_k,
    )
    return common.compile(
        kernel, a, b, residual, c, common.fake_stream(),
        options=common.OPTIONS + " --ptxas-options -maxrregcount=64",
    )


class ShapeDynamicSkinnyGemm:
    @staticmethod
    def _config(m: int, n: int, k: int) -> SkinnyGemmConfig:
        num_rows = m
        wide_block = 224
        if m == 1 and k >= 7168 and k % (wide_block * 8) == 0:
            if n % 3 == 0:
                k_unroll = 2 if n <= 2304 else 4
                return SkinnyGemmConfig(num_rows, wide_block, 3, k_unroll)
            if 2304 < n < 4096 and n % 2 == 0:
                return SkinnyGemmConfig(num_rows, wide_block, 2, k_unroll=4)

        if k <= 2048 or k % (128 * 8) != 0:
            outputs_per_block = 2 if k <= 2048 else 4
            if n % outputs_per_block:
                outputs_per_block = 1
            if k % (64 * 8) == 0:
                return SkinnyGemmConfig(num_rows, 64, outputs_per_block, 2)
            if k % (32 * 8) == 0:
                return SkinnyGemmConfig(num_rows, 32, outputs_per_block, 2)
            return SkinnyGemmConfig(num_rows, 32, outputs_per_block, 2, vector_width=4)

        block_size = 64 if 4096 <= n < 8192 else 128
        outputs_per_block = 1 if m == 1 and n <= 2304 else 2
        if n % outputs_per_block:
            outputs_per_block = 1
        k_unroll = 2 if n <= 2304 or n >= 16384 else 1
        return SkinnyGemmConfig(
            num_rows,
            block_size,
            outputs_per_block,
            k_unroll=k_unroll,
        )

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        config: SkinnyGemmConfig | None = None,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if a.dim() != 2 or b.dim() != 2:
            raise ValueError("a and b must be 2D tensors")
        if a.dtype not in (torch.bfloat16, torch.float16) or b.dtype != a.dtype:
            raise ValueError("a and b must have the same BF16 or FP16 dtype")
        if not a.is_cuda or not b.is_cuda or a.device != b.device:
            raise ValueError("a and b must be CUDA tensors on the same device")
        if not b.is_contiguous():
            raise ValueError("b must be contiguous")
        if a.shape[1] != b.shape[1]:
            raise ValueError("a and b must have matching K dimensions")
        if not 1 <= a.shape[0] <= 16:
            raise ValueError("shape-dynamic skinny GEMM requires 1 <= M <= 16")
        if residual is not None:
            if residual.dim() != 2 or residual.shape != (a.shape[0], b.shape[0]):
                raise ValueError("residual must have shape (M, N)")
            if residual.dtype != a.dtype:
                raise ValueError("residual must have the same dtype as a and b")
            if residual.device != a.device or not residual.is_cuda:
                raise ValueError("residual must be on the same CUDA device")
            if not residual.is_contiguous():
                raise ValueError("residual must be contiguous")

        config = config or self._config(a.shape[0], b.shape[0], a.shape[1])
        if config.num_rows != a.shape[0]:
            raise ValueError("config num_rows must match M")
        if b.shape[0] % config.outputs_per_block != 0:
            raise ValueError("N must be divisible by outputs_per_block")
        if a.shape[1] % (config.block_size * config.vector_width) != 0:
            raise ValueError(
                "K must be divisible by block_size * vector_width for this config"
            )
        if config.static_k is not None and a.shape[1] != config.static_k:
            raise ValueError("input K must match config static_k")
        if not row_stride_ok(a, config):
            raise ValueError("a must be row-major with vector_width-aligned rows")
        if out is None:
            out = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
        residual_arg = out if residual is None else residual
        _compile(a.dtype, config, residual is not None)(a, b, residual_arg, out)
        return out


shape_dynamic_skinny_gemm = ShapeDynamicSkinnyGemm()
