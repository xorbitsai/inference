"""``linear(x, w, residual, out)``: ``x @ wᵀ (+ residual)`` dispatched per ``(N, K, M)``.

``tuning.json["gemm"]["<N>x<K>"]["<M>"]`` holds ``["skinny", block_size, outputs_per_block, k_unroll,
vector_width]`` (vendored skinny GEMM) or ``["quack"]`` (``quack.gemm_interface`` ``GemmSm90``).
Shapes without an entry use the skinny kernel with its own ``_config`` for ``M ≤ 4`` and quack above;
``M > 16`` always goes to quack.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from quack.gemm_interface import gemm, gemm_add

from .skinny_gemm import ShapeDynamicSkinnyGemm, SkinnyGemmConfig, shape_dynamic_skinny_gemm

SKINNY_MAX_ROWS = 16
DEFAULT_SKINNY_ROWS = 4

TUNING: dict = json.loads((Path(__file__).with_name("tuning.json")).read_text())

_QUACK = object()


def _quack_ok(n: int) -> bool:
    """quack's GemmSm90 needs 16-byte aligned rows of ``out``/``residual`` (the audio head, N = 40980, has not)."""
    return n % 8 == 0


def _parse(table: dict) -> dict[tuple[int, int, int], SkinnyGemmConfig | object]:
    plan = {}
    for nk, rows in table.items():
        n, k = (int(s) for s in nk.split("x"))
        for m, entry in rows.items():
            m = int(m)
            if entry[0] == "quack" or m > SKINNY_MAX_ROWS:
                if _quack_ok(n):  # otherwise the default (16-row skinny chunks) applies
                    plan[n, k, m] = _QUACK
            elif entry[0] == "skinny":
                block_size, outputs_per_block, k_unroll, vector_width = entry[1:]
                plan[n, k, m] = SkinnyGemmConfig(m, block_size, outputs_per_block, k_unroll, vector_width)
            else:
                raise ValueError(f"tuning.json: unknown gemm entry {entry!r} for {nk} M={m}")
    return plan


_PLAN = _parse(TUNING["gemm"])


def set_gemm_table(table: dict) -> None:
    """Replace the GEMM plan (``tools/bench.py`` and tests); same format as ``tuning.json["gemm"]``."""
    global _PLAN
    _PLAN = _parse(table)
    TUNING["gemm"] = table


def plan(m: int, n: int, k: int) -> SkinnyGemmConfig | None:
    """Skinny config for this shape, or None for quack. Rows above 16 on a shape quack cannot take run
    the skinny kernel in 16-row chunks; the returned config is then that of a 16-row chunk."""
    key = (n, k, m)
    choice = _PLAN.get(key)
    if choice is None:
        if not _quack_ok(n):
            choice = ShapeDynamicSkinnyGemm._config(min(m, SKINNY_MAX_ROWS), n, k)
        elif m <= DEFAULT_SKINNY_ROWS:
            choice = ShapeDynamicSkinnyGemm._config(m, n, k)
        else:
            choice = _QUACK
        _PLAN[key] = choice
    return None if choice is _QUACK else choice


def linear(x: torch.Tensor, w: torch.Tensor, residual: torch.Tensor | None = None,
           out: torch.Tensor | None = None) -> torch.Tensor:
    """``out = x @ wᵀ (+ residual)``; bf16 ``x [M, K]``, ``w [N, K]``, ``residual``/``out [M, N]``."""
    m, k = x.shape
    n = w.shape[0]
    assert x.dtype == w.dtype == torch.bfloat16 and w.shape[1] == k
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    config = plan(m, n, k)
    if config is None:
        if residual is None:
            return gemm(x, w.mT, out=out, tuned=False)
        return gemm_add(x, w.mT, residual, out=out, tuned=False)
    if config.num_rows == m:
        return shape_dynamic_skinny_gemm(x, w, config, residual, out)
    for r in range(0, m, SKINNY_MAX_ROWS):
        rows = slice(r, min(r + SKINNY_MAX_ROWS, m))
        size = rows.stop - r
        chunk = config if size == config.num_rows else plan(size, n, k)
        shape_dynamic_skinny_gemm(x[rows], w, chunk, None if residual is None else residual[rows], out[rows])
    return out
