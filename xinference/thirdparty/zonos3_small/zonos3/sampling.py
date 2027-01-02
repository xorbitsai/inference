"""Sampling parameters and the host side of the ``sample`` kernel (``zonos3.kernels.sample``).

* ``Sampling``: per-request parameters. ``AUDIO_DEFAULT`` = (0.75, 80, 0.5, 2.4) are the speech sampling defaults
  (matching production Zonos3-Small); ``TEXT_DEFAULT`` = greedy.
* ``Uniforms``: one CPU ``torch.Generator`` per stream; every step draws ``DRAWS`` = 11 uniforms (10 audio codebooks
  + 1 text id) whatever the stream samples, so a stream's results depend only on its seed, never on the batch.
* ``SamplerInputs``: packs per-row parameters into one pinned host buffer and uploads it with a single copy into
  static device buffers, whose ``[:rows]`` views are the kernel arguments (stable addresses for CUDA graphs).
* ``pack_mask_bits``: text vocabulary masks → the kernel's ``mask_bits`` rows.
* ``recent_push`` (re-exported kernel): after a sampled audio row, shift the slot's 96-row repetition window by one
  and append codebooks 0–5 of the row (codes >= 4096 stored as -1). It reads the ``out`` of ``sample`` on device, so
  it runs inside the same CUDA graph right after the sample launch.
"""

from __future__ import annotations

import ctypes
import secrets
import struct
from dataclasses import dataclass
from typing import Sequence

import torch

from .kernels.sample import AUDIO, MAX_CANDIDATES, PENALTY_CODEBOOKS, SOFTCAP, TEXT, WINDOW, recent_push, sample

__all__ = [
    "Sampling", "AUDIO_DEFAULT", "TEXT_DEFAULT", "Uniforms", "DRAWS", "SamplerInputs", "pack_mask_bits",
    "recent_push", "sample", "softcap", "guided_logits", "sample_audio_row", "sample_audio_batch", "text_logprobs",
    "WINDOW",
    "PENALTY_CODEBOOKS", "MAX_CANDIDATES",
]

DRAWS = AUDIO.columns + TEXT.columns  # uniforms per stream per step


@dataclass(frozen=True, slots=True)
class Sampling:
    """``temperature <= 0`` = arg-max; ``top_k`` 0 = no limit (the kernel caps candidates at 128); ``top_p`` 1 = off;
    ``repetition_penalty`` acts on audio codebooks 0–5 over the last 96 rows; ``seed`` None = random."""

    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        if not self.temperature >= 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not 0 <= self.top_p <= 1:
            raise ValueError(f"top_p must be in [0, 1], got {self.top_p}")
        if not self.repetition_penalty > 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")


AUDIO_DEFAULT = Sampling(temperature=0.75, top_k=80, top_p=0.5, repetition_penalty=2.4)
TEXT_DEFAULT = Sampling(temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0)


class Uniforms:
    """Per-stream uniform stream: ``next()`` returns ``DRAWS`` floats in [0, 1) (float32 values); entries
    ``0..9`` are the audio codebooks' draws, entry 10 the text draw."""

    def __init__(self, seed: int | None = None):
        self.seed = secrets.randbits(63) if seed is None else int(seed)
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(self.seed)

    def next(self) -> list[float]:
        return torch.rand(DRAWS, generator=self._gen, dtype=torch.float32).tolist()

    @staticmethod
    def audio(draw: Sequence[float]) -> Sequence[float]:
        return draw[: AUDIO.columns]

    @staticmethod
    def text(draw: Sequence[float]) -> float:
        return draw[AUDIO.columns]


def pack_mask_bits(masks: Sequence[torch.Tensor]) -> torch.Tensor:
    """bool masks ``[V]`` (True = may be sampled) → ``uint32 [len(masks), ceil(V/32)]`` on the masks' device;
    bit ``i & 31`` of word ``i >> 5`` is id ``i``."""
    m = torch.stack([torch.as_tensor(x, dtype=torch.bool) for x in masks])
    rows, v = m.shape
    words = -(-v // 32)
    padded = torch.zeros(rows, words * 32, dtype=torch.int64, device=m.device)
    padded[:, :v] = m
    w = (padded.view(rows, words, 32) << torch.arange(32, device=m.device)).sum(-1)
    w = torch.where(w >= 1 << 31, w - (1 << 32), w)
    return w.to(torch.int32).view(torch.uint32)


def softcap(logits: torch.Tensor) -> torch.Tensor:
    """The head's soft cap in fp32: ``15·tanh(logit/15)`` (step 1 of the ``sample`` kernel)."""
    return SOFTCAP * torch.tanh(logits.float() / SOFTCAP)


def guided_logits(logits: torch.Tensor, scales: Sequence[float]) -> torch.Tensor:
    """Classifier-free guidance over head logits ``[1 + T, C, V]``: row 0 is the request, rows 1.. its twins (the
    request without one condition each) with guidance ``scales`` (T floats). Returns the soft-capped mix
    ``full + sum_t (scale_t - 1) * (full - twin_t)``, fp32 ``[C, V]``."""
    capped = softcap(logits)
    full = capped[0]
    weights = torch.tensor([float(s) - 1.0 for s in scales], dtype=torch.float32, device=logits.device)
    return full + (weights[:, None, None] * (full[None] - capped[1:])).sum(0)


def sample_audio_row(x: torch.Tensor, sampling: Sampling, u: Sequence[float], force: Sequence[int],
                     allow_eoa: Sequence[bool], recent: torch.Tensor) -> torch.Tensor:
    """One audio row ``i64 [10]`` from soft-capped (or guided) logits ``x`` fp32 ``[10, 4098]``: steps 2-6 of the
    ``sample`` kernel (``kernels/sample.py``) in torch, for rows whose logits are not the head's own. ``recent`` is the
    stream's repetition window ``i32 [96, 6]``; ``u``, ``force`` and ``allow_eoa`` have one entry per codebook."""
    dev = x.device
    c, v = x.shape
    x = x.clone()
    x[:, AUDIO.valid:] = float("-inf")
    allow = torch.as_tensor(list(allow_eoa), dtype=torch.bool, device=dev)
    x[:, AUDIO.eoa] = torch.where(allow, x[:, AUDIO.eoa], torch.full_like(x[:, AUDIO.eoa], float("-inf")))
    window = recent.long().t()                                        # [6, 96]
    seen = torch.zeros(c, v, dtype=torch.bool, device=dev)
    valid = (window >= 0) & (window < AUDIO.eoa)
    seen[:PENALTY_CODEBOOKS].scatter_(1, window.clamp(0, AUDIO.eoa - 1), valid)
    penalty = float(sampling.repetition_penalty)
    x = torch.where(seen, torch.where(x > 0, x / penalty, x * penalty), x)
    forced = torch.as_tensor(list(force), dtype=torch.long, device=dev)
    if sampling.temperature <= 0:
        out = x.argmax(-1)
    else:
        scaled = x / max(float(sampling.temperature), 1e-8)
        values, indices = torch.sort(scaled, dim=-1, descending=True, stable=True)
        values, indices = values[:, :MAX_CANDIDATES], indices[:, :MAX_CANDIDATES]
        k = MAX_CANDIDATES if sampling.top_k <= 0 else min(int(sampling.top_k), MAX_CANDIDATES)
        pos = torch.arange(MAX_CANDIDATES, device=dev)
        probs = torch.softmax(values.masked_fill(pos[None] >= k, float("-inf")), dim=-1)
        probs = probs.masked_fill(probs.cumsum(-1) - probs > float(sampling.top_p), 0.0)
        probs[:, 0] = torch.where(probs.sum(-1) <= 0, torch.ones_like(probs[:, 0]), probs[:, 0])
        target = torch.as_tensor(list(u), dtype=torch.float32, device=dev) * probs.sum(-1)
        hit = (probs.cumsum(-1) > target[:, None]) & (probs > 0)
        first = torch.where(hit, pos, MAX_CANDIDATES).amin(-1)
        last = torch.where(probs > 0, pos, -1).amax(-1)
        out = indices.gather(-1, torch.where(first < MAX_CANDIDATES, first, last)[:, None])[:, 0]
    return torch.where(forced >= 0, forced, out)


def sample_audio_batch(x: torch.Tensor, samplings: Sequence[Sampling], us: Sequence[Sequence[float]],
                       forces: Sequence[Sequence[int]], allow_eoas: Sequence[Sequence[bool]],
                       recents: torch.Tensor) -> torch.Tensor:
    """Batched audio sampling ``i64 [B, 10]`` from soft-capped (or guided) logits ``x`` fp32 ``[B, 10, 4098]``.

    Vectorized equivalent of ``sample_audio_row`` across ``B`` requests: applies valid-range and EOA masks,
    per-request repetition penalty over ``recents`` (``i32 [B, 96, 6]``), top-k/top-p sampling via
    ``torch.topk(..., MAX_CANDIDATES)``, and forced-code overrides in a single GPU pass."""
    dev = x.device
    b, c, v = x.shape
    x = x.clone()
    x[:, :, AUDIO.valid:] = float("-inf")
    allow = torch.as_tensor(list(allow_eoas), dtype=torch.bool, device=dev)          # [B, C]
    x[:, :, AUDIO.eoa] = torch.where(allow, x[:, :, AUDIO.eoa], torch.full_like(x[:, :, AUDIO.eoa], float("-inf")))

    window = recents.long().transpose(1, 2)                                          # [B, 6, 96]
    seen = torch.zeros(b, c, v, dtype=torch.bool, device=dev)
    valid = (window >= 0) & (window < AUDIO.eoa)
    seen[:, :PENALTY_CODEBOOKS].scatter_(2, window.clamp(0, AUDIO.eoa - 1), valid)
    penalties = torch.tensor([float(s.repetition_penalty) for s in samplings], dtype=torch.float32, device=dev)
    p = penalties[:, None, None]
    x = torch.where(seen, torch.where(x > 0, x / p, x * p), x)

    forced = torch.as_tensor(list(forces), dtype=torch.long, device=dev)             # [B, C]
    temps = torch.tensor([float(s.temperature) for s in samplings], dtype=torch.float32, device=dev)
    greedy = temps <= 0
    if bool(greedy.all()):
        return torch.where(forced >= 0, forced, x.argmax(-1))

    scaled = x / temps.clamp_min(1e-8)[:, None, None]
    values, indices = torch.topk(scaled, MAX_CANDIDATES, dim=-1, largest=True, sorted=True)  # [B, C, K]
    ks = torch.tensor(
        [MAX_CANDIDATES if s.top_k <= 0 else min(int(s.top_k), MAX_CANDIDATES) for s in samplings],
        dtype=torch.long, device=dev,
    )
    pos = torch.arange(MAX_CANDIDATES, device=dev)                                   # [K]
    probs = torch.softmax(values.masked_fill(pos[None, None, :] >= ks[:, None, None], float("-inf")), dim=-1)
    top_ps = torch.tensor([float(s.top_p) for s in samplings], dtype=torch.float32, device=dev)
    probs = probs.masked_fill(probs.cumsum(-1) - probs > top_ps[:, None, None], 0.0)
    probs[:, :, 0] = torch.where(probs.sum(-1) <= 0, torch.ones_like(probs[:, :, 0]), probs[:, :, 0])
    target = torch.as_tensor([list(u) for u in us], dtype=torch.float32, device=dev) * probs.sum(-1)
    hit = (probs.cumsum(-1) > target[:, :, None]) & (probs > 0)
    first = torch.where(hit, pos, MAX_CANDIDATES).amin(-1)
    last = torch.where(probs > 0, pos, -1).amax(-1)
    sampled = indices.gather(-1, torch.where(first < MAX_CANDIDATES, first, last)[:, :, None])[:, :, 0]
    if bool(greedy.any()):
        sampled = torch.where(greedy[:, None], x.argmax(-1), sampled)
    return torch.where(forced >= 0, forced, sampled)


def text_logprobs(logits: torch.Tensor, masks: torch.Tensor | None, chosen: Sequence[int],
                  count: int) -> tuple[list[float], list[list[float]], list[list[int]]]:
    """Log-probabilities at temperature 1 of text rows: ``logits [M, V]`` (the head's), ``masks`` bool ``[M, V]`` (True
    = the id may be written) or None. Returns each row's log-probability of its ``chosen`` id, and the ``count``
    likeliest ids' log-probabilities and ids, most likely first."""
    x = softcap(logits)
    if masks is not None:
        x = x.masked_fill(~masks, float("-inf"))
    logp = torch.log_softmax(x, dim=-1)
    picked = logp.gather(1, torch.as_tensor(list(chosen), dtype=torch.long, device=x.device)[:, None])[:, 0]
    if count < 1:
        return picked.tolist(), [[] for _ in chosen], [[] for _ in chosen]
    top, ids = torch.topk(logp, count, dim=-1)
    return picked.tolist(), top.tolist(), ids.tolist()


class SamplerInputs:
    """Static device buffers of one ``sample`` variant for up to ``max_rows`` rows, filled from the host.

    Fields (device tensors, full size ``max_rows``; pass ``[:rows]`` slices): ``force i64[R,C]``, ``u f32[R,C]``,
    ``temperature``, ``top_p``, ``penalty f32[R]``, ``top_k``, ``mask_id``, ``slots i32[R]``, ``allow_eoa u8[R,C]``.
    Usage per step: ``set_audio``/``set_text`` per row, ``upload()`` (one host→device copy on the current stream),
    then ``sample`` (eager or inside a captured graph using the same views). Rows not set since the last upload keep
    their previous values. The pinned staging buffer is reused only after the previous upload completed.
    """

    _FIELDS = (  # name, struct code, torch dtype, per-row count (None = columns); 8-byte fields first
        ("force", "q", torch.int64, None),
        ("u", "f", torch.float32, None),
        ("temperature", "f", torch.float32, 1),
        ("top_p", "f", torch.float32, 1),
        ("penalty", "f", torch.float32, 1),
        ("top_k", "i", torch.int32, 1),
        ("mask_id", "i", torch.int32, 1),
        ("slots", "i", torch.int32, 1),
        ("allow_eoa", "B", torch.uint8, None),
    )

    def __init__(self, kind: str, max_rows: int, device: torch.device | str):
        if kind not in ("audio", "text"):
            raise ValueError(f"kind must be 'audio' or 'text', got {kind!r}")
        self.kind = kind
        self.columns = AUDIO.columns if kind == "audio" else TEXT.columns
        self.max_rows = max_rows
        self.device = torch.device(device)
        self._layout = {}
        off = 0
        for name, code, dtype, count in self._FIELDS:
            n = self.columns if count is None else count
            item = torch.empty((), dtype=dtype).element_size()
            off = -(-off // item) * item
            self._layout[name] = (off, f"<{n}{code}", n * item, dtype, n)
            off += max_rows * n * item
        self.nbytes = -(-off // 16) * 16
        self._host = torch.zeros(self.nbytes, dtype=torch.uint8, pin_memory=True)
        self._dev = torch.zeros(self.nbytes, dtype=torch.uint8, device=self.device)
        self._mv = memoryview((ctypes.c_char * self.nbytes).from_address(self._host.data_ptr())).cast("B")
        for name, (off, _, row_bytes, dtype, n) in self._layout.items():
            view = self._dev[off: off + max_rows * row_bytes].view(dtype)
            per_column = name in ("force", "u", "allow_eoa")
            setattr(self, name, view.view(max_rows, n) if per_column else view)
        self._event = torch.cuda.Event()
        self._in_flight = False

    def _put(self, name: str, row: int, *values) -> None:
        off, fmt, row_bytes, _, _ = self._layout[name]
        struct.pack_into(fmt, self._mv, off + row * row_bytes, *values)

    def _ready(self, row: int) -> None:
        if not 0 <= row < self.max_rows:
            raise IndexError(f"row {row} outside [0, {self.max_rows})")
        if self._in_flight:
            self._event.synchronize()
            self._in_flight = False

    def _params(self, row: int, s: Sampling) -> None:
        self._put("temperature", row, s.temperature)
        self._put("top_k", row, s.top_k)
        self._put("top_p", row, s.top_p)
        self._put("penalty", row, s.repetition_penalty)

    def set_audio(self, row: int, sampling: Sampling, u: Sequence[float], force: Sequence[int],
                  allow_eoa: Sequence[bool], slot: int) -> None:
        """Audio row: ``u`` 10 uniforms, ``force`` 10 ids (-1 = sample), ``allow_eoa`` 10 flags, ``slot`` = the
        stream's repetition-window slot."""
        if self.kind != "audio":
            raise RuntimeError("set_audio on text inputs")
        self._ready(row)
        self._params(row, sampling)
        self._put("u", row, *u)
        self._put("force", row, *(int(f) for f in force))
        self._put("allow_eoa", row, *(1 if a else 0 for a in allow_eoa))
        self._put("slots", row, slot)
        self._put("mask_id", row, -1)

    def set_text(self, row: int, sampling: Sampling, u: float, mask_id: int = -1, force: int = -1) -> None:
        """Text row: ``u`` one uniform, ``mask_id`` row of ``mask_bits`` (-1 = unmasked), ``force`` id (-1 = sample)."""
        if self.kind != "text":
            raise RuntimeError("set_text on audio inputs")
        self._ready(row)
        self._params(row, sampling)
        self._put("u", row, u)
        self._put("force", row, int(force))
        self._put("allow_eoa", row, 0)
        self._put("slots", row, -1)
        self._put("mask_id", row, mask_id)

    def upload(self) -> None:
        """One host→device copy of every field on the current stream."""
        self._dev.copy_(self._host, non_blocking=True)
        self._event.record()
        self._in_flight = True

    def sample(self, logits: torch.Tensor, recent: torch.Tensor, mask_bits: torch.Tensor,
               out: torch.Tensor, *, apply_softcap: bool = True) -> torch.Tensor:
        """``sample`` on the first ``logits.shape[0]`` rows. Audio reads ``recent`` (the slot pool ``i32[S,96,6]``) at
        ``slots`` and ignores ``mask_bits``; text reads ``mask_bits`` rows at ``mask_id`` and ignores ``recent``."""
        m = logits.shape[0]
        return sample(
            logits, self.u[:m], self.temperature[:m], self.top_k[:m], self.top_p[:m], self.penalty[:m], recent,
            self.allow_eoa[:m], self.force[:m], mask_bits, self.mask_id[:m], out,
            recent_slots=self.slots[:m] if self.kind == "audio" else None,
            apply_softcap=apply_softcap,
        )
