"""Absolute music-token, latent and PCM coordinates of a streamed song."""

from dataclasses import dataclass

import numpy as np

FRAME_RATE = 25
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
CODEC_TAIL = 480
CONTEXT = 256
HOP = 512
WINDOW_FRAMES = CONTEXT + HOP


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    overlap: int
    redo: int
    final: bool

    @property
    def locked(self) -> int:
        return self.overlap - self.redo

    @property
    def stable_pcm_end(self) -> int:
        """Absolute sample boundary safe to publish before the next window arrives."""
        stable_frames = self.end if self.final else max(0, self.end - CONTEXT)
        return stable_frames * SAMPLES_PER_FRAME


class Timeline:
    """Submit stable PCM once while retaining the next window's editable tail."""

    def __init__(self, redo: int = 16, *, fixed_window: bool = False):
        if redo not in (12, 16, 32):
            raise ValueError("redo must be 12, 16 or 32 frames")
        self.redo = redo
        self.fixed_window = fixed_window
        self.latent = np.empty((0, 128), np.float32)
        # The first playable packet can arrive before the complete window is accepted.
        self.first_packet_latent = np.empty((0, 128), np.float32)
        self.committed = 0
        self.pending = np.empty((0, 2), np.float32)
        self.retake = False

    def next_window(self, available: int, closed: bool) -> Window | None:
        """Wait for the exact window unless the source reached its end."""
        previous = len(self.latent)
        if available <= previous:
            return None
        overlap = min(previous, CONTEXT)
        if self.fixed_window:
            target = previous - overlap + WINDOW_FRAMES
        else:
            target = previous + HOP if previous or self.retake else CONTEXT
        if not closed and available < target:
            return None
        end = min(available, target)
        redo = min(overlap, self.redo) if not self.retake else 0
        return Window(previous - overlap, end, overlap, redo, closed and end == available)

    def reference(self, window: Window) -> np.ndarray:
        """Copy the previous overlap so the caller can safely reuse its tensors."""
        return self.latent[window.start : window.start + window.overlap].copy()

    def accept(
        self, window: Window, latent: np.ndarray, pcm: np.ndarray, *, pcm_start: int = 0, codec_tail: int = CODEC_TAIL
    ) -> tuple[int, np.ndarray]:
        """Blend editable PCM at absolute positions and publish the stable prefix."""
        if len(self.latent) != window.start + window.overlap:
            raise ValueError("stale DiT window")
        length = window.end - window.start
        expected = length * SAMPLES_PER_FRAME - codec_tail
        if (
            codec_tail not in (0, CODEC_TAIL)
            or not 0 <= pcm_start <= expected
            or latent.shape != (length, 128)
            or pcm.shape != (expected - pcm_start, 2)
        ):
            raise ValueError("invalid latent or decoded sample range")
        if not np.isfinite(latent).all() or not np.isfinite(pcm).all():
            raise ValueError("non-finite latent or PCM")
        if not np.array_equal(latent[: window.locked], self.reference(window)[: window.locked]):
            raise ValueError("locked prefix changed")
        offset = self.committed - window.start * SAMPLES_PER_FRAME - pcm_start
        if not 0 <= offset <= len(pcm):
            raise ValueError("decoded window does not cover next PCM sample")
        continuation = pcm[offset:].astype(np.float32, copy=True)
        # The previous window holds its whole acoustic overlap, including locked latents.
        # Older saved sessions may have less pending audio at their first resumed seam.
        fade = min(len(self.pending), len(continuation))
        if fade:
            weight = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            continuation[:fade] = (1 - weight) * self.pending[:fade] + weight * continuation[:fade]

        count = min(len(continuation), max(0, window.stable_pcm_end - self.committed))
        begin = self.committed
        self.committed += count
        self.pending = continuation[count:]
        self.latent = np.concatenate((self.latent[: window.start], latent.astype(np.float32, copy=False)))
        self.first_packet_latent = np.empty((0, 128), np.float32)
        self.retake = False
        return begin, continuation[:count]

    def finish(self) -> tuple[int, np.ndarray]:
        """Release the saved tail when EOS lands exactly on a rendered window."""
        begin, pcm = self.committed, self.pending
        self.committed += len(pcm)
        self.pending = np.empty((0, 2), np.float32)
        return begin, pcm

    def fork(self, frame: int, old_pcm: np.ndarray) -> "Timeline":
        """Keep the branch's prior PCM intact and fade only after the cut."""
        available = self.first_packet_latent if len(self.first_packet_latent) else self.latent
        if frame < 0 or frame % 2 or frame > len(available):
            raise ValueError("retake must use an available even frame")
        sample = frame * SAMPLES_PER_FRAME
        if sample > self.committed:
            raise ValueError("retake must start within committed audio")
        branch = Timeline(self.redo, fixed_window=self.fixed_window)
        branch.latent = available[:frame].copy()
        branch.committed = sample
        # Keep up to a full acoustic overlap after the edit point for the new take.
        branch.pending = old_pcm[sample : sample + CONTEXT * SAMPLES_PER_FRAME].copy()
        branch.retake = True
        return branch
