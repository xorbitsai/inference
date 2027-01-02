"""Per-stream generation state machines (plan step 8).

Engine contract:
- `program.pending` holds the input rows (`LongTensor[11]`: 10 audio columns + the text column) the stream feeds next.
  The engine feeds them unless `mode` is WAIT, and samples the output of the last fed row according to `mode`.
- `mode` is AUDIO (sample an audio row with `audio_controls()`), TEXT (sample a text id with `text_controls()`), WAIT
  (nothing to run; the stream keeps its slot and its pending rows until `feed`/`end` arrive) or DONE.
- After a sampled row the engine calls `on_audio(codes[10])` or `on_text(id)`; both return a list of events and may
  append rows to `pending`.
- A `pending` entry is a row, or `(row, ContextChunk, i)`: row `i` of a context clip fed during generation, whose
  embedding the engine takes from the chunk's reference-encoder rows (`StreamedASR`).
- A text program with `logprobs` set (an int N >= 0) has the engine report, before each sampled token's events, that
  token's log-probability and the N likeliest tokens (`Engine.chat(top_logprobs=...)`).
Events: `Frames(codes int16[F,10])` (un-delayed frames for the codec), `TextDelta(text)`, `Finished(reason)`.

Guidance twins (`Engine.speak(reference_cfg=...)`): a twin is the program of the same request without one condition.
It samples nothing: the engine hands it every row the guided request draws (`on_audio`), so its span and its scripted
rows advance in step. A `StreamedTTS` twin is a follower: its leader gives it each chunk it takes.
"""

from __future__ import annotations

import enum
import math
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .config import AHEAD, BOS, BPE_OFFSET, END, EOS, EOT, MORE, TOKENS, USER, ASSISTANT, AUDIO

N_CODEBOOKS = 10
CODEBOOK_SIZE = 4096
EOA = 4096
AUDIO_PAD = 4097
TEXT_PAD = 41088
TEXT_VOCAB = 41088


class Mode(enum.Enum):
    AUDIO = "audio"
    TEXT = "text"
    WAIT = "wait"
    DONE = "done"


@dataclass(frozen=True)
class Frames:
    codes: torch.Tensor  # int16 [F, 10]


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Finished:
    reason: str  # "stop" | "length"


def text_row(token: int) -> torch.Tensor:
    row = torch.full((N_CODEBOOKS + 1,), AUDIO_PAD, dtype=torch.long)
    row[N_CODEBOOKS] = int(token)
    return row


def audio_row(codes) -> torch.Tensor:
    row = torch.empty(N_CODEBOOKS + 1, dtype=torch.long)
    row[:N_CODEBOOKS] = torch.as_tensor(codes, dtype=torch.long).reshape(N_CODEBOOKS)
    row[N_CODEBOOKS] = TEXT_PAD
    return row


# ------------------------------------------------------------------------------------------------ text masks
def _build_masks() -> dict[str, torch.Tensor]:
    bpe = torch.zeros(TEXT_VOCAB, dtype=torch.bool)
    bpe[BPE_OFFSET + 2:TOKENS["system"]] = True          # BPE block without <|endoftext|> / <|pad|>
    plain = bpe.clone()
    plain[END] = True
    transcript = plain.clone()
    for name, i in TOKENS.items():
        if name.split(":")[0] in ("speaker", "backchannel", "pause") and ":" in name:
            transcript[i] = True
    raw = bpe.clone()
    raw[EOS] = True
    stream = plain.clone()                               # a streamed transcript: ⟨more⟩ ends a chunk's text
    stream[MORE] = True
    return {"PLAIN": plain, "TRANSCRIPT": transcript, "RAW": raw, "STREAM": stream}


_MASKS: dict[str, torch.Tensor] | None = None
MASK_NAMES = ("PLAIN", "TRANSCRIPT", "RAW", "STREAM")


def text_mask(name: str) -> torch.Tensor:
    """bool [41088], True = the id may be sampled."""
    global _MASKS
    if _MASKS is None:
        _MASKS = _build_masks()
    return _MASKS[name]


# ------------------------------------------------------------------------------------------------ programs
class Program:
    logprobs: int | None = None          # text programs: report each sampled token's log-probability and N alternatives

    def __init__(self):
        self.pending: deque = deque()
        self.sampled_rows = 0

    @property
    def mode(self) -> Mode:
        raise NotImplementedError

    def audio_controls(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise RuntimeError(f"{type(self).__name__} is not sampling audio")

    def text_controls(self) -> tuple[str, int]:
        raise RuntimeError(f"{type(self).__name__} is not sampling text")

    def on_audio(self, codes) -> list:
        raise RuntimeError(f"{type(self).__name__} is not sampling audio")

    def on_text(self, token: int) -> list:
        raise RuntimeError(f"{type(self).__name__} is not sampling text")


class AudioSpan:
    """One generated span. Span row `j` holds codebook `c` of frame `f = j - c`; rows `0..F0-1` (the forced prefix's
    open shear) are prompt rows and sampling starts at row `F0`.

    Every codebook of every row is the sampled code and is fed back as sampled, as the upstream runtimes do
    (sglang-omni Zonos3 `model_runner.sample_frames`: forcing the positions before a codebook starts or after the end
    to the training layout "tripled short unintelligible outputs"). Only a prefix frame (`0 <= f < F0`) is forced.
    EOA may be sampled in any codebook from frame `max(F0, 1)` on, and codebook 0 is forced to EOA at `max_frames`.
    The first row holding an EOA ends the audio at frame `end = j - c_max` (`c_max` = its highest codebook with EOA);
    frames `F0 <= f < end` are emitted once their codebook 9 exists, and the span is complete after row `end + 9`."""

    def __init__(self, max_frames: int, prefix: torch.Tensor | None = None,
                 stream_codebooks: int | None = None):
        import os
        self.prefix = None if prefix is None or len(prefix) == 0 else prefix.to(torch.long)
        self.F0 = 0 if self.prefix is None else len(self.prefix)
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        self.max_frames = self.F0 + int(max_frames)
        self.j = self.F0
        self.rows: list[torch.Tensor] = []     # sampled rows, index j - F0
        self.end: int | None = None
        self.length_stop = False
        self.emitted = self.F0                 # next frame to emit
        if stream_codebooks is None:
            stream_codebooks = int(os.environ.get("ZONOS3_STREAM_CODEBOOKS", "1"))
        self.stream_codebooks = max(1, min(N_CODEBOOKS, int(stream_codebooks)))

    @property
    def complete(self) -> bool:
        return self.end is not None and self.j > self.end + N_CODEBOOKS - 1

    def controls(self) -> tuple[torch.Tensor, torch.Tensor]:
        j = self.j
        force = torch.full((N_CODEBOOKS,), -1, dtype=torch.long)
        allow = torch.zeros(N_CODEBOOKS, dtype=torch.bool)
        for c in range(N_CODEBOOKS):
            f = j - c
            if self.prefix is not None and 0 <= f < self.F0:
                force[c] = self.prefix[f, c]
            else:
                allow[c] = f >= max(self.F0, 1)
        if self.end is None and j == self.max_frames:
            force[0] = EOA
        return force, allow

    def push(self, codes) -> torch.Tensor | None:
        """Record the sampled row; returns the frames that became complete (int16 [F,10]) or None."""
        row = torch.as_tensor(codes, dtype=torch.long).reshape(N_CODEBOOKS).clone()
        j = self.j
        self.rows.append(row)
        if self.end is None:
            ended = (row == EOA).nonzero().flatten()
            if len(ended):
                c_max = int(ended[-1])
                self.end = max(j - c_max, 0)
                self.length_stop = j == self.max_frames and c_max == 0
        self.j += 1
        # Early partial-frame first chunk (first_only): once the first two frames have their first
        # `stream_codebooks` codebooks (2 frames satisfy the codec's 1-frame boundary holdback in a
        # single 2-frame push), emit them with missing residual codebooks as -1. Frame 2+ wait for
        # all 10 codebooks.
        if self.stream_codebooks < N_CODEBOOKS and self.emitted == self.F0:
            ready = j - (self.stream_codebooks - 1) + 1
            if self.end is not None:
                ready = min(ready, self.end)
            if ready >= self.F0 + 2:
                stop = self.F0 + 2
                frames = torch.full((stop - self.emitted, N_CODEBOOKS), -1, dtype=torch.long)
                for i, f in enumerate(range(self.emitted, stop)):
                    for c in range(N_CODEBOOKS):
                        idx = f + c - self.F0
                        if idx < len(self.rows):
                            v = int(self.rows[idx][c])
                            if 0 <= v < CODEBOOK_SIZE:
                                frames[i, c] = v
                            elif c == 0:
                                frames[i, c] = min(max(v, 0), CODEBOOK_SIZE - 1)
                self.emitted = stop
                return frames.to(torch.int16)
            return None
        last = j - (N_CODEBOOKS - 1)                      # the frame whose codebook 9 this row holds
        stop = last + 1 if self.end is None else min(last + 1, self.end)
        if stop <= self.emitted:
            return None
        frames = torch.empty(stop - self.emitted, N_CODEBOOKS, dtype=torch.long)
        for i, f in enumerate(range(self.emitted, stop)):
            for c in range(N_CODEBOOKS):
                frames[i, c] = self.rows[f + c - self.F0][c]
        self.emitted = stop
        return frames.clamp_(max=CODEBOOK_SIZE - 1).to(torch.int16)


class AudioOnce(Program):
    """One audio span after the prompt; DONE when it completes."""

    def __init__(self, max_frames: int, prefix: torch.Tensor | None = None):
        super().__init__()
        self.span = AudioSpan(max_frames, prefix)
        self.prefix_frames = self.span.F0
        self.max_rows = int(max_frames) + N_CODEBOOKS      # sampled rows of the span at most

    @property
    def mode(self) -> Mode:
        return Mode.DONE if self.span.complete else Mode.AUDIO

    def audio_controls(self):
        return self.span.controls()

    def on_audio(self, codes) -> list:
        self.sampled_rows += 1
        frames = self.span.push(codes)
        events = [Frames(frames)] if frames is not None else []
        if self.span.complete:
            events.append(Finished("length" if self.span.length_stop else "stop"))
        else:
            self.pending.append(audio_row(codes))
        return events


class TextOnce(Program):
    """Text tokens after the prompt until `stop_id` or `max_tokens`."""

    def __init__(self, tokenizer, mask: str = "PLAIN", stop_id: int = END, max_tokens: int = 1024,
                 logprobs: int | None = None):
        super().__init__()
        from .tokenizer import StreamDecoder
        if mask not in MASK_NAMES:
            raise ValueError(f"unknown text mask {mask!r}")
        self.mask, self.stop_id, self.max_tokens = mask, int(stop_id), int(max_tokens)
        self.logprobs = logprobs
        self.decoder = StreamDecoder(tokenizer)
        self.done = False

    @property
    def mode(self) -> Mode:
        return Mode.DONE if self.done else Mode.TEXT

    def text_controls(self) -> tuple[str, int]:
        return self.mask, -1

    def on_text(self, token: int) -> list:
        token = int(token)
        self.sampled_rows += 1
        events = []
        if token == self.stop_id:
            tail = self.decoder.flush()
            if tail:
                events.append(TextDelta(tail))
            self.done = True
            events.append(Finished("stop"))
            return events
        delta = self.decoder.push(token)
        if self.sampled_rows >= self.max_tokens:
            delta += self.decoder.flush()
            self.done = True
        if delta:
            events.append(TextDelta(delta))
        if self.done:
            events.append(Finished("length"))
        else:
            self.pending.append(text_row(token))
        return events


def chunk_max_frames(text: str) -> int:
    """Default frame budget of a span voicing `text` (600 s cap)."""
    return min(600 * 15, math.ceil(15 * (5 + 0.3 * len(text))))


class StreamedTTS(Program):
    """Streamed TTS over text fed incrementally (trained ⟨stream⟩ layout, `chat_format._stream`).

    A chunk = every buffered complete word (followed by whitespace, or any word once `end()` was called); the first
    chunk needs >= 3 complete words unless ended. First chunk: `⟨user⟩ [⟨speaker:k⟩] ids(chunk) [⟨eot⟩] ⟨assistant⟩
    ⟨audio⟩`; later chunks after the previous span's last row: `⟨more⟩ ids(" "+chunk) [⟨eot⟩] ⟨audio⟩`; ⟨eot⟩ when the
    text has ended and nothing is left. `normalize`, when given, maps each chunk's text to its spoken form (a number
    or date split across two chunks is normalized in two pieces). `feed` / `end` may be called from any thread.

    `lookahead` (0-3 words; training previewed 1-3 on half of the chunks that had a successor): a chunk leaves the
    last `lookahead` buffered words unspoken and shows them after it as `⟨ahead⟩ ids(" "+words)`, so the model voices
    the chunk knowing how the sentence goes on; they open the next chunk. The first audio then waits for
    `MIN_FIRST_WORDS + lookahead` words. The chunk that ends the text has no preview.

    `followers` are guidance twins, `(program, transform)`: each is given `transform(text)` of every chunk (and of
    its preview) this program takes, and takes none itself."""

    MIN_FIRST_WORDS = 3
    MAX_LOOKAHEAD = 3

    def __init__(self, tokenizer, speaker: int | None = None, max_frames=chunk_max_frames, normalize=None,
                 lookahead: int = 0, follower: bool = False):
        super().__init__()
        if not 0 <= int(lookahead) <= self.MAX_LOOKAHEAD:
            raise ValueError(f"lookahead must be in [0, {self.MAX_LOOKAHEAD}] words, got {lookahead}")
        self.tok = tokenizer
        self.speaker = speaker
        self.max_frames = max_frames
        self.normalize = normalize
        self.lookahead = int(lookahead)
        self.follower = follower
        self.followers: list = []
        self._previewed = 0                # words the last chunk showed as its preview
        self._lock = threading.Lock()
        self._buf = ""
        self._ended = False
        self._chunks = 0
        self._last_eot = False
        self._done = False
        self.span: AudioSpan | None = None

    def feed(self, text: str) -> None:
        with self._lock:
            if self._ended:
                raise RuntimeError("feed() after end()")
            self._buf += text

    def end(self) -> None:
        with self._lock:
            self._ended = True

    def _take_chunk(self) -> tuple[str, bool, str] | None:
        """(chunk text, eot, preview text) under the lock, or None when no chunk is ready."""
        buf, ended = self._buf, self._ended
        if ended:
            words = buf.split()
            rest = ""
            held = 0
        else:
            cut = max((i for i, ch in enumerate(buf) if ch.isspace()), default=-1)
            words = buf[:cut + 1].split()
            rest = buf[cut + 1:]
            held = self.lookahead
        spoken = len(words) - held
        # a chunk voices at least the words the chunk before it previewed (training previewed the next chunk's start)
        if spoken < max(1, self._previewed) or (self._chunks == 0 and not ended and spoken < self.MIN_FIRST_WORDS):
            return None
        ahead = words[spoken:]
        self._previewed = len(ahead)
        self._buf = " ".join(ahead) + " " + rest if ahead else rest
        return " ".join(words[:spoken]), ended and not rest, " ".join(ahead)

    @property
    def mode(self) -> Mode:
        if self._done:
            return Mode.DONE
        if self.span is not None:
            return Mode.AUDIO
        if self.follower:
            return Mode.WAIT
        with self._lock:
            got = self._take_chunk()
            if got is None:
                if self._ended:
                    self._done = True
                    self.pending.clear()
                    return Mode.DONE
                return Mode.WAIT
        text, eot, ahead = got
        if self.normalize is not None:
            text = self.normalize(text)
            ahead = self.normalize(ahead) if ahead else ahead
        frames = self.max_frames(text)
        self._start_chunk(text, eot, ahead, frames)
        for program, transform in self.followers:
            program._start_chunk(transform(text), eot, transform(ahead) if ahead else ahead, frames)
        return Mode.AUDIO

    def _start_chunk(self, text: str, eot: bool, ahead: str, frames: int) -> None:
        """Queue the rows of the next chunk and open its span."""
        rows = []
        if self._chunks == 0:
            rows.append(USER)
            if self.speaker is not None:
                rows.append(TOKENS[f"speaker:{int(self.speaker)}"])
            rows += self.tok.chat_text_ids(text)
        else:
            rows.append(MORE)
            rows += self.tok.chat_text_ids(" " + text)
        if ahead and not eot:
            rows.append(AHEAD)
            rows += self.tok.chat_text_ids(" " + ahead)
        if eot:
            rows.append(EOT)
        if self._chunks == 0:
            rows.append(ASSISTANT)
        rows.append(AUDIO)
        self.pending.extend(text_row(t) for t in rows)
        self._chunks += 1
        self._last_eot = eot
        self.span = AudioSpan(frames)

    def audio_controls(self):
        return self.span.controls()

    def on_audio(self, codes) -> list:
        self.sampled_rows += 1
        span = self.span
        frames = span.push(codes)
        events = [Frames(frames)] if frames is not None else []
        if not span.complete:
            self.pending.append(audio_row(codes))
            return events
        self.span = None
        if self._last_eot:
            self._done = True
            events.append(Finished("stop"))
        else:
            self.pending.append(audio_row(codes))   # the span's last row, before the next chunk's rows
            if self.mode is Mode.DONE:              # end() with nothing buffered: the ⟨more⟩⟨eot⟩⟨end⟩ tail is not run
                events.append(Finished("stop"))
        return events

    @property
    def finish_reason(self) -> str:
        """`end()` while waiting turns the program DONE without a sampled row (and so without a `Finished` event);
        the engine then reports this reason."""
        return "stop"


class TurnsTTS(Program):
    """Speaker turns, each its own exchange (trained per-turn split layout, `chat_format._plan_tts`): the prompt ends
    with the first turn's `⟨user⟩⟨speaker:k⟩ ids(text) ⟨assistant⟩⟨audio⟩`; after each turn's span its last row, then
    `⟨end⟩⟨user⟩⟨speaker:k⟩ ids(text) ⟨assistant⟩⟨audio⟩` of the next turn. The frames of all turns are one audio stream.
    Each turn gets its `chunk_max_frames`; `max_frames`, when given, caps the frames of all turns together."""

    def __init__(self, tokenizer, turns: Sequence[tuple[int, str]], max_frames: int | None = None):
        super().__init__()
        self.tok = tokenizer
        self.turns = list(turns)
        self.left = max_frames
        self.i = 0
        self.done = False
        self.span = self._span(self.turns[0][1])
        # every turn's span, plus the rows written for the turns after the first
        self.max_rows = sum(chunk_max_frames(t) + N_CODEBOOKS + len(tokenizer.chat_text_ids(t)) + 5 for _, t in turns)

    def _span(self, text: str) -> AudioSpan:
        return AudioSpan(chunk_max_frames(text) if self.left is None else min(chunk_max_frames(text), self.left))

    @property
    def mode(self) -> Mode:
        return Mode.DONE if self.done else Mode.AUDIO

    def audio_controls(self):
        return self.span.controls()

    def on_audio(self, codes) -> list:
        self.sampled_rows += 1
        span = self.span
        frames = span.push(codes)
        events = [Frames(frames)] if frames is not None else []
        if not span.complete:
            self.pending.append(audio_row(codes))
            return events
        if self.left is not None:
            self.left -= span.end
        self.i += 1
        last = self.i == len(self.turns)
        if last or (self.left is not None and self.left < 1):
            self.done = True
            events.append(Finished("length" if span.length_stop or not last else "stop"))
            return events
        k, text = self.turns[self.i]
        self.pending.append(audio_row(codes))               # the span's last row, before the next turn's rows
        rows = [END, USER, TOKENS[f"speaker:{int(k)}"], *self.tok.chat_text_ids(text), ASSISTANT, AUDIO]
        self.pending.extend(text_row(t) for t in rows)
        self.span = self._span(text)
        return events


class ContextChunk:
    """A context clip fed during generation: codes int16 [F, 10] or wave-encoder latents float32 [F, D], read `x`
    frames to a row. `rows` are its reference-encoder rows (bf16 [ceil(F/x), dim]), which the engine fills in when it
    first feeds one of them."""

    def __init__(self, codes: torch.Tensor, x: int):
        if codes.ndim != 2 or not len(codes):
            raise ValueError(f"expected a non-empty clip [F, width], got {tuple(codes.shape)}")
        self.codes, self.x = codes, int(x)
        self.row_count = -(-len(codes) // self.x)
        self.rows: torch.Tensor | None = None


class StreamedASR(Program):
    """Transcription of audio fed in chunks (trained ⟨asr⟩⟨stream⟩ layout, `chat_format._interleaved`).

    The prompt ends with `⟨user⟩`. Chunk 1: `⟨audio⟩ ctx [⟨eot⟩] ⟨assistant⟩`, then its text is sampled; chunk i > 1,
    after the previous chunk's text: `⟨more⟩ ⟨audio⟩ ctx [⟨eot⟩]`, and its last row predicts the first word. A chunk's
    text ends when the model writes ⟨more⟩ or ⟨end⟩ (or at the chunk's token budget); the program then waits for the
    next chunk. ⟨eot⟩ marks the chunk fed as `final`: the model writes everything that is left and the stream ends.
    `end()` after a chunk that was not final feeds `⟨more⟩ ⟨eot⟩` (the trained ending of audio that stops after its
    last chunk) and the stream ends at the model's ⟨end⟩. `feed` / `end` may be called from any thread."""

    TOKENS_PER_SECOND = 12             # text budget of a chunk: 64 + 12 tokens per second of its audio
    TAIL_TOKENS = 64                   # text budget after `⟨more⟩ ⟨eot⟩`

    def __init__(self, tokenizer, x: int, frame_rate: float = 15.0):
        super().__init__()
        from .tokenizer import StreamDecoder
        self.x = int(x)
        self.frame_rate = float(frame_rate)
        self.decoder = StreamDecoder(tokenizer)
        self._lock = threading.Lock()
        self._inbox: deque[tuple[torch.Tensor, bool]] = deque()
        self._ended = False
        self._final_fed = False        # a chunk was fed as final (no chunk may follow)
        self._closing = False          # the last rows written carry ⟨eot⟩: the next stop ends the stream
        self._waiting = True           # no text is being sampled: the next chunk (or the end) is awaited
        self._chunks = 0
        self._left = 0                 # tokens the current chunk's text may still take
        self._done = False

    def feed(self, codes: torch.Tensor, final: bool = False) -> None:
        with self._lock:
            if self._ended or self._final_fed:
                raise RuntimeError("feed() after end() or after the final chunk")
            self._inbox.append((codes, bool(final)))
            self._final_fed = bool(final)

    def end(self) -> None:
        with self._lock:
            self._ended = True

    @property
    def mode(self) -> Mode:
        if self._done:
            return Mode.DONE
        if not self._waiting:
            return Mode.TEXT
        with self._lock:
            got = self._inbox.popleft() if self._inbox else None
            ended = self._ended
        if got is not None:
            codes, final = got
            chunk = ContextChunk(codes, self.x)
            rows: list = [text_row(MORE)] if self._chunks else []
            rows.append(text_row(AUDIO))
            rows += [(text_row(TEXT_PAD), chunk, i) for i in range(chunk.row_count)]
            if final:
                rows.append(text_row(EOT))
            if not self._chunks:
                rows.append(text_row(ASSISTANT))
            self.pending.extend(rows)
            self._chunks += 1
            self._closing = final
            self._left = 64 + math.ceil(self.TOKENS_PER_SECOND * len(codes) / self.frame_rate)
        elif not ended:
            return Mode.WAIT
        elif not self._chunks:
            self._done = True
            self.pending.clear()
            return Mode.DONE
        else:
            self.pending.extend([text_row(MORE), text_row(EOT)])
            self._closing = True
            self._left = self.TAIL_TOKENS
        self._waiting = False
        return Mode.TEXT

    def text_controls(self) -> tuple[str, int]:
        return "STREAM", -1

    def on_text(self, token: int) -> list:
        token = int(token)
        self.sampled_rows += 1
        self._left -= 1
        stop = token in (END, MORE)
        delta = "" if stop else self.decoder.push(token)
        if not stop and self._left > 0:
            self.pending.append(text_row(token))
            return [TextDelta(delta)] if delta else []
        if not stop:
            self.pending.append(text_row(token))   # the chunk's budget ran out: its text stops here
        if not self._closing:
            self._waiting = True
            return [TextDelta(delta)] if delta else []
        delta += self.decoder.flush()
        self._done = True
        self.pending.clear()
        return ([TextDelta(delta)] if delta else []) + [Finished("stop" if stop else "length")]

    @property
    def finish_reason(self) -> str:
        return "stop"


__all__ = ["Mode", "Frames", "TextDelta", "Finished", "Program", "AudioSpan", "AudioOnce", "TextOnce", "StreamedTTS",
           "TurnsTTS", "StreamedASR", "ContextChunk", "text_mask", "text_row", "audio_row", "chunk_max_frames",
           "MASK_NAMES", "BOS", "EOS"]
