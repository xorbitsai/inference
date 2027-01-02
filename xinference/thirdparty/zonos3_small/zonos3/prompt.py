"""Chat-format row builder and task prompts (layouts of `apps/zonos/chat_format.py`, chat format v1).

A prompt is a list of ops: `Text(ids)` (one row per id), `Ctx(codes [F,10], x)` (ceil(F/x) reference-encoder rows),
`Span(codes [F,10], closed)` (teacher-forced audio rows with the delay shear; closed = with the EOA flush, F+10 rows;
open = rows 0..F-1 of the shear). `build_rows` turns them into `[N, 11]` token rows exactly as `chat_format.encode`.
Task builders return `Prompt(ops, program, cut)`; `cut` = number of leading ops forming the cacheable reference
prefix (0 = none).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import NamedTuple, Sequence

import torch

from .config import ASSISTANT, AUDIO, BOS, END, EOS, SYSTEM, TOKENS, USER, pause_bucket
from .program import (AUDIO_PAD, EOA, N_CODEBOOKS, TEXT_PAD, AudioOnce, Program, StreamedASR, StreamedTTS, TextOnce,
                      TurnsTTS, chunk_max_frames)
from .tokenizer import SPECIAL_SURFACE

MAX_ROWS = 16384
X_TTS = 2      # frames per row of TTS references
X_USER = 8     # frames per row of user audio
TRANSLATE_INSTRUCTION = "Translate the speech into {language}."
SPEAKER_LABEL_INSTRUCTION = "Label each speaker turn as [speaker:k]."
EARLIER_INSTRUCTION = "Earlier in this recording: \u201c{}\u201d"
INSTRUCTION_TOKENS = 256       # system-turn instructions of a training draw (chat_max_text_tokens)
SYSTEM_PROMPT_TOKENS = 4096    # longest chat system prompt in training (chat_qa_max_text_tokens // 2)
GUIDANCE = ("reference", "instruction", "tag")   # the conditions of a speech request that guidance can strengthen
MAX_GUIDANCE_SCALE = 5.0                         # larger scales were never measured on a Zonos checkpoint
_BRACKET_TAG = re.compile(r"\[[^\[\]\n]{1,60}\]")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")


class PromptTooLong(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ ops
@dataclass(frozen=True)
class Text:
    ids: tuple[int, ...]


@dataclass(frozen=True)
class Ctx:
    codes: torch.Tensor   # [F, 10]
    x: int


@dataclass(frozen=True)
class Span:
    codes: torch.Tensor   # [F, 10]
    closed: bool = True


@dataclass(frozen=True)
class CtxSeg:
    codes: torch.Tensor   # [F, 10]
    row: int              # first row
    rows: int             # ceil(F / x)
    x: int


class Rows(NamedTuple):
    tokens: torch.Tensor          # int64 [N, 11]
    ctx: list[CtxSeg]


class Prompt(NamedTuple):
    ops: list
    program: Program
    cut: int = 0


class Twin(NamedTuple):
    """A guided speech request without one of its conditions (`GUIDANCE`), and the guidance scale toward it."""
    condition: str
    scale: float
    ops: list
    program: Program


def _check_codes(codes: torch.Tensor) -> torch.Tensor:
    if codes.ndim != 2 or codes.shape[1] != N_CODEBOOKS or not len(codes):
        raise ValueError(f"expected non-empty codes [F, {N_CODEBOOKS}], got {tuple(codes.shape)}")
    return codes


def _check_ctx(frames: torch.Tensor) -> torch.Tensor:
    if frames.is_floating_point():
        if frames.ndim != 2 or not len(frames) or not frames.shape[1]:
            raise ValueError(f"expected non-empty latents [F, D], got {tuple(frames.shape)}")
        return frames
    return _check_codes(frames)


def op_rows(op) -> int:
    if isinstance(op, Text):
        return len(op.ids)
    if isinstance(op, Ctx):
        return -(-len(op.codes) // op.x)
    if isinstance(op, Span):
        return len(op.codes) + (N_CODEBOOKS if op.closed else 0)
    raise TypeError(op)


def count_rows(ops) -> int:
    return sum(op_rows(op) for op in ops)


def shear(codes: torch.Tensor, closed: bool) -> torch.Tensor:
    """Span rows [F(+10), 10]: row j, codebook c = frame j - c (EOA at frame F when closed), pad elsewhere."""
    F = len(codes)
    cols = torch.full((F + N_CODEBOOKS, N_CODEBOOKS), AUDIO_PAD, dtype=torch.long)
    cols[:F] = codes
    cols[F] = EOA
    n = F + N_CODEBOOKS if closed else F
    j = torch.arange(n)[:, None] - torch.arange(N_CODEBOOKS)[None, :]
    out = cols.gather(0, j.clamp(min=0))
    out[j < 0] = AUDIO_PAD
    if not closed:
        out[j >= F] = AUDIO_PAD
    return out


def build_rows(ops, max_rows: int = MAX_ROWS) -> Rows:
    n = count_rows(ops)
    if n > max_rows:
        raise PromptTooLong(f"prompt has {n} rows, more than {max_rows}")
    tokens = torch.full((n, N_CODEBOOKS + 1), AUDIO_PAD, dtype=torch.long)
    tokens[:, N_CODEBOOKS] = TEXT_PAD
    ctx, r = [], 0
    for op in ops:
        k = op_rows(op)
        if isinstance(op, Text):
            tokens[r:r + k, N_CODEBOOKS] = torch.tensor(op.ids, dtype=torch.long)
        elif isinstance(op, Ctx):
            ctx.append(CtxSeg(_check_ctx(op.codes), r, k, op.x))
        else:
            tokens[r:r + k, :N_CODEBOOKS] = shear(_check_codes(op.codes).to(torch.long), op.closed)
        r += k
    return Rows(tokens, ctx)


# ------------------------------------------------------------------------------------------------ task inputs
@dataclass(frozen=True)
class Reference:
    """A voice reference: codes [F,10] and an optional transcript (anything with `.codes` / `.transcript` works)."""
    codes: torch.Tensor
    transcript: str | None = None


@dataclass(frozen=True)
class HistoryTurn:
    text: str
    speaker: int
    codes: torch.Tensor | None = None


@dataclass(frozen=True)
class ChatTurn:
    role: str                                   # "user" | "assistant"
    parts: tuple                                # str | codes [F,10] (user audio)


def _t(*ids) -> Text:
    return Text(tuple(int(i) for i in ids))


def _text(ops: list, ids) -> None:
    if ids:
        ops.append(Text(tuple(ids)))


def _instructions(instructions) -> list[str]:
    if instructions is None:
        return []
    return [instructions] if isinstance(instructions, str) else list(instructions)


def _references(tok, ops: list, voices, x_tts: int = X_TTS) -> None:
    for k, v in enumerate(voices, 1):
        ops.append(_t(TOKENS[f"speaker:{k}"]))
        transcript = getattr(v, "transcript", None)
        if transcript:
            _text(ops, tok.chat_text_ids(" " + transcript))
        ops.append(_t(AUDIO))
        ops.append(Ctx(v.codes, x_tts))


def drop_short_pauses(text: str) -> str:
    """``text`` without its ``[pause:x]`` tags under the shortest pause (0.35 s): training never wrote those (shorter
    gaps carry no tag), so the tokenizer would leave them as text to read."""
    out = SPECIAL_SURFACE.sub(lambda m: "" if m["p"] is not None and pause_bucket(float(m["p"])) is None else m[0],
                              text)
    return out if out == text else re.sub(r"[ \t]{2,}", " ", out).strip()


_QUOTE_PAIRS = {"“": "”", "„": "“", "«": "»", "‹": "›", "「": "」", "『": "』", "‘": "’", '"': '"'}


def drop_enclosing_quote(text: str) -> str:
    """``text`` without the quotation mark that opens it, and its closing mark when the text ends with one: Chinese
    text opening with a quotation mark often made step 235400 stop speaking within a second (no reference voice)."""
    text = text.strip()
    close = _QUOTE_PAIRS.get(text[:1])
    if close is None:
        return text
    return text[1:-1].strip() if len(text) > 1 and text.endswith(close) else text[1:].strip()


def _speaker_turns(text: str) -> list[tuple[int, str]] | None:
    """``[(k, turn text)]`` when ``text`` opens with a ``[speaker:k]`` tag and every turn has text, else None."""
    tags = [m for m in SPECIAL_SURFACE.finditer(text) if m["k"] and not m["bc"]]
    if not tags or text[:tags[0].start()].strip():
        return None
    ends = [m.start() for m in tags[1:]] + [len(text)]
    turns = [(int(m["k"]), text[m.end():e].strip()) for m, e in zip(tags, ends)]
    return turns if all(t for _, t in turns) else None


def _by_appearance(text: str, voices: Sequence, history: Sequence[HistoryTurn]):
    """Renumber speakers in order of first appearance (history turns, then ``[speaker:k]`` tags in ``text``) and list
    ``voices`` in that order. Recent checkpoints give the listed voices out in the order speakers appear, whatever their
    tag numbers, so this keeps ``[speaker:k]`` on the request's k-th voice. Unchanged with fewer than two voices or
    with a speaker that has no voice."""
    def tags(s: str) -> list[int]:
        return [int(m["k"]) for m in SPECIAL_SURFACE.finditer(s) if m["k"]]

    order = list(dict.fromkeys([k for h in history for k in (h.speaker, *tags(h.text))] + tags(text)))
    if len(voices) < 2 or any(not 1 <= k <= len(voices) for k in order):
        return text, voices, history
    perm = order + [k for k in range(1, len(voices) + 1) if k not in order]
    new = {old: i for i, old in enumerate(perm, 1)}
    if all(old == k for old, k in new.items()):
        return text, voices, history

    def renumber(s: str) -> str:
        return SPECIAL_SURFACE.sub(lambda m: f"[{m['bc'] or ''}speaker:{new[int(m['k'])]}]" if m["k"] else m[0], s)

    return (renumber(text), [voices[k - 1] for k in perm],
            [replace(h, text=renumber(h.text), speaker=new[h.speaker]) for h in history])


def without_tags(text: str) -> str:
    """``text`` without its expressive bracket tags (``[laughs]``, ``[whispering]``, ...): speaker, backchannel and
    pause tags stay, and the spacing is closed up."""
    out = _BRACKET_TAG.sub(lambda m: m[0] if SPECIAL_SURFACE.fullmatch(m[0]) else " ", text)
    return re.sub(r" +([,.!?;:])", r"\1", re.sub(r"[ \t]{2,}", " ", out)).strip()


def has_tags(text: str) -> bool:
    """Whether ``text`` holds an expressive bracket tag (one that is not a speaker, backchannel or pause tag)."""
    return any(not SPECIAL_SURFACE.fullmatch(m[0]) for m in _BRACKET_TAG.finditer(text))


def guidance_scales(reference_cfg: float | None = None, instruction_cfg: float | None = None,
                    tag_cfg: float | None = None) -> dict[str, float]:
    """The guidance scales above 1 of a speech request, by condition; each must be in [1, MAX_GUIDANCE_SCALE]."""
    scales = {"reference": reference_cfg, "instruction": instruction_cfg, "tag": tag_cfg}
    scales = {k: 1.0 if v is None else float(v) for k, v in scales.items()}
    if not all(1.0 <= v <= MAX_GUIDANCE_SCALE for v in scales.values()):
        raise ValueError(f"reference_cfg, instruction_cfg and tag_cfg must be in [1, {MAX_GUIDANCE_SCALE:g}] "
                         "(1 turns guidance off)")
    return {k: v for k, v in scales.items() if v > 1.0}


def _tts_mode(text: str, pauses: bool) -> tuple[bool, list[tuple[int, str]] | None]:
    """(pause mode, the speaker turns of the per-turn layout or None) of a speech text (see `tts`)."""
    marks = list(SPECIAL_SURFACE.finditer(text))
    pauses = pauses or any(m["p"] is not None and pause_bucket(float(m["p"])) for m in marks)
    turns = None
    if pauses and any(m["k"] and not m["bc"] for m in marks):
        turns = _speaker_turns(text)
        if turns is None:
            raise ValueError("with pause tags or pauses on, text with speaker tags must open with a speaker tag and "
                             "give every turn some text")
    return pauses, turns


def _tts(tok, text: str, voices: Sequence, instructions, pauses: bool, turns, history: Sequence[HistoryTurn],
         max_frames: int, x_tts: int, limit: bool) -> Prompt:
    """The speech prompt of text, voices and history that are already numbered by appearance. `limit`: `max_frames`
    caps the frames of all turns together (the caller set it); otherwise each turn has its own budget."""
    ops = [_t(SYSTEM, TOKENS["tts"])]
    if pauses:
        ops.append(_t(TOKENS["pauses"]))
    _references(tok, ops, voices, x_tts=x_tts)
    cut = len(ops) if voices else 0
    for t in _instructions(instructions):
        _text(ops, tok.chat_text_ids(" " + t))
    for h in history:
        ops.append(_t(USER, TOKENS[f"speaker:{int(h.speaker)}"]))
        _text(ops, tok.chat_text_ids(h.text))
        if h.codes is not None:
            ops += [_t(ASSISTANT, AUDIO), Span(h.codes, closed=True), _t(END)]
    if turns:
        k, first = turns[0]
        ops.append(_t(USER, TOKENS[f"speaker:{k}"]))
        _text(ops, tok.chat_text_ids(first))
        ops.append(_t(ASSISTANT, AUDIO))
        return Prompt(ops, TurnsTTS(tok, turns, max_frames if limit else None), cut)
    ops.append(_t(USER))
    _text(ops, tok.chat_text_ids(text))
    ops.append(_t(ASSISTANT, AUDIO))
    return Prompt(ops, AudioOnce(max_frames), cut)


def tts(tok, text: str, voices: Sequence = (), instructions=None, pauses: bool = False,
        history: Sequence[HistoryTurn] = (), max_frames: int | None = None, *, x_tts: int = X_TTS) -> Prompt:
    """⟨system⟩⟨tts⟩[⟨pauses⟩] {⟨speaker:k⟩ [" "+transcript] ⟨audio⟩ ctx(x2)}* [" "+instructions]* [history], then
    ⟨user⟩ text ⟨assistant⟩ ⟨audio⟩ -> AudioOnce; in pause mode with speaker tags one exchange per speaker turn,
    ⟨user⟩⟨speaker:k⟩ turn ⟨assistant⟩⟨audio⟩ ... -> TurnsTTS (the trained layouts of `chat_format._plan_tts`).

    Speakers are renumbered by first appearance (``_by_appearance``). Pause mode (⟨pauses⟩: the model pauses at each
    ``[pause:x]`` tag and nowhere else for 0.35 s or more) is on with `pauses` or when the text has a pause tag.
    Training marks pauses in speaker-labelled text only turn by turn, so such a text must open with a speaker tag."""
    return tts_guided(tok, text, voices, instructions, pauses, history, max_frames, x_tts=x_tts)[0]


def tts_guided(tok, text: str, voices: Sequence = (), instructions=None, pauses: bool = False,
               history: Sequence[HistoryTurn] = (), max_frames: int | None = None, *, x_tts: int = X_TTS,
               scales: dict[str, float] | None = None) -> tuple[Prompt, list[Twin]]:
    """The prompt of `tts` and its guidance twins: for each condition in `scales` (`guidance_scales`) that the request
    has, the same request without its voices ("reference"), without its instructions ("instruction"), or with the
    expressive tags of its text removed ("tag"). A twin keeps the request's speaker numbering, pause mode and frame
    budget, so its spans run row for row beside the request's. A tag twin whose text loses a whole speaker turn is
    left out."""
    text, voices, history = _by_appearance(text, voices, history)
    pauses, turns = _tts_mode(text, pauses)
    limit = max_frames is not None
    frames = max_frames if limit else chunk_max_frames(text)
    full = _tts(tok, text, voices, instructions, pauses, turns, history, frames, x_tts, limit)
    twins = []
    for condition, scale in (scales or {}).items():
        if condition == "reference" and voices:
            twin = _tts(tok, text, (), instructions, pauses, turns, history, frames, x_tts, limit)
        elif condition == "instruction" and _instructions(instructions):
            twin = _tts(tok, text, voices, None, pauses, turns, history, frames, x_tts, limit)
        elif condition == "tag" and has_tags(text):
            bare = without_tags(text)
            bare_turns = _speaker_turns(bare) if turns else None
            if not bare or (turns and (bare_turns is None or len(bare_turns) != len(turns))):
                continue
            twin = _tts(tok, bare, voices, instructions, pauses, bare_turns, history, frames, x_tts, limit)
        else:
            continue
        twins.append(Twin(condition, scale, twin.ops, twin.program))
    return full, twins


def _tts_stream(tok, voices: Sequence, instructions, speaker, pauses: bool, max_frames, normalize, x_tts: int,
                lookahead: int, follower: bool) -> Prompt:
    ops = [_t(SYSTEM, TOKENS["tts"], TOKENS["stream"])]
    if pauses:
        ops.append(_t(TOKENS["pauses"]))
    _references(tok, ops, voices, x_tts=x_tts)
    cut = len(ops) if voices else 0
    for t in _instructions(instructions):
        _text(ops, tok.chat_text_ids(" " + t))
    return Prompt(ops, StreamedTTS(tok, speaker, max_frames, normalize, lookahead, follower), cut)


def tts_stream(tok, voices: Sequence = (), instructions=None, speaker: int | None = None, pauses: bool = False,
               max_frames=chunk_max_frames, normalize=None, *, x_tts: int = X_TTS, lookahead: int = 0) -> Prompt:
    """⟨system⟩⟨tts⟩⟨stream⟩[⟨pauses⟩] references [" "+instructions]* -> StreamedTTS (feeds the chunks, each through
    `normalize` when given). With `pauses` the chunks' ``[pause:x]`` tags are the only long pauses (pause mode).
    `lookahead`: words previewed after each chunk (`StreamedTTS`)."""
    return tts_stream_guided(tok, voices, instructions, speaker, pauses, max_frames, normalize, x_tts=x_tts,
                             lookahead=lookahead)[0]


def tts_stream_guided(tok, voices: Sequence = (), instructions=None, speaker: int | None = None,
                      pauses: bool = False, max_frames=chunk_max_frames, normalize=None, *, x_tts: int = X_TTS,
                      lookahead: int = 0, scales: dict[str, float] | None = None) -> tuple[Prompt, list[Twin]]:
    """The prompt of `tts_stream` and its guidance twins (`tts_guided`). The twins follow the request's program: each
    is given every chunk it takes (the tag twin with the chunk's expressive tags removed). The text is not known
    yet, so a tag twin is made whenever its scale is above 1."""
    full = _tts_stream(tok, voices, instructions, speaker, pauses, max_frames, normalize, x_tts, lookahead, False)
    twins = []
    for condition, scale in (scales or {}).items():
        if condition == "reference" and voices:
            variant, transform = ((), instructions), str
        elif condition == "instruction" and _instructions(instructions):
            variant, transform = (voices, None), str
        elif condition == "tag":
            variant, transform = (voices, instructions), without_tags
        else:
            continue
        twin = _tts_stream(tok, *variant, speaker, pauses, max_frames, None, x_tts, 0, True)
        full.program.followers.append((twin.program, transform))
        twins.append(Twin(condition, scale, twin.ops, twin.program))
    return full, twins


def asr_instructions(tok, instructions=(), speaker_labels: bool = False, context: str | None = None,
                     pauses: bool = False) -> list[str]:
    """A transcription's system-turn instructions in the trained order and budget (`chat_format._plan_asr`): the
    speaker-label request, the caller's instructions, then "Earlier in this recording: “…”" with the most recent whole
    words of `context` that fit the rest of `INSTRUCTION_TOKENS`. Training never marks pauses in a speaker-labelled
    transcript."""
    if pauses and speaker_labels:
        raise ValueError("pauses and speaker_labels cannot be combined: the model learned pause marking only on "
                         "transcripts without speaker labels")
    out = ([SPEAKER_LABEL_INSTRUCTION] if speaker_labels else []) + _instructions(instructions)
    used = sum(len(tok.chat_text_ids(" " + t)) for t in out)
    if used > INSTRUCTION_TOKENS:
        raise ValueError(f"the instructions take {used} tokens; a transcription takes at most {INSTRUCTION_TOKENS}")
    if context:
        wrapper = len(tok.chat_text_ids(" " + EARLIER_INSTRUCTION.format("")))
        recent = _recent_words(tok, context, INSTRUCTION_TOKENS - used - wrapper - 2)
        if recent:
            out.append(EARLIER_INSTRUCTION.format(recent))
    return out


def _recent_words(tok, text: str, limit: int) -> str:
    """The longest tail of `text` starting at a word (or, in CJK text, at any character) whose tokens fit `limit`."""
    text = " ".join(text.split())
    if limit < 1 or not text:
        return ""
    lo = max(0, len(text) - 32 * limit)              # no token spans more than 32 characters
    cuts = [i for i in range(lo, len(text)) if not text[i].isspace() and
            (i == 0 or text[i - 1].isspace() or _CJK.match(text[i]) or _CJK.match(text[i - 1]))]
    a, b = 0, len(cuts)
    while a < b:                                     # binary search: a later cut never gives more tokens
        mid = (a + b) // 2
        if len(tok.chat_text_ids(" " + text[cuts[mid]:])) <= limit:
            b = mid
        else:
            a = mid + 1
    return text[cuts[a]:] if a < len(cuts) else ""


def asr(tok, codes: torch.Tensor, instructions=(), pauses: bool = False, max_tokens: int = 1024, *,
        x_user: int = X_USER) -> Prompt:
    """⟨system⟩⟨asr⟩[⟨pauses⟩] [" "+instruction]* ⟨user⟩⟨audio⟩ ctx(x_user) ⟨assistant⟩ -> TextOnce(TRANSCRIPT)."""
    ops = [_t(SYSTEM, TOKENS["asr"])]
    if pauses:
        ops.append(_t(TOKENS["pauses"]))
    for t in _instructions(instructions):
        _text(ops, tok.chat_text_ids(" " + t))
    ops += [_t(USER, AUDIO), Ctx(codes, x_user), _t(ASSISTANT)]
    return Prompt(ops, TextOnce(tok, "TRANSCRIPT", END, max_tokens))


def asr_stream(tok, instructions=(), *, x_user: int = X_USER) -> Prompt:
    """⟨system⟩⟨asr⟩⟨stream⟩ [" "+instruction]* ⟨user⟩ -> StreamedASR, which is fed the audio in chunks. Training
    streamed only plain transcripts: no speaker labels, no pause marks and no earlier-text context."""
    ops = [_t(SYSTEM, TOKENS["asr"], TOKENS["stream"])]
    for t in _instructions(instructions):
        _text(ops, tok.chat_text_ids(" " + t))
    ops.append(_t(USER))
    return Prompt(ops, StreamedASR(tok, x_user))


def translate(tok, codes: torch.Tensor, language: str = "English", max_tokens: int = 1024, *,
              x_user: int = X_USER) -> Prompt:
    return asr(tok, codes, [TRANSLATE_INSTRUCTION.format(language=language)], max_tokens=max_tokens, x_user=x_user)


def chat(tok, turns: Sequence[ChatTurn], task: str = "chat", max_tokens: int = 1024,
         system: str | None = None, *, x_user: int = X_USER, logprobs: int | None = None) -> Prompt:
    """⟨system⟩⟨chat|caption⟩ [" "+system] {⟨user⟩ parts ⟨assistant⟩ answer ⟨end⟩}* ⟨user⟩ parts ⟨assistant⟩ ->
    TextOnce(PLAIN). User parts in order: audio -> ⟨audio⟩ ctx(x_user), text -> " "+text.strip(). `system` is the trained
    QA system text (`chat_format.plan_qa`): task chat only, at most `SYSTEM_PROMPT_TOKENS`."""
    if task not in ("chat", "caption"):
        raise ValueError(f"task must be 'chat' or 'caption', not {task!r}")
    if not turns or turns[-1].role != "user":
        raise ValueError("the last turn must be a user turn")
    ops = [_t(SYSTEM, TOKENS[task])]
    if system and system.strip():
        if task != "chat":
            raise ValueError("a system prompt goes with task 'chat' only")
        ids = tok.chat_text_ids(" " + system.strip())
        if len(ids) > SYSTEM_PROMPT_TOKENS:
            raise ValueError(f"the system prompt takes {len(ids)} tokens; at most {SYSTEM_PROMPT_TOKENS}")
        _text(ops, ids)
    for turn in turns:
        if turn.role == "user":
            ops.append(_t(USER))
            for p in turn.parts:
                if isinstance(p, str):
                    _text(ops, tok.chat_text_ids(" " + p.strip()))
                else:
                    ops += [_t(AUDIO), Ctx(p, x_user)]
        elif turn.role == "assistant":
            ops.append(_t(ASSISTANT))
            _text(ops, tok.chat_text_ids("".join(turn.parts).strip()))
            ops.append(_t(END))
        else:
            raise ValueError(f"unknown role {turn.role!r}")
    ops.append(_t(ASSISTANT))
    return Prompt(ops, TextOnce(tok, "PLAIN", END, max_tokens, logprobs))


def generate(tok, prompt: str, max_frames: int = 30 * 15) -> Prompt:
    """⟨system⟩⟨generate⟩ " "+prompt ⟨assistant⟩⟨audio⟩ -> AudioOnce; empty prompt -> raw_audio(None)."""
    if not prompt.strip():
        return raw_audio(None, max_frames)
    ops = [_t(SYSTEM, TOKENS["generate"])]
    _text(ops, tok.chat_text_ids(" " + prompt.strip()))
    ops.append(_t(ASSISTANT, AUDIO))
    return Prompt(ops, AudioOnce(max_frames))


def raw_audio(prefix: torch.Tensor | None, max_frames: int = 30 * 15) -> Prompt:
    """BOS EOS, then the open span of the prefix codes -> AudioOnce continuing after them."""
    ops: list = [_t(BOS, EOS)]
    if prefix is not None and len(prefix):
        ops.append(Span(prefix, closed=False))
    return Prompt(ops, AudioOnce(max_frames, prefix))


def raw_text(tok, text: str, max_tokens: int = 256) -> Prompt:
    """BOS doc -> TextOnce(RAW, stop=EOS)."""
    return Prompt([_t(BOS, *tok.text_ids(text))], TextOnce(tok, "RAW", EOS, max_tokens))


__all__ = ["Text", "Ctx", "Span", "CtxSeg", "Rows", "Prompt", "Twin", "PromptTooLong", "Reference", "HistoryTurn",
           "ChatTurn", "build_rows", "count_rows", "shear", "tts", "tts_guided", "tts_stream", "tts_stream_guided",
           "asr", "asr_stream", "translate", "chat", "generate", "raw_audio", "raw_text", "without_tags", "has_tags",
           "guidance_scales", "GUIDANCE", "MAX_GUIDANCE_SCALE", "MAX_ROWS", "TRANSLATE_INSTRUCTION"]
