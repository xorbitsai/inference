# SPDX-License-Identifier: Apache-2.0
# Byte-level BPE helpers (`bytes_to_unicode`, `get_pairs`, `_bpe`):
# Vendored from transformers 4.57.3: transformers/models/gpt2/tokenization_gpt2.py; changes: bpe made a free function
# over a rank dict returning a tuple of symbols, cache moved to functools.lru_cache.
"""SuperBPE text tokenizer (superbpe_35000_40960) without the `tokenizers` / `regex` packages.

Reproduces `tokenizers.Tokenizer.encode(text, add_special_tokens=False).ids` for the training tokenizer file:
added tokens `<|endoftext|>`, `<|pad|>` split out first; the Split pre-tokenizer (Isolated) with the regex
`\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]{2,}[\\r\\n/]*| +(?!\\S)` translated to stdlib `re`; byte-level mapping; BPE merges.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from .config import BPE_OFFSET, ID_NAMES, PAUSE_EDGES, TOKENS, pause_bucket, pause_surface

# ------------------------------------------------------------------------------------------ vendored GPT-2 helpers


def bytes_to_unicode():
    """Mapping of every byte to a printable unicode character (GPT-2 byte-level alphabet)."""
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """Set of adjacent symbol pairs in a word (tuple of symbols)."""
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def _bpe(token: str, ranks: dict) -> tuple[str, ...]:
    word = tuple(token)
    pairs = get_pairs(word)
    if not pairs:
        return word
    while True:
        bigram = min(pairs, key=lambda pair: ranks.get(pair, float("inf")))
        if bigram not in ranks:
            break
        first, second = bigram
        new_word = []
        i = 0
        while i < len(word):
            try:
                j = word.index(first, i)
            except ValueError:
                new_word.extend(word[i:])
                break
            else:
                new_word.extend(word[i:j])
                i = j
            if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                new_word.append(first + second)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        word = tuple(new_word)
        if len(word) == 1:
            break
        pairs = get_pairs(word)
    return word


# ------------------------------------------------------------------------------------------ pre-tokenizer regex
# Oniguruma's Unicode \s (White_Space property)
_WS = "\t\n\x0b\x0c\r\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
# Letters / numbers new in Unicode 16.0 (the Oniguruma tables `tokenizers` 0.22 uses); unassigned in Python 3.12's
# unicodedata 15.0. Found by probing the `tokenizers` Split pre-tokenizer over every code point.
_U16_L = ((0x1C89, 0x1C8A), (0xA7CB, 0xA7CD), (0xA7DA, 0xA7DC), (0x105C0, 0x105F3), (0x10D4A, 0x10D65),
          (0x10D6F, 0x10D85), (0x10EC2, 0x10EC4), (0x11380, 0x11389), (0x1138B, 0x1138B), (0x1138E, 0x1138E),
          (0x11390, 0x113B5), (0x113B7, 0x113B7), (0x113D1, 0x113D1), (0x113D3, 0x113D3), (0x11BC0, 0x11BE0),
          (0x13460, 0x143FA), (0x16100, 0x1611D), (0x16D40, 0x16D6C), (0x18CFF, 0x18CFF), (0x1E5D0, 0x1E5ED),
          (0x1E5F0, 0x1E5F0), (0x2EBF0, 0x2EE5D))
_U16_N = ((0x10D40, 0x10D49), (0x116D0, 0x116E3), (0x11BF0, 0x11BF9), (0x16130, 0x16139), (0x16D70, 0x16D79),
          (0x1CCF0, 0x1CCF9), (0x1E5F1, 0x1E5FA))


def _ranges(cps: list[int]) -> str:
    out, i = [], 0
    while i < len(cps):
        j = i
        while j + 1 < len(cps) and cps[j + 1] == cps[j] + 1:
            j += 1
        a, b = cps[i], cps[j]
        out.append(f"\\U{a:08x}" if a == b else f"\\U{a:08x}-\\U{b:08x}")
        i = j + 1
    return "".join(out)


def _letter_number_classes() -> tuple[str, str]:
    """`re` class bodies of \\p{L} and \\p{N}, computed once per Unicode version and cached on disk."""
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "zonos3"
    path = root / f"unicode_LN16_{unicodedata.unidata_version}.json"
    try:
        d = json.loads(path.read_text())
        return d["L"], d["N"]
    except (OSError, ValueError, KeyError):
        pass
    letters = {cp for a, b in _U16_L for cp in range(a, b + 1)}
    numbers = {cp for a, b in _U16_N for cp in range(a, b + 1)}
    for cp in range(0x110000):
        c = unicodedata.category(chr(cp))[0]
        if c == "L":
            letters.add(cp)
        elif c == "N":
            numbers.add(cp)
    L, N = _ranges(sorted(letters - numbers)), _ranges(sorted(numbers))
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"L": L, "N": N}))
        tmp.replace(path)
    except OSError:
        pass
    return L, N


@lru_cache(1)
def _split_regex() -> re.Pattern:
    L, N = _letter_number_classes()
    return re.compile(f"[{N}]{{1,3}}| ?[^{_WS}{L}{N}]{{2,}}[\\r\\n/]*| +(?![^{_WS}])")


_ADDED = {"<|endoftext|>": 0, "<|pad|>": 1}
_ADDED_RX = re.compile("|".join(re.escape(k) for k in _ADDED))
_BYTE_ENCODER = bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}


class SuperBPE:
    """Byte-level BPE tokenizer of the training run; `encode` returns raw BPE ids (no +4 offset)."""

    def __init__(self, vocab: dict[str, int], merges: list):
        self.vocab = vocab
        self.ranks = {(tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))): i for i, m in enumerate(merges)}
        self.tokens: list[bytes] = [b""] * (max(vocab.values()) + 1)
        for s, i in vocab.items():
            self.tokens[i] = bytes(_BYTE_DECODER[ch] for ch in s)
        for s, i in _ADDED.items():
            self.tokens[i] = s.encode()
        self._split = _split_regex()
        self._piece = lru_cache(65536)(self._piece_ids)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "SuperBPE":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        m = d["model"]
        if m.get("type") != "BPE" or m.get("byte_fallback") or m.get("ignore_merges"):
            raise ValueError(f"{path}: unsupported tokenizer model {m.get('type')}")
        return cls(m["vocab"], m["merges"])

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def _piece_ids(self, piece: str) -> tuple[int, ...]:
        mapped = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
        return tuple(self.vocab[s] for s in _bpe(mapped, self.ranks))

    def _encode_plain(self, text: str, out: list[int]) -> None:
        pos = 0
        for m in self._split.finditer(text):
            a, b = m.span()
            if a == b:
                continue
            if a > pos:
                out.extend(self._piece(text[pos:a]))
            out.extend(self._piece(text[a:b]))
            pos = b
        if pos < len(text):
            out.extend(self._piece(text[pos:]))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        pos = 0
        for m in _ADDED_RX.finditer(text):
            if m.start() > pos:
                self._encode_plain(text[pos:m.start()], out)
            out.append(_ADDED[m.group()])
            pos = m.end()
        if pos < len(text):
            self._encode_plain(text[pos:], out)
        return out

    def decode_bytes(self, ids) -> bytes:
        t = self.tokens
        return b"".join(t[int(i)] for i in ids)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ---- model-id helpers (BPE id + 4)
    def text_ids(self, text: str) -> list[int]:
        return [i + BPE_OFFSET for i in self.encode(text)]

    def chat_text_ids(self, text: str) -> list[int]:
        """Port of `apps/zonos/chat_format.py:chat_text_ids`: free text with every speaker label and pause surface
        mapped to its single id (a pause under the smallest edge is not a token: its surface stays in the text)."""
        out, pos = [], 0
        for m in SPECIAL_SURFACE.finditer(text):
            if m.group("p") is not None:
                k = pause_bucket(float(m.group("p")))
                if k is None:
                    continue
                special = TOKENS[f"pause:{k}"]
            else:
                k = int(m.group("k"))
                if not 1 <= k <= 16:
                    continue
                special = TOKENS[f"{'backchannel' if m.group('bc') else 'speaker'}:{k}"]
            if m.start() > pos:
                out += self.text_ids(text[pos:m.start()])
            out.append(special)
            pos = m.end()
        if pos < len(text):
            out += self.text_ids(text[pos:])
        return out


SPECIAL_SURFACE = re.compile(r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]")


def special_surface(model_id: int) -> str | None:
    """Typed surface of a chat special that may appear in generated text (speaker, backchannel, pause), else None."""
    name = ID_NAMES.get(int(model_id))
    if name is None:
        return None
    kind, _, k = name.partition(":")
    if kind == "speaker":
        return f"[speaker:{k}]"
    if kind == "backchannel":
        return f"[backchannel:speaker:{k}]"
    if kind == "pause":
        return pause_surface(int(k))
    return None


class StreamDecoder:
    """Incremental UTF-8 decoding of model ids: `push(model_id) -> str` returns the newly complete text."""

    def __init__(self, tokenizer: SuperBPE):
        self.tok = tokenizer
        self.buf = b""

    def push_bytes(self, data: bytes) -> str:
        self.buf += data
        # keep an incomplete trailing UTF-8 sequence (at most 3 bytes) for the next push
        n = len(self.buf)
        cut = n
        for back in range(1, min(4, n) + 1):
            b = self.buf[n - back]
            if b & 0xC0 == 0x80:
                continue
            need = 1 if b < 0x80 else 2 if b >> 5 == 0b110 else 3 if b >> 4 == 0b1110 else 4 if b >> 3 == 0b11110 else 1
            if need > back:
                cut = n - back
            break
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out.decode("utf-8", errors="replace")

    def push(self, model_id: int) -> str:
        """Text for one model id: BPE ids are decoded, chat specials become their surface (or nothing)."""
        model_id = int(model_id)
        if BPE_OFFSET <= model_id < BPE_OFFSET + self.tok.vocab_size:
            return self.push_bytes(self.tok.tokens[model_id - BPE_OFFSET])
        surface = special_surface(model_id)
        if surface is None:
            return ""
        return self.flush() + surface

    def flush(self) -> str:
        out, self.buf = self.buf.decode("utf-8", errors="replace"), b""
        return out


def token_bytes(tokenizer: SuperBPE, model_id: int) -> bytes:
    """The text of one model id as bytes: a BPE id's bytes (which may end inside a UTF-8 character), a chat special's
    typed surface, or nothing."""
    model_id = int(model_id)
    if BPE_OFFSET <= model_id < BPE_OFFSET + tokenizer.vocab_size:
        return tokenizer.tokens[model_id - BPE_OFFSET]
    return (special_surface(model_id) or "").encode()


__all__ = ["SuperBPE", "StreamDecoder", "bytes_to_unicode", "get_pairs", "special_surface", "token_bytes",
           "PAUSE_EDGES"]
