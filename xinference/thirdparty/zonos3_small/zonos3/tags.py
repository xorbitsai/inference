"""Request text cleaned of markup, with its bracket tags left as written.

A square-bracket tag is plain text to the model, and the training text holds each one in many spellings: the 251 most
frequent tags of the 2026-12-01 tag census include ``[Laughter]``, ``[laugh]`` and ``[laughs]``, ``[breath]``,
``[Whispering]`` and ``[calm neutral tone]``. ``normalize`` therefore passes every ``[tag]`` through exactly as typed,
as the sglang-omni server does: respelling one (``[breath]`` -> ``[Breath]``) would replace a spelling the model
learned with one it rarely or never saw. ``[speaker:k]``, ``[speaker k]``, ``[backchannel:speaker:k]`` and
``[pause:x]`` pass through too; they are the only tags that become control tokens (``tokenizer.chat_text_ids``).

What ``normalize`` changes is everything that is not a square-bracket tag: markup (``<b>``, ``<br>``), ``**bold**``,
ruby annotations, hex colour codes and invisible characters are removed; an event written in another notation takes
its bracket form (``<laugh>`` and ``［笑］`` -> ``[Laughter]``, ``TAG_VOCAB``); ``*[gasps]*`` loses its asterisks; and
numbered speaker labels of other formats (``[Speaker 1]``, ``[SPEAKER_1]``) become ``[speaker 1]``.

The markup rules are a port of the corpus-independent part of ``normalize_transcript_tags`` in the training code
(brackets-v1, 2026-11-27).
"""

from __future__ import annotations

import difflib
import re

TAG_VOCAB = {
    # VibeVoice ASR (podindex, yodas3 / voxpopuli / workbook vibevoice_transcript)
    "music": "Music", "humansounds": "Human Sounds", "environmentalsounds": "Environmental Sounds", "noise": "Noise",
    "speech": "Speech", "silence": "Silence", "laughter": "Laughter", "lyric": "Lyric", "lyrics": "Lyric",
    "buzzer": "Buzzer", "unintelligiblespeech": "Unintelligible Speech", "unintelligible": "Unintelligible Speech",
    "inaudible": "Unintelligible Speech", "soundeffect": "Sound Effect", "beep": "Beep", "bleep": "Bleep",
    "applause": "Applause", "clapping": "Applause", "cheering": "Cheer", "cheer": "Cheer", "cheers": "Cheer",
    "click": "Click", "clicking": "Click", "hardspeech": "Unintelligible Speech",
    # laughter family
    "laugh": "Laughter", "laughs": "Laughter", "laughing": "Laughter", "audiencelaughter": "Laughter",
    "chuckle": "Chuckle", "chuckles": "Chuckle", "chuckling": "Chuckle", "giggle": "Giggle", "giggles": "Giggle",
    "giggling": "Giggle", "snicker": "Snicker", "snickers": "Snicker", "cackle": "Cackle", "cackles": "Cackle",
    # breath / voice / body
    "breath": "Breath", "breathing": "Breath", "breathes": "Breath", "inhale": "Breath", "inhales": "Breath",
    "deepbreath": "Breath", "heavybreath": "Heavy Breath", "heavybreathing": "Heavy Breath", "exhale": "Exhale",
    "exhales": "Exhale", "sigh": "Sigh", "sighs": "Sigh", "sighing": "Sigh", "gasp": "Gasp", "gasps": "Gasp",
    "gasping": "Gasp", "pant": "Pant", "pants": "Pant", "panting": "Pant", "yawn": "Yawn", "yawns": "Yawn",
    "yawning": "Yawn", "cough": "Cough", "coughs": "Cough", "coughing": "Cough", "sneeze": "Sneeze",
    "sneezes": "Sneeze", "sniff": "Sniff", "sniffs": "Sniff", "sniffle": "Sniff", "sniffles": "Sniff",
    "throatclearing": "Throat Clearing", "clearsthroat": "Throat Clearing", "clearingthroat": "Throat Clearing",
    "snort": "Snort", "snorts": "Snort", "hiss": "Hiss", "hisses": "Hiss", "moan": "Moan", "moans": "Moan",
    "moaning": "Moan", "groan": "Groan", "groans": "Groan", "groaning": "Groan", "grunt": "Grunt", "grunts": "Grunt",
    "grunting": "Grunt", "growl": "Growl", "growls": "Growl", "growling": "Growl", "whimper": "Whimper",
    "whimpers": "Whimper", "whimpering": "Whimper", "sob": "Sob", "sobs": "Sob", "sobbing": "Sob", "cry": "Cry",
    "cries": "Cry", "crying": "Cry", "scream": "Scream", "screams": "Scream", "screaming": "Scream",
    "shriek": "Shriek", "shrieks": "Shriek", "shout": "Shout", "shouts": "Shout", "shouting": "Shout",
    "whisper": "Whisper", "whispers": "Whisper", "whispering": "Whisper", "humming": "Humming", "hum": "Humming",
    "kiss": "Kiss", "kissing": "Kiss", "gag": "Gag", "gagging": "Gag", "gulp": "Gulp", "hiccup": "Hiccup",
    "snoring": "Snoring", "mouthsound": "Mouth Sound", "mouthsounds": "Mouth Sound", "lipsmack": "Mouth Sound",
    "smack": "Mouth Sound", "tongueclick": "Mouth Sound", "mouthclick": "Mouth Sound", "shushing": "Shush",
    "shush": "Shush", "shh": "Shush",
    # interjection tags (Gemini): kept as their own events
    "pff": "Pff", "pfft": "Pff", "phew": "Phew", "tsk": "Tsk", "grr": "Grr", "argh": "Argh", "psst": "Psst",
    "hmph": "Hmph", "scoff": "Scoff",
    # pauses / hesitation / overlap
    "shortpause": "Short Pause", "longpause": "Long Pause", "pause": "Pause", "hesitation": "Hesitation",
    "fil": "Hesitation", "crosstalk": "Crosstalk",
    # MAGICDATA-style markers (voxbox)
    "spk": "Human Sounds", "nps": "Speech", "ens": "Environmental Sounds", "*": "Unintelligible Speech",
    # localized names of the large events (subtitle / ASR output in podindex, yodas3, top-pods-intl, reazon, ...)
    "risas": "Laughter", "risos": "Laughter", "rires": "Laughter", "rire": "Laughter", "lacht": "Laughter",
    "lachen": "Laughter", "gelächter": "Laughter", "tertawa": "Laughter", "risata": "Laughter", "risate": "Laughter",
    "смех": "Laughter", "смеётся": "Laughter", "смеется": "Laughter", "сміх": "Laughter", "gülüşmeler": "Laughter",
    "笑": "Laughter", "笑い": "Laughter", "笑声": "Laughter", "웃음": "Laughter", "ضحك": "Laughter",
    "aplausos": "Applause", "applaus": "Applause", "applaudissements": "Applause", "aplausi": "Applause",
    "аплодисменты": "Applause", "拍手": "Applause", "música": "Music", "musica": "Music", "musik": "Music",
    "musique": "Music", "музыка": "Music", "音楽": "Music", "音乐": "Music", "음악": "Music", "موسيقى": "Music",
    "تردد": "Hesitation", "hésitation": "Hesitation", "検閲": "Bleep",
    # omnilingualasr misspellings too short for the fuzzy match
    "nosie": "Noise", "noises": "Noise", "niose": "Noise", "laugther": "Laughter", "sound": "Sound Effect",
    "soundeffects": "Sound Effect",
}
# misspellings seen in angle tags (hestitaion, unintelligable, ...): fuzzy match against these keys only
_FUZZY_KEYS = ("hesitation", "unintelligible", "unintelligiblespeech")
# filled pauses written inside an angle tag (<um>, <mhm>): the sound itself, so the word stays as plain text
_FILLED = {"um", "uh", "uhm", "umm", "er", "erm", "eh", "ah", "hm", "hmm", "mm", "mmm", "mhm", "uhhuh", "èè", "ɛɛ",
           "ee", "aa", "oo"}

_SPEAKER_VARIANT = re.compile(r"\[(?:Speaker|SPEAKER)[ _:]?(\d{1,2})\]|\[speaker_?(\d{1,2})\]")
_FOREIGN_SPEAKER = re.compile(r"<spk:\s?\d+>|\[(?:SPEAKER|Speaker)[ _]?(?:\d{1,2}|[A-Z])\]|\[speaker_\d{1,2}\]|"
                              r"(?m:^[ \t]*\*\*[^*\n]{1,40}:\*\*[ \t]*)")
_WHISPER_SPECIAL = re.compile(r"<\|[^<>|\n]{0,40}\|>")
_RUBY = re.compile(r"<r[^<>]*>(.*?)</r>", re.S)                  # VN furigana <r{reading}>base</r>
_RUBY_RT = re.compile(r"<rt>.*?</rt>|<rp>.*?</rp>", re.S)          # HTML ruby annotation (dropped, base kept)
_FURIGANA = re.compile(r"(?<=[\u3400-\u9fff\uf900-\ufaff\u3005\u3006])<[\u3040-\u30ff]{1,12}>")   # 気<き>に入<い>って
_MARKUP = re.compile(r"</?(?:b|i|u|s\d*|d|em|strong|br|p|span|font|color|size|ruby|rb|sup|sub|center|div|title|ix|"
                     r"@[\w.]+)(?:[\s=#][^<>]*)?/?>|</>", re.I)
_HEX_COLOR = re.compile(r"\[[0-9A-Fa-f]{6,8}\]")
_ANGLE = re.compile(r"<([^<>\n]{1,60})>")
_SQUARE = re.compile(r"\[([^\[\]\n]{0,80})\]")
_FW_SQUARE = re.compile(r"［([^［］\n]{1,60})］|【([^【】\n]{1,60})】")
_STAR_TAG = re.compile(r"\*+(\[[^\[\]\n]{1,60}\])\*+")
_BOLD = re.compile(r"\*\*([^*\n]{1,200})\*\*")
_WORD = r"[^\W\d_](?:[^\W\d_]|['\-]){0,30}"
_EVENT_LIKE = re.compile(_WORD + r"(?: " + _WORD + r"){0,3}")       # 1-4 words of letters (', - inside)
_DROP_CHARS = dict.fromkeys(
    [c for c in range(0x20) if c not in (0x09, 0x0A, 0x0D)] + [0x7F] + list(range(0x80, 0xA0))
    + [0x00AD, 0x200B, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2060, 0x2061, 0x2066, 0x2067,
       0x2068, 0x2069, 0xFEFF, 0xFFFD] + list(range(0xE000, 0xF900))
)
_DROP_CHARS[0x0D] = " "
_SPACES = re.compile(r"[ \t　]{2,}")
_CJK_CHAR = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\u0e00-\u0eff\u1000-\u109f"
                       r"\u1780-\u17ff]")


def _gap(m: re.Match) -> str:
    """Replacement for removed markup: a space only between two letters/digits of a spaced script (word<br>word), so
    CJK text is not split and nothing doubles up."""
    left = m.string[m.start() - 1] if m.start() > 0 else " "
    right = m.string[m.end()] if m.end() < len(m.string) else " "
    if left.isalnum() and right.isalnum() and not _CJK_CHAR.match(left) and not _CJK_CHAR.match(right):
        return " "
    return ""


def _key(content: str) -> str:
    return re.sub(r"[\s_\-]+", "", content.strip().casefold())


def canonical_tag(content: str, fuzzy: bool = False) -> str | None:
    """'[X]' for a known event name, else None."""
    key = _key(content)
    name = TAG_VOCAB.get(key)
    if name is None and fuzzy and len(key) >= 8:
        hit = difflib.get_close_matches(key, _FUZZY_KEYS, n=1, cutoff=0.8)
        name = TAG_VOCAB[hit[0]] if hit else None
    return f"[{name}]" if name else None


def _title(content: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in content.split())


def _angle(m: re.Match) -> str:
    inner = m.group(1).strip()
    canon = canonical_tag(inner, fuzzy=True)
    if canon:
        return canon
    if _key(inner) in _FILLED:
        return inner
    if len(inner) > 1 and _EVENT_LIKE.fullmatch(inner) and not _CJK_CHAR.search(inner):
        return "[" + _title(inner) + "]"          # an unknown event annotation (<mouth sound>, ...)
    return _gap(m)                                # markup / icons / anything else: removed


def _square(m: re.Match) -> str:
    if not m.group(1).strip():
        return _gap(m)                            # "[ ]"
    return m.group(0)                             # a tag reaches the model as written (module doc)


def _fullwidth(m: re.Match) -> str:
    inner = m.group(1) or m.group(2)
    return canonical_tag(inner) or inner          # ［笑］ / ［拍手］ are events; other ［...］ / 【...】 are words


def normalize(text: str) -> str:
    """``text`` without markup, its square-bracket tags as written (module doc)."""
    if not text:
        return text
    text = text.translate(_DROP_CHARS)
    if "[" in text:
        text = _SPEAKER_VARIANT.sub(lambda m: f"[speaker {m[1] or m[2]}]", text)
    if "<" in text or "[" in text or "**" in text:
        text = _FOREIGN_SPEAKER.sub(_gap, text)
    if "<" in text:
        text = _WHISPER_SPECIAL.sub(_gap, text)
        text = _RUBY_RT.sub("", text)
        text = _RUBY.sub(lambda m: m.group(1), text)
        text = _FURIGANA.sub("", text)
        text = _MARKUP.sub(_gap, text)
        text = _ANGLE.sub(_angle, text)
    if "［" in text or "【" in text:
        text = _FW_SQUARE.sub(_fullwidth, text)
    if "*" in text:
        text = _STAR_TAG.sub(lambda m: m.group(1), text)
        text = _BOLD.sub(lambda m: m.group(1), text)
    if "[" in text:
        text = _HEX_COLOR.sub(_gap, text)
        text = _SQUARE.sub(_square, text)
    return _SPACES.sub(" ", text).strip()
