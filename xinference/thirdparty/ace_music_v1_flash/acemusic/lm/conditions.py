"""Text conditions handed from the language model to the DiT."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
CAPTION_PROMPT = """# Instruction
{}

# Caption
{}

# Metas
{}<|endoftext|>
"""
LYRIC_PROMPT = """# Languages
{}

# Lyric
{}<|endoftext|>
"""


@dataclass(frozen=True)
class Condition:
    caption: str
    lyrics: str
    duration_seconds: float
    bpm: Any = None
    timesignature: Any = None
    keyscale: Any = None
    vocal_language: Any = None
    caption_source: str = "cot"


# The vocal languages the DiT was trained with; "zxx" marks an instrumental.
TRAINING_LANGUAGES = (
    "en",
    "es",
    "pt",
    "ja",
    "fr",
    "ru",
    "ko",
    "de",
    "it",
    "tr",
    "id",
    "pl",
    "th",
    "hi",
    "sv",
    "vi",
    "ar",
    "he",
    "nl",
    "zh",
    "nb",
    "uk",
    "el",
    "tl",
    "fi",
    "hu",
    "cs",
    "hr",
    "da",
    "ca",
    "ro",
    "ms",
    "fa",
    "sr",
    "pa",
    "bn",
    "af",
    "ta",
    "az",
    "sk",
    "sw",
    "zu",
    "lv",
    "te",
    "bg",
    "lt",
    "kk",
    "is",
    "ur",
    "la",
)
_identifier = None


def dit_language(planned: Any, lyrics: str) -> str:
    """The DiT's language line, written as in training: always one language code.

    Training gave the language of the lyrics, or "zxx" for an instrumental, and never "N/A".
    The language model's plan often leaves the language out or writes "unknown". So lyrics
    with no words outside [section] tags are "zxx"; otherwise the plan's first code; when the
    plan has none, the lyrics' language as py3langid identifies it among the training
    languages. Romanized lyrics (Japanese in romaji, for example) cannot be told apart.
    """
    global _identifier
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    if _identifier is None:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier

        _identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        _identifier.set_languages(list(TRAINING_LANGUAGES))
    return _identifier.classify(words)[0]


def _meta_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


def format_condition(condition: Condition) -> tuple[str, str]:
    timesignature = _meta_text(condition.timesignature)
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    metadata = (
        f"- bpm: {_meta_text(condition.bpm)}\n"
        f"- timesignature: {timesignature}\n"
        f"- keyscale: {_meta_text(condition.keyscale)}\n"
        f"- duration: {math.ceil(condition.duration_seconds)} seconds\n"
    )
    prompt_text = CAPTION_PROMPT.format(
        MUSIC_TOKEN_TASK_INSTRUCTION,
        condition.caption,
        metadata,
    )
    lyric_text = LYRIC_PROMPT.format(
        dit_language(condition.vocal_language, condition.lyrics),
        condition.lyrics,
    )
    return prompt_text, lyric_text
