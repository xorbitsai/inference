"""Spoken form of speech input (zyphra-textnorm): "It costs $5.32." -> "It costs five dollars thirty two cents."

Opt-in: text is normalized only when a request names its language. Speaker labels and pause tags pass through as
typed."""

from __future__ import annotations

import zyphra_textnorm

from .tokenizer import SPECIAL_SURFACE

# English names accepted next to the codes (the reference servers take names such as "English" or "Chinese")
_NAMES = {
    "english": "en", "german": "de", "spanish": "es", "french": "fr", "italian": "it", "portuguese": "pt",
    "japanese": "ja", "chinese": "zh", "mandarin": "zh", "korean": "ko", "dutch": "nl", "polish": "pl",
    "turkish": "tr", "ukrainian": "uk", "czech": "cs", "danish": "da", "finnish": "fi", "greek": "el",
    "norwegian": "nb", "bokmål": "nb", "norwegian bokmål": "nb", "romanian": "ro", "slovak": "sk", "bulgarian": "bg",
    "hebrew": "he", "thai": "th", "tagalog": "tl", "filipino": "tl", "malay": "ms", "georgian": "ka", "tamil": "ta",
    "gujarati": "gu", "kannada": "kn", "malayalam": "ml", "punjabi": "pa", "odia": "or", "oriya": "or",
    "russian": "ru", "swedish": "sv", "hungarian": "hu", "arabic": "ar", "vietnamese": "vi", "indonesian": "id",
    "hindi": "hi", "bengali": "bn", "telugu": "te", "marathi": "mr", "urdu": "ur",
}
_KEEP, _END = "\ue000", "\ue001"        # zyphra-textnorm keeps the text between these as typed
_NORMALIZER = zyphra_textnorm.Normalizer()


def language_code(language: str | None) -> str | None:
    """The normalizer's code for `language`: a code (``de``), a locale (``pt-BR``) or an English name (``German``).
    None, ``""`` and ``"auto"`` mean no language (the text is left as typed); anything else unsupported raises
    ValueError."""
    if language is None:
        return None
    key = language.strip().lower().replace("_", "-")
    if key in ("", "auto"):
        return None
    code = _NAMES.get(key, key.split("-")[0])
    if not zyphra_textnorm.supported(code):
        raise ValueError(f"unsupported language {language!r}; use a code ({', '.join(zyphra_textnorm.LANGUAGES)}) "
                         f"or its English name")
    return code


def normalize(text: str, code: str) -> str:
    """Spoken form of `text` in the language `code` (from `language_code`); `[speaker:k]`, `[backchannel:speaker:k]`
    and `[pause:x]` stay as typed."""
    kept = SPECIAL_SURFACE.sub(lambda m: _KEEP + m.group(0) + _END, text)
    return _NORMALIZER.normalize(kept, code).replace(_KEEP, "").replace(_END, "")
