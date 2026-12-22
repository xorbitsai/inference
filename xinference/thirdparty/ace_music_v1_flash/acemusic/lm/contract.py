"""Byte-stable prompt format and music-token handoff of the language model."""

from __future__ import annotations

import math
import re
from typing import Any, Protocol

import yaml


def usable_caption(value: Any) -> str | None:
    """Accept text conditions only; missing CoT captions are optional metadata."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
MUSIC_TOKEN_RATE_HZ = 25
MUSIC_TOKEN_VOCAB = 32_768
UNCONDITIONAL_USER_PROMPT = "NO USER INPUT"
MIN_AUTOMATIC_DURATION_SECONDS = 30
MAX_DURATION_SECONDS = 600
MAX_CODE_NEW_TOKENS = MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ
DEFAULT_MAX_CODE_NEW_TOKENS = MAX_CODE_NEW_TOKENS
COT_RETRY_SEED_STRIDE = 1_000_003


class TokenizerLike(Protocol):
    eos_token_id: int | None

    def convert_tokens_to_ids(self, token: str) -> int | None: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


def is_instrumental_lyric(value: Any) -> bool:
    text = str(value or "")
    if not text.strip():
        return True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    caption = caption.strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized_lyrics = lyrics.replace("\r\n", "\n").replace("\r", "\n")
    normalized_lyrics = "\n".join(line.strip() for line in normalized_lyrics.splitlines())
    if is_instrumental_lyric(normalized_lyrics):
        normalized_lyrics = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{normalized_lyrics}\n"[:4096]


def build_chat_prompt(user_prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Serialize without the tokenizer's default completed empty think block.

    The training template (Swift qwen3_5) strips trailing whitespace from the system message, so the
    trained prompt reads "...conditions:<|im_end|>"; the system prompt is stripped here the same way.
    """

    return (
        f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def validate_music_tokenizer(tokenizer: TokenizerLike) -> tuple[int, int]:
    first = tokenizer.convert_tokens_to_ids("<|00000|>")
    last = tokenizer.convert_tokens_to_ids("<|32767|>")
    if first is None or last is None:
        raise ValueError(
            f"checkpoint tokenizer does not expose the complete music-token range: first={first} last={last}"
        )
    first = int(first)
    last = int(last)
    if last - first + 1 != MUSIC_TOKEN_VOCAB:
        raise ValueError(f"music-token range is not 32768 contiguous IDs: first={first} last={last}")
    for raw in (0, 1, 17, 1024, 32767):
        token_id = tokenizer.convert_tokens_to_ids(f"<|{raw:05d}|>")
        if token_id != first + raw:
            raise ValueError(f"music token <|{raw:05d}|> is not contiguous: id={token_id}")
    return first, last


def stop_token_ids(tokenizer: TokenizerLike) -> frozenset[int]:
    values = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
    return frozenset(int(value) for value in values if value is not None and int(value) >= 0)


def cot_stop_token_ids(tokenizer: TokenizerLike) -> frozenset[int]:
    """Stop the planning pass at the same ``</think>`` boundary as the HF producer."""

    marker_ids = tokenizer.encode("</think>", add_special_tokens=False)
    marker_id = tokenizer.convert_tokens_to_ids("</think>")
    if len(marker_ids) != 1 or marker_id is None or marker_ids[0] != int(marker_id):
        raise ValueError(
            "checkpoint tokenizer must encode </think> as one exact special token: "
            f"encoded={marker_ids} converted={marker_id}"
        )
    return stop_token_ids(tokenizer) | {int(marker_id)}


def extract_cot(text: str) -> tuple[str, bool]:
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"CoT YAML must be a mapping, got {type(parsed).__name__}")
    result: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        if key == "timesignature":
            value = str(value)
        result[key] = value
    return result


def code_generation_budget(
    duration_seconds: float,
    *,
    configured_max: int = MAX_CODE_NEW_TOKENS,
) -> int:
    """Exact decode ceiling: no tail allowance and no extra stop-token slot."""

    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"duration_seconds must be finite and in (0, {MAX_DURATION_SECONDS}]")
    budget = math.floor(duration_seconds * MUSIC_TOKEN_RATE_HZ)
    if budget < 2:
        raise ValueError("duration_seconds must allow at least one music-token pair")
    if budget > configured_max:
        raise ValueError(f"duration requires {budget} tokens, exceeds configured_max={configured_max}")
    return budget


def inferred_duration_seconds(cot_metadata: dict[str, Any], *, units_per_second: int) -> float:
    """Decode checkpoint-owned duration units, including the old double-duration bug."""

    if units_per_second not in (1, 2):
        raise ValueError("cot_duration_units_per_second must be 1 or 2")
    value = cot_metadata.get("duration")
    if isinstance(value, bool):
        raise TypeError("CoT duration must be a finite number")
    try:
        duration = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("CoT duration must be a finite number") from error
    if not math.isfinite(duration):
        raise ValueError("CoT duration must be a finite number")
    return duration // 2 if units_per_second == 2 else duration


def automatic_code_generation_budget(
    cot_metadata: dict[str, Any],
    *,
    units_per_second: int = 1,
    configured_max: int = DEFAULT_MAX_CODE_NEW_TOKENS,
) -> tuple[int, float]:
    """Return the music-token ceiling and, separately, the duration used to condition the model."""

    duration = inferred_duration_seconds(cot_metadata, units_per_second=units_per_second)
    ceiling = min(MAX_DURATION_SECONDS, configured_max / MUSIC_TOKEN_RATE_HZ)
    resolved = max(MIN_AUTOMATIC_DURATION_SECONDS, min(duration, ceiling))
    return code_generation_budget(ceiling, configured_max=configured_max), resolved


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Change only one YAML value of the plan, or add the field when the plan has none.

    Preserve caption wrapping, key order, whitespace, and the trained think boundary.
    """

    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    body = cot_text[start:end]
    node = yaml.compose(body)
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("CoT YAML must be a mapping")
    matches = [v for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"CoT YAML has duplicate {key} fields")
    if matches:
        field = matches[0]
        return cot_text[: start + field.start_mark.index] + value + cot_text[start + field.end_mark.index :]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def replace_cot_duration(cot_text: str, duration_seconds: float, *, units_per_second: int) -> str:
    """Change only the YAML duration value before encoding the music prefix.

    The null CFG stream remains empty and is never rewritten.
    """

    if units_per_second not in (1, 2):
        raise ValueError("cot_duration_units_per_second must be 1 or 2")
    code_generation_budget(duration_seconds)
    return replace_cot_field(cot_text, "duration", format(duration_seconds * units_per_second, ".15g"))


def cot_retry_seed(actual_seed: int, retry_index: int) -> int:
    if retry_index < 0:
        raise ValueError(f"retry_index must be non-negative, got {retry_index}")
    return actual_seed + retry_index * COT_RETRY_SEED_STRIDE


def raw_music_tokens_from_ids(
    token_ids: list[int],
    *,
    music_token_id_offset: int,
    music_token_id_max: int,
) -> list[int]:
    return [
        token_id - music_token_id_offset
        for token_id in token_ids
        if music_token_id_offset <= token_id <= music_token_id_max
    ]
