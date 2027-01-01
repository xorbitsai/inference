# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Lossless conversion of SGLang scores to OpenAI chat logprobs."""

from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

from ....types import (
    ChatCompletionLogprob,
    ChatCompletionTopLogprob,
    CompletionLogprobs,
)
from ..utils import _token_logprob_bytes


def extract_entry(
    entry: Any,
) -> Tuple[Optional[float], Optional[str]]:
    """Pull (logprob, decoded_text) from one sglang logprob tuple.

    sglang emits each sampled/top position as a ``(logprob, token_id,
    token_text)`` 3-tuple when ``return_text_in_logprobs`` is set (text
    is ``None`` on versions without that flag); older releases used a
    ``(token_id, logprob)`` pair. After the JSON round-trip from the
    engine logprobs are floats and token ids are ints, so when the arity
    is ambiguous we identify the logprob by type. Returns ``(None, None)``
    on any shape we cannot read safely -- no fabricated probabilities.
    """
    if not isinstance(entry, (list, tuple)) or not entry:
        return None, None
    if len(entry) >= 3:
        return entry[0], entry[2]
    if len(entry) == 2:
        if isinstance(entry[0], float):
            return entry[0], None
        if isinstance(entry[1], float):
            return entry[1], None
    return None, None


class SGLangLogprobs(dict):
    """Chat can represent distinct candidates with the same decoded text.

    Keep these rows off the public legacy completion payload. Only ambiguous
    rows need the original token IDs and a separate chat representation.
    """

    def __init__(self, scores: CompletionLogprobs):
        super().__init__(scores)
        self.chat_rows: Dict[int, ChatCompletionLogprob] = {}
        self.fragments: List[
            Tuple[int, Union[ChatCompletionLogprob, ChatCompletionTopLogprob]]
        ] = []

    def _record_bytes(
        self,
        entry: Any,
        item: Union[ChatCompletionLogprob, ChatCompletionTopLogprob],
    ) -> None:
        text = item["token"]
        if "�" not in text:
            item["bytes"] = _token_logprob_bytes(text)
        elif len(entry) >= 3 and isinstance(entry[1], int):
            self.fragments.append((entry[1], item))

    def add_row(self, index: int, entry: Any, top: Any) -> None:
        score = self["token_logprobs"][index]
        if score is None:
            return
        alternatives: List[ChatCompletionTopLogprob] = []
        if isinstance(top, dict):
            # Older engines supplied a mapping with no token IDs.
            top = [(value, None, label) for label, value in top.items()]
        for alt in top or []:
            lp, label = extract_entry(alt)
            if label is None or lp is None:
                continue
            candidate: ChatCompletionTopLogprob = {
                "token": label,
                "logprob": max(float(lp), -9999.0),
                "bytes": None,
            }
            self._record_bytes(alt, candidate)
            alternatives.append(candidate)
        row: ChatCompletionLogprob = {
            "token": self["tokens"][index],
            "logprob": score,
            "bytes": None,
            "top_logprobs": alternatives,
        }
        self._record_bytes(entry, row)
        self.chat_rows[index] = row

    def resolve_bytes(self, tokenizer: Any) -> None:
        from tokenizers.decoders import ByteLevel

        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        if not isinstance(getattr(backend, "decoder", None), ByteLevel):
            return
        decoder = _byte_decoder()
        for token_id, item in self.fragments:
            if token_id < 0:
                continue
            piece = backend.id_to_token(token_id)
            if piece and all(char in decoder for char in piece):
                item["bytes"] = [decoder[char] for char in piece]


@lru_cache(maxsize=1)
def _byte_decoder() -> Dict[str, int]:
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    return {char: byte for byte, char in bytes_to_unicode().items()}


def join_logprobs(
    parts: Sequence[Union[CompletionLogprobs, SGLangLogprobs]],
) -> Optional[CompletionLogprobs]:
    """Join buffered tool scores. The incoming text offsets are already absolute."""
    if not parts:
        return None
    if len(parts) == 1:
        return cast(CompletionLogprobs, parts[0])
    result = SGLangLogprobs(
        CompletionLogprobs(
            tokens=[], token_logprobs=[], top_logprobs=[], text_offset=[]
        )
    )
    for part in parts:
        if isinstance(part, SGLangLogprobs):
            base = len(result["tokens"])
            result.chat_rows.update(
                {base + i: row for i, row in part.chat_rows.items()}
            )
        for field, values in part.items():
            result[field].extend(values)
    return cast(CompletionLogprobs, result)
