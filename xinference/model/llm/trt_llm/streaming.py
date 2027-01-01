# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Coalesce only text deltas already queued by TRT-LLM."""

import time
from typing import AsyncGenerator, Callable, Optional

from ....types import CompletionChunk

_MAX_DELTAS = 8
_MAX_CHARS = 4096
_MAX_SECONDS = 0.001


async def coalesce_text(
    chunks: AsyncGenerator[CompletionChunk, None], empty: Callable[[], bool]
) -> AsyncGenerator[CompletionChunk, None]:
    # The request is the queue's only reader. Never pop native events here:
    # __anext__ owns detokenization, errors and the mutable result handle.
    sent_text = False
    pending: Optional[CompletionChunk] = None
    count = 0
    deadline = 0.0
    try:
        async for chunk in chunks:
            choices = chunk["choices"]
            choice = choices[0] if len(choices) == 1 else None
            text = choice.get("text") if choice else None
            if (
                not sent_text
                or not text
                or not choice
                or choice["finish_reason"] is not None
                or choice["index"] != 0
            ):
                if pending is not None:
                    yield pending
                    pending = None
                if text:
                    sent_text = True
                yield chunk
                continue

            if pending is not None:
                previous = pending["choices"][0]["text"]
                if len(previous) + len(text) <= _MAX_CHARS:
                    choice["text"] = previous + text
                else:
                    yield pending
                    count = 0
                pending = None
            else:
                count = 0
            count += 1
            if (
                count >= _MAX_DELTAS
                or len(choice["text"]) >= _MAX_CHARS
                or empty()
                or (count > 1 and time.monotonic() >= deadline)
            ):
                yield chunk
            else:
                if count == 1:
                    deadline = time.monotonic() + _MAX_SECONDS
                pending = chunk
    except Exception:
        if pending is not None:
            yield pending
        raise
    if pending is not None:
        yield pending
