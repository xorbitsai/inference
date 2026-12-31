# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Decode SGLang SSE and classify scheduler aborts."""

import json
from typing import AsyncGenerator, AsyncIterable, Dict, List, Optional

# Bound the work between yields even when the consumer falls behind.
MAX_COALESCED_DELTAS = 8


async def iter_stream_events(
    reads: AsyncIterable[bytes], coalesce: bool
) -> AsyncGenerator[Dict, None]:
    """Combine plain text deltas already available in the same SGLang SSE read."""
    tail = b""
    event: Optional[Dict] = None
    sent_text = False
    pending: List[Dict] = []

    def flush() -> Dict:
        # Usage counters are cumulative, even in incremental mode.
        last = pending[-1]
        if len(pending) > 1:
            last["text"] = "".join(item["text"] for item in pending)
        pending.clear()
        return last

    async for block in reads:
        # A read can split a UTF-8 character or contain multiple HTTP chunks.
        lines = (tail + block).split(b"\n")
        tail = lines.pop()
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == b"[DONE]":
                if pending:
                    yield flush()
                return
            try:
                event = json.loads(payload)
            except ValueError:
                if pending:
                    yield flush()
                raise
            if not isinstance(event, dict) or not isinstance(
                event.get("meta_info"), dict
            ):
                if pending:
                    yield flush()
                raise RuntimeError("SGLang returned an invalid stream event")
            if coalesce:
                meta = event["meta_info"]
                text = event.get("text")
                if (
                    sent_text
                    and text
                    and "prompt_tokens" in meta
                    and "completion_tokens" in meta
                    and not meta.get("finish_reason")
                    and not meta.get("output_token_logprobs")
                ):
                    pending.append(event)
                    if len(pending) == MAX_COALESCED_DELTAS:
                        yield flush()
                    continue
                if pending:
                    yield flush()
                if text:
                    sent_text = True
            yield event
        # Flush before awaiting network I/O, including a partially filled batch.
        if pending:
            yield flush()

    # Some backends omit [DONE] after a terminal event. A transport EOF
    # without either marker must not become a successful completion.
    reason = event["meta_info"].get("finish_reason") if event else None
    if isinstance(reason, dict):
        reason = reason.get("type")
    if reason is None or str(reason).lower() == "none":
        raise RuntimeError("SGLang stream ended without a terminal event")


def is_abort_notification(meta: Dict, emitted: int = 0) -> bool:
    """A scheduler abort can echo cumulative output without prefill usage."""
    reason = meta.get("finish_reason")
    if isinstance(reason, dict):
        if reason.get("type") != "abort":
            return False
        status = reason.get("status_code")
        if isinstance(status, int) and status >= 400:
            raise RuntimeError(f"SGLang aborted: {reason.get('message') or status}")
    elif reason != "abort":
        return False
    # A normal decode can finish with an abort and a genuine last delta.
    count = meta.get("completion_tokens")
    return (
        meta.get("prompt_tokens") is None
        or count is None
        or (emitted > 0 and count <= emitted)
    )
