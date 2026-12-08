# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""OpenAI's usage shape on ``/v1/chat/completions`` streams.

With ``stream_options.include_usage`` OpenAI sends ``usage: null`` on every
chunk with choices and the totals once, on a final chunk with empty choices.
Engines also put usage on the finish_reason chunk, and the model actor reads
it there for its token metrics, so the API normalizes the wire output here,
after the actor and for every engine.
"""

import json
from typing import Any, Mapping, Optional


def nulls_choice_usage(body: Mapping[str, Any]) -> bool:
    """Whether a chat stream gets usage only on its final usage-only chunk.

    ``continuous_usage_stats`` asks for running usage on every chunk instead.
    """
    options = body.get("stream_options")
    return (
        isinstance(options, dict)
        and options.get("include_usage") is True
        and options.get("continuous_usage_stats") is not True
    )


def _chunk(data: bytes) -> Optional[dict]:
    if not data.startswith(b"data:"):
        return None
    payload = data[5:].strip()
    if not payload or b"\n" in payload:
        return None
    try:
        chunk = json.loads(payload)
    except ValueError:
        return None
    return chunk if isinstance(chunk, dict) else None


def null_choice_usage(item: Any) -> Any:
    """Set ``usage`` to null on one SSE chat chunk that has choices.

    Other items (usage-only chunks, errors, ``[DONE]``, anything not a single
    JSON ``data:`` event) pass through unchanged.
    """
    if isinstance(item, str):
        data = item.encode("utf-8")
    elif isinstance(item, (bytes, bytearray)):
        data = bytes(item)
    else:
        return item
    chunk = _chunk(data)
    if chunk is None or not chunk.get("choices"):
        return item
    if "usage" in chunk and chunk["usage"] is None:
        return item
    chunk["usage"] = None
    encoded = b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8")
    encoded += b"\r\n\r\n"
    return encoded.decode("utf-8") if isinstance(item, str) else encoded
