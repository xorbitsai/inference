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
import asyncio
import logging
import struct
import time
from functools import lru_cache
from typing import Awaitable, Callable, Hashable, List, Optional, Tuple

import xxhash
from xoscar.errors import ActorNotExist, ServerClosed

from ....cache_isolation import cache_scope

# The peer that owns a remote KV lease is confirmed gone, for example after
# its replica was drained and removed: its actor, or anything listening at
# its address, no longer exists. Its blocks went away together with it.
PEER_GONE_ERRORS = (ActorNotExist, ConnectionRefusedError)
# The request may not have reached a live peer. Releases are idempotent, so
# they are sent again.
PEER_TRANSIENT_ERRORS = (ServerClosed, ConnectionError, TimeoutError)
PEER_RELEASE_ATTEMPTS = 3
PEER_RELEASE_RETRY_DELAY = 0.05
# After the immediate attempts, keep retrying in the background: an owner that
# stays reachable must not keep a pin that a manual drain waits for.
PEER_RELEASE_RETAIN_DELAY = 1.0
PEER_RELEASE_RETAIN_MAX_DELAY = 30.0
PEER_RELEASE_RETAIN_SECONDS = 600.0

logger = logging.getLogger(__name__)


def is_peer_gone(error: BaseException) -> bool:
    """Whether ``error`` confirms that the remote Xavier rank no longer exists."""
    return isinstance(error, PEER_GONE_ERRORS)


async def release_on_peer(release: Callable[[], Awaitable[object]]) -> bool:
    """Run an idempotent release RPC on a peer rank.

    Returns False when the peer is confirmed gone. Ambiguous transport errors
    are retried a bounded number of times, so that a live owner does not keep
    a pin that a drain would wait for; the last one is raised.
    """
    for attempt in range(PEER_RELEASE_ATTEMPTS):
        try:
            await release()
            return True
        except Exception as error:
            if is_peer_gone(error):
                return False
            if (
                not isinstance(error, PEER_TRANSIENT_ERRORS)
                or attempt + 1 == PEER_RELEASE_ATTEMPTS
            ):
                raise
        await asyncio.sleep(PEER_RELEASE_RETRY_DELAY * 2**attempt)
    return True


async def release_on_peer_or_retain(
    actor, key: Hashable, release: Callable[[], Awaitable[object]]
) -> bool:
    """Like :func:`release_on_peer`, but never fails on transport errors.

    When the immediate attempts end in an ambiguous transport error, the
    release is retained on ``actor`` and retried in the background, outside
    the caller's request path. Returns False when the peer is confirmed gone.
    """
    try:
        return await release_on_peer(release)
    except PEER_TRANSIENT_ERRORS as error:
        logger.warning(
            "Release %s did not reach its peer (%r); retrying in the background",
            key,
            error,
        )
        retain_peer_release(actor, key, release)
        return True


def retain_peer_release(
    actor, key: Hashable, release: Callable[[], Awaitable[object]]
) -> None:
    """Retry an idempotent peer release in the background until it lands."""
    tasks = getattr(actor, "_retained_peer_releases_v1", None)
    if tasks is None:
        tasks = {}
        setattr(actor, "_retained_peer_releases_v1", tasks)
    if key in tasks:
        return

    async def retry() -> None:
        deadline = time.monotonic() + PEER_RELEASE_RETAIN_SECONDS
        delay = PEER_RELEASE_RETAIN_DELAY
        try:
            while True:
                await asyncio.sleep(delay)
                try:
                    await release_on_peer(release)
                    return
                except PEER_TRANSIENT_ERRORS:
                    if time.monotonic() >= deadline:
                        raise
                delay = min(delay * 2, PEER_RELEASE_RETAIN_MAX_DELAY)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Gave up retrying release %s", key, exc_info=True)
        finally:
            tasks.pop(key, None)

    tasks[key] = asyncio.get_running_loop().create_task(retry())


def hash_block_tokens(
    is_first_block: bool,
    prev_block_hash: Optional[int],
    cur_block_token_ids: List[int],
    extra_hash: Optional[int] = None,
    none_hash: int = -1,
    cache_salt: Optional[str] = None,
) -> int:
    """
    Computes a stable hash value corresponding to the contents of a block
    and the contents of the preceding block(s), using xxhash instead of
    Python hash() for cross-process stability.
    """

    if prev_block_hash is None:
        prev_block_hash = none_hash
    if extra_hash is None:
        extra_hash = none_hash

    return _hash_block_tokens(
        is_first_block,
        int(prev_block_hash) & 0xFFFFFFFFFFFFFFFF,
        tuple(cur_block_token_ids),
        int(extra_hash) & 0xFFFFFFFFFFFFFFFF,
        cache_scope(cache_salt),
    )


@lru_cache(maxsize=16384)
def _hash_block_tokens(
    is_first_block: bool,
    prev_block_hash: int,
    cur_block_token_ids: Tuple[int, ...],
    extra_hash: int,
    scope: Optional[str] = None,
) -> int:
    # Cache whole hash inputs, including the predecessor. Identical token
    # chunks at different prefix positions must not share a content address.
    # The bounded cache retains no request or tensor storage.

    buf = bytearray()

    # 0. hash version
    buf += b"v1"

    # 1. is_first_block: bool -> 1 byte
    buf += struct.pack("<?", is_first_block)

    # 2. prev_block_hash: int64
    buf += struct.pack("<Q", int(prev_block_hash) & 0xFFFFFFFFFFFFFFFF)

    # 3. token count: uint32
    buf += struct.pack("<I", len(cur_block_token_ids))

    # 4. token ids: int32[]
    buf += struct.pack(
        f"<{len(cur_block_token_ids)}i", *(int(tid) for tid in cur_block_token_ids)
    )

    # 5. extra_hash: int64
    buf += struct.pack("<Q", int(extra_hash) & 0xFFFFFFFFFFFFFFFF)

    if scope is not None:
        buf += b"cache-salt-v1" + bytes.fromhex(scope)

    # xxhash64, fixed seed for determinism
    return xxhash.xxh64_intdigest(bytes(buf), seed=0)
