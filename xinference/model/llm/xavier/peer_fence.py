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
"""Fence a replica's KV cache against peer reads before it is removed.

While a fence is in place, the replica's transfer actor admits no new peer
reads: no snapshot reservations and no GPU sends. Peers recompute instead.
The supervisor waits until reads that started before the fence are done.
"""

import time
from contextlib import contextmanager
from typing import Iterator


def set_peer_fence(actor, seconds: float) -> None:
    """Fence ``actor`` for ``seconds``; ``seconds <= 0`` lifts the fence."""
    actor._peer_lease_fence_until_v1 = (
        time.monotonic() + seconds if seconds > 0 else 0.0
    )


def peer_reads_fenced(actor) -> bool:
    return time.monotonic() < getattr(actor, "_peer_lease_fence_until_v1", 0.0)


def is_peer_lease(actor, lease: str) -> bool:
    # Consumers name their leases "<consumer rank>:<id>".
    consumer, sep, _ = lease.partition(":")
    return bool(sep) and consumer.isdigit() and int(consumer) != actor._rank


def peer_lease_fenced(actor, lease: str) -> bool:
    return peer_reads_fenced(actor) and is_peer_lease(actor, lease)


@contextmanager
def peer_read(actor) -> Iterator[None]:
    """Count a peer read that does not hold a snapshot lease, such as a GPU send."""
    actor._peer_reads_v1 = getattr(actor, "_peer_reads_v1", 0) + 1
    try:
        yield
    finally:
        actor._peer_reads_v1 -= 1


def active_peer_reads(actor) -> int:
    return getattr(actor, "_peer_reads_v1", 0)
