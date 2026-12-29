# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Worker-side lease and optional one-hop handoff of unsubmitted chat work."""

import asyncio
import logging
import time
import uuid
from typing import Awaitable, Callable, Coroutine, Optional

from async_timeout import timeout

from ...constants import xl_prefill_reselect_enabled, xl_prefill_routing_enabled
from ...core.exceptions import PrefillRedirect

logger = logging.getLogger(__name__)
XL_TOKENS = 524288
_RENEW_SECONDS = 0.7
_RPC_SECONDS = 0.25


async def release_offer(offer: PrefillRedirect) -> None:
    try:
        async with timeout(_RPC_SECONDS):
            await offer.model.release_chat_reservation(offer.reservation_id)
    except Exception:
        # A lost reply is also bounded by the target actor's reservation TTL.
        logger.debug("Cannot return peer prefill slot", exc_info=True)


class LargePrefillClient:
    def __init__(self, notify: Callable[[str, str], Awaitable[str]], reselect=None):
        self.notify = notify
        self.reselect = reselect
        self.rpc_stats = {
            "reselect_attempts": 0.0,
            "reselect_rpc_seconds": 0.0,
            "reselect_timeouts": 0.0,
            "reselect_errors": 0.0,
        }
        self.tasks: set[asyncio.Task] = set()
        # Ordered by local queue entry. Only a live XL heartbeat can offer
        # a slot, so idle replicas never poll the supervisor for each waiter.
        self.waiting: dict[asyncio.Future, tuple] = {}

    @classmethod
    def for_replica(cls, address: str, uid: str) -> Optional["LargePrefillClient"]:
        if not xl_prefill_routing_enabled():
            return None
        ref = None

        async def notify(ticket: str, action: str) -> str:
            nonlocal ref
            if ref is None:
                import xoscar as xo

                from ...core.supervisor import SupervisorActor

                ref = await xo.actor_ref(
                    address=address, uid=SupervisorActor.default_uid()
                )
            try:
                return await ref.large_prefill_event(uid, ticket, action)
            except Exception:
                ref = None
                raise

        async def reselect(ticket, route, deadline, rid):
            return await ref.reselect_prefill(uid, ticket, route, deadline, rid)

        enabled = xl_prefill_reselect_enabled()
        return cls(notify, reselect if enabled else None)

    def spawn(self, coro: Coroutine) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def send(self, ticket: str, action: str) -> str:
        try:
            async with timeout(_RPC_SECONDS):
                return await self.notify(ticket, action)
        except Exception:
            logger.debug("XL Prefill %s unavailable", action, exc_info=True)
            return "skip"

    def offer_oldest(self, ticket: str, closed: Optional[asyncio.Event] = None) -> None:
        now = time.monotonic()
        for future, (waiter, route, deadline) in self.waiting.items():
            if (
                not future.done()
                and not waiter.ready.done()
                and now - waiter.since >= 0.1
                and now + _RPC_SECONDS < deadline
            ):
                self.spawn(self._offer(ticket, future, route, deadline, closed))
                break

    async def _offer(self, ticket, future, route, deadline, closed):
        rid = "pr-" + uuid.uuid4().hex
        started = time.monotonic()
        try:
            async with timeout(_RPC_SECONDS):
                remaining = deadline - time.monotonic()
                peer = await self.reselect(ticket, route, time.time() + remaining, rid)
        except asyncio.TimeoutError:
            self.rpc_stats["reselect_timeouts"] += 1
            return
        except Exception:
            self.rpc_stats["reselect_errors"] += 1
            logger.debug("XL peer unavailable", exc_info=True)
            return
        finally:
            # A scrape during the RPC must not split the count from its duration.
            self.rpc_stats["reselect_attempts"] += 1
            self.rpc_stats["reselect_rpc_seconds"] += time.monotonic() - started
        if peer is not None:
            offer = PrefillRedirect(peer, rid)
            if (
                future.done()
                or future not in self.waiting
                or time.monotonic() >= deadline
                or (closed is not None and closed.is_set())
            ):
                await release_offer(offer)
            else:
                future.set_result(offer)


class LargePrefillLease:
    """Announce only confirmed XL submissions, ending at first output."""

    def __init__(self, client: LargePrefillClient):
        self.client = client
        self._closed = asyncio.Event()
        client.spawn(self._run())

    def close(self) -> None:
        self._closed.set()

    async def _run(self) -> None:
        ticket = uuid.uuid4().hex
        action = "start"
        try:
            while not self._closed.is_set():
                if await self.client.send(ticket, action) != "grant":
                    break
                if not self._closed.is_set() and self.client.waiting:
                    self.client.offer_oldest(ticket, self._closed)
                action = "renew"
                try:
                    async with timeout(_RENEW_SECONDS):
                        await self._closed.wait()
                except asyncio.TimeoutError:
                    pass
        finally:
            await self.client.send(ticket, "finish")
