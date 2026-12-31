# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""LMCache handoff leases shared by tensor and byte page stores."""

import asyncio
import logging
import re
from typing import TYPE_CHECKING
from uuid import uuid4

from .storage import XavierCacheActor

if TYPE_CHECKING:
    from ..lmcache import ScaleInReservation

logger = logging.getLogger(__name__)


class LMCacheReplicaActor(XavierCacheActor):
    def __init__(self, cache_backend: dict):
        if cache_backend.get("name") != "lmcache":
            raise ValueError("Xavier history requires the LMCache backend")
        super().__init__(cache_backend["config"]["cpu_bytes"], cache_backend)
        self._scale_in_leases: dict[
            str, tuple[list["ScaleInReservation"], asyncio.TimerHandle]
        ] = {}
        self._scale_in_lock = asyncio.Lock()

    def enable_scale_in(self) -> None:
        from ..lmcache import check_lmcache_scale_in_available

        if self._store is not None:
            raise RuntimeError("Enable LMCache scale-in before configuring pages")
        check_lmcache_scale_in_available()
        self._protect_scale_in = True

    def begin_scale_in(self) -> str:
        """Issue a lease before the donor starts copying, even for an empty cache."""
        lease = uuid4().hex
        self._renew_scale_in(lease, [])
        return lease

    async def reserve_scale_in(
        self, namespace: str, keys: list[str], lease: str
    ) -> bool:
        storage_keys = self._keys(namespace, keys, limit=4096)
        if not isinstance(lease, str) or not re.fullmatch(r"[0-9a-f]{32}", lease):
            raise ValueError("Invalid Xavier scale-in lease")
        async with self._scale_in_lock:
            current = self._scale_in_leases.get(lease)
            if current is None:
                # Rollback can reach storage before a delayed donor RPC.
                return False
            if not storage_keys:
                # An idle rank can have no complete pages. LMCache rejects
                # empty filesystem lookups, but the lease must still be live.
                return True
            assert self._store is not None
            reserve = getattr(self._store, "reserve_scale_in", None)
            if reserve is None:
                raise RuntimeError(
                    "The cache backend cannot reserve a scale-in handoff"
                )
            reservation = await reserve(storage_keys)
            if reservation is None:
                return False
            self._renew_scale_in(lease, current[0] + [reservation])
            return True

    def _renew_scale_in(self, lease, batches):
        current = self._scale_in_leases.get(lease)
        if current is not None:
            current[1].cancel()
        loop = asyncio.get_running_loop()

        async def expire():
            async with self._scale_in_lock:
                active = self._scale_in_leases.get(lease)
                if active is not None and active[1] is timer:
                    self._release_scale_in(lease)

        timer = loop.call_later(180, lambda: loop.create_task(expire()))
        self._scale_in_leases[lease] = (batches, timer)

    async def renew_scale_in(self, lease: str) -> bool:
        async with self._scale_in_lock:
            current = self._scale_in_leases.get(lease)
            if current is None:
                return False
            for batch in current[0]:
                batch.renew()
            self._renew_scale_in(lease, current[0])
            return True

    async def release_scale_in(self, lease: str) -> None:
        async with self._scale_in_lock:
            self._release_scale_in(lease)

    def _release_scale_in(self, lease: str) -> None:
        held = self._scale_in_leases.pop(lease, None)
        if held is not None:
            batches, timer = held
            timer.cancel()
            for batch in batches:
                try:
                    batch.release()
                except Exception:
                    logger.warning(
                        "Failed to release a scale-in cache batch", exc_info=True
                    )

    async def __pre_destroy__(self):
        for lease in list(self._scale_in_leases):
            await self.release_scale_in(lease)
        await super().__pre_destroy__()
