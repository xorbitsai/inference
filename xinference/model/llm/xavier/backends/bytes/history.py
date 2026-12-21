# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Canonical, historical prefix pages in LMCache, separate from live P/D KV."""

import asyncio
import logging
import re
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

import torch

from ...contract import KVCacheContract
from ..torch.backend import SnapshotBackend, create_snapshot_backend
from ..torch.storage import XavierCacheActor
from .fragments import CanonicalFragments

if TYPE_CHECKING:
    from ..lmcache import ScaleInReservation

logger = logging.getLogger(__name__)


class XavierHistoryCacheActor(XavierCacheActor, CanonicalFragments):
    """Expose owned canonical bytes while LMCache manages CPU and L2 storage."""

    _store: Optional[SnapshotBackend]
    _namespace: Optional[str]
    _page_elements: int

    def __init__(self, cache_backend: dict):
        if cache_backend.get("name") != "lmcache":
            raise ValueError("Xavier history requires the LMCache backend")
        super().__init__(cache_backend["config"]["cpu_bytes"], cache_backend)
        self._protect_scale_in = False
        self._wire_namespace: Optional[str] = None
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

    # The bytes RPC returns capabilities rather than the native Torch namespace.
    def configure(self, contract: dict) -> dict:  # type: ignore[override]
        metadata = KVCacheContract.from_dict(contract)
        self._canonical_contract = metadata
        super().configure(
            contract,
            {
                "layout": "layer_first",
                "physical_layout": "canonical-layer-kv-token-head-dimension",
                "hash_format": "sglang-storage-chain-v1",
                "version": 1,
            },
        )
        self._wire_namespace = metadata.fingerprint
        assert self._store is not None
        return {
            "namespace": self._wire_namespace,
            "capacity_pages": min(4096, self._store.get_stats()["directory_capacity"]),
            "max_keys": 4096,
        }

    def configure_pages(self, namespace: str, page_bytes: int) -> dict:
        """Opaque engine-owned chunks, including complete hybrid-state groups.

        The engine supplies a fingerprint containing its physical layout and
        checkpoint identity. Xavier transports the bytes without interpreting
        attention or recurrent state.
        """
        if (
            not isinstance(namespace, str)
            or not re.fullmatch(r"[0-9a-f]{64}", namespace)
            or type(page_bytes) is not int
            or page_bytes <= 0
            or page_bytes % 2
        ):
            raise ValueError("Invalid Xavier opaque page geometry or namespace")
        if self._namespace is not None:
            if (
                self._namespace != namespace
                or self._wire_namespace != namespace
                or self._page_elements * 2 != page_bytes
            ):
                raise ValueError("Xavier cache namespace differs between replicas")
        else:
            self._page_elements = page_bytes // 2
            self._store = create_snapshot_backend(
                self.capacity_bytes // page_bytes,
                self._backend_name,
                self._backend_options,
                namespace=f"{self._deployment}-{namespace[:16]}",
                schema={"page": ((self._page_elements,), torch.float16)},
                protect_scale_in=self._protect_scale_in,
            )
            self._namespace = self._wire_namespace = namespace
        assert self._store is not None
        return {
            "namespace": namespace,
            "capacity_pages": min(4096, self._store.get_stats()["directory_capacity"]),
            "max_keys": 4096,
        }

    def _keys(self, namespace, keys, limit=4096):
        if self._wire_namespace is None or namespace != self._wire_namespace:
            raise ValueError("Unregistered or incompatible Xavier history namespace")
        if (
            not isinstance(keys, (list, tuple))
            or len(keys) > limit
            or any(
                not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key)
                for key in keys
            )
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Invalid Xavier history page keys")
        return super()._keys(self._namespace, keys, limit)

    def put(self, namespace, keys, pages, start=0):
        self._keys(namespace, keys)
        page_bytes = self._page_elements * 2
        if (
            type(start) is not int
            or not 0 <= start <= len(keys)
            or len(keys) - start != len(pages)
            or any(type(page) is not bytes or len(page) != page_bytes for page in pages)
        ):
            raise ValueError("Xavier history page geometry differs from its contract")
        # Only the missing suffix owns a new snapshot. Refresh prefix metadata
        # without reading its payload back from CPU memory or external storage.
        self._store.ready_keys(self._keys(namespace, list(reversed(keys[:start]))))
        carriers = [
            torch.frombuffer(bytearray(page), dtype=torch.uint8) for page in pages
        ]
        return super().put(namespace, keys[start:], carriers)

    async def get(self, namespace, keys):
        self._keys(namespace, keys)
        result = []
        # Disk history may exceed the transient CPU staging capacity. Read
        # bounded chunks rather than silently truncating a valid long prefix.
        batch_size = max(
            1, min(self._store.capacity, 16 * 1024**2 // (self._page_elements * 2))
        )
        for offset in range(0, len(keys), batch_size):
            pages = await super().get(namespace, keys[offset : offset + batch_size])
            for page in pages:
                if page is None:
                    return result
                result.append(page.numpy().tobytes())
        return result

    def contains(self, namespace, keys):
        storage_keys = self._keys(namespace, keys)
        ready = set(self._store.ready_keys(storage_keys))
        return [key in ready for key in storage_keys]

    async def verified_pages(self, namespace: str, keys: list[str]) -> list[bool]:
        storage_keys = self._keys(namespace, keys)
        if not keys:
            return []
        assert self._store is not None
        if self._protect_scale_in:
            from ..lmcache import LMCacheSnapshotBackend

            assert isinstance(self._store, LMCacheSnapshotBackend)
            return await self._store.scale_in_presence(storage_keys)
        # Reconcile the entire candidate suffix as well: a later missing page
        # must not retain an optimistic directory entry that skips its rewrite.
        present: list[bool] = []
        for start in range(0, len(keys), self._store.capacity):
            pages = await super().get(
                namespace, keys[start : start + self._store.capacity]
            )
            present.extend(page is not None for page in pages)
        return present

    async def verified_prefix(self, namespace: str, keys: list[str]) -> int:
        present = await self.verified_pages(namespace, keys)
        return next((i for i, found in enumerate(present) if not found), len(present))

    def begin_scale_in(self) -> str:
        """Issue a lease before the donor starts copying, even for an empty cache."""
        lease = uuid4().hex
        self._renew_scale_in(lease, [])
        return lease

    async def reserve_scale_in(
        self, namespace: str, keys: list[str], lease: str
    ) -> bool:
        storage_keys = self._keys(namespace, keys)
        if not isinstance(lease, str) or not re.fullmatch(r"[0-9a-f]{32}", lease):
            raise ValueError("Invalid Xavier scale-in lease")
        async with self._scale_in_lock:
            current = self._scale_in_leases.get(lease)
            if current is None:
                # Rollback can reach storage before a delayed donor RPC.
                return False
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

    def get_stats(self):
        return {**super().get_stats(), "namespace": self._wire_namespace}
