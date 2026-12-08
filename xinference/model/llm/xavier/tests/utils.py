# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Storage stand-in and L2 controls used by Xavier integration tests."""

import asyncio
import json
import os
from pathlib import Path

import torch

from ..backends import lmcache
from ..backends.bytes.history import XavierHistoryCacheActor
from ..backends.torch.storage import XavierCacheActor


class MemoryStorage:
    def __init__(self, config, namespace, page_bytes, alignment=1):
        self.pages = {}
        self.namespace = namespace
        self.stopped = self.closed = False

    def store(self, key, page):
        self.pages[key] = page.clone()
        return True

    def store_pages(self, pages, *, page_bytes=None):
        for key, parts in pages:
            self.pages[key] = torch.cat(
                [
                    (part if isinstance(part, torch.Tensor) else torch.tensor(part))
                    .reshape(-1)
                    .view(torch.uint8)
                    for part in parts
                ]
            )
        return [key for key, _ in pages]

    def load(self, keys, *, page_bytes=None):
        pages = {key: self.pages[key].clone() for key in keys if key in self.pages}
        return pages, set(keys) - pages.keys(), 0, len(pages)

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def mock_lmcache_backend(monkeypatch, namespace="deployment", cpu_bytes=8192):
    storages = []

    class Storage(MemoryStorage):
        def __init__(self, *args):
            super().__init__(*args)
            storages.append(self)

    monkeypatch.setattr(lmcache, "_LMCacheStorage", Storage)
    monkeypatch.setattr(lmcache, "check_lmcache_available", lambda: None)
    return {
        "name": "lmcache",
        "config": {
            "cpu_bytes": cpu_bytes,
            "disk_bytes": 32768,
            "disk_path": "/cache",
        },
        "namespace": namespace,
    }, storages


class DiskCacheActor(XavierCacheActor):
    async def force_disk_reads(self):
        """Drain filesystem writes and remove L1 objects before the consumer runs."""
        store = self._pools or self._store
        storage = store._storage
        deadline = asyncio.get_running_loop().time() + 30
        while True:
            controllers = storage.manager.report_status()["store_controllers"].values()
            if len(list(storage._disk_path.rglob("*.data"))) >= store.get_stats()[
                "pages"
            ] and all(
                state["pending_keys_count"] == 0 and state["in_flight_task_count"] == 0
                for state in controllers
            ):
                break
            assert (
                asyncio.get_running_loop().time() < deadline
            ), "Disk writes did not drain"
            await asyncio.sleep(0.05)
        storage.manager.clear()


class DiskHistoryCacheActor(XavierHistoryCacheActor):
    async def fill_l1_below_watermark(self, count):
        """Keep unrelated pages resident while a larger prefix streams from L2."""
        storage = self._store._storage
        manager = storage.manager
        keys = [storage._key(10**9 + i) for i in range(count)]
        reserved = manager.reserve_write(keys, storage._layout)
        assert len(reserved) == count
        for obj in reserved.values():
            obj.tensor.zero_()
        storage.finish_write(reserved)
        deadline = asyncio.get_running_loop().time() + 10
        while any(
            state["pending_keys_count"] or state["in_flight_task_count"]
            for state in manager.report_status()["store_controllers"].values()
        ):
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.05)

    async def evict_l2_pages(self, namespace=None, keys=None):
        """Leave Xavier's directory stale after evicting this actor's objects."""
        await self.force_disk_reads()
        storage = self._store._storage
        selected = self._store._known if keys is None else self._keys(namespace, keys)
        for _, adapter in storage.manager.l2_adapters():
            adapter.delete([storage._key(key) for key in selected])

    async def force_disk_reads(self):
        await DiskCacheActor.force_disk_reads(self)
        # A store can finish just before LMCache releases its final L1 lock.
        # Wait for actual eviction so L2 evidence excludes remaining L1 hits.
        manager = self._store._storage.manager
        deadline = asyncio.get_running_loop().time() + 10
        while any(
            s["total_object_count"]
            for s in manager.report_status()["l1_managers"].values()
        ):
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.05)
            manager.clear()


def mooncake_backend_config(cpu_bytes=64 << 20):
    """Read explicit test-service configuration; ordinary CI needs no Mooncake."""
    import pytest

    location = os.environ.get("XINFERENCE_TEST_MOONCAKE_CONFIG")
    if not location:
        pytest.skip("requires XINFERENCE_TEST_MOONCAKE_CONFIG JSON file")
    return dict(
        l2_backend="mooncake",
        cpu_bytes=cpu_bytes,
        storage_bytes=128 << 20,
        read_timeout=10,
        mooncake_config=json.loads(Path(location).read_text()),
    )


class RemoteCacheActor(XavierCacheActor):
    async def force_remote_reads(self):
        storage = self._store._storage
        deadline = asyncio.get_running_loop().time() + 30
        while any(
            state["pending_keys_count"] or state["in_flight_task_count"]
            for state in storage.manager.report_status()["store_controllers"].values()
        ):
            assert (
                asyncio.get_running_loop().time() < deadline
            ), "Remote writes did not drain"
            await asyncio.sleep(0.05)
        storage.manager.clear()
