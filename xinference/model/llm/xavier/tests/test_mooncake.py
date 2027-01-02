# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux

import json
import os
import sys
import threading
import time
from collections import OrderedDict, namedtuple
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from ..backends import lmcache
from ..backends.config import normalize_cache_backend
from ..backends.torch.backend import create_snapshot_backend
from ..backends.torch.snapshot import KVSnapshotStore


def mooncake_options(**overrides):
    config = dict(
        l2_backend="mooncake",
        cpu_bytes=4096,
        storage_bytes=4096,
        read_timeout=0.1,
        mooncake_config=dict(
            local_hostname="client",
            metadata_server="http://127.0.0.1:18080/metadata",
            master_server_addr="127.0.0.1:15051",
            protocol="tcp",
            global_segment_size=16 << 20,
        ),
    )
    config.update(overrides)
    return config


@pytest.mark.parametrize(
    "overrides",
    [
        {"l2_backend": "unknown"},
        {"storage_bytes": True},
        {"storage_bytes": 0},
        {"disk_path": "/cache"},
        {"disk_bytes": 8192},
        {"mooncake_config": []},
        {"mooncake_config": {"protocol": "tcp"}},
        {
            "mooncake_config": {
                **mooncake_options()["mooncake_config"],
                "protocol": "unknown",
            }
        },
        {
            "mooncake_config": {
                **mooncake_options()["mooncake_config"],
                "global_segment_size": True,
            }
        },
        {"mooncake_config": {**mooncake_options()["mooncake_config"], "extra": {}}},
    ],
)
def test_invalid_mooncake_configuration(overrides):
    with pytest.raises(ValueError):
        normalize_cache_backend("lmcache", mooncake_options(**overrides))


def test_storage_selection_preserves_filesystem_defaults():
    _, config = normalize_cache_backend(
        "lmcache", dict(disk_path="/cache", disk_bytes=8192)
    )
    assert "l2_backend" not in config  # Keep legacy launch options unchanged.
    original = mooncake_options()
    _, config = normalize_cache_backend("lmcache", original)
    assert config["mooncake_config"]["global_segment_size"] == str(16 << 20)
    assert original["mooncake_config"]["global_segment_size"] == 16 << 20
    with pytest.raises(ValueError, match="require l2_backend"):
        normalize_cache_backend(
            "lmcache", dict(disk_path="/cache", disk_bytes=8192, mooncake_config={})
        )


_REMOTE_CONFIGS = {
    "s3": dict(
        s3_endpoint="s3://bucket.s3.us-west-2.amazonaws.com",
        s3_region="us-west-2",
        s3_num_io_threads=4,
        s3_prefer_http2=False,
    ),
    "redis": dict(host="redis", port=6379, num_workers=2),
    "valkey": dict(
        startup_nodes="first:6379,second:6379",
        cluster_mode=True,
        tls_enable=True,
        ttl_seconds=3600,
    ),
    "aerospike": dict(hosts="server:3000", namespace="cache", default_ttl_seconds=0),
}


def remote_options(backend, **overrides):
    config = {
        "l2_backend": backend,
        "storage_bytes": 4096,
        "cpu_bytes": 4096,
        f"{backend}_config": {**_REMOTE_CONFIGS[backend], **overrides},
    }
    return config


@pytest.mark.parametrize(
    "backend, invalid",
    [
        ("s3", dict(s3_endpoint="https://host/bucket")),
        ("s3", dict(s3_endpoint="s3://user:password@bucket.s3.host")),
        ("s3", dict(s3_endpoint="bucket.example.com:65536")),
        ("s3", dict(s3_region=" ")),
        ("s3", dict(s3_num_io_threads=True)),
        ("s3", dict(disable_tls="false")),
        ("s3", dict(aws_secret_access_key="secret")),
        ("redis", dict(host="redis://example")),
        ("redis", dict(port=65536)),
        ("redis", dict(port=False)),
        ("redis", dict(num_workers=0)),
        ("redis", dict(password="secret")),
        ("valkey", dict(startup_nodes="host:6379,missing-port")),
        ("valkey", dict(cluster_mode=False)),
        ("valkey", dict(database_id=0)),
        ("valkey", dict(ttl_seconds=-1)),
        ("valkey", dict(request_timeout=float("nan"))),
        ("valkey", dict(tls_enable=1)),
        ("aerospike", dict(hosts="server:0")),
        ("aerospike", dict(default_ttl_seconds=-1)),
        ("aerospike", dict(write_timeout_ms=0)),
        ("aerospike", dict(namespace="")),
    ],
)
def test_invalid_remote_options(backend, invalid):
    with pytest.raises(ValueError) as error:
        normalize_cache_backend("lmcache", remote_options(backend, **invalid))
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("backend", _REMOTE_CONFIGS)
def test_remote_requires_one_matching_setup_and_budget(backend):
    config = remote_options(backend)
    for missing in ("storage_bytes", f"{backend}_config"):
        with pytest.raises(ValueError):
            normalize_cache_backend(
                "lmcache", {k: v for k, v in config.items() if k != missing}
            )
    for invalid in (
        dict(disk_path="/cache"),
        dict(disk_bytes=4096),
        dict(mooncake_config={}),
        dict(storage_bytes=True),
        {f"{backend}_config": {}},
        {f"{backend}_config": {"type": "plugin"}},
    ):
        with pytest.raises(ValueError):
            normalize_cache_backend("lmcache", {**config, **invalid})


@pytest.fixture
def storage_runtime(monkeypatch):
    """Exercise our real adapter constructor without native optional libraries."""
    pool = {}
    managers = []

    def config(*args, **kwargs):
        return SimpleNamespace(args=args, **kwargs)

    class Manager:
        def __init__(self, options):
            self.options = options
            self.pending = {}
            self.closed = False
            self.attached = True
            self.listener = None
            self._lock = threading.Lock()
            self._key_sizes = {}
            self._client = self._pool = self
            self._store_controllers = {
                0: SimpleNamespace(report_status=self.store_status)
            }
            self.connection_disabled = False
            self.offline = False
            self.deleted = []
            self.finished_owners = []
            managers.append(self)

        def reserve_write(self, keys, layout):
            count = layout.args[0][0][0]
            self.pending.update(
                {
                    key: SimpleNamespace(tensor=torch.empty(count, dtype=torch.uint8))
                    for key in keys
                }
            )
            return {key: self.pending[key] for key in keys}

        def finish_write(self, keys, l1_owners=None):
            self.finished_owners.append(l1_owners)
            for key in keys:
                pool[key] = self.pending.pop(key).tensor.clone()
                self._key_sizes[key] = pool[key].numel()

        def store_status(self):
            return {
                "pending_keys_count": len(self.pending),
                "in_flight_task_count": 0,
            }

        def report_status(self):
            return {
                "connection_disabled": self.connection_disabled,
                "store_controllers": {"l1": self.store_status()},
            }

        def l2_adapters(self):
            return [(SimpleNamespace(index=0), self)] if self.attached else []

        def register_l2_listener(self, listener):
            self.listener = listener

        def delete_l2_adapter(self, index, timeout):
            assert index == 0
            self.attached = False

        def delete_l1_keys(self, keys):
            return len(keys), 0

        def delete(self, keys):
            self.deleted.extend(keys)
            if self.connection_disabled:
                return
            removed = [key for key in keys if pool.pop(key, None) is not None]
            if removed:
                self._notify_keys_deleted(
                    removed, [self._key_sizes.pop(k) for k in removed]
                )

        def _notify_keys_deleted(self, keys, sizes):
            if self.listener is not None:
                self.listener.on_l2_keys_deleted(keys)

        def _wire_key(self, key):
            return key

        def submit_exists(self, key):
            future = Future()
            if self.offline:
                future.set_exception(ConnectionError())
            else:
                future.set_result(key in pool)
            return future

        def submit_batch_exists(self, keys):
            self.results = [
                (
                    7,
                    not self.offline,
                    "offline" if self.offline else "",
                    [not self.offline and k in pool for k in keys],
                )
            ]
            threading.Thread(target=self._client.drain_completions).start()
            return 7

        def drain_completions(self):
            return self.results

        def close(self):
            self.closed = True

    modules = {
        "lmcache.v1.distributed.api": dict(
            ObjectKey=namedtuple("Key", "chunk_hash model_name kv_rank"),
            GroupedObjectKeys=config,
            PrefetchTaskSpec=config,
            MemoryLayoutDesc=config,
        ),
        "lmcache.v1.distributed.config": dict(
            EvictionConfig=config,
            L1ManagerConfig=config,
            L1MemoryManagerConfig=config,
            StorageManagerConfig=config,
        ),
        "lmcache.v1.distributed.l2_adapters.config": dict(L2AdaptersConfig=config),
        "lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter": dict(
            _object_key_to_string=lambda key: key
        ),
        "lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter": dict(
            FSNativeL2AdapterConfig=config
        ),
        "lmcache.v1.distributed.l2_adapters.mooncake_store_l2_adapter": dict(
            MooncakeStoreL2AdapterConfig=config
        ),
        "lmcache.v1.distributed.storage_manager": dict(StorageManager=Manager),
        "lmcache.lmcache_mooncake": dict(LMCacheMooncakeClient=object),
        "lmcache.lmcache_fs": dict(LMCacheFSClient=object),
    }
    for backend, module, cls in (
        ("redis", "resp", "RESPL2AdapterConfig"),
        ("valkey", "valkey", "ValkeyL2AdapterConfig"),
        ("aerospike", "aerospike", "AerospikeL2AdapterConfig"),
        ("s3", "s3", "S3L2AdapterConfig"),
    ):
        modules[f"lmcache.v1.distributed.l2_adapters.{module}_l2_adapter"] = {
            cls: SimpleNamespace(
                from_dict=lambda opts, name=backend: config(name=name, **opts)
            )
        }
    modules["lmcache.lmcache_redis"] = dict(LMCacheRedisClient=object)
    modules["lmcache.lmcache_aerospike"] = dict(LMCacheAerospikeClient=object)
    modules["glide_sync"] = {}
    modules["boto3"] = {}
    for prefix in ("RESP", "VALKEY", "AEROSPIKE"):
        for field in ("USERNAME", "PASSWORD"):
            monkeypatch.delenv(f"LMCACHE_{prefix}_{field}", raising=False)
    for name, attrs in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    monkeypatch.setattr(lmcache, "check_lmcache_available", lambda: None)
    return pool, managers


def make_storage(namespace="first", *, backend="mooncake", **overrides):
    options = mooncake_options() if backend == "mooncake" else remote_options(backend)
    _, config = normalize_cache_backend("lmcache", {**options, **overrides})
    return lmcache._LMCacheStorage(config, namespace, 16)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retain,policies,expected",
    [
        (True, ["default", "skip_l1"], "default"),
        (False, ["default", "skip_l1"], "skip_l1"),
        (False, ["default"], "default"),
        (False, None, "default"),
    ],
)
async def test_lmcache_staging_can_release_l2_buffers(
    storage_runtime, monkeypatch, retain, policies, expected
):
    _, managers = storage_runtime
    monkeypatch.setitem(
        sys.modules,
        "lmcache.v1.distributed.storage_controllers.prefetch_policy",
        (
            SimpleNamespace(get_registered_prefetch_policies=lambda: policies)
            if policies is not None
            else None
        ),
    )
    backend = create_snapshot_backend(
        1,
        "lmcache",
        mooncake_options(),
        namespace="staging",
        schema={"page": ((8,), torch.float16)},
        retain_prefetched_pages=retain,
    )
    try:
        assert managers[0].options.prefetch_policy == expected
    finally:
        await backend.close()


@pytest.mark.parametrize("owner_api", [False, True])
def test_store_finishes_write_with_installed_lmcache_api(
    storage_runtime, monkeypatch, owner_api
):
    pool, managers = storage_runtime
    if owner_api:
        # LMCache 0.5.7 identifies the L1 manager that reserved each object.
        monkeypatch.setattr(
            sys.modules["lmcache.v1.distributed.storage_manager"],
            "l1_owners_of",
            lambda objects: {key: 3 for key in objects},
            raising=False,
        )
    storage = make_storage()
    page = torch.arange(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page)
        key = storage._key(1)
        assert managers[0].finished_owners == [{key: 3} if owner_api else None]
        assert torch.equal(pool[key], page)
    finally:
        storage.close()


@pytest.mark.parametrize(
    "cuda, cpu_bytes, private, size",
    [
        (False, 10**10, False, 10**10),
        (True, 4096, False, 4096),
        (True, 2 << 30, True, 2 << 30),
        # The allocator would round this up and hand out unreported memory.
        (True, 10**10, True, 149 * (64 << 20)),
    ],
)
def test_large_l1_is_private_memory_with_cuda(
    storage_runtime, monkeypatch, cuda, cpu_bytes, private, size
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    _, managers = storage_runtime
    storage = make_storage(cpu_bytes=cpu_bytes)
    try:
        options = managers[0].options.l1_manager_config.args[0]
        assert options.use_lazy is private
        # All of it is usable at once, not after a background expansion.
        assert options.init_size_in_bytes == options.size_in_bytes == size
    finally:
        storage.close()


def test_l1_memory_is_settled_once_allocated(storage_runtime, monkeypatch):
    memory = SimpleNamespace(ptr=1 << 20, size=1 << 30)
    manager = sys.modules["lmcache.v1.distributed.storage_manager"].StorageManager
    monkeypatch.setattr(manager, "l1_memory_desc", memory, raising=False)
    calls = []
    for name in ("stop_numa_balancing", "keep_from_children"):
        monkeypatch.setattr(
            lmcache, name, lambda *args, name=name: calls.append((name, *args))
        )
    make_storage().close()
    assert calls == [
        ("stop_numa_balancing", memory.ptr, memory.size),
        ("keep_from_children", memory.ptr, memory.size),
    ]


def test_mooncake_uses_native_l2_without_requiring_filesystem_extension(
    storage_runtime, monkeypatch
):
    monkeypatch.setitem(sys.modules, "lmcache.lmcache_fs", None)
    pool, managers = storage_runtime
    first, second = make_storage(), make_storage("second")
    page = torch.arange(16, dtype=torch.uint8)
    try:
        assert first.store(1, page) and second.store(1, page + 1)
        assert len(pool) == 2
        adapter = managers[0].options.l2_adapter_config.args[0][0]
        assert adapter.setup_config["protocol"] == "tcp"
        first.close()
        assert list(pool) == [second._key(1)]
        assert torch.equal(pool[second._key(1)], page + 1)
        assert managers[0].closed
    finally:
        second.close()
    assert not pool


@pytest.mark.parametrize("backend", _REMOTE_CONFIGS)
def test_remote_storage_uses_selected_adapter_and_isolates_keys(
    storage_runtime, monkeypatch, backend
):
    pool, managers = storage_runtime
    for module in ("lmcache.lmcache_fs", "lmcache.lmcache_mooncake"):
        monkeypatch.setitem(sys.modules, module, None)
    _, config = normalize_cache_backend("lmcache", remote_options(backend))
    first = lmcache._LMCacheStorage(config, "first", 16)
    second = lmcache._LMCacheStorage(config, "second", 16)
    page = torch.arange(16, dtype=torch.uint8)
    try:
        adapter = managers[0].options.l2_adapter_config.args[0][0]
        assert adapter.name == backend
        for key, value in _REMOTE_CONFIGS[backend].items():
            assert getattr(adapter, key) == value
        assert first.store(1, page) and second.store(1, page + 1)
        first.close()
        assert list(pool) == [second._key(1)]
        assert not managers[0].attached
        assert torch.equal(pool[second._key(1)], page + 1)
    finally:
        second.close()
    assert not pool


def test_remote_batches_separate_page_sizes_and_drain_locked_writes(storage_runtime):
    pool, _ = storage_runtime
    _, config = normalize_cache_backend("lmcache", remote_options("redis"))
    storage = lmcache._LMCacheStorage(config, "mixed", 16)
    sizes = [16, 8]
    attempts = []

    def retire(objects):
        attempts.append(set(objects))
        return (1, 1) if len(attempts) == 1 else (1, 0)

    storage.manager.delete_l1_keys = retire
    try:
        for key, size in enumerate(sizes):
            page = torch.zeros(size, dtype=torch.uint8)
            assert storage.store_pages([(key, [page])], page_bytes=size) == [key]
        keys = set(pool)
        assert len({key.model_name for key in keys}) == 2
        assert keys == {storage._key(0), storage._key(1, 8)}
    finally:
        storage.close()
    assert attempts == [keys, keys]
    assert not pool


def test_remote_miss_keeps_ownership_for_batched_cleanup(storage_runtime, monkeypatch):
    pool, _ = storage_runtime
    monkeypatch.setattr(lmcache, "_REMOTE_DELETE_BATCH", 2)
    _, config = normalize_cache_backend(
        "lmcache", {**remote_options("s3"), "storage_bytes": 16384}
    )
    storage = lmcache._LMCacheStorage(config, "test", 16)
    manager = storage.manager
    batches = []
    delete = manager.delete

    def record_delete(keys):
        batches.append(len(keys))
        delete(keys)

    manager.delete = record_delete
    empty = SimpleNamespace(get_indices_list=lambda: [])
    manager.submit_prefetch_task = lambda spec: 1
    manager.wait_prefetch_status = lambda handle, timeout: True
    manager.query_prefetch_status = lambda handle: SimpleNamespace(
        hit_cells=[empty], found_cells=[empty], l1_hit_count=0, l2_hit_count=0
    )
    try:
        for key in range(5):
            assert storage.store(key, torch.zeros(16, dtype=torch.uint8))
        assert storage.load([1]) == ({}, {1}, 0, 0)
    finally:
        storage.close()
    assert batches == [2, 2, 1] and not pool


@pytest.mark.parametrize(
    "backend, prefix, endpoint",
    [
        ("redis", "RESP", dict(HOST="redis", PORT="6379")),
        ("valkey", "VALKEY", dict(STARTUP_NODES="first:6379,second:6379")),
        ("aerospike", "AEROSPIKE", dict(HOSTS="server:3000")),
    ],
)
def test_storage_credentials_stay_on_configured_host(
    storage_runtime, monkeypatch, backend, prefix, endpoint
):
    config = remote_options(backend)
    monkeypatch.setattr(lmcache, "version", lambda name: "0.5.8")
    monkeypatch.setenv(f"LMCACHE_{prefix}_USERNAME", "test")
    monkeypatch.setenv(f"LMCACHE_{prefix}_PASSWORD", "example-password")
    for name in endpoint:
        monkeypatch.setenv(f"LMCACHE_{prefix}_{name}", "other")
    with pytest.raises(ValueError, match="to match LMCACHE_"):
        lmcache._remote_adapter_config(config)
    for name, value in endpoint.items():
        monkeypatch.setenv(f"LMCACHE_{prefix}_{name}", value)
    adapter = lmcache._remote_adapter_config(config)
    if backend == "valkey":
        assert adapter.password == "example-password"
    assert config == remote_options(backend)


def test_old_valkey_client_rejects_auth_only(storage_runtime, monkeypatch):
    monkeypatch.setattr(lmcache, "version", lambda name: "0.5.7")
    config = remote_options("valkey")
    assert lmcache._remote_adapter_config(config).password == ""
    monkeypatch.setenv("LMCACHE_VALKEY_STARTUP_NODES", "first:6379,second:6379")
    monkeypatch.setenv("LMCACHE_VALKEY_PASSWORD", "example-password")
    with pytest.raises(RuntimeError, match="Valkey authentication requires"):
        lmcache._remote_adapter_config(config)


@pytest.mark.parametrize(
    "backend, module, requirement",
    [
        ("s3", "boto3", "boto3"),
        ("redis", "lmcache.lmcache_redis", "lmcache_redis"),
        ("valkey", "glide_sync", "valkey-glide-sync"),
        ("aerospike", "lmcache.lmcache_aerospike", "BUILD_AEROSPIKE=1"),
    ],
)
def test_remote_missing_dependency(
    storage_runtime, monkeypatch, backend, module, requirement
):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(RuntimeError, match=requirement):
        lmcache._remote_adapter_config(remote_options(backend))


@pytest.mark.parametrize("backend", _REMOTE_CONFIGS)
def test_real_remote_roundtrip_and_cleanup(backend):
    """Point the variable at a JSON file containing the adapter's connection settings."""
    variable = f"XINFERENCE_TEST_LMCACHE_{backend.upper()}_CONFIG"
    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"requires {variable} and a running service")
    _, config = normalize_cache_backend(
        "lmcache",
        {
            "l2_backend": backend,
            f"{backend}_config": json.loads(Path(path).read_text()),
            "cpu_bytes": 16 << 20,
            "storage_bytes": 32 << 20,
        },
    )
    namespace = f"xavier-{uuid4().hex}"
    page = torch.arange(256 << 10, dtype=torch.uint8)
    storage = lmcache._LMCacheStorage(config, namespace, page.numel())
    try:
        assert storage.store(1, page)
        small = page[:8192]
        assert storage.store_pages([(2, [small])], page_bytes=small.numel()) == [2]
        keys = [storage._key(1), storage._key(2, small.numel())]
        ((_, adapter),) = storage.manager.l2_adapters()
        deadline = time.monotonic() + 10
        # Queue depth alone can reach zero before the adapter submits a PUT.
        while (
            adapter.get_usage().total_bytes_used < page.numel() + small.numel()
            or storage.manager.delete_l1_keys(keys)[1]
        ):
            assert time.monotonic() < deadline, "LMCache write did not drain"
            time.sleep(0.05)
        for key, expected in ((1, page), (2, small)):
            pages, absent, l1, l2 = storage.load([key, 3], page_bytes=expected.numel())
            assert (l1, l2) == (0, 1) and absent == {3}
            assert torch.equal(pages[key], expected)
        # Simulate service-side eviction before Xavier starts cleanup. The
        # second object must still be deleted normally in the same batch.
        adapter.delete(keys[:1])
    finally:
        storage.close()
    assert not storage._remote_keys

    # Reopen just this test's namespace to check remote deletion.
    probe = lmcache._LMCacheStorage(config, namespace, page.numel())
    try:
        for key, expected in ((1, page), (2, small)):
            pages, absent, _, _ = probe.load([key], page_bytes=expected.numel())
            assert not pages and absent == {key}
    finally:
        probe.close()


def test_remote_eviction_bounds_ownership_and_allows_later_admission(storage_runtime):
    pool, _ = storage_runtime
    storage = make_storage()
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page) and storage.store(2, page)
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert storage.store(3, page)
        assert set(storage._remote_keys) == {2, 3}
        assert storage._key(1) not in pool
        assert len(pool) == 2
    finally:
        storage.close()
    assert not pool


def test_mooncake_keeps_existing_eviction_and_miss_semantics(storage_runtime):
    pool, _ = storage_runtime
    storage = make_storage()
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page) and storage.store(2, page)
        pool.clear()  # Mooncake manages its own eviction.
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert storage.store(3, page)
        manager = storage.manager
        empty = SimpleNamespace(get_indices_list=lambda: [])
        manager.submit_prefetch_task = lambda spec: 1
        manager.wait_prefetch_status = lambda *args: True
        manager.query_prefetch_status = lambda handle: SimpleNamespace(
            hit_cells=[empty], found_cells=[empty], l1_hit_count=0, l2_hit_count=0
        )
        assert storage.load([2]) == ({}, {2}, 0, 0)
        assert storage.store(4, page)
        assert set(storage._remote_keys) == {3, 4}
        assert storage._key(1, 8) == storage._key(1)
        assert manager.listener is None
    finally:
        storage.close()
    assert not pool


def test_disabled_s3_allows_l1_writes_without_forgetting_objects(storage_runtime):
    pool, _ = storage_runtime
    storage = make_storage(backend="s3")
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page) and storage.store(2, page)
        storage.manager.connection_disabled = True
        assert storage.store(3, page) and storage.store(4, page)
        assert storage._delete_future is None
        assert set(storage._remote_keys) == {1, 2}
    finally:
        storage.close()
    assert not storage.manager.deleted


def test_cleanup_stops_at_shared_deadline_without_polling_valkey_cluster(
    storage_runtime, monkeypatch
):
    storage = make_storage(backend="valkey", read_timeout=1)
    monkeypatch.setattr(lmcache, "_REMOTE_DELETE_BATCH", 1)
    now = 0.0
    monkeypatch.setattr(lmcache, "time", SimpleNamespace(monotonic=lambda: now))
    manager = storage.manager
    manager.report_status = lambda: pytest.fail("must not poll the cluster")
    calls = []

    def stalled_delete(objects):
        nonlocal now
        calls.append(objects)
        now += 2

    manager.delete = stalled_delete
    manager.submit_exists = lambda key: pytest.fail("probe after deadline")
    try:
        page = torch.zeros(16, dtype=torch.uint8)
        assert storage.store(1, page) and storage.store(2, page)
    finally:
        storage.close()
    assert calls == [[storage._key(1)]]
    assert set(storage._remote_keys) == {1, 2}


def test_remote_unconfirmed_deletion_keeps_capacity_until_retry(storage_runtime):
    pool, _ = storage_runtime
    _, config = normalize_cache_backend("lmcache", remote_options("s3"))
    storage = lmcache._LMCacheStorage(config, "retry", 16)
    page = torch.zeros(16, dtype=torch.uint8)
    delete = storage.manager.delete
    attempts = []

    def skip_first(objects):
        attempts.append(list(objects))
        if len(attempts) > 1:
            delete(objects)

    storage.manager.delete = skip_first
    try:
        assert storage.store(1, page) and storage.store(2, page)
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert set(storage._remote_keys) == {1, 2}
        assert len(pool) == 2
        # A stuck key must neither free a slot nor block other victims.
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert storage.store(3, page)
        assert set(storage._remote_keys) == {1, 3}
    finally:
        storage.close()
    assert attempts[0] == [storage._key(1)]
    assert storage._key(1) in attempts[-1]
    assert not storage._remote_keys and not pool


def test_remote_probe_does_not_retire_unsubmitted_writes(storage_runtime):
    pool, _ = storage_runtime
    _, config = normalize_cache_backend("lmcache", remote_options("redis"))
    storage = lmcache._LMCacheStorage(config, "pending", 16)
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store_pages([(k, [page]) for k in (1, 2, 3)]) == [1, 2]
        assert storage._delete_future is None
        assert not storage._remote_pins
        assert set(storage._remote_keys) == {1, 2}
    finally:
        storage.close()
    assert not pool


def test_remote_probe_timeout_preserves_other_native_completions(storage_runtime):
    other = (44, True, "", [True])
    retried = threading.Event()

    def submit(keys):
        if keys == [1]:
            return 7
        retried.set()
        return 8

    client = SimpleNamespace(
        submit_batch_exists=submit,
        drain_completions=lambda: [
            (7, True, "", [False]),
            other,
            (8, True, "", [True]),
        ],
    )
    probe = lmcache._NativePresenceProbe(SimpleNamespace(_client=client))
    with pytest.raises(TimeoutError):
        probe.missing([1], 0)
    with ThreadPoolExecutor(max_workers=1) as executor:
        retry = executor.submit(probe.missing, [2], 2)
        assert retried.wait(timeout=2)
        # The late reply must not affect the retry or reach LMCache.
        assert probe.drain_completions() == [other]
        assert retry.result(timeout=2) == set()


@pytest.mark.parametrize("backend", ["redis", "aerospike"])
def test_remote_probe_retries_after_lost_completion(storage_runtime, backend):
    pool, _ = storage_runtime
    storage = make_storage(backend=backend, read_timeout=0.1)
    page = torch.zeros(16, dtype=torch.uint8)
    submit = storage.manager.submit_batch_exists
    try:
        assert storage.store(1, page) and storage.store(2, page)
        pool.clear()
        storage.manager.submit_batch_exists = lambda keys: 6  # Never completes.
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert set(storage._remote_keys) == {1, 2}

        storage.manager.submit_batch_exists = submit
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert storage.store(3, page)
    finally:
        storage.close()
    assert not storage._remote_keys


@pytest.mark.parametrize("backend", ["redis", "valkey", "aerospike"])
def test_remote_expired_objects_release_capacity(storage_runtime, backend):
    pool, _ = storage_runtime
    _, config = normalize_cache_backend("lmcache", remote_options(backend))
    storage = lmcache._LMCacheStorage(config, "expired", 16)
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page) and storage.store(2, page)
        pool.clear()  # TTL or server-side eviction of every tracked object.
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert storage.store(3, page)
        assert set(storage._remote_keys) == {2, 3}
    finally:
        storage.close()
    assert not pool and not storage._remote_keys
    assert not storage.manager._key_sizes


@pytest.mark.parametrize("backend", ["redis", "valkey", "aerospike"])
def test_remote_failed_probe_does_not_release_ownership(
    storage_runtime, backend, caplog
):
    pool, _ = storage_runtime
    _, config = normalize_cache_backend("lmcache", remote_options(backend))
    storage = lmcache._LMCacheStorage(config, "offline", 16)
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page) and storage.store(2, page)
        storage.manager.delete = lambda keys: None
        storage.manager.offline = True
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert set(storage._remote_keys) == {1, 2}
        storage.manager.offline = False  # The next probe sees both live objects.
    finally:
        storage.close()
    assert len(pool) == len(storage._remote_keys) == 2
    assert "could not confirm deletion of 2 remote objects" in caplog.text


@pytest.mark.parametrize("backend", ["redis", "valkey", "aerospike"])
def test_mixed_probe_releases_only_missing_objects(storage_runtime, backend):
    pool, _ = storage_runtime
    storage = make_storage(backend=backend)
    delete = storage.manager.delete
    try:
        page = torch.zeros(16, dtype=torch.uint8)
        assert storage.store(1, page) and storage.store(2, page)
        del pool[storage._key(1)]
        storage.manager.delete = lambda keys: None
        storage._remove_remote([1, 2])
        assert list(storage._remote_keys) == [2]
        assert storage.manager._key_sizes == {storage._key(2): 16}
    finally:
        storage.manager.delete = delete
        storage.close()
    assert not pool


@pytest.mark.parametrize("result", [None, [], [False, False]])
def test_malformed_native_probe_keeps_ownership(storage_runtime, result):
    storage = make_storage(backend="redis")
    manager = storage.manager
    delete = manager.delete
    try:
        assert storage.store(1, torch.zeros(16, dtype=torch.uint8))
        manager.delete = lambda keys: None
        manager.drain_completions = lambda: [(7, True, "", result)]
        storage._remove_remote([1])
        assert list(storage._remote_keys) == [1]
        assert manager._key_sizes == {storage._key(1): 16}
    finally:
        manager.delete = delete
        storage.close()


def test_remote_lock_skips_only_that_object_at_close(
    storage_runtime, monkeypatch, caplog
):
    pool, _ = storage_runtime
    monkeypatch.setattr(lmcache, "_REMOTE_DELETE_BATCH", 2)
    storage = make_storage(backend="s3", storage_bytes=16384)
    locked = storage._key(1)
    storage.manager.delete_l1_keys = lambda keys: (0, int(locked in keys))
    try:
        for key in range(5):
            assert storage.store(key, torch.zeros(16, dtype=torch.uint8))
    finally:
        storage.close()
    assert list(pool) == [locked]
    assert list(storage._remote_keys) == [1]
    assert "could not confirm deletion of 1 remote" in caplog.text


def test_remote_abandon_prefetch_releases_returned_locks(storage_runtime):
    storage = make_storage()
    manager = storage.manager
    owners = {storage._key(1): 42}
    finished = []
    manager.submit_prefetch_task = lambda spec: "task"
    manager.abandon_prefetch_task = lambda handle: owners
    manager.finish_read_prefetched = lambda keys, l1_owners: finished.append(
        (keys, l1_owners)
    )
    try:
        storage.stop()
        assert storage.load([1]) == ({}, set(), 0, 0)
        assert finished == [(list(owners), owners)]
    finally:
        storage.close()


def test_remote_borrow_pins_until_release(storage_runtime):
    pool, _ = storage_runtime
    storage = make_storage()
    page = torch.zeros(16, dtype=torch.uint8)
    manager = storage.manager
    hit = SimpleNamespace(get_indices_list=lambda: [0])
    manager.submit_prefetch_task = lambda spec: 1
    manager.wait_prefetch_status = lambda *args: True
    manager.query_prefetch_status = lambda handle: SimpleNamespace(
        hit_cells=[hit], found_cells=[hit], l1_hit_count=1, l2_hit_count=0
    )
    manager.read_prefetched_results = lambda keys: nullcontext(
        [SimpleNamespace(data_ptr=page.data_ptr(), get_size=lambda: 16)]
    )
    manager.finish_read_prefetched = lambda keys: None
    storage.borrow_bytes = 16
    holds = []
    try:
        assert storage.store(1, page)
        storage.load([1], holds=holds)
        assert storage.store(2, page)
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert list(pool) == [storage._key(1)]
        holds[0].release()
        assert not storage._remote_pins
    finally:
        for hold in holds:
            hold.release()
        storage.close()


def test_remote_partial_delete_retries_only_unconfirmed_keys(storage_runtime):
    pool, _ = storage_runtime
    storage = make_storage(backend="s3")
    page = torch.zeros(16, dtype=torch.uint8)
    delete = storage.manager.delete
    try:
        assert storage.store(1, page) and storage.store(2, page)
        storage.manager.delete = lambda objects: delete(objects[1:])
        storage._remove_remote([1, 2])
        assert list(storage._remote_keys) == [1]
        assert list(pool) == [storage._key(1)]
    finally:
        storage.manager.delete = delete
        storage.close()
    assert storage.manager.deleted == [storage._key(2), storage._key(1)]
    assert not pool


def test_remote_eviction_skips_inflight_lookup_and_releases_on_error(storage_runtime):
    pool, _ = storage_runtime
    _, config = normalize_cache_backend("lmcache", remote_options("valkey"))
    storage = lmcache._LMCacheStorage(config, "lookup", 16)
    page = torch.zeros(16, dtype=torch.uint8)

    def wait_for_lookup(handle, timeout):
        # L2 has locked key 1 but L1 has not staged it yet.
        assert not storage.store(3, page)
        storage._delete_future.result(timeout=2)
        assert list(pool) == [storage._key(1)]
        raise RuntimeError("lookup failed")

    storage.manager.submit_prefetch_task = lambda spec: 1
    storage.manager.wait_prefetch_status = wait_for_lookup
    try:
        assert storage.store(1, page) and storage.store(2, page)
        with pytest.raises(RuntimeError, match="lookup failed"):
            storage.load([1])
        assert storage.store(3, page)
        assert not storage.store(4, page)
        storage._delete_future.result(timeout=2)
        assert list(pool) == [storage._key(3)]
    finally:
        storage.close()
    assert not pool


def test_missing_native_mooncake_extension_has_actionable_error(
    storage_runtime, monkeypatch
):
    monkeypatch.setitem(sys.modules, "lmcache.lmcache_mooncake", None)
    with pytest.raises(RuntimeError, match="BUILD_MOONCAKE=1"):
        make_storage()


def test_cleanup_failure_still_closes_client_and_preserves_other_namespaces(
    storage_runtime,
):
    pool, _ = storage_runtime
    storage = make_storage()
    storage.store(1, torch.zeros(16, dtype=torch.uint8))
    storage.manager.pending["blocked"] = None
    storage._read_timeout = 0
    storage.close()
    assert storage.manager.closed
    assert (
        len(pool) == 1
    )  # Cleanup is best effort when outstanding writes cannot drain.


def test_failed_repeated_write_keeps_existing_remote_ownership(storage_runtime):
    pool, _ = storage_runtime
    storage = make_storage()
    page = torch.zeros(16, dtype=torch.uint8)
    try:
        assert storage.store(1, page)
        storage.manager.reserve_write = lambda *args: {}
        assert not storage.store(1, page)
        assert list(storage._remote_keys) == [1]
    finally:
        storage.close()
    assert not pool


def test_eviction_does_not_walk_every_known_page():
    class Known(OrderedDict):
        def __iter__(self):
            raise AssertionError("walked the whole directory")

    store = lmcache.LMCacheSnapshotBackend.__new__(lmcache.LMCacheSnapshotBackend)
    KVSnapshotStore.__init__(store, 2)
    store._page_holds = {}
    store._known = Known({1: object()})
    page = torch.arange(16, dtype=torch.uint8)
    for key in (1, 2, 3, 4):
        store.stage_owned("kv", [key], [page], page.dtype)
    assert list(store.blocks) == [3, 4]
    # LMCache still has page 1, so only its read copy is gone.
    assert store.take_evicted() == [2]
