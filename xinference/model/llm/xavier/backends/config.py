# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Storage selection, independent of inference engines and transfer transports."""

import math
import re
from pathlib import Path
from typing import Any, Mapping, Optional

# Only expose connection settings. LMCache also accepts credentials, plugins,
# eviction policies and serialization options that don't belong in a launch.
_REMOTE_FIELDS = {
    "s3": {
        "s3_endpoint": str,
        "s3_region": str,
        "s3_num_io_threads": int,
        "s3_prefer_http2": bool,
        "s3_enable_s3express": bool,
        "disable_tls": bool,
    },
    "redis": {"host": str, "port": int, "num_workers": int},
    "valkey": {
        "startup_nodes": str,
        "cluster_mode": bool,
        "tls_enable": bool,
        "num_workers": int,
        "ttl_seconds": int,
        "database_id": int,
        "request_timeout": float,
        "connection_timeout": float,
    },
    "aerospike": {
        "hosts": str,
        "namespace": str,
        "set_name": str,
        "num_workers": int,
        "read_timeout_ms": int,
        "write_timeout_ms": int,
        "default_ttl_seconds": int,
    },
}


def _validate_remote_config(backend: str, setup: Any) -> dict:
    fields = _REMOTE_FIELDS[backend]
    if not isinstance(setup, Mapping) or setup.keys() - fields.keys():
        raise ValueError(
            f"{backend}_config must be a mapping with only {', '.join(fields)}"
        )
    for key, value in setup.items():
        kind = fields[key]
        if kind is float:
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be positive and finite")
        elif type(value) is not kind:
            raise ValueError(f"{key} must be a {kind.__name__}")
        elif type(value) is int:
            minimum = 0 if key in ("database_id", "default_ttl_seconds") else 1
            if value < minimum:
                raise ValueError(f"{key} must be at least {minimum}")
        elif type(value) is str and (not value or any(c.isspace() for c in value)):
            raise ValueError(f"{key} must be nonempty and contain no whitespace")

    if backend == "s3":
        endpoint = setup.get("s3_endpoint", "").removeprefix("s3://")
        host, _, port = endpoint.partition(":")
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:[.][A-Za-z0-9_-]+)+", host) or (
            ":" in endpoint and not _valid_port(port)
        ):
            raise ValueError("s3_endpoint must include the bucket in the host")
        if not setup.get("s3_region"):
            raise ValueError("s3_config requires s3_region")
    elif backend == "redis":
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", setup.get("host", "")) or not (
            1 <= setup.get("port", 0) <= 65535
        ):
            raise ValueError("redis_config requires host and port (1-65535)")
    else:
        field = "startup_nodes" if backend == "valkey" else "hosts"
        nodes = setup.get(field, "").split(",")
        for node in nodes:
            host, _, port = node.rpartition(":")
            if not re.fullmatch(r"[A-Za-z0-9_.:-]+", host) or not _valid_port(port):
                raise ValueError(f"{field} requires comma-separated host:port pairs")
        if backend == "valkey":
            if setup.get("cluster_mode"):
                if "database_id" in setup:
                    raise ValueError("database_id is only valid for standalone Valkey")
            elif len(nodes) != 1:
                raise ValueError("Multiple Valkey nodes require cluster_mode")
    return dict(setup)


def _valid_port(port: str) -> bool:
    return bool(re.fullmatch(r"[0-9]{1,5}", port)) and 1 <= int(port) <= 65535


def uses_replica_handoff(config: Optional[Mapping[str, Any]]) -> bool:
    # Keep the original LMCache launch records readable across upgrades.
    return bool(
        config and (config.get("native_scale_in") or config.get("autoscaling_lmcache"))
    )


def normalize_cache_backend(
    backend: Optional[str], config: Optional[Mapping[str, Any]] = None
) -> tuple[str, dict]:
    name = "native" if backend is None else backend
    if name not in ("native", "lmcache"):
        raise ValueError("xavier_cache_backend must be native or lmcache")
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("xavier_cache_backend_config must be a mapping")
    options = dict(config or {})
    if name == "native":
        if options:
            raise ValueError("The native Xavier backend takes no backend options")
        return name, options
    l2_backend = options.get("l2_backend", "filesystem")
    backends = ("filesystem", "mooncake", *_REMOTE_FIELDS)
    if l2_backend not in backends:
        raise ValueError(
            f"Xavier LMCache l2_backend must be one of {', '.join(backends)}"
        )
    setup_key = f"{l2_backend}_config"
    allowed = {
        "cpu_bytes",
        "disk_path",
        "disk_bytes",
        "read_timeout",
        "l2_backend",
        "storage_bytes",
    }
    if l2_backend != "filesystem":
        allowed.add(setup_key)
    unknown = options.keys() - allowed
    for other in backends:
        if other != "filesystem" and f"{other}_config" in unknown:
            raise ValueError(f"{other} options require l2_backend={other}")
    if unknown:
        raise ValueError(f"Unknown Xavier LMCache options: {sorted(unknown)}")
    options.setdefault("cpu_bytes", 512 * 1024 * 1024)
    options.setdefault("read_timeout", 30.0)
    budget = "disk_bytes" if l2_backend == "filesystem" else "storage_bytes"
    for key in ("cpu_bytes", budget):
        if type(options.get(key)) is not int or options[key] <= 0:
            raise ValueError(f"Xavier LMCache {key} must be a positive integer")
    if l2_backend == "filesystem":
        if "storage_bytes" in options:
            raise ValueError("storage_bytes requires a remote L2 backend")
        path = options.get("disk_path")
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("Xavier LMCache disk_path must be an absolute path")
    elif "disk_path" in options or "disk_bytes" in options:
        raise ValueError(f"{l2_backend} storage does not accept filesystem options")
    elif l2_backend == "mooncake":
        setup = options.get("mooncake_config")
        if not isinstance(setup, Mapping) or any(
            not isinstance(k, str) or not k or type(v) not in (str, int)
            for k, v in setup.items()
        ):
            raise ValueError("mooncake_config must map strings to strings or integers")
        required = (
            "local_hostname",
            "metadata_server",
            "master_server_addr",
            "protocol",
        )
        if any(
            not isinstance(setup.get(k), str) or not setup[k].strip() for k in required
        ):
            raise ValueError(f"mooncake_config requires {', '.join(required)}")
        if setup["protocol"] not in ("tcp", "rdma"):
            raise ValueError("Mooncake protocol must be tcp or rdma")
        options["mooncake_config"] = {k: str(v) for k, v in setup.items()}
        options["mooncake_config"].setdefault("global_segment_size", "0")
    else:
        options[setup_key] = _validate_remote_config(l2_backend, options.get(setup_key))
    timeout = options["read_timeout"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Xavier LMCache read_timeout must be positive and finite")
    return name, options
