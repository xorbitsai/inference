# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# CI: linux

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ..weight_cache import (
    ModelReloadError,
    WeightCacheDaemon,
    WeightCachedModel,
    _cached_memory_fraction,
    _process_group_alive,
    _terminate_process_group,
    parse_weight_cache_option,
    validate_reload_patch,
)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize("living", [False, True])
def test_permission_error_distinguishes_live_group_from_zombies(monkeypatch, living):
    import psutil

    process = SimpleNamespace(
        pid=11,
        info={"status": psutil.STATUS_RUNNING if living else psutil.STATUS_ZOMBIE},
    )
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: [process])
    monkeypatch.setattr(os, "getpgid", lambda pid: 10)
    monkeypatch.setattr(os, "killpg", MagicMock(side_effect=PermissionError("group")))
    assert _process_group_alive(10) is living
    if living:
        with pytest.raises(PermissionError, match="group"):
            _terminate_process_group(10)
    else:
        _terminate_process_group(10)


def test_cached_memory_counts_only_daemon_tree(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip=None))
    )
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(
            Process=lambda pid: SimpleNamespace(
                children=lambda **kw: [SimpleNamespace(pid=11)]
            )
        ),
    )
    nvml = SimpleNamespace(
        nvmlInit=MagicMock(),
        nvmlShutdown=MagicMock(),
        nvmlDeviceGetCount=lambda: 2,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetComputeRunningProcesses=lambda index: [
            SimpleNamespace(pid=10, usedGpuMemory=100),
            SimpleNamespace(pid=11, usedGpuMemory=200 * (index + 1)),
            SimpleNamespace(pid=99, usedGpuMemory=800),
        ],
        nvmlDeviceGetMemoryInfo_v2=lambda handle: SimpleNamespace(total=1000, free=100),
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    assert _cached_memory_fraction(10) == 0.5
    nvml.nvmlShutdown.assert_called_once()


class _FakeNVMLError(Exception):
    def __init__(self, value):
        super().__init__(f"NVML error {value}")
        self.value = value


def _nvml_with_failing_gpu(error_value):
    def get_handle(index):
        if index == 1:
            raise _FakeNVMLError(error_value)
        return index

    return SimpleNamespace(
        NVMLError=_FakeNVMLError,
        NVML_ERROR_NO_PERMISSION=4,
        NVML_ERROR_GPU_IS_LOST=15,
        NVML_ERROR_UNKNOWN=999,
        NVML_ERROR_RESET_REQUIRED=16,
        NVML_ERROR_INSUFFICIENT_POWER=8,
        NVML_ERROR_IRQ_ISSUE=11,
        nvmlInit=MagicMock(),
        nvmlShutdown=MagicMock(),
        nvmlDeviceGetCount=lambda: 3,
        nvmlDeviceGetHandleByIndex=get_handle,
        nvmlDeviceGetComputeRunningProcesses=lambda index: [
            SimpleNamespace(pid=10, usedGpuMemory=100 * (index + 1)),
        ],
        nvmlDeviceGetMemoryInfo_v2=lambda handle: SimpleNamespace(total=1000, free=100),
    )


@pytest.mark.parametrize("error_value", [15, 999, 16, 8, 11])
def test_gpu_memory_snapshot_skips_a_gpu_that_cannot_be_queried(
    monkeypatch, error_value
):
    from ..weight_cache import _gpu_memory_snapshot

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip=None))
    )
    nvml = _nvml_with_failing_gpu(error_value)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)

    snapshot = _gpu_memory_snapshot()

    assert sorted(snapshot) == [0, 2]
    assert snapshot[2] == (1000, 100, {10: 300})
    nvml.nvmlShutdown.assert_called_once()


def test_gpu_memory_snapshot_still_fails_on_other_nvml_errors(monkeypatch):
    from ..weight_cache import _gpu_memory_snapshot

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip=None))
    )
    nvml = _nvml_with_failing_gpu(4)  # NVML_ERROR_NO_PERMISSION
    monkeypatch.setitem(sys.modules, "pynvml", nvml)

    with pytest.raises(_FakeNVMLError):
        _gpu_memory_snapshot()
    nvml.nvmlShutdown.assert_called_once()


def test_cached_memory_rocm_records(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip="7"))
    )
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(Process=lambda pid: SimpleNamespace(children=lambda **kw: [])),
    )
    smi = SimpleNamespace(
        amdsmi_init=MagicMock(),
        amdsmi_shut_down=MagicMock(),
        amdsmi_get_processor_handles=lambda: [0],
        amdsmi_get_gpu_process_list=lambda handle: [
            {"pid": 10, "memory_usage": {"vram_mem": 300}},
            {"pid": 99, "memory_usage": {"vram_mem": 800}},
        ],
        amdsmi_get_gpu_memory_total=lambda *args: 1000,
        amdsmi_get_gpu_memory_usage=lambda *args: 900,
        AmdSmiMemoryType=SimpleNamespace(VRAM=0),
    )
    monkeypatch.setitem(sys.modules, "amdsmi", smi)
    assert _cached_memory_fraction(10) == 0.3
    smi.amdsmi_shut_down.assert_called_once()


@pytest.mark.parametrize("requested", [0.9, "0.9"])
def test_engine_budget_reserves_retained_memory_without_mutating_config(
    monkeypatch, requested
):
    # Only pre-0.32 vLLM needs Xinference to subtract IPC weights.
    monkeypatch.setattr(
        "xinference.model.llm.weight_cache.package_version", lambda name: "0.31.0"
    )
    daemon = WeightCacheDaemon("vllm", "/models/test", {})
    daemon.process = SimpleNamespace(pid=10)
    monkeypatch.setattr(
        "xinference.model.llm.weight_cache._cached_memory_fraction", lambda pid: 0.4
    )
    config = {"gpu_memory_utilization": requested}
    try:
        assert daemon.engine_config(config)["gpu_memory_utilization"] == 0.5
        assert daemon.engine_config(config)["gpu_memory_utilization"] == 0.5
        assert config == {"gpu_memory_utilization": requested}
        with pytest.raises(ValueError, match="retained weights"):
            daemon.engine_config({"gpu_memory_utilization": 0.3})
        explicit = {"gpu_memory_utilization": 0.3, "kv_cache_memory_bytes": 100}
        assert daemon.engine_config(explicit)["gpu_memory_utilization"] == 0.01
    finally:
        daemon.process = None
        daemon.stop()


@pytest.mark.parametrize(
    "value, expected",
    [(None, None), (True, True), (False, False), ("true", True), ("FALSE", False)],
)
def test_cache_option(value, expected):
    assert parse_weight_cache_option(value) is expected


@pytest.mark.parametrize("value", [0, 1, "yes", {}, "auto"])
def test_invalid_cache_option(value):
    with pytest.raises(ValueError):
        parse_weight_cache_option(value)


@pytest.mark.parametrize(
    "patch",
    [
        {},
        {"tensor_parallel_size": 2},
        {"dtype": "float16"},
        {"max_num_seqs": True},
        {"max_num_seqs": 1.5},
        {"gpu_memory_utilization": float("nan")},
        {"gpu_memory_utilization": 1.1},
        {"enforce_eager": "false"},
    ],
)
def test_reject_unsafe_or_invalid_reload(patch):
    with pytest.raises(ValueError):
        validate_reload_patch("vllm", patch)


def test_valid_reload_types():
    validate_reload_patch(
        "vllm",
        {"enforce_eager": False, "max_num_seqs": 32, "gpu_memory_utilization": 0.8},
    )
    validate_reload_patch(
        "sglang", {"chunked_prefill_size": -1, "cuda_graph_max_bs_decode": 16}
    )
    with pytest.raises(ValueError):
        validate_reload_patch("sglang", {"cuda_graph_max_bs": 16})


@pytest.mark.parametrize(
    "engine,key", [("vllm", "max_model_len"), ("sglang", "context_length")]
)
@pytest.mark.parametrize("launched", [None, 262144, 500000, 1000000])
def test_reload_rejects_context_increases_before_engine_validation(
    engine, key, launched
):
    from ..llm_family import match_llm

    model = WeightCachedModel()
    model.model_family = match_llm("qwen3.8", "pytorch", 27, "none")
    model._weight_cache_engine = engine
    model._reload_config = {key: launched} if launched else {}
    original = dict(model._reload_config)
    current = launched or 262144
    for requested in (current + 1, 2000000):
        with pytest.raises(ValueError, match="requires a new deployment"):
            model.validate_reload({key: requested})
    assert model._reload_config == original


@pytest.mark.parametrize(
    "engine,key,module,argument_class",
    [
        ("vllm", "max_model_len", "vllm.engine.arg_utils", "AsyncEngineArgs"),
        ("sglang", "context_length", "sglang.srt.server_args", "ServerArgs"),
    ],
)
@pytest.mark.parametrize("requested", [500000, 1000000])
def test_reload_keeps_launch_rope_settings_within_the_current_window(
    monkeypatch, engine, key, module, argument_class, requested
):
    from ..context_length import configure_auto_yarn, map_context_length
    from ..llm_family import match_llm

    model = WeightCachedModel()
    model.model_family = match_llm("qwen3.8", "pytorch", 27, "none")
    model._weight_cache_engine = engine
    model.model_path = "/models/qwen"
    model._reload_config, _ = configure_auto_yarn(
        model.model_family,
        engine,
        map_context_length(engine, {"context_length": 1000000}),
    )
    model._weight_cache = SimpleNamespace(
        client_config=lambda: {}, engine_config=lambda cfg: cfg
    )
    model._sanitize_model_config = lambda cfg: cfg
    validated = []

    class EngineArgs:
        def __init__(self, **kwargs):
            validated.append(kwargs)

        def create_engine_config(self):
            pass

    monkeypatch.setitem(
        sys.modules, module, SimpleNamespace(**{argument_class: EngineArgs})
    )
    result = model.validate_reload({key: requested})
    assert result[key] == requested
    assert validated[0][key] == requested
    assert model._reload_config[key] == 1000000
    rope_key = "hf_overrides" if engine == "vllm" else "json_model_override_args"
    assert result[rope_key] == model._reload_config[rope_key]


def test_reload_error_survives_actor_serialization():
    error = pickle.loads(pickle.dumps(ModelReloadError("oom", restored=True)))
    assert error.restored is True
    assert str(error) == "oom"


@pytest.mark.parametrize("stage", ["arguments", "config"])
@pytest.mark.parametrize("validation_error", [True, False])
def test_reload_engine_validation_error_is_serializable(
    monkeypatch, stage, validation_error
):
    class UnpickleableValueError(ValueError):
        def __reduce__(self):
            raise TypeError("engine validation error cannot be pickled")

    error = (
        UnpickleableValueError("rejected configuration")
        if validation_error
        else RuntimeError("rejected configuration")
    )
    if validation_error:
        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(error)

    class EngineArgs:
        def __init__(self, **kwargs):
            if stage == "arguments":
                raise error

        def create_engine_config(self):
            raise error

    monkeypatch.setitem(
        sys.modules,
        "vllm.engine.arg_utils",
        SimpleNamespace(AsyncEngineArgs=EngineArgs),
    )

    model = WeightCachedModel()
    model._weight_cache_engine = "vllm"
    model.model_path = "/models/test"
    model._reload_config = {"max_model_len": 4096}
    model._weight_cache = SimpleNamespace(
        client_config=lambda: {},
        engine_config=lambda config: config,
    )
    model._sanitize_model_config = lambda config: config

    expected_type = ValueError if validation_error else RuntimeError
    with pytest.raises(expected_type, match="rejected configuration") as exc:
        model.validate_reload({"max_model_len": 8192})

    assert type(exc.value) is expected_type
    restored = pickle.loads(pickle.dumps(exc.value))
    assert type(restored) is expected_type
    assert str(restored) == "rejected configuration"
    assert model._reload_config == {"max_model_len": 4096}

    if not validation_error:
        assert exc.value is error


@pytest.mark.parametrize(
    "engine,tp,pp",
    [
        ("vllm", "tensor_parallel_size", 1),
        ("sglang", "tp_size", 1),
        ("sglang", "tp_size", 2),
    ],
)
@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_daemon_lifecycle(monkeypatch, engine, tp, pp):
    daemon = WeightCacheDaemon(
        engine,
        "/models/test",
        {
            tp: 2,
            **({"pp_size": pp} if pp > 1 else {}),
            "launch_timeout": 300,
            "unused": None,
            "kv_cache_memory_bytes": 100,
        },
    )
    calls = []
    process = MagicMock(pid=1234)
    process.poll.return_value = None

    def ready(rank):
        (daemon.directory / f"gpu-{rank}.sock").touch()
        (daemon.directory / f"gpu-{rank}.ready").write_text(f"pid={os.getpid()}\n")

    def spawn(command, **kwargs):
        calls.append((command, kwargs))
        for rank in range(2 * pp - 1):
            ready(rank)
        return process

    monkeypatch.setattr("xinference.model.llm.weight_cache.subprocess.Popen", spawn)
    kill = MagicMock()
    monkeypatch.setattr("xinference.model.llm.weight_cache.os.killpg", kill)
    # The mocked daemon PID must not collide with a real host process group.
    monkeypatch.setattr("psutil.process_iter", lambda attrs: [])
    monkeypatch.setattr("xinference.model.llm.weight_cache.socket.socket", MagicMock())
    monkeypatch.setenv("SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE", "previous")
    # The final PP rank starts late. Observing TP sockets alone must not
    # release any client, including the initial serving engine.
    with monkeypatch.context() as pending:
        wait = MagicMock(side_effect=lambda _: ready(2 * pp - 1))
        pending.setattr("xinference.model.llm.weight_cache.time.sleep", wait)
        daemon.start(timeout=1)
        wait.assert_called_once()
    config = json.loads((daemon.directory / "config.yaml").read_text())
    assert "launch_timeout" not in config and "unused" not in config
    command, options = calls[0]
    assert options["start_new_session"]
    assert Path(command[1]).name == "weight_cache.py"
    assert Path(command[1]).is_absolute()
    assert command[2] == str(os.getpid())
    if engine == "vllm":
        client = daemon.client_config()
        assert client["load_format"] == "ipc_cache"
        assert client["model_loader_extra_config"] == {
            "socket_dir": str(daemon.directory),
            "fallback": False,
        }
    else:
        assert config["model-path"] == "/models/test"
        assert config["tp-size"] == 2
        assert config["weight-cache-mode"] == "off"
        assert daemon.client_config() == {"weight_cache_mode": "client"}
        assert "{device_uuid}" in options["env"]["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"]
    daemon.stop()
    daemon.stop()
    assert kill.call_count == 2
    assert not daemon.directory.exists()

    assert os.environ["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] == "previous"


def test_container_driver_pids_and_unknown_memory(monkeypatch):
    monkeypatch.setattr(
        "xinference.model.llm.weight_cache._gpu_process_memory",
        lambda: {
            0: (1000, {900: 800, 901: 300, 902: None}),
            1: (1000, {900: 800, 903: 400}),
        },
    )
    # Namespace PIDs intentionally differ from all driver PIDs.
    assert _cached_memory_fraction(os.getpid(), {0: {900}, 1: {900}}) == 0.4
    with pytest.raises(RuntimeError, match="kv_cache_memory_bytes"):
        _cached_memory_fraction(os.getpid())


def _start_with_snapshots(
    monkeypatch, snapshots, tp, gpu_uuids=None, sockets=None, environment=None
):
    """Start a vLLM daemon whose two driver snapshots (before and after preload)
    are given, and return it. `gpu_uuids` maps NVML index to UUID (None: no NVML,
    as on ROCm); `sockets` are the UUIDs the daemon's ranks serve (named as vLLM
    names their sockets)."""
    snapshots = iter(snapshots)
    monkeypatch.setattr(
        "xinference.model.llm.weight_cache._gpu_uuids",
        lambda: None if gpu_uuids is None else dict(gpu_uuids),
        raising=False,
    )
    monkeypatch.setattr(
        "xinference.model.llm.weight_cache._gpu_process_memory",
        lambda: next(snapshots),
    )
    daemon = WeightCacheDaemon(
        "vllm", "/models/test", {"tensor_parallel_size": tp, "launch_timeout": 300}
    )
    process = MagicMock(pid=1234)
    process.poll.return_value = None

    def spawn(command, **kwargs):
        if sockets is None:
            for rank in range(tp):
                (daemon.directory / f"gpu-{rank}.sock").touch()
        for uuid in sockets or ():
            digest = hashlib.md5(uuid.encode()).hexdigest()
            (daemon.directory / f"vllm_weight_cache_{digest}.sock").touch()
        return process

    monkeypatch.setattr("xinference.model.llm.weight_cache.subprocess.Popen", spawn)
    monkeypatch.setattr("xinference.model.llm.weight_cache.os.killpg", MagicMock())
    monkeypatch.setattr("psutil.process_iter", lambda attrs: [])
    monkeypatch.setattr(
        "psutil.Process", lambda pid: SimpleNamespace(children=lambda recursive: [])
    )
    daemon.start(timeout=1, environment=environment)
    return daemon


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_unrelated_gpu_seen_only_after_preload_is_not_counted(monkeypatch):
    # GPU 1 cannot be queried before preload; once it can, its unrelated 85%
    # process must not count as the daemon's reservation.
    daemon = _start_with_snapshots(
        monkeypatch,
        [{0: (1000, {})}, {0: (1000, {900: 300}), 1: (1000, {950: 850})}],
        tp=1,
    )
    try:
        assert daemon._memory_fraction == 0.3
    finally:
        daemon.stop()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
@pytest.mark.parametrize(
    "snapshots,tp",
    [
        # The daemon's GPU 0 was not measured before preload.
        ([{1: (1000, {950: 850})}, {0: (1000, {900: 300}), 1: (1000, {950: 850})}], 1),
        # One of two ranks' GPUs was not measured before preload.
        (
            [
                {0: (1000, {}), 2: (1000, {})},
                {0: (1000, {900: 300}), 1: (1000, {901: 300}), 2: (1000, {})},
            ],
            2,
        ),
    ],
)
def test_daemon_gpu_missing_from_a_snapshot_cannot_be_accounted(
    monkeypatch, snapshots, tp
):
    with pytest.raises(RuntimeError, match="kv_cache_memory_bytes"):
        _start_with_snapshots(monkeypatch, snapshots, tp)


def test_reload_config_reads_committed_snapshot_during_engine_mutation():
    model = FakeCachedModel()

    class MutatingConfig(dict):
        def items(self):
            raise RuntimeError("dictionary changed size during iteration")

    model._model_config = MutatingConfig(max_num_seqs=32)
    assert model.get_reload_config()["model_config"] == {"max_num_seqs": 16}


@pytest.mark.skipif(sys.platform == "win32", reason="AF_UNIX daemon")
def test_stale_socket_cannot_pass_preflight():
    import socket

    daemon = WeightCacheDaemon("vllm", "/models/test", {})
    daemon.process = MagicMock()
    daemon.process.poll.return_value = None
    path = daemon.directory / "rank.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen()
    daemon._socket_paths = {path: path.stat().st_ino}
    try:
        daemon.client_config()
        connection, _ = server.accept()
        connection.close()
        server.close()  # leaves the same inode behind
        with pytest.raises(RuntimeError, match="unavailable"):
            daemon.client_config()
    finally:
        server.close()
        daemon.process = None
        daemon.stop()


def test_daemon_failure_restores_environment(monkeypatch):
    import os

    monkeypatch.setenv("SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE", "original")
    daemon = WeightCacheDaemon("sglang", "/models/test", {"not_serializable": object()})
    with pytest.raises(TypeError):
        daemon.start()
    assert os.environ["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] == "original"
    assert not daemon.directory.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux AF_UNIX path limit")
def test_daemon_uses_short_socket_namespace_for_long_tmpdir(monkeypatch, tmp_path):
    import os
    import tempfile

    directory = tmp_path / ("long-temporary-directory-" * 4)
    directory.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(directory))
    daemon = WeightCacheDaemon("vllm", "/models/test", {})
    try:
        assert len(os.fsencode(daemon.directory)) <= 20
        assert daemon.directory.stat().st_mode & 0o777 == 0o700
        assert list(directory.iterdir()) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_sglang_daemon_normalizes_legacy_graph_flag(monkeypatch, disabled):
    daemon = WeightCacheDaemon(
        "sglang", "/models/test", {"disable_cuda_graph": disabled}
    )
    process = MagicMock(pid=1234)
    process.poll.return_value = None

    def spawn(*args, **kwargs):
        import os

        (daemon.directory / "gpu.sock").touch()
        (daemon.directory / "gpu.ready").write_text(f"pid={os.getpid()}\n")
        return process

    monkeypatch.setattr("xinference.model.llm.weight_cache.subprocess.Popen", spawn)
    monkeypatch.setattr("xinference.model.llm.weight_cache.os.killpg", MagicMock())
    monkeypatch.setattr("psutil.process_iter", lambda attrs: [])
    try:
        daemon.start(timeout=1)
        config = json.loads((daemon.directory / "config.yaml").read_text())
        assert "disable-cuda-graph" not in config
        for field in ("cuda-graph-backend-decode", "cuda-graph-backend-prefill"):
            assert config.get(field) == ("disabled" if disabled else None)
    finally:
        daemon.stop()


class FakeCachedModel(WeightCachedModel):
    """Engine double: weights are external, each load creates a new engine."""

    _weight_cache_engine = "vllm"

    def __init__(self):
        self.model_uid = "test"
        self._model_config = {"max_num_seqs": 16}
        self._init_weight_cache({"enable_weight_cache": True, **self._model_config})
        self._weight_cache = SimpleNamespace(client_config=lambda: {}, weights=object())
        self.engine = object()
        self.loads = []
        self.stops = 0
        self.fail_restore = False

    def validate_reload(self, patch):
        validate_reload_patch("vllm", patch)
        return {**self._reload_config, **patch}

    def _sanitize_model_config(self, config):
        return config

    def _stop_engine(self):
        self.stops += 1
        self.engine = None

    def load(self):
        self.loads.append((dict(self._model_config), self._weight_cache.weights))
        if self._model_config["max_num_seqs"] > 32 or self.fail_restore:
            raise RuntimeError("out of memory")
        self.engine = object()

    def wait_for_load(self):
        pass


def test_reload_reuses_weights_and_commits_config():
    model = FakeCachedModel()
    weights, engine = model._weight_cache.weights, model.engine
    stages = []
    model.reload({"max_num_seqs": 32}, stages.append)
    assert model.loads == [({"max_num_seqs": 32}, weights)]
    assert model.engine is not engine
    assert model._reload_config["max_num_seqs"] == 32
    assert model.stops == 1


@pytest.mark.parametrize("fail_restore", [False, True])
def test_reload_failure_restores_previous_config(fail_restore):
    model = FakeCachedModel()
    weights = model._weight_cache.weights
    model.fail_restore = fail_restore
    stages = []
    with pytest.raises(ModelReloadError) as exc:
        model.reload({"max_num_seqs": 64}, stages.append)
    assert exc.value.restored is not fail_restore
    assert stages == ["loading", "restoring"]
    assert model._reload_config == {"max_num_seqs": 16}
    assert all(w is weights for _, w in model.loads)
    assert (model.engine is not None) is not fail_restore


def test_missing_socket_refuses_reload_even_if_launcher_is_alive(monkeypatch):
    daemon = WeightCacheDaemon("vllm", "/models/test", {})
    daemon.process = MagicMock()
    daemon.process.poll.return_value = None
    socket = daemon.directory / "rank.sock"
    socket.touch()
    daemon._socket_paths = {socket: socket.stat().st_ino}
    socket.unlink()
    try:
        with pytest.raises(RuntimeError, match="unavailable"):
            daemon.client_config()
    finally:
        daemon.process = None
        daemon.stop()


@pytest.fixture
def auto_cache_model(monkeypatch):
    from .. import weight_cache

    model = WeightCachedModel()
    model._weight_cache_engine = "vllm"
    model._model_config = {"max_num_seqs": 16}
    model._n_worker = 1
    model.model_path = "/models/test"
    model._init_weight_cache(dict(model._model_config))
    monkeypatch.setattr(weight_cache, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(weight_cache, "package_version", lambda engine: "1.0.0")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    daemon = MagicMock()
    daemon.client_config.return_value = {"load_format": "ipc_cache"}
    monkeypatch.setattr(
        weight_cache, "WeightCacheDaemon", MagicMock(return_value=daemon)
    )
    return model, daemon


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("option", [None, True, "true", False, "false"])
def test_cache_mode_resolves_in_model_environment(auto_cache_model, engine, option):
    model, daemon = auto_cache_model
    model._weight_cache_engine = engine
    model._init_weight_cache({"enable_weight_cache": option, **model._model_config})
    model._prepare_weight_cache()
    enabled = option not in (False, "false")
    assert model.get_reload_config()["enabled"] is enabled
    assert "enable_weight_cache" not in model._model_config
    assert "enable_weight_cache" not in model._reload_config
    assert daemon.start.call_count == int(enabled)


@pytest.mark.parametrize("option", [None, True])
@pytest.mark.parametrize(
    "case",
    [
        "old_engine",
        "platform",
        "cpu",
        "gguf",
        "executor",
        "worker",
        "pipeline",
        "data",
        "nodes",
        "xavier",
        "nixl",
        "pd",
        "sleep",
        "offload",
        "loader",
        "lora",
        "draft",
    ],
)
def test_unsupported_cache_auto_skips_but_explicit_enable_fails(
    auto_cache_model, monkeypatch, option, case
):
    from .. import weight_cache

    model, daemon = auto_cache_model
    if case == "old_engine":
        monkeypatch.setattr(weight_cache, "package_version", lambda engine: "0.30.0")
    elif case == "platform":
        monkeypatch.setattr(weight_cache, "sys", SimpleNamespace(platform="darwin"))
    elif case == "cpu":
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
        )
    elif case == "gguf":
        model.model_spec = SimpleNamespace(model_format="ggufv2")
    elif case == "executor":
        model._get_xinference_executor_backend = lambda: "xoscar"
    elif case == "worker":
        model._n_worker = 2
    else:
        config = {
            "pipeline": {"pipeline_parallel_size": 2},
            "data": {"data_parallel_size": 2},
            "nodes": {"nnodes": 2},
            "xavier": {"_xavier_cache_config": {}},
            "nixl": {"_nixl_config": {}},
            "pd": {"kv_transfer_config": {"kv_role": "kv_producer"}},
            "sleep": {"enable_sleep_mode": True},
            "offload": {"cpu_offload_gb": 1},
            "loader": {"load_format": "ipc_cache"},
            "lora": {"enable_lora": True},
            "draft": {"draft_model_path": "/models/draft"},
        }[case]
        model._model_config.update(config)
    model._init_weight_cache({"enable_weight_cache": option, **model._model_config})
    if option is True:
        with pytest.raises(ValueError):
            model._prepare_weight_cache()
    else:
        model._prepare_weight_cache()
        assert model.get_reload_config()["enabled"] is False
    daemon.start.assert_not_called()


def test_auto_cache_does_not_hide_daemon_startup_failure(auto_cache_model):
    model, daemon = auto_cache_model
    daemon.start.side_effect = RuntimeError("daemon failed")
    with pytest.raises(RuntimeError, match="daemon failed"):
        model._prepare_weight_cache()
    assert model._weight_cache is None


def test_disabled_cache_does_not_probe_environment(auto_cache_model, monkeypatch):
    model, daemon = auto_cache_model
    model._init_weight_cache({"enable_weight_cache": False})
    probe = MagicMock(side_effect=AssertionError("must not probe"))
    monkeypatch.setattr(model, "_weight_cache_unavailable_reason", probe)
    model._prepare_weight_cache()
    probe.assert_not_called()
    daemon.start.assert_not_called()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_daemon_gpu_missing_from_baseline_is_not_masked(monkeypatch):
    # The daemon's GPU (NVML 0) is missing before preload; an unrelated process
    # that starts on NVML 1 meanwhile must not stand in for it.
    with pytest.raises(RuntimeError, match="kv_cache_memory_bytes"):
        _start_with_snapshots(
            monkeypatch,
            [{1: (1000, {})}, {0: (1000, {900: 700}), 1: (1000, {950: 200})}],
            tp=1,
            gpu_uuids={0: "GPU-model", 1: "GPU-other"},
            sockets=["GPU-model"],
        )


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_daemon_gpus_are_matched_by_uuid_not_cuda_ordinal(monkeypatch):
    # CUDA ordinal 0 is NVML index 1 here. Only the unassigned NVML 0 fails its
    # first query; the daemon's GPU is in both snapshots and holds 30%.
    daemon = _start_with_snapshots(
        monkeypatch,
        [{1: (1000, {})}, {0: (1000, {950: 200}), 1: (1000, {900: 300})}],
        tp=1,
        gpu_uuids={0: "GPU-other", 1: "GPU-model"},
        sockets=["GPU-model"],
        environment={"CUDA_VISIBLE_DEVICES": "0"},
    )
    try:
        assert daemon._memory_fraction == 0.3
    finally:
        daemon.stop()


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_daemon_gpu_that_cannot_be_queried_is_not_accounted(monkeypatch):
    # One of two ranks serves a GPU whose UUID NVML no longer reports.
    with pytest.raises(RuntimeError, match="kv_cache_memory_bytes"):
        _start_with_snapshots(
            monkeypatch,
            [{0: (1000, {})}, {0: (1000, {900: 300})}],
            tp=2,
            gpu_uuids={0: "GPU-model"},
            sockets=["GPU-model", "GPU-lost"],
        )


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_daemon_gpu_without_a_uuid_is_not_accounted(monkeypatch):
    # The daemon's only GPU (NVML 0) is missing before preload and its UUID
    # cannot be read after it, so no socket matches; an unrelated process that
    # starts on NVML 1 meanwhile must not be counted as the daemon's rank.
    with pytest.raises(RuntimeError, match="kv_cache_memory_bytes"):
        _start_with_snapshots(
            monkeypatch,
            [{1: (1000, {})}, {0: (1000, {900: 700}), 1: (1000, {950: 200})}],
            tp=1,
            gpu_uuids={1: "GPU-other"},
            sockets=["GPU-model"],
        )


@pytest.mark.skipif(
    sys.platform == "win32", reason="Daemon process groups require POSIX"
)
def test_daemon_gpus_without_nvml_fall_back_to_counting(monkeypatch):
    # On ROCm there are no NVML UUIDs to match vLLM's socket names against.
    daemon = _start_with_snapshots(
        monkeypatch,
        [{0: (1000, {})}, {0: (1000, {900: 300})}],
        tp=1,
        gpu_uuids=None,
        sockets=["GPU-amd"],
    )
    try:
        assert daemon._memory_fraction == 0.3
    finally:
        daemon.stop()


def test_handoff_enables_pp_and_restricts_reload_parameters(auto_cache_model):
    model, daemon = auto_cache_model
    model._kv_handoff = True
    model._model_config.update(tensor_parallel_size=2, pipeline_parallel_size=2)
    model._init_weight_cache({"enable_weight_cache": True, **model._model_config})
    model._prepare_weight_cache()
    daemon.start.assert_called_once()
    info = model.get_reload_config()
    assert info["kv_cache_handoff"] is True
    assert set(info["parameters"]) == {"max_num_seqs", "max_num_batched_tokens"}
    for key, value in {
        "gpu_memory_utilization": 0.5,
        "enforce_eager": False,
        "max_model_len": 512,
    }.items():
        with pytest.raises(ValueError, match="KV handoff"):
            model.validate_reload({key: value})


def test_legacy_worker_cannot_stop_the_engine_for_a_kv_upgrade():
    model = FakeCachedModel()
    model._kv_handoff = True
    with pytest.raises(ValueError, match="Worker supporting KV handoff"):
        model.reload({"max_num_seqs": 32}, lambda stage: None)
    assert model.stops == 0


def _vllm_cache_model(
    monkeypatch,
    tmp_path,
    config,
    *,
    model_name="qwen3",
    size="0_6",
    model_format="pytorch",
    quantization="none",
):
    from .. import weight_cache
    from ..llm_family import match_llm
    from ..vllm import core

    family = match_llm(model_name, model_format, size, quantization, "huggingface")
    monkeypatch.setattr(core, "VLLM_VERSION", core.version.parse("0.34.0"))
    monkeypatch.setattr(
        core, "vllm", SimpleNamespace(__version__="0.34.0"), raising=False
    )
    model = core.VLLMChatModel("test-rep0", family, str(tmp_path), config)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(weight_cache, "package_version", lambda engine: "0.34.0")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
            version=SimpleNamespace(hip=None),
        ),
    )
    return model


@pytest.mark.parametrize("parallel", ["tensor_parallel_size", "pipeline_parallel_size"])
def test_xavier_snapshot_handoff(monkeypatch, tmp_path, parallel):
    config = {"tensor_parallel_size": 1, "pipeline_parallel_size": 1}
    config[parallel] = 2
    model = _vllm_cache_model(monkeypatch, tmp_path, config)
    monkeypatch.setattr(model, "_is_vllm_v1", lambda: True)
    xavier = dict(role="hybrid", rank=1, rank_address="127.0.0.1:1234")
    for backend in ({}, {"name": "lmcache"}):
        model.set_xavier_config(dict(xavier, cache_backend=backend))
        model._resolve_weight_cache()
        assert model._kv_handoff
        assert model._native_mp_route()[0]

    for overrides in (
        dict(role="decode"),
        dict(rank_address="nixl://127.0.0.1:1234"),
        dict(gpu_cache_bytes=0),
        dict(cpu_prefix_cache={"uid": "prefix"}),
        dict(autoscaling_lmcache=True),
        dict(native_scale_in=True),
        dict(shared_prefix=True),
        dict(heterogeneous=True),
    ):
        model.set_xavier_config({**xavier, **overrides})
        model._resolve_weight_cache()
        assert not model._kv_handoff
        assert not model._enable_weight_cache


@pytest.mark.parametrize(
    "metadata",
    [
        {"architectures": ["Gemma3ForCausalLM"], "sliding_window": 512},
        {"text_config": {"layer_types": ["full_attention", "sliding_attention"]}},
    ],
)
def test_mixed_attention_enables_shared_kv(monkeypatch, tmp_path, metadata):
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    model = _vllm_cache_model(monkeypatch, tmp_path, {})
    model._resolve_weight_cache()
    assert model._kv_handoff and model.get_reload_config()["enabled"]
    model._model_config["disable_hybrid_kv_cache_manager"] = True
    model._resolve_weight_cache()
    assert not model._kv_handoff


@pytest.mark.parametrize(
    "metadata",
    [
        {"layer_types": ["sliding_attention"]},
        {"text_config": {"layer_types": ["full_attention", "linear_attention"]}},
        {"kv_lora_rank": 512},
        {"architectures": ["DeepseekV3ForCausalLM"]},
    ],
)
def test_unsupported_kv_layout_preserves_native_defaults(
    monkeypatch, tmp_path, metadata
):
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    model = _vllm_cache_model(monkeypatch, tmp_path, {})
    model._resolve_weight_cache()
    assert not model._kv_handoff
    config = model._sanitize_model_config(model._model_config)
    assert "enforce_eager" not in config
    assert "compilation_config" not in config
    assert "async_scheduling" not in config
    assert "distributed_executor_backend" not in config


@pytest.mark.parametrize("arch", ["DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"])
def test_dense_mla_excludes_sparse_indexers(monkeypatch, tmp_path, arch):
    metadata = dict(architectures=[arch], kv_lora_rank=512)
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    model = _vllm_cache_model(monkeypatch, tmp_path, {})
    model._resolve_weight_cache()
    assert model._kv_handoff
    model._model_config["hf_overrides"] = {"index_topk": 2048}
    model._resolve_weight_cache()
    assert not model._kv_handoff


@pytest.mark.parametrize(
    "name",
    ["DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1214"],
)
def test_v41_handoff_requires_compression_sources(monkeypatch, tmp_path, name):
    from ..vllm.core import VLLMMultiModel

    text = dict(
        compress_ratios=[0, 2, 1],
        kv_source_layer_ids=[1, 2],
        index_source_layer_ids=[1, 2],
        index_topk=512,
        sliding_window=128,
    )
    metadata = dict(architectures=["DeepseekV41ForCausalLM"], text_config=text)
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    base = _vllm_cache_model(
        monkeypatch,
        tmp_path,
        {},
        model_name=name,
        size=552,
        model_format="fp8",
        quantization="fp8",
    )
    model = VLLMMultiModel(
        "test-rep0", base.model_family, str(tmp_path), {"pipeline_parallel_size": 2}
    )
    model._resolve_weight_cache()
    assert model.get_reload_config()["kv_cache_handoff"]
    model.set_xavier_config(dict(role="hybrid", rank=1, rank_address="replica"))
    model._resolve_weight_cache()
    assert model._kv_handoff
    model._model_config["hf_overrides"] = {"text_config": {"kv_source_layer_ids": []}}
    model._resolve_weight_cache()
    assert not model._kv_handoff


@pytest.mark.parametrize(
    "model_format,quantization", [("pytorch", "none"), ("fp8", "FP8")]
)
def test_glm53_handoff_requires_indexed_mla(
    monkeypatch, tmp_path, model_format, quantization
):
    metadata = dict(
        architectures=["GlmMoeDsaForCausalLM"],
        kv_lora_rank=512,
        index_topk=2048,
        index_head_dim=128,
    )
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    model = _vllm_cache_model(
        monkeypatch,
        tmp_path,
        {"tensor_parallel_size": 2},
        model_name="glm-5.3",
        size=753,
        model_format=model_format,
        quantization=quantization,
    )
    model._resolve_weight_cache()
    assert model.get_reload_config()["kv_cache_handoff"]
    model.set_xavier_config(dict(role="hybrid", rank=1, rank_address="replica"))
    model._resolve_weight_cache()
    assert model._kv_handoff
    model._model_config["hf_overrides"] = {"index_topk": 0}
    model._resolve_weight_cache()
    assert not model._kv_handoff


def test_text_only_qwen35_gdn_handoff(monkeypatch, tmp_path):
    from ..vllm.core import VLLMMultiModel

    metadata = dict(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=dict(layer_types=["linear_attention", "full_attention"]),
    )
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    base = _vllm_cache_model(
        monkeypatch, tmp_path, {}, model_name="qwen3.5", size="0_8"
    )
    model = VLLMMultiModel("test-rep0", base.model_family, str(tmp_path), {})
    model._resolve_weight_cache()
    assert not model._kv_handoff
    model._model_config["language_model_only"] = True
    model._resolve_weight_cache()
    assert model._kv_handoff
    model._model_config["mamba_cache_mode"] = "none"
    model._resolve_weight_cache()
    assert not model._kv_handoff


@pytest.mark.parametrize("legacy", [None, True, False])
def test_vllm_automatically_shares_kv_for_replacement(monkeypatch, tmp_path, legacy):
    config = {"pipeline_parallel_size": 2, "tensor_parallel_size": 2}
    if legacy is not None:
        config["enable_kv_cache_handoff"] = legacy
    model = _vllm_cache_model(monkeypatch, tmp_path, config)
    model._resolve_weight_cache()
    assert model._enable_weight_cache and model._kv_handoff
    assert "enable_kv_cache_handoff" not in model._reload_config
    assert model.get_reload_config()["kv_cache_handoff"]
    model._model_config.update(enable_prefix_caching=False, pipeline_parallel_size=1)
    model._resolve_weight_cache()
    assert not model._kv_handoff and not model.get_reload_config()["enabled"]
    assert "max_num_seqs" not in model.get_reload_config()["parameters"]
    assert model._model_config["enable_prefix_caching"] is False
    with pytest.raises(ValueError, match="shared GPU KV pool"):
        model.validate_reload({"max_num_seqs": 16})


@pytest.mark.parametrize("eager", [True, False, None])
@pytest.mark.parametrize("asynchronous", [True, False, None])
def test_kv_handoff_preserves_execution_settings(
    monkeypatch, tmp_path, eager, asynchronous
):
    config = {"tensor_parallel_size": 2, "pipeline_parallel_size": 2}
    if eager is not None:
        config["enforce_eager"] = eager
    if asynchronous is not None:
        config["async_scheduling"] = asynchronous
    model = _vllm_cache_model(monkeypatch, tmp_path, config)
    model._resolve_weight_cache()
    assert model._kv_handoff
    launch = model._sanitize_model_config(model._model_config)
    for key in ("enforce_eager", "async_scheduling"):
        assert (key in launch) == (key in config)
        assert launch.get(key) is config.get(key)


@pytest.mark.parametrize(
    "config,hybrid,eligible",
    [
        ({"hf_overrides": {"use_sliding_window": False}}, False, False),
        ({"disable_sliding_window": True}, False, True),
        ({"disable_sliding_window": True}, True, False),
    ],
)
def test_mistral_effective_window_selects_kv_layout(
    monkeypatch, tmp_path, config, hybrid, eligible
):
    saved = {"model_type": "mistral", "sliding_window": 4096}
    if hybrid:
        saved["layer_types"] = ["full_attention", "sliding_attention"]
    (tmp_path / "config.json").write_text(json.dumps(saved))
    model = _vllm_cache_model(
        monkeypatch, tmp_path, config, model_name="mistral-v0.1", size=7
    )
    model._resolve_weight_cache()
    assert model._kv_handoff is eligible
    assert model.get_reload_config()["enabled"] is eligible
    launch = model._sanitize_model_config(model._model_config)
    if eligible:
        assert launch["disable_sliding_window"]
    assert "enforce_eager" not in launch and "async_scheduling" not in launch


@pytest.mark.parametrize("nested", [False, True])
def test_sliding_hf_override_preserves_native_defaults(monkeypatch, tmp_path, nested):
    text = {"architectures": ["LlamaForCausalLM"], "layer_types": ["full_attention"]}
    override = {"layer_types": ["sliding_attention"], "sliding_window": 4096}
    saved = {"text_config": text} if nested else text
    overrides = {"text_config": override} if nested else override
    (tmp_path / "config.json").write_text(json.dumps(saved))
    model = _vllm_cache_model(monkeypatch, tmp_path, {"hf_overrides": overrides})
    model._resolve_weight_cache()
    assert not model._kv_handoff
    config = model._sanitize_model_config(model._model_config)
    assert config["hf_overrides"] == overrides
    assert "enforce_eager" not in config and "async_scheduling" not in config


@pytest.mark.parametrize("local", [False, True])
def test_unreadable_hf_override_preserves_native_defaults(monkeypatch, tmp_path, local):
    override = tmp_path / "override"
    override.mkdir()
    (override / "params.json").write_text('{"sliding_window":4096}')
    path = str(override) if local else "mistralai/Mistral-7B-v0.1"
    model = _vllm_cache_model(monkeypatch, tmp_path, {"hf_config_path": path})
    model._resolve_weight_cache()
    assert not model._kv_handoff
    config = model._sanitize_model_config(model._model_config)
    assert config["hf_config_path"] == path
    assert "enforce_eager" not in config and "async_scheduling" not in config
