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

# CI: linux
"""Unit tests for B2 v5: GPU orphan cleanup helpers.

Tests cover:
- _parse_gpu_indices: int / list / str / None formats
- _snapshot_gpu_occupying_pids: pynvml unavailable / mock
- _snapshot_gpu_free_ratio: pynvml unavailable / mock
- _kill_orphan_gpu_pids: diff-only / no-new-pids
- _wait_pids_dead: all-dead / timeout
- _wait_vram_reclaim_after_terminate: shared GPU / replica exit / timeout
- _query_gpu_occupying_pids: failed per-device query is reported
- _snapshot_replica_gpu_children: GPU-owning child / no PID visibility /
  failed device query
- _terminate_model: waits for a reparented child that still owns VRAM
- _poll_gpus_for_recover / recover_sub_pool: GPUs shared with
  other models, judged per device
"""

from unittest.mock import MagicMock, patch

import pytest


def test_parse_gpu_indices_int():
    from xinference.core.worker import _parse_gpu_indices

    assert _parse_gpu_indices(0) == [0]
    assert _parse_gpu_indices(3) == [3]


def test_parse_gpu_indices_list():
    from xinference.core.worker import _parse_gpu_indices

    assert _parse_gpu_indices([0, 1]) == [0, 1]
    assert _parse_gpu_indices([]) == []


def test_parse_gpu_indices_str():
    from xinference.core.worker import _parse_gpu_indices

    assert _parse_gpu_indices("0,1") == [0, 1]
    assert _parse_gpu_indices("2, 3, 4") == [2, 3, 4]
    assert _parse_gpu_indices("") == []


def test_parse_gpu_indices_none():
    from xinference.core.worker import _parse_gpu_indices

    assert _parse_gpu_indices(None) == []


def test_snapshot_gpu_occupying_pids_no_pynvml():
    with patch.dict("sys.modules", {"pynvml": None}):
        from xinference.core.worker import _snapshot_gpu_occupying_pids

        assert _snapshot_gpu_occupying_pids([0]) == set()


def test_snapshot_gpu_occupying_pids_with_mock():
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlInit.return_value = None
    mock_pynvml.nvmlDeviceGetHandleByIndex.return_value = "handle"
    mock_pynvml.nvmlDeviceGetComputeRunningProcesses.return_value = [
        MagicMock(pid=123),
        MagicMock(pid=456),
    ]
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
        from xinference.core.worker import _snapshot_gpu_occupying_pids

        pids = _snapshot_gpu_occupying_pids([0])
        assert pids == {123, 456}


def test_snapshot_gpu_free_ratio_no_pynvml():
    with patch.dict("sys.modules", {"pynvml": None}):
        from xinference.core.worker import _snapshot_gpu_free_ratio

        assert _snapshot_gpu_free_ratio([0]) == -1


def test_snapshot_gpu_free_ratio_with_mock():
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlInit.return_value = None
    handle = MagicMock()
    mock_pynvml.nvmlDeviceGetHandleByIndex.return_value = handle
    mem_info = MagicMock()
    mem_info.free = 22 * 1024 * 1024 * 1024  # 22 GiB
    mem_info.total = 24 * 1024 * 1024 * 1024  # 24 GiB
    mock_pynvml.nvmlDeviceGetMemoryInfo.return_value = mem_info
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
        from xinference.core.worker import _snapshot_gpu_free_ratio

        ratio = _snapshot_gpu_free_ratio([0])
        assert 0.9 <= ratio <= 0.95  # 22/24 ≈ 0.917


@pytest.mark.asyncio
async def test_kill_orphan_gpu_pids_diff_only():
    from xinference.core.worker import _kill_orphan_gpu_pids

    # psutil is imported locally inside _kill_orphan_gpu_pids, so we patch
    # sys.modules. Without this, psutil.Process(300) on a non-existent PID
    # raises NoSuchProcess and the kill is skipped before p.kill() is reached.
    # Each PID gets its own Process mock so we can attribute kill() calls.
    procs = {}

    def _make_proc(pid):
        if pid not in procs:
            m = MagicMock()
            m.is_running.return_value = True
            m.status.return_value = "running"
            m.cmdline.return_value = ["python", "-m", "vllm"]
            procs[pid] = m
        return procs[pid]

    mock_psutil = MagicMock()
    mock_psutil.Process.side_effect = _make_proc
    mock_psutil.NoSuchProcess = ProcessLookupError
    mock_psutil.AccessDenied = PermissionError
    mock_psutil.STATUS_ZOMBIE = "zombie"

    with patch("xinference.core.worker._snapshot_gpu_occupying_pids") as mock_snap:
        # _kill_orphan_gpu_pids calls _snapshot_gpu_occupying_pids once (for post_pids).
        # pre_pids is passed as argument, not from a snapshot call.
        mock_snap.return_value = {100, 200, 300}
        with patch.dict("sys.modules", {"psutil": mock_psutil}):
            await _kill_orphan_gpu_pids([0], {100, 200}, grace=0.01)
            killed_pids = {pid for pid, m in procs.items() if m.kill.called}
            assert 300 in killed_pids
            # PIDs in pre_pids must not be touched
            assert 100 not in killed_pids
            assert 200 not in killed_pids


@pytest.mark.asyncio
async def test_kill_orphan_gpu_pids_no_new():
    from xinference.core.worker import _kill_orphan_gpu_pids

    with patch("xinference.core.worker._snapshot_gpu_occupying_pids") as mock_snap:
        mock_snap.side_effect = [{100}, {100}]
        with patch("os.kill") as mock_kill:
            await _kill_orphan_gpu_pids([0], {100}, grace=0.01)
            assert mock_kill.call_count == 0


@pytest.mark.asyncio
async def test_wait_pids_dead_all_dead():
    from xinference.core.worker import _wait_pids_dead

    mock_psutil = MagicMock()
    mock_psutil.NoSuchProcess = ProcessLookupError
    mock_psutil.AccessDenied = PermissionError
    mock_psutil.Process.side_effect = ProcessLookupError("no such process")
    with patch.dict("sys.modules", {"psutil": mock_psutil}):
        import time

        _start = time.monotonic()
        await _wait_pids_dead({123, 456}, timeout=3.0)
        _elapsed = time.monotonic() - _start
        assert _elapsed < 1.0


@pytest.mark.asyncio
async def test_wait_pids_dead_timeout():
    from xinference.core.worker import _wait_pids_dead

    mock_psutil = MagicMock()
    mock_psutil.NoSuchProcess = ProcessLookupError
    mock_psutil.AccessDenied = PermissionError
    mock_proc = MagicMock()
    mock_proc.is_running.return_value = True
    mock_proc.status.return_value = "running"
    mock_psutil.Process.return_value = mock_proc
    with patch.dict("sys.modules", {"psutil": mock_psutil}):
        import time

        _start = time.monotonic()
        await _wait_pids_dead({123}, timeout=0.5)
        _elapsed = time.monotonic() - _start
        assert _elapsed >= 0.4


@pytest.mark.asyncio
async def test_kill_orphan_gpu_pids_model_uid_filter():
    """When model_uid is given, only processes with model_uid in cmdline
    (own or ancestor) should be killed."""
    from xinference.core.worker import _kill_orphan_gpu_pids

    procs = {}

    def _make_proc(pid, cmdline, parent=None):
        m = MagicMock()
        m.is_running.return_value = True
        m.status.return_value = "running"
        m.cmdline.return_value = cmdline
        m.parent.return_value = parent
        procs[pid] = m
        return m

    # PID 300: vLLM worker with model_uid in cmdline → should be killed
    _make_proc(300, ["Xinf", "vLLM", "worker:", "0", "[test-model-1]"])
    # PID 400: EngineCore, no model_uid in own cmdline, but parent has it
    parent_400 = _make_proc(401, ["Xinf", "vLLM", "worker:", "0", "[test-model-1]"])
    _make_proc(400, ["vllm::EngineCore"], parent=parent_400)
    # PID 500: unrelated process, no model_uid anywhere → should be skipped
    _make_proc(500, ["python", "some_other_app.py"])

    mock_psutil = MagicMock()

    def _process_side_effect(pid):
        if pid in procs:
            return procs[pid]
        raise ProcessLookupError(f"no such process {pid}")

    mock_psutil.Process.side_effect = _process_side_effect
    mock_psutil.NoSuchProcess = ProcessLookupError
    mock_psutil.AccessDenied = PermissionError
    mock_psutil.STATUS_ZOMBIE = "zombie"

    with patch("xinference.core.worker._snapshot_gpu_occupying_pids") as mock_snap:
        mock_snap.return_value = {300, 400, 500}
        with patch.dict("sys.modules", {"psutil": mock_psutil}):
            killed = await _kill_orphan_gpu_pids(
                [0], set(), model_uid="test-model-1", grace=0.01
            )
            assert 300 in killed
            assert 400 in killed
            assert 500 not in killed


@pytest.mark.asyncio
async def test_kill_orphan_gpu_pids_model_uid_skips_other_model():
    """When model_uid is given, processes belonging to a different model
    (different uid in cmdline) should be skipped."""
    from xinference.core.worker import _kill_orphan_gpu_pids

    procs = {}

    def _make_proc(pid, cmdline, parent=None):
        m = MagicMock()
        m.is_running.return_value = True
        m.status.return_value = "running"
        m.cmdline.return_value = cmdline
        m.parent.return_value = parent
        procs[pid] = m
        return m

    # PID 300: vLLM worker for a DIFFERENT model → should be skipped
    _make_proc(300, ["Xinf", "vLLM", "worker:", "0", "[other-model]"])

    mock_psutil = MagicMock()

    def _process_side_effect(pid):
        if pid in procs:
            return procs[pid]
        raise ProcessLookupError(f"no such process {pid}")

    mock_psutil.Process.side_effect = _process_side_effect
    mock_psutil.NoSuchProcess = ProcessLookupError
    mock_psutil.AccessDenied = PermissionError
    mock_psutil.STATUS_ZOMBIE = "zombie"

    with patch("xinference.core.worker._snapshot_gpu_occupying_pids") as mock_snap:
        mock_snap.return_value = {300}
        with patch.dict("sys.modules", {"psutil": mock_psutil}):
            killed = await _kill_orphan_gpu_pids(
                [0], set(), model_uid="test-model-1", grace=0.01
            )
            assert killed == []


def _spawn_sleeper():
    import subprocess
    import sys

    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def _stop(proc):
    proc.kill()
    proc.wait()


@pytest.mark.asyncio
async def test_wait_vram_reclaim_returns_at_once_on_shared_gpu():
    """The replica has exited; the GPU stays below the ready ratio because
    other processes use it. There is nothing left to wait for."""
    import time

    from xinference.core.worker import _wait_vram_reclaim_after_terminate

    replica = _spawn_sleeper()
    _stop(replica)

    with patch(
        "xinference.core.worker._snapshot_gpu_free_ratio", return_value=0.74
    ) as mock_ratio:
        _start = time.monotonic()
        reclaimed = await _wait_vram_reclaim_after_terminate(
            [0], {replica.pid}, model_uid="m-0", timeout=30, interval=0.05
        )
        _elapsed = time.monotonic() - _start

    assert reclaimed is True
    assert _elapsed < 1.0
    assert mock_ratio.call_count == 0


@pytest.mark.asyncio
async def test_wait_vram_reclaim_waits_for_replica_exit():
    """A replica process that is still alive is waited for, and the wait
    ends when it exits even though the device-wide ratio stays low."""
    from xinference.core.worker import _wait_vram_reclaim_after_terminate

    replica = _spawn_sleeper()
    polls = []

    def _ratio(devices):
        polls.append(devices)
        if len(polls) == 3:
            _stop(replica)
        return 0.74

    try:
        with patch("xinference.core.worker._snapshot_gpu_free_ratio", _ratio):
            reclaimed = await _wait_vram_reclaim_after_terminate(
                [0], {replica.pid}, model_uid="m-0", timeout=30, interval=0.05
            )
    finally:
        _stop(replica)

    assert reclaimed is True
    assert len(polls) == 3


@pytest.mark.asyncio
async def test_wait_vram_reclaim_stops_when_ratio_recovers():
    from xinference.core.worker import _wait_vram_reclaim_after_terminate

    replica = _spawn_sleeper()
    ratios = iter([0.5, 0.6, 0.95])
    try:
        with patch(
            "xinference.core.worker._snapshot_gpu_free_ratio",
            side_effect=lambda devices: next(ratios),
        ) as mock_ratio:
            reclaimed = await _wait_vram_reclaim_after_terminate(
                [0], {replica.pid}, model_uid="m-0", timeout=30, interval=0.05
            )
    finally:
        _stop(replica)

    assert reclaimed is True
    assert mock_ratio.call_count == 3


@pytest.mark.asyncio
async def test_wait_vram_reclaim_times_out_while_replica_holds_vram():
    """The bounded wait still covers a replica that does not exit."""
    import time

    from xinference.core.worker import _wait_vram_reclaim_after_terminate

    replica = _spawn_sleeper()
    try:
        with patch(
            "xinference.core.worker._snapshot_gpu_free_ratio", return_value=0.74
        ):
            _start = time.monotonic()
            reclaimed = await _wait_vram_reclaim_after_terminate(
                [0], {replica.pid}, model_uid="m-0", timeout=0.3, interval=0.05
            )
            _elapsed = time.monotonic() - _start
    finally:
        _stop(replica)

    assert reclaimed is False
    assert _elapsed >= 0.3


def _spawn_replica_with_child():
    """Start a stand-in replica process that owns one long-lived child."""
    import subprocess
    import sys

    import psutil

    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen("
        "[sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    replica = subprocess.Popen(
        [sys.executable, "-c", script], stdout=subprocess.PIPE, text=True
    )
    child = psutil.Process(int(replica.stdout.readline()))
    return replica, child


def _stop_replica_with_child(replica, child):
    import psutil

    _stop(replica)
    replica.stdout.close()
    try:
        child.kill()
        child.wait(timeout=5)
    except psutil.NoSuchProcess:
        pass


def _unused_pid(*excluded: int) -> int:
    """Return a PID that does not belong to any live process or excluded ID."""
    import os

    import psutil

    taken = set(psutil.pids()) | set(excluded) | {os.getpid(), os.getppid()}
    return max(taken, default=1) + 1000


def test_snapshot_replica_gpu_children():
    from xinference.core.worker import _snapshot_replica_gpu_children

    replica, child = _spawn_replica_with_child()
    unrelated = _unused_pid(replica.pid, child.pid)
    try:
        with patch("xinference.core.worker._query_gpu_occupying_pids") as query:
            # The child owns VRAM next to an unrelated process.
            query.return_value = ({child.pid, unrelated}, True)
            assert _snapshot_replica_gpu_children({replica.pid}, [0]) == {child.pid}
            # Only the replica itself is on the GPU.
            query.return_value = ({replica.pid, unrelated}, True)
            assert _snapshot_replica_gpu_children({replica.pid}, [0]) == set()
            # NVML cannot attribute anything to the replica (e.g. container
            # PID namespace): every descendant may be the one holding VRAM.
            query.return_value = ({unrelated}, True)
            assert _snapshot_replica_gpu_children({replica.pid}, [0]) == {child.pid}
            query.return_value = (set(), True)
            assert _snapshot_replica_gpu_children({replica.pid}, [0]) == {child.pid}
            # The replica is visible, but the query of another target GPU
            # failed: the child may be on that one.
            query.return_value = ({replica.pid, unrelated}, False)
            assert _snapshot_replica_gpu_children({replica.pid}, [0, 1]) == {child.pid}
    finally:
        _stop_replica_with_child(replica, child)


def test_query_gpu_occupying_pids_reports_failed_device():
    from xinference.core.worker import _query_gpu_occupying_pids

    def _processes(handle):
        if handle == 1:
            raise RuntimeError("NVML_ERROR_UNKNOWN")
        return [MagicMock(pid=123)]

    mock_pynvml = MagicMock()
    mock_pynvml.nvmlDeviceGetHandleByIndex.side_effect = lambda idx: idx
    mock_pynvml.nvmlDeviceGetComputeRunningProcesses.side_effect = _processes
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
        assert _query_gpu_occupying_pids([0]) == ({123}, True)
        assert _query_gpu_occupying_pids([0, 1]) == ({123}, False)
    with patch.dict("sys.modules", {"pynvml": None}):
        assert _query_gpu_occupying_pids([0]) == (set(), False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_idx, child_gpu",
    [
        pytest.param([0], 0, id="child_visible"),
        # GPU 0 lists the replica, the query of GPU 1 (where the child
        # lives) fails: the child must not be dropped from the wait.
        pytest.param([0, 1], None, id="query_fails_on_second_gpu"),
    ],
)
async def test_terminate_waits_for_reparented_gpu_child(
    monkeypatch, gpu_idx, child_gpu
):
    """The replica exits first while a child it started still owns VRAM on a
    shared GPU. The child cannot be attributed to the model once it has been
    reparented, so it has to be recorded before the pool is destroyed."""
    import sys
    from unittest.mock import AsyncMock

    import psutil

    import xinference.core.worker as worker_module
    from xinference.core.worker import WorkerActor

    replica, child = _spawn_replica_with_child()
    unrelated = _unused_pid(replica.pid, child.pid)
    uid = "model-x-0"
    polls = []

    def _processes(handle):
        if handle == 0:
            pids = [unrelated]  # another tenant of the shared GPU
            if psutil.pid_exists(replica.pid) and replica.poll() is None:
                pids.append(replica.pid)
            if child_gpu == 0 and child.is_running():
                pids.append(child.pid)
            return [MagicMock(pid=pid) for pid in pids]
        raise RuntimeError("NVML_ERROR_UNKNOWN")

    mock_pynvml = MagicMock()
    mock_pynvml.nvmlDeviceGetHandleByIndex.side_effect = lambda idx: idx
    mock_pynvml.nvmlDeviceGetComputeRunningProcesses.side_effect = _processes
    monkeypatch.setitem(sys.modules, "pynvml", mock_pynvml)

    class _Pool:
        sub_processes: dict = {}

        async def remove_sub_pool(self, address, force=False):
            _stop(replica)  # only the replica dies; its child lives on

    def _ratio(devices):
        # Another tenant keeps the GPU below the ready ratio throughout.
        polls.append(child.is_running())
        if len(polls) == 3:
            child.kill()
            child.wait(timeout=5)
        return 0.74

    async def _no_check(_worker):
        return None

    async def _no_orphans(*args, **kwargs):
        return []  # the reparented child no longer matches the model UID

    monkeypatch.setattr(worker_module, "check_control_session", _no_check)
    monkeypatch.setattr(worker_module, "_kill_orphan_gpu_pids", _no_orphans)
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", _ratio)
    monkeypatch.setattr(WorkerActor, "_finish_launch_progress", AsyncMock())

    worker = MagicMock()
    worker._control_fence = None
    worker._model_uid_launching_guard = {}
    worker._model_uid_to_model_status = {}
    worker._model_uid_to_model = {uid: None}
    worker._model_uid_to_subpool_addresses = {uid: {"addr-1"}}
    worker._model_uid_to_addr = {uid: "addr-1"}
    worker._model_uid_to_launch_args = {uid: {"model_uid": uid, "gpu_idx": gpu_idx}}
    worker._model_uid_to_model_spec = {uid: {}}
    worker._model_uid_to_pid = {uid: replica.pid}
    worker._model_uid_to_subpool_pids = {uid: {replica.pid}}
    worker._main_pool = _Pool()
    worker._event_collector_ref = None
    worker._status_guard_ref = MagicMock(update_instance_info=AsyncMock())
    worker._update_model_state = AsyncMock()
    worker.get_supervisor_ref = AsyncMock()

    try:
        await WorkerActor._terminate_model(worker, uid)
        # The unload returned only after the child released the GPU: the
        # first poll saw it alive, and it was gone when the wait ended.
        assert polls[:3] == [True, True, True]
        assert not child.is_running()
        assert replica.poll() is not None
    finally:
        _stop_replica_with_child(replica, child)


class _FakeNvml:
    """Stand-in for pynvml. ``devices`` maps a device index to its free VRAM
    ratio and its processes, a dict of PID to the share of the VRAM that the
    process reports (None if NVML does not report it). Both can be callables,
    and an exception in their place makes that query fail."""

    def __init__(self, devices):
        self.devices = devices

    @staticmethod
    def _value(value):
        return value() if callable(value) else value

    def nvmlInit(self):
        pass

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetCount(self):
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetMemoryInfo(self, handle):
        free = self._value(self.devices[handle]["free"])
        if isinstance(free, Exception):
            raise free
        return MagicMock(free=round(free * 1000), total=1000)

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        pids = self._value(self.devices[handle]["pids"])
        if isinstance(pids, Exception):
            raise pids
        return [
            MagicMock(
                pid=pid, usedGpuMemory=None if used is None else round(used * 1000)
            )
            for pid, used in pids.items()
        ]


def test_poll_gpus_for_recover():
    import os
    import sys

    from xinference.core.worker import _poll_gpus_for_recover

    other, other_child = _spawn_replica_with_child()
    known = {other.pid}
    unrelated = _unused_pid(other.pid, other_child.pid)

    def _check(devices, pids=known):
        with patch.dict(sys.modules, {"pynvml": _FakeNvml(devices)}):
            return _poll_gpus_for_recover(sorted(devices), pids)

    try:
        # Another model, its engine child and this process are known, and
        # what they use covers the gap to the ready ratio.
        busy = {
            "free": 0.6,
            "pids": {other.pid: 0.1, other_child.pid: 0.15, os.getpid(): 0.1},
        }
        assert _check({0: busy}) == (True, 0.6)
        # One process that nobody accounts for is enough to say no.
        unknown = {"free": 0.6, "pids": {other_child.pid: 0.2, unrelated: 0.2}}
        assert _check({0: unknown}) == (False, 0.6)
        # A child is not attributed to a model that does not own it.
        child_only = {"free": 0.6, "pids": {other_child.pid: 0.4}}
        assert _check({0: child_only}) == (True, 0.6)
        assert _check({0: child_only}, {unrelated}) == (False, 0.6)
        # The known processes have to account for the VRAM in use.
        partly = {"free": 0.25, "pids": {other.pid: 0.1}}
        assert _check({0: partly}) == (False, 0.25)
        mostly = {"free": 0.25, "pids": {other.pid: 0.1, other_child.pid: 0.55}}
        assert _check({0: mostly}) == (True, 0.25)
        no_usage = {"free": 0.25, "pids": {other.pid: 0.7, other_child.pid: None}}
        assert _check({0: no_usage}) == (False, 0.25)
        # Each GPU is judged on its own: a busy GPU with an empty list (no PID
        # visibility) or a failed query settles nothing, whatever GPU 0 shows.
        assert _check({0: busy, 1: {"free": 0.25, "pids": {}}}) == (False, 0.25)
        failed = RuntimeError("NVML_ERROR_UNKNOWN")
        assert _check({0: busy, 1: {"free": 0.25, "pids": failed}}) == (False, 0.25)
        # Every GPU has to give a memory reading, a reclaimed one next to it
        # does not make up for a failed one.
        assert _check({0: busy, 1: {"free": failed, "pids": {}}}) == (False, 0.6)
        reclaimed = {"free": 0.95, "pids": {}}
        assert _check({0: reclaimed, 1: {"free": failed, "pids": {}}}) == (False, 0.95)
        assert _check({0: {"free": failed, "pids": {}}}) == (False, -1)
        # A reclaimed GPU needs no owner.
        assert _check({0: busy, 1: reclaimed}) == (True, 0.6)
        assert _check({0: busy, 1: {"free": 0.95, "pids": {unrelated: 0.05}}}) == (
            True,
            0.6,
        )
    finally:
        _stop_replica_with_child(other, other_child)
    # Without NVML there is nothing to poll.
    with patch.dict(sys.modules, {"pynvml": None}):
        assert _poll_gpus_for_recover([0], known) == (None, -1)


class _RecoverOnSharedGpuWorker:
    """Worker stand-in whose crashed replica shares its GPUs with a model
    that is still running."""

    def __init__(self, other_pid, dead_replica_pids=None):
        from xinference.core.worker import WorkerActor

        self._recover_sub_pool = lambda address: WorkerActor._recover_sub_pool(
            self, address
        )
        self.recovered = False
        self._main_pool = MagicMock()
        self._main_pool.remove_sub_pool = _async_noop
        self._model_uid_to_addr = {"model-x-0": "addr-1", "other-0": "addr-2"}
        self._model_uid_to_launch_args = {
            "model-x-0": {"model_uid": "model-x-0", "model_name": "m"},
        }
        self._model_uid_to_recover_count = {"model-x-0": None}
        self._model_uid_to_subpool_pids = {"other-0": {other_pid}}
        if dead_replica_pids is not None:
            # terminate_model() failed and left the dead replica registered.
            self._model_uid_to_subpool_pids["model-x-0"] = set(dead_replica_pids)
        self._model_uid_to_subpool_addresses = {
            "model-x-0": {"addr-1"},
            "other-0": {"addr-2"},
        }
        self._model_uid_to_model: dict = {}
        self._event_collector_ref = None

    async def get_supervisor_ref(self, add_worker: bool = False):
        return None

    async def terminate_model(self, model_uid, is_model_die: bool = False):
        return None

    async def recover_model(self, launch_args):
        self.recovered = True


async def _async_noop(*args, **kwargs):
    return None


def _patch_recover_nvml(monkeypatch, devices, on_reading=None):
    """Simulate NVML for a recovery and return the list of minimum free
    ratios the recovery reads: one before the orphan scan, then one per poll
    of the wait loop. ``on_reading(n)`` runs ahead of the n-th one, right
    after the one before it."""
    import sys

    import xinference.core.worker as worker_module

    readings = []
    snapshot = worker_module._snapshot_gpu_free_ratio
    poll = worker_module._poll_gpus_for_recover

    def _record(free_ratio):
        readings.append(free_ratio)
        if on_reading is not None:
            on_reading(len(readings) + 1)

    def _counted_snapshot(device_indices):
        free_ratio = snapshot(device_indices)
        _record(free_ratio)
        return free_ratio

    def _counted_poll(device_indices, pids):
        ready, free_ratio = poll(device_indices, pids)
        _record(free_ratio)
        return ready, free_ratio

    async def _no_orphans(*args, **kwargs):
        return []

    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml(devices))
    monkeypatch.setattr(worker_module, "check_control_session", _async_noop)
    monkeypatch.setattr(worker_module, "_strip_test_envs", lambda args: (args, set()))
    monkeypatch.setattr(worker_module, "_kill_orphan_gpu_pids", _no_orphans)
    monkeypatch.setattr(worker_module, "_snapshot_gpu_free_ratio", _counted_snapshot)
    monkeypatch.setattr(worker_module, "_poll_gpus_for_recover", _counted_poll)
    if on_reading is not None:
        on_reading(1)
    return readings


@pytest.mark.asyncio
async def test_recover_does_not_wait_for_vram_of_other_models(monkeypatch):
    """The GPUs stay below the ready ratio only because another model uses
    them. Its processes are all that is left there, so the crashed replica
    is recovered without running into the reclaim timeout."""
    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()
    readings = _patch_recover_nvml(
        monkeypatch,
        {
            0: {"free": 0.6, "pids": {other.pid: 0.35}},
            1: {"free": 0.7, "pids": {other_child.pid: 0.25}},
        },
    )
    worker = _RecoverOnSharedGpuWorker(other.pid)
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    # One reading before the orphan scan and one in the wait loop.
    assert readings == [0.6, 0.6]


@pytest.mark.asyncio
async def test_recover_waits_for_vram_other_models_do_not_account_for(monkeypatch):
    """The only process on the busy GPU is a healthy model, but it reports
    10% of the VRAM while 75% is in use. The rest may still belong to the
    dead replica, so the recovery waits for the GPU to be reclaimed."""
    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()
    gpu0 = {"free": 0.25, "pids": {other.pid: 0.1}}

    def _on_reading(n):
        if n == 3:
            gpu0["free"] = 0.9

    readings = _patch_recover_nvml(monkeypatch, {0: gpu0}, _on_reading)
    worker = _RecoverOnSharedGpuWorker(other.pid)
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    assert readings == [0.25, 0.25, 0.9]


@pytest.mark.asyncio
async def test_recover_waits_for_busy_gpu_without_visible_owner(monkeypatch):
    """GPU 0 lists a healthy model, GPU 1 is busy with an empty process list.
    The process on GPU 0 says nothing about GPU 1, so the recovery waits
    until GPU 1 is reclaimed and then starts although GPU 0 stays in use."""
    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()
    gpu1 = {"free": 0.25, "pids": {}}

    def _on_reading(n):
        if n == 3:
            gpu1["free"] = 0.95

    readings = _patch_recover_nvml(
        monkeypatch,
        {
            0: {"free": 0.6, "pids": {other.pid: 0.2, other_child.pid: 0.15}},
            1: gpu1,
        },
        _on_reading,
    )
    worker = _RecoverOnSharedGpuWorker(other.pid)
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    assert readings == [0.25, 0.25, 0.6]


@pytest.mark.asyncio
async def test_recover_waits_for_gpu_without_memory_reading(monkeypatch):
    """GPU 0 is reclaimed, the memory query of GPU 1 fails at first. A
    partial snapshot says nothing about GPU 1, so the recovery keeps polling
    until GPU 1 gives a reading and that reading shows it reclaimed."""
    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()
    gpu1 = {"free": RuntimeError("NVML_ERROR_UNKNOWN"), "pids": {}}

    def _on_reading(n):
        if n == 3:
            gpu1["free"] = 0.25
        elif n == 4:
            gpu1["free"] = 0.95

    readings = _patch_recover_nvml(
        monkeypatch, {0: {"free": 0.95, "pids": {}}, 1: gpu1}, _on_reading
    )
    worker = _RecoverOnSharedGpuWorker(other.pid)
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    # GPU 1 is unreadable for the first two readings, busy without a visible
    # owner for the third and reclaimed for the last.
    assert readings == [0.95, 0.95, 0.25, 0.95]


@pytest.mark.asyncio
async def test_recover_does_not_wait_without_nvml(monkeypatch):
    """NVML goes away after the first reading. There is nothing left to
    poll, so the recovery goes on as it did before."""
    import sys

    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()

    def _on_reading(n):
        if n == 2:
            monkeypatch.setitem(sys.modules, "pynvml", None)

    readings = _patch_recover_nvml(
        monkeypatch, {0: {"free": 0.25, "pids": {}}}, _on_reading
    )
    worker = _RecoverOnSharedGpuWorker(other.pid)
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    assert readings == [0.25, -1]


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [False, True], ids=["dropped", "registered"])
async def test_recover_waits_for_leftover_of_dead_replica(monkeypatch, registered):
    """A process of the dead replica is still on a GPU next to another
    model. The recovery keeps waiting until it is gone, whether or not the
    dead replica is still registered."""
    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()
    leftover = _spawn_sleeper()

    def _on_reading(n):
        if n == 3:
            _stop(leftover)

    def _gpu1_pids():
        return (
            {other_child.pid: 0.3, leftover.pid: 0.1}
            if leftover.poll() is None
            else {other_child.pid: 0.3}
        )

    readings = _patch_recover_nvml(
        monkeypatch,
        {
            0: {"free": 0.6, "pids": {other.pid: 0.35}},
            1: {"free": lambda: 1 - sum(_gpu1_pids().values()), "pids": _gpu1_pids},
        },
        _on_reading,
    )
    worker = _RecoverOnSharedGpuWorker(
        other.pid, dead_replica_pids={leftover.pid} if registered else None
    )
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop(leftover)
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    # It was still there at the second reading, so the wait went on, and the
    # recovery started on the reading that saw it gone.
    assert len(readings) == 3


@pytest.mark.asyncio
async def test_recover_sees_model_registered_during_the_wait(monkeypatch):
    """While the recovery waits for a leftover, the worker registers a new
    model on that GPU. The recovery starts on the reading that finds only
    registered models, not at the end of the timeout."""
    from xinference.core.worker import WorkerActor

    other, other_child = _spawn_replica_with_child()
    leftover = _spawn_sleeper()
    newcomer = _spawn_sleeper()
    gpu1 = {"free": 0.6, "pids": {leftover.pid: 0.35}}
    worker = _RecoverOnSharedGpuWorker(other.pid)

    def _on_reading(n):
        if n == 3:
            _stop(leftover)
            gpu1["pids"] = {newcomer.pid: 0.35}
            worker._model_uid_to_subpool_pids["new-0"] = {newcomer.pid}

    readings = _patch_recover_nvml(
        monkeypatch,
        {
            0: {"free": 0.6, "pids": {other.pid: 0.2, other_child.pid: 0.15}},
            1: gpu1,
        },
        _on_reading,
    )
    try:
        await WorkerActor.recover_sub_pool(worker, "addr-1")
    finally:
        _stop(leftover)
        _stop(newcomer)
        _stop_replica_with_child(other, other_child)

    assert worker.recovered
    assert len(readings) == 3
