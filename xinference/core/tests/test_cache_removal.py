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

import asyncio
import os
import subprocess
import threading
from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from ... import constants
from ...model.image import BUILTIN_IMAGE_MODELS
from ...model.image.cache_manager import ImageCacheManager
from ...model.image.core import match_diffusion
from ...model.image.ocr.ocr_family import OCR_ENGINES
from ...model.image.sensenova_u1 import get_sensenova_checkpoint_files
from .. import worker as worker_module
from ..cache_tracker import CacheTrackerActor
from ..supervisor import SupervisorActor
from ..worker import WorkerActor


def cache_tracker_ref(tracker):
    return SimpleNamespace(
        **{
            name: AsyncMock(side_effect=getattr(tracker, name))
            for name, method in vars(type(tracker)).items()
            if not name.startswith("_") and callable(method)
        }
    )


def make_cache_link(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
    subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(link), str(target)],
        check=True,
        capture_output=True,
    )


def cache_row(path, kind="rerank", version="shared"):
    return {
        "model_type": kind,
        "model_version": version,
        "cache_status": True,
        "model_file_location": str(path),
    }


async def remove_test_cache(worker, version):
    """Test filesystem cleanup with a tracker that verifies one owner."""
    tracker = worker._cache_tracker_ref
    path = await tracker.list_deletable_models(version, worker.address)
    tracker.get_other_cache_paths = AsyncMock(return_value=[])

    async def remove_location(address, target):
        await tracker.confirm_and_remove_model(target[2], address)

    tracker.remove_cache_location = remove_location
    return await WorkerActor.confirm_and_remove_model(
        worker, version, expected_target=(version, "rerank", version, path)
    )


@pytest.fixture
def cache_cluster(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", str(tmp_path))
    tracker = CacheTrackerActor()
    ref = cache_tracker_ref(tracker)
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._cache_tracker_ref = ref
    supervisor._worker_address_to_worker = {}

    def worker(address, checkpoint=None, *, actor=None):
        w = SimpleNamespace() if actor is None else actor
        w.address = address
        w._cache_tracker_ref = ref
        w.list_deletable_models = AsyncMock(
            wraps=partial(WorkerActor.list_deletable_models, w)
        )
        w.confirm_and_remove_model = AsyncMock(
            wraps=partial(WorkerActor.confirm_and_remove_model, w)
        )
        supervisor._worker_address_to_worker[address] = w
        if checkpoint is not None:
            checkpoint.write_text(address, encoding="utf-8")
            tracker.record_model_version({"shared": [cache_row(checkpoint)]}, address)
        return w

    return supervisor, tracker, worker


def cache_locations(tracker, address):
    return {
        (
            row["model_name"],
            row.get("model_type"),
            row["model_version"],
            row["model_file_location"],
        )
        for row in tracker.list_cached_models(address)
    }


@pytest.fixture
def cache_only_worker(cache_cluster, tmp_path, monkeypatch):
    supervisor, tracker, make_worker = cache_cluster
    path = tmp_path / "unique"
    worker = make_worker(str(tmp_path), path)
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(worker_module, "XINFERENCE_LOG_CONSOLE", True)
    worker._download_model_files = partial(WorkerActor._download_model_files, worker)
    worker._check_model_is_valid = partial(WorkerActor._check_model_is_valid, worker)
    worker._upload_download_progress = Mock()
    worker._get_progressor = AsyncMock(return_value=MagicMock())
    worker._download_artifact_cleanup_lock = asyncio.Lock()
    worker._cache_uid_to_download_info = {}
    worker._launch_semaphore = asyncio.Semaphore(1)

    async def cache(quantization):
        return await WorkerActor.cache_builtin_model(
            worker,
            cache_uid="qwen-download",
            model_name="qwen2.5-instruct",
            model_size_in_billions="0_5",
            model_format="pytorch",
            quantization=quantization,
            model_engine="transformers",
            download_hub="huggingface",
            enable_virtual_env=True,
        )

    return supervisor, tracker, worker, path, cache


@pytest.mark.asyncio
async def test_invalid_llm_quantization_keeps_unrelated_cache_deletable(
    cache_only_worker, tmp_path, monkeypatch
):
    from ...model.cache_manager import CacheManager

    supervisor, tracker, worker, path, cache = cache_only_worker
    monkeypatch.setattr(CacheManager, "is_initialized", False)

    with pytest.raises(
        ValueError, match="Model not found.*quantization: invalid-quantization"
    ):
        await cache("invalid-quantization")

    assert list(tmp_path.iterdir()) == [path]
    assert await supervisor.list_deletable_models("shared") == [str(path)]
    assert await supervisor.confirm_and_remove_model("shared") is True
    assert not path.exists()
    assert not cache_locations(tracker, worker.address)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, match", [(ValueError, "after cache write"), (asyncio.CancelledError, None)]
)
async def test_cache_write_failure_keeps_deletion_blocked_after_inventory(
    cache_only_worker, monkeypatch, error, match
):
    from ...model.llm.cache_manager import LLMCacheManager

    supervisor, tracker, worker, path, cache = cache_only_worker
    model_name = "qwen2.5-instruct"
    model_version = "qwen2.5-instruct--0_5B--pytorch--none"
    output = None

    def write_then_fail(manager):
        nonlocal output
        output = Path(manager.get_cache_dir())
        output.mkdir(parents=True)
        (output / "weights").write_text("qwen", encoding="utf-8")
        raise error("failure after cache write")

    monkeypatch.setattr(LLMCacheManager, "cache", write_then_fail)
    with pytest.raises(error, match=match):
        await cache("none")
    assert output is not None

    async def assert_blocked():
        with pytest.raises(ValueError, match="ownership.*uncertain"):
            await supervisor.list_deletable_models("shared")
        with pytest.raises(ValueError, match="ownership.*uncertain"):
            await supervisor.confirm_and_remove_model("shared")
        worker.confirm_and_remove_model.assert_not_awaited()
        assert path.exists()

    await assert_blocked()
    report = {
        "shared": [cache_row(path)],
        model_name: [cache_row(output, "LLM", model_version)],
    }
    monkeypatch.setattr(worker_module, "get_model_version_infos", lambda: report)
    ref = worker._cache_tracker_ref
    await WorkerActor._record_model_versions_best_effort(worker, ref)
    ref.record_model_version.assert_awaited_once_with(report, worker.address)
    await assert_blocked()

    assert (output / "weights").read_text(encoding="utf-8") == "qwen"
    assert (model_name, "LLM", model_version, str(output)) in cache_locations(
        tracker, worker.address
    )


@pytest.mark.asyncio
async def test_flexible_nested_match_failure_keeps_deletion_blocked(
    cache_only_worker, tmp_path, monkeypatch
):
    from ...model.flexible import core as flexible_core
    from ...model.llm.core import create_llm_model_instance

    supervisor, _, worker, path, _ = cache_only_worker
    output = tmp_path / "flexible-weights"
    spec = flexible_core.FlexibleModelSpec(model_name="nested-llm", launcher="test.run")

    def launcher(model_uid, model_spec, **kwargs):
        output.write_text("weights", encoding="utf-8")
        return create_llm_model_instance(
            model_uid,
            "qwen2.5-instruct",
            "transformers",
            model_format="pytorch",
            model_size_in_billions="0_5",
            quantization="invalid-quantization",
            download_hub="huggingface",
            **kwargs,
        )

    monkeypatch.setattr(flexible_core, "match_flexible_model", lambda name: spec)
    monkeypatch.setattr(flexible_core, "get_launcher", lambda name: launcher)
    with pytest.raises(
        ValueError, match="Model not found.*quantization: invalid-quantization"
    ):
        await WorkerActor.cache_builtin_model(
            worker,
            cache_uid="flexible-test",
            model_name=spec.model_name,
            model_size_in_billions=None,
            model_format=None,
            quantization=None,
            model_engine=None,
            model_type="flexible",
        )

    assert output.read_text(encoding="utf-8") == "weights"
    with pytest.raises(ValueError, match="ownership.*uncertain"):
        await supervisor.list_deletable_models("shared")
    with pytest.raises(ValueError, match="ownership.*uncertain"):
        await supervisor.confirm_and_remove_model("shared")
    assert path.exists()


@pytest.fixture
def checkpoint_launch(cache_cluster, tmp_path, monkeypatch):
    from ...model.llm.cache_manager import LLMCacheManager
    from .test_cancel_launch_cleanup import _make_worker

    supervisor, tracker, make_worker = cache_cluster
    worker = make_worker(str(tmp_path), tmp_path / "unique", actor=_make_worker())
    worker.update_cache_status = partial(WorkerActor.update_cache_status, worker)
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(worker_module, "XINFERENCE_LOG_CONSOLE", True)
    output = tmp_path / "v2" / "qwen2_5-instruct-pytorch-0_5b-none" / "weights"

    def write_checkpoint(manager):
        assert Path(manager.get_cache_dir()) == output.parent
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("weights", encoding="utf-8")
        return str(output.parent)

    monkeypatch.setattr(LLMCacheManager, "cache", write_checkpoint)
    launch = partial(
        worker.launch_builtin_model,
        model_uid="qwen-rep0",
        model_name="qwen2.5-instruct",
        model_size_in_billions="0_5",
        model_format="pytorch",
        quantization="none",
        model_engine="transformers",
        download_hub="huggingface",
        enable_virtual_env=True,
        n_gpu=None,
    )
    return supervisor, tracker, worker, output, launch


@pytest.mark.asyncio
async def test_local_llm_launch_rejects_invalid_quantization_before_cache(
    checkpoint_launch, tmp_path
):
    supervisor, _, _, output, launch = checkpoint_launch
    local_model = tmp_path / "local-model"
    local_model.mkdir()

    with pytest.raises(
        ValueError, match="Model not found.*quantization: invalid-quantization"
    ):
        await launch(
            quantization="invalid-quantization",
            model_path=str(local_model),
            download_hub=None,
        )

    assert not output.exists()
    assert await supervisor.list_deletable_models("shared") == [
        str(tmp_path / "unique")
    ]
    assert await supervisor.confirm_and_remove_model("shared") is True
    assert local_model.is_dir()


@pytest.mark.asyncio
async def test_launch_publishes_cache_despite_progress_reporter_failure(
    checkpoint_launch,
):
    supervisor, tracker, worker, output, launch = checkpoint_launch
    reporter_error = RuntimeError("download reporter failed")
    worker._upload_download_progress = WorkerActor._upload_download_progress
    progress = worker._get_progressor.return_value

    def report(_fraction, _message, details):
        if details["stage"] == "loading":
            assert output.read_text(encoding="utf-8") == "weights"
            raise reporter_error

    progress.set_progress.side_effect = report
    with pytest.raises(RuntimeError, match="download reporter failed") as exc:
        await launch()

    assert exc.value is reporter_error
    version = "qwen2.5-instruct--0_5B--pytorch--none"
    assert ("qwen2.5-instruct", "LLM", version, str(output.parent)) in cache_locations(
        tracker, worker.address
    )
    assert str(output.parent) in await supervisor.list_deletable_models(version)


@pytest.mark.asyncio
async def test_flexible_reporter_failure_keeps_unlocated_checkpoint_guarded(
    checkpoint_launch, tmp_path, monkeypatch
):
    from ...model.flexible import core

    supervisor, tracker, worker, _, launch = checkpoint_launch
    spec = core.FlexibleModelSpec(model_name="custom-checkpoint", launcher="test.run")
    weights = tmp_path / "flexible-weights"
    reporter_error = RuntimeError("download reporter failed")

    def launcher(model_uid, model_spec, **kwargs):
        weights.write_bytes(b"weights")
        return core.FlexibleModel(model_uid, str(weights), model_spec)

    def report(_fraction, _message, details):
        if details["stage"] == "loading":
            assert weights.read_bytes() == b"weights"
            raise reporter_error

    monkeypatch.setattr(core, "match_flexible_model", lambda name: spec)
    monkeypatch.setattr(core, "get_launcher", lambda name: launcher)
    worker._upload_download_progress = WorkerActor._upload_download_progress
    worker._get_progressor.return_value.set_progress.side_effect = report
    with pytest.raises(RuntimeError) as exc:
        await launch(model_type="flexible", model_name=spec.model_name)

    assert exc.value is reporter_error
    [row] = tracker.get_model_versions(spec.model_name, "flexible")
    assert row["model_file_location"] == {worker.address: None}
    with pytest.raises(ValueError, match="ownership.*uncertain"):
        await supervisor.list_deletable_models("shared")
    with pytest.raises(ValueError, match="ownership.*uncertain"):
        await supervisor.confirm_and_remove_model("shared")
    assert weights.read_bytes() == b"weights"


@pytest.mark.asyncio
async def test_failed_launch_cache_publication_keeps_deletion_blocked(
    checkpoint_launch,
):
    supervisor, _, worker, output, launch = checkpoint_launch
    tracker_error = RuntimeError("cache publication failed")
    worker._cache_tracker_ref.record_model_version.side_effect = tracker_error

    with pytest.raises(RuntimeError, match="cache publication failed") as exc:
        await launch()

    assert exc.value is tracker_error
    assert output.read_text(encoding="utf-8") == "weights"
    with pytest.raises(ValueError, match="ownership.*uncertain"):
        await supervisor.confirm_and_remove_model("shared")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["reporter", "publication"])
async def test_launch_cancellation_keeps_written_cache_safe(checkpoint_launch, stage):
    supervisor, tracker, worker, output, launch = checkpoint_launch
    loop = asyncio.get_running_loop()
    waiting = asyncio.Event()
    release_reporter = threading.Event()

    def wait_for_reporter(_fraction, _message, details):
        if details["stage"] == "loading":
            loop.call_soon_threadsafe(waiting.set)
            assert release_reporter.wait(10)

    async def wait_for_tracker(*args):
        waiting.set()
        await asyncio.Future()

    if stage == "reporter":
        worker._upload_download_progress = WorkerActor._upload_download_progress
        worker._get_progressor.return_value.set_progress.side_effect = wait_for_reporter
    else:
        worker._cache_tracker_ref.record_model_version.side_effect = wait_for_tracker

    launch_task = asyncio.create_task(launch())
    try:
        await asyncio.wait_for(waiting.wait(), 10)
        assert output.read_text(encoding="utf-8") == "weights"
        with pytest.raises(ValueError, match="Cache (operations|producers) are active"):
            await supervisor.list_deletable_models("shared")
    finally:
        launch_task.cancel()
        release_reporter.set()
        with pytest.raises(asyncio.CancelledError):
            await launch_task

    if stage == "reporter":
        version = "qwen2.5-instruct--0_5B--pytorch--none"
        assert (
            "qwen2.5-instruct",
            "LLM",
            version,
            str(output.parent),
        ) in cache_locations(tracker, worker.address)
        assert str(output.parent) in await supervisor.list_deletable_models(version)
    else:
        with pytest.raises(ValueError, match="ownership.*uncertain"):
            await supervisor.list_deletable_models("shared")
        with pytest.raises(ValueError, match="ownership.*uncertain"):
            await supervisor.confirm_and_remove_model("shared")
        assert output.read_text(encoding="utf-8") == "weights"


@pytest.mark.asyncio
@pytest.mark.parametrize("late_worker", [False, True])
async def test_cache_delete_freezes_selected_workers(
    tmp_path, cache_cluster, late_worker
):
    supervisor, tracker, worker = cache_cluster
    a, b = tmp_path / "a", tmp_path / "b"
    first = worker("a", a)
    second = worker("b", None if late_worker else b)
    b.write_text("b", encoding="utf-8")
    row = cache_row(b, "image")

    async def remove_first(**kwargs):
        removed = await WorkerActor.confirm_and_remove_model(first, **kwargs)
        await WorkerActor.update_cache_status(second, "shared", row)
        return removed

    first.confirm_and_remove_model.side_effect = remove_first
    assert await supervisor.confirm_and_remove_model("shared") is late_worker
    assert not a.exists()
    assert not cache_locations(tracker, "a")
    assert b.read_text(encoding="utf-8") == "b"
    assert second.confirm_and_remove_model.await_count == int(not late_worker)
    expected = {("shared", "image", "shared", str(b))}
    if not late_worker:
        expected.add(("shared", "rerank", "shared", str(b)))
    assert cache_locations(tracker, "b") == expected


@pytest.mark.asyncio
async def test_cache_publisher_waits_for_unlink_after_final_check(
    tmp_path, monkeypatch, cache_cluster
):
    supervisor, tracker, worker = cache_cluster
    path, moved = tmp_path / "original", tmp_path / "moved"
    selected = worker("reranker", path)
    checked, publishing = asyncio.Event(), asyncio.Event()
    contents = []

    def inventory():
        moved.write_text("reranker", encoding="utf-8")
        path.write_text("image", encoding="utf-8")
        return {"shared": [cache_row(moved), cache_row(path, "image")]}

    monkeypatch.setattr(worker_module, "get_model_version_infos", inventory)
    ref = selected._cache_tracker_ref

    def pause_reply(method):
        async def reply(*args):
            result = method(*args)
            if selected.confirm_and_remove_model.await_count:
                checked.set()
                await publishing.wait()
                contents.append(path.read_text(encoding="utf-8"))
            return result

        return reply

    for method in ("get_other_cache_paths", "list_deletable_models"):
        if hasattr(ref, method):
            getattr(ref, method).side_effect = pause_reply(getattr(tracker, method))

    async def publish():
        await checked.wait()
        publishing.set()
        await WorkerActor._record_model_versions_best_effort(selected, ref)

    removed, _ = await asyncio.wait_for(
        asyncio.gather(supervisor.confirm_and_remove_model("shared"), publish()), 10
    )
    assert removed is True
    assert contents == ["reranker"]
    assert path.read_text(encoding="utf-8") == "image"
    assert moved.read_text(encoding="utf-8") == "reranker"
    assert cache_locations(tracker, "reranker") == {
        ("shared", "image", "shared", str(path)),
        ("shared", "rerank", "shared", str(moved)),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conflict",
    [
        "case",
        "chain",
        "draft",
        "descendant",
        "missing-path",
        "same-path",
        "same-type",
        "same-version",
        "old-worker",
        "busy",
    ],
)
async def test_later_worker_conflict_blocks_all_cache_removals(
    tmp_path, cache_cluster, conflict
):
    supervisor, tracker, worker = cache_cluster
    first = worker("a", tmp_path / "a")
    path = tmp_path / "checkpoint"
    second = worker("b")
    other = path
    if conflict == "chain":
        source = tmp_path / "source"
        source.mkdir()
        make_cache_link(path, source)
        other = tmp_path / "image-link"
        make_cache_link(other, path)
        checkpoint = path / "weights"
    else:
        checkpoint = path
    checkpoint.write_text("b", encoding="utf-8")
    tracker.record_model_version({"shared": [cache_row(path)]}, "b")
    reason = "another owner"
    if conflict == "case":
        other = path.with_name(path.name.upper())
        if not other.exists():
            pytest.skip("Cache directory is case-sensitive")
    if conflict in ("draft", "descendant"):
        checkpoint.unlink()
        path.mkdir()
        other = (
            tmp_path / "checkpoint-draft-small"
            if conflict == "draft"
            else path / "nested"
        )
        other.mkdir()
        checkpoint = other / "weights"
        checkpoint.write_text("b", encoding="utf-8")
    if conflict == "old-worker":

        async def legacy_preview(model_version):
            return [str(path)]

        second.list_deletable_models = legacy_preview
        reason = "Worker b cannot verify"
    elif conflict == "busy":
        second._cache_uid_to_download_info = {"in-progress": object()}
        reason = "producers are active"
    else:
        kind = "rerank" if conflict == "same-type" else "image"
        version = "other"
        if conflict == "same-version":
            version = "shared"
            other = tmp_path / "image-checkpoint"
            other.write_text("image", encoding="utf-8")
            reason = "multiple owners"
        row = cache_row(other, kind, version)
        if conflict == "missing-path":
            row["model_file_location"] = None
            reason = "incomplete"
        tracker.record_model_version({version: [row]}, "b")
    before = cache_locations(tracker, "b")
    for action in (
        supervisor.confirm_and_remove_model,
        supervisor.list_deletable_models,
    ):
        with pytest.raises(ValueError, match=reason):
            await action("shared")
    first.confirm_and_remove_model.assert_not_awaited()
    second.confirm_and_remove_model.assert_not_awaited()
    assert (tmp_path / "a").read_text(encoding="utf-8") == "a"
    assert checkpoint.read_text(encoding="utf-8") == "b"
    if conflict == "same-version":
        assert other.read_text(encoding="utf-8") == "image"
    assert cache_locations(tracker, "b") == before


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2])
async def test_unique_cache_owner_can_delete_on_all_selected_workers(
    tmp_path, cache_cluster, count
):
    supervisor, tracker, worker = cache_cluster
    paths = [tmp_path / str(index) for index in range(count)]
    for path in paths:
        worker(path.name, path)
    assert set(await supervisor.list_deletable_models("shared")) == {
        str(p) for p in paths
    }
    assert await supervisor.confirm_and_remove_model("shared") is True
    assert all(
        not path.exists() and not cache_locations(tracker, path.name) for path in paths
    )


@pytest.mark.asyncio
async def test_wan_conversion_lock_covers_tracker_cleanup(tmp_path, cache_cluster):
    from filelock import FileLock, Timeout

    supervisor, tracker, worker = cache_cluster
    selected = worker("a")
    version = "Wan2.1-1.3B-mlx"
    checkpoint = tmp_path / version
    checkpoint.write_text("checkpoint", encoding="utf-8")
    lock_path = tmp_path / f"{version}.mlx-video.lock"
    tracker.record_model_version(
        {version: [cache_row(checkpoint, "video", version)]}, "a"
    )
    lock = FileLock(lock_path, preserve_lock_file=True, timeout=0)

    async def clear(address, target):
        assert not checkpoint.exists()
        with pytest.raises(Timeout):
            with lock:
                pytest.fail("Conversion lock was released before tracker cleanup")
        tracker.remove_cache_location(address, target)

    cleanup = AsyncMock(side_effect=clear)
    selected._cache_tracker_ref.remove_cache_location = cleanup
    assert await supervisor.confirm_and_remove_model(version)
    cleanup.assert_awaited_once()
    if os.name == "posix":
        assert lock_path.stat().st_mode & 0o111 == 0
    with lock:
        assert not cache_locations(tracker, "a")


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", [False, True], ids=["two-paths", "duplicate"])
@pytest.mark.parametrize("from_worker", [False, True])
async def test_batched_cache_paths_survive_replay(
    tmp_path, cache_cluster, duplicate, from_worker
):
    supervisor, tracker, worker = cache_cluster
    selected = worker("a")
    first = tmp_path / "first"
    second = first if duplicate else tmp_path / "second"
    for path in (first, second):
        path.write_text(path.name, encoding="utf-8")
    for batch in ((first, second), (second, first)):
        rows = [cache_row(p) for p in batch]
        if from_worker:
            await WorkerActor.update_cache_status(selected, "shared", rows)
        else:
            tracker.record_model_version({"shared": rows}, "a")
        locations = tracker.list_cached_models("a")
        assert {row["model_file_location"] for row in locations} == {
            str(first),
            str(second),
        }
    if duplicate:
        # Repeated reports of one entry are one removable owner.
        assert await supervisor.confirm_and_remove_model("shared")
        selected.confirm_and_remove_model.assert_awaited_once()
        assert not first.exists()
    else:
        with pytest.raises(ValueError, match="multiple owners"):
            await supervisor.confirm_and_remove_model("shared")
        selected.confirm_and_remove_model.assert_not_awaited()
        assert first.is_file() and second.is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("older_peer", ["supervisor", "tracker"])
async def test_unverifiable_peer_preserves_cache(tmp_path, cache_cluster, older_peer):
    supervisor, tracker, worker = cache_cluster
    path = tmp_path / "checkpoint"
    selected = worker("w")
    path.write_text("weights", encoding="utf-8")
    tracker.record_model_version(
        {"shared": [{**cache_row(path), "cache_status": False}]}, "w"
    )
    await WorkerActor.update_cache_status(selected, "shared", cache_row(path))
    if older_peer == "supervisor":
        with pytest.raises(ValueError, match="expected owner and path"):
            await selected.list_deletable_models(model_version="shared")
        assert await selected.confirm_and_remove_model(model_version="shared") is False
    else:
        ref = selected._cache_tracker_ref
        if hasattr(ref, "get_deletion_targets"):
            del ref.get_deletion_targets
        with pytest.raises(ValueError, match="cache tracker cannot verify"):
            await supervisor.confirm_and_remove_model("shared")
        selected.confirm_and_remove_model.assert_not_awaited()
    assert path.read_text(encoding="utf-8") == "weights"
    assert cache_locations(tracker, "w") == {("shared", "rerank", "shared", str(path))}


@pytest.mark.asyncio
async def test_independent_cache_links_can_share_a_source(tmp_path, cache_cluster):
    supervisor, tracker, worker = cache_cluster
    worker("a")
    source, selected, other = (tmp_path / p for p in ("source", "a", "b"))
    source.mkdir()
    (source / "weights").write_text("shared source", encoding="utf-8")
    make_cache_link(selected, source)
    make_cache_link(other, source)
    tracker.record_model_version({"shared": [cache_row(selected)]}, "a")
    tracker.record_model_version({"other": [cache_row(other, "image", "other")]}, "a")
    assert await supervisor.confirm_and_remove_model("shared")
    assert not selected.exists()
    assert (other / "weights").read_text(encoding="utf-8") == "shared source"
    assert cache_locations(tracker, "a") == {("other", "image", "other", str(other))}


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["peer", "subdir/checkpoint", "CHECKPOINT"])
async def test_independent_hard_link_can_be_deleted(tmp_path, cache_cluster, entry):
    supervisor, tracker, worker = cache_cluster
    path = tmp_path / "checkpoint"
    other = tmp_path / entry
    worker("a", path)
    if other.exists():
        pytest.skip("Cache directory does not support distinct case variants")
    other.parent.mkdir(exist_ok=True)
    os.link(path, other)
    tracker.record_model_version({"peer": [cache_row(other, "image", "peer")]}, "a")

    assert await supervisor.confirm_and_remove_model("shared")
    assert not path.exists()
    assert other.read_text(encoding="utf-8") == "a"
    assert cache_locations(tracker, "a") == {("peer", "image", "peer", str(other))}


@pytest.mark.asyncio
async def test_case_alias_of_hard_link_is_the_same_entry(tmp_path, cache_cluster):
    supervisor, tracker, worker = cache_cluster
    path = tmp_path / "checkpoint"
    selected = worker("a", path)
    alias = path.with_name(path.name.upper())
    if not alias.exists():
        pytest.skip("Cache directory is case-sensitive")
    os.link(path, tmp_path / "independent-name")
    tracker.record_model_version({"peer": [cache_row(alias, "image", "peer")]}, "a")

    with pytest.raises(ValueError, match="another owner"):
        await supervisor.confirm_and_remove_model("shared")
    selected.confirm_and_remove_model.assert_not_awaited()
    assert path.read_text(encoding="utf-8") == "a"


@pytest.mark.asyncio
async def test_ocria_cache_versions_remain_independent_after_worker_restart(
    tmp_path, monkeypatch
):
    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    for name in (
        "get_engine_params_by_name",
        "get_engine_params_by_name_with_virtual_env",
    ):
        monkeypatch.setattr(
            worker_module, name, lambda _kind, model, **_kwargs: OCR_ENGINES[model]
        )

    async def setup_worker(address):
        tracker = CacheTrackerActor()
        tracker_ref = cache_tracker_ref(tracker)
        worker = SimpleNamespace(address=address, _cache_tracker_ref=tracker_ref)
        worker.list_deletable_models = partial(
            WorkerActor.list_deletable_models, worker
        )
        await WorkerActor._record_model_versions_best_effort(worker, tracker_ref)
        return worker, tracker

    names = ("OCRia-1", "OCRia-nano-1")
    worker, tracker = await setup_worker("worker:9978")
    specs = [spec for name in names for spec in BUILTIN_IMAGE_MODELS[name]]
    assert [len(tracker.get_model_versions(name)) for name in names] == [6, 2]
    for name in names:
        assert not await WorkerActor.list_cached_models(worker, name)

    expected = {}
    engines = {"pytorch": "transformers", "ggufv2": "llama.cpp", "onnx": "onnxruntime"}
    for spec in specs:
        quantization = getattr(spec, "quantization", None)
        version = f"{spec.model_name}--{spec.model_hub}--{spec.model_format}"
        if quantization:
            version += f"--{quantization}"
        manager = ImageCacheManager(spec)
        path = Path(manager.get_cache_dir())
        await WorkerActor.update_cache_status(
            worker, spec.model_name, spec.to_version_info(), model_type="image"
        )
        assert not tracker.list_deletable_models(version, worker.address)
        path.mkdir(parents=True)
        if spec.model_format == "ggufv2":
            # Both quantizations from the same hub reference the same projector and prompt.
            hub_dir = tmp_path / spec.model_hub
            hub_dir.mkdir(exist_ok=True)
            (
                path / spec.model_file_name_template.format(quantization=quantization)
            ).touch()
            for name in (spec.multimodal_projector, spec.ocr_prompt_file):
                target = hub_dir / name
                target.touch()
                (path / name).symlink_to(target)
        assert manager.get_cache_status()
        await WorkerActor.update_cache_status(
            worker, spec.model_name, spec.to_version_info(), model_type="image"
        )
        expected[version] = (spec, manager, path, quantization)

    async def assert_listing(worker, remaining):
        rows = []
        for name in names:
            rows.extend(await WorkerActor.list_cached_models(worker, name))
        assert len(rows) == len(remaining)
        assert {row["model_version"] for row in rows} == set(remaining)
        for row in rows:
            spec, _, path, quantization = expected[row["model_version"]]
            assert row["path"] == str(path)
            assert row["model_hub"] == spec.model_hub
            assert row["model_format"] == spec.model_format
            assert row["quantization"] == quantization
            assert row["model_engine"] == [engines[spec.model_format]]

    assert len(expected) == len({entry[2] for entry in expected.values()}) == 8
    await assert_listing(worker, expected)
    # A fresh tracker must discover all cached files even in the same process.
    restarted, restarted_tracker = await setup_worker("worker:9980")
    await assert_listing(restarted, expected)

    remaining = set(expected)
    for version, (_, manager, path, _) in expected.items():
        target = restarted_tracker.get_deletion_targets(version, [restarted.address])
        assert str(path) in await restarted.list_deletable_models(
            version, expected_target=target[restarted.address]
        )
        assert await WorkerActor.confirm_and_remove_model(
            restarted, version, expected_target=target[restarted.address]
        )
        assert not manager.get_cache_status()
        assert not restarted_tracker.get_deletion_targets(version, [restarted.address])
        remaining.remove(version)
        assert all(expected[other][1].get_cache_status() for other in remaining)
        await assert_listing(restarted, remaining)


@pytest.mark.asyncio
async def test_remove_cache_reaches_every_worker_after_a_failure(
    tmp_path, cache_cluster
):
    supervisor, _, worker = cache_cluster
    failing = worker("w1:1", tmp_path / "first")
    healthy = worker("w2:2", tmp_path / "second")
    failing.confirm_and_remove_model.return_value = False
    healthy.confirm_and_remove_model.return_value = True
    assert not await supervisor.confirm_and_remove_model("shared")

    for worker in (failing, healthy):
        worker.confirm_and_remove_model.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize("order", [("Q4_0", "Q8_0"), ("Q8_0", "Q4_0")])
@pytest.mark.parametrize("quantization_to_remove", ["Q4_0", "Q8_0"])
async def test_remove_sensenova_gguf_cache_reclaims_only_selected_weights(
    tmp_path, monkeypatch, hub, order, quantization_to_remove
):
    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr("xinference.model.utils.IS_NEW_HUGGINGFACE_HUB", True)

    if hub == "huggingface":
        hub_root = tmp_path / "huggingface"
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub_root))
        repo = hub_root / "models--sensenova--SenseNova-U1.6-8B-MoT-GGUF"
        snapshot = repo / "snapshots" / "revision"
        blobs = repo / "blobs"
        download_module = "huggingface_hub"
        pattern_key = "allow_patterns"
    else:
        hub_root = tmp_path / "modelscope"
        monkeypatch.setenv("MODELSCOPE_CACHE", str(hub_root))
        snapshot = hub_root / "models" / "SenseNova" / "SenseNova-U1.6-8B-MoT-GGUF"
        blobs = snapshot
        download_module = "modelscope.hub.snapshot_download"
        pattern_key = "allow_file_pattern"

    def download(_model_id, **kwargs):
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        for name in kwargs[pattern_key]:
            file = snapshot / name
            blob = blobs / name
            if not blob.exists():
                blob.write_text(name, encoding="utf-8")
                if file != blob:
                    file.symlink_to(blob)
        return str(snapshot)

    monkeypatch.setattr(import_module(download_module), "snapshot_download", download)

    model_name = "SenseNova-U1.6-8B-MoT-GGUF"
    filenames = {}
    managers = {}
    for quantization in order:
        spec = match_diffusion(model_name, hub, quantization=quantization)
        filenames[quantization] = get_sensenova_checkpoint_files(spec)
        manager = ImageCacheManager(spec)
        manager.cache()
        assert manager.get_cache_status()
        managers[quantization] = manager

    removed = managers[quantization_to_remove]
    removed_weight = blobs / filenames[quantization_to_remove][0]
    tracker = SimpleNamespace(
        list_deletable_models=AsyncMock(return_value=removed.get_cache_dir()),
        confirm_and_remove_model=AsyncMock(),
    )
    worker = SimpleNamespace(_cache_tracker_ref=tracker, address="127.0.0.1:0")

    for quantization, manager in managers.items():
        assert {p.name for p in Path(manager.get_cache_dir()).iterdir()} == set(
            filenames[quantization]
        )
    assert removed_weight.is_file()
    assert await remove_test_cache(worker, f"{model_name}--{quantization_to_remove}")
    assert not removed.get_cache_status()
    assert not removed_weight.exists()

    remaining = next(q for q in order if q != quantization_to_remove)
    remaining_manager = managers[remaining]
    assert remaining_manager.get_cache_status()
    for name in filenames[remaining]:
        assert (Path(remaining_manager.get_cache_dir()) / name).read_text(
            encoding="utf-8"
        ) == name


@pytest.mark.parametrize("hub", ["huggingface", "modelscope"])
@pytest.mark.parametrize(
    "order", [("LTX-2.5", "LTX-2.5-Dev"), ("LTX-2.5-Dev", "LTX-2.5")]
)
@pytest.mark.parametrize("variant_to_remove", ["LTX-2.5", "LTX-2.5-Dev"])
async def test_remove_ltx25_cache_reclaims_only_variant_exclusive_weights(
    tmp_path, monkeypatch, hub, order, variant_to_remove
):
    """Two LTX-2.5 variants share the same Hub repo but select different
    weights via ignore_patterns.  Each cache must only contain the files its
    variant selected so that removing one variant reclaims its exclusive
    weights instead of leaving them referenced by the other cache."""
    import os
    import shutil
    from fnmatch import fnmatchcase

    from ...model.video.cache_manager import VideoCacheManager
    from ...model.video.core import match_diffusion

    cache_root = str(tmp_path / "cache")
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(worker_module, "XINFERENCE_CACHE_DIR", cache_root)
    monkeypatch.setattr("xinference.model.utils.IS_NEW_HUGGINGFACE_HUB", True)

    if hub == "huggingface":
        hub_root = tmp_path / "huggingface"
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub_root))
        repo_dir = hub_root / "models--Lightricks--LTX-2.5-Diffusers"
        snapshot = repo_dir / "snapshots" / "revision"
        blobs = repo_dir / "blobs"
        download_module = "huggingface_hub"
    else:
        hub_root = tmp_path / "modelscope"
        monkeypatch.setenv("MODELSCOPE_CACHE", str(hub_root))
        snapshot = hub_root / "models" / "Lightricks" / "LTX-2.5-Diffusers"
        blobs = snapshot
        download_module = "modelscope.hub.snapshot_download"

    shared_files = [
        "model_index.json",
        "scheduler/scheduling_flow_tex0.json",
        "tokenizer/tokenizer_config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors",
    ]
    distilled_only = [
        "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00003-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00004-of-00004.safetensors",
    ]
    dev_only = [
        "transformer_full/diffusion_pytorch_model-00001-of-00004.safetensors",
        "transformer_full/diffusion_pytorch_model-00002-of-00004.safetensors",
        "transformer_full/diffusion_pytorch_model-00003-of-00004.safetensors",
        "transformer_full/diffusion_pytorch_model-00004-of-00004.safetensors",
    ]
    all_files = shared_files + distilled_only + dev_only

    def _ensure_file(name):
        """Create the file in the shared snapshot and its blob."""
        file = snapshot / name
        blob = blobs / name
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            blob.write_text(name, encoding="utf-8")
        # When blobs and snapshot share the same directory (ModelScope), the
        # blob write already created the file and no link is needed.
        if file == blob:
            return
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists() or file.is_symlink():
            file.unlink()
        try:
            file.symlink_to(blob)
        except OSError:
            shutil.copy2(str(blob), str(file))

    def download(_repo_id, **kwargs):
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        # Create ALL files in the shared snapshot, simulating what happens
        # when both variants download from the same Hub repo.
        for name in all_files:
            _ensure_file(name)
        return str(snapshot)

    monkeypatch.setattr(import_module(download_module), "snapshot_download", download)

    managers = {}
    expected_files = {}
    for model_name in order:
        spec = match_diffusion(model_name, hub)
        manager = VideoCacheManager(spec)
        manager.cache()
        assert manager.get_cache_status()
        managers[model_name] = manager
        ignore = (spec.cache_config or {}).get("ignore_patterns", [])
        expected_files[model_name] = {
            f
            for f in all_files
            if not any(fnmatchcase(Path(f).as_posix(), pat) for pat in ignore)
        }

    # Each cache should only contain its variant's selected files (plus the
    # internal cache source manifest, which is not a model file).
    for model_name, manager in managers.items():
        cache_dir = Path(manager.get_cache_dir())
        cache_files = set()
        for p in cache_dir.rglob("*"):
            if p.is_file() or p.is_symlink():
                rel = p.relative_to(cache_dir).as_posix()
                if rel == "__cache_source_paths.json":
                    continue
                cache_files.add(rel)
        assert cache_files == expected_files[model_name], (
            f"{model_name} cache mismatch: "
            f"got {sorted(cache_files)}, "
            f"expected {sorted(expected_files[model_name])}"
        )

    # Remove one variant and verify its exclusive weights are reclaimed.
    removed = managers[variant_to_remove]
    removed_exclusive = distilled_only if variant_to_remove == "LTX-2.5" else dev_only
    removed_blobs = [blobs / name for name in removed_exclusive]

    tracker = SimpleNamespace(
        list_deletable_models=AsyncMock(return_value=removed.get_cache_dir()),
        confirm_and_remove_model=AsyncMock(),
    )
    worker = SimpleNamespace(_cache_tracker_ref=tracker, address="127.0.0.1:0")
    worker.list_deletable_models = partial(WorkerActor.list_deletable_models, worker)

    for blob in removed_blobs:
        assert blob.is_file()

    assert await WorkerActor.confirm_and_remove_model(worker, variant_to_remove)
    assert not removed.get_cache_status()

    # The removed variant's exclusive weights should be reclaimed because no
    # other cache references them. On Windows, symlinks fall back to copies and
    # the manifest paths may not resolve to managed Hub roots, so skip the blob
    # check there. On Linux CI, symlinks resolve correctly and the blobs are
    # deleted.
    if os.name != "nt":
        for blob in removed_blobs:
            assert not blob.exists(), f"{blob} should have been reclaimed"
    else:
        # On Windows, at least verify the cache directory was removed.
        assert not Path(removed.get_cache_dir()).exists()

    # The remaining variant's cache should still work.
    remaining_name = next(n for n in order if n != variant_to_remove)
    remaining_manager = managers[remaining_name]
    assert remaining_manager.get_cache_status()
    for name in expected_files[remaining_name]:
        path = Path(remaining_manager.get_cache_dir()) / name
        assert path.exists(), f"{name} missing from remaining cache"
