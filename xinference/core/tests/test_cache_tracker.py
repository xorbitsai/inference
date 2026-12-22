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

import pytest

from ..cache_tracker import CacheTrackerActor


@pytest.mark.parametrize("apple_first", [False, True])
def test_cache_tracker_merges_platform_specific_model_versions(apple_first):
    tracker = CacheTrackerActor.__new__(CacheTrackerActor)
    tracker._model_name_to_version_info = {}

    linux_versions = {
        "whisper-tiny": [
            {
                "model_version": "whisper-tiny",
                "cache_status": True,
                "model_file_location": "/linux/whisper-tiny",
            }
        ]
    }
    apple_versions = {
        "whisper-tiny": [
            {
                "model_version": "whisper-tiny",
                "cache_status": False,
                "model_file_location": None,
            },
            {
                "model_version": "whisper-tiny-mlx",
                "cache_status": True,
                "model_file_location": "/apple/whisper-tiny-mlx",
            },
        ]
    }
    worker_versions = (
        [(apple_versions, "apple-worker"), (linux_versions, "linux-worker")]
        if apple_first
        else [(linux_versions, "linux-worker"), (apple_versions, "apple-worker")]
    )

    for versions, address in worker_versions:
        tracker.record_model_version(versions, address)

    merged = {
        version["model_version"]: version
        for version in tracker.get_model_versions("whisper-tiny")
    }
    assert set(merged) == {"whisper-tiny", "whisper-tiny-mlx"}
    assert merged["whisper-tiny"]["model_file_location"] == {
        "linux-worker": "/linux/whisper-tiny"
    }
    assert merged["whisper-tiny-mlx"]["model_file_location"] == {
        "apple-worker": "/apple/whisper-tiny-mlx"
    }


@pytest.mark.parametrize("new_worker_cached", [False, True])
def test_legacy_locations_survive_typed_unregister_and_refresh(new_worker_cached):
    from .test_cache_removal import cache_row

    tracker = CacheTrackerActor()
    old = cache_row("/old/shared")
    del old["model_type"]
    tracker.record_model_version({"shared": [old]}, "old-inventory")
    tracker.update_cache_status("old-status", "shared", "shared", "/old/status")
    rerank = {**cache_row("/new/shared"), "cache_status": new_worker_cached}
    tracker.record_model_version(
        {"shared": [rerank, cache_row("/image/shared", "image")]}, "new"
    )
    [unresolved] = tracker.list_cached_models("old-status")
    assert unresolved.get("model_type") is None
    tracker.unregister_model_version("shared", model_type="image")
    tracker.record_model_version({"shared": [rerank]}, "new")

    reports = {"old-inventory": "/old/shared", "old-status": "/old/status"}
    for worker, path in reports.items():
        [legacy] = tracker.list_cached_models(worker)
        assert legacy.get("model_type") is None
        assert legacy["model_file_location"] == path
    [typed] = tracker.get_model_versions("shared", "rerank")
    assert typed["model_file_location"] == (
        {"new": "/new/shared"} if new_worker_cached else None
    )
    assert tracker.get_model_version_count("shared", "image") == 0
    assert tracker.get_model_version_count("shared", "rerank") == 1
    with pytest.raises(ValueError, match="untyped or incomplete cache report"):
        tracker.get_deletion_targets("shared", ["new", "old-status"])


def test_scoped_unregister_retires_last_uncached_declaration():
    from .test_cache_removal import cache_row

    tracker = CacheTrackerActor()
    tracker.record_model_version(
        {"shared": [cache_row("/cached/shared", "image")]}, "cached"
    )
    tracker.record_model_version(
        {"shared": [{**cache_row("/uncached/shared", "image"), "cache_status": False}]},
        "uncached",
    )
    tracker.record_model_version({"shared": [cache_row("/rerank/shared")]}, "cached")
    tracker.unregister_worker_model_version("cached", "shared", "image")

    [image] = tracker.get_model_versions("shared", "image")
    assert not image["cache_status"]
    assert not image["model_file_location"]
    assert tracker.get_model_version_count("shared", "image") == 1
    tracker.rebind_worker("uncached", "replacement")
    tracker.unregister_worker_model_version("uncached", "shared", "image")
    assert tracker.get_model_version_count("shared", "image") == 1
    tracker.unregister_worker_model_version("replacement", "shared", "image")
    assert tracker.get_model_versions("shared", "image") == []
    assert tracker.get_model_version_count("shared", "image") == 0
    assert tracker.get_model_version_count("shared", "rerank") == 1


def test_flexible_refresh_keeps_a_reported_path():
    from .test_cache_removal import cache_row

    tracker = CacheTrackerActor()
    path = "/cache/shared"
    resolved = {**cache_row(path, "flexible", "demo"), "launcher": "demo.run"}
    registration = {**resolved, "model_file_location": None}
    tracker.record_model_version(
        {"demo": [registration], "shared": [cache_row(path)]}, "w"
    )
    tracker.record_model_version({"demo": [resolved]}, "w")
    tracker.record_model_version({"demo": [registration]}, "w")

    target = tracker.get_deletion_targets("shared", ["w"])["w"]
    assert tracker.get_other_cache_paths("w", target) == [path]


@pytest.mark.parametrize("launcher_first", [True, False])
def test_incomplete_flexible_report_is_worker_specific(launcher_first):
    from .test_cache_removal import cache_row

    tracker = CacheTrackerActor()
    incomplete = {**cache_row("", "flexible", "demo"), "model_file_location": None}
    registration = {**incomplete, "launcher": "demo.run"}
    reports = [("a", registration), ("b", incomplete)]
    if not launcher_first:
        reports.reverse()
    for address, report in reports:
        tracker.record_model_version(
            {"demo": [report], "shared": [cache_row("/cache/shared")]}, address
        )

    tracker.record_model_version({"demo": [registration]}, "b")
    tracker.rebind_worker("a", "replacement")
    targets = tracker.get_deletion_targets("shared", ["replacement", "b"])
    assert tracker.get_other_cache_paths("replacement", targets["replacement"]) == []
    with pytest.raises(ValueError, match="incomplete cache report"):
        tracker.get_other_cache_paths("b", targets["b"])
    tracker.rebind_worker("replacement", "b")
    with pytest.raises(ValueError, match="incomplete cache report"):
        tracker.get_other_cache_paths("b", targets["b"])


@pytest.mark.parametrize("cached", [True, False])
def test_projectors_share_a_target_but_keep_their_metadata(cached):
    tracker = CacheTrackerActor()
    rows = [
        {
            "model_type": "LLM",
            "model_version": "vision--7B--ggufv2--q4",
            "model_file_location": "/cache/vision",
            "cache_status": cached,
            "multimodal_projector": projector,
        }
        for projector in ("fp16.gguf", "fp32.gguf")
    ]
    for batch in (rows, rows[::-1]):
        tracker.record_model_version({"vision": batch}, "w")
    assert tracker.get_model_version_count("vision", "LLM") == 2
    assert {
        r["multimodal_projector"] for r in tracker.get_model_versions("vision")
    } == {
        "fp16.gguf",
        "fp32.gguf",
    }
    if cached:
        target = tracker.get_deletion_targets(rows[0]["model_version"], ["w"])["w"]
        assert tracker.get_other_cache_paths("w", target) == []
        tracker.remove_cache_location("w", target)
        assert tracker.list_cached_models("w") == []
