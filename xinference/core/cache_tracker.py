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
from typing import Any, Dict, Iterator, List, Optional, Tuple

import xoscar as xo

CacheDeletionTarget = Tuple[str, str, str, str]  # name, type, version, path


def cache_model_type(row: Dict) -> Optional[str]:
    kind = row.get("model_type")
    return kind.lower() if kind else None


def is_artifact_free_flexible(row: Dict, path: Optional[str]) -> bool:
    return path is None and cache_model_type(row) == "flexible" and "launcher" in row


class CacheTrackerActor(xo.Actor):
    def __init__(self):
        super().__init__()
        self._model_name_to_version_info: Dict[str, List[Dict]] = {}  # type: ignore

    @classmethod
    def default_uid(cls) -> str:
        return "cache_tracker"

    @staticmethod
    def _update_file_location(data: Dict, origin_version_info: Dict):
        if origin_version_info["model_file_location"] is None:
            origin_version_info["model_file_location"] = data
        else:
            assert isinstance(origin_version_info["model_file_location"], dict)
            origin_version_info["model_file_location"].update(data)

    def record_model_version(self, version_info: Dict[str, List[Dict]], address: str):
        for model_name, model_versions in version_info.items():
            existing = self._model_name_to_version_info.setdefault(model_name, [])
            by_identity: Dict[Tuple[Optional[str], str, Optional[str]], List[Dict]] = {}
            for existing_row in existing:
                identity = (
                    cache_model_type(existing_row),
                    existing_row["model_version"],
                    existing_row.get("multimodal_projector"),
                )
                by_identity.setdefault(identity, []).append(existing_row)
            reported = set()
            for version in model_versions:
                identity = (
                    cache_model_type(version),
                    version["model_version"],
                    version.get("multimodal_projector"),
                )
                rows = by_identity.setdefault(identity, [])
                cached = version["cache_status"]
                path = version["model_file_location"]
                if rows and not cached:
                    rows[0].setdefault("_reporting_workers", set()).add(address)
                    continue
                local = [r for r in rows if address in (r["model_file_location"] or {})]
                artifact_free = is_artifact_free_flexible(version, path)
                if cached and artifact_free and local:
                    # A URI-less registration cannot retire an existing cache report.
                    continue
                row = next(
                    (r for r in local if r["model_file_location"][address] == path),
                    None,
                )
                if row is None and len(local) == 1 and identity not in reported:
                    # One new report can update a previously unique worker location.
                    row = local[0]
                if row is None:
                    row = next(
                        (
                            r
                            for r in rows
                            if address not in (r["model_file_location"] or {})
                        ),
                        None,
                    )
                if row is None:
                    row = {**self._public_row(version), "model_file_location": None}
                    existing.append(row)
                    rows.append(row)
                row.setdefault("_reporting_workers", set()).add(address)
                if cached:
                    self._update_file_location({address: path}, row)
                    if artifact_free:
                        row.setdefault("_artifact_free_workers", set()).add(address)
                    elif "_artifact_free_workers" in row:
                        row["_artifact_free_workers"].discard(address)
                    row["cache_status"] = True
                    reported.add(identity)

    def update_cache_status(
        self,
        address: str,
        model_name: str,
        model_version: Optional[str],
        model_path: str,
    ):
        # The older publication RPC carries no type. Keep its worker location
        # unresolved, even if only one typed row is currently known.
        versions = (
            {model_version}
            if model_version is not None
            else {row["model_version"] for row in self.get_model_versions(model_name)}
            or {model_name}
        )
        self.record_model_version(
            {
                model_name: [
                    {
                        "model_version": version,
                        "model_type": None,
                        "cache_status": True,
                        "model_file_location": model_path,
                    }
                    for version in sorted(versions)
                ]
            },
            address,
        )

    def rebind_worker(self, previous: str, current: str) -> None:
        """Move cache locations with their owner; paths and files stay in place."""
        for versions in self._model_name_to_version_info.values():
            for version in versions:
                paths = version.get("model_file_location")
                if paths is not None and previous in paths:
                    path = paths.pop(previous)
                    artifact_free = version.get("_artifact_free_workers", set())
                    if previous in artifact_free:
                        artifact_free.remove(previous)
                        if current not in paths:
                            paths[current] = path
                            artifact_free.add(current)
                    else:
                        paths[current] = path
                        artifact_free.discard(current)
                reporters = version.get("_reporting_workers", set())
                if previous in reporters:
                    reporters.remove(previous)
                    reporters.add(current)

    def unregister_model_version(
        self, model_name: str, model_type: Optional[str] = None
    ):
        if model_type is None:
            self._model_name_to_version_info.pop(model_name, None)
        else:
            self._model_name_to_version_info[model_name] = [
                row
                for row in self._model_name_to_version_info.get(model_name, [])
                if cache_model_type(row) != model_type.lower()
            ]

    def unregister_worker_model_version(
        self, worker: str, model_name: str, model_type: str
    ) -> None:
        remaining = []
        for row in self._model_name_to_version_info.get(model_name, []):
            if cache_model_type(row) == model_type.lower():
                paths = row.get("model_file_location") or {}
                reporters = row.get("_reporting_workers", set())
                if worker in paths or worker in reporters:
                    if worker in paths:
                        self._clear_worker_location(row, worker)
                    reporters.discard(worker)
                    if not reporters and not paths:
                        continue
            remaining.append(row)
        if remaining:
            self._model_name_to_version_info[model_name] = remaining
        else:
            self._model_name_to_version_info.pop(model_name, None)

    @staticmethod
    def _public_row(row: Dict) -> Dict:
        return {
            key: value
            for key, value in row.items()
            if key not in ("_reporting_workers", "_artifact_free_workers")
        }

    def get_model_versions(
        self, model_name: str, model_type: Optional[str] = None
    ) -> List[Dict]:
        rows = self._model_name_to_version_info.get(model_name, [])
        return [
            self._public_row(row)
            for row in rows
            if model_type is None or cache_model_type(row) == model_type.lower()
        ]

    def get_model_version_count(
        self, model_name: str, model_type: Optional[str] = None
    ) -> int:
        return sum(
            model_type is None or cache_model_type(row) == model_type.lower()
            for row in self._model_name_to_version_info.get(model_name, [])
        )

    def _cached_rows(
        self, worker_ip: str, model_name: Optional[str] = None
    ) -> Iterator[Tuple[str, Dict, str]]:
        for name, versions in self._model_name_to_version_info.items():
            if model_name and model_name != name:
                continue
            for row in versions:
                paths = row.get("model_file_location") or {}
                if (
                    row.get("cache_status")
                    and worker_ip in paths
                    and worker_ip not in row.get("_artifact_free_workers", ())
                ):
                    yield name, row, paths[worker_ip]

    def list_cached_models(
        self, worker_ip: str, model_name: Optional[str] = None
    ) -> List[Dict[Any, Any]]:
        return [
            {**self._public_row(row), "model_name": name, "model_file_location": path}
            for name, row, path in self._cached_rows(worker_ip, model_name)
        ]

    def get_deletion_targets(
        self, model_version: str, workers: List[str]
    ) -> Dict[str, CacheDeletionTarget]:
        targets: Dict[str, CacheDeletionTarget] = {}
        owner: Optional[Tuple[str, str, str]] = None
        for worker in workers:
            for name, row, path in self._cached_rows(worker):
                if row["model_version"] != model_version:
                    continue
                kind = cache_model_type(row)
                if not kind or not path:
                    raise ValueError(
                        f"Cannot verify cache ownership for {model_version!r} on "
                        f"{worker}: an untyped or incomplete cache report exists."
                    )
                target = (name, kind, model_version, path)
                if targets.get(worker) == target:
                    continue  # Projector variants can share one removal target.
                if worker in targets or (owner is not None and target[:3] != owner):
                    raise ValueError(
                        f"Cache version {model_version!r} has multiple owners on "
                        "the selected workers."
                    )
                targets[worker] = target
                owner = target[:3]
        return targets

    def get_other_cache_paths(
        self, worker: str, target: CacheDeletionTarget
    ) -> List[str]:
        locations = [
            (name, cache_model_type(row), row["model_version"], path)
            for name, row, path in self._cached_rows(worker)
        ]
        if {location for location in locations if location[2] == target[2]} != {target}:
            raise ValueError(f"Cache ownership for {target[2]!r} changed on {worker}.")
        if any(not path for _, _, _, path in locations):
            raise ValueError(
                f"Cannot verify cache ownership on {worker}: "
                "an incomplete cache report exists."
            )
        return [location[3] for location in locations if location != target]

    @staticmethod
    def _clear_worker_location(row: Dict, worker: str) -> None:
        paths = row["model_file_location"]
        del paths[worker]
        if "_artifact_free_workers" in row:
            row["_artifact_free_workers"].discard(worker)
        row["cache_status"] = bool(paths)

    def remove_cache_location(self, worker: str, target: CacheDeletionTarget) -> None:
        for name, row, path in self._cached_rows(worker, target[0]):
            if (name, cache_model_type(row), row["model_version"], path) == target:
                self._clear_worker_location(row, worker)

    # Older peers still call these methods with a version ID alone.
    def list_deletable_models(self, model_version: str, worker_ip: str) -> str:
        selected = ""
        for _, row, path in self._cached_rows(worker_ip):
            if row["model_version"] == model_version:
                selected = path
        return selected

    def confirm_and_remove_model(self, model_version: str, worker_ip: str):
        rm_path = self.list_deletable_models(model_version, worker_ip)
        for _, row, path in self._cached_rows(worker_ip):
            if path == rm_path:
                self._clear_worker_location(row, worker_ip)
