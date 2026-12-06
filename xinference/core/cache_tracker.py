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
from logging import getLogger
from typing import Any, Dict, List, Optional

import xoscar as xo

logger = getLogger(__name__)


class CacheTrackerActor(xo.Actor):
    def __init__(self):
        super().__init__()
        self._model_name_to_version_info: Dict[str, List[Dict]] = {}  # type: ignore

    @classmethod
    def default_uid(cls) -> str:
        return "cache_tracker"

    @staticmethod
    def _map_address_to_file_location(
        model_version: Dict[str, List[Dict]], address: str
    ):
        for model_name, model_versions in model_version.items():
            for info_dict in model_versions:
                info_dict["model_file_location"] = (
                    {address: info_dict["model_file_location"]}
                    if info_dict["cache_status"]
                    else None
                )

    @staticmethod
    def _update_file_location(data: Dict, origin_version_info: Dict):
        if origin_version_info["model_file_location"] is None:
            origin_version_info["model_file_location"] = data
        else:
            assert isinstance(origin_version_info["model_file_location"], dict)
            origin_version_info["model_file_location"].update(data)

    def record_model_version(self, version_info: Dict[str, List[Dict]], address: str):
        self._map_address_to_file_location(version_info, address)
        for model_name, model_versions in version_info.items():
            if model_name not in self._model_name_to_version_info:
                self._model_name_to_version_info[model_name] = model_versions
            else:
                existing = self._model_name_to_version_info[model_name]

                # An untyped worker can match a version with one known type.
                types: Dict[str, set] = {}
                for row in existing + model_versions:
                    kind = row.get("model_type")
                    if kind is not None:
                        types.setdefault(row["model_version"], set()).add(kind)

                def identity(row: Dict) -> tuple:
                    version = row["model_version"]
                    kind = row.get("model_type")
                    known = types.get(version)
                    if kind is None and known and len(known) == 1:
                        kind = next(iter(known))
                    return version, kind

                existing_by_version = {identity(row): row for row in existing}
                for version in model_versions:
                    key = identity(version)
                    origin_version = existing_by_version.get(key)
                    if origin_version is None:
                        existing.append(version)
                        existing_by_version[key] = version
                        continue
                    if version.get("model_type") is not None:
                        origin_version["model_type"] = version["model_type"]
                    if (
                        version["cache_status"]
                        and version["model_file_location"] is not None
                    ):
                        origin_version["cache_status"] = True
                        self._update_file_location(
                            version["model_file_location"], origin_version
                        )

    def update_cache_status(
        self,
        address: str,
        model_name: str,
        model_version: Optional[str],
        model_path: str,
    ) -> Optional[bool]:
        if model_name not in self._model_name_to_version_info:
            logger.warning(f"Not record version info for {model_name} for now.")
        else:
            matches = [
                row
                for row in self._model_name_to_version_info[model_name]
                if model_version is None or row["model_version"] == model_version
            ]
            if len({row.get("model_type") for row in matches}) > 1:
                # The worker can publish a typed version row to resolve this update.
                return False
            for row in matches:
                self._update_file_location({address: model_path}, row)
                row["cache_status"] = True
        return None

    def rebind_worker(self, previous: str, current: str) -> None:
        """Move cache locations with their owner; paths and files stay in place."""
        for versions in self._model_name_to_version_info.values():
            for version in versions:
                paths = version.get("model_file_location")
                if paths is not None and previous in paths:
                    paths[current] = paths.pop(previous)

    def unregister_model_version(self, model_name: str):
        self._model_name_to_version_info.pop(model_name, None)

    def get_model_versions(self, model_name: str) -> List[Dict]:
        if model_name not in self._model_name_to_version_info:
            logger.warning(f"Not record version info for model_name: {model_name}")
            return []
        else:
            return self._model_name_to_version_info[model_name]

    def get_model_version_count(self, model_name: str) -> int:
        return len(self.get_model_versions(model_name))

    def list_cached_models(
        self, worker_ip: str, model_name: Optional[str] = None
    ) -> List[Dict[Any, Any]]:
        cached_models = []
        for name, versions in self._model_name_to_version_info.items():
            # only return assigned cached model if model_name is not none
            # else return all cached model
            if model_name and model_name != name:
                continue
            for version_info in versions:
                cache_status = version_info.get("cache_status", False)
                # search cached model
                if cache_status:
                    res = version_info.copy()
                    res["model_name"] = name
                    paths = res.get("model_file_location", {})
                    # only return assigned worker's device path
                    if worker_ip in paths.keys():
                        res["model_file_location"] = paths[worker_ip]
                        cached_models.append(res)
        return cached_models

    def get_deletion_paths(
        self, model_version: str, workers: List[str]
    ) -> Dict[str, str]:
        selected = set(workers)
        paths: Dict[str, str] = {}
        types: Dict[str, set] = {}
        for versions in self._model_name_to_version_info.values():
            for row in versions:
                if row.get("model_version") != model_version or not row.get(
                    "cache_status"
                ):
                    continue
                locations = row.get("model_file_location") or {}
                for address in selected.intersection(locations):
                    path = locations[address]
                    if not path:
                        continue
                    if paths.setdefault(address, path) != path:
                        raise ValueError(
                            f"Version {model_version!r} has multiple cache paths "
                            f"on worker {address!r}"
                        )
                    if row.get("model_type") is not None:
                        types.setdefault(address, set()).add(row["model_type"])
        if types and not set.intersection(*types.values()):
            raise ValueError(
                f"Version {model_version!r} names different types across workers"
            )
        return paths

    def list_deletable_models(self, model_version: str, worker_ip: str) -> str:
        return self.get_deletion_paths(model_version, [worker_ip]).get(worker_ip, "")

    def confirm_and_remove_model(self, model_version: str, worker_ip: str):
        # find remove path
        rm_path = self.list_deletable_models(model_version, worker_ip)
        # search _model_name_to_version_info if exist this path, and delete
        for model, model_versions in self._model_name_to_version_info.items():
            for version_info in model_versions:
                # check if exist
                if version_info.get("cache_status", False):
                    paths = version_info.get("model_file_location", {})
                    # only delete assigned worker's device path
                    if worker_ip in paths.keys() and rm_path == paths[worker_ip]:
                        del paths[worker_ip]
                        # if path is empty, update cache status
                        if not paths:
                            version_info["cache_status"] = False
