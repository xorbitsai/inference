"""API-host-local routed chat models. Credentials stay in the provider store."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..router.gateway import valid_alias
from .provider_store import valid_model_id

logger = logging.getLogger(__name__)


class RoutedModelUnavailable(RuntimeError):
    """A route exists but cannot be safely interpreted."""


@dataclass(frozen=True)
class RoutedModel:
    id: str
    strategy: str
    targets: tuple[str, ...]
    revision: str
    allow_external: bool = False
    fallback_on_overload: bool = False
    enabled: bool = True

    @classmethod
    def parse(cls, data: dict) -> RoutedModel:
        """Use one ordered representation without changing local_first on disk or over HTTP."""
        fields = data.copy()
        strategy = fields.get("strategy")
        targets: tuple[str, ...]
        if strategy == "local_first":
            primary = fields.pop("primary", None)
            fallback = fields.pop("fallback", None)
            if not valid_model_id(primary) or primary.startswith("external:"):
                raise ValueError("Expected a local primary model UID")
            if not isinstance(fallback, str) or not fallback.startswith("external:"):
                raise ValueError("Expected an external fallback alias")
            targets = (primary, fallback)
        elif strategy == "fallback":
            rows = fields.pop("targets", None)
            if not isinstance(rows, list) or not 2 <= len(rows) <= 8:
                raise ValueError("Expected 2 to 8 ordered chat targets")
            if any(
                not isinstance(row, dict) or row.keys() != {"model"} for row in rows
            ):
                raise ValueError("Each target must contain only a model UID")
            targets = tuple(row["model"] for row in rows)
        else:
            raise ValueError("Expected local_first or fallback strategy")
        return cls(targets=targets, **fields)

    def __post_init__(self) -> None:
        if not valid_alias(self.id) or not valid_alias(self.revision):
            raise ValueError("Invalid routed model ID or revision")
        if not all(
            isinstance(flag, bool)
            for flag in (self.allow_external, self.fallback_on_overload, self.enabled)
        ):
            raise ValueError("Expected boolean flags")
        for uid in self.targets:
            if not valid_model_id(uid) or uid.startswith("routed:"):
                raise ValueError("Expected a local model UID or external alias")
            if uid.startswith("external:"):
                if not valid_alias(uid.removeprefix("external:")):
                    raise ValueError("Invalid external alias")
                if not self.allow_external:
                    raise ValueError("External fallback requires allow_external=true")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("Duplicate fallback target")

    def config(self) -> dict[str, Any]:
        data = asdict(self)
        if self.strategy == "local_first":
            data["primary"], data["fallback"] = data.pop("targets")
        else:
            data["targets"] = [{"model": uid} for uid in self.targets]
        return data

    def candidates(self, *, local_only: bool) -> tuple[str, ...]:
        if local_only:
            return tuple(uid for uid in self.targets if not uid.startswith("external:"))
        return self.targets

    @property
    def uid(self) -> str:
        return "routed:" + self.id

    def info(self) -> dict[str, Any]:
        return {
            "model_name": self.uid,
            "model_type": "LLM",
            "model_ability": ["chat"],
            "model_kind": "virtual",
            "virtual_model_type": "routed",
            "strategy": self.strategy,
        }


class RoutedModelStore:
    """One atomic file per UID. Writers hold the same UID claim as launches."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[tuple[int, ...] | None, RoutedModel | None]] = {}

    def _path(self, uid: str) -> Path:
        # Preserve case-sensitive UIDs on case-insensitive filesystems.
        return self.directory / (hashlib.sha256(uid.encode()).hexdigest() + ".json")

    def _read(self, path: Path) -> RoutedModel | None:
        # Never serve an older, valid version after a bad edit. Keep a failed
        # version so listing and direct lookups share a single warning.
        with self._lock:
            version = None
            cached = self._cache.get(path)
            try:
                stat = path.stat()
                version = (
                    stat.st_ino,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    stat.st_size,
                )
                if cached is not None and cached[0] == version:
                    if cached[1] is None:
                        raise RoutedModelUnavailable
                    return cached[1]
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Invalid route")
                model = RoutedModel.parse(data)
                if self._path(model.uid) != path:
                    raise ValueError("Routed model ID mismatch")
            except FileNotFoundError:
                self._cache.pop(path, None)
                return None
            except (OSError, TypeError, ValueError, RecursionError):
                if cached is None or cached[0] != version:
                    logger.warning(
                        "Cannot read routed model configuration %s", path.name
                    )
                self._cache[path] = (version, None)
                raise RoutedModelUnavailable from None
            self._cache[path] = (version, model)
            return model

    def get(self, uid: str) -> RoutedModel | None:
        return self._read(self._path(uid))

    def models(self) -> list[RoutedModel]:
        models = []
        for path in self.directory.glob("*.json"):
            try:
                model = self._read(path)
            except RoutedModelUnavailable:
                continue
            if model is not None:
                models.append(model)
        return sorted(models, key=lambda route: route.id)

    def write(self, model: RoutedModel) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.NamedTemporaryFile(dir=self.directory, delete=False)
        try:
            with temp:
                temp.write(json.dumps(model.config()).encode())
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, self._path(model.uid))
        finally:
            Path(temp.name).unlink(missing_ok=True)

    def delete(self, uid: str) -> None:
        path = self._path(uid)
        path.unlink()
        with self._lock:
            self._cache.pop(path, None)
