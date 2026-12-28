"""Encrypted, API-host-local OpenAI provider configuration."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from filelock import FileLock

from ..router.gateway import (
    GatewayModel,
    normalize_base_url,
    valid_alias,
    valid_api_key,
)
from .oauth2.advanced.crypto import aes_decrypt, aes_encrypt, derive_encryption_key

logger = logging.getLogger(__name__)


class ProviderConflict(ValueError):
    """An edit is stale or would reuse an existing model UID."""


class ProviderUnavailable(RuntimeError):
    """The configured store cannot be read safely."""


def _text(value: Any, size: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= size
        and value.isprintable()
        and value.strip() == value
    )


def valid_model_id(value: Any) -> bool:
    return _text(value, 512)


def connection(data: dict, current: Provider | None) -> tuple[str, str]:
    url = normalize_base_url(data.get("base_url"))
    if "api_key" in data:
        key = data["api_key"]
        if not valid_api_key(key):
            raise ValueError("Invalid provider API key")
        return url, key
    # An edit or discovery must never redirect a stored credential.
    if current is None or current.base_url != url:
        raise ValueError("Enter a new API key for this endpoint")
    return url, current.api_key


@dataclass(frozen=True)
class Binding:
    model: str
    alias: str
    enabled: bool


@dataclass(frozen=True)
class Provider:
    id: str
    revision: str
    name: str
    base_url: str
    api_key: str = field(repr=False)
    models: tuple[Binding, ...]

    @classmethod
    def parse(cls, data: dict, current: Provider | None = None) -> Provider:
        if data.keys() - {"name", "base_url", "api_key", "models", "revision"}:
            raise ValueError("Unexpected provider field")
        if not _text(data.get("name"), 80):
            raise ValueError("Invalid provider name")
        url, key = connection(data, current)
        rows = data.get("models")
        if not isinstance(rows, list) or len(rows) > 1000:
            raise ValueError("Expected a list of up to 1000 models")
        bindings = []
        for row in rows:
            if (
                not isinstance(row, dict)
                or row.keys() != {"model", "alias", "enabled"}
                or not valid_model_id(row["model"])
                or not valid_alias(row["alias"])
                or not isinstance(row["enabled"], bool)
            ):
                raise ValueError("Invalid model, alias or enabled flag")
            bindings.append(Binding(**row))
        return cls(
            current.id if current else uuid.uuid4().hex,
            uuid.uuid4().hex,
            data["name"],
            url,
            key,
            tuple(bindings),
        )

    def public(self) -> dict:
        return {
            "id": self.id,
            "revision": self.revision,
            "name": self.name,
            "base_url": self.base_url,
            "models": [asdict(row) for row in self.models],
        }


class ProviderStore:
    def __init__(self, path: Path, secret: str, reserved: set[str]):
        self.path = path
        self._key = derive_encryption_key("xinference-gateway-v1:" + secret)
        self._reserved = reserved
        self._lock = threading.RLock()
        self._version: tuple[int, int, int] | None = None
        self._invalid = False
        self._providers: dict[str, Provider] = {}
        self._models: dict[str, GatewayModel] = {}

    @staticmethod
    def _index(providers: dict[str, Provider]) -> dict[str, GatewayModel]:
        seen: set[str] = set()
        models = {}
        for provider in providers.values():
            for binding in provider.models:
                uid = "external:" + binding.alias
                if uid in seen:
                    raise ProviderConflict(f"Model alias already in use: {uid}")
                seen.add(uid)
                if binding.enabled:
                    models[uid] = GatewayModel(
                        provider.base_url + "/chat/completions",
                        binding.model,
                        provider.api_key,
                        provider_name=provider.name,
                    )
        return models

    def _refresh(self) -> None:
        # Another API process (including an old generation during a rolling
        # restart) may have atomically replaced the file.
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self._version = None
            self._invalid = False
            self._providers = {}
            self._models = {}
            return
        version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if version == self._version:
            if self._invalid:
                raise ProviderUnavailable("Invalid provider configuration")
            return
        raw = aes_decrypt(self.path.read_bytes(), self._key)
        # Cache a failed decrypt or parse until this file is replaced. Never
        # fall back to the previous version's credentials on a failed refresh.
        self._version = version
        self._invalid = True
        self._providers = {}
        self._models = {}
        if raw is None:
            # aes_decrypt already logged the failure.
            raise ProviderUnavailable("Cannot decrypt the provider configuration")
        try:
            items = json.loads(raw)
            if not isinstance(items, list):
                raise ValueError
            providers = {}
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError
                uid, revision = item.pop("id"), item.pop("revision")
                if not _text(uid, 32) or not _text(revision, 32) or uid in providers:
                    raise ValueError
                providers[uid] = replace(
                    Provider.parse(item), id=uid, revision=revision
                )
            self._models = self._index(providers)
        except (KeyError, TypeError, ValueError, RecursionError):
            logger.warning("Invalid provider configuration")
            raise ProviderUnavailable("Invalid provider configuration") from None
        self._providers = providers
        self._invalid = False

    def models(self) -> dict[str, GatewayModel]:
        with self._lock:
            self._refresh()
            return self._models

    def providers(self) -> list[dict]:
        with self._lock:
            self._refresh()
            return [provider.public() for provider in self._providers.values()]

    def get(self, provider_id: str, revision: str) -> Provider:
        with self._lock:
            self._refresh()
            current = self._providers.get(provider_id)
            if current is None or current.revision != revision:
                raise ProviderConflict(
                    "Provider changed or was removed. Refresh and try again."
                )
            return current

    def write(self, provider: Provider | None, previous: Provider | None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock", timeout=5), self._lock:
            self._refresh()
            if previous is not None:
                self.get(previous.id, previous.revision)
            updated = self._providers.copy()
            if provider is not None:
                # A startup file may have claimed an alias since the last save.
                # Allow keeping or disabling that binding, never re-enabling it.
                old = {row.alias: row for row in previous.models} if previous else {}
                for row in provider.models:
                    uid = "external:" + row.alias
                    if uid not in self._reserved:
                        continue
                    prior = old.get(row.alias)
                    if (
                        not prior
                        or prior.model != row.model
                        or (row.enabled and not prior.enabled)
                    ):
                        raise ProviderConflict(f"Model alias already in use: {uid}")
                updated[provider.id] = provider
            elif previous is not None:
                del updated[previous.id]
            self._index(updated)
            raw = json.dumps([asdict(item) for item in updated.values()])
            encrypted = aes_encrypt(raw, self._key)
            temp = tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False)
            try:
                with temp:
                    temp.write(encrypted)
                    temp.flush()
                    os.fsync(temp.fileno())
                os.replace(temp.name, self.path)
            finally:
                Path(temp.name).unlink(missing_ok=True)
            self._version = None
