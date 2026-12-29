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
import logging
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .auth_store import AuthStore

logger = logging.getLogger(__name__)


@dataclass
class ModelPermission:
    permission_type: str
    permission_value: Optional[str] = None


def parse_expires_at(value: Any) -> datetime:
    """Parse an API key expiry into the naive UTC time ``utcnow()`` compares with.

    Storage providers may hand back a ``datetime``/``date`` instead of the
    ISO string the API accepts. Anything else is a ``ValueError`` so callers
    can fail closed instead of treating the key as never expiring.
    """
    if isinstance(value, datetime):
        expires_at = value
    elif isinstance(value, date):
        expires_at = datetime(value.year, value.month, value.day)
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        expires_at = datetime.fromisoformat(text)
    else:
        raise ValueError(f"Unsupported expires_at value: {value!r}")
    if expires_at.tzinfo is not None:
        expires_at = expires_at.astimezone(timezone.utc).replace(tzinfo=None)
    return expires_at


@dataclass
class ApiKeyCacheEntry:
    key_id: int
    user_id: int
    key_hash: str
    key_prefix: str
    name: Optional[str]
    enabled: bool
    user_enabled: bool
    expires_at: Optional[datetime]
    model_permissions: List[ModelPermission] = field(default_factory=list)

    def is_valid(self) -> bool:
        if not self.enabled or not self.user_enabled:
            return False
        if self.expires_at and datetime.utcnow() > self.expires_at:
            return False
        return True

    def has_model_access(
        self, model_uid: str, model_type: Optional[str] = None
    ) -> bool:
        if not self.model_permissions:
            return False
        for mp in self.model_permissions:
            if mp.permission_type == "all":
                return True
            if mp.permission_type == "model_id" and mp.permission_value == model_uid:
                return True
            if (
                mp.permission_type == "model_type"
                and model_type
                and mp.permission_value == model_type
            ):
                return True
        return False


class ApiKeyCache:
    def __init__(self, db: AuthStore, *, enabled: bool = True):
        self._db = db
        self._cache_enabled: bool = enabled and getattr(
            db, "api_key_cache_enabled", True
        )
        self._cache: Dict[str, ApiKeyCacheEntry] = {}
        self._lock = threading.RLock()
        self._load_all()

    def _load_all(self):
        if not self._cache_enabled:
            return
        keys = self._db.get_all_api_keys_with_users()
        with self._lock:
            self._cache.clear()
            for k in keys:
                entry = self._build_entry(k)
                self._cache[entry.key_hash] = entry
        logger.info("Loaded %d API keys into cache", len(self._cache))

    def _build_entry(self, k: dict) -> ApiKeyCacheEntry:
        expires_at = None
        if k.get("expires_at") is not None:
            try:
                expires_at = parse_expires_at(k["expires_at"])
            except (ValueError, TypeError):
                # Fail closed: an expiry we cannot parse (a typo at creation
                # time, a legacy row) must not become "never expires".
                logger.warning(
                    "API key %s has an unparseable expires_at %r; "
                    "treating it as expired",
                    k.get("id"),
                    k["expires_at"],
                )
                expires_at = datetime.min
        model_perms = [
            ModelPermission(
                permission_type=mp["permission_type"],
                permission_value=mp.get("permission_value"),
            )
            for mp in k.get("model_permissions", [])
        ]
        return ApiKeyCacheEntry(
            key_id=k["id"],
            user_id=k["user_id"],
            key_hash=k["key_hash"],
            key_prefix=k["key_prefix"],
            name=k.get("name"),
            enabled=bool(k.get("enabled", 1)),
            user_enabled=bool(k.get("user_enabled", 1)),
            expires_at=expires_at,
            model_permissions=model_perms,
        )

    def get(self, key_hash: str) -> Optional[ApiKeyCacheEntry]:
        if not self._cache_enabled:
            return self.get_with_user(key_hash)[0]
        with self._lock:
            return self._cache.get(key_hash)

    def get_with_user(
        self, key_hash: str
    ) -> Tuple[Optional[ApiKeyCacheEntry], Optional[dict]]:
        if not self._cache_enabled:
            key = self._db.get_api_key_by_hash(key_hash)
            if key is None:
                return None, None
            user = self._db.get_user_by_id(key["user_id"])
            if user is None:
                return None, None
            return self._build_entry({**key, "user_enabled": user["enabled"]}), user
        entry = self.get(key_hash)
        user = self._db.get_user_by_id(entry.user_id) if entry else None
        return entry, user

    def add(self, key_data: dict):
        if not self._cache_enabled:
            return
        entry = self._build_entry(key_data)
        with self._lock:
            self._cache[entry.key_hash] = entry

    def remove(self, key_hash: str):
        with self._lock:
            self._cache.pop(key_hash, None)

    def invalidate_user_keys(self, user_id: int, enabled: bool):
        with self._lock:
            for entry in self._cache.values():
                if entry.user_id == user_id:
                    entry.user_enabled = enabled

    def update_key(self, key_hash: str, **kwargs):
        with self._lock:
            entry = self._cache.get(key_hash)
            if entry:
                if "enabled" in kwargs:
                    entry.enabled = bool(kwargs["enabled"])
                if "model_permissions" in kwargs:
                    entry.model_permissions = kwargs["model_permissions"]

    def reload(self):
        self._load_all()
