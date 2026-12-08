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
import inspect
import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol

from .autostart import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_PRIORITY,
    DEFAULT_RETRY_INTERVAL_SECONDS,
    assistant_autostart_owner,
)

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS launch_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    model_uid TEXT NOT NULL DEFAULT '',
    data TEXT NOT NULL,
    ui_data TEXT NOT NULL DEFAULT '{}',
    autostart_enabled INTEGER NOT NULL DEFAULT 0,
    autostart_priority INTEGER NOT NULL DEFAULT 100,
    autostart_max_retries INTEGER NOT NULL DEFAULT 3,
    autostart_retry_interval_seconds INTEGER NOT NULL DEFAULT 30,
    autostart_setup_id TEXT,
    created_by TEXT DEFAULT '',
    updated_by TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_launch_history_model
    ON launch_history(model_name, model_uid, created_by);

CREATE TABLE IF NOT EXISTS launch_runtime (
    model_name TEXT NOT NULL,
    model_uid TEXT NOT NULL,
    python_executable TEXT NOT NULL,
    PRIMARY KEY (model_name, model_uid)
);
"""

LAUNCH_HISTORY_COLUMNS = {
    "ui_data": "TEXT NOT NULL DEFAULT '{}'",
    "autostart_enabled": "INTEGER NOT NULL DEFAULT 0",
    "autostart_priority": f"INTEGER NOT NULL DEFAULT {DEFAULT_PRIORITY}",
    "autostart_max_retries": f"INTEGER NOT NULL DEFAULT {DEFAULT_MAX_RETRIES}",
    "autostart_retry_interval_seconds": (
        f"INTEGER NOT NULL DEFAULT {DEFAULT_RETRY_INTERVAL_SECONDS}"
    ),
    "autostart_setup_id": "TEXT",
}

# Fields that are safe to expose to other users when sharing launch history.
# Anything not listed here (env vars, arbitrary custom kwargs, filesystem
# paths, infra hints) is stripped from another user's entries on read so that
# secrets such as tokens injected via `envs` or custom parameters never leak
# across users. The owner receives the full client payload; runtime state
# belongs to the server and is never part of a public history response.
UI_METADATA_KEYS = frozenset({"n_gpu"})

SHAREABLE_KEYS = frozenset(
    {
        "model_uid",
        "model_name",
        "model_type",
        "model_engine",
        "model_format",
        "model_size_in_billions",
        "quantization",
        "n_worker",
        "n_gpu",
        "n_gpu_layers",
        "replica",
        "request_limits",
        "gpu_idx",
        "download_hub",
        "reasoning_content",
        "gguf_quantization",
        "lightning_version",
        "cpu_offload",
        "enable_thinking",
        "multimodal_projector",
        "enable_virtual_env",
        "virtual_env_packages",
    }
)


class LaunchHistoryStorage(Protocol):
    """Synchronous history and autostart storage shared by API and supervisor.

    Match LaunchHistoryStore's row dictionaries, owner filtering, redaction and
    UI metadata rules. Writes and the unique enabled autostart model UID must
    remain atomic across processes. username=None is a trusted, unredacted read;
    an empty username is the anonymous owner. upsert must preserve autostart
    policy and preserve UI metadata when ui_data is omitted. Removing autostart
    must retain the history row; deletion must affect only the supplied owner.
    """

    def list(
        self,
        model_name: Optional[str] = None,
        username: Optional[str] = None,
        owner_only: bool = False,
    ) -> List[Dict[str, Any]]: ...

    def list_autostart(
        self, username: Optional[str] = None
    ) -> List[Dict[str, Any]]: ...

    def upsert(
        self,
        model_name: str,
        model_uid: str,
        data: Dict[str, Any],
        username: str = "",
        ui_data: Optional[Dict[str, Any]] = None,
    ) -> None: ...

    def upsert_autostart(self, entry: Dict[str, Any], username: str = "") -> None: ...

    def update_autostart_launch_config(
        self, model_uid: str, config: Dict[str, Any]
    ) -> None: ...

    def remove_autostart(self, model_uid: str) -> bool: ...

    def delete(self, model_name: str, model_uid: str, username: str = "") -> bool: ...


def create_launch_history_store(
    db_path: str,
    *,
    service: Literal["api", "supervisor"],
    auth_store: Any = None,
) -> LaunchHistoryStorage:
    from ..extensions import LaunchHistoryStoreContext, resolve_launch_history_store

    store = resolve_launch_history_store(
        LaunchHistoryStoreContext(db_path, service, auth_store)
    )
    if store is None:
        return LaunchHistoryStore(db_path)
    for name in (
        "list",
        "list_autostart",
        "upsert",
        "upsert_autostart",
        "update_autostart_launch_config",
        "remove_autostart",
        "delete",
    ):
        method = getattr(store, name, None)
        if (
            not callable(method)
            or getattr(method, "__func__", method)
            is getattr(LaunchHistoryStorage, name)
            or inspect.iscoroutinefunction(method)
            or inspect.iscoroutinefunction(getattr(method, "__call__", None))
            or inspect.isasyncgenfunction(method)
            or inspect.isasyncgenfunction(getattr(method, "__call__", None))
        ):
            raise TypeError(f"Launch history store must implement synchronous {name}")
    return store


class AssistantAutostartConflict(ValueError):
    """The assistant cannot claim a model UID owned by another launch."""


class LaunchHistoryStore:
    """SQLite-backed store for model launch configuration history.

    The store is independent of the auth database so it works in any deployment
    mode. ``created_by`` / ``updated_by`` are populated from the authenticated
    username when authentication is enabled, and left empty otherwise.
    """

    def __init__(self, db_path: str):
        self._db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._get_conn() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_db(conn)

    @staticmethod
    def _migrate_db(conn):
        existing_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(launch_history)")
        }
        for column, definition in LAUNCH_HISTORY_COLUMNS.items():
            if column not in existing_columns:
                conn.execute(
                    f"ALTER TABLE launch_history ADD COLUMN {column} {definition}"
                )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_launch_history_autostart_model_uid "
            "ON launch_history(model_uid) WHERE autostart_enabled = 1"
        )

    @contextmanager
    def _get_conn(self):
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list(
        self,
        model_name: Optional[str] = None,
        username: Optional[str] = None,
        owner_only: bool = False,
    ) -> List[Dict[str, Any]]:
        filters = []
        params: List[Any] = []
        if model_name:
            filters.append("model_name = ?")
            params.append(model_name)
        if owner_only:
            filters.append("created_by = ?")
            params.append(username or "")

        query = "SELECT * FROM launch_history"
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY updated_at DESC"

        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_item(row, username) for row in rows]

    @staticmethod
    def _format_timestamp(value: Any) -> Any:
        if value:
            return str(value).replace(" ", "T") + "Z"
        return value

    def _row_to_item(
        self, row: sqlite3.Row, username: Optional[str] = None
    ) -> Dict[str, Any]:
        item = dict(row)
        item.pop("model_python_executable", None)
        item.pop("autostart_setup_id", None)
        for key in ("data", "ui_data"):
            try:
                item[key] = json.loads(item[key])
            except (json.JSONDecodeError, TypeError):
                pass
        # Old clients could persist arbitrary launch keys. A value in this
        # JSON has no authorization provenance, even when read by the owner.
        if isinstance(item.get("data"), dict):
            item["data"].pop("model_python_executable", None)
        # Redact sensitive fields from entries owned by other users so that
        # secrets (envs, custom kwargs, ...) never leak across users.
        # ``username is None`` means an unscoped/trusted call (no redaction).
        if username is not None and item.get("created_by") != username:
            data = item.get("data")
            if isinstance(data, dict):
                item["data"] = {k: v for k, v in data.items() if k in SHAREABLE_KEYS}
            ui_data = item.get("ui_data")
            if isinstance(ui_data, dict):
                item["ui_data"] = {
                    key: value
                    for key, value in ui_data.items()
                    if key in UI_METADATA_KEYS
                }
        if "autostart_enabled" in item:
            item["autostart_enabled"] = bool(item["autostart_enabled"])
        # SQLite CURRENT_TIMESTAMP yields naive UTC "YYYY-MM-DD HH:MM:SS";
        # emit ISO-8601 with explicit Z so clients parse it as UTC.
        for key in ("created_at", "updated_at"):
            item[key] = self._format_timestamp(item.get(key))
        return item

    def list_autostart(self, username: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT history.*, runtime.python_executable AS model_python_executable "
                "FROM launch_history AS history LEFT JOIN launch_runtime AS runtime "
                "ON history.model_name = runtime.model_name "
                "AND history.model_uid = runtime.model_uid "
                "WHERE history.autostart_enabled = 1 "
                "ORDER BY history.autostart_priority ASC, history.updated_at DESC"
            ).fetchall()

        result = []
        for row in rows:
            item = self._row_to_item(row, username=username)
            data = item.get("data")
            if not isinstance(data, dict):
                logger.warning(
                    "Skip autostart entry with invalid launch payload: %s",
                    item.get("model_uid"),
                )
                continue
            launch = dict(data)
            # Only committed reloads write the separate runtime record.
            # Public projections and policy writes never own its value.
            if username is None and row["model_python_executable"] is not None:
                launch["model_python_executable"] = row["model_python_executable"]
            launch["model_name"] = launch.get("model_name") or item["model_name"]
            launch["model_uid"] = (
                launch.get("model_uid") or item.get("model_uid") or item["model_name"]
            )
            entry = {
                "enabled": True,
                "priority": item.get("autostart_priority", DEFAULT_PRIORITY),
                "max_retries": item.get("autostart_max_retries", DEFAULT_MAX_RETRIES),
                "retry_interval_seconds": item.get(
                    "autostart_retry_interval_seconds",
                    DEFAULT_RETRY_INTERVAL_SECONDS,
                ),
                "launch": launch,
                "created_by": item.get("created_by", ""),
                "updated_at": item.get("updated_at"),
            }
            if username is None and row["autostart_setup_id"] is not None:
                entry["_assistant_setup_id"] = row["autostart_setup_id"]
            result.append(entry)
        return result

    def upsert(
        self,
        model_name: str,
        model_uid: str,
        data: Dict[str, Any],
        username: str = "",
        ui_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Each user owns a separate row per (model_name, model_uid); a later
        # upsert by the same user updates only their own row.
        if "model_python_executable" in data:
            raise ValueError(
                "model_python_executable is reserved for internal recovery"
            )
        data_json = json.dumps(data, ensure_ascii=False)
        preserve_ui_data = ui_data is None
        ui_metadata = (
            {key: value for key, value in ui_data.items() if key in UI_METADATA_KEYS}
            if isinstance(ui_data, dict)
            else {}
        )
        ui_data_json = json.dumps(ui_metadata, ensure_ascii=False)
        with self._lock:
            with self._get_conn() as conn:
                conn.execute(
                    """INSERT INTO launch_history
                           (model_name, model_uid, data, ui_data, created_by, updated_by)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(model_name, model_uid, created_by) DO UPDATE SET
                           data = excluded.data,
                           ui_data = CASE
                               WHEN ? THEN launch_history.ui_data
                               ELSE excluded.ui_data
                           END,
                           updated_by = excluded.updated_by,
                           updated_at = CURRENT_TIMESTAMP""",
                    (
                        model_name,
                        model_uid,
                        data_json,
                        ui_data_json,
                        username,
                        username,
                        preserve_ui_data,
                    ),
                )

    def upsert_autostart(self, entry: Dict[str, Any], username: str = "") -> None:
        self._upsert_autostart(entry, username)

    def claim_assistant_autostart(
        self,
        entry: Dict[str, Any],
        username: str,
        setup_id: str,
        model_active: bool,
        previous_launch: Optional[Dict[str, Any]] = None,
        previous_setup_id: Optional[str] = None,
    ) -> None:
        self._upsert_autostart(
            entry, username, setup_id, model_active, previous_launch, previous_setup_id
        )

    def _upsert_autostart(
        self,
        entry: Dict[str, Any],
        username: str,
        setup_id: Optional[str] = None,
        model_active: bool = False,
        previous_launch: Optional[Dict[str, Any]] = None,
        previous_setup_id: Optional[str] = None,
    ) -> None:
        launch = entry["launch"]
        if "model_python_executable" in launch:
            raise ValueError(
                "model_python_executable is reserved for internal recovery"
            )
        model_name = launch["model_name"]
        model_uid = launch["model_uid"]
        data_json = json.dumps(launch, ensure_ascii=False)
        autostart_enabled = 1 if entry.get("enabled", True) else 0

        with self._lock:
            with self._get_conn() as conn:
                if setup_id is not None:
                    conn.execute("BEGIN IMMEDIATE")
                    existing = conn.execute(
                        "SELECT autostart_setup_id, data FROM launch_history "
                        "WHERE model_uid = ? AND autostart_enabled = 1",
                        (model_uid,),
                    ).fetchone()
                    if (
                        existing is not None
                        and existing["autostart_setup_id"] == setup_id
                    ):
                        if json.loads(existing["data"]) == launch:
                            return
                        raise AssistantAutostartConflict(
                            f"Assistant setup for {model_uid} already has a different launch configuration."
                        )
                    replacing = (
                        existing is not None
                        and previous_launch is not None
                        and json.loads(existing["data"]) == previous_launch
                        and (
                            previous_setup_id is None
                            or existing["autostart_setup_id"] == previous_setup_id
                        )
                    )
                    if model_active or (existing is not None and not replacing):
                        raise AssistantAutostartConflict(
                            f"Assistant model UID {model_uid} is already in use."
                        )
                conn.execute(
                    "UPDATE launch_history SET autostart_enabled = 0, "
                    "updated_by = ?, updated_at = CURRENT_TIMESTAMP "
                    "WHERE model_uid = ? AND autostart_enabled = 1",
                    (username, model_uid),
                )
                conn.execute(
                    """INSERT INTO launch_history
                           (model_name, model_uid, data, created_by, updated_by,
                            autostart_enabled, autostart_priority,
                            autostart_max_retries,
                            autostart_retry_interval_seconds, autostart_setup_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(model_name, model_uid, created_by) DO UPDATE SET
                           data = excluded.data,
                           updated_by = excluded.updated_by,
                           autostart_enabled = excluded.autostart_enabled,
                           autostart_priority = excluded.autostart_priority,
                           autostart_max_retries = excluded.autostart_max_retries,
                           autostart_retry_interval_seconds =
                               excluded.autostart_retry_interval_seconds,
                           autostart_setup_id = excluded.autostart_setup_id,
                           updated_at = CURRENT_TIMESTAMP""",
                    (
                        model_name,
                        model_uid,
                        data_json,
                        username,
                        username,
                        autostart_enabled,
                        entry.get("priority", DEFAULT_PRIORITY),
                        entry.get("max_retries", DEFAULT_MAX_RETRIES),
                        entry.get(
                            "retry_interval_seconds",
                            DEFAULT_RETRY_INTERVAL_SECONDS,
                        ),
                        setup_id,
                    ),
                )

    def update_autostart_launch_config(
        self, model_uid: str, config: Dict[str, Any]
    ) -> None:
        """Persist committed execution limits without replacing owner or policy."""
        with self._lock:
            with self._get_conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute(
                    "SELECT id, model_name, data FROM launch_history "
                    "WHERE model_uid = ? AND autostart_enabled = 1",
                    (model_uid,),
                ).fetchall()
                for row in rows:
                    data = json.loads(row["data"])
                    # Never promote a legacy public key to trusted state.
                    data.pop("model_python_executable", None)
                    for key, value in config.items():
                        if isinstance(value, dict) and isinstance(data.get(key), dict):
                            data[key] = {**data[key], **value}
                        else:
                            data[key] = value
                    data.pop("model_python_executable", None)
                    if "model_python_executable" in config:
                        executable = config["model_python_executable"]
                        if executable is None:
                            conn.execute(
                                "DELETE FROM launch_runtime WHERE model_name = ? AND model_uid = ?",
                                (row["model_name"], model_uid),
                            )
                        else:
                            conn.execute(
                                "INSERT INTO launch_runtime (model_name, model_uid, python_executable) "
                                "VALUES (?, ?, ?) ON CONFLICT(model_name, model_uid) DO UPDATE SET "
                                "python_executable = excluded.python_executable",
                                (row["model_name"], model_uid, executable),
                            )
                    conn.execute(
                        "UPDATE launch_history SET data = ?, updated_at = CURRENT_TIMESTAMP "
                        "WHERE id = ?",
                        (json.dumps(data, ensure_ascii=False), row["id"]),
                    )

    def clear_launch_runtime(self, model_uid: str) -> None:
        """A fresh public launch starts a new runtime lifetime for this UID."""
        with self._lock:
            with self._get_conn() as conn:
                conn.execute(
                    "DELETE FROM launch_runtime WHERE model_uid = ?", (model_uid,)
                )

    def remove_autostart(self, model_uid: str) -> bool:
        return self._remove_autostart(model_uid)

    def release_assistant_autostart(self, model_uid: str, owner: str) -> bool:
        return self._remove_autostart(model_uid, assistant_owner=owner)

    def _remove_autostart(
        self, model_uid: str, assistant_owner: Optional[str] = None
    ) -> bool:
        with self._lock:
            with self._get_conn() as conn:
                if assistant_owner is not None:
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute(
                        "SELECT data, autostart_setup_id FROM launch_history "
                        "WHERE model_uid = ? AND autostart_enabled = 1",
                        (model_uid,),
                    ).fetchone()
                    if (
                        row is None
                        or assistant_autostart_owner(
                            json.loads(row["data"]), row["autostart_setup_id"]
                        )
                        != assistant_owner
                    ):
                        return False
                cursor = conn.execute(
                    "UPDATE launch_history SET autostart_enabled = 0, "
                    "updated_at = CURRENT_TIMESTAMP "
                    "WHERE model_uid = ? AND autostart_enabled = 1",
                    (model_uid,),
                )
                return cursor.rowcount > 0

    def delete(self, model_name: str, model_uid: str, username: str = "") -> bool:
        # A user may only delete their own row.
        with self._lock:
            with self._get_conn() as conn:
                cursor = conn.execute(
                    "DELETE FROM launch_history "
                    "WHERE model_name = ? AND model_uid = ? AND created_by = ?",
                    (model_name, model_uid, username),
                )
                if cursor.rowcount:
                    conn.execute(
                        "DELETE FROM launch_runtime WHERE model_name = ? AND model_uid = ? "
                        "AND NOT EXISTS (SELECT 1 FROM launch_history "
                        "WHERE model_name = ? AND model_uid = ?)",
                        (model_name, model_uid, model_name, model_uid),
                    )
                return cursor.rowcount > 0
