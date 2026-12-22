"""Private generation history for the web UI. Model API calls do not use this store."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import psutil
from fastapi import HTTPException

logger = logging.getLogger(__name__)
ACTIVE = ("running", "cancelling")
PAGE_SIZE = 100


class GenerationStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.database = root / "tasks.db"
        with self.connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY, owner TEXT NOT NULL, client_id TEXT NOT NULL,
                    digest TEXT NOT NULL, model_uid TEXT NOT NULL, model_name TEXT NOT NULL,
                    type TEXT NOT NULL, parameters TEXT NOT NULL, request_id TEXT NOT NULL,
                    created_at REAL NOT NULL, finished_at REAL, expires_at REAL,
                    status TEXT NOT NULL, artifacts TEXT NOT NULL DEFAULT '[]',
                    error TEXT, trace_id TEXT, pid INTEGER NOT NULL,
                    UNIQUE (owner, client_id)
                );
                CREATE TABLE IF NOT EXISTS pending_removals (task_id TEXT PRIMARY KEY);
                CREATE INDEX IF NOT EXISTS recent ON tasks(owner, created_at DESC);
                CREATE INDEX IF NOT EXISTS history ON tasks(owner, finished_at DESC, task_id DESC);
                CREATE INDEX IF NOT EXISTS expiry ON tasks(expires_at);
                CREATE UNIQUE INDEX IF NOT EXISTS in_progress ON tasks(owner,model_uid,type)
                    WHERE status IN ('running','cancelling');
            """
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _submission(db, owner, client_id, kind, name, payload):
        digest = hashlib.sha256((kind + payload).encode()).hexdigest()
        row = db.execute(
            "SELECT * FROM tasks WHERE owner=? AND client_id=?",
            (owner, client_id),
        ).fetchone()
        if row and (row["digest"] != digest or row["model_name"] != name):
            raise HTTPException(409, "Submission ID already used with other parameters")
        if row and row["expires_at"] is not None and row["expires_at"] <= time.time():
            raise HTTPException(404, "Task not found")
        return digest, row

    def replay(self, owner, client_id, kind, name, params):
        payload = json.dumps(
            params, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        with self.connect() as db:
            _, row = self._submission(db, owner, client_id, kind, name, payload)
            return self._item(row) if row else None

    def create(self, owner: str, client_id: str, kind: str, name: str, params: dict):
        payload = json.dumps(
            params, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        task_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            digest, existing = self._submission(
                db, owner, client_id, kind, name, payload
            )
            if existing:
                return self._item(existing), False
            try:
                db.execute(
                    """INSERT INTO tasks(task_id,owner,client_id,digest,model_uid,model_name,type,
                    parameters,request_id,created_at,status,pid) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        task_id,
                        owner,
                        client_id,
                        digest,
                        params["model"],
                        name,
                        kind,
                        payload,
                        uuid.uuid4().hex,
                        time.time(),
                        "running",
                        os.getpid(),
                    ),
                )
            except sqlite3.IntegrityError:
                raise HTTPException(
                    409, "A generation is already active for this model"
                )
        return self.get(owner, task_id), True

    def get(self, owner: str, task_id: str) -> Dict[str, Any]:
        with self.connect() as db:
            row = db.execute(
                """SELECT * FROM tasks WHERE owner=? AND task_id=?
                AND (expires_at IS NULL OR expires_at>?)""",
                (owner, task_id, time.time()),
            ).fetchone()
        if not row:
            raise HTTPException(404, "Task not found")
        return self._item(row)

    def recent(self, owner: str, cursor: Optional[str] = None, check: str = ""):
        # Active tasks must always be visible to the model page. Page only
        # finished rows, using a stable boundary even if a row is deleted.
        query = """SELECT task_id,model_uid,model_name,type,request_id,created_at,finished_at,
                expires_at,status,error,trace_id,artifacts FROM tasks WHERE owner=?
                AND (expires_at IS NULL OR expires_at>?)"""
        args = [owner, time.time()]
        active = []
        missing = set(check.split(",")) if check else set()
        if len(missing) > PAGE_SIZE + 1 or any(len(key) != 32 for key in missing):
            raise HTTPException(422, "Invalid generation history check")
        with self.connect() as db:
            db.execute("BEGIN")
            # Check the previous tail and followed result in this same snapshot.
            # A displaced row and a deletion otherwise look identical to the UI.
            if missing:
                marks = ",".join("?" for _ in missing)
                present = db.execute(
                    "SELECT task_id FROM tasks WHERE owner=? AND (expires_at IS NULL OR expires_at>?) "
                    f"AND task_id IN ({marks})",
                    [*args, *missing],
                ).fetchall()
                missing.difference_update(row[0] for row in present)
            if cursor is None:
                active = db.execute(
                    query + " AND finished_at IS NULL ORDER BY created_at DESC", args
                ).fetchall()
            else:
                timestamp, _, key = cursor.partition(":")
                try:
                    boundary = float(timestamp)
                    if not math.isfinite(boundary) or uuid.UUID(hex=key).hex != key:
                        raise ValueError
                except ValueError:
                    raise HTTPException(
                        422, "Invalid generation history cursor"
                    ) from None
                query += " AND (finished_at,task_id)<(?,?)"
                args.extend([boundary, key])
            rows = db.execute(
                query
                + " AND finished_at IS NOT NULL ORDER BY finished_at DESC,task_id DESC LIMIT ?",
                [*args, PAGE_SIZE + 1],
            ).fetchall()
        page: Dict[str, Any] = {
            "items": [self._item(row) for row in active + rows[:PAGE_SIZE]]
        }
        if missing:
            page["missing"] = sorted(missing)
        if len(rows) > PAGE_SIZE:
            last = rows[PAGE_SIZE - 1]
            page["next_cursor"] = f"{last['finished_at']}:{last['task_id']}"
        return page

    @staticmethod
    def _item(row: sqlite3.Row):
        t = dict(row)
        for key in ("owner", "pid", "digest"):
            t.pop(key, None)
        if "client_id" in t:
            t["client_request_id"] = t.pop("client_id")
        if "parameters" in t:
            t["parameters"] = json.loads(t["parameters"])
        t["artifacts"] = json.loads(t["artifacts"])
        t["elapsed_seconds"] = max(
            0, (t["finished_at"] or time.time()) - t["created_at"]
        )
        t["progress"] = 1.0 if t["status"] == "succeeded" else None
        t["eta_seconds"] = None
        return t

    def set_trace(self, task_id: str, trace_id: str):
        with self.connect() as db:
            db.execute(
                "UPDATE tasks SET trace_id=? WHERE task_id=?", (trace_id, task_id)
            )

    def cancelling(self, owner: str, task_id: str) -> bool:
        with self.connect() as db:
            return (
                db.execute(
                    "UPDATE tasks SET status='cancelling' WHERE owner=? AND task_id=? AND status='running'",
                    (owner, task_id),
                ).rowcount
                == 1
            )

    def finish(
        self,
        task_id: str,
        status: str,
        ttl: int,
        artifacts: Optional[list] = None,
        error: Optional[str] = None,
    ):
        now = time.time()
        with self.connect() as db:
            db.execute(
                """UPDATE tasks SET status=?,finished_at=?,expires_at=?,artifacts=?,error=?
                WHERE task_id=? AND status IN ('running','cancelling')""",
                (status, now, now + ttl, json.dumps(artifacts or []), error, task_id),
            )

    def delete(self, owner: str, task_id: str):
        task = self.get(owner, task_id)
        if task["status"] in ACTIVE:
            raise HTTPException(409, "Stop the running task before deleting it")
        self._remove(task_id)

    def _remove(self, task_id: str):
        # Do not destroy downloads while a rollback could leave the row visible.
        with self.connect() as db:
            if db.execute("DELETE FROM tasks WHERE task_id=?", (task_id,)).rowcount:
                db.execute(
                    "INSERT OR IGNORE INTO pending_removals VALUES (?)", (task_id,)
                )
        self._remove_files(task_id)

    def _remove_files(self, task_id: str):
        # The deletion marker survives both an OS error and a process restart.
        try:
            shutil.rmtree(self.root / task_id)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning(
                "Could not remove generation directory %s", task_id, exc_info=True
            )
            return
        with self.connect() as db:
            db.execute("DELETE FROM pending_removals WHERE task_id=?", (task_id,))

    def cleanup(self, ttl: int, owned: Optional[set[str]] = None):
        with self.connect() as db:
            pending = db.execute("SELECT task_id FROM pending_removals").fetchall()
            rows = db.execute(
                "SELECT task_id,pid,created_at,expires_at FROM tasks WHERE expires_at IS NULL OR expires_at<=?",
                (time.time(),),
            ).fetchall()
        for marker in pending:
            self._remove_files(marker["task_id"])
        for row in rows:
            if row["expires_at"] is not None:
                self._remove(row["task_id"])
            elif owned is not None and row["pid"] == os.getpid():
                if row["task_id"] not in owned:
                    self.finish(row["task_id"], "interrupted", ttl)
            else:
                # A restarted container often reuses PID 1. Check the process
                # lifetime too, without interrupting live sibling workers.
                try:
                    if psutil.Process(row["pid"]).create_time() <= row["created_at"]:
                        continue
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    continue
                self.finish(row["task_id"], "interrupted", ttl)

    def save_media(self, task_id: str, body: bytes, kind: str) -> list:
        directory = self.root / task_id
        directory.mkdir(mode=0o700)
        artifacts = []
        try:
            for i, item in enumerate(json.loads(body)["data"]):
                # Request inline media only. Never dereference a model-provided URL or path.
                raw = base64.b64decode(item["b64_json"], validate=True)
                if kind == "text_to_video":
                    ext, mime = "mp4", "video/mp4"
                elif raw.startswith(b"\xff\xd8"):
                    ext, mime = "jpg", "image/jpeg"
                elif raw[8:12] == b"WEBP":
                    ext, mime = "webp", "image/webp"
                else:
                    ext, mime = "png", "image/png"
                if not raw:
                    raise ValueError("Empty generation result")
                file_id = f"{i}.{ext}"
                (directory / file_id).write_bytes(raw)
                artifacts.append(
                    {
                        "id": file_id,
                        "mime_type": mime,
                        "url": f"/v1/generation-tasks/{task_id}/artifacts/{file_id}",
                    }
                )
            if not artifacts:
                raise ValueError("No generated media")
            return artifacts
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def abort_unsupported(self, task_id: str):
        with self.connect() as db:
            db.execute(
                "UPDATE tasks SET error='abort_unsupported' WHERE task_id=? AND status='cancelling'",
                (task_id,),
            )

    def retry_cancel(self, task_id: str):
        with self.connect() as db:
            db.execute(
                "UPDATE tasks SET status='running' WHERE task_id=? AND status='cancelling'",
                (task_id,),
            )
