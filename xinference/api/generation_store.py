"""Private generation history for the web UI. Model API calls do not use this store."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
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
# create() removes an expired row's directory after the delete commits, so a
# crash in between leaves a directory no row points at; _remove() leaves one
# behind when its rmtree fails before the DELETE. cleanup() sweeps those, but
# only once they are older than this window, so a directory whose commit is
# still in flight is never removed.
ORPHAN_DIRECTORY_GRACE_SECONDS = 3600.0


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
                CREATE INDEX IF NOT EXISTS recent ON tasks(owner, created_at DESC);
                CREATE INDEX IF NOT EXISTS expiry ON tasks(expires_at);
                CREATE UNIQUE INDEX IF NOT EXISTS in_progress ON tasks(owner,model_uid,type)
                    WHERE status IN ('running','cancelling');
            """
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database)
        # Match the other repository stores: readers should not block the
        # single writer while a generation is being committed.
        db.execute("PRAGMA journal_mode=WAL")
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, owner: str, client_id: str, kind: str, name: str, params: dict):
        payload = json.dumps(
            params, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        digest = hashlib.sha256((kind + payload).encode()).hexdigest()
        task_id = uuid.uuid4().hex
        expired: Optional[str] = None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM tasks WHERE owner=? AND client_id=?",
                (owner, client_id),
            ).fetchone()
            if (
                existing
                and existing["expires_at"] is not None
                and existing["expires_at"] <= time.time()
            ):
                # The cleaner runs once a minute. An expired row is already gone
                # from the caller's view, so retrying the submission must be
                # admitted instead of returning 404 or 409 from the create route.
                # Artifacts are removed after the transaction commits so the write
                # lock is not held across filesystem work.
                expired = existing["task_id"]
                db.execute("DELETE FROM tasks WHERE task_id=?", (expired,))
                existing = None
            if existing:
                if existing["digest"] != digest or existing["model_name"] != name:
                    raise HTTPException(
                        409, "Submission ID already used with other parameters"
                    )
                # Reuse the row read in this transaction: re-querying through
                # get() could see it expire in between and answer 404.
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
        if expired is not None:
            shutil.rmtree(self.root / expired, ignore_errors=True)
        return self.get(owner, task_id), True

    def owns_request(self, request_id: str) -> bool:
        """Whether an active task of this store owns the request id."""
        with self.connect() as db:
            row = db.execute(
                "SELECT 1 FROM tasks WHERE request_id=? "
                "AND status IN ('running','cancelling')",
                (request_id,),
            ).fetchone()
        return row is not None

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

    def recent(self, owner: str):
        with self.connect() as db:
            rows = db.execute(
                """SELECT task_id,model_uid,model_name,type,request_id,created_at,finished_at,
                expires_at,status,error,trace_id,artifacts FROM tasks WHERE owner=?
                AND (expires_at IS NULL OR expires_at>?) ORDER BY finished_at IS NULL DESC,
                created_at DESC LIMIT 100""",
                (owner, time.time()),
            ).fetchall()
        return [self._item(r) for r in rows]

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
            0, (t.pop("finished_at") or time.time()) - t["created_at"]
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
        directory = self.root / task_id
        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            pass
        except OSError:
            # A foreign-owned or locked directory must not abort the sweep.
            logger.warning("Could not remove generation artifacts at %s", directory)
        with self.connect() as db:
            db.execute("DELETE FROM tasks WHERE task_id=?", (task_id,))

    def cleanup(self, ttl: int, owned: Optional[set[str]] = None):
        with self.connect() as db:
            rows = db.execute(
                "SELECT task_id,pid,created_at,expires_at FROM tasks WHERE expires_at IS NULL OR expires_at<=?",
                (time.time(),),
            ).fetchall()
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
        self._sweep_orphan_directories()

    def _sweep_orphan_directories(self) -> None:
        """Remove artifact directories that no row references any more.

        ``create`` drops an expired row's directory after its transaction
        commits, so the process can die in between; ``_remove`` drops the
        directory before its ``DELETE`` and leaves it behind when the ``rmtree``
        fails. Without this sweep those bytes would stay until someone cleaned
        them up by hand.
        """
        with self.connect() as db:
            live = {row[0] for row in db.execute("SELECT task_id FROM tasks")}
        cutoff = time.time() - ORPHAN_DIRECTORY_GRACE_SECONDS
        try:
            entries = list(self.root.iterdir())
        except OSError:
            logger.warning("Could not scan generation artifacts at %s", self.root)
            return
        for directory in entries:
            if not directory.is_dir() or directory.name in live:
                continue
            try:
                if directory.stat().st_mtime > cutoff:
                    continue
            except OSError:
                continue
            try:
                shutil.rmtree(directory)
            except OSError:
                logger.warning(
                    "Could not remove orphan generation artifacts at %s", directory
                )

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
