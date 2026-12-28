import json
import logging
import os
import time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from xinference.api.routers import runtime_logs
from xinference.core import runtime_logs as log_reader
from xinference.deploy.utils import SafeTimedAndSizeRotatingFileHandler


def _body(response):
    return json.loads(response.body)


def test_runtime_log_tail_incremental_read_and_multiple_rotations(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    path.write_bytes(b"first\n")

    first = log_reader.read_runtime_log()
    assert first["text"] == "first\n"
    assert not first["has_more"]

    with path.open("ab") as stream:
        stream.write(b"second\n")
    second = log_reader.read_runtime_log(first["cursor"])
    assert second["text"] == "second\n"

    first_archive = tmp_path / "xinference.log.2026-09-27.1"
    path.rename(first_archive)
    with first_archive.open("ab") as stream:
        stream.write(b"last old line\n")
    path.write_bytes(b"intermediate line\n")

    second_archive = tmp_path / "xinference.log.2026-09-27.2"
    path.rename(second_archive)
    path.write_bytes(b"active line\n")

    old = log_reader.read_runtime_log(second["cursor"])
    assert old["text"] == "last old line\n"
    assert old["has_more"]
    intermediate = log_reader.read_runtime_log(old["cursor"])
    assert intermediate["text"] == "intermediate line\n"
    assert intermediate["has_more"]
    new = log_reader.read_runtime_log(intermediate["cursor"])
    assert new["text"] == "active line\n"
    assert not new["has_more"]


def test_runtime_log_follows_daily_size_rotation_after_backup_cleanup(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    now = 1_800_000_000
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    cursor, seen = "", []

    with closing(
        SafeTimedAndSizeRotatingFileHandler(
            path, backupCount=3, maxBytes=100, encoding="utf8", delay=True, utc=True
        )
    ) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger = logging.Logger(__name__, level=logging.INFO)
        logger.addHandler(handler)
        for number in range(1, 25):
            logger.info("L%02d %s", number, "x" * 21)
            # Give the count cap a strict mtime order even on a coarse filesystem.
            mtime = now + number
            os.utime(path, (mtime, mtime))
            while True:
                chunk = log_reader.read_runtime_log(cursor)
                cursor = chunk["cursor"]
                seen.extend(line[:3] for line in chunk["text"].splitlines())
                if not chunk["has_more"]:
                    break

    assert seen == [f"L{number:02d}" for number in range(1, 25)]


def test_runtime_log_rotation_uses_filesystem_archive_identity(tmp_path, monkeypatch):
    path = tmp_path / "xinference.log"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    path.write_bytes(b"first\n")
    cursor = log_reader.read_runtime_log()["cursor"]

    archive = tmp_path / "xinference.log.2026-09-27.1"
    path.rename(archive)
    with archive.open("ab") as stream:
        stream.write(b"last old line\n")
    path.write_bytes(b"active line\n")

    real_scandir = log_reader.os.scandir

    class ZeroIdentityEntry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name
            self.path = entry.path

        def is_file(self, *, follow_symlinks=True):
            return self._entry.is_file(follow_symlinks=follow_symlinks)

        def stat(self, *, follow_symlinks=True):
            stat = self._entry.stat(follow_symlinks=follow_symlinks)
            return SimpleNamespace(st_dev=0, st_ino=0, st_size=stat.st_size)

    class ScandirResult:
        def __init__(self, entries):
            self._entries = entries

        def __enter__(self):
            return self._entries

        def __exit__(self, *_):
            return False

    def scandir_with_zero_identity(directory):
        with real_scandir(directory) as entries:
            wrapped_entries = [ZeroIdentityEntry(entry) for entry in entries]
        return ScandirResult(wrapped_entries)

    monkeypatch.setattr(log_reader.os, "scandir", scandir_with_zero_identity)

    old = log_reader.read_runtime_log(cursor)
    assert old["text"] == "last old line\n"
    assert old["has_more"]
    active = log_reader.read_runtime_log(old["cursor"])
    assert active["text"] == "active line\n"


def test_runtime_log_retries_when_active_path_rotates_after_stat(tmp_path, monkeypatch):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    path.write_bytes(b"old log data\n")
    old_cursor = log_reader._cursor(path.stat(), 5)
    new_text = b"new rotated log data that is longer than cursor\n"
    real_stat = log_reader.os.stat
    rotated = False

    def rotate_after_stat(candidate, *args, **kwargs):
        nonlocal rotated
        if os.fspath(candidate) == str(path) and not rotated:
            rotated = True
            old_stat = real_stat(candidate, *args, **kwargs)
            os.replace(path, archive)
            path.write_bytes(new_text)
            return old_stat
        return real_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(log_reader.os, "stat", rotate_after_stat)

    old = log_reader.read_runtime_log(old_cursor)

    assert rotated
    assert old["text"] == "og data\n"
    assert old["reset"] is False
    assert old["has_more"] is True
    active = log_reader.read_runtime_log(old["cursor"])
    assert active["text"] == new_text.decode()
    assert active["reset"] is False
    assert active["has_more"] is False


def test_runtime_log_does_not_treat_new_file_length_as_old_cursor(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    old_text = b"same length\n"
    path.write_bytes(old_text)
    old_cursor = log_reader._cursor(path.stat(), len(old_text))
    new_text = b"other text!\n"
    assert len(new_text) == len(old_text)
    real_stat = log_reader.os.stat
    rotated = False

    def rotate_after_stat(candidate, *args, **kwargs):
        nonlocal rotated
        if os.fspath(candidate) == str(path) and not rotated:
            rotated = True
            old_stat = real_stat(candidate, *args, **kwargs)
            os.replace(path, archive)
            path.write_bytes(new_text)
            return old_stat
        return real_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(log_reader.os, "stat", rotate_after_stat)

    old = log_reader.read_runtime_log(old_cursor)

    assert old["text"] == ""
    assert old["reset"] is False
    assert old["has_more"] is True
    active = log_reader.read_runtime_log(old["cursor"])
    assert active["text"] == new_text.decode()


def test_runtime_log_retries_when_selected_archive_rotates_after_stat(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    older_archive = tmp_path / "xinference.log.2"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    archive.write_bytes(b"old archive data\n")
    old_cursor = log_reader._cursor(archive.stat(), 4)
    path.write_bytes(b"middle active data\n")
    latest = b"latest active data\n"
    real_stat = log_reader.os.stat
    rotated = False

    def rotate_archive_after_stat(candidate, *args, **kwargs):
        nonlocal rotated
        if os.fspath(candidate) == str(archive) and not rotated:
            rotated = True
            old_archive_stat = real_stat(candidate, *args, **kwargs)
            os.replace(archive, older_archive)
            os.replace(path, archive)
            path.write_bytes(latest)
            return old_archive_stat
        return real_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(log_reader.os, "stat", rotate_archive_after_stat)

    older = log_reader.read_runtime_log(old_cursor)
    middle = log_reader.read_runtime_log(older["cursor"])
    active = log_reader.read_runtime_log(middle["cursor"])

    assert rotated
    assert older["text"] == "archive data\n"
    assert older["has_more"] is True
    assert middle["text"] == "middle active data\n"
    assert middle["has_more"] is True
    assert active["text"] == latest.decode()
    assert active["has_more"] is False


def test_runtime_log_retry_exhaustion_uses_opened_archive_cursor(tmp_path, monkeypatch):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    archive.write_bytes(b"old archive\n")
    cursor = log_reader._cursor(archive.stat(), 0)
    path.write_bytes(b"active log\n")
    real_open = open
    opened_paths = []
    rotate_on_open = True

    def rotate_archive_before_open(candidate, mode="r", *args, **kwargs):
        nonlocal rotate_on_open
        candidate = os.fspath(candidate)
        if rotate_on_open and mode == "rb" and candidate.startswith(f"{path}."):
            suffix = int(candidate.rsplit(".", 1)[1])
            os.replace(candidate, f"{path}.{suffix + 1}")
            with open(candidate, "wb") as stream:
                stream.write(b"B\n")
            opened_paths.append(candidate)
        return real_open(candidate, mode, *args, **kwargs)

    monkeypatch.setattr(log_reader, "open", rotate_archive_before_open, raising=False)

    result = log_reader.read_runtime_log(cursor)

    assert result["text"] == "B\n"
    assert result["reset"] is True
    assert result["cursor"] == log_reader._cursor(os.stat(opened_paths[-1]), 2)

    rotate_on_open = False
    next_result = log_reader.read_runtime_log(result["cursor"])
    assert next_result["text"] != "B\n"


def test_runtime_log_retries_open_after_active_path_disappears(tmp_path, monkeypatch):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    path.write_bytes(b"prefix unread archived suffix\n")
    cursor = log_reader._cursor(path.stat(), len(b"prefix "))
    new_text = b"new active content\n"
    real_open = open
    gap_created = False

    def open_with_rotation_gap(candidate, mode="r", *args, **kwargs):
        nonlocal gap_created
        if os.fspath(candidate) == str(path) and mode == "rb" and not gap_created:
            gap_created = True
            os.replace(path, archive)
            try:
                return real_open(candidate, mode, *args, **kwargs)
            except FileNotFoundError:
                path.write_bytes(new_text)
                raise
        return real_open(candidate, mode, *args, **kwargs)

    monkeypatch.setattr(log_reader, "open", open_with_rotation_gap, raising=False)

    archived = log_reader.read_runtime_log(cursor)
    active = log_reader.read_runtime_log(archived["cursor"])

    assert gap_created
    assert archived["text"] == "unread archived suffix\n"
    assert archived["reset"] is False
    assert archived["has_more"] is True
    assert active["text"] == new_text.decode()


def test_runtime_log_preserves_cursor_when_active_path_is_missing_between_polls(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    path.write_bytes(b"prefix unread archived suffix\n")
    cursor = log_reader._cursor(path.stat(), len(b"prefix "))
    os.replace(path, archive)

    missing = log_reader.read_runtime_log(cursor)

    assert missing == {
        "text": "",
        "cursor": cursor,
        "has_more": False,
        "reset": False,
    }

    new_text = b"new active content\n"
    path.write_bytes(new_text)
    archived = log_reader.read_runtime_log(missing["cursor"])
    active = log_reader.read_runtime_log(archived["cursor"])

    assert archived["text"] == "unread archived suffix\n"
    assert archived["has_more"] is True
    assert active["text"] == new_text.decode()


def test_runtime_log_resets_instead_of_reusing_cursor_after_repeated_path_changes(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    archive = tmp_path / "xinference.log.1"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    path.write_bytes(b"previous log\n")
    stale_stat = path.stat()
    cursor = log_reader._cursor(stale_stat, 3)
    os.replace(path, archive)
    latest = b"latest complete log\n"
    path.write_bytes(latest)
    real_stat = log_reader.os.stat
    path_stat_calls = 0

    def keep_returning_stale_path_stat(candidate, *args, **kwargs):
        nonlocal path_stat_calls
        if os.fspath(candidate) == str(path):
            path_stat_calls += 1
            return stale_stat
        return real_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(log_reader.os, "stat", keep_returning_stale_path_stat)

    result = log_reader.read_runtime_log(cursor)

    assert path_stat_calls == log_reader._MAX_FILE_IDENTITY_RETRIES + 1
    assert result["text"] == latest.decode()
    assert result["reset"] is True
    assert result["cursor"] == log_reader._cursor(real_stat(path), len(latest))


@pytest.mark.parametrize("cursor", ["", "invalid"])
def test_runtime_log_tail_keeps_a_line_that_exactly_fits(tmp_path, monkeypatch, cursor):
    path = tmp_path / "xinference.log"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    latest = b"model failed to load\n"
    monkeypatch.setattr(log_reader, "MAX_RUNTIME_LOG_BYTES", len(latest))
    path.write_bytes(b"loading\n" + latest)

    result = log_reader.read_runtime_log(cursor)

    assert result["text"] == latest.decode()
    assert result["reset"] is bool(cursor)
    assert not result["has_more"]
    assert log_reader.read_runtime_log(result["cursor"])["text"] == ""


def test_runtime_log_read_is_bounded(tmp_path, monkeypatch):
    path = tmp_path / "xinference.log"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    monkeypatch.setattr(log_reader, "MAX_RUNTIME_LOG_BYTES", 16)
    path.write_bytes(b"old\n" * 20 + b"latest\n")

    result = log_reader.read_runtime_log()
    assert result["text"] == "old\nold\nlatest\n"
    assert len(result["text"].encode()) <= 16


@pytest.mark.asyncio
async def test_runtime_log_sources_include_remote_workers_with_local_node():
    api = MagicMock()
    api._supervisor_address = "127.0.0.1:9999"
    supervisor = AsyncMock()
    supervisor.get_status.return_value = {
        "workers": {
            "127.0.0.1:9999": {},
            "10.0.0.2:9999": {},
        }
    }
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)

    response = await runtime_logs.list_runtime_log_sources(api=api)
    assert _body(response) == {
        "sources": [
            {
                "id": "local",
                "label": "Local",
                "role": "local",
                "node_name": "127.0.0.1:9999",
            },
            {
                "id": "10.0.0.2:9999",
                "label": "Worker 10.0.0.2:9999",
                "role": "worker",
                "node_name": "10.0.0.2:9999",
            },
        ]
    }

    with pytest.raises(HTTPException) as exc:
        await runtime_logs.read_runtime_logs(
            source="unregistered:1234", cursor="", api=api
        )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_runtime_log_sources_include_supervisor_node_name():
    api = MagicMock()
    api._supervisor_address = "xinference-supervisor:9999"
    supervisor = AsyncMock()
    supervisor.get_status.return_value = {
        "workers": {
            "xinference-worker-4090-2:30001": {},
        }
    }
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)

    response = await runtime_logs.list_runtime_log_sources(api=api)
    assert _body(response) == {
        "sources": [
            {
                "id": "supervisor",
                "label": "Supervisor",
                "role": "supervisor",
                "node_name": "xinference-supervisor:9999",
            },
            {
                "id": "xinference-worker-4090-2:30001",
                "label": "Worker xinference-worker-4090-2:30001",
                "role": "worker",
                "node_name": "xinference-worker-4090-2:30001",
            },
        ]
    }


@pytest.mark.asyncio
async def test_runtime_log_reads_registered_worker(monkeypatch):
    api = MagicMock()
    api._supervisor_address = "127.0.0.1:9999"
    supervisor = AsyncMock()
    supervisor.get_status.return_value = {"workers": {"10.0.0.2:9999": {}}}
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    worker = AsyncMock()
    worker.read_runtime_logs.return_value = {
        "text": "worker error\n",
        "cursor": "1:2:13",
        "has_more": False,
        "reset": False,
    }
    actor_ref = AsyncMock(return_value=worker)
    monkeypatch.setattr(runtime_logs.xo, "actor_ref", actor_ref)

    response = await runtime_logs.read_runtime_logs(
        source="10.0.0.2:9999", cursor="1:2:0", api=api
    )
    assert _body(response)["text"] == "worker error\n"
    worker.read_runtime_logs.assert_awaited_once_with("1:2:0")


def test_runtime_log_chunk_boundary_keeps_multibyte_characters(tmp_path, monkeypatch):
    path = tmp_path / "xinference.log"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    monkeypatch.setattr(log_reader, "MAX_RUNTIME_LOG_BYTES", 10)
    # Each CJK character is 3 bytes, so the 10 byte chunks end inside one.
    text = "模型加载完成\n模型\n"
    path.write_bytes(text.encode("utf-8"))

    cursor = log_reader._cursor(path.stat(), 0)
    collected = ""
    for _ in range(10):
        chunk = log_reader.read_runtime_log(cursor)
        collected += chunk["text"]
        cursor = chunk["cursor"]
        if not chunk["has_more"]:
            break

    assert collected == text


def test_runtime_log_append_during_read_keeps_multibyte_characters(
    tmp_path, monkeypatch
):
    path = tmp_path / "xinference.log"
    monkeypatch.setattr(log_reader, "get_log_file", lambda _: str(path))
    monkeypatch.setattr(log_reader, "MAX_RUNTIME_LOG_BYTES", 10)
    path.write_bytes(b"start\n")
    cursor = log_reader._cursor(path.stat(), path.stat().st_size)
    appended = "x" * 9 + "中文\n"

    real_fstat = log_reader.os.fstat
    appended_once = []

    def fstat_then_append(fd):
        # Return the size before the append, as if the log grew right after
        # fstat() and before read().
        result = real_fstat(fd)
        if not appended_once:
            appended_once.append(True)
            with open(path, "ab") as stream:
                stream.write(appended.encode("utf-8"))
        return result

    monkeypatch.setattr(log_reader.os, "fstat", fstat_then_append)

    first = log_reader.read_runtime_log(cursor)
    assert first["has_more"] is True
    assert first["text"] == "x" * 9

    collected = first["text"]
    cursor = first["cursor"]
    for _ in range(10):
        chunk = log_reader.read_runtime_log(cursor)
        collected += chunk["text"]
        cursor = chunk["cursor"]
        if not chunk["has_more"]:
            break

    assert collected == appended
