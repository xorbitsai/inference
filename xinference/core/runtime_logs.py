"""Bounded reads of the current Xinference application log."""

import codecs
import os
import re
from typing import Dict, Optional, Tuple

from ..deploy.utils import get_log_file

MAX_RUNTIME_LOG_BYTES = 256 * 1024
_MAX_FILE_IDENTITY_RETRIES = 3


class _RetryRuntimeLogRead(Exception):
    """The file path changed between selecting and opening a log file."""


def _cursor(stat: os.stat_result, offset: int) -> str:
    return f"{stat.st_dev}:{stat.st_ino}:{offset}"


def _parse_cursor(value: str) -> Optional[Tuple[int, int, int]]:
    try:
        device, inode, offset = (int(part) for part in value.split(":"))
        if min(device, inode, offset) < 0:
            return None
        return device, inode, offset
    except (AttributeError, TypeError, ValueError):
        return None


def read_runtime_log(cursor: str = "") -> Dict[str, object]:
    """Read the latest chunk, or continue from a cursor after rotation."""
    return _read_runtime_log(cursor, retries=0)


def _read_runtime_log(cursor: str, retries: int) -> Dict[str, object]:
    path = get_log_file("runtime")
    try:
        current = os.stat(path)
    except FileNotFoundError:
        return {"text": "", "cursor": cursor, "has_more": False, "reset": False}

    position = _parse_cursor(cursor) if cursor else None
    read_path = path
    expected_stat = current
    reset = bool(cursor and position is None)
    archives: list[tuple[tuple[int, str, int, int], str, os.stat_result]] = []
    archive_index = None

    if position and (position[0], position[1]) != (current.st_dev, current.st_ino):
        # Drain retained archives in rotation order before the active file.
        directory, name = os.path.split(path)
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.startswith(name + ".") or not entry.is_file(
                    follow_symlinks=False
                ):
                    continue
                suffix = entry.name[len(name) + 1 :]
                date_match = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:\.(\d+))?", suffix)
                if suffix.isdigit():
                    sort_key = (0, "", 0, -int(suffix))
                elif date_match:
                    date, sequence = date_match.groups()
                    sort_key = (
                        1,
                        date,
                        0 if sequence else 1,
                        int(sequence) if sequence else 0,
                    )
                else:
                    continue
                try:
                    stat = os.stat(entry.path, follow_symlinks=False)
                except OSError:
                    continue
                archives.append((sort_key, entry.path, stat))
        archives.sort(key=lambda archive: archive[0])
        for index, (_, archive_path, archive_stat) in enumerate(archives):
            if (archive_stat.st_dev, archive_stat.st_ino) == position[:2]:
                read_path = archive_path
                expected_stat = archive_stat
                archive_index = index
                break
        else:
            position = None
            reset = True

    try:
        opened_file_changed = False
        with open(read_path, "rb") as stream:
            stat = os.fstat(stream.fileno())
            if (stat.st_dev, stat.st_ino) != (
                expected_stat.st_dev,
                expected_stat.st_ino,
            ):
                if retries < _MAX_FILE_IDENTITY_RETRIES:
                    raise _RetryRuntimeLogRead
                # Under continuous rotation, return a bounded tail with an
                # explicit reset instead of applying an unrelated inode's
                # cursor offset.
                position = None
                reset = bool(cursor)
                opened_file_changed = True
            if position and position[2] <= stat.st_size:
                start = position[2]
            else:
                start = max(0, stat.st_size - MAX_RUNTIME_LOG_BYTES)
                reset = bool(cursor)

            if start and (not position or reset):
                # Include the preceding byte so readline consumes only the
                # newline when the tail already starts on a line boundary.
                stream.seek(start - 1)
                stream.readline(MAX_RUNTIME_LOG_BYTES + 1)
            else:
                stream.seek(start)
            data = stream.read(MAX_RUNTIME_LOG_BYTES)
            offset = stream.tell()
            # The file may have grown while we read it. Use its size after the
            # read, so has_more and the decoder's end-of-file check agree with data.
            stat = os.fstat(stream.fileno())
    except _RetryRuntimeLogRead:
        return _read_runtime_log(cursor, retries + 1)
    except FileNotFoundError:
        if retries < _MAX_FILE_IDENTITY_RETRIES:
            return _read_runtime_log(cursor, retries + 1)
        return {"text": "", "cursor": cursor, "has_more": False, "reset": False}

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = decoder.decode(data)
    pending = decoder.getstate()[0]
    if pending and len(pending) < len(data) and offset < stat.st_size:
        # The chunk ends inside a multi-byte character: leave its first bytes
        # for the next read instead of turning both halves into U+FFFD.
        offset -= len(pending)
    else:
        text += decoder.decode(b"", final=True)

    if opened_file_changed:
        next_cursor = _cursor(stat, offset)
        has_more = offset < stat.st_size
    elif read_path != path and offset >= stat.st_size:
        # Resume from the next retained archive, then continue into the active file.
        if archive_index is not None and archive_index + 1 < len(archives):
            next_stat = archives[archive_index + 1][2]
        else:
            next_stat = current
        next_cursor = _cursor(next_stat, 0)
        has_more = True
    else:
        next_cursor = _cursor(stat, offset)
        has_more = offset < stat.st_size

    return {
        "text": text,
        "cursor": next_cursor,
        "has_more": has_more,
        "reset": reset,
    }
