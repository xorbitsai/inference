"""Speak UTF-8 on every standard stream and inside every model process.

Windows gives a pipe or a redirected file the ANSI code page: gbk on a Chinese system,
cp1252 or cp1251 elsewhere. A plan that reads "B♭ major" then raised UnicodeEncodeError
while one JSON line was written, and the song failed. These protocols are UTF-8 on every
platform, and each model process is started in Python's UTF-8 mode, so the machine's code
page no longer decides what a parent reads or what a worker can print. UTF-8 mode also
covers every file the child opens, which no per-stream setting would reach.
"""

import os
import sys


# UTF-8 mode for a Python child; ``PYTHONIOENCODING`` is for the third-party libraries that
# read the variable instead of asking the stream.
UTF8_ENVIRONMENT = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def child_environment(environment=None):
    """``environment`` (default: this process's) with UTF-8 mode added."""
    return {**(os.environ if environment is None else environment), **UTF8_ENVIRONMENT}


def utf8_streams(*streams):
    """Switch text streams to UTF-8 in place, keeping the objects other code holds.

    A stream without ``reconfigure`` (a test's ``StringIO``, a captured stream) is left
    alone. ``backslashreplace`` is only a last resort for an exotic stream: UTF-8 itself
    encodes every character, so a protocol line is never altered.
    """
    for stream in streams or (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):
            # Detached or already closed: nothing to configure.
            pass
