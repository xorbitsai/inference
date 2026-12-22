"""One loguru setup for the command line, the service and every model process.

Two streams carry protocol JSON and nothing else: a model worker's stdout and the engine's
stdout. Loguru writes to stderr (and optionally to the session's log file), so a diagnostic
line can be added anywhere without changing what a parent parses.

Each process configures logging once, naming its component (``cli``, ``engine``,
``pipeline``, ``lm``, ``audio``). Until then loguru's default DEBUG sink is removed, so a
module imported by a test or by another program prints nothing on its own.
"""

import os
import sys
from pathlib import Path

from loguru import logger

# The terminal form. ``extra[component]`` comes from configure() or from a bound logger.
FORMAT = (
    "<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <7}</level> | "
    "<cyan>{extra[component]}</cyan> | <level>{message}</level>"
)
# A log file must stay readable without a terminal's colours.
FILE_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <7} | {extra[component]} | {message}"


def configure(component: str, *, level: str | None = None, logfile=None, quiet: bool = False):
    """Send this process's log lines to stderr and, when given, to ``logfile``.

    ``level`` defaults to ``ACEMUSIC_LOG_LEVEL`` and then to INFO. ``quiet`` keeps the
    stderr sink out of a model process whose parent already copies it.
    """
    level = level or os.environ.get("ACEMUSIC_LOG_LEVEL", "INFO")
    logger.remove()
    # Every record needs a component; a module's bound logger overrides this default.
    logger.configure(patcher=lambda record: record["extra"].setdefault("component", component))
    if not quiet:
        logger.add(
            sys.stderr,
            level=level,
            format=FORMAT,
            colorize=sys.stderr.isatty(),
            backtrace=False,
            diagnose=False,
        )
    if logfile is not None:
        destination = Path(logfile)
        destination.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            destination,
            level=level,
            format=FILE_FORMAT,
            colorize=False,
            encoding="utf-8",
            enqueue=False,
        )
    return logger


def get_logger(component: str):
    """A logger whose lines are named after the part of the program that wrote them."""
    return logger.bind(component=component)


# Until an entry point configures this process, print nothing.
logger.remove()
