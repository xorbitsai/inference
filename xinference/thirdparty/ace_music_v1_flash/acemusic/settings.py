"""What the user has chosen: where the models are, where generated audio is kept, and where
SheetSage2 is installed for covers.

Saved in ``~/.config/acemusic/settings.json``. A command-line option wins over the
saved value, and the saved value over the default inside this repository.
"""

import json
import os
from pathlib import Path

CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "acemusic"
FILE = CONFIG / "settings.json"
REPOSITORY = Path(__file__).parents[1]
DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "acemusic"
# Source checkouts keep their defaults; wheels keep user data outside site-packages.
ROOT = REPOSITORY if (REPOSITORY / "pyproject.toml").is_file() else DATA
DEFAULTS = {"models": ROOT / "models", "audio": ROOT / "outputs"}


def directory(name):
    """The saved directory called ``name`` (``models`` or ``audio``), or its default."""
    values = saved()
    return Path(values[name]) if values.get(name) else DEFAULTS[name]


def saved():
    """Everything in the settings file."""
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.is_file() else {}


def update(**values):
    """Change some settings and keep the others."""
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps({**saved(), **values}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save(models, audio):
    """Remember both directories for the next start."""
    update(models=str(models), audio=str(audio))
