"""Persistent assistant preferences shared by the API and the supervisor."""

from pathlib import Path
from typing import Any

from .system_settings_store import (
    get_system_settings_file_lock,
    load_system_settings_document,
    load_system_settings_document_for_update,
    write_system_settings_document,
)

ASSISTANT_INFERENCE_PATH = "/v1/assistant/inference"
ASSISTANT_MIN_CONTEXT = 8192


def assistant_preferences(path: Path) -> dict[str, Any]:
    try:
        preferences = load_system_settings_document(path).get("assistant")
    except (OSError, ValueError):
        return {}
    return preferences if isinstance(preferences, dict) else {}


def assistant_enabled(path: Path) -> bool:
    return assistant_preferences(path).get("enabled") is not False


def update_assistant_preferences(path: Path, **changes: Any) -> None:
    with get_system_settings_file_lock(path):
        document = load_system_settings_document_for_update(path)
        preferences = document.get("assistant")
        document["assistant"] = {
            **(preferences if isinstance(preferences, dict) else {}),
            **changes,
        }
        write_system_settings_document(path, document)
