"""Persistent assistant preferences shared by the API and the supervisor."""

from pathlib import Path
from typing import Any

from .system_settings_store import (
    load_system_settings_document,
    load_system_settings_document_for_update,
    lock_system_settings_document,
    write_system_settings_document,
)

ASSISTANT_INFERENCE_PATH = "/v1/assistant/inference"
ASSISTANT_MIN_CONTEXT = 8192
ASSISTANT_ADMISSION_HEADER = "X-Xinference-Assistant-Admission"
ASSISTANT_RELAUNCH_MODEL = (
    "The selected model has an older serving process. "
    "Relaunch it with the current Xinference version before using it for the assistant."
)


def assistant_preferences(path: Path) -> dict[str, Any]:
    try:
        preferences = load_system_settings_document(path).get("assistant")
    except (OSError, ValueError):
        return {}
    return preferences if isinstance(preferences, dict) else {}


def assistant_enabled(path: Path) -> bool:
    return assistant_preferences(path).get("enabled") is not False


def assistant_default_reservations(
    preferences: dict[str, Any],
) -> tuple[tuple[str | None, str | None], tuple[str | None, str | None]]:
    uid = preferences.get("dedicated_model_uid")
    return (
        (uid, preferences.get("dedicated_setup_id")),
        (
            preferences.get("pending_dedicated_model_uid") or uid,
            preferences.get("pending_dedicated_setup_id"),
        ),
    )


def assistant_context_issue(context: Any, minimum: int) -> str | dict[str, Any] | None:
    if type(context) is not int or context <= 0:
        return "The selected model's runtime context size is unavailable."
    if context < minimum:
        return {
            "code": "assistant_model_context_too_small",
            "context_window": context,
            "minimum_context_window": minimum,
        }
    return None


def update_assistant_preferences(path: Path, **changes: Any) -> None:
    with lock_system_settings_document(path):
        document = load_system_settings_document_for_update(path)
        preferences = document.get("assistant")
        document["assistant"] = {
            **(preferences if isinstance(preferences, dict) else {}),
            **changes,
        }
        write_system_settings_document(path, document)
