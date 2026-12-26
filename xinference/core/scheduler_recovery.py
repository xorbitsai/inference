"""Optional Worker-local placement history, separate from engine arguments."""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, TypeGuard

logger = logging.getLogger(__name__)


def valid_devices(devices: object) -> TypeGuard[List[int]]:
    return (
        isinstance(devices, list)
        and bool(devices)
        and all(type(d) is int and d >= 0 for d in devices)
        and len(set(devices)) == len(devices)
    )


def _save(path: Path, contents: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(contents, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_recovery(filepath: str, records: Dict) -> None:
    """Write a models.json that older Workers can replay verbatim."""
    path = Path(filepath)
    sidecar = path.with_name("scheduler_placement.json")
    models = {}
    placements = {}
    for uid, record in records.items():
        args = record.copy()
        devices = args.pop("_scheduler_last_gpus", None)
        args.pop("_scheduler_reserved_gpus", None)
        if args.get("gpu_idx") is None and valid_devices(devices):
            placements[uid] = devices
        models[uid] = args

    if placements:
        # Older Workers and readers with missing metadata still restore pins
        # first. Leave untagged deployments in their original order.
        models = dict(
            sorted(models.items(), key=lambda item: item[1].get("gpu_idx") is None)
        )
    contents = json.dumps(models, ensure_ascii=False)
    _save(path, contents)
    try:
        if placements:
            # A crash between replacements, or a downgrade rewriting models.json,
            # must never apply a different deployment's device assignments.
            metadata = {
                "models_sha256": hashlib.sha256(contents.encode()).hexdigest(),
                "placements": placements,
            }
            _save(sidecar, json.dumps(metadata))
        else:
            sidecar.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not update GPU placement history", exc_info=True)


def read_recovery(filepath: str) -> Dict:
    path = Path(filepath)
    contents = path.read_text(encoding="utf-8")
    models = json.loads(contents)
    try:
        metadata = json.loads(
            path.with_name("scheduler_placement.json").read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        return models
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable GPU placement history", exc_info=True)
        return models
    if (
        isinstance(metadata, dict)
        and metadata.get("models_sha256")
        == hashlib.sha256(contents.encode()).hexdigest()
        and isinstance(metadata.get("placements"), dict)
    ):
        for uid, devices in metadata["placements"].items():
            if (
                uid in models
                and models[uid].get("gpu_idx") is None
                and valid_devices(devices)
            ):
                models[uid]["_scheduler_last_gpus"] = devices
    return models
