"""Read the serving depth and the checkpoint's loop boundary configuration."""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def loop_depth():
    """The weights use two core visits unless launch selects one or three."""
    value = os.environ.get("ACEMUSIC_LOOP_DEPTH", "2")
    if value not in ("1", "2", "3"):
        raise ValueError("ACEMUSIC_LOOP_DEPTH must be 1, 2 or 3")
    return int(value)


def ortho_epsilon(directory):
    """The projection epsilon of orthogonal injection, or None when the config selects additive injection."""
    path = Path(directory) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if config.get("injection") != "orthoinj":
        return None
    epsilon = float(config["ortho_eps"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Expected a positive finite ortho_eps in {path}")
    return epsilon


class DraftCheckpoint:
    """A process-owned view of shared draft weights with this target's logical taps."""

    def __init__(self, checkpoint, drafter, depth):
        self.path = None
        self._directory = None
        if drafter is None:
            return
        source = Path(drafter).resolve()
        config_path = source / "config.json"
        if not config_path.is_file():
            return
        config = json.loads(config_path.read_text(encoding="utf-8"))
        taps_by_depth = config.get("target_layer_ids_by_depth", {})
        if ortho_epsilon(Path(checkpoint) / "loop") is None:
            if depth == 2 and not taps_by_depth:
                self.path = source
            return
        taps = taps_by_depth.get(str(depth))
        if taps is None:
            return
        default = config.get("target_layer_ids", [])
        if (
            not taps
            or len(taps) != len(default)
            or any(type(i) is not int or not 0 <= i < 16 + 8 * depth for i in taps)
        ):
            raise ValueError(f"Invalid DSpark taps for depth {depth} in {config_path}")
        logical_layers = 16 + 8 * depth
        if taps == default and config.get("num_target_layers") == logical_layers:
            self.path = source
            return

        # vLLM opens the draft in child processes. Its HF model loader needs a
        # filesystem path. Give each worker a private config and link the original
        # weight files. Engines at other depths can load from the same release.
        self._directory = TemporaryDirectory(prefix="acemusic-draft-")
        view = Path(self._directory.name)
        for item in source.iterdir():
            if item.name == "config.json" or item.name.startswith("."):
                continue
            link = view / item.name
            try:
                link.symlink_to(item.resolve(), target_is_directory=item.is_dir())
            except OSError:
                # On Windows a file hardlink needs no symlink privilege.
                if not item.is_file():
                    raise
                link.hardlink_to(item.resolve())
        config.update(target_layer_ids=taps, num_target_layers=logical_layers)
        (view / "config.json").write_text(json.dumps(config), encoding="utf-8")
        self.path = view


    def close(self):
        """Release this worker's local config after the inference engine exits."""
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
