"""Generation options of one request, as the command line, the service and saved songs hold them."""

import math
import re
import secrets

from .lm.contract import MAX_DURATION_SECONDS
from .solver import default_steps


# Default language-model sampling per stage. The window
# penalty multiplies (negative) or divides (positive) the logit of every token among the last
# `window` tokens of the stage by `penalty` once per occurrence; window 0 turns it off.
SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}
SAMPLING_RANGES = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}


def validate_sampling(values: dict) -> dict:
    """Sampling of every stage: the request's values where given, the defaults elsewhere.

    A request names them either nested (``{"sampling": {"music": {"top_k": 50}}}``) or flat, as
    a form posts them (``{"sampling.music.top_k": "50"}``).
    """
    nested = values.get("sampling") or {}
    out = {}
    for stage, defaults in SAMPLING_DEFAULTS.items():
        out[stage] = {}
        for name, default in defaults.items():
            value = (nested.get(stage) or {}).get(name, values.get(f"sampling.{stage}.{name}"))
            value = default if value is None or value == "" else float(value)
            low, high = SAMPLING_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"sampling {name} must be between {low} and {high}")
            if isinstance(default, int):
                if not float(value).is_integer():
                    raise ValueError(f"sampling {name} must be a whole number")
                value = int(value)
            out[stage][name] = value
    return out


def score_metas(abc: str) -> dict:
    """Key, metre and tempo of an ABC score, written the way the plan writes them.

    The plan spells keys as "B♭ major" or "F# minor", gives the metre as its numerator and the
    tempo in quarter notes per minute. A header the plan has no spelling for is left out.
    """
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def validate_options(values: dict) -> dict:
    """Validate request controls before starting any model."""
    out = {
        "caption": str(values.get("caption") or "").strip(),
        "lyrics": str(values.get("lyrics") or "").strip(),
        "abc": bool(values.get("abc", True)),
        "music": bool(values.get("music", True)),
    }
    if not out["caption"] or len(out["caption"]) + len(out["lyrics"]) > 4096:
        raise ValueError("caption is required and combined text must fit 4096 characters")
    for name in ("duration", "max_duration"):
        value = values.get(name)
        if value is None or value == "":
            out[name] = None
            continue
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0.08:
            raise ValueError(f"{name} must be finite and at least 0.08")
        out[name] = min(seconds, MAX_DURATION_SECONDS)
    # A user can set a shorter ceiling for this song.
    if out["duration"] is not None and out["max_duration"] is not None:
        out["duration"] = min(out["duration"], out["max_duration"])
    bpm = values.get("bpm")
    out["bpm"] = None if bpm is None or bpm == "" else float(bpm)
    if out["bpm"] is not None and not 0.08 <= out["bpm"] <= 300:
        raise ValueError("bpm must be finite and between 0.08 and 300")
    for name in ("keyscale", "timesignature"):
        out[name] = str(values.get(name) or "").strip() or None
    seed = values.get("seed")
    # No seed, or a negative one (the page's default is -1), draws one here. The drawn value
    # is stored with the session, so the song can be reproduced from its saved inputs.
    out["seed"] = secrets.randbits(32) if seed is None or seed == "" or int(seed) < 0 else int(seed)
    out["redo"] = int(values.get("redo", 16))
    if out["redo"] not in (12, 16, 32):
        raise ValueError("redo must be 12, 16 or 32")
    out["sampler"] = values.get("sampler", "ab3")
    if out["sampler"] not in ("euler", "euler50", "euler16", "ab3"):
        raise ValueError("unknown sampler")
    # AB3 with 15 steps is 16 DiT forward passes, the evaluated recipe.
    raw_steps = float(values.get("steps") or default_steps(out["sampler"]))
    if not 1 <= raw_steps <= 100 or not raw_steps.is_integer():
        raise ValueError("DiT steps must be an integer from 1 to 100")
    out["steps"] = int(raw_steps)
    if values.get("flash_precision") in ("BF16", "8-bit", "4-bit", "FP8", "MXFP8"):
        out["flash_precision"] = values["flash_precision"]
    if values.get("fixed_window") is True:
        out["fixed_window"] = True
    # Streaming renders windows while the music tokens arrive; otherwise the whole song is
    # rendered once after the last token.
    out["streaming"] = values.get("streaming", True) not in (False, "false", "off", "0", 0)
    raw_cfg = values.get("cfg_scale")
    out["cfg_scale"] = 1.0 if raw_cfg in (None, "") else float(raw_cfg)  # evaluated: no guidance
    if not 1 <= out["cfg_scale"] <= 20:
        raise ValueError("DiT guidance scale must be between 1 and 20")
    out["sampling"] = validate_sampling(values)
    # A given musical score (ABC), for a cover: the language model writes its plan, then takes
    # this score in place of writing one, and goes on to the music tokens.
    score = str(values.get("score") or "").strip()
    if score:
        from .lm.stages import completed_abc_prefix

        complete = completed_abc_prefix(score + "\n")
        if not complete:
            raise ValueError("The musical score needs a K: header and at least one complete bar")
        out["score"] = complete
        out["abc"] = True
        # The plan is written before the score, with the score's key, metre and tempo as its
        # values, as given values are; values the request gives itself win.
        for name, value in score_metas(complete).items():
            if out.get(name) is None:
                out[name] = value
    # Concurrency: how many queued new songs may be generated at once (the language model
    # decodes them together); 1 makes them one after another.
    out["concurrency"] = int(values.get("concurrency") or 1)
    if not 1 <= out["concurrency"] <= 4:
        raise ValueError("Concurrency must be 1 to 4")
    out["score_batch"] = int(values.get("score_batch", 4))
    if out["score_batch"] not in (4, 8):
        raise ValueError("ABC render batch must be 4 or 8 bars")
    return out
