"""Optional HTTP-only chat comparison. One serial pair per prompt and load level."""

from __future__ import annotations

import asyncio
import inspect
import threading

CONSISTENCY_RUNNER = "kvretrace"
# Use IDs in persisted configurations. These are the public Qwen3 test prompts.
PROMPTS = {
    "addition": "What is 39 + 40? Reply with just the integer.",
    "bicycle": "Describe five surprising uses for a bicycle.",
    "water": (
        "Explain how to measure exactly four liters using an empty three-liter jug "
        "and a five-liter jug. Give a table of every step and verify it."
    ),
    "zh-summary": "用三句话解释为什么看见闪电以后，通常要等一会儿才听到雷声。",
    "extract": (
        "Return only the invoice identifier in this line. Input: site 52, invoice "
        "PX-7048, total 82.55, paid. Output only its identifier."
    ),
    "sequence": (
        "Write a short Python function that removes repeated items from a list of "
        "integers while preserving their original order."
    ),
}


def load_client():
    """Validate the call without sending a probe or retrying a live request."""
    try:
        from kvretrace import __version__, inspect_service

        signature = inspect.signature(inspect_service)
        options = dict(
            concurrency=[1, 2], api_key=None, max_tokens=64, include_text=False
        )
        keywords = {
            name
            for name, param in signature.parameters.items()
            if param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)
        }
        cooperative = "cancel_event" in keywords
        if cooperative:
            options["cancel_event"] = None
        elif __version__ != "0.4.0" or not options.keys() <= keywords:
            raise ImportError
        signature.bind("endpoint", "model", [], **options)
    except (ImportError, TypeError, ValueError):
        raise ImportError(
            "Install a compatible KV Retrace build on the benchmark host (tested with 0.4.0)"
        ) from None
    return __version__, inspect_service, cooperative


def consistency_defaults(data: dict) -> dict:
    """Use one progress unit per case. Bound fan-out independently of serving tests."""
    values = {
        "case_ids": list(PROMPTS),
        "concurrency": [2, 4],
        "output_tokens": 64,
        **data,
    }
    cases = values["case_ids"]
    if (
        not isinstance(cases, list)
        or not 1 <= len(cases) <= len(PROMPTS)
        or any(not isinstance(k, str) or k not in PROMPTS for k in cases)
        or len(set(cases)) != len(cases)
    ):
        raise ValueError("Select unique public consistency case IDs")
    # Keep config reloadable while rejecting settings that would silently be ignored.
    for key, value in {
        "requests": len(cases),
        "warmup": 0,
        "input_tokens": 256,
        "seed": 42,
    }.items():
        if key in data and (type(data[key]) is not int or data[key] != value):
            raise ValueError(f"{key} is fixed for the consistency runner")
        values[key] = value
    return values


def _record(stage, case):
    control = case["control"]
    waves = case["waves"]
    outputs = waves[0]["outputs"] if waves else []
    replies = [case["reference"]]
    if "error" not in case["reference"]:
        replies.append(control)
    replies.extend(outputs)
    for reply in replies:
        error = reply.get("error")
        if error:
            for status in (401, 403):
                if error == f"Generation failed with HTTP {status}":
                    raise RuntimeError(
                        f"Benchmark authorization failed (HTTP {status}); "
                        "the current concurrency point was discarded"
                    )
            stage["failed"] += 1
        else:
            stage["successful"] += 1

    baseline = control["status"]
    detail = {
        "case_id": case["id"],
        "baseline": baseline,
        "comparisons": 0,
        "changed": 0,
        "first_char": None,
        "first_token": None,
    }
    stage["cases"].append(detail)
    if baseline != "matched":
        stage["unstable"] += int(baseline == "unstable")
        stage["skipped_cases"] += 1
        if baseline == "error":
            raise RuntimeError("A serial control request failed")
        return

    wave = waves[0]
    if all(row["status"] == "error" for row in outputs):
        raise RuntimeError("All requests in a concurrent group failed")
    detail["client_peak"] = wave["client_peak"]
    partial = wave["client_peak"] < wave["concurrency"]
    stage["partial_overlap"] += int(partial)
    for slot, reply in enumerate(outputs, 1):
        state = reply["status"]
        if state in ("matched", "changed"):
            stage["comparisons"] += 1
            stage[state] += 1
            detail["comparisons"] += 1
            detail["changed"] += int(state == "changed")
            for field in ("first_char", "first_token"):
                pos = reply.get(field)
                if pos is not None and (detail[field] is None or pos < detail[field]):
                    detail[field] = pos
            if "length" in (case["reference"]["finish_reason"], reply["finish_reason"]):
                stage["capped_pairs"] += 1
        elif state == "inconclusive":
            stage["inconclusive"] += 1
        # Strict allowlist for exports. Native IDs are never inferred from text.
        stage["raw_requests"].append(
            {
                "case_id": case["id"],
                "slot": slot,
                "client_peak": wave["client_peak"],
                "status": state,
                "scope": reply.get("scope"),
                "first_char": reply.get("first_char"),
                "first_token": reply.get("first_token"),
                "reference_finish": case["reference"]["finish_reason"],
                "finish_reason": reply.get("finish_reason"),
            }
        )


def _summary(stage: dict) -> str:
    """Show the comparison in job history without logging prompts or replies."""
    count = stage["comparisons"]
    parts = [
        f'{stage["concurrency"]} clients',
        (
            f'{stage["changed"]}/{count} replies changed'
            if count
            else "no comparable replies"
        ),
    ]
    changes = [
        (case["first_char"], case["case_id"])
        for case in stage["cases"]
        if case["first_char"] is not None
    ]
    if changes:
        position, case_id = min(changes)
        parts.append(f"earliest difference in {case_id} at character {position}")
    for metric, label in (
        ("capped_pairs", "capped pairs"),
        ("skipped_cases", "skipped cases"),
        ("unstable", "unstable baselines"),
        ("failed", "failed requests"),
        ("inconclusive", "inconclusive comparisons"),
        ("partial_overlap", "partial overlap groups"),
    ):
        if stage[metric]:
            noun = label.removesuffix("s") if stage[metric] == 1 else label
            parts.append(f"{stage[metric]} {noun}")
    return " | ".join(parts)


class ConsistencyRunner:
    def __init__(self, *, managed_process: bool = False):
        self._managed_process = managed_process
        self._task = None
        self._cancel = None

    def capabilities(self):
        return {
            "name": CONSISTENCY_RUNNER,
            "version": "1",
            "metrics_version": "1",
            "load_modes": ["concurrency"],
            "datasets": ["public-chat-v1"],
            "metrics": [
                "comparisons",
                "changed",
                "matched",
                "unstable",
                "inconclusive",
            ],
        }

    async def cancel(self):
        if self._task is not None:
            self._cancel.set()
            self._task.cancel()

    async def run(self, payload, emit):
        version, inspect_service, cooperative = load_client()
        # Cancelling a thread's awaiter cannot prevent subsequent HTTP requests.
        # For 0.4.0, stop() terminates and waits for the entire benchmark child.
        if not cooperative and not self._managed_process:
            raise ImportError("In-process checks require KV Retrace with cancel_event")
        if self._task is not None:
            raise RuntimeError("A consistency test is already running")

        self._task = asyncio.current_task()
        self._cancel = threading.Event()
        cancellation = {"cancel_event": self._cancel} if cooperative else {}
        try:
            cfg = payload["config"]
            endpoint = payload["endpoint"].rstrip("/") + "/v1"
            for index, level in enumerate(cfg["concurrency"]):
                stage = {
                    "concurrency": level,
                    "kvretrace_version": version,
                    "successful": 0,
                    "failed": 0,
                    "unstable": 0,
                    "skipped_cases": 0,
                    "inconclusive": 0,
                    "comparisons": 0,
                    "changed": 0,
                    "matched": 0,
                    "capped_pairs": 0,
                    "partial_overlap": 0,
                    "cases": [],
                    "raw_requests": [],
                }
                for done, key in enumerate(cfg["case_ids"], 1):
                    try:
                        report = await asyncio.to_thread(
                            inspect_service,
                            endpoint,
                            cfg["model_uid"],
                            [{"id": key, "prompt": PROMPTS[key]}],
                            concurrency=[1, level],
                            api_key=payload.get("token") or None,
                            max_tokens=cfg["output_tokens"],
                            include_text=False,
                            **cancellation,
                        )
                    except Exception:
                        # The benchmark process mirrors exceptions to stdout and stderr.
                        raise RuntimeError("Consistency check failed") from None
                    (case,) = report["cases"]
                    if case["id"] != key:
                        raise RuntimeError(
                            "Consistency result has an unexpected case ID"
                        )
                    _record(stage, case)
                    emit({"type": "progress", "stage": index, "completed": done})
                emit({"type": "log", "message": _summary(stage)})
                emit({"type": "stage", "result": stage})
                if stage["failed"] and not stage["comparisons"]:
                    raise RuntimeError("No comparable replies after request failures")
        finally:
            self._cancel.set()
            self._cancel = None
            self._task = None
