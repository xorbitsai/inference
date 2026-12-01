# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Observe current serving limits without changing compatibility responses."""

import asyncio
from typing import Any, Dict

import xoscar as xo

from ..model.llm.context_length import normalize_runtime_positive_int
from .worker_registry import call_worker_route


async def get_model_runtime_info(
    supervisor: Any, model_uid: str, *, require_assistant_admission: bool = False
) -> Dict[str, Any]:
    replica_uids = supervisor._iter_active_replica_model_uids(model_uid)

    async def probe(replica_uid: str) -> tuple[int | None, bool | None]:
        async def read():
            worker = supervisor._replica_model_uid_to_worker.get(replica_uid)
            if isinstance(worker, (list, tuple)):
                worker = worker[0] if worker else None
            if worker is None:
                return None, None
            model = await call_worker_route(
                supervisor, replica_uid, worker, "get_model", model_uid=replica_uid
            )
            if not require_assistant_admission:
                return await model.get_runtime_context_length(), None
            try:
                return await model.get_assistant_runtime_context_length(), True
            except AttributeError:
                # A retained serving process can predate assistant chat admission.
                return None, False

        try:
            value, assistant_admission = await xo.wait_for(read(), timeout=3)
            length = normalize_runtime_positive_int(value)
        except Exception:
            # Loading/reloading, older workers, and unsupported engines have
            # no confirmed value. Never substitute the model family's limit.
            length, assistant_admission = None, None
        return length, assistant_admission

    probes = await asyncio.gather(*(probe(uid) for uid in replica_uids))
    lengths = [length for length, _ in probes if length is not None]
    topology_unchanged = replica_uids == supervisor._iter_active_replica_model_uids(
        model_uid
    )
    result = {
        "model_uid": model_uid,
        "runtime_context_length": (
            min(lengths)
            if lengths and len(lengths) == len(probes) and topology_unchanged
            else None
        ),
        "replicas": [
            {"replica_uid": uid, "runtime_context_length": length}
            for uid, (length, _) in zip(replica_uids, probes)
        ],
    }
    if require_assistant_admission:
        result["assistant_admission_verified"] = (
            bool(probes)
            and topology_unchanged
            and all(supported is True for _, supported in probes)
        )
        if any(supported is False for _, supported in probes):
            result["assistant_admission_unsupported"] = True
    return result
