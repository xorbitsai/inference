# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Service tiers: online (``default``) and low-priority ``flex`` / ``batch``."""

import json
from contextvars import ContextVar
from typing import Any, Dict, Optional

SERVICE_TIER_FIELD = "service_tier"
TIER_DEFAULT = "default"
TIER_FLEX = "flex"
TIER_BATCH = "batch"

INVALID_SERVICE_TIER_CODE = "invalid_service_tier"
MODEL_AT_CAPACITY_CODE = "model_at_capacity"
PREEMPTED_CODE = "preempted"
ERROR_CODE_HEADER = "X-Xinference-Error-Code"
INVALID_SERVICE_TIER = (
    "service_tier must be one of 'auto', 'default', 'flex' or 'batch'"
)

# Internal priority class: lower is served first.
TIER_RANK: Dict[str, int] = {TIER_DEFAULT: 0, TIER_FLEX: 1, TIER_BATCH: 2}
# Engine priority (lower first) at the bottom of the accepted range, so it sits
# behind any online priority callers use in practice.
TIER_ENGINE_PRIORITY: Dict[str, int] = {TIER_FLEX: 9999, TIER_BATCH: 10000}


# Set by the model actor for the duration of a request so engine-level queues
# (such as the vLLM prefill admission) can order waiters by tier.
current_service_tier: ContextVar[str] = ContextVar(
    "current_service_tier", default=TIER_DEFAULT
)


class InvalidServiceTierError(ValueError):
    def __init__(self) -> None:
        super().__init__(INVALID_SERVICE_TIER)


def parse_service_tier(value: Any) -> str:
    """Normalize a request ``service_tier`` to ``default``, ``flex`` or ``batch``.

    ``None`` and ``auto`` mean online. Anything else raises
    :class:`InvalidServiceTierError`.
    """
    if value is None:
        return TIER_DEFAULT
    if isinstance(value, str):
        if value in ("auto", TIER_DEFAULT):
            return TIER_DEFAULT
        if value in (TIER_FLEX, TIER_BATCH):
            return value
    raise InvalidServiceTierError()


def is_low_priority_tier(tier: Optional[str]) -> bool:
    return tier in TIER_ENGINE_PRIORITY


def echo_service_tier(body: Any, tier: str) -> Any:
    """Return a JSON body (bytes, str or dict) with ``service_tier`` echoed.

    Bodies that are not JSON objects are returned unchanged.
    """
    try:
        if isinstance(body, dict):
            return {**body, SERVICE_TIER_FIELD: tier}
        data = json.loads(body)
    except (TypeError, ValueError):
        return body
    if not isinstance(data, dict):
        return body
    data[SERVICE_TIER_FIELD] = tier
    return json.dumps(data, ensure_ascii=False)
