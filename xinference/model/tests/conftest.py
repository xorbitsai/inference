# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
import time
from types import SimpleNamespace

import pytest


@pytest.fixture
def recovery_clock(monkeypatch):
    """Advance the sampler, pressure reader and gate without changing asyncio time."""
    from .. import vllm_load
    from ..llm import prefill
    from ..llm.vllm import core

    clock = SimpleNamespace(now=10.0, **vars(time))
    clock.monotonic = lambda: clock.now
    for module in (vllm_load, core, prefill):
        monkeypatch.setattr(module, "time", clock)
    return clock
