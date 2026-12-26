# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""vLLM-specific adaptive chunk configuration."""


def configure_chunks(config: dict, engine_args: type) -> None:
    """Keep explicitly requested values. Adapt only when supported natively."""
    import inspect

    params = inspect.signature(engine_args).parameters
    if config.get("enable_chunked_prefill") is False:
        return
    if "long_prefill_token_threshold" not in params:
        return
    if "long_prefill_token_threshold_adaptive" not in params:
        return
    # The engine chooses its batch budget and whether it can chunk this
    # model. Avoid a fixed cap on versions without the adaptive scheduler.
    if config.get("long_prefill_token_threshold_adaptive") is False:
        return
    if config.setdefault("long_prefill_token_threshold", 2048):
        config.setdefault("long_prefill_token_threshold_adaptive", True)
