# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Common model identity and token boundaries for cross-engine GPU PD."""

import hashlib
import json
from pathlib import Path

from ....cache_isolation import cache_scope
from ....constants import XINFERENCE_CACHE_DIR
from .contract import KVCacheContract, fingerprint_files, fingerprint_metadata


def prompt_digest(tokens: list[int], cache_salt: str | None = None) -> str:
    scope = cache_scope(cache_salt)
    value = json.dumps(tokens).encode()
    if scope is not None:
        value = b"xavier-salted-prompt-v1\0" + bytes.fromhex(scope) + value
    return hashlib.sha256(value).hexdigest()


def validate_handoff_scope(handoff: dict, cache_salt: str | None = None) -> None:
    if handoff.get("cache_scope") != cache_scope(cache_salt):
        raise ValueError("Xavier PD cache scope mismatch")


def build_pd_contract(
    model_path: str,
    context_length: int | None = None,
    *,
    logical_dtype: str = "float16",
) -> KVCacheContract:
    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    if (
        config.get("model_type") not in ("qwen2", "qwen3", "llama")
        or config.get("use_sliding_window")
        or config.get("vision_config")
        or config.get("quantization_config")
        or config.get("quantization")
        or config.get("auto_map")
        or any(kind != "full_attention" for kind in (config.get("layer_types") or []))
    ):
        raise ValueError(
            "Cross-engine Xavier PD requires full-attention Qwen2, Qwen3 or Llama text weights"
        )
    return build_text_contract(path, config, context_length, logical_dtype)


def build_text_contract(
    path: Path,
    config: dict,
    context_length: int | None,
    logical_dtype: str,
    *,
    feature: str = "Cross-engine Xavier PD",
) -> KVCacheContract:
    """Fingerprint local assets after the caller has checked the engine layout."""
    weights = sorted(path.glob("*.safetensors")) or sorted(
        path.glob("pytorch_model*.bin")
    )
    tokenizer = [
        path / name
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "spiece.model",
        )
        if (path / name).is_file()
    ]
    if not weights or not any(
        file.name in ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")
        for file in tokenizer
    ):
        raise ValueError(f"{feature} requires local weights and tokenizer assets")
    return KVCacheContract(
        weights_fingerprint=fingerprint_files(
            {file.name: file for file in weights},
            cache_dir=Path(XINFERENCE_CACHE_DIR) / "xavier-fingerprints",
        ),
        tokenizer_fingerprint=fingerprint_files(
            {file.name: file for file in tokenizer}
        ),
        attention_fingerprint=fingerprint_metadata(config),
        position_fingerprint=fingerprint_metadata(
            {
                "config": config,
                "context_length": context_length
                or config.get("max_position_embeddings"),
            }
        ),
        num_layers=config["num_hidden_layers"],
        num_kv_heads=(
            config["num_attention_heads"]
            if config.get("num_key_value_heads") is None
            else config["num_key_value_heads"]
        ),
        head_dim=(
            config["hidden_size"] // config["num_attention_heads"]
            if config.get("head_dim") is None
            else config["head_dim"]
        ),
        block_size=64,
        logical_dtype=logical_dtype,
    )


async def prepare_pd_request(
    cache_config: dict, tokens: list[int], params: dict, cache_salt: str | None = None
) -> None:
    """Reject incompatible rooms in the API process before entering EngineCore."""
    import asyncio

    import xoscar as xo

    from ..sglang.xavier.settings import transfer_timeout

    if cache_config["role"] == "decode" and len(tokens) < 2:
        raise ValueError("Cross-engine vLLM decode requires at least two prompt tokens")
    handoff = params.get("sglang_xavier")
    mode = "host" if cache_config.get("host_handoff") else "gpu"
    if not isinstance(handoff, dict) or handoff.get("mode") != mode:
        raise ValueError("Missing cross-engine Xavier handoff room")
    validate_handoff_scope(handoff, cache_salt)
    digest = prompt_digest(tokens, cache_salt)
    directory = await xo.actor_ref(
        address=cache_config["address"], uid=cache_config["uid"]
    )
    from .parallel import ParallelKV

    plan = ParallelKV(*cache_config.get("parallel_contract", (1, 1)))
    contract = KVCacheContract.from_dict(cache_config["contract"])
    arguments = (
        handoff["room"],
        plan.namespace(contract),
        digest,
        cache_config["role"],
        cache_config["rank"],
    )
    call = (
        directory.prepare_parallel(
            *arguments,
            (plan.tp, plan.pp),
            timeout=transfer_timeout(),
            prompt_tokens=len(tokens),
        )
        if plan.size > 1
        else directory.prepare(
            *arguments, timeout=transfer_timeout(), prompt_tokens=len(tokens)
        )
    )
    await asyncio.wait_for(call, timeout=transfer_timeout())
    params["xavier_prompt_digest"] = digest
