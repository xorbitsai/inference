"""Opt-in loaded-model probe for hybrid TP/PP resident prefix publication."""

import argparse
import asyncio
import json
import logging
import multiprocessing
import time
from pathlib import Path

import xoscar as xo

from agent_cache_parallel_probe import actors
from xinference.model.llm.vllm.xavier.hybrid_gpu import XavierHybridGPUConnector


class ProbeHybridConnector(XavierHybridGPUConnector):
    def __init__(self, *args, **kwargs):
        logger = logging.getLogger("xinference.model.llm.vllm.xavier.hybrid_gpu")
        logger.setLevel(logging.DEBUG)
        logger.addHandler(logging.StreamHandler())
        super().__init__(*args, **kwargs)

    def _publish_checkpoint(self, request, groups, tokens, *, partial=False):
        print(
            json.dumps(
                {
                    "checkpoint": tokens,
                    "block_size": self._block_size,
                    "partial": partial,
                    "recurrent": sorted(self._recurrent_groups),
                    "groups": [
                        [
                            {"id": block.block_id, "null": block.is_null}
                            for block in group
                        ]
                        for group in groups
                    ],
                }
            ),
            flush=True,
        )
        result = super()._publish_checkpoint(request, groups, tokens, partial=partial)
        print(json.dumps({"offers": len(self._offers)}), flush=True)
        return result


async def exercise(args, info):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from xinference.model.llm.vllm.xavier.engine import XavierEngine
    from xinference.model.llm.vllm.xavier.transfer import TransferActor

    xavier = {
        "rank": 1,
        "world_size": 2,
        "role": "hybrid",
        "gpu_cache_bytes": 0,
        "rank_address": info["address"],
        "block_tracker_address": info["address"],
        "block_tracker_uid": info["tracker"],
    }
    engine_args = AsyncEngineArgs(
        model=args.model_path,
        tensor_parallel_size=args.tp,
        pipeline_parallel_size=args.pp,
        distributed_executor_backend="mp",
        disable_custom_all_reduce=True,
        dtype="float16",
        enforce_eager=True,
        enable_prefix_caching=True,
        language_model_only=True,
        kv_cache_memory_bytes=args.kv_mb << 20,
        gpu_memory_utilization=0.05,
        max_model_len=1024,
        max_num_batched_tokens=128,
        max_num_seqs=1,
        async_scheduling=False,
    )
    XavierEngine._patch_v1_engine_args(engine_args, xavier)
    engine_args.kv_transfer_config.kv_connector = "ProbeHybridConnector"
    engine_args.kv_transfer_config.kv_connector_module_path = (
        "xavier_hybrid_parallel_probe"
    )
    config = engine_args.create_engine_config()
    config.parallel_config.assigned_physical_gpu_ids = [
        int(item) for item in args.placement.split(",")
    ]
    engine = AsyncLLM.from_vllm_config(config)
    try:
        tokenizer = engine.get_tokenizer()
        if asyncio.iscoroutine(tokenizer):
            tokenizer = await tokenizer
        tokens = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": " signal" * 750
                    + "\nWhich planet is the Red Planet? Reply with one word.",
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(tokens, "keys"):
            tokens = tokens["input_ids"]
        results = []
        for label in ("cold", "warm"):
            output = None
            async for output in engine.generate(
                {"prompt_token_ids": tokens, "cache_salt": "hybrid-parallel"},
                SamplingParams(temperature=0, max_tokens=16),
                label,
            ):
                pass
            results.append(
                {
                    "request": label,
                    "text": output.outputs[0].text,
                    "cached_tokens": output.num_cached_tokens,
                }
            )
        transfer = await xo.actor_ref(
            address=info["address"], uid=f"{TransferActor.default_uid()}-1"
        )
        evidence = await transfer.evidence()
        print(json.dumps({"requests": results, "rank_evidence": evidence}), flush=True)
        assert set(evidence["gpu_ranks"]) == set(range(args.tp * args.pp)), evidence
        assert all(evidence["gpu_ranks"].values()), evidence
        assert results[0]["text"] == results[1]["text"], results
        assert results[1]["cached_tokens"] > 0, results
        result = {
            "tp": args.tp,
            "pp": args.pp,
            "requests": results,
            "rank_evidence": evidence,
        }
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--placement", default="0,1,0,1")
    parser.add_argument("--kv-mb", type=int, default=64)
    args = parser.parse_args()
    info_path = args.output + ".actors.json"
    Path(info_path).unlink(missing_ok=True)
    process = multiprocessing.get_context("spawn").Process(
        target=actors, args=(info_path, True)
    )
    process.start()
    try:
        deadline = time.monotonic() + 30
        while not Path(info_path).exists():
            if not process.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Actor pool did not start")
            time.sleep(0.1)
        asyncio.run(exercise(args, json.loads(Path(info_path).read_text())))
    finally:
        process.terminate()
        process.join(15)
        if process.is_alive():
            process.kill()
            process.join()
