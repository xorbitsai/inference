"""Opt-in loaded vLLM P/D correctness probe on explicitly reserved GPUs.

Four logical TP/PP workers may be colocated on two devices. This validates
handoff and generation, not distributed throughput or memory scaling.
"""

import argparse
import asyncio
import json
import multiprocessing
import time
from pathlib import Path

import xoscar as xo
from xoscar.backends.allocate_strategy import ProcessIndex

from agent_cache_parallel_probe import ProbeTransferActor
from xinference.model.llm.vllm.xavier.transfer import TransferActor
from xinference.model.llm.xavier.block_tracker import BlockTracker


class PDProbeActor(ProbeTransferActor):
    def peers(self, addresses):
        self._world_addresses = addresses

    def transfer_evidence(self):
        runtime = getattr(self, "_gpu_transfer", None)
        return {
            rank: {
                "requests": len(endpoint._gpu_transfer.direct_requests),
                "metrics": dict(endpoint._gpu_transfer.metrics),
            }
            for rank, endpoint in getattr(runtime, "shards", {}).items()
        }


def actors(path):
    # Import by module name: this function itself runs in a multiprocessing
    # child, whose __mp_main__ classes cannot be resolved by xoscar workers.
    from xavier_pd_parallel_probe import PDProbeActor as Actor

    async def serve():
        pool = await xo.create_actor_pool(
            "nixl://127.0.0.1:0", n_process=2, subprocess_start_method="spawn"
        )
        async with pool:
            tracker = await xo.create_actor(
                BlockTracker, address=pool.external_address, uid="pd-probe-tracker"
            )
            refs = []
            for rank in (1, 2):
                refs.append(
                    await xo.create_actor(
                        Actor,
                        rank,
                        3,
                        pool.external_address,
                        "127.0.0.1",
                        0,
                        [pool.external_address] * 3,
                        address=pool.external_address,
                        uid=f"{TransferActor.default_uid()}-{rank}",
                        allocate_strategy=ProcessIndex(rank),
                    )
                )
            addresses = [pool.external_address, *(ref.address for ref in refs)]
            for ref in refs:
                await ref.peers(addresses)
            Path(path).write_text(
                json.dumps(
                    {
                        "addresses": addresses,
                        "tracker_address": tracker.address,
                        "tracker": "pd-probe-tracker",
                    }
                )
            )
            await asyncio.Event().wait()

    asyncio.run(serve())


async def exercise(args, info):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from xinference.model.llm.vllm.xavier.engine import XavierEngine

    engines = []
    try:
        for rank, role in ((1, "prefill"), (2, "decode")):
            xavier = dict(
                rank=rank,
                world_size=3,
                role=role,
                gpu_cache_bytes=0 if args.recurrent else 8 << 20,
                rank_address=info["addresses"][rank],
                block_tracker_address=info["tracker_address"],
                block_tracker_uid=info["tracker"],
            )
            extra = (
                dict(
                    language_model_only=True,
                    enable_prefix_caching=False,
                    mamba_cache_mode="none",
                    disable_hybrid_kv_cache_manager=False,
                )
                if args.recurrent
                else dict(enable_prefix_caching=True)
            )
            engine_args = AsyncEngineArgs(
                model=args.model_path,
                tensor_parallel_size=args.tp,
                pipeline_parallel_size=args.pp,
                distributed_executor_backend="mp",
                disable_custom_all_reduce=True,
                dtype="bfloat16" if args.recurrent else "float16",
                enforce_eager=True,
                kv_cache_memory_bytes=64 << 20,
                gpu_memory_utilization=0.05,
                max_model_len=512,
                max_num_batched_tokens=512,
                max_num_seqs=2,
                async_scheduling=False,
                **extra,
            )
            XavierEngine._patch_v1_engine_args(engine_args, xavier)
            config = engine_args.create_engine_config()
            config.parallel_config.assigned_physical_gpu_ids = [
                int(item) for item in args.placement.split(",")
            ]
            engines.append(AsyncLLM.from_vllm_config(config))
        tokenizer = engines[1].get_tokenizer()
        if asyncio.iscoroutine(tokenizer):
            tokenizer = await tokenizer
        tokens = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": " signal" * 230
                    + "\nWhich planet is the Red Planet? Reply with one word.",
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(tokens, "keys"):
            tokens = tokens["input_ids"]

        async def generate(engine, name, salt, transfer=None, max_tokens=16):
            params = SamplingParams(
                temperature=0,
                max_tokens=max_tokens,
                extra_args={"kv_transfer_params": transfer} if transfer else None,
            )
            output = None
            async for output in engine.generate(
                {"prompt_token_ids": list(tokens), "cache_salt": salt}, params, name
            ):
                pass
            assert output is not None
            return output

        # P also serves complete local generations without a remote-decode
        # flag. D deliberately requires valid handoff metadata on every request.
        baseline = await generate(engines[0], "baseline", "baseline")
        source = await generate(
            engines[0], "source", "pd", {"do_remote_decode": True}, max_tokens=1
        )
        transfer = source.kv_transfer_params
        assert transfer and transfer["xavier_direct"]["ticket"], transfer
        target = await generate(engines[1], "target", "pd", transfer)
        refs = [
            await xo.actor_ref(
                address=info["addresses"][rank],
                uid=f"{TransferActor.default_uid()}-{rank}",
            )
            for rank in (1, 2)
        ]
        for _ in range(100):
            evidence = [await ref.transfer_evidence() for ref in refs]
            if all(
                len(part) == args.tp * args.pp
                and all(row["requests"] == 0 for row in part.values())
                for part in evidence
            ):
                break
            await asyncio.sleep(0.05)
        result = dict(
            tp=args.tp,
            pp=args.pp,
            recurrent=args.recurrent,
            text=target.outputs[0].text,
            baseline_cached_tokens=baseline.num_cached_tokens,
            pd_cached_tokens=target.num_cached_tokens,
            source_cached_tokens=source.num_cached_tokens,
            remote_prefill_cached_tokens=transfer.get("remote_prefill_cached_tokens"),
            prompt_tokens=len(tokens),
            token_ids_equal=target.outputs[0].token_ids
            == baseline.outputs[0].token_ids,
            rank_evidence=evidence,
        )
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        assert result["token_ids_equal"], result
        # vLLM 0.34 deliberately reports the P-side cache hit count on D,
        # excluding imported P/D KV. A cold P therefore correctly reports zero.
        assert baseline.num_cached_tokens == 0, result
        assert (
            target.num_cached_tokens == transfer["remote_prefill_cached_tokens"]
        ), result
        assert all(
            len(part) == args.tp * args.pp
            and all(row["requests"] == 0 for row in part.values())
            for part in evidence
        ), result
        assert all(
            row["metrics"]["wire_bytes"] > 0 for row in evidence[0].values()
        ), result
        assert all(
            row["metrics"]["gpu_batches"] > 0 for row in evidence[1].values()
        ), result
    finally:
        for engine in reversed(engines):
            engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--placement", default="0,1,0,1")
    parser.add_argument("--recurrent", action="store_true")
    args = parser.parse_args()
    path = args.output + ".actors.json"
    Path(path).unlink(missing_ok=True)
    process = multiprocessing.get_context("spawn").Process(target=actors, args=(path,))
    process.start()
    try:
        deadline = time.monotonic() + 60
        while not Path(path).exists():
            if not process.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("P/D probe actors did not start")
            time.sleep(0.1)
        asyncio.run(exercise(args, json.loads(Path(path).read_text())))
    finally:
        process.terminate()
        process.join(15)
        if process.is_alive():
            process.kill()
            process.join()
