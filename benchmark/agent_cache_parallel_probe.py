"""Opt-in CUDA probe for scheduler lifecycle hints with tensor/pipeline ranks.

Run from a checkout with its benchmark directory on PYTHONPATH. A colocated
placement such as 0,1,0,1 tests four ranks on two GPUs; it does not measure
four-GPU scaling or add same-card placement to Xinference's launcher.
"""

import argparse
import asyncio
import json
import multiprocessing
import tempfile
import time
from pathlib import Path

import xoscar as xo

from xinference.model.llm.vllm.xavier.transfer import TransferActor
from xinference.model.llm.vllm.xavier.v1_connector import XavierConnector
from xinference.model.llm.xavier.block_tracker import BlockTracker
from xinference.model.llm.xavier.cache_lifecycle import CACHE_SESSION_ARG


class ProbeConnector(XavierConnector):
    def _order_snapshot_sessions(self):
        policy = self._session_cache
        original = policy.order

        def record(pool, phases, *, queried=None):
            moved = original(pool, phases, queried=queried)
            row = {
                "type": "retention",
                "shards": self._snapshot_shards,
                "phases": phases,
                "sessions": list(policy.chains),
                "blocks": policy.block_count,
                "moved": moved,
                "free": pool.get_num_free_blocks(),
            }
            with Path(self._xavier_config["probe_trace_path"]).open(
                "a", encoding="utf-8"
            ) as out:
                out.write(json.dumps(row) + "\n")
            return moved

        policy.order = record
        try:
            super()._order_snapshot_sessions()
        finally:
            policy.order = original


class ProbeTransferActor(TransferActor):
    async def __post_create__(self):
        # One replica exercises real local snapshots and scheduler retention;
        # it has no remote Gloo peer. Keep normal schema/staging/publication.
        pass

    def evidence(self):
        runtime = getattr(self, "_gpu_transfer", None)
        return {
            "registered_shards": sorted(self._kv_schema_shards_v1),
            "expected_shards": self._kv_schema_num_shards_v1,
            "schema_layers": len((self._kv_schema_v1 or (0, {}))[1]),
            "leases": len(getattr(self._snapshot_store, "leases", {})),
            "stored_blocks": len(getattr(self._snapshot_store, "blocks", {})),
            "gpu_ranks": {
                rank: len(endpoint._gpu_transfer.direct_requests)
                for rank, endpoint in getattr(runtime, "shards", {}).items()
            },
        }


def actors(info_path, gpu=False):
    async def serve():
        pool = await xo.create_actor_pool(
            "nixl://127.0.0.1:0" if gpu else "127.0.0.1", n_process=0
        )
        async with pool:
            address = pool.external_address
            tracker = await xo.create_actor(
                BlockTracker, address=address, uid="probe-tracker"
            )
            await xo.create_actor(
                ProbeTransferActor,
                1,
                2,
                address,
                "127.0.0.1",
                0,
                [address, address],
                address=address,
                uid=f"{TransferActor.default_uid()}-1",
            )
            ready = Path(info_path)
            pending = ready.with_suffix(".tmp")
            pending.write_text(
                json.dumps(
                    {
                        "address": address,
                        "tracker": (
                            tracker.uid.decode()
                            if isinstance(tracker.uid, bytes)
                            else tracker.uid
                        ),
                    }
                )
            )
            pending.replace(ready)
            await asyncio.Event().wait()

    asyncio.run(serve())


async def exercise(args, info, trace_path: Path):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from xinference.model.llm.vllm.core import VLLMModel
    from xinference.model.llm.vllm.xavier.engine import XavierEngine

    tracker = await xo.actor_ref(address=info["address"], uid=info["tracker"])
    transfer = await xo.actor_ref(
        address=info["address"], uid=f"{TransferActor.default_uid()}-1"
    )
    xavier = {
        "rank": 1,
        "world_size": 2,
        "role": "hybrid",
        "rank_address": info["address"],
        "block_tracker_address": info["address"],
        "block_tracker_uid": info["tracker"],
        "probe_trace_path": str(trace_path),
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
        gpu_memory_utilization=0.05,
        kv_cache_memory_bytes=16 << 20,
        max_model_len=512,
        max_num_batched_tokens=128,
        max_num_seqs=1,
        async_scheduling=False,
        max_num_inflight_kv_loads=1,
    )
    XavierEngine._patch_v1_engine_args(engine_args, xavier)
    engine_args.kv_transfer_config.kv_connector = "ProbeConnector"
    engine_args.kv_transfer_config.kv_connector_module_path = (
        "agent_cache_parallel_probe"
    )
    config = engine_args.create_engine_config()
    if args.placement:
        config.parallel_config.assigned_physical_gpu_ids = [
            int(i) for i in args.placement.split(",")
        ]
    engine = AsyncLLM.from_vllm_config(config)
    results = []
    try:
        model = object.__new__(VLLMModel)
        model._engine = engine
        model._xavier_config = xavier
        model._model_config = {"enable_prefix_caching": True}
        assert model.supports_agent_cache_lifecycle()
        tokenizer = engine.get_tokenizer()
        if asyncio.iscoroutine(tokenizer):
            tokenizer = await tokenizer
        text = (
            " signal" * 230
            + "\nWhich planet is known as the Red Planet? Reply with one word only."
        )
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(tokens, "keys"):
            tokens = tokens["input_ids"]
        session = {
            "id": "parallel-agent",
            "revision": 0,
            "phase": "active",
            "scope": "probe",
        }

        async def generate(label, prompt, tag=None, salt="parallel-agent-probe"):
            params = SamplingParams(temperature=0, max_tokens=16)
            if tag:
                params.extra_args = {CACHE_SESSION_ARG: tag}
            output = None
            async for output in engine.generate(
                {"prompt_token_ids": prompt, "cache_salt": salt},
                params,
                request_id=label,
            ):
                pass
            assert output is not None and output.finished
            results.append(
                {
                    "phase": label,
                    "cached_tokens": output.num_cached_tokens,
                    "text": output.outputs[0].text,
                }
            )

        pressure = tokenizer.apply_chat_template(
            [{"role": "user", "content": " unrelated" * 200 + "\nSay hello."}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(pressure, "keys"):
            pressure = pressure["input_ids"]
        intervening = tokenizer.apply_chat_template(
            [{"role": "user", "content": " background" * 200 + "\nSay hello."}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(intervening, "keys"):
            intervening = intervening["input_ids"]
        # Same engine and work size, first without lifecycle metadata.
        await generate("baseline-cold", tokens, salt="baseline")
        await generate("baseline-intervening", intervening, salt="baseline-pressure")
        await asyncio.sleep(0.15)
        await generate("baseline-pressure", pressure, salt="baseline-pressure")
        await generate("baseline-resume", tokens, salt="baseline")
        await asyncio.sleep(0.5)
        await engine.reset_prefix_cache()
        assert await tracker.update_cache_session(session)
        await generate("cold", tokens, session)
        assert await tracker.update_cache_session(
            {**session, "revision": 1, "phase": "waiting"}
        )
        await generate("intervening", intervening)
        await asyncio.sleep(0.15)
        await generate("pressure", pressure)
        assert await tracker.update_cache_session(
            {**session, "revision": 2, "phase": "active"}
        )
        await generate("resume", tokens, {**session, "revision": 2})
        assert await tracker.update_cache_session(
            {**session, "revision": 3, "phase": "finished"}
        )
        assert not await tracker.update_cache_session(
            {**session, "revision": 1, "phase": "waiting"}
        )
        await asyncio.sleep(0.15)
        await generate("finished", pressure)
        await generate("isolated", tokens, salt="another-organization")
        evidence = await transfer.evidence()
        # A single native replica keeps its local KV. There are no snapshot
        # consumers, so this probe verifies logical ranks via the scheduler trace.
        assert not evidence["registered_shards"], evidence
        by_phase = {row["phase"]: row for row in results}
        assert (
            len(
                {
                    by_phase[p]["text"]
                    for p in (
                        "baseline-cold",
                        "baseline-resume",
                        "cold",
                        "resume",
                        "isolated",
                    )
                }
            )
            == 1
        ), results
        assert all(
            by_phase[p]["cached_tokens"] == 0
            for p in ("baseline-cold", "cold", "isolated")
        ), results
        assert by_phase["resume"]["cached_tokens"] > 0, results
        assert (
            by_phase["resume"]["cached_tokens"]
            >= by_phase["baseline-resume"]["cached_tokens"]
        ), results
        trace = [
            json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()
        ]
        assert any(
            row["moved"] > 0 and row["shards"] == args.tp * args.pp for row in trace
        ), trace
        assert any(
            not row["sessions"] and "finished" in row["phases"].values()
            for row in trace
        ), trace
        result = {
            "tp": args.tp,
            "pp": args.pp,
            "placement": args.placement,
            "capability": True,
            "requests": results,
            "rank_evidence": evidence,
            "retention_observations": len(trace),
            "prompt_tokens": len(tokens),
        }
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--placement", default="0,1,0,1")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="xavier-agent-cache-") as run_dir:
        run_path = Path(run_dir)
        info_path = run_path / "actors.json"
        trace_path = run_path / "retention.jsonl"
        trace_path.touch()
        process = context.Process(target=actors, args=(info_path,))
        process.start()
        try:
            deadline = time.monotonic() + 30
            while not info_path.exists():
                if not process.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Probe actor pool did not start")
                time.sleep(0.1)
            asyncio.run(exercise(args, json.loads(info_path.read_text()), trace_path))
        finally:
            process.terminate()
            process.join(15)
            if process.is_alive():
                process.kill()
                process.join()


if __name__ == "__main__":
    main()
