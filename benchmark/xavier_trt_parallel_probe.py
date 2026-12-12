"""Opt-in TRT-LLM MPI P/D probe with both replicas on reserved GPUs."""

import argparse
import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import xoscar as xo

from xinference.model.llm.sglang.xavier.directory import XavierPDDirectory
from xinference.model.llm.trt_llm.tests.test_pd_gpu import SCRIPT


async def exercise(args):
    root = Path(args.output)
    # Claim a fresh run directory before starting actors or GPU processes.
    root.mkdir(parents=True)
    script = SCRIPT.replace(
        "import asyncio\n", "import asyncio\nimport xoscar as xo\n", 1
    )
    script = script.replace(
        "config = dict(max_seq_len=1024",
        "config = dict(tensor_parallel_size=args['tp'], pipeline_parallel_size=args['pp'], max_seq_len=1024",
    )
    begin = script.index(
        "                from xinference.model.llm.trt_llm.gpu import service\n                import os\n"
    )
    end = script.index("            (root/'result.json')", begin)
    script = (
        script[:begin]
        + "                directory = await xo.actor_ref(address=args['address'], uid='trt-pd-live')\n                transfer_stats = await directory.get_stats()\n                assert transfer_stats['gpu_bytes'] > 0 and transfer_stats['imported_tokens'] > 0\n"
        + script[end:]
    )
    pool = await xo.create_actor_pool("127.0.0.1", n_process=0)
    async with pool:
        directory = await xo.create_actor(
            XavierPDDirectory, address=pool.external_address, uid="trt-pd-live"
        )
        (root / "config.json").write_text(
            json.dumps(
                {
                    "address": pool.external_address,
                    "model": args.model_path,
                    "stream": False,
                    "fault": None,
                    "priority": None,
                    "tp": args.tp,
                    "pp": args.pp,
                }
            )
        )
        processes, logs = [], []

        async def start(role):
            log = (root / f"{role}.log").open("w")
            logs.append(log)
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-u",
                "-c",
                script,
                str(root),
                role,
                "xavier",
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)

        async def wait(name):
            deadline = asyncio.get_running_loop().time() + 300
            while not (root / name).exists():
                if any(p.returncode not in (None, 0) for p in processes):
                    raise RuntimeError("TRT process exited; inspect owned probe logs")
                if asyncio.get_running_loop().time() > deadline:
                    raise TimeoutError(name)
                await asyncio.sleep(0.2)

        try:
            await start("decode")
            await wait("ready")
            await start("prefill")
            await wait("result.json")
            (root / "release").touch()
            await asyncio.wait_for(
                asyncio.gather(*(process.wait() for process in processes)), 60
            )
            assert all(process.returncode == 0 for process in processes)
            stats = await directory.get_stats()
            assert stats["active_handoffs"] == 0, stats
            print(
                json.dumps(
                    {
                        "tp": args.tp,
                        "pp": args.pp,
                        "result": json.loads((root / "result.json").read_text()),
                        "stats": stats,
                    }
                ),
                flush=True,
            )
        finally:
            (root / "release").touch()
            for process in processes:
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(process.wait(), 20)
                    except asyncio.TimeoutError:
                        os.killpg(process.pid, signal.SIGKILL)
                        await process.wait()
            for log in logs:
                log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--output", required=True, help="New output directory; existing paths are rejected"
    )
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=1)
    asyncio.run(exercise(parser.parse_args()))
