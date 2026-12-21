# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Paired real-GPU KV handoff benchmark for Qwen3-0.6B with vLLM 0.34.

Run from a Xinference checkout on a dedicated two-GPU host. For PP, swap
the TP and PP values. The report and service logs are in pytest's temp dir.

    export XINFERENCE_TEST_GENERATION_MODEL_PATH=/path/to/Qwen3-0.6B
    export XINFERENCE_TEST_GENERATION_GPU=0,1 XINFERENCE_TEST_KV_HANDOFF=1
    export XINFERENCE_TEST_GENERATION_TP=2 XINFERENCE_TEST_GENERATION_PP=1
    export XINFERENCE_TEST_KV_MIB=800 XINFERENCE_TEST_KV_ATTENTION_BACKEND=FLASHINFER
    python -m pytest -s benchmark/benchmark_kv_reload.py

Each workload warms an isolated prefix per salt. Compare reverse-order
replay after a control run and after an engine replacement. A separate
probe during cutover is excluded from the replay percentiles. TTFT starts
at HTTP submission and ends at the first nonempty SSE text. Memory is total
per-device usage as sampled by NVML. P99 is the nearest rank, the maximum
for these small samples.
"""

import asyncio
import json
import math
import os
import re
import time
from pathlib import Path

import pynvml
import pytest
import xoscar as xo

from xinference.core.tests import test_model_generation_gpu as fixture


def summarize(rows: list[dict]) -> dict:
    def percentile(key, fraction):
        return sorted(r[key] for r in rows)[math.ceil(len(rows) * fraction) - 1]

    cached = sum(r["cached"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    return dict(
        cached=cached,
        tokens=tokens,
        hit_percent=round(100 * cached / tokens, 2),
        ttft_p50_ms=percentile("ttft", 0.5),
        ttft_p99_ms=percentile("ttft", 0.99),
        latency_p99_ms=percentile("latency", 0.99),
    )


async def measure(
    http, endpoint, uid, ranks, until, report, address, target_python, start_stream
):
    from xinference.core.supervisor import SupervisorActor

    sup = await xo.actor_ref(address=address, uid=SupervisorActor.default_uid())
    model = await sup.get_model(uid)
    before = await model.export_model_generation({})
    root = Path(before["cache"]["directory"]) / "kv"

    def handles():
        return {p.name: p.read_bytes() for p in root.glob("*.ipc")}

    initial = handles()
    assert len(initial) == ranks
    ready = json.loads((root / before["kv_source"] / "ready.json").read_text())
    report["geometry"] = ready["geometry"]
    report["bytes"] = [
        int.from_bytes(initial[f"{rank}.ipc"][:8], "little") for rank in range(ranks)
    ]
    report["cases"] = []
    print("READY", report["geometry"], report["bytes"], flush=True)

    async def execution(snapshot):
        active = await model.get_reload_status(lender=True)
        mode = await active.get_reload_status(probe=True, execution=True)
        assert mode["async"] and not mode["eager"] and mode["graph"] != "NONE", mode
        pids = {f.stem for f in (root / snapshot["kv_source"]).glob("*.startup")}
        log = Path(report["folder"]) / (
            "local.log" if report["deployment"] == "local" else "worker.log"
        )
        _, marker, serving = log.read_text(errors="replace").rpartition(
            "GPU KV cache size:"
        )
        assert marker
        assert len(pids) == ranks and pids <= set(
            re.findall(r"pid=(\d+)\).*Graph capturing finished", serving)
        )
        return mode

    report["execution"] = [await execution(before)]
    report["cuda_graph"] = True
    devices = [
        pynvml.nvmlDeviceGetHandleByIndex(int(s))
        for s in os.environ["XINFERENCE_TEST_GENERATION_GPU"].split(",")
    ]

    def memory():
        return [
            round(pynvml.nvmlDeviceGetMemoryInfo(d).used / 2**20, 1) for d in devices
        ]

    async def sample(case):
        while True:
            case["peak_mib"] = [max(a, b) for a, b in zip(case["peak_mib"], memory())]
            await asyncio.sleep(0.05)

    async def prompt(i):
        body = dict(
            model=uid,
            prompt="The capital of France is Paris. " * 40,
            max_tokens=4,
            temperature=0,
            cache_salt=f"tenant-{i}",
            stream=True,
            stream_options={"include_usage": True},
        )
        t = time.monotonic()
        usage = first = None
        text = ""
        finished = False
        async with http.stream("POST", endpoint + "/v1/completions", json=body) as resp:
            if resp.status_code != 200:
                raise RuntimeError((resp.status_code, (await resp.aread())[:400]))
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                row = json.loads(line[6:])
                if "error" in row:
                    raise RuntimeError(row["error"])
                usage = row.get("usage") or usage
                for c in row.get("choices", []):
                    if c.get("text") and first is None:
                        first = time.monotonic()
                    text += c.get("text", "")
                    finished |= c.get("finish_reason") is not None
        assert finished and usage and first, (i, text, usage)
        return dict(
            tenant=i,
            text=text,
            cached=usage["prompt_tokens_details"]["cached_tokens"],
            tokens=usage["prompt_tokens"],
            ttft=round(1000 * (first - t), 3),
            latency=round(1000 * (time.monotonic() - t), 3),
        )

    async def replay(order, c):
        ids = list(order)
        out = []
        for j in range(0, len(ids), c):
            out.extend(await asyncio.gather(*(prompt(i) for i in ids[j : j + c])))
        return out

    url = endpoint + f"/v1/models/{uid}/reload"

    async def state():
        resp = await http.get(url)
        resp.raise_for_status()
        status = resp.json()
        if status["status"] == "error":
            raise RuntimeError(status)
        return status if status["status"] == "ready" else None

    async def stream_done():
        return report.get("stream_completed")

    # Bound concurrency to the serving actor limit. Only max_num_seqs changes.
    for n, c, long in [(48, 1, True), (24, 1, False), (48, 2, False), (36, 1, True)]:
        for upgrade in [False, True]:
            lender = await model.get_reload_status(lender=True)
            assert await lender.kv_overlap_operation("bench_reset")
            case = dict(
                n=n,
                concurrency=c,
                long=long,
                upgrade=upgrade,
                limit=before["config"]["max_num_seqs"],
            )
            report["cases"].append(case)
            print("CASE", case, flush=True)
            case["cold"] = await replay(range(n), 1)
            case["warm"] = await replay(range(n), 1)
            assert all(
                a["cached"] == 0 and b["cached"] == 272 and a["text"] == b["text"]
                for a, b in zip(case["cold"], case["warm"])
            )
            case["peak_mib"] = case["start_mib"] = memory()
            sampling = asyncio.create_task(sample(case))
            try:
                if upgrade:
                    await lender.get_reload_status(probe=True, arm=True)
                    target = 6 if case["limit"] == 4 else 4
                    t0 = time.monotonic()
                    resp = await http.post(
                        url, json={"model_config": {"max_num_seqs": target}}
                    )
                    assert resp.status_code == 202, resp.text

                    async def wait_lend():
                        assert not await state()
                        return (await lender.get_reload_status(probe=True))[
                            "ready_to_lend"
                        ]

                    await until(wait_lend, timeout=210)
                    case["prepare_s"] = time.monotonic() - t0
                if long:
                    report.pop("stream_completed", None)
                    await start_stream()
                    assert (await lender.get_reload_status(probe=True))["live"]
                    case["stream_live_before_cutover"] = True
                if upgrade:
                    await lender.get_reload_status(probe=True, cutover=True)
                case["probe"] = await prompt(n - 1)
                assert case["probe"]["text"] == case["warm"][-1]["text"]
                if upgrade:
                    status = await until(state, timeout=60)
                    assert (
                        status["kv_cache_ranks"] == ranks and status["weights_reused"]
                    )
                    case["reused"] = status["kv_cache_reused_blocks"]
                    if long:
                        assert not report.get("stream_completed")
                    await asyncio.wait_for(
                        model.wait_for_generation_retirement(model.address, model.uid),
                        120,
                    )
                    after = await model.export_model_generation({})
                    assert (
                        before["generation_uid"] != after["generation_uid"]
                        and after["config"]["max_num_seqs"] == target
                    )
                    report["execution"].append(await execution(after))
                    before = after
                if long:
                    await until(stream_done, timeout=120)
                    case["stream_completed"] = True
                assert initial == handles()
                case["post"] = await replay(reversed(range(n)), c)
                assert all(
                    r["text"] == case["warm"][r["tenant"]]["text"] for r in case["post"]
                )
                assert (await prompt(n))["cached"] == 0
            finally:
                sampling.cancel()
                await asyncio.gather(sampling, return_exceptions=True)
                if not sampling.cancelled():
                    sampling.result()
            case["summary"] = summarize(case["post"])
            print(
                "DONE",
                n,
                c,
                long,
                upgrade,
                case["summary"],
                case.get("reused"),
                case["peak_mib"],
                flush=True,
            )
            (Path(report["folder"]) / "cases.json").write_text(
                json.dumps(report["cases"])
            )


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
    reason="Requires a dedicated vLLM GPU host",
)
async def test_control(tmp_path, monkeypatch):
    monkeypatch.setattr(fixture, "_verify_handoff", measure)
    mode = (
        "distributed"
        if int(os.getenv("XINFERENCE_TEST_GENERATION_PP", "1")) > 1
        else "local"
    )
    pynvml.nvmlInit()
    try:
        await fixture._exercise_generation("vllm", mode, tmp_path, True)
    finally:
        pynvml.nvmlShutdown()
