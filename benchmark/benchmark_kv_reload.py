# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Paired real-GPU KV handoff benchmark for Qwen3-0.6B with vLLM 0.34.

Run from a Xinference checkout on a dedicated two-GPU host. For PP, swap
the TP and PP values. The report and service logs are in pytest's temp dir.

    export XINFERENCE_TEST_GENERATION_MODEL_PATH=/path/to/Qwen3-0.6B
    export XINFERENCE_TEST_GENERATION_GPU=0,1 XINFERENCE_TEST_KV_HANDOFF=1
    export XINFERENCE_TEST_GENERATION_TP=2 XINFERENCE_TEST_GENERATION_PP=1
    export XINFERENCE_TEST_KV_MIB=800 XINFERENCE_TEST_KV_ATTENTION_BACKEND=FLASHINFER
    python -m pytest -s benchmark/benchmark_kv_reload.py::test_control
    python -m pytest -s benchmark/benchmark_kv_reload.py::test_latency
    XINFERENCE_TEST_KV_MIB=4096 python -m pytest -s benchmark/benchmark_kv_reload.py::test_pressure

Each workload warms an isolated prefix per salt. Compare reverse-order
replay after a control run and after an engine replacement. A separate
probe during cutover is excluded from the replay percentiles. TTFT starts
at HTTP submission and ends at the first nonempty SSE text. Memory is total
per-device usage as sampled by NVML. P99 is the nearest rank, the maximum
for the small control samples. The latency test separately replays 24
warm prefixes 32 times per arm for a more stable estimate of P99.

The pressure test keeps eight concurrent HTTP clients running through
three consecutive replacements, mixing fresh salts and warm prefixes
of 281, 1793 and 5377 tokens. Phase labels use the HTTP submission time.
"""

import asyncio
import json
import math
import os
import re
import time
from functools import partial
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
        requests=len(rows),
        cached=cached,
        tokens=tokens,
        hit_percent=round(100 * cached / tokens, 2),
        ttft_p50_ms=percentile("ttft", 0.5),
        ttft_p95_ms=percentile("ttft", 0.95),
        ttft_p99_ms=percentile("ttft", 0.99),
        latency_p99_ms=percentile("latency", 0.99),
    )


async def measure(
    http,
    endpoint,
    uid,
    ranks,
    until,
    report,
    address,
    target_python,
    start_stream,
    *,
    workload,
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

    async def prompt(i, repeats=40):
        body = dict(
            model=uid,
            prompt="The capital of France is Paris. " * repeats,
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
            started=t,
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

    async def prepare(lender, target):
        await lender.get_reload_status(probe=True, arm=True)
        t0 = time.monotonic()
        resp = await http.post(url, json={"model_config": {"max_num_seqs": target}})
        assert resp.status_code == 202, resp.text

        async def wait_lend():
            assert not await state()
            return (await lender.get_reload_status(probe=True))["ready_to_lend"]

        await until(wait_lend, timeout=210)
        return time.monotonic() - t0

    async def retire(target):
        nonlocal before
        status = await until(state, timeout=60)
        report["cases"][-1]["ready_at"] = time.monotonic()
        assert status["kv_cache_ranks"] == ranks and status["weights_reused"]
        if "stream_completed" in report:
            assert not report["stream_completed"]
        await asyncio.wait_for(
            model.wait_for_generation_retirement(model.address, model.uid), 120
        )
        after = await model.export_model_generation({})
        assert before["generation_uid"] != after["generation_uid"]
        assert after["config"]["max_num_seqs"] == target
        report["execution"].append(await execution(after))
        before = after
        return status["kv_cache_reused_blocks"]

    if workload == "pressure":
        lengths = (40, 256, 768)
        reference = [await prompt(i, n) for i, n in enumerate(lengths)]
        assert all(r["cached"] == 0 for r in reference)
        for target in (24, 16, 24):
            case = dict(concurrency=8, limit=target, rows=[], phases={})
            report["cases"].append(case)
            case["peak_mib"] = case["start_mib"] = memory()
            lender = await model.get_reload_status(lender=True)
            done = asyncio.Event()

            def mark(name):
                case["phases"][name] = time.monotonic()

            async def client(index):
                seq = 0
                while not done.is_set():
                    k = (index + seq) % len(lengths)
                    cold = (seq + index) % 10 == 9
                    salt = (
                        f"cold-{target}-{len(report['cases'])}-{index}-{seq}"
                        if cold
                        else k
                    )
                    row = await asyncio.wait_for(prompt(salt, lengths[k]), 30)
                    assert row["text"] == reference[k]["text"], row
                    if cold:
                        assert row["cached"] == 0, row
                    row["cold"] = cold
                    case["rows"].append(row)
                    seq += 1

            mark("before")
            clients = [
                asyncio.create_task(client(i)) for i in range(case["concurrency"])
            ]
            sampling = asyncio.create_task(sample(case))
            try:
                await asyncio.sleep(10)
                mark("preparing")
                case["prepare_s"] = await prepare(lender, target)
                report["stream_completed"] = False
                await start_stream()
                assert (await lender.get_reload_status(probe=True))["live"]
                mark("cutover")
                await lender.get_reload_status(probe=True, cutover=True)
                case["reused"] = await retire(target)
                assert case["reused"] > 0
                await until(stream_done, timeout=120)
                mark("after")
                assert initial == handles()
                await asyncio.sleep(10)
            finally:
                done.set()
                sampling.cancel()
                await asyncio.gather(sampling, *clients, return_exceptions=True)
                if not sampling.cancelled():
                    sampling.result()
                for task in clients:
                    task.result()
            mark("end")
            case["end_mib"] = memory()
            case["summary"] = {}
            times = list(case["phases"].values())
            for j, name in enumerate(list(case["phases"])[:-1]):
                rows = [
                    r for r in case["rows"] if times[j] <= r["started"] < times[j + 1]
                ]
                assert rows and any(r["cached"] > 0 for r in rows)
                case["summary"][name] = summarize(rows)
            print("PRESSURE", target, case["summary"], flush=True)
            (Path(report["folder"]) / "cases.json").write_text(
                json.dumps(report["cases"])
            )
        return

    # Bound concurrency to the serving actor limit. Only max_num_seqs changes.
    latency = workload == "latency"
    cases = (
        [(24, 1, False)]
        if latency
        else [(48, 1, True), (24, 1, False), (48, 2, False), (36, 1, True)]
    )
    for n, c, long in cases:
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
                    target = 6 if case["limit"] == 4 else 4
                    case["prepare_s"] = await prepare(lender, target)
                if long:
                    report["stream_completed"] = False
                    await start_stream()
                    assert (await lender.get_reload_status(probe=True))["live"]
                    case["stream_live_before_cutover"] = True
                else:
                    report.pop("stream_completed", None)
                if upgrade:
                    await lender.get_reload_status(probe=True, cutover=True)
                case["probe"] = await prompt(n - 1)
                assert case["probe"]["text"] == case["warm"][-1]["text"]
                if upgrade:
                    case["reused"] = await retire(target)
                    assert case["reused"] > 0
                if long:
                    await until(stream_done, timeout=120)
                    case["stream_completed"] = True
                assert initial == handles()
                order = list(reversed(range(n)))
                case["post"] = await replay(order * (32 if latency else 1), c)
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


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
        reason="Requires a dedicated vLLM GPU host",
    ),
]


async def test_control(tmp_path, monkeypatch):
    await run(tmp_path, monkeypatch, "control")


async def test_latency(tmp_path, monkeypatch):
    await run(tmp_path, monkeypatch, "latency")


async def test_pressure(tmp_path, monkeypatch):
    await run(tmp_path, monkeypatch, "pressure")


async def run(tmp_path, monkeypatch, workload):
    monkeypatch.setattr(fixture, "_verify_handoff", partial(measure, workload=workload))
    mode = (
        "distributed"
        if int(os.getenv("XINFERENCE_TEST_GENERATION_PP", "1")) > 1
        else "local"
    )
    pynvml.nvmlInit()
    try:
        options = (
            dict(
                max_model_len=8192,
                request_limits=16,
                max_num_seqs=16,
                max_num_batched_tokens=4096,
            )
            if workload == "pressure"
            else {}
        )
        await fixture._exercise_generation(
            "vllm", mode, tmp_path, True, handoff_options=options
        )
    finally:
        pynvml.nvmlShutdown()
