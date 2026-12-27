#!/usr/bin/env python3
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Exercise live steering, interruption, and independent WebSocket I/O."""

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import time
import wave
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

from xinference.client import AsyncClient


CLOCK = {
    "name": "get_time",
    "description": "Get the current UTC time.",
    "parameters": {"type": "object", "properties": {}},
}


def percentiles_ms(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        f"p{p}": round(ordered[math.ceil(len(ordered) * p / 100) - 1] * 1000, 2)
        for p in (50, 95)
    }


def summarize(args, sessions: list[dict]) -> dict:
    unit = sessions[0]["unit"]
    if any(session["unit"] != unit for session in sessions):
        raise RuntimeError("Mismatched native unit durations")
    latencies = [t for session in sessions for t in session["latencies"]]
    late = sum(t > unit for t in latencies)
    with open(args.wav, "rb") as audio:
        digest = hashlib.file_digest(audio, "sha256").hexdigest()
    return {
        "model": args.model,
        "wav_sha256": digest,
        "concurrency": len(sessions),
        "unit_ms": round(unit * 1000),
        "units_per_session": round(args.seconds / unit),
        "first_audio_ms": percentiles_ms([s["first_audio"] for s in sessions]),
        "unit_receipt_ms": percentiles_ms(latencies),
        "receipts": len(latencies),
        "late_receipts": late,
        "late_percent": round(100 * late / len(latencies), 2),
    }


async def run_session(args, ready: asyncio.Barrier):
    async with AsyncExitStack() as stack:
        client = AsyncClient(args.endpoint, api_key=os.getenv("XINFERENCE_API_KEY"))
        stack.push_async_callback(client.close)
        model = await client.get_model(args.model)
        stack.push_async_callback(model.close)
        options = {"mode": "delegation", "session_tools": [CLOCK]} if args.clock else {}
        ws = await stack.enter_async_context(model.connect(**options))
        start = await ws.receive_json(timeout=75)
        if start["event"] != "session.started":
            raise RuntimeError(start)
        unit = start["capabilities"]["unit_ms"] / 1000
        samples = round(16000 * unit)
        audio = None
        if args.wav:
            audio = stack.enter_context(wave.open(args.wav))
            if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (
                16000,
                2,
                1,
            ):
                raise ValueError("Use mono 16 kHz PCM16 WAV")
        prompt = (
            "What is the current UTC time? Use the get_time tool."
            if args.clock
            else args.prompt
        )
        caps = start["capabilities"]
        voice = args.observe or args.delegate_clock
        if args.delegate_clock and "delegate" not in caps.get("tool_names", []):
            raise ValueError("This deployment does not advertise delegate")
        if not voice and "text" not in caps["input"]:
            raise ValueError("This engine requires --observe --wav speech.wav")
        if not voice and not args.clock and not caps["interrupt"]:
            raise ValueError("No explicit interrupt. Use --observe --wav speech.wav")
        await ready.wait()
        if not voice:
            silence_ms = caps.get("initial_text_silence_ms", 0)
            if silence_ms:
                await ws.send_bytes(bytes(32 * silence_ms))
            await ws.send_json({"event": "input.text", "text": prompt})

        async def send_image(kind: str, path: Path) -> None:
            if kind not in start["capabilities"]["input"]:
                raise ValueError(f"Session does not accept {kind}")
            if path.stat().st_size > 49000:
                raise ValueError(f"Compress {path} to at most 49000 bytes")
            raw = await asyncio.to_thread(path.read_bytes)
            await ws.send_json(
                {
                    "event": f"input.{kind}",
                    "data": base64.b64encode(raw).decode("ascii"),
                }
            )

        if args.image:
            await send_image("image", args.image)
        frames = (
            iter(
                sorted(
                    p
                    for p in args.frames.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.is_file()
                )
            )
            if args.frames
            else iter(())
        )
        sent_end = False
        interrupted = False
        acknowledged = False
        post_interrupt_text = False
        started = time.monotonic()
        result_sent = False
        post_result_text = False
        sent_at: list[float] = []
        received_all = asyncio.Event()
        expected_units = round(args.seconds / unit)

        async def get_time(call):
            nonlocal result_sent
            if args.delegate_clock:
                # Only expose this fixed, read-only lookup to a voice delegate.
                task = call["arguments"].get("task", "")
                if call["name"] != "delegate" or not any(
                    word in task.lower() for word in ("time", "时间", "几点")
                ):
                    raise RuntimeError("Expected a request for the current time")
            elif call["name"] != "get_time" or call["arguments"] != {}:
                raise RuntimeError("This probe only permits get_time()")
            # Simulate an asynchronous lookup while input and output continue.
            await asyncio.sleep(0.4)
            if not sent_end:
                result = time.strftime("It is %H:%M UTC.", time.gmtime())
                print(f"\n[get_time returned {result}]", flush=True)
                await ws.send_json(
                    {
                        "event": "tool.result",
                        "call_id": call["call_id"],
                        "result": result,
                    }
                )
                result_sent = True

        async def feed():
            nonlocal sent_end
            for i in range(expected_units):
                frame = next(frames, None)
                if frame is not None:
                    await send_image("video", frame)
                pcm = audio.readframes(samples) if audio else b""
                sent_at.append(time.monotonic())
                await ws.send_bytes(pcm.ljust(samples * 2, b"\0"))
                await asyncio.sleep(max(0, started + (i + 1) * unit - time.monotonic()))
            sent_end = True
            if args.observe:
                # A wall-clock engine can keep speaking for minutes after
                # input.end. Measure the requested units, then hang up.
                await asyncio.wait_for(received_all.wait(), timeout=30)
                await ws.send_json({"event": "session.cancel"})
            else:
                await ws.send_json({"event": "input.end"})

        async def read():
            nonlocal interrupted, acknowledged, post_interrupt_text, post_result_text
            seq = 0
            first_audio = None
            latencies: list[float] = []
            while True:
                msg = await ws.receive_json(timeout=45)
                if msg["event"] == "session.closed" and msg["reason"] == (
                    "cancelled" if args.observe else "completed"
                ):
                    break
                if (
                    msg["event"] != "output"
                    or msg["session_id"] != start["session_id"]
                    or msg["seq"] != seq + 1
                ):
                    raise RuntimeError(msg)
                seq = msg["seq"]
                data = msg["data"]
                if data["type"] == "tool.rejected":
                    raise RuntimeError("Tool result was rejected")
                if data["type"] == "response.interrupted":
                    acknowledged = True
                    print("\n[interrupted]", flush=True)
                    continue
                if acknowledged and data["epoch"] == 0:
                    raise RuntimeError("Output from the interrupted response")
                if data.get("audio") and first_audio is None and not sent_end:
                    first_audio = time.monotonic() - started
                if args.observe and data.get("unit_done"):
                    index = len(latencies)
                    if index >= len(sent_at) or data["unit"] != index + 1:
                        raise RuntimeError("Unexpected or out-of-order unit receipt")
                    latencies.append(time.monotonic() - sent_at[index])
                    if len(latencies) == expected_units:
                        received_all.set()
                if args.observe:
                    continue
                if args.clock or args.delegate_clock:
                    for call in data.get("tool_calls", []):
                        group.create_task(get_time(call))
                if data.get("text"):
                    print(data["text"], end="", flush=True)
                    if args.clock or args.delegate_clock:
                        post_result_text |= result_sent
                        continue
                    if acknowledged:
                        post_interrupt_text = True
                    if not interrupted and not sent_end and not data.get("end_of_turn"):
                        interrupted = True
                        await ws.send_json({"event": "response.interrupt"})
                        if caps["instructions"]:
                            await ws.send_json(
                                {
                                    "event": "session.update",
                                    "instructions": "Answer in one word.",
                                }
                            )
                        await ws.send_json(
                            {"event": "input.text", "text": args.correction}
                        )
            if args.observe:
                if first_audio is None or len(latencies) != expected_units:
                    raise RuntimeError(
                        f"Missing live audio or unit receipts ({len(latencies)})"
                    )
                return {
                    "unit": unit,
                    "first_audio": first_audio,
                    "latencies": latencies,
                }
            elif args.clock or args.delegate_clock:
                if not (result_sent and post_result_text):
                    raise RuntimeError("Expected a clock call and a follow-up answer")
            elif not (sent_end and acknowledged and post_interrupt_text):
                raise RuntimeError(
                    "Expected text before input.end and after interruption"
                )
            print(f"\nCompleted {seq} events on one connection.")

        async with asyncio.TaskGroup() as group:
            group.create_task(feed())
            reader = group.create_task(read())
        return reader.result()


async def compare_engines(args) -> None:
    """Launch one isolated replica at a time on the same two worker devices."""
    if not args.observe or args.seconds < 1 or not args.wav or not args.report:
        raise ValueError("Comparison requires --observe --wav and --report")
    if min(args.compare_gpus) < 0 or len(set(args.compare_gpus)) != 2:
        raise ValueError("Choose two distinct GPU indices")
    levels = args.levels or [1, 4, 8, 16]
    if min(levels) < 1 or max(levels) > 16:
        raise ValueError("Use comparison levels between 1 and 16")
    sglang_options = {
        "stage_gpus": {"perception": 1, "talker": 1, "speech": 1},
        "sampling": {"force_listen_count": 0},
        "mps": "off",
        "speech": {"dtype": "float16", "enable_chunk_cuda_graph": False},
        "cuda_ipc_pool_size_mb": 128,
    }
    if args.sglang_thinker_kv_mib is not None:
        if args.sglang_thinker_kv_mib < 1:
            raise ValueError("Use a positive SGLang-Omni KV budget")
        sglang_options["stage_kv_cache_bytes"] = {
            "thinker": args.sglang_thinker_kv_mib << 20
        }
    records: list[dict] = []
    client = AsyncClient(args.endpoint, api_key=os.getenv("XINFERENCE_API_KEY"))
    try:
        for engine, options in (
            ("vLLM-Omni", {"stage_overrides": args.vllm_stage_overrides}),
            ("SGLang-Omni", sglang_options),
        ):
            uid = None
            phase = "launch"
            try:
                uid = await client.launch_model(
                    model_name="MiniCPM-o-4.5",
                    model_engine=engine,
                    model_uid=f"duplex-bench-{uuid4().hex}",
                    model_format="pytorch",
                    model_size_in_billions=9,
                    quantization="none",
                    n_gpu=2,
                    gpu_idx=args.compare_gpus,
                    worker_ip=args.worker_ip,
                    max_sessions=max(levels),
                    enable_virtual_env=True,
                    **options,
                )
                trial = argparse.Namespace(**vars(args))
                trial.model, trial.report, trial.concurrency = uid, None, 1
                phase = "warmup"
                await run(trial)
                for level in levels:
                    phase = f"concurrency={level}"
                    trial.concurrency = level
                    result = await run(trial)
                    records.append({"engine": engine, "options": options, **result})
            except Exception as exc:
                print(f"{engine} {phase} failed: {exc!r}")
                records.append(
                    {"engine": engine, "phase": phase, "error": type(exc).__name__}
                )
            finally:
                if uid is not None:
                    await client.terminate_model(uid)
                args.report.write_text(
                    json.dumps(records, indent=2) + "\n", encoding="utf-8"
                )
    finally:
        await client.close()
    if any("error" in record for record in records):
        raise RuntimeError("Incomplete comparison. See the report for failed stages.")


async def run(args):
    if args.concurrency < 1 or args.seconds < 1:
        raise ValueError("Use at least one session and one second")
    if (args.observe or args.delegate_clock) and not args.wav:
        raise ValueError("--observe and --delegate-clock require --wav")
    if args.report and not args.observe:
        raise ValueError("--report requires --observe")
    ready = asyncio.Barrier(args.concurrency)
    async with asyncio.TaskGroup() as group:
        sessions = [
            group.create_task(run_session(args, ready)) for _ in range(args.concurrency)
        ]
    if args.observe:
        report = summarize(args, [task.result() for task in sessions])
        encoded = json.dumps(report, indent=2)
        print(encoded)
        if args.report:
            args.report.write_text(encoded + "\n", encoding="utf-8")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:9997")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--model")
    target.add_argument(
        "--compare-gpus",
        type=int,
        nargs=2,
        help="Launch and remove temporary MiniCPM-o replicas on two idle GPUs",
    )
    parser.add_argument("--worker-ip", help="Worker for --compare-gpus")
    parser.add_argument(
        "--vllm-stage-overrides",
        type=json.loads,
        default={},
        help="JSON stage sizing options for vLLM-Omni in a comparison",
    )
    parser.add_argument(
        "--sglang-thinker-kv-mib",
        type=int,
        help="Shared Thinker KV pool in MiB for SGLang-Omni in a comparison",
    )
    parser.add_argument(
        "--levels", type=int, nargs="+", help="Comparison concurrency levels"
    )
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--wav")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--report", type=Path, help="Write --observe results as JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--observe",
        action="store_true",
        help="Measure live Omni audio and native receipts using a voice recording",
    )
    parser.add_argument("--image", type=Path, help="JPEG or PNG for the first unit")
    parser.add_argument(
        "--frames",
        type=Path,
        help="Directory of JPEG/PNG frames in filename order, one per audio unit",
    )
    mode.add_argument(
        "--clock",
        action="store_true",
        help="Test an asynchronous clock tool on AmphionLive",
    )
    mode.add_argument(
        "--delegate-clock",
        action="store_true",
        help="Use a spoken UTC time question to test a delegate-capable checkpoint",
    )
    parser.add_argument("--prompt", default="Count from one to twenty.")
    parser.add_argument("--correction", default="What is the capital of France?")
    args = parser.parse_args()
    asyncio.run(compare_engines(args) if args.compare_gpus else run(args))
