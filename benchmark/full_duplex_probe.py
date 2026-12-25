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
import os
import time
import wave
from contextlib import AsyncExitStack
from pathlib import Path

from xinference.client import AsyncClient


CLOCK = {
    "name": "get_time",
    "description": "Get the current UTC time.",
    "parameters": {"type": "object", "properties": {}},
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
        if not args.observe and "text" not in caps["input"]:
            raise ValueError("This engine requires --observe --wav speech.wav")
        if not args.observe and not args.clock and not caps["interrupt"]:
            raise ValueError("No explicit interrupt. Use --observe --wav speech.wav")
        await ready.wait()
        if not args.observe:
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

        async def get_time(call):
            nonlocal result_sent
            if call["name"] != "get_time" or call["arguments"] != {}:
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
            for i in range(round(args.seconds / unit)):
                frame = next(frames, None)
                if frame is not None:
                    await send_image("video", frame)
                pcm = audio.readframes(samples) if audio else b""
                await ws.send_bytes(pcm.ljust(samples * 2, b"\0"))
                await asyncio.sleep(max(0, started + (i + 1) * unit - time.monotonic()))
            sent_end = True
            await ws.send_json({"event": "input.end"})

        async def read():
            nonlocal interrupted, acknowledged, post_interrupt_text, post_result_text
            seq = 0
            first_audio = None
            receipts = 0
            late = 0
            while True:
                msg = await ws.receive_json(timeout=45)
                if msg["event"] == "session.closed" and msg["reason"] == "completed":
                    break
                if (
                    msg["event"] != "output"
                    or msg["session_id"] != start["session_id"]
                    or msg["seq"] != seq + 1
                ):
                    raise RuntimeError(msg)
                seq = msg["seq"]
                data = msg["data"]
                if data["type"] == "response.interrupted":
                    acknowledged = True
                    print("\n[interrupted]", flush=True)
                    continue
                if acknowledged and data["epoch"] == 0:
                    raise RuntimeError("Output from the interrupted response")
                if data.get("audio") and first_audio is None and not sent_end:
                    first_audio = time.monotonic() - started
                if data.get("unit_done"):
                    receipts += 1
                    late += time.monotonic() - started > receipts * unit
                if args.observe:
                    continue
                if args.clock:
                    for call in data.get("tool_calls", []):
                        group.create_task(get_time(call))
                if data.get("text"):
                    print(data["text"], end="", flush=True)
                    if args.clock:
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
                if first_audio is None or receipts < round(args.seconds / unit):
                    raise RuntimeError(
                        f"Missing live audio or unit receipts ({receipts})"
                    )
                print(
                    f"First audio {first_audio:.3f}s, {late}/{receipts} receipts later than the next input deadline"
                )
            elif args.clock:
                if not (result_sent and post_result_text):
                    raise RuntimeError("Expected a clock call and a follow-up answer")
            elif not (sent_end and acknowledged and post_interrupt_text):
                raise RuntimeError(
                    "Expected text before input.end and after interruption"
                )
            print(f"\nCompleted {seq} events on one connection.")

        async with asyncio.TaskGroup() as group:
            group.create_task(feed())
            group.create_task(read())


async def run(args):
    if args.concurrency < 1 or args.seconds < 1:
        raise ValueError("Use at least one session and one second")
    if args.observe and (not args.wav or args.clock):
        raise ValueError("--observe requires --wav and excludes --clock")
    ready = asyncio.Barrier(args.concurrency)
    async with asyncio.TaskGroup() as group:
        for _ in range(args.concurrency):
            group.create_task(run_session(args, ready))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:9997")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--wav")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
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
    parser.add_argument(
        "--clock",
        action="store_true",
        help="Test an asynchronous clock tool on AmphionLive",
    )
    parser.add_argument("--prompt", default="Count from one to twenty.")
    parser.add_argument("--correction", default="What is the capital of France?")
    asyncio.run(run(parser.parse_args()))
