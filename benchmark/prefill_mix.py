"""Open-loop mixed chat load for a dedicated benchmark endpoint.

Run the same seed and duration with --cold-rpm 0, 30, 60 and 90. Compare
measured prompt/cache counts before interpreting TTFT. Inputs are synthetic
word counts, not guaranteed model token counts. No prompt or output is logged.
"""

import argparse
import asyncio
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass

import httpx

WORDS = (
    "lake road sky place park team blue cat plant dog school open "
    "train water paper city old book fish apple red large light rock"
).split()


def words(seed: int, n: int) -> str:
    return " ".join(random.Random(seed).choices(WORDS, k=n))


def prompt(group: str, index: int, seed: int) -> str:
    if group == "short":
        return words(seed + 1000000 + index, 512 + (index * 43) % 1489)
    shared = 36000 if group == "agent" else 700
    offset = 2000000 if group == "agent" else 3000000
    return (
        words(seed - offset, shared)
        + " "
        + words(seed + offset + index, 40000 - shared)
    )


@dataclass
class Result:
    group: str
    status: str
    ttft: float = 0
    prompt: int = 0
    cached: int | None = None
    output: int = 0


async def chat(client, args, group, index):
    content = prompt(group, index, args.seed)
    data = {
        "model": args.model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.output,
        "messages": [{"role": "user", "content": content}],
    }
    key = os.getenv(f"PREFILL_{group.upper()}_API_KEY", os.getenv("PREFILL_API_KEY"))
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    start = time.monotonic()
    ttft = None
    usage = {}
    finished = False
    try:
        async with client.stream(
            "POST", args.url, json=data, headers=headers
        ) as response:
            if response.status_code != 200:
                return Result(group, str(response.status_code))
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                line = line[5:].strip()
                if line == "[DONE]":
                    finished = True
                    break
                item = json.loads(line)
                error = item.get("error")
                if error:
                    # Queue admission can reject a stream after HTTP 200.
                    message = error.get("message") if isinstance(error, dict) else error
                    if isinstance(message, str) and "Rate limit reached" in message:
                        return Result(group, "stream_rate_limited")
                    return Result(group, "stream_error")
                usage = item.get("usage") or usage
                for choice in item.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if ttft is None and (
                        delta.get("content") or delta.get("reasoning_content")
                    ):
                        ttft = time.monotonic() - start
    except (httpx.HTTPError, ValueError) as exc:
        return Result(group, type(exc).__name__)
    if ttft is None or not finished:
        return Result(group, "incomplete")
    details = usage.get("prompt_tokens_details") or {}
    return Result(
        group,
        "ok",
        ttft,
        usage.get("prompt_tokens") or 0,
        details.get("cached_tokens"),
        usage.get("completion_tokens") or 0,
    )


def summarize(rows, elapsed):
    report = {"elapsed_seconds": round(elapsed, 3)}
    for group in sorted({r.group for r in rows}):
        results = [r for r in rows if r.group == group]
        good = [r for r in results if r.status == "ok"]
        ttfts = sorted(r.ttft for r in good)
        tokens = sum(r.prompt for r in good)
        known = bool(good) and all(r.cached is not None and r.prompt > 0 for r in good)
        cached = sum(r.cached or 0 for r in good)
        report[group] = {
            "status": dict(Counter(r.status for r in results)),
            "rate_limited_fraction": round(
                sum(r.status in ("429", "stream_rate_limited") for r in results)
                / len(results),
                4,
            ),
            **{
                f"ttft_p{percentile}_seconds": (
                    round(ttfts[math.ceil(percentile * len(ttfts) / 100) - 1], 3)
                    if ttfts
                    else None
                )
                for percentile in (50, 95, 99)
            },
            "output_tokens_per_second": round(sum(r.output for r in good) / elapsed, 2)
            if any(r.output for r in good)
            else None,
            "mean_prompt_tokens": round(tokens / len(good)) if tokens else None,
            "cache_fraction": round(cached / tokens, 4) if known else None,
            "uncached_tokens_per_second": round((tokens - cached) / elapsed, 2)
            if known
            else None,
        }
    report["completed_requests_per_second"] = round(
        sum(r.status == "ok" for r in rows) / elapsed, 3
    )
    return report


async def run(args):
    async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
        # Different suffix for the seed request. Never reuse measured prompts.
        for group, rate in (("agent", args.agent_rpm), ("cold", args.cold_rpm)):
            if rate:
                warm = await chat(client, args, group, -1)
                if warm.status != "ok":
                    raise RuntimeError(f"Warmup failed ({group}): {warm.status}")
        start = time.monotonic()

        async def schedule(group, rate):
            jobs = []
            for index in range(math.ceil(rate * args.seconds / 60)):
                await asyncio.sleep(
                    max(0, start + 60 * index / rate - time.monotonic())
                )
                jobs.append(asyncio.create_task(chat(client, args, group, index)))
            return await asyncio.gather(*jobs)

        results = await asyncio.gather(
            schedule("cold", args.cold_rpm),
            schedule("agent", args.agent_rpm),
            schedule("short", args.short_rpm),
        )
        elapsed = max(args.seconds, time.monotonic() - start)
    return summarize([r for group in results for r in group], elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Full chat completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--cold-rpm", type=int, default=30)
    parser.add_argument("--agent-rpm", type=int, default=12)
    parser.add_argument("--short-rpm", type=int, default=60)
    parser.add_argument("--output", type=int, default=32)
    args = parser.parse_args()
    if (
        min(args.seconds, args.output) < 1
        or min(args.cold_rpm, args.agent_rpm, args.short_rpm) < 0
    ):
        parser.error("Use positive duration and output length, and nonnegative rates")
    print(json.dumps(asyncio.run(run(args)), indent=2))
