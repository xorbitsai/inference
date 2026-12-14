# CI: linux
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

spec = importlib.util.spec_from_file_location(
    "prefill_mix", Path(__file__).parents[1] / "prefill_mix.py"
)
mix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mix)


@pytest.mark.parametrize("group, shared", [("cold", 700), ("agent", 36000)])
def test_synthetic_prefix(group, shared):
    warm, first, second = [mix.prompt(group, index, 41).split() for index in (-1, 0, 1)]
    assert len(first) == len(second) == 40000
    assert warm[:shared] == first[:shared] == second[:shared]
    assert warm[shared:] != first[shared:] != second[shared:]
    assert mix.prompt("agent", 0, 41)[:100] != mix.prompt("cold", 0, 41)[:100]


@pytest.mark.asyncio
async def test_stream_outcomes_and_unknown_cache(monkeypatch):
    args = SimpleNamespace(seed=41, model="test", url="http://test/chat", output=32)
    monkeypatch.setenv("PREFILL_SHORT_API_KEY", "sample")
    events = (
        ': heartbeat\n\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
    )
    replies = iter(
        [
            httpx.Response(429),
            httpx.Response(200, text=events),
            httpx.Response(
                200,
                text=events
                + 'data: {"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":90},"completion_tokens":2}}\n\ndata: [DONE]\n\n',
            ),
            httpx.Response(
                200,
                text=events
                + 'data: {"usage":{"prompt_tokens":100}}\n\ndata: [DONE]\n\n',
            ),
        ]
    )

    def handler(request):
        assert request.headers["authorization"] == "Bearer sample"
        assert json.loads(request.content)["stream_options"]["include_usage"]
        return next(replies)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rows = [await mix.chat(client, args, "short", i) for i in range(4)]
    report = mix.summarize(rows[:3], 2)["short"]
    assert report["status"] == {"429": 1, "incomplete": 1, "ok": 1}
    assert report["rate_limited_fraction"] == 0.3333
    assert report["cache_fraction"] == 0.9
    assert report["uncached_tokens_per_second"] == 5
    assert report["output_tokens_per_second"] == 1
    assert mix.summarize(rows, 2)["short"]["cache_fraction"] is None


@pytest.mark.asyncio
async def test_sse_admission_errors_count_as_rate_limited():
    args = SimpleNamespace(seed=41, model="test", url="http://test/chat", output=32)
    errors = iter(
        [
            "Rate limit reached",
            {"message": "Rate limit reached for the model"},
            "engine stopped",
        ]
    )

    def handler(request):
        return httpx.Response(
            200, text="data: " + json.dumps({"error": next(errors)}) + "\n\n"
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rows = [await mix.chat(client, args, "short", i) for i in range(3)]
    report = mix.summarize(rows, 2)["short"]
    assert report["status"] == {"stream_rate_limited": 2, "stream_error": 1}
    assert report["rate_limited_fraction"] == 0.6667
