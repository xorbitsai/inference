# CI: linux
"""Check the standalone serving benchmark's summary."""

from contextlib import nullcontext

import pytest

from xinference.benchmark.runner import BenchmarkRunner, RequestOutput


@pytest.mark.parametrize(
    "usage_received, completion_tokens, expected_tpot",
    [(True, 4, 100.0), (False, 2, 300.0)],
)
def test_streaming_stats_use_only_observed_token_times(
    capsys, usage_received, completion_tokens, expected_tpot
):
    runner = BenchmarkRunner("http://localhost", "test", [], stream=True)
    runner.benchmark_time = 2.0
    runner.outputs = [
        # Two content chunks, followed by a delayed usage frame or [DONE].
        RequestOutput(
            success=True,
            usage_received=usage_received,
            completion_tokens=completion_tokens,
            ttft=0.1,
            last_token_latency=0.4,
            itl=[0.3],
            latency=1.0,
        ),
        # A single chunk can contain multiple tokens but has no timing gap.
        RequestOutput(
            success=True,
            usage_received=True,
            completion_tokens=2,
            ttft=0.3,
            last_token_latency=0.3,
            latency=0.8,
        ),
        # A metadata-only stream contributes to throughput but has no TTFT.
        RequestOutput(success=True, usage_received=True, latency=0.2),
    ]

    runner.print_stats()
    stats = dict(
        line.split(":", 1)
        for line in capsys.readouterr().out.splitlines()
        if ":" in line
    )
    assert int(stats["Successful requests"]) == 3
    assert float(stats["Mean TPOT (ms)"]) == pytest.approx(expected_tpot)
    assert float(stats["Mean TTFT (ms)"]) == pytest.approx(200.0)
    assert float(stats["Mean ITL (ms)"]) == pytest.approx(300.0)


@pytest.mark.parametrize(
    "successful, duration, expected",
    [(2, 4.0, "0.50"), (1, 4.0, "0.25"), (0, 4.0, "0.00"), (1, 0.0, "0.00")],
)
def test_non_streaming_request_throughput(capsys, successful, duration, expected):
    runner = BenchmarkRunner("http://localhost", "test", [], stream=False)
    runner.benchmark_time = duration
    runner.outputs = [
        RequestOutput(success=i < successful, prompt_len=4, completion_tokens=2)
        for i in range(2)
    ]

    warning = pytest.warns(UserWarning, match="All requests failed")
    with nullcontext() if successful else warning:
        runner.print_stats()

    stats = dict(
        line.split(":", 1)
        for line in capsys.readouterr().out.splitlines()
        if ":" in line
    )
    assert int(stats["Successful requests"]) == successful
    assert stats["Request throughput (req/s)"].strip() == expected
    assert stats["Throughput"].strip() == f"{expected} requests/s"


@pytest.mark.parametrize(
    "samples, duration, mean_latency, per_token, per_output_token",
    [
        ([(0, 0, 0.5)], 2.0, 0.5, 0.0, 0.0),
        # The mixed mean uses three per-token samples (1/4, 1/8 and 3/4).
        ([(2, 2, 1.0), (0, 0, 2.0), (8, 0, 1.0), (0, 4, 3.0)], 4.0, 1.75, 0.375, 0.625),
    ],
    ids=["zero-only", "mixed"],
)
def test_non_streaming_zero_usage(
    capsys, samples, duration, mean_latency, per_token, per_output_token
):
    runner = BenchmarkRunner("http://localhost", "test", [], stream=False)
    runner.benchmark_time = duration
    runner.outputs = [
        RequestOutput(
            success=True,
            usage_received=True,
            prompt_len=prompt,
            completion_tokens=completion,
            latency=latency,
        )
        for prompt, completion, latency in samples
    ]

    runner.print_stats()

    stats = dict(
        line.split(":", 1)
        for line in capsys.readouterr().out.splitlines()
        if ":" in line
    )
    assert int(stats["Successful requests"]) == len(samples)
    assert int(stats["Total input tokens"]) == sum(p for p, _, _ in samples)
    assert int(stats["Total generated tokens"]) == sum(c for _, c, _ in samples)
    assert float(stats["Request throughput (req/s)"]) == len(samples) / duration
    assert float(stats["Mean latency (s)"]) == mean_latency
    assert float(stats["Mean latency per token (s)"]) == per_token
    assert float(stats["Mean latency per output token (s)"]) == per_output_token
