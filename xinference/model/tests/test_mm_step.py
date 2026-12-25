# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
from types import SimpleNamespace as NS

import pytest

from ..llm.vllm import mm_progress, mm_step
from ..llm.vllm.mm_progress import ChunkProgress
from ..llm.vllm.mm_step import STEP_KEY, StepLimits
from ..llm.vllm.prefill import PrefillPolicy


def test_step_options_are_opt_in_and_require_feedback_and_budget():
    hot = dict(mm_step_hot_requests=2)
    cold = dict(mm_step_cold_tokens=8192, mm_step_cold_min_tokens=4096)
    feedback = dict(mm_chunk_progress=1)
    budget = dict(mm_inflight_tokens=45056)
    for key in {**hot, **cold}:
        assert getattr(PrefillPolicy(), key) is None
        for invalid in (0, -1, True, 1.5):
            with pytest.raises(ValueError):
                PrefillPolicy.parse({**budget, **feedback, **hot, **cold, key: invalid})
    for options in (hot, cold, {**hot, **cold}):
        for other in (feedback, budget):
            with pytest.raises(ValueError):
                PrefillPolicy.parse({**other, **options})
        for cap in (budget, dict(mm_hot_inflight_tokens=8960)):
            policy = PrefillPolicy.parse({**cap, **feedback, **options})
            assert all(getattr(policy, k) == v for k, v in options.items())
    for invalid_pair in (
        dict(mm_step_cold_tokens=4096),
        dict(mm_step_cold_min_tokens=4096),
        dict(mm_step_cold_tokens=4096, mm_step_cold_min_tokens=4097),
    ):
        with pytest.raises(ValueError):
            PrefillPolicy.parse({**budget, **feedback, **invalid_pair})


def _request(name, mark=None, *, computed=0, **fields):
    req = NS(
        request_id=name,
        status=NS(name="RUNNING" if computed else "WAITING"),
        num_prompt_tokens=19404,
        num_tokens=19404,
        num_computed_tokens=computed,
        num_preemptions=0,
        num_stale_output_tokens=0,
        resumable=False,
        has_encoder_inputs=mark is not None,
        sampling_params=NS(extra_args={STEP_KEY: mark} if mark is not None else None),
        hit=0,
        blocked=False,
        skip=False,
        encoder_zero=False,
        allocate=True,
        trim=0,
    )
    vars(req).update(fields)
    return req


class _Native:
    """Exercise the v1 hook order without importing vLLM or initializing CUDA."""

    def __init__(self, *requests):
        self.scheduler_config = NS(
            enable_chunked_prefill=True,
            disable_chunked_mm_input=False,
            max_num_batched_tokens=16384,
        )
        self.max_num_scheduled_tokens = 16384
        self.need_mamba_block_aligned_split = False
        self.num_prefill_lookahead = 1
        self.num_spec_tokens = 0
        self.requests = {r.request_id: r for r in requests}
        self.running = [r for r in requests if r.status.name == "RUNNING"]
        self.waiting = [r for r in requests if r.status.name != "RUNNING"]
        self.encoders = {}
        self.current_step = 0

    def _handle_blocked_waiting_request(self, request):
        if request.blocked:
            return False
        if request.status.name == "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR":
            request.status = NS(name="WAITING")
        return True

    def _try_schedule_encoder_inputs(
        self, request, num_computed_tokens, num_new_tokens, *args, **kwargs
    ):
        assert kwargs["shift_computed_tokens"] == self.num_prefill_lookahead
        self.encoders[request.request_id] = num_new_tokens
        return [], 0 if request.encoder_zero else num_new_tokens, args[0], [], []

    def _reserve_prefill_lookahead(self, request, start, count):
        return max(0, count - request.trim)

    def schedule(self, throttle_prefills=False):
        self.current_step += 1
        tokens = {}
        fresh = []
        cached = NS(req_ids=[], num_computed_tokens=[])
        budget = self.max_num_scheduled_tokens
        for request in self.running + self.waiting:
            new = request.status.name != "RUNNING"
            if new and (
                not self._handle_blocked_waiting_request(request) or request.skip
            ):
                continue
            start = request.num_computed_tokens or request.hit
            count = min(request.num_tokens - start, budget)
            if new and request.num_tokens - start == 1 and start:
                count += self.num_spec_tokens
            if request.has_encoder_inputs:
                _, count, *_ = self._try_schedule_encoder_inputs(
                    request, start, count, 16384, shift_computed_tokens=1
                )
            count = self._reserve_prefill_lookahead(request, start, count)
            if count and not request.allocate:
                break  # Native KV allocation failed after sizing this candidate.
            if count:
                if new:
                    fresh.append(
                        NS(req_id=request.request_id, num_computed_tokens=start)
                    )
                    self.waiting.remove(request)
                    self.running.append(request)
                    request.status = NS(name="RUNNING")
                else:
                    cached.req_ids.append(request.request_id)
                    cached.num_computed_tokens.append(start)
                request.num_computed_tokens = start + count
                tokens[request.request_id] = count
                budget -= count
        return NS(
            num_scheduled_tokens=tokens,
            scheduled_new_reqs=fresh,
            scheduled_cached_reqs=cached,
            preempted_req_ids=set(),
        )


class _Scheduler(StepLimits, _Native):
    pass


def test_only_new_hot_admissions_consume_slots_and_cold_can_pass():
    hot = [140, 1, 0, 0]
    cold = [0, 1, 0, 0]
    scheduler = _Scheduler(
        _request("blocked", hot, hit=19264, blocked=True),
        _request("probe_pending", hot, hit=19264, skip=True),
        _request("loaded", hot, computed=19264, status=NS(name="WAITING")),
        _request("a", hot, hit=19264),
        _request("b", hot, hit=19264),
        _request(
            "resumed", hot, hit=19264, num_preemptions=1, status=NS(name="PREEMPTED")
        ),
        _request("ordinary", hit=19380),
        _request("cold", cold),
    )
    first = scheduler.schedule(throttle_prefills=False).num_scheduled_tokens
    assert first == {
        "loaded": 140,
        "a": 140,
        "resumed": 140,
        "ordinary": 24,
        "cold": 15940,
    }
    assert [r.request_id for r in scheduler.waiting] == [
        "blocked",
        "probe_pending",
        "b",
    ]
    for key in list(first):
        scheduler.requests.pop(key)
    scheduler.running.clear()
    assert scheduler.schedule().num_scheduled_tokens == {"b": 140}


def test_mixed_budget_accounts_for_native_trim_before_next_encoder():
    cold, hot = [0, 2, 8192, 4096], [140, 2, 8192, 4096]
    scheduler = _Scheduler(
        _request("running", cold, computed=17404, trim=3),
        _request("new", cold),
        _request("hot1", hot, hit=19264),
        _request("hot2", hot, hit=19264),
    )
    counts = scheduler.schedule().num_scheduled_tokens
    # The first request gives back three tokens at native lookahead.
    remaining = 8192 - 2 * 140 - 1997
    assert counts == {"running": 1997, "new": remaining, "hot1": 140, "hot2": 140}
    assert scheduler.encoders["new"] == remaining


def test_unmixed_cold_and_running_decode_retain_native_budget():
    scheduler = _Scheduler(
        _request("decode", [140, 1, 8192, 4096], computed=19404, num_tokens=19408),
        _request("cold", [0, 1, 8192, 4096]),
    )
    assert scheduler.schedule().num_scheduled_tokens == {"decode": 4, "cold": 16380}


def test_mixed_step_protects_cold_floor_when_hot_arrive_first():
    hot, cold = [3000, 0, 8192, 4096], [0, 0, 8192, 4096]
    scheduler = _Scheduler(
        _request("a", hot, hit=16404),
        _request("b", hot, hit=16404),
        _request("cold", cold),
    )
    scheduler.max_num_scheduled_tokens = 8192
    scheduler._trace = object()
    result = scheduler.schedule()
    assert result.num_scheduled_tokens == {"a": 3000, "cold": 4096}
    assert scheduler.waiting == [scheduler.requests["b"]]
    plan = scheduler._mm_plans[id(result)]
    assert plan["held_floor"] == 1 and plan["cold_limit"] == 4096
    assert scheduler._mm_step is None


@pytest.mark.parametrize(
    "fallback", ["unchunked", "encoder", "mamba", "disabled", "malformed"]
)
def test_native_budget_when_chunk_clipping_is_unsafe_or_off(fallback):
    hot, cold = [140, 0, 8192, 4096], [0, 0, 8192, 4096]
    if fallback == "disabled":
        hot, cold = [140, 0, 0, 0], [0, 0, 0, 0]
    elif fallback == "malformed":
        hot = [True, 0, 8192, 4096]
    scheduler = _Scheduler(
        _request("hot", hot, hit=19264),
        _request("cold", cold),
    )
    scheduler.scheduler_config.enable_chunked_prefill = fallback != "unchunked"
    scheduler.scheduler_config.disable_chunked_mm_input = fallback == "encoder"
    scheduler.need_mamba_block_aligned_split = fallback == "mamba"
    assert scheduler.schedule().num_scheduled_tokens == {"hot": 140, "cold": 16244}


def test_step_hints_come_only_from_watched_final_admission():
    stream = ChunkProgress.__new__(ChunkProgress)
    stream.trace = False
    stream.step_limits = True
    stream.tickets = {"local": b"ticket"}
    policy = PrefillPolicy.parse(
        dict(mm_inflight_tokens=45056, mm_chunk_progress=1, mm_step_hot_requests=8)
    )
    params = NS(extra_args={STEP_KEY: [900, 1, 1, 1], "keep": 1})
    stream.tag("other", params, policy, {"hot_work_tokens": 140})
    assert params.extra_args == {"keep": 1}
    for final_cost in (140, 0):
        stream.tag("local", params, policy, {"hot_work_tokens": final_cost})
        assert params.extra_args[STEP_KEY] == [final_cost, 8, 0, 0]
        assert params.extra_args["keep"] == 1


def test_empty_step_with_unavailable_cold_request_cannot_deadlock():
    scheduler = _Scheduler(
        _request("large", [5000, 0, 8192, 4096], hit=14404),
        _request("loading", [0, 0, 8192, 4096], skip=True),
    )
    scheduler.max_num_scheduled_tokens = 8192
    assert not scheduler.schedule().num_scheduled_tokens
    assert scheduler.schedule().num_scheduled_tokens == {"large": 5000}


def test_native_schedule_failure_clears_step(monkeypatch):
    scheduler = _Scheduler(_request("hot", [140, 1, 0, 0], hit=19264))

    def fail(*args, **kwargs):
        raise RuntimeError("engine failed")

    with monkeypatch.context() as patch:
        patch.setattr(_Native, "schedule", fail)
        with pytest.raises(RuntimeError, match="engine failed"):
            scheduler.schedule()
    assert scheduler._mm_step is None
    assert scheduler.schedule().num_scheduled_tokens == {"hot": 140}


def test_grammar_ready_in_this_step_counts_toward_new_hot_limit():
    grammar = NS(name="WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR")
    hot = [140, 1, 0, 0]
    scheduler = _Scheduler(
        _request("blocked", hot, hit=19264, status=grammar, blocked=True),
        _request("first", hot, hit=19264, status=grammar),
        _request("second", hot, hit=19264, status=grammar),
        _request("plain", hot, hit=19264),
    )
    assert scheduler.schedule().num_scheduled_tokens == {"first": 140}
    assert scheduler.requests["blocked"].status is grammar
    assert scheduler.requests["second"].status.name == "WAITING"


def test_one_token_cold_hit_keeps_drafts_and_debits_only_prompt():
    # A cold hint can become an almost complete hit by native lookup time.
    # With two prompt tokens left, accept all four rows, then one more token.
    cold, hot = [0, 0, 142, 2], [140, 0, 142, 2]
    scheduler = _Scheduler(
        _request("padded", cold, hit=19403),
        _request("next", cold),
        _request("exhausted", cold, hit=19403),
        _request("hot", hot, hit=19264),
    )
    scheduler.num_spec_tokens = 3
    result = scheduler.schedule()
    assert result.num_scheduled_tokens == {"padded": 4, "next": 1, "hot": 140}
    assert scheduler.encoders["padded"] == 4
    assert scheduler.encoders["exhausted"] == 0


@pytest.mark.parametrize("short", [0, 1])
def test_cold_floor_reserves_draft_slots_for_both_requests(short):
    scheduler = _Scheduler(
        _request("hot", [140, 0, 4096, 4096], hit=19264),
        _request("cold", [0, 0, 4096, 4096]),
    )
    scheduler.vllm_config = NS(speculative_config=NS(max_num_new_slots_for_drafting=3))
    scheduler.max_num_scheduled_tokens = 4096 + 140 + 2 * 3 - short
    result = scheduler.schedule()
    assert result.num_scheduled_tokens["cold"] == 4096
    assert result.num_scheduled_tokens.get("hot", 0) == (0 if short else 140)


@pytest.mark.parametrize("ready,age", [(1, 0), (0, 3000), (1, 3000)])
def test_cold_step_options_and_admission_clock(monkeypatch, ready, age):
    options = {}
    if ready:
        options["mm_step_cold_ready"] = ready
    if age:
        options["mm_step_cold_age_ms"] = age
    cold = dict(mm_step_cold_tokens=8192, mm_step_cold_min_tokens=4096)
    base = dict(mm_inflight_tokens=45056, mm_chunk_progress=1)
    for missing in (base, cold, {"mm_chunk_progress": 1, **cold}):
        with pytest.raises(ValueError):
            PrefillPolicy.parse({**missing, **options})
    for key in options:
        assert getattr(PrefillPolicy(), key) is None
        for bad in (0, -1, True, 1.5):
            with pytest.raises(ValueError):
                PrefillPolicy.parse({**cold, **base, key: bad})
    with pytest.raises(ValueError):
        PrefillPolicy.parse({**cold, **base, "mm_step_cold_ready": 2})
    policy = PrefillPolicy.parse({**cold, **base, **options})
    monkeypatch.setattr(mm_progress, "time", NS(monotonic=lambda: 105.0))
    stream = ChunkProgress.__new__(ChunkProgress)
    stream.trace = False
    stream.step_limits = True
    stream.tickets = {"r": b"ticket"}
    params = NS(extra_args=None)
    stream.tag("r", params, policy, dict(hot_work_tokens=0, admission_wait_ms=5000))
    assert params.extra_args[STEP_KEY] == [0, 0, 8192, 4096, ready, age, 100000]


@pytest.mark.parametrize("case", ["blocked", "skip", "encoder_zero", "tail", "later"])
def test_ready_charges_only_the_cold_work_that_runs(case):
    cold = _request("cold", [0, 1, 4096, 4096, 1, 0, 100000])
    if case == "tail":
        cold.hit = 18404
    elif case != "later":
        setattr(cold, case, True)
    hot = _request("hot", [5000, 1, 4096, 4096, 1, 0, 100000], hit=14404)
    scheduler = _Scheduler(hot, cold) if case == "later" else _Scheduler(cold, hot)
    scheduler.max_num_scheduled_tokens = 8192
    scheduler._trace = object()
    result = scheduler.schedule()
    actual = {"tail": 1000, "later": 3192}.get(case, 0)
    assert result.num_scheduled_tokens["hot"] == 5000
    assert result.num_scheduled_tokens.get("cold", 0) == actual
    plan = scheduler._mm_plans[id(result)]
    assert plan["held_floor"] == 0 and plan["saved_hold"] == 1
    assert plan["cold_ready"] == int(actual > 0)


def _mixed_step(scheduler):
    # Keep bringing one new same-cost hot request into each scheduling step.
    mark = scheduler.requests["cold"].sampling_params.extra_args[STEP_KEY]
    hot = _request(f"hot{scheduler.current_step}", [140, *mark[1:]], hit=19264)
    scheduler.requests[hot.request_id] = hot
    scheduler.waiting.append(hot)
    return scheduler.schedule()


@pytest.mark.parametrize(
    "ages,expected",
    [
        ([2999] * 3, [6468, 6468, 6468]),
        ([3000] * 2, [9702, 9702]),
        ([2999, 3000], [6468, 12936]),
    ],
)
def test_age_budget_uses_remaining_prompt_and_scheduled_chunks(
    monkeypatch, ages, expected
):
    scheduler = _Scheduler(_request("cold", [0, 0, 4236, 4096, 0, 3000, 100000]))
    clock = NS(now=0)
    monkeypatch.setattr(mm_step, "time", NS(monotonic=lambda: clock.now))
    for age, count in zip(ages, expected):
        clock.now = (100000 + age) / 1000
        result = _mixed_step(scheduler)
        assert result.num_scheduled_tokens["cold"] == count
        assert sum(result.num_scheduled_tokens.values()) == count + 140
    assert scheduler.requests["cold"].num_computed_tokens == 19404


@pytest.mark.parametrize("case", ["skip", "allocation", "rewind", "reused_id"])
def test_cold_history_ignores_uncommitted_or_discarded_steps(monkeypatch, case):
    monkeypatch.setattr(mm_step, "time", NS(monotonic=lambda: 101.0))
    mark = [0, 0, 4236, 4096, 1, 3000, 100000]
    cold = _request("cold", mark, skip=case == "skip", allocate=case != "allocation")
    # Keep native decode active so a failed allocation does not trigger
    # the independent empty-step fallback on the next pass.
    scheduler = _Scheduler(_request("decode", computed=19404, num_tokens=19405), cold)
    scheduler._trace = object()
    result = _mixed_step(scheduler)
    if case in ("skip", "allocation"):
        assert "cold" not in result.num_scheduled_tokens
        assert scheduler._mm_plans[id(result)]["cold_ready"] == 0
        cold.skip = False
        cold.allocate = True
    else:
        assert result.num_scheduled_tokens["cold"] == 6468
        if case == "rewind":
            cold.num_computed_tokens = 0
        else:
            scheduler.running.remove(cold)
            scheduler.requests["cold"] = _request("cold", mark)
            scheduler.waiting.append(scheduler.requests["cold"])
    assert _mixed_step(scheduler).num_scheduled_tokens["cold"] == 6468


def test_age_only_relaxes_the_cap_and_preserves_native_room(monkeypatch):
    monkeypatch.setattr(mm_step, "time", NS(monotonic=lambda: 105.0))
    cold = [0, 0, 12000, 4096, 0, 3000, 100000]
    scheduler = _Scheduler(_request("cold", cold))
    assert _mixed_step(scheduler).num_scheduled_tokens["cold"] == 11860
    scheduler = _Scheduler(_request("cold", cold))
    assert scheduler.schedule().num_scheduled_tokens == {"cold": 16384}
    scheduler = _Scheduler(_request("cold", [0, 0, 4236, 4096, 0, 3000, 100000]))
    scheduler.max_num_scheduled_tokens = 9800
    assert _mixed_step(scheduler).num_scheduled_tokens == {"cold": 9660, "hot0": 140}


def test_saved_hold_includes_hot_work_before_first_cold_candidate():
    hot = [3000, 0, 4096, 4096, 1, 0, 100000]
    scheduler = _Scheduler(
        _request("a", hot, hit=16404),
        _request("b", hot, hit=16404),
        _request("cold", [0, 0, 4096, 4096, 1, 0, 100000], blocked=True),
    )
    scheduler.max_num_scheduled_tokens = 8192
    scheduler._trace = object()
    result = scheduler.schedule()
    assert result.num_scheduled_tokens == {"a": 3000, "b": 3000}
    plan = scheduler._mm_plans[id(result)]
    assert plan["saved_hold"] == 1 and plan["cold_ready"] == plan["cold_limit"] == 0


def test_age_rounds_up_after_native_trim(monkeypatch):
    monkeypatch.setattr(mm_step, "time", NS(monotonic=lambda: 101.0))
    cold = _request("cold", [0, 0, 4236, 4096, 1, 3000, 100000], trim=1)
    scheduler = _Scheduler(cold)
    assert _mixed_step(scheduler).num_scheduled_tokens["cold"] == 6467
    cold.trim = 0
    assert _mixed_step(scheduler).num_scheduled_tokens["cold"] == 6469
    assert _mixed_step(scheduler).num_scheduled_tokens["cold"] == 6468
