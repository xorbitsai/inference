# CI: linux
#
# CPU-only tests for diffusers image continuous batching.  These tests do not
# import diffusers: the coalescer/scheduler are exercised with fake modules so
# they can run in the standard non-GPU CI job.

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ..batching.backend import (
    _CACHE_MISS,
    _UNCACHEABLE,
    DiffusersBatchBackend,
    _cacheable_output,
    _EmbeddingCache,
    _hashable_key,
)
from ..batching.config import ImageBatchingConfig
from ..batching.features import detect_pipeline_capability, request_ineligibility_reason
from ..batching.fusion import (
    BatchCoordinator,
    ForwardCoalescer,
    FusionError,
    fuse_tree,
    rows_of,
    spec_of,
    split_tree,
)
from ..batching.scheduler import (
    BatchingRequest,
    BatchingUnavailableError,
    DiffusionBatchScheduler,
    ImageBatchBackend,
    RequestCancelled,
)
from ..stable_diffusion.core import DiffusionModel


def _config(**overrides) -> ImageBatchingConfig:
    return ImageBatchingConfig(
        enabled=overrides.get("enabled", True),
        max_num_seqs=int(overrides.get("max_num_seqs", 4)),
        max_num_images=int(overrides.get("max_num_images", 8)),
        max_num_pixels=int(overrides.get("max_num_pixels", 8 * 1024 * 1024)),
        delay_ms=float(overrides.get("delay_ms", 1.0)),
        fusion_window_ms=float(overrides.get("fusion_window_ms", 2.0)),
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_config_defaults_and_parsing():
    kwargs = {
        "enable_image_batching": "1",
        "batching_max_size": "3",
        "batching_max_images": 4,
        "batching_max_pixels": 2048 * 2048,
        "batching_delay_ms": "2.5",
    }
    config = ImageBatchingConfig.from_launch_kwargs(kwargs)
    assert config.enabled is True
    assert config.max_num_seqs == 3
    assert config.max_num_images == 4
    assert config.delay_ms == 2.5
    # All batching keys are consumed so they never reach from_pretrained.
    assert kwargs == {}
    # Batching is on by default and can be explicitly disabled.
    assert ImageBatchingConfig.from_launch_kwargs({}).enabled is True
    assert (
        ImageBatchingConfig.from_launch_kwargs({"enable_image_batching": 0}).enabled
        is False
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_image_batching": "maybe"},
        {"enable_image_batching": 1, "batching_max_size": 0},
        {"enable_image_batching": 1, "batching_max_images": "x"},
        {"enable_image_batching": 1, "batching_delay_ms": -1},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ImageBatchingConfig.from_launch_kwargs(kwargs)


_TIMING_OPTIONS = [
    ("batching_delay_ms", "delay_ms"),
    ("batching_fusion_window_ms", "fusion_window_ms"),
    ("batching_text_fusion_window_ms", "text_fusion_window_ms"),
]


@pytest.mark.parametrize("key", [key for key, _ in _TIMING_OPTIONS])
@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        "nan",
        1e13,
        (threading.TIMEOUT_MAX + 1) * 1000,
        pytest.param(10**400, id="int-overflow"),
    ],
)
def test_config_rejects_waits_the_platform_cannot_take(key, value):
    # These options become Condition.wait() timeouts in the scheduler and the
    # coalescer, where an infinite or oversized value kills the waiting thread.
    with pytest.raises(ValueError, match=key):
        ImageBatchingConfig.from_launch_kwargs({key: value})


@pytest.mark.parametrize(("key", "field"), _TIMING_OPTIONS)
def test_config_accepts_the_longest_wait(key, field):
    limit = threading.TIMEOUT_MAX * 1000
    config = ImageBatchingConfig.from_launch_kwargs({key: limit})
    assert getattr(config, field) == limit


# ---------------------------------------------------------------------------
# Fusion helpers
# ---------------------------------------------------------------------------
class _FakeDenoiser(torch.nn.Module):
    def forward(self, sample, timestep, encoder_hidden_states=None, return_dict=False):
        if timestep.dim() == 0:
            timestep = timestep.expand(sample.shape[0])
        out = sample * 2.0 + timestep.view(-1, 1, 1, 1)
        if encoder_hidden_states is not None:
            out = out + encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        return (out,)


def test_fuse_expands_per_row_scalar_timestep():
    samples = [torch.zeros(2, 1), torch.zeros(2, 1)]
    args = fuse_tree(
        [(samples[0], torch.tensor(1.0)), (samples[1], torch.tensor(2.0))],
        rows=[2, 2],
    )
    assert args[0].shape == (4, 1)
    assert torch.equal(args[1], torch.tensor([1.0, 1.0, 2.0, 2.0]))


def test_fuse_keeps_shared_non_batch_tensor():
    ids = torch.arange(6).reshape(2, 3)
    fused = fuse_tree([ids, ids], rows=[4, 4])
    assert fused is ids


def test_fuse_and_split_roundtrip():
    payload = [
        {"latent": torch.randn(2, 4), "meta": [torch.randn(2), None]},
        (torch.tensor(3.0), None),
    ]
    fused = fuse_tree([payload, payload], rows=[2, 2])
    parts = split_tree(fused, [2, 2])
    assert len(parts) == 2
    assert torch.equal(parts[0][0]["latent"], payload[0]["latent"])
    assert torch.equal(parts[1][0]["meta"][0], payload[0]["meta"][0])


def test_fuse_rejects_incompatible_arguments():
    with pytest.raises(FusionError):
        fuse_tree([torch.zeros(2, 3), torch.zeros(2, 4)], rows=[2, 2])
    with pytest.raises(FusionError):
        fuse_tree([torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])], rows=[1, 1])


def test_spec_and_rows_helpers():
    tensor = torch.randn(5, 2)
    assert rows_of(tensor) == 5
    assert spec_of(tensor)[1] == (5, 2)
    assert spec_of(torch.randn(5, 3)) != spec_of(tensor)


def test_coordinator_fuses_concurrent_forward_calls():
    denoiser = _FakeDenoiser()
    coordinator = BatchCoordinator(
        denoiser.forward, window_ms=10.0, max_batch=8, max_rows=16
    )
    results = {}
    threads = []

    def worker(index):
        sample = torch.ones(2, 4, 8, 8) * index
        timestep = torch.tensor(float(index))
        results[index] = coordinator.submit(
            (sample, timestep),
            {"encoder_hidden_states": torch.ones(2, 5, 3) * index},
        )

    for index in range(4):
        thread = threading.Thread(target=worker, args=(index,))
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()

    for index in range(4):
        expected = denoiser(
            torch.ones(2, 4, 8, 8) * index,
            torch.tensor(float(index)),
            encoder_hidden_states=torch.ones(2, 5, 3) * index,
        )[0]
        assert torch.equal(results[index][0], expected)
    assert coordinator.stats["fused_calls"] >= 1
    coordinator.close()


# ---------------------------------------------------------------------------
# Coalescer: a failed collection settles its callers
# ---------------------------------------------------------------------------
# Bound caller waits well below the 600 s timeout in submit().
_PROMPT = 5.0
_FUSION_WINDOW_OPTIONS = ("batching_fusion_window_ms", "batching_text_fusion_window_ms")


class _Unmatchable(int):
    """Call argument whose comparison raises: the collector's matching step fails."""

    def __eq__(self, other):
        raise RuntimeError("cannot compare calls")


def _fail_window_wait(coordinator):
    """Fail one wait with both callers queued, keeping the real lock and events."""
    wait = coordinator._cv.wait
    error = OverflowError("injected fusion window failure")

    def fail_once(timeout=None):
        if len(coordinator._pending) >= 2:
            coordinator._cv.wait = wait
            raise error
        return wait(timeout)

    coordinator._cv.wait = fail_once
    return error


def _forward(sample, tag=None):
    return (sample * 2.0,)


def _submit_together(coordinator, tags):
    outcomes = [None] * len(tags)

    def submit(index, tag):
        try:
            outcomes[index] = coordinator.submit((torch.ones(1, 2),), {"tag": tag})
        except BaseException as exc:  # noqa: BLE001 - the outcome under test
            outcomes[index] = exc

    # A regression must not hold up interpreter exit for 600 s.
    callers = [
        threading.Thread(target=submit, args=(i, tag), daemon=True)
        for i, tag in enumerate(tags)
    ]
    for caller in callers:
        caller.start()
    deadline = time.monotonic() + _PROMPT
    for caller in callers:
        caller.join(max(0.0, deadline - time.monotonic()))
        assert not caller.is_alive(), "submit() did not return"
    return outcomes


def _check_later_call_and_shutdown(coordinator):
    coordinator._thread.join(_PROMPT)
    assert not coordinator._thread.is_alive()
    # The collector is gone: a call made now must not queue behind it.
    (later,) = _submit_together(coordinator, [None])
    assert isinstance(later, tuple), f"later call: {later!r}"
    assert torch.equal(later[0], torch.full((1, 2), 2.0))
    coordinator.close()
    assert coordinator._pending == []


@pytest.mark.timeout(60)
def test_coordinator_failed_window_wait_fails_every_queued_call():
    coordinator = BatchCoordinator(_forward, window_ms=2000.0, max_batch=8, max_rows=16)
    error = _fail_window_wait(coordinator)
    # Both calls are queued when the wait raises; each gets the collector's exception.
    assert _submit_together(coordinator, [None, None]) == [error, error]
    _check_later_call_and_shutdown(coordinator)


@pytest.mark.timeout(60)
def test_coordinator_failed_matching_fails_the_call_it_took_first():
    # The second call ends the window and the collector compares the two calls,
    # after it has chosen the first one: that call must not be lost.
    coordinator = BatchCoordinator(_forward, window_ms=2000.0, max_batch=2, max_rows=16)
    outcomes = _submit_together(coordinator, [_Unmatchable(0), _Unmatchable(0)])
    assert isinstance(outcomes[0], RuntimeError) and outcomes[0] is outcomes[1]
    assert str(outcomes[0]) == "cannot compare calls"
    _check_later_call_and_shutdown(coordinator)


class _TinyPipeline:
    _execution_device = "cpu"

    def __init__(self):
        self.unet = _FakeDenoiser()
        self.text_encoder = torch.nn.Identity()
        self.scheduler = object()

    def __call__(self, prompt, **kwargs):
        hidden = self.text_encoder(torch.ones(1, 2, 3))
        (sample,) = self.unet(torch.zeros(1, 4, 2, 2), torch.tensor(0.0), hidden)
        assert torch.all(sample == 1)
        return SimpleNamespace(images=[f"image-{prompt}"])


class _TinyBackend(DiffusersBatchBackend):
    def format(self, request, images):
        return {"data": images}


async def _task_outcomes(tasks):
    await asyncio.wait(tasks, timeout=_PROMPT)
    return [
        "hang" if not task.done() else task.exception() or task.result()
        for task in tasks
    ]


@pytest.mark.timeout(90)
@pytest.mark.parametrize("option", _FUSION_WINDOW_OPTIONS)
def test_failed_collection_fails_queued_requests_and_batching_stays_usable(option):
    windows = {key: 2000.0 if key == option else 0.0 for key in _FUSION_WINDOW_OPTIONS}
    model = _diffusion_model(batching_max_size=4, **windows)
    model._model = _TinyPipeline()
    backend = _TinyBackend(model, model._batching_config)
    scheduler = _make_scheduler(backend, model._batching_config)
    scheduler.start()
    coordinator, other = backend._coordinator, backend._text_coordinators[0]
    if option == "batching_text_fusion_window_ms":
        coordinator, other = other, coordinator
    # More requests "active" than are queued: the collector always waits in its window.
    coordinator._active_provider = lambda: 4
    error = _fail_window_wait(coordinator)

    async def main():
        try:
            requests = [_submit_request(scheduler, name) for name in ("one", "two")]
            assert await _task_outcomes(requests) == [error, error]
            # A request after the failure is served; the other coalescer is unaffected.
            later = _submit_request(scheduler, "later")
            assert await _task_outcomes([later]) == [{"data": ["image-p"]}]
            coordinator._thread.join(_PROMPT)
            assert coordinator._closed and not coordinator._thread.is_alive()
            assert other._thread.is_alive() and not other._closed
        finally:
            await asyncio.to_thread(scheduler.shutdown, 2)

    asyncio.run(main())
    # Shutdown joined the workers and closed the backend.
    assert backend._coordinator is None and not other._thread.is_alive()
    assert not scheduler._control_thread.is_alive()
    assert all(not thread.is_alive() for thread in scheduler._worker_threads)
    assert scheduler.stats["errors"] == 2 and scheduler.stats["completed"] == 1


class _SequenceFirstEncoder(torch.nn.Module):
    # Same contract as ChatGLM, the text encoder of Kolors.
    def forward(self, input_ids=None, attention_mask=None):
        hidden = input_ids.float()[:, None, :, None]
        mask = attention_mask.bool()[:, None, None, :]
        hidden = torch.nn.functional.scaled_dot_product_attention(
            hidden, hidden, hidden, attn_mask=mask
        )
        return hidden[:, 0].transpose(0, 1)  # [sequence, batch, hidden]


@pytest.mark.timeout(90)
def test_kolors_requests_that_start_together_encode_their_own_prompt():
    class KolorsPipeline(_TinyPipeline):
        def __init__(self):
            super().__init__()
            self.vae = None
            self.text_encoder = _SequenceFirstEncoder()
            self.start = threading.Barrier(2, timeout=_PROMPT)

        def __call__(self, prompt, **kwargs):
            self.start.wait()
            # Both requests encode the same (empty) negative prompt.
            tokens = torch.ones(1, 3, dtype=torch.long)
            hidden = self.text_encoder(input_ids=tokens, attention_mask=tokens)
            assert hidden.shape == (3, 1, 1)
            return SimpleNamespace(images=["image"])

    model = _diffusion_model(batching_max_size=2, batching_text_fusion_window_ms=2000.0)
    model._model = KolorsPipeline()
    backend = _TinyBackend(model, model._batching_config)
    scheduler = _make_scheduler(backend, model._batching_config)
    scheduler.start()

    async def main():
        try:
            requests = [_submit_request(scheduler, name) for name in ("one", "two")]
            return await _task_outcomes(requests)
        finally:
            await asyncio.to_thread(scheduler.shutdown, 2)

    assert asyncio.run(main()) == [{"data": ["image"]}] * 2


# ---------------------------------------------------------------------------
# Capability / eligibility
# ---------------------------------------------------------------------------
def _fake_model(pipeline, config=None, **attributes):
    model = SimpleNamespace(
        _batching_config=config or _config(),
        _model=pipeline,
        _lightning_scheduler=None,
        _lora_model=None,
        _deepcache_helper=None,
        _has_bnb_quantization=False,
        _gguf_model_path=None,
        _kwargs={},
        _controlnet_models={},
    )
    for key, value in attributes.items():
        setattr(model, key, value)
    return model


def test_detect_capability_supported_pipeline():
    pipeline_class = type("StableDiffusionPipeline", (), {})
    pipeline = pipeline_class()
    pipeline.unet = _FakeDenoiser()
    assert detect_pipeline_capability(_fake_model(pipeline)) is None


def test_detect_capability_rejects_custom_pipeline():
    pipeline = type("SomeCustomPipeline", (), {})()
    pipeline.unet = _FakeDenoiser()
    reason = detect_pipeline_capability(_fake_model(pipeline))
    assert reason is not None and "not supported by image batching" in reason


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("_lightning_scheduler", object()),
        ("_lora_model", [object()]),
        ("_has_bnb_quantization", True),
        ("_gguf_model_path", "/tmp/model.gguf"),
    ],
)
def test_detect_capability_rejects_unsupported_state(attribute, value):
    pipeline = type("StableDiffusionPipeline", (), {})()
    pipeline.unet = _FakeDenoiser()
    model = _fake_model(pipeline, **{attribute: value})
    assert detect_pipeline_capability(model) is not None


def test_request_ineligibility_reasons():
    model = _fake_model(type("StableDiffusionPipeline", (), {})())
    assert request_ineligibility_reason(model, {}, 1) is None
    assert "batching_max_images" in request_ineligibility_reason(model, {}, 99)
    assert "LoRA" in request_ineligibility_reason(model, {"loras": [object()]}, 1)
    assert "output_type" in request_ineligibility_reason(
        model, {"output_type": "latent"}, 1
    )
    assert "callbacks" in request_ineligibility_reason(
        model, {"callback_on_step_end": object()}, 1
    )
    disabled = _fake_model(
        type("StableDiffusionPipeline", (), {})(),
        config=_config(enabled=False),
    )
    assert request_ineligibility_reason(disabled, {}, 1) is not None


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
class _FakeBackend(ImageBatchBackend):
    max_rows = 16

    def __init__(self, delay=0.02, fail_ids=(), pool_size=None):
        self.delay = delay
        self.fail_ids = set(fail_ids)
        self.active = 0
        self.max_active = 0
        self.start_order = []
        self._lock = threading.Lock()
        self.prepared = False
        self.closed = False
        if pool_size is not None:
            self.pool_size = pool_size

    def prepare(self):
        self.prepared = True

    def close(self):
        self.closed = True

    def run(self, request):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.start_order.append(request.request_id)
        try:
            time.sleep(self.delay)
            if request.request_id in self.fail_ids:
                raise RuntimeError(f"boom: {request.request_id}")
            return [f"image-{request.request_id}"]
        finally:
            with self._lock:
                self.active -= 1

    def format(self, request, images):
        return {"data": images}


def _make_scheduler(backend, config=None, **kwargs):
    return DiffusionBatchScheduler(config or _config(), backend, **kwargs)


def test_scheduler_runs_requests_concurrently():
    backend = _FakeBackend()
    scheduler = _make_scheduler(backend)

    async def main():
        scheduler.start()
        try:
            results = await asyncio.gather(
                *[
                    scheduler.submit(
                        prompt="p",
                        n=1,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={"request_id": f"r{i}"},
                    )
                    for i in range(4)
                ]
            )
        finally:
            scheduler.shutdown()
        return results

    results = asyncio.run(main())
    assert backend.prepared and backend.closed
    assert len(results) == 4
    assert results[0] == {"data": ["image-r0"]}
    assert backend.max_active >= 2
    assert scheduler.stats["completed"] == 4


def test_scheduler_admission_respects_image_budget():
    backend = _FakeBackend(delay=0.02)
    scheduler = _make_scheduler(
        backend, _config(max_num_seqs=4, max_num_images=2, max_num_pixels=10**9)
    )

    async def main():
        scheduler.start()
        try:
            await asyncio.gather(
                *[
                    scheduler.submit(
                        prompt="p",
                        n=2,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={"request_id": f"b{i}"},
                    )
                    for i in range(2)
                ]
            )
        finally:
            scheduler.shutdown()

    asyncio.run(main())
    assert backend.max_active == 1
    assert scheduler.stats["completed"] == 2


def test_scheduler_cancel_waiting_request():
    backend = _FakeBackend(delay=0.5)
    scheduler = _make_scheduler(backend, _config(max_num_seqs=1))

    async def main():
        scheduler.start()
        first = asyncio.create_task(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={"request_id": "first"},
            )
        )
        await asyncio.sleep(0.05)
        second = asyncio.create_task(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={"request_id": "second"},
            )
        )
        await asyncio.sleep(0.05)
        assert scheduler.cancel("second") == "DONE"
        with pytest.raises(asyncio.CancelledError):
            await second
        await first
        scheduler.shutdown()

    asyncio.run(main())
    assert scheduler.stats["cancelled"] >= 1


def test_scheduler_isolates_request_errors():
    backend = _FakeBackend(delay=0.01, fail_ids={"bad"})
    scheduler = _make_scheduler(backend)

    async def main():
        scheduler.start()
        try:
            results = await asyncio.gather(
                *[
                    scheduler.submit(
                        prompt="p",
                        n=1,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={"request_id": request_id},
                    )
                    for request_id in ("ok", "bad")
                ],
                return_exceptions=True,
            )
        finally:
            scheduler.shutdown()
        return results

    results = asyncio.run(main())
    assert results[0] == {"data": ["image-ok"]}
    assert isinstance(results[1], RuntimeError)
    assert scheduler.stats["errors"] == 1


def test_scheduler_submit_requires_started_scheduler():
    scheduler = _make_scheduler(_FakeBackend())
    with pytest.raises(BatchingUnavailableError):
        asyncio.run(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={},
            )
        )


def test_scheduler_submit_after_shutdown_raises():
    scheduler = _make_scheduler(_FakeBackend())
    scheduler.start()
    scheduler.shutdown()
    with pytest.raises(BatchingUnavailableError):
        asyncio.run(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={},
            )
        )


def test_scheduler_failed_start_can_be_shutdown():
    backend = _FakeBackend()
    backend.prepare = Mock(side_effect=RuntimeError("prepare failed"))
    scheduler = _make_scheduler(backend)
    with pytest.raises(RuntimeError):
        scheduler.start()
    scheduler.shutdown()
    assert backend.closed is True


def test_scheduler_hands_gate_to_waiting_serial_fallback():
    backend = _FakeBackend(delay=0.4)
    gate = threading.RLock()
    serial_waiting = Mock(return_value=0)
    scheduler = _make_scheduler(
        backend,
        _config(max_num_seqs=2, max_num_images=8, delay_ms=0.1),
        execution_gate=gate,
        serial_waiting_provider=serial_waiting,
    )
    acquired = threading.Event()
    started_at_acquire = []

    async def main():
        scheduler.start()
        try:
            tasks = [
                asyncio.create_task(
                    scheduler.submit(
                        prompt="p",
                        n=1,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={"request_id": f"batch-{index}"},
                    )
                )
                for index in range(6)
            ]
            # Let the scheduler admit the first wave, then simulate a serial
            # fallback caller waiting for the execution gate.
            await asyncio.sleep(0.05)
            serial_waiting.return_value = 1

            def fallback():
                with gate:
                    started_at_acquire.append(len(backend.start_order))
                    acquired.set()

            thread = threading.Thread(target=fallback)
            thread.start()
            assert await asyncio.to_thread(acquired.wait, 5)
            serial_waiting.return_value = 0
            thread.join(timeout=5)
            await asyncio.gather(*tasks)
        finally:
            scheduler.shutdown()

    asyncio.run(main())
    # The fallback must run while only the first wave was dispatched: the
    # scheduler pauses admission instead of letting batches starve it.
    assert started_at_acquire and started_at_acquire[0] <= 2
    assert scheduler.stats["completed"] == 6


def test_cancel_waiting_request_allows_same_id_retry():
    backend = _FakeBackend(delay=0.1)
    scheduler = _make_scheduler(backend, _config(max_num_seqs=1))

    async def main():
        scheduler.start()
        try:
            first = asyncio.create_task(
                scheduler.submit(
                    prompt="p",
                    n=1,
                    size="512*512",
                    response_format="b64_json",
                    generate_kwargs={"request_id": "first"},
                )
            )
            await asyncio.sleep(0.02)
            second = asyncio.create_task(
                scheduler.submit(
                    prompt="p",
                    n=1,
                    size="512*512",
                    response_format="b64_json",
                    generate_kwargs={"request_id": "retry"},
                )
            )
            await asyncio.sleep(0.02)
            assert scheduler.cancel("retry") == "DONE"
            third = asyncio.create_task(
                scheduler.submit(
                    prompt="p",
                    n=1,
                    size="512*512",
                    response_format="b64_json",
                    generate_kwargs={"request_id": "retry"},
                )
            )
            results = await asyncio.gather(first, second, third, return_exceptions=True)
            return results
        finally:
            scheduler.shutdown()

    results = asyncio.run(main())
    assert len(results) == 3


def test_finalize_completed_output_wins_over_late_abort():
    scheduler = _make_scheduler(_FakeBackend())
    finished_result = {}

    async def main():
        loop = asyncio.get_running_loop()
        request = BatchingRequest(
            request_id="completed",
            prompt="p",
            n=1,
            size="512*512",
            response_format="b64_json",
            generate_kwargs={},
            progressor=None,
            future=loop.create_future(),
            loop=loop,
            submitted_at=time.monotonic(),
        )
        request.cancel_event.set()
        scheduler._ids[request.request_id] = request
        scheduler._finished.append((request, ["image"], None, False))
        to_resolve = scheduler._finalize_locked()
        finished_result.update(
            completed=scheduler.stats["completed"],
            cancelled=scheduler.stats["cancelled"],
            resolve=to_resolve,
        )

    asyncio.run(main())
    assert finished_result["completed"] == 1
    assert finished_result["cancelled"] == 0
    _, images, error, cancelled = finished_result["resolve"][0]
    assert images == ["image"] and error is None and cancelled is False


def test_ensure_serialization_lock_restores_actor_lock():
    from xinference.core.model import ModelActor

    actor = ModelActor.__new__(ModelActor)
    actor._lock = None
    actor._model = SimpleNamespace(allow_batch=False)
    ModelActor._ensure_serialization_lock(actor)
    assert actor._lock is not None

    batching_actor = ModelActor.__new__(ModelActor)
    batching_actor._lock = None
    batching_actor._model = SimpleNamespace(allow_batch=True)
    ModelActor._ensure_serialization_lock(batching_actor)
    assert batching_actor._lock is None


# ---------------------------------------------------------------------------
# DiffusionModel integration
# ---------------------------------------------------------------------------
def _diffusion_model(**kwargs):
    spec = SimpleNamespace(
        model_ability=["text2image"],
        default_generate_config={},
        default_model_config={},
        model_name="test-model",
    )
    return DiffusionModel("test", model_spec=spec, **kwargs)


def test_text_to_image_uses_serial_path_without_scheduler():
    model = _diffusion_model()
    model._call_model = Mock(return_value={"data": ["serial"]})
    result = asyncio.run(model.text_to_image("a cat", n=1, size="512*512"))
    assert result == {"data": ["serial"]}
    model._call_model.assert_called_once()


def test_text_to_image_routes_to_batching_scheduler():
    model = _diffusion_model(enable_image_batching=True)
    scheduler = Mock()
    scheduler.started = True
    submitted = {}

    async def submit(**kwargs):
        submitted.update(kwargs)
        return {"data": ["batched"]}

    scheduler.submit = submit
    model._batching_scheduler = scheduler
    model._call_model = Mock(side_effect=AssertionError("serial path used"))
    result = asyncio.run(model.text_to_image("a cat", n=1, size="512*512"))
    assert result == {"data": ["batched"]}
    assert submitted["prompt"] == "a cat"
    assert submitted["generate_kwargs"]["width"] == 512
    assert submitted["generate_kwargs"]["height"] == 512


def test_abort_request_routes_to_batching_scheduler():
    model = _diffusion_model(enable_image_batching=True)
    scheduler = Mock()
    scheduler.cancel = Mock(return_value="DONE")
    model._batching_scheduler = scheduler
    assert asyncio.run(model.abort_request("req-1")) == "DONE"
    scheduler.cancel.assert_called_once_with("req-1")


def test_stop_shuts_down_batching_scheduler():
    model = _diffusion_model(enable_image_batching=True)
    scheduler = Mock()
    model._batching_scheduler = scheduler
    model.stop()
    scheduler.shutdown.assert_called_once()
    assert model._batching_scheduler is None


def test_diffusion_model_stays_picklable_with_batching_enabled():
    # The model instance is pickled from the supervisor to the worker before
    # load(); none of the batching state may introduce unpicklable locks.
    import pickle

    model = _diffusion_model(enable_image_batching=True)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.allow_batch is True
    assert restored._batching_config.enabled is True
    assert restored._batching_scheduler is None
    # The execution gate is created lazily after unpickling.
    assert restored._execution_gate is not None


def test_image_batching_is_enabled_by_default():
    model = _diffusion_model()
    assert model._batching_config.enabled is True
    assert model.allow_batch is True

    disabled = _diffusion_model(enable_image_batching=0)
    assert disabled._batching_config.enabled is False
    assert disabled.allow_batch is False


def test_failed_capability_detection_restores_serial_lock_flag():
    model = _diffusion_model()
    assert model.allow_batch is True
    # No pipeline is loaded in this test, so capability detection fails.
    model._init_image_batching()
    assert model.allow_batch is False
    assert model._batching_disabled_reason


def test_replica_autoscaling_disables_batching_instead_of_rejecting():
    model = _diffusion_model()
    model.validate_serialized_replica_admission()
    assert model._batching_config.enabled is False
    assert model.allow_batch is False


def test_image_batching_start_failure_does_not_break_load(monkeypatch):
    import xinference.model.image.batching.backend as batching_backend
    import xinference.model.image.stable_diffusion.core as core_module

    class _BoomBackend:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("backend construction failed")

    monkeypatch.setattr(core_module, "detect_pipeline_capability", lambda model: None)
    monkeypatch.setattr(batching_backend, "DiffusersBatchBackend", _BoomBackend)

    model = _diffusion_model()
    model._init_image_batching()
    assert model._batching_scheduler is None
    assert model.allow_batch is False
    assert model._batching_disabled_reason == "failed to start batching runtime"


# ---------------------------------------------------------------------------
# Review regressions: pipeline allowlist, budget/fairness fixes
# ---------------------------------------------------------------------------
def test_supported_pipeline_families_are_batched():
    pipeline = type("FluxPipeline", (), {})()
    pipeline.unet = _FakeDenoiser()
    assert detect_pipeline_capability(_fake_model(pipeline)) is None


def test_unknown_pipeline_falls_back_to_serial():
    pipeline = type("SomeCustomPipeline", (), {})()
    pipeline.unet = _FakeDenoiser()
    reason = detect_pipeline_capability(_fake_model(pipeline))
    assert reason is not None and "not supported by image batching" in reason


def test_hunyuan_dit_pipeline_is_supported():
    pipeline = type("HunyuanDiTPipeline", (), {})()
    pipeline.unet = _FakeDenoiser()
    assert detect_pipeline_capability(_fake_model(pipeline)) is None


def test_request_eligibility_allows_explicit_lightning_false():
    model = _fake_model(type("StableDiffusionPipeline", (), {})())
    assert request_ineligibility_reason(model, {"use_lightning": False}, 1) is None
    assert request_ineligibility_reason(model, {"use_lightning": True}, 1) is not None


def test_scheduler_skips_requests_blocked_by_the_queue_head():
    backend = _FakeBackend(delay=0.05)
    config = _config(
        max_num_seqs=2, max_num_images=3, max_num_pixels=10**9, delay_ms=0.1
    )
    scheduler = _make_scheduler(backend, config)

    async def main():
        scheduler.start()
        try:
            await asyncio.gather(
                *[
                    scheduler.submit(
                        prompt="p",
                        n=n,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={"request_id": request_id},
                    )
                    for request_id, n in (("head", 2), ("blocked", 2), ("small", 1))
                ]
            )
        finally:
            scheduler.shutdown()

    asyncio.run(main())
    assert scheduler.stats["completed"] == 3
    # "blocked" cannot fit next to "head"; "small" must not wait behind it.
    assert set(backend.start_order[:2]) == {"head", "small"}
    assert backend.start_order[-1] == "blocked"


def test_scheduler_row_budget_counts_classifier_free_guidance_rows():
    backend = _FakeBackend(delay=0.05)
    config = _config(max_num_seqs=16, max_num_images=8, max_num_pixels=10**9)
    scheduler = _make_scheduler(backend, config)

    async def main():
        scheduler.start()
        try:
            await asyncio.gather(
                *[
                    scheduler.submit(
                        prompt="p",
                        n=1,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={
                            "request_id": f"cfg-{index}",
                            "guidance_scale": 7.5,
                        },
                    )
                    for index in range(9)
                ]
            )
        finally:
            scheduler.shutdown()

    asyncio.run(main())
    # Each guided request contributes two rows; max_fused_rows is 2 * 8.
    assert backend.max_active == 8
    assert scheduler.stats["completed"] == 9


def test_scheduler_respects_backend_pool_size():
    backend = _FakeBackend(delay=0.05, pool_size=1)
    scheduler = _make_scheduler(backend, _config(max_num_seqs=4))

    async def main():
        scheduler.start()
        try:
            await asyncio.gather(
                *[
                    scheduler.submit(
                        prompt="p",
                        n=1,
                        size="512*512",
                        response_format="b64_json",
                        generate_kwargs={"request_id": f"pool-{index}"},
                    )
                    for index in range(3)
                ]
            )
        finally:
            scheduler.shutdown()

    asyncio.run(main())
    assert backend.max_active == 1
    assert scheduler.stats["completed"] == 3


def _submit_request(scheduler, request_id, n=1, size="64*64"):
    return asyncio.create_task(
        scheduler.submit(
            prompt="p",
            n=n,
            size=size,
            response_format="b64_json",
            generate_kwargs={"request_id": request_id},
        )
    )


class _OOMDenoiser(_FakeDenoiser):
    def __init__(self, fail_forwards: int, error_type: type[RuntimeError]):
        super().__init__()
        self._fail_forwards = fail_forwards
        self._error_type = error_type
        self.forward_sizes: list[int] = []
        self.errors: list[RuntimeError] = []

    def forward(self, sample: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor]:
        self.forward_sizes.append(sample.shape[0])
        if len(self.errors) < self._fail_forwards:
            error = self._error_type("CUDA Out Of Memory (injected)")
            self.errors.append(error)
            raise error
        return super().forward(sample, *args, **kwargs)


class _CoalescedOOMBackend(_FakeBackend):
    def __init__(
        self, *, fail_forwards: int = 1, error_type: type[RuntimeError] = RuntimeError
    ):
        super().__init__(delay=0)
        self.denoiser = _OOMDenoiser(fail_forwards, error_type)
        self._active_requests = 0
        self.peak_active = 0

    def prepare(self) -> None:
        super().prepare()
        self._coordinator = BatchCoordinator(
            self.denoiser.forward,
            window_ms=1000.0,
            active_provider=lambda: self._active_requests,
        )
        self._coalescer = ForwardCoalescer(self.denoiser, self._coordinator)
        self._coalescer.install()

    def set_active_requests(self, count: int) -> None:
        self._active_requests = count
        self.peak_active = max(self.peak_active, count)

    def run(self, request: BatchingRequest):
        self._coalescer.tls.active = True
        try:
            self.denoiser(torch.zeros(1, 1, 1, 1), torch.tensor(1.0))
        finally:
            self._coalescer.tls.active = False
        return super().run(request)

    def close(self) -> None:
        self._coalescer.uninstall()
        self._coordinator.close()
        super().close()


async def _run_oom_bursts(backend: _CoalescedOOMBackend, *burst_sizes: int):
    scheduler = _make_scheduler(backend, _config(max_num_seqs=8, delay_ms=50.0))
    outcomes = []
    scheduler.start()
    try:
        for burst, count in enumerate(burst_sizes):
            backend.peak_active = 0
            results = await asyncio.wait_for(
                asyncio.gather(
                    *[_submit_request(scheduler, f"{burst}-{i}") for i in range(count)],
                    return_exceptions=True,
                ),
                timeout=10,
            )
            outcomes.append((results, scheduler.describe_stats(), backend.peak_active))
    finally:
        scheduler.shutdown()
    return outcomes


@pytest.mark.timeout(30)
@pytest.mark.parametrize("error_type", [RuntimeError, torch.cuda.OutOfMemoryError])
def test_scheduler_backs_off_once_for_a_fused_oom(error_type, monkeypatch):
    backend = _CoalescedOOMBackend(error_type=error_type)
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    [(results, stats, _)] = asyncio.run(_run_oom_bursts(backend, 4))

    assert backend.denoiser.forward_sizes == [4]
    [error] = backend.denoiser.errors
    assert type(error) is error_type
    assert all(result is error for result in results)
    assert stats["errors"] == 4
    assert stats["oom_backoffs"] == 1
    assert stats["max_num_seqs_current"] == 4
    empty_cache.assert_called_once_with()


@pytest.mark.timeout(30)
def test_scheduler_backs_off_for_independent_ooms():
    backend = _CoalescedOOMBackend(fail_forwards=2)

    (first, first_stats, _), (second, second_stats, _) = asyncio.run(
        _run_oom_bursts(backend, 2, 2)
    )

    assert backend.denoiser.forward_sizes == [2, 2]
    first_error, second_error = backend.denoiser.errors
    assert first_error is not second_error
    assert str(first_error) == str(second_error)
    assert all(result is first_error for result in first)
    assert all(result is second_error for result in second)
    assert second_stats["oom_backoffs"] == 2
    assert first_stats["oom_backoffs"] == 1
    assert first_stats["max_num_seqs_current"] == 4
    assert second_stats["max_num_seqs_current"] == 2


@pytest.mark.timeout(30)
def test_scheduler_keeps_reduced_concurrency_after_fused_oom():
    backend = _CoalescedOOMBackend()

    (failed, _, _), (clean, stats, peak_active) = asyncio.run(
        _run_oom_bursts(backend, 4, 6)
    )

    [error] = backend.denoiser.errors
    assert backend.denoiser.forward_sizes[0] == 4
    assert all(result is error for result in failed)
    assert clean == [{"data": [f"image-1-{i}"]} for i in range(6)]
    assert peak_active == 4
    assert stats["max_num_seqs_current"] == 4
    assert stats["oom_backoffs"] == 1


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("n", "size", "action"),
    [
        (2, "64*64", "run"),
        (1, "128*128", "run"),
        (2, "64*64", "cancel"),
        (1, "128*128", "serial"),
    ],
)
def test_scheduler_reserves_capacity_after_two_younger_admissions(n, size, action):
    younger = ("small-0", "small-1", "small-2")
    gates = {name: threading.Event() for name in ("first", "target", "next", *younger)}
    entered = {name: threading.Event() for name in gates}

    class Backend(_FakeBackend):
        def run(self, request):
            entered[request.request_id].set()
            assert gates[request.request_id].wait(10)
            return [request.request_id]

    serial = threading.Event()
    gate = threading.RLock()
    scheduler = _make_scheduler(
        Backend(pool_size=2),
        _config(
            max_num_seqs=4, max_num_images=2, max_num_pixels=3 * 64 * 64, delay_ms=0
        ),
        execution_gate=gate,
        serial_waiting_provider=serial.is_set,
    )

    def active():
        with scheduler._cv:
            return set(scheduler._active)

    async def main():
        scheduler.start()
        tasks = {
            "first": _submit_request(scheduler, "first"),
            "target": _submit_request(scheduler, "target", n, size),
        }
        if action == "run":
            # Both queued heads have been passed when the first one runs.
            tasks["next"] = _submit_request(scheduler, "next", size="128*128")
        tasks.update({name: _submit_request(scheduler, name) for name in younger})

        async def finish(name):
            gates[name].set()
            await tasks[name]

        try:
            assert await asyncio.to_thread(entered["small-0"].wait, 5)
            await finish("small-0")
            assert active() == {"first", "small-1"}
            await finish("small-1")
            # The effective pool size is two. Leave the free slot for target.
            assert active() == {"first"}

            if action == "cancel":
                assert scheduler.cancel("target") == "DONE"
                with pytest.raises(asyncio.CancelledError):
                    await tasks["target"]
                assert active() == {"first", "small-2"}
            else:
                if action == "serial":
                    serial.set()
                await finish("first")
                if action == "serial":
                    assert gate.acquire(timeout=5)
                    try:
                        assert not active()
                    finally:
                        gate.release()
                        serial.clear()
                assert await asyncio.to_thread(entered["target"].wait, 5)
                assert active() == {"target"}
                await finish("target")
                if "next" in tasks:
                    assert active() == {"next"}
                    await finish("next")
                assert active() == {"small-2"}
            await finish("small-2")
        finally:
            serial.clear()
            for event in gates.values():
                event.set()
            scheduler.shutdown()
            await asyncio.gather(*tasks.values(), return_exceptions=True)

    asyncio.run(main())


@pytest.mark.timeout(30)
def test_scheduler_runs_a_single_request_above_the_pixel_budget():
    scheduler = _make_scheduler(_FakeBackend(), _config(max_num_pixels=1))

    async def main():
        scheduler.start()
        try:
            assert await _submit_request(scheduler, "solo") == {"data": ["image-solo"]}
        finally:
            scheduler.shutdown()

    asyncio.run(main())


# ---------------------------------------------------------------------------
# Prompt embedding cache / performance switches
# ---------------------------------------------------------------------------
def test_embedding_cache_key_is_order_insensitive_and_rejects_tensors():
    first = _hashable_key(("prompt", {"b": 2, "a": 1}))
    second = _hashable_key(("prompt", {"a": 1, "b": 2}))
    assert first == second and first is not _UNCACHEABLE
    assert _hashable_key(torch.zeros(2)) is _UNCACHEABLE
    assert _hashable_key(threading.Lock()) is _UNCACHEABLE
    assert _cacheable_output((torch.zeros(2), None))
    assert not _cacheable_output(object())


def test_embedding_cache_lru_and_stats():
    cache = _EmbeddingCache(2)
    assert cache.get("a") is _CACHE_MISS
    cache.put("a", torch.zeros(2))
    cache.put("b", torch.ones(2))
    assert torch.equal(cache.get("a"), torch.zeros(2))
    cache.put("c", torch.ones(3))
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["entries"] == 2
    assert stats["evictions"] == 1


def test_batching_config_performance_switches():
    defaults = ImageBatchingConfig.from_launch_kwargs({"enable_image_batching": 1})
    assert defaults.embedding_cache_size == 16
    assert defaults.coalesce_text_encoder is True
    assert defaults.text_fusion_window_ms == 2.0
    assert defaults.vae_decode_overlap is True

    disabled = ImageBatchingConfig.from_launch_kwargs(
        {
            "enable_image_batching": 1,
            "batching_embedding_cache_size": 0,
            "batching_coalesce_text_encoder": "0",
            "batching_text_fusion_window_ms": 0.5,
            "batching_vae_decode_overlap": "false",
        }
    )
    assert disabled.embedding_cache_size == 0
    assert disabled.coalesce_text_encoder is False
    assert disabled.text_fusion_window_ms == 0.5
    assert disabled.vae_decode_overlap is False


def test_split_tree_preserves_model_output_like_dataclass():
    import dataclasses

    @dataclasses.dataclass
    class _FakeModelOutput(dict):
        tensor: torch.Tensor = None
        other: object = None

    output = _FakeModelOutput(tensor=torch.zeros(2, 3), other=None)
    parts = split_tree(output, [2])
    assert isinstance(parts[0], _FakeModelOutput)
    assert parts[0].tensor.shape == (2, 3)
    assert parts[0].other is None


# ---------------------------------------------------------------------------
# Optimization helpers (prompt cache / text coalescing / VAE decode)
# ---------------------------------------------------------------------------
def test_cached_encode_prompt_hits_and_bypasses_tensor_arguments():
    calls = []

    def encode_prompt(prompt, num_images_per_prompt, negative_prompt=None):
        calls.append(prompt)
        return (torch.zeros(2, 3), None)

    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    backend._embedding_cache = _EmbeddingCache(4)
    wrapped = backend._make_cached_encode_prompt(encode_prompt)

    first = wrapped("prompt-a", 1)
    second = wrapped("prompt-a", 1)
    assert len(calls) == 1
    assert second is first

    wrapped("prompt-b", 1)
    assert len(calls) == 2

    # A tensor argument makes the result un-cacheable (and must not be hashed).
    wrapped("prompt-a", torch.zeros(1))
    assert len(calls) == 3


def test_install_vae_decode_falls_back_without_cuda_stream():
    class _FakeVae:
        def __init__(self):
            self.calls = 0

        def decode(self, latents, return_dict=False):
            self.calls += 1
            return latents * 2

    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    backend._vae_lock = threading.Lock()
    backend._decode_stream = None
    backend._vae_overlap_enabled = True
    backend._vae_modules = []

    vae = _FakeVae()
    backend._install_vae_decode(vae)
    result = vae.decode(torch.ones(1))
    assert torch.equal(result, torch.full((1,), 2.0))
    assert vae.calls == 1


def test_step_callback_reports_full_local_progress():
    events = []

    class _Progressor:
        def set_progress(self, progress, info=None):
            events.append(progress)

    pipeline = SimpleNamespace(
        num_timesteps=20,
        scheduler=SimpleNamespace(timesteps=list(range(20))),
    )
    request = SimpleNamespace(
        progressor=_Progressor(),
        steps_done=0,
        generate_kwargs={"num_inference_steps": 20},
        cancel_event=threading.Event(),
    )
    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    callback = backend._make_step_callback(pipeline, request)

    callback(pipeline, 0, 0.0, {})
    callback(pipeline, 19, 0.0, {})
    assert events[0] == 0.05
    # The serial path reports up to 1.0; the outer Progressor context owns
    # the final transition, so the batching callback must not cap at 0.99.
    assert events[-1] == 1.0
    assert request.steps_done == 20


def test_text_encoder_coalescer_install_and_teardown():
    class _TextEncoder(torch.nn.Module):
        def forward(self, values):
            return values + 1

    module = _TextEncoder()
    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    backend._config = _config(coalesce_text_encoder=True)
    backend._pipeline = SimpleNamespace(text_encoder=module)
    backend._text_forwards = []
    backend._text_coordinators = []
    backend._text_attrs = []
    backend._active_requests = 0
    backend._install_text_encoder_coalescers()
    try:
        assert backend._text_attrs == ["text_encoder"]
        assert module(torch.zeros(1)).item() == 1.0  # inactive: passthrough
        forward = backend._text_forwards[0]
        forward.tls.active = True
        assert module(torch.zeros(2)).shape == (2,)  # active: coalesced path
    finally:
        for forward in backend._text_forwards:
            forward.uninstall()
        for coordinator in backend._text_coordinators:
            coordinator.close()
    # The module is restored to its original class method after teardown.
    assert module(torch.zeros(1)).item() == 1.0


def test_fuse_split_roundtrip_for_model_output_like_dataclass():
    import dataclasses

    @dataclasses.dataclass
    class _FakeModelOutput(dict):
        tensor: torch.Tensor = None
        other: object = None

    first = _FakeModelOutput(tensor=torch.full((1, 3), 1.0), other=None)
    second = _FakeModelOutput(tensor=torch.full((1, 3), 2.0), other=None)
    fused = fuse_tree([first, second], [1, 1])
    assert isinstance(fused, _FakeModelOutput)
    assert fused.tensor.shape == (2, 3)
    parts = split_tree(fused, [1, 1])
    assert torch.equal(parts[0].tensor, first.tensor)
    assert torch.equal(parts[1].tensor, second.tensor)


# ---------------------------------------------------------------------------
# Review regressions: fusion contract, ControlNet routing, admission counts,
# scheduler normalization and shutdown/retry races
# ---------------------------------------------------------------------------
def test_coordinator_keeps_per_sample_list_calls_solo():
    seen_channels = []

    def forward(latents, **kwargs):
        # Z-Image passes a list of per-sample latents whose first dimension is
        # the channel count, not a batch row.
        seen_channels.append(int(latents[0].shape[0]))
        return [latents[0] * 2]

    coordinator = BatchCoordinator(forward, window_ms=50.0, max_batch=8, max_rows=32)
    results = {}
    threads = [
        threading.Thread(
            target=lambda index: results.__setitem__(
                index, coordinator.submit(([torch.randn(16, 4)],), {})
            ),
            args=(index,),
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    coordinator.close()

    assert seen_channels == [16, 16]
    assert coordinator.stats["fused_calls"] == 0
    assert all(result[0].shape == (16, 4) for result in results.values())


def test_request_eligibility_rejects_resolved_pipeline_override():
    model = _fake_model(type("StableDiffusionPipeline", (), {})())
    reason = request_ineligibility_reason(model, {"model": object()}, 1)
    assert reason is not None and "pipeline" in reason


def test_text_to_image_routes_controlnet_to_serial_pipeline():
    model = _diffusion_model(enable_image_batching=True)
    selected_pipeline = object()
    model._get_model = Mock(return_value=selected_pipeline)
    model._get_controlnet_param = Mock(return_value=())
    model._get_latents = Mock(return_value=None)
    model._call_model = Mock(return_value={"data": ["serial"]})
    model._batch_text_to_image = Mock(
        side_effect=AssertionError("batching path used for ControlNet")
    )
    scheduler = Mock()
    scheduler.started = True
    model._batching_scheduler = scheduler

    result = asyncio.run(
        model.text_to_image("a cat", n=1, size="512*512", controlnet=("canny",))
    )
    assert result == {"data": ["serial"]}
    model._call_model.assert_called_once()
    assert model._call_model.call_args.kwargs["model"] is selected_pipeline
    model._batch_text_to_image.assert_not_called()


def test_build_call_kwargs_normalizes_count_and_scheduler_name():
    captured = {}

    class _Model:
        @staticmethod
        def _normalize_scheduler_name(scheduler):
            return DiffusionModel._normalize_scheduler_name(scheduler)

        def _get_scheduler(self, pipeline, sampler_name, scheduler):
            captured["scheduler"] = scheduler
            return None

        def _need_set_scheduler(self, scheduler):
            return False

        def _filter_kwargs(self, pipeline, kwargs):
            pass

    pipeline = SimpleNamespace(scheduler=object(), num_timesteps=10)
    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    backend._model = _Model()
    backend._pipeline = pipeline
    request = SimpleNamespace(
        prompt="p",
        n=2,
        generate_kwargs={
            "scheduler": "Karras",
            "sampler_name": "DPM++ 2M",
            "num_images_per_prompt": 4,
            "seed": [11],
        },
        cancel_event=threading.Event(),
        progressor=None,
        steps_done=0,
    )

    kwargs = backend._build_call_kwargs(pipeline, request)
    assert captured["scheduler"] == "karras"
    # request.n is authoritative: admission and generation use the same count.
    assert kwargs["num_images_per_prompt"] == 2
    assert len(kwargs["generator"]) == 2


def test_shutdown_stops_admission_and_settles_requests():
    class _BlockingBackend(ImageBatchBackend):
        max_rows = 16

        def __init__(self):
            self.entered = threading.Event()
            self.release = threading.Event()
            self.calls = []
            self.prepared = False
            self.closed = False

        def prepare(self):
            self.prepared = True

        def close(self):
            self.closed = True

        def run(self, request):
            self.calls.append(request.request_id)
            self.entered.set()
            assert self.release.wait(5.0)
            return [f"image-{request.request_id}"]

        def format(self, request, images):
            return {"data": images}

    backend = _BlockingBackend()
    scheduler = _make_scheduler(
        backend,
        _config(max_num_seqs=1, delay_ms=0.0),
        execution_gate=threading.RLock(),
    )
    shutdown_errors = []

    async def main():
        scheduler.start()
        first = asyncio.create_task(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={"request_id": "active"},
            )
        )
        await asyncio.to_thread(backend.entered.wait, 5)
        second = asyncio.create_task(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={"request_id": "waiting"},
            )
        )
        await asyncio.sleep(0.1)

        def do_shutdown():
            try:
                scheduler.shutdown(timeout=5)
            except BaseException as exc:  # noqa: BLE001 - asserted below
                shutdown_errors.append(exc)

        thread = threading.Thread(target=do_shutdown)
        thread.start()
        await asyncio.sleep(0.2)
        backend.release.set()
        results = await asyncio.wait_for(
            asyncio.gather(first, second, return_exceptions=True), timeout=10
        )
        await asyncio.to_thread(thread.join, 5)
        return results

    results = asyncio.run(main())
    assert shutdown_errors == []
    assert len(results) == 2
    # The queued request must not be dispatched after shutdown started.
    assert backend.calls == ["active"]
    assert backend.closed is True
    assert not scheduler._control_thread.is_alive()
    assert all(not thread.is_alive() for thread in scheduler._worker_threads)


def test_finalize_keeps_same_id_retry_registered():
    scheduler = _make_scheduler(_FakeBackend())

    async def main():
        loop = asyncio.get_running_loop()

        def make_request():
            return BatchingRequest(
                request_id="retry",
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={},
                progressor=None,
                future=loop.create_future(),
                loop=loop,
                submitted_at=time.monotonic(),
                width=512,
                height=512,
            )

        cancelled = make_request()
        retry = make_request()
        scheduler._ids["retry"] = retry
        scheduler._waiting = [retry]
        scheduler._waiting_ids = {"retry"}
        scheduler._finished.append((cancelled, None, None, True))

        scheduler._finalize_locked()
        assert scheduler._ids["retry"] is retry
        assert scheduler.cancel("retry") == "DONE"

    asyncio.run(main())


# ---------------------------------------------------------------------------
# Second review round: device, FLUX shared IDs, prompt-list budgets and
# cancelled-submit retry ownership
# ---------------------------------------------------------------------------
def test_build_call_kwargs_uses_pipeline_device_for_generator(monkeypatch):
    monkeypatch.setattr(
        "xinference.model.image.batching.backend.get_available_device",
        lambda: "mps",
    )

    class _Model:
        @staticmethod
        def _normalize_scheduler_name(scheduler):
            return DiffusionModel._normalize_scheduler_name(scheduler)

        def _get_scheduler(self, pipeline, sampler_name, scheduler):
            return None

        def _need_set_scheduler(self, scheduler):
            return False

        def _filter_kwargs(self, pipeline, kwargs):
            pass

    pipeline = SimpleNamespace(
        scheduler=object(), num_timesteps=10, _execution_device="cpu"
    )
    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    backend._model = _Model()
    backend._pipeline = pipeline

    for seed in (None, 7, [11]):
        request = SimpleNamespace(
            prompt="p",
            n=2,
            generate_kwargs={"seed": seed} if seed is not None else {},
            cancel_event=threading.Event(),
            progressor=None,
            steps_done=0,
        )
        kwargs = backend._build_call_kwargs(pipeline, request)
        generators = kwargs["generator"]
        if not isinstance(generators, list):
            generators = [generators]
        assert generators
        assert all(generator.device.type == "cpu" for generator in generators)


def test_coordinator_keeps_flux_shared_position_ids_out_of_fusion():
    seen_txt_ids = []
    shared_ids = torch.arange(3).unsqueeze(0)

    def forward(hidden_states, txt_ids=None, **kwargs):
        assert txt_ids is not None
        seen_txt_ids.append(tuple(txt_ids.shape))
        return hidden_states * 2 + txt_ids.float().mean()

    coordinator = BatchCoordinator(forward, window_ms=50.0, max_batch=8, max_rows=32)
    results = {}
    threads = [
        threading.Thread(
            target=lambda index: results.__setitem__(
                index,
                coordinator.submit((torch.ones(1, 4),), {"txt_ids": shared_ids}),
            ),
            args=(index,),
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    coordinator.close()

    # Both calls were fused into one forward, but the shared [1, 3] txt_ids
    # must not become [2, 3].
    assert seen_txt_ids == [(1, 3)]
    expected = torch.ones(1, 4) * 2 + shared_ids.float().mean()
    assert all(torch.equal(result, expected) for result in results.values())


def test_coordinator_keeps_differing_flux_position_ids_solo():
    seen = []

    def forward(hidden_states, txt_ids=None, **kwargs):
        seen.append(txt_ids.clone())
        return hidden_states * 2 + txt_ids.float().mean()

    coordinator = BatchCoordinator(forward, window_ms=50.0, max_batch=8, max_rows=32)
    results = {}
    ids = [torch.zeros(1, 3), torch.ones(1, 3)]
    threads = [
        threading.Thread(
            target=lambda index: results.__setitem__(
                index,
                coordinator.submit((torch.ones(1, 4),), {"txt_ids": ids[index]}),
            ),
            args=(index,),
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    coordinator.close()

    assert len(seen) == 2
    assert all(tuple(value.shape) == (1, 3) for value in seen)
    for index, result in results.items():
        expected = torch.ones(1, 4) * 2 + ids[index].float().mean()
        assert torch.equal(result, expected)


def test_request_eligibility_rejects_prompt_list():
    model = _fake_model(type("StableDiffusionPipeline", (), {})())
    reason = request_ineligibility_reason(model, {}, 1, prompt=["a cat", "a dog"])
    assert reason is not None and "multi-prompt" in reason


def test_text_to_image_routes_prompt_list_to_serial():
    model = _diffusion_model(enable_image_batching=True)
    model._call_model = Mock(return_value={"data": ["serial"]})
    model._batch_text_to_image = Mock(
        side_effect=AssertionError("prompt-list request used batching")
    )
    scheduler = Mock()
    scheduler.started = True
    model._batching_scheduler = scheduler

    result = asyncio.run(model.text_to_image(["a cat", "a dog"], n=1, size="512*512"))
    assert result == {"data": ["serial"]}
    model._call_model.assert_called_once()
    model._batch_text_to_image.assert_not_called()


def test_cancelled_submit_does_not_cancel_same_id_retry():
    scheduler = _make_scheduler(_FakeBackend())

    async def main():
        scheduler._started = True
        old_task = asyncio.create_task(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={"request_id": "retry"},
            )
        )
        await asyncio.sleep(0)
        old_request = scheduler._ids["retry"]
        assert scheduler.cancel("retry") == "DONE"

        retry_task = asyncio.create_task(
            scheduler.submit(
                prompt="p",
                n=1,
                size="512*512",
                response_format="b64_json",
                generate_kwargs={"request_id": "retry"},
            )
        )
        await asyncio.sleep(0)
        retry_request = scheduler._ids["retry"]
        assert retry_request is not old_request

        # Let the old submit observe its cancelled future, which runs its
        # ownership-aware cleanup without touching the retry.
        scheduler._resolve_all(scheduler._finalize_locked())
        await asyncio.sleep(0)
        assert scheduler._ids.get("retry") is retry_request
        assert scheduler.cancel("retry") == "DONE"
        scheduler._resolve_all(scheduler._finalize_locked())
        await asyncio.sleep(0)
        await asyncio.gather(old_task, retry_task, return_exceptions=True)
        scheduler._started = False

    asyncio.run(main())


# ---------------------------------------------------------------------------
# Third review round: resolution binning and legacy step callbacks
# ---------------------------------------------------------------------------
def test_request_eligibility_rejects_default_resolution_binning():
    for name in (
        "PixArtAlphaPipeline",
        "PixArtSigmaPipeline",
        "SanaPipeline",
        "HunyuanDiTPipeline",
    ):
        pipeline = type(name, (), {})()
        model = _fake_model(pipeline)
        reason = request_ineligibility_reason(model, {}, 1)
        assert reason is not None and "resolution binning" in reason
        # Explicitly disabling binning keeps the requested size and is safe.
        assert (
            request_ineligibility_reason(model, {"use_resolution_binning": False}, 1)
            is None
        )


def test_text_to_image_routes_resolution_binned_pipeline_to_serial():
    model = _diffusion_model(enable_image_batching=True)
    model._model = type("PixArtAlphaPipeline", (), {})()
    model._call_model = Mock(return_value={"data": ["serial"]})
    model._batch_text_to_image = Mock(
        side_effect=AssertionError("resolution-binned request used batching")
    )
    scheduler = Mock()
    scheduler.started = True
    model._batching_scheduler = scheduler

    result = asyncio.run(model.text_to_image("p", n=1, size="128*128"))
    assert result == {"data": ["serial"]}
    model._call_model.assert_called_once()
    model._batch_text_to_image.assert_not_called()


def test_build_call_kwargs_uses_legacy_callback_when_only_callback_declared():
    class _LegacyPipeline:
        num_timesteps = 10

        def __init__(self):
            self.scheduler = SimpleNamespace(timesteps=list(range(10)))

        def __call__(
            self,
            callback=None,
            callback_steps=1,
            use_resolution_binning=True,
            **kwargs,
        ):
            return None

    class _Model:
        @staticmethod
        def _normalize_scheduler_name(scheduler):
            return DiffusionModel._normalize_scheduler_name(scheduler)

        def _filter_kwargs(self, pipeline, kwargs):
            pass

    events = []

    class _Progressor:
        def set_progress(self, progress, info=None):
            events.append(progress)

    pipeline = _LegacyPipeline()
    backend = DiffusersBatchBackend.__new__(DiffusersBatchBackend)
    backend._model = _Model()
    backend._pipeline = pipeline
    request = SimpleNamespace(
        prompt="p",
        n=1,
        generate_kwargs={},
        cancel_event=threading.Event(),
        progressor=_Progressor(),
        steps_done=0,
    )
    kwargs = backend._build_call_kwargs(pipeline, request)

    assert "callback" in kwargs
    assert "callback_on_step_end" not in kwargs
    assert kwargs["callback_steps"] == 1
    callback = kwargs["callback"]
    callback(0, 0, None)
    callback(4, 0, None)
    assert events == [0.1, 0.5]
    request.cancel_event.set()
    with pytest.raises(RequestCancelled):
        callback(5, 0, None)


def test_scheduler_releases_slot_when_running_request_cancels():
    class _CancelAwareBackend(ImageBatchBackend):
        max_rows = 16

        def __init__(self):
            self.started = threading.Event()
            self.prepared = False
            self.closed = False

        def prepare(self):
            self.prepared = True

        def close(self):
            self.closed = True

        def run(self, request):
            self.started.set()
            for _ in range(20):
                if request.cancel_event.is_set():
                    raise RequestCancelled()
                time.sleep(0.01)
            return [f"image-{request.request_id}"]

        def format(self, request, images):
            return {"data": images}

    backend = _CancelAwareBackend()
    scheduler = _make_scheduler(backend, _config(max_num_seqs=1))

    async def main():
        scheduler.start()
        try:
            first = asyncio.create_task(
                scheduler.submit(
                    prompt="p",
                    n=1,
                    size="512*512",
                    response_format="b64_json",
                    generate_kwargs={"request_id": "first"},
                )
            )
            await asyncio.to_thread(backend.started.wait, 5)
            second = asyncio.create_task(
                scheduler.submit(
                    prompt="p",
                    n=1,
                    size="512*512",
                    response_format="b64_json",
                    generate_kwargs={"request_id": "second"},
                )
            )
            await asyncio.sleep(0.02)
            assert scheduler.cancel("first") == "DONE"
            results = await asyncio.wait_for(
                asyncio.gather(first, second, return_exceptions=True), timeout=10
            )
            return results
        finally:
            scheduler.shutdown()

    results = asyncio.run(main())
    assert scheduler.stats["cancelled"] == 1
    assert scheduler.stats["completed"] == 1
    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1] == {"data": ["image-second"]}


# ---------------------------------------------------------------------------
# Control-loop failure: a scheduler whose loop died must stop admitting work
# ---------------------------------------------------------------------------
class _HeldBackend(_FakeBackend):
    """Backend whose ``run`` blocks until the test releases it."""

    def __init__(self):
        super().__init__(delay=0.0)
        self.entered = threading.Event()
        self.release = threading.Event()

    def run(self, request):
        self.entered.set()
        assert self.release.wait(10)
        return super().run(request)


@pytest.mark.timeout(30)
def test_loop_failure_settles_pending_refuses_later_and_shuts_down():
    model = _diffusion_model(enable_image_batching=True)
    backend = _FakeBackend(fail_ids={"bad"})
    scheduler = _make_scheduler(backend, execution_gate=model._execution_gate)
    model._batching_scheduler = scheduler
    model._call_model_locked = Mock(return_value={"data": ["serial"]})
    resolve = scheduler._resolve
    availability = []

    def record(request, **kwargs):
        availability.append(scheduler.started)
        resolve(request, **kwargs)

    async def main():
        scheduler.start()
        try:
            with pytest.raises(RuntimeError, match="boom"):
                await asyncio.wait_for(_submit_request(scheduler, "bad"), 5)
            batched = await asyncio.wait_for(model.text_to_image("cat"), 5)
            assert batched["data"][0].startswith("image-")
            scheduler._resolve = record
            scheduler._next_admission_index_locked = Mock(side_effect=RuntimeError())
            with pytest.raises(RuntimeError, match="control loop failed"):
                await asyncio.wait_for(_submit_request(scheduler, "pending"), 5)
            with pytest.raises(BatchingUnavailableError):
                await asyncio.wait_for(_submit_request(scheduler, "pending"), 2)
            assert availability == [False]
            control = scheduler._control_thread
            scheduler.start()
            assert scheduler._control_thread is control
            assert not scheduler.started
            assert await asyncio.wait_for(model.text_to_image("cat"), 2) == {
                "data": ["serial"]
            }
            model._call_model_locked.assert_called_once()
        finally:
            await asyncio.wait_for(asyncio.to_thread(scheduler.shutdown, 2), 5)

    asyncio.run(main())
    backend.prepare = Mock(side_effect=AssertionError("restarted after shutdown"))
    scheduler.start()
    assert not scheduler._control_thread.is_alive()
    assert all(not thread.is_alive() for thread in scheduler._worker_threads)
    assert backend.closed


@pytest.mark.timeout(30)
def test_loop_failure_during_submit_rechecks_admission(monkeypatch):
    from ..batching import scheduler as batching

    scheduler = _make_scheduler(_FakeBackend())

    def parse(size):
        # Fail after submit's fast check but before it takes the queue lock.
        with scheduler._cv:
            scheduler._finalize_locked = Mock(side_effect=RuntimeError())
            scheduler._cv.notify_all()
        scheduler._control_thread.join(5)
        return 64, 64

    monkeypatch.setattr(batching, "parse_image_size", parse)

    async def main():
        scheduler.start()
        try:
            with pytest.raises(BatchingUnavailableError):
                await asyncio.wait_for(_submit_request(scheduler, "late"), 2)
        finally:
            scheduler.shutdown()

    asyncio.run(main())


@pytest.mark.timeout(30)
@pytest.mark.parametrize("step", ["finalize", "dispatch"])
def test_loop_failure_preserves_finished_result(step):
    backend = _HeldBackend()
    scheduler = _make_scheduler(backend, _config(max_num_seqs=1, delay_ms=0.0))

    async def main():
        scheduler.start()
        try:
            first = _submit_request(scheduler, "first")
            assert await asyncio.to_thread(backend.entered.wait, 5)
            if step == "finalize":
                finalize = scheduler._finalize_locked

                def fail_on_result():
                    if scheduler._finished:
                        raise RuntimeError()
                    return finalize()

                scheduler._finalize_locked = fail_on_result
            else:
                # The second request is popped just after the first is finalized.
                scheduler._dispatch_locked = Mock(side_effect=RuntimeError())
            second = _submit_request(scheduler, "second")
            await asyncio.sleep(0)
            backend.release.set()
            result, error = await asyncio.wait_for(
                asyncio.gather(first, second, return_exceptions=True), 5
            )
            assert result == {"data": ["image-first"]}
            assert isinstance(error, RuntimeError)
            assert "control loop failed" in str(error)
        finally:
            backend.release.set()
            scheduler.shutdown()

    asyncio.run(main())


@pytest.mark.timeout(30)
def test_loop_failure_preserves_running_cancellation():
    backend = _HeldBackend()
    scheduler = _make_scheduler(backend, _config(max_num_seqs=2, delay_ms=0.0))

    async def main():
        scheduler.start()
        try:
            running = _submit_request(scheduler, "running")
            assert await asyncio.to_thread(backend.entered.wait, 5)
            backend.entered.clear()
            other = _submit_request(scheduler, "other")
            assert await asyncio.to_thread(backend.entered.wait, 5)
            with scheduler._cv:
                assert scheduler.cancel("running") == "DONE"
                scheduler._finalize_locked = Mock(side_effect=RuntimeError())
            cancelled, error = await asyncio.wait_for(
                asyncio.gather(running, other, return_exceptions=True), 5
            )
            assert isinstance(error, RuntimeError)
            assert str(error) == "image batching control loop failed"
            assert isinstance(cancelled, asyncio.CancelledError)
        finally:
            backend.release.set()
            scheduler.shutdown()

    asyncio.run(main())


@pytest.mark.timeout(30)
def test_loop_failure_preserves_cancellation_and_drains_before_gate_release():
    backend = _HeldBackend()
    gate = threading.RLock()
    scheduler = _make_scheduler(backend, _config(max_num_seqs=1), execution_gate=gate)

    async def main():
        scheduler.start()
        try:
            running = _submit_request(scheduler, "running")
            assert await asyncio.to_thread(backend.entered.wait, 5)
            with scheduler._cv:
                waiting = _submit_request(scheduler, "retry")
                await asyncio.sleep(0)
                assert scheduler.cancel("retry") == "DONE"
                retry = _submit_request(scheduler, "retry")
                await asyncio.sleep(0)
                scheduler._finalize_locked = Mock(side_effect=RuntimeError())
            cancelled, *errors = await asyncio.wait_for(
                asyncio.gather(waiting, running, retry, return_exceptions=True), 5
            )
            assert isinstance(cancelled, asyncio.CancelledError)
            for error in errors:
                assert isinstance(error, RuntimeError)
                assert "control loop failed" in str(error)
            # The worker still uses the pipeline shared with serial fallback.
            assert not gate.acquire(timeout=0.1)
            backend.release.set()
            assert gate.acquire(timeout=5)
            gate.release()
        finally:
            backend.release.set()
            scheduler.shutdown()

    asyncio.run(main())
    assert all(not thread.is_alive() for thread in scheduler._worker_threads)
    assert backend.closed
