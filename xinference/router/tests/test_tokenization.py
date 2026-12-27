# CI: linux
import asyncio
import os
import time
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from xinference.router.admission import AdmissionRejected
from xinference.router.metrics import RouterMetrics
from xinference.router.tokenization import (
    TokenizationService,
    TokenizationWorkerUnavailable,
)
from xinference.router.tokenizer import TokenizationError


def make_assets(tmp_path: Path) -> Path:
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    encoding = tmp_path / "encoding"
    encoding.mkdir()
    (encoding / "encoding_dsv4.py").write_text(
        "import time\n"
        "from pathlib import Path\n"
        "\n"
        "def encode_messages(messages, thinking_mode, reasoning_effort=None):\n"
        "    content = ' '.join(str(m.get('content', '')) for m in messages)\n"
        "    if content.startswith('__wait__:'):\n"
        "        release = Path(content.split(':', 1)[1])\n"
        "        release.with_name(release.name + '.started').touch()\n"
        "        deadline = time.perf_counter() + 30\n"
        "        while not release.exists():\n"
        "            if time.perf_counter() >= deadline:\n"
        "                raise TimeoutError('tokenization worker was not released')\n"
        "        if release.name == 'crash-worker':\n"
        "            import os\n"
        "            os._exit(1)\n"
        "        return 'hello'\n"
        "    if content.startswith('__cpu__:'):\n"
        "        duration = float(content.split(':', 1)[1])\n"
        "        deadline = time.perf_counter() + duration\n"
        "        while time.perf_counter() < deadline:\n"
        "            pass\n"
        "        return 'hello'\n"
        "    if content == '__error__':\n"
        "        raise RuntimeError('synthetic rendering failure')\n"
        "    return content\n"
    )
    return tmp_path


def payload(content: str = "hello") -> dict:
    return {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def make_service(
    tmp_path: Path,
    *,
    max_workers: int = 1,
    max_active: int = 1,
    max_queue: int = 1,
    queue_timeout_seconds: float = 1,
    retry_after_seconds: int = 1,
    expected_asset_fingerprint: str = "",
    expected_asset_revision: str = "",
) -> tuple[TokenizationService, RouterMetrics]:
    metrics = RouterMetrics()
    service = TokenizationService(
        make_assets(tmp_path),
        metrics,
        reserve_tokens=0,
        default_output_tokens=1,
        max_workers=max_workers,
        max_active=max_active,
        max_queue=max_queue,
        queue_timeout_seconds=queue_timeout_seconds,
        retry_after_seconds=retry_after_seconds,
        expected_asset_fingerprint=expected_asset_fingerprint,
        expected_asset_revision=expected_asset_revision,
    )
    return service, metrics


async def wait_for_active(service: TokenizationService, expected: int = 1) -> None:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if (await service.snapshot()).active == expected:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"tokenization active count did not become {expected}")


@pytest.mark.asyncio
async def test_spawn_workers_are_prestarted_and_remove_router_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XINFERENCE_API_KEY", "parent-secret")
    monkeypatch.setenv("XINFERENCE_TOKEN_ROUTER_INTERNAL_TOKEN", "internal-secret")
    service, _ = make_service(
        tmp_path,
        max_workers=2,
        max_active=2,
    )
    try:
        await service.start()
        assert len(service.worker_pids) == 2
        assert os.getpid() not in service.worker_pids
        assert os.environ["XINFERENCE_API_KEY"] == "parent-secret"
        assert os.environ["XINFERENCE_TOKEN_ROUTER_INTERNAL_TOKEN"] == "internal-secret"
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_process_tokenization_does_not_block_event_loop(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    release = tmp_path / "release-tokenization"
    started = release.with_name(release.name + ".started")
    try:
        await service.start()
        task = asyncio.create_task(
            service.estimate(payload(f"__wait__:{release}"), input_bytes=123)
        )

        async def wait_for_worker_started() -> None:
            while not started.exists():
                assert not task.done()
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_worker_started(), timeout=10)

        # Keep the worker busy until the event loop demonstrates progress. This
        # checks responsiveness without requiring a particular scheduling rate.
        async def heartbeat() -> None:
            for _ in range(8):
                await asyncio.sleep(0)

        await asyncio.wait_for(heartbeat(), timeout=5)
        assert not task.done()
        release.touch()
        result = await asyncio.wait_for(task, timeout=10)
        assert result.prompt_tokens == 1
        assert (await service.snapshot()).active == 0
    finally:
        release.touch()
        await service.aclose()


@pytest.mark.asyncio
async def test_tokenization_queue_full_is_rejected_and_observed(
    tmp_path: Path,
) -> None:
    service, metrics = make_service(
        tmp_path,
        max_queue=0,
        queue_timeout_seconds=0,
        retry_after_seconds=3,
    )
    try:
        await service.start()
        first = asyncio.create_task(
            service.estimate(payload("__cpu__:0.2"), input_bytes=10)
        )
        await wait_for_active(service)
        with pytest.raises(AdmissionRejected) as exc_info:
            await service.estimate(payload(), input_bytes=20)
        assert exc_info.value.reason == "queue_full"
        assert exc_info.value.retry_after_seconds == 3
        await first
        rendered = await metrics.render()
        assert 'reason="queue_full"} 1' in rendered
        assert "xinference_token_router_tokenization_input_bytes_sum 10" in rendered
        assert "xinference_token_router_tokenization_active 0" in rendered
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_cancelled_caller_keeps_slot_until_worker_finishes(
    tmp_path: Path,
) -> None:
    service, metrics = make_service(
        tmp_path,
        max_queue=0,
        queue_timeout_seconds=0,
    )
    release = tmp_path / "release-tokenization"
    try:
        await service.start()
        task = asyncio.create_task(
            service.estimate(payload(f"__wait__:{release}"), input_bytes=10)
        )
        await wait_for_active(service)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
            assert (await service.snapshot()).active == 1
        with pytest.raises(AdmissionRejected):
            await service.estimate(payload(), input_bytes=20)
        release.touch()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await service.snapshot()).active == 0
        rendered = await metrics.render()
        assert 'outcome="cancelled"} 1' in rendered
    finally:
        release.touch()
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_cancellations", [0, 2])
async def test_cancelled_request_recovers_broken_worker_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_cancellations: int
) -> None:
    service, _ = make_service(tmp_path)
    release = tmp_path / "crash-worker"
    starting = asyncio.Event()
    resume = asyncio.Event()
    start = service.start

    async def paused_start() -> None:
        starting.set()
        await resume.wait()
        await start()

    try:
        await service.start()
        original_pids = service.worker_pids
        monkeypatch.setattr(service, "start", paused_start)
        task = asyncio.create_task(
            service.estimate(payload(f"__wait__:{release}"), input_bytes=10)
        )
        await wait_for_active(service)
        task.cancel("original")
        await asyncio.sleep(0)
        release.touch()
        await asyncio.wait_for(starting.wait(), timeout=10)
        assert service.worker_pids == ()
        for _ in range(extra_cancellations):
            task.cancel("repeated")
            await asyncio.sleep(0)
            assert not task.done()
            assert (await service.snapshot()).active == 1
        resume.set()
        with pytest.raises(asyncio.CancelledError) as exc:
            await task

        assert (await service.snapshot()).active == 0
        assert exc.value.args == ("original",)
        assert len(service.worker_pids) == 1
        assert service.worker_pids != original_pids
        result = await service.estimate(payload(), input_bytes=10)
        assert result.prompt_tokens == 1
    finally:
        resume.set()
        release.touch()
        await service.aclose()


@pytest.mark.asyncio
async def test_tokenization_error_crosses_process_boundary(tmp_path: Path) -> None:
    service, metrics = make_service(tmp_path)
    try:
        await service.start()
        with pytest.raises(TokenizationError, match="synthetic rendering failure"):
            await service.estimate(payload("__error__"), input_bytes=11)
        assert (await service.snapshot()).active == 0
        rendered = await metrics.render()
        assert 'outcome="failed"} 1' in rendered
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", ["fingerprint", "revision"])
async def test_start_rejects_asset_metadata_mismatch(
    tmp_path: Path, mismatch: str
) -> None:
    expected_fingerprint = ""
    expected_revision = ""
    if mismatch == "fingerprint":
        expected_fingerprint = "sha256:configured-fingerprint"
        expected_message = "fingerprint does not match configuration"
    else:
        (tmp_path / "asset.json").write_text(
            '{"revision": "loaded-revision"}', encoding="utf-8"
        )
        expected_revision = "configured-revision"
        expected_message = "revision does not match configuration"

    service, _ = make_service(
        tmp_path,
        expected_asset_fingerprint=expected_fingerprint,
        expected_asset_revision=expected_revision,
    )
    try:
        with pytest.raises(TokenizationWorkerUnavailable, match=expected_message):
            await service.start()
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_start_measures_tokenizer_asset_fingerprint(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path, max_workers=2, max_active=2)
    try:
        await service.start()
        assert service.asset_fingerprint.startswith("sha256:")
        assert len(service.asset_fingerprint) == len("sha256:") + 64
        assert service.asset_revision == ""
    finally:
        await service.aclose()
