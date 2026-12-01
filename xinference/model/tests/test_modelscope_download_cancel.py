# CI: linux
import asyncio

import pytest

from xinference.model.utils import CancellableDownloader, retry_snapshot_download


def test_modelscope_checks_launch_cancellation_without_tqdm():
    attempts = 0

    def download(repo_id, *, progress_callbacks=None):
        nonlocal attempts
        attempts += 1
        callback = progress_callbacks[0]("weights.safetensors", 100)
        callback.update(10)
        downloader.cancel()
        callback.update(10)
        pytest.fail("Cancelled download continued")

    download.__module__ = "modelscope.hub.snapshot_download"
    with CancellableDownloader() as downloader:
        with pytest.raises(asyncio.CancelledError):
            retry_snapshot_download(download, "d3-edge", None, "vllm-sr/d3-edge")
    assert attempts == 1
