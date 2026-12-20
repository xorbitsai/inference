# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# CI: linux
import io
import os
import shutil
import subprocess
import threading
from concurrent.futures import Future
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pytest

INDEX = "https://download.pytorch.org/whl/cu130"
PYPI = "https://pypi.org/simple"


@pytest.fixture
def mirror(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import model_wheels

    return model_wheels


def test_index_snapshot_preserves_file_metadata(mirror, tmp_path, monkeypatch):
    pages = {
        INDEX + "/": b'<a href="pkg/">pkg</a>',
        INDEX
        + "/pkg/": (
            b'<a href="../pkg.whl#sha256=abc" data-requires-python="&gt;=3.12" '
            b'data-dist-info-metadata="sha256=def" data-yanked>pkg.whl</a>'
        ),
    }
    monkeypatch.setattr(mirror, "urlopen", lambda url, timeout: io.BytesIO(pages[url]))
    cached = mirror.cache_indexes({INDEX, PYPI, "https://other.example"}, tmp_path)
    assert list(cached) == [INDEX]
    page = (Path(urlsplit(cached[INDEX]).path) / "pkg/index.html").read_text()
    assert f'href="{INDEX}/pkg.whl#sha256=abc"' in page
    assert 'data-requires-python="&gt;=3.12"' in page
    assert 'data-dist-info-metadata="sha256=def"' in page
    assert 'data-yanked=""' in page


def test_incomplete_snapshot_uses_live_index(mirror, tmp_path, monkeypatch):
    def get(url, timeout):
        if url == INDEX + "/":
            return io.BytesIO(b'<a href="a/">a</a><a href="b/">b</a>')
        if url.endswith("/a/"):
            return io.BytesIO(b'<a href="a.whl">a.whl</a>')
        raise OSError("interrupted")

    monkeypatch.setattr(mirror, "urlopen", get)
    monkeypatch.setattr(mirror.time, "sleep", lambda *_: None)
    assert mirror.cache_indexes({INDEX}, tmp_path) == {}


def test_failed_snapshot_cancels_pending_requests(mirror, tmp_path, monkeypatch):
    # Control task states without racing real workers for the last queued page.
    failed, running, queued = Future(), Future(), Future()
    failed.set_exception(OSError("interrupted"))
    running.set_running_or_notify_cancel()
    requests = iter([failed, running, queued])
    healthy = "https://download.pytorch.org/whl/cu131"

    def links(url):
        if url == INDEX + "/":
            return [{"href": name + "/"} for name in ("a", "b", "c")]
        assert queued.cancelled()
        return [{"href": "pkg/" if url == healthy + "/" else "pkg.whl"}]

    submit = mirror.ThreadPoolExecutor.submit

    def submit_page(pool, fn, index, *args):
        if index == INDEX:
            return next(requests)
        return submit(pool, fn, index, *args)

    monkeypatch.setattr(mirror, "_links", links)
    monkeypatch.setattr(mirror.ThreadPoolExecutor, "submit", submit_page)
    assert set(mirror.cache_indexes({INDEX, healthy}, tmp_path)) == {healthy}
    assert running.running()


def test_cuda_indexes_prefer_runtime_channel_and_retain_other_sources(mirror):
    cu129 = "https://download.pytorch.org/whl/cu129"
    other = "https://wheels.vllm.ai/0.19.0/cu130"
    assert mirror.model_indexes([other, cu129, cu129], INDEX) == [other, INDEX, cu129]
    assert mirror.model_indexes([INDEX, other, cu129], INDEX) == [INDEX, other, cu129]
    assert mirror.model_indexes([cu129], "https://custom.example") == [
        cu129,
        "https://custom.example",
    ]


def test_resolve_retries_conflicts_with_same_indexes(mirror, tmp_path, monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["input"] == "pkg[audio]>=1\n"
        if "-c" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stderr="No solution found")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"pkg==1+cu130\n    # from file:///cache\naudio==2\n    # from {PYPI}\n",
        )

    monkeypatch.setattr(mirror.subprocess, "run", run)
    wheels, retried = mirror.resolve_pin(
        "pkg[audio]>=1",
        tmp_path / "constraints",
        [PYPI, INDEX],
        {INDEX: "file:///cache"},
        "3.12",
        "aarch64-manylinux_2_35",
    )
    assert wheels == {
        mirror.Wheel("pkg", "1+cu130", INDEX),
        mirror.Wheel("audio", "2", PYPI),
    }
    assert retried and len(calls) == 2
    assert calls[0][:-2] == calls[1]
    assert "aarch64-manylinux_2_35" in calls[1]
    assert "file:///cache" in calls[1]


@pytest.mark.parametrize(
    "lock",
    [
        "",
        "pkg==1",
        "pkg==1\n    # from https://unknown.example",
        "pkg @ https://unknown.example/pkg.whl",
        "pkg>=1\n    # from " + PYPI,
        "other==2\n    # from " + PYPI,
    ],
)
def test_unusable_locks_preserve_pip_path(mirror, monkeypatch, tmp_path, lock):
    monkeypatch.setattr(
        mirror.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess([], 0, stdout=lock),
    )
    assert mirror.resolve_pin(
        "pkg==1", tmp_path / "constraints", [PYPI], {}, "3.12", "x86_64-manylinux_2_35"
    ) == (set(), False)


def test_parallel_versions_and_index_isolation(mirror, tmp_path):
    workers = threading.Barrier(3, timeout=10)
    wheel = mirror.Wheel
    wheels = {wheel("x", "1", PYPI), wheel("x", "2", PYPI), wheel("y", "1", INDEX)}
    folders = set()

    def download(args, folder, **kwargs):
        folders.add(folder)
        assert kwargs["no_deps"] and kwargs["extra_index_urls"] == []
        assert len(args) == 2 and args[0] == "--only-binary=:all:"
        name, version = args[1].split("==")
        assert wheel(name, version, kwargs["index_url"]) in wheels
        workers.wait()
        (folder / f"{name}-{version}-py3-none-any.whl").write_bytes(b"wheel")
        return subprocess.CompletedProcess([], 0)

    assert not mirror.fetch_wheels(wheels, tmp_path, download, {})
    assert len(folders) == 3 and not any(p.exists() for p in folders)
    assert len(list(tmp_path.iterdir())) == 3


def test_failed_batch_retries_only_missing_project(mirror, tmp_path):
    bad = mirror.Wheel("bad", "1", PYPI)
    good = mirror.Wheel("good", "1", PYPI)

    def download(args, folder, **kwargs):
        if "bad==1" in args:
            (folder / "partial.whl").write_bytes(b"partial")
            return subprocess.CompletedProcess([], 1)
        (folder / "good-1-py3-none-any.whl").write_bytes(b"ok")
        return subprocess.CompletedProcess([], 0)

    assert mirror.fetch_wheels({good, bad}, tmp_path, download, {}) == {bad}
    assert [p.name for p in tmp_path.iterdir()] == ["good-1-py3-none-any.whl"]


def test_conflicting_wheels_cannot_overwrite_engine(mirror, tmp_path):
    engine = tmp_path / "pkg-1-py3-none-any.whl"
    engine.write_bytes(b"engine")

    def download(args, folder, **kwargs):
        target = folder / engine.name
        assert target.samefile(engine)
        target.unlink()
        target.write_bytes(b"different")
        return subprocess.CompletedProcess([], 0)

    with pytest.raises(RuntimeError, match="Conflicting wheel"):
        mirror.fetch_wheels({mirror.Wheel("pkg", "1", INDEX)}, tmp_path, download, {})
    assert engine.read_bytes() == b"engine"


@pytest.mark.skipif(
    not shutil.which("uv"), reason="uv required for local wheel resolution"
)
def test_real_local_index_with_conflicting_pins_and_extras(
    mirror, tmp_path, monkeypatch
):
    import download_packages as downloader

    # No network or external packages. The two models require distinct
    # releases of the same package, with an extra on only one of them.
    for key in list(os.environ):
        if key.startswith(("UV_", "PIP_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PIP_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    monkeypatch.setenv("UV_NO_CONFIG", "1")
    index = tmp_path / "simple"
    dest = tmp_path / "wheelhouse"
    dest.mkdir()
    for name, ver, extra in [
        (
            "modelpkg",
            "1",
            'Provides-Extra: audio\nRequires-Dist: audio; extra == "audio"\n',
        ),
        ("modelpkg", "2", ""),
        ("audio", "1", ""),
    ]:
        folder = index / name
        folder.mkdir(parents=True, exist_ok=True)
        filename = f"{name}-{ver}-py3-none-any.whl"
        with ZipFile(folder / filename, "w") as whl:
            whl.writestr(
                f"{name}-{ver}.dist-info/WHEEL",
                "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            )
            whl.writestr(
                f"{name}-{ver}.dist-info/METADATA",
                f"Metadata-Version: 2.2\nName: {name}\nVersion: {ver}\n{extra}\n",
            )
        with (folder / "index.html").open("a") as page:
            page.write(f'<a href="{filename}">{filename}</a>\n')
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("audio==2\n")

    def resolve(spec):
        return mirror.resolve_pin(
            spec, constraints, [index.as_uri()], {}, "3.12", "x86_64-manylinux_2_35"
        )

    first, retry = resolve("modelpkg[audio]==1")
    second, direct_retry = resolve("modelpkg==2")
    assert retry and not direct_retry
    assert len(first) == 2 and len(second) == 1
    assert not mirror.fetch_wheels(
        first | second, dest, downloader.pip_download, dict(os.environ)
    )
    assert {f.name for f in dest.iterdir()} == {
        "modelpkg-1-py3-none-any.whl",
        "modelpkg-2-py3-none-any.whl",
        "audio-1-py3-none-any.whl",
    }
