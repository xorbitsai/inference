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

"""Tests for flashinfer AOT post-install hook.

See optimize/20260702/2026070209.md for root cause analysis.
"""

import http.server
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from unittest import mock

import pytest

from ..virtual_env_manager import (
    FLASHINFER_AOT_ARCHES,
    FLASHINFER_AOT_PACKAGES,
    FLASHINFER_AOT_WHEEL_URL,
    FLASHINFER_CUBIN_WHEEL_URL,
    VirtualEnvConflictError,
    VirtualEnvManager,
    _run_uv_install_with_source_fallback,
    _validate_flash_attn_install,
    apply_flash_attn_wheel_post_install,
    apply_flashinfer_aot_post_install,
    build_uv_source_options,
    ensure_flashinfer_cubin_matches_post_install,
    ensure_sglang_inherited_packages_compatible_post_install,
    expand_engine_dependency_placeholders,
    get_engine_critical_dependency_specs,
    get_engine_virtualenv_packages,
    is_flash_attn_requirement,
    is_model_find_links_only_requirement,
    merge_virtual_env_find_links,
    needs_flashinfer_aot,
    observe_dependency_install,
    resolve_dependency_install_plan,
    validate_virtual_env_find_links,
)


@pytest.mark.parametrize(
    "transformers,hub", [("4.57.3", "0.36.2"), ("5.17.0", "1.33.0")]
)
@pytest.mark.parametrize("fresh_diffusers", [False, True])
def test_diffusers_keeps_parent_hub(tmp_path, transformers, hub, fresh_diffusers):
    from xoscar.virtualenv.uv import UVVirtualEnvManager

    installed = {"transformers": transformers, "huggingface-hub": hub}
    if not fresh_diffusers:
        installed["diffusers"] = "0.41.0"
    distributions = [
        mock.Mock(metadata={"Name": name}, version=version)
        for name, version in installed.items()
    ]
    packages = expand_engine_dependency_placeholders(
        ["#diffusers_dependencies#", "transformers>=4.51.0"], "diffusers"
    )
    real_version = importlib.metadata.version

    def version(name):
        # Fake only the modelled packages; Torch's lazy import looks up others.
        if name not in ("transformers", "huggingface-hub", "diffusers"):
            return real_version(name)
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    manager = UVVirtualEnvManager(tmp_path)
    with mock.patch("importlib.metadata.version", side_effect=version):
        packages = manager.process_packages(packages)
    assert f"huggingface-hub=={hub}" in packages
    expected = ["diffusers==0.41.0"] if fresh_diffusers else []
    with (
        mock.patch("xoscar.virtualenv.uv.distributions", return_value=distributions),
        mock.patch.object(
            manager, "_resolve_install_plan", return_value=expected
        ) as resolve,
    ):
        assert manager._filter_packages_not_installed(packages) == expected
    if fresh_diffusers:
        specs, pins = resolve.call_args.args[:2]
        assert specs == ["diffusers>=0.32.0"]
        assert pins == {"transformers": transformers, "huggingface-hub": hub}
    else:
        resolve.assert_not_called()


PINNED_DIFFUSERS_MODELS = [
    ("image", "FLUX.1-Kontext-dev"),
    ("image", "Qwen-Image"),
    ("image", "Qwen-Image-Edit"),
    ("image", "Qwen-Image-2512"),
    ("video", "Wan2.1-flf2v-14B-720p"),
    ("video", "Wan2.2-A14B"),
    ("video", "Wan2.2-i2v-A14B"),
    ("video", "Wan2.2-ti2v-5B"),
]


def _load_diffusers_model_records(kind: str, model_name: str) -> list:
    path = Path(__file__).parents[2] / "model" / kind / "models" / f"{model_name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind,model_name", PINNED_DIFFUSERS_MODELS)
def test_pinned_diffusers_model_packages(kind, model_name):
    from xoscar.virtualenv.uv import UVVirtualEnvManager

    records = [
        record
        for record in _load_diffusers_model_records(kind, model_name)
        if record.get("engine", "diffusers") == "diffusers"
    ]
    assert records
    for record in records:
        packages = UVVirtualEnvManager.process_packages(
            record["virtualenv"]["packages"], engine="diffusers"
        )
        assert [p for p in packages if p.startswith("diffusers==")] == [
            "diffusers==0.35.2"
        ]
        assert not any("0.35.1" in p for p in packages)


@pytest.mark.parametrize("kind,model_name", PINNED_DIFFUSERS_MODELS)
def test_pinned_diffusers_models_keep_engine_specific_packages(kind, model_name):
    packages = [
        package
        for record in _load_diffusers_model_records(kind, model_name)
        for package in record["virtualenv"]["packages"]
    ]
    expected_vllm = []
    expected_sglang = []
    if model_name in ("Qwen-Image", "Qwen-Image-2512", "Wan2.2-A14B"):
        expected_vllm = [
            'vllm-omni==0.32.* ; #engine# == "vLLM"',
            'vllm==0.32.* ; #engine# == "vLLM"',
        ]
        expected_sglang = ['sglang[diffusion]>=0.5.20,<0.6 ; #engine# == "SGLang"']
        if kind == "image":
            expected_vllm += [
                '#system_torch# ; #engine# == "vLLM"',
                '#system_numpy# ; #engine# == "vLLM"',
            ]
    assert [p for p in packages if '#engine# == "vLLM"' in p] == expected_vllm
    assert [p for p in packages if '#engine# == "SGLang"' in p] == expected_sglang


@pytest.mark.parametrize(
    "transformers,hub", [("4.57.3", "0.36.2"), ("5.17.0", "1.33.0")]
)
def test_qwen_image_keeps_parent_hub(tmp_path, transformers, hub):
    from xoscar.virtualenv.uv import UVVirtualEnvManager

    installed = {"transformers": transformers, "huggingface-hub": hub}
    real_version = importlib.metadata.version

    def version(name):
        if name in installed:
            return installed[name]
        return real_version(name)

    manager = UVVirtualEnvManager(tmp_path)
    for record in _load_diffusers_model_records("image", "Qwen-Image"):
        with mock.patch("importlib.metadata.version", side_effect=version):
            packages = manager.process_packages(
                record["virtualenv"]["packages"], engine="diffusers"
            )
        assert [p for p in packages if p.startswith("huggingface-hub")] == [
            f"huggingface-hub=={hub}"
        ]


def test_diffusers_hub_override_and_other_engine_control():
    from ..utils import merge_virtual_env_packages

    packages = merge_virtual_env_packages(
        get_engine_virtualenv_packages("diffusers"), ["huggingface-hub==1.33.0"]
    )
    assert packages == ["diffusers>=0.32.0", "huggingface-hub==1.33.0"]
    assert get_engine_virtualenv_packages("transformers") == [
        "transformers>=4.53.3",
        "accelerate>=0.28.0",
    ]


def test_dependency_install_plan_uses_actual_resolved_distributions(tmp_path):
    manager = mock.Mock()
    manager.process_packages.return_value = ["example>=1"]
    manager._resolve_install_plan.return_value = ["Example==2.0", "child_pkg==3.0"]
    manager.get_lib_path.return_value = str(tmp_path)

    plan = resolve_dependency_install_plan(
        manager, ["example>=1"], {"skip_installed": False}, {}
    )

    assert plan == [("example", "2.0"), ("child-pkg", "3.0")]
    manager._resolve_install_plan.assert_called_once()


def test_dependency_install_plan_respects_skip_installed_and_unknown_versions():
    manager = mock.Mock()
    manager.process_packages.return_value = ["example>=1"]
    manager._filter_packages_not_installed.return_value = ["example==2.0"]

    assert resolve_dependency_install_plan(
        manager, ["example>=1"], {"skip_installed": True}, {}
    ) == [("example", "2.0")]
    manager._filter_packages_not_installed.assert_called_once()
    manager._resolve_install_plan.assert_not_called()

    manager._filter_packages_not_installed.return_value = [
        "example @ git+https://example.test"
    ]
    assert (
        resolve_dependency_install_plan(
            manager, ["example>=1"], {"skip_installed": True}, {}
        )
        is None
    )


def test_dependency_install_progress_counts_matching_child_distributions(tmp_path):
    counts = []
    manager = mock.Mock()
    manager.get_lib_path.return_value = str(tmp_path)
    stopped, thread = observe_dependency_install(
        manager,
        [("example", "2.0")],
        lambda completed, total: counts.append((completed, total)),
    )
    try:
        (tmp_path / "example-2.0.dist-info").mkdir()
        (tmp_path / "example-2.0.dist-info" / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: example\nVersion: 2.0\n"
        )
        # importlib.metadata caches directory discovery by parent mtime.
        # Windows can create the fixture within the same filesystem clock tick.
        directory_stat = tmp_path.stat()
        os.utime(
            tmp_path,
            ns=(directory_stat.st_atime_ns, directory_stat.st_mtime_ns + 2_000_000_000),
        )
        deadline = time.monotonic() + 3
        while (1, 1) not in counts and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (1, 1) in counts
    finally:
        stopped.set()
        thread.join(timeout=1)


def _create_test_wheel(
    tmp_path: Path, package_name: str, version: str = "1.0.0"
) -> Path:
    module_name = package_name.replace("-", "_")
    wheel_name = f"{module_name}-{version}-py3-none-any.whl"
    wheel_path = tmp_path / wheel_name
    with zipfile.ZipFile(wheel_path, "w") as wheel:
        wheel.writestr(f"{module_name}/__init__.py", f'__version__ = "{version}"\n')
        wheel.writestr(
            f"{module_name}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {package_name}\nVersion: {version}\n",
        )
        wheel.writestr(
            f"{module_name}-{version}.dist-info/WHEEL",
            "Wheel-Version: 1.0\n"
            "Generator: xinference-test\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n",
        )
        wheel.writestr(f"{module_name}-{version}.dist-info/RECORD", "")
    return wheel_path


class TestNeedsFlashinferAot:
    """Tests for needs_flashinfer_aot() gate logic."""

    def test_vllm_qwen3_5_moe_triggers(self):
        assert (
            needs_flashinfer_aot("vllm", ["Qwen3_5MoeForConditionalGeneration"], "13.0")
            is True
        )

    def test_vllm_qwen3_5_moe_case_insensitive_engine(self):
        assert (
            needs_flashinfer_aot("VLLM", ["Qwen3_5MoeForConditionalGeneration"], "13.0")
            is True
        )

    def test_vllm_multiple_archs_including_target(self):
        assert (
            needs_flashinfer_aot(
                "vllm",
                ["LlamaForCausalLM", "Qwen3_5MoeForConditionalGeneration"],
                "13.0",
            )
            is True
        )

    def test_non_cu130_cuda_skipped(self):
        """AOT packages are +cu130 only; CUDA 12.x must skip to avoid install failures."""
        assert (
            needs_flashinfer_aot("vllm", ["Qwen3_5MoeForConditionalGeneration"], "12.0")
            is False
        )

    def test_none_cuda_skipped(self):
        """Unknown CUDA version must skip — can't safely install +cu130 wheels."""
        assert (
            needs_flashinfer_aot("vllm", ["Qwen3_5MoeForConditionalGeneration"], None)
            is False
        )

    def test_non_vllm_engine_skipped(self):
        assert (
            needs_flashinfer_aot(
                "sglang", ["Qwen3_5MoeForConditionalGeneration"], "13.0"
            )
            is False
        )

    def test_non_target_arch_skipped(self):
        assert needs_flashinfer_aot("vllm", ["LlamaForCausalLM"], "13.0") is False

    def test_empty_architectures_skipped(self):
        assert needs_flashinfer_aot("vllm", [], "13.0") is False

    def test_none_architectures_skipped(self):
        assert needs_flashinfer_aot("vllm", None, "13.0") is False

    def test_none_engine_skipped(self):
        assert (
            needs_flashinfer_aot(None, ["Qwen3_5MoeForConditionalGeneration"], "13.0")
            is False
        )

    def test_empty_engine_skipped(self):
        assert (
            needs_flashinfer_aot("", ["Qwen3_5MoeForConditionalGeneration"], "13.0")
            is False
        )

    def test_constants_sanity(self):
        assert "Qwen3_5MoeForConditionalGeneration" in FLASHINFER_AOT_ARCHES
        assert len(FLASHINFER_AOT_PACKAGES) == 3
        assert any("flashinfer-jit-cache" in p for p in FLASHINFER_AOT_PACKAGES)
        assert "flashinfer.ai" in FLASHINFER_AOT_WHEEL_URL


class TestBuildUvSourceOptions:
    def test_reuses_all_configured_source_options(self):
        options = build_uv_source_options(
            {
                "index_url": "https://packages.example/simple",
                "extra_index_url": ["https://cuda.example/simple"],
                "find_links": ["/srv/wheels", "/opt/wheels"],
                "trusted_host": "packages.example",
                "index_strategy": "unsafe-best-match",
            },
            public_index_urls=["https://public.example/simple"],
        )

        assert options == [
            "--index",
            "https://cuda.example/simple",
            "--index",
            "https://packages.example/simple",
            "--default-index",
            "https://public.example/simple",
            "--find-links",
            "/srv/wheels",
            "--find-links",
            "/opt/wheels",
            "--trusted-host",
            "packages.example",
            "--index-strategy",
            "first-index",
        ]

    def test_configured_index_precedes_public_fallback(self):
        options = build_uv_source_options(
            {"index_url": "https://packages.example/simple"},
            public_index_urls=["https://public.example/simple"],
        )

        # uv prioritizes --index over --default-index. This verifies the
        # configured corporate mirror is effective before the public fallback,
        # rather than merely checking that both flags are present.
        assert options == [
            "--index",
            "https://packages.example/simple",
            "--default-index",
            "https://public.example/simple",
            "--index-strategy",
            "first-index",
        ]

    def test_multiple_public_fallbacks_follow_configured_sources(self):
        options = build_uv_source_options(
            {"index_url": "https://packages.example/simple"},
            public_index_urls=[
                "https://public-primary.example/simple",
                "https://public-default.example/simple",
            ],
        )

        assert options == [
            "--index",
            "https://packages.example/simple",
            "--index",
            "https://public-primary.example/simple",
            "--default-index",
            "https://public-default.example/simple",
            "--index-strategy",
            "first-index",
        ]

    def test_preserves_configured_strategy_without_public_fallback(self):
        options = build_uv_source_options(
            {
                "index_url": "https://packages.example/simple",
                "index_strategy": "unsafe-best-match",
            }
        )

        assert options == [
            "--default-index",
            "https://packages.example/simple",
            "--index-strategy",
            "unsafe-best-match",
        ]

    def test_offline_mode_omits_public_fallbacks(self):
        options = build_uv_source_options(
            {"find_links": "/srv/wheels"},
            public_index_urls=["https://public.example/simple"],
            allow_public_install=False,
        )

        assert options == ["--find-links", "/srv/wheels", "--no-index"]

    def test_configured_only_extra_index_replaces_implicit_public_default(self):
        options = build_uv_source_options(
            {
                "extra_index_url": "https://packages.example/simple",
                "index_strategy": "unsafe-best-match",
            },
            allow_public_install=False,
        )

        assert options == [
            "--default-index",
            "https://packages.example/simple",
            "--index-strategy",
            "unsafe-best-match",
        ]

    def test_deduplicates_public_fallback(self):
        options = build_uv_source_options(
            {"extra_index_url": "https://public.example/simple"},
            public_index_urls=["https://public.example/simple"],
        )

        assert options == [
            "--index",
            "https://public.example/simple",
        ]

    def test_resolver_does_not_consult_unavailable_public_fallback(self, tmp_path):
        uv_path = shutil.which("uv")
        if uv_path is None:
            pytest.skip("uv is required for the resolver-level source priority test")

        package_name = "xinference-source-priority-test"
        wheel_path = _create_test_wheel(tmp_path, package_name)
        wheel_name = wheel_path.name
        wheel_bytes = wheel_path.read_bytes()
        fallback_requests = []

        class SourceHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == f"/private/simple/{package_name}/":
                    body = (f'<a href="/files/{wheel_name}">{wheel_name}</a>').encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                elif self.path == f"/files/{wheel_name}":
                    body = wheel_bytes
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                elif self.path.startswith("/fallback/"):
                    fallback_requests.append(self.path)
                    self.send_error(503, "public fallback unavailable")
                    return
                else:
                    self.send_error(404)
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SourceHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            private_index = f"http://127.0.0.1:{port}/private/simple"
            public_fallback = f"http://127.0.0.1:{port}/fallback/simple"
            options = build_uv_source_options(
                {
                    "index_url": private_index,
                    "index_strategy": "unsafe-best-match",
                },
                public_index_urls=[public_fallback],
            )
            result = subprocess.run(
                [
                    uv_path,
                    "pip",
                    "install",
                    "--dry-run",
                    "--no-cache",
                    "--no-deps",
                    "--python",
                    sys.executable,
                    *options,
                    f"{package_name}==1.0.0",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        assert result.returncode == 0, result.stderr
        assert fallback_requests == []

    def test_find_links_miss_retries_with_public_fallback(self):
        configured_result = mock.MagicMock(returncode=1, stderr="package missing")
        fallback_result = mock.MagicMock(returncode=0)
        public_fallback = "https://public.example/simple"

        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run",
            side_effect=[configured_result, fallback_result],
        ) as run_mock:
            result = _run_uv_install_with_source_fallback(
                ["uv", "pip", "install"],
                ["example-package==1.0.0"],
                {"find_links": "/srv/wheels"},
                public_index_urls=[public_fallback],
            )

        assert result is fallback_result
        assert run_mock.call_count == 2
        configured_cmd = run_mock.call_args_list[0][0][0]
        fallback_cmd = run_mock.call_args_list[1][0][0]
        assert "--no-index" in configured_cmd
        assert public_fallback not in configured_cmd
        assert "--no-index" not in fallback_cmd
        assert public_fallback in fallback_cmd
        assert "--find-links" not in fallback_cmd

    def test_configured_version_miss_uses_public_fallback(self, tmp_path):
        uv_path = shutil.which("uv")
        if uv_path is None:
            pytest.skip("uv is required for the resolver-level fallback test")

        package_name = "xinference-version-miss-fallback-test"
        private_dir = tmp_path / "private-files"
        public_dir = tmp_path / "public-files"
        private_dir.mkdir()
        public_dir.mkdir()
        private_wheel = _create_test_wheel(private_dir, package_name, "0.9.0")
        public_wheel = _create_test_wheel(public_dir, package_name, "1.0.0")
        private_requests = []
        public_requests = []

        class SourceHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == f"/private/simple/{package_name}/":
                    private_requests.append(self.path)
                    wheel_path = private_wheel
                elif self.path == f"/public/simple/{package_name}/":
                    public_requests.append(self.path)
                    wheel_path = public_wheel
                elif self.path == f"/files/{private_wheel.name}":
                    wheel_path = private_wheel
                    self._send_wheel(wheel_path)
                    return
                elif self.path == f"/files/{public_wheel.name}":
                    wheel_path = public_wheel
                    self._send_wheel(wheel_path)
                    return
                else:
                    self.send_error(404)
                    return

                body = (
                    f'<a href="/files/{wheel_path.name}">{wheel_path.name}</a>'
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_wheel(self, wheel_path):
                body = wheel_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SourceHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            result = _run_uv_install_with_source_fallback(
                [
                    uv_path,
                    "pip",
                    "install",
                    "--dry-run",
                    "--no-cache",
                    "--no-deps",
                    "--python",
                    sys.executable,
                ],
                [f"{package_name}==1.0.0"],
                {
                    "index_url": f"http://127.0.0.1:{port}/private/simple",
                    "index_strategy": "unsafe-best-match",
                },
                public_index_urls=[f"http://127.0.0.1:{port}/public/simple"],
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        assert result.returncode == 0, result.stderr
        assert len(private_requests) == 1
        assert len(public_requests) == 1

    def test_find_links_resolves_before_unavailable_public_fallback(self, tmp_path):
        uv_path = shutil.which("uv")
        if uv_path is None:
            pytest.skip("uv is required for the resolver-level source priority test")

        package_name = "xinference-find-links-priority-test"
        _create_test_wheel(tmp_path, package_name)
        fallback_requests = []

        class FallbackHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                fallback_requests.append(self.path)
                self.send_error(503, "public fallback unavailable")

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FallbackHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            public_fallback = (
                f"http://127.0.0.1:{server.server_address[1]}/fallback/simple"
            )
            result = _run_uv_install_with_source_fallback(
                [
                    uv_path,
                    "pip",
                    "install",
                    "--dry-run",
                    "--no-cache",
                    "--no-deps",
                    "--python",
                    sys.executable,
                ],
                [f"{package_name}==1.0.0"],
                {
                    "find_links": str(tmp_path),
                    "index_strategy": "unsafe-best-match",
                },
                public_index_urls=[public_fallback],
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        assert result.returncode == 0, result.stderr
        assert fallback_requests == []


class TestApplyFlashAttnWheelPostInstall:
    @pytest.fixture
    def fake_venv_manager(self):
        manager = mock.MagicMock()
        manager._get_uv_path.return_value = "/fake/uv"
        manager.get_python_path.return_value = "/fake/venv/bin/python"
        manager.env_path = "/fake/venv"
        return manager

    @pytest.mark.parametrize(
        "requirement",
        [
            "flash_attn==2.8.3.post1+cvte1",
            "flash-attn==2.8.3.post1+cvte1",
            "Flash_Attn==2.8.3.post1+cvte1",
        ],
    )
    def test_recognizes_canonical_requirement_names(self, requirement):
        assert is_flash_attn_requirement(requirement)

    @pytest.mark.parametrize(
        "requirement",
        ["my-flash-attn-wrapper", "not_flash_attn", "flashinfer-python"],
    )
    def test_does_not_match_unrelated_requirements(self, requirement):
        assert not is_flash_attn_requirement(requirement)

    def test_identifies_only_jina_flash_attn_as_find_links_only(self):
        requirement = "flash-attn==2.8.3.post1+cvte1"

        assert is_model_find_links_only_requirement("jina-embeddings-v3", requirement)
        assert not is_model_find_links_only_requirement("another-model", requirement)
        assert not is_model_find_links_only_requirement(
            "jina-embeddings-v3", "sentence-transformers"
        )

    def test_non_jina_model_is_noop(self, fake_venv_manager):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._validate_flash_attn_install"
            ) as validate_mock,
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run"
            ) as run_mock,
        ):
            apply_flash_attn_wheel_post_install(
                "another-model",
                ["flash-attn==2.8.3.post1+cvte1"],
                fake_venv_manager,
                {"find_links": ["/wheels"]},
                True,
            )

        validate_mock.assert_not_called()
        run_mock.assert_not_called()

    def test_no_find_links_warns_and_uses_native_attention(
        self, fake_venv_manager, caplog
    ):
        with mock.patch(
            "xinference.core.virtual_env_manager._validate_flash_attn_install",
            return_value=False,
        ):
            apply_flash_attn_wheel_post_install(
                "jina-embeddings-v3",
                ["flash-attn==2.8.3.post1+cvte1"],
                fake_venv_manager,
                {},
                True,
            )

        assert "no Find Links source was configured" in caplog.text
        assert "native attention" in caplog.text

    def test_find_links_install_uses_binary_reinstall_and_validates(
        self, fake_venv_manager
    ):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._validate_flash_attn_install",
                return_value=True,
            ) as validate_mock,
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=mock.MagicMock(returncode=0),
            ) as run_mock,
        ):
            apply_flash_attn_wheel_post_install(
                "jina-embeddings-v3",
                ["flash-attn==2.8.3.post1+cvte1"],
                fake_venv_manager,
                {
                    "index_url": "https://mirror.example/simple",
                    "find_links": ["/wheels/jina"],
                },
                True,
            )

        command = run_mock.call_args.args[0]
        assert command[:5] == [
            "/fake/uv",
            "pip",
            "install",
            "--python",
            "/fake/venv/bin/python",
        ]
        for option in ("--no-deps", "--reinstall", "--only-binary=:all:"):
            assert option in command
        assert command[command.index("--find-links") + 1] == "/wheels/jina"
        assert "--no-index" not in command
        assert command[-1] == "flash-attn==2.8.3.post1+cvte1"
        validate_mock.assert_called_once_with(
            fake_venv_manager,
            ["flash-attn==2.8.3.post1+cvte1"],
            cancel_event=None,
        )

    def test_find_links_install_failure_is_fatal_and_redacts_output(
        self, fake_venv_manager, caplog
    ):
        result = mock.MagicMock(
            returncode=1,
            stdout="Downloading https://user:password@example.com/wheel",
            stderr="authentication failed: token=secret-token",
        )
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run",
            return_value=result,
        ):
            with pytest.raises(RuntimeError, match="installation failed") as exc_info:
                apply_flash_attn_wheel_post_install(
                    "jina-embeddings-v3",
                    ["flash-attn==2.8.3.post1+cvte1"],
                    fake_venv_manager,
                    {"find_links": ["/wheels/jina"]},
                    True,
                )

        message = str(exc_info.value)
        assert "stdout=" in message
        assert "stderr=" in message
        assert "https://***@example.com/wheel" in message
        assert "token=***" in message
        assert "password" not in message
        assert "secret-token" not in message
        assert "https://***@example.com/wheel" in caplog.text
        assert "secret-token" not in caplog.text

    def test_validation_failure_after_install_is_fatal(self, fake_venv_manager):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=mock.MagicMock(returncode=0),
            ),
            mock.patch(
                "xinference.core.virtual_env_manager._validate_flash_attn_install",
                return_value=False,
            ),
        ):
            with pytest.raises(RuntimeError, match="validation failed"):
                apply_flash_attn_wheel_post_install(
                    "jina-embeddings-v3",
                    ["flash-attn==2.8.3.post1+cvte1"],
                    fake_venv_manager,
                    {"find_links": ["/wheels/jina"]},
                    True,
                )

    def test_validation_uses_clean_process_and_checks_version(
        self, fake_venv_manager, monkeypatch
    ):
        monkeypatch.setenv("VIRTUAL_ENV", "/parent/venv")
        monkeypatch.setenv("PYTHONPATH", "/parent/pythonpath")
        monkeypatch.setenv("PYTHONHOME", "/parent/pythonhome")
        result = mock.MagicMock(
            returncode=0,
            stdout='{"version": "2.8.3.post1+cvte1"}\n',
        )
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run", return_value=result
        ) as run_mock:
            assert _validate_flash_attn_install(
                fake_venv_manager, ["flash-attn==2.8.3.post1+cvte1"]
            )

        command = run_mock.call_args.args[0]
        assert command[:2] == ["/fake/venv/bin/python", "-c"]
        assert 'metadata.distribution("flash-attn")' in command[2]
        assert "from flash_attn import flash_attn_func" in command[2]
        child_env = run_mock.call_args.kwargs["env"]
        assert "VIRTUAL_ENV" not in child_env
        assert "PYTHONPATH" not in child_env
        assert "PYTHONHOME" not in child_env

    def test_validation_failure_logs_subprocess_output(self, fake_venv_manager, caplog):
        result = mock.MagicMock(
            returncode=1,
            stdout="validation stdout",
            stderr="ImportError: libcudart.so not found",
        )
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run", return_value=result
        ):
            assert not _validate_flash_attn_install(
                fake_venv_manager, ["flash-attn==2.8.3.post1+cvte1"]
            )

        assert "validation stdout" in caplog.text
        assert "ImportError: libcudart.so not found" in caplog.text


class TestValidateVirtualEnvFindLinks:
    def test_accepts_canonical_paths_and_deduplicates(self, tmp_path):
        allowed = tmp_path / "allowed"
        wheels = allowed / "wheels"
        wheels.mkdir(parents=True)

        result = validate_virtual_env_find_links(
            [str(wheels), f"  {wheels}  ", ""],
            allowed_roots=(str(allowed),),
        )

        assert result == [str(wheels.resolve())]

    @pytest.mark.parametrize(
        "value, message",
        [
            ("relative/wheels", "must be absolute"),
            ("https://example.com/wheels", "absolute local directories"),
            ("file:///srv/wheels", "absolute local directories"),
        ],
    )
    def test_rejects_non_local_absolute_paths(self, tmp_path, value, message):
        with pytest.raises(ValueError, match=message):
            validate_virtual_env_find_links([value], allowed_roots=(str(tmp_path),))

    def test_rejects_non_list_and_non_string_entries(self, tmp_path):
        with pytest.raises(ValueError, match="must be a list"):
            validate_virtual_env_find_links(  # type: ignore[arg-type]
                str(tmp_path), allowed_roots=(str(tmp_path),)
            )
        with pytest.raises(ValueError, match="entries must be strings"):
            validate_virtual_env_find_links(  # type: ignore[list-item]
                [123], allowed_roots=(str(tmp_path),)
            )

    def test_rejects_missing_files_and_regular_files(self, tmp_path):
        with pytest.raises(ValueError, match="does not exist"):
            validate_virtual_env_find_links(
                [str(tmp_path / "missing")], allowed_roots=(str(tmp_path),)
            )

        wheel = tmp_path / "package.whl"
        wheel.write_text("not a wheel")
        with pytest.raises(ValueError, match="not a directory"):
            validate_virtual_env_find_links(
                [str(wheel)], allowed_roots=(str(tmp_path),)
            )

    def test_rejects_path_outside_allowed_roots(self, tmp_path):
        allowed = tmp_path / "allowed"
        outside = tmp_path / "allowed-suffix"
        allowed.mkdir()
        outside.mkdir()

        with pytest.raises(ValueError, match="outside the configured allowed roots"):
            validate_virtual_env_find_links(
                [str(outside)], allowed_roots=(str(allowed),)
            )

    def test_rejects_symlink_escape(self, tmp_path):
        allowed = tmp_path / "allowed"
        outside = tmp_path / "outside"
        allowed.mkdir()
        outside.mkdir()
        link = allowed / "wheels"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks are not available")

        with pytest.raises(ValueError, match="outside the configured allowed roots"):
            validate_virtual_env_find_links([str(link)], allowed_roots=(str(allowed),))

    def test_rejects_unreadable_directory(self, tmp_path):
        with mock.patch(
            "xinference.core.virtual_env_manager.os.access", return_value=False
        ):
            with pytest.raises(ValueError, match="not readable"):
                validate_virtual_env_find_links(
                    [str(tmp_path)], allowed_roots=(str(tmp_path),)
                )

    def test_empty_allowed_roots_disables_feature(self, tmp_path):
        with pytest.raises(ValueError, match="disabled on this worker"):
            validate_virtual_env_find_links([str(tmp_path)], allowed_roots=())

    def test_merge_preserves_configured_sources(self):
        assert merge_virtual_env_find_links(
            ["https://packages.example/wheels", "/srv/wheels"],
            ["/srv/wheels", "/opt/wheels"],
        ) == [
            "https://packages.example/wheels",
            "/srv/wheels",
            "/opt/wheels",
        ]


class TestEnsureFlashinferCubinMatchesPostInstall:
    @pytest.fixture
    def fake_venv_manager(self):
        manager = mock.MagicMock()
        manager._get_uv_path.return_value = "/fake/uv"
        manager.env_path = "/fake/venv"
        return manager

    @pytest.fixture(autouse=True)
    def clean_env(self, monkeypatch):
        monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)

    def test_matching_versions_are_noop(self, fake_venv_manager):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.14", "0.6.14"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run"
            ) as run_mock,
        ):
            ensure_flashinfer_cubin_matches_post_install("vllm", fake_venv_manager)

        run_mock.assert_not_called()
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    def test_mismatched_cubin_is_synchronized(self, fake_venv_manager):
        result = mock.MagicMock(returncode=0)
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.14", "0.6.6", "0.6.14"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=result,
            ) as run_mock,
        ):
            ensure_flashinfer_cubin_matches_post_install("vllm", fake_venv_manager)

        cmd = run_mock.call_args[0][0]
        assert "flashinfer-cubin==0.6.14" in cmd
        assert FLASHINFER_CUBIN_WHEEL_URL in cmd
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    def test_failed_sync_sets_version_check_bypass(self, fake_venv_manager):
        result = mock.MagicMock(returncode=1, stderr="wheel unavailable")
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.14", "0.6.6"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=result,
            ),
        ):
            ensure_flashinfer_cubin_matches_post_install("vllm", fake_venv_manager)

        assert os.environ.get("FLASHINFER_DISABLE_VERSION_CHECK") == "1"

    def test_offline_mismatch_uses_version_check_bypass(self, fake_venv_manager):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.14", "0.6.6"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run"
            ) as run_mock,
        ):
            ensure_flashinfer_cubin_matches_post_install(
                "vllm", fake_venv_manager, allow_public_install=False
            )

        run_mock.assert_not_called()
        assert os.environ.get("FLASHINFER_DISABLE_VERSION_CHECK") == "1"

    def test_offline_mismatch_uses_configured_find_links(self, fake_venv_manager):
        result = mock.MagicMock(returncode=0)
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.14", "0.6.6", "0.6.14"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=result,
            ) as run_mock,
        ):
            ensure_flashinfer_cubin_matches_post_install(
                "vllm",
                fake_venv_manager,
                allow_public_install=False,
                conf={"find_links": "/srv/wheels"},
            )

        cmd = run_mock.call_args[0][0]
        assert ["--find-links", "/srv/wheels"] == cmd[7:9]
        assert "--no-index" in cmd
        assert FLASHINFER_CUBIN_WHEEL_URL not in cmd
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    def test_non_vllm_engine_is_noop(self, fake_venv_manager):
        with mock.patch(
            "xinference.core.virtual_env_manager._get_virtualenv_distribution_version"
        ) as version_mock:
            ensure_flashinfer_cubin_matches_post_install("sglang", fake_venv_manager)

        version_mock.assert_not_called()


class TestEnsureSGLangInheritedPackagesCompatiblePostInstall:
    @pytest.fixture
    def fake_venv_manager(self):
        manager = mock.MagicMock()
        manager._get_uv_path.return_value = "/fake/uv"
        manager.get_python_path.return_value = "/fake/venv/bin/python"
        manager.env_path = "/fake/venv"
        return manager

    def test_matching_versions_are_noop(self, fake_venv_manager):
        versions = {"numpy": "2.2.6", "pandas": "2.3.3"}
        with (
            mock.patch("importlib.metadata.version", side_effect=versions.__getitem__),
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=lambda _manager, name, _cancel_event: versions[name],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run"
            ) as run_mock,
        ):
            ensure_sglang_inherited_packages_compatible_post_install(
                "sglang", fake_venv_manager
            )

        run_mock.assert_not_called()

    def test_cached_newer_numpy_is_removed(self, fake_venv_manager):
        result = mock.MagicMock(returncode=0, stderr="")
        versions = {"numpy": "2.2.6", "pandas": "2.3.3"}
        with (
            mock.patch("importlib.metadata.version", side_effect=versions.__getitem__),
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["2.4.1", "2.2.6", "2.3.3"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=result,
            ) as run_mock,
        ):
            ensure_sglang_inherited_packages_compatible_post_install(
                "sglang", fake_venv_manager
            )

        assert run_mock.call_args[0][0] == [
            "/fake/uv",
            "pip",
            "uninstall",
            "--python",
            "/fake/venv/bin/python",
            "numpy",
        ]

    def test_cached_pandas_3_is_removed(self, fake_venv_manager):
        result = mock.MagicMock(returncode=0, stderr="")
        versions = {"numpy": "2.2.6", "pandas": "2.3.3"}
        with (
            mock.patch("importlib.metadata.version", side_effect=versions.__getitem__),
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["2.2.6", "3.0.0", "2.3.3"],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager.subprocess.run",
                return_value=result,
            ) as run_mock,
        ):
            ensure_sglang_inherited_packages_compatible_post_install(
                "sglang", fake_venv_manager
            )

        assert run_mock.call_args[0][0] == [
            "/fake/uv",
            "pip",
            "uninstall",
            "--python",
            "/fake/venv/bin/python",
            "pandas",
        ]

    def test_other_engines_are_untouched(self, fake_venv_manager):
        with mock.patch("importlib.metadata.version") as version_mock:
            ensure_sglang_inherited_packages_compatible_post_install(
                "vllm", fake_venv_manager
            )

        version_mock.assert_not_called()


class TestApplyFlashinferAotPostInstall:
    """Tests for apply_flashinfer_aot_post_install() behavior."""

    @pytest.fixture
    def fake_venv_manager(self):
        """Build a minimal fake virtual_env_manager with _get_uv_path and env_path."""
        m = mock.MagicMock()
        m.get_python_path.return_value = None
        m._get_uv_path.return_value = "/fake/uv"
        m.env_path = "/fake/venv"
        return m

    @pytest.fixture(autouse=True)
    def clean_env(self, monkeypatch):
        """Auto-clean FLASHINFER_DISABLE_VERSION_CHECK before each test."""
        monkeypatch.delenv("FLASHINFER_DISABLE_VERSION_CHECK", raising=False)

    def test_skipped_for_non_target_arch(self, fake_venv_manager):
        """Non-target architecture should not invoke subprocess."""
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run"
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm", ["LlamaForCausalLM"], fake_venv_manager, {}
            )
            run_mock.assert_not_called()

    def test_skipped_for_non_vllm_engine(self, fake_venv_manager):
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run"
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "sglang", ["Qwen3_5MoeForConditionalGeneration"], fake_venv_manager, {}
            )
            run_mock.assert_not_called()

    @pytest.mark.parametrize(
        "installed, cache",
        [("0.6.12", None), ("0.7.3+cu130", "0.7.3+cu130"), ("unknown", None)],
    )
    def test_preserve_newer_flashinfer(self, fake_venv_manager, installed, cache):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=[installed, cache],
            ),
            mock.patch("xinference.core.virtual_env_manager.subprocess.run") as run,
        ):
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
            )
        run.assert_not_called()
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    def test_remove_stale_flashinfer_jit_cache_offline(self, fake_venv_manager):
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.12", "0.6.11.post3+cu130", None],
            ) as version,
            mock.patch(
                "xinference.core.virtual_env_manager._run_post_install_command",
                return_value=mock.Mock(returncode=0),
            ) as run,
        ):
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
                allow_public_install=False,
            )
        assert [call.args[1] for call in version.call_args_list] == [
            "flashinfer-python",
            "flashinfer-jit-cache",
            "flashinfer-jit-cache",
        ]
        run.assert_called_once_with(
            [
                "/fake/uv",
                "pip",
                "uninstall",
                "--python",
                "/fake/venv",
                "flashinfer-jit-cache",
            ],
            None,
        )
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    @pytest.mark.parametrize("returncode", [1, 0])
    def test_stale_cache_cannot_be_removed(self, fake_venv_manager, returncode):
        stale = "0.6.11.post3+cu130"
        with (
            mock.patch(
                "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
                side_effect=["0.6.12", stale, stale],
            ),
            mock.patch(
                "xinference.core.virtual_env_manager._run_post_install_command",
                return_value=mock.Mock(returncode=returncode),
            ),
            pytest.raises(RuntimeError, match="stale flashinfer-jit-cache"),
        ):
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
            )

    @mock.patch(
        "xinference.core.virtual_env_manager._get_virtualenv_distribution_version",
        return_value="0.6.8.post1",
    )
    def test_success_no_env_var_set(self, _version, fake_venv_manager):
        """Successful upgrade should NOT set FLASHINFER_DISABLE_VERSION_CHECK."""
        result = mock.MagicMock()
        result.returncode = 0
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run", return_value=result
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
            )
            run_mock.assert_called_once()
            cmd = run_mock.call_args[0][0]
            assert "--no-deps" in cmd
            assert "--upgrade" in cmd
            assert "flashinfer.ai" in " ".join(cmd)
            for pkg in FLASHINFER_AOT_PACKAGES:
                assert pkg in cmd
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    def test_failure_sets_fallback_env_var(self, fake_venv_manager):
        """Failed upgrade should set FLASHINFER_DISABLE_VERSION_CHECK=1."""
        result = mock.MagicMock()
        result.returncode = 1
        result.stderr = "network unreachable"
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run", return_value=result
        ):
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
            )
        assert os.environ.get("FLASHINFER_DISABLE_VERSION_CHECK") == "1"

    def test_exception_sets_fallback_env_var(self, fake_venv_manager):
        """Subprocess exception should set FLASHINFER_DISABLE_VERSION_CHECK=1."""
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run",
            side_effect=FileNotFoundError("uv not found"),
        ):
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
            )
        assert os.environ.get("FLASHINFER_DISABLE_VERSION_CHECK") == "1"

    def test_extra_index_url_used_before_public_fallback(self, fake_venv_manager):
        configured_result = mock.MagicMock(returncode=1, stderr="package missing")
        fallback_result = mock.MagicMock(returncode=0)
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run",
            side_effect=[configured_result, fallback_result],
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {"extra_index_url": ["https://wheels.vllm.ai/0.19.0/cu130"]},
                "13.0",
            )

        configured_cmd = run_mock.call_args_list[0][0][0]
        fallback_cmd = run_mock.call_args_list[1][0][0]
        assert "wheels.vllm.ai" in " ".join(configured_cmd)
        assert "flashinfer.ai" not in " ".join(configured_cmd)
        assert "wheels.vllm.ai" not in " ".join(fallback_cmd)
        assert "flashinfer.ai" in " ".join(fallback_cmd)

    def test_extra_index_url_string_used_before_public_fallback(
        self, fake_venv_manager
    ):
        configured_result = mock.MagicMock(returncode=1, stderr="package missing")
        fallback_result = mock.MagicMock(returncode=0)
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run",
            side_effect=[configured_result, fallback_result],
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {"extra_index_url": "https://wheels.vllm.ai/0.19.0/cu130"},
                "13.0",
            )

        configured_cmd = run_mock.call_args_list[0][0][0]
        fallback_cmd = run_mock.call_args_list[1][0][0]
        assert "wheels.vllm.ai" in " ".join(configured_cmd)
        assert "flashinfer.ai" not in " ".join(configured_cmd)
        assert "wheels.vllm.ai" not in " ".join(fallback_cmd)
        assert "flashinfer.ai" in " ".join(fallback_cmd)

    def test_configured_source_success_skips_public_fallback(self, fake_venv_manager):
        result = mock.MagicMock(returncode=0)
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run", return_value=result
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {"find_links": "/srv/wheels"},
                "13.0",
            )

        run_mock.assert_called_once()
        cmd = run_mock.call_args[0][0]
        assert ["--find-links", "/srv/wheels"] == cmd[8:10]
        assert "--no-index" in cmd
        assert FLASHINFER_AOT_WHEEL_URL not in cmd

    def test_reuses_configured_source_options_before_public_fallback(
        self, fake_venv_manager
    ):
        configured_result = mock.MagicMock(returncode=1, stderr="package missing")
        fallback_result = mock.MagicMock(returncode=0)
        conf = {
            "index_url": "https://packages.example/simple",
            "find_links": "/srv/wheels",
            "trusted_host": "packages.example",
            "index_strategy": "unsafe-best-match",
        }
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run",
            side_effect=[configured_result, fallback_result],
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                conf,
                "13.0",
            )

        configured_cmd = run_mock.call_args_list[0][0][0]
        configured_index_pos = configured_cmd.index("--default-index")
        assert (
            configured_cmd[configured_index_pos + 1]
            == "https://packages.example/simple"
        )
        assert "--find-links" in configured_cmd
        assert "/srv/wheels" in configured_cmd
        assert "--trusted-host" in configured_cmd
        assert "packages.example" in configured_cmd
        assert "--index-strategy" in configured_cmd
        assert "unsafe-best-match" in configured_cmd
        assert FLASHINFER_AOT_WHEEL_URL not in configured_cmd

        fallback_cmd = run_mock.call_args_list[1][0][0]
        fallback_index_pos = fallback_cmd.index("--default-index")
        assert fallback_cmd[fallback_index_pos + 1] == FLASHINFER_AOT_WHEEL_URL
        assert "https://packages.example/simple" not in fallback_cmd
        assert "--find-links" not in fallback_cmd
        assert "--trusted-host" not in fallback_cmd
        assert "--index-strategy" not in fallback_cmd

    def test_offline_mode_uses_configured_find_links(self, fake_venv_manager):
        result = mock.MagicMock(returncode=0)
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run", return_value=result
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {"find_links": "/srv/wheels"},
                "13.0",
                allow_public_install=False,
            )

        cmd = run_mock.call_args[0][0]
        assert "--find-links" in cmd
        assert "/srv/wheels" in cmd
        assert "--no-index" in cmd
        assert FLASHINFER_AOT_WHEEL_URL not in cmd

    def test_offline_mode_without_source_skips_install(self, fake_venv_manager):
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run"
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "13.0",
                allow_public_install=False,
            )

        run_mock.assert_not_called()
        assert "FLASHINFER_DISABLE_VERSION_CHECK" not in os.environ

    def test_skipped_for_non_cu130_cuda(self, fake_venv_manager):
        """CUDA 12.x must skip — AOT packages are +cu130 only."""
        with mock.patch(
            "xinference.core.virtual_env_manager.subprocess.run"
        ) as run_mock:
            apply_flashinfer_aot_post_install(
                "vllm",
                ["Qwen3_5MoeForConditionalGeneration"],
                fake_venv_manager,
                {},
                "12.0",
            )
            run_mock.assert_not_called()


class TestGetEngineCriticalDependencySpecs:
    """Tests for get_engine_critical_dependency_specs().

    Covers the skip_installed inheritance hole: when the parent env's engine
    copy satisfies the requested spec, the venv skips installing the engine,
    so nothing enforces the engine's own declared dependency requirements
    (e.g. sglang declares transformers==4.57.1 while the Docker image ships
    transformers 5.x, which breaks sglang.srt at import).
    """

    def _patch_metadata(self, versions, requires_map=None):
        requires_map = requires_map or {}

        def fake_version(name):
            try:
                return versions[name.lower()]
            except KeyError:
                raise importlib.metadata.PackageNotFoundError(name)

        def fake_requires(name):
            if name.lower() not in versions:
                raise importlib.metadata.PackageNotFoundError(name)
            return requires_map.get(name.lower(), [])

        return mock.patch.multiple(
            "importlib.metadata", version=fake_version, requires=fake_requires
        )

    def test_incompatible_parent_dependency_adds_declared_spec(self):
        with self._patch_metadata(
            {"sglang": "0.5.6", "transformers": "5.5.0"},
            {"sglang": ["transformers==4.57.1"]},
        ):
            specs = get_engine_critical_dependency_specs("sglang", ["sglang>=0.5.6"])
        assert specs == ["transformers==4.57.1"]

    def test_compatible_parent_dependency_is_noop(self):
        with self._patch_metadata(
            {"sglang": "0.5.6", "transformers": "4.57.1"},
            {"sglang": ["transformers==4.57.1"]},
        ):
            specs = get_engine_critical_dependency_specs("sglang", ["sglang>=0.5.6"])
        assert specs == []

    @pytest.mark.parametrize("compatible", [False, True])
    def test_trt_inherited_engine_enforces_its_runtime_requirements(self, compatible):
        versions = {
            "tensorrt_llm": "1.2.1",
            "torch": "2.9.1+cu130" if compatible else "2.10.0+cu130",
            "numpy": "1.26.4" if compatible else "2.3.0",
            "transformers": "4.57.3" if compatible else "5.5.0",
        }
        declared = ["torch<=2.10.0a0,>=2.9.1", "numpy<2", "transformers==4.57.3"]
        with self._patch_metadata(versions, {"tensorrt_llm": declared}):
            specs = get_engine_critical_dependency_specs(
                "TRT-LLM", get_engine_virtualenv_packages("TRT-LLM")
            )
        assert set(specs) == (set() if compatible else set(declared))

    def test_trt_fresh_install_accepts_both_distribution_spellings(self):
        with self._patch_metadata(
            {"tensorrt_llm": "1.2.1", "numpy": "2.3.0"},
            {"tensorrt_llm": ["numpy<2"]},
        ):
            assert (
                get_engine_critical_dependency_specs("TRT-LLM", ["tensorrt-llm==1.1.0"])
                == []
            )

    def test_explicit_prerelease_parent_keeps_its_own_dependency_requirements(self):
        versions = {
            "tensorrt_llm": "1.3.0rc24",
            "torch": "2.10.0",
            "numpy": "2.3.0",
            "transformers": "4.57.3",
        }
        declared = ["torch>=2.10", "numpy>=2", "transformers>=5.1"]
        with self._patch_metadata(versions, {"tensorrt_llm": declared}):
            specs = get_engine_critical_dependency_specs(
                "TRT-LLM", ["tensorrt_llm==1.3.0rc24"]
            )
        assert specs == ["transformers>=5.1"]

    def test_engine_absent_from_parent_is_noop(self):
        """Without a parent copy the venv resolves the engine and its full
        dependency closure itself; nothing to compensate for."""
        with self._patch_metadata({"transformers": "5.5.0"}):
            specs = get_engine_critical_dependency_specs("sglang", ["sglang>=0.5.6"])
        assert specs == []

    def test_requested_spec_forcing_fresh_engine_install_is_noop(self):
        """A parent copy not satisfying the requested spec means the venv
        installs its own engine with full dependency resolution."""
        with self._patch_metadata(
            {"sglang": "0.5.6", "transformers": "5.5.0"},
            {"sglang": ["transformers==4.57.1"]},
        ):
            specs = get_engine_critical_dependency_specs("sglang", ["sglang>=0.5.7"])
        assert specs == []

    def test_explicit_dependency_spec_wins(self):
        with self._patch_metadata(
            {"sglang": "0.5.6", "transformers": "5.5.0"},
            {"sglang": ["transformers==4.57.1"]},
        ):
            specs = get_engine_critical_dependency_specs(
                "sglang", ["sglang>=0.5.6", "transformers==4.55.0"]
            )
        assert specs == []

    def test_missing_dependency_is_added(self):
        with self._patch_metadata(
            {"sglang": "0.5.6"},
            {"sglang": ["transformers==4.57.1"]},
        ):
            specs = get_engine_critical_dependency_specs("sglang", ["sglang>=0.5.6"])
        assert specs == ["transformers==4.57.1"]

    def test_extra_marker_requirements_ignored(self):
        with self._patch_metadata(
            {"sglang": "0.5.6", "transformers": "5.5.0"},
            {"sglang": ['transformers==4.57.1 ; extra == "srt"']},
        ):
            specs = get_engine_critical_dependency_specs("sglang", ["sglang>=0.5.6"])
        assert specs == []

    def test_non_critical_engine_is_noop(self):
        specs = get_engine_critical_dependency_specs("vllm", ["vllm>=0.11.2"])
        assert specs == []

    def test_no_engine_is_noop(self):
        assert get_engine_critical_dependency_specs(None, []) == []

    def test_unparseable_package_entries_are_skipped(self):
        with self._patch_metadata(
            {"sglang": "0.5.6", "transformers": "5.5.0"},
            {"sglang": ["transformers==4.57.1"]},
        ):
            specs = get_engine_critical_dependency_specs(
                "sglang",
                [
                    "#system_torch#",
                    'https://example.com/sgl_kernel-0.3.21+cu130-cp310-abi3-manylinux2014_x86_64.whl ; cuda_version == "13.0"',
                    "sglang>=0.5.6",
                ],
            )
        assert specs == ["transformers==4.57.1"]


def test_remove_virtual_env_rejects_active_model(tmp_path, monkeypatch):
    from xinference import constants

    virtual_env_root = tmp_path / "virtualenv"
    env_path = virtual_env_root / "v4" / "Qwen3.8-Flash-Next" / "vllm" / "3.12"
    env_path.mkdir(parents=True)
    monkeypatch.setattr(constants, "XINFERENCE_VIRTUAL_ENV_DIR", str(virtual_env_root))
    manager = VirtualEnvManager("worker-0")

    with pytest.raises(VirtualEnvConflictError, match="models are using it"):
        manager.remove_virtual_env(
            "Qwen3.8-Flash-Next",
            "vllm",
            "3.12",
            active_model_uids_by_path={str(env_path): ["qwen-rep0"]},
        )

    assert env_path.exists()


def test_remove_virtual_env_allows_delete_after_final_release(tmp_path, monkeypatch):
    from xinference import constants

    virtual_env_root = tmp_path / "virtualenv"
    env_path = virtual_env_root / "v4" / "Qwen3.8-Flash-Next" / "vllm" / "3.12"
    env_path.mkdir(parents=True)
    monkeypatch.setattr(constants, "XINFERENCE_VIRTUAL_ENV_DIR", str(virtual_env_root))
    manager = VirtualEnvManager("worker-0")

    assert manager.remove_virtual_env(
        "Qwen3.8-Flash-Next",
        "vllm",
        "3.12",
        active_model_uids_by_path={},
    )
    assert not env_path.exists()


def test_list_virtual_env_packages_returns_direct_distribution_sizes(
    tmp_path, monkeypatch
):
    from xinference.core import virtual_env_manager

    virtual_env_root = tmp_path / "virtualenv"
    environment_path = virtual_env_root / "v4" / "Qwen3" / "vllm" / "3.12"
    site_packages_path = environment_path / "lib" / "python3.12" / "site-packages"
    package_file = site_packages_path / "demo_package" / "__init__.py"
    metadata_file = site_packages_path / "demo_package-1.2.3.dist-info" / "METADATA"
    record_file = site_packages_path / "demo_package-1.2.3.dist-info" / "RECORD"

    package_file.parent.mkdir(parents=True)
    metadata_file.parent.mkdir()
    package_file.write_text("value = 1\n")
    metadata_file.write_text(
        "Metadata-Version: 2.1\nName: demo-package\nVersion: 1.2.3\n"
    )
    record_file.write_text(
        "demo_package/__init__.py,,\n"
        "demo_package-1.2.3.dist-info/METADATA,,\n"
        "demo_package-1.2.3.dist-info/RECORD,,\n"
    )
    (site_packages_path / "not-in-record.py").write_text("ignored = True\n")
    monkeypatch.setattr(
        virtual_env_manager, "XINFERENCE_VIRTUAL_ENV_DIR", str(virtual_env_root)
    )

    result = VirtualEnvManager("worker-0").list_virtual_env_packages(
        "Qwen3", "vllm", "3.12"
    )

    assert result["model_name"] == "Qwen3"
    assert result["worker_ip"] == "worker-0"
    assert result["packages"] == [
        {
            "name": "demo-package",
            "version": "1.2.3",
            "size_bytes": sum(
                path.stat().st_size
                for path in (package_file, metadata_file, record_file)
            ),
        }
    ]


def test_get_distribution_size_skips_invalid_or_outside_files(tmp_path):
    environment_path = tmp_path / "virtualenv"
    package_file = environment_path / "package.py"
    outside_file = tmp_path / "outside.py"
    environment_path.mkdir()
    package_file.write_text("package = True\n")
    outside_file.write_text("outside = True\n")

    distribution = mock.Mock()
    distribution.files = ["package.py", "outside.py", "invalid.py"]
    distribution.locate_file.side_effect = [package_file, outside_file, None]

    assert (
        VirtualEnvManager._get_distribution_size(distribution, environment_path)
        == package_file.stat().st_size
    )


def test_list_virtual_env_packages_requires_exact_environment(tmp_path, monkeypatch):
    from xinference.core import virtual_env_manager

    monkeypatch.setattr(
        virtual_env_manager, "XINFERENCE_VIRTUAL_ENV_DIR", str(tmp_path / "virtualenv")
    )

    with pytest.raises(ValueError, match="Virtual environment not found"):
        VirtualEnvManager("worker-0").list_virtual_env_packages("Qwen3", "vllm", "3.12")


def test_cancel_post_install_stops_process_and_skips_public_fallback(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from ..virtual_env_manager import PostInstallCancelled

    attempts = tmp_path / "attempts"
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys, time; "
        "with_open = Path(sys.argv[1]).open('a'); "
        "with_open.write('started\\n'); with_open.close(); time.sleep(30); sys.exit(1)",
        str(attempts),
    ]
    cancelled = threading.Event()
    with (
        mock.patch(
            "xinference.core.virtual_env_manager.subprocess.Popen",
            wraps=subprocess.Popen,
        ) as popen,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        install = executor.submit(
            _run_uv_install_with_source_fallback,
            command,
            ["flashinfer-cubin"],
            {"index_url": "https://example.invalid/simple"},
            public_index_urls=[FLASHINFER_CUBIN_WHEEL_URL],
            cancel_event=cancelled,
        )
        try:
            deadline = time.monotonic() + 5
            while not attempts.exists() or not attempts.read_text():
                if install.done():
                    install.result()
                    pytest.fail("post-install command exited before cancellation")
                if time.monotonic() > deadline:
                    pytest.fail("post-install command did not start")
                time.sleep(0.01)
        finally:
            cancelled.set()
        with pytest.raises(PostInstallCancelled):
            install.result(timeout=5)
        assert popen.call_count == 1
        assert attempts.read_text() == "started\n"


@pytest.mark.skipif(sys.platform != "linux", reason="checks Linux process state")
@pytest.mark.parametrize("tracked_uv", [False, True])
def test_cancel_dependency_command_kills_build_subprocess(tmp_path, tracked_uv):
    from concurrent.futures import ThreadPoolExecutor

    from ..virtual_env_manager import PostInstallCancelled, _run_post_install_command

    child_pid_file = tmp_path / "build.pid"
    build = "import time; time.sleep(30)"
    launcher = (
        "import subprocess, sys; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', sys.argv[2]]); "
        "Path(sys.argv[1]).write_text(str(child.pid)); child.wait()"
    )
    command = [sys.executable, "-c", launcher, str(child_pid_file), build]
    cancelled = threading.Event()
    cancel = cancelled.set
    expected_error = PostInstallCancelled

    def install_dependencies():
        _run_post_install_command(command, cancelled)

    if tracked_uv:
        from xoscar.virtualenv.uv import UVVirtualEnvManager

        if not hasattr(UVVirtualEnvManager, "_tracked_install_process"):
            pytest.skip("xoscar does not expose tracked dependency processes")
        from xoscar.virtualenv.uv import UVInstallCancelled

        from ..worker import ProcessGroupUVVirtualEnvManager

        manager = ProcessGroupUVVirtualEnvManager(tmp_path)
        cancel = manager.cancel_install
        expected_error = UVInstallCancelled

        def install_dependencies():
            with manager.dependency_operations():
                with manager._tracked_install_process(command) as process:
                    process.wait()

    with ThreadPoolExecutor(max_workers=1) as executor:
        install = executor.submit(install_dependencies)
        deadline = time.monotonic() + 5
        pid = None
        try:
            while pid is None:
                if child_pid_file.exists() and (value := child_pid_file.read_text()):
                    pid = int(value)
                    break
                if install.done():
                    install.result()
                    pytest.fail("uv exited before starting its build process")
                if time.monotonic() > deadline:
                    pytest.fail("uv did not start its build process")
                time.sleep(0.01)
        finally:
            cancel()

        with pytest.raises(expected_error):
            install.result(timeout=5)

    assert pid is not None
    deadline = time.monotonic() + 5
    status = Path(f"/proc/{pid}/stat")
    while time.monotonic() < deadline:
        try:
            state = status.read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            break
        if state == "Z":
            break
        time.sleep(0.01)
    else:
        pytest.fail("build process survived cancellation")


@pytest.mark.parametrize("hook", ["flash-attn", "sglang"])
def test_post_install_hooks_propagate_cancellation(hook, monkeypatch):
    from xinference.core import virtual_env_manager as module

    manager = mock.MagicMock()
    manager._get_uv_path.return_value = "/fake/uv"
    manager.get_python_path.return_value = "/fake/venv/bin/python"
    cancelled = threading.Event()

    def cancel_command(command, cancel_event):
        assert cancel_event is cancelled
        assert command[2] == ("install" if hook == "flash-attn" else "uninstall")
        cancelled.set()
        raise module.PostInstallCancelled("cancelled")

    run = mock.Mock(side_effect=cancel_command)
    validate = mock.Mock()
    distribution = mock.Mock(return_value="3.0.0")
    monkeypatch.setattr(module, "_run_post_install_command", run)
    monkeypatch.setattr(module, "_validate_flash_attn_install", validate)
    monkeypatch.setattr(module, "_get_virtualenv_distribution_version", distribution)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "2.2.0")
    with pytest.raises(module.PostInstallCancelled):
        if hook == "flash-attn":
            apply_flash_attn_wheel_post_install(
                "jina-embeddings-v3",
                ["flash-attn"],
                manager,
                {"find_links": ["/wheels"]},
                True,
                cancel_event=cancelled,
            )
        else:
            ensure_sglang_inherited_packages_compatible_post_install(
                "sglang", manager, cancel_event=cancelled
            )
    assert cancelled.is_set()
    assert run.call_count == 1
    validate.assert_not_called()
    if hook == "sglang":
        distribution.assert_called_once_with(manager, "numpy", cancelled)


@pytest.mark.parametrize("operation", ["uninstall", "version-probe"])
def test_dependency_commands_propagate_cancellation(operation, monkeypatch):
    from xinference.core import virtual_env_manager as module
    from xinference.core.worker import WorkerActor

    manager = mock.MagicMock()
    manager.get_python_path.return_value = sys.executable
    cancelled = threading.Event()
    run = mock.Mock(side_effect=module.PostInstallCancelled("cancelled"))
    monkeypatch.setattr(module, "_run_post_install_command", run)

    monkeypatch.setattr(importlib.metadata, "version", lambda _: "2.2.0")
    with pytest.raises(module.PostInstallCancelled):
        if operation == "uninstall":
            WorkerActor._uninstall_venv_package(manager, "onnxruntime", cancelled)
        else:
            ensure_sglang_inherited_packages_compatible_post_install(
                "sglang", manager, cancel_event=cancelled
            )

    run.assert_called_once()
    command, actual_event = run.call_args.args
    assert actual_event is cancelled
    assert command[0] == sys.executable
    if operation == "uninstall":
        assert command[1:] == ["-m", "pip", "uninstall", "-y", "onnxruntime"]
    else:
        assert command[1] == "-c"
        assert "metadata.version('numpy')" in command[2]
