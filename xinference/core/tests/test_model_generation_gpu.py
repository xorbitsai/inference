# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Opt-in GPU acceptance with continuous HTTP requests and an in-flight stream.

Set XINFERENCE_TEST_GENERATION_MODEL_PATH to a local Qwen3-0.6B directory.
Optionally select prepared target environments with
XINFERENCE_TEST_GENERATION_VLLM_PYTHON / XINFERENCE_TEST_GENERATION_SGLANG_PYTHON.
Both environments must contain this Xinference feature and a supported engine.
For a cross-version KV test, install separate Xinference builds in two
environments with identical vLLM and Torch versions. Run a copy of this file
outside the checkout with the source Python, and point
XINFERENCE_TEST_GENERATION_VLLM_PYTHON at the target Python. The first
replacement switches builds, the second must keep the target without an
explicit interpreter. Optionally set XINFERENCE_TEST_GENERATION_REJECTED_PYTHONS
to a path-separated list of interpreters with incompatible vLLM, Torch or
KV protocol versions to check rejection before the successful upgrades.
The general test upgrades API, Supervisor, Worker and model twice. The KV
tests isolate model replacement, including recovery from an invalid handoff.
Set XINFERENCE_TEST_GENERATION_TP=2 and XINFERENCE_TEST_GENERATION_GPU=0,1 for
fixed two-GPU tensor parallelism, or XINFERENCE_TEST_GENERATION_CUDA_GRAPH=1
for SGLang CUDA Graph capture. Leave enough free memory for two serving engines.
To test KV handoff, set XINFERENCE_TEST_KV_HANDOFF=1 and select
test_gpu_kv_handoff. Run test_gpu_xavier_kv_handoff with TP or PP > 1
to exercise Xavier with LMCache. A separate prefix written only before the
first upgrade must survive both replacements and restore from filesystem L2
with the GPU prefix cache and LMCache L1 empty.
Run test_gpu_sglang_kv_handoff for SGLang with and without Xavier HiCache.
Use the [False] case for SGLang MLA and GLM DSA without Xavier. SGLang
0.5.23 rejects PP > 1 for DeepSeek-V4.1 before creating its KV pools.
Run test_gpu_sglang_ipc_block_fp8_projection to verify the native MLA weight split.
For mixed full and sliding attention, point the same
model path at Gemma-3-1B-IT. For dense MLA use DeepSeek-V2-Lite-Chat, and
for aligned Gated DeltaNet use Qwen3.5-0.8B in language-only mode.
For sparse MLA, use DeepSeek-V4.1-Flash or GLM-5.3 (BF16 or FP8) on GPUs
that support the checkpoint's sparse attention and weight kernels. Set
XINFERENCE_TEST_KV_UTILIZATION to the deployment's GPU memory fraction.
The upgrade requires enough idle KV blocks
for two full contexts. XINFERENCE_TEST_GENERATION_PP defaults to 1. Expose
TP x PP distinct CUDA devices to the native launcher, or run
benchmark/kv_reload_tp_pp.py to simulate TP2 x PP2 on two devices.
To test larger caches, set XINFERENCE_TEST_KV_MIB
and XINFERENCE_TEST_KV_UTILIZATION. Set XINFERENCE_TEST_KV_ATTENTION_BACKEND
to FLASHINFER to exercise mixed-batch warmup. The test forces a bad handoff
to check recovery.
Results and service logs are saved under the pytest temporary directory.
Only this test's process descendants are stopped, with PID identity checks.
"""

import asyncio
import contextlib
import inspect
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from string import Template
from textwrap import indent
from types import SimpleNamespace

import httpx
import psutil
import pytest
import xoscar as xo

pytestmark = pytest.mark.skipif(
    not os.getenv("XINFERENCE_TEST_GENERATION_MODEL_PATH"),
    reason="Set XINFERENCE_TEST_GENERATION_MODEL_PATH to a local test model",
)

BOOTSTRAP = """
import sys
role = sys.argv.pop(1)
if role in {"supervisor", "local"}:
    from xinference.deploy.cmdline import supervisor
    from xinference.deploy.cmdline import local
    (local if role == "local" else supervisor)()
else:
    from xinference.deploy.cmdline import worker
    worker()
"""

GPU_TEST_POLICY = Template(
    """
try:
    import os
    from xinference.core import worker

    if os.getenv("XINFERENCE_TEST_KV_HANDOFF") == "1":
        import asyncio
        from xinference.core.model import ModelActor

        # Hold each source just before it partitions its pool. The first
        # switch also starts decoding here, without pausing the stream.
        operation = ModelActor.kv_overlap_operation

        async def synchronize_lend(self, action, payload=None):
            if action == "bench_reset":
                return await self._model._engine.reset_prefix_cache()
            if action == "lend" and self.__dict__.get("_arm_overlap"):
                self._arm_overlap = False
                self._cutover = asyncio.Event()
                await asyncio.wait_for(self._cutover.wait(), 30)
            result = await operation(self, action, payload)
            if action == "lend" and (self._model._kv_generation / "inject-bad-offer").exists():
                result["digest"] = "invalid"
            return result

        ModelActor.kv_overlap_operation = synchronize_lend
        get_status = ModelActor.get_reload_status

        def test_handoff_state(self, probe=False, arm=False, cutover=False, lender=False, execution=False):
            if lender:
                return self.__dict__.get("_serving_generation") or self.ref()
            status = get_status(self)
            if not probe:
                return status
            if arm:
                # Xoscar reapplies an empty PYTHONPATH after the target launcher
                # runs sitecustomize. Export just the probe directory so the next
                # parameter-only reload must inherit it from the serving actor.
                if not os.environ.get("PYTHONPATH"):
                    os.environ["PYTHONPATH"] = os.path.dirname(__file__)
                self._arm_overlap = True
            if execution:
                import xinference
                config = self._model._engine.vllm_config
                return {
                    "xinference": xinference.__version__,
                    "package": xinference.__file__,
                    "eager": config.model_config.enforce_eager,
                    "async": config.scheduler_config.async_scheduling,
                    "graph": config.compilation_config.cudagraph_mode.name,
                }
            if cutover:
                self._cutover.set()
            return {
                "ready_to_lend": "_cutover" in self.__dict__,
                "live": bool(self.__dict__.get("_request_streams")),
            }

        ModelActor.get_reload_status = test_handoff_state

    async def no_reap(*args, **kwargs):
        return []

    worker._kill_gpu_orphans_by_ppid = no_reap
    worker._kill_orphan_gpu_pids = no_reap
    worker.WorkerActor._cleanup_gpu_orphans_on_startup = no_reap
$lmcache_policy
except BaseException:
    # sitecustomize normally suppresses import failures. Never continue into
    # a real Worker when the shared-GPU test's cleanup protection failed.
    import os
    import traceback
    traceback.print_exc()
    os._exit(90)
"""
)


def _lmcache_disk_ready(actor, *, evict_l1=False):
    """Poll inside the transfer actor so the test can observe pending writes."""
    store = actor._snapshot_store
    manager = store._storage.manager
    status = manager.report_status()
    if any(
        s["pending_keys_count"] or s["in_flight_task_count"]
        for s in status["store_controllers"].values()
    ):
        return
    # The directory can outlive evicted files. The actual probe read
    # verifies L2 residency once the writes have drained.
    stats = store.get_stats()
    if stats["resident_pages"] or not stats["pages"]:
        return
    if not evict_l1:
        return stats
    # A finished store can still hold an L1 read lock. Never force-delete
    # locked objects or change the snapshot directory.
    manager.clear()
    l1 = manager.report_status()["l1_managers"]
    if any(s["total_object_count"] for s in l1.values()):
        return
    return stats


def protected_gpu_environment(root, environment, target_python, *, lmcache=False):
    policy = root / "gpu-test-policy"
    policy.mkdir()
    lmcache_policy = ""
    if lmcache:
        # The source and target installations need not include test modules.
        lmcache_policy = (
            "from xinference.model.llm.vllm.xavier.transfer import TransferActor\n"
            + inspect.getsource(_lmcache_disk_ready)
            + "TransferActor.lmcache_disk_ready = _lmcache_disk_ready\n"
        )
    code = GPU_TEST_POLICY.substitute(lmcache_policy=indent(lmcache_policy, "    "))
    (policy / "sitecustomize.py").write_text(code)
    environment = dict(environment)
    environment["PYTHONPATH"] = str(policy) + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    if target_python:
        # Explicit interpreter upgrades intentionally discard PYTHONPATH. A
        # private launcher restores only this test policy, without modifying
        # the selected environment or restoring the source package search path.
        launcher = root / "protected-python"
        launcher.write_text(
            "#!/bin/sh\n"
            f'export PYTHONPATH={shlex.quote(str(policy))}"${{PYTHONPATH:+:$PYTHONPATH}}"\n'
            f'exec {shlex.quote(target_python)} "$@"\n'
        )
        launcher.chmod(0o700)
        target_python = str(launcher)
    return environment, target_python


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("deployment", ["local", "distributed"])
async def test_gpu_upgrade_keeps_streams_and_requests_serving(
    engine, deployment, tmp_path
):
    await _exercise_generation(engine, deployment, tmp_path)


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
    reason="Requires a supported vLLM release and dedicated GPUs",
)
@pytest.mark.parametrize("deployment", ["local", "distributed"])
async def test_gpu_kv_handoff(tmp_path, deployment):
    await _exercise_generation("vllm", deployment, tmp_path, handoff=True)


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
    reason="Requires a CUDA device and LMCache",
)
async def test_gpu_lmcache_shard_reregistration(tmp_path):
    """Exercise the stable TransferActor on one GPU without a parallel engine."""
    import torch

    pytest.importorskip("lmcache")
    from xinference.model.llm.vllm.xavier.transfer import TransferActor

    backend = dict(
        name="lmcache",
        namespace="reload",
        config=dict(
            disk_path=str(tmp_path),
            cpu_bytes=16 << 20,
            disk_bytes=32 << 20,
            read_timeout=10,
        ),
    )
    actor = TransferActor(0, 1, "localhost", "localhost", 0, [], cache_backend=backend)
    data = torch.arange(512, device="cuda", dtype=torch.float16).view(2, 2, 128)
    rows = {f"kv@{rank}": row for rank, row in enumerate(data)}
    layers = {name: ((128,), row.dtype) for name, row in rows.items()}

    def register():
        for rank, (name, spec) in enumerate(layers.items()):
            actor.configure_kv_schema_v1(16, {name: spec}, "auto", rank, 2)
        actor.configure_snapshots_v1(8)

    register()
    try:
        keys = [10, 11]
        for name, row in rows.items():
            actor.stage_layer_blocks_v1("source", name, keys, row)
        assert actor.publish_blocks_v1(keys, list(rows)) == (keys, [])
        deadline = time.monotonic() + 30
        while not _lmcache_disk_ready(actor, evict_l1=True):
            assert time.monotonic() < deadline, "LMCache disk writes did not drain"
            await asyncio.sleep(0.05)
        for _ in range(2):
            register()
        schema = (16, layers, "auto")
        assert await actor.prefetch_and_reserve_blocks_v1("0:target", keys, schema)
        try:
            for name, row in rows.items():
                restored = actor._get_staged_layer_blocks_v1(name, keys)
                assert torch.equal(restored, row.cpu())
            stats = actor.get_cache_backend_stats_v1()
            assert stats["l2_hits"] == len(keys) and stats["l1_hits"] == 0
        finally:
            actor.release_blocks_v1("0:target")
    finally:
        await actor._snapshot_store.close()


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
    reason="Requires a supported vLLM release and dedicated GPUs",
)
@pytest.mark.parametrize("deployment", ["local", "distributed"])
async def test_gpu_xavier_kv_handoff(tmp_path, deployment):
    if all(
        int(os.getenv(f"XINFERENCE_TEST_GENERATION_{axis}", "1")) == 1
        for axis in ("TP", "PP")
    ):
        pytest.skip("Xavier snapshot handoff requires TP or PP > 1")
    pytest.importorskip("lmcache")
    await _exercise_generation(
        "vllm",
        deployment,
        tmp_path,
        handoff=True,
        handoff_options=dict(
            enable_xavier=True,
            xavier_cache_backend="lmcache",
            xavier_transfer_block_num=256,
            xavier_cache_backend_config=dict(
                disk_path=str(tmp_path / "lmcache"), disk_bytes=1024**3
            ),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
    reason="Requires SGLang 0.5.23 and dedicated GPUs",
)
@pytest.mark.parametrize("xavier", [False, True])
async def test_gpu_sglang_kv_handoff(tmp_path, xavier):
    await _exercise_generation(
        "sglang",
        "local",
        tmp_path,
        handoff=True,
        handoff_options={"enable_xavier": xavier},
    )


@pytest.mark.skipif(
    os.getenv("XINFERENCE_TEST_KV_HANDOFF") != "1",
    reason="Requires SGLang 0.5.23 and a dedicated GPU",
)
@pytest.mark.parametrize(
    "architecture", ["GlmMoeDsaForCausalLM", "DeepseekV3ForCausalLM"]
)
def test_gpu_sglang_ipc_block_fp8_projection(monkeypatch, architecture):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("Requires CUDA")
    if pytest.importorskip("sglang").__version__.split("+")[0] != "0.5.23":
        pytest.skip("Requires the SGLang 0.5.23 weight loader")

    # Exercise the native dequantized projection path on every GPU generation.
    monkeypatch.setenv("SGLANG_USE_DEEPGEMM_BMM", "0")
    from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
        DeepseekV2WeightLoaderMixin,
    )

    from xinference.model.llm.sglang import kv_layout

    model = type(architecture, (DeepseekV2WeightLoaderMixin,), {})()
    model.quant_config = SimpleNamespace(weight_block_size=[128, 128])
    weight = torch.ones((512, 512), device="cuda").to(torch.float8_e4m3fn)
    scale = torch.arange(1, 17, device="cuda", dtype=torch.float32).view(4, 4)
    attn = SimpleNamespace(
        kv_b_proj=SimpleNamespace(weight=weight, weight_scale_inv=scale),
        qk_nope_head_dim=128,
        v_head_dim=128,
        w_kc=None,
        w_vc=None,
        w_scale=None,
    )
    model.model = SimpleNamespace(
        start_layer=1, end_layer=2, layers=[None, SimpleNamespace(self_attn=attn)]
    )
    kv_layout._load_weights(lambda _: model, None)
    assert scale.format_ue8m0 is False
    expected = (
        scale.repeat_interleave(128, 0).repeat_interleave(128, 1).view(2, 256, 512)
    )
    torch.testing.assert_close(attn.w_kc.float(), expected[:, :128])
    torch.testing.assert_close(attn.w_vc.float(), expected[:, 128:].transpose(1, 2))
    assert weight.float().eq(1).all()


async def _exercise_generation(
    engine, deployment, tmp_path, handoff=False, *, handoff_options=None
):
    pytest.importorskip(engine)
    pp = int(os.getenv("XINFERENCE_TEST_GENERATION_PP", "1")) if handoff else 1
    root = tmp_path
    model_path = os.environ["XINFERENCE_TEST_GENERATION_MODEL_PATH"]
    checkpoint = (
        json.loads((Path(model_path) / "config.json").read_text()) if handoff else {}
    )
    architectures = checkpoint.get("architectures", [])
    hybrid = "Gemma3ForCausalLM" in architectures
    linear = "Qwen3_5ForConditionalGeneration" in architectures
    mla = "DeepseekV2ForCausalLM" in architectures
    v41 = "DeepseekV41ForCausalLM" in architectures
    glm53 = "GlmMoeDsaForCausalLM" in architectures
    name, size = "qwen3", "0_6"
    model_format, quantization = "pytorch", "none"
    if hybrid:
        name, size = "gemma-3-1b-it", 1
    elif linear:
        name, size = "qwen3.5", "0_8"
    elif mla:
        name, size = "deepseek-v2-chat", 16
    elif v41:
        name, size = "DeepSeek-V4.1-Flash", 552
        model_format, quantization = "fp8", "fp8"
    elif glm53:
        name, size = "glm-5.3", 753
        if checkpoint.get("quantization_config"):
            model_format, quantization = "fp8", "FP8"
    (root / "bootstrap.py").write_text(BOOTSTRAP)
    target_python = os.getenv(f"XINFERENCE_TEST_GENERATION_{engine.upper()}_PYTHON")
    graph = (
        engine == "sglang" and os.getenv("XINFERENCE_TEST_GENERATION_CUDA_GRAPH") == "1"
    )
    tp = int(os.getenv("XINFERENCE_TEST_GENERATION_TP", "1"))
    folder = root / (deployment + "-" + engine + "-" + time.strftime("%Y%m%d-%H%M%S"))
    folder.mkdir()
    (root / (engine + "-latest")).write_text(str(folder))
    env = dict(
        os.environ,
        XINFERENCE_HOME=str(folder / "home"),
        XINFERENCE_TEST_KV_HANDOFF="1" if handoff else "0",
        XINFERENCE_ENABLE_VIRTUAL_ENV="0",
        XINFERENCE_DISABLE_METRICS="1",
        XINFERENCE_TOKEN_ROUTER_ENABLED="0",
        XINFERENCE_AUTH_ADVANCED="false",
        CUDA_VISIBLE_DEVICES=os.getenv("XINFERENCE_TEST_GENERATION_GPU", "0"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        SGLANG_PLUGINS="__seamless_test__",
        MAX_JOBS="4",
        TMPDIR="/tmp",
        PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"],
    )
    if handoff:
        # The capture check needs vLLM's built-in text format and worker PIDs.
        env.pop("VLLM_LOGGING_CONFIG_PATH", None)
        env.update(
            VLLM_CONFIGURE_LOGGING="1",
            VLLM_LOGGING_LEVEL="INFO",
            VLLM_LOGGING_STREAM="ext://sys.stdout",
            VLLM_LOGGING_COLOR="0",
            VLLM_LOGGING_PREFIX="",
        )
    env, target_python = protected_gpu_environment(
        root,
        env,
        target_python,
        lmcache=(handoff_options or {}).get("xavier_cache_backend") == "lmcache",
    )
    api_port, sup_port, worker_port = port(), port(), port()
    endpoint = f"http://127.0.0.1:{api_port}"
    processes, logs, owned = [], [], {}
    report = {
        "hybrid": hybrid,
        "linear": linear,
        "mla": mla,
        "sparse": v41 or glm53,
        "model_name": name,
        "engine": engine,
        "deployment": deployment,
        "cuda_graph": graph,
        "tp": tp,
        "pp": pp,
        "endpoint": endpoint,
        "folder": str(folder),
    }
    probe = (
        "import json, sys, xinference; from importlib.metadata import version; "
        "print(json.dumps(dict(python=sys.executable, package=xinference.__file__, "
        f"xinference=xinference.__version__, engine=version({engine!r}))))"
    )
    report["installations"] = {
        name: json.loads(
            subprocess.check_output(
                [python, "-c", probe],
                # Probe the installed target independently of the Worker's cwd.
                cwd=folder if name == "target" and target_python else None,
                env={
                    key: value
                    for key, value in os.environ.items()
                    if name == "source"
                    or target_python is None
                    or key not in {"PYTHONPATH", "PYTHONHOME"}
                },
                text=True,
            )
        )
        for name, python in (
            ("source", sys.executable),
            ("target", target_python or sys.executable),
        )
    }
    uid = "seamless-" + engine

    def remember():
        for child in processes:
            with contextlib.suppress(psutil.NoSuchProcess):
                parent = psutil.Process(child.pid)
                for proc in [parent, *parent.children(recursive=True)]:
                    if proc.uids().real == os.getuid():
                        owned[proc.pid] = proc.create_time()

    def start(name, args):
        output = (folder / (name + ".log")).open("w")
        logs.append(output)
        command = [sys.executable, str(root / "bootstrap.py"), name, *args]
        if name == "worker":
            command = [sys.executable, "-m", "xinference.deploy.worker_host", *command]
        proc = subprocess.Popen(
            command,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(proc)
        print("START", name, proc.pid, flush=True)

    async def until(fn, timeout=600):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = await fn()
            if result:
                return result
            await asyncio.to_thread(remember)
            for proc in processes:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Owned test process exited: {proc.pid}: {proc.returncode}"
                    )
            await asyncio.sleep(0.25)
        raise TimeoutError("Acceptance condition timed out")

    def body(tokens=8, stream=False):
        return dict(
            model=uid,
            prompt="Count the integers in order from 1:",
            temperature=0,
            max_tokens=tokens,
            ignore_eos=True,
            stop=[],
            stop_token_ids=[],
            stream=stream,
        )

    stop = asyncio.Event()
    errors, normal, chunks = [], [], []
    tasks = []
    try:
        start(
            "local" if deployment == "local" else "supervisor",
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(api_port),
            ]
            + (
                ["--supervisor-port", str(sup_port)]
                if deployment == "distributed"
                else []
            ),
        )
        async with httpx.AsyncClient(
            timeout=600, limits=httpx.Limits(max_connections=20)
        ) as http:

            async def ready():
                try:
                    return (await http.get(endpoint + "/v1/models")).status_code == 200
                except httpx.HTTPError:
                    return False

            await until(ready)
            if deployment == "distributed":
                start(
                    "worker",
                    [
                        "--host",
                        "127.0.0.1",
                        "--endpoint",
                        endpoint,
                        "--worker-port",
                        str(worker_port),
                    ],
                )

            async def registered():
                response = await http.get(endpoint + "/v1/workers")
                response.raise_for_status()
                return bool(response.json())

            await until(registered)
            address = (await http.get(endpoint + "/v1/address")).json()
            options = dict(
                gpu_memory_utilization=0.3,
                # At TP=1 Qwen3-0.6B uses 112 KiB per token. Leave room
                # for both context windows, the long stream and watermark.
                kv_cache_memory_bytes=12 * 1024**3,
                max_model_len=32768,
                max_num_batched_tokens=2048,
                max_num_seqs=4,
                enforce_eager=not graph,
                tensor_parallel_size=tp,
            )
            if engine == "sglang":
                options = dict(
                    mem_fraction_static=0.3,
                    max_total_tokens=32768 if graph or target_python else 16384,
                    context_length=32768 if graph or target_python else 8192,
                    max_running_requests=4,
                    disable_cuda_graph=not graph,
                    tp_size=tp,
                    attention_backend="triton",
                )
            if engine == "sglang" and graph and not handoff:
                options.update(
                    cuda_graph_max_bs_decode=4,
                    cuda_graph_bs_decode=[1, 2, 4],
                    cuda_graph_backend_prefill="disabled",
                )
            if (
                engine == "sglang"
                and not handoff
                and report["installations"]["source"]["engine"] == "0.5.23"
            ):
                # A shared pool must fit both contexts plus the incumbent stream.
                options["max_total_tokens"] = 3 * options["context_length"] + 1024
                if graph or target_python:
                    options["mem_fraction_static"] = 0.65
            if handoff and engine == "sglang":
                options.update(
                    pp_size=pp,
                    page_size=64 if handoff_options["enable_xavier"] else 1,
                    max_total_tokens=16384,
                    context_length=4096,
                    enable_cache_report=True,
                    mem_fraction_static=float(
                        os.getenv("XINFERENCE_TEST_KV_UTILIZATION", "0.55")
                    ),
                    **handoff_options,
                )
                if report["sparse"]:
                    # SRT selects the indexer and compressed page sizes together
                    # with the attention backend for the checkpoint and GPU.
                    options.pop("page_size")
                    options.pop("attention_backend")
                if options["enable_xavier"]:
                    options.update(hicache_ratio=0.5)
            elif handoff:
                options.pop("enforce_eager")
                options.pop("kv_cache_memory_bytes")
                if mib := os.getenv("XINFERENCE_TEST_KV_MIB"):
                    options["kv_cache_memory_bytes"] = int(mib) * 1024**2
                if backend := os.getenv("XINFERENCE_TEST_KV_ATTENTION_BACKEND"):
                    options["attention_backend"] = backend
                options.update(
                    request_limits=2,
                    pipeline_parallel_size=pp,
                    disable_custom_all_reduce=True,
                    gpu_memory_utilization=float(
                        os.getenv("XINFERENCE_TEST_KV_UTILIZATION", "0.3")
                    ),
                    max_model_len=8192 if report["sparse"] else 4096,
                    max_num_batched_tokens=1024,
                )
                if linear:
                    options["language_model_only"] = True
                options.update(handoff_options or {})
                report["xavier"] = options.get("enable_xavier", False)
            launch = await http.post(
                endpoint + "/v1/models",
                json=dict(
                    model_uid=uid,
                    model_name=name,
                    model_size_in_billions=size,
                    model_format=model_format,
                    quantization=quantization,
                    model_engine="vLLM" if engine == "vllm" else "SGLang",
                    model_path=model_path,
                    n_gpu=tp * pp,
                    enable_virtual_env=False,
                    **({} if handoff else {"enable_weight_cache": True}),
                    dtype=(
                        "bfloat16"
                        if hybrid or linear or mla or report["sparse"]
                        else "float16"
                    ),
                    enable_thinking=False,
                    **options,
                ),
            )
            print("LAUNCH", launch.status_code, launch.text[-1500:], flush=True)
            launch.raise_for_status()

            started = asyncio.Event()

            async def stream():
                done = finished = False
                long_context = engine == "vllm" or graph or target_python
                payload = body(
                    3072 if handoff else (30000 if long_context else 4096), True
                )
                if handoff:
                    # Keep the warm prefix in active use across cutover.
                    payload.update(
                        prompt=_handoff_prompt(report),
                        cache_salt="tenant-a",
                        request_id="incumbent",
                    )
                async with http.stream(
                    "POST", endpoint + "/v1/completions", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line == "data: [DONE]":
                            done = True
                        elif line.startswith("data: "):
                            item = json.loads(line[6:])
                            if "error" in item:
                                raise RuntimeError(item)
                            finished |= any(
                                choice.get("finish_reason") is not None
                                for choice in item.get("choices", [])
                            )
                            chunks.append(time.time())
                            started.set()
                # The completions route terminates with finish_reason;
                # unlike chat completions, it does not require a [DONE] event.
                assert (
                    finished
                ), "The original stream ended without a terminal finish_reason"
                report["stream_completed"] = True
                report["stream_finished_at"] = time.time()
                report["stream_done_marker"] = done

            if handoff and engine == "sglang":
                from xinference.core.supervisor import SupervisorActor

                supervisor = await xo.actor_ref(
                    address=address, uid=SupervisorActor.default_uid()
                )
                model = await supervisor.get_model(uid)
                before = await model.export_model_generation({})
                root = Path(before["cache"]["directory"]) / "sglang-kv"
                handles = [(root / f"{i}.ipc").read_bytes() for i in range(tp * pp)]
                payload = dict(body(), prompt="Test a reusable prefix. " * 128)

                async def generate(suffix="", salt="tenant-1"):
                    response = await http.post(
                        endpoint + "/v1/completions",
                        json=dict(
                            payload, prompt=payload["prompt"] + suffix, cache_salt=salt
                        ),
                    )
                    response.raise_for_status()
                    return response.json()

                first = expected = await generate()
                branch = "A different suffix. " * 48
                other = await generate(branch)
                if mla or report["sparse"]:
                    # MLA can use different attention kernels for long prefill
                    # and a one-token extension. Compare each path to itself.
                    expected = await generate()
                    other = await generate(branch)
                    assert (
                        expected["usage"]["prompt_tokens_details"]["cached_tokens"]
                        >= 512
                    )
                    assert (
                        other["usage"]["prompt_tokens_details"]["cached_tokens"] >= 768
                    )
                url = endpoint + f"/v1/models/{uid}/reload"

                async def finish():
                    status = (await http.get(url)).json()
                    return status if status["status"] in ("ready", "error") else None

                invalid = await http.post(
                    url, json={"python_executable": "/does/not/exist"}
                )
                invalid.raise_for_status()
                rejected = await until(finish)
                assert rejected["status"] == "error", rejected
                assert (await model.export_model_generation({}))["kv_source"] == before[
                    "kv_source"
                ]
                assert (await generate())["usage"]["prompt_tokens_details"][
                    "cached_tokens"
                ] >= 512

                if v41:
                    # This setting changes the V4.1 pool geometry. Check
                    # preflight separately from the bad-offer rollback below.
                    invalid = await http.post(
                        url, json={"model_config": {"max_running_requests": 8}}
                    )
                    assert invalid.status_code == 400, invalid.text
                    assert "Unsupported reload parameters" in invalid.text
                    forward = {"schedule_conservativeness": 0.8}
                    reverse = {"schedule_conservativeness": 1.0}
                else:
                    forward = {"max_running_requests": 8}
                    reverse = {"max_running_requests": 4}
                marker = root / before["kv_source"] / "inject-bad-offer"
                marker.touch()
                upgrade = {"model_config": forward}
                if target_python:
                    upgrade["python_executable"] = target_python
                for failed in (True, False):
                    if not failed:
                        marker.unlink()
                        await model.get_reload_status(probe=True, arm=True)
                    response = await http.post(url, json=upgrade)
                    response.raise_for_status()
                    if not failed:

                        async def waiting():
                            status = await finish()
                            if status is not None:
                                raise AssertionError(
                                    f"Reload finished before lending: {status}"
                                )
                            return (await model.get_reload_status(probe=True))[
                                "ready_to_lend"
                            ]

                        await until(waiting)
                        tasks.append(asyncio.create_task(stream()))
                        await asyncio.wait_for(started.wait(), 25)
                        await model.get_reload_status(probe=True, cutover=True)
                    result = await until(finish)
                    if failed:
                        assert (
                            result["status"] == "error"
                            and "manifest mismatch" in result["error"]
                        ), result
                    else:
                        assert result["status"] == "ready", result
                        assert result["weights_reused"]
                        assert result["kv_cache_ranks"] == tp * pp
                        assert result["kv_cache_reused_blocks"] > 0
                        assert not tasks[0].done()
                    current = await generate()
                    assert (
                        current["choices"][0]["text"] == expected["choices"][0]["text"]
                    )
                    report["cached_tokens"] = current["usage"]["prompt_tokens_details"][
                        "cached_tokens"
                    ]
                    assert report["cached_tokens"] >= 512
                    fork = await generate(branch)
                    assert fork["choices"][0]["text"] == other["choices"][0]["text"]
                    assert (
                        fork["usage"]["prompt_tokens_details"]["cached_tokens"] >= 768
                    )
                    assert handles == [
                        (root / f"{i}.ipc").read_bytes() for i in range(tp * pp)
                    ]
                await asyncio.gather(*tasks)
                await asyncio.wait_for(
                    model.wait_for_generation_retirement(model.address, model.uid), 90
                )
                assert not (root / before["kv_source"]).exists()
                # A second cutover reuses the original slot with a fresh
                # generation. Exercise the reverse page offset after drain.
                serving = await model.export_model_generation({})
                assert serving["model_python_executable"] == target_python
                assert (
                    serving["python_executable"]
                    == report["installations"]["target"]["python"]
                )
                response = await http.post(url, json={"model_config": reverse})
                response.raise_for_status()
                result = await until(finish)
                assert result["status"] == "ready", result
                assert result["kv_cache_ranks"] == tp * pp
                assert result["kv_cache_reused_blocks"] > 0
                await asyncio.wait_for(
                    model.wait_for_generation_retirement(model.address, model.uid), 90
                )
                assert not (root / serving["kv_source"]).exists()
                assert handles == [
                    (root / f"{i}.ipc").read_bytes() for i in range(tp * pp)
                ]
                replay = await generate(branch)
                assert replay["choices"][0]["text"] == other["choices"][0]["text"]
                assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] >= 768
                cold = await generate(salt="tenant-2")
                assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                assert cold["choices"][0]["text"] == first["choices"][0]["text"]
                latest = await model.export_model_generation({})
                assert latest["kv_source"] != before["kv_source"]
                assert latest["python_executable"] == serving["python_executable"]
                (await http.delete(endpoint + f"/v1/models/{uid}")).raise_for_status()
                report["passed"] = True
                return
            if handoff:
                report["requested_kv_bytes"] = options.get("kv_cache_memory_bytes")

                async def start_stream():
                    # Each stream must have produced its own first chunk
                    # before a benchmark iteration can release the lender.
                    started.clear()
                    tasks.append(asyncio.create_task(stream()))
                    await asyncio.wait_for(started.wait(), 60)

                await _verify_handoff(
                    http,
                    endpoint,
                    uid,
                    tp * pp,
                    until,
                    report,
                    address,
                    target_python,
                    start_stream,
                )
                await asyncio.gather(*tasks)
                report["stream_chunks"] = len(chunks)
                (await http.delete(endpoint + f"/v1/models/{uid}")).raise_for_status()
                report["passed"] = True
                return
            warm = await http.post(endpoint + "/v1/completions", json=body())
            warm.raise_for_status()
            from xinference.core.supervisor import SupervisorActor

            supervisor = await xo.actor_ref(
                address=address, uid=SupervisorActor.default_uid()
            )
            model = await supervisor.get_model(uid)
            model_pid = await model.get_pid()
            report["before"] = await model.export_model_generation({})
            assert report["before"]["model_uid"] == f"{uid}-rep0"
            assert report["before"]["model_python_executable"] is None
            print("WARM", report["before"]["cache"]["pid"], flush=True)

            async def traffic():
                while not stop.is_set():
                    try:
                        response = await http.post(
                            endpoint + "/v1/completions", json=body()
                        )
                        response.raise_for_status()
                        normal.append(time.time())
                    except Exception as exc:
                        errors.append(str(exc))
                    await asyncio.sleep(0.1)

            tasks = [asyncio.create_task(stream()), asyncio.create_task(traffic())]
            await asyncio.wait_for(started.wait(), 60)

            async def replace(component, round_number, executable, failed=False):
                path = f"/v1/{component}/relaunch"
                if component == "worker":
                    workers = (await http.get(endpoint + "/v1/workers")).json()
                    path = f"/v1/workers/{workers[0]['work-ip']}/relaunch"
                response = await http.post(
                    endpoint + path,
                    json={
                        "request_id": f"{component}-{round_number}",
                        "python_executable": executable,
                    },
                )
                response.raise_for_status()
                operation = response.json()

                async def settled():
                    response = await http.get(
                        endpoint
                        + f"/v1/{component}-relaunches/"
                        + operation["operation_id"]
                    )
                    response.raise_for_status()
                    value = response.json()
                    if failed:
                        assert value["status"] != "succeeded", value
                        return value if value["status"] == "failed" else None
                    if value["status"] == "failed":
                        raise RuntimeError(value)
                    # An API stream still belongs to the original API.
                    return (
                        value
                        if value["status"]
                        in (
                            {"draining", "succeeded"}
                            if component == "api" and round_number == 1
                            else {"succeeded"}
                        )
                        else None
                    )

                value = await until(settled)
                if not failed:
                    expected = report["installations"]["target"]["xinference"]
                    if component in {"api", "supervisor"}:
                        assert value["target_version"] == expected, value
                    else:
                        from xinference.core.worker import WorkerActor

                        worker = await xo.actor_ref(
                            address=value["target_worker"],
                            uid=WorkerActor.default_uid(),
                        )
                        assert (await worker.get_node_metadata())[
                            "software_version"
                        ] == expected
                report.setdefault("component_upgrades", []).append(
                    {"component": component, **value}
                )
                return value

            for component in ("api", "supervisor", "worker"):
                await replace(component, "invalid", "/does/not/exist", failed=True)
            first_api = await replace("api", 1, target_python)
            for component in ("supervisor", "worker"):
                await replace(component, 1, target_python)
            assert not tasks[
                0
            ].done(), "Long stream finished before component migration"
            assert await supervisor.is_local_deployment() is (deployment == "local")
            assert await model.get_pid() == model_pid
            assert (await model.export_model_generation({}))["cache"] == report[
                "before"
            ]["cache"]
            capacity_field = (
                "gpu_memory_utilization" if engine == "vllm" else "mem_fraction_static"
            )
            denied = await http.post(
                endpoint + f"/v1/models/{uid}/reload",
                json={"model_config": {capacity_field: 0.99}},
            )
            if engine == "vllm":
                assert (
                    denied.status_code == 400
                    and "Unsupported reload parameters" in denied.text
                )
                report["capacity_denied"] = denied.json()
            elif "kv_source" in report["before"]:
                assert denied.status_code == 400 and "Unsupported" in denied.text
                report["capacity_denied"] = denied.json()
            else:
                denied.raise_for_status()

                async def capacity_denied():
                    state = (
                        await http.get(endpoint + f"/v1/models/{uid}/reload")
                    ).json()
                    return state if state["status"] == "error" else None

                report["capacity_denied"] = await until(capacity_denied)
                assert "Insufficient GPU memory" in report["capacity_denied"]["error"]
            (
                await http.post(endpoint + "/v1/completions", json=body())
            ).raise_for_status()
            print("CAPACITY_DENIED", report["capacity_denied"], flush=True)
            field = "max_num_seqs" if engine == "vllm" else "max_running_requests"
            response = await http.post(
                endpoint + f"/v1/models/{uid}/reload",
                json={
                    "model_config": {field: 8},
                    **({"python_executable": target_python} if target_python else {}),
                },
            )
            print("RELOAD", response.status_code, response.text, flush=True)
            response.raise_for_status()
            report["operation"] = response.json()

            async def finished():
                response = await http.get(endpoint + f"/v1/models/{uid}/reload")
                response.raise_for_status()
                state = response.json()
                if state["status"] == "error":
                    raise RuntimeError(state)
                return state if state["status"] == "ready" else None

            report["result"] = await until(finished)
            report["cutover_at"] = time.time()
            print("CUTOVER", report["result"], flush=True)

            async def new_generation_stream():
                terminal = False
                async with http.stream(
                    "POST", endpoint + "/v1/completions", json=body(64, True)
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            item = json.loads(line[6:])
                            assert "error" not in item, item
                            terminal |= any(
                                choice.get("finish_reason") is not None
                                for choice in item.get("choices", [])
                            )
                assert terminal, "Post-cutover stream did not finish"

            # Release a real new-generation stream through the public REST
            # route while the original generation still owns its long stream.
            await new_generation_stream()
            report["post_cutover_stream_completed"] = True
            report["after"] = await model.export_model_generation({})
            assert report["after"]["model_uid"] == report["before"]["model_uid"]
            assert report["after"]["model_python_executable"] == target_python
            expected_reuse = all(
                report["after"][key] == report["before"][key]
                for key in ("engine_version", "torch_version")
            )
            assert (
                report["after"]["cache"]["pid"] == report["before"]["cache"]["pid"]
            ) is expected_reuse
            if target_python:
                assert (
                    report["after"]["python_executable"]
                    == report["installations"]["target"]["python"]
                )
                print(
                    "VERSIONS",
                    report["before"]["engine_version"],
                    report["after"]["engine_version"],
                    flush=True,
                )
            assert report["after"]["config"][field] == 8
            # Transfer both the serving generation and the old generation whose
            # admitted long stream is still running.
            await replace("worker", 2, target_python)
            assert not tasks[0].done(), "Long stream finished before generation handoff"
            assert processes[-1].poll() is None
            await asyncio.wait_for(tasks[0], 600)

            async def api_drained():
                value = (
                    await http.get(
                        endpoint + "/v1/api-relaunches/" + first_api["operation_id"]
                    )
                ).json()
                return value if value["status"] == "succeeded" else None

            report["first_api_drained"] = await until(api_drained)
            await asyncio.sleep(2)
            for component in ("supervisor", "api"):
                await replace(component, 2, target_python)
            # A later parameter-only replacement must keep the committed
            # interpreter and cache, even after the original engine has retired
            # and the Worker has been replaced.
            again = await http.post(
                endpoint + f"/v1/models/{uid}/reload", json={"model_config": {field: 4}}
            )
            again.raise_for_status()
            report["second_reconfiguration"] = await until(finished)
            await new_generation_stream()
            report["second_generation_stream_completed"] = True
            latest = await model.export_model_generation({})
            assert latest["python_executable"] == report["after"]["python_executable"]
            assert latest["cache"]["pid"] == report["after"]["cache"]["pid"]
            stop.set()
            await tasks[1]
            report.update(
                errors=errors,
                ordinary_requests=len(normal),
                stream_chunks=len(chunks),
                ordinary_after_cutover=sum(at > report["cutover_at"] for at in normal),
                chunks_after_cutover=sum(at > report["cutover_at"] for at in chunks),
            )
            assert not errors, errors
            assert report["ordinary_after_cutover"] > 0
            assert report["chunks_after_cutover"] > 0
            invalid = await http.post(
                endpoint + f"/v1/models/{uid}/reload",
                json={"python_executable": "/does/not/exist"},
            )
            invalid.raise_for_status()

            async def failed():
                state = (await http.get(endpoint + f"/v1/models/{uid}/reload")).json()
                return state if state["status"] == "error" else None

            report["invalid_environment"] = await until(failed)
            (
                await http.post(endpoint + "/v1/completions", json=body())
            ).raise_for_status()
            (await http.delete(endpoint + f"/v1/models/{uid}")).raise_for_status()
            report["passed"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        stop.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        remember()
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and any(
            proc.poll() is None for proc in processes
        ):
            await asyncio.sleep(0.1)
        survivors = []
        for pid, created in owned.items():
            with contextlib.suppress(psutil.NoSuchProcess):
                proc = psutil.Process(pid)
                if (
                    proc.uids().real == os.getuid()
                    and proc.create_time() == created
                    and proc.status() != psutil.STATUS_ZOMBIE
                ):
                    survivors.append(pid)
                    proc.kill()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if process.pid not in survivors:
                    survivors.append(process.pid)
        report["cleanup_survivors"] = survivors
        for log in logs:
            log.close()
        (folder / "result.json").write_text(json.dumps(report, indent=2, default=str))
        print(
            "RESULT",
            json.dumps(
                {k: v for k, v in report.items() if k not in {"before", "after"}}
            ),
            flush=True,
        )
        if report.get("passed"):
            assert not survivors, "Service shutdown left owned processes running"


def _handoff_prompt(report):
    if report["sparse"]:
        # Go beyond GLM's 2048-entry top-k and V4.1's sliding window.
        return "The capital of France is Paris. " * 512
    # Exercise null entries beyond Gemma's 512-token sliding window.
    return "The capital of France is Paris. " * (
        100 if report["hybrid"] or report["linear"] else 40
    )


async def _verify_handoff(
    http, endpoint, uid, ranks, until, report, address, target_python, start_stream
):
    from xinference.core.model_generation import probe_environment
    from xinference.core.supervisor import SupervisorActor
    from xinference.core.utils import build_subpool_envs_for_python

    supervisor = await xo.actor_ref(address=address, uid=SupervisorActor.default_uid())
    model = await supervisor.get_model(uid)
    before = await model.export_model_generation({})
    root = Path(before["cache"]["directory"]) / "kv"

    def read_handles():
        return {int(p.stem): p.read_bytes() for p in root.glob("*.ipc")}

    handles = read_handles()
    plan = root / before["kv_source"] / "ready.json"
    geometry = report["geometry"] = json.loads(plan.read_text())["geometry"]
    # vLLM 0.34 uses spec names, later engines expose the group kind.
    legacy_kinds = {
        "FullAttentionSpec": "full_attention",
        "MambaSpec": "mamba",
        "MLAAttentionSpec": "mla_attention",
        "SlidingWindowMLASpec": "sliding_window_mla",
        "CircularBufferSpec": "circular_buffer",
    }
    kinds = [legacy_kinds.get(k, k) for k in geometry.get("group_types", ())]
    if report["linear"]:
        assert set(kinds) == {"full_attention", "mamba"}
    if report["mla"]:
        assert kinds == ["mla_attention"]
    if report["sparse"]:
        assert "mla_attention" in kinds
        if report["model_name"] == "DeepSeek-V4.1-Flash":
            assert "sliding_window_mla" in kinds
            rings = [i for i, kind in enumerate(kinds) if kind == "circular_buffer"]
            assert rings and set(rings) <= set(geometry["private_groups"])
    if report["hybrid"]:
        groups = geometry["groups"]
        assert {window for _, window in groups} == {None, 512}
        report["groups"] = groups
    assert len(handles) == ranks
    sizes = [int.from_bytes(handles[rank][:8], "little") for rank in range(ranks)]
    assert min(sizes) > 0
    if report["requested_kv_bytes"] is not None:
        assert before["config"]["kv_cache_memory_bytes"] == report["requested_kv_bytes"]
        assert max(sizes) <= report["requested_kv_bytes"]
    else:
        assert "kv_cache_memory_bytes" not in before["config"]
    for rank, size in enumerate(sizes):
        plan = root / before["kv_source"] / f"{rank}.ready"
        assert size == json.loads(plan.read_text())["bytes"]
    report["kv_bytes_per_rank"] = sizes
    reload_url = endpoint + f"/v1/models/{uid}/reload"

    async def check_execution(snapshot, installation):
        active = await model.get_reload_status(lender=True)
        mode = await active.get_reload_status(probe=True, execution=True)
        report.setdefault("execution", []).append(mode)
        # sys.executable alone cannot detect an inherited source checkout.
        expected = report["installations"][installation]
        assert mode["xinference"] == expected["xinference"], mode
        assert mode["package"] == expected["package"], mode
        assert not mode["eager"] and mode["async"], mode

        # Profiling can capture temporary graphs before vLLM sizes the KV
        # pool. Only count subsequent captures by the serving generation.
        path = root / snapshot["kv_source"]
        pids = {p.stem for p in path.glob("*.startup")}
        assert len(pids) == ranks
        log = "local.log" if report["deployment"] == "local" else "worker.log"
        output = (Path(report["folder"]) / log).read_text(errors="replace")
        _, marker, serving = output.rpartition("GPU KV cache size:")
        assert marker
        captured = set(re.findall(r"pid=(\d+)\).*Graph capturing finished", serving))
        assert pids <= captured, (pids, captured)
        report.setdefault("graph_capture_pids", []).append(sorted(pids))
        report["cuda_graph"] = True

    await check_execution(before, "source")

    async def request(salt):
        result = await http.post(
            endpoint + "/v1/completions",
            json=dict(
                model=uid,
                prompt=_handoff_prompt(report),
                temperature=0,
                max_tokens=4,
                cache_salt=salt,
            ),
        )
        result.raise_for_status()
        item = result.json()
        print("COMPLETION", item, flush=True)
        return (
            item["choices"][0]["text"],
            item["usage"]["prompt_tokens_details"]["cached_tokens"],
        )

    async def finished():
        result = (await http.get(reload_url)).json()
        if result["status"] == "error":
            raise RuntimeError(result)
        return result if result["status"] == "ready" else None

    async def check_preflight(payload):
        # The committed configuration remains live until publication.
        config = await http.get(reload_url + "/config", timeout=3)
        config.raise_for_status()
        assert config.json()["kv_cache_handoff"] is True
        assert (
            config.json()["model_config"]["max_num_seqs"]
            == before["config"]["max_num_seqs"]
        )
        duplicate = await http.post(reload_url, json=payload, timeout=3)
        assert duplicate.status_code == 409, duplicate.text
        assert await asyncio.wait_for(
            model.get_assistant_runtime_context_length(), 3
        ) == (8192 if report["sparse"] else 4096)

    cold, warm = await request("tenant-a"), await request("tenant-a")
    assert cold[0] == warm[0] and cold[1] == 0 and warm[1] > 0
    if report["hybrid"]:
        assert warm[1] > 512
    if report["sparse"]:
        assert warm[1] > 2048
    report.update(cold=cold, warm=warm, upgrades=[])

    async def check_xavier(snapshot):
        if not report["xavier"]:
            return
        from xinference.model.llm.vllm.xavier.transfer import TransferActor

        config = snapshot["xavier_config"]
        assert config["cache_backend"]["name"] == "lmcache"
        assert config["transfer_block_num"] == 256
        assert geometry["xavier"][1:] == [
            config["rank_address"],
            config["rank"],
            "lmcache",
        ]
        transfer = await xo.actor_ref(
            address=config["rank_address"],
            uid=f"{TransferActor.default_uid()}-{config['rank']}",
        )
        history = report.setdefault("lmcache", [])
        previous = history[-1]["stored_pages"] if history else 0

        async def stored():
            stats = await transfer.get_cache_backend_stats_v1()
            if stats.get("stored_pages", 0) > previous:
                return stats

        stats = await until(stored)
        if not history:
            # Only this generation ever writes the probe. The incumbent
            # stream and cutover requests keep refreshing tenant-a.
            previous = stats["stored_pages"]
            assert await request("tenant-disk") == cold
            await until(stored)
            stats = await until(transfer.lmcache_disk_ready, timeout=30)
            assert stats["l2_backend"] == "filesystem"
        history.append(stats)
        if len(history) == 3:
            # Force a connector read only after both upgrades and old-engine
            # shutdown. A local GPU hit would hide a lost Xavier registration.
            active = await model.get_reload_status(lender=True)
            assert await active.kv_overlap_operation("bench_reset")
            restored = await request("tenant-a")
            assert restored[0] == cold[0] and restored[1] > 0
            stats = await transfer.get_cache_backend_stats_v1()
            assert stats["l1_hits"] + stats["l2_hits"] > (
                history[-1]["l1_hits"] + history[-1]["l2_hits"]
            )
            report.update(lmcache_restore=restored, lmcache_after_read=stats)

            assert await active.kv_overlap_operation("bench_reset")
            baseline = await until(
                lambda: transfer.lmcache_disk_ready(evict_l1=True), timeout=30
            )
            restored = await request("tenant-disk")
            stats = await transfer.get_cache_backend_stats_v1()
            report.update(
                lmcache_before_disk_read=baseline,
                lmcache_disk_restore=restored,
                lmcache_after_disk_read=stats,
            )
            assert restored[0] == cold[0] and restored[1] >= warm[1]
            assert stats["l1_hits"] == baseline["l1_hits"]
            assert stats["l2_hits"] > baseline["l2_hits"]
            assert stats["timeouts"] == baseline["timeouts"]

    await check_xavier(before)

    async def reject_upgrade(payload):
        response = await http.post(reload_url, json=payload)
        response.raise_for_status()
        assert response.status_code == 202

        async def failed():
            state = (await http.get(reload_url)).json()
            assert state["status"] != "ready", state
            return state if state["status"] == "error" else None

        state = await until(failed)
        assert state["restored"], state
        assert {p.name for p in root.iterdir() if p.is_dir()} == {before["kv_source"]}
        current = await model.export_model_generation({})
        assert current["generation_uid"] == before["generation_uid"]
        assert current["cache"]["pid"] == before["cache"]["pid"]
        assert read_handles() == handles
        assert await request("tenant-a") == warm
        return state

    rejected = os.getenv("XINFERENCE_TEST_GENERATION_REJECTED_PYTHONS", "")
    for executable in filter(None, rejected.split(os.pathsep)):
        versions = await probe_environment(
            executable,
            "vllm",
            build_subpool_envs_for_python(dict(os.environ), executable),
        )
        state = await reject_upgrade({"python_executable": executable})
        assert (
            "matching vLLM, Torch and Xinference KV protocol" in state["error"]
        ), state
        report.setdefault("rejected_upgrades", []).append(
            {"versions": versions, "state": state}
        )

    async def reject_bad_handoff():
        flag = root / before["kv_source"] / "inject-bad-offer"
        flag.touch()
        payload = {"model_config": {"max_num_seqs": 5}}
        if target_python:
            payload["python_executable"] = target_python
        report["failed_upgrade"] = await reject_upgrade(payload)
        flag.unlink(missing_ok=True)
        assert any(
            "Invalid live KV offer" in log.read_text(errors="replace")
            for log in Path(report["folder"]).glob("*.log")
        )

    # Corrupt a live offer before two successful cutovers to prove that rollback
    # releases the reservation while keeping the original engine hot.
    await reject_bad_handoff()
    for limit in (6, 4):
        lender = await model.get_reload_status(lender=True)
        await lender.get_reload_status(probe=True, arm=True)
        payload = {"model_config": {"max_num_seqs": limit}}
        if limit == 6 and target_python:
            payload["python_executable"] = target_python
        response = await http.post(reload_url, json=payload)
        print("RELOAD", response.text, flush=True)
        response.raise_for_status()
        assert response.status_code == 202

        async def timed_request():
            start = time.monotonic()
            output = await request("tenant-a")
            report.setdefault("wait_seconds", []).append(time.monotonic() - start)
            return output

        await check_preflight(payload)
        assert await asyncio.wait_for(timed_request(), 8) == warm
        assert (await model.export_model_generation({}))["generation_uid"] == before[
            "generation_uid"
        ]

        async def serving():
            # Probe throughout preparation, not only just after HTTP 202.
            assert not await finished(), "Published before the lender was released"
            probe = await lender.get_reload_status(probe=True)
            if probe["ready_to_lend"]:
                if limit == 6:
                    await start_stream()
                await lender.get_reload_status(probe=True, cutover=True)
                # Issue a request during the transfer itself as well.
                assert await asyncio.wait_for(timed_request(), 8) == warm
                if limit == 6:
                    report["cutover_request_seconds"] = report["wait_seconds"][-1]
                return await until(finished, timeout=15)
            assert await asyncio.wait_for(timed_request(), 8) == warm
            return None

        state = await until(serving, timeout=600 if report["sparse"] else 120)
        # The new engine must serve a warm hit before the old stream ends.
        generation = await model.export_model_generation({})
        assert generation["generation_uid"] != before["generation_uid"]
        assert await asyncio.wait_for(timed_request(), 8) == warm
        if limit == 6:
            for streaming in (False, True):
                duplicate = await http.post(
                    endpoint + "/v1/completions",
                    json=dict(
                        model=uid,
                        prompt="hello",
                        max_tokens=2,
                        stream=streaming,
                        request_id="incumbent",
                    ),
                )
                message = "Duplicate request id: incumbent"
                if streaming:
                    duplicate.raise_for_status()
                    assert any(
                        json.loads(line[6:]) == {"error": message}
                        for line in duplicate.text.splitlines()
                        if line.startswith("data: ")
                    )
                else:
                    assert (
                        duplicate.status_code == 409
                        and duplicate.json()["detail"] == message
                    )
            # The old stream holds one slot. A short forwarded stream must
            # release the second slot back to the public actor.
            reply = await http.post(
                endpoint + "/v1/completions",
                json=dict(model=uid, prompt="hello", max_tokens=2, stream=True),
            )
            reply.raise_for_status()
            assert "finish_reason" in reply.text
            assert await asyncio.wait_for(timed_request(), 8) == warm
            probe = await model.get_reload_status(probe=True)
            assert probe["live"], probe
            assert not report.get("stream_completed")
            report["old_stream_live_at_cutover"] = True
        await asyncio.wait_for(
            model.wait_for_generation_retirement(model.address, model.uid),
            600 if report["sparse"] else 90,
        )
        print("UPGRADED", state, flush=True)
        report["upgrades"].append(state)
        assert state["weights_reused"] and state["kv_cache_ranks"] == ranks
        assert state["kv_cache_reused_blocks"] > 0
        assert await request(f"tenant-{limit}") == cold
        assert read_handles() == handles
        after = await model.export_model_generation({})
        assert after["generation_uid"] != before["generation_uid"]
        await check_execution(after, "target")
        await check_xavier(after)
        assert {p.name for p in root.iterdir() if p.is_dir()} == {after["kv_source"]}
        assert after["cache"]["pid"] == before["cache"]["pid"]
        assert after["model_python_executable"] == target_python
        assert after["python_executable"] == report["installations"]["target"]["python"]
        before = after

    assert (await model.export_model_generation({}))["config"]["max_num_seqs"] == 4
