# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""SGLang shared KV pool lifecycle and rank control via the SRT plugin API."""

import asyncio
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from ..vllm.kv_handoff import (
    KVPool,
    read_slot,
    reset_retired_pool,
    validate_ranks,
    write_record,
    writer_lease,
)

PLUGIN = "xinference_kv_handoff"
GENERATION = "XINFERENCE_SGLANG_KV_GENERATION"
SCALE_IN = "XINFERENCE_SGLANG_SCALE_IN"
logger = logging.getLogger(__name__)


def health_timeout() -> int:
    # SRT polls once per second for a scheduler reply. Allow the final poll
    # and HTTP response to finish before the client declares the engine lost.
    return int(os.getenv("SGLANG_HEALTH_CHECK_TIMEOUT", "20")) + 2


def guard_pages(page: int) -> int:
    # Keep page zero for graph padding. The private warmup arena needs at
    # least two pages because SRT charges a full page on top of each request.
    return 1 + max(2, (256 + page - 1) // page)


def usable_pages(size: int, page: int, *, guard: Optional[int] = None) -> int:
    if guard is None:
        guard = guard_pages(page)
    count = size // page + 1 - 2 * guard
    # The initial engine warms up in the shared region. Give it at least
    # the same budget as a staging engine before opting into the layout.
    return count if count >= guard - 1 else 0


def supported(model_path: str, config: Mapping[str, Any], version: str) -> bool:
    """SRT layout and scheduler hooks are version-specific."""
    if sys.platform != "linux" or version.split("+")[0] != "0.5.23":
        return False
    if any(
        config.get(k)
        for k in (
            "disable_radix_cache",
            "enable_lmcache",
            "enable_flexkv",
            "enable_memory_saver",
            "enable_unified_memory",
            "enable_page_major_kv_layout",
            "prefill_only_disable_kv_cache",
            "enable_kv_cache_sharding",
            "enable_dp_attention",
            "enable_session_radix_cache",
            "enable_unified_cache_external_linker",
            "enable_hisparse",
            "radix_cache_backend",
            "speculative_algorithm",
            "enable_lora",
            "lora_paths",
            "json_model_override_args",
            "custom_weight_loader",
            "base_gpu_id",
            "enable_pdmux",
            "enable_mixed_chunk",
            "disable_prefix_cache",
        )
    ):
        return False
    if any(
        config.get(k, 1) != 1
        for k in ("gpu_id_step", "dcp_size", "attn_cp_size", "dp_size", "nnodes")
    ) or config.get("disaggregation_mode") not in (None, "null"):
        return False
    if os.environ.get("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python") != "python":
        return False
    if any(
        os.getenv(key, "").lower() in {"1", "true", "yes", "y"}
        for key in ("SGLANG_USE_HND_KVCACHE", "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING")
    ):
        return False
    import torch

    devices = torch.cuda.device_count()
    pp = config.get("pp_size", 1)
    if type(pp) is not int or pp < 1 or devices % pp:
        return False
    tp = config.get("tp_size", devices // pp)
    if not devices or torch.version.hip or type(tp) is not int or tp * pp != devices:
        return False
    # The Worker probes before configure_xavier sets the full-attention
    # page size. Other backends leave the default to SRT.
    page = config.get("page_size")
    if "page_size" not in config and config.get("_xavier_cache_config") is not None:
        from .xavier.config import DEFAULT_PAGE_SIZE

        page = DEFAULT_PAGE_SIZE
    limit = config.get("max_total_tokens")
    if any(v is not None and (type(v) is not int or v <= 0) for v in (page, limit)):
        return False
    try:
        spec = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    if not any(ep.name == PLUGIN for ep in entry_points(group="sglang.srt.plugins")):
        return False
    kind = spec.get("model_type")
    arch = spec.get("architectures") or []
    dtype = config.get("kv_cache_dtype", "auto")
    # SRT 0.5.23 overrides the CUDA page size for V4.1 and DSA. For
    # backend-selected sizes, even one-token pages must fit both guards.
    if kind == "deepseek_v41":
        page = 256
    elif kind == "glm_moe_dsa":
        kpool = spec.get("index_kpool", 1)
        if type(kpool) is not int or kpool < 1:
            return False
        page = 64 * kpool
    if limit and not usable_pages(limit, page or 1):
        return False
    if kind == "deepseek_v41" and "DeepseekV41ForCausalLM" in arch:
        # SRT 0.5.23 rejects V4.1 pipeline parallelism before pool creation.
        # Avoid starting the weight daemon for an impossible launch.
        if pp != 1:
            return False
        text = spec.get("text_config") or spec
        return dtype in ("auto", "fp8_e4m3") and all(
            text.get(key)
            for key in (
                "compress_ratios",
                "kv_source_layer_ids",
                "index_source_layer_ids",
                "index_topk",
                "sliding_window",
            )
        )
    glm = (
        kind == "glm_moe_dsa"
        and "GlmMoeDsaForCausalLM" in arch
        and bool(spec.get("kv_lora_rank"))
        and spec.get("index_head_dim") == 128
        and bool(spec.get("index_topk"))
    )
    if dtype not in ("auto", "bf16", "bfloat16") and not (glm and dtype == "fp8_e4m3"):
        return False
    mla = (
        (kind == "deepseek_v2" and "DeepseekV2ForCausalLM" in arch)
        or (kind == "deepseek_v3" and "DeepseekV3ForCausalLM" in arch)
    ) and not spec.get("index_topk")
    return (
        (kind in ("llama", "qwen2", "qwen3") or glm or mla)
        and not (spec.get("quantization_config") or {}).get("kv_cache_quant_algo")
        and not spec.get("vision_config")
        and not spec.get("use_sliding_window")
        and all(t == "full_attention" for t in spec.get("layer_types") or ())
    )


def register() -> None:
    """Install rank control independently of the optional weight IPC pool."""
    ipc = os.environ.get(GENERATION)
    if not ipc and not os.environ.get(SCALE_IN):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import kv_layout, kv_rank

    for name, hook in {**kv_rank.HOOKS, **kv_layout.HOOKS}.items():
        if ipc or hook is kv_rank._dispatch:
            HookRegistry.register("sglang.srt." + name, hook, HookType.AROUND)


@contextmanager
def _rank_environment(model, generation=None):
    # Only Python TreeCore exposes the radix nodes to the scheduler hook.
    env = {"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python"}
    if generation is not None:
        env[GENERATION] = str(generation)
    if hasattr(model, "_scale_in_directory"):
        if not any(
            ep.name == PLUGIN for ep in entry_points(group="sglang.srt.plugins")
        ):
            raise RuntimeError(
                "SGLang Xavier scale-in requires the Xinference KV plugin"
            )
        env[SCALE_IN] = str(model._scale_in_directory)
    plugins = os.environ.get("SGLANG_PLUGINS")
    if plugins and PLUGIN not in plugins.split(","):
        env["SGLANG_PLUGINS"] = plugins + "," + PLUGIN
    saved = {name: os.environ.get(name) for name in env}
    try:
        os.environ.update(env)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def start_runtime(model: Any, launch: Any) -> Any:
    if hasattr(model, "_scale_in_directory") and not getattr(
        model, "_kv_handoff", False
    ):
        with _rank_environment(model):
            return launch()
    config = model._model_config
    tp, pp = int(config["tp_size"]), int(config.get("pp_size", 1))
    model._device_count = tp * pp
    root = model._weight_cache.directory / "sglang-kv"
    source = getattr(model, "_kv_source", None)
    if source:
        previous = root / uuid.UUID(hex=source).hex
        slot = 1 - read_slot(previous)
        model._kv_pool = None
    else:
        slot = 0
        if getattr(model, "_borrow_weights", None) is not None:
            # A recovered actor borrows weights, never the dead actor's KV.
            reset_retired_pool(root)
        try:
            model._kv_pool = KVPool(root, tp * pp)
        except FileExistsError:
            raise
        except BaseException:
            # CUDA context initialization may fail after mkdir, before the
            # constructor returns. Only an empty, newly created root is ours.
            if root.is_dir():
                root.rmdir()
            raise
    target = getattr(model, "_kv_target", None)
    path = root / (uuid.UUID(hex=target).hex if target else uuid.uuid4().hex)
    model._kv_generation = None
    try:
        path.mkdir(mode=0o700)
        model._kv_generation = path
        runtime = _launch(
            model, launch, path, slot, previous if source else None, tp, pp
        )
    except BaseException as launch_error:
        try:
            if model._kv_pool is not None:
                close_pool(model._kv_pool)
                model._kv_pool = None
                reset_retired_pool(root)
            elif model._kv_generation is not None:
                # Refuse late imports while shutdown drains existing writers.
                (path / "revoked").touch()

                def remove_target():
                    with ExitStack() as stack:
                        for rank in range(tp * pp):
                            stack.enter_context(writer_lease(root, slot, rank))
                        shutil.rmtree(path)

                _wait_for_release(remove_target)
        except Exception as cleanup_error:
            # The Worker can reclaim a revoked target after killing the pool.
            # Keep any unclosed allocation owned by stop(). ModelActor must
            # not retry on this object while the previous pool is still live.
            model._kv_target = None
            if "busy or unavailable" in str(launch_error):
                raise RuntimeError("SGLang KV launch cleanup failed") from cleanup_error
            logger.exception("Failed to clean up SGLang KV launch at %s", path)
        finally:
            model._kv_generation = None
        raise
    model._kv_source = model._kv_target = None
    return runtime


def _launch(model, launch, path, slot, previous, tp, pp):
    source = previous is not None
    (path / "slot").write_text(str(slot))
    if source:
        (path / "source").write_text(previous.name)
        # Older schedulers pin every imported edge. Only give a capable
        # successor cached pages from its own writable admission budget.
        (path / "writable_prefixes").touch()
    result = []
    errors = []

    def load():
        try:
            result.append(launch())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=load)
    with _rank_environment(model, path):
        thread.start()
        try:
            if model._kv_pool is not None:
                model._kv_pool.provision(path, thread)
        except BaseException:
            thread.join()
            if result:
                result[0].shutdown()
            raise
        thread.join()
    if errors:
        raise errors[0]
    try:
        # An alternate native allocator may bypass the buffer hook entirely.
        # Never downgrade a partial IPC launch or a replacement.
        if not source and (
            (path / "unsupported").exists()
            or (
                not (path / "pool_ready").exists()
                and not any(path.glob("*.bytes"))
                and not any(path.glob("*.ready"))
            )
        ):
            close_pool(model._kv_pool)
            model._kv_pool = model._kv_generation = None
            reset_retired_pool(path.parent)
            # Absence selects SGLang's existing weight-only reload contract.
            # False would forbid replacement, as it does for unshared vLLM.
            model.__dict__.pop("_kv_handoff", None)
        else:
            validate_ranks(previous if source else path, path, tp, pp)
            # Use the running pool's layout, including bounded replay where
            # V4.1 has compression ratios but no paged SWA window.
            model._kv_compression_ratios = json.loads(
                (path / "0.ready").read_text()
            ).get("ratios")
    except BaseException:
        result[0].shutdown()
        raise
    return result[0]


def close_pool(pool: KVPool) -> None:
    _wait_for_release(pool.close)


def _wait_for_release(release: Callable[[], None]) -> None:
    # Runtime.shutdown() signals the children but can return before the last
    # CUDA mapping closes. KVPool.close checks every lease before cudaFree.
    deadline = time.monotonic() + 30
    while True:
        try:
            release()
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("SGLang schedulers still hold KV mappings")
            time.sleep(0.1)


def _send(model, operation: str, peer: Optional[str]) -> dict:
    """SRT dispatches set_internal_state on the scheduler thread of each rank."""
    import requests

    scale_in = operation == "scale_in"
    path = model._scale_in_directory if scale_in else model._kv_generation
    stages = int(model._model_config.get("pp_size", 1))
    ranks = model._model_config["tp_size"] * stages if scale_in else model._device_count
    key = uuid.uuid4().hex
    command = path / key
    api_key = model._model_config.get("admin_api_key") or model._model_config.get(
        "api_key"
    )
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    replies = [path / f"{key}.{i}.result" for i in range(ranks)]
    # Only stage zero answers HTTP. Each PP stage receives the command
    # serially and may need a full SRT watchdog interval to make progress.
    stage_timeout = float(model._model_config.get("watchdog_timeout") or 300)
    budget = stages * stage_timeout
    if scale_in:
        # Leave time for cleanup within the supervisor's 125-second drain RPC.
        budget = min(budget, 115)
    start = time.monotonic()
    deadline = start + budget
    if scale_in:
        # All ranks run on this Worker. Queueing in SRT consumes the same
        # monotonic budget as the snapshot and storage calls.
        write_record(command, [operation, peer, min(start + 90, deadline)])
    else:
        write_record(command, [operation, peer])
    try:
        response = requests.post(
            model._engine.url + "/set_internal_state",
            headers=headers,
            json={"server_args": {f"{PLUGIN}_{key}": 1}},
            # Stage zero can spend the shared snapshot budget in preserve()
            # before answering HTTP, even with a shorter per-stage watchdog.
            timeout=budget if scale_in else stage_timeout,
        )
        response.raise_for_status()
        while not all(p.exists() for p in replies):
            if time.monotonic() > deadline:
                raise TimeoutError("Missing SGLang KV rank response")
            time.sleep(0.01)
        results = [json.loads(p.read_text()) for p in replies]
        for rank, r in enumerate(results):
            if "error" in r:
                raise RuntimeError(f"SGLang KV rank {rank}: {r['error']}")
        if scale_in:
            if not results or any(
                "digest" not in r or "blocks" not in r or r != results[0]
                for r in results
            ):
                raise RuntimeError("SGLang TP/PP ranks disagree on the KV handoff")
            return results[0]
        if operation == "reclaim":
            # A failed lend may have reached only some ranks. Already
            # reclaimed ranks return an empty result on retry.
            results = [r for r in results if r] or [{}]
        if all(r == results[0] for r in results[1:]):
            return results[0]
        if operation == "reclaim" or any(
            "digest" not in r or r.get("blocks") != results[0].get("blocks")
            for r in results
        ):
            raise RuntimeError("SGLang TP/PP ranks disagree on the KV handoff")
        # Physical page IDs are local to each rank. Pair each import with
        # its own export in PP-major, TP-minor order. Only revisit manifests
        # on divergent exports, before the target consumes the files.
        if operation == "lend":
            from .kv_rank import offer_layout

            target = path.parent / uuid.UUID(hex=peer).hex
            layouts = (
                offer_layout(target / f"{i}.offer", r["digest"])
                for i, r in enumerate(results)
            )
            first = next(layouts)
            if any(layout != first for layout in layouts):
                raise RuntimeError(
                    "SGLang TP/PP ranks disagree on KV prefixes or capacity"
                )
        return dict(blocks=results[0]["blocks"], digest=[r["digest"] for r in results])
    finally:
        if scale_in:
            import fcntl

            # Losing the HTTP response does not stop a scheduler. Revoke
            # queued work and wait for active ranks to leave preserve().
            with command.open() as marker:
                command.unlink()
                fcntl.flock(marker, fcntl.LOCK_EX)
        else:
            command.unlink(missing_ok=True)
        for reply in replies:
            reply.unlink(missing_ok=True)


def _reclaim(model, failed):
    path = model._kv_generation
    # A dead actor can leave scheduler processes behind. Fence every rank,
    # including all PP stages, before returning pages to the active allocator.
    with ExitStack() as stack:
        slot = 1 - read_slot(path)
        for rank in range(model._device_count):
            stack.enter_context(writer_lease(path.parent, slot, rank))
        # A failed cleanup can outlive the scheduler's peer record.
        name = uuid.UUID(hex=failed).hex if failed else None
        if name == path.name:
            raise ValueError("Cannot revoke the serving KV generation")
        targets = [
            p
            for p in path.parent.iterdir()
            if p != path
            and (name is None or p.name == name)
            and re.fullmatch("[0-9a-f]{32}", p.name)
            and not p.is_symlink()
            and p.is_dir()
        ]
        if not targets and name is None:
            return
        for target in targets:
            (target / "revoked").touch()
        _send(model, "reclaim", failed)
        for target in targets:
            shutil.rmtree(target)


async def operate(model, operation: str, payload: Any):
    if operation == "lend":
        reply = await asyncio.to_thread(_send, model, operation, payload)
        return dict(source=model._kv_generation.name, **reply)
    if operation == "accept":
        reply = await asyncio.to_thread(_send, model, operation, payload["source"])
        if reply != {k: v for k, v in payload.items() if k != "source"}:
            raise RuntimeError("SGLang KV handoff manifest mismatch")
        return reply["blocks"]
    if operation != "reclaim":
        raise ValueError(f"Unknown SGLang KV operation {operation}")
    deadline = time.monotonic() + 30
    while True:
        try:
            await asyncio.to_thread(_reclaim, model, payload)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("SGLang KV peer still holds a writer lease")
            await asyncio.sleep(0.1)
