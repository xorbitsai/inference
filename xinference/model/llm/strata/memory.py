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

"""Read-only estimates for Strata's built-in Qwen4 text profiles."""

import math
from typing import Optional

# Strata terminal/strata_control/qwen4_fit.py and qwen4_family.py, c6957016d3.
# Keep these local so discovery never imports or runs the installer.
_MIB = 1024**2
_KV_PER_TOKEN = {"fp16": 20480, "int8": 10560, "fp8": 10560, "k8v4": 8160, "q4_0": 5760}
_DEFAULT_CONTEXT = 131072


def _profile_cache(profile: dict) -> Optional[tuple[int, str, int]]:
    # Estimate one text request. Strata can grow KV and choose batch slots
    # dynamically. Leave explicit multi-slot and nonstandard recipes unverified.
    if (
        # Strata merges user_args over generated args at serve time.
        profile.get("user_args")
        or profile.get("parallel", 1) != 1
        or profile.get("drafting") not in (None, False, "off")
        or any(profile.get(k) for k in ("vision", "mtp", "qwen4_mtp", "qwen4_loop"))
    ):
        return None
    args = profile.get("args")
    if (
        not isinstance(args, list)
        or len(args) % 2
        or not all(isinstance(a, str) for a in args)
    ):
        return None
    options = dict(zip(args[::2], args[1::2]))
    if len(options) * 2 != len(args) or options.keys() - {
        "--model",
        "--native",
        "--pack",
        "--native-dense-gguf",
        "--ple-gguf",
        "--expert-profile",
        "--expert-cache",
        "--prefill",
        "--vram-reserve-mib",
        "--spec",
        "--max-ctx",
        "--max-context",
        "--kv",
        "--device",
        "--gpu",
        "--kv-resident",
    }:
        return None
    if (
        options.get("--expert-cache", "auto") != "auto"
        or options.get("--vram-reserve-mib", "512") != "512"
        or options.get("--prefill", "4096") != "4096"
        or options.get("--spec", "2") != "2"
    ):
        return None
    contexts = [options[k] for k in ("--max-ctx", "--max-context") if k in options]
    kv = options.get("--kv", "fp16")
    if len(contexts) != 1 or kv not in _KV_PER_TOKEN:
        return None
    ctx = contexts[0]
    if not (ctx.isdecimal() and len(ctx) <= 7 and 0 < int(ctx) <= 1048576):
        return None
    resident = options.get("--kv-resident", ctx)
    if not (
        resident.isdecimal() and len(resident) <= 7 and 0 < int(resident) <= int(ctx)
    ):
        return None
    return int(ctx), kv, int(resident)


def qwen4_memory(
    build: str, backend: str, profile: Optional[dict] = None
) -> Optional[dict]:
    """Return MiB components, independent of the GPU chosen at allocation."""
    if backend not in ("cuda", "hip") or build not in ("Compact", "UD-Q4_K_XL"):
        return None
    # Automatic setup uses int8 or steps down to a smaller KV cache.
    cache = (
        (_DEFAULT_CONTEXT, "int8", _DEFAULT_CONTEXT)
        if profile is None
        else _profile_cache(profile)
    )
    if cache is None:
        return None
    context, kv, resident = cache
    # Sparse index, recurrent state for 30 GDN layers and 1.5 GiB workspace.
    state = resident * _KV_PER_TOKEN[kv] + context * 1280 + 30 * 32 * 128 * 128 * 4
    runtime = math.ceil(state / _MIB) + 1536
    if build == "Compact":
        # The PLE table is file-backed. Only experts can spill to pinned RAM.
        # Use Strata's device hints as conservative recommendation floors.
        weights = 11_489_329_152
        floor = max(
            (6 if backend == "cuda" else 13) * 1024, math.ceil(2.6 * 1024) + runtime
        )
        host, reserve = 0, 10 * 1024
    else:
        # UD keeps shard 2 (PLE) in RAM. 8 GiB is the smallest device with
        # measured expert slots. Keep headroom for contexts beyond 128K.
        weights = 24_719_106_144
        default_cache = _DEFAULT_CONTEXT * (_KV_PER_TOKEN["int8"] + 1280)
        extra = max(0, resident * _KV_PER_TOKEN[kv] + context * 1280 - default_cache)
        floor = 8 * 1024 + math.ceil(extra / _MIB)
        host, reserve = math.ceil(11_520_258_240 / _MIB), 6 * 1024
    return {
        "context": context,
        "kv": kv,
        "resident_mib": math.ceil(weights / _MIB) + runtime,
        "min_gpu_mib": floor,
        "host_mib": host + math.ceil((context - resident) * _KV_PER_TOKEN[kv] / _MIB),
        "reserve_mib": reserve,
    }
