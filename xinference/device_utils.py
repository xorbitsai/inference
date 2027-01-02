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

import ctypes
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Union, cast

import torch

from .constants import XINFERENCE_INTERFACE_NAME

logger = logging.getLogger(__name__)

DeviceType = Literal[
    "cuda", "mps", "xpu", "vacc", "npu", "mlu", "musa", "gcu", "rocm", "cpu"
]


# ---------------------------------------------------------------------------
# DeviceSpec
# ---------------------------------------------------------------------------


@dataclass
class DeviceSpec:
    name: str
    is_available: Callable[[], bool]
    env_name: Optional[str]
    get_gpu_info_fn: Callable[[], Dict]
    device_count_fn: Callable[[], int]
    empty_cache_fn: Optional[Callable] = None
    preferred_dtype: Optional[torch.dtype] = None
    hf_accelerate: bool = False
    pytorch_device_name: Optional[str] = None
    gpu_count_fn: Optional[Callable[[], int]] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count_with_visible_devices(env_name: str, device_count: int) -> int:
    env_val = os.getenv(env_name, None)
    if env_val is None:
        return device_count
    visible = env_val.split(",") if env_val else []
    return min(device_count, len(visible))


def _mps_empty_cache():
    try:
        torch.mps.empty_cache()
    except RuntimeError as e:
        if "invalid low watermark ratio" not in str(e):
            raise


def _musa_gpu_count() -> int:
    device_module = torch.get_device_module(torch.device(torch.musa.current_device()))
    count = device_module.device_count()
    env_val = os.getenv("MUSA_VISIBLE_DEVICES", None)
    if env_val is None:
        return count
    visible = env_val.split(",") if env_val else []
    return min(count, len(visible))


def _rocm_gpu_count() -> int:
    count = torch.cuda.device_count()
    env_val = os.getenv("HIP_VISIBLE_DEVICES", None)
    if env_val is None:
        env_val = os.getenv("CUDA_VISIBLE_DEVICES", None)
    if env_val is None:
        return count
    visible = env_val.split(",") if env_val else []
    return min(count, len(visible))


# ---------------------------------------------------------------------------
# Device availability checks
# ---------------------------------------------------------------------------


def is_metax_available() -> bool:
    try:
        from pymxsml import mxSmlGetDeviceCount  # noqa: F401

        return True
    except ImportError:
        return False


# Iluvatar CoreX exposes a CUDA-compatible PyTorch runtime, so detection must
# happen before the generic CUDA backend. ixML is the NVML-compatible management
# library shipped with the CoreX driver (libixml.so).
_IXML_LIB_CANDIDATES = (
    "/usr/local/corex/lib64/libixml.so",
    "/usr/local/corex/lib/libixml.so",
    "libixml.so",
)
_IXML_NAME_BUFFER_SIZE = 96
_ixml: Optional["_IxML"] = None
_ixml_initialized = False
_iluvatar_physical: Optional[bool] = None


class _IxMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _IxMLUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


def _configure_ctypes_fn(
    fn: Callable[..., Any], argtypes: Optional[list], restype: Any
) -> Callable[..., Any]:
    try:
        if argtypes is not None:
            fn.argtypes = argtypes  # type: ignore[attr-defined]
        fn.restype = restype  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        pass
    return fn


class _IxML:
    """Typed bindings for the CoreX ixML shared library."""

    def __init__(self, lib: Any) -> None:
        init = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
        get_count = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(
            lib, "nvmlDeviceGetCount", None
        )
        get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            lib, "nvmlDeviceGetHandleByIndex", None
        )
        shutdown = getattr(lib, "nvmlShutdown", None)
        if init is None or get_count is None or get_handle is None or shutdown is None:
            raise AttributeError("ixML is missing required NVML entry points")

        self.init = _configure_ctypes_fn(init, None, ctypes.c_int)
        self.shutdown = _configure_ctypes_fn(shutdown, None, ctypes.c_int)
        self.get_count = _configure_ctypes_fn(
            get_count, [ctypes.POINTER(ctypes.c_uint)], ctypes.c_int
        )
        self.get_handle = _configure_ctypes_fn(
            get_handle,
            [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
            ctypes.c_int,
        )
        get_name = getattr(lib, "nvmlDeviceGetName", None)
        self.get_name = (
            _configure_ctypes_fn(
                get_name,
                [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint],
                ctypes.c_int,
            )
            if get_name is not None
            else None
        )
        get_memory = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
        self.get_memory = (
            _configure_ctypes_fn(
                get_memory,
                [ctypes.c_void_p, ctypes.POINTER(_IxMLMemory)],
                ctypes.c_int,
            )
            if get_memory is not None
            else None
        )
        get_utilization = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
        self.get_utilization = (
            _configure_ctypes_fn(
                get_utilization,
                [ctypes.c_void_p, ctypes.POINTER(_IxMLUtilization)],
                ctypes.c_int,
            )
            if get_utilization is not None
            else None
        )


def _load_ixml() -> _IxML:
    global _ixml
    if _ixml is not None:
        return _ixml

    last_error: Optional[BaseException] = None
    for path in _IXML_LIB_CANDIDATES:
        try:
            _ixml = _IxML(ctypes.CDLL(path))
            return _ixml
        except (OSError, AttributeError) as e:
            last_error = e
            continue

    if last_error is not None:
        raise last_error
    raise OSError("libixml.so not found")


def _ixml_init() -> None:
    global _ixml_initialized
    ixml = _load_ixml()
    if _ixml_initialized:
        return
    ret = ixml.init()
    if ret != 0:
        raise RuntimeError(f"ixML init failed with code {ret}")
    _ixml_initialized = True


def _ixml_shutdown() -> None:
    global _ixml_initialized
    if not _ixml_initialized or _ixml is None:
        return
    try:
        _ixml.shutdown()
    finally:
        _ixml_initialized = False


def _ixml_device_count() -> int:
    ixml = _load_ixml()
    count = ctypes.c_uint()
    ret = ixml.get_count(ctypes.byref(count))
    if ret != 0:
        raise RuntimeError(f"ixML device count failed with code {ret}")
    return int(count.value)


def _ixml_device_handle(gpu_id: int) -> ctypes.c_void_p:
    ixml = _load_ixml()
    handle = ctypes.c_void_p()
    ret = ixml.get_handle(gpu_id, ctypes.byref(handle))
    if ret != 0:
        raise RuntimeError(f"ixML handle for GPU {gpu_id} failed with code {ret}")
    return handle


def _ixml_device_name(handle: ctypes.c_void_p) -> Optional[str]:
    ixml = _load_ixml()
    if ixml.get_name is None:
        return None
    buf = ctypes.create_string_buffer(_IXML_NAME_BUFFER_SIZE)
    if ixml.get_name(handle, buf, _IXML_NAME_BUFFER_SIZE) != 0 or not buf.value:
        return None
    return buf.value.decode(errors="replace")


def _iluvatar_visible_gpu_ids(device_count: int) -> List[int]:
    env_val = os.getenv("CUDA_VISIBLE_DEVICES", None)
    if env_val is None:
        return list(range(device_count))

    visible_ids: List[int] = []
    for id_str in env_val.split(","):
        try:
            physical_id = int(id_str.strip())
        except ValueError:
            continue
        if 0 <= physical_id < device_count and physical_id not in visible_ids:
            visible_ids.append(physical_id)
    return visible_ids


def _iluvatar_cuda_visible() -> bool:
    # Worker CPU-only launches set CUDA_VISIBLE_DEVICES=-1. ixML still sees the
    # physical cards, so backend selection must follow process-visible CUDA.
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def _probe_iluvatar_gpu(gpu_id: int) -> bool:
    handle = _ixml_device_handle(gpu_id)
    if _load_ixml().get_name is None:
        return True
    name = _ixml_device_name(handle)
    return bool(name and "iluvatar" in name.lower())


def _has_iluvatar_device(*, visible_only: bool) -> bool:
    count = _ixml_device_count()
    if count <= 0:
        return False
    gpu_ids = _iluvatar_visible_gpu_ids(count) if visible_only else list(range(count))
    # Require an Iluvatar product name when ixML can report it, so a stray
    # libixml install cannot take over detection on a non-Iluvatar host.
    # Skip individual handle/query failures so one inaccessible GPU cannot hide
    # a healthy visible device.
    for gpu_id in gpu_ids:
        try:
            if _probe_iluvatar_gpu(gpu_id):
                return True
        except Exception:
            continue
    return False


def is_iluvatar_available() -> bool:
    global _iluvatar_physical
    if _iluvatar_physical is None:
        try:
            _ixml_init()
            _iluvatar_physical = _has_iluvatar_device(visible_only=False)
        except Exception:
            _iluvatar_physical = False
    if not _iluvatar_physical:
        return False
    if not _iluvatar_cuda_visible():
        return False
    try:
        # Metrics collection shuts ixML down between polls.
        _ixml_init()
        return _has_iluvatar_device(visible_only=True)
    except Exception:
        return False


def is_rocm_available() -> bool:
    try:
        return torch.cuda.is_available() and torch.version.hip is not None
    except (ImportError, AttributeError):
        return False


def is_cuda_available() -> bool:
    try:
        return torch.cuda.is_available()
    except ImportError:
        return False


def is_mps_available() -> bool:
    try:
        return torch.backends.mps.is_available()
    except ImportError:
        return False


def is_xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def is_npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except ImportError:
        return False


def is_mlu_available() -> bool:
    try:
        import torch_mlu  # noqa: F401

        return torch.mlu.is_available()
    except ImportError:
        return False


def is_vacc_available() -> bool:
    try:
        import torch_vacc  # noqa: F401

        return torch.vacc.is_available()
    except ImportError:
        return False


def is_musa_available() -> bool:
    try:
        import torch_musa  # noqa: F401
        import torchada  # noqa: F401

        return torch.musa.is_available()
    except ImportError:
        return False


def is_gcu_available() -> bool:
    try:
        import torch_gcu  # noqa: F401

        return torch.gcu.is_available()
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# GPU info helpers
# ---------------------------------------------------------------------------


def nvml_device_handle(index: int):
    """NVML handle to query for the GPU at NVML ``index``.

    A single-slice worker container uses a numeric CUDA_VISIBLE_DEVICES=0 and
    selects the slice by UUID in NVIDIA_VISIBLE_DEVICES. NVML enumerates the
    parent GPU, whose memory and process queries can be denied in MIG mode.
    Query the matching slice, or the sole accessible slice if no MIG UUID was
    specified and enumeration succeeded. The caller must have initialized NVML.
    """
    import pynvml

    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    try:
        current_mode, _ = pynvml.nvmlDeviceGetMigMode(handle)
    except Exception:
        # The optional mode probe must not block ordinary GPU queries, also
        # with an NVML binding or stand-in that lacks the MIG API or NVMLError.
        return handle
    if current_mode != pynvml.NVML_DEVICE_MIG_ENABLE:
        return handle
    try:
        max_count = pynvml.nvmlDeviceGetMaxMigDeviceCount(handle)
        get_mig_handle = pynvml.nvmlDeviceGetMigDeviceHandleByIndex
    except AttributeError:
        return handle
    except (pynvml.NVMLError_FunctionNotFound, pynvml.NVMLError_NotSupported):
        return handle

    selectors = os.getenv("NVIDIA_VISIBLE_DEVICES", "").split(",")
    visible = {item for item in map(str.strip, selectors) if item.startswith("MIG-")}
    mig_handles = []
    inaccessible = None
    for mig_index in range(max_count):
        try:
            mig_handles.append(get_mig_handle(handle, mig_index))
        except pynvml.NVMLError_NotFound:
            continue
        except pynvml.NVMLError_NoPermission as error:
            inaccessible = error

    if visible:
        matched = []
        for mig_handle in mig_handles:
            mig_uuid = pynvml.nvmlDeviceGetUUID(mig_handle)
            if isinstance(mig_uuid, bytes):
                mig_uuid = mig_uuid.decode()
            if mig_uuid in visible:
                matched.append(mig_handle)
        # An explicitly selected single slice identifies the device even when
        # the container has no permission to access other slices.
        if len(matched) == 1 and (inaccessible is None or len(visible) == 1):
            return matched[0]
    elif inaccessible is None and len(mig_handles) == 1:
        return mig_handles[0]
    if inaccessible is not None:
        # The worker must treat the sample as incomplete.
        raise inaccessible
    return handle


def _get_info_by_pynvml(gpu_id: int) -> Dict[str, Union[str, int, float]]:
    import pynvml
    from pynvml import (
        nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetName,
        nvmlDeviceGetUtilizationRates,
    )

    handler = nvml_device_handle(gpu_id)
    gpu_name = nvmlDeviceGetName(handler)
    mem_info = None
    try:
        mem_info = nvmlDeviceGetMemoryInfo(handler)
    except (
        pynvml.NVMLError_NotSupported,
        pynvml.NVMLError_FunctionNotFound,
        AttributeError,
    ):
        # v1 may be unavailable on some hardware (e.g. GB10 unified memory
        # reports NotSupported) or some drivers (FunctionNotFound).  Try
        # the v2 variant before giving up.
        try:
            mem_info = nvmlDeviceGetMemoryInfo(handler, pynvml.nvmlMemory_v2)
        except (
            AttributeError,
            pynvml.NVMLError_NotSupported,
            pynvml.NVMLError_FunctionNotFound,
        ):
            # Both NVML memory calls failed.  Integrated GPUs such as GB10
            # have no dedicated framebuffer exposed through NVML.
            mem_info = None
    # nvmlDeviceGetUtilizationRates() is not supported in every environment
    # (notably NVIDIA's WSL2 NVML, which raises NVML_ERROR_UNKNOWN /
    # NVML_ERROR_NOT_SUPPORTED for utilization queries even when memory queries
    # succeed). A failed utilization query should not discard the whole device's
    # memory info, so degrade gracefully to 0% utilization instead of letting the
    # exception drop the GPU from detection entirely.
    try:
        util = nvmlDeviceGetUtilizationRates(handler).gpu
    except pynvml.NVMLError:
        util = 0
    info: Dict[str, Union[str, int, float]] = {
        "name": gpu_name,
        "util": util,
        "total": 0,
        "used": 0,
        "free": 0,
    }
    if mem_info is not None:
        info.update(
            total=mem_info.total,
            used=mem_info.used,
            free=mem_info.free,
            used_memory_mib=mem_info.used / 1024**2,
            free_memory_mib=mem_info.free / 1024**2,
            total_memory_mib=mem_info.total / 1024**2,
        )
    return info


def _get_info_by_torch(index: int) -> Dict[str, Any]:
    return {
        "name": f"CUDA GPU {index}",
        "total": 1,
        "used": 0,
        "free": 1,
        "util": 0,
    }


def _iluvatar_torch_device_index(gpu_id: int) -> Optional[int]:
    env_val = os.getenv("CUDA_VISIBLE_DEVICES", None)
    if env_val is None:
        return gpu_id
    visible_ids = []
    for id_str in env_val.split(","):
        try:
            visible_ids.append(int(id_str.strip()))
        except ValueError:
            continue
    try:
        return visible_ids.index(gpu_id)
    except ValueError:
        return None


def _get_iluvatar_gpu_mem_info(gpu_id: int) -> Dict[str, Union[str, int, float]]:
    ixml = _load_ixml()
    handle = _ixml_device_handle(gpu_id)

    queried_name = _ixml_device_name(handle)
    name = queried_name or f"Iluvatar GPU {gpu_id}"

    total = used = free = 0
    memory_measured = False
    if ixml.get_memory is not None:
        mem = _IxMLMemory()
        if ixml.get_memory(handle, ctypes.byref(mem)) == 0:
            total, used, free = int(mem.total), int(mem.used), int(mem.free)
            memory_measured = True

    if not memory_measured:
        torch_index = _iluvatar_torch_device_index(gpu_id)
        if torch_index is not None:
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(torch_index)
                total, free = int(total_bytes), int(free_bytes)
                used = max(total - free, 0)
                memory_measured = True
            except Exception:
                pass

    util = 0
    if ixml.get_utilization is not None:
        rates = _IxMLUtilization()
        if ixml.get_utilization(handle, ctypes.byref(rates)) == 0:
            util = int(rates.gpu)

    info: Dict[str, Union[str, int, float]] = {
        "name": name,
        "total": total,
        "used": used,
        "free": free,
        "util": util,
    }
    # Normalized MiB fields are measured values. Omitting them means unknown;
    # a successful query may still report zero free memory.
    if memory_measured:
        info.update(
            used_memory_mib=used / 1024**2,
            free_memory_mib=free / 1024**2,
            total_memory_mib=total / 1024**2,
        )
    return info


def _get_metax_gpu_mem_info(gpu_id: int) -> Dict[str, Union[str, int, float]]:
    from pymxsml import mxSmlGetDeviceInfo, mxSmlGetMemoryInfo

    info = mxSmlGetDeviceInfo(gpu_id)
    mem = mxSmlGetMemoryInfo(gpu_id)
    total = mem.vramTotal * 1024
    used = mem.vramUse * 1024
    return {
        "name": info.deviceName,
        "total": total,
        "used": used,
        "free": total - used,
        "used_memory_mib": used / 1024**2,
        "free_memory_mib": (total - used) / 1024**2,
        "total_memory_mib": total / 1024**2,
        "util": 0,
    }


def _get_rocm_gpu_mem_info(gpu_id: int) -> Dict[str, Union[str, int]]:
    return {
        "name": f"ROCm GPU {gpu_id}",
        "total": 1,
        "used": 0,
        "free": 1,
        "util": 0,
    }


def _get_gcu_mem_info(gpu_id: int) -> Dict[str, float]:
    from pyefml import efmlGetDevInfo, efmlGetDevMem

    dev_info = efmlGetDevInfo(gpu_id)
    dev_mem = efmlGetDevMem(gpu_id)
    return {
        "name": dev_info.productName,
        "total": dev_mem.vramTotal,
        "used": dev_mem.vramUse,
        "free": dev_mem.vramTotal - dev_mem.vramUse,
        "util": 0,
    }


# ---------------------------------------------------------------------------
# GPU info collection
# ---------------------------------------------------------------------------


# Devices whose info query failed, so a device that stays unreachable is warned
# about once rather than on every GPU info poll.
_unqueryable_device_ids: Set[int] = set()


def _get_gpu_info_or_skip(
    get_mem_info_fn: Callable[[int], Dict], device_id: int
) -> Optional[Dict]:
    # One device that cannot be queried, for example a GPU that has fallen off
    # the bus, is left out instead of hiding every other device's info.
    try:
        info = get_mem_info_fn(device_id)
    except Exception as e:
        if device_id not in _unqueryable_device_ids:
            _unqueryable_device_ids.add(device_id)
            logger.warning("Skipping GPU %d: failed to get its info: %s", device_id, e)
        else:
            logger.debug("Skipping GPU %d: failed to get its info: %s", device_id, e)
        return None
    if device_id in _unqueryable_device_ids:
        _unqueryable_device_ids.discard(device_id)
        logger.info("GPU %d is reporting its info again", device_id)
    return info


def _collect_gpu_info_with_env(
    env_name: str,
    device_count_fn: Callable[[], int],
    get_mem_info_fn: Callable[[int], Dict],
    init_fn: Optional[Callable] = None,
    shutdown_fn: Optional[Callable] = None,
) -> Dict:
    try:
        if init_fn:
            init_fn()
        device_count = device_count_fn()
        res = {}

        env_val = os.getenv(env_name, None)

        if not env_val:
            for i in range(device_count):
                info = _get_gpu_info_or_skip(get_mem_info_fn, i)
                if info is not None:
                    res[f"gpu-{i}"] = info
        else:
            ids = env_val.split(",")
            for logical_id, id_str in enumerate(ids):
                try:
                    physical_id = int(id_str.strip())
                except ValueError:
                    continue
                if 0 <= physical_id < device_count:
                    info = _get_gpu_info_or_skip(get_mem_info_fn, physical_id)
                    if info is not None:
                        res[f"gpu-{logical_id}"] = info

        return res
    except Exception as e:
        logger.error(f"Fail to get GPU info: {e}")
        return {}
    finally:
        if shutdown_fn:
            try:
                shutdown_fn()
            except Exception:
                pass


def get_nvidia_gpu_info() -> Dict[str, Any]:
    try:
        from pynvml import nvmlDeviceGetCount, nvmlInit, nvmlShutdown

        return _collect_gpu_info_with_env(
            "CUDA_VISIBLE_DEVICES",
            nvmlDeviceGetCount,
            _get_info_by_pynvml,
            init_fn=nvmlInit,
            shutdown_fn=nvmlShutdown,
        )
    except ImportError:
        pass
    except Exception as e:
        logger.error(f"Fail to use pynvml with error: {e}, will fallback to torch.")

    # fallback: torch
    try:
        if not torch.cuda.is_available():
            return {}
        return _collect_gpu_info_with_env(
            "CUDA_VISIBLE_DEVICES",
            torch.cuda.device_count,
            _get_info_by_torch,
        )
    except ImportError:
        return {}
    except Exception as e:
        logger.error(f"Fail to use torch with error: {e}, will return empty result.")
        return {}


def get_iluvatar_gpu_info() -> Dict[str, Any]:
    env_val = os.getenv("CUDA_VISIBLE_DEVICES", None)
    # An empty mask means the process should see no GPUs. The shared collector
    # treats a missing value and an empty value the same way, so handle the
    # empty mask here and leave the NVIDIA path unchanged.
    if env_val is not None and not env_val.strip():
        return {}
    try:
        return _collect_gpu_info_with_env(
            "CUDA_VISIBLE_DEVICES",
            _ixml_device_count,
            _get_iluvatar_gpu_mem_info,
            init_fn=_ixml_init,
            shutdown_fn=_ixml_shutdown,
        )
    except Exception as e:
        logger.error(f"Fail to get Iluvatar GPU info: {e}")
        return {}


def get_metax_gpu_info() -> Dict:
    try:
        from pymxsml import mxSmlGetDeviceCount, mxSmlInit

        return _collect_gpu_info_with_env(
            "MACA_VISIBLE_DEVICES",
            mxSmlGetDeviceCount,
            _get_metax_gpu_mem_info,
            init_fn=mxSmlInit,
        )
    except Exception as e:
        logger.error(f"Fail to get Metax GPU info: {e}")
        return {}


def get_rocm_gpu_info() -> Dict:
    try:
        if not is_rocm_available():
            return {}
        count = torch.cuda.device_count()
        res = {}
        for i in range(count):
            res[f"gpu-{i}"] = _get_rocm_gpu_mem_info(i)
        return res
    except Exception:
        return {}


def get_gcu_info() -> Dict:
    from pyefml import efmlGetDevCount, efmlInit, efmlShutdown

    return _collect_gpu_info_with_env(
        "TOPS_VISIBLE_DEVICES",
        efmlGetDevCount,
        _get_gcu_mem_info,
        init_fn=efmlInit,
        shutdown_fn=efmlShutdown,
    )


def get_npu_info() -> Dict:
    import re
    import subprocess

    try:
        result = subprocess.run(
            ["npu-smi", "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        output = result.stdout
    except subprocess.CalledProcessError as e:
        logger.error(f"Error executing command `npu-smi info` : {e.stderr}")
        return {}

    lines = output.splitlines()
    all_devices: Dict[str, Any] = {}

    for i in range(len(lines)):
        line = lines[i].strip()
        if line.startswith("|") and ("OK" in line or "Warning" in line):
            parts = line.split("|")
            npu_info = parts[1].strip().split(maxsplit=1)
            if len(npu_info) == 2:
                npu_id = npu_info[0]
                name = npu_info[1]
                next_line = lines[i + 1].strip()
                next_parts = next_line.split("|")
                chip_id = next_parts[1].strip().split()[0]
                pattern = re.compile(r"(\d+)\s*/\s*(\d+)")
                matches = pattern.findall(next_parts[3])
                if matches:
                    used, total = map(int, matches[-1])
                    device_key = f"gpu-{npu_id}-{chip_id}"
                    all_devices[device_key] = {
                        "name": name,
                        "total": total,
                        "used": used,
                        "free": total - used,
                        "used_memory_mib": used,
                        "free_memory_mib": total - used,
                        "total_memory_mib": total,
                        "device_index": len(all_devices),
                        "util": 0,
                        "npu_id": len(all_devices),
                    }

    ascend_visible_devices_env = os.getenv("ASCEND_RT_VISIBLE_DEVICES", None)
    if not ascend_visible_devices_env:
        return all_devices

    visible_device_ids = set()
    for device_id_str in ascend_visible_devices_env.split(","):
        try:
            visible_device_ids.add(int(device_id_str.strip()))
        except ValueError:
            continue

    res = {}
    for device_key, device_info in all_devices.items():
        if device_info["npu_id"] in visible_device_ids:
            res[device_key] = device_info.copy()
            del res[device_key]["npu_id"]
    return res


# ---------------------------------------------------------------------------
# Device registry (ordered by detection priority)
# ---------------------------------------------------------------------------

DEVICE_REGISTRY: list[DeviceSpec] = [
    # CUDA-compatible accelerators must be detected before the generic CUDA backend.
    DeviceSpec(
        name="iluvatar",
        is_available=is_iluvatar_available,
        env_name="CUDA_VISIBLE_DEVICES",
        get_gpu_info_fn=get_iluvatar_gpu_info,
        device_count_fn=lambda: torch.cuda.device_count(),
        empty_cache_fn=lambda: torch.cuda.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
        pytorch_device_name="cuda",
    ),
    DeviceSpec(
        name="metax",
        is_available=is_metax_available,
        env_name="MACA_VISIBLE_DEVICES",
        get_gpu_info_fn=get_metax_gpu_info,
        device_count_fn=lambda: torch.cuda.device_count(),
        empty_cache_fn=lambda: torch.cuda.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
        pytorch_device_name="cuda",
    ),
    DeviceSpec(
        name="rocm",
        is_available=is_rocm_available,
        env_name="HIP_VISIBLE_DEVICES",
        get_gpu_info_fn=get_rocm_gpu_info,
        device_count_fn=lambda: torch.cuda.device_count(),
        empty_cache_fn=lambda: torch.cuda.empty_cache(),
        preferred_dtype=torch.float16,
        gpu_count_fn=_rocm_gpu_count,
        # PyTorch reuses the CUDA device names on ROCm (``torch.device("cuda:0")``
        # is valid, ``torch.device("rocm")`` raises), so callers that move a
        # model with ``get_available_device()`` must receive "cuda".
        pytorch_device_name="cuda",
    ),
    DeviceSpec(
        name="cuda",
        is_available=is_cuda_available,
        env_name="CUDA_VISIBLE_DEVICES",
        get_gpu_info_fn=get_nvidia_gpu_info,
        device_count_fn=lambda: torch.cuda.device_count(),
        empty_cache_fn=lambda: torch.cuda.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
    ),
    DeviceSpec(
        name="mps",
        is_available=is_mps_available,
        env_name=None,
        get_gpu_info_fn=lambda: {},
        device_count_fn=lambda: 0,
        empty_cache_fn=_mps_empty_cache,
        preferred_dtype=torch.float16,
    ),
    DeviceSpec(
        name="xpu",
        is_available=is_xpu_available,
        env_name=None,
        get_gpu_info_fn=lambda: {},
        device_count_fn=lambda: torch.xpu.device_count(),
        empty_cache_fn=lambda: torch.xpu.empty_cache(),
        preferred_dtype=torch.bfloat16,
        hf_accelerate=True,
    ),
    DeviceSpec(
        name="npu",
        is_available=is_npu_available,
        env_name="ASCEND_RT_VISIBLE_DEVICES",
        get_gpu_info_fn=get_npu_info,
        device_count_fn=lambda: torch.npu.device_count(),
        empty_cache_fn=lambda: torch.npu.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
    ),
    DeviceSpec(
        name="mlu",
        is_available=is_mlu_available,
        env_name="MLU_VISIBLE_DEVICES",
        get_gpu_info_fn=lambda: {},
        device_count_fn=lambda: torch.mlu.device_count(),
        empty_cache_fn=lambda: torch.mlu.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
    ),
    DeviceSpec(
        name="vacc",
        is_available=is_vacc_available,
        env_name="VACC_VISIBLE_DEVICES",
        get_gpu_info_fn=lambda: {},
        device_count_fn=lambda: torch.vacc.device_count(),
        empty_cache_fn=lambda: torch.vacc.empty_cache(),
        preferred_dtype=torch.float16,
    ),
    DeviceSpec(
        name="musa",
        is_available=is_musa_available,
        env_name="MUSA_VISIBLE_DEVICES",
        get_gpu_info_fn=lambda: {},
        device_count_fn=lambda: torch.musa.device_count(),
        empty_cache_fn=lambda: torch.musa.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
        gpu_count_fn=_musa_gpu_count,
    ),
    DeviceSpec(
        name="gcu",
        is_available=is_gcu_available,
        env_name="TOPS_VISIBLE_DEVICES",
        get_gpu_info_fn=get_gcu_info,
        device_count_fn=lambda: torch.gcu.device_count(),
        empty_cache_fn=lambda: torch.gcu.empty_cache(),
        preferred_dtype=torch.float16,
        hf_accelerate=True,
    ),
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _find_device() -> Optional[DeviceSpec]:
    for spec in DEVICE_REGISTRY:
        if spec.is_available():
            return spec
    return None


def get_available_device() -> DeviceType:
    spec = _find_device()
    if spec is None:
        return "cpu"
    return cast(DeviceType, spec.pytorch_device_name or spec.name)


def is_device_available(device: str) -> bool:
    if device == "cpu":
        return True
    return any(s.name == device and s.is_available() for s in DEVICE_REGISTRY)


def move_model_to_available_device(model):
    device = get_available_device()
    if device == "cpu":
        return model
    return model.to(device)


def get_device_preferred_dtype(device: str) -> Union[torch.dtype, None]:
    if device == "cpu":
        return torch.float32
    for spec in DEVICE_REGISTRY:
        if spec.name == device:
            return spec.preferred_dtype
    return None


def is_hf_accelerate_supported(device: str) -> bool:
    return any(s.name == device and s.hf_accelerate for s in DEVICE_REGISTRY)


def empty_cache():
    for spec in DEVICE_REGISTRY:
        if spec.is_available() and spec.empty_cache_fn:
            spec.empty_cache_fn()


def get_available_device_env_name():
    spec = _find_device()
    if spec is None:
        return None
    return spec.env_name


def gpu_count():
    spec = _find_device()
    if spec is None:
        return 0
    if spec.gpu_count_fn:
        return spec.gpu_count_fn()
    count = spec.device_count_fn()
    if spec.env_name is None:
        return count
    return _count_with_visible_devices(spec.env_name, count)


def get_gpu_info() -> Dict:
    """Return backend device information.

    Optional ``total_memory_mib``, ``used_memory_mib`` and
    ``free_memory_mib`` are measured, normalized memory values. Their
    absence means unknown; legacy counters may have backend-specific units or
    sentinel values. ``device_index`` maps composite device keys to scheduling
    indices when provided by the backend.
    """
    spec = _find_device()
    if spec is None:
        return {}
    return spec.get_gpu_info_fn()


def get_per_process_gpu_memory(*, strict: bool = False) -> Dict[int, Dict[int, int]]:
    """Query per-process GPU memory usage via pynvml.

    Returns ``{pid: {gpu_index: memory_bytes}}``.  The historical default keeps
    returning an empty mapping when NVML is unavailable.  Workers use
    ``strict=True`` so collection failures are distinguishable from a
    successful collection that found no GPU processes.
    """
    result: Dict[int, Dict[int, int]] = {}
    try:
        from pynvml import (
            NVMLError,
            nvmlDeviceGetComputeRunningProcesses,
            nvmlDeviceGetCount,
            nvmlInit,
            nvmlShutdown,
        )
    except ImportError:
        if strict:
            raise
        return result

    initialized = False
    try:
        nvmlInit()
        initialized = True
        device_count = nvmlDeviceGetCount()
        for i in range(device_count):
            try:
                handle = nvml_device_handle(i)
                processes = nvmlDeviceGetComputeRunningProcesses(handle)
            except NVMLError:
                if strict:
                    raise
                continue
            for proc in processes:
                mem = getattr(proc, "usedGpuMemory", None)
                if mem is None:
                    continue
                result.setdefault(proc.pid, {})[i] = mem
    except NVMLError:
        if strict:
            raise
    except Exception:
        if strict:
            raise
    finally:
        if initialized:
            try:
                nvmlShutdown()
            except Exception:
                if strict:
                    logger.warning("Failed to shut down NVML", exc_info=True)

    return result


def get_mac_address():
    """
    Get MAC address (prefer using the network card name, fallback to uuid.getnode() if that fails).

    Returns:
        str: MAC address in uppercase (format "XX:XX:XX:XX:XX:XX"), returns None if retrieval fails.
    """
    try:
        import netifaces

        NIFACE_INSTALLED = True
    except ImportError:
        NIFACE_INSTALLED = False

    if XINFERENCE_INTERFACE_NAME is not None and NIFACE_INSTALLED:
        try:
            addrs = netifaces.ifaddresses(XINFERENCE_INTERFACE_NAME)
            mac = addrs[netifaces.AF_LINK][0]["addr"].upper()
            return mac
        except (ValueError, KeyError, AttributeError):
            pass

    try:
        mac = uuid.getnode()
        mac_str = ":".join(("%012X" % mac)[i : i + 2] for i in range(0, 12, 2))
        return mac_str
    except Exception:
        return None
