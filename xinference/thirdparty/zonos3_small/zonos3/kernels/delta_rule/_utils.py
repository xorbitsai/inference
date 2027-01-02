# SPDX-License-Identifier: Apache-2.0
# Vendored from flashinfer 0.7.0.post1: flashinfer/utils.py (get_device_properties, get_device_sm_count,
# _get_cache_buf); changes: only these three helpers kept.

import functools
from typing import Dict, List, Tuple

import torch

_cache_buf: Dict[Tuple[str, torch.device], torch.Tensor] = {}
_cache_buf_retired: List[torch.Tensor] = []


def _get_cache_buf(
    name: str, num_bytes: int, device: torch.device, zero_init: bool = False
) -> torch.Tensor:
    """Return the process-wide ``name`` scratch buffer, grown to ``num_bytes``."""
    key = (name, device)
    buf = _cache_buf.get(key)
    if buf is None or buf.size(0) < num_bytes:
        if buf is not None:
            _cache_buf_retired.append(buf)
        if zero_init:
            buf = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
        else:
            buf = torch.empty(num_bytes, dtype=torch.uint8, device=device)
        _cache_buf[key] = buf
    return buf


@functools.cache
def get_device_properties(device: torch.device):
    return torch.cuda.get_device_properties(device)


def get_device_sm_count(device: torch.device) -> int:
    return get_device_properties(device).multi_processor_count
