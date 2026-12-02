"""Compatibility hooks for native decision engine workers."""

import logging
import sys
from importlib import import_module

logger = logging.getLogger(__name__)


class DecisionWorkerExtension:
    @staticmethod
    def init_worker_extension(worker) -> None:
        try:
            import_module("flash_attn.ops.triton.rotary")
        except ModuleNotFoundError:
            return
        except ImportError as exc:
            # The model environment can see optional native modules from the
            # parent venv, even when they were built for a different PyTorch.
            # vLLM's rotary operator already falls back when flash_attn is absent.
            if "undefined symbol" not in str(exc):
                raise
            logger.warning("Ignoring incompatible optional FlashAttention: %s", exc)
            sys.modules["flash_attn"] = None  # type: ignore[assignment]
