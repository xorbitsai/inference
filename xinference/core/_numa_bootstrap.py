"""Xoscar preload hook for a model or rank local to one NUMA node."""

import os

from .numa import bind_model_to_node

_node = os.environ.pop("_XINFERENCE_NUMA_NODE", None)
if _node is not None:
    bind_model_to_node(int(_node))
