"""Opt-in Triton diagnostics for the language-model worker.

The Flash language model on PyTorch runs its gated delta rule, its short convolution and its
attention through Triton kernels. When one of them looks slow, or when a platform question is
"is Triton really being used here?", Triton can report what it does, but only if its
environment variables are set before the first kernel is compiled. ``install`` sets them in
the worker process, from a switch of this project's own, so a run needs no special shell.
"""

import os


#: Print Triton's autotuning, and force it to measure instead of reading fla's saved configs.
DEBUG = "ACEMUSIC_TRITON_DEBUG"
#: Recompile every kernel, so autotuning runs even with a warm ``TRITON_CACHE_DIR``.
COMPILE = "ACEMUSIC_TRITON_COMPILE"
#: A directory that receives the generated TTIR, LLIR and GPU binaries.
DUMP = "ACEMUSIC_TRITON_DUMP"


def install():
    """Apply the switches named in the environment; do nothing when ``DEBUG`` is unset.

    ``TRITON_PRINT_AUTOTUNING`` prints one block per autotuned kernel: every configuration
    it tried and the best one it chose. flash-linear-attention ships tuned configurations per
    GPU and reads them when ``FLA_CACHE_MODE`` allows it, which would hide Triton's own
    autotune; the switch asks for ``disabled`` so the measurement happens in this run.
    """
    if os.environ.get(DEBUG) != "1":
        return
    os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "1")
    os.environ.setdefault("FLA_CACHE_MODE", "disabled")
    if os.environ.get(COMPILE) == "1":
        os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")
    directory = os.environ.get(DUMP)
    if directory:
        os.makedirs(directory, exist_ok=True)
        os.environ.setdefault("TRITON_KERNEL_DUMP", "1")
        os.environ.setdefault("TRITON_DUMP_DIR", directory)
