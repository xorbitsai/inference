"""PyTorch audio inference and the native vLLM music worker.

Moore Threads GPUs reach this project through two different routes, and they must not mix:

* the audio worker (``worker.py``) and the portable runtimes (``lm_transformers.py``,
  ``lm_nanovllm.py``) are plain PyTorch programs, so they call
  :func:`acemusic.host.accelerator.enable_gpu_compatibility` at the top of their own module,
  before the first ``import torch``;
* the vLLM worker (``lm.py``) does not. vLLM's MUSA build (``vllm_musa``) activates the
  device itself, and importing ``torchada`` here first would hand the engine a ``torch.cuda``
  that reports an available CUDA device, which is not what its platform plugin expects.

Each entry point is therefore responsible for its own bootstrap; this package deliberately
does nothing on import.
"""
