"""Optional torch.compile for the DiT and the audio decoder on CUDA.

``ACEMUSIC_COMPILE=1`` runs both networks through TorchInductor, which fuses the
element-wise work between the matrix products and convolutions into Triton kernels.
On an RTX 3080 a 768-frame DiT window takes 1.2 s instead of 1.5 s and its decoding
1.1 s instead of 1.6 s (float16 decoder). The audio decoder compiles by default; the DiT
waits for ``ACEMUSIC_COMPILE=1`` because a new sequence length costs a fresh compile.
``ACEMUSIC_COMPILE=0`` turns both off.

The first use of a network compiles it: about a minute each, during the service warmup.
Later starts read TorchInductor's cache (``TORCHINDUCTOR_CACHE_DIR``) and take seconds.
The output is not sample-identical to the uncompiled network.

A network that cannot be compiled (no Triton, an operator the compiler rejects) runs
uncompiled from then on, with one message on stderr.
"""

import os
import sys

import torch

from ...host.accelerator import is_gpu_type


def enabled(device, *, default=False):
    """Read ``ACEMUSIC_COMPILE``; ``default`` is the answer when it is unset."""
    kind = torch.device(device).type
    if not is_gpu_type(kind):
        return False
    setting = os.environ.get("ACEMUSIC_COMPILE")
    if setting is None:
        # TorchInductor's MUSA backend is newer than its CUDA one, so a Moore Threads
        # card keeps the uncompiled network unless ACEMUSIC_COMPILE=1 asks for it.
        return default and kind == "cuda"
    return setting == "1"


class Compiled:
    """Call ``module`` through its compiled form, or directly once compiling has failed.

    The module itself stays where it was: code that moves its parameters between the GPU
    and host memory (low-VRAM mode) keeps working on the original object, and the compiled
    form reads the parameters at every call.
    """

    def __init__(self, module, name, *, dynamic):
        self.module = module
        self.name = name
        # dynamic=True compiles once for every sequence length; False for one fixed shape.
        self.fast = torch.compile(module, dynamic=dynamic)

    def __call__(self, *args, **kwargs):
        if self.fast is None:
            return self.module(*args, **kwargs)
        try:
            return self.fast(*args, **kwargs)
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            self.fast = None
            reason = str(error).strip().splitlines()[0][:300] if str(error).strip() else type(error).__name__
            print(
                f"ACEMUSIC_COMPILE: the {self.name} runs uncompiled ({type(error).__name__}: {reason})",
                file=sys.stderr,
                flush=True,
            )
            return self.module(*args, **kwargs)
