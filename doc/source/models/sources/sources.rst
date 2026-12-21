.. _models_download:

================
Download Sources
================

Xinference supports downloading various models from different sources.

Automatic Detection
^^^^^^^^^^^^^^^^^^^

Automatic selection checks Hugging Face offline mode first. When
``HF_HUB_OFFLINE=1`` or ``TRANSFORMERS_OFFLINE=1`` is set, the Worker uses the
local Hugging Face cache. Otherwise, if the selected MLX LLM checkpoint is
registered on exactly one hub, the Worker uses that hub.

For the remaining automatic selections, Xinference probes whether the Hugging
Face endpoint is reachable (mirrors set via ``HF_ENDPOINT`` are honored).
If requests would use a proxy, Xinference selects ModelScope without probing
to avoid routing large downloads through the proxy. The default HTTPS endpoint
uses ``HTTPS_PROXY`` or ``ALL_PROXY``. For an HTTP ``HF_ENDPOINT``,
``HTTP_PROXY`` applies. ``NO_PROXY`` exclusions are probed directly. An HTTP
error response counts as unreachable. The result is cached per process.
Set ``XINFERENCE_HUB_DETECT_TIMEOUT`` to change the probe timeout from its
default of 3 seconds.

You can also request the detection explicitly by passing ``--download_hub auto`` when
launching a model, or setting ``XINFERENCE_MODEL_SRC=auto``.

To pin a download source instead of relying on detection, set ``XINFERENCE_MODEL_SRC``
to ``huggingface`` or ``modelscope``, or pass ``--download_hub`` when launching a model.
An explicit ``huggingface`` selection bypasses automatic proxy avoidance; the per-launch
option takes precedence over the service-level environment variable.

HuggingFace
^^^^^^^^^^^^^^
Xinference downloads the required models from the official `Hugging Face model repository <https://huggingface.co/models>`_ when it is reachable.

.. note::
   If you have trouble connecting to Huggingface, you can use a mirror website to download with setting the environment variable ``HF_ENDPOINT=https://hf-mirror.com``.


ModelScope
^^^^^^^^^^^^^^

During connectivity detection, Xinference falls back to
`ModelScope <https://modelscope.cn/models>`_ if the Hugging Face endpoint would
use a proxy or is unreachable.

You can also force this by manually setting an environment variable ``XINFERENCE_MODEL_SRC=modelscope``.

Please check the detail page of a model to confirm whether the model supports downloading from ModelScope.
If a model spec supports downloading from ModelScope, the "Model Hubs" section in the spec information will
include "ModelScope".
