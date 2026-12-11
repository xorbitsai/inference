.. _models_builtin_ideogram-4.6-dev:

================
Ideogram-4.6-dev
================

- **Model Name:** Ideogram-4.6-dev
- **Model Family:** ideogram46
- **Abilities:** text2image, image2image
- **Available ControlNet:** None

Specifications
^^^^^^^^^^^^^^

- **Model ID:** ideogram-ai/Ideogram-4.6-dev

Execute the following command to launch the model::

   xinference launch --model-name Ideogram-4.6-dev --model-type image --enable-virtual-env

Checkpoints
^^^^^^^^^^^

BF16 is the default and uses the upstream Diffusers ``Ideogram46Pipeline``
backported into Xinference on top of the PyPI release ``diffusers==0.43.0``.
FP8 and NF4 use the official Ideogram loader bundled with Xinference.
NF4 requires a CUDA or ROCm GPU. All three use the ``diffusers`` launch
engine and are cached separately by hub and checkpoint.

- **BF16**: ``ideogram-ai/Ideogram-4.6-dev``
- **FP8**: ``ideogram-ai/Ideogram-4.6-dev-fp8``
- **NF4**: ``ideogram-ai/Ideogram-4.6-dev-nf4``

All checkpoint IDs are available on Hugging Face at ``main`` and on
ModelScope at ``master``. Select a checkpoint with ``--quantization`` and
optionally a download source with ``--download_hub``::

   xinference launch --model-name Ideogram-4.6-dev --model-type image \
       --model-engine diffusers --quantization FP8 --download_hub modelscope \
       --enable-virtual-env

Send prompts to ``POST /v1/images/generations``. Send a prompt and one or more
reference images to ``POST /v1/images/edits``. The model receives the images in
multipart upload order. Inference defaults to 12 steps without classifier-free
guidance. When supplying ``size``, each side must be a multiple of 16 and between
256 and 8192 pixels. The pixel count cannot exceed 4096² and the larger side
cannot exceed six times the smaller side. In editing, omit ``size`` to preserve
the first reference image's dimensions. Reference images share the official
budget of 20,480 reference tokens per request.

The separate `ComfyUI weights <https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy>`_
and `prompt enhancer <https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-prompt-enhancer>`_
are optional upstream downloads. Xinference uses the selected checkpoint repo.
