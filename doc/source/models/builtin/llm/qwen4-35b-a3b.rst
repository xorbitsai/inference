.. _models_llm_qwen4-35b-a3b:

========================================
qwen4-35b-a3b
========================================

- **Context Length:** 1048576
- **Model Name:** qwen4-35b-a3b
- **Languages:** en, zh
- **Abilities:** chat, vision, tools, reasoning, hybrid
- **Description:** Qwen4-35B-A3B is a multimodal mixture-of-experts model with 35B main-model parameters, 3B active per token, a 20B n-gram embedding table, and a 2B multi-token prediction module. It supports tool calling and configurable reasoning.



Runtime requirements
^^^^^^^^^^^^^^^^^^^^

Xinference sets ``XINFERENCE_TRUST_REMOTE_CODE=1`` by default for built-in
MLX checkpoints that ship the native Qwen4 tokenizer. For a custom MLX
checkpoint that uses the native tokenizer, set it in the launch environment
or on the worker. For vLLM and SGLang, set it on the worker.

Keep the model virtual environment enabled (``--enable-virtual-env`` on the CLI).
For vLLM, Xinference installs a pinned Qwen4-enabled nightly wheel from the
vLLM wheel repository. This installation requires network access, Python 3.11
or newer, and Linux with an NVIDIA GPU and a driver compatible with CUDA 13.2.

For SGLang, Xinference's model virtual environment uses the upstream Qwen4
source build and requires Python 3.11 or newer.

For llama.cpp, Xinference installs ``xllamacpp>=2026.12.13007`` and downloads
the split GGUF from ``ggml-org/Qwen4-35B-A3B-GGUF`` on Hugging Face or
ModelScope, whichever download hub is selected. Select
``mmproj-Qwen4-35B-A3B-Q8_0.gguf`` as the multimodal projector for image inputs.

Through Xinference, vLLM accepts text, images and video, and SGLang accepts
text and images. Both accept ``reasoning_effort`` values ``off``, ``low``,
``high`` and ``xhigh``. The model defaults to ``high`` with thinking enabled.
Use ``--enable-thinking`` when launching from the CLI.

On Apple Silicon, Xinference installs ``mlx-vlm>=0.8.5`` in the model virtual
environment. The ``-text`` checkpoints accept text only. The listed
checkpoints are available on both Hugging Face and ModelScope. The oQh
checkpoints require the oMLX runtime.

.. list-table::
   :header-rows: 1

   * - Quantization
     - Model hubs
   * - ``oQ4e``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp>`__
   * - ``oQ3e``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ3e-mtp>`__
   * - ``oQ5e``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ5e-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ5e-mtp>`__
   * - ``oQ6e``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp>`__
   * - ``oQ8e``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ8e-mtp>`__
   * - ``affine8``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-affine8-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-affine8-mtp>`__
   * - ``3bit``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-3bit>`__
   * - ``4bit``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-4bit>`__
   * - ``6bit``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-6bit>`__
   * - ``8bit``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-8bit>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-8bit>`__
   * - ``3bit-text``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-3bit-text>`__
   * - ``4bit-text``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-4bit-text>`__
   * - ``6bit-text``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit-text>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-6bit-text>`__
   * - ``oQ2.5e``
     - `Hugging Face <https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp>`__, `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp>`__

.. code-block:: bash

   xinference launch --model-engine MLX --model-name qwen4-35b-a3b --size-in-billions 35 --model-format mlx --quantization 4bit

Strata
^^^^^^

.. versionadded:: v5.1.0

Choose ``Compact`` or ``UD-Q4_K_XL``. Follow the
:ref:`Strata launch example <strata_backend>`. Xinference creates the
configuration file automatically.

If you supply your own run config, use the filename listed below and set
``model_name`` to ``qwen4-35b-a3b-compact`` or ``qwen4-35b-a3b-ud-q4_k_xl``
to match the build. Stop any Strata server using the model before launch.

The run config controls the context window and image input. On Apple Silicon,
Strata prepares a GGUF representation of the dense weights for the ``Compact``
package.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 35
- **Quantizations:** none
- **Engines**: vLLM, SGLang
- **Model ID:** Qwen/Qwen4-35B-A3B
- **Model Hubs**:  `Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B>`__, `ModelScope <https://modelscope.cn/models/Qwen/Qwen4-35B-A3B>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name qwen4-35b-a3b --size-in-billions 35 --model-format pytorch --quantization ${quantization}


Model Spec 2 (fp8, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp8
- **Model Size (in billions):** 35
- **Quantizations:** FP8
- **Engines**: vLLM, SGLang
- **Model ID:** Qwen/Qwen4-35B-A3B-FP8
- **Model Hubs**:  `Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>`__, `ModelScope <https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name qwen4-35b-a3b --size-in-billions 35 --model-format fp8 --quantization ${quantization}


Model Spec 3 (ggufv2, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** ggufv2
- **Model Size (in billions):** 35
- **Quantizations:** Q2_K, Q4_K_M, Q8_0
- **Engines**: llama.cpp
- **Model ID:** ggml-org/Qwen4-35B-A3B-GGUF
- **Model Hubs**:  `Hugging Face <https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF>`__, `ModelScope <https://modelscope.cn/models/ggml-org/Qwen4-35B-A3B-GGUF>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name qwen4-35b-a3b --size-in-billions 35 --model-format ggufv2 --quantization ${quantization}


Model Spec 4 (strata, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** strata
- **Model Size (in billions):** 35
- **Quantizations:** UD-Q4_K_XL
- **Engines**: Strata
- **Strata run config:** ``strata-qwen4-35b-a3b-ud-q4_k_xl.json``

.. code-block:: bash

   xinference launch --model-engine Strata --model-name qwen4-35b-a3b --quantization UD-Q4_K_XL



Model Spec 5 (strata, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** strata
- **Model Size (in billions):** 35
- **Quantizations:** Compact
- **Engines**: Strata
- **Strata run config:** ``strata-qwen4-35b-a3b-compact.json``

.. code-block:: bash

   xinference launch --model-engine Strata --model-name qwen4-35b-a3b --quantization Compact
