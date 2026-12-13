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

Set ``XINFERENCE_TRUST_REMOTE_CODE=1`` on the worker to load the Qwen4 tokenizer
shipped with the checkpoint.

Keep the model virtual environment enabled (``--enable-virtual-env`` on the CLI).
For vLLM, Xinference installs a pinned Qwen4-enabled nightly wheel from the
vLLM wheel repository. This installation requires network access, Python 3.11
or newer, and Linux with an NVIDIA GPU and a driver compatible with CUDA 13.2.

For SGLang, Xinference's model virtual environment uses the upstream Qwen4
source build and requires Python 3.11 or newer.

For llama.cpp, Xinference installs ``xllamacpp>=2026.12.13007`` and downloads
the split GGUF from ``ggml-org/Qwen4-35B-A3B-GGUF`` on ModelScope. Select
``mmproj-Qwen4-35B-A3B-Q8_0.gguf`` as the multimodal projector for image inputs.
Set the download hub to ``modelscope`` when launching the model.

Through Xinference, vLLM accepts text, images and video, and SGLang accepts
text and images. Both accept ``reasoning_effort`` values ``off``, ``low``,
``high`` and ``xhigh``. The model defaults to ``high`` with thinking enabled.
Use ``--enable-thinking`` when launching from the CLI.

On Apple Silicon, Xinference installs ``mlx-vlm>=0.8.3`` in the model virtual
environment for text and image inputs with the ``oQ4e`` checkpoint. Set
``XINFERENCE_MODEL_SRC=modelscope`` on the worker to download the checkpoint.

Strata
^^^^^^

Prepare the ``UD-Q4_K_XL`` GGUF or ``Compact`` package with Strata on the worker.
Stop the Strata instance used for preparation before launching the model in Xinference.
Before starting Xinference, set ``XINFERENCE_STRATA_PROFILE_DIR`` to the absolute directory
containing the generated run config. The built-in model name
``qwen4-35b-a3b`` can then be launched directly with the Strata engine.

Set the run config's ``model_name`` to ``qwen4-35b-a3b-ud-q4_k_xl`` or
``qwen4-35b-a3b-compact`` to match the installed variant.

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


Model Spec 3 (mlx, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** mlx
- **Model Size (in billions):** 35
- **Quantizations:** oQ4e
- **Engines**: MLX
- **Model ID:** mlx-community/Qwen4-35B-A3B-oQ4e-mtp
- **Model Hubs**:  `ModelScope <https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name qwen4-35b-a3b --size-in-billions 35 --model-format mlx --quantization ${quantization}


Model Spec 4 (ggufv2, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** ggufv2
- **Model Size (in billions):** 35
- **Quantizations:** Q2_K, Q4_K_M, Q8_0
- **Engines**: llama.cpp
- **Model ID:** ggml-org/Qwen4-35B-A3B-GGUF
- **Model Hubs**:  `ModelScope <https://modelscope.cn/models/ggml-org/Qwen4-35B-A3B-GGUF>`__

Execute the following command to launch the model, remember to replace ``${quantization}`` with your
chosen quantization method from the options listed above::

   xinference launch --model-engine ${engine} --model-name qwen4-35b-a3b --size-in-billions 35 --model-format ggufv2 --quantization ${quantization} --download_hub modelscope


Model Spec 5 (strata, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** strata
- **Model Size (in billions):** 35
- **Quantizations:** UD-Q4_K_XL
- **Engines**: Strata
- **Strata run config:** ``strata-qwen4-35b-a3b-ud-q4_k_xl.json``

.. code-block:: bash

   xinference launch --model-engine Strata --model-name qwen4-35b-a3b --quantization UD-Q4_K_XL



Model Spec 6 (strata, 35 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** strata
- **Model Size (in billions):** 35
- **Quantizations:** Compact
- **Engines**: Strata
- **Strata run config:** ``strata-qwen4-35b-a3b-compact.json``

.. code-block:: bash

   xinference launch --model-engine Strata --model-name qwen4-35b-a3b --quantization Compact
