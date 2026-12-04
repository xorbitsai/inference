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

For vLLM, run the Xinference worker in a Qwen4-enabled vLLM environment, such
as ``vllm/vllm-openai:qwen4``. Install ``qwen-omni-utils`` and ``tiktoken`` in
that environment and add ``--disable-virtual-env`` when launching the model.

For SGLang, Xinference's model virtual environment uses the upstream Qwen4
source build and requires Python 3.11 or newer. If the worker already runs
in ``lmsysorg/sglang:qwen4``, install ``qwen-vl-utils`` and ``tiktoken`` there
and add ``--disable-virtual-env``.

Through Xinference, vLLM accepts text, images and video, and SGLang accepts
text and images. Both accept ``reasoning_effort`` values ``off``, ``low``,
``high`` and ``xhigh``. The model defaults to ``high`` with thinking enabled.
Use ``--enable-thinking`` when launching from the CLI.

On Apple Silicon, MLX uses ``mlx-vlm>=0.8.3`` for text and image inputs with the
``oQ4e`` checkpoint. Set ``XINFERENCE_MODEL_SRC=modelscope`` on the worker to
download the checkpoint. If you disable the model virtual environment, install
``mlx-lm``, ``mlx-vlm>=0.8.3``, ``tiktoken`` and ``xgrammar`` in the worker
environment.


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
