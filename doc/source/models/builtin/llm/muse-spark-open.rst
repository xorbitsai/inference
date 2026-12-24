.. _models_llm_muse-spark-open:

========================================
Muse-Spark-Open
========================================

- **Context Length:** 1048576
- **Model Name:** Muse-Spark-Open
- **Languages:** en
- **Abilities:** chat, vision, reasoning, hybrid, tools
- **Description:** Meta Muse Spark Open is a multimodal mixture-of-experts model with 816B total and 42B active parameters.


Runtime requirements
^^^^^^^^^^^^^^^^^^^^

Use vLLM >= 0.33.0 with Python >= 3.11 or SGLang >= 0.5.23. The SGLang 0.5.23 Linux wheels support CPython 3.11, 3.12, and 3.13.
For gated Hugging Face downloads, request access to the checkpoint and authenticate on the worker.
Check the `deployment recipes <https://huggingface.co/blog/meta-muse-spark-open>`__ for GPU memory and parallelism requirements before downloading.

For OpenAI requests, ``tool_choice`` supports only ``auto`` and ``none``. Active tools cannot use the reserved message channel names ``self``, ``user``, or ``commentary``.

For Anthropic requests with structured JSON output or a forced tool choice, omit ``thinking`` or set ``thinking.type`` to ``"disabled"``. Muse does not support adaptive or manual thinking with these options.


Specifications
^^^^^^^^^^^^^^


Model Spec 1 (pytorch, 816 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** pytorch
- **Model Size (in billions):** 816
- **Quantizations:** none
- **Engines**: vLLM, SGLang
- **Model ID:** meta-models/Muse-Spark-Open-816B-A42B
- **Model Hubs**:  `Hugging Face <https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B>`__, `ModelScope <https://modelscope.cn/models/meta-models/Muse-Spark-Open-816B-A42B>`__

For SGLang, expert parallelism (EP) must equal tensor parallelism (TP), and both must be positive divisors of 256. Xinference defaults EP to TP.
Use GPUs with enough memory for the checkpoint and KV cache. Adjust the worker and GPU counts together with TP and EP::

   xinference launch --model-engine SGLang --model-name Muse-Spark-Open --size-in-billions 816 --model-format pytorch --quantization none --n-worker 2 --n-gpu 8 --tp_size 16 --ep_size 16


Model Spec 2 (fp4, 816 Billion)
++++++++++++++++++++++++++++++++++++++++

- **Model Format:** fp4
- **Model Size (in billions):** 816
- **Quantizations:** FP4
- **Engines**: vLLM, SGLang
- **Model ID:** meta-models/Muse-Spark-Open-816B-A42B-NVFP4
- **Model Hubs**:  `Hugging Face <https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4>`__, `ModelScope <https://modelscope.cn/models/meta-models/Muse-Spark-Open-816B-A42B-NVFP4>`__

For SGLang, expert parallelism (EP) must equal tensor parallelism (TP), and both must be positive divisors of 256. Xinference defaults EP to TP.
Use GPUs with enough memory for the checkpoint and KV cache. Adjust the worker and GPU counts together with TP and EP::

   xinference launch --model-engine SGLang --model-name Muse-Spark-Open --size-in-billions 816 --model-format fp4 --quantization FP4 --n-worker 1 --n-gpu 8 --tp_size 8 --ep_size 8

On Blackwell GPUs (SM100+), you can append ``--moe_runner_backend flashinfer_trtllm`` for NVFP4. On Hopper, omit this flag and let SGLang select the backend.
