.. _user_guide_backends:

========
Backends
========

Xinference supports multiple backends for different models. After the user specifies the model,
xinference will automatically select the appropriate backend.

.. raw:: html

   <span id="speculative-decoding"></span>

For speculative decoding methods and launch options, see :ref:`speculative_decoding`.

.. _llama_cpp_backend:

llama.cpp
=========

Xinference now supports `xllamacpp <https://github.com/xorbitsai/xllamacpp>`_ which developed by Xinference team
to run llama.cpp backend.
`llama.cpp` is developed based on the tensor library `ggml`, supporting inference of
the LLaMA series models and their variants.

.. warning::

    Since Xinference v1.5.0,
    ``xllamacpp`` becomes default option for llama.cpp, and ``llama-cpp-python`` is deprecated.
    Since Xinference v1.6.0, ``llama-cpp-python`` has been removed.

Automatic GPU wheel selection
-----------------------------

.. versionadded:: 3.0

When per-model virtual environments are enabled and a usable NVIDIA GPU is
present, Xinference automatically installs the ``xllamacpp`` wheel matching
the detected CUDA line. CUDA 12.8 and later in the 12.x line use the ``cu128``
wheel index, while CUDA 13.x uses the ``cu132`` wheel index. CPU-only hosts and
unsupported CUDA versions keep the default CPU wheel from PyPI. No separate
``xllamacpp`` GPU installation command is required for this launch path.


For all configurable llama.cpp parameters, please refer to the definition of the ``common_params`` structure in ``llama.cpp`` `common.h <https://github.com/ggml-org/llama.cpp/blob/master/common/common.h>`_

There may be some nested parameters. For example, ``sampling.top_k``. Just use the ``.`` to separate nested parameters.

Here is an example of setting nested sampling parameters in WebUI:

.. raw:: html

    <img class="align-center" alt="actor" src="../_static/xllamacpp_param.png" style="background-color: transparent", width="95%">

Auto NGL
-------------

.. versionadded:: v1.6.1
    Auto GPU layers estimation is enabled since v1.6.1 when ``n-gpu-layers`` is not specified (default is -1).

With ``xllamacpp`` v2026.11.12361 and later, Xinference uses native llama.cpp GPU memory fitting. Leave ``n_gpu_layers=-1``, ``fit_params=True`` and ``tensor_split`` at its default to enable automatic placement and startup retries after recoverable GPU allocation failures. Explicit layer counts and fitting settings are preserved. Use ``n_gpu_layers=0`` for CPU inference.

Legacy ``xllamacpp`` versions continue to use the Python GPU layer estimator, based on Ollama. If estimation fails, Xinference attempts to offload all layers to the GPU. Memory estimates can still result in out-of-memory errors.


Common Issues
-------------

- **Server error: {'code': 500, 'message': 'failed to process image', 'type': 'server_error'}**

  The error logs from server:

  .. code-block::

    encoding image or slice...
    slot update_slots: id  0 | task 0 | kv cache rm [10, end)
    srv  process_chun: processing image...
    ggml_metal_graph_compute: command buffer 0 failed with status 5
    error: Internal Error (0000000e:Internal Error)
    clip_image_batch_encode: ggml_backend_sched_graph_compute failed with error -1
    failed to encode image
    srv  process_chun: image processed in 2288 ms
    mtmd_helper_eval failed with status 1
    slot update_slots: id  0 | task 0 | failed to process image, res = 1

  This could be caused by running out of memory. You can try reducing memory usage by decreasing ``n_ctx``.

- **Server error: {'code': 400, 'message': 'the request exceeds the available context size. try increasing the context size or enable context shift', 'type': 'invalid_request_error'}**

  If you are using the multimodal feature, the ``ctx_shift`` is disabled by default. Please increase the context size by
  either increasing ``n_ctx`` or reducing ``n_parallel``.

- **Server error: {'code': 500, 'message': 'Input prompt is too big compared to KV size. Please try increasing KV size.', 'type': 'server_error'}**

  The error logs from server:

  .. code-block::

    ggml_metal_graph_compute: command buffer 1 failed with status 5
    error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)
    graph_compute: ggml_backend_sched_graph_compute_async failed with error -1
    llama_decode: failed to decode, ret = -3
    srv  update_slots: failed to decode the batch: KV cache is full - try increasing it via the context size, i = 0, n_batch = 2048, ret = -3

  This could be caused by the KV cache allocation failure. You can try to reduce the context size by either reducing
  ``n_ctx`` or increasing ``n_parallel``, or loading a partial model onto the GPU by adjusting ``n_gpu_layers``. Be aware
  that if you are handling inference requests serially, increasing ``n_parallel`` can't improve the latency or throughput.

transformers
============
Transformers supports the inference of most state-of-art models. It is the default backend for models in PyTorch format.

.. _vllm_backend:

vLLM
====
vLLM is a fast and easy-to-use library for LLM inference and serving.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with PagedAttention
- Continuous batching of incoming requests
- Optimized CUDA kernels

When the following conditions are met, Xinference will choose vLLM as the inference engine:

- The model format is ``pytorch``, ``gptq``, ``awq``, ``fp4``, ``fp8`` or ``bnb``.
- When the model format is ``pytorch``, the quantization is ``none``.
- When the model format is ``awq``, the quantization is ``Int4``.
- When the model format is ``gptq``, the quantization is ``Int3``, ``Int4`` or ``Int8``.
- The system is Linux and has at least one CUDA device
- The model family (for custom models) / model name (for builtin models) is within the list of models supported by vLLM

Currently, supported model includes:

.. vllm_start

- ``code-llama``, ``code-llama-instruct``, ``code-llama-python``, ``deepseek``, ``deepseek-chat``, ``deepseek-coder``, ``deepseek-coder-instruct``, ``deepseek-r1-distill-llama``, ``HuatuoGPT-o1-LLaMA-3.1``, ``llama-2``, ``llama-2-chat``, ``llama-3``, ``llama-3-instruct``, ``llama-3.1``, ``llama-3.1-instruct``, ``llama-3.3-instruct``, ``minicpm5-1b``, ``minicpm5-2b``, ``tiny-llama``, ``Yi``, ``Yi-1.5``, ``Yi-1.5-chat``, ``Yi-1.5-chat-16k``, ``Yi-200k``, ``Yi-chat``
- ``codestral-v0.1``, ``mistral-instruct-v0.1``, ``mistral-instruct-v0.2``, ``mistral-instruct-v0.3``, ``mistral-large-instruct``, ``mistral-nemo-instruct``, ``mistral-v0.1``, ``openhermes-2.5``, ``seallm_v2``
- ``Spark-X2.5``, ``Spark-X2.5-Base``
- ``Baichuan-M2``, ``codeqwen1.5``, ``codeqwen1.5-chat``, ``deepseek-r1-distill-qwen``, ``DianJin-R1``, ``fin-r1``, ``HuatuoGPT-o1-Qwen2.5``, ``KAT-V1``, ``marco-o1``, ``qwen1.5-chat``, ``qwen2-instruct``, ``qwen2.5``, ``qwen2.5-coder``, ``qwen2.5-coder-instruct``, ``qwen2.5-instruct``, ``qwen2.5-instruct-1m``, ``qwenLong-l1``, ``QwQ-32B``, ``QwQ-32B-Preview``, ``seallms-v3``, ``skywork-or1``, ``skywork-or1-preview``, ``vibethinker``, ``XiYanSQL-QwenCoder-2504``
- ``llama-3.2-vision``, ``llama-3.2-vision-instruct``
- ``baichuan-2``, ``baichuan-2-chat``
- ``InternLM2ForCausalLM``
- ``qwen-chat``
- ``mixtral-8x22B-instruct-v0.1``, ``mixtral-instruct-v0.1``, ``mixtral-v0.1``
- ``cogagent``
- ``glm-edge-chat``, ``glm4-chat``, ``glm4-chat-1m``
- ``codegeex4``, ``glm-4v``
- ``qwen3.8-max``
- ``seallm_v2.5``
- ``orion-chat``
- ``qwen1.5-moe-chat``, ``qwen2-moe-instruct``
- ``CohereForCausalLM``
- ``deepseek-v2-chat``, ``deepseek-v2-chat-0628``, ``deepseek-v2.5``, ``deepseek-vl2``
- ``deepseek-prover-v2``, ``deepseek-r1``, ``deepseek-r1-0528``, ``deepseek-v3``, ``deepseek-v3-0324``, ``Deepseek-V3.1``, ``moonlight-16b-a3b-instruct``
- ``deepseek-r1-0528-qwen3``, ``qwen3``
- ``minicpm3-4b``
- ``internlm3-instruct``
- ``gemma-3-1b-it``
- ``glm4-0414``
- ``minicpm-2b-dpo-bf16``, ``minicpm-2b-dpo-fp16``, ``minicpm-2b-dpo-fp32``, ``minicpm-2b-sft-bf16``, ``minicpm-2b-sft-fp32``, ``minicpm4``
- ``Ernie4.5``
- ``Qwen3-Coder``, ``Qwen3-Instruct``, ``Qwen3-Thinking``
- ``glm-4.5``, ``GLM-4.6``, ``GLM-4.7``
- ``gpt-oss``
- ``seed-oss``
- ``Qwen3-Next-Instruct``, ``Qwen3-Next-Thinking``
- ``DeepSeek-V3.2``, ``DeepSeek-V3.2-Exp``
- ``MiniMax-M2``, ``MiniMax-M2.5``, ``MiniMax-M2.7``
- ``GLM-4.7-Flash``
- ``glm-5``, ``glm-5.1``, ``glm-5.2``, ``glm-5.3``
- ``DeepSeek-V4-Flash``, ``DeepSeek-V4-Flash-0731``, ``DeepSeek-V4-Pro``
- ``Hy-MT2-1.8B``, ``Hy-MT2-7B``, ``Hy-MT3-1.8B``, ``Hy-MT3-7B``
- ``Hy-MT2-30B-A3B``, ``Hy-MT3-30B-A3B``

.. vllm_end

Besides LLMs, vLLM can also serve embedding models. Model families whose
names start with ``bge``, ``gte``, ``text2vec``, ``m3e``, ``Qwen3``, or
``bce`` can be launched with ``--model-engine vllm`` — see
:ref:`Embeddings <embed>`.

vLLM can also serve as the engine for some text-to-image models
(e.g. ``Qwen-Image``, ``Z-Image-Turbo``) on Linux with NVIDIA GPUs, see
:ref:`image engines <image>`. This requires the vLLM-Omni add-on with a vLLM
of the same major.minor version, e.g.
``pip install 'vllm-omni==0.28.*' 'vllm==0.28.*'``.

.. _lmcache-mp-with-tensor-parallelism:

LMCache MP with tensor and pipeline parallelism
-----------------------------------------------

Install compatible builds of vLLM and LMCache in the model environment. Start
the LMCache MP server on the GPU worker and configure its memory and disk
tiers there.

.. code-block:: bash

   python -m lmcache.v1.multiprocess.server --transport grpc \
       --host 127.0.0.1 --port 5555 --l1-size-gb 8 --eviction-policy LRU

Launch a single vLLM replica with ``kv_transfer_config`` and set
``enable_xavier=False``. An active Xavier deployment manages its own
connector and rejects explicit ``kv_transfer_config``.
The module path selects the connector shipped by LMCache.
Use the model-specific flags and cache settings in the
`LMCache recipes <https://docs.lmcache.ai/recipes/index.html>`_ for hybrid models.

.. code-block:: python

   from xinference.client import Client

   client = Client("http://127.0.0.1:9997")
   client.launch_model(
       model_name="qwen3",
       model_size_in_billions="0_6",
       model_engine="vLLM",
       model_format="pytorch",
       quantization="none",
       replica=1,
       n_gpu=2,
       tensor_parallel_size=2,
       xinference_vllm_executor_backend="native_mp",
       enable_xavier=False,
       enable_virtual_env=False,
       kv_transfer_config={
           "kv_connector": "LMCacheMPConnector",
           "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
           "kv_role": "kv_both",
           "kv_connector_extra_config": {
               "lmcache.mp.host": "grpc://127.0.0.1",
               "lmcache.mp.port": 5555,
           },
       },
   )

The ``native_mp`` executor in this example requires vLLM 0.28 or newer.
Pass ``kv_transfer_config`` as an object in the Python client or REST API, or
as a JSON string using ``--kv_transfer_config`` on the CLI.

To split a supported model across two pipeline stages on the same worker,
set ``tensor_parallel_size=1`` and ``pipeline_parallel_size=2`` in this
example. Both stages connect to the same LMCache MP server. Xavier V1
requires ``pipeline_parallel_size=1``.

.. _sglang_backend:

SGLang
======
`SGLang <https://github.com/sgl-project/sglang>`_ has a high-performance inference runtime with RadixAttention.
It significantly accelerates the execution of complex LLM programs by automatic KV cache reuse across multiple calls.
And it also supports other common techniques like continuous batching and tensor parallelism.

Besides LLMs, SGLang can also serve as the engine for some text-to-image models
(e.g. ``Qwen-Image``, ``Z-Image-Turbo``) on Linux with NVIDIA GPUs, see
:ref:`image engines <image>`. This requires SGLang with diffusion support:
``pip install 'sglang[diffusion]>=0.5.20,<0.6'``.

LMCache MP for SGLang
---------------------

Use a compatible LMCache release and an SGLang build with LMCache unified radix
cache support. Run the LMCache MP server on the GPU worker. Save its endpoint
in a YAML file on that worker and pass the absolute path as
``lmcache_config_file``. Use ``enable_lmcache=True`` for an ordinary replica
with Xavier disabled. Follow the
`SGLang setup in the LMCache guide <https://docs.lmcache.ai/getting_started/quickstart.html>`_
for the server and model cache settings.

.. code-block:: bash

   python -m lmcache.v1.multiprocess.server --host 127.0.0.1 --port 5555 \
       --transport grpc --chunk-size 16 --l1-size-gb 1 --eviction-policy LRU

.. code-block:: yaml

   mp_host: grpc://127.0.0.1
   mp_port: 5555

.. code-block:: python

   from xinference.client import Client

   client = Client("http://127.0.0.1:9997")
   client.launch_model(
       model_name="qwen3",
       model_size_in_billions="0_6",
       model_engine="SGLang",
       model_format="pytorch",
       quantization="none",
       replica=1,
       n_gpu=2,
       tp_size=2,
       enable_xavier=False,
       enable_virtual_env=False,
       enable_lmcache=True,
       enable_cache_report=True,
       page_size=16,
       lmcache_config_file="/path/on/worker/lmcache.yaml",
   )

Keep ``pp_size=1`` with SGLang 0.5.23 and LMCache 0.5.6 or 0.5.8. With two
pipeline stages, generation can stall while the connector waits for a
pipeline collective. Xavier shared caching also requires ``pp_size=1``.

.. _mlx_backend:

MLX
===
`MLX <https://github.com/ml-explore/mlx-examples/tree/main/llms>`_ provides efficient runtime
to run LLM on Apple silicon. It's recommended to use for Mac users when running on Apple silicon
if the model has MLX format support.

MLX can also serve supported audio models on Apple silicon. Whisper models,
``F5-TTS``, and ``Kokoro-82M`` expose it through ``--model-engine MLX``; see
:ref:`Audio engines <audio>`.



To use LMCache with MLX, enable Xavier and run the LMCache storage actor on a
Linux supervisor. Each ordinary replica runs on one Metal worker. See
:ref:`user_guide_vllm_enhancement` for storage settings.

.. _trt_llm_backend:

TRT-LLM
========

.. versionadded:: v4.1.0

The TRT-LLM backend uses the Python LLM API inside the model process. It requires Linux, NVIDIA CUDA GPUs and ``tensorrt-llm>=1.2.1,<1.4`` or ``>=1.4.0rc3,<1.5`` for ordinary replicas. Model support retains the TensorRT-LLM 1.2.1 text-architecture baseline, including Qwen2/2.5, Qwen3 (dense, MoE and Next), Llama, Mistral/Mixtral, Gemma3, Phi3, DeepSeek, GLM MoE, MiniMax M2, GPT-OSS, Hunyuan, EXAONE, Nemotron, SeedOSS and Starcoder2. Fine-tuned and custom models use the same architecture matching.

The default extra pins ``tensorrt-llm==1.2.1``. Newer versions require an explicit installation override. Version 1.3 pre-releases, such as ``tensorrt-llm==1.3.0rc24``, require an explicit installation choice. Xavier shared caching and both P/D backends accept 1.2.1 or ``>=1.3.0rc24,<1.4``; ordinary Xavier replicas also accept ``>=1.4.0rc3,<1.5``. The 1.3 integration, including P/D, is experimental and has not been GPU-validated; 1.2.1 remains the validated baseline. Request priority requires a native priority API; older versions reject an explicitly supplied ``priority``. See :doc:`client_api`.

Ordinary replicas accept ``pytorch``, ``fp8`` and ``fp4`` checkpoints, with quantization inferred from the checkpoint configuration. This includes compatible ModelOpt exports and native FP8 block-scaled or MXFP4 weights. Use ModelOpt exports for AWQ; generic Hugging Face AWQ/GPTQ, bitsandbytes, GGUF and MLX checkpoint formats are not supported by this PyTorch loader. TRT validates the checkpoint recipe and GPU kernel requirements at startup. Ordinary replicas accept ``dtype="auto"``, ``"float16"`` or ``"bfloat16"``. With ``tensorrt-llm>=1.4.0rc3,<1.5``, ``tensor_parallel_size`` defaults to the number of GPUs allocated to the replica, and TRT starts one MPI worker per rank; older versions require TP=1. PP=CP=1 always applies. Shared caching and P/D have the additional constraints below.

The example launches two independent replicas with a shared 512 MiB Xavier CPU cache. Each replica uses one GPU. Install TRT-LLM in a compatible CUDA environment and set ``enable_virtual_env=False``, or use a per-model virtual environment with matching dependencies. With TP=1, TRT's worker runs directly in the Xinference model process. Qwen3 weights and KV pages use BF16.

.. code-block:: python

   from xinference.client import Client

   client = Client("http://localhost:9997")
   client.launch_model(
       model_uid="qwen-trt",
       model_name="qwen3",
       model_size_in_billions="0_6",
       model_format="pytorch",
       model_engine="TRT-LLM",
       quantization="none",
       replica=2,
       n_gpu=1,
       context_length=4096,
       enable_virtual_env=False,
       enable_xavier=True,
       xavier_cache_bytes=512 * 1024**2,
   )

Xavier publishes complete 64-token BF16 KV pages and restores matching prefixes in another replica. Partial pages and the final prompt token are computed locally. The shared cache uses bounded storage and LRU eviction; :ref:`xavier-trt-llm` describes how pages are transferred.

Same-engine P/D requires TP=PP=CP=1. Shared caching also accepts TP>1 with ``tensorrt-llm>=1.4.0rc3,<1.5``; see :ref:`xavier-trt-llm`. Both require BF16 weights and KV, and disabled chunked prefill and overlap scheduling. Quantization, hybrid attention, multimodal input, LoRA, speculative decoding and ``cache_salt`` are not supported in these configurations. Ordinary replicas support :ref:`speculative_decoding` with NGram or Draft/Target. For supported cross-engine P/D combinations, see :ref:`user_guide_pd_separation`.

For same-engine P/D, set explicit prefill/decode roles in ``replica_config`` as described in :ref:`user_guide_pd_separation`. The default ``transfer_backend_type="xavier"`` uses NIXL to transfer KV pages directly between GPUs. Set ``transfer_backend_type="nixl"`` for TRT's native context/generation protocol and NIXL transport; do not also set ``enable_xavier=True``. Both paths support generation, chat, streaming and cancellation through the same Xinference API.

The shared cache actor reports ``imported_pages`` after copies into the destination KV pool complete. Use this counter to verify cross-instance imports. Measure latency and throughput for your workload; transfer costs can exceed the saved prefill computation.


LMCache MP for TRT-LLM
----------------------

Use a TensorRT-LLM build with the ``lmcache-mp`` connector preset and a
compatible LMCache release. The TP=2 example also requires
``tensorrt-llm>=1.4.0rc3,<1.5``. Run the LMCache MP server on the GPU worker
and set ``PYTHONHASHSEED=0`` for both the server and the model environment.
See the `LMCache TRT-LLM guide <https://docs.lmcache.ai/integrations/tensorrt_llm.html>`_
for install and server settings.

For LMCache 0.5.6, set ``use_kv_cache_manager_v2=False`` in ``kv_cache_config``.
The V1 KV cache manager allocates memory that the MP connector can share via
CUDA IPC.

Use an LMCache server build with the TRT-LLM cross-layer KV layout fix.
Unpatched LMCache 0.5.6 and 0.5.8 fail during KV pool registration.

Pass ``kv_connector_config`` as an object in the Python client or REST API,
or as a JSON string using ``--kv_connector_config`` on the CLI. Use an
ordinary replica with Xavier disabled.

.. code-block:: bash

   PYTHONHASHSEED=0 python -m lmcache.v1.multiprocess.server \
       --host 127.0.0.1 --port 5555 --transport grpc --chunk-size 64 \
       --l1-size-gb 1 --eviction-policy LRU

.. code-block:: python

   from xinference.client import Client

   client = Client("http://127.0.0.1:9997")
   client.launch_model(
       model_name="qwen3",
       model_size_in_billions="0_6",
       model_engine="TRT-LLM",
       model_format="pytorch",
       quantization="none",
       replica=1,
       n_gpu=2,
       tensor_parallel_size=2,
       enable_xavier=False,
       enable_virtual_env=False,
       envs={"PYTHONHASHSEED": "0"},
       kv_cache_config={
           "enable_block_reuse": True,
           "use_kv_cache_manager_v2": False,
       },
       kv_connector_config={
           "connector": "lmcache-mp",
           "server_url": "grpc://127.0.0.1:5555",
       },
   )

.. _strata_backend:

Strata
======

.. versionadded:: v5.1.0

Strata can keep some of the expert weights of
:ref:`Qwen4-35B-A3B <models_llm_qwen4-35b-a3b>` in system RAM when the model
does not fit in GPU memory. See :ref:`launch_recommendations` for how
Xinference checks both memory budgets.

With model virtual environments enabled (the default), launch the built-in
model directly. Xinference installs :ref:`Strata Terminal <installation_strata>`
in the model's virtual environment on the worker if needed.

.. code-block:: bash

   xinference launch --model-engine Strata --model-name qwen4-35b-a3b \
       --size-in-billions 35 --model-format strata --quantization Compact

Automatic setup supports text on Apple Silicon with Metal or on a single
CUDA or HIP GPU per replica. It disables multi-token prediction (MTP).

For the GGUF build, replace ``Compact`` with ``UD-Q4_K_XL`` and keep
``--model-format strata``. Xinference reuses a matching Strata run config.
If none exists, Strata downloads missing files on the worker and creates
the config at launch. Requesting a recommendation downloads nothing.

Use the returned model UID with ``/v1/chat/completions``. Xinference manages
one local Strata server per replica. Strata handles batching and keeps its
KV cache local. Xavier cache sharing and prefill/decode disaggregation are
unavailable.

To use only preconfigured models, set ``XINFERENCE_STRATA_PROFILE_DIR`` to
an absolute directory on the worker before starting it. This disables
automatic setup. The directory must contain the run config listed for the
selected build. See :ref:`custom_strata` for custom registrations.
