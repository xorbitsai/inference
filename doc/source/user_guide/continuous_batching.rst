.. _user_guide_continuous_batching:

===================
Continuous Batching
===================

Continuous batching, as a means to improve throughput during model serving, has already been implemented in inference engines like ``VLLM``.
Xinference aims to provide this optimization capability when using the transformers engine as well.

Usage
=====

LLM
---
Currently, this feature can be enabled under the following conditions:

* First, set the environment variable ``XINFERENCE_TRANSFORMERS_ENABLE_BATCHING`` to ``1`` when starting xinference. For example:

.. code-block::

    XINFERENCE_TRANSFORMERS_ENABLE_BATCHING=1 xinference-local --log-level debug


.. note::
   Since ``v0.16.0``, this feature is turned on by default and
   is no longer required to set the ``XINFERENCE_TRANSFORMERS_ENABLE_BATCHING`` environment variable.
   This environment variable has been removed.


* Then, ensure that the ``transformers`` engine is selected when launching the model. For example:

.. tabs::

  .. code-tab:: bash shell

    xinference launch -e <endpoint> --model-engine transformers -n qwen1.5-chat -s 4 -f pytorch -q none

  .. code-tab:: bash cURL

    curl -X 'POST' \
      'http://127.0.0.1:9997/v1/models' \
      -H 'accept: application/json' \
      -H 'Content-Type: application/json' \
      -d '{
      "model_engine": "transformers",
      "model_name": "qwen1.5-chat",
      "model_format": "pytorch",
      "size_in_billions": 4,
      "quantization": "none"
    }'

  .. code-tab:: python

    from xinference.client import Client
    client = Client("http://127.0.0.1:9997")
    model_uid = client.launch_model(
      model_engine="transformers",
      model_name="qwen1.5-chat",
      model_format="pytorch",
      model_size_in_billions=4,
      quantization="none"
    )
    print('Model uid: ' + model_uid)


Once this feature is enabled, all requests for LLMs will be managed by continuous batching,
and the average throughput of requests made to a single model will increase.
The usage of the LLM interface remains exactly the same as before, with no differences.

Chunked prefills
----------------

For the ``transformers`` engine, long prompts are split into chunks and
prefilled incrementally: each prefill request advances by one chunk per
scheduler step, bounded by ``prefill_chunk_size`` and by the per-step token
budget.  When only one request is in flight it may use the whole per-step token
budget (``max_num_batched_tokens``), so a single prefill can advance by more
than ``prefill_chunk_size`` tokens; the chunk setting bounds how much of the
budget one request may take while other prefills compete for it.  Requests that
are already decoding keep making progress every step, so a single long prompt
no longer blocks the whole batch.  The KV cache is kept per
request without padding, so device memory scales with the tokens that were
really computed instead of the longest sequence in the batch; the batch cache
used by a forward pass is gathered from those exact caches and padded only
temporarily, under a memory budget.  As a result, contexts that would otherwise
need a full ``(length, vocab_size)`` logits tensor can be served on a single
consumer GPU.

The chunked path is enabled by default for models whose cache layout passes a
startup probe.  Models with unsupported cache implementations keep the previous
batching implementation.

The following model config options tune it; pass them to ``launch_model`` or
with ``--<option> <value>`` on the command line:

* ``max_num_seqs`` (default ``16``): maximum number of concurrently running requests.
* ``max_num_batched_tokens`` (default ``8192``): token budget of one scheduler step.
* ``prefill_chunk_size`` (default ``4096``): how many prompt tokens one request may prefill per step while other prefills compete. A lone prefill request may use the whole ``max_num_batched_tokens`` budget, so it can exceed this value.
* ``max_padding_ratio`` (default ``3.0``): maximum padding waste of a gathered batch relative to its real tokens.
* ``max_batch_cache_bytes`` (default ``1073741824``): memory budget of one gathered batch cache.
* ``kv_cache_block_size`` (default ``64``): token granularity of per-request cache allocation.
* ``enable_direct_prefill`` (default ``true``) lets eligible single-request prefill chunks append directly to reserved KV storage. Set it to ``false`` if your model changes cached keys or values in place.
* ``enable_decode_cache`` (default ``true``): keep a persistent dense decode cache so decode steps do not rebuild the batch cache every token (auto-disabled for sliding-window models; lower memory/latency trade-off only).
* ``enable_prefix_cache`` (default ``false``): copy the longest common prompt prefix of previous requests instead of recomputing it (opt-in; helps repeated system prompts and lowers TTFT). ``prefix_cache_max_bytes`` (default ``268435456``) bounds the cached KV snapshots.
* ``enable_lpm_scheduling`` (default ``true``): rank waiting requests by cached prefix length and let shared-prefix requests reuse one prefill; ``prefill_schedule_policy`` (``fcfs`` by default, or ``shortest_remaining``) controls which chunked prompt is serviced first. ``enable_overlap_scheduling`` (default ``true``) launches all physical forwards of a step before sampling, overlapping host-side preparation with GPU execution.
* ``enable_chunked_prefill`` (default ``true``): set to ``false`` to use the previous step batching.

.. code-block:: bash

    xinference launch --model-engine transformers -n qwen3.5 -s 0_8 \
      --model-format pytorch -q none \
      --max_num_batched_tokens 8192 --prefill_chunk_size 4096

Embedding
---------

With vLLM >= 0.19.0, text embedding models use the native asynchronous pooling scheduler. Configure ``max_num_seqs`` and ``max_num_batched_tokens`` at model launch; Xinference ``batch_size`` and ``batch_interval`` do not control this path. Older vLLM versions, VACC, WeMM and Qwen3-VL embeddings retain the existing Xinference batching path.

Rerank
------

With vLLM >= 0.19.0, text cross-encoder rerank models also use native asynchronous pooling. The same ``max_num_seqs`` and ``max_num_batched_tokens`` settings apply instead of Xinference batch settings. Older vLLM versions, VACC, Qwen3-VL rerankers and other scoring types retain the existing path. Ranking, ``top_n``, returned documents and token counts keep the same API behavior.

Image Model
-----------
For image-model batching, select the ``vLLM`` or ``SGLang`` engine with ``--model-engine``. SGLang supports dynamic request batching via ``batching_max_size`` and ``batching_delay_ms``; new requests wait while a batch is running. vLLM-Omni supports request batching via ``max_num_seqs`` and, on supported models, experimental step-level continuous batching with ``step_execution=true`` and ``max_num_seqs>1``. See :ref:`image` for supported models, required versions, and launch instructions.

The ``diffusers`` engine also supports Xinference-managed continuous batching for text-to-image models. It is enabled by default for supported pipelines; pass ``--enable_image_batching 0`` to disable it. The example below shows the optional tuning parameters:

.. code-block:: bash

    xinference launch --model-name sd-turbo --model-type image \
      --batching_max_size 4 --batching_max_images 8 \
      --batching_max_pixels 4194304 --batching_delay_ms 5

.. code-block:: python

    from xinference.client import Client

    client = Client("http://127.0.0.1:9997")
    model_uid = client.launch_model(
        model_name="sd-turbo",
        model_type="image",
        batching_max_size=4,
        batching_max_images=8,
        batching_max_pixels=4194304,
        batching_delay_ms=5,
    )

Requests keep their own sampling parameters: prompt, negative prompt, seed, ``num_inference_steps``, guidance scale, sampler and image size. Concurrent requests that share the same image size and denoising configuration are advanced together at denoise-step boundaries, and each request leaves the batch when its own final step is reached. Requests that arrive later join at their own first step, so they do not wait for a running batch to finish. The REST and OpenAI-compatible APIs are unchanged: a request for ``n`` images still returns ``n`` images, and progress and abort continue to use the ``request_id`` passed in the request's ``kwargs``.

The following launch options are available for the ``diffusers`` engine:

* ``enable_image_batching``: enable or disable the feature (default ``true``; pass ``0`` to disable).
* ``batching_max_size``: maximum number of concurrent requests per model replica.
* ``batching_max_images``: maximum number of images (the sum of ``n``) in one denoise batch.
* ``batching_max_pixels``: soft GPU memory budget in pixels, i.e. the sum of ``n * width * height``.
* ``batching_delay_ms``: how long to wait for more requests before starting an idle batch.
* ``batching_fusion_window_ms``: how long the engine waits to merge concurrent denoising steps into one model forward.
* ``batching_embedding_cache_size``: number of prompt-embedding cache entries per model replica (default ``16``, ``0`` disables the cache). Cached embeddings are kept in device memory.
* ``batching_coalesce_text_encoder``: merge concurrent text-encoder forwards of different requests (default ``true``).
* ``batching_text_fusion_window_ms``: how long to wait for concurrent text-encoder forwards before running them (default ``2``).
* ``batching_vae_decode_overlap``: run VAE decoding on a side CUDA stream so it can overlap with other requests' denoising (default ``true``). This keeps one extra CUDA stream alive and can raise peak VRAM slightly.

.. note::
   Batching is enabled by default and covers the standard single-denoiser text-to-image pipelines of the ``diffusers`` engine, for example Stable Diffusion 1.x/2.x, SDXL, Stable Diffusion 3.x, FLUX, Qwen-Image, PixArt, Kolors, HunyuanDiT, CogView4, Sana, Lumina2 and Chroma. Pipelines outside this set, such as custom or native wrappers and refiner or other multi-stage pipelines, transparently fall back to the serial path. Requests that use per-request LoRA adapters, ControlNet, Lightning adapters, custom step callbacks or a non-``pil`` output type keep using the existing serial path. Launch configurations that use CPU offloading, bitsandbytes or GGUF quantization or DeepCache fall back to the serial path, and replica autoscaling automatically disables batching.

   Single-request behavior is preserved: a request executed with batching enabled produces the same image as before. Outputs of requests that were advanced together are not bit-exact compared with running the same requests separately, because batched floating-point matrix multiplications use different reduction orders. The model-level API still guarantees deterministic per-request results for a fixed execution mode.

Audio request batching
----------------------

Whisper with the ``transformers`` engine and Qwen3-TTS with the ``PyTorch`` or ``MLX`` engine collect concurrent requests into native batches within each model replica. The audio API remains unchanged.

Set ``request_batch_size`` (default ``4``) and ``batch_interval`` (default ``0.01`` seconds) at model launch. Set ``request_batch_size=1`` to disable request merging and MLX segment batching, or lower it when device memory is limited. Whisper's existing ``batch_size`` still controls the pipeline's audio-chunk batch size.

.. code-block:: bash

    xinference launch --model-name whisper-large-v3 --model-type audio --model-engine transformers --request_batch_size 4 --batch_interval 0.01
    xinference launch --model-name Qwen3-TTS-12Hz-0.6B-CustomVoice --model-type audio --model-engine MLX --request_batch_size 4 --batch_interval 0.01

Only requests with compatible inference settings are merged. Qwen3-TTS requests with an explicit seed run separately. MLX batching also requires the same language and reference audio; unsupported batch options use the existing single-request path. Long MLX Qwen3-TTS inputs can batch text segments while preserving their order and pauses. Streaming support is unchanged.

Abort your request
==================
For LLMs using Xinference's continuous batching, you can abort requests that are in the process of inference.

Image models launched with ``enable_image_batching`` support the same abort mechanism: pass a unique ``request_id`` in the request's ``kwargs`` and call ``client.abort_request`` with the model UID and that ID. Aborted requests stop at the next denoise step and return the same cancellation error as other aborted requests.

#. First, add ``request_id`` option in ``generate_config``. For example:

.. code-block:: bash

    from xinference.client import Client
    client = Client("http://127.0.0.1:9997")
    model = client.get_model("<model_uid>")
    model.chat([{"role": "user", "content": "<prompt>"}], generate_config={"request_id": "<your_unique_request_id>"})

#. Then, abort the request using the ``request_id`` you have set. For example:

.. code-block:: bash

    from xinference.client import Client
    client = Client("http://127.0.0.1:9997")
    client.abort_request("<model_uid>", "<your_unique_request_id>")

Note that if your request has already finished, aborting the request will be a no-op.

Note
====

* Currently, for ``LLM`` models, this feature only supports the ``generate``, ``chat``, ``tool call`` and ``vision`` tasks.

* For ``vision`` tasks, currently only ``qwen2-vl-instruct``, ``qwen2.5-vl-instruct``, ``QvQ-72B-Preview``, ``glm-4v`` and ``MiniCPM-V-2.6`` (only for image tasks) models are supported. More models will be supported in the future. Please let us know your requirements.

* If using GPU inference, this method will consume more GPU memory. Please be cautious when increasing the number of concurrent requests to the same model.
  The ``launch_model`` interface provides the ``max_num_seqs`` parameter to adjust the concurrency level, with a default value of ``16``.
