.. _launch:

============================
Model Launching Instructions
============================

This document aims to provide a functional overview of model launching.

The launch dialog fills model-declared loading defaults into matching
controls. Settings without a dedicated control appear under advanced engine
parameters. Explicit edits and saved launch configurations take precedence.
Switching engines replaces automatically filled defaults while preserving
user changes. Structured defaults retain their JSON types in requests and
saved configurations.

On **Running Models**, choose **Clear failed record** to remove a failed launch after its runtime has been cleaned up. You can also use ``DELETE /v1/models/{model_uid}``. This clears the status record and keeps cached model files. With authentication enabled, the operation requires ``models:write`` permission.

An initial launch remains cancellable until all its replicas finish, even when some are already ready. **Cancel launch** on **Running Models** calls ``POST /v1/models/{model_uid}/cancel`` to stop pending work and remove replicas created by that launch. ``GET /v1/models/instances`` reports ``can_cancel_launch`` for this operation. Scale-up of an established model does not enable initial-launch cancellation.

To stop and remove an active initial launch, get its current ``launch_id`` from ``GET /v1/models/instances`` and send ``DELETE /v1/models/{model_uid}?launch_id={launch_id}``. HTTP 412 means the ID is missing or stale. Refresh the instance list and verify which launch you intend to delete before sending another request. HTTP 409 with a message that the launch is still stopping means cleanup was registered and continues in the background. Refresh the instance list to check progress. If HTTP 409 says the cleanup request was not registered, retry the request with the current ID. A retry with the original ID succeeds if the launch and its record are already gone. Use ordinary DELETE without a launch ID to clear a failed record after cleanup.

.. note::

   The LMDeploy backend has been removed because its Xinference integration is
   no longer maintained. For InternVL models, select vLLM or Transformers instead.

Updating the model catalog
==========================

On the **Launch Model** page, choose the model type beside **Update**. **Update** refreshes the whole category. Choose **Update one model** and enter the exact Hub model name (or world family name) to update just that model, including a model not yet listed. Other catalog entries are preserved. This updates shared metadata without downloading weights or restarting running models. With authentication enabled, both actions require administrator or ``models:register`` permission.

Model favorites
===============

Stars on the **Launch Model** page are saved for the current account and survive browser changes and server restarts. Favorites are identified by model name across model categories. Reading or changing favorites requires ``models:list`` permission. Without authentication, all visitors share one collection. With authentication enabled, changes require a user session; API keys can only read.

Favorites use a ``model_favorites`` table in the selected authentication database. With the default SQLite backend, this is ``<XINFERENCE_HOME>/auth/auth.db`` (configured by ``XINFERENCE_AUTH_DB_PATH``). Without authentication, the same path stores the shared collection and only the favorites table is initialized.

Old browser favorites are not imported automatically because they have no account identity. Choose **Import browser favorites** to add them to the current account. The browser copy is retained if any write fails or the account changes during import; retrying does not create duplicates.

``GET /v1/model_favorites`` returns a list of model names for the authenticated account. ``PUT`` and ``DELETE`` on the same path accept ``{"model_name": "org/model"}`` to add or remove one name. Both operations are idempotent. The server derives the owner from authentication; clients cannot choose another owner.

.. _launch_recommendations:

LLM launch recommendations
==========================

.. versionadded:: v3.5.0

In an LLM's deployment dialog, use the launch recommendation button to get a
suggested configuration, then review it before deploying. The button is available
for LLMs, embedding, rerank, and audio models. Recommendations currently target a single replica.
Custom model paths and custom engine parameters require manual configuration.

How recommendations are chosen
------------------------------

Click **Recommend configuration** in the upper-right corner of the launch
dialog to fill in the engine, format, size, and quantization together. You can
still change these fields before clicking **Deploy**. The recommendation also
selects a worker, so the configuration is tied to the machine checked for it.

Xinference starts with your choices. If you have selected an 8B model, it looks
for configurations of that size; it will not switch to a smaller model. Worker,
GPU, and virtual environment settings also constrain the search. It checks each
worker separately and removes combinations that fail the compatibility checks.
If none remain, it leaves your form unchanged so you can adjust the settings.

If memory data is available, Xinference prefers the largest size estimated to
fit. Otherwise it falls back to the smallest unverified size. Within that size,
installed engines are preferred; virtual-environment candidates remain eligible.

Next comes the platform's default engine order. With the earlier conditions
equal, MLX comes first on Apple Silicon, vLLM followed by SGLang on Linux with
CUDA, and llama.cpp on CPU. Within an engine, common 4-bit quantizations such as
Q4_K_M and Int4 are preferred when supported. If choices are still tied, weights
already cached on that worker get priority. A cached model does not override
your selected size or the earlier preferences.

Estimates use offline architecture facts and checkpoint sizes when available.
MoE weights include all resident experts. Full-attention KV cache, Gated DeltaNet
recurrent state and workspace are counted separately. MLX, Transformers, vLLM,
SGLang and llama.cpp share this accounting with different workspace bounds.
Unknown layouts, including MLA, remain unverified.

Defaults are one sequence, the model's registered maximum context, FP16 KV cache, no image tokens and
no retained prefix cache. The budget is 80% of currently free memory: the lowest
free memory among eligible GPUs, or available system memory on CPU and Apple
Silicon. The default vLLM GPU reservation is checked separately when total memory
is known; SGLang budgets from memory available at initialization. Multi-GPU
requests keep compatibility-only selection.
Known oversized candidates are excluded. Workspace bounds are estimates, not
measured peaks. Engine preallocation is not modeled beyond the separate vLLM
default reservation check; custom engine settings require manual configuration.
No resources are reserved.

Using the API
-------------

``POST /v1/models/recommend`` is read-only. Supply ``model_name`` and
``model_type="LLM"``; the optional ``constraints`` object accepts
``model_size_in_billions``, ``worker_ip``, ``enable_virtual_env``, ``n_gpu``, and
``gpu_idx``. LLM constraints also accept ``context_length``. Supplied constraints
are hard requirements, never silently relaxed.

LLM constraints also accept positive integers ``context_length`` (text input plus
output tokens) and ``concurrency``, and non-negative integers ``vision_tokens``
(encoded image tokens per sequence) and ``prefix_cache_bytes`` (additional retained
cache across the instance). Omitting ``context_length`` uses each candidate's
registered maximum context, including encoded image tokens. Models without a
known maximum remain unverified. Recommended vLLM ``max_model_len`` and SGLang
``context_length`` equal text plus vision tokens per sequence. llama.cpp uses
``n_parallel=concurrency`` and ``n_ctx=(context_length + vision_tokens) * concurrency``
because its context is divided across slots. The Web UI applies these advanced
launch parameters. Other workload fields affect estimates rather than request
limits. Older workers that do not support workload options are retried without
them and remain unverified, with a version warning. Image workloads require vision metadata.
For multiple images, ``vision_tokens_per_image`` specifies their maximum encoded
token count; zero assumes all image tokens belong to one image. Cached states grow
with concurrency, while model weights are counted once. CUDA profiles for vLLM and SGLang share a
16,384-token prefill workspace profile with fused attention and sampled-row logits.

Recommendation configs expose ``context_length`` as the total per-request budget,
including encoded image tokens. llama.cpp also returns ``n_parallel`` to match the
estimated concurrency; the launch layer maps the unified budget to each engine.

.. versionadded:: v5.1.0

Xinference can recommend :ref:`strata_backend` for Qwen4 before installation.
Downloads start only when you launch the model.

For text on one CUDA or HIP GPU, Xinference first looks for a model of
the same size that fits entirely in GPU memory. If none fits, it prefers
Strata over options with unknown requirements when both GPU memory and
system RAM are sufficient.

The estimate assumes a 131,072-token context for a new configuration.
Xinference skips the estimate if ``user_args`` is nonempty.

.. code-block:: bash

    curl -X POST http://127.0.0.1:9997/v1/models/recommend \
      -H 'Content-Type: application/json' \
      -d '{
        "model_name": "qwen2.5-instruct",
        "model_type": "LLM",
        "constraints": {"model_size_in_billions": "7", "n_gpu": 1}
      }'

The response ``status`` is ``recommended`` or ``no_recommendation``. On success,
``config`` contains launch-compatible fields such as ``model_engine``,
``model_format``, ``model_size_in_billions``, ``quantization``, and ``worker_ip``.
``reasons`` and ``warnings`` contain entries with ``code`` and ``message`` fields.
If no configuration satisfies the constraints, review the explanation and adjust
the constraints or configure the launch manually.

A recommendation does not guarantee sufficient memory or a successful launch.
It reserves no resources, downloads no model files, and installs no dependencies.
Existing launch behavior is unchanged; deployment remains a separate action.

``config`` also includes the effective
``enable_virtual_env`` and any supplied ``n_gpu`` and ``gpu_idx`` constraints.
``n_gpu=null`` requests CPU placement, while ``n_gpu="auto"`` uses the existing
launch allocation policy rather than calculating the required GPU count.

Both ``recommended`` and ``no_recommendation`` return HTTP 200. An unknown model
returns HTTP 404; invalid requests return HTTP 422. Reason and warning codes use
lower snake_case. The ``memory_not_verified`` warning is always included.

Unified LLM context length
==========================

.. versionadded:: v4.1.0
   Unified context length in the launch API, CLI, and Web UI.

Set ``context_length`` in the launch API or use ``--context-length`` in the CLI
to choose the input plus output token limit per request. In the Web UI, use the
context slider or enter an exact integer; **Model default** clears the override.
The slider starts at the model's native context length. For models and engines
with a registered YaRN recipe, its upper bound includes the verified extension
range. Hover over the question mark beside **Context length** to see the native
length, extension limit, and whether automatic YaRN is supported by the selected
engine. Context selections are preserved in configuration history and passed to
the recommendation API.

The launch layer maps this setting to vLLM's ``max_model_len``, SGLang,
Transformers and MLX's ``context_length``, and
llama.cpp's ``n_ctx=context_length*n_parallel`` total slot capacity. Existing engine
parameters still work; contradictory unified and native values are rejected.
Omitting the setting preserves engine defaults.

.. versionadded:: v4.2.0
   Automatic YaRN context extension for models with a registered recipe.

Automatic YaRN is available for Qwen3.5, Qwen3.6, and Qwen3.8 through vLLM,
SGLang, MLX, and llama.cpp where the corresponding model format is registered.
Qwen3.8-Flash-Next supports vLLM and SGLang; SGLang requires version 0.5.22 or later.

Selecting a length within the native window leaves RoPE unchanged. Selecting a
longer length enables YaRN
at model launch, with the scaling factor rounded up from the requested length
divided by the native length (for example, 524,288 tokens uses a factor of 2 and
1,000,000 tokens uses a factor of 4 for a 262,144-token model). The required
environment flag is applied only to the model process. The automatic limit is
1,010,000 tokens for Qwen3.5, Qwen3.6, and Qwen3.8-Max, and 1,000,000 tokens for
Qwen3.8-27B and Qwen3.8-Flash-Next. Explicit RoPE overrides and already-scaled
checkpoint configurations take precedence. Models without a registered recipe
retain their existing engine behavior. Changing the selected length requires
restarting the model; the engine does not switch scaling per request.

MLX supports text and multimodal language models. llama.cpp uses each parallel
slot's context window to choose the scaling factor; increasing ``n_parallel``
does not increase that factor. Existing scaling settings in GGUF metadata take
precedence over automatic settings.

For models with a registered YaRN recipe, weight-cache reload cannot increase
the current context length. Deploy a new model to increase it so the checkpoint
and RoPE settings are checked again.

With an explicit context limit, MLX rejects prompts that leave no room for output
and caps ``max_tokens`` to the remaining budget. Cached prompt tokens and
processed image tokens count toward the input limit. Non-streaming requests that
exceed the input limit return HTTP 400; streaming requests report an SSE error
without starting generation.

.. code-block:: bash

    xinference launch --model-name qwen3.5 --model-engine vLLM \
      --size-in-billions 9 --model-format awq --quantization Int4 \
      --context-length 32768

To launch Qwen3.8-27B with automatic YaRN extension to one million tokens:

.. code-block:: bash

    xinference launch --model-name qwen3.8 --model-engine vLLM \
      --size-in-billions 27 --model-format pytorch --quantization none \
      --context-length 1000000

Recommendations for other model types
======================================

.. versionadded:: v3.5.0

Embedding, rerank, and audio models use the same **Recommend configuration** button and ``POST /v1/models/recommend`` endpoint; set ``model_type`` to ``embedding``, ``rerank``, or ``audio``. The recommendation fills only the fields supported by that type, without selecting a model size. Embedding and rerank prefer an available sentence-transformers engine; audio prefers an available MLX engine on Apple Silicon, otherwise its standard Transformers or PyTorch backend. Installed engines come before engines that need a virtual environment, and unquantized variants are preferred within an engine. Unlike LLM recommendations, these types do not use cached weights as a tie-breaker. Worker, GPU, and virtual environment constraints still apply; ``model_size_in_billions`` is rejected for these types. A recommendation remains a starting configuration, not a memory-fit guarantee. Image and video recommendations are not yet supported.

Download without launching
==========================

.. versionadded:: v3.4.0

Open a model's deployment dialog and choose **Download only** beside the
**Deploy** button. It downloads the same model artifacts used by deployment,
but does not reserve GPUs, create model subprocesses, install a virtual
environment, or load a model into memory.

The REST endpoint is ``POST /v1/cache/models``. Supply ``cache_uid`` when the
client needs to query progress or cancel the operation while the POST request
is still running.

.. code-block:: bash

    curl -X POST http://127.0.0.1:9997/v1/cache/models \
      -H 'Content-Type: application/json' \
      -d '{
        "cache_uid": "download-qwen",
        "model_name": "qwen2.5-instruct",
        "model_type": "LLM",
        "model_engine": "transformers",
        "model_format": "pytorch",
        "model_size_in_billions": "0_5",
        "quantization": "none"
      }'

Progress and cancellation use the same ``cache_uid``:

.. code-block:: bash

    curl http://127.0.0.1:9997/v1/cache/models/download-qwen/progress
    curl -X POST http://127.0.0.1:9997/v1/cache/models/download-qwen/cancel

Cache-only downloads can also be paused and resumed:

.. code-block:: bash

    curl -X POST http://127.0.0.1:9997/v1/downloads/download-qwen/pause
    curl -X POST http://127.0.0.1:9997/v1/downloads/download-qwen/resume

Xinference persists unfinished cache-only download tasks. If the supervisor or
worker stops unexpectedly, an active task is shown as ``interrupted`` after
restart and can be resumed with the same endpoint. Resume reuses files already
present in the model hub cache. Byte-range continuation of a partially written
file depends on the selected hub client; otherwise that incomplete file is
downloaded again.

``GET /v1/downloads`` lists active, paused, interrupted, and failed downloads.
Pause and resume apply to cache-only downloads. A model launch that happens to
be downloading still uses the launch cancellation endpoint because pausing a
launch would also need to preserve its runtime allocation state.

In a distributed deployment, ``worker_ip`` can select the worker whose local
cache receives the files. If it is omitted, the supervisor selects one worker.

``GET /v1/cache/models`` includes ``model_type`` and ``model_engine`` for each cached model. The engine list reports candidates discovered on the worker that owns its files, including that worker's virtual environment setting. Rerank and world cache versions identify only the model name, so their candidates are not checked against a cached format. ``null`` means the metadata is unknown or discovery failed; an empty list means no matching engine is currently discoverable. Listing caches does not download weights, prepare environments, or launch models.

On an upgraded supervisor, cache preview and version-only deletion return HTTP 400 when the selected workers' cached reports or guarded path checks reveal a conflict during preflight. A conflict detected during preflight prevents all removal. If a conflict first appears during a selected worker's final check, that worker returns ``false`` and keeps its files and tracker rows. The upgraded supervisor can then return HTTP 200 with ``{"result": false}``, and any earlier removals stay in effect. An older supervisor can return ``{"result": false}`` when an upgraded worker refuses deletion.

Replica
=======

The deployment dialog shows a waiting message and elapsed time immediately after submission, including while replicas are preparing or loading. A ready replica or 100% progress does not finish the request. Waiting ends when the deployment response arrives; configuration saving may then finish before the dialog closes. If cancellation fails, waiting continues with the original start time. Download-only operations keep their separate progress display.

During deployment, the progress endpoint ``GET /v1/models/{model_uid}/progress``
reports a stage for each replica. After model files finish downloading, a replica
can report ``waiting_for_dependencies`` while another launch prepares its shared
virtual environment, then ``installing_dependencies`` while packages are being
installed, and ``loading`` after the environment is ready.

The Web UI shows each replica's file download details inside its replica card.

During dependency installation, each replica's progress includes the number of
packages planned for the main install and the number already present in its
virtual environment. A replica waiting for a shared environment has no install
count of its own. If the installer cannot resolve a reliable plan, the count is
omitted.

The Web UI keeps the dependency installation result visible while a replica is
loading. When no dependency installation is needed, the replica card says so.

When adding replicas from **Running Models**, the Web UI waits for the whole request without the normal 60-second timeout and shows elapsed time and per-replica progress. Progress stays below 100% until a replica is ready. Only a successful response confirms the batch and closes the dialog; a later refresh failure does not undo that success. If the connection or gateway fails, check the current replicas before ending tracking or retrying; the UI does not automatically resubmit. Tracking is local to the page and is lost on reload.

Replicas specify the number of model instances to load. For example, if you have two GPUs and each can host one replica of the model,
you can set the replica count to 2. This way, two identical instances of the model will be distributed across the two GPUs.
Xinference automatically load-balances requests to ensure even distribution across multiple GPUs.
Meanwhile, users see it as a single model, which greatly improves overall resource utilization.

Traditional Multi-Instance Deployment：

When you have multiple GPU cards, each capable of hosting one model instance, you can set the number of instances equal to the number of GPUs. For example:

- 2 GPUs, 2 instances: Each GPU runs one model instance
- 4 GPUs, 4 instances: Each GPU runs one model instance

.. versionadded:: v1.15.0

Introduce a new environment variable:

.. code-block:: bash

    XINFERENCE_ALLOW_MULTI_REPLICA_PER_GPU

Control whether to enable the single GPU multi-copy feature
Default value: 1

New Feature: Smart Replica Deployment

1. Single GPU Multi-Replica

New Support: Run multiple model replicas even with just one GPU.

- Scenario: You have 1 GPU with sufficient VRAM
- Configuration: Replica Count = 3, GPU Count = 1
- Result: 3 model instances running on the same GPU, sharing GPU resources

2. Hybrid GPU Allocation

Smart Allocation: Number of replicas may differ from GPU count; system intelligently distributes

- Scenario: You have 2 GPUs and need 3 replicas
- Configuration: Replicas=3, GPUs=2
- Result: GPU0 runs 2 instances, GPU1 runs 1 instance

Load-aware routing
------------------

The Supervisor samples active LLM replicas in the background. After checking request
compatibility, it can shift a round-robin turn to a less busy replica or break a tie
in live scores. Samples expire within one second. P/D and autoscaled deployments keep
their own routing policies. Set ``XINFERENCE_LOAD_ROUTING=0`` on the Supervisor to
disable this optimization.

Use ``GET /v1/models/{model_uid}/replicas?include_load=true`` to inspect
``runtime_load``. The default response is unchanged. ``in_flight`` includes
reservations. The ``native`` counts and ``prefill`` estimates overlap with it, so do
not add them together. ``null`` means unavailable.

vLLM can report queue depth and KV usage. SGLang needs metrics enabled and DP=1 for
queue counts. Transformers needs batching and llama.cpp needs executor tracking. Where
a queue breakdown is unavailable, adapters such as MLX and TRT-LLM report ``owned``
work.

Per-replica placement
---------------------

For distributed deployments, ``replica_config`` can pin every replica to a
specific worker and optional GPU indexes. Worker addresses must use the full
registered ``IP:port`` value. The number of entries must equal ``replica`` and
each entry currently supports exactly one worker.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://localhost:9997")
    model_uid = client.launch_model(
        model_name="qwen2.5-instruct",
        model_engine="vllm",
        replica=2,
        replica_config=[
            {
                "replica_uid": "primary",
                "devices": [
                    {
                        "worker_ip": "192.168.1.10:9978",
                        "n_gpu": 1,
                        "gpu_idx": [0],
                    }
                ],
            },
            {
                "replica_uid": "secondary",
                "devices": [
                    {
                        "worker_ip": "192.168.1.11:9978",
                        "n_gpu": 1,
                        "gpu_idx": [0],
                    }
                ],
            },
        ],
    )

The same placement can be supplied to ``xinference launch`` as a JSON array:

.. code-block:: bash

    xinference launch \
      --model-name qwen2.5-instruct \
      --model-engine vLLM \
      --replica 2 \
      --replica-config '[{"replica_uid":"primary","devices":[{"worker_ip":"192.168.1.10:9978","n_gpu":1,"gpu_idx":[0]}]},{"replica_uid":"secondary","devices":[{"worker_ip":"192.168.1.11:9978","n_gpu":1,"gpu_idx":[0]}]}]'

``--replica_config`` remains available as a compatibility alias, but
``--replica-config`` is recommended. If ``--replica`` is omitted, the CLI
derives it from the number of array entries. If it is supplied explicitly, it
must equal that number.

``replica_config`` is mutually exclusive with the model-level ``worker_ip``,
``n_gpu``, and ``gpu_idx`` arguments, and with ``n_worker > 1``. The CLI
therefore rejects ``--replica-config`` together with ``--worker-ip``,
``--gpu-idx``, a non-``auto`` ``--n-gpu``, or ``--n-worker`` greater than 1.
Each replica currently targets exactly one worker. If ``replica_uid`` is
omitted, Xinference assigns the stable default
``{model_uid}-{replica_index}`` (for example, ``my-model-0``). Omit ``gpu_idx``
and use ``n_gpu="auto"`` to let the selected worker allocate GPUs
automatically.

In **Running Models**, the **Add Replica** dialog offers automatic scheduling and per-replica placement. Per-replica placement requires one worker per new replica and accepts optional GPU indexes and an alias for each row. GPU indexes are local to that worker; leave them blank for automatic allocation or select CPU to omit them. Only the selected mode is submitted. GPU availability and alias conflicts are checked by the server, and existing scale-up restrictions still apply.

Running models can be scaled by one or more replicas in a single operation.
The new replicas reuse the existing launch configuration by default. You can
override their model engine and device allocation without changing existing
replicas. Placement is optional; if omitted, the supervisor selects a worker
automatically.

.. code-block:: python

    result = client.add_model_replica(model_uid)

    scale_result = client.add_model_replica(
        model_uid,
        replica=2,
        model_engine="vllm",
        n_gpu=1,
    )

    result = client.add_model_replica(
        model_uid,
        replica_config={
            "replica_uid": "burst-capacity",
            "devices": [
                {
                    "worker_ip": "192.168.1.12:9978",
                    "n_gpu": 1,
                    "gpu_idx": [1],
                }
            ],
        },
    )

    remaining = client.terminate_model_replica(
        model_uid, replica_id=result["replica_id"]
    )

For multiple replicas, ``replica_config`` may also be a list with one placement
entry per new replica. If any replica in a multi-replica scale-up fails to
launch, Xinference rolls back the replicas created by that operation.

Scale-up is not supported for Xavier-distributed models or models launched with
``n_worker > 1``. Deleting the last replica terminates the running model.

To drain either replica of a fixed pair of vLLM language model replicas on one Worker, send
``POST /v1/models/{model_uid}/replicas/{replica_id}/drain?request_id=ID``. Send all inference
for this model through one API process and let any previous API finish its
requests before starting a drain. New requests go to the surviving replica while existing
requests on the selected replica finish. After the drain returns ``drained``, send
``DELETE /v1/models/{model_uid}/replicas/{replica_id}?drain_id=ID`` to remove the selected replica.
Use ``GET`` or ``DELETE`` on the drain URL to check or cancel the drain before
replica deletion. A timed-out drain restores routing to both replicas.

Retry an interrupted replica deletion with the same ``drain_id``. An API
relaunch and a replica drain cannot start concurrently. If either is blocked
by the other, the API returns HTTP 409.

A Worker handoff allows deletion to resume if it transferred the original
surviving replica. In hosted deployments, a drain returns HTTP 409 while
another API process is still running, including a replacement from a failed
relaunch. If an older API Host cannot confirm process exit after a failure,
complete a successful API relaunch before retrying the drain.

When the Supervisor evicts the Worker and removes the original deployment
from routing, the drain becomes ``cancelled``. Start a new drain to scale down
a replacement deployment.

For a Worker re-registration, the Supervisor preserves a drain when it can
verify the same Worker and the original surviving replica. Registration by a
new Worker process at the same address cancels the old drain.

If a replica of the pair dies or the Worker recreates one while the Worker
stays online, the drain becomes ``cancelled`` and the remaining replicas keep
serving. If an interrupted deletion already removed the selected replica, the
Supervisor also removes its route.

The Supervisor cancels a drain and restores routing if no one renews it. A
``draining`` drain expires 30 seconds after the API process stops polling, and
a ``drained`` replica must be deleted within 300 seconds. A deletion that is in
progress or has an unknown outcome does not expire; retry it with the same
``drain_id``. Each ``request_id`` names one drain. After a drain becomes
``succeeded`` or ``cancelled``, use a new ID for the next drain.

While a drain has not finished, its model UID stays reserved even if the model
went offline. A launch with that UID is rejected and Autostart waits. Retry the
deletion with the same ``drain_id`` to finish cleanup and release the UID.

Long prompt admission (vLLM)
============================

The ``long_tokens`` threshold applies to estimated uncached input. A 40,000-token input with 36,000 cached tokens needs 4,000 tokens of prefill. Ordinary vLLM replicas adjust long prefill admission using scheduler backlog, KV cache use and short prompt latency.

For text requests, admission checks GPU cache events on vLLM 0.34 or later with one data-parallel rank and no custom ``kv_events_config``. Xavier can also report published GPU prefixes or available snapshots. Only matching ``cache_salt`` scopes share prefixes. Unconfirmed tokens count as uncached. The obsolete ``prefix_ttl_seconds`` setting is ignored. Multimodal estimates exclude extra image and video tokens.

For long multimodal prompts with verified cache estimates, set ``XINFERENCE_MM_PREFILL_ADMISSION=1`` and specify positive integers under ``prefill_admission``. These optional budgets are disabled by default. Each replica admits hot requests in FIFO order against ``mm_hot_inflight_tokens``. During contention with hot requests, ``mm_inflight_tokens`` sets a soft limit on combined work when admitting additional cold requests. It also supplies the default hot budget. Cold requests can still progress as they age. Set ``mm_replay_tokens`` to estimate replay per hit, capped at the number of cached tokens.

vLLM’s native scheduler handles batching and prefill chunking. Xinference releases the full reservation when the engine returns the first output token or the request ends, whichever comes first.

Set ``mm_hot_wait_ms`` to a positive integer to give hot requests a shared deadline for yielding to cold requests and waiting for budget. It runs in milliseconds from the start of admission. After expiry, requests may temporarily exceed the budget but still count against it. Cache rechecks and event loop delays can add time. The queue timeout still applies.

``mm_hot_overflow_tokens`` is off by default and requires a budget set with ``mm_hot_inflight_tokens`` or ``mm_inflight_tokens``.

Set ``mm_hot_overflow_tokens`` to a positive integer to cap the extra in-flight tokens available to hot requests after ``mm_hot_wait_ms`` expires. Requests that do not fit wait in FIFO order until capacity frees up or the queue times out. A single oversized request at the head can proceed when no hot work is in flight.

Multimodal admission also offers two independent CPU optimizations. Both are off by default.

Set ``mm_share_preflight=1`` to share an in-progress token count across concurrent DeepSeek-V4.1 requests on one replica. Each request must contain one user message with plain text and one inline image. Messages and settings must match exactly, including a nonempty ``cache_salt``. Tools, LoRA and custom templates disable sharing.

With ``mm_reuse_token_ids=1``, admission can reuse text token IDs from the same request’s preflight if the rendered prompt, tokenizer and options still match. This skips a tokenization pass when estimating work. vLLM still receives the original prompt.

Set ``max_long`` to cap active long prefills. It is unset by default. If ``request_limits`` or replica concurrency limits the replica to N requests (N ≥ 2), at most ``N - 1`` long prefills can run or wait in total. This reserves one slot for short prompts. Additional long requests are rejected immediately. With N = 1, a single long request can run.

Short prompts bypass the queue. Set ``prefill_admission`` to ``false`` to disable admission and ``XINFERENCE_PREFILL_ROUTING=0`` on the Supervisor to disable load routing. The example overrides the batch budget.

.. code-block:: json

    {
      "enable_chunked_prefill": true,
      "max_num_batched_tokens": 8192,
      "long_prefill_token_threshold": 2048,
      "prefill_admission": {
        "long_tokens": 16384,
        "kv_high_percent": 90,
        "queue_capacity": 64,
        "timeout_ms": 30000
      }
    }

Each replica tracks admission timeouts in ``xinference:vllm_long_prefill_queue_timeouts``. ``xinference:vllm_long_prefill_reclassified_short`` counts requests admitted as long whose uncached input fell below ``long_tokens`` after vLLM reported a cache hit.

With prefill admission enabled and exactly two routable vLLM replicas,
Xinference routes around very large prefills by default. While one replica
processes an estimated 524,288 or more uncached tokens, the Supervisor can send
unbound requests to the other replica. It respects session affinity, prefix
reservations and known cache advantages.

Overload protection always applies. Each fresh load sample allows at most two
extra requests. Stale data, a backlog, high KV cache usage, slow short requests
or insufficient capacity stop redirection.

An eligible cold, text-only chat waiting for admission can switch replicas once
before engine submission. The destination checks capacity again and uses the
original admission deadline. If the check fails, the request keeps its place in
the local queue. Keep worker clocks synchronized.

Initial redirection and reselection are both on by default. Set
``XINFERENCE_XL_PREFILL_RESELECT=0`` to disable only reselection while waiting
for admission. Set ``XINFERENCE_XL_PREFILL_ROUTING=0`` to disable both options.
Apply the same settings to the API, Supervisor and workers before startup.
Setting ``XINFERENCE_PREFILL_ROUTING=0`` on the Supervisor also disables both
options.

Long prompt admission (SGLang, TRT-LLM, MLX)
============================================

Ordinary text replicas enable ``prefill_admission`` by default. They gradually admit more uncached tokens as work progresses. Short prompts bypass the queue. MLX checks for reusable prefixes before admitting batch and serial requests. SGLang and TRT-LLM initially count the full input and correct the cost when the engine reports cache hits. Non-streaming requests on these two engines hold their slot until completion. Separate prefill and decode replicas are excluded.

With MLX continuous batching, at most ``batch_size - 1`` long prefills can run or wait at once. This reserves a slot for short requests when ``batch_size`` is at least 2. With ``batch_size`` set to 1, one long prefill can run. Further long requests receive HTTP 429 immediately, even if ``queue_capacity`` has room.

SGLang uses native queue depth only when replica load reporting is active. SGLang and TRT-LLM apply native request priority after admission. Even high-priority requests can time out in the admission queue.

These engines share the ``xinference:vllm_*`` gauges. Filter by ``engine`` and ``engine_index="replica"``. Track pending tokens with ``pending_prefill_tokens``, waiting requests with ``waiting_long_prefills`` and admission timeouts with ``long_prefill_queue_timeouts``. ``long_prefill_engine_queue_*`` stays at zero because these engines do not report native queue times.

GPU Allocation Strategy
=======================

The current policy is *Idle First*: The scheduler always attempts to assign replicas to the least utilized GPU. Use the ``XINFERENCE_LAUNCH_STRATEGY`` parameter to choose launch strategy.

Set Environment Variables
=========================

.. versionadded:: v1.8.1

Sometimes, we want to specify environment variables for a particular model at runtime.
Since v1.8.1, Xinference provides the capability to configure these individually without needing to set them before starting Xinference.

For Web UI.

.. raw:: html

    <img class="align-center" alt="actor" src="../_static/launch_env.png" style="background-color: transparent", width="95%">

When using the command line, use ``--env`` to specify an environment variable.

Example usage:

.. code-block:: bash

  xinference launch xxx --env A 0 --env B 1

Take vLLM as an example: it has versions V1 and V0, and by default, it automatically determines which version to use.
If you want to force the use of V0 by setting ``VLLM_USE_V1=0`` when launching a model, you can specify this during model launching.

Configuring Model Virtual Environment
=====================================

.. versionadded:: v1.8.1

For this part, please refer to :ref:`toggling virtual environments and customizing dependencies <model_launching_virtualenv>`.

Batching / Continuous Batching
==============================

Xinference supports batching for higher throughput. For LLMs on the ``transformers`` engine,
continuous batching is available and can be enabled via environment variables at launch time.

Key settings:

- ``XINFERENCE_BATCH_SIZE`` and ``XINFERENCE_BATCH_INTERVAL`` for general batching behavior.

Example (LLM, transformers):

.. code-block:: bash

  XINFERENCE_BATCH_SIZE=32 XINFERENCE_BATCH_INTERVAL=0.003 xinference-local --log-level debug
  xinference launch -e <endpoint> --model-engine transformers -n qwen1.5-chat -s 4 -f pytorch -q none

For image models, the ``vLLM`` and ``SGLang`` engines batch requests in their native
schedulers, while the ``diffusers`` engine provides Xinference-managed
continuous batching, enabled by default and disabled with
``enable_image_batching=0``. For video
models, batching depends on the selected native engine and model. See
:ref:`image` and :ref:`video`.

For detailed behavior, supported models, and aborting requests, see
:ref:`Continuous Batching <user_guide_continuous_batching>`.

Thinking Mode
=============

Some hybrid reasoning models (for example, Qwen3) support an optional *thinking mode*.
You can enable this at launch time via ``--enable-thinking``.

Example usage:

.. code-block:: bash

  xinference launch -n qwen3-xxx --model-engine vllm --enable-thinking

Launch Configuration History
============================

After a model is launched successfully from the Web UI, Xinference stores its
launch configuration in the Supervisor launch-history database and keeps a
user-scoped browser cache for fast access and temporary network failures. When
the deployment dialog is opened again, the newest server-backed configuration
is restored unless the user has already started editing the form.

The configuration history dialog can remove records owned by the current user.
Records used by automatic startup are protected from deletion. In authenticated
deployments, browser caches are separated by the username in the access token;
configuration data owned by another user is not placed in that cache.

The history dialog also lists configurations owned by the current user for
other model names. These records are never applied automatically. After the
user confirms **Use as Template**, Xinference keeps the current model name,
removes the previous model UID and history or automatic-startup metadata, and
copies the remaining launch options into the form without starting a model.

.. _launch_weight_cache_reload:

.. _reconfigure-without-reloading-weights:

Reconfigure and upgrade running models
======================================

.. versionadded:: v4.0.0

.. versionchanged:: v4.2.0

   The default for ``enable_weight_cache`` changed from ``False`` to automatic selection (``None``). Retained-weight models now support multiple replicas, scale-out and sequential reload.

GPU weight retention defaults to automatic selection: supported model environments and configurations enable it; unsupported configurations start normally. Omit ``enable_weight_cache`` or pass ``None`` for automatic selection, set ``True`` to require retention, or ``False`` to disable it. In the deployment dialog, **Keep GPU weights for reload** offers **Auto**, **Enabled** and **Disabled**. Retention requires vLLM 0.31.0+ or SGLang 0.5.21+, Linux with CUDA or ROCm, one Worker per replica, and fixed tensor parallelism within each replica. Multiple replicas and scale-out are supported; each replica retains its own weights independently.

When a model process crashes, the Worker can reuse the replica's retained weights on the same GPUs if the cache is healthy and the restart budget allows it. Recovery rebuilds the KV cache and interrupts in-flight requests. Terminating the replica or exhausting its restart budget releases the retained weights. If the Worker cannot confirm that the old processes have exited, it keeps the affected GPUs reserved and retries cleanup. After a Worker handoff, the new Worker continues cleanup.

Checkpoints declaring ``quantization_method="compressed-tensors"`` use native weight loading when vLLM's compressed-tensors loader does not support preprocessed IPC weights. Automatic retention skips this configuration; explicitly enabling retention rejects launch.

.. figure:: /_static/keep_weight_for_reload.png
   :alt: Configure GPU weight retention before deploying the model.
   :width: 560px
   :align: center

   Configure GPU weight retention before deploying the model.

.. figure:: /_static/reconfigure_in_running.png
   :alt: Open model reconfiguration from Running Models.
   :width: 100%
   :align: center

   Open model reconfiguration from Running Models.

.. figure:: /_static/reconfigure_in_detail.png
   :alt: Open Reconfigure / upgrade model from the model's detail view.
   :width: 100%
   :align: center

   Open Reconfigure / upgrade model from the model's detail view.

With SGLang weight retention enabled, Xinference prepares a replacement model process while the current engine keeps serving. The replacement shares compatible cached weights and builds its own CUDA graphs. New requests switch only after loading and a health check succeed; existing requests, including streams, finish on their original engine. Failed preparation leaves the current engine serving. The model UID and GPU reservation stay the same. Terminating the model releases its processes and cached weights.

On Linux with NVIDIA GPUs, SGLang 0.5.23 automatically shares the GPU KV pool for retained full-attention Qwen2, Qwen3 and Llama text models with FP16 or BF16 KV. This uses the Python radix tree, supports fixed TP/PP and Xavier HiCache, and requires matching SGLang, PyTorch and KV protocol versions. Each engine still needs its own CUDA graphs and HiCache host memory. The upgrade fails if half the available pool cannot hold one maximum-length request (``max_req_len``) plus one extra KV page. If the pool is too small even when idle, relaunch the model with a smaller ``context_length`` or a larger KV pool. During the switch, SGLang may pause and recompute concurrent long requests. You can change ``max_running_requests``, ``max_prefill_tokens``, ``chunked_prefill_size``, ``schedule_conservativeness``.

SGLang 0.5.23 can also hand off DeepSeek V2/V3 MLA, GLM-5.3 DSA and DeepSeek V4.1 Flash compressed KV. Keep TP, PP and the layer split unchanged. SGLang requires PP = 1 for V4.1. Each engine needs its own request state and enough sliding-window pages. Under memory pressure, the new engine can retain evicted prefix pages as reclaimable cache when the pool has no separate sliding-window allocator.

When DeepSeek V4.1 Flash shares KV, changing ``max_running_requests`` or ``chunked_prefill_size`` requires a new deployment because these settings determine the cache layout.

For multiple replicas, reload validates the patch on every replica before changing any engine, then updates replicas one at a time. Status includes ``replicas``, ``completed_replicas`` and ``replica_count``. A failure stops the rollout: later replicas are ``skipped``, successful replicas keep their new settings, and the failed replica reports whether its previous engine was ``restored``. ``partial=true`` indicates that only some replicas completed; retry reload to finish the rollout. The Web UI shows per-replica progress and partial failures. Adding or removing replicas during reload returns HTTP 409; terminating the whole model can cancel the operation.

Before switching the first replica, Xinference checks the target Python environment for every replica that needs a new engine. It also checks available GPU memory unless the replica must wait for another engine to retire or cannot confirm that its own previous engine has retired. In those cases, the Worker checks memory at launch after the wait. If preflight fails, all replicas keep their original engines and the reload status omits ``restored``. Upgrade any Worker that lacks preflight support before retrying. Preflight reserves no GPU memory. Each Worker checks both the environment and memory at launch, so a rollout can still stop after some replicas have switched.

Before a replacement starts, reload waits for earlier engines to retire only if they share GPU allocations on the same Worker or an engine process. Replicas on independent Workers or disjoint known GPUs can update while earlier requests finish. If placement is unknown, this wait is limited to 300 seconds; expiry returns a partial error that can be retried, while existing requests and cleanup continue. Required retirement-wait support is checked before any replica changes; restart models without that support.

Worker recovery uses each replica's committed configuration. The model-wide automatic-startup configuration changes only after all replicas succeed. Replicas may temporarily have different settings after a partial failure; reload metadata lists differing values in ``mixed_parameters``.

If an unexpected Supervisor restart loses reload state, actor reports cannot prove which replicas were originally targeted or whether model-wide automatic-startup settings were committed. Even when the reported replicas are ready, the reload result is ``status=error`` with ``outcome_unknown=true``. Surviving engines keep serving; inspect current replica settings before retrying.

For an unconfirmed result, **Reapply displayed settings** in the Web UI submits the values currently shown, even if unchanged. Blank or mixed fields are omitted until you set a value.

``POST /v1/models/{model_uid}/reload`` accepts a partial ``model_config`` object and optional ``python_executable`` and ``drain_timeout`` fields. It returns HTTP 202 with an ``operation_id``. Poll ``GET /v1/models/{model_uid}/reload`` until ``status`` is ``ready`` or ``error``. On error, ``restored=true`` means the previous engine is serving. Query ``GET /v1/models/{model_uid}/reload/config`` for supported parameters, current values, engine version and Python executable. Invalid patches return HTTP 400; a reload already in progress returns HTTP 409. ``drain_timeout`` limits how long parser-only updates wait for existing requests to finish (default 300 seconds, maximum 3600). After a successful switch, existing requests finish on the original engine.

When SGLang shares only weights, reserve GPU memory for both KV caches and both sets of CUDA graphs. Before starting a replacement, Xinference checks free memory while preserving the current engine's configured budget, and rejects insufficient memory or unavailable driver process accounting. Both Xinference environments, and the version that originally launched the model, must support seamless model replacement.

In this two-engine mode, insufficient memory never triggers an in-place rebuild. Even models launched with the default 0.9 memory fraction need enough spare memory for replacement; otherwise reload fails while inference continues on the current engine.

For consecutive upgrades, ``drain_timeout`` also bounds waiting for previous engine retirement. A timeout leaves current requests running; a later upgrade retries failed retirement.

When authentication is enabled, selecting ``python_executable`` requires administrator access. The current interpreter path is only included in reload metadata for administrators.

To change the model environment, set ``python_executable`` to an installed absolute Python path on the Worker machine. The target must already contain Xinference and the model engine; packages are not installed by reload. Compatible engine and PyTorch versions reuse the retained weights. When SGLang shares only weights, different versions use a separate weight cache and need additional GPU memory. Upstream compatibility checks remain enabled. With vLLM, Xinference rejects version mismatches before stopping the current engine. In the Web UI, use **Reconfigure / upgrade model** in the running model's detail view.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://127.0.0.1:9997")
    operation = client.reload_model(
        "my-model", {}, python_executable="/opt/xinference-new/bin/python"
    )

.. code-block:: bash

    xinference reload --model-uid my-model \
      --python-executable /opt/xinference-new/bin/python

vLLM in-place upgrades always reuse a shared GPU KV pool. At launch, vLLM selects a common block count across TP/PP ranks. Xinference allocates the corresponding bytes for each rank. vLLM keeps its default CUDA Graph and scheduling behavior unless you set ``enforce_eager`` or ``async_scheduling`` at launch. Upgrading a Worker cannot add a pool to a running model. Relaunch that model once on a supported configuration. To set an upper limit per GPU, set ``kv_cache_memory_bytes`` to a positive multiple of 1024. Without a shared pool, the upgrade fails and the current engine keeps serving. Engine replacement requires retained weights, Linux, NVIDIA GPUs, vLLM 0.34.0, 0.35.0 or 0.36.0 and a text model with full attention, full and sliding-window attention, dense DeepSeek V2/V3 MLA, or full attention with aligned Gated DeltaNet checkpoints. For Qwen3.5, use ``language_model_only=True``. For sparse MLA, DeepSeek-V4.1-Flash and GLM-5.3 can reuse complete prefixes with their index keys on compatible GPUs. Keep the default KV data type. vLLM rebuilds request-local state. Unaligned recurrent states remain unsupported. Use one Worker per replica. The native launcher requires TP × PP distinct visible CUDA devices. The old and new engines share these devices. Keep TP, PP, the model and the PyTorch and vLLM versions unchanged. Both environments must support the same Xinference KV handoff protocol. The Xinference package versions may differ. To keep CUDA Graph or asynchronous scheduling across an upgrade, the target Xinference build must support that mode with shared KV, even when the handoff protocol matches. Both Xinference builds must also support the model's KV layout, including any mix of full and sliding-window attention. Shared KV workers ignore ``VLLM_ENABLE_STARTUP_PLAN`` so each launch respects its current memory budget. With the ``binary`` cache format, compatible shared-KV engines can reuse compiled code across upgrades. With ``unpacked``, each generation uses a separate cache directory. Only batch limits (``max_num_seqs``, ``max_num_batched_tokens``) and supported parser settings can change. For attention models with TP or PP greater than one, upgrades also preserve Xavier CPU snapshots, including those stored in LMCache. P/D, direct GPU transfers, autoscaling, adapters, speculative decoding and custom KV connectors are unsupported.

Xinference ignores the retired ``enable_kv_cache_handoff`` setting, even when a saved launch configuration sets it to ``false``. Supported vLLM launches use the shared KV pool automatically. Setting ``enable_weight_cache=False`` at launch disables weight retention, the shared pool and in-place engine replacement.

New requests switch to the warmed engine while active requests finish on the original engine. Both engines share complete prefixes read-only and write to separate blocks. Reserve extra GPU memory for the second runtime and enough idle KV blocks for two full context windows plus scheduler headroom. If capacity or compatibility checks fail, the original engine keeps serving. The GPU driver must report per-process memory usage on every serving GPU. At startup, vLLM requires the running engine’s private memory and the new engine’s startup allocations to fit outside the fraction set by ``gpu_memory_utilization``. Shared weights and KV blocks count only once. If needed, lower this fraction at launch. It cannot be changed during handoff.

If the original vLLM engine cannot synchronize all KV ranks during handoff, it shuts down to protect the cache. This interrupts active requests and reload reports ``restored=false``.

At launch, keep the planned KV memory free on each GPU until allocation completes. If another process claims that memory after profiling, the launch can fail. Free the memory and retry.

After a successful reload, ``kv_cache_ranks`` reports the number of participating ranks. ``kv_cache_reused_blocks`` counts only complete prefix blocks imported when new requests switch to the new engine. The new engine may recover more blocks when the old engine shuts down. These blocks do not change the count.

For reasoning-capable models, both engines also accept ``reasoning_content`` through the same reload API. This changes only the Xinference reasoning parser and leaves the engine and GPU weights intact. It works without ``enable_weight_cache`` or the minimum engine versions required for weight retention. Existing requests, including streams, finish before the new setting is applied; new requests wait until the parser change is applied. The ``hot_parameters`` field in reload metadata lists these settings; ``enabled`` indicates whether the engine can be replaced. Hot updates also require one Worker per replica and are applied sequentially across replicas. ``weights_reused`` is true only when an engine rebuild uses retained weights.

When SGLang shares only weights, you can change ``max_running_requests``, ``max_prefill_tokens``, ``context_length``, ``chunked_prefill_size``, ``mem_fraction_static``, ``disable_cuda_graph``, ``cuda_graph_max_bs_decode``, ``cuda_graph_max_bs_prefill`` and ``schedule_conservativeness``.

For SGLang vision models launched with weight retention, ``limit_mm_data_per_request`` accepts a partial image-count patch, for example ``{"image": 8}``. The engine is rebuilt with retained weights so the new tokenizer process applies the limit. Other modality limits are preserved in the engine, recovery and automatic-startup configuration. An initially unlimited or zero image count can become a positive count because this setting only validates request counts; it does not disable the vision encoder. New image limits must be positive integers. Returning to an unlimited or zero image count requires relaunching the model. With an initial zero image count, Xinference skips SGLang's default image warmup.

Parallelism, GPU placement, model path, precision, quantization and weight-layout options cannot change through reload. Only KV handoff supports fixed pipeline parallelism. Data parallelism, replicas sharded across Workers, LoRA, speculative decoding, weight offloading and PD deployments are not supported by this integration yet. Quantized models must pass the upstream IPC compatibility checks. For vLLM, multi-GPU caching uses its native multiprocessing executor. In the running-model detail page, choose **Reconfigure / upgrade model** to edit the supported values and follow progress.

.. code-block:: python

    from xinference.client import Client

    client = Client("http://127.0.0.1:9997")
    uid = client.launch_model(
        model_name="qwen2.5-instruct", model_engine="vLLM",
        model_size_in_billions="0_5", model_format="pytorch",
        quantization="none", n_gpu=1,
        gpu_memory_utilization=0.4,
    )
    job = client.reload_model(uid, {"max_num_seqs": 32})
    print(job["operation_id"])
    print(client.get_model_reload_status(uid))

.. code-block:: bash

    xinference reload --model-uid MODEL_UID --model-config '{"max_num_seqs": 32}'
    curl http://127.0.0.1:9997/v1/models/MODEL_UID/reload

To change reasoning parsing without restarting the engine:

.. code-block:: python

    job = client.reload_model(uid, {"reasoning_content": True})

To change the image count of a SGLang vision model launched with weight retention:

.. code-block:: python

    job = client.reload_model(uid, {"limit_mm_data_per_request": {"image": 8}})


Dedicated decision models
-------------------------

Use a vLLM 0.34.x model environment for Clef or Decision 3.0 checkpoints. Register a checkpoint, launch it, and call the model UID through the System One API.

.. code-block:: bash

    xinference launch --model-type decision --model-name d3-lite --model-engine vLLM --model-uid d3-lite --enable-virtual-env

    cat > custom-clef.json <<'JSON'
    {
      "version": 1,
      "model_name": "custom-clef",
      "model_description": "Custom Clef Flash registration",
      "model_ability": ["decision", "vision"],
      "model_size_in_billions": 9,
      "model_specs": [
        {
          "model_format": "pytorch",
          "quantization": "none",
          "engines": ["vLLM"],
          "model_src": {
            "huggingface": {
              "model_id": "Cloudflare/clef-flash",
              "model_revision": "22b75507981345858dd152fbd9a6f8c0c4068b0a"
            }
          }
        }
      ]
    }
    JSON
    xinference register --model-type decision --file custom-clef.json --persist

    curl -sS http://127.0.0.1:9997/v1/systemone \
      -H "Content-Type: application/json" \
      --data-binary '{"model":"d3-lite","state":"My card was charged twice.","questions":{"billing":{"type":"noul","instructions":"Is this about billing?"}}}'

.. code-block:: python

    from xinference.client import RESTfulClient

    client = RESTfulClient("http://127.0.0.1:9997")
    model = client.get_model("d3-lite")
    result = model.decision(
        state="My card was charged twice.",
        questions={
            "billing": {"type": "noul", "instructions": "Is this about billing?"}
        },
    )


LLM decisions
-------------

Text-only requests can use the same System One endpoint with a running LLM that
advertises the ``decision`` capability. The LLM path requires a vLLM engine with
``logprob_token_ids`` support and returns HTTP 501 when decision inference is
unavailable. Choice questions accept 2 to 26 options as a list of labels or a
mapping from labels to descriptions.

LLM probabilities are normalized over the allowed answer labels, and
``confidence`` is the highest of those probabilities. For score questions,
``score`` is the probability-weighted mean of the zero-based level indices.
``diagnostics.label_mass`` reports the total model probability assigned to the
allowed labels before normalization. Use it with ``argmax_is_label`` to interpret
cases where the model favored a token outside the allowed answers.

Recent generations
==================

The Web UI keeps text-to-image and text-to-video tasks that were started from a
model page after the page is refreshed, or left and reopened. Tasks submitted
through ``/v1/generation-tasks`` are recorded for any client session, including a
client identified only by ``X-Generation-Session``; only the direct synchronous
calls to ``/v1/images/generations`` and ``/v1/video/generations`` keep their
contract and are not recorded.

Records live in ``<XINFERENCE_HOME>/generations``: a SQLite database plus one
directory per task for the generated media. They are scoped to the signed-in
user, or to an anonymous browser profile when authentication is disabled. The
browser keeps the owner id in IndexedDB and mirrors it to localStorage; when
IndexedDB is unavailable the localStorage copy is used alone and is not written
back, so clearing localStorage is enough to lose the link in that case while a
working IndexedDB keeps it. Finished results expire after 24 hours by default;
set ``XINFERENCE_GENERATION_TASK_RETENTION_SECONDS`` to change it.

One task per owner, model and type may run at a time. Submitting the same
``client_request_id`` with the same parameters replays the existing task instead
of starting another one. A server restart marks tasks that were still running as
interrupted: inference is not resumed, but their artifacts stay until expiry.

**Stop** uses the engine's request-abort mechanism. It works for text-to-image
backends that implement abort; no text-to-video backend implements it today, so
the Stop control is hidden for video tasks and they run to completion. A Stop
that arrives before the worker registers the request is remembered for
``XINFERENCE_GENERATION_ABORT_BLOCK_DURATION`` seconds (default 300): the late
dispatch is rejected, and the task settles ``cancelled`` rather than reporting
that it cannot be stopped.

The task store also owns those request ids on the public abort API. While a task
is active, ``POST /v1/models/{model_uid}/requests/{request_id}/abort`` for its
request id returns HTTP 409 and forwards nothing to the engine, because the
engine abort would cancel the waiter the task still needs; stop the task with
``POST /v1/generation-tasks/{task_id}/cancel`` instead. The ownership check is an
in-memory lookup, so aborting an unrelated model never touches the generation
history database.

The history is stored on the API server, so a deployment that spreads requests
over several API processes must route them to the same instance to see one
consistent list.
