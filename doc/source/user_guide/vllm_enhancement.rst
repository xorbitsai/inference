.. _user_guide_xavier:
.. _user_guide_vllm_enhancement:

########################
Xavier: KV Cache Sharing
########################
Xavier enables KV cache sharing between model replicas, with adapters for
vLLM, SGLang, TRT-LLM and MLX. Replicas of the same engine can reuse compatible
prefix caches to reduce repeated prefill computation for long prompts and
multi-turn conversations.

Choose a deployment mode
------------------------

Use ordinary replicas to share compatible prefixes while each replica handles
complete requests. By default, shared prefix caching uses replicas of the same
engine. To mix engines in ordinary replicas, see :ref:`xavier-cross-engine-sharing`. For separate prefill and decode roles, including cross-engine and
CUDA/Metal deployments, use :ref:`user_guide_pd_separation`. P/D transport and
ordinary cache storage have separate configuration and compatibility limits.

Usage
-----

Launch multiple replicas with ``enable_xavier=True`` and select a supported ``model_engine``. See :ref:`user_guide_backends` for engine requirements and :ref:`user_guide_pd_separation` for P/D deployment.

The example launches two ordinary replicas. Choose the engine installed on your
workers; the model format and quantization must match it. Each CUDA replica
uses one GPU, while MLX runs on Apple silicon.

.. code-block:: python

   from xinference.client import Client

   client = Client("http://192.168.1.10:9997")
   engine = "vLLM"  # vLLM, SGLang, TRT-LLM or MLX
   model_format, quantization = {
       "vLLM": ("pytorch", "none"),
       "SGLang": ("pytorch", "none"),
       "TRT-LLM": ("pytorch", "none"),
       "MLX": ("mlx", "bf16"),
   }[engine]
   model_uid = client.launch_model(
       model_name="qwen3",
       model_size_in_billions="0_6",
       model_engine=engine,
       model_format=model_format,
       quantization=quantization,
       replica=2,
       n_gpu="auto" if engine == "MLX" else 1,
       context_length=4096,
       enable_xavier=True,
       enable_virtual_env=False,
   )

Due to the underlying communication not recognizing ``0.0.0.0``, the actual IP address needs to be passed when starting Xinference, for example: ``xinference-local -H 192.168.xx.xx``.

Engine requirements
-------------------

.. _xavier-vllm:
.. _limitations:

vLLM
~~~~

.. versionadded:: v1.2.0

V1 connector
^^^^^^^^^^^^

.. versionadded:: v3.4.0

The V1 connector requires vLLM >= ``0.21.0`` and no LoRA. Pipeline-parallel snapshot replicas and an ordinary single replica with ``xavier_gpu_cache_bytes=0`` require vLLM >= ``0.34.0``.
Prompt-embedding inputs are unsupported.
Versions 0.11 through 0.20 are unsupported. Use the P/D guide for recurrent
model requirements and GPU history settings.

.. versionchanged:: v4.3.0

   Ordinary replicas that share CPU snapshots (``xavier_cache_bytes`` unset) can span several GPUs with tensor parallelism and serve multimodal models. Give every replica the same ``tensor_parallel_size`` and ``n_gpu``. Each TP rank stores and loads its own shard of a block; a block is shared once all of its shards are stored. Blocks that cover image placeholders are keyed by the image content. Only the cache groups that vLLM itself reuses for prefix hits are shared. Shared groups must use the same block size when TP or PP exceeds one or inputs are multimodal. On vLLM 0.35 and 0.36, this rule also applies to single-GPU text models with prefix-cacheable sliding windows.

   On vLLM 0.35 and 0.36, prefix-cacheable sliding windows require Xavier CPU snapshots on ordinary replicas (``hybrid`` role). Omit ``xavier_gpu_cache_bytes``. You can also set it to ``0`` for a single replica or when TP or PP exceeds 1. Xavier rejects P/D roles, positive GPU budgets and ``0`` on multiple unsharded replicas at launch.

   With vLLM >= ``0.34.0``, ordinary TP replicas with PP=1 can load resident peer GPU blocks through NIXL when ``xavier_gpu_cache_bytes`` is omitted, with CPU fallback. A positive ``xavier_gpu_cache_bytes`` retains independent GPU history and supports pipeline parallelism; its budget is divided across TP and PP ranks. NIXL requires Linux, NVIDIA GPUs and ``xoscar[nixl]>=0.11.1`` in worker and model environments. Reserve additional memory for transfer buffers and CUDA contexts.

   With TP>1, do not set ``XINFERENCE_VLLM_EXECUTOR_BACKEND=native_mp``; Xavier starts vLLM's multiprocessing executor itself.

With vLLM >= ``0.34.0``, ordinary snapshot replicas support TP>1 and PP>1 with either native storage or LMCache. Xavier prefetches asynchronously for ordinary LMCache replicas with TP>1 or PP>1, for native CPU-snapshot replicas including TP=1 multi-replica deployments, and for TP>1 deployments using live GPU blocks. A deferred lookup discovers a remote prefix from a background task while the scheduler keeps stepping, and lookups that arrive together share one directory RPC. vLLM admits loads using available KV blocks. LMCache defaults to one in-flight load. A request at the head of the queue can delay later requests if it cannot allocate blocks. A request uses the restored prefix after every tensor rank in every pipeline stage finishes loading. Set ``max_num_inflight_kv_loads=0`` at launch to disable asynchronous prefetch.

Native CPU snapshot reservations have a five-second deadline. LMCache reserves up to its ``read_timeout`` per source plus five seconds for RPCs. Once the worker starts a host transfer, five seconds without a completed batch or thirty seconds total triggers local prefill.

The vLLM GPU transfer path requires NVIDIA GPUs.

.. versionchanged:: v4.0.0

   For attention-only models on vLLM V1, Xavier preserves the model's ``enforce_eager`` setting, allowing CUDA Graph execution. Set ``enforce_eager=True`` at model launch to use eager execution. Recurrent handoff uses eager execution by default. Ordinary hybrid attention replicas preserve vLLM's ``enforce_eager`` setting.

.. versionadded:: v4.0.0

   Retained vLLM GPU history, configured with ``xavier_gpu_cache_bytes``.

Hybrid attention replicas
^^^^^^^^^^^^^^^^^^^^^^^^^

For hybrid attention models such as Qwen3.5, ordinary vLLM replicas can share attention KV and recurrent state with vLLM >= ``0.32.0``. Launch multiple replicas with ``enable_xavier=True``. For CPU-only sharing, set a positive ``xavier_cache_bytes``. Use ``language_model_only=True`` for multimodal checkpoints. Use ``mamba_cache_mode="align"`` and prefix caching; LoRA and speculative decoding are unsupported. TP>1 or PP>1 requires vLLM >= ``0.34.0``.

``xavier_cache_bytes`` sets the shared CPU cache capacity and the CPU staging capacity of each replica. Size the budget for the prefix you want to reuse, including recurrent state. A cache miss or failed import triggers local prefill.

Set ``xavier_gpu_cache_bytes=0`` to share aligned prefixes directly from resident GPU cache blocks. Add ``xavier_cache_bytes`` to enable CPU fallback. Direct GPU sharing requires NVIDIA GPUs, ``xoscar[nixl]>=0.11.1`` and ``async_scheduling=False``.

With vLLM >= ``0.34.0``, multiple replicas using direct GPU sharing can automatically prefetch remote prefixes for waiting requests while all execution slots are occupied. vLLM admits these loads based on free KV blocks and existing reservations. This can reduce time to first token for workloads with frequent cross-replica prefix hits. Transfers share GPU bandwidth with ongoing decoding and may slow it down. Deployments with CPU fallback schedule loads when an execution slot is available by default.

With vLLM's single-process or multiprocessing executor on one node, Xavier automatically chooses finer prefix matching when the hybrid cache layout supports it. An explicit ``prefix_match_unit`` takes precedence. Other executors use vLLM's normal defaults. Whole-block checkpoints are still available when finer checkpoints cannot be reused.

Legacy V0 adapter
^^^^^^^^^^^^^^^^^

The legacy adapter supports vLLM >= ``0.7.0`` and < ``0.11.0`` for ordinary
replica cache sharing. Use the V1 connector for current P/D deployments.

SGLang replicas
~~~~~~~~~~~~~~~

.. versionadded:: v4.0.0

SGLang >= ``0.5.21`` can share prefix KV cache through Xavier's HiCache storage backend. Launch multiple replicas with ``model_engine="SGLang"`` and ``enable_xavier=True``. Each replica runs on one worker; DP, context parallelism, LoRA and speculation are unsupported.

SGLang >= ``0.5.23``: TP>1, PP>1; DP=CP=1.

Unquantized Qwen2, Qwen3 and Llama text models with full attention at TP=1 share canonical FP16 pages, which cross-engine sharing and P/D also use. Xavier loads BF16 checkpoints as FP16 for these pages and emits a warning.

Tensor-parallel or quantized Qwen2, Qwen3 and Llama models, and DeepSeek-V4 and V4.1 including image input, share SGLang's own HiCache host pools instead; this requires SGLang >= ``0.5.23``. Every replica must register the same pools from the same checkpoint files, SGLang version and cache settings. Checkpoint files are identified by content, so the first launch reads every weight file once; digests are cached per file. Replicated MLA pages are written once per replica and read by every tensor-parallel rank; sharded pages are stored per rank. DeepSeek-V4.1 on SGLang requires SGLang >= ``0.5.23`` with its ``deepseek-recipe`` package.

For SGLang host pools, set ``xavier_cache_backend="lmcache"`` to use LMCache with tensor parallelism. All pools and TP ranks share the deployment's LMCache memory and L2 budgets. Xavier preserves each pool's page size and SGLang prefetches the pages through HiCache.

SGLang sizes each replica's HiCache host pool from free host memory without counting other replicas. Unless ``hicache_ratio``, ``hicache_size`` or ``hicache_host_memory_fraction`` is set, Xavier sets ``hicache_host_memory_fraction`` to ``0.5`` divided by the replica count. DeepSeek-V4 host pools cannot be sized automatically and mirror tens of millions of compressed device tokens, so Xavier sets ``hicache_ratio`` to the same value instead.

``xavier_cache_bytes`` sets the deployment's shared CPU cache budget (default: ``536870912``, 512 MiB). Each SGLang replica also allocates its own GPU and HiCache host pools. Eviction or unavailable storage becomes a cache miss for ordinary replicas. Cache namespaces include the actual weights, tokenizer, model configuration, KV geometry and engine format; for cross-engine reuse, use :ref:`xavier-cross-engine-sharing`.

Ordinary SGLang replicas share CPU HiCache pages. Explicit prefill/decode roles use Xavier GPU-to-GPU transfer instead. For same-engine or cross-engine P/D and per-replica engine settings, see :ref:`user_guide_pd_separation`.

With a replica policy that supports Xavier handoff, use SGLang 0.5.23 and full-attention Qwen2, Qwen3 or Llama. Use one Worker per replica and the same weights, TP size and PP layer partition across replicas. For uneven PP splits, budget each shared cache page for the stage with the most layers. Before scale-in, every TP/PP rank reserves all reusable GPU and HiCache pages in shared CPU memory or LMCache (0.5.9 to <0.6, filesystem L2). If any rank fails, the replica stays online. Surviving and new replicas fetch matching prefixes on demand. For automatic HiCache sizing, set ``max_replicas`` in the replica policy. If the policy has no upper limit, set ``hicache_ratio``, ``hicache_size`` or ``hicache_host_memory_fraction`` explicitly.

On SGLang 0.5.23, Xavier also transfers DeepSeek V2/V3 MLA pages, GLM-5.3 KV and index pages, and DeepSeek V4/V4.1 compressed pages and sliding-window state. V4/V4.1 require paged HiCache and PP=1. Each GLM pipeline stage needs at least one layer with its own index. Only one TP rank per stage writes replicated pages. Budget one slot per retained pool page, sized for the largest page across all pools and stages.

With hybrid Qwen handoff enabled, SGLang accepts only text and rejects multimodal
requests. For text requests on Qwen3.5, Qwen3.6 and Qwen3.8 (including Flash-Next),
use SGLang 0.5.23. For Qwen4-35B-A3B, use the pinned SGLang build or 1.0.1. Each PP
stage needs both full and linear attention layers. Xavier uses 64-token pages and
page-first HiCache. A prefix can be reused only up to a saved recurrent state with
all matching KV pages and, for Flash-Next and Qwen4, compressed index pages.

.. _xavier-trt-llm:

TRT-LLM replicas
~~~~~~~~~~~~~~~~

.. versionadded:: v4.1.0

``tensorrt-llm==1.2.1``: Xavier supports unquantized BF16 dense Qwen3 text models, one worker and one GPU per replica (TP=PP=CP=1). Chunked prefill and overlap scheduling are disabled. Quantization, hybrid attention, multimodal input, LoRA and speculative decoding are unsupported with Xavier. See :ref:`trt_llm_backend` for the engine environment requirements.

Ordinary TRT replicas publish complete 64-token KV pages to a shared CPU cache
actor. ``xavier_cache_bytes`` sets the deployment budget (default: 512 MiB).
Partial pages and the final prompt token are computed locally; misses fall back
to local prefill. Model weights, engine KV pools and transfer buffers consume
additional memory. Xavier P/D instead transfers live KV pages through NIXL;
see :ref:`user_guide_pd_separation`.

.. versionchanged:: v4.3.0

   With ``tensorrt-llm>=1.4.0rc3,<1.5``, ordinary sharing and Xavier P/D support TP>1 and PP>1. Each rank handles its local KV heads and layers; publication and completion require every rank. KV heads and TP must divide one another. Set ``n_gpu`` to TP times PP. Prompts must fit in ``max_num_tokens`` because chunked prefill is disabled.

   With TRT-LLM 1.4, the cache actor keeps pages in a file under ``/dev/shm`` when that tmpfs can hold ``xavier_cache_bytes``. Ranks on the same host as the actor copy pages directly between GPU memory and this file, and each rank uses up to 512 MiB of GPU memory to stage new pages. Otherwise, pages travel through the actor, with at most 2 GiB per rank being uploaded at a time; restoring them this way can be slower than recomputing them for models with large KV caches. Give containers enough shared memory, for example with ``--shm-size``.

For replica policies with Xavier handoff, use TRT-LLM 1.4 with identical weights and TP/PP layouts. Each replica uses one Worker and exchanges pages with the shared cache actor over RPC. These transfers use neither the shared page file in ``/dev/shm`` nor the GPU staging buffer. Before scale-in, every rank must reserve all complete prefix pages. Use native CPU storage (``xavier_cache_bytes``) or ``xavier_cache_backend="lmcache"`` with LMCache 0.5.9 to <0.6 and filesystem L2 on the storage host. Set ``cpu_bytes`` large enough to stage at least one page across all ranks. If any rank fails, the replica keeps serving. Surviving and new replicas load matching pages on demand.

MLX replicas
~~~~~~~~~~~~

.. versionadded:: v4.0.0

MLX Xavier requires Apple silicon and ``mlx-lm>=0.31.2``. It supports unquantized, full-attention Qwen2, Qwen3 and Llama text models with one worker per replica. Weights and KV cache use FP16. Quantized weights or KV cache, rotating caches, hybrid attention, multimodal inputs, LoRA and speculative decoding are unsupported.

``xavier_cache_bytes`` bounds the shared CPU cache (default: 512 MiB). Each replica also owns its model and Metal KV cache. Ordinary replicas compute locally on a miss or unavailable storage; incompatible deployments cannot share pages. Returned usage reports reused tokens in ``prompt_tokens_details.cached_tokens``. Explicit prefill/decode roles enable MLX Xavier P/D automatically. For cross-engine reuse, use :ref:`xavier-cross-engine-sharing`.

For MLX replica policies with Xavier handoff, use ``enable_xavier=True`` and native storage. Before removing a replica, Xavier reserves space in the shared CPU cache for all prefixes still in its local prompt cache and copies missing pages. Surviving and new replicas can reuse matching prefixes on demand. If capacity is insufficient or the transfer fails, the replica keeps serving. MLX handoff during scale-in does not support LMCache or P/D.

Size ``xavier_cache_bytes`` for the distinct pages of all resident prompt prefixes on the departing replica and any pages reserved by other handoffs. Each 64-token page costs ``256 * num_layers * num_kv_heads * head_dim`` bytes, even for a partial page. Limit each replica's local cache with ``prompt_cache_size`` (default 2 entries) and ``prompt_cache_bytes`` (no byte limit by default).

.. _xavier-cross-engine-sharing:

Cross-engine prefix sharing
---------------------------

.. versionadded:: v4.2.0

Ordinary replicas can share cached prefixes across vLLM, SGLang, TRT-LLM and MLX. Each replica still handles complete requests: a later request on SGLang can reuse a prefix computed by vLLM, and vice versa. Enable Xavier and select an engine for each replica; no prefill/decode roles are needed.

.. code-block:: python

   model_uid = client.launch_model(
       model_uid="shared-prefix",
       model_name="qwen3",
       model_size_in_billions="0_6",
       model_engine="vLLM",
       model_format="pytorch",
       quantization="none",
       replica=2,
       enable_xavier=True,
       xavier_cache_bytes=536870912,
       replica_config=[
           {
               "model_engine": "vLLM",
               "engine_config": {"max_model_len": 4096},
               "devices": [{"worker_ip": "CUDA_WORKER_ADDRESS", "n_gpu": 1,
                            "gpu_idx": [0]}],
           },
           {
               "model_engine": "SGLang",
               "engine_config": {"context_length": 4096},
               "devices": [{"worker_ip": "CUDA_WORKER_ADDRESS", "n_gpu": 1,
                            "gpu_idx": [1]}],
           },
       ],
   )

All replicas must use identical local checkpoint and tokenizer files, effective context limits and unquantized full-attention models. vLLM/SGLang/MLX combinations support FP16 Qwen2, Qwen3 and Llama text models. A topology containing TRT-LLM requires BF16 dense Qwen3 on every replica.

For MLX, set its replica's ``engine_config`` to include ``model_format="mlx"`` and its local ``model_path``. Use the original unconverted checkpoint on the Mac. Engine-specific options belong in ``engine_config``; worker-local paths may also be set there for CUDA replicas. Configure the same effective context limit for every engine.

Xavier stores immutable, complete 64-token pages in a supervisor-owned CPU cache and transfers them through actor RPC. ``xavier_cache_bytes`` bounds this shared pool (default: 512 MiB), excluding model weights, engine caches and in-flight copies. Partial tails and the final prompt token are computed locally. Misses, eviction and unavailable storage fall back to local prefill. Incompatible models fail configuration before sharing pages.

This mode uses the native backend. LMCache/Mooncake storage and retained GPU history are not supported for cross-engine sharing. Quantization, LoRA, speculation, multimodal input and hybrid attention remain unsupported. TRT-LLM retains its existing ``cache_salt`` restriction; vLLM, SGLang and MLX preserve request-scoped isolation.

For ordinary replicas with different engines, Xinference filters out incompatible engines before balancing load. For example, ``tools`` excludes TRT-LLM, ``logprobs`` requires vLLM or SGLang, and ``n>1`` requires vLLM. If no engine supports the requested combination, the API returns HTTP 400. Model and engine restrictions still apply. P/D routing is unchanged.

The router uses the capabilities reported by each loaded replica. Automatic tool calls and forced tool choice are checked separately. For prompt token scores, use ``prompt_logprobs`` with a non-negative integer on a compatible vLLM replica. If a compatible replica is temporarily unavailable, retry after HTTP 503.

Measure repeated-prefix TTFT against local prefill on the receiving engine. CPU copies and network transfer can exceed prefill cost for short prefixes. Use cached-token usage to confirm reuse on every engine. The ``imported_pages`` counter reports completed imports only for vLLM and TRT-LLM receivers; SGLang and MLX receivers use cached-token usage instead. Response correctness alone does not prove a cache hit.

Storage backends
----------------

For scale-in with either backend, use vLLM 0.34.x, 0.35.0 or 0.36.0 for Qwen3.5, Qwen3.6 and
Qwen3.8 (including Flash-Next), and vLLM 0.36.0 for Qwen4-35B-A3B. Check the
model environment version before launch. Enable hybrid KV cache management
and prefix caching. Set ``language_model_only=True`` for multimodal checkpoints.
Xavier preserves attention KV and aligned recurrent states, including the
convolution state and indexer data where present. A missing state prevents
reuse at that boundary.

During scale-in, vLLM 0.34.x, 0.35.0 or 0.36.0 uses either backend to preserve DeepSeek-V4.1 Flash
and GLM-5.3 prefixes, including indexer data. Each pipeline stage must
contain at least one layer whose KV blocks support prefix caching.
Xavier reserves complete blocks
per group and sizes each CPU staging slot for the widest pipeline stage. vLLM
rebuilds temporary state and replays the trailing window when bounded replay is
enabled. Other models require one full-attention KV group, equal cache and hash
block sizes and equal KV bytes per block across ranks.

Native storage
~~~~~~~~~~~~~~

The default ``xavier_cache_backend="native"`` uses each engine's Xavier cache.
``xavier_cache_bytes`` sets the shared CPU budget for vLLM CPU offload, SGLang,
TRT-LLM and MLX. For fixed vLLM replicas, ``xavier_gpu_cache_bytes`` controls GPU
history. Budget separately for weights, engine KV pools and transfers.

With a replica policy that supports Xavier handoff, set ``enable_xavier=True`` on
vLLM 0.34.x, 0.35.0 or 0.36.0 (0.36.0 for Qwen4). Each replica must use one Worker and the same
checkpoint and KV layout. TP and PP are supported. ``xavier_cache_bytes`` defaults
to 512 MiB for the shared CPU cache plus the same staging space per replica.
Before scale-in, Xavier reserves space for all reusable GPU blocks. If they cannot
fit, the replica keeps serving. Surviving and new replicas load the blocks on
demand without LMCache.

LMCache
~~~~~~~

.. versionadded:: v4.1.0

LMCache storage for ordinary vLLM V1, SGLang and TRT-LLM replicas.

``xavier_cache_backend="native"`` is the default and keeps the existing CPU and GPU cache behavior. The optional ``lmcache`` backend adds external prefix-cache storage for ordinary vLLM V1, SGLang and TRT-LLM replicas. Install ``xinference[xavier-lmcache]`` in the Linux environment hosting storage: each vLLM transfer actor's environment, or the supervisor environment for SGLang and TRT-LLM. Model environments can remain separate. This adapter targets LMCache >= ``0.5.6`` and < ``0.6`` with the native extension for the selected L2 backend, and Python 3.11 through 3.13.

Hybrid vLLM offload also requires ``xinference[xavier-lmcache]`` on the shared storage host (model-service/supervisor) when it uses a separate environment from the transfer actors. Install the extra in both environments; the per-transfer-actor requirement above also applies to legacy vLLM.

Select the backend when launching the model:

.. code-block:: python

   model_uid = client.launch_model(
       model_name="qwen3",
       model_engine="vLLM",
       model_format="pytorch",
       model_size_in_billions=8,
       quantization="none",
       replica=2,
       enable_xavier=True,
       xavier_cache_backend="lmcache",
       xavier_cache_backend_config={
           "cpu_bytes": 536870912,
           "disk_path": "/mnt/nvme/xavier",
           "disk_bytes": 10737418240,
           "read_timeout": 30.0,
       },
   )

``cpu_bytes`` bounds each LMCache instance's DRAM pool (default: 512 MiB). Legacy vLLM transfer actors each own an instance; hybrid offload, SGLang, TRT-LLM and MLX use one shared storage actor per deployment. ``disk_path`` must be absolute and local to that storage host, and ``disk_bytes`` is the positive disk capacity per instance. LMCache manages asynchronous writes, prefetch and eviction within these tiers. Disk eviction uses watermarks, so the configured disk capacity is not a filesystem quota. Xavier also uses bounded transient CPU staging and read copies, up to another ``2 * cpu_bytes`` per instance; engine KV pools, owned import buffers, serialization and transfer buffers consume additional memory.

``read_timeout`` bounds a cache lookup's wait in seconds (default: 30). Missing, unavailable or timed-out cache reads fall back to local prefill. At most one LMCache prefetch job runs per storage instance; a timed-out or cancelled job still releases its LMCache read locks. Reads exceeding the transient capacity return a bounded prefix or fall back to local prefill. Compare TTFT and read latency against prefill cost for your workload.

Ordinary deployments support one or more replicas of the same engine and retain existing Xavier model, dtype and parallelism limits. MLX requires a Linux supervisor for LMCache storage; Metal model workers remain separate. Hybrid vLLM uses ``xavier_gpu_cache_bytes=0`` and backend ``cpu_bytes`` for its offload tier. Legacy vLLM V0 and mixed-engine ordinary LMCache groups remain unsupported. For P/D history, see :ref:`xavier-pd-lmcache`. Namespaces are deployment-scoped; entries are not recovered after relaunch and graceful shutdown removes the owned directory.

A single non-recurrent vLLM replica with tensor parallelism and ``xavier_gpu_cache_bytes`` unset can restore its own LMCache snapshots. With vLLM >= ``0.34.0``, these replicas also support pipeline parallelism with DP=PCP=DCP=1. A prefix becomes reusable when every TP rank in every pipeline stage has stored its shard.

For an autoscaled vLLM deployment, supply the ``autoscaling`` policy alongside ``enable_xavier=True`` and the LMCache settings above. Use a single Supervisor or a controller that explicitly supports recovering the shared cache service after failover. Manual failover (``HA_MODE=controlled``) cannot recover this service and is unsupported. This mode requires a replica policy provider with Xavier scale-in handoff support, vLLM 0.34.x, 0.35.0 or 0.36.0 (0.36.0 for Qwen4), and one worker per replica with the native vLLM executor. Each replica writes prefix blocks through vLLM offload to the same storage actor, including when the replicas run on different machines. Install LMCache >= ``0.5.9`` and < ``0.6`` on the model-service or supervisor host. The filesystem budget and path belong to that storage host. Replicas must load matching checkpoint assets and use the same KV layout. Their local paths can differ. On each model Worker, allow about ``cpu_bytes`` of ``/dev/shm`` per replica for vLLM staging, in addition to other shared memory use. Include replicas added during scale-out. This budget is separate from LMCache memory on the storage host.

For Xavier scale-in with LMCache, the replica policy provider must set ``SUPPORTS_XAVIER_SCALE_IN = True``. If a Supervisor authority is configured, it must also set ``supports_model_service_recovery = True`` and be able to restore the shared cache service after failover. The authority must implement ``destroy_model_service(ref)`` and reject stale sessions when destroying the cache.

During a handoff with Supervisor failover enabled, a missing inventory entry or a failed health check does not prove that a sibling replica has exited. The Supervisor waits for the Worker currently registered at that address to confirm that the replica is gone and no recovery is pending. A graceful shutdown notice from that Worker or a healthy replica registering again also ends the wait. While retirement is pending, you cannot delete the entire model, pause the Supervisor or replace it.

Enable prefix caching and set ``DP=PCP=DCP=1``. Tensor and pipeline parallelism are supported. Leave ``speculative_config``, ``kv_offloading_size``, ``kv_transfer_config`` and ``scheduler_cls`` unset. Xavier manages the scheduler and KV transfer, so speculative decoding and separate KV offloading or transfer configurations are incompatible with this mode. If you override ``tokenizer`` or ``hf_config_path``, point each setting to existing local files or directories on every replica. Each setting supplies one path for all Workers. Mounts or symlinks can resolve it to different local locations. Each directory is fingerprinted recursively, so the relative paths and contents of all non-hidden files must match across replicas, including unused files such as README.

Before scale-in, Xavier fills in any reusable GPU prefix blocks missing from shared LMCache. It holds the acknowledged CPU or disk objects until the source replica exits. If storage cannot accept or reserve the complete prefix inventory, the source resumes serving and the controller can retry. Surviving replicas and subsequent scale-outs load from the shared cache on demand. Normal cache eviction applies after the handoff completes.

Autoscaled replicas require the filesystem L2 adapter and a shared prefix-key configuration. Use ``sha256`` or ``sha256_cbor`` and leave ``PYTHONHASHSEED`` unset on all Workers or set it to the same value on each. During retirement, the Worker renews the cache reservation. The reservation expires three minutes after the last renewal if the Worker loses access to the cache. If engine pause, copy, or resume cannot settle, the Worker recovers the source replica before it serves again.

Ordinary tensor-parallel TRT-LLM replicas require ``tensorrt-llm>=1.4.0rc3,<1.5``. With LMCache, Xavier reuses the longest leading sequence of pages it can stage in CPU memory with the shards from every TP rank. TRT-LLM recomputes the remaining suffix.

.. _xavier-pd-lmcache:

LMCache history for P/D
^^^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: v4.2.0

Select ``xavier_cache_backend="lmcache"`` and pass the backend configuration above when launching Xavier P/D roles. Prefill can run on vLLM, SGLang, TRT-LLM or MLX, including cross-engine deployments. Decode keeps the existing Xavier handoff and does not access LMCache. Native NIXL deployments cannot use this option.

P restores compatible historical prefix pages before computing the remaining prompt. Owned CPU snapshots enter a worker-local write queue bounded by ``cpu_bytes`` per P replica; LMCache writes run in the background. A full queue or failed write drops optional history. Missing or failed reads compute locally, while live P/D transfer failures still raise errors. CPU snapshot packing and local enqueueing remain part of prefill latency; asynchronous writes do not remove those costs.

One shared LMCache history store runs on the first CUDA worker; install ``xinference[xavier-lmcache]`` in that worker's environment. All-MLX groups require a Linux model-service host for the store. Each P replica adds a bounded CPU write queue and owned read buffers; SGLang also allocates its native HiCache host pool. Include these allocations in addition to the LMCache memory budgets above. Disk paths belong to the storage host.

For MLX prefill, ``xavier_cache_bytes`` still bounds live host handoff pages independently of LMCache. CUDA P/D may omit ``xavier_gpu_cache_bytes`` or set it to ``0``; retained Xavier GPU history is disabled with this backend.

This option uses the canonical P/D model contract and its model, dtype, single-device and 64-token page restrictions, even for same-engine CUDA groups. CUDA P/D also uses the canonical request path, which rejects logprobs and structured outputs (``guided_*``, ``structured_outputs``, ``json_schema`` and JSON ``response_format``). See :ref:`user_guide_pd_separation`. Engine-local prefix reuse remains available on vLLM, SGLang and MLX P. TRT-LLM isolates native prefix reuse per request and uses LMCache for historical reuse. Different cache salts remain isolated; TRT-LLM's existing rejection of ``cache_salt`` is unchanged. Historical entries are scoped to the deployment and are not recovered after relaunch.

On vLLM P, each scheduler-side history RPC has a one-second deadline; ``read_timeout`` bounds the proxy's storage work.

Mooncake Store
^^^^^^^^^^^^^^

.. versionadded:: v4.2.0

Set ``l2_backend="mooncake"`` in ``xavier_cache_backend_config`` to use LMCache's Mooncake Store adapter. The default ``l2_backend="filesystem"`` preserves the disk configuration above. This selects storage for ordinary prefix-cache reuse or P-side history; P/D transport and supported engine/model combinations remain the same.

The storage environment needs LMCache built with ``BUILD_MOONCAKE=1`` and compatible Mooncake SDK headers and libraries. Start the Mooncake master, metadata service and storage pool first. Use a reachable ``local_hostname`` without a port; Mooncake allocates a distinct port for each storage actor. Replace the endpoints in this TCP example with reachable service addresses, and pass the object as ``xavier_cache_backend_config``:

.. code-block:: json

   {
     "l2_backend": "mooncake",
     "cpu_bytes": 536870912,
     "storage_bytes": 10737418240,
     "read_timeout": 30,
     "mooncake_config": {
       "local_hostname": "storage-node",
       "metadata_server": "http://store-host:18080/metadata",
       "master_server_addr": "store-host:15051",
       "protocol": "tcp",
       "global_segment_size": 0,
       "local_buffer_size": 67108864
     }
   }

``storage_bytes`` bounds this actor's tracked remote cache capacity, together with ``cpu_bytes``; it is not a Mooncake cluster quota. At capacity, a new page is skipped and one least-recently-used owned object is scheduled for deletion. Only one deletion runs at a time, after outstanding LMCache writes drain; sustained traffic with new prefixes can therefore skip many new pages. Mooncake manages actual storage capacity and eviction; ``global_segment_size`` is the memory this client contributes. ``disk_path`` and ``disk_bytes`` apply only to filesystem storage and are rejected with Mooncake. ``protocol="rdma"`` additionally requires working RDMA hardware and drivers; LMCache registers the eagerly allocated L1 buffer.

Deployment, schema and cache-salt isolation still apply. vLLM uses a distinct storage namespace per replica rank; SGLang and TRT-LLM replicas share one supervisor-owned storage actor. Other deployments' objects are not discovered, and relaunching does not recover old entries. Cache misses, unavailable reads and timeouts fall back to local prefill. Graceful shutdown drains writes and deletes only this actor's tracked namespaced objects before closing its client. If cleanup fails or the process crashes, remaining objects are subject to Mooncake's eviction policy. Cleanup never explicitly deletes other clients' keys or stops the shared service. A client contributing memory withdraws that segment on close; use ``global_segment_size=0`` with a separate storage pool to avoid this.

S3, Redis, Valkey and Aerospike
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose one remote L2 backend for ordinary replicas or prefill history. In the LMCache launch example, replace the entire ``xavier_cache_backend_config`` with ``config`` below. Autoscaling still requires ``filesystem``.

.. code-block:: python

   backend = "s3"
   connections = {
       "s3": {
           "s3_endpoint": "s3://my-bucket.s3.us-west-2.amazonaws.com",
           "s3_region": "us-west-2",
       },
       "redis": {"host": "redis.internal", "port": 6379},
       "valkey": {"startup_nodes": "valkey.internal:6379", "ttl_seconds": 3600},
       "aerospike": {"hosts": "as.internal:3000", "namespace": "lmcache"},
   }
   config = {
       "l2_backend": backend,
       "cpu_bytes": 512 << 20,
       "storage_bytes": 10 << 30,
       f"{backend}_config": connections[backend],
   }

For S3, install ``awscrt`` and ``boto3`` on the Linux storage host and use the AWS credential chain. Only allow trusted users to set ``s3_endpoint`` at launch because the storage host signs requests to that endpoint with its AWS credentials.

Set ``s3_endpoint`` to ``s3://host[:port]`` or ``host[:port]``. Use a dotted hostname that includes the bucket name. Omit ``http://`` and ``https://``. S3 uses HTTPS by default. To use plain HTTP, set ``disable_tls=True`` in ``s3_config``.

Redis uses LMCache’s native ``lmcache_redis`` extension. For clusters or TLS, use ``valkey`` with ``valkey-glide-sync>=2.3.0`` and set ``cluster_mode`` or ``tls_enable``. Aerospike requires the C client and LMCache built with ``BUILD_AEROSPIKE=1``.

Keep credentials out of launch parameters. For password authentication, set the matching endpoint and credentials in the storage process environment. The endpoint must match the launch settings. Valkey authentication requires LMCache 0.5.8 or later within the supported range. For Aerospike authentication, set both the username and password.

.. code-block:: text

   redis      LMCACHE_RESP_HOST, LMCACHE_RESP_PORT
              LMCACHE_RESP_USERNAME, LMCACHE_RESP_PASSWORD
   valkey     LMCACHE_VALKEY_STARTUP_NODES
              LMCACHE_VALKEY_USERNAME, LMCACHE_VALKEY_PASSWORD
   aerospike  LMCACHE_AEROSPIKE_HOSTS
              LMCACHE_AEROSPIKE_USERNAME, LMCACHE_AEROSPIKE_PASSWORD

``storage_bytes`` and ``cpu_bytes`` limit the pages tracked per actor. Configure quotas and expiration on the storage service. Shutdown attempts to delete only the actor’s own objects. Relaunching creates a new namespace and cannot reuse old objects.

At capacity, Xavier skips new pages and runs at most one asynchronous deletion at a time. Locked objects and objects whose deletion failed or remains unconfirmed still count toward the limit.

If LMCache permanently disables the S3 connection, writes continue in L1 only. Existing S3 objects no longer limit new L1 writes. At shutdown, Xavier skips S3 deletion and logs a warning with the number of retained objects.

.. _xavier-cache-isolation:

Request-scoped cache isolation
------------------------------

.. versionadded:: v4.1.0

Pass ``cache_salt`` with each inference request to isolate prefix-cache reuse. Requests with the same salt can reuse compatible caches across replicas; different salts cannot reuse each other's cached prefixes. This covers the local engine cache, Xavier shared caches and retained history, and same-engine or cross-engine P/D for vLLM, SGLang and MLX. Both P/D roles receive the same salt; incompatible cache scopes are rejected before importing KV.

Ordinary TRT-LLM replicas also support ``cache_salt`` when the native ``generate_async`` method accepts it.

With the Xinference Python client, include ``cache_salt`` in ``generate_config``. With the OpenAI client, use ``extra_body``:

.. code-block:: python

   client.chat.completions.create(
       model="my-model",
       messages=[{"role": "user", "content": "Hello"}],
       extra_body={"cache_salt": customer_cache_salt},
   )

The same top-level field is accepted by the Completions, Chat Completions, Responses and Anthropic Messages endpoints, for streaming and non-streaming inference. A salt must be a nonempty string of at most 256 characters without control characters. Unsupported model engines reject salted requests rather than ignoring the field. Legacy vLLM V0 requires Xavier to use salts.

Choose a stable, unguessable salt for each intended sharing boundary. A trusted application or gateway should authenticate callers, derive the salt from its own customer identity, and overwrite any client-supplied salt. Xinference does not map salts to users or create a tenant database. Salt knowledge permits cache sharing within that scope; client-selected salts alone do not enforce customer identity.

Without a salt, requests keep the existing shared-cache behavior. Set ``XINFERENCE_REQUIRE_CACHE_SALT=1`` in the API server environment to reject inference requests without a salt; the default is ``0``. Enable this policy after all callers or an API extension supply salts. The policy applies to the four inference endpoints above and does not disable prefix caching.

Distribution wrappers can supply an authoritative salt through the optional synchronous ``cache_salt(request)`` extension hook, returning ``xinference.extensions.CacheSalt(value)``. The hook runs after model-access checks and may read identity prepared by authenticated API dependencies from ``request.state``. Its result overrides the request field. Configure the extension through ``XINFERENCE_EXTENSIONS``; provider failures, missing return values and multiple providers reject the request without falling back to the client salt. When no provider is configured, the request field is used. Extension hooks must remain non-blocking.

Cache salting limits prefix-cache timing inference across sharing boundaries. It does not provide separate model processes, memory quotas or complete timing-side-channel isolation. Changing a salt starts a new cache scope; existing entries remain subject to normal eviction.

TRT-LLM rejects requests that specify ``cache_salt`` if the runtime lacks this parameter or the replica uses ``kv_connector_config``, Xavier or native P/D.
