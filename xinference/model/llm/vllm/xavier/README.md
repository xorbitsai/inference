# Xavier developer notes

This document covers implementation, diagnostics and contributor validation. For installation, replica placement, supported models and cache settings, see the [PD separation user guide](../../../../../doc/source/user_guide/pd_separation.rst).

## Backend boundaries

Xavier and vLLM's native `NixlConnector` are separate backends. Selecting `vllm_transfer_backend_type="nixl"` uses the native connector; configuring `xavier_gpu_cache_bytes` does not select it.

The Xavier V1 connector supports vLLM 0.21.0 or newer. P/D requires xoscar[nixl]>=0.11.1 in both worker and model environments. The legacy V0 adapter remains for non-P/D deployments with vLLM below 0.11.0; versions 0.11–0.20 are unsupported. GPU integration CI pins vLLM 0.21.0 and NIXL 1.1.0. Match vLLM, Torch and NIXL versions: importing vLLM alone does not validate engine startup.

The native backend passes producer handoff metadata to the selected decoder and lets NIXL manage transfer completion and cache release. Failed handoffs fail the request rather than silently recomputing. `VLLM_NIXL_ABORT_REQUEST_TIMEOUT` bounds producer retention if a decoder never consumes a completed prefill. This path does not create Xavier collective actors or force eager execution. Parallel sampling is rejected because child requests cannot safely share one producer transfer lease.

## Cache ownership and transfer

P/D uses request-scoped GPU-to-GPU handoff by default, with no opt-in flag. The producer keeps its engine blocks until decoder reads and optional history copies finish. Independent history uses 256 MiB of GPU storage per replica by default and spills to CPU, bounded by engine KV block capacity. `xavier_gpu_cache_bytes=0` disables history while keeping direct handoff. CPU-history hits restore to the local GPU in per-layer batches; P-to-D traffic remains xoscar NIXL. Missing NIXL fails launch.

Unclaimed producer tickets expire after 120 seconds. D atomically claims a live ticket before reporting a remote hit; expiry is a scheduler miss, not a worker transfer error. Claimed tickets have a 600-second idle lease refreshed by scheduling retries and slab transfers. Active reads cannot expire. If a claim expires before or between slabs, the worker reports every destination block of that request through vLLM's load-error callback together with receive completion; the default Xavier recompute policy retries locally without exposing partial KV or crashing EngineCore. Other transfer/layout failures still propagate. Allocation marks the handoff consumed, so preempted decode requests recompute locally rather than rereading the ticket. Router cleanup abandons only unclaimed tickets, while allocated loads drain before release.

History uses one writer, a 64 MiB candidate-prefix cap (also limited by total history capacity), and a 10 ms soft deadline. Long prompts retain the leading admissible prefix instead of being skipped entirely; all engine blocks remain owned until the active chunk drains. `history_capacity_limited_blocks` counts candidates beyond the cap, `history_deadline_dropped_blocks` and `history_closing_dropped_blocks` count remaining candidates abandoned at the deadline or shutdown, and `history_skipped_requests` counts a busy writer. When both tiers are full, new content must be observed again before replacing retained blocks. Admission stops at the first rejected or capacity-limited prefix block. Cache and probation LRU order retain prefix heads longer than tails. History hit counters count unique blocks actually written by successful loads, not reservations or scheduling retries. Active leases prevent eviction. History is restored on P; routing still visits P before D. Direct handoff supports `n=1`.

The following snapshot-path details apply to hybrid deployments. Xavier CPU snapshots are keyed by prompt content, not reusable engine block IDs. Readers reserve complete snapshots during transfer; unavailable snapshots or cache pressure can cause a cache miss and local computation. Synchronous transfer errors propagate to the caller. Failed asynchronous restores follow the configured KV load failure policy. Only complete layers are published for remote reuse. CPU capacity is bounded by the engine's KV block capacity.

On Linux, same-host TP=1, PP=1 replicas can read complete packed CPU snapshots in block order when all layers share one cache group, device and dtype. The source validates the full layer layout and borrows the original bytes. The receiver reserves one shared slot of about 32 MiB and lazily adds a second for one batch of lookahead. Each slot includes its header in the 32 MiB budget. If the second slot is unavailable, reads continue serially. Incompatible rows, older peers and unreachable mappings use the existing layer path for the remaining blocks. Both synchronous and asynchronous restores can prefetch the next host batch during the current copy and scatter.

On Linux, Xavier automatically overlaps native CPU snapshot restores with decoding for eligible vLLM V1 hybrid replicas. This path requires TP=PP=1, one full-attention group, registered CUDA caches and the asynchronous receive failure API. It defaults to one in-flight KV load on vLLM 0.35 and newer. An explicit limit other than one disables this path.

A same-host remote hit can load asynchronously when its KV size exceeds the threshold and another running request has already produced output and is still decoding, including its last in-flight step. The scheduler checks live request state again on allocation retries and keeps the decision fixed after allocation. Single requests, prefill-only workloads, hits at or below the threshold, mixed-host sources and workers without a ready receiver keep synchronous loading.

Set `XINFERENCE_XAVIER_ASYNC_SNAPSHOT_THRESHOLD_MIB` in the model process environment before launch. The default is `32` (32 MiB). For example, `export XINFERENCE_XAVIER_ASYNC_SNAPSHOT_THRESHOLD_MIB=64` requires more than 64 MiB of remote KV. Use a non-negative integer without a unit suffix. Zero removes the size restriction for positive hits. All other eligibility checks still apply. Changes take effect on model relaunch and leave export batch sizes and shared buffer capacities unchanged.

If a synchronous read overlaps a background restore, the receiver actor lazily reserves one additional 16 MiB shared buffer plus its header. It falls back to tensor RPC if shared memory is unavailable.

The scheduler still reserves snapshots before allocation. A dedicated receiver owns its actor loop and CUDA stream. It waits for prior writes and export reads, then drains all scatters before releasing the lease and reporting completion, including after an abort. Only idle steps without forward work or new loads may wait up to 1 ms for progress. This can reduce stalls for ongoing requests while increasing time to first token for the incoming request. Actual overlap depends on how long the other requests keep decoding.

In the GPU-first path, engine caches are shared with the local TransferActor through CUDA IPC. Retained GPU snapshots use xoscar NIXL; CPU snapshots use batched Gloo transfers. The worker sets `UCX_MEMTYPE_CACHE=n` and defaults `UCX_TLS` to `tcp,cuda_copy,cuda_ipc`, preserving an explicit `UCX_TLS` setting.

The snapshot budget excludes the model, engine KV cache, persistent transfer buffers, temporary tensors and allocator overhead. Separate send and receive slabs allow a replica to serve a peer while loading from another. Slabs normally use up to 16 MiB each; a single larger block can require more. Persistent small views share their allocations. Each source rank must produce consecutive small batches before selecting the small view, avoiding repeated NIXL re-registration for alternating full/small batches.

GPU overflow demotes unleased snapshots to CPU. If both tiers have no evictable space, new snapshots are skipped. Layout mismatches and transfer failures propagate instead of silently converting data or promising recomputation. If staging fails, outstanding CUDA work is fenced before unpublished snapshots are discarded; synchronization errors still propagate.

P/D always uses asynchronous loads. In the hybrid snapshot path, when `xavier_gpu_cache_bytes` is set (including zero), KV loads execute asynchronously in the TransferActor so ready requests can continue decoding. Omitting the setting uses the CPU snapshot selection described above. Cancellation holds destination blocks and source leases until writes complete. Cleanup attempts every lease release and preserves the original load exception if cleanup also fails. Shutdown drains outstanding operations before releasing buffers and snapshot storage, and logs cache placement and transfer counters. Repeated close calls share one close task; the closed runtime remains a guard against remapping.

If the last request is aborted while an async load is pending, an idle vLLM EngineCore may not poll completion again until the next request arrives. Actor-side writes and source lease release continue independently, but destination block reclamation and connector-side completion cleanup wait for that next engine step or shutdown.

The connector accepts supported block-first and K/V-first layouts and rejects an ambiguous block axis. Shared null-block positions in allocated cache groups are omitted from destination mappings; conflicting writes to real destinations remain errors. Qwen3.5 text-only P/D additionally transfers each Gated DeltaNet cache group independently. Launch with `language_model_only=True`, `enable_prefix_caching=False`, `mamba_cache_mode="none"`, and `async_scheduling=False`. For recurrent models, Xavier defaults prefix caching and async scheduling off and rejects enabling either. On vLLM 0.21 it enables the hybrid KV cache manager for recurrent models only; explicit user settings are preserved. Keep that manager enabled for recurrent handoff. TP>1 and PP>1 require vLLM >=0.34; speculative decoding is rejected.

For recurrent models, P computes the first N-1 prompt tokens; D loads that exact recurrent state and computes the last token. P truncation is idempotent across scheduling retries. Attention tensors may contain several physical kernel blocks per logical block; zero-copy views keep those physical blocks within a single logical transfer unit. Tickets authorize source blocks separately for each layer, including both convolution and SSM state tensors. The engine retains all cache groups until transfer completion. One-token prompts recompute on D without transferring state.

Recurrent history reuse is currently disabled, even when a history budget is configured. Ordinary attention-block hashes cannot identify a reusable recurrent state at an arbitrary prefix boundary. Supporting historical reuse requires atomic snapshots of attention KV plus the recurrent state at the same token position. Full-attention history caching remains unchanged.

In the legacy V0 path, prefill replicas release only the requested completed sequence; ordinary hybrid and decode replicas retain automatic cleanup.

### Tensor-parallel and multimodal replicas

Ordinary replicas that share prefixes support TP>1 and multimodal prompts. With vLLM >=0.34, rank-aware native P/D, resident recurrent checkpoints, positive GPU history budgets and the specialized connectors (`PrefixConnector`, `CrossEngineConnector`, `XavierHybridGPUConnector`) also accept TP>1 and PP>1. Their existing text-only, model, dtype and parallelism constraints still apply. Data/context parallelism is not added by this change.

### Tensor and pipeline support

| Path | Rank coordination | Boundary |
| --- | --- | --- |
| Ordinary vLLM snapshots and lifecycle hints | Complete schemas and loads across TP × PP; bounded retention metadata | vLLM >=0.34 for PP and lifecycle discovery; multimodal support stays on the ordinary snapshot path |
| Ordinary vLLM retained GPU history | Independent packed rows with a per-rank share of the replica budget | Positive `xavier_gpu_cache_bytes`; CUDA/NIXL required |
| vLLM recurrent checkpoints and native P/D | Per-rank layer/cache-group maps, tickets, fences and completion | vLLM >=0.34 for TP/PP; recurrent P/D history reuse remains disabled |
| Canonical CPU prefix sharing | Assemble all layer/head fragments before publication; slice on read | CUDA engines may use different TP/PP layouts; MLX remains a single Metal worker |
| Canonical GPU P/D across engines | Validate all rank fragments before handoff and completion | Matching TP/PP **and layer partitions** required; no GPU resharding |

Host/Metal-to-parallel-CUDA P/D is not implemented. Canonical CPU prefix sharing with Metal is a separate path. Enabling TP/PP does not broaden supported model architectures, quantization, LoRA or speculative decoding. Xinference's launcher still requires the allocated GPU count to match the engine's rank count; the opt-in probes' colocated rank mapping does not change deployment placement.

The bounded fragment assembler reserves complete canonical pages, expires partial publications and checks replicated KV heads for conflicting bytes. Incomplete pages are never visible. GPU handoff completion is the intersection of all ranks; a rank cannot release another rank's source pages. Shutdown and cancellation drain copies before dropping IPC views or transfer buffers.

### Validation and outstanding GPU checks

The following are correctness checks on two RTX 3090 Ti cards, not throughput measurements. TP=2/PP=2 vLLM probes colocate four logical ranks on two devices (`0,1,0,1`).

| Check | Observed result |
| --- | --- |
| Ordinary vLLM TP=2/PP=2, equal cache pressure | Agent resume: 64 cached tokens without lifecycle hints, 256 with hints; both answer `Mars`; another salt starts at 0 |
| Loaded Qwen3.5-0.8B recurrent TP=2/PP=2 | Cold 0, warm 768 cached tokens; equal `Mars` output; all four ranks publish checkpoints |
| Native rank-local CUDA IPC/NIXL TP=2/PP=2 | Direct P/D, history restore and recurrent checkpoint payloads are bitwise equal; retained history survives source-slot overwrite and stays within its 128-byte probe budget |
| Canonical GPU fragment transport TP=2/PP=2 | Bitwise equal, 64 imported tokens, 32,768 GPU bytes, 0 host bytes |

Loaded vLLM dense P/D produced matching tokens, but its transport-counter acceptance check still needs a rerun. vLLM 0.34 deliberately reports P-side cached tokens on D (`remote_prefill_cached_tokens`), so a cold P can correctly produce a D cached-token count of zero after a successful transfer. The probe checks every source rank's wire bytes, every destination rank's completed batches, and ticket cleanup instead of treating this counter as proof of transfer.

Remaining hardware acceptance: rerun loaded dense and recurrent vLLM P/D, loaded cross-engine P/D and recurrent CPU offload. The GPU host became unreachable before these checks finished. These combinations have regression coverage but are not claimed as fully GPU-validated.

Opt-in reproduction helpers live in `benchmark/`: `agent_cache_parallel_probe.py`, `xavier_hybrid_parallel_probe.py`, `xavier_pd_parallel_probe.py`, `xavier_rank_handoff_probe.py`, `xavier_canonical_parallel_probe.py`. Supply reserved devices, a local model path and an output path; these probes do not provision production replicas.

With TP>1 Xavier lets vLLM start its multiprocessing executor. Every TP worker has its own connector and KV tensors, while the scheduler connector and the replica's TransferActor remain single. A worker keeps its caches under rank-qualified names (`layer@tp2`) and exposes them to the rest of Xavier as one packed row per block: the bytes of all of its cache tensors, stored under a single name such as `rows-<layout digest>@tp2`. A rank can hold many small tensors per block, and storing, publishing and transferring rows keeps the work proportional to blocks rather than to blocks times tensors. The digest covers the tensors' names, shapes and dtypes, so replicas whose ranks pack different caches have different schemas and never exchange rows. One snapshot store holds the rows of all ranks under the same content key. Workers register their schemas separately; the replica has no schema until every rank has registered, and until then workers neither stage nor publish, because a backend such as LMCache is only created from the complete schema. A block is published to the tracker only when the rows of all ranks are staged, whichever worker delivers last. Consumers load the row of their own rank, so replicas must use the same TP size: a different size is a schema mismatch and therefore a miss.

The TP host snapshot path stages rows on each worker so its actor does not wait on GPU work queued behind a TP collective. Each worker gathers the rows on its device in the step that computed them and starts an asynchronous copy to page-locked host memory, at most 32 MiB of leading blocks per step and two copies in flight; it does not wait for the copy. A later step moves a finished copy into same-host buffers the worker owns in `/dev/shm` and sends the actor a request it does not wait for. The actor copies the rows on a thread, since it shares its event loop with the model's request handling, publishes complete blocks, and its reply frees the buffers. Every rank sees the same requests and keeps the same leading blocks; blocks left out are staged when a later request repeats them. A worker remembers for a few seconds which rows the actor confirmed and afterwards asks again with its next request, so rows of evicted blocks are staged again. Only an acknowledged request returns its buffers to the pool. When the reply is lost the actor may still be copying them, so the worker retires and replaces them, and the actor drops rows whose lease changed during its copy. If `/dev/shm` has no room for the replacements the pool shrinks: later steps are sized for it, and a copy that no longer fits it goes through actor RPCs. An idle replica completes a pending handover with its next engine step. When the buffers cannot be reserved or attached, or one row exceeds a buffer, the worker sends the rows through actor RPCs and waits, as on platforms without `/dev/shm`.

A worker releases only its shard of a read lease; the lease is released once every shard has, and the scheduler still releases it when the request finishes. Each rank has its own same-host receive buffer. A peer on the same host writes the requested rows into that buffer itself, on a thread, so the ranks of a replica read in parallel. Peers that cannot attach the buffer, for example on another host, send over Gloo; Gloo pairs sends and receives between two ranks in order, so those reads are serialized per peer.

Only cache groups that vLLM marks prefix-cacheable are stored and loaded. Per-request state, such as DeepSeek-V4.1 compressor ring buffers and replayed sliding windows, is neither content-addressed nor block-aligned; vLLM rebuilds it by replaying the tail of the hit. The scheduler may accept fewer tokens than offered when it aligns a hit; only blocks inside the accepted range are loaded. Shared groups must use the same block size when TP or PP exceeds one or inputs are multimodal. On vLLM 0.35 and 0.36, this rule also applies to single-GPU text models with prefix-cacheable sliding windows. Layers that alias another layer's cache tensor are transferred once.

On vLLM 0.35 and 0.36, prefix-cacheable sliding windows require Xavier CPU snapshots on ordinary replicas (`hybrid` role). Omit `xavier_gpu_cache_bytes`. You can also set it to `0` for a single replica or when TP or PP exceeds 1. Xavier rejects P/D roles, positive GPU budgets and `0` on multiple unsharded replicas at launch. In this CPU snapshot mode, Xavier skips a sliding-window snapshot position if any shared group has already evicted its block.

Blocks covering multimodal placeholders add each overlapping item's identifier and block-relative offset to the content key, as vLLM's own block hashes do. Placeholder tokens alone would make different images share a key.

Ordinary TP replicas on vLLM 0.34 or newer can read live engine KV over xoscar NIXL. Each source rank packs its rows into a transfer buffer on its device. The scheduler revokes an offer before reassigning any source block that it references. Revocation waits for local GPU gathers, and the send buffers remain valid during the network copy. GPU misses use the CPU snapshot or LMCache path. There is no retained GPU snapshot pool for ordinary TP, so omit `xavier_gpu_cache_bytes`.

Snapshot capacity is still counted in engine blocks, but one block now holds every TP shard: host memory can approach the KV cache of all GPUs in the replica.

## Request routing and lifecycle

Ordinary snapshot replicas on vLLM 0.34 or newer support Agent cache lifecycle
hints with TP and PP, using native storage or LMCache. The scheduler records
completed sessions' prefix-cacheable block IDs and hashes. Waiting sessions move
only their still-cached, unreferenced blocks toward the eviction queue's tail;
all tensor and pipeline workers keep their existing completion and transfer
fences. Tracking holds at most 4096 block references per replica. Finished,
expired or overwritten prefixes lose this preference without deleting shared
KV or reserving GPU capacity. Omit `xavier_gpu_cache_bytes` and
`xavier_cache_bytes`, and leave engine prefix caching enabled.

The PD router issues a one-output-token prefill subrequest without changing the decoder's generation settings. Routing becomes available only after the replicas and transfer components are ready. Aborts reach both roles. Deployment termination also removes the PD router and Xavier's rank-zero coordinator, collective manager and block tracker.

### Snapshot discovery and the block tracker

One `BlockTracker` actor per Xavier deployment holds the shared snapshot directory, GPU-prefix offers, live TP-shard locations and routing prefixes. Snapshot locations are stored as per-rank bitmasks, and the tracker answers ordinary queries as per-rank `(block id, placeholder)` arrays. The compact protocol picks a source rank deterministically from the block content hash, so blocks spread uniformly over the available replicas while repeated reads of one block prefer the same replica. A connector uses this compact format when the tracker implements it and falls back to the older tuple protocol for the rest of its lifetime otherwise, so a rolling upgrade can mix versions. When vLLM exposes its async KV queue (`max_num_inflight_kv_loads`), ordinary CPU-snapshot replicas discover a remote prefix from a background lookup instead of blocking the scheduler thread, and lookups arriving in the same scheduling window are coalesced into one tracker call. Without the async queue the connector keeps the synchronous probe. In async mode `may_load_async` answers true while discovery is deferred even though the KV load itself stays synchronous; this parks the request in vLLM's async KV queue so the scheduler keeps polling it, which also means those requests bypass cache-aware admission reordering.

Native NIXL routes are owned by the supervisor, so worker restart requires deployment relaunch; model-subprocess recovery on a live worker re-registers its PD route. Each native replica receives a dynamically allocated side-channel port, including after recovery. Host discovery and explicit interface configuration are documented in the user guide.

## Profiling

Set `XINFERENCE_XAVIER_PROFILE=1` in the model process environment and collect server logs. From the repository root:

```bash
python benchmark/analyze_pd_profile.py server.log --output profile.json
```

Profiling synchronizes CUDA and adds logging overhead. Run it separately from throughput benchmarks. Timings are nested: `load_rpc` includes actor timings, and `actor_receive` includes `gloo_receive`. Do not add nested totals or interpret Gloo receive wait as isolated network time.

## Backend comparison

From the repository root:

```bash
python benchmark/benchmark_pd.py --help
```

Supply launch JSON with model settings and P/D placement, plus a JSONL workload of chat request bodies. The runner compares ordinary hybrid replicas, Xavier and native NIXL sequentially using the same GPU allocation and workload. It records per-request results, TTFT, average time per output token after the first token (TPOT), latency percentiles and throughput under the selected latency limits.

Repeated workload entries exercise warm prefix reuse; distinct prefixes exercise cold requests. Verify actual cache-hit counters before attributing gains to Xavier history rather than the engine's own cache. Two GPUs cover 1P1D versus two hybrid replicas; 2P2D requires four independent replica GPUs. Record model/runtime versions, cache budgets and hardware with results. Diagnostic timings and historical measurements should not be presented as current-head serving benchmarks.

## Two-GPU integration test

### Multiple P/D replicas sharing GPUs

Run the opt-in multi-replica test with a small full-attention model:

```bash
XINFERENCE_ALLOW_MULTI_REPLICA_PER_GPU=1 XINFERENCE_TEST_PD_MULTI_GPU=1 \
  python -m pytest -v xinference/model/llm/vllm/xavier/test/test_pd_multi_gpu.py
```

The test covers 2P1D, 1P2D and 2P2D for Xavier and native NIXL. All producers
share GPU 0 and all decoders share GPU 1, with a 0.35 engine memory budget per
replica. The existing `XINFERENCE_TEST_PD_MODEL_PATH`, model name and size
overrides apply. It checks request-specific answers, streaming, eight concurrent
requests, actual KV loads and Xavier history restoration with engine prefix
caching disabled. For 2P2D it also removes and re-registers one decoder route:
equal-length round robins otherwise cover only two of the four P/D pairs.
This changes route registration, not the decoder process, and is not a crash
recovery test. `MULTI_PD_RESULT` records observed pairs and request counts.

The manually triggered **PD GPU integration** workflow includes these cases
and uploads each deployment's isolated evidence log.

This setup validates multi-replica behavior on two GPUs. The colocated engines
share compute and memory bandwidth, so its performance does not establish
four-GPU scaling.

### Multi-replica routing measurements (2026-10-05)

A separate prefix-affinity prototype was compared with Xavier round robin on
two RTX 3090 Ti GPUs (NVLink NV3), with 2P on GPU 0 and 2D on GPU 1. The model
was Qwen2.5-0.5B-Instruct FP16, using vLLM 0.21.0, xoscar 0.11.1 and NIXL 1.1.
Each replica used a 0.35 GPU memory fraction, eager execution, disabled engine
prefix caching and the default 256 MiB Xavier GPU history. All four transfer
pairs were warmed before measurement; output length was 16 tokens.

| Workload, concurrency 8 | Round-robin requests/s | Affinity requests/s | Round-robin TTFT p95 (ms) | Affinity TTFT p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 12 prefixes, about 1,840 input tokens | 33.61–34.68 | 33.85–34.08 | 154.3–159.1 | 156.2–157.3 |
| 12 prefixes, mixed input lengths | 33.71–34.79 | 33.75–34.01 | 173.7–179.1 | 177.8–182.0 |
| 20 prefixes, GPU history capacity pressure | 32.19–33.00 | 32.32–32.45 | 173.8–176.0 | 175.7–177.0 |

Ranges are the two repetitions of each policy in ABBA order. The first two
profiles ran 2,400 concurrent requests each per deployment, after 12 cold and
36 sequential repeated requests. Mixed inputs were approximately 500, 900,
1,800 and 3,200 tokens and followed the fixed-length profile without clearing
history. Capacity pressure used 20 cold, 60 repeated and 1,200 concurrent
requests per deployment. The 20-prefix KV working set is about 430 MiB: larger
than one producer's GPU history budget, but smaller than the combined budget.

All 24,704 accepted measurement requests succeeded. Across 805 one-second GPU
process samples, no foreign processes were observed after excluding explicitly
recorded idle daemons. Interfered pressure cases were discarded and rerun,
which introduced extra gaps between the valid ABBA cases. Process sampling is
not a hardware reservation. DEBUG evidence logging affects absolute rates;
shared-GPU results do not establish four-GPU scaling. These comparisons concern
Xavier scheduling policies, not Xavier versus native vLLM NIXL performance.

Sequential fixed-length reuse improved TTFT p95 from 107.4–109.6 ms to
85.3–85.9 ms. Under capacity pressure, affinity reduced CPU history restores
from 54,340–54,620 blocks to 36,392–42,298 blocks per 1,200 requests, but total
GPU-plus-CPU restores also fell slightly. CPU read reduction alone is therefore
not an end-to-end gain. Concurrent throughput and tail latency did not improve
consistently, so production routing remains round robin.

Under the sustained workloads, median P RPC time was about 33–39 ms, while the
interval from P completion to the first D response was about 64–67 ms. That
interval includes RPC, decode queueing, KV load and first execution; it must not
be labeled pure transfer time. Further optimization requires separating these
costs and accounting for actual cache residency and work size in scheduling.
The [experiment source](https://github.com/qinxuye/inference/blob/d7db34a77849198323e5cf2e08dc7d40e22baa7c/benchmark/tests/test_pd_affinity_gpu.py)
contains the opt-in runner and GPU contention checks. The Xavier README on
that branch documents reproduction settings.

### One producer and one decoder

Use two free NVIDIA GPUs and the pinned vLLM environment, with NIXL installed. Run from the repository root:

```bash
XINFERENCE_TEST_PD_GPU=1 python -m pytest -v \
  xinference/model/llm/vllm/xavier/test/test_pd_gpu.py
```

The test runs default Xavier direct handoff with tiered history, Xavier with history disabled, and native NIXL in real subprocesses, with one GPU per role. It checks streaming and non-streaming responses, repeated prompts and four concurrent requests, then terminates the deployment. Local prefix caching is disabled. Exact repeated-text checks are restricted to native NIXL and Xavier with history disabled; fixed-prefix and raw-bit history tests cover history reuse separately. Xavier requires producer registration and successful async completion logs from `get_finished`, and the default-history case requires a positive P-side history restore for each repeated prompt; native NIXL requires `calling _read_blocks` and completed receive logs, including the concurrent requests.

For locally cached weights, set `XINFERENCE_TEST_PD_MODEL_PATH`, `XINFERENCE_TEST_PD_MODEL_NAME` and `XINFERENCE_TEST_PD_MODEL_SIZE` to the path and registered model name/size. The manually triggered **PD GPU integration** GitHub Actions workflow runs the same test on a selected two-GPU runner.

### Qwen3.5 recurrent-state regression

Set `XINFERENCE_TEST_PD_RECURRENT_GPU=1` and
`XINFERENCE_TEST_PD_RECURRENT_MODEL_PATH` to a local Qwen3.5-0.8B checkpoint,
then run `test/test_pd_recurrent_gpu.py`. This opt-in test compares Xavier and
native NIXL P/D against standalone greedy outputs for short and long prompts,
including repeated and concurrent requests. It requires actual transfer logs.
The test uses BF16, TP=PP=1, text-only mode and no prefix caching; it does not
establish recurrent history-cache support or a throughput advantage.

Native NIXL's GDN support landed in vLLM PR #41869 and is included in
vLLM 0.22.0. Stock vLLM 0.21.0 rejects GDN in its convolution-state transfer
setup. The native leg of the regression requires 0.22.0 or newer; Xavier's
custom handoff continues to support 0.21.0.

### Hybrid CPU prefix sharing

For ordinary hybrid replicas using a native CPU budget, vLLM owns the
attention chunks and the corresponding recurrent checkpoints. On Linux the
cache actor maps an anonymous file in `/dev/shm` sized for the budget.
It backs the header and one page at startup. New writes reserve additional
pages before assigning slots. A failed allocation leaves existing mappings
intact and limits writes to the slots already backed. The high-water mark
persists until teardown. `reserved_bytes` excludes the header.
Replicas that can map it copy directly between shared slots and vLLM's
private CPU staging rows. Remote replicas still use byte RPCs against the
same store. If initial allocation or attachment fails, the replica uses
the RPC path. There is no second resident copy of the shared cache.

A transfer pins its read slots or reserves unpublished write slots. The
copy thread keeps a private pipe open until all CPU copies finish. Lost
reservations are reclaimed on subsequent transfers once that marker is
gone. A timeout alone never permits reuse. Only complete promotions are
reported to vLLM, which owns the subsequent GPU transfer and CUDA fences.

Ordinary offload lookups run through vLLM's synchronous batch callback.
Xavier drains the lookup loop before each callback returns, so it does
not depend on how vLLM starts or stops its threads. Queries can bypass
queued copies and may miss unpublished pages. Replica scale-in keeps
lookups on the serial transfer queue.

For tiered hybrid prefixes, Xavier polls the GPU directory before admitting
a CPU promotion. It remembers a GPU miss while vLLM retries the same local
prefix, then clears it at allocation or request completion. A different
local match probes again. A recurrent checkpoint can only be restored at
the exact published token boundary, including partial checkpoints.

With vLLM's per-layer KV API (0.35), leave `prefix_match_unit` unset for
hybrid GPU sharing. Xavier uses vLLM's native scheduler and whole recurrent
checkpoints for both GPU lookup and CPU fallback. A request sharing 1,792
tokens on a model with 576-token blocks can reuse 1,728 tokens and recompute
the suffix. A branch at 1,728 can reuse that same checkpoint. The legacy
group API retains its existing alignment policy.
