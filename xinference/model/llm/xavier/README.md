# Xavier parallel engine adapters

This describes SGLang, TRT-LLM and the shared canonical transport. vLLM-specific
integration and its probes are documented in `../vllm/xavier/README.md`.

## Engine requirements

- SGLang ordinary HiCache TP/PP uses the multi-pool registration API in SGLang
  >=0.5.23. Every pipeline stage registers its local layout before publication.
  Pool names include the stage; tensor-sharded pages include the TP rank.
  Replicated MLA pages retain one writer. The deployment has one storage budget.
- SGLang GPU P/D registers every layer/head fragment with the directory. It maps
  engine-owned allocations using CUDA IPC instead of Torch allocator metadata,
  opens each unique allocation once and drains transfers before closing handles.
  Sender construction supports both the earlier and updated 0.5.23 API.
- TRT-LLM >=1.4.0rc3,<1.5 supports ordinary sharing and Xavier P/D with tensor
  and pipeline parallelism. Each MPI worker publishes its own layers/KV heads.
  Existing BF16 dense Qwen3, CP=1, no offload/quantization/LoRA/speculation guards
  remain. Allocate TP times PP devices. Older runtime adapters keep their guards.
- TRT-LLM P/D uses contiguous V1 KV pools for CUDA IPC. Pipeline execution loads
  and fences KV before forward, publishes before freeing pages, and polls
  completion even on idle iterations. Request identity propagates from the API
  process to MPI workers; cancellation cannot release pages during active reads.

## Shared protocol

Canonical CPU prefixes are immutable full-model pages. Workers submit layer/head
fragments using one deployment-generated writer identity per replica. Publication
requires complete coverage; replicated heads must agree byte for byte. Partial
writes use a bounded arena and expire. Consumers can slice complete pages for a
different CUDA TP/PP layout.

Canonical GPU P/D validates every rank before handoff. Source and destination
must have identical TP/PP and layer partitions; GPU resharding is not implemented.
Directory completion counts a request only when all child rooms complete. Source
ownership and destination writes remain fenced during failure and cancellation.
MLX stays a single Metal worker. Metal/host-to-parallel-CUDA P/D is not implemented;
canonical CPU prefix sharing with Metal is a separate path.

The protocol directory is currently located at `../sglang/xavier/directory.py`,
but is shared by CUDA engine adapters. `parallel.py`, canonical byte assembly,
CUDA IPC helpers and their tests do not implement an engine's scheduler policy.

## Hardware evidence

To check local transfer latency and loopback traffic without loading a model,
see [Diagnosing local Xavier GPU handoffs](../../../../benchmark/README.md#diagnosing-local-xavier-gpu-handoffs).

Two RTX 3090 Ti cards, Qwen3-0.6B BF16 and TRT-LLM 1.4.0rc3 were used for loaded
Xavier P/D correctness checks. TP=2/PP=1 and TP=1/PP=2 were tested separately:

| Check | Result for each topology |
| --- | --- |
| Generated token IDs | Exactly match full local prefill |
| Prompt/imported tokens | 169 / 168 |
| GPU/host bytes | 22,020,096 / 0 |
| Active handoffs after cleanup | 0 |

The canonical GPU fragment probe also passed TP=2/PP=2 with bitwise equality,
64 imported tokens, 32,768 GPU bytes and no host staging. It is a transport probe,
not loaded cross-engine generation or a throughput benchmark.

Remaining hardware acceptance includes retrieving/rerunning SGLang TP=2 P/D,
SGLang PP=2 P/D and loaded cross-engine P/D. The GPU host became unreachable
before these checks finished. Native engine startup alone is not proof of a
successful handoff. Record directory GPU bytes, imported tokens, exact outputs
and cleanup state.

Use `benchmark/xavier_trt_parallel_probe.py`,
`benchmark/xavier_canonical_parallel_probe.py` and the opt-in
`../sglang/tests/test_xavier_gpu_pd.py` for reproduction with reserved devices
and local model checkpoints. No production model or deployment is provisioned.
