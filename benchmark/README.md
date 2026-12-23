# Benchmarking Xinference

## Downloading the ShareGPT dataset

You can download the dataset by running:
```bash
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
```

## Benchmarking latency

This tool will sample prompts from dataset, and run benchmark with serialized requests.

```bash
python benchmark_latency.py --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
                            --tokenizer /path/to/tokenizer \
                            --num-prompts 100 \
                            --model-uid ${model_uid}
```

## Benchmarking serving

This tool will sample prompts from dataset, and run benchmark with parallel requests.

```bash
python benchmark_serving.py --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
                            --tokenizer /path/to/tokenizer \
                            --model-uid ${model_uid} \
                            --num-prompts 100 --concurrency 50
```

It can also generate synthetic prompts without a dataset, similar to vLLM's
random benchmark mode:

```bash
python benchmark_serving.py --dataset-name random \
                            --tokenizer /path/to/tokenizer \
                            --model-uid ${model_uid} \
                            --input-len 1024 --output-len 128 \
                            --random-range-ratio 0.2 \
                            --num-prompts 1000 --concurrency 50 \
                            --stream --ignore-eos
```

## Comparing SGLang PD paths

For a comparison through the same Xinference API and P/D router, run the
controlled benchmark on an idle two-GPU host:

```bash
python benchmark/benchmark_sglang_pd.py --model-path /path/to/Qwen2.5-0.5B-Instruct \
    --source-commit "$(git rev-parse HEAD)" --output-dir /tmp/sglang-pd-controls \
    --trials 2 --requests 300 --overlap-rounds 2
```

Install SGLang >=0.5.21, `nixl` and `xoscar[nixl]>=0.11.1` in worker and model
environments. The script starts a fresh server for each backend and trial,
reverses backend order on alternate trials, primes twelve mixed short/long
chat requests, measures C16/C32 throughput, and injects 32 cold long prompts
after eight 1024-token background decodes start. It records actual output
lengths, transfer counters, source hashes, runtime versions and GPU-process
snapshots; any unrelated GPU workload during sampling rejects the trial.
Use `--idle-pid` only for a verified idle CUDA context. The native launch selects
`transfer_backend_type="nixl"`; Xavier remains the default.

Both backends use FP16, eager execution, page size 64, identical model weights
and the same memory fraction and KV capacity (`--kv-tokens 524288`). Requests ignore EOS and override chat-family stop
strings with an unused marker; the script requires exactly 64 output tokens for
throughput/cold arrivals and 1024 for background decode.
The warm set primes prefill's local radix cache. SGLang decode radix caching is
disabled for both transports, so requests still transfer their full prompt KV.
Historical vLLM controls enabled prefix caching in both replicas; their warm
cache behavior differs from this SGLang workload.
The historical vLLM BF16 numbers are a workload reference, not a direct
cross-engine performance baseline. SGLang Xavier GPU P/D currently retains no
history, so this test does not measure the vLLM tiered-history benefit.

`benchmark_pd.py` accepts a Xinference launch JSON with explicit P/D placements
and a JSONL workload of OpenAI chat or completion request bodies. Use completion
prompts when comparing the transfer paths without differences in chat templates.
Run ordinary replicas and
Xavier PD sequentially against an otherwise idle server. SGLang Xavier P/D uses
GPU-to-GPU NIXL transfer and the native SGLang P/D lifecycle; omit CPU HiCache
settings and `xavier_cache_bytes` from the launch JSON. Install
`xoscar[nixl]>=0.11.1` in worker and model environments:

```bash
python benchmark/benchmark_pd.py --endpoint http://localhost:9997 \
    --launch sglang-launch.json --workload workload.jsonl --output xavier.json \
    --modes hybrid xavier --concurrency 1 4 --repeats 1
```

For a standalone native baseline, launch SGLang's prefill/decode workers and router separately, using
the same weights, tokenizer, dtype, GPU placement and token/memory limits.
With no Xinference model replicas running, measure that existing router:

```bash
python benchmark/benchmark_pd.py --endpoint http://localhost:9997 \
    --launch sglang-launch.json --workload workload.jsonl --output native.json \
    --modes sglang-native --native-sglang-endpoint http://localhost:8000 \
    --native-sglang-model /path/to/model --concurrency 1 4 --repeats 1
```

The native mode never launches or terminates external models. Record the native
server arguments and transport version alongside the results. The runner
reports TTFT, TPOT, latency, output throughput and errors using the same
measurement code for both endpoints. Use disjoint prompts or flush caches
between independent cold runs; repeated prompts and later concurrency runs may
reuse cache. Kernel warmup uses a separate prompt.

## Diagnosing local Xavier GPU handoffs

Use `xavier_local_handoff_probe.py` on an idle Linux host with two reserved
CUDA GPUs. It sends synthetic BF16 pages from the TRT-LLM layout on device 0
to the vLLM layout on device 1 through Xavier's NIXL actors. It needs an
installed Xinference checkout, CUDA PyTorch, `cuda-bindings` and
`xoscar[nixl]>=0.11.1`. No model checkpoint is needed.

Run from the repository root. The first command uses Xavier's default transport
list explicitly. Inspect `p2p_01_10` in the result before trying another list.

```bash
CUDA_VISIBLE_DEVICES=0,1 UCX_NET_DEVICES=lo UCX_TLS=tcp,cuda_copy,cuda_ipc \
  python benchmark/xavier_local_handoff_probe.py --output default.json
```

If **both** peer access checks are false, compare the following on the same
GPUs in a fresh process. The first run adds shared memory as a control. The
second also removes the UCX CUDA IPC transport. The engines' local CUDA IPC
mappings are independent of this setting.

```bash
CUDA_VISIBLE_DEVICES=0,1 UCX_NET_DEVICES=lo UCX_TLS=tcp,cuda_copy,cuda_ipc,sm \
  python benchmark/xavier_local_handoff_probe.py --output with-sm.json
CUDA_VISIBLE_DEVICES=0,1 UCX_NET_DEVICES=lo UCX_TLS=tcp,cuda_copy,sm \
  python benchmark/xavier_local_handoff_probe.py --output without-ipc.json
```

Each run verifies one warmup and eight measured transfers of 64 MiB by default.
Use `--pages 1` for 8 MiB. Reverse `CUDA_VISIBLE_DEVICES` and use new filenames
to check the other direction. The probe verifies the page bits, untouched slots
and transfer counters. Only the receive RPC contributes to `receive_ms_p50`.

`loopback_tx_over_kv` divides the total loopback TX bytes during measured
receives by their total logical KV bytes. A value near one suggests investigating
loopback traffic even when Xavier reports zero host bytes. The counter includes
control traffic and other processes in the same network namespace. It can exceed
one and cannot identify a UCX protocol. Missing or reset counters yield `null`.

Keep these settings local to the probe. They restrict UCX transports and the
loopback device cannot reach another host. Before changing a deployment, verify
generated outputs and throughput separately at the intended concurrency.

## Benchmarking embeddings

Launch an embedding model first, then use its model UID:

```bash
python benchmark/benchmark_embedding.py --host localhost --port 9997 \
    --model-uid bge-m3 --num-query 1000 --concurrency 32
```

The default dataset is `clue/tnews`. Each request contains one sentence, so
concurrent requests can exercise server-side batching. Repeat with concurrency
1, 8, 32, and 64 while inspecting the server's batch logs.

The benchmark reuses HTTP connections and sends each selected input once.
`--num-query` caps the number of dataset rows used; it does not repeat a smaller
dataset to reach that count. Up to five warm-up requests are excluded from the
results. Timing ends after all measured requests finish, and throughput counts
only successful requests. Successful and failed request counts are reported
separately; use `--print-error` for failure details.

## Benchmarking long context serving

This tool will generate long prompts to sort random numbers, according to specified context length.

```
python benchmark/benchmark_long.py --context-length ${context_length} --tokenizer /path/to/tokenizer \
							--model-uid ${model_uid} \
							--num-prompts 32 -c 16
```

## MLX Xavier cache and P/D

On Apple silicon with `mlx-lm>=0.31.2`, compare ordinary MLX replicas, shared
Xavier, and Xavier P/D through the same OpenAI API:

```bash
python benchmark/benchmark_mlx_xavier.py \
  --model-path /path/to/fp16/Qwen2.5-0.5B-Instruct \
  --output artifacts/mlx-xavier --requests 8
```

Use unquantized **FP16** safetensors for all modes. Xavier converts weights to
FP16; using BF16 for ordinary replicas would change the comparison. Each mode
starts a private server with two independent model processes and keeps the
default local prompt cache enabled. The script records cold and repeated-prompt
TTFT, latency, output throughput, actual cached tokens, greedy output equality,
and shared-cache reads/leases. These are sequential requests on one shared Metal
GPU, not a multi-host or NVIDIA-to-Mac network benchmark.

## Common Options for Benchmarking Tools

- `--stream`. You can enable streaming responses by using the option, which is useful for real-time data processing and receiving incremental data without waiting for the entire dataset to be processed. 

- `--print-error`. For troubleshooting and more detailed output, the option can be used to print detailed error messages if any errors are encountered during the execution. 

These options are available for use in all benchmarking tools provided in this suite, enhancing flexibility and providing essential debugging information.

## Mixed prefill load

Use a dedicated streaming chat endpoint with enough context for 40,000 words
and the chat template. Set `PREFILL_API_KEY` or give separate test organizations
`PREFILL_COLD_API_KEY`, `PREFILL_AGENT_API_KEY` and `PREFILL_SHORT_API_KEY`.
The script uses synthetic text and prints aggregate statistics only.

```bash
python benchmark/prefill_mix.py --url http://localhost:9997/v1/chat/completions \
    --model demo --seconds 120 --cold-rpm 30 --agent-rpm 12 --short-rpm 60
```

1. Keep GPU count and model settings fixed. Start with `--cold-rpm 0` to
   establish short and agent TTFT. Repeat with 30, 60 and 90, first with
   `prefill_admission=false` and then with the default launch settings.
   Keep the same batch budget in both runs.
   Reset caches between runs or change `--seed` to avoid reusing cold suffixes.
2. Each enabled long group warms one prefix. Cold requests share 700 words,
   agent requests share 36,000 and short prompts have 512–2,000 words.
   Check the server's actual prompt length and cache fraction. A missing cache
   breakdown produces null cache and uncached throughput measurements.
3. Compare successful short and agent p95 TTFT to the no-cold baseline.
   `rate_limited_fraction` counts both HTTP 429 responses and rate-limit errors
   sent over SSE after HTTP 200 (`stream_rate_limited`). Check incomplete
   streams and other stream errors separately. Aim for at most twice baseline
   p95, continued cold completions and at most 5% throughput loss
   against an unrestricted run at the same offered load. Report rejected
   work alongside latency. These are proposed acceptance criteria.

Ordinary vLLM replicas classify 16,384 or more estimated uncached input
tokens as a large prefill. At first output, reported cache hits determine
throughput, tenant accounting and the TTFT class. For 40,000 input tokens,
36,000 hits leave 4,000 tokens, while 704 hits leave 39,296. Output tokens
do not enter this calculation. For multimodal prompts the initial estimate
excludes additional image and video tokens.

`prefill_admission.max_long` optionally caps active long prefills. Engine
sequence limits still apply. With a finite `request_limits` or replica concurrency
limit of N ≥ 2, running and queued long prefills together can use at most
`N - 1` slots. Extra long requests are rejected immediately to keep one slot
available for short prompts. With N = 1, one long request can still run.

Admission counts work until the first generated token. Compare `active_long_prefill_tokens` and
`prefill_budget_tokens` (-1 means unrestricted). The following heuristics
are starting points to check against the actual model and traffic.

- Reserve KV headroom when the engine reports capacity. A scheduler backlog
  or KV usage at `kv_high_percent` (default 90) stops additional long work
  as existing requests drain. One queued head can progress when no long
  prefill is running, even if that request exceeds the current budget.
- While short prompts await first output, use measured cold tokens per busy
  second times `short_ttft_target_ms` in seconds. By default the target is
  twice the smoothed short TTFT. The first sample and subsequent updates
  require an empty long queue and no active long prefills.
  Slow samples reduce the window to at most half the current token load for
  a target interval. Recovery probes on each long first token or after
  one second without progress. The default step is one long threshold.
  With no pending short prompt and no slow-prompt penalty, a probe can
  grow by up to one second of recently measured uncached throughput.
  Extra credit can accumulate between probes while the current fair head
  waits. Each admission check revalidates it against the current head.
  Only the checked head can use extra credit in that scheduling pass.
  A later pass can reuse the remaining room after a fresh capacity check.
  An accelerated grant cannot raise the base for the next regular step.
  If a check fails, the regular fixed-step budget still applies.
  Larger steps require a throughput sample within 30 seconds, no live
  decoder, and queue-free samples within the last second from every core
  managed by this client. Each sample must follow the latest long submission.
  Native request IDs must match the outstanding long prefills, and the
  running count must agree. Each destination needs a spare running slot
  (`max_num_active_seqs` when set, otherwise `max_num_seqs`) and KV room
  for the full input after reserving the engine's `watermark`.
  Recovery uses the fixed step unless the engine's per-rank capacity
  across KV groups agrees with a single full-attention allocation.
  Only uncached tokens count toward the work budget. Ordinary admission
  still uses `max_num_seqs`.
  Recovery uses the fixed step if either `max_num_queued_reqs` or
  `max_num_queued_tokens` is configured. A scheduler sample cannot predict
  how many slots the next short request needs or see every frontend arrival.
  The fixed step also applies if the watermark is unknown or the head or
  an active prefill has multiple samples or an unknown input footprint.
  Multiple ranks require a per-rank block override
  consistent with the aggregate. Older external-DP clients can report
  fleet-wide blocks, so an unverified local capacity also uses the fixed step.
  An empty idle queue resets the limit.
- Among queued prompts, prefer the scope with the fewest admitted tokens
  during its busy period. A trusted gateway supplies an organization cache
  salt. Without a salt all requests share one FIFO. At half the queue
  deadline older requests take precedence. Queue limits default to 64
  waiters and 30 seconds. A full queue or timeout fails the request.

The following `xinference:vllm_` gauges accumulate per replica and reset
on replacement. Compare changes over the same interval within one replica
lifetime. All series use `engine_index="replica"`.

- Divide the increase in `long_prefill_admission_wait_seconds` by the increase
  in `long_prefill_admissions` for the mean delay from the admission check
  to engine submission for admitted large requests. Classification uses
  the uncached estimate at admission.
- Divide the increase in `long_prefill_engine_queue_seconds` by the increase
  in `long_prefill_engine_queue_samples` for mean queue time reported by vLLM.
  Each request contributes at most one sample. A zero sample count means
  the mean is unavailable.
- `prefill_budget_backlog_cuts`, `prefill_budget_kv_cuts` and
  `prefill_budget_short_cuts` count reductions of the adaptive budget.
  `prefill_budget_fast_recoveries` counts the subset of
  `prefill_budget_recoveries` that used a larger step. Neither counts
  idle resets.

Short prompts bypass the long queue but remain subject to total concurrency
and GPU availability. Missing scheduler statistics leave only the available
capacity and latency signals. Text models with native adaptive chunk support use a 2,048-token threshold unless overridden.
The engine chooses its batch budget. An explicit chunking opt-out is honored.

Long keyless text chats on multi-replica vLLM launches and existing affinity
probes use pending token estimates by default. Set `XINFERENCE_PREFILL_ROUTING=0`
on the Supervisor to turn off this signal. Xavier can discount resident blocks.
Without Xavier, admission requires prefix caching and a `cache_salt` to
discount shared prefixes. This client sends no salt. If the gateway supplies
none, the agent group is charged its full input at submission even if vLLM
later reports a cache hit. The replica retains up to 8,192 scoped prefix
digests for 30 seconds. Eviction can make
estimates optimistic. Set `prefill_admission.prefix_ttl_seconds` to zero to
disable digest estimates. Long raw text can require extra CPU tokenization.

A disaggregated router without a cache probe counts unfinished prefill
and decode phases independently. It cannot infer cold work from text length.
Round robin breaks ties. Set `XINFERENCE_PD_LOAD_ROUTING=0` on the P/D
router to restore ordinary round robin. P/D workers skip automatic admission.
