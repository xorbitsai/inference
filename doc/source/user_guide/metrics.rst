.. _metrics:

==================
Metrics
==================

There are two types of metrics exporters in an Xinference cluster:

- Supervisor metrics exporter at `<endpoint>/metrics`, e.g. `http://127.0.0.1:9997/metrics`.
- Worker metrics exporter at each worker node, the exporter host and port can be set by `--metrics-exporter-host` and `--metrics-exporter-port` options in `xinference-local` or `xinference-worker` command.

Supervisor Metrics
^^^^^^^^^^^^^^^^^^



- **exceptions_total_counter** (counter): Total number of requested which generated an exception

- **requests_total_counter** (counter): Total number of requests received

- **responses_total_counter** (counter): Total number of responses sent

- **status_codes_counter** (counter): Total number of response status codes

- **xinference:api_key_request_duration_seconds** (histogram): API key request duration in seconds.

- **xinference:api_key_requests_total** (counter): Total API key requests.

- **xinference:api_keys_active_total** (gauge): Number of active API keys.

- **xinference:api_keys_expired_total** (gauge): Number of expired API keys.

- **xinference:banned_ips_total** (gauge): Number of currently banned IPs.

- **xinference:banned_keys_total** (gauge): Number of currently banned (IP, Key) pairs.

- **xinference:build_info** (gauge): Xinference build information (value=1).

- **xinference:config_info** (gauge): Xinference configuration information (value=1).

- **xinference:model_gpu_binding** (gauge): Per-replica GPU binding (one series per GPU per replica, value=1).

- **xinference:model_gpu_memory_used_bytes** (gauge): Per-model GPU memory used in bytes (real-time, per process).

- **xinference:model_info** (gauge): Running model info (value=1).

- **xinference:model_status** (gauge): Model lifecycle status (value=1).

- **xinference:model_unexpected_termination** (gauge): Replica currently down due to worker failure (value=1). Cleared on redeploy.

- **xinference:models_loaded_total** (gauge): Number of loaded models by type.

- **xinference:supervisor_uptime_seconds** (gauge): Supervisor uptime in seconds.

- **xinference:token_router_agent_assignment_count** (gauge): Assignments owned by the Token Router Agent.

- **xinference:token_router_agent_connectivity_status** (gauge): Token Router Agent connectivity state (one-hot).

- **xinference:token_router_agent_heartbeat_age_seconds** (gauge): Seconds since the Token Router Agent heartbeat.

- **xinference:token_router_agent_host_cpu_total** (gauge): Token Router Agent host CPU capacity.

- **xinference:token_router_agent_host_cpu_utilization** (gauge): Token Router Agent host CPU utilization (0-1).

- **xinference:token_router_agent_host_memory_available_bytes** (gauge): Token Router Agent host memory available in bytes.

- **xinference:token_router_agent_host_memory_total_bytes** (gauge): Token Router Agent host memory total in bytes.

- **xinference:token_router_agent_host_memory_used_bytes** (gauge): Token Router Agent host memory used in bytes.

- **xinference:token_router_agent_info** (gauge): Token Router Agent identity (value=1).

- **xinference:token_router_agent_management_state** (gauge): Token Router Agent management state (one-hot).

- **xinference:token_router_agent_max_instances** (gauge): Token Router Agent capacity.

- **xinference:token_router_agent_reported_available_slots** (gauge): Available Runtime slots reported by the Token Router Agent.

- **xinference:token_router_agent_reported_running_instances** (gauge): Runtime instances reported by the Token Router Agent.

- **xinference:token_router_agent_schedulable** (gauge): Whether the Token Router Agent is eligible for new assignments.

- **xinference:token_router_assignment_config_revision** (gauge): Token Router Assignment expected configuration revision.

- **xinference:token_router_assignment_controllable** (gauge): Whether the associated Runtime can currently be controlled by its Agent.

- **xinference:token_router_assignment_current** (gauge): Whether an associated Runtime matches the current Assignment generation.

- **xinference:token_router_assignment_desired_state** (gauge): Token Router Assignment desired state (one-hot).

- **xinference:token_router_assignment_generation** (gauge): Token Router Assignment generation.

- **xinference:token_router_assignment_info** (gauge): Token Router Assignment identity (value=1).

- **xinference:token_router_assignment_observed_state** (gauge): Token Router Assignment observed state (one-hot).

- **xinference:token_router_assignment_runtime_ready** (gauge): Whether an associated Runtime reports ready.

- **xinference:token_router_config_synced_replicas** (gauge): Effective Runtime replicas synchronized to the current revision.

- **xinference:token_router_controllable_ready_replicas** (gauge): Effective Runtime replicas currently controllable through an Agent.

- **xinference:token_router_desired_replicas** (gauge): Desired Token Router replicas.

- **xinference:token_router_effective_ready_replicas** (gauge): Effective ready Token Router Runtime replicas.

- **xinference:token_router_expected_revision** (gauge): Logical Token Router expected configuration revision.

- **xinference:token_router_runtime_acked_revision** (gauge): Configuration revision acknowledged by the Runtime.

- **xinference:token_router_runtime_config_synced** (gauge): Whether Runtime configuration and Assignment generation are current.

- **xinference:token_router_runtime_controllable** (gauge): Whether the Runtime is currently controllable through its Agent.

- **xinference:token_router_runtime_effective_ready** (gauge): Whether the Runtime is valid and effective for serving traffic.

- **xinference:token_router_runtime_expected_revision** (gauge): Configuration revision expected by the Supervisor.

- **xinference:token_router_runtime_heartbeat_age_seconds** (gauge): Seconds since the Token Router Runtime heartbeat.

- **xinference:token_router_runtime_info** (gauge): Token Router Runtime identity and build information (value=1).

- **xinference:token_router_runtime_status** (gauge): Token Router Runtime state (one-hot).

- **xinference:token_router_runtime_up** (gauge): Whether the Runtime is online in the Supervisor Registry.

- **xinference:token_router_status** (gauge): Logical Token Router status (one-hot).

- **xinference:token_router_tokenizer_binding_generation** (gauge): Tokenizer Asset Binding generation.

- **xinference:token_router_tokenizer_binding_ready** (gauge): Whether the Tokenizer Asset Binding is ready.

- **xinference:token_router_tokenizer_binding_state** (gauge): Tokenizer Asset Binding desired/observed state (value=1).

- **xinference:token_router_tokenizer_binding_synced** (gauge): Whether desired and observed Tokenizer Asset revisions are synchronized.

- **xinference:worker_cpu_utilization** (gauge): Worker CPU utilization (0-1).

- **xinference:worker_gpu_memory_total_bytes** (gauge): Worker GPU total memory in bytes.

- **xinference:worker_gpu_memory_used_bytes** (gauge): Worker GPU memory used in bytes.

- **xinference:worker_gpu_utilization_percent** (gauge): Worker GPU utilization (0-100).

- **xinference:worker_memory_total_bytes** (gauge): Worker total memory in bytes.

- **xinference:worker_memory_used_bytes** (gauge): Worker memory used in bytes.

- **xinference:workers_total** (gauge): Number of online workers.



Worker Metrics
^^^^^^^^^^^^^^



- **xinference:build_info** (gauge): Xinference build information (value=1).

- **xinference:config_info** (gauge): Xinference configuration information (value=1).

- **xinference:generate_tokens_total** (counter): Total number of generated tokens (LLM only).

- **xinference:input_tokens_total_counter** (counter): Total number of input tokens (LLM only).

- **xinference:model_last_load_duration_seconds** (gauge): Duration of the last model load in seconds.

- **xinference:model_request_duration_seconds** (histogram): Model request duration in seconds.

- **xinference:model_request_errors_total** (counter): Total number of failed model requests.

- **xinference:model_request_limit** (gauge): Maximum concurrent request limit for the model.

- **xinference:model_request_total** (counter): Total number of model requests.

- **xinference:model_serve_count** (gauge): Number of requests currently being served.

- **xinference:output_tokens_total_counter** (counter): Total number of output tokens (LLM only).

- **xinference:time_to_first_token_seconds** (histogram): Time to first token in seconds (LLM only).

- **xinference:vllm_active_long_prefill_tokens** (gauge): Estimated cold tokens admitted before first output.

- **xinference:vllm_active_long_prefills** (gauge): Admitted large uncached prefills awaiting first token.

- **xinference:vllm_kv_cache_usage_ratio** (gauge): Fraction of the vLLM KV cache in use, per engine core (0..1).

- **xinference:vllm_long_prompt_ttft_seconds** (gauge): Seconds from the last large uncached prefill submission to first token, including queue time.

- **xinference:vllm_num_requests_running** (gauge): Requests the vLLM scheduler is running, per engine core.

- **xinference:vllm_num_requests_skipped_waiting** (gauge): Waiting requests the vLLM scheduler skipped this step, per engine core (0 when the vLLM version does not report it).

- **xinference:vllm_num_requests_waiting** (gauge): Requests the vLLM scheduler has not started yet, per engine core (includes skipped ones, e.g. waiting for a structured output grammar).

- **xinference:vllm_oldest_prefill_wait_seconds** (gauge): Age of the oldest prompt awaiting admission.

- **xinference:vllm_pending_prefill_tokens** (gauge): Estimated uncached input tokens queued or awaiting first output.

- **xinference:vllm_prefill_budget_tokens** (gauge): Current long prefill budget, -1 when unrestricted.

- **xinference:vllm_prefill_tokens_per_second** (gauge): Uncached prompt tokens reaching first output per second over 30s.

- **xinference:vllm_short_prompt_ttft_seconds** (gauge): Seconds from the last small uncached prefill submission to first token, including queue time.

- **xinference:vllm_waiting_long_prefills** (gauge): Large uncached prefills waiting for admission.
