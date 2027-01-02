# DreamLite2 inference code

Source: https://github.com/bytedance/DreamLite2

Commit: `14e693540c909b1487de277da860c56971ea0c47`

This copy contains the Python modules required for DreamLite2-base and
DreamLite2-mobile inference in Xinference. The upstream Apache-2.0 license and
TAESD MIT license are retained in `LICENSE` and `TAESD-MIT.md`.

Local adjustments for Xinference integration:

- Removed `trust_remote_code=True` when loading the native Transformers
  `Qwen3_5ForConditionalGeneration` text encoder and `Qwen2Tokenizer`, and load
  with `dtype` + `low_cpu_mem_usage=True` instead of `device_map="cpu"`.
- Allowed `mps` and non-conflicting `cpu`/`cuda`/`mps` device selection in
  `configure_backend`.
- Loaded `vae/config.json` and `scheduler/scheduler_config.json` when present
  in a checkpoint bundle.
- Added support for custom `negative_prompt` in text-to-image sampling on Base
  and optional `step_callback` / `cancel_check` hooks for progress reporting
  and request cancellation.
