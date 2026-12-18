# VibeVoice streaming ASR

This directory contains the PyTorch streaming ASR subset of
[Microsoft VibeVoice](https://github.com/microsoft/VibeVoice/tree/16fb2cb1217c9934a886e1948ffb06120caa2df5/vibevoice/modular)
at commit `16fb2cb1217c9934a886e1948ffb06120caa2df5`, distributed under the
[MIT license](LICENSE). Model weights and tokenizer data come from the
1.5B or 7B streaming checkpoint.

## Changes from upstream

- Keep the ASR and audio tokenizer configurations, the fast ASR text tokenizer
  and the PyTorch acoustic and semantic tokenizer networks. Both checkpoints
  include the acoustic decoder weights. Use the native PyTorch normalization
  path without the optional Apex extension.
- Keep the ASR model, streaming state initialization and step decoding from
  `modeling_vibevoice_asr.py`. Copy `SpeechConnector` and
  `VibeVoiceCausalLMOutputWithPast` from `modeling_vibevoice.py` so ASR can
  run without importing speech synthesis or diffusion code.
- Instantiate the two audio tokenizer classes directly to avoid modifying
  Transformers' global auto-model registry. Keep the Transformers Qwen2
  backbone.
- Omit file-level generation, processors, training utilities, demos and
  other backends. Xinference loads the checkpoint tokenizer locally and
  handles PCM resampling, overlapping windows and session lifetime in
  `xinference/model/audio/vibevoice_asr_streaming.py`.
