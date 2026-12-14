"""Persistent looped-language-model vLLM worker for Linux GPUs, with optional DSpark verification."""

import argparse
import asyncio
from contextlib import closing
import importlib.util
from functools import partial
import os
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter, sleep
from uuid import uuid4


def _prefer_wheel_rocm():
    """Make this process and vLLM's subprocesses load the ROCm runtime shipped with PyTorch.

    vLLM 0.34 loads libtorch_cpu.so by itself before `import torch` (in vllm/env_override.py),
    so on a machine whose loader path lists a system ROCm, the HIP runtime resolves to that copy
    while PyTorch later loads its own, and the two LLVM copies abort the process. vLLM starts its
    own Python subprocesses, which inherit LD_LIBRARY_PATH; this process imports PyTorch first.
    Nothing changes without a PyTorch ROCm wheel (NVIDIA, or a system-wide ROCm PyTorch).
    """
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is None or not spec.submodule_search_locations:
        return
    root = Path(spec.submodule_search_locations[0])
    lib = root / "lib"
    current = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in (str(lib), current) if path)
    # AITER, which the ROCm vLLM wheel requires, reads the ROCm version from ROCM_HOME (or
    # /opt/rocm) when it is imported and stops the engine when there is none. The wheel
    # environment carries no system ROCm, so point it at the SDK that the wheel ships.
    if not (os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")) and (root / ".info" / "version").is_file():
        os.environ["ROCM_HOME"] = str(root)
    import torch  # noqa: F401


def _musa_environment():
    """Set the variables Moore Threads' vLLM build expects, before vLLM reads them.

    These are the settings the reference ``vllm serve`` command for these cards exports.
    ``VLLM_PLUGINS`` is deliberately left alone: ``lm_plugin.enable_plugin`` appends this
    project's plugin to whatever allowlist is set, so an allowlist written here would
    either drop this project's architecture or the platform's own plugins.
    """
    if importlib.util.find_spec("torch_musa") is None:
        return False
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
    # The MUSA runtime does not survive a fork of a process that has initialized it.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    return True


_prefer_wheel_rocm()
_musa_environment()

# These import torch, so they come after the library path is set above.
from ...lm.loop_config import DraftCheckpoint, loop_depth  # noqa: E402
from ...lm import contract  # noqa: E402
from .. import checkpoint_scheme  # noqa: E402
from ...lm.stages import LMStages, Paused, serve  # noqa: E402
from .lm_plugin import AMD_ARCHITECTURE, NATIVE_ARCHITECTURE, enable_plugin  # noqa: E402

# The coordinator holds the decode while it renders a window; never longer than this.
PAUSE_LIMIT_SECONDS = 15.0
# Sequences one engine decodes together: songs of a group (``run_group``) run as separate
# requests of the same AsyncLLM, which batches their decode steps.
MAX_NUM_SEQS = 4

# Moore Threads tuning, from the reference ``vllm serve`` command for these cards: the
# platform runs best with eager model code, a full decode graph, and FlashAttention.
MUSA_ATTENTION_BACKEND = "FLASH_ATTN"
MUSA_CAPTURE_LIMIT = 512


def _is_musa(platform):
    """Whether the loaded vLLM reports Moore Threads' MUSA platform.

    Only vLLM's MUSA build defines ``is_musa``. vLLM's ``current_platform`` answers an
    unknown attribute with None and a warning instead of raising AttributeError, so a
    ``getattr`` default is never used and the value has to be checked before it is called.
    """
    is_musa = getattr(platform, "is_musa", None)
    return callable(is_musa) and bool(is_musa())


def compute_dtype(platform):
    """The dtype vLLM computes the model in: BF16, or FP16 on a GPU without BF16.

    vLLM refuses BF16 below compute capability 8.0. Selecting FP16 does not change
    vLLM's minimum GPU requirements. ``ACEMUSIC_VLLM_DTYPE`` overrides the choice.
    """
    chosen = os.environ.get("ACEMUSIC_VLLM_DTYPE")
    if chosen:
        return chosen
    if platform.is_cuda():
        capability = platform.get_device_capability()
        if capability is not None and capability[0] < 8:
            return "float16"
    return "bfloat16"


def _rocm_attention_backend():
    """The attention backend to ask vLLM for on ROCm, or None to keep vLLM's own choice.

    AITER's unified attention is the backend this model was tuned with on ROCm. vLLM imports
    it from ``aiter.ops.triton.unified_attention``, but newer AITER releases (0.1.29.post1,
    the one vLLM 0.34.0rc1.dev1108 pins) keep it under ``aiter.ops.triton.attention`` and the
    engine then fails to start. Ask for it only where vLLM can import it. The files are looked
    up instead of imported: importing AITER here would start HIP in this process.
    """
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        return None
    triton = Path(spec.submodule_search_locations[0]) / "ops" / "triton"
    found = (triton / "unified_attention.py").is_file() or (triton / "unified_attention").is_dir()
    return "ROCM_AITER_UNIFIED_ATTN" if found else None


def musa_capture_sizes(max_num_seqs):
    """Decode-graph batch sizes: the reference's step of four, capped by the batch size.

    The reference list starts at four because it serves 128 sequences; one song here decodes
    alone, and a graph that starts at four would pad every step to four rows. Sizes 1 and 2
    keep the single-song path at its own width.
    """
    limit = max(1, min(int(max_num_seqs), MUSA_CAPTURE_LIMIT))
    sizes = {1} if limit == 1 else {1, 2}
    sizes.update(range(4, limit + 1, 4))
    return sorted(sizes)


def musa_options(*, max_num_seqs, context, speculative=False):
    """Engine options for the platform's own vLLM build, each overridable from the environment.

    ``ACEMUSIC_MUSA_COMPILE=1`` returns to vLLM's TorchInductor path instead of eager model
    code, ``ACEMUSIC_MUSA_ATTENTION`` names another attention backend, and
    ``ACEMUSIC_MUSA_CHUNKED_PREFILL=1`` splits a prefill into chunks again. With chunking off,
    ``max_num_batched_tokens`` covers the whole context so one prefill is scheduled as a
    single batch; a smaller number would reject a long plan or lyric sheet.

    A speculative drafter verifies a block that is rounded to ``num_speculative_tokens + 1``,
    so it keeps its own capture sizes and only takes the graph mode from here.
    """
    compile_mode = "VLLM_COMPILE" if os.environ.get("ACEMUSIC_MUSA_COMPILE") == "1" else "NONE"
    options = {
        "attention_config": {"backend": os.environ.get("ACEMUSIC_MUSA_ATTENTION", MUSA_ATTENTION_BACKEND)},
        "compilation_config": {
            "mode": compile_mode,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32] if speculative else musa_capture_sizes(max_num_seqs),
        },
        # One prefill batch: the platform pays for chunking twice (schedule and graph).
        "enable_chunked_prefill": os.environ.get("ACEMUSIC_MUSA_CHUNKED_PREFILL") == "1",
        "max_num_batched_tokens": context,
    }
    return options



def configure_architecture(config, *, architecture, injection_path, vocab_split_limit=None):
    """Give each core visit a native cache slot before vLLM allocates its caches."""
    from .lm_loop import configure_loop

    config = configure_loop(config, depth=loop_depth(), injection_path=injection_path)
    if hasattr(config, "text_config"):
        config.architectures = [architecture]
        config.ace_vocab_split_limit = vocab_split_limit
    return config


class AceMusicFlashLoopLM(LMStages):
    """Use the release's shared plan → ABC → music-token session protocol with a native vLLM engine.

    The AsyncLLM runs on an event loop of its own thread. A group's jobs each run ``LMStages.run``
    in their own thread and submit their stage requests to that loop as they come, so vLLM's
    scheduler batches whichever requests are in flight, each with its own seed, sampling
    parameters and logits-processor settings, and each cancelled or finished on its own.
    """

    max_batch = MAX_NUM_SEQS
    concurrent_rows = True

    def __init__(
        self,
        checkpoint,
        *,
        drafter=None,
        apc=False,
        async_stream=True,
        enforce_eager=False,
        kv_cache_memory_bytes=None,
        gpu_memory_utilization=None,
    ):
        enable_plugin()
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
        if os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0":
            raise ValueError("The Flash ABC and music-token sampling recipe requires vLLM Model Runner V2")
        try:
            from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "The Flash LM requires Linux vLLM with the Model Runner V2 custom "
                "logits processor interface. The reference build is 0.34.0rc1.dev1108."
            ) from exc
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.platforms import current_platform

        from .lm_plugin import register

        register()
        checkpoint = Path(checkpoint).resolve()
        self.Sampling = SamplingParams
        self.loop_depth = loop_depth()
        self.apc = apc
        self.context = 24576
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, extra_special_tokens={})
        self.first, self.last = contract.validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.text_limit = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        # Computation uses BF16 (FP16 before Ampere, see compute_dtype) even when vLLM reads
        # packed INT4/INT8 weight tensors.
        # FP8 and MXFP8 store 8-bit weights too; their own names keep them apart from INT8,
        # which is what a song's recorded precision is compared with before it is resumed.
        scheme = checkpoint_scheme(checkpoint)
        self.weight_precision = {"int4": "4-bit", "int8": "8-bit", "bf16": "BF16", "fp8": "FP8", "mxfp8": "MXFP8"}.get(
            scheme, "mixed"
        )
        architecture = NATIVE_ARCHITECTURE
        self.musa = _is_musa(current_platform)
        options = {}
        if current_platform.is_rocm():
            architecture = AMD_ARCHITECTURE
            os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
            backend = _rocm_attention_backend()
            if backend is not None:
                options["attention_backend"] = backend
        elif current_platform.is_cuda():
            if importlib.util.find_spec("flashinfer") is None:
                # On Hopper and Blackwell (an RTX 50 series card too) vLLM picks FlashInfer's gated
                # delta rule for prefill and fails without it, as in the Windows build. Its Triton
                # kernel is what every other CUDA GPU uses.
                options["additional_config"] = {"gdn_prefill_backend": "triton"}
        elif not self.musa:
            # Moore Threads GPUs reach this worker through vLLM's MUSA build, which reports
            # neither CUDA nor ROCm. It provides the same GPU runner and logits-processor
            # interface, so the native architecture stays selected and the platform keeps
            # its own attention and GDN kernels.
            raise RuntimeError("The native Flash vLLM worker requires a CUDA, ROCm or MUSA GPU")

        if apc:
            options["mamba_cache_mode"] = "align"
        if kv_cache_memory_bytes is None or gpu_memory_utilization is None:
            # vLLM's defaults (a 0.92 share, the cache from what is left) assume it owns the
            # card; the DiT and the decoder share it, so what was not given is sized to it.
            import torch

            from ..vllm_budget import budget

            kv_cache, share = budget(torch.cuda.get_device_properties(0).total_memory)
            kv_cache_memory_bytes = kv_cache if kv_cache_memory_bytes is None else kv_cache_memory_bytes
            gpu_memory_utilization = share if gpu_memory_utilization is None else gpu_memory_utilization
        options["kv_cache_memory_bytes"] = kv_cache_memory_bytes
        options["gpu_memory_utilization"] = gpu_memory_utilization
        # ACEMUSIC_SPLIT_VOCAB=1 keeps the embedding's text rows off the GPU in the music
        # stage (lm_vocab_split), on the native CUDA adapter. A drafter should then be one
        # reduced by lm_reduce_drafter.py, or it brings a full table of its own.
        self.split_vocab = os.environ.get("ACEMUSIC_SPLIT_VOCAB") == "1" and architecture == NATIVE_ARCHITECTURE
        if self.split_vocab:
            # vLLM then computes the input embeddings outside the compiled backbone.
            options["enable_prompt_embeds"] = True
        self._draft_checkpoint = DraftCheckpoint(checkpoint, drafter, self.loop_depth)
        drafter = self._draft_checkpoint.path
        if drafter is not None:
            # The released drafter verifies seven proposed tokens and one bonus token.
            options["speculative_config"] = dict(
                method="dspark",
                model=str(Path(drafter).resolve()),
                num_speculative_tokens=7,
                draft_sample_method="probabilistic",
                enable_adaptive_verification=False,
            )
            options.setdefault("compilation_config", {})["cudagraph_capture_sizes"] = [1, 2, 4, 8, 16, 24, 32]
        # The linear-attention layers carry a recurrent state from token to token. vLLM keeps
        # it in the model's dtype by default; in BF16 it drifts over the thousands of music
        # tokens of a song, and the model then no longer ends the song by itself.
        options.update(
            mamba_ssm_cache_dtype="float32",
            model=str(checkpoint),
            dtype=compute_dtype(current_platform),
            tensor_parallel_size=1,
            language_model_only=True,
            max_model_len=self.context,
            max_num_seqs=MAX_NUM_SEQS,
            max_num_batched_tokens=16384,
            enable_prefix_caching=apc,
            enforce_eager=enforce_eager,
            hf_overrides=partial(
                configure_architecture,
                architecture=architecture,
                injection_path=str(checkpoint / "loop/weights.safetensors"),
                vocab_split_limit=self.text_limit if self.split_vocab else None,
            ),
            logits_processors=[
                f"{__package__}.lm_vocab_limit:TextVocabLimit",
                f"{__package__}.lm_window_penalty:StageWindowPenalty",
            ],
        )
        if self.musa:
            # Applied last: eager model code, a full decode graph, FlashAttention and one
            # prefill batch. Each value is overridable, see ``musa_options``.
            options.update(
                musa_options(
                    max_num_seqs=MAX_NUM_SEQS, context=self.context, speculative=drafter is not None
                )
            )
        if self.split_vocab:
            options["logits_processors"].insert(0, f"{__package__}.lm_vocab_split:StageMarker")
            # The split embedding follows the stage of the request admitted last, so its
            # requests must not share a batch with another stage's.
            self.max_batch = 1
        self.loop = None
        self.holding = Lock()
        if async_stream:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            async def start():
                return AsyncLLM.from_engine_args(AsyncEngineArgs(**options))

            self.start_loop()
            self.engine = self.call(start())
        else:
            self.llm = LLM(**options)
            self.engine = self.llm.llm_engine
            self.max_batch = 1

    def start_loop(self):
        """Run the engine's event loop on a thread of its own, shared by every job's thread."""
        self.loop = asyncio.new_event_loop()
        self.loop_thread = Thread(target=self.loop.run_forever, name="vllm-loop", daemon=True)
        self.loop_thread.start()

    def call(self, awaitable):
        """Await on the engine's loop from a job's thread and return the result."""

        async def wait():
            return await awaitable

        return asyncio.run_coroutine_threadsafe(wait(), self.loop).result()

    def hold(self):
        """Between the coordinator's "pause" and "resume" messages, freeze the engine's requests.

        ``keep`` mode leaves the requests, their sampler state and their KV cache in place, so
        resuming continues the same token streams. A pause never outlasts PAUSE_LIMIT_SECONDS,
        so a lost "resume" cannot hang a song. The pause holds the whole engine: of a group's
        threads, the first to see it pauses the engine and the others wait for its resume.
        """
        now = perf_counter()
        with self.holding:
            if self.controls.hold.is_set():
                self.call(self.engine.pause_generation(mode="keep", clear_cache=False))
                try:
                    while self.controls.hold.is_set() and perf_counter() - now < PAUSE_LIMIT_SECONDS:
                        sleep(0.005)
                finally:
                    self.call(self.engine.resume_generation())
        self.paused_seconds += perf_counter() - now

    def outputs(self, request_id, prompt, sampling, cancel):
        """Read native vLLM outputs, with one shared stage protocol for both engines."""
        if self.loop is not None:
            iterator = self.engine.generate(prompt, sampling, request_id)
            try:
                while True:
                    if cancel.exists():
                        raise Paused
                    if self.controls.hold.is_set():
                        self.hold()
                    try:
                        yield self.call(anext(iterator))
                    except StopAsyncIteration:
                        return
            finally:
                self.call(iterator.aclose())
                self.call(self.engine.abort(request_id))
        else:
            self.engine.add_request(request_id, prompt, sampling)
            try:
                while self.engine.has_unfinished_requests():
                    if cancel.exists():
                        raise Paused
                    yield from self.engine.step()
            finally:
                if self.engine.has_unfinished_requests():
                    self.engine.abort_request(request_id)

    def sample(self, state: dict, *, seed: int, limit: int, cancel, emit):
        """Emit new IDs as soon as vLLM reports them and abort only this request."""
        stage = state["stage"]
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.context - len(prefix))
        if remaining <= 0:
            return "length", None

        request_id = uuid4().hex
        seen = 0
        first_result = True
        outputs = self.outputs(
            request_id,
            {"prompt_token_ids": prefix},
            # The window penalty of a resumed stage starts from the IDs it has already emitted.
            self.sampling_params(stage, seed, remaining, history=len(state["ids"])),
            cancel,
        )
        with closing(outputs):
            for request in outputs:
                if request.request_id != request_id or not request.outputs:
                    continue
                output = request.outputs[0]
                ids = list(output.token_ids[seen:])
                if first_result:
                    emit(
                        "cache",
                        stage=stage,
                        candidate=len(prefix),
                        hit=getattr(request, "num_cached_tokens", None),
                        enabled=self.apc,
                    )
                    first_result = False
                if ids:
                    seen += len(ids)
                    state["ids"].extend(ids)
                    if stage == "music":
                        codes = contract.raw_music_tokens_from_ids(
                            ids, music_token_id_offset=self.first, music_token_id_max=self.last
                        )
                        state["music_tokens"].extend(codes)
                        emit("delta", stage=stage, ids=ids, music_tokens=codes)
                    else:
                        text = self.decode(state["ids"])
                        if stage == "abc":
                            text = text.removesuffix("</abc>")
                        emit("delta", stage=stage, ids=ids, text=text)
                if request.finished:
                    return output.finish_reason, output.stop_reason
        raise RuntimeError("vLLM finished without a terminal output")

    def close(self):
        """Stop the engine's worker processes and its event loop."""
        if self.loop is not None:

            async def shutdown():
                self.engine.shutdown()

            self.call(shutdown())
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.loop_thread.join(timeout=5)
            if not self.loop.is_running():
                self.loop.close()
        self._draft_checkpoint.close()

    def sampling_params(self, stage, seed, remaining, *, history=0):
        """Configure the distributions used to evaluate the released weights."""
        chosen = self.sampling[stage]
        params = dict(
            seed=seed,
            max_tokens=remaining,
            temperature=chosen["temperature"],
            top_k=chosen["top_k"],
            top_p=chosen["top_p"],
        )
        # The window penalty and the text stages' vocabulary limits are the two logits processors.
        extra = {}
        if chosen["window"]:
            extra.update(
                ace_penalty=chosen["penalty"], ace_window=chosen["window"], ace_stage_history=history
            )
        if stage == "plan":
            # As on MLX and C++: the plan may write any token but a music token.
            extra.update(ace_vocab_block=[self.first, self.last])
            stops = contract.cot_stop_token_ids(self.tokenizer)
            params.update(stop_token_ids=sorted(stops), detokenize=False)
        elif stage == "abc":
            extra.update(ace_vocab_limit=self.text_limit)
            params.update(stop=["</abc>"], include_stop_str_in_output=True)
        else:
            stops = contract.stop_token_ids(self.tokenizer)
            params.update(stop_token_ids=sorted(stops), detokenize=False)
        if self.split_vocab:
            # Tells the model which rows of the embedding this request can emit.
            extra.update(ace_stage=stage)
        if extra:
            params.update(extra_args=extra)
        return self.Sampling(**params)


def main():
    """Start the resident vLLM language model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--drafter", type=Path, help="DSpark checkpoint for a vLLM build with DSpark support")
    parser.add_argument("--apc", action="store_true", help="enable vLLM prefix caching")
    parser.add_argument("--kv-cache-memory-bytes", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float)
    args = parser.parse_args()
    serve(
        lambda: AceMusicFlashLoopLM(
            args.checkpoint,
            drafter=args.drafter,
            apc=args.apc,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            gpu_memory_utilization=args.gpu_memory_utilization,
        ),
        args.checkpoint,
        backend="vllm",
        apc=args.apc,
    )


if __name__ == "__main__":
    main()
