"""Inference backends for the shared music session protocol."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .. import settings
from ..host.logging_setup import get_logger
from ..process import NO_WINDOW

log = get_logger("backend")

# Proposals per round with the draft model, by token class, for the C++ language model. A length of
# 0 decodes without the draft model. Measured on an RX 9060 XT with the F16 GGUF and 7 proposals:
# about 40% of text proposals hold, which roughly doubles the rate, against about 20% for music
# tokens, where a draft pass per target token costs more than the tokens it saves (36 against
# 57 ms/token). Both are command-line options (--draft-text, --draft-music) for tuning elsewhere.
DRAFT_TEXT = 7
DRAFT_MUSIC = 0
# The converted draft model proposes in blocks of eight tokens.
DRAFT_MAX = 8


def draft_length(value):
    """A --draft-* argument: 0 turns drafting off, the draft model's block is the ceiling."""
    number = int(value)
    if not 0 <= number <= DRAFT_MAX:
        raise argparse.ArgumentTypeError(f"expected 0 to {DRAFT_MAX}, got {value}")
    return number


# Sub-directories of the models directory, by command-line option.
MODEL_DIRECTORIES = {"target": "lm", "drafter": "drafter", "dit": "dit", "decoder": "decoder"}


def checkpoint_scheme(path):
    """How a vLLM checkpoint stores its weights: bf16, int4, int8, fp8, mxfp8, or None if mixed.

    The width alone does not say it: the released lm-int8, lm-fp8 and lm-mxfp8 all store
    8-bit weights, as integers in pack-quantized groups, as float8 per channel, and as
    float8 in groups of 32 with a shared exponent (``format: mxfp8-quantized``).
    """
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    if config.get("quantization"):
        # Quantized by MLX (src/tools/quantize_lm_mlx.py): vLLM cannot read it.
        return "mlx"
    quantization = config.get("quantization_config")
    if not quantization:
        return "bf16"
    schemes = set()
    for group in quantization.get("config_groups", {}).values():
        weights = group.get("weights") or {}
        # compressed-tensors' QuantizationArgs default to integers when no type is written.
        kind, bits = weights.get("type", "int"), weights.get("num_bits")
        layout = group.get("format") or quantization.get("format") or ""
        if kind == "int" and bits in (4, 8):
            schemes.add(f"int{bits}")
        elif kind == "float" and bits == 8:
            schemes.add("mxfp8" if "mxfp8" in layout else "fp8")
        else:
            schemes.add(None)
    return schemes.pop() if len(schemes) == 1 else None


# What --bits asks of a vLLM checkpoint. FP8 and MXFP8 are also 8 bits but another format,
# chosen with the service's --precision or a --target, never by --bits 8.
BITS_SCHEME = {4: "int4", 8: "int8", 16: "bf16"}
SCHEME_LABEL = {"bf16": "BF16", "int4": "INT4", "int8": "INT8", "fp8": "FP8", "mxfp8": "MXFP8", "mlx": "MLX-quantized"}


def mlx_checkpoint_bits(path, bits):
    """Check ``--bits`` against an MLX language model that may already be quantized.

    A checkpoint written by ``src/tools/quantize_lm_mlx.py`` (or ``mlx_lm.convert``) carries a
    ``quantization`` block, and mlx-lm builds its quantized layers as it loads, so ``--bits``
    cannot change its width. A different ``--bits`` is refused rather than reported as a width
    the weights do not have. Returns the stored width, or None for a BF16 checkpoint.
    """
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization")
    if not quantization:
        return None
    stored = int(quantization["bits"])
    if stored != int(bits):
        raise ValueError(
            f"{path} is already quantized to {stored} bits by MLX; start with --bits {stored}, "
            "or point --target at the BF16 language model to choose another width"
        )
    return stored


# Language models MLX quantized ahead of time (src/tools/quantize_lm_mlx.py), by width. The
# model repository publishes both, and Apple silicon downloads the one for its precision.
MLX_DIRECTORIES = {4: "lm-mlx-4bit", 8: "lm-mlx-8bit"}


def mlx_language_model(models, bits, required=False):
    """The language-model folder the MLX worker loads at ``bits`` when ``--target`` names none.

    The folder quantized ahead of time for that width when it is installed: it holds the same
    parameters MLX would make from ``lm``, without reading the BF16 weights first. Otherwise
    ``lm``, which MLX quantizes as it loads. With ``required``, neither being installed is
    refused with the download that provides one.
    """
    models, bits = Path(models), int(bits)
    name = MLX_DIRECTORIES.get(bits)
    if name is not None and (models / name / "config.json").is_file():
        return models / name
    if required and not (models / "lm" / "config.json").is_file():
        wanted = f"{models / name} or {models / 'lm'}" if name else str(models / "lm")
        precision = f"int{bits}" if name else "bf16"
        raise FileNotFoundError(
            f"The {bits}-bit language model needs {wanted}; download it with "
            f"`acemusic download --precision {precision}`"
        )
    return models / "lm"


def vllm_checkpoint(models, target, bits):
    """The language model directory the vLLM worker loads for ``--bits``.

    vLLM does not quantize as it loads: it reads the packed tensors a compressed-tensors
    checkpoint stores, so a width is a choice of directory. ``--target`` is used when it
    holds that width, otherwise ``MODELS/lm-int{bits}`` (``MODELS/lm`` for 16), the names
    ``src/tools/quantize_lm.py`` and the desktop setup write. The profile makes the same choice.
    """
    wanted = BITS_SCHEME[bits]
    default = models / ("lm" if bits == 16 else f"lm-int{bits}")
    if target is not None:
        # A folder the user named is loaded or refused, never swapped for another one.
        target = Path(target)
        if not (target / "config.json").is_file():
            raise ValueError(f"--target {target} has no config.json")
        found = checkpoint_scheme(target)
        if found != wanted:
            raise ValueError(
                f"--bits {bits} asks for a {SCHEME_LABEL[wanted]} language model, but --target {target} "
                f"is {SCHEME_LABEL.get(found, 'a mixed-precision checkpoint')}; drop --bits to load it as it is"
            )
        return target
    if (default / "config.json").is_file() and checkpoint_scheme(default) == wanted:
        return default
    hint = (
        ""
        if bits == 16
        else f"; write one with `python src/tools/quantize_lm.py --source {models / 'lm'} "
        f"--out {default} --bits {bits}` in the vLLM environment"
    )
    raise ValueError(
        f"--bits {bits} with the vLLM language model needs a {SCHEME_LABEL[wanted]} checkpoint in "
        f"{default}, and none was found{hint}, or pass one with --target. "
        "FP8 and MXFP8 checkpoints are chosen with --target (or the service's --precision), not --bits"
    )


def converted(gguf, name):
    """A file of the converted models, or the message that says how to make it."""
    path = gguf / name
    if not path.is_file():
        raise ValueError(
            f"The C++ backend needs {path}; convert the models into MODELS/gguf "
            f"(see the C++ section of acemusic/backend/README.md)"
        )
    return path


# The converted language models, by precision. The C++ model shares the card with the
# PyTorch DiT and audio decoder, so it starts at the smallest one.
CONVERTED_LM = {4: "lm-Q4_K_M.gguf", 8: "lm-Q8_0.gguf", 16: "lm.gguf"}
CONVERTED_LM_DEFAULT = 4


def converted_language_model(gguf, bits):
    """The GGUF to load: the requested precision, else the smallest one installed.

    A 4-bit model is the default because the C++ language model holds the GPU at the same
    time as the PyTorch audio models. When that file has not been converted yet the next
    smallest is used, so an existing `lm.gguf` still starts; asking for a precision names
    its file and fails when it is missing.
    """
    if bits is not None:
        return converted(gguf, CONVERTED_LM[bits])
    for precision in sorted(CONVERTED_LM):
        path = gguf / CONVERTED_LM[precision]
        if path.is_file():
            if precision != CONVERTED_LM_DEFAULT:
                log.info(
                    "{} is missing; the C++ language model loads {}, the smallest converted one",
                    CONVERTED_LM[CONVERTED_LM_DEFAULT],
                    CONVERTED_LM[precision],
                )
            return path
    return converted(gguf, CONVERTED_LM[CONVERTED_LM_DEFAULT])


# The converted draft model, by precision. The floor is 8 bits: a 4-bit drafter cut the
# proposals that held from 7.5% to 4.0% and made the stage slower (20.3 s against 14.0 s for
# 256 text tokens on an RX 9060 XT) while freeing only 250 MiB, so even a 4-bit language
# model keeps the 8-bit drafter. Its markov head stays float16 when the rest is quantized:
# llama-quantize is told `--tensor-type markov_w1=f16 --tensor-type markov_w2=f16` (and the
# confidence projection likewise), because the C++ program reads the head at that width.
CONVERTED_DRAFTER = {8: "drafter-Q8_0.gguf", 16: "drafter.gguf"}
CONVERTED_DRAFTER_DEFAULT = 8


def converted_drafter(gguf, bits):
    """The draft GGUF to load, or None when no draft model was converted.

    Anything below 8 bits loads the 8-bit file: the drafter proposes the tokens each round
    continues with, and quantizing it further costs more acceptance than the card it frees.
    ``--bits 16`` loads the full-precision conversion, and a conversion that wrote only one
    of the two files still runs.
    """
    exact = CONVERTED_DRAFTER.get(bits)
    if exact and (gguf / exact).is_file():
        return gguf / exact
    for precision in (CONVERTED_DRAFTER_DEFAULT, *sorted(CONVERTED_DRAFTER)):
        path = gguf / CONVERTED_DRAFTER[precision]
        if path.is_file():
            return path
    return None


# Whether an interpreter has vLLM or torch, asked once per process. Answering it with
# importlib.util.find_spec keeps either framework out of memory: the coordinator must not load
# them, and importing them to look costs seconds and gigabytes.
VLLM_INSTALLED = {}
FIND_VLLM = "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)"
TORCH_INSTALLED = {}
FIND_TORCH = "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)"


def _installed(cache, code, python):
    """Whether that interpreter can import what ``code`` looks for, asked once per process."""
    key = str(python)
    if key not in cache:
        try:
            probe = subprocess.run(
                [key, "-c", code],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
                timeout=120,
            )
            cache[key] = probe.returncode == 0
        except (OSError, subprocess.SubprocessError):
            cache[key] = False
    return cache[key]


def vllm_installed(python):
    """Whether that interpreter can import vLLM."""
    return _installed(VLLM_INSTALLED, FIND_VLLM, python)


def torch_installed(python):
    """Whether that interpreter can import PyTorch."""
    return _installed(TORCH_INSTALLED, FIND_TORCH, python)


def language_model_default(audio, apple, python):
    """Which program samples the music tokens when ``--lm-backend`` names none.

    The C++ audio programs bring the C++ language model, and MLX runs on Apple silicon.
    Elsewhere the vLLM worker needs a vLLM build, which an AMD GPU on Windows does not have;
    the hand-written backbone in ``backend/pytorch/nanovllm`` then runs the language model
    from the released weights, because it needs nothing but PyTorch, Triton and that
    checkpoint. llama.cpp stays the last fallback: on this platform it has to be built and
    its models converted into GGUF before it can start at all.
    """
    if audio == "cpp":
        return "cpp"
    if audio == "mlx" or apple:
        return "mlx"
    if vllm_installed(python):
        return "vllm"
    if torch_installed(python):
        return "nanovllm"
    return "cpp"


def worker_commands(args):
    """Select resident model processes without loading either framework in the server.

    The two runs are chosen separately: ``--backend`` names the program that renders audio,
    ``--lm-backend`` the one that samples the music tokens. ``--backend pytorch
    --lm-backend cpp`` therefore renders the DiT and the decoder with PyTorch and the
    language model with ``acemusic-lm``.
    """
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    audio = args.backend or ("mlx" if apple else "pytorch")
    if audio == "cpp":
        # The C++ DiT and decoder are a fallback, not a default: on the same card they
        # render several times slower than PyTorch, which is why --backend pytorch is the
        # choice unless the user asks otherwise.
        log.warning(
            "The C++ audio program renders the DiT and the audio decoder, which is much slower "
            "than --backend pytorch on the same GPU; use cpp only where PyTorch cannot run"
        )
    # The C++ audio programs bring the C++ language model unless --lm-backend names another.
    lm = args.lm_backend or language_model_default(audio, apple, args.ar_python)
    if lm == "vllm" and args.bits is not None:
        # vLLM reads the width a checkpoint was written with, so --bits picks the directory.
        args.target = vllm_checkpoint(args.models, args.target, args.bits)
    # MLX without --target loads the folder for its width; the worker chooses again when the
    # page restarts it at another width (mlx_language_model).
    mlx_by_width = lm == "mlx" and args.target is None
    if mlx_by_width:
        args.target = mlx_language_model(args.models, args.bits or 4)
    # Converted models: src/cpp/convert writes them into MODELS/gguf.
    gguf = args.models / "gguf"
    for name, directory in MODEL_DIRECTORIES.items():
        # vLLM decodes without the draft model unless --drafter asks for it; the MLX and C++
        # language models need theirs, and the C++ one uses it when it was converted.
        if getattr(args, name) is None and (name != "drafter" or lm == "mlx"):
            setattr(args, name, args.models / directory)
    # Name a missing model folder here; in a worker it would surface as a loader traceback.
    # The C++ audio program reads the converted GGUF files only, so it needs the released
    # folders for the tokenizer and step marker alone.
    folders = ("target",) if audio == "cpp" else ("target", "dit", "decoder")
    missing = [
        str(getattr(args, name)) for name in folders if not (Path(getattr(args, name)) / "config.json").is_file()
    ]
    width = MLX_DIRECTORIES.get(args.bits or 4)
    if mlx_by_width and width and str(args.target) in missing:
        missing[missing.index(str(args.target))] = f"{args.models / width} or {args.target}"
    if missing:
        raise FileNotFoundError(
            "No model found in "
            + ", ".join(missing)
            + ". Put the downloaded models in the models folder (see docs/INSTALL.md, Models)"
            " or choose it with --models."
        )
    if lm == "cpp":
        # The worker's own defaults, so that a length the user did not name stays the backend's.
        from .cpp.lm import DRAFT_MUSIC, DRAFT_TEXT

        text = DRAFT_TEXT if args.draft_text is None else args.draft_text
        music = DRAFT_MUSIC if args.draft_music is None else args.draft_music
        # --bits picks the quantized language model llama-quantize wrote next to the F16 one;
        # without it the smallest converted model is loaded.
        model = converted_language_model(gguf, args.bits)
        # The converted draft model is optional, and unused when no stage asks for proposals.
        # It follows the same choice, so a 4-bit language model starts with the 4-bit drafter.
        drafter = converted_drafter(gguf, args.bits)
        lm_worker = [
            args.ar_python,
            "-m",
            "acemusic.backend.cpp.lm",
            "--model",
            str(model),
            "--checkpoint",
            str(args.target),
            *(["--drafter", str(drafter)] if drafter is not None and (text or music) else []),
            "--draft-text",
            str(text),
            "--draft-music",
            str(music),
        ]
    elif lm == "mlx":
        # The service also uses this setting when replacing just the resident LM.
        os.environ["ACEMUSIC_WEIGHT_BITS"] = str(args.bits or 4)
        lm_worker = [args.ar_python, "-m", "acemusic.backend.mlx.lm", "--checkpoint", str(args.target)]
        if mlx_by_width:
            lm_worker.extend(["--models", str(args.models)])
        if args.drafter and (Path(args.drafter) / "config.json").is_file():
            lm_worker.extend(["--drafter", str(args.drafter)])
        # The worker uses these caps to select target-only decoding per stage.
        for name in ("draft_text", "draft_music"):
            if getattr(args, name) is not None:
                lm_worker.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
    elif lm == "transformers":
        # The portable baseline: stock Transformers on whatever device it selects.
        if args.bits not in (None, 16):
            raise ValueError(
                "--bits is not supported by the Transformers baseline, which runs BF16; "
                "use --lm-backend vllm, nanovllm, cpp or mlx for a quantized language model"
            )
        lm_worker = [
            args.ar_python,
            "-m",
            "acemusic.backend.pytorch.lm_transformers",
            "--checkpoint",
            str(args.target),
        ]
        if args.lm_device:
            lm_worker.extend(["--device", args.lm_device])
    elif lm == "nanovllm":
        # The hand-written Qwen3.5 backbone with a captured HIP decode graph: one sequence.
        # A pack-quantized checkpoint runs at the width it was written with; --bits only
        # overrides the runtime packing of a bfloat16 checkpoint.
        if args.bits not in (None, 4, 8, 16):
            raise ValueError("--bits accepts 4, 8 or 16 for the captured-graph runtime")
        if args.drafter or args.draft_text or args.draft_music:
            # ``backend/pytorch/nanovllm/dspark.py`` runs a round correctly but not profitably
            # on this card (the README has the numbers), so the worker takes no drafter.
            log.warning(
                "The captured-graph runtime decodes without the draft model; "
                "--drafter and --draft-* have no effect with --lm-backend nanovllm"
            )
        lm_worker = [
            args.ar_python,
            "-m",
            "acemusic.backend.pytorch.lm_nanovllm",
            "--checkpoint",
            str(args.target),
        ]
        if args.bits is not None:
            lm_worker.extend(["--bits", str(args.bits)])
        if args.lm_device:
            lm_worker.extend(["--device", args.lm_device])
    else:
        # --bits was resolved to a checkpoint directory above; the worker takes no width.
        lm_worker = [
            args.ar_python,
            "-m",
            "acemusic.backend.pytorch.lm",
            "--checkpoint",
            str(args.target),
        ]
        if args.kv_cache_memory_bytes is not None:
            lm_worker.extend(["--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes)])
        if args.gpu_memory_utilization is not None:
            lm_worker.extend(["--gpu-memory-utilization", str(args.gpu_memory_utilization)])
        if args.drafter:
            lm_worker.extend(["--drafter", str(args.drafter)])
    if audio == "cpp":
        # The audio program tokenizes with the language model's vocabulary, nothing more.
        audio_worker = [
            args.audio_python,
            "-m",
            "acemusic.backend.cpp.worker",
            "--dit",
            str(converted(gguf, "dit.gguf")),
            "--decoder",
            str(converted(gguf, "decoder.gguf")),
            "--lm",
            str(converted(gguf, "lm.gguf")),
        ]
        source = Path(args.dit) / "weights.safetensors"
        if source.is_file():
            from ..dit_refiner import refiner_digest

            audio_worker.extend(["--expected-refiner", refiner_digest(source)])
    elif audio == "mlx":
        audio_worker = [
            "env",
            "MLX_CONV_WINOGRAD=0",
            args.audio_python,
            "-m",
            "acemusic.backend.mlx.worker",
            "--dit",
            str(args.dit),
            "--decoder",
            str(args.decoder),
        ]
    else:
        audio_worker = [
            args.audio_python,
            "-m",
            "acemusic.backend.pytorch.worker",
            "--dit",
            str(args.dit),
            "--decoder",
            str(args.decoder),
        ]
    # Metal has no device choice: the MLX worker takes no --device.
    if args.audio_device and audio != "mlx":
        audio_worker.extend(["--device", args.audio_device])
    return {"lm": lm_worker, "audio": audio_worker}


def add_model_arguments(parser):
    """Model locations and Python environments shared by the command line and the service."""
    parser.add_argument(
        "--models",
        type=Path,
        default=settings.directory("models"),
        help="Directory holding lm/, drafter/, dit/ and decoder/ "
        "(default: the directory saved in the settings, else models/ in this repository)",
    )
    parser.add_argument("--target", type=Path, help="Language model directory instead of MODELS/lm")
    parser.add_argument("--drafter", type=Path, help="DSpark draft model directory instead of MODELS/drafter")
    parser.add_argument("--dit", type=Path, help="DiT directory instead of MODELS/dit")
    parser.add_argument("--decoder", type=Path, help="Audio decoder directory instead of MODELS/decoder")
    parser.add_argument(
        "--backend",
        choices=("mlx", "pytorch", "cpp"),
        help="Audio backend (default: MLX on Apple Silicon, otherwise PyTorch); "
        "cpp renders the DiT and the decoder in the C++ program, which is "
        "much slower than PyTorch and warns when it starts",
    )
    parser.add_argument(
        "--lm-backend",
        choices=("mlx", "vllm", "transformers", "cpp", "nanovllm"),
        help="Language model runtime, chosen independently of --backend (Apple Silicon "
        "defaults to MLX, the cpp audio backend to cpp, otherwise vLLM when the "
        "worker environment has it and the captured-graph runtime nanovllm when it "
        "does not; transformers is a portable baseline on plain Transformers; cpp "
        "samples on llama.cpp from MODELS/gguf)",
    )
    parser.add_argument(
        "--kv-cache-memory-bytes",
        type=int,
        help="vLLM KV cache budget in bytes (default: sized to the GPU, which the audio models share)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        help="vLLM's share of the GPU (default: sized to the GPU, which the audio models share)",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="finish and stop the language model before the audio models start, "
        "for a GPU that cannot hold both; audio is not streamed while tokens arrive",
    )
    parser.add_argument("--audio-device", help="PyTorch device, for example cuda, mps or cpu")
    parser.add_argument(
        "--lm-device",
        help="Transformers baseline device, for example cuda, mps or cpu "
        "(default: the first available of cuda, mps, cpu)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(4, 8, 16),
        help="LM weight precision (default: 4; cpp loads the smallest converted GGUF, "
        "16 = F16, 8 = Q8_0, 4 = Q4_K_M; nanovllm packs to 4 bits as it loads "
        "and accepts 8 or 16 as well; vllm loads the compressed-tensors checkpoint "
        "of that width, --target or MODELS/lm-int4 / lm-int8 (FP8 and MXFP8 through "
        "--target), and BF16 without it; "
        "transformers runs BF16 only)",
    )
    parser.add_argument(
        "--draft-text",
        type=draft_length,
        help="Draft proposals per round for text tokens (plan and score); 0 turns drafting off. "
        "Defaults to the backend's own choice (cpp 7, MLX a measured table)",
    )
    parser.add_argument(
        "--draft-music",
        type=draft_length,
        help="Draft proposals per round for music tokens; 0 turns drafting off, and the cpp "
        "backend then does not load the draft model at all. Defaults to the backend's own "
        "choice (cpp 0, MLX 4)",
    )
    parser.add_argument("--ar-python", default=sys.executable, help="Python environment for the language model")
    parser.add_argument(
        "--audio-python", default=sys.executable, help="Python environment for the DiT and audio decoder"
    )
