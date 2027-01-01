# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""OpenBMB MiniCPM-o 5.5 routed-expert W4A16 checkpoints."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ...utils import ModelArtifactSource, create_symlink
from .core import OmniModel

_PROCESSOR_FILES = [
    "config.json",
    "configuration_minicpmo.py",
    "fc_protocol.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenization_minicpmo_fast.py",
    "special_tokens_map.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "processing_minicpmo.py",
    "mrope_canvas.py",
    "utils.py",
    "generation_config.json",
]


def rtn_processor_spec(family, processor_path: str | None):
    """Resolve the companion for both download accounting and cache-only launches."""
    from ..llm_family import match_llm

    spec = family.model_specs[0]
    if (
        family.model_name != "MiniCPM-o-5.5"
        or spec.model_format != "pytorch"
        or spec.quantization != "Int4"
        or family._model_path_supplied
        or spec.model_uri
        or processor_path
    ):
        return None
    # The GPTQ release has the same embedding and output token rows as RTN,
    # and ships the complete duplex vocabulary. Never fetch a second set of weights.
    gptq = match_llm("MiniCPM-o-5.5", "gptq", 35, "Int4", download_hub=spec.model_hub)
    if not gptq or not gptq.model_specs or not gptq.model_specs[0].model_id:
        raise ValueError("Cannot resolve MiniCPM-o 5.5 duplex processor")
    return gptq.model_specs[0]


def _legacy_rtn(config: dict) -> bool:
    return config.get("version") == "4.6" and config.get("vocab_size") == 248168


def _cache_processor(root: Path, spec) -> Path:
    from filelock import FileLock

    # Keep only metadata links in the managed RTN cache. A second launch can
    # then use the companion offline without consulting either hub's API.
    cache = root.resolve() / ".xinference-processor" / spec.model_hub
    required = (
        "config.json",
        "tokenizer.json",
        "configuration_minicpmo.py",
        "fc_protocol.py",
    )
    with FileLock(str(cache) + ".lock"):
        if all((cache / name).is_file() for name in required):
            return cache
        snapshot = ModelArtifactSource(spec.model_hub).snapshot_download(
            spec.model_id, revision=spec.model_revision, allow_patterns=_PROCESSOR_FILES
        )
        create_symlink(snapshot, str(cache), allow_patterns=_PROCESSOR_FILES)
        for name in required:
            if not (cache / name).is_file():
                raise FileNotFoundError(f"Missing {name} in {spec.model_id}")
    return cache


class MiniCPMO55Weights(OmniModel):
    model_path: str
    supported_weights = {
        "pytorch": ("none", None, "Int4"),  # BF16 or offline RTN
        "awq": ("Int4",),
        "gptq": ("Int4",),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Worker download-only requests construct this adapter but skip load().
        spec = rtn_processor_spec(self.model_family, self.config.get("processor_path"))
        if not spec:
            return
        root = Path(self.model_path)
        if _legacy_rtn(json.loads((root / "config.json").read_bytes())):
            self.config["processor_path"] = str(_cache_processor(root, spec))

    @classmethod
    def match_json(cls, llm_family, llm_spec, quantization):
        if (
            quantization == "Int4"
            and getattr(llm_spec, "quantization_method", None) != "compressed-tensors"
        ):
            return False, "Requires offline MiniCPM-o 5.5 compressed-tensors weights"
        return super().match_json(llm_family, llm_spec, quantization)

    def load(self) -> None:
        if self.quantization != "Int4":
            return super().load()
        original = self.model_path
        self._checkpoint = tempfile.TemporaryDirectory(prefix="xinference-minicpmo55-")
        try:
            view = Path(self._checkpoint.name)
            self._prepare_checkpoint(
                Path(original),
                view,
                self.config.get("processor_path"),
            )
            self.model_path = str(view)
            super().load()
        except BaseException:
            self._checkpoint.cleanup()
            raise
        finally:
            self.model_path = original

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            if hasattr(self, "_checkpoint"):
                self._checkpoint.cleanup()

    @classmethod
    def _prepare_checkpoint(
        cls,
        source: Path,
        view: Path,
        processor_path: str | None = None,
    ) -> None:
        """Adapt module names without editing the shared hub snapshot."""
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        quant = config.get("quantization_config") or {}
        groups = list(quant.get("config_groups", {}).values())
        if (
            quant.get("quant_method") != "compressed-tensors"
            or len(groups) != 1
            or groups[0].get("weights", {}).get("num_bits") != 4
            or groups[0].get("input_activations") is not None
        ):
            raise ValueError("Expected MiniCPM-o 5.5 compressed-tensors W4A16 weights")
        # Both runtimes rename llm.model and fuse projections. The checkpoint's
        # literal ignore list is in HF coordinates. Only routed MoE projections
        # have packed weights, never shared_expert, attention or the Talker.
        index_name = "model.safetensors.index.json"
        index = json.loads((source / index_name).read_bytes())
        weights = index["weight_map"]
        packed = [key for key in weights if key.endswith(".weight_packed")]
        if not packed or any(".mlp.experts." not in key for key in packed):
            raise ValueError("Expected MiniCPM-o 5.5 expert-only quantization")
        if _legacy_rtn(config):
            # The initial RTN snapshot has a 248144-entry tokenizer and lacks
            # the composite Qwen3.5 text config required by the native engines.
            if not processor_path:
                raise ValueError(
                    "Specify processor_path for a local MiniCPM-o 5.5 processor"
                )
            processor = Path(processor_path).absolute()
            config = json.loads((processor / "config.json").read_bytes())
            if (
                config.get("vocab_size") != 248168
                or not config.get("duplex_slot_protocol")
                or not (processor / "tokenizer.json").is_file()
                or not (processor / "configuration_minicpmo.py").is_file()
            ):
                raise ValueError("Expected MiniCPM-o 5.5 duplex processor files")
            config["quantization_config"] = quant
            for name in _PROCESSOR_FILES:
                if name != "config.json" and (processor / name).is_file():
                    (view / name).symlink_to(processor / name)
        quant["ignore"] = [r"re:^(?!.*\.mlp\.experts(?:\.|$)).*"]
        cls._prepare_vision(source, view, index)
        for path in source.absolute().iterdir():
            if path.name == ".xinference-processor" or (view / path.name).exists():
                continue
            if path.name == "assets" and not (path / "ref_audio_en.wav").is_file():
                # Some releases ship only the original reference. Both native
                # engines look up ref_audio_en.wav in the 5.5 preset.
                assets = view / "assets"
                assets.mkdir()
                for item in path.iterdir():
                    (assets / item.name).symlink_to(
                        item, target_is_directory=item.is_dir()
                    )
                if (assets / "HT_ref_audio.wav").is_file():
                    (assets / "ref_audio_en.wav").symlink_to("HT_ref_audio.wav")
            elif path.name != "config.json":
                (view / path.name).symlink_to(path, target_is_directory=path.is_dir())
        (view / "config.json").write_text(json.dumps(config), encoding="utf-8")

    @staticmethod
    def _prepare_vision(source: Path, view: Path, index: dict) -> None:
        """SGLang-Omni handles both the original and final vision layouts."""
