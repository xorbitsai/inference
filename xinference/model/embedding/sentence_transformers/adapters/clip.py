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

import base64
import json
import os
import re
import shutil
import tempfile
from io import BytesIO
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type

import torch

from ....utils import ModelArtifactSource
from ...multimodal import EmbeddingInput
from .base import EncodedEmbeddings, SentenceTransformerAdapter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def _atomic_write_text(path: str, content: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = file.name
            file.write(content)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _patch_json_file(path: str, update: Any) -> None:
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    update(data)
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(path, content)


def _copy_python_sources(source_dir: str, target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    for filename in os.listdir(source_dir):
        source_path = os.path.join(source_dir, filename)
        if filename.endswith(".py") and os.path.isfile(source_path):
            shutil.copyfile(source_path, os.path.join(target_dir, filename))


def _copy_python_sources_to_transformers_cache(source_dir: str) -> None:
    from transformers.dynamic_module_utils import (
        HF_MODULES_CACHE,
        TRANSFORMERS_DYNAMIC_MODULE_NAME,
        create_dynamic_module,
    )

    submodule = os.path.basename(source_dir)
    full_submodule = os.path.join(TRANSFORMERS_DYNAMIC_MODULE_NAME, submodule)
    create_dynamic_module(full_submodule)
    _copy_python_sources(source_dir, os.path.join(HF_MODULES_CACHE, full_submodule))


def _patch_python_source(
    path: str, original: str, replacement: str, marker: str
) -> None:
    with open(path, encoding="utf-8") as file:
        source = file.read()

    if marker in source:
        return
    if original not in source:
        raise RuntimeError(f"Unable to apply ModelScope compatibility patch to {path}")

    _atomic_write_text(path, source.replace(original, replacement, 1))


def _patch_jina_clip_config(data: Dict[str, Any], text_model_path: str) -> None:
    data["auto_map"] = {
        "AutoConfig": "configuration_clip.JinaCLIPConfig",
        "AutoModel": "modeling_clip.JinaCLIPModel",
    }
    text_config = data.get("text_config")
    if text_config is None:
        text_config = {}
    elif not isinstance(text_config, dict):
        raise RuntimeError("Invalid Jina CLIP text_config: expected a JSON object")
    text_config["hf_model_name_or_path"] = text_model_path
    data["text_config"] = text_config


def _patch_jina_clip_custom_st(model_path: str) -> None:
    custom_st_path = os.path.join(model_path, "custom_st.py")
    _patch_python_source(
        custom_st_path,
        "from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer",
        "from transformers import (\n"
        "    AutoConfig,\n"
        "    AutoImageProcessor,\n"
        "    AutoModel,\n"
        "    XLMRobertaTokenizerFast,\n"
        ")",
        "XLMRobertaTokenizerFast",
    )
    _patch_python_source(
        custom_st_path,
        "        self.tokenizer = AutoTokenizer.from_pretrained(\n"
        "            tokenizer_name_or_path or model_name_or_path,\n"
        "            **tokenizer_kwargs,\n"
        "        )",
        "        tokenizer_source = tokenizer_name_or_path or model_name_or_path\n"
        "        tokenizer_kwargs.pop('config', None)\n"
        "        self.tokenizer = XLMRobertaTokenizerFast.from_pretrained(\n"
        "            tokenizer_source,\n"
        "            **tokenizer_kwargs,\n"
        "        )",
        "tokenizer_kwargs.pop('config', None)",
    )


def _patch_jina_clip_modeling(model_path: str) -> None:
    modeling_path = os.path.join(model_path, "modeling_clip.py")
    _patch_python_source(
        modeling_path,
        "    AutoTokenizer,\n",
        "    AutoTokenizer,\n    XLMRobertaTokenizerFast,\n",
        "XLMRobertaTokenizerFast",
    )
    _patch_python_source(
        modeling_path,
        "            self.tokenizer = AutoTokenizer.from_pretrained(\n"
        "                self.config._name_or_path, trust_remote_code=True\n"
        "            )",
        "            self.tokenizer = XLMRobertaTokenizerFast.from_pretrained(\n"
        "                self.config._name_or_path\n"
        "            )",
        "self.tokenizer = XLMRobertaTokenizerFast.from_pretrained",
    )


def _patch_xlm_roberta_modeling(model_path: str) -> None:
    modeling_path = os.path.join(model_path, "modeling_xlm_roberta.py")
    _patch_python_source(
        modeling_path,
        "        self.tokenizer = AutoTokenizer.from_pretrained(\n"
        "            self.name_or_path, trust_remote_code=True\n"
        "        )",
        "        self.tokenizer = None",
        "self.tokenizer = None",
    )


def _prepare_modelscope_jina_clip_v2(
    model_path: str, artifact_source: ModelArtifactSource
) -> None:
    clip_impl_path = artifact_source.snapshot_download(
        "jinaai/jina-clip-implementation",
        allow_patterns=["*.py", "configuration.json"],
    )
    _copy_python_sources(clip_impl_path, model_path)
    _patch_jina_clip_custom_st(model_path)
    _patch_jina_clip_modeling(model_path)

    text_model_path = artifact_source.snapshot_download(
        "jinaai/jina-embeddings-v3", allow_patterns=["config.json"]
    )
    text_impl_path = artifact_source.snapshot_download(
        "jinaai/xlm-roberta-flash-implementation",
        allow_patterns=["*.py", "configuration.json"],
    )
    _copy_python_sources(text_impl_path, text_model_path)
    _patch_xlm_roberta_modeling(text_model_path)
    _copy_python_sources_to_transformers_cache(text_model_path)

    def patch_processor_config(data: Dict[str, Any]) -> None:
        data["auto_map"] = {
            "AutoImageProcessor": "processing_clip.JinaCLIPImageProcessor",
            "AutoProcessor": "processing_clip.JinaCLIPProcessor",
        }

    def patch_text_config(data: Dict[str, Any]) -> None:
        data["_name_or_path"] = text_model_path
        data["auto_map"] = {
            "AutoConfig": "configuration_xlm_roberta.XLMRobertaFlashConfig",
            "AutoModel": "modeling_lora.XLMRobertaLoRA",
            "AutoModelForMaskedLM": "modeling_xlm_roberta.XLMRobertaForMaskedLM",
            "AutoModelForPreTraining": (
                "modeling_xlm_roberta.XLMRobertaForPreTraining"
            ),
        }

    _patch_json_file(
        os.path.join(model_path, "config.json"),
        lambda data: _patch_jina_clip_config(data, text_model_path),
    )
    _patch_json_file(
        os.path.join(model_path, "preprocessor_config.json"), patch_processor_config
    )
    _patch_json_file(os.path.join(text_model_path, "config.json"), patch_text_config)


class ClipAdapter(SentenceTransformerAdapter):
    def count_tokens(
        self, features: Dict[str, Any], batch_size: int
    ) -> Tuple[int, List[int]]:
        # CLIP-style models report aggregate usage and no per-sample token count.
        total = sum(
            features[key].numel()
            for key in ("input_ids", "text_input_ids", "pixel_values")
            if key in features and hasattr(features[key], "numel")
        )
        return total, [-1] * batch_size

    def encode(
        self, sentences: EmbeddingInput, kwargs: Dict[str, Any]
    ) -> EncodedEmbeddings:
        from PIL import Image

        def base64_to_image(base64_str: str) -> Image.Image:
            base64_data = base64_str.split(",", 1)[1]
            byte_data = base64.b64decode(base64_data)
            image_data = BytesIO(byte_data)
            img = Image.open(image_data)
            return img

        objs: List[Any] = []
        if isinstance(sentences, str):
            objs.append(sentences)
        else:
            for item in sentences:
                if isinstance(item, dict):
                    if item.get("text") is not None:
                        objs.append(item["text"])
                    elif item.get("image") is not None:
                        if re.match(r"^data:image/.+;base64,", item["image"]):
                            image = base64_to_image(item["image"])
                            objs.append(image)
                        else:
                            objs.append(item["image"])
                    else:
                        raise ValueError("Please check the input data.")
                elif isinstance(item, str):
                    objs.append(item)
                else:
                    raise ValueError("Please check the input data.")

        embeddings, total_tokens, token_counts = super().encode(objs, kwargs)
        if isinstance(sentences, str):
            embeddings = [embeddings]
        return embeddings, total_tokens, token_counts


class JinaClipAdapter(ClipAdapter):
    def load_model(
        self,
        model_cls: Type["SentenceTransformer"],
        torch_dtype: Optional[torch.dtype],
        dimensions: Optional[int],
    ) -> "SentenceTransformer":
        if self.engine._model_spec.model_hub == "modelscope":
            _prepare_modelscope_jina_clip_v2(
                self.engine._model_path, ModelArtifactSource("modelscope")
            )
        return super().load_model(model_cls, torch_dtype, dimensions)
