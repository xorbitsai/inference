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

# CI: linux

from pathlib import Path
from unittest.mock import Mock

import pytest
from packaging.requirements import Requirement

from .... import constants
from ....core.utils import (
    filter_virtualenv_packages_by_markers,
    merge_virtual_env_packages,
)
from ....core.virtual_env_manager import get_engine_virtualenv_packages
from ... import utils
from ..cache_manager import EmbeddingCacheManager
from ..embed_family import (
    EMBEDDING_ENGINES,
    check_engine_by_model_name_and_engine_with_virtual_env,
    get_default_embedding_engine,
    match_embedding,
)
from ..sentence_transformers.adapters import get_adapter_class
from ..sentence_transformers.adapters.omnievie import OmniEVIEAdapter
from ..sentence_transformers.core import SentenceTransformerEmbeddingModel
from ..transformers.omnievie import OmniEVIEEmbeddingModel

NAME = "OmniEVIE-4B"


@pytest.mark.parametrize(
    "hub,model_id,revision",
    [
        ("huggingface", "tencent/OmniEVIE-4B", "main"),
        ("modelscope", "tencent-community/OmniEVIE-4B", "master"),
    ],
)
def test_omnievie_snapshot(hub, model_id, revision, tmp_path, monkeypatch):
    family = match_embedding(NAME, "pytorch", "none", download_hub=hub)
    assert family.is_builtin
    assert family.dimensions == 2048
    assert family.max_tokens == 262144
    assert family.language == ["multilingual"]
    assert family.to_description()["model_ability"] == [
        "embed",
        "embed_vision",
        "embed_video",
    ]
    spec = family.model_specs[0]
    assert (spec.model_hub, spec.model_id, spec.model_revision) == (
        hub,
        model_id,
        revision,
    )

    # Both engines consume the same complete snapshot, including nested ST modules.
    files = (
        "model.safetensors",
        "query_gate.safetensors",
        "config.json",
        "1_Dense/model.safetensors",
        "1_Dense/config.json",
        "2_Normalize/config.json",
        "3_MultiVectorMask/config.json",
        "modules.json",
        "config_sentence_transformers.json",
        "sentence_bert_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
    )
    snapshot = tmp_path / "snapshot"
    for filename in files:
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(utils, "IS_NEW_HUGGINGFACE_HUB", True)
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(utils, "retry_snapshot_download", download)
    manager = EmbeddingCacheManager(family)
    cached = Path(manager.cache())
    assert all((cached / filename).is_file() for filename in files)
    assert manager.cache() == str(cached)
    download.assert_called_once()
    assert download.call_args.args[3] == model_id
    assert download.call_args.kwargs == {"revision": revision}


def test_omnievie_engines(monkeypatch):
    assert get_default_embedding_engine(NAME, "pytorch") == "sentence_transformers"
    assert get_adapter_class(NAME) is OmniEVIEAdapter
    engines = {
        "sentence_transformers": SentenceTransformerEmbeddingModel,
        "transformers": OmniEVIEEmbeddingModel,
    }
    available = utils.get_engine_params_by_name_with_virtual_env(
        "embedding", NAME, True
    )
    assert {
        name for name, params in available.items() if isinstance(params, list)
    } == set(engines)
    # A supervisor started without the optional packages can still launch either engine.
    monkeypatch.setitem(EMBEDDING_ENGINES, NAME, {})
    for name, cls in engines.items():
        assert (
            check_engine_by_model_name_and_engine_with_virtual_env(
                name, NAME, "pytorch", "none"
            )
            is cls
        )


def test_omnievie_virtualenvs():
    recipe = match_embedding(NAME).virtualenv
    assert not recipe.online_only_engines

    def dependencies(engine):
        packages = merge_virtual_env_packages(
            get_engine_virtualenv_packages(engine) + recipe.packages, None
        )
        selected = filter_virtualenv_packages_by_markers(packages, engine, "13.0")
        assert {"#system_torch#", "#system_torchvision#"} <= set(selected)
        requirements = [
            Requirement(spec) for spec in selected if not spec.startswith("#")
        ]
        return {r.name: r for r in requirements}

    st = dependencies("sentence_transformers")
    native = dependencies("transformers")
    assert {"image", "video"} <= st["sentence-transformers"].extras
    assert "av" in st
    assert "omnievie" not in st and "flash-attn" not in st
    assert "sentence-transformers" not in native
    assert "omnievie" not in native
    assert {"flash-attn", "scikit-learn", "numpy"} <= native.keys()
    assert "1.25" not in native["numpy"].specifier
    assert "5.20.0" in st["transformers"].specifier  # Python 3.10
    assert "5.22.1" in st["transformers"].specifier
    assert "5.13.1" in native["transformers"].specifier
