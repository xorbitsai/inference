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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from .....core.exceptions import InvalidModelRequestError
from ....utils import get_engine_params_by_name_with_virtual_env
from ... import generate_engine_config_by_model_name
from ...cache_manager import EmbeddingCacheManager
from ...core import EmbeddingModelFamilyV2, create_embedding_model_instance
from ...embed_family import BUILTIN_EMBEDDING_MODELS, EMBEDDING_ENGINES
from .. import core


@pytest.fixture
def windows_host(monkeypatch):
    # Only change the runtime's host probe; pathlib still needs the real OS.
    monkeypatch.setattr(core, "os", SimpleNamespace(name="nt"))


def test_virtualenv_discovery_reports_unsupported_host(windows_host, monkeypatch):
    name = "WeMM-Embedding-Omni-5B"
    monkeypatch.setattr("xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    registered_engines = {}
    generate_engine_config_by_model_name(
        BUILTIN_EMBEDDING_MODELS[name][0], registered_engines
    )
    assert "wemm_gguf" not in registered_engines[name]
    monkeypatch.setitem(EMBEDDING_ENGINES, name, registered_engines[name])

    engines = get_engine_params_by_name_with_virtual_env(
        "embedding", name, enable_virtual_env=True
    )
    assert engines is not None
    assert engines["wemm_gguf"] == "The WeMM GGUF worker requires a POSIX platform."
    assert isinstance(engines["sentence_transformers"], list)


@pytest.mark.parametrize("engine", ["wemm_gguf", None])
def test_virtualenv_factory_rejects_unsupported_host_before_cache(
    windows_host, monkeypatch, engine
):
    cache = Mock(side_effect=AssertionError("unsupported host must not cache weights"))
    monkeypatch.setattr(EmbeddingCacheManager, "cache", cache)

    with pytest.raises(ValueError, match="requires a POSIX platform"):
        create_embedding_model_instance(
            "wemm", "WeMM-Embedding-Omni-5B", engine, "ggufv2", enable_virtual_env=True
        )
    cache.assert_not_called()


@pytest.mark.asyncio
async def test_worker_rejects_unsupported_host_before_virtualenv(windows_host):
    from .....core.worker import WorkerActor

    create_virtualenv = Mock(
        side_effect=AssertionError("unsupported host must not prepare a virtualenv")
    )
    # An omitted engine and format still resolve to GGUF for a GGUF quantization.
    worker = SimpleNamespace(_create_virtual_env_manager=create_virtualenv)
    with pytest.raises(ValueError, match="requires a POSIX platform"):
        await WorkerActor.launch_builtin_model.__wrapped__(
            worker,
            model_uid="wemm-0",
            model_name="WeMM-Embedding-Omni-5B",
            model_size_in_billions=None,
            model_format=None,
            quantization="q6_k",
            model_engine=None,
            model_type="embedding",
            download_hub="huggingface",
            enable_virtual_env=True,
        )
    create_virtualenv.assert_not_called()


@pytest.fixture
def advertised_gguf(monkeypatch):
    name = "WeMM-Embedding-Omni-5B"
    monkeypatch.setattr("xinference.constants.XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    monkeypatch.setattr(
        core.WeMMOmniGGUFEmbeddingModel, "check_host", classmethod(lambda cls: True)
    )
    engines = {}
    generate_engine_config_by_model_name(BUILTIN_EMBEDDING_MODELS[name][0], engines)
    monkeypatch.setitem(EMBEDDING_ENGINES, name, engines[name])
    return name


@pytest.mark.parametrize(
    "transformers_version,reason",
    [
        ("5.5.0", r"requires transformers==5\.11\.0, current: 5\.5\.0"),
        ("5.11.0", "Failed to import gguf"),
    ],
)
def test_shared_environment_checks_dependencies_before_gguf_cache(
    advertised_gguf, monkeypatch, transformers_version, reason
):
    monkeypatch.setattr(core, "version", lambda name: transformers_version)
    check_dependency = Mock(return_value=(False, "Failed to import gguf"))
    monkeypatch.setattr(core, "check_dependency_available", check_dependency)
    cache = Mock(side_effect=AssertionError("incompatible host must not cache weights"))
    monkeypatch.setattr(EmbeddingCacheManager, "cache", cache)

    with pytest.raises(ValueError, match=reason):
        create_embedding_model_instance(
            "wemm",
            advertised_gguf,
            None,
            "ggufv2",
            "Q6_K",
            download_hub="huggingface",
            enable_virtual_env=False,
        )

    cache.assert_not_called()
    if transformers_version == "5.11.0":
        check_dependency.assert_called_once_with("gguf", "gguf")


@pytest.mark.parametrize(
    "launch_options",
    [
        pytest.param({"enable_virtual_env": True}, id="managed"),
        pytest.param(
            {
                "enable_virtual_env": False,
                "_xinference_model_python_executable": "/recovery/bin/python",
            },
            id="recovery",
        ),
        pytest.param(
            {"enable_virtual_env": False, "_xinference_cache_only": True},
            id="cache-only",
        ),
    ],
)
def test_gguf_host_dependencies_are_only_required_for_shared_launch(
    advertised_gguf, tmp_path, monkeypatch, launch_options
):
    check_lib = Mock(side_effect=AssertionError("the worker is not the model runtime"))
    monkeypatch.setattr(core.WeMMOmniGGUFEmbeddingModel, "check_lib", check_lib)
    if "_xinference_model_python_executable" in launch_options:
        # A strict registry on an installation without GGUF dependencies
        # will omit the engine. Recovery uses the selected Python instead.
        monkeypatch.delitem(EMBEDDING_ENGINES[advertised_gguf], "wemm_gguf")
    cache_only = launch_options.get("_xinference_cache_only", False)
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(EmbeddingCacheManager, "cache", cache)

    model = create_embedding_model_instance(
        "wemm",
        advertised_gguf,
        None,
        "ggufv2",
        download_hub="huggingface",
        model_path=None if cache_only else str(tmp_path),
        **launch_options,
    )

    assert isinstance(model, core.WeMMOmniGGUFEmbeddingModel)
    assert model.model_family.model_specs[0].quantization == "Q6_K"
    assert cache.call_count == int(cache_only)
    check_lib.assert_not_called()


@pytest.fixture
def setup_model(tmp_path, monkeypatch):
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"embedding_dimension": 2560, "model_type": "qwen3_5"}', encoding="utf-8"
    )
    language = model_path / "language-Q8_0.gguf"
    language.touch()
    runner = tmp_path / "wemm-gguf-embed"
    runner.touch()
    runner.chmod(0o755)
    profile = SimpleNamespace(output_dimension=2560, mrl_dimensions=(64, 1024, 2560))

    runtime = Mock()
    runtime.return_value.profile = profile
    monkeypatch.setenv("XINFERENCE_WEMM_GGUF_SOURCE", str(tmp_path))
    monkeypatch.setenv("XINFERENCE_WEMM_GGUF_RUNNER", str(runner))
    monkeypatch.setattr(core.WeMMOmniGGUFEmbeddingModel, "check_lib", lambda _: True)
    monkeypatch.setattr(
        core.WeMMOmniGGUFEmbeddingModel, "check_host", classmethod(lambda _: True)
    )
    monkeypatch.setattr(core, "select_device", lambda device: device)
    monkeypatch.setattr(
        core,
        "_load_runtime",
        lambda source: (runtime, SimpleNamespace(from_config=lambda config: profile)),
    )

    family = EmbeddingModelFamilyV2(
        version=2,
        model_name="WeMM-Embedding-Omni-5B",
        dimensions=2560,
        max_tokens=8192,
        language=["en", "zh"],
        is_builtin=True,
        model_specs=[
            {
                "model_format": "ggufv2",
                "quantization": "Q8_0",
                "model_file_name_template": "language-{quantization}.gguf",
            }
        ],
    )
    model = core.WeMMOmniGGUFEmbeddingModel(
        "replica-0", str(model_path), family, device="cuda", gpu_layers=999
    )
    return SimpleNamespace(
        model=model,
        model_path=model_path,
        runner=runner,
        language=language,
        runtime=runtime,
    )


def test_load_selects_registered_language_and_releases_worker(setup_model):
    model = setup_model.model
    model.load()
    setup_model.runtime.assert_called_once_with(
        setup_model.model_path,
        setup_model.runner,
        device="cuda",
        weight_format="Q8_0",
        gpu_layers=999,
    )
    assert model._tokenizer is setup_model.runtime.return_value.processor.tokenizer
    model.stop()
    model.stop()
    setup_model.runtime.return_value.close.assert_called_once()


def test_load_requires_exact_quantization_file(setup_model):
    setup_model.language.rename(setup_model.model_path / "language-Q6_K.gguf")
    with pytest.raises(FileNotFoundError, match="language-Q8_0.gguf"):
        setup_model.model.load()
    setup_model.runtime.assert_not_called()


def test_load_rejects_mismatched_checkpoint_family(setup_model):
    (setup_model.model_path / "config.json").write_text(
        '{"embedding_dimension": 2560, "model_type": "qwen3_5_moe"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires checkpoint model_type"):
        setup_model.model.load()
    setup_model.runtime.assert_not_called()


@pytest.mark.parametrize("launch_fails", [False, True])
def test_staged_checkpoint_lifetime(setup_model, tmp_path, launch_fails):
    code = tmp_path / "blob"
    code.write_text("# checkpoint code", encoding="utf-8")
    try:
        (setup_model.model_path / "modeling.py").symlink_to(code)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    model = setup_model.model
    runtime = setup_model.runtime
    if launch_fails:
        runtime.side_effect = RuntimeError("worker failed")
        with pytest.raises(RuntimeError, match="worker failed"):
            model.load()
        (checkpoint_path, _) = runtime.call_args.args
        assert not checkpoint_path.exists()
    else:
        model.load()
        (checkpoint_path, _) = runtime.call_args.args
        assert not (checkpoint_path / "modeling.py").is_symlink()
        assert (checkpoint_path / "modeling.py").read_text() == "# checkpoint code"
        assert (checkpoint_path / setup_model.language.name).is_symlink()
        model.stop()
        assert not checkpoint_path.exists()


def test_native_pooling_dimension_and_token_counts_keep_input_order(setup_model):
    model = setup_model.model
    model.load()
    runtime_model = setup_model.runtime.return_value
    inputs = [
        {"input_ids": SimpleNamespace(shape=(1, 5))},
        {"input_ids": SimpleNamespace(shape=(1, 3))},
    ]
    runtime_model.processor.prepare.side_effect = inputs
    vectors = [[1.0] + [0.0] * 63, [0.0, 1.0] + [0.0] * 62]
    runtime_model.encode_prepared.side_effect = [
        torch.tensor([[value * 0.99609375 for value in vector]], dtype=torch.bfloat16)
        for vector in vectors
    ]

    result = model._create_embedding(["first", "next"], dimensions=64, model_uid="omni")

    assert result["model"] == "omni"
    assert result["model_replica"] == "replica-0"
    assert [item["index"] for item in result["data"]] == [0, 1]
    assert [item["embedding"] for item in result["data"]] == vectors
    assert result["usage"] == {"prompt_tokens": 8, "total_tokens": 8}
    assert [
        call.args[0]["conversations"][0]["value"]
        for call in runtime_model.processor.prepare.call_args_list
    ] == ["first", "next"]
    assert [
        (call.args[0], call.kwargs["dim"])
        for call in runtime_model.encode_prepared.call_args_list
    ] == [(inputs[0], 64), (inputs[1], 64)]
    with pytest.raises(InvalidModelRequestError, match="supports dimensions"):
        model._create_embedding("first", dimensions=32)
    assert runtime_model.encode_prepared.call_count == 2


def test_preserves_explicit_frames_and_original_video_audio(setup_model):
    model = setup_model.model
    model.load()
    runtime_model = setup_model.runtime.return_value
    prepared = []

    def prepare(sample):
        (media,) = sample["media"]
        files = media.get("frames") or [media["path"]]
        prepared.append(
            (
                sample["conversations"][0]["value"],
                media["type"],
                [Path(file).read_bytes() for file in files],
            )
        )
        return {"input_ids": SimpleNamespace(shape=(1, 4))}

    runtime_model.processor.prepare.side_effect = prepare
    runtime_model.encode_prepared.return_value = torch.tensor([[1.0] + [0.0] * 63])
    result = model._create_embedding(
        [
            {"video": ["data:image/png;base64,YQ==", "data:image/png;base64,Yg=="]},
            {"video": "data:video/mp4;base64,Yw==", "use_audio_in_video": True},
        ],
        dimensions=64,
    )

    assert prepared == [
        ("<video>", "video", [b"a", b"b"]),
        ("<video_audio>", "video_audio", [b"c"]),
    ]
    assert [item["index"] for item in result["data"]] == [0, 1]
