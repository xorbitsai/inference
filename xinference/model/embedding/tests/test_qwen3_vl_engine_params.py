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

import asyncio
import base64
import os
import site
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xinference.constants import XINFERENCE_VIRTUAL_ENV_DIR
from xinference.core import worker as worker_mod
from xinference.core.exceptions import InvalidModelRequestError
from xinference.core.worker import WorkerActor
from xinference.model.embedding import _install
from xinference.model.embedding.cache_manager import EmbeddingCacheManager
from xinference.model.embedding.core import create_embedding_model_instance
from xinference.model.embedding.embed_family import match_embedding
from xinference.model.embedding.sentence_transformers import core as st_core
from xinference.model.embedding.sentence_transformers.adapters import qwen3_vl
from xinference.model.utils import (
    check_dependency_available,
    get_engine_params_by_name,
    get_engine_params_by_name_with_virtual_env,
)


def _assert_engine_params(params, engine_name):
    assert engine_name in params
    # Skip assertion if engine is unavailable (returns error message string)
    if isinstance(params[engine_name], str):
        return
    assert isinstance(params[engine_name], list)
    assert params[engine_name], f"{engine_name} params should not be empty"
    item = params[engine_name][0]
    assert item.get("model_format") == "pytorch"
    assert item.get("quantization") == "none"


def test_qwen3_vl_embedding_engine_params_with_virtualenv():
    _install()
    params = get_engine_params_by_name_with_virtual_env(
        "embedding", "Qwen3-VL-Embedding-2B", enable_virtual_env=True
    )
    assert isinstance(params, dict)
    _assert_engine_params(params, "sentence_transformers")
    _assert_engine_params(params, "vllm")
    # vLLM is a declared virtualenv marker for this model, so it must be
    # offered even when vLLM is not installed locally (installed on demand).
    # This guards the regression where the vision match_json rejected the
    # engine with "vLLM is not installed" before the virtualenv exemption.
    assert isinstance(
        params["vllm"], list
    ), f"vLLM should be available under virtualenv, got {params['vllm']!r}"


def test_qwen3_vl_embedding_strict_with_old_vllm_when_virtualenv_disabled(
    monkeypatch,
):
    """Request-level enable_virtual_env=False must stay strict.

    Exercises the exact function the Worker calls on the disabled path
    (get_engine_params_by_name), not just the virtualenv-aware wrapper. Even
    when the process-global XINFERENCE_ENABLE_VIRTUAL_ENV default is true, a
    disabled discovery must not exempt the Qwen3-VL vLLM>=0.14.0 version check:
    with an old vLLM installed and no virtualenv, launching would fail, so vLLM
    must not be listed. When virtualenv is enabled it is offered again
    (installed on demand). Regression for the registry baking the exemption in
    at import time and the strict path reusing it.
    """
    import sys
    import types

    import xinference.constants as constants

    _install()

    # Global default true (as shipped), plus a simulated old local vLLM.
    monkeypatch.setattr(constants, "XINFERENCE_ENABLE_VIRTUAL_ENV", True)
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__version__ = "0.11.2"
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    # Worker's disabled path.
    disabled = get_engine_params_by_name(
        "embedding", "Qwen3-VL-Embedding-2B", enable_virtual_env=False
    )
    assert not isinstance(
        disabled.get("vllm"), list
    ), f"vLLM must be strict (not available) with old vLLM and virtualenv disabled, got {disabled.get('vllm')!r}"

    # Worker's virtualenv-enabled path.
    enabled = get_engine_params_by_name_with_virtual_env(
        "embedding", "Qwen3-VL-Embedding-2B", enable_virtual_env=True
    )
    assert isinstance(
        enabled.get("vllm"), list
    ), f"vLLM should be available under virtualenv, got {enabled.get('vllm')!r}"


def test_qwen3_vl_embedding_prepared_install_list_has_single_vllm_req():
    """Only one vLLM requirement must reach the installer.

    The virtualenv spec must not carry both #vllm_dependencies# (vllm>=0.11.2)
    and vllm>=0.14.0: with skip_installed and a parent vLLM 0.11.2-0.13.x, the
    resolver pins the first (satisfied) requirement and then conflicts with the
    second. This asserts the *prepared install list* (expansion + marker
    filtering, i.e. the Worker path), not just discovery, contains exactly one
    vLLM requirement pinned to >=0.14.0.
    """
    from xinference.core.utils import filter_virtualenv_packages_by_markers
    from xinference.core.virtual_env_manager import (
        expand_engine_dependency_placeholders,
    )

    _install()
    family = match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none")
    expanded = expand_engine_dependency_placeholders(family.virtualenv.packages, "vllm")
    prepared = filter_virtualenv_packages_by_markers(expanded, "vllm", None)
    vllm_reqs = [p for p in prepared if p.lower().startswith("vllm")]
    assert vllm_reqs == [
        "vllm>=0.14.0"
    ], f"expected a single vllm>=0.14.0 requirement, got {vllm_reqs!r}"


def test_qwen3_vl_embedding_format_check_not_bypassed_under_virtualenv(monkeypatch):
    """virtualenv must not bypass format/prefix compatibility checks.

    The virtualenv exemption only covers the missing-library / old-version
    rejection; an incompatible model_format (e.g. ggufv2, which the vLLM
    embedding engine does not support) must still be rejected even when vLLM is
    absent and virtualenv is enabled, since virtualenv cannot make an
    incompatible spec work. Regression for the early ``return True``.
    """
    import sys

    from xinference.model.embedding.vllm.core import VLLMEmbeddingModel
    from xinference.model.utils import virtualenv_discovery_var

    _install()

    # vLLM absent + virtualenv enabled for this discovery scope.
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    token = virtualenv_discovery_var.set(True)
    try:
        family = match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none")
        good_spec = family.model_specs[0]
        assert good_spec.model_format == "pytorch"

        # Derive an incompatible spec by flipping the format to ggufv2.
        if hasattr(good_spec, "model_copy"):
            bad_spec = good_spec.model_copy(update={"model_format": "ggufv2"})
        else:
            bad_spec = good_spec.copy(update={"model_format": "ggufv2"})

        result = VLLMEmbeddingModel.match_json(family, bad_spec, "none")
        assert result is not True, "ggufv2 must not be accepted by vLLM embedding"
        assert isinstance(result, tuple) and result[0] is False

        assert VLLMEmbeddingModel.match_json(family, good_spec, "none") is True
    finally:
        virtualenv_discovery_var.reset(token)


@pytest.mark.parametrize("size", ("2B", "8B"))
def test_qwen3_vl_vllm_reuses_original_cache(size, tmp_path, monkeypatch):
    from xinference import constants
    from xinference.model import utils as model_utils

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    download = Mock(side_effect=AssertionError("Cache reuse must not download files"))
    monkeypatch.setattr(model_utils, "retry_snapshot_download", download)
    _install()
    name = f"Qwen3-VL-Embedding-{size}"
    family = match_embedding(name, "pytorch", "none")
    packages = family.virtualenv.packages
    assert any(
        package.startswith("sentence-transformers[image,video]>=6.3.0")
        for package in packages
    )
    legacy = tmp_path / "v2" / f"{name}-pytorch-none"
    legacy.mkdir(parents=True)
    (legacy / "config.json").write_text("{}")
    model = create_embedding_model_instance(
        name, name, "vllm", "pytorch", "none", enable_virtual_env=True
    )
    assert model._model_path == str(legacy)
    download.assert_not_called()


@pytest.mark.parametrize("hub", ("huggingface", "modelscope"))
def test_qwen3_vl_st_completes_original_cache(hub, tmp_path, monkeypatch):
    from xinference import constants
    from xinference.model.utils import ModelArtifactSource

    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path))
    _install()
    name = "Qwen3-VL-Embedding-2B"
    cache = tmp_path / "v2" / f"{name}-pytorch-none"
    cache.mkdir(parents=True)
    weight = cache / "model.safetensors"
    weight.write_bytes(b"old weights")
    (cache / "sentence_bert_config.json").write_text("existing config")
    snapshot = tmp_path / "snapshot"
    missing = {
        "1_Pooling/config.json",
        "config_sentence_transformers.json",
        "modules.json",
    }
    for name_in_snapshot in missing:
        artifact = snapshot / name_in_snapshot
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("{}")

    calls = []

    def snapshot_download(self, model_id, *, revision, allow_patterns):
        calls.append((self.hub, model_id, revision, set(allow_patterns)))
        return str(snapshot)

    monkeypatch.setattr(ModelArtifactSource, "snapshot_download", snapshot_download)
    family = match_embedding(name, "pytorch", "none", download_hub=hub)
    for _ in range(2):
        model = create_embedding_model_instance(
            name,
            name,
            "sentence_transformers",
            "pytorch",
            "none",
            download_hub=hub,
            enable_virtual_env=True,
        )
        assert model._model_path == str(cache)

    assert calls == [
        (hub, f"Qwen/{name}", family.model_specs[0].model_revision, missing)
    ]
    assert all((cache / filename).is_file() for filename in missing)
    assert weight.read_bytes() == b"old weights"
    assert (cache / "sentence_bert_config.json").read_text() == "existing config"


def test_qwen3_vl_st_version_check_respects_virtualenv(monkeypatch):
    from xinference.model.utils import virtualenv_discovery_var

    monkeypatch.setattr(qwen3_vl, "_qwen3_vl_version_error", lambda: "old dependency")
    family = SimpleNamespace(model_name="Qwen3-VL-Embedding-2B")
    spec = SimpleNamespace(model_format="pytorch")
    for enabled, expected in [(False, (False, "old dependency")), (True, True)]:
        token = virtualenv_discovery_var.set(enabled)
        try:
            assert (
                st_core.SentenceTransformerEmbeddingModel.match_json(
                    family, spec, "none"
                )
                == expected
            )
        finally:
            virtualenv_discovery_var.reset(token)


@pytest.fixture
def qwen3_vl_st_stub():
    family = match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none")
    model = st_core.SentenceTransformerEmbeddingModel(
        "qwen", "unused", family, batch_size=1
    )
    model._model = SimpleNamespace(encode=Mock(return_value=torch.ones(1, 1)))
    return model


@pytest.fixture
def qwen3_vl_png_data_uri() -> str:
    from PIL import Image

    with BytesIO() as png:
        Image.new("RGB", (64, 64)).save(png, format="PNG")
        return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()


@pytest.mark.parametrize("mixed", [False, True], ids=["legacy", "image-url"])
def test_qwen3_vl_st_flat_null_media_is_absent(
    qwen3_vl_st_stub, qwen3_vl_png_data_uri, mixed
):
    adapter = qwen3_vl_st_stub._adapter
    sample = {"text": "hi"}
    if mixed:
        sample["image_url"] = qwen3_vl_png_data_uri
    with_null = {**sample, "video": None}
    if not mixed:
        with_null["image"] = None
    assert adapter._qwen3_vl_messages(with_null) == adapter._qwen3_vl_messages(sample)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key,value,media_url_key",
    [
        pytest.param("video", [], None, id="legacy-video"),
        pytest.param("image", "", None, id="legacy-image"),
        pytest.param("video", [], "image_url", id="image-url"),
        pytest.param("video", [], "video_url", id="video-url"),
    ],
)
async def test_qwen3_vl_st_rejects_empty_flat_media_like_typed(
    qwen3_vl_st_stub, qwen3_vl_png_data_uri, key, value, media_url_key
):
    model = qwen3_vl_st_stub
    flat_input = {key: value}
    if media_url_key is not None:
        media_urls = {
            "image_url": qwen3_vl_png_data_uri,
            "video_url": "data:video/mp4;base64,YQ==",
        }
        flat_input = {
            "text": "caption",
            media_url_key: media_urls[media_url_key],
            **flat_input,
        }
    try:
        with pytest.raises(InvalidModelRequestError) as typed_error:
            await model.create_embedding({"content": [{"type": key, key: value}]})
        with pytest.raises(InvalidModelRequestError) as flat_error:
            await model.create_embedding(flat_input)
        assert flat_error.value.client_message == typed_error.value.client_message
        model._model.encode.assert_not_called()
    finally:
        task = model._process_batch_task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def test_qwen3_vl_st_native_encode_preserves_request_order():
    model = st_core.SentenceTransformerEmbeddingModel.__new__(
        st_core.SentenceTransformerEmbeddingModel
    )
    model.model_family = SimpleNamespace(model_name="Qwen3-VL-Embedding-2B")
    model._kwargs = {"num_frames": 8, "max_frames": 2}
    model._model_uid = "qwen"
    model._model_name = model.model_family.model_name
    model._fix_langchain_openai_inputs = lambda value: value
    model._clean_cache_if_needed = Mock()
    model._adapter._prepare_qwen3_vl_frame_list = Mock(
        side_effect=lambda frames: frames
    )

    def encode(inputs, **kwargs):
        return torch.tensor(
            [[len(messages[0]["content"][-1]["text"])] for messages in inputs],
            dtype=torch.float32,
        )

    model._model = SimpleNamespace(encode=Mock(side_effect=encode))
    image = "data:image/png;base64,YQ=="
    result = model._create_embedding(
        [
            "A",
            {"image": image, "text": "BB", "instruction": "Find images"},
            {"text": "CCC"},
            {
                "video": "data:video/mp4;base64,YQ==",
                "text": "DDDD",
                "fps": 2,
                "max_frames": 3,
            },
            {"text": "EEEEE", "image": image, "video": [image] * 10},
            "",
            {"text": ""},
            {},
        ],
        dimensions=1,
        normalize_embedding=False,
    )
    assert [row["embedding"] for row in result["data"]] == [
        [1.0],
        [2.0],
        [3.0],
        [4.0],
        [5.0],
        [4.0],
        [4.0],
        [4.0],
    ]
    assert result["usage"]["prompt_tokens"] == -1
    assert result.token_counts == [-1] * 8
    default, instructed, video, frames = model._model.encode.call_args_list
    assert default.kwargs["prompt"] is None
    assert [messages[0]["content"] for messages in default.args[0][-3:]] == [
        [{"type": "text", "text": "NULL"}]
    ] * 3
    assert instructed.kwargs["prompt"] == "Find images."
    assert instructed.kwargs["truncate_dim"] == 1
    assert instructed.kwargs["normalize_embeddings"] is False
    assert instructed.args[0][0][0]["content"][0] == {
        "type": "image",
        "image": image,
    }
    assert video.kwargs["processing_kwargs"] == {
        "video": {
            "fps": 2,
            "max_frames": 3,
            "do_sample_frames": True,
            "do_resize": False,
        }
    }
    assert frames.kwargs["processing_kwargs"] == {
        "video": {"do_sample_frames": False, "do_resize": False}
    }
    assert frames.args[0][0][0]["content"] == [
        {"type": "video", "video": [image, image]},
        {"type": "image", "image": image},
        {"type": "text", "text": "EEEEE"},
    ]


@pytest.fixture(scope="module")
def qwen3_vl_cpu_checkpoint(tmp_path_factory):
    if error := qwen3_vl._qwen3_vl_version_error():
        pytest.skip(error)

    from sentence_transformers import SentenceTransformer
    from sentence_transformers.base.modules.transformer import Transformer
    from sentence_transformers.sentence_transformer.modules.pooling import Pooling
    from tokenizers import Tokenizer, models
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLConfig,
        Qwen3VLModel,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    checkpoint = tmp_path_factory.mktemp("qwen")
    media_tokens = [
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ]
    vocab = {token: i for i, token in enumerate(["[PAD]", "[UNK]", *media_tokens])}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[PAD]",
        extra_special_tokens=media_tokens,
    )
    template = (
        "{% for message in messages %}{% for item in message.content %}"
        "{% if item.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
        "{% elif item.type == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
        "{% else %}{{ item.text }}{% endif %}{% endfor %}{% endfor %}"
    )
    Qwen3VLProcessor(
        Qwen2VLImageProcessor(
            patch_size=16, size={"shortest_edge": 4096, "longest_edge": 1310720}
        ),
        tokenizer,
        Qwen3VLVideoProcessor(size={"shortest_edge": 4096, "longest_edge": 25165824}),
        chat_template=template,
    ).save_pretrained(checkpoint)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=32,
            deepstack_visual_indexes=[],
        ),
        image_token_id=vocab["<|image_pad|>"],
        video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"],
        vision_end_token_id=vocab["<|vision_end|>"],
    )
    Qwen3VLModel(config).save_pretrained(checkpoint)
    encoder = Transformer(str(checkpoint), transformer_task="feature-extraction")
    SentenceTransformer(
        modules=[encoder, Pooling(32, pooling_mode="lasttoken")], device="cpu"
    ).save_pretrained(checkpoint)
    return checkpoint


@pytest.mark.parametrize(
    "launch_kwargs,image_size,video_sizes,expected_image,expected_video",
    [
        (
            {"max_pixels": 4096, "num_frames": 8, "max_frames": 2},
            192,
            [192] * 10,
            [1, 4, 4],
            [1, 12, 12],
        ),
        (
            {
                "min_pixels": 65536,
                "total_pixels": 262144,
                "num_frames": 2,
                "max_frames": 2,
            },
            64,
            [768, 768],
            [1, 16, 16],
            [1, 32, 32],
        ),
        (
            {"total_pixels": 262144, "num_frames": 5, "max_frames": 3},
            64,
            [768] * 5,
            [1, 4, 4],
            [2, 22, 22],
        ),
        ({}, 64, [64], [1, 4, 4], [1, 4, 4]),
        ({"max_frames": 1}, 64, [64] * 3, [1, 4, 4], [1, 4, 4]),
        ({"num_frames": 2, "max_frames": 2}, 64, [1536, 1536], [1, 4, 4], [1, 54, 54]),
        (
            {"num_frames": 2, "max_frames": 2, "total_pixels": 3145728},
            64,
            [1024, 1024],
            [1, 4, 4],
            [1, 54, 54],
        ),
        ({"num_frames": 2, "max_frames": 2}, 64, [500, 530], [1, 4, 4], [1, 32, 32]),
    ],
    ids=[
        "image-and-frame-caps",
        "image-floor-and-video-budget",
        "odd-frame-cap",
        "single-frame",
        "sampled-to-one-frame",
        "default-per-frame-ceiling",
        "large-budget-per-frame-ceiling",
        "mixed-frame-sizes",
    ],
)
def test_qwen3_vl_st_preserves_launch_media_limits(
    qwen3_vl_cpu_checkpoint,
    launch_kwargs,
    image_size,
    video_sizes,
    expected_image,
    expected_video,
):
    from PIL import Image

    model = st_core.SentenceTransformerEmbeddingModel(
        "qwen",
        str(qwen3_vl_cpu_checkpoint),
        match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none"),
        device="cpu",
        **launch_kwargs,
    )
    model.load()

    def image_uri(size):
        with BytesIO() as png:
            Image.new("RGB", (size, size)).save(png, format="PNG")
            return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()

    grids = {}

    def capture_grids(_, args):
        for key in ("image_grid_thw", "video_grid_thw"):
            if key in args[0]:
                grids[key] = args[0][key][0].tolist()

    handle = model._model[0].register_forward_pre_hook(capture_grids)
    try:
        result = model._create_embedding(
            [
                {"image": image_uri(image_size)},
                {"video": [image_uri(size) for size in video_sizes]},
            ]
        )
    finally:
        handle.remove()

    assert [len(item["embedding"]) for item in result["data"]] == [32, 32]
    # The image uses 16x16 patches and the video groups two frames per patch.
    assert grids == {"image_grid_thw": expected_image, "video_grid_thw": expected_video}


@pytest.mark.parametrize(
    "video_size,source_frames,options,expected_grid",
    [
        (64, 12, {"max_frames": 8}, [2, 4, 4]),
        (64, 12, {"fps": 30, "max_frames": 16}, [6, 4, 4]),
        (1024, 12, {}, [2, 54, 54]),
        (64, 12, {"max_frames": 1}, [1, 4, 4]),
        (64, 1, {}, [1, 4, 4]),
    ],
    ids=["short", "high-fps", "pixel-cap", "cap-to-one", "single-source-frame"],
)
def test_qwen3_vl_st_video_file_limits(
    tmp_path, qwen3_vl_cpu_checkpoint, video_size, source_frames, options, expected_grid
):
    from PIL import Image
    from transformers.utils import is_torchcodec_available

    av = pytest.importorskip("av")
    if not is_torchcodec_available():
        pytest.skip("TorchCodec is required to exercise native video-file decoding")

    path = tmp_path / "video.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=12)
        stream.width = stream.height = video_size
        stream.pix_fmt = "yuv420p"
        for index in range(source_frames):
            image = Image.new("RGB", (video_size, video_size), (index * 12, 0, 0))
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())
    video_uri = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()

    model = st_core.SentenceTransformerEmbeddingModel(
        "qwen",
        str(qwen3_vl_cpu_checkpoint),
        match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none"),
        device="cpu",
    )
    model.load()

    grids = []

    def capture_grid(_, args):
        grids.extend(args[0]["video_grid_thw"].tolist())

    handle = model._model[0].register_forward_pre_hook(capture_grid)
    try:
        result = model._create_embedding({"video": video_uri, **options})
    finally:
        handle.remove()

    assert [len(item["embedding"]) for item in result["data"]] == [32]
    assert grids == [expected_grid]


def test_qwen3_vl_st_rejects_snapshot_without_modules(tmp_path, monkeypatch):
    model = st_core.SentenceTransformerEmbeddingModel.__new__(
        st_core.SentenceTransformerEmbeddingModel
    )
    model.model_family = SimpleNamespace(model_name="Qwen3-VL-Embedding-2B")
    model._model_path = str(tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "qwen3_vl_embedding.py").write_text("raise AssertionError")
    monkeypatch.setattr(qwen3_vl, "_qwen3_vl_version_error", lambda: None)
    with pytest.raises(ValueError, match="snapshot containing modules.json"):
        model.load()


def _get_cached_model_path():
    family = match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none")
    cache_manager = EmbeddingCacheManager(family)
    return cache_manager.cache()


def _get_virtualenv_site_packages(env_path: str) -> str:
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if os.name == "nt":
        return os.path.join(env_path, "Lib", "site-packages")
    return os.path.join(env_path, "lib", f"python{py_version}", "site-packages")


def _purge_modules(prefixes):
    for name in list(sys.modules):
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes):
            sys.modules.pop(name, None)


def _prepare_engine_virtualenv(engine_name: str, virtual_env_packages=None):
    family = match_embedding("Qwen3-VL-Embedding-2B", "pytorch", "none")
    settings = family.virtualenv
    if virtual_env_packages:
        # If the caller pins numpy, drop any system numpy placeholder to avoid conflicts.
        if any(pkg.lower().startswith("numpy") for pkg in virtual_env_packages):
            if settings is not None:
                if hasattr(settings, "model_copy"):
                    settings = settings.model_copy(deep=True)
                else:
                    settings = settings.copy(deep=True)
                assert settings is not None  # for mypy type narrowing
                settings.packages = [
                    pkg
                    for pkg in settings.packages
                    if not pkg.strip().startswith("#system_numpy#")
                ]
    py_version = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    env_path = os.path.join(
        XINFERENCE_VIRTUAL_ENV_DIR,
        "v4",
        family.model_name,
        engine_name.lower(),
        py_version,
    )
    manager = WorkerActor._create_virtual_env_manager(True, None, env_path)
    assert manager is not None
    previous_skip_installed = worker_mod.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED
    worker_mod.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED = False
    WorkerActor._prepare_virtual_env(
        manager,
        settings,
        virtual_env_packages=virtual_env_packages,
        model_engine=engine_name,
    )
    worker_mod.XINFERENCE_VIRTUAL_ENV_SKIP_INSTALLED = previous_skip_installed
    site_packages = _get_virtualenv_site_packages(env_path)
    if os.path.isdir(site_packages):
        site.addsitedir(site_packages)
        if site_packages in sys.path:
            sys.path.remove(site_packages)
            sys.path.insert(0, site_packages)
    return env_path


def test_qwen3_vl_embedding_sentence_transformers_startup_virtualenv():
    if not torch.cuda.is_available():
        pytest.skip("Qwen3-VL embedding startup tests require GPU")
    _install()
    _prepare_engine_virtualenv("sentence_transformers")
    _purge_modules(["sentence_transformers", "transformers", "PIL"])
    for module_name in ("sentence_transformers", "transformers", "PIL"):
        dep_check = check_dependency_available(module_name, module_name)
        if dep_check != True:
            pytest.skip(dep_check[1])
    model_path = _get_cached_model_path()
    model = create_embedding_model_instance(
        "qwen3-vl-embedding-st",
        "Qwen3-VL-Embedding-2B",
        "sentence_transformers",
        model_format="pytorch",
        quantization="none",
        model_path=model_path,
        enable_virtual_env=True,
    )
    model.load()
    result = model._create_embedding("A quiet beach", dimensions=128)
    assert len(result["data"][0]["embedding"]) == 128
