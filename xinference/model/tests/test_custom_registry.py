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

"""Custom models must not reuse the cache directory of another model."""

import importlib
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from ... import constants
from ..cache_manager import CacheManager
from ..custom import RegistryManager


@pytest.fixture
def isolated_cache_home(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "XINFERENCE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "XINFERENCE_MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setattr(CacheManager, "is_initialized", False)
    weights = tmp_path / "weights"
    weights.mkdir()
    return weights


def _volume_ignores_case(monkeypatch, ignores_case):
    from ..llm import custom as llm_custom

    # stands in for the cache volume, so the result does not depend on the host
    monkeypatch.setattr(llm_custom, "_volume_ignores_case", lambda path: ignores_case)


def _image(name, weights):
    from ..image.custom import CustomImageModelFamilyV2, ImageModelRegistry

    family = CustomImageModelFamilyV2(
        model_family="stable_diffusion",
        model_name=name,
        model_uri=str(weights),
        model_ability=["text2image"],
    )
    return ImageModelRegistry(), family


def _audio(name, weights, cache_name=None):
    from ..audio.custom import AudioModelRegistry, CustomAudioModelFamilyV2

    family = CustomAudioModelFamilyV2(
        model_family="whisper",
        model_name=name,
        model_uri=str(weights),
        multilingual=True,
        model_ability=["audio2text"],
        cache_name=cache_name,
    )
    return AudioModelRegistry(), family


def _llm(name, weights):
    from ..llm.custom import LLMModelRegistry
    from ..llm.llm_family import CustomLLMFamilyV2, PytorchLLMSpecV2

    family = CustomLLMFamilyV2(
        version=2,
        context_length=2048,
        model_name=name,
        model_family="my-family",
        model_lang=["en"],
        model_ability=["generate"],
        model_specs=[
            PytorchLLMSpecV2(
                model_format="pytorch",
                model_size_in_billions=1,
                quantization="none",
                model_uri=str(weights),
            )
        ],
    )
    return LLMModelRegistry(), family


def _embedding(name, weights):
    from ..embedding.core import TransformersEmbeddingSpecV1
    from ..embedding.custom import CustomEmbeddingModelFamilyV2, EmbeddingModelRegistry

    family = CustomEmbeddingModelFamilyV2(
        model_name=name,
        dimensions=1024,
        max_tokens=8192,
        language=["en"],
        model_specs=[
            TransformersEmbeddingSpecV1(
                model_format="pytorch", model_uri=str(weights), quantization="none"
            )
        ],
    )
    return EmbeddingModelRegistry(), family


def _rerank(name, weights):
    from ..rerank.core import TransformersRerankSpecV1
    from ..rerank.custom import CustomRerankModelFamilyV2, RerankModelRegistry

    family = CustomRerankModelFamilyV2(
        model_name=name,
        language=["en"],
        model_specs=[
            TransformersRerankSpecV1(
                model_format="pytorch", model_uri=str(weights), quantization="none"
            )
        ],
    )
    return RerankModelRegistry(), family


@pytest.mark.parametrize(
    "make, name, builtin",
    [
        # "." becomes "_" in cache directory names
        (_image, "FLUX_1-dev", "FLUX.1-dev"),
        (_audio, "whisper-base_en", "whisper-base.en"),
    ],
)
@pytest.mark.parametrize("ignores_case", [True, False])
def test_custom_model_cannot_share_a_builtin_cache_directory(
    isolated_cache_home, monkeypatch, make, name, builtin, ignores_case
):
    _volume_ignores_case(monkeypatch, ignores_case)
    registry, family = make(name, isolated_cache_home)

    with pytest.raises(ValueError, match=f"{builtin}.*same cache directory"):
        registry.register(family, persist=False)
    assert family not in registry.get_custom_models()


def test_custom_audio_cannot_reuse_a_builtin_cache_name(
    isolated_cache_home, monkeypatch
):
    from ..audio import BUILTIN_AUDIO_MODELS

    _volume_ignores_case(monkeypatch, False)
    builtin = next(
        family
        for families in BUILTIN_AUDIO_MODELS.values()
        for family in families
        if family.cache_name
    )
    # e.g. a definition copied from a built-in one and given a new name
    registry, family = _audio(
        "my-audio-model", isolated_cache_home, cache_name=builtin.cache_name
    )

    with pytest.raises(ValueError, match=f"{builtin.model_name}.*cache directory"):
        registry.register(family, persist=False)
    assert family not in registry.get_custom_models()


@pytest.mark.parametrize(
    "make, name, builtin",
    [
        (_image, "flux.1-DEV", "FLUX.1-dev"),
        (_audio, "Whisper-Base.en", "whisper-base.en"),
        (_embedding, "BGE-M3", "bge-m3"),
        (_rerank, "BGE-Reranker-v2-M3", "bge-reranker-v2-m3"),
    ],
)
@pytest.mark.parametrize("ignores_case", [True, False])
def test_custom_model_named_like_a_builtin_up_to_case(
    isolated_cache_home, monkeypatch, make, name, builtin, ignores_case
):
    _volume_ignores_case(monkeypatch, ignores_case)
    registry, family = make(name, isolated_cache_home)

    if ignores_case:  # one directory on such a volume
        with pytest.raises(ValueError, match=f"{builtin}.*same cache directory"):
            registry.register(family, persist=False)
        assert family not in registry.get_custom_models()
    else:
        registry.check_cache_identity(family)


@pytest.mark.parametrize("make", [_image, _audio, _embedding, _rerank])
def test_custom_model_with_its_own_cache_directory_is_accepted(
    isolated_cache_home, monkeypatch, make
):
    _volume_ignores_case(monkeypatch, True)
    registry, family = make("my-custom-model", isolated_cache_home)

    registry.check_cache_identity(family)
    # A registered custom model is checked like a built-in one.
    registry.models = [family]
    _, twin = make("MY-CUSTOM-MODEL", isolated_cache_home)
    with pytest.raises(ValueError, match="my-custom-model.*same cache directory"):
        registry.check_cache_identity(twin)


@pytest.fixture
def launch_custom(isolated_cache_home, tmp_path, monkeypatch):
    """Registers a model for one launch, and reads the README of what it loads."""
    import huggingface_hub

    from ..embedding.cache_manager import EmbeddingCacheManager
    from ..embedding.embed_family import match_embedding
    from ..llm.cache_manager import LLMCacheManager
    from ..llm.llm_family import match_llm
    from ..rerank.cache_manager import RerankCacheManager
    from ..rerank.rerank_family import match_rerank

    downloads = []

    def snapshot_download(repo_id, revision=None, local_dir=None, **kwargs):
        downloads.append(repo_id)
        snapshot = Path(local_dir or tmp_path / "hub" / repo_id)
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "README.md").write_text(repo_id)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    (isolated_cache_home / "README.md").write_text("local files")
    launches = {
        _embedding: (match_embedding, EmbeddingCacheManager),
        _rerank: (match_rerank, RerankCacheManager),
        _llm: (match_llm, LLMCacheManager),
    }

    def launch(make, source):
        match, cache_manager = launches[make]
        registry, family = make("registry-model", isolated_cache_home)
        if source:
            changes = {"model_uri": None, **source}
            family.model_specs[0] = family.model_specs[0].copy(update=changes)
        registry.register(family, persist=False)
        try:
            # what a launch asks the cache manager for
            model_path = cache_manager(match("registry-model")).cache()
            return Path(model_path, "README.md").read_text()
        finally:
            registry.unregister("registry-model")

    return launch, downloads


@pytest.mark.parametrize("make", [_embedding, _rerank])
@pytest.mark.parametrize(
    "new_source",
    [{"model_id": "org/new"}, {"model_id": "org/old", "model_revision": "v2"}, {}],
    ids=["other-repository", "other-revision", "local-files"],
)
def test_reregistered_custom_model_does_not_serve_the_files_of_its_old_source(
    tmp_path, launch_custom, make, new_source
):
    launch, downloads = launch_custom
    old_source = {"model_id": "org/old"}
    assert launch(make, old_source) == "org/old"
    with pytest.raises(ValueError, match="registry-model.*org/old"):
        launch(make, new_source)
    # nothing was fetched into the old directory, and its own source still uses it,
    # without the download locks that a read-only directory has no place for
    locks = tmp_path / "cache" / "v2" / ".download-locks"
    shutil.rmtree(locks)
    assert launch(make, old_source) == "org/old"
    assert downloads == ["org/old"]
    assert not locks.exists()


@pytest.mark.parametrize("make", [_embedding, _rerank, _llm])
def test_reregistered_custom_model_does_not_take_local_files_for_a_download(
    isolated_cache_home, tmp_path, launch_custom, make
):
    launch, downloads = launch_custom
    assert launch(make, {}) == "local files"
    # unregistering a model can leave the link to its model_uri behind
    (link,) = (tmp_path / "cache" / "v2").glob("registry-model-*")
    with pytest.raises(
        ValueError, match="registry-model.*org/new.*link to local files"
    ):
        launch(make, {"model_id": "org/new"})

    assert downloads == []
    assert link.is_symlink() and link.samefile(isolated_cache_home)
    assert os.listdir(isolated_cache_home) == ["README.md"]
    assert launch(make, {}) == "local files"


def test_custom_llm_cannot_take_a_builtin_name_added_by_a_catalog_update(
    isolated_cache_home, monkeypatch
):
    from ..llm import BUILTIN_LLM_FAMILIES

    _volume_ignores_case(monkeypatch, False)
    registry, family = _llm("catalog-added-model", isolated_cache_home)
    # A catalog update publishes a new built-in after the registry was created.
    template = next(
        f for f in BUILTIN_LLM_FAMILIES if f.model_name == "qwen2.5-instruct"
    )
    builtin = template.copy(deep=True)
    builtin.model_name = "catalog-added-model"
    BUILTIN_LLM_FAMILIES.append(builtin)
    try:
        with pytest.raises(
            ValueError, match="conflicts with existing model catalog-added-model"
        ):
            registry.register(family, persist=False)
        assert family not in registry.get_custom_models()
    finally:
        BUILTIN_LLM_FAMILIES.remove(builtin)
        if family in registry.get_custom_models():
            registry.unregister("catalog-added-model", remove_file=False)


def test_custom_model_cannot_share_a_cache_directory_with_another_model_type(
    isolated_cache_home, monkeypatch
):
    _volume_ignores_case(monkeypatch, False)
    image_registry, image = _image("sample.v1", isolated_cache_home)
    audio_registry, audio = _audio("sample_v1", isolated_cache_home)

    image_registry.register(image, persist=False)
    try:
        # Image and audio models both cache under v2/, both here as "sample_v1".
        with pytest.raises(
            ValueError, match="existing image model sample.v1.*same cache directory"
        ):
            audio_registry.register(audio, persist=False)
        assert audio not in audio_registry.get_custom_models()
    finally:
        image_registry.unregister("sample.v1", remove_file=False)


def test_unregistering_a_custom_image_preserves_cache_links(
    isolated_cache_home, monkeypatch, tmp_path
):
    from ..image.cache_manager import ImageCacheManager

    _volume_ignores_case(monkeypatch, False)
    registry, first = _image("sample.v1", isolated_cache_home)
    _, second = _image("sample_v1", isolated_cache_home)
    second.model_format = "pytorch"

    registry.register(first, persist=True)
    registry.register(second, persist=True)
    try:
        links = [
            ImageCacheManager(family).get_cache_dir() for family in (first, second)
        ]
        assert [os.path.basename(link) for link in links] == [
            "sample_v1",
            "sample_v1-pytorch",
        ]
        for link in links:
            try:
                os.symlink(isolated_cache_home, link, target_is_directory=True)
            except OSError as e:  # e.g. Windows without symlink privilege
                pytest.skip(f"cannot create symlinks: {e}")

        definitions = tmp_path / "model" / "v2" / "image"
        selected_definition = definitions / "sample_v1.json"
        assert selected_definition.is_file()
        registry.unregister("sample_v1")

        assert not selected_definition.exists()
        assert (definitions / "sample.v1.json").is_file()
        assert os.path.islink(links[0])
        assert os.path.islink(links[1])
    finally:
        registry.unregister("sample.v1", raise_error=False)
        registry.unregister("sample_v1", raise_error=False)


@pytest.mark.parametrize(
    "model_type, name",
    [
        ("video", "CogVideoX-5b"),
        ("world", "Astra"),
        ("3d", "Pixal3D--huggingface"),
    ],
)
def test_custom_audio_respects_other_builtin_caches(
    isolated_cache_home, model_type, name
):
    registry, family = _audio(name, isolated_cache_home)
    with pytest.raises(ValueError, match=f"existing {model_type} model .*cache"):
        registry.register(family, persist=False)


def test_custom_audio_respects_builtin_decision_cache(isolated_cache_home):
    from ..decision.core import BUILTIN_DECISION_MODELS

    builtin = BUILTIN_DECISION_MODELS["clef-flash"][0]
    registry, family = _audio(
        "registry-audio",
        isolated_cache_home,
        cache_name=builtin.model_specs[0].cache_name,
    )
    with pytest.raises(ValueError, match="existing decision model clef-flash.*cache"):
        registry.register(family, persist=False)


@pytest.mark.parametrize(
    "quantizations, selected",
    [(None, None), (["bf16", "4bit"], "4bit")],
    ids=["unquantized", "declared-quantization"],
)
@pytest.mark.parametrize("llm_first", [True, False])
def test_custom_audio_respects_llm_drafter_cache(
    isolated_cache_home, quantizations, selected, llm_first
):
    from ..llm.cache_manager import LLMCacheManager

    llm_registry, llm = _llm("registry-drafter", isolated_cache_home)
    llm.model_specs[0].draft_model_id = "example/drafter"
    llm.model_specs[0].draft_quantizations = quantizations
    draft_cache = LLMCacheManager(
        llm, use_draft_model=True, draft_quantization=selected
    ).get_cache_dir()
    audio_registry, audio = _audio(
        "registry-drafter-audio",
        isolated_cache_home,
        cache_name=os.path.basename(draft_cache),
    )

    first, second = (llm_registry, llm), (audio_registry, audio)
    if not llm_first:
        first, second = second, first
    first_registry, first_model = first
    second_registry, second_model = second
    first_registry.register(first_model, persist=False)
    try:
        with pytest.raises(ValueError, match="same cache directory"):
            second_registry.register(second_model, persist=False)
    finally:
        llm_registry.unregister(llm.model_name, raise_error=False, remove_file=False)
        audio_registry.unregister(
            audio.model_name, raise_error=False, remove_file=False
        )


def test_unicode_probe_matches_the_cache_volume(tmp_path):
    from ..custom import _volume_aliases_unicode

    composed = tmp_path / "caf\u00e9"
    composed.mkdir()
    alternate = tmp_path / unicodedata.normalize("NFD", composed.name)
    expected = alternate.exists() and composed.samefile(alternate)
    before = set(tmp_path.iterdir())
    assert _volume_aliases_unicode(str(tmp_path / "model")) is expected
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("aliases_unicode", [True, False])
def test_custom_registry_respects_unicode_aliases(
    isolated_cache_home, monkeypatch, aliases_unicode
):
    from .. import custom

    _volume_ignores_case(monkeypatch, False)
    monkeypatch.setattr(
        custom, "_volume_aliases_unicode", lambda _path: aliases_unicode, raising=False
    )
    composed = "registry-caf\u00e9"
    decomposed = unicodedata.normalize("NFD", composed)
    image_registry, image = _image(composed, isolated_cache_home)
    audio_registry, audio = _audio(decomposed, isolated_cache_home)
    image_registry.register(image, persist=False)
    try:
        if aliases_unicode:
            with pytest.raises(ValueError, match="existing image model .*cache"):
                audio_registry.register(audio, persist=False)
        else:
            audio_registry.register(audio, persist=False)
    finally:
        image_registry.unregister(image.model_name, remove_file=False)
        audio_registry.unregister(
            audio.model_name, raise_error=False, remove_file=False
        )


def test_custom_audio_respects_native_image_cache(isolated_cache_home):
    from ..image.cache_manager import ImageCacheManager
    from ..image.core import BUILTIN_IMAGE_MODELS, _image_cache_variants
    from ..image.minimax_h3 import MINIMAX_H3_IMAGE_NAME

    image = BUILTIN_IMAGE_MODELS[MINIMAX_H3_IMAGE_NAME][0]
    native = next(
        variant for engine, variant in _image_cache_variants(image) if engine == "vLLM"
    )
    registry, family = _audio(
        "registry-audio",
        isolated_cache_home,
        cache_name=os.path.basename(ImageCacheManager.get_cache_dir_for_family(native)),
    )
    with pytest.raises(
        ValueError, match="existing image model MiniMax-H3-Image.*cache"
    ):
        registry.register(family, persist=False)


@pytest.mark.parametrize(
    "owner", ["stable-diffusion-v1.5", "stable-diffusion-xl-base-1.0"]
)
def test_custom_audio_cannot_reuse_a_builtin_canny_cache(isolated_cache_home, owner):
    from ..image.cache_manager import ImageCacheManager
    from ..image.core import BUILTIN_IMAGE_MODELS

    family = BUILTIN_IMAGE_MODELS[owner][0]
    canny = next(cn for cn in family.controlnet if cn.model_name == "canny")
    directory = os.path.basename(ImageCacheManager.get_cache_dir_for_family(canny))
    registry, audio = _audio("canny", isolated_cache_home)
    registry.check_cache_identity(audio)
    audio.cache_name = directory
    try:
        with pytest.raises(ValueError, match=f"{owner}.*same cache directory"):
            registry.register(audio, persist=False)
    finally:
        registry.unregister(audio.model_name, raise_error=False, remove_file=False)


def test_custom_controlnet_cache_sharing(isolated_cache_home, monkeypatch):
    registry, first = _image("first-image", isolated_cache_home)
    monkeypatch.setattr(registry, "models", [])
    _, shared = _image(first.model_name, isolated_cache_home)
    shared.model_family = "controlnet"
    first.controlnet = [shared]
    second = first.copy(update={"model_name": "second-image"})
    registry.register(first, persist=False)
    registry.register(second, persist=False)

    reserved = shared.copy(update={"cache_name": "whisper-base_en"})
    third = first.copy(update={"model_name": "third-image", "controlnet": [reserved]})
    with pytest.raises(ValueError, match=r"audio model whisper-base\.en.*same cache"):
        registry.register(third, persist=False)
    assert registry.get_custom_models() == [first, second]


@pytest.mark.parametrize(
    "kind,changes",
    [
        ("controlnet", {"model_revision": None}),
        ("controlnet", {"model_hub": "modelscope"}),
        ("controlnet", {"model_uri": "file:///other-checkpoint"}),
        ("controlnet", {"cache_config": {"allow_patterns": ["*.json"]}}),
        ("sensenova_u1", {"model_file_name_template": "alternate.safetensors"}),
    ],
    ids=["unpinned", "hub", "local-files", "download-filters", "family-specific-files"],
)
def test_custom_controlnet_must_match_builtin_checkpoint(kind, changes):
    from ..image.core import ImageModelFamilyV2
    from ..image.custom import CustomImageModelFamilyV2, _same_controlnet_checkpoint

    builtin = ImageModelFamilyV2(
        model_name="depth",
        model_family=kind,
        model_id="test/depth",
        model_revision="v1",
    )
    custom = CustomImageModelFamilyV2.parse_obj({**builtin.dict(), **changes})
    assert not _same_controlnet_checkpoint(custom, builtin)


@pytest.mark.parametrize("make_model", [_image, _llm], ids=["image", "llm"])
def test_cross_type_cache_check_and_registration_share_a_lock(
    isolated_cache_home, make_model
):
    other_registry, other = make_model("registry.race", isolated_cache_home)
    (cache_path,) = other_registry.get_cache_dirs(other)
    audio_registry, audio = _audio(
        "registry-race-audio",
        isolated_cache_home,
        cache_name=os.path.basename(cache_path),
    )
    assert other_registry.lock is audio_registry.lock
    barrier = Barrier(2, timeout=10)

    def register(registry, family):
        barrier.wait()
        try:
            registry.register(family, persist=False)
        except ValueError as exc:
            assert "same cache directory" in str(exc)
            return False
        return True

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(register, other_registry, other)
            second = pool.submit(register, audio_registry, audio)
            assert first.result(timeout=15) != second.result(timeout=15)
    finally:
        other_registry.unregister(
            other.model_name, raise_error=False, remove_file=False
        )
        audio_registry.unregister(
            audio.model_name, raise_error=False, remove_file=False
        )


def test_unregistering_flexible_preserves_another_models_cache(isolated_cache_home):
    from ..flexible.core import FlexibleModelSpec
    from ..flexible.custom import FlexibleModelRegistry

    registry = FlexibleModelRegistry()
    family = FlexibleModelSpec(
        model_name="registry-local-model",
        model_uri=str(isolated_cache_home),
        launcher="test.launcher",
    )
    cache_path = CacheManager(family).get_cache_dir()
    try:
        os.symlink(isolated_cache_home, cache_path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    registry.register(family, persist=True)
    registry.unregister(family.model_name)
    assert os.path.islink(cache_path)


@pytest.mark.parametrize("name", ["FLUX_1-dev", "depth"])
def test_restore_custom_models_after_loading_all_builtin_catalogs(
    isolated_cache_home, tmp_path, name
):
    _, conflict = _audio(name, isolated_cache_home)
    _, independent = _audio("registry-startup-audio", isolated_cache_home)
    directory = tmp_path / "model" / "v2" / "audio"
    directory.mkdir(parents=True)
    for model in (conflict, independent):
        (directory / f"{model.model_name}.json").write_text(model.json())

    env = dict(os.environ, XINFERENCE_HOME=str(tmp_path))
    env.pop("XINFERENCE_MODEL_UID", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from xinference.model.audio import get_user_defined_audios;"
            "from xinference.model.audio.core import get_audio_model_descriptions;"
            "assert [m.model_name for m in get_user_defined_audios()] "
            "== ['registry-startup-audio'];"
            "assert 'registry-startup-audio' in get_audio_model_descriptions()",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "same cache directory" in result.stderr
    assert (directory / f"{conflict.model_name}.json").is_file()


@pytest.mark.parametrize(
    "model_uri",
    ["/path/that/does/not/exist", "relative/controlnet"],
    ids=["missing", "relative"],
)
def test_custom_image_rejects_invalid_controlnet_uri(
    isolated_cache_home, monkeypatch, model_uri
):
    registry, family = _image("image-with-bad-controlnet", isolated_cache_home)
    monkeypatch.setattr(registry, "models", [])
    _, controlnet = _image("bad-controlnet", isolated_cache_home)
    controlnet.model_family = "controlnet"
    controlnet.model_uri = model_uri
    family.controlnet = [controlnet]

    with pytest.raises(ValueError, match="(?i)model URI"):
        registry.register(family, persist=False)
    assert registry.get_custom_models() == []


@pytest.mark.parametrize("make", [_llm, _embedding, _rerank, _image, _audio])
def test_unregistered_model_is_not_migrated_again(isolated_cache_home, tmp_path, make):
    from ..custom import migrate_from_v1_to_v2

    registry, family = make("registry-old-model", isolated_cache_home)
    v1_file = tmp_path / "model" / registry.model_type / "registry-old-model.json"
    v1_file.parent.mkdir(parents=True)
    v1_file.write_text(family.json())
    v2_file = tmp_path / "model" / "v2" / registry.model_type / v1_file.name
    migrate_from_v1_to_v2(registry.model_type, type(family))
    assert v2_file.is_file()

    registry.register(family, persist=False)
    registry.unregister("registry-old-model")
    # The next start of Xinference.
    migrate_from_v1_to_v2(registry.model_type, type(family))

    assert not v2_file.exists()


def test_migrate_v1_llm_keeps_every_quantization(isolated_cache_home, tmp_path):
    from ..custom import migrate_from_v1_to_v2
    from ..llm.llm_family import CustomLLMFamilyV2

    v1 = {
        "version": 1,
        "context_length": 2048,
        "model_name": "registry-v1-llm",
        "model_family": "my-family",
        "model_lang": ["en"],
        "model_ability": ["generate"],
        "model_specs": [
            {
                "model_format": "ggufv2",
                "model_size_in_billions": 1,
                "quantizations": ["q4_0", "q8_0"],
                "model_id": "test/registry-v1-llm",
                "model_file_name_template": "model-{quantization}.gguf",
            },
            {
                "model_format": "pytorch",
                "model_size_in_billions": 1,
                "quantizations": ["none"],
                "model_id": "test/registry-v1-llm",
            },
        ],
    }
    directory = tmp_path / "model" / "llm"
    directory.mkdir(parents=True)
    (directory / "registry-v1-llm.json").write_text(json.dumps(v1))

    migrate_from_v1_to_v2("llm", CustomLLMFamilyV2)

    migrated = CustomLLMFamilyV2.parse_file(
        tmp_path / "model" / "v2" / "llm" / "registry-v1-llm.json"
    )
    assert [(s.model_format, s.quantization) for s in migrated.model_specs] == [
        ("ggufv2", "q4_0"),
        ("ggufv2", "q8_0"),
        ("pytorch", "none"),
    ]


@pytest.mark.parametrize(
    "model_type, release", [("embedding", "1.7"), ("rerank", "1.7"), ("rerank", "1.8")]
)
def test_load_custom_model_saved_without_specs(
    isolated_cache_home, tmp_path, monkeypatch, model_type, release
):
    package = importlib.import_module(f"xinference.model.{model_type}")
    registry = RegistryManager.get_registry(model_type)
    model_dir = tmp_path / "model"
    monkeypatch.setattr(package, "XINFERENCE_MODEL_DIR", str(model_dir), raising=False)
    monkeypatch.setattr(package, f"{model_type.upper()}_MODEL_DESCRIPTIONS", {})
    source = {
        "model_hub": "modelscope",
        "model_id": "test/without-specs",
        "model_revision": "main",
        "model_uri": str(isolated_cache_home),
    }
    saved = {
        **source,
        "model_name": "registry-without-specs",
        "language": ["en"],
        "max_tokens": 512,
        "virtualenv": None,
    }
    if model_type == "embedding":
        saved["dimensions"] = 768
    if release == "1.8":
        saved["version"] = 2
        model_dir /= "v2"
    (model_dir / model_type).mkdir(parents=True)
    path = model_dir / model_type / "registry-without-specs.json"
    path.write_text(json.dumps(saved))

    package.register_custom_model()

    family = registry.find_model("registry-without-specs")
    assert family is not None
    registry.unregister("registry-without-specs", remove_file=False)
    (spec,) = family.model_specs
    assert spec.dict() == {**source, "model_format": "pytorch", "quantization": "none"}
    assert source.keys().isdisjoint(family.dict())
