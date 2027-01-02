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

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from ....core.exceptions import InvalidModelRequestError
from ...cache_manager import CacheManager
from .. import BUILTIN_VIDEO_MODELS
from ..diffusers import DiffusersVideoModel

logger = logging.getLogger(__name__)


@pytest.mark.parametrize(
    ("ability", "image_args"),
    [
        ("text_to_video", ()),
        ("image_to_video", ("image",)),
        ("firstlastframe_to_video", ("first_frame", "last_frame")),
    ],
)
def test_base_diffusers_video_rejects_lightning_and_strips_false(ability, image_args):
    model = DiffusersVideoModel(
        "wan",
        "/tmp/wan",
        SimpleNamespace(
            model_family="Wan",
            model_ability=[],
            default_generate_config={"width": 32, "height": 32},
        ),
    )
    model._model = MagicMock(return_value="result")
    model._output_to_video = MagicMock(return_value="video")
    generate = getattr(model, ability)
    options = {name: Image.new("RGB", (32, 32)) for name in image_args}

    with pytest.raises(InvalidModelRequestError, match="Launch the model"):
        generate(prompt="test", use_lightning=True, **options)
    model._model.assert_not_called()
    assert generate(prompt="test", use_lightning=False, **options) == "video"
    assert "use_lightning" not in model._model.call_args.kwargs


@pytest.mark.parametrize(
    ("ability", "image_args"),
    [
        ("text_to_video", ()),
        ("image_to_video", ("image",)),
        ("firstlastframe_to_video", ("first_frame", "last_frame")),
    ],
)
@pytest.mark.parametrize("n", [0, -1, None, True, 1.5, "2"])
def test_base_diffusers_video_rejects_invalid_n(ability, image_args, n):
    model = DiffusersVideoModel(
        "wan",
        "/tmp/wan",
        SimpleNamespace(
            model_family="Wan",
            model_ability=[],
            default_generate_config={"width": 32, "height": 32},
        ),
    )
    model._model = MagicMock(return_value="result")
    model._output_to_video = MagicMock(return_value="video")
    generate = getattr(model, ability)
    options = {name: Image.new("RGB", (32, 32)) for name in image_args}

    with pytest.raises(InvalidModelRequestError, match="n must be at least 1"):
        generate(prompt="test", n=n, **options)
    model._model.assert_not_called()


@pytest.mark.parametrize(
    ("ability", "image_args"),
    [
        ("text_to_video", ()),
        ("image_to_video", ("image",)),
        ("firstlastframe_to_video", ("first_frame", "last_frame")),
    ],
)
@pytest.mark.parametrize(
    "fps",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
        "8",
        # Too large for a float, so math.isfinite raises OverflowError.
        pytest.param(10**400, id="huge-int"),
        pytest.param(-(10**400), id="huge-negative-int"),
    ],
)
def test_base_diffusers_video_rejects_invalid_fps(ability, image_args, fps):
    model = DiffusersVideoModel(
        "wan",
        "/tmp/wan",
        SimpleNamespace(
            model_family="Wan",
            model_ability=[],
            default_generate_config={"width": 32, "height": 32},
        ),
    )
    model._model = MagicMock(return_value="result")
    model._output_to_video = MagicMock(return_value="video")
    generate = getattr(model, ability)
    options = {name: Image.new("RGB", (32, 32)) for name in image_args}

    # fps is only used to write the video, so it has to be checked before the
    # model spends a whole generation on a request that cannot be exported.
    with pytest.raises(InvalidModelRequestError, match="fps must be a positive"):
        generate(prompt="test", fps=fps, **options)
    model._model.assert_not_called()


@pytest.mark.parametrize("fps", [8, 12.5])
def test_base_diffusers_video_passes_a_valid_fps_to_the_writer(fps):
    model = DiffusersVideoModel(
        "wan",
        "/tmp/wan",
        SimpleNamespace(
            model_family="Wan",
            model_ability=[],
            default_generate_config={"width": 32, "height": 32},
        ),
    )
    model._model = MagicMock(return_value="result")
    model._output_to_video = MagicMock(return_value="video")

    assert model.text_to_video(prompt="test", fps=fps) == "video"
    assert model._output_to_video.call_args.args[1] == fps


@pytest.mark.parametrize(
    ("ability", "image_args"),
    [
        ("text_to_video", ()),
        ("image_to_video", ("image",)),
        ("firstlastframe_to_video", ("first_frame", "last_frame")),
    ],
)
def test_base_diffusers_video_invalid_default_fps_is_a_server_error(
    ability, image_args
):
    model = DiffusersVideoModel(
        "wan",
        "/tmp/wan",
        SimpleNamespace(
            model_family="Wan",
            model_ability=[],
            default_generate_config={"width": 32, "height": 32, "fps": -1},
        ),
    )
    model._model = MagicMock(return_value="result")
    model._output_to_video = MagicMock(return_value="video")
    generate = getattr(model, ability)
    options = {name: Image.new("RGB", (32, 32)) for name in image_args}

    # The client did not send fps, so a bad model default must not be
    # reported as a 400, but it still has to fail before generation.
    with pytest.raises(ValueError, match="fps must be a positive") as exc_info:
        generate(prompt="test", **options)
    assert not isinstance(exc_info.value, InvalidModelRequestError)
    model._model.assert_not_called()

    # A valid fps in the request overrides the bad default.
    assert generate(prompt="test", fps=8, **options) == "video"
    assert model._output_to_video.call_args.args[1] == 8


@pytest.mark.parametrize(
    ("model_name", "fps"),
    [
        ("CogVideoX-2b", 8),
        ("CogVideoX-5b", 8),
        ("HunyuanVideo", 24),
        ("Wan2.1-1.3B", 16),
        ("Wan2.1-14B", 16),
        ("Wan2.1-i2v-14B-480p", 16),
        ("Wan2.1-i2v-14B-720p", 16),
        ("Wan2.1-flf2v-14B-720p", 16),
        ("Wan2.2-A14B", 16),
        ("Wan2.2-i2v-A14B", 16),
        ("Wan2.2-ti2v-5B", 24),
    ],
)
def test_builtin_diffusers_video_plays_at_the_native_speed(model_name, fps):
    methods = {
        "text2video": ("text_to_video", ()),
        "image2video": ("image_to_video", ("image",)),
        "firstlastframe2video": (
            "firstlastframe_to_video",
            ("first_frame", "last_frame"),
        ),
    }
    specs = [s for s in BUILTIN_VIDEO_MODELS[model_name] if s.engine == "diffusers"]
    assert specs
    for spec in specs:
        model = DiffusersVideoModel("video", "/tmp/video", spec)
        model._model = MagicMock(return_value="result")
        model._process_progressor = MagicMock()
        model._output_to_video = MagicMock(return_value="video")
        for ability in spec.model_ability:
            method, image_args = methods[ability]
            options = {name: Image.new("RGB", (32, 32)) for name in image_args}
            getattr(model, method)(prompt="test", width=32, height=32, **options)
            assert model._output_to_video.call_args.args[1] == fps


def test_process_seed_builds_generator_or_ignores_it(monkeypatch):
    import torch

    from .. import diffusers as diffusers_module

    model = DiffusersVideoModel(
        "mock",
        "/tmp/mock",
        SimpleNamespace(model_ability=[], default_generate_config={}),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(diffusers_module, "get_available_device", lambda: "cpu")

    class AcceptsGenerator:
        def __call__(self, prompt, generator=None):
            return prompt, generator

    model._model = AcceptsGenerator()
    kwargs = {"seed": 42}
    model._process_seed(kwargs)
    assert "seed" not in kwargs
    assert isinstance(kwargs["generator"], torch.Generator)
    assert kwargs["generator"].initial_seed() == 42

    class RejectsGenerator:
        def __call__(self, prompt):
            return prompt

    model._model = RejectsGenerator()
    kwargs = {"seed": 42}
    model._process_seed(kwargs)
    assert kwargs == {}


@pytest.mark.parametrize(
    "last_size, bars",
    [
        ((200, 100), [(0, 0, 20, 100), (180, 0, 200, 100)]),
        ((100, 200), [(0, 0, 100, 20), (0, 180, 100, 200)]),
    ],
)
def test_center_crop_resize_matches_first_frame(last_size, bars):
    from PIL import Image

    last_frame = Image.new("RGB", last_size, (0, 0, 255))
    for bar in bars:
        last_frame.paste((255, 0, 0), bar)

    resized = DiffusersVideoModel._center_crop_resize(last_frame, height=48, width=64)

    assert resized.size == (64, 48)
    assert resized.getpixel((0, 0)) == (0, 0, 255)
    assert resized.getpixel((63, 47)) == (0, 0, 255)


class _FakeWanImageToVideoPipeline:
    vae_scale_factor_spatial = 8
    transformer = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2)))

    def __call__(
        self,
        image,
        prompt,
        last_image=None,
        height=480,
        width=832,
        num_videos_per_prompt=1,
        generator=None,
        **kwargs,
    ):
        return {
            "image": image,
            "last_image": last_image,
            "height": height,
            "width": width,
        }


def _wan_i2v_model(monkeypatch, default_generate_config):
    model = DiffusersVideoModel(
        "mock",
        "/tmp/mock",
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["image2video"],
            default_generate_config=default_generate_config,
        ),
    )
    model._model = _FakeWanImageToVideoPipeline()
    monkeypatch.setattr(
        DiffusersVideoModel,
        "_output_to_video",
        lambda self, output, fps, response_format: output,
    )
    return model


@pytest.mark.parametrize(
    "default_generate_config, kwargs, expected_size",
    [
        # Wan2.2-i2v-A14B (diffusers) has no max_area in its spec
        ({}, {}, (832, 480)),
        ({}, {"width": 416, "height": 240}, (416, 240)),
        ({"max_area": [480, 832]}, {}, (832, 480)),
        ({"max_area": [480, 832]}, {"max_area": "240*416"}, (416, 240)),
        ({}, {"max_area": 240 * 416}, (416, 240)),
    ],
)
def test_image_to_video_resolves_max_area(
    monkeypatch, default_generate_config, kwargs, expected_size
):
    from PIL import Image

    model = _wan_i2v_model(monkeypatch, default_generate_config)
    output = model.image_to_video(Image.new("RGB", (1664, 960)), "a cat", **kwargs)

    assert output["image"].size == expected_size
    assert (output["width"], output["height"]) == expected_size


def test_firstlastframe_to_video_without_max_area(monkeypatch):
    from PIL import Image

    model = _wan_i2v_model(monkeypatch, {})
    output = model.firstlastframe_to_video(
        Image.new("RGB", (1664, 960)), Image.new("RGB", (960, 1664)), "a cat"
    )

    assert output["image"].size == (832, 480)
    assert output["last_image"].size == (832, 480)


@pytest.mark.parametrize(
    "kwargs, detail",
    [
        ({"n": 2, "video": b"mp4"}, "one video per request"),
        ({}, "`video` is required"),
        ({"video": b"mp4", "fps": 0}, "fps must be a positive"),
        ({"video": b"mp4", "fps": 10**400}, "fps must be a positive"),
    ],
)
def test_wan_animate_request_errors_are_client_errors(kwargs, detail):
    model = DiffusersVideoModel(
        "mock",
        "/tmp/mock",
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="WanAnimate2",
            model_ability=["image2video"],
            default_generate_config={},
        ),
    )
    model._model = MagicMock()
    # /v1/video/generations/image answers 400 only for InvalidModelRequestError;
    # a plain ValueError becomes a 500.
    with pytest.raises(InvalidModelRequestError, match=detail):
        model.image_to_video(Image.new("RGB", (64, 64)), "a dancer", **kwargs)
    model._model.assert_not_called()


def test_wan_ti2v_routes_image_and_text_requests(monkeypatch, tmp_path):
    import diffusers

    from .. import diffusers as diffusers_module

    text_pipe = MagicMock(vae_scale_factor_spatial=16)
    text_pipe.transformer.config.patch_size = (1, 2, 2)
    text_pipe.config.expand_timesteps = True
    image_pipe = MagicMock()
    load_text = MagicMock(return_value=text_pipe)
    from_pipe = MagicMock(return_value=image_pipe)
    monkeypatch.setattr(diffusers.WanPipeline, "from_pretrained", load_text)
    monkeypatch.setattr(diffusers.WanImageToVideoPipeline, "from_pipe", from_pipe)
    monkeypatch.setattr(diffusers_module, "gpu_count", lambda: 0)
    monkeypatch.setattr(
        diffusers_module, "move_model_to_available_device", lambda pipeline: pipeline
    )
    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["text2video", "image2video"],
            default_model_config={},
            default_generate_config={},
        ),
    )
    monkeypatch.setattr(model, "_output_to_video", lambda output, *args: output)
    model.load()

    image = Image.new("RGB", (64, 64), "red")
    result = model.image_to_video(image, "a sunset", max_area=64 * 64)
    assert result is image_pipe.return_value
    assert image_pipe.call_args.kwargs["image"].getpixel((0, 0)) == (255, 0, 0)
    assert image_pipe.call_args.kwargs["prompt"] == "a sunset"
    assert model.text_to_video("a sunrise") is text_pipe.return_value
    text_pipe.assert_called_once()
    assert "image" not in text_pipe.call_args.kwargs
    load_text.assert_called_once()
    from_pipe.assert_called_once_with(text_pipe, torch_dtype=None)


@pytest.mark.parametrize("gpus", [1, 2])
@pytest.mark.parametrize("device_map", [None, "balanced"])
def test_load_moves_the_pipeline_off_the_cpu(monkeypatch, tmp_path, gpus, device_map):
    import diffusers

    from .. import diffusers as diffusers_module

    pipeline = MagicMock()
    load = MagicMock(return_value=pipeline)
    move = MagicMock(return_value=pipeline)
    monkeypatch.setattr(diffusers.WanPipeline, "from_pretrained", load)
    monkeypatch.setattr(diffusers_module, "gpu_count", lambda: gpus)
    monkeypatch.setattr(diffusers_module, "move_model_to_available_device", move)
    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["text2video"],
            default_model_config={},
        ),
        **({"device_map": device_map} if device_map else {}),
    )
    model.load()

    # from_pretrained places the components only when it gets a device map.
    assert load.call_args.kwargs.get("device_map") == device_map
    assert move.call_count == (0 if device_map else 1)


def test_wan_dual_ability_without_expand_timesteps_skips_i2v_pipeline(
    monkeypatch, tmp_path
):
    import diffusers

    from .. import diffusers as diffusers_module

    text_pipe = MagicMock(vae_scale_factor_spatial=16)
    text_pipe.transformer.config.patch_size = (1, 2, 2)
    text_pipe.config.expand_timesteps = False
    from_pipe = MagicMock()
    monkeypatch.setattr(
        diffusers.WanPipeline, "from_pretrained", MagicMock(return_value=text_pipe)
    )
    monkeypatch.setattr(diffusers.WanImageToVideoPipeline, "from_pipe", from_pipe)
    monkeypatch.setattr(diffusers_module, "gpu_count", lambda: 0)
    monkeypatch.setattr(
        diffusers_module, "move_model_to_available_device", lambda pipeline: pipeline
    )
    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["text2video", "image2video"],
            default_model_config={},
            default_generate_config={},
        ),
    )
    model.load()

    assert model._image_to_video_pipeline is None
    from_pipe.assert_not_called()


def test_wan_ti2v_image_request_releases_model_offload_hooks(monkeypatch, tmp_path):
    import diffusers

    from .. import diffusers as diffusers_module

    text_pipe = MagicMock(vae_scale_factor_spatial=16)
    text_pipe.transformer.config.patch_size = (1, 2, 2)
    text_pipe.config.expand_timesteps = True
    image_pipe = MagicMock()
    monkeypatch.setattr(
        diffusers.WanPipeline, "from_pretrained", MagicMock(return_value=text_pipe)
    )
    monkeypatch.setattr(
        diffusers.WanImageToVideoPipeline,
        "from_pipe",
        MagicMock(return_value=image_pipe),
    )
    monkeypatch.setattr(diffusers_module, "gpu_count", lambda: 0)
    monkeypatch.setattr(
        diffusers_module, "move_model_to_available_device", lambda pipeline: pipeline
    )
    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["text2video", "image2video"],
            default_model_config={},
            default_generate_config={},
        ),
        cpu_offload=True,
        # Model-level offload is the only mode where the derived pipeline has to
        # release hooks itself; sequential offload installs none.
        sequential_cpu_offload=False,
    )
    monkeypatch.setattr(model, "_output_to_video", lambda output, *args: output)
    model.load()
    text_pipe.maybe_free_model_hooks.reset_mock()

    image = Image.new("RGB", (64, 64), "red")
    model.image_to_video(image, "a sunset", max_area=64 * 64)

    # from_pipe copies neither _all_hooks nor _offload_device, so the derived
    # pipeline cannot offload the last-used component on its own.
    text_pipe.maybe_free_model_hooks.assert_called_once_with()


@pytest.mark.parametrize("use_stream", [None, False, True])
def test_group_offload_uses_cuda_streams_only_on_request(
    monkeypatch, tmp_path, use_stream
):
    import diffusers
    from diffusers.hooks import group_offloading

    pipeline = MagicMock()
    load = MagicMock(return_value=pipeline)
    monkeypatch.setattr(diffusers.WanPipeline, "from_pretrained", load)
    monkeypatch.setattr(group_offloading, "apply_group_offloading", MagicMock())
    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["text2video"],
            default_model_config={},
        ),
        group_offload=True,
        **({} if use_stream is None else {"use_stream": use_stream}),
    )
    model.load()

    options = pipeline.transformer.enable_group_offload.call_args.kwargs
    assert options.get("use_stream", False) is bool(use_stream)


@pytest.mark.parametrize("has_second", [False, True])
@pytest.mark.parametrize(
    "option, method",
    [
        ("group_offload", "enable_group_offload"),
        ("layerwise_cast", "enable_layerwise_casting"),
    ],
)
def test_memory_options_cover_both_transformers_of_wan22(
    monkeypatch, tmp_path, option, method, has_second
):
    import diffusers
    from diffusers.hooks import group_offloading

    transformers = [MagicMock(dtype="bfloat16"), MagicMock(dtype="bfloat16")]
    pipeline = MagicMock(transformer=transformers[0], transformer_2=None)
    if has_second:
        pipeline.transformer_2 = transformers[1]
    load = MagicMock(return_value=pipeline)
    monkeypatch.setattr(diffusers.WanPipeline, "from_pretrained", load)
    monkeypatch.setattr(group_offloading, "apply_group_offloading", MagicMock())
    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["text2video"],
            default_model_config={},
        ),
        **{option: True},
    )
    model.load()

    first, second = (getattr(part, method) for part in transformers)
    first.assert_called_once()
    assert second.call_args_list == (first.call_args_list if has_second else [])


@pytest.mark.parametrize("has_image_encoder", [True, False])
def test_load_wan_image_to_video_without_image_encoder(
    monkeypatch, tmp_path, has_image_encoder
):
    import diffusers
    import transformers

    from .. import diffusers as diffusers_module

    (tmp_path / "vae").mkdir()
    if has_image_encoder:
        (tmp_path / "image_encoder").mkdir()

    calls = {}

    class FakeCLIPVisionModel:
        @classmethod
        def from_pretrained(cls, path, subfolder=None, **kwargs):
            assert subfolder == "image_encoder"
            calls["image_encoder"] = True
            return "clip"

    class FakeVAE:
        @classmethod
        def from_pretrained(cls, path, subfolder=None, **kwargs):
            return "vae"

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["pipeline_kwargs"] = kwargs
            return MagicMock()

    monkeypatch.setattr(transformers, "CLIPVisionModel", FakeCLIPVisionModel)
    monkeypatch.setattr(diffusers, "AutoencoderKLWan", FakeVAE)
    monkeypatch.setattr(diffusers, "WanImageToVideoPipeline", FakePipeline)
    monkeypatch.setattr(diffusers_module, "gpu_count", lambda: 0)
    monkeypatch.setattr(
        diffusers_module, "move_model_to_available_device", lambda pipeline: pipeline
    )

    model = DiffusersVideoModel(
        "mock",
        str(tmp_path),
        SimpleNamespace(  # type: ignore[arg-type]
            model_family="Wan",
            model_ability=["image2video"],
            default_model_config={},
            default_generate_config={},
        ),
    )
    model.load()

    assert calls.get("image_encoder", False) == has_image_encoder
    assert calls["pipeline_kwargs"]["vae"] == "vae"
    if has_image_encoder:
        assert calls["pipeline_kwargs"]["image_encoder"] == "clip"
    else:
        assert "image_encoder" not in calls["pipeline_kwargs"]


@pytest.mark.skip(reason="Video model requires too many GRAM.")
def test_model():
    test_model_spec = next(iter(BUILTIN_VIDEO_MODELS.values()))
    model_path = CacheManager(test_model_spec).cache()
    model = DiffusersVideoModel("mock", model_path, test_model_spec)
    # input is a string
    input_text = "an apple"
    model.load()
    r = model.text_to_image(input_text)
    assert r


@pytest.mark.skip(reason="Video model requires too many GRAM.")
def test_client(setup):
    endpoint, _ = setup
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_uid="my_video_model",
        model_name="CogVideoX-2b",
        model_type="video",
    )
    model = client.get_model(model_uid)
    assert model

    r = model.text_to_video(
        prompt="A panda, dressed in a small, red jacket and a tiny hat, "
        "sits on a wooden stool in a serene bamboo forest. "
        "The panda's fluffy paws strum a miniature acoustic guitar, "
        "producing soft, melodic tunes. Nearby, a few other pandas gather, "
        "watching curiously and some clapping in rhythm. "
        "Sunlight filters through the tall bamboo, casting a gentle glow on the scene. "
        "The panda's face is expressive, showing concentration and joy as it plays. "
        "The background includes a small, flowing stream and vibrant green foliage, "
        "enhancing the peaceful and magical atmosphere of this unique musical performance."
    )
    assert r
