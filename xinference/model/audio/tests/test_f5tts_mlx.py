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

import os
import tempfile

import pytest


@pytest.fixture
def setup_real_cluster():
    """Use a real actor pool so the model process can enter its virtualenv.

    The shared ``setup`` fixture uses xoscar's in-process ``test://`` backend,
    which accepts ``start_python`` but cannot switch interpreters for subpools.
    """
    import xoscar as xo

    from ....api.restful_api import run_in_subprocess as run_restful_api
    from ....conftest import TEST_LOGGING_CONF, api_health_check
    from ....deploy.local import health_check
    from ....deploy.local import run_in_subprocess as run_local_cluster

    os.environ["XINFERENCE_AUTH_ADVANCED"] = "false"
    supervisor_address = f"localhost:{xo.utils.get_next_port()}"
    local_cluster = run_local_cluster(supervisor_address, None, None, TEST_LOGGING_CONF)
    restful_api = None
    try:
        if not health_check(
            address=supervisor_address, max_attempts=20, sleep_interval=1
        ):
            raise RuntimeError("Supervisor is not available after multiple attempts")

        port = xo.utils.get_next_port()
        endpoint = f"http://localhost:{port}"
        restful_api = run_restful_api(
            supervisor_address,
            host="localhost",
            port=port,
            logging_conf=TEST_LOGGING_CONF,
        )
        if not api_health_check(endpoint, max_attempts=10, sleep_interval=5):
            raise RuntimeError("Endpoint is not available after multiple attempts")

        yield endpoint, supervisor_address
    finally:
        if restful_api is not None:
            restful_api.kill()
        local_cluster.kill()


def test_f5tts_mlx(setup_real_cluster):
    endpoint, _ = setup_real_cluster
    from ....client import Client

    client = Client(endpoint)

    model_uid = client.launch_model(
        model_name="F5-TTS",
        model_type="audio",
        model_engine="MLX",
        download_hub="huggingface",
        enable_virtual_env=True,
    )
    model = client.get_model(model_uid)
    input_string = (
        "chat T T S is a text to speech model designed for dialogue applications."
    )
    response = model.speech(input_string)
    assert type(response) is bytes
    assert len(response) > 0

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as f:
        f.write(response)

    # Test openai API
    import openai

    client = openai.Client(api_key="not empty", base_url=f"{endpoint}/v1")
    with client.audio.speech.with_streaming_response.create(
        model=model_uid, input=input_string, voice="echo"
    ) as response:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as f:
            response.stream_to_file(f.name)
            assert os.stat(f.name).st_size > 0


@pytest.fixture
def mlx_prompt_model(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    import numpy as np

    sf = pytest.importorskip("soundfile")

    from .. import utils as audio_utils
    from ..f5tts_mlx import F5TTSMLXModel

    ref = np.array([0.1, 0.2], dtype=np.float32)
    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5], dtype=np.float32)
    full_wave = np.concatenate([ref, samples], axis=0)

    mx = ModuleType("mlx.core")
    mx.array = lambda value: np.asarray(value, dtype=np.float32)
    mx.sqrt = np.sqrt
    mx.mean = np.mean
    mx.square = np.square
    mx.expand_dims = np.expand_dims
    mx.eval = lambda *args: None
    mlx = ModuleType("mlx")
    mlx.__path__ = []
    mlx.core = mx

    f5_gen = ModuleType("f5_tts_mlx.generate")
    f5_gen.FRAMES_PER_SEC = 1
    f5_gen.SAMPLE_RATE = 24000
    f5_gen.TARGET_RMS = 0.1
    f5_gen.convert_char_to_pinyin = lambda texts: texts
    f5_gen.split_sentences = lambda text: [text]
    f5_pkg = ModuleType("f5_tts_mlx")
    f5_pkg.__path__ = []
    f5_pkg.generate = f5_gen

    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "f5_tts_mlx", f5_pkg)
    monkeypatch.setitem(sys.modules, "f5_tts_mlx.generate", f5_gen)
    monkeypatch.setattr(sf, "read", lambda path: (model.prompt, 24000))
    monkeypatch.setattr(
        audio_utils, "ensure_sample_rate", lambda audio, old, new: audio
    )

    model = F5TTSMLXModel.__new__(F5TTSMLXModel)

    def sample(cond, **kwargs):
        np.testing.assert_allclose(cond, ref[None])
        return full_wave, None

    model._model = SimpleNamespace(sample=sample)

    return model, ref


@pytest.mark.parametrize("scale", [-1, float("nan"), float("inf")])
def test_f5tts_mlx_rejects_invalid_stereo_prompt(mlx_prompt_model, scale):
    import numpy as np

    from ....core.exceptions import InvalidAudioInputError

    model, ref = mlx_prompt_model
    model.prompt = np.stack([ref, ref * scale], axis=1)
    with pytest.raises(InvalidAudioInputError, match="RMS"):
        model._speech(
            "hello",
            voice="default",
            response_format="pcm",
            prompt_speech=b"RIFF",
            prompt_text="ref",
        )


@pytest.mark.parametrize("channels", [1, 2])
def test_f5tts_mlx_pcm_response_format_returns_raw_s16le(mlx_prompt_model, channels):
    import numpy as np

    model, ref = mlx_prompt_model
    model.prompt = ref if channels == 1 else np.stack([ref * 2, ref * 0], axis=1)
    output = model._speech(
        "hello",
        voice="default",
        response_format="pcm",
        prompt_speech=b"RIFF",
        prompt_text="ref",
    )

    assert np.frombuffer(output, dtype="<i2").tolist() == [
        0,
        16384,
        -16384,
        32767,
        -32768,
        32767,
        -32768,
    ]
