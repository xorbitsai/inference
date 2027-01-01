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
import json
import os
import tempfile
from contextlib import nullcontext

import pytest
from click import ClickException
from click.testing import CliRunner

from ...client import Client
from ...deploy import cmdline as cmdline_module
from ..cmdline import (
    list_cached_models,
    list_model_registrations,
    model_chat,
    model_generate,
    model_launch,
    model_list,
    model_terminate,
    query_engine_by_model_name,
    register_model,
    remove_cache,
    unregister_model,
    worker,
)


@pytest.mark.parametrize(
    "endpoint", ["http://localhost:9997", "http://localhost:9997/proxy/path"]
)
@pytest.mark.parametrize("login_suffix", ["", "/"])
def test_login_token_uses_normalized_endpoint(
    monkeypatch, tmp_path, endpoint, login_suffix
):
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    client = SimpleNamespace(
        _cluster_authed=True,
        login=MagicMock(),
        _get_token=lambda: "stored-token",
    )
    monkeypatch.setattr(cmdline_module, "RESTfulClient", lambda base_url: client)
    monkeypatch.setattr(cmdline_module, "XINFERENCE_AUTH_DIR", str(tmp_path))

    result = CliRunner().invoke(
        cmdline_module.cluster_login,
        [
            "--endpoint",
            endpoint + login_suffix,
            "--username",
            "user",
            "--password",
            "pw",
        ],
    )

    assert result.exit_code == 0, result.output + repr(result.exception)
    client.login.assert_called_once_with("user", "pw")
    token_path = tmp_path / hashlib.sha256(endpoint.encode("utf-8")).hexdigest()
    assert token_path.read_text() == "stored-token"
    for lookup_endpoint in (endpoint, endpoint + "/"):
        assert cmdline_module.get_stored_token(lookup_endpoint) == "stored-token"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("model_uid", [None, "my_model_uid"])
@pytest.mark.platform_slow
def test_cmdline(setup, stream, model_uid):
    endpoint, _ = setup
    runner = CliRunner()

    # launch model
    """
    result = runner.invoke(
        model_launch,
        [
            "--endpoint",
            endpoint,
            "--model-name",
            "tiny-llama",
            "--size-in-billions",
            1,
            "--model-format",
            "ggufv2",
            "--quantization",
            "Q2_K",
        ],
    )
    assert result.exit_code == 0
    assert "Model uid: " in result.stdout

    model_uid = result.stdout.split("Model uid: ")[1].strip()
    """
    # if use `model_launch` command to launch model, CI will fail.
    # So use client to launch model in temporary
    client = Client(endpoint)
    # CI has limited resources, use replica 1
    replica = 1
    original_model_uid = model_uid
    model_uid = client.launch_model(
        model_name="qwen1.5-chat",
        model_engine="llama.cpp",
        model_uid=model_uid,
        model_size_in_billions="0_5",
        quantization="q4_0",
        replica=replica,
    )
    if original_model_uid == "my_model_uid":
        assert model_uid == "my_model_uid"
    assert len(model_uid) != 0

    # list model
    result = runner.invoke(
        model_list,
        [
            "--endpoint",
            endpoint,
        ],
    )
    assert result.exit_code == 0
    assert model_uid in result.output

    # model generate
    result = runner.invoke(
        model_generate,
        [
            "--endpoint",
            endpoint,
            "--model-uid",
            model_uid,
            "--stream",
            stream,
        ],
        input="Once upon a time, there was a very old computer.\n\n",
    )
    assert result.exit_code == 0
    assert len(result.stdout) != 0
    print(result.stdout)

    # model chat
    result = runner.invoke(
        model_chat,
        [
            "--endpoint",
            endpoint,
            "--model-uid",
            model_uid,
            "--stream",
            stream,
        ],
        input="Write a poem.\n\n",
    )
    assert result.exit_code == 0
    assert len(result.stdout) != 0
    print(result.stdout)

    # terminate model
    result = runner.invoke(
        model_terminate,
        [
            "--endpoint",
            endpoint,
            "--model-uid",
            model_uid,
        ],
    )
    assert result.exit_code == 0

    # list model again
    result = runner.invoke(
        model_list,
        [
            "--endpoint",
            endpoint,
        ],
    )
    assert result.exit_code == 0
    assert model_uid not in result.stdout


@pytest.mark.platform_slow
def test_cmdline_model_path_error(setup):
    endpoint, _ = setup
    runner = CliRunner()

    # launch model
    result = runner.invoke(
        model_launch,
        [
            "--endpoint",
            endpoint,
            "--model-name",
            "tiny-llama",
            "--size-in-billions",
            1,
            "--model-format",
            "ggufv2",
            "--quantization",
            "Q2_K",
            "--model-path",
            "/path/to/model",
            "--model_path",
            "/path/to/model",
        ],
    )
    assert result.exit_code > 0
    with pytest.raises(
        ValueError, match="Cannot set both for --model-path and --model_path"
    ):
        t, e, tb = result.exc_info
        raise e.with_traceback(tb)


def test_register_model_reads_file_as_utf8(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    def cp1252_open(file, mode="r", *args, encoding=None, **kwargs):
        # Windows opens text files with the locale encoding by default
        return open(file, mode, *args, encoding=encoding or "cp1252", **kwargs)

    client = MagicMock()
    monkeypatch.setattr(cmdline_module, "RESTfulClient", lambda **kwargs: client)
    monkeypatch.setattr(cmdline_module, "open", cp1252_open, raising=False)
    model = '{"model_name": "custom", "chat_template": "<｜end▁of▁sentence｜>"}'
    model_file = tmp_path / "model.json"
    model_file.write_text(model, encoding="utf-8")

    result = CliRunner().invoke(
        register_model, ["--file", str(model_file), "--api-key", "key"]
    )

    assert result.exit_code == 0, result.exception
    assert client.register_model.call_args.kwargs["model"] == model


@pytest.mark.platform_slow
def test_cmdline_of_custom_model(setup):
    endpoint, _ = setup
    runner = CliRunner()

    # register custom model
    custom_model_desc = """{
  "version": 2,
  "context_length":2048,
  "model_name": "custom_model",
  "model_lang": [
    "en", "zh"
  ],
  "model_ability": [
    "embed",
    "chat"
  ],
  "model_family": "other",
  "model_specs": [
    {
      "model_format": "pytorch",
      "model_size_in_billions": 7,
      "quantization": "none",
      "model_id": "ziqingyang/chinese-alpaca-2-7b"
    }
  ],
  "prompt_style": {
    "style_name": "ADD_COLON_SINGLE",
    "system_prompt": "Below is an instruction that describes a task. Write a response that appropriately completes the request.",
    "roles": [
      "Instruction",
      "Response"
    ],
    "intra_message_sep": "\\n\\n### "
  }
}"""
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_filename = temp_file.name
        temp_file.write(custom_model_desc.encode("utf-8"))
    result = runner.invoke(
        register_model,
        [
            "--endpoint",
            endpoint,
            "--model-type",
            "LLM",
            "--file",
            temp_filename,
        ],
    )
    assert result.exit_code == 0
    os.unlink(temp_filename)

    # list model registrations
    result = runner.invoke(
        list_model_registrations,
        [
            "--endpoint",
            endpoint,
            "--model-type",
            "LLM",
        ],
    )
    assert result.exit_code == 0
    assert "custom_model" in result.output

    # unregister custom model
    result = runner.invoke(
        unregister_model,
        [
            "--endpoint",
            endpoint,
            "--model-type",
            "LLM",
            "--model-name",
            "custom_model",
        ],
    )
    assert result.exit_code == 0

    # list model registrations again
    result = runner.invoke(
        list_model_registrations,
        [
            "--endpoint",
            endpoint,
            "--model-type",
            "LLM",
        ],
    )
    assert result.exit_code == 0
    assert "custom_model" not in result.output


@pytest.mark.parametrize("replacement", [None, "127.0.0.1:9978"])
@pytest.mark.parametrize("hosted", [False, True])
def test_worker_command_passes_endpoint_and_internal_address(
    monkeypatch, replacement, hosted
):
    runner = CliRunner()
    calls = {}
    if hosted:
        monkeypatch.setenv("XINFERENCE_WORKER_HOST_SOCKET", "/tmp/host.sock")
    else:
        monkeypatch.delenv("XINFERENCE_WORKER_HOST_SOCKET", raising=False)

    class DummyRESTfulClient:
        def __init__(self, base_url):
            calls["base_url"] = base_url

        def _get_supervisor_internal_address(self):
            calls["resolved"] = True
            return "test://supervisor-internal"

    def fake_main(**kwargs):
        calls["main_kwargs"] = kwargs

    monkeypatch.setattr(cmdline_module, "RESTfulClient", DummyRESTfulClient)
    monkeypatch.setattr("xinference.deploy.worker.main", fake_main)
    monkeypatch.setattr("logging.config.dictConfig", lambda config: None)

    result = runner.invoke(
        worker,
        [
            "--endpoint",
            "http://127.0.0.1:9997",
            "--host",
            "127.0.0.1",
            "--worker-port",
            "12345",
        ]
        + (["--replace-worker", replacement] if replacement else []),
    )

    if replacement and not hosted:
        assert result.exit_code == 2
        assert "relaunch" in result.output
        assert not calls
        return
    assert result.exit_code == 0
    assert calls["base_url"] == "http://127.0.0.1:9997"
    assert calls["resolved"] is True
    assert calls["main_kwargs"]["supervisor_address"] == "test://supervisor-internal"
    assert calls["main_kwargs"]["supervisor_endpoint"] == "http://127.0.0.1:9997"

    assert calls["main_kwargs"].get("replace_worker") == replacement
    assert calls["main_kwargs"].get("use_process_host", False) is (not hosted)


@pytest.mark.platform_slow
def test_rotate_logs(setup_with_file_logging):
    endpoint, _, log_file = setup_with_file_logging
    client = Client(endpoint)
    runner = CliRunner()
    replica = 1 if os.name == "nt" else 2
    model_uid = client.launch_model(
        model_name="qwen1.5-chat",
        model_engine="llama.cpp",
        model_uid=None,
        model_size_in_billions="0_5",
        quantization="q4_0",
        replica=replica,
    )
    assert model_uid is not None
    assert len(model_uid) != 0

    # model generate
    result = runner.invoke(
        model_generate,
        [
            "--endpoint",
            endpoint,
            "--model-uid",
            model_uid,
            "--stream",
            False,
        ],
        input="Once upon a time, there was a very old computer.\n\n",
    )
    assert result.exit_code == 0
    assert len(result.stdout) != 0

    # test logs
    assert os.path.exists(log_file)
    with open(log_file, "r") as f:
        content = f.read()
        assert len(content) > 0


@pytest.mark.platform_slow
def test_list_cached_models(setup):
    endpoint, _ = setup
    runner = CliRunner()

    result = runner.invoke(
        list_cached_models,
        ["--endpoint", endpoint, "--model_name", "qwen1.5-chat"],
    )
    assert "model_name" in result.stdout
    assert "model_format" in result.stdout
    assert "model_size_in_billions" in result.stdout
    assert "quantization" in result.stdout
    assert "model_version" in result.stdout
    assert "path" in result.stdout
    assert "actor_ip_address" in result.stdout


@pytest.mark.platform_slow
def test_remove_cache(setup):
    endpoint, _ = setup
    runner = CliRunner()

    result = runner.invoke(
        remove_cache,
        ["--endpoint", endpoint, "--model_version", "qwen1.5-chat"],
        input="y\n",
    )

    assert result.exit_code == 0
    assert "Cache directory qwen1.5-chat has been deleted."


def test_launch_error_in_passing_parameters():
    runner = CliRunner()

    # Known parameter but not provided with value.
    result = runner.invoke(
        model_launch,
        [
            "--model-engine",
            "transformers",
            "--model-name",
            "qwen2.5-instruct",
            "--model-uid",
            "-s",
            "0.5",
            "-f",
            "gptq",
            "-q",
            "INT4",
            "111",
            "-l",
        ],
    )
    assert result.exit_code == 1
    assert (
        "You must specify extra kwargs with `--` prefix. There is an error in parameter passing that is 0.5."
        in str(result)
    )

    # Unknown parameter
    result = runner.invoke(
        model_launch,
        [
            "--model-engine",
            "transformers",
            "--model-name",
            "qwen2.5-instruct",
            "--model-uid",
            "123",
            "-s",
            "0.5",
            "-f",
            "gptq",
            "-q",
            "INT4",
            "-l",
            "111",
        ],
    )
    assert result.exit_code == 1
    assert (
        "You must specify extra kwargs with `--` prefix. There is an error in parameter passing that is -l."
        in str(result)
    )


def _invoke_launch_with_replica_config(monkeypatch, replica_config, *extra_args):
    calls = {}

    class DummyRESTfulClient:
        def __init__(self, base_url, api_key=None):
            calls["base_url"] = base_url
            calls["api_key"] = api_key

        def launch_model(self, **kwargs):
            calls["launch_kwargs"] = kwargs
            return "test-model-uid"

        def get_instance_info(self, model_name, model_uid):
            return [{"status": "READY"}]

    monkeypatch.setattr(cmdline_module, "RESTfulClient", DummyRESTfulClient)
    result = CliRunner().invoke(
        model_launch,
        [
            "--endpoint",
            "http://127.0.0.1:9997",
            "--api-key",
            "test-key",
            "--model-name",
            "test-model",
            "--model-engine",
            "transformers",
            *extra_args,
            replica_config,
        ],
    )
    return result, calls


@pytest.mark.parametrize(
    "flags,expected",
    [([], None), (["--enable-virtual-env"], True), (["--disable-virtual-env"], False)],
)
def test_launch_virtual_env_tristate(monkeypatch, flags, expected):
    replica_config = [{"devices": [{"worker_ip": "worker-0:9978"}]}]
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, json.dumps(replica_config), *flags, "--replica-config"
    )
    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["enable_virtual_env"] is expected


@pytest.mark.parametrize("option", ["--replica-config", "--replica_config"])
def test_launch_replica_config_is_passed_to_client(monkeypatch, option):
    replica_config = [
        {"devices": [{"worker_ip": "worker-0:9978", "n_gpu": 1, "gpu_idx": [0]}]},
        {"devices": [{"worker_ip": "worker-1:9978", "n_gpu": 1, "gpu_idx": [1]}]},
    ]

    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, json.dumps(replica_config), option
    )

    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["replica"] == 2
    assert calls["launch_kwargs"]["replica_config"] == replica_config


def test_launch_replica_config_accepts_matching_explicit_replica(monkeypatch):
    replica_config = [
        {"devices": [{"worker_ip": "worker-0:9978"}]},
        {"devices": [{"worker_ip": "worker-1:9978"}]},
    ]

    result, calls = _invoke_launch_with_replica_config(
        monkeypatch,
        json.dumps(replica_config),
        "--replica",
        "2",
        "--replica-config",
    )

    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["replica"] == 2


@pytest.mark.parametrize(
    ("replica_config", "expected_message"),
    [
        ("not-json", "must be valid JSON"),
        (json.dumps({"devices": []}), "must be a JSON array"),
        (json.dumps([]), "must be a non-empty JSON array"),
    ],
)
def test_launch_replica_config_rejects_invalid_json(
    monkeypatch, replica_config, expected_message
):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, replica_config, "--replica-config"
    )

    assert result.exit_code == 2
    assert expected_message in result.output
    assert "launch_kwargs" not in calls


def test_launch_replica_config_rejects_mismatched_explicit_replica(monkeypatch):
    replica_config = [
        {"devices": [{"worker_ip": "worker-0:9978"}]},
        {"devices": [{"worker_ip": "worker-1:9978"}]},
    ]

    result, calls = _invoke_launch_with_replica_config(
        monkeypatch,
        json.dumps(replica_config),
        "--replica",
        "1",
        "--replica-config",
    )

    assert result.exit_code == 2
    assert "must match the number of entries in --replica-config" in result.output
    assert "launch_kwargs" not in calls


@pytest.mark.parametrize(
    "conflicting_args",
    [
        ["--worker-ip", "worker-0:9978"],
        ["--gpu-idx", "0"],
        ["--n-gpu", "1"],
        ["--n-worker", "2"],
    ],
)
def test_launch_replica_config_rejects_global_placement_options(
    monkeypatch, conflicting_args
):
    replica_config = [{"devices": [{"worker_ip": "worker-0:9978"}]}]

    result, calls = _invoke_launch_with_replica_config(
        monkeypatch,
        json.dumps(replica_config),
        *conflicting_args,
        "--replica-config",
    )

    assert result.exit_code == 2
    assert "cannot be used together with" in result.output
    assert "launch_kwargs" not in calls


@pytest.mark.parametrize("option", ["--replica-config", "--replica_config"])
def test_launch_pd_roles_and_devices(monkeypatch, option):
    config = [
        {
            "role": role,
            "devices": [{"worker_ip": "worker:9978", "gpu_idx": [i], "n_gpu": 1}],
        }
        for i, role in enumerate(["prefill", "decode"])
    ]
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, json.dumps(config), "--model-engine", "vLLM", option
    )
    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["replica_config"] == config
    assert calls["launch_kwargs"]["replica"] == 2


@pytest.mark.parametrize(
    "roles,engine",
    [
        (["prefill"], "vLLM"),
        (["prefill", "hybrid"], "vLLM"),
        (["prefill", "decode"], "transformers"),
        (["invalid", "decode"], "vLLM"),
    ],
)
def test_launch_invalid_pd_config(monkeypatch, roles, engine):
    config = [
        {"role": role, "devices": [{"worker_ip": "worker:9978"}]} for role in roles
    ]
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, json.dumps(config), "--model-engine", engine, "--replica-config"
    )
    assert result.exit_code == 2
    assert "--replica-config" in result.output
    assert "launch_kwargs" not in calls


@pytest.mark.parametrize(
    "args", [["--context-length", "32768"], ["--context_length", "32768"]]
)
def test_launch_unified_context_reaches_client(monkeypatch, args):
    result, calls = _invoke_launch_with_replica_config(monkeypatch, "32768", *args[:-1])
    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["context_length"] == 32768


@pytest.mark.parametrize("value", ["0", "-1", "1.5", str(2**31)])
def test_launch_context_rejects_invalid_integer(monkeypatch, value):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, value, "--context-length"
    )
    assert result.exit_code != 0
    assert "launch_kwargs" not in calls


@pytest.mark.parametrize(
    "engine, engine_args",
    [
        ("transformers", ["--download_hub", "modelscope"]),
        ("llama.cpp", ["--model-format", "ggufv2", "--quantization", "Q8_0"]),
    ],
)
def test_launch_ocria_passes_explicit_cpu_to_client(monkeypatch, engine, engine_args):
    from unittest.mock import Mock

    client = Mock()
    client.launch_model.return_value = "ocria"
    client.get_instance_info.return_value = [{"status": "READY"}]
    monkeypatch.setattr(cmdline_module, "RESTfulClient", Mock(return_value=client))

    result = CliRunner().invoke(
        model_launch,
        [
            "--api-key",
            "test-key",
            "--model-name",
            "OCRia-1",
            "--model-type",
            "image",
            "--model-engine",
            engine,
            *engine_args,
            "--n-gpu",
            "none",
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert client.launch_model.call_args.kwargs["n_gpu"] is None
    assert client.launch_model.call_args.kwargs["device"] == "cpu"


def _invoke_launch_with_instance_info(monkeypatch, instance_info):
    class DummyRESTfulClient:
        def __init__(self, base_url, api_key=None):
            pass

        def launch_model(self, **kwargs):
            return "test-model-uid"

        def get_instance_info(self, model_name, model_uid):
            return instance_info

    monkeypatch.setattr(cmdline_module, "RESTfulClient", DummyRESTfulClient)
    return CliRunner().invoke(
        model_launch,
        [
            "--endpoint",
            "http://127.0.0.1:9997",
            "--api-key",
            "test-key",
            "--model-name",
            "test-model",
            "--model-engine",
            "transformers",
        ],
    )


def test_launch_reports_ready_model_uid(monkeypatch):
    result = _invoke_launch_with_instance_info(monkeypatch, [{"status": "READY"}])

    assert result.exit_code == 0, result.output
    assert "Model uid: test-model-uid" in result.output


def test_launch_fails_when_model_launch_errors(monkeypatch):
    instance_info = [
        {
            "status": "ERROR",
            "replica_statuses": [
                {"replica_id": 0, "status": "ERROR", "error_message": "CUDA OOM"}
            ],
        }
    ]
    result = _invoke_launch_with_instance_info(monkeypatch, instance_info)

    assert result.exit_code == 1
    assert "Failed to launch model test-model-uid: CUDA OOM" in result.output
    assert "Model uid: test-model-uid" not in result.output


def test_launch_fails_when_model_is_terminated(monkeypatch):
    # Terminated instances are dropped from the instance info.
    result = _invoke_launch_with_instance_info(monkeypatch, [])

    assert result.exit_code == 1
    assert "test-model-uid was terminated before it became ready" in result.output
    assert "Model uid: test-model-uid" not in result.output


@pytest.mark.parametrize("legacy_first", [False, True])
def test_cached_columns_align_for_mixed_worker_metadata(monkeypatch, legacy_first):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    known = {
        "model_name": "current",
        "model_type": "LLM",
        "model_engine": ["vLLM"],
        "path": "/current",
        "model_revision": "rev-2",
    }
    legacy = {
        "model_name": "legacy",
        "path": "/legacy",
        "real_path": "/resolved",
        "model_type": None,
        "model_engine": None,
    }
    records = [legacy, known] if legacy_first else [known, legacy]
    client = SimpleNamespace(list_cached_models=MagicMock(return_value=records))
    monkeypatch.setattr(cmdline_module, "RESTfulClient", lambda **kwargs: client)
    result = CliRunner().invoke(
        list_cached_models,
        ["--endpoint", "http://127.0.0.1:9997", "--api-key", "test-key"],
    )
    assert result.exit_code == 0, result.output
    rows = [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in result.output.splitlines()
        if line.startswith("|")
    ]
    by_name = {
        row["model_name"]: row
        for row in [dict(zip(rows[0], values)) for values in rows[1:]]
    }
    assert by_name["current"]["model_revision"] == "rev-2"
    assert by_name["legacy"]["model_revision"] == "-"
    assert by_name["legacy"]["real_path"] == "/resolved"
    assert by_name["current"]["real_path"] == "-"
    assert by_name["current"]["path"] == "/current"
    assert by_name["current"]["model_type"] == "LLM"
    assert by_name["current"]["model_engine"] == "['vLLM']"
    assert by_name["legacy"]["path"] == "/legacy"
    assert by_name["legacy"]["model_type"] == "-"
    assert by_name["legacy"]["model_engine"] == "-"


@pytest.mark.parametrize(
    "model_type", ["LLM", "embedding", "rerank", "image", "audio", "video"]
)
def test_list_preserves_numeric_identifiers(monkeypatch, model_type):
    from unittest.mock import Mock

    spec = {
        "model_type": model_type,
        "model_name": "1e3",
        "model_format": "pytorch",
        "model_size_in_billions": 7,
        "quantization": "none",
        "dimensions": 512,
        "controlnet": None,
    }
    client = Mock()
    client.list_models.return_value = {"2": spec, "2.0": spec}
    monkeypatch.setattr(cmdline_module, "RESTfulClient", lambda **kwargs: client)
    result = CliRunner().invoke(model_list, ["--api-key", "test-key"])

    assert result.exit_code == 0, result.output
    rows = [
        line.split()[:3] for line in result.output.splitlines() if model_type in line
    ]
    assert rows == [["2", model_type, "1e3"], ["2.0", model_type, "1e3"]]


@pytest.mark.parametrize("model_type", ["flexible", "3d"])
def test_list_shows_running_flexible_and_3d_models(monkeypatch, model_type):
    class DummyRESTfulClient:
        def __init__(self, base_url, api_key=None):
            pass

        def list_models(self):
            return {
                "test-model-uid": {
                    "model_type": model_type,
                    "model_name": "test-model-name",
                    "model_engine": "native",
                }
            }

    monkeypatch.setattr(cmdline_module, "RESTfulClient", DummyRESTfulClient)
    result = CliRunner().invoke(
        model_list, ["--endpoint", "http://127.0.0.1:9997", "--api-key", "k"]
    )

    assert result.exit_code == 0, result.output
    assert "test-model-uid" in result.output
    assert "test-model-name" in result.output
    assert model_type in result.output


@pytest.mark.parametrize(
    "option, value, expected_quantization",
    [
        ("--model-size-in-billions", "0.5", "Q4_K_M"),
        ("--quantization", "q4_k_m", "Q4_K_M"),
        ("--model-format", "GGUFv2", "Q4_K_M"),
    ],
)
def test_engine_matches_parameters_like_launch(
    monkeypatch, option, value, expected_quantization
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    engines = {
        "llama.cpp": [
            {
                "model_name": "qwen2.5-instruct",
                "model_format": "ggufv2",
                "model_size_in_billions": "0_5",
                "quantizations": ["Q4_K_M"],
            }
        ]
    }
    client = SimpleNamespace(
        query_engine_by_model_name=MagicMock(return_value=engines),
        _set_token=MagicMock(),
    )
    monkeypatch.setattr(cmdline_module, "RESTfulClient", lambda **kwargs: client)
    result = CliRunner().invoke(
        query_engine_by_model_name,
        [
            "--endpoint",
            "http://127.0.0.1:9997",
            "--api-key",
            "test-key",
            "--model-name",
            "qwen2.5-instruct",
            option,
            value,
        ],
    )

    assert result.exit_code == 0, result.output
    assert "does not support" not in result.output
    rows = [line.split() for line in result.output.splitlines()]
    assert [
        "qwen2.5-instruct",
        "llama.cpp",
        "ggufv2",
        "0_5",
        expected_quantization,
    ] in rows


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--model-engine", "llama.cpp"],
        ["--model-engine", "vllm"],
    ],
)
def test_engine_handles_unavailable_entries(monkeypatch, extra):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    engines = {
        "llama.cpp": [
            {
                "model_name": "qwen2.5-instruct",
                "model_format": "ggufv2",
                "model_size_in_billions": "0_5",
                "quantizations": ["Q4_K_M"],
            }
        ],
        "vLLM": "Failed to import vLLM: No module named 'vllm'",
    }
    client = SimpleNamespace(
        query_engine_by_model_name=MagicMock(return_value=engines),
        _set_token=MagicMock(),
    )
    monkeypatch.setattr(cmdline_module, "RESTfulClient", lambda **kwargs: client)

    result = CliRunner().invoke(
        query_engine_by_model_name,
        [
            "--endpoint",
            "http://127.0.0.1:9997",
            "--api-key",
            "test-key",
            "--model-name",
            "qwen2.5-instruct",
            *extra,
        ],
    )

    assert result.exit_code == 0, result.output + repr(result.exception)
    if extra == ["--model-engine", "vllm"]:
        assert engines["vLLM"] in result.output
    else:
        assert "llama.cpp" in result.output
        assert "Q4_K_M" in result.output


def test_launch_cross_engine_prefix_sharing_requires_xavier(monkeypatch):
    config = [
        {"model_engine": engine, "devices": [{"worker_ip": f"worker-{i}:9978"}]}
        for i, engine in enumerate(("vLLM", "SGLang"))
    ]
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch,
        json.dumps(config),
        "--model-engine",
        "vLLM",
        "--enable_xavier",
        "true",
        "--replica-config",
    )
    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["enable_xavier"] is True
    assert calls["launch_kwargs"]["replica_config"] == config
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, json.dumps(config), "--model-engine", "vLLM", "--replica-config"
    )
    assert result.exit_code != 0
    assert "launch_kwargs" not in calls


def test_local_assistant_flag_selects_the_stack(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from .. import assistant_stack

    plain = Mock()
    stack = Mock()
    monkeypatch.setattr(cmdline_module, "start_local_cluster", plain)
    monkeypatch.setattr(assistant_stack, "run_assistant_stack", stack)
    config = tmp_path / "assistant.yaml"
    config.write_text("xagent_port: 8080\n")
    runner = CliRunner()
    assert runner.invoke(cmdline_module.local, []).exit_code == 0
    plain.assert_called_once()
    stack.assert_not_called()

    result = runner.invoke(
        cmdline_module.local,
        [
            "--with-assistant",
            "--assistant-config",
            str(config),
            "--host",
            "127.0.0.1",
            "--port",
            "19997",
        ],
    )
    assert result.exit_code == 0, result.output
    stack.assert_called_once_with(
        "127.0.0.1", 19997, "INFO", "127.0.0.1", None, str(config)
    )
    plain.assert_called_once()


def test_assistant_setup_command_targets_existing_services(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from .. import assistant_stack

    setup = Mock()
    monkeypatch.setattr(assistant_stack, "setup_assistant", setup)
    config = tmp_path / "assistant.yaml"
    config.write_text("startup_timeout: 30\n")
    binding = tmp_path / "shared" / "binding.json"
    result = CliRunner().invoke(
        cmdline_module.cli,
        [
            "assistant",
            "setup",
            "--endpoint",
            "http://xinference:9997",
            "--xagent-url",
            "http://xagent:8000",
            "--config",
            str(config),
            "--binding-file",
            str(binding),
        ],
    )
    assert result.exit_code == 0, result.output
    setup.assert_called_once_with(
        "http://xinference:9997", "http://xagent:8000", str(config), binding
    )


def test_assistant_setup_reuses_the_binding_only_for_the_same_services(
    monkeypatch, tmp_path
):
    import httpx

    from .. import assistant_stack

    endpoint = "http://xinference:9997"
    xagent_url = "http://xagent:8000"
    binding = tmp_path / "shared" / "binding.json"
    home = tmp_path / "home"
    monkeypatch.setattr(assistant_stack, "XINFERENCE_HOME", str(home))
    client_type = httpx.Client

    def respond(request):
        if request.url.path == "/v1/admin/setup/status":
            return httpx.Response(200, json={"needs_setup": False})
        assert request.method == "POST" and request.url.path == "/v1/assistant/mcp"
        return httpx.Response(200, json={"result": {"tools": []}})

    monkeypatch.setattr(
        assistant_stack.httpx,
        "Client",
        lambda **kwargs: client_type(transport=httpx.MockTransport(respond), **kwargs),
    )
    resources = []

    def provision(xinf, *, saved, state_path, binding, managed, processes, **kwargs):
        assert str(xinf.base_url).rstrip("/") == endpoint
        assert not managed and processes == []
        assert kwargs["xagent_url"] == xagent_url
        assert kwargs["xinference_url"] == endpoint
        assert state_path.is_relative_to(home)
        resources.append(saved["xagent_resource"])
        saved["agent_id"] = 7
        assistant_stack._write(state_path, saved)
        assistant_stack._write(binding, {"agent_id": 7})

    monkeypatch.setattr(assistant_stack, "_provision_assistant", provision)
    for _ in range(2):
        assistant_stack.setup_assistant(endpoint, xagent_url, None, binding)
    assert len(resources) == 2 and resources[0] == resources[1]
    assert json.loads(binding.read_text()) == {"agent_id": 7}
    with pytest.raises(ClickException, match="different service endpoints"):
        assistant_stack.setup_assistant("http://other:9997", xagent_url, None, binding)
    assert json.loads(binding.read_text()) == {"agent_id": 7}


def test_assistant_default_launch_preserves_explicit_cpu_placement():
    from ..assistant_stack import AssistantSettings

    config = AssistantSettings().launch()
    assert config["model_name"] == "qwen3.5"
    assert config["model_size_in_billions"] == "0_8"
    assert config["n_ctx"] == 65536 and config["n_parallel"] == 1
    assert config["enable_thinking"] is False
    assert "n_gpu" in config and config["n_gpu"] is None


def test_assistant_engine_override_does_not_inherit_cpu_placement():
    from ..assistant_stack import AssistantSettings

    model = {
        "model_engine": "transformers",
        "model_format": "pytorch",
        "quantization": "none",
        "n_ctx": None,
        "n_gpu_layers": None,
        "n_parallel": None,
    }
    assert "n_gpu" not in AssistantSettings(model=model).launch()
    assert AssistantSettings(model={**model, "n_gpu": None}).launch()["n_gpu"] is None


def test_assistant_thinking_can_be_explicitly_enabled():
    from ..assistant_stack import AssistantSettings

    config = AssistantSettings(model={"enable_thinking": True}).launch()
    assert config["enable_thinking"] is True


def test_pending_or_failed_assistant_retains_the_widget_binding(monkeypatch, tmp_path):
    from ...api.routers.assistant import _configured_agent_id
    from ..assistant_stack import _update_binding

    monkeypatch.delenv("XINFERENCE_ASSISTANT_AGENT_ID", raising=False)
    binding = tmp_path / "binding.json"
    identity = {"agent_id": 7, "shared_secret": "a" * 32}
    _update_binding(binding, **identity)
    assert _configured_agent_id(str(binding)) == 7
    for failed in (False, True):
        _update_binding(binding, ready=False, failed=failed)
        assert _configured_agent_id(str(binding)) is None
        assert json.loads(binding.read_text()) == {
            **identity,
            "ready": False,
            "failed": failed,
        }
    _update_binding(binding, ready=True, failed=False)
    assert _configured_agent_id(str(binding)) == 7


def test_assistant_unified_context_replaces_only_the_injected_default():
    from ...model.llm.context_length import map_context_length
    from ..assistant_stack import AssistantSettings

    settings = AssistantSettings(model={"context_length": 16384, "n_parallel": 2})
    launch = settings.launch()
    assert "n_ctx" not in launch
    assert map_context_length("llama.cpp", launch)["n_ctx"] == 32768

    settings.model["n_ctx"] = 65536
    with pytest.raises(ValueError, match="context_length conflicts with n_ctx"):
        map_context_length("llama.cpp", settings.launch())


def test_assistant_provision_sets_identity_on_creation(monkeypatch, tmp_path):
    import httpx

    from .. import assistant_stack

    monkeypatch.delenv("XAGENT_ASSISTANT_ADMIN_PASSWORD", raising=False)
    resource = "xinference-assistant"
    xinference_url = "http://xinference"
    state = {
        "xagent_password": "example",
        "xagent_key": "personal-key",
        "xagent_resource": resource,
    }
    state_file = tmp_path / "assistant.json"
    binding = tmp_path / "binding.json"
    responses = {
        ("GET", "/api/auth/setup-status"): {"needs_setup": False},
        ("POST", "/api/auth/login"): {"access_token": "owner-token"},
        ("GET", "/v1/models"): [
            {"id": 3, "model_id": resource, "model_provider": "xinference"}
        ],
        ("PUT", f"/api/models/{resource}"): {},
        ("GET", "/v1/mcp-servers"): [
            {"id": 5, "name": resource, "url": f"{xinference_url}/v1/assistant/mcp"}
        ],
        ("PUT", "/v1/agents/7/connectors"): {},
        ("PUT", "/api/agents/7"): {},
        ("POST", "/api/agents/7/publish"): {},
    }
    agents = []

    def respond(request):
        key = (request.method, request.url.path)
        if key == ("GET", "/v1/agents"):
            return httpx.Response(200, json=agents)
        if key == ("POST", "/v1/agents"):
            assert not agents
            body = json.loads(request.content)
            instructions = body["instructions"]
            assert body["name"] == "Xinference Assistant"
            assert instructions.startswith("You are the Xinference Assistant")
            assert "我是 Xinference 助手" in instructions
            assert "I am the Xinference Assistant" in instructions
            agents.append({**body, "id": 7, "widget_enabled": False})
            return httpx.Response(201, json={"agent": agents[0]})
        if key == ("PUT", f"/api/models/{resource}"):
            data = json.loads(request.content)
            assert data["model_name"] == "cluster-assistant"
            assert data["base_url"] == xinference_url + "/v1/assistant/inference"
            assert data["context_window"] == 32768
        if key == ("PATCH", "/v1/agents/7"):
            assert json.loads(request.content) == {"models": {"general": 3}}
            return httpx.Response(200, json={})
        if key in {("PUT", "/api/agents/7"), ("POST", "/api/agents/7/publish")}:
            assert json.loads(binding.read_text()) == {"agent_id": 7, "ready": False}
        return httpx.Response(200, json=responses[key])

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="http://xagent"
    ) as xagent:
        for _ in range(2):
            assert (
                assistant_stack._ensure_xagent(
                    xagent,
                    True,
                    state,
                    state_file,
                    "cluster-assistant",
                    "model-key",
                    xinference_url,
                    32768,
                    lambda agent_id: assistant_stack._update_binding(
                        binding, agent_id=agent_id, ready=False
                    ),
                )
                == 7
            )
    assert json.loads(state_file.read_text())["agent_id"] == 7


@pytest.mark.parametrize(
    "owned,configured", [(True, True), (False, True), (False, False)]
)
def test_assistant_rejects_conflicting_model_uid(
    monkeypatch, tmp_path, owned, configured
):
    import httpx

    from .. import assistant_stack

    launch = assistant_stack.AssistantSettings().launch()
    uid = launch["model_uid"]
    saved = {"launch": {**launch, "n_ctx": 32768}, "model_key": "key"} if owned else {}
    state = tmp_path / "assistant.json"
    monkeypatch.setattr(assistant_stack, "_xinference_login", lambda *args: {})

    def respond(request):
        assert request.method == "GET"
        if request.url.path == "/v1/autostart/models/summary":
            entries = [{"model_uid": uid, "enabled": True}] if configured else []
            return httpx.Response(200, json={"models": entries})
        assert request.url.path == f"/v1/models/{uid}/progress"
        return httpx.Response(200, json={"replicas": [{"status": "READY"}]})

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="http://xinference"
    ) as client:
        with pytest.raises(ClickException, match="already"):
            assistant_stack._ensure_model(client, launch, saved, state, 1, [])
    assert not state.exists()


@pytest.mark.parametrize(
    "interrupted_at",
    [
        "claim",
        "cleanup",
        "cleanup_replaced",
        "same_uid",
        "legacy_same_uid",
        "paused_foreign",
    ],
)
def test_assistant_recovers_a_committed_model_claim(
    monkeypatch, tmp_path, interrupted_at
):
    import httpx

    from ...core.launch_history_store import LaunchHistoryStore
    from .. import assistant_stack

    store = LaunchHistoryStore(str(tmp_path / "launches.db"))
    state_path = tmp_path / "setup.json"
    launch = assistant_stack.AssistantSettings(
        model={"model_uid": "assistant#prod?ready/blue"}
    ).launch()
    uid = launch["model_uid"]
    saved = {}
    paused = interrupted_at == "paused_foreign"
    same_uid = interrupted_at in {"same_uid", "legacy_same_uid", "paused_foreign"}
    cleanup = interrupted_at in {"cleanup", "cleanup_replaced"}
    if cleanup or same_uid:
        old_launch = (
            {**launch, "model_uid": "old#assistant?backup"}
            if cleanup
            else {**launch, "n_ctx": 32768}
        )
        saved.update(launch=old_launch, model_key="old-key", setup_id="a" * 32)
        store.claim_assistant_autostart(
            {"launch": old_launch}, "admin", "a" * 32, False
        )
        if interrupted_at == "legacy_same_uid":
            saved.pop("setup_id")
    monkeypatch.setattr(assistant_stack, "_xinference_login", lambda *args: {})
    interrupted = False
    foreign_model_ready = False
    keys_created = 0
    serving_setup_id = None
    model_key = "old-key" if same_uid else "new-key"

    def respond(request):
        nonlocal interrupted, keys_created, serving_setup_id, foreign_model_ready
        endpoint = (request.method, request.url.path)
        entries = store.list_autostart()
        active = (serving_setup_id is not None and not paused) or foreign_model_ready
        if endpoint == ("GET", "/v1/autostart/models/summary"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"model_uid": entry["launch"]["model_uid"], "enabled": True}
                        for entry in entries
                    ],
                },
            )
        if endpoint == ("GET", f"/v1/models/{uid}/progress"):
            assert b"/assistant%23prod%3Fready%2Fblue/" in request.url.raw_path
            if (
                foreign_model_ready
                and "X-Xinference-Assistant-Setup" in request.headers
            ):
                return httpx.Response(
                    409, json={"detail": "Running model has a different owner"}
                )
            replicas = [{"status": "READY"}] if active else []
            if active:
                assert (
                    request.headers["X-Xinference-Assistant-Setup"] == serving_setup_id
                )
            return httpx.Response(
                200,
                json={
                    "replicas": replicas,
                    "stage": "ready",
                    "progress": 1,
                    "assistant_setup_verified": active,
                },
            )
        if endpoint == ("POST", "/v1/admin/keys"):
            keys_created += 1
            return httpx.Response(200, json={"key": "new-key"})
        if endpoint == ("POST", "/v1/autostart/models/assistant-claim"):
            entry = json.loads(request.content)
            setup_id = entry.pop("setup_id")
            previous_launch = entry.pop("previous_launch")
            previous_setup_id = entry.pop("previous_setup_id")
            pending = json.loads(state_path.read_text())["pending_model"]
            assert pending == {
                "setup_id": setup_id,
                "launch": launch,
                "model_key": model_key,
            }
            store.claim_assistant_autostart(
                entry, "admin", setup_id, active, previous_launch, previous_setup_id
            )
            serving_setup_id = setup_id
            if (interrupted_at == "claim" or same_uid) and not interrupted:
                interrupted = True
                foreign_model_ready = paused
                raise httpx.ReadTimeout("response lost", request=request)
            return httpx.Response(200, json={})
        assert endpoint == ("POST", "/v1/autostart/models/assistant-release")
        assert json.loads(request.content) == {
            "model_uid": "old#assistant?backup",
            "owner": "setup:" + "a" * 32,
        }
        if not interrupted:
            interrupted = True
            if interrupted_at == "cleanup_replaced":
                store.upsert_autostart({"launch": old_launch}, "other")
            return httpx.Response(503, json={})
        assert store.release_assistant_autostart(
            "old#assistant?backup", "setup:" + "a" * 32
        ) is (interrupted_at == "cleanup")
        return httpx.Response(200, json={})

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="http://xinference"
    ) as client:
        with pytest.raises((httpx.ReadTimeout, ClickException)):
            assistant_stack._ensure_model(
                client, launch, saved, state_path, 1, [], wait_ready=not paused
            )
        saved = json.loads(state_path.read_text())
        assert saved["pending_model"]["launch"] == launch
        if paused:
            with pytest.raises(ClickException, match="HTTP 409"):
                assistant_stack._ensure_model(
                    client, launch, saved, state_path, 1, [], wait_ready=False
                )
            assert json.loads(state_path.read_text()) == saved
            foreign_model_ready = False
        assert (
            assistant_stack._ensure_model(
                client, launch, saved, state_path, 1, [], wait_ready=not paused
            )
            == model_key
        )

    assert keys_created == (0 if same_uid else 1)
    assert json.loads(state_path.read_text()) == {
        "launch": launch,
        "model_key": model_key,
        "setup_id": serving_setup_id,
    }
    assert {entry["launch"]["model_uid"] for entry in store.list_autostart()} == (
        {uid, old_launch["model_uid"]}
        if interrupted_at == "cleanup_replaced"
        else {uid}
    )


def test_assistant_does_not_publish_a_ready_reply_without_launch_proof(
    monkeypatch, tmp_path
):
    import httpx

    from .. import assistant_stack

    launch = assistant_stack.AssistantSettings().launch()
    pending = {"launch": launch, "model_key": "key", "setup_id": "a" * 32}
    saved = {"pending_model": pending}
    state = tmp_path / "setup.json"
    assistant_stack._write(state, saved)
    monkeypatch.setattr(assistant_stack, "_xinference_login", lambda *args: {})

    def respond(request):
        if request.method == "POST":
            assert request.url.path == "/v1/autostart/models/assistant-claim"
            return httpx.Response(200, json={})
        assert request.headers["X-Xinference-Assistant-Setup"] == pending["setup_id"]
        return httpx.Response(
            200,
            json={
                "replicas": [{"status": "READY"}],
                "stage": "completed",
                "progress": 1,
            },
        )

    with (
        httpx.Client(
            base_url="http://xinference", transport=httpx.MockTransport(respond)
        ) as client,
        pytest.raises(ClickException, match="did not verify"),
    ):
        assistant_stack._ensure_model(client, launch, saved, state, 1, [])
    assert json.loads(state.read_text()) == {"pending_model": pending}


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"n_ctx": 32768, "n_parallel": 1}, 32768),
        ({"n_ctx": 65536, "n_parallel": 2}, 32768),
        ({"context_length": 32768, "n_parallel": 2}, 32768),
        ({"context_length": 131072, "n_parallel": 1}, 65536),
        (
            {
                "model_name": "custom-llm",
                "model_engine": "llama.cpp",
                "worker_ip": "worker",
                "n_ctx": 32768,
            },
            8192,
        ),
    ],
)
def test_assistant_caps_its_budget_before_restarting_a_paused_default(
    overrides, expected
):
    from .. import assistant_stack

    launch = assistant_stack.AssistantSettings(model=overrides).launch()
    assert assistant_stack._deferred_context_window(launch, 65536) == expected


@pytest.mark.parametrize("capacity", [32768, None, 65536])
def test_assistant_keeps_model_selection_closed_during_context_validation(
    monkeypatch, tmp_path, capacity
):
    from unittest.mock import Mock

    import httpx

    from .. import assistant_stack

    settings = assistant_stack.AssistantSettings(
        context_window=65536, model={"n_ctx": 32768}
    )
    launch = settings.launch()
    saved = {"launch": launch, "agent_id": 7}
    state = tmp_path / "setup.json"
    binding = tmp_path / "binding.json"
    previous = {
        "ready": True,
        "agent_id": 7,
        "model_uid": launch["model_uid"],
        "model_alias": settings.model_alias,
        "context_window": 32768,
    }
    assistant_stack._write(state, saved)
    assistant_stack._write(binding, previous)
    monkeypatch.setattr(assistant_stack, "_wait", lambda *args: None)
    monkeypatch.setattr(assistant_stack, "_xinference_login", lambda *args: {})
    ensure_model = Mock()

    pending = {**previous, "ready": False, "failed": False}

    def publish_model(*args):
        context_window, protect_agent = args[-2:]
        assert json.loads(binding.read_text()) == pending
        assert context_window == 65536
        protect_agent(7)
        return 7

    ensure_agent = Mock(side_effect=publish_model)
    monkeypatch.setattr(assistant_stack, "_ensure_model", ensure_model)
    monkeypatch.setattr(assistant_stack, "_ensure_xagent", ensure_agent)

    def respond(request):
        assert json.loads(binding.read_text()) == pending
        if request.url.path == "/v1/assistant":
            return httpx.Response(200, json={"reuses_model": True})
        if request.url.path == "/v1/assistant/settings":
            return httpx.Response(200, json={"reuse_model_uid": "shared#qwen"})
        assert request.url.raw_path == b"/v1/models/shared%23qwen/runtime"
        return httpx.Response(200, json={"runtime_context_length": capacity})

    compatible = capacity == 65536
    result = (
        nullcontext()
        if compatible
        else pytest.raises(
            assistant_stack.AssistantReuseContextError, match="context_window"
        )
    )
    with (
        httpx.Client(
            transport=httpx.MockTransport(respond), base_url="http://xinference"
        ) as xinf,
        result,
    ):
        assistant_stack._provision_assistant(
            xinf,
            settings=settings,
            launch=launch,
            saved=saved,
            state_path=state,
            binding=binding,
            xagent_url="http://xagent",
            xinference_url="http://xinference",
            widget_probe_url="http://xagent",
            managed=True,
            processes=[],
        )
    published = json.loads(binding.read_text())
    if compatible:
        assert published["ready"] is True
        assert published["context_window"] == 65536
        ensure_agent.assert_called_once()
    else:
        assert published == previous
        ensure_agent.assert_not_called()
    assert json.loads(state.read_text())["launch"]["n_ctx"] == 32768
    ensure_model.assert_not_called()


@pytest.mark.parametrize(
    "runtime,error",
    [
        (
            {
                "runtime_context_length": None,
                "assistant_admission_unsupported": True,
                "assistant_admission_verified": False,
            },
            "Relaunch",
        ),
        ({"runtime_context_length": 65536}, "Upgrade the target Xinference API"),
        (
            {"runtime_context_length": 65536, "assistant_admission_verified": True},
            None,
        ),
    ],
    ids=["retained-actor", "old-api", "verified"],
)
def test_assistant_setup_verifies_default_before_publication(
    monkeypatch, tmp_path, runtime, error
):
    from unittest.mock import Mock

    import httpx

    from .. import assistant_stack

    settings = assistant_stack.AssistantSettings()
    launch = settings.launch()
    uid = launch["model_uid"]
    setup_id = "a" * 32
    saved = {"launch": launch, "setup_id": setup_id, "model_key": "model-key"}
    binding = tmp_path / "binding.json"
    state = tmp_path / "setup.json"
    previous = {"ready": True, "agent_id": 7}
    assistant_stack._write(binding, previous)
    assistant_stack._write(state, saved)

    def wait(check, _timeout, _processes, description):
        if description not in {"Xagent", "the Xagent Widget"}:
            assert check()

    monkeypatch.setattr(assistant_stack, "_wait", wait)

    def publish(*args):
        args[-1](7)
        return 7

    ensure_xagent = Mock(side_effect=publish)
    monkeypatch.setattr(assistant_stack, "_ensure_xagent", ensure_xagent)

    def respond(request):
        if request.url.path == "/v1/assistant":
            return httpx.Response(200, json={"enabled": True})
        if request.url.path == "/v1/autostart/models/summary":
            return httpx.Response(
                200, json={"models": [{"model_uid": uid, "enabled": True}]}
            )
        if request.url.path == f"/v1/models/{uid}/progress":
            assert request.headers["X-Xinference-Assistant-Setup"] == setup_id
            return httpx.Response(
                200,
                json={
                    "stage": "completed",
                    "progress": 1,
                    "replicas": [{"status": "READY"}],
                    "assistant_setup_verified": True,
                },
            )
        assert request.url.path == f"/v1/models/{uid}/runtime"
        assert request.headers.get(assistant_stack.ASSISTANT_ADMISSION_HEADER) == "true"
        return httpx.Response(200, json=runtime)

    result = pytest.raises(ClickException, match=error) if error else nullcontext()
    with (
        httpx.Client(
            transport=httpx.MockTransport(respond), base_url="http://xinference"
        ) as xinf,
        result,
    ):
        assistant_stack._provision_assistant(
            xinf,
            settings=settings,
            launch=launch,
            saved=saved,
            state_path=state,
            binding=binding,
            xagent_url="http://xagent",
            xinference_url="http://xinference",
            widget_probe_url="http://xagent",
            managed=True,
            processes=[],
        )
    published = json.loads(binding.read_text())
    if error:
        ensure_xagent.assert_not_called()
        assert published == previous
    else:
        ensure_xagent.assert_called_once()
        assert published["ready"] is True
        assert published["model_setup_id"] == setup_id
        assert published["context_window"] == 65536


def test_assistant_bootstrap_reuses_generated_admin_credentials(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ...api.oauth2.advanced import auth_store
    from .. import assistant_stack

    monkeypatch.delenv("XINFERENCE_ASSISTANT_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("XINFERENCE_ASSISTANT_ADMIN_USERNAME", raising=False)
    monkeypatch.setattr(
        auth_store,
        "create_auth_store",
        lambda _: SimpleNamespace(get_or_create_setup_token=lambda: "setup-token"),
    )
    admin_file = tmp_path / "admin.json"
    credentials = {}

    def request(_client, _method, path, **kwargs):
        if path == "/v1/admin/setup/status":
            return {"needs_setup": not credentials}
        if path == "/v1/admin/setup":
            assert not credentials
            body = dict(kwargs["json"])
            assert body.pop("setup_token") == "setup-token"
            credentials.update(body)
            return {}
        assert path == "/token"
        assert kwargs["json"] == credentials
        return {"access_token": "admin-token"}

    monkeypatch.setattr(assistant_stack, "_request", request)
    for _ in range(2):
        assert assistant_stack._xinference_login(None, admin_file) == {
            "Authorization": "Bearer admin-token"
        }
    assert json.loads(admin_file.read_text()) == credentials
    assert credentials["username"] == "admin"
    assert len(credentials["password"]) > 32


@pytest.mark.parametrize(
    ("gpu_idx", "expected"),
    [("0", [0]), ("0,1", [0, 1]), ("0,1,", [0, 1]), ("0, 1", [0, 1])],
)
def test_launch_gpu_idx_is_parsed(monkeypatch, gpu_idx, expected):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, gpu_idx, "--gpu-idx"
    )

    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["gpu_idx"] == expected


@pytest.mark.parametrize("gpu_idx", ["", ",", "0,a", "gpu0"])
def test_launch_gpu_idx_rejects_invalid_value(monkeypatch, gpu_idx):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, gpu_idx, "--gpu-idx"
    )

    assert result.exit_code == 2, result.output
    assert "--gpu-idx" in result.output
    assert "launch_kwargs" not in calls


@pytest.mark.parametrize(
    "args",
    [
        ("--model-path", "1.5"),
        ("--model_path", "1.5"),
        ("--model_path=1.5",),
    ],
)
def test_launch_preserves_model_path_as_string(monkeypatch, args):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, args[-1], *args[:-1]
    )

    assert result.exit_code == 0, result.output
    assert calls["launch_kwargs"]["model_path"] == "1.5"


def test_launch_extra_kwargs_supports_equals_syntax(monkeypatch):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch,
        "--download_hub=modelscope",
        "--max_model_len=8192",
        "--gpu_memory_utilization=0.9",
        "--compilation_config",
        '{"mode": 3}',
        "--model_path=/data/qwen",
    )

    assert result.exit_code == 0, result.output + repr(result.exception)
    launch_kwargs = calls["launch_kwargs"]
    assert launch_kwargs["download_hub"] == "modelscope"
    assert launch_kwargs["max_model_len"] == 8192
    assert launch_kwargs["gpu_memory_utilization"] == 0.9
    assert launch_kwargs["compilation_config"] == {"mode": 3}
    assert launch_kwargs["model_path"] == "/data/qwen"


def test_launch_extra_kwargs_accepts_values_starting_with_a_dash(monkeypatch):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, "--stop=--end", "--n_gpu_layers", "-1"
    )

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert calls["launch_kwargs"]["n_gpu_layers"] == -1
    assert calls["launch_kwargs"]["stop"] == "--end"


@pytest.mark.parametrize(
    ("extra_args", "expected_msg"),
    [
        (["--max_model_len"], "Missing value for extra parameter `--max_model_len`."),
        (
            ["--max_model_len=8192", "--gpu_memory_utilization"],
            "Missing value for extra parameter `--gpu_memory_utilization`.",
        ),
        (
            ["--max_model_len", "--gpu_memory_utilization=0.9"],
            "Missing value for extra parameter `--max_model_len`.",
        ),
        (
            ["--max_model_len", "--gpu_memory_utilization", "0.9"],
            "Missing value for extra parameter `--max_model_len`.",
        ),
        (["--=123"], "There is an error in parameter passing that is --=123."),
    ],
)
def test_launch_extra_kwargs_rejects_missing_value_or_empty_name(
    monkeypatch, extra_args, expected_msg
):
    result, calls = _invoke_launch_with_replica_config(
        monkeypatch, extra_args[-1], *extra_args[:-1]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert expected_msg in str(result.exception)
    assert "launch_kwargs" not in calls
