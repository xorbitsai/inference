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

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ...model.llm.llm_family import CustomLLMFamilyV2, LlamaCppLLMSpecV2
from ..supervisor import SupervisorActor
from ..worker import WorkerActor


def _custom_llm_json() -> bytes:
    # A client-submitted custom LLM registration that also claims
    # "is_builtin": true. Config.extra = "allow" means parse_raw()
    # accepts the field like any other; nothing about the payload
    # itself distinguishes it from a real registration.
    spec = LlamaCppLLMSpecV2(
        model_format="ggufv2",
        model_size_in_billions=2,
        quantization="q4_0",
        model_id="example/TestModel",
        model_hub="huggingface",
        model_revision="123",
        model_file_name_template="TestModel.{quantization}.bin",
    )
    family = CustomLLMFamilyV2(
        version=2,
        model_type="LLM",
        model_name="test_is_builtin_llm",
        model_lang=["en"],
        model_ability=["chat", "generate"],
        model_specs=[spec],
        model_family="glm4-chat",
        chat_template="glm4-chat",
        is_builtin=True,
    )
    return bytes(family.json(), "utf8")


class _DummySupervisor:
    address = "test-supervisor"
    control_address = SupervisorActor.control_address
    register_model = SupervisorActor.register_model

    def __init__(self):
        self._custom_register_type_to_cls = {
            "LLM": (
                CustomLLMFamilyV2,
                self._register_fn,
                AsyncMock(),
                lambda model_spec: {},
            )
        }
        self._cache_tracker_ref = None
        self.registered_spec = None

    async def get_model_registration(self, model_type, model_name):
        raise ValueError(f"Model {model_name} not found")

    def _register_fn(self, model_spec, persist):
        self.registered_spec = model_spec

    async def _sync_register_model(self, model_type, model, persist, model_name):
        return None


class _DummyWorker:
    address = "test-worker"
    register_model = WorkerActor.register_model

    def __init__(self):
        self._custom_register_type_to_cls = {
            "LLM": (
                CustomLLMFamilyV2,
                self._register_fn,
                AsyncMock(),
                lambda model_spec: {},
            )
        }
        self._cache_tracker_ref = None
        self.registered_spec = None

    def _register_fn(self, model_spec, persist):
        self.registered_spec = model_spec


@pytest.mark.asyncio
async def test_supervisor_register_model_resets_client_is_builtin():
    supervisor = _DummySupervisor()
    await supervisor.register_model("LLM", _custom_llm_json(), persist=False)
    assert supervisor.registered_spec is not None
    assert supervisor.registered_spec.is_builtin is False


@pytest.mark.asyncio
async def test_worker_register_model_resets_client_is_builtin():
    worker = _DummyWorker()
    await worker.register_model("LLM", _custom_llm_json(), persist=False)
    assert worker.registered_spec is not None
    assert worker.registered_spec.is_builtin is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "actor_cls, service_address",
    [
        (_DummySupervisor, None),
        (_DummySupervisor, "public-supervisor"),
        (_DummyWorker, None),
    ],
)
async def test_custom_registration_tags_versions_for_legacy_tracker(
    actor_cls, service_address
):
    actor = actor_cls()
    actor.address = "node"
    actor._service_address = service_address
    recorded = []

    # Match the tracker RPC signature from before cache metadata was added.
    async def record_model_version(versions, address):
        recorded.append((versions, address))

    actor._cache_tracker_ref = SimpleNamespace(
        record_model_version=record_model_version
    )
    schema, register, unregister, _ = actor._custom_register_type_to_cls["LLM"]
    actor._custom_register_type_to_cls["LLM"] = (
        schema,
        register,
        unregister,
        lambda spec: {
            spec.model_name: [
                {
                    "model_version": "custom",
                    "cache_status": False,
                    "model_file_location": None,
                }
            ]
        },
    )
    await actor.register_model("LLM", _custom_llm_json(), persist=False)
    assert len(recorded) == 1
    versions, address = recorded[0]
    assert address == (service_address or "node")
    assert versions["test_is_builtin_llm"][0]["model_type"] == "LLM"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name, model_hub",
    [
        ("speech_campplus_sv_zh-cn_16k-common", "modelscope"),
        ("speech_campplus_sv_zh_en_16k-common_advanced", "modelscope"),
        ("whisper-tiny", "huggingface"),
    ],
)
async def test_worker_get_builtin_audio_registration(model_name: str, model_hub: str):
    worker = WorkerActor.__new__(WorkerActor)
    registration = await worker.get_model_registration("audio", model_name)

    assert registration is not None
    assert registration.model_name == model_name
    assert registration.model_hub == model_hub


@pytest.mark.asyncio
async def test_worker_listed_builtin_audio_registrations_can_be_described():
    from ...model.audio import BUILTIN_AUDIO_MODELS

    worker = WorkerActor.__new__(WorkerActor)
    registrations = await worker.list_model_registrations("audio")
    builtin_names = {
        registration["model_name"]
        for registration in registrations
        if registration["is_builtin"]
    }
    assert builtin_names == set(BUILTIN_AUDIO_MODELS)
    for model_name in sorted(builtin_names):
        registration = await worker.get_model_registration("audio", model_name)
        assert registration is not None, model_name
        assert registration.model_name == model_name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suffix", "quantizations"),
    [
        ("GGUF", ("Q4_0", "Q6_K", "Q8_0")),
        ("Native", ("BF16", "FP8-E4M3FN-W8A8", "INT8-ConvRot-W8A8")),
    ],
)
async def test_image_catalog_preserves_quantization_cache_status(
    monkeypatch, suffix, quantizations
):
    import json

    from ...api.restful_api import RESTfulAPI
    from ...model import image
    from ...model.image.cache_manager import ImageCacheManager

    model_name = f"SenseNova-U1.6-8B-MoT-{suffix}"
    cached_quantization = quantizations[1]
    families = image.BUILTIN_IMAGE_MODELS[model_name]
    monkeypatch.setattr(image, "BUILTIN_IMAGE_MODELS", {model_name: families})
    monkeypatch.setattr("xinference.model.image.custom.get_user_defined_images", list)
    worker = WorkerActor.__new__(WorkerActor)

    monkeypatch.setattr(ImageCacheManager, "get_cache_status", lambda self: False)
    uncached = await worker.list_model_registrations("image", detailed=True)
    monkeypatch.setattr(
        ImageCacheManager,
        "get_cache_status",
        lambda self: self._model_family.quantization == cached_quantization,
    )
    partially_cached = await worker.list_model_registrations("image", detailed=True)
    supervisor = SupervisorActor.__new__(SupervisorActor)
    supervisor._worker_address_to_worker = {
        "first": SimpleNamespace(
            list_model_registrations=AsyncMock(return_value=uncached)
        ),
        "second": SimpleNamespace(
            list_model_registrations=AsyncMock(return_value=partially_cached)
        ),
    }
    api = SimpleNamespace(_get_supervisor_ref=AsyncMock(return_value=supervisor))
    response = await RESTfulAPI.list_model_registrations(api, "image", detailed=True)

    (registration,) = json.loads(response.body)
    assert registration["model_name"] == model_name
    assert set(registration["download_hubs"]) == {"huggingface", "modelscope"}
    specs = registration["model_specs"]
    assert len(specs) == 6
    assert {
        (spec["model_hub"], spec["model_format"], spec["quantization"]): spec[
            "cache_status"
        ]
        for spec in specs
    } == {
        (hub, "pytorch", quant): quant == cached_quantization
        for hub in ("huggingface", "modelscope")
        for quant in quantizations
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type", ["LLM", "embedding", "rerank", "image", "audio", "flexible"]
)
@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("is_builtin", [None, False, True])
async def test_worker_registration_filter(
    monkeypatch, model_type, detailed, is_builtin
):
    import importlib
    from unittest.mock import Mock

    module = importlib.import_module(f"xinference.model.{model_type.lower()}")
    custom_module = (
        module
        if model_type == "LLM"
        else importlib.import_module(f"{module.__name__}.custom")
    )
    names = {
        "LLM": ("BUILTIN_LLM_FAMILIES", "get_user_defined_llm_families"),
        "embedding": ("BUILTIN_EMBEDDING_MODELS", "get_user_defined_embeddings"),
        "rerank": ("BUILTIN_RERANK_MODELS", "get_user_defined_reranks"),
        "image": ("BUILTIN_IMAGE_MODELS", "get_user_defined_images"),
        "audio": ("BUILTIN_AUDIO_MODELS", "get_user_defined_audios"),
        "flexible": (None, "get_flexible_models"),
    }
    builtin_attr, custom_attr = names[model_type]

    def registration(name):
        return SimpleNamespace(
            model_name=name,
            model_hub="huggingface",
            model_id=name,
            model_format="pytorch",
            engine="transformers",
            quantization="none",
            cache_name=name,
            dict=Mock(return_value={"model_name": name, "model_description": name}),
        )

    builtin, custom = registration("builtin"), registration("custom")
    if builtin_attr:
        monkeypatch.setattr(
            module,
            builtin_attr,
            [builtin] if model_type == "LLM" else {"builtin": [builtin]},
        )
    monkeypatch.setattr(custom_module, custom_attr, lambda: [custom])
    if is_builtin is False:
        builtin.dict.side_effect = AssertionError("Excluded builtin detail calculated")
    if is_builtin is True:
        custom.dict.side_effect = AssertionError("Excluded custom detail calculated")
    specs = [{"model_format": "pytorch", "cache_status": False}]
    worker = WorkerActor.__new__(WorkerActor)
    worker._get_spec_dicts_with_cache_status = Mock(
        return_value=(specs, ["huggingface"])
    )
    if model_type == "image":
        monkeypatch.setattr(
            "xinference.model.image.core.get_image_registration_specs", lambda _: specs
        )
    if model_type == "audio":
        monkeypatch.setattr("xinference.model.cache_manager.CacheManager", Mock())
    rows = await worker.list_model_registrations(
        model_type, detailed, is_builtin=is_builtin
    )
    expected = []
    if builtin_attr and is_builtin is not False:
        expected.append("builtin")
    if is_builtin is not True:
        expected.append("custom")
    assert [row["model_name"] for row in rows] == expected
    assert all(is_builtin is None or row["is_builtin"] is is_builtin for row in rows)
    if detailed:
        assert all(row["model_description"] == row["model_name"] for row in rows)
    else:
        builtin.dict.assert_not_called()
        custom.dict.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_builtin", [None, False, True])
async def test_registration_filter_forwarding(is_builtin):
    import json

    from ...api.restful_api import RESTfulAPI

    worker = SimpleNamespace(list_model_registrations=AsyncMock(return_value=[]))
    supervisor = SimpleNamespace(_worker_address_to_worker={"worker": worker})
    supervisor.list_model_registrations = (
        lambda *args, **kwargs: SupervisorActor.list_model_registrations(
            supervisor, *args, **kwargs
        )
    )
    api = SimpleNamespace(_get_supervisor_ref=AsyncMock(return_value=supervisor))
    response = await RESTfulAPI.list_model_registrations(
        api, "LLM", detailed=True, is_builtin=is_builtin
    )
    assert json.loads(response.body) == []
    kwargs = {"is_builtin": is_builtin} if is_builtin is not None else {}
    worker.list_model_registrations.assert_awaited_once_with(
        "LLM", detailed=True, **kwargs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["api", "supervisor"])
@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("is_builtin", [None, False, True])
async def test_registration_filter_legacy_peer(boundary, detailed, is_builtin):
    import json

    from ...api.restful_api import RESTfulAPI

    calls = []
    rows = [{"model_name": "same-name", "is_builtin": flag} for flag in [True, False]]

    class LegacyPeer:
        async def list_model_registrations(self, model_type, detailed=False):
            calls.append((model_type, detailed))
            return rows

    peer = LegacyPeer()
    if boundary == "api":
        api = SimpleNamespace(_get_supervisor_ref=AsyncMock(return_value=peer))
        response = await RESTfulAPI.list_model_registrations(
            api, "LLM", detailed=detailed, is_builtin=is_builtin
        )
        result = json.loads(response.body)
        # REST deduplicates only after filtering, including same-name entries.
        expected = [rows[1] if is_builtin is False else rows[0]]
    else:
        supervisor = SimpleNamespace(_worker_address_to_worker={"old": peer})
        result = await SupervisorActor.list_model_registrations(
            supervisor, "LLM", detailed=detailed, is_builtin=is_builtin
        )
        expected = [
            row for row in rows if is_builtin is None or row["is_builtin"] is is_builtin
        ]
    assert result == expected
    assert calls == [("LLM", detailed)]


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["api", "supervisor"])
@pytest.mark.parametrize(
    "error", [TypeError("catalog details failed"), ValueError("bad model")]
)
async def test_registration_filter_does_not_retry_catalog_errors(boundary, error):
    from fastapi import HTTPException

    from ...api.restful_api import RESTfulAPI

    peer = SimpleNamespace(list_model_registrations=AsyncMock(side_effect=error))
    if boundary == "api":
        api = SimpleNamespace(_get_supervisor_ref=AsyncMock(return_value=peer))
        with pytest.raises(HTTPException) as exc:
            await RESTfulAPI.list_model_registrations(
                api, "LLM", detailed=True, is_builtin=False
            )
        assert exc.value.status_code == (400 if isinstance(error, ValueError) else 500)
    else:
        supervisor = SimpleNamespace(_worker_address_to_worker={"new": peer})
        with pytest.raises(type(error), match=str(error)):
            await SupervisorActor.list_model_registrations(
                supervisor, "LLM", detailed=True, is_builtin=False
            )
    assert peer.list_model_registrations.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("is_builtin", [None, False, True])
async def test_decision_registration_filter(monkeypatch, detailed, is_builtin):
    from unittest.mock import Mock

    from ...model.decision import core, custom

    families = []
    for flag, name in [(True, "builtin"), (False, "custom")]:
        row = {
            "model_name": name,
            "is_builtin": flag,
            "model_specs": [{"cache_status": False}],
        }
        families.append(
            SimpleNamespace(
                model_name=name, is_builtin=flag, registration=Mock(return_value=row)
            )
        )
    builtin, user = families
    monkeypatch.setattr(core, "BUILTIN_DECISION_MODELS", {"builtin": [builtin]})
    monkeypatch.setattr(custom.registry, "get_custom_models", lambda: [user])
    worker = WorkerActor.__new__(WorkerActor)
    rows = await worker.list_model_registrations(
        "decision", detailed=detailed, is_builtin=is_builtin
    )
    expected = [
        family
        for family in families
        if is_builtin is None or family.is_builtin is is_builtin
    ]
    assert [row["model_name"] for row in rows] == [
        family.model_name for family in expected
    ]
    for family in families:
        if detailed and family in expected:
            family.registration.assert_called_once_with()
        else:
            family.registration.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("detailed", [False, True])
async def test_refreshed_decision_stays_in_builtin_catalog(monkeypatch, detailed):
    from ...model.decision import core, custom
    from ...model.utils import apply_github_catalog

    name = "d3-flash"
    bundled = {name: core.BUILTIN_DECISION_MODELS[name]}
    refreshed = bundled[name][0].copy(update={"model_description": "Updated"})
    catalog = apply_github_catalog(
        bundled, {name: [refreshed]}, bundled, complete=False
    )
    monkeypatch.setattr(core, "BUILTIN_DECISION_MODELS", catalog)
    monkeypatch.setattr(custom.registry, "get_custom_models", list)

    worker = WorkerActor.__new__(WorkerActor)
    rows = await worker.list_model_registrations("decision", detailed=detailed)
    assert [(row["model_name"], row["is_builtin"]) for row in rows] == [(name, True)]
    if detailed:
        assert rows[0]["model_description"] == "Updated"
    builtin_rows = await worker.list_model_registrations(
        "decision", detailed=detailed, is_builtin=True
    )
    custom_rows = await worker.list_model_registrations(
        "decision", detailed=detailed, is_builtin=False
    )
    assert builtin_rows == rows
    assert custom_rows == []
    assert refreshed.is_builtin is False


@pytest.mark.parametrize("selector", [None, "true", "false", "invalid"])
def test_registration_filter_query_parameter(selector):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from ...api.restful_api import RESTfulAPI

    rows = [
        {"model_name": "builtin", "is_builtin": True},
        {"model_name": "custom", "is_builtin": False},
    ]
    flag = None if selector is None else selector == "true"
    expected = [row for row in rows if flag is None or row["is_builtin"] is flag]
    supervisor = SimpleNamespace(
        list_model_registrations=AsyncMock(return_value=expected)
    )
    api = object.__new__(RESTfulAPI)
    api._get_supervisor_ref = AsyncMock(return_value=supervisor)
    app = FastAPI()
    app.get("/v1/model_registrations/{model_type}")(api.list_model_registrations)
    url = "/v1/model_registrations/LLM?detailed=true"
    if selector is not None:
        url += f"&is_builtin={selector}"
    with TestClient(app) as client:
        response = client.get(url)
    if selector == "invalid":
        assert response.status_code == 422
        supervisor.list_model_registrations.assert_not_awaited()
        return
    assert response.status_code == 200
    assert response.json() == expected
    kwargs = {} if selector is None else {"is_builtin": flag}
    supervisor.list_model_registrations.assert_awaited_once_with(
        "LLM", detailed=True, **kwargs
    )
