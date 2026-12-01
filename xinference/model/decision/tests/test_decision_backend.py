# CI: linux
import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from xinference.core.worker import WorkerActor
from xinference.model.core import create_model_instance
from xinference.model.custom import RegistryManager
from xinference.model.decision import DecisionModelSpec, registry
from xinference.model.decision.core import NativeDecisionError
from xinference.model.llm.decision import DecisionRequest, run_decision


@pytest.mark.parametrize("model_id", ["Cloudflare/clef-flash", "vllm-sr/d3-lite"])
def test_native_decision_registration_and_dispatch(tmp_path, monkeypatch, model_id):
    monkeypatch.setattr(registry, "models", [])
    spec = DecisionModelSpec(model_name="dedicated", model_id=model_id)
    registry.register(spec, persist=False)
    questions = {"urgent": {"type": "noul", "instructions": "Is it urgent?"}}
    assert RegistryManager.get_registry("decision") is registry

    async def exercise():
        worker = SimpleNamespace()
        assert (
            await WorkerActor.get_model_registration(worker, "decision", "dedicated")
            == spec
        )
        registrations = await WorkerActor.list_model_registrations(
            worker, "decision", False
        )
        assert {"model_name": "dedicated", "is_builtin": False} in registrations
        assert {"model_name": "clef-flash", "is_builtin": True} in registrations
        builtin = await WorkerActor.get_model_registration(
            worker, "decision", "d3-lite"
        )
        assert builtin.model_id == "vllm-sr/d3-lite"
        detailed = await WorkerActor.list_model_registrations(worker, "decision", True)
        assert (
            next(row for row in detailed if row["model_name"] == "dedicated")[
                "model_id"
            ]
            == model_id
        )
        with pytest.raises(ValueError, match="conflicts"):
            registry.register(
                DecisionModelSpec(model_name="d3-lite", model_id=model_id),
                persist=False,
            )

        model = create_model_instance(
            "replica", "decision", "dedicated", "vLLM", model_path=str(tmp_path)
        )
        assert model.model_family.to_description()["model_type"] == "decision"
        assert await WorkerActor._get_model_ability(worker, model, "decision") == [
            "decision"
        ]

        app = FastAPI()

        @app.post("/v1/systemone")
        async def systemone(request: Request):
            body = await request.json()
            assert body["model"] == "replica"
            assert body["questions"]["urgent"]["type"] == "noul"
            assert body["images"] == ["data:image/png;base64,AAAA"]
            if body["state"] == "invalid":
                return JSONResponse(
                    {"error": {"message": "Unsupported image"}}, status_code=400
                )
            return {
                "id": "upstream-id",
                "model": "replica",
                "answers": {"urgent": {"type": "noul", "noul": 0.9}},
            }

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://vllm"
        ) as client:
            model._client = client
            payload = DecisionRequest(
                model="public",
                state="A receipt",
                questions=questions,
                images=["data:image/png;base64,AAAA"],
            ).model_dump()
            response = await model.async_decision(payload, request_id="xinference-id")
            assert response == {
                "id": "xinference-id",
                "model": "public",
                "answers": {"urgent": {"type": "noul", "noul": 0.9}},
            }
            with pytest.raises(NativeDecisionError, match="Unsupported image") as exc:
                await model.async_decision(dict(payload, state="invalid"), "bad")
            assert exc.value.status_code == 400

        registry.unregister("dedicated", remove_file=False)
        assert registry.find_model("dedicated") is None

    asyncio.run(exercise())


def test_decision_media_must_be_inline():
    with pytest.raises(ValueError, match="inline base64 data URLs"):
        DecisionRequest(
            model="dedicated",
            questions={
                "document": {"type": "noul", "instructions": "Is it a receipt?"}
            },
            images=["https://example.com/photo.jpg"],
        )


def test_decision_cache_identity_follows_resolved_checkpoint():
    spec = DecisionModelSpec(
        model_name="dedicated",
        model_id="owner/model",
        model_revision="original",
        model_src={
            "huggingface": {"model_id": "owner/model"},
            "modelscope": {"model_id": "mirror/model", "model_revision": "stable"},
        },
    )
    hf = spec.for_download_hub(None)
    mirror = spec.for_download_hub("modelscope")
    assert hf.model_revision == "original"
    assert (mirror.model_id, mirror.model_revision) == ("mirror/model", "stable")
    rebuilt = hf.copy(update={"model_revision": "new"})
    relocated = hf.copy(update={"model_id": "other/model"})
    assert len({item.cache_name for item in (hf, mirror, rebuilt, relocated)}) == 4
    assert hf.cache_name == spec.for_download_hub("huggingface").cache_name


def test_choice_limit_depends_on_decision_backend():
    criteria = {f"option-{i}": None for i in range(255)}
    questions = {
        "team": {
            "type": "choice",
            "instructions": "Choose a team",
            "criteria": criteria,
        }
    }
    request = DecisionRequest(model="d3", questions=questions)
    assert request.model_dump()["questions"]["team"]["criteria"] == criteria
    with pytest.raises(ValueError, match="LLM choice requires 1 to 26"):
        asyncio.run(
            run_decision(
                request,
                None,
                "decision-test",
                lambda *_: pytest.fail("Unexpected inference"),
            )
        )
    criteria["too-many"] = None
    with pytest.raises(ValueError, match="1 to 255"):
        DecisionRequest(model="d3", questions=questions)


def test_decision_cache_tracker_keeps_both_sources():
    from xinference.core.cache_tracker import CacheTrackerActor

    async def exercise():
        tracker = CacheTrackerActor()

        async def record(versions, address):
            tracker.record_model_version(versions, address)

        worker = SimpleNamespace(
            address="worker",
            _cache_tracker_ref=SimpleNamespace(record_model_version=record),
        )
        spec = DecisionModelSpec(model_name="dedicated", model_id="owner/model")
        for hub in ("huggingface", "modelscope"):
            info = spec.for_download_hub(hub).to_version_info()
            info["cache_status"] = True
            await WorkerActor.update_cache_status(worker, spec.model_name, info)
        versions = tracker.get_model_versions(spec.model_name)
        assert len(versions) == 2
        assert len({v["model_file_location"]["worker"] for v in versions}) == 2

    asyncio.run(exercise())


def test_decision_cleanup_uses_recorded_source():
    payload = {"model_type": "decision", "model_name": "d3-edge"}
    assert WorkerActor._resolve_model_download_repositories(
        dict(payload, download_hub="modelscope")
    ) == [
        {"model_hub": "modelscope", "model_id": "vllm-sr/d3-edge", "model_revision": ""}
    ]
    with pytest.raises(ValueError, match="recorded download hub"):
        WorkerActor._resolve_model_download_repositories(
            dict(payload, download_hub="auto")
        )
    assert WorkerActor._resolve_model_download_repositories(
        dict(payload, model_path="/local/checkpoint")
    ) == [{"model_path": "/local/checkpoint"}]


def test_decision_cleanup_protects_legacy_auto_sources():
    payload = {
        "model_type": "decision",
        "model_name": "d3-edge",
        "download_hub": "auto",
    }
    repositories = WorkerActor._resolve_model_download_repositories(
        payload, protect_legacy_sources=True
    )
    assert {item["model_hub"] for item in repositories} == {"huggingface", "modelscope"}
    assert {item["model_id"] for item in repositories} == {"vllm-sr/d3-edge"}


def test_decision_cleanup_uses_snapshot_after_unregister():
    repositories = [{"model_hub": "modelscope", "model_id": "former/repo"}]
    payload = {
        "model_type": "decision",
        "model_name": "no-longer-registered",
        "download_hub": "modelscope",
        "_download_repositories": repositories,
    }
    assert WorkerActor._resolve_model_download_repositories(payload) == repositories


def test_decision_download_rejects_changed_repository(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from xinference.model.cache_manager import CacheManager

    spec = DecisionModelSpec(model_name="changed", model_id="owner/new-model")
    monkeypatch.setattr(registry, "models", [spec])
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(CacheManager, "cache", cache)

    def create(model_id):
        return create_model_instance(
            "replica",
            "decision",
            "changed",
            "vLLM",
            download_hub="modelscope",
            _decision_download_repositories=[
                {"model_hub": "modelscope", "model_id": model_id}
            ],
        )

    with pytest.raises(ValueError, match="changed after the task was created"):
        create("owner/old-model")
    cache.assert_not_called()
    assert create("owner/new-model").model_path == str(tmp_path)
    cache.assert_called_once()


@pytest.mark.parametrize(
    "changes",
    [{"model_revision": "new"}, {"model_uri": "/new/model"}],
)
def test_decision_rejects_changed_checkpoint_identity(monkeypatch, changes):
    from unittest.mock import Mock

    from xinference.model.cache_manager import CacheManager

    registration = DecisionModelSpec(
        model_name="dedicated",
        model_id="owner/model",
        model_revision="old",
        model_uri="/old/model" if "model_uri" in changes else None,
    )
    snapshot = registration.download_identity()
    monkeypatch.setattr(registry, "models", [registration.copy(update=changes)])
    cache = Mock()
    monkeypatch.setattr(CacheManager, "cache", cache)
    with pytest.raises(ValueError, match="checkpoint.*changed"):
        create_model_instance(
            "replica",
            "decision",
            "dedicated",
            "vLLM",
            download_hub="huggingface",
            _decision_download_repositories=[snapshot],
        )
    cache.assert_not_called()
