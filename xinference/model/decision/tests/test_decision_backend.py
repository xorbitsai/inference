# CI: linux
import asyncio
from types import SimpleNamespace

import pytest

from xinference.core.worker import WorkerActor
from xinference.model.custom import RegistryManager
from xinference.model.decision.core import match_decision_spec
from xinference.model.decision.custom import CustomDecisionFamily, registry
from xinference.model.llm.decision import DecisionRequest, run_decision


@pytest.mark.asyncio
async def test_custom_decision_registration_and_lookup(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(registry, "families", {})
    monkeypatch.setattr(
        "xinference.model.decision.custom._registration_directory", lambda: tmp_path
    )
    row = {
        "version": 1,
        "model_name": "dedicated",
        "model_description": "Test model",
        "model_ability": ["decision"],
        "model_size_in_billions": 1,
        "model_specs": [
            {
                "model_format": "pytorch",
                "quantization": "none",
                "engines": ["vLLM"],
                "model_src": {
                    "huggingface": {"model_id": "owner/model"},
                    "modelscope": {"model_id": "mirror/model"},
                },
            }
        ],
    }
    family = CustomDecisionFamily.parse_raw(json.dumps(row))
    assert RegistryManager.get_registry("decision") is registry
    registry.register(family, persist=True)
    worker = SimpleNamespace()
    assert (
        await WorkerActor.get_model_registration(worker, "decision", "dedicated")
        == family
    )
    rows = await WorkerActor.list_model_registrations(worker, "decision", False)
    assert {"model_name": "dedicated", "is_builtin": False} in rows
    hf = match_decision_spec("dedicated", "vLLM", download_hub="huggingface")
    mirror = match_decision_spec("dedicated", "vLLM", download_hub="modelscope")
    assert (hf.model_id, mirror.model_id) == ("owner/model", "mirror/model")
    assert hf.cache_name != mirror.cache_name
    registry.unregister("dedicated", remove_file=False)
    from xinference.model.decision.custom import install_custom_decision

    install_custom_decision()
    assert match_decision_spec("dedicated").model_id == "owner/model"
    registry.unregister("dedicated")
    assert not list(tmp_path.glob("*.json"))
    with pytest.raises(ValueError, match="not registered"):
        match_decision_spec("dedicated")


def test_decision_media_must_be_inline():
    with pytest.raises(ValueError, match="inline base64 data URLs"):
        DecisionRequest(
            model="dedicated",
            questions={
                "document": {"type": "noul", "instructions": "Is it a receipt?"}
            },
            images=["https://example.com/photo.jpg"],
        )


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


def test_decision_cleanup_uses_snapshot_after_unregister():
    repositories = [{"model_hub": "modelscope", "model_id": "former/repo"}]
    payload = {
        "model_type": "decision",
        "model_name": "no-longer-registered",
        "download_hub": "modelscope",
        "_download_repositories": repositories,
    }
    assert WorkerActor._resolve_model_download_repositories(payload) == repositories
