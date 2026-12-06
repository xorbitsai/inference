# CI: linux
from types import SimpleNamespace

import pytest

from xinference.core.worker import WorkerActor
from xinference.model.custom import RegistryManager
from xinference.model.decision.core import match_decision_spec
from xinference.model.decision.custom import CustomDecisionFamily, registry
from xinference.model.llm.decision import DecisionRequest


def _custom_decision_row():
    return {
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


@pytest.mark.asyncio
async def test_custom_decision_registration_and_lookup(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(registry, "families", {})
    monkeypatch.setattr(
        "xinference.model.decision.custom._registration_directory", lambda: tmp_path
    )
    row = _custom_decision_row()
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
    assert (
        match_decision_spec("dedicated", "vLLM", download_hub="huggingface").model_id
        == "owner/model"
    )
    registry.unregister("dedicated")
    assert not list(tmp_path.glob("*.json"))
    with pytest.raises(ValueError, match="not registered"):
        match_decision_spec("dedicated")


def test_llm_decision_request_contract():
    question = {"type": "choice", "instructions": "Choose a team"}
    payload = {
        "model": "qwen",
        "state": {},
        "questions": {"team": {**question, "criteria": ["billing", "shipping"]}},
    }
    assert DecisionRequest(**payload).questions["team"].criteria == {
        "billing": None,
        "shipping": None,
    }
    with pytest.raises(ValueError, match="Extra inputs"):
        DecisionRequest(**payload, images=["data:image/png;base64,AAAA"])
    for count in (1, 27):
        with pytest.raises(ValueError, match="2 to 26 options"):
            DecisionRequest(
                model="qwen",
                state={},
                questions={
                    "team": {**question, "criteria": list(map(str, range(count)))}
                },
            )


def test_modelscope_rejects_huggingface_only_format():
    with pytest.raises(ValueError, match="no matching engine"):
        match_decision_spec(
            "clef-flash", model_format="gguf", download_hub="modelscope"
        )


def test_decision_cleanup_uses_snapshot_after_unregister():
    repositories = [{"model_hub": "modelscope", "model_id": "former/repo"}]
    payload = {
        "model_type": "decision",
        "model_name": "no-longer-registered",
        "download_hub": "modelscope",
        "_download_repositories": repositories,
    }
    assert WorkerActor._resolve_model_download_repositories(payload) == repositories


def test_custom_decision_cache_identity_after_reregistration(monkeypatch, tmp_path):
    import json

    from xinference.model.cache_manager import CacheManager

    monkeypatch.setattr(registry, "families", {})
    monkeypatch.setattr("xinference.constants.XINFERENCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "xinference.model.decision.custom._registration_directory", lambda: tmp_path
    )
    row = _custom_decision_row()
    registry.register(CustomDecisionFamily.parse_raw(json.dumps(row)), persist=True)
    old = CacheManager(
        match_decision_spec("dedicated", "vLLM", download_hub="huggingface")
    )
    from pathlib import Path

    Path(old.get_cache_dir()).mkdir(parents=True)
    assert old.get_cache_status()
    registry.unregister("dedicated")
    row["model_specs"][0]["model_src"]["huggingface"]["model_id"] = "owner/new-model"
    registry.register(CustomDecisionFamily.parse_raw(json.dumps(row)), persist=True)
    spec = match_decision_spec("dedicated", "vLLM", download_hub="huggingface")
    assert spec.model_id == "owner/new-model"
    assert not CacheManager(spec).get_cache_status()


@pytest.mark.asyncio
async def test_non_persisted_decision_handoff_and_rollback(monkeypatch):
    import json

    from xinference.core.worker_handoff import CustomModelState

    monkeypatch.setattr(registry, "families", {})
    worker = SimpleNamespace(
        _custom_register_type_to_cls={
            "decision": (
                CustomDecisionFamily,
                registry.register,
                registry.unregister,
                None,
            )
        }
    )
    registry.register(
        CustomDecisionFamily.parse_raw(json.dumps(_custom_decision_row())), False
    )
    snapshot = CustomModelState.capture(worker)
    registry.unregister("dedicated", remove_file=False)
    CustomModelState.restore(worker, snapshot)
    assert await WorkerActor.get_model_registration(worker, "decision", "dedicated")
    rows = await WorkerActor.list_model_registrations(worker, "decision", False)
    assert {"model_name": "dedicated", "is_builtin": False} in rows
    assert match_decision_spec("dedicated", "vLLM").model_id == "owner/model"

    invalid = json.loads(snapshot["decision"]["dedicated"])
    invalid["model_specs"][0]["engines"] = ["unsupported"]
    with pytest.raises(ValueError, match="Invalid Decision model specification"):
        CustomModelState.restore(
            worker, {"decision": {"dedicated": json.dumps(invalid)}}, replace=True
        )
    assert CustomModelState.capture(worker) == snapshot


def test_get_decision_model_descriptions_includes_custom(monkeypatch, tmp_path):
    """Custom decision models appear in get_decision_model_descriptions."""
    import json

    from xinference.model.decision import get_decision_model_descriptions

    monkeypatch.setattr(registry, "families", {})
    monkeypatch.setattr(
        "xinference.model.decision.custom._registration_directory", lambda: tmp_path
    )
    row = _custom_decision_row()
    family = CustomDecisionFamily.parse_raw(json.dumps(row))
    registry.register(family, persist=True)

    descriptions = get_decision_model_descriptions()
    assert "dedicated" in descriptions
    assert descriptions["dedicated"][0]["model_name"] == "dedicated"

    # After unregistering, the custom model disappears
    registry.unregister("dedicated", remove_file=False)
    descriptions = get_decision_model_descriptions()
    assert "dedicated" not in descriptions
