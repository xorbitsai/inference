# CI: linux
from pathlib import Path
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


def test_persisted_decision_cache_survives_restart(monkeypatch, tmp_path):
    import json
    import os
    import shutil
    from contextlib import contextmanager

    import httpx

    from xinference.conftest import _setup_cluster

    home = tmp_path / "home"
    monkeypatch.setenv("XINFERENCE_HOME", str(home))
    monkeypatch.setenv("XINFERENCE_AUTH_ADVANCED", "false")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    family = _custom_decision_row()
    family["model_specs"][0]["model_uri"] = str(source)
    name = family["model_name"] = "bge-small-en-v1.5"

    cache_dir = home / "cache" / "v2"
    builtin_path = cache_dir / "d3-edge--pytorch--none"
    builtin_path.mkdir(parents=True)
    (builtin_path / "config.json").write_text("{}", encoding="utf-8")
    builtin_entry = ("decision", builtin_path.name, builtin_path)
    embedding_path = cache_dir / f"{name}-pytorch-none"
    embedding_path.mkdir()
    (embedding_path / "config.json").write_text("{}", encoding="utf-8")
    embedding_version = f"{name}--512--384--pytorch--none"
    embedding_entry = ("embedding", embedding_version, embedding_path)
    embedding_versions = [("embedding", embedding_version, True)]

    cache_url = "/v1/cache/models"
    registration_url = "/v1/model_registrations/decision"
    cluster = contextmanager(_setup_cluster)

    def version_statuses(client, model_type, model_name):
        response = client.get(f"/v1/models/{model_type}/{model_name}/versions")
        return sorted(
            (row["model_type"], row["model_version"], row["cache_status"])
            for row in response.raise_for_status().json()
        )

    def listing(client, model_name):
        response = client.get(cache_url, params={"model_name": model_name})
        rows = response.raise_for_status().json()["list"]
        return sorted(
            (row["model_type"], row["model_version"], Path(row["path"])) for row in rows
        )

    with (
        cluster(use_test_pool=False) as (endpoint, _),
        httpx.Client(base_url=endpoint, timeout=60) as client,
    ):
        client.post(
            registration_url, json={"model": json.dumps(family), "persist": True}
        ).raise_for_status()
        registered = version_statuses(client, "decision", name)
        ids = [version for _, version, _ in registered]
        assert len(ids) == len(set(ids)) == 2
        assert registered == [("decision", version, False) for version in ids]
        entries = [
            ("decision", version, cache_dir / version.replace(".", "_"))
            for version in ids
        ]
        if os.name == "nt":
            # Exercise ordinary cache directories without requiring symlink privileges.
            for _, _, path in entries:
                shutil.copytree(source, path)
        for hub in ("huggingface", "modelscope"):
            client.post(
                cache_url,
                json={
                    "model_name": name,
                    "model_type": "decision",
                    "model_engine": "vLLM",
                    "download_hub": hub,
                },
            ).raise_for_status()
        assert listing(client, name) == [*entries, embedding_entry]
        assert all((path / "config.json").is_file() for _, _, path in entries)

    with (
        cluster(use_test_pool=False) as (endpoint, _),
        httpx.Client(base_url=endpoint, timeout=60) as client,
    ):
        restored = client.get(f"{registration_url}/{name}").raise_for_status().json()
        assert restored["model_name"] == name
        assert version_statuses(client, "decision", name) == [
            (kind, version, True) for kind, version, _ in entries
        ]
        assert version_statuses(client, "embedding", name) == embedding_versions
        assert [
            row for row in version_statuses(client, "decision", "d3-edge") if row[2]
        ] == [("decision", builtin_path.name, True)]
        assert listing(client, "d3-edge") == [builtin_entry]
        assert listing(client, name) == [*entries, embedding_entry]
        for _, version, path in [builtin_entry, *entries]:
            removed = client.delete(cache_url, params={"model_version": version})
            assert removed.raise_for_status().json()["result"] is True
            assert not os.path.lexists(path)
        assert listing(client, name) == [embedding_entry]
        assert (source / "config.json").is_file()

        client.delete(f"{registration_url}/{name}").raise_for_status()
        assert version_statuses(client, "decision", name) == []
        assert version_statuses(client, "embedding", name) == embedding_versions
        assert listing(client, name) == [embedding_entry]
        assert (embedding_path / "config.json").is_file()


def test_decision_inventory_keeps_both_families_after_catalog_refresh(monkeypatch):
    import json

    from xinference.model import decision

    row = _custom_decision_row()
    name = row["model_name"]
    custom = CustomDecisionFamily.parse_raw(json.dumps(row))
    monkeypatch.setattr(registry, "families", {})
    registry.register(custom, persist=False)

    catalog = {}
    decision.load_model_family_from_json([row], catalog)
    monkeypatch.setitem(decision.BUILTIN_DECISION_MODELS, name, catalog[name])

    versions = decision.get_decision_model_descriptions()[name]
    specs = [*catalog[name][0].model_specs, *custom.model_specs]
    assert [version["model_version"] for version in versions] == [
        spec.cache_name for spec in specs
    ]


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


@pytest.mark.parametrize(
    "model_name,model_format,model_engine,expected_format,expected_engine",
    [
        ("d3-edge", "pytorch", None, "pytorch", None),
        ("d3-edge", "PyTorch", None, "pytorch", None),
        ("d3-edge", "PYTORCH", "vllm", "pytorch", "vLLM"),
        ("clef-flash", "GGUF", None, "gguf", "llama.cpp"),
        ("clef-flash", "Mlx", "MLX", "mlx", "MLX"),
    ],
)
def test_decision_model_format_is_case_insensitive(
    model_name, model_format, model_engine, expected_format, expected_engine
):
    spec = match_decision_spec(model_name, model_engine, model_format)
    assert spec.model_format == expected_format
    if expected_engine is not None:
        assert spec.model_engine == expected_engine


@pytest.mark.parametrize("model_format", ["not-a-format", "ggufv2"])
def test_decision_unknown_model_format_is_still_rejected(model_format):
    with pytest.raises(ValueError, match="no matching engine, format"):
        match_decision_spec("d3-edge", None, model_format)
