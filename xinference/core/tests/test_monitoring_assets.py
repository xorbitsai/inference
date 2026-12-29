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

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml  # type: ignore[import-untyped]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _panel_signature(dashboard: Dict[str, Any]) -> Dict[int, List[Dict[str, str]]]:
    signature: Dict[int, List[Dict[str, str]]] = {}
    for panel in dashboard.get("panels", []):
        if panel.get("type") == "row":
            continue
        targets = []
        for target in panel.get("targets", []):
            targets.append(
                {
                    "refId": str(target.get("refId", "")),
                    "expr": str(target.get("expr", "")),
                }
            )
        signature[int(panel["id"])] = targets
    return signature


def _all_filebeat_inputs(config: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    inputs = config.get("filebeat.inputs")
    assert isinstance(inputs, list)
    return inputs


def test_token_router_dashboards_keep_localized_layout_and_promql_in_sync() -> None:
    paths = sorted(
        (_REPO_ROOT / "monitor/dashboard/token-router").glob(
            "xinference-grafana-dashboard-token-router-*.json"
        )
    )
    assert len(paths) == 4

    dashboards = [_load_json(path) for path in paths]
    assert {dashboard.get("uid") for dashboard in dashboards} == {
        "xinference-token-router"
    }

    expected = _panel_signature(dashboards[0])
    assert expected
    for dashboard in dashboards:
        assert _panel_signature(dashboard) == expected
        for targets in _panel_signature(dashboard).values():
            for target in targets:
                assert not target["refId"].startswith("$")
                assert target["refId"]


def test_xl_prefill_panels_match_exported_fields_and_locales() -> None:
    from ..large_prefill import XL_PREFILL_FIELDS

    paths = sorted((_REPO_ROOT / "monitor/dashboard/llm-slo").glob("*.json"))
    signatures = [_panel_signature(_load_json(path)) for path in paths]
    assert len(signatures) == 4
    assert all(signature == signatures[0] for signature in signatures)
    expressions = [
        target["expr"]
        for targets in signatures[0].values()
        for target in targets
        if "xl_prefill_" in target["expr"]
    ]
    assert all("$model_name" in expr for expr in expressions)
    fields = set(re.findall(r"xinference:vllm_xl_prefill_(\w+)", " ".join(expressions)))
    assert {"active", "reselect_redirects", "target_first_outputs"} <= fields
    assert fields == XL_PREFILL_FIELDS.keys()
    # A first scrape of 1 followed by 1 looks like zero activity to increase().
    totals = [t["expr"] for t in signatures[0][410]]
    assert all("increase(" not in expr for expr in totals)
    for field in (
        "started",
        "first_outputs",
        "reselect_redirects",
        "redirect_log_dropped",
    ):
        assert any(f"xinference:vllm_xl_prefill_{field}{{" in expr for expr in totals)
    assert any("xinference:xl_prefill_routing_events" in expr for expr in expressions)
    for expr in expressions:
        if " / " in expr:
            assert "> 0" in expr  # Leave windows without observations empty.


def test_dashboard_panels_apply_the_cluster_variable() -> None:
    # security-audit is left out: its $cluster options come from build_info, the
    # only series there that has a cluster label without a scrape relabel rule.
    for name in (
        "gpu-resources",
        "host-resources",
        "llm-slo",
        "model-load",
        "overview",
    ):
        paths = sorted((_REPO_ROOT / "monitor/dashboard" / name).glob("*.json"))
        assert len(paths) == 4
        for path in paths:
            for targets in _panel_signature(_load_json(path)).values():
                for target in targets:
                    if target["expr"]:
                        assert "$cluster" in target["expr"], (path.name, target)


def test_localized_alert_rules_keep_semantics_in_sync() -> None:
    paths = [
        _REPO_ROOT / "monitor/alert/rules.yml",
        _REPO_ROOT / "monitor/alert/rules-zh-CN.yml",
        _REPO_ROOT / "monitor/alert/rules-ja.yml",
        _REPO_ROOT / "monitor/alert/rules-ko.yml",
    ]

    signatures = []
    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        signature = []
        for group in config["groups"]:
            for rule in group.get("rules", []):
                signature.append(
                    {
                        "alert": rule["alert"],
                        "expr": rule["expr"],
                        "for": rule.get("for", ""),
                        "severity": rule.get("labels", {}).get("severity", ""),
                        "component": rule.get("labels", {}).get("component", ""),
                    }
                )
        signatures.append(signature)

    assert signatures[1:] == [signatures[0]] * 3
    by_name = {item["alert"]: item for item in signatures[0]}
    assert (
        "xinference:token_router_runtime_up == 1"
        in by_name["TokenRouterRuntimeConfigOutOfSync"]["expr"]
    )
    token_router_alerts = {
        name: item for name, item in by_name.items() if name.startswith("TokenRouter")
    }
    assert len(token_router_alerts) == 10
    assert {item["component"] for item in token_router_alerts.values()} == {
        "token-router"
    }


def test_audit_index_template_maps_request_metadata() -> None:
    path = _REPO_ROOT / "monitor/filebeat/es-audit-index-template.json"
    properties = _load_json(path)["template"]["mappings"]["properties"]

    assert properties["request_id"] == {"type": "keyword"}
    assert properties["method"] == {"type": "keyword"}
    assert properties["status_code"] == {"type": "integer"}


def test_filebeat_configs_collect_router_json_logs_without_rotated_archives() -> None:
    paths = sorted((_REPO_ROOT / "monitor/filebeat").glob("filebeat-*.yml"))
    assert len(paths) == 6

    for path in paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        by_log_type = {
            item.get("fields", {}).get("log_type"): item
            for item in _all_filebeat_inputs(config)
        }
        for log_type, expected_path in (
            ("router_agent", "/data/inference/logs/router-agent/router.log*"),
            ("router_runtime", "/data/inference/logs/router-runtime/*/router.log*"),
        ):
            item = by_log_type[log_type]
            assert expected_path in item["paths"]
            assert item.get("exclude_files") == [r"\.gz$"]
            assert item.get("json.keys_under_root") is True


def test_token_router_http_sd_example_uses_authenticated_15_second_refresh() -> None:
    path = _REPO_ROOT / "monitor/metrics/prometheus-token-router-http-sd.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    scrape = config["scrape_configs"][0]
    discovery = scrape["http_sd_configs"][0]

    assert scrape["job_name"] == "xinference-token-router-runtime"
    assert discovery["url"].endswith(
        "/v1/monitor/prometheus/http-sd/token-router-runtimes"
    )
    assert discovery["refresh_interval"] == "15s"
    assert discovery["authorization"] == {
        "type": "Bearer",
        "credentials": "REPLACE_WITH_MONITOR_TOKEN",
    }


def test_alertmanager_inhibition_preserves_router_unavailable() -> None:
    path = _REPO_ROOT / "monitor/alert/alertmanager-inhibition.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = config["inhibit_rules"]
    assert rules

    for rule in rules:
        targets = " ".join(rule.get("target_matchers", []))
        assert "TokenRouterUnavailable" not in targets

    agent_rule = next(
        rule
        for rule in rules
        if 'alertname="TokenRouterAgentOffline"' in rule.get("source_matchers", [])
    )
    assert agent_rule["equal"] == ["node_id"]


def test_compose_provisions_all_dashboard_locales(tmp_path, monkeypatch):
    from xinference.core.monitor_config_store import MonitorConfigStore
    from xinference.deploy.docker.monitoring.provision import provision

    monkeypatch.setenv("XINFERENCE_GRAFANA_BUNDLED", "1")
    monkeypatch.setenv("XINFERENCE_GRAFANA_URL", "/grafana")
    store = MonitorConfigStore(str(tmp_path / "monitor.db"))
    dashboards = store.get_dashboards()
    assert set(store.get_configured_dashboard_keys()) == set(dashboards)

    destination = tmp_path / "config"
    source = _REPO_ROOT / "monitor"
    for language in ("en", "zh-CN", "ja", "ko"):
        provision(source, destination, language)
        rules = "rules.yml" if language == "en" else f"rules-{language}.yml"
        assert (destination / "rules.yml").read_bytes() == (
            source / "alert" / rules
        ).read_bytes()
        assert len(list((destination / "dashboards").glob("*.json"))) == 4 * len(
            dashboards
        )

    rendered = [
        _load_json(path) for path in (destination / "dashboards").glob("*.json")
    ]
    assert len({item["title"] for item in rendered}) == len(rendered)
    by_uid = {item["uid"]: item for item in rendered}
    for uid in dashboards.values():
        for suffix in ("", "-zh-CN", "-ja", "-ko"):
            item = by_uid[uid + suffix]
            assert not item["links"]
            assert item["timepicker"]["hidden"] is True
            assert item["refresh"] == ""
            if uid == "xinference-overview":
                panels = {p["id"]: p for p in item["panels"]}
                for panel_id in (3, 122, 123, 401):
                    assert panels[panel_id]["targets"][0]["expr"].endswith(
                        'or on() (0 * max(xinference:workers_total{cluster=~"$cluster"}))'
                    )
            for variable in item["templating"]["list"]:
                if variable.get("hide") == 2:
                    assert variable["skipUrlSync"] is True
            assert _panel_signature(item) == _panel_signature(by_uid[uid])
            for panel in item["panels"]:
                assert panel["gridPos"]["y"] >= 0
                if panel["type"] != "row":
                    assert panel["targets"]
                    for target in panel["targets"]:
                        assert "DCGM_FI_" not in target["expr"]
                        assert "node_cpu_seconds_total" not in target["expr"]
    assert by_uid["xinference-overview"]["title"] == "Cluster Overview"
    assert by_uid["xinference-overview-zh-CN"]["title"] == "集群概览"
    assert by_uid["xinference-overview-ja"]["title"] == "クラスター概要"
    assert by_uid["xinference-overview-ko"]["title"] == "클러스터 개요"

    store.update({"grafana_url": "https://external.example"})
    assert store.get_configured_dashboard_keys() == ["overview"]
    store.update({"grafana_url": "/grafana", "dashboard_overview": "custom"})
    assert store.get_configured_dashboard_keys() == ["overview"]
    store.reset()
    assert set(store.get_configured_dashboard_keys()) == set(dashboards)


def test_compose_monitoring_targets_are_private_and_match_launch_commands():
    root = _REPO_ROOT / "xinference/deploy/docker"
    base = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assistant = yaml.safe_load(
        (root / "docker-compose.assistant.yml").read_text(encoding="utf-8")
    )
    services = base["services"]
    assert base["networks"]["monitoring"]["internal"]
    for name in ("prometheus", "grafana"):
        assert services[name]["networks"] == ["monitoring"]
        assert "ports" not in services[name]
        assert "profiles" not in services[name]
    xinference = services["xinference"]
    assert "monitoring" in xinference["networks"]
    assert xinference["environment"]["XINFERENCE_GRAFANA_URL"] == "/grafana"
    assert xinference["environment"]["XINFERENCE_GRAFANA_BUNDLED"] == "1"
    assert "--metrics-exporter-port 9977" in xinference["command"]
    assert (
        "--metrics-exporter-port=9977" in assistant["services"]["xinference"]["command"]
    )
    config = yaml.safe_load(
        (root / "monitoring/prometheus.yml").read_text(encoding="utf-8")
    )
    targets = [job["static_configs"][0] for job in config["scrape_configs"]]
    assert {target["targets"][0] for target in targets} == {
        "xinference:9997",
        "xinference:9977",
    }
    assert {target["labels"]["cluster"] for target in targets} == {"default"}


def test_compose_monitoring_overrides():
    root = _REPO_ROOT / "xinference/deploy/docker"
    # Keep the values of the Compose-specific !reset and !override tags.
    cpu = yaml.load(
        (root / "docker-compose.cpu.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    services = cpu["services"]
    assert services["monitor-init"]["image"] == services["xinference"]["image"]
    assert "latest-cpu" in services["monitor-init"]["image"]
    airgap = yaml.load(
        (root / "docker-compose.airgap.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert set(airgap["services"]["xinference"]["networks"]) == {
        "isolated",
        "monitoring",
    }
