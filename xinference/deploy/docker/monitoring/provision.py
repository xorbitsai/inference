"""Prepare the built-in dashboards and alerts from the Xinference image."""

import json
import shutil
import sys
from pathlib import Path

from xinference.core.monitor_config_store import (
    BUNDLED_DASHBOARD_LANGUAGES,
    BUNDLED_DASHBOARD_UIDS,
)


def provision(source: Path, destination: Path, alert_language: str) -> None:
    if alert_language not in BUNDLED_DASHBOARD_LANGUAGES.values():
        raise ValueError("Expected alert language en, zh-CN, ja or ko")
    dashboards = destination / "dashboards"
    dashboards.mkdir(parents=True, exist_ok=True)
    rules = "rules.yml" if alert_language == "en" else f"rules-{alert_language}.yml"
    shutil.copyfile(source / "alert" / rules, destination / "rules.yml")
    for locale in BUNDLED_DASHBOARD_LANGUAGES:
        _write_dashboards(source, dashboards, locale)


def _write_dashboards(source: Path, dashboards: Path, locale: str) -> None:
    language = BUNDLED_DASHBOARD_LANGUAGES[locale]
    suffix = "" if language == "en" else f"-{language}"
    for directory in sorted((source / "dashboard").iterdir()):
        if not directory.is_dir():
            continue
        name = directory.name
        # The Token Router uses a shorter locale suffix than the other dashboards.
        lang = language.split("-")[0] if name == "token-router" else language
        path = directory / f"xinference-grafana-dashboard-{name}-{lang}.json"
        dashboard = json.loads(path.read_text(encoding="utf-8"))
        dashboard["uid"] = BUNDLED_DASHBOARD_UIDS[dashboard["uid"]][locale]
        # Grafana requires unique titles within a folder. All translations of
        # the Token Router dashboard have the same title.
        if name == "token-router" and suffix:
            dashboard["title"] += f" ({language})"
        # The surrounding Web UI owns navigation and the time picker. Built-in
        # dashboard links start at /d/ and would leave the proxy subpath.
        dashboard["links"] = []
        dashboard["timepicker"] = {"hidden": True}
        dashboard["refresh"] = ""
        for variable in dashboard["templating"]["list"]:
            if variable["type"] == "datasource" or variable["name"] in {
                "cluster",
                "supervisor_address",
                "supervisor_instance",
                "worker_instance",
                "gpu_exporter_instance",
            }:
                variable["hide"] = 2
                variable["skipUrlSync"] = True
        # Skip entire rows that require node_exporter or DCGM. Keep the native
        # CPU, memory and GPU panels without granting host mounts or privileges.
        panels = []
        skip = False
        for panel in dashboard["panels"]:
            if panel["type"] == "row":
                skip = "node_exporter" in panel["title"] or "DCGM" in panel["title"]
            # Some upstream panels are placeholders with no PromQL yet.
            if skip or (panel["type"] != "row" and not panel.get("targets")):
                continue
            if name == "overview" and panel["id"] in (3, 122, 123, 401):
                # Idle clusters have no alert/model series. Show zero only
                # while the supervisor is actually reporting.
                target = panel["targets"][0]
                target["expr"] = (
                    f'({target["expr"]}) or on() '
                    '(0 * max(xinference:workers_total{cluster=~"$cluster"}))'
                )
            panels.append(panel)
        top = min(panel["gridPos"]["y"] for panel in panels)
        for panel in panels:
            panel["gridPos"]["y"] -= top
        dashboard["panels"] = panels
        (dashboards / f"{name}{suffix}.json").write_text(
            json.dumps(dashboard), encoding="utf-8"
        )


if __name__ == "__main__":
    provision(Path("/opt/inference/monitor"), Path("/etc/xinference"), sys.argv[1])
