# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Run one Supervisor generation in its selected Python environment."""

import asyncio
import json
import logging.config
import os
import sys
from pathlib import Path

import xoscar as xo

from ..core.supervisor import SupervisorActor
from ..core.system_settings_store import SystemSettings, apply_system_settings


def main():
    path = Path(sys.argv[1])
    configuration = json.loads(path.read_text())
    path.unlink()
    apply_system_settings(SystemSettings.from_legacy_dict(configuration["settings"]))
    snapshot_revision = None
    if "observability" in configuration:
        from ..core.observability_settings_store import (
            ObservabilitySettings,
            ObservabilitySettingsStore,
            apply_observability_settings,
            has_oversized_otel_ints,
        )

        snapshot = configuration["observability"]
        baseline = configuration.get("observability_baseline")
        # Older Hosts can only supply the environment captured when they started.
        startup = (
            ObservabilitySettingsStore._settings_from_environment(os.environ)
            if baseline is None
            else ObservabilitySettingsStore.startup_from_host(baseline)
        )
        apply_observability_settings(
            ObservabilitySettingsStore.startup_from_host(snapshot, startup=startup)
        )
        if has_oversized_otel_ints(snapshot["opentelemetry"]):
            snapshot_revision = ObservabilitySettings.revision_for(snapshot)
    logging_conf = configuration.get("logging_conf")
    from .utils import update_all_formatter_addresses, update_logging_config_addresses

    update_all_formatter_addresses("supervisor", configuration["service_address"])
    update_logging_config_addresses(
        logging_conf, "supervisor", configuration["service_address"]
    )
    if logging_conf:
        logging.config.dictConfig(logging_conf)

    async def run():
        pool = await xo.create_actor_pool(
            address=configuration["address"],
            n_process=0,
            logging_conf={"dict": logging_conf} if logging_conf else None,
        )
        try:
            await xo.create_actor(
                SupervisorActor,
                service_address=configuration["service_address"],
                standby=True,
                local_deployment=configuration.get("local_deployment"),
                observability_snapshot_revision=snapshot_revision,
                address=configuration["address"],
                uid=SupervisorActor.default_uid(),
            )
            await pool.join()
        finally:
            await pool.stop()

    asyncio.run(run())


if __name__ == "__main__":
    main()
