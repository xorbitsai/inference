"""``python -m zonos3.serve`` / ``zonos3-serve``: load the engine and serve the HTTP + WebSocket API.

SIGTERM/SIGINT: stop accepting (503), wait for in-flight requests up to ``--drain-timeout``, then shut down and
close the engine; a second signal exits at once.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from zonos3.hub import DEFAULT_REPO_ID

if TYPE_CHECKING:
    from collections.abc import Mapping

    import uvicorn
    from fastapi import FastAPI

    from zonos3.engine import Engine
    from zonos3.server import MetricsSink, VoicesSync

log = logging.getLogger("zonos3.serve")


def _devices(s: str) -> tuple[int, ...]:
    return tuple(int(d) for d in s.split(",") if d.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="zonos3-serve", description=__doc__.split("\n")[0])
    p.add_argument("--artifact", default=DEFAULT_REPO_ID,
                   help=f"converted artifact directory or Hugging Face repo ID (default: {DEFAULT_REPO_ID})")
    p.add_argument("--revision", default=None,
                   help="Hugging Face revision (branch, tag, or commit) when --artifact is a repo ID")
    p.add_argument("--devices", type=_devices, default=(0,), help="CUDA device indices, e.g. 0 or 0,1")
    p.add_argument("--precision", choices=("q8", "bf16", "nvfp4"), default="q8")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--voices-dir", type=Path, default=Path("voices"))
    p.add_argument("--api-keys-file", default=None,
                   help="one 'client:key' (or bare key) per line; also read from ZONOS3_API_KEYS (comma-separated)")
    p.add_argument("--client-max-concurrency", type=int, default=0,
                   help="requests one client may have in progress at once on this server; 0 = unlimited")
    p.add_argument("--max-voices-per-client", type=int, default=0,
                   help="registered voices per client (and in the shared catalog); 0 = unlimited")
    p.add_argument("--max-streams", type=int, default=16)
    p.add_argument("--max-queue", type=int, default=64)
    p.add_argument("--kv-pages", type=int, default=1024)
    p.add_argument("--codec-device", type=int, default=None)
    p.add_argument("--model-id", default="zyphra/ZONOS3-Small")
    p.add_argument("--build", default=os.environ.get("ZONOS3_BUILD", ""),
                   help="build identifier /health reports, e.g. the deployed commit (default: $ZONOS3_BUILD)")
    p.add_argument("--drain-timeout", type=float, default=30.0)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def _server_class():
    import uvicorn

    class DrainingServer(uvicorn.Server):
        """First signal: drain (503 for new requests) until nothing is in flight or the timeout passes, then exit."""

        def __init__(self, config, state, drain_timeout: float):
            super().__init__(config)
            self._state, self._timeout = state, drain_timeout

        def handle_exit(self, sig, frame) -> None:
            if self._state.draining:
                self.force_exit = self.should_exit = True
                return
            log.info("draining", extra={"signal": int(sig), "inflight": self._state.inflight})
            self._state.draining = True
            threading.Thread(target=self._drain, name="zonos3-drain", daemon=True).start()

        def _drain(self) -> None:
            deadline = time.monotonic() + self._timeout
            while self._state.inflight > 0 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.should_exit = True

    return DrainingServer


def load_engine(args: argparse.Namespace, metrics: MetricsSink | None = None) -> Engine:
    from zonos3.engine import Engine

    return Engine.load(args.artifact, devices=args.devices, precision=args.precision, revision=args.revision,
                       max_streams=args.max_streams, kv_pages=args.kv_pages, max_queue=args.max_queue,
                       codec_device=args.codec_device, metrics=metrics)


def build_server(args: argparse.Namespace, engine: Engine, metrics: MetricsSink, api_keys: Mapping[str, str],
                 voices_sync: VoicesSync | None = None) -> tuple[FastAPI, uvicorn.Server]:
    """The app over a loaded ``engine`` and its draining uvicorn server, which the caller runs."""
    import uvicorn

    from zonos3.engine import Voice
    from zonos3.server.app import Settings, create_app

    settings = Settings(model_id=args.model_id, voices_dir=args.voices_dir, api_keys=api_keys, metrics=metrics,
                        load_voice=Voice.load, voices_sync=voices_sync,
                        client_max_concurrency=args.client_max_concurrency,
                        max_voices_per_client=args.max_voices_per_client, build=args.build)
    app = create_app(engine, settings)
    config = uvicorn.Config(app, host=args.host, port=args.port, ws="websockets", timeout_keep_alive=75,
                            timeout_graceful_shutdown=args.drain_timeout, log_config=None)
    return app, _server_class()(config, app.state.server, args.drain_timeout)


def load_server(args: argparse.Namespace, voices_sync: VoicesSync | None = None
                ) -> tuple[Engine, FastAPI, uvicorn.Server]:
    """Load the engine and build the app and its draining uvicorn server; the caller runs the server, then closes the
    engine. The API keys are read first, so a bad keys file fails before the load."""
    from zonos3.server.app import load_api_keys
    from zonos3.server.metrics import Metrics

    keys = load_api_keys(args.api_keys_file, os.environ.get("ZONOS3_API_KEYS"))
    metrics = Metrics()
    engine = load_engine(args, metrics)
    try:
        app, server = build_server(args, engine, metrics, keys, voices_sync)
    except BaseException:
        engine.close()
        raise
    return engine, app, server


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from zonos3.server.app import setup_logging

    setup_logging(args.log_level)
    engine, app, server = load_server(args)
    try:
        log.info("serving", extra={"host": args.host, "port": args.port, "model": args.model_id,
                                   "auth": bool(app.state.settings.api_keys)})
        server.run()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
