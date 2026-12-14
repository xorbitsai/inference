"""Report measured model loading without mixing diagnostics into worker replies."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from time import perf_counter

from .logging_setup import get_logger

log = get_logger("loader")
_reporter = ContextVar("model_load_reporter", default=None)


@contextmanager
def report_model_loads(output, backend):
    """Select the worker's original protocol stream for load events."""
    token = _reporter.set((output, backend))
    try:
        yield
    finally:
        _reporter.reset(token)


@contextmanager
def model_load(name, path):
    """Time the actual loader, independently of when its parent reads the pipe."""
    reporter = _reporter.get()
    started = perf_counter()

    def emit(status, **extra):
        if reporter is not None:
            output, backend = reporter
            message = dict(
                event="model_load",
                name=name,
                path=str(path),
                backend=backend,
                status=status,
                **extra,
            )
            print(json.dumps(message, ensure_ascii=False), file=output, flush=True)

    emit("loading")
    # The worker's stderr is copied to the terminal, where the coordinator reports the
    # same load; the worker keeps the detail for ACEMUSIC_LOG_LEVEL=DEBUG and its log file.
    log.debug("loading {} from {}", name, path)
    try:
        yield
    except Exception as error:
        elapsed = perf_counter() - started
        log.error("{} failed to load after {:.2f} s: {}", name, elapsed, error)
        emit("failed", seconds=elapsed, error=str(error))
        raise
    else:
        elapsed = perf_counter() - started
        log.debug("{} loaded in {:.2f} s", name, elapsed)
        emit("loaded", seconds=elapsed)


class WarmupTimer:
    """Accumulate worker request time, excluding model loading and parent polling."""

    def __init__(self, output):
        self.output = output
        self.seconds = {}

    @contextmanager
    def measure(self, component, enabled):
        if not enabled:
            yield
            return

        def emit(status, **extra):
            print(
                json.dumps(
                    dict(
                        event="model_warmup",
                        component=component,
                        status=status,
                        seconds=self.seconds.get(component, 0.0),
                        **extra,
                    )
                ),
                file=self.output,
                flush=True,
            )

        emit("warming")
        started = perf_counter()
        try:
            yield
        except Exception as error:
            self.seconds[component] = self.seconds.get(component, 0.0) + perf_counter() - started
            emit("failed", error=str(error))
            raise
        else:
            self.seconds[component] = self.seconds.get(component, 0.0) + perf_counter() - started
            emit("warmed")
