"""Runtime profiling for the in-process TRT-LLM PyExecutor (including 1.2.1)."""

from concurrent.futures import Future
from functools import partial
from pathlib import Path


def _on_executor_thread(executor, operation):
    """Run Kineto start/stop on the thread doing the forward passes.

    control_action drains work, wakes an idle executor and pauses its loop.
    At the ready signal the executor thread owns an idle scheduler. Intercept
    only that signal on this instance for the duration of one control action.
    Never let a trace error escape into the scheduler or strand the barrier.
    """
    ready = executor.control_request_barrier
    signal = ready.set
    overridden = "set" in vars(ready)
    result = Future()

    def on_ready():
        try:
            result.set_result(operation())
        except BaseException as exc:
            result.set_exception(exc)
        finally:
            signal()

    ready.set = on_ready
    try:
        with executor.control_action():
            if not result.done():
                raise RuntimeError("Unexpected TRT-LLM control barrier")
            return result.result()
    finally:
        if overridden:
            ready.set = signal
        else:
            del ready.set


def prepare_profiler(executor, activities):
    # Kineto registers its client on the importing thread. In torch 2.9
    # the first window on a background thread can silently miss all CUDA
    # events. Initialize CUPTI once before capturing actual executor work.
    if activities and "GPU" not in activities:
        return
    if getattr(executor, "_xinference_cupti_ready", False):
        return
    import torch

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]):
        pass
    executor._xinference_cupti_ready = True


def start_profile(executor, output_dir, activities=None):
    import torch

    def start():
        kinds = torch.profiler.ProfilerActivity
        selections = {"CPU": kinds.CPU, "GPU": kinds.CUDA}
        profiler = torch.profiler.profile(
            activities=[selections[k] for k in activities or selections],
            record_shapes=True,
        )
        profiler.start()
        executor._xinference_profile = profiler, Path(output_dir) / "trace.json"

    _on_executor_thread(executor, start)


def stop_profile(executor):
    def stop():
        profiler, path = executor._xinference_profile
        profiler.stop()
        del executor._xinference_profile
        # Trace serialization can take seconds or fail. Release the scheduler
        # and mark the session stopped before doing any file I/O.
        return partial(profiler.export_chrome_trace, str(path))

    return _on_executor_thread(executor, stop)
