# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Xavier lifecycle callbacks for TRT-LLM's separate pipeline executor loop."""

import torch


def initialize_pipeline(executor):
    """Fence every local pipeline load/forward/save and poll held sources.

    TRT's pipeline loop prepares resources and broadcasts schedules, but does
    not dispatch connector metadata or call the TP loop's save/completion
    callbacks. Loads here are synchronous: every stage restores its own slots
    before forwarding activations. All existing allocation and MPI topology
    management stays with the native pipeline loop.
    """
    if getattr(executor, "_xinference_pipeline", False):
        return
    manager = executor.kv_connector_manager
    worker = manager.worker
    forward = executor._forward_step
    responses = executor._handle_responses
    schedule = executor._pp_schedule_and_propagate

    def forward_with_kv(batch, *args, **kwargs):
        manager.handle_metadata()
        stream = torch.cuda.current_stream()
        worker.start_load_kv(stream)
        metadata = worker.get_connector_meta()
        if metadata is not None:
            for state, _ in metadata.pd_loads:
                if state.load_future is not None:
                    # The future owns the allocation until every queued write
                    # drains, including when the transfer raises.
                    state.load_future.result()
                    worker._loading.pop(state.engine_request_id, None)
                    state.imported_tokens = max(len(state.tokens) - 1, 0)
        # The native forward already calls wait_for_save, including on
        # intermediate stages. Calling it twice would publish a ticket twice.
        return forward(batch, *args, **kwargs)

    def responses_with_kv(*args, **kwargs):
        # Sample state has updated is_finished on every stage at this point.
        # Register the source hold before native response handling frees slots.
        executor._save_kv_to_connector_async(executor.active_requests)
        return responses(*args, **kwargs)

    def schedule_with_kv(*args, **kwargs):
        # Every stage reaches this once per pipeline iteration, including idle
        # iterations. Source completion therefore progresses with no new work.
        executor._kv_connector_terminate_requests()
        return schedule(*args, **kwargs)

    executor._forward_step = forward_with_kv
    executor._handle_responses = responses_with_kv
    executor._pp_schedule_and_propagate = schedule_with_kv
    executor._xinference_pipeline = True
