# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
# CI: linux
"""Direct P/D handoff of every KV cache group of a non-recurrent hybrid model.

Sliding-window, compressed and ring-state groups (e.g. DeepSeek V4) each keep
their own block size and block IDs. P hands off each group by position; D maps
them onto its own blocks of the same positions.
"""
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch


class Ring:
    """Stands in for vLLM's CircularBufferSpec."""

    block_size = 8
    prefix_cacheable = False


@pytest.fixture
def grouped(connector_module, connector_config, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.kv_cache_interface",
        SimpleNamespace(CircularBufferSpec=Ring),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.request",
        SimpleNamespace(RequestStatus=SimpleNamespace(FINISHED_ABORTED="aborted")),
    )
    connector_config.kv_transfer_config.get_from_extra_config = lambda *a: {
        "rank": 0,
        "role": "prefill",
        "gpu_cache_bytes": 0,
    }
    caches = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            # A sliding window without prefix caching.
            SimpleNamespace(
                layer_names=["swa"],
                kv_cache_spec=SimpleNamespace(block_size=16, prefix_cacheable=False),
            ),
            # Full (compressed) attention with a larger block.
            SimpleNamespace(
                layer_names=["mla"],
                kv_cache_spec=SimpleNamespace(block_size=32, prefix_cacheable=True),
            ),
            # One ring block per request.
            SimpleNamespace(layer_names=["ring"], kv_cache_spec=Ring()),
        ],
    )
    instance = connector_module.XavierConnector(connector_config, None, caches)
    yield instance
    instance.shutdown()


def prefill_request(tokens=40):
    return SimpleNamespace(
        request_id="p",
        prompt_token_ids=list(range(tokens)),
        _all_token_ids=list(range(tokens)),
        num_prompt_tokens=tokens,
        max_tokens=10,
        status="finished",
        kv_transfer_params={"do_remote_decode": True},
        truncate_block_hashes=lambda *a: None,
    )


def test_grouped_handoff_is_enabled_for_hybrid_attention(grouped):
    assert grouped._grouped_direct and not grouped._history_enabled
    assert grouped._state_groups == {2} and grouped._prefix_groups == {1}
    assert grouped._group_block_sizes == [16, 32, 8]
    assert grouped._anchor_group == 0 and grouped._handoff_backoff == 1


def test_prefill_registers_each_group_without_null_blocks(grouped):
    actor = SimpleNamespace(register_direct_gpu_v1=AsyncMock())
    grouped._get_transfer_ref = AsyncMock(return_value=actor)
    request = prefill_request()
    grouped.on_new_request(request)
    grouped.on_new_request(request)  # A retry must not truncate twice.
    assert request.num_prompt_tokens == 39 and request.max_tokens == 1
    assert request.prompt_token_ids == request._all_token_ids == list(range(39))

    # The window already freed its first block (null ID 0).
    retained, meta = grouped.request_finished_all_groups(
        request, ([0, 3, 4], [5, 6], [7])
    )
    handoff = meta["xavier_direct"]
    assert retained and handoff["tokens"] == 39
    assert handoff["blocks_by_group"] == [[3, 4], [5, 6], [7]]
    assert handoff["block_offsets"] == [1, 0, 0]
    assert handoff["block_sizes"] == [16, 32, 8]
    assert handoff["topology"] == (1, 1) and handoff["blocks"] == [3, 4]
    actor.register_direct_gpu_v1.assert_awaited_once_with(
        handoff["ticket"], "p", {"swa": [3, 4], "mla": [5, 6], "ring": [7]}
    )


def test_tensor_parallel_prefill_registers_groups_on_every_rank(grouped):
    actor = SimpleNamespace(register_direct_groups_v1=AsyncMock())
    grouped._get_transfer_ref = AsyncMock(return_value=actor)
    grouped._tp_size = grouped._snapshot_shards = 4
    request = prefill_request()
    grouped.on_new_request(request)
    retained, meta = grouped.request_finished_all_groups(
        request, ([1, 3, 4], [5, 6], [7])
    )
    assert retained and meta["xavier_direct"]["topology"] == (4, 1)
    actor.register_direct_groups_v1.assert_awaited_once_with(
        meta["xavier_direct"]["ticket"], "p", [[1, 3, 4], [5, 6], [7]]
    )


def test_prefill_without_blocks_of_a_group_makes_decode_recompute(grouped):
    actor = SimpleNamespace(register_direct_gpu_v1=AsyncMock())
    grouped._get_transfer_ref = AsyncMock(return_value=actor)
    request = prefill_request()
    grouped.on_new_request(request)
    retained, meta = grouped.request_finished_all_groups(request, ([3, 4, 9], [5], [7]))
    assert not retained and meta["xavier_direct"]["tokens"] == 0
    actor.register_direct_gpu_v1.assert_not_awaited()


def decode_request(handoff, prompt=40):
    return SimpleNamespace(
        request_id="d",
        num_prompt_tokens=prompt,
        kv_transfer_params={"do_remote_prefill": True, "xavier_direct": handoff},
    )


def handoff(**changes):
    value = {
        "rank": 0,
        "ticket": "t",
        "tokens": 39,
        "blocks": [3, 4],
        "blocks_by_group": [[3, 4], [5, 6], [7]],
        "block_offsets": [1, 0, 0],
        "block_sizes": [16, 32, 8],
        "topology": (1, 1),
    }
    value.update(changes)
    return value


def test_decode_maps_each_group_by_position(grouped, monkeypatch):
    # vLLM's default reports only prefix-cacheable groups as loaded.
    monkeypatch.setattr(
        type(grouped).__mro__[1],
        "get_loaded_kv_cache_group_ids",
        lambda self, request: (1,),
        raising=False,
    )
    grouped._is_producer = False
    claim = AsyncMock(return_value=True)
    grouped._get_transfer_ref = AsyncMock(
        return_value=SimpleNamespace(claim_remote_direct_gpu_v1=claim)
    )
    request = decode_request(handoff())
    assert grouped.get_num_new_matched_tokens(request, 32) == (7, True)
    claim.assert_awaited_once_with(0, "t")
    assert grouped.get_loaded_kv_cache_group_ids(request) == (0, 1, 2)
    null = SimpleNamespace(is_null=True)
    block = SimpleNamespace(is_null=False)
    grouped.update_state_after_alloc(
        request,
        SimpleNamespace(
            get_block_ids=lambda: ([0, 12, 13], [10, 11], [14]),
            blocks=([null, block, block], [block, block], [block]),
        ),
        7,
    )
    load = grouped._requests_need_load["d"]
    # The prefix-cacheable group keeps its local hit (block 0); the window
    # and the ring were allocated fresh and take every non-null block.
    assert load.local_transfers_by_group == {
        0: {0: {3: 12, 4: 13}},
        1: {0: {6: 11}},
        2: {0: {7: 14}},
    }
    assert request.kv_transfer_params["do_remote_prefill"] is False

    # The load leaves _requests_need_load for the worker, but vLLM asks again
    # when the async receive finishes: the window must not be replayed.
    meta = SimpleNamespace(load_requests=[])
    grouped._build_load_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=["d"]),
        ),
        meta,
    )
    assert [load.request_id for load in meta.load_requests] == ["d"]
    assert "d" not in grouped._requests_need_load
    assert grouped.get_loaded_kv_cache_group_ids(request) == (0, 1, 2)
    grouped.request_finished_all_groups(request, ([0, 12, 13], [10, 11], [14]))
    assert "d" not in grouped._grouped_loaded_groups


def test_declined_grouped_load_releases_ticket_at_once(grouped):
    """vLLM may keep a local partial-block hit and take no external tokens
    after the ticket was claimed: P's blocks must not stay pinned."""
    grouped._is_producer = False
    release = AsyncMock()
    grouped._get_transfer_ref = AsyncMock(
        return_value=SimpleNamespace(
            claim_remote_direct_gpu_v1=AsyncMock(return_value=True),
            release_remote_direct_gpu_v1=release,
        )
    )
    request = decode_request(handoff())
    assert grouped.get_num_new_matched_tokens(request, 32) == (7, True)
    grouped.update_state_after_alloc(
        request, SimpleNamespace(get_block_ids=lambda: (), blocks=()), 0
    )
    assert "d" not in grouped._grouped_loaded_groups
    assert "d" not in grouped._requests_need_load
    assert request.kv_transfer_params["do_remote_prefill"] is False
    release.assert_awaited_once_with(0, "t")
    # Finishing later releases nothing again.
    grouped.request_finished_all_groups(request, ([], [], []))
    release.assert_awaited_once()


@pytest.mark.parametrize(
    "changes,local_hit",
    [
        ({"tokens": 40}, 0),  # D must compute at least one prompt token.
        ({"block_sizes": [16, 16, 8]}, 0),
        ({"blocks_by_group": [[3, 4], [5, 6]]}, 0),
        ({"blocks_by_group": [[3, 4], [5], [7]]}, 0),
        ({"blocks_by_group": [[3, 4], [5, 6], [7, 8]]}, 0),
        ({"block_offsets": [-1, 0, 0]}, 0),
        ({"blocks_by_group": [[3, 4], [5, "6"], [7]]}, 0),
        ({}, 16),  # A local hit inside a prefix-cacheable block.
    ],
)
def test_incompatible_grouped_handoff_recomputes_before_claim(
    grouped, changes, local_hit
):
    grouped._is_producer = False
    claim = AsyncMock(return_value=True)
    release = AsyncMock()
    grouped._get_transfer_ref = AsyncMock(
        return_value=SimpleNamespace(
            claim_remote_direct_gpu_v1=claim, release_remote_direct_gpu_v1=release
        )
    )
    request = decode_request(handoff(**changes))
    assert grouped.get_num_new_matched_tokens(request, local_hit) == (0, False)
    assert request.kv_transfer_params["do_remote_prefill"] is False
    assert "d" not in grouped._requests_need_load
    assert "d" not in grouped._grouped_loaded_groups
    claim.assert_not_awaited()


def test_expired_ticket_recomputes(grouped):
    grouped._is_producer = False
    grouped._get_transfer_ref = AsyncMock(
        return_value=SimpleNamespace(
            claim_remote_direct_gpu_v1=AsyncMock(return_value=False),
            release_remote_direct_gpu_v1=AsyncMock(),
        )
    )
    request = decode_request(handoff())
    assert grouped.get_num_new_matched_tokens(request, 0) == (0, False)
    assert request.kv_transfer_params["do_remote_prefill"] is False


def test_register_keeps_split_kernel_blocks_together(grouped):
    swa = torch.zeros(16, 4, 2)  # Two kernel blocks per manager block.
    mla = torch.zeros(8, 4, 2)
    ring = torch.zeros(8, 3)
    grouped.register_kv_caches({"swa": swa, "mla": mla, "ring": ring})
    assert set(grouped._registered_kv_caches) == {"swa", "mla", "ring"}
    assert grouped._cpu_export_block_bytes is None
    view = grouped._cache_block_view("swa", swa)
    assert view.shape == (8, 2, 4, 2)
    view[3].fill_(-1)
    assert (swa[6:8] == -1).all() and (swa[5] != -1).all()
    assert grouped._cache_block_view("mla", mla).shape == (8, 4, 2)


def test_register_rejects_unaddressable_storage(grouped):
    with pytest.raises(ValueError, match="block-major KV caches"):
        grouped.register_kv_caches(
            {
                "swa": torch.zeros(8 * 64),
                "mla": torch.zeros(8, 4),
                "ring": torch.zeros(8, 3),
            }
        )


def test_single_group_models_keep_the_original_path(connector):
    assert not connector._grouped_direct


def test_gpu_transport_declares_legacy_ipc(connector_module, monkeypatch):
    class Access(int):
        def __or__(self, other):
            return Access(int(self) | int(other))

    access = SimpleNamespace(LEGACY_IPC=Access(4))
    monkeypatch.setitem(
        sys.modules, "vllm.config.kv_transfer", SimpleNamespace(KVCacheAccess=access)
    )
    base = connector_module.XavierConnector.__mro__[1]
    monkeypatch.setattr(
        base,
        "kv_cache_access",
        classmethod(lambda cls, config: Access(1)),
        raising=False,
    )

    def config(extra):
        return SimpleNamespace(get_from_extra_config=lambda *a: extra)

    cls = connector_module.XavierConnector
    assert cls.kv_cache_access(config({"gpu_cache_bytes": 0})) == 5
    assert cls.kv_cache_access(config({})) == 1
