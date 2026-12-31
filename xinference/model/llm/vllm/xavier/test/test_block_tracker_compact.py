# Copyright 2022-2026 XProbe Inc.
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

import random
from array import array

from ..block_tracker import VLLMBlockTracker


def _legacy(tracker, hashes, seed=11, exclude_rank=None):
    random.seed(seed)
    return tracker.query_blocks(0, hashes, exclude_rank=exclude_rank)


def _compact(tracker, hashes, seed=11, exclude_rank=None):
    random.seed(seed)
    return tracker.query_blocks_compact(0, hashes, exclude_rank=exclude_rank)


def _expand_compact(all_hashes, compact):
    """Expand a compact response into the legacy rank -> 3-tuple mapping."""
    by_placeholder = {placeholder: content for content, placeholder in all_hashes}
    expanded = {}
    for rank, (block_ids, placeholders) in compact.items():
        assert isinstance(block_ids, array) and block_ids.typecode == "Q"
        assert isinstance(placeholders, array) and placeholders.typecode == "i"
        assert len(block_ids) == len(placeholders)
        for block_id, placeholder in zip(block_ids, placeholders):
            expanded.setdefault(rank, set()).add(
                (by_placeholder[placeholder], block_id, placeholder)
            )
    return expanded


class TestCompactSnapshotQueries:
    def test_compact_matches_legacy_locations(self):
        tracker = VLLMBlockTracker()
        keys = [101, 202, 303, 404]
        # One source rank: the deterministic compact choice and the legacy
        # random choice must resolve to the same locations.
        tracker.register_snapshot_blocks(0, keys, 2)
        hashes = [(101, 0), (202, 1), (303, 2), (404, 3), (505, 4)]

        compact = _compact(tracker, hashes)
        assert compact
        assert _expand_compact(hashes, compact) == _legacy(tracker, hashes)
        # The batch API answers every request in a single actor call.
        batched = tracker.query_blocks_compact_many(0, [hashes[:2], hashes[2:]])
        assert _expand_compact(hashes, batched[0]) == {
            2: {(101, 101, 0), (202, 202, 1)}
        }
        assert _expand_compact(hashes, batched[1]) == {
            2: {(303, 303, 2), (404, 404, 3)}
        }

    def test_compact_spreads_blocks_over_available_ranks(self):
        tracker = VLLMBlockTracker()
        keys = list(range(1000, 1300))
        for rank in (1, 2, 3):
            tracker.register_snapshot_blocks(0, keys, rank)
        hashes = [(key, index) for index, key in enumerate(keys)]
        expanded = _expand_compact(hashes, _compact(tracker, hashes))
        # Every block resolves to exactly one of the three source ranks.
        assert len(expanded) == 3
        assert sum(len(matches) for matches in expanded.values()) == len(keys)
        for rank, matches in expanded.items():
            assert rank in (1, 2, 3)
            assert 50 <= len(matches) <= 150
            for content, block_id, _ in matches:
                assert block_id == content
                assert tracker._snapshot_ranks[0][content] >> rank & 1
        # Selection is deterministic, so a repeated query is identical.
        assert _expand_compact(hashes, _compact(tracker, hashes)) == expanded

    def test_compact_respects_exclusion_and_unavailable_ranks(self):
        tracker = VLLMBlockTracker()
        for rank in (1, 2, 3):
            tracker.register_snapshot_blocks(0, [101, 202], rank)

        excluded = _compact(tracker, [(101, 0)], exclude_rank=1)
        assert _expand_compact([(101, 0)], excluded)
        assert 1 not in excluded

        tracker.unregister_rank(2)
        unavailable = _compact(tracker, [(101, 0)])
        assert _expand_compact([(101, 0)], unavailable)
        assert 2 not in unavailable

        tracker.register_rank(2)
        restored = _compact(tracker, [(101, 0)])
        assert _expand_compact([(101, 0)], restored)
        # Recovery drops the recovered rank's stale snapshot locations until it
        # registers them again.
        assert 2 not in restored

    def test_own_snapshots_match_but_own_engine_blocks_do_not(self):
        tracker = VLLMBlockTracker()
        tracker.register_snapshot_blocks(0, [101], 1)
        tracker.register_blocks(0, [(202, 7)], rank=1)
        tracker.unregister_rank(3)
        tracker.register_snapshot_blocks(0, [303], 3)
        hashes = [(101, 0), (202, 1), (303, 2)]

        # Without own_snapshots the caller sees neither of its own entries.
        assert _legacy(tracker, hashes, exclude_rank=1) == {}
        assert _compact(tracker, hashes, exclude_rank=1) == {}

        # With it, the caller's snapshot matches; its resident engine block and
        # the unavailable rank stay excluded.
        expected = {1: {(101, 101, 0)}}
        assert tracker.query_blocks(0, hashes, exclude_rank=1, own_snapshots=True) == (
            expected
        )
        compact = tracker.query_blocks_compact(
            0, hashes, exclude_rank=1, own_snapshots=True
        )
        assert _expand_compact(hashes, compact) == expected
        batched = tracker.query_blocks_compact_many(
            0, [hashes], exclude_rank=1, own_snapshots=True
        )
        assert _expand_compact(hashes, batched[0]) == expected

    def test_compact_physical_blocks_keep_block_ids(self):
        tracker = VLLMBlockTracker()
        tracker.register_blocks(0, [(101, 7), (202, 8)], rank=1)
        hashes = [(101, 0), (202, 1), (303, 2)]
        compact = tracker.query_blocks_compact(0, hashes)
        expanded = _expand_compact(hashes, compact)
        assert expanded == tracker.query_blocks(0, hashes)
        assert expanded == {1: {(101, 7, 0), (202, 8, 1)}}

    def test_snapshot_locations_are_rank_masks(self):
        tracker = VLLMBlockTracker()
        tracker.register_snapshot_blocks(0, [101], 1)
        tracker.register_snapshot_blocks(0, [101], 2)
        assert tracker._snapshot_ranks[0][101] == 0b110
        tracker.unregister_blocks(0, 1, [101])
        assert tracker._snapshot_ranks[0][101] == 0b100
        tracker.unregister_blocks(0, 2, [101])
        assert 101 not in tracker._snapshot_ranks[0]


class TestCompactLiveShardQueries:
    def test_compact_matches_legacy_live_query(self):
        tracker = VLLMBlockTracker()
        tracker.register_snapshot_blocks(0, [11, 22], 3)
        tracker.publish_live_shard_rows(1, "offer", [11])
        hashes = [(11, 0), (22, 1)]

        remote, fallbacks = tracker.query_live_shard_blocks_compact(2, hashes)
        legacy_remote, legacy_fallbacks = tracker.query_live_shard_blocks(2, hashes)
        assert _expand_compact(hashes, remote) == legacy_remote
        assert fallbacks == legacy_fallbacks
        assert remote[1][0].tolist() == [11]
        assert remote[3][0].tolist() == [22]
        assert fallbacks == {11: 3}

        tracker.revoke_live_shard_rows(1, "offer")
        remote, fallbacks = tracker.query_live_shard_blocks_compact(2, hashes)
        assert _expand_compact(hashes, remote) == {3: {(11, 11, 0), (22, 22, 1)}}
        assert fallbacks == {}

    def test_live_only_rows_use_the_live_peer_and_keep_fallback(self):
        tracker = VLLMBlockTracker()
        tracker.publish_live_shard_rows(1, "offer", [11])
        hashes = [(11, 0), (22, 1)]

        remote, fallbacks = tracker.query_live_shard_blocks_compact(2, hashes)
        assert _expand_compact(hashes, remote) == {1: {(11, 11, 0)}}
        assert fallbacks == {11: 1}
        assert tracker.query_live_shard_blocks_compact(2, hashes) == (remote, fallbacks)

    def test_live_host_preference_keeps_single_transfer(self):
        tracker = VLLMBlockTracker()
        tracker.register_snapshot_blocks(0, [11], 1)
        tracker.publish_live_shard_rows(1, "offer", [11])
        hashes = [(11, 0)]
        remote, fallbacks = tracker.query_live_shard_blocks_compact(2, hashes)
        assert _expand_compact(hashes, remote) == {1: {(11, 11, 0)}}
        assert fallbacks == {11: 1}

    def test_overlapping_offers_keep_mask_until_last_revoke(self):
        tracker = VLLMBlockTracker()
        tracker.publish_live_shard_rows(1, "older", [11, 22])
        tracker.publish_live_shard_rows(1, "newer", [22, 33])
        assert tracker._live_shard_masks[11] == 0b10
        assert tracker._live_shard_masks[22] == 0b10
        assert tracker._live_shard_masks[33] == 0b10

        tracker.revoke_live_shard_rows(1, "older")
        # 11 was covered only by the older offer; 22 is still offered by the
        # newer ticket, and the mask must not drop the rank for it.
        assert 11 not in tracker._live_shard_masks
        assert tracker._live_shard_masks[22] == 0b10
        assert tracker._live_shard_masks[33] == 0b10

        tracker.revoke_live_shard_rows(1, "newer")
        assert not tracker._live_shard_masks
        assert not tracker._live_shard_locations
        assert not tracker._live_shard_offers.get(1)

    def test_history_delta_preserves_live_offers_and_host_fallbacks(self):
        tracker = VLLMBlockTracker()
        tracker.register_snapshot_blocks(0, [11, 22], 3)
        tracker.publish_live_shard_rows(1, "live", [11, 33])
        version = tracker.replace_retained_shard_rows(1, [11, 22])
        updated = tracker.update_retained_shard_rows(1, version, [33, 44], [11, 22])
        assert updated and updated != version
        # Removing 11 from history must leave its live ticket intact. Revoking
        # that ticket later must keep the newly retained copy of 33.
        assert tracker._live_shard_masks == {11: 2, 33: 2, 44: 2}
        tracker.revoke_live_shard_rows(1, "live")
        keys = [(11, 0), (22, 1), (33, 2), (44, 3)]
        hits, fallback = tracker.query_live_shard_blocks_compact(2, keys)
        assert _expand_compact(keys, hits) == {
            1: {(33, 33, 2), (44, 44, 3)},
            3: {(11, 11, 0), (22, 22, 1)},
        }
        assert fallback == {33: 1, 44: 1}

    def test_history_delta_requires_the_last_acknowledged_snapshot(self):
        tracker = VLLMBlockTracker()
        initial = tracker.replace_retained_shard_rows(1, [11, 22])
        current = tracker.update_retained_shard_rows(1, initial, [33], [11])
        assert current
        # A late RPC cannot undo a later update, even across a full refresh
        # or when the same rank is assigned to a new worker.
        assert tracker.update_retained_shard_rows(1, initial, [44], [22]) is None
        assert tracker._live_shard_masks == {22: 2, 33: 2}
        replaced = tracker.replace_retained_shard_rows(1, [55])
        assert tracker.update_retained_shard_rows(1, current, [66], [55]) is None
        assert tracker._live_shard_masks == {55: 2}
        tracker.unregister_rank(1)
        tracker.register_rank(1)
        assert tracker.update_retained_shard_rows(1, replaced, [11], []) is None
        assert not tracker._live_shard_masks

    def test_live_queries_restore_own_snapshots(self):
        tracker = VLLMBlockTracker()
        # 11: only the caller's snapshot. 22: the caller's snapshot backs a
        # peer GPU offer. 33: only the caller's own live offer. 44: the
        # caller's resident engine block. 55: snapshot on an unavailable rank.
        tracker.register_snapshot_blocks(0, [11, 22], 1)
        tracker.publish_live_shard_rows(2, "peer", [22])
        tracker.publish_live_shard_rows(1, "own", [33])
        tracker.register_blocks(0, [(44, 7)], rank=1)
        tracker.unregister_rank(3)
        tracker.register_snapshot_blocks(0, [55], 3)
        hashes = [(11, 0), (22, 1), (33, 2), (44, 3), (55, 4)]

        def legacy(**kwargs):
            remote, fallbacks = tracker.query_live_shard_blocks(1, hashes, **kwargs)
            return {rank: rows for rank, rows in remote.items() if rows}, fallbacks

        def compact(**kwargs):
            remote, fallbacks = tracker.query_live_shard_blocks_compact(
                1, hashes, **kwargs
            )
            return _expand_compact(hashes, remote), fallbacks

        def batched(**kwargs):
            [(remote, fallbacks)] = tracker.query_live_shard_blocks_compact_many(
                1, [hashes], **kwargs
            )
            return _expand_compact(hashes, remote), fallbacks

        # Without own_snapshots only the peer GPU offer matches, with the peer
        # itself as the fallback.
        expected = ({2: {(22, 22, 1)}}, {22: 2})
        for query in (legacy, compact, batched):
            assert query() == expected

        # With it, the caller's snapshot is the host source of 11 and the
        # host fallback of the peer GPU offer for 22. Own live offers, own
        # engine blocks and unavailable ranks stay excluded.
        expected = ({1: {(11, 11, 0)}, 2: {(22, 22, 1)}}, {22: 1})
        for query in (legacy, compact, batched):
            assert query(own_snapshots=True) == expected

    def test_compact_batch_live_queries(self):
        tracker = VLLMBlockTracker()
        tracker.register_snapshot_blocks(0, [11, 22], 3)
        tracker.publish_live_shard_rows(1, "offer", [11])
        first = [(11, 0)]
        second = [(22, 1)]
        batched = tracker.query_live_shard_blocks_compact_many(2, [first, second])
        assert _expand_compact(first, batched[0][0]) == {1: {(11, 11, 0)}}
        assert _expand_compact(second, batched[1][0]) == {3: {(22, 22, 1)}}
        assert batched[0][1] == {11: 3}
        assert batched[1][1] == {}
