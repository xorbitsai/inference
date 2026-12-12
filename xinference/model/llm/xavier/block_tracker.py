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
import hashlib
import random
import struct
import sys
from contextlib import nullcontext
from typing import TYPE_CHECKING, Collection, Dict, List, Optional, Set, Tuple

import xoscar as xo

if TYPE_CHECKING:
    from .local_directory import SharedBlockDirectory


def routing_prefix_hashes(tokens, lengths, cache_salt):
    """Fingerprint token prefixes independently of the engine's hash layout."""
    salt = (cache_salt or "").encode("utf-8")
    digest = hashlib.sha256(struct.pack("<I", len(salt)) + salt)
    previous = 0
    for length in sorted(lengths):
        if length > len(tokens):
            break
        digest.update(struct.pack(f"<{length - previous}I", *tokens[previous:length]))
        yield length, digest.digest()
        previous = length


class BlockTracker(xo.StatelessActor):
    @classmethod
    def default_uid(cls):
        return f"vllm-block-tracker-actor"

    def __init__(self):
        super().__init__()
        # engine -> hash -> (rank, block_id)
        self._hash_to_rank_and_block_id: Dict[int, Dict[int, Set[Tuple[int, int]]]] = {}  # type: ignore
        # engine -> rank -> (hash, block_id)
        self._rank_to_hash_and_block_id: Dict[int, Dict[int, Set[Tuple[int, int]]]] = {}  # type: ignore
        # engine -> rank -> block id -> content hashes. Updates must scale with
        # the incoming batch rather than scanning a rank's entire cache.
        self._rank_to_block_hashes: Dict[int, Dict[int, Dict[int, Set[int]]]] = {}
        self._unavailable_ranks: Set[int] = set()  # type: ignore
        # Immutable V1 snapshots use their content hash as their address. Keep
        # only integer keys/values on that path: per-block sets and location
        # tuples otherwise trigger collections of the serving process's heap.
        self._snapshot_ranks: Dict[int, Dict[int, Dict[int, None]]] = {}
        self._rank_snapshots: Dict[int, Dict[int, Dict[int, None]]] = {}
        self._snapshot_directories: Dict[int, "SharedBlockDirectory"] = {}
        self._snapshot_directory_disabled: Set[int] = set()
        # At most one resident checkpoint per rank and prefix hash. These
        # entries are offers; the transfer actor authorizes each actual read.
        self._gpu_prefixes: Dict[int, dict] = {}
        self._routing_prefixes: Dict[int, dict] = {}
        self._live_shard_locations: Dict[int, Dict[int, Optional[str]]] = {}
        self._live_shard_offers: Dict[int, Dict[Optional[str], Collection[int]]] = {}
        from .cache_lifecycle import CacheSessionRegistry

        self._cache_sessions = CacheSessionRegistry()

    def update_cache_session(self, session):
        return self._cache_sessions.update(session)

    def get_cache_sessions(self, session_ids):
        return self._cache_sessions.get(session_ids)

    def publish_gpu_prefix(self, rank, key, ticket, tokens, groups, routing_hash=None):
        self._gpu_prefixes.setdefault(rank, {})[key] = (ticket, tokens, groups)
        routing = self._routing_prefixes.setdefault(rank, {})
        if routing_hash is None:
            routing.pop(key, None)
        else:
            routing[key] = (tokens, routing_hash)

    def remove_gpu_prefix(self, rank, key, ticket):
        offers = self._gpu_prefixes.get(rank, {})
        if key in offers and offers[key][0] == ticket:
            del offers[key]
            self._routing_prefixes.get(rank, {}).pop(key, None)

    def match_routing_prefixes(self, tokens, cache_salt):
        offers = {
            rank: tuple(prefixes.values())
            for rank, prefixes in self._routing_prefixes.items()
            if rank not in self._unavailable_ranks
        }
        lengths = {
            length
            for prefixes in offers.values()
            for length, _ in prefixes
            if length < len(tokens)
        }
        hashes = dict(routing_prefix_hashes(tokens, lengths, cache_salt))
        return {
            rank: max(
                (length for length, digest in prefixes if hashes.get(length) == digest),
                default=0,
            )
            for rank, prefixes in offers.items()
        }

    def query_gpu_prefix(self, rank, keys, session_ids=None, *, fine_prefix=None):
        best = None
        for peer, offers in self._gpu_prefixes.items():
            if peer == rank or peer in self._unavailable_ranks:
                continue
            for key in keys:
                if key in offers:
                    ticket, tokens, groups = offers[key]
                    if best is None or tokens > best[2]:
                        best = peer, ticket, tokens, groups
                    break
            if fine_prefix is not None:
                identity, hash_size, first_hash, hashes = fine_prefix
                # The engine already computed the hash chain. Probe only the
                # few published checkpoints, including whole-block ones.
                for key, (ticket, tokens, groups) in offers.items():
                    index = tokens // hash_size - 1 - first_hash
                    if (
                        tokens % hash_size == 0
                        and 0 <= index < len(hashes)
                        and key == (identity, hashes[index])
                        and (best is None or tokens > best[2])
                    ):
                        best = peer, ticket, tokens, groups
        if session_ids is not None:
            return best, self.get_cache_sessions(session_ids)
        return best

    def publish_live_shard_rows(self, rank, ticket, keys):
        self._live_shard_offers.setdefault(rank, {})[ticket] = keys
        self._add_live_shard_rows(rank, ticket, keys)

    def replace_retained_shard_rows(self, rank, keys):
        """Replace the rank's owned copies without revoking any live offer."""
        offers = self._live_shard_offers.setdefault(rank, {})
        previous = set(offers.pop(None, ()))
        retained = set(keys)
        if retained:
            offers[None] = retained
        self._drop_live_shard_rows(rank, None, previous - retained)
        self._add_live_shard_rows(rank, None, retained - previous)

    def _add_live_shard_rows(self, rank, ticket, keys):
        directory = self._snapshot_directories.get(0)
        snapshots = self._snapshot_ranks.get(0, {})
        with directory.update() if directory is not None else nullcontext():
            for key in keys:
                locations = self._live_shard_locations.setdefault(key, {})
                if not locations and key not in snapshots and directory is not None:
                    directory.add(key)
                if ticket is None:
                    locations.setdefault(rank, None)
                else:
                    locations[rank] = ticket

    def revoke_live_shard_rows(self, rank, ticket):
        keys = self._live_shard_offers.get(rank, {}).pop(ticket, ())
        self._drop_live_shard_rows(rank, ticket, keys)

    def _drop_live_shard_rows(self, rank, ticket, keys):
        directory = self._snapshot_directories.get(0)
        snapshots = self._snapshot_ranks.get(0, {})
        retained = self._live_shard_offers.get(rank, {}).get(None, ())
        with directory.update() if directory is not None else nullcontext():
            for key in keys:
                locations = self._live_shard_locations.get(key)
                if (
                    locations is not None
                    and rank in locations
                    and locations[rank] == ticket
                ):
                    if ticket is not None and key in retained:
                        locations[rank] = None
                        continue
                    del locations[rank]
                    if not locations:
                        del self._live_shard_locations[key]
                        if key not in snapshots and directory is not None:
                            directory.remove(key)

    def revoke_live_shard_offers(self, rank, tickets):
        for ticket in tickets:
            self.revoke_live_shard_rows(rank, ticket)

    def query_live_shard_blocks(self, rank, hashes):
        """Return preferred sources and the CPU fallback for each live hit."""
        remote = self.query_blocks(0, hashes, exclude_rank=rank)
        host_sources = {
            key: source for source, matches in remote.items() for key, _, _ in matches
        }
        live_fallbacks = {}
        for key, index in hashes:
            ranks = [
                peer
                for peer in self._live_shard_locations.get(key, ())
                if peer != rank and peer not in self._unavailable_ranks
            ]
            if ranks:
                host = host_sources.get(key)
                peer = host if host in ranks else random.choice(ranks)
                match = (key, key, index)
                live_fallbacks[key] = host if host is not None else peer
                if host is not None and host != peer:
                    remote[host].discard(match)
                remote.setdefault(peer, set()).add(match)
        return remote, live_fallbacks

    def get_snapshot_directory(self, virtual_engine: int):
        if (
            sys.platform != "linux"
            or virtual_engine in self._snapshot_directory_disabled
        ):
            return None
        directory = self._snapshot_directories.get(virtual_engine)
        if directory is None:
            from .local_directory import SharedBlockDirectory

            try:
                directory = SharedBlockDirectory()
                with directory.update():
                    for key in self._snapshot_ranks.get(virtual_engine, {}):
                        directory.add(key)
                    if virtual_engine == 0:
                        for key in (
                            self._live_shard_locations.keys()
                            - self._snapshot_ranks.get(0, {}).keys()
                        ):
                            directory.add(key)
                self._snapshot_directories[virtual_engine] = directory
            except OSError:
                return None
        try:
            return directory.metadata()
        except OSError:
            return None

    async def __pre_destroy__(self):
        for directory in self._snapshot_directories.values():
            directory.close()
        self._snapshot_directories.clear()

    def register_snapshot_blocks(self, virtual_engine: int, keys: List[int], rank: int):
        if self._rank_to_hash_and_block_id.get(virtual_engine, {}).get(rank):
            self.unregister_blocks(virtual_engine, rank, keys)
        locations = self._snapshot_ranks.setdefault(virtual_engine, {})
        owned = self._rank_snapshots.setdefault(virtual_engine, {}).setdefault(rank, {})
        directory = self._snapshot_directories.get(virtual_engine)
        with directory.update() if directory is not None else nullcontext():
            for key in keys:
                if key not in locations:
                    if directory is not None and (
                        virtual_engine != 0 or key not in self._live_shard_locations
                    ):
                        directory.add(key)
                    locations[key] = {}
                locations[key][rank] = None
                owned[key] = None

    def _unregister_snapshots(self, virtual_engine: int, rank: int, keys):
        owned = self._rank_snapshots.get(virtual_engine, {}).get(rank)
        if not owned:
            return
        locations = self._snapshot_ranks[virtual_engine]
        directory = self._snapshot_directories.get(virtual_engine)
        with directory.update() if directory is not None else nullcontext():
            for key in keys:
                if key in owned:
                    del owned[key]
                    ranks = locations[key]
                    del ranks[rank]
                    if not ranks:
                        del locations[key]
                        if directory is not None and (
                            virtual_engine != 0 or key not in self._live_shard_locations
                        ):
                            directory.remove(key)

    def register_blocks(
        self, virtual_engine: int, block_infos: List[Tuple[int, int]], rank: int
    ):
        # Physical-slot registrations are a separate protocol. Disable the
        # negative shortcut before admitting keys outside the snapshot index.
        directory = self._snapshot_directories.pop(virtual_engine, None)
        if directory is not None:
            directory.close()
        self._snapshot_directory_disabled.add(virtual_engine)
        self._unregister_snapshots(
            virtual_engine, rank, (block_id for _, block_id in block_infos)
        )
        if virtual_engine not in self._hash_to_rank_and_block_id:
            self._hash_to_rank_and_block_id[virtual_engine] = {}
        hash_to_rank_and_block_id = self._hash_to_rank_and_block_id[virtual_engine]

        if virtual_engine not in self._rank_to_hash_and_block_id:
            self._rank_to_hash_and_block_id[virtual_engine] = {}
        rank_to_hash_and_block_id = self._rank_to_hash_and_block_id[virtual_engine]
        if rank not in rank_to_hash_and_block_id:
            rank_to_hash_and_block_id[rank] = set()
        hash_and_block_id = rank_to_hash_and_block_id[rank]

        # Replace-on-register: an engine block id can be reused for new content
        # (its KV cache slot is reallocated), so before registering the new
        # (hash, block_id) mappings, drop any stale (old_hash, block_id) this
        # rank still holds for the same block ids. Without this a stale hash
        # keeps pointing at a block that now holds different KV, and a later
        # query on that hash would load the wrong KV. This also bounds the
        # tracker to one entry per (rank, block_id).
        by_block = self._rank_to_block_hashes.setdefault(virtual_engine, {}).setdefault(
            rank, {}
        )
        incoming: Dict[int, Set[int]] = {}
        for content_hash, block_id in block_infos:
            incoming.setdefault(block_id, set()).add(content_hash)
        for block_id, new_hashes in incoming.items():
            for stale_hash in by_block.get(block_id, set()) - new_hashes:
                hash_and_block_id.discard((stale_hash, block_id))
                stale_entries = hash_to_rank_and_block_id.get(stale_hash)
                if stale_entries is not None:
                    stale_entries.discard((rank, block_id))
                    if not stale_entries:
                        hash_to_rank_and_block_id.pop(stale_hash, None)
            by_block[block_id] = new_hashes

        for hash_content, block_id in block_infos:
            hash_to_rank_and_block_id.setdefault(hash_content, set()).add(
                (rank, block_id)
            )
            hash_and_block_id.add((hash_content, block_id))

    def query_blocks(
        self,
        virtual_engine: int,
        hash_contents: List[Tuple[int, int]],
        exclude_rank: Optional[int] = None,
    ) -> Dict[int, Set[Tuple[int, int, int]]]:
        hash_to_rank_and_block_id = self._hash_to_rank_and_block_id.get(
            virtual_engine, {}
        )
        snapshots = self._snapshot_ranks.get(virtual_engine, {})
        remote: Dict[int, Set[Tuple[int, int, int]]] = {}
        for hash_content, _id in hash_contents:
            snapshot_ranks = [
                rank
                for rank in snapshots.get(hash_content, ())
                if rank not in self._unavailable_ranks and rank != exclude_rank
            ]
            if snapshot_ranks:
                rank = random.choice(snapshot_ranks)
                remote.setdefault(rank, set()).add((hash_content, hash_content, _id))
                continue
            if (
                hash_content in hash_to_rank_and_block_id
            ) and hash_to_rank_and_block_id[hash_content]:
                # exclude ranks that are in the recovery process or the caller's own rank
                rank_and_block_id = [
                    (r, b)
                    for r, b in hash_to_rank_and_block_id[hash_content]
                    if r not in self._unavailable_ranks and r != exclude_rank
                ]
                if rank_and_block_id:
                    # TODO: Randomly select here, and try to distribute requests as evenly as possible.
                    # There may be better methods in the future.
                    rank, block_id = random.choice(rank_and_block_id)
                    if rank not in remote:
                        remote[rank] = {
                            (hash_content, block_id, _id),
                        }
                    else:
                        remote[rank].add((hash_content, block_id, _id))
        return remote

    def unregister_block(self, virtual_engine: int, rank: int, block_id: int):
        self.unregister_blocks(virtual_engine, rank, [block_id])

    def unregister_blocks(self, virtual_engine: int, rank: int, block_ids: List[int]):
        self._unregister_snapshots(virtual_engine, rank, block_ids)
        entries = self._rank_to_hash_and_block_id.get(virtual_engine, {}).get(rank)
        hashes = self._hash_to_rank_and_block_id.get(virtual_engine, {})
        if not entries:
            return
        by_block = self._rank_to_block_hashes.get(virtual_engine, {}).get(rank, {})
        removed = {
            (content_hash, block_id)
            for block_id in set(block_ids)
            for content_hash in by_block.pop(block_id, ())
        }
        entries.difference_update(removed)
        for content_hash, block_id in removed:
            locations = hashes.get(content_hash)
            if locations is not None:
                locations.discard((rank, block_id))
                if not locations:
                    hashes.pop(content_hash, None)

    def unregister_rank(self, rank: int):
        self._gpu_prefixes.pop(rank, None)
        self._routing_prefixes.pop(rank, None)
        for ticket in list(self._live_shard_offers.get(rank, ())):
            self.revoke_live_shard_rows(rank, ticket)
        self._live_shard_offers.pop(rank, None)
        """
        This rank is in the recovery process, and its query results will be excluded.
        """
        self._unavailable_ranks.add(rank)

    def register_rank(self, rank: int):
        """
        After recovery is successful, clear all stale data of the rank and mark the rank as available.
        """
        self._gpu_prefixes.pop(rank, None)
        self._routing_prefixes.pop(rank, None)
        for engine, owned in self._rank_snapshots.items():
            self._unregister_snapshots(engine, rank, list(owned.get(rank, ())))
            owned.pop(rank, None)
        for _, rank_to_hash_and_block_id in self._rank_to_hash_and_block_id.items():
            rank_to_hash_and_block_id.pop(rank, None)
        for rank_to_block_hashes in self._rank_to_block_hashes.values():
            rank_to_block_hashes.pop(rank, None)

        for _, hash_to_rank_and_block_id in self._hash_to_rank_and_block_id.items():
            for _, rank_and_block_id in hash_to_rank_and_block_id.items():
                to_delete = [(r, b) for r, b in rank_and_block_id if r == rank]
                if to_delete:
                    rank_and_block_id.difference_update(to_delete)

        self._unavailable_ranks.discard(rank)


# Keep the old class import and actor UID for existing deployments.
VLLMBlockTracker = BlockTracker
