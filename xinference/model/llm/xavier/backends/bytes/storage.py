# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Bounded immutable CPU pages, without a Torch or Metal dependency."""

import time
import uuid
from collections import OrderedDict

import xoscar as xo

from ...cache_lifecycle import SessionPrefixPolicy
from ...contract import KVCacheContract
from .fragments import CanonicalFragments


class XavierBytesCacheActor(xo.Actor, CanonicalFragments):
    def __init__(self, capacity_bytes: int = 512 * 1024 * 1024):
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("Xavier cache capacity must be a positive integer")
        self.capacity_bytes = capacity_bytes
        self._contract: KVCacheContract | None = None
        self._namespace: str | None = None
        self._page_bytes = 0
        self._pages: OrderedDict[str, bytes] = OrderedDict()
        self._handoffs: dict = {}
        self._sessions = SessionPrefixPolicy()
        self._counts = dict(
            stored_pages=0,
            read_pages=0,
            missed_pages=0,
            evicted_pages=0,
            handoff_reads=0,
            imported_pages=0,
        )

    def configure(self, metadata):
        contract = KVCacheContract.from_dict(metadata)
        if self._contract is not None:
            self._contract.require_match(contract)
        result = self.configure_pages(
            contract.fingerprint, contract.layer_nbytes * contract.num_layers
        )
        self._contract = contract
        self._canonical_contract = contract
        result["deferred_read_refresh"] = True
        return result

    def configure_pages(self, namespace: str, page_bytes: int) -> dict:
        """Register the byte layout of an engine-specific offload cache."""
        if self._namespace is not None and (
            namespace != self._namespace or page_bytes != self._page_bytes
        ):
            raise ValueError("Xavier cache namespace differs between replicas")
        if type(page_bytes) is not int or not 0 < page_bytes <= self.capacity_bytes:
            raise ValueError("Xavier cache budget cannot hold one complete page")
        self._namespace = namespace
        self._page_bytes = page_bytes
        self._capacity = self.capacity_bytes // page_bytes
        return {
            "namespace": namespace,
            "capacity_pages": self._capacity,
            "max_keys": 4096,
        }

    def _validate(self, namespace, keys):
        if self._namespace is None or namespace != self._namespace:
            raise ValueError("Unregistered or incompatible Xavier cache namespace")
        if (
            not isinstance(keys, (list, tuple))
            or len(keys) > 4096
            or any(
                not isinstance(key, str)
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
                for key in keys
            )
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Invalid Xavier page keys")
        self._expire()

    def _expire(self):
        for ticket, entry in list(self._handoffs.items()):
            if entry["deadline"] <= time.monotonic():
                self.release_handoff(ticket)

    def _pinned(self):
        return {key for entry in self._handoffs.values() for key in entry["keys"]}

    def supports_shared_flush(self) -> bool:
        return True

    def flush_shared_cache(self) -> int:
        self._expire()
        if self._handoffs or self._pinned() or getattr(self, "_leases", None):
            raise RuntimeError("Xavier pages are in use")
        count = len(self._pages)
        self._pages.clear()
        self._counts["evicted_pages"] += count
        return count

    def get_cache_sessions(self, session_ids):
        return self._sessions.registry.get(session_ids)

    def bind_cache_session(self, session, keys):
        return self._sessions.bind(session, keys)

    def update_cache_session(self, session):
        accepted = self._sessions.registry.update(session)
        self._order_waiting_prefixes()
        return accepted

    def _order_waiting_prefixes(self):
        self._touch(self._sessions.waiting_keys())

    def _touch(self, keys):
        for key in keys:
            if key in self._pages:
                self._pages.move_to_end(key)

    def _validate_put(self, namespace, keys, pages, start):
        self._validate(namespace, keys)
        if (
            type(start) is not int
            or not 0 <= start <= len(keys)
            or len(keys) - start != len(pages)
            or any(
                type(page) is not bytes or len(page) != self._page_bytes
                for page in pages
            )
        ):
            raise ValueError("Xavier page geometry differs from its contract")

    def put(self, namespace, keys, pages, start=0, protected_tail=None):
        self._validate_put(namespace, keys, pages, start)
        if len(keys) > self._capacity:
            return [False] * len(keys)
        # Reject a continuation before changing residency or recency if any of
        # its preceding pages have left the cache.
        if any(key not in self._pages for key in keys[:start]):
            return [False] * len(keys)
        pinned = self._pinned()
        self._order_waiting_prefixes()
        # Refresh an aged prefix before inserting any suffix pages. Otherwise
        # insertion can evict this chain's own head before the final refresh.
        self._touch(reversed(keys[:start]))
        suffix = list(zip(keys[start:], pages))
        if protected_tail is None:
            suffix.reverse()
        else:
            # An imported partial page has a different key from its extension.
            # Protect both it and its ancestors for this write only, then admit
            # the longest usable continuation in prefix order.
            pinned.update(keys[:start])
            pinned.add(protected_tail)
        for key, page in suffix:
            if key not in self._pages:
                if len(self._pages) >= self._capacity:
                    victim = next((k for k in self._pages if k not in pinned), None)
                    if victim is None:
                        continue
                    self._pages.pop(victim)
                    self._counts["evicted_pages"] += 1
                self._pages[key] = page
                self._counts["stored_pages"] += 1
            if protected_tail is not None:
                pinned.add(key)
        # Touch the whole chain, including its already cached prefix, so suffix
        # publication also keeps heads newer than tails. Pages remain immutable.
        self._touch(reversed(keys))
        self._order_waiting_prefixes()
        return [key in self._pages for key in keys]

    def get(self, namespace, keys, *, refresh=True):
        self._validate(namespace, keys)
        pages = []
        for key in keys:
            if key not in self._pages:
                self._counts["missed_pages"] += 1
                break
            pages.append(self._pages[key])
        # Keep chain heads newer than tails so eviction preserves usable prefixes.
        if refresh:
            for key in reversed(keys[: len(pages)]):
                self._pages.move_to_end(key)
        self._counts["read_pages"] += len(pages)
        return pages

    def touch(self, namespace, keys):
        self._validate(namespace, keys)
        self._touch(reversed(keys))

    def exists(self, namespace, keys):
        self._validate(namespace, keys)
        for index, key in enumerate(keys):
            if key not in self._pages:
                return index
        return len(keys)

    def contains(self, namespace, keys):
        self._validate(namespace, keys)
        return [key in self._pages for key in keys]

    def record_import(self, namespace, pages):
        self._validate(namespace, [])
        if type(pages) is not int or pages <= 0:
            raise ValueError("Imported page count must be positive")
        self._counts["imported_pages"] += pages

    def prepare_handoff(self, namespace, keys):
        self._validate(namespace, keys)
        pinned = self._pinned().union(keys)
        if len(pinned) > self._capacity:
            raise RuntimeError("Xavier cache budget cannot hold the active PD prefixes")
        # Reserve absent pages before P allocates or acknowledges a handoff.
        while len(set(self._pages).union(pinned)) > self._capacity:
            victim = next(k for k in self._pages if k not in pinned)
            self._pages.pop(victim)
            self._counts["evicted_pages"] += 1
        ticket = uuid.uuid4().hex
        self._handoffs[ticket] = dict(
            keys=list(keys), deadline=time.monotonic() + 300, claimed=False
        )
        return ticket

    def get_handoff(self, namespace, keys, ticket):
        self._validate(namespace, keys)
        entry = self._handoffs.get(ticket)
        if (
            entry is None
            or entry["keys"] != list(keys)
            or entry["claimed"]
            or any(key not in self._pages for key in keys)
        ):
            raise ValueError(
                "Missing, incomplete or already consumed Xavier PD handoff"
            )
        entry["claimed"] = True
        pages = [self._pages[key] for key in keys]
        for key in reversed(keys):
            self._pages.move_to_end(key)
        self._counts["read_pages"] += len(pages)
        self._counts["handoff_reads"] += 1
        return pages

    def handoff_ready(self, namespace, keys, ticket):
        self._validate(namespace, keys)
        entry = self._handoffs.get(ticket)
        if entry is None or entry["keys"] != list(keys) or entry["claimed"]:
            raise ValueError("Missing or already consumed Xavier PD handoff")
        return all(key in self._pages for key in keys)

    def release_handoff(self, ticket):
        self._handoffs.pop(ticket, None)

    def get_stats(self):
        self._expire()
        return {
            **self._counts,
            "namespace": self._namespace,
            "pages": len(self._pages),
            "used_bytes": len(self._pages) * self._page_bytes,
            "capacity_bytes": self.capacity_bytes,
            "active_handoffs": len(self._handoffs),
        }


class XavierReplicaCacheActor(XavierBytesCacheActor):
    """Protect a donor's complete inventory in the shared native CPU cache."""

    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes)
        self._leases: dict[str, tuple[set[str], float]] = {}

    def _expire(self):
        super()._expire()
        now = time.monotonic()
        for lease, (_, deadline) in list(self._leases.items()):
            if deadline <= now:
                del self._leases[lease]

    def _pinned(self):
        return super()._pinned().union(*(keys for keys, _ in self._leases.values()))

    def begin_scale_in(self) -> str:
        self._expire()
        lease = uuid.uuid4().hex
        self._leases[lease] = (set(), time.monotonic() + 180)
        return lease

    def prepare_scale_in(self, namespace: str, keys: list[str], lease: str) -> bool:
        self._validate(namespace, keys)
        held = self._leases.get(lease)
        if held is None or len(self._pinned().union(keys)) > self._capacity:
            return False
        # Pin both hits and future inserts before the first copy. A regular
        # put can only evict pages outside this union, including across batches.
        held[0].update(keys)
        return True

    def verified_pages(self, namespace: str, keys: list[str]) -> list[bool]:
        return self.contains(namespace, keys)

    def reserve_scale_in(self, namespace: str, keys: list[str], lease: str) -> bool:
        self._validate(namespace, keys)
        held = self._leases.get(lease)
        if (
            held is None
            or not held[0].issuperset(keys)
            or not all(key in self._pages for key in keys)
        ):
            return False
        return self.renew_scale_in(lease)

    def renew_scale_in(self, lease: str) -> bool:
        self._expire()
        held = self._leases.get(lease)
        if held is None:
            return False
        self._leases[lease] = (held[0], time.monotonic() + 180)
        return True

    def release_scale_in(self, lease: str) -> None:
        self._leases.pop(lease, None)
