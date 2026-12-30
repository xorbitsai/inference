# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""P/D rendezvous metadata. KV payloads never pass through this actor."""

import asyncio
import heapq
import struct
import time

import xoscar as xo

from .settings import transfer_timeout

MAX_BINDING_BYTES = 64 << 20


class XavierPDDirectory(xo.StatelessActor):
    def __init__(self):
        super().__init__()
        self.namespace = None
        self.contract = None
        self.rooms = {}
        self._deadlines: list[tuple[float, int]] = []
        self.completed_requests = 0
        self.gpu_bytes = 0
        self.host_bytes = 0
        self.imported_tokens = 0
        self.peers = {}
        self.parallel_peers = {}
        self.parallel_topology = None
        self.parallel_requests = {}
        self.request_bindings = {}
        self._binding_bytes = 0
        self.room_bindings = {}

    def bind_request(self, replica, salt_id, room, tokens, role, heterogeneous=False):
        from ...xavier.parallel import ParallelKV
        from ...xavier.pd_contract import prompt_digest

        self._expire()
        if self.parallel_topology is None or not (
            (type(salt_id) is int and -(2**63) <= salt_id < 2**64)
            or (
                type(salt_id) is str
                and len(salt_id) == 32
                and all(c in "0123456789abcdef" for c in salt_id)
            )
        ):
            raise ValueError("Invalid Xavier distributed request identity")
        plan = ParallelKV(*self.parallel_topology)
        if any(type(token) is not int or not 0 <= token < 2**32 for token in tokens):
            raise ValueError("Invalid Xavier request token IDs")
        digest = prompt_digest(list(tokens))
        for shard in range(plan.size):
            state = self.rooms.get(plan.room(room, shard))
            if (
                state is None
                or role not in state["roles"]
                or state["ranks"].get(role) != plan.replica_rank(replica, shard)
                or state["prompt_hash"] != digest
            ):
                raise ValueError("Unprepared Xavier distributed request")
        key = replica, salt_id
        raw = struct.pack(f"<{len(tokens)}I", *tokens)
        if (
            key in self.request_bindings
            or len(self.request_bindings) >= 4096
            or self._binding_bytes + len(raw) > MAX_BINDING_BYTES
        ):
            raise ValueError(
                "Xavier distributed request registry is full or duplicated"
            )
        self.request_bindings[key] = {
            "tokens": raw,
            "role": role,
            "room": room,
            "heterogeneous": bool(heterogeneous),
        }
        self._binding_bytes += len(raw)
        self.room_bindings.setdefault(room, set()).add(key)

    def request_binding(self, replica, salt_id):
        self._expire()
        return self.request_bindings.get((replica, salt_id))

    def unbind_request(self, replica, salt_id):
        key = replica, salt_id
        entry = self.request_bindings.pop(key, None)
        if entry is not None:
            self._binding_bytes -= len(entry["tokens"])
            bindings = self.room_bindings.get(entry["room"], set())
            bindings.discard(key)
            if not bindings:
                self.room_bindings.pop(entry["room"], None)

    def register_parallel_peer(self, replica, shard, topology, coverage, address):
        from ...xavier.parallel import ParallelKV

        plan = ParallelKV(*topology)
        if plan.size == 1 or not 0 <= shard < plan.size:
            raise ValueError("Invalid Xavier parallel peer")
        if self.parallel_topology not in (None, tuple(topology)):
            raise ValueError("Xavier parallel peer topology differs")
        if self.contract is None or not isinstance(coverage, dict):
            raise ValueError("Missing Xavier parallel model contract")
        from ...xavier.contract import KVCacheContract

        _, expected = plan.fragment(
            KVCacheContract.from_dict(self.contract), shard, coverage.get("layers", ())
        )
        if expected != coverage:
            raise ValueError("Invalid Xavier parallel head coverage")
        for (peer, index), previous in self.parallel_peers.items():
            if index == shard and previous != coverage:
                raise ValueError("Xavier parallel peer layer or head coverage differs")
        selected = {
            index: value
            for (peer, index), value in self.parallel_peers.items()
            if peer == replica
        }
        selected[shard] = coverage
        if len(selected) == plan.size:
            for stage in range(plan.pp):
                fragments = [
                    selected[stage * plan.tp + rank] for rank in range(plan.tp)
                ]
                if any(
                    fragment["layers"] != fragments[0]["layers"]
                    for fragment in fragments
                ):
                    raise ValueError(
                        "Xavier tensor ranks disagree about pipeline layers"
                    )
            layers = [
                layer
                for stage in range(plan.pp)
                for layer in selected[stage * plan.tp]["layers"]
            ]
            if self.contract is not None and layers != list(
                range(self.contract["num_layers"])
            ):
                raise ValueError("Xavier pipeline ranks do not cover every model layer")
        self.register_peer(plan.replica_rank(replica, shard), address)
        self.parallel_topology = tuple(topology)
        self.parallel_peers[replica, shard] = coverage

    def prepare_parallel(
        self,
        room,
        namespace,
        prompt_hash,
        role,
        rank,
        topology,
        timeout=None,
        prompt_tokens=None,
    ):
        from ...xavier.parallel import ParallelKV

        plan = ParallelKV(*topology)
        self._expire()
        if (
            self.parallel_topology != tuple(topology)
            or sum(peer == rank for peer, _ in self.parallel_peers) != plan.size
        ):
            raise ValueError("Xavier parallel replica has not registered every rank")
        rooms = [plan.room(room, shard) for shard in range(plan.size)]
        previous = {
            key: (
                state,
                {**state, "roles": list(state["roles"]), "ranks": dict(state["ranks"])},
            )
            for key in rooms
            if (state := self.rooms.get(key)) is not None
        }
        parent = self.parallel_requests.get(room)
        self.parallel_requests.setdefault(
            room, {"active": set(rooms), "done": set(), "counted": False}
        )
        try:
            for shard, fragment_room in enumerate(rooms):
                self.prepare(
                    fragment_room,
                    namespace,
                    prompt_hash,
                    role,
                    plan.replica_rank(rank, shard),
                    timeout,
                    prompt_tokens,
                )
                self.rooms[fragment_room]["parallel_parent"] = room
        except BaseException:
            for fragment_room in rooms:
                old = previous.get(fragment_room)
                current = self.rooms.get(fragment_room)
                if old is not None and current is old[0]:
                    current.clear()
                    current.update(old[1])
                else:
                    # New rooms were not published; do not wake existing peers.
                    self.rooms.pop(fragment_room, None)
            if parent is None:
                self.parallel_requests.pop(room, None)
            # A compaction during admission may have discarded the deadlines
            # of the first role. Restore its timers along with the rooms.
            self._rebuild_deadlines()
            raise

    async def parallel_control(self, method, room, topology, *args):
        from ...xavier.parallel import ParallelKV, drain_all

        if method not in {
            "wait_complete",
            "check",
            "renew_completed",
            "release",
            "source",
        }:
            raise ValueError("Invalid Xavier parallel control operation")
        plan = ParallelKV(*topology)

        async def call(shard):
            result = getattr(self, method)(plan.room(room, shard), *args)
            return await result if asyncio.iscoroutine(result) else result

        results = await drain_all(call(shard) for shard in range(plan.size))
        if method == "source":
            return results if all(result is not None for result in results) else None
        return all(results) if method != "release" else None

    async def parallel_source_control(
        self, method, room, topology, actor_uid, replica, *args
    ):
        from ...xavier.parallel import ParallelKV, drain_all

        if method not in {"abort", "finalize"}:
            raise ValueError("Invalid Xavier producer control operation")
        plan = ParallelKV(*topology)

        async def call(shard):
            fragment = plan.room(room, shard)
            rank = plan.replica_rank(replica, shard)
            address = self.peers.get(rank)
            if address is None:
                raise RuntimeError("Xavier parallel producer rank is unavailable")
            ref = await xo.actor_ref(address=address, uid=f"{actor_uid}-{rank}")
            return await getattr(ref, method)(fragment, *args)

        return await drain_all(call(shard) for shard in range(plan.size))

    async def __pre_destroy__(self):
        for room in list(self.rooms):
            self._drop(room)

    def register_peer(self, rank, address):
        if rank in self.peers and self.peers[rank] != address:
            raise ValueError(
                "SGLang Xavier GPU replica restarted; relaunch the deployment"
            )
        self.peers[rank] = address

    def unregister_peer(self, rank, address=None):
        if rank not in self.peers or (
            address is not None and self.peers[rank] != address
        ):
            return False
        del self.peers[rank]
        if self.parallel_topology is not None:
            from ...xavier.parallel import ParallelKV

            plan = ParallelKV(*self.parallel_topology)
            for replica, shard in list(self.parallel_peers):
                if plan.replica_rank(replica, shard) == rank:
                    del self.parallel_peers[replica, shard]
        for room, state in list(self.rooms.items()):
            if (
                rank in state["ranks"].values()
                or (state["source"] or {}).get("rank") == rank
            ):
                self._drop(room)
        return True

    def configure(self, namespace, contract=None):
        if self.namespace is not None and namespace != self.namespace:
            if self.contract is not None and contract is not None:
                from ...xavier.contract import KVCacheContract

                KVCacheContract.from_dict(self.contract).require_match(
                    KVCacheContract.from_dict(contract)
                )
            raise ValueError("SGLang Xavier GPU KV namespaces differ between replicas")
        self.namespace = namespace
        if contract is not None:
            self.contract = contract

    def _rebuild_deadlines(self):
        self._deadlines = [(s["deadline"], room) for room, s in self.rooms.items()]
        heapq.heapify(self._deadlines)

    def _extend(self, room, state, timeout):
        deadline = time.monotonic() + timeout
        if "deadline" in state and state["deadline"] >= deadline:
            return
        state["deadline"] = deadline
        heapq.heappush(self._deadlines, (deadline, room))
        # Renewals and early releases leave stale entries. Bound the heap
        # without retaining event objects or scanning on every heartbeat.
        if len(self._deadlines) > 2 * len(self.rooms) + 64:
            self._rebuild_deadlines()

    def _expire(self):
        now = time.monotonic()
        while self._deadlines and self._deadlines[0][0] <= now:
            deadline, room = heapq.heappop(self._deadlines)
            state = self.rooms.get(room)
            # A renewed lease or a reused room may have a later deadline.
            if state is not None and state["deadline"] == deadline:
                self._drop(room)

    def _drop(self, room):
        state = self.rooms.pop(room, None)
        if state is not None:
            if not self.rooms:
                self._deadlines.clear()
            parent_id = state.get("parallel_parent")
            parent = self.parallel_requests.get(parent_id)
            if parent is not None:
                parent["active"].discard(room)
                if not parent["active"]:
                    self.parallel_requests.pop(parent_id, None)
                    for replica, salt in list(self.room_bindings.get(parent_id, ())):
                        self.unbind_request(replica, salt)
            state["source_ready"].set()
            state["complete_ready"].set()

    def prepare(
        self,
        room,
        namespace,
        prompt_hash,
        role,
        rank=None,
        timeout=None,
        prompt_tokens=None,
    ):
        self._expire()
        if namespace != self.namespace or role not in ("prefill", "decode"):
            raise ValueError("Unregistered SGLang Xavier PD namespace or role")
        if type(room) is not int or not 0 < room < 2**63:
            raise ValueError("Invalid SGLang Xavier bootstrap room")
        timeout = transfer_timeout(timeout)
        state = self.rooms.get(room)
        if state is None:
            if len(self.rooms) >= 4096:
                raise RuntimeError("Too many active SGLang Xavier PD requests")
            state = self.rooms[room] = dict(
                prompt_hash=prompt_hash,
                prompt_tokens=prompt_tokens,
                roles=[],
                source=None,
                completed=False,
                source_ready=asyncio.Event(),
                complete_ready=asyncio.Event(),
                timeout=timeout,
                ranks={},
                finished=[],
            )
        if state["prompt_hash"] != prompt_hash or role in state["roles"]:
            raise ValueError("SGLang Xavier PD prompt mismatch or duplicate role")
        if prompt_tokens is not None:
            if state["prompt_tokens"] not in (None, prompt_tokens):
                raise ValueError("Cross-engine Xavier prompt length differs")
            state["prompt_tokens"] = prompt_tokens
        self._extend(room, state, timeout)
        state["timeout"] = max(state["timeout"], timeout)
        state["roles"].append(role)
        if rank is not None:
            state["ranks"][role] = rank

    def publish_source(self, room, source):
        self._expire()
        state = self.rooms.get(room)
        if state is None or "prefill" not in state["roles"] or state["source"]:
            raise ValueError("Unprepared or duplicate SGLang Xavier producer")
        state["source"] = source
        state["source_ready"].set()

    async def _wait(self, room, event):
        self._expire()
        state = self.rooms.get(room)
        if state is None:
            raise RuntimeError("SGLang Xavier PD handoff expired or was cancelled")
        await asyncio.wait_for(
            state[event].wait(), timeout=max(0, state["deadline"] - time.monotonic())
        )
        self._expire()
        if self.rooms.get(room) is not state:
            raise RuntimeError("SGLang Xavier PD handoff expired or was cancelled")
        return state

    async def wait_source(self, room):
        return (await self._wait(room, "source_ready"))["source"]

    async def wait_complete(self, room):
        return (await self._wait(room, "complete_ready"))["completed"]

    def source(self, room):
        self._expire()
        state = self.rooms.get(room)
        if state is None:
            raise RuntimeError("SGLang Xavier PD handoff expired or was cancelled")
        return state["source"]

    def complete(self, room, gpu_bytes, imported_tokens=None, host_bytes=0):
        self._expire()
        state = self.rooms.get(room)
        if state is None or set(state["roles"]) != {"prefill", "decode"}:
            raise RuntimeError("SGLang Xavier PD request is unavailable")
        if not state["completed"]:
            self.gpu_bytes += gpu_bytes
            self._extend(room, state, state["timeout"])
            self.host_bytes += host_bytes
            tokens = (
                imported_tokens
                if imported_tokens is not None
                else (state["prompt_tokens"] or 0)
            )
            parent = self.parallel_requests.get(state.get("parallel_parent"))
            if parent is None:
                self.completed_requests += 1
                self.imported_tokens += tokens
            else:
                parent["done"].add(room)
                from ...xavier.parallel import ParallelKV

                if (
                    len(parent["done"]) == ParallelKV(*self.parallel_topology).size
                    and not parent["counted"]
                ):
                    self.completed_requests += 1
                    self.imported_tokens += tokens
                    parent["counted"] = True
        state["completed"] = True
        state["complete_ready"].set()

    def renew_completed(self, room):
        self._expire()
        state = self.rooms.get(room)
        if state is None:
            return False
        if state["completed"]:
            self._extend(room, state, state["timeout"])
        return True

    def request_info(self, room):
        self._expire()
        state = self.rooms.get(room)
        if state is None:
            raise RuntimeError("Cross-engine Xavier handoff is unavailable")
        return dict(prompt_tokens=state["prompt_tokens"])

    def check(self, room):
        self._expire()
        state = self.rooms.get(room)
        return bool(state and state["completed"])

    def release(self, room, role=None):
        state = self.rooms.get(room)
        if state is None:
            return
        if role is None:
            self._drop(room)
        else:
            state["finished"].append(role)
            if set(state["finished"]) == {"prefill", "decode"}:
                self._drop(room)

    def get_stats(self):
        self._expire()
        return dict(
            namespace=self.namespace,
            active_handoffs=len(self.rooms),
            completed_requests=self.completed_requests,
            gpu_bytes=self.gpu_bytes,
            host_bytes=self.host_bytes,
            imported_tokens=self.imported_tokens,
            peers=self.peers,
        )
