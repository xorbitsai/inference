# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Replica-local admission hints from vLLM's ordered KV event stream."""

import asyncio
import hashlib
import logging
import math
import os
import tempfile
import threading
from array import array
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _digest(tokens: list[int], salt: Optional[str]) -> bytes:
    # Only the root is salted. Subsequent edges include vLLM's parent hash.
    scope = (salt or "").encode()
    h = hashlib.blake2b(digest_size=16)
    h.update(len(scope).to_bytes(4, "big"))
    h.update(scope)
    h.update(array("I", tokens))
    return h.digest()


class GPUBlocks:
    """Index complete text blocks by group, parent and content, never raw IDs."""

    def __init__(self) -> None:
        self._edges: dict[tuple, Any] = {}
        self._reverse: dict[tuple, tuple] = {}
        self._next: Optional[int] = None
        self._lock = threading.Lock()

    def _clear(self) -> None:
        self._edges.clear()
        self._reverse.clear()

    def reset(self) -> None:
        with self._lock:
            self._clear()
            self._next = None

    def _remove(self, group: int, key: Any) -> None:
        edge = self._reverse.pop((group, key), None)
        if edge is not None and self._edges.get(edge) == key:
            del self._edges[edge]

    def apply(self, sequence: int, events: list) -> None:
        with self._lock:
            if sequence != self._next:
                # A missed removal must never survive a stream gap or restart.
                self._clear()
            self._next = sequence + 1
            for event in events:
                kind = event["type"]
                if kind == "AllBlocksCleared":
                    self._clear()
                    continue
                if event.get("medium") != "GPU" or event.get("locality") == "REMOTE":
                    continue
                group = event.get("group_idx")
                if group is None:
                    self._clear()
                    continue
                if kind == "BlockRemoved":
                    for key in event["block_hashes"]:
                        self._remove(group, key)
                elif kind == "BlockStored":
                    self._store(group, event)
                else:
                    self._clear()

    @staticmethod
    def _event_digest(tokens, parent, extra):
        if extra and (
            parent is not None or len(extra) != 1 or not isinstance(extra[0], str)
        ):
            return None
        return _digest(tokens, extra[0] if extra else None)

    def _store(self, group: int, event: dict) -> None:
        hashes = event["block_hashes"]
        size = event["block_size"]
        tokens = event["token_ids"]
        extras = event.get("extra_keys") or [None] * len(hashes)
        if (
            event.get("lora_name") is not None
            or event.get("lora_id") is not None
            or event.get("lookahead_token_ids")
            or len(tokens) != size * len(hashes)
            or len(extras) != len(hashes)
        ):
            # Sparse/masked stores do not identify every token's block.
            return
        parent = event["parent_block_hash"]
        for i, key in enumerate(hashes):
            extra = extras[i]
            block = tokens[i * size : (i + 1) * size]
            digest = self._event_digest(block, parent, extra)
            if digest is None:
                return
            edge = (group, parent, digest)
            self._remove(group, key)
            self._edges[edge] = key
            self._reverse[group, key] = edge
            parent = key

    def match(
        self, ids: list[int], salt: Optional[str], groups: dict[int, int], images=()
    ) -> int:
        # The last token supplies logits. A hit must cover *all* cache groups
        # at a common block boundary, with no hole in any parent chain.
        if not groups or len(ids) < 2:
            return 0
        end = len(ids) - 1
        alignment = math.lcm(*groups.values())
        with self._lock:
            for group, size in groups.items():
                parent = None
                for i in range(0, end - size + 1, size):
                    digest = _digest(ids[i : i + size], salt if not i else None)
                    if images:
                        from .mm_blocks import image_digest, overlaps

                        digest = image_digest(digest, overlaps(images, i, i + size))
                    parent = self._edges.get((group, parent, digest))
                    if parent is None:
                        end = i
                        break
                end -= end % alignment
                if not end:
                    break
        return end


class KVEvents:
    """Own one private IPC stream for one engine generation."""

    def __init__(self) -> None:
        from ....inference_diagnostics import MM_SHADOW

        self.blocks = GPUBlocks()
        self.mm_blocks = None
        if MM_SHADOW:
            from .mm_blocks import ImageBlocks

            self.mm_blocks = ImageBlocks()
        self._directory = tempfile.TemporaryDirectory(prefix="xinf-kv-")
        self.endpoint = f"ipc://{self._directory.name}/events"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._groups: Optional[dict[int, int]] = None
        self._init_lock = asyncio.Lock()

    @classmethod
    def configure(cls, args: Any) -> Optional["KVEvents"]:
        if (
            not hasattr(args, "kv_events_config")
            or args.kv_events_config is not None
            or getattr(args, "enable_prefix_caching", None) is False
            or getattr(args, "data_parallel_size", 1) != 1
            or getattr(args, "data_parallel_rank", 0) not in (0, None)
        ):
            return None
        try:
            from vllm.config.kv_events import KVEventsConfig

            stream = cls()
            # A long TMPDIR must not break engine startup at zmq.bind().
            path = stream.endpoint.removeprefix("ipc://")
            if len(os.fsencode(path)) > 103:  # Portable Unix socket path limit.
                stream.close()
                return None
            args.kv_events_config = KVEventsConfig(
                enable_kv_cache_events=True,
                publisher="zmq",
                endpoint=stream.endpoint,
                buffer_steps=0,
            )
            return stream
        except (ImportError, OSError, ValueError, TypeError):
            logger.warning("vLLM cache event setup unavailable", exc_info=True)
            return None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._consume, name="prefill-kv", daemon=True
            )
            self._thread.start()

    def _consume(self) -> None:
        # The subscriber and its socket stay on one thread. Never expose
        # prompt tokens or cache salts on a network port or retain a replay log.
        try:
            import msgspec
            import zmq

            with zmq.Context.instance().socket(zmq.SUB) as sock:
                sock.linger = 0
                sock.setsockopt(zmq.SUBSCRIBE, b"")
                with sock.get_monitor_socket(events=zmq.EVENT_DISCONNECTED) as monitor:
                    sock.connect(self.endpoint)
                    poller = zmq.Poller()
                    poller.register(sock, zmq.POLLIN)
                    poller.register(monitor, zmq.POLLIN)
                    while not self._stop.is_set():
                        ready = dict(poller.poll(100))
                        if monitor in ready:
                            break
                        if sock in ready:
                            _, seq, payload = sock.recv_multipart()
                            batch = msgspec.msgpack.decode(payload)
                            self.blocks.apply(int.from_bytes(seq, "big"), batch[1])
                            if self.mm_blocks is not None:
                                self.mm_blocks.observe(
                                    int.from_bytes(seq, "big"), batch[1]
                                )
                            del batch, payload
        except Exception:
            logger.warning("vLLM cache event stream unavailable", exc_info=True)
        finally:
            self._stop.set()
            self.blocks.reset()

    async def match(self, engine: Any, ids: list[int], salt: Optional[str]) -> int:
        if self._stop.is_set():
            return 0
        async with self._init_lock:
            if self._groups is None:
                # Discover all groups once. Inferring them from stores alone
                # overcounts hits when one group never published any blocks.
                metadata = await engine.engine_core.call_utility_async(
                    "get_kv_cache_group_metadata"
                )
                groups = {g["group_idx"]: g["block_size"] for g in metadata}
                if len(groups) != len(metadata) or any(
                    type(size) is not int or size <= 0 for size in groups.values()
                ):
                    return 0
                self._groups = groups
        hit = await asyncio.to_thread(self.blocks.match, ids, salt, self._groups)
        return 0 if self._stop.is_set() else hit

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        self._directory.cleanup()


class SnapshotPrefix:
    """Reuse the ordinary connector's salted, content-addressed block directory."""

    def __init__(
        self, ids: list[int], salt: Optional[str], parallel: Any = None, images=()
    ) -> None:
        self.ids = ids
        self.salt = salt
        self.images = images
        self._parallel = parallel
        self._hashes: list[int] = []

    def _build(self, size: int) -> list[int]:
        from ..xavier.utils import hash_block_tokens

        hashes: list[int] = []
        # vLLM must compute the last token to produce logits.
        for start in range(0, len(self.ids) - size, size):
            extra = None
            if self.images:
                from .mm_blocks import image_hash

                extra = image_hash(self.images, start, start + size)
            hashes.append(
                hash_block_tokens(
                    start == 0,
                    hashes[-1] if hashes else None,
                    self.ids[start : start + size],
                    extra_hash=extra,
                    cache_salt=self.salt if start == 0 else None,
                )
            )
        return hashes

    async def match(self, tracker: Any, config: dict, size: int, local: int) -> int:
        from .xavier.transport import snapshot_gpu_budget

        if not self._hashes:
            self._hashes = await asyncio.to_thread(self._build, size)
        start = local // size
        if start >= len(self._hashes):
            return local
        # Like XavierConnector._snapshot_query_scope, allow the caller's
        # own host snapshots only with LMCache, never a peer-only GPU tier.
        world = config.get("world_size", 0)
        own = config.get("cache_backend", {}).get("name") == "lmcache" and (
            world == 2
            or (world > 2 and snapshot_gpu_budget(config, self._parallel) is None)
        )
        count = await tracker.match_snapshot_prefix(
            config["rank"], self._hashes[start:], own
        )
        if type(count) is not int or not 0 < count <= len(self._hashes) - start:
            return local
        return (start + count) * size
