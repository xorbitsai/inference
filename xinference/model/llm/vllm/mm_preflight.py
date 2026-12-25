# Copyright 2022-2026 Xinference Holdings Pte. Ltd
# Licensed under the Apache License, Version 2.0.
"""Coalesce concurrent, identical inline-image counts on one model actor."""

import asyncio
import copy
import hashlib
import json
import re
from dataclasses import dataclass

from .... import inference_diagnostics
from ....cache_isolation import validate_cache_salt

_MAX_FLIGHTS = 32
_MAX_CALLERS = 128
_MAX_CHARS = 2 << 20
_INLINE_IMAGE = re.compile(r"data:image/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}")


def _plain_dict(value) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _eligible(messages, config) -> bool:
    # Stick to plain JSON with unambiguous types. In particular, never share
    # tools, adapters, processor/template overrides, or mutable media URLs.
    if not _plain_dict(config) or config.keys() - {
        "cache_salt",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stream",
        "stream_options",
        "priority",
    }:
        return False
    salt = config.get("cache_salt")
    if type(salt) is not str or not validate_cache_salt(salt) or not salt.strip():
        return False
    for name, value in config.items():
        if name == "stream_options":
            if (
                not _plain_dict(value)
                or value.keys() - {"include_usage", "continuous_usage_stats"}
                or not all(type(v) is bool for v in value.values())
            ):
                return False
        elif name != "cache_salt" and type(value) not in (bool, float, int):
            return False
    if type(messages) is not list or len(messages) != 1:
        return False
    msg = messages[0]
    if (
        not _plain_dict(msg)
        or msg.keys() != {"role", "content"}
        or type(msg["role"]) is not str
        or msg["role"] != "user"
    ):
        return False
    parts = msg["content"]
    if type(parts) is not list or not 2 <= len(parts) <= 16:
        return False
    images = chars = 0
    for part in parts:
        if not _plain_dict(part) or type(part.get("type")) is not str:
            return False
        if part.get("type") == "text" and part.keys() == {"type", "text"}:
            text = part["text"]
            if type(text) is not str or not text:
                return False
            chars += len(text)
        elif part.get("type") == "image_url" and part.keys() == {"type", "image_url"}:
            image = part["image_url"]
            if not _plain_dict(image) or image.keys() != {"url"}:
                return False
            url = image["url"]
            if (
                type(url) is not str
                or len(url) > _MAX_CHARS
                or not _INLINE_IMAGE.fullmatch(url)
                or (len(url) - url.index(",") - 1) % 4
            ):
                return False
            if images:
                return False
            images += 1
            chars += len(url)
        else:
            return False
    return images == 1 and chars <= _MAX_CHARS


def _same_input(current, snapshot) -> bool:
    # Match JSON types and field order without encoding the image a second time.
    if type(current) is not type(snapshot):
        return False
    if type(snapshot) is dict:
        return len(current) == len(snapshot) and all(
            type(k) is str and k == name and _same_input(v, value)
            for (k, v), (name, value) in zip(current.items(), snapshot.items())
        )
    if type(snapshot) is list:
        return len(current) == len(snapshot) and all(
            _same_input(a, b) for a, b in zip(current, snapshot)
        )
    if type(snapshot) is float:
        return current.hex() == snapshot.hex()  # Distinguish signed zeros.
    return current == snapshot


@dataclass
class _Flight:
    task: asyncio.Task
    inputs: tuple
    callers: int = 0


async def _run(model, messages, config):
    # Never let store() add a caller's handle metadata to the shared result.
    data: dict = {}
    token = inference_diagnostics.mm_preflight.set(data)
    try:
        return await model.async_count_tokens(messages, config), data
    finally:
        inference_diagnostics.mm_preflight.reset(token)


def _key(model, messages, config, capture):
    try:
        if (
            inference_diagnostics.mm_preflight.get() is not capture
            or type(model._scheduler_generation) is not int
            or not _eligible(messages, config)
        ):
            return None
        # Preserve the entire input, including dictionary order, in the digest.
        raw = json.dumps(
            (messages, config),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
        return model._scheduler_generation, hashlib.sha256(raw).digest()
    except (AttributeError, TypeError, ValueError, RecursionError):
        return None


async def count(model, messages, config, capture: dict) -> int:
    """Share only work still in progress. Each caller owns its capture and handle."""
    native = model.async_count_tokens
    key = _key(model, messages, config, capture)
    if key is None:
        return await native(messages, config)
    active = vars(model).setdefault("_mm_preflight_running", {})
    flight = active.get(key)
    joined = flight is not None and not flight.task.done()
    if not joined:
        if len(active) >= _MAX_FLIGHTS:
            return await native(messages, config)
        # Snapshot before yielding. async_count_tokens works on its own copies
        # so this snapshot stays read-only for the duration of the flight.
        inputs = copy.deepcopy((messages, config))
        flight = active[key] = _Flight(
            asyncio.create_task(_run(model, *inputs)), inputs
        )

        def done(task):
            if active.get(key) is flight:
                del active[key]
            if not task.cancelled():
                task.exception()  # The last caller may already have left.

        flight.task.add_done_callback(done)
    elif flight.callers >= _MAX_CALLERS:
        return await native(messages, config)

    def unchanged():
        return (
            key[0] == model._scheduler_generation
            and _same_input(messages, flight.inputs[0])
            and _same_input(config, flight.inputs[1])
        )

    flight.callers += 1
    try:
        result, data = await asyncio.shield(flight.task)
    except Exception:
        if not joined and unchanged():
            raise
        # Native validation failures belong to the originating request.
    else:
        if (not joined or data.get("images")) and unchanged():
            capture.update(data, mm_joined=int(joined))
            return result
    finally:
        flight.callers -= 1
        if not flight.callers and not flight.task.done():
            if active.get(key) is flight:
                del active[key]
            flight.task.cancel()

    return await native(messages, config)
