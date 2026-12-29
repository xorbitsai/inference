# Licensed under the Apache License, Version 2.0
"""Image block identities for the connector and the independent shadow index."""

import hashlib

from .prefill_cache import GPUBlocks, _digest


def overlaps(images, start, end):
    return [
        (identifier, offset - start)
        for offset, length, identifier in images
        if offset < end and offset + length > start
    ]


def image_hash(images, start, end):
    import xxhash

    items = overlaps(images, start, end)
    return xxhash.xxh64_intdigest(repr(items).encode()) if items else None


def image_digest(base, items):
    if not items:
        return base
    return hashlib.blake2b(base + repr(items).encode(), digest_size=16).digest()


class ImageBlocks(GPUBlocks):
    @staticmethod
    def _event_digest(tokens, parent, extra):
        items = []
        salt = None
        for key in extra or ():
            if isinstance(key, str) and parent is None and salt is None:
                salt = key
            elif (
                isinstance(key, (tuple, list))
                and len(key) == 2
                and isinstance(key[0], str)
                and type(key[1]) is int
            ):
                items.append(tuple(key))
            else:
                return None
        return image_digest(_digest(tokens, salt), items)

    def observe(self, sequence, events):
        try:
            self.apply(sequence, events)
        except Exception:
            self.reset()
