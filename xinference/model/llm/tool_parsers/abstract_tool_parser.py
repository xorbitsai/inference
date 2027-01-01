import ast
import functools
import hashlib
import json
import re
import threading
from collections import OrderedDict, deque
from contextvars import ContextVar
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Pattern,
    Set,
    Tuple,
)

# Tools of the request whose output is being parsed. One parser instance serves
# every request to a model, so the chat helpers set this around each parse call
# instead of storing the tools on the parser.
request_tools_var: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar(
    "request_tools", default=None
)


# State of the request whose output is being parsed (the dict the chat helpers
# keep for the request), or None when the caller keeps none. What a stream owes
# its request, such as the text that was held back, lives there: the progress a
# parser caches under the text can be dropped or evicted by other streams.
request_tool_state_var: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "request_tool_state", default=None
)


# Whether the output being flushed ended at the token limit (finish reason
# ``length``) and not because the model stopped. A text cut off at the limit may
# end inside a tool call, and what it holds then is part of that call, not
# content. Set by the flush that reads the complete output; a caller that does
# not know why the output ended reads it as stopped.
output_truncated_var: ContextVar[bool] = ContextVar("output_truncated", default=False)


# Whether the rendered generation prompt ends inside an open reasoning block
# (for example, ``<think>\n`` on MiniMax-M2.7 or ``<mm:think>`` on MiniMax-M3
# with ``thinking_mode="enabled"``), so output can start inside reasoning
# without repeating the opening tag. Cleared when a reasoning parser already
# strips reasoning before the tool parser runs.
prompt_opens_reasoning_var: ContextVar[bool] = ContextVar(
    "prompt_opens_reasoning", default=False
)


def flush_with_finish_reason(flush: Callable[..., Any]) -> Callable[..., Any]:
    """
    Let ``flush(self, text)``, which reads the complete output of a stream,
    know why the output ended: the wrapper takes the finish reason as well and
    sets ``output_truncated_var`` while ``flush`` runs.
    """

    @functools.wraps(flush)
    def wrapper(self: Any, text: str, finish_reason: Optional[str] = None) -> Any:
        token = output_truncated_var.set(finish_reason == "length")
        try:
            return flush(self, text)
        finally:
            output_truncated_var.reset(token)

    return wrapper


class ToolArgumentsDelta(NamedTuple):
    """An already serialized fragment of OpenAI function arguments."""

    value: str


# Where progress is saved: the length of the text it was reached on and the
# digest of that text. The entry is the progress of each kind of reader.
_Key = Tuple[int, bytes]


class _Prefix:
    """The first ``length`` characters of a text, known by their digest."""

    __slots__ = ("length", "hasher")

    def __init__(self, text: str, length: int, hasher: Any = None) -> None:
        self.length = length
        self.hasher = hasher or hashlib.sha256(_encode(text[:length]))

    def key(self) -> _Key:
        return self.length, self.hasher.digest()

    def extended(self, text: str) -> _Key:
        """Return the key of ``text``, whose first characters are this prefix."""
        hasher = self.hasher.copy()
        hasher.update(_encode(text[self.length :]))
        self._chain(text, hasher)
        return len(text), hasher.digest()

    @staticmethod
    def _chain(text: str, hasher: Any) -> None:
        # The request keeps the digest state of the text it streamed so far, so
        # the next delta does not hash that text again
        state = request_tool_state_var.get()
        if state is not None:
            state["prefix_chain"] = (text, hasher)


def _encode(text: str) -> bytes:
    # UTF-8 encodes each character on its own, so the digest of a text is the
    # same whether it is read at once or piece by piece
    return text.encode("utf-8", "surrogatepass")


class _StreamProgress:
    """
    How far each stream's text has been read, kept by the parser that reads it.

    One parser instance serves every request to a model, and a streaming parse
    sees only the text so far, so the parser cannot store the progress of "this
    stream". It saves it under the text it was reached on, and a later call
    finds it by the text before its delta.

    The cache does not use full response text as a key. Some scanners keep
    pending text in their progress until a frame boundary is resolved. Progress is saved under the length of
    the text and its SHA-256 digest, so a call finds the progress of exactly
    the text that its delta extends. Equal digests of texts of one length mean
    equal texts (a collision would take 2**128 work, so another stream, or text
    that was not appended to, cannot be mistaken for it), and no progress of
    another stream is ever used. The caller reads from the start instead, and
    the entry stays for the stream it belongs to. The request keeps the digest
    state of the text it read (``request_tool_state_var``), so a delta hashes only
    its own text; a caller that keeps no request state hashes the text before
    each delta again.

    A stream keeps one entry, which it replaces on each delta. The entry it
    used is kept a little longer, for a stream whose text is the same (two
    requests with the same prompt and sampling), and entries of streams that
    went away are dropped oldest first. A stream that finishes drops its entry (see ``drop``).
    """

    # Entries kept, one for each stream that is being read
    LIMIT = 1024
    # Entries kept after they were used
    USED = 64

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._saved: "OrderedDict[_Key, Dict[Hashable, Any]]" = OrderedDict()
        self._used: "Deque[Tuple[_Key, Hashable, Any]]" = deque(maxlen=self.USED)
        # The last prefix made: the readers of one delta ask for the same one
        self._last: Optional[Tuple[str, _Prefix]] = None

    def prefix(self, text: str, length: int) -> _Prefix:
        """Return the first ``length`` characters of ``text``."""
        last = self._last
        if last is not None and last[0] is text and last[1].length == length:
            return last[1]
        chain = None
        state = request_tool_state_var.get()
        if state is not None:
            chain = state.get("prefix_chain")
        if chain is not None and len(chain[0]) == length and text.startswith(chain[0]):
            # The text before this delta is the one the request hashed last
            prefix = _Prefix(text, length, chain[1])
        else:
            prefix = _Prefix(text, length)
        self._last = (text, prefix)
        return prefix

    def take(self, kind: Hashable, prefix: _Prefix) -> Any:
        """
        Return the progress saved for ``prefix``, or None when there is none.
        """
        key = prefix.key()
        with self._lock:
            entry = self._saved.get(key)
            if entry is not None and kind in entry:
                value = entry.pop(kind)
                self._used.append((key, kind, value))
                if not entry:
                    del self._saved[key]
                return value
            for used_key, used_kind, value in self._used:
                if used_key == key and used_kind == kind:
                    return value
        return None

    def save(self, kind: Hashable, prefix: _Prefix, text: str, value: Any) -> None:
        """Save ``value`` as the progress of ``text``, which extends ``prefix``."""
        key = prefix.extended(text)
        with self._lock:
            self._saved.setdefault(key, {})[kind] = value
            self._saved.move_to_end(key)
            while len(self._saved) > self.LIMIT:
                self._saved.popitem(last=False)

    def drop(
        self, text: str, *, keep: Optional[Callable[[Hashable], bool]] = None
    ) -> None:
        """Drop saved progress for this text unless its kind matches keep.

        Recently used entries remain available to streams with the same text.
        """
        key = _Prefix(text, len(text)).key()
        self._last = None
        with self._lock:
            entry = self._saved.get(key)
            if keep is not None and entry is not None:
                remaining = {kind: value for kind, value in entry.items() if keep(kind)}
                if remaining:
                    self._saved[key] = remaining
                    return
            self._saved.pop(key, None)


class ToolParser:
    """
    Abstract ToolParser class that should not be used directly. Provided
    properties and methods should be used in
    derived classes.
    """

    def extract_tool_calls(self, model_output: str):
        """
        Static method that should be implemented for extracting tool calls from
        a complete model-generated string.
        Used for non-streaming responses where we have the entire model response
        available before sending to the client.
        Static because it's stateless.
        """
        raise NotImplementedError(
            "AbstractToolParser.extract_tool_calls has not been implemented!"
        )

    def extract_tool_calls_streaming(
        self, previous_text, current_text: str, delta_text: str
    ):
        """
        Instance method that should be implemented for extracting tool calls
        from an incomplete response; for use when handling tool calls and
        streaming. Has to be an instance method because  it requires state -
        the current tokens/diffs, but also the information about what has
        previously been parsed and extracted (see constructor)
        """
        raise NotImplementedError(
            "AbstractToolParser.extract_tool_calls_streaming has not been "
            "implemented!"
        )

    def _stream_progress(self) -> _StreamProgress:
        progress = self.__dict__.get("_progress")
        if progress is None:
            progress = self.__dict__.setdefault("_progress", _StreamProgress())
        return progress

    def _new_in_delta(
        self,
        kind: Hashable,
        current_text: str,
        previous_length: int,
        iterate: Callable[[str, int], Iterator[Tuple[Any, ...]]],
        item_end: Optional[str] = None,
    ) -> List[Tuple[Any, ...]]:
        """
        Return the items that are complete in ``current_text`` and were not in
        its first ``previous_length`` characters.

        ``iterate(text, start)`` yields the complete items of ``text`` from
        ``start`` on as tuples whose last element is the index just past the
        item. Items already complete in the text before the delta are not
        read again: the stream's progress is carried forward (see
        ``_StreamProgress``), so only the item still open is read on each delta.

        ``item_end`` is the text every item ends with. While it is not in the
        text past the progress, no item can be complete and none is read.
        """
        progress = self._stream_progress()
        prefix = progress.prefix(current_text, previous_length)
        start = progress.take(kind, prefix)
        if start is None:
            start = 0
            for item in iterate(current_text[:previous_length], 0):
                start = item[-1]
        elif item_end is not None and current_text.find(item_end, start) == -1:
            progress.save(kind, prefix, current_text, start)
            return []
        items = list(iterate(current_text, start))
        progress.save(kind, prefix, current_text, items[-1][-1] if items else start)
        return items

    def flush_streaming_content(self, text: str) -> Optional[str]:
        """Release any plain text withheld at the end of a stream."""
        return None

    @staticmethod
    def _advance_content_released(offset: int) -> None:
        """Record the text already handled by a parser's plain-content path."""
        state = request_tool_state_var.get()
        if state is not None:
            state["content_released"] = offset

    def _finish_stream(
        self, current_text: str, *, keep: Optional[Callable[[Hashable], bool]] = None
    ) -> None:
        """Forget the progress saved for the stream that ended with this text."""
        self._stream_progress().drop(current_text, keep=keep)

    @staticmethod
    def _is_string_parameter(function_name: Optional[str], parameter_name: str) -> bool:
        """
        Return True when the request's tools declare the parameter as
        ``"type": "string"``.

        Formats that write every argument as raw text cannot tell the string
        ``404`` from the number ``404``. Their parsers keep such values as text
        and decode the others as JSON.
        """
        schema = ToolParser._parameter_schema(function_name, parameter_name)
        return isinstance(schema, dict) and schema.get("type") == "string"

    @staticmethod
    def _parameter_schema(function_name: Optional[str], parameter_name: str) -> Any:
        """Return the request's schema for the parameter, or None."""
        parameters = ToolParser._parameters_schema(function_name)
        properties = (
            parameters.get("properties") if isinstance(parameters, dict) else None
        )
        return properties.get(parameter_name) if isinstance(properties, dict) else None

    @staticmethod
    def _parameters_schema(function_name: Optional[str]) -> Any:
        for tool in request_tools_var.get() or ():
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(function, dict) or function.get("name") != function_name:
                continue
            return function.get("parameters")
        return None

    @staticmethod
    def _json_types(value: Any) -> Tuple[str, ...]:
        """Return the JSON Schema types that describe a decoded JSON value."""
        if value is None:
            return ("null",)
        if isinstance(value, bool):
            return ("boolean",)
        if isinstance(value, int):
            return ("integer", "number")
        if isinstance(value, float):
            # JSON Schema counts a number with no fractional part as an integer.
            return ("integer", "number") if value.is_integer() else ("number",)
        if isinstance(value, str):
            return ("string",)
        if isinstance(value, list):
            return ("array",)
        return ("object",)

    @staticmethod
    def _schema_types(schema: Any) -> Optional[Set[str]]:
        """
        Return the JSON types a schema accepts, or None when it does not limit
        them.

        Type lists, ``const`` and ``enum`` give types directly. ``anyOf`` and
        ``oneOf`` accept the types of any of their branches, and ``allOf`` and
        keywords used together accept only the types they share.
        """
        if not isinstance(schema, dict):
            return None
        parts: List[Set[str]] = []
        kind = schema.get("type")
        if isinstance(kind, str):
            parts.append({kind})
        elif isinstance(kind, list):
            parts.append({item for item in kind if isinstance(item, str)})
        for key in ("anyOf", "oneOf"):
            options = schema.get(key)
            if isinstance(options, list) and options:
                union: Optional[Set[str]] = set()
                for option in options:
                    branch = ToolParser._schema_types(option)
                    # A branch without a type limit accepts any value.
                    union = None if union is None or branch is None else union | branch
                if union is not None:
                    parts.append(union)
        options = schema.get("allOf")
        for option in options if isinstance(options, list) else ():
            branch = ToolParser._schema_types(option)
            if branch is not None:
                parts.append(branch)
        values = [schema["const"]] if "const" in schema else schema.get("enum")
        if isinstance(values, list) and values:
            parts.append(
                {kind for value in values for kind in ToolParser._json_types(value)}
            )
        if not parts:
            return None
        # An integer is also a number, so "number" accepts what "integer" does.
        return set.intersection(
            *(part | {"integer"} if "number" in part else part for part in parts)
        )

    @staticmethod
    def _schema_accepts(schema: Any, value: Any, root: Any = None) -> bool:
        """
        Return whether a value is valid against the schema. A schema that
        cannot be checked, such as one with an unresolvable ``$ref``, accepts
        any value.
        """
        if not isinstance(schema, dict):
            return True
        from jsonschema import Draft202012Validator
        from jsonschema.validators import validator_for
        from referencing import Registry

        try:
            root = root if isinstance(root, dict) else schema
            validator_cls = validator_for(root, default=Draft202012Validator)
            # Resolve local references without retrieving external schemas.
            validator = validator_cls(root, registry=Registry())
            return validator.evolve(schema=schema).is_valid(value)
        except Exception:
            return True

    @staticmethod
    def _decode_python_literal(value: str) -> Any:
        """
        Decode a Python literal, or return the text itself if it is not one.

        Chat templates that print values with Jinja's ``string`` filter, such
        as Qwen3-Coder's and Seed-OSS's, write ``True``, ``None`` or
        ``{'a': False}``. Python strings stay text, as do values that JSON
        cannot hold unchanged, such as tuples or non-string keys.
        """
        try:
            decoded = ast.literal_eval(value)
            if decoded is None or isinstance(decoded, (bool, dict, list)):
                if json.loads(json.dumps(decoded)) == decoded:
                    return decoded
        except Exception:
            pass
        return value

    @staticmethod
    def _decode_argument(
        function_name: Optional[str], parameter_name: str, value: str
    ) -> Any:
        """
        Decode a raw-text argument as JSON or as a Python literal, unless the
        request's schema says the text is a string.

        When the schema accepts strings as well as other types, such as
        ``Optional[str]`` or ``str | list[str]``, the decoded value is kept only
        if it matches one of the other types. ``404`` then stays text for
        ``Optional[str]`` while ``null`` becomes None. When the schema allows
        only one of the text and the decoded value, such as through ``enum`` or
        ``pattern``, that one is kept, so ``"foo"`` decodes for
        ``{"enum": ["foo", null]}``.

        A Python literal such as ``True`` is also plain text, so it is decoded
        only with a schema, and never when the schema allows only the text.

        Callers pass the text as they decode it. Parsers that strip the
        whitespace around a value before decoding keep the stripped text, so
        only ``"type": "string"`` parameters, which skip decoding, keep it.
        """
        root = ToolParser._parameters_schema(function_name)
        properties = root.get("properties") if isinstance(root, dict) else None
        schema = (
            properties.get(parameter_name) if isinstance(properties, dict) else None
        )
        return ToolParser._decode_value(value, schema, root)

    @staticmethod
    def _decode_value(value: str, schema: Any, root: Any = None) -> Any:
        """Decode a raw-text value by its own schema, see ``_decode_argument``."""
        python_literal = False
        try:
            decoded = json.loads(value)
        except Exception:
            if not isinstance(schema, dict):
                return value
            decoded = ToolParser._decode_python_literal(value)
            if decoded is value:
                return value
            python_literal = True
        types = ToolParser._schema_types(schema)
        # A local $ref can allow only strings even when no type is inline.
        may_accept_strings = types is None or "string" in types
        if python_literal or (schema and may_accept_strings):
            text_allowed = ToolParser._schema_accepts(schema, value, root)
            if text_allowed != ToolParser._schema_accepts(schema, decoded, root):
                return value if text_allowed else decoded
        if types is None or "string" not in types:
            return decoded
        others = types - {"string"}
        if any(kind in others for kind in ToolParser._json_types(decoded)):
            return decoded
        return value

    @staticmethod
    def _partial_marker_length(text: str, markers: Iterable[str]) -> int:
        """
        Return the length of the longest suffix of ``text`` that is a proper
        prefix of one of ``markers``, or 0 when there is none.
        """
        longest = 0
        for marker in markers:
            for length in range(min(len(text), len(marker) - 1), longest, -1):
                if text.endswith(marker[:length]):
                    longest = length
                    break
        return longest

    def _plain_text_delta(
        self, current_text: str, delta_text: str, markers: Iterable[str]
    ) -> Optional[str]:
        """
        Return the content that is safe to stream for this chunk while no
        marker has been seen yet, or None when there is nothing to send.

        A trailing piece of text that may be the start of a marker is held
        back. It is not part of ``delta_text`` on the next call, so it is
        released here, together with the new text, as soon as the stream
        shows it is not a marker.
        """
        markers = tuple(markers)
        previous_text = current_text[: len(current_text) - len(delta_text)]
        start = len(previous_text) - self._partial_marker_length(previous_text, markers)
        end = len(current_text) - self._partial_marker_length(current_text, markers)
        return current_text[start:end] or None

    def _text_outside_blocks(
        self,
        current_text: str,
        delta_text: str,
        start: str,
        end: str,
        held_markers: Optional[Iterable[str]] = None,
        call_start: Optional[str] = None,
        call_end: Optional[Callable[[str, int], int]] = None,
        call_close: Optional[str] = None,
        final: bool = False,
        block_follows: Optional[str] = None,
        call_begin: Optional[str] = None,
        content_spans: Optional[List[Tuple[int, int]]] = None,
    ) -> Optional[str]:
        """
        Return the plain text this chunk adds outside ``start``...``end``
        blocks, or None when there is none.

        Text before a block, between blocks and after the last one is content,
        even when it shares a chunk with a marker. A trailing piece that may be
        the start of a marker (``held_markers``, default ``start``) is held
        back, as in ``_plain_text_delta``, and nothing is returned while a block
        is still open.

        ``end`` only closes a block outside a call. When ``call_start`` and
        ``call_end`` are given, a call that starts with ``call_start`` is
        skipped as a whole, so an ``end`` marker written inside a tool argument
        does not close the block. ``call_end(text, index)`` takes the index of
        a ``call_start`` and returns the index just past the end of that call,
        or -1 while it is still open. It reads the arguments by their syntax,
        so a literal end marker inside an argument does not end the call.
        ``block_follows`` is the text a call of a block starts with: a ``start``
        tag that no call follows is text (see ``find_block_start``).
        ``call_close`` is the text every call ends with: while it is not in the
        text after a call's start, that call is still open and is not read.

        The request remembers how far its text was released as content (in
        ``request_tool_state_var``; the stream's saved progress holds it when there
        is no request state). A block that is still open holds back the text
        after it, and when it closes late, that text is released from the mark
        and not from the start of the chunk. With ``final`` the text is
        complete (``call_end`` reads it so), no piece is held back as a
        possible marker, and the progress is read and left as it was, not saved
        again: the text after the mark that is outside the blocks is the rest
        of the content. When the text ends in a block that holds neither
        ``call_start`` nor ``call_begin`` (the text a call starts with, when it
        is not ``call_start``), the tag that opened the block is text, unless the
        output was cut off at the token limit (``output_truncated_var``) and the
        block ends in the start of a call: that call was cut off, and the text
        stays out of the content.
        """
        markers = tuple(held_markers or (start,))
        previous_length = len(current_text) - len(delta_text)
        floor = previous_length - self._partial_marker_length(
            current_text[:previous_length], markers
        )
        # Blocks closed before this delta are not read again, nor are the
        # calls already complete in the block that is still open. A stream
        # that has no progress yet released everything before ``floor``.
        progress = self._stream_progress()
        kind = ("blocks", start, end)
        prefix = progress.prefix(current_text, previous_length)
        saved = progress.take(kind, prefix)
        position, open_body, resume, released = saved or (0, -1, -1, floor)
        # The position up to which the request got content is kept with the
        # request: the saved progress is only a cache and may be gone, and then
        # the text that a block held back would count as released
        state = request_tool_state_var.get()
        if state is not None and "content_released" in state:
            released = state["content_released"]
        if final:
            position, open_body, resume = 0, -1, -1
        parts = []

        def append_content(left: int, right: int) -> None:
            if left < right:
                if content_spans is None:
                    parts.append(current_text[left:right])
                else:
                    content_spans.append((left, right))

        while (
            block := find_block_start(
                current_text, start, position, block_follows, final
            )
        ) != -1:
            append_content(max(position, released), block)
            released = max(released, block)
            body = block + len(start)
            body_end, resume = self._scan_block(
                current_text,
                resume if body == open_body else body,
                end,
                call_start,
                call_end,
                call_close,
            )
            if body_end == -1:
                if not final:
                    if state is not None:
                        state["content_released"] = released
                    progress.save(
                        kind, prefix, current_text, (position, body, resume, released)
                    )
                elif (
                    call_start
                    and not any(
                        mark and current_text.find(mark, body) != -1
                        for mark in (call_start, call_begin)
                    )
                    and not (
                        output_truncated_var.get()
                        and any(
                            mark and mark.startswith(current_text[body:].lstrip())
                            for mark in (call_start, call_begin, block_follows)
                        )
                    )
                ):
                    # The output ended in a block that holds no call: the tag
                    # that opened it is text. At the token limit a block that
                    # ends where a call starts may have been cut in the call's
                    # first token, so it stays out of the content.
                    append_content(released, len(current_text))
                return "".join(parts) or None
            position = body_end + len(end)
        content_end = len(current_text)
        if not final:
            content_end -= self._partial_marker_length(current_text, markers)
        append_content(max(position, released), content_end)
        if not final:
            released = max(released, content_end)
            if state is not None:
                state["content_released"] = released
            progress.save(kind, prefix, current_text, (position, -1, -1, released))
        return "".join(parts) or None

    @staticmethod
    def _scan_block(
        text: str,
        position: int,
        end: str,
        call_start: Optional[str] = None,
        call_end: Optional[Callable[[str, int], int]] = None,
        call_close: Optional[str] = None,
    ) -> Tuple[int, int]:
        """
        Return ``(close, resume)``: the index of the ``end`` marker that
        closes the block whose body starts at ``position``, or -1 while it is
        still open, and the index after the last call of the block that is
        complete. A later scan of the same block may start at ``resume``.
        """
        while True:
            closing = text.find(end, position)
            if not call_start or call_end is None:
                return closing, position
            opening = text.find(call_start, position)
            if opening == -1 or (closing != -1 and closing < opening):
                return closing, position
            if call_close and text.find(call_close, opening) == -1:
                return -1, position
            call_stop = call_end(text, opening)
            if call_stop == -1:
                return -1, position
            position = call_stop

    @staticmethod
    def block_end(
        text: str,
        position: int,
        end: str,
        call_start: Optional[str] = None,
        call_end: Optional[Callable[[str, int], int]] = None,
    ) -> int:
        """
        Return the index of the ``end`` marker that closes the block whose body
        starts at ``position``, or -1 while it is still open. A call that
        starts with ``call_start`` is skipped as a whole (see
        ``_text_outside_blocks``), so ``end`` is never looked for inside it.
        """
        return ToolParser._scan_block(text, position, end, call_start, call_end)[0]


def find_block_start(
    text: str,
    start: str,
    position: int = 0,
    follows: Optional[str] = None,
    final: bool = False,
) -> int:
    """
    Return the index of the first ``start`` tag at or after ``position``, or -1.

    With ``follows`` (the text a call of the block starts with), a tag opens a
    block only when a call follows it, or may still follow because the text
    ends first. The same tag in the prose around a block or in an argument is
    text. With ``final`` the text is complete, so a tag that no call follows is
    text, except when the output was cut off at the token limit
    (``output_truncated_var``) inside the start of a call: that tag opens a block.
    """
    found = text.find(start, position)
    while follows and found != -1:
        after = found + len(start)
        while after < len(text) and text[after].isspace():
            after += 1
        if text.startswith(follows, after) or (
            (not final or output_truncated_var.get())
            and follows.startswith(text[after:])
        ):
            break
        found = text.find(start, found + 1)
    return found


def _find_tag(
    text: str,
    literal: str,
    pattern: Optional[Pattern[str]],
    start: int,
    end: int,
) -> Optional[Tuple[int, int]]:
    if pattern is None:
        index = text.find(literal, start, end)
        return (index, index + len(literal)) if index != -1 else None
    match = pattern.search(text, start, end)
    return match.span() if match is not None else None


def find_outside_tagged_values(
    text: str,
    marker: str,
    position: int,
    value_start: str,
    value_end: str,
    restart: str,
    final: bool = False,
    *,
    value_start_pattern: Optional[Pattern[str]] = None,
    recovery_pattern: Optional[Pattern[str]] = None,
) -> int:
    """
    Return the index of the first ``marker`` at or after ``position`` that is
    not inside a ``value_start`` ... ``value_end`` pair, or -1 when there is
    none yet.

    A value that is still open hides the marker. When the start of the next call
    (``restart``) and then another ``value_start`` follow the marker first (or
    match ``recovery_pattern`` immediately after ``marker`` when provided), the
    open value lost its ``value_end`` and the marker counts. It also counts with
    ``final`` when the value never ends, except when the output was cut off at
    the token limit (``output_truncated_var``).
    """
    found = text.find(marker, position)
    while found != -1:
        opening = _find_tag(text, value_start, value_start_pattern, position, found)
        if opening is None:
            return found
        end = text.find(value_end, opening[1])
        if end == -1 or end > found:
            limit = len(text) if end == -1 else end
            if recovery_pattern is not None:
                if recovery_pattern.match(text, found + len(marker), limit) is not None:
                    return found
            else:
                following = _find_tag(
                    text, value_start, value_start_pattern, found, limit
                )
                if (
                    following is not None
                    and text.find(restart, found, following[0]) != -1
                ):
                    return found
            if end == -1:
                return found if final and not output_truncated_var.get() else -1
        position = end + len(value_end)
        if position > found:
            found = text.find(marker, position)
    return -1


# The available body of a JSON string, including its closing quote if present.
# A backslash at the end of a delta stays unconsumed until its escape arrives.
_JSON_STRING_BODY = re.compile(r'[^"\\]*(?:\\.[^"\\]*)*(")?', re.DOTALL)


def find_outside_json_string(
    text: str,
    marker: str,
    position: int,
    restart: Optional[str] = None,
    final: bool = False,
    *,
    use_progress: bool = True,
) -> int:
    """
    Return the index of the first ``marker`` at or after ``position`` that is
    not inside a JSON string, or -1 when there is none yet. A marker written
    inside a string value is part of the value, so it is skipped, and a string
    that is still open hides the rest of the text.

    A string that holds a ``marker`` and the start of a following call
    (``restart``) was cut short only when it is not a valid JSON string: its
    closing quote is then one of the next call's, and what follows that quote
    cannot continue a JSON value. The first ``marker`` counts in that case. A
    string that is still open, or whose closing quote is not followed by
    anything yet, is not decided: it may still turn out to be a valid string
    that holds the text of a call.

    With ``final`` the text is complete, so a string still open at its end was
    cut short too, and so is one that hides every ``marker`` from ``position``
    when the text from ``position`` is not the start of a JSON value: the first
    ``marker`` at or after ``position`` counts. When it is (a value cut off at
    the end of the output), the markers stay inside its strings. That holds for
    a string still open at the end too once a marker was skipped inside an
    earlier closed string: the output ended inside a JSON value, and the
    markers that were skipped stay skipped. So does a string still open at the
    end when the output was cut off at the token limit (``output_truncated_var``),
    whether or not a marker was skipped before it.

    The marker is looked for once and the quotes are only looked for before
    it. A text without ``marker`` returns at once. When the request keeps state,
    the next delta resumes at the last scanned character, even in an open
    string containing a marker.
    """
    cache = _scan_cache() if use_progress else None
    key = (position, marker, restart)
    index, skipped = position, False
    open_string: Optional[Tuple[int, int]] = None
    saved = cache.get(key) if cache is not None else None
    if saved is not None:
        resume_index, was_skipped, pending_string, tail = saved
        resume = pending_string[0] if pending_string is not None else resume_index
        if resume <= len(text) and text.startswith(tail, resume - len(tail)):
            index, skipped, open_string = resume_index, was_skipped, pending_string
    resumable = (index, skipped, open_string)
    scanned = 0
    decided = True
    found = open_string[1] if open_string is not None else text.find(marker, index)
    try:
        while True:
            if found == -1:
                # Every marker is inside a string that was closed. It is a
                # cut-short one only when the text is not JSON up to here.
                if skipped and final and not _is_json_prefix(text[position:]):
                    return text.find(marker, position)
                return -1
            if open_string is not None:
                string_start = open_string[0]
                open_string = None
            else:
                quote = text.find('"', index, found)
                if quote == -1:
                    return found
                string_start = quote + 1
            body = _JSON_STRING_BODY.match(text, string_start)
            assert body is not None
            end = body.end()
            closed = body[1] is not None
            undecided = (
                closed
                and restart
                and found + len(marker) <= end
                and text.find(restart, found + 1, end) != -1
            )
            if undecided and _ends_cut_short_string(text, end, marker):
                return found
            if not closed:
                if decided:
                    resumable = (index, skipped, (end, found))
                # The string is still open. When a marker was skipped inside a
                # closed string before it, or the output was cut off at the
                # token limit, the text is read as JSON up to here: when it is
                # a JSON prefix, the output was cut off inside this string and
                # the markers in it stay part of the value too.
                if final and not (
                    (skipped or output_truncated_var.get())
                    and _is_json_prefix(text[position:])
                ):
                    return text.find(marker, position)
                return -1
            index = end
            if found < index:
                skipped = True
                found = text.find(marker, index)
            scanned += 1
            # What a closed string decided does not change when more text
            # arrives, unless the check of its end looked past the text
            decided = decided and (not undecided or end + len(marker) + 32 <= len(text))
            if decided:
                resumable = (index, skipped, None)
    finally:
        pending_string = resumable[2]
        if (
            cache is not None
            and not final
            and (
                pending_string is not None
                or saved is not None
                or scanned >= _RESUME_AFTER
            )
        ):
            resume = pending_string[0] if pending_string is not None else resumable[0]
            cache[key] = (
                *resumable,
                text[max(position, resume - 32) : resume],
            )


# Strings a scan reads before the request keeps where it got to
_RESUME_AFTER = 32


def _scan_cache() -> Optional[Dict[Hashable, Any]]:
    """Where the request keeps the progress of its JSON scans, if it keeps any."""
    state = request_tool_state_var.get()
    return state.setdefault("json_scans", {}) if state is not None else None


# A token of a JSON text: a string (the last one may still be open), a number or
# literal, or punctuation.
_JSON_TOKEN = re.compile(
    r'\s*(?:("(?:[^"\\]|\\.)*(?:"|\\?\Z))'
    r"|(-?\d+(?:\.\d*)?(?:[eE][+-]?\d*)?|true|false|null)|([{}\[\],:]))"
)


# The end of a text cut inside a literal or after a minus sign
_JSON_PARTIAL_END = re.compile(r"-|t(?:ru?)?|f(?:a(?:ls?)?)?|n(?:ul?)?")


def _is_json_prefix(text: str) -> bool:
    """
    Return True when ``text`` can be the start of a JSON value: it is made of
    JSON tokens and no two values follow each other without a separator.
    """
    position = 0
    after_value = False
    while position < len(text):
        token = _JSON_TOKEN.match(text, position)
        if token is None:
            rest = text[position:].strip()
            return not rest or (
                not after_value and _JSON_PARTIAL_END.fullmatch(rest) is not None
            )
        position = token.end()
        if token[3] is None:
            if after_value:
                return False
            after_value = True
        else:
            after_value = token[3] in "}]"
    return True


def _ends_cut_short_string(text: str, end: int, marker: str) -> bool:
    """
    Return True when what follows the quote that ends at ``end`` cannot follow
    a JSON string: that is not the end of a value (``,`` ``:`` ``}`` ``]`` or
    the ``marker`` that ends the value), so the quote was not the closing one.
    """
    rest = text[end : end + len(marker) + 32].lstrip()
    if not rest:
        return False
    return rest[0] not in ",:}]" and not marker.startswith(rest[: len(marker)])
