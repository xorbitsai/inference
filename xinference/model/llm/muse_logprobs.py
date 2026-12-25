"""Request-local alignment of Muse engine scores to emitted text."""

from typing import Any, Dict, List, Optional


class MuseScoreBuffer:
    """Hold scores ahead of the detokenizer, including a split last token."""

    def __init__(self) -> None:
        self.pending: Dict[str, list] = {}
        self.text = ""

    @property
    def pending_chars(self) -> int:
        return sum(map(len, self.pending.get("tokens", [])))

    def align(
        self, choice: Dict[str, Any], finished: bool, *, rows=None, get_tokenizer=None
    ) -> None:
        scores = choice.get("logprobs") or {}
        if not self.pending and not scores:
            return
        text = self.text + choice["text"]
        self.text = ""
        for key in ("tokens", "token_logprobs", "top_logprobs", "text_offset"):
            self.pending.setdefault(key, []).extend(scores.get(key) or [])
        tokens = self.pending["tokens"]
        groups: Dict[int, tuple] = {}
        if rows:
            joint = {"logprobs": self.pending}
            group_unicode_scores(
                joint, {"output_token_logprobs": rows}, get_tokenizer, streaming=True
            )
            groups = getattr(joint["logprobs"], "groups", {})
        count = pos = 0
        while count < len(tokens):
            end, token = groups.get(count, (count + 1, tokens[count]))
            if pos == len(text):
                break
            if not token or not text.startswith(token, pos):
                if not finished and token and token.startswith(text[pos:]):
                    self.text = text[pos:]
                    text = text[:pos]
                else:
                    # Never resynchronize by searching private text for an
                    # answer substring. Drop ambiguous scores, not text.
                    finished = True
                break
            pos += len(token)
            count = end
        choice["text"] = text
        choice["logprobs"] = (
            {key: values[:count] for key, values in self.pending.items()}
            if count and pos == len(text)
            else None
        )
        if groups and choice["logprobs"]:
            emitted = _JointScores(choice["logprobs"])
            emitted.groups = {i: g for i, g in groups.items() if i < count}
            choice["logprobs"] = emitted
        self.pending = (
            {}
            if finished or count == len(tokens)
            else {key: values[count:] for key, values in self.pending.items()}
        )


class _JointScores(dict):
    """Keep verified token groups off the public completion payload."""

    def __init__(self, scores):
        super().__init__(scores)
        self.groups: Dict[int, tuple] = {}


def group_unicode_scores(choice, meta, get_tokenizer, *, streaming=False):
    """Verify replacement-character runs against the actual SGLang token IDs."""
    scores = choice.get("logprobs")
    if not scores or not any("�" in token for token in scores["tokens"]):
        return
    rows = meta.get("output_token_logprobs") or []
    grouped = _JointScores(scores)
    tokens = scores["tokens"]
    try:
        tokenizer = get_tokenizer()
        if tokenizer is None:
            return
        i = 0
        while i < len(tokens):
            if "�" not in tokens[i]:
                i += 1
                continue
            end = i + 1
            while end < len(tokens) and "�" in tokens[end]:
                end += 1
            ids = [row[1] for row in rows[i:end] if len(row) >= 3]
            if len(ids) != end - i:
                return
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
            if decoded and "�" not in decoded:
                grouped.groups[i] = (end, decoded)
            elif streaming and end == len(tokens) and decoded.endswith("�"):
                # A complete character can be followed by up to three bytes
                # of the next UTF-8 code point. Verify the token boundary
                # before releasing scores; align retains the unfinished IDs.
                prefix = decoded.rstrip("�")
                if prefix and "�" not in prefix:
                    for tail in range(1, min(4, len(ids))):
                        candidate = tokenizer.decode(
                            ids[:-tail], skip_special_tokens=False
                        )
                        if candidate == prefix:
                            grouped.groups[i] = (end - tail, prefix)
                            break
            i = end
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return
    if grouped.groups:
        choice["logprobs"] = grouped


def score_spans(entries: List[dict], source: Optional[dict]):
    """Reconstruct character spans without manufacturing missing scores."""
    if not source:
        return [(item["token"], [item]) for item in entries]
    tokens = source.get("tokens") or []
    probs = source.get("token_logprobs") or []
    groups = getattr(source, "groups", {})
    result = []
    it = iter(entries)
    i = 0
    while i < len(tokens):
        end, decoded = groups.get(i, (i + 1, tokens[i]))
        items = []
        for j in range(i, end):
            if j < len(probs) and probs[j] is not None:
                item = next(it, None)
                if item is None or item["token"] != tokens[j]:
                    return []
                if i in groups:
                    # Per-token replacement characters are not the original bytes.
                    item = {**item, "bytes": None}
                items.append(item)
        result.append((decoded, items))
        i = end
    return result


class _MuseLogprobs(dict):
    """Carry visible character offsets through tool splitting outside the wire fields."""

    def __init__(self, entries, offsets, coverage):
        super().__init__(content=entries)
        self.offsets = offsets
        self.coverage = coverage


def visible_logprobs(
    logprobs, raw: str, visible, history: str = "", *, preserve_tools, source=None
):
    """Keep only whole tokens inside visible Muse channel bodies."""
    from .tool_parsers.abstract_tool_parser import ToolParser
    from .tool_parsers.muse_tool_parser import _BOUNDARIES, _BOUNDARY, _EOM, _HEADER

    if not logprobs or not raw or not visible:
        return None

    groups = score_spans(logprobs.get("content") or [], source)
    sampled = "".join(token for token, _ in groups)
    if sampled != raw:
        if groups and groups[-1][0] in ("<|eot|>", "<|end_of_text|>"):
            sampled = sampled[: -len(groups.pop()[0])]
        if sampled != raw and not (preserve_tools and sampled + _EOM == raw):
            return None
    # Use protocol positions, not a substring search: the same words
    # can occur in private reasoning and in the visible answer.
    text = history or raw
    if not text.endswith(raw):
        return None
    offset = len(text) - len(raw)
    spans = []
    visible_offset = 0
    for header in _HEADER.finditer(text):
        if header[1] in ("user", "commentary"):
            end = _BOUNDARY.search(text, header.end())
            right = end.start() if end else len(text)
            if right < offset:
                continue
            left = max(offset, header.end())
            if history:
                # Mirror _channels: a held marker prefix occupies space
                # only if this delta releases it as ordinary text.
                if header.end() < offset:
                    left -= ToolParser._partial_marker_length(
                        text[header.end() : offset], _BOUNDARIES
                    )
                if end is None:
                    right -= ToolParser._partial_marker_length(
                        text[header.end() :], _BOUNDARIES
                    )
            if left < right:
                spans.append((left, right, visible_offset))
                # Include visible characters from dropped boundary tokens.
                visible_offset += right - left
    kept = []
    offsets = []
    i = 0
    coverage = []
    for token, items in groups:
        stop = offset + len(token)
        while i < len(spans) and spans[i][1] <= offset:
            i += 1
        if i < len(spans) and spans[i][0] <= offset < stop <= spans[i][1]:
            coverage.append((spans[i][2] + offset - spans[i][0], token))
            kept.extend(items)
            offsets.extend([spans[i][2] + offset - spans[i][0]] * len(items))
        offset = stop
    # The intermediate tool stream may still contain ATEM headers.
    # Check exact text alignment after splitting it into output deltas.
    if not kept:
        return None
    if history and preserve_tools:
        return _MuseLogprobs(kept, offsets, coverage)
    if "".join(token for _, token in coverage) != visible:
        return None
    return {"content": kept}


def distribute_logprobs(chunks, logprobs):
    """Attach only whole tokens aligned to the final visible delta."""
    entries = logprobs["content"]
    offsets = getattr(logprobs, "offsets", None)
    index = offset = span = 0
    for chunk in chunks:
        choice = chunk["choices"][0]
        choice["logprobs"] = None
        text = choice["delta"].get("content")
        if not text or offsets is None:
            continue
        start = offset
        offset += len(text)
        first = index
        while index < len(entries) and offsets[index] < offset:
            index += 1
        # Unknown scores still occupy their original character span.
        # Verify coverage before exposing only the scored entries.
        covered = start
        while span < len(logprobs.coverage) and logprobs.coverage[span][0] < offset:
            pos, token = logprobs.coverage[span]
            span += 1
            if pos != covered or not text.startswith(token, pos - start):
                covered = -1
            elif covered >= 0:
                covered += len(token)
        if first < index and covered == offset:
            choice["logprobs"] = {"content": entries[first:index]}


def prepare_vllm_scores(output, choices, tools=False):
    # Trim cumulative scores before the engine slices them into deltas.
    from .tool_parsers.muse_tool_parser import (
        muse_vllm_stop_boundary,
        trim_muse_stop_logprobs,
    )

    for sample, choice in zip(output.outputs, choices):
        if sample.finish_reason == "stop":
            trim_muse_stop_logprobs(choice, getattr(sample, "stop_reason", None))
        if tools:
            choice["text"] += muse_vllm_stop_boundary(sample)


class MuseVLLMStream:
    def __init__(self):
        self.buffers: Dict[int, MuseScoreBuffer] = {}

    def process(self, choice, output, position, tools):
        from .tool_parsers.muse_tool_parser import muse_vllm_stop_boundary

        sample = output.outputs[position]
        index = choice["index"]
        if choice.get("logprobs") or index in self.buffers:
            if index not in self.buffers:
                self.buffers[index] = MuseScoreBuffer()
            self.buffers[index].align(
                choice, sample.finish_reason is not None or output.finished
            )
        # Synthetic tool boundaries have no sampled score.
        if tools:
            choice["text"] += muse_vllm_stop_boundary(sample)
        return choice["text"]


def _trim_sglang_scores(choice, reason):
    from .tool_parsers.muse_tool_parser import trim_muse_stop_logprobs

    if isinstance(reason, dict) and reason.get("type") == "stop":
        trim_muse_stop_logprobs(choice, reason.get("matched"))


def prepare_sglang_scores(choice, meta, get_tokenizer):
    _trim_sglang_scores(choice, meta.get("finish_reason"))
    group_unicode_scores(choice, meta, get_tokenizer)


class MuseSGLangStream(MuseScoreBuffer):
    def __init__(self):
        super().__init__()
        self.rows: List = []

    def process(self, choice, meta, get_tokenizer):
        reason = meta.get("finish_reason")
        _trim_sglang_scores(choice, reason)
        # Keep token IDs in lockstep with scores held across SSE events.
        size = len((choice.get("logprobs") or {}).get("tokens", []))
        self.rows.extend((meta.get("output_token_logprobs") or [])[:size])
        self.align(
            choice,
            reason is not None and str(reason).lower() != "none",
            rows=self.rows,
            get_tokenizer=get_tokenizer,
        )
        remaining = len(self.pending.get("tokens", []))
        self.rows = self.rows[-remaining:] if remaining else []
        return choice["text"]

    def finish(self, reason, terminal_ids, tools):
        from .tool_parsers.muse_tool_parser import muse_sglang_stop_boundary

        # A server may send [DONE] without terminal metadata.
        return self.text + (
            muse_sglang_stop_boundary(reason, terminal_ids) if tools else ""
        )
