"""Conservative, atomic repairs for standalone OCR math before Markdown assembly."""

import re
from collections import Counter

TOKEN = re.compile(
    r"\\(?:(begin|end)\s*\{\s*([a-zA-Z]+\*?)\s*\}|[a-zA-Z]+|.)|\$\$|[{}$%&]", re.S
)
WRAP = {r"\[": r"\]", r"\(": r"\)", "$": "$", "$$": "$$"}
MATH = set(WRAP) | set(WRAP.values())
ALIGN = set(
    "array aligned alignedat align gather gathered split cases matrix pmatrix bmatrix Bmatrix vmatrix Vmatrix smallmatrix".split()
)
UNSAFE = {
    "%",
    r"\verb",
    r"\def",
    r"\newcommand",
    r"\let",
    r"\catcode",
    r"\middle",
    r"\begin",
    r"\end",
    r"\multicolumn",
    r"\intertext",
    r"\cr",
    r"\over",
}
VISIBLE = re.compile(
    r"\s*(?:[()\[\]|/<>]|\\[{}|]|\\(?:langle|rangle|lceil|rceil|lfloor|rfloor|vert|Vert|lvert|rvert|lVert|rVert)\b)"
)
TAG = re.compile(r"(?:\s*\\tag\*?\s*\{[^{}\\%]*\})+\s*\Z")
ENV = re.compile(
    r"(?s)\\begin\s*\{\s*([a-zA-Z]+\*?)\s*\}(.*?)\\end\s*\{\s*\1\s*\}(\s*(?:\\tag\*?\s*\{[^{}\\%]*\}\s*)*)"
)


def _peel_wrappers(body):
    suffix = ""
    if body and any(body.startswith(x) for x in WRAP):
        match = TAG.search(body)
        if match:
            suffix = body[match.start() :]
            body = body[: match.start()].rstrip()
    layers = 0
    while body:
        tokens = [m for m in TOKEN.finditer(body) if m[0] in MATH]
        if not tokens or tokens[0].start() or tokens[0][0] not in WRAP:
            break
        first = tokens[0]
        closing = WRAP[first[0]]
        close = next((m for m in tokens[1:] if m[0] in (first[0], closing)), None)
        if not close or close.end() != len(body):
            raise ValueError
        body = body[first.end() : close.start()].strip()
        layers += 1
        if layers > 4 or not body:
            raise ValueError
    return body, suffix, layers


def _close_cell_groups(body):
    """Close only cell-leading groups supported by another row in the same column."""
    tokens = list(TOKEN.finditer(body))
    if sum((m[0] == "{") - (m[0] == "}") for m in tokens) <= 0:
        return body, 0
    env = ENV.fullmatch(body)
    if (
        not env
        or env[1].rstrip("*") not in ALIGN
        or sum(bool(m[1]) for m in tokens) != 2
    ):
        raise ValueError
    start, end = env.span(2)
    name = env[1].rstrip("*")
    if name in ("array", "alignedat"):
        spec = re.compile(
            r"\s*\{[clr|\s]+\}" if name == "array" else r"\s*\{\s*\d+\s*\}"
        ).match(body, start)
        if not spec:
            raise ValueError
        start = spec.end()
    rows = [[]]
    for m in tokens:
        if start <= m.start() < end and m[0] in (r"\\", "&"):
            rows[-1].append((start, m.start()))
            start = m.end()
            if m[0] == r"\\":
                rows.append([])
    if rows[-1] or body[start:end].strip():
        rows[-1].append((start, end))
    else:
        rows.pop()
    if len(rows) < 2 or len(set(map(len, rows))) != 1:
        raise ValueError
    support = Counter()
    fixes = []
    for row in rows:
        for col, (i, j) in enumerate(row):
            cell = body[i:j].strip()
            stack = []
            for m in TOKEN.finditer(cell):
                if m[0] == "{":
                    stack.append(m.start())
                if m[0] == "}":
                    if not stack:
                        raise ValueError
                    stack.pop()
            if cell.startswith("{") and cell[1:].strip():
                support[col] += 1
            if stack:
                if (
                    stack != [0]
                    or not cell[1:].strip()
                    or cell.endswith(("^", "_", "\\"))
                ):
                    raise ValueError
                fixes.append((i + len(body[i:j].rstrip()), col))
    if not fixes or any(support[col] < 2 for _, col in fixes):
        raise ValueError
    chunks = []
    cursor = 0
    for pos, _ in fixes:
        chunks.extend((body[cursor:pos], "}"))
        cursor = pos
    chunks.append(body[cursor:])
    return "".join(chunks), len(fixes)


def _remove_orphan_sizing(body):
    # Keep nested scopes independent. A sized delimiter cannot cross an alignment cell.
    scopes = [("root", [])]
    missing = []

    def finish():
        missing.extend(scopes[-1][1])
        scopes[-1][1].clear()

    for m in TOKEN.finditer(body):
        t = m[0]
        if t in MATH:
            raise ValueError
        if t == "{" or m[1] == "begin":
            scopes.append((m[2] or "{", []))
        elif t == "}" or m[1] == "end":
            if len(scopes) == 1 or scopes[-1][0] != (m[2] or "{"):
                raise ValueError
            finish()
            scopes.pop()
        elif t in (r"\\", "&") and scopes[-1][0].rstrip("*") in ALIGN:
            finish()
        elif t == r"\left":
            scopes[-1][1].append(m)
        elif t == r"\right":
            if scopes[-1][1]:
                scopes[-1][1].pop()
            else:
                missing.append(m)
    if len(scopes) != 1:
        raise ValueError
    finish()
    if not missing:
        return body, 0
    if len(missing) != 1 or not VISIBLE.match(body, missing[0].end()):
        raise ValueError
    m = missing[0]
    return body[: m.start()] + body[m.end() :], 1


def repair_formula_body(text: str) -> tuple[str, dict[str, int]]:
    """Return the repaired body and change counts, or the original with no edits.

    Apply after recognition and any retries. Keep tags intact and never guess
    when a repair leaves ambiguous grouping or sizing.
    """
    s = text.strip()
    if not s or len(s) > 65536 or any(m[0] in UNSAFE for m in TOKEN.finditer(s)):
        return text, {}
    try:
        b, suffix, layers = _peel_wrappers(s)
        b, braces = _close_cell_groups(b)
        b, sizing = _remove_orphan_sizing(b)
        new = b + suffix
        if not (braces or layers or sizing) or not new.strip():
            return text, {}
        if _remove_orphan_sizing(new)[1]:
            return text, {}
    except ValueError:
        return text, {}
    return text[: len(text) - len(text.lstrip())] + new + text[
        len(text.rstrip()) :
    ], dict(braces=braces, wrappers=layers, sizing=sizing)
