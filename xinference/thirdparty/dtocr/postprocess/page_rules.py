"""Final Markdown rules for region OCR. Inputs are read-only."""

import re
import unicodedata
from collections.abc import Callable

from .formula import formula_body, normalize_formula_symbols

_TABLE = re.compile(r"<table>.*?</table>", re.S)
_ROW = re.compile(r"<tr>(.*?)</tr>", re.S)
_CELL = re.compile(r"<td\b[^>]*>(.*?)</td>", re.S)
_FILENAME = re.compile(r"\.(?:pdf|docx?|pptx?)\b", re.I)
_SYMBOL_LIST = re.compile(r"(?:[A-Z]{1,3}[,\s]+){4,}[A-Z]{1,3}\.?")
_TEXT = re.compile(r"\\text\s*\{([^{}]*[一-鿿][^{}]*)\}")
_LEAD = re.compile(r"若|即|则|当|设|如果|因为|所以|因此|故|于是|由此可得|可得|[^{}]{1,30}[：:]")
_STAT = re.compile(r"(<td>[-+]?\d+\.\d+)\s+(\([-+]?\d+\.\d+\)</td>)")


def _value(item: dict) -> str:
    raw = item.get("vlm_merged") or item.get("llm_merged") or item.get("merged")
    return raw.strip() if isinstance(raw, str) else ""


def _restore_filename(md: str, layout: list) -> str:
    """Only restore one missing filename before a visible heading."""
    missing = []
    for item in layout:
        value = _value(item)
        if item.get("label") != "header":
            if (
                len(missing) == 1
                and item.get("label") == "paragraph_title"
                and value
                and md.startswith("## " + value.lstrip("# "))
            ):
                return missing[0] + "\n\n" + md
            break
        if _FILENAME.search(value) and value not in md:
            missing.append(value)
    return md


def _restore_symbol_lists(md: str, layout: list) -> str:
    if not any(item.get("label") == "display_formula" for item in layout):
        return md
    for item in layout:
        if item.get("label") != "paragraph_title":
            continue
        raw = _value(item)
        if _SYMBOL_LIST.fullmatch(raw):
            title = "## " + re.sub(r"(?<!\n)\n(?!\n)", "\n\n", raw)
            pattern = r"(?m)^" + re.escape(title) + r"$"
            md = re.sub(pattern, lambda _: "$$\n" + "".join(raw.split()) + "\n$$", md)
    return md


def _restore_inline_math(md: str, layout: list) -> str:
    for item in layout:
        if item.get("label") != "inline_formula":
            continue
        raw = _value(item)
        if (raw[:2], raw[-2:]) not in ((r"\(", r"\)"), (r"\[", r"\]")):
            continue
        body = normalize_formula_symbols(formula_body(raw))
        if not body or "$" in body or r"\begin" in body or r"\tag" in body:
            continue
        block = "$$\n" + body + "\n$$"
        if md.count(block) == 1:
            md = md.replace(block, "$" + body + "$", 1)
    return md


def _complete_fragment(fragment: str) -> bool:
    # Open groups or a leading operator suggest the text is part of an equation.
    if re.match(r"(?:[=<>+*/]|\\(?:div|times|leq|geq|quad|qquad)\b)", fragment):
        return False
    depth = 0
    for brace in re.findall(r"(?<!\\)[{}]", fragment):
        depth += 1 if brace == "{" else -1
        if depth < 0:
            return False
    return depth == 0


def _split_chinese_lead(match: re.Match) -> str:
    body = match[1].strip()
    lead = _TEXT.match(body)
    if not lead or not _LEAD.fullmatch(lead[1].strip()):
        return match[0]
    if r"\begin" in body or r"\tag" in body:
        return match[0]
    parts = [part.strip() for part in _TEXT.split(body)]
    math = [part for part in parts[::2] if part]
    if not math or not all(map(_complete_fragment, math)):
        return match[0]
    return " ".join(part if i % 2 else "$" + part + "$" for i, part in enumerate(parts) if part)


def _repair_embedded_math(md: str) -> str:
    md = re.sub(
        r"\$\$\s*(\d+(?:\.\d+)*\.)\s*\$([^$\n]+)\$\s*\$\$",
        lambda m: m[1] + "\n\n$$\n" + m[2] + "\n$$",
        md,
    )
    return re.sub(
        r"\\tag\{\(mod\s*\\\((\w+)\\\)\)\.\}",
        lambda m: r"\pmod{" + m[1] + "}.",
        md,
    )


def _split_contents_column(table: str) -> str:
    rows = _ROW.findall(table)
    if len(rows) < 4 or not all(re.fullmatch(r"<td>[^<>]+</td>", row) for row in rows):
        return table
    entries = [re.fullmatch(r"<td>(.+?)(\.{2,}|…+)\s*([A-Z]?\d{1,4})</td>", row) for row in rows]
    if sum(map(bool, entries)) < max(3, len(rows) * 0.45):
        return table
    result = []
    for row, entry in zip(rows, entries):
        if entry:
            row = f"<td>{entry[1]}{entry[2]}</td><td>{entry[3]}</td>"
        else:
            row = row.replace("<td>", '<td colspan="2">')
        result.append("<tr>" + row + "</tr>")
    return "<table>" + "".join(result) + "</table>"


def _format_choice(match: re.Match) -> str:
    return match[0].replace("√", r"$\surd$").replace("□", r"$\square$")


def _format_list(match: re.Match) -> str:
    body = match[1].strip()
    if not body.startswith(("•", "●", "·")) or "<" in body or ">" in body:
        return match[0]
    parts = [v.strip() for v in re.split("[•●·]", body) if v.strip()]
    if len(parts) < 2 or any(len(v) < 4 for v in parts):
        return match[0]
    items = "".join(f"<li>{v}</li>" for v in parts)
    return match[0].replace(match[1], f"<ul>{items}</ul>")


def _math_array(table: str) -> str:
    if "span=" in table or not 2 <= table.count("<tr>") <= 10:
        return table
    rows = [_CELL.findall(row) for row in _ROW.findall(table)]
    if not rows or not 2 <= len(rows[0]) <= 10:
        return table
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        return table
    if not all(re.fullmatch(r"\$[^$&]+\$", c) for row in rows for c in row):
        return table
    body = r" \\ ".join(" & ".join(cell[1:-1] for cell in row) for row in rows)
    return "$$\n" + r"\begin{array}{" + "c" * width + "} " + body + r" \end{array}" + "\n$$"


def _span_section_titles(table: str) -> str:
    rows = _ROW.findall(table)
    if len(rows) < 6:
        return table
    width = max(len(_CELL.findall(row)) for row in rows)
    if width < 4 or not any(
        re.fullmatch(f'<td colspan="{width}">[^<>]+</td>', row) for row in rows
    ):
        return table

    def fix(match: re.Match) -> str:
        cells = _CELL.findall(match[1])
        if len(cells) != width or any(cells[1:]) or "span=" in match[1]:
            return match[0]
        if len(cells[0]) > 20 or not re.search("[一-鿿]", cells[0]):
            return match[0]
        return f'<tr><td colspan="{width}">{cells[0]}</td></tr>'

    return _ROW.sub(fix, table)


def _format_table(table: str, normalize_math: Callable[[str], str]) -> str:
    # Skip nested markup that could be lost when reconstructing rows.
    rows = _ROW.findall(table)
    if not rows or "<table>" in table[7:] or _ROW.sub("", table[7:-8]).strip():
        return table
    if any(_CELL.sub("", row).strip() for row in rows):
        return table
    table = _split_contents_column(table)
    table = re.sub(r"(?<![a-zA-Z0-9\\_])_{1,3}([▲△])_{1,3}(?![a-zA-Z0-9_])", r"____\1____", table)
    table = re.sub(r"<td>(?:√是\s*□否|□是\s*√否)</td>", _format_choice, table)
    table = re.sub(r"(?<=[一-鿿])\s*[(（]\s*[)）]\s*(?=[一-鿿])", " ( ) ", table)

    def math_cell(match: re.Match) -> str:
        value = match[1]
        if (
            r"\(" not in value
            or not re.search("[<>]", value)
            or re.search(r"</?[a-zA-Z]+[ />]", value)
        ):
            return match[0]
        return match[0].replace(value, normalize_math(value))

    if r"\(" in table:
        table = _CELL.sub(math_cell, table)
    if len(_STAT.findall(table)) * 3 >= len(_CELL.findall(table)):
        table = _STAT.sub(r"\1\2", table)
    table = _CELL.sub(_format_list, table)
    table = _math_array(table)
    table = _span_section_titles(table)
    return re.sub(r"(<td>[-+]?\d+(?:\.\d+)?)[–—](\d+(?:\.\d+)?%?</td>)", r"\1-\2", table)


_DISPLAY = re.compile(r"\$\$([^$]*)\$\$")


def _short_valuation_table(md: str) -> str:
    """Join an adjacent short valuation table only if forecast columns match."""
    tables = list(_TABLE.finditer(md))
    if len(tables) != 2:
        return md
    first, second = tables
    if md[first.end() : second.start()].strip():
        return md
    financial, valuation = [[_CELL.findall(row) for row in _ROW.findall(t[0])] for t in tables]
    if not (2 <= len(financial) <= 12 and 2 <= len(valuation) <= 3):
        return md
    width = len(financial[0])
    years = financial[0][1:]
    if (
        width < 4
        or any(len(row) != width for row in financial + valuation)
        or years != valuation[0][1:]
        or not all(re.fullmatch(r"20\d\d[AE]", v) for v in years)
        or not any(v.endswith("E") for v in years)
        or not all(re.fullmatch("[A-Z]/[A-Z]+", row[0]) for row in valuation[1:])
    ):
        return md
    spacer = f'<tr><td colspan="{width}"></td></tr>'
    return md[: first.end() - len("</table>")] + spacer + md[second.start() + len("<table>") :]


def _split_english_tail(s):
    def f(m):
        a = re.fullmatch(
            r"(.+?)\s*\\q?quad\s*\\text\s*\{\s*((?:[A-Za-z]+\s+){3,}[A-Za-z]+)\s*\}\s*(\w+)([.,]?)",
            m[1].strip(),
        )
        if not a or r"\begin" in a[1] or a[1].count("{") != a[1].count("}"):
            return m[0]
        return "$$\n" + a[1] + "\n$$\n\n" + " ".join(a[2].split()) + " $" + a[3] + "$" + a[4]

    return _DISPLAY.sub(f, s)


def _table_arrows(s):
    return _TABLE.sub(
        lambda t: re.sub(
            "<td>([↑↓]{1,3})</td>",
            lambda m: "<td>$"
            + " ".join(r"\uparrow" if v == "↑" else r"\downarrow" for v in m[1])
            + "$</td>",
            t[0],
        ),
        s,
    )


def _group_arithmetic(s, layout):
    # Only combine a repeated multi-column grid of unfinished arithmetic tasks.
    hits = []
    for i in layout:
        if i.get("label") != "display_formula":
            continue
        raw = _value(i)
        if not raw.startswith(r"\[") or not raw.endswith(r"\]"):
            continue
        v = raw[2:-2].strip()
        if not re.fullmatch(r"(?:\d+\. )?[\d\s.]+(?:[+\-]|\\div|\\times)[\d\s.]+=", v):
            continue
        box = i.get("bbox_2d")
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or not all(isinstance(n, (float, int)) for n in box)
            or not isinstance(i.get("index"), int)
        ):
            continue
        x, y, r, b = box
        if r <= x or b <= y:
            continue
        hits.append((i["index"], (y + b) / 2, x, b - y, v))
    if len(hits) < 6:
        return s
    for start in range(len(hits)):
        if start and hits[start - 1][0] == hits[start][0] - 1:
            continue
        run = []
        for j in hits[start:]:
            if j[0] != hits[start][0] + len(run):
                break
            run.append(j)
        if len(run) < 6:
            continue
        rows = []
        for item in sorted(run, key=lambda t: t[1]):
            if not rows or item[1] - rows[-1][0][1] > item[3] * 0.45:
                rows.append([])
            rows[-1].append(item)
        if len(rows) < 3 or len(set(map(len, rows))) != 1 or not 2 <= len(rows[0]) <= 5:
            continue
        grid = [sorted(row, key=lambda t: t[2]) for row in rows]
        if any(max(c[2] for c in col) - min(c[2] for c in col) > 35 for col in zip(*grid)):
            continue
        orig = "\n\n".join("$$\n" + t[4] + "\n$$" for t in run)
        alt = "\n\n".join("$$\n" + r" \qquad ".join(t[4] for t in row) + "\n$$" for row in grid)
        if s.count(orig) == 1:
            s = s.replace(orig, alt, 1)
    return s


def _circled_answers(s):
    # Repeated a/b/c answers on a page that already uses circled answer labels.
    if r"\textcircled{" not in s:
        return s
    pat = re.compile(r"(?m)^(\d+\.) +(a .+? b .+)$")
    if len(pat.findall(s)) < 4:
        return s

    def f(m):
        v = m[2]
        parts = re.split(r"(?:^| )([abcd]) ", v)
        labels = parts[1::2]
        if "".join(labels) not in ("ab", "abc", "abcd"):
            return m[0]
        out = []
        for ch, txt in zip(labels, parts[2::2]):
            if re.fullmatch(r"\\\([^$]+\\\)", txt):
                txt = txt[2:-2].strip()
            elif not re.fullmatch(r"[-+]?[\d.,]+", txt):
                return m[0]
            out.append(r"\textcircled{" + ch + "} " + txt)
        return m[1] + "\n\n$$\n" + r"\quad ".join(out) + "\n$$"

    return pat.sub(f, s)


def _triangle_symbols(s):
    if not re.search(
        r"\\Delta\s*[A-Z]\s*[A-Z]\s*[A-Z]\s*\\(?:sim|cong)\s*\\Delta\b|(?:\\triangle|△)\s*[A-Z]{3}",
        s,
    ):
        return s
    return _DISPLAY.sub(
        lambda m: re.sub(r"\\Delta(?=\s*[A-Z]\s*[A-Z]\s*[A-Z]\b)", lambda _: r"\triangle", m[0]), s
    )


def _arithmetic_grid(s, layout):
    v = _group_arithmetic(s, layout)
    if v == s:
        return s
    return re.sub(
        r"\$\$\n([0-9 .\\a-z+\-]+?=) \\qquad ([0-9 .\\a-z+\-]+?=)\n\$\$",
        lambda m: "$$\n" + r"\begin{array}{cc} " + m[1] + " & " + m[2] + r" \end{array}" + "\n$$",
        v,
    )


def _unit_spacing(s):
    return _TABLE.sub(
        lambda m: re.sub(r"(?<=[一-鿿])(?=[A-Za-z](?:_\{?\d\}?)?/[A-Za-z]{1,3}</td>)", " ", m[0]), s
    )


_MATH = re.compile(r"\$\$.*?\$\$|\\\(.*?\\\)|(?<![\\$])\$(?!\$)[^$\n]+\$(?!\$)", re.S)
_PROTECTED = re.compile(r"\x60+[^\x60]*\x60+|" + _TABLE.pattern + "|" + _MATH.pattern, re.S)
_SCRIPT = re.compile(r"(?<=[a-zA-Z0-9)])(?:[₀-₉]+|[⁰¹²³⁴-⁹]+)(?![₀-₋⁰¹²³⁴-⁹⁺⁻])")
_PRIMES = re.compile(r"(?<![A-Za-z\\])([A-Za-z])('{1,3})(?=\s*(?:\\left\s*)?\()")


def _safe_scripts(md: str) -> str:
    """Convert standalone digit runs, preserving mixed scripts and charge signs."""
    if not _SCRIPT.search(md):
        return md

    def convert(m: re.Match) -> str:
        op = "_" if m[0][0] in "₀₁₂₃₄₅₆₇₈₉" else "^"
        return r"\({}" + op + "{" + unicodedata.normalize("NFKC", m[0]) + r"}\)"

    out = []
    pos = 0
    for part in _PROTECTED.finditer(md):
        out.extend((_SCRIPT.sub(convert, md[pos : part.start()]), part[0]))
        pos = part.end()
    return "".join(out) + _SCRIPT.sub(convert, md[pos:])


def _math_primes(md: str) -> str:
    if "'" not in md:
        return md

    def convert(m: re.Match) -> str:
        return m[1] + "^{" + " ".join([r"\prime"] * len(m[2])) + "}"

    return _MATH.sub(lambda m: _PRIMES.sub(convert, m[0]), md)


def apply_page_rules(
    markdown: str,
    sorted_layout: list,
    normalize_table_math: Callable[[str], str],
    *,
    restore_headers: bool = True,
) -> str:
    """Refine a merged region page without modifying OCR or invoking recognition."""
    if not markdown:
        return markdown
    md = _restore_filename(markdown, sorted_layout) if restore_headers else markdown
    md = _restore_symbol_lists(md, sorted_layout)
    md = _restore_inline_math(md, sorted_layout)
    md = re.sub(r"\$\$([^$]*)\$\$", _split_chinese_lead, md)
    md = _repair_embedded_math(md)
    md = _TABLE.sub(lambda m: _format_table(m[0], normalize_table_math), md)
    md = _arithmetic_grid(md, sorted_layout)
    md = _triangle_symbols(md)
    md = _circled_answers(md)
    md = _split_english_tail(md)
    md = _table_arrows(md)
    md = _unit_spacing(md)
    md = _safe_scripts(md)
    md = _math_primes(md)
    return _short_valuation_table(md)
