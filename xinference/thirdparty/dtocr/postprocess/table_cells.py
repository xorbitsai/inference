"""Conservative formatting for plain HTML table cells during Markdown assembly."""
import re


_CELL = re.compile(r"(<td\b[^>]*>)([^<>]*)(</td>)", re.IGNORECASE)
_BLANK = re.compile(r"(?<![a-zA-Z0-9_])___(?![a-zA-Z0-9_])")
_INLINE = re.compile(r"(?<![\\$])\$([^\n$]+?)(?<!\\)\$(?!\$)")
_TEXT_COMMAND = re.compile(r"\\(?:text\w*|operatorname|mbox|hbox|verb)\b")
_DERIVATIVE = re.compile(r"(?<![a-zA-Z\\])([a-zA-Z])('+)(?=\s*(?:\(|\\left\s*\())")


def _format_derivative(match: re.Match) -> str:
    primes = " ".join([r"\prime"] * len(match[2]))
    return match[1] + "^{" + primes + "}"


def _format_math(span: re.Match) -> str:
    body = span[1]
    if _TEXT_COMMAND.search(body):
        return span[0]
    return "$" + _DERIVATIVE.sub(_format_derivative, body) + "$"


def _format_cell(match: re.Match) -> str:
    opening, value, closing = match.groups()
    if "`" in value:
        return match[0]
    if "$" not in value:
        if any(marker in value for marker in ("/", "@", "\\")):
            return match[0]
        value = _BLANK.sub("____", value)
    elif "$$" not in value and r"\$" not in value and value.count("$") % 2 == 0:
        value = _INLINE.sub(_format_math, value)
    return opening + value + closing


def normalize_table_cells(table: str) -> str:
    """Expand isolated blanks and spell out primes on inline function calls."""
    if not (table.startswith("<table") and table.endswith("</table>")):
        return table
    if "___" not in table and "'" not in table:
        return table
    return _CELL.sub(_format_cell, table)
