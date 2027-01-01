"""Prepare OCR formulas for display without applying prose cleanup."""

import re


_WRAPPERS = (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$"))
_MATH_DELIMITERS = {token for pair in _WRAPPERS for token in pair}
_TEX_OPENERS = (r"\[", r"\(")
_TEX_CLOSERS = (r"\]", r"\)")
_TEXT_COMMANDS = {
    r"\text", r"\textnormal", r"\textrm", r"\textsf", r"\texttt",
    r"\textbf", r"\textit", r"\textup", r"\textsl", r"\textsc",
    r"\mbox", r"\hbox", r"\operatorname",
}
_MATH_SYMBOLS = {
    "×": r"\times ", "÷": r"\div ", "±": r"\pm ", "∓": r"\mp ",
    "≤": r"\leq ", "≥": r"\geq ", "≠": r"\neq ",
    "∴": r"\therefore ", "∵": r"\because ", "−": "-", "％": r"\%",
}
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_PLAIN_TEXT_GROUP = re.compile(r"(\\text\s*\{)([^{}]*)(\})")
_UNIT_PARENS = re.compile(r"（([A-Za-z]+(?:/[A-Za-z]+)?)）")
_TOKEN = re.compile(
    r"\\(?:(?P<env>begin|end)\s*\{\s*(?P<name>[A-Za-z][\w*@-]*)\s*\}"
    r"|[A-Za-z]+|[^\n])|\$\$|[{}$]|%[^\n]*"
    + f"|[{re.escape(''.join(_MATH_SYMBOLS))}]"
)


def formula_body(content):
    """Remove a complete outer wrapper or a single stray edge delimiter."""
    text = content.strip()
    for left, right in _WRAPPERS:
        if not text.startswith(left):
            continue
        depth = 0
        for match in _TOKEN.finditer(text, len(left)):
            token = match[0]
            if token == "{":
                depth += 1
            elif token == "}":
                depth -= 1
            elif token == right and depth == 0:
                if match.end() == len(text):
                    return text[len(left):match.start()].strip()
                break
        break

    if text.startswith(_TEX_OPENERS) or text.endswith(_TEX_CLOSERS):
        tokens = list(_TOKEN.finditer(text))
        first, last = tokens[0], tokens[-1]
        if first.start() == 0 and first[0] in _TEX_OPENERS:
            body = text[first.end():].strip()
        elif last.end() == len(text) and last[0] in _TEX_CLOSERS:
            body = text[:last.start()].strip()
        else:
            return text
        if _body_syntax_issue(body) is None:
            return body
    return text


def formula_syntax_issue(content):
    """Return the first structural issue that warrants retrying formula OCR."""
    return _body_syntax_issue(formula_body(content))


def _body_syntax_issue(body):
    if not body:
        return "empty_formula"

    groups = []
    environments = []
    pending_text_group = False
    for match in _TOKEN.finditer(body):
        token = match[0]
        in_text = bool(groups and groups[-1])
        if token in _MATH_DELIMITERS and not in_text:
            return "unexpected_math_delimiter"
        if token == "{":
            groups.append(in_text or pending_text_group)
        elif token == "}":
            if not groups:
                return "unmatched_closing_brace"
            groups.pop()

        environment = match["env"]
        if environment == "begin":
            environments.append(match["name"])
        elif environment == "end":
            if not environments or environments.pop() != match["name"]:
                return "unmatched_environment"
        elif token in (r"\begin", r"\end"):
            return "invalid_environment"
        pending_text_group = token in _TEXT_COMMANDS

    if groups:
        return "unclosed_group"
    if environments:
        return "unclosed_environment"
    return None


def normalize_formula_symbols(body):
    """Use LaTeX commands for math glyphs and preserve ordinary text."""
    text_groups = []
    pending_text_group = False
    changes = []
    for match in _TOKEN.finditer(body):
        token = match[0]
        in_text = bool(text_groups and text_groups[-1])
        if token == "{":
            text_groups.append(in_text or pending_text_group)
        elif token == "}" and text_groups:
            text_groups.pop()
        elif not in_text and token in _MATH_SYMBOLS:
            changes.append(match)
        pending_text_group = token in _TEXT_COMMANDS

    pieces = []
    cursor = 0
    for match in changes:
        pieces.extend((body[cursor:match.start()], _MATH_SYMBOLS[match[0]]))
        cursor = match.end()
    pieces.append(body[cursor:])
    text = "".join(pieces)

    def normalize_unit(match):
        value = match[2]
        if _CJK.search(value):
            value = _UNIT_PARENS.sub(r"(\1)", value)
        return match[1] + value + match[3]

    return _PLAIN_TEXT_GROUP.sub(normalize_unit, text).rstrip()
