# CI: linux
# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from ..latex import process_ocr_result_with_latex


@pytest.mark.parametrize(
    "text",
    [
        "Total $5.00, date 2026-12-23",
        "State-of-the-art widget $5.00, next-day shipping $0.50\n"
        "Date: 2026-12-23\n"
        "Pay at https://shop.example.com/pay?id=7",
        r"Saved to C:\temp\app-logs on 2026-12-23",
    ],
    ids=["single-price", "prices", "windows-path"],
)
def test_text_that_only_looks_like_latex_is_preserved(text):
    assert process_ocr_result_with_latex(text) == text


def test_formula_conversion_preserves_surrounding_text():
    before = "A state-of-the-art model gives "
    after = " on 2026-12-23, see https://ex.org/a-b?id=7 or call 555-0100."

    result = process_ocr_result_with_latex(
        {"text": before + r"\(E = mc^2\)" + after, "page": 3}
    )

    assert result["text"] == before + "$E = mc^2$" + after
    assert result["page"] == 3


@pytest.mark.parametrize(
    "formula, expected",
    [
        (r"\[a=b\]", "\n$$\na=b\n$$\n"),
        (r"\(\frac { x } { y }\)", r"$\frac{x}{y}$"),
    ],
)
def test_formula_conversion(formula, expected):
    assert process_ocr_result_with_latex(formula) == expected


@pytest.mark.parametrize("env", ["align", "align*"])
def test_align_environment_wraps_rows_in_aligned(env):
    text = f"\\begin{{{env}}}\na &= b + c \\\\\nd &= e\n\\end{{{env}}}"

    out = process_ocr_result_with_latex(text)

    assert (
        out == "\n$$\n\\begin{aligned}\na &= b + c \\\\\nd &= e\n\\end{aligned}\n$$\n"
    )


@pytest.mark.parametrize(
    "text",
    [
        "$$\n\\begin{align}\na &= b + c \\\\\nd &= e\n\\end{align}\n$$",
        "\\[\n\\begin{align*}\na &= b + c \\\\\nd &= e\n\\end{align*}\n\\]",
    ],
    ids=["already-dollar-wrapped", "bracket-wrapped"],
)
def test_align_inside_display_math_does_not_nest_delimiters(text):
    out = process_ocr_result_with_latex(text)

    assert out.count("$$") == 2
    assert "\\begin{aligned}\na &= b + c \\\\\nd &= e\n\\end{aligned}" in out


def test_align_between_separate_display_blocks_wraps_only_align():
    text = (
        "$$\nx = 1\n$$\n"
        "\\begin{align}\na &= b \\\\\nc &= d\n\\end{align}\n"
        "$$\ny = 2\n$$"
    )

    out = process_ocr_result_with_latex(text)

    assert out.count("$$") == 6
    assert "\n$$\n\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}\n$$\n" in out
    assert "$$\nx = 1\n$$" in out
    assert "$$\ny = 2\n$$" in out


def test_multiple_align_blocks_and_dict_result():
    text = (
        "\\begin{align}\na &= 1\n\\end{align}\n"
        "and\n"
        "\\begin{align*}\nb &= 2\n\\end{align*}"
    )

    out = process_ocr_result_with_latex({"text": text, "page": 1})

    assert out["page"] == 1
    assert out["latex_processing"]["latex_detected"] is True
    assert out["text"].count("\\begin{aligned}") == 2
    assert out["text"].count("\\end{aligned}") == 2
    assert out["text"].count("$$") == 4


@pytest.mark.parametrize(
    "prefix, suffix",
    [
        ("Use `$$` for display math.\n", ""),
        ("Use ``$$`` for display math.\n", ""),
        ("```markdown\n$$\n```\n", ""),
        ("Price \\$$10\n", "\n$$\nz = 1\n$$"),
        ("Use $$ for display math.\n", ""),
        ("don`t\n", "\nit`s"),
    ],
    ids=[
        "inline-code-dollars",
        "double-backtick-code-dollars",
        "fenced-code-dollars",
        "escaped-dollars",
        "unclosed-literal-dollars",
        "stray-backticks-across-lines",
    ],
)
def test_align_after_literal_dollars_remains_wrapped(prefix, suffix):
    text = f"{prefix}\\begin{{align}}x &= y\\end{{align}}{suffix}"

    out = process_ocr_result_with_latex(text)

    assert "\n$$\n\\begin{aligned}\nx &= y\n\\end{aligned}\n$$\n" in out


def test_align_inside_fenced_code_block_is_preserved():
    text = "```latex\n\\begin{align}x &= y\\end{align}\n```"

    assert process_ocr_result_with_latex(text) == text


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_align_after_empty_fenced_code_block_is_converted(fence):
    text = f"{fence}\n{fence}\n\\begin{{align}}x &= y\\end{{align}}"

    out = process_ocr_result_with_latex(text)

    assert out == (
        f"{fence}\n{fence}\n\n$$\n\\begin{{aligned}}\nx &= y\n\\end{{aligned}}\n$$\n"
    )


def test_unclosed_display_math_with_many_row_separators_is_linear():
    rows = 100
    body = ("x &= y \\\\\n" * rows) + "z &= w"
    text = f"$$\n\\begin{{align}}{body}\\end{{align}}"

    out = process_ocr_result_with_latex(text)

    assert out == f"$$\n\n$$\n\\begin{{aligned}}\n{body}\n\\end{{aligned}}\n$$\n"


@pytest.mark.parametrize("symbol", ["infty", "alpha", "pi"])
def test_symbol_at_the_end_of_a_line_keeps_the_newline(symbol):
    text = f"$$\nx = \\{symbol}\n$$\n\nNext paragraph."

    assert process_ocr_result_with_latex(text) == text


@pytest.mark.parametrize("output_format", ["markdown", "html", "latex"])
@pytest.mark.parametrize("bracket, formula", [("[4pt]", r"\[c\]"), ("(b)", r"\(c\)")])
def test_bracket_after_a_row_break_is_not_a_delimiter(output_format, bracket, formula):
    rows = f"$$\n\\begin{{array}}{{l}}\na \\\\{bracket} d\n\\end{{array}}\n$$\n"

    out = process_ocr_result_with_latex(rows + formula, output_format)

    assert out == rows + process_ocr_result_with_latex(formula, output_format)


def test_formula_after_a_line_break_is_converted():
    assert process_ocr_result_with_latex(r"a \\\(x\)") == r"a \\$x$"


@pytest.mark.parametrize("output_format", ["markdown", "html", "latex"])
@pytest.mark.parametrize("opening, closing", [("\\[", "\\]"), ("\\(", "\\)")])
@pytest.mark.parametrize(
    "body",
    [
        "\\begin{array}{l}a\\\\BRACKETb\\end{array}",
        "a\\\\",
        "a\\\\BRACKETb\\\\",
    ],
    ids=["bracket-after-row-break", "ends-with-row-break", "both"],
)
def test_only_an_odd_run_of_backslashes_ends_a_formula(
    output_format, opening, closing, body
):
    body = body.replace("BRACKET", closing[-1])

    def process(formula):
        text = f"{opening}{formula}{closing} text"
        return process_ocr_result_with_latex(text, output_format)

    assert process(body) == process("BODY").replace("BODY", body)


@pytest.mark.parametrize("output_format", ["markdown", "html", "latex"])
@pytest.mark.parametrize("opening, closing", [("\\[", "\\]"), ("\\(", "\\)")])
def test_two_row_breaks_before_a_delimiter_are_kept(output_format, opening, closing):
    def process(first, before=""):
        text = f"{before}{opening}{first}{closing} text {opening}b{closing}"
        return process_ocr_result_with_latex(text, output_format)

    expected = process("FIRST")
    assert " text " in expected
    assert process("a\\\\\\\\") == expected.replace("FIRST", "a\\\\\\\\")
    # The same goes for an opening delimiter.
    assert process("a", before="\\\\\\\\") == "\\\\\\\\" + expected.replace(
        "FIRST", "a"
    )


def test_excessive_backslashes_are_reduced_to_a_row_break():
    text = "$$\na \\\\\\\\ b \\\\\\\\[4pt] c\n$$"

    assert process_ocr_result_with_latex(text) == "$$\na \\\\ b \\\\[4pt] c\n$$"
