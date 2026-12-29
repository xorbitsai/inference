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

"""
LaTeX processing utilities for OCR text formatting.

This module provides functions to process LaTeX formulas in OCR text,
making them compatible with different output formats like Markdown,
HTML, and pure LaTeX.
"""

import re
from typing import Any, Dict, Union

_ALIGN_ENV_RE = re.compile(
    r"\\begin\{align(\*?)\}(.*?)\\end\{align\1\}",
    flags=re.DOTALL,
)
_MARKDOWN_ALIGN_TOKEN_RE = re.compile(
    r"(?P<fence>(?:^|(?<=\n))[ \t]*(?:(?P<bfence>`{3,})[^\n`]*|(?P<tfence>~{3,})[^\n]*))"
    r"|(?P<ticks>`+)"
    r"|(?P<escaped>\\\\|\\\$|\\`)"
    r"|(?P<display>\$\$)"
    r"|(?P<align>\\begin\{align(?P<star>\*?)\})"
)
_SYMBOL_SPACE_RE = re.compile(
    r"\\(alpha|beta|gamma|delta|epsilon|theta|lambda|mu|pi|sigma|phi|omega"
    r"|Delta|Sigma|Pi|infty|pm|times|div|neq|leq|geq|approx|in|subset|supset"
    r"|int|sum|prod|partial|nabla|sqrt)[^\S\n]"
)
# An odd run before a bracket is made of row breaks and a delimiter, so it is kept.
_EXCESSIVE_BACKSLASHES_RE = re.compile(r"(?<!\\)(?!(?:\\\\)*\\[\[\]()])\\{4,}")
# An even run of backslashes before a bracket is made of row breaks, as in
# "\\[4pt]" and "a \\) b". Only an odd run ends with a delimiter.
_BLOCK_FORMULA_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)\\\[(.*?(?<!\\)(?:\\\\)*)\\\]", flags=re.DOTALL
)
_INLINE_FORMULA_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)\\\((.*?(?<!\\)(?:\\\\)*)\\\)", flags=re.DOTALL
)


def _format_aligned_body(body: str) -> str:
    stripped = body.strip()
    return f"\\begin{{aligned}}\n{stripped}\n\\end{{aligned}}" if stripped else ""


def _find_closing_double_dollar(text: str, start: int) -> int:
    pos = start
    while True:
        idx = text.find("$$", pos)
        if idx == -1:
            return -1
        backslashes = 0
        j = idx - 1
        while j >= start and text[j] == "\\":
            backslashes += 1
            j -= 1
        if backslashes % 2 == 0:
            return idx
        pos = idx + 1


def _find_closing_fence_end(
    text: str, start: int, fence_char: str, fence_len: int
) -> int:
    n = len(text)
    if start >= n or text[start] != "\n":
        return n
    line_start = start + 1
    while line_start < n:
        nl = text.find("\n", line_start)
        line_end = n if nl == -1 else nl
        stripped = text[line_start:line_end].strip(" \t\r")
        if len(stripped) >= fence_len and all(ch == fence_char for ch in stripped):
            return line_end
        if nl == -1:
            break
        line_start = nl + 1
    return n


def _find_closing_inline_code_end(text: str, start: int, tick_len: int) -> int:
    line_end = text.find("\n", start)
    limit = len(text) if line_end == -1 else line_end
    pos = start
    while pos < limit:
        idx = text.find("`", pos, limit)
        if idx == -1:
            return -1
        run_end = idx + 1
        while run_end < limit and text[run_end] == "`":
            run_end += 1
        if run_end - idx == tick_len:
            return run_end
        pos = run_end
    return -1


def _convert_markdown_align_environments(text: str) -> str:
    """Convert align/align* environments for Markdown in a single linear pass."""
    if r"\begin{align" not in text:
        return text

    out = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _MARKDOWN_ALIGN_TOKEN_RE.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        if match.start() > pos:
            out.append(text[pos : match.start()])

        if match.group("fence") is not None:
            fmarker = match.group("bfence") or match.group("tfence")
            assert fmarker is not None
            end = _find_closing_fence_end(text, match.end(), fmarker[0], len(fmarker))
            out.append(text[match.start() : end])
            pos = end
        elif match.group("ticks") is not None:
            close_end = _find_closing_inline_code_end(
                text, match.end(), len(match.group("ticks"))
            )
            if close_end != -1:
                out.append(text[match.start() : close_end])
                pos = close_end
            else:
                out.append(match.group(0))
                pos = match.end()
        elif match.group("escaped") is not None:
            out.append(match.group(0))
            pos = match.end()
        elif match.group("display") is not None:
            close_idx = _find_closing_double_dollar(text, match.end())
            if close_idx == -1:
                out.append(match.group(0))
                pos = match.end()
            else:
                math = text[match.end() : close_idx]
                if r"\begin{align" in math:
                    math = _ALIGN_ENV_RE.sub(
                        lambda m: _format_aligned_body(m.group(2)), math
                    )
                out.append(f"$${math}$$")
                pos = close_idx + 2
        else:
            star = match.group("star")
            end_tag = f"\\end{{align{star}}}"
            end_idx = text.find(end_tag, match.end())
            if end_idx == -1:
                out.append(match.group(0))
                pos = match.end()
            else:
                aligned = _format_aligned_body(text[match.end() : end_idx])
                if not aligned:
                    out.append("\n$$\n\n$$\n")
                else:
                    out.append(f"\n$$\n{aligned}\n$$\n")
                pos = end_idx + len(end_tag)

    return "".join(out)


def process_latex_formulas(text: str, output_format: str = "markdown") -> str:
    """
    Process LaTeX formulas in OCR text to make them compatible with different output formats.

    Args:
        text: The OCR text containing LaTeX formulas
        output_format: Target format ("markdown", "html", "latex", "gradio")

    Returns:
        Processed text with formulas converted to the target format
    """
    if not text:
        return text

    processed_text = text

    if output_format == "markdown":
        # Convert \[ ... \] to $$ ... $$ for block math in Markdown
        processed_text = _BLOCK_FORMULA_RE.sub(
            lambda m: f"{m.group(1)}\n$$\n{m.group(2).strip()}\n$$\n",
            processed_text,
        )

        # Convert \( ... \) to $ ... $ for inline math in Markdown
        processed_text = _INLINE_FORMULA_RE.sub(
            lambda m: f"{m.group(1)}${m.group(2).strip()}$",
            processed_text,
        )

        # Handle common LaTeX math environments
        # Convert \begin{equation} ... \end{equation} to $$ ... $$
        processed_text = re.sub(
            r"\\begin\{equation\}(.*?)\\end\{equation\}",
            lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n",
            processed_text,
            flags=re.DOTALL,
        )

        # Convert \begin{align} ... \end{align} (and align*) to valid Markdown
        # display math by preserving the alignment environment as aligned.
        processed_text = _convert_markdown_align_environments(processed_text)

        # Convert \begin{gather} ... \end{gather} to $$ ... $$
        processed_text = re.sub(
            r"\\begin\{gather\}(.*?)\\end\{gather\}",
            lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n",
            processed_text,
            flags=re.DOTALL,
        )

    elif output_format == "html":
        # Convert \[ ... \] to <div>...</div> with proper formatting
        processed_text = _BLOCK_FORMULA_RE.sub(
            lambda m: (
                f'{m.group(1)}<div class="math-display">'
                f"\\[{m.group(2).strip()}\\]</div>"
            ),
            processed_text,
        )

        # Convert \( ... \) to <span>...</span> for inline math
        processed_text = _INLINE_FORMULA_RE.sub(
            lambda m: (
                f'{m.group(1)}<span class="math-inline">'
                f"\\({m.group(2).strip()}\\)</span>"
            ),
            processed_text,
        )

    elif output_format == "latex":
        # Keep original LaTeX format, just clean up spacing
        processed_text = _BLOCK_FORMULA_RE.sub(
            lambda m: f"{m.group(1)}\\[\n{m.group(2).strip()}\n\\]",
            processed_text,
        )

        processed_text = _INLINE_FORMULA_RE.sub(
            lambda m: f"{m.group(1)}\\({m.group(2).strip()}\\)",
            processed_text,
        )

    return processed_text


def clean_latex_syntax(text: str) -> str:
    """
    Clean up common LaTeX syntax issues in OCR text.

    Args:
        text: The OCR text containing LaTeX

    Returns:
        Cleaned LaTeX text
    """
    if not text:
        return text

    # Fix common OCR errors in LaTeX
    cleaned = text

    # Fix double backslashes that might be mangled, but preserve LaTeX delimiters
    # Only fix excessive backslashes (3+), not double backslashes which are valid LaTeX
    cleaned = _EXCESSIVE_BACKSLASHES_RE.sub(r"\\\\", cleaned)

    # Fix fractions that might be incorrectly spaced
    cleaned = re.sub(
        r"\\frac\s*\{\s*(\w+)\s*\}\s*\{\s*(\w+)\s*\}", r"\\frac{\1}{\2}", cleaned
    )

    # Fix superscripts and subscripts
    cleaned = re.sub(r"\^\s*\{\s*(\w+)\s*\}", r"^{\1}", cleaned)
    cleaned = re.sub(r"_\s*\{\s*(\w+)\s*\}", r"_{\1}", cleaned)

    # Use a plain space after these symbols. A newline has to stay, or a closing
    # "$$" moves to the line of the formula and no longer ends it.
    cleaned = _SYMBOL_SPACE_RE.sub(r"\\\1 ", cleaned)

    return cleaned


def process_ocr_latex(text: str, output_format: str = "markdown") -> str:
    """
    Convenience function to process OCR text containing LaTeX formulas.

    This function combines LaTeX syntax cleaning and formula formatting
    in a single call, which is useful for OCR post-processing.

    Args:
        text: The OCR text containing LaTeX formulas
        output_format: Target format ("markdown", "html", "latex", "gradio")

    Returns:
        Processed text with cleaned LaTeX syntax and properly formatted formulas
    """
    if not text:
        return text

    # First clean up LaTeX syntax issues
    cleaned_text = clean_latex_syntax(text)

    # Then convert formulas to the desired format
    processed_text = process_latex_formulas(cleaned_text, output_format)

    return processed_text


def contains_latex(text: str) -> bool:
    """
    Detect if text contains LaTeX formulas.

    Args:
        text: The text to check for LaTeX formulas

    Returns:
        True if the text contains LaTeX formulas, False otherwise
    """
    if not text:
        return False

    # Check for common LaTeX indicators
    latex_indicators = [
        r"\\\[.*?\\\]",  # Block formulas \[...\]
        r"\\\(.*?\\\)",  # Inline formulas \(...\)
        r"\$.*?\$",  # Inline formulas $...$
        r"\$\$.*?\$\$",  # Block formulas $$...$$
        r"\\begin\{.*?\}",  # LaTeX environments
        r"\\[a-zA-Z]+\{",  # LaTeX commands with arguments
        r"\\[a-zA-Z]+",  # Simple LaTeX commands
    ]

    for pattern in latex_indicators:
        if re.search(pattern, text):
            return True

    return False


def process_ocr_result_with_latex(
    result: Union[str, Dict[str, Any]],
    output_format: str = "markdown",
    debug_info: bool = False,
) -> Union[str, Dict[str, Any]]:
    """
    Process OCR results, applying LaTeX formatting if needed.

    This is a unified function to handle both LaTeX detection and processing
    for OCR results, supporting both string and dict formats.

    Args:
        result: OCR result, either as string or dict with 'text' key
        output_format: Target format ("markdown", "html", "latex", "gradio")
        debug_info: Whether to print debug information about LaTeX processing

    Returns:
        Processed result with LaTeX formulas formatted appropriately
    """
    # Handle dict format (from visualize_ocr and other methods)
    if isinstance(result, dict):
        if "text" not in result:
            return result

        text = result["text"]
        if not contains_latex(text):
            return result

        # Process LaTeX
        processed_text = process_ocr_latex(text, output_format)

        # Create new result dict with processed text
        processed_result = result.copy()
        processed_result["text"] = processed_text
        processed_result["latex_processing"] = {
            "latex_detected": True,
            "output_format": output_format,
        }

        if debug_info:
            print("🧮 LaTeX Formula Processing:")
            original_block_formulas = len(re.findall(r"\\\[(.*?)\\\]", text, re.DOTALL))
            original_inline_dollar = len(re.findall(r"\$(.*?)\$", text, re.DOTALL))
            original_inline_paren = len(re.findall(r"\\\((.*?)\\\)", text, re.DOTALL))
            converted_inline = len(re.findall(r"\$(.*?)\$", processed_text, re.DOTALL))

            print(f"  - Original block formulas (\\[...\\]): {original_block_formulas}")
            print(f"  - Original inline formulas ($...$): {original_inline_dollar}")
            print(f"  - Original inline formulas (\\(...\\)): {original_inline_paren}")
            print(f"  - Final inline formulas ($...$): {converted_inline}")
            print(
                f"  - Format: Markdown-compatible ($...$ for inline, $$...$$ for block)"
            )

        return processed_result

    # Handle string format
    else:
        # Ensure result is treated as string
        text_result = str(result)

        if not contains_latex(text_result):
            return result

        if debug_info:
            print("🧮 LaTeX Formula Processing:")
            original_block_formulas = len(
                re.findall(r"\\\[(.*?)\\\]", text_result, re.DOTALL)
            )
            original_inline_dollar = len(
                re.findall(r"\$(.*?)\$", text_result, re.DOTALL)
            )
            original_inline_paren = len(
                re.findall(r"\\\((.*?)\\\)", text_result, re.DOTALL)
            )

        processed_text = process_ocr_latex(text_result, output_format)

        if debug_info:
            converted_inline = len(re.findall(r"\$(.*?)\$", processed_text, re.DOTALL))
            print(f"  - Original block formulas (\\[...\\]): {original_block_formulas}")
            print(f"  - Original inline formulas ($...$): {original_inline_dollar}")
            print(f"  - Original inline formulas (\\(...\\)): {original_inline_paren}")
            print(f"  - Final inline formulas ($...$): {converted_inline}")
            print(
                f"  - Format: Markdown-compatible ($...$ for inline, $$...$$ for block)"
            )

        return processed_text
