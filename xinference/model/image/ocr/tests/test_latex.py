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
