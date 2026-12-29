PROMPTS = {
    "text": "Extract the text in the image.",
    "table": "Parse the table in the image into OTSL.",
    "formula": "Identify the formula in the image and represent it using LATEX format.",
}
FORMULA_RETRY_INSTRUCTION = (
    "Return only one complete LaTeX expression. Do not include nested math "
    r"delimiters or standalone prose. Put words within the formula in \text{...}."
)
