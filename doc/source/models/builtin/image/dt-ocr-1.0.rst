.. _models_builtin_dt-ocr-1.0:

==========
DT-OCR-1.0
==========

- **Model Name:** DT-OCR-1.0
- **Model Family:** ocr
- **Abilities:** ocr
- **Available ControlNet:** None

Specifications
^^^^^^^^^^^^^^

- **Model ID:** inclusionAI/DT-OCR-1.0

Choose one engine. Each uses a separate model environment. For FP32 inference
on CPU, add ``--n-gpu none --device cpu`` to the Transformers command.

.. code-block:: bash

   xinference launch --model-name DT-OCR-1.0 --model-type image --model-uid dt-ocr \
       --model-engine transformers --enable-virtual-env

   xinference launch --model-name DT-OCR-1.0 --model-type image --model-uid dt-ocr \
       --model-engine vllm --enable-virtual-env

Xinference downloads DT-OCR from Hugging Face (``main``). The default
``task="document"`` loads PP-DocLayoutV4 on first use and returns Markdown
in reading order. Layout weights come from ModelScope (``master``) with
Hugging Face (``main``) as a fallback. To reuse a local copy, launch with
``--layout_model_path /path/to/PP-DocLayoutV4``.

The model environment installs CPU PaddlePaddle. On Linux ARM64, install
``libopenblas0-pthread``. For GPU layout detection, use a separate environment
with ``paddlepaddle-gpu==3.3.0`` in place of the CPU package.
``layout_device="auto"`` selects a GPU when available and falls back to CPU.

For cropped images, ``text``, ``table`` and ``formula`` skip layout detection
and return text, HTML and LaTeX respectively. Set ``table_format="otsl"``
for raw table output. ``max_new_tokens`` defaults to 16384 per region.

.. code-block:: python

   from pathlib import Path
   from xinference.client import Client

   model = Client("http://localhost:9997").get_model("dt-ocr")
   print(model.ocr(Path("table.png").read_bytes(), task="table", table_format="otsl"))
   print(model.ocr(Path("page.jpg").read_bytes(), task="document"))

Install ``pypdfium2`` on the API server for PDF uploads. Page numbers start
at 1. With ``return_dict=true``, each entry in ``pages`` contains ``page``
and ``result``. Each block in ``result.blocks`` includes its label, pixel
coordinates, reading order and recognized content.

.. code-block:: bash

   curl http://localhost:9997/v1/images/ocr -F model=dt-ocr -F image=@report.pdf \
       -F 'kwargs={"task":"document","pages":[1,2],"dpi":200,"return_dict":true}'
