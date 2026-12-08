.. _models_builtin_paddleocr-vl-1.8:

================
PaddleOCR-VL-1.8
================

- **Model Name:** PaddleOCR-VL-1.8
- **Model Family:** ocr
- **Abilities:** ocr
- **Available ControlNet:** None

Specifications
^^^^^^^^^^^^^^

- **Model ID:** PaddlePaddle/PaddleOCR-VL-1.8

Transformers
^^^^^^^^^^^^

PaddleOCR-VL-1.8 uses Transformers 5.25.0 and requires a model interpreter
running Python 3.11 or later. To launch this model through the CLI or REST
API, run the Xinference worker on Python 3.11 or later.

Execute the following command to launch the model::

   xinference launch --model-name PaddleOCR-VL-1.8 --model-type image

vLLM
^^^^

Use vLLM 0.34.0 with Transformers 5.22.2 and Python 3.11 or later.
Enable the model virtual environment to install the vLLM dependencies
separately::

   xinference launch --model-name PaddleOCR-VL-1.8 --model-type image --model-engine vllm --enable-virtual-env

Both engines accept region images at ``POST /v1/images/ocr``. Set
``kwargs.task`` to ``ocr`` (default), ``table``, ``formula``, ``chart``,
``spotting``, or ``seal``.
