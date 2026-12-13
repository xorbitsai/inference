.. _models_builtin_mistral-multimodal-embed-1b:

===========================
Mistral-Multimodal-Embed-1B
===========================

- **Model Name:** Mistral-Multimodal-Embed-1B
- **Languages:** multilingual
- **Abilities:** embed, embed_vision, embed_video

Specifications
^^^^^^^^^^^^^^

- **Dimensions:** 1024
- **Truncation budget (tokens):** 32768
- **Model ID:** mistralai/Mistral-Multimodal-Embed-1B
- **Model Hubs**: `Hugging Face <https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B>`__, `ModelScope <https://modelscope.cn/models/mistralai/Mistral-Multimodal-Embed-1B>`__

Execute the following command to launch the model::

   xinference launch --model-name Mistral-Multimodal-Embed-1B --model-type embedding \
     --model-engine sentence_transformers --model-uid mistral-embed \
     --download_hub modelscope

Multimodal retrieval
^^^^^^^^^^^^^^^^^^^^

Use ``--model-engine`` to select ``sentence_transformers`` or ``transformers``.
Both engines run the model's custom code and require Python 3.11 or later.
Use ``--download_hub modelscope`` for the ``master`` revision or
``--download_hub huggingface`` for ``main``.

Send one text, image, or video per item to ``POST /v1/embeddings``. You can mix
modalities in a batch. Combining text and an image in one item raises an error.
The SDK returns one L2-normalized float32 vector per item in input order.
The dot product gives the cosine similarity between any two vectors.

.. code-block:: python

   from xinference.client import Client

   model = Client("http://localhost:9997").get_model("mistral-embed")
   assets = "https://raw.githubusercontent.com/mistral/mistral-multimodal-embed/main/assets"
   result = model.create_embedding([
       "a windmill",
       {"image": f"{assets}/images/image_00.jpg"},
       {"video": f"{assets}/videos/video_02.mp4"},
   ])
   text, image, video = [item["embedding"] for item in result["data"]]
   for candidate in (image, video):
       print(sum(a * b for a, b in zip(text, candidate)))

Images retain their aspect ratio with ``keep_ratio`` at 448 px. The video
encoder processes 16 evenly spaced frames in chronological order at 224 px.
You can also pass an image as a base64 data URL.

The model has no fixed text limit. By default, Xinference keeps the entire
text. A positive ``truncate_prompt_tokens`` value must be at least ``2`` to
include both BOS and EOS. Xinference rejects ``1``. Use ``0`` for empty text
or ``-1`` for the Xinference budget of 32768 tokens.
