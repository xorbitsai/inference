# Ideogram 4.6 BF16 pipeline

This package retains the classic Ideogram 4.6 pipeline, transformer, output
class, and snapback postprocessing from [Hugging Face Diffusers PR #15555][pr],
at commit [`7db8167bea15e9ee2db2dc23d0436ddfa6f719a8`][commit]. The source
files retain their original copyright notices and [Apache 2.0 license](LICENSE).

Xinference loads the checkpoint components separately and constructs the
pipeline from those components. The shared Diffusers runtime comes from
`diffusers==0.43.0`. The local changes adapt imports to this package and omit
the pipeline LoRA loader mixin because the Xinference image adapter does not
expose it.

[pr]: https://github.com/huggingface/diffusers/pull/15555
[commit]: https://github.com/huggingface/diffusers/commit/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8
