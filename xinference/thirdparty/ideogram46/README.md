# Ideogram 4.6 inference code

Source: https://github.com/ideogram-oss/ideogram4.6

Commit: `8d4685de27e2ba222dee8c757842c923f4cbb67d`

This copy contains the native pipeline modules used for FP8 and NF4 inference in
Xinference. Internal imports use relative paths, and bitsandbytes is imported
only by the NF4 loader. Xinference downloads model weights separately from the
selected model hub. The Python code uses Apache-2.0 (see `LICENSE`), and the
weight repositories provide their own license.
