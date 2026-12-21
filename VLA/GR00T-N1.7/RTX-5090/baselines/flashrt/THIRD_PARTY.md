# FlashRT

[FlashRT f0653da8](https://github.com/flashrt-project/FlashRT/tree/f0653da8ed18505d2bd2177c78f9eac6cb6626ee) is distributed under the [Apache License, Version 2.0](FLASHRT_LICENSE).

The buffer setup in `backbone.py` adapts `flash_rt/frontends/torch/groot_n17_rtx_fp8.py`. It runs all 24 ViT layers and adds patch embedding, the main merger and fresh image-token insertion. The corresponding code in `frontend.py` follows `groot_n17_thor_fp8.py`. The compiled operators and the rest of the Python frontend come from a separate pinned checkout at run time.
