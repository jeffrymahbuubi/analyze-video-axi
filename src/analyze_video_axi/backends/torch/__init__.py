"""PyTorch backends (speech, sounds, vision). Heavy imports stay inside this package."""

import os

# transformers 5.x fetches Hub kernels by default; models here come from pinned local folders only.
os.environ["USE_HUB_KERNELS"] = "NO"
