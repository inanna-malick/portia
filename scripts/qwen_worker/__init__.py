"""Internal cohesive submodules for `scripts/portia_qwen_stdio_worker.py`."""
from __future__ import annotations

import os
import warnings

for _k, _v in (
    ("PYTORCH_ENABLE_MPS_FALLBACK", "1"),
    ("TRANSFORMERS_VERBOSITY", "error"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ.setdefault(_k, _v)
warnings.filterwarnings("ignore")
