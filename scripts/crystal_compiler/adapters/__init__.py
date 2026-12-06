"""Star-DAG architecture backends (`base.py`, `qwen.py` ⊥ `inkling.py`)."""
from __future__ import annotations

from .base import ArchAdapter, CursorCaptureQuery, FittedSlotBlock, ModelGeometry, StaticWeightEdit
from .qwen import QwenArchAdapter

__all__ = [
    "ArchAdapter",
    "CursorCaptureQuery",
    "FittedSlotBlock",
    "ModelGeometry",
    "QwenArchAdapter",
    "StaticWeightEdit",
]
