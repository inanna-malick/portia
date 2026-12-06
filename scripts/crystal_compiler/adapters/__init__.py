"""Star-DAG architecture backends (`base.py`, `qwen.py` ⊥ `inkling.py`)."""
from __future__ import annotations

from .base import (
    MAX_WIDENED_SLOTS,
    ArchAdapter,
    CapturedCursorPoint,
    CursorCaptureQuery,
    FittedSlotBlock,
    ModelGeometry,
    StaticWeightEdit,
    allocate_non_overlapping_slots,
    eval_swiglu_activation,
)
from .qwen import QwenArchAdapter

__all__ = [
    "MAX_WIDENED_SLOTS",
    "ArchAdapter",
    "CapturedCursorPoint",
    "CursorCaptureQuery",
    "FittedSlotBlock",
    "ModelGeometry",
    "QwenArchAdapter",
    "StaticWeightEdit",
    "allocate_non_overlapping_slots",
    "eval_swiglu_activation",
]
