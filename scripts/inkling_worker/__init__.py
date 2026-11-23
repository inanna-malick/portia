"""Dumb-tensor `48`-visit `Inkling2Loop` JSON-over-stdio worker package (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

from .attention_kernels import SplitLseGlobalAttention, SwaRingAttention
from .engine import InklingStdioWorker, LiveInkling2LoopEngine, tokenize_tml_v0_wire_text
from .kv_snapshots import TurnBoundarySnapshot, TurnBoundarySnapshotStore
from .protocol import handle_inkling_worker_request
from .self_test import run_self_test
from .sidecar_banks import SoftcappedSwiGLUSidecar, VisitStepSidecarBank
from .visit48_capture import PORTIA_INKLING_VISIT48_SCHEMA_V1, capture_visit48_safetensors

__all__ = [
    "InklingStdioWorker",
    "LiveInkling2LoopEngine",
    "PORTIA_INKLING_VISIT48_SCHEMA_V1",
    "SoftcappedSwiGLUSidecar",
    "SplitLseGlobalAttention",
    "SwaRingAttention",
    "TurnBoundarySnapshot",
    "TurnBoundarySnapshotStore",
    "VisitStepSidecarBank",
    "capture_visit48_safetensors",
    "handle_inkling_worker_request",
    "run_self_test",
    "tokenize_tml_v0_wire_text",
]
