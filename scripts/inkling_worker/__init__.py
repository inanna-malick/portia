"""Dumb-tensor `48`-visit `Inkling2Loop` JSON-over-stdio worker package (`ADR-01`, `ADR-03`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

from .attention_kernels import SplitLseGlobalAttention, SwaRingAttention
from .deflation import (
    ConformalGateSpec,
    Visit41DeflationStepper,
    WhitenerState,
    apply_qr_deflation,
    calibrate_conformal_threshold,
    fit_conformal_fisher_gate,
    fit_ledoit_wolf,
    fit_symmetric_qr_deflator,
    qr_deflation_spectral_norm,
    shannon_entropy_weighted_kl,
)
from .engine import (
    EXO_CHANNEL_TOKEN_IDS,
    EXO_CHANNEL_TOKEN_STRINGS,
    InklingStdioWorker,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
    strip_completed_thinking_spans,
    tokenize_tml_v0_wire_text,
)
from .kv_snapshots import (
    INKLING_COLLAR_TOKENS,
    TipCropCheckpoint,
    TurnBoundarySnapshot,
    TurnBoundarySnapshotStore,
    capture_tip_crop_checkpoint,
    crop_tip_exact,
)
from .self_test import run_self_test
from .sidecar_banks import (
    SidecarMoEWrapper,
    SoftcappedSwiGLUSidecar,
    VisitStepSidecarBank,
    VocabChannelPatch,
    compute_shortconv_cursor_gain,
    precompensate_w_down_for_shortconv,
    project_vocab_rows_to_inkling_hypersphere,
    softcapped_gate_zener,
)
from .visit48_capture import PORTIA_INKLING_VISIT48_SCHEMA_V1, capture_visit48_safetensors

__all__ = [
    "ConformalGateSpec",
    "EXO_CHANNEL_TOKEN_IDS",
    "EXO_CHANNEL_TOKEN_STRINGS",
    "INKLING_COLLAR_TOKENS",
    "InklingStdioWorker",
    "LiveInkling2LoopEngine",
    "PORTIA_INKLING_VISIT48_SCHEMA_V1",
    "SidecarMoEWrapper",
    "SoftcappedSwiGLUSidecar",
    "SplitLseGlobalAttention",
    "SwaRingAttention",
    "TipCropCheckpoint",
    "TurnBoundarySnapshot",
    "TurnBoundarySnapshotStore",
    "Visit41DeflationStepper",
    "VisitStepSidecarBank",
    "VocabChannelPatch",
    "WhitenerState",
    "apply_qr_deflation",
    "calibrate_conformal_threshold",
    "capture_tip_crop_checkpoint",
    "capture_visit48_safetensors",
    "compute_shortconv_cursor_gain",
    "crop_tip_exact",
    "fit_conformal_fisher_gate",
    "fit_ledoit_wolf",
    "fit_symmetric_qr_deflator",
    "handle_inkling_worker_request",
    "precompensate_w_down_for_shortconv",
    "project_vocab_rows_to_inkling_hypersphere",
    "qr_deflation_spectral_norm",
    "run_self_test",
    "shannon_entropy_weighted_kl",
    "softcapped_gate_zener",
    "strip_completed_thinking_spans",
    "tokenize_tml_v0_wire_text",
]
