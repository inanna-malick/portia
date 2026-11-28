"""Automated Cognitive Wire-Friction Profiler (`Cachegrind + Flamegraphs for (Weights x Wire)`).

Implements five deterministic `H = 0` wire-friction detectors over multi-turn agent transcripts
(`portia-sql`, `portia-exo`, and generic `spans` JSONL) across hybrid `Gated-DeltaNet + Full-GQA`,
pure `Full-GQA`, and sliding-window (`SWA`) checkpoints:

1. `cache_thrash` — `DeltaNet` Householder self-erasure ratio (`rho_thrash`), intra-span repeated-key
                    cosine collision density (`cos > 0.85` with `>= 3` prior keys), & `SWA` eviction blame.
2. `dead_weight`  — Token-budget share vs. downstream `AtP*` (`|grad * dh|`) + `Full-GQA` saliency (`BloatRatio`).
3. `washout`      — Layerwise margin `m(l)` classifier (`MISSING_WIRE_AFFORDANCE` vs `LATE_CLUTTER_WASHOUT`
                    with Top-3 late overwriting `Full-GQA` heads and attended clutter spans).
4. `motor_tax`    — Structural/escaping vs. semantic token partition (`syntax_token_pct`, `syntax_nll_bits_pct`,
                    `peak_syntax_entropy_bits`).
5. `causal_order` — Front-loaded uncertainty inversion (`early_semantic_entropy / late_semantic_entropy >= 2.0x`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..model_hooks import (
    _get_layers,
    _get_norm_eps,
    _get_unembedding_and_final_norm,
    _locate_embed_and_lm_head,
    _resolve_language_config,
    _unwrap_language_model,
    apply_exact_rmsnorm,
    load_qwen_for_mech_interp,
    reconstruct_gqa_layer_head_writes,
)
from ..scopes.deltanet_state_scope import (
    DeltaNetStateScope,
    _l2norm_fp32,
    project_deltanet_qkv_gates,
    step_deltanet_recurrence_state,
)
from ..scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer, _clean_plot_token

DEFAULT_THRASH_RATIO_WARN: float = 3.0
DEFAULT_THRASH_RATIO_HIGH: float = 4.5
DEFAULT_KEY_COLLISION_COS: float = 0.85
DEFAULT_KEY_COLLISION_MIN_PRIOR: int = 3
DEFAULT_KEY_COLLISION_WARN: float = 0.30
DEFAULT_KEY_COLLISION_HIGH: float = 0.45
DEFAULT_MIN_THRASH_SPAN_TOKENS: int = 16

DEFAULT_SWA_CASUALTY_GQA_SHARE: float = 0.08
DEFAULT_SWA_BLAME_TOKENS_WARN: float = 24.0

DEFAULT_BLOAT_MIN_TOKEN_SHARE_PCT: float = 10.0
DEFAULT_BLOAT_SALIENCY_FLOOR_PCT: float = 0.25
DEFAULT_BLOAT_RATIO_WARN: float = 5.0
DEFAULT_BLOAT_RATIO_HIGH: float = 10.0

DEFAULT_WASHOUT_AFFORDANCE_FLOOR: float = 1.0
DEFAULT_WASHOUT_DROP_WARN: float = 2.0
DEFAULT_WASHOUT_DROP_HIGH: float = 3.5

DEFAULT_MOTOR_MIN_SPAN_TOKENS: int = 6
DEFAULT_MOTOR_SYNTAX_TOKEN_PCT_WARN: float = 32.0
DEFAULT_MOTOR_SYNTAX_NLL_PCT_WARN: float = 38.0
DEFAULT_MOTOR_PEAK_SYNTAX_ENTROPY_BITS: float = 2.5

DEFAULT_CAUSAL_MIN_SEMANTIC_TOKENS: int = 8
DEFAULT_CAUSAL_INVERSION_RATIO_WARN: float = 2.0
DEFAULT_CAUSAL_INVERSION_RATIO_HIGH: float = 3.0
DEFAULT_CAUSAL_MIN_EARLY_ENTROPY_BITS: float = 1.50

from .cache_thrash import (  # noqa: E402
    SpanCacheThrashMetrics,
    SwaEvictionRecord,
    analyze_episode_cache_thrash,
    compute_intra_span_key_collision_density,
    compute_span_deltanet_thrash_from_projections,
    compute_swa_eviction_casualties,
)
from .causal_order import (  # noqa: E402
    SpanCausalOrderMetrics,
    analyze_span_causal_order,
)
from .dead_weight import (  # noqa: E402
    SpanDeadWeightMetrics,
    compute_dead_weight_flamegraph,
)
from .motor_tax import (  # noqa: E402
    SpanMotorTaxMetrics,
    analyze_action_span_motor_tax,
    classify_action_token_is_structural,
)
from .plates import render_wire_friction_flamegraph_card  # noqa: E402
from .runner import (  # noqa: E402
    DecisionCursorSpec,
    TranscriptEpisode,
    TranscriptSpan,
    WireFrictionWarning,
    build_wire_friction_argparser,
    load_episodes_from_transcript,
    profile_episode_wire_friction,
    profile_transcript_wire_friction,
    run_wire_friction_cli,
)
from .washout import (  # noqa: E402
    DecisionWashoutRecord,
    classify_layerwise_margin_curve,
    evaluate_decision_cursor_washout,
)

__all__ = [
    "DecisionCursorSpec",
    "DecisionWashoutRecord",
    "SpanCacheThrashMetrics",
    "SpanCausalOrderMetrics",
    "SpanDeadWeightMetrics",
    "SpanMotorTaxMetrics",
    "SwaEvictionRecord",
    "TranscriptEpisode",
    "TranscriptSpan",
    "WireFrictionWarning",
    "analyze_action_span_motor_tax",
    "analyze_episode_cache_thrash",
    "analyze_span_causal_order",
    "build_wire_friction_argparser",
    "classify_action_token_is_structural",
    "classify_layerwise_margin_curve",
    "compute_dead_weight_flamegraph",
    "compute_intra_span_key_collision_density",
    "compute_span_deltanet_thrash_from_projections",
    "compute_swa_eviction_casualties",
    "evaluate_decision_cursor_washout",
    "load_episodes_from_transcript",
    "profile_episode_wire_friction",
    "profile_transcript_wire_friction",
    "render_wire_friction_flamegraph_card",
    "run_wire_friction_cli",
]
