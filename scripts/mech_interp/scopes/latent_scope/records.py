"""Reasoning-step segmentation patterns and four-track report types."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import re


STEP_BACKTRACK_REGEX = re.compile(
    r"\b(Wait\b|Hold on\b|Let me re-read\b|Let me check\b|Let me double-check\b|"
    r"Let me double check\b|Let's double check\b|Let's check\b|Actually\b|"
    r"Hmm\b|But wait\b|Maybe I\b|Let me verify\b|Let me recalculate\b)",
    re.IGNORECASE,
)

STEP_CONCLUSION_REGEX = re.compile(
    r"(\\boxed\{|</think>|\bTherefore\b|\bThus\b|\bHence\b|\bfinal answer is\b|\banswer is\b)",
    re.IGNORECASE,
)


# =============================================================================
# DATA STRUCTURES FOR THE 4 TRACKS
# =============================================================================


@dataclass
class ReasoningStep:
    """Segmented reasoning clause/step within a generated MATH rollout (Track 1)."""

    step_idx: int
    text: str
    posthoc_tag: str  # 'prompt' | 'derivation_step' | 'equation_step' | 'backtrack_clause' | 'repeat_orbit' | 'conclusion_clause'
    tok_start: int
    tok_end: int
    pre_step_tok_idx: int  # token position t = max(0, tok_start - 1) that predicts `tok_start`
    end_step_tok_idx: int  # token position at the end of this step (`tok_end - 1`)
    has_equation: bool
    has_backtrack_word: bool
    has_conclusion_word: bool
    trigger_word: Optional[str] = None


@dataclass
class LayerLogitShadow:
    """
    Standard Nostalgebraist / `Patchscopes` Logit-Lens row at Layer `l` for position `t` (Track 2):
      - Raw Top-5 decoded tokens & probabilities,
      - Shannon entropy `H(p_l(t))`,
      - Direct Logit-Lens difference `logit_l(tok_A) - logit_l(tok_B)` between two concrete
        candidate tokens (`tok_A` = e.g. `"Wait"`, `tok_B` = e.g. `"</think>"`),
      - Coordinate-free `1024-D` angular velocity `Δθ_l(t)`.
    """

    layer: int
    layer_type: str
    top5_tokens: List[Tuple[str, float, float]]  # (token_str, prob, logit)
    top1_token: str
    top1_prob: float
    shannon_entropy_bits: float
    cand_a_token: str
    cand_b_token: str
    cand_a_logit: float
    cand_b_logit: float
    cand_a_prob: float
    cand_b_prob: float
    logit_diff_a_minus_b: float  # logit_l(tok_A) - logit_l(tok_B)
    delta_logit_diff: float  # jump from l-1 to l
    angular_velocity_deg: float  # arccos(cos(h_l(t), h_{l-1}(t))) in 1024-D
    relative_step_norm: float  # ||h_l(t) - h_{l-1}(t)||_2 / ||h_{l-1}(t)||_2
    dark_update_fraction: float


@dataclass
class TokenLogitLensProfile:
    """Full layer-by-layer `Patchscopes` / Logit-Lens profile at position `t` (Track 2)."""

    token_pos: int
    context_tail: str
    actual_next_token: str
    actual_next_token_id: int
    cand_a_token: str
    cand_b_token: str
    peak_dla_jump_layer: int  # layer l >= 6 with largest jump in logit(tok_A) - logit(tok_B)
    peak_dla_jump_val: float
    max_angular_velocity_layer: int
    max_angular_velocity_deg: float
    top1_switch_layer: int
    final_top1_token: str
    final_top1_prob: float
    final_logit_diff_a_minus_b: float
    layer_shadows: List[LayerLogitShadow]


@dataclass
class MLPNeuronDLARecord:
    """
    Standard `TransformerLens` Direct Logit Attribution (`DLA`) for an individual SwiGLU
    MLP neuron column `(layer, col_idx)` at position `t` (Track 3):
      `dla_score = a_{l,c}(t) * <W_down,l[:, c] / RMS(h_final(t)), γ_final * (W_U[tok_A] - W_U[tok_B])>`
    plus coordinate-free `1024-D` write norm `||a_{l,c}(t) W_down,l[:, c]||_2`.
    """

    layer: int
    layer_type: str
    col_idx: int
    neuron_label: str  # e.g. 'L15.c2841'
    dla_score: float  # exact direct logit attribution toward tok_A - tok_B
    write_norm_1024d: float  # ||a_{l,c}(t) W_down[:, c]||_2
    proj_onto_mlp_turn: float  # <a_{l,c}(t) W_down[:, c], Δh_mlp,l(t) / ||Δh_mlp,l(t)||>
    activation: float  # a_{l,c}(t) = SiLU(g^T x) * (u^T x)
    gate_pre: float
    up_pre: float
    down_col_norm: float
    top3_vocab_tokens: List[str]  # top 3 tokens in W_U @ (gamma * W_down[:, c] * sign(a))


@dataclass
class AttentionHeadDLARecord:
    """Standard `TransformerLens` per-head Direct Logit Attribution (`DLA`) & source pointers (Track 3)."""

    layer: int
    head_idx: int
    kv_head_idx: int
    head_label: str  # e.g. 'L15.H04'
    dla_score: float  # <Δh_head / RMS(h_final), γ_final * (W_U[tok_A] - W_U[tok_B])>
    head_write_norm_1024d: float
    gate_sigmoid_mean: float
    top_attended_tokens: List[Dict[str, Any]]  # [{pos, token_str, attn_prob, rel_dist}]


@dataclass
class SublayerDLARow:
    """Standard `TransformerLens` per-sublayer (`L_x.Attn` and `L_x.MLP`) DLA & 1024-D norms (Track 3)."""

    layer: int
    layer_type: str
    attn_dla: float  # Direct Logit Attribution of L_x.Attn toward (tok_A - tok_B)
    mlp_dla: float   # Direct Logit Attribution of L_x.MLP toward (tok_A - tok_B)
    total_layer_dla: float
    attn_write_norm: float
    mlp_write_norm: float
    mlp_to_attn_ratio: float
    rel_mlp_write: float
    layer_angular_velocity_deg: float
    dark_fraction_attn: float
    dark_fraction_mlp: float


@dataclass
class MicroAttributionReport:
    """Complete Track 3 `TransformerLens` Direct Logit Attribution (`DLA`) + `1024-D` report at `t`."""

    token_pos: int
    cand_a_token: str
    cand_b_token: str
    embed_dla: float
    total_summed_dla: float
    peak_dla_layer: int
    sublayer_rows: List[SublayerDLARow]
    top_positive_dla_neurons: List[MLPNeuronDLARecord]  # top neurons pushing tok_A (e.g. "Wait")
    top_negative_dla_neurons: List[MLPNeuronDLARecord]  # top neurons pushing tok_B (e.g. "</think>")
    top_peak_layer_neurons: List[MLPNeuronDLARecord]
    top_attention_heads_dla: List[AttentionHeadDLARecord]


@dataclass
class UnsupervisedKinematicsReport:
    """
    Track 3 off-the-shelf `scikit-learn` (`PCA` + `cosine_similarity`) `1024-D` step kinematics
    across steps `s = 1..S`.
    """

    layer: int
    num_steps: int
    step_labels: List[str]
    step_posthoc_tags: List[str]
    step_top1_decoded: List[str]
    recurrence_matrix: List[List[float]]  # sklearn cosine_similarity(H_l)
    adjacent_cosine_sim: List[float]
    lag2_cosine_sim: List[float]
    step_angular_jump_deg: List[float]
    dark_velocity_fraction: List[float]
    residual_norms: List[float]
    effective_dim_participation_ratio: float
    pca_explained_variance_ratio: List[float]
    pca_coords_2d: List[Tuple[float, float]]  # sklearn PCA(n_components=2)
    limit_cycle_detected: bool
    max_off_diag_recurrence: float
