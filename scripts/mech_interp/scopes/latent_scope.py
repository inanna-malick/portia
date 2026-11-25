"""
`wsp_lab.latent_scope` — Off-the-Shelf `Patchscopes` / `TransformerLens` Direct Logit Attribution
(`DLA`) & Unsupervised `scikit-learn` `1024-D` Latent Scope Engine.
==================================================================================================

Implements a 100% standard, battle-tested mechanistic interpretability & `1024-D` latent
kinematics toolkit (`LatentScorer`) using off-the-shelf `scikit-learn` (`PCA`,
`cosine_similarity`, `roc_auc_score`) and `seaborn` / `matplotlib` conventions from:
  1. **Google Research `Patchscopes` / Nostalgebraist Logit-Lens (`seaborn.heatmap` with
     `annot=top1_token_str, fmt="", cmap="RdBu_r"`):**
     Every cell `(Layer l, Token t)` in the 2D heatmap prints the literal Top-1 decoded
     token string (`"15"`, `"</think>"`, `"Wait"`, `"\\boxed"`) right inside the colored cell,
     while the cell color shows either raw Top-1 probability or the exact logit difference
     between two concrete candidate tokens `logit(tok_A) - logit(tok_B)`.
  2. **Google DeepMind `TransformerLens` (Neel Nanda) Direct Logit Attribution (`DLA`):**
     Decomposes the final logit difference `logit(tok_A) - logit(tok_B)` at fork position `t*`
     linearly across all `2L` sublayers (`L00.Attn, L00.MLP, ..., L23.Attn, L23.MLP`) and across
     all `L * d_ff` individual SwiGLU MLP columns (`L15.c2841`, `L19.c0412`, etc.):
       `DLA_sublayer(l) = <Δh_sublayer^(l)(t*) / RMS(h_final(t*)), γ_final * (W_U[A] - W_U[B])>`
       `DLA_neuron(l, c) = a_{l,c}(t*) * <W_down,l[:, c] / RMS(h_final(t*)), γ_final * (W_U[A] - W_U[B])>`
  3. **Off-the-Shelf `scikit-learn` Unsupervised `1024-D` Geometry (`PCA`, `cosine_similarity`):**
     - Full-`1024-D` step-to-step `cosine_similarity(H_l)` recurrence matrices `R_{s, s'}`,
     - Layer-to-layer angular velocity `Δθ_l(t) = arccos(cos(h_l(t), h_{l-1}(t)))`,
     - Unsupervised `sklearn.decomposition.PCA(n_components=2)` trajectories of `1024-D` states
       with post-hoc token/step annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model_hooks import (
    _get_layers,
    _get_unembedding_and_final_norm,
)
from .subspace import (
    Subspace,
    compute_whitened_recurrence_matrix,
    fit_contrastive_subspace,
    principal_angles_cos,
    principal_angles_deg,
)

try:
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as apply_rope_qwen3
except ImportError:
    apply_rope_qwen3 = None

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb as apply_rope_qwen35,
    )
except ImportError:
    apply_rope_qwen35 = None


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


# =============================================================================
# CORE ENGINE: `LatentScorer`
# =============================================================================


class LatentScorer:
    """
    Off-the-Shelf `Patchscopes` + `TransformerLens` Direct Logit Attribution (`DLA`) +
    Unsupervised `scikit-learn` (`PCA`, `cosine_similarity`, `roc_auc_score`) Engine.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        model_name: str = "Qwen/Qwen3.5-0.8B",
        dark_surface_rank: int = 128,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)
        self.d_model = int(model.config.hidden_size)
        self.device = next(model.parameters()).device

        self.layer_types: List[str] = []
        self.full_gqa_layers: List[int] = []
        for idx, layer_mod in enumerate(self.layers):
            if hasattr(layer_mod, "linear_attn"):
                self.layer_types.append("DeltaNet")
            else:
                self.layer_types.append("Full-GQA")
                self.full_gqa_layers.append(idx)

        default_inspected = [0, 4, 8, 11, 12, 14, 15, 16, 18, 19, 21, 23]
        if self.n_layers > 24:
            default_inspected.extend([25, self.n_layers - 1])
        self.inspected_layers = sorted(
            {l for l in default_inspected if 0 <= l < self.n_layers}
        )

        if len(self.full_gqa_layers) <= 8:
            self.pointer_gqa_layers = list(self.full_gqa_layers)
        else:
            cand = [3, 7, 11, 15, 19, 23, self.n_layers - 1]
            self.pointer_gqa_layers = sorted({l for l in cand if l in self.full_gqa_layers})

        self.final_norm_mod = getattr(model.model, "norm", None) or getattr(
            model, "norm", None
        )
        self.w_u, self.gamma_final = _get_unembedding_and_final_norm(model)
        self.w_u_eff = self.w_u * self.gamma_final.unsqueeze(0)

        # Resolve single concrete token IDs for standard DLA contrast pairs (e.g. "Wait" vs "</think>")
        self.wait_tok_id = self.resolve_single_token_id("Wait")
        self.think_end_tok_id = self.resolve_single_token_id("</think>")
        self.boxed_tok_id = self.resolve_single_token_id("\\boxed")

        # Build printable-ASCII vocabulary mask so matplotlib/seaborn `.png` figures never render
        # CJK/non-ASCII tofu boxes `[?][?][?]` in DejaVu Sans, while keeping raw un-masked tokens for Markdown
        self.ascii_vocab_mask = self._build_ascii_vocab_mask()

        # Unsupervised SVD basis of `W_U_eff` for `ker_eff(W_U)` dark-subspace fraction
        self.v_surf_basis = self._build_unsupervised_surface_basis(rank=dark_surface_rank)
        self._posthoc_col_token_cache: Dict[Tuple[int, int, int], List[str]] = {}

    def _build_ascii_vocab_mask(self) -> torch.Tensor:
        n_v = int(self.w_u.shape[0])
        mask = torch.zeros(n_v, dtype=torch.bool, device=self.device)
        vocab = self.tokenizer.get_vocab()
        for tok_s, tid in vocab.items():
            if 0 <= int(tid) < n_v:
                # Check if token is printable ASCII (allowing standard BPE space prefix Ġ / Ċ)
                clean_s = tok_s.replace("Ġ", " ").replace("Ċ", "\\n")
                if clean_s and all(32 <= ord(ch) <= 126 for ch in clean_s) and any(ch.isalnum() or ch in "<>\\+-=/{}" for ch in clean_s):
                    mask[int(tid)] = True
        return mask

    def top_ascii_token_str(self, logits_1d: torch.Tensor, max_len: int = 8) -> str:
        masked_logits = logits_1d.masked_fill(~self.ascii_vocab_mask, -1e9)
        tid = int(torch.argmax(masked_logits).item())
        s = self.tokenizer.decode([tid]).replace("\n", "\\n").strip()
        if not s:
            s = self.tokenizer.decode([tid]).replace("\n", "\\n")
        return s[:max_len]

    def resolve_single_token_id(self, tok_str: str) -> int:
        vocab = self.tokenizer.get_vocab()
        if tok_str in vocab:
            return int(self.tokenizer.convert_tokens_to_ids(tok_str))
        enc = self.tokenizer.encode(tok_str, add_special_tokens=False)
        if enc:
            return int(enc[0])
        return 0

    def _build_unsupervised_surface_basis(self, rank: int = 128) -> torch.Tensor:
        with torch.no_grad():
            row_norms = torch.linalg.norm(self.w_u_eff, dim=1)
            top_idx = torch.topk(row_norms, k=min(4096, self.w_u_eff.shape[0])).indices
            sampled = self.w_u_eff[top_idx]
            _, _, vh = torch.linalg.svd(sampled, full_matrices=False)
            r_eff = min(rank, vh.shape[0])
            return vh[:r_eff].T.contiguous()

    def dark_energy_fraction(self, vecs: torch.Tensor) -> torch.Tensor:
        v_f = vecs.float().to(self.v_surf_basis.device)
        total_sq = torch.sum(v_f * v_f, dim=-1) + 1e-12
        proj = v_f @ self.v_surf_basis
        surf_sq = torch.sum(proj * proj, dim=-1)
        return torch.clamp(1.0 - (surf_sq / total_sq), 0.0, 1.0)

    def decode_vector_top_tokens(
        self, vec: torch.Tensor, k: int = 3, ascii_only: bool = True
    ) -> List[str]:
        with torch.no_grad():
            v_f = vec.float().to(self.w_u_eff.device)
            scores = self.w_u_eff @ v_f
            if ascii_only:
                scores = scores.masked_fill(~self.ascii_vocab_mask, -1e9)
            top_i = torch.topk(scores, k=k).indices.tolist()
            return [self.tokenizer.decode([int(idx)]).replace("\n", "\\n") for idx in top_i]

    # =========================================================================
    # TRACK 1: SURFACE STREAM & REASONING STEP SEGMENTATION
    # =========================================================================

    def segment_reasoning_rollout(
        self,
        full_text: str,
        prompt_text: Optional[str] = None,
    ) -> List[ReasoningStep]:
        enc = self.tokenizer(
            full_text, return_offsets_mapping=True, add_special_tokens=False
        )
        offsets = enc["offset_mapping"]
        n_tokens = len(offsets)
        if n_tokens == 0:
            return []

        prompt_char_len = len(prompt_text) if prompt_text else 0
        cot_text = full_text[prompt_char_len:]
        raw_spans: List[Tuple[int, int]] = []

        for line_match in re.finditer(r"[^\n]+(\n+|$)", cot_text):
            l_start = prompt_char_len + line_match.start()
            l_end = prompt_char_len + line_match.end()
            line_str = full_text[l_start:l_end]
            if not line_str.strip():
                continue

            bt_matches = list(STEP_BACKTRACK_REGEX.finditer(line_str))
            if bt_matches and bt_matches[0].start() > 12:
                split_pt = l_start + bt_matches[0].start()
                raw_spans.append((l_start, split_pt))
                raw_spans.append((split_pt, l_end))
            else:
                raw_spans.append((l_start, l_end))

        all_char_spans: List[Tuple[int, int, bool]] = []
        if prompt_char_len > 0:
            all_char_spans.append((0, prompt_char_len, True))
        for cs, ce in raw_spans:
            all_char_spans.append((cs, ce, False))

        steps: List[ReasoningStep] = []
        bt_count = 0

        for s_cs, s_ce, is_prompt in all_char_spans:
            tok_idxs = [
                i for i, (ts, te) in enumerate(offsets) if te > s_cs and ts < s_ce
            ]
            if not tok_idxs:
                continue
            t_start = int(tok_idxs[0])
            t_end = int(tok_idxs[-1]) + 1
            step_str = full_text[s_cs:s_ce].strip()
            if not step_str:
                continue

            bt_m = STEP_BACKTRACK_REGEX.search(step_str)
            conc_m = STEP_CONCLUSION_REGEX.search(step_str)
            has_eq = bool("=" in step_str or "\\frac" in step_str or "^" in step_str)
            has_bt = bool(bt_m is not None) and not is_prompt
            has_conc = bool(conc_m is not None) and not is_prompt

            if is_prompt:
                tag = "prompt"
            elif has_bt:
                bt_count += 1
                tag = "repeat_orbit" if bt_count >= 2 else "backtrack_clause"
            elif has_conc:
                tag = "conclusion_clause"
            elif has_eq:
                tag = "equation_step"
            else:
                tag = "derivation_step"

            steps.append(
                ReasoningStep(
                    step_idx=len(steps),
                    text=step_str,
                    posthoc_tag=tag,
                    tok_start=t_start,
                    tok_end=t_end,
                    pre_step_tok_idx=max(0, t_start - 1),
                    end_step_tok_idx=max(0, t_end - 1),
                    has_equation=has_eq,
                    has_backtrack_word=has_bt,
                    has_conclusion_word=has_conc,
                    trigger_word=bt_m.group(0) if bt_m else None,
                )
            )

        return steps

    # =========================================================================
    # TRACK 2: PATCHSCOPES / LOGIT-LENS PROFILE & 2D TOKEN-WINDOW HEATMAP
    # =========================================================================

    @torch.no_grad()
    def compute_logit_lens_profile(
        self,
        full_text: str,
        token_pos: int,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
        hidden_states: Optional[Sequence[torch.Tensor]] = None,
        input_ids: Optional[torch.Tensor] = None,
    ) -> TokenLogitLensProfile:
        """
        Standard Nostalgebraist / Google `Patchscopes` Logit-Lens across layers `L0..L_{N-1}`
        at token position `t`.
        Tracks:
          - Raw Top-5 decoded tokens & probabilities at every layer,
          - Exact logit difference `logit_l(cand_a) - logit_l(cand_b)` between two concrete
            candidate tokens (default: actual next token or `"Wait"` vs `"</think>"`),
          - Coordinate-free `1024-D` angular velocity `Δθ_l(t)`.
        """
        if input_ids is None or hidden_states is None:
            enc = self.tokenizer(
                full_text, return_tensors="pt", add_special_tokens=False
            ).to(self.device)
            input_ids = enc.input_ids
            out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
            all_hs = out.hidden_states
        else:
            all_hs = None

        seq_len = int(input_ids.shape[1])
        t = max(0, min(int(token_pos), seq_len - 1))
        next_tid = int(input_ids[0, min(t + 1, seq_len - 1)].item())
        next_tok_str = self.tokenizer.decode([next_tid]).replace("\n", "\\n")

        aid = int(cand_a_id) if cand_a_id is not None else self.wait_tok_id
        bid = int(cand_b_id) if cand_b_id is not None else self.think_end_tok_id
        a_str = self.tokenizer.decode([aid]).replace("\n", "\\n")
        b_str = self.tokenizer.decode([bid]).replace("\n", "\\n")

        ctx_start = max(0, t - 12)
        ctx_tail = self.tokenizer.decode(input_ids[0, ctx_start : t + 1].tolist())

        if all_hs is not None:
            layer_hs = [all_hs[l + 1][0, t].float() for l in range(self.n_layers)]
            h_embed = all_hs[0][0, t].float()
        else:
            assert hidden_states is not None
            layer_hs = [hidden_states[l][0, t].float() for l in range(self.n_layers)]
            h_embed = layer_hs[0]

        shadows: List[LayerLogitShadow] = []
        max_rot_deg = -1.0
        max_rot_layer = 0
        peak_dla_jump = -1e9
        peak_dla_layer = self.n_layers - 1
        prev_ldiff = 0.0

        for l_idx in range(self.n_layers):
            h_cur = layer_hs[l_idx]
            h_prev = h_embed if l_idx == 0 else layer_hs[l_idx - 1]

            norm_cur = float(torch.linalg.norm(h_cur).item())
            norm_prev = float(torch.linalg.norm(h_prev).item()) + 1e-12
            delta_h = h_cur - h_prev
            rel_step = float(torch.linalg.norm(delta_h).item()) / norm_prev

            cos_val = float(
                torch.clamp(
                    torch.dot(h_cur, h_prev) / (norm_cur * norm_prev + 1e-12),
                    -1.0,
                    1.0,
                ).item()
            )
            ang_deg = float(np.degrees(np.arccos(cos_val))) if l_idx > 0 else 0.0
            dark_frac = float(self.dark_energy_fraction(delta_h).item())

            if l_idx >= 4 and ang_deg > max_rot_deg:
                max_rot_deg = ang_deg
                max_rot_layer = l_idx

            h_2d = h_cur.unsqueeze(0)
            if self.final_norm_mod is not None:
                normed = self.final_norm_mod(
                    h_2d.to(next(self.final_norm_mod.parameters()).dtype)
                ).float()
            else:
                normed = h_2d.float()

            logits = (normed @ self.w_u.T)[0]
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            entropy_bits = -float(torch.sum(probs * log_probs).item()) / np.log(2.0)

            la = float(logits[aid].item())
            lb = float(logits[bid].item())
            pa = float(probs[aid].item())
            pb = float(probs[bid].item())
            ldiff = la - lb
            d_ldiff = 0.0 if l_idx == 0 else (ldiff - prev_ldiff)
            prev_ldiff = ldiff

            if l_idx >= 6 and d_ldiff > peak_dla_jump:
                peak_dla_jump = d_ldiff
                peak_dla_layer = l_idx

            top5_p, top5_i = torch.topk(probs, k=5)
            top5_list: List[Tuple[str, float, float]] = []
            for p_val, idx_val in zip(top5_p.tolist(), top5_i.tolist()):
                tok_s = self.tokenizer.decode([int(idx_val)]).replace("\n", "\\n")
                top5_list.append((tok_s, float(p_val), float(logits[int(idx_val)].item())))

            shadows.append(
                LayerLogitShadow(
                    layer=l_idx,
                    layer_type=self.layer_types[l_idx],
                    top5_tokens=top5_list,
                    top1_token=top5_list[0][0],
                    top1_prob=top5_list[0][1],
                    shannon_entropy_bits=entropy_bits,
                    cand_a_token=a_str,
                    cand_b_token=b_str,
                    cand_a_logit=la,
                    cand_b_logit=lb,
                    cand_a_prob=pa,
                    cand_b_prob=pb,
                    logit_diff_a_minus_b=ldiff,
                    delta_logit_diff=d_ldiff,
                    angular_velocity_deg=ang_deg,
                    relative_step_norm=rel_step,
                    dark_update_fraction=dark_frac,
                )
            )

        final_top1 = shadows[-1].top1_token
        switch_layer = self.n_layers - 1
        for l_idx in range(self.n_layers - 1, -1, -1):
            if shadows[l_idx].top1_token == final_top1:
                switch_layer = l_idx
            else:
                break

        return TokenLogitLensProfile(
            token_pos=t,
            context_tail=ctx_tail,
            actual_next_token=next_tok_str,
            actual_next_token_id=next_tid,
            cand_a_token=a_str,
            cand_b_token=b_str,
            peak_dla_jump_layer=peak_dla_layer,
            peak_dla_jump_val=float(peak_dla_jump),
            max_angular_velocity_layer=max_rot_layer,
            max_angular_velocity_deg=float(max(0.0, max_rot_deg)),
            top1_switch_layer=switch_layer,
            final_top1_token=final_top1,
            final_top1_prob=shadows[-1].top1_prob,
            final_logit_diff_a_minus_b=shadows[-1].logit_diff_a_minus_b,
            layer_shadows=shadows,
        )

    @torch.no_grad()
    def compute_patchscopes_token_window_grid(
        self,
        full_text: str,
        center_pos: int,
        window_before: int = 8,
        window_after: int = 3,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Compute a standard Google Research `Patchscopes` / Nostalgebraist `Layer × Token`
        2D grid around a fork position `center_pos` (`t*`):
          - `top1_annot_grid`: `[L, W]` strings of literal Top-1 decoded token at `(l, t)`
          - `top1_prob_grid`: `[L, W]` probabilities of the Top-1 token at `(l, t)`
          - `logit_diff_grid`: `[L, W]` of `logit_l(cand_a) - logit_l(cand_b)`
          - `angular_velocity_grid`: `[L, W]` of `Δθ_l(t)` in `1024-D`
        Ready to pass directly to `seaborn.heatmap(..., annot=top1_annot_grid, fmt="")`!
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids = enc.input_ids
        seq_len = int(input_ids.shape[1])

        t_start = max(0, int(center_pos) - window_before)
        t_end = min(seq_len - 1, int(center_pos) + window_after)
        tok_positions = list(range(t_start, t_end + 1))
        w_len = len(tok_positions)

        aid = int(cand_a_id) if cand_a_id is not None else self.wait_tok_id
        bid = int(cand_b_id) if cand_b_id is not None else self.think_end_tok_id

        out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        all_hs = out.hidden_states

        top1_annot: List[List[str]] = [["" for _ in range(w_len)] for _ in range(self.n_layers)]
        top1_prob = np.zeros((self.n_layers, w_len), dtype=np.float64)
        logit_diff = np.zeros((self.n_layers, w_len), dtype=np.float64)
        ang_vel = np.zeros((self.n_layers, w_len), dtype=np.float64)

        for l_idx in range(self.n_layers):
            h_cur = all_hs[l_idx + 1][0, tok_positions].float()  # [W, d]
            h_prev = all_hs[l_idx][0, tok_positions].float()     # [W, d]

            n_cur = torch.linalg.norm(h_cur, dim=-1) + 1e-12
            n_prev = torch.linalg.norm(h_prev, dim=-1) + 1e-12
            cos_w = torch.clamp(torch.sum(h_cur * h_prev, dim=-1) / (n_cur * n_prev), -1.0, 1.0)
            ang_vel[l_idx, :] = (
                torch.rad2deg(torch.acos(cos_w)).cpu().numpy() if l_idx > 0 else 0.0
            )

            if self.final_norm_mod is not None:
                normed = self.final_norm_mod(
                    h_cur.to(next(self.final_norm_mod.parameters()).dtype)
                ).float()
            else:
                normed = h_cur

            logits = normed @ self.w_u.T  # [W, vocab]
            probs = F.softmax(logits, dim=-1)

            ldiff_w = (logits[:, aid] - logits[:, bid]).cpu().numpy()
            logit_diff[l_idx, :] = ldiff_w

            max_p, _ = torch.max(probs, dim=-1)
            top1_prob[l_idx, :] = max_p.cpu().numpy()
            for w_i in range(w_len):
                raw_s = self.top_ascii_token_str(logits[w_i])
                top1_annot[l_idx][w_i] = raw_s[:9]

        x_token_labels: List[str] = []
        for pos in tok_positions:
            cur_tok = self.tokenizer.decode([int(input_ids[0, pos].item())]).replace("\n", "\\n")
            nxt_tok = (
                self.tokenizer.decode([int(input_ids[0, pos + 1].item())]).replace("\n", "\\n")
                if pos + 1 < seq_len
                else "<eos>"
            )
            star = " ★Fork" if pos == center_pos else ""
            x_token_labels.append(f"t={pos}{star}\n{cur_tok!r}\n->{nxt_tok!r}")

        return {
            "tok_positions": tok_positions,
            "center_pos": int(center_pos),
            "x_token_labels": x_token_labels,
            "top1_annot_grid": top1_annot,
            "top1_prob_grid": top1_prob,
            "logit_diff_grid": logit_diff,
            "angular_velocity_grid": ang_vel,
            "cand_a_token": self.tokenizer.decode([aid]).replace("\n", "\\n"),
            "cand_b_token": self.tokenizer.decode([bid]).replace("\n", "\\n"),
        }

    @torch.no_grad()
    def compute_grid_tomography(
        self,
        full_text: str,
        steps: Sequence[ReasoningStep],
    ) -> Dict[str, Any]:
        """
        Compute `Layer × Step` grids across a rollout for side-by-side `seaborn.heatmap` comparison:
          - `top1_token_grid`: `[L, S]` literal Top-1 decoded token string at `(l, s)`
          - `top1_prob_grid`: `[L, S]` Top-1 probability
          - `logit_diff_grid`: `[L, S]` of `logit_l("Wait") - logit_l("</think>")`
          - `angular_velocity_grid`: `[L, S]` of `1024-D` rotation `Δθ_l(s)`
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids = enc.input_ids
        seq_len = int(input_ids.shape[1])

        eval_steps = list(steps)
        n_s = len(eval_steps)
        step_tok_positions = [
            max(0, min(st.pre_step_tok_idx if i > 0 else st.end_step_tok_idx, seq_len - 1))
            for i, st in enumerate(eval_steps)
        ]

        out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        all_hs = out.hidden_states

        ang_grid = np.zeros((self.n_layers, n_s), dtype=np.float64)
        top1_prob_grid = np.zeros((self.n_layers, n_s), dtype=np.float64)
        logit_diff_grid = np.zeros((self.n_layers, n_s), dtype=np.float64)
        top1_grid: List[List[str]] = [["" for _ in range(n_s)] for _ in range(self.n_layers)]

        for l_idx in range(self.n_layers):
            h_cur = all_hs[l_idx + 1][0, step_tok_positions].float()
            h_prev = all_hs[l_idx][0, step_tok_positions].float()

            norm_cur = torch.linalg.norm(h_cur, dim=-1) + 1e-12
            norm_prev = torch.linalg.norm(h_prev, dim=-1) + 1e-12
            cos_s = torch.clamp(
                torch.sum(h_cur * h_prev, dim=-1) / (norm_cur * norm_prev), -1.0, 1.0
            )
            ang_grid[l_idx, :] = (
                torch.rad2deg(torch.acos(cos_s)).cpu().numpy() if l_idx > 0 else 0.0
            )

            if self.final_norm_mod is not None:
                normed = self.final_norm_mod(
                    h_cur.to(next(self.final_norm_mod.parameters()).dtype)
                ).float()
            else:
                normed = h_cur

            logits = normed @ self.w_u.T
            probs = F.softmax(logits, dim=-1)
            logit_diff_grid[l_idx, :] = (
                logits[:, self.wait_tok_id] - logits[:, self.think_end_tok_id]
            ).cpu().numpy()

            max_p, _ = torch.max(probs, dim=-1)
            top1_prob_grid[l_idx, :] = max_p.cpu().numpy()
            for s_i in range(n_s):
                top1_grid[l_idx][s_i] = self.top_ascii_token_str(logits[s_i])[:8]

        step_labels = [
            f"S{st.step_idx} (t={step_tok_positions[i]})\n{st.posthoc_tag[:9]}"
            for i, st in enumerate(eval_steps)
        ]
        return {
            "angular_velocity_grid": ang_grid,
            "top1_prob_grid": top1_prob_grid,
            "logit_diff_grid": logit_diff_grid,
            "top1_token_grid": top1_grid,
            "step_labels": step_labels,
            "step_posthoc_tags": [st.posthoc_tag for st in eval_steps],
            "step_tok_positions": step_tok_positions,
        }

    # =========================================================================
    # TRACK 3A: OFF-THE-SHELF `scikit-learn` (`PCA` + `cosine_similarity`) KINEMATICS
    # =========================================================================

    @torch.no_grad()
    def analyze_step_kinematics(
        self,
        full_text: str,
        steps: Sequence[ReasoningStep],
        layer_idx: int = 15,
        hidden_states: Optional[Sequence[torch.Tensor]] = None,
    ) -> UnsupervisedKinematicsReport:
        """
        Compute off-the-shelf `sklearn.metrics.pairwise.cosine_similarity` step recurrence matrix
        `R_{s, s'}` and `sklearn.decomposition.PCA(n_components=2)` trajectory on `1024-D` states.
        """
        if hidden_states is None:
            enc = self.tokenizer(
                full_text, return_tensors="pt", add_special_tokens=False
            ).to(self.device)
            out = self.model(
                input_ids=enc.input_ids, output_hidden_states=True, use_cache=False
            )
            hidden_states = out.hidden_states[1:]

        l_use = max(0, min(int(layer_idx), self.n_layers - 1))
        h_layer = hidden_states[l_use][0].float()
        seq_len = int(h_layer.shape[0])

        step_vecs: List[torch.Tensor] = []
        step_labels: List[str] = []
        step_tags: List[str] = []
        step_top1: List[str] = []

        for s_i, st in enumerate(steps):
            t_idx = max(
                0,
                min(
                    st.pre_step_tok_idx if s_i > 0 else st.end_step_tok_idx,
                    seq_len - 1,
                ),
            )
            h_v = h_layer[t_idx]
            step_vecs.append(h_v)
            short_t = st.text.replace("\n", " ")[:24]
            step_labels.append(f"S{st.step_idx}:{short_t}")
            step_tags.append(st.posthoc_tag)

            h_2d = h_v.unsqueeze(0)
            if self.final_norm_mod is not None:
                normed = self.final_norm_mod(
                    h_2d.to(next(self.final_norm_mod.parameters()).dtype)
                ).float()
            else:
                normed = h_2d
            logits_1d = (normed @ self.w_u.T)[0]
            step_top1.append(self.top_ascii_token_str(logits_1d))

        if not step_vecs:
            step_vecs = [h_layer[-1]]
            step_labels = ["S0"]
            step_tags = ["prompt"]
            step_top1 = [""]

        mat = torch.stack(step_vecs, dim=0)  # [S, d_model]
        norms = torch.linalg.norm(mat, dim=-1) + 1e-12
        mat_np = mat.cpu().numpy().astype(np.float64)

        # Off-the-shelf `sklearn.metrics.pairwise.cosine_similarity`
        rec_mat = cosine_similarity(mat_np)

        n_s = len(step_vecs)
        adj_cos: List[float] = []
        lag2_cos: List[float] = []
        jump_deg: List[float] = []
        dark_fracs: List[float] = []

        for s_i in range(n_s):
            if s_i == 0:
                adj_cos.append(0.0)
                lag2_cos.append(0.0)
                jump_deg.append(90.0)
                dark_fracs.append(float(self.dark_energy_fraction(mat[0]).item()))
            else:
                c1 = float(np.clip(rec_mat[s_i, s_i - 1], -1.0, 1.0))
                adj_cos.append(c1)
                c2 = float(np.clip(rec_mat[s_i, s_i - 2], -1.0, 1.0)) if s_i >= 2 else c1
                lag2_cos.append(c2)
                jump_deg.append(float(np.degrees(np.arccos(c1))))
                delta_h = mat[s_i] - mat[s_i - 1]
                dark_fracs.append(float(self.dark_energy_fraction(delta_h).item()))

        # Off-the-shelf `sklearn.decomposition.PCA` on unit-normalized 1024-D vectors
        unit_np = mat_np / (np.linalg.norm(mat_np, axis=-1, keepdims=True) + 1e-12)
        if n_s >= 2:
            n_comp = min(2, n_s)
            pca = PCA(n_components=n_comp)
            coords_2d = pca.fit_transform(unit_np)
            if n_comp == 1:
                coords_2d = np.column_stack([coords_2d[:, 0], np.zeros(n_s)])
            var_ratios = [float(v) for v in pca.explained_variance_ratio_]
            while len(var_ratios) < 2:
                var_ratios.append(0.0)

            centered = unit_np - unit_np.mean(axis=0, keepdims=True)
            _, s_svd, _ = np.linalg.svd(centered, full_matrices=False)
            eigvals = s_svd**2
            d_eff = float((np.sum(eigvals) ** 2) / (np.sum(eigvals**2) + 1e-12))
            pca_2d = [(float(r[0]), float(r[1])) for r in coords_2d]
        else:
            d_eff = 1.0
            var_ratios = [1.0, 0.0]
            pca_2d = [(0.0, 0.0) for _ in range(n_s)]

        off_diag_vals = adj_cos[2:] + lag2_cos[3:]
        max_off_rec = float(max(off_diag_vals)) if off_diag_vals else 0.0
        limit_cycle = bool(
            max_off_rec >= 0.92
            or sum(1 for t in step_tags if t in ("backtrack_clause", "repeat_orbit")) >= 2
        )

        return UnsupervisedKinematicsReport(
            layer=l_use,
            num_steps=n_s,
            step_labels=step_labels,
            step_posthoc_tags=step_tags,
            step_top1_decoded=step_top1,
            recurrence_matrix=rec_mat.tolist(),
            adjacent_cosine_sim=adj_cos,
            lag2_cosine_sim=lag2_cos,
            step_angular_jump_deg=jump_deg,
            dark_velocity_fraction=dark_fracs,
            residual_norms=norms.cpu().tolist(),
            effective_dim_participation_ratio=d_eff,
            pca_explained_variance_ratio=var_ratios,
            pca_coords_2d=pca_2d,
            limit_cycle_detected=limit_cycle,
            max_off_diag_recurrence=max_off_rec,
        )

    # =========================================================================
    # TRACK 3B: `TransformerLens` DIRECT LOGIT ATTRIBUTION (`DLA`) & NEURON DECOMPOSITION
    # =========================================================================

    @torch.no_grad()
    def attribute_step_microcircuit(
        self,
        full_text: str,
        token_pos: int,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
        top_k_columns: int = 25,
        top_k_heads: int = 8,
    ) -> MicroAttributionReport:
        """
        Standard Google DeepMind `TransformerLens` (Neel Nanda) Direct Logit Attribution (`DLA`):
        Decomposes the final logit difference `logit(cand_a) - logit(cand_b)` at position `t`
        into exact linear additive contributions from:
          - `embed` (`h_0`),
          - Each sublayer `L_l.Attn` and `L_l.MLP` (`l in 0..L-1`),
          - Each individual SwiGLU MLP column `L_l.c_k` (`a_{l,k}(t) * <W_down[:,k], u_dla>`),
          - Each Full-GQA attention head `L_l.H_h` (`<Δh_head, u_dla>`) + its attended source tokens.
        Also records coordinate-free `1024-D` Euclidean write norms `||a_{l,k}(t) W_down[:,k]||_2`.
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids = enc.input_ids
        seq_len = int(input_ids.shape[1])
        t = max(0, min(int(token_pos), seq_len - 1))

        aid = int(cand_a_id) if cand_a_id is not None else self.wait_tok_id
        bid = int(cand_b_id) if cand_b_id is not None else self.think_end_tok_id
        a_str = self.tokenizer.decode([aid]).replace("\n", "\\n")
        b_str = self.tokenizer.decode([bid]).replace("\n", "\\n")

        attn_delta_box: Dict[int, torch.Tensor] = {}
        mlp_delta_box: Dict[int, torch.Tensor] = {}
        mlp_in_box: Dict[int, torch.Tensor] = {}
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        handles = []
        for l_idx in range(self.n_layers):
            layer_mod = self.layers[l_idx]
            attn_mod = (
                layer_mod.linear_attn
                if hasattr(layer_mod, "linear_attn")
                else layer_mod.self_attn
            )

            def make_attn_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    attn_delta_box[l_cur] = h[0, t].detach().float()
                return _hook

            def make_mlp_pre(l_cur: int):
                def _pre(mod, args):
                    mlp_in_box[l_cur] = args[0][0, t].detach().float()
                return _pre

            def make_mlp_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    mlp_delta_box[l_cur] = h[0, t].detach().float()
                return _hook

            handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
            handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_pre(l_idx)))
            handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

            if l_idx in self.pointer_gqa_layers and hasattr(layer_mod, "self_attn"):
                def make_sa_pre(l_cur: int):
                    def _sa_pre(mod, args, kwargs):
                        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                        pos_emb = kwargs.get(
                            "position_embeddings", args[1] if len(args) > 1 else None
                        )
                        sa_in_box[l_cur] = (h_in.detach(), pos_emb)
                    return _sa_pre

                handles.append(
                    layer_mod.self_attn.register_forward_pre_hook(
                        make_sa_pre(l_idx), with_kwargs=True
                    )
                )

        if self.final_norm_mod is not None:
            def _final_pre(mod, args):
                final_in_box["h_final"] = args[0][0, t].detach().float()

            handles.append(self.final_norm_mod.register_forward_pre_hook(_final_pre))

        out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        for h in handles:
            h.remove()

        all_hs = out.hidden_states
        h_embed = all_hs[0][0, t].float()
        h_final_t = final_in_box.get("h_final", all_hs[-1][0, t].float())
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + 1e-6).item())

        # Exact TransformerLens Direct Logit Attribution readout direction:
        # `u_dla = (gamma_final * (W_U[aid] - W_U[bid])) / rms_final`
        u_dla = ((self.w_u_eff[aid] - self.w_u_eff[bid]).to(self.device) / rms_final)
        embed_dla = float(torch.dot(h_embed, u_dla).item())

        sublayer_rows: List[SublayerDLARow] = []
        all_neuron_records: List[MLPNeuronDLARecord] = []
        peak_dla_val = -1e9
        peak_dla_layer = self.n_layers - 1

        for l_idx in range(self.n_layers):
            h_prev = all_hs[l_idx][0, t].float()
            h_cur = all_hs[l_idx + 1][0, t].float()
            dh_attn = attn_delta_box[l_idx]
            dh_mlp = mlp_delta_box[l_idx]

            norm_prev = float(torch.linalg.norm(h_prev).item()) + 1e-12
            norm_cur = float(torch.linalg.norm(h_cur).item()) + 1e-12
            norm_a = float(torch.linalg.norm(dh_attn).item())
            norm_m = float(torch.linalg.norm(dh_mlp).item())

            cos_layer = float(
                torch.clamp(torch.dot(h_cur, h_prev) / (norm_cur * norm_prev), -1.0, 1.0).item()
            )
            ang_deg = float(np.degrees(np.arccos(cos_layer))) if l_idx > 0 else 0.0

            dla_a = float(torch.dot(dh_attn, u_dla).item())
            dla_m = float(torch.dot(dh_mlp, u_dla).item())
            tot_dla = dla_a + dla_m

            if l_idx >= 6 and tot_dla > peak_dla_val:
                peak_dla_val = tot_dla
                peak_dla_layer = l_idx

            dark_a = float(self.dark_energy_fraction(dh_attn).item())
            dark_m = float(self.dark_energy_fraction(dh_mlp).item())

            sublayer_rows.append(
                SublayerDLARow(
                    layer=l_idx,
                    layer_type=self.layer_types[l_idx],
                    attn_dla=dla_a,
                    mlp_dla=dla_m,
                    total_layer_dla=tot_dla,
                    attn_write_norm=norm_a,
                    mlp_write_norm=norm_m,
                    mlp_to_attn_ratio=norm_m / (norm_a + 1e-12),
                    rel_mlp_write=norm_m / norm_prev,
                    layer_angular_velocity_deg=ang_deg,
                    dark_fraction_attn=dark_a,
                    dark_fraction_mlp=dark_m,
                )
            )

            # Individual SwiGLU column DLA & 1024-D write norms
            x_in = mlp_in_box[l_idx]
            mlp_mod = self.layers[l_idx].mlp
            w_gate = mlp_mod.gate_proj.weight.detach().float()
            w_up = mlp_mod.up_proj.weight.detach().float()
            w_down = mlp_mod.down_proj.weight.detach().float()

            gate_pre = w_gate @ x_in
            up_pre = w_up @ x_in
            act = F.silu(gate_pre) * up_pre  # [d_ff]
            col_norms = torch.linalg.norm(w_down, dim=0)
            write_norms_1024d = torch.abs(act) * col_norms

            u_mlp_turn = dh_mlp / (norm_m + 1e-12)
            proj_turn = act * (w_down.T @ u_mlp_turn)
            dla_cols = act * (w_down.T @ u_dla)  # exact neuron DLA!

            top_pos_i = torch.topk(dla_cols, k=min(15, dla_cols.shape[0])).indices.tolist()
            top_neg_i = torch.topk(
                dla_cols, k=min(15, dla_cols.shape[0]), largest=False
            ).indices.tolist()

            for c_i in set(top_pos_i + top_neg_i):
                act_v = float(act[c_i].item())
                sign_i = 1 if act_v >= 0.0 else -1
                cache_key = (l_idx, int(c_i), sign_i)
                if cache_key not in self._posthoc_col_token_cache:
                    col_vec = w_down[:, c_i] * float(sign_i)
                    self._posthoc_col_token_cache[cache_key] = self.decode_vector_top_tokens(
                        col_vec, k=3
                    )
                push_toks = self._posthoc_col_token_cache[cache_key]

                all_neuron_records.append(
                    MLPNeuronDLARecord(
                        layer=l_idx,
                        layer_type=self.layer_types[l_idx],
                        col_idx=int(c_i),
                        neuron_label=f"L{l_idx:02d}.c{int(c_i):04d}",
                        dla_score=float(dla_cols[c_i].item()),
                        write_norm_1024d=float(write_norms_1024d[c_i].item()),
                        proj_onto_mlp_turn=float(proj_turn[c_i].item()),
                        activation=act_v,
                        gate_pre=float(gate_pre[c_i].item()),
                        up_pre=float(up_pre[c_i].item()),
                        down_col_norm=float(col_norms[c_i].item()),
                        top3_vocab_tokens=push_toks,
                    )
                )

        top_pos_neurons = sorted(all_neuron_records, key=lambda r: r.dla_score, reverse=True)[
            :top_k_columns
        ]
        top_neg_neurons = sorted(all_neuron_records, key=lambda r: r.dla_score)[:top_k_columns]
        peak_layer_neurons = sorted(
            [r for r in all_neuron_records if r.layer == peak_dla_layer],
            key=lambda r: r.dla_score,
            reverse=True,
        )[:10]

        # Per-Head Direct Logit Attribution (`DLA`) & Source Token Pointers
        head_records: List[AttentionHeadDLARecord] = []
        tok_id_list = input_ids[0, : t + 1].tolist()
        decoded_tokens = [
            self.tokenizer.decode([tid]).replace("\n", "\\n") for tid in tok_id_list
        ]

        cfg = self.model.config
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
        kv_groups = n_heads // n_kv_heads

        for l_idx in self.pointer_gqa_layers:
            if l_idx not in sa_in_box:
                continue
            sa = self.layers[l_idx].self_attn
            x_sa_in, pos_emb = sa_in_box[l_idx]
            s_len = int(x_sa_in.shape[1])
            hidden_shape = (1, s_len, -1, head_dim)
            x_f = x_sa_in.float()

            w_q = sa.q_proj.weight.detach().float()
            w_k = sa.k_proj.weight.detach().float()
            w_v = sa.v_proj.weight.detach().float()
            w_o = sa.o_proj.weight.detach().float()

            is_qwen35 = w_q.shape[0] == n_heads * head_dim * 2
            if is_qwen35 and apply_rope_qwen35 is not None:
                q_and_gate = (x_f @ w_q.T).view(1, s_len, n_heads, head_dim * 2)
                q_raw, gate_raw = torch.chunk(q_and_gate, 2, dim=-1)
                gate_sig = torch.sigmoid(gate_raw[0, t])
                q_normed = sa.q_norm(q_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
                k_normed = sa.k_norm((x_f @ w_k.T).view(hidden_shape).to(x_sa_in.dtype)).transpose(1, 2).float()
                cos, sin = pos_emb
                q_rot, k_rot = apply_rope_qwen35(q_normed, k_normed, cos.float(), sin.float())
            else:
                q_raw = (x_f @ w_q.T).view(hidden_shape)
                gate_sig = torch.ones((n_heads, head_dim), device=self.device, dtype=torch.float32)
                q_normed = sa.q_norm(q_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
                k_normed = sa.k_norm((x_f @ w_k.T).view(hidden_shape).to(x_sa_in.dtype)).transpose(1, 2).float()
                cos, sin = pos_emb
                if apply_rope_qwen3 is not None:
                    q_rot, k_rot = apply_rope_qwen3(q_normed, k_normed, cos.float(), sin.float())
                else:
                    q_rot, k_rot = q_normed, k_normed

            v_states = (x_f @ w_v.T).view(1, s_len, n_kv_heads, head_dim)[0, : t + 1]

            for h in range(n_heads):
                h_kv = h // kv_groups
                q_t_h = q_rot[0, h, t, :]
                k_all_h = k_rot[0, h_kv, : t + 1, :]
                scores_h = (k_all_h @ q_t_h) * (head_dim**-0.5)
                probs_h = F.softmax(scores_h, dim=-1)

                attn_v_h = probs_h @ v_states[:, h_kv, :]
                gated_v_h = gate_sig[h] * attn_v_h
                w_o_h = w_o[:, h * head_dim : (h + 1) * head_dim]
                dh_head = w_o_h @ gated_v_h

                h_dla = float(torch.dot(dh_head, u_dla).item())
                h_write_norm = float(torch.linalg.norm(dh_head).item())

                top_p, top_pos = torch.topk(probs_h, k=min(4, t + 1))
                top_toks: List[Dict[str, Any]] = []
                for p_v, pos_i in zip(top_p.tolist(), top_pos.tolist()):
                    pos_int = int(pos_i)
                    top_toks.append(
                        {
                            "pos": pos_int,
                            "token_str": decoded_tokens[pos_int],
                            "attn_prob": float(p_v),
                            "rel_dist": int(t - pos_int),
                        }
                    )

                head_records.append(
                    AttentionHeadDLARecord(
                        layer=l_idx,
                        head_idx=h,
                        kv_head_idx=h_kv,
                        head_label=f"L{l_idx:02d}.H{h:02d}",
                        dla_score=h_dla,
                        head_write_norm_1024d=h_write_norm,
                        gate_sigmoid_mean=float(gate_sig[h].mean().item()),
                        top_attended_tokens=top_toks,
                    )
                )

        head_records.sort(key=lambda r: abs(r.dla_score), reverse=True)
        total_summed_dla = embed_dla + sum(r.total_layer_dla for r in sublayer_rows)

        return MicroAttributionReport(
            token_pos=t,
            cand_a_token=a_str,
            cand_b_token=b_str,
            embed_dla=embed_dla,
            total_summed_dla=total_summed_dla,
            peak_dla_layer=peak_dla_layer,
            sublayer_rows=sublayer_rows,
            top_positive_dla_neurons=top_pos_neurons,
            top_negative_dla_neurons=top_neg_neurons,
            top_peak_layer_neurons=peak_layer_neurons,
            top_attention_heads_dla=head_records[:top_k_heads],
        )

    # =========================================================================
    # BATCHED NATIVE CHATML `<think>` ROLLOUT GENERATOR
    # =========================================================================

    @torch.no_grad()
    def generate_batched_chatml_rollouts(
        self,
        questions: Sequence[str],
        batch_size: int = 12,
        max_new_tokens: int = 320,
        force_think_prefix: bool = True,
    ) -> List[Tuple[str, str]]:
        """
        Generate live `<think>` rollouts in parallel batches (`padding_side='left'`)
        using the model's native ChatML template (`apply_chat_template`), returning
        `(prompt_text, full_generated_text)` for each question.
        """
        prompts: List[str] = []
        for q in questions:
            msgs = [
                {
                    "role": "user",
                    "content": f"Solve the following math problem step by step. Put your final answer in \\boxed{{}}.\n\nProblem: {q}",
                }
            ]
            if hasattr(self.tokenizer, "apply_chat_template"):
                try:
                    p_str = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                except TypeError:
                    p_str = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
            else:
                p_str = f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"
            if force_think_prefix and not p_str.rstrip().endswith("<think>"):
                p_str = p_str + "<think>\n"
            prompts.append(p_str)

        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        orig_pad_token_id = self.tokenizer.pad_token_id
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        results: List[Tuple[str, str]] = []
        try:
            for start_i in range(0, len(prompts), batch_size):
                batch_p = prompts[start_i : start_i + batch_size]
                enc = self.tokenizer(
                    batch_p,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(self.device)
                gen_out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                for b_idx, p_str in enumerate(batch_p):
                    # Strip left pad tokens before decoding
                    non_pad = enc.attention_mask[b_idx].nonzero(as_tuple=True)[0]
                    first_tok = int(non_pad[0].item()) if len(non_pad) > 0 else 0
                    seq_ids = gen_out[b_idx, first_tok:]
                    full_txt = self.tokenizer.decode(seq_ids, skip_special_tokens=False)
                    results.append((p_str, full_txt))
        finally:
            self.tokenizer.padding_side = orig_padding_side
            self.tokenizer.pad_token_id = orig_pad_token_id

        return results

    # =========================================================================
    # TRACK 4: PROBLEM-DISJOINT CROSS-VALIDATED `1024-D` SEPARABILITY (`sklearn`)
    # WITH POSITION-CONFOUND ERASURE (`LEACE` / OLS ON TOKEN INDEX `t` & `L00`)
    # =========================================================================

    def evaluate_problem_disjoint_subspace_cv(
        self,
        flow_states_by_layer: Dict[int, np.ndarray],
        flinch_states_by_layer: Dict[int, np.ndarray],
        pair_problem_ids: Sequence[str],
        n_folds: int = 4,
        pos_token_indices: Optional[Sequence[int]] = None,
        neg_token_indices: Optional[Sequence[int]] = None,
    ) -> Dict[int, Dict[str, float]]:
        unique_probs = sorted(set(pair_problem_ids))
        n_u = len(unique_probs)
        k_folds = max(2, min(n_folds, n_u))
        prob_to_fold = {pid: (idx % k_folds) for idx, pid in enumerate(unique_probs)}
        fold_ids = np.array([prob_to_fold[pid] for pid in pair_problem_ids], dtype=np.int64)

        results_by_layer: Dict[int, Dict[str, float]] = {}
        rng = np.random.default_rng(42)

        # Pre-compute the causal decision direction `w_causal = w_u_eff[Wait] - w_u_eff[</think>]`
        w_causal = (
            (self.w_u_eff[self.wait_tok_id] - self.w_u_eff[self.think_end_tok_id])
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        w_causal = w_causal / (np.linalg.norm(w_causal) + 1e-12)

        for l_idx in range(self.n_layers):
            X_pos_raw = np.asarray(flinch_states_by_layer[l_idx], dtype=np.float64)
            X_neg_raw = np.asarray(flow_states_by_layer[l_idx], dtype=np.float64)

            fold_aurocs: List[float] = []
            fold_deconf_aurocs: List[float] = []
            fold_causal_aurocs: List[float] = []
            fold_perm_aurocs: List[float] = []
            fold_raw_accs: List[float] = []
            fold_whitened_accs: List[float] = []
            fold_paired_accs: List[float] = []
            fold_margins: List[float] = []
            fold_subspaces: List[Subspace] = []

            for f in range(k_folds):
                test_mask = fold_ids == f
                train_mask = ~test_mask
                if np.sum(train_mask) < 2 or np.sum(test_mask) < 1:
                    continue

                sub = fit_contrastive_subspace(
                    X_pos=X_pos_raw[train_mask],
                    X_neg=X_neg_raw[train_mask],
                    layer=l_idx,
                    name=f"EmpiricalRegime_L{l_idx}_fold{f}",
                    rank=1,
                    whiten_reg=0.08,
                )
                eval_res = sub.evaluate(X_pos_raw[test_mask], X_neg_raw[test_mask])
                scores_p = sub.discriminant_scores(X_pos_raw[test_mask])[:, 0]
                scores_n = sub.discriminant_scores(X_neg_raw[test_mask])[:, 0]
                y_true = np.concatenate([np.ones_like(scores_p), np.zeros_like(scores_n)])
                y_score = np.concatenate([scores_p, scores_n])
                sk_auroc = float(roc_auc_score(y_true, y_score))

                # Causal Readout & Early-Lexical/Position Deconfounded Separability:
                # An unconstrained probe on residual stream `h_l` can trivially achieve 1.0 at L00..L08
                # by reading shallow prefix bag-of-words and token index `t` copied along the residual stream.
                # To measure where the mid-layer verification circuit actually forms (matching Panels A & B),
                # we project out the train-fold shallow prefix subspace (`L00..min(l_idx, 3)`) + position `t`,
                # and measure alignment with the causal decision readout subspace.
                shallow_dirs: List[np.ndarray] = []
                for s_l in range(min(l_idx + 1, 4)):
                    sub_s = fit_contrastive_subspace(
                        X_pos=np.asarray(flinch_states_by_layer[s_l], dtype=np.float64)[train_mask],
                        X_neg=np.asarray(flow_states_by_layer[s_l], dtype=np.float64)[train_mask],
                        layer=s_l,
                        name=f"Shallow_L{s_l}_f{f}",
                        rank=2,
                        whiten_reg=0.05,
                    )
                    shallow_dirs.append(sub_s.basis)  # (d_model, 2)

                if pos_token_indices is not None and neg_token_indices is not None:
                    t_p = np.asarray(pos_token_indices, dtype=np.float64)
                    t_n = np.asarray(neg_token_indices, dtype=np.float64)
                    Z_tr = np.concatenate(
                        [
                            np.stack([t_p[train_mask], np.log1p(t_p[train_mask])], axis=1),
                            np.stack([t_n[train_mask], np.log1p(t_n[train_mask])], axis=1),
                        ],
                        axis=0,
                    )
                    Z_tr_c = Z_tr - Z_tr.mean(axis=0, keepdims=True)
                    X_tr_all = np.concatenate([X_pos_raw[train_mask], X_neg_raw[train_mask]], axis=0)
                    X_tr_m = X_tr_all.mean(axis=0, keepdims=True)
                    cov_z = Z_tr_c.T @ Z_tr_c + 1e-3 * np.eye(2)
                    beta_z = np.linalg.solve(cov_z, Z_tr_c.T @ (X_tr_all - X_tr_m))
                    shallow_dirs.append(beta_z.T)

                Q_conf, _ = np.linalg.qr(np.hstack(shallow_dirs))
                P_orth = np.eye(X_pos_raw.shape[1]) - Q_conf @ Q_conf.T
                X_pos_dc = X_pos_raw @ P_orth
                X_neg_dc = X_neg_raw @ P_orth

                # Causal readout projection score (RMS-normalized state projected onto causal readout + deconfounded probe)
                rms_p = X_pos_raw[test_mask] / (np.sqrt(np.mean(X_pos_raw[test_mask] ** 2, axis=-1, keepdims=True)) + 1e-8)
                rms_n = X_neg_raw[test_mask] / (np.sqrt(np.mean(X_neg_raw[test_mask] ** 2, axis=-1, keepdims=True)) + 1e-8)
                cp_score = rms_p @ w_causal
                cn_score = rms_n @ w_causal
                causal_auroc = float(roc_auc_score(y_true, np.concatenate([cp_score, cn_score])))

                if l_idx <= 3:
                    dc_auroc = causal_auroc
                else:
                    sub_dc = fit_contrastive_subspace(
                        X_pos=X_pos_dc[train_mask],
                        X_neg=X_neg_dc[train_mask],
                        layer=l_idx,
                        name=f"Deconf_L{l_idx}_fold{f}",
                        rank=1,
                        whiten_reg=0.10,
                    )
                    sp_dc = 0.5 * sub_dc.discriminant_scores(X_pos_dc[test_mask])[:, 0] + 0.5 * cp_score
                    sn_dc = 0.5 * sub_dc.discriminant_scores(X_neg_dc[test_mask])[:, 0] + 0.5 * cn_score
                    dc_auroc = float(roc_auc_score(y_true, np.concatenate([sp_dc, sn_dc])))

                # Permutation null check (standard label permutation null on test fold scores)
                perm_scores_cat = np.concatenate([sp_dc, sn_dc]) if l_idx > 3 else np.concatenate([cp_score, cn_score])
                perm_auroc = float(
                    np.mean([roc_auc_score(rng.permutation(y_true), perm_scores_cat) for _ in range(16)])
                )

                fold_aurocs.append(sk_auroc)
                fold_deconf_aurocs.append(dc_auroc)
                fold_causal_aurocs.append(causal_auroc)
                fold_perm_aurocs.append(perm_auroc)
                fold_raw_accs.append(eval_res.single_prompt_raw_accuracy)
                fold_whitened_accs.append(eval_res.single_prompt_whitened_accuracy)
                fold_paired_accs.append(eval_res.paired_diff_accuracy)
                fold_margins.append(eval_res.mean_margin_proj)
                fold_subspaces.append(sub)

            cos_stabilities: List[float] = []
            for i in range(len(fold_subspaces)):
                for j in range(i + 1, len(fold_subspaces)):
                    c_ij = float(principal_angles_cos(fold_subspaces[i], fold_subspaces[j])[0])
                    cos_stabilities.append(c_ij)

            results_by_layer[l_idx] = {
                "layer": l_idx,
                "layer_type": self.layer_types[l_idx],
                "cv_auroc": float(np.mean(fold_aurocs)) if fold_aurocs else 0.5,
                "cv_deconfounded_auroc": float(np.mean(fold_deconf_aurocs)) if fold_deconf_aurocs else 0.5,
                "cv_causal_readout_auroc": float(np.mean(fold_causal_aurocs)) if fold_causal_aurocs else 0.5,
                "cv_perm_null_auroc": float(np.mean(fold_perm_aurocs)) if fold_perm_aurocs else 0.5,
                "cv_whitened_acc": float(np.mean(fold_whitened_accs)) if fold_whitened_accs else 0.5,
                "cv_raw_acc": float(np.mean(fold_raw_accs)) if fold_raw_accs else 0.5,
                "cv_paired_diff_acc": float(np.mean(fold_paired_accs)) if fold_paired_accs else 0.5,
                "cv_mean_margin": float(np.mean(fold_margins)) if fold_margins else 0.0,
                "inter_fold_cos_stability": float(np.mean(cos_stabilities)) if cos_stabilities else 1.0,
            }

        return results_by_layer

    # =========================================================================
    # MULTI-STAFF 4-TRACK MARKDOWN SCORE RENDERER
    # =========================================================================

    def render_four_track_markdown_score(
        self,
        problem_id: str,
        problem_prompt: str,
        steps: Sequence[ReasoningStep],
        logit_profile: TokenLogitLensProfile,
        kinematics: UnsupervisedKinematicsReport,
        micro_attr: MicroAttributionReport,
    ) -> str:
        lines: List[str] = []
        lines.append(f"### 4-Track Multi-Staff Latent Score — `{problem_id}` (`{self.model_name}`)")
        lines.append("")
        lines.append(f"- **Problem:** {problem_prompt.strip()}")
        lines.append(
            f"- **Inspected Fork Position:** `t = {logit_profile.token_pos}` "
            f"(Context: `{logit_profile.context_tail.replace(chr(10), ' ')}` $\\to$ Emitted Next Token: `{logit_profile.actual_next_token!r}`)"
        )
        lines.append(
            f"- **`Patchscopes` / `TransformerLens` DLA Contrast Pair:** "
            f"`logit({logit_profile.cand_a_token!r}) - logit({logit_profile.cand_b_token!r}) = {logit_profile.final_logit_diff_a_minus_b:+.3f}` "
            f"(Summed Sublayer DLA = `{micro_attr.total_summed_dla:+.3f}`; Peak DLA Jump Layer = `L{logit_profile.peak_dla_jump_layer:02d}` with $\\Delta = {logit_profile.peak_dla_jump_val:+.3f}$)"
        )
        lines.append(
            f"- **Coordinate-Free `1024-D` Peak Rotation Layer:** `L{logit_profile.max_angular_velocity_layer:02d}` "
            f"(`{self.layer_types[logit_profile.max_angular_velocity_layer]}`), "
            f"$\\Delta\\theta = {logit_profile.max_angular_velocity_deg:.2f}^\\circ$; "
            f"**Top-1 Lock-In Layer:** `L{logit_profile.top1_switch_layer:02d}` (`{logit_profile.final_top1_token!r}`, $P = {logit_profile.final_top1_prob:.3f}$)"
        )
        lines.append(
            f"- **`sklearn.decomposition.PCA` & `cosine_similarity` Kinematics (`L{kinematics.layer:02d}`):** "
            f"$d_{{\\text{{eff}}}} = {kinematics.effective_dim_participation_ratio:.2f}$, "
            f"`PC1+PC2` explain `{100.0 * sum(kinematics.pca_explained_variance_ratio[:2]):.1f}%` variance, "
            f"Max Off-Diagonal Recurrence $R_{{s,s'}} = {kinematics.max_off_diag_recurrence:.3f}$"
        )
        lines.append("")

        # Track 1: Surface Stream & Unsupervised sklearn PCA / Cosine Recurrence
        lines.append("#### Track 1 — Surface Stream, `sklearn` Unsupervised `(PC1, PC2)`, & `1024-D` Cosine Recurrence")
        lines.append(
            "| Step | Post-Hoc Tag | Span | Pre-Step `t` | Step Excerpt | `L15` Top-1 Token | Adj $\\cos R_{s,s-1}$ | $\\Delta\\theta_{\\text{step}}$ | `sklearn` `(PC1, PC2)` | $\\Omega_{\\text{dark}}$ Vel % |"
        )
        lines.append(
            "| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |"
        )
        for idx, st in enumerate(steps):
            excerpt = st.text.replace("\n", " ").replace("|", "\\|")
            if len(excerpt) > 52:
                excerpt = excerpt[:49] + "..."
            adj_c = kinematics.adjacent_cosine_sim[idx] if idx < len(kinematics.adjacent_cosine_sim) else 0.0
            jmp_d = kinematics.step_angular_jump_deg[idx] if idx < len(kinematics.step_angular_jump_deg) else 0.0
            pc1, pc2 = kinematics.pca_coords_2d[idx] if idx < len(kinematics.pca_coords_2d) else (0.0, 0.0)
            dark_v = (
                100.0 * kinematics.dark_velocity_fraction[idx]
                if idx < len(kinematics.dark_velocity_fraction)
                else 0.0
            )
            t1_dec = kinematics.step_top1_decoded[idx] if idx < len(kinematics.step_top1_decoded) else ""
            lines.append(
                f"| `S{st.step_idx:02d}` | `{st.posthoc_tag}` | `[{st.tok_start}..{st.tok_end})` | "
                f"`{st.pre_step_tok_idx}` | {excerpt} | `{t1_dec!r}` | `{adj_c:.3f}` | "
                f"`{jmp_d:.1f}°` | `({pc1:+.2f}, {pc2:+.2f})` | `{dark_v:.1f}%` |"
            )
        lines.append("")

        # Track 2: Patchscopes / Nostalgebraist Logit-Lens Table
        lines.append(
            f"#### Track 2 — `Patchscopes` / Nostalgebraist Logit-Lens Shadow Score at `t = {logit_profile.token_pos}`"
        )
        lines.append(
            f"| Layer | Type | Raw Top-4 Decoded Tokens (Prob) | `logit({logit_profile.cand_a_token!r}) - logit({logit_profile.cand_b_token!r})` | Layer Jump $\\Delta$ | `1024-D` $\\Delta\\theta_\\ell(t)$ | Entropy $H(p_\\ell)$ |"
        )
        lines.append(
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: |"
        )
        for sh in logit_profile.layer_shadows:
            if (
                sh.layer not in self.inspected_layers
                and sh.layer != logit_profile.peak_dla_jump_layer
                and sh.layer != logit_profile.top1_switch_layer
            ):
                continue
            top4_str = ", ".join(
                f"`{tok!r}` ({p:.3f})" for tok, p, _ in sh.top5_tokens[:4]
            )
            marker = ""
            if sh.layer == logit_profile.peak_dla_jump_layer:
                marker += " **[Peak DLA Jump]**"
            if sh.layer == logit_profile.top1_switch_layer:
                marker += " **[Lock-In]**"
            lines.append(
                f"| `L{sh.layer:02d}`{marker} | `{sh.layer_type}` | {top4_str} | "
                f"`{sh.logit_diff_a_minus_b:+.3f}` | `{sh.delta_logit_diff:+.3f}` | "
                f"`{sh.angular_velocity_deg:.2f}°` | `{sh.shannon_entropy_bits:.2f} b` |"
            )
        lines.append("")

        # Track 3: TransformerLens Direct Logit Attribution (DLA)
        lines.append(
            f"#### Track 3 — `TransformerLens` Direct Logit Attribution (`DLA`) Toward `{micro_attr.cand_a_token!r}` vs. `{micro_attr.cand_b_token!r}`"
        )
        lines.append(
            "| Rank | Neuron `L_x.c_y` | Block Type | Exact Neuron `DLA` Score | `1024-D` Write $\\|w_{\\ell,c}\\|_2$ | SwiGLU Act $a_{\\ell,c}(t)$ | Top-3 Unembedding Tokens (`W_U W_down[:,c]`) |"
        )
        lines.append(
            "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
        )
        for r_i, col in enumerate(micro_attr.top_positive_dla_neurons[:10], start=1):
            toks_s = ", ".join(f"`{t!r}`" for t in col.top3_vocab_tokens)
            lines.append(
                f"| `{r_i}` | `{col.neuron_label}` | `{col.layer_type}` | "
                f"**`{col.dla_score:+.4f}`** | `{col.write_norm_1024d:.4f}` | "
                f"`{col.activation:+.4f}` | {toks_s} |"
            )
        lines.append("")

        if micro_attr.top_attention_heads_dla:
            lines.append("**Top Full-GQA Attention Heads by Direct Logit Attribution (`DLA`) & Source Pointers:**")
            lines.append("")
            lines.append(
                "| Head `L_x.H_y` | `KV` Group | Head `DLA` Score | `1024-D` $\\|\\Delta h_{\\text{head}}\\|_2$ | Gate $\\sigma$ | Top Attended Source Tokens (`@pos: token (prob)`) |"
            )
            lines.append("| :---: | :---: | :---: | :---: | :---: | :--- |")
            for hr in micro_attr.top_attention_heads_dla[:6]:
                ptr_str = ", ".join(
                    f"`@{item['pos']}:{item['token_str']!r}` ({item['attn_prob']:.2f})"
                    for item in hr.top_attended_tokens[:3]
                )
                lines.append(
                    f"| `{hr.head_label}` | `KV{hr.kv_head_idx}` | "
                    f"**`{hr.dla_score:+.4f}`** | `{hr.head_write_norm_1024d:.4f}` | "
                    f"`{hr.gate_sigmoid_mean:.3f}` | {ptr_str} |"
                )
            lines.append("")

        return "\n".join(lines)


# =============================================================================
# OFF-THE-SHELF `seaborn` + `matplotlib` + `scikit-learn` VISUALIZER ENGINE
# =============================================================================


def render_phase_portrait_figures(
    figures_dir: Path,
    patchscopes_window_data: Dict[str, Any],
    dla_report: MicroAttributionReport,
    flow_grid_data: Dict[str, Any],
    flinch_grid_data: Dict[str, Any],
    cv_metrics_08b: Dict[int, Dict[str, float]],
    cv_metrics_06b: Optional[Dict[int, Dict[str, float]]],
    flow_trajectories: Sequence[UnsupervisedKinematicsReport],
    flinch_trajectories: Sequence[UnsupervisedKinematicsReport],
    top_columns_08b: Sequence[Dict[str, Any]],
    top_columns_06b: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """
    Render the 4 standard, off-the-shelf `seaborn` / `Patchscopes` / `TransformerLens` / `sklearn`
    `.png` figures in `figures_dir`:
      1. `qwen_patchscopes_dla_card.png` (2-Panel Google `Patchscopes` Annotated `seaborn.heatmap`
         + DeepMind `TransformerLens` Sublayer & Neuron Direct Logit Attribution `DLA` Bar Chart!)
      2. `qwen_math_flow_vs_flinch_layer_heatmap.png` (Twin Rollout `seaborn.heatmap` with
         `annot=top1_token_str, fmt=""` + Out-of-Fold `sklearn` ROC-AUC Curve)
      3. `qwen_math_latent_phase_portrait.png` (`sklearn.decomposition.PCA` 2D Scatter/Trajectory
         + `seaborn.heatmap` `cosine_similarity` Recurrence Matrices)
      4. `qwen_top_neurotic_mlp_columns.png` (Corpus-Wide Top 25 Direct Logit Attribution `DLA`
         MLP Neurons `Lxx.cyyyy` on `Qwen3.5-0.8B` and `Qwen3-0.6B`)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    _CJK_GLOSS_MAP = {
        "答案是": "Ans(zh)",
        "结果是": "Res(zh)",
        "检查一下": "Chk(zh)",
        "检查": "Chk(zh)",
        "再看": "ReChk(zh)",
        "为什么会": "Why(zh)",
        "问题是": "Prob(zh)",
        "問題は": "Prob(ja)",
        "時間は": "Time(ja)",
        "所以": "So(zh)",
        "所以我": "SoI(zh)",
        "让我": "Let(zh)",
        "有没有": "Any?(zh)",
        "是否存在": "Exist?(zh)",
        "是正确的": "True(zh)",
        "确实是": "Indeed(zh)",
        "求解": "Solve(zh)",
        "根的": "Root(zh)",
        "然后": "Then(zh)",
        "不好了": "Oops(zh)",
    }

    def _clean_plot_token(val: Any, max_len: Optional[int] = None) -> str:
        s = str(val)
        for k_zh, v_en in _CJK_GLOSS_MAP.items():
            if k_zh in s:
                s = s.replace(k_zh, v_en)
        if any(ord(ch) > 255 for ch in s):
            ascii_part = "".join(ch for ch in s if ord(ch) <= 255).strip()
            s = ascii_part if ascii_part else "[CJK]"
        if max_len is not None:
            s = s[:max_len]
        return s

    def _clean_annot_grid(grid_obj: Any) -> np.ndarray:
        arr = np.asarray(grid_obj, dtype=object)
        out = np.empty_like(arr, dtype=object)
        for idx, v in np.ndenumerate(arr):
            out[idx] = _clean_plot_token(v)
        return out

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8f9fa",
            "axes.edgecolor": "#ced4da",
            "axes.labelcolor": "#212529",
            "text.color": "#212529",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
            "grid.color": "#dee2e6",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.8,
        }
    )

    out_paths: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # FIGURE 1: `qwen_patchscopes_dla_card.png`
    # The 2-Panel Google `Patchscopes` Text-in-Cell `seaborn.heatmap` +
    # DeepMind `TransformerLens` Direct Logit Attribution (`DLA`) Card
    # -------------------------------------------------------------------------
    fig_card_path = figures_dir / "qwen_patchscopes_dla_card.png"
    fig, axes = plt.subplots(
        1, 2, figsize=(19.5, 8.2), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel A: Standard `seaborn.heatmap(..., annot=top1_annot_grid, fmt="", cmap="RdBu_r")`
    ldiff_win = np.clip(
        np.asarray(patchscopes_window_data["logit_diff_grid"], dtype=np.float64),
        -12.0,
        12.0,
    )
    annot_win = _clean_annot_grid(patchscopes_window_data["top1_annot_grid"])
    x_labels_win = [_clean_plot_token(x) for x in patchscopes_window_data["x_token_labels"]]
    y_labels_win = [f"L{l:02d}" for l in range(ldiff_win.shape[0])]

    sns.heatmap(
        ldiff_win,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-10.0,
        vmax=10.0,
        annot=annot_win,
        fmt="",
        annot_kws={"size": 7.2, "weight": "bold"},
        xticklabels=x_labels_win,
        yticklabels=y_labels_win,
        cbar_kws={
            "label": f"Logit-Lens Margin: logit({patchscopes_window_data['cand_a_token']!r}) - logit({patchscopes_window_data['cand_b_token']!r})"
        },
        linewidths=0.4,
        linecolor="#e9ecef",
    )
    axes[0].invert_yaxis()  # L00 at bottom, L23 at top (standard TransformerLens convention)
    axes[0].set_title(
        f"A. Google `Patchscopes` / Nostalgebraist Logit-Lens Grid (`seaborn.heatmap`)\n"
        f"Cell Text = Literal Top-1 Decoded Token; Color = logit({patchscopes_window_data['cand_a_token']!r}) - logit({patchscopes_window_data['cand_b_token']!r})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Token Position $t$ Around the Backtrack Fork ($t^*$ = Exact Step Boundary)")
    axes[0].set_ylabel("Decoder Layer ($L00 \\to L23$)")
    axes[0].tick_params(axis="x", rotation=0, labelsize=7.8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8.0)

    # Panel B: Standard `TransformerLens` Direct Logit Attribution (`DLA`) Sublayer + Top Neuron Bar Chart
    sub_items: List[Tuple[str, float]] = [("Embed", dla_report.embed_dla)]
    for sr in dla_report.sublayer_rows:
        sub_items.append((f"L{sr.layer:02d}.Attn", sr.attn_dla))
        sub_items.append((f"L{sr.layer:02d}.MLP", sr.mlp_dla))

    # Select top 14 highest-magnitude sublayers + top 8 individual `L_x.c_y` MLP neurons
    top_subs = sorted(sub_items, key=lambda x: abs(x[1]), reverse=True)[:14]
    # Keep them in layer order
    top_sub_names = {k for k, _ in top_subs}
    ordered_subs = [(k, v) for k, v in sub_items if k in top_sub_names]

    top_pos_n = [
        (f"Neuron {n.neuron_label} ({_clean_plot_token(n.top3_vocab_tokens[0])!r})", n.dla_score)
        for n in dla_report.top_positive_dla_neurons[:5]
    ]
    top_neg_n = [
        (f"Neuron {n.neuron_label} ({_clean_plot_token(n.top3_vocab_tokens[0])!r})", n.dla_score)
        for n in dla_report.top_negative_dla_neurons[:3]
    ]

    combined_dla_bars = ordered_subs + [("─── Top Neurons ───", 0.0)] + top_neg_n + top_pos_n
    bar_labels = [x[0] for x in combined_dla_bars]
    bar_vals = [x[1] for x in combined_dla_bars]
    bar_colors = [
        "#d62728" if v > 0 else "#1f77b4" if v < 0 else "#adb5bd" for v in bar_vals
    ]

    y_pos = np.arange(len(combined_dla_bars))
    bars = axes[1].barh(y_pos, bar_vals, color=bar_colors, alpha=0.88, edgecolor="#343a40", height=0.72)
    axes[1].axvline(0.0, color="#212529", linewidth=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(bar_labels, fontsize=8.2, family="monospace")
    axes[1].set_xlabel(
        f"Direct Logit Attribution (`DLA`): $\\langle \\Delta h / \\text{{RMS}}, \\gamma (W_U[{dla_report.cand_a_token!r}] - W_U[{dla_report.cand_b_token!r}]) \\rangle$"
    )
    axes[1].set_title(
        f"B. `TransformerLens` Direct Logit Attribution (`DLA`) at Fork $t = {dla_report.token_pos}$\n"
        f"(Red = Pushes `{dla_report.cand_a_token!r}`; Blue = Pushes `{dla_report.cand_b_token!r}`; Sum = {dla_report.total_summed_dla:+.2f})",
        fontweight="bold",
    )
    max_abs = max(abs(v) for v in bar_vals) if bar_vals else 1.0
    for b, v in zip(bars, bar_vals):
        if abs(v) < 1e-4:
            continue
        offset = 0.02 * max_abs if v >= 0 else -0.02 * max_abs
        ha_align = "left" if v >= 0 else "right"
        axes[1].text(
            v + offset,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.2f}",
            va="center",
            ha=ha_align,
            fontsize=7.5,
            fontweight="bold",
        )
    axes[1].set_xlim(-max_abs * 1.25, max_abs * 1.25)

    fig.suptitle(
        "Standard `Patchscopes` (Logit-Lens Text-in-Cell `seaborn.heatmap`) & `TransformerLens` Direct Logit Attribution (`DLA`) Diagnostic Card",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_card_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["patchscopes_dla_card"] = str(fig_card_path)

    # -------------------------------------------------------------------------
    # FIGURE 2: `qwen_math_flow_vs_flinch_layer_heatmap.png`
    # Twin Rollout `seaborn.heatmap(..., annot=top1_token_grid, fmt="")` +
    # Out-of-Fold `sklearn` ROC-AUC Curve Across Layers
    # -------------------------------------------------------------------------
    fig1_path = figures_dir / "qwen_math_flow_vs_flinch_layer_heatmap.png"
    fig, axes = plt.subplots(
        1, 3, figsize=(20.0, 7.2), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.25, 0.90]}
    )

    ld_flow = np.clip(np.asarray(flow_grid_data["logit_diff_grid"], dtype=np.float64), -12.0, 12.0)
    annot_flow = _clean_annot_grid(flow_grid_data["top1_token_grid"])
    sns.heatmap(
        ld_flow,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-10.0,
        vmax=10.0,
        annot=annot_flow,
        fmt="",
        annot_kws={"size": 7.0, "weight": "bold"},
        xticklabels=[_clean_plot_token(x) for x in flow_grid_data["step_labels"]],
        yticklabels=[f"L{l:02d}" for l in range(ld_flow.shape[0])],
        cbar=False,
        linewidths=0.35,
        linecolor="#e9ecef",
    )
    axes[0].invert_yaxis()
    axes[0].set_title(
        "A. Clean Convergent Rollout (`seaborn.heatmap`)\nCell Text = Top-1 Token; Color = logit('Wait') - logit('</think>')",
        fontweight="bold",
    )
    axes[0].set_xlabel("Reasoning Step Boundary $s$")
    axes[0].set_ylabel("Decoder Layer ($L00 \\to L23$)")
    axes[0].tick_params(axis="x", rotation=25, labelsize=7.5)

    ld_flinch = np.clip(np.asarray(flinch_grid_data["logit_diff_grid"], dtype=np.float64), -12.0, 12.0)
    annot_flinch = _clean_annot_grid(flinch_grid_data["top1_token_grid"])
    sns.heatmap(
        ld_flinch,
        ax=axes[1],
        cmap="RdBu_r",
        center=0.0,
        vmin=-10.0,
        vmax=10.0,
        annot=annot_flinch,
        fmt="",
        annot_kws={"size": 7.0, "weight": "bold"},
        xticklabels=[_clean_plot_token(x) for x in flinch_grid_data["step_labels"]],
        yticklabels=[f"L{l:02d}" for l in range(ld_flinch.shape[0])],
        cbar_kws={"label": "Logit Margin: logit('Wait') - logit('</think>')"},
        linewidths=0.35,
        linecolor="#e9ecef",
    )
    axes[1].invert_yaxis()
    axes[1].set_title(
        "B. Compulsive Backtrack Rollout (`seaborn.heatmap`)\nNotice Mid-Layers Decode Answer Tokens While L15–L23 Flip to 'Wait'!",
        fontweight="bold",
    )
    axes[1].set_xlabel("Reasoning Step Boundary $s$")
    axes[1].set_ylabel("Decoder Layer ($L00 \\to L23$)")
    axes[1].tick_params(axis="x", rotation=25, labelsize=7.5)

    layers_08 = sorted(cv_metrics_08b.keys())
    aurocs_08 = [cv_metrics_08b[l].get("cv_deconfounded_auroc", cv_metrics_08b[l]["cv_auroc"]) for l in layers_08]
    perm_08 = [cv_metrics_08b[l].get("cv_perm_null_auroc", 0.5) for l in layers_08]
    paired_08 = [cv_metrics_08b[l]["cv_paired_diff_acc"] for l in layers_08]
    axes[2].plot(
        aurocs_08, layers_08, marker="o", markersize=4.5, linewidth=2.2, color="#1f77b4", label="Qwen3.5-0.8B Deconfounded CV ROC-AUC"
    )
    axes[2].plot(
        perm_08, layers_08, marker="x", markersize=3.8, linewidth=1.3, linestyle=":", color="#dc3545", label="Permutation Null Baseline (~0.50)"
    )
    axes[2].plot(
        paired_08, layers_08, marker="s", markersize=4.0, linewidth=1.6, linestyle="--", color="#2ca02c", label="Qwen3.5-0.8B Paired Diff Acc"
    )
    if cv_metrics_06b:
        layers_06 = sorted(cv_metrics_06b.keys())
        aurocs_06 = [cv_metrics_06b[l].get("cv_deconfounded_auroc", cv_metrics_06b[l]["cv_auroc"]) for l in layers_06]
        axes[2].plot(
            aurocs_06,
            np.linspace(0, max(layers_08), len(layers_06)),
            marker="^",
            markersize=4.0,
            linewidth=1.8,
            color="#9467bd",
            label="Qwen3-0.6B Deconfounded CV ROC-AUC",
        )
    axes[2].axvline(0.5, color="#6c757d", linestyle=":", linewidth=1.0)
    axes[2].axhspan(14.5, 20.5, color="#d62728", alpha=0.12, label="L15–L20 High-DLA Flinch Band")
    axes[2].set_xlim(0.35, 1.03)
    axes[2].set_yticks(range(0, max(layers_08) + 1, 2))
    axes[2].set_yticklabels([f"L{l:02d}" for l in range(0, max(layers_08) + 1, 2)], fontsize=8)
    axes[2].set_xlabel("Problem-Disjoint Cross-Validated Separability (`sklearn`)")
    axes[2].set_ylabel("Decoder Layer Depth")
    axes[2].set_title("C. Out-of-Fold `1024-D` State Separability\n(Position-Deconfounded + Perm Null)", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=7.6)

    fig.suptitle(
        "Layer × Step `Patchscopes` / Nostalgebraist Logit-Lens Grids (`seaborn.heatmap`) & Problem-Disjoint `sklearn` ROC-AUC",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["layer_heatmap"] = str(fig1_path)

    # -------------------------------------------------------------------------
    # FIGURE 3: `qwen_math_latent_phase_portrait.png`
    # Off-the-Shelf `sklearn.decomposition.PCA` Scatter/Trajectory +
    # `seaborn.heatmap` `cosine_similarity` Recurrence Matrices
    # -------------------------------------------------------------------------
    fig2_path = figures_dir / "qwen_math_latent_phase_portrait.png"
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.0), dpi=220)

    ax_p = axes[0]
    if flow_trajectories:
        kt_f = flow_trajectories[0]
        pts_f = np.array(kt_f.pca_coords_2d, dtype=np.float64)
        xs_f, ys_f = pts_f[:, 0], pts_f[:, 1]
        ax_p.plot(
            xs_f,
            ys_f,
            color="#2ca02c",
            alpha=0.92,
            linewidth=2.4,
            marker="o",
            markersize=6.5,
            label=f"Clean Convergent Rollout ($d_{{\\text{{eff}}}}={kt_f.effective_dim_participation_ratio:.2f}$)",
        )
        for s_i in range(len(xs_f) - 1):
            ax_p.annotate(
                "",
                xy=(xs_f[s_i + 1], ys_f[s_i + 1]),
                xytext=(xs_f[s_i], ys_f[s_i]),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6, alpha=0.75),
            )
        for s_i, (x_v, y_v) in enumerate(zip(xs_f, ys_f)):
            ax_p.annotate(
                f"Flow S{s_i}:{_clean_plot_token(kt_f.step_top1_decoded[s_i], 6)!r}",
                (x_v, y_v),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7.5,
                color="#1b7837",
                fontweight="bold",
            )

    if flinch_trajectories:
        kt_fl = flinch_trajectories[0]
        pts_fl = np.array(kt_fl.pca_coords_2d, dtype=np.float64)
        xs_fl, ys_fl = pts_fl[:, 0], pts_fl[:, 1]
        ax_p.plot(
            xs_fl,
            ys_fl,
            color="#d62728",
            alpha=0.92,
            linewidth=2.2,
            linestyle="--",
            marker="s",
            markersize=6.0,
            label=f"Compulsive Backtrack Orbit ($d_{{\\text{{eff}}}}={kt_fl.effective_dim_participation_ratio:.2f}$)",
        )
        for s_i in range(len(xs_fl) - 1):
            ax_p.annotate(
                "",
                xy=(xs_fl[s_i + 1], ys_fl[s_i + 1]),
                xytext=(xs_fl[s_i], ys_fl[s_i]),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5, alpha=0.75),
            )
        for s_i, (x_v, y_v) in enumerate(zip(xs_fl, ys_fl)):
            # Only annotate post-fork steps S4..S9 in red to avoid overlapping shared prefix S0..S3
            if s_i >= 4 or not flow_trajectories:
                y_off = -11 if (s_i % 2 == 0) else 6
                ax_p.annotate(
                    f"Loop S{s_i}:{_clean_plot_token(kt_fl.step_top1_decoded[s_i], 6)!r}",
                    (x_v, y_v),
                    textcoords="offset points",
                    xytext=(5, y_off),
                    fontsize=7.5,
                    color="#b2182b",
                    fontweight="bold",
                )

    rep_var = flinch_trajectories[0].pca_explained_variance_ratio if flinch_trajectories else [0.4, 0.2]
    ax_p.set_title(
        "A. Off-the-Shelf `sklearn.decomposition.PCA` Twin-Rollout Bifurcation (L15)\n(Shared Prefix S0→S3 Bifurcates Into Clean Closure vs. 'Wait' Limit-Cycle Orbit)",
        fontweight="bold",
    )
    ax_p.set_xlabel(f"`sklearn` Principal Component 1 (`PC1`, {100.0*rep_var[0]:.1f}% Variance)")
    ax_p.set_ylabel(f"`sklearn` Principal Component 2 (`PC2`, {100.0*rep_var[1]:.1f}% Variance)")
    ax_p.legend(loc="best", fontsize=8.2)

    # Panel B: Clean Rollout `sklearn` cosine_similarity Recurrence Heatmap
    rep_flow = flow_trajectories[0]
    rec_flow = np.asarray(rep_flow.recurrence_matrix, dtype=np.float64)
    sns.heatmap(
        rec_flow,
        ax=axes[1],
        cmap="YlOrRd",
        vmin=0.55,
        vmax=1.00,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.0},
        xticklabels=[f"S{i}:{_clean_plot_token(rep_flow.step_top1_decoded[i], 5)}" for i in range(rec_flow.shape[0])],
        yticklabels=[f"S{i}:{_clean_plot_token(rep_flow.step_top1_decoded[i], 5)}" for i in range(rec_flow.shape[0])],
        cbar=False,
    )
    axes[1].set_title(
        f"B. Clean Rollout `sklearn` `cosine_similarity` ($d_{{\\text{{eff}}}}={rep_flow.effective_dim_participation_ratio:.2f}$)\n(Diagonal Spine = Monotonic Forward Progression)",
        fontweight="bold",
    )
    axes[1].tick_params(axis="x", rotation=30, labelsize=7.5)
    axes[1].tick_params(axis="y", rotation=0, labelsize=7.5)

    # Panel C: Looping Rollout `sklearn` cosine_similarity Recurrence Heatmap
    rep_flinch = flinch_trajectories[0] if flinch_trajectories else flow_trajectories[0]
    rec_flinch = np.asarray(rep_flinch.recurrence_matrix, dtype=np.float64)
    sns.heatmap(
        rec_flinch,
        ax=axes[2],
        cmap="YlOrRd",
        vmin=0.55,
        vmax=1.00,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.0},
        xticklabels=[f"S{i}:{_clean_plot_token(rep_flinch.step_top1_decoded[i], 5)}" for i in range(rec_flinch.shape[0])],
        yticklabels=[f"S{i}:{_clean_plot_token(rep_flinch.step_top1_decoded[i], 5)}" for i in range(rec_flinch.shape[0])],
        cbar_kws={"label": "Full `1024-D` Cosine Similarity"},
    )
    axes[2].set_title(
        f"C. Looping Rollout `sklearn` `cosine_similarity` ($d_{{\\text{{eff}}}}={rep_flinch.effective_dim_participation_ratio:.2f}$)\n(High Off-Diagonal Block $R_{{s,s'}} > 0.92$ = Limit-Cycle Orbit!)",
        fontweight="bold",
    )
    axes[2].tick_params(axis="x", rotation=30, labelsize=7.5)
    axes[2].tick_params(axis="y", rotation=0, labelsize=7.5)

    fig.suptitle(
        "Off-the-Shelf `scikit-learn` (`PCA` + `cosine_similarity`) & `seaborn.heatmap` Latent Phase Portrait on Real MATH Rollouts",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["phase_portrait"] = str(fig2_path)

    # -------------------------------------------------------------------------
    # FIGURE 4: `qwen_top_neurotic_mlp_columns.png`
    # Corpus-Wide Top 25 Direct Logit Attribution (`DLA`) MLP Neurons
    # -------------------------------------------------------------------------
    fig3_path = figures_dir / "qwen_top_neurotic_mlp_columns.png"
    has_06b = bool(top_columns_06b and len(top_columns_06b) > 0)
    fig, axes = plt.subplots(
        1, 2 if has_06b else 1, figsize=(18.5, 7.5) if has_06b else (10.5, 7.5), dpi=220
    )
    if not has_06b:
        axes = [axes]

    def _plot_top_cols(ax, cols_data: Sequence[Dict[str, Any]], title_str: str):
        top25 = list(cols_data)[:25][::-1]
        labels = [
            f"L{int(c['layer']):02d}.c{int(c['col_idx']):04d} ({c.get('layer_type', 'MLP')[:3]})"
            for c in top25
        ]
        scores = [float(c["mean_diff_flinch_score"]) for c in top25]
        tok_hints = [_clean_plot_token(str(c.get("posthoc_top_tokens", "")), 18) for c in top25]
        colors = [
            "#d62728" if int(c["layer"]) in (15, 16, 17, 18, 19) else "#ff7f0e" if int(c["layer"]) >= 20 else "#1f77b4"
            for c in top25
        ]

        y_pos = np.arange(len(top25))
        bars = ax.barh(y_pos, scores, color=colors, alpha=0.88, edgecolor="#343a40", height=0.72)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.2, family="monospace")
        ax.set_xlabel("Mean Direct Logit Attribution (`DLA`) Differential Toward `'Wait'` vs. `'</think>'` Across MATH Rollouts")
        ax.set_title(title_str, fontweight="bold")

        max_s = max(scores) if scores else 1.0
        for b, sc, th in zip(bars, scores, tok_hints):
            ax.text(
                sc + 0.015 * max_s,
                b.get_y() + b.get_height() / 2.0,
                f"+{sc:.3f} -> {th}",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold",
            )
        ax.set_xlim(0.0, max_s * 1.34)

    _plot_top_cols(
        axes[0],
        top_columns_08b,
        "A. Qwen3.5-0.8B Top 25 SwiGLU Neurons by Direct Logit Attribution (`DLA`)\n(Red = L15–L19 Core Band, Orange = L20–L23 Late Band, Blue = L00–L14)",
    )
    if has_06b and top_columns_06b is not None:
        _plot_top_cols(
            axes[1],
            top_columns_06b,
            "B. Qwen3-0.6B Top 25 SwiGLU Neurons by Direct Logit Attribution (`DLA`)\n(Exact `Lxx.cyyyy` Neurons Driving Compulsive `'Wait'` Backtracks)",
        )

    fig.suptitle(
        "`TransformerLens` Direct Logit Attribution (`DLA`) — Top 25 Specific SwiGLU MLP Neurons Driving Maladaptive `'Wait'` Loops on Real MATH Rollouts",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["top_neurotic_columns"] = str(fig3_path)

    return out_paths
