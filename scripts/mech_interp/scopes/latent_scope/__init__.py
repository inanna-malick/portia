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

from ...model_hooks import (
    _get_layers,
    _get_norm_eps,
    _get_unembedding_and_final_norm,
    _resolve_language_config,
    _unwrap_language_model,
    reconstruct_gqa_layer_head_writes,
)
from ..subspace import (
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

from .attribution import _StepAttribution
from .evaluation import _RolloutEvaluation
from .portraits import render_phase_portrait_figures
from .records import (
    AttentionHeadDLARecord,
    LayerLogitShadow,
    MLPNeuronDLARecord,
    MicroAttributionReport,
    ReasoningStep,
    STEP_BACKTRACK_REGEX,
    STEP_CONCLUSION_REGEX,
    SublayerDLARow,
    TokenLogitLensProfile,
    UnsupervisedKinematicsReport,
)


class LatentScorer(_StepAttribution, _RolloutEvaluation):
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
        cfg_lang = _resolve_language_config(model)
        self.d_model = int(cfg_lang.hidden_size)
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
            cand = [0, 3, 7, 11, 15, 19, 23, self.n_layers - 1]
            self.pointer_gqa_layers = sorted({l for l in cand if l in self.full_gqa_layers})

        lm_inner = _unwrap_language_model(model)
        self.final_norm_mod = getattr(lm_inner, "norm", None) or getattr(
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
