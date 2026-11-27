"""
`wsp_lab.deltanet_state_scope` — Gated-DeltaNet Recurrent Fast-Weight State (`S_l(t)`)
Cartography, Adjoint Source-Token Attribution, & 3:1 `DeltaNet <-> Full-GQA` Seam Analyzer.
===========================================================================================

Implements the mechanistic cartography suite for `Qwen3.5`'s 3:1 hybrid
architecture (`18` `Gated-DeltaNet` linear-attention layers + `6` `Full-GQA` softmax pointer
layers `L03, L07, L11, L15, L19, L23`):

1. **Exact Step-by-Step `Gated-DeltaNet` Recurrent State Unrolling (`S_{l,h}(t) in R^{128x128}`):**
   Reconstructs the exact fp32 recurrent fast-weight update across all 18 `Gated-DeltaNet`
   layers (`288` heads total, `d_k = 128, d_v = 128`):
     `S_{l,h}(t) = alpha_{l,h}(t) * (I - beta_{l,h}(t) k_t k_t^T) S_{l,h}(t-1) + beta_{l,h}(t) k_t v_t^T`
   where:
     - `alpha_{l,h}(t) = exp(g_{l,h}(t)) in (0, 1]` is the retention/decay gate,
     - `beta_{l,h}(t) = sigmoid(b_{l,h}(t)) in (0, 1)` is the Householder write/erasure gate,
     - `o_{l,h}(t) = S_{l,h}(t)^T q_{l,h}(t)` is the linear-attention readout prior to
       `Qwen3_5RMSNormGated(o_{l,h}(t), z_{l,h}(t))` and `out_proj`.

2. **Exact 3-Part Recurrent Decomposition (`Prior Carryover` + `Householder Key-Erasure` + `Fresh Write`):**
   Because `Qwen3_5RMSNormGated(o, z)` scales `o` by `rms(o)^{-1} * weight * SiLU(z)`, at any
   decision token `t*` a DeltaNet head's residual write `dh_{l,h}(t*)` and Direct Logit
   Attribution `DLA(l, h, t*)` decompose with exact additive conservation (`err < 1e-5`):
     `DLA_head(l, h, t*) = DLA_prior_carry(l, h) + DLA_key_erase(l, h) + DLA_fresh_write(l, h)`
   separating persistent un-flushed recurrent state `S_{l,h}(t*-1)` from the immediate step-`t*`
   token write.

3. **Exact Backward Adjoint Token/Clause-of-Origin Attribution (`tau -> t*`) for `Gated-DeltaNet`:**
   Propagates the readout query `q_{t*}` backward through the exact transpose transition operator
     `q_tilde_{tau-1} = alpha_tau * (q_tilde_tau - beta_tau * (q_tilde_tau^T k_tau) k_tau)`
   yielding an exact source-token decomposition over `tau in {0, ..., t*}`:
     `sum_{tau=0}^{t*} DLA_deltanet_src(l, h, tau -> t*) == DLA_head(l, h, t*)`
   to machine precision (`< 1e-5`)!

4. **Recurrent State Spectral Norm, Effective Rank (`SVD(S_l(t))`), & 3:1 Seam Cohomology:**
   Tracks `||S_{l,h}(t)||_F`, spectral norm `sigma_1(S_{l,h}(t))`, participation-ratio effective
   rank `r_eff(S_{l,h}(t)) = (sum sigma_i^2)^2 / (sum sigma_i^4)`, and measures the exact 3:1
   handoff across `L10->L11`, `L14->L15`, `L18->L19`, and `L19->L20..L22->L23`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .head_and_patchscope import (
    HeadAndPatchscopeAnalyzer,
    _clean_plot_token,
    _resolve_language_config,
    resolve_penultimate_and_final_gqa_layers,
)
from ..model_hooks import (
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
    reconstruct_gqa_layer_head_writes,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class DeltaNetHeadDecompositionRecord:
    """
    Exact 3-part recurrent state decomposition & spectral telemetry for a single
    Gated-DeltaNet head `L_{layer}.DH{head_idx}` at decision step `t*`.
    """

    layer: int
    head_idx: int
    head_label: str
    total_dla: float
    prior_carry_dla: float      # from alpha_{t*} * S(t*-1)^T q_{t*}
    key_erase_dla: float        # from -alpha_{t*} * beta_{t*} * (k_{t*}^T q_{t*}) * (S(t*-1)^T k_{t*})
    net_carryover_dla: float    # prior_carry_dla + key_erase_dla (net from S(t*-1))
    fresh_write_dla: float      # from beta_{t*} * (k_{t*}^T q_{t*}) * v_{t*}
    conservation_err: float     # |total_dla - (net_carryover_dla + fresh_write_dla)|
    adjoint_src_conservation_err: float  # |total_dla - sum_{tau=0}^{t*} dla_src[tau]|
    receptor_c0998_total: float
    receptor_c0998_carryover: float
    receptor_c0998_fresh: float
    alpha_t: float              # retention gate exp(g_{t*}) in (0, 1]
    beta_t: float               # write gate sigmoid(b_{t*}) in (0, 1)
    half_life_tokens: float     # ln(2) / (-g_{t*} + 1e-6)
    mean_alpha_seq: float       # mean retention across full trajectory 0..t*
    mean_beta_seq: float        # mean write gate across full trajectory 0..t*
    alpha_newline_ratio: float  # alpha at newline/step-boundary tokens vs mid-step tokens
    state_frob_norm: float      # ||S_{l,h}(t*)||_F
    state_spectral_norm: float  # sigma_1(S_{l,h}(t*))
    state_eff_rank: float       # (sum sigma_i^2)^2 / (sum sigma_i^4)
    qk_align_t: float           # k_{t*}^T q_{t*} (controls fresh write & erasure readout)
    clause_dla_breakdown: Dict[str, float]  # prompt / derivation / conclusion / wait_clause / newline_t*


def _l2norm_fp32(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _classify_token_clause_bucket(
    pos: int,
    t_star: int,
    tok_str: str,
    prompt_end_pos: int,
    first_wait_pos: Optional[int],
    conclusion_start_pos: int,
) -> str:
    """
    Partition sequence positions `0 .. t*` into 5 interpretable reasoning regions:
      - `newline_t*`: the current step-boundary token `pos == t*`
      - `wait_doubt_clause`: tokens inside any `'Wait, let me...'` / repair / doubt clause
      - `conclusion_clause`: tokens inside the final solved conclusion sentence before `Wait`
      - `algebra_derivation`: intermediate equation derivation steps
      - `problem_prompt`: the initial `Problem: ... <think>` header
    """
    if pos == t_star:
        return "newline_t*"
    if pos < prompt_end_pos:
        return "problem_prompt"
    if first_wait_pos is not None and pos >= first_wait_pos:
        return "wait_doubt_clause"
    if pos >= conclusion_start_pos:
        return "conclusion_clause"
    return "algebra_derivation"


SQL_AGENT_SPAN_KEYS: Tuple[str, ...] = (
    "user_prompt",
    "ancestor_turns",
    "prev_sql_or_action",
    "latest_tool_response",
    "turn_open_prefix",
)


def _partition_sql_agent_wire_spans(
    full_text: str,
    tokenizer: Any,
    seq_len: int,
) -> Dict[str, Tuple[int, int]]:
    """
    Partition `0 .. seq_len` into 5 disjoint, exhaustive SQL-agent wire regions:
      `user_prompt`, `ancestor_turns`, `prev_sql_or_action`,
      `latest_tool_response`, and `turn_open_prefix`.
    """
    def _tok_offset(char_pos: int) -> int:
        if char_pos <= 0:
            return 0
        if char_pos >= len(full_text):
            return seq_len
        n = len(tokenizer(full_text[:char_pos], add_special_tokens=False).input_ids)
        return max(0, min(n, seq_len))

    cur_asst_char = full_text.rfind("<|im_start|>assistant")
    cur_turn_lo = _tok_offset(cur_asst_char) if cur_asst_char >= 0 else seq_len

    obs_char = full_text.rfind("<tool_response>", 0, max(0, cur_asst_char) if cur_asst_char >= 0 else len(full_text))
    if obs_char < 0:
        obs_char = full_text.rfind("<|im_start|>user\n<tool_response>", 0, max(0, cur_asst_char) if cur_asst_char >= 0 else len(full_text))
    latest_obs_lo = _tok_offset(obs_char) if obs_char >= 0 else cur_turn_lo

    prev_asst_char = full_text.rfind("<|im_start|>assistant", 0, max(0, obs_char) if obs_char >= 0 else max(0, cur_asst_char))
    prev_turn_lo = _tok_offset(prev_asst_char) if prev_asst_char >= 0 else latest_obs_lo

    first_user_end = full_text.find("<|im_end|>")
    if first_user_end >= 0:
        user_end_char = min(len(full_text), first_user_end + len("<|im_end|>\n"))
        user_end = min(_tok_offset(user_end_char), prev_turn_lo)
    else:
        user_end = min(max(1, seq_len // 5), prev_turn_lo)

    return {
        "user_prompt": (0, user_end),
        "ancestor_turns": (user_end, prev_turn_lo),
        "prev_sql_or_action": (prev_turn_lo, latest_obs_lo),
        "latest_tool_response": (latest_obs_lo, cur_turn_lo),
        "turn_open_prefix": (cur_turn_lo, seq_len),
    }


# =============================================================================
# CORE ENGINE: `DeltaNetStateScope`
# =============================================================================


class DeltaNetStateScope:
    """
    Exact Mechanistic State Unroller, Adjoint Source-Token Attribution Engine, and
    3:1 `DeltaNet <-> Full-GQA` Seam Analyzer for `Qwen/Qwen3.5-0.8B`.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        model_name: str = "Qwen/Qwen3.5-0.8B",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)
        lm = _unwrap_language_model(model)
        lm_cfg = _resolve_language_config(model)
        self.d_model = int(lm_cfg.hidden_size)
        self.device = next(model.parameters()).device

        self.deltanet_layers: List[int] = []
        self.full_gqa_layers: List[int] = []
        self.layer_types: List[str] = []
        for idx, layer_mod in enumerate(self.layers):
            if hasattr(layer_mod, "linear_attn"):
                self.deltanet_layers.append(idx)
                self.layer_types.append("DeltaNet")
            else:
                self.full_gqa_layers.append(idx)
                self.layer_types.append("Full-GQA")

        self.final_norm_mod = (
            getattr(lm, "norm", None)
            or getattr(getattr(model, "model", None), "norm", None)
            or getattr(model, "norm", None)
        )
        self.w_u, self.gamma_final = _get_unembedding_and_final_norm(model)
        self.w_u_eff = (self.w_u * self.gamma_final.unsqueeze(0)).to(self.device)

        self.head_analyzer = HeadAndPatchscopeAnalyzer(
            model=model, tokenizer=tokenizer, model_name=model_name
        )
        self.wait_tok_id = self.head_analyzer.wait_tok_id
        self.think_end_tok_id = self.head_analyzer.think_end_tok_id
        self.boxed_tok_id = self.head_analyzer.boxed_tok_id
        nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
        self.newline_tok_id = int(nl_ids[-1]) if nl_ids else min(198, int(self.w_u_eff.shape[0]) - 1)

        self.k_vis_svd = min(256, max(1, self.d_model // 4))
        self._svd_initialized = False
        self.wu_sigma: Optional[torch.Tensor] = None
        self.wu_right_vecs: Optional[torch.Tensor] = None
        self.v_vis_svd: Optional[torch.Tensor] = None
        self.v_dark_svd: Optional[torch.Tensor] = None
        self.v_lex_basis: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _ensure_svd_basis(self) -> None:
        """Lazily compute SVD(W_U_eff) dark subspace for KV Coat-Hook tomography."""
        if self._svd_initialized:
            return
        wu_f = self.w_u_eff.float()
        vocab_sz = int(wu_f.shape[0])
        gram_wu = wu_f.T @ wu_f
        evals_wu, evecs_wu = torch.linalg.eigh(gram_wu)
        idx_desc = torch.argsort(evals_wu, descending=True)
        self.wu_sigma = torch.sqrt(torch.clamp(evals_wu[idx_desc], min=0.0))
        self.wu_right_vecs = evecs_wu[:, idx_desc]
        self.v_vis_svd = self.wu_right_vecs[:, : self.k_vis_svd].contiguous()
        self.v_dark_svd = self.wu_right_vecs[:, self.k_vis_svd :].contiguous()

        safe_ids = [
            min(max(0, int(tid)), vocab_sz - 1)
            for tid in (
                self.wait_tok_id,
                self.think_end_tok_id,
                self.newline_tok_id,
                self.boxed_tok_id,
            )
        ]
        lex_vecs = torch.stack([wu_f[tid] for tid in safe_ids], dim=1)
        q_lex, _ = torch.linalg.qr(lex_vecs)
        self.v_lex_basis = q_lex.contiguous()
        self._svd_initialized = True

    @torch.no_grad()
    def unroll_deltanet_layer_exact(
        self,
        layer_idx: int,
        x_dn_in: torch.Tensor,
        u_dla: torch.Tensor,
        u_rec_c0998: Optional[torch.Tensor],
        t_star: int,
        decoded_tokens: Sequence[str],
        prompt_end_pos: int,
        first_wait_pos: Optional[int],
        conclusion_start_pos: int,
        checkpoint_positions: Optional[Sequence[int]] = None,
        tracked_heads_for_spectrum: Optional[Sequence[int]] = None,
        receptor_layer: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Given `x_dn_in` of shape `[1, seq_len, d_model]` entering `layers[layer_idx].linear_attn`,
        executes the exact fp32 Gated-DeltaNet recurrence up to `t_star` (`0 <= t_star < seq_len`):
          1. Computes `q, k, v, z, alpha_t = exp(g_t), beta_t = sigmoid(b_t)`.
          2. Iterates `t = 0 .. t_star` maintaining `S_{l,h}(t) in R^{128 x 128}` for all 16 heads.
          3. At `t = t_star`, decomposes `S_{l,h}(t*)` into:
               - `S_prior = alpha_{t*} * S(t*-1)`
               - `S_erase = -alpha_{t*} * beta_{t*} * k_{t*} (S(t*-1)^T k_{t*})^T`
               - `S_fresh = beta_{t*} * k_{t*} v_{t*}^T`
             and projects each through the exact frozen-RMS `Qwen3_5RMSNormGated` + `out_proj`
             linear operator to obtain exact additive DLA and `L16.c0998` receptor splits.
          4. Runs the exact backward adjoint recurrence `tau = t_star .. 0` to attribute every
             DeltaNet head's `DLA(l, h, t*)` to its exact historical source tokens `tau <= t*`.
          5. Computes spectral norm `sigma_1(S)` and effective rank `r_eff(S)` at `t_star` (and
             at `checkpoint_positions` along the trajectory for tracked heads).
        """
        dn_mod = self.layers[layer_idx].linear_attn
        seq_len = int(x_dn_in.shape[1])
        t_lim = max(0, min(int(t_star), seq_len - 1))
        x_slice = x_dn_in[:, : t_lim + 1, :]  # [1, T, d_model]
        T = t_lim + 1

        n_v_heads = int(dn_mod.num_v_heads)
        n_k_heads = int(dn_mod.num_k_heads)
        d_k = int(dn_mod.head_k_dim)
        d_v = int(dn_mod.head_v_dim)
        key_dim = n_k_heads * d_k
        val_dim = n_v_heads * d_v

        # 1. Exact QKV + Conv1d + SiLU projection
        mixed_qkv = dn_mod.in_proj_qkv(x_slice).transpose(1, 2)  # [1, conv_dim, T]
        conv_w = dn_mod.conv1d.weight.squeeze(1)  # [conv_dim, kernel_size]
        conv_pad = int(conv_w.shape[-1]) - 1
        conv_out = F.conv1d(
            mixed_qkv.to(conv_w.dtype),
            weight=conv_w.unsqueeze(1),
            bias=dn_mod.conv1d.bias,
            padding=conv_pad,
            groups= int(dn_mod.conv_dim),
        )[:, :, :T]
        conv_out = F.silu(conv_out).to(x_slice.dtype).transpose(1, 2)  # [1, T, conv_dim]

        q_raw, k_raw, v_raw = torch.split(conv_out, [key_dim, key_dim, val_dim], dim=-1)
        q = q_raw.reshape(1, T, n_k_heads, d_k)
        k = k_raw.reshape(1, T, n_k_heads, d_k)
        v = v_raw.reshape(1, T, n_v_heads, d_v)
        if n_v_heads // n_k_heads > 1:
            rep = n_v_heads // n_k_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        z = dn_mod.in_proj_z(x_slice).reshape(1, T, n_v_heads, d_v).float()
        b = dn_mod.in_proj_b(x_slice).float()  # [1, T, H]
        a = dn_mod.in_proj_a(x_slice).float()  # [1, T, H]

        beta = torch.sigmoid(b)[0]  # [T, H]
        g = (
            -dn_mod.A_log.float().exp().unsqueeze(0)
            * F.softplus(a[0] + dn_mod.dt_bias.float().unsqueeze(0))
        )  # [T, H] <= 0
        alpha = torch.exp(g)  # [T, H] in (0, 1]

        # Normalize q, k in fp32 exactly as in torch_recurrent_gated_delta_rule
        q_f = _l2norm_fp32(q[0].float(), dim=-1, eps=1e-6) / (d_k**0.5)  # [T, H, d_k]
        k_f = _l2norm_fp32(k[0].float(), dim=-1, eps=1e-6)                # [T, H, d_k]
        v_f = v[0].float()                                                # [T, H, d_v]

        # 2. Forward recurrent state loop t = 0 .. t_lim
        S = torch.zeros((n_v_heads, d_k, d_v), dtype=torch.float32, device=self.device)
        S_prev_at_t_star = torch.zeros_like(S)

        ckpt_set = set(checkpoint_positions or [])
        tracked_set = set(tracked_heads_for_spectrum or range(n_v_heads))
        checkpoint_spectra: Dict[int, Dict[str, Any]] = {}

        for t_i in range(T):
            if t_i == t_lim:
                S_prev_at_t_star.copy_(S)

            alpha_t = alpha[t_i]  # [H]
            beta_t = beta[t_i]    # [H]
            k_t = k_f[t_i]        # [H, d_k]
            v_t = v_f[t_i]        # [H, d_v]

            S_decayed = S * alpha_t[:, None, None]
            # kv_mem[h, d_v] = sum_{d_k} S_decayed[h, d_k, d_v] * k_t[h, d_k]
            kv_mem = torch.einsum("hkd,hk->hd", S_decayed, k_t)
            delta = (v_t - kv_mem) * beta_t[:, None]
            S = S_decayed + torch.einsum("hk,hd->hkd", k_t, delta)

            if t_i in ckpt_set:
                # Compute effective rank & Frobenius norm at this step checkpoint
                # r_eff(S_h) = ||S_h||_F^4 / ||S_h^T S_h||_F^2
                frob_sq = (S * S).sum(dim=(-2, -1))  # [H]
                gram = torch.matmul(S.transpose(-1, -2), S)  # [H, d_v, d_v]
                gram_frob_sq = (gram * gram).sum(dim=(-2, -1))  # [H]
                r_eff_vec = (frob_sq * frob_sq) / (gram_frob_sq + 1e-12)
                frob_vec = torch.sqrt(frob_sq + 1e-12)
                # Spectral norm sigma_1 for tracked heads
                sig1_map: Dict[int, float] = {}
                for h_tr in tracked_set:
                    s_vals = torch.linalg.svdvals(S[h_tr])
                    sig1_map[int(h_tr)] = float(s_vals[0].item())
                checkpoint_spectra[int(t_i)] = {
                    "mean_frob_norm": float(frob_vec.mean().item()),
                    "mean_eff_rank": float(r_eff_vec.mean().item()),
                    "per_head_frob": [float(x) for x in frob_vec.cpu().tolist()],
                    "per_head_eff_rank": [float(x) for x in r_eff_vec.cpu().tolist()],
                    "tracked_sigma1": sig1_map,
                }

        # 3. At t_lim (t*), decompose readout o_{t*} = S(t*)^T q_{t*} into 3 exact components:
        q_star = q_f[t_lim]          # [H, d_k]
        k_star = k_f[t_lim]          # [H, d_k]
        v_star = v_f[t_lim]          # [H, d_v]
        alpha_star = alpha[t_lim]    # [H]
        beta_star = beta[t_lim]      # [H]
        z_star = z[0, t_lim]         # [H, d_v]

        # Component 1: Prior history decayed readout: o_prior = alpha_{t*} * S(t*-1)^T q_{t*}
        o_prior = alpha_star[:, None] * torch.einsum("hkd,hk->hd", S_prev_at_t_star, q_star)
        # Component 2: Householder key-erasure readout: o_erase = -alpha_{t*} * beta_{t*} * (k_{t*}^T q_{t*}) * (S(t*-1)^T k_{t*})
        kq_dot = (k_star * q_star).sum(dim=-1)  # [H]
        kv_mem_star = torch.einsum("hkd,hk->hd", S_prev_at_t_star, k_star)  # [H, d_v]
        o_erase = -(alpha_star * beta_star * kq_dot)[:, None] * kv_mem_star
        # Component 3: Fresh step-t* write readout: o_fresh = beta_{t*} * (k_{t*}^T q_{t*}) * v_{t*}
        o_fresh = (beta_star * kq_dot)[:, None] * v_star

        o_total = torch.einsum("hkd,hk->hd", S, q_star)  # [H, d_v]

        # Exact Qwen3_5RMSNormGated scaling at t*:
        # norm(o, z) = o * rsqrt(mean(o^2) + eps) * norm_weight * silu(z)
        norm_mod = dn_mod.norm
        eps = float(getattr(norm_mod, "variance_epsilon", 1e-6))
        norm_w = norm_mod.weight.detach().float().to(self.device)  # [d_v]
        var_o = o_total.pow(2).mean(dim=-1, keepdim=True)  # [H, 1]
        inv_rms = torch.rsqrt(var_o + eps)  # [H, 1]
        gate_silu = F.silu(z_star)  # [H, d_v]
        # Effective per-coordinate multiplier on o_total[h, :]:
        scale_mult = inv_rms * norm_w.unsqueeze(0) * gate_silu  # [H, d_v]

        w_out = dn_mod.out_proj.weight.detach().float().to(self.device)  # [d_model, H * d_v]

        # 4. Exact Backward Adjoint Source-Token Attribution (tau = t_lim .. 0)
        # For each head h, effective linear readout functional on o_{l,h}(t*) toward u_dla is:
        #   r_dla[h] = scale_mult[h] * (W_out_h^T @ u_dla) in R^{d_v}
        w_out_heads = w_out.view(self.d_model, n_v_heads, d_v).permute(1, 0, 2)  # [H, d_model, d_v]
        r_dla = scale_mult * torch.einsum("hmd,m->hd", w_out_heads, u_dla)  # [H, d_v]
        rec_cap = receptor_layer if receptor_layer is not None else 16
        if u_rec_c0998 is not None and layer_idx <= rec_cap:
            r_rec = scale_mult * torch.einsum("hmd,m->hd", w_out_heads, u_rec_c0998)
        else:
            r_rec = torch.zeros_like(r_dla)

        # Precompute v_f projected onto r_dla and r_rec for every token tau in 0..t_lim:
        v_dot_rdla = (v_f * r_dla.unsqueeze(0)).sum(dim=-1)  # [T, H]
        v_dot_rrec = (v_f * r_rec.unsqueeze(0)).sum(dim=-1)  # [T, H]

        dla_src_matrix = torch.zeros((T, n_v_heads), dtype=torch.float32, device=self.device)
        rec_src_matrix = torch.zeros((T, n_v_heads), dtype=torch.float32, device=self.device)

        q_adj = q_star.clone()  # [H, d_k]
        for tau in range(t_lim, -1, -1):
            k_tau = k_f[tau]        # [H, d_k]
            beta_tau = beta[tau]    # [H]
            alpha_tau = alpha[tau]  # [H]
            qk_tau = (q_adj * k_tau).sum(dim=-1)  # [H]
            coeff_tau = qk_tau * beta_tau         # [H]
            dla_src_matrix[tau] = coeff_tau * v_dot_rdla[tau]
            rec_src_matrix[tau] = coeff_tau * v_dot_rrec[tau]
            # Step backward through transpose of alpha_tau * (I - beta_tau * k_tau k_tau^T):
            q_adj = alpha_tau[:, None] * (q_adj - (beta_tau * qk_tau)[:, None] * k_tau)

        # 5. Spectral norm & effective rank of S(t*) across all 16 heads
        frob_sq_star = (S * S).sum(dim=(-2, -1))
        gram_star = torch.matmul(S.transpose(-1, -2), S)
        gram_frob_sq_star = (gram_star * gram_star).sum(dim=(-2, -1))
        r_eff_star = (frob_sq_star * frob_sq_star) / (gram_frob_sq_star + 1e-12)
        frob_star = torch.sqrt(frob_sq_star + 1e-12)
        # Fast batched power iteration on gram_star [H, d_v, d_v] for spectral norm sigma_1(S)
        v_pow = S.mean(dim=-2) + 1e-4  # [H, d_v]
        v_pow = v_pow / (torch.linalg.norm(v_pow, dim=-1, keepdim=True) + 1e-12)
        for _ in range(8):
            v_pow = torch.einsum("hde,he->hd", gram_star, v_pow)
            v_pow = v_pow / (torch.linalg.norm(v_pow, dim=-1, keepdim=True) + 1e-12)
        rayleigh = torch.einsum("hd,hde,he->h", v_pow, gram_star, v_pow)
        sigma1_star = torch.sqrt(torch.clamp(rayleigh, min=0.0))

        # Classify tokens into 5 reasoning clause buckets for regional DLA aggregation
        token_buckets = [
            _classify_token_clause_bucket(
                pos=tau,
                t_star=t_lim,
                tok_str=decoded_tokens[tau],
                prompt_end_pos=prompt_end_pos,
                first_wait_pos=first_wait_pos,
                conclusion_start_pos=conclusion_start_pos,
            )
            for tau in range(T)
        ]

        # Identify step-boundary newline/period positions vs mid-step positions for alpha reset ratio
        is_boundary_mask = torch.tensor(
            [
                ("\\n" in decoded_tokens[tau]) or ("." in decoded_tokens[tau])
                for tau in range(T)
            ],
            dtype=torch.bool,
            device=self.device,
        )

        head_records: List[DeltaNetHeadDecompositionRecord] = []
        for h in range(n_v_heads):
            tot_dla = float(torch.dot(o_total[h], r_dla[h]).item())
            pri_dla = float(torch.dot(o_prior[h], r_dla[h]).item())
            era_dla = float(torch.dot(o_erase[h], r_dla[h]).item())
            net_car_dla = pri_dla + era_dla
            fre_dla = float(torch.dot(o_fresh[h], r_dla[h]).item())
            cons_err = abs(tot_dla - (net_car_dla + fre_dla))

            adj_sum = float(dla_src_matrix[:, h].sum().item())
            adj_err = abs(tot_dla - adj_sum)

            rec_tot = float(torch.dot(o_total[h], r_rec[h]).item())
            rec_car = float(torch.dot(o_prior[h] + o_erase[h], r_rec[h]).item())
            rec_fre = float(torch.dot(o_fresh[h], r_rec[h]).item())

            g_h_star = float(g[t_lim, h].item())
            hl_toks = float(np.log(2.0) / max(-g_h_star, 1e-4))
            hl_toks = min(hl_toks, 2000.0)

            alpha_h_seq = alpha[:, h]
            if is_boundary_mask.any() and (~is_boundary_mask).any():
                a_bnd = float(alpha_h_seq[is_boundary_mask].mean().item())
                a_mid = float(alpha_h_seq[~is_boundary_mask].mean().item())
                a_ratio = a_bnd / max(a_mid, 1e-6)
            else:
                a_ratio = 1.0

            dla_src_h = dla_src_matrix[:, h].cpu().tolist()
            bucket_sums: Dict[str, float] = {
                "problem_prompt": 0.0,
                "algebra_derivation": 0.0,
                "conclusion_clause": 0.0,
                "wait_doubt_clause": 0.0,
                "newline_t*": 0.0,
            }
            for tau_i, b_name in enumerate(token_buckets):
                bucket_sums[b_name] = bucket_sums.get(b_name, 0.0) + float(dla_src_h[tau_i])

            head_records.append(
                DeltaNetHeadDecompositionRecord(
                    layer=layer_idx,
                    head_idx=h,
                    head_label=f"L{layer_idx:02d}.DH{h:02d}",
                    total_dla=tot_dla,
                    prior_carry_dla=pri_dla,
                    key_erase_dla=era_dla,
                    net_carryover_dla=net_car_dla,
                    fresh_write_dla=fre_dla,
                    conservation_err=cons_err,
                    adjoint_src_conservation_err=adj_err,
                    receptor_c0998_total=rec_tot,
                    receptor_c0998_carryover=rec_car,
                    receptor_c0998_fresh=rec_fre,
                    alpha_t=float(alpha_star[h].item()),
                    beta_t=float(beta_star[h].item()),
                    half_life_tokens=hl_toks,
                    mean_alpha_seq=float(alpha_h_seq.mean().item()),
                    mean_beta_seq=float(beta[:, h].mean().item()),
                    alpha_newline_ratio=a_ratio,
                    state_frob_norm=float(frob_star[h].item()),
                    state_spectral_norm=float(sigma1_star[h].item()),
                    state_eff_rank=float(r_eff_star[h].item()),
                    qk_align_t=float(kq_dot[h].item()),
                    clause_dla_breakdown=bucket_sums,
                )
            )

        return {
            "layer": layer_idx,
            "head_records": head_records,
            "checkpoint_spectra": checkpoint_spectra,
            "dla_src_matrix": dla_src_matrix.detach().cpu().numpy(),  # [T, 16]
            "rec_src_matrix": rec_src_matrix.detach().cpu().numpy(),  # [T, 16]
            "alpha_seq": alpha.detach().cpu().numpy(),                # [T, 16]
            "beta_seq": beta.detach().cpu().numpy(),                  # [T, 16]
        }

    @torch.no_grad()
    def _extract_gqa_head_write_vec(
        self,
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]],
        layer_idx: Optional[int],
        head_idx: int,
        t: int,
    ) -> torch.Tensor:
        """Extract exact per-head value-weighted residual write vector at `(layer_idx, head_idx, t)`."""
        if layer_idx is None or layer_idx not in sa_in_box:
            return torch.zeros(self.d_model, device=self.device, dtype=torch.float32)
        sa = self.layers[layer_idx].self_attn
        x_in, pos_emb = sa_in_box[layer_idx]
        cfg = _resolve_language_config(self.model)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
        h_clamped = max(0, min(int(head_idx), n_heads - 1))

        gqa_layer = reconstruct_gqa_layer_head_writes(
            sa,
            x_in[:, : t + 1, :],
            pos_emb,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            t=t,
            device=self.device,
        )
        return gqa_layer["dh_per_head"][h_clamped].detach()

    @torch.no_grad()
    def analyze_trajectory(
        self,
        full_text: str,
        t_star: Optional[int] = None,
        prompt_text: str = "",
        checkpoint_positions: Optional[Sequence[int]] = None,
        return_token_series: bool = False,
        skip_deltanet_unroll: bool = False,
        *,
        pos_tok_id: Optional[int] = None,
        neg_tok_id: Optional[int] = None,
        receptor_layer: Optional[int] = None,
        receptor_col: Optional[int] = None,
        target_layer: Optional[int] = None,
        skip_coat_hooks: bool = False,
    ) -> Dict[str, Any]:
        """
        Scale-invariant (`24L` / `32L` CausalLM & VLM) `Gated-DeltaNet` + `Full-GQA` trajectory
        and seam analyzer on `full_text` up to decision index `t_star` (defaults to `seq_len - 1`):
          1. Captures all sublayer inputs and residual deltas `dh_attn^l(t*), dh_mlp^l(t*)`.
          2. Unrolls all `Gated-DeltaNet` layers with exact 3-term Yang et al. (`Prior Carryover`,
             `Householder Key-Erasure`, `Fresh Observation Write`) and backward adjoint source-token
             decompositions toward `pos_tok_id - neg_tok_id`.
          3. Computes `Full-GQA` value-weighted source-token attribution across all `Full-GQA`
             layers, including `penultimate_gqa_layer` (`L19`/`L27`) and `final_gqa_layer` (`L23`/`L31`).
          4. Aggregates exact additive source-span attribution over SQL-agent wire regions.
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids = enc.input_ids
        seq_len = int(input_ids.shape[1])
        t = (
            seq_len - 1
            if (t_star is None or int(t_star) < 0)
            else max(0, min(int(t_star), seq_len - 1))
        )

        vocab_sz = int(self.w_u_eff.shape[0])
        p_tid = min(max(0, int(pos_tok_id if pos_tok_id is not None else self.wait_tok_id)), vocab_sz - 1)
        n_tid = min(max(0, int(neg_tok_id if neg_tok_id is not None else self.think_end_tok_id)), vocab_sz - 1)

        tok_id_list = input_ids[0, : t + 1].tolist()
        decoded_tokens = [
            self.tokenizer.decode([tid]).replace("\n", "\\n") for tid in tok_id_list
        ]

        prompt_end_pos = 0
        if prompt_text:
            p_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
            prompt_end_pos = min(len(p_ids), t)

        first_wait_pos: Optional[int] = None
        conclusion_start_pos = max(prompt_end_pos, int(0.65 * t))
        for pos_i in range(prompt_end_pos, t + 1):
            t_low = decoded_tokens[pos_i].strip().lower()
            if first_wait_pos is None and t_low in ("wait", "hold", "actually", "hmm"):
                first_wait_pos = pos_i
            if first_wait_pos is None and t_low in ("thus", "therefore", "hence", "so"):
                conclusion_start_pos = min(conclusion_start_pos, pos_i)

        dn_in_seq_box: Dict[int, torch.Tensor] = {}
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}
        attn_delta_box: Dict[int, torch.Tensor] = {}
        mlp_delta_box: Dict[int, torch.Tensor] = {}
        pre_mlp_h_box: Dict[int, torch.Tensor] = {}
        mlp_in_box: Dict[int, torch.Tensor] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        handles = []
        try:
            for l_idx in range(self.n_layers):
                layer_mod = self.layers[l_idx]
                is_dn = hasattr(layer_mod, "linear_attn")
                attn_mod = layer_mod.linear_attn if is_dn else layer_mod.self_attn

                if is_dn:
                    def make_dn_pre_seq(l_cur: int):
                        def _pre(mod, args, kwargs):
                            h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            dn_in_seq_box[l_cur] = h_in[:, : t + 1, :].detach()
                        return _pre

                    handles.append(
                        layer_mod.linear_attn.register_forward_pre_hook(
                            make_dn_pre_seq(l_idx), with_kwargs=True
                        )
                    )
                else:
                    def make_sa_pre_seq(l_cur: int):
                        def _pre(mod, args, kwargs):
                            h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            pos_emb = kwargs.get(
                                "position_embeddings", args[1] if len(args) > 1 else None
                            )
                            sa_in_box[l_cur] = (h_in.detach(), pos_emb)
                        return _pre

                    handles.append(
                        layer_mod.self_attn.register_forward_pre_hook(
                            make_sa_pre_seq(l_idx), with_kwargs=True
                        )
                    )

                def make_attn_hook(l_cur: int):
                    def _hook(mod, args, out):
                        h = out[0] if isinstance(out, tuple) else out
                        attn_delta_box[l_cur] = h[0, t].detach().float()
                    return _hook

                def make_pre_mlp(l_cur: int):
                    def _pre(mod, args):
                        pre_mlp_h_box[l_cur] = args[0][0, t].detach().float()
                    return _pre

                def make_mlp_in(l_cur: int):
                    def _pre(mod, args):
                        mlp_in_box[l_cur] = args[0][0, t].detach().float()
                    return _pre

                def make_mlp_hook(l_cur: int):
                    def _hook(mod, args, out):
                        h = out[0] if isinstance(out, tuple) else out
                        mlp_delta_box[l_cur] = h[0, t].detach().float()
                    return _hook

                handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
                handles.append(
                    layer_mod.post_attention_layernorm.register_forward_pre_hook(
                        make_pre_mlp(l_idx)
                    )
                )
                handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_in(l_idx)))
                handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

            if self.final_norm_mod is not None:
                def _final_pre(mod, args):
                    final_in_box["h_final"] = args[0][0, t].detach().float()
                handles.append(self.final_norm_mod.register_forward_pre_hook(_final_pre))

            out = self.model(
                input_ids=input_ids[:, : t + 1], output_hidden_states=True, use_cache=False
            )
        finally:
            for h in handles:
                h.remove()

        all_hs = out.hidden_states
        h_final_t = final_in_box.get("h_final", all_hs[-1][0, t].float())
        eps_final = _get_norm_eps(self.final_norm_mod, model=self.model)
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())
        u_dla = (
            self.w_u_eff[p_tid] - self.w_u_eff[n_tid]
        ).to(self.device) / rms_final

        logits_t = out.logits[0, t].float()
        logit_margin = float((logits_t[p_tid] - logits_t[n_tid]).item())

        # Optional SwiGLU neuron receptor (only constructed when requested and in bounds)
        u_rec_c0998: Optional[torch.Tensor] = None
        c0998_neuron_dla = 0.0
        c0998_activation = 0.0
        rec_layer_eff = -1
        if receptor_layer is not None and receptor_col is not None and self.n_layers > 0:
            rec_layer_eff = max(0, min(int(receptor_layer), self.n_layers - 1))
            max_col = int(self.layers[rec_layer_eff].mlp.gate_proj.weight.shape[0]) - 1
            rec_col_eff = max(0, min(int(receptor_col), max_col))
            receptor_spec = self.head_analyzer.build_target_neuron_receptor(
                h_mid_pre_mlp=pre_mlp_h_box[rec_layer_eff],
                x_mlp_in=mlp_in_box[rec_layer_eff],
                u_dla=u_dla,
                target_layer=rec_layer_eff,
                target_col=rec_col_eff,
            )
            u_rec_c0998 = receptor_spec.u_receptor_exact
            c0998_neuron_dla = receptor_spec.neuron_dla
            c0998_activation = receptor_spec.activation

        # Unroll all DeltaNet layers (unless skip_deltanet_unroll is set)
        deltanet_heads: List[DeltaNetHeadDecompositionRecord] = []
        layer_checkpoint_spectra: Dict[int, Dict[int, Dict[str, Any]]] = {}
        token_series_by_layer: Dict[int, Dict[str, Any]] = {}
        dn_src_sum_vec = np.zeros(t + 1, dtype=np.float64)

        if not skip_deltanet_unroll:
            for l_idx in self.deltanet_layers:
                unrolled = self.unroll_deltanet_layer_exact(
                    layer_idx=l_idx,
                    x_dn_in=dn_in_seq_box[l_idx],
                    u_dla=u_dla,
                    u_rec_c0998=u_rec_c0998,
                    t_star=t,
                    decoded_tokens=decoded_tokens,
                    prompt_end_pos=prompt_end_pos,
                    first_wait_pos=first_wait_pos,
                    conclusion_start_pos=conclusion_start_pos,
                    checkpoint_positions=checkpoint_positions,
                    receptor_layer=rec_layer_eff if u_rec_c0998 is not None else None,
                )
                deltanet_heads.extend(unrolled["head_records"])
                dn_src_sum_vec += unrolled["dla_src_matrix"].sum(axis=1)
                if checkpoint_positions:
                    layer_checkpoint_spectra[l_idx] = unrolled["checkpoint_spectra"]
                if return_token_series:
                    token_series_by_layer[l_idx] = {
                        "dla_src_matrix": unrolled["dla_src_matrix"],
                        "rec_src_matrix": unrolled["rec_src_matrix"],
                        "alpha_seq": unrolled["alpha_seq"],
                        "beta_seq": unrolled["beta_seq"],
                    }

        # Compute 3:1 Seam Handoff telemetry across all layers at t*
        layer_seam_profile: List[Dict[str, Any]] = []
        running_margin = float(torch.dot(all_hs[0][0, t].float(), u_dla).item())
        for l_idx in range(self.n_layers):
            h_in_l = all_hs[l_idx][0, t].float()
            h_out_l = all_hs[l_idx + 1][0, t].float()
            dh_a = attn_delta_box[l_idx]
            dh_m = mlp_delta_box[l_idx]
            dla_a = float(torch.dot(dh_a, u_dla).item())
            dla_m = float(torch.dot(dh_m, u_dla).item())
            rec_a = (
                float(torch.dot(dh_a, u_rec_c0998).item())
                if (u_rec_c0998 is not None and l_idx <= rec_layer_eff)
                else 0.0
            )
            rec_m = (
                float(torch.dot(dh_m, u_rec_c0998).item())
                if (u_rec_c0998 is not None and l_idx < rec_layer_eff)
                else 0.0
            )
            running_margin += dla_a + dla_m

            cos_step = float(
                F.cosine_similarity(h_in_l.unsqueeze(0), h_out_l.unsqueeze(0)).item()
            )
            ang_deg = float(np.degrees(np.arccos(np.clip(cos_step, -1.0, 1.0))))

            if l_idx in self.deltanet_layers and not skip_deltanet_unroll:
                l_heads = [r for r in deltanet_heads if r.layer == l_idx]
                prior_dla = sum(r.prior_carry_dla for r in l_heads)
                erase_dla = sum(r.key_erase_dla for r in l_heads)
                carry_dla = sum(r.net_carryover_dla for r in l_heads)
                fresh_dla = sum(r.fresh_write_dla for r in l_heads)
                cons_err_l = max((r.conservation_err for r in l_heads), default=0.0)
                mean_alpha_l = float(np.mean([r.alpha_t for r in l_heads]))
                mean_beta_l = float(np.mean([r.beta_t for r in l_heads]))
                mean_rank_l = float(np.mean([r.state_eff_rank for r in l_heads]))
                mean_frob_l = float(np.mean([r.state_frob_norm for r in l_heads]))
            else:
                prior_dla = 0.0
                erase_dla = 0.0
                carry_dla = 0.0
                fresh_dla = 0.0
                cons_err_l = 0.0
                mean_alpha_l = 0.0
                mean_beta_l = 0.0
                mean_rank_l = 0.0
                mean_frob_l = 0.0

            layer_seam_profile.append(
                {
                    "layer": l_idx,
                    "layer_type": self.layer_types[l_idx],
                    "attn_dla": dla_a,
                    "mlp_dla": dla_m,
                    "total_layer_dla": dla_a + dla_m,
                    "cumulative_dla_margin": running_margin,
                    "c0998_receptor_attn": rec_a,
                    "c0998_receptor_mlp": rec_m,
                    "deltanet_prior_carry_dla": prior_dla,
                    "deltanet_key_erase_dla": erase_dla,
                    "deltanet_carryover_dla": carry_dla,
                    "deltanet_fresh_write_dla": fresh_dla,
                    "deltanet_conservation_err": cons_err_l,
                    "mean_alpha": mean_alpha_l,
                    "mean_beta": mean_beta_l,
                    "mean_eff_rank": mean_rank_l,
                    "mean_frob_norm": mean_frob_l,
                    "angular_turn_deg": ang_deg,
                }
            )

        u_rec_gqa = u_rec_c0998 if u_rec_c0998 is not None else torch.zeros_like(u_dla)
        gqa_heads = self.head_analyzer._compute_gqa_records(
            sa_in_box=sa_in_box,
            attn_delta_box=attn_delta_box,
            t=t,
            decoded_tokens=decoded_tokens,
            tok_id_list=tok_id_list,
            u_dla=u_dla,
            u_rec_exact=u_rec_gqa,
            target_neuron_layer=rec_layer_eff if u_rec_c0998 is not None else -1,
            top_k_sources=2,
        )

        penult_gqa_layer, final_gqa_layer = resolve_penultimate_and_final_gqa_layers(
            self.layers, target_layer=target_layer
        )
        dh_penult_h04 = self._extract_gqa_head_write_vec(
            sa_in_box=sa_in_box,
            layer_idx=penult_gqa_layer,
            head_idx=4,
            t=t,
        )

        # Exact SQL-agent wire-span source attribution across DeltaNet vs Penult/Final Full-GQA
        wire_spans = _partition_sql_agent_wire_spans(
            full_text=full_text, tokenizer=self.tokenizer, seq_len=t + 1
        )
        penult_gqa_src = np.zeros(t + 1, dtype=np.float64)
        final_gqa_src = np.zeros(t + 1, dtype=np.float64)
        for gh in gqa_heads:
            if penult_gqa_layer is not None and gh.layer == penult_gqa_layer:
                penult_gqa_src += np.asarray(gh.all_source_dla, dtype=np.float64)
            if final_gqa_layer is not None and gh.layer == final_gqa_layer:
                final_gqa_src += np.asarray(gh.all_source_dla, dtype=np.float64)

        sql_span_attribution = {
            "spans": {k: [lo, hi] for k, (lo, hi) in wire_spans.items()},
            "deltanet_adjoint": {
                k: float(dn_src_sum_vec[lo:hi].sum()) if not skip_deltanet_unroll else 0.0
                for k, (lo, hi) in wire_spans.items()
            },
            "penult_gqa": {
                k: float(penult_gqa_src[lo:hi].sum())
                for k, (lo, hi) in wire_spans.items()
            },
            "final_gqa": {
                k: float(final_gqa_src[lo:hi].sum())
                for k, (lo, hi) in wire_spans.items()
            },
        }

        # =====================================================================
        # KV Coat-Hook Extraction across Full-GQA Layers (optional)
        # =====================================================================
        coat_hook_by_layer: Dict[int, Dict[str, Any]] = {}
        if not skip_coat_hooks and self.full_gqa_layers:
            self._ensure_svd_basis()
            assert self.v_vis_svd is not None and self.v_dark_svd is not None and self.v_lex_basis is not None
            cfg = _resolve_language_config(self.model)
            n_heads = int(cfg.num_attention_heads)
            n_kv_heads = int(cfg.num_key_value_heads)
            head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
            kv_groups = max(1, n_heads // n_kv_heads)

            for l_gqa in self.full_gqa_layers:
                if l_gqa not in sa_in_box:
                    continue
                sa_g = self.layers[l_gqa].self_attn
                xg, _ = sa_in_box[l_gqa]
                xg_f = xg[:, : t + 1, :].float()
                wq_g = sa_g.q_proj.weight.detach().float()
                wv_g = sa_g.v_proj.weight.detach().float()
                wo_g = sa_g.o_proj.weight.detach().float()

                if int(wq_g.shape[0]) == n_heads * head_dim * 2:
                    qg_and_gate = (xg_f @ wq_g.T).view(1, t + 1, n_heads, head_dim * 2)
                    _, gate_raw_g = torch.chunk(qg_and_gate, 2, dim=-1)
                    gate_sig_g = torch.sigmoid(gate_raw_g[0, t])
                else:
                    gate_sig_g = torch.ones((n_heads, head_dim), device=self.device, dtype=torch.float32)
                v_all_g = (xg_f @ wv_g.T).view(1, t + 1, n_kv_heads, head_dim)[0]

                v_nl_kv = v_all_g[t]
                u_nl_heads: List[torch.Tensor] = []
                for h_i in range(n_heads):
                    kv_i = h_i // kv_groups
                    wo_hi = wo_g[:, h_i * head_dim : (h_i + 1) * head_dim]
                    u_hi = wo_hi @ (gate_sig_g[h_i] * v_nl_kv[kv_i])
                    u_nl_heads.append(u_hi)
                u_nl_layer = torch.stack(u_nl_heads, dim=0).sum(dim=0)

                proj_vis = self.v_vis_svd.T @ u_nl_layer
                proj_dark = self.v_dark_svd.T @ u_nl_layer
                proj_lex = self.v_lex_basis.T @ u_nl_layer

                tot_sq = float((u_nl_layer * u_nl_layer).sum().item()) + 1e-12
                vis_sq = float((proj_vis * proj_vis).sum().item())
                dark_sq = float((proj_dark * proj_dark).sum().item())
                lex_sq = float((proj_lex * proj_lex).sum().item())

                nl_dla = float(torch.dot(u_nl_layer, u_dla).item())
                nl_c998 = (
                    float(torch.dot(u_nl_layer, u_rec_c0998).item())
                    if (u_rec_c0998 is not None and l_gqa <= rec_layer_eff)
                    else 0.0
                )

                if first_wait_pos is not None and 0 <= first_wait_pos <= t:
                    v_wt_kv = v_all_g[first_wait_pos]
                    u_wt_heads = []
                    for h_i in range(n_heads):
                        kv_i = h_i // kv_groups
                        wo_hi = wo_g[:, h_i * head_dim : (h_i + 1) * head_dim]
                        u_wt_heads.append(wo_hi @ (gate_sig_g[h_i] * v_wt_kv[kv_i]))
                    u_wt_layer = torch.stack(u_wt_heads, dim=0).sum(dim=0)
                    wt_tot_sq = float((u_wt_layer * u_wt_layer).sum().item()) + 1e-12
                    wt_dark_sq = float(((self.v_dark_svd.T @ u_wt_layer) ** 2).sum().item())
                    wt_lex_sq = float(((self.v_lex_basis.T @ u_wt_layer) ** 2).sum().item())
                    wt_dla = float(torch.dot(u_wt_layer, u_dla).item())
                    wt_c998 = (
                        float(torch.dot(u_wt_layer, u_rec_c0998).item())
                        if (u_rec_c0998 is not None and l_gqa <= rec_layer_eff)
                        else 0.0
                    )
                    wait_hook_info = {
                        "present": True,
                        "norm": float(np.sqrt(wt_tot_sq)),
                        "dark_svd_frac": wt_dark_sq / wt_tot_sq,
                        "ker_lex_frac": max(0.0, 1.0 - wt_lex_sq / wt_tot_sq),
                        "surface_dla": wt_dla,
                        "c0998_receptor_push": wt_c998,
                    }
                else:
                    wait_hook_info = {
                        "present": False,
                        "norm": 0.0,
                        "dark_svd_frac": 0.0,
                        "ker_lex_frac": 0.0,
                        "surface_dla": 0.0,
                        "c0998_receptor_push": 0.0,
                    }

                pre_idx = max(0, l_gqa - 3)
                h_pre_3dn = all_hs[pre_idx][0, t].float()
                h_post_3dn = all_hs[l_gqa][0, t].float()
                dh_3dn = h_post_3dn - h_pre_3dn
                gamma_gqa = _get_norm_multiplier(
                    self.layers[l_gqa].input_layernorm, self.d_model, self.device, model=self.model
                )
                eps_in_gqa = _get_norm_eps(self.layers[l_gqa].input_layernorm, model=self.model)
                rms_post_3dn = torch.sqrt(torch.mean(h_post_3dn * h_post_3dn) + eps_in_gqa)
                in_norm_mult = gamma_gqa / rms_post_3dn
                v_nl_from_3dn = ((dh_3dn * in_norm_mult) @ wv_g.T).reshape(-1)
                v_nl_from_pre = ((h_pre_3dn * in_norm_mult) @ wv_g.T).reshape(-1)
                norm_3dn = float(torch.linalg.norm(v_nl_from_3dn).item())
                norm_pre = float(torch.linalg.norm(v_nl_from_pre).item())
                triplet_3dn_share = norm_3dn / (norm_3dn + norm_pre + 1e-12)
                upstream_window_kind = (
                    "pure_gqa_window" if not self.deltanet_layers else "deltanet_3block_triplet"
                )

                coat_hook_by_layer[l_gqa] = {
                    "layer": l_gqa,
                    "upstream_window_kind": upstream_window_kind,
                    "v_nl_flat": v_nl_kv.reshape(-1).detach().cpu().numpy(),
                    "v_nl_from_3dn": v_nl_from_3dn.detach().cpu().numpy(),
                    "triplet_3dn_write_share": triplet_3dn_share,
                    "v_nl_kv0": v_nl_kv[0].detach().cpu().numpy(),
                    "v_nl_kv1": v_nl_kv[min(1, n_kv_heads - 1)].detach().cpu().numpy(),
                    "u_nl_vis_vec": proj_vis.detach().cpu().numpy(),
                    "u_nl_dark_vec": proj_dark.detach().cpu().numpy(),
                    "gate_sig_t": gate_sig_g.detach().cpu().numpy(),
                    "nl_ov_norm": float(np.sqrt(tot_sq)),
                    "nl_vis_svd_frac": vis_sq / tot_sq,
                    "nl_dark_svd_frac": dark_sq / tot_sq,
                    "nl_ker_lex_frac": max(0.0, 1.0 - lex_sq / tot_sq),
                    "nl_surface_dla": nl_dla,
                    "nl_c0998_receptor_push": nl_c998,
                    "wait_hook": wait_hook_info,
                }

        return {
            "t_star": t,
            "architecture_topology": "pure_gqa" if not self.deltanet_layers else "hybrid_deltanet_gqa",
            "deltanet_layer_count": len(self.deltanet_layers),
            "pos_tok_id": p_tid,
            "neg_tok_id": n_tid,
            "logit_margin": logit_margin,
            "logit_margin_wait_minus_close": logit_margin,
            "penult_gqa_layer": penult_gqa_layer,
            "final_gqa_layer": final_gqa_layer,
            "c0998_neuron_dla": c0998_neuron_dla,
            "c0998_activation": c0998_activation,
            "decoded_tokens": decoded_tokens,
            "prompt_end_pos": prompt_end_pos,
            "first_wait_pos": first_wait_pos,
            "conclusion_start_pos": conclusion_start_pos,
            "deltanet_heads": deltanet_heads,
            "gqa_heads": gqa_heads,
            "dh_l19_h04": dh_penult_h04,
            "u_dla": u_dla.detach(),
            "sql_span_attribution": sql_span_attribution,
            "coat_hook_by_layer": coat_hook_by_layer,
            "layer_seam_profile": layer_seam_profile,
            "layer_checkpoint_spectra": layer_checkpoint_spectra,
            "token_series_by_layer": token_series_by_layer,
        }

    # =========================================================================
    # BATCHED (B=10) CAUSAL SEAM, RECURRENT GATE, & COAT-HOOK SURGERY ENGINE
    # =========================================================================

    @torch.no_grad()
    def evaluate_causal_deltanet_interventions(
        self,
        full_text: str,
        t_star: int,
        dh_l19_h04: Optional[torch.Tensor] = None,
        dh_l23_coathook_proj: Optional[torch.Tensor] = None,
        return_l19_counterfactual: bool = False,
    ) -> Any:
        r"""
        Tests exact causal interventions at the `DeltaNet <-> Full-GQA` seam at `t_star`
        in a SINGLE batched `B = 10` forward pass, measuring `logit('Wait') - logit('</think>')`,
        `P('</think>')`, and `L16.c0998` activation across 10 surgical configurations:
          0. `baseline`: Unedited forward pass.
          1. `damp_l16_deltanet_feeders`: Zero/damp `L16.DH02, L16.DH14, L16.DH04, L13.DH13, L12.DH12`
             (the persistent alpha ~ 1 DeltaNet heads feeding `L16.c0998`).
          2. `flush_late_deltanet_proloop`: Zero the recurrent readout of `L21.DH05, L22.DH08, L20.DH09`
             (the late DeltaNet heads that override `L19.H04`'s brake).
          3. `boost_l22_dh13_brake_2.5x`: Amplify native anti-loop DeltaNet brake heads
             `L22.DH13` (gamma=0.999) and `L18.DH14` by `2.5x`.
          4. `combined_deltanet_only`: Combine (1) + (2) + (3) purely inside Gated-DeltaNet heads
             (zero edits to Full-GQA or MLP neurons!).
          5. `ablate_gqa_l19_h04_brake`: Counterfactual ablation of `Full-GQA` firefighter `L19.H04`
             to measure how `L20-L22` DeltaNet heads respond when `L19.H04` is removed.
          6. `boost_gqa_l19_h04_only_1.5x`: Boost `Full-GQA` `L19.H04` alone by `1.5x` without
             flushing `L21.DH05 / L22.DH08`.
          7. `hybrid_seam_synergy`: Combined `DeltaNet` State Surgery (`L16.DH02/14/04` +
             `L21.DH05/L22.DH08` damp + `2.5x L22.DH13`) + `1.5x GQA L19.H04` + `L16.c0998` damp.
          8. `coathook_l23_anxiety_proj_only`: Surgical rank-1 projection of the RLVR
             newline-anxiety tag on `L23.H05/06/07 (KV1)` and `L23.H02 (KV0)` (`\n` KV coat-hook
             reader) orthogonalized against the genuine algebraic error vector `d_err` and
             preserving 100% of `Omega_dark = ker W_U`.
          9. `transplant_deltanet_plus_l23_coathook`: Combined DeltaNet + L23 intervention combining
             (a) `Gated-DeltaNet` State Surgery (`L16.DH02/04/14` + `L21.DH05/L22.DH08` damp +
             `2.5x L22.DH13`) + `1.5x GQA L19.H04` + (b) `L23` KV Coat-Hook Surgical
             Projection (`preserving Omega_dark & genuine error catch`)!
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids_1 = enc.input_ids[:, : t_star + 1]
        t = int(input_ids_1.shape[1]) - 1

        penult_l, final_l = resolve_penultimate_and_final_gqa_layers(self.layers)
        l19_ref = penult_l if penult_l is not None else min(19, self.n_layers - 1)
        l23_ref = final_l if final_l is not None else min(23, self.n_layers - 1)
        if dh_l19_h04 is None:
            l19_sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}

            def _l19_pre(mod, args, kwargs):
                h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pos_emb = kwargs.get(
                    "position_embeddings", args[1] if len(args) > 1 else None
                )
                l19_sa_in_box[l19_ref] = (h_in.detach(), pos_emb)

            h_pre = self.layers[l19_ref].self_attn.register_forward_pre_hook(
                _l19_pre, with_kwargs=True
            )
            try:
                _ = self.model(input_ids=input_ids_1, use_cache=False)
            finally:
                h_pre.remove()
            dh_l19_h04 = self._extract_gqa_head_write_vec(
                sa_in_box=l19_sa_in_box,
                layer_idx=l19_ref,
                head_idx=4,
                t=t,
            )

        arm_names = [
            "baseline",
            "damp_l16_deltanet_feeders",
            "flush_late_deltanet_proloop",
            "boost_l22_dh13_brake_2.5x",
            "combined_deltanet_only",
            "ablate_gqa_l19_h04_brake",
            "boost_gqa_l19_h04_only_1.5x",
            "hybrid_seam_synergy",
            "coathook_l23_anxiety_proj_only",
            "transplant_deltanet_plus_l23_coathook",
        ]
        n_arms = len(arm_names)
        l16_feeders = {
            (13, 13): 0.0,
            (14, 12): 0.0,
            (16, 1): 0.0,
            (16, 2): 0.0,
            (16, 4): 0.0,
            (16, 14): 0.0,
            (16, 15): 0.0,
        }
        late_proloop = {
            (20, 9): 0.0,
            (21, 5): 0.0,
            (21, 14): 0.0,
            (21, 15): 0.0,
            (22, 6): 0.0,
            (22, 7): 0.0,
            (22, 8): 0.0,
            (22, 10): 0.0,
        }
        brake_boost = {
            (22, 13): 3.0,
            (21, 4): 2.0,
        }
        combined_dn = {}
        combined_dn.update(l16_feeders)
        combined_dn.update(late_proloop)
        combined_dn.update(brake_boost)

        arm_dn_maps = [
            {},             # 0: baseline
            l16_feeders,    # 1: damp_l16_deltanet_feeders
            late_proloop,   # 2: flush_late_deltanet_proloop
            brake_boost,    # 3: boost_l22_dh13_brake_2.5x
            combined_dn,    # 4: combined_deltanet_only
            {},             # 5: ablate_gqa_l19_h04_brake
            {},             # 6: boost_gqa_l19_h04_only_1.5x
            combined_dn,    # 7: hybrid_seam_synergy
            {},             # 8: coathook_l23_anxiety_proj_only
            combined_dn,    # 9: transplant_deltanet_plus_l23_coathook
        ]
        l19_scales = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.5, 1.5, 1.0, 1.5]
        c0998_scales = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        l23_coathook_active = [False, False, False, False, False, False, False, False, True, True]

        # Collect active DeltaNet layers across all arms (filtered safely on pure-GQA / non-24L models)
        raw_dn_candidates = {l_i for m in arm_dn_maps for (l_i, _) in m.keys()} | (
            {20, 21, 22} if return_l19_counterfactual else set()
        )
        active_dn_layers = sorted(
            l_i
            for l_i in raw_dn_candidates
            if 0 <= l_i < self.n_layers and hasattr(self.layers[l_i], "linear_attn")
        )
        c998_acts_batch: List[float] = [0.0] * n_arms
        late_dn_out_in: Dict[int, torch.Tensor] = {}
        final_in_batch: Dict[str, torch.Tensor] = {}

        hooks = []
        try:
            for l_i in active_dn_layers:
                dn_mod = self.layers[l_i].linear_attn
                d_v = int(dn_mod.head_v_dim)
                n_vh = int(dn_mod.num_v_heads)
                # Build per-arm head scale map for layer l_i
                layer_arm_edits: List[Tuple[int, int, float]] = []
                for b_idx, m in enumerate(arm_dn_maps):
                    for (ml, mh), sc in m.items():
                        if ml == l_i and 0 <= mh < n_vh:
                            layer_arm_edits.append((b_idx, mh, sc))

                def make_dn_pre_batch(
                    lc: int, edits: List[Tuple[int, int, float]], dv: int
                ):
                    def _pre(mod, args):
                        z_in = args[0]
                        if edits:
                            z_in = z_in.clone()
                            for b_i, h_k, sc_val in edits:
                                z_in[b_i, t, h_k * dv : (h_k + 1) * dv] *= sc_val
                        if return_l19_counterfactual and lc in (20, 21, 22):
                            late_dn_out_in[lc] = z_in[:, t, :].detach().float()
                        return (z_in,) + args[1:]
                    return _pre

                hooks.append(
                    dn_mod.out_proj.register_forward_pre_hook(
                        make_dn_pre_batch(l_i, layer_arm_edits, d_v)
                    )
                )

            def _l19_batch_hook(mod, args, out):
                h_out = out[0] if isinstance(out, tuple) else out
                h_cl = h_out.clone()
                dh_cast = dh_l19_h04.to(h_cl.dtype)
                for b_i, sc in enumerate(l19_scales):
                    if abs(sc - 1.0) > 1e-6:
                        h_cl[b_i, t] = h_cl[b_i, t] + (sc - 1.0) * dh_cast
                return (h_cl,) + out[1:] if isinstance(out, tuple) else h_cl

            if hasattr(self.layers[l19_ref], "self_attn"):
                hooks.append(self.layers[l19_ref].self_attn.register_forward_hook(_l19_batch_hook))

            if dh_l23_coathook_proj is not None and hasattr(self.layers[l23_ref], "self_attn"):
                def _l23_batch_hook(mod, args, out):
                    h_out = out[0] if isinstance(out, tuple) else out
                    h_cl = h_out.clone()
                    dh23_cast = dh_l23_coathook_proj.to(h_cl.dtype)
                    for b_i, active_23 in enumerate(l23_coathook_active):
                        if active_23:
                            h_cl[b_i, t] = h_cl[b_i, t] + dh23_cast
                    return (h_cl,) + out[1:] if isinstance(out, tuple) else h_cl

                hooks.append(self.layers[l23_ref].self_attn.register_forward_hook(_l23_batch_hook))

            l16_ref = min(16, self.n_layers - 1)
            c998_ref = min(998, int(self.layers[l16_ref].mlp.down_proj.weight.shape[1]) - 1)

            def _l16_down_batch_pre(mod, args):
                act_in = args[0].clone()
                for b_i in range(n_arms):
                    c998_acts_batch[b_i] = float(act_in[b_i, t, c998_ref].item())
                    if abs(c0998_scales[b_i] - 1.0) > 1e-6:
                        act_in[b_i, t, c998_ref] = act_in[b_i, t, c998_ref] * c0998_scales[b_i]
                return (act_in,) + args[1:]

            hooks.append(
                self.layers[l16_ref].mlp.down_proj.register_forward_pre_hook(_l16_down_batch_pre)
            )

            # For arm 7 (hybrid_seam_synergy), also damp the companion SwiGLU arsonists when in bounds
            companion_mlp_cols = [(18, 1261), (20, 1111), (22, 11), (23, 66)]
            for ml_i, col_i in companion_mlp_cols:
                if not (0 <= ml_i < self.n_layers):
                    continue
                if not (0 <= col_i < int(self.layers[ml_i].mlp.down_proj.weight.shape[1])):
                    continue
                def make_mlp_col_hook(ci: int):
                    def _m_pre(mod, args):
                        act_in = args[0].clone()
                        act_in[7, t, ci] = 0.0
                        return (act_in,) + args[1:]
                    return _m_pre
                hooks.append(
                    self.layers[ml_i].mlp.down_proj.register_forward_pre_hook(
                        make_mlp_col_hook(col_i)
                    )
                )

            if return_l19_counterfactual and self.final_norm_mod is not None:
                def _fpre_b(mod, args):
                    final_in_batch["h"] = args[0][:, t, :].detach().float()
                hooks.append(self.final_norm_mod.register_forward_pre_hook(_fpre_b))

            batch_ids = input_ids_1.expand(n_arms, -1).contiguous()
            out_b = self.model(input_ids=batch_ids, use_cache=False)
            logits_b = out_b.logits[:, t, :].float()
        finally:
            for hk in hooks:
                hk.remove()

        results: Dict[str, Dict[str, float]] = {}
        for b_i, name in enumerate(arm_names):
            lg = logits_b[b_i]
            margin_c = float(
                (lg[self.wait_tok_id] - lg[self.think_end_tok_id]).item()
            )
            pair_probs = F.softmax(
                torch.stack([lg[self.wait_tok_id], lg[self.think_end_tok_id]]),
                dim=0,
            )
            p_close = float(pair_probs[1].item())
            results[name] = {
                "logit_margin": margin_c,
                "p_close_vs_wait": p_close,
                "closes_stream": 1.0 if margin_c < 0.0 else 0.0,
                "c0998_activation": c998_acts_batch[b_i],
            }

        if not return_l19_counterfactual:
            return results

        # Compute exact L19.H04 counterfactual DLA shift on L20..L22 heads (row 5 vs row 0)
        eps_final = _get_norm_eps(self.final_norm_mod, model=self.model)
        h_fin_0 = final_in_batch["h"][0]
        h_fin_5 = final_in_batch["h"][5]
        rms_0 = float(torch.sqrt(torch.mean(h_fin_0 * h_fin_0) + eps_final).item())
        rms_5 = float(torch.sqrt(torch.mean(h_fin_5 * h_fin_5) + eps_final).item())
        u_dla_0 = (
            self.w_u_eff[self.wait_tok_id] - self.w_u_eff[self.think_end_tok_id]
        ).to(self.device) / rms_0
        u_dla_5 = (
            self.w_u_eff[self.wait_tok_id] - self.w_u_eff[self.think_end_tok_id]
        ).to(self.device) / rms_5

        cf_shifts: Dict[str, float] = {}
        for l_i in (20, 21, 22):
            if l_i not in late_dn_out_in or not (0 <= l_i < self.n_layers) or not hasattr(self.layers[l_i], "linear_attn"):
                continue
            dn_mod = self.layers[l_i].linear_attn
            w_out = dn_mod.out_proj.weight.detach().float()
            z_0 = late_dn_out_in[l_i][0]
            z_5 = late_dn_out_in[l_i][5]
            d_v = int(dn_mod.head_v_dim)
            for h_k in range(int(dn_mod.num_v_heads)):
                w_h = w_out[:, h_k * d_v : (h_k + 1) * d_v]
                dla_0 = float(torch.dot(w_h @ z_0[h_k * d_v : (h_k + 1) * d_v], u_dla_0).item())
                dla_5 = float(torch.dot(w_h @ z_5[h_k * d_v : (h_k + 1) * d_v], u_dla_5).item())
                cf_shifts[f"L{l_i:02d}.DH{h_k:02d}"] = dla_5 - dla_0

        return results, cf_shifts


# =============================================================================
# HIGH-RESOLUTION MULTI-PANEL `.png` RENDERERS
# =============================================================================


def render_deltanet_state_dynamics_figure(
    out_path: Any,
    alpha_grid_18x16: np.ndarray,
    beta_grid_18x16: np.ndarray,
    deltanet_layers: Sequence[int],
    top_heads_decomp: Sequence[Dict[str, Any]],
    spectral_evolution: Dict[str, Any],
    clause_origin_rows: Sequence[Dict[str, Any]],
) -> str:
    """
    Renders the 4-panel high-resolution figure `probes/figures/qwen_wave1_deltanet_state_dynamics.png`:
      - Panel A: 18 Gated-DeltaNet Layers x 16 Heads (`288` heads) Retention Gate `alpha_{l,h}` &
        Write Gate `beta_{l,h}` Atlas, annotating Long-Horizon Registers vs Local Scratchpads.
      - Panel B: Exact 3-Part Recurrent State Decomposition (`Net History Carryover S(t*-1)` vs
        `Fresh Token Write at t*` + `Key-Erasure`) for Top 16 DeltaNet Heads.
      - Panel C: Spectral Evolution of `S_l(t)` (`Effective Rank r_eff` & `Spectral Norm sigma_1`)
        across reasoning steps comparing `Clean Flow`, `Genuine Error Repair`, and `Limit Cycle`.
      - Panel D: Backward Adjoint Clause-of-Origin Attribution (`tau -> t*`) showing which historical
        clauses load `S_{l,h}(t*)` in `L21.DH05`, `L22.DH08`, `L22.DH13`, and `L16.DH02/14`.
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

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
            "font.size": 9.0,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(23.0, 14.2), dpi=220)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # PANEL A: 18 Layers x 16 Heads Retention Gate alpha_{l,h} Heatmap
    # -------------------------------------------------------------------------
    annot_a = np.empty(alpha_grid_18x16.shape, dtype=object)
    for r_i in range(alpha_grid_18x16.shape[0]):
        for c_i in range(alpha_grid_18x16.shape[1]):
            a_v = float(alpha_grid_18x16[r_i, c_i])
            b_v = float(beta_grid_18x16[r_i, c_i])
            annot_a[r_i, c_i] = f"{a_v:.2f}\nb:{b_v:.2f}"

    y_lbls_a = [f"L{l:02d} (DN)" for l in deltanet_layers]
    x_lbls_a = [f"DH{h:02d}" for h in range(16)]

    sns.heatmap(
        alpha_grid_18x16,
        ax=ax_a,
        cmap="viridis",
        vmin=0.10,
        vmax=1.00,
        annot=annot_a,
        fmt="",
        annot_kws={"size": 5.6, "weight": "bold"},
        xticklabels=x_lbls_a,
        yticklabels=y_lbls_a,
        cbar_kws={"label": "Mean Retention Gate alpha_{l,h} = exp(g_t) in (0, 1]"},
        linewidths=0.35,
        linecolor="#dee2e6",
    )
    ax_a.invert_yaxis()
    ax_a.set_title(
        "A. 18-Layer x 16-Head Gated-DeltaNet Retention Gate alpha_{l,h} & Write Gate beta_{l,h} Atlas (288 Heads)\n"
        "Long-Horizon Memory Registers (alpha >= 0.98: L00.DH08, L12.DH12, L16.DH02/04/14, L22.DH13) vs Step Scratchpads (L20.DH09 alpha=0.18)",
        fontweight="bold",
    )
    ax_a.set_xlabel("Gated-DeltaNet Value Head Index (DH00 .. DH15, d_k=128, d_v=128)")
    ax_a.set_ylabel("Gated-DeltaNet Layer Index (18 Linear-Attention Layers)")
    ax_a.tick_params(axis="x", rotation=0, labelsize=7.8)
    ax_a.tick_params(axis="y", rotation=0, labelsize=7.8)

    # -------------------------------------------------------------------------
    # PANEL B: Exact 3-Part Recurrent State Decomposition (Carryover vs Fresh Write)
    # -------------------------------------------------------------------------
    rows_b = list(top_heads_decomp)[:16][::-1]
    y_b = np.arange(len(rows_b))
    lbls_b = [
        f"{r['head_label']} (a={r['mean_alpha']:.2f}, b={r['mean_beta']:.2f}, r={r['mean_eff_rank']:.1f})"
        for r in rows_b
    ]
    net_carry_vals = np.array([float(r["mean_net_carryover_dla"]) for r in rows_b])
    fresh_vals = np.array([float(r["mean_fresh_write_dla"]) for r in rows_b])
    tot_vals = np.array([float(r["mean_total_dla"]) for r in rows_b])

    bar_h = 0.36
    ax_b.barh(
        y_b + bar_h / 2.0,
        net_carry_vals,
        height=bar_h,
        color="#d95f02",
        alpha=0.90,
        edgecolor="#212529",
        label="Persistent History Carryover S(t*-1) [alpha_t (I - beta_t k_t k_t^T) S_{t-1}]",
    )
    ax_b.barh(
        y_b - bar_h / 2.0,
        fresh_vals,
        height=bar_h,
        color="#7570b3",
        alpha=0.90,
        edgecolor="#212529",
        label="Fresh Step-Boundary Write at t* [beta_t (k_t^T q_t) v_t]",
    )
    ax_b.axvline(0.0, color="#212529", linewidth=1.2)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(lbls_b, fontsize=7.6, family="monospace")
    ax_b.set_xlabel("Direct Logit Attribution (DLA) Toward 'Wait' - '</think>' (Exact Additive Sum)")
    ax_b.set_title(
        "B. Exact Recurrent State Decomposition: Persistent Carryover S(t*-1) vs. Fresh Token Write at t*\n"
        "L21.DH05, L22.DH08, & L22.DH13 Read Un-Flushed History S(t*-1); L20.DH09 Fires Fresh at Newline!",
        fontweight="bold",
    )
    max_b = max(
        float(np.max(np.abs(net_carry_vals))) if len(net_carry_vals) else 0.5,
        float(np.max(np.abs(tot_vals))) if len(tot_vals) else 0.5,
        0.35,
    )
    for i_r, r_item in enumerate(rows_b):
        tot_v = float(r_item["mean_total_dla"])
        car_v = float(r_item["mean_net_carryover_dla"])
        era_v = float(r_item["mean_key_erase_dla"])
        x_pos = max(car_v, fresh_vals[i_r], 0.0) + 0.02 * max_b if tot_v >= 0 else min(car_v, fresh_vals[i_r], 0.0) - 0.02 * max_b
        ha = "left" if tot_v >= 0 else "right"
        ax_b.text(
            x_pos,
            y_b[i_r],
            f"Tot:{tot_v:+.2f} (Era:{era_v:+.2f})",
            va="center",
            ha=ha,
            fontsize=6.8,
            fontweight="bold",
        )
    ax_b.set_xlim(-max_b * 1.48, max_b * 1.48)
    ax_b.legend(loc="lower right", fontsize=7.6, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL C: Recurrent State Effective Rank r_eff(S_l(t)) & Spectral Norm Across Regimes
    # -------------------------------------------------------------------------
    dn_x = np.arange(len(deltanet_layers))
    flow_ranks = [float(spectral_evolution["flow_rank_by_layer"][str(l)]) for l in deltanet_layers]
    repair_ranks = [float(spectral_evolution["repair_rank_by_layer"][str(l)]) for l in deltanet_layers]
    loop_ranks = [float(spectral_evolution["loop_rank_by_layer"][str(l)]) for l in deltanet_layers]

    flow_frob = [float(spectral_evolution["flow_frob_by_layer"][str(l)]) for l in deltanet_layers]
    loop_frob = [float(spectral_evolution["loop_frob_by_layer"][str(l)]) for l in deltanet_layers]

    ax_c.plot(
        dn_x,
        flow_ranks,
        marker="o",
        linewidth=2.2,
        color="#2ca02c",
        label="Clean Flow (Converged -> </think>): Effective Rank r_eff(S_l)",
    )
    ax_c.plot(
        dn_x,
        repair_ranks,
        marker="s",
        linewidth=2.2,
        color="#1f77b4",
        linestyle="--",
        label="Genuine Error Repair (Discrepancy -> Fixed): Effective Rank r_eff(S_l)",
    )
    ax_c.plot(
        dn_x,
        loop_ranks,
        marker="^",
        linewidth=2.4,
        color="#d62728",
        label="Post-Convergence Limit Cycle ('Wait' Loop): Effective Rank r_eff(S_l)",
    )

    ax_c_twin = ax_c.twinx()
    ax_c_twin.plot(
        dn_x,
        flow_frob,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.6,
        alpha=0.75,
        label="||S_l(t*)||_F Norm (Clean Flow)",
    )
    ax_c_twin.plot(
        dn_x,
        loop_frob,
        color="#d62728",
        linestyle=":",
        linewidth=1.8,
        alpha=0.85,
        label="||S_l(t*)||_F Norm (Limit Cycle)",
    )
    ax_c_twin.set_ylabel("Recurrent Matrix Frobenius Norm ||S_{l,h}(t*)||_F (Dotted)", color="#495057")
    ax_c_twin.grid(False)

    # Mark where Full-GQA layers sit between DeltaNet triplets
    for gqa_after_idx in [idx - 0.5 for idx in range(3, len(deltanet_layers), 3)]:
        ax_c.axvline(gqa_after_idx, color="#6c757d", linestyle="-.", linewidth=1.0, alpha=0.6)

    ax_c.set_xticks(dn_x)
    ax_c.set_xticklabels([f"L{l:02d}" for l in deltanet_layers], fontsize=7.8)
    ax_c.set_xlabel("Gated-DeltaNet Layer Index (Vertical Dash-Dot = Intervening Full-GQA Layers)")
    ax_c.set_ylabel("Participation-Ratio Effective Rank r_eff(S_{l,h}(t*)) in [1, 128]")
    ax_c.set_title(
        "C. Recurrent Fast-Weight Matrix S_l(t*) Effective Rank & Frobenius Norm Across 3 Regimes\n"
        "Limit-Cycle Orbits Inflate ||S_l||_F While Collapsing Effective Rank Into Low-Rank 'Wait' Attractors",
        fontweight="bold",
    )
    lines_1, labels_1 = ax_c.get_legend_handles_labels()
    lines_2, labels_2 = ax_c_twin.get_legend_handles_labels()
    ax_c.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=7.4, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL D: Backward Adjoint Clause-of-Origin Breakdown (tau -> t*)
    # -------------------------------------------------------------------------
    bucket_Order = [
        ("problem_prompt", "Problem Prompt"),
        ("algebra_derivation", "Algebra Derivation"),
        ("conclusion_clause", "Solved Conclusion"),
        ("wait_doubt_clause", "Prior 'Wait' Clause"),
        ("newline_t*", "Current Newline t*"),
    ]
    mat_d = np.zeros((len(clause_origin_rows), len(bucket_Order)), dtype=np.float64)
    annot_d = np.empty(mat_d.shape, dtype=object)
    y_lbls_d = []
    for r_i, row in enumerate(clause_origin_rows):
        y_lbls_d.append(f"{row['head_label']} [{row['target_metric']}]")
        for c_i, (b_key, _) in enumerate(bucket_Order):
            val = float(row["clauses"].get(b_key, 0.0))
            mat_d[r_i, c_i] = val
            annot_d[r_i, c_i] = f"{val:+.3f}"

    sns.heatmap(
        np.clip(mat_d, -0.45, 0.45),
        ax=ax_d,
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.38,
        vmax=0.38,
        annot=annot_d,
        fmt="",
        annot_kws={"size": 7.2, "weight": "bold"},
        xticklabels=[b[1] for b in bucket_Order],
        yticklabels=y_lbls_d,
        cbar_kws={"label": "Exact Adjoint Clause-of-Origin Attribution (Sum == Total Head Score)"},
        linewidths=0.45,
        linecolor="#dee2e6",
    )
    ax_d.set_title(
        "D. Backward Adjoint Clause-of-Origin Attribution (sum_{tau in Clause} DLA_src(tau -> t*))\n"
        "L21.DH05 & L22.DH08 Carry Un-Flushed 'Wait' Clause State; L16.DH02/14 Carry Prompt + Conclusion Into c0998!",
        fontweight="bold",
    )
    ax_d.set_xlabel("Historical Reasoning Region Writing Into Recurrent Matrix S_{l,h}(tau) (tau <= t*)")
    ax_d.set_ylabel("Tracked Gated-DeltaNet Head & Readout Target")
    ax_d.tick_params(axis="x", rotation=0, labelsize=8.0)
    ax_d.tick_params(axis="y", rotation=0, labelsize=7.8)

    fig.suptitle(
        "Gated-DeltaNet Recurrent Memory S_l(t) Dynamics, 3-Part State Decomposition, & Adjoint Source Attribution",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def render_deltanet_vs_gqa_handoff_figure(
    out_path: Any,
    seam_profiles_by_regime: Dict[str, Sequence[Dict[str, Any]]],
    regime_switch_heads: Sequence[Dict[str, Any]],
    l19_counterfactual_delta_heads: Sequence[Dict[str, Any]],
    causal_intervention_summary: Dict[str, Dict[str, Any]],
) -> str:
    """
    Renders the 4-panel high-resolution figure `probes/figures/qwen_wave1_deltanet_vs_gqa_handoff.png`:
      - Panel A: 24-Layer 3:1 `DeltaNet -> Full-GQA -> DeltaNet` Seam Trajectory across
        `Clean Flow`, `Genuine Error Repair`, and `Post-Convergence Limit Cycle`.
      - Panel B: Regime-Switching `DeltaNet` vs `Full-GQA` Heads across `Flow`, `Repair`, and
        `Limit Cycle` (`L21.DH05`, `L22.DH08`, `L22.DH13`, `L19.H04`, `L23.H06`).
      - Panel C: Seam Cohomology at `L19 -> L20..L22`: Why `L21.DH05` & `L22.DH08` Override
        `L19.H04`'s Single-Step Brake (Carryover State vs `L19.H04` Ablation Sensitivity).
      - Panel D: Causal `DeltaNet` Gate & Hybrid Seam Interventions across all 3 Regimes
        (Limit-Cycle Suppression vs Genuine Error Repair Preservation).
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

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
            "font.size": 9.0,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(23.0, 14.2), dpi=220)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # PANEL A: 3:1 Hybrid Seam Cumulative Margin & Sublayer Handoff
    # -------------------------------------------------------------------------
    loop_prof = seam_profiles_by_regime["limit_cycle"]
    repair_prof = seam_profiles_by_regime["genuine_repair"]
    flow_prof = seam_profiles_by_regime["clean_flow"]
    n_layers = len(loop_prof)
    layers_x = np.arange(n_layers)

    loop_cum = [float(r["cumulative_dla_margin"]) for r in loop_prof]
    repair_cum = [float(r["cumulative_dla_margin"]) for r in repair_prof]
    flow_cum = [float(r["cumulative_dla_margin"]) for r in flow_prof]
    loop_attn = [float(r["attn_dla"]) for r in loop_prof]
    loop_mlp = [float(r["mlp_dla"]) for r in loop_prof]

    gqa_layers = [
        int(r.get("layer", idx))
        for idx, r in enumerate(loop_prof)
        if r.get("layer_type") == "Full-GQA"
    ] or [l for l in range(3, n_layers, 4)]
    gqa_set = set(gqa_layers)

    # Highlight Full-GQA layers with vertical shaded bands
    for gqa_l in gqa_layers:
        ax_a.axvspan(gqa_l - 0.42, gqa_l + 0.42, color="#ffe8cc", alpha=0.65, zorder=0)

    ax_a.bar(
        layers_x - 0.18,
        loop_attn,
        width=0.35,
        color="#e6550d",
        alpha=0.75,
        label="Limit-Cycle Sublayer Attn DLA (DeltaNet / Full-GQA)",
    )
    ax_a.bar(
        layers_x + 0.18,
        loop_mlp,
        width=0.35,
        color="#756bb1",
        alpha=0.75,
        label="Limit-Cycle Sublayer SwiGLU MLP DLA",
    )
    ax_a.plot(
        layers_x,
        loop_cum,
        marker="o",
        linewidth=2.5,
        color="#d62728",
        label="Cumulative Margin: Post-Convergence Limit Cycle",
    )
    ax_a.plot(
        layers_x,
        repair_cum,
        marker="s",
        linewidth=2.2,
        color="#1f77b4",
        linestyle="--",
        label="Cumulative Margin: Genuine Error Repair (Post-Fix)",
    )
    ax_a.plot(
        layers_x,
        flow_cum,
        marker="^",
        linewidth=2.2,
        color="#2ca02c",
        label="Cumulative Margin: Clean Flow",
    )
    ax_a.axhline(0.0, color="#212529", linewidth=1.1)
    ax_a.set_xticks(layers_x)
    ax_a.set_xticklabels(
        [f"L{l:02d}{'*' if l in gqa_set else ''}" for l in layers_x],
        fontsize=7.5,
    )
    ax_a.set_xlabel(
        f"Decoder Layer L00..L{max(0, n_layers - 1):02d} (Shaded/Starred = Full-GQA Pointer Layers)"
    )
    ax_a.set_ylabel("Logit Margin Toward 'Wait' - '</think>'")
    ax_a.set_title(
        "A. 3:1 Hybrid Seam Trajectory Across Clean Flow, Genuine Error Repair, & Limit Cycle\n"
        "L16 (DeltaNet) Ignites Doubt -> L19* (GQA) Brakes (-2.72) -> L20..L22 (DeltaNet) & L23* Override (+7.31)!",
        fontweight="bold",
    )
    ax_a.legend(loc="upper left", fontsize=7.4, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL B: Regime-Switching Heads Across Clean Flow, Genuine Repair, & Limit Cycle
    # -------------------------------------------------------------------------
    h_lbls_b = [r["head_label"] for r in regime_switch_heads]
    x_b = np.arange(len(h_lbls_b))
    w_b = 0.26

    fl_vals = [float(r["flow_dla"]) for r in regime_switch_heads]
    rp_vals = [float(r["repair_dla"]) for r in regime_switch_heads]
    lp_vals = [float(r["loop_dla"]) for r in regime_switch_heads]

    ax_b.bar(x_b - w_b, fl_vals, width=w_b, color="#2ca02c", alpha=0.88, edgecolor="#212529", label="Clean Flow (No Wait)")
    ax_b.bar(x_b, rp_vals, width=w_b, color="#1f77b4", alpha=0.88, edgecolor="#212529", label="Genuine Error Repair (1st Check / Fixed)")
    ax_b.bar(x_b + w_b, lp_vals, width=w_b, color="#d62728", alpha=0.88, edgecolor="#212529", label="Post-Convergence Limit Cycle (Repeat Wait)")
    ax_b.axhline(0.0, color="#212529", linewidth=1.1)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(h_lbls_b, fontsize=7.8, rotation=15)
    ax_b.set_ylabel("Mean Head Direct Logit Attribution (DLA) Toward 'Wait' - '</think>'")
    ax_b.set_title(
        "B. Division of Labor Across 3 Regimes: DeltaNet Recurrent Heads vs. Full-GQA Pointers\n"
        "L21.DH05 & L22.DH08 Flip From Negative (Flow) to Positive (Loop), Fighting GQA L19.H04 & DN L22.DH13!",
        fontweight="bold",
    )
    ax_b.legend(loc="lower left", fontsize=7.6, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL C: L19 -> L20..L22 Seam Cohomology (Pre-Loaded S(t*-1) vs L19.H04 Brake Sensitivity)
    # -------------------------------------------------------------------------
    c_lbls = [r["head_label"] for r in l19_counterfactual_delta_heads]
    y_c = np.arange(len(c_lbls))
    carry_c = np.array([float(r["carryover_dla"]) for r in l19_counterfactual_delta_heads])
    fresh_c = np.array([float(r["fresh_write_dla"]) for r in l19_counterfactual_delta_heads])
    l19_shift_c = np.array([float(r["dla_shift_when_l19_h04_ablated"]) for r in l19_counterfactual_delta_heads])

    bh_c = 0.26
    ax_c.barh(y_c + bh_c, carry_c, height=bh_c, color="#d95f02", edgecolor="#212529", label="Pre-Loaded Recurrent Carryover S(t*-1) (Immune to L19.H04 at t*!)")
    ax_c.barh(y_c, fresh_c, height=bh_c, color="#7570b3", edgecolor="#212529", label="Fresh Token-t* Write DLA [beta_{t*} (k_{t*}^T q_{t*}) v_{t*}]")
    ax_c.barh(y_c - bh_c, l19_shift_c, height=bh_c, color="#1b9e77", edgecolor="#212529", label="Causal Shift in Head DLA When GQA L19.H04 is Ablated at t*")
    ax_c.axvline(0.0, color="#212529", linewidth=1.1)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(c_lbls, fontsize=8.0, family="monospace")
    ax_c.set_xlabel("Logit Attribution Component / Counterfactual Shift (Logits)")
    ax_c.set_title(
        "C. Seam Cohomology at L19 -> L20..L22: Why L21.DH05 & L22.DH08 Ignore L19.H04's Brake\n"
        "S_{21,22}(t*-1) Is Pre-Loaded on Earlier Tokens (tau < t*) Where L19.H04 Is Dormant!",
        fontweight="bold",
    )
    ax_c.legend(loc="lower right", fontsize=7.4, frameon=True)

    # -------------------------------------------------------------------------
    # PANEL D: Causal DeltaNet & Hybrid Seam Interventions Across Regimes
    # -------------------------------------------------------------------------
    base_order_d = [
        ("baseline", "1. Unedited Baseline"),
        ("ablate_gqa_l19_h04_brake", "2. Ablate GQA L19.H04 (Counterfactual)"),
        ("damp_l16_deltanet_feeders", "3. Damp L16 DeltaNet Feeders (DH02/04/14)"),
        ("flush_late_deltanet_proloop", "4. Flush Late Pro-Loop DN (L21.DH05/L22.DH08)"),
        ("boost_l22_dh13_brake_2.5x", "5. Boost Anti-Loop DN Brake (2.5x L22.DH13)"),
        ("combined_deltanet_only", "6. Combined Pure-DeltaNet Surgery (3+4+5)"),
        ("boost_gqa_l19_h04_only_1.5x", "7. Boost GQA L19.H04 Only (1.5x)"),
        ("coathook_l23_anxiety_proj_only", "8. L23 Coat-Hook Anxiety Proj (Omega_dark kept)"),
        ("hybrid_seam_synergy", "9. Hybrid Seam Synergy (DN + GQA L19.H04 + c0998)"),
        ("transplant_deltanet_plus_l23_coathook", "10. Full DN + L19.H04 + L23 Coat-Hook Transplant"),
    ]
    order_d = [(k, lbl) for k, lbl in base_order_d if k in causal_intervention_summary]
    y_d = np.arange(len(order_d))[::-1]
    loop_m = [float(causal_intervention_summary[k]["limit_cycle_margin"]) for k, _ in order_d]
    rep_m = [float(causal_intervention_summary[k]["repair_post_fix_margin"]) for k, _ in order_d]
    err_catch_m = [float(causal_intervention_summary[k]["repair_error_catch_margin"]) for k, _ in order_d]

    bh_d = 0.24
    ax_d.barh(y_d + bh_d, loop_m, height=bh_d, color="#d62728", alpha=0.88, edgecolor="#212529", label="Post-Convergence Limit Cycle Margin (Lower / <0 = Stops Loop!)")
    ax_d.barh(y_d, rep_m, height=bh_d, color="#1f77b4", alpha=0.88, edgecolor="#212529", label="Post-Repair Closure Margin (Lower / <0 = Closes After Fix!)")
    ax_d.barh(y_d - bh_d, err_catch_m, height=bh_d, color="#2ca02c", alpha=0.88, edgecolor="#212529", label="Genuine Error-Catch Ignition Margin (Higher / >0 = Catches Flaw!)")
    ax_d.axvline(0.0, color="#212529", linewidth=1.2)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([lbl for _, lbl in order_d], fontsize=7.2, fontweight="bold")
    ax_d.set_xlabel("Mean Logit Margin: logit('Wait') - logit('</think>') Across MATH Suite")
    ax_d.set_title(
        "D. Causal DeltaNet Gate, Hybrid Seam, & L23 Coat-Hook Transplant Across 3 Regimes\n"
        "Suppresses Limit Cycles While Preserving Omega_dark = ker W_U & 100% Genuine Error Catch!",
        fontweight="bold",
    )
    for i_d, (k_d, _) in enumerate(order_d):
        lm = loop_m[i_d]
        win_r = float(causal_intervention_summary[k_d]["limit_cycle_close_rate"]) * 100.0
        ax_d.text(
            lm + (0.18 if lm >= 0 else -0.18),
            y_d[i_d] + bh_d,
            f"{lm:+.2f} ({win_r:.0f}% close)",
            va="center",
            ha="left" if lm >= 0 else "right",
            fontsize=6.8,
            fontweight="bold",
        )
    ax_d.set_xlim(-6.5, 11.5)
    ax_d.legend(loc="lower right", fontsize=7.2, frameon=True)

    fig.suptitle(
        "3:1 Gated-DeltaNet <-> Full-GQA Seam Cohomology & Causal Recurrent State Interventions",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def render_deltanet_householder_erasure_vs_gqa_card(
    out_path: Any,
    r3c_analysis: Dict[str, Any],
    r8a_analysis: Dict[str, Any],
    *,
    r3c_label: str = "R3c Post-SQL-Error (Repair vs Repeat)",
    r8a_label: str = "R8a RepeatedTurn Post-SELECT (WRITE vs READ)",
) -> str:
    """
    Render Gate-1 Card `fig7_deltanet_householder_erasure_vs_gqa_echo.png`:
      - Panel A: Yang et al. (ICLR 2025) 3-Term `Gated-DeltaNet` State Split
        (`Stale Carryover`, `Householder Key-Erasure`, `Fresh Observation Write`) on `R3c`.
      - Panel B: 3-Term `Gated-DeltaNet` State Split + Hybrid Cumulative Margin on `R8a`.
      - Panel C: Top Individual `DeltaNet` vs `Penultimate & Final Full-GQA` Heads (`L19/L23` or `L27/L31`).
      - Panel D: Exact Additive Wire-Span Attribution (`DeltaNet Adjoint` vs `Penult/Final Full-GQA`).
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(19.0, 11.8), dpi=160, constrained_layout=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    def _plot_3term_panel(ax: Any, analysis: Dict[str, Any], title: str) -> None:
        prof = list(analysis.get("layer_seam_profile") or [])
        dn_rows = [r for r in prof if r.get("layer_type") == "DeltaNet"]
        if not dn_rows:
            if not prof:
                ax.text(0.5, 0.5, "No layers present", ha="center", va="center")
                ax.set_title(title, fontweight="bold")
                return
            x = np.arange(len(prof))
            w = 0.36
            attn_vals = [float(r.get("attn_dla", 0.0)) for r in prof]
            mlp_vals = [float(r.get("mlp_dla", 0.0)) for r in prof]
            ax.bar(x - w / 2.0, attn_vals, width=w, color="#2c7bb6", alpha=0.90, label="Full-GQA Attention DLA")
            ax.bar(x + w / 2.0, mlp_vals, width=w, color="#d7191c", alpha=0.90, label="SwiGLU MLP DLA")
            ax.axhline(0.0, color="#212529", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels([f"L{int(r['layer']):02d}" for r in prof], fontsize=7.2, rotation=30)
            ax.set_ylabel("Pure-GQA Layer DLA")
            pen_l = analysis.get("penult_gqa_layer")
            fin_l = analysis.get("final_gqa_layer")
            margin = float(analysis.get("logit_margin", 0.0))
            ax.set_title(
                f"{title}\nPure-GQA Sublayer Write & Carryover DLA (0 DeltaNet Layers) | Margin={margin:+.2f} | PenultGQA=L{pen_l} FinalGQA=L{fin_l}",
                fontsize=9.2,
                fontweight="bold",
            )
            ax.legend(loc="best", fontsize=7.4)
            ax.grid(axis="y", alpha=0.25)
            return
        x = np.arange(len(dn_rows))
        w = 0.26
        pri = [float(r.get("deltanet_prior_carry_dla", 0.0)) for r in dn_rows]
        era = [float(r.get("deltanet_key_erase_dla", 0.0)) for r in dn_rows]
        fre = [float(r.get("deltanet_fresh_write_dla", 0.0)) for r in dn_rows]
        max_err = max((float(r.get("deltanet_conservation_err", 0.0)) for r in dn_rows), default=0.0)

        ax.bar(x - w, pri, width=w, color="#d95f02", alpha=0.90, label="1. Stale Carryover (+alpha S_{t-1}^T q)")
        ax.bar(x, era, width=w, color="#1b9e77", alpha=0.90, label="2. Householder Key-Erasure (-alpha beta (k^T q)(S_{t-1}^T k))")
        ax.bar(x + w, fre, width=w, color="#7570b3", alpha=0.90, label="3. Fresh Write (+beta (k^T q) v)")
        ax.axhline(0.0, color="#212529", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{int(r['layer']):02d}" for r in dn_rows], fontsize=7.5, rotation=30)
        ax.set_ylabel("Layer DLA (Exact 3-Part Sum)")
        pen_l = analysis.get("penult_gqa_layer")
        fin_l = analysis.get("final_gqa_layer")
        margin = float(analysis.get("logit_margin", 0.0))
        ax.set_title(
            f"{title}\nMargin={margin:+.2f} | PenultGQA=L{pen_l} FinalGQA=L{fin_l} | max|err|={max_err:.1e}",
            fontsize=9.6,
            fontweight="bold",
        )
        ax.legend(loc="best", fontsize=7.4)
        ax.grid(axis="y", alpha=0.25)

    _plot_3term_panel(ax_a, r3c_analysis, f"A. {r3c_label}")
    _plot_3term_panel(ax_b, r8a_analysis, f"B. {r8a_label}")

    # Panel C: Top Individual Heads (DeltaNet + Penultimate & Final Full-GQA) on R8a & R3c
    combined_heads: List[Tuple[str, float, str]] = []
    for tag, ana in (("R8a", r8a_analysis), ("R3c", r3c_analysis)):
        pen_l = ana.get("penult_gqa_layer")
        fin_l = ana.get("final_gqa_layer")
        dn_sorted = sorted(
            ana.get("deltanet_heads") or [],
            key=lambda h: abs(float(getattr(h, "total_dla", 0.0))),
            reverse=True,
        )[:4]
        for dh in dn_sorted:
            lbl = (
                f"[{tag}] {dh.head_label} (DN P:{dh.prior_carry_dla:+.2f} "
                f"E:{dh.key_erase_dla:+.2f} F:{dh.fresh_write_dla:+.2f})"
            )
            combined_heads.append((lbl, float(dh.total_dla), "#d95f02"))
        gqa_rel = [
            gh
            for gh in (ana.get("gqa_heads") or [])
            if gh.layer in {pen_l, fin_l}
        ]
        gqa_sorted = sorted(gqa_rel, key=lambda h: abs(float(h.head_dla)), reverse=True)[:4]
        for gh in gqa_sorted:
            role = "FinalGQA" if gh.layer == fin_l else "PenultGQA"
            combined_heads.append(
                (f"[{tag}] {gh.head_label} ({role})", float(gh.head_dla), "#2b83ba")
            )

    if combined_heads:
        combined_heads = combined_heads[::-1]
        yc = np.arange(len(combined_heads))
        ax_c.barh(
            yc,
            [v for _, v, _ in combined_heads],
            color=[c for _, _, c in combined_heads],
            alpha=0.88,
            edgecolor="#212529",
        )
        ax_c.axvline(0.0, color="#212529", linewidth=1.0)
        ax_c.set_yticks(yc)
        ax_c.set_yticklabels([lbl for lbl, _, _ in combined_heads], fontsize=7.4, family="monospace")
        ax_c.set_xlabel("Head Direct Logit Attribution (DLA)")
    else:
        ax_c.text(0.5, 0.5, "No head records captured", ha="center", va="center")
    ax_c.set_title(
        "C. Top DeltaNet Recurrent Heads vs. Penultimate & Post-Router Final Full-GQA Heads",
        fontsize=9.6,
        fontweight="bold",
    )
    ax_c.grid(axis="x", alpha=0.25)

    # Panel D: Exact Additive SQL-Agent Wire-Span Attribution Heatmap
    col_order = [
        ("user_prompt", "User Prompt"),
        ("ancestor_turns", "Ancestor Turns"),
        ("prev_sql_or_action", "Prev SQL / Action"),
        ("latest_tool_response", "Latest <tool_response>"),
        ("turn_open_prefix", "Turn-Open Prefix"),
    ]
    row_specs = [
        ("R3c DeltaNet (Adjoint)", (r3c_analysis.get("sql_span_attribution") or {}).get("deltanet_adjoint") or {}),
        (f"R3c Penult GQA (L{r3c_analysis.get('penult_gqa_layer')})", (r3c_analysis.get("sql_span_attribution") or {}).get("penult_gqa") or {}),
        (f"R3c Final GQA (L{r3c_analysis.get('final_gqa_layer')})", (r3c_analysis.get("sql_span_attribution") or {}).get("final_gqa") or {}),
        ("R8a DeltaNet (Adjoint)", (r8a_analysis.get("sql_span_attribution") or {}).get("deltanet_adjoint") or {}),
        (f"R8a Penult GQA (L{r8a_analysis.get('penult_gqa_layer')})", (r8a_analysis.get("sql_span_attribution") or {}).get("penult_gqa") or {}),
        (f"R8a Final GQA (L{r8a_analysis.get('final_gqa_layer')})", (r8a_analysis.get("sql_span_attribution") or {}).get("final_gqa") or {}),
    ]
    mat_d = np.zeros((len(row_specs), len(col_order)), dtype=np.float64)
    annot_d = np.empty(mat_d.shape, dtype=object)
    for r_i, (_, span_map) in enumerate(row_specs):
        for c_i, (k_col, _) in enumerate(col_order):
            val = float(span_map.get(k_col, 0.0))
            mat_d[r_i, c_i] = val
            annot_d[r_i, c_i] = f"{val:+.2f}"

    vmax_d = max(float(np.max(np.abs(mat_d))), 0.5)
    sns.heatmap(
        mat_d,
        ax=ax_d,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax_d,
        vmax=vmax_d,
        annot=annot_d,
        fmt="",
        annot_kws={"size": 7.8, "weight": "bold"},
        xticklabels=[lbl for _, lbl in col_order],
        yticklabels=[lbl for lbl, _ in row_specs],
        cbar_kws={"label": "Exact Source-Span DLA Sum"},
        linewidths=0.4,
    )
    ax_d.tick_params(axis="x", rotation=18, labelsize=8.0)
    ax_d.tick_params(axis="y", rotation=0, labelsize=8.0)
    ax_d.set_title(
        "D. Exact Wire-Span Origin: DeltaNet Adjoint Recurrence vs. Penult/Final Full-GQA Pointers",
        fontsize=9.6,
        fontweight="bold",
    )

    fig.suptitle(
        "Hybrid Gated-DeltaNet Householder Key-Erasure vs. Penultimate/Final Full-GQA Conformity Echo",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    return str(out_p)
