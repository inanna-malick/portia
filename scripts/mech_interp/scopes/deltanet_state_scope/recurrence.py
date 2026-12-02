"""FP32 recurrent state, clause partitions and GQA head writes."""
from __future__ import annotations

from .. import deltanet_state_scope as _pkg

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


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
    inv_norm = _pkg.torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


@torch.no_grad()
def project_deltanet_qkv_gates(
    dn_mod: nn.Module,
    x_dn_in: torch.Tensor,
    t_star: Optional[int] = None,
) -> Dict[str, Any]:
    """Project `x_dn_in` (`[1, seq_len, d_model]`) through canonical `Gated-DeltaNet` QKV + Conv1d + gates."""
    seq_len = int(x_dn_in.shape[1])
    t_lim = seq_len - 1 if t_star is None else max(0, min(int(t_star), seq_len - 1))
    x_slice = x_dn_in[:, : t_lim + 1, :].to(dtype=dn_mod.in_proj_qkv.weight.dtype)
    T = t_lim + 1

    n_v_heads = int(dn_mod.num_v_heads)
    n_k_heads = int(dn_mod.num_k_heads)
    d_k = int(dn_mod.head_k_dim)
    d_v = int(dn_mod.head_v_dim)
    key_dim = n_k_heads * d_k
    val_dim = n_v_heads * d_v

    mixed_qkv = dn_mod.in_proj_qkv(x_slice).transpose(1, 2)
    conv_w = dn_mod.conv1d.weight.squeeze(1)
    conv_pad = int(conv_w.shape[-1]) - 1
    conv_out = _pkg.F.conv1d(
        mixed_qkv.to(conv_w.dtype),
        weight=conv_w.unsqueeze(1),
        bias=dn_mod.conv1d.bias,
        padding=conv_pad,
        groups=int(dn_mod.conv_dim),
    )[:, :, :T]
    conv_out = _pkg.F.silu(conv_out).to(x_slice.dtype).transpose(1, 2)

    q_raw, k_raw, v_raw = _pkg.torch.split(conv_out, [key_dim, key_dim, val_dim], dim=-1)
    q = q_raw.reshape(1, T, n_k_heads, d_k)
    k = k_raw.reshape(1, T, n_k_heads, d_k)
    v = v_raw.reshape(1, T, n_v_heads, d_v)
    if n_v_heads // n_k_heads > 1:
        rep = n_v_heads // n_k_heads
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    z = dn_mod.in_proj_z(x_slice).reshape(1, T, n_v_heads, d_v).float()
    b = dn_mod.in_proj_b(x_slice).float()
    a = dn_mod.in_proj_a(x_slice).float()
    beta = _pkg.torch.sigmoid(b)[0]
    g = (
        -dn_mod.A_log.float().exp().unsqueeze(0)
        * _pkg.F.softplus(a[0] + dn_mod.dt_bias.float().unsqueeze(0))
    )
    alpha = _pkg.torch.exp(g)
    q_f = _pkg._l2norm_fp32(q[0].float(), dim=-1, eps=1e-6) / (d_k**0.5)
    k_f = _pkg._l2norm_fp32(k[0].float(), dim=-1, eps=1e-6)
    v_f = v[0].float()
    return {
        "T": T, "t_lim": t_lim, "n_v_heads": n_v_heads, "d_k": d_k, "d_v": d_v,
        "q_f": q_f, "k_f": k_f, "v_f": v_f, "z": z, "g": g, "alpha": alpha, "beta": beta,
    }


@torch.no_grad()
def step_deltanet_recurrence_state(
    S: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    alpha_t: torch.Tensor,
    beta_t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advance `S` (`[H, d_k, d_v]`) by one step and return `(S_next, beta_t * S_{t-1}^T k_t)`."""
    raw_kv_prev = _pkg.torch.einsum("hkd,hk->hd", S, k_t)
    erasure_vec = raw_kv_prev * beta_t[:, None]
    S_decayed = S * alpha_t[:, None, None]
    kv_mem = raw_kv_prev * alpha_t[:, None]
    delta = (v_t - kv_mem) * beta_t[:, None]
    S_next = S_decayed + _pkg.torch.einsum("hk,hd->hkd", k_t, delta)
    return S_next, erasure_vec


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
    token_ids: Optional[Sequence[int]] = None,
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
        if token_ids is not None:
            # The framing markers are ASCII. Locate them in this exact token partition.
            lo, hi = 0, seq_len
            while lo < hi:
                mid = (lo + hi) // 2
                if len(tokenizer.decode(token_ids[:mid])) < char_pos:
                    lo = mid + 1
                else:
                    hi = mid
            return lo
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


class _DeltaNetRecurrence:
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
        self.layers = _pkg._get_layers(model)
        self.n_layers = len(self.layers)
        lm = _pkg._unwrap_language_model(model)
        lm_cfg = _pkg._resolve_language_config(model)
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
        self.w_u, self.gamma_final = _pkg._get_unembedding_and_final_norm(model)
        self.w_u_eff = (self.w_u * self.gamma_final.unsqueeze(0)).to(self.device)

        self.head_analyzer = _pkg.HeadAndPatchscopeAnalyzer(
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
        evals_wu, evecs_wu = _pkg.torch.linalg.eigh(gram_wu)
        idx_desc = _pkg.torch.argsort(evals_wu, descending=True)
        self.wu_sigma = _pkg.torch.sqrt(_pkg.torch.clamp(evals_wu[idx_desc], min=0.0))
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
        lex_vecs = _pkg.torch.stack([wu_f[tid] for tid in safe_ids], dim=1)
        q_lex, _ = _pkg.torch.linalg.qr(lex_vecs)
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
        proj = _pkg.project_deltanet_qkv_gates(dn_mod, x_dn_in, t_star=t_star)
        T = int(proj["T"])
        t_lim = int(proj["t_lim"])
        n_v_heads = int(proj["n_v_heads"])
        d_k = int(proj["d_k"])
        d_v = int(proj["d_v"])
        q_f = proj["q_f"]
        k_f = proj["k_f"]
        v_f = proj["v_f"]
        z = proj["z"]
        g = proj["g"]
        alpha = proj["alpha"]
        beta = proj["beta"]

        # 2. Forward recurrent state loop t = 0 .. t_lim
        S = _pkg.torch.zeros((n_v_heads, d_k, d_v), dtype=_pkg.torch.float32, device=self.device)
        S_prev_at_t_star = _pkg.torch.zeros_like(S)

        ckpt_set = set(checkpoint_positions or [])
        tracked_set = set(tracked_heads_for_spectrum or range(n_v_heads))
        checkpoint_spectra: Dict[int, Dict[str, Any]] = {}

        for t_i in range(T):
            if t_i == t_lim:
                S_prev_at_t_star.copy_(S)

            S, _ = _pkg.step_deltanet_recurrence_state(
                S, k_f[t_i], v_f[t_i], alpha[t_i], beta[t_i]
            )

            if t_i in ckpt_set:
                # Compute effective rank & Frobenius norm at this step checkpoint
                # r_eff(S_h) = ||S_h||_F^4 / ||S_h^T S_h||_F^2
                frob_sq = (S * S).sum(dim=(-2, -1))  # [H]
                gram = _pkg.torch.matmul(S.transpose(-1, -2), S)  # [H, d_v, d_v]
                gram_frob_sq = (gram * gram).sum(dim=(-2, -1))  # [H]
                r_eff_vec = (frob_sq * frob_sq) / (gram_frob_sq + 1e-12)
                frob_vec = _pkg.torch.sqrt(frob_sq + 1e-12)
                # Spectral norm sigma_1 for tracked heads
                sig1_map: Dict[int, float] = {}
                for h_tr in tracked_set:
                    s_vals = _pkg.torch.linalg.svdvals(S[h_tr])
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
        o_prior = alpha_star[:, None] * _pkg.torch.einsum("hkd,hk->hd", S_prev_at_t_star, q_star)
        # Component 2: Householder key-erasure readout: o_erase = -alpha_{t*} * beta_{t*} * (k_{t*}^T q_{t*}) * (S(t*-1)^T k_{t*})
        kq_dot = (k_star * q_star).sum(dim=-1)  # [H]
        kv_mem_star = _pkg.torch.einsum("hkd,hk->hd", S_prev_at_t_star, k_star)  # [H, d_v]
        o_erase = -(alpha_star * beta_star * kq_dot)[:, None] * kv_mem_star
        # Component 3: Fresh step-t* write readout: o_fresh = beta_{t*} * (k_{t*}^T q_{t*}) * v_{t*}
        o_fresh = (beta_star * kq_dot)[:, None] * v_star

        o_total = _pkg.torch.einsum("hkd,hk->hd", S, q_star)  # [H, d_v]

        # Exact Qwen3_5RMSNormGated scaling at t*:
        # norm(o, z) = o * rsqrt(mean(o^2) + eps) * norm_weight * silu(z)
        norm_mod = dn_mod.norm
        eps = float(getattr(norm_mod, "variance_epsilon", 1e-6))
        norm_w = norm_mod.weight.detach().float().to(self.device)  # [d_v]
        var_o = o_total.pow(2).mean(dim=-1, keepdim=True)  # [H, 1]
        inv_rms = _pkg.torch.rsqrt(var_o + eps)  # [H, 1]
        gate_silu = _pkg.F.silu(z_star)  # [H, d_v]
        # Effective per-coordinate multiplier on o_total[h, :]:
        scale_mult = inv_rms * norm_w.unsqueeze(0) * gate_silu  # [H, d_v]

        w_out = dn_mod.out_proj.weight.detach().float().to(self.device)  # [d_model, H * d_v]

        # 4. Exact Backward Adjoint Source-Token Attribution (tau = t_lim .. 0)
        # For each head h, effective linear readout functional on o_{l,h}(t*) toward u_dla is:
        #   r_dla[h] = scale_mult[h] * (W_out_h^T @ u_dla) in R^{d_v}
        w_out_heads = w_out.view(self.d_model, n_v_heads, d_v).permute(1, 0, 2)  # [H, d_model, d_v]
        r_dla = scale_mult * _pkg.torch.einsum("hmd,m->hd", w_out_heads, u_dla)  # [H, d_v]
        rec_cap = receptor_layer if receptor_layer is not None else 16
        if u_rec_c0998 is not None and layer_idx <= rec_cap:
            r_rec = scale_mult * _pkg.torch.einsum("hmd,m->hd", w_out_heads, u_rec_c0998)
        else:
            r_rec = _pkg.torch.zeros_like(r_dla)

        # Precompute v_f projected onto r_dla and r_rec for every token tau in 0..t_lim:
        v_dot_rdla = (v_f * r_dla.unsqueeze(0)).sum(dim=-1)  # [T, H]
        v_dot_rrec = (v_f * r_rec.unsqueeze(0)).sum(dim=-1)  # [T, H]

        dla_src_matrix = _pkg.torch.zeros((T, n_v_heads), dtype=_pkg.torch.float32, device=self.device)
        rec_src_matrix = _pkg.torch.zeros((T, n_v_heads), dtype=_pkg.torch.float32, device=self.device)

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
        gram_star = _pkg.torch.matmul(S.transpose(-1, -2), S)
        gram_frob_sq_star = (gram_star * gram_star).sum(dim=(-2, -1))
        r_eff_star = (frob_sq_star * frob_sq_star) / (gram_frob_sq_star + 1e-12)
        frob_star = _pkg.torch.sqrt(frob_sq_star + 1e-12)
        # Fast batched power iteration on gram_star [H, d_v, d_v] for spectral norm sigma_1(S)
        v_pow = S.mean(dim=-2) + 1e-4  # [H, d_v]
        v_pow = v_pow / (_pkg.torch.linalg.norm(v_pow, dim=-1, keepdim=True) + 1e-12)
        for _ in range(8):
            v_pow = _pkg.torch.einsum("hde,he->hd", gram_star, v_pow)
            v_pow = v_pow / (_pkg.torch.linalg.norm(v_pow, dim=-1, keepdim=True) + 1e-12)
        rayleigh = _pkg.torch.einsum("hd,hde,he->h", v_pow, gram_star, v_pow)
        sigma1_star = _pkg.torch.sqrt(_pkg.torch.clamp(rayleigh, min=0.0))

        # Classify tokens into 5 reasoning clause buckets for regional DLA aggregation
        token_buckets = [
            _pkg._classify_token_clause_bucket(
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
        is_boundary_mask = _pkg.torch.tensor(
            [
                ("\\n" in decoded_tokens[tau]) or ("." in decoded_tokens[tau])
                for tau in range(T)
            ],
            dtype=_pkg.torch.bool,
            device=self.device,
        )

        head_records: List[DeltaNetHeadDecompositionRecord] = []
        for h in range(n_v_heads):
            tot_dla = float(_pkg.torch.dot(o_total[h], r_dla[h]).item())
            pri_dla = float(_pkg.torch.dot(o_prior[h], r_dla[h]).item())
            era_dla = float(_pkg.torch.dot(o_erase[h], r_dla[h]).item())
            net_car_dla = pri_dla + era_dla
            fre_dla = float(_pkg.torch.dot(o_fresh[h], r_dla[h]).item())
            cons_err = abs(tot_dla - (net_car_dla + fre_dla))

            adj_sum = float(dla_src_matrix[:, h].sum().item())
            adj_err = abs(tot_dla - adj_sum)

            rec_tot = float(_pkg.torch.dot(o_total[h], r_rec[h]).item())
            rec_car = float(_pkg.torch.dot(o_prior[h] + o_erase[h], r_rec[h]).item())
            rec_fre = float(_pkg.torch.dot(o_fresh[h], r_rec[h]).item())

            g_h_star = float(g[t_lim, h].item())
            hl_toks = float(_pkg.np.log(2.0) / max(-g_h_star, 1e-4))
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
                _pkg.DeltaNetHeadDecompositionRecord(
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
            return _pkg.torch.zeros(self.d_model, device=self.device, dtype=_pkg.torch.float32)
        sa = self.layers[layer_idx].self_attn
        x_in, pos_emb = sa_in_box[layer_idx]
        cfg = _pkg._resolve_language_config(self.model)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
        h_clamped = max(0, min(int(head_idx), n_heads - 1))

        gqa_layer = _pkg.reconstruct_gqa_layer_head_writes(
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
