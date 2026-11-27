"""Split-LSE attention and one-token convolution kernels."""
from __future__ import annotations

import torch
import torch.nn as nn

from .. import radix_siblings as _pkg


DEFAULT_TOK_END_MESSAGE: int = 200_010
DEFAULT_TOK_MODEL_END_SAMPLING: int = 200_006


def combine_split_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    sink_logit: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Associatively combine two `(O, LSE)` attention branches (plus optional zero-value `sink_logit`) in `fp32`.

    Inputs:
    - `out_a`, `out_b`: `[B, H_q, Q, d_h]` (`fp32`)
    - `lse_a`, `lse_b`: `[B, H_q, Q, 1]` (`fp32`, `-inf` when branch is empty)
    - `sink_logit`: optional `[B, H_q, Q, 1]` (`fp32`)

    Returns `(out_merged, lse_merged)` in `fp32` with `0` NaNs even when one or both branches have `LSE == -inf`.
    """
    m = _pkg.torch.maximum(lse_a, lse_b)
    if sink_logit is not None:
        m = _pkg.torch.maximum(m, sink_logit)

    has_finite = _pkg.torch.isfinite(m)
    m_safe = _pkg.torch.where(has_finite, m, _pkg.torch.zeros_like(m))

    w_a = _pkg.torch.where(_pkg.torch.isfinite(lse_a), _pkg.torch.exp(lse_a - m_safe), _pkg.torch.zeros_like(lse_a))
    w_b = _pkg.torch.where(_pkg.torch.isfinite(lse_b), _pkg.torch.exp(lse_b - m_safe), _pkg.torch.zeros_like(lse_b))
    w_sink = (
        _pkg.torch.where(_pkg.torch.isfinite(sink_logit), _pkg.torch.exp(sink_logit - m_safe), _pkg.torch.zeros_like(sink_logit))
        if sink_logit is not None
        else _pkg.torch.zeros_like(w_a)
    )

    denom = w_a + w_b + w_sink
    valid_denom = denom > 0.0
    denom_safe = denom.clamp_min(1e-30)

    out_merged = _pkg.torch.where(
        valid_denom,
        (w_a * out_a + w_b * out_b) / denom_safe,
        _pkg.torch.zeros_like(out_a),
    )
    lse_merged = _pkg.torch.where(
        valid_denom,
        m_safe + _pkg.torch.log(denom_safe),
        _pkg.torch.full_like(m, float("-inf")),
    )
    return out_merged, lse_merged


def _attention_segment_out_and_lse_grouped_gqa(
    q_by_kv: torch.Tensor,
    k_seg_1hld: torch.Tensor,
    v_seg_1hld: torch.Tensor,
    *,
    bias_grouped: torch.Tensor | None,
    scaling: float,
    b_act: int,
    h_kv: int,
    groups: int,
    d_h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(out: [B_act, H_q, 1, d_h], lse: [B_act, H_q, 1, 1])` over `[1, H_kv, L_seg, d_h]` shared prefix KV.

    `q_by_kv` has shape `[1, H_kv, B_act * G, d_h]` so a single batched GEMM reads `k_seg_1hld` and `v_seg_1hld`
    once across all `B_act` siblings (`0` `repeat_interleave`, `0` `K x` copies).
    """
    h_q = h_kv * groups
    seg_len = int(k_seg_1hld.shape[2])
    if seg_len <= 0:
        dev = q_by_kv.device
        return (
            _pkg.torch.zeros((b_act, h_q, 1, d_h), dtype=_pkg.torch.float32, device=dev),
            _pkg.torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=_pkg.torch.float32, device=dev),
        )

    scores = _pkg.torch.matmul(q_by_kv, k_seg_1hld.float().transpose(-2, -1)) * scaling
    if bias_grouped is not None:
        scores = scores + bias_grouped

    s_max = scores.amax(dim=-1, keepdim=True)
    finite_max = _pkg.torch.isfinite(s_max)
    s_max_safe = _pkg.torch.where(finite_max, s_max, _pkg.torch.zeros_like(s_max))
    exp_s = _pkg.torch.where(_pkg.torch.isfinite(scores), _pkg.torch.exp(scores - s_max_safe), _pkg.torch.zeros_like(scores))
    sum_exp = exp_s.sum(dim=-1, keepdim=True)
    valid = sum_exp > 0.0
    sum_safe = sum_exp.clamp_min(1e-30)

    probs = _pkg.torch.where(valid, exp_s / sum_safe, _pkg.torch.zeros_like(exp_s))
    out_grp = _pkg.torch.matmul(probs, v_seg_1hld.float())  # [1, H_kv, B_act * G, d_h]
    lse_grp = _pkg.torch.where(valid, s_max_safe + _pkg.torch.log(sum_safe), _pkg.torch.full_like(s_max, float("-inf")))

    out_bhsd = out_grp.reshape(h_kv, b_act, groups, d_h).permute(1, 0, 2, 3).reshape(b_act, h_q, 1, d_h)
    lse_bhs1 = lse_grp.reshape(h_kv, b_act, groups, 1).permute(1, 0, 2, 3).reshape(b_act, h_q, 1, 1)
    return out_bhsd, lse_bhs1


def _attention_per_sibling_kv_out_and_lse(
    q_f32: torch.Tensor,
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    bias_bhl: torch.Tensor,
    *,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(out: [B_act, H_q, 1, d_h], lse: [B_act, H_q, 1, 1])` over per-sibling `[B_act, H_kv, S, d_h]` KV."""
    b_act, h_q, _, d_h = q_f32.shape
    h_kv = int(k_bhld.shape[1])
    s_len = int(k_bhld.shape[2])
    groups = h_q // h_kv
    if s_len <= 0:
        dev = q_f32.device
        return (
            _pkg.torch.zeros((b_act, h_q, 1, d_h), dtype=_pkg.torch.float32, device=dev),
            _pkg.torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=_pkg.torch.float32, device=dev),
        )

    q_grp = q_f32.reshape(b_act, h_kv, groups, d_h)
    scores = (_pkg.torch.matmul(q_grp, k_bhld.float().transpose(-2, -1)) * scaling).reshape(b_act, h_q, 1, s_len)
    scores = scores + bias_bhl.unsqueeze(2)

    s_max = scores.amax(dim=-1, keepdim=True)
    finite_max = _pkg.torch.isfinite(s_max)
    s_max_safe = _pkg.torch.where(finite_max, s_max, _pkg.torch.zeros_like(s_max))
    exp_s = _pkg.torch.where(_pkg.torch.isfinite(scores), _pkg.torch.exp(scores - s_max_safe), _pkg.torch.zeros_like(scores))
    sum_exp = exp_s.sum(dim=-1, keepdim=True)
    valid = sum_exp > 0.0
    sum_safe = sum_exp.clamp_min(1e-30)

    probs = _pkg.torch.where(valid, exp_s / sum_safe, _pkg.torch.zeros_like(exp_s))
    out = _pkg.torch.matmul(probs.reshape(b_act, h_kv, groups, s_len), v_bhld.float()).reshape(b_act, h_q, 1, d_h)
    lse = _pkg.torch.where(valid, s_max_safe + _pkg.torch.log(sum_safe), _pkg.torch.full_like(s_max, float("-inf")))
    return out, lse


def _step_static_short_conv_1tok(
    sconv_mod: nn.Module,
    x_1tok: torch.Tensor,
    conv_prev_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-token step of `Inkling2LoopShortConvolution` with explicit `[B, C, conv_k]` state."""
    in_dtype = x_1tok.dtype
    x_f = x_1tok.float()
    c_dim = int(x_f.shape[-1])
    conv_k = int(conv_prev_f32.shape[-1])
    x_t = x_f.transpose(1, 2)
    cat_states = _pkg.torch.cat([conv_prev_f32, x_t], dim=-1)
    conv_next = cat_states[:, :, -conv_k:]
    w_2d = sconv_mod.conv1d.weight.squeeze(1)
    conv_out = _pkg.F.conv1d(
        cat_states.to(dtype=w_2d.dtype),
        w_2d.unsqueeze(1),
        sconv_mod.conv1d.bias,
        padding=0,
        groups=c_dim,
    )[:, :, -1:].float()
    out = ((conv_out.transpose(1, 2) + x_f) / _pkg.math.sqrt(conv_k + 1)).to(dtype=in_dtype)
    return out, conv_next


def _step_dynamic_short_conv_1tok(
    sconv_mod: nn.Module,
    x_1tok: torch.Tensor,
    dyn_in_1tok: torch.Tensor,
    conv_prev_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-token step of `Inkling2LoopDynamicShortConvolution` with explicit `[B, C, conv_k]` state."""
    in_dtype = x_1tok.dtype
    b_sz, _, c_dim = x_1tok.shape
    conv_k = int(conv_prev_f32.shape[-1])
    n_heads = int(sconv_mod.num_heads)

    dyn_w = sconv_mod.weight_proj(dyn_in_1tok).float().view(b_sz, 1, n_heads, 1, conv_k)
    weights = sconv_mod.static_weight.float().T.view(n_heads, -1, conv_k) + dyn_w

    x_f = x_1tok.float()
    x_t = x_f.transpose(1, 2)
    conv_next = _pkg.torch.cat([conv_prev_f32[:, :, 1:], x_t], dim=-1)
    windows = conv_next.flip(-1).unsqueeze(1).reshape(b_sz, 1, n_heads, -1, conv_k)
    conv_sum = (windows * weights).sum(-1).reshape(b_sz, 1, c_dim)
    out = ((conv_sum + x_f) / _pkg.math.sqrt(2 * conv_k + 1)).to(dtype=in_dtype)
    return out, conv_next
