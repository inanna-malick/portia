"""Rotary embeddings and per-head GQA write reconstruction."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn

from .. import model_hooks as _pkg


try:
    from transformers.models.qwen3.modeling_qwen3 import (
        apply_rotary_pos_emb as _apply_rope_qwen3,
    )
except ImportError:
    _apply_rope_qwen3 = None

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb as _apply_rope_qwen35,
    )
except ImportError:
    _apply_rope_qwen35 = None


def _resolve_language_config(model: nn.Module) -> Any:
    """Resolve text decoder config across CausalLM and VLM-wrapped Qwen3 / Qwen3.5 checkpoints."""
    lm = _pkg._unwrap_language_model(model)
    for cand in (
        getattr(lm, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(model, "config", None), "language_config", None),
        getattr(model, "config", None),
    ):
        if (
            cand is not None
            and hasattr(cand, "hidden_size")
            and hasattr(cand, "num_attention_heads")
        ):
            return cand
    return getattr(lm, "config", None) or getattr(model, "config", None)


def _apply_generic_rope_slice(
    q_normed: torch.Tensor,
    k_normed: torch.Tensor,
    pos_emb: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotary application supporting both full (`Qwen3`) and partial (`Qwen3.5`) rotary slices."""
    if pos_emb is None:
        return q_normed, k_normed
    cos, sin = pos_emb
    cos_f = cos.float()
    sin_f = sin.float()
    if cos_f.ndim == 3:
        cos_f = cos_f.unsqueeze(1)
        sin_f = sin_f.unsqueeze(1)
    s_len = int(q_normed.shape[2])
    cos_f = cos_f[:, :, :s_len, :]
    sin_f = sin_f[:, :, :s_len, :]
    rot_dim = int(cos_f.shape[-1])
    if not (0 < rot_dim <= int(q_normed.shape[-1]) and rot_dim % 2 == 0):
        return q_normed, k_normed

    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return _pkg.torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    q_ro = q_normed[..., :rot_dim] * cos_f + _rot_half(q_normed[..., :rot_dim]) * sin_f
    k_ro = k_normed[..., :rot_dim] * cos_f + _rot_half(k_normed[..., :rot_dim]) * sin_f
    if rot_dim == int(q_normed.shape[-1]):
        return q_ro, k_ro
    return (
        _pkg.torch.cat([q_ro, q_normed[..., rot_dim:]], dim=-1),
        _pkg.torch.cat([k_ro, k_normed[..., rot_dim:]], dim=-1),
    )


@torch.no_grad()
def reconstruct_gqa_layer_head_writes(
    sa: nn.Module,
    x_sa_in: torch.Tensor,
    pos_emb: Any,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    t: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Single canonical GQA head reconstruction across `Qwen3` (`QueryLayout.PLAIN`, rectangular `q_proj`,
    `q_norm`/`k_norm`, full RoPE, layers `0..N-1`) and `Qwen3.5` (`QueryLayout.INTERLEAVED_OUTPUT_GATE`)."""
    s_len = int(x_sa_in.shape[1])
    kv_hidden_shape = (1, s_len, n_kv_heads, head_dim)
    x_f = x_sa_in.float()

    w_q = sa.q_proj.weight.detach().float()
    b_q = sa.q_proj.bias.detach().float() if getattr(sa.q_proj, "bias", None) is not None else None
    w_k = sa.k_proj.weight.detach().float()
    b_k = sa.k_proj.bias.detach().float() if getattr(sa.k_proj, "bias", None) is not None else None
    w_v = sa.v_proj.weight.detach().float()
    b_v = sa.v_proj.bias.detach().float() if getattr(sa.v_proj, "bias", None) is not None else None
    w_o = sa.o_proj.weight.detach().float()

    q_rows = int(w_q.shape[0])
    if q_rows == n_heads * head_dim * 2:
        query_layout = "interleaved_output_gate"
        q_and_gate = _pkg.F.linear(x_f, w_q, b_q).view(1, s_len, n_heads, head_dim * 2)
        q_raw, gate_raw = _pkg.torch.chunk(q_and_gate, 2, dim=-1)
        gate_sig = _pkg.torch.sigmoid(gate_raw[0, t])  # [n_heads, head_dim]
    elif q_rows == n_heads * head_dim:
        query_layout = "plain"
        q_raw = _pkg.F.linear(x_f, w_q, b_q).view(1, s_len, n_heads, head_dim)
        gate_sig = _pkg.torch.ones((n_heads, head_dim), device=device, dtype=_pkg.torch.float32)
    else:
        raise ValueError(
            f"Unsupported q_proj row count {q_rows} for n_heads={n_heads}, head_dim={head_dim}"
        )

    q_norm_mod = getattr(sa, "q_norm", None)
    k_norm_mod = getattr(sa, "k_norm", None)
    q_normed = (
        q_norm_mod(q_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
        if q_norm_mod is not None
        else q_raw.transpose(1, 2).float()
    )
    k_proj_raw = _pkg.F.linear(x_f, w_k, b_k).view(kv_hidden_shape)
    k_normed = (
        k_norm_mod(k_proj_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
        if k_norm_mod is not None
        else k_proj_raw.transpose(1, 2).float()
    )

    if pos_emb is not None:
        cos, sin = pos_emb
        if (
            query_layout == "interleaved_output_gate"
            and _pkg._apply_rope_qwen35 is not None
            and cos.ndim == 3
        ):
            q_rot, k_rot = _pkg._apply_rope_qwen35(q_normed, k_normed, cos.float(), sin.float())
        elif (
            query_layout == "plain"
            and _pkg._apply_rope_qwen3 is not None
            and cos.ndim == 3
            and int(cos.shape[-1]) == int(head_dim)
        ):
            q_rot, k_rot = _pkg._apply_rope_qwen3(q_normed, k_normed, cos.float(), sin.float())
        else:
            q_rot, k_rot = _pkg._apply_generic_rope_slice(q_normed, k_normed, pos_emb)
    else:
        q_rot, k_rot = q_normed, k_normed

    v_states = _pkg.F.linear(x_f, w_v, b_v).view(1, s_len, n_kv_heads, head_dim)[0, : t + 1]
    kv_groups = max(1, n_heads // n_kv_heads)

    probs_list: List[torch.Tensor] = []
    dh_list: List[torch.Tensor] = []
    for h in range(n_heads):
        h_kv = h // kv_groups
        q_t_h = q_rot[0, h, t, :]
        k_all_h = k_rot[0, h_kv, : t + 1, :]
        scores_h = (k_all_h @ q_t_h) * (head_dim**-0.5)
        probs_h = _pkg.F.softmax(scores_h, dim=-1)
        attn_v_h = probs_h @ v_states[:, h_kv, :]
        gated_v_h = gate_sig[h] * attn_v_h
        w_o_h = w_o[:, h * head_dim : (h + 1) * head_dim]
        dh_list.append(w_o_h @ gated_v_h)
        probs_list.append(probs_h)

    return {
        "query_layout": query_layout,
        "probs_per_head": probs_list,
        "v_states": v_states,
        "gate_sig": gate_sig,
        "w_o": w_o,
        "dh_per_head": dh_list,
    }
