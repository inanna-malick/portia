"""Batched `[B, 1, D]` `Base`-bank `Q/K/V/RelBias/O` + `SWA` SDPA + `ShortConv` decode step helpers."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .attention_kernels import (
    _gated_out_and_post_conv_raw,
    _get_compiled,
    _global_proj_and_dyn_conv_raw,
    _pad_batch_dim,
    _short_conv_step_raw,
    _swa_proj_and_conv_raw,
    _swa_sdpa_with_zero_kv_sink_raw,
    can_use_triton_fast_kernels,
    pad_batch_bucket,
    triton_short_conv_1tok,
)


def forward_batched_base_attn_and_post_conv_1tok(
    decode_kernels: Any,
    decoder_layer: Any,
    cache_layer_idx: int,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    pos_ids_per_slot: Sequence[torch.Tensor],
    caches: Sequence[Any],
) -> torch.Tensor:
    """Fuse `[B, 1, D]` `Q/K/V/RelBias/O`, `K/V/post_attn` `ShortConv`, and `[B, H_q, 1, W+1]` `SWA` SDPA across slots."""
    b_sz, _, d_model = q_in.shape
    dev = q_in.device
    b_pad = pad_batch_bucket(b_sz)
    k_sz = int(decode_kernels.text_config.conv_kernel_size)
    pack = decode_kernels._get_layer_pack(decoder_layer)

    q_pad, k_pad, v_pad = _pad_batch_dim(q_in, b_pad), _pad_batch_dim(k_in, b_pad), _pad_batch_dim(v_in, b_pad)
    k_prev = _pad_batch_dim(
        torch.cat(
            [decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 0, 1, pack.c_kv, k_sz, dev) for b in range(b_sz)],
            dim=0,
        ),
        b_pad,
    )
    v_prev = _pad_batch_dim(
        torch.cat(
            [decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 1, 1, pack.c_kv, k_sz, dev) for b in range(b_sz)],
            dim=0,
        ),
        b_pad,
    )

    if pack.is_sliding:
        proj_fn = _get_compiled("swa_proj_conv", _swa_proj_and_conv_raw, dev, enabled=decode_kernels.use_compile)
        q_st, k_st, v_st, k_next, v_next, rev_rel, sink_l = proj_fn(
            q_pad, k_pad, v_pad, k_prev, v_prev, *pack.proj_tail_args
        )
        w = int(decode_kernels.swa_kernel.window_tokens)
        h_q, d_h = int(q_st.shape[1]), int(q_st.shape[3])
        h_kv = int(k_st.shape[1])
        k_ws = torch.zeros((b_pad, h_kv, w + 1, d_h), dtype=torch.float32, device=dev)
        v_ws = torch.zeros((b_pad, h_kv, w + 1, d_h), dtype=torch.float32, device=dev)
        bias_ws = torch.zeros((b_pad, h_q, 1, w + 1), dtype=torch.float32, device=dev)
        rb_len = int(rev_rel.shape[-1])
        if rb_len > 0:
            bias_ws[:b_sz, :, :, max(0, w - rb_len) : w] = rev_rel[:b_sz, ..., -w:].float()
        bias_ws[:b_sz, :, :, w : w + 1] = sink_l[:b_sz].float().reshape(b_sz, h_q, 1, 1)
        for b_i in range(b_sz):
            c_layer = caches[b_i].layers[cache_layer_idx]
            decode_kernels._write_conv_state(c_layer, 0, k_next[b_i : b_i + 1], k_sz)
            decode_kernels._write_conv_state(c_layer, 1, v_next[b_i : b_i + 1], k_sz)
            fk, fv = caches[b_i].update(k_st[b_i : b_i + 1], v_st[b_i : b_i + 1], cache_layer_idx)
            eff = min(int(fk.shape[2]), w)
            if eff > 0:
                k_ws[b_i, :, w - eff : w, :] = fk[0, :, -eff:, :]
                v_ws[b_i, :, w - eff : w, :] = fv[0, :, -eff:, :]
            if eff < w:
                bias_ws[b_i, :, :, : w - eff] = float("-inf")
        sdpa_fn = _get_compiled(
            "swa_sdpa_zero_sink", _swa_sdpa_with_zero_kv_sink_raw, dev, enabled=decode_kernels.swa_kernel.use_compile
        )
        attn_out = sdpa_fn(
            q_st.float(), k_ws, v_ws, bias_ws, pack.scaling, h_q != h_kv
        )[:b_sz].to(q_in.dtype)
    else:
        pos_cat = torch.cat(list(pos_ids_per_slot), dim=0)
        proj_fn = _get_compiled("global_proj_dyn_conv", _global_proj_and_dyn_conv_raw, dev, enabled=decode_kernels.use_compile)
        q_st, k_st, v_st, k_next, v_next, rev_rel, sink_l = proj_fn(
            q_pad, k_pad, v_pad, _pad_batch_dim(pos_cat, b_pad), k_prev, v_prev, *pack.proj_tail_args
        )
        attn_parts: list[torch.Tensor] = []
        for b_i in range(b_sz):
            c_layer = caches[b_i].layers[cache_layer_idx]
            decode_kernels._write_conv_state(c_layer, 0, k_next[b_i : b_i + 1], k_sz)
            decode_kernels._write_conv_state(c_layer, 1, v_next[b_i : b_i + 1], k_sz)
            fk, fv = caches[b_i].update(k_st[b_i : b_i + 1], v_st[b_i : b_i + 1], cache_layer_idx)
            attn_parts.append(
                decode_kernels.global_kernel.forward_decode_step(
                    q_st[b_i : b_i + 1], fk, fv, rev_rel[b_i : b_i + 1], sink_l[b_i : b_i + 1], scaling=pack.scaling
                )
            )
        attn_out = torch.cat(attn_parts, dim=0)

    p_prev = _pad_batch_dim(
        torch.cat(
            [decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 2, 1, d_model, k_sz, dev) for b in range(b_sz)],
            dim=0,
        ),
        b_pad,
    )
    out_fn = _get_compiled("gated_out_post_conv", _gated_out_and_post_conv_raw, dev, enabled=decode_kernels.use_compile)
    post_attn_pad, p_next = out_fn(_pad_batch_dim(attn_out, b_pad), q_pad, p_prev, *pack.out_tail_args)
    for b_i in range(b_sz):
        decode_kernels._write_conv_state(caches[b_i].layers[cache_layer_idx], 2, p_next[b_i : b_i + 1], k_sz)
    return post_attn_pad[:b_sz]


def forward_batched_post_mlp_conv_1tok(
    decode_kernels: Any,
    decoder_layer: Any,
    cache_layer_idx: int,
    mlp_out: torch.Tensor,
    caches: Sequence[Any],
) -> torch.Tensor:
    """Fuse `[B, 1, D]` `post_mlp` `ShortConv` across all `B` slot caches in 1 launch."""
    b_sz, _, d_model = mlp_out.shape
    dev = mlp_out.device
    k_sz = int(decode_kernels.text_config.conv_kernel_size)
    pack = decode_kernels._get_layer_pack(decoder_layer)
    m_prev = torch.cat(
        [decode_kernels._read_or_zeros_conv(caches[b].layers[cache_layer_idx], 3, 1, d_model, k_sz, dev) for b in range(b_sz)],
        dim=0,
    )
    if can_use_triton_fast_kernels(dev):
        out_b, m_next = triton_short_conv_1tok(mlp_out, m_prev, pack.mlp_conv_w_2d, pack.mlp_conv_b)
        for b_i in range(b_sz):
            decode_kernels._write_conv_state(caches[b_i].layers[cache_layer_idx], 3, m_next[b_i : b_i + 1], k_sz)
        return out_b
    b_pad = pad_batch_bucket(b_sz)
    conv_fn = _get_compiled("post_mlp_short_conv", _short_conv_step_raw, dev, enabled=decode_kernels.use_compile)
    out_pad, m_next = conv_fn(
        _pad_batch_dim(mlp_out, b_pad), _pad_batch_dim(m_prev, b_pad), pack.mlp_conv_w_2d, pack.mlp_conv_b
    )
    for b_i in range(b_sz):
        decode_kernels._write_conv_state(caches[b_i].layers[cache_layer_idx], 3, m_next[b_i : b_i + 1], k_sz)
    return out_pad[:b_sz]


__all__ = [
    "forward_batched_base_attn_and_post_conv_1tok",
    "forward_batched_post_mlp_conv_1tok",
]
