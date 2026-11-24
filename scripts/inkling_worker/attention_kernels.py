"""Static-shape `SwaRingAttention` (`40` visits) and online-softmax `SplitLseGlobalAttention` (`8` visits: `5, 11, 17, 23, 29, 35, 41, 47`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any


def _install_nixos_triton_ldconfig_guard() -> None:
    """Prevent Triton's NVIDIA driver probe from failing when `/sbin/ldconfig` is absent on NixOS."""
    if Path("/sbin/ldconfig").exists():
        return
    try:
        import triton.backends.nvidia.driver as nv_drv

        nv_drv.libcuda_dirs = lambda: [
            d for d in ("/run/opengl-driver/lib", "/run/opengl-driver-32/lib") if os.path.isdir(d)
        ]
    except Exception:
        pass


_install_nixos_triton_ldconfig_guard()


def _install_inkling_causal_conv1d_dtype_guard() -> None:
    """Guard `Inkling2LoopShortConvolution` against `(fp32 hidden_states, bf16 conv1d.weight)`
    mixed-dtype errors when `causal_conv1d` CUDA kernels are installed (`Alpha P1-2a`)."""
    try:
        from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink
    except Exception:
        return

    raw_fn = getattr(m_ink, "causal_conv1d_fn", None)
    if callable(raw_fn) and not getattr(raw_fn, "_portia_dtype_guarded", False):

        def _guarded_causal_conv1d_fn(
            hidden_states: Any,
            weight: Any,
            bias: Any = None,
            activation: str | None = None,
            **kwargs: Any,
        ) -> Any:
            orig_dtype = hidden_states.dtype
            w_dtype = weight.dtype
            x_in = hidden_states.to(dtype=w_dtype) if orig_dtype != w_dtype else hidden_states
            b_in = bias.to(dtype=w_dtype) if (bias is not None and bias.dtype != w_dtype) else bias
            out = raw_fn(x_in, weight, b_in, activation=activation, **kwargs)
            return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out

        _guarded_causal_conv1d_fn._portia_dtype_guarded = True  # type: ignore[attr-defined]
        m_ink.causal_conv1d_fn = _guarded_causal_conv1d_fn

    raw_update = getattr(m_ink, "causal_conv1d_update", None)
    if callable(raw_update) and not getattr(raw_update, "_portia_dtype_guarded", False):

        def _guarded_causal_conv1d_update(
            hidden_states: Any,
            conv_state: Any,
            weight: Any,
            bias: Any = None,
            activation: str | None = None,
        ) -> Any:
            orig_dtype = hidden_states.dtype
            w_dtype = weight.dtype
            b_in = bias.to(dtype=w_dtype) if (bias is not None and bias.dtype != w_dtype) else bias
            if conv_state.dtype == w_dtype:
                x_in = hidden_states.to(dtype=w_dtype) if orig_dtype != w_dtype else hidden_states
                out = raw_update(x_in, conv_state, weight, b_in, activation=activation)
                return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out
            tmp_state = conv_state.to(dtype=w_dtype).contiguous()
            x_in = hidden_states.to(dtype=w_dtype) if orig_dtype != w_dtype else hidden_states
            out = raw_update(x_in, tmp_state, weight, b_in, activation=activation)
            conv_state.copy_(tmp_state.to(dtype=conv_state.dtype))
            return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out

        _guarded_causal_conv1d_update._portia_dtype_guarded = True  # type: ignore[attr-defined]
        m_ink.causal_conv1d_update = _guarded_causal_conv1d_update

    sconv_cls = getattr(m_ink, "Inkling2LoopShortConvolution", None)
    if sconv_cls is not None and not getattr(sconv_cls, "_portia_causal_conv1d_guarded", False):

        def _guarded_sconv_forward(
            self: Any,
            hidden_states: Any,
            dynamic_input: Any = None,
            cache: Any = None,
            conv_mask: Any = None,
            cache_offset: int = 0,
            **kwargs: Any,
        ) -> Any:
            del dynamic_input
            cache_layer_idx = self.layer_idx + cache_offset
            input_dtype = hidden_states.dtype
            hidden_states_f = hidden_states.float()
            residual = hidden_states_f
            masked = m_ink.apply_mask_to_padding_states(hidden_states_f, conv_mask)
            seq_len = int(masked.shape[1])
            x_t = masked.transpose(1, 2)
            w_2d = self.conv1d.weight.squeeze(1)
            w_dtype = w_2d.dtype
            b_1d = (
                self.conv1d.bias.to(dtype=w_dtype)
                if (self.conv1d.bias is not None and self.conv1d.bias.dtype != w_dtype)
                else self.conv1d.bias
            )

            conv_state = (
                None if cache is None else cache.get_conv_state(cache_layer_idx, state_idx=self.conv_idx)
            )
            if conv_state is not None and seq_len == 1 and not cache.is_recording_past(cache_layer_idx):
                if conv_state.dtype == w_dtype:
                    conv_out = m_ink.causal_conv1d_update(
                        x_t.to(dtype=w_dtype) if x_t.dtype != w_dtype else x_t,
                        conv_state,
                        w_2d,
                        b_1d,
                    )
                else:
                    tmp_st = conv_state.to(dtype=w_dtype).contiguous()
                    conv_out = m_ink.causal_conv1d_update(
                        x_t.to(dtype=w_dtype) if x_t.dtype != w_dtype else x_t,
                        tmp_st,
                        w_2d,
                        b_1d,
                    )
                    conv_state.copy_(tmp_st.to(dtype=conv_state.dtype))
            else:
                if cache is not None:
                    x_t = cache.update_conv_state(
                        x_t,
                        cache_layer_idx,
                        state_idx=self.conv_idx,
                        conv_kernel_size=self.conv_kernel_size,
                    )
                conv_out = m_ink.causal_conv1d_fn(
                    x_t.to(dtype=w_dtype) if x_t.dtype != w_dtype else x_t,
                    w_2d,
                    b_1d,
                    seq_idx=kwargs.get("seq_idx"),
                )
                if cache is not None:
                    conv_out = conv_out[:, :, -seq_len:]

            conv_f = conv_out.float().transpose(1, 2)
            out = (conv_f + residual) / math.sqrt(self.conv_kernel_size + 1)
            return out.to(dtype=input_dtype)

        sconv_cls._portia_orig_forward = sconv_cls.forward
        sconv_cls.forward = _guarded_sconv_forward
        sconv_cls._portia_causal_conv1d_guarded = True


def pad_batch_bucket(batch_size: int) -> int:
    """Snap `batch_size` onto static `B_pad in (1, 2, 4)` buckets (`ADR-10`)."""
    if batch_size <= 1:
        return 1
    if batch_size == 2:
        return 2
    if batch_size <= 4:
        return 4
    return int(batch_size)


def _pad_batch_dim(x: Any, b_pad: int) -> Any:
    import torch

    b = int(x.shape[0])
    if b == b_pad:
        return x.contiguous()
    pad_shape = (b_pad - b, *x.shape[1:])
    return torch.cat([x, torch.zeros(pad_shape, dtype=x.dtype, device=x.device)], dim=0).contiguous()


def _select_compile_backend(device: Any) -> str:
    dev_type = getattr(device, "type", str(device))
    if str(dev_type).startswith("cuda"):
        return "inductor"
    return "aot_eager"


def _swa_sdpa_with_zero_kv_sink_raw(
    q_f: Any,
    k_ring_with_sink: Any,
    v_ring_with_sink: Any,
    attn_bias_with_sink: Any,
    scaling: float,
    enable_gqa: bool,
) -> Any:
    import torch.nn.functional as F

    return F.scaled_dot_product_attention(
        q_f,
        k_ring_with_sink,
        v_ring_with_sink,
        attn_mask=attn_bias_with_sink,
        dropout_p=0.0,
        is_causal=False,
        scale=scaling,
        enable_gqa=enable_gqa,
    )


def _merge_split_lse_near_and_sink_raw(
    out_far: Any,
    lse_far: Any,
    q_f: Any,
    k_near_pad: Any,
    v_near_pad: Any,
    near_bias_masked: Any,
    sink_logit_f: Any,
    scaling: float,
) -> Any:
    import torch

    b_pad, h_q, _, d_h = q_f.shape
    h_kv = k_near_pad.shape[1]
    r_win = k_near_pad.shape[2]
    groups = h_q // h_kv

    q_grp = q_f.reshape(b_pad, h_kv, groups, d_h)
    scores_near = (torch.matmul(q_grp, k_near_pad.transpose(-2, -1)) * scaling).reshape(b_pad, h_q, 1, r_win)
    scores_near = scores_near + near_bias_masked

    near_max = scores_near.amax(dim=-1, keepdim=True)
    m = torch.maximum(torch.maximum(lse_far, near_max), sink_logit_f)

    w_far = torch.where(torch.isfinite(lse_far), torch.exp(lse_far - m), torch.zeros_like(lse_far))
    w_near = torch.where(torch.isfinite(scores_near), torch.exp(scores_near - m), torch.zeros_like(scores_near))
    w_sink = torch.exp(sink_logit_f - m)

    denom = w_far + w_near.sum(dim=-1, keepdim=True) + w_sink
    near_weighted = torch.matmul(w_near.reshape(b_pad, h_kv, groups, r_win), v_near_pad).reshape(
        b_pad, h_q, 1, d_h
    )
    return (w_far * out_far + near_weighted) / denom


def _short_conv_step_raw(
    x_1tok: Any,
    conv_prev: Any,
    conv_weight_2d: Any,
    conv_bias: Any,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    in_dtype = x_1tok.dtype
    x_f = x_1tok.float()
    c_dim = x_f.shape[-1]
    k_sz = conv_prev.shape[-1]
    x_t = x_f.transpose(1, 2)
    cat_states = torch.cat([conv_prev, x_t], dim=-1)
    conv_next = cat_states[:, :, -k_sz:]
    conv_out = F.conv1d(
        cat_states.to(conv_weight_2d.dtype),
        conv_weight_2d.unsqueeze(1),
        conv_bias,
        padding=0,
        groups=c_dim,
    )[:, :, -1:].to(x_f.dtype)
    out = ((conv_out.transpose(1, 2) + x_f) / math.sqrt(k_sz + 1)).to(in_dtype)
    return out, conv_next


def _dynamic_short_conv_step_raw(
    x_1tok: Any,
    dyn_in_1tok: Any,
    conv_prev: Any,
    static_weight: Any,
    weight_proj_w: Any,
    num_heads: int,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    in_dtype = x_1tok.dtype
    b_pad, _, c_dim = x_1tok.shape
    k_sz = conv_prev.shape[-1]
    d_head = c_dim // num_heads

    dyn_w = F.linear(dyn_in_1tok, weight_proj_w).float().view(b_pad, 1, num_heads, 1, k_sz)
    weights = static_weight.float().T.view(num_heads, d_head, k_sz) + dyn_w

    x_f = x_1tok.float()
    x_t = x_f.transpose(1, 2)
    conv_next = torch.cat([conv_prev[:, :, 1:], x_t], dim=-1)
    windows = conv_next.flip(-1).unsqueeze(1).reshape(b_pad, 1, num_heads, d_head, k_sz)
    conv_sum = (windows * weights).sum(-1).reshape(b_pad, 1, c_dim)
    out = ((conv_sum + x_f) / math.sqrt(2 * k_sz + 1)).to(in_dtype)
    return out, conv_next


def _swa_proj_and_conv_raw(
    q_in: Any,
    k_in: Any,
    v_in: Any,
    k_conv_prev: Any,
    v_conv_prev: Any,
    q_w: Any,
    q_scale: Any,
    k_w: Any,
    k_conv_w: Any,
    k_conv_b: Any,
    v_w: Any,
    v_conv_w: Any,
    v_conv_b: Any,
    rel_w: Any,
    rel_scale: Any,
    rel_proj: Any,
    sink_w: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_rel: int,
    qk_thresh: float,
    rel_thresh: float,
    rms_eps: float,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    import torch
    import torch.nn.functional as F

    b_pad = q_in.shape[0]
    dtype = q_in.dtype

    q_lin = F.linear(q_in, q_w).view(b_pad, 1, num_heads, head_dim)
    q_sc = q_lin.float() * q_scale.float()
    q_n = torch.linalg.vector_norm(q_sc, dim=-1, keepdim=True)
    q_states = (q_sc * (qk_thresh / (q_n + 1e-6)).clamp(max=1.0)).to(dtype).transpose(1, 2)

    k_lin = F.linear(k_in, k_w)
    k_scv, k_conv_next = _short_conv_step_raw(k_lin, k_conv_prev, k_conv_w, k_conv_b)
    k_f = k_scv.view(b_pad, 1, num_kv_heads, head_dim).float()
    k_n = torch.linalg.vector_norm(k_f, dim=-1, keepdim=True)
    k_states = (k_f * (qk_thresh / (k_n + 1e-6)).clamp(max=1.0)).to(dtype).transpose(1, 2)

    v_lin = F.linear(v_in, v_w)
    v_scv, v_conv_next = _short_conv_step_raw(v_lin, v_conv_prev, v_conv_w, v_conv_b)
    v_f = v_scv.view(b_pad, 1, num_kv_heads, head_dim).float()
    v_states = (v_f * torch.rsqrt(v_f.square().mean(-1, keepdim=True) + rms_eps)).to(dtype).transpose(1, 2)

    rel_lin = F.linear(q_in, rel_w).view(b_pad, 1, num_heads, d_rel)
    rel_sc = rel_lin.float() * rel_scale.float()
    rel_n = torch.linalg.vector_norm(rel_sc, dim=-1, keepdim=True)
    rel_clip = (rel_sc * (rel_thresh / (rel_n + 1e-6)).clamp(max=1.0)).to(dtype)
    rel_logits = (rel_clip @ rel_proj).transpose(1, 2)
    rev_rel_bias = rel_logits.flip(-1).float()

    sink_logit = F.linear(q_in, sink_w).transpose(1, 2).unsqueeze(-1).float()
    return q_states, k_states, v_states, k_conv_next, v_conv_next, rev_rel_bias, sink_logit


def _global_proj_and_dyn_conv_raw(
    q_in: Any,
    k_in: Any,
    v_in: Any,
    pos_ids: Any,
    k_conv_prev: Any,
    v_conv_prev: Any,
    q_w: Any,
    q_scale: Any,
    k_w: Any,
    k_static_w: Any,
    k_wproj_w: Any,
    v_w: Any,
    v_static_w: Any,
    v_wproj_w: Any,
    rel_w: Any,
    rel_scale: Any,
    rel_proj: Any,
    sink_w: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_rel: int,
    qk_thresh: float,
    rel_thresh: float,
    log_alpha: float,
    log_n_floor: float,
    rms_eps: float,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    import torch
    import torch.nn.functional as F

    b_pad = q_in.shape[0]
    dtype = q_in.dtype
    tau = 1.0 + log_alpha * torch.log(((pos_ids + 1).float() / log_n_floor).clamp(min=1.0))
    tau_4d = tau[..., None, None]

    q_lin = F.linear(q_in, q_w).view(b_pad, 1, num_heads, head_dim)
    q_sc = q_lin.float() * q_scale.float()
    q_n = torch.linalg.vector_norm(q_sc, dim=-1, keepdim=True)
    q_clip = (q_sc * (qk_thresh / (q_n + 1e-6)).clamp(max=1.0)).to(dtype)
    q_states = (q_clip.float() * tau_4d).to(dtype).transpose(1, 2)

    k_lin = F.linear(k_in, k_w)
    k_scv, k_conv_next = _dynamic_short_conv_step_raw(
        k_lin, k_in, k_conv_prev, k_static_w, k_wproj_w, num_kv_heads
    )
    k_f = k_scv.view(b_pad, 1, num_kv_heads, head_dim).float()
    k_n = torch.linalg.vector_norm(k_f, dim=-1, keepdim=True)
    k_states = (k_f * (qk_thresh / (k_n + 1e-6)).clamp(max=1.0)).to(dtype).transpose(1, 2)

    v_lin = F.linear(v_in, v_w)
    v_scv, v_conv_next = _dynamic_short_conv_step_raw(
        v_lin, v_in, v_conv_prev, v_static_w, v_wproj_w, num_kv_heads
    )
    v_f = v_scv.view(b_pad, 1, num_kv_heads, head_dim).float()
    v_states = (v_f * torch.rsqrt(v_f.square().mean(-1, keepdim=True) + rms_eps)).to(dtype).transpose(1, 2)

    rel_lin = F.linear(q_in, rel_w).view(b_pad, 1, num_heads, d_rel)
    rel_sc = rel_lin.float() * rel_scale.float()
    rel_n = torch.linalg.vector_norm(rel_sc, dim=-1, keepdim=True)
    rel_clip = (rel_sc * (rel_thresh / (rel_n + 1e-6)).clamp(max=1.0)).to(dtype)
    rel_logged = (rel_clip.float() * tau_4d).to(dtype)
    rel_logits = (rel_logged @ rel_proj).transpose(1, 2)
    rev_rel_bias = rel_logits.flip(-1).float()

    sink_logit = F.linear(q_in, sink_w).transpose(1, 2).unsqueeze(-1).float()
    return q_states, k_states, v_states, k_conv_next, v_conv_next, rev_rel_bias, sink_logit


def _gated_out_and_post_conv_raw(
    attn_out_4d: Any,
    q_in: Any,
    post_conv_prev: Any,
    gate_proj_w: Any,
    o_proj_w: Any,
    post_conv_w: Any,
    post_conv_b: Any,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    b_pad = q_in.shape[0]
    dtype = q_in.dtype
    flat = attn_out_4d.transpose(1, 2).reshape(b_pad, 1, -1).to(dtype)
    gate = torch.sigmoid(F.linear(q_in, gate_proj_w).float())
    gated = (flat.float() * gate).to(dtype)
    proj = F.linear(gated, o_proj_w)
    return _short_conv_step_raw(proj, post_conv_prev, post_conv_w, post_conv_b)


_COMPILED_FN_CACHE: dict[tuple[str, str], Any] = {}


def _detach_tensor_arg(x: Any) -> Any:
    """Return a plain `.detach()` `Tensor` view so `torch.compile` never specializes on `nn.Parameter` identity."""
    import torch

    return x.detach() if isinstance(x, torch.Tensor) else x


def _get_compiled(name: str, fn: Any, device: Any, *, enabled: bool = True) -> Any:
    if not enabled:
        return fn
    import torch

    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            int(getattr(torch._dynamo.config, "cache_size_limit", 8)),
            128,
        )
    backend = _select_compile_backend(device)
    key = (name, backend)
    compiled = _COMPILED_FN_CACHE.get(key)
    if compiled is None:
        compiled = torch.compile(fn, backend=backend, dynamic=False)
        _COMPILED_FN_CACHE[key] = compiled
    return compiled


def _normalize_sink_logit(sink_logit: Any, b_pad: int, h_q: int) -> Any:
    s = sink_logit.float()
    if s.ndim == 2:
        s = s[:, :, None, None]
    elif s.ndim == 3:
        s = s.unsqueeze(-1) if s.shape[-1] == 1 else s.unsqueeze(-2)
    if s.shape[1] != h_q and s.shape[-2] == h_q:
        s = s.transpose(1, 2)
    s = s.reshape(int(s.shape[0]), h_q, 1, 1)
    return _pad_batch_dim(s, b_pad)


@dataclass(frozen=True, slots=True)
class SwaRingAttention:
    """Fixed `[B_pad, 8, W + 1, head_dim]` SWA ring + zero-KV sink column via `SDPA(enable_gqa=True)` (`ADR-10`)."""

    window_tokens: int = 1024
    use_compile: bool = True

    def forward_decode_step(
        self,
        q: Any,
        k_ring: Any,
        v_ring: Any,
        sink_logit: Any,
        near_rel_bias: Any | None = None,
        *,
        valid_kv_len: int | None = None,
        scaling: float | None = None,
    ) -> Any:
        import torch

        in_dtype = q.dtype
        b_orig, h_q, q_len, d_h = q.shape
        if q_len != 1:
            raise ValueError(f"SwaRingAttention.forward_decode_step expects q_len == 1, got {q_len}")
        b_pad = pad_batch_bucket(b_orig)
        h_kv = int(k_ring.shape[1])
        w = int(self.window_tokens)
        scale = float(d_h**-0.5 if scaling is None else scaling)

        q_pad = _pad_batch_dim(q.float(), b_pad)
        sink_pad = _normalize_sink_logit(sink_logit, b_pad, h_q)

        raw_len = int(k_ring.shape[2])
        if raw_len == w + 1:
            eff_len = w if valid_kv_len is None else min(int(valid_kv_len), w)
            k_buf = _pad_batch_dim(k_ring[:, :, :w, :].float(), b_pad)
            v_buf = _pad_batch_dim(v_ring[:, :, :w, :].float(), b_pad)
        else:
            eff_len = min(raw_len, w) if valid_kv_len is None else min(int(valid_kv_len), raw_len, w)
            k_tail = _pad_batch_dim(k_ring[:, :, -eff_len:, :].float(), b_pad) if eff_len > 0 else torch.zeros(
                (b_pad, h_kv, 0, d_h), dtype=torch.float32, device=q.device
            )
            v_tail = _pad_batch_dim(v_ring[:, :, -eff_len:, :].float(), b_pad) if eff_len > 0 else torch.zeros(
                (b_pad, h_kv, 0, d_h), dtype=torch.float32, device=q.device
            )
            if eff_len < w:
                z_kv = torch.zeros((b_pad, h_kv, w - eff_len, d_h), dtype=torch.float32, device=q.device)
                k_buf = torch.cat([z_kv, k_tail], dim=2)
                v_buf = torch.cat([z_kv, v_tail], dim=2)
            else:
                k_buf, v_buf = k_tail, v_tail

        zero_sink_kv = torch.zeros((b_pad, h_kv, 1, d_h), dtype=torch.float32, device=q.device)
        k_with_sink = torch.cat([k_buf, zero_sink_kv], dim=2)
        v_with_sink = torch.cat([v_buf, zero_sink_kv], dim=2)

        bias_ring = torch.zeros((b_pad, h_q, 1, w), dtype=torch.float32, device=q.device)
        if near_rel_bias is not None:
            rb = _pad_batch_dim(near_rel_bias.float(), b_pad)
            rb_len = int(rb.shape[-1])
            if rb_len >= w:
                bias_ring.copy_(rb[..., -w:])
            elif rb_len > 0:
                bias_ring[..., w - rb_len :] = rb
        if eff_len < w:
            bias_ring[..., : w - eff_len] = float("-inf")
        if b_orig < b_pad:
            sink_pad = sink_pad.clone()
            sink_pad[b_orig:] = 0.0

        bias_with_sink = torch.cat([bias_ring, sink_pad], dim=-1)
        sdpa_fn = _get_compiled(
            "swa_sdpa_zero_sink",
            _swa_sdpa_with_zero_kv_sink_raw,
            q.device,
            enabled=self.use_compile,
        )
        out = sdpa_fn(q_pad, k_with_sink, v_with_sink, bias_with_sink, scale, h_q != h_kv)
        return out[:b_orig].to(in_dtype)


@dataclass(frozen=True, slots=True)
class SplitLseGlobalAttention:
    """Online-softmax `Split-LSE` (`Far FA2/SDPA [dist >= rel_extent, bias == 0] + Near RelBias + Sink`, `ADR-10`)."""

    near_window_tokens: int = 1024
    use_compile: bool = True

    @staticmethod
    def _far_attention_and_lse_fp32(
        q_f: Any,
        k_far: Any,
        v_far: Any,
        scaling: float,
    ) -> tuple[Any, Any]:
        """Compute exact `(out_far, lse_far)` over `bias == 0` Far KV (`rel_dist >= rel_extent`)."""
        import torch

        b_sz, h_q, _, d_h = q_f.shape
        h_kv = int(k_far.shape[1])
        groups = h_q // h_kv

        if (
            getattr(q_f.device, "type", "cpu") == "cuda"
            and k_far.dtype in (torch.float16, torch.bfloat16)
        ):
            q_fa = q_f.to(k_far.dtype).contiguous()
            k_fa = (k_far.repeat_interleave(groups, dim=1) if groups > 1 else k_far).contiguous()
            v_fa = (v_far.repeat_interleave(groups, dim=1) if groups > 1 else v_far).contiguous()
            fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                q_fa, k_fa, v_fa, 0.0, False, False, scale=scaling
            )
            out_fa = fa_res[0].float()
            lse_fa = fa_res[1].float().reshape(b_sz, h_q, 1, 1)
            return out_fa, lse_fa

        q_grp = q_f.reshape(b_sz, h_kv, groups, d_h)
        k_f = k_far.float()
        v_f = v_far.float()
        scores = torch.matmul(q_grp, k_f.transpose(-2, -1)) * scaling
        lse = torch.logsumexp(scores, dim=-1, keepdim=True)
        probs = torch.exp(scores - lse)
        out = torch.matmul(probs, v_f).reshape(b_sz, h_q, 1, d_h)
        return out, lse.reshape(b_sz, h_q, 1, 1)

    def forward_decode_step(
        self,
        q: Any,
        k_cache: Any,
        v_cache: Any,
        near_rel_bias: Any,
        sink_logit: Any,
        *,
        scaling: float | None = None,
    ) -> Any:
        import torch

        in_dtype = q.dtype
        b_orig, h_q, q_len, d_h = q.shape
        if q_len != 1:
            raise ValueError(f"SplitLseGlobalAttention.forward_decode_step expects q_len == 1, got {q_len}")
        b_pad = pad_batch_bucket(b_orig)
        h_kv = int(k_cache.shape[1])
        total_len = int(k_cache.shape[2])
        r_win = int(self.near_window_tokens)
        scale = float(d_h**-0.5 if scaling is None else scaling)

        q_pad = _pad_batch_dim(q.float(), b_pad)
        sink_pad = _normalize_sink_logit(sink_logit, b_pad, h_q)
        if b_orig < b_pad:
            sink_pad = sink_pad.clone()
            sink_pad[b_orig:] = 0.0

        far_len = max(total_len - r_win, 0)
        near_len = total_len - far_len

        if far_len > 0:
            out_far_raw, lse_far_raw = self._far_attention_and_lse_fp32(
                q.float(), k_cache[:, :, :far_len, :], v_cache[:, :, :far_len, :], scale
            )
            out_far = _pad_batch_dim(out_far_raw, b_pad)
            lse_far = _pad_batch_dim(lse_far_raw, b_pad)
            if b_orig < b_pad:
                lse_far[b_orig:] = float("-inf")
        else:
            out_far = torch.zeros((b_pad, h_q, 1, d_h), dtype=torch.float32, device=q.device)
            lse_far = torch.full((b_pad, h_q, 1, 1), float("-inf"), dtype=torch.float32, device=q.device)

        k_near_raw = _pad_batch_dim(k_cache[:, :, far_len:, :].float(), b_pad)
        v_near_raw = _pad_batch_dim(v_cache[:, :, far_len:, :].float(), b_pad)
        if near_len < r_win:
            pad_kv = torch.zeros((b_pad, h_kv, r_win - near_len, d_h), dtype=torch.float32, device=q.device)
            k_near_pad = torch.cat([pad_kv, k_near_raw], dim=2).contiguous()
            v_near_pad = torch.cat([pad_kv, v_near_raw], dim=2).contiguous()
        else:
            k_near_pad = k_near_raw.contiguous()
            v_near_pad = v_near_raw.contiguous()

        near_bias_masked = torch.zeros((b_pad, h_q, 1, r_win), dtype=torch.float32, device=q.device)
        if near_rel_bias is not None:
            rb = _pad_batch_dim(near_rel_bias.float(), b_pad)
            rb_len = int(rb.shape[-1])
            if rb_len >= r_win:
                near_bias_masked.copy_(rb[..., -r_win:])
            elif rb_len > 0:
                near_bias_masked[..., r_win - rb_len :] = rb
        if near_len < r_win:
            near_bias_masked[..., : r_win - near_len] = float("-inf")

        merge_fn = _get_compiled(
            "split_lse_merge",
            _merge_split_lse_near_and_sink_raw,
            q.device,
            enabled=self.use_compile,
        )
        out = merge_fn(
            out_far,
            lse_far,
            q_pad,
            k_near_pad,
            v_near_pad,
            near_bias_masked,
            sink_pad,
            scale,
        )
        return out[:b_orig].to(in_dtype)


class InklingCompiledDecodeKernels:
    """Fast `q_len == 1` `48`-visit SWA + `Split-LSE` Global decode runner with `0` Dynamo `S`-recompiles (`ADR-10`)."""

    def __init__(self, text_config: Any, *, use_compile: bool = True) -> None:
        _install_inkling_causal_conv1d_dtype_guard()
        self.text_config = text_config
        self.use_compile = bool(use_compile)
        if self.use_compile:
            try:
                import torch._dynamo

                torch._dynamo.config.cache_size_limit = max(
                    int(getattr(torch._dynamo.config, "cache_size_limit", 8)),
                    128,
                )
            except Exception:
                pass
        self.swa_kernel = SwaRingAttention(
            window_tokens=int(text_config.sliding_window_size),
            use_compile=self.use_compile,
        )
        self.global_kernel = SplitLseGlobalAttention(
            near_window_tokens=int(text_config.rel_extent),
            use_compile=self.use_compile,
        )

    @staticmethod
    def _read_or_zeros_conv(cache_layer: Any, state_idx: int, b_orig: int, c_dim: int, k_sz: int, device: Any) -> Any:
        import torch

        if cache_layer.is_conv_states_initialized.get(state_idx, False) and cache_layer.has_previous_state.get(state_idx, False):
            t = cache_layer.conv_states[state_idx]
            if t is not None:
                return t.float()
        return torch.zeros((b_orig, c_dim, k_sz), dtype=torch.float32, device=device)

    @staticmethod
    def _write_conv_state(cache_layer: Any, state_idx: int, next_state_f32: Any, k_sz: int) -> None:
        cache_layer.conv_kernel_size[state_idx] = k_sz
        cache_layer.has_previous_state[state_idx] = True
        if cache_layer.is_conv_states_initialized.get(state_idx, False) and cache_layer.conv_states.get(state_idx) is not None:
            dst = cache_layer.conv_states[state_idx]
            dst.copy_(next_state_f32.to(dtype=dst.dtype))
        else:
            cache_layer.conv_states[state_idx] = next_state_f32.clone()
            cache_layer.device = next_state_f32.device
            cache_layer.dtype = next_state_f32.dtype
            cache_layer.is_conv_states_initialized[state_idx] = True

    def forward_layer_attn_and_post_conv_1tok(
        self,
        decoder_layer: Any,
        q_in: Any,
        k_in: Any,
        v_in: Any,
        position_ids: Any,
        cache: Any,
        cache_layer_idx: int,
    ) -> Any:
        b_orig, _, d_model = q_in.shape
        b_pad = pad_batch_bucket(b_orig)
        dev = q_in.device
        attn = decoder_layer.self_attn
        post_attn_conv = decoder_layer.post_attention_convolution
        cfg = self.text_config
        k_sz = int(cfg.conv_kernel_size)
        cache_layer = cache.layers[cache_layer_idx]

        q_pad = _pad_batch_dim(q_in, b_pad)
        k_pad = _pad_batch_dim(k_in, b_pad)
        v_pad = _pad_batch_dim(v_in, b_pad)
        pos_pad = _pad_batch_dim(position_ids, b_pad)

        c_kv = int(attn.num_key_value_heads * attn.head_dim)
        k_prev = _pad_batch_dim(self._read_or_zeros_conv(cache_layer, 0, b_orig, c_kv, k_sz, dev), b_pad)
        v_prev = _pad_batch_dim(self._read_or_zeros_conv(cache_layer, 1, b_orig, c_kv, k_sz, dev), b_pad)

        if attn.is_sliding:
            proj_fn = _get_compiled("swa_proj_conv", _swa_proj_and_conv_raw, dev, enabled=self.use_compile)
            q_st, k_st, v_st, k_next, v_next, rev_rel, sink_l = proj_fn(
                q_pad,
                k_pad,
                v_pad,
                k_prev,
                v_prev,
                attn.q_proj.linear.weight.detach(),
                attn.q_proj.norm.scale.detach(),
                attn.k_proj.linear.weight.detach(),
                attn.k_proj.sconv.conv1d.weight.detach().squeeze(1),
                _detach_tensor_arg(attn.k_proj.sconv.conv1d.bias),
                attn.v_proj.linear.weight.detach(),
                attn.v_proj.sconv.conv1d.weight.detach().squeeze(1),
                _detach_tensor_arg(attn.v_proj.sconv.conv1d.bias),
                attn.relative_position_bias.linear.weight.detach(),
                attn.relative_position_bias.norm.scale.detach(),
                attn.relative_position_bias.proj.detach(),
                attn.sink_proj.weight.detach(),
                int(attn.num_heads),
                int(attn.num_key_value_heads),
                int(attn.head_dim),
                int(cfg.d_rel),
                float(cfg.qk_l2_clip_threshold),
                float(cfg.rel_l2_clip_threshold),
                float(cfg.rms_norm_eps),
            )
            self._write_conv_state(cache_layer, 0, k_next[:b_orig], k_sz)
            self._write_conv_state(cache_layer, 1, v_next[:b_orig], k_sz)
            full_k, full_v = cache.update(k_st[:b_orig], v_st[:b_orig], cache_layer_idx)
            attn_out = self.swa_kernel.forward_decode_step(
                q_st[:b_orig],
                full_k,
                full_v,
                sink_l[:b_orig],
                rev_rel[:b_orig],
                valid_kv_len=int(full_k.shape[2]),
                scaling=float(attn.scaling),
            )
        else:
            proj_fn = _get_compiled(
                "global_proj_dyn_conv", _global_proj_and_dyn_conv_raw, dev, enabled=self.use_compile
            )
            q_st, k_st, v_st, k_next, v_next, rev_rel, sink_l = proj_fn(
                q_pad,
                k_pad,
                v_pad,
                pos_pad,
                k_prev,
                v_prev,
                attn.q_proj.linear.weight.detach(),
                attn.q_proj.norm.scale.detach(),
                attn.k_proj.linear.weight.detach(),
                attn.k_proj.sconv.static_weight.detach(),
                attn.k_proj.sconv.weight_proj.weight.detach(),
                attn.v_proj.linear.weight.detach(),
                attn.v_proj.sconv.static_weight.detach(),
                attn.v_proj.sconv.weight_proj.weight.detach(),
                attn.relative_position_bias.linear.weight.detach(),
                attn.relative_position_bias.norm.scale.detach(),
                attn.relative_position_bias.proj.detach(),
                attn.sink_proj.weight.detach(),
                int(attn.num_heads),
                int(attn.num_key_value_heads),
                int(attn.head_dim),
                int(cfg.d_rel),
                float(cfg.qk_l2_clip_threshold),
                float(cfg.rel_l2_clip_threshold),
                float(cfg.log_scaling_alpha),
                float(cfg.log_scaling_n_floor),
                float(cfg.rms_norm_eps),
            )
            self._write_conv_state(cache_layer, 0, k_next[:b_orig], k_sz)
            self._write_conv_state(cache_layer, 1, v_next[:b_orig], k_sz)
            full_k, full_v = cache.update(k_st[:b_orig], v_st[:b_orig], cache_layer_idx)
            attn_out = self.global_kernel.forward_decode_step(
                q_st[:b_orig],
                full_k,
                full_v,
                rev_rel[:b_orig],
                sink_l[:b_orig],
                scaling=float(attn.scaling),
            )

        p_prev = _pad_batch_dim(self._read_or_zeros_conv(cache_layer, 2, b_orig, d_model, k_sz, dev), b_pad)
        out_fn = _get_compiled("gated_out_post_conv", _gated_out_and_post_conv_raw, dev, enabled=self.use_compile)
        post_attn_out, p_next = out_fn(
            _pad_batch_dim(attn_out, b_pad),
            q_pad,
            p_prev,
            attn.o_proj.gate_proj.weight.detach(),
            attn.o_proj.linear.weight.detach(),
            post_attn_conv.conv1d.weight.detach().squeeze(1),
            _detach_tensor_arg(post_attn_conv.conv1d.bias),
        )
        self._write_conv_state(cache_layer, 2, p_next[:b_orig], k_sz)
        return post_attn_out[:b_orig]

    def forward_post_mlp_conv_1tok(
        self,
        decoder_layer: Any,
        mlp_out: Any,
        cache: Any,
        cache_layer_idx: int,
    ) -> Any:
        b_orig, _, d_model = mlp_out.shape
        b_pad = pad_batch_bucket(b_orig)
        dev = mlp_out.device
        k_sz = int(self.text_config.conv_kernel_size)
        cache_layer = cache.layers[cache_layer_idx]
        post_mlp_conv = decoder_layer.post_mlp_convolution

        m_prev = _pad_batch_dim(self._read_or_zeros_conv(cache_layer, 3, b_orig, d_model, k_sz, dev), b_pad)
        conv_fn = _get_compiled("post_mlp_short_conv", _short_conv_step_raw, dev, enabled=self.use_compile)
        out_pad, m_next = conv_fn(
            _pad_batch_dim(mlp_out, b_pad),
            m_prev,
            post_mlp_conv.conv1d.weight.detach().squeeze(1),
            _detach_tensor_arg(post_mlp_conv.conv1d.bias),
        )
        self._write_conv_state(cache_layer, 3, m_next[:b_orig], k_sz)
        return out_pad[:b_orig]


_CUDA_CAPABILITY_MAJOR_CACHE: dict[int, int] = {}


def _cuda_capability_major(device: Any) -> int:
    import torch

    if not getattr(device, "type", "").startswith("cuda"):
        return 0
    idx = 0 if getattr(device, "index", None) is None else int(device.index)
    cached = _CUDA_CAPABILITY_MAJOR_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        major = int(torch.cuda.get_device_capability(device)[0])
    except Exception:
        major = 0
    _CUDA_CAPABILITY_MAJOR_CACHE[idx] = major
    return major


def inkling_experts_bmm_forward(
    experts_mod: Any,
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
) -> Any:
    """Zero-sync `index_select + torch.bmm` MoE expert forward (`0.0` diff at `N=1`, `< 1.5e-4` `bf16` at `N=4`)."""
    import torch

    n_tok = int(hidden_states.shape[0])
    if n_tok == 0:
        return hidden_states.clone()
    d_model = int(hidden_states.shape[-1])
    gate_up_proj = experts_mod.gate_up_proj
    down_proj = experts_mod.down_proj
    num_experts = int(gate_up_proj.shape[0])
    k_top = int(top_k_index.shape[-1])
    if k_top == 0:
        return torch.zeros_like(hidden_states)

    valid = (top_k_index >= 0) & (top_k_index < num_experts)
    safe_idx = top_k_index.clamp(0, num_experts - 1)
    eff_wts = top_k_weights.float() * valid.float()

    w_dtype = gate_up_proj.dtype
    x_work = hidden_states.to(dtype=w_dtype) if hidden_states.dtype != w_dtype else hidden_states
    flat_idx = safe_idx.reshape(-1)

    gu_w = gate_up_proj.index_select(0, flat_idx)  # [N*K, 2*M, D]
    dn_w = down_proj.index_select(0, flat_idx)    # [N*K, D, M]
    x_rep = x_work.unsqueeze(1).expand(n_tok, k_top, d_model).reshape(n_tok * k_top, 1, d_model)

    gu = torch.bmm(x_rep, gu_w.transpose(1, 2)).squeeze(1)  # [N*K, 2*M]
    h = experts_mod._apply_gate(gu).to(dtype=w_dtype)       # [N*K, M]
    y_flat = torch.bmm(h.unsqueeze(1), dn_w.transpose(1, 2)).squeeze(1)  # [N*K, D]
    y = y_flat.view(n_tok, k_top, d_model).float()
    return (y * eff_wts.unsqueeze(-1)).sum(dim=1).to(dtype=hidden_states.dtype)


def inkling_experts_grouped_mm_forward(
    experts_mod: Any,
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
) -> Any:
    """Zero-copy, zero-sync `torch._grouped_mm` MoE expert forward (`0` HBM weight copies, `0` `.nonzero()` syncs)."""
    import torch

    n_tok = int(hidden_states.shape[0])
    if n_tok == 0:
        return hidden_states.clone()
    d_model = int(hidden_states.shape[-1])
    gate_up_proj = experts_mod.gate_up_proj
    down_proj = experts_mod.down_proj
    num_experts = int(gate_up_proj.shape[0])
    k_top = int(top_k_index.shape[-1])
    if k_top == 0:
        return torch.zeros_like(hidden_states)

    valid = (top_k_index >= 0) & (top_k_index < num_experts)
    safe_idx = top_k_index.clamp(0, num_experts - 1)
    eff_wts = top_k_weights.float() * valid.float()

    w_dtype = gate_up_proj.dtype
    x_work = hidden_states.to(dtype=w_dtype) if hidden_states.dtype != w_dtype else hidden_states

    flat_e = safe_idx.reshape(-1)
    order = torch.argsort(flat_e)
    sorted_e = flat_e.index_select(0, order)
    tok_ids = torch.div(order, k_top, rounding_mode="floor")
    sorted_x = x_work.index_select(0, tok_ids)

    if num_experts == 1:
        offs = torch.tensor([int(flat_e.numel())], device=hidden_states.device, dtype=torch.int32)
    else:
        counts = torch.histc(sorted_e.float(), bins=num_experts, min=0, max=num_experts - 1).round().to(torch.int32)
        offs = counts.cumsum(0).to(torch.int32)

    gu = torch._grouped_mm(sorted_x, gate_up_proj.transpose(1, 2), offs=offs)
    h = experts_mod._apply_gate(gu).to(dtype=w_dtype)
    sorted_w = eff_wts.reshape(-1).index_select(0, order).unsqueeze(-1)
    y = torch._grouped_mm(h, down_proj.transpose(1, 2), offs=offs).float() * sorted_w

    out = torch.zeros((n_tok, d_model), device=hidden_states.device, dtype=torch.float32)
    out.index_add_(0, tok_ids, y)
    return out.to(dtype=hidden_states.dtype)


def _inkling_experts_sync_free_dispatch(
    self: Any,
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
) -> Any:
    import torch

    n_tok = int(hidden_states.shape[0])
    if n_tok <= 1:
        return inkling_experts_bmm_forward(self, hidden_states, top_k_index, top_k_weights)
    w_dtype = self.gate_up_proj.dtype
    if (
        bool(getattr(hidden_states, "is_cuda", False))
        and hasattr(torch, "_grouped_mm")
        and w_dtype == torch.bfloat16
        and (n_tok > 8 or _cuda_capability_major(hidden_states.device) >= 8)
    ):
        return inkling_experts_grouped_mm_forward(self, hidden_states, top_k_index, top_k_weights)
    if (
        not bool(getattr(hidden_states, "is_cuda", False))
        and n_tok > 8
        and hasattr(torch, "_grouped_mm")
        and w_dtype in (torch.bfloat16, torch.float32)
    ):
        return inkling_experts_grouped_mm_forward(self, hidden_states, top_k_index, top_k_weights)
    return inkling_experts_bmm_forward(self, hidden_states, top_k_index, top_k_weights)


@dataclass(slots=True)
class ExpertsSyncFreePatchHandle:
    """Reversible handle restoring original `Inkling2LoopExperts.forward` across patched decoder layers."""

    _patched: list[tuple[Any, Any]]

    @property
    def num_patched_layers(self) -> int:
        return len(self._patched)

    def unpatch(self) -> None:
        while self._patched:
            exp_mod, orig_fwd = self._patched.pop()
            if orig_fwd is None:
                if "forward" in getattr(exp_mod, "__dict__", {}):
                    del exp_mod.__dict__["forward"]
            else:
                exp_mod.forward = orig_fwd
            if hasattr(exp_mod, "_portia_sync_free_patched"):
                delattr(exp_mod, "_portia_sync_free_patched")


def patch_inkling_experts_sync_free(text_model: Any) -> ExpertsSyncFreePatchHandle:
    """Replace stock `.nonzero()`/`torch.where` `Inkling2LoopExperts.forward` with zero-sync `bmm`/`_grouped_mm`."""
    import types
    import torch

    patched: list[tuple[Any, Any]] = []
    for lyr in getattr(text_model, "layers", ()) or ():
        mlp = getattr(lyr, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if experts is None or getattr(experts, "_portia_sync_free_patched", False):
            continue
        gu = getattr(experts, "gate_up_proj", None)
        dn = getattr(experts, "down_proj", None)
        if (
            isinstance(gu, torch.Tensor)
            and gu.ndim == 3
            and isinstance(dn, torch.Tensor)
            and dn.ndim == 3
            and hasattr(experts, "_apply_gate")
        ):
            orig_instance_fwd = experts.__dict__.get("forward")
            experts.forward = types.MethodType(_inkling_experts_sync_free_dispatch, experts)
            experts._portia_sync_free_patched = True
            patched.append((experts, orig_instance_fwd))
    return ExpertsSyncFreePatchHandle(patched)
