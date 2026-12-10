"""Fused in-SRAM `@triton.jit` `W4A16` (`NVFP4`) and `W8A16` (`MXFP8`) routed-expert MoE
matmul + `SoftcappedSwiGLU` kernels for `MmapLazyCompressedExperts` (`0` intermediate BF16
`[M, 2*I, D]` or `[M, D, I]` weight writes/reads to DRAM, portable across `SM 7.5 .. SM 10.0`
and `$0` CPU `TRITON_INTERPRET=1`).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_dequant import (
    HAS_TRITON,
    _resolve_launch_kernel,
    _triton_sigmoid_f32,
    _triton_tanh_f32,
    can_use_triton_gather_dequant,
    tl,
    triton,
)


def can_use_triton_fused_moe(device: torch.device, dtype: torch.dtype) -> bool:
    """Return `True` when fused in-SRAM `NVFP4`/`MXFP8` MoE kernels can execute on `(device, dtype)`."""
    return can_use_triton_gather_dequant(device, dtype)


def _normalize_softcap(raw_cap: Any) -> float | None:
    if raw_cap is None:
        return None
    val = float(raw_cap)
    return val if val > 0.0 else None


def resolve_swiglu_softcaps(experts_mod: Any) -> tuple[float | None, float | None] | None:
    """Resolve `(gate_cap, up_cap)` for fused `SwiGLU` (`(4.0, 25.0)` for `Inkling2LoopSoftcappedSwiGLU`,
    `(None, None)` for standard `SiLU`), or return `None` if an opaque custom `_apply_gate` hook is bound."""
    inst_dict = getattr(experts_mod, "__dict__", {})
    if "_apply_gate" in inst_dict and not bool(getattr(experts_mod, "_portia_fast_norm_gate_patched", False)):
        return None
    act_fn = getattr(experts_mod, "act_fn", None)
    if act_fn is not None and (
        getattr(act_fn, "_forward_hooks", None) or getattr(act_fn, "_forward_pre_hooks", None)
    ):
        return None
    if "_gate_cap" in inst_dict or "_up_cap" in inst_dict:
        return (
            _normalize_softcap(getattr(experts_mod, "_gate_cap", None)),
            _normalize_softcap(getattr(experts_mod, "_up_cap", None)),
        )
    if act_fn is None:
        return None
    if hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap"):
        g_raw = getattr(getattr(act_fn, "gate_softcap", None), "softcap", None)
        u_raw = getattr(getattr(act_fn, "up_softcap", None), "softcap", None)
        return (_normalize_softcap(g_raw), _normalize_softcap(u_raw))
    if isinstance(act_fn, nn.SiLU) or act_fn is F.silu:
        return (None, None)
    return None


def _as_contiguous_u8_slab(t: torch.Tensor) -> torch.Tensor:
    b = t.view(torch.uint8) if t.dtype != torch.uint8 else t
    return b if b.stride(-1) == 1 else b.contiguous()


def _as_contiguous_valid_u8(valid_mask: torch.Tensor) -> torch.Tensor:
    v = valid_mask.reshape(-1)
    if v.dtype == torch.bool and v.is_contiguous():
        return v.view(torch.uint8)
    if v.dtype == torch.uint8 and v.is_contiguous():
        return v
    return (v != 0).to(dtype=torch.uint8).contiguous()


def _as_contiguous_i64_1d(idx: torch.Tensor) -> torch.Tensor:
    flat = idx.reshape(-1)
    return flat if (flat.dtype == torch.int64 and flat.is_contiguous()) else flat.to(dtype=torch.int64).contiguous()


if HAS_TRITON:

    @triton.jit
    def _fused_nvfp4_gate_up_swiglu_kernel(
        x_ptr, w_ptr, s_ptr, factor_ptr, e2m1_lut_ptr, fp8_lut_ptr, idx_ptr, valid_ptr, out_ptr,
        i_dim, c_half, top_k, num_k_tiles, stride_xt, stride_we, stride_wr, stride_se, stride_sr, stride_om,
        c1, c2, INTERLEAVE: tl.constexpr, HAS_GATE_CAP: tl.constexpr, HAS_UP_CAP: tl.constexpr,
        BLOCK_I: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1).to(tl.int64)

        i_dim_i64 = i_dim.to(tl.int64)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
        mask_i = offs_i < i_dim_i64

        is_valid = tl.load(valid_ptr + pid_m).to(tl.int32) != 0
        tok_id = pid_m // top_k.to(tl.int64)
        e_id = tl.load(idx_ptr + pid_m).to(tl.int64)
        fac = tl.load(factor_ptr + e_id).to(tl.float32)

        src_r_g = (2 * offs_i) if INTERLEAVE else offs_i
        src_r_u = (2 * offs_i + 1) if INTERLEAVE else (i_dim_i64 + offs_i)

        w_e_base = w_ptr + e_id * stride_we
        s_e_base = s_ptr + e_id * stride_se
        wg_row_ptrs = w_e_base + src_r_g[:, None] * stride_wr
        wu_row_ptrs = w_e_base + src_r_u[:, None] * stride_wr
        sg_row_ptrs = s_e_base + src_r_g[:, None] * stride_sr
        su_row_ptrs = s_e_base + src_r_u[:, None] * stride_sr
        x_row_ptr = x_ptr + tok_id * stride_xt

        acc_g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_I,), dtype=tl.float32)

        n_tiles = tl.where(is_valid, num_k_tiles, 0)
        for t in range(0, n_tiles):
            offs_h = t * BLOCK_HALF + tl.arange(0, BLOCK_HALF)
            mask_h = offs_h < c_half
            mask_2d = mask_i[:, None] & mask_h[None, :]
            offs_s = offs_h >> 3

            x_lo = tl.load(x_row_ptr + (2 * offs_h), mask=mask_h, other=0.0).to(tl.float32)
            x_hi = tl.load(x_row_ptr + (2 * offs_h + 1), mask=mask_h, other=0.0).to(tl.float32)

            pg = tl.load(wg_row_ptrs + offs_h[None, :], mask=mask_2d, other=0).to(tl.int32)
            sg = tl.load(sg_row_ptrs + offs_s[None, :], mask=mask_2d, other=0).to(tl.int32)
            bg_scale = tl.load(fp8_lut_ptr + sg).to(tl.float32)
            eg_lo = tl.load(e2m1_lut_ptr + (pg & 0xF)).to(tl.float32)
            eg_hi = tl.load(e2m1_lut_ptr + ((pg >> 4) & 0xF)).to(tl.float32)
            wg_lo = ((eg_lo * bg_scale) * fac).to(x_ptr.dtype.element_ty).to(tl.float32)
            wg_hi = ((eg_hi * bg_scale) * fac).to(x_ptr.dtype.element_ty).to(tl.float32)
            acc_g += tl.sum(wg_lo * x_lo[None, :] + wg_hi * x_hi[None, :], axis=1)

            pu = tl.load(wu_row_ptrs + offs_h[None, :], mask=mask_2d, other=0).to(tl.int32)
            su = tl.load(su_row_ptrs + offs_s[None, :], mask=mask_2d, other=0).to(tl.int32)
            bu_scale = tl.load(fp8_lut_ptr + su).to(tl.float32)
            eu_lo = tl.load(e2m1_lut_ptr + (pu & 0xF)).to(tl.float32)
            eu_hi = tl.load(e2m1_lut_ptr + ((pu >> 4) & 0xF)).to(tl.float32)
            wu_lo = ((eu_lo * bu_scale) * fac).to(x_ptr.dtype.element_ty).to(tl.float32)
            wu_hi = ((eu_hi * bu_scale) * fac).to(x_ptr.dtype.element_ty).to(tl.float32)
            acc_u += tl.sum(wu_lo * x_lo[None, :] + wu_hi * x_hi[None, :], axis=1)

        acc_g = acc_g.to(x_ptr.dtype.element_ty).to(tl.float32)
        acc_u = acc_u.to(x_ptr.dtype.element_ty).to(tl.float32)
        g_term = (_triton_tanh_f32(acc_g / c1) * c1) if HAS_GATE_CAP else acc_g
        u_term = (_triton_tanh_f32(acc_u / c2) * c2) if HAS_UP_CAP else acc_u
        act_f32 = tl.where(is_valid, g_term * _triton_sigmoid_f32(acc_g) * u_term, 0.0)
        tl.store(out_ptr + pid_m * stride_om + offs_i, act_f32.to(out_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _fused_mxfp8_gate_up_swiglu_kernel(
        x_ptr, w_ptr, s_ptr, fp8_lut_ptr, exp2_lut_ptr, idx_ptr, valid_ptr, out_ptr,
        i_dim, k_cols, top_k, num_k_tiles, stride_xt, stride_we, stride_wr, stride_se, stride_sr, stride_om,
        c1, c2, INTERLEAVE: tl.constexpr, HAS_GATE_CAP: tl.constexpr, HAS_UP_CAP: tl.constexpr,
        BLOCK_I: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1).to(tl.int64)

        i_dim_i64 = i_dim.to(tl.int64)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
        mask_i = offs_i < i_dim_i64

        is_valid = tl.load(valid_ptr + pid_m).to(tl.int32) != 0
        tok_id = pid_m // top_k.to(tl.int64)
        e_id = tl.load(idx_ptr + pid_m).to(tl.int64)

        src_r_g = (2 * offs_i) if INTERLEAVE else offs_i
        src_r_u = (2 * offs_i + 1) if INTERLEAVE else (i_dim_i64 + offs_i)

        w_e_base = w_ptr + e_id * stride_we
        s_e_base = s_ptr + e_id * stride_se
        wg_row_ptrs = w_e_base + src_r_g[:, None] * stride_wr
        wu_row_ptrs = w_e_base + src_r_u[:, None] * stride_wr
        sg_row_ptrs = s_e_base + src_r_g[:, None] * stride_sr
        su_row_ptrs = s_e_base + src_r_u[:, None] * stride_sr
        x_row_ptr = x_ptr + tok_id * stride_xt

        acc_g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_I,), dtype=tl.float32)

        n_tiles = tl.where(is_valid, num_k_tiles, 0)
        for t in range(0, n_tiles):
            offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
            mask_k = offs_k < k_cols
            mask_2d = mask_i[:, None] & mask_k[None, :]
            offs_s = offs_k >> 5

            x_vec = tl.load(x_row_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)

            wg_b = tl.load(wg_row_ptrs + offs_k[None, :], mask=mask_2d, other=0).to(tl.int32)
            sg_b = tl.load(sg_row_ptrs + offs_s[None, :], mask=mask_2d, other=0).to(tl.int32)
            wg_val = (
                tl.load(fp8_lut_ptr + wg_b).to(tl.float32) * tl.load(exp2_lut_ptr + sg_b).to(tl.float32)
            ).to(x_ptr.dtype.element_ty).to(tl.float32)
            acc_g += tl.sum(wg_val * x_vec[None, :], axis=1)

            wu_b = tl.load(wu_row_ptrs + offs_k[None, :], mask=mask_2d, other=0).to(tl.int32)
            su_b = tl.load(su_row_ptrs + offs_s[None, :], mask=mask_2d, other=0).to(tl.int32)
            wu_val = (
                tl.load(fp8_lut_ptr + wu_b).to(tl.float32) * tl.load(exp2_lut_ptr + su_b).to(tl.float32)
            ).to(x_ptr.dtype.element_ty).to(tl.float32)
            acc_u += tl.sum(wu_val * x_vec[None, :], axis=1)

        acc_g = acc_g.to(x_ptr.dtype.element_ty).to(tl.float32)
        acc_u = acc_u.to(x_ptr.dtype.element_ty).to(tl.float32)
        g_term = (_triton_tanh_f32(acc_g / c1) * c1) if HAS_GATE_CAP else acc_g
        u_term = (_triton_tanh_f32(acc_u / c2) * c2) if HAS_UP_CAP else acc_u
        act_f32 = tl.where(is_valid, g_term * _triton_sigmoid_f32(acc_g) * u_term, 0.0)
        tl.store(out_ptr + pid_m * stride_om + offs_i, act_f32.to(out_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _fused_nvfp4_down_proj_kernel(
        act_ptr, w_ptr, s_ptr, factor_ptr, e2m1_lut_ptr, fp8_lut_ptr, idx_ptr, valid_ptr,
        scaled_weights_ptr, out_ptr, d_dim, c_half, num_i_tiles, stride_am, stride_we, stride_wr,
        stride_se, stride_sr, stride_om, BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d_dim.to(tl.int64)

        is_valid = tl.load(valid_ptr + pid_m).to(tl.int32) != 0
        w_m = tl.load(scaled_weights_ptr + pid_m).to(tl.float32)
        e_id = tl.load(idx_ptr + pid_m).to(tl.int64)
        fac = tl.load(factor_ptr + e_id).to(tl.float32)

        wd_row_ptrs = w_ptr + e_id * stride_we + offs_d[:, None] * stride_wr
        sd_row_ptrs = s_ptr + e_id * stride_se + offs_d[:, None] * stride_sr
        act_row_ptr = act_ptr + pid_m * stride_am

        acc_d = tl.zeros((BLOCK_D,), dtype=tl.float32)

        n_tiles = tl.where(is_valid, num_i_tiles, 0)
        for t in range(0, n_tiles):
            offs_h = t * BLOCK_HALF + tl.arange(0, BLOCK_HALF)
            mask_h = offs_h < c_half
            mask_2d = mask_d[:, None] & mask_h[None, :]
            offs_s = offs_h >> 3

            act_lo = tl.load(act_row_ptr + (2 * offs_h), mask=mask_h, other=0.0).to(tl.float32)
            act_hi = tl.load(act_row_ptr + (2 * offs_h + 1), mask=mask_h, other=0.0).to(tl.float32)

            pd = tl.load(wd_row_ptrs + offs_h[None, :], mask=mask_2d, other=0).to(tl.int32)
            sd = tl.load(sd_row_ptrs + offs_s[None, :], mask=mask_2d, other=0).to(tl.int32)
            bd_scale = tl.load(fp8_lut_ptr + sd).to(tl.float32)
            ed_lo = tl.load(e2m1_lut_ptr + (pd & 0xF)).to(tl.float32)
            ed_hi = tl.load(e2m1_lut_ptr + ((pd >> 4) & 0xF)).to(tl.float32)
            wd_lo = ((ed_lo * bd_scale) * fac).to(act_ptr.dtype.element_ty).to(tl.float32)
            wd_hi = ((ed_hi * bd_scale) * fac).to(act_ptr.dtype.element_ty).to(tl.float32)
            acc_d += tl.sum(wd_lo * act_lo[None, :] + wd_hi * act_hi[None, :], axis=1)

        down_dt = acc_d.to(act_ptr.dtype.element_ty).to(tl.float32)
        out_f32 = tl.where(is_valid, down_dt * w_m, 0.0)
        tl.store(out_ptr + pid_m * stride_om + offs_d, out_f32, mask=mask_d)

    @triton.jit
    def _fused_mxfp8_down_proj_kernel(
        act_ptr, w_ptr, s_ptr, fp8_lut_ptr, exp2_lut_ptr, idx_ptr, valid_ptr,
        scaled_weights_ptr, out_ptr, d_dim, i_cols, num_i_tiles, stride_am, stride_we, stride_wr,
        stride_se, stride_sr, stride_om, BLOCK_D: tl.constexpr, BLOCK_I_TILE: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d_dim.to(tl.int64)

        is_valid = tl.load(valid_ptr + pid_m).to(tl.int32) != 0
        w_m = tl.load(scaled_weights_ptr + pid_m).to(tl.float32)
        e_id = tl.load(idx_ptr + pid_m).to(tl.int64)

        wd_row_ptrs = w_ptr + e_id * stride_we + offs_d[:, None] * stride_wr
        sd_row_ptrs = s_ptr + e_id * stride_se + offs_d[:, None] * stride_sr
        act_row_ptr = act_ptr + pid_m * stride_am

        acc_d = tl.zeros((BLOCK_D,), dtype=tl.float32)

        n_tiles = tl.where(is_valid, num_i_tiles, 0)
        for t in range(0, n_tiles):
            offs_k = t * BLOCK_I_TILE + tl.arange(0, BLOCK_I_TILE)
            mask_k = offs_k < i_cols
            mask_2d = mask_d[:, None] & mask_k[None, :]
            offs_s = offs_k >> 5

            act_vec = tl.load(act_row_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)

            wd_b = tl.load(wd_row_ptrs + offs_k[None, :], mask=mask_2d, other=0).to(tl.int32)
            sd_b = tl.load(sd_row_ptrs + offs_s[None, :], mask=mask_2d, other=0).to(tl.int32)
            wd_val = (
                tl.load(fp8_lut_ptr + wd_b).to(tl.float32) * tl.load(exp2_lut_ptr + sd_b).to(tl.float32)
            ).to(act_ptr.dtype.element_ty).to(tl.float32)
            acc_d += tl.sum(wd_val * act_vec[None, :], axis=1)

        down_dt = acc_d.to(act_ptr.dtype.element_ty).to(tl.float32)
        out_f32 = tl.where(is_valid, down_dt * w_m, 0.0)
        tl.store(out_ptr + pid_m * stride_om + offs_d, out_f32, mask=mask_d)


def fused_nvfp4_gate_up_swiglu(
    x_2d: torch.Tensor,
    safe_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    w13_factor_f32: torch.Tensor,
    e2m1_lut16_f32: torch.Tensor,
    fp8_lut256_f32: torch.Tensor,
    *,
    top_k: int,
    interleave: bool,
    gate_cap: float | None = 4.0,
    up_cap: float | None = 25.0,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """In-SRAM `NVFP4` `gate_up` dequant + matmul + `(Softcapped)SwiGLU` -> `[M, I]` (`0` BF16 weight writes)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fused_nvfp4_gate_up_swiglu")
    w_bytes, s_bytes = _as_contiguous_u8_slab(w13_u8), _as_contiguous_u8_slab(w13_scale_u8)
    _, two_i, c_half = (int(v) for v in w_bytes.shape)
    i_dim = two_i // 2
    dt = compute_dtype if compute_dtype is not None else x_2d.dtype
    idx_1d, val_u8 = _as_contiguous_i64_1d(safe_idx), _as_contiguous_valid_u8(valid_mask)
    m_count = int(idx_1d.numel())
    out = torch.empty((m_count, i_dim), dtype=dt, device=w_bytes.device)
    if m_count == 0 or i_dim == 0 or c_half == 0 or top_k <= 0:
        return out.zero_()

    x_in = x_2d.to(dtype=dt) if x_2d.dtype != dt else x_2d
    if x_in.stride(-1) != 1:
        x_in = x_in.contiguous()
    if int(x_in.shape[-1]) != 2 * c_half:
        raise ValueError(f"x_2d hidden_dim {int(x_in.shape[-1])} != 2 * c_half ({2 * c_half})")

    fac = w13_factor_f32.reshape(-1).contiguous()
    e2m1_lut, fp8_lut = e2m1_lut16_f32.contiguous(), fp8_lut256_f32.contiguous()
    has_g = gate_cap is not None and float(gate_cap) > 0.0
    has_u = up_cap is not None and float(up_cap) > 0.0
    c1, c2 = (float(gate_cap) if has_g else 1.0), (float(up_cap) if has_u else 1.0)
    block_i = 16 if i_dim >= 16 else max(4, int(triton.next_power_of_2(i_dim)))
    block_half = 128 if c_half >= 128 else max(16, int(triton.next_power_of_2(c_half)))
    kern = _resolve_launch_kernel(_fused_nvfp4_gate_up_swiglu_kernel, w_bytes.device)
    kern[(m_count, triton.cdiv(i_dim, block_i))](
        x_in, w_bytes, s_bytes, fac, e2m1_lut, fp8_lut, idx_1d, val_u8, out,
        i_dim, c_half, int(top_k), int(triton.cdiv(c_half, block_half)),
        x_in.stride(0), w_bytes.stride(0), w_bytes.stride(1), s_bytes.stride(0), s_bytes.stride(1), out.stride(0),
        c1, c2, INTERLEAVE=bool(interleave), HAS_GATE_CAP=has_g, HAS_UP_CAP=has_u,
        BLOCK_I=block_i, BLOCK_HALF=block_half, num_warps=4,
    )
    return out


def fused_mxfp8_gate_up_swiglu(
    x_2d: torch.Tensor,
    safe_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    fp8_lut256_f32: torch.Tensor,
    exp2_lut256_f32: torch.Tensor,
    *,
    top_k: int,
    interleave: bool,
    gate_cap: float | None = 4.0,
    up_cap: float | None = 25.0,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """In-SRAM `MXFP8` `gate_up` dequant + matmul + `(Softcapped)SwiGLU` -> `[M, I]` (`0` BF16 weight writes)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fused_mxfp8_gate_up_swiglu")
    w_bytes, s_bytes = _as_contiguous_u8_slab(w13_u8), _as_contiguous_u8_slab(w13_scale_u8)
    _, two_i, k_cols = (int(v) for v in w_bytes.shape)
    i_dim = two_i // 2
    dt = compute_dtype if compute_dtype is not None else x_2d.dtype
    idx_1d, val_u8 = _as_contiguous_i64_1d(safe_idx), _as_contiguous_valid_u8(valid_mask)
    m_count = int(idx_1d.numel())
    out = torch.empty((m_count, i_dim), dtype=dt, device=w_bytes.device)
    if m_count == 0 or i_dim == 0 or k_cols == 0 or top_k <= 0:
        return out.zero_()

    x_in = x_2d.to(dtype=dt) if x_2d.dtype != dt else x_2d
    if x_in.stride(-1) != 1:
        x_in = x_in.contiguous()
    if int(x_in.shape[-1]) != k_cols:
        raise ValueError(f"x_2d hidden_dim {int(x_in.shape[-1])} != k_cols ({k_cols})")

    fp8_lut, exp2_lut = fp8_lut256_f32.contiguous(), exp2_lut256_f32.contiguous()
    has_g = gate_cap is not None and float(gate_cap) > 0.0
    has_u = up_cap is not None and float(up_cap) > 0.0
    c1, c2 = (float(gate_cap) if has_g else 1.0), (float(up_cap) if has_u else 1.0)
    block_i = 16 if i_dim >= 16 else max(4, int(triton.next_power_of_2(i_dim)))
    block_k = 128 if k_cols >= 128 else max(32, int(triton.next_power_of_2(k_cols)))
    kern = _resolve_launch_kernel(_fused_mxfp8_gate_up_swiglu_kernel, w_bytes.device)
    kern[(m_count, triton.cdiv(i_dim, block_i))](
        x_in, w_bytes, s_bytes, fp8_lut, exp2_lut, idx_1d, val_u8, out,
        i_dim, k_cols, int(top_k), int(triton.cdiv(k_cols, block_k)),
        x_in.stride(0), w_bytes.stride(0), w_bytes.stride(1), s_bytes.stride(0), s_bytes.stride(1), out.stride(0),
        c1, c2, INTERLEAVE=bool(interleave), HAS_GATE_CAP=has_g, HAS_UP_CAP=has_u,
        BLOCK_I=block_i, BLOCK_K=block_k, num_warps=4,
    )
    return out


def fused_nvfp4_down_proj(
    act_2d: torch.Tensor,
    safe_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    scaled_weights_f32: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    w2_factor_f32: torch.Tensor,
    e2m1_lut16_f32: torch.Tensor,
    fp8_lut256_f32: torch.Tensor,
) -> torch.Tensor:
    """In-SRAM `NVFP4` `down_proj` dequant + matmul + router-weight scaling -> `[M, D]` `float32`."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fused_nvfp4_down_proj")
    w_bytes, s_bytes = _as_contiguous_u8_slab(w2_u8), _as_contiguous_u8_slab(w2_scale_u8)
    _, d_dim, c_half = (int(v) for v in w_bytes.shape)
    idx_1d, val_u8 = _as_contiguous_i64_1d(safe_idx), _as_contiguous_valid_u8(valid_mask)
    sw_1d = scaled_weights_f32.reshape(-1)
    if sw_1d.dtype != torch.float32 or not sw_1d.is_contiguous():
        sw_1d = sw_1d.to(dtype=torch.float32).contiguous()

    m_count = int(idx_1d.numel())
    out = torch.empty((m_count, d_dim), dtype=torch.float32, device=w_bytes.device)
    if m_count == 0 or d_dim == 0 or c_half == 0:
        return out.zero_()

    act_in = act_2d if act_2d.stride(-1) == 1 else act_2d.contiguous()
    if int(act_in.shape[-1]) != 2 * c_half:
        raise ValueError(f"act_2d intermediate_dim {int(act_in.shape[-1])} != 2 * c_half ({2 * c_half})")

    fac = w2_factor_f32.reshape(-1).contiguous()
    e2m1_lut, fp8_lut = e2m1_lut16_f32.contiguous(), fp8_lut256_f32.contiguous()
    block_d = 32 if d_dim >= 32 else max(4, int(triton.next_power_of_2(d_dim)))
    block_half = 128 if c_half >= 128 else max(16, int(triton.next_power_of_2(c_half)))
    kern = _resolve_launch_kernel(_fused_nvfp4_down_proj_kernel, w_bytes.device)
    kern[(m_count, triton.cdiv(d_dim, block_d))](
        act_in, w_bytes, s_bytes, fac, e2m1_lut, fp8_lut, idx_1d, val_u8, sw_1d, out,
        d_dim, c_half, int(triton.cdiv(c_half, block_half)),
        act_in.stride(0), w_bytes.stride(0), w_bytes.stride(1), s_bytes.stride(0), s_bytes.stride(1), out.stride(0),
        BLOCK_D=block_d, BLOCK_HALF=block_half, num_warps=4,
    )
    return out


def fused_mxfp8_down_proj(
    act_2d: torch.Tensor,
    safe_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    scaled_weights_f32: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    fp8_lut256_f32: torch.Tensor,
    exp2_lut256_f32: torch.Tensor,
) -> torch.Tensor:
    """In-SRAM `MXFP8` `down_proj` dequant + matmul + router-weight scaling -> `[M, D]` `float32`."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fused_mxfp8_down_proj")
    w_bytes, s_bytes = _as_contiguous_u8_slab(w2_u8), _as_contiguous_u8_slab(w2_scale_u8)
    _, d_dim, i_cols = (int(v) for v in w_bytes.shape)
    idx_1d, val_u8 = _as_contiguous_i64_1d(safe_idx), _as_contiguous_valid_u8(valid_mask)
    sw_1d = scaled_weights_f32.reshape(-1)
    if sw_1d.dtype != torch.float32 or not sw_1d.is_contiguous():
        sw_1d = sw_1d.to(dtype=torch.float32).contiguous()

    m_count = int(idx_1d.numel())
    out = torch.empty((m_count, d_dim), dtype=torch.float32, device=w_bytes.device)
    if m_count == 0 or d_dim == 0 or i_cols == 0:
        return out.zero_()

    act_in = act_2d if act_2d.stride(-1) == 1 else act_2d.contiguous()
    if int(act_in.shape[-1]) != i_cols:
        raise ValueError(f"act_2d intermediate_dim {int(act_in.shape[-1])} != i_cols ({i_cols})")

    fp8_lut, exp2_lut = fp8_lut256_f32.contiguous(), exp2_lut256_f32.contiguous()
    block_d = 32 if d_dim >= 32 else max(4, int(triton.next_power_of_2(d_dim)))
    block_i_tile = 128 if i_cols >= 128 else max(32, int(triton.next_power_of_2(i_cols)))
    kern = _resolve_launch_kernel(_fused_mxfp8_down_proj_kernel, w_bytes.device)
    kern[(m_count, triton.cdiv(d_dim, block_d))](
        act_in, w_bytes, s_bytes, fp8_lut, exp2_lut, idx_1d, val_u8, sw_1d, out,
        d_dim, i_cols, int(triton.cdiv(i_cols, block_i_tile)),
        act_in.stride(0), w_bytes.stride(0), w_bytes.stride(1), s_bytes.stride(0), s_bytes.stride(1), out.stride(0),
        BLOCK_D=block_d, BLOCK_I_TILE=block_i_tile, num_warps=4,
    )
    return out


def try_triton_fused_pinned_moe_slice(
    experts_mod: Any,
    x_slice: torch.Tensor,
    safe_idx_slice: torch.Tensor,
    valid_slice: torch.Tensor,
    w_slice: torch.Tensor,
    *,
    top_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Execute 2-stage fused in-SRAM `NVFP4`/`MXFP8` MoE slice when pinned without overlays or active input grads;
    return `None` to fall back cleanly to `_dequantize_proj_tensor + torch.bmm`."""
    if bool(experts_mod._gate_up_overlays or experts_mod._down_overlays):
        return None
    if torch.is_grad_enabled() and x_slice.requires_grad:
        return None
    fmt, dt, dev = experts_mod.compression_format, experts_mod.target_dtype, x_slice.device
    if fmt not in ("nvfp4", "mxfp8") or not can_use_triton_fused_moe(dev, dt):
        return None
    caps = resolve_swiglu_softcaps(experts_mod)
    if caps is None:
        return None

    gate_cap, up_cap = caps
    n_tok, d_model = int(x_slice.shape[0]), int(x_slice.shape[1])
    scaled_w = (w_slice.reshape(-1).float() * valid_slice.reshape(-1).float()).contiguous()
    interleave = bool(experts_mod._w13_needs_interleave)

    if fmt == "nvfp4":
        act = fused_nvfp4_gate_up_swiglu(
            x_slice, safe_idx_slice, valid_slice, experts_mod._pinned_w13, experts_mod._pinned_w13_scale,
            experts_mod._w13_factor, experts_mod._e2m1_16_lut, experts_mod._fp8_to_dt_lut,
            top_k=top_k, interleave=interleave, gate_cap=gate_cap, up_cap=up_cap, compute_dtype=dt,
        )
        down_w = fused_nvfp4_down_proj(
            act, safe_idx_slice, valid_slice, scaled_w, experts_mod._pinned_w2, experts_mod._pinned_w2_scale,
            experts_mod._w2_factor, experts_mod._e2m1_16_lut, experts_mod._fp8_to_dt_lut,
        )
    else:
        act = fused_mxfp8_gate_up_swiglu(
            x_slice, safe_idx_slice, valid_slice, experts_mod._pinned_w13, experts_mod._pinned_w13_scale,
            experts_mod._fp8_to_dt_lut, experts_mod._u8_exp2_lut,
            top_k=top_k, interleave=interleave, gate_cap=gate_cap, up_cap=up_cap, compute_dtype=dt,
        )
        down_w = fused_mxfp8_down_proj(
            act, safe_idx_slice, valid_slice, scaled_w, experts_mod._pinned_w2, experts_mod._pinned_w2_scale,
            experts_mod._fp8_to_dt_lut, experts_mod._u8_exp2_lut,
        )
    return down_w.view(n_tok, top_k, d_model).sum(dim=1).to(dtype=out_dtype)
