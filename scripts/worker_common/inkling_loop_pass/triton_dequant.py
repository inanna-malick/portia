"""1-pass SRAM `@triton.jit` gather-dequant-interleave, fused `SoftcappedSwiGLU`, and fused
`MessageGate` kernels for `Inkling2Loop` (`0` intermediate `_index_select_dim0` DRAM copies,
`0.0` BF16 dequant bit-drift, portable across `SM 7.5 .. SM 10.0` and `TRITON_INTERPRET=1`).
"""
from __future__ import annotations

import math
import os
from typing import Any

import torch

if os.environ.get("PORTIA_TRITON_CPU_INTERPRET", "").strip() == "1":
    os.environ.setdefault("TRITON_INTERPRET", "1")

try:
    import triton
    import triton.language as tl

    HAS_TRITON: bool = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_CPU_INTERP_CACHE: dict[Any, Any] = {}
_INTERP_BF16_RNE_INSTALLED: bool = False


def _ensure_triton_interpret_bf16_rne() -> None:
    """Align Triton's Python CPU interpreter `fp32 -> bf16` downcast with GPU PTX `cvt.rn.bf16.f32` (IEEE RNE)."""
    global _INTERP_BF16_RNE_INSTALLED
    if _INTERP_BF16_RNE_INSTALLED or not HAS_TRITON:
        return
    import numpy as np
    from triton.runtime import interpreter as _ti

    if getattr(_ti.InterpreterBuilder, "_portia_bf16_rne_patched", False):
        _INTERP_BF16_RNE_INSTALLED = True
        return

    orig_cast_impl = _ti.InterpreterBuilder.cast_impl
    orig_fp_to_fp = _ti.InterpreterBuilder.create_fp_to_fp
    rtne_mode = getattr(getattr(_ti, "_ir", None), "ROUNDING_MODE", None)
    rtne_enum = getattr(rtne_mode, "RTNE", None)

    def _f32_np_to_bf16_handle(arr: Any, dst_scalar: Any) -> Any:
        contig = np.ascontiguousarray(arr, dtype=np.float32)
        u16 = torch.from_numpy(contig).to(torch.bfloat16).view(torch.uint16).numpy().copy()
        return _ti.TensorHandle(u16.reshape(arr.shape), dst_scalar)

    def _patched_cast_impl(self_b: Any, src: Any, dst_type: Any) -> Any:
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            return _f32_np_to_bf16_handle(src.data, dst_type.scalar)
        return orig_cast_impl(self_b, src, dst_type)

    def _patched_create_fp_to_fp(self_b: Any, src: Any, dst_type: Any, rounding_mode: Any) -> Any:
        if (
            src.dtype.scalar == tl.float32
            and dst_type.scalar == tl.bfloat16
            and rounding_mode in (None, rtne_enum)
        ):
            return _f32_np_to_bf16_handle(src.data, dst_type.scalar)
        return orig_fp_to_fp(self_b, src, dst_type, rounding_mode)

    _ti.InterpreterBuilder.cast_impl = _patched_cast_impl
    _ti.InterpreterBuilder.create_fp_to_fp = _patched_create_fp_to_fp
    _ti.InterpreterBuilder._portia_bf16_rne_patched = True  # type: ignore[attr-defined]
    _INTERP_BF16_RNE_INSTALLED = True


if HAS_TRITON and bool(getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret):
    _ensure_triton_interpret_bf16_rne()


def can_use_triton_gather_dequant(device: torch.device, dtype: torch.dtype) -> bool:
    """Return `True` when 1-pass Triton gather-dequant-interleave can execute on `(device, dtype)`."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    return bool(
        HAS_TRITON
        and dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (
            dev.type == "cuda"
            or os.environ.get("PORTIA_TRITON_CPU_INTERPRET", "").strip() == "1"
        )
    )


def can_use_triton_fast_kernels(device: torch.device) -> bool:
    """Return `True` when 1-pass Triton fused SwiGLU, MessageGate, and ShortConv kernels can run on `device`."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    return bool(
        HAS_TRITON
        and (
            dev.type == "cuda"
            or os.environ.get("PORTIA_TRITON_FAST_KERNELS_CPU_INTERPRET", "").strip() == "1"
        )
    )


def _resolve_launch_kernel(kernel: Any, device: torch.device) -> Any:
    if device.type == "cpu":
        os.environ.setdefault("TRITON_INTERPRET", "1")
        _ensure_triton_interpret_bf16_rne()
        from triton.runtime.interpreter import InterpretedFunction

        if isinstance(kernel, InterpretedFunction):
            return kernel
        cached = _CPU_INTERP_CACHE.get(kernel)
        if cached is None:
            cached = InterpretedFunction(kernel.fn)
            _CPU_INTERP_CACHE[kernel] = cached
        return cached
    if bool(getattr(triton.knobs.runtime, "interpret", False)):
        _ensure_triton_interpret_bf16_rne()
    return kernel


if HAS_TRITON:

    @triton.jit
    def _nvfp4_gather_dequant_kernel(
        w_ptr,
        s_ptr,
        factor_ptr,
        e2m1_lut_ptr,
        fp8_lut_ptr,
        idx_ptr,
        out_ptr,
        rows,
        c_half,
        stride_we,
        stride_wr,
        stride_se,
        stride_sr,
        stride_om,
        stride_or,
        INTERLEAVE: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid_mr = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        rows_i64 = rows.to(tl.int64)
        m = pid_mr // rows_i64
        src_r = pid_mr % rows_i64
        dst_r = ((src_r & 1) * (rows_i64 // 2) + (src_r >> 1)) if INTERLEAVE else src_r

        e_id = tl.load(idx_ptr + m).to(tl.int64)
        fac = tl.load(factor_ptr + e_id).to(tl.float32)

        offs_h = pid_c * BLOCK_HALF + tl.arange(0, BLOCK_HALF)
        mask_h = offs_h < c_half

        packed = tl.load(w_ptr + e_id * stride_we + src_r * stride_wr + offs_h, mask=mask_h, other=0).to(tl.int32)
        s_val = tl.load(s_ptr + e_id * stride_se + src_r * stride_sr + (offs_h >> 3), mask=mask_h, other=0).to(tl.int32)

        b_scale = tl.load(fp8_lut_ptr + s_val).to(tl.float32)
        e_lo = tl.load(e2m1_lut_ptr + (packed & 0xF)).to(tl.float32)
        e_hi = tl.load(e2m1_lut_ptr + ((packed >> 4) & 0xF)).to(tl.float32)
        lo_val = ((e_lo * b_scale) * fac).to(out_ptr.dtype.element_ty)
        hi_val = ((e_hi * b_scale) * fac).to(out_ptr.dtype.element_ty)
        pair = tl.interleave(lo_val, hi_val)

        offs_col = pid_c * (2 * BLOCK_HALF) + tl.arange(0, 2 * BLOCK_HALF)
        tl.store(out_ptr + m * stride_om + dst_r * stride_or + offs_col, pair, mask=offs_col < (2 * c_half))

    @triton.jit
    def _mxfp8_gather_dequant_kernel(
        w_ptr,
        s_ptr,
        fp8_lut_ptr,
        exp2_lut_ptr,
        idx_ptr,
        out_ptr,
        rows,
        cols,
        stride_we,
        stride_wr,
        stride_se,
        stride_sr,
        stride_om,
        stride_or,
        INTERLEAVE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_mr = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        rows_i64 = rows.to(tl.int64)
        m = pid_mr // rows_i64
        src_r = pid_mr % rows_i64
        dst_r = ((src_r & 1) * (rows_i64 // 2) + (src_r >> 1)) if INTERLEAVE else src_r

        e_id = tl.load(idx_ptr + m).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < cols

        w_b = tl.load(w_ptr + e_id * stride_we + src_r * stride_wr + offs_c, mask=mask_c, other=0).to(tl.int32)
        s_b = tl.load(s_ptr + e_id * stride_se + src_r * stride_sr + (offs_c >> 5), mask=mask_c, other=0).to(tl.int32)

        w_val = tl.load(fp8_lut_ptr + w_b).to(tl.float32)
        s_exp2 = tl.load(exp2_lut_ptr + s_b).to(tl.float32)
        out_val = (w_val * s_exp2).to(out_ptr.dtype.element_ty)

        tl.store(out_ptr + m * stride_om + dst_r * stride_or + offs_c, out_val, mask=mask_c)

    @triton.jit
    def _triton_tanh_f32(x):
        ax = tl.abs(x)
        e = tl.math.exp(-2.0 * ax)
        t_large = (1.0 - e) / (1.0 + e)
        s_large = tl.where(x >= 0.0, t_large, -t_large)
        x2 = x * x
        num = 135135.0 + x2 * (17325.0 + x2 * (378.0 + x2))
        den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + 28.0 * x2))
        return tl.where(ax < 0.625, x * (num / den), s_large)

    @triton.jit
    def _triton_sigmoid_f32(x):
        ax = tl.abs(x)
        e = tl.math.exp(-ax)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _softcapped_swiglu_kernel(
        gu_ptr,
        out_ptr,
        i_cols,
        stride_gm,
        stride_om,
        c1,
        c2,
        BLOCK_I: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < i_cols
        row_ptr = gu_ptr + pid_m * stride_gm
        g = tl.load(row_ptr + offs_i, mask=mask_i, other=0.0).to(tl.float32)
        u = tl.load(row_ptr + i_cols + offs_i, mask=mask_i, other=0.0).to(tl.float32)
        tg = _triton_tanh_f32(g / c1) * c1
        sg = _triton_sigmoid_f32(g)
        tu = _triton_tanh_f32(u / c2) * c2
        val = (tg * sg * tu).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + pid_m * stride_om + offs_i, val, mask=mask_i)

    @triton.jit
    def _dual_rms_norm_cat_kernel(
        h_ptr,
        m_ptr,
        out_ptr,
        d_cols,
        stride_hm,
        stride_mm,
        stride_om,
        inv_d,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_cols
        h_val = tl.load(h_ptr + pid_m * stride_hm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        m_val = tl.load(m_ptr + pid_m * stride_mm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h_rms = tl.math.rsqrt(tl.sum(h_val * h_val, axis=0) * inv_d + eps)
        m_rms = tl.math.rsqrt(tl.sum(m_val * m_val, axis=0) * inv_d + eps)
        out_row = out_ptr + pid_m * stride_om
        tl.store(out_row + offs_d, (h_val * h_rms).to(out_ptr.dtype.element_ty), mask=mask_d)
        tl.store(out_row + d_cols + offs_d, (m_val * m_rms).to(out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _message_gate_mix_kernel(
        fg_ptr,
        h_ptr,
        m_ptr,
        out_ptr,
        d_cols,
        stride_fgm,
        stride_hm,
        stride_mm,
        stride_om,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_cols
        fg_row = fg_ptr + pid_m * stride_fgm
        f_raw = tl.load(fg_row + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        g_raw = tl.load(fg_row + d_cols + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h_val = tl.load(h_ptr + pid_m * stride_hm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        m_val = tl.load(m_ptr + pid_m * stride_mm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        out_val = (1.0 - _triton_tanh_f32(f_raw)) * h_val + _triton_tanh_f32(g_raw) * m_val
        tl.store(out_ptr + pid_m * stride_om + offs_d, out_val, mask=mask_d)

    @triton.jit
    def _short_conv_1tok_kernel(
        x_ptr,
        prev_ptr,
        next_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        c_dim,
        stride_xb,
        stride_pb,
        stride_pc,
        stride_nb,
        stride_nc,
        stride_wc,
        stride_ob,
        sqrt_kp1,
        K_SZ: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        MATCH_W_DTYPE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < c_dim

        x_f = tl.load(x_ptr + pid_b * stride_xb + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        if HAS_BIAS:
            acc += tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        prev_base = prev_ptr + pid_b * stride_pb + offs_c * stride_pc
        next_base = next_ptr + pid_b * stride_nb + offs_c * stride_nc
        w_base = w_ptr + offs_c * stride_wc

        for j in tl.static_range(0, K_SZ - 1):
            s_val = tl.load(prev_base + (j + 1), mask=mask_c, other=0.0).to(tl.float32)
            tl.store(next_base + j, s_val.to(next_ptr.dtype.element_ty), mask=mask_c)
            s_tap = s_val.to(w_ptr.dtype.element_ty).to(tl.float32) if MATCH_W_DTYPE else s_val
            acc += s_tap * tl.load(w_base + j, mask=mask_c, other=0.0).to(tl.float32)

        tl.store(next_base + (K_SZ - 1), x_f.to(next_ptr.dtype.element_ty), mask=mask_c)
        x_tap = x_f.to(w_ptr.dtype.element_ty).to(tl.float32) if MATCH_W_DTYPE else x_f
        acc += x_tap * tl.load(w_base + (K_SZ - 1), mask=mask_c, other=0.0).to(tl.float32)

        if MATCH_W_DTYPE:
            acc = acc.to(w_ptr.dtype.element_ty).to(tl.float32)
        out_val = ((acc + x_f) / sqrt_kp1).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + pid_b * stride_ob + offs_c, out_val, mask=mask_c)
else:
    _short_conv_1tok_kernel = None


def triton_gather_dequant_nvfp4(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    factor_f32: torch.Tensor,
    e2m1_lut16_f32: torch.Tensor,
    fp8_lut256_f32: torch.Tensor,
    idx_i64: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    interleave: bool,
) -> torch.Tensor:
    """Gather-dequantize `NVFP4` `[E, rows, c_half]` + `FP8` scales `[E, rows, c_half // 8]` in 1 SRAM pass."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_gather_dequant_nvfp4")
    w_bytes = w_u8.view(torch.uint8) if w_u8.dtype != torch.uint8 else w_u8
    s_bytes = s_u8.view(torch.uint8) if s_u8.dtype != torch.uint8 else s_u8
    if w_bytes.stride(-1) != 1:
        w_bytes = w_bytes.contiguous()
    if s_bytes.stride(-1) != 1:
        s_bytes = s_bytes.contiguous()

    _, rows, c_half = (int(x) for x in w_bytes.shape)
    idx_1d = idx_i64.reshape(-1)
    if idx_1d.dtype != torch.int64 or not idx_1d.is_contiguous():
        idx_1d = idx_1d.to(dtype=torch.int64).contiguous()
    m_count = int(idx_1d.numel())
    out = torch.empty((m_count, rows, 2 * c_half), dtype=out_dtype, device=w_bytes.device)
    if m_count == 0 or rows == 0 or c_half == 0:
        return out

    fac = factor_f32.reshape(-1).contiguous()
    e2m1_lut = e2m1_lut16_f32.contiguous()
    fp8_lut = fp8_lut256_f32.contiguous()
    block_half = 128 if c_half >= 128 else 16
    grid = (m_count * rows, triton.cdiv(c_half, block_half))
    kern = _resolve_launch_kernel(_nvfp4_gather_dequant_kernel, w_bytes.device)
    kern[grid](
        w_bytes,
        s_bytes,
        fac,
        e2m1_lut,
        fp8_lut,
        idx_1d,
        out,
        rows,
        c_half,
        w_bytes.stride(0),
        w_bytes.stride(1),
        s_bytes.stride(0),
        s_bytes.stride(1),
        out.stride(0),
        out.stride(1),
        INTERLEAVE=bool(interleave),
        BLOCK_HALF=block_half,
    )
    return out


def triton_gather_dequant_mxfp8(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    fp8_lut256_f32: torch.Tensor,
    exp2_lut256_f32: torch.Tensor,
    idx_i64: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    interleave: bool,
) -> torch.Tensor:
    """Gather-dequantize `MXFP8` `[E, rows, cols]` + `E8M0` scales `[E, rows, cols // 32]` in 1 SRAM pass."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_gather_dequant_mxfp8")
    w_bytes = w_u8.view(torch.uint8) if w_u8.dtype != torch.uint8 else w_u8
    s_bytes = s_u8.view(torch.uint8) if s_u8.dtype != torch.uint8 else s_u8
    if w_bytes.stride(-1) != 1:
        w_bytes = w_bytes.contiguous()
    if s_bytes.stride(-1) != 1:
        s_bytes = s_bytes.contiguous()

    _, rows, cols = (int(x) for x in w_bytes.shape)
    idx_1d = idx_i64.reshape(-1)
    if idx_1d.dtype != torch.int64 or not idx_1d.is_contiguous():
        idx_1d = idx_1d.to(dtype=torch.int64).contiguous()
    m_count = int(idx_1d.numel())
    out = torch.empty((m_count, rows, cols), dtype=out_dtype, device=w_bytes.device)
    if m_count == 0 or rows == 0 or cols == 0:
        return out

    fp8_lut = fp8_lut256_f32.contiguous()
    exp2_lut = exp2_lut256_f32.contiguous()
    block_c = 256 if cols >= 256 else 32
    grid = (m_count * rows, triton.cdiv(cols, block_c))
    kern = _resolve_launch_kernel(_mxfp8_gather_dequant_kernel, w_bytes.device)
    kern[grid](
        w_bytes,
        s_bytes,
        fp8_lut,
        exp2_lut,
        idx_1d,
        out,
        rows,
        cols,
        w_bytes.stride(0),
        w_bytes.stride(1),
        s_bytes.stride(0),
        s_bytes.stride(1),
        out.stride(0),
        out.stride(1),
        INTERLEAVE=bool(interleave),
        BLOCK_C=block_c,
    )
    return out


def triton_softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Fuse `gate, up = gate_up.chunk(2, -1); (tanh(g/c1)*c1 * sigmoid(g) * tanh(u/c2)*c2).to(dt)` in 1 SRAM pass."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_softcapped_swiglu")
    orig_shape = gate_up.shape
    two_i = int(orig_shape[-1])
    i_cols = two_i // 2
    gu_2d = gate_up.reshape(-1, two_i)
    if gu_2d.stride(-1) != 1:
        gu_2d = gu_2d.contiguous()
    m_rows = int(gu_2d.shape[0])
    out_2d = torch.empty((m_rows, i_cols), dtype=gate_up.dtype, device=gate_up.device)
    if m_rows == 0 or i_cols == 0:
        return out_2d.reshape(*orig_shape[:-1], i_cols)
    block_i = 256 if i_cols >= 256 else 64
    kern = _resolve_launch_kernel(_softcapped_swiglu_kernel, gu_2d.device)
    kern[(m_rows, triton.cdiv(i_cols, block_i))](
        gu_2d, out_2d, i_cols, gu_2d.stride(0), out_2d.stride(0), float(gate_cap), float(up_cap), BLOCK_I=block_i
    )
    return out_2d.reshape(*orig_shape[:-1], i_cols)


def triton_dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, *, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Fuse `cat([u_rms(hidden_states), u_rms(message)], dim=-1).to(out_dtype)` in 1 SRAM pass."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_dual_rms_norm_cat")
    orig_shape = hidden_states.shape
    d_cols = int(orig_shape[-1])
    h_2d = hidden_states.reshape(-1, d_cols)
    m_2d = message.reshape(-1, d_cols)
    if h_2d.stride(-1) != 1:
        h_2d = h_2d.contiguous()
    if m_2d.stride(-1) != 1:
        m_2d = m_2d.contiguous()
    m_rows = int(h_2d.shape[0])
    out_2d = torch.empty((m_rows, 2 * d_cols), dtype=out_dtype, device=hidden_states.device)
    if m_rows == 0 or d_cols == 0:
        return out_2d.reshape(*orig_shape[:-1], 2 * d_cols)
    block_d = max(16, int(triton.next_power_of_2(d_cols)))
    kern = _resolve_launch_kernel(_dual_rms_norm_cat_kernel, h_2d.device)
    kern[(m_rows,)](
        h_2d, m_2d, out_2d, d_cols, h_2d.stride(0), m_2d.stride(0), out_2d.stride(0),
        1.0 / float(d_cols), float(eps), BLOCK_D=block_d,
    )
    return out_2d.reshape(*orig_shape[:-1], 2 * d_cols)


def triton_message_gate_mix(
    fg: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """Fuse `(1.0 - tanh(f)) * h.float() + tanh(g) * m.float()` into 1 `float32` SRAM pass."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_message_gate_mix")
    orig_shape = hidden_states.shape
    d_cols = int(orig_shape[-1])
    fg_2d = fg.reshape(-1, 2 * d_cols)
    h_2d = hidden_states.reshape(-1, d_cols)
    m_2d = message.reshape(-1, d_cols)
    if fg_2d.stride(-1) != 1:
        fg_2d = fg_2d.contiguous()
    if h_2d.stride(-1) != 1:
        h_2d = h_2d.contiguous()
    if m_2d.stride(-1) != 1:
        m_2d = m_2d.contiguous()
    m_rows = int(h_2d.shape[0])
    out_2d = torch.empty((m_rows, d_cols), dtype=torch.float32, device=hidden_states.device)
    if m_rows == 0 or d_cols == 0:
        return out_2d.reshape(orig_shape)
    block_d = 256 if d_cols >= 256 else 64
    kern = _resolve_launch_kernel(_message_gate_mix_kernel, h_2d.device)
    kern[(m_rows, triton.cdiv(d_cols, block_d))](
        fg_2d, h_2d, m_2d, out_2d, d_cols, fg_2d.stride(0), h_2d.stride(0), m_2d.stride(0), out_2d.stride(0),
        BLOCK_D=block_d,
    )
    return out_2d.reshape(orig_shape)


def triton_short_conv_1tok(
    x_1tok: torch.Tensor,
    conv_prev: torch.Tensor,
    conv_weight_2d: torch.Tensor,
    conv_bias: torch.Tensor | None,
    *,
    out_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch `@triton.jit` 1-token causal depthwise `ShortConv` (`0` `_dynamo` frame guards)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_short_conv_1tok")
    x_in = x_1tok if x_1tok.stride(-1) == 1 else x_1tok.contiguous()
    prev_in = conv_prev if conv_prev.stride(-1) == 1 else conv_prev.contiguous()
    w_in = conv_weight_2d if conv_weight_2d.stride(-1) == 1 else conv_weight_2d.contiguous()
    has_bias = conv_bias is not None
    b_in = (conv_bias if conv_bias.stride(-1) == 1 else conv_bias.contiguous()) if has_bias else w_in

    b_sz, _, c_dim = (int(v) for v in x_in.shape)
    k_sz = int(prev_in.shape[-1])
    next_st = (
        out_state
        if out_state is not None
        else torch.empty((b_sz, c_dim, k_sz), dtype=torch.float32, device=x_in.device)
    )
    out = torch.empty((b_sz, 1, c_dim), dtype=x_in.dtype, device=x_in.device)
    if b_sz == 0 or c_dim == 0:
        return out, next_st

    block_c = 256 if c_dim >= 256 else 64
    kern = _resolve_launch_kernel(_short_conv_1tok_kernel, x_in.device)
    kern[(b_sz, triton.cdiv(c_dim, block_c))](
        x_in, prev_in, next_st, w_in, b_in, out,
        c_dim, x_in.stride(0), prev_in.stride(0), prev_in.stride(1),
        next_st.stride(0), next_st.stride(1), w_in.stride(0), out.stride(0),
        math.sqrt(k_sz + 1),
        K_SZ=k_sz, HAS_BIAS=has_bias, MATCH_W_DTYPE=(w_in.dtype != torch.float32), BLOCK_C=block_c,
    )
    return out, next_st
