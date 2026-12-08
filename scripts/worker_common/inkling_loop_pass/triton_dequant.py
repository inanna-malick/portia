"""1-pass SRAM `@triton.jit` gather-dequant-interleave kernels for pinned `NVFP4` and `MXFP8`
`Inkling2Loop` routed-expert slabs (`0` intermediate `_index_select_dim0` DRAM copies, `0.0` BF16 bit-drift,
portable across `SM 7.5 .. SM 10.0` without hardware FP8 PTX instructions).
"""
from __future__ import annotations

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
