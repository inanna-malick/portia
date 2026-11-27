from __future__ import annotations

from .. import patch_eval as _pkg
from . import re, torch


MXFP8_BLOCK_SIZE: int = 32
MXFP8_E4M3_MAX: float = 448.0
MXFP8_NEUTRAL_SCALE_E8M0: int = 127

_PER_EXPERT_KEY_RE = re.compile(
    r"^(?:model\.(?:language_model\.|llm\.)?)?layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_up_proj|down_proj|w13_weight|w2_weight|gate_proj|up_proj)(?:\.(blocks|scales)|_scale)?$"
)
_FULL_EXPERT_LAYER_KEY_RE = re.compile(
    r"^(?:model\.(?:language_model\.|llm\.)?)?layers\.(\d+)\.mlp\.experts\."
    r"(gate_up_proj|down_proj|w13_weight|w2_weight)(?:\.(blocks|scales)|_scale)?$"
)


def _build_f8_e4m3fn_lut() -> torch.Tensor:
    """Build exact 256-entry `OCP E4M3` (`float8_e4m3fn`) byte-to-`float32` lookup table."""
    lut = torch.zeros((256,), dtype=torch.float32)
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 15 and mant == 7:
            lut[bits] = float("nan")
        elif exp == 0:
            lut[bits] = sign * (mant / 512.0) if mant != 0 else (0.0 if sign > 0 else -0.0)
        else:
            lut[bits] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_F8_E4M3FN_LUT: torch.Tensor = _build_f8_e4m3fn_lut()


def dequantize_mxfp8_1x32_torch(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize `OCP MXFP8` `1x32` `(blocks [..., C], scales [..., C // 32])` to `float32`."""
    orig_shape = tuple(int(x) for x in blocks.shape)
    if not orig_shape or orig_shape[-1] % _pkg.MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 blocks shape {orig_shape} trailing dim must be divisible by 32")
    raw_u8 = (
        blocks.view(torch.uint8)
        if blocks.dtype == torch.float8_e4m3fn
        else blocks.to(torch.uint8)
    ).cpu()
    sc_u8 = scales.to(torch.uint8).cpu()
    expected_sc_shape = (*orig_shape[:-1], orig_shape[-1] // _pkg.MXFP8_BLOCK_SIZE)
    if tuple(int(x) for x in sc_u8.shape) != expected_sc_shape:
        raise ValueError(f"MXFP8 scales shape {tuple(sc_u8.shape)} != expected {expected_sc_shape}")
    if bool((sc_u8 == 255).any().item()):
        raise ValueError("MXFP8 E8M0 scale contains reserved NaN code 255")

    vals = _pkg._F8_E4M3FN_LUT[raw_u8.long()].view(*orig_shape[:-1], -1, _pkg.MXFP8_BLOCK_SIZE)
    exp_f32 = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8.to(torch.int32) - 127)
    out = (vals * exp_f32.unsqueeze(-1)).reshape(orig_shape)
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite value encountered while dequantizing MXFP8 tensor")
    return out


def quantize_mxfp8_1x32_torch(
    values: torch.Tensor,
    *,
    return_float8_dtype: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `float32`/`bfloat16` `[..., C]` (`C % 32 == 0`) to `OCP MXFP8` `(blocks, scales)`."""
    orig_shape = tuple(int(x) for x in values.shape)
    if not orig_shape or orig_shape[-1] % _pkg.MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 input shape {orig_shape} trailing dim must be divisible by 32")
    x = values.detach().float().cpu()
    if not torch.isfinite(x).all():
        raise ValueError("Cannot quantize non-finite tensor to MXFP8")

    grouped = x.reshape(-1, _pkg.MXFP8_BLOCK_SIZE)
    amax = grouped.abs().amax(dim=-1)
    zero_mask = amax == 0.0

    ratio = (amax.double() / _pkg.MXFP8_E4M3_MAX).clamp_min(2.0**-126)
    _, raw_exp = torch.frexp(ratio)
    # frexp returns m in [0.5, 1.0) with ratio = m * 2^raw_exp; exact power of two has m == 0.5 -> ceil_log2 = raw_exp - 1, else raw_exp
    mant, _ = torch.frexp(ratio)
    ceil_log2 = torch.where(mant == 0.5, raw_exp - 1, raw_exp)
    biased_exp = (ceil_log2 + 127).clamp(0, 254).to(torch.uint8)
    scales_flat = torch.where(
        zero_mask,
        torch.full_like(biased_exp, _pkg.MXFP8_NEUTRAL_SCALE_E8M0),
        biased_exp,
    )

    scale_f32 = torch.ldexp(
        torch.ones_like(scales_flat, dtype=torch.float32),
        scales_flat.to(torch.int32) - 127,
    )
    q_scaled = (grouped / scale_f32.unsqueeze(-1)).clamp(-_pkg.MXFP8_E4M3_MAX, _pkg.MXFP8_E4M3_MAX)
    q_f8 = q_scaled.to(torch.float8_e4m3fn)
    q_u8 = torch.where(
        zero_mask.unsqueeze(-1),
        torch.zeros_like(q_f8.view(torch.uint8)),
        q_f8.view(torch.uint8),
    )

    blocks_out = q_u8.reshape(orig_shape)
    if return_float8_dtype:
        blocks_out = blocks_out.view(torch.float8_e4m3fn)
    scales_out = scales_flat.reshape(*orig_shape[:-1], orig_shape[-1] // _pkg.MXFP8_BLOCK_SIZE)
    return blocks_out, scales_out


def deinterleave_w13_to_gate_up(w13: torch.Tensor) -> torch.Tensor:
    """Convert `TmlRaw` interleaved `[..., 2*I, D]` (`[g0, u0, g1, u1, ...]`) to `[g0..g_{I-1}, u0..u_{I-1}]`."""
    if int(w13.shape[-2]) % 2 != 0:
        raise ValueError(f"w13_weight axis -2 must be even, got {tuple(w13.shape)}")
    gate = w13[..., 0::2, :]
    up = w13[..., 1::2, :]
    return torch.cat([gate, up], dim=-2).contiguous()


def interleave_gate_up_to_w13(gate_up: torch.Tensor) -> torch.Tensor:
    """Convert `[..., 2*I, D]` concatenated halves `[gate; up]` to interleaved `w13_weight`."""
    two_i = int(gate_up.shape[-2])
    if two_i % 2 != 0:
        raise ValueError(f"gate_up_proj axis -2 must be even, got {tuple(gate_up.shape)}")
    half = two_i // 2
    gate = gate_up[..., :half, :]
    up = gate_up[..., half:, :]
    stacked = torch.stack([gate, up], dim=-2)
    return stacked.reshape(*gate_up.shape[:-2], two_i, int(gate_up.shape[-1])).contiguous()
