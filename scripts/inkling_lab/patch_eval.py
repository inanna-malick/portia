"""Ticket-2 (`PatchEvalSpec`, `D2`) `0`-hook `.safetensors` weight-overlay evaluator (`stock` vs `sham` vs `patch`).

Implements `InMemorySafetensorsOverlayGuard`:
- Clones **only** touched base parameters / expert slices before applying `SafetensorsOverlay`
  (`is_delta = True` additive or `is_delta = False` replacement).
- Supports dense `bf16`/`fp16`/`fp32`, per-expert 2D slice keys (`layers.23.mlp.experts.4.gate_up_proj`),
  `TmlRaw` interleaved `w13_weight` <-> `HfCausalLm` `gate_up_proj`, and `OCP MXFP8` `1x32`
  (`F8_E4M3` `blocks` + `E8M0` `uint8` `scales`) dequant/requant with **`0` PyTorch forward hooks**.
- Restores base weights on exit and asserts bit-exact `max|W_restored - W_orig| == 0.0` between arms.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import INKLING_2_MINI_3PASS, visit_step_to_coord

from .bundle_io import (
    VALID_ANCHOR_KINDS,
    VALID_ARMS,
    AnchorRecord,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    normalize_anchor_kind,
    write_unified_bundle,
)
from .capture_runner import (
    assert_zero_forward_hooks,
    capture_sequence_48_visits_zero_hooks,
    encode_prompt_for_inkling,
    load_inkling_model_and_tokenizer,
    parse_tml_effort,
    resolve_five_hinge_anchors,
    resolve_phase_banks_for_tokens,
    resolve_semantic_spans,
    run_zero_hook_rollout,
    unwrap_inkling_text_model,
)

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
    if not orig_shape or orig_shape[-1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 blocks shape {orig_shape} trailing dim must be divisible by 32")
    raw_u8 = (
        blocks.view(torch.uint8)
        if blocks.dtype == torch.float8_e4m3fn
        else blocks.to(torch.uint8)
    ).cpu()
    sc_u8 = scales.to(torch.uint8).cpu()
    expected_sc_shape = (*orig_shape[:-1], orig_shape[-1] // MXFP8_BLOCK_SIZE)
    if tuple(int(x) for x in sc_u8.shape) != expected_sc_shape:
        raise ValueError(f"MXFP8 scales shape {tuple(sc_u8.shape)} != expected {expected_sc_shape}")
    if bool((sc_u8 == 255).any().item()):
        raise ValueError("MXFP8 E8M0 scale contains reserved NaN code 255")

    vals = _F8_E4M3FN_LUT[raw_u8.long()].view(*orig_shape[:-1], -1, MXFP8_BLOCK_SIZE)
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
    if not orig_shape or orig_shape[-1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 input shape {orig_shape} trailing dim must be divisible by 32")
    x = values.detach().float().cpu()
    if not torch.isfinite(x).all():
        raise ValueError("Cannot quantize non-finite tensor to MXFP8")

    grouped = x.reshape(-1, MXFP8_BLOCK_SIZE)
    amax = grouped.abs().amax(dim=-1)
    zero_mask = amax == 0.0

    ratio = (amax.double() / MXFP8_E4M3_MAX).clamp_min(2.0**-126)
    _, raw_exp = torch.frexp(ratio)
    # frexp returns m in [0.5, 1.0) with ratio = m * 2^raw_exp; exact power of two has m == 0.5 -> ceil_log2 = raw_exp - 1, else raw_exp
    mant, _ = torch.frexp(ratio)
    ceil_log2 = torch.where(mant == 0.5, raw_exp - 1, raw_exp)
    biased_exp = (ceil_log2 + 127).clamp(0, 254).to(torch.uint8)
    scales_flat = torch.where(
        zero_mask,
        torch.full_like(biased_exp, MXFP8_NEUTRAL_SCALE_E8M0),
        biased_exp,
    )

    scale_f32 = torch.ldexp(
        torch.ones_like(scales_flat, dtype=torch.float32),
        scales_flat.to(torch.int32) - 127,
    )
    q_scaled = (grouped / scale_f32.unsqueeze(-1)).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX)
    q_f8 = q_scaled.to(torch.float8_e4m3fn)
    q_u8 = torch.where(
        zero_mask.unsqueeze(-1),
        torch.zeros_like(q_f8.view(torch.uint8)),
        q_f8.view(torch.uint8),
    )

    blocks_out = q_u8.reshape(orig_shape)
    if return_float8_dtype:
        blocks_out = blocks_out.view(torch.float8_e4m3fn)
    scales_out = scales_flat.reshape(*orig_shape[:-1], orig_shape[-1] // MXFP8_BLOCK_SIZE)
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


def _bytes_view(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.uint8)


def _tensor_sha256_streaming_cpu(t: torch.Tensor, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute bit-exact SHA-256 over `t`'s raw bytes via bounded CPU chunks (`0` extra GPU memory!)."""
    hasher = hashlib.sha256()
    hasher.update(f"{t.dtype}:{tuple(int(x) for x in t.shape)}:".encode("ascii"))
    flat_u8 = _bytes_view(t).reshape(-1)
    total = int(flat_u8.numel())
    for start in range(0, total, chunk_bytes):
        chunk_cpu = flat_u8[start : start + chunk_bytes].to(device="cpu", non_blocking=False).numpy()
        hasher.update(memoryview(chunk_cpu))
    return hasher.hexdigest()


def _snapshot_model_state_digests(model: torch.nn.Module) -> dict[str, str]:
    """Capture streaming SHA-256 digests of all parameters and buffers with `0` GPU tensor cloning."""
    digests: dict[str, str] = {}
    for name, p in model.named_parameters():
        digests[f"param:{name}"] = _tensor_sha256_streaming_cpu(p)
    for name, b in model.named_buffers():
        digests[f"buf:{name}"] = _tensor_sha256_streaming_cpu(b)
    return digests


def _verify_model_state_digests(
    model: torch.nn.Module,
    baseline: Mapping[str, str],
    context: str,
) -> None:
    for name, p in model.named_parameters():
        k = f"param:{name}"
        if k in baseline and _tensor_sha256_streaming_cpu(p) != baseline[k]:
            raise RuntimeError(f"{context}: parameter drift detected on {name!r}")
    for name, b in model.named_buffers():
        k = f"buf:{name}"
        if k in baseline and _tensor_sha256_streaming_cpu(b) != baseline[k]:
            raise RuntimeError(f"{context}: buffer drift detected on {name!r}")


def _candidate_model_keys(overlay_key: str) -> list[tuple[str, bool]]:
    """Map an overlay `.safetensors` tensor key to `(candidate_param_name, needs_w13_gate_up_swap)`."""
    stripped = overlay_key
    for pfx in ("model.language_model.", "model.llm.", "model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break

    vocab_aliases: dict[str, list[str]] = {
        "embed.weight": [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
        ],
        "embed_tokens.weight": [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
        ],
        "unembed.weight": ["lm_head.weight", "model.llm.unembed.weight"],
        "lm_head.weight": ["lm_head.weight", "model.llm.unembed.weight"],
    }
    if stripped in vocab_aliases:
        return [(c, False) for c in vocab_aliases[stripped]]

    variants: list[tuple[str, bool]] = [(stripped, False)]
    if stripped.endswith(".mlp.gate.bias"):
        variants.append((stripped[: -len(".bias")] + ".e_score_correction_bias", False))
    elif stripped.endswith(".mlp.gate.e_score_correction_bias"):
        variants.append((stripped[: -len(".e_score_correction_bias")] + ".bias", False))

    if ".mlp.experts.w13_weight" in stripped:
        variants.append((stripped.replace(".mlp.experts.w13_weight", ".mlp.experts.gate_up_proj"), True))
    elif ".mlp.experts.gate_up_proj" in stripped:
        variants.append((stripped.replace(".mlp.experts.gate_up_proj", ".mlp.experts.w13_weight"), True))

    if ".mlp.experts.w2_weight" in stripped:
        variants.append((stripped.replace(".mlp.experts.w2_weight", ".mlp.experts.down_proj"), False))
    elif ".mlp.experts.down_proj" in stripped:
        variants.append((stripped.replace(".mlp.experts.down_proj", ".mlp.experts.w2_weight"), False))

    out: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for base, swap in variants:
        for prefix in ("", "model.", "model.language_model.", "model.llm."):
            cand = f"{prefix}{base}"
            if cand not in seen:
                seen.add(cand)
                out.append((cand, swap))
    if overlay_key not in seen:
        out.insert(0, (overlay_key, False))
    return out


@dataclass(slots=True)
class _SavedFullTensor:
    target: torch.Tensor
    orig: torch.Tensor
    name: str


@dataclass(slots=True)
class _SavedExpertSlice:
    target_3d: torch.Tensor
    expert_idx: int
    orig_2d: torch.Tensor
    name: str


@dataclass(slots=True)
class _SavedLazyExpertOverlay:
    exp_mod: Any
    expert_idx: int
    is_down: bool
    prev_overlay: torch.Tensor | None
    orig_effective_2d: torch.Tensor
    name: str


class InMemorySafetensorsOverlayGuard:
    """Zero-hook context manager applying `.safetensors` overlays directly onto in-memory parameters
    and asserting `max|W_restored - W_orig| == 0.0` bit-exact restoration on exit."""

    def __init__(
        self,
        model: torch.nn.Module,
        safetensors_path: Path | str,
        *,
        is_delta: bool = False,
    ) -> None:
        self.model = model
        self.safetensors_path = Path(safetensors_path)
        self.is_delta = bool(is_delta)
        self._saved_full: dict[int, _SavedFullTensor] = {}
        self._saved_slices: dict[tuple[int, int], _SavedExpertSlice] = {}
        self._saved_lazy: dict[tuple[int, int, bool], _SavedLazyExpertOverlay] = {}
        self.applied_keys: list[str] = []
        self.max_restore_abs_diff: float = 0.0
        self.bit_exact_restored: bool = False

    def _apply_lazy_expert_2d(
        self,
        exp_mod: Any,
        expert_idx: int,
        proj_kind: str,
        src: torch.Tensor,
        *,
        name: str,
    ) -> None:
        is_down = proj_kind in ("down_proj", "w2_weight")
        key = (id(exp_mod), int(expert_idx), is_down)
        if key not in self._saved_lazy:
            prev_ov = (
                exp_mod.get_expert_down_overlay(expert_idx)
                if is_down
                else exp_mod.get_expert_gate_up_overlay(expert_idx)
            )
            cur_eff = (
                exp_mod.get_expert_down(expert_idx)
                if is_down
                else exp_mod.get_expert_gate_up(expert_idx)
            )
            self._saved_lazy[key] = _SavedLazyExpertOverlay(
                exp_mod=exp_mod,
                expert_idx=int(expert_idx),
                is_down=is_down,
                prev_overlay=prev_ov.detach().clone() if prev_ov is not None else None,
                orig_effective_2d=cur_eff.detach().clone(),
                name=name,
            )

        base_2d = (
            exp_mod.get_expert_down(expert_idx)
            if is_down
            else exp_mod.get_expert_gate_up(expert_idx)
        )
        if src.dtype == torch.float8_e4m3fn and base_2d.dtype != torch.float8_e4m3fn:
            src_f32 = _F8_E4M3FN_LUT[src.view(torch.uint8).long()].to(device=base_2d.device)
        else:
            src_f32 = src.to(device=base_2d.device, dtype=torch.float32)

        if not is_down and proj_kind in ("gate_proj", "up_proj"):
            updated_full = base_2d.detach().clone()
            half = int(updated_full.shape[0]) // 2
            dst_sub = updated_full[:half, :] if proj_kind == "gate_proj" else updated_full[half:, :]
            if tuple(int(x) for x in dst_sub.shape) != tuple(int(x) for x in src_f32.shape):
                raise ValueError(
                    f"Overlay tensor shape {tuple(src_f32.shape)} != lazy expert half shape {tuple(dst_sub.shape)}"
                )
            sub_val = (dst_sub.float() + src_f32).to(base_2d.dtype) if self.is_delta else src_f32.to(base_2d.dtype)
            dst_sub.copy_(sub_val)
            exp_mod.set_expert_gate_up_overlay(expert_idx, updated_full)
            return

        if not is_down and proj_kind == "w13_weight":
            src_f32 = deinterleave_w13_to_gate_up(src_f32)
        if tuple(int(x) for x in base_2d.shape) != tuple(int(x) for x in src_f32.shape):
            raise ValueError(
                f"Overlay tensor shape {tuple(src_f32.shape)} != lazy expert shape {tuple(base_2d.shape)}"
            )
        updated = (base_2d.float() + src_f32).to(base_2d.dtype) if self.is_delta else src_f32.to(base_2d.dtype)
        if is_down:
            exp_mod.set_expert_down_overlay(expert_idx, updated)
        else:
            exp_mod.set_expert_gate_up_overlay(expert_idx, updated)

    def _save_full_once(self, target: torch.Tensor, name: str) -> None:
        ptr = int(target.data_ptr())
        if ptr not in self._saved_full:
            self._saved_full[ptr] = _SavedFullTensor(
                target=target,
                orig=target.detach().clone(),
                name=name,
            )

    def _save_slice_once(self, target_3d: torch.Tensor, expert_idx: int, name: str) -> None:
        ptr = int(target_3d.data_ptr())
        if ptr in self._saved_full:
            return
        key = (ptr, int(expert_idx))
        if key not in self._saved_slices:
            self._saved_slices[key] = _SavedExpertSlice(
                target_3d=target_3d,
                expert_idx=int(expert_idx),
                orig_2d=target_3d[expert_idx].detach().clone(),
                name=name,
            )

    def _resolve_experts_module(self, layer_idx: int) -> torch.nn.Module:
        tm, _ = unwrap_inkling_text_model(self.model)
        layers = getattr(tm, "layers", None)
        if layers is None or not 0 <= layer_idx < len(layers):
            raise KeyError(f"Layer index {layer_idx} out of bounds on model")
        return layers[layer_idx].mlp.experts

    def _apply_dense_update(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        allow_vocab_unpad: bool = False,
    ) -> None:
        if (
            allow_vocab_unpad
            and src.ndim == 2
            and dst.ndim == 2
            and int(src.shape[1]) == int(dst.shape[1])
            and int(src.shape[0]) > int(dst.shape[0])
        ):
            src = src[: int(dst.shape[0])]
        if tuple(int(x) for x in dst.shape) != tuple(int(x) for x in src.shape):
            raise ValueError(
                f"Overlay tensor shape {tuple(src.shape)} != model parameter shape {tuple(dst.shape)}"
            )
        if src.dtype == torch.float8_e4m3fn and dst.dtype != torch.float8_e4m3fn:
            src_f32 = _F8_E4M3FN_LUT[src.view(torch.uint8).long()].to(device=dst.device)
        else:
            src_f32 = src.to(device=dst.device, dtype=torch.float32)
        if self.is_delta:
            updated = (dst.float() + src_f32).to(dst.dtype)
            dst.copy_(updated)
        else:
            dst.copy_(src_f32.to(dst.dtype))

    def _apply_mxfp8_pair_onto_module_buffers(
        self,
        dst_blocks: torch.Tensor,
        dst_scales: torch.Tensor,
        src_f32: torch.Tensor,
        *,
        expert_idx: int | None = None,
        label: str,
    ) -> None:
        is_f8 = dst_blocks.dtype == torch.float8_e4m3fn
        if expert_idx is None:
            self._save_full_once(dst_blocks, f"{label}.blocks")
            self._save_full_once(dst_scales, f"{label}.scales")
            base_f32 = dequantize_mxfp8_1x32_torch(dst_blocks, dst_scales) if self.is_delta else None
            target_f32 = (base_f32 + src_f32.float().cpu()) if base_f32 is not None else src_f32.float().cpu()
            q_blk, q_sc = quantize_mxfp8_1x32_torch(target_f32, return_float8_dtype=is_f8)
            dst_blocks.copy_(q_blk.to(device=dst_blocks.device))
            dst_scales.copy_(q_sc.to(device=dst_scales.device, dtype=dst_scales.dtype))
        else:
            self._save_slice_once(dst_blocks, expert_idx, f"{label}[{expert_idx}].blocks")
            self._save_slice_once(dst_scales, expert_idx, f"{label}[{expert_idx}].scales")
            base_f32 = (
                dequantize_mxfp8_1x32_torch(dst_blocks[expert_idx], dst_scales[expert_idx])
                if self.is_delta
                else None
            )
            target_f32 = (base_f32 + src_f32.float().cpu()) if base_f32 is not None else src_f32.float().cpu()
            q_blk, q_sc = quantize_mxfp8_1x32_torch(target_f32, return_float8_dtype=is_f8)
            dst_blocks[expert_idx].copy_(q_blk.to(device=dst_blocks.device))
            dst_scales[expert_idx].copy_(q_sc.to(device=dst_scales.device, dtype=dst_scales.dtype))

    @staticmethod
    def _find_mxfp8_buffer_pair_on_experts(
        exp_mod: torch.nn.Module,
        *,
        is_down: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        if is_down:
            for b_attr, s_attr, is_raw_w in (
                ("w2_weight_blocks", "w2_weight_scales", True),
                ("w2_weight", "w2_weight_scale", True),
                ("down_proj_blocks", "down_proj_scales", False),
                ("down_proj", "down_proj_scale", False),
            ):
                if hasattr(exp_mod, b_attr) and hasattr(exp_mod, s_attr):
                    return getattr(exp_mod, b_attr), getattr(exp_mod, s_attr), is_raw_w
        else:
            for b_attr, s_attr, is_raw_w in (
                ("w13_weight_blocks", "w13_weight_scales", True),
                ("w13_weight", "w13_weight_scale", True),
                ("gate_up_proj_blocks", "gate_up_proj_scales", False),
                ("gate_up_proj", "gate_up_proj_scale", False),
            ):
                if hasattr(exp_mod, b_attr) and hasattr(exp_mod, s_attr):
                    return getattr(exp_mod, b_attr), getattr(exp_mod, s_attr), is_raw_w
        return None

    def __enter__(self) -> InMemorySafetensorsOverlayGuard:
        assert_zero_forward_hooks(self.model, "InMemorySafetensorsOverlayGuard::__enter__")
        if not self.safetensors_path.is_file():
            raise FileNotFoundError(f"Missing overlay safetensors shard: {self.safetensors_path}")

        state_tensors: dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            state_tensors[name] = param
        for name, buf in self.model.named_buffers():
            state_tensors[name] = buf

        with torch.no_grad(), safe_open(str(self.safetensors_path), framework="pt", device="cpu") as sf:
            all_keys = sorted(sf.keys())
            all_keys_set = set(all_keys)
            consumed_scales: set[str] = set()

            for key in all_keys:
                if key in consumed_scales:
                    continue
                if key.endswith(".scales"):
                    blk_mate = key[: -len(".scales")] + ".blocks"
                    if blk_mate in all_keys_set:
                        continue
                    raise ValueError(f"MXFP8 overlay scale key {key!r} missing companion {blk_mate!r}")
                if key.endswith("_scale"):
                    w_mate = key[: -len("_scale")]
                    if w_mate in all_keys_set:
                        continue
                    raise ValueError(f"MXFP8 overlay scale key {key!r} missing companion {w_mate!r}")

                # Check if `key` is paired with `.scales` (`.blocks`/`.scales`) OR `*_scale` (`TmlRaw` MXFP8):
                paired_mxfp8: tuple[torch.Tensor, torch.Tensor, str] | None = None
                if key.endswith(".blocks"):
                    scale_key = key[: -len(".blocks")] + ".scales"
                    if scale_key not in all_keys_set:
                        raise ValueError(f"MXFP8 overlay key {key!r} missing companion {scale_key!r}")
                    consumed_scales.add(scale_key)
                    paired_mxfp8 = (
                        sf.get_tensor(key),
                        sf.get_tensor(scale_key),
                        key[: -len(".blocks")],
                    )
                elif f"{key}_scale" in all_keys_set:
                    scale_key = f"{key}_scale"
                    consumed_scales.add(scale_key)
                    paired_mxfp8 = (
                        sf.get_tensor(key),
                        sf.get_tensor(scale_key),
                        key,
                    )

                if paired_mxfp8 is not None:
                    ov_blocks, ov_scales, base_logical_key = paired_mxfp8

                    # Direct MXFP8 `(blocks, scales)` / `(_blocks, _scales)` / `(weight, weight_scale)` match on model?
                    matched_direct_mxfp8 = False
                    for cand_logical, swap_w13 in _candidate_model_keys(base_logical_key):
                        for bk_name, sk_name in (
                            (f"{cand_logical}.blocks", f"{cand_logical}.scales"),
                            (f"{cand_logical}_blocks", f"{cand_logical}_scales"),
                            (cand_logical, f"{cand_logical}_scale"),
                        ):
                            if bk_name in state_tensors and sk_name in state_tensors:
                                dst_b = state_tensors[bk_name]
                                dst_s = state_tensors[sk_name]
                                if not self.is_delta and not swap_w13:
                                    self._save_full_once(dst_b, bk_name)
                                    self._save_full_once(dst_s, sk_name)
                                    if dst_b.dtype == torch.float8_e4m3fn and ov_blocks.dtype == torch.uint8:
                                        dst_b.copy_(ov_blocks.view(torch.float8_e4m3fn).to(dst_b.device))
                                    elif dst_b.dtype == torch.uint8 and ov_blocks.dtype == torch.float8_e4m3fn:
                                        dst_b.copy_(ov_blocks.view(torch.uint8).to(dst_b.device))
                                    else:
                                        dst_b.copy_(ov_blocks.to(device=dst_b.device, dtype=dst_b.dtype))
                                    dst_s.copy_(ov_scales.to(device=dst_s.device, dtype=dst_s.dtype))
                                else:
                                    deq = dequantize_mxfp8_1x32_torch(ov_blocks, ov_scales)
                                    if swap_w13:
                                        deq = (
                                            deinterleave_w13_to_gate_up(deq)
                                            if "w13_weight" in base_logical_key
                                            else interleave_gate_up_to_w13(deq)
                                        )
                                    self._apply_mxfp8_pair_onto_module_buffers(
                                        dst_b, dst_s, deq, label=cand_logical
                                    )
                                self.applied_keys.append(key)
                                matched_direct_mxfp8 = True
                                break
                        if matched_direct_mxfp8:
                            break
                    if matched_direct_mxfp8:
                        continue

                    # Otherwise dequantize overlay MXFP8 (`1x32` E8M0) and apply onto HF dense `bf16`/`fp32` param / slice:
                    ov_tensor = dequantize_mxfp8_1x32_torch(ov_blocks, ov_scales)
                    logical_key = base_logical_key
                else:
                    ov_tensor = sf.get_tensor(key)
                    logical_key = key
                    if (
                        ov_tensor.dtype == torch.float8_e4m3fn
                        and any(tok in logical_key for tok in (".experts.w13_weight", ".experts.w2_weight"))
                    ):
                        raise ValueError(
                            f"MXFP8 expert tensor {key!r} (float8_e4m3fn) missing companion '{key}_scale'"
                        )

                is_unembed_target = logical_key.endswith(("unembed.weight", "lm_head.weight"))

                # 1. Try full-parameter / full-buffer match (or full-layer MXFP8 target on model):
                matched_full = False
                for cand, swap_w13 in _candidate_model_keys(logical_key):
                    if cand in state_tensors:
                        dst = state_tensors[cand]
                        src = ov_tensor
                        if swap_w13:
                            src = (
                                deinterleave_w13_to_gate_up(src)
                                if "w13_weight" in logical_key
                                else interleave_gate_up_to_w13(src)
                            )
                        self._save_full_once(dst, cand)
                        self._apply_dense_update(
                            dst,
                            src,
                            allow_vocab_unpad=(is_unembed_target or cand.endswith("lm_head.weight")),
                        )
                        self.applied_keys.append(key)
                        matched_full = True
                        break
                    for bk_name, sk_name in (
                        (f"{cand}.blocks", f"{cand}.scales"),
                        (f"{cand}_blocks", f"{cand}_scales"),
                        (cand, f"{cand}_scale"),
                    ):
                        if bk_name in state_tensors and sk_name in state_tensors:
                            src = ov_tensor
                            if swap_w13:
                                src = (
                                    deinterleave_w13_to_gate_up(src)
                                    if "w13_weight" in logical_key
                                    else interleave_gate_up_to_w13(src)
                                )
                            self._apply_mxfp8_pair_onto_module_buffers(
                                state_tensors[bk_name], state_tensors[sk_name], src, label=cand
                            )
                            self.applied_keys.append(key)
                            matched_full = True
                            break
                    if matched_full:
                        break
                if matched_full:
                    continue

                # 1b. Full-layer 3D expert overlay onto `MmapLazyCompressedExperts`:
                m_full_exp = _FULL_EXPERT_LAYER_KEY_RE.match(logical_key)
                if m_full_exp is not None:
                    layer_idx = int(m_full_exp.group(1))
                    proj_kind = m_full_exp.group(2)
                    exp_mod = self._resolve_experts_module(layer_idx)
                    if getattr(exp_mod, "_is_portia_lazy_experts", False):
                        if ov_tensor.ndim != 3 or int(ov_tensor.shape[0]) != int(exp_mod.num_experts):
                            raise ValueError(
                                f"Full-layer lazy expert overlay {key!r} shape {tuple(ov_tensor.shape)} "
                                f"expected leading num_experts={exp_mod.num_experts}"
                            )
                        for e_idx in range(int(exp_mod.num_experts)):
                            self._apply_lazy_expert_2d(
                                exp_mod,
                                e_idx,
                                proj_kind,
                                ov_tensor[e_idx],
                                name=f"layers.{layer_idx}.mlp.experts[{e_idx}].{proj_kind}",
                            )
                        self.applied_keys.append(key)
                        continue

                # 2. Try per-expert 2D slice match (`layers.{L}.mlp.experts.{e}.{gate_up_proj,down_proj,w13_weight,w2_weight,...}`):
                m_exp = _PER_EXPERT_KEY_RE.match(logical_key)
                if m_exp is not None:
                    layer_idx = int(m_exp.group(1))
                    expert_idx = int(m_exp.group(2))
                    proj_kind = m_exp.group(3)
                    exp_mod = self._resolve_experts_module(layer_idx)
                    if getattr(exp_mod, "_is_portia_lazy_experts", False):
                        self._apply_lazy_expert_2d(
                            exp_mod,
                            expert_idx,
                            proj_kind,
                            ov_tensor,
                            name=f"layers.{layer_idx}.mlp.experts[{expert_idx}].{proj_kind}",
                        )
                        self.applied_keys.append(key)
                        continue

                    if proj_kind in ("gate_up_proj", "w13_weight", "gate_proj", "up_proj"):
                        mxfp8_pair = self._find_mxfp8_buffer_pair_on_experts(exp_mod, is_down=False)
                        if mxfp8_pair is not None:
                            dst_b, dst_s, is_w13_mod = mxfp8_pair
                            src = ov_tensor
                            if proj_kind == "w13_weight" and not is_w13_mod:
                                src = deinterleave_w13_to_gate_up(src)
                            elif proj_kind == "gate_up_proj" and is_w13_mod:
                                src = interleave_gate_up_to_w13(src)
                            self._apply_mxfp8_pair_onto_module_buffers(
                                dst_b,
                                dst_s,
                                src,
                                expert_idx=expert_idx,
                                label=f"layers.{layer_idx}.mlp.experts.gate_up",
                            )
                        else:
                            is_w13_mod = hasattr(exp_mod, "w13_weight") and not hasattr(exp_mod, "gate_up_proj")
                            dst_3d = exp_mod.w13_weight if is_w13_mod else exp_mod.gate_up_proj
                            self._save_slice_once(
                                dst_3d, expert_idx, f"layers.{layer_idx}.mlp.experts[{expert_idx}].gate_up_proj"
                            )
                            if proj_kind in ("gate_proj", "up_proj"):
                                half = int(dst_3d.shape[1]) // 2
                                dst_sub = (
                                    dst_3d[expert_idx, :half, :]
                                    if proj_kind == "gate_proj"
                                    else dst_3d[expert_idx, half:, :]
                                )
                                self._apply_dense_update(dst_sub, ov_tensor)
                            else:
                                src = ov_tensor
                                if proj_kind == "w13_weight" and not is_w13_mod:
                                    src = deinterleave_w13_to_gate_up(src)
                                elif proj_kind == "gate_up_proj" and is_w13_mod:
                                    src = interleave_gate_up_to_w13(src)
                                self._apply_dense_update(dst_3d[expert_idx], src)
                        self.applied_keys.append(key)
                        continue

                    if proj_kind in ("down_proj", "w2_weight"):
                        mxfp8_pair = self._find_mxfp8_buffer_pair_on_experts(exp_mod, is_down=True)
                        if mxfp8_pair is not None:
                            dst_b, dst_s, _ = mxfp8_pair
                            self._apply_mxfp8_pair_onto_module_buffers(
                                dst_b,
                                dst_s,
                                ov_tensor,
                                expert_idx=expert_idx,
                                label=f"layers.{layer_idx}.mlp.experts.down",
                            )
                        else:
                            dst_3d = (
                                exp_mod.w2_weight
                                if (hasattr(exp_mod, "w2_weight") and not hasattr(exp_mod, "down_proj"))
                                else exp_mod.down_proj
                            )
                            self._save_slice_once(
                                dst_3d, expert_idx, f"layers.{layer_idx}.mlp.experts[{expert_idx}].down_proj"
                            )
                            self._apply_dense_update(dst_3d[expert_idx], ov_tensor)
                        self.applied_keys.append(key)
                        continue

                raise KeyError(
                    f"Overlay key {key!r} could not be resolved against Inkling2Loop model parameters"
                )

        assert_zero_forward_hooks(self.model, "InMemorySafetensorsOverlayGuard::__enter__::post")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        max_diff = 0.0
        with torch.no_grad():
            for saved_lazy in reversed(list(self._saved_lazy.values())):
                if saved_lazy.is_down:
                    saved_lazy.exp_mod.set_expert_down_overlay(saved_lazy.expert_idx, saved_lazy.prev_overlay)
                    restored_2d = saved_lazy.exp_mod.get_expert_down(saved_lazy.expert_idx)
                else:
                    saved_lazy.exp_mod.set_expert_gate_up_overlay(saved_lazy.expert_idx, saved_lazy.prev_overlay)
                    restored_2d = saved_lazy.exp_mod.get_expert_gate_up(saved_lazy.expert_idx)
                diff = float((restored_2d.float() - saved_lazy.orig_effective_2d.float()).abs().max().item())
                max_diff = max(max_diff, diff)
                if not torch.equal(_bytes_view(restored_2d), _bytes_view(saved_lazy.orig_effective_2d)):
                    raise RuntimeError(
                        f"Bit-exact restore failed on lazy expert slice {saved_lazy.name}: raw byte mismatch"
                    )

            for saved in reversed(list(self._saved_slices.values())):
                dst_slice = saved.target_3d[saved.expert_idx]
                dst_slice.copy_(saved.orig_2d)
                if dst_slice.is_floating_point() and dst_slice.dtype != torch.float8_e4m3fn:
                    diff = float((dst_slice.float() - saved.orig_2d.float()).abs().max().item())
                else:
                    diff = float(
                        (_bytes_view(dst_slice).to(torch.int16) - _bytes_view(saved.orig_2d).to(torch.int16))
                        .abs()
                        .max()
                        .item()
                    )
                max_diff = max(max_diff, diff)
                if not torch.equal(_bytes_view(dst_slice), _bytes_view(saved.orig_2d)):
                    raise RuntimeError(
                        f"Bit-exact restore failed on expert slice {saved.name}: raw byte mismatch"
                    )

            for saved in reversed(list(self._saved_full.values())):
                saved.target.copy_(saved.orig)
                if saved.target.is_floating_point() and saved.target.dtype != torch.float8_e4m3fn:
                    diff = float((saved.target.float() - saved.orig.float()).abs().max().item())
                else:
                    diff = float(
                        (_bytes_view(saved.target).to(torch.int16) - _bytes_view(saved.orig).to(torch.int16))
                        .abs()
                        .max()
                        .item()
                    )
                max_diff = max(max_diff, diff)
                if not torch.equal(_bytes_view(saved.target), _bytes_view(saved.orig)):
                    raise RuntimeError(
                        f"Bit-exact restore failed on parameter {saved.name}: raw byte mismatch"
                    )

        self.max_restore_abs_diff = max_diff
        if max_diff != 0.0:
            raise RuntimeError(
                f"Weight restoration violated bit-exactness: max|W_restored - W_orig| = {max_diff} != 0.0"
            )
        self.bit_exact_restored = True
        self._saved_full.clear()
        self._saved_slices.clear()
        self._saved_lazy.clear()
        assert_zero_forward_hooks(self.model, "InMemorySafetensorsOverlayGuard::__exit__")
        return False


def _resolve_stock_bf16_for_key(
    key: str,
    patch_raw: torch.Tensor,
    *,
    stock_tensors: Mapping[str, torch.Tensor] | None,
    stock_safetensors_path: Path | None,
    model: torch.nn.Module | None,
) -> tuple[torch.Tensor | None, bool]:
    """Resolve matching `bfloat16` CPU stock reference tensor for `key` (`(stock_bf16, needs_unpad)`)."""
    is_unembed_target = key.endswith(("unembed.weight", "lm_head.weight"))
    if stock_tensors is not None:
        if key in stock_tensors:
            return stock_tensors[key].detach().cpu().to(torch.bfloat16), is_unembed_target
        for cand, swap_w13 in _candidate_model_keys(key):
            if cand in stock_tensors:
                st = stock_tensors[cand].detach().cpu().float()
                if swap_w13:
                    st = (
                        interleave_gate_up_to_w13(st)
                        if "w13_weight" in key
                        else deinterleave_w13_to_gate_up(st)
                    )
                return st.to(torch.bfloat16), (is_unembed_target or cand.endswith("lm_head.weight"))

    if stock_safetensors_path is not None:
        with safe_open(str(stock_safetensors_path), framework="pt", device="cpu") as sf_st:
            st_keys = set(sf_st.keys())
            if key in st_keys:
                return sf_st.get_tensor(key).to(torch.bfloat16), is_unembed_target
            for cand, swap_w13 in _candidate_model_keys(key):
                if cand in st_keys:
                    st = sf_st.get_tensor(cand).float()
                    if swap_w13:
                        st = (
                            interleave_gate_up_to_w13(st)
                            if "w13_weight" in key
                            else deinterleave_w13_to_gate_up(st)
                        )
                    return st.to(torch.bfloat16), (is_unembed_target or cand.endswith("lm_head.weight"))

    if model is not None:
        state_tensors: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            state_tensors[name] = param
        for name, buf in model.named_buffers():
            state_tensors[name] = buf
        for cand, swap_w13 in _candidate_model_keys(key):
            if cand in state_tensors:
                st = state_tensors[cand].detach().cpu().float()
                if swap_w13:
                    st = (
                        interleave_gate_up_to_w13(st)
                        if "w13_weight" in key
                        else deinterleave_w13_to_gate_up(st)
                    )
                return st.to(torch.bfloat16), (is_unembed_target or cand.endswith("lm_head.weight"))
            for bk_name, sk_name in (
                (f"{cand}.blocks", f"{cand}.scales"),
                (f"{cand}_blocks", f"{cand}_scales"),
                (cand, f"{cand}_scale"),
            ):
                if bk_name in state_tensors and sk_name in state_tensors:
                    deq = dequantize_mxfp8_1x32_torch(state_tensors[bk_name], state_tensors[sk_name])
                    if swap_w13:
                        deq = (
                            interleave_gate_up_to_w13(deq)
                            if "w13_weight" in key
                            else deinterleave_w13_to_gate_up(deq)
                        )
                    return deq.to(torch.bfloat16), False

        m_full_exp = _FULL_EXPERT_LAYER_KEY_RE.match(key)
        if m_full_exp is not None:
            layer_idx = int(m_full_exp.group(1))
            proj_kind = m_full_exp.group(2)
            tm, _ = unwrap_inkling_text_model(model)
            exp_mod = tm.layers[layer_idx].mlp.experts
            if getattr(exp_mod, "_is_portia_lazy_experts", False):
                is_down = proj_kind in ("down_proj", "w2_weight")
                rows = [
                    (
                        exp_mod.get_expert_down(e, include_overlay=False)
                        if is_down
                        else exp_mod.get_expert_gate_up(e, include_overlay=False)
                    )
                    .detach()
                    .cpu()
                    .float()
                    for e in range(int(exp_mod.num_experts))
                ]
                st3 = torch.stack(rows, dim=0)
                if proj_kind == "w13_weight":
                    st3 = interleave_gate_up_to_w13(st3)
                return st3.to(torch.bfloat16), False

        m_exp = _PER_EXPERT_KEY_RE.match(key)
        if m_exp is not None:
            layer_idx = int(m_exp.group(1))
            expert_idx = int(m_exp.group(2))
            proj_kind = m_exp.group(3)
            tm, _ = unwrap_inkling_text_model(model)
            exp_mod = tm.layers[layer_idx].mlp.experts
            if getattr(exp_mod, "_is_portia_lazy_experts", False):
                if proj_kind in ("gate_up_proj", "w13_weight", "gate_proj", "up_proj"):
                    st = exp_mod.get_expert_gate_up(expert_idx, include_overlay=False).detach().cpu().float()
                    if proj_kind in ("gate_proj", "up_proj"):
                        half = int(st.shape[0]) // 2
                        st = st[:half] if proj_kind == "gate_proj" else st[half:]
                    elif proj_kind == "w13_weight":
                        st = interleave_gate_up_to_w13(st)
                    return st.to(torch.bfloat16), False
                if proj_kind in ("down_proj", "w2_weight"):
                    st = exp_mod.get_expert_down(expert_idx, include_overlay=False).detach().cpu().float()
                    return st.to(torch.bfloat16), False
            if proj_kind in ("gate_up_proj", "w13_weight", "gate_proj", "up_proj"):
                mxfp8_pair = InMemorySafetensorsOverlayGuard._find_mxfp8_buffer_pair_on_experts(
                    exp_mod, is_down=False
                )
                if mxfp8_pair is not None:
                    dst_b, dst_s, is_w13_mod = mxfp8_pair
                    st = dequantize_mxfp8_1x32_torch(dst_b[expert_idx], dst_s[expert_idx])
                else:
                    is_w13_mod = hasattr(exp_mod, "w13_weight") and not hasattr(exp_mod, "gate_up_proj")
                    dst_3d = exp_mod.w13_weight if is_w13_mod else exp_mod.gate_up_proj
                    st = dst_3d[expert_idx].detach().cpu().float()
                if proj_kind in ("gate_proj", "up_proj"):
                    if is_w13_mod:
                        st = deinterleave_w13_to_gate_up(st)
                    half = int(st.shape[0]) // 2
                    st = st[:half] if proj_kind == "gate_proj" else st[half:]
                elif proj_kind == "w13_weight" and not is_w13_mod:
                    st = interleave_gate_up_to_w13(st)
                elif proj_kind == "gate_up_proj" and is_w13_mod:
                    st = deinterleave_w13_to_gate_up(st)
                return st.to(torch.bfloat16), False
            if proj_kind in ("down_proj", "w2_weight"):
                mxfp8_pair = InMemorySafetensorsOverlayGuard._find_mxfp8_buffer_pair_on_experts(
                    exp_mod, is_down=True
                )
                if mxfp8_pair is not None:
                    dst_b, dst_s, _ = mxfp8_pair
                    st = dequantize_mxfp8_1x32_torch(dst_b[expert_idx], dst_s[expert_idx])
                else:
                    dst_3d = (
                        exp_mod.w2_weight
                        if (hasattr(exp_mod, "w2_weight") and not hasattr(exp_mod, "down_proj"))
                        else exp_mod.down_proj
                    )
                    st = dst_3d[expert_idx].detach().cpu().float()
                return st.to(torch.bfloat16), False

    _ = patch_raw
    return None, is_unembed_target


def export_matched_sham(
    patch_safetensors_path: Path | str,
    out_sham_safetensors_path: Path | str,
    *,
    stock_safetensors_path: Path | str | None = None,
    stock_tensors: Mapping[str, torch.Tensor] | None = None,
    model: torch.nn.Module | None = None,
    is_delta: bool = False,
    seed: int = 42,
    num_polish_iters: int = 8,
    max_norm_ratio_err: float = 0.001,
    max_abs_cos: float = 0.0005,
) -> dict[str, Any]:
    """Export a post-cast `bfloat16` matched sham `.safetensors` overlay (`A2 P1-7`).

    Runs an `8`-iteration post-cast BF16 polish strictly on `changed = (stock != patch)` coordinates,
    guaranteeing AFTER `torch.bfloat16` quantization that:
      1. Untouched coordinates (`~changed`) remain bit-exact (`0` delta / `sham == stock`),
      2. `|norm_ratio - 1.0| <= max_norm_ratio_err` (`0.001`), and
      3. `|cos(eff_delta_sham, eff_delta_patch)| <= max_abs_cos` (`0.0005`).
    """
    if num_polish_iters < 1:
        raise ValueError(f"num_polish_iters must be >= 1, got {num_polish_iters}")
    if max_norm_ratio_err <= 0.0 or max_abs_cos <= 0.0:
        raise ValueError("max_norm_ratio_err and max_abs_cos must be > 0")

    patch_path = Path(patch_safetensors_path)
    out_path = Path(out_sham_safetensors_path)
    stock_path = Path(stock_safetensors_path) if stock_safetensors_path is not None else None
    if not patch_path.is_file():
        raise FileNotFoundError(f"Missing patch safetensors: {patch_path}")

    sham_out_tensors: dict[str, torch.Tensor] = {}
    tensor_receipts: dict[str, dict[str, Any]] = {}
    max_nr_err_seen = 0.0
    max_cos_seen = 0.0

    with safe_open(str(patch_path), framework="pt", device="cpu") as sf_patch:
        all_keys = sorted(sf_patch.keys())
        for key_idx, key in enumerate(all_keys):
            patch_raw = sf_patch.get_tensor(key)
            if patch_raw.dtype == torch.float8_e4m3fn:
                patch_f32 = _F8_E4M3FN_LUT[patch_raw.view(torch.uint8).long()]
            else:
                patch_f32 = patch_raw.detach().cpu().float()

            stock_bf16, allow_unpad = _resolve_stock_bf16_for_key(
                key,
                patch_f32,
                stock_tensors=stock_tensors,
                stock_safetensors_path=stock_path,
                model=model,
            )
            has_explicit_stock = stock_bf16 is not None
            if not is_delta and stock_bf16 is None:
                raise ValueError(
                    f"export_matched_sham with is_delta=False requires stock_tensors, stock_safetensors_path, "
                    f"or model to resolve stock reference for {key!r}"
                )

            if stock_bf16 is not None:
                if (
                    allow_unpad
                    and patch_f32.ndim == 2
                    and stock_bf16.ndim == 2
                    and int(patch_f32.shape[1]) == int(stock_bf16.shape[1])
                    and int(patch_f32.shape[0]) > int(stock_bf16.shape[0])
                ):
                    patch_f32 = patch_f32[: int(stock_bf16.shape[0])]
                if tuple(int(x) for x in patch_f32.shape) != tuple(int(x) for x in stock_bf16.shape):
                    raise ValueError(
                        f"Patch tensor {key!r} shape {tuple(patch_f32.shape)} != stock shape {tuple(stock_bf16.shape)}"
                    )

            if is_delta:
                patch_delta_bf16 = patch_f32.to(torch.bfloat16)
                if has_explicit_stock:
                    assert stock_bf16 is not None
                    st_c_full = stock_bf16
                    patch_eff_full = (st_c_full.float() + patch_delta_bf16.float()).to(torch.bfloat16)
                    changed = st_c_full != patch_eff_full
                    st_changed = st_c_full[changed]
                    d_patch_c = patch_eff_full[changed].double() - st_changed.double()
                else:
                    changed = patch_delta_bf16 != 0
                    st_changed = None
                    d_patch_c = patch_delta_bf16[changed].double()
            else:
                assert stock_bf16 is not None
                patch_full_bf16 = patch_f32.to(torch.bfloat16)
                changed = stock_bf16 != patch_full_bf16
                st_changed = stock_bf16[changed]
                d_patch_c = patch_full_bf16[changed].double() - st_changed.double()

            n_changed = int(changed.sum().item())
            target_norm = float(torch.linalg.vector_norm(d_patch_c).item()) if n_changed > 0 else 0.0

            if n_changed == 0 or target_norm == 0.0:
                sham_tensor = (
                    torch.zeros_like(patch_f32, dtype=torch.bfloat16)
                    if is_delta
                    else stock_bf16.clone()  # type: ignore[union-attr]
                )
                sham_out_tensors[key] = sham_tensor.contiguous()
                tensor_receipts[key] = {
                    "changed_coords": 0,
                    "patch_norm": 0.0,
                    "sham_norm": 0.0,
                    "norm_ratio": 1.0,
                    "cosine_with_patch": 0.0,
                    "untouched_coords_exact": True,
                }
                continue

            if n_changed < 2:
                raise ValueError(
                    f"export_matched_sham requires >= 2 changed coordinates on {key!r}, got {n_changed}"
                )

            u_c = d_patch_c / target_norm

            def _eval_bf16_cand(q_c: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
                if is_delta:
                    if has_explicit_stock:
                        assert st_changed is not None
                        w_eff = (st_changed.float() + q_c.float()).to(torch.bfloat16)
                        d_eff = w_eff.double() - st_changed.double()
                    else:
                        d_eff = q_c.double()
                else:
                    assert st_changed is not None
                    d_eff = q_c.double() - st_changed.double()
                e_norm = float(torch.linalg.vector_norm(d_eff).item())
                if e_norm <= 1e-30:
                    return d_eff, 0.0, 0.0, 1.0
                nr = e_norm / target_norm
                cs = float(torch.dot(d_eff, u_c).item()) / e_norm
                return d_eff, e_norm, nr, cs

            def _quantize_from_continuous(v_cont: torch.Tensor) -> torch.Tensor:
                if is_delta:
                    return v_cont.to(torch.bfloat16)
                assert st_changed is not None
                return (st_changed.double() + v_cont).to(torch.bfloat16)

            gen = torch.Generator(device="cpu").manual_seed(
                (int(seed) + key_idx * 1009) & 0x7FFF_FFFF_FFFF_FFFF
            )
            env_scale = 0.5 * d_patch_c.abs() + 0.5 * (target_norm / math.sqrt(float(n_changed)))
            v_c = torch.zeros_like(d_patch_c)
            for _ in range(8):
                raw_z = torch.randn((n_changed,), generator=gen, dtype=torch.float64) * env_scale
                proj_z = raw_z - torch.dot(raw_z, u_c) * u_c
                zn = float(torch.linalg.vector_norm(proj_z).item())
                if zn > 1e-30:
                    v_c = proj_z * (target_norm / zn)
                    break
            else:
                alt = torch.zeros_like(u_c)
                alt[int(torch.argmin(u_c.abs()).item())] = 1.0
                proj_z = alt - torch.dot(alt, u_c) * u_c
                v_c = proj_z * (target_norm / torch.linalg.vector_norm(proj_z))

            best_q_c: torch.Tensor | None = None
            best_score = float("inf")
            best_stats = (0.0, 0.0, 1.0)

            # 8-iteration post-cast BF16 polish loop (`A2 P1-7`):
            for _it in range(num_polish_iters):
                q_cand = _quantize_from_continuous(v_c)
                d_eff, e_norm, nr, cs = _eval_bf16_cand(q_cand)
                if e_norm <= 1e-30:
                    v_c = v_c * 2.0
                    continue
                score = max(abs(nr - 1.0) / max_norm_ratio_err, abs(cs) / max_abs_cos)
                if score < best_score:
                    best_score = score
                    best_q_c = q_cand.clone()
                    best_stats = (e_norm, nr, cs)
                proj_err = torch.dot(d_eff, u_c)
                v_c = (v_c - 0.85 * proj_err * u_c) * ((target_norm / e_norm) ** 0.85)

            q_final_cand = _quantize_from_continuous(v_c)
            _, e_norm_f, nr_f, cs_f = _eval_bf16_cand(q_final_cand)
            if e_norm_f > 1e-30:
                sc_f = max(abs(nr_f - 1.0) / max_norm_ratio_err, abs(cs_f) / max_abs_cos)
                if sc_f < best_score:
                    best_score = sc_f
                    best_q_c = q_final_cand.clone()
                    best_stats = (e_norm_f, nr_f, cs_f)

            assert best_q_c is not None

            # If small `n_changed` left > 1-ulp BF16 collective rounding residual, apply deterministic 1-ulp BF16 trim:
            if best_score > 1.0:
                pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
                neg_inf = torch.tensor(float("-inf"), dtype=torch.bfloat16)
                probe_k = min(n_changed, 256)
                cur_q = best_q_c.clone()
                cur_d, cur_en, cur_nr, cur_cs = _eval_bf16_cand(cur_q)
                cur_dot = float(torch.dot(cur_d, u_c).item())
                cur_sq = cur_en * cur_en
                for _ulp_step in range(96):
                    if abs(cur_nr - 1.0) <= max_norm_ratio_err and abs(cur_cs) <= max_abs_cos:
                        break
                    improved = False
                    best_step_idx = -1
                    best_step_val = cur_q[0]
                    best_step_score = best_score
                    for idx_c in range(probe_k):
                        orig_val = cur_q[idx_c]
                        old_di = float(cur_d[idx_c].item())
                        ui = float(u_c[idx_c].item())
                        for dir_inf in (pos_inf, neg_inf):
                            cand_val = torch.nextafter(orig_val, dir_inf)
                            if not torch.isfinite(cand_val):
                                continue
                            if is_delta:
                                if has_explicit_stock:
                                    assert st_changed is not None
                                    sti = st_changed[idx_c]
                                    new_di = float(
                                        ((sti.float() + cand_val.float()).to(torch.bfloat16).double() - sti.double()).item()
                                    )
                                else:
                                    new_di = float(cand_val.double().item())
                            else:
                                assert st_changed is not None
                                new_di = float((cand_val.double() - st_changed[idx_c].double()).item())
                            new_sq = max(0.0, cur_sq - old_di * old_di + new_di * new_di)
                            if new_sq <= 1e-60:
                                continue
                            new_en = math.sqrt(new_sq)
                            new_nr = new_en / target_norm
                            new_dot = cur_dot + (new_di - old_di) * ui
                            new_cs = new_dot / new_en
                            cand_sc = max(abs(new_nr - 1.0) / max_norm_ratio_err, abs(new_cs) / max_abs_cos)
                            if cand_sc < best_step_score - 1e-12:
                                best_step_score = cand_sc
                                best_step_idx = idx_c
                                best_step_val = cand_val
                                improved = True
                    if not improved:
                        break
                    cur_q[best_step_idx] = best_step_val
                    cur_d, cur_en, cur_nr, cur_cs = _eval_bf16_cand(cur_q)
                    cur_dot = float(torch.dot(cur_d, u_c).item())
                    cur_sq = cur_en * cur_en
                    best_q_c = cur_q.clone()
                    best_score = best_step_score
                    best_stats = (cur_en, cur_nr, cur_cs)

            if is_delta:
                sham_full = torch.zeros(patch_f32.shape, dtype=torch.bfloat16)
                sham_full[changed] = best_q_c
                untouched_ok = bool((sham_full[~changed] == 0).all().item())
            else:
                assert stock_bf16 is not None
                sham_full = stock_bf16.clone()
                sham_full[changed] = best_q_c
                untouched_ok = bool(torch.equal(sham_full[~changed], stock_bf16[~changed]))

            # Post-cast BF16 H=0 verification from materialized `sham_full`:
            _, final_en, final_nr, final_cs = _eval_bf16_cand(sham_full[changed])
            nr_err = abs(final_nr - 1.0)
            abs_cs = abs(final_cs)
            if not untouched_ok:
                raise RuntimeError(f"export_matched_sham mutated untouched coordinates on {key!r}")
            if nr_err > max_norm_ratio_err or abs_cs > max_abs_cos:
                raise ValueError(
                    f"Post-cast BF16 sham polish failed tolerance on {key!r}: "
                    f"norm_ratio={final_nr:.6f} (|err|={nr_err:.6f} > {max_norm_ratio_err}), "
                    f"cos={final_cs:.6f} (|cos|={abs_cs:.6f} > {max_abs_cos})"
                )

            max_nr_err_seen = max(max_nr_err_seen, nr_err)
            max_cos_seen = max(max_cos_seen, abs_cs)
            sham_out_tensors[key] = sham_full.contiguous()
            tensor_receipts[key] = {
                "changed_coords": n_changed,
                "patch_norm": target_norm,
                "sham_norm": final_en,
                "norm_ratio": final_nr,
                "cosine_with_patch": final_cs,
                "untouched_coords_exact": untouched_ok,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        sham_out_tensors,
        str(out_path),
        metadata={
            "kind": "portia-matched-sham-bf16",
            "is_delta": "true" if is_delta else "false",
            "seed": str(seed),
            "num_polish_iters": str(num_polish_iters),
        },
    )
    return {
        "out_safetensors_path": str(out_path),
        "is_delta": bool(is_delta),
        "seed": int(seed),
        "num_polish_iters": int(num_polish_iters),
        "max_norm_ratio_abs_err": max_nr_err_seen,
        "max_abs_cosine": max_cos_seen,
        "tensors": tensor_receipts,
    }


def _grade_prompt_rollout_h0(prompt_item: Mapping[str, Any], decoded_text: str, cot_truncated: bool, gen_count: int) -> bool:
    """Deterministic `h0_pass` grader for `PatchEvalTargetSpec::Prompts`."""
    if gen_count <= 0 or cot_truncated:
        return False
    exp_sub = prompt_item.get("expected_substring")
    if exp_sub is not None and str(exp_sub) not in decoded_text:
        return False
    exp_any = prompt_item.get("expected_any_substrings")
    if exp_any and not any(str(s) in decoded_text for s in exp_any):
        return False
    forb = prompt_item.get("forbidden_substring")
    if forb is not None and str(forb) in decoded_text:
        return False
    return True


def _canonical_bundle_arm(arm_name: str, weights_kind: str) -> str:
    low = arm_name.strip().lower()
    if low in VALID_ARMS:
        return low
    if weights_kind == "unpatched_stock":
        return "stock"
    if weights_kind == "cartridge_manifest":
        return "exomonad"
    if "sham" in low:
        return "sham"
    return "patch"


def run_patch_eval_spec(
    spec: Mapping[str, Any] | Path | str,
    *,
    checkpoint_dir: Path | str | None = None,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    out_dir_override: Path | str | None = None,
    run_id: str = "patch_eval_v2_3",
) -> dict[str, Any]:
    """Execute a `PatchEvalSpecManifest` (`Ticket 2`) across `stock / sham / patch` arms with `0` hooks."""
    if isinstance(spec, (Path, str)):
        manifest = json.loads(Path(spec).read_text(encoding="utf-8"))
    else:
        manifest = dict(spec)

    if model is None or tokenizer is None:
        ckpt = checkpoint_dir or manifest.get("checkpoint_dir")
        if not ckpt:
            raise ValueError("checkpoint_dir or pre-loaded (model, tokenizer) is required for run_patch_eval_spec")
        model, tokenizer = load_inkling_model_and_tokenizer(ckpt)

    assert_zero_forward_hooks(model, "run_patch_eval_spec::entry")

    arms_map = manifest.get("arms") or {}
    if not arms_map:
        raise ValueError("PatchEvalSpecManifest.arms must be non-empty")

    target = manifest.get("tasks_or_prompts") or {}
    target_kind = str(target.get("kind") or "prompts").lower()
    if target_kind != "prompts":
        raise ValueError(
            f"Unsupported PatchEvalTargetSpec kind={target_kind!r} in standalone lab runner; "
            "use kind='prompts' or invoke 'portia-lab gym' for containerized DeepSWE tasks"
        )
    prompts = target.get("prompts") or []
    if not prompts:
        raise ValueError("PatchEvalTargetSpec::Prompts.prompts must be non-empty")

    base_seed = int(manifest.get("seed", 42))
    req_kinds = [normalize_anchor_kind(k) for k in (manifest.get("anchor_kinds") or VALID_ANCHOR_KINDS)]
    topology = INKLING_2_MINI_3PASS
    raw_steps = manifest.get("site_steps") or []
    site_steps = (
        [int(s["step"] if isinstance(s, Mapping) else s) for s in raw_steps]
        if raw_steps
        else list(range(topology.total_visit_steps))
    )
    _ = [visit_step_to_coord(s, topology) for s in site_steps]

    # Order `"stock"` first when present so sibling `"sham"` / `"patch"` anchors link `parent_anchor_id` to `"stock"`:
    ordered_arm_names = sorted(
        arms_map.keys(),
        key=lambda k: (0 if k.strip().lower() == "stock" else 1, k),
    )

    anchors_out: list[AnchorRecord] = []
    ef_out: list[ExpertFireRecord] = []
    as_out: list[AttnSpanRecord] = []
    mlp_chunks: list[torch.Tensor] = []
    res_chunks: list[torch.Tensor] = []

    stock_anchor_by_item_kind: dict[tuple[str, str], int] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    max_restore_err = 0.0
    tm, text_cfg = unwrap_inkling_text_model(model)
    d_model = int(getattr(text_cfg, "hidden_size", 64))
    base_moe_inter = int(getattr(text_cfg, "moe_intermediate_size", 32))

    # Capture streaming SHA-256 digests of all parameters & buffers (`0` extra GPU memory!):
    baseline_state_digests = _snapshot_model_state_digests(model)

    for arm_name in ordered_arm_names:
        arm_spec = arms_map[arm_name] or {}
        w_spec = arm_spec.get("weights") or {"kind": "unpatched_stock"}
        w_kind = str(w_spec.get("kind") or "unpatched_stock").lower()
        arm_col = _canonical_bundle_arm(arm_name, w_kind)

        def _run_arm_prompts(sidecar_bank: Any = None, active_bank: str = "Base") -> tuple[int, int]:
            passed_cnt = 0
            total_cnt = 0
            for p_idx, p_item in enumerate(prompts):
                assert_zero_forward_hooks(model, f"run_patch_eval_spec::arm={arm_name}")
                item_id = str(p_item["item_id"])
                habitat = str(p_item.get("habitat") or "default")
                role_stance = str(p_item.get("role_stance") or "implementer")
                role_bank_cand = (
                    active_bank
                    if active_bank not in ("Base", "auto")
                    else f"ExoRole:{role_stance}"
                )
                effort = parse_tml_effort(p_item.get("effort"))
                max_new = int(p_item["max_new_tokens"]) if p_item.get("max_new_tokens") is not None else 16
                prompt_ids = encode_prompt_for_inkling(
                    tokenizer,
                    prompt_wire=str(p_item["prompt_wire"]),
                    effort=effort,
                )
                rollout = run_zero_hook_rollout(
                    model,
                    tokenizer,
                    prompt_ids,
                    max_new_tokens=max_new,
                    seed=base_seed + p_idx,
                    effort=effort,
                    sidecar_bank=sidecar_bank,
                    role_bank=role_bank_cand,
                )
                h0_ok = _grade_prompt_rollout_h0(
                    p_item,
                    rollout.decoded_assistant_text,
                    rollout.cot_truncated,
                    len(rollout.generated_token_ids),
                )
                passed_cnt += int(h0_ok)
                total_cnt += 1

                hinge_pairs = resolve_five_hinge_anchors(
                    rollout.full_token_ids,
                    tokenizer,
                    req_kinds,
                    prompt_len=len(rollout.prompt_token_ids),
                    habitat=habitat,
                )
                if not hinge_pairs:
                    continue
                spans = resolve_semantic_spans(
                    rollout.full_token_ids,
                    p_item.get("named_token_spans") or (),
                    prompt_len=len(rollout.prompt_token_ids),
                )
                token_banks = (
                    resolve_phase_banks_for_tokens(
                        rollout.full_token_ids,
                        sidecar_bank=sidecar_bank,
                        role_bank=role_bank_cand,
                    )
                    if sidecar_bank is not None
                    else None
                )
                p_route_domain = p_item.get(
                    "route_score_domain", manifest.get("route_score_domain", "exo_13")
                )
                harvest = capture_sequence_48_visits_zero_hooks(
                    model,
                    rollout.full_token_ids,
                    site_steps=site_steps,
                    anchor_positions=[pos for _, pos in hinge_pairs],
                    named_spans=spans,
                    anchor_kinds=[ak for ak, _ in hinge_pairs],
                    topology=topology,
                    sidecar_bank=sidecar_bank,
                    active_bank=active_bank,
                    per_token_banks=token_banks,
                    route_score_domain=p_route_domain,
                )
                mlp_chunks.append(harvest.mlp_in_anchors)
                res_chunks.append(harvest.resid_post_anchors)
                bounced_val = bool(p_item.get("bounced", False))

                prev_aid_in_seq: int | None = None
                for local_i, (akind, tok_pos) in enumerate(hinge_pairs):
                    aid = len(anchors_out)
                    if arm_col == "stock":
                        pid = prev_aid_in_seq
                        stock_anchor_by_item_kind[(item_id, akind)] = aid
                    else:
                        pid = stock_anchor_by_item_kind.get((item_id, akind), prev_aid_in_seq)
                    prev_aid_in_seq = aid

                    anchors_out.append(
                        AnchorRecord(
                            anchor_id=aid,
                            parent_anchor_id=pid,
                            run_id=run_id,
                            task_id=item_id,
                            arm=arm_col,
                            habitat=habitat,
                            actor_id=arm_name,
                            role_stance=role_stance,
                            turn_seq=0,
                            anchor_kind=akind,
                            tok_idx=tok_pos,
                            channel=harvest.channel_by_anchor[local_i],
                            exit_code=0 if h0_ok else 1,
                            mutated=False,
                            bounced=bounced_val,
                            kv_tokens=len(rollout.full_token_ids),
                            orient_entropy_nats=harvest.orient_entropy_by_anchor[local_i],
                            opcode_margin_logits=harvest.opcode_margin_by_anchor[local_i],
                            v41_whitened_max_lag4_cos=harvest.v41_lag4_cos_by_anchor[local_i],
                            h0_pass=h0_ok,
                            payload_preview=rollout.decoded_assistant_text[:160],
                            obs_preview="",
                        )
                    )
                    for v_idx, l_idx, ids8, w8 in harvest.expert_fires_by_anchor[local_i]:
                        ef_out.append(
                            ExpertFireRecord(
                                anchor_id=aid,
                                visit_idx=v_idx,
                                layer=l_idx,
                                top8_ids=ids8,
                                top8_weights=w8,
                            )
                        )
                    for v_idx, h_id, skind, mass in harvest.attn_spans_by_anchor[local_i]:
                        as_out.append(
                            AttnSpanRecord(
                                anchor_id=aid,
                                visit_idx=v_idx,
                                head_id=h_id,
                                span_kind=skind,
                                attn_mass=mass,
                            )
                        )
            return passed_cnt, total_cnt

        arm_restore_diff = 0.0
        if w_kind == "unpatched_stock":
            p_cnt, t_cnt = _run_arm_prompts()
        elif w_kind == "safetensors_overlay":
            raw_st_path = w_spec.get("safetensors_path") or w_spec.get("path")
            if not raw_st_path:
                raise ValueError(f"safetensors_overlay arm {arm_name!r} missing 'safetensors_path'/'path'")
            st_path = Path(raw_st_path)
            is_delta = bool(w_spec.get("is_delta", False))
            guard = InMemorySafetensorsOverlayGuard(model, st_path, is_delta=is_delta)
            with guard:
                p_cnt, t_cnt = _run_arm_prompts()
            arm_restore_diff = guard.max_restore_abs_diff
            max_restore_err = max(max_restore_err, arm_restore_diff)
        elif w_kind == "cartridge_manifest":
            raw_m_path = w_spec.get("manifest_path") or w_spec.get("path")
            if not raw_m_path:
                raise ValueError(f"cartridge_manifest arm {arm_name!r} missing 'manifest_path'/'path'")
            m_path = Path(raw_m_path)
            raw_cart = json.loads(m_path.read_text(encoding="utf-8"))
            sc_bank = VisitStepSidecarBank.from_cartridge_manifest(
                raw_cart,
                d_model=d_model,
                base_m=base_moe_inter,
                topology=topology,
                device=next(tm.parameters()).device,
            )
            sc_bank.bind_model(model, tm)
            try:
                p_cnt, t_cnt = _run_arm_prompts(sidecar_bank=sc_bank, active_bank="auto")
            finally:
                sc_bank.unbind_model()
        else:
            raise ValueError(f"Unsupported PatchEvalArmWeights kind={w_kind!r} on arm {arm_name!r}")

        # Verify all parameters & buffers match pre-run baseline SHA-256 digests (`0` GPU clone!):
        _verify_model_state_digests(model, baseline_state_digests, f"Post-arm={arm_name!r}")
        assert_zero_forward_hooks(model, f"run_patch_eval_spec::post_arm={arm_name}")

        arm_summaries[arm_name] = {
            "arm_column": arm_col,
            "weights_kind": w_kind,
            "num_prompts": t_cnt,
            "h0_passed": p_cnt,
            "h0_pass_rate": (p_cnt / t_cnt) if t_cnt > 0 else 0.0,
            "max_restore_abs_diff": arm_restore_diff,
        }

    resolved_out = (
        Path(out_dir_override)
        if out_dir_override is not None
        else (Path(manifest["out_dir"]) if manifest.get("out_dir") else None)
    )
    bundle_dict: dict[str, str] | None = None
    if resolved_out is not None:
        mlp_cat = (
            torch.cat(mlp_chunks, dim=0)
            if mlp_chunks
            else torch.empty((0, len(site_steps), d_model), dtype=torch.bfloat16)
        )
        res_cat = (
            torch.cat(res_chunks, dim=0)
            if res_chunks
            else torch.empty((0, len(site_steps), d_model), dtype=torch.bfloat16)
        )
        b_paths = write_unified_bundle(
            resolved_out,
            anchors=anchors_out,
            mlp_in=mlp_cat,
            resid_post=res_cat,
            site_visits=site_steps,
            expert_fires=ef_out,
            attn_spans=as_out,
            extra_metadata={"ticket": "PatchEvalSpec", "run_id": run_id},
        )
        bundle_dict = b_paths.to_dict()

    return {
        "ok": True,
        "run_id": run_id,
        "seed": base_seed,
        "zero_hooks_verified": True,
        "max_weight_restore_abs_diff": max_restore_err,
        "arms": arm_summaries,
        "bundle_paths": bundle_dict,
    }
