from __future__ import annotations

from .. import patch_eval as _pkg
from . import Any, Path, _SavedExpertSlice, _SavedFullTensor, _SavedLazyExpertOverlay, torch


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
        self.safetensors_path = _pkg.Path(safetensors_path)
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
            self._saved_lazy[key] = _pkg._SavedLazyExpertOverlay(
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
            src_f32 = _pkg._F8_E4M3FN_LUT[src.view(torch.uint8).long()].to(device=base_2d.device)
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
            src_f32 = _pkg.deinterleave_w13_to_gate_up(src_f32)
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
            self._saved_full[ptr] = _pkg._SavedFullTensor(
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
            self._saved_slices[key] = _pkg._SavedExpertSlice(
                target_3d=target_3d,
                expert_idx=int(expert_idx),
                orig_2d=target_3d[expert_idx].detach().clone(),
                name=name,
            )

    def _resolve_experts_module(self, layer_idx: int) -> torch.nn.Module:
        tm, _ = _pkg.unwrap_inkling_text_model(self.model)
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
            src_f32 = _pkg._F8_E4M3FN_LUT[src.view(torch.uint8).long()].to(device=dst.device)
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
            base_f32 = _pkg.dequantize_mxfp8_1x32_torch(dst_blocks, dst_scales) if self.is_delta else None
            target_f32 = (base_f32 + src_f32.float().cpu()) if base_f32 is not None else src_f32.float().cpu()
            q_blk, q_sc = _pkg.quantize_mxfp8_1x32_torch(target_f32, return_float8_dtype=is_f8)
            dst_blocks.copy_(q_blk.to(device=dst_blocks.device))
            dst_scales.copy_(q_sc.to(device=dst_scales.device, dtype=dst_scales.dtype))
        else:
            self._save_slice_once(dst_blocks, expert_idx, f"{label}[{expert_idx}].blocks")
            self._save_slice_once(dst_scales, expert_idx, f"{label}[{expert_idx}].scales")
            base_f32 = (
                _pkg.dequantize_mxfp8_1x32_torch(dst_blocks[expert_idx], dst_scales[expert_idx])
                if self.is_delta
                else None
            )
            target_f32 = (base_f32 + src_f32.float().cpu()) if base_f32 is not None else src_f32.float().cpu()
            q_blk, q_sc = _pkg.quantize_mxfp8_1x32_torch(target_f32, return_float8_dtype=is_f8)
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
        _pkg.assert_zero_forward_hooks(self.model, "InMemorySafetensorsOverlayGuard::__enter__")
        if not self.safetensors_path.is_file():
            raise FileNotFoundError(f"Missing overlay safetensors shard: {self.safetensors_path}")

        state_tensors: dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            state_tensors[name] = param
        for name, buf in self.model.named_buffers():
            state_tensors[name] = buf

        with torch.no_grad(), _pkg.safe_open(str(self.safetensors_path), framework="pt", device="cpu") as sf:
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
                    for cand_logical, swap_w13 in _pkg._candidate_model_keys(base_logical_key):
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
                                    deq = _pkg.dequantize_mxfp8_1x32_torch(ov_blocks, ov_scales)
                                    if swap_w13:
                                        deq = (
                                            _pkg.deinterleave_w13_to_gate_up(deq)
                                            if "w13_weight" in base_logical_key
                                            else _pkg.interleave_gate_up_to_w13(deq)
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
                    ov_tensor = _pkg.dequantize_mxfp8_1x32_torch(ov_blocks, ov_scales)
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
                for cand, swap_w13 in _pkg._candidate_model_keys(logical_key):
                    if cand in state_tensors:
                        dst = state_tensors[cand]
                        src = ov_tensor
                        if swap_w13:
                            src = (
                                _pkg.deinterleave_w13_to_gate_up(src)
                                if "w13_weight" in logical_key
                                else _pkg.interleave_gate_up_to_w13(src)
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
                                    _pkg.deinterleave_w13_to_gate_up(src)
                                    if "w13_weight" in logical_key
                                    else _pkg.interleave_gate_up_to_w13(src)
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
                m_full_exp = _pkg._FULL_EXPERT_LAYER_KEY_RE.match(logical_key)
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
                m_exp = _pkg._PER_EXPERT_KEY_RE.match(logical_key)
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
                                src = _pkg.deinterleave_w13_to_gate_up(src)
                            elif proj_kind == "gate_up_proj" and is_w13_mod:
                                src = _pkg.interleave_gate_up_to_w13(src)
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
                                    src = _pkg.deinterleave_w13_to_gate_up(src)
                                elif proj_kind == "gate_up_proj" and is_w13_mod:
                                    src = _pkg.interleave_gate_up_to_w13(src)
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

        _pkg.assert_zero_forward_hooks(self.model, "InMemorySafetensorsOverlayGuard::__enter__::post")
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
                if not torch.equal(_pkg._bytes_view(restored_2d), _pkg._bytes_view(saved_lazy.orig_effective_2d)):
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
                        (_pkg._bytes_view(dst_slice).to(torch.int16) - _pkg._bytes_view(saved.orig_2d).to(torch.int16))
                        .abs()
                        .max()
                        .item()
                    )
                max_diff = max(max_diff, diff)
                if not torch.equal(_pkg._bytes_view(dst_slice), _pkg._bytes_view(saved.orig_2d)):
                    raise RuntimeError(
                        f"Bit-exact restore failed on expert slice {saved.name}: raw byte mismatch"
                    )

            for saved in reversed(list(self._saved_full.values())):
                saved.target.copy_(saved.orig)
                if saved.target.is_floating_point() and saved.target.dtype != torch.float8_e4m3fn:
                    diff = float((saved.target.float() - saved.orig.float()).abs().max().item())
                else:
                    diff = float(
                        (_pkg._bytes_view(saved.target).to(torch.int16) - _pkg._bytes_view(saved.orig).to(torch.int16))
                        .abs()
                        .max()
                        .item()
                    )
                max_diff = max(max_diff, diff)
                if not torch.equal(_pkg._bytes_view(saved.target), _pkg._bytes_view(saved.orig)):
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
        _pkg.assert_zero_forward_hooks(self.model, "InMemorySafetensorsOverlayGuard::__exit__")
        return False
