"""Shared RNG seeding, stop-ID resolution, sampling, layer/norm hook registration,
and pure-GQA `DynamicCache` batching helpers for `qwen_worker.siblings`."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
from typing import Any

import torch

from worker_common.banks import (
    LayerHookPoint,
    _clone_past_key_values,
)
from worker_common.checkpoint import _extract_eos_ids
from worker_common.sampling import QwenSamplingVocabulary, sample_next_token

MAX_QWEN_DEFLATED_SIBLINGS: int = 8
MAX_QWEN_STEM_TOKENS: int = 256


def derive_lane_seed(master_seed: int | None, lane_idx: int) -> int:
    """Deterministic 63-bit positive lane seed independent of discovery arm (`deflated`, `sham_deflate`, `stock_unperturbed`)."""
    base = 0x5DEECE66D if master_seed is None else int(master_seed)
    payload = f"portia-qwen-lane-seed-v2:{base}:{int(lane_idx)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF


def _count_recursive_hooks(model: Any) -> int:
    if model is None or not hasattr(model, "modules"):
        return 0
    total = 0
    for mod in model.modules():
        total += len(getattr(mod, "_forward_hooks", {}) or {})
        total += len(getattr(mod, "_forward_pre_hooks", {}) or {})
    return total


def _resolve_stop_ids(engine: Any, raw_stop_ids: Any) -> tuple[int, ...]:
    """Respect explicit requests, including an empty set. Otherwise use loaded checkpoint EOS."""
    if raw_stop_ids is None:
        hello = (getattr(engine, "runtime_provenance", None) or {}).get("measured_hello") or {}
        raw_stop_ids = hello.get("eos_token_ids")
        if raw_stop_ids is None or raw_stop_ids == []:
            model = getattr(engine, "model", None)
            cfg = getattr(model, "config", None)
            raw_stop_ids = _extract_eos_ids(
                cfg, getattr(cfg, "text_config", None), getattr(engine, "tokenizer", None),
                generation=getattr(model, "generation_config", None),
            )
    if not isinstance(raw_stop_ids, (list, tuple)) or any(
        type(tid) is not int or not 0 <= tid <= 0xFFFFFFFF for tid in raw_stop_ids
    ):
        raise ValueError("stop_token_ids must be an array of unsigned 32-bit token IDs")
    return tuple(dict.fromkeys(raw_stop_ids))


def _sample_with_generator(
    logits_1d: torch.Tensor,
    *,
    vocabulary: QwenSamplingVocabulary,
    phase: str | None = None,
    temperature: float | None,
    top_p: float | None,
    min_p: float | None,
    generator: torch.Generator,
) -> int:
    logits_1d = vocabulary.mask_logits(logits_1d, phase)
    temp = 0.0 if temperature is None else float(temperature)
    if temp <= 1e-8:
        peak, index = logits_1d.detach().max(dim=-1)
        tid = int(index.masked_fill(~torch.isfinite(peak), -1).item())
        if tid < 0:
            raise RuntimeError("no finite legal Qwen token")
        return tid
    scaled = logits_1d.detach().to(dtype=torch.float32) / temp
    if min_p is not None and float(min_p) > 0.0:
        mp = float(min_p)
        thresh = scaled.max(dim=-1, keepdim=True).values + math.log(mp)
        scaled = torch.where(scaled < thresh, torch.full_like(scaled, float("-inf")), scaled)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs_sorted = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs_sorted, dim=-1)
        cutoff = cumprobs > float(top_p)
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        k_keep = max(1, int((~cutoff).sum().item()))
        probs_final = torch.softmax(sorted_logits[:k_keep], dim=-1).to(device="cpu")
        if not torch.isfinite(probs_final).all() or float(probs_final.sum().item()) <= 0.0:
            return sample_next_token(logits_1d.detach().to(device="cpu", dtype=torch.float32), temperature=0.0, empty_error="no finite legal Qwen token")
        pick = int(torch.multinomial(probs_final, num_samples=1, generator=generator).item())
        return int(sorted_indices[pick].item())
    probs = torch.softmax(scaled, dim=-1).to(device="cpu")
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return sample_next_token(logits_1d.detach().to(device="cpu", dtype=torch.float32), temperature=0.0, empty_error="no finite legal Qwen token")
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _canonicalize_hook_point(raw_hook: Any) -> str:
    s = str(raw_hook).strip().lower()
    if s in (LayerHookPoint.PRE_MLP_NORMALIZED.value, "pre_mlp"):
        return LayerHookPoint.PRE_MLP_NORMALIZED.value
    if s == LayerHookPoint.RESID_PRE.value:
        return LayerHookPoint.RESID_PRE.value
    if s in (LayerHookPoint.RESID_POST.value, "post_mlp_residual"):
        return LayerHookPoint.RESID_POST.value
    raise ValueError(
        f"Unsupported hook_point {raw_hook!r}; expected 'pre_mlp_normalized', 'resid_pre', or 'resid_post'"
    )


def _parse_intervention_site(
    raw_site: Any,
    *,
    default_stem_tokens: int,
    num_layers: int,
    req_hook_override: Any = None,
) -> tuple[int, int, int, str]:
    """Parse `intervention_site` into `(layer_idx, stem_lo, stem_hi, hook_point)` with half-open `[stem_lo, stem_hi)`."""
    if isinstance(raw_site, dict):
        layer_idx = int(raw_site["layer"])
        stem_lo = int(raw_site.get("stem_lo", raw_site.get("c_lo", 0)))
        stem_hi = int(raw_site.get("stem_hi", raw_site.get("c_hi", default_stem_tokens)))
        if "hook_point" in raw_site and raw_site["hook_point"] is not None:
            raw_hook = raw_site["hook_point"]
        elif "feature_tap" in raw_site and raw_site["feature_tap"] is not None:
            raw_hook = raw_site["feature_tap"]
        else:
            raw_hook = LayerHookPoint.PRE_MLP_NORMALIZED.value
    elif raw_site is None:
        layer_idx = max(0, (num_layers * 2) // 3)
        stem_lo, stem_hi = 0, default_stem_tokens
        raw_hook = LayerHookPoint.PRE_MLP_NORMALIZED.value
    else:
        s = str(raw_site).strip()
        if "@" in s:
            s = s.split("@", 1)[0]
        layer_idx = int(s)
        stem_lo, stem_hi = 0, default_stem_tokens
        raw_hook = LayerHookPoint.PRE_MLP_NORMALIZED.value

    if req_hook_override is not None:
        raw_hook = req_hook_override
    hook_point = _canonicalize_hook_point(raw_hook)

    if not 0 <= layer_idx < num_layers:
        raise ValueError(f"intervention_site.layer ({layer_idx}) out of range 0..{num_layers}")
    if stem_lo < 0 or stem_lo >= stem_hi or (stem_hi - stem_lo) > MAX_QWEN_STEM_TOKENS:
        raise ValueError(
            f"Invalid half-open stem window [{stem_lo}, {stem_hi}); require 0 <= stem_lo < stem_hi and span <= {MAX_QWEN_STEM_TOKENS}"
        )
    return layer_idx, stem_lo, stem_hi, hook_point


def _register_site_hook(
    layer_mod: Any,
    hook_point: str,
    transform_last_token_fn: Any,
) -> Any:
    """Apply the intervention before observation hooks at the same site."""
    if hook_point == LayerHookPoint.PRE_MLP_NORMALIZED.value:
        norm_mod = getattr(layer_mod, "post_attention_layernorm", None)
        if norm_mod is None or not hasattr(norm_mod, "register_forward_hook"):
            raise ValueError("Target layer lacks hookable post_attention_layernorm module")

        def _norm_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            t = out[0] if isinstance(out, tuple) else out
            tc = transform_last_token_fn(t)
            if tc is t:
                return out
            return (tc,) + out[1:] if isinstance(out, tuple) else tc

        return norm_mod.register_forward_hook(_norm_hook, prepend=True)

    if hook_point == LayerHookPoint.RESID_PRE.value:
        def _pre_hook(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if not args:
                return None
            t = args[0]
            tc = transform_last_token_fn(t)
            if tc is t:
                return None
            return (tc,) + args[1:]

        return layer_mod.register_forward_pre_hook(_pre_hook)

    def _post_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        t = out[0] if isinstance(out, tuple) else out
        tc = transform_last_token_fn(t)
        if tc is t:
            return out
        return (tc,) + out[1:] if isinstance(out, tuple) else tc

    return layer_mod.register_forward_hook(_post_hook, prepend=True)


def _register_multi_layer_capture_hooks(
    layers: Any,
    capture_layers: Sequence[int],
    capture_residual: bool,
    sink: dict[int, dict[str, torch.Tensor]],
    *,
    capture_block_output: bool = False,
) -> list[Any]:
    """Attach read-only `post_attention_layernorm` hooks storing `[B, D]` fp32 CPU snapshots per layer."""
    handles: list[Any] = []
    if not capture_layers:
        return handles

    def _make_cap(lid: int) -> Any:
        def _cap(_mod: Any, inp: Any, *rest: Any) -> None:
            if len(rest) == 2:
                kwargs, out = rest
            else:
                kwargs, out = {}, rest[0]
            x_out = out[0] if isinstance(out, tuple) else out
            rec: dict[str, torch.Tensor] = {
                "pre_mlp": x_out[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            }
            if capture_residual:
                x_in = (
                    inp[0]
                    if (isinstance(inp, tuple) and inp)
                    else (kwargs.get("hidden_states", kwargs.get("x")) if isinstance(kwargs, dict) else None)
                )
                if x_in is not None:
                    rec["residual"] = x_in[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            sink[lid] = rec

        return _cap

    def _block_output(lid: int) -> Any:
        def _cap(_mod: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            sink[lid]["post_mlp_residual"] = hidden[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
        return _cap

    try:
        for lid in capture_layers:
            if not 0 <= int(lid) < len(layers):
                raise ValueError(f"capture_layers index {lid} out of range 0..{len(layers)}")
            norm_mod = getattr(layers[lid], "post_attention_layernorm", None)
            if norm_mod is None or not hasattr(norm_mod, "register_forward_hook"):
                raise ValueError(
                    f"Layer {lid} lacks hookable post_attention_layernorm module for capture_layers"
                )
            fn = _make_cap(lid)
            try:
                handles.append(norm_mod.register_forward_hook(fn, with_kwargs=True))
            except TypeError:
                handles.append(norm_mod.register_forward_hook(fn))
            if capture_block_output:
                handles.append(layers[lid].register_forward_hook(_block_output(lid)))
    except BaseException:
        for h in handles:
            h.remove()
        raise
    return handles


def _extract_batch_row_layer_map(
    sink: dict[int, dict[str, torch.Tensor]],
    row_idx: int,
) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for lid in sorted(sink.keys()):
        rec = sink[lid]
        entry: dict[str, list[float]] = {
            "pre_mlp": [float(v) for v in rec["pre_mlp"][row_idx].tolist()]
        }
        for name in ("residual", "post_mlp_residual"):
            if name in rec:
                entry[name] = [float(v) for v in rec[name][row_idx].tolist()]
        out[str(lid)] = entry
    return out


def _can_stack_pure_gqa_dynamic_caches(caches: Sequence[Any]) -> bool:
    """Return `True` iff all caches are standard pure-GQA `DynamicCache` instances with equal sequence lengths."""
    if len(caches) < 2:
        return False
    first = caches[0]
    if first is None or not hasattr(first, "layers"):
        return False
    ref_shapes: list[tuple[int, ...]] = []
    for lyr in first.layers:
        if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
            return False
        k_t = getattr(lyr, "keys", None)
        v_t = getattr(lyr, "values", None)
        if not isinstance(k_t, torch.Tensor) or not isinstance(v_t, torch.Tensor) or int(k_t.shape[0]) != 1:
            return False
        ref_shapes.append(tuple(k_t.shape))
    if not ref_shapes:
        return False
    for other in caches[1:]:
        if other is None or not hasattr(other, "layers") or len(other.layers) != len(ref_shapes):
            return False
        for l_idx, lyr in enumerate(other.layers):
            if hasattr(lyr, "conv_states") or hasattr(lyr, "recurrent_states"):
                return False
            k_t = getattr(lyr, "keys", None)
            v_t = getattr(lyr, "values", None)
            if not isinstance(k_t, torch.Tensor) or not isinstance(v_t, torch.Tensor):
                return False
            if tuple(k_t.shape) != ref_shapes[l_idx]:
                return False
    return True


def _stack_pure_gqa_dynamic_caches(caches: Sequence[Any]) -> Any:
    """Stack `B` single-row `[1, H_kv, S, D_h]` `DynamicCache` instances into `[B, H_kv, S, D_h]`."""
    merged = _clone_past_key_values(caches[0])
    for l_idx in range(len(merged.layers)):
        merged.layers[l_idx].keys = torch.cat([c.layers[l_idx].keys for c in caches], dim=0).contiguous()
        merged.layers[l_idx].values = torch.cat([c.layers[l_idx].values for c in caches], dim=0).contiguous()
    return merged


def _slice_pure_gqa_dynamic_cache_rows(batched_cache: Any, keep_rows: Sequence[int]) -> Any:
    idx = torch.tensor(list(keep_rows), dtype=torch.long, device=batched_cache.layers[0].keys.device)
    for l_idx in range(len(batched_cache.layers)):
        batched_cache.layers[l_idx].keys = batched_cache.layers[l_idx].keys.index_select(0, idx).contiguous()
        batched_cache.layers[l_idx].values = batched_cache.layers[l_idx].values.index_select(0, idx).contiguous()
    return batched_cache
