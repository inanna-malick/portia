"""Qwen (`Qwen3` pure-GQA & `Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA`) whitened `CGS2` sibling
discovery (`Deflated@K`, `Random@K`, `ShamDeflate@K`), raw unframed generation (`generate_raw_tokens`),
teacher-forced `bf16` layer/SwiGLU inspection (`inspect_bf16_forward`), and causal donor swap dispatch."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.banks import (
    DiscoveryArm,
    LayerHookPoint,
    _clone_past_key_values,
    _normalize_kv_slot_id,
    classify_qwen_stop_token,
    normalize_bank_key,
    resolve_fallback_bank_key,
)
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.deflation import (
    LaneTrajectoryCapture,
    build_retained_keep_mask,
    cgs2_append_column,
    compute_pairwise_divergence_record,
    load_deflation_safetensors_cached,
    orthonormalize_rows_cgs2,
    project_whitened_deflation,
    run_bidirectional_donor_swap_verification,
    sample_sham_orthonormal_basis,
    save_deflation_safetensors_with_metadata,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)
from worker_common.sampling import sample_next_token
from worker_common.tensor_vm import TorchTensorVm

MAX_QWEN_DEFLATED_SIBLINGS: int = 8
MAX_QWEN_STEM_TOKENS: int = 256
DEFAULT_QWEN3_STOP_IDS: tuple[int, ...] = (151645, 151643, 151644)
DEFAULT_QWEN35_STOP_IDS: tuple[int, ...] = (248046, 248044, 248045)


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


def _is_qwen35_full_vocab_model(engine: Any) -> bool:
    cfg = getattr(getattr(engine, "model", None), "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    mt_low = str(
        getattr(text_cfg, "model_type", None) or getattr(cfg, "model_type", None) or ""
    ).strip().lower()
    vocab_sz = int(getattr(text_cfg, "vocab_size", 0) or 0)
    return mt_low in ("qwen3_5", "qwen3_5_text") and vocab_sz >= 248047


def _resolve_stop_ids(
    engine: Any,
    raw_stop_ids: Any,
    *,
    translate_default_qwen3_on_qwen35: bool = False,
) -> tuple[int, ...]:
    if raw_stop_ids is not None:
        deduped = tuple(dict.fromkeys(int(x) for x in raw_stop_ids))
        if not deduped:
            return ()
        if (
            translate_default_qwen3_on_qwen35
            and deduped == (151645, 151643)
            and _is_qwen35_full_vocab_model(engine)
        ):
            return (248046, 248044)
        return deduped
    cfg = getattr(getattr(engine, "model", None), "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    vocab_sz = int(getattr(text_cfg, "vocab_size", 0) or 0)
    if 151646 <= vocab_sz < 200000:
        return DEFAULT_QWEN3_STOP_IDS
    if _is_qwen35_full_vocab_model(engine):
        return DEFAULT_QWEN35_STOP_IDS
    eos = getattr(text_cfg, "eos_token_id", None)
    if eos is None:
        eos = getattr(getattr(engine, "tokenizer", None), "eos_token_id", None)
    if isinstance(eos, int) and not isinstance(eos, bool):
        return (eos,)
    if isinstance(eos, (list, tuple)):
        return tuple(int(x) for x in eos if isinstance(x, int) and not isinstance(x, bool))
    return DEFAULT_QWEN3_STOP_IDS


def _sample_with_generator(
    logits_1d: torch.Tensor,
    *,
    temperature: float | None,
    top_p: float | None,
    min_p: float | None,
    generator: torch.Generator,
) -> int:
    temp = 0.0 if temperature is None else float(temperature)
    if temp <= 1e-8:
        return int(torch.argmax(logits_1d.detach()).item())
    vec = logits_1d.detach().to(device="cpu", dtype=torch.float32)
    scaled = vec / temp
    if min_p is not None and float(min_p) > 0.0:
        mp = float(min_p)
        thresh = float(scaled.max().item()) + math.log(mp)
        scaled = torch.where(scaled < thresh, torch.full_like(scaled, float("-inf")), scaled)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs_sorted = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs_sorted, dim=-1)
        cutoff = cumprobs > float(top_p)
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_logits = torch.where(cutoff, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
        probs_final = torch.softmax(sorted_logits, dim=-1)
        pick = int(torch.multinomial(probs_final, num_samples=1, generator=generator).item())
        return int(sorted_indices[pick].item())
    probs = torch.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return sample_next_token(vec, temperature=0.0)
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
    """Attach a forward or pre-forward hook on `layer_mod` according to `hook_point`."""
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

        return norm_mod.register_forward_hook(_norm_hook)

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

    return layer_mod.register_forward_hook(_post_hook)


def _register_multi_layer_capture_hooks(
    layers: Any,
    capture_layers: Sequence[int],
    capture_residual: bool,
    sink: dict[int, dict[str, torch.Tensor]],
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
        if "residual" in rec:
            entry["residual"] = [float(v) for v in rec["residual"][row_idx].tolist()]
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


def generate_deflated_siblings_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Execute Qwen (`Qwen3` / `Qwen3.5`) `GenerateDeflatedSiblings` across `Deflated@K`, `Random@K`,
    and `ShamDeflate@K`, sharing `prompt_token_ids[:-1]` and evaluating `prompt_token_ids[-1]` per lane."""
    layers = unwrap_text_backbone(engine.model).layers
    num_layers = len(layers)
    d_model = int(engine.d_model)
    dev = engine.device

    k_siblings = int(req.get("k_siblings", req.get("num_siblings", 4)))
    if not 1 <= k_siblings <= MAX_QWEN_DEFLATED_SIBLINGS:
        raise ValueError(f"k_siblings ({k_siblings}) must lie in 1..={MAX_QWEN_DEFLATED_SIBLINGS}")
    include_unperturbed_ref = bool(req.get("include_unperturbed_reference", False))
    default_stem = int(req.get("stem_tokens", 32))
    if not 1 <= default_stem <= MAX_QWEN_STEM_TOKENS:
        raise ValueError(f"stem_tokens ({default_stem}) must lie in 1..={MAX_QWEN_STEM_TOKENS}")

    raw_arm = req.get("arm")
    if isinstance(raw_arm, str) and raw_arm.strip().lower() == "stock_unperturbed":
        arm, gamma = DiscoveryArm.RANDOM.value, 0.0
    else:
        arm, gamma = validate_discovery_arm_and_gamma(raw_arm, req.get("gamma"))

    q_turn = req.get("qwen_turn")
    if not isinstance(q_turn, dict):
        raise ValueError("Qwen generate_deflated_siblings requires a 'qwen_turn' object")

    raw_kv_slot = q_turn.get("kv_slot", req.get("kv_slot"))
    if raw_kv_slot is not None and str(raw_kv_slot).strip():
        norm_slot = _normalize_kv_slot_id(raw_kv_slot)
        slots = getattr(engine, "_kv_slots", None) or {}
        if norm_slot in slots and hasattr(engine, "_assert_slot_not_poisoned"):
            engine._assert_slot_not_poisoned(slots[norm_slot], norm_slot)

    raw_prompt_ids = q_turn.get("prompt_token_ids")
    if raw_prompt_ids is None and "prompt_text" in q_turn:
        raw_prompt_ids = engine.tokenizer.encode(str(q_turn["prompt_text"]), add_special_tokens=False)
    if not isinstance(raw_prompt_ids, list) or len(raw_prompt_ids) < 1:
        raise ValueError("qwen_turn.prompt_token_ids must be a non-empty list of token IDs")
    prompt_ids = [int(t) for t in raw_prompt_ids]

    max_new_tokens = int(q_turn.get("max_new_tokens", req.get("max_tokens", 192)))
    if max_new_tokens < 1:
        raise ValueError(f"qwen_turn.max_new_tokens ({max_new_tokens}) must be >= 1")
    temperature = float(q_turn.get("temperature", req.get("temperature", 0.0)))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"qwen_turn.temperature ({temperature}) must be finite and >= 0.0")
    raw_top_p = q_turn.get("top_p", req.get("top_p", 1.0))
    top_p = 1.0 if raw_top_p is None else float(raw_top_p)
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"qwen_turn.top_p ({top_p}) must be finite and in (0.0, 1.0]")
    raw_min_p = q_turn.get("min_p", req.get("min_p", 0.0))
    min_p = 0.0 if raw_min_p is None else float(raw_min_p)
    if not math.isfinite(min_p) or not (0.0 <= min_p <= 1.0):
        raise ValueError(f"qwen_turn.min_p ({min_p}) must be finite and in [0.0, 1.0]")

    if req.get("seed_base") is not None:
        seed_base = int(req["seed_base"])
    elif q_turn.get("seed") is not None:
        seed_base = int(q_turn["seed"])
    elif q_turn.get("seed_base") is not None:
        seed_base = int(q_turn["seed_base"])
    elif req.get("seed") is not None:
        seed_base = int(req["seed"])
    else:
        seed_base = 20261126

    stop_ids = _resolve_stop_ids(
        engine,
        q_turn.get("stop_token_ids"),
        translate_default_qwen3_on_qwen35=True,
    )
    stop_set = frozenset(stop_ids)
    turn_bank = q_turn.get("bank", "Base")
    prefill_bank = q_turn.get("prefill_bank", turn_bank)
    decode_bank = q_turn.get("decode_bank", turn_bank)

    capture_layers = sorted(dict.fromkeys(int(l) for l in (q_turn.get("capture_layers") or [])))
    for lid in capture_layers:
        if not 0 <= lid < num_layers:
            raise ValueError(f"qwen_turn.capture_layers index ({lid}) out of range 0..{num_layers}")
    capture_residual = bool(q_turn.get("capture_residual", False))
    capture_post_eos = bool(
        q_turn.get(
            "record_post_eos_final_forward",
            q_turn.get("capture_post_eos_forward", q_turn.get("capture_post_eos", False)),
        )
    )
    execution_mode = str(q_turn.get("execution_mode", req.get("execution_mode", "batched"))).strip().lower()
    if execution_mode not in ("batched", "serial"):
        raise ValueError(f"Unsupported execution_mode {execution_mode!r}; expected 'batched' or 'serial'")

    req_hook_override = req.get("hook_point") if "hook_point" in req else req.get("feature_tap")
    site_raw = req.get("intervention_site", q_turn.get("intervention_site"))
    site_layer, stem_lo, stem_hi, hook_point = _parse_intervention_site(
        site_raw,
        default_stem_tokens=default_stem,
        num_layers=num_layers,
        req_hook_override=req_hook_override,
    )

    # Resolve optional whitener / prior basis reference by path or CAS blob SHA (never inline float arrays):
    w_ref = req.get("whitener_ref") or req.get("whitener_spec")
    mu_bg = torch.zeros((d_model,), dtype=torch.float64, device=dev)
    sigma_inv_sqrt: torch.Tensor | None = None
    sigma_sqrt: torch.Tensor | None = None
    sigma_inv_is_identity = True
    keep_mask = build_retained_keep_mask(d_model, device=dev)
    q_prior = torch.empty((d_model, 0), dtype=torch.float64, device=dev)

    if isinstance(w_ref, dict):
        st_path = w_ref.get("safetensors_path")
        blob_sha = w_ref.get("blob_sha256")
        if (st_path is None or not str(st_path).strip()) and blob_sha is not None and str(blob_sha).strip():
            blob_store = getattr(engine, "blob_store", None)
            if blob_store is None:
                raise ValueError("whitener_ref.blob_sha256 requires an active BlobStore when safetensors_path is omitted")
            st_path = blob_store.require_path(str(blob_sha).strip())
        exp_sha = w_ref.get("sha256") or w_ref.get("artifact_sha256") or blob_sha
        spec_sha16 = w_ref.get("spec_sha16")
        if st_path is not None and str(st_path).strip():
            cached = load_deflation_safetensors_cached(
                st_path,
                spec_sha16=spec_sha16,
                expected_sha256=exp_sha,
                d_model=d_model,
            )
            if cached.mu_bg is not None:
                mu_bg = cached.mu_bg.to(device=dev, dtype=torch.float64)
            if cached.sigma_inv_sqrt is not None:
                sigma_inv_sqrt = cached.sigma_inv_sqrt.to(device=dev, dtype=torch.float64)
            if cached.sigma_sqrt is not None:
                sigma_sqrt = cached.sigma_sqrt.to(device=dev, dtype=torch.float64)
            sigma_inv_is_identity = cached.sigma_inv_is_identity
            if cached.retained_mask is not None:
                keep_mask = cached.retained_mask.to(device=dev, dtype=torch.float64)
            if int(cached.basis.shape[0]) > 0:
                valid_prior_rows = [
                    cached.basis[i]
                    for i in range(int(cached.basis.shape[0]))
                    if (not cached.rank_valid_mask or cached.rank_valid_mask[i])
                ]
                if valid_prior_rows:
                    q_prior, _ = orthonormalize_rows_cgs2(
                        torch.stack(valid_prior_rows, dim=0).to(device=dev, dtype=torch.float64),
                        keep_mask=keep_mask,
                    )
        raw_outliers = w_ref.get("outlier_coords")
        raw_retained = w_ref.get("retained_coords")
        if raw_outliers is not None or raw_retained is not None:
            keep_mask = build_retained_keep_mask(
                d_model, outlier_coords=raw_outliers, retained_coords=raw_retained, device=dev
            )

    spike_clip = req.get("trim_rms_clip", None)
    rank_tol = float(req.get("rank_tol", 1e-8))

    raw_explicit_mask = (
        req.get("rank_valid_mask")
        if req.get("rank_valid_mask") is not None
        else q_turn.get("rank_valid_mask")
    )
    explicit_rank_mask: list[bool] | None = None
    if raw_explicit_mask is not None:
        if not isinstance(raw_explicit_mask, (list, tuple)) or len(raw_explicit_mask) != k_siblings:
            raise ValueError(
                f"rank_valid_mask length ({len(raw_explicit_mask) if isinstance(raw_explicit_mask, (list, tuple)) else 'invalid'}) != k_siblings ({k_siblings})"
            )
        explicit_rank_mask = [bool(x) for x in raw_explicit_mask]

    total_lanes = (1 if include_unperturbed_ref else 0) + k_siblings
    lane_is_ref: list[bool] = [include_unperturbed_ref and (idx == 0) for idx in range(total_lanes)]

    saved_rope = engine._read_model_rope_deltas()
    try:
        engine._write_model_rope_deltas(None)
        shared_prefix_ids = prompt_ids[:-1]
        last_prompt_tid = prompt_ids[-1]
        shared_prefix_pkv = None
        shared_prefix_rope = None
        if shared_prefix_ids:
            engine._mount_bank(prefill_bank)
            with torch.no_grad():
                pre_out = engine.model(
                    input_ids=torch.tensor([shared_prefix_ids], dtype=torch.long, device=dev),
                    past_key_values=None,
                    use_cache=True,
                    logits_to_keep=1,
                )
            shared_prefix_pkv = pre_out.past_key_values
            shared_prefix_rope = engine._read_model_rope_deltas()

        engine._mount_bank(decode_bank)

        q_running = q_prior.clone()
        q_sham_running = (
            sample_sham_orthonormal_basis(
                d_model,
                int(q_prior.shape[1]),
                seed_base=seed_base,
                lane_idx=-1,
                keep_mask=keep_mask,
                device=dev,
            )
            if arm == DiscoveryArm.SHAM_DEFLATE.value and int(q_prior.shape[1]) > 0
            else torch.empty((d_model, 0), dtype=torch.float64, device=dev)
        )
        sham_cand_pool = (
            sample_sham_orthonormal_basis(
                d_model,
                k_siblings,
                seed_base=seed_base,
                lane_idx=0,
                keep_mask=keep_mask,
                device=dev,
            )
            if arm == DiscoveryArm.SHAM_DEFLATE.value
            else torch.empty((d_model, 0), dtype=torch.float64, device=dev)
        )
        q_sibling_cols: list[torch.Tensor] = []
        rank_valid_mask: list[bool] = []
        stem_token_counts: list[int] = [0 for _ in range(total_lanes)]

        lane_pkvs: list[Any] = [None for _ in range(total_lanes)]
        lane_ropes: list[Any] = [None for _ in range(total_lanes)]
        lane_cur_logits: list[torch.Tensor | None] = [None for _ in range(total_lanes)]
        lane_emitted: list[list[int]] = [[] for _ in range(total_lanes)]
        lane_raw_stop: list[int | None] = [None for _ in range(total_lanes)]
        lane_done: list[bool] = [False for _ in range(total_lanes)]
        lane_prompt_end_state: list[torch.Tensor | None] = [None for _ in range(total_lanes)]
        lane_consumed_states: list[list[torch.Tensor]] = [[] for _ in range(total_lanes)]
        lane_post_eos_state: list[torch.Tensor | None] = [None for _ in range(total_lanes)]

        lane_prompt_end_layers: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(total_lanes)]
        lane_consumed_layers: list[list[dict[str, dict[str, list[float]]]]] = [[] for _ in range(total_lanes)]
        lane_post_eos_layers: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(total_lanes)]

        generators: list[torch.Generator] = []
        for idx in range(total_lanes):
            if lane_is_ref[idx]:
                s_val = derive_lane_seed(seed_base, -1)
            else:
                sib_k = idx - (1 if include_unperturbed_ref else 0)
                s_val = derive_lane_seed(seed_base, sib_k)
            g = torch.Generator(device="cpu")
            g.manual_seed(s_val)
            generators.append(g)

        layer_mod = layers[site_layer]

        # ── Stage A: Per-Lane Last-Prompt-Token Forward + Half-Open Stem Harvesting `[stem_lo, stem_hi)` ──
        eff_stage_a_steps = min(stem_hi, max_new_tokens)
        for idx in range(total_lanes):
            is_ref = lane_is_ref[idx]
            sib_k = idx - (1 if include_unperturbed_ref else 0)
            pkv_k = _clone_past_key_values(shared_prefix_pkv)
            rope_k = _clone_past_key_values(shared_prefix_rope)
            engine._write_model_rope_deltas(rope_k)

            if is_ref:
                basis_k = torch.empty((d_model, 0), dtype=torch.float64, device=dev)
                eff_gamma = 0.0
            elif arm == DiscoveryArm.DEFLATED.value:
                basis_k = q_running
                eff_gamma = gamma
            elif arm == DiscoveryArm.SHAM_DEFLATE.value:
                basis_k = q_sham_running
                eff_gamma = gamma
            else:
                basis_k = torch.empty((d_model, 0), dtype=torch.float64, device=dev)
                eff_gamma = gamma

            stem_z_accum = torch.zeros((d_model,), dtype=torch.float64, device=dev)
            stem_z_steps = 0
            last_captured_vec: list[torch.Tensor] = []
            step_box = [0]

            def _make_stage_a_transform(s_box: list[int], q_b: torch.Tensor, g_val: float) -> Any:
                def _transform(t: torch.Tensor) -> torch.Tensor:
                    cur_step = s_box[0]
                    in_window = stem_lo <= cur_step < stem_hi
                    if in_window and int(q_b.shape[1]) > 0 and g_val > 0.0:
                        tc = t.clone()
                        tc[:, -1, :] = project_whitened_deflation(
                            tc[:, -1, :],
                            mu_bg,
                            q_b,
                            gamma=g_val,
                            sigma_inv_sqrt=sigma_inv_sqrt,
                            sigma_sqrt=sigma_sqrt,
                            sigma_inv_is_identity=sigma_inv_is_identity,
                            keep_mask=keep_mask,
                        )
                    else:
                        tc = t
                    row_post = tc[0, -1, :].detach()
                    last_captured_vec.clear()
                    last_captured_vec.append(row_post.float().cpu())
                    if in_window:
                        _, z_unit, z_ok = whiten_retained_vector(
                            row_post,
                            mu_bg,
                            sigma_inv_sqrt,
                            sigma_inv_is_identity=sigma_inv_is_identity,
                            keep_mask=keep_mask,
                            carrier_spike_rms_clip=spike_clip,
                        )
                        if bool(z_ok.item()):
                            nonlocal stem_z_accum, stem_z_steps
                            stem_z_accum = stem_z_accum + z_unit
                            stem_z_steps += 1
                    return tc

                return _transform

            cap_sink_a: dict[int, dict[str, torch.Tensor]] = {}
            cap_handles_a = _register_multi_layer_capture_hooks(
                layers, capture_layers, capture_residual, cap_sink_a
            )
            try:
                h_handle = _register_site_hook(
                    layer_mod, hook_point, _make_stage_a_transform(step_box, basis_k, eff_gamma)
                )
            except BaseException:
                for ch in cap_handles_a:
                    ch.remove()
                raise
            try:
                with torch.no_grad():
                    out0 = engine.model(
                        input_ids=torch.tensor([[last_prompt_tid]], dtype=torch.long, device=dev),
                        past_key_values=pkv_k,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    pkv_k = out0.past_key_values
                    logits_k = out0.logits[0, -1].detach().float().clone()
                    lane_prompt_end_state[idx] = last_captured_vec[-1]
                    if capture_layers:
                        lane_prompt_end_layers[idx] = _extract_batch_row_layer_map(cap_sink_a, 0)

                    for s_i in range(eff_stage_a_steps):
                        nxt_tid = _sample_with_generator(
                            logits_k,
                            temperature=temperature,
                            top_p=top_p,
                            min_p=min_p,
                            generator=generators[idx],
                        )
                        lane_emitted[idx].append(nxt_tid)
                        if nxt_tid in stop_set:
                            lane_raw_stop[idx] = nxt_tid
                            lane_done[idx] = True
                            break
                        if stem_lo <= s_i < stem_hi:
                            stem_token_counts[idx] += 1
                        step_box[0] = s_i + 1
                        if s_i + 1 < max_new_tokens:
                            cap_sink_a.clear()
                            out_s = engine.model(
                                input_ids=torch.tensor([[nxt_tid]], dtype=torch.long, device=dev),
                                past_key_values=pkv_k,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            pkv_k = out_s.past_key_values
                            logits_k = out_s.logits[0, -1].detach().float().clone()
                            lane_consumed_states[idx].append(last_captured_vec[-1])
                            if capture_layers:
                                lane_consumed_layers[idx].append(_extract_batch_row_layer_map(cap_sink_a, 0))
            finally:
                for ch in cap_handles_a:
                    ch.remove()
                h_handle.remove()

            lane_pkvs[idx] = pkv_k
            lane_ropes[idx] = engine._read_model_rope_deltas()
            lane_cur_logits[idx] = logits_k

            if not is_ref:
                if arm == DiscoveryArm.SHAM_DEFLATE.value:
                    if explicit_rank_mask is not None:
                        want_rank = bool(explicit_rank_mask[sib_k])
                    else:
                        if stem_z_steps > 0:
                            cand_norm = float(torch.linalg.vector_norm(stem_z_accum).item())
                            cand_unit = stem_z_accum / max(cand_norm, 1e-12)
                        else:
                            cand_unit = torch.zeros((d_model,), dtype=torch.float64, device=dev)
                        q_probe, want_rank = cgs2_append_column(
                            q_running,
                            cand_unit,
                            keep_mask=keep_mask,
                            rank_tol=rank_tol,
                            check_residual_on_host=True,
                        )
                        if want_rank:
                            q_running = q_probe
                    if want_rank and sib_k < int(sham_cand_pool.shape[1]):
                        q_sham_next, sham_ok = cgs2_append_column(
                            q_sham_running,
                            sham_cand_pool[:, sib_k],
                            keep_mask=keep_mask,
                            rank_tol=rank_tol,
                            check_residual_on_host=True,
                        )
                        is_valid = sham_ok
                        if sham_ok:
                            q_sham_running = q_sham_next
                            q_sibling_cols.append(q_sham_running[:, -1])
                        else:
                            q_sibling_cols.append(torch.zeros((d_model,), dtype=torch.float64, device=dev))
                    else:
                        is_valid = False
                        q_sibling_cols.append(torch.zeros((d_model,), dtype=torch.float64, device=dev))
                    rank_valid_mask.append(is_valid)
                else:
                    if stem_z_steps > 0:
                        cand_norm = float(torch.linalg.vector_norm(stem_z_accum).item())
                        cand_unit = stem_z_accum / max(cand_norm, 1e-12)
                    else:
                        cand_unit = torch.zeros((d_model,), dtype=torch.float64, device=dev)
                    if explicit_rank_mask is not None and not bool(explicit_rank_mask[sib_k]):
                        is_valid = False
                        q_next = q_running
                    else:
                        q_next, is_valid = cgs2_append_column(
                            q_running,
                            cand_unit,
                            keep_mask=keep_mask,
                            rank_tol=rank_tol,
                            check_residual_on_host=True,
                        )
                    rank_valid_mask.append(is_valid)
                    if is_valid:
                        q_running = q_next
                        q_sibling_cols.append(q_running[:, -1])
                    else:
                        q_sibling_cols.append(torch.zeros((d_model,), dtype=torch.float64, device=dev))

        # ── Stage B: Remaining Continuation `[eff_stage_a_steps .. max_new_tokens)` (Intervention OFF) ──
        surviving = [
            idx for idx in range(total_lanes) if not lane_done[idx] and len(lane_emitted[idx]) < max_new_tokens
        ]
        if surviving:
            use_batched_gqa = (
                execution_mode == "batched"
                and len(surviving) > 1
                and _can_stack_pure_gqa_dynamic_caches([lane_pkvs[idx] for idx in surviving])
            )
            if use_batched_gqa:
                active_lanes = list(surviving)
                batched_pkv = _stack_pure_gqa_dynamic_caches([lane_pkvs[idx] for idx in active_lanes])
                engine._write_model_rope_deltas(None)
                cap_batch_box: list[torch.Tensor] = []
                cap_sink_b: dict[int, dict[str, torch.Tensor]] = {}

                def _batch_read_only(t: torch.Tensor) -> torch.Tensor:
                    cap_batch_box.clear()
                    cap_batch_box.append(t[:, -1, :].detach().float().cpu())
                    return t

                cap_handles_b = _register_multi_layer_capture_hooks(
                    layers, capture_layers, capture_residual, cap_sink_b
                )
                try:
                    bh = _register_site_hook(layer_mod, hook_point, _batch_read_only)
                except BaseException:
                    for ch in cap_handles_b:
                        ch.remove()
                    raise
                try:
                    with torch.no_grad():
                        for step_b in range(eff_stage_a_steps, max_new_tokens):
                            still_running_local: list[int] = []
                            next_running_lanes: list[int] = []
                            fwd_tokens: list[int] = []
                            for loc_i, idx in enumerate(active_lanes):
                                assert lane_cur_logits[idx] is not None
                                nxt_tid = _sample_with_generator(
                                    lane_cur_logits[idx],  # type: ignore[arg-type]
                                    temperature=temperature,
                                    top_p=top_p,
                                    min_p=min_p,
                                    generator=generators[idx],
                                )
                                lane_emitted[idx].append(nxt_tid)
                                if nxt_tid in stop_set:
                                    lane_raw_stop[idx] = nxt_tid
                                    lane_done[idx] = True
                                elif step_b + 1 < max_new_tokens:
                                    still_running_local.append(loc_i)
                                    next_running_lanes.append(idx)
                                    fwd_tokens.append(nxt_tid)
                            if not fwd_tokens:
                                break
                            if len(still_running_local) < len(active_lanes):
                                batched_pkv = _slice_pure_gqa_dynamic_cache_rows(batched_pkv, still_running_local)
                            active_lanes = next_running_lanes
                            inp_b = torch.tensor([[t] for t in fwd_tokens], dtype=torch.long, device=dev)
                            cap_sink_b.clear()
                            out_b = engine.model(
                                input_ids=inp_b,
                                past_key_values=batched_pkv,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            batched_pkv = out_b.past_key_values
                            rows_cap = cap_batch_box[-1]
                            for new_i, idx in enumerate(active_lanes):
                                lane_cur_logits[idx] = out_b.logits[new_i, -1].detach().float().clone()
                                lane_consumed_states[idx].append(rows_cap[new_i])
                                if capture_layers:
                                    lane_consumed_layers[idx].append(
                                        _extract_batch_row_layer_map(cap_sink_b, new_i)
                                    )
                finally:
                    for ch in cap_handles_b:
                        ch.remove()
                    bh.remove()
            else:
                cap_single_box: list[torch.Tensor] = []
                cap_sink_s: dict[int, dict[str, torch.Tensor]] = {}

                def _single_read_only(t: torch.Tensor) -> torch.Tensor:
                    cap_single_box.clear()
                    cap_single_box.append(t[0, -1, :].detach().float().cpu())
                    return t

                cap_handles_s = _register_multi_layer_capture_hooks(
                    layers, capture_layers, capture_residual, cap_sink_s
                )
                try:
                    sh = _register_site_hook(layer_mod, hook_point, _single_read_only)
                except BaseException:
                    for ch in cap_handles_s:
                        ch.remove()
                    raise
                try:
                    with torch.no_grad():
                        for idx in surviving:
                            pkv_k = lane_pkvs[idx]
                            engine._write_model_rope_deltas(lane_ropes[idx])
                            logits_k = lane_cur_logits[idx]
                            assert logits_k is not None
                            for step_b in range(eff_stage_a_steps, max_new_tokens):
                                nxt_tid = _sample_with_generator(
                                    logits_k,
                                    temperature=temperature,
                                    top_p=top_p,
                                    min_p=min_p,
                                    generator=generators[idx],
                                )
                                lane_emitted[idx].append(nxt_tid)
                                if nxt_tid in stop_set:
                                    lane_raw_stop[idx] = nxt_tid
                                    lane_done[idx] = True
                                    break
                                if step_b + 1 < max_new_tokens:
                                    cap_sink_s.clear()
                                    out_s = engine.model(
                                        input_ids=torch.tensor([[nxt_tid]], dtype=torch.long, device=dev),
                                        past_key_values=pkv_k,
                                        use_cache=True,
                                        logits_to_keep=1,
                                    )
                                    pkv_k = out_s.past_key_values
                                    logits_k = out_s.logits[0, -1].detach().float().clone()
                                    lane_consumed_states[idx].append(cap_single_box[-1])
                                    if capture_layers:
                                        lane_consumed_layers[idx].append(
                                            _extract_batch_row_layer_map(cap_sink_s, 0)
                                        )
                            lane_pkvs[idx] = pkv_k
                            lane_ropes[idx] = engine._read_model_rope_deltas()
                            lane_cur_logits[idx] = logits_k
                finally:
                    for ch in cap_handles_s:
                        ch.remove()
                    sh.remove()

        # Optional post-consumption EOS final forward capture:
        if capture_post_eos:
            eos_box: list[torch.Tensor] = []
            cap_sink_eos: dict[int, dict[str, torch.Tensor]] = {}

            def _eos_read_only(t: torch.Tensor) -> torch.Tensor:
                eos_box.clear()
                eos_box.append(t[0, -1, :].detach().float().cpu())
                return t

            cap_handles_eos = _register_multi_layer_capture_hooks(
                layers, capture_layers, capture_residual, cap_sink_eos
            )
            try:
                eh = _register_site_hook(layer_mod, hook_point, _eos_read_only)
            except BaseException:
                for ch in cap_handles_eos:
                    ch.remove()
                raise
            try:
                with torch.no_grad():
                    for idx in range(total_lanes):
                        if lane_raw_stop[idx] is not None:
                            full_seq = prompt_ids + lane_emitted[idx]
                            engine._write_model_rope_deltas(None)
                            cap_sink_eos.clear()
                            _ = engine.model(
                                input_ids=torch.tensor([full_seq], dtype=torch.long, device=dev),
                                use_cache=False,
                                logits_to_keep=1,
                            )
                            lane_post_eos_state[idx] = eos_box[-1]
                            if capture_layers:
                                lane_post_eos_layers[idx] = _extract_batch_row_layer_map(cap_sink_eos, 0)
            finally:
                for ch in cap_handles_eos:
                    ch.remove()
                eh.remove()

    finally:
        engine._write_model_rope_deltas(saved_rope)

    lane_trajs: list[LaneTrajectoryCapture] = []
    qwen_siblings_wire: list[dict[str, Any]] = []
    for idx in range(total_lanes):
        stop_r = classify_qwen_stop_token(lane_raw_stop[idx])
        p_end = lane_prompt_end_state[idx]
        assert p_end is not None
        traj = LaneTrajectoryCapture(
            lane_idx=idx,
            emitted_token_ids=tuple(lane_emitted[idx]),
            stop_reason=stop_r,
            raw_stop_token_id=lane_raw_stop[idx],
            prompt_end_state=p_end,
            consumed_step_states=tuple(lane_consumed_states[idx]),
            post_eos_state=lane_post_eos_state[idx],
        )
        lane_trajs.append(traj)
        content_ids = (
            lane_emitted[idx][:-1] if lane_raw_stop[idx] is not None and lane_emitted[idx] else lane_emitted[idx]
        )
        lane_entry: dict[str, Any] = {
            "lane_index": idx,
            "emitted_token_ids": list(lane_emitted[idx]),
            "text": engine._decode_token_ids(content_ids),
            "stop_reason": stop_r,
            "stem_token_count": stem_token_counts[idx],
        }
        if lane_is_ref[idx]:
            lane_entry["is_unperturbed_reference"] = True
        if lane_raw_stop[idx] is not None:
            lane_entry["raw_stop_token_id"] = int(lane_raw_stop[idx])
        qwen_siblings_wire.append(lane_entry)

    valid_q_cols = [col for col, ok in zip(q_sibling_cols, rank_valid_mask, strict=True) if ok]
    basis_rank = len(valid_q_cols)
    max_pw_cos = 0.0
    if len(valid_q_cols) >= 2:
        q_mat_valid = torch.stack(valid_q_cols, dim=1)
        gram = (q_mat_valid.T @ q_mat_valid).abs()
        gram.fill_diagonal_(0.0)
        max_pw_cos = float(gram.max().item())

    padded_basis_rows = (
        torch.stack(q_sibling_cols, dim=0)
        if q_sibling_cols
        else torch.empty((0, d_model), dtype=torch.float64, device=dev)
    )

    basis_out_raw = req.get("basis_safetensors_out")
    emit_basis_blob = bool(req.get("emit_basis_blob", False))
    basis_out_path: str | None = None
    basis_sha256: str | None = None
    basis_blob_sha256: str | None = None
    if (basis_out_raw is not None and str(basis_out_raw).strip()) or emit_basis_blob:
        hello_fam = str(((getattr(engine, "runtime_provenance", {}) or {}).get("measured_hello") or {}).get("canonical_model_family", ""))
        if basis_out_raw is not None and str(basis_out_raw).strip():
            b_path = Path(str(basis_out_raw).strip()).resolve()
            _, basis_sha256 = save_deflation_safetensors_with_metadata(
                b_path,
                padded_basis_rows,
                d_model=d_model,
                mu_bg=mu_bg if not bool((mu_bg == 0.0).all().item()) else None,
                sigma_inv_sqrt=sigma_inv_sqrt,
                sigma_sqrt=sigma_sqrt,
                rank_valid_mask=rank_valid_mask,
                retained_mask=keep_mask,
                metadata={
                    "canonical_model_family": hello_fam,
                    "site": str(site_layer),
                    "hook_point": hook_point,
                    "arm": arm,
                },
            )
            basis_out_path = str(b_path)
            if emit_basis_blob and getattr(engine, "blob_store", None) is not None:
                basis_blob_sha256, _ = engine.blob_store.put_bytes(b_path.read_bytes())
        elif emit_basis_blob:
            blob_store = getattr(engine, "blob_store", None)
            if blob_store is None:
                raise RuntimeError("emit_basis_blob requires an active BlobStore on engine")
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_b = Path(tmp_dir) / "basis.safetensors"
                _, basis_sha256 = save_deflation_safetensors_with_metadata(
                    tmp_b,
                    padded_basis_rows,
                    d_model=d_model,
                    mu_bg=mu_bg if not bool((mu_bg == 0.0).all().item()) else None,
                    sigma_inv_sqrt=sigma_inv_sqrt,
                    sigma_sqrt=sigma_sqrt,
                    rank_valid_mask=rank_valid_mask,
                    retained_mask=keep_mask,
                    metadata={
                        "canonical_model_family": hello_fam,
                        "site": str(site_layer),
                        "hook_point": hook_point,
                        "arm": arm,
                    },
                )
                basis_blob_sha256, _ = blob_store.put_bytes(tmp_b.read_bytes())

    sidecar_out_raw = (
        q_turn.get("sidecar_safetensors_out")
        or req.get("sidecar_safetensors_out")
        or req.get("sidecar_captures_out")
    )
    emit_sidecar_blob = bool(q_turn.get("emit_sidecar_blob", req.get("emit_sidecar_blob", False)))
    want_sidecar = (sidecar_out_raw is not None and str(sidecar_out_raw).strip() != "") or emit_sidecar_blob

    def _lane_layer_map_before_k(lane_i: int, k_idx: int) -> dict[str, dict[str, list[float]]]:
        if not capture_layers:
            return {}
        if k_idx <= 0:
            return lane_prompt_end_layers[lane_i]
        step_i = k_idx - 1
        if step_i < len(lane_consumed_layers[lane_i]):
            return lane_consumed_layers[lane_i][step_i]
        if lane_post_eos_layers[lane_i] and step_i == len(lane_consumed_layers[lane_i]):
            return lane_post_eos_layers[lane_i]
        raise ValueError(
            f"Missing captured hook activation at k_idx={k_idx} (step_i={step_i}) on lane {lane_i} "
            f"(captured_steps={len(lane_consumed_layers[lane_i])})"
        )

    def _lane_mean_feature_by_layer_from(lane_i: int, k_div: int, suffix_nonempty: bool) -> dict[str, list[float]]:
        if not suffix_nonempty or not capture_layers:
            return {}
        steps = list(lane_consumed_layers[lane_i][k_div:])
        if lane_post_eos_layers[lane_i] and len(lane_emitted[lane_i]) > k_div:
            steps.append(lane_post_eos_layers[lane_i])
        if not steps:
            return {}
        means: dict[str, list[float]] = {}
        for lid in capture_layers:
            lk = str(lid)
            vecs = [st[lk]["pre_mlp"] for st in steps if lk in st]
            if vecs:
                t_mat = torch.tensor(vecs, dtype=torch.float64)
                means[lk] = [float(x) for x in t_mat.mean(dim=0).tolist()]
        return means

    def _build_branch_span_wire(
        lane_i: int,
        k_div: int,
        suffix_tokens: tuple[int, ...],
        mean_row_idx: int | None,
    ) -> dict[str, Any]:
        toks_full = lane_trajs[lane_i].emitted_token_ids
        suf_list = [int(t) for t in suffix_tokens]
        abs_positions = list(range(len(prompt_ids) + k_div, len(prompt_ids) + len(toks_full)))
        span_wire: dict[str, Any] = {
            "lane_index": lane_i,
            "start_emitted_offset": k_div,
            "token_ids": suf_list,
            "stop_reason": lane_trajs[lane_i].stop_reason,
        }
        if abs_positions:
            span_wire["absolute_positions"] = abs_positions
        if lane_trajs[lane_i].raw_stop_token_id is not None:
            span_wire["raw_stop_token_id"] = int(lane_trajs[lane_i].raw_stop_token_id)
        if not want_sidecar:
            mean_by_layer = _lane_mean_feature_by_layer_from(lane_i, k_div, bool(suf_list))
            if mean_by_layer:
                span_wire["mean_feature_by_layer"] = mean_by_layer
            if capture_post_eos and lane_post_eos_layers[lane_i]:
                span_wire["post_eos_final_layers"] = lane_post_eos_layers[lane_i]
        if want_sidecar and mean_row_idx is not None:
            span_wire["sidecar_row_range"] = [int(mean_row_idx), int(mean_row_idx) + 1]
        return span_wire

    pre_rows: list[torch.Tensor] = []
    post_mean_rows: list[torch.Tensor] = []
    pair_pos_rows: list[torch.Tensor] = []
    pair_neg_rows: list[torch.Tensor] = []
    extra_sidecar_layers = [lid for lid in capture_layers if lid != site_layer]
    extra_pre_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    extra_post_mean_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    extra_pair_pos_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    extra_pair_neg_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    pairwise_wire: list[dict[str, Any]] = []
    for a_i in range(total_lanes):
        for b_i in range(a_i + 1, total_lanes):
            rec = compute_pairwise_divergence_record(lane_trajs[a_i], lane_trajs[b_i])
            if rec.verdict == "identical_no_divergence" or rec.k_div is None or rec.pre_cursor is None:
                pairwise_wire.append(
                    {
                        "lane_a": rec.lane_a,
                        "lane_b": rec.lane_b,
                        "verdict": "identical_no_divergence",
                    }
                )
                continue

            lcp = int(rec.k_div)
            pre_rows.append(rec.pre_cursor.lane_a_state)
            pre_rows.append(rec.pre_cursor.lane_b_state)

            mean_row_a: int | None = None
            mean_row_b: int | None = None
            has_mean_a = rec.post_span.mean_state_lane_a is not None and len(rec.post_span.tokens_lane_a) > 0
            has_mean_b = rec.post_span.mean_state_lane_b is not None and len(rec.post_span.tokens_lane_b) > 0
            if has_mean_a:
                assert rec.post_span.mean_state_lane_a is not None
                mean_row_a = len(post_mean_rows)
                post_mean_rows.append(rec.post_span.mean_state_lane_a)
            if has_mean_b:
                assert rec.post_span.mean_state_lane_b is not None
                mean_row_b = len(post_mean_rows)
                post_mean_rows.append(rec.post_span.mean_state_lane_b)
            if has_mean_a and has_mean_b:
                assert rec.post_span.mean_state_lane_a is not None and rec.post_span.mean_state_lane_b is not None
                pair_pos_rows.append(rec.post_span.mean_state_lane_a)
                pair_neg_rows.append(rec.post_span.mean_state_lane_b)

            if want_sidecar and extra_sidecar_layers:
                layers_a_sc = _lane_layer_map_before_k(a_i, lcp)
                layers_b_sc = _lane_layer_map_before_k(b_i, lcp)
                means_a_sc = _lane_mean_feature_by_layer_from(a_i, lcp, len(rec.post_span.tokens_lane_a) > 0)
                means_b_sc = _lane_mean_feature_by_layer_from(b_i, lcp, len(rec.post_span.tokens_lane_b) > 0)
                for lid in extra_sidecar_layers:
                    lk = str(lid)
                    if lk in layers_a_sc and lk in layers_b_sc:
                        extra_pre_rows[lid].append(torch.tensor(layers_a_sc[lk]["pre_mlp"], dtype=torch.float32))
                        extra_pre_rows[lid].append(torch.tensor(layers_b_sc[lk]["pre_mlp"], dtype=torch.float32))
                    ma_l = means_a_sc.get(lk)
                    mb_l = means_b_sc.get(lk)
                    if ma_l is not None:
                        extra_post_mean_rows[lid].append(torch.tensor(ma_l, dtype=torch.float32))
                    if mb_l is not None:
                        extra_post_mean_rows[lid].append(torch.tensor(mb_l, dtype=torch.float32))
                    if ma_l is not None and mb_l is not None:
                        extra_pair_pos_rows[lid].append(torch.tensor(ma_l, dtype=torch.float32))
                        extra_pair_neg_rows[lid].append(torch.tensor(mb_l, dtype=torch.float32))

            cursor_source: dict[str, Any] = (
                {"source": "prompt_end_at_zero"}
                if lcp == 0
                else {"source": "after_consumed_emitted_token", "emitted_index": lcp - 1}
            )
            pre_dict: dict[str, Any] = {
                "k_div": lcp,
                "cursor_source": cursor_source,
            }
            shared_emitted = [int(t) for t in lane_trajs[a_i].emitted_token_ids[:lcp]]
            if shared_emitted:
                pre_dict["shared_emitted_prefix_tokens"] = shared_emitted
            if not want_sidecar:
                layers_a = _lane_layer_map_before_k(a_i, lcp)
                layers_b = _lane_layer_map_before_k(b_i, lcp)
                if layers_a:
                    pre_dict["lane_a_layers"] = layers_a
                if layers_b:
                    pre_dict["lane_b_layers"] = layers_b

            span_a_wire = _build_branch_span_wire(a_i, lcp, rec.post_span.tokens_lane_a, mean_row_a)
            span_b_wire = _build_branch_span_wire(b_i, lcp, rec.post_span.tokens_lane_b, mean_row_b)

            pairwise_wire.append(
                {
                    "lane_a": rec.lane_a,
                    "lane_b": rec.lane_b,
                    "k_div": lcp,
                    "verdict": rec.verdict,
                    "pre_divergence_cursor": pre_dict,
                    "post_divergence_span": span_a_wire,
                    "post_divergence_span_b": span_b_wire,
                }
            )

    sidecar_out_path: str | None = None
    sidecar_sha256: str | None = None
    sidecar_blob_sha256: str | None = None
    if want_sidecar:
        from safetensors.torch import save_file

        def _pack_rows_f32(rows: list[torch.Tensor]) -> torch.Tensor:
            if rows:
                return torch.stack(rows, dim=0).to(dtype=torch.float32).contiguous()
            return torch.empty((0, d_model), dtype=torch.float32)

        sc_tensors: dict[str, torch.Tensor] = {
            f"prompt_end.{site_layer}": torch.stack(
                [t.prompt_end_state for t in lane_trajs], dim=0
            ).to(dtype=torch.float32).contiguous(),
        }
        if pre_rows:
            sc_tensors[f"pre_divergence.{site_layer}"] = _pack_rows_f32(pre_rows)
        if post_mean_rows:
            sc_tensors[f"post_divergence_mean.{site_layer}"] = _pack_rows_f32(post_mean_rows)
        if pair_pos_rows:
            sc_tensors[f"sibling_pairs.post_pos_mean.{site_layer}"] = _pack_rows_f32(pair_pos_rows)
        if pair_neg_rows:
            sc_tensors[f"sibling_pairs.post_neg_mean.{site_layer}"] = _pack_rows_f32(pair_neg_rows)
        for lid in extra_sidecar_layers:
            lk = str(lid)
            pe_extra = [
                torch.tensor(lane_prompt_end_layers[i][lk]["pre_mlp"], dtype=torch.float32)
                for i in range(total_lanes)
                if lk in lane_prompt_end_layers[i]
            ]
            if pe_extra:
                sc_tensors[f"prompt_end.{lid}"] = _pack_rows_f32(pe_extra)
            if extra_pre_rows[lid]:
                sc_tensors[f"pre_divergence.{lid}"] = _pack_rows_f32(extra_pre_rows[lid])
            if extra_post_mean_rows[lid]:
                sc_tensors[f"post_divergence_mean.{lid}"] = _pack_rows_f32(extra_post_mean_rows[lid])
            if extra_pair_pos_rows[lid]:
                sc_tensors[f"sibling_pairs.post_pos_mean.{lid}"] = _pack_rows_f32(extra_pair_pos_rows[lid])
            if extra_pair_neg_rows[lid]:
                sc_tensors[f"sibling_pairs.post_neg_mean.{lid}"] = _pack_rows_f32(extra_pair_neg_rows[lid])
        if sidecar_out_raw is not None and str(sidecar_out_raw).strip():
            sc_path = Path(str(sidecar_out_raw).strip()).resolve()
            sc_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_sc = sc_path.with_name(f".{sc_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            save_file(sc_tensors, str(tmp_sc), metadata={"schema_version": "portia-qwen-siblings-sidecar-v1"})
            os.replace(tmp_sc, sc_path)
            sc_bytes = sc_path.read_bytes()
            sidecar_out_path = str(sc_path)
            sidecar_sha256 = hashlib.sha256(sc_bytes).hexdigest()
            if emit_sidecar_blob and getattr(engine, "blob_store", None) is not None:
                sidecar_blob_sha256, _ = engine.blob_store.put_bytes(sc_bytes)
        elif emit_sidecar_blob:
            blob_store = getattr(engine, "blob_store", None)
            if blob_store is None:
                raise RuntimeError("emit_sidecar_blob requires an active BlobStore on engine")
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_sc = Path(tmp_dir) / "sidecar.safetensors"
                save_file(sc_tensors, str(tmp_sc), metadata={"schema_version": "portia-qwen-siblings-sidecar-v1"})
                sc_bytes = tmp_sc.read_bytes()
                sidecar_sha256 = hashlib.sha256(sc_bytes).hexdigest()
                sidecar_blob_sha256, _ = blob_store.put_bytes(sc_bytes)

    reply: dict[str, Any] = {
        "status": "generated_deflated_siblings",
        "qwen_siblings": qwen_siblings_wire,
        "rank_valid_mask": rank_valid_mask,
        "basis_rank": basis_rank,
        "shared_prefix_seq_len": len(shared_prefix_ids),
        "max_pairwise_whitened_abs_cos": max_pw_cos,
    }
    if pairwise_wire:
        reply["pairwise_cursors"] = pairwise_wire
    if sidecar_out_path is not None:
        reply["sidecar_safetensors_path"] = sidecar_out_path
    if sidecar_sha256 is not None:
        reply["sidecar_sha256"] = sidecar_sha256
    if sidecar_blob_sha256 is not None:
        reply["sidecar_blob_sha256"] = sidecar_blob_sha256
    if basis_out_path is not None:
        reply["basis_safetensors_path"] = basis_out_path
    if basis_sha256 is not None:
        reply["basis_sha256"] = basis_sha256
    if basis_blob_sha256 is not None:
        reply["basis_blob_sha256"] = basis_blob_sha256
    return reply


@dataclass
class _Mux:
    """Materialized tensors and live register state for `BranchlessBankMuxWireSpec` (`Row A2`)."""

    bank_names: list[str]
    num_states: int
    num_banks: int
    num_token_classes: int
    vocab_size: int
    class_of_vocab: torch.Tensor
    transition_table: torch.Tensor
    state_bank_enable: torch.Tensor
    state: torch.Tensor
    flags_buf: torch.Tensor


def _strict_nonbool_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{field_name} must be an integer, got {val!r}")
    return int(val)


def _flatten_2d_or_1d_ints(raw: Any, rows: int, cols: int, field_name: str) -> list[int]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list")
    expected = rows * cols
    if raw and isinstance(raw[0], (list, tuple)):
        if len(raw) != rows or any(not isinstance(r, (list, tuple)) or len(r) != cols for r in raw):
            raise ValueError(f"{field_name} 2D shape mismatch; expected [{rows}, {cols}]")
        return [_strict_nonbool_int(x, field_name) for r in raw for x in r]
    if len(raw) != expected:
        raise ValueError(f"{field_name} length ({len(raw)}) != {rows} * {cols} ({expected})")
    return [_strict_nonbool_int(x, field_name) for x in raw]


def _build_mux(eng: Any, spec: dict[str, Any]) -> _Mux:
    """Validate `BranchlessBankMuxWireSpec` against mounted banks and materialize fixed tensors once."""
    if not isinstance(spec, dict):
        raise ValueError("register_mux must be a JSON object")
    num_states = _strict_nonbool_int(spec.get("num_states"), "register_mux.num_states")
    num_classes = _strict_nonbool_int(spec.get("num_token_classes"), "register_mux.num_token_classes")
    vocab_size = _strict_nonbool_int(spec.get("vocab_size"), "register_mux.vocab_size")
    if num_states < 1 or num_classes < 1 or vocab_size < 1:
        raise ValueError("register_mux requires num_states, num_token_classes, and vocab_size >= 1")

    raw_banks = spec.get("bank_names")
    if not isinstance(raw_banks, list) or not raw_banks:
        raise ValueError("register_mux requires non-empty bank_names")
    carts = getattr(eng, "cartridges", {}) or {}
    resolved_banks: list[str] = []
    for raw_b in raw_banks:
        if not isinstance(raw_b, str) or not raw_b.strip():
            raise ValueError("register_mux.bank_names entries must be non-empty strings")
        stripped = raw_b.strip()
        if stripped == "Base":
            resolved_banks.append("Base")
        elif stripped in carts:
            resolved_banks.append(stripped)
        else:
            norm_b = normalize_bank_key(stripped)
            if norm_b == "Base":
                resolved_banks.append("Base")
            elif norm_b in carts:
                resolved_banks.append(norm_b)
            else:
                raise ValueError(
                    f"register_mux bank {raw_b!r} ({norm_b!r}) is not mounted on engine "
                    f"(available: {sorted(k for k in carts.keys() if k != 'Base')})"
                )
    num_banks = len(resolved_banks)

    raw_sparse = spec.get("sparse_token_classes") or {}
    if not isinstance(raw_sparse, dict):
        raise ValueError("register_mux.sparse_token_classes must be an object")
    sparse_toks: list[int] = []
    sparse_vals: list[int] = []
    for k_raw, v_raw in raw_sparse.items():
        if isinstance(k_raw, bool):
            raise ValueError("register_mux.sparse_token_classes key cannot be bool")
        try:
            tok_idx = int(k_raw) if isinstance(k_raw, int) else int(str(k_raw).strip(), 10)
        except ValueError as exc:
            raise ValueError(f"Invalid register_mux.sparse_token_classes token key {k_raw!r}") from exc
        cls_idx = _strict_nonbool_int(v_raw, "register_mux.sparse_token_classes value")
        if not (0 <= tok_idx < vocab_size) or not (0 <= cls_idx < num_classes):
            raise ValueError(
                f"register_mux sparse entry ({tok_idx} -> {cls_idx}) out of bounds "
                f"(vocab_size={vocab_size}, num_token_classes={num_classes})"
            )
        sparse_toks.append(tok_idx)
        sparse_vals.append(cls_idx)

    raw_dense = spec.get("dense_token_class_of_vocab") or []
    if not isinstance(raw_dense, list):
        raise ValueError("register_mux.dense_token_class_of_vocab must be a list")
    if raw_dense:
        if len(raw_dense) != vocab_size:
            raise ValueError(
                f"register_mux.dense_token_class_of_vocab len ({len(raw_dense)}) != vocab_size ({vocab_size})"
            )
        dense_vals = [_strict_nonbool_int(c, "register_mux.dense_token_class_of_vocab") for c in raw_dense]
        if any(c < 0 or c >= num_classes for c in dense_vals):
            raise ValueError("register_mux.dense_token_class_of_vocab entry out of range 0..num_token_classes")
    else:
        dense_vals = []

    flat_trans = _flatten_2d_or_1d_ints(
        spec.get("transition_table"), num_states, num_classes, "register_mux.transition_table"
    )
    if any(ns < 0 or ns >= num_states for ns in flat_trans):
        raise ValueError("register_mux.transition_table state index out of range 0..num_states")

    flat_enable = _flatten_2d_or_1d_ints(
        spec.get("state_bank_enable"), num_states, num_banks, "register_mux.state_bank_enable"
    )
    if any(en not in (0, 1) for en in flat_enable):
        raise ValueError("register_mux.state_bank_enable entries must be binary 0 or 1")

    init_state = _strict_nonbool_int(spec.get("initial_state", 0), "register_mux.initial_state")
    if not (0 <= init_state < num_states):
        raise ValueError(f"register_mux.initial_state ({init_state}) out of range 0..{num_states}")

    cfg = getattr(getattr(eng, "model", None), "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    model_vocab = int(getattr(text_cfg, "vocab_size", 0) or 0)
    alloc_vocab = max(vocab_size, model_vocab)
    class_of_vocab = torch.zeros((alloc_vocab,), dtype=torch.long, device="cpu")
    if dense_vals:
        class_of_vocab[:vocab_size] = torch.tensor(dense_vals, dtype=torch.long, device="cpu")
    elif sparse_toks:
        idx_t = torch.tensor(sparse_toks, dtype=torch.long, device="cpu")
        val_t = torch.tensor(sparse_vals, dtype=torch.long, device="cpu")
        class_of_vocab.index_put_((idx_t,), val_t)

    dev = getattr(eng, "device", torch.device("cpu"))
    transition_table = torch.tensor(flat_trans, dtype=torch.long, device="cpu").reshape(num_states, num_classes)
    state_bank_enable = (
        torch.tensor(flat_enable, dtype=torch.float32, device=dev).reshape(num_states, num_banks).contiguous()
    )
    state = torch.tensor(init_state, dtype=torch.long, device="cpu")
    flags_buf = state_bank_enable[state].unsqueeze(0).clone().contiguous()
    return _Mux(
        bank_names=resolved_banks,
        num_states=num_states,
        num_banks=num_banks,
        num_token_classes=num_classes,
        vocab_size=vocab_size,
        class_of_vocab=class_of_vocab,
        transition_table=transition_table,
        state_bank_enable=state_bank_enable,
        state=state,
        flags_buf=flags_buf,
    )


def _step_mux(mux: _Mux, tids: list[int], *, initial_state: int = 0) -> bool:
    """Advance `mux.state` over `tids` via tensor indexing, update `mux.flags_buf` (`[T, B]`) in-place,
    and return True iff any visited step entered `state != initial_state` or enabled a non-Base bank."""
    if not tids:
        return False
    rows: list[torch.Tensor] = []
    v_lim = int(mux.class_of_vocab.shape[0])
    non_base_cols = [bi for bi, bname in enumerate(mux.bank_names) if bname != "Base"]
    any_active = False
    for tid in tids:
        idx = int(tid)
        if not (0 <= idx < v_lim):
            raise ValueError(f"Token ID {idx} out of bounds for register_mux vocab ({v_lim})")
        c = mux.class_of_vocab[idx]
        mux.state = mux.transition_table[mux.state, c]
        row = mux.state_bank_enable[mux.state]
        rows.append(row)
        if not any_active:
            st_int = int(mux.state.item())
            if st_int != initial_state or any(float(row[bi].item()) >= 0.5 for bi in non_base_cols):
                any_active = True
    stacked = torch.stack(rows, dim=0).contiguous()
    with torch.no_grad():
        mux.flags_buf.resize_(stacked.shape)
        mux.flags_buf.copy_(stacked)
    return any_active


def _mux_effective_bank_label(mux: _Mux) -> str:
    row = mux.state_bank_enable[mux.state]
    active = [b for b, v in zip(mux.bank_names, row.tolist()) if v >= 0.5 and b != "Base"]
    if not active:
        return "Base"
    if len(active) == 1:
        return active[0]
    return "Mux:" + "+".join(sorted(active))


def _refresh_logits(eng: Any, slot: Any, bank: str, mux: _Mux | None = None) -> None:
    """Recompute `slot.last_logits` on `(kv_len - 1)` prefix + final token under `bank` or `mux`."""
    del slot
    if mux is None:
        eng.refresh_slot_last_logits(bank)
        return
    saved_row = mux.state_bank_enable[mux.state].unsqueeze(0).clone()
    with torch.no_grad():
        mux.flags_buf.resize_((1, mux.num_banks))
        mux.flags_buf.zero_()

    def _arm_final_mux_flags() -> None:
        with torch.no_grad():
            mux.flags_buf.resize_((1, mux.num_banks))
            mux.flags_buf.copy_(saved_row)

    eng.refresh_slot_last_logits(
        "Base",
        effective_logits_bank=_mux_effective_bank_label(mux),
        before_final_token_fn=_arm_final_mux_flags,
    )


def _resolve_tensor_vm_weights(engine: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    model = getattr(engine, "model", None)
    backbone = unwrap_text_backbone(model)
    norm_mod = getattr(backbone, "norm", None)
    raw_norm_w = getattr(norm_mod, "weight", None)
    norm_w = raw_norm_w if isinstance(raw_norm_w, torch.Tensor) else None

    lm_head_mod = getattr(model, "lm_head", None)
    if lm_head_mod is None and model is not None:
        lm_head_mod = getattr(getattr(model, "language_model", None), "lm_head", None)
    raw_lm_w = getattr(lm_head_mod, "weight", None)
    if not isinstance(raw_lm_w, torch.Tensor):
        embed_mod = getattr(backbone, "embed_tokens", None)
        raw_lm_w = getattr(embed_mod, "weight", None)
    lm_head_w = raw_lm_w if isinstance(raw_lm_w, torch.Tensor) else None
    return norm_w, lm_head_w


def _acquire_tensor_vm(engine: Any, raw_bundle_dir: Any) -> TorchTensorVm:
    if not isinstance(raw_bundle_dir, (str, Path)) or not str(raw_bundle_dir).strip():
        raise ValueError("tensor_vm_bundle_dir must be a non-empty directory path")
    resolved_dir = Path(str(raw_bundle_dir).strip()).expanduser().resolve()
    if not resolved_dir.is_dir():
        raise ValueError(f"tensor_vm_bundle_dir does not exist or is not a directory: {resolved_dir}")
    mf_path = resolved_dir / "manifest.json"
    st_path = resolved_dir / "tables.safetensors"
    if not mf_path.is_file():
        raise ValueError(f"tensor_vm_bundle_dir missing manifest.json: {mf_path}")
    if not st_path.is_file():
        raise ValueError(f"tensor_vm_bundle_dir missing tables.safetensors: {st_path}")

    tables_safetensors_sha256 = hashlib.sha256(st_path.read_bytes()).hexdigest()
    mf_obj = json.loads(mf_path.read_text(encoding="utf-8"))
    if not isinstance(mf_obj, dict):
        raise ValueError(f"tensor_vm manifest.json must be a JSON object: {mf_path}")
    exp_st_sha = mf_obj.get("tables_safetensors_sha256")
    if isinstance(exp_st_sha, str) and exp_st_sha and exp_st_sha.lower() != tables_safetensors_sha256:
        raise ValueError(
            f"tensor_vm tables.safetensors SHA-256 mismatch: expected {exp_st_sha}, got {tables_safetensors_sha256}"
        )

    dev = getattr(engine, "device", torch.device("cpu"))
    norm_w, lm_head_w = _resolve_tensor_vm_weights(engine)
    cache_key = (
        str(resolved_dir),
        tables_safetensors_sha256,
        str(dev),
        id(norm_w),
        id(lm_head_w),
    )
    cache = getattr(engine, "_tensor_vm_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(engine, "_tensor_vm_cache", cache)
    vm = cache.get(cache_key)
    if vm is None or getattr(vm, "B", 0) != 1:
        if len(cache) >= 16:
            cache.pop(next(iter(cache)))
        vm = TorchTensorVm(
            resolved_dir,
            batch_size=1,
            device=dev,
            norm_weight=norm_w,
            lm_head_weight=lm_head_w,
        )
        cache[cache_key] = vm
    vm.reset()
    return vm


def _eval_tensor_vm_state_mask(
    vm: TorchTensorVm,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(emit_act, cmask, emit_logit_delta)` on `vm`'s current state without mutating counters."""
    cur_fn = getattr(vm, "current_step_output", None)
    if callable(cur_fn):
        cur_out = cur_fn()
        return (
            cur_out.emit_active.to(device=vm.dev, dtype=torch.bool),
            cur_out.constraint_mask.to(device=vm.dev, dtype=torch.bool),
            cur_out.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
        )
    emit_act = torch.zeros((vm.B,), device=vm.dev, dtype=torch.bool)
    emit_l = torch.zeros((vm.B, vm.V), device=vm.dev, dtype=torch.float32)
    init_fn = getattr(vm, "initial_step_mask", None)
    if (
        callable(init_fn)
        and not bool((vm.counters != 0).any())
        and not bool((vm.layout_state != 0).any())
        and not bool((vm.kw_counters != 0).any())
    ):
        raw_init = init_fn()
        if isinstance(raw_init, torch.Tensor):
            cmask = raw_init.to(device=vm.dev, dtype=torch.bool).reshape(vm.B, vm.V)
            return emit_act, cmask, emit_l
        if hasattr(raw_init, "constraint_mask"):
            return (
                raw_init.emit_active.to(device=vm.dev, dtype=torch.bool),
                raw_init.constraint_mask.to(device=vm.dev, dtype=torch.bool),
                raw_init.emit_logit_delta.to(device=vm.dev, dtype=torch.float32),
            )

    z_b = torch.zeros((vm.B,), device=vm.dev, dtype=torch.bool)
    blk = (
        (((vm.counters[:, 5] & 1) != 0) if vm.c_spec.get("require_closed_quotes_on_stop", False) else z_b)
        | ((vm.counters[:, 6] <= 0) if vm.c_spec.get("require_postscript_before_stop", False) else z_b)
        | (vm.counters[:, 0] < vm.min_w)
        | ((vm.counters[:, 1] + vm.tbl["layout_stop_sentence_bonus"][vm.layout_state]) < vm.min_s)
        | (
            (vm.kw_counters[:, : vm.min_kw.numel()] < vm.min_kw[None, :]).any(-1)
            if vm.min_kw.numel() > 0
            else z_b
        )
    )
    forbid_bits = torch.where(
        blk,
        torch.full((vm.B,), vm.static_fb | 4, device=vm.dev, dtype=torch.long),
        torch.full((vm.B,), vm.static_fb, device=vm.dev, dtype=torch.long),
    )
    cmask = (vm.tbl["tok_constraint_bits"][None, :] & forbid_bits[:, None]) == 0
    if vm.c_spec.get("max_words") is not None:
        cmask = cmask & (
            (vm.counters[:, 0:1] + vm.tbl["layout_deltas"][vm.layout_state, :, 0])[
                :, vm.tbl["lexer_table"][:, 22]
            ]
            <= int(vm.c_spec["max_words"])
        )
    return emit_act, cmask, emit_l


def _step_tensor_vm_token(
    vm: TorchTensorVm,
    tid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = int(tid)
    if 0 <= idx < vm.V:
        out = vm.step_batch(torch.tensor([idx], device=vm.dev, dtype=torch.long))
        return out.emit_active, out.constraint_mask, out.emit_logit_delta
    if bool((vm.draining != 0).any()):
        vm.draining.zero_()
        vm.emit_pos.zero_()
        vm.emit_len.zero_()
        vm.last_emit.fill_(-1)
        vm._reset_lanes(torch.ones((vm.B,), device=vm.dev, dtype=torch.bool))
    return _eval_tensor_vm_state_mask(vm)


def _prepare_tensor_vm_for_decode(
    vm: TorchTensorVm,
    prompt_history_ids: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vm.reset()
    vm_cfg = vm.manifest.get("config") if isinstance(vm.manifest.get("config"), dict) else {}
    step_prompt = bool(vm_cfg.get("step_prompt_tokens", False))
    if step_prompt:
        cur_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        for p_tid in prompt_history_ids:
            cur_state = _step_tensor_vm_token(vm, int(p_tid))
        if hasattr(vm, "in_assistant") and hasattr(vm, "begin_assistant_turn"):
            not_in_asst = ~(vm.in_assistant != 0)
            if bool(not_in_asst.any()):
                b_out = vm.begin_assistant_turn(not_in_asst)
                return b_out.emit_active, b_out.constraint_mask, b_out.emit_logit_delta
        if cur_state is not None:
            return cur_state
    return _eval_tensor_vm_state_mask(vm)


def _apply_tensor_vm_to_logits(
    raw_logits: torch.Tensor,
    vm: TorchTensorVm,
    cur_emit_act: torch.Tensor,
    cur_cmask: torch.Tensor,
    cur_emit_logit_delta: torch.Tensor,
    *,
    constraint_penalty: float,
) -> tuple[torch.Tensor, bool]:
    """Apply `TorchTensorVm` emit bias & constraint penalty onto `raw_logits` when active.
    Leaves `raw_logits` untouched (`0.0` float perturbation) when completely idle."""
    is_emit = bool(cur_emit_act.any())
    all_allowed = bool(cur_cmask.all())
    if not is_emit and all_allowed:
        return raw_logits, False

    step_logits = raw_logits.detach().to(dtype=torch.float32).clone()
    dev_l = step_logits.device
    v_logits = int(step_logits.shape[-1])
    v_vm = int(vm.V)
    v_common = min(v_logits, v_vm)
    if is_emit and v_common > 0:
        step_logits[:v_common] = step_logits[:v_common] + cur_emit_logit_delta[0, :v_common].to(
            device=dev_l, dtype=torch.float32
        )
    if not all_allowed and v_common > 0:
        disallowed = ~cur_cmask[0, :v_common].to(device=dev_l, dtype=torch.bool)
        step_logits[:v_common] = torch.where(
            disallowed,
            step_logits[:v_common] - constraint_penalty,
            step_logits[:v_common],
        )
    if v_logits > v_vm:
        step_logits[v_vm:] = step_logits[v_vm:] - constraint_penalty
    return step_logits, True


def generate_raw_tokens_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Unframed raw BPE token generation (`0` `<think>\\n[MODE:` SQL framing, `0` `.lark` mask)
    supporting either fresh `prompt_token_ids` or incremental `prefix_slot_id` + `append_token_ids`,
    with optional `Row A2` `BranchlessBankMuxWireSpec` (`register_mux`) and/or `TorchTensorVm` (`tensor_vm_bundle_dir`)."""
    raw_slot = req.get("slot_id")
    if raw_slot is None or not str(raw_slot).strip():
        raw_slot = req.get("kv_slot")
    slot_id = _normalize_kv_slot_id(raw_slot)
    prefix_slot_raw = req.get("prefix_slot_id")
    has_prefix = prefix_slot_raw is not None and bool(str(prefix_slot_raw).strip())
    raw_prompt = req.get("prompt_token_ids")
    if raw_prompt is None and "prompt_text" in req:
        raw_prompt = engine.tokenizer.encode(str(req["prompt_text"]), add_special_tokens=False)
    has_prompt = isinstance(raw_prompt, list) and len(raw_prompt) > 0
    if has_prompt and has_prefix:
        raise ValueError("generate_raw_tokens cannot specify both prompt_token_ids and prefix_slot_id")
    if not has_prompt and not has_prefix:
        raise ValueError("generate_raw_tokens requires non-empty prompt_token_ids or prefix_slot_id")

    bank = req.get("bank", "Base")
    max_new_tokens = int(req.get("max_new_tokens", 64))
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must be >= 0")
    temperature = float(req.get("temperature", 0.0))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature ({temperature}) must be finite and >= 0.0")
    raw_top_p = req.get("top_p")
    top_p = None if raw_top_p is None else float(raw_top_p)
    if top_p is not None and (not math.isfinite(top_p) or not (0.0 < top_p <= 1.0)):
        raise ValueError(f"top_p ({top_p}) must be finite and in (0.0, 1.0]")
    raw_min_p = req.get("min_p")
    min_p = None if raw_min_p is None else float(raw_min_p)
    if min_p is not None and (not math.isfinite(min_p) or not (0.0 <= min_p <= 1.0)):
        raise ValueError(f"min_p ({min_p}) must be finite and in [0.0, 1.0]")

    raw_seed = req.get("seed")
    seed = int(raw_seed) if raw_seed is not None else 20261126
    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
    stop_set = frozenset(stop_ids)
    raw_mux = req.get("register_mux")
    mux = _build_mux(engine, raw_mux) if raw_mux is not None else None
    mux_spec_sha = (
        hashlib.sha256(json.dumps(raw_mux, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if raw_mux is not None
        else None
    )
    raw_vm_dir = req.get("tensor_vm_bundle_dir")
    vm = _acquire_tensor_vm(engine, raw_vm_dir) if raw_vm_dir is not None else None
    vm_constraint_penalty = (
        float((vm.manifest.get("config") or {}).get("constraint_logit_penalty", 1e4))
        if vm is not None
        else 1e4
    )
    cur_banks_sha = getattr(engine, "_mounted_banks_sha256", None)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed & 0x7FFF_FFFF_FFFF_FFFF)
    emitted: list[int] = []
    raw_stop: int | None = None

    mux_ever_active = False
    vm_ever_active = False
    if mux is not None:
        mux_init_state = int(raw_mux.get("initial_state", 0)) if isinstance(raw_mux, dict) else 0
        non_base_cols = [bi for bi, bname in enumerate(mux.bank_names) if bname != "Base"]

        def _cur_mux_active() -> bool:
            st_i = int(mux.state.item())
            row_i = mux.state_bank_enable[mux.state]
            return st_i != mux_init_state or any(float(row_i[bi].item()) >= 0.5 for bi in non_base_cols)

        with engine.mux_scope(mux.bank_names, mux.flags_buf):
            if has_prefix:
                pfx_slot = _normalize_kv_slot_id(prefix_slot_raw)
                if pfx_slot != slot_id:
                    existed = engine.clone_kv_slot(pfx_slot, slot_id)
                    if not existed:
                        raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
                else:
                    slots = getattr(engine, "_kv_slots", None) or {}
                    if pfx_slot not in slots:
                        raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
                engine.select_kv_slot(slot_id)
                slot = engine._current_slot()
                append_ids = [int(t) for t in (req.get("append_token_ids") or [])]
                mux_matches = (
                    slot.past_key_values is not None
                    and getattr(slot, "mux_state", None) is not None
                    and getattr(slot, "mux_spec_sha256", None) == mux_spec_sha
                    and getattr(slot, "kv_banks_sha256", None) == cur_banks_sha
                )
                if mux_matches:
                    mux.state = torch.tensor(int(slot.mux_state), dtype=torch.long, device="cpu")
                    with torch.no_grad():
                        row0 = mux.state_bank_enable[mux.state].unsqueeze(0)
                        mux.flags_buf.resize_(row0.shape)
                        mux.flags_buf.copy_(row0)
                    if _cur_mux_active():
                        mux_ever_active = True
                    if append_ids:
                        if _step_mux(mux, append_ids, initial_state=mux_init_state):
                            mux_ever_active = True
                        engine.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
                    else:
                        if not slot.session_token_ids:
                            raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                        eff_bank = _mux_effective_bank_label(mux)
                        if slot.last_logits is None or getattr(slot, "last_logits_bank", "Uninitialized") != eff_bank:
                            _refresh_logits(engine, slot, eff_bank, mux=mux)
                else:
                    full_ids = [int(t) for t in slot.session_token_ids] + append_ids
                    if not full_ids:
                        raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                    if _step_mux(mux, full_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[full_ids])
                slot.mux_state = int(mux.state.item())
                slot.mux_spec_sha256 = mux_spec_sha
                slot.kv_banks_sha256 = cur_banks_sha
                slot.last_logits_bank = _mux_effective_bank_label(mux)
            else:
                assert isinstance(raw_prompt, list)
                prompt_ids = [int(t) for t in raw_prompt]
                reset_kv = bool(req.get("reset_kv", True))
                engine.select_kv_slot(slot_id)
                slot = engine._current_slot()
                if (
                    not reset_kv
                    and slot.past_key_values is not None
                    and getattr(slot, "mux_state", None) is not None
                    and getattr(slot, "mux_spec_sha256", None) == mux_spec_sha
                    and getattr(slot, "kv_banks_sha256", None) == cur_banks_sha
                ):
                    mux.state = torch.tensor(int(slot.mux_state), dtype=torch.long, device="cpu")
                    if _cur_mux_active():
                        mux_ever_active = True
                    if _step_mux(mux, prompt_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[prompt_ids])
                elif not reset_kv and slot.session_token_ids:
                    full_ids = [int(t) for t in slot.session_token_ids] + prompt_ids
                    if _step_mux(mux, full_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[full_ids])
                else:
                    if _step_mux(mux, prompt_ids, initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[prompt_ids])
                slot = engine._current_slot()
                slot.mux_state = int(mux.state.item())
                slot.mux_spec_sha256 = mux_spec_sha
                slot.kv_banks_sha256 = cur_banks_sha
                slot.last_logits_bank = _mux_effective_bank_label(mux)

            slot = engine._current_slot()
            if vm is not None:
                cur_emit_act, cur_cmask, cur_emit_logit_delta = _prepare_tensor_vm_for_decode(
                    vm, slot.session_token_ids
                )
            for step_i in range(max_new_tokens):
                assert slot.last_logits is not None
                step_logits = slot.last_logits
                if vm is not None:
                    step_logits, did_act = _apply_tensor_vm_to_logits(
                        step_logits,
                        vm,
                        cur_emit_act,
                        cur_cmask,
                        cur_emit_logit_delta,
                        constraint_penalty=vm_constraint_penalty,
                    )
                    if did_act:
                        vm_ever_active = True
                nxt_tid = _sample_with_generator(
                    step_logits,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    generator=gen,
                )
                emitted.append(nxt_tid)
                if nxt_tid in stop_set:
                    raw_stop = nxt_tid
                    if bool(req.get("consume_stop_token", False)):
                        if vm is not None:
                            cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                        if _step_mux(mux, [nxt_tid], initial_state=mux_init_state):
                            mux_ever_active = True
                        engine.consume_token("Base", nxt_tid)
                        slot.mux_state = int(mux.state.item())
                        slot.mux_spec_sha256 = mux_spec_sha
                        slot.kv_banks_sha256 = cur_banks_sha
                        slot.last_logits_bank = _mux_effective_bank_label(mux)
                    break
                if step_i + 1 < max_new_tokens or bool(req.get("consume_final_token", True)):
                    if vm is not None:
                        cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                    if _step_mux(mux, [nxt_tid], initial_state=mux_init_state):
                        mux_ever_active = True
                    engine.consume_token("Base", nxt_tid)
                    slot.mux_state = int(mux.state.item())
                    slot.mux_spec_sha256 = mux_spec_sha
                    slot.kv_banks_sha256 = cur_banks_sha
                    slot.last_logits_bank = _mux_effective_bank_label(mux)
    else:
        if has_prefix:
            pfx_slot = _normalize_kv_slot_id(prefix_slot_raw)
            if pfx_slot != slot_id:
                existed = engine.clone_kv_slot(pfx_slot, slot_id)
                if not existed:
                    raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
            else:
                slots = getattr(engine, "_kv_slots", None) or {}
                if pfx_slot not in slots:
                    raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
            engine.select_kv_slot(slot_id)
            slot = engine._current_slot()
            append_ids = [int(t) for t in (req.get("append_token_ids") or [])]
            target_bank = resolve_fallback_bank_key(bank, getattr(engine, "cartridges", {}))
            if getattr(slot, "mux_spec_sha256", None) is not None:
                full_ids = [int(t) for t in slot.session_token_ids] + append_ids
                if not full_ids:
                    raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                engine.prefill(bank, "HarnessPen", "", reset_kv=True, token_batches=[full_ids])
                slot.mux_state = None
                slot.mux_spec_sha256 = None
                slot.kv_banks_sha256 = cur_banks_sha
            elif slot.past_key_values is None or getattr(slot, "kv_banks_sha256", None) != cur_banks_sha:
                slot.past_key_values = None
                slot.last_logits = None
                slot.rope_deltas = None
                if append_ids:
                    engine.prefill(bank, "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
                else:
                    if not slot.session_token_ids:
                        raise ValueError(f"Slot {slot_id!r} has no session_token_ids and append_token_ids is empty")
                    engine.refresh_slot_last_logits(bank)
                slot.mux_state = None
                slot.mux_spec_sha256 = None
                slot.kv_banks_sha256 = cur_banks_sha
            elif append_ids:
                engine.prefill(bank, "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
            else:
                if not slot.session_token_ids and slot.last_logits is None:
                    raise ValueError(f"Slot {slot_id!r} has no cached logits and append_token_ids is empty")
                if (
                    slot.last_logits is None
                    or getattr(slot, "last_logits_bank", "Uninitialized") != target_bank
                ) and slot.session_token_ids:
                    _refresh_logits(engine, slot, bank, mux=None)
        else:
            assert isinstance(raw_prompt, list)
            prompt_ids = [int(t) for t in raw_prompt]
            reset_kv = bool(req.get("reset_kv", True))
            engine.select_kv_slot(slot_id)
            engine.prefill(bank, "HarnessPen", "", reset_kv=reset_kv, token_batches=[prompt_ids])
            slot = engine._current_slot()
            slot.mux_state = None
            slot.mux_spec_sha256 = None
            slot.kv_banks_sha256 = cur_banks_sha

        slot = engine._current_slot()
        engine._mount_bank(bank)
        if vm is not None:
            cur_emit_act, cur_cmask, cur_emit_logit_delta = _prepare_tensor_vm_for_decode(
                vm, slot.session_token_ids
            )
        for step_i in range(max_new_tokens):
            assert slot.last_logits is not None
            step_logits = slot.last_logits
            if vm is not None:
                step_logits, did_act = _apply_tensor_vm_to_logits(
                    step_logits,
                    vm,
                    cur_emit_act,
                    cur_cmask,
                    cur_emit_logit_delta,
                    constraint_penalty=vm_constraint_penalty,
                )
                if did_act:
                    vm_ever_active = True
            nxt_tid = _sample_with_generator(
                step_logits,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                generator=gen,
            )
            emitted.append(nxt_tid)
            if nxt_tid in stop_set:
                raw_stop = nxt_tid
                if bool(req.get("consume_stop_token", False)):
                    if vm is not None:
                        cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                    engine.consume_token(bank, nxt_tid)
                break
            if step_i + 1 < max_new_tokens or bool(req.get("consume_final_token", True)):
                if vm is not None:
                    cur_emit_act, cur_cmask, cur_emit_logit_delta = _step_tensor_vm_token(vm, nxt_tid)
                engine.consume_token(bank, nxt_tid)

    content_ids = emitted[:-1] if raw_stop is not None and emitted else emitted
    stop_reason = classify_qwen_stop_token(raw_stop)
    reply: dict[str, Any] = {
        "status": "generated_raw_tokens",
        "emitted_token_ids": content_ids,
        "text": engine._decode_token_ids(content_ids),
        "stop_reason": stop_reason,
        "seq_len_after": len(slot.session_token_ids),
    }
    if raw_stop is not None:
        reply["raw_stop_token_id"] = int(raw_stop)
    if mux is not None:
        reply["final_mux_state"] = int(mux.state.item())
        reply["mux_any_active"] = bool(mux_ever_active)
    if vm is not None:
        reply["tensor_vm_any_active"] = bool(vm_ever_active)
    return reply


def inspect_bf16_forward_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Run a teacher-forced `bf16` forward pass, optionally restoring stock MLP inputs `x_0`
    at designated layers to separate `Delta W x_0` from `W_1(x_1 - x_0)` (`W4B` `bf16_gate`)."""
    raw_ids = req.get("token_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ValueError("inspect_bf16_forward requires non-empty 'token_ids'")
    token_ids = [int(t) for t in raw_ids]
    bank = req.get("bank", "Base")
    layers = unwrap_text_backbone(engine.model).layers
    num_layers = len(layers)
    dev = engine.device

    if "inspect_layers" in req and req["inspect_layers"] is not None:
        raw_inspect = req["inspect_layers"]
        if not isinstance(raw_inspect, list):
            raise ValueError("inspect_layers must be a list of layer indices")
        inspect_layers = sorted(dict.fromkeys(int(l) for l in raw_inspect))
    elif getattr(engine, "modified_layers", None):
        inspect_layers = sorted(int(l) for l in engine.modified_layers)
    else:
        inspect_layers = sorted({0, max(0, num_layers - 1)})
    for l_idx in inspect_layers:
        if not 0 <= l_idx < num_layers:
            raise ValueError(f"inspect_layers index {l_idx} out of range 0..{num_layers}")

    base_m = int(getattr(engine, "base_intermediate_size", 0) or 0)
    raw_slot_range = req.get("slot_range")
    explicit_slot_range: tuple[int, int] | None = None
    if isinstance(raw_slot_range, (list, tuple)) and len(raw_slot_range) == 2:
        explicit_slot_range = (int(raw_slot_range[0]), int(raw_slot_range[1]))

    restore_map: dict[int, torch.Tensor] = {}
    raw_restore_inline = req.get("restore_layer_inputs")
    if isinstance(raw_restore_inline, dict):
        for lk, mat in raw_restore_inline.items():
            lid = int(lk)
            if not 0 <= lid < num_layers:
                raise ValueError(f"restore_layer_inputs layer ({lid}) out of range 0..{num_layers}")
            if not isinstance(mat, list) or len(mat) != len(token_ids):
                raise ValueError(
                    f"restore_layer_inputs[{lk}] row count ({len(mat) if isinstance(mat, list) else 'non-list'}) != token_ids.len() ({len(token_ids)})"
                )
            t_mat = torch.tensor(mat, dtype=torch.float32)
            if not bool(torch.isfinite(t_mat).all().item()):
                raise ValueError(f"restore_layer_inputs[{lk}] contains non-finite float")
            restore_map[lid] = t_mat.to(device=dev, dtype=torch.bfloat16)

    restore_st_path = req.get("restore_sidecar_path") or req.get("restore_layer_inputs_safetensors")
    if restore_st_path is not None and str(restore_st_path).strip():
        from safetensors.torch import load_file

        loaded_st = load_file(str(restore_st_path).strip(), device="cpu")
        for key, ten in loaded_st.items():
            lid_opt: int | None = None
            if key.startswith("mlp_input."):
                lid_opt = int(key.split(".", 1)[1])
            elif key.startswith("layer_input."):
                lid_opt = int(key.split(".", 1)[1])
            elif key.isdigit():
                lid_opt = int(key)
            if lid_opt is not None and 0 <= lid_opt < num_layers and lid_opt not in restore_map:
                if int(ten.shape[0]) != len(token_ids):
                    raise ValueError(
                        f"restore_sidecar_path tensor {key!r} row count ({int(ten.shape[0])}) != token_ids.len() ({len(token_ids)})"
                    )
                restore_map[lid_opt] = ten.to(device=dev, dtype=torch.bfloat16)

    record_sidecar_path = req.get("record_sidecar_out") or req.get("export_layer_inputs_safetensors")
    want_record_sidecar = record_sidecar_path is not None and bool(str(record_sidecar_path).strip())
    return_inputs_inline = bool(req.get("return_layer_inputs_inline", False))

    target_layers = sorted(set(inspect_layers) | set(restore_map.keys()))
    if want_record_sidecar and not target_layers:
        target_layers = list(range(num_layers))

    observed_x1_bf16: dict[int, torch.Tensor] = {}
    used_x_bf16: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    engine._mount_bank(bank)
    saved_rope = engine._read_model_rope_deltas()
    try:
        engine._write_model_rope_deltas(None)
        for l_idx in target_layers:
            mlp_mod = layers[l_idx].mlp

            def _make_mlp_pre(lid: int) -> Any:
                def _pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                    if not args:
                        return None
                    x_in = args[0]
                    observed_x1_bf16[lid] = x_in[0].detach().to(dtype=torch.bfloat16)
                    if lid in restore_map:
                        x0 = restore_map[lid].to(device=x_in.device, dtype=x_in.dtype)
                        if x0.ndim == 2:
                            x0 = x0.unsqueeze(0)
                        used_x_bf16[lid] = x0[0].detach().to(dtype=torch.bfloat16)
                        return (x0,) + args[1:]
                    used_x_bf16[lid] = observed_x1_bf16[lid]
                    return None

                return _pre

            handles.append(mlp_mod.register_forward_pre_hook(_make_mlp_pre(l_idx)))

        with torch.no_grad():
            inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
            out = engine.model(input_ids=inp, use_cache=False)
            logits_seq = out.logits[0].detach()
    finally:
        for h in handles:
            h.remove()
        engine._write_model_rope_deltas(saved_rope)

    if want_record_sidecar:
        from safetensors.torch import save_file

        ei_p = Path(str(record_sidecar_path).strip()).resolve()
        ei_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_ei = ei_p.with_name(f".{ei_p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        st_out: dict[str, torch.Tensor] = {
            f"mlp_input.{lid}": observed_x1_bf16[lid].cpu().contiguous()
            for lid in sorted(observed_x1_bf16)
        }
        st_out["logits"] = logits_seq.to(dtype=torch.bfloat16).cpu().contiguous()
        save_file(st_out, str(tmp_ei), metadata={"schema_version": "portia-bf16-inspect-sidecar-v1"})
        os.replace(tmp_ei, ei_p)

    export_logits_path = req.get("export_logits_safetensors")
    if export_logits_path is not None and str(export_logits_path).strip():
        from safetensors.torch import save_file

        el_p = Path(str(export_logits_path).strip()).resolve()
        el_p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"logits": logits_seq.to(dtype=torch.bfloat16).cpu().contiguous()}, str(el_p))

    per_layer_ranges = req.get("per_layer_slot_ranges") or {}
    layers_wire: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx in inspect_layers:
            mlp_mod = layers[l_idx].mlp
            m_width = int(mlp_mod.gate_proj.weight.shape[0])
            x_eval = used_x_bf16[l_idx]  # [T, D] in bf16

            if str(l_idx) in per_layer_ranges:
                lo = max(0, min(int(per_layer_ranges[str(l_idx)][0]), m_width))
                hi = max(lo, min(int(per_layer_ranges[str(l_idx)][1]), m_width))
            elif explicit_slot_range is not None:
                lo = max(0, min(explicit_slot_range[0], m_width))
                hi = max(lo, min(explicit_slot_range[1], m_width))
            else:
                lo, hi = 0, m_width

            if hi > lo:
                wg_bf16 = mlp_mod.gate_proj.weight[lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wu_bf16 = mlp_mod.up_proj.weight[lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wd_bf16 = mlp_mod.down_proj.weight[:, lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)

                gate_bf16 = F.linear(x_eval, wg_bf16)
                up_bf16 = F.linear(x_eval, wu_bf16)
                silu_g_bf16 = F.silu(gate_bf16)
                act_bf16 = silu_g_bf16 * up_bf16
                down_write_bf16 = F.linear(act_bf16, wd_bf16)

                is_zero = silu_g_bf16 == 0.0
                is_neg_zero = is_zero & torch.signbit(silu_g_bf16)
                write_l2_seq = down_write_bf16.float().norm(dim=-1)

                entry: dict[str, Any] = {
                    "gate_max": float(gate_bf16.float().max().item()),
                    "gate_min": float(gate_bf16.float().min().item()),
                    "up_l2": float(up_bf16.float().norm(dim=-1).mean().item()),
                    "down_write_l2": float(write_l2_seq.max().item()),
                    "exact_zero_fraction": float(is_zero.float().mean().item()),
                    "signed_neg_zero_fraction": float(is_neg_zero.float().mean().item()),
                }
            else:
                entry = {
                    "gate_max": 0.0,
                    "gate_min": 0.0,
                    "up_l2": 0.0,
                    "down_write_l2": 0.0,
                    "exact_zero_fraction": 1.0,
                    "signed_neg_zero_fraction": 0.0,
                }

            app_lo: int | None = None
            app_hi: int | None = None
            if str(l_idx) in per_layer_ranges:
                app_lo, app_hi = lo, hi
            elif explicit_slot_range is not None:
                app_lo, app_hi = lo, hi
            elif base_m > 0 and m_width > base_m:
                app_lo, app_hi = base_m, m_width

            if app_lo is not None and app_hi is not None and app_hi > app_lo:
                wg_app = mlp_mod.gate_proj.weight[app_lo:app_hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wu_app = mlp_mod.up_proj.weight[app_lo:app_hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wd_app = mlp_mod.down_proj.weight[:, app_lo:app_hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                gate_app = F.linear(x_eval, wg_app)
                up_app = F.linear(x_eval, wu_app)
                act_app = F.silu(gate_app) * up_app
                down_app = F.linear(act_app, wd_app)
                entry["appended_slot_gate_max"] = float(gate_app.float().max().item())
                entry["appended_slot_down_write_l2"] = float(down_app.float().norm(dim=-1).max().item())

            if return_inputs_inline:
                x_inline = observed_x1_bf16[l_idx].detach().to(device="cpu", dtype=torch.float32)
                entry["layer_inputs_f32"] = [[float(v) for v in row] for row in x_inline.tolist()]

            layers_wire[str(l_idx)] = entry

    logits_f32 = logits_seq.to(device="cpu", dtype=torch.float32).contiguous()
    logits_canon = torch.where(logits_f32 == 0.0, torch.zeros_like(logits_f32), logits_f32)
    full_logits_sha = hashlib.sha256(logits_canon.numpy().tobytes()).hexdigest()
    full_logits_linf = float(logits_canon.abs().max().item())

    last_logits = logits_canon[-1]
    raw_top_k = int(req.get("top_k_logits", 16))
    if raw_top_k <= 0:
        top_logits_wire: list[dict[str, Any]] = []
    else:
        top_k = min(raw_top_k, int(last_logits.shape[0]))
        top_vals, top_idxs = torch.topk(last_logits, k=top_k)
        top_logits_wire = [
            {"token_id": int(tid), "logit": float(val)}
            for val, tid in zip(top_vals.tolist(), top_idxs.tolist(), strict=True)
        ]

    raw_dt = getattr(engine, "load_dtype", None)
    if raw_dt is None:
        try:
            raw_dt = next(engine.model.parameters()).dtype
        except StopIteration:
            raw_dt = torch.bfloat16
    dt_str = str(raw_dt).replace("torch.", "")
    return {
        "status": "inspected_bf16_forward",
        "layers": layers_wire,
        "next_token_top_logits": top_logits_wire,
        "full_logits_sha256": full_logits_sha,
        "full_logits_linf": full_logits_linf,
        "argmax_token_id": int(torch.argmax(last_logits).item()),
        "compute_dtype": dt_str,
        "native_bf16_supported": (
            bool(torch.cuda.is_bf16_supported(including_emulation=False))
            if getattr(dev, "type", "") == "cuda"
            else None
        ),
    }


def verify_causal_fork_swap_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """JSON-RPC entrypoint wrapping `run_bidirectional_donor_swap_verification` on `engine.model`."""
    bank = req.get("bank", "Base")
    donor_bank = req.get("donor_bank", bank)
    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
    raw_seed = req.get("seed")
    seed = int(raw_seed) if raw_seed is not None else 20261126

    def _capture_with_bank(b_name: Any, ids: Sequence[int]) -> torch.Tensor:
        engine._mount_bank(b_name)
        from worker_common.deflation.causal_swap import _capture_layer_sequence

        dev = next(engine.model.parameters()).device
        seq, _, _ = _capture_layer_sequence(engine.model, ids, int(req["layer_idx"]), device=dev)
        return seq

    donor_a_seq = _capture_with_bank(donor_bank, req["prefix_a_ids"]) if donor_bank != bank else None
    donor_b_seq = _capture_with_bank(donor_bank, req["prefix_b_ids"]) if donor_bank != bank else None
    donor_same_a = _capture_with_bank(donor_bank, req["same_as_a_donor_ids"]) if donor_bank != bank else None
    donor_same_b = _capture_with_bank(donor_bank, req["same_as_b_donor_ids"]) if donor_bank != bank else None
    engine._mount_bank(bank)
    return run_bidirectional_donor_swap_verification(
        engine.model,
        layer_idx=int(req["layer_idx"]),
        prefix_a_ids=req["prefix_a_ids"],
        prefix_b_ids=req["prefix_b_ids"],
        same_as_a_donor_ids=req["same_as_a_donor_ids"],
        same_as_b_donor_ids=req["same_as_b_donor_ids"],
        action_a_token_ids=req["action_a_token_ids"],
        action_b_token_ids=req["action_b_token_ids"],
        action_window_len=int(req.get("action_window_len", 1)),
        filler_window_positions_a=req.get("filler_window_positions_a"),
        filler_window_positions_b=req.get("filler_window_positions_b"),
        max_continuation_tokens=int(req.get("max_continuation_tokens", 16)),
        stop_token_ids=stop_ids,
        temperature=float(req.get("temperature", 0.0)),
        seed=seed,
        alpha=float(req.get("alpha", 1.0)),
        precaptured_donor_a_seq=donor_a_seq,
        precaptured_donor_b_seq=donor_b_seq,
        precaptured_same_as_a_seq=donor_same_a,
        precaptured_same_as_b_seq=donor_same_b,
    )
