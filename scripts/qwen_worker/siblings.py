"""Qwen (`Qwen3` pure-GQA & `Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA`) whitened `CGS2` sibling
discovery (`Deflated@K`, `Random@K`, `ShamDeflate@K`), raw unframed generation (`generate_raw_tokens`),
teacher-forced `bf16` layer/SwiGLU inspection (`inspect_bf16_forward`), and causal donor swap dispatch."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import os
from pathlib import Path
import threading
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.banks import (
    DiscoveryArm,
    _clone_past_key_values,
    _normalize_kv_slot_id,
    classify_qwen_stop_token,
)
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.deflation import (
    LaneTrajectoryCapture,
    build_retained_keep_mask,
    cgs2_append_column,
    compute_pairwise_divergence_record,
    derive_lane_seed,
    load_deflation_safetensors_cached,
    orthonormalize_rows_cgs2,
    project_whitened_deflation,
    run_bidirectional_donor_swap_verification,
    sample_sham_orthonormal_basis,
    save_deflation_safetensors_with_metadata,
    summarize_discovery_root,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)
from worker_common.sampling import sample_next_token

MAX_QWEN_DEFLATED_SIBLINGS: int = 8
MAX_QWEN_STEM_TOKENS: int = 256
DEFAULT_QWEN3_STOP_IDS: tuple[int, ...] = (151645, 151643, 151644)


def _count_recursive_hooks(model: Any) -> int:
    if model is None or not hasattr(model, "modules"):
        return 0
    total = 0
    for mod in model.modules():
        total += len(getattr(mod, "_forward_hooks", {}) or {})
        total += len(getattr(mod, "_forward_pre_hooks", {}) or {})
    return total


def _resolve_stop_ids(engine: Any, raw_stop_ids: Any) -> tuple[int, ...]:
    if raw_stop_ids is not None:
        return tuple(dict.fromkeys(int(x) for x in raw_stop_ids))
    cfg = getattr(getattr(engine, "model", None), "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    vocab_sz = int(getattr(text_cfg, "vocab_size", 0) or 0)
    if vocab_sz >= 151646 and vocab_sz < 200000:
        return DEFAULT_QWEN3_STOP_IDS
    eos = getattr(text_cfg, "eos_token_id", None) or getattr(getattr(engine, "tokenizer", None), "eos_token_id", None)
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
    vec = logits_1d.detach().to(device="cpu", dtype=torch.float32)
    if temp <= 1e-8:
        return int(torch.argmax(vec).item())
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


def _parse_intervention_site(
    raw_site: Any,
    *,
    default_stem_tokens: int,
    num_layers: int,
) -> tuple[int, int, int, str]:
    """Parse `intervention_site` into `(layer_idx, stem_lo, stem_hi, feature_tap)`."""
    if isinstance(raw_site, dict):
        layer_idx = int(raw_site["layer"])
        stem_lo = int(raw_site.get("stem_lo", 0))
        stem_hi = int(raw_site.get("stem_hi", default_stem_tokens))
        tap = str(raw_site.get("feature_tap", "resid_post")).strip().lower()
    elif raw_site is None:
        layer_idx = max(0, (num_layers * 2) // 3)
        stem_lo, stem_hi = 0, default_stem_tokens
        tap = "resid_post"
    else:
        s = str(raw_site).strip()
        if "@" in s:
            s = s.split("@", 1)[0]
        layer_idx = int(s)
        stem_lo, stem_hi = 0, default_stem_tokens
        tap = "resid_post"

    if not 0 <= layer_idx < num_layers:
        raise ValueError(f"intervention_site.layer ({layer_idx}) out of range 0..{num_layers}")
    if stem_lo < 0 or stem_hi < stem_lo or (stem_hi - stem_lo) > MAX_QWEN_STEM_TOKENS:
        raise ValueError(f"Invalid stem window [{stem_lo}, {stem_hi})")
    if tap not in ("resid_post", "pre_mlp"):
        raise ValueError(f"Unsupported feature_tap {tap!r}; expected 'resid_post' or 'pre_mlp'")
    return layer_idx, stem_lo, stem_hi, tap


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

    k_siblings = int(req.get("k_siblings", 4))
    if not 1 <= k_siblings <= MAX_QWEN_DEFLATED_SIBLINGS:
        raise ValueError(f"k_siblings ({k_siblings}) must lie in 1..={MAX_QWEN_DEFLATED_SIBLINGS}")
    default_stem = int(req.get("stem_tokens", 32))
    if not 1 <= default_stem <= MAX_QWEN_STEM_TOKENS:
        raise ValueError(f"stem_tokens ({default_stem}) must lie in 1..={MAX_QWEN_STEM_TOKENS}")

    arm, gamma = validate_discovery_arm_and_gamma(req.get("arm"), req.get("gamma"))

    q_turn = req.get("qwen_turn")
    if not isinstance(q_turn, dict):
        raise ValueError("Qwen generate_deflated_siblings requires a 'qwen_turn' object")

    raw_prompt_ids = q_turn.get("prompt_token_ids")
    if raw_prompt_ids is None and "prompt_text" in q_turn:
        raw_prompt_ids = engine.tokenizer.encode(str(q_turn["prompt_text"]), add_special_tokens=False)
    if not isinstance(raw_prompt_ids, list) or len(raw_prompt_ids) < 1:
        raise ValueError("qwen_turn.prompt_token_ids must be a non-empty list of token IDs")
    prompt_ids = [int(t) for t in raw_prompt_ids]

    max_new_tokens = int(q_turn.get("max_new_tokens", 192))
    if max_new_tokens < 1:
        raise ValueError(f"qwen_turn.max_new_tokens ({max_new_tokens}) must be >= 1")
    temperature = float(q_turn.get("temperature", 0.7))
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"qwen_turn.temperature ({temperature}) must be finite and >= 0.0")
    top_p = q_turn.get("top_p")
    min_p = q_turn.get("min_p", 0.0)
    seed_base = req.get("seed_base", q_turn.get("seed", 20261126))
    stop_ids = _resolve_stop_ids(engine, q_turn.get("stop_token_ids"))
    stop_set = frozenset(stop_ids)
    prefill_bank = q_turn.get("prefill_bank", "Base")
    decode_bank = q_turn.get("decode_bank", "Base")
    capture_post_eos = bool(q_turn.get("capture_post_eos_forward", False))
    execution_mode = str(q_turn.get("execution_mode", "batched")).strip().lower()
    if execution_mode not in ("batched", "serial"):
        raise ValueError(f"Unsupported execution_mode {execution_mode!r}; expected 'batched' or 'serial'")

    site_raw = req.get("intervention_site", q_turn.get("intervention_site"))
    site_layer, stem_lo, stem_hi, feature_tap_override = _parse_intervention_site(
        site_raw, default_stem_tokens=default_stem, num_layers=num_layers
    )
    feature_tap = str(req.get("feature_tap", feature_tap_override)).strip().lower()
    if feature_tap not in ("resid_post", "pre_mlp"):
        raise ValueError(f"Unsupported feature_tap {feature_tap!r}")

    # Resolve optional whitener / prior basis reference by path/SHA (never requiring inline arrays):
    w_ref = req.get("whitener_ref") or req.get("whitener_spec")
    mu_bg = torch.zeros((d_model,), dtype=torch.float64, device=dev)
    sigma_inv_sqrt: torch.Tensor | None = None
    sigma_sqrt: torch.Tensor | None = None
    sigma_inv_is_identity = True
    keep_mask = build_retained_keep_mask(d_model, device=dev)
    q_prior = torch.empty((d_model, 0), dtype=torch.float64, device=dev)

    if isinstance(w_ref, dict):
        st_path = w_ref.get("safetensors_path")
        exp_sha = w_ref.get("sha256") or w_ref.get("artifact_sha256")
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

    # 1. Shared immutable prefix prefill ending strictly BEFORE `prompt_ids[-1]`:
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
        q_sibling_cols: list[torch.Tensor] = []
        rank_valid_mask: list[bool] = []
        stem_unit_vecs: list[torch.Tensor] = []
        stem_token_counts: list[int] = [0 for _ in range(k_siblings)]
        steps_intervened_per_lane: list[int] = [0 for _ in range(k_siblings)]

        lane_pkvs: list[Any] = [None for _ in range(k_siblings)]
        lane_ropes: list[Any] = [None for _ in range(k_siblings)]
        lane_cur_logits: list[torch.Tensor | None] = [None for _ in range(k_siblings)]
        lane_emitted: list[list[int]] = [[] for _ in range(k_siblings)]
        lane_raw_stop: list[int | None] = [None for _ in range(k_siblings)]
        lane_done: list[bool] = [False for _ in range(k_siblings)]
        lane_prompt_end_state: list[torch.Tensor | None] = [None for _ in range(k_siblings)]
        lane_consumed_states: list[list[torch.Tensor]] = [[] for _ in range(k_siblings)]
        lane_post_eos_state: list[torch.Tensor | None] = [None for _ in range(k_siblings)]
        lane_seeds: list[int] = [derive_lane_seed(seed_base, arm, k) for k in range(k_siblings)]
        generators: list[torch.Generator] = []
        for s_val in lane_seeds:
            g = torch.Generator(device="cpu")
            g.manual_seed(s_val)
            generators.append(g)

        target_mod = (
            layers[site_layer].post_attention_layernorm
            if feature_tap == "pre_mlp"
            else layers[site_layer]
        )

        # ── Stage A: Per-Lane Last-Prompt-Token Forward + Sequential Stem Harvesting `[0..stem_hi)` ──
        eff_stage_a_steps = min(stem_hi, max_new_tokens)
        for k in range(k_siblings):
            pkv_k = _clone_past_key_values(shared_prefix_pkv)
            rope_k = _clone_past_key_values(shared_prefix_rope)
            engine._write_model_rope_deltas(rope_k)

            if arm == DiscoveryArm.DEFLATED.value:
                basis_k = q_running
            elif arm == DiscoveryArm.SHAM_DEFLATE.value:
                basis_k = sample_sham_orthonormal_basis(
                    d_model,
                    k + int(q_prior.shape[1]),
                    seed_base=seed_base,
                    lane_idx=k,
                    keep_mask=keep_mask,
                    device=dev,
                )
            else:
                basis_k = torch.empty((d_model, 0), dtype=torch.float64, device=dev)

            stem_z_accum = torch.zeros((d_model,), dtype=torch.float64, device=dev)
            stem_z_steps = 0
            last_captured_vec: list[torch.Tensor] = []

            def _make_stage_a_hook(step_idx_box: list[int], q_b: torch.Tensor) -> Any:
                def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    cur_step = step_idx_box[0]
                    t = out[0] if isinstance(out, tuple) else out
                    in_window = stem_lo <= cur_step <= stem_hi
                    if in_window and int(q_b.shape[1]) > 0 and gamma > 0.0:
                        tc = t.clone()
                        tc[:, -1, :] = project_whitened_deflation(
                            tc[:, -1, :],
                            mu_bg,
                            q_b,
                            gamma=gamma,
                            sigma_inv_sqrt=sigma_inv_sqrt,
                            sigma_sqrt=sigma_sqrt,
                            sigma_inv_is_identity=sigma_inv_is_identity,
                            keep_mask=keep_mask,
                        )
                        steps_intervened_per_lane[k] += 1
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
                    if tc is t:
                        return out
                    return (tc,) + out[1:] if isinstance(out, tuple) else tc

                return _hook

            step_box = [0]
            h_handle = target_mod.register_forward_hook(_make_stage_a_hook(step_box, basis_k))
            try:
                with torch.no_grad():
                    # Step 0: evaluate `last_prompt_tid` per-lane under `basis_k` before sampling token 0!
                    out0 = engine.model(
                        input_ids=torch.tensor([[last_prompt_tid]], dtype=torch.long, device=dev),
                        past_key_values=pkv_k,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    pkv_k = out0.past_key_values
                    logits_k = out0.logits[0, -1].detach().float().clone()
                    lane_prompt_end_state[k] = last_captured_vec[-1]

                    for s_i in range(eff_stage_a_steps):
                        nxt_tid = _sample_with_generator(
                            logits_k,
                            temperature=temperature,
                            top_p=top_p,
                            min_p=min_p,
                            generator=generators[k],
                        )
                        lane_emitted[k].append(nxt_tid)
                        if nxt_tid in stop_set:
                            lane_raw_stop[k] = nxt_tid
                            lane_done[k] = True
                            break
                        stem_token_counts[k] += 1
                        step_box[0] = s_i + 1
                        # On step `eff_stage_a_steps - 1`, if `eff_stage_a_steps == max_new_tokens`, we still
                        # consume it only if more tokens remain OR to record its state consistently:
                        if s_i + 1 < max_new_tokens:
                            out_s = engine.model(
                                input_ids=torch.tensor([[nxt_tid]], dtype=torch.long, device=dev),
                                past_key_values=pkv_k,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            pkv_k = out_s.past_key_values
                            logits_k = out_s.logits[0, -1].detach().float().clone()
                            lane_consumed_states[k].append(last_captured_vec[-1])
            finally:
                h_handle.remove()

            lane_pkvs[k] = pkv_k
            lane_ropes[k] = engine._read_model_rope_deltas()
            lane_cur_logits[k] = logits_k

            # Harvest stem direction and update CGS2 basis:
            if stem_z_steps > 0:
                cand_norm = float(torch.linalg.vector_norm(stem_z_accum).item())
                cand_unit = stem_z_accum / max(cand_norm, 1e-12)
            else:
                cand_unit = torch.zeros((d_model,), dtype=torch.float64, device=dev)
            stem_unit_vecs.append(cand_unit)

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

        # ── Stage B: Remaining Continuation `[eff_stage_a_steps .. max_new_tokens)` (Hooks OFF) ──
        surviving = [k for k in range(k_siblings) if not lane_done[k] and len(lane_emitted[k]) < max_new_tokens]
        if surviving:
            use_batched_gqa = (
                execution_mode == "batched"
                and len(surviving) > 1
                and _can_stack_pure_gqa_dynamic_caches([lane_pkvs[k] for k in surviving])
            )
            if use_batched_gqa:
                active_lanes = list(surviving)
                batched_pkv = _stack_pure_gqa_dynamic_caches([lane_pkvs[k] for k in active_lanes])
                engine._write_model_rope_deltas(None)
                cap_batch_box: list[torch.Tensor] = []

                def _batch_cap_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    t = out[0] if isinstance(out, tuple) else out
                    cap_batch_box.clear()
                    cap_batch_box.append(t[:, -1, :].detach().float().cpu())
                    return out

                bh = target_mod.register_forward_hook(_batch_cap_hook)
                try:
                    with torch.no_grad():
                        for step_b in range(eff_stage_a_steps, max_new_tokens):
                            still_running_local: list[int] = []
                            next_running_lanes: list[int] = []
                            fwd_tokens: list[int] = []
                            for loc_i, k in enumerate(active_lanes):
                                assert lane_cur_logits[k] is not None
                                nxt_tid = _sample_with_generator(
                                    lane_cur_logits[k],  # type: ignore[arg-type]
                                    temperature=temperature,
                                    top_p=top_p,
                                    min_p=min_p,
                                    generator=generators[k],
                                )
                                lane_emitted[k].append(nxt_tid)
                                if nxt_tid in stop_set:
                                    lane_raw_stop[k] = nxt_tid
                                    lane_done[k] = True
                                elif step_b + 1 < max_new_tokens:
                                    still_running_local.append(loc_i)
                                    next_running_lanes.append(k)
                                    fwd_tokens.append(nxt_tid)
                            if not fwd_tokens:
                                break
                            if len(still_running_local) < len(active_lanes):
                                batched_pkv = _slice_pure_gqa_dynamic_cache_rows(batched_pkv, still_running_local)
                            active_lanes = next_running_lanes
                            inp_b = torch.tensor([[t] for t in fwd_tokens], dtype=torch.long, device=dev)
                            out_b = engine.model(
                                input_ids=inp_b,
                                past_key_values=batched_pkv,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            batched_pkv = out_b.past_key_values
                            rows_cap = cap_batch_box[-1]
                            for new_i, k in enumerate(active_lanes):
                                lane_cur_logits[k] = out_b.logits[new_i, -1].detach().float().clone()
                                lane_consumed_states[k].append(rows_cap[new_i])
                finally:
                    bh.remove()
            else:
                # Independent per-lane continuation (supports Qwen3.5 DeltaNet `conv_states`/`recurrent_states`
                # and serial parity checks with zero cross-lane interference):
                cap_single_box: list[torch.Tensor] = []

                def _single_cap_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    t = out[0] if isinstance(out, tuple) else out
                    cap_single_box.clear()
                    cap_single_box.append(t[0, -1, :].detach().float().cpu())
                    return out

                sh = target_mod.register_forward_hook(_single_cap_hook)
                try:
                    with torch.no_grad():
                        for k in surviving:
                            pkv_k = lane_pkvs[k]
                            engine._write_model_rope_deltas(lane_ropes[k])
                            logits_k = lane_cur_logits[k]
                            assert logits_k is not None
                            for step_b in range(eff_stage_a_steps, max_new_tokens):
                                nxt_tid = _sample_with_generator(
                                    logits_k,
                                    temperature=temperature,
                                    top_p=top_p,
                                    min_p=min_p,
                                    generator=generators[k],
                                )
                                lane_emitted[k].append(nxt_tid)
                                if nxt_tid in stop_set:
                                    lane_raw_stop[k] = nxt_tid
                                    lane_done[k] = True
                                    break
                                if step_b + 1 < max_new_tokens:
                                    out_s = engine.model(
                                        input_ids=torch.tensor([[nxt_tid]], dtype=torch.long, device=dev),
                                        past_key_values=pkv_k,
                                        use_cache=True,
                                        logits_to_keep=1,
                                    )
                                    pkv_k = out_s.past_key_values
                                    logits_k = out_s.logits[0, -1].detach().float().clone()
                                    lane_consumed_states[k].append(cap_single_box[-1])
                            lane_pkvs[k] = pkv_k
                            lane_ropes[k] = engine._read_model_rope_deltas()
                            lane_cur_logits[k] = logits_k
                finally:
                    sh.remove()

        # Optional post-consumption EOS forward capture (`ASTRA_QWEN_WSM_ARCHITECTURE_REPORT.md` §4):
        if capture_post_eos:
            eos_box: list[torch.Tensor] = []

            def _eos_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                eos_box.clear()
                eos_box.append(t[0, -1, :].detach().float().cpu())
                return out

            eh = target_mod.register_forward_hook(_eos_hook)
            try:
                with torch.no_grad():
                    for k in range(k_siblings):
                        if lane_raw_stop[k] is not None:
                            # Replay exact prompt + emitted tokens if batched Stage B replaced `lane_pkvs[k]`:
                            full_seq = prompt_ids + lane_emitted[k]
                            engine._write_model_rope_deltas(None)
                            _ = engine.model(
                                input_ids=torch.tensor([full_seq], dtype=torch.long, device=dev),
                                use_cache=False,
                                logits_to_keep=1,
                            )
                            lane_post_eos_state[k] = eos_box[-1]
            finally:
                eh.remove()

    finally:
        engine._write_model_rope_deltas(saved_rope)

    # Build trajectory captures, pairwise cursors, and pairwise whitened cosine diagnostics:
    lane_trajs: list[LaneTrajectoryCapture] = []
    qwen_siblings_wire: list[dict[str, Any]] = []
    for k in range(k_siblings):
        stop_r = classify_qwen_stop_token(lane_raw_stop[k])
        p_end = lane_prompt_end_state[k]
        assert p_end is not None
        traj = LaneTrajectoryCapture(
            lane_idx=k,
            emitted_token_ids=tuple(lane_emitted[k]),
            stop_reason=stop_r,
            raw_stop_token_id=lane_raw_stop[k],
            prompt_end_state=p_end,
            consumed_step_states=tuple(lane_consumed_states[k]),
            post_eos_state=lane_post_eos_state[k],
        )
        lane_trajs.append(traj)
        content_ids = (
            lane_emitted[k][:-1] if lane_raw_stop[k] is not None and lane_emitted[k] else lane_emitted[k]
        )
        qwen_siblings_wire.append(
            {
                "lane_idx": k,
                "seed": lane_seeds[k],
                "emitted_token_ids": list(lane_emitted[k]),
                "content_token_ids": list(content_ids),
                "text": engine._decode_token_ids(content_ids),
                "raw_text": engine._decode_token_ids(lane_emitted[k]),
                "stop_reason": stop_r,
                "raw_stop_token_id": lane_raw_stop[k],
                "steps_intervened": steps_intervened_per_lane[k],
                "stem_token_count": stem_token_counts[k],
            }
        )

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
    basis_out_path: str | None = None
    basis_sha256: str | None = None
    if basis_out_raw is not None and str(basis_out_raw).strip():
        b_path = Path(str(basis_out_raw).strip()).resolve()
        hello_fam = str((engine.runtime_provenance.get("measured_hello") or {}).get("canonical_model_family", ""))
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
                "feature_tap": feature_tap,
                "arm": arm,
            },
        )
        basis_out_path = str(b_path)

    # Pairwise cursors + optional `.safetensors` capture sidecar:
    pre_rows: list[torch.Tensor] = []
    post_mean_rows: list[torch.Tensor] = []
    pairwise_wire: list[dict[str, Any]] = []
    for a_i in range(k_siblings):
        for b_i in range(a_i + 1, k_siblings):
            rec = compute_pairwise_divergence_record(lane_trajs[a_i], lane_trajs[b_i])
            pre_dict: dict[str, Any] | None = None
            if rec.pre_cursor is not None:
                row_a_idx = len(pre_rows)
                pre_rows.append(rec.pre_cursor.lane_a_state)
                row_b_idx = len(pre_rows)
                pre_rows.append(rec.pre_cursor.lane_b_state)
                pre_dict = {
                    "decision_step_offset": rec.pre_cursor.decision_step_offset,
                    "sidecar_row_lane_a": row_a_idx,
                    "sidecar_row_lane_b": row_b_idx,
                }
            mean_row_a: int | None = None
            mean_row_b: int | None = None
            if rec.post_span.mean_state_lane_a is not None:
                mean_row_a = len(post_mean_rows)
                post_mean_rows.append(rec.post_span.mean_state_lane_a)
            if rec.post_span.mean_state_lane_b is not None:
                mean_row_b = len(post_mean_rows)
                post_mean_rows.append(rec.post_span.mean_state_lane_b)

            pairwise_wire.append(
                {
                    "lane_a": rec.lane_a,
                    "lane_b": rec.lane_b,
                    "k_div": rec.k_div,
                    "verdict": rec.verdict,
                    "pre_divergence_cursor": pre_dict,
                    "post_divergence_span": {
                        "start_offset": rec.post_span.start_offset,
                        "len_lane_a": len(rec.post_span.tokens_lane_a),
                        "len_lane_b": len(rec.post_span.tokens_lane_b),
                        "stop_reason_a": rec.post_span.stop_reason_a,
                        "stop_reason_b": rec.post_span.stop_reason_b,
                        "censored_a": rec.post_span.censored_a,
                        "censored_b": rec.post_span.censored_b,
                        "has_two_mean_midpoint": rec.post_span.has_two_mean_midpoint,
                        "sidecar_mean_row_lane_a": mean_row_a,
                        "sidecar_mean_row_lane_b": mean_row_b,
                    },
                }
            )

    sidecar_out_raw = req.get("sidecar_captures_out")
    sidecar_out_path: str | None = None
    sidecar_sha256: str | None = None
    if sidecar_out_raw is not None and str(sidecar_out_raw).strip():
        from safetensors.torch import save_file

        sc_path = Path(str(sidecar_out_raw).strip()).resolve()
        sc_path.parent.mkdir(parents=True, exist_ok=True)
        sc_tensors: dict[str, torch.Tensor] = {
            f"prompt_end.{site_layer}": torch.stack(
                [t.prompt_end_state for t in lane_trajs], dim=0
            ).to(dtype=torch.float32).contiguous(),
            f"pre_divergence.{site_layer}": (
                torch.stack(pre_rows, dim=0).to(dtype=torch.float32).contiguous()
                if pre_rows
                else torch.empty((0, d_model), dtype=torch.float32)
            ),
            f"post_divergence_mean.{site_layer}": (
                torch.stack(post_mean_rows, dim=0).to(dtype=torch.float32).contiguous()
                if post_mean_rows
                else torch.empty((0, d_model), dtype=torch.float32)
            ),
        }
        tmp_sc = sc_path.with_name(f".{sc_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        save_file(sc_tensors, str(tmp_sc), metadata={"schema_version": "portia-qwen-siblings-sidecar-v1"})
        os.replace(tmp_sc, sc_path)
        sidecar_out_path = str(sc_path)
        sidecar_sha256 = hashlib.sha256(sc_path.read_bytes()).hexdigest()

    root_summary = summarize_discovery_root(
        arm=arm,
        lanes=lane_trajs,
        basis_rank=basis_rank,
        rank_valid_mask=rank_valid_mask,
    )

    return {
        "status": "deflated_siblings_generated",
        "arm": arm,
        "k_siblings": k_siblings,
        "shared_prefix_seq_len": len(shared_prefix_ids),
        "stem_token_counts": stem_token_counts,
        "basis_rank": basis_rank,
        "rank_valid_mask": rank_valid_mask,
        "max_pairwise_whitened_abs_cos": max_pw_cos,
        "basis_safetensors_path": basis_out_path,
        "basis_sha256": basis_sha256,
        "basis_artifact_sha256": basis_sha256,
        "sidecar_captures_path": sidecar_out_path,
        "sidecar_captures_sha256": sidecar_sha256,
        "qwen_siblings": qwen_siblings_wire,
        "pairwise_cursors": pairwise_wire,
        "root_denominator_record": root_summary.to_wire_dict(),
    }


def generate_raw_tokens_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Unframed raw BPE token generation (`0` `<think>\\n[MODE:` SQL framing, `0` `.lark` mask)
    supporting both fresh `prompt_token_ids` and incremental `prefix_slot_id` + `append_token_ids`."""
    slot_id = _normalize_kv_slot_id(req.get("slot_id", req.get("kv_slot")))
    prefix_slot_raw = req.get("prefix_slot_id")
    bank = req.get("bank", "Base")
    max_new_tokens = int(req.get("max_new_tokens", 64))
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must be >= 0")
    temperature = float(req.get("temperature", 0.0))
    top_p = req.get("top_p")
    min_p = req.get("min_p")
    seed = int(req.get("seed", 20261126) or 20261126)
    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
    stop_set = frozenset(stop_ids)

    if prefix_slot_raw is not None and str(prefix_slot_raw).strip():
        pfx_slot = _normalize_kv_slot_id(prefix_slot_raw)
        if pfx_slot != slot_id:
            existed = engine.clone_kv_slot(pfx_slot, slot_id)
            if not existed:
                raise ValueError(f"prefix_slot_id {pfx_slot!r} does not exist")
        engine.select_kv_slot(slot_id)
        append_ids = [int(t) for t in (req.get("append_token_ids") or [])]
        if append_ids:
            engine.prefill(bank, "HarnessPen", "", reset_kv=False, token_batches=[append_ids])
        elif engine.last_logits is None:
            raise ValueError(f"Slot {slot_id!r} has no cached logits and append_token_ids is empty")
    else:
        raw_prompt = req.get("prompt_token_ids")
        if raw_prompt is None and "prompt_text" in req:
            raw_prompt = engine.tokenizer.encode(str(req["prompt_text"]), add_special_tokens=False)
        if not isinstance(raw_prompt, list) or not raw_prompt:
            raise ValueError("generate_raw_tokens requires non-empty prompt_token_ids or prefix_slot_id")
        prompt_ids = [int(t) for t in raw_prompt]
        reset_kv = bool(req.get("reset_kv", True))
        engine.select_kv_slot(slot_id)
        engine.prefill(bank, "HarnessPen", "", reset_kv=reset_kv, token_batches=[prompt_ids])

    slot = engine._current_slot()
    prompt_seq_len = len(slot.session_token_ids)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed & 0x7FFF_FFFF_FFFF_FFFF)

    emitted: list[int] = []
    raw_stop: int | None = None
    engine._mount_bank(bank)
    for step_i in range(max_new_tokens):
        assert slot.last_logits is not None
        nxt_tid = _sample_with_generator(
            slot.last_logits,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            generator=gen,
        )
        emitted.append(nxt_tid)
        if nxt_tid in stop_set:
            raw_stop = nxt_tid
            if bool(req.get("consume_stop_token", False)):
                engine.consume_token(bank, nxt_tid)
            break
        if step_i + 1 < max_new_tokens or bool(req.get("consume_final_token", True)):
            engine.consume_token(bank, nxt_tid)

    content_ids = emitted[:-1] if raw_stop is not None and emitted else emitted
    stop_reason = classify_qwen_stop_token(raw_stop) if max_new_tokens > 0 else "zero_budget"
    return {
        "status": "raw_tokens_generated",
        "slot_id": slot_id,
        "prompt_seq_len": prompt_seq_len,
        "emitted_token_ids": emitted,
        "content_token_ids": content_ids,
        "text": engine._decode_token_ids(content_ids),
        "raw_text": engine._decode_token_ids(emitted),
        "stop_reason": stop_reason,
        "raw_stop_token_id": raw_stop,
        "seq_len_after": len(slot.session_token_ids),
    }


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

    raw_inspect = req.get("inspect_layers")
    if isinstance(raw_inspect, list) and raw_inspect:
        inspect_layers = sorted(dict.fromkeys(int(l) for l in raw_inspect))
    elif getattr(engine, "modified_layers", None):
        inspect_layers = sorted(int(l) for l in engine.modified_layers)
    else:
        inspect_layers = sorted({0, max(0, num_layers - 1)})
    for l_idx in inspect_layers:
        if not 0 <= l_idx < num_layers:
            raise ValueError(f"inspect_layers index {l_idx} out of range 0..{num_layers}")

    raw_slot_range = req.get("slot_range")
    if isinstance(raw_slot_range, (list, tuple)) and len(raw_slot_range) == 2:
        default_lo, default_hi = int(raw_slot_range[0]), int(raw_slot_range[1])
    elif int(engine.extended_intermediate_size) > int(engine.base_intermediate_size):
        default_lo, default_hi = int(engine.base_intermediate_size), int(engine.extended_intermediate_size)
    else:
        default_lo, default_hi = 0, int(engine.base_intermediate_size)

    restore_map: dict[int, torch.Tensor] = {}
    raw_restore_inline = req.get("restore_layer_inputs")
    if isinstance(raw_restore_inline, dict):
        for lk, mat in raw_restore_inline.items():
            restore_map[int(lk)] = torch.tensor(mat, dtype=torch.bfloat16, device=dev)
    restore_st_path = req.get("restore_layer_inputs_safetensors")
    if restore_st_path is not None and str(restore_st_path).strip():
        from safetensors.torch import load_file

        loaded_st = load_file(str(restore_st_path), device="cpu")
        for key, ten in loaded_st.items():
            if key.startswith("mlp_input."):
                lk_int = int(key.split(".", 1)[1])
                if lk_int not in restore_map:
                    restore_map[lk_int] = ten.to(device=dev, dtype=torch.bfloat16)

    target_layers = sorted(set(inspect_layers) | set(restore_map.keys()))
    observed_x1_bf16: dict[int, torch.Tensor] = {}
    used_x_bf16: dict[int, torch.Tensor] = {}
    full_mlp_out_bf16: dict[int, torch.Tensor] = {}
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

            def _make_mlp_post(lid: int) -> Any:
                def _post(_mod: Any, _args: Any, out: Any) -> Any:
                    t = out[0] if isinstance(out, tuple) else out
                    full_mlp_out_bf16[lid] = t[0].detach().to(dtype=torch.bfloat16)
                    return out

                return _post

            handles.append(mlp_mod.register_forward_pre_hook(_make_mlp_pre(l_idx)))
            handles.append(mlp_mod.register_forward_hook(_make_mlp_post(l_idx)))

        with torch.no_grad():
            inp = torch.tensor([token_ids], dtype=torch.long, device=dev)
            out = engine.model(input_ids=inp, use_cache=False)
            logits_seq = out.logits[0].detach()
    finally:
        for h in handles:
            h.remove()
        engine._write_model_rope_deltas(saved_rope)

    hook_count_after = _count_recursive_hooks(engine.model)

    export_inputs_path = req.get("export_layer_inputs_safetensors")
    if export_inputs_path is not None and str(export_inputs_path).strip():
        from safetensors.torch import save_file

        ei_p = Path(str(export_inputs_path).strip()).resolve()
        ei_p.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {f"mlp_input.{lid}": observed_x1_bf16[lid].cpu().contiguous() for lid in sorted(observed_x1_bf16)},
            str(ei_p),
        )

    export_logits_path = req.get("export_logits_safetensors")
    if export_logits_path is not None and str(export_logits_path).strip():
        from safetensors.torch import save_file

        el_p = Path(str(export_logits_path).strip()).resolve()
        el_p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"logits": logits_seq.to(dtype=torch.bfloat16).cpu().contiguous()}, str(el_p))

    per_layer_ranges = req.get("per_layer_slot_ranges") or {}
    layer_stats: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx in inspect_layers:
            mlp_mod = layers[l_idx].mlp
            m_width = int(mlp_mod.gate_proj.weight.shape[0])
            if str(l_idx) in per_layer_ranges:
                lo, hi = int(per_layer_ranges[str(l_idx)][0]), int(per_layer_ranges[str(l_idx)][1])
            else:
                lo, hi = min(default_lo, m_width), min(default_hi, m_width)

            x_eval = used_x_bf16[l_idx]  # [T, D] in bf16
            x_obs = observed_x1_bf16[l_idx]
            drift_l2 = float((x_obs.float() - x_eval.float()).norm(dim=-1).max().item())

            if hi > lo:
                wg_bf16 = mlp_mod.gate_proj.weight[lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wu_bf16 = mlp_mod.up_proj.weight[lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)
                wd_bf16 = mlp_mod.down_proj.weight[:, lo:hi].detach().to(device=x_eval.device, dtype=torch.bfloat16)

                gate_bf16 = F.linear(x_eval, wg_bf16)  # [T, hi - lo]
                up_bf16 = F.linear(x_eval, wu_bf16)
                silu_g_bf16 = F.silu(gate_bf16)
                act_bf16 = silu_g_bf16 * up_bf16
                down_write_bf16 = F.linear(act_bf16, wd_bf16)  # [T, D]

                is_zero = silu_g_bf16 == 0.0
                is_neg_zero = is_zero & torch.signbit(silu_g_bf16)
                write_l2_seq = down_write_bf16.float().norm(dim=-1)

                layer_stats[str(l_idx)] = {
                    "slot_lo": lo,
                    "slot_hi": hi,
                    "num_slots_inspected": hi - lo,
                    "gate_max": float(gate_bf16.float().max().item()),
                    "gate_min": float(gate_bf16.float().min().item()),
                    "pos0_gate_max": float(gate_bf16[0].float().max().item()),
                    "silu_act_max_abs": float(act_bf16.float().abs().max().item()),
                    "exact_zero_fraction": float(is_zero.float().mean().item()),
                    "neg_zero_fraction": float(is_neg_zero.float().mean().item()),
                    "up_l2": float(up_bf16.float().norm(dim=-1).mean().item()),
                    "down_write_l2_max": float(write_l2_seq.max().item()),
                    "down_write_l2_mean": float(write_l2_seq.mean().item()),
                    "pos0_down_write_l2": float(write_l2_seq[0].item()),
                    "full_mlp_out_l2_mean": float(full_mlp_out_bf16[l_idx].float().norm(dim=-1).mean().item()),
                    "input_drift_l2_max": drift_l2,
                    "restored_stock_input": l_idx in restore_map,
                }
            else:
                layer_stats[str(l_idx)] = {
                    "slot_lo": lo,
                    "slot_hi": hi,
                    "num_slots_inspected": 0,
                    "gate_max": 0.0,
                    "gate_min": 0.0,
                    "pos0_gate_max": 0.0,
                    "silu_act_max_abs": 0.0,
                    "exact_zero_fraction": 1.0,
                    "neg_zero_fraction": 0.0,
                    "up_l2": 0.0,
                    "down_write_l2_max": 0.0,
                    "down_write_l2_mean": 0.0,
                    "pos0_down_write_l2": 0.0,
                    "full_mlp_out_l2_mean": float(full_mlp_out_bf16[l_idx].float().norm(dim=-1).mean().item()),
                    "input_drift_l2_max": drift_l2,
                    "restored_stock_input": l_idx in restore_map,
                }

    logits_f32 = logits_seq.to(device="cpu", dtype=torch.float32).contiguous()
    logits_canon = torch.where(logits_f32 == 0.0, torch.zeros_like(logits_f32), logits_f32)
    logits_sha = hashlib.sha256(logits_canon.numpy().tobytes()).hexdigest()

    last_logits = logits_f32[-1]
    top_k = max(1, min(int(req.get("top_k_logits", 16)), int(last_logits.shape[0])))
    top_vals, top_idxs = torch.topk(last_logits, k=top_k)

    dtype_name = (
        "bfloat16"
        if getattr(engine, "load_dtype", torch.bfloat16) == torch.bfloat16
        else str(getattr(engine, "load_dtype", "bfloat16")).replace("torch.", "")
    )
    return {
        "status": "bf16_forward_inspected",
        "seq_len": len(token_ids),
        "dtype": dtype_name,
        "recursive_hook_count_after": hook_count_after,
        "layer_stats": layer_stats,
        "next_token_argmax_id": int(torch.argmax(last_logits).item()),
        "pos0_argmax_id": int(torch.argmax(logits_f32[0]).item()),
        "per_pos_argmax_ids": [int(x) for x in logits_f32.argmax(dim=-1).tolist()],
        "next_token_top_logits": [
            {"token_id": int(tid), "logit": float(val)}
            for val, tid in zip(top_vals.tolist(), top_idxs.tolist(), strict=True)
        ],
        "logits_linf_norm": float(last_logits.abs().max().item()),
        "logits_l2_norm": float(last_logits.norm().item()),
        "logits_fp32_sha256": logits_sha,
    }


def verify_causal_fork_swap_qwen(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """JSON-RPC entrypoint wrapping `run_bidirectional_donor_swap_verification` on `engine.model`."""
    bank = req.get("bank", "Base")
    engine._mount_bank(bank)
    stop_ids = _resolve_stop_ids(engine, req.get("stop_token_ids"))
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
        seed=int(req.get("seed", 20261126)),
        alpha=float(req.get("alpha", 1.0)),
    )
