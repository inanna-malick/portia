"""Qwen (`Qwen3` pure-GQA & `Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA`) whitened `CGS2` sibling
discovery (`Deflated@K`, `Random@K`, `ShamDeflate@K`) (`generate_deflated_siblings_qwen`)."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

import torch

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
    load_deflation_safetensors_cached,
    orthonormalize_rows_cgs2,
    project_whitened_deflation,
    sample_sham_orthonormal_basis,
    save_deflation_safetensors_with_metadata,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)

from .common import (
    MAX_QWEN_DEFLATED_SIBLINGS,
    MAX_QWEN_STEM_TOKENS,
    _can_stack_pure_gqa_dynamic_caches,
    _extract_batch_row_layer_map,
    _parse_intervention_site,
    _register_multi_layer_capture_hooks,
    _register_site_hook,
    _resolve_stop_ids,
    _sample_with_generator,
    _slice_pure_gqa_dynamic_cache_rows,
    _stack_pure_gqa_dynamic_caches,
    derive_lane_seed,
)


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
