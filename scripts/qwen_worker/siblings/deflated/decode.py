"""Shared-prefix prefill, stem interventions and continuation decoding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from worker_common.sampling import QwenSamplingVocabulary
from .. import deflated as _pkg
from .request import _SiblingPlan


@dataclass(frozen=True, slots=True)
class _LaneObservations:
    shared_prefix_ids: list[int]
    stem_token_counts: list[int]
    rank_valid_mask: list[bool]
    q_sibling_cols: list[torch.Tensor]
    lane_emitted: list[list[int]]
    lane_raw_stop: list[int | None]
    lane_prompt_end_state: list[torch.Tensor | None]
    lane_post_eos_state: list[torch.Tensor | None]
    lane_consumed_states: list[list[torch.Tensor]]
    lane_prompt_end_layers: list[dict[str, dict[str, list[float]]]]
    lane_post_eos_layers: list[dict[str, dict[str, list[float]]]]
    lane_consumed_layers: list[list[dict[str, dict[str, list[float]]]]]


def _decode_siblings(engine: Any, plan: _SiblingPlan) -> _LaneObservations:
    vocabulary = QwenSamplingVocabulary.from_tokenizer(engine.tokenizer)
    saved_rope = engine._read_model_rope_deltas()
    try:
        engine._write_model_rope_deltas(None)
        shared_prefix_ids = plan.prompt_ids[:-1]
        last_prompt_tid = plan.prompt_ids[-1]
        shared_prefix_pkv = None
        shared_prefix_rope = None
        if shared_prefix_ids:
            engine._mount_bank(plan.prefill_bank)
            with _pkg.torch.no_grad():
                pre_out = engine.model(
                    input_ids=_pkg.torch.tensor([shared_prefix_ids], dtype=_pkg.torch.long, device=plan.dev),
                    past_key_values=None,
                    use_cache=True,
                    logits_to_keep=1,
                )
            shared_prefix_pkv = pre_out.past_key_values
            shared_prefix_rope = engine._read_model_rope_deltas()

        engine._mount_bank(plan.decode_bank)

        q_running = plan.q_prior.clone()
        q_sham_running = (
            _pkg.sample_sham_orthonormal_basis(
                plan.d_model,
                int(plan.q_prior.shape[1]),
                seed_base=plan.seed_base,
                lane_idx=-1,
                keep_mask=plan.keep_mask,
                device=plan.dev,
            )
            if plan.arm == _pkg.DiscoveryArm.SHAM_DEFLATE.value and int(plan.q_prior.shape[1]) > 0
            else _pkg.torch.empty((plan.d_model, 0), dtype=_pkg.torch.float64, device=plan.dev)
        )
        sham_cand_pool = (
            _pkg.sample_sham_orthonormal_basis(
                plan.d_model,
                plan.k_siblings,
                seed_base=plan.seed_base,
                lane_idx=0,
                keep_mask=plan.keep_mask,
                device=plan.dev,
            )
            if plan.arm == _pkg.DiscoveryArm.SHAM_DEFLATE.value
            else _pkg.torch.empty((plan.d_model, 0), dtype=_pkg.torch.float64, device=plan.dev)
        )
        q_sibling_cols: list[torch.Tensor] = []
        rank_valid_mask: list[bool] = []
        stem_token_counts: list[int] = [0 for _ in range(plan.total_lanes)]

        lane_pkvs: list[Any] = [None for _ in range(plan.total_lanes)]
        lane_ropes: list[Any] = [None for _ in range(plan.total_lanes)]
        lane_cur_logits: list[torch.Tensor | None] = [None for _ in range(plan.total_lanes)]
        lane_emitted: list[list[int]] = [[] for _ in range(plan.total_lanes)]
        lane_raw_stop: list[int | None] = [None for _ in range(plan.total_lanes)]
        lane_done: list[bool] = [False for _ in range(plan.total_lanes)]
        lane_prompt_end_state: list[torch.Tensor | None] = [None for _ in range(plan.total_lanes)]
        lane_consumed_states: list[list[torch.Tensor]] = [[] for _ in range(plan.total_lanes)]
        lane_post_eos_state: list[torch.Tensor | None] = [None for _ in range(plan.total_lanes)]

        lane_prompt_end_layers: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(plan.total_lanes)]
        lane_consumed_layers: list[list[dict[str, dict[str, list[float]]]]] = [[] for _ in range(plan.total_lanes)]
        lane_post_eos_layers: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(plan.total_lanes)]

        generators: list[torch.Generator] = []
        for idx in range(plan.total_lanes):
            if plan.lane_is_ref[idx]:
                s_val = _pkg.derive_lane_seed(plan.seed_base, -1)
            else:
                sib_k = idx - (1 if plan.include_unperturbed_ref else 0)
                s_val = _pkg.derive_lane_seed(plan.seed_base, sib_k)
            g = _pkg.torch.Generator(device="cpu")
            g.manual_seed(s_val)
            generators.append(g)

        layer_mod = plan.layers[plan.site_layer]

        # ── Stage A: Per-Lane Last-Prompt-Token Forward + Half-Open Stem Harvesting `[stem_lo, stem_hi)` ──
        eff_stage_a_steps = min(plan.stem_hi, plan.max_new_tokens)
        for idx in range(plan.total_lanes):
            is_ref = plan.lane_is_ref[idx]
            sib_k = idx - (1 if plan.include_unperturbed_ref else 0)
            pkv_k = _pkg._clone_past_key_values(shared_prefix_pkv)
            rope_k = _pkg._clone_past_key_values(shared_prefix_rope)
            engine._write_model_rope_deltas(rope_k)

            if is_ref:
                basis_k = _pkg.torch.empty((plan.d_model, 0), dtype=_pkg.torch.float64, device=plan.dev)
                eff_gamma = 0.0
            elif plan.arm == _pkg.DiscoveryArm.DEFLATED.value:
                basis_k = q_running
                eff_gamma = plan.gamma
            elif plan.arm == _pkg.DiscoveryArm.SHAM_DEFLATE.value:
                basis_k = q_sham_running
                eff_gamma = plan.gamma
            else:
                basis_k = _pkg.torch.empty((plan.d_model, 0), dtype=_pkg.torch.float64, device=plan.dev)
                eff_gamma = plan.gamma

            stem_z_accum = _pkg.torch.zeros((plan.d_model,), dtype=_pkg.torch.float64, device=plan.dev)
            stem_z_steps = 0
            last_captured_vec: list[torch.Tensor] = []
            step_box = [0]

            def _make_stage_a_transform(s_box: list[int], q_b: torch.Tensor, g_val: float) -> Any:
                def _transform(t: torch.Tensor) -> torch.Tensor:
                    cur_step = s_box[0]
                    in_window = plan.stem_lo <= cur_step < plan.stem_hi
                    if in_window and int(q_b.shape[1]) > 0 and g_val > 0.0:
                        tc = t.clone()
                        tc[:, -1, :] = _pkg.project_whitened_deflation(
                            tc[:, -1, :],
                            plan.mu_bg,
                            q_b,
                            gamma=g_val,
                            sigma_inv_sqrt=plan.sigma_inv_sqrt,
                            sigma_sqrt=plan.sigma_sqrt,
                            sigma_inv_is_identity=plan.sigma_inv_is_identity,
                            keep_mask=plan.keep_mask,
                        )
                    else:
                        tc = t
                    row_post = tc[0, -1, :].detach()
                    last_captured_vec.clear()
                    last_captured_vec.append(row_post.float().cpu())
                    if in_window:
                        _, z_unit, z_ok = _pkg.whiten_retained_vector(
                            row_post,
                            plan.mu_bg,
                            plan.sigma_inv_sqrt,
                            sigma_inv_is_identity=plan.sigma_inv_is_identity,
                            keep_mask=plan.keep_mask,
                            carrier_spike_rms_clip=plan.spike_clip,
                        )
                        if bool(z_ok.item()):
                            nonlocal stem_z_accum, stem_z_steps
                            stem_z_accum = stem_z_accum + z_unit
                            stem_z_steps += 1
                    return tc

                return _transform

            cap_sink_a: dict[int, dict[str, torch.Tensor]] = {}
            cap_handles_a = _pkg._register_multi_layer_capture_hooks(
                plan.layers, plan.capture_layers, plan.capture_residual, cap_sink_a,
                capture_block_output=plan.capture_residual,
            )
            try:
                h_handle = _pkg._register_site_hook(
                    layer_mod, plan.hook_point, _make_stage_a_transform(step_box, basis_k, eff_gamma)
                )
            except BaseException:
                for ch in cap_handles_a:
                    ch.remove()
                raise
            try:
                with _pkg.torch.no_grad():
                    out0 = engine.model(
                        input_ids=_pkg.torch.tensor([[last_prompt_tid]], dtype=_pkg.torch.long, device=plan.dev),
                        past_key_values=pkv_k,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    pkv_k = out0.past_key_values
                    logits_k = out0.logits[0, -1].detach().float().clone()
                    lane_prompt_end_state[idx] = last_captured_vec[-1]
                    if plan.capture_layers:
                        lane_prompt_end_layers[idx] = _pkg._extract_batch_row_layer_map(cap_sink_a, 0)

                    for s_i in range(eff_stage_a_steps):
                        nxt_tid = _pkg._sample_with_generator(
                            logits_k,
                            vocabulary=vocabulary,
                            temperature=plan.temperature,
                            top_p=plan.top_p,
                            min_p=plan.min_p,
                            generator=generators[idx],
                        )
                        lane_emitted[idx].append(nxt_tid)
                        if nxt_tid in plan.stop_set:
                            lane_raw_stop[idx] = nxt_tid
                            lane_done[idx] = True
                            break
                        if plan.stem_lo <= s_i < plan.stem_hi:
                            stem_token_counts[idx] += 1
                        step_box[0] = s_i + 1
                        if s_i + 1 < plan.max_new_tokens:
                            cap_sink_a.clear()
                            out_s = engine.model(
                                input_ids=_pkg.torch.tensor([[nxt_tid]], dtype=_pkg.torch.long, device=plan.dev),
                                past_key_values=pkv_k,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            pkv_k = out_s.past_key_values
                            logits_k = out_s.logits[0, -1].detach().float().clone()
                            lane_consumed_states[idx].append(last_captured_vec[-1])
                            if plan.capture_layers:
                                lane_consumed_layers[idx].append(_pkg._extract_batch_row_layer_map(cap_sink_a, 0))
            finally:
                for ch in cap_handles_a:
                    ch.remove()
                h_handle.remove()

            lane_pkvs[idx] = pkv_k
            lane_ropes[idx] = engine._read_model_rope_deltas()
            lane_cur_logits[idx] = logits_k

            if not is_ref:
                if plan.arm == _pkg.DiscoveryArm.SHAM_DEFLATE.value:
                    if plan.explicit_rank_mask is not None:
                        want_rank = bool(plan.explicit_rank_mask[sib_k])
                    else:
                        if stem_z_steps > 0:
                            cand_norm = float(_pkg.torch.linalg.vector_norm(stem_z_accum).item())
                            cand_unit = stem_z_accum / max(cand_norm, 1e-12)
                        else:
                            cand_unit = _pkg.torch.zeros((plan.d_model,), dtype=_pkg.torch.float64, device=plan.dev)
                        q_probe, want_rank = _pkg.cgs2_append_column(
                            q_running,
                            cand_unit,
                            keep_mask=plan.keep_mask,
                            rank_tol=plan.rank_tol,
                            check_residual_on_host=True,
                        )
                        if want_rank:
                            q_running = q_probe
                    if want_rank and sib_k < int(sham_cand_pool.shape[1]):
                        q_sham_next, sham_ok = _pkg.cgs2_append_column(
                            q_sham_running,
                            sham_cand_pool[:, sib_k],
                            keep_mask=plan.keep_mask,
                            rank_tol=plan.rank_tol,
                            check_residual_on_host=True,
                        )
                        is_valid = sham_ok
                        if sham_ok:
                            q_sham_running = q_sham_next
                            q_sibling_cols.append(q_sham_running[:, -1])
                        else:
                            q_sibling_cols.append(_pkg.torch.zeros((plan.d_model,), dtype=_pkg.torch.float64, device=plan.dev))
                    else:
                        is_valid = False
                        q_sibling_cols.append(_pkg.torch.zeros((plan.d_model,), dtype=_pkg.torch.float64, device=plan.dev))
                    rank_valid_mask.append(is_valid)
                else:
                    if stem_z_steps > 0:
                        cand_norm = float(_pkg.torch.linalg.vector_norm(stem_z_accum).item())
                        cand_unit = stem_z_accum / max(cand_norm, 1e-12)
                    else:
                        cand_unit = _pkg.torch.zeros((plan.d_model,), dtype=_pkg.torch.float64, device=plan.dev)
                    if plan.explicit_rank_mask is not None and not bool(plan.explicit_rank_mask[sib_k]):
                        is_valid = False
                        q_next = q_running
                    else:
                        q_next, is_valid = _pkg.cgs2_append_column(
                            q_running,
                            cand_unit,
                            keep_mask=plan.keep_mask,
                            rank_tol=plan.rank_tol,
                            check_residual_on_host=True,
                        )
                    rank_valid_mask.append(is_valid)
                    if is_valid:
                        q_running = q_next
                        q_sibling_cols.append(q_running[:, -1])
                    else:
                        q_sibling_cols.append(_pkg.torch.zeros((plan.d_model,), dtype=_pkg.torch.float64, device=plan.dev))

        # ── Stage B: Remaining Continuation `[eff_stage_a_steps .. max_new_tokens)` (Intervention OFF) ──
        surviving = [
            idx for idx in range(plan.total_lanes) if not lane_done[idx] and len(lane_emitted[idx]) < plan.max_new_tokens
        ]
        if surviving:
            use_batched_gqa = (
                plan.execution_mode == "batched"
                and len(surviving) > 1
                and _pkg._can_stack_pure_gqa_dynamic_caches([lane_pkvs[idx] for idx in surviving])
            )
            if use_batched_gqa:
                active_lanes = list(surviving)
                batched_pkv = _pkg._stack_pure_gqa_dynamic_caches([lane_pkvs[idx] for idx in active_lanes])
                engine._write_model_rope_deltas(None)
                cap_batch_box: list[torch.Tensor] = []
                cap_sink_b: dict[int, dict[str, torch.Tensor]] = {}

                def _batch_read_only(t: torch.Tensor) -> torch.Tensor:
                    cap_batch_box.clear()
                    cap_batch_box.append(t[:, -1, :].detach().float().cpu())
                    return t

                cap_handles_b = _pkg._register_multi_layer_capture_hooks(
                    plan.layers, plan.capture_layers, plan.capture_residual, cap_sink_b,
                    capture_block_output=plan.capture_residual,
                )
                try:
                    bh = _pkg._register_site_hook(layer_mod, plan.hook_point, _batch_read_only)
                except BaseException:
                    for ch in cap_handles_b:
                        ch.remove()
                    raise
                try:
                    with _pkg.torch.no_grad():
                        for step_b in range(eff_stage_a_steps, plan.max_new_tokens):
                            still_running_local: list[int] = []
                            next_running_lanes: list[int] = []
                            fwd_tokens: list[int] = []
                            for loc_i, idx in enumerate(active_lanes):
                                assert lane_cur_logits[idx] is not None
                                nxt_tid = _pkg._sample_with_generator(
                                    lane_cur_logits[idx],  # type: ignore[arg-type]
                                    vocabulary=vocabulary,
                                    temperature=plan.temperature,
                                    top_p=plan.top_p,
                                    min_p=plan.min_p,
                                    generator=generators[idx],
                                )
                                lane_emitted[idx].append(nxt_tid)
                                if nxt_tid in plan.stop_set:
                                    lane_raw_stop[idx] = nxt_tid
                                    lane_done[idx] = True
                                elif step_b + 1 < plan.max_new_tokens:
                                    still_running_local.append(loc_i)
                                    next_running_lanes.append(idx)
                                    fwd_tokens.append(nxt_tid)
                            if not fwd_tokens:
                                break
                            if len(still_running_local) < len(active_lanes):
                                batched_pkv = _pkg._slice_pure_gqa_dynamic_cache_rows(batched_pkv, still_running_local)
                            active_lanes = next_running_lanes
                            inp_b = _pkg.torch.tensor([[t] for t in fwd_tokens], dtype=_pkg.torch.long, device=plan.dev)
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
                                if plan.capture_layers:
                                    lane_consumed_layers[idx].append(
                                        _pkg._extract_batch_row_layer_map(cap_sink_b, new_i)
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

                cap_handles_s = _pkg._register_multi_layer_capture_hooks(
                    plan.layers, plan.capture_layers, plan.capture_residual, cap_sink_s,
                    capture_block_output=plan.capture_residual,
                )
                try:
                    sh = _pkg._register_site_hook(layer_mod, plan.hook_point, _single_read_only)
                except BaseException:
                    for ch in cap_handles_s:
                        ch.remove()
                    raise
                try:
                    with _pkg.torch.no_grad():
                        for idx in surviving:
                            pkv_k = lane_pkvs[idx]
                            engine._write_model_rope_deltas(lane_ropes[idx])
                            logits_k = lane_cur_logits[idx]
                            assert logits_k is not None
                            for step_b in range(eff_stage_a_steps, plan.max_new_tokens):
                                nxt_tid = _pkg._sample_with_generator(
                                    logits_k,
                                    vocabulary=vocabulary,
                                    temperature=plan.temperature,
                                    top_p=plan.top_p,
                                    min_p=plan.min_p,
                                    generator=generators[idx],
                                )
                                lane_emitted[idx].append(nxt_tid)
                                if nxt_tid in plan.stop_set:
                                    lane_raw_stop[idx] = nxt_tid
                                    lane_done[idx] = True
                                    break
                                if step_b + 1 < plan.max_new_tokens:
                                    cap_sink_s.clear()
                                    out_s = engine.model(
                                        input_ids=_pkg.torch.tensor([[nxt_tid]], dtype=_pkg.torch.long, device=plan.dev),
                                        past_key_values=pkv_k,
                                        use_cache=True,
                                        logits_to_keep=1,
                                    )
                                    pkv_k = out_s.past_key_values
                                    logits_k = out_s.logits[0, -1].detach().float().clone()
                                    lane_consumed_states[idx].append(cap_single_box[-1])
                                    if plan.capture_layers:
                                        lane_consumed_layers[idx].append(
                                            _pkg._extract_batch_row_layer_map(cap_sink_s, 0)
                                        )
                            lane_pkvs[idx] = pkv_k
                            lane_ropes[idx] = engine._read_model_rope_deltas()
                            lane_cur_logits[idx] = logits_k
                finally:
                    for ch in cap_handles_s:
                        ch.remove()
                    sh.remove()

        # Optional post-consumption EOS final forward capture:
        if plan.capture_post_eos:
            eos_box: list[torch.Tensor] = []
            cap_sink_eos: dict[int, dict[str, torch.Tensor]] = {}

            def _eos_read_only(t: torch.Tensor) -> torch.Tensor:
                eos_box.clear()
                eos_box.append(t[0, -1, :].detach().float().cpu())
                return t

            cap_handles_eos = _pkg._register_multi_layer_capture_hooks(
                plan.layers, plan.capture_layers, plan.capture_residual, cap_sink_eos,
                capture_block_output=plan.capture_residual,
            )
            try:
                eh = _pkg._register_site_hook(layer_mod, plan.hook_point, _eos_read_only)
            except BaseException:
                for ch in cap_handles_eos:
                    ch.remove()
                raise
            try:
                with _pkg.torch.no_grad():
                    for idx in range(plan.total_lanes):
                        if lane_raw_stop[idx] is not None:
                            full_seq = plan.prompt_ids + lane_emitted[idx]
                            engine._write_model_rope_deltas(None)
                            cap_sink_eos.clear()
                            _ = engine.model(
                                input_ids=_pkg.torch.tensor([full_seq], dtype=_pkg.torch.long, device=plan.dev),
                                use_cache=False,
                                logits_to_keep=1,
                            )
                            lane_post_eos_state[idx] = eos_box[-1]
                            if plan.capture_layers:
                                lane_post_eos_layers[idx] = _pkg._extract_batch_row_layer_map(cap_sink_eos, 0)
            finally:
                for ch in cap_handles_eos:
                    ch.remove()
                eh.remove()

    finally:
        engine._write_model_rope_deltas(saved_rope)

    return _LaneObservations(
        shared_prefix_ids=shared_prefix_ids,
        stem_token_counts=stem_token_counts,
        rank_valid_mask=rank_valid_mask,
        q_sibling_cols=q_sibling_cols,
        lane_emitted=lane_emitted,
        lane_raw_stop=lane_raw_stop,
        lane_prompt_end_state=lane_prompt_end_state,
        lane_post_eos_state=lane_post_eos_state,
        lane_consumed_states=lane_consumed_states,
        lane_prompt_end_layers=lane_prompt_end_layers,
        lane_post_eos_layers=lane_post_eos_layers,
        lane_consumed_layers=lane_consumed_layers,
    )
