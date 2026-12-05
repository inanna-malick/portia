"""Encode lane trajectories, divergence records, pin-subspace telemetry, and optional safetensors artifacts."""
from __future__ import annotations

from typing import Any
import hashlib
import struct
import torch

from .. import deflated as _pkg
from .request import _SiblingPlan
from .decode import _LaneObservations


def _siblings_reply(
    engine: Any, req: dict[str, Any], plan: _SiblingPlan, lanes: _LaneObservations,
) -> dict[str, Any]:
    lane_trajs: list[_pkg.LaneTrajectoryCapture] = []
    qwen_siblings_wire: list[dict[str, Any]] = []
    for idx in range(plan.total_lanes):
        stop_r = (
            {"kind": "stop_delimiter"}
            if lanes.lane_stop_delimiter[idx]
            else _pkg.token_or_length_stop(lanes.lane_raw_stop[idx])
        )
        p_end = lanes.lane_prompt_end_state[idx]
        assert p_end is not None
        traj = _pkg.LaneTrajectoryCapture(
            lane_idx=idx,
            emitted_token_ids=tuple(lanes.lane_emitted[idx]),
            stop_reason=stop_r,  # type: ignore[arg-type]
            prompt_end_state=p_end,
            consumed_step_states=tuple(lanes.lane_consumed_states[idx]),
            post_eos_state=lanes.lane_post_eos_state[idx],
        )
        lane_trajs.append(traj)
        content_ids = (
            lanes.lane_emitted[idx][:-1]
            if lanes.lane_raw_stop[idx] is not None and lanes.lane_emitted[idx]
            else lanes.lane_emitted[idx]
        )
        lane_entry: dict[str, Any] = {
            "lane_index": idx,
            "emitted_token_ids": list(lanes.lane_emitted[idx]),
            "text": engine._decode_token_ids(content_ids),
            "stop_reason": stop_r,
            "stem_token_count": lanes.stem_token_counts[idx],
        }
        if plan.lane_is_ref[idx]:
            lane_entry["is_unperturbed_reference"] = True
        if idx < len(lanes.persisted_kv_slots) and lanes.persisted_kv_slots[idx] is not None:
            lane_entry["persisted_kv_slot"] = lanes.persisted_kv_slots[idx]
        qwen_siblings_wire.append(lane_entry)

    valid_q_cols = [col for col, ok in zip(lanes.q_sibling_cols, lanes.rank_valid_mask, strict=True) if ok]
    basis_rank = len(valid_q_cols)
    max_pw_cos = 0.0
    if len(valid_q_cols) >= 2:
        q_mat_valid = _pkg.torch.stack(valid_q_cols, dim=1)
        gram = (q_mat_valid.T @ q_mat_valid).abs()
        gram.fill_diagonal_(0.0)
        max_pw_cos = float(gram.max().item())

    pin_rank = int(lanes.pin_q.shape[1])
    max_pin_cos = 0.0
    if pin_rank > 0 and valid_q_cols:
        q_mat_for_pin = _pkg.torch.stack(valid_q_cols, dim=1)
        max_pin_cos = float((lanes.pin_q.T @ q_mat_for_pin).abs().max().item())

    padded_basis_rows = (
        _pkg.torch.stack(lanes.q_sibling_cols, dim=0)
        if lanes.q_sibling_cols
        else _pkg.torch.empty((0, plan.d_model), dtype=_pkg.torch.float64, device=plan.dev)
    )

    basis_out_raw = req.get("basis_safetensors_out")
    emit_basis_blob = bool(req.get("emit_basis_blob", False))
    basis_out_path: str | None = None
    basis_sha256: str | None = None
    basis_blob_sha256: str | None = None
    if (basis_out_raw is not None and str(basis_out_raw).strip()) or emit_basis_blob:
        hello_fam = str(((getattr(engine, "runtime_provenance", {}) or {}).get("measured_hello") or {}).get("canonical_model_family", ""))
        full_p = lanes.full_prefix_ids
        replay_metadata = {
            "canonical_model_family": hello_fam,
            "site": str(plan.site_layer),
            "hook_point": plan.hook_point,
            "arm": plan.arm,
            "stem_lo": str(plan.stem_lo),
            "stem_hi": str(plan.stem_hi),
            "prompt_tokens_sha256": hashlib.sha256(struct.pack(f"<{len(full_p)}I", *full_p)).hexdigest(),
            "pin_subspace_rank": str(pin_rank),
            "unit_deflation": str(
                plan.arm == "deflated" and plan.gamma == 1.0 and
                not (req.get("whitener_ref") or req.get("whitener_spec"))
            ).lower(),
        }
        if basis_out_raw is not None and str(basis_out_raw).strip():
            b_path = _pkg.Path(str(basis_out_raw).strip()).resolve()
            _, basis_sha256 = _pkg.save_deflation_safetensors_with_metadata(
                b_path,
                padded_basis_rows,
                d_model=plan.d_model,
                mu_bg=plan.mu_bg if not bool((plan.mu_bg == 0.0).all().item()) else None,
                sigma_inv_sqrt=plan.sigma_inv_sqrt,
                sigma_sqrt=plan.sigma_sqrt,
                rank_valid_mask=lanes.rank_valid_mask,
                retained_mask=plan.keep_mask,
                dtype=torch.float64,
                metadata=replay_metadata,
            )
            basis_out_path = str(b_path)
            if emit_basis_blob and getattr(engine, "blob_store", None) is not None:
                basis_blob_sha256, _ = engine.blob_store.put_bytes(b_path.read_bytes())
        elif emit_basis_blob:
            blob_store = getattr(engine, "blob_store", None)
            if blob_store is None:
                raise RuntimeError("emit_basis_blob requires an active BlobStore on engine")
            with _pkg.tempfile.TemporaryDirectory() as tmp_dir:
                tmp_b = _pkg.Path(tmp_dir) / "basis.safetensors"
                _, basis_sha256 = _pkg.save_deflation_safetensors_with_metadata(
                    tmp_b,
                    padded_basis_rows,
                    d_model=plan.d_model,
                    mu_bg=plan.mu_bg if not bool((plan.mu_bg == 0.0).all().item()) else None,
                    sigma_inv_sqrt=plan.sigma_inv_sqrt,
                    sigma_sqrt=plan.sigma_sqrt,
                    rank_valid_mask=lanes.rank_valid_mask,
                    retained_mask=plan.keep_mask,
                    dtype=torch.float64,
                    metadata=replay_metadata,
                )
                basis_blob_sha256, _ = blob_store.put_bytes(tmp_b.read_bytes())

    sidecar_out_raw = (
        plan.q_turn.get("sidecar_safetensors_out")
        or req.get("sidecar_safetensors_out")
        or req.get("sidecar_captures_out")
    )
    emit_sidecar_blob = bool(plan.q_turn.get("emit_sidecar_blob", req.get("emit_sidecar_blob", False)))
    want_sidecar = (sidecar_out_raw is not None and str(sidecar_out_raw).strip() != "") or emit_sidecar_blob

    def _lane_layer_map_before_k(lane_i: int, k_idx: int) -> dict[str, dict[str, list[float]]]:
        if not plan.capture_layers:
            return {}
        if k_idx <= 0:
            return lanes.lane_prompt_end_layers[lane_i]
        step_i = k_idx - 1
        if step_i < len(lanes.lane_consumed_layers[lane_i]):
            return lanes.lane_consumed_layers[lane_i][step_i]
        if lanes.lane_post_eos_layers[lane_i] and step_i == len(lanes.lane_consumed_layers[lane_i]):
            return lanes.lane_post_eos_layers[lane_i]
        raise ValueError(
            f"Missing captured hook activation at k_idx={k_idx} (step_i={step_i}) on lane {lane_i} "
            f"(captured_steps={len(lanes.lane_consumed_layers[lane_i])})"
        )

    def _lane_mean_feature_by_layer_from(lane_i: int, k_div: int, suffix_nonempty: bool) -> dict[str, list[float]]:
        if not suffix_nonempty or not plan.capture_layers:
            return {}
        steps = list(lanes.lane_consumed_layers[lane_i][k_div:])
        if lanes.lane_post_eos_layers[lane_i] and len(lanes.lane_emitted[lane_i]) > k_div:
            steps.append(lanes.lane_post_eos_layers[lane_i])
        if not steps:
            return {}
        means: dict[str, list[float]] = {}
        for lid in plan.capture_layers:
            lk = str(lid)
            vecs = [st[lk]["pre_mlp"] for st in steps if lk in st]
            if vecs:
                t_mat = _pkg.torch.tensor(vecs, dtype=_pkg.torch.float64)
                means[lk] = [float(x) for x in t_mat.mean(dim=0).tolist()]
        return means

    total_prompt_len = len(lanes.full_prefix_ids)

    def _build_branch_span_wire(
        lane_i: int,
        k_div: int,
        suffix_tokens: tuple[int, ...],
        mean_row_idx: int | None,
    ) -> dict[str, Any]:
        toks_full = lane_trajs[lane_i].emitted_token_ids
        suf_list = [int(t) for t in suffix_tokens]
        abs_positions = list(range(total_prompt_len + k_div, total_prompt_len + len(toks_full)))
        span_wire: dict[str, Any] = {
            "lane_index": lane_i,
            "start_emitted_offset": k_div,
            "token_ids": suf_list,
            "stop_reason": lane_trajs[lane_i].stop_reason,
        }
        if abs_positions:
            span_wire["absolute_positions"] = abs_positions
        if not want_sidecar:
            mean_by_layer = _lane_mean_feature_by_layer_from(lane_i, k_div, bool(suf_list))
            if mean_by_layer:
                span_wire["mean_feature_by_layer"] = mean_by_layer
            if plan.capture_post_eos and lanes.lane_post_eos_layers[lane_i]:
                span_wire["post_eos_final_layers"] = lanes.lane_post_eos_layers[lane_i]
        if want_sidecar and mean_row_idx is not None:
            span_wire["sidecar_row_range"] = [int(mean_row_idx), int(mean_row_idx) + 1]
        return span_wire

    pre_rows: list[torch.Tensor] = []
    post_mean_rows: list[torch.Tensor] = []
    pair_pos_rows: list[torch.Tensor] = []
    pair_neg_rows: list[torch.Tensor] = []
    extra_sidecar_layers = [lid for lid in plan.capture_layers if lid != plan.site_layer]
    extra_pre_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    extra_post_mean_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    extra_pair_pos_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    extra_pair_neg_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in extra_sidecar_layers}
    residual_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in plan.capture_layers}
    block_output_rows: dict[int, list[torch.Tensor]] = {lid: [] for lid in plan.capture_layers}
    pairwise_wire: list[dict[str, Any]] = []
    for a_i in range(plan.total_lanes):
        for b_i in range(a_i + 1, plan.total_lanes):
            rec = _pkg.compute_pairwise_divergence_record(lane_trajs[a_i], lane_trajs[b_i])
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

            if want_sidecar and plan.capture_residual:
                for lane in (a_i, b_i):
                    at_cursor = _lane_layer_map_before_k(lane, lcp)
                    for lid in plan.capture_layers:
                        residual_rows[lid].append(_pkg.torch.tensor(at_cursor[str(lid)]["residual"], dtype=_pkg.torch.float32))
                        block_output_rows[lid].append(_pkg.torch.tensor(at_cursor[str(lid)]["post_mlp_residual"], dtype=_pkg.torch.float32))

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
                        extra_pre_rows[lid].append(_pkg.torch.tensor(layers_a_sc[lk]["pre_mlp"], dtype=_pkg.torch.float32))
                        extra_pre_rows[lid].append(_pkg.torch.tensor(layers_b_sc[lk]["pre_mlp"], dtype=_pkg.torch.float32))
                    ma_l = means_a_sc.get(lk)
                    mb_l = means_b_sc.get(lk)
                    if ma_l is not None:
                        extra_post_mean_rows[lid].append(_pkg.torch.tensor(ma_l, dtype=_pkg.torch.float32))
                    if mb_l is not None:
                        extra_post_mean_rows[lid].append(_pkg.torch.tensor(mb_l, dtype=_pkg.torch.float32))
                    if ma_l is not None and mb_l is not None:
                        extra_pair_pos_rows[lid].append(_pkg.torch.tensor(ma_l, dtype=_pkg.torch.float32))
                        extra_pair_neg_rows[lid].append(_pkg.torch.tensor(mb_l, dtype=_pkg.torch.float32))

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
                return _pkg.torch.stack(rows, dim=0).to(dtype=_pkg.torch.float32).contiguous()
            return _pkg.torch.empty((0, plan.d_model), dtype=_pkg.torch.float32)

        sc_tensors: dict[str, torch.Tensor] = {
            f"prompt_end.{plan.site_layer}": _pkg.torch.stack(
                [t.prompt_end_state for t in lane_trajs], dim=0
            ).to(dtype=_pkg.torch.float32).contiguous(),
        }
        ref_indices = [idx for idx, is_r in enumerate(plan.lane_is_ref) if is_r]
        if ref_indices:
            r0 = ref_indices[0]
            ref_stem_rows = [
                lane_trajs[r0].prompt_end_state,
                *lanes.lane_consumed_states[r0][: lanes.stem_token_counts[r0]],
            ]
            sc_tensors[f"ref_stem.{plan.site_layer}"] = _pack_rows_f32(ref_stem_rows)
        if plan.capture_residual:
            for lid in plan.capture_layers:
                sc_tensors[f"prompt_end_residual.{lid}"] = _pack_rows_f32([
                    _pkg.torch.tensor(snapshot[str(lid)]["residual"], dtype=_pkg.torch.float32)
                    for snapshot in lanes.lane_prompt_end_layers
                ])
                sc_tensors[f"prompt_end_post_mlp_residual.{lid}"] = _pack_rows_f32([
                    _pkg.torch.tensor(snapshot[str(lid)]["post_mlp_residual"], dtype=_pkg.torch.float32)
                    for snapshot in lanes.lane_prompt_end_layers
                ])
                if residual_rows[lid]:
                    sc_tensors[f"pre_divergence_residual.{lid}"] = _pack_rows_f32(residual_rows[lid])
                    sc_tensors[f"pre_divergence_post_mlp_residual.{lid}"] = _pack_rows_f32(block_output_rows[lid])
        if pre_rows:
            sc_tensors[f"pre_divergence.{plan.site_layer}"] = _pack_rows_f32(pre_rows)
        if post_mean_rows:
            sc_tensors[f"post_divergence_mean.{plan.site_layer}"] = _pack_rows_f32(post_mean_rows)
        if pair_pos_rows:
            sc_tensors[f"sibling_pairs.post_pos_mean.{plan.site_layer}"] = _pack_rows_f32(pair_pos_rows)
        if pair_neg_rows:
            sc_tensors[f"sibling_pairs.post_neg_mean.{plan.site_layer}"] = _pack_rows_f32(pair_neg_rows)
        for lid in extra_sidecar_layers:
            lk = str(lid)
            pe_extra = [
                _pkg.torch.tensor(lanes.lane_prompt_end_layers[i][lk]["pre_mlp"], dtype=_pkg.torch.float32)
                for i in range(plan.total_lanes)
                if lk in lanes.lane_prompt_end_layers[i]
            ]
            if pe_extra:
                sc_tensors[f"prompt_end.{lid}"] = _pack_rows_f32(pe_extra)
            if ref_indices and lk in lanes.lane_prompt_end_layers[ref_indices[0]]:
                r0 = ref_indices[0]
                ref_extra = [
                    _pkg.torch.tensor(lanes.lane_prompt_end_layers[r0][lk]["pre_mlp"], dtype=_pkg.torch.float32),
                    *[
                        _pkg.torch.tensor(st[lk]["pre_mlp"], dtype=_pkg.torch.float32)
                        for st in lanes.lane_consumed_layers[r0][: lanes.stem_token_counts[r0]]
                        if lk in st
                    ],
                ]
                sc_tensors[f"ref_stem.{lid}"] = _pack_rows_f32(ref_extra)
            if extra_pre_rows[lid]:
                sc_tensors[f"pre_divergence.{lid}"] = _pack_rows_f32(extra_pre_rows[lid])
            if extra_post_mean_rows[lid]:
                sc_tensors[f"post_divergence_mean.{lid}"] = _pack_rows_f32(extra_post_mean_rows[lid])
            if extra_pair_pos_rows[lid]:
                sc_tensors[f"sibling_pairs.post_pos_mean.{lid}"] = _pack_rows_f32(extra_pair_pos_rows[lid])
            if extra_pair_neg_rows[lid]:
                sc_tensors[f"sibling_pairs.post_neg_mean.{lid}"] = _pack_rows_f32(extra_pair_neg_rows[lid])
        if sidecar_out_raw is not None and str(sidecar_out_raw).strip():
            sc_path = _pkg.Path(str(sidecar_out_raw).strip()).resolve()
            sc_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_sc = sc_path.with_name(f".{sc_path.name}.{_pkg.os.getpid()}.{_pkg.threading.get_ident()}.tmp")
            save_file(sc_tensors, str(tmp_sc), metadata={"schema_version": "portia-qwen-siblings-sidecar-v1"})
            _pkg.os.replace(tmp_sc, sc_path)
            sc_bytes = sc_path.read_bytes()
            sidecar_out_path = str(sc_path)
            sidecar_sha256 = _pkg.hashlib.sha256(sc_bytes).hexdigest()
            if emit_sidecar_blob and getattr(engine, "blob_store", None) is not None:
                sidecar_blob_sha256, _ = engine.blob_store.put_bytes(sc_bytes)
        elif emit_sidecar_blob:
            blob_store = getattr(engine, "blob_store", None)
            if blob_store is None:
                raise RuntimeError("emit_sidecar_blob requires an active BlobStore on engine")
            with _pkg.tempfile.TemporaryDirectory() as tmp_dir:
                tmp_sc = _pkg.Path(tmp_dir) / "sidecar.safetensors"
                save_file(sc_tensors, str(tmp_sc), metadata={"schema_version": "portia-qwen-siblings-sidecar-v1"})
                sc_bytes = tmp_sc.read_bytes()
                sidecar_sha256 = _pkg.hashlib.sha256(sc_bytes).hexdigest()
                sidecar_blob_sha256, _ = blob_store.put_bytes(sc_bytes)

    reply: dict[str, Any] = {
        "status": "generated_deflated_siblings",
        "qwen_siblings": qwen_siblings_wire,
        "rank_valid_mask": lanes.rank_valid_mask,
        "basis_rank": basis_rank,
        "shared_prefix_seq_len": len(lanes.shared_prefix_ids),
        "max_pairwise_whitened_abs_cos": max_pw_cos,
    }
    if pin_rank > 0 or plan.explicit_pin_requested:
        reply["pin_subspace_rank"] = pin_rank
        reply["pin_token_indices"] = list(lanes.pin_token_indices)
        reply["max_pin_basis_abs_cos"] = max_pin_cos
    if any(s is not None for s in lanes.persisted_kv_slots):
        reply["persisted_kv_slots"] = list(lanes.persisted_kv_slots)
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
