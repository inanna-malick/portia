"""Reconstruct wire spans and publish sibling turn receipts."""
from __future__ import annotations

from .. import step_batcher as _pkg

from pathlib import Path
from typing import Any
from ..gpu_deflator import GpuVisit41DeflationStepper
from ..tml_native_bash import build_tml_native_bash_span_records, compute_tml_native_bash_coda_margin_and_map


def _build_option_c_span_records(
    *,
    open_thinking_envelope: bool,
    thinking_budget_forced: bool,
    resolved_role_bank: str,
    resolved_orient_bank: str,
    resolved_plan_bank: str,
    resolved_payload_bank: str,
    orient_token_ids: list[int],
    orient_thinking_md: str,
    gear: Any,
    plan_hdr_token_ids: list[int],
    plan_body_token_ids: list[int],
    plan_section_md: str | None,
    chosen_branch: Any,
    hud_token_ids: list[int],
    injected_hud: str | None,
    payload_token_ids: list[int],
    raw_payload: str,
    closed_with_end_msg: bool,
    tok_message_model: int,
    tok_content_thinking: int,
    tok_end_message: int,
    tok_model_end_sampling: int,
) -> list[dict[str, Any]]:
    """Construct canonical Option C `PenSpanRecord` dicts satisfying `InklingExoIsaProtocol::verify_pen_schedule`."""
    spans: list[dict[str, Any]] = []

    def _push_span(
        phase: str,
        pen: str,
        prod_bank: str | None,
        cons_bank: str,
        text: str,
        tids: list[int],
    ) -> None:
        spans.append(
            {
                "step_index": len(spans),
                "thinking_budget_forced": phase == "PostThinkingPrefill" and thinking_budget_forced,
                "phase": phase,
                "pen": pen,
                "producer_bank": prod_bank,
                "consumer_bank": cons_bank,
                "text": text,
                "token_ids": list(tids),
            }
        )

    if open_thinking_envelope:
        _push_span(
            "TurnOpenPrefill",
            "HarnessPen",
            None,
            resolved_role_bank,
            "<|message_model|><|content_thinking|>",
            [tok_message_model, tok_content_thinking],
        )
        if orient_token_ids:
            _push_span(
                "ThinkingBody",
                "PayloadPen",
                resolved_role_bank,
                resolved_role_bank,
                orient_thinking_md,
                orient_token_ids,
            )
        if plan_hdr_token_ids and gear is not None:
            _push_span(
                "PostModePrefill",
                "HarnessPen",
                None,
                resolved_plan_bank,
                gear.section_header_markdown,
                plan_hdr_token_ids,
            )
        if plan_body_token_ids and plan_section_md is not None and gear is not None:
            plan_body_only = plan_section_md[len(gear.section_header_markdown) :]
            _push_span(
                "PlanBody",
                "PayloadPen",
                resolved_plan_bank,
                resolved_plan_bank,
                plan_body_only,
                plan_body_token_ids,
            )
        _push_span(
            "PostThinkingPrefill",
            "HarnessPen",
            None,
            resolved_orient_bank,
            "<|end_message|><|message_model|>",
            [tok_end_message, tok_message_model],
        )
    else:
        _push_span(
            "TurnOpenPrefill",
            "HarnessPen",
            None,
            resolved_orient_bank,
            "<|message_model|>",
            [tok_message_model],
        )

    _push_span(
        "ModeLabel",
        "RouterPen",
        resolved_orient_bank,
        resolved_orient_bank,
        chosen_branch.token_str,
        [int(chosen_branch.token_id)],
    )
    if hud_token_ids and injected_hud is not None:
        _push_span(
            "PostPlanPrefill",
            "HarnessPen",
            None,
            resolved_payload_bank,
            injected_hud,
            hud_token_ids,
        )
    if payload_token_ids:
        _push_span(
            "PayloadBody",
            "PayloadPen",
            resolved_payload_bank,
            resolved_payload_bank,
            raw_payload,
            payload_token_ids,
        )
    if closed_with_end_msg or not payload_token_ids:
        _push_span(
            "PayloadBody",
            "PayloadPen",
            resolved_payload_bank,
            _pkg.BASE_BANK,
            "<|end_message|>",
            [tok_end_message],
        )
        _push_span(
            "TurnComplete",
            "HarnessPen",
            None,
            _pkg.BASE_BANK,
            "<|content_model_end_sampling|>",
            [tok_model_end_sampling],
        )
    else:
        _push_span(
            "TurnComplete",
            "HarnessPen",
            None,
            _pkg.BASE_BANK,
            "<|end_message|><|content_model_end_sampling|>",
            [tok_end_message, tok_model_end_sampling],
        )
    return spans


class _SiblingsReceipts:
    def finish(self):
        from ...engine import (
            EXO_CHANNEL_TOKEN_IDS, TOK_CONTENT_TEXT, TOK_CONTENT_THINKING,
            TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
        )

        commitment_mat = _pkg.torch.stack(self.commitment_vecs, dim=0)  # [K, D] fp64
        max_pair_cos = 0.0
        if self.k_siblings >= 2:
            gram = (commitment_mat @ commitment_mat.T).abs()
            off_diag_mask = ~_pkg.torch.eye(self.k_siblings, dtype=_pkg.torch.bool, device=self.dev)
            if bool(off_diag_mask.any().item()):
                raw_max_cos = float(gram.masked_select(off_diag_mask).amax().item())
                if _pkg.math.isfinite(raw_max_cos):
                    max_pair_cos = raw_max_cos

        basis_rank = int(self.q_siblings.shape[1])
        basis_vectors: list[list[float]] = (
            self.q_siblings.detach().T.to(device="cpu", dtype=_pkg.torch.float32).tolist()
            if basis_rank > 0
            else []
        )
        raw_basis_out = self.inner.get("basis_safetensors_out")
        saved_basis_path: Path | None = None
        if raw_basis_out is not None and str(raw_basis_out).strip():
            out_bp = _pkg.Path(str(raw_basis_out))
            out_bp.parent.mkdir(parents=True, exist_ok=True)
            saved_basis_path = _pkg.save_deflation_basis_safetensors(
                out_bp,
                self.q_siblings,
                mu_bg=self.mu_dev if self.has_custom_whitener else None,
                sigma_inv_sqrt=self.sigma_inv_sqrt_dev,
            )

        emit_basis_blob = bool(self.inner.get("emit_basis_blob", self.req.get("emit_basis_blob", False)))
        basis_blob_sha256: str | None = None
        if emit_basis_blob:
            blob_store = getattr(self.eng, "blob_store", None)
            if blob_store is None:
                raise RuntimeError("emit_basis_blob requires an active BlobStore on engine")
            tmp_bp = blob_store.new_temp_path(prefix=".sib_basis_", suffix=".safetensors")
            _pkg.save_deflation_basis_safetensors(
                tmp_bp,
                self.q_siblings,
                mu_bg=self.mu_dev if self.has_custom_whitener else None,
                sigma_inv_sqrt=self.sigma_inv_sqrt_dev,
            )
            basis_blob_sha256, _ = blob_store.commit_local_file(tmp_bp)

        def _probe_cursor_sites_on_prefix_clone(
            turn_pairs_slice: list[tuple[str, int]],
            wanted_offsets: set[int],
            *,
            probe_stepper: GpuVisit41DeflationStepper | None = None,
            active_windows: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
        ) -> dict[int, dict[str, Any]]:
            if not wanted_offsets or not turn_pairs_slice or not self.capture_sites:
                return {}
            max_off = max(wanted_offsets)
            scratch_slot = self.eng._new_slot_state()
            scratch_slot.cache = (
                _pkg.copy.deepcopy(self.slot.cache)
                if self.slot.cache is not None
                else _pkg.create_inkling_loop_cache(self.eng.text_config, device=self.dev)
            )
            _pkg.enforce_no_record_past(scratch_slot.cache)
            scratch_slot.session_token_ids = list(self.slot.session_token_ids[:self.shared_prefix_seq_len])
            scratch_slot.session_token_banks = (
                list(self.slot.session_token_banks[:self.shared_prefix_seq_len])
                if len(self.slot.session_token_banks) >= self.shared_prefix_seq_len
                else [self.slot.role_bank] * self.shared_prefix_seq_len
            )
            scratch_slot.role_bank = self.slot.role_bank
            scratch_slot.overlay_key = self.slot.overlay_key
            scratch_slot.sidecar_override = self.slot.sidecar_override
            scratch_slot.use_stock_overlay = self.slot.use_stock_overlay
            scratch_slot.compiled_overlay_sha = self.slot.compiled_overlay_sha

            win_starts = {w_lo: w_hi for w_lo, w_hi in active_windows}
            act_idx_set = {idx_w for w_lo, w_hi in active_windows for idx_w in range(w_lo, w_hi)}
            out_cursors: dict[int, dict[str, Any]] = {}
            for t_off, (b_k, tid_step) in enumerate(turn_pairs_slice[: max_off + 1]):
                if probe_stepper is not None and t_off in win_starts:
                    probe_stepper.max_tokens = win_starts[t_off] - t_off
                    probe_stepper.arm(reset_window_budget=True)
                is_act = (probe_stepper is not None) and (t_off in act_idx_set)
                want_cap = t_off in wanted_offsets
                step_res = self.batcher.step_decode_batch(
                    [
                        _pkg.BatchStepCursor(
                            slot=scratch_slot,
                            token_id=tid_step,
                            resolved_bank=b_k,
                            record_token=True,
                            sidecar_bank=self.eff_sb,
                            capture_sites=self.capture_sites if want_cap else None,
                            capture_residual=want_cap,
                            active_thinking=is_act,
                            deflator=probe_stepper if is_act else None,
                        )
                    ]
                )[0]
                if want_cap:
                    out_cursors[t_off] = {
                        "turn_token_offset": int(t_off),
                        "token_id": int(tid_step),
                        "captured_sites": dict(step_res.captured_sites),
                    }
            return out_cursors

        base_pairs: list[tuple[str, int]] = []
        for sp_b in self.raw_baseline_spans:
            if not isinstance(sp_b, dict):
                raise ValueError("ExoDeflatedSiblingsRequest.baseline_turn_spans entries must be objects")
            b_res = self.eff_sb.resolve_bank_key(sp_b.get("bank", _pkg.BASE_BANK))
            for tid_b in sp_b.get("token_ids") or ():
                base_pairs.append((b_res, int(tid_b)))
        base_tids = [tid_b for _, tid_b in base_pairs]

        active_windows_per_sib: list[list[tuple[int, int]]] = []
        for k in range(self.k_siblings):
            if self.open_thinking_envelope:
                wins_k: list[tuple[int, int]] = [(1, 2 + self.stem_counts[k])]
                gear_k = self.executed_plan_gears[k]
                if (
                    gear_k is not None
                    and gear_k.arm_visit41_deflator
                    and len(self.plan_body_tokens_per_sib[k]) > 0
                ):
                    plan_body_lo = (
                        2 + len(self.orient_token_ids[k]) + len(self.plan_hdr_tokens_per_sib[k])
                    )
                    act_p_len = min(len(self.plan_body_tokens_per_sib[k]), self.steppers[k].max_tokens)
                    if act_p_len > 0:
                        wins_k.append((plan_body_lo, plan_body_lo + act_p_len))
                active_windows_per_sib.append(wins_k)
            else:
                active_windows_per_sib.append([(0, 1)])

        spans_per_sib: list[list[dict[str, Any]]] = []
        sib_pairs_per_sib: list[list[tuple[str, int]]] = []
        k_div_by_sib: dict[int, int] = {}
        for k in range(self.k_siblings):
            spans_k = (
                build_tml_native_bash_span_records(
                    open_thinking_envelope=self.open_thinking_envelope, thinking_budget_forced=self.thinking_truncated[k],
                    resolved_role_bank=self.resolved_role_bank, resolved_orient_bank=self.resolved_orient_bank,
                    resolved_payload_bank=self.resolved_payload_banks[k], orient_token_ids=self.orient_token_ids[k],
                    orient_thinking_md=self.orient_thinking_md[k], blocks=self.tml_post_think_blocks_per_sib[k],
                    tok_message_model=TOK_MESSAGE_MODEL, tok_content_thinking=TOK_CONTENT_THINKING,
                    tok_end_message=TOK_END_MESSAGE, tok_model_end_sampling=TOK_MODEL_END_SAMPLING,
                )
                if self.is_tml_native_bash
                else _pkg._build_option_c_span_records(
                    thinking_budget_forced=self.thinking_truncated[k], open_thinking_envelope=self.open_thinking_envelope,
                    resolved_role_bank=self.resolved_role_bank, resolved_orient_bank=self.resolved_orient_bank,
                    resolved_plan_bank=self.resolved_plan_bank_per_sib[k], resolved_payload_bank=self.resolved_payload_banks[k],
                    orient_token_ids=self.orient_token_ids[k], orient_thinking_md=self.orient_thinking_md[k],
                    gear=self.executed_plan_gears[k], plan_hdr_token_ids=self.plan_hdr_tokens_per_sib[k],
                    plan_body_token_ids=self.plan_body_tokens_per_sib[k], plan_section_md=self.plan_section_md_per_sib[k],
                    chosen_branch=self.chosen_branches[k], hud_token_ids=self.hud_tokens_per_sib[k],
                    injected_hud=self.injected_hud_per_sib[k], payload_token_ids=self.payload_tokens_per_sib[k],
                    raw_payload=self.raw_payloads[k], closed_with_end_msg=self.closed_with_end_msg[k],
                    tok_message_model=TOK_MESSAGE_MODEL, tok_content_thinking=TOK_CONTENT_THINKING,
                    tok_end_message=TOK_END_MESSAGE, tok_model_end_sampling=TOK_MODEL_END_SAMPLING,
                )
            )
            spans_per_sib.append(spans_k)
            pairs_k = [
                (self.eff_sb.resolve_bank_key(sp["consumer_bank"]), int(t_id))
                for sp in spans_k
                for t_id in sp["token_ids"]
            ]
            sib_pairs_per_sib.append(pairs_k)
            if base_tids:
                sib_tids_k = [t_id for _, t_id in pairs_k]
                lcp_k = sum(1 for a_t, b_t in zip(base_tids, sib_tids_k) if a_t == b_t)
                if lcp_k < len(base_tids) and lcp_k < len(sib_tids_k):
                    k_div_by_sib[k] = int(lcp_k)

        baseline_k_div_cursors: list[dict[str, Any]] = []
        sib_k_div_cursors: dict[int, tuple[dict[str, Any] | None, dict[str, Any]]] = {}
        if base_pairs and self.capture_sites and k_div_by_sib:
            needed_base_offs: set[int] = set()
            for k_div_val in k_div_by_sib.values():
                if k_div_val > 0:
                    needed_base_offs.add(k_div_val - 1)
                needed_base_offs.add(k_div_val)

            base_defl_spec = self.base_turn.get("visit41_deflator")
            base_probe_stepper: GpuVisit41DeflationStepper | None = None
            base_probe_windows: list[tuple[int, int]] = []
            if isinstance(base_defl_spec, dict):
                b_stem = max(0, int(base_defl_spec.get("stem_tokens", _pkg.DEFAULT_DEFLATOR_STEM_TOKENS)))
                base_probe_stepper = _pkg.GpuVisit41DeflationStepper.from_wire_spec(
                    base_defl_spec,
                    d_model=self.d_model,
                    device=self.dev,
                    max_tokens=b_stem + 1,
                    stem_tokens=b_stem + 1,
                    prior_turn_history=self.prior_v41_hist,
                    blob_store=getattr(self.eng, "blob_store", None),
                )
                if len(base_pairs) >= 2 and base_pairs[1][1] == TOK_CONTENT_THINKING:
                    b_end = next(
                        (i_b for i_b in range(2, len(base_pairs)) if base_pairs[i_b][1] == TOK_END_MESSAGE),
                        len(base_pairs),
                    )
                    b_hi = min(b_end, 2 + b_stem)
                    if b_hi > 1:
                        base_probe_windows.append((1, b_hi))
                elif len(base_pairs) >= 1:
                    base_probe_windows.append((0, 1))

            base_cursor_map = _probe_cursor_sites_on_prefix_clone(
                base_pairs,
                needed_base_offs,
                probe_stepper=base_probe_stepper,
                active_windows=base_probe_windows,
            )
            baseline_k_div_cursors = [
                base_cursor_map[off_b] for off_b in sorted(base_cursor_map)
            ]

            for k, k_div_val in k_div_by_sib.items():
                sib_offs = {k_div_val} if k_div_val == 0 else {k_div_val - 1, k_div_val}
                lb_f32_k = self.lane_basis_f32_per_sib[k]
                q_probe_k = (
                    lb_f32_k.T.to(device=self.dev, dtype=_pkg.torch.float64).contiguous()
                    if int(lb_f32_k.shape[0]) > 0
                    else _pkg.torch.empty((self.d_model, 0), dtype=_pkg.torch.float64, device=self.dev)
                )
                max_w_k = max((w_hi - w_lo for w_lo, w_hi in active_windows_per_sib[k]), default=1)
                sib_probe_stepper = _pkg.GpuVisit41DeflationStepper(
                    mu_bg=self.mu_dev,
                    q_k=q_probe_k,
                    gamma=self.gamma,
                    target_visit=_pkg.VISIT_41_COMMITMENT_IDX,
                    max_tokens=max_w_k,
                    stem_tokens=max_w_k,
                    outlier_coords=self.explicit_outlier_coords,
                    sigma_inv_sqrt=self.sigma_inv_sqrt_dev,
                    sigma_inv_is_identity=self.sigma_inv_is_identity,
                    max_rut_lag=self.eff_max_rut_lag,
                    prior_turn_history=self.prior_v41_hist,
                    device=self.dev,
                    armed=True,
                    assume_orthonormal_q=False,
                )
                sib_cur_map = _probe_cursor_sites_on_prefix_clone(
                    sib_pairs_per_sib[k],
                    sib_offs,
                    probe_stepper=sib_probe_stepper,
                    active_windows=active_windows_per_sib[k],
                )
                pre_cur = sib_cur_map.get(k_div_val - 1) if k_div_val > 0 else None
                post_cur = sib_cur_map[k_div_val]
                sib_k_div_cursors[k] = (pre_cur, post_cur)

        src_prefix_ids = list(self.slot.session_token_ids[:self.shared_prefix_seq_len])
        src_prefix_banks = (
            list(self.slot.session_token_banks[:self.shared_prefix_seq_len])
            if len(self.slot.session_token_banks) >= self.shared_prefix_seq_len
            else [self.slot.role_bank] * self.shared_prefix_seq_len
        )
        src_role_bank = self.slot.role_bank
        src_overlay_key = self.slot.overlay_key
        src_sidecar_override = (
            self.slot.sidecar_override
            if self.slot.sidecar_override is not None
            else (self.eng._stock_sidecar_bank if self.slot.use_stock_overlay else None)
        )
        src_use_stock_overlay = self.slot.use_stock_overlay
        src_compiled_overlay_sha = self.slot.compiled_overlay_sha
        src_cur_ov_sha = (
            self.eng._overlay_identity_for_bank(self.eff_sb)
            if hasattr(self.eng, "_overlay_identity_for_bank")
            else None
        )
        pre_target_snapshots: dict[str, Any] = {}
        if self.target_kv_slots:
            base_pre_snap_id = self.base_turn.get("save_pre_turn_snapshot")
            for dst_sid in self.target_kv_slots:
                prev_target = self.eng._kv_slots.get(dst_sid)
                snap_store = (
                    prev_target.snapshots.clone_store()
                    if prev_target is not None
                    and prev_target.cache_seq_len() == self.shared_prefix_seq_len
                    else self.slot.snapshots.clone_store()
                )
                snap_store.save_snapshot(f"{dst_sid}_pre_t0", self.slot)
                if base_pre_snap_id is not None and str(base_pre_snap_id).strip():
                    snap_store.save_snapshot(str(base_pre_snap_id), self.slot)
                pre_target_snapshots[dst_sid] = snap_store

        siblings_out: list[dict[str, Any]] = []
        for k in range(self.k_siblings):
            summary_k = self.steppers[k].read_turn_summary_cpu()
            op_margin_k, op_map_k = (
                compute_tml_native_bash_coda_margin_and_map(
                    self.handoff_logits_per_sib[k], engine=self.eng, tok_content_text=TOK_CONTENT_TEXT
                )
                if self.is_tml_native_bash
                else _pkg._compute_13_opcode_margin_and_map(self.handoff_logits_per_sib[k], EXO_CHANNEL_TOKEN_IDS)
            )
            visit41_anchor_id_k: int | None = None
            visit41_valid_k = False
            sib_states_blob_sha: str | None = None
            present_kinds_k: list[str] = []
            anchor_valid_mask_k: list[bool] = []
            anchor_mask_dict_k: dict[str, bool] = {}
            anchor_ids_by_kind_k: dict[str, int] = {}
            anchor_tok_indices_k: dict[str, int] = {}
            anchor_emitted_tids_k: dict[str, int] = {}
            ef_rows_k: list[dict[str, Any]] = []
            as_rows_k: list[dict[str, Any]] = []
            anc_op_margins_k: dict[str, float | None] = {}

            if self.need_anchors and self.anchor_site_steps is not None:
                caps_k = self.captured_anchors_per_sib[k]
                anchor_valid_mask_k = [kind in caps_k for kind in self.parsed_anchor_kinds]
                anchor_mask_dict_k = {kind: (kind in caps_k) for kind in self.parsed_anchor_kinds}
                seen_pk: set[str] = set()
                for kind in self.parsed_anchor_kinds:
                    if kind in caps_k and kind not in seen_pk:
                        seen_pk.add(kind)
                        present_kinds_k.append(kind)

                if present_kinds_k:
                    z_rows_k = [caps_k[kind].mlp_in_bf16 for kind in present_kinds_k]
                    h_rows_k = [caps_k[kind].resid_post_bf16 for kind in present_kinds_k]
                    if self.states_out_path is not None:
                        base_aid_k = _pkg.append_turn_anchor_states_safetensors(
                            self.states_out_path, z_rows_k, h_rows_k, self.anchor_site_steps
                        )
                    else:
                        base_aid_k = self.eng._allocate_ephemeral_anchor_ids(len(z_rows_k))
                    if self.emit_states_blob:
                        blob_store = getattr(self.eng, "blob_store", None)
                        if blob_store is None:
                            raise RuntimeError("emit_states_blob requires an active BlobStore on engine")
                        tmp_st_k = blob_store.new_temp_path(prefix=".sib_states_", suffix=".safetensors")
                        _pkg.write_turn_anchor_states_blob_file(tmp_st_k, z_rows_k, h_rows_k, self.anchor_site_steps)
                        sib_states_blob_sha, _ = blob_store.commit_local_file(tmp_st_k)
                    for idx_p, kind in enumerate(present_kinds_k):
                        anchor_ids_by_kind_k[kind] = int(base_aid_k + idx_p)
                        cap_item_k = caps_k[kind]
                        if cap_item_k.tok_idx is not None:
                            anchor_tok_indices_k[kind] = int(cap_item_k.tok_idx)
                        if cap_item_k.emitted_token_id is not None:
                            anchor_emitted_tids_k[kind] = int(cap_item_k.emitted_token_id)
                        if not visit41_valid_k and kind in (
                            _pkg.AnchorKind.TURN_OPEN_THINK.value,
                            _pkg.AnchorKind.COT_END_HANDOFF.value,
                        ):
                            visit41_anchor_id_k = int(base_aid_k + idx_p)
                            visit41_valid_k = True

                    ef_rows_k, as_rows_k, anc_op_margins_k = _pkg._materialize_anchor_d1_telemetry(
                        present_kinds=present_kinds_k,
                        base_aid=base_aid_k,
                        captured_by_kind=caps_k,
                        anchor_site_steps=self.anchor_site_steps,
                        topology=self.topo,
                        handoff_opcode_margin=op_margin_k,
                    )

            spans_k = spans_per_sib[k]

            seq_len_after_k = int(self.shared_prefix_seq_len + self.radix_cache.sibling_delta_len(k))
            span_tok_total_k = sum(len(sp["token_ids"]) for sp in spans_k)
            if seq_len_after_k - self.shared_prefix_seq_len != span_tok_total_k:
                raise RuntimeError(
                    f"KV/span token conservation violated on deflated sibling {k}: "
                    f"seq_len_after ({seq_len_after_k}) - shared_prefix ({self.shared_prefix_seq_len}) != span_tokens ({span_tok_total_k})"
                )

            committed_slot_k: str | None = None
            if self.target_kv_slots:
                dst_sid = self.target_kv_slots[k]
                prev_target = self.eng._kv_slots.get(dst_sid)
                prev_target_ov = prev_target.sidecar_override if prev_target is not None else None
                child_slot = self.eng._new_slot_state()
                child_slot.snapshots = pre_target_snapshots[dst_sid]
                if hasattr(self.eng, "_begin_slot_lease"):
                    self.eng._begin_slot_lease(child_slot, dst_sid)
                child_slot.cache = self.radix_cache.materialize_sibling_cache(k)
                child_slot.last_logits = self.cur_logits[k].detach().clone()
                sib_pairs_k = sib_pairs_per_sib[k]
                child_slot.session_token_ids = src_prefix_ids + [t_id for _, t_id in sib_pairs_k]
                child_slot.session_token_banks = src_prefix_banks + [b_k for b_k, _ in sib_pairs_k]
                child_slot.role_bank = (
                    self.resolved_role_bank
                    if self.resolved_role_bank.startswith("ExoRole:")
                    else src_role_bank
                )
                child_slot.overlay_key = src_overlay_key
                child_slot.sidecar_override = src_sidecar_override
                child_slot.use_stock_overlay = src_use_stock_overlay
                if self.shared_prefix_seq_len > 0 and src_compiled_overlay_sha:
                    child_slot.compiled_overlay_sha = (
                        src_compiled_overlay_sha
                        if src_compiled_overlay_sha == src_cur_ov_sha
                        else "__mixed__"
                    )
                else:
                    child_slot.compiled_overlay_sha = src_cur_ov_sha
                v41_hist_k = [v.detach().clone() for v in self.prior_v41_hist]
                if summary_k.turn_vector_cpu is not None:
                    v41_hist_k.append(summary_k.turn_vector_cpu)
                    if len(v41_hist_k) > 16:
                        del v41_hist_k[: len(v41_hist_k) - 16]
                child_slot.visit41_turn_history = v41_hist_k
                if self.slot_pin_q is not None:
                    child_slot.visit41_pin_basis_cpu = self.slot_pin_q.detach().clone()
                if self.slot_prompt_rows is not None:
                    child_slot.visit41_prompt_rows_cpu = self.slot_prompt_rows.detach().clone()
                self.eng._save_auto_boundary_snapshot(child_slot)
                post_snap_id = self.base_turn.get("save_post_turn_snapshot")
                if post_snap_id is not None and str(post_snap_id).strip():
                    child_slot.snapshots.save_snapshot(str(post_snap_id), child_slot)
                if hasattr(self.eng, "_commit_slot_lease"):
                    self.eng._commit_slot_lease(child_slot, dst_sid)
                self.eng._kv_slots[dst_sid] = child_slot
                if hasattr(self.eng, "_unbind_unreferenced_overlay"):
                    self.eng._unbind_unreferenced_overlay(prev_target_ov)
                if hasattr(self.eng, "_sync_slot_overlay_pins"):
                    self.eng._sync_slot_overlay_pins()
                committed_slot_k = dst_sid

            interv_dict_k: dict[str, Any] = {
                "arm": self.arm_mode,
                "lane_index": int(k),
                "effective_seed": int(self.lane_seeds[k]),
                "gamma": float(self.gamma),
                "active_token_windows": [[int(w_lo), int(w_hi)] for w_lo, w_hi in active_windows_per_sib[k]],
                "lane_basis_vectors": self.lane_basis_vecs_per_sib[k],
                "lane_basis_sha256": self.lane_basis_sha_per_sib[k],
            }
            if self.whitener_spec is not None:
                interv_dict_k["whitener_spec"] = self.whitener_spec

            sib_dict: dict[str, Any] = {
                "channel": self.chosen_branches[k].channel,
                "orient_thinking_md": self.orient_thinking_md[k],
                "raw_payload": self.raw_payloads[k],
                "thinking_budget_forced": self.thinking_truncated[k],
                "thinking_truncated": self.thinking_truncated[k],
                "payload_truncated": self.payload_truncated_per_sib[k],
                "spans": spans_k,
                "seq_len_after": seq_len_after_k,
                "effective_seed": int(self.lane_seeds[k]),
                "discovery_arm": self.arm_mode,
                "deflated_intervention": interv_dict_k,
            }
            if committed_slot_k is not None:
                sib_dict["committed_kv_slot"] = committed_slot_k
            if k in k_div_by_sib:
                sib_dict["k_div_offset"] = int(k_div_by_sib[k])
                if k in sib_k_div_cursors:
                    pre_c, post_c = sib_k_div_cursors[k]
                    if pre_c is not None:
                        sib_dict["k_div_pre_cursor"] = pre_c
                    sib_dict["k_div_post_cursor"] = post_c
            if (
                self.executed_plan_gears[k] is not None
                and self.tentative_branches[k].channel != self.chosen_branches[k].channel
            ):
                sib_dict["pre_plan_channel"] = self.tentative_branches[k].channel
            if self.plan_section_md_per_sib[k] is not None:
                sib_dict["plan_section_md"] = self.plan_section_md_per_sib[k]
            if self.injected_hud_per_sib[k] is not None:
                sib_dict["injected_hud"] = self.injected_hud_per_sib[k]
            if op_margin_k is not None:
                sib_dict["opcode_margin_logits"] = float(op_margin_k)
            if op_map_k:
                sib_dict["opcode_logits_13"] = op_map_k
            if self.captured_sites_per_sib[k]:
                sib_dict["captured_sites"] = self.captured_sites_per_sib[k]
            if self.clause_mass_per_sib is not None:
                sib_dict["l23_clause_attn_mass"] = [
                    float(v) for v in self.clause_mass_per_sib[k].detach().to(device="cpu").tolist()
                ]
            if summary_k.v41_whitened_max_lag4_cos is not None:
                sib_dict["v41_whitened_max_lag4_cos"] = float(summary_k.v41_whitened_max_lag4_cos)
            if self.need_anchors:
                sib_dict["visit41_valid"] = bool(visit41_valid_k)
                sib_dict["captured_anchor_kinds"] = present_kinds_k
                sib_dict["anchor_valid_mask"] = anchor_valid_mask_k
                sib_dict["anchor_mask"] = anchor_mask_dict_k
                sib_dict["anchor_ids_by_kind"] = anchor_ids_by_kind_k
                if anchor_tok_indices_k:
                    sib_dict["anchor_token_indices"] = anchor_tok_indices_k
                if anchor_emitted_tids_k:
                    sib_dict["anchor_emitted_token_ids"] = anchor_emitted_tids_k
                sib_dict["top8_expert_fires"] = ef_rows_k
                sib_dict["attn_spans"] = as_rows_k
                sib_dict["anchor_opcode_margins"] = anc_op_margins_k
            if visit41_anchor_id_k is not None:
                sib_dict["visit41_anchor_id"] = int(visit41_anchor_id_k)
            if sib_states_blob_sha is not None:
                sib_dict["states_blob_sha256"] = sib_states_blob_sha
            sib_dict["turn_origin"] = "deflated_sibling"
            siblings_out.append(sib_dict)

        reply: dict[str, Any] = {
            "status": "generated_deflated_siblings",
            "siblings": siblings_out,
            "stem_token_counts": [int(c) for c in self.stem_counts],
            "basis_rank": int(basis_rank),
            "basis_vectors": basis_vectors,
            "shared_prefix_seq_len": int(self.shared_prefix_seq_len),
            "max_pairwise_whitened_abs_cos": float(max_pair_cos),
            "discovery_arm": self.arm_mode,
        }
        if baseline_k_div_cursors:
            reply["baseline_k_div_cursors"] = baseline_k_div_cursors
        if saved_basis_path is not None:
            reply["basis_safetensors_path"] = str(saved_basis_path)
        if basis_blob_sha256 is not None:
            reply["basis_blob_sha256"] = basis_blob_sha256
        return reply
