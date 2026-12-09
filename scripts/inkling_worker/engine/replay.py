"""Snapshot replay, collared KV splicing and lab probes."""
from __future__ import annotations

from .. import engine as _pkg
from ..kv_snapshots import _is_watermark_snapshot_id

from typing import Any


class _SnapshotReplay:
    def replay_from_snapshot(
        self,
        req: dict[str, Any],
        *,
        kv_slot: str = "default",
        expected_prefix_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Restore `snapshot_id` (`O(1)` `.narrow(-2, 0, seq_len)` when `omit_kv=True` and Global KV is
        intact, or verified `expected_prefix_sha256` prefix recompute when evicted) and chunk-prefill
        `suffix_spans` (`ADR-08`). Never falls back on token length alone when a snapshot is missing."""
        norm_slot_id, slot = self._resolve_slot_and_id(slot_id=kv_slot)
        was_poisoned = slot.phase == _pkg.SlotPhase.POISONED
        snapshot_id = str(req["snapshot_id"])
        raw_expected = req.get("prefix_unchanged_tokens")
        if raw_expected is not None and int(raw_expected) < 0:
            raise ValueError("prefix_unchanged_tokens must be >= 0")

        raw_sha = expected_prefix_sha256 if expected_prefix_sha256 is not None else req.get("expected_prefix_sha256")
        expected_sha: str | None = _pkg.validate_sha256_hex(str(raw_sha)) if raw_sha is not None else None

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req, mutate_slot=False)
        release = getattr(eff_sb, "verified_release", None)
        stored_snap = slot.snapshots.get(snapshot_id)
        if release is not None:
            for state in (stored_snap, slot):
                if state is not None and state.session_token_ids and state.compiled_overlay_sha != release.replay_sha256:
                    raise ValueError("snapshot_prefix_sha256_mismatch: bank release changed")
        snap_pairs: list[tuple[str, int]] = []
        old_pairs: list[tuple[str, int]] = []
        if stored_snap is not None:
            expected_prefix = stored_snap.seq_len
            if raw_expected is not None and int(raw_expected) != expected_prefix:
                raise ValueError(
                    f"ReplayFromSnapshot prefix_unchanged_tokens ({int(raw_expected)}) != snapshot {snapshot_id!r} seq_len ({expected_prefix})"
                )
            snap_banks = (
                list(stored_snap.session_token_banks)
                if len(stored_snap.session_token_banks) == len(stored_snap.session_token_ids)
                else [_pkg.BASE_BANK] * len(stored_snap.session_token_ids)
            )
            snap_pairs = list(zip(snap_banks, stored_snap.session_token_ids))
            if expected_sha is not None:
                actual_sha = _pkg.compute_token_pair_prefix_sha256(snap_pairs[:expected_prefix], release)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"snapshot_prefix_sha256_mismatch: snapshot {snapshot_id!r} prefix[0:{expected_prefix}] "
                        f"sha256={actual_sha} != expected {expected_sha}"
                    )
        elif was_poisoned:
            if raw_expected is not None and int(raw_expected) == 0:
                if expected_sha is not None:
                    empty_sha = _pkg.compute_token_pair_prefix_sha256([], release)
                    if empty_sha != expected_sha:
                        raise ValueError(
                            f"snapshot_evicted_or_prefix_diverged: snapshot {snapshot_id!r} evicted/missing and "
                            f"prefix[0:0] sha256={empty_sha} != expected {expected_sha}"
                        )
                expected_prefix = 0
            else:
                raise RuntimeError(_pkg.format_poisoned_slot_error(norm_slot_id, slot.poison_reason))
        else:
            old_len = len(slot.session_token_ids)
            old_banks = (
                list(slot.session_token_banks)
                if len(slot.session_token_banks) == old_len
                else [_pkg.BASE_BANK] * old_len
            )
            old_pairs = list(zip(old_banks, slot.session_token_ids))
            if expected_sha is None or raw_expected is None or not (0 <= int(raw_expected) <= len(old_pairs)):
                raise ValueError(
                    f"snapshot_evicted_or_prefix_diverged: snapshot_evicted_or_missing for {snapshot_id!r} "
                    f"(prefix_unchanged_tokens={raw_expected!r}, live_tokens={old_len}, "
                    f"expected_prefix_sha256={'present' if expected_sha is not None else 'missing'})"
                )
            expected_prefix = int(raw_expected)
            actual_old_sha = _pkg.compute_token_pair_prefix_sha256(old_pairs[:expected_prefix], release)
            if actual_old_sha != expected_sha:
                raise ValueError(
                    f"snapshot_evicted_or_prefix_diverged: snapshot {snapshot_id!r} evicted/missing and live "
                    f"prefix[0:{expected_prefix}] sha256={actual_old_sha} != expected {expected_sha}"
                )

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req)
        raw_spans = req.get("suffix_spans") or []
        coalesced: list[tuple[str, list[int]]] = []
        replayed_suffix_tokens = 0
        for sp in raw_spans:
            tids = [int(t) for t in (sp.get("token_ids") or [])]
            if not tids:
                continue
            replayed_suffix_tokens += len(tids)
            resolved_b = eff_sb.resolve_bank_key(sp.get("bank", "Base"))
            if coalesced and coalesced[-1][0] == resolved_b:
                coalesced[-1][1].extend(tids)
            else:
                coalesced.append((resolved_b, list(tids)))

        self._begin_slot_lease(slot, norm_slot_id, allow_poisoned_recovery=True)
        try:
            if stored_snap is not None:
                if not was_poisoned and slot.snapshots.can_restore_in_place(stored_snap, slot):
                    restored_len = slot.snapshots.restore_snapshot(snapshot_id, slot)
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                else:
                    slot.cache = _pkg.create_inkling_loop_cache(self.text_config, device=self.device)
                    slot.last_logits = None
                    slot.session_token_ids.clear()
                    slot.session_token_banks.clear()
                    slot.compiled_overlay_sha = None
                    slot.role_bank = str(stored_snap.role_bank)
                    slot.visit41_turn_history = [v.detach().clone() for v in stored_snap.visit41_turn_history]
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                    for b_key, c_ids in _pkg.coalesce_bank_token_pairs(snap_pairs[:expected_prefix]):
                        self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                    restored_len = expected_prefix
            elif was_poisoned:
                slot.cache = _pkg.create_inkling_loop_cache(self.text_config, device=self.device)
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                slot.compiled_overlay_sha = None
                slot.visit41_turn_history.clear()
                slot.visit41_pin_basis_cpu = None
                slot.visit41_prompt_rows_cpu = None
                slot.active_ll_matcher = None
                slot.active_grammar_span_key = None
                slot.utf8_decoder.reset()
                restored_len = 0
            else:
                old_len = len(old_pairs)
                if (
                    expected_prefix == old_len
                    and slot.cache is not None
                    and int(slot.cache.get_seq_length()) == expected_prefix
                ):
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                    restored_len = expected_prefix
                else:
                    best_snap = self._find_best_prefix_snapshot(slot, expected_prefix)
                    if best_snap is not None:
                        slot.snapshots.restore_snapshot_object(best_snap, slot)
                        start_idx = best_snap.seq_len
                    else:
                        slot.cache = _pkg.create_inkling_loop_cache(self.text_config, device=self.device)
                        slot.last_logits = None
                        slot.session_token_ids.clear()
                        slot.session_token_banks.clear()
                        slot.compiled_overlay_sha = None
                        if expected_prefix == 0:
                            slot.visit41_turn_history.clear()
                            slot.visit41_pin_basis_cpu = None
                            slot.visit41_prompt_rows_cpu = None
                        start_idx = 0
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                    if start_idx < expected_prefix:
                        for b_key, c_ids in _pkg.coalesce_bank_token_pairs(old_pairs[start_idx:expected_prefix]):
                            self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                    restored_len = expected_prefix

            for bank_key, chunk_ids in coalesced:
                self._forward_tokens(bank_key, chunk_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)

            self._save_auto_boundary_snapshot(slot)
            seq_len_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            post_snap = req.get("save_post_replay_snapshot")
            if post_snap is not None and str(post_snap).strip():
                slot.snapshots.save_snapshot(str(post_snap), slot)
            self._commit_slot_lease(slot, norm_slot_id)
            return {
                "status": "replayed_from_snapshot",
                "snapshot_id": snapshot_id,
                "prefix_unchanged_tokens": restored_len,
                "replayed_suffix_tokens": replayed_suffix_tokens,
                "seq_len_after": seq_len_after,
            }
        except BaseException as exc:
            self._poison_slot(slot, f"replay_from_snapshot failed: {exc}")
            raise

    def replay_deflated_turn(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Replay a previously committed deflated sibling turn with its exact per-lane `Visit-41`
        `ExoDeflatedTurnInterventionSpec` (`B1` cold-replay KV/`ShortConv`/logit equivalence)."""
        norm_slot_id, slot = self._resolve_slot_and_id(slot_id=kv_slot)
        self._assert_slot_not_poisoned(slot, slot_id=norm_slot_id)
        cancel_fn = getattr(self, "_check_slot_cancelled", None)
        if callable(cancel_fn):
            cancel_fn(norm_slot_id)

        raw_interv = req.get("intervention")
        if not isinstance(raw_interv, dict):
            raise ValueError("replay_deflated_turn requires an 'intervention' object")

        arm_raw = str(raw_interv.get("arm", "deflated")).strip().lower()
        if arm_raw in ("deflated", "active"):
            arm_mode = "deflated"
        elif arm_raw == "random":
            arm_mode = "random"
        elif arm_raw in ("sham_deflate", "sham"):
            arm_mode = "sham_deflate"
        else:
            raise ValueError(f"Unsupported intervention.arm {arm_raw!r}")

        gamma = float(raw_interv.get("gamma", 1.0))
        if not _pkg.math.isfinite(gamma) or gamma > 2.0:
            raise ValueError(f"intervention.gamma ({gamma}) must be finite and <= 2.0")
        if arm_mode in ("random", "sham_deflate"):
            if gamma < 0.0:
                raise ValueError(f"intervention.gamma ({gamma}) must be >= 0.0 for {arm_mode}")
        elif gamma <= 0.0:
            raise ValueError(f"intervention.gamma ({gamma}) must be > 0.0 for {arm_mode}")

        raw_basis_rows = raw_interv.get("lane_basis_vectors") or []
        if not isinstance(raw_basis_rows, list):
            raise ValueError("intervention.lane_basis_vectors must be a list of float32 rows")
        for idx_r, row in enumerate(raw_basis_rows):
            if not isinstance(row, (list, tuple)) or len(row) != self.d_model:
                raise ValueError(
                    f"intervention.lane_basis_vectors[{idx_r}] length must equal d_model={self.d_model}"
                )
            if any(not _pkg.math.isfinite(float(v)) for v in row):
                raise ValueError(f"intervention.lane_basis_vectors[{idx_r}] contains non-finite float")

        expected_basis_sha = str(raw_interv.get("lane_basis_sha256", "")).strip().lower()
        computed_basis_sha = _pkg.compute_lane_basis_sha256(raw_basis_rows)
        if expected_basis_sha != computed_basis_sha:
            raise ValueError(
                f"intervention.lane_basis_sha256 ({expected_basis_sha!r}) != computed ({computed_basis_sha!r})"
            )

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req)
        raw_spans = req.get("spans") or []
        turn_pairs: list[tuple[str, int]] = []
        for sp in raw_spans:
            resolved_b = eff_sb.resolve_bank_key(sp.get("bank", _pkg.BASE_BANK))
            for tid in sp.get("token_ids") or ():
                turn_pairs.append((resolved_b, int(tid)))

        raw_windows = raw_interv.get("active_token_windows") or []
        active_windows: list[tuple[int, int]] = []
        for win in raw_windows:
            if not isinstance(win, (list, tuple)) or len(win) != 2:
                raise ValueError(f"Invalid active_token_windows entry {win!r}")
            w_lo, w_hi = int(win[0]), int(win[1])
            if w_lo < 0 or w_hi <= w_lo or w_hi > len(turn_pairs):
                raise ValueError(
                    f"Invalid active_token_windows bounds ({w_lo}, {w_hi}) for turn length {len(turn_pairs)}"
                )
            active_windows.append((w_lo, w_hi))
        active_windows.sort(key=lambda w: w[0])
        window_starts = {w_lo: w_hi for w_lo, w_hi in active_windows}
        active_indices = {idx for w_lo, w_hi in active_windows for idx in range(w_lo, w_hi)}

        prior_v41_hist = list(slot.visit41_turn_history)
        whitener_spec = raw_interv.get("whitener_spec")
        mu_dev = self.torch.zeros((self.d_model,), dtype=self.torch.float64, device=self.device)
        sigma_inv_sqrt_dev: Any = None
        sigma_inv_is_identity = True
        explicit_outlier_coords: tuple[int, ...] | None = None
        eff_max_rut_lag = 4
        if whitener_spec is not None:
            tmpl = _pkg.GpuVisit41DeflationStepper.from_wire_spec(
                whitener_spec,
                d_model=self.d_model,
                device=self.device,
                max_tokens=max((w_hi - w_lo for w_lo, w_hi in active_windows), default=1),
                stem_tokens=max((w_hi - w_lo for w_lo, w_hi in active_windows), default=1),
                prior_turn_history=prior_v41_hist,
                blob_store=getattr(self, "blob_store", None),
            )
            assert tmpl is not None
            mu_dev = tmpl.mu_bg
            sigma_inv_sqrt_dev = tmpl.sigma_inv_sqrt
            sigma_inv_is_identity = tmpl.sigma_inv_is_identity
            explicit_outlier_coords = tmpl._explicit_outlier_coords
            eff_max_rut_lag = tmpl.max_rut_lag

        if raw_basis_rows:
            q_lane_f32 = self.torch.tensor(raw_basis_rows, dtype=self.torch.float32)
            q_lane_dev = q_lane_f32.T.to(device=self.device, dtype=self.torch.float64).contiguous()
        else:
            q_lane_dev = self.torch.empty((self.d_model, 0), dtype=self.torch.float64, device=self.device)

        init_win = max((w_hi - w_lo for w_lo, w_hi in active_windows), default=1)
        stepper = _pkg.GpuVisit41DeflationStepper(
            mu_bg=mu_dev,
            q_k=q_lane_dev,
            gamma=gamma,
            target_visit=_pkg.VISIT_41_IDX,
            max_tokens=init_win,
            stem_tokens=init_win,
            outlier_coords=explicit_outlier_coords,
            sigma_inv_sqrt=sigma_inv_sqrt_dev,
            sigma_inv_is_identity=sigma_inv_is_identity,
            max_rut_lag=eff_max_rut_lag,
            prior_turn_history=prior_v41_hist,
            pin_q=getattr(slot, "visit41_pin_basis_cpu", None),
            prompt_rows=getattr(slot, "visit41_prompt_rows_cpu", None),
            device=self.device,
            armed=True,
            assume_orthonormal_q=False,
        )

        passive_indices: set[int] = set()
        if len(turn_pairs) >= 2 and turn_pairs[0][1] == _pkg.TOK_MESSAGE_MODEL and turn_pairs[1][1] == _pkg.TOK_CONTENT_THINKING:
            first_end = next(
                (i for i in range(2, len(turn_pairs)) if turn_pairs[i][1] == _pkg.TOK_END_MESSAGE),
                len(turn_pairs),
            )
            orient_role_b = turn_pairs[0][0]
            idx_scan = 2
            while idx_scan < first_end and turn_pairs[idx_scan][0] == orient_role_b:
                if idx_scan not in active_indices:
                    passive_indices.add(idx_scan)
                idx_scan += 1
            if idx_scan < first_end:
                # Beat-3 plan section: skip `## {Op} Plan\n` header up to first newline token, then observe non-active body
                saw_hdr_nl = False
                while idx_scan < first_end:
                    if not saw_hdr_nl:
                        if b"\n" in self._raw_token_bytes(turn_pairs[idx_scan][1]):
                            saw_hdr_nl = True
                    elif idx_scan not in active_indices:
                        passive_indices.add(idx_scan)
                    idx_scan += 1

        self._begin_slot_lease(slot, norm_slot_id)
        try:
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None
            slot.utf8_decoder.reset()
            for t_idx, (b_key, tid) in enumerate(turn_pairs):
                if t_idx in window_starts:
                    stepper.max_tokens = window_starts[t_idx] - t_idx
                    stepper.arm(reset_window_budget=True)
                is_act = t_idx in active_indices
                is_pas = (t_idx in passive_indices) and not is_act
                self.step_batcher.step_decode_batch(
                    [
                        _pkg.BatchStepCursor(
                            slot=slot,
                            token_id=tid,
                            resolved_bank=b_key,
                            record_token=True,
                            sidecar_bank=eff_sb,
                            active_thinking=is_act,
                            deflator=stepper if (is_act or is_pas) else None,
                            observe_passive_v41=is_pas,
                        )
                    ]
                )
            if turn_pairs and turn_pairs[0][0].startswith("ExoRole:"):
                slot.role_bank = turn_pairs[0][0]
            summary = stepper.read_turn_summary_cpu()
            if summary.turn_vector_cpu is not None:
                slot.visit41_turn_history.append(summary.turn_vector_cpu)
                if len(slot.visit41_turn_history) > 16:
                    del slot.visit41_turn_history[: len(slot.visit41_turn_history) - 16]
            self._save_auto_boundary_snapshot(slot)
            post_snap = req.get("save_post_turn_snapshot")
            if post_snap is not None and str(post_snap).strip():
                slot.snapshots.save_snapshot(str(post_snap), slot)
            seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            self._commit_slot_lease(slot, norm_slot_id)
            return {
                "status": "replayed_deflated_turn",
                "seq_len_after": seq_after,
            }
        except BaseException as exc:
            self._poison_slot(slot, f"replay_deflated_turn failed: {exc}")
            raise

    def splice_kv_slot(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Execute `TipOfPhaseExact` or `InteriorCollaredSplice` with exact `KL_H == 0.0`
        (`D-05`, `Plate 14C`: restore `prefix_unchanged` and chunk-prefill `[middle + tail]` with
        zero contaminated SWA tail reuse)."""
        norm_slot_id, slot = self._resolve_slot_and_id(slot_id=kv_slot)
        self._assert_slot_not_poisoned(slot, slot_id=norm_slot_id)
        raw_splice = req.get("splice") if isinstance(req.get("splice"), dict) else req
        if not isinstance(raw_splice, dict) or "regime" not in raw_splice:
            raise ValueError("splice_kv_slot requires a splice specification object")

        regime = str(raw_splice.get("regime", "")).strip().lower()
        if regime not in (
            _pkg.SpliceRegime.TIP_OF_PHASE_EXACT.value,
            _pkg.SpliceRegime.INTERIOR_COLLARED_SPLICE.value,
        ):
            raise ValueError(f"Unsupported ExoSpliceRegime {regime!r}")

        old_len = len(slot.session_token_ids)
        old_banks = (
            list(slot.session_token_banks)
            if len(slot.session_token_banks) == old_len
            else ["Base"] * old_len
        )
        old_pairs = list(zip(old_banks, slot.session_token_ids))

        prefix_unchanged = int(raw_splice.get("prefix_unchanged_tokens", 0))
        old_suffix_start = int(raw_splice.get("old_suffix_start_token", prefix_unchanged))
        new_suffix_start = int(raw_splice.get("new_suffix_start_token", prefix_unchanged))
        collar_req = max(0, int(raw_splice.get("collar_tokens", _pkg.INKLING_COLLAR_TOKENS)))

        if not 0 <= prefix_unchanged <= old_len:
            raise ValueError(f"prefix_unchanged_tokens ({prefix_unchanged}) out of 0..{old_len}")
        if not prefix_unchanged <= old_suffix_start <= old_len:
            raise ValueError(
                f"old_suffix_start_token ({old_suffix_start}) out of {prefix_unchanged}..{old_len}"
            )

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req)
        raw_rep = req.get("replacement_spans") or []
        rep_pairs: list[tuple[str, int]] = []
        for sp in raw_rep:
            b_k = eff_sb.resolve_bank_key(sp.get("bank", _pkg.BASE_BANK))
            for t in sp.get("token_ids") or ():
                rep_pairs.append((b_k, int(t)))

        def _restore_prefix(target_len: int) -> int:
            if target_len == old_len and slot.cache is not None and int(slot.cache.get_seq_length()) == target_len:
                return 0
            best_snap = self._find_best_prefix_snapshot(slot, target_len)
            if best_snap is not None:
                slot.snapshots.restore_snapshot_object(best_snap, slot)
                start_idx = best_snap.seq_len
            else:
                slot.cache = _pkg.create_inkling_loop_cache(self.text_config, device=self.device)
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                slot.compiled_overlay_sha = None
                start_idx = 0
            if start_idx < target_len:
                for b_key, c_ids in _pkg.coalesce_bank_token_pairs(old_pairs[start_idx:target_len]):
                    self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
            return target_len - start_idx

        self._begin_slot_lease(slot, norm_slot_id)
        try:
            if regime == _pkg.SpliceRegime.TIP_OF_PHASE_EXACT.value:
                _restore_prefix(prefix_unchanged)
                if rep_pairs:
                    for b_key, c_ids in _pkg.coalesce_bank_token_pairs(rep_pairs):
                        self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                self._save_auto_boundary_snapshot(slot)
                post_snap = req.get("save_post_splice_snapshot")
                if post_snap is not None and str(post_snap).strip():
                    slot.snapshots.save_snapshot(str(post_snap), slot)
                seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
                self._commit_slot_lease(slot, norm_slot_id)
                return {
                    "status": "kv_slot_spliced",
                    "regime": _pkg.SpliceRegime.TIP_OF_PHASE_EXACT.value,
                    "prefix_unchanged_tokens": prefix_unchanged,
                    "old_suffix_start_token": old_suffix_start,
                    "new_suffix_start_token": new_suffix_start,
                    "collar_recompute_tokens": 0,
                    "tokens_saved": prefix_unchanged,
                    "seq_len_after": seq_after,
                }

            pre_collar_len = min(collar_req, prefix_unchanged)
            expected_mid_len = max(0, new_suffix_start - prefix_unchanged)
            if (
                pre_collar_len > 0
                and len(rep_pairs) >= pre_collar_len + expected_mid_len
                and [tid for _, tid in rep_pairs[:pre_collar_len]]
                == slot.session_token_ids[prefix_unchanged - pre_collar_len : prefix_unchanged]
            ):
                post_prefix_rep = rep_pairs[pre_collar_len:]
            else:
                post_prefix_rep = rep_pairs

            has_explicit_new_suffix = "new_suffix_start_token" in raw_splice
            if new_suffix_start >= prefix_unchanged and len(post_prefix_rep) == expected_mid_len:
                middle_pairs = post_prefix_rep
                tail_pairs = old_pairs[old_suffix_start:]
            elif (
                has_explicit_new_suffix
                and new_suffix_start >= prefix_unchanged
                and len(post_prefix_rep) > expected_mid_len
            ):
                middle_pairs = post_prefix_rep[:expected_mid_len]
                tail_pairs = post_prefix_rep[expected_mid_len:]
            else:
                old_cand_tail = old_pairs[old_suffix_start:]
                common_tail = sum(
                    1
                    for _ in _pkg.itertools.takewhile(
                        lambda ab: ab[0] == ab[1],
                        zip(reversed(post_prefix_rep), reversed(old_cand_tail)),
                    )
                )
                if common_tail > 0:
                    middle_pairs = post_prefix_rep[:-common_tail]
                    tail_pairs = post_prefix_rep[-common_tail:]
                else:
                    middle_pairs = post_prefix_rep
                    tail_pairs = []

            tail_len = len(tail_pairs)
            collar_eff = collar_req if collar_req > 0 else _pkg.INKLING_COLLAR_TOKENS
            prefix_recomputed = _restore_prefix(prefix_unchanged)
            post_snap = req.get("save_post_splice_snapshot")
            post_snap_id = str(post_snap).strip() if post_snap is not None else ""
            is_wm_check = getattr(_pkg, "_is_watermark_snapshot_id", _is_watermark_snapshot_id)
            if post_snap_id and is_wm_check(post_snap_id):
                for b_key, c_ids in _pkg.coalesce_bank_token_pairs(middle_pairs):
                    self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                if tail_pairs:
                    slot.snapshots.save_snapshot(f"{post_snap_id}__pre_tail", slot)
                    for b_key, c_ids in _pkg.coalesce_bank_token_pairs(tail_pairs):
                        self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                    self._save_auto_boundary_snapshot(slot)
                    slot.snapshots.save_snapshot(post_snap_id, slot, pinned=False)
                else:
                    self._save_auto_boundary_snapshot(slot)
                    slot.snapshots.save_snapshot(post_snap_id, slot)
            else:
                for b_key, c_ids in _pkg.coalesce_bank_token_pairs([*middle_pairs, *tail_pairs]):
                    self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                self._save_auto_boundary_snapshot(slot)
                if post_snap_id:
                    slot.snapshots.save_snapshot(post_snap_id, slot)

            seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            collar_recomputed = min(collar_eff, tail_len) if tail_len > 0 else min(collar_eff, prefix_unchanged)
            tokens_saved = max(0, prefix_unchanged - prefix_recomputed)
            self._commit_slot_lease(slot, norm_slot_id)
            return {
                "status": "kv_slot_spliced",
                "regime": "interior_collared_splice",
                "prefix_unchanged_tokens": prefix_unchanged,
                "old_suffix_start_token": old_suffix_start,
                "new_suffix_start_token": new_suffix_start,
                "collar_recompute_tokens": collar_recomputed,
                "tokens_saved": tokens_saved,
                "seq_len_after": seq_after,
            }
        except BaseException as exc:
            self._poison_slot(slot, f"splice_kv_slot failed: {exc}")
            raise

    def probe_patchscopes_passes(self, req: dict[str, Any], *, kv_slot: str | None = None) -> dict[str, Any]:
        """Patch Pass 1 / Pass 2 / Pass 3 hidden state at any cursor into a target inspection prompt."""
        if kv_slot is not None:
            self._assert_slot_not_poisoned(kv_slot)
        return _pkg.run_patchscopes_three_passes(self, req, kv_slot=kv_slot)

    def capture_visit48_sidecar(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        norm_slot_id = _pkg._normalize_kv_slot_id(kv_slot)
        self._assert_slot_not_poisoned(norm_slot_id)
        emit_blob = bool(req.get("emit_output_blob", False))
        raw_path = req.get("output_safetensors_path")
        if not emit_blob and (raw_path is None or not str(raw_path).strip()):
            raise ValueError("capture_visit48_sidecar requires output_safetensors_path or emit_output_blob=True")
        bank = self.resolve_slot_sidecar_bank(slot_id=norm_slot_id, req=req, mutate_slot=False)
        path = (
            self.blob_store.new_temp_path(prefix=".visit48_", suffix=".safetensors")
            if emit_blob else _pkg.Path(raw_path)
        )
        try:
            outcome = _pkg.capture_visit48_safetensors(
                self,
                path,
                site_steps=req.get("site_steps"),
                spans=req.get("spans"),
                top_k_coda_logits=int(req.get("top_k_coda_logits", 16) or 16),
                kv_slot=norm_slot_id,
                payload_grammar=req.get("payload_grammar"),
                sidecar_bank=bank,
            )
            if emit_blob:
                sha256, _ = self.blob_store.commit_local_file(path)
                outcome["output_safetensors_path"] = str(self.blob_store.require_path(sha256))
                outcome["output_blob_sha256"] = sha256
                outcome["sha256"] = sha256
            return {"status": "captured_visit48_sidecar", **outcome}
        finally:
            if emit_blob:
                path.unlink(missing_ok=True)
