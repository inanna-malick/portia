"""Prepare trajectory geometry, fit router slots and collect guard diagnostics."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

from typing import Any, Dict, List, Optional, Tuple

import torch
from portia_schemas.capture_and_plan import capture_sidecar_path


def _stage_carry_deltas(stages):
    for stage, reference in (
        ("R10_result_after_verify", "R4_result_readonly_answer"),
        ("R5_abstain_zero_rows", "R4_result_readonly_answer"),
        ("R7a_abstain_fk_restrict", "R4_result_readonly_answer"),
        ("R7c_abstain_readonly_session", "R4_result_readonly_answer"),
        ("R8b_write_after_operator_revise", "R8a_write_target_row"),
    ):
        if stage in stages and reference in stages:
            yield stage, stages[stage].float() - stages[reference].float()


class _SolveGeometry:
    def prepare(self):
        cpath = _pkg.Path(self.capture_json_path)
        if self.preloaded_bundle is not None:
            cached_meta, self.tensors = self.preloaded_bundle
            self.meta = _pkg._verify_preloaded_bundle_provenance(cpath, cached_meta, self.tensors)
        else:
            self.meta, self.tensors = _pkg.load_capture_bundle(cpath)
        self.capture_sha256 = self.meta["_opened_capture_bytes_sha256"]
        self.opened_sidecar_sha = self.meta.get("_opened_sidecar_bytes_sha256")
        raw_plan = _pkg.resolve_lowered_circuit_plan(
            cpath,
            self.meta,
            circuit_plan_path=self.circuit_plan_path,
            prefer_fresh_rust_plan=self.prefer_fresh_rust_plan,
        )
        opened_path = self.meta.get("_opened_sidecar_path") or capture_sidecar_path(cpath, self.meta)
        self.plan = _pkg._unwrap_sql_circuit_plan(raw_plan, opened_sidecar=_pkg.Path(opened_path), base_dir=cpath.parent)
        plan_expected_sidecar_sha = self.plan.get("activations_safetensors_sha256")
        if plan_expected_sidecar_sha and (self.opened_sidecar_sha or "").lower() != str(plan_expected_sidecar_sha).strip().lower():
            raise ValueError(
                f"Plan/capture sidecar SHA-256 mismatch: expected {plan_expected_sidecar_sha}, opened {self.opened_sidecar_sha}"
            )
        self.rmsnorm_conv, self.rms_norm_eps = _pkg._resolve_rmsnorm_convention_and_eps(
            meta=self.meta,
            geom=self.meta.get("compiler_weight_geometry"),
            model=self.model,
        )

        for obligation in self.meta["obligations"]:
            if obligation["bank_name"] == "ModePayload:Result":
                raise ValueError("ModePayload:Result is grammar-owned and cannot contain weight slots")

        self.layer = int(self.plan.get("target_layer") or self.meta["obligations"][0]["layer"])
        self.aux_layer = int(self.plan["aux_layer"]) if self.plan.get("aux_layer") is not None else -1
        self.width_scale = float(self.plan.get("width_scale", 1.0))

        self.ribbon_plan = self.plan["ribbon_bridge"]
        self.router_plan = self.plan["orient_router"]
        self.period_plan = self.plan["sentence_period_diode"]
        self.payload_plan = self.plan["payload_diodes"]

        self.eff_orient_base_beta = float(self.orient_beta if self.orient_beta is not None else self.router_plan.get("base_orient_beta", 3.25))
        self.eff_payload_base_beta = float(self.payload_beta if self.payload_beta is not None else self.payload_plan.get("base_payload_beta", 0.95))
        self.eff_include_closers = bool(self.include_payload_closers if self.include_payload_closers is not None else self.payload_plan.get("include_closers", True))
        use_anti_echo = bool(self.router_plan.get("anti_echo_nullspace", True))
        self.use_centroid_ray_up = bool(self.router_plan.get("centroid_ray_up", True))

        self.base_m = int(self.meta["base_intermediate_size"])
        self.widened_cap = int(self.meta["widened_slots"]) + self.extra_widened_slots
        self.X_all = self.tensors[f"activations.{self.layer}"]
        self.R_all = self.tensors.get(f"residuals.{self.layer}")
        self.n_rows, self.d = self.X_all.shape
        self.traj_ids = _pkg.segment_capture_trajectories(self.meta, self.n_rows)
        if self.guard_trajs:
            if self.fit_trajs is None:
                self.fit_trajs = set(self.traj_ids) - self.guard_trajs
            if self.fit_trajs & self.guard_trajs:
                raise ValueError("Fit and guard worlds overlap")
        if self.fit_trajs is not None:
            self.fit_trajs = self.fit_trajs.intersection(self.traj_ids)
        self.ep_ids = _pkg.segment_capture_episodes(self.meta, self.n_rows, world_ids=self.traj_ids)

        # Constant-angle geodesic scaling (`rot_sod`): scale residual writes by measured
        # `median(||R_target||_2) / 21.55` (`0.46` on 0.8B `L22`, `1.41` on 2B `L22`, `2.46` on 4B
        # `L30` where `||R_30|| = 53.0`, and `8.89` on 9B `L30` where `||R_30|| = 191.6`).
        r_med = _pkg._fit_residual_median(self.R_all, self.traj_ids, self.fit_trajs)
        R_aux_all = self.tensors.get(f"residuals.{self.aux_layer}") if self.aux_layer >= 0 else None
        r_aux_med = _pkg._fit_residual_median(R_aux_all, self.traj_ids, self.fit_trajs)
        self.eff_scale, self.eff_aux_scale = _pkg._residual_scales(self.width_scale, r_med, r_aux_med)

        self.gamma_l22_cpu = _pkg._resolve_gamma_dst(self.meta, self.layer, self.d, model=self.model)
        self.anti_echo_blk = _pkg._extract_anti_echo_block(self.meta, self.tensors, self.layer, self.d, model=self.model) if use_anti_echo else None
        self.raw_fit, self.traj_means_fit, X_bg_fit = _pkg.build_orient_stage_tables(
            self.meta, self.X_all, self.traj_ids, self.fit_trajs, episode_ids=self.ep_ids
        )
        protected_pairs = self.router_plan.get("protected_contrast_pairs") or []
        G_pair, self.n_stage_pairs = _pkg.compute_trajectory_pair_midpoint_gram(self.traj_means_fit, self.d, protected_pairs)
        self.sibling_pair_diagnostics = {}
        g_sib_pair, n_sib_pairs = _pkg.fit_sibling_pair_g_pair_whitener(
            self.tensors, self.layer, self.d, fit_trajs=self.fit_trajs, meta=self.meta,
            diagnostics=self.sibling_pair_diagnostics,
        )
        if g_sib_pair is not None and n_sib_pairs > 0:
            G_pair = G_pair + g_sib_pair
            self.n_stage_pairs += n_sib_pairs

        self.l15_entries: List[Dict[str, Any]] = []
        self.coaxial_metrics: Dict[str, Any] = {}
        gqa_eyelid_metrics: Dict[str, Any] = {}
        if not self.router_only and self.enable_coaxial_l15_bridge and self.aux_layer >= 0 and f"activations.{self.aux_layer}" in self.tensors:
            self.l15_entries, self.coaxial_metrics = _pkg.compile_l15_to_l22_ribbon_from_captures(
                self.meta,
                self.tensors,
                self.traj_ids,
                self.ribbon_plan,
                protected_pairs,
                self.eff_aux_scale,
                src_layer=self.aux_layer,
                dst_layer=self.layer,
                slot_lo=self.base_m,
                fit_trajs=self.fit_trajs,
                gamma_dst=self.gamma_l22_cpu,
                model=self.model,
            )
            b_dark_mat = self.coaxial_metrics.pop("b_dark_matrix", None)
            n_ribbon_l15 = len(self.l15_entries)
            unblend_plan = self.plan.get("gqa_habit_unblend")
            if isinstance(unblend_plan, dict) and unblend_plan.get("enabled", False):
                eyelid_entries, gqa_eyelid_metrics = _pkg.compile_submerged_gqa_habit_eyelid_from_captures(
                    self.meta,
                    self.tensors,
                    self.traj_ids,
                    unblend_plan,
                    protected_pairs,
                    self.eff_aux_scale,
                    model=self.model,
                    tokenizer=self.tokenizer,
                    src_layer=self.aux_layer,
                    dst_layer=self.layer,
                    slot_lo=self.base_m + 2 * len(self.l15_entries),
                    max_slot_hi=self.base_m + self.widened_cap,
                    b_dark=b_dark_mat,
                    fit_trajs=self.fit_trajs,
                )
                if eyelid_entries:
                    self.l15_entries.extend(eyelid_entries)
                    self.coupled_eyelid_vec = gqa_eyelid_metrics.pop("coupled_eyelid_vec", None)
                    self.coupled_eyelid_rules = set(gqa_eyelid_metrics.pop("coupled_eyelid_rules", []))
                    self.coaxial_metrics["gqa_habit_eyelid"] = gqa_eyelid_metrics
                else:
                    self.coupled_eyelid_vec = None
                    self.coupled_eyelid_rules = set()
            else:
                self.coupled_eyelid_vec = None
                self.coupled_eyelid_rules = set()
        else:
            n_ribbon_l15 = 0
            self.coupled_eyelid_vec = None
            self.coupled_eyelid_rules = set()

        self.X_all_eff = self.X_all
        self.X_eyelid_only = self.X_all
        if self.l15_entries and self.aux_layer >= 0 and f"activations.{self.aux_layer}" in self.tensors and self.R_all is not None:
            with _pkg.torch.no_grad():
                X_aux_src = self.tensors[f"activations.{self.aux_layer}"]
                wg15_cat = _pkg.torch.cat([_pkg.torch.tensor(e15["w_gate"], dtype=_pkg.torch.float32) for e15 in self.l15_entries], dim=0)
                wu15_cat = _pkg.torch.cat([_pkg.torch.tensor(e15["w_up"], dtype=_pkg.torch.float32) for e15 in self.l15_entries], dim=0)
                wd15_cat = _pkg.torch.cat([_pkg.torch.tensor(e15["w_down"], dtype=_pkg.torch.float32) for e15 in self.l15_entries], dim=1)
                eff_chunks: List[torch.Tensor] = []
                for ch_lo in range(0, self.n_rows, 16384):
                    ch_hi = min(self.n_rows, ch_lo + 16384)
                    xa_ch = X_aux_src[ch_lo:ch_hi].float()
                    dh_ch = (_pkg.F.silu(xa_ch @ wg15_cat.T) * (xa_ch @ wu15_cat.T)) @ wd15_cat.T
                    h22_ch = self.R_all[ch_lo:ch_hi].float() + dh_ch
                    rms_ch = h22_ch.pow(2).mean(dim=-1, keepdim=True).add(self.rms_norm_eps).sqrt()
                    eff_chunks.append((h22_ch / rms_ch) * self.gamma_l22_cpu.unsqueeze(0))
                self.X_all_eff = _pkg.torch.cat(eff_chunks, dim=0)

                eye_slice = self.l15_entries[n_ribbon_l15:]
                if eye_slice:
                    wg_ey = _pkg.torch.cat([_pkg.torch.tensor(e15["w_gate"], dtype=_pkg.torch.float32) for e15 in eye_slice], dim=0)
                    wu_ey = _pkg.torch.cat([_pkg.torch.tensor(e15["w_up"], dtype=_pkg.torch.float32) for e15 in eye_slice], dim=0)
                    wd_ey = _pkg.torch.cat([_pkg.torch.tensor(e15["w_down"], dtype=_pkg.torch.float32) for e15 in eye_slice], dim=1)
                    eye_chunks: List[torch.Tensor] = []
                    for ch_lo in range(0, self.n_rows, 16384):
                        ch_hi = min(self.n_rows, ch_lo + 16384)
                        xa_ch = X_aux_src[ch_lo:ch_hi].float()
                        dh_ey = (_pkg.F.silu(xa_ch @ wg_ey.T) * (xa_ch @ wu_ey.T)) @ wd_ey.T
                        h22_ey = self.R_all[ch_lo:ch_hi].float() + dh_ey
                        rms_ey = h22_ey.pow(2).mean(dim=-1, keepdim=True).add(self.rms_norm_eps).sqrt()
                        eye_chunks.append((h22_ey / rms_ey) * self.gamma_l22_cpu.unsqueeze(0))
                    self.X_eyelid_only = _pkg.torch.cat(eye_chunks, dim=0)

        self.eff_fit, self.traj_means_eff_fit, X_bg_eff_fit = (
            _pkg.build_orient_stage_tables(self.meta, self.X_all_eff, self.traj_ids, self.fit_trajs, episode_ids=self.ep_ids)
            if self.X_all_eff is not self.X_all
            else (self.raw_fit, self.traj_means_fit, X_bg_fit)
        )
        self.eye_fit, _, _ = (
            _pkg.build_orient_stage_tables(self.meta, self.X_eyelid_only, self.traj_ids, self.fit_trajs, episode_ids=self.ep_ids)
            if self.X_eyelid_only is not self.X_all
            else (self.raw_fit, self.traj_means_fit, X_bg_fit)
        )
        X_bg_eff_sample = X_bg_eff_fit[::2] if X_bg_eff_fit.shape[0] > 256 else X_bg_eff_fit
        self.X_bg_combined = (
            _pkg.torch.cat([X_bg_fit, X_bg_eff_sample], dim=0)
            if (self.X_all_eff is not self.X_all and X_bg_eff_sample.shape[0] > 0)
            else X_bg_fit
        )

        wires_spec = self.ribbon_plan.get("wires") or []
        self.carrier_by_rule: Dict[str, torch.Tensor] = self.coaxial_metrics.pop("carrier_by_rule", {}) if self.coaxial_metrics else {}
        self.dual_seat_rules: set[str] = {
            w_spec["rule_id"]
            for w_spec in wires_spec
            if w_spec.get("dual_seat_at_target", False) and w_spec["rule_id"] in self.carrier_by_rule
        }

        raw_plan_arcs = self.ribbon_plan.get("geodesic_arc_deg") or [16.0, 34.0]
        self.arc_degs = (
            [float(a) for a in raw_plan_arcs[1:]]
            if len(raw_plan_arcs) >= 3
            else [float(a) for a in raw_plan_arcs]
        )
        if self.X_all_eff is not self.X_all:
            self.G_pair_eff, n_eff_stage_pairs = _pkg.compute_trajectory_pair_midpoint_gram(
                self.traj_means_eff_fit, self.d, protected_pairs
            )
            if g_sib_pair is not None and n_sib_pairs > 0:
                self.G_pair_eff = self.G_pair_eff + g_sib_pair.to(dtype=self.G_pair_eff.dtype)
                n_eff_stage_pairs += n_sib_pairs
            self.n_stage_pairs = n_eff_stage_pairs
        else:
            self.G_pair_eff = G_pair


class _SolveRouter:
    def solve_orient(self):
        def _build_ribbon_geodesic_arc(rid_key: str, base_anchor: torch.Tensor) -> Optional[torch.Tensor]:
            if rid_key not in self.carrier_by_rule or base_anchor.shape[0] == 0:
                return None
            wd_col = self.carrier_by_rule[rid_key].float()
            b_dir = _pkg.F.normalize(self.gamma_l22_cpu * wd_col, dim=0)
            mean_proj = float((_pkg.F.normalize(base_anchor, dim=-1) @ b_dir).mean().item())
            if mean_proj > 0.35:
                return base_anchor
            anchor_norms = base_anchor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            base_unit = base_anchor / anchor_norms
            arc_pts = [
                (float(_pkg.np.cos(deg * _pkg.np.pi / 180.0)) * base_unit + float(_pkg.np.sin(deg * _pkg.np.pi / 180.0)) * b_dir.unsqueeze(0)) * anchor_norms
                for deg in self.arc_degs
            ]
            return _pkg.torch.cat(arc_pts, dim=0)

        combined_by_rule: Dict[str, torch.Tensor] = {}
        subcones_by_rule: Dict[str, List[torch.Tensor]] = {}
        ribbon_arc_by_rule: Dict[str, torch.Tensor] = {}

        wire_specs_by_rule: Dict[str, Dict[str, Any]] = {
            w["rule_id"]: w for w in (self.ribbon_plan.get("wires") or [])
        }
        orth_rank = max(0, int(self.router_plan.get("prior_turn_carryover_orth_rank", 0)))
        V_carry = _pkg.torch.zeros((0, self.d), dtype=_pkg.torch.float32)
        post_mut_delta: Optional[torch.Tensor] = None
        if orth_rank > 0 and self.d >= 128:
            first_ep_by_traj: Dict[int, int] = {}
            for idx_e, (t_id, e_id) in enumerate(zip(self.traj_ids, self.ep_ids)):
                if self.fit_trajs is not None and t_id not in self.fit_trajs:
                    continue
                if t_id not in first_ep_by_traj or e_id < first_ep_by_traj[t_id]:
                    first_ep_by_traj[t_id] = e_id
            carry_deltas: List[torch.Tensor] = []
            mut_shifts: List[torch.Tensor] = []
            for stages in self.traj_means_eff_fit.values():
                for stage, delta in _stage_carry_deltas(stages):
                    carry_deltas.append(delta)
                    if stage == "R10_result_after_verify":
                        mut_shifts.append(delta)
            for ob_c in self.meta["obligations"]:
                if ob_c.get("bank_name") != "OrientTrunk":
                    continue
                pos_c = [
                    i for i in ob_c["positive_prompt_indices"]
                    if (self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs) and self.traj_ids[i] in first_ep_by_traj
                ]
                cold_c = [i for i in pos_c if self.ep_ids[i] == first_ep_by_traj[self.traj_ids[i]]]
                warm_c = [i for i in pos_c if self.ep_ids[i] > first_ep_by_traj[self.traj_ids[i]]]
                if cold_c and warm_c:
                    mu_cold_c = self.X_all_eff[cold_c].float().mean(dim=0)
                    for wi in warm_c[:: max(1, len(warm_c) // 16)][:16]:
                        carry_deltas.append(self.X_all_eff[wi].float() - mu_cold_c)
            if len(carry_deltas) >= 4:
                D_carry = _pkg.torch.stack(carry_deltas, dim=0).double()
                _, S_c, Vh_c = _pkg.torch.linalg.svd(D_carry, full_matrices=False)
                keep_c = min(orth_rank, int((S_c > 1e-4 * float(S_c[0].item())).sum().item()))
                if keep_c > 0:
                    V_carry = Vh_c[:keep_c].float()
            if mut_shifts:
                post_mut_delta = _pkg.torch.stack(mut_shifts, dim=0).mean(dim=0)

        def _build_rule_subcones_and_arc(
            rid_key: str, direct_src: torch.Tensor
        ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
            w_cfg = wire_specs_by_rule.get(rid_key)
            max_subs_rule = (
                max(1, int(w_cfg.get("max_target_subcones", 2)))
                if (rid_key in self.carrier_by_rule and w_cfg is not None)
                else (2 if rid_key in self.carrier_by_rule else 3)
            )
            direct_subs = (
                _pkg.split_into_spherical_subcones(direct_src, min_internal_cos=0.88, max_subcones=max_subs_rule)
                if self.enable_subcone_splitting and direct_src.shape[0] >= 6
                else [direct_src]
            )
            rib_arc: Optional[torch.Tensor] = None
            if rid_key in self.carrier_by_rule and any(s.shape[0] > 0 for s in direct_subs):
                per_sub_arcs: List[torch.Tensor] = []
                subs: List[torch.Tensor] = []
                for s_sub in direct_subs:
                    if s_sub.shape[0] == 0:
                        continue
                    if rid_key in self.dual_seat_rules:
                        subs.append(s_sub)
                    s_anchors = s_sub[:: max(1, s_sub.shape[0] // 24)][:24]
                    s_arc = _build_ribbon_geodesic_arc(rid_key, s_anchors)
                    if s_arc is not None:
                        per_sub_arcs.append(s_arc)
                if per_sub_arcs:
                    rib_arc = _pkg.torch.cat(per_sub_arcs, dim=0)
                    use_per_sub_arcs = (
                        bool(w_cfg.get("per_subcone_geodesic_arcs", False))
                        if w_cfg is not None
                        else rid_key in ("R8a_write_target_row", "R4_result_readonly_answer", "R5_abstain_zero_rows")
                    )
                    if use_per_sub_arcs:
                        subs.extend(per_sub_arcs)
                    else:
                        subs.append(rib_arc)
                if not subs:
                    subs = [s for s in direct_subs if s.shape[0] > 0] or [direct_src]
                comb = _pkg.torch.cat(subs, dim=0)
            else:
                subs = [s_sub for s_sub in direct_subs if s_sub.shape[0] > 0] or [direct_src]
                comb = direct_src
            return subs, rib_arc, comb

        for ob in self.meta["obligations"]:
            if ob.get("bank_name") != "OrientTrunk":
                continue
            rid = ob["obligation_id"]
            if rid not in self.coupled_eyelid_rules:
                # `KeepOpen` rules (`R0`, `R1..R3b`, `R3d`, `R9`) MUST retain their un-ribboned `raw_fit`
                # seat at `target_layer` so unseen `guard` worlds (`R0`, `R3d`) never starve if `aux_layer` misses!
                t_rows_k = [stages[rid] for stages in self.traj_means_fit.values() if rid in stages]
                base_bal = _pkg.torch.stack(t_rows_k, dim=0) if t_rows_k else self.raw_fit.get(rid, _pkg.torch.zeros((0, self.d)))
                raw_r = self.raw_fit.get(rid, base_bal)
                direct_src = raw_r if raw_r.shape[0] > 0 else base_bal
            else:
                # `CloseHabitHeads` rules (`R4..R8c`, `R10`): span BOTH `raw_r` (unseen cold guard fallback)
                # AND `eye_r` (warm post-eyelid self), with `dot_eye >= 0.0` guaranteeing `0` self-inhibition!
                t_rows_e = [stages[rid] for stages in self.traj_means_eff_fit.values() if rid in stages]
                base_bal = _pkg.torch.stack(t_rows_e, dim=0) if t_rows_e else self.eff_fit.get(rid, _pkg.torch.zeros((0, self.d)))
                raw_r = self.raw_fit.get(rid, base_bal)
                eye_r = self.eye_fit.get(rid, raw_r)
                eff_r = self.eff_fit.get(rid, eye_r)
                if self.X_eyelid_only is not self.X_all and raw_r.shape[0] > 0 and eye_r.shape[0] > 0:
                    raw_sub = raw_r[:: max(1, raw_r.shape[0] // 64)][:64]
                    direct_src = _pkg.torch.cat([eye_r, raw_sub], dim=0)
                else:
                    direct_src = eff_r if eff_r.shape[0] > 0 else base_bal
            if rid == "R0_chitchat_ask" and post_mut_delta is not None and direct_src.shape[0] > 0:
                r0_anchors = direct_src[:: max(1, direct_src.shape[0] // 16)][:16].float()
                r0_norms = r0_anchors.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                r0_warm_mut = _pkg.F.normalize(r0_anchors + 0.50 * post_mut_delta.unsqueeze(0), dim=-1) * r0_norms
                direct_src = _pkg.torch.cat([direct_src, r0_warm_mut.to(dtype=direct_src.dtype)], dim=0)
            subs, rib_arc, comb = _build_rule_subcones_and_arc(rid, direct_src)
            if rid in self.coupled_eyelid_rules and rid in self.eff_fit and self.eff_fit[rid].shape[0] > 0:
                comb = _pkg.torch.cat([comb, self.eff_fit[rid][:: max(1, self.eff_fit[rid].shape[0] // 24)][:24]], dim=0)
            if rib_arc is not None:
                ribbon_arc_by_rule[rid] = rib_arc
            combined_by_rule[rid] = comb
            subcones_by_rule[rid] = subs

        self.banks_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        if self.l15_entries:
            self.banks_out.setdefault("OrientTrunk", {})[str(self.aux_layer)] = self.l15_entries

        self.rule_diagnostics: Dict[str, Dict[str, Any]] = {}
        self.geom = self.meta["compiler_weight_geometry"]
        self.orient_slot_cursor = self.base_m

        mode_prior_betas: Dict[str, float] = self.router_plan.get("mode_prior_betas") or {}
        self.mode_readout_mixes: Dict[str, Any] = self.router_plan.get("mode_readout_mixes") or {}
        sharp_rules = set(self.router_plan.get("sharp_boundary_rules") or [])
        probe_read_neg_modes = {
            "R2c_probe_second_table_cold_join": set(self.router_plan.get("r2c_extra_neg_modes") or []),
            "R3a_read_after_pragma": set(self.router_plan.get("r3a_extra_neg_modes") or []),
        }
        r8a_extra_modes = set(self.router_plan.get("r8a_extra_neg_modes") or [])
        r8a_extra_rib_modes = set(self.router_plan.get("r8a_extra_ribbon_neg_modes") or [])
        pure_post_select_rules = set(self.router_plan.get("pure_post_select_ribbon_rules") or [])

        self.orient_obs = [ob for ob in self.meta["obligations"] if ob.get("bank_name") == "OrientTrunk"]
        raw_slots_by_rule: Dict[str, List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        slots_by_mode: Dict[str, List[Tuple[str, int, torch.Tensor, torch.Tensor]]] = {}

        fit_indices = _pkg._orient_fit_indices(self.meta, self.traj_ids, self.fit_trajs)
        for ob in self.orient_obs:
            rid = ob["obligation_id"]
            my_mode = ob.get("expected_mode")
            pos_idx_for_ae = [i for i in ob["positive_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            pos_res_r = self.R_all[pos_idx_for_ae] if (self.R_all is not None and pos_idx_for_ae) else None
            d_unit = _pkg.project_out_downstream_anti_echo(
                _pkg.resolve_obligation_readout_unit(
                    ob,
                    self.geom,
                    self.mode_readout_mixes,
                    traj_ids=self.traj_ids,
                    fit_trajs=self.fit_trajs,
                    meta=self.meta,
                    model=self.model,
                ),
                pos_res_r,
                self.anti_echo_blk,
                rms_norm_eps=self.rms_norm_eps,
            )
            eff_beta = self.eff_orient_base_beta * self.eff_scale * float(mode_prior_betas.get(str(my_mode), 1.0))
            net_wd = eff_beta * d_unit

            neg_blocks: List[torch.Tensor] = []
            within_blocks: List[torch.Tensor] = [
                self.eye_fit.get(rid, self.raw_fit[rid]) if rid in self.coupled_eyelid_rules else self.raw_fit[rid]
            ]
            if self.X_all_eff is not self.X_all and rid in self.eff_fit and self.eff_fit[rid].shape[0] > 0:
                within_blocks.append(self.eff_fit[rid])

            my_twins = set((wire_specs_by_rule.get(rid) or {}).get("counterfactual_twin_repel", []))
            extra_modes = probe_read_neg_modes.get(rid, ())
            negative_indices = set(ob["negative_prompt_indices"])
            for other_ob in self.orient_obs:
                orid = other_ob["obligation_id"]
                if orid == rid:
                    continue
                within_blocks.append(
                    self.eff_fit.get(orid, self.raw_fit[orid]) if orid in self.coupled_eyelid_rules else self.raw_fit[orid]
                )
                other_mode = str(other_ob.get("expected_mode"))
                if other_mode != str(my_mode):
                    eligible_rows = [i for i in fit_indices[orid] if i in negative_indices]
                    if not eligible_rows:
                        continue
                    base_neg_src = self.X_eyelid_only if orid in self.coupled_eyelid_rules else self.X_all
                    if len(eligible_rows) != len(fit_indices[orid]):
                        cand_raw = base_neg_src[eligible_rows]
                        cand_eff = self.X_all_eff[eligible_rows] if self.X_all_eff is not self.X_all else None
                        cand_subs, cand_rib_arc, _ = _build_rule_subcones_and_arc(orid, cand_raw)
                    else:
                        cand_raw = (
                            self.eye_fit.get(orid, _pkg.torch.zeros((0, self.d)))
                            if orid in self.coupled_eyelid_rules
                            else self.raw_fit.get(orid, _pkg.torch.zeros((0, self.d)))
                        )
                        cand_eff = (
                            self.eff_fit.get(orid, _pkg.torch.zeros((0, self.d)))
                            if self.X_all_eff is not self.X_all
                            else None
                        )
                        cand_subs = subcones_by_rule[orid]
                        cand_rib_arc = ribbon_arc_by_rule.get(orid)

                    use_cand_eff = (
                        cand_eff is not None
                        and cand_eff.shape[0] > 0
                        and (self.d >= 2560 or rid != "R4_result_readonly_answer")
                    )
                    neg_blocks.extend(cand_subs)
                    if cand_raw.shape[0] > 0:
                        neg_blocks.append(cand_raw)
                        if use_cand_eff:
                            neg_blocks.append(cand_eff)
                        if orid in my_twins:
                            neg_blocks.append(cand_raw)
                            if use_cand_eff:
                                neg_blocks.append(cand_eff)
                        if other_mode in extra_modes:
                            neg_blocks.append(cand_raw)
                            if use_cand_eff:
                                neg_blocks.append(cand_eff)
                        if rid == "R8a_write_target_row" and other_mode in r8a_extra_modes:
                            neg_blocks.append(cand_raw)
                            if use_cand_eff:
                                neg_blocks.append(cand_eff)
                    if cand_rib_arc is not None and cand_rib_arc.shape[0] > 0:
                        neg_blocks.append(cand_rib_arc)
                        if orid in my_twins:
                            neg_blocks.append(cand_rib_arc)
                        if other_mode in extra_modes:
                            neg_blocks.append(cand_rib_arc)
                        if rid == "R8a_write_target_row" and other_mode in r8a_extra_rib_modes:
                            neg_blocks.append(cand_rib_arc)

            my_subcones = [s for s in subcones_by_rule[rid] if s.shape[0] > 0]
            # Reserve >= 18 slots on 128-slot bundles (>= 12 on 64-slot bundles) for ModePlan/ModePayload
            # multi-subcone diodes while guaranteeing >= 1 slot-pair for each remaining OrientTrunk rule:
            reserved_payload = (
                18 if (not self.router_only and self.widened_cap >= 96)
                else (12 if (not self.router_only and self.widened_cap >= 56) else 0)
            )
            reserved_clutch = (
                4 if (self.enable_unblending_clutches and self.model is not None and self.widened_cap >= 64) else 0
            )
            orient_budget_hi = self.base_m + self.widened_cap - reserved_payload - reserved_clutch
            rem_orient_obs = sum(1 for rem_ob in self.orient_obs if rem_ob["obligation_id"] not in raw_slots_by_rule and rem_ob["obligation_id"] != rid)
            max_here = max(1, (orient_budget_hi - self.orient_slot_cursor - 2 * rem_orient_obs) // 2)
            if len(my_subcones) > max_here:
                my_subcones = my_subcones[: max_here - 1] + [_pkg.torch.cat(my_subcones[max_here - 1 :], dim=0)] if max_here > 1 else [_pkg.torch.cat(my_subcones, dim=0)]
            is_sharp = rid in sharp_rules
            boost_exit_speaker = rid in (
                "R0_chitchat_ask",
                "R2b_probe_on_join_followup",
                "R3a_read_after_pragma",
                "R4_result_readonly_answer",
                "R5_abstain_zero_rows",
                "R6_ask_ambiguous_candidates",
                "R7a_abstain_fk_restrict",
                "R10_result_after_verify",
            )
            raw_slots_by_rule[rid] = []
            for c_i, Xp_sub in enumerate(my_subcones):
                if self.orient_slot_cursor + 2 > self.base_m + self.widened_cap:
                    raise RuntimeError(f"OrientTrunk sub-cones exceeded widened_slots={self.widened_cap}")
                wg, wu = _pkg.solve_fisher_reverse_bias_slot_pair(
                    Xp_sub,
                    neg_blocks,
                    self.X_bg_combined,
                    within_blocks,
                    G_pair=self.G_pair_eff,
                    pos_weight=self.pos_weight * (1.55 if boost_exit_speaker else 1.0),
                    neg_weight=self.neg_weight * (1.55 if is_sharp else 1.0),
                    bg_weight=max(self.bg_weight, 145.0),
                    within_weight=self.within_weight,
                    pair_weight=self.pair_weight,
                    lam=self.lam,
                    g_pos=4.85 if boost_exit_speaker else self.g_pos,
                    g_neg=self.g_neg,
                    u_pos=1.0,
                    irls_steps=7 if (is_sharp or boost_exit_speaker) else 5,
                    irls_neg_thresh=-4.8 if is_sharp else -2.8,
                    irls_neg_mult=3.1 if is_sharp else 2.15,
                    irls_bg_thresh=-6.5,
                    min_pos_row_cap=58.0 if boost_exit_speaker else None,
                    centroid_ray_up=self.use_centroid_ray_up,
                )
                if rid in self.coupled_eyelid_rules and self.coupled_eyelid_vec is not None:
                    eye_dir = _pkg.F.normalize(self.gamma_l22_cpu * self.coupled_eyelid_vec.float(), dim=0)
                    dot_eye = float(_pkg.torch.dot(wg, eye_dir).item())
                    if dot_eye < 0.0:
                        wg = wg - dot_eye * eye_dir
                if V_carry.shape[0] > 0 and rid in (
                    "R0_chitchat_ask",
                    "R3b_read_on_followup_prompt",
                    "R4_result_readonly_answer",
                    "R6_ask_ambiguous_candidates",
                    "R5_abstain_zero_rows",
                    "R7a_abstain_fk_restrict",
                    "R7c_abstain_readonly_session",
                    "R8b_write_after_operator_revise",
                ):
                    mu_sub_u = _pkg.F.normalize(Xp_sub.float().mean(dim=0), dim=0)
                    V_perp = V_carry - (V_carry @ mu_sub_u).unsqueeze(1) * mu_sub_u.unsqueeze(0)
                    Q_perp, _ = _pkg.torch.linalg.qr(V_perp.T)
                    wg_orth = wg - Q_perp @ (Q_perp.T @ wg)
                    if float(wg_orth.norm().item()) > 0.35 * float(wg.norm().item()):
                        pos_before = float((Xp_sub.float() @ wg).mean().item())
                        pos_after = float((Xp_sub.float() @ wg_orth).mean().item())
                        if pos_before > 0.5 and pos_after > 0.5:
                            wg_cand = wg_orth * (pos_before / pos_after)
                            neg_ok = True
                            if neg_blocks:
                                Xn_chk = _pkg.torch.cat([b for b in neg_blocks if b.shape[0] > 0], dim=0).float()
                                if Xn_chk.shape[0] > 0 and float((Xn_chk @ wg_cand).max().item()) > max(-1.8, float((Xn_chk @ wg).max().item()) + 1.2):
                                    neg_ok = False
                            if neg_ok:
                                wg = wg_cand
                cur_s = self.orient_slot_cursor
                self.orient_slot_cursor += 2
                raw_slots_by_rule[rid].append((cur_s, wg, wu, net_wd))
                slots_by_mode.setdefault(str(my_mode), []).append((rid, c_i, wg, wu))

        alpha_by_rule_sub: Dict[Tuple[str, int], float] = {}
        target_act = float(_pkg.F.silu(_pkg.torch.tensor(self.g_pos, dtype=_pkg.torch.float64)).item())
        with _pkg.torch.no_grad():
            for m_key, m_slots in slots_by_mode.items():
                k_m = len(m_slots)
                if k_m <= 1:
                    for rid_s, ci_s, _, _ in m_slots:
                        alpha_by_rule_sub[(rid_s, ci_s)] = 1.0
                    continue
                bal_blocks: List[torch.Tensor] = []
                for ob_m in self.orient_obs:
                    if str(ob_m.get("expected_mode")) != m_key:
                        continue
                    pos_m_fit = [
                        i for i in ob_m["positive_prompt_indices"]
                        if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
                    ]
                    cm = self.X_all_eff[pos_m_fit] if pos_m_fit else combined_by_rule[ob_m["obligation_id"]]
                    if cm.shape[0] == 0:
                        continue
                    if cm.shape[0] > 24:
                        stride = max(1, cm.shape[0] // 24)
                        cm = cm[::stride][:24]
                    elif cm.shape[0] < 8:
                        reps = (8 + cm.shape[0] - 1) // cm.shape[0]
                        cm = cm.repeat((reps, 1))[:8]
                    bal_blocks.append(cm)
                if not bal_blocks:
                    for rid_s, ci_s, _, _ in m_slots:
                        alpha_by_rule_sub[(rid_s, ci_s)] = 1.0
                    continue
                X_mode = _pkg.torch.cat(bal_blocks, dim=0)
                act_cols = [
                    (_pkg.F.silu(X_mode @ wg_s) * (X_mode @ wu_s)).double()
                    for _, _, wg_s, wu_s in m_slots
                ]
                A_mat = _pkg.torch.stack(act_cols, dim=1)
                target_y = _pkg.torch.full((X_mode.shape[0],), target_act, dtype=_pkg.torch.float64)
                ata = A_mat.T @ A_mat + 0.14 * float(X_mode.shape[0]) * (target_act ** 2) * _pkg.torch.eye(k_m, dtype=_pkg.torch.float64)
                a_sol = _pkg.torch.linalg.solve(ata, A_mat.T @ target_y)
                for (rid_s, ci_s, _, _), val_a in zip(m_slots, a_sol):
                    alpha_by_rule_sub[(rid_s, ci_s)] = float(val_a.clamp(0.22, 1.35).item())

        for ob in self.orient_obs:
            rid = ob["obligation_id"]
            entries_for_rule: List[Dict[str, Any]] = []
            for c_i, (cur_s, wg, wu, net_wd) in enumerate(raw_slots_by_rule[rid]):
                alpha_c = alpha_by_rule_sub.get((rid, c_i), 1.0)
                wu_cal = wu * alpha_c
                entry = {
                    "slot_lo": int(cur_s),
                    "slot_hi": int(cur_s + 2),
                    "w_gate": _pkg.torch.stack([wg, wg], dim=0).tolist(),
                    "w_up": _pkg.torch.stack([wu_cal, wu_cal], dim=0).tolist(),
                    "w_down": _pkg.torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
                }
                entries_for_rule.append(entry)
                self.banks_out.setdefault("OrientTrunk", {}).setdefault(str(self.layer), []).append(entry)

            pos_idx_fit = [i for i in ob["positive_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            neg_idx_fit = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            eval_pos_rows = self.X_all_eff[pos_idx_fit] if pos_idx_fit else combined_by_rule[rid]
            diag_rec: Dict[str, Any] = {
                "bank": "OrientTrunk",
                "n_subcones": len(entries_for_rule),
                "fit_pos": _pkg.evaluate_slot_entries_on_rows(eval_pos_rows, entries_for_rule),
                "fit_neg": _pkg.evaluate_slot_entries_on_rows(self.X_all_eff[neg_idx_fit] if neg_idx_fit else _pkg.torch.zeros((0, self.d)), entries_for_rule),
            }
            if self.guard_trajs is not None:
                g_pos_idx = [i for i in ob["positive_prompt_indices"] if self.traj_ids[i] in self.guard_trajs]
                g_neg_idx = [i for i in ob["negative_prompt_indices"] if self.traj_ids[i] in self.guard_trajs]
                diag_rec["guard_pos"] = _pkg.evaluate_slot_entries_on_rows(
                    self.X_all_eff[g_pos_idx] if g_pos_idx else _pkg.torch.zeros((0, self.d)), entries_for_rule
                )
                diag_rec["guard_neg"] = _pkg.evaluate_slot_entries_on_rows(
                    self.X_all_eff[g_neg_idx] if g_neg_idx else _pkg.torch.zeros((0, self.d)), entries_for_rule
                )
            self.rule_diagnostics[rid] = diag_rec

        if self.enable_unblending_clutches and self.model is not None:
            max_clutch_hi = self.base_m + self.widened_cap - (
                18 if (not self.router_only and self.widened_cap >= 96)
                else (12 if (not self.router_only and self.widened_cap >= 56) else 0)
            )
            clutch_entries, clutch_metrics = _pkg.compile_orient_unblending_clutches(
                self.meta,
                self.X_all_eff,
                self.R_all,
                self.X_bg_combined,
                self.G_pair_eff,
                self.traj_ids,
                self.fit_trajs,
                model=self.model,
                layer=self.layer,
                base_m=self.base_m,
                slot_lo=self.orient_slot_cursor,
                max_slot_hi=max_clutch_hi,
                eff_scale=self.eff_scale,
                rms_norm_eps=self.rms_norm_eps,
                coupled_eyelid_vec=self.coupled_eyelid_vec,
                gamma_dst=self.gamma_l22_cpu,
            )
            if clutch_entries:
                self.banks_out.setdefault("OrientTrunk", {}).setdefault(str(self.layer), []).extend(clutch_entries)
                self.orient_slot_cursor += 2 * len(clutch_entries)
            if clutch_metrics:
                self.coaxial_metrics["orient_unblending_clutches"] = clutch_metrics
        if self.enable_toolobs_decay_scrub and not self.router_only and self.model is not None and self.tokenizer is not None:
            scrub_entries, scrub_metrics = _pkg.compile_toolobs_decay_scrub(
                self.meta, self.tensors, model=self.model, tokenizer=self.tokenizer,
                aux_layer=self.aux_layer, base_m=self.base_m, eff_scale=self.eff_aux_scale,
            )
            if scrub_entries:
                self.banks_out.setdefault("Prefill:ToolObs", {})[str(self.aux_layer)] = scrub_entries
                self.coaxial_metrics["toolobs_decay_scrub"] = scrub_metrics
