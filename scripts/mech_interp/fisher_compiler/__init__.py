"""
`scripts.mech_interp.fisher_compiler` — Pure Tensor/PyTorch CUDA Solver Backend (`0%` DSL in Python)
consuming Rust `portia_sql::recipes::LoweredSqlCircuitPlan` + Multi-Layer `.safetensors` Bundles.

Architecture (`Path B` Frontend/Backend Split):
  - **Rust (`crates/cartridges/portia-sql/src/recipes/`):** Owns `100%` of the declarative
    `ir::Circuit` DSL (`SharedEpistemicCore + ModelScaleTier` across `Sub1B`, `Mid2B`, `Mid4B`,
    `Large9BPlus`), causal stage verification (`circuit.capture_plan()`), and emits
    `LoweredSqlCircuitPlan` JSON (`--oracle-capture-out` or `portia-cli compile --emit-circuit-plan`).
  - **Python (`fisher_compiler.py`):** Dumb PyTorch/CUDA tensor solver (`SVD`, `QR`, `G_pair`
    midpoint Gram whitening, GPU IRLS reverse-bias `w_gate` + Centroid-Ray `w_up`, Mode-Wide
    Partition-of-Unity, and Layer-`(L-1)` contextual-secant anti-echo nullspace projection)
    lowering Rust's `LoweredSqlCircuitPlan` into `WireCartridgeManifestJson` + `.png` guard X-rays.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _resolve_language_config,
    inspect_hf_norm_spec,
)
from worker_common.checkpoint import try_resolve_portia_cli_binary
from worker_common.deflation import compute_sibling_pair_midpoint_gram

from .capture import (
    EPISODE_START_RULES,
    OracleFitPolicy,
    MODE_FIRST_BPE_NAME,
    SUPPORTED_CIRCUIT_PLAN_SCHEMAS,
    V2_CATEGORY_PLAN_VALUE_ERROR,
    _compute_tensors_content_sha256,
    _is_post_think_capture,
    _is_valid_sha256_hex,
    _reject_explicit_non_sql_v2_domain,
    _try_peek_sql_circuit_plan,
    _unwrap_sql_circuit_plan,
    _verify_preloaded_bundle_provenance,
    load_capture_bundle,
    resolve_lowered_circuit_plan,
    segment_capture_episodes,
    segment_capture_trajectories,
)
from .prosthetics import (
    _resolve_gamma_dst,
    _resolve_final_norm_scale,
    _resolve_rmsnorm_convention_and_eps,
    _scale_raw_norm_weight,
    build_world_midpoint_pair_gram,
    collect_pure_bank_guard_negatives,
    compile_orient_unblending_clutches,
    compile_toolobs_decay_scrub,
    partition_stock_pass_plan_rows,
    record_bank_diode_row_partition,
    resolve_vocab_gram_cholesky,
    whiten_readout_vector,
)
from .guard import (
    _SolveManifest,
    _count_recursive_hooks,
    _is_hf_internal_output_capturing_hook,
    evaluate_existing_cartridge_on_split,
    evaluate_slot_entries_on_rows,
    render_fisher_vs_conic_diagnostics_figure,
    verify_deployed_bf16_bank_guard,
)
from .induction import (
    _SolveInduction,
    _extract_anti_echo_block,
    project_out_downstream_anti_echo,
    resolve_obligation_readout_unit,
)
from .ribbon import (
    _extract_top_vocab_basis,
    _guarded_carry_gate,
    _stage_carry_deltas,
    compile_l15_to_l22_ribbon_from_captures,
    compile_submerged_gqa_habit_eyelid_from_captures,
)
from .router import _SolveGeometry, _SolveRouter, _orient_fit_indices
from .subcones import (
    _fit_residual_median,
    _residual_scales,
    _solve_two_factor_span_diode,
    _split_subcones_centered_outliers,
    build_orient_stage_tables,
    compute_trajectory_pair_midpoint_gram,
    fit_sibling_pair_g_pair_whitener,
    solve_fisher_reverse_bias_slot_pair,
    solve_positive_neutral_carrier,
    split_into_spherical_subcones,
)


class _SolveObligations:
    def solve_payload(self):
        newline_family_set = set(self.period_plan["newline_family_token_ids"]) if self.period_plan else set()
        promote_period_raw = self.period_plan.get("promote_token_id")
        promote_period_tid = int(promote_period_raw) if promote_period_raw is not None else None
        mgr_sub_scale = float(self.period_plan.get("manager_subtract_scale", 0.92))
        period_base_amp = float(self.period_plan.get("base_amp", 3.40))

        # Pre-solve shared sentence-period (`ModePlan:*`) and SQL/prose closer (`ModePayload:*`)
        # cursor gates strictly over `fit_trajs` so sparse modes (`Ask`, `Abstain`) inherit full
        # multilingual punctuation coverage while keeping mode-specific `w_down` readouts!
        plan_close_suffix = f"_close_0_{promote_period_tid}" if promote_period_tid is not None else None
        plan_close_obs = [
            ob_c for ob_c in self.meta["obligations"]
            if plan_close_suffix is not None
            and ob_c.get("bank_name", "").startswith("ModePlan:")
            and ob_c.get("obligation_id", "").endswith(plan_close_suffix)
        ]
        plan_probe_dot_pos_set = {
            idx for closer in plan_close_obs if closer["bank_name"] == "ModePlan:Probe"
            for idx in closer["positive_prompt_indices"]
            if self.fit_trajs is None or self.traj_ids[idx] in self.fit_trajs
        }

        def positive_fit_rows(obligation):
            rows = [idx for idx in obligation["positive_prompt_indices"]
                    if self.fit_trajs is None or self.traj_ids[idx] in self.fit_trajs]
            if not rows:
                raise ValueError(f"Enabled obligation {obligation['obligation_id']!r} has no positive fit rows")
            return rows

        pooled_plan_pos = sorted({
            i for ob_c in plan_close_obs
            for i in ob_c.get("positive_prompt_indices", [])
            if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
        })
        pooled_plan_neg = sorted({
            i for ob_c in plan_close_obs
            for i in ob_c.get("negative_prompt_indices", [])
            if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
        })
        cached_plan_close_by_k: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

        sql_close_ids = {"payload_probe_close_0_198", "payload_read_close_0_198", "payload_write_close_0_198"}
        prose_close_ids = {"payload_ask_close_0_198", "payload_abstain_close_0_198"}
        pooled_closer_groups: Dict[str, Tuple[List[int], List[int]]] = {}
        for grp_key, grp_set in (("sql", sql_close_ids), ("prose", prose_close_ids)):
            grp_obs = [ob_c for ob_c in self.meta["obligations"] if ob_c.get("obligation_id") in grp_set]
            if len(grp_obs) >= 2:
                gp_idx = sorted({
                    i for ob_c in grp_obs
                    for i in ob_c.get("positive_prompt_indices", [])
                    if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
                })
                gn_idx = sorted({
                    i for ob_c in grp_obs
                    for i in ob_c.get("negative_prompt_indices", [])
                    if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
                })
                if gp_idx and gn_idx:
                    pooled_closer_groups[grp_key] = (gp_idx, gn_idx)
        cached_closer_pairs: Dict[Tuple[str, int], List[Tuple[torch.Tensor, torch.Tensor]]] = {}

        # Match observed Write openers to the checkpoint-bound SQL recipe.
        write_starters = set(self.payload_plan.get("write_openers", ()))
        write_opener_obs = [
            ob_w for ob_w in self.meta["obligations"]
            if ob_w.get("bank_name") == "ModePayload:Write"
            and ob_w.get("obligation_id", "").startswith("payload_write_opener_")
        ]
        write_opener_fit_by_id: Dict[str, List[int]] = {}
        write_opener_clean_by_id: Dict[str, List[int]] = {}
        write_opener_u_by_id: Dict[str, torch.Tensor] = {}
        for ob_w in write_opener_obs:
            wid = ob_w["obligation_id"]
            rc_w = ob_w.get("readout_contrast") or {}
            prom_w = rc_w.get("promote_token_ids") or []
            if len(prom_w) != 1 or prom_w[0] not in write_starters:
                raise ValueError(f"{wid}: Write opener contradicts checkpoint-bound DML starters")
            if prom_w:
                v_w = self._tok_eff(int(prom_w[0]))
                if v_w is not None:
                    write_opener_u_by_id[wid] = v_w
        for ob_w in write_opener_obs:
            wid = ob_w["obligation_id"]
            pf_w = [
                i for i in ob_w.get("positive_prompt_indices", [])
                if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
            ]
            write_opener_fit_by_id[wid] = pf_w
            if self.R_all is not None and wid in write_opener_u_by_id and len(write_opener_u_by_id) >= 2:
                clean_w = []
                for idx_w in pf_w:
                    h_w = self.R_all[idx_w].float()
                    h_wn = h_w / h_w.pow(2).mean().add(self.rms_norm_eps).sqrt()
                    my_sc = float((h_wn @ write_opener_u_by_id[wid]).item())
                    oth_sc = max(
                        float((h_wn @ u_oth).item())
                        for ow_id, u_oth in write_opener_u_by_id.items()
                        if ow_id != wid
                    )
                    if my_sc >= oth_sc - 0.35:
                        clean_w.append(idx_w)
                write_opener_clean_by_id[wid] = clean_w if len(clean_w) >= 3 else pf_w
            else:
                write_opener_clean_by_id[wid] = pf_w
        all_write_opener_fit_set = {i for rows_w in write_opener_fit_by_id.values() for i in rows_w}

        processed_by_bank: Dict[str, int] = {}

        for ob in self.meta["obligations"]:
            bank_name = ob["bank_name"]
            if self.router_only or bank_name == "OrientTrunk":
                continue
            rid = ob["obligation_id"]

            if bank_name.startswith("ModePlan:"):
                if not any(self.fit_trajs is None or self.traj_ids[idx] in self.fit_trajs for idx in ob.get("positive_prompt_indices", ())):
                    continue
                if rid in self.step0_ob_specs:
                    if not self.enable_plan_inspect_coathook:
                        continue
                    processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
                    rem_in_bank = len(self.non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
                    sp_cfg = self.step0_ob_specs[rid]
                    pos_idx = positive_fit_rows(ob)
                    neg_idx_raw = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
                    neg_idx = sorted(set(neg_idx_raw) | (plan_probe_dot_pos_set - set(pos_idx)))
                    if not neg_idx:
                        continue
                    rc_pl = ob.get("readout_contrast") or {}
                    prom_pl_vs = [
                        self._tok_eff(int(t))
                        for t in (rc_pl.get("promote_token_ids") or [])
                        if self._tok_eff(int(t)) is not None
                    ]
                    supp_pl_vs = [
                        self._tok_eff(int(t))
                        for t in (rc_pl.get("suppress_token_ids") or [])
                        if self._tok_eff(int(t)) is not None
                    ]
                    active_pos_pl, sp_off_pl = partition_stock_pass_plan_rows(
                        pos_idx,
                        self.R_all,
                        self.norm_w_t,
                        self.rms_norm_eps,
                        prom_pl_vs,
                        supp_pl_vs,
                        margin_thresh=2.4,
                        min_active_pos=4,
                    )
                    Xp_pl = self.X_all[active_pos_pl]
                    Xp_pl_cursor = self.X_all[pos_idx]
                    if len(self.row_banks) == self.n_rows:
                        neg_s0 = [i for i in neg_idx if i > 0 and self.row_banks[i - 1] != bank_name]
                        neg_s0_set = set(neg_s0)
                        neg_int = [i for i in neg_idx if i not in neg_s0_set]
                    else:
                        neg_s0, neg_int = [], neg_idx
                    gate_blks_pl = [self.X_all[neg_int]] if neg_int else [self.X_all[neg_idx]]
                    g_negs_pl = [-9.6]
                    up_blks_pl = (
                        ([self.X_all[neg_s0]] if neg_s0 else [])
                        + ([self.X_all[neg_int]] if neg_int else [self.X_all[neg_idx]])
                        + ([self.X_all[sp_off_pl]] if sp_off_pl else [])
                    )
                    k_pl = self._cap_subcones_for_bank(bank_name, rem_in_bank, 2)
                    pl_pairs = _solve_two_factor_span_diode(
                        Xp_pl_cursor,
                        gate_blks_pl,
                        up_blks_pl,
                        [Xp_pl],
                        Xp_up_ref=Xp_pl,
                        Xp_cal_ref=Xp_pl,
                        max_subcones=k_pl,
                        min_internal_cos=0.80,
                        min_cluster_size=2,
                        g_pos=5.8,
                        g_neg_per_block=g_negs_pl,
                        pos_weight=260.0,
                        neg_weight=240.0,
                        within_weight=35.0,
                        lam_gate=100.0 if Xp_pl.shape[0] >= 8 else 50.0,
                        lam_up=150.0 if Xp_pl.shape[0] >= 8 else 50.0,
                    )
                    d_pl = project_out_downstream_anti_echo(
                        resolve_obligation_readout_unit(
                            ob,
                            self.geom,
                            self.mode_readout_mixes,
                            traj_ids=self.traj_ids,
                            fit_trajs=self.fit_trajs,
                            meta=self.meta,
                            model=self.model,
                        ),
                        self.R_all[active_pos_pl] if self.R_all is not None else None,
                        self.anti_echo_blk,
                        rms_norm_eps=self.rms_norm_eps,
                    )
                    wd_pl = float(sp_cfg["base_amp"]) * self.wd_pou_gain * self.eff_scale * d_pl
                    self.compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_idx + neg_s0)
                    self.compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_int)
                    self.compiled_neg_sets_by_bank.setdefault(bank_name, []).append(set(neg_int))
                    for wg_pl, wu_pl in pl_pairs:
                        cur_lo = self._alloc_payload_slot_pair(bank_name)
                        self.banks_out.setdefault(bank_name, {}).setdefault(str(self.layer), []).append({
                            "slot_lo": int(cur_lo),
                            "slot_hi": int(cur_lo + 2),
                            "w_gate": torch.stack([wg_pl, wg_pl], dim=0).tolist(),
                            "obligation_id": rid,
                            "w_up": torch.stack([wu_pl, wu_pl], dim=0).tolist(),
                            "w_down": torch.stack([0.5 * wd_pl, 0.5 * wd_pl], dim=1).tolist(),
                        })
                    continue

                if plan_close_suffix is not None and rid.endswith(plan_close_suffix) and self.include_mode_plan:
                    processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
                    rem_in_bank = len(self.non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
                    pos_idx = positive_fit_rows(ob)
                    neg_idx = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
                    v_nl = self._tok_eff(promote_period_tid)
                    if not neg_idx or v_nl is None:
                        continue
                    eff_pos_dot = pooled_plan_pos if len(pooled_plan_pos) >= len(pos_idx) else pos_idx
                    eff_neg_dot = pooled_plan_neg if len(pooled_plan_neg) >= len(neg_idx) else neg_idx
                    k_dot = self._cap_subcones_for_bank(
                        bank_name, rem_in_bank, 5 if len(eff_pos_dot) >= 32 else 1
                    )
                    if k_dot not in cached_plan_close_by_k:
                        Xp_dot = self.X_all[eff_pos_dot]
                        Xn_nondot = self.X_all[eff_neg_dot]
                        is_large_plan = Xp_dot.shape[0] >= 32
                        is_narrow_stream = self.d <= 1280
                        cached_plan_close_by_k[k_dot] = _solve_two_factor_span_diode(
                            Xp_dot,
                            [Xn_nondot],
                            [Xn_nondot],
                            [Xp_dot] if (not is_large_plan or is_narrow_stream) else [],
                            max_subcones=k_dot,
                            min_internal_cos=0.62 if is_large_plan else 0.85,
                            min_cluster_size=1,
                            center_subcone_mean=is_large_plan,
                            g_pos=7.0 if is_large_plan else 4.6,
                            g_neg_per_block=[-9.2],
                            pos_weight=340.0 if is_large_plan else 160.0,
                            neg_weight=280.0 if is_large_plan else 180.0,
                            within_weight=20.0,
                            lam_gate=(65.0 if is_narrow_stream else 6.0) if is_large_plan else 45.0,
                            lam_up=65.0 if is_large_plan else 50.0,
                            irls_steps=9 if is_large_plan else 6,
                        )
                    dot_pairs = cached_plan_close_by_k[k_dot]
                    # Each harvested occurrence contributes one competitor readout.
                    # Filter `competitor_by_row` by `fit_trajs` before falling back to `suppress_token_ids`.
                    contrast = ob["readout_contrast"]
                    comp_map = ob.get("competitor_by_row")
                    if comp_map is None:
                        comp_map = contrast.get("competitor_by_row")
                    if comp_map:
                        counts = Counter(
                            int(token)
                            for row, token in comp_map.items()
                            if self.fit_trajs is None or (0 <= int(row) < len(self.traj_ids) and self.traj_ids[int(row)] in self.fit_trajs)
                        )
                    else:
                        counts = Counter(int(t) for t in (contrast.get("suppress_token_ids") or []))
                    vectors = [(count, self._tok_eff(int(tid))) for tid, count in counts.items()
                               if int(tid) not in newline_family_set]
                    vectors = [(count, vec) for count, vec in vectors if vec is not None]
                    if not vectors:
                        continue
                    total = sum(count for count, _ in vectors)
                    v_mgr = sum((count / total) * vec for count, vec in vectors)
                    d_dot = v_nl - mgr_sub_scale * v_mgr
                    d_dot = project_out_downstream_anti_echo(
                        whiten_readout_vector(d_dot, self.model, self.d, self.rmsnorm_conv),
                        self.R_all[pos_idx] if self.R_all is not None else None,
                        self.anti_echo_blk,
                        step_frac=0.32,
                        max_suppressors=32,
                        passes=3,
                        rms_norm_eps=self.rms_norm_eps,
                    )
                    wd_dot = period_base_amp * self.wd_pou_gain * self.eff_scale * d_dot
                    self.compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_idx)
                    self.compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_idx)
                    self.compiled_neg_sets_by_bank.setdefault(bank_name, []).append(set(neg_idx))
                    for wg_dot, wu_dot in dot_pairs:
                        cur_lo = self._alloc_payload_slot_pair(bank_name)
                        self.banks_out.setdefault(bank_name, {}).setdefault(str(self.layer), []).append({
                            "slot_lo": int(cur_lo),
                            "slot_hi": int(cur_lo + 2),
                            "w_gate": torch.stack([wg_dot, wg_dot], dim=0).tolist(),
                            "obligation_id": rid,
                            "w_up": torch.stack([wu_dot, wu_dot], dim=0).tolist(),
                            "w_down": torch.stack([0.5 * wd_dot, 0.5 * wd_dot], dim=1).tolist(),
                        })
                    continue
                continue

            if bank_name.startswith("ModePayload:") and "_close_0_" in rid and not self.eff_include_closers:
                continue

            processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
            rem_in_bank = len(self.non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
            pos_idx = positive_fit_rows(ob)
            neg_idx = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            bg_idx = [i for i in ob["background_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]

            d_unit = project_out_downstream_anti_echo(
                resolve_obligation_readout_unit(
                    ob,
                    self.geom,
                    self.mode_readout_mixes,
                    traj_ids=self.traj_ids,
                    fit_trajs=self.fit_trajs,
                    meta=self.meta,
                    model=self.model,
                ),
                self.R_all[pos_idx] if self.R_all is not None else None,
                self.anti_echo_blk,
                rms_norm_eps=self.rms_norm_eps,
            )

            if rid in write_opener_fit_by_id and neg_idx:
                # Cursor-Gate ⊗ Linear-Up Verb Decoder (`0` `-8.0` sibling canyons!):
                # `w_gate` fires strictly on `<sql>\n` (`pos = 0`) and clamps `lo + 1 .. hi` interior SQL
                # tokens (`<= -9.5`), while `w_up` cleanly selects the target DML verb (`Xp_clean -> +1`,
                # `X_sib_clean -> 0`, `X_interior -> 0`) without `-1.28` `SiLU` trough inversion!
                int_neg_w = [i for i in neg_idx if i not in all_write_opener_fit_set]
                sib_clean_w = [
                    i for ow_id, rows_c in write_opener_clean_by_id.items()
                    if ow_id != rid
                    for i in rows_c
                ]
                Xp_w = self.X_all[pos_idx]
                Xp_w_clean = self.X_all[write_opener_clean_by_id.get(rid, pos_idx)]
                gate_negs_w = [self.X_all[int_neg_w]] if int_neg_w else [self.X_all[neg_idx]]
                up_negs_w = (
                    [self.X_all[sib_clean_w], self.X_all[int_neg_w]]
                    if (sib_clean_w and int_neg_w)
                    else gate_negs_w
                )
                k_w = self._cap_subcones_for_bank(bank_name, rem_in_bank, 2)
                pay_pairs = _solve_two_factor_span_diode(
                    Xp_w,
                    gate_negs_w,
                    up_negs_w,
                    [Xp_w_clean],
                    Xp_up_ref=Xp_w_clean,
                    Xp_cal_ref=Xp_w_clean,
                    max_subcones=k_w,
                    min_internal_cos=0.88,
                    min_cluster_size=2,
                    g_pos=5.8,
                    g_neg_per_block=[-9.5],
                    pos_weight=260.0,
                    neg_weight=260.0,
                    within_weight=35.0,
                    lam_gate=95.0 if Xp_w.shape[0] >= 6 else 50.0,
                    lam_up=150.0 if Xp_w.shape[0] >= 6 else 55.0,
                )
            elif rid in sql_close_ids and "sql" in pooled_closer_groups:
                gp_s, gn_s = pooled_closer_groups["sql"]
                k_s = self._cap_subcones_for_bank(bank_name, rem_in_bank, 2)
                if ("sql", k_s) not in cached_closer_pairs:
                    cached_closer_pairs[("sql", k_s)] = _solve_two_factor_span_diode(
                        self.X_all[gp_s],
                        [self.X_all[gn_s]],
                        [self.X_all[gn_s]],
                        [self.X_all[gp_s]],
                        max_subcones=k_s,
                        min_internal_cos=0.75,
                        min_cluster_size=1,
                        g_pos=6.0,
                        g_neg_per_block=[-9.5],
                        pos_weight=260.0,
                        neg_weight=260.0,
                        within_weight=25.0,
                        lam_gate=80.0,
                        lam_up=140.0,
                    )
                pay_pairs = cached_closer_pairs[("sql", k_s)]
            elif rid in prose_close_ids and "prose" in pooled_closer_groups:
                gp_p, gn_p = pooled_closer_groups["prose"]
                k_p = self._cap_subcones_for_bank(bank_name, rem_in_bank, 2)
                if ("prose", k_p) not in cached_closer_pairs:
                    cached_closer_pairs[("prose", k_p)] = _solve_two_factor_span_diode(
                        self.X_all[gp_p],
                        [self.X_all[gn_p]],
                        [self.X_all[gn_p]],
                        [self.X_all[gp_p]],
                        max_subcones=k_p,
                        min_internal_cos=0.75,
                        min_cluster_size=1,
                        g_pos=6.0,
                        g_neg_per_block=[-9.5],
                        pos_weight=260.0,
                        neg_weight=260.0,
                        within_weight=25.0,
                        lam_gate=80.0,
                        lam_up=140.0,
                    )
                pay_pairs = cached_closer_pairs[("prose", k_p)]
            else:
                Xp = self.X_all[pos_idx]
                Xn = self.X_all[neg_idx] if neg_idx else torch.zeros((0, self.d))
                Xb = self.X_all[bg_idx] if bg_idx else torch.zeros((0, self.d))
                negs_gen = [blk for blk in (Xn, Xb) if blk.shape[0] > 0]
                k_gen = self._cap_subcones_for_bank(bank_name, rem_in_bank, 2 if Xp.shape[0] >= 8 else 1)
                pay_pairs = _solve_two_factor_span_diode(
                    Xp,
                    negs_gen,
                    negs_gen,
                    [Xp],
                    max_subcones=k_gen,
                    min_internal_cos=0.82,
                    min_cluster_size=1,
                    g_pos=5.6 if Xp.shape[0] >= 6 else 4.2,
                    g_neg_per_block=[-9.2] * len(negs_gen),
                    pos_weight=max(self.pos_weight, 220.0),
                    neg_weight=max(self.neg_weight, 220.0),
                    within_weight=self.within_weight,
                    lam_gate=self.lam,
                    lam_up=max(self.lam, 80.0),
                )

            net_wd = self.eff_payload_base_beta * self.wd_pou_gain * self.eff_scale * d_unit
            self.compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_idx)
            self.compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_idx + bg_idx)
            self.compiled_neg_sets_by_bank.setdefault(bank_name, []).append(set(neg_idx + bg_idx))
            for wg, wu in pay_pairs:
                cur_lo = self._alloc_payload_slot_pair(bank_name)
                self.banks_out.setdefault(bank_name, {}).setdefault(str(self.layer), []).append({
                    "slot_lo": int(cur_lo),
                    "slot_hi": int(cur_lo + 2),
                    "w_gate": torch.stack([wg, wg], dim=0).tolist(),
                    "obligation_id": rid,
                    "w_up": torch.stack([wu, wu], dim=0).tolist(),
                    "w_down": torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
                })


class _FisherCompilation(_SolveGeometry, _SolveRouter, _SolveInduction, _SolveObligations, _SolveManifest):
    """Per-invocation working state; never shared between requests."""


def compile_fisher_cartridge_from_captures(
    capture_json_path: str | Path,
    out_cartridge_path: Optional[str | Path] = None,
    *,
    circuit_plan_path: Optional[str | Path] = None,
    prefer_fresh_rust_plan: bool = False,
    preloaded_bundle: Optional[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]] = None,
    extra_widened_slots: int = 0,
    max_target_orient_slots: int | None = None,
    model: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    enable_coaxial_l15_bridge: bool = True,
    enable_subcone_splitting: bool = True,
    enable_plan_inspect_coathook: bool = True,
    enable_unblending_clutches: bool = True,
    enable_toolobs_decay_scrub: bool = True,
    include_mode_plan: bool = True,
    include_payload_closers: Optional[bool] = None,
    router_only: bool = False,
    pair_weight: float = 180.0,
    within_weight: float = 60.0,
    pos_weight: float = 95.0,
    neg_weight: float = 85.0,
    bg_weight: float = 18.0,
    lam: float = 55.0,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    orient_beta: Optional[float] = None,
    payload_beta: Optional[float] = None,
    fit_trajs: Optional[set[int]] = None,
    guard_trajs: Optional[set[int]] = None,
    train_domain_indices: Optional[Sequence[int]] = None,
    max_neg_bf16_write_l2: Optional[float] = None,
    probe_token_ids: Optional[Sequence[int]] = None,
    retain_guard_inputs: bool = False,
    auxiliary_transport=None,
    oracle_fit: OracleFitPolicy = OracleFitPolicy(),
) -> Dict[str, Any]:
    fit = _FisherCompilation()
    fit.capture_json_path = capture_json_path
    fit.out_cartridge_path = out_cartridge_path
    fit.circuit_plan_path = circuit_plan_path
    fit.prefer_fresh_rust_plan = prefer_fresh_rust_plan
    fit.preloaded_bundle = preloaded_bundle
    if type(extra_widened_slots) is not int or extra_widened_slots < 0:
        raise ValueError("extra_widened_slots must be a nonnegative integer")
    if max_target_orient_slots is not None and (type(max_target_orient_slots) is not int or max_target_orient_slots < 2):
        raise ValueError("max_target_orient_slots must allow at least one slot pair")
    fit.max_target_orient_slots = max_target_orient_slots
    fit.extra_widened_slots = extra_widened_slots
    fit.model = model
    fit.tokenizer = tokenizer
    fit.enable_coaxial_l15_bridge = enable_coaxial_l15_bridge
    fit.enable_subcone_splitting = enable_subcone_splitting
    fit.enable_plan_inspect_coathook = enable_plan_inspect_coathook
    fit.enable_unblending_clutches = enable_unblending_clutches
    fit.enable_toolobs_decay_scrub = enable_toolobs_decay_scrub
    fit.include_mode_plan = include_mode_plan
    fit.include_payload_closers = include_payload_closers
    fit.router_only = router_only
    fit.pair_weight = pair_weight
    fit.within_weight = within_weight
    fit.pos_weight = pos_weight
    fit.neg_weight = neg_weight
    fit.bg_weight = bg_weight
    fit.lam = lam
    fit.g_pos = g_pos
    fit.g_neg = g_neg
    fit.orient_beta = orient_beta
    fit.payload_beta = payload_beta
    fit.fit_trajs = fit_trajs
    fit.guard_trajs = guard_trajs
    fit.oracle_fit = oracle_fit
    fit.max_neg_bf16_write_l2 = max_neg_bf16_write_l2
    fit.probe_token_ids = probe_token_ids
    fit.auxiliary_transport = auxiliary_transport
    fit.prepare()
    fit.solve_orient()
    fit.solve_ledges()
    fit.solve_payload()
    return fit.export(retain_guard_inputs=retain_guard_inputs)
