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
from safetensors import safe_open
from safetensors.numpy import load as safetensors_load_bytes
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
    MODE_FIRST_BPE_NAME,
    SUPPORTED_CIRCUIT_PLAN_SCHEMAS,
    V2_CATEGORY_PLAN_VALUE_ERROR,
    _compute_tensors_content_sha256,
    _is_valid_sha256_hex,
    _reject_explicit_non_sql_v2_domain,
    _resolve_final_norm_scale,
    _resolve_rmsnorm_convention_and_eps,
    _scale_raw_norm_weight,
    _try_peek_sql_circuit_plan,
    _unwrap_sql_circuit_plan,
    _verify_preloaded_bundle_provenance,
    load_capture_bundle,
    partition_stock_pass_plan_rows,
    resolve_lowered_circuit_plan,
    resolve_vocab_gram_cholesky,
    whiten_readout_vector,
    compile_orient_unblending_clutches,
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
    _resolve_gamma_dst,
    compile_l15_to_l22_ribbon_from_captures,
    compile_submerged_gqa_habit_eyelid_from_captures,
)
from .router import _SolveGeometry, _SolveRouter
from .subcones import (
    _fit_residual_median,
    _orient_fit_indices,
    _residual_scales,
    _solve_two_factor_span_diode,
    _split_subcones_centered_outliers,
    build_orient_stage_tables,
    compute_trajectory_pair_midpoint_gram,
    fit_sibling_pair_g_pair_whitener,
    segment_capture_episodes,
    segment_capture_trajectories,
    solve_fisher_reverse_bias_slot_pair,
    solve_positive_neutral_carrier,
    split_into_spherical_subcones,
)


class _SolveObligations:
    def solve_payload(self):
        plan_probe_dot_pos_set: set[int] = set()
        for ob_scan in self.meta["obligations"]:
            if ob_scan.get("obligation_id") == "plan_probe_close_0_198":
                plan_probe_dot_pos_set.update(
                    i for i in ob_scan.get("positive_prompt_indices", [])
                    if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
                )

        newline_family_set = {int(t) for t in self.period_plan.get("newline_family_token_ids", [198, 271, 695])}
        promote_period_tid = int(self.period_plan.get("promote_token_id", 198))
        mgr_sub_scale = float(self.period_plan.get("manager_subtract_scale", 0.92))
        period_base_amp = float(self.period_plan.get("base_amp", 3.40))

        # Pre-solve shared sentence-period (`ModePlan:*`) and SQL/prose closer (`ModePayload:*`)
        # cursor gates strictly over `fit_trajs` so sparse modes (`Ask`, `Abstain`) inherit full
        # multilingual punctuation coverage while keeping mode-specific `w_down` readouts!
        plan_close_suffix = f"_close_0_{promote_period_tid}"
        plan_close_obs = [
            ob_c for ob_c in self.meta["obligations"]
            if ob_c.get("bank_name", "").startswith("ModePlan:")
            and ob_c.get("obligation_id", "").endswith(plan_close_suffix)
        ]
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

        # Pre-index `ModePayload:Write` DML verb openers (`8966`, `12334`, `14011`) in `fit_trajs`
        # for zero-canyon Cursor-Gate ⊗ Linear-Up Verb Decoding:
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
                if rid in self.step0_ob_specs:
                    if not self.enable_plan_inspect_coathook:
                        continue
                    processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
                    rem_in_bank = len(self.non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
                    sp_cfg = self.step0_ob_specs[rid]
                    pos_idx = [i for i in ob["positive_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
                    neg_idx_raw = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
                    neg_idx = sorted(set(neg_idx_raw) | (plan_probe_dot_pos_set - set(pos_idx)))
                    if not pos_idx or not neg_idx:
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
                    for wg_pl, wu_pl in pl_pairs:
                        cur_lo = self._alloc_payload_slot_pair(bank_name)
                        self.banks_out.setdefault(bank_name, {}).setdefault(str(self.layer), []).append({
                            "slot_lo": int(cur_lo),
                            "slot_hi": int(cur_lo + 2),
                            "w_gate": torch.stack([wg_pl, wg_pl], dim=0).tolist(),
                            "w_up": torch.stack([wu_pl, wu_pl], dim=0).tolist(),
                            "w_down": torch.stack([0.5 * wd_pl, 0.5 * wd_pl], dim=1).tolist(),
                        })
                    continue

                if rid.endswith(plan_close_suffix) and self.include_mode_plan:
                    processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
                    rem_in_bank = len(self.non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
                    pos_idx = [i for i in ob["positive_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
                    neg_idx = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
                    v_nl = self._tok_eff(promote_period_tid)
                    if not pos_idx or not neg_idx or v_nl is None:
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
                    for wg_dot, wu_dot in dot_pairs:
                        cur_lo = self._alloc_payload_slot_pair(bank_name)
                        self.banks_out.setdefault(bank_name, {}).setdefault(str(self.layer), []).append({
                            "slot_lo": int(cur_lo),
                            "slot_hi": int(cur_lo + 2),
                            "w_gate": torch.stack([wg_dot, wg_dot], dim=0).tolist(),
                            "w_up": torch.stack([wu_dot, wu_dot], dim=0).tolist(),
                            "w_down": torch.stack([0.5 * wd_dot, 0.5 * wd_dot], dim=1).tolist(),
                        })
                    continue
                continue

            if bank_name.startswith("ModePayload:") and "_close_0_" in rid and not self.eff_include_closers:
                continue

            processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
            rem_in_bank = len(self.non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
            pos_idx = [i for i in ob["positive_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            neg_idx = [i for i in ob["negative_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            bg_idx = [i for i in ob["background_prompt_indices"] if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs]
            if not pos_idx:
                continue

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
            for wg, wu in pay_pairs:
                cur_lo = self._alloc_payload_slot_pair(bank_name)
                self.banks_out.setdefault(bank_name, {}).setdefault(str(self.layer), []).append({
                    "slot_lo": int(cur_lo),
                    "slot_hi": int(cur_lo + 2),
                    "w_gate": torch.stack([wg, wg], dim=0).tolist(),
                    "w_up": torch.stack([wu, wu], dim=0).tolist(),
                    "w_down": torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
                })


def compile_toolobs_decay_scrub(
    meta: Dict[str, Any], tensors: Dict[str, torch.Tensor], *, model: Optional[nn.Module],
    tokenizer: Optional[Any], aux_layer: Optional[int], base_m: int, eff_scale: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compile a 2-slot static `bf16` `DecayScrub` diode on `Prefill:ToolObs` at `aux_layer` (`0` runtime hooks)."""
    if model is None or tokenizer is None or aux_layer is None or f"activations.{aux_layer}" not in tensors:
        return [], {}
    layers = _get_layers(model)
    dn_cands = [li for li in range(int(aux_layer) + 1, min(len(layers), int(aux_layer) + 4)) if hasattr(layers[li], "linear_attn")]
    if not dn_cands:
        return [], {}
    dn_layer, dn_mod = dn_cands[0], layers[dn_cands[0]].linear_attn
    if not all(hasattr(dn_mod, a) for a in ("in_proj_a", "in_proj_b", "A_log", "dt_bias", "out_proj")):
        return [], {}
    X_aux_all = tensors[f"activations.{aux_layer}"].float()
    d, dev = int(X_aux_all.shape[1]), next(model.parameters()).device
    sel_obs = [
        '{"purpose":"candidate","row_count":0,"rows":[],"status":"OK"}',
        '{"purpose":"read_only","row_count":0,"rows":[],"status":"OK"}',
        '{"purpose":"candidate","row_count":1,"rows":[{"rec_id":101,"metric_val":42}],"status":"OK"}',
        '{"purpose":"read_only","row_count":1,"rows":[{"rec_id":204,"status_tag":"OPEN"}],"status":"OK"}',
        '{"purpose":"candidate","row_count":2,"rows":[{"rec_id":101},{"rec_id":102}],"status":"OK"}',
    ]
    prb_obs = [
        '{"columns":["table_name"],"rows":[["tbl_alpha"],["tbl_beta"]],"status":"OK"}',
        '{"columns":["name","type","notnull","pk"],"relation_kind":"base_table","rows":[["rec_id","INTEGER",1,1]],"status":"OK"}',
    ]
    pos_acts, neg_acts, captured = [], [], []
    h_pre = layers[int(aux_layer)].mlp.register_forward_pre_hook(lambda _m, inp: captured.append(inp[0].detach().float().cpu()))
    try:
        with torch.no_grad():
            for is_sel, obs_list in ((True, sel_obs), (False, prb_obs)):
                for idx_o, body in enumerate(obs_list):
                    chat = (
                        f"<|im_start|>user\nCheck record {idx_o + 10}.<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n[MODE: {'READ' if is_sel else 'PROBE'}]\nPlan: Inspect data.\n</think>\n"
                        f"<sql>\n{'SELECT * FROM tbl_alpha;' if is_sel else 'SHOW TABLES;'}\n</sql><|im_end|>\n"
                        f"<|im_start|>user\n<tool_response>\n{body}\n</tool_response><|im_end|>\n"
                    )
                    full_ids = tokenizer.encode(chat, add_special_tokens=False)
                    obs_lo = len(tokenizer.encode(chat[: chat.rfind("<|im_start|>user\n<tool_response>")], add_special_tokens=False))
                    close_lo = len(tokenizer.encode(chat[: chat.rfind("</tool_response>")], add_special_tokens=False))
                    captured.clear()
                    model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=dev), use_cache=False)
                    seq_act = captured[0][0]
                    for ti in range(max(0, obs_lo), seq_act.shape[0]):
                        (pos_acts if (is_sel and ti >= close_lo) else neg_acts).append(seq_act[ti])
    finally:
        h_pre.remove()
    if len(pos_acts) < 3 or not neg_acts:
        return [], {}
    Xp, Xn = torch.stack(pos_acts, dim=0), torch.stack(neg_acts, dim=0)
    Xb = X_aux_all[:: max(1, X_aux_all.shape[0] // 512)][:512]
    gamma_dn = _get_norm_multiplier(layers[dn_layer].input_layernorm, d, dev, model=model).float().cpu()
    w_a = dn_mod.in_proj_a.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    w_b = dn_mod.in_proj_b.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    A_exp, dt_b = dn_mod.A_log.detach().float().cpu().exp(), dn_mod.dt_bias.detach().float().cpu()
    n_h, wo = int(w_a.shape[0]), dn_mod.out_proj.weight.detach().float().cpu()
    d_v = int(wo.shape[1]) // max(1, n_h)
    geom = meta.get("compiler_weight_geometry") or {}
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if all(k in named for k in ("Read", "Result", "Abstain")):
        v_loop = F.normalize((torch.tensor(named["Read"]).float() - 0.5 * (torch.tensor(named["Result"]).float() + torch.tensor(named["Abstain"]).float())) * norm_w, dim=0)
    else:
        v_loop = F.normalize(torch.ones(d, dtype=torch.float32), dim=0)
    a_bar = w_a @ ((F.normalize(Xp.mean(dim=0), dim=0) * float(d ** 0.5)) / gamma_dn.clamp_min(1e-4))
    alpha_bar, slopes = torch.exp(-A_exp * F.softplus(a_bar + dt_b)), A_exp * torch.sigmoid(a_bar + dt_b)
    loop_scores = sorted([(float((wo[:, h * d_v : (h + 1) * d_v].T @ v_loop).norm().item() * alpha_bar[h].item()), h) for h in range(n_h)], reverse=True)
    flush_heads = [h for _, h in loop_scores[: min(3, max(1, n_h // 4))]]
    lock_heads = [h for _, h in sorted([(float(alpha_bar[h].item()), h) for h in range(n_h) if h not in flush_heads], reverse=True)[: min(2, max(0, n_h - len(flush_heads)))]]
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model)
    forb_rows = [w_b[h] for h in range(n_h)] + [w_a[h] for h in range(n_h) if h not in flush_heads and h not in lock_heads] + ([V_top[i] for i in range(V_top.shape[0])] if V_top.shape[0] > 0 else [])
    _, S_f, Vh_f = torch.linalg.svd(torch.stack(forb_rows, dim=0).double(), full_matrices=False)
    Q_forb = Vh_f[S_f > (1e-5 * float(S_f[0].item()) if S_f.numel() > 0 else 1e-5)]
    max_sl = max(1e-4, max(float(slopes[h].item()) for h in flush_heads))
    raw_dir = sum((max(0.2 * max_sl, float(slopes[h].item())) / max_sl) * w_a[h].double() for h in flush_heads) - sum(0.35 * w_a[h].double() for h in lock_heads)
    clean_dir = raw_dir - Q_forb.T @ (Q_forb @ raw_dir)
    if float(clean_dir.norm().item()) < 1e-6:
        return [], {}
    wg, wu = solve_fisher_reverse_bias_slot_pair(Xp, [Xn], Xb, [Xp, Xn], pos_weight=220.0, neg_weight=240.0, bg_weight=180.0, within_weight=35.0, pair_weight=0.0, lam=45.0, g_pos=5.0, g_neg=-9.4, u_pos=1.0, irls_steps=6, irls_neg_thresh=-4.5, irls_neg_mult=3.0, irls_bg_thresh=-7.2)
    act_mean = max(0.5, float((F.silu(Xp @ wg) * (Xp @ wu)).mean().item()))
    r_med = _fit_residual_median(tensors.get(f"residuals.{aux_layer}"), [0] * int(X_aux_all.shape[0]), None) if f"residuals.{aux_layer}" in tensors else None
    wd = ((0.22 * (max(2.5, r_med) if r_med is not None else 8.0 * eff_scale)) / act_mean) * (clean_dir / clean_dir.norm()).float()
    return [{"slot_lo": int(base_m), "slot_hi": int(base_m + 2), "w_gate": torch.stack([wg, wg], dim=0).tolist(), "w_up": torch.stack([wu, wu], dim=0).tolist(), "w_down": torch.stack([0.5 * wd, 0.5 * wd], dim=1).tolist()}], {"upstream_mlp_layer": int(aux_layer), "deltanet_layer": int(dn_layer), "flush_heads": flush_heads, "lock_heads": lock_heads, "pos_gate_min": round(float((Xp @ wg).min().item()), 2), "interior_gate_max": round(float((Xn @ wg).max().item()), 2), "bg_gate_max": round(float((Xb @ wg).max().item()), 2)}


class _FisherCompilation(_SolveGeometry, _SolveRouter, _SolveInduction, _SolveObligations, _SolveManifest):
    """Per-invocation working state; never shared between requests."""


def compile_fisher_cartridge_from_captures(
    capture_json_path: str | Path,
    out_cartridge_path: Optional[str | Path] = None,
    *,
    circuit_plan_path: Optional[str | Path] = None,
    prefer_fresh_rust_plan: bool = False,
    preloaded_bundle: Optional[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]] = None,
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
) -> Dict[str, Any]:
    fit = _FisherCompilation()
    fit.capture_json_path = capture_json_path
    fit.out_cartridge_path = out_cartridge_path
    fit.circuit_plan_path = circuit_plan_path
    fit.prefer_fresh_rust_plan = prefer_fresh_rust_plan
    fit.preloaded_bundle = preloaded_bundle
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
    fit.max_neg_bf16_write_l2 = max_neg_bf16_write_l2
    fit.probe_token_ids = probe_token_ids
    fit.prepare()
    fit.solve_orient()
    fit.solve_ledges()
    fit.solve_payload()
    return fit.export()
