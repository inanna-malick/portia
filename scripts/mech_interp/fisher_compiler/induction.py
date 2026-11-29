"""Resolve readout vectors and fit induction ledges and payload diodes."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _extract_anti_echo_block(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if model is not None:
        layers = _pkg._get_layers(model)
        if dst_layer + 1 < len(layers):
            nxt = layers[dst_layer + 1]
            dev = next(model.parameters()).device
            p_scale = _pkg._get_norm_multiplier(
                nxt.post_attention_layernorm, d, dev, model=model
            ).float().cpu()
            wg = nxt.mlp.gate_proj.weight.detach().float().cpu()
            wu = nxt.mlp.up_proj.weight.detach().float().cpu()
            wd_cols = nxt.mlp.down_proj.weight.detach().float().cpu().T.contiguous()
            return p_scale, wg, wu, wd_cols

    geom = meta.get("compiler_weight_geometry") or {}
    ae = geom.get("downstream_mlp_anti_echo")
    if not ae:
        return None
    p_raw = ae.get("post_attn_norm_weight")
    if not p_raw or len(p_raw) != d:
        return None
    conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    p_scale = _pkg._scale_raw_norm_weight(p_raw, d, conv)

    wg_t = tensors.get("geometry.downstream_mlp_anti_echo.w_gate")
    wu_t = tensors.get("geometry.downstream_mlp_anti_echo.w_up")
    wd_t = tensors.get("geometry.downstream_mlp_anti_echo.w_down")
    if wg_t is None and ae.get("w_gate"):
        wg_t = _pkg.torch.tensor(ae["w_gate"], dtype=_pkg.torch.float32)
        wu_t = _pkg.torch.tensor(ae["w_up"], dtype=_pkg.torch.float32)
        wd_t = _pkg.torch.tensor(ae["w_down"], dtype=_pkg.torch.float32)
    if wg_t is None or wu_t is None or wd_t is None:
        return None
    wg = wg_t.float()
    wu = wu_t.float()
    wd_cols = wd_t.float().T.contiguous() if wd_t.shape[0] == d else wd_t.float()
    return p_scale, wg, wu, wd_cols


@torch.no_grad()
def project_out_downstream_anti_echo(
    u_raw: torch.Tensor,
    pos_residuals: Optional[torch.Tensor],
    anti_echo_block: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    step_frac: float = 0.28,
    max_suppressors: int = 24,
    passes: int = 2,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    u_cur = u_raw / u_raw.norm().clamp_min(1e-8)
    if anti_echo_block is None or pos_residuals is None or pos_residuals.shape[0] == 0:
        return u_cur

    p_scale, wg, wu, wd_cols = anti_echo_block
    if pos_residuals.shape[0] > 64:
        step_s = max(1, pos_residuals.shape[0] // 64)
        H0 = pos_residuals[::step_s][:64].float()
    else:
        H0 = pos_residuals.float()

    def _rmsnorm(H: torch.Tensor) -> torch.Tensor:
        rms = H.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
        return (H / rms) * p_scale.unsqueeze(0)

    X0 = _rmsnorm(H0)
    A0 = _pkg.F.silu(X0 @ wg.T) * (X0 @ wu.T)
    h_rad = H0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    accumulated_rows: List[torch.Tensor] = []
    for _ in range(max(1, passes)):
        down_dot_u = wd_cols @ u_cur
        H1 = H0 + (step_frac * h_rad) * u_cur.unsqueeze(0)
        X1 = _rmsnorm(H1)
        A1 = _pkg.F.silu(X1 @ wg.T) * (X1 @ wu.T)
        secant_scores = ((A1 - A0) * down_dot_u.unsqueeze(0)).mean(dim=0)
        bad_mask = secant_scores < -1e-5
        if not bool(bad_mask.any().item()):
            break
        _, bad_idx = _pkg.torch.topk(-secant_scores, k=min(max_suppressors, int(bad_mask.sum().item())))
        for idx_m in bad_idx.tolist():
            accumulated_rows.append(wg[idx_m] * p_scale)
            accumulated_rows.append(wu[idx_m] * p_scale)
        M_sup = _pkg.torch.stack(accumulated_rows, dim=0).double()
        _, S_svd, Vh_svd = _pkg.torch.linalg.svd(M_sup, full_matrices=False)
        keep = S_svd > (1e-4 * float(S_svd[0].item()) if S_svd.numel() > 0 else 1e-4)
        Q_anti = Vh_svd[keep].float()
        u_proj = u_cur - Q_anti.T @ (Q_anti @ u_cur)
        if float(u_proj.norm().item()) < 0.18:
            break
        u_cur = u_proj / u_proj.norm().clamp_min(1e-8)

    return u_cur


def resolve_obligation_readout_unit(
    ob: Dict[str, Any],
    geom: Dict[str, Any],
    mode_readout_mixes: Dict[str, Any],
    *,
    traj_ids: Optional[Sequence[int]] = None,
    fit_trajs: Optional[set[int]] = None,
    meta: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    named = geom["named_token_unembeddings"]
    d_dim = len(geom.get("norm_weight") or next(iter(named.values())))
    norm_w = _pkg._resolve_final_norm_scale(geom, d_dim, meta=meta, model=model)
    conv_ro, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)

    def _eff_vec(key: str) -> torch.Tensor:
        return _pkg.torch.tensor(named[key], dtype=_pkg.torch.float32) * norm_w

    if ob.get("v_target"):
        v = _pkg.torch.tensor(ob["v_target"], dtype=_pkg.torch.float32)
        return v / v.norm().clamp_min(1e-8)

    rc = ob.get("readout_contrast")
    if rc is not None:
        promote = [int(tid) for tid in rc["promote_token_ids"]]
        if not promote:
            raise ValueError(f"Obligation {ob.get('obligation_id')!r} has no promote token IDs")
        comp_by_row = ob.get("competitor_by_row")
        if comp_by_row is None:
            comp_by_row = rc.get("competitor_by_row")
        if comp_by_row:
            negative_counts = _pkg.Counter(
                int(tok)
                for row_idx, tok in comp_by_row.items()
                if (
                    fit_trajs is None
                    or (
                        traj_ids is not None
                        and 0 <= int(row_idx) < len(traj_ids)
                        and traj_ids[int(row_idx)] in fit_trajs
                    )
                )
            )
        else:
            negative_counts = _pkg.Counter(int(tid) for tid in (rc.get("suppress_token_ids") or []))

        required = set(promote).union(negative_counts)
        live_head = None
        if model is not None:
            try:
                live_head, _ = _pkg._get_unembedding_and_final_norm(model)
            except AttributeError:
                pass
        if live_head is not None:
            vocab_size = live_head.shape[0]
            invalid = sorted(tid for tid in required if not 0 <= tid < vocab_size)
            if invalid:
                raise ValueError(f"Obligation {ob.get('obligation_id')!r}: out-of-bounds token IDs {invalid} (vocab_size={vocab_size})")
        else:
            missing = sorted(tid for tid in required if tid < 0 or str(tid) not in named)
            if missing:
                raise ValueError(f"Obligation {ob.get('obligation_id')!r}: missing unembedding token IDs {missing}")

        def token_vec(tid):
            if str(tid) in named:
                return _eff_vec(str(tid))
            return live_head[tid].detach().float().cpu() * norm_w

        v_pos = _pkg.torch.stack([token_vec(tid) for tid in promote]).mean(dim=0)
        total = sum(negative_counts.values())
        v_neg = sum((cnt / total) * token_vec(tid) for tid, cnt in negative_counts.items()) if total else _pkg.torch.zeros_like(v_pos)
        sw = float(rc.get("suppress_weight", 0.6))
        diff = v_pos - sw * v_neg
        return _pkg.whiten_readout_vector(diff, model, d_dim, conv_ro)

    mode = ob.get("expected_mode")
    if mode in _pkg.MODE_FIRST_BPE_NAME:
        v_pos = _eff_vec(_pkg.MODE_FIRST_BPE_NAME[mode])
        mix_spec = mode_readout_mixes.get(str(mode)) or {}
        explicit_w: Dict[str, float] = mix_spec.get("explicit_neg_weights") or {}
        rest_w = float(mix_spec.get("rest_weight", 1.0))
        v_neg = _pkg.torch.zeros_like(v_pos)
        for neg_m, w_val in explicit_w.items():
            if neg_m in _pkg.MODE_FIRST_BPE_NAME and _pkg.MODE_FIRST_BPE_NAME[neg_m] in named:
                v_neg = v_neg + float(w_val) * _pkg.F.normalize(_eff_vec(_pkg.MODE_FIRST_BPE_NAME[neg_m]), dim=0) * _eff_vec(_pkg.MODE_FIRST_BPE_NAME[neg_m]).norm()
        other_rest = [
            _eff_vec(k)
            for m, k in _pkg.MODE_FIRST_BPE_NAME.items()
            if m != mode and m not in explicit_w and k in named
        ]
        if other_rest and rest_w > 0.0:
            v_neg = v_neg + rest_w * _pkg.torch.stack(other_rest, dim=0).mean(dim=0)
        diff = v_pos - v_neg
        return _pkg.whiten_readout_vector(diff, model, d_dim, conv_ro)

    raise ValueError(f"Cannot resolve readout vector for obligation {ob.get('obligation_id')!r}")


class _SolveInduction:
    def _alloc_payload_slot_pair(self, bname: str) -> int:
        cur_lo = self.payload_cursors.get(bname, self.orient_slot_cursor)
        if cur_lo + 2 > self.max_slot_hi:
            raise RuntimeError(
                f"{bname} diodes exceeded widened_slots={self.widened_cap} "
                f"(orient_slots_used={self.orient_slot_cursor - self.base_m}, slot_hi={cur_lo + 2})"
            )
        self.payload_cursors[bname] = cur_lo + 2
        return cur_lo

    def _tok_eff(self, tid_int: int) -> Optional[torch.Tensor]:
        s = str(tid_int)
        if s in self.named_u:
            return _pkg.torch.tensor(self.named_u[s], dtype=_pkg.torch.float32) * self.norm_w_t
        if self.live_w_u is not None and 0 <= tid_int < int(self.live_w_u[0].shape[0]):
            return self.live_w_u[0][tid_int] * self.live_w_u[1]
        return None

    def _cap_subcones_for_bank(self, bname_c: str, rem_obs_after_this: int, desired_k: int) -> int:
        if not self.enable_subcone_splitting:
            return 1
        cur_c = self.payload_cursors.get(bname_c, self.orient_slot_cursor)
        avail_pairs = (self.max_slot_hi - cur_c) // 2 - max(0, rem_obs_after_this)
        return max(1, min(desired_k, avail_pairs))

    def solve_ledges(self):
        # 2. ModePlan & ModePayload Organs Driven Strictly by Rust `LoweredSqlCircuitPlan`
        self.payload_cursors: Dict[str, int] = {}
        self.max_slot_hi = self.base_m + self.widened_cap


        self.named_u = self.geom.get("named_token_unembeddings") or {}
        self.norm_w_t = _pkg._resolve_final_norm_scale(self.geom, self.d, meta=self.meta, model=self.model)
        self.compiled_pos_rows_by_bank: Dict[str, set[int]] = {}
        self.compiled_neg_rows_by_bank: Dict[str, set[int]] = {}
        self.compiled_neg_sets_by_bank: Dict[str, List[set[int]]] = {}
        self.live_w_u: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if self.model is not None:
            try:
                w_u_m, fn_m = _pkg._get_unembedding_and_final_norm(self.model)
                self.live_w_u = (w_u_m.detach().float().cpu(), fn_m.detach().float().cpu())
            except (AttributeError, RuntimeError):
                self.live_w_u = None


        self.step0_ob_specs: Dict[str, Dict[str, Any]] = {
            sp["obligation_id"]: sp for sp in (self.plan.get("step_zero_obligation_diodes") or [])
        }

        # Shared (`Abstain` refusal) + `ModelScaleTier` Bank-Transition Step-0 Induction Ledges:
        self.wd_pou_gain = 3.60
        self.row_banks = self.meta.get("capture_row_banks") or []
        all_ledges = list(self.plan.get("shared_induction_ledges") or []) + list(
            self.plan.get("step_zero_induction_ledges") or []
        )

        self.non_orient_obs_by_bank: Dict[str, List[str]] = {}
        for ob_cnt in self.meta["obligations"]:
            b_cnt = ob_cnt["bank_name"]
            if b_cnt == "OrientTrunk":
                continue
            rid_cnt = ob_cnt["obligation_id"]
            if b_cnt.startswith("ModePlan:"):
                if rid_cnt in self.step0_ob_specs and self.enable_plan_inspect_coathook:
                    self.non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)
                elif rid_cnt.startswith("plan_result_readonly_step0_") and self.include_mode_plan:
                    self.non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)
                elif "_close_0_" in rid_cnt and self.include_mode_plan:
                    self.non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)
            elif not (b_cnt.startswith("ModePayload:") and "_close_0_" in rid_cnt and not self.eff_include_closers):
                self.non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)


        if not self.router_only and self.enable_plan_inspect_coathook and len(self.row_banks) == self.n_rows:
            for ledge in all_ledges:
                bname_l = ledge["bank_name"]
                prec_b = ledge["preceding_bank_name"]
                pos_l = [
                    i for i in range(1, self.n_rows)
                    if self.ep_ids[i] == self.ep_ids[i - 1]
                    and self.row_banks[i] == bname_l and self.row_banks[i - 1] == prec_b
                    and (self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs)
                ]
                neg_l = [
                    i for i in range(1, self.n_rows)
                    if self.ep_ids[i] == self.ep_ids[i - 1]
                    and self.row_banks[i] == bname_l and self.row_banks[i - 1] == bname_l
                    and (self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs)
                ]
                v_prom = self._tok_eff(int(ledge["promote_token_id"]))
                supp_vs = [self._tok_eff(int(t)) for t in ledge.get("suppress_token_ids", []) if self._tok_eff(int(t)) is not None]
                if not pos_l or not neg_l or v_prom is None or not supp_vs:
                    continue
                Xp_l = self.X_all[pos_l]
                Xn_l = self.X_all[neg_l]
                active_pos_l, sp_off_l = _pkg.partition_stock_pass_plan_rows(
                    pos_l,
                    self.R_all,
                    self.norm_w_t,
                    self.rms_norm_eps,
                    [v_prom],
                    supp_vs,
                    margin_thresh=2.4,
                    min_active_pos=4,
                )
                Xp_l_act = self.X_all[active_pos_l]
                gate_negs_l = [Xn_l]
                up_negs_l = [Xn_l] + ([self.X_all[sp_off_l]] if sp_off_l else [])
                k_ledge = self._cap_subcones_for_bank(bname_l, len(self.non_orient_obs_by_bank.get(bname_l, [])), 2)
                ledge_pairs = _pkg._solve_two_factor_span_diode(
                    Xp_l,
                    gate_negs_l,
                    up_negs_l,
                    [Xp_l_act, Xn_l],
                    Xp_up_ref=Xp_l_act,
                    Xp_cal_ref=Xp_l_act,
                    interior_rows=Xn_l if bname_l.startswith("ModePlan:") else None,
                    max_subcones=k_ledge,
                    min_internal_cos=0.80,
                    min_cluster_size=1,
                    g_pos=6.0,
                    g_neg_per_block=[-9.5],
                    pos_weight=260.0,
                    neg_weight=260.0,
                    within_weight=30.0,
                    lam_gate=85.0 if Xp_l_act.shape[0] >= 8 else 50.0,
                    lam_up=140.0 if Xp_l_act.shape[0] >= 8 else 50.0,
                )
                sw_l = float(ledge.get("suppress_weight", 0.88))
                d_raw_l = v_prom - sw_l * _pkg.torch.stack(supp_vs, dim=0).mean(dim=0)
                d_l = _pkg.project_out_downstream_anti_echo(
                    _pkg.whiten_readout_vector(d_raw_l, self.model, self.d, self.rmsnorm_conv),
                    self.R_all[active_pos_l] if self.R_all is not None else None,
                    self.anti_echo_blk,
                    rms_norm_eps=self.rms_norm_eps,
                )
                wd_l = float(ledge["base_amp"]) * self.wd_pou_gain * self.eff_scale * d_l
                has_bank_closer_l = any(
                    "_close_0_" in r_id for r_id in self.non_orient_obs_by_bank.get(bname_l, [])
                )
                if has_bank_closer_l:
                    closer_pos_l = [
                        i for i in neg_l
                        if i + 1 >= self.n_rows
                        or self.ep_ids[i + 1] != self.ep_ids[i]
                        or self.row_banks[i + 1] != bname_l
                    ]
                    closer_set_l = set(closer_pos_l)
                    pure_int_neg_l = [i for i in neg_l if i not in closer_set_l]
                    self.compiled_pos_rows_by_bank.setdefault(bname_l, set()).update(pos_l + closer_pos_l)
                    self.compiled_neg_rows_by_bank.setdefault(bname_l, set()).update(pure_int_neg_l)
                    self.compiled_neg_sets_by_bank.setdefault(bname_l, []).append(set(pure_int_neg_l))
                else:
                    self.compiled_pos_rows_by_bank.setdefault(bname_l, set()).update(pos_l)
                    self.compiled_neg_rows_by_bank.setdefault(bname_l, set()).update(neg_l)
                    self.compiled_neg_sets_by_bank.setdefault(bname_l, []).append(set(neg_l))
                for wg_l, wu_l in ledge_pairs:
                    cur_lo = self._alloc_payload_slot_pair(bname_l)
                    self.banks_out.setdefault(bname_l, {}).setdefault(str(self.layer), []).append({
                        "slot_lo": int(cur_lo),
                        "slot_hi": int(cur_lo + 2),
                        "w_gate": _pkg.torch.stack([wg_l, wg_l], dim=0).tolist(),
                        "w_up": _pkg.torch.stack([wu_l, wu_l], dim=0).tolist(),
                        "w_down": _pkg.torch.stack([0.5 * wd_l, 0.5 * wd_l], dim=1).tolist(),
                    })

        # Result payload token contrast, positioned by the lowered circuit plan.
        res_diode = self.payload_plan.get("result_array_open_diode")
        if not self.router_only and isinstance(res_diode, dict) and len(self.row_banks) == self.n_rows:
            def _row_bytes(idx_r: int) -> bytes:
                return self.X_all[idx_r].numpy().tobytes()

            r4_keys = {
                _row_bytes(i_r)
                for ob_r in self.meta["obligations"]
                if ob_r.get("obligation_id") == "R4_result_readonly_answer"
                for i_r in ob_r.get("positive_prompt_indices", [])
                if self.fit_trajs is None or self.traj_ids[i_r] in self.fit_trajs
            }
            runs_r: List[Tuple[str, int, int]] = []
            s_r = 0
            for i_r in range(1, self.n_rows + 1):
                if i_r == self.n_rows or self.row_banks[i_r] != self.row_banks[s_r] or self.ep_ids[i_r] != self.ep_ids[s_r]:
                    runs_r.append((self.row_banks[s_r], s_r, i_r))
                    s_r = i_r
            pos_res: List[int] = []
            neg_r10_pos2: List[int] = []
            neg_res_pos0: List[int] = []
            neg_res_pos1: List[int] = []
            neg_res_int3: List[int] = []
            cand_r4_runs: List[Tuple[int, int]] = []
            raw_r10_runs: List[Tuple[int, int]] = []
            prom_tok_id = int(res_diode["promote_token_id"])
            supp_tok_set = {int(t) for t in res_diode.get("suppress_token_ids", [])}
            fork_off = int(res_diode.get("fork_token_offset", 2))
            min_res_len = int(res_diode.get("min_span_tokens", 7))
            if not 0 < fork_off < min_res_len - 1:
                raise ValueError("Result payload fork requires a preceding and a following token")

            for r_idx, (bname_r, lo_r, hi_r) in enumerate(runs_r):
                if bname_r != "ModePayload:Result" or hi_r - lo_r < min_res_len:
                    continue
                if self.fit_trajs is not None and self.traj_ids[lo_r] not in self.fit_trajs:
                    continue
                is_r4 = (
                    r_idx >= 2
                    and runs_r[r_idx - 2][0] == "OrientTrunk"
                    and _row_bytes(runs_r[r_idx - 2][1]) in r4_keys
                )
                neg_res_pos0.append(lo_r)
                neg_res_pos1.extend(range(lo_r + 1, lo_r + fork_off))
                neg_res_int3.extend(range(lo_r + fork_off + 1, hi_r))
                if is_r4:
                    cand_r4_runs.append((lo_r, hi_r))
                else:
                    raw_r10_runs.append((lo_r, hi_r))

            # Guard `R10_result_after_verify` empty-rows selection so any `R10` span carrying
            # non-empty `rows` never contaminates `U_r10_p3`, `neg_r10_pos2`, or `neg_plan_r10_pos0`:
            explicit_empty_pos2 = {int(i) for i in (self.meta.get("empty_result_pos2_indices") or [])}
            explicit_nonempty_pos2 = {int(i) for i in (self.meta.get("nonempty_result_pos2_indices") or [])}
            row_tok_ids = self.meta.get("capture_row_token_ids") or self.meta.get("row_token_ids") or []
            has_row_tok_ids = isinstance(row_tok_ids, list) and len(row_tok_ids) == self.n_rows

            undecided_r10_runs: List[Tuple[int, int]] = []
            r10_runs: List[Tuple[int, int]] = []
            nonempty_r10_starts: set[int] = set()
            for lo_r, hi_r in raw_r10_runs:
                p2_idx = lo_r + fork_off
                if p2_idx in explicit_nonempty_pos2 or (has_row_tok_ids and int(row_tok_ids[p2_idx]) == prom_tok_id):
                    nonempty_r10_starts.add(lo_r)
                    continue
                if p2_idx in explicit_empty_pos2 or (has_row_tok_ids and int(row_tok_ids[p2_idx]) in supp_tok_set):
                    r10_runs.append((lo_r, hi_r))
                    continue
                undecided_r10_runs.append((lo_r, hi_r))

            if len(undecided_r10_runs) >= 3:
                U_cand_p3 = _pkg.F.normalize(
                    self.X_all[[lo + fork_off + 1 for lo, _ in undecided_r10_runs]].float(), dim=1
                )
                sim_mat = U_cand_p3 @ U_cand_p3.T
                medoid_idx = int(_pkg.torch.median(sim_mat, dim=1).values.argmax().item())
                medoid_sims = sim_mat[medoid_idx]
                if float(medoid_sims.median().item()) >= 0.80:
                    for idx_u, (lo_u, hi_u) in enumerate(undecided_r10_runs):
                        if float(medoid_sims[idx_u].item()) >= 0.72:
                            r10_runs.append((lo_u, hi_u))
                        else:
                            nonempty_r10_starts.add(lo_u)
                else:
                    r10_runs.extend(undecided_r10_runs)
            else:
                r10_runs.extend(undecided_r10_runs)

            neg_r10_pos2.extend(lo_r + fork_off for lo_r, _ in r10_runs)

            U_r10_p3 = (
                _pkg.F.normalize(self.X_all[[lo + fork_off + 1 for lo, _ in r10_runs]].float(), dim=1)
                if r10_runs
                else None
            )
            filtered_pos_res: List[int] = [lo_r + fork_off for lo_r in sorted(nonempty_r10_starts)]
            inferred_empty_r4_pos2: List[int] = []
            matched_r4_count = 0
            for lo_r, _hi_r in cand_r4_runs:
                if (lo_r + fork_off) in explicit_empty_pos2:
                    neg_r10_pos2.append(lo_r + fork_off)
                    continue
                if (lo_r + fork_off) in explicit_nonempty_pos2 or (
                    has_row_tok_ids and int(row_tok_ids[lo_r + fork_off]) == prom_tok_id
                ):
                    filtered_pos_res.append(lo_r + fork_off)
                    continue
                if U_r10_p3 is not None and U_r10_p3.shape[0] > 0:
                    v_p3 = _pkg.F.normalize(self.X_all[lo_r + fork_off + 1].float().unsqueeze(0), dim=1)
                    if float((v_p3 @ U_r10_p3.T).max().item()) >= 0.86:
                        inferred_empty_r4_pos2.append(lo_r + fork_off)
                        continue
                filtered_pos_res.append(lo_r + fork_off)
                matched_r4_count += 1
            explicit_empty_fit = {
                i for i in explicit_empty_pos2 if self.fit_trajs is None or self.traj_ids[i] in self.fit_trajs
            }
            if matched_r4_count > 0 or explicit_empty_fit or not cand_r4_runs:
                pos_res = filtered_pos_res
                neg_r10_pos2.extend(inferred_empty_r4_pos2)
            else:
                pos_res = [lo_r + fork_off for lo_r, _ in cand_r4_runs] + [
                    lo_r + fork_off for lo_r in sorted(nonempty_r10_starts)
                ]
                nonempty_r10_starts.update(lo_r for lo_r, _ in r10_runs)
                neg_r10_pos2 = [i for i in neg_r10_pos2 if i in explicit_empty_fit]
            v_prom_res = self._tok_eff(int(res_diode["promote_token_id"]))
            supp_vs_res = [
                self._tok_eff(int(t))
                for t in res_diode.get("suppress_token_ids", [])
                if self._tok_eff(int(t)) is not None
            ]
            has_any_res_neg = bool(neg_r10_pos2 or neg_res_pos0 or neg_res_pos1 or neg_res_int3)
            if pos_res and has_any_res_neg and v_prom_res is not None and supp_vs_res:
                Xp_res = self.X_all[pos_res]
                G_res: Optional[torch.Tensor] = None
                if neg_r10_pos2:
                    m_r4_g = Xp_res.double().mean(dim=0)
                    m_r10_g = self.X_all[neg_r10_pos2].double().mean(dim=0)
                    diff_r = m_r4_g - m_r10_g
                    q_res = (diff_r / diff_r.norm().clamp_min(1e-8)).unsqueeze(1)
                    fit_worlds_r = sorted({self.traj_ids[i] for i in pos_res} & {self.traj_ids[i] for i in neg_r10_pos2})
                    if len(fit_worlds_r) >= 2:
                        sh_mids = [
                            0.5 * (
                                self.X_all[[i for i in pos_res if self.traj_ids[i] == w_r]].double().mean(dim=0)
                                + self.X_all[[i for i in neg_r10_pos2 if self.traj_ids[i] == w_r]].double().mean(dim=0)
                            )
                            for w_r in fit_worlds_r
                        ]
                        M_r = _pkg.torch.stack(sh_mids, dim=0)
                        Mc_r = M_r - M_r.mean(dim=0, keepdim=True)
                        Mc_r = Mc_r - (Mc_r @ q_res) @ q_res.T
                        G_res = (Mc_r.T @ Mc_r) / float(len(sh_mids))

                Xp_res_cursor = Xp_res
                gate_neg_res = [
                    self.X_all[blk] if blk else _pkg.torch.zeros((0, self.d))
                    for blk in (neg_r10_pos2, neg_res_pos0, neg_res_pos1, neg_res_int3)
                ]
                up_neg_res = [
                    self.X_all[blk] if blk else _pkg.torch.zeros((0, self.d))
                    for blk in (neg_r10_pos2, neg_res_pos0 + neg_res_pos1, neg_res_int3)
                ]
                X_int3_sub = (
                    self.X_all[neg_res_int3][:: max(1, len(neg_res_int3) // 8192)]
                    if len(neg_res_int3) > 1
                    else None
                )
                within_res = (
                    [Xp_res]
                    + ([self.X_all[neg_r10_pos2]] if len(neg_r10_pos2) > 1 else [])
                    + ([X_int3_sub] if X_int3_sub is not None else [])
                )
                k_res = self._cap_subcones_for_bank("ModePayload:Result", 0, 2)
                res_pairs = _pkg._solve_two_factor_span_diode(
                    Xp_res_cursor,
                    gate_neg_res,
                    up_neg_res,
                    within_res,
                    Xp_up_ref=Xp_res,
                    Xp_cal_ref=Xp_res,
                    interior_rows=up_neg_res[-1],
                    G_pair=G_res,
                    max_subcones=k_res,
                    min_internal_cos=0.90,
                    min_cluster_size=2,
                    g_pos=6.4,
                    g_neg_per_block=[-8.5, -9.6, -9.6, -10.5],
                    pos_weight=300.0,
                    neg_weight=380.0,
                    within_weight=50.0,
                    pair_weight=450.0 if G_res is not None else 0.0,
                    lam_gate=20.0 if Xp_res.shape[0] >= 8 else 35.0,
                    lam_up=25.0 if Xp_res.shape[0] >= 8 else 40.0,
                    irls_steps=11,
                )
                sw_res = float(res_diode.get("suppress_weight", 0.85))
                d_raw_res = v_prom_res - sw_res * _pkg.torch.stack(supp_vs_res, dim=0).mean(dim=0)
                d_res = _pkg.project_out_downstream_anti_echo(
                    _pkg.whiten_readout_vector(d_raw_res, self.model, self.d, self.rmsnorm_conv),
                    self.R_all[pos_res] if self.R_all is not None else None,
                    self.anti_echo_blk,
                    rms_norm_eps=self.rms_norm_eps,
                )
                wd_res = float(res_diode.get("base_amp", 2.25)) * self.wd_pou_gain * self.eff_scale * d_res
                all_res_negs = neg_r10_pos2 + neg_res_pos0 + neg_res_pos1 + neg_res_int3
                self.compiled_pos_rows_by_bank.setdefault("ModePayload:Result", set()).update(pos_res)
                self.compiled_neg_rows_by_bank.setdefault("ModePayload:Result", set()).update(all_res_negs)
                self.compiled_neg_sets_by_bank.setdefault("ModePayload:Result", []).append(set(all_res_negs))
                for wg_res, wu_res in res_pairs:
                    cur_lo_res = self._alloc_payload_slot_pair("ModePayload:Result")
                    self.banks_out.setdefault("ModePayload:Result", {}).setdefault(str(self.layer), []).append({
                        "slot_lo": int(cur_lo_res),
                        "slot_hi": int(cur_lo_res + 2),
                        "w_gate": _pkg.torch.stack([wg_res, wg_res], dim=0).tolist(),
                        "w_up": _pkg.torch.stack([wu_res, wu_res], dim=0).tolist(),
                        "w_down": _pkg.torch.stack([0.5 * wd_res, 0.5 * wd_res], dim=1).tolist(),
                    })

            # `R4 ⊥ R10` `ModePlan:Result` `pos = 0` (`\nPlan:` -> `' Return'` vs `' Confirm'`/`' Verify'`):
            plan_r4_spec = self.payload_plan.get("readonly_plan_step0_diode")
            if self.include_mode_plan and isinstance(plan_r4_spec, dict):
                plan_offset = int(plan_r4_spec.get("fork_token_offset", 0))
                min_plan_len = int(plan_r4_spec.get("min_span_tokens", 3))
                if not 0 <= plan_offset < min_plan_len:
                    raise ValueError("Result plan fork must be within its minimum span")
                pos_plan_r4: List[int] = []
                neg_plan_r10_pos0: List[int] = []
                neg_plan_int: List[int] = []
                for r_idx, (bname_r, lo_r, hi_r) in enumerate(runs_r):
                    if bname_r != "ModePlan:Result" or hi_r - lo_r < min_plan_len:
                        continue
                    if self.fit_trajs is not None and self.traj_ids[lo_r] not in self.fit_trajs:
                        continue
                    is_r4_plan = (
                        r_idx >= 1
                        and runs_r[r_idx - 1][0] == "OrientTrunk"
                        and _row_bytes(runs_r[r_idx - 1][1]) in r4_keys
                    )
                    fork = lo_r + plan_offset
                    neg_plan_int.extend(range(lo_r, fork))
                    neg_plan_int.extend(range(fork + 1, hi_r))
                    next_is_nonempty_r10 = (
                        r_idx + 1 < len(runs_r)
                        and runs_r[r_idx + 1][0] == "ModePayload:Result"
                        and runs_r[r_idx + 1][1] in nonempty_r10_starts
                    )
                    if is_r4_plan or next_is_nonempty_r10:
                        pos_plan_r4.append(fork)
                    else:
                        neg_plan_r10_pos0.append(fork)
                v_prom_pr4 = self._tok_eff(int(plan_r4_spec["promote_token_id"]))
                supp_vs_pr4 = [
                    self._tok_eff(int(t))
                    for t in plan_r4_spec.get("suppress_token_ids", [])
                    if self._tok_eff(int(t)) is not None
                ]
                if pos_plan_r4 and neg_plan_int and v_prom_pr4 is not None and supp_vs_pr4:
                    active_pr4, sp_off_pr4 = _pkg.partition_stock_pass_plan_rows(
                        pos_plan_r4,
                        self.R_all,
                        self.norm_w_t,
                        self.rms_norm_eps,
                        [v_prom_pr4],
                        supp_vs_pr4,
                        margin_thresh=2.4,
                        min_active_pos=4,
                    )
                    Xp_pr4_clean = self.X_all[active_pr4]
                    Xp_pr4_cursor = self.X_all[pos_plan_r4 + neg_plan_r10_pos0]
                    G_pr4: Optional[torch.Tensor] = None
                    if neg_plan_r10_pos0:
                        m_pr4_g = self.X_all[pos_plan_r4].double().mean(dim=0)
                        m_pr10_g = self.X_all[neg_plan_r10_pos0].double().mean(dim=0)
                        diff_pr = m_pr4_g - m_pr10_g
                        q_pr = (diff_pr / diff_pr.norm().clamp_min(1e-8)).unsqueeze(1)
                        fit_worlds_pr = sorted(
                            {self.traj_ids[i] for i in pos_plan_r4} & {self.traj_ids[i] for i in neg_plan_r10_pos0}
                        )
                        if len(fit_worlds_pr) >= 2:
                            sh_mids_pr = [
                                0.5 * (
                                    self.X_all[[i for i in pos_plan_r4 if self.traj_ids[i] == w_r]].double().mean(dim=0)
                                    + self.X_all[[i for i in neg_plan_r10_pos0 if self.traj_ids[i] == w_r]].double().mean(dim=0)
                                )
                                for w_r in fit_worlds_pr
                            ]
                            M_pr = _pkg.torch.stack(sh_mids_pr, dim=0)
                            Mc_pr = M_pr - M_pr.mean(dim=0, keepdim=True)
                            Mc_pr = Mc_pr - (Mc_pr @ q_pr) @ q_pr.T
                            G_pr4 = (Mc_pr.T @ Mc_pr) / float(len(sh_mids_pr))

                    gate_neg_pr4 = [self.X_all[neg_plan_int]]
                    g_negs_pr4 = [-9.6]
                    up_neg_pr4 = [
                        self.X_all[neg_plan_r10_pos0] if neg_plan_r10_pos0 else _pkg.torch.zeros((0, self.d)),
                        self.X_all[neg_plan_int],
                    ] + ([self.X_all[sp_off_pr4]] if sp_off_pr4 else [])
                    within_pr4 = [Xp_pr4_clean] + ([self.X_all[neg_plan_r10_pos0]] if len(neg_plan_r10_pos0) > 1 else [])
                    k_pr4 = self._cap_subcones_for_bank("ModePlan:Result", 1, 2)
                    pr4_pairs = _pkg._solve_two_factor_span_diode(
                        Xp_pr4_cursor,
                        gate_neg_pr4,
                        up_neg_pr4,
                        within_pr4,
                        Xp_up_ref=Xp_pr4_clean,
                        Xp_cal_ref=Xp_pr4_clean,
                        interior_rows=gate_neg_pr4[0],
                        G_pair=G_pr4,
                        max_subcones=k_pr4,
                        min_internal_cos=0.88,
                        min_cluster_size=2,
                        g_pos=6.2,
                        g_neg_per_block=g_negs_pr4,
                        pos_weight=280.0,
                        neg_weight=280.0,
                        within_weight=60.0,
                        pair_weight=900.0 if G_pr4 is not None else 0.0,
                        lam_gate=120.0 if Xp_pr4_clean.shape[0] >= 8 else 50.0,
                        lam_up=150.0 if Xp_pr4_clean.shape[0] >= 8 else 60.0,
                        irls_steps=9,
                    )
                    sw_pr4 = float(plan_r4_spec.get("suppress_weight", 0.88))
                    d_raw_pr4 = v_prom_pr4 - sw_pr4 * _pkg.torch.stack(supp_vs_pr4, dim=0).mean(dim=0)
                    d_pr4 = _pkg.project_out_downstream_anti_echo(
                        _pkg.whiten_readout_vector(d_raw_pr4, self.model, self.d, self.rmsnorm_conv),
                        self.R_all[active_pr4] if self.R_all is not None else None,
                        self.anti_echo_blk,
                        rms_norm_eps=self.rms_norm_eps,
                    )
                    wd_pr4 = float(plan_r4_spec.get("base_amp", 2.35)) * self.wd_pou_gain * self.eff_scale * d_pr4
                    has_plan_res_closer = any(
                        "_close_0_" in r_id for r_id in self.non_orient_obs_by_bank.get("ModePlan:Result", [])
                    )
                    if has_plan_res_closer:
                        closer_pr4 = [
                            i for i in neg_plan_int
                            if i + 1 >= self.n_rows
                            or self.ep_ids[i + 1] != self.ep_ids[i]
                            or self.row_banks[i + 1] != "ModePlan:Result"
                        ]
                        closer_pr4_set = set(closer_pr4)
                        pure_neg_pr4 = [i for i in neg_plan_int if i not in closer_pr4_set]
                        self.compiled_pos_rows_by_bank.setdefault("ModePlan:Result", set()).update(
                            pos_plan_r4 + neg_plan_r10_pos0 + closer_pr4
                        )
                        self.compiled_neg_rows_by_bank.setdefault("ModePlan:Result", set()).update(pure_neg_pr4)
                        self.compiled_neg_sets_by_bank.setdefault("ModePlan:Result", []).append(set(pure_neg_pr4))
                    else:
                        self.compiled_pos_rows_by_bank.setdefault("ModePlan:Result", set()).update(pos_plan_r4 + neg_plan_r10_pos0)
                        self.compiled_neg_rows_by_bank.setdefault("ModePlan:Result", set()).update(neg_plan_int)
                        self.compiled_neg_sets_by_bank.setdefault("ModePlan:Result", []).append(set(neg_plan_int))
                    for wg_pr4, wu_pr4 in pr4_pairs:
                        cur_lo_pr4 = self._alloc_payload_slot_pair("ModePlan:Result")
                        self.banks_out.setdefault("ModePlan:Result", {}).setdefault(str(self.layer), []).append({
                            "slot_lo": int(cur_lo_pr4),
                            "slot_hi": int(cur_lo_pr4 + 2),
                            "w_gate": _pkg.torch.stack([wg_pr4, wg_pr4], dim=0).tolist(),
                            "w_up": _pkg.torch.stack([wu_pr4, wu_pr4], dim=0).tolist(),
                            "w_down": _pkg.torch.stack([0.5 * wd_pr4, 0.5 * wd_pr4], dim=1).tolist(),
                        })
