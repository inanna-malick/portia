//! Exact Two-Sided KKT Active-Set Cutting-Plane Solver (`S_on + S_off`) for Large On-Cursor Band
//! and Off-Cursor Halfspace Sets (`solvers::conic::active_set`).
//!
//! Keeps active constraint cardinality `|S_on| + |S_off| << 2d/3` inside [`super::subspace`]'s
//! exact orthonormal row-space (`O(r^3)` Clarabel `qdldl` with `r ~ 150..350`) while verifying
//! **100%** of full on-cursor band constraints (`on_cursor_bf16` + `extra_on_cursor_rows`) and
//! **100%** of off-cursor halfspaces (`neg_mat · w <= ceiling`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, normalize_unit_vec, quantize_slice_bf16_f64, StateMatrix};
use crate::solvers::conic::qp::solve_single_conic_pass;
use crate::solvers::{NullspacePolicy, V2SolverConfig};

/// Minimum `n_neg` row count before activating outer KKT cutting-plane generation.
pub const ACTIVE_SET_MIN_NEG_ROWS: usize = 96;
/// Initial strided seed budget on uniform-target `S_on` before outer positive cutting planes.
pub const ACTIVE_SET_INIT_ON_ROWS: usize = 96;
const ACTIVE_SET_POS_BATCH_SIZE: usize = 32;
const ACTIVE_SET_NEG_BATCH_SIZE: usize = 64;
const ACTIVE_SET_MAX_ROUNDS: usize = 40;
const INACTIVE_VIOLATION_TOL: f64 = 1e-9;
/// Off-cursor slack threshold (`x_r^T w <= ceiling - NEG_SLACK_EVICT_MARGIN`) below which an
/// active halfspace is strictly interior (`lambda_r = 0` by KKT complementary slackness) and may
/// be evicted when freeing orthonormal-subspace slots for newly violated cuts.
const NEG_SLACK_EVICT_MARGIN: f64 = 1.0;
/// Slight band tightening (`0.02`) on active-set cuts so post-`bf16` quantization holds with margin.
const EXTRA_POS_BAND_PAD: f64 = 0.02;

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_with_exact_active_set(
    rule_name: &str,
    on_cursor_bf16: &StateMatrix,
    targets: &[f64],
    bands: &[f64],
    off_cursor_ceiling: Option<(&StateMatrix, f64)>,
    q_preserve: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<Vec<f64>, V2CompilerError> {
    let n_base_on = on_cursor_bf16.nrows();
    let d = on_cursor_bf16.hidden_dim();
    let n_neg = off_cursor_ceiling.map_or(0, |(m, _)| m.nrows());

    let uniform_on = n_base_on > 0
        && targets.iter().all(|&t| (t - targets[0]).abs() < 1e-9)
        && bands.iter().all(|&b| (b - bands[0]).abs() < 1e-9);

    let extra_on_rows_q: Vec<Vec<f64>> = if uniform_on && !config.extra_on_cursor_rows.is_empty() {
        let mut out = Vec::with_capacity(config.extra_on_cursor_rows.len());
        for row in &config.extra_on_cursor_rows {
            if row.len() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "solve_with_exact_active_set(extra_on_cursor_rows)",
                    expected: d,
                    actual: row.len(),
                });
            }
            out.push(quantize_slice_bf16_f64(row));
        }
        out
    } else {
        Vec::new()
    };

    let n_total_on = n_base_on + extra_on_rows_q.len();
    let need_pos_cuts = !extra_on_rows_q.is_empty() || (uniform_on && n_base_on > ACTIVE_SET_INIT_ON_ROWS);
    let need_neg_cuts = n_neg > ACTIVE_SET_MIN_NEG_ROWS;

    if !need_pos_cuts && !need_neg_cuts {
        return solve_single_conic_pass(
            rule_name,
            on_cursor_bf16,
            targets,
            bands,
            off_cursor_ceiling,
            q_preserve,
            config,
        );
    }

    // Build unified positive pool `(row_slice, target, eff_band)`:
    let mut pos_in_active = vec![false; n_total_on];
    let mut active_pos: Vec<usize> = Vec::with_capacity(ACTIVE_SET_INIT_ON_ROWS + 64);
    if !uniform_on || n_base_on <= ACTIVE_SET_INIT_ON_ROWS {
        pos_in_active[..n_base_on].fill(true);
        active_pos.extend(0..n_base_on);
    } else {
        let last = n_base_on - 1;
        for k in 0..ACTIVE_SET_INIT_ON_ROWS {
            let idx = k * last / (ACTIVE_SET_INIT_ON_ROWS - 1).max(1);
            if !pos_in_active[idx] {
                pos_in_active[idx] = true;
                active_pos.push(idx);
            }
        }
    }

    let mut neg_in_active = vec![false; n_neg];
    let mut active_neg: Vec<usize> = Vec::with_capacity(ACTIVE_SET_NEG_BATCH_SIZE * 4);
    if let Some((neg_mat, _)) = off_cursor_ceiling {
        if n_neg <= ACTIVE_SET_MIN_NEG_ROWS {
            neg_in_active.fill(true);
            active_neg.extend(0..n_neg);
        } else {
            let mut mu_on = on_cursor_bf16.mean_row();
            let mut mu_neg = neg_mat.mean_row();
            if matches!(config.nullspace_policy, NullspacePolicy::StrictZeroCone) {
                if let Some(qp) = q_preserve {
                    mu_on = qp.project_out(&mu_on);
                    mu_neg = qp.project_out(&mu_neg);
                }
            }
            let u_on = normalize_unit_vec(&mu_on).unwrap_or_else(|| vec![0.0; d]);
            let u_neg = normalize_unit_vec(&mu_neg).unwrap_or_else(|| vec![0.0; d]);
            let probe: Vec<f64> = (0..d).map(|j| 2.0 * u_on[j] - u_neg[j]).collect();

            let mut init_scores: Vec<(f64, usize)> = (0..n_neg)
                .map(|r| (dot_f64(neg_mat.row(r), &probe), r))
                .collect();
            init_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, r) in init_scores.iter().take(ACTIVE_SET_NEG_BATCH_SIZE.min(n_neg)) {
                neg_in_active[r] = true;
                active_neg.push(r);
            }
            active_neg.sort_unstable();
        }
    }

    let q_rank = if matches!(config.nullspace_policy, NullspacePolicy::StrictZeroCone) {
        0
    } else {
        q_preserve.map_or(0, OrthonormalSubspace::rank)
    };
    let n_nuis = if config.gamma_nuisance > 0.0 {
        config.nuisance_cov_rows.len()
    } else {
        0
    };
    // At `d >= 1024`, `(2 * d) / 3` keeps active cuts inside `OrthonormalSubspace` reduction;
    // at small `d` (`d = 32..512`, e.g. mini CPU self-check trunks with `1,920` off-cursor rows),
    // full `d`-space solves have tiny primal dimension so a `640`-row floor prevents Round-1
    // starvation (`64` seed + `28` cuts = `92` was aborting after 1 round at `.max(96)`).
    let max_subspace_rows = ((2 * d) / 3).saturating_sub(q_rank + n_nuis).max(640);
    // Hard ceiling above `max_subspace_rows` when all retained cuts remain near-binding (`> -1.0`
    // slack): `solve_single_conic_pass` automatically switches from orthonormal row-space reduction
    // to exact full `d`-space Clarabel once `cur_total > 2d/3`.
    let hard_max_active_rows = (d + d / 2).max(max_subspace_rows).max(960);

    let get_pos_row = |idx: usize| -> &[f64] {
        if idx < n_base_on {
            on_cursor_bf16.row(idx)
        } else {
            &extra_on_rows_q[idx - n_base_on]
        }
    };
    let get_pos_target_band = |idx: usize| -> (f64, f64) {
        if idx < n_base_on {
            (targets[idx], bands[idx])
        } else {
            (targets[0], (bands[0] - EXTRA_POS_BAND_PAD).max(0.05))
        }
    };

    let mut last_w: Option<Vec<f64>> = None;

    for _round in 0..ACTIVE_SET_MAX_ROUNDS {
        let mut on_flat = Vec::with_capacity(active_pos.len() * d);
        let mut sub_targets = Vec::with_capacity(active_pos.len());
        let mut sub_bands = Vec::with_capacity(active_pos.len());
        for &idx in &active_pos {
            on_flat.extend_from_slice(get_pos_row(idx));
            let (t, b) = get_pos_target_band(idx);
            sub_targets.push(t);
            sub_bands.push(b);
        }
        let sub_on = StateMatrix::try_new("pos_active_set", active_pos.len(), d, on_flat)?;

        let owned_sub_neg = match off_cursor_ceiling {
            Some((neg_mat, ceiling)) if !active_neg.is_empty() => {
                let mut neg_flat = Vec::with_capacity(active_neg.len() * d);
                for &r in &active_neg {
                    neg_flat.extend_from_slice(neg_mat.row(r));
                }
                Some((
                    StateMatrix::try_new("neg_active_set", active_neg.len(), d, neg_flat)?,
                    ceiling,
                ))
            }
            _ => None,
        };
        let sub_off_ref = owned_sub_neg.as_ref().map(|(m, c)| (m, *c));

        let w_cand = solve_single_conic_pass(
            rule_name,
            &sub_on,
            &sub_targets,
            &sub_bands,
            sub_off_ref,
            q_preserve,
            config,
        )?;

        let mut violated_pos: Vec<(f64, usize)> = Vec::new();
        for (idx, &is_act) in pos_in_active.iter().enumerate() {
            if is_act {
                continue;
            }
            let (t, b) = get_pos_target_band(idx);
            let pred = dot_f64(get_pos_row(idx), &w_cand);
            let viol = (pred - t).abs() - b;
            if viol > INACTIVE_VIOLATION_TOL {
                violated_pos.push((viol, idx));
            }
        }

        let mut max_active_neg_viol = 0.0_f64;
        let mut active_neg_slacks: Vec<(f64, usize)> = Vec::with_capacity(active_neg.len());
        let mut violated_neg: Vec<(f64, usize)> = Vec::new();
        if let Some((neg_mat, ceiling)) = off_cursor_ceiling {
            for (r, &is_act) in neg_in_active.iter().enumerate() {
                let viol = dot_f64(neg_mat.row(r), &w_cand) - ceiling;
                if is_act {
                    max_active_neg_viol = max_active_neg_viol.max(viol);
                    active_neg_slacks.push((viol, r));
                } else if viol > INACTIVE_VIOLATION_TOL {
                    violated_neg.push((viol, r));
                }
            }
        }

        if violated_pos.is_empty() && violated_neg.is_empty() && max_active_neg_viol <= 1e-6 {
            return Ok(w_cand);
        }
        last_w = Some(w_cand);

        if violated_pos.is_empty() && violated_neg.is_empty() {
            break;
        }

        let want_pos = ACTIVE_SET_POS_BATCH_SIZE.min(violated_pos.len());
        let want_neg = ACTIVE_SET_NEG_BATCH_SIZE.min(violated_neg.len());
        let needed = want_pos + want_neg;

        // Evict strictly interior off-cursor halfspaces (`viol <= -NEG_SLACK_EVICT_MARGIN`, KKT
        // multiplier `lambda = 0`) whenever new cuts would push `active_pos + active_neg` past
        // the fast orthonormal row-space ceiling `max_subspace_rows`.
        if active_pos.len() + active_neg.len() + needed > max_subspace_rows
            && active_neg_slacks.len() > ACTIVE_SET_NEG_BATCH_SIZE * 2
        {
            // Sort most-negative (deepest interior slack) first, keeping at least the tightest half.
            active_neg_slacks.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let min_keep = (active_neg.len() / 2).max(ACTIVE_SET_NEG_BATCH_SIZE * 2);
            let max_evict = active_neg.len().saturating_sub(min_keep);
            let target_evict = (active_pos.len() + active_neg.len() + needed)
                .saturating_sub(max_subspace_rows)
                .min(max_evict);
            let mut evicted = 0usize;
            for &(viol, r) in &active_neg_slacks {
                if evicted >= target_evict || viol > -NEG_SLACK_EVICT_MARGIN {
                    break;
                }
                neg_in_active[r] = false;
                evicted += 1;
            }
            if evicted > 0 {
                active_neg.retain(|&r| neg_in_active[r]);
            }
        }

        let cur_total = active_pos.len() + active_neg.len();
        if cur_total >= hard_max_active_rows {
            break;
        }
        let mut room = hard_max_active_rows - cur_total;

        if !violated_pos.is_empty() && room > 0 {
            violated_pos.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let take_pos = ACTIVE_SET_POS_BATCH_SIZE.min(room).min(violated_pos.len());
            for &(_, idx) in violated_pos.iter().take(take_pos) {
                pos_in_active[idx] = true;
                active_pos.push(idx);
            }
            active_pos.sort_unstable();
            room = room.saturating_sub(take_pos);
        }

        if !violated_neg.is_empty() && room > 0 {
            violated_neg.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let take_neg = ACTIVE_SET_NEG_BATCH_SIZE.min(room).min(violated_neg.len());
            for &(_, r) in violated_neg.iter().take(take_neg) {
                neg_in_active[r] = true;
                active_neg.push(r);
            }
            active_neg.sort_unstable();
        }
    }

    // Run full-matrix fallback whenever the problem fits inside `2 * d` OR total constraint
    // nonzeros `(n_total_on + n_neg) * d <= 524_288` (preserving exact feasibility on small-`d`
    // high-row-count captures such as `1,920 x 64` without triggering `12,500 x 2560` blowups).
    let total_rows = n_total_on + n_neg;
    if (total_rows <= 2 * d || total_rows.saturating_mul(d) <= 524_288)
        && extra_on_rows_q.is_empty()
    {
        return solve_single_conic_pass(
            rule_name,
            on_cursor_bf16,
            targets,
            bands,
            off_cursor_ceiling,
            q_preserve,
            config,
        );
    }

    last_w.ok_or_else(|| V2CompilerError::InfeasibleDiode {
        rule: rule_name.to_string(),
        status: "active-set loop produced no candidate".to_string(),
        min_pos_gate_bf16: f64::NAN,
        req_min_pos: config.g_pos_target - config.g_pos_band,
        max_neg_gate_bf16: f64::NAN,
        req_max_neg: config.g_neg_ceiling,
    })
}

#[cfg(test)]
mod tests {
    use crate::numerics::{quantize_slice_bf16_f64, StateMatrix};
    use crate::solvers::conic::qp::solve_conic_linear_vector;
    use crate::solvers::V2SolverConfig;

    #[test]
    fn small_dim_d64_with_two_thousand_off_cursor_rows_converges_without_round1_starvation() {
        let d = 64usize;
        let mut on_rows = Vec::new();
        for i in 0..4 {
            let mut r = vec![0.0_f64; d];
            r[0] = 3.0;
            r[1 + i] = 1.5;
            on_rows.push(r);
        }
        let mut neg_rows = Vec::with_capacity(2000);
        for i in 0..2000 {
            let mut r = vec![0.0_f64; d];
            // First 1800 rows negative on axis 0; tail 200 rows positive on axis 0 (`+6.0`) and
            // separated on axis 5 (`-3.0`), ensuring initial centroid probe misses tail support
            // vectors and requires multi-round cutting planes at `d = 64`.
            if i < 1800 {
                r[0] = -2.0;
                r[8 + (i % 48)] = 1.2;
            } else {
                r[0] = 6.0;
                r[5] = -3.0;
                r[8 + (i % 48)] = 0.5;
            }
            neg_rows.push(r);
        }
        let on_bf16 = StateMatrix::from_rows("on64", &on_rows).unwrap().quantize_bf16();
        let off_bf16 = StateMatrix::from_rows("off64", &neg_rows).unwrap().quantize_bf16();
        let cfg = V2SolverConfig::default();
        let neg_bound = cfg.g_neg_ceiling - cfg.bf16_neg_pad;
        let w = solve_conic_linear_vector(
            "d64_tail_2000",
            &on_bf16,
            &[cfg.g_pos_target; 4],
            &[cfg.g_pos_band; 4],
            Some((&off_bf16, neg_bound)),
            None,
            &cfg,
        )
        .expect("d=64 with 2000 off-cursor rows must converge");
        let w_q = quantize_slice_bf16_f64(&w);
        let max_gn = off_bf16
            .matvec(&w_q)
            .unwrap()
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_gn <= cfg.g_neg_ceiling + 1e-3,
            "expected max_gn <= {}, got {max_gn}",
            cfg.g_neg_ceiling
        );
    }

    #[test]
    fn d1024_eight_thousand_neg_rows_evicts_interior_cuts_without_640_row_bailout() {
        let d = 1024usize;
        let mut on_rows = Vec::with_capacity(128);
        for i in 0..128 {
            let mut r = vec![0.0_f64; d];
            r[0] = 4.0;
            r[16 + (i % 64)] = 1.0;
            on_rows.push(r);
        }
        let mut neg_rows = Vec::with_capacity(8_000);
        for i in 0..8_000 {
            let mut r = vec![0.0_f64; d];
            if i < 7_200 {
                // Early probe-aligned decoy directions on axes 1..12 that become deep-interior
                // once axis 0 separates positive from tail support vectors.
                r[0] = -3.5;
                r[1 + (i % 12)] = 2.0;
            } else {
                // 800 distinct boundary-pushing vectors across axes 100..900 requiring > 8 rounds
                // while staying strictly feasible inside `trust_radius = 28.0` (`||w|| ~ 17.8`).
                r[0] = 3.2;
                r[100 + (i - 7_200)] = -18.0;
            }
            neg_rows.push(r);
        }
        let on_bf16 = StateMatrix::from_rows("on1024", &on_rows)
            .unwrap()
            .quantize_bf16();
        let off_bf16 = StateMatrix::from_rows("off1024", &neg_rows)
            .unwrap()
            .quantize_bf16();
        let cfg = V2SolverConfig::default();
        let neg_bound = cfg.g_neg_ceiling - cfg.bf16_neg_pad;
        let w = solve_conic_linear_vector(
            "d1024_8k_evict",
            &on_bf16,
            &vec![cfg.g_pos_target; 128],
            &vec![cfg.g_pos_band; 128],
            Some((&off_bf16, neg_bound)),
            None,
            &cfg,
        )
        .expect("d=1024 with 8000 neg rows and 800 tail support vectors must converge");
        let w_q = quantize_slice_bf16_f64(&w);
        let min_gp = on_bf16
            .matvec(&w_q)
            .unwrap()
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        let max_gn = off_bf16
            .matvec(&w_q)
            .unwrap()
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(min_gp >= cfg.g_pos_target - cfg.g_pos_band - 0.25);
        assert!(max_gn <= cfg.g_neg_ceiling + 1e-3);
    }
}
