//! Scale-Aware (`d`-adaptive) Conic Diode Calibration (`solvers::scale`).
//!
//! The SiLU diode physics is **dimension invariant**: `g_pos = +3.20` (`SiLU(+3.2) = +3.07`) and
//! `g_neg = -8.0` (`SiLU(-8.0) = -0.0027`) are properties of the nonlinearity, not of the residual
//! stream width. What *is* dimension dependent is the **constraint budget**:
//!
//! - Every off-cursor / background row contributes one halfspace `x_r^T w <= g_neg - pad`. A family
//!   of `N` such halfspaces has a non-empty solution cone only while the origin stays outside
//!   `conv{x_r}`; since `0 = sum_r alpha_r x_r` (`alpha_r >= 0`) would force
//!   `0 <= -(g_neg - pad) < 0`, a contradiction, the hard-feasibility radius collapses once
//!   `N_rows / d` grows past the ambient capacity. This is exactly the `0.8B` (`d = 1024`)
//!   regression: `6,912` calibration rows against `d = 1024` is `N/d = 6.75`, while the same row
//!   count against `d = 2048` is only `3.4`.
//! - The required separating norm grows with the nuisance codimension: a hyperplane must be
//!   orthogonal to a nuisance subspace whose effective rank grows like `sqrt(d)`, and cone
//!   tightening adds a further `sqrt(N_eff / d)` factor.
//! - The Fisher within-class whitening price grows like `sqrt(d / n_pos)`: a fixed number of
//!   positive rows can whiten only an `n_pos / d` fraction of nuisance directions, so the
//!   per-direction price must rise with `d`.
//!
//! [`negative_row_budget`] / [`positive_row_budget`] bound the *captured* `N_eff / d` to `1/2` and
//! `1/8`, i.e. `n_on + n_neg <= 0.625 d` and `m_cand = n_on + n_neg + q_rank <= 2d/3` whenever the
//! preserved/anti-echo basis rank `q_rank` stays under `0.0417 d` (42 at `d = 1024`, 85 at `2048`,
//! 106 at `2560`). Only then is the exact orthonormal row-space reduction (`m_cand * 3 <= 2 * d`)
//! available; above that threshold `try_reduce_to_orthonormal_row_space` returns `Ok(None)` and the
//! solver cleanly falls back to the exact full `d`-space Clarabel solve (dense `n_neg x d` Schur
//! clique, no approximation). The `q_rank <= 64` anti-echo / `<= 512` submerged bases can cross that
//! line at `d = 1024` with `n_on = 128, n_neg = 512`; the result stays correct (the reduction is an
//! optimisation, not a correctness requirement) and the compile is simply denser.

use crate::solvers::{NullspacePolicy, V2SolverConfig};

/// Hidden dim at which the reference budgets/penalties were empirically calibrated (`0.8B-Base`).
pub const REFERENCE_HIDDEN_DIM: usize = 1024;
/// Reference hard negative-row budget at [`REFERENCE_HIDDEN_DIM`] (`N_neg / d = 1/2`).
pub const REFERENCE_NEGATIVE_ROWS: usize = REFERENCE_HIDDEN_DIM / 2;
/// Reference hard positive-row budget at [`REFERENCE_HIDDEN_DIM`] (`N_pos / d = 1/8`).
pub const REFERENCE_POSITIVE_ROWS: usize = REFERENCE_HIDDEN_DIM / 8;
/// Floor on the negative budget so tiny smoke-test captures never get compressed below `64` rows.
pub const MIN_NEGATIVE_ROWS: usize = 64;
/// Floor on the positive budget so small captures keep every on-cursor row.
pub const MIN_POSITIVE_ROWS: usize = 16;

/// Maximum number of hard off-cursor `x^T w <= ceiling` rows retained at hidden dim `d`.
///
/// Linear in `d` by construction: it is the row count at which the separating cone still has
/// positive measure, and it keeps `m_cand * 3 <= 2 * d` so the solver's orthonormal row-space
/// reduction (`w = U z`) stays available.
#[must_use]
pub fn negative_row_budget(d: usize) -> usize {
    MIN_NEGATIVE_ROWS.max(d / 2)
}

/// Maximum number of hard on-cursor band rows retained at hidden dim `d`.
#[must_use]
pub fn positive_row_budget(d: usize) -> usize {
    MIN_POSITIVE_ROWS.max(d / 8)
}

/// Dynamic-span nullspace leak budget at hidden dim `d` (scaled from the `d = 1024` value `base`).
///
/// The preserved subspace rank is capped independently of `d`, so its share of a unit residual
/// vector's energy falls like `1/sqrt(d)`; the absolute leak budget is tightened to match.
#[must_use]
pub fn nullspace_slack_budget(d: usize, base: f64) -> f64 {
    let scale = (REFERENCE_HIDDEN_DIM as f64 / (d.max(1) as f64)).sqrt();
    base * scale
}

impl V2SolverConfig {
    /// Scale-aware calibration of `base` for hidden dim `d` over `n_pos` on-cursor and `n_neg`
    /// off-cursor rows (call with the **post-compression** row counts handed to the solver).
    ///
    /// Only budgets/penalties are `d`-adaptive; the diode gate targets are physics constants.
    /// Scales never shrink below the reference (`d <= 1024`, small captures) so smoke tests and
    /// narrow-model compiles keep their historical calibration exactly.
    #[must_use]
    pub fn scaled_with(base: &Self, d: usize, n_pos: usize, n_neg: usize) -> Self {
        let dim_scale = ((d.max(1) as f64) / (REFERENCE_HIDDEN_DIM as f64)).max(1.0);
        // Rows per dimension relative to the calibrated reference (`>= 1` once crowded).
        let n_eff = (n_pos + n_neg) as f64;
        let crowding = (n_eff / REFERENCE_NEGATIVE_ROWS as f64).max(1.0);
        Self {
            // Trust region: separating norm grows with the nuisance codimension (sqrt(d)) and
            // with cone tightening (sqrt(crowding)).
            trust_radius: base.trust_radius * dim_scale.sqrt() * crowding.sqrt(),
            // Ridge floor tracks the trace of the Fisher condition second moment (`~N_eff`); once
            // `N_eff / d` is held constant by the row budgets this is `d`-invariant and only
            // crowding above the reference raises it.
            lambda_ridge: base.lambda_ridge * crowding,
            // Whitening price rises with the nuisance-dimension ratio `d / n_pos`.
            gamma_within_cov: base.gamma_within_cov * dim_scale.sqrt() * crowding.sqrt(),
            gamma_nuisance: base.gamma_nuisance * dim_scale.sqrt() * crowding.sqrt(),
            nullspace_policy: match base.nullspace_policy {
                NullspacePolicy::StrictZeroCone => NullspacePolicy::StrictZeroCone,
                NullspacePolicy::BoundedSocSlack { max_l2_leak } => {
                    NullspacePolicy::BoundedSocSlack {
                        max_l2_leak: nullspace_slack_budget(d, max_l2_leak),
                    }
                }
            },
            ..base.clone()
        }
    }

    /// Scale-aware calibration from [`V2SolverConfig::default`] for hidden dim `d`.
    #[must_use]
    pub fn for_hidden_dim(d: usize, n_pos: usize, n_neg: usize) -> Self {
        Self::scaled_with(&Self::default(), d, n_pos, n_neg)
    }

    /// Scope-aware calibration setting `BoundedSocSlack { max_l2_leak: 0.25 }` on `DynamicBank`.
    #[must_use]
    pub fn for_mount_policy(mount: portia_core::MountPolicy, d: usize, n_pos: usize, n_neg: usize) -> Self {
        let base = match mount {
            portia_core::MountPolicy::PermanentStatic => Self::default(),
            portia_core::MountPolicy::DynamicBank(_) => Self::dynamic_span_with_slack(0.25),
        };
        Self::scaled_with(&base, d, n_pos, n_neg)
    }
}

/// Build an orthonormal continuation-preservation gate basis from centered `off_cursor` variance
/// projected orthogonal to `span(on_cursor, mean(off_cursor))` so `BoundedSocSlack` bounds
/// continuation drift without conflicting with active positive/ceiling constraints.
pub fn build_continuation_preserve_gate(
    on_cursor: & crate::numerics::StateMatrix,
    off_cursor: & crate::numerics::StateMatrix,
    max_rank: usize,
) -> Result<Option<crate::numerics::subspace::OrthonormalSubspace>, crate::error::V2CompilerError> {
    use crate::numerics::subspace::OrthonormalSubspace;
    use crate::numerics::StateMatrix;
    let d = on_cursor.hidden_dim();
    if d == 0 || max_rank == 0 || off_cursor.nrows() < 8 || off_cursor.hidden_dim() != d {
        return Ok(None);
    }
    let mu_off = off_cursor.mean_row();
    let mut z_inv = vec![0.0_f64; d];
    for i in 0..off_cursor.nrows() {
        let row = off_cursor.row(i);
        let sq: f64 = row.iter().map(|v| v * v).sum();
        if sq > 1e-6 {
            for (dst, &x) in z_inv.iter_mut().zip(row) {
                *dst += x / sq;
            }
        }
    }
    let mut anchor_rows: Vec<Vec<f64>> = (0..on_cursor.nrows()).map(|i| on_cursor.row(i).to_vec()).collect();
    anchor_rows.push(mu_off.clone());
    if z_inv.iter().any(|&v| v.abs() > 1e-9) {
        anchor_rows.push(z_inv);
    }
    let anchor_mat = StateMatrix::from_rows("continuation_gate_anchors", &anchor_rows)?;
    let q_anchor = OrthonormalSubspace::from_row_space_svd(
        "continuation_gate_anchors",
        &anchor_mat,
        1e-7,
        anchor_rows.len().min(d.saturating_sub(2).max(1)),
    )?;
    if d.saturating_sub(q_anchor.rank()) < 2 {
        return Ok(None);
    }
    let centered_perp: Vec<Vec<f64>> = (0..off_cursor.nrows())
        .map(|i| {
            let centered: Vec<f64> = off_cursor.row(i).iter().zip(&mu_off).map(|(x, m)| x - m).collect();
            q_anchor.project_out(&centered)
        })
        .collect();
    let perp_mat = StateMatrix::from_rows("continuation_gate_perp", &centered_perp)?;
    let cap = max_rank.min(d.saturating_sub(q_anchor.rank() + 1)).max(1);
    let q_cont = OrthonormalSubspace::from_row_space_svd("continuation_gate_perp", &perp_mat, 1e-5, cap)?;
    Ok((q_cont.rank() > 0).then_some(q_cont))
}

/// Inverse-frequency weight of each stratum: `n_total / (n_classes * n_stratum)`.
///
/// A `20:1` `Probe : Write` episode therefore weights one `Write` row as heavily as `20` `Probe`
/// rows, so adding twenty wide-schema probe turns strengthens instead of drowning the
/// `Read -> Write` / `ALLOW -> Write` transition margin.
#[must_use]
pub fn inverse_frequency_weights(strata: &[usize]) -> Vec<f64> {
    let mut counts = std::collections::BTreeMap::<usize, usize>::new();
    for &s in strata {
        *counts.entry(s).or_insert(0) += 1;
    }
    let n_total = strata.len() as f64;
    let n_classes = counts.len().max(1) as f64;
    strata
        .iter()
        .map(|s| {
            let c = counts.get(s).copied().unwrap_or(1).max(1) as f64;
            n_total / (n_classes * c)
        })
        .collect()
}

/// Class-balanced prototype quota per stratum for a total `budget` (one prototype minimum each).
///
/// Quotas are proportional to `sqrt(frequency)` — a compromise between strict inverse-frequency
/// (which would give a single `1x` transition stratum most of the budget) and raw frequency (which
/// lets `Probe` take all of it). Every stratum keeps at least one prototype so a `1x`-per-episode
/// `Write` / `ALLOW -> Write` row is never discarded.
///
/// The returned quotas **never sum above `budget` whenever `budget >= 1`**. Since one reserved
/// prototype per stratum cannot fit once the stratum count exceeds the budget, the surplus strata
/// are dropped in favour of the `budget` largest ones; a caller that must keep every stratum
/// represented has to pass `budget >= n_strata` (or `budget == 0` for "no compression").
#[must_use]
pub fn class_balanced_quotas(strata: &[usize], budget: usize) -> Vec<(usize, usize)> {
    let mut counts = std::collections::BTreeMap::<usize, usize>::new();
    for &s in strata {
        *counts.entry(s).or_insert(0) += 1;
    }
    let classes: Vec<(usize, usize)> = counts.into_iter().collect();
    if classes.is_empty() || budget == 0 {
        return Vec::new();
    }
    let n_classes = classes.len();
    let target = budget.min(strata.len());

    // Tier 1 — a stratum that fits inside one *equal share* of the budget is retained row-for-row.
    // This is the invariant that keeps a `1x`-per-episode `Read -> Write` / `ALLOW -> Write`
    // transition class from ever being compressed away by high-volume `Probe` rows.
    let equal_share = (target / n_classes.max(1)).max(1);
    let mut quotas: Vec<(usize, usize)> = classes
        .iter()
        .map(|&(id, f)| (id, if f <= equal_share { f } else { 1 }))
        .collect();
    let reserved: usize = quotas.iter().map(|&(_, q)| q).sum();

    // Tier 2 — the remaining budget is split across the over-share strata by `sqrt(frequency)`, so
    // the wide-schema `Probe` class buys most of the cone coverage without starving the rest.
    let large: Vec<usize> = (0..n_classes)
        .filter(|&i| classes[i].1 > equal_share)
        .collect();
    let remaining = target.saturating_sub(reserved);
    if remaining > 0 && !large.is_empty() {
        let total_sqrt: f64 = large
            .iter()
            .map(|&i| (classes[i].1 as f64).sqrt())
            .sum::<f64>()
            .max(1e-12);
        for &i in &large {
            let share = remaining as f64 * (classes[i].1 as f64).sqrt() / total_sqrt;
            quotas[i].1 = (share.floor() as usize).clamp(1, classes[i].1);
        }
        // Deterministically hand out (or reclaim) the rounding remainder by fractional share.
        let mut left = target as isize - quotas.iter().map(|&(_, q)| q as isize).sum::<isize>();
        while left != 0 {
            let idx = large
                .iter()
                .copied()
                .filter(|&i| {
                    if left > 0 {
                        quotas[i].1 < classes[i].1
                    } else {
                        quotas[i].1 > 1
                    }
                })
                .max_by(|&a, &b| {
                    let frac = |i: usize| {
                        (classes[i].1 as f64).sqrt() / (quotas[i].1 as f64).max(1.0)
                    };
                    if left > 0 {
                        frac(a).total_cmp(&frac(b))
                    } else {
                        frac(b).total_cmp(&frac(a))
                    }
                    .then_with(|| classes[b].0.cmp(&classes[a].0))
                });
            match idx {
                Some(i) => {
                    if left > 0 {
                        quotas[i].1 += 1;
                        left -= 1;
                    } else {
                        quotas[i].1 -= 1;
                        left += 1;
                    }
                }
                None => break,
            }
        }
    }
    // Tier 3 — hard capacity cap. `equal_share` floors at `1`, so once `n_classes > target` every
    // stratum asks for its one reserved prototype and the sum overshoots the caller's budget
    // (`6` strata / `budget 4` -> `6` prototypes), silently breaking the documented `n_on + n_neg
    // <= 0.625 d` / `m_cand * 3 <= 2 d` capacity laws. Retain the `target` **largest** strata (they
    // carry the most cone capacity; ties break on stratum id so the selection is deterministic) so
    // the returned quotas never exceed the budget whenever `budget >= 1`.
    if quotas.len() > target {
        let mut keep: Vec<usize> = (0..quotas.len()).collect();
        keep.sort_by(|&a, &b| {
            classes[b].1
                .cmp(&classes[a].1)
                .then_with(|| classes[a].0.cmp(&classes[b].0))
        });
        keep.truncate(target);
        keep.sort_unstable();
        quotas = keep.into_iter().map(|i| quotas[i]).collect();
    }
    quotas.retain(|&(_, q)| q > 0);
    quotas
}
