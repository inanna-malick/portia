//! Class-Balanced Stratified Prototype Compression (`numerics::stratify`).
//!
//! When a wide-schema episode contributes `10-20x` more `Probe` rows than `Read -> Write` /
//! `ALLOW -> Write` transition rows, pooling the raw off-cursor rows both (a) drowns rare
//! obligations in the slack objective and (b) pushes `N_neg / d` past the ambient halfspace
//! capacity so the `-8.0` background cone loses feasibility.
//!
//! This module reduces a raw `(n, d)` state block to at most `budget` **stratum prototypes**:
//! for each class (stratum) a quota is assigned by
//! [`class_balanced_quotas`](crate::solvers::scale::class_balanced_quotas), the class rows are
//! rank-stratified along their own dominant direction, and each contiguous block is replaced by
//! its **norm-preserving centroid** — an actual `d`-vector along the block's systematic direction
//! whose length equals the block's mean row length.
//!
//! Three properties matter:
//! - Within-block nuisance variance (prompt-length / schema-width jitter that is *not* correlated
//!   with the obligation) cancels in the centroid, while the block's systematic direction survives;
//!   the cone therefore moves *away* from the origin instead of wrapping it.
//! - **Tail preservation**: feasibility of a centroid does *not* imply silence of the rows folded
//!   into it. `x_1 = (1,0)`, `x_2 = (10,0)` has centroid `(5.5,0)`, so `w·c = -8` only forces
//!   `w·x_1 = -1.45` — deep inside the `SiLU(-2) = -0.238` leak band. Every compressed stratum
//!   therefore spends part of its quota on **verbatim boundary rows** (the lowest-norm row, whose
//!   `w·x` is closest to the `0` leak band for any separating `w`, plus the two extreme rank
//!   endpoints) and only the remaining quota on interior block centroids.
//! - Strata whose row count is already inside budget pass through **untouched** (`q_c == n_c`), so
//!   a single-row `Write` transition keeps its exact captured activation and its exact hard band;
//!   the reported `quotas` are those identity counts, never a re-derived hypothetical allocation.
//!
//! Determinism: row order, block boundaries, boundary rows and centroids are pure functions of the
//! input rows (ties broken by row index).

use crate::error::V2CompilerError;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::solvers::scale::class_balanced_quotas;
use std::collections::BTreeMap;

/// Result of a stratified prototype compression pass.
#[derive(Debug, Clone)]
pub struct StratifiedPrototypes {
    /// `(k, d)` prototype matrix, `k <= budget`.
    pub matrix: StateMatrix,
    /// Stratum id of every prototype row (`len == matrix.nrows()`).
    pub strata: Vec<usize>,
    /// `(stratum id, quota)` **actually applied** (identity counts in the pass-through branch),
    /// sorted by stratum id.
    pub quotas: Vec<(usize, usize)>,
    /// Raw rows absorbed into each retained prototype (`1.0` = row passed through untouched).
    pub compression_ratio: f64,
}

fn centroid_of(block: &[&[f64]], d: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; d];
    let inv = 1.0 / (block.len() as f64);
    for row in block {
        for (ci, &v) in c.iter_mut().zip(row.iter()) {
            *ci += v * inv;
        }
    }
    c
}

/// Boundary rows of one stratum that must survive compression **verbatim**.
///
/// Returns, in priority order: the lowest-norm row (its projection `w·x` scales with `|x|`, so for
/// any separating `w` it is the row closest to the `w·x = 0` leak band and the one whose halfspace
/// demands the largest separating norm), then the two extreme rank endpoints along the stratum's
/// own axis (the block outliers a centroid would average away). Ties break on row index.
fn boundary_rows(scored: &[(f64, usize)], rows: &[&[f64]]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(3);
    let mut lowest: Option<(f64, usize)> = None;
    for &(_, i) in scored {
        let norm = l2_norm(rows[i]);
        if lowest.is_none_or(|(bn, bi)| norm < bn || (norm == bn && i < bi)) {
            lowest = Some((norm, i));
        }
    }
    if let Some((_, i)) = lowest {
        out.push(i);
    }
    for (_, i) in [scored.first(), scored.last()].into_iter().flatten() {
        if !out.contains(i) {
            out.push(*i);
        }
    }
    out
}

/// Compress one stratum's rows into `quota` prototypes: verbatim boundary rows first, then
/// norm-preserving interior block centroids for whatever quota remains.
fn stratum_prototypes(rows: &[&[f64]], quota: usize, d: usize, out: &mut Vec<Vec<f64>>) {
    if quota == 0 || rows.is_empty() {
        return;
    }
    if quota >= rows.len() {
        out.extend(rows.iter().map(|r| r.to_vec()));
        return;
    }
    // Rank-stratify along the stratum's own dominant direction so blocks span the full
    // intensity range of the stratum instead of an arbitrary captured ordering.
    let mu = centroid_of(rows, d);
    let axis = normalize_unit_vec(&mu).unwrap_or_else(|| {
        let mut e = vec![0.0_f64; d];
        e[0] = 1.0;
        e
    });
    let mut scored: Vec<(f64, usize)> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| (dot_f64(r, &axis), i))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Tail guards: always keep at least one interior-centroid slot (`quota - n_guards >= 1`) so a
    // compressed stratum still carries its systematic direction, never only its outliers.
    let guards = boundary_rows(&scored, rows);
    let n_guards = guards.len().min(quota.saturating_sub(1).max(1));
    for &i in guards.iter().take(n_guards) {
        out.push(rows[i].to_vec());
    }
    let inner_quota = quota - n_guards;
    if inner_quota == 0 {
        return;
    }
    let interior: Vec<usize> = scored
        .iter()
        .map(|&(_, i)| i)
        .filter(|i| !guards.contains(i))
        .collect();

    let n = interior.len();
    for q in 0..inner_quota {
        let start = q * n / inner_quota;
        let end = (q + 1) * n / inner_quota;
        if start >= end {
            continue;
        }
        let block: Vec<&[f64]> = interior[start..end].iter().map(|&i| rows[i]).collect();
        let mut proto = centroid_of(&block, d);
        // Norm-preserving rescale: the prototype constrains the block's *systematic direction*
        // with the block's typical captured magnitude, so it costs exactly as much cone capacity
        // as one real row instead of being a phantom near-zero vector.
        let mean_norm =
            block.iter().map(|r| l2_norm(r)).sum::<f64>() / (block.len() as f64).max(1.0);
        let proto_norm = l2_norm(&proto);
        if proto_norm > 1e-12 && mean_norm > 1e-12 {
            let scale = mean_norm / proto_norm;
            for v in &mut proto {
                *v *= scale;
            }
        }
        out.push(proto);
    }
}

/// Identity allocation `(stratum id, rows retained)` per stratum.
///
/// Used by the pass-through branch, where the applied allocation is literally `q_c == n_c`; calling
/// [`class_balanced_quotas`] at a different budget there would report fabricated allocations to
/// every consumer of [`StratifiedPrototypes::quotas`].
fn identity_quotas(strata: &[usize]) -> Vec<(usize, usize)> {
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &s in strata {
        *counts.entry(s).or_insert(0) += 1;
    }
    counts.into_iter().collect()
}

/// Class-balanced stratified prototype compression of `mat` into at most `budget` rows.
///
/// `strata[i]` labels row `i` (e.g. the obligation / mode class it was captured under). Every
/// stratum present keeps at least one prototype **while the stratum count fits the budget**; strata
/// already within budget pass through unchanged. When more strata are present than `budget`
/// prototypes can represent, only the `budget` largest strata are kept (a reserved prototype each),
/// so `matrix.nrows() <= budget` holds for every `budget >= 1`. `budget == 0` (no compression) or
/// `budget >= nrows` returns the input block unchanged.
pub fn stratified_centroid_prototypes(
    context: &'static str,
    mat: &StateMatrix,
    strata: &[usize],
    budget: usize,
) -> Result<StratifiedPrototypes, V2CompilerError> {
    let n = mat.nrows();
    let d = mat.hidden_dim();
    if strata.len() != n {
        return Err(V2CompilerError::DimensionMismatch {
            context,
            expected: n,
            actual: strata.len(),
        });
    }
    if budget == 0 || budget >= n {
        return Ok(StratifiedPrototypes {
            matrix: mat.clone(),
            strata: strata.to_vec(),
            quotas: identity_quotas(strata),
            compression_ratio: 1.0,
        });
    }

    let quotas = class_balanced_quotas(strata, budget);
    let mut proto_rows: Vec<Vec<f64>> = Vec::with_capacity(budget);
    let mut proto_strata: Vec<usize> = Vec::with_capacity(budget);
    for &(class_id, quota) in &quotas {
        let rows: Vec<&[f64]> = (0..n)
            .filter(|&i| strata[i] == class_id)
            .map(|i| mat.row(i))
            .collect();
        stratum_prototypes(&rows, quota, d, &mut proto_rows);
        proto_strata.resize(proto_rows.len(), class_id);
    }

    if proto_rows.is_empty() {
        return Err(V2CompilerError::EmptyMatrix {
            context,
            nrows: 0,
            ncols: d,
        });
    }
    let k = proto_rows.len();
    let matrix = StateMatrix::from_rows(context, &proto_rows)?;
    Ok(StratifiedPrototypes {
        matrix,
        strata: proto_strata,
        quotas,
        compression_ratio: n as f64 / (k as f64),
    })
}
