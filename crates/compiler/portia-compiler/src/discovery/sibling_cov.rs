//! Weighted counterfactual sibling-midpoint covariance `G_pair` and strict `PreDivergenceCursor`
//! extraction without post-divergence fallback (`discovery::sibling_cov`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, StateMatrix};
use portia_core::relay::protocol::LayerHookPoint;
use serde::{Deserialize, Serialize};

/// Partition membership for a harvested sibling pair (`DevGuard` pairs are forbidden from `G_pair` fitting!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiblingObservationSplit {
    CalibrationFit,
    DevGuard,
}

/// Paired passing vs. failing sibling trajectory summary anchored at exact `k_div`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingPairObservation {
    pub pair_id: String,
    pub split: SiblingObservationSplit,
    pub world_weight: f64,
    pub k_div: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_idx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_point: Option<LayerHookPoint>,
    /// Mandatory pre-decision cursor row (`prompt[-1]` when `k_div == Some(0)`, or consumed `k_div - 1`).
    pub pre_divergence_pos_row: Option<Vec<f64>>,
    pub pre_divergence_neg_row: Option<Vec<f64>>,
    /// Mean post-divergence span rows (`[k_div..)`), present only when both suffixes are non-empty.
    pub post_divergence_pos_mean: Option<Vec<f64>>,
    pub post_divergence_neg_mean: Option<Vec<f64>>,
}

/// Receipt for weighted centered sibling-midpoint covariance `G_pair = Σ w_i (m_i - m̄)(m_i - m̄)^T / Σ w_i`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingMidpointCovarianceReceipt {
    pub num_fit_pairs_used: usize,
    pub hidden_dim: usize,
    pub total_weight: f64,
    pub trace_g_pair: f64,
    pub nuisance_basis: OrthonormalSubspace,
}

fn validate_optional_row_dim_and_finite(
    context: &'static str,
    row: Option<&Vec<f64>>,
    hidden_dim: usize,
) -> Result<(), V2CompilerError> {
    if let Some(r) = row {
        if r.len() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: hidden_dim,
                actual: r.len(),
            });
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
    }
    Ok(())
}

fn extract_midpoint_pair(
    pair: &SiblingPairObservation,
    hidden_dim: usize,
) -> Result<Option<(f64, Vec<f64>)>, V2CompilerError> {
    const CTX: &str = "fit_weighted_sibling_midpoint_covariance";
    match pair.split {
        SiblingObservationSplit::CalibrationFit => {}
        SiblingObservationSplit::DevGuard => {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!(
                    "DevGuard pair `{}` is forbidden from G_pair fitting",
                    pair.pair_id
                ),
            });
        }
    }
    if !pair.world_weight.is_finite() {
        return Err(V2CompilerError::NonFiniteValue { context: CTX });
    }
    if pair.world_weight <= 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!(
                "non-positive world_weight {} on pair `{}`",
                pair.world_weight, pair.pair_id
            ),
        });
    }
    validate_optional_row_dim_and_finite(CTX, pair.pre_divergence_pos_row.as_ref(), hidden_dim)?;
    validate_optional_row_dim_and_finite(CTX, pair.pre_divergence_neg_row.as_ref(), hidden_dim)?;
    validate_optional_row_dim_and_finite(CTX, pair.post_divergence_pos_mean.as_ref(), hidden_dim)?;
    validate_optional_row_dim_and_finite(CTX, pair.post_divergence_neg_mean.as_ref(), hidden_dim)?;

    match (
        pair.post_divergence_pos_mean.as_ref(),
        pair.post_divergence_neg_mean.as_ref(),
    ) {
        (Some(pos), Some(neg)) => {
            let mid: Vec<f64> = pos
                .iter()
                .zip(neg.iter())
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect();
            Ok(Some((pair.world_weight, mid)))
        }
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!(
                "pair `{}` carries half-populated post_divergence_*_mean",
                pair.pair_id
            ),
        }),
    }
}

fn build_weighted_centered_rows(
    weighted_midpoints: &[(f64, Vec<f64>)],
    hidden_dim: usize,
    total_weight: f64,
    q_intent: Option<&OrthonormalSubspace>,
) -> Result<StateMatrix, V2CompilerError> {
    let inv_w = 1.0 / total_weight;
    let mut mean = vec![0.0_f64; hidden_dim];
    for (w, m) in weighted_midpoints {
        let alpha = *w * inv_w;
        for (mu_j, &m_j) in mean.iter_mut().zip(m.iter()) {
            *mu_j += alpha * m_j;
        }
    }

    let n = weighted_midpoints.len();
    let mut z_scaled_flat = Vec::with_capacity(n * hidden_dim);
    for (w, m) in weighted_midpoints {
        let centered: Vec<f64> = m
            .iter()
            .zip(mean.iter())
            .map(|(&mj, &muj)| mj - muj)
            .collect();
        let z_perp = match q_intent {
            Some(q) => q.project_out(&centered),
            None => centered,
        };
        let root_weight = (*w * inv_w).sqrt();
        for zj in z_perp {
            z_scaled_flat.push(root_weight * zj);
        }
    }
    StateMatrix::try_new(
        "fit_weighted_sibling_midpoint_covariance(Z_scaled)",
        n,
        hidden_dim,
        z_scaled_flat,
    )
}

fn polish_nuisance_basis_against_intent(
    raw_basis: OrthonormalSubspace,
    q_intent: Option<&OrthonormalSubspace>,
) -> OrthonormalSubspace {
    let Some(q) = q_intent else {
        return raw_basis;
    };
    if q.rank() == 0 || raw_basis.rank() == 0 {
        return raw_basis;
    }
    let d = raw_basis.hidden_dim();
    let mut kept_cols: Vec<Vec<f64>> = Vec::with_capacity(raw_basis.rank());
    let mut kept_svs: Vec<f64> = Vec::with_capacity(raw_basis.rank());
    for c in 0..raw_basis.rank() {
        let mut v = q.project_out(raw_basis.basis_col(c));
        for _pass in 0..2 {
            for prev in &kept_cols {
                let alpha = dot_f64(prev, &v);
                for (vi, &pi) in v.iter_mut().zip(prev.iter()) {
                    *vi -= alpha * pi;
                }
            }
            v = q.project_out(&v);
        }
        let nrm = l2_norm(&v);
        if nrm > 1e-9 {
            for vi in &mut v {
                *vi /= nrm;
            }
            kept_cols.push(v);
            kept_svs.push(raw_basis.singular_values()[c]);
        }
    }
    let mut col_major = Vec::with_capacity(kept_cols.len() * d);
    for col in kept_cols {
        col_major.extend_from_slice(&col);
    }
    OrthonormalSubspace::from_orthonormal_parts(d, col_major, kept_svs, false)
}

fn validate_homogeneous_site_tags(
    context: &'static str,
    pairs: &[SiblingPairObservation],
) -> Result<(), V2CompilerError> {
    let mut seen_layer: Option<usize> = None;
    let mut seen_hook: Option<LayerHookPoint> = None;
    for pair in pairs {
        if let Some(l) = pair.layer_idx {
            if let Some(prev_l) = seen_layer {
                if prev_l != l {
                    return Err(V2CompilerError::InvalidConfig {
                        context,
                        reason: format!(
                            "mixed layer_idx ({prev_l} vs {l}) on sibling pair `{}`; filter by layer before fitting",
                            pair.pair_id
                        ),
                    });
                }
            } else {
                seen_layer = Some(l);
            }
        }
        if let Some(hp) = pair.hook_point {
            if let Some(prev_hp) = seen_hook {
                if prev_hp != hp {
                    return Err(V2CompilerError::InvalidConfig {
                        context,
                        reason: format!(
                            "mixed hook_point ({prev_hp:?} vs {hp:?}) on sibling pair `{}`; filter by hook_point before fitting",
                            pair.pair_id
                        ),
                    });
                }
            } else {
                seen_hook = Some(hp);
            }
        }
    }
    Ok(())
}

/// Fit `G_pair = Σ w_i (m_i - m̄)(m_i - m̄)^T / Σ w_i` over `CalibrationFit` sibling midpoints
/// `m_i = 0.5 * (post^+ + post^-)`, rejecting `DevGuard` rows and projecting orthogonal to `q_intent`.
pub fn fit_weighted_sibling_midpoint_covariance(
    pairs: &[SiblingPairObservation],
    hidden_dim: usize,
    q_intent: Option<&OrthonormalSubspace>,
    max_nuisance_rank: usize,
) -> Result<(StateMatrix, SiblingMidpointCovarianceReceipt), V2CompilerError> {
    const CTX: &str = "fit_weighted_sibling_midpoint_covariance";
    if hidden_dim == 0 || pairs.is_empty() {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: pairs.len(),
            ncols: hidden_dim,
        });
    }
    validate_homogeneous_site_tags(CTX, pairs)?;
    if let Some(q) = q_intent {
        if q.hidden_dim() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "fit_weighted_sibling_midpoint_covariance(q_intent)",
                expected: hidden_dim,
                actual: q.hidden_dim(),
            });
        }
    }

    let mut weighted_midpoints = Vec::with_capacity(pairs.len());
    let mut total_weight = 0.0_f64;
    for pair in pairs {
        if let Some((w, mid)) = extract_midpoint_pair(pair, hidden_dim)? {
            total_weight += w;
            weighted_midpoints.push((w, mid));
        }
    }
    if weighted_midpoints.is_empty() {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: 0,
            ncols: hidden_dim,
        });
    }
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!("invalid total_weight {total_weight}"),
        });
    }

    let z_scaled =
        build_weighted_centered_rows(&weighted_midpoints, hidden_dim, total_weight, q_intent)?;
    let z_faer = z_scaled.to_faer();
    let g_faer = z_faer.transpose() * &z_faer;

    let mut g_flat = vec![0.0_f64; hidden_dim * hidden_dim];
    let mut trace_g_pair = 0.0_f64;
    for r in 0..hidden_dim {
        for c in 0..hidden_dim {
            let sym = 0.5 * (g_faer[(r, c)] + g_faer[(c, r)]);
            g_flat[r * hidden_dim + c] = sym;
            if r == c {
                trace_g_pair += sym;
            }
        }
    }
    let g_pair = StateMatrix::try_new(CTX, hidden_dim, hidden_dim, g_flat)?;

    let raw_basis = OrthonormalSubspace::from_row_space_svd(
        "sibling_midpoint_nuisance_basis",
        &z_scaled,
        1e-6,
        max_nuisance_rank.min(hidden_dim),
    )?;
    let nuisance_basis = polish_nuisance_basis_against_intent(raw_basis, q_intent);

    Ok((
        g_pair,
        SiblingMidpointCovarianceReceipt {
            num_fit_pairs_used: weighted_midpoints.len(),
            hidden_dim,
            total_weight,
            trace_g_pair,
            nuisance_basis,
        },
    ))
}

/// Extract strict `(pos_pre_cursors, neg_pre_cursors)` for pre-decision routing detectors,
/// failing closed with [`V2CompilerError::MissingPreDivergenceCursor`] instead of falling back
/// to post-divergence tokens!
pub fn extract_strict_pre_divergence_cursors(
    pairs: &[SiblingPairObservation],
    hidden_dim: usize,
) -> Result<(StateMatrix, StateMatrix), V2CompilerError> {
    const CTX: &str = "extract_strict_pre_divergence_cursors";
    if hidden_dim == 0 || pairs.is_empty() {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: pairs.len(),
            ncols: hidden_dim,
        });
    }
    validate_homogeneous_site_tags(CTX, pairs)?;
    let mut pos_flat = Vec::with_capacity(pairs.len() * hidden_dim);
    let mut neg_flat = Vec::with_capacity(pairs.len() * hidden_dim);
    for pair in pairs {
        let (Some(_k_div), Some(pos_row), Some(neg_row)) = (
            pair.k_div,
            pair.pre_divergence_pos_row.as_ref(),
            pair.pre_divergence_neg_row.as_ref(),
        ) else {
            return Err(V2CompilerError::MissingPreDivergenceCursor {
                pair_id: pair.pair_id.clone(),
                k_div: pair.k_div,
            });
        };
        if pos_row.len() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: CTX,
                expected: hidden_dim,
                actual: pos_row.len(),
            });
        }
        if neg_row.len() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: CTX,
                expected: hidden_dim,
                actual: neg_row.len(),
            });
        }
        pos_flat.extend_from_slice(pos_row);
        neg_flat.extend_from_slice(neg_row);
    }
    let pos_mat = StateMatrix::try_new(CTX, pairs.len(), hidden_dim, pos_flat)?;
    let neg_mat = StateMatrix::try_new(CTX, pairs.len(), hidden_dim, neg_flat)?;
    Ok((pos_mat, neg_mat))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_pair_rejects_dev_guard_and_projects_intent() {
        let intent_mat = StateMatrix::try_new("intent", 1, 4, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        let q_intent =
            OrthonormalSubspace::from_row_space_svd("intent_q", &intent_mat, 1e-6, 1).unwrap();

        let fit_pairs = vec![
            SiblingPairObservation {
                pair_id: "p1".into(),
                split: SiblingObservationSplit::CalibrationFit,
                world_weight: 1.0,
                k_div: Some(2),
                layer_idx: None,
                hook_point: None,
                pre_divergence_pos_row: Some(vec![1.0, 0.0, 0.0, 0.0]),
                pre_divergence_neg_row: Some(vec![0.0, 1.0, 0.0, 0.0]),
                post_divergence_pos_mean: Some(vec![3.0, 2.0, 0.0, 0.0]),
                post_divergence_neg_mean: Some(vec![3.0, 0.0, 0.0, 0.0]),
            },
            SiblingPairObservation {
                pair_id: "p2".into(),
                split: SiblingObservationSplit::CalibrationFit,
                world_weight: 3.0,
                k_div: Some(1),
                layer_idx: None,
                hook_point: None,
                pre_divergence_pos_row: Some(vec![0.0, 0.0, 1.0, 0.0]),
                pre_divergence_neg_row: Some(vec![0.0, 0.0, 0.0, 1.0]),
                post_divergence_pos_mean: Some(vec![-1.0, -2.0, 1.0, 0.0]),
                post_divergence_neg_mean: Some(vec![-1.0, 0.0, 1.0, 0.0]),
            },
        ];

        let (g_pair, rcpt) =
            fit_weighted_sibling_midpoint_covariance(&fit_pairs, 4, Some(&q_intent), 4).unwrap();
        assert_eq!(rcpt.num_fit_pairs_used, 2);
        assert!((rcpt.total_weight - 4.0).abs() < 1e-12);
        for r in 0..4 {
            assert!(g_pair.row(r)[0].abs() < 1e-12);
            assert!(g_pair.row(0)[r].abs() < 1e-12);
        }
        for c in 0..rcpt.nuisance_basis.rank() {
            assert!(q_intent.leakage_norm(rcpt.nuisance_basis.basis_col(c)) < 1e-12);
        }

        let mut bad = fit_pairs.clone();
        bad[1].split = SiblingObservationSplit::DevGuard;
        assert!(fit_weighted_sibling_midpoint_covariance(&bad, 4, None, 4).is_err());
    }

    #[test]
    fn strict_pre_divergence_forbids_post_fallback() {
        let missing = vec![SiblingPairObservation {
            pair_id: "no_pre".into(),
            split: SiblingObservationSplit::CalibrationFit,
            world_weight: 1.0,
            k_div: Some(0),
            layer_idx: None,
            hook_point: None,
            pre_divergence_pos_row: None,
            pre_divergence_neg_row: Some(vec![1.0, 2.0]),
            post_divergence_pos_mean: Some(vec![3.0, 4.0]),
            post_divergence_neg_mean: Some(vec![5.0, 6.0]),
        }];
        let err = extract_strict_pre_divergence_cursors(&missing, 2).unwrap_err();
        assert!(matches!(
            err,
            V2CompilerError::MissingPreDivergenceCursor { .. }
        ));
    }
}
