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

/// Passing and failing activations immediately before the divergent token.
#[derive(Debug, Clone, PartialEq)]
pub struct StrictPreDecisionPair {
    /// Zero refers to the final prompt token. Otherwise the captured token is at offset - 1.
    pub offset: usize,
    pub positive: Vec<f64>,
    pub negative: Vec<f64>,
}

/// Mean activations over the two suffixes starting at divergence, used for covariance.
#[derive(Debug, Clone, PartialEq)]
pub struct PostDivergenceMeanPair {
    pub positive: Vec<f64>,
    pub negative: Vec<f64>,
}

/// Independent held-out activation observations from the positive and negative lanes.
#[derive(Debug, Clone, PartialEq)]
pub enum GuardSideObservation {
    Uncaptured,
    Positive(Vec<f64>),
    Negative(Vec<f64>),
    Both {
        positive: Vec<f64>,
        negative: Vec<f64>,
    },
}

impl GuardSideObservation {
    pub(crate) fn rows(&self) -> (Option<&Vec<f64>>, Option<&Vec<f64>>) {
        match self {
            Self::Uncaptured => (None, None),
            Self::Positive(row) => (Some(row), None),
            Self::Negative(row) => (None, Some(row)),
            Self::Both { positive, negative } => (Some(positive), Some(negative)),
        }
    }
}

/// Pre-decision evidence available for calibration or held-out guard evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum SiblingCapture {
    PreDecision(StrictPreDecisionPair),
    /// The fit cursor was not captured. The token divergence may still be known.
    Uncaptured {
        offset: Option<usize>,
    },
    DevGuard {
        offset: Option<usize>,
        observations: GuardSideObservation,
    },
}

/// Paired passing vs. failing sibling trajectory summary.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "SiblingPairWire<String, Vec<f64>>")]
pub struct SiblingPairObservation {
    pub pair_id: String,
    pub world_weight: f64,
    pub layer_idx: Option<usize>,
    pub hook_point: Option<LayerHookPoint>,
    pub capture: SiblingCapture,
    /// Post-divergence means exist only when both suffixes have been captured.
    pub post_means: Option<PostDivergenceMeanPair>,
}

impl SiblingPairObservation {
    pub fn split(&self) -> SiblingObservationSplit {
        match self.capture {
            SiblingCapture::DevGuard { .. } => SiblingObservationSplit::DevGuard,
            SiblingCapture::PreDecision(_) | SiblingCapture::Uncaptured { .. } => {
                SiblingObservationSplit::CalibrationFit
            }
        }
    }

    pub fn k_div(&self) -> Option<usize> {
        match self.capture {
            SiblingCapture::PreDecision(ref pair) => Some(pair.offset),
            SiblingCapture::Uncaptured { offset } | SiblingCapture::DevGuard { offset, .. } => {
                offset
            }
        }
    }

    pub fn pre_decision(&self) -> Option<&StrictPreDecisionPair> {
        match &self.capture {
            SiblingCapture::PreDecision(rows) => Some(rows),
            SiblingCapture::Uncaptured { .. } | SiblingCapture::DevGuard { .. } => None,
        }
    }

    pub(crate) fn pre_rows(&self) -> (Option<&Vec<f64>>, Option<&Vec<f64>>) {
        match &self.capture {
            SiblingCapture::PreDecision(rows) => (Some(&rows.positive), Some(&rows.negative)),
            SiblingCapture::Uncaptured { .. } => (None, None),
            SiblingCapture::DevGuard { observations, .. } => observations.rows(),
        }
    }
}

// Keep flat capture JSON and its field order. Borrow vector storage during serialization.
#[derive(Serialize, Deserialize)]
struct SiblingPairWire<Id, Row> {
    pair_id: Id,
    split: SiblingObservationSplit,
    world_weight: f64,
    k_div: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer_idx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hook_point: Option<LayerHookPoint>,
    pre_divergence_pos_row: Option<Row>,
    pre_divergence_neg_row: Option<Row>,
    post_divergence_pos_mean: Option<Row>,
    post_divergence_neg_mean: Option<Row>,
}

impl Serialize for SiblingPairObservation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (pre_divergence_pos_row, pre_divergence_neg_row) = self.pre_rows();
        SiblingPairWire {
            pair_id: &self.pair_id,
            split: self.split(),
            world_weight: self.world_weight,
            k_div: self.k_div(),
            layer_idx: self.layer_idx,
            hook_point: self.hook_point,
            pre_divergence_pos_row,
            pre_divergence_neg_row,
            post_divergence_pos_mean: self.post_means.as_ref().map(|rows| &rows.positive),
            post_divergence_neg_mean: self.post_means.as_ref().map(|rows| &rows.negative),
        }
        .serialize(serializer)
    }
}

impl TryFrom<SiblingPairWire<String, Vec<f64>>> for SiblingPairObservation {
    type Error = V2CompilerError;

    fn try_from(wire: SiblingPairWire<String, Vec<f64>>) -> Result<Self, Self::Error> {
        let offset = wire.k_div;
        let capture = match (
            wire.split,
            offset,
            wire.pre_divergence_pos_row,
            wire.pre_divergence_neg_row,
        ) {
            (SiblingObservationSplit::DevGuard, offset, positive, negative) => {
                let observations = match (positive, negative) {
                    (None, None) => GuardSideObservation::Uncaptured,
                    (Some(row), None) => GuardSideObservation::Positive(row),
                    (None, Some(row)) => GuardSideObservation::Negative(row),
                    (Some(positive), Some(negative)) => {
                        GuardSideObservation::Both { positive, negative }
                    }
                };
                SiblingCapture::DevGuard {
                    offset,
                    observations,
                }
            }
            (SiblingObservationSplit::CalibrationFit, offset, None, None) => {
                SiblingCapture::Uncaptured { offset }
            }
            (
                SiblingObservationSplit::CalibrationFit,
                Some(offset),
                Some(positive),
                Some(negative),
            ) => SiblingCapture::PreDecision(StrictPreDecisionPair {
                offset,
                positive,
                negative,
            }),
            (SiblingObservationSplit::CalibrationFit, _, _, _) => {
                return Err(V2CompilerError::MissingPreDivergenceCursor {
                    pair_id: wire.pair_id,
                    k_div: offset,
                });
            }
        };
        let post_means = match (wire.post_divergence_pos_mean, wire.post_divergence_neg_mean) {
            (Some(positive), Some(negative)) => Some(PostDivergenceMeanPair { positive, negative }),
            (None, None) => None,
            _ => {
                return Err(V2CompilerError::InvalidConfig {
                    context: "SiblingPairObservation",
                    reason: format!(
                        "pair `{}` carries half-populated post_divergence_*_mean",
                        wire.pair_id
                    ),
                })
            }
        };
        Ok(Self {
            pair_id: wire.pair_id,
            world_weight: wire.world_weight,
            layer_idx: wire.layer_idx,
            hook_point: wire.hook_point,
            capture,
            post_means,
        })
    }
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

fn validate_row_dim_and_finite(
    context: &'static str,
    row: &[f64],
    hidden_dim: usize,
) -> Result<(), V2CompilerError> {
    if row.len() != hidden_dim {
        return Err(V2CompilerError::DimensionMismatch {
            context,
            expected: hidden_dim,
            actual: row.len(),
        });
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(V2CompilerError::NonFiniteValue { context });
    }
    Ok(())
}

fn extract_midpoint_pair(
    pair: &SiblingPairObservation,
    hidden_dim: usize,
) -> Result<Option<(f64, Vec<f64>)>, V2CompilerError> {
    const CTX: &str = "fit_weighted_sibling_midpoint_covariance";
    match pair.split() {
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
    if let Some(rows) = pair.pre_decision() {
        validate_row_dim_and_finite(CTX, &rows.positive, hidden_dim)?;
        validate_row_dim_and_finite(CTX, &rows.negative, hidden_dim)?;
    }
    let Some(rows) = &pair.post_means else {
        return Ok(None);
    };
    validate_row_dim_and_finite(CTX, &rows.positive, hidden_dim)?;
    validate_row_dim_and_finite(CTX, &rows.negative, hidden_dim)?;
    let mid = rows
        .positive
        .iter()
        .zip(&rows.negative)
        .map(|(&a, &b)| 0.5 * (a + b))
        .collect();
    Ok(Some((pair.world_weight, mid)))
}

pub(crate) fn build_weighted_centered_rows(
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

/// Covariance from already centered rows, each scaled by the square root of its probability.
pub(crate) fn centered_gram(z_scaled: &StateMatrix) -> Result<StateMatrix, V2CompilerError> {
    let hidden_dim = z_scaled.hidden_dim();
    let z = z_scaled.to_faer();
    let gram = z.transpose() * &z;
    let mut symmetric = Vec::with_capacity(hidden_dim * hidden_dim);
    for r in 0..hidden_dim {
        for c in 0..hidden_dim {
            symmetric.push(0.5 * (gram[(r, c)] + gram[(c, r)]));
        }
    }
    StateMatrix::try_new("sibling midpoint covariance", hidden_dim, hidden_dim, symmetric)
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
    let g_pair = centered_gram(&z_scaled)?;
    let trace_g_pair = (0..hidden_dim).map(|i| g_pair.row(i)[i]).sum();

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

/// Validate capture site homogeneity and select only paired, pre-decision fit evidence.
pub fn strict_pre_decision_pairs(
    observations: &[SiblingPairObservation],
) -> Result<Vec<&StrictPreDecisionPair>, V2CompilerError> {
    validate_homogeneous_site_tags("strict_pre_decision_pairs", observations)?;
    observations
        .iter()
        .map(|pair| {
            pair.pre_decision()
                .ok_or_else(|| V2CompilerError::MissingPreDivergenceCursor {
                    pair_id: pair.pair_id.clone(),
                    k_div: pair.k_div(),
                })
        })
        .collect()
}

/// Construct the two routing-detector matrices from pre-decision pairs.
pub fn extract_strict_pre_divergence_cursors(
    pairs: &[&StrictPreDecisionPair],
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
    let mut pos_flat = Vec::with_capacity(pairs.len() * hidden_dim);
    let mut neg_flat = Vec::with_capacity(pairs.len() * hidden_dim);
    for rows in pairs {
        validate_row_dim_and_finite(CTX, &rows.positive, hidden_dim)?;
        validate_row_dim_and_finite(CTX, &rows.negative, hidden_dim)?;
        pos_flat.extend_from_slice(&rows.positive);
        neg_flat.extend_from_slice(&rows.negative);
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
                world_weight: 1.0,
                layer_idx: None,
                hook_point: None,
                capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                    offset: 2,
                    positive: vec![1.0, 0.0, 0.0, 0.0],
                    negative: vec![0.0, 1.0, 0.0, 0.0],
                }),
                post_means: Some(PostDivergenceMeanPair {
                    positive: vec![3.0, 2.0, 0.0, 0.0],
                    negative: vec![3.0, 0.0, 0.0, 0.0],
                }),
            },
            SiblingPairObservation {
                pair_id: "p2".into(),
                world_weight: 3.0,
                layer_idx: None,
                hook_point: None,
                capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                    offset: 1,
                    positive: vec![0.0, 0.0, 1.0, 0.0],
                    negative: vec![0.0, 0.0, 0.0, 1.0],
                }),
                post_means: Some(PostDivergenceMeanPair {
                    positive: vec![-1.0, -2.0, 1.0, 0.0],
                    negative: vec![-1.0, 0.0, 1.0, 0.0],
                }),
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
        let mut guard = serde_json::to_value(&bad[1]).unwrap();
        guard["split"] = "dev_guard".into();
        bad[1] = serde_json::from_value(guard).unwrap();
        assert!(fit_weighted_sibling_midpoint_covariance(&bad, 4, None, 4).is_err());
    }

    #[test]
    fn strict_pre_divergence_forbids_post_fallback() {
        let missing = vec![SiblingPairObservation {
            pair_id: "no_pre".into(),
            world_weight: 1.0,
            layer_idx: None,
            hook_point: None,
            capture: SiblingCapture::Uncaptured { offset: Some(0) },
            post_means: Some(PostDivergenceMeanPair {
                positive: vec![3.0, 4.0],
                negative: vec![5.0, 6.0],
            }),
        }];
        let err = strict_pre_decision_pairs(&missing).unwrap_err();
        assert!(matches!(
            err,
            V2CompilerError::MissingPreDivergenceCursor { .. }
        ));
    }
    #[test]
    fn legacy_capture_roundtrips_and_preserves_f64_solver_inputs() {
        // Adjacent integers above 2^24 would collapse to a single value in f32.
        let mut wire = serde_json::json!({
            "pair_id":"pre_and_post", "split":"calibration_fit", "world_weight":1.0, "k_div":0,
            "pre_divergence_pos_row":[16777217.0], "pre_divergence_neg_row":[16777216.0],
            "post_divergence_pos_mean":[16777217.0], "post_divergence_neg_mean":[16777217.0]
        });
        let fit: SiblingPairObservation = serde_json::from_str(&wire.to_string()).unwrap();
        assert_eq!(serde_json::to_value(&fit).unwrap(), wire);
        let (pos, neg) =
            extract_strict_pre_divergence_cursors(&[fit.pre_decision().unwrap()], 1).unwrap();
        assert_eq!(pos.row(0)[0] - neg.row(0)[0], 1.0);
        wire["pre_divergence_pos_row"] = serde_json::Value::Null;
        wire["pre_divergence_neg_row"] = serde_json::Value::Null;
        wire["post_divergence_pos_mean"] = serde_json::json!([16777216.0]);
        wire["post_divergence_neg_mean"] = serde_json::json!([16777216.0]);
        for offset in [Some(0), Some(9), None] {
            wire["k_div"] = serde_json::json!(offset);
            let post_only: SiblingPairObservation = serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(serde_json::to_value(&post_only).unwrap(), wire);
            assert!(post_only.pre_decision().is_none());
            assert_eq!(post_only.k_div(), offset);
            let (cov, _) =
                fit_weighted_sibling_midpoint_covariance(&[fit.clone(), post_only], 1, None, 1)
                    .unwrap();
            assert!((cov.row(0)[0] - 0.25).abs() < 1e-12);
        }
    }

    #[test]
    fn guard_wire_roundtrips_each_side_without_entering_fit() {
        for observations in [
            GuardSideObservation::Uncaptured,
            GuardSideObservation::Positive(vec![1.0]),
            GuardSideObservation::Negative(vec![-2.0]),
            GuardSideObservation::Both {
                positive: vec![1.0],
                negative: vec![-2.0],
            },
        ] {
            for offset in [None, Some(0), Some(3)] {
                let (pos, neg) = observations.rows();
                let wire = serde_json::json!({
                    "pair_id": "guard", "world_weight": 1.0, "split": "dev_guard", "k_div": offset,
                    "pre_divergence_pos_row": pos, "pre_divergence_neg_row": neg,
                    "post_divergence_pos_mean": null, "post_divergence_neg_mean": null
                });
                let pair: SiblingPairObservation = serde_json::from_value(wire.clone()).unwrap();
                assert_eq!(serde_json::to_value(&pair).unwrap(), wire);
                assert_eq!(
                    pair.capture,
                    SiblingCapture::DevGuard {
                        offset,
                        observations: observations.clone()
                    }
                );
                assert!(strict_pre_decision_pairs(&[pair]).is_err());
            }
        }
    }

    #[test]
    fn legacy_wire_rejects_partial_fit_and_half_present_post_means() {
        let valid = serde_json::json!({
            "pair_id":"p", "split":"calibration_fit", "world_weight":1.0, "k_div":2,
            "pre_divergence_pos_row":[1.0], "pre_divergence_neg_row":[0.0],
            "post_divergence_pos_mean":[1.0], "post_divergence_neg_mean":[0.0]
        });
        for missing in ["k_div", "pre_divergence_pos_row", "pre_divergence_neg_row"] {
            let mut wire = valid.clone();
            wire.as_object_mut().unwrap().remove(missing);
            assert!(
                serde_json::from_value::<SiblingPairObservation>(wire).is_err(),
                "{missing}"
            );
        }
        for split in ["calibration_fit", "dev_guard"] {
            for missing in ["post_divergence_pos_mean", "post_divergence_neg_mean"] {
                let mut wire = valid.clone();
                wire["split"] = split.into();
                wire[missing] = serde_json::Value::Null;
                assert!(
                    serde_json::from_value::<SiblingPairObservation>(wire).is_err(),
                    "{split} {missing}"
                );
            }
        }
    }
}
