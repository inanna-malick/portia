//! Stratified label-permuted twin recompile control (`Advisor Gap Review` §3, `concolic::label_permuted`).
//!
//! Reverses target-action supervision on exactly 50% of twin families within each `(renderer, genre)`
//! stratum under a fixed seed and verifies comparable edit norm & fit-set firing magnitude so an
//! inert/infeasible permuted fit is flagged `Inconclusive` rather than silently passed.

use crate::error::V2CompilerError;
use crate::numerics::{SplitMix64, StateMatrix};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One twin family inside a declared `(renderer, genre)` stratum for label-permuted control fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwinFamilyFitGroup {
    pub family_id: String,
    pub stratum_key: String,
    pub target_arm_states: StateMatrix,
    pub lookalike_arm_states: StateMatrix,
}

/// Validity verdict for a label-permuted control compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelPermutedValidity {
    ActiveValidControl,
    InconclusiveInert,
    InconclusiveInfeasible,
}

/// Receipt emitted by [`certify_label_permuted_control_receipt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelPermutedControlReceipt {
    pub seed: u64,
    pub total_families: usize,
    pub reversed_family_ids: Vec<String>,
    pub validity: LabelPermutedValidity,
    pub edit_norm_ratio_perm_over_real: f64,
    pub real_fit_pos_firing_l2_mean: f64,
    pub permuted_fit_pos_firing_l2_mean: f64,
    pub fit_firing_ratio_perm_over_real: f64,
}

fn swap_half<'a>(
    sorted_stratum_families: &[&'a TwinFamilyFitGroup],
    rng: &mut SplitMix64,
    reversed_ids: &mut BTreeSet<&'a str>,
) {
    let n = sorted_stratum_families.len();
    let k_rev = n / 2;
    let mut indices: Vec<usize> = (0..n).collect();
    for i in 0..n.saturating_sub(1) {
        let j = i + rng.next_usize(n - i);
        indices.swap(i, j);
    }
    for &idx in &indices[..k_rev] {
        reversed_ids.insert(sorted_stratum_families[idx].family_id.as_str());
    }
}

/// Deterministically reverse target vs. lookalike supervision on half of `groups` within each
/// `stratum_key` using `seed`, assemble the permuted `(pos_states, neg_states)` fit matrices,
/// and return `(pos_states, neg_states, reversed_family_ids)`.
pub fn build_stratified_label_permuted_fit_split(
    groups: &[TwinFamilyFitGroup],
    hidden_dim: usize,
    seed: u64,
) -> Result<(StateMatrix, StateMatrix, Vec<String>), V2CompilerError> {
    const CTX: &str = "build_stratified_label_permuted_fit_split";
    if hidden_dim == 0 || groups.is_empty() {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: groups.len(),
            ncols: hidden_dim,
        });
    }

    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    let mut strata: BTreeMap<&str, Vec<&TwinFamilyFitGroup>> = BTreeMap::new();
    for g in groups {
        if g.family_id.trim().is_empty() {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: "TwinFamilyFitGroup family_id must be non-empty".to_string(),
            });
        }
        if !seen_ids.insert(g.family_id.as_str()) {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!("duplicate family_id `{}` in label-permuted split", g.family_id),
            });
        }
        if g.target_arm_states.hidden_dim() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "build_stratified_label_permuted_fit_split(target_arm_states)",
                expected: hidden_dim,
                actual: g.target_arm_states.hidden_dim(),
            });
        }
        if g.lookalike_arm_states.hidden_dim() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "build_stratified_label_permuted_fit_split(lookalike_arm_states)",
                expected: hidden_dim,
                actual: g.lookalike_arm_states.hidden_dim(),
            });
        }
        if g.target_arm_states.nrows() == 0 || g.lookalike_arm_states.nrows() == 0 {
            return Err(V2CompilerError::EmptyMatrix {
                context: CTX,
                nrows: g
                    .target_arm_states
                    .nrows()
                    .min(g.lookalike_arm_states.nrows()),
                ncols: hidden_dim,
            });
        }
        for (mat, m_ctx) in [
            (
                &g.target_arm_states,
                "build_stratified_label_permuted_fit_split(target_arm_states)",
            ),
            (
                &g.lookalike_arm_states,
                "build_stratified_label_permuted_fit_split(lookalike_arm_states)",
            ),
        ] {
            for r in 0..mat.nrows() {
                if mat.row(r).iter().any(|v| !v.is_finite()) {
                    return Err(V2CompilerError::NonFiniteValue { context: m_ctx });
                }
            }
        }
        strata.entry(g.stratum_key.as_str()).or_default().push(g);
    }

    let mut rng = SplitMix64::new(seed);
    let mut reversed_set: BTreeSet<&str> = BTreeSet::new();
    for (stratum_key, mut fam_list) in strata {
        if fam_list.len() < 2 {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!(
                    "stratum `{stratum_key}` has {} family (< 2 required for stratified 50% reversal)",
                    fam_list.len()
                ),
            });
        }
        fam_list.sort_by(|a, b| a.family_id.cmp(&b.family_id));
        swap_half(&fam_list, &mut rng, &mut reversed_set);
    }

    let mut pos_blocks: Vec<&StateMatrix> = Vec::with_capacity(groups.len());
    let mut neg_blocks: Vec<&StateMatrix> = Vec::with_capacity(groups.len());
    for g in groups {
        if reversed_set.contains(g.family_id.as_str()) {
            pos_blocks.push(&g.lookalike_arm_states);
            neg_blocks.push(&g.target_arm_states);
        } else {
            pos_blocks.push(&g.target_arm_states);
            neg_blocks.push(&g.lookalike_arm_states);
        }
    }

    let pos_states = StateMatrix::vstack(CTX, &pos_blocks)?;
    let neg_states = StateMatrix::vstack(CTX, &neg_blocks)?;
    let reversed_family_ids: Vec<String> = reversed_set.into_iter().map(str::to_string).collect();
    Ok((pos_states, neg_states, reversed_family_ids))
}

/// Certify whether a compiled label-permuted artifact has material edit norm (`[0.50, 2.00]`)
/// and fit-set positive firing (`>= 0.50` of real) to serve as an `ActiveValidControl`.
pub fn certify_label_permuted_control_receipt(
    seed: u64,
    total_families: usize,
    reversed_family_ids: Vec<String>,
    real_edit_norm: f64,
    perm_edit_norm: Option<f64>,
    real_fit_pos_firing_l2_mean: f64,
    permuted_fit_pos_firing_l2_mean: f64,
) -> LabelPermutedControlReceipt {
    let real_fire_clean = if real_fit_pos_firing_l2_mean.is_finite() {
        real_fit_pos_firing_l2_mean
    } else {
        0.0
    };
    let perm_fire_clean = if permuted_fit_pos_firing_l2_mean.is_finite() {
        permuted_fit_pos_firing_l2_mean
    } else {
        0.0
    };
    let fit_firing_ratio = if real_fit_pos_firing_l2_mean.is_finite()
        && real_fit_pos_firing_l2_mean > 1e-12
        && permuted_fit_pos_firing_l2_mean.is_finite()
        && permuted_fit_pos_firing_l2_mean >= 0.0
    {
        permuted_fit_pos_firing_l2_mean / real_fit_pos_firing_l2_mean
    } else {
        0.0
    };

    let (validity, edit_norm_ratio) = match perm_edit_norm {
        None => (LabelPermutedValidity::InconclusiveInfeasible, 0.0),
        Some(p_norm) => {
            let valid_inputs = real_edit_norm.is_finite()
                && real_edit_norm > 1e-12
                && p_norm.is_finite()
                && p_norm >= 0.0
                && real_fit_pos_firing_l2_mean.is_finite()
                && real_fit_pos_firing_l2_mean > 1e-12
                && permuted_fit_pos_firing_l2_mean.is_finite()
                && permuted_fit_pos_firing_l2_mean >= 0.0;
            let norm_ratio = if real_edit_norm.is_finite()
                && real_edit_norm > 1e-12
                && p_norm.is_finite()
                && p_norm >= 0.0
            {
                p_norm / real_edit_norm
            } else {
                0.0
            };
            let verdict = if valid_inputs
                && (0.50..=2.00).contains(&norm_ratio)
                && fit_firing_ratio >= 0.50
            {
                LabelPermutedValidity::ActiveValidControl
            } else {
                LabelPermutedValidity::InconclusiveInert
            };
            (verdict, norm_ratio)
        }
    };

    LabelPermutedControlReceipt {
        seed,
        total_families,
        reversed_family_ids,
        validity,
        edit_norm_ratio_perm_over_real: edit_norm_ratio,
        real_fit_pos_firing_l2_mean: real_fire_clean,
        permuted_fit_pos_firing_l2_mean: perm_fire_clean,
        fit_firing_ratio_perm_over_real: fit_firing_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_group(id: &str, stratum: &str, t: f64, l: f64) -> TwinFamilyFitGroup {
        TwinFamilyFitGroup {
            family_id: id.into(),
            stratum_key: stratum.into(),
            target_arm_states: StateMatrix::try_new("t", 1, 2, vec![t, 0.0]).unwrap(),
            lookalike_arm_states: StateMatrix::try_new("l", 1, 2, vec![0.0, l]).unwrap(),
        }
    }

    #[test]
    fn stratified_reversal_and_receipt_gates_hold() {
        let groups = vec![
            mk_group("f1", "s_a", 1.0, 10.0),
            mk_group("f2", "s_a", 2.0, 20.0),
            mk_group("f3", "s_b", 3.0, 30.0),
            mk_group("f4", "s_b", 4.0, 40.0),
        ];
        let (pos, neg, rev) = build_stratified_label_permuted_fit_split(&groups, 2, 77).unwrap();
        assert_eq!(pos.nrows(), 4);
        assert_eq!(neg.nrows(), 4);
        assert_eq!(rev.len(), 2);

        let r_valid = certify_label_permuted_control_receipt(
            77,
            4,
            rev.clone(),
            2.0,
            Some(2.4),
            1.0,
            0.75,
        );
        assert_eq!(r_valid.validity, LabelPermutedValidity::ActiveValidControl);

        let r_infeas =
            certify_label_permuted_control_receipt(77, 4, rev.clone(), 2.0, None, 1.0, 0.0);
        assert_eq!(
            r_infeas.validity,
            LabelPermutedValidity::InconclusiveInfeasible
        );

        let r_inert = certify_label_permuted_control_receipt(77, 4, rev, 2.0, Some(0.2), 1.0, 0.8);
        assert_eq!(r_inert.validity, LabelPermutedValidity::InconclusiveInert);
    }
}
