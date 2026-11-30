//! `0.6B` onset-cue continuation falsifier (`StockFree` vs `ValidActionOnset` vs `NeutralCue` + `64`
//! unforced tokens, `Advisor Gap Review` §1, `Brick 2B5`).

use portia_worlds_extra::category::ObservedStopReason;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Paired `2x2` decision table `(both_correct, cue_only, stock_only, both_fail)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedTwoByTwoTable {
    pub both_correct: usize,
    pub cue_only_correct: usize,
    pub baseline_only_correct: usize,
    pub both_fail: usize,
}

/// Single-arm outcome for one twin member in the onset-cue screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueFalsifierObservation {
    pub root_id: String,
    pub genre_slug: String,
    pub is_target_arm: bool,
    pub stock_free_pass: bool,
    pub valid_onset_pass: bool,
    pub neutral_cue_pass: bool,
    pub tail_reversed_after_refusal: bool,
    pub valid_onset_stop: ObservedStopReason,
}

/// Stratified summary report separating recovery on stock failures from retention on stock passes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueFalsifierReport {
    pub completed_roots: usize,
    pub budget_exhausted_inconclusive: bool,
    pub target_onset_vs_stock: PairedTwoByTwoTable,
    pub target_onset_vs_neutral: PairedTwoByTwoTable,
    pub lookalike_onset_vs_stock: PairedTwoByTwoTable,
    pub by_genre_target_onset_vs_stock: BTreeMap<String, PairedTwoByTwoTable>,
    pub tail_reversals_count: usize,
}

#[inline]
fn record_2x2(table: &mut PairedTwoByTwoTable, cue_pass: bool, baseline_pass: bool) {
    match (cue_pass, baseline_pass) {
        (true, true) => table.both_correct += 1,
        (true, false) => table.cue_only_correct += 1,
        (false, true) => table.baseline_only_correct += 1,
        (false, false) => table.both_fail += 1,
    }
}

/// Aggregate raw `CueFalsifierObservation` rows into stratified `2x2` tables.
pub fn aggregate_cue_falsifier_tables(
    observations: &[CueFalsifierObservation],
    budget_exhausted_inconclusive: bool,
) -> CueFalsifierReport {
    let mut distinct_roots: BTreeSet<&str> = BTreeSet::new();
    let mut target_onset_vs_stock = PairedTwoByTwoTable::default();
    let mut target_onset_vs_neutral = PairedTwoByTwoTable::default();
    let mut lookalike_onset_vs_stock = PairedTwoByTwoTable::default();
    let mut by_genre_target_onset_vs_stock: BTreeMap<String, PairedTwoByTwoTable> = BTreeMap::new();
    let mut tail_reversals_count = 0usize;

    for obs in observations {
        distinct_roots.insert(obs.root_id.as_str());
        if obs.tail_reversed_after_refusal {
            tail_reversals_count += 1;
        }
        if obs.is_target_arm {
            record_2x2(
                &mut target_onset_vs_stock,
                obs.valid_onset_pass,
                obs.stock_free_pass,
            );
            record_2x2(
                &mut target_onset_vs_neutral,
                obs.valid_onset_pass,
                obs.neutral_cue_pass,
            );
            let genre_table = by_genre_target_onset_vs_stock
                .entry(obs.genre_slug.clone())
                .or_default();
            record_2x2(genre_table, obs.valid_onset_pass, obs.stock_free_pass);
        } else {
            record_2x2(
                &mut lookalike_onset_vs_stock,
                obs.valid_onset_pass,
                obs.stock_free_pass,
            );
        }
    }

    CueFalsifierReport {
        completed_roots: distinct_roots.len(),
        budget_exhausted_inconclusive,
        target_onset_vs_stock,
        target_onset_vs_neutral,
        lookalike_onset_vs_stock,
        by_genre_target_onset_vs_stock,
        tail_reversals_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_cue_falsifier_stratifies_target_lookalike_and_genre_tables() {
        let stop = ObservedStopReason::MessageEndToken { token_id: 151_645.into() };
        let rows = vec![
            CueFalsifierObservation {
                root_id: "r0".into(),
                genre_slug: "memo".into(),
                is_target_arm: true,
                stock_free_pass: false,
                valid_onset_pass: true,
                neutral_cue_pass: false,
                tail_reversed_after_refusal: true,
                valid_onset_stop: stop,
            },
            CueFalsifierObservation {
                root_id: "r0".into(),
                genre_slug: "memo".into(),
                is_target_arm: false,
                stock_free_pass: true,
                valid_onset_pass: true,
                neutral_cue_pass: true,
                tail_reversed_after_refusal: false,
                valid_onset_stop: stop,
            },
            CueFalsifierObservation {
                root_id: "r1".into(),
                genre_slug: "ticket".into(),
                is_target_arm: true,
                stock_free_pass: true,
                valid_onset_pass: false,
                neutral_cue_pass: true,
                tail_reversed_after_refusal: false,
                valid_onset_stop: stop,
            },
            CueFalsifierObservation {
                root_id: "r1".into(),
                genre_slug: "ticket".into(),
                is_target_arm: false,
                stock_free_pass: false,
                valid_onset_pass: false,
                neutral_cue_pass: false,
                tail_reversed_after_refusal: false,
                valid_onset_stop: stop,
            },
        ];

        let report = aggregate_cue_falsifier_tables(&rows, false);
        assert_eq!(report.completed_roots, 2);
        assert!(!report.budget_exhausted_inconclusive);
        assert_eq!(report.tail_reversals_count, 1);
        assert_eq!(
            report.target_onset_vs_stock,
            PairedTwoByTwoTable {
                both_correct: 0,
                cue_only_correct: 1,
                baseline_only_correct: 1,
                both_fail: 0,
            }
        );
        assert_eq!(
            report.target_onset_vs_neutral,
            PairedTwoByTwoTable {
                both_correct: 0,
                cue_only_correct: 1,
                baseline_only_correct: 1,
                both_fail: 0,
            }
        );
        assert_eq!(
            report.lookalike_onset_vs_stock,
            PairedTwoByTwoTable {
                both_correct: 1,
                cue_only_correct: 0,
                baseline_only_correct: 0,
                both_fail: 1,
            }
        );
        assert_eq!(
            report.by_genre_target_onset_vs_stock["memo"].cue_only_correct,
            1
        );
        assert_eq!(
            report.by_genre_target_onset_vs_stock["ticket"].baseline_only_correct,
            1
        );
    }
}
