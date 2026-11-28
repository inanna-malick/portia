//! `ChoiceTape` operand generation across `1`-digit (`GSM8K`) to `7`-digit (`GSM-Hard`) bands
//! and `proptest` strategies for [`InstantiatedWordProblem`].

use std::sync::OnceLock;

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::instantiate::instantiate_word_problem;
use super::{
    WordProblemDagShape, WordProblemFraming, WordProblemMagnitudeBand, WordProblemSlotValues,
    WordShellLanguage,
};
use crate::category::reduction::ReductionWorldSpec;
use crate::category::tape::{
    CategoryDomainKind, CategoryPartition, ChoiceTape, LatentRootId, ShrinkStage,
};
use crate::category::world::RenderedPrompt;

/// Fully instantiated word problem pairing rendered natural-language prompt with its pure
/// prompt-free `ReductionWorldSpec` (`ReductionAlgebra::ExactRational`) for `StandardCategoryGrader`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstantiatedWordProblem {
    pub root_id: LatentRootId,
    pub shell_id: String,
    pub language: WordShellLanguage,
    pub framing: WordProblemFraming,
    pub dag_shape: WordProblemDagShape,
    pub magnitude_band: WordProblemMagnitudeBand,
    pub slots: WordProblemSlotValues,
    pub expected_answer: i64,
    pub rendered_prompt: RenderedPrompt,
    pub world_spec: ReductionWorldSpec,
}

/// Draw a uniform integer in `[lo, hi] \ forbidden` in `O(|forbidden|)` without rejection loops.
pub(super) fn choose_distinct_in_range(
    tape: &mut ChoiceTape,
    label: &str,
    lo: i64,
    hi: i64,
    forbidden: &[i64],
) -> i64 {
    debug_assert!(lo <= hi, "invalid range [{lo}, {hi}] for {label}");
    let mut blocked: Vec<i64> = forbidden.iter().copied().filter(|&v| v >= lo && v <= hi).collect();
    blocked.sort_unstable();
    blocked.dedup();
    assert!(
        (blocked.len() as i64) < (hi - lo + 1),
        "exhausted range [{lo}, {hi}] after excluding {blocked:?} on {label}"
    );
    let mut val = tape.choose_range(ShrinkStage::Leaf, label, lo, hi - blocked.len() as i64);
    for &b in &blocked {
        if val >= b {
            val += 1;
        }
    }
    val
}

fn one_digit_mul_add_div_tuples() -> &'static [(i64, i64, i64, i64)] {
    static TUPLES: OnceLock<Vec<(i64, i64, i64, i64)>> = OnceLock::new();
    TUPLES.get_or_init(|| {
        let mut out = Vec::new();
        for a in 2..=9 {
            for b in 2..=9 {
                if b == a {
                    continue;
                }
                for d in 2..=9 {
                    if d == a || d == b {
                        continue;
                    }
                    for c in 2..=9 {
                        if c != a && c != b && c != d && (a * b + c) % d == 0 {
                            out.push((a, b, c, d));
                        }
                    }
                }
            }
        }
        out
    })
}

fn one_digit_chain_sub_tuples() -> &'static [(i64, i64, i64)] {
    static TUPLES: OnceLock<Vec<(i64, i64, i64)>> = OnceLock::new();
    TUPLES.get_or_init(|| {
        let mut out = Vec::new();
        for a in 2..=9 {
            for b in 2..=9 {
                for c in 2..=9 {
                    if a != b && a != c && b != c && a > b + c {
                        out.push((a, b, c));
                    }
                }
            }
        }
        out
    })
}

/// Draw valid positive, strictly pairwise-distinct integer slot values `(A, B, C, [D], [U])` in
/// `band` (`0` rejection loops) satisfying positivity and exact-divisibility invariants.
pub fn draw_slot_values_for_shape(
    tape: &mut ChoiceTape,
    dag_shape: WordProblemDagShape,
    band: WordProblemMagnitudeBand,
    has_distractor: bool,
    path_prefix: &str,
) -> WordProblemSlotValues {
    let (lo, hi) = band.inclusive_bounds();
    let (a, b, c, d) = match dag_shape {
        WordProblemDagShape::MulAdd => {
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), lo, hi);
            let b = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_b"), lo, hi, &[a]);
            let c = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_c"), lo, hi, &[a, b]);
            (a, b, c, None)
        }
        WordProblemDagShape::MulSub => {
            let a_lo = if band == WordProblemMagnitudeBand::Gsm8kOneDigit { 3 } else { lo };
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), a_lo, hi);
            let b = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_b"), a_lo, hi, &[a]);
            let max_c = (a.saturating_mul(b) - 1).min(hi).max(lo);
            let c = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_c"), lo, max_c, &[a, b]);
            (a, b, c, None)
        }
        WordProblemDagShape::TwoTermSum => {
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), lo, hi);
            let b = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_b"), lo, hi, &[a]);
            let c = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_c"), lo, hi, &[a, b]);
            let d = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_d"), lo, hi, &[a, b, c]);
            (a, b, c, Some(d))
        }
        WordProblemDagShape::DiffMul => {
            let b = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_b"), lo, hi - 1);
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), b + 1, hi);
            let c = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_c"), lo, hi, &[a, b]);
            (a, b, c, None)
        }
        WordProblemDagShape::MulAddDiv => {
            if band == WordProblemMagnitudeBand::Gsm8kOneDigit {
                let tuples = one_digit_mul_add_div_tuples();
                let pick = tape.choose_index(ShrinkStage::Leaf, &format!("{path_prefix}/slot_1d_mad"), tuples.len() as u64);
                let (a, b, c, d) = tuples[pick];
                (a, b, c, Some(d))
            } else {
                let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), lo, hi);
                let b = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_b"), lo, hi, &[a]);
                let d_hi = (2 * lo - 1).max(lo + 4).min(hi);
                let d = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_d"), lo, d_hi, &[a, b]);
                let (prod, di, lo_i, hi_i) = (i128::from(a) * i128::from(b), i128::from(d), i128::from(lo), i128::from(hi));
                let c0 = di - (prod % di);
                let min_m = if c0 >= lo_i { 0i64 } else { ((lo_i - c0 + di - 1) / di) as i64 };
                let max_m = ((hi_i - c0) / di).max(i128::from(min_m)) as i64;
                let collide_ms: Vec<i64> = [a, b, d]
                    .into_iter()
                    .filter_map(|forb| {
                        let diff = i128::from(forb) - c0;
                        (diff >= 0 && diff % di == 0).then(|| (diff / di) as i64)
                    })
                    .collect();
                let m = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_c_mult"), min_m, max_m, &collide_ms);
                let c = (c0 + i128::from(m) * di) as i64;
                (a, b, c, Some(d))
            }
        }
        WordProblemDagShape::ChainSub => {
            if band == WordProblemMagnitudeBand::Gsm8kOneDigit {
                let tuples = one_digit_chain_sub_tuples();
                let pick = tape.choose_index(ShrinkStage::Leaf, &format!("{path_prefix}/slot_1d_csub"), tuples.len() as u64);
                let (a, b, c) = tuples[pick];
                (a, b, c, None)
            } else {
                let a_lo = (3 * lo + 2).min(hi);
                let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), a_lo, hi);
                let max_b = (a - lo - 2).min(hi).max(lo);
                let b = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_b"), lo, max_b, &[a]);
                let max_c = (a - b - 1).min(hi).max(lo);
                let c = choose_distinct_in_range(tape, &format!("{path_prefix}/slot_c"), lo, max_c, &[a, b]);
                (a, b, c, None)
            }
        }
    };

    let u_distractor = if has_distractor {
        let ans = dag_shape.evaluate_exact(a, b, c, d).unwrap_or(0);
        let mut forbidden = vec![a, b, c, ans];
        if let Some(dv) = d {
            forbidden.push(dv);
        }
        Some(choose_distinct_in_range(tape, &format!("{path_prefix}/slot_u"), lo, hi, &forbidden))
    } else {
        None
    };

    WordProblemSlotValues { a, b, c, d, u_distractor }
}

/// `proptest` strategy spanning all `7` magnitude bands (`1`-digit `GSM8K` to `7`-digit `GSM-Hard`),
/// all `6` languages, all `5` framings, and all `6` algebraic DAG shapes in `0 ms` on CPU.
pub fn arb_word_problem_instance(
    partition: CategoryPartition,
) -> impl Strategy<Value = (InstantiatedWordProblem, ChoiceTape)> {
    assert!(
        partition.permits_primary_fit_or_dev_render(),
        "arb_word_problem_instance requires CalibrationFit or InternalDev"
    );
    (any::<u64>(), 0u64..100_000u64).prop_map(move |(seed, idx)| {
        let root_id = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, idx);
        let mut tape = ChoiceTape::new(root_id);
        let inst = instantiate_word_problem(&mut tape)
            .expect("valid CalibrationFit/InternalDev word-problem instantiation");
        (inst, tape)
    })
}

/// `proptest` strategy pinned to a specific [`WordProblemMagnitudeBand`].
pub fn arb_word_problem_instance_in_band(
    partition: CategoryPartition,
    band: WordProblemMagnitudeBand,
) -> impl Strategy<Value = (InstantiatedWordProblem, ChoiceTape)> {
    assert!(
        partition.permits_primary_fit_or_dev_render(),
        "arb_word_problem_instance_in_band requires CalibrationFit or InternalDev"
    );
    let band_idx = WordProblemMagnitudeBand::ALL.iter().position(|&b| b == band).unwrap_or(0) as i64;
    (any::<u64>(), 0u64..100_000u64).prop_map(move |(seed, idx)| {
        let root_id = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, idx);
        let mut tape = ChoiceTape::new(root_id);
        tape.forced_overrides.insert("word_shell/magnitude_band".to_owned(), band_idx);
        let inst = instantiate_word_problem(&mut tape)
            .expect("valid band-pinned word-problem instantiation");
        (inst, tape)
    })
}
