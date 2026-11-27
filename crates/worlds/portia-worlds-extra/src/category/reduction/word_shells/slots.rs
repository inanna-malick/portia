//! `ChoiceTape` operand generation across `1`-digit (`GSM8K`) to `7`-digit (`GSM-Hard`) bands
//! and `proptest` strategies for [`InstantiatedWordProblem`].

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

/// Draw valid positive integer slot values `(A, B, C, [D], [U])` in `band` (`0` rejection loops)
/// satisfying positivity and exact-divisibility invariants for `dag_shape`.
pub fn draw_slot_values_for_shape(
    tape: &mut ChoiceTape,
    dag_shape: WordProblemDagShape,
    band: WordProblemMagnitudeBand,
    has_distractor: bool,
    path_prefix: &str,
) -> WordProblemSlotValues {
    let (lo, hi) = band.inclusive_bounds();
    let u_distractor = if has_distractor {
        Some(tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_u"), lo, hi))
    } else {
        None
    };

    match dag_shape {
        WordProblemDagShape::MulAdd => {
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), lo, hi);
            let b = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_b"), lo, hi);
            let c = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_c"), lo, hi);
            WordProblemSlotValues {
                a,
                b,
                c,
                d: None,
                u_distractor,
            }
        }
        WordProblemDagShape::MulSub => {
            let a_lo = if band == WordProblemMagnitudeBand::Gsm8kOneDigit {
                3
            } else {
                lo
            };
            let a =
                tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), a_lo, hi);
            let b =
                tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_b"), a_lo, hi);
            let max_c = (a.saturating_mul(b) - 1).min(hi).max(lo);
            let c =
                tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_c"), lo, max_c);
            WordProblemSlotValues {
                a,
                b,
                c,
                d: None,
                u_distractor,
            }
        }
        WordProblemDagShape::TwoTermSum => {
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), lo, hi);
            let b = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_b"), lo, hi);
            let c = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_c"), lo, hi);
            let d = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_d"), lo, hi);
            WordProblemSlotValues {
                a,
                b,
                c,
                d: Some(d),
                u_distractor,
            }
        }
        WordProblemDagShape::DiffMul => {
            let b = tape.choose_range(
                ShrinkStage::Leaf,
                &format!("{path_prefix}/slot_b"),
                lo,
                hi - 1,
            );
            let a = tape.choose_range(
                ShrinkStage::Leaf,
                &format!("{path_prefix}/slot_a"),
                b + 1,
                hi,
            );
            let c = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_c"), lo, hi);
            WordProblemSlotValues {
                a,
                b,
                c,
                d: None,
                u_distractor,
            }
        }
        WordProblemDagShape::MulAddDiv => {
            let a = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), lo, hi);
            let b = tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_b"), lo, hi);
            if band == WordProblemMagnitudeBand::Gsm8kOneDigit {
                let d =
                    tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_d"), 2, 7);
                let rem = (a * b) % d;
                let base_c = d - rem;
                let mut c = if base_c < 2 { base_c + d } else { base_c };
                if c + d <= 9
                    && tape.choose_bool(ShrinkStage::Leaf, &format!("{path_prefix}/slot_c_step"))
                {
                    c += d;
                }
                WordProblemSlotValues {
                    a,
                    b,
                    c,
                    d: Some(d),
                    u_distractor,
                }
            } else {
                let d_hi = (4 * lo).min(hi);
                let d = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_d"),
                    lo,
                    d_hi,
                );
                let prod = i128::from(a) * i128::from(b);
                let di = i128::from(d);
                let c0 = di - (prod % di);
                let lo_i = i128::from(lo);
                let hi_i = i128::from(hi);
                let min_m = if c0 >= lo_i {
                    0i64
                } else {
                    ((lo_i - c0 + di - 1) / di) as i64
                };
                let max_m = ((hi_i - c0) / di).max(i128::from(min_m)) as i64;
                let m = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_c_mult"),
                    min_m,
                    max_m,
                );
                let c = (c0 + i128::from(m) * di) as i64;
                WordProblemSlotValues {
                    a,
                    b,
                    c,
                    d: Some(d),
                    u_distractor,
                }
            }
        }
        WordProblemDagShape::ChainSub => {
            if band == WordProblemMagnitudeBand::Gsm8kOneDigit {
                let a =
                    tape.choose_range(ShrinkStage::Leaf, &format!("{path_prefix}/slot_a"), 6, 9);
                let b = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_b"),
                    2,
                    a - 3,
                );
                let c = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_c"),
                    2,
                    a - b - 1,
                );
                WordProblemSlotValues {
                    a,
                    b,
                    c,
                    d: None,
                    u_distractor,
                }
            } else {
                let a_lo = (3 * lo).min(hi);
                let a = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_a"),
                    a_lo,
                    hi,
                );
                let max_b = (a - lo - 1).min(hi).max(lo);
                let b = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_b"),
                    lo,
                    max_b,
                );
                let max_c = (a - b - 1).min(hi).max(lo);
                let c = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("{path_prefix}/slot_c"),
                    lo,
                    max_c,
                );
                WordProblemSlotValues {
                    a,
                    b,
                    c,
                    d: None,
                    u_distractor,
                }
            }
        }
    }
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
    let band_idx = WordProblemMagnitudeBand::ALL
        .iter()
        .position(|&b| b == band)
        .unwrap_or(0) as i64;
    (any::<u64>(), 0u64..100_000u64).prop_map(move |(seed, idx)| {
        let root_id = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, idx);
        let mut tape = ChoiceTape::new(root_id);
        tape.forced_overrides
            .insert("word_shell/magnitude_band".to_owned(), band_idx);
        let inst = instantiate_word_problem(&mut tape)
            .expect("valid band-pinned word-problem instantiation");
        (inst, tape)
    })
}
