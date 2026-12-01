use super::{QuantitativeSeed, QuantitativeTwinFamily};
use crate::category::{
    CategoryWorldSpec, ChoiceTape, ReductionTwinKind, RenderedPrompt, RenderedTwinPrompts,
    ShrinkBudget, ShrinkReport, TwinMorphism, TwinPair,
};

/// Preserve a failing predicate while moving down the four finite nuisance axes. Retest
/// earlier rejected edges after a successful move because the model need not be monotone.
fn shrink<T>(
    mut seed: QuantitativeSeed,
    initial: T,
    budget: ShrinkBudget,
    mut try_child: impl FnMut(&QuantitativeSeed) -> Option<T>,
) -> ShrinkReport<T> {
    let mut report = ShrinkReport {
        minimized: initial,
        evaluations_used: 0,
        phase_a_reductions: 0,
        phase_b_reductions: 0,
        budget_exhausted: false,
        locally_minimal_1step: false,
    };
    loop {
        let mut advanced = false;
        for (axis, child) in seed.lower_covers() {
            if report.evaluations_used == budget.max_evaluations {
                report.budget_exhausted = true;
                return report;
            }
            report.evaluations_used += 1;
            if let Some(value) = try_child(&child) {
                seed = child;
                report.minimized = value;
                if axis == QuantitativeTwinFamily::RelevantDistractor {
                    report.phase_a_reductions += 1;
                } else {
                    report.phase_b_reductions += 1;
                }
                advanced = true;
                break;
            }
        }
        if !advanced {
            report.locally_minimal_1step = true;
            return report;
        }
    }
}

pub(crate) fn shrink_pair(
    initial: TwinPair,
    budget: ShrinkBudget,
    mut fails: impl FnMut(&TwinPair, &RenderedTwinPrompts) -> bool,
) -> ShrinkReport<TwinPair> {
    let TwinMorphism::Reduction(ReductionTwinKind::Quantitative { family, ref source }) =
        initial.morphism
    else {
        unreachable!()
    };
    let seed = source.clone();
    let reversed = initial.action_assignment_reversed;
    shrink(seed, initial, budget, |child| {
        let (pair, prompts) = child
            .twin(family)
            .expect("lower cover preserves quantitative partition");
        let pair = if reversed {
            pair.reverse_action_assignment()
        } else {
            pair
        };
        fails(&pair, &prompts).then_some(pair)
    })
}
pub(crate) fn shrink_world(
    initial: CategoryWorldSpec,
    tape: ChoiceTape,
    budget: ShrinkBudget,
    mut fails: impl FnMut(&CategoryWorldSpec, &RenderedPrompt) -> bool,
) -> ShrinkReport<(CategoryWorldSpec, ChoiceTape)> {
    let seed = QuantitativeSeed::from_tape(&tape).expect("valid quantitative source tape");
    shrink(seed, (initial, tape), budget, |child| {
        let (world, prompt) = child
            .instantiate()
            .expect("lower cover preserves quantitative partition");
        fails(&world, &prompt).then(|| (world, child.to_tape().expect("valid lower cover tape")))
    })
}

/// Search only fail-preserving nuisance removals, then the one authored family intervention.
/// Passing on a nuisance removal establishes a different cause and supplies no target edge.
pub struct QuantitativeFamilyBoundary {
    family: QuantitativeTwinFamily,
}

impl QuantitativeFamilyBoundary {
    pub fn new(family: QuantitativeTwinFamily) -> Self { Self { family } }

    pub fn mine<E, Err>(
        &self, seed: QuantitativeSeed,
        mut grade: impl FnMut(&QuantitativeSeed) -> Result<portia_core::domain::epistemic::BoundaryGrade<E>, Err>,
        distinct: impl FnMut(&E, &E) -> bool,
    ) -> Result<Option<portia_core::domain::epistemic::BoundaryTwinFor<Self, E>>, Err> {
        use portia_core::domain::epistemic::{BoundaryGrade, BoundaryShrinkSource};
        if !seed.intervention(self.family) { return Ok(None); }
        self.mine_boundary(seed, |candidate| {
            Ok(match grade(candidate)? {
                BoundaryGrade::Pass(_) if candidate.intervention(self.family) => BoundaryGrade::Inapplicable,
                other => other,
            })
        }, distinct)
    }
}

impl portia_core::domain::epistemic::BoundaryShrinkSource for QuantitativeFamilyBoundary {
    type Seed = QuantitativeSeed;
    type Axis = QuantitativeTwinFamily;

    fn lower_covers(&self, seed: &QuantitativeSeed) -> Vec<(Self::Axis, Self::Seed)> {
        use QuantitativeTwinFamily::{MagnitudeFlinch, RelevantDistractor};
        if !seed.intervention(self.family) { return Vec::new(); }
        let nuisance_present = [MagnitudeFlinch, RelevantDistractor].into_iter()
            .any(|a| a != self.family && seed.intervention(a));
        seed.lower_covers().into_iter().filter(|(axis, _)| {
            if nuisance_present {
                *axis != self.family && matches!(axis, MagnitudeFlinch | RelevantDistractor)
            } else { *axis == self.family }
        }).collect()
    }
}
