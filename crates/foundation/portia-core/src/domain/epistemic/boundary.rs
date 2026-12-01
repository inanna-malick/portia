//! Oracle-driven search for a measured decision boundary along one cover of a finite poset.

use serde::{Deserialize, Serialize};
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet, VecDeque};

/// Missing measurements and changes of task are ineligible for either sign of a contrast.
pub enum BoundaryGrade<E> {
    Pass(E),
    Fail(E),
    Inapplicable,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct BoundaryEndpoint<S, E> {
    pub seed: S,
    pub evidence: E,
}

/// A directed failing-to-passing cover with the observations made at those exact seeds.
/// Minimality refers to the edit distance of the pair (one cover), not a global minimum.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct MinimalBoundaryTwin<S, A, E> {
    pub pass: BoundaryEndpoint<S, E>,
    pub fail: BoundaryEndpoint<S, E>,
    pub flipped_axis: A,
}

/// A measured edge whose seed and edit axis belong to the supplied world.
pub type BoundaryTwinFor<S, E> =
    MinimalBoundaryTwin<<S as BoundaryShrinkSource>::Seed, <S as BoundaryShrinkSource>::Axis, E>;

/// Enumerate immediate lower covers in stable order, preserving the task and all other choices.
/// The source owns the replayable world/tape; the evaluator can run a worker or a pure oracle.
pub trait BoundaryShrinkSource {
    type Seed: Clone + Ord;
    type Axis;

    fn lower_covers(&self, seed: &Self::Seed) -> Vec<(Self::Axis, Self::Seed)>;

    /// Explore each reachable failure until one atomic edit passes. Regrade the starting seed
    /// on the same evaluator. Oracle errors abort, and an inapplicable seed cuts that path.
    /// A passing seed may witness one incoming edge even when another has identical evidence.
    fn mine_boundary<E, Err>(
        &self,
        seed: Self::Seed,
        mut eval: impl FnMut(&Self::Seed) -> Result<BoundaryGrade<E>, Err>,
        mut witnesses_edge: impl FnMut(&E, &E) -> bool,
    ) -> Result<Option<BoundaryTwinFor<Self, E>>, Err> {
        let BoundaryGrade::Fail(evidence) = eval(&seed)? else {
            return Ok(None);
        };
        let mut visited = BTreeSet::from([seed.clone()]);
        let mut passes = BTreeMap::new();
        let mut pending = VecDeque::from([BoundaryEndpoint { seed, evidence }]);
        while let Some(fail) = pending.pop_front() {
            for (axis, seed) in self.lower_covers(&fail.seed) {
                if visited.insert(seed.clone()) {
                    match eval(&seed)? {
                        BoundaryGrade::Pass(evidence) => {
                            passes.insert(seed.clone(), evidence);
                        }
                        BoundaryGrade::Fail(evidence) => {
                            pending.push_back(BoundaryEndpoint { seed, evidence });
                            continue;
                        }
                        BoundaryGrade::Inapplicable => continue,
                    }
                }
                if let Entry::Occupied(pass) = passes.entry(seed) {
                    if witnesses_edge(&fail.evidence, pass.get()) {
                        let (seed, evidence) = pass.remove_entry();
                        return Ok(Some(MinimalBoundaryTwin {
                            pass: BoundaryEndpoint { seed, evidence },
                            fail,
                            flipped_axis: axis,
                        }));
                    }
                }
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Diamond;

    impl BoundaryShrinkSource for Diamond {
        type Seed = u8;
        type Axis = &'static str;
        fn lower_covers(&self, seed: &u8) -> Vec<(Self::Axis, u8)> {
            match seed {
                8 => vec![("rows", 7), ("facet", 6)],
                7 => vec![("rows", 5), ("facet", 4)],
                6 => vec![("rows", 4), ("facet", 3)],
                5 => vec![("rows", 2)],
                _ => Vec::new(),
            }
        }
    }

    #[test]
    fn closest_observed_flip_wins_and_a_shared_seed_is_measured_once() {
        let mut seen = Vec::new();
        let found = Diamond
            .mine_boundary(
                8,
                |&seed| {
                    seen.push(seed);
                    Ok::<_, ()>(match seed {
                        2 | 3 => BoundaryGrade::Pass(seed * 10),
                        4 => BoundaryGrade::Inapplicable,
                        _ => BoundaryGrade::Fail(seed * 10),
                    })
                },
                |_, _| true,
            )
            .unwrap()
            .unwrap();
        assert_eq!(seen, [8, 7, 6, 5, 4, 3]);
        assert_eq!((found.fail.seed, found.fail.evidence), (6, 60));
        assert_eq!((found.pass.seed, found.pass.evidence), (3, 30));
        assert_eq!(found.flipped_axis, "facet");
    }

    #[test]
    fn a_shared_pass_can_witness_a_later_cover_without_remeasuring_the_world() {
        let mut visits = Vec::new();
        let boundary = Diamond
            .mine_boundary(
                8,
                |&seed| {
                    visits.push(seed);
                    Ok::<_, ()>(if seed == 4 {
                        BoundaryGrade::Pass(seed)
                    } else {
                        BoundaryGrade::Fail(seed)
                    })
                },
                |&fail, &pass| fail == 6 && pass == 4,
            )
            .unwrap()
            .unwrap();
        assert_eq!((boundary.fail.seed, boundary.pass.seed), (6, 4));
        assert_eq!(visits, [8, 7, 6, 5, 4]);
    }
}
