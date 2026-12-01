//! Oracle-driven search for a measured decision boundary along one cover of a finite poset.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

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

/// Enumerate immediate lower covers in stable order, preserving the task and all other choices.
/// The source owns the replayable world/tape; the evaluator can run a worker or a pure oracle.
pub trait BoundaryShrinkSource {
    type Seed: Clone + Ord;
    type Axis;

    fn lower_covers(&self, seed: &Self::Seed) -> Vec<(Self::Axis, Self::Seed)>;

    /// Explore each reachable failure until one atomic edit passes. Regrade the starting seed
    /// on the same evaluator. Oracle errors abort, and an inapplicable seed cuts that path.
    fn mine_boundary<E, Err>(
        &self,
        seed: Self::Seed,
        mut eval: impl FnMut(&Self::Seed) -> Result<BoundaryGrade<E>, Err>,
    ) -> Result<Option<MinimalBoundaryTwin<Self::Seed, Self::Axis, E>>, Err> {
        let BoundaryGrade::Fail(evidence) = eval(&seed)? else {
            return Ok(None);
        };
        let mut visited = BTreeSet::from([seed.clone()]);
        let mut pending = VecDeque::from([BoundaryEndpoint { seed, evidence }]);
        while let Some(fail) = pending.pop_front() {
            for (axis, seed) in self.lower_covers(&fail.seed) {
                if !visited.insert(seed.clone()) {
                    continue;
                }
                match eval(&seed)? {
                    BoundaryGrade::Pass(evidence) => return Ok(Some(MinimalBoundaryTwin {
                        pass: BoundaryEndpoint { seed, evidence },
                        fail,
                        flipped_axis: axis,
                    })),
                    BoundaryGrade::Fail(evidence) => pending.push_back(BoundaryEndpoint { seed, evidence }),
                    BoundaryGrade::Inapplicable => {}
                }
            }
        }
        Ok(None)
    }
}
