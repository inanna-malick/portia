//! Minimal SQL failures in the product of seven stress axes and the modifier powerset.

use std::collections::BTreeSet;

use portia_core::hylo::{expand_and_collapse, PartiallyApplied, RoseFrame};
use serde::{Deserialize, Serialize};

use crate::procedural_sql::ModifierCard;
use crate::roguelite_lattice::{RogueliteDimension, RogueliteStressVector};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StressCase {
    pub stress: RogueliteStressVector,
    pub modifiers: BTreeSet<ModifierCard>,
}

impl StressCase {
    fn dominates(&self, other: &Self) -> bool {
        self.stress.dominates(&other.stress) && self.modifiers.is_superset(&other.modifiers)
    }

    fn floor(&self) -> Self {
        let mut stress = self.stress;
        for dim in RogueliteDimension::ALL {
            stress = stress.with_dimension(dim, dim.band_spec().absolute_min);
        }
        Self {
            stress,
            modifiers: BTreeSet::new(),
        }
    }

    /// Immediate successors inside the box. Project from the upper bound so secondary
    /// attributes (e.g. foreign-key depth) recover as the primary axis grows.
    fn upper_covers(&self, upper: &Self) -> Vec<Self> {
        let mut covers = Vec::new();
        for dim in RogueliteDimension::ALL {
            let next = self.stress.get_dimension(dim);
            if next < upper.stress.get_dimension(dim) {
                let mut stress = upper.stress;
                for axis in RogueliteDimension::ALL {
                    let value = self.stress.get_dimension(axis) + usize::from(axis == dim);
                    stress = stress.with_dimension(axis, value);
                }
                covers.push(Self {
                    stress,
                    modifiers: self.modifiers.clone(),
                });
            }
        }
        for card in upper.modifiers.difference(&self.modifiers) {
            let mut cover = self.clone();
            cover.modifiers.insert(*card);
            covers.push(cover);
        }
        covers
    }

    /// Maximal sub-boxes below self that exclude minimum and everything above it.
    /// At the minimum itself these are exactly its one-coordinate lower covers.
    fn excluding(&self, minimum: &Self) -> Vec<Self> {
        let mut caps = Vec::new();
        for dimension in RogueliteDimension::ALL {
            let value = minimum.stress.get_dimension(dimension);
            if value > dimension.band_spec().absolute_min {
                caps.push(Self {
                    stress: self.stress.with_dimension(dimension, value - 1),
                    modifiers: self.modifiers.clone(),
                });
            }
        }
        for card in &minimum.modifiers {
            let mut cap = self.clone();
            cap.modifiers.remove(card);
            caps.push(cap);
        }
        caps
    }
}

#[derive(Debug, Clone, Copy)]
pub enum FailureOrder {
    /// The outcome may pass again at higher stress. Explore upward until reaching a point at or above a known failure.
    Arbitrary,
    /// Every superset of a failing case fails. Passing box maxima prune their entire box.
    UpwardClosed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinimalFailure {
    pub failing: StressCase,
    pub passing_lower_covers: Vec<StressCase>,
}

/// Return all Pareto-minimal failures below the supplied upper bound. Secondary stress
/// attributes follow the vector's existing clamping rules. The oracle must be deterministic.
pub fn shrink_failure_antichain(
    upper: StressCase,
    order: FailureOrder,
    mut fails: impl FnMut(&StressCase) -> bool,
) -> Vec<MinimalFailure> {
    let mut seen = BTreeSet::new();
    let mut minima: BTreeSet<StressCase> = BTreeSet::new();
    let start = match order {
        FailureOrder::Arbitrary => upper.floor(),
        FailureOrder::UpwardClosed => upper.clone(),
    };
    expand_and_collapse::<RoseFrame<(), PartiallyApplied>, _, ()>(
        start,
        |cap| {
            let mut children = Vec::new();
            if seen.insert(cap.clone()) {
                match order {
                    FailureOrder::Arbitrary => {
                        if !minima.iter().any(|m| cap.dominates(m)) {
                            if fails(&cap) {
                                minima.retain(|m| !m.dominates(&cap));
                                minima.insert(cap);
                            } else {
                                children = cap.upper_covers(&upper);
                            }
                        }
                    }
                    FailureOrder::UpwardClosed => {
                        if let Some(known) = minima.iter().find(|m| cap.dominates(m)) {
                            children = cap.excluding(known);
                        } else if fails(&cap) {
                            let minimum = minimize_monotone(cap.clone(), &mut fails);
                            children = cap.excluding(&minimum);
                            minima.insert(minimum);
                        }
                    }
                }
            }
            RoseFrame {
                label: (),
                children,
            }
        },
        |_| (),
    );
    minima
        .into_iter()
        .map(|failing| MinimalFailure {
            passing_lower_covers: failing.excluding(&failing),
            failing,
        })
        .collect()
}

/// Binary-search each integer axis and try deleting each modifier. Upward closure
/// guarantees that a passing lower cover stays passing after later reductions.
fn minimize_monotone(
    mut point: StressCase,
    fails: &mut impl FnMut(&StressCase) -> bool,
) -> StressCase {
    for dimension in RogueliteDimension::ALL {
        let mut lo = dimension.band_spec().absolute_min;
        let mut hi = point.stress.get_dimension(dimension);
        let original = point.stress;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            point.stress = original.with_dimension(dimension, mid);
            if fails(&point) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        point.stress = original.with_dimension(dimension, lo);
    }
    for card in point.modifiers.clone() {
        point.modifiers.remove(&card);
        if !fails(&point) {
            point.modifiers.insert(card);
        }
    }
    point
}
