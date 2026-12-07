//! Minimal SQL failures in the product of stress coordinates and the modifier powerset.

use std::collections::{BTreeSet, VecDeque};
use std::num::NonZeroU16;
use std::ops::ControlFlow;

use portia_core::domain::epistemic::BoundaryShrinkSource;
use serde::{Deserialize, Serialize};

use crate::procedural_sql::{
    CausalWorldState, DbProjectionOp, EntityNameStyle, ModifierCard, OperationalAnswerModifier,
    OperationalDisturbances, ProceduralSqlWorld,
};
use crate::roguelite_lattice::{RogueliteDimension, RogueliteStressVector};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StressCase {
    pub stress: RogueliteStressVector,
    pub modifiers: BTreeSet<ModifierCard>,
}

/// The single independent coordinate changed by a cover of the stress product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StressAxis {
    Dimension(RogueliteDimension),
    NeedleDepth,
    CollisionLocus,
    DeprecatedDecoyColumns,
    FkChainDepth,
    Modifier(ModifierCard),
}

impl StressCase {
    fn dominates(&self, other: &Self) -> bool {
        self.stress.dominates(&other.stress) && self.modifiers.is_superset(&other.modifiers)
    }

    fn floor(&self) -> Self {
        Self {
            stress: RogueliteStressVector::absolute_minimum(),
            modifiers: BTreeSet::new(),
        }
    }

    /// Immediate single-step successors inside `[self, upper]` in the clamped stress poset.
    fn upper_covers(&self, upper: &Self) -> Vec<Self> {
        let mut covers = Vec::new();
        for dim in RogueliteDimension::ALL {
            let cur = self.stress.get_dimension(dim);
            if cur < upper.stress.get_dimension(dim) {
                covers.push(Self {
                    stress: self.stress.with_dimension(dim, cur + 1),
                    modifiers: self.modifiers.clone(),
                });
            }
        }
        if self.stress.needle_depth_rank() < upper.stress.needle_depth_rank() {
            covers.push(Self {
                stress: self
                    .stress
                    .with_needle_depth_rank(self.stress.needle_depth_rank() + 1),
                modifiers: self.modifiers.clone(),
            });
        }
        if self.stress.collision_locus_rank() < upper.stress.collision_locus_rank() {
            covers.push(Self {
                stress: self
                    .stress
                    .with_collision_locus_rank(self.stress.collision_locus_rank() + 1),
                modifiers: self.modifiers.clone(),
            });
        }
        if self.stress.deprecated_decoy_columns < upper.stress.deprecated_decoy_columns
            && self.stress.deprecated_decoy_columns < self.stress.max_deprecated_decoy_columns()
        {
            covers.push(Self {
                stress: self
                    .stress
                    .with_deprecated_decoy_columns(self.stress.deprecated_decoy_columns + 1),
                modifiers: self.modifiers.clone(),
            });
        }
        if self.stress.fk_chain_depth < upper.stress.fk_chain_depth
            && self.stress.fk_chain_depth < self.stress.max_fk_chain_depth()
        {
            covers.push(Self {
                stress: self
                    .stress
                    .with_fk_chain_depth(self.stress.fk_chain_depth + 1),
                modifiers: self.modifiers.clone(),
            });
        }
        for card in upper.modifiers.difference(&self.modifiers) {
            let mut cover = self.clone();
            cover.modifiers.insert(*card);
            covers.push(cover);
        }
        covers
    }

    /// Maximal sub-boxes below `self` that exclude `minimum` and everything above it.
    /// At `minimum` itself these are its maximal passing lower covers in the clamped poset.
    fn excluding(&self, minimum: &Self) -> Vec<(StressAxis, Self)> {
        let mut raw_caps = Vec::new();
        for dimension in RogueliteDimension::ALL {
            let value = minimum.stress.get_dimension(dimension);
            if value > dimension.band_spec().absolute_min {
                raw_caps.push((StressAxis::Dimension(dimension), Self {
                    stress: self.stress.with_dimension(dimension, value - 1),
                    modifiers: self.modifiers.clone(),
                }));
            }
        }
        let needle_rank = minimum.stress.needle_depth_rank();
        if needle_rank > 0 {
            raw_caps.push((StressAxis::NeedleDepth, Self {
                stress: self.stress.with_needle_depth_rank(needle_rank - 1),
                modifiers: self.modifiers.clone(),
            }));
        }
        let locus_rank = minimum.stress.collision_locus_rank();
        if locus_rank > 0 {
            raw_caps.push((StressAxis::CollisionLocus, Self {
                stress: self.stress.with_collision_locus_rank(locus_rank - 1),
                modifiers: self.modifiers.clone(),
            }));
        }
        if minimum.stress.deprecated_decoy_columns > 0 {
            raw_caps.push((StressAxis::DeprecatedDecoyColumns, Self {
                stress: self
                    .stress
                    .with_deprecated_decoy_columns(minimum.stress.deprecated_decoy_columns - 1),
                modifiers: self.modifiers.clone(),
            }));
        }
        if minimum.stress.fk_chain_depth > 1 {
            raw_caps.push((StressAxis::FkChainDepth, Self {
                stress: self
                    .stress
                    .with_fk_chain_depth(minimum.stress.fk_chain_depth - 1),
                modifiers: self.modifiers.clone(),
            }));
        }
        for card in &minimum.modifiers {
            let mut cap = self.clone();
            cap.modifiers.remove(card);
            raw_caps.push((StressAxis::Modifier(*card), cap));
        }
        let mut maximal = Vec::with_capacity(raw_caps.len());
        for (i, (axis, cap)) in raw_caps.iter().enumerate() {
            let dominated_by_other = raw_caps
                .iter()
                .enumerate()
                .any(|(j, (_, other))| i != j && other.dominates(cap) && (other != cap || j < i));
            if !dominated_by_other {
                maximal.push((*axis, cap.clone()));
            }
        }
        maximal
    }
}

impl BoundaryShrinkSource for StressCase {
    type Seed = Self;
    type Axis = StressAxis;

    fn lower_covers(&self, seed: &Self) -> Vec<(StressAxis, Self)> {
        if !self.dominates(seed) {
            return Vec::new();
        }
        seed.excluding(seed)
    }
}

/// Independently removable coordinates of a seeded operational SQLite projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationalShrinkAxis {
    RowBudget,
    NullableFacet,
    LinkedHistory,
    AnswerModifier(OperationalAnswerModifier),
    EntityNames,
}

impl BoundaryShrinkSource for DbProjectionOp {
    type Seed = CausalWorldState;
    type Axis = OperationalShrinkAxis;

    fn lower_covers(&self, seed: &CausalWorldState) -> Vec<(Self::Axis, CausalWorldState)> {
        if *self != seed.projection {
            return Vec::new();
        }
        let mut covers = Vec::new();
        if let Some(rows) = NonZeroU16::new(seed.operational_rows.get() - 1) {
            covers.push((OperationalShrinkAxis::RowBudget, CausalWorldState {
                operational_rows: rows,
                ..*seed
            }));
        }
        let mut remove = |axis, disturbances| {
            covers.push((axis, CausalWorldState { disturbances, ..*seed }));
        };
        let current = seed.disturbances;
        if current.nullable_facet {
            remove(OperationalShrinkAxis::NullableFacet, OperationalDisturbances { nullable_facet: false, ..current });
        }
        if current.linked_history {
            remove(OperationalShrinkAxis::LinkedHistory, OperationalDisturbances { linked_history: false, ..current });
        }
        for axis in OperationalAnswerModifier::ALL {
            if axis.enabled(current) {
                let mut next = current;
                axis.set(&mut next, false);
                remove(OperationalShrinkAxis::AnswerModifier(axis), next);
            }
        }
        if self.uses_entity_names() && seed.entity_names.is_realistic() {
            covers.push((
                OperationalShrinkAxis::EntityNames,
                CausalWorldState {
                    entity_names: EntityNameStyle::AnodyneFixture,
                    ..*seed
                },
            ));
        }
        covers
    }
}

impl BoundaryShrinkSource for ProceduralSqlWorld {
    type Seed = CausalWorldState;
    type Axis = OperationalShrinkAxis;

    fn lower_covers(&self, seed: &CausalWorldState) -> Vec<(Self::Axis, CausalWorldState)> {
        let allow_entity_shrink = self.uses_business_names();
        self.causal_state()
            .projection
            .lower_covers(seed)
            .into_iter()
            .filter(|(axis, _)| allow_entity_shrink || *axis != OperationalShrinkAxis::EntityNames)
            .collect()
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

/// Traverse lower product coordinates before their upper covers. An observed
/// failure need not be monotone. A visitor can stop once its witness is minimal.
fn visit_coordinates<S: Clone + Ord, B>(
    initial: S,
    mut visit: impl FnMut(&S, &mut VecDeque<S>) -> ControlFlow<B>,
) -> Option<B> {
    let mut seen = BTreeSet::new();
    let mut queue = VecDeque::from([initial]);
    while let Some(point) = queue.pop_front() {
        if seen.insert(point.clone()) {
            if let ControlFlow::Break(result) = visit(&point, &mut queue) {
                return Some(result);
            }
        }
    }
    None
}

/// Search the shared row budget, disturbance powerset, and entity-name realism, retaining each arm's
/// intervention. Breadth-first traversal reaches a candidate only after visiting
/// all points strictly below it. Reproduction need not be monotone.
pub fn smallest_reproducing_causal_pair<W, E>(
    arms: [CausalWorldState; 2],
    replay: impl FnMut([CausalWorldState; 2]) -> Result<Option<W>, E>,
) -> Result<Option<([CausalWorldState; 2], W)>, E> {
    smallest_reproducing_causal_pair_with_entity_shrink(arms, true, false, replay)
}

pub fn smallest_reproducing_world_causal_pair<W, E>(
    worlds: [&ProceduralSqlWorld; 2],
    replay: impl FnMut([CausalWorldState; 2]) -> Result<Option<W>, E>,
) -> Result<Option<([CausalWorldState; 2], W)>, E> {
    let arms = [*worlds[0].causal_state(), *worlds[1].causal_state()];
    let allow_entity_shrink = worlds[0].uses_business_names() && worlds[1].uses_business_names();
    smallest_reproducing_causal_pair_with_entity_shrink(arms, allow_entity_shrink, true, replay)
}

fn smallest_reproducing_causal_pair_with_entity_shrink<W, E>(
    arms: [CausalWorldState; 2],
    allow_entity_shrink: bool,
    strict_entity_error: bool,
    mut replay: impl FnMut([CausalWorldState; 2]) -> Result<Option<W>, E>,
) -> Result<Option<([CausalWorldState; 2], W)>, E> {
    let upper = (
        arms[0].operational_rows,
        arms[0].disturbances,
        arms[0].entity_names,
    );
    if arms[0].calibration_baseline() != arms[1].calibration_baseline()
        || !arms[0].projection.differs_on_one_axis(arms[1].projection)
    {
        return Ok(None);
    }
    let Some(original) = replay(arms)? else {
        return Ok(None);
    };
    let floor_names =
        if allow_entity_shrink && arms[0].projection.uses_entity_names() && upper.2.is_realistic() {
            EntityNameStyle::AnodyneFixture
        } else {
            upper.2
        };
    let floor = (NonZeroU16::MIN, OperationalDisturbances::default(), floor_names);
    let mut entity_rebindable = true;
    let smaller = visit_coordinates(floor, |&(rows, disturbances, entity_names), queue| {
        if (rows, disturbances, entity_names) == upper {
            return ControlFlow::Continue(());
        }
        if !entity_rebindable && entity_names != upper.2 {
            return ControlFlow::Continue(());
        }
        let candidate = arms.map(|arm| CausalWorldState {
            operational_rows: rows,
            disturbances,
            entity_names,
            ..arm
        });
        match replay(candidate) {
            Ok(Some(witness)) => return ControlFlow::Break(Ok((candidate, witness))),
            Err(error) if strict_entity_error || entity_names == upper.2 => {
                return ControlFlow::Break(Err(error));
            }
            Err(_) => {
                entity_rebindable = false;
                queue.push_back((rows, disturbances, upper.2));
                return ControlFlow::Continue(());
            }
            Ok(None) => {}
        }
        if rows < upper.0 {
            queue.extend(rows.checked_add(1).map(|next| (next, disturbances, entity_names)));
        }
        if !disturbances.nullable_facet && upper.1.nullable_facet {
            queue.push_back((
                rows,
                OperationalDisturbances {
                    nullable_facet: true,
                    ..disturbances
                },
                entity_names,
            ));
        }
        if !disturbances.linked_history && upper.1.linked_history {
            queue.push_back((
                rows,
                OperationalDisturbances {
                    linked_history: true,
                    ..disturbances
                },
                entity_names,
            ));
        }
        for modifier in OperationalAnswerModifier::ALL {
            if modifier.enabled(upper.1) && !modifier.enabled(disturbances) {
                let mut next = disturbances;
                modifier.set(&mut next, true);
                queue.push_back((rows, next, entity_names));
            }
        }
        if entity_names < upper.2 {
            queue.push_back((rows, disturbances, EntityNameStyle::RealisticCorporate));
        }
        ControlFlow::Continue(())
    });
    smaller.unwrap_or(Ok((arms, original))).map(Some)
}

/// Return all Pareto-minimal failures below the supplied upper bound across primary dimensions,
/// clamped sub-axes (`deprecated_decoy_columns`, `fk_chain_depth`), and `ModifierCard` subsets.
pub fn shrink_failure_antichain(
    upper: StressCase,
    order: FailureOrder,
    mut fails: impl FnMut(&StressCase) -> bool,
) -> Vec<MinimalFailure> {
    let mut minima: BTreeSet<StressCase> = BTreeSet::new();
    let initial = match order {
        FailureOrder::Arbitrary => upper.floor(),
        FailureOrder::UpwardClosed => upper.clone(),
    };
    visit_coordinates(initial, |cap, queue| {
        match order {
            FailureOrder::Arbitrary => {
                if !minima.iter().any(|m| cap.dominates(m)) {
                    if fails(cap) {
                        minima.retain(|m| !m.dominates(cap));
                        minima.insert(cap.clone());
                    } else {
                        queue.extend(cap.upper_covers(&upper));
                    }
                }
            }
            FailureOrder::UpwardClosed => {
                if let Some(known) = minima.iter().find(|m| cap.dominates(m)) {
                    queue.extend(cap.excluding(known).into_iter().map(|(_, cap)| cap));
                } else if fails(cap) {
                    let minimum = minimize_monotone(cap.clone(), &mut fails);
                    queue.extend(cap.excluding(&minimum).into_iter().map(|(_, cap)| cap));
                    minima.insert(minimum);
                }
            }
        }
        ControlFlow::<()>::Continue(())
    });

    minima
        .into_iter()
        .map(|failing| MinimalFailure {
            passing_lower_covers: upper.lower_covers(&failing).into_iter().map(|(_, seed)| seed).collect(),
            failing,
        })
        .collect()
}

fn binary_search_min(
    mut lo: usize,
    mut hi: usize,
    mut apply: impl FnMut(usize) -> StressCase,
    fails: &mut impl FnMut(&StressCase) -> bool,
) -> StressCase {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = apply(mid);
        if fails(&candidate) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    apply(lo)
}

/// Binary-search each primary dimension, each clamped sub-axis, and try deleting each modifier.
fn minimize_monotone(
    mut point: StressCase,
    fails: &mut impl FnMut(&StressCase) -> bool,
) -> StressCase {
    for dimension in RogueliteDimension::ALL {
        let original = point.stress;
        let modifiers = point.modifiers.clone();
        point = binary_search_min(
            dimension.band_spec().absolute_min,
            original.get_dimension(dimension),
            |v| StressCase {
                stress: original.with_dimension(dimension, v),
                modifiers: modifiers.clone(),
            },
            fails,
        );
    }
    {
        let original = point.stress;
        let modifiers = point.modifiers.clone();
        point = binary_search_min(
            0,
            original.needle_depth_rank(),
            |v| StressCase {
                stress: original.with_needle_depth_rank(v),
                modifiers: modifiers.clone(),
            },
            fails,
        );
    }
    {
        let original = point.stress;
        let modifiers = point.modifiers.clone();
        point = binary_search_min(
            0,
            original.collision_locus_rank(),
            |v| StressCase {
                stress: original.with_collision_locus_rank(v),
                modifiers: modifiers.clone(),
            },
            fails,
        );
    }
    {
        let original = point.stress;
        let modifiers = point.modifiers.clone();
        point = binary_search_min(
            0,
            original.deprecated_decoy_columns,
            |v| StressCase {
                stress: original.with_deprecated_decoy_columns(v),
                modifiers: modifiers.clone(),
            },
            fails,
        );
    }
    {
        let original = point.stress;
        let modifiers = point.modifiers.clone();
        point = binary_search_min(
            1,
            original.fk_chain_depth,
            |v| StressCase {
                stress: original.with_fk_chain_depth(v),
                modifiers: modifiers.clone(),
            },
            fails,
        );
    }
    for card in point.modifiers.clone() {
        point.modifiers.remove(&card);
        if !fails(&point) {
            point.modifiers.insert(card);
        }
    }
    point
}
