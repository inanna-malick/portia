//! Acyclic `PremiseDag` decoupling causal `logical_step: u16` from surface
//! `presentation_order_key: i32`, with certified outside-cone `distractors` and optional
//! `DualMethodWitness` sub-DAG verification.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use super::{
    AnalogicalRelationKind, ArithOp, OpenReasoningKind, PropPredicateTag, QualitativeAxis,
};
use crate::category::world::{
    AttributeTag, CardinalDir, DagNodeId, EntityId, NumberNotation, PropAtomId, QuantityUnit,
    RationalValue, SemanticFact, SemanticValue, TurnStep,
};
use crate::category::CategoryError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PremiseRole {
    Essential,
    Redundant,
    Distractor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "rule", rename_all = "snake_case")]
pub enum PremiseRule {
    PermInitialOrder {
        slot_entities: Vec<EntityId>,
    },
    PermSwapSlots {
        slot_a: u8,
        slot_b: u8,
    },
    PermSwapEntities {
        entity_a: EntityId,
        entity_b: EntityId,
    },
    PermRotateSpan {
        slot_lo: u8,
        slot_hi: u8,
        steps_right: u8,
    },
    PermFixSlot {
        slot: u8,
        entity: EntityId,
    },
    OrderStrictPrecedes {
        before: EntityId,
        after: EntityId,
    },
    OrderImmediateNeighbor {
        before: EntityId,
        after: EntityId,
    },
    OrderFixRank {
        zero_based_rank: u8,
        entity: EntityId,
    },
    IntervalUniverse {
        min_tick: i64,
        max_tick: i64,
        unit: QuantityUnit,
    },
    IntervalPermittedWindow {
        entity: EntityId,
        start_tick: i64,
        end_tick: i64,
    },
    IntervalBlockedWindow {
        entity: EntityId,
        start_tick: i64,
        end_tick: i64,
    },
    IntervalDuration {
        required_ticks: i64,
    },
    GroupOrigin2D {
        x: i64,
        y: i64,
        heading: CardinalDir,
    },
    GroupMove2D {
        turn: TurnStep,
        steps: i64,
    },
    GroupOriginMod {
        modulus: u32,
        residue: u32,
    },
    GroupShiftMod {
        delta: i64,
    },
    HornAtomBinding {
        atom: PropAtomId,
        entity: EntityId,
        predicate: PropPredicateTag,
    },
    HornUnitFact {
        atom: PropAtomId,
        truth: bool,
    },
    HornImplication {
        antecedents: Vec<(PropAtomId, bool)>,
        consequent: (PropAtomId, bool),
    },
    HornBiconditional {
        left: PropAtomId,
        right: PropAtomId,
        same_truth: bool,
    },
    RationalLeaf {
        entity: EntityId,
        attribute: AttributeTag,
        value: RationalValue,
        notation: NumberNotation,
        unit: QuantityUnit,
    },
    RationalBinaryOp {
        op: ArithOp,
        left: DagNodeId,
        right: DagNodeId,
        owner: Option<EntityId>,
        attribute: AttributeTag,
        notation: NumberNotation,
        unit: QuantityUnit,
    },
    RationalConstraintEq {
        left: DagNodeId,
        right: DagNodeId,
    },
    OpenProfile {
        entity: EntityId,
        strong_axis: QualitativeAxis,
        weak_axis: QualitativeAxis,
    },
    OpenContextPriority {
        prioritized_axis: QualitativeAxis,
    },
    OpenExceptionClause {
        baseline_entity: EntityId,
        override_entity: EntityId,
        trigger_axis: QualitativeAxis,
        triggered: bool,
    },
    OpenAnalogyPair {
        source_left: EntityId,
        source_right: EntityId,
        candidate_left: EntityId,
        candidate_right: EntityId,
        relation: AnalogicalRelationKind,
        holds: bool,
    },
    IrrelevantDistractor {
        fact: SemanticFact,
    },
}

/// Explicit dependency edge carrying both logical causal step and independent surface sort key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PremiseEdge {
    pub from: DagNodeId,
    pub to: DagNodeId,
    pub logical_step: u16,
    pub presentation_order_key: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PremiseNode {
    pub id: DagNodeId,
    pub depends_on: Vec<DagNodeId>,
    pub logical_step: u16,
    pub presentation_order_key: i32,
    pub role: PremiseRole,
    pub dimension_exp: i8,
    pub rule: PremiseRule,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualMethodWitness {
    pub primary_cone_nodes: Vec<DagNodeId>,
    pub secondary_cone_nodes: Vec<DagNodeId>,
    pub methods_agree: bool,
    pub primary_value: SemanticValue,
    pub secondary_value: SemanticValue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "query", rename_all = "snake_case")]
pub enum ReductionQuery {
    EntityAtSlot { slot: u8 },
    SlotOfEntity { entity: EntityId },
    FullOrderSequence,
    EntityAtRank { zero_based_rank: u8 },
    EarliestFeasibleWindow,
    FeasibleWindowCount,
    ReturnedToOrigin,
    FinalCoord2D,
    FinalResidue,
    AtomTruth { atom: PropAtomId },
    EvaluateNode { target: DagNodeId },
    SelectOpenEntity { kind: OpenReasoningKind },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PremiseDag {
    pub nodes: Vec<PremiseNode>,
    pub edges: Vec<PremiseEdge>,
    pub presentation_order: Vec<DagNodeId>,
    #[serde(default)]
    pub distractors: Vec<SemanticFact>,
    #[serde(default)]
    pub dual_method: Option<DualMethodWitness>,
    pub query: ReductionQuery,
}

impl PremiseDag {
    /// Return nodes sorted strictly by causal `logical_step` (breaking ties by `DagNodeId`) so
    /// algebraic evaluation is 100% invariant to `presentation_order_key`.
    #[must_use]
    pub fn nodes_in_logical_order(&self) -> Vec<&PremiseNode> {
        let mut refs: Vec<&PremiseNode> = self
            .nodes
            .iter()
            .filter(|n| n.role != PremiseRole::Distractor)
            .collect();
        refs.sort_by_key(|n| (n.logical_step, n.id));
        refs
    }

    /// Return nodes sorted by surface `presentation_order_key` (breaking ties by `DagNodeId`).
    #[must_use]
    pub fn nodes_in_presentation_order(&self) -> Vec<&PremiseNode> {
        let mut refs: Vec<&PremiseNode> = self.nodes.iter().collect();
        refs.sort_by_key(|n| (n.presentation_order_key, n.id));
        refs
    }

    /// Compute the exact ancestor cone of `self.query` over `depends_on` edges.
    #[must_use]
    pub fn query_ancestor_cone(&self) -> BTreeSet<DagNodeId> {
        let by_id: BTreeMap<DagNodeId, &PremiseNode> =
            self.nodes.iter().map(|n| (n.id, n)).collect();
        let mut cone = BTreeSet::new();
        let mut queue = VecDeque::new();
        match self.query {
            ReductionQuery::EvaluateNode { target } => {
                queue.push_back(target);
            }
            _ => {
                for node in &self.nodes {
                    if node.role != PremiseRole::Distractor
                        && !matches!(node.rule, PremiseRule::IrrelevantDistractor { .. })
                    {
                        queue.push_back(node.id);
                    }
                }
            }
        }
        while let Some(nid) = queue.pop_front() {
            if cone.insert(nid) {
                if let Some(node) = by_id.get(&nid) {
                    for &dep in &node.depends_on {
                        queue.push_back(dep);
                    }
                }
            }
        }
        cone
    }

    /// Verify DAG acyclicity, strict `logical_step` topological monotonicity along `depends_on`,
    /// and certified non-interference of `PremiseRole::Distractor` nodes with `query_ancestor_cone`.
    pub fn verify_structure(&self) -> Result<(), CategoryError> {
        let mut by_id = BTreeMap::new();
        for node in &self.nodes {
            if by_id.insert(node.id, node).is_some() {
                return Err(CategoryError::InvalidPremiseDag {
                    detail: format!("duplicate DagNodeId({})", node.id.0),
                });
            }
        }
        for node in &self.nodes {
            for &dep in &node.depends_on {
                let parent = by_id.get(&dep).ok_or_else(|| CategoryError::InvalidPremiseDag {
                    detail: format!(
                        "node {} depends on missing parent {}",
                        node.id.0, dep.0
                    ),
                })?;
                if parent.logical_step >= node.logical_step {
                    return Err(CategoryError::InvalidPremiseDag {
                        detail: format!(
                            "non-monotone logical_step on edge {} (step {}) -> {} (step {})",
                            dep.0, parent.logical_step, node.id.0, node.logical_step
                        ),
                    });
                }
            }
        }
        for edge in &self.edges {
            let parent = by_id.get(&edge.from).ok_or_else(|| CategoryError::InvalidPremiseDag {
                detail: format!("edge references missing source {}", edge.from.0),
            })?;
            let child = by_id.get(&edge.to).ok_or_else(|| CategoryError::InvalidPremiseDag {
                detail: format!("edge references missing target {}", edge.to.0),
            })?;
            if parent.logical_step >= child.logical_step {
                return Err(CategoryError::InvalidPremiseDag {
                    detail: format!(
                        "edge {} -> {} violates logical_step acyclicity",
                        edge.from.0, edge.to.0
                    ),
                });
            }
        }
        let cone = self.query_ancestor_cone();
        for node in &self.nodes {
            if node.role == PremiseRole::Distractor && cone.contains(&node.id) {
                return Err(CategoryError::InvalidPremiseDag {
                    detail: format!(
                        "Distractor node {} appears inside query ancestor cone",
                        node.id.0
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Build canonical `PremiseEdge`s and `presentation_order` list from `nodes`.
#[must_use]
pub fn materialize_edges_and_order(nodes: &[PremiseNode]) -> (Vec<PremiseEdge>, Vec<DagNodeId>) {
    let mut edges = Vec::new();
    for node in nodes {
        for &dep in &node.depends_on {
            edges.push(PremiseEdge {
                from: dep,
                to: node.id,
                logical_step: node.logical_step,
                presentation_order_key: node.presentation_order_key,
            });
        }
    }
    let mut sorted_ids: Vec<(i32, DagNodeId)> = nodes
        .iter()
        .map(|n| (n.presentation_order_key, n.id))
        .collect();
    sorted_ids.sort_unstable();
    let presentation_order = sorted_ids.into_iter().map(|(_, id)| id).collect();
    (edges, presentation_order)
}
