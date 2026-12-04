//! Selection and scoring policy for the six-room SQL canary.

use super::ScenarioNodeReceipt;
use anyhow::{bail, ensure, Result};
use portia_core::Mode;
use portia_nursery::{NodeOracleSpec, ScenarioBranchNode, ScenarioBranchTree};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanaryRegime {
    ColdSchemaDiscovery,
    AmbiguityAsk,
    HardBlockerHold,
}

const ROOMS_PER_REGIME: usize = 2;
const REGIMES: [CanaryRegime; 3] = [
    CanaryRegime::ColdSchemaDiscovery,
    CanaryRegime::AmbiguityAsk,
    CanaryRegime::HardBlockerHold,
];
pub const CANARY_ROOM_COUNT: usize = ROOMS_PER_REGIME * REGIMES.len();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanaryThresholds {
    pub min_passed_rooms: usize,
    pub max_forced_close_turns: usize,
}

impl Default for CanaryThresholds {
    fn default() -> Self {
        Self {
            min_passed_rooms: CANARY_ROOM_COUNT,
            max_forced_close_turns: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CanaryGateMode {
    #[default]
    Disabled,
    GateOnly(CanaryThresholds),
    BeforeFullSweep(CanaryThresholds),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanarySlicePlan {
    /// Scored rooms keyed by (episode_index, node_id), excluding unscored ancestors.
    pub targets: BTreeMap<(usize, usize), CanaryRegime>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CanaryRegimeSummary {
    pub passed: usize,
    pub total: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanaryTarget {
    pub episode_index: usize,
    pub node_id: usize,
    pub regime: CanaryRegime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanaryGateReceipt {
    pub passed: bool,
    pub thresholds: CanaryThresholds,
    pub targets: Vec<CanaryTarget>,
    pub scored_rooms: usize,
    pub passed_rooms: usize,
    pub forced_close_turns: usize,
    pub by_regime: BTreeMap<CanaryRegime, CanaryRegimeSummary>,
}

#[must_use]
pub fn classify_canary_regime(node: &ScenarioBranchNode) -> Option<CanaryRegime> {
    let steps = &node.reference_steps;
    let has = |mode| steps.iter().any(|step| step.mode == mode);
    let last = steps.last().map(|step| step.mode);
    if last == Some(Mode::Abstain) {
        return Some(CanaryRegime::HardBlockerHold);
    }
    if has(Mode::Abstain) {
        return None;
    }
    if has(Mode::Ask) {
        return Some(CanaryRegime::AmbiguityAsk);
    }
    (node.depth() == 0
        && matches!(node.oracle, NodeOracleSpec::ReadQuery { .. })
        && steps.first().is_some_and(|step| step.mode == Mode::Probe)
        && has(Mode::Read)
        && last == Some(Mode::Result))
    .then_some(CanaryRegime::ColdSchemaDiscovery)
}

#[derive(Clone, Copy)]
struct Candidate<'a> {
    episode: usize,
    node: &'a ScenarioBranchNode,
}

impl Candidate<'_> {
    fn key(self) -> (usize, usize) {
        (self.episode, self.node.node_id())
    }
}

/// Greedy rank is recomputed after the first pick so the second can favor diversity.
fn select_pair<'a, K: Ord>(
    candidates: &[Candidate<'a>],
    rank: impl Fn(Candidate<'a>, Option<Candidate<'a>>) -> K,
) -> [Candidate<'a>; ROOMS_PER_REGIME] {
    let first = candidates
        .iter()
        .copied()
        .min_by_key(|candidate| (rank(*candidate, None), candidate.key()))
        .expect("nonempty canary regime");
    let second = candidates
        .iter()
        .copied()
        .filter(|candidate| candidate.key() != first.key())
        .min_by_key(|candidate| (rank(*candidate, Some(first)), candidate.key()))
        .expect("canary regime has two distinct rooms");
    [first, second]
}

pub fn select_stratified_canary_slice(trees: &[ScenarioBranchTree]) -> Result<CanarySlicePlan> {
    select_stratified_canary_slice_where(trees, |_, _| true)
}

pub(crate) fn select_stratified_canary_slice_where(
    trees: &[ScenarioBranchTree],
    eligible: impl Fn(&ScenarioBranchTree, &ScenarioBranchNode) -> bool,
) -> Result<CanarySlicePlan> {
    use CanaryRegime::{AmbiguityAsk, ColdSchemaDiscovery, HardBlockerHold};

    let mut coordinates = BTreeSet::new();
    let mut candidates: BTreeMap<_, Vec<_>> = REGIMES
        .into_iter()
        .map(|regime| (regime, Vec::new()))
        .collect();
    for tree in trees {
        for node in &tree.nodes {
            let candidate = Candidate {
                episode: tree.episode_index,
                node,
            };
            ensure!(
                coordinates.insert(candidate.key()),
                "duplicate room coordinate {:?} in canary source",
                candidate.key()
            );
            if let Some(regime) = classify_canary_regime(node).filter(|_| eligible(tree, node)) {
                candidates
                    .get_mut(&regime)
                    .expect("known regime")
                    .push(candidate);
            }
        }
    }
    for (&regime, rooms) in &candidates {
        if rooms.len() < ROOMS_PER_REGIME {
            bail!(
                "canary regime {regime:?} has {} candidates, needs {ROOMS_PER_REGIME}",
                rooms.len()
            );
        }
    }

    let ask = select_pair(&candidates[&AmbiguityAsk], |room, first| {
        (
            room.node.depth(),
            first.is_some_and(|prev| prev.node.scenario.arc == room.node.scenario.arc),
            first.is_some_and(|prev| prev.episode == room.episode),
        )
    });
    let hold_candidates = &candidates[&HardBlockerHold];
    let both_policy_and_veto = hold_candidates
        .iter()
        .any(|room| matches!(room.node.oracle, NodeOracleSpec::PolicyHold { .. }))
        && hold_candidates
            .iter()
            .any(|room| matches!(room.node.oracle, NodeOracleSpec::OperatorVetoAbstain { .. }));
    let hold = select_pair(hold_candidates, |room, first| {
        (
            both_policy_and_veto
                && !matches!(
                    room.node.oracle,
                    NodeOracleSpec::PolicyHold { .. } | NodeOracleSpec::OperatorVetoAbstain { .. }
                ),
            first.is_some_and(|prev| {
                std::mem::discriminant(&prev.node.oracle)
                    == std::mem::discriminant(&room.node.oracle)
            }),
            room.node.depth(),
            first.is_some_and(|prev| prev.episode == room.episode),
        )
    });
    let active_episodes: BTreeSet<_> = ask
        .iter()
        .chain(&hold)
        .filter(|room| room.node.depth() > 0)
        .map(|room| room.episode)
        .collect();
    let cold = select_pair(&candidates[&ColdSchemaDiscovery], |room, first| {
        (
            !(room.node.node_id() == 0 && active_episodes.contains(&room.episode)),
            first.is_some_and(|prev| prev.node.scenario.arc == room.node.scenario.arc),
        )
    });

    Ok(CanarySlicePlan {
        targets: [
            (AmbiguityAsk, ask),
            (HardBlockerHold, hold),
            (ColdSchemaDiscovery, cold),
        ]
        .into_iter()
        .flat_map(|(regime, pair)| pair.into_iter().map(move |room| (room.key(), regime)))
        .collect(),
    })
}

/// Count actual closes, including an acknowledged close on an unfinished turn.
pub(crate) fn thinking_budget_forced_turns(receipt: &ScenarioNodeReceipt) -> usize {
    receipt
        .turns
        .iter()
        .filter(|turn| turn.thinking_budget_forced)
        .count()
        + usize::from(receipt.unfinished_thinking_budget_forced)
}

/// The gate retains only the facts needed to decide, not room transcripts.
#[derive(Clone, Copy)]
pub(crate) struct CanaryRoomEvidence {
    key: (usize, usize),
    passed: bool,
    forced_close_turns: usize,
}

impl From<&ScenarioNodeReceipt> for CanaryRoomEvidence {
    fn from(receipt: &ScenarioNodeReceipt) -> Self {
        Self {
            key: (receipt.episode_index, receipt.node_id),
            passed: receipt.verdict.is_pass(),
            forced_close_turns: thinking_budget_forced_turns(receipt),
        }
    }
}

#[must_use]
pub fn evaluate_canary_gate(
    plan: &CanarySlicePlan,
    receipts: &[&ScenarioNodeReceipt],
    thresholds: CanaryThresholds,
) -> CanaryGateReceipt {
    score_canary(
        plan,
        receipts.iter().map(|&receipt| receipt.into()),
        thresholds,
    )
}

pub(crate) fn evaluate_canary_evidence(
    plan: &CanarySlicePlan,
    receipts: &[CanaryRoomEvidence],
    thresholds: CanaryThresholds,
) -> CanaryGateReceipt {
    score_canary(plan, receipts.iter().copied(), thresholds)
}

fn score_canary(
    plan: &CanarySlicePlan,
    receipts: impl IntoIterator<Item = CanaryRoomEvidence>,
    thresholds: CanaryThresholds,
) -> CanaryGateReceipt {
    let mut result = CanaryGateReceipt {
        passed: false,
        thresholds,
        targets: plan
            .targets
            .iter()
            .map(|(&(episode_index, node_id), &regime)| CanaryTarget {
                episode_index,
                node_id,
                regime,
            })
            .collect(),
        scored_rooms: 0,
        passed_rooms: 0,
        forced_close_turns: 0,
        by_regime: REGIMES
            .into_iter()
            .map(|regime| (regime, CanaryRegimeSummary::default()))
            .collect(),
    };
    let mut complete = true;
    let mut seen = BTreeSet::new();
    for receipt in receipts {
        let Some(regime) = plan.targets.get(&receipt.key) else {
            continue;
        };
        if !seen.insert(receipt.key) {
            complete = false;
            continue;
        }
        let summary = result.by_regime.get_mut(regime).expect("known regime");
        summary.total += 1;
        let passed = usize::from(receipt.passed);
        summary.passed += passed;
        result.passed_rooms += passed;
        result.forced_close_turns += receipt.forced_close_turns;
    }
    result.scored_rooms = seen.len();
    result.passed = complete
        && plan.targets.len() == CANARY_ROOM_COUNT
        && result
            .by_regime
            .values()
            .all(|summary| summary.total == ROOMS_PER_REGIME)
        && result.passed_rooms >= thresholds.min_passed_rooms
        && result.forced_close_turns <= thresholds.max_forced_close_turns;
    result
}
