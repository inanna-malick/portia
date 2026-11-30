//! Link the observed router decision to its physical world, replay trajectory and oracle label.

use super::super::{isobar_bridge, CalibrationTrajectoryVariant};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{domain::ResultRowPresence, EpistemicRuleTag, Mode};
use portia_nursery::procedural_sql::{CausalWorldState, ScenarioBranchNode, ScenarioBranchTree};
use portia_runtime::{CalibrationThinkingTrace, CalibrationTurnCapture, EpisodeWireSpan};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::nursery_cmd) enum CaptureEntry {
    Cold,
    Warm,
}

#[derive(Clone)]
pub(in crate::nursery_cmd) struct CaptureTrajectory {
    world_id: u32,
    episode_index: usize,
    tree_id: String,
    trajectory_id: String,
    node_id: usize,
    entry: CaptureEntry,
    variant: CalibrationTrajectoryVariant,
    fork: Option<NominatedFork>,
    pub(super) operational: bool,
}

#[derive(Clone)]
struct NominatedFork {
    key: String,
    state: CausalWorldState,
    seed: u64,
    target_sql_step: usize,
    sql: String,
}

fn identity(value: &impl Serialize) -> anyhow::Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

/// Preserve legacy classic episode folds. Operational siblings can occupy different
/// episode slots, but must always split together on their originating physical seed.
pub(in crate::nursery_cmd) fn world_fold(tree: &ScenarioBranchTree) -> anyhow::Result<u32> {
    if tree.world.causal_state().is_none() {
        return Ok(u32::try_from(tree.episode_index)?);
    }
    let key = serde_json::to_vec(&(tree.world.partition(), tree.world.seed()))?;
    let digest = Sha256::digest(key);
    let low = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]);
    Ok(low | (1 << 31))
}

impl CaptureTrajectory {
    pub(in crate::nursery_cmd) fn new(
        tree: &ScenarioBranchTree,
        node: &ScenarioBranchNode,
        variant: CalibrationTrajectoryVariant,
    ) -> anyhow::Result<Self> {
        let projection = tree.world.causal_state().copied().map(|world| world.projection);
        let world_id = world_fold(tree)?;
        let entry = if node.parent_node_id().is_some() { CaptureEntry::Warm } else { CaptureEntry::Cold };
        let physical = (
            world_id,
            tree.world.seed(),
            tree.channel,
            &tree.tree_id,
            projection,
            node.node_id(),
            entry,
            variant,
        );
        let nominated = node
            .scenario
            .as_ref()
            .and_then(|turn| turn.observation_fork.map(|fork| (turn, fork)));
        let fork = match (nominated, tree.world.causal_state().copied(), variant) {
            (
                Some((turn, nominated)),
                Some(state),
                CalibrationTrajectoryVariant::CanonicalPrimary,
            ) => {
                let step = nominated.target_sql_step;
                anyhow::ensure!(node.reference_steps.get(step).is_some_and(|s| matches!(s.mode, Mode::Read | Mode::Probe)),
                    "declared observation fork must target an actual SQL READ or PROBE at step {step}");
                anyhow::ensure!(
                    node.reference_steps.get(step + 1).is_some_and(|s| matches!(
                        s.harvest_role,
                        portia_nursery::procedural_sql::StepHarvestRole::Harvest(_)
                    )),
                    "the first decision after the designated SQL must have a harvest role"
                );
                let key = identity(&(
                    world_id,
                    tree.world.partition(),
                    tree.world.seed(),
                    tree.channel,
                    tree.world.causal_state().copied().map(|w| w.operational_rows),
                    turn.arc,
                    turn.beat,
                    entry,
                    node.node_id(),
                    step,
                ))?;
                Some(NominatedFork { key, state, seed: tree.world.seed(), target_sql_step: step, sql: node.reference_steps[step].payload.clone() })
            }
            _ => None,
        };
        Ok(Self {
            world_id,
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            trajectory_id: identity(&physical)?,
            node_id: node.node_id(),
            entry,
            variant,
            fork,
            operational: node.scenario.is_some(),
        })
    }
}

/// The first unmasked ranked BPE, independently of the teacher-forced choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub(in crate::nursery_cmd) enum ObservedRouterChoice {
    Mode(Mode),
    OtherToken(portia_core::TokenId),
    MissingRanking,
}

impl ObservedRouterChoice {
    pub(in crate::nursery_cmd) fn from_ranking(ids: &[u32]) -> Self {
        let Some(&top) = ids.first() else { return Self::MissingRanking; };
        match portia_core::bpe::resolve_qwen35_mode_first_token(top) {
            Some(token) => Self::Mode(token.mode),
            None => Self::OtherToken(portia_core::TokenId::new(top)),
        }
    }

    pub(in crate::nursery_cmd) fn mode(self) -> Option<Mode> {
        match self { Self::Mode(mode) => Some(mode), Self::OtherToken(_) | Self::MissingRanking => None }
    }

    pub(in crate::nursery_cmd) fn agrees(self, expected: Mode) -> Option<bool> {
        match self { Self::Mode(mode) => Some(mode == expected), Self::OtherToken(_) => Some(false), Self::MissingRanking => None }
    }
}

#[derive(Serialize)]
pub(in crate::nursery_cmd) struct OracleDecision {
    pub(in crate::nursery_cmd) router_row: usize,
    capture_row_count: usize,
    pub(in crate::nursery_cmd) positive_router_row: Option<usize>,
    world_id: u32,
    episode_index: usize,
    tree_id: String,
    trajectory_id: String,
    node_id: usize,
    entry: CaptureEntry,
    variant: CalibrationTrajectoryVariant,
    reference_step: usize,
    rule: EpistemicRuleTag,
    warranted: bool,
    raw_top_token_ids: Vec<u32>,
    observed_choice: ObservedRouterChoice,
    model_mode: Option<Mode>,
    expected_mode: Mode,
    model_agrees: Option<bool>,
    generated_plan_line: String,
    post_think: Option<CalibrationThinkingTrace>,
}

#[derive(Clone, Serialize)]
pub(in crate::nursery_cmd) struct ObservationArm {
    pub(in crate::nursery_cmd) router_row: usize,
    pub(in crate::nursery_cmd) trajectory_id: String,
    pub(in crate::nursery_cmd) state: CausalWorldState,
    pub(in crate::nursery_cmd) seed: u64,
    pub(in crate::nursery_cmd) node_id: usize,
    pub(in crate::nursery_cmd) entry: CaptureEntry,
    pub(in crate::nursery_cmd) target_sql_step: usize,
    pub(in crate::nursery_cmd) sql: String,
    pub(in crate::nursery_cmd) rule: EpistemicRuleTag,
    pub(in crate::nursery_cmd) model_mode: Option<Mode>,
    pub(in crate::nursery_cmd) observed_choice: ObservedRouterChoice,
    pub(in crate::nursery_cmd) warrant: (Mode, Option<ResultRowPresence>),
    pub(in crate::nursery_cmd) history_spans: Vec<EpisodeWireSpan>,
    pub(in crate::nursery_cmd) world_id: u32,
    pub(in crate::nursery_cmd) episode_index: usize,
}

#[derive(Default)]
pub(in crate::nursery_cmd) struct DecisionEvidence {
    pub(in crate::nursery_cmd) decisions: Vec<OracleDecision>,
    pub(in crate::nursery_cmd) candidates: BTreeMap<String, Vec<ObservationArm>>,
    pub(in crate::nursery_cmd) has_classic: bool,
}

impl DecisionEvidence {
    pub(in crate::nursery_cmd) fn record(
        &mut self,
        trajectory: &CaptureTrajectory,
        step: usize,
        rule: EpistemicRuleTag,
        rows: std::ops::Range<usize>,
        warranted: bool,
        presence: Option<ResultRowPresence>,
        capture: &mut CalibrationTurnCapture,
    ) {
        self.has_classic |= !trajectory.operational;
        let router_row = rows.start;
        let top = std::mem::take(&mut capture.router_top_token_ids);
        let observed_choice = ObservedRouterChoice::from_ranking(&top);
        let model_mode = observed_choice.mode();
        let model_agrees = observed_choice.agrees(rule.expected_mode());
        self.decisions.push(OracleDecision {
            router_row,
            capture_row_count: rows.len(),
            positive_router_row: None,
            world_id: trajectory.world_id,
            episode_index: trajectory.episode_index,
            tree_id: trajectory.tree_id.clone(),
            trajectory_id: trajectory.trajectory_id.clone(),
            node_id: trajectory.node_id,
            entry: trajectory.entry,
            variant: trajectory.variant,
            reference_step: step,
            rule,
            warranted,
            model_agrees,
            raw_top_token_ids: top,
            observed_choice, model_mode, expected_mode: rule.expected_mode(),
            generated_plan_line: std::mem::take(&mut capture.generated_plan_line),
            post_think: capture.post_think.take(),
        });
        if let Some(nominated) = &trajectory.fork {
            if step == nominated.target_sql_step + 1 && warranted {
                self.candidates
                    .entry(nominated.key.clone())
                    .or_default()
                    .push(ObservationArm {
                        router_row,
                        entry: trajectory.entry,
                        world_id: trajectory.world_id,
                        episode_index: trajectory.episode_index,
                        state: nominated.state, seed: nominated.seed, node_id: trajectory.node_id,
                        target_sql_step: nominated.target_sql_step, sql: nominated.sql.clone(), rule, model_mode, observed_choice,
                        trajectory_id: trajectory.trajectory_id.clone(),
                        warrant: (rule.expected_mode(), presence),
                        history_spans: std::mem::take(&mut capture.history_spans),
                    });
            }
        }
    }

    pub(in crate::nursery_cmd) fn append(&mut self, mut other: Self, base: usize) {
        self.has_classic |= other.has_classic;
        for d in &mut other.decisions {
            d.router_row += base;
        }
        self.decisions.extend(other.decisions);
        for (key, mut arms) in other.candidates {
            for arm in &mut arms {
                arm.router_row += base;
            }
            self.candidates.entry(key).or_default().extend(arms);
        }
    }
}

#[derive(Serialize)]
pub(in crate::nursery_cmd) struct VerifiedPair {
    pair_id: String,
    pub(in crate::nursery_cmd) family_id: String,
    pub(in crate::nursery_cmd) trajectories: [String; 2],
    original_arms: [ObservationArm; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::nursery_cmd) shrunk: Option<isobar_bridge::ShrunkPairWitness>,
    #[serde(flatten)]
    fork: isobar_bridge::VerifiedObservationFork,
}

#[derive(Serialize, Default)]
pub(in crate::nursery_cmd) struct VerifiedPairs {
    pub(in crate::nursery_cmd) records: Vec<VerifiedPair>,
    pub(in crate::nursery_cmd) router_rows: Vec<[usize; 2]>,
    pub(in crate::nursery_cmd) world_ids: Vec<u32>,
    pub(in crate::nursery_cmd) attempted_pairs: usize,
    pub(in crate::nursery_cmd) unmatched_families: usize,
}

pub(in crate::nursery_cmd) fn verify_pairs(
    candidates: &BTreeMap<String, Vec<ObservationArm>>,
    tokenizer_path: &Path,
) -> anyhow::Result<VerifiedPairs> {
    let mut pairs = VerifiedPairs::default();
    if candidates.is_empty() {
        return Ok(pairs);
    }
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(tokenizer_path)?;
    for (family, candidates) in candidates {
        let mut arms: Vec<_> = candidates.iter().collect();
        arms.sort_by(|left, right| left.trajectory_id.cmp(&right.trajectory_id));
        if arms.len() == 1 {
            pairs.unmatched_families += 1;
        }
        let mut seen = BTreeSet::new();
        for (i, left) in arms.iter().enumerate() {
            anyhow::ensure!(
                seen.insert(identity(&left.state.projection)?),
                "duplicate physical projection in fork family {family}"
            );
            for right in &arms[i + 1..] {
                if !left.state.projection.differs_on_one_axis(right.state.projection) {
                    continue;
                }
                pairs.attempted_pairs += 1;
                let Some(index) = left.history_spans.len().checked_sub(1) else {
                    continue;
                };
                let Some(fork) = isobar_bridge::verify_observation_fork(
                    &tokenizer,
                    &left.history_spans,
                    &right.history_spans,
                    index,
                    [left.warrant, right.warrant],
                ) else {
                    continue;
                };
                let trajectories = [left.trajectory_id.clone(), right.trajectory_id.clone()];
                pairs.records.push(VerifiedPair {
                    pair_id: identity(&(family, &trajectories))?,
                    family_id: family.clone(),
                    trajectories,
                    original_arms: [(*left).clone(), (**right).clone()],
                    shrunk: None,
                    fork,
                });
                pairs.router_rows.push([left.router_row, right.router_row]);
                pairs.world_ids.push(left.world_id);
            }
        }
    }
    Ok(pairs)
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct RuleSupport {
    pub worlds: usize,
    pub trajectories: usize,
    pub router_rows: usize,
    pub warranted_disagreements: usize,
    pub unknown_model_mode: usize,
}

pub(in crate::nursery_cmd) fn rule_support(
    decisions: &[OracleDecision],
) -> BTreeMap<EpistemicRuleTag, RuleSupport> {
    let mut by_rule: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for d in decisions
        .iter()
        .filter(|d| d.positive_router_row.is_some() && d.warranted)
    {
        by_rule.entry(d.rule).or_default().push(d);
    }
    by_rule
        .into_iter()
        .map(|(rule, ds)| {
            (
                rule,
                RuleSupport {
                    worlds: ds.iter().map(|d| d.world_id).collect::<BTreeSet<_>>().len(),
                    trajectories: ds
                        .iter()
                        .map(|d| &d.trajectory_id)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    router_rows: ds
                        .iter()
                        .filter_map(|d| d.positive_router_row)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    warranted_disagreements: ds
                        .iter()
                        .filter(|d| d.model_agrees == Some(false))
                        .count(),
                    unknown_model_mode: ds.iter().filter(|d| d.model_agrees.is_none()).count(),
                },
            )
        })
        .collect()
}

#[cfg(test)]
mod router_ranking_tests {
    use super::*;

    #[test]
    fn nonmode_winner_is_a_measured_disagreement_and_an_empty_ranking_is_unobserved() {
        use ObservedRouterChoice as Choice;
        let other = Choice::from_ranking(&[42, portia_core::bpe::TOKEN_SPACE_READ]);
        assert_eq!(other, Choice::OtherToken(portia_core::TokenId::new(42)));
        assert_eq!(other.mode(), None);
        assert_eq!(other.agrees(Mode::Read), Some(false));
        let unknown = Choice::from_ranking(&[]);
        assert_eq!(unknown, Choice::MissingRanking);
        assert_eq!(unknown.agrees(Mode::Read), None);
        for (id, token) in portia_core::bpe::qwen35_mode_first_tokens() {
            assert_eq!(Choice::from_ranking(&[id, 42]), Choice::Mode(token.mode));
            assert_eq!(Choice::from_ranking(&[id]).agrees(token.mode), Some(true));
        }
    }
}
