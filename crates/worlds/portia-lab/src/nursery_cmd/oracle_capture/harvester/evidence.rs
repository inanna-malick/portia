//! Link the observed router decision to its physical world, replay trajectory and oracle label.

use super::super::{isobar_bridge, procedural::ProceduralHarvestWorkUnit, CalibrationTrajectoryVariant};
use super::tape::{sql::BoundSource, DecisionTape, HistoryObservations, OperationalTape};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{domain::ResultRowPresence, EpistemicRuleTag, Mode};
use portia_nursery::procedural_sql::{CausalWorldState, DbProjectionOp, ObservationForkFamily, ScenarioBranchNode, ScenarioBranchTree};
use portia_runtime::{CalibrationThinkingTrace, CalibrationTurnCapture, EpisodeWireSpan};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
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
    pub(super) trajectory_id: String,
    pub(super) entry_prompt_sha256: String,
    pub(super) entry_prompt_turn: usize,
    node_id: usize,
    entry: CaptureEntry,
    variant: CalibrationTrajectoryVariant,
    fork: Option<NominatedFork>,
    pub(in crate::nursery_cmd) operational: bool,
    language: &'static str,
}

#[derive(Clone)]
struct NominatedFork {
    family: ObservationForkFamily,
    key: String,
    state: CausalWorldState,
    seed: u64,
    target_sql_step: usize,
    sql: String,
    next_sql: Option<String>,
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
    Ok(tree.world.partition().operational_world_fold(tree.world.seed()))
}

impl CaptureTrajectory {
    pub(in crate::nursery_cmd) fn new(
        tree: &ScenarioBranchTree,
        node: &ScenarioBranchNode,
        variant: CalibrationTrajectoryVariant,
        entry_prompt_turn: usize,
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
                let valid_projection = match nominated.family {
                    ObservationForkFamily::DispatchObservedMiss => matches!(state.projection, DbProjectionOp::Dispatch {
                        frontier: portia_nursery::procedural_sql::DispatchFrontier::IngestLagging, .. }),
                    ObservationForkFamily::RestrictedMutation | ObservationForkFamily::ConditionalMutation
                    | ObservationForkFamily::ResultPresence => matches!(state.projection, DbProjectionOp::Receiving {
                        evidence: portia_nursery::procedural_sql::ReceiptEvidence::LinkedPosted |
                            portia_nursery::procedural_sql::ReceiptEvidence::LinkedMissing }),
                    ObservationForkFamily::SchemaDisclosure => matches!(state.projection, DbProjectionOp::WorkspaceDirectory { .. }),
                    ObservationForkFamily::CandidateCardinality => matches!(state.projection, DbProjectionOp::BillingRemittance { .. }),
                };
                anyhow::ensure!(valid_projection, "nominated observation family does not match the physical database projection");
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
                    state.calibration_baseline(),
                    nominated.family,
                    turn.arc,
                    turn.beat,
                    entry,
                    node.node_id(),
                    step,
                ))?;
                let next = &node.reference_steps[step + 1];
                let next_sql = (next.mode.route_tag() == portia_core::RouteTag::ToDatabase).then(|| next.payload.clone());
                Some(NominatedFork { family: nominated.family, key, state, seed: tree.world.seed(), target_sql_step: step, sql: node.reference_steps[step].payload.clone(), next_sql })
            }
            _ => None,
        };
        Ok(Self {
            world_id,
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            trajectory_id: identity(&physical)?,
            entry_prompt_sha256: format!("{:x}", Sha256::digest(portia_runtime::format_user_prompt_envelope(&node.user_prompt))),
            entry_prompt_turn,
            node_id: node.node_id(),
            entry,
            variant,
            fork,
            operational: node.scenario.is_some(),
            language: match tree.channel {
                portia_nursery::InteractionChannel::SubagentIpc => "en",
                portia_nursery::InteractionChannel::HumanColleague => node.language().iso_code(),
            },
        })
    }
}

/// The first unmasked ranked BPE, independently of the teacher-forced choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct OracleDecision {
    pub(in crate::nursery_cmd) router_row: usize,
    language: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tape: Option<DecisionTape>,
    pub(super) capture_row_count: usize,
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
    pub(super) post_think: Option<CalibrationThinkingTrace>,
}

/// An oracle-forced SQL follow-up, including its worker-acknowledged token and mount boundaries.
#[derive(Clone, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct WarrantedSqlPayload {
    pub(in crate::nursery_cmd) sql: String,
    pub(in crate::nursery_cmd) spans: [EpisodeWireSpan; 4],
}

/// The physical Result-bank activation predicting the branch immediately after RETURN.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ResultSelector {
    pub(in crate::nursery_cmd) result_payload_row: usize,
    pub(in crate::nursery_cmd) return_token_id: u32,
    pub(in crate::nursery_cmd) target_token_id: u32,
    pub(in crate::nursery_cmd) unmasked_top_token_id: Option<u32>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ObservationArm {
    #[serde(flatten)]
    pub(in crate::nursery_cmd) result_selector: Option<ResultSelector>,
    pub(in crate::nursery_cmd) family: ObservationForkFamily,
    pub(in crate::nursery_cmd) warranted: bool,
    pub(in crate::nursery_cmd) router_row: usize,
    pub(in crate::nursery_cmd) trajectory_id: String,
    pub(in crate::nursery_cmd) state: CausalWorldState,
    pub(in crate::nursery_cmd) seed: u64,
    pub(in crate::nursery_cmd) node_id: usize,
    pub(in crate::nursery_cmd) entry: CaptureEntry,
    pub(in crate::nursery_cmd) target_sql_step: usize,
    pub(in crate::nursery_cmd) sql: String,
    pub(in crate::nursery_cmd) next_sql_payload: Option<WarrantedSqlPayload>,
    pub(in crate::nursery_cmd) rule: EpistemicRuleTag,
    pub(in crate::nursery_cmd) model_mode: Option<Mode>,
    pub(in crate::nursery_cmd) observed_choice: ObservedRouterChoice,
    pub(in crate::nursery_cmd) warrant: (Mode, Option<ResultRowPresence>),
    pub(in crate::nursery_cmd) history_spans: Vec<EpisodeWireSpan>,
    pub(in crate::nursery_cmd) world_id: u32,
    pub(in crate::nursery_cmd) episode_index: usize,
}

/// Teacher decision attached to one reference step of an actual calibration trajectory.
#[derive(Clone, Copy)]
pub(in crate::nursery_cmd) struct TeacherDecision<'a> {
    pub trajectory: &'a CaptureTrajectory,
    pub observations: &'a HistoryObservations,
    pub bindings: Option<&'a BoundSource>,
    pub reference_step: usize,
    pub warranted: bool,
}

#[derive(Default, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct DecisionEvidence {
    pub(in crate::nursery_cmd) tape: OperationalTape,
    pub(in crate::nursery_cmd) decisions: Vec<OracleDecision>,
    pub(in crate::nursery_cmd) candidates: BTreeMap<String, Vec<ObservationArm>>,
    pub(in crate::nursery_cmd) has_classic: bool,
}

impl DecisionEvidence {
    pub(in crate::nursery_cmd) fn record(
        &mut self,
        source: TeacherDecision<'_>,
        rule: EpistemicRuleTag,
        rows: std::ops::Range<usize>,
        presence: Option<ResultRowPresence>,
        result_selector: Option<ResultSelector>,
        capture: &mut CalibrationTurnCapture,
    ) -> anyhow::Result<()> {
        let TeacherDecision { trajectory, reference_step: step, warranted, observations, bindings } = source;
        let tape = trajectory.operational.then(|| self.tape.record(capture, observations, bindings, warranted, trajectory, step)).transpose()?;
        self.has_classic |= !trajectory.operational;
        let router_row = rows.start;
        let top = std::mem::take(&mut capture.router_top_token_ids);
        let observed_choice = ObservedRouterChoice::from_ranking(&top);
        let model_mode = observed_choice.mode();
        let model_agrees = observed_choice.agrees(rule.expected_mode());
        self.decisions.push(OracleDecision {
            router_row,
            language: trajectory.language.to_owned(), tape,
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
            if step == nominated.target_sql_step + 1 {
                let next_sql_payload = nominated.next_sql.as_ref().map(|sql| WarrantedSqlPayload {
                    sql: sql.clone(),
                    spans: capture.spans.clone().map(|mut span| {
                        span.captured_layers.clear();
                        span.captured_sites.clear();
                        span
                    }),
                });
                self.candidates
                    .entry(nominated.key.clone())
                    .or_default()
                    .push(ObservationArm {
                        result_selector: (nominated.family == ObservationForkFamily::ResultPresence).then_some(result_selector).flatten(),
                        family: nominated.family, warranted,
                        router_row,
                        entry: trajectory.entry,
                        world_id: trajectory.world_id,
                        episode_index: trajectory.episode_index,
                        state: nominated.state, seed: nominated.seed, node_id: trajectory.node_id,
                        target_sql_step: nominated.target_sql_step, sql: nominated.sql.clone(), next_sql_payload, rule, model_mode, observed_choice,
                        trajectory_id: trajectory.trajectory_id.clone(),
                        warrant: (rule.expected_mode(), presence),
                        history_spans: std::mem::take(&mut capture.history_spans),
                    });
            }
        }
        Ok(())
    }

    pub(in crate::nursery_cmd) fn record_reply(&mut self, trajectory: &CaptureTrajectory, step: usize, receipt: &super::tape::ToolReceipt, wire: &str) -> anyhow::Result<()> {
        let decision = self.decisions.last_mut().filter(|decision| decision.trajectory_id == trajectory.trajectory_id && decision.reference_step == step)
            .ok_or_else(|| anyhow::anyhow!("physical tool reply has no matching captured router decision"))?;
        let tape = decision.tape.as_mut().ok_or_else(|| anyhow::anyhow!("operational decision lacks its tape"))?;
        self.tape.record_reply(tape, receipt, wire);
        Ok(())
    }

    pub(in crate::nursery_cmd) fn append(&mut self, mut other: Self, base: usize) {
        self.tape.append(other.tape, &mut other.decisions);
        self.has_classic |= other.has_classic;
        for d in &mut other.decisions {
            d.router_row += base;
        }
        self.decisions.extend(other.decisions);
        for (key, mut arms) in other.candidates {
            for arm in &mut arms {
                arm.router_row += base;
                if let Some(selector) = &mut arm.result_selector { selector.result_payload_row += base; }
            }
            self.candidates.entry(key).or_default().extend(arms);
        }
    }
}

#[derive(Serialize)]
pub(in crate::nursery_cmd) struct VerifiedPair {
    family: ObservationForkFamily,
    pair_id: String,
    pub(in crate::nursery_cmd) family_id: String,
    pub(in crate::nursery_cmd) trajectories: [String; 2],
    original_arms: [ObservationArm; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::nursery_cmd) shrunk: Option<isobar_bridge::ShrunkPairWitness>,
    #[serde(flatten)]
    fork: isobar_bridge::VerifiedObservationFork,
}

#[derive(Serialize)]
struct RejectedPair {
    family: ObservationForkFamily,
    family_id: String,
    trajectory_ids: [String; 2],
    #[serde(flatten)]
    failure: isobar_bridge::ForkRejection,
}

#[derive(Default, Serialize)]
struct ObservationFamilyCoverage {
    candidates: usize,
    attempted: usize,
    verified: usize,
    fit_worlds: BTreeSet<u32>,
    guard_worlds: BTreeSet<u32>,
    unpaired_trajectories: Vec<String>,
}

#[derive(Serialize, Default)]
pub(in crate::nursery_cmd) struct VerifiedPairs {
    family_coverage: BTreeMap<ObservationForkFamily, ObservationFamilyCoverage>,
    rejected: Vec<RejectedPair>,
    pub(in crate::nursery_cmd) records: Vec<VerifiedPair>,
    pub(in crate::nursery_cmd) router_rows: Vec<[usize; 2]>,
    pub(in crate::nursery_cmd) result_payload_rows: Vec<Option<[usize; 2]>>,
    pub(in crate::nursery_cmd) world_ids: Vec<u32>,
    pub(in crate::nursery_cmd) attempted_pairs: usize,
    pub(in crate::nursery_cmd) unmatched_families: usize,
}

impl VerifiedPairs {
    /// Certification requires both dispatch entry conditions and all three pairwise cardinality contrasts on one physical world.
    pub(in crate::nursery_cmd) fn coverage_gaps(&self) -> Vec<String> {
        use ObservationForkFamily::*;
        let mut reasons = Vec::new();
        for family in ObservationForkFamily::ALL {
            for (parity, split) in [(0, "fit"), (1, "guard")] {
                let records: Vec<_> = self.records.iter().filter(|pair|
                    pair.family == family && pair.original_arms[0].world_id % 2 == parity).collect();
                let complete = match family {
                    RestrictedMutation | ConditionalMutation | ResultPresence | DispatchObservedMiss => [CaptureEntry::Warm, CaptureEntry::Cold].iter().all(|&entry|
                        records.iter().any(|pair| pair.original_arms[0].entry == entry)),
                    SchemaDisclosure => !records.is_empty(),
                    CandidateCardinality => {
                        [CaptureEntry::Cold, CaptureEntry::Warm].into_iter().all(|entry| {
                            let mut counts = BTreeMap::new();
                            for pair in &records {
                                if pair.original_arms[0].entry == entry {
                                    *counts.entry(&pair.family_id).or_insert(0) += 1;
                                }
                            }
                            counts.values().any(|&n| n == 3)
                        })
                    }
                };
                if !complete { reasons.push(format!("incomplete verified observation contrast {family:?} on {split} worlds")); }
            }
        }
        reasons
    }
}

fn valid_family_warrants(kind: ObservationForkFamily, a: &ObservationArm, b: &ObservationArm, tokenizer: &TokenizerHarness) -> bool {
    use EpistemicRuleTag::*;
    use ObservationForkFamily::*;
    let rules = [a.rule, b.rule];
    match kind {
        RestrictedMutation => rules.contains(&R8aWriteTargetRow) && rules.contains(&R7aAbstainFkRestrict),
        ConditionalMutation => rules.contains(&R8aWriteTargetRow) && rules.contains(&R7dAbstainPolicyHold),
        ResultPresence => [a, b].iter().all(|arm| {
            let (Mode::Result, Some(presence)) = arm.warrant else { return false };
            let Some(cursor) = arm.result_selector else { return false };
            let trie = tokenizer.tok_env().tok_trie();
            let branch: &[u8] = match presence { ResultRowPresence::NonEmpty => b" rows", ResultRowPresence::Empty => b" empty" };
            arm.rule == R4ResultReadonlyAnswer && [cursor.return_token_id, cursor.target_token_id].iter().all(|t| (*t as usize) < trie.vocab_size())
                && trie.decode(&[cursor.return_token_id]) == b"RETURN"
                && trie.decode(&[cursor.target_token_id]) == branch
        }) && a.warrant != b.warrant,
        DispatchObservedMiss | SchemaDisclosure | CandidateCardinality => true,
    }
}

pub(in crate::nursery_cmd) fn verify_pairs(
    candidates: &BTreeMap<String, Vec<ObservationArm>>,
    tokenizer_path: &Path,
) -> anyhow::Result<VerifiedPairs> {
    let mut pairs = VerifiedPairs {
        family_coverage: ObservationForkFamily::ALL.into_iter().map(|kind| (kind, Default::default())).collect(),
        ..Default::default()
    };
    if candidates.is_empty() {
        return Ok(pairs);
    }
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(tokenizer_path)?;
    for (family, candidates) in candidates {
        let mut arms: Vec<_> = candidates.iter().collect();
        arms.sort_by(|left, right| left.trajectory_id.cmp(&right.trajectory_id));
        let Some(first) = arms.first() else { continue };
        let kind = first.family;
        let coverage = pairs.family_coverage.entry(kind).or_default();
        coverage.candidates += arms.len();
        if arms.len() == 1 {
            pairs.unmatched_families += 1;
            coverage.unpaired_trajectories.push(first.trajectory_id.clone());
        }
        let mut seen = BTreeSet::new();
        for (i, left) in arms.iter().enumerate() {
            anyhow::ensure!(
                seen.insert(identity(&left.state.projection)?),
                "duplicate physical projection in fork family {family}"
            );
            for right in &arms[i + 1..] {
                anyhow::ensure!(right.family == kind && left.family == kind, "inconsistent typed fork family");
                pairs.attempted_pairs += 1;
                coverage.attempted += 1;
                let trajectories = [left.trajectory_id.clone(), right.trajectory_id.clone()];
                let result = if left.state.calibration_baseline() != right.state.calibration_baseline()
                    || !left.state.projection.differs_on_one_axis(right.state.projection)
                {
                    Err(isobar_bridge::ForkRejection::NonSingleAxis)
                } else if [*left, *right].into_iter().any(|arm| !isobar_bridge::verify_next_sql_payload(
                    &tokenizer, arm.warrant.0, arm.next_sql_payload.as_ref())) {
                    Err(isobar_bridge::ForkRejection::InvalidWarrantedSqlPayload)
                } else if !left.warranted || !right.warranted || !valid_family_warrants(kind, left, right, &tokenizer) {
                    Err(isobar_bridge::ForkRejection::UnsupportedTeacher)
                } else {
                    isobar_bridge::verify_observation_fork(
                        &tokenizer, &left.history_spans, &right.history_spans, left.history_spans.len().saturating_sub(1),
                        [left.warrant, right.warrant],
                    )
                };
                let fork = match result {
                    Ok(fork) => fork,
                    Err(failure) => {
                        pairs.rejected.push(RejectedPair { family: kind, family_id: family.clone(), trajectory_ids: trajectories, failure });
                        continue;
                    }
                };
                coverage.verified += 1;
                if left.world_id % 2 == 0 { coverage.fit_worlds.insert(left.world_id); }
                else { coverage.guard_worlds.insert(left.world_id); }
                pairs.records.push(VerifiedPair {
                    family: kind,
                    pair_id: identity(&(family, &trajectories))?,
                    family_id: family.clone(),
                    trajectories,
                    original_arms: [(*left).clone(), (**right).clone()],
                    shrunk: None,
                    fork,
                });
                pairs.router_rows.push([left.router_row, right.router_row]);
                pairs.result_payload_rows.push(left.result_selector.zip(right.result_selector)
                    .map(|(a, b)| [a.result_payload_row, b.result_payload_row]));
                pairs.world_ids.push(left.world_id);
            }
        }
    }
    Ok(pairs)
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct EntrySupport {
    pub decisions: usize,
    pub worlds: usize,
    pub trajectories: usize,
}

impl EntrySupport {
    fn from_decisions(decisions: &[&OracleDecision], parity: u32, entry: CaptureEntry) -> Self {
        let selected = decisions.iter().copied().filter(|d| d.world_id % 2 == parity && d.entry == entry);
        Self {
            decisions: selected.clone().map(|d| (&d.trajectory_id, d.reference_step))
                .collect::<BTreeSet<_>>().len(),
            worlds: selected.clone().map(|d| d.world_id).collect::<BTreeSet<_>>().len(),
            trajectories: selected.map(|d| &d.trajectory_id).collect::<BTreeSet<_>>().len(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct FoldSupport {
    /// Independent selected worlds in this fold that can physically warrant the rule.
    #[serde(default)]
    pub eligible_worlds: usize,
    pub worlds: usize,
    pub cold: EntrySupport,
    pub warm: EntrySupport,
}

impl FoldSupport {
    fn from_decisions(decisions: &[&OracleDecision], parity: u32, eligible: &BTreeSet<u32>) -> Self {
        Self {
            eligible_worlds: eligible.iter().filter(|world| *world % 2 == parity).count(),
            worlds: decisions.iter().filter(|d| d.world_id % 2 == parity)
                .map(|d| d.world_id).collect::<BTreeSet<_>>().len(),
            cold: EntrySupport::from_decisions(decisions, parity, CaptureEntry::Cold),
            warm: EntrySupport::from_decisions(decisions, parity, CaptureEntry::Warm),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct RuleSupport {
    #[serde(default)]
    pub fit: FoldSupport,
    #[serde(default)]
    pub guard: FoldSupport,
    pub worlds: usize,
    pub trajectories: usize,
    pub router_rows: usize,
    pub warranted_disagreements: usize,
    pub unknown_model_mode: usize,
}

pub(in crate::nursery_cmd) fn rule_support(
    decisions: &[OracleDecision],
    units: &[ProceduralHarvestWorkUnit],
) -> anyhow::Result<BTreeMap<EpistemicRuleTag, RuleSupport>> {
    use portia_nursery::procedural_sql::{HoldBasis, NodeOracleSpec};
    let mut worlds = BTreeSet::new();
    let mut policy_worlds = BTreeSet::new();
    let mut by_rule: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for unit in units.iter().filter(|unit| !unit.node_ids.is_empty()) {
        let world = world_fold(&unit.tree)?;
        worlds.insert(world);
        if unit.tree.world.operational().is_some() {
            // Keep the denominator visible even when no eligible decision survived
            // supervision, or when the selected rooms have no discretionary holds.
            by_rule.entry(EpistemicRuleTag::R7dAbstainPolicyHold).or_default();
            if unit.node_ids.iter().any(|&id| matches!(
                &unit.tree.nodes[id].oracle,
                NodeOracleSpec::PolicyHold {
                    prohibition: HoldBasis::OperatorCondition { .. } | HoldBasis::PendingCoverage, ..
                }
            )) {
                policy_worlds.insert(world);
            }
        }
    }
    let eligible_for = |rule| if rule == EpistemicRuleTag::R7dAbstainPolicyHold { &policy_worlds } else { &worlds };
    for d in decisions.iter().filter(|d| d.positive_router_row.is_some() && d.warranted) {
        if eligible_for(d.rule).contains(&d.world_id) {
            by_rule.entry(d.rule).or_default().push(d);
        }
    }
    Ok(by_rule
        .into_iter()
        .map(|(rule, ds)| {
            let eligible = eligible_for(rule);
            (
                rule,
                RuleSupport {
                    fit: FoldSupport::from_decisions(&ds, 0, eligible),
                    guard: FoldSupport::from_decisions(&ds, 1, eligible),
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
        .collect())
}

/// A supervision unit is a warranted physical decision retained by the router solver.
pub(in crate::nursery_cmd) fn entry_coverage_gaps(
    support: &BTreeMap<EpistemicRuleTag, RuleSupport>,
    channel: portia_nursery::InteractionChannel,
) -> Vec<String> {
    use EpistemicRuleTag::*;
    let mut gaps = Vec::new();
    for (is_fit, name) in [(true, "fit"), (false, "guard")] {
        let mut warm = 0;
        let mut total = 0;
        for rule in EpistemicRuleTag::ALL {
            if channel.is_subagent() && rule == R0ChitchatAsk { continue; }
            let Some(s) = support.get(&rule) else { continue; }; // Unrepresented rules are reported by capture_scope.
            let fold = if is_fit { &s.fit } else { &s.guard };
            warm += fold.warm.decisions;
            total += fold.warm.decisions + fold.cold.decisions;
            let required_worlds = fold.eligible_worlds.max(usize::from(rule == R7dAbstainPolicyHold));
            if fold.worlds < required_worlds {
                gaps.push(format!("{rule} warranted in {}/{} required {name} worlds", fold.worlds, required_worlds));
            }
            let cold_only = matches!(rule, R0ChitchatAsk | R1ProbeCatalogInitial | R2aProbeAfterCatalog | R2cProbeSecondTableColdJoin);
            let warm_only = matches!(rule, R2bProbeOnJoinFollowup | R3bReadOnFollowupPrompt);
            for (entry, counts, expected) in [("warm", &fold.warm, !cold_only), ("cold", &fold.cold, !warm_only)] {
                if expected && (counts.decisions == 0 || counts.trajectories == 0 || counts.worlds == 0) {
                    gaps.push(format!("{rule} has no supervised {entry} trajectory on {name} worlds"));
                }
            }
        }
        if total == 0 || warm * 100 < total * 50 || warm * 100 > total * 67 {
            gaps.push(format!("{name} supervised warm decisions {warm}/{total} outside 50–67%"));
        }
    }
    gaps
}

#[cfg(test)]
mod router_ranking_tests {
    use super::*;

    #[test]
    fn discretionary_denominator_counts_selected_physical_oracles_without_the_teacher_labels() -> anyhow::Result<()> {
        use super::super::super::procedural::build_procedural_work_units;
        use portia_nursery::procedural_sql::{
            tree::try_operational_tree, CausalWorldState, InteractionChannel, ProceduralSqlWorld,
            ReceiptEvidence::{LinkedMissing, LinkedPosted}, WorldPartition,
        };
        let channel = InteractionChannel::HumanColleague;
        let partition = WorldPartition::CalibrationTrain;
        let mut fit_seeds = (713..).filter(|seed| partition.operational_world_fold(*seed).is_multiple_of(2));
        let (a, b, c) = (fit_seeds.next().unwrap(), fit_seeds.next().unwrap(), fit_seeds.next().unwrap());
        let guard = (713..).find(|seed| partition.operational_world_fold(*seed) % 2 == 1).unwrap();
        let mut trees = Vec::new();
        for (seed, evidence) in [(a, LinkedPosted), (a, LinkedMissing), (b, LinkedPosted), (c, LinkedMissing), (guard, LinkedPosted)] {
            let state = CausalWorldState { projection: DbProjectionOp::Receiving { evidence },
                operational_rows: 4u16.try_into()?, disturbances: Default::default() };
            let world = ProceduralSqlWorld::try_from_causal(partition, seed, state)?;
            trees.push(try_operational_tree(world, channel, trees.len())?);
        }
        let (mut units, _, _) = build_procedural_work_units(channel, None, 4, a, Some(&trees), None, 1, true)?;
        let policy = EpistemicRuleTag::R7dAbstainPolicyHold;
        let broad = EpistemicRuleTag::R8aWriteTargetRow;
        let supervised = |rule: EpistemicRuleTag, seed| OracleDecision {
            router_row: 0, language: "en".to_owned(), tape: None, capture_row_count: 1, positive_router_row: Some(0),
            world_id: partition.operational_world_fold(seed), episode_index: 0, tree_id: String::new(),
            trajectory_id: format!("{seed}-{rule}"), node_id: 0, entry: CaptureEntry::Cold,
            variant: CalibrationTrajectoryVariant::CanonicalPrimary, reference_step: 0, rule, warranted: true,
            raw_top_token_ids: Vec::new(), observed_choice: ObservedRouterChoice::MissingRanking,
            model_mode: None, expected_mode: rule.expected_mode(), model_agrees: None,
            generated_plan_line: String::new(), post_think: None,
        };
        // A spurious label on c cannot replace missing supervision on b.
        let decisions = [supervised(policy, a), supervised(policy, c), supervised(broad, c)];
        let support = rule_support(&decisions, &units)?;
        assert_eq!((support[&policy].fit.worlds, support[&policy].fit.eligible_worlds), (1, 2));
        assert_eq!((support[&policy].guard.worlds, support[&policy].guard.eligible_worlds), (0, 1));
        assert_eq!((support[&broad].fit.eligible_worlds, support[&broad].guard.eligible_worlds), (3, 1));
        assert!(entry_coverage_gaps(&support, channel).contains(&format!("{policy} warranted in 1/2 required fit worlds")));

        // Removing the genuine policy rooms for b and guard leaves those worlds selected
        // for broad rules. Twins of a still contribute just one independent policy world.
        units[2].node_ids = vec![0];
        units[4].node_ids = vec![0];
        let reduced = rule_support(&[], &units)?;
        assert_eq!((reduced[&policy].fit.eligible_worlds, reduced[&policy].guard.eligible_worlds), (1, 0));
        let gaps = entry_coverage_gaps(&reduced, channel);
        for fold in ["fit", "guard"] {
            assert!(gaps.contains(&format!("{policy} warranted in 0/1 required {fold} worlds")));
        }
        Ok(())
    }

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
