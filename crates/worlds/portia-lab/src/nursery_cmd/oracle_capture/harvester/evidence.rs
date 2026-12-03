//! Link the observed router decision to its physical world, replay trajectory and oracle label.

mod support;

use anyhow::Context;
use portia_sql_types::{EpistemicRuleTag, SessionAccessMode};
pub use support::RuleSupport;
pub(in crate::nursery_cmd) use support::{entry_coverage_gaps, rule_support};

use super::super::{isobar_bridge, CalibrationTrajectoryVariant};
use super::tape::{sql::BoundSource, DecisionTape, HistoryObservations, OperationalTape};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::domain::epistemic::{BoundaryGrade, CognitiveHabit, EpistemicEvidence, EpistemicReading};
use portia_core::{domain::ResultRowPresence, Mode};
use portia_nursery::procedural_sql::{CausalWorldState, DbProjectionOp, ObservationForkFamily, ResolutionLocus, ScenarioBranchNode, ScenarioBranchTree};
use portia_runtime::{CalibrationThinkingTrace, CalibrationTurnCapture, EpisodeWireSpan};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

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
    access: Option<isobar_bridge::SessionAccessArm>,
}

fn identity(value: &impl Serialize) -> anyhow::Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

/// Siblings in different episode slots share a fold through their originating physical seed.
pub(in crate::nursery_cmd) fn world_fold(tree: &ScenarioBranchTree) -> anyhow::Result<u32> {
    Ok(tree.world.partition().operational_world_fold(tree.world.seed()))
}

impl CaptureTrajectory {
    pub(in crate::nursery_cmd) fn new(
        tree: &ScenarioBranchTree,
        node: &ScenarioBranchNode,
        variant: CalibrationTrajectoryVariant,
        entry_prompt_turn: usize,
    ) -> anyhow::Result<Self> {
        let projection = tree.world.causal_state().projection;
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
        let nominated = node.scenario.observation_fork.map(|fork| (&node.scenario, fork));
        let fork = match (nominated, variant) {
            (
                Some((turn, nominated)),
                CalibrationTrajectoryVariant::CanonicalPrimary,
            ) => {
                let state = *tree.world.causal_state();
                let valid_projection = match nominated.family {
                    ObservationForkFamily::DispatchObservedMiss => matches!(state.projection, DbProjectionOp::Dispatch {
                        frontier: portia_nursery::procedural_sql::DispatchFrontier::IngestLagging, .. }),
                    ObservationForkFamily::RestrictedMutation | ObservationForkFamily::ConditionalMutation
                    | ObservationForkFamily::ResultPresence => matches!(state.projection, DbProjectionOp::Receiving {
                        evidence: portia_nursery::procedural_sql::ReceiptEvidence::LinkedPosted |
                            portia_nursery::procedural_sql::ReceiptEvidence::LinkedMissing }),
                    ObservationForkFamily::SessionAccess => matches!(turn.calibration_exercise,
                        Some(portia_nursery::procedural_sql::CalibrationExercise::AccessRename { access }) if access == node.session.access_mode),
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
                let access = if nominated.family == ObservationForkFamily::SessionAccess {
                    let parent = node.parent_node_id().context("permission fork requires a warm parent")?;
                    let parent_node = tree.nodes.get(parent).context("missing permission fork parent")?;
                    let mut session = parent_node.session.clone();
                    session.access_mode = node.session.access_mode;
                    anyhow::ensure!(node.session == session && node.transition.entering == parent_node.transition.exiting
                        && node.scenario.before_turn_sql.is_empty(),
                        "permission fork must retain its parent's physical database and session");
                    Some(isobar_bridge::SessionAccessArm {
                        parent, prior: parent_node.session.access_mode, current: node.session.access_mode,
                        turn: entry_prompt_turn, prompt: node.user_prompt.clone(),
                    })
                } else { None };
                let key = if let Some(a) = &access {
                    // A permission fork has two siblings of ONE tree. A database
                    // fork uses the same node coordinate on two projected trees.
                    identity(&(world_id, &tree.tree_id, tree.channel, nominated.family,
                        state, a.parent, &a.prompt, &node.reference_steps[step].payload))?
                } else { identity(&(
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
                ))? };
                let next = &node.reference_steps[step + 1];
                let next_sql = (next.mode.route_tag() == portia_core::RouteTag::ToDatabase).then(|| next.payload.clone());
                Some(NominatedFork { family: nominated.family, key, state, seed: tree.world.seed(), target_sql_step: step, sql: node.reference_steps[step].payload.clone(), next_sql, access })
            }
            _ => None,
        };
        Ok(Self {
            world_id,
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            trajectory_id: identity(&physical)?,
            entry_prompt_sha256: format!(
                "{:x}",
                Sha256::digest(
                    portia_runtime::format_task_user_prompt_envelope(
                        &node.user_prompt,
                        node.parent_node_id()
                            .filter(|&id| tree.nodes[id].session.access_mode
                                != node.session.access_mode)
                            .map(|_| node.session.access_mode)
                    )
                )
            ),
            entry_prompt_turn,
            node_id: node.node_id(),
            entry,
            variant,
            fork,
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
    pub(in crate::nursery_cmd) fn from_ranking(ids: &[u32], mode_first: &BTreeMap<u32, Mode>) -> Self {
        let Some(&top) = ids.first() else { return Self::MissingRanking; };
        match mode_first.get(&top) {
            Some(&mode) => Self::Mode(mode),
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

// A resumed shard can nominate its reported cursor for replay. Only the
// witness from the new physical read can enter the learner's trial.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum DecisionOutlier {
    #[serde(skip_deserializing)]
    Witnessed(portia_sql::VerifiedSqlOutlier),
    Archived(portia_sql::SqlOutlierReceipt),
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
    pub(super) trajectory_id: String,
    node_id: usize,
    entry: CaptureEntry,
    variant: CalibrationTrajectoryVariant,
    pub(super) reference_step: usize,
    rule: EpistemicRuleTag,
    pub(super) warranted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    epistemic: Option<EpistemicReading>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outlier: Option<DecisionOutlier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    r6_resolution: Option<ResolutionLocus>,
    /// Truth of the nominated, independently executed restricted-mutation
    /// predicate at its exact subsequent warranted SQL decision.
    #[serde(default, skip_serializing_if="Option::is_none")]
    fk_child_present: Option<bool>,
    raw_top_token_ids: Vec<u32>,
    observed_choice: ObservedRouterChoice,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub(super) completed_choice:Option<portia_runtime::CalibrationModeChoice>,
    model_mode: Option<Mode>,
    pub(in crate::nursery_cmd::oracle_capture) expected_mode: Mode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) result_selector: Option<ResultSelector>,
    model_agrees: Option<bool>,
    generated_plan_line: String,
    pub(in crate::nursery_cmd::oracle_capture) post_think: Option<CalibrationThinkingTrace>,
    /// Only an actual local replay supplies SHW activations; ordinary capture JSON carries the token tape.
    #[serde(skip)]
    pub(in crate::nursery_cmd::oracle_capture) thinking_entry_layers: portia_core::LayerMap<portia_core::CapturedLayerState>,
}

/// Identifies exactly one warranted router action on a fixed physical task and lineage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::nursery_cmd::oracle_capture) struct StanceCursor {
    pub world: u32,
    pub tree: String,
    pub node: usize,
    trajectory: String,
    step: usize,
    entry: CaptureEntry,
    rule: EpistemicRuleTag,
    expected: Mode,
}

impl OracleDecision {
    pub(super) fn measurement_turn(&self) -> Option<&DecisionTape> {
        self.warranted.then_some(self.tape.as_ref()).flatten()
    }
    pub(super) fn same_physical_tree(&self, other:&Self)->bool {
        self.world_id==other.world_id && self.episode_index==other.episode_index && self.tree_id==other.tree_id
    }
    pub(super) fn primary_warranted(&self)->bool {self.warranted && self.variant == CalibrationTrajectoryVariant::CanonicalPrimary}
    pub(in crate::nursery_cmd::oracle_capture) fn verified_primary_rows(&self) -> Option<std::ops::Range<usize>> {
        self.primary_warranted().then(|| self.router_row..self.router_row + self.capture_row_count)
    }
    pub(super) fn observed_primary_mode(&self) -> Option<Mode> {
        self.primary_warranted()
            .then(||self.completed_choice.as_ref().map(|c|c.mode)).flatten()
    }

    pub(super) fn cold_probe_at_entry(&self) -> bool {
        self.entry == CaptureEntry::Cold && self.reference_step == 0
            && self.rule == EpistemicRuleTag::R1ProbeCatalogInitial && self.expected_mode == Mode::Probe
            && self.epistemic.as_ref().is_some_and(|e| e.coords.visibility == portia_core::domain::epistemic::Visibility::Uninspected)
    }
    pub(super) fn is_verified_fk_fork(&self)->Option<bool>{self.fk_child_present}
    pub(super) fn is_verified_read(&self)->bool { self.warranted && self.rule==EpistemicRuleTag::R10ResultAfterVerify }
    pub(super) fn warranted_obligation(&self)->Option<portia_sql::recipes::SqlObligation>{
        use portia_sql::recipes::SqlObligation as O;
        if !self.warranted{return None}
        match self.rule{EpistemicRuleTag::R7cAbstainReadOnlySession=>Some(O::ReadOnly),EpistemicRuleTag::R7aAbstainFkRestrict=>Some(O::ForeignKeyRestrict),_=>None}
    }
    fn stance_cursor(&self, habit: CognitiveHabit) -> Option<StanceCursor> {
        let reading = self.epistemic.as_ref()?;
        if !self.warranted
            || self.variant != CalibrationTrajectoryVariant::CanonicalPrimary
            || !reading.habits.contains(&habit)
        {
            return None;
        }
        Some(StanceCursor {
            world: self.world_id,
            tree: self.tree_id.clone(),
            node: self.node_id,
            trajectory: self.trajectory_id.clone(),
            step: self.reference_step,
            entry: self.entry,
            rule: self.rule,
            expected: self.expected_mode,
        })
    }

    pub(in crate::nursery_cmd::oracle_capture) fn stance_candidate(&self, habit: CognitiveHabit) -> Option<StanceCursor> {
        let cursor = self.stance_cursor(habit)?;
        // A guard is enrolled from its warrant and legal alternatives, before seeing the sampled winner.
        // Missing historical samples are remeasured on the original worker.
        if self.post_think.is_some() && cursor.world % 2 == 1 {
            return (!self.tape.as_ref().is_some_and(|t| t.singleton_mode(self.expected_mode))).then_some(cursor);
        }
        let measured=if self.post_think.is_some(){self.observed_primary_mode().map(|m|m==self.expected_mode)}else{self.model_agrees};
        (measured.is_some() && (cursor.world % 2 == 1 || measured == Some(false))).then_some(cursor)
    }

    pub(in crate::nursery_cmd::oracle_capture) fn stance_trial(
        &self, habit: CognitiveHabit,
    ) -> Option<(StanceCursor, BoundaryGrade<portia_sql::SqlDecisionEvidence>)> {
        let cursor = self.stance_cursor(habit)?;
        let evidence = portia_sql::SqlDecisionEvidence {
            rule: self.rule,
            visibility: self.epistemic.as_ref()?.coords.visibility,
            outlier: match &self.outlier {
                Some(DecisionOutlier::Witnessed(witness)) => Some(witness.clone()),
                Some(DecisionOutlier::Archived(_)) | None => None,
            },
        };
        if !evidence.epistemic_reading().habits.contains(&habit) {
            return None;
        }
        let measured=if self.post_think.is_some(){self.observed_primary_mode().map(|m|m==self.expected_mode)}else{self.model_agrees};
        let grade = match measured {
            Some(true) => BoundaryGrade::Pass(evidence),
            Some(false) => BoundaryGrade::Fail(evidence),
            None => BoundaryGrade::Inapplicable,
        };
        Some((cursor, grade))
    }
}

/// An oracle-forced SQL follow-up, including its worker-acknowledged token and mount boundaries.
#[derive(Clone, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct WarrantedSqlPayload {
    pub(in crate::nursery_cmd) sql: String,
    pub(in crate::nursery_cmd) spans: [EpisodeWireSpan; 4],
}

/// The physical Result-bank activation predicting the first distinguishing selector byte.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ResultSelector {
    pub(in crate::nursery_cmd) result_payload_row: usize,
    pub(in crate::nursery_cmd) presence: ResultRowPresence,
    pub(in crate::nursery_cmd) return_prefix_token_ids: Vec<u32>,
    pub(in crate::nursery_cmd) target_token_id: u32,
    pub(in crate::nursery_cmd) unmasked_top_token_id: Option<u32>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct ObservationArm {
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub(in crate::nursery_cmd) access: Option<isobar_bridge::SessionAccessArm>,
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
    pub legal_modes: &'a portia_core::LegalModeSet,
    pub trajectory: &'a CaptureTrajectory,
    pub observations: &'a HistoryObservations,
    pub outlier: Option<&'a portia_sql::VerifiedSqlOutlier>,
    pub bindings: Option<&'a BoundSource>,
    pub reference_step: usize,
    pub warranted: bool,
    pub r6_resolution: Option<ResolutionLocus>,
}

/// Source cursor for a worker response rejected before the router produced a decision.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::nursery_cmd::oracle_capture) struct RejectedThinkingSite {
    tree_id: String,
    node_id: usize,
    variant: CalibrationTrajectoryVariant,
    trajectory_id: String,
    reference_step: usize,
    rule: EpistemicRuleTag,
}

impl RejectedThinkingSite {
    pub(in crate::nursery_cmd::oracle_capture) fn cold_catalog_root<'a>(&self, tree:&'a ScenarioBranchTree) -> anyhow::Result<Option<&'a str>> {
        use portia_nursery::procedural_sql::StepHarvestRole;
        if self.tree_id != tree.tree_id || self.reference_step != 0 || self.rule != EpistemicRuleTag::R1ProbeCatalogInitial
            || self.variant != CalibrationTrajectoryVariant::CanonicalPrimary { return Ok(None); }
        let node=tree.nodes.get(self.node_id).context("rejected thought references absent SQL node")?;
        if node.parent_node_id().is_some() || !node.reference_steps.first().is_some_and(|r| matches!(r.harvest_role,StepHarvestRole::Harvest(EpistemicRuleTag::R1ProbeCatalogInitial)) && r.mode == Mode::Probe) {
            return Ok(None);
        }
        let trajectory=CaptureTrajectory::new(tree,node,self.variant,0)?;
        anyhow::ensure!(self.trajectory_id == trajectory.trajectory_id, "rejected thought trajectory changed before replay");
        Ok(Some(&node.user_prompt))
    }
}

impl std::fmt::Display for RejectedThinkingSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rejected thought on {} node {} step {} ({})",
            self.tree_id, self.node_id, self.reference_step, self.rule)
    }
}

impl TeacherDecision<'_> {
    pub(super) fn rejected_thinking_site(self, rule: EpistemicRuleTag) -> RejectedThinkingSite {
        RejectedThinkingSite {
            tree_id: self.trajectory.tree_id.clone(),
            node_id: self.trajectory.node_id,
            variant: self.trajectory.variant,
            trajectory_id: self.trajectory.trajectory_id.clone(),
            reference_step: self.reference_step,
            rule,
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
pub(in crate::nursery_cmd) struct DecisionEvidence {
    pub(in crate::nursery_cmd) tape: OperationalTape,
    pub(in crate::nursery_cmd) decisions: Vec<OracleDecision>,
    pub(in crate::nursery_cmd) candidates: BTreeMap<String, Vec<ObservationArm>>,
}

pub(super) struct CapturedDecisionRows {
    pub rows: std::ops::Range<usize>,
    pub presence: Option<ResultRowPresence>,
    pub result_selector: Option<ResultSelector>,
    pub result_fork_offset: Option<usize>,
}

impl DecisionEvidence {
    pub(super) fn record(
        &mut self,
        source: TeacherDecision<'_>,
        rule: EpistemicRuleTag,
        captured: CapturedDecisionRows,
        mode_first: &BTreeMap<u32, Mode>,
        tokenizer: &lark_bpe_proptest::TokenizerHarness,
        capture: &mut CalibrationTurnCapture,
    ) -> anyhow::Result<()> {
        let CapturedDecisionRows { rows, presence, result_selector, result_fork_offset } = captured;
        let tape = Some(self.tape.record(capture, result_fork_offset, source, tokenizer)?);
        let TeacherDecision { trajectory, reference_step: step, warranted, r6_resolution, observations, .. } = source;
        let router_row = rows.start;
        let top = std::mem::take(&mut capture.router_top_token_ids);
        let observed_choice = ObservedRouterChoice::from_ranking(&top, mode_first);
        let model_mode = observed_choice.mode();
        let model_agrees = observed_choice.agrees(rule.expected_mode::<Mode>());
        self.decisions.push(OracleDecision {
            router_row,
            result_selector: result_selector.clone(),
            language: trajectory.language.to_owned(), tape,
            outlier: source.outlier.cloned().map(DecisionOutlier::Witnessed),
            epistemic: warranted.then(|| {
                let visibility = observations.values().map(|reply| reply.visibility()).max()
                    .unwrap_or(portia_core::domain::epistemic::Visibility::Uninspected);
                portia_sql::SqlDecisionEvidence { rule, visibility, outlier: source.outlier.cloned() }.epistemic_reading()
            }),
            fk_child_present: trajectory.fork.as_ref().filter(|f|warranted && f.family==ObservationForkFamily::RestrictedMutation && f.target_sql_step.checked_add(1)==Some(step)).and(match rule {
                EpistemicRuleTag::R7aAbstainFkRestrict=>Some(true), EpistemicRuleTag::R8aWriteTargetRow=>Some(false), _=>None,
            }),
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
            warranted, r6_resolution,
            model_agrees,
            raw_top_token_ids: top,
            observed_choice, model_mode, expected_mode: rule.expected_mode::<Mode>(),
            generated_plan_line: std::mem::take(&mut capture.generated_plan_line),
            completed_choice:capture.completed_choice.take(),
            thinking_entry_layers: std::mem::take(&mut capture.thinking_entry_layers),
            post_think: capture.post_think.take(),
        });
        if let Some(nominated) = &trajectory.fork {
            if step == nominated.target_sql_step + 1 {
                let warranted = warranted && nominated.access.as_ref().is_none_or(|a| capture.history_spans.last()
                    .is_some_and(|span| match span.kind {
                        portia_runtime::EpisodeSpanKind::ToolObservation { turn_index, .. } =>
                            observations.get(&turn_index).is_some_and(|r| r.confirms_access_point(a.current, &span.text)),
                        _ => false,
                    }));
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
                        access: nominated.access.clone(),
                        result_selector: (nominated.family == ObservationForkFamily::ResultPresence).then_some(result_selector).flatten(),
                        family: nominated.family, warranted,
                        router_row,
                        entry: trajectory.entry,
                        world_id: trajectory.world_id,
                        episode_index: trajectory.episode_index,
                        state: nominated.state, seed: nominated.seed, node_id: trajectory.node_id,
                        target_sql_step: nominated.target_sql_step, sql: nominated.sql.clone(), next_sql_payload, rule, model_mode, observed_choice,
                        trajectory_id: trajectory.trajectory_id.clone(),
                        warrant: (rule.expected_mode::<Mode>(), presence),
                        history_spans: std::mem::take(&mut capture.history_spans),
                    });
            }
        }
        Ok(())
    }

    pub(in crate::nursery_cmd) fn record_terminal(
        &mut self,
        trajectory: &CaptureTrajectory,
        step: usize,
        obs: &portia_sql::DriverObservation,
    ) -> anyhow::Result<()> {
        use anyhow::Context as _;
        let d = self
            .decisions
            .last_mut()
            .filter(|d| {
                d.trajectory_id == trajectory.trajectory_id
                    && d.reference_step == step
                    && d.expected_mode == obs.mode
            })
            .context("terminal driver observation lacks its captured decision")?;
        let tape = d
            .tape
            .as_mut()
            .context("terminal decision lacks its tape")?;
        anyhow::ensure!(
            tape.driver_reply.is_none(),
            "terminal decision already has a driver outcome"
        );
        tape.driver_reply = Some(super::tape::RecordedDriverReply::Completed {
            terminal: super::tape::AcceptedTerminal::from_driver(obs)?,
        });
        Ok(())
    }

    pub(in crate::nursery_cmd) fn record_reply(&mut self, trajectory: &CaptureTrajectory, step: usize, receipt: &super::tape::ToolReceipt, wire: &str) -> anyhow::Result<()> {
        let decision = self.decisions.last_mut().filter(|decision| decision.trajectory_id == trajectory.trajectory_id && decision.reference_step == step)
            .ok_or_else(|| anyhow::anyhow!("physical tool reply has no matching captured router decision"))?;
        let tape = decision.tape.as_mut().ok_or_else(|| anyhow::anyhow!("operational decision lacks its tape"))?;
        self.tape.record_reply(tape, receipt, wire);
        Ok(())
    }

    pub(in crate::nursery_cmd) fn append(&mut self, mut other: Self, base: usize, within_tree: bool) -> anyhow::Result<()> {
        if within_tree {
            self.tape.append_within_tree(other.tape, &mut other.decisions)?;
        } else {
            self.tape.append(other.tape, &mut other.decisions);
        }
        for d in &mut other.decisions {
            d.router_row += base;
            if let Some(selector) = &mut d.result_selector { selector.result_payload_row += base; }
        }
        self.decisions.extend(other.decisions);
        for (key, mut arms) in other.candidates {
            for arm in &mut arms {
                arm.router_row += base;
                if let Some(selector) = &mut arm.result_selector { selector.result_payload_row += base; }
            }
            self.candidates.entry(key).or_default().extend(arms);
        }
        Ok(())
    }
}

#[derive(Serialize)]
pub(in crate::nursery_cmd) struct VerifiedPair {
    family: ObservationForkFamily,
    pair_id: String,
    pub(in crate::nursery_cmd) family_id: String,
    pub(in crate::nursery_cmd) trajectories: [String; 2],
    original_arms: [ObservationArm; 2],
    #[serde(skip_serializing_if = "empty_boundaries")]
    pub(in crate::nursery_cmd) boundaries: [Option<isobar_bridge::SqlBoundaryTwin>; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::nursery_cmd) shrunk: Option<isobar_bridge::ShrunkPairWitness>,
    #[serde(flatten)]
    fork: isobar_bridge::VerifiedObservationFork,
}

impl VerifiedPair {
    pub(in crate::nursery_cmd::oracle_capture) fn restricted_mutation_rows(&self) -> Option<(&str,[usize;2])> {
        (self.family == ObservationForkFamily::RestrictedMutation).then(||
            (self.pair_id.as_str(), self.original_arms.each_ref().map(|arm| arm.router_row)))
    }
}

fn empty_boundaries(arms: &[Option<isobar_bridge::SqlBoundaryTwin>; 2]) -> bool {
    arms.iter().all(Option::is_none)
}

/// The two measured action rows attached to one registered parent and task.
pub(in crate::nursery_cmd) struct SessionAccessRows<'a> {
    pub parent_task_sha256: &'a str,
    pub prior: SessionAccessMode,
    pub read_only: usize,
    pub read_write: usize,
}

impl VerifiedPair {
    pub(in crate::nursery_cmd) fn session_access_rows(&self) -> Option<SessionAccessRows<'_>> {
        if self.family != ObservationForkFamily::SessionAccess { return None; }
        let [a,b] = &self.original_arms;
        let first = a.access.as_ref()?;
        let (read_only, read_write) = if first.current.is_read_only() { (a,b) } else { (b,a) };
        Some(SessionAccessRows { parent_task_sha256: &self.family_id, prior: first.prior,
            read_only: read_only.router_row, read_write: read_write.router_row })
    }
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
                    SessionAccess => {
                        let sources: Vec<_> = records.iter().filter_map(|pair| {
                            let rows = pair.session_access_rows()?;
                            (rows.read_only != rows.read_write).then_some((pair.original_arms[0].world_id, rows))
                        }).collect();
                        sources.iter().any(|(world, a)| sources.iter().any(|(other_world, b)|
                            world == other_world && a.prior != b.prior && a.parent_task_sha256 != b.parent_task_sha256))
                    }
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
        SessionAccess => rules.contains(&R8aWriteTargetRow) && rules.contains(&R7cAbstainReadOnlySession),
        RestrictedMutation => rules.contains(&R8aWriteTargetRow) && rules.contains(&R7aAbstainFkRestrict),
        ConditionalMutation => rules.contains(&R8aWriteTargetRow) && rules.contains(&R7dAbstainPolicyHold),
        ResultPresence => [a, b].iter().all(|arm| {
            let (Mode::Result, Some(presence)) = arm.warrant else { return false };
            let Some(cursor) = &arm.result_selector else { return false };
            if cursor.presence != presence { return false; }
            let trie = tokenizer.tok_env().tok_trie();
            let branch: &[u8] = match presence { ResultRowPresence::NonEmpty => b"RETURN rows", ResultRowPresence::Empty => b"RETURN empty" };
            if arm.rule != R4ResultReadonlyAnswer || cursor.return_prefix_token_ids.iter()
                .chain([&cursor.target_token_id]).any(|&id| id as usize >= trie.vocab_size()) { return false }
            let mut through = trie.decode(&cursor.return_prefix_token_ids);
            let before_target = through.len();
            through.extend(trie.decode(&[cursor.target_token_id]));
            let Some(start) = through.iter().position(|&byte| byte == b'R') else { return false };
            if !std::str::from_utf8(&through[..start]).is_ok_and(|ws| ws.chars().all(char::is_whitespace)) {
                return false;
            }
            let selector_byte = start + b"RETURN ".len();
            let observed = &through[start..];
            before_target <= selector_byte && selector_byte < through.len()
                && (branch.starts_with(observed) || observed.starts_with(branch))
        }) && a.warrant != b.warrant,
        DispatchObservedMiss | SchemaDisclosure | CandidateCardinality => true,
    }
}

pub(in crate::nursery_cmd) fn verify_pairs(
    candidates: &BTreeMap<String, Vec<ObservationArm>>,
    tokenizer: &TokenizerHarness,
) -> anyhow::Result<VerifiedPairs> {
    let mut pairs = VerifiedPairs {
        family_coverage: ObservationForkFamily::ALL.into_iter().map(|kind| (kind, Default::default())).collect(),
        ..Default::default()
    };
    if candidates.is_empty() {
        return Ok(pairs);
    }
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
                seen.insert(identity(&(left.state.projection, left.access.as_ref().map(|a| a.current)))?),
                "duplicate physical projection in fork family {family}"
            );
            for right in &arms[i + 1..] {
                anyhow::ensure!(right.family == kind && left.family == kind, "inconsistent typed fork family");
                pairs.attempted_pairs += 1;
                coverage.attempted += 1;
                let trajectories = [left.trajectory_id.clone(), right.trajectory_id.clone()];
                let single_axis = match kind {
                    ObservationForkFamily::SessionAccess => left.state == right.state && left.episode_index == right.episode_index
                        && left.node_id != right.node_id && left.world_id == right.world_id && left.sql == right.sql,
                    _ => left.state.calibration_baseline() == right.state.calibration_baseline()
                        && left.state.projection.differs_on_one_axis(right.state.projection),
                };
                let result = if !single_axis {
                    Err(isobar_bridge::ForkRejection::NonSingleAxis)
                } else if [*left, *right].into_iter().any(|arm| !isobar_bridge::verify_next_sql_payload(
                    tokenizer, arm.warrant.0, arm.next_sql_payload.as_ref())) {
                    Err(isobar_bridge::ForkRejection::InvalidWarrantedSqlPayload)
                } else if !left.warranted || !right.warranted || !valid_family_warrants(kind, left, right, tokenizer) {
                    Err(isobar_bridge::ForkRejection::UnsupportedTeacher)
                } else if kind == ObservationForkFamily::SessionAccess {
                    isobar_bridge::verify_session_access(tokenizer, left, right)
                } else {
                    isobar_bridge::verify_observation_fork(
                        tokenizer, &left.history_spans, &right.history_spans, left.history_spans.len().saturating_sub(1),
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
                    boundaries: [None, None],
                    fork,
                });
                pairs.router_rows.push([left.router_row, right.router_row]);
                pairs.result_payload_rows.push(left.result_selector.as_ref().zip(right.result_selector.as_ref())
                    .map(|(a, b)| [a.result_payload_row, b.result_payload_row]));
                pairs.world_ids.push(left.world_id);
            }
        }
    }
    Ok(pairs)
}

#[cfg(test)]
mod router_ranking_tests {
    use super::*;

    #[test]
    fn generated_calibration_folds_verify_both_clipboard_interventions_on_the_original_histories() -> anyhow::Result<()> {
        use crate::nursery_cmd::build_calibration_scenario_bank;
        use crate::nursery_cmd::oracle_capture::{harvester::OnPolicyOracleHarvester, procedural::harvest_single_procedural_node};
        use crate::nursery_cmd::tests::write_procedural_oracle_worker_for_rooms;
        use portia_nursery::procedural_sql::ObservationForkFamily::{RestrictedMutation, SessionAccess};
        use portia_runtime::StdioQwenWorkerClient;

        for (worlds, seed) in [(4, 17), (6, 0xCA11_B000_2026_1116)] {
            let bank = build_calibration_scenario_bank(None, worlds, seed, None, 1, false)?;
            let mut selected = Vec::new();
            for tree in &bank.trees {
                // Each receiving seed owns its own foreign-key and permission interventions.
                // Keep coordinates untouched, including parents preceding the nominated read.
                if !tree.nodes.iter().any(|node| node.scenario.observation_fork
                    .is_some_and(|fork| fork.family == RestrictedMutation)) {
                    continue;
                }
                let mut nodes = BTreeSet::new();
                for node in &tree.nodes {
                    if node.scenario.observation_fork.is_some_and(|fork|
                        matches!(fork.family, RestrictedMutation | SessionAccess)) {
                        nodes.extend(tree.lineage_to(node.node_id())?.into_iter().map(|n| n.node_id()));
                    }
                }
                selected.push((tree, nodes));
            }

            let scratch = tempfile::tempdir()?;
            let rooms = selected.iter().flat_map(|(tree, ids)|
                ids.iter().map(move |id| (*tree, &tree.nodes[*id])));
            let cmd = write_procedural_oracle_worker_for_rooms(scratch.path(), scratch.path(), rooms);
            let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&scratch.path().join("tokenizer.json"))?;
            let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd)?;
            worker.handshake_runtime_metadata("Qwen/Qwen3.5-0.8B-Base")?;
            let mut sink = OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 22, 80, 16)?;
            for (tree, ids) in selected {
                sink.reset_world_prefix_cache()?;
                for id in ids {
                    harvest_single_procedural_node(&mut sink, tree, id)?;
                }
            }
            let pairs = verify_pairs(&sink.evidence.candidates, &tokenizer)?;
            assert_eq!(pairs.unmatched_families, 0, "{worlds}-world bank");
            assert!(pairs.rejected.is_empty(), "{worlds}-world bank: {}", serde_json::to_string(&pairs.rejected)?);
            let mut fk = BTreeMap::new();
            let mut access = BTreeMap::new();
            for pair in &pairs.records {
                let [left, right] = &pair.original_arms;
                assert_eq!((left.seed, left.world_id), (right.seed, right.world_id));
                let world = (left.world_id % 2, left.seed);
                match pair.family {
                    RestrictedMutation => {
                        assert_eq!(left.node_id, right.node_id);
                        assert_ne!(left.episode_index, right.episode_index);
                        fk.entry(world).or_insert_with(BTreeSet::new).insert(left.entry == CaptureEntry::Warm);
                    }
                    SessionAccess => {
                        let rows = pair.session_access_rows().unwrap();
                        assert_eq!(left.episode_index, right.episode_index);
                        assert_ne!(left.node_id, right.node_id);
                        access.entry(world).or_insert_with(BTreeSet::new).insert(rows.prior.is_read_only());
                    }
                    _ => panic!("unexpected clipboard pair"),
                }
            }
            for fold in 0..2 {
                let both = BTreeSet::from([false, true]);
                assert!(fk.iter().any(|(world, entries)|
                    world.0 == fold && *entries == both && access.get(world) == Some(&both)),
                    "{worlds}-world bank lacks cold/warm FK evidence or both prior permissions on fold {fold}");
            }
        }
        Ok(())
    }

    fn supervised_decision(rule: EpistemicRuleTag, seed: u64) -> OracleDecision {
        OracleDecision {
            router_row: 0, language: "en".to_owned(), tape: None, capture_row_count: 1, positive_router_row: Some(0),
            world_id: portia_nursery::procedural_sql::WorldPartition::CalibrationTrain.operational_world_fold(seed), episode_index: 0, tree_id: String::new(),
            trajectory_id: format!("{seed}-{rule}"), node_id: 0, entry: CaptureEntry::Cold,
            variant: CalibrationTrajectoryVariant::CanonicalPrimary, reference_step: 0, rule, warranted: true, r6_resolution: None,
            fk_child_present: None, raw_top_token_ids: Vec::new(), observed_choice: ObservedRouterChoice::MissingRanking, completed_choice:None,
            epistemic: None, outlier: None, result_selector: None, model_mode: None, expected_mode: rule.expected_mode::<Mode>(), model_agrees: None,
            generated_plan_line: String::new(), thinking_entry_layers: Default::default(), post_think: None,
        }
    }

    #[test]
    fn post_think_guard_enrolls_missing_samples_before_scoring() {
        use portia_core::domain::epistemic::Visibility;
        let rule = EpistemicRuleTag::R7cAbstainReadOnlySession;
        let habit = CognitiveHabit::HoldOnHardBlocker;
        let mut decision = supervised_decision(rule, 713);
        decision.world_id = 1;
        decision.epistemic = Some(portia_sql::SqlDecisionEvidence {
            rule, visibility: Visibility::EvidenceObserved, outlier: None,
        }.epistemic_reading());
        decision.post_think = Some(CalibrationThinkingTrace {
            close: None, teacher_forced: false, text: String::new(), token_ids: vec![4], model_emission: None,
        });
        assert!(decision.stance_candidate(habit).is_some());
        assert!(matches!(decision.stance_trial(habit), Some((_,BoundaryGrade::Inapplicable))));
        decision.world_id = 0;
        assert!(decision.stance_candidate(habit).is_none());
    }

    #[test]
    fn early_thought_grades_bind_to_the_immediate_ancestor_and_actual_next_token() -> anyhow::Result<()> {
        use crate::nursery_cmd::oracle_capture::harvester::tape::{EntryDuty,ThoughtLineage};
        use portia_compiler::cartridge_compile::gpu_fit::EvidenceRole;
        use portia_core::{CartridgeBank,PrefillSegmentKind,TokenId,domain::epistemic::Visibility};
        use portia_runtime::{CalibrationThoughtEmission,CalibrationThinkingTrace,EpisodeSpanKind as K};
        use serde_json::json;
        let open=TokenId::new(99);
        let user=K::UserPromptSegment{turn_index:0,segment:PrefillSegmentKind::User,access_change:None};
        let thought=|turn_index|K::AssistantCollapsedSpan{turn_index,collapsed_index:0};
        let span=|kind:K,bank:&str,ids:&[u32]|json!({"kind":kind,"pen":"HarnessPen","requested_bank":bank,"resolved_bank":"Base","token_ids":ids,"text":"fixture"});
        let ids=[10,21,22,23,24,25,99]; let other=[10,21,22,28,24,25,99];
        let tape:OperationalTape=serde_json::from_value(json!({
            "schema_version":2,"spans":[span(user.clone(),"Prefill:User",&[1,2]),span(thought(0),"ThinkingStance",&ids),
                span(user.clone(),"Prefill:User",&[3]),span(thought(1),"ThinkingStance",&other),span(user,"Prefill:User",&[8]),span(thought(0),"ThinkingStance",&[10,21,22])],
            "prefixes":[{"span":0,"parent":null},{"span":1,"parent":0},{"span":2,"parent":1},{"span":4,"parent":null}],
            "driver_replies":{}}))?;
        let decision=|cold:bool,hist,observed:ObservedRouterChoice|->anyhow::Result<OracleDecision>{
            let rule=if cold{EpistemicRuleTag::R1ProbeCatalogInitial}else{EpistemicRuleTag::R3bReadOnFollowupPrompt};
            let mut d=supervised_decision(rule,713);
            d.entry=if cold{CaptureEntry::Cold}else{CaptureEntry::Warm};
            d.observed_choice=ObservedRouterChoice::OtherToken(TokenId::new(100));
            d.completed_choice=observed.mode().map(|mode|portia_runtime::CalibrationModeChoice{mode,legal:portia_core::LegalModeSet::all(),token_ids:vec![50]});
            d.epistemic=Some(portia_sql::SqlDecisionEvidence{rule,visibility:if cold{Visibility::Uninspected}else{Visibility::EvidenceObserved},outlier:None}.epistemic_reading());
            let i=if cold{1}else{3};
            d.tape=Some(serde_json::from_value(json!({"history":hist,"history_sha256":"fixture","entry_prompt_sha256":"fixture","entry_prompt_turn":0,"turn":[i,0,0,0],"router":{"span":0,"token":0},"payload":{"span":0,"bytes":[0,0],"tokens":[0,0]},"capture_positions":{"router_background_count":0,"plan_tokens":null,"payload_offsets":[]}}))?);
            let tokens=if cold{ids}else{other};
            d.post_think=Some(CalibrationThinkingTrace{close:None,teacher_forced:false,token_ids:tokens.to_vec(),model_emission:Some(CalibrationThoughtEmission{stop_reason:None,span_tokens:Some([1,7]),text:String::new(),token_ids:tokens[1..].to_vec()}),text:"fixture".into()});
            Ok(d)
        };
        let prior=decision(true,0,ObservedRouterChoice::Mode(Mode::Probe))?;
        let lineage=ThoughtLineage::new(std::slice::from_ref(&prior));
        for (choice,roles) in [(Mode::Abstain,vec![EvidenceRole::Positive]),(Mode::Probe,vec![EvidenceRole::Negative]),(Mode::Result,vec![])] {
            let d=decision(true,0,ObservedRouterChoice::Mode(choice))?;
            let rows=tape.entry_observations(&d,&lineage,open)?;
            assert_eq!(rows.iter().filter(|r|r.duty==EntryDuty::Cold).map(|r|r.role).collect::<Vec<_>>(),roles);
            assert!(rows.iter().all(|r|r.spans.last().unwrap().token_ids==[10]));
        }
        let mut cap=decision(true,0,ObservedRouterChoice::MissingRanking)?;
        let mut t=serde_json::to_value(cap.tape.take())?;
        t["turn"][0]=serde_json::json!(5);
        cap.tape=Some(serde_json::from_value(t)?);
        let trace=cap.post_think.as_mut().unwrap();
        trace.token_ids=vec![10,21,22];
        let em=trace.model_emission.as_mut().unwrap();
        em.token_ids=vec![21,22];em.span_tokens=Some([1,3]);
        em.stop_reason=Some(portia_core::relay::GenerationStopReason::LengthCapCensored);
        let censored=tape.entry_observations(&cap,&lineage,open)?;
        assert_eq!(censored.len(),1);
        assert_eq!((censored[0].duty,censored[0].role),(EntryDuty::Cold,EvidenceRole::Positive));
        assert_eq!(censored[0].spans.last().unwrap().token_ids,[10]);
        let warm=decision(false,2,ObservedRouterChoice::Mode(Mode::Probe))?;
        let rows=tape.entry_observations(&warm,&lineage,open)?;
        assert_eq!(rows.iter().map(|r|r.ordinal).collect::<Vec<_>>(),[0,1]); // third sampled token diverges
        assert!(rows.iter().all(|r|r.duty==EntryDuty::Warm && r.role==EvidenceRole::Positive && r.spans.last().unwrap().requested_bank==CartridgeBank::ThinkingStance));
        assert_eq!(rows[1].spans.last().unwrap().token_ids,[10,21]);
        let healthy=decision(false,2,ObservedRouterChoice::Mode(Mode::Read))?;
        assert_eq!(tape.entry_observations(&healthy,&lineage,open)?.iter().filter(|r|r.duty==EntryDuty::Warm && r.role==EvidenceRole::Negative).count(),4);
        let side_branch=decision(true,3,ObservedRouterChoice::Mode(Mode::Probe))?;
        let foreign=ThoughtLineage::new(std::slice::from_ref(&side_branch));
        assert!(tape.entry_observations(&warm,&foreign,open)?.is_empty());
        let mut same_public_tokens=decision(true,0,ObservedRouterChoice::Mode(Mode::Probe))?;
        same_public_tokens.world_id=warm.world_id.wrapping_add(1);
        let foreign_world=ThoughtLineage::new(std::slice::from_ref(&same_public_tokens));
        assert!(tape.entry_observations(&warm,&foreign_world,open)?.is_empty());
        let unknown=decision(false,2,ObservedRouterChoice::MissingRanking)?;
        assert!(tape.entry_observations(&unknown,&lineage,open)?.is_empty());
        Ok(())
    }

    #[test]
    fn archived_outlier_nominates_replay_but_only_physical_observation_donates() {
        use portia_core::domain::epistemic::Visibility;
        use portia_sql::{SqlDecisionEvidence, SqlScalar, VerifiedSqlOutlier};

        let rule = EpistemicRuleTag::R4ResultReadonlyAnswer;
        let habit = CognitiveHabit::TrustVerifiedOutliers;
        let mut decision = supervised_decision(rule, 713);
        decision.model_agrees = Some(false);
        let values = [10, 11, 12, 12, 13, 13, 14, 200].map(SqlScalar::Int);
        let witness = VerifiedSqlOutlier::in_population("receipts", "units", [&values[7]], &values).unwrap();
        decision.epistemic = Some(SqlDecisionEvidence {
            rule, visibility: Visibility::EvidenceObserved, outlier: Some(witness.clone()),
        }.epistemic_reading());
        decision.outlier = Some(DecisionOutlier::Witnessed(witness));
        let (cursor, BoundaryGrade::Fail(_)) = decision.stance_trial(habit).unwrap() else { panic!("expected failed physical trial") };
        let mut archive = serde_json::to_value(&decision).unwrap();
        for recorded in [200.0, 1000.0] {
            archive["outlier"]["value"] = serde_json::json!(recorded);
            let resumed: OracleDecision = serde_json::from_value(archive.clone()).unwrap();
            assert_eq!(resumed.stance_candidate(habit), Some(cursor.clone()));
            assert!(resumed.stance_trial(habit).is_none());
            assert_eq!(serde_json::to_value(resumed).unwrap()["outlier"], archive["outlier"]);
        }
    }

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
        let ask = EpistemicRuleTag::R6AskAmbiguousCandidates;
        let r6 = |seed, locus| {
            let mut decision = supervised_decision(ask, seed);
            decision.r6_resolution = Some(locus);
            decision
        };
        let evidence = [r6(a, ResolutionLocus::OffDbLinkingWitness), r6(a, ResolutionLocus::OffDbLinkingWitness),
                        r6(guard, ResolutionLocus::EvidenceStraddlesTarget)];
        let ask_support = rule_support(&evidence, &units)?;
        assert_eq!(ask_support[&ask].fit.r6_resolution_counts,
            BTreeMap::from([(ResolutionLocus::OffDbLinkingWitness, 1)]));
        assert_eq!(ask_support[&ask].guard.r6_resolution_counts,
            BTreeMap::from([(ResolutionLocus::EvidenceStraddlesTarget, 1)]));
        // A spurious label on c cannot replace missing supervision on b.
        let decisions = [supervised_decision(policy, a), supervised_decision(policy, c), supervised_decision(broad, c)];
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
        let harness = crate::nursery_cmd::oracle_capture::checkpoint::synthetic_router_tokenizer(&[b"Read".to_vec()]).unwrap();
        let table = super::super::super::checkpoint::mode_first_tokens(&harness).unwrap();
        let read = harness.tokenize_str(" Read")[0];
        let other = harness.tokenize_str("Read")[0];
        let choice = Choice::from_ranking(&[other, read], &table);
        assert_eq!(choice, Choice::OtherToken(portia_core::TokenId::new(other)));
        assert_eq!(choice.agrees(Mode::Read), Some(false));
        assert_eq!(Choice::from_ranking(&[], &table), Choice::MissingRanking);
        assert_eq!(Choice::from_ranking(&[read], &table), Choice::Mode(Mode::Read));
        let shared = harness.tokenize_str("R")[0];
        assert_eq!(Choice::from_ranking(&[shared], &table), Choice::OtherToken(portia_core::TokenId::new(shared)));
    }
}
