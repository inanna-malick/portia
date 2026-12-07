//! Unified procedural counterfactual branching scenario-tree evaluator (`portia-lab nursery`),
//! `--synth-user luna | openai` natural-language intent rewriter, parallel `--jobs` BFS frontier
//! scheduler, shadow-SQLite node grading, and retained [`ForensicFailurePacket`] diagnostics.

pub mod bank_io;
pub mod forensics;
pub mod luna_rewriter;
mod markdown_appendix;
pub(crate) mod node_runner;
pub mod playtest;
pub use node_runner::rollout::{RecordedSqlRoom, RecordedSqlSource};
mod progress;
pub(in crate::nursery_cmd) mod scheduler;
pub mod diagnosis;
pub use diagnosis::{
    diagnose_failures_from_report, ClaimCDiagnosis, ClaimCDiagnosisReport,
    ClaimCDiagnosisSummary, ClaimCFaultClass, DiagnosedRoomEntry, FreshBaseControlOutcome,
    InterventionTrialOutcome,
};
#[cfg(any(test, feature = "test-support"))]
pub use diagnosis::diagnose_failures_from_report_with_worker;
mod shrink;
pub use shrink::{shrink_failures, BoundaryTwinShrinkReport, CandidateEvaluation, CandidateGrade, ShrinkTargetOutcome, ShrinkTargetReport};
#[cfg(any(test, feature = "test-support"))]
pub use shrink::shrink_failures_with_worker;
mod scoreboard;
pub(crate) mod twinned_bank;
pub(crate) mod regrade;
pub(crate) use regrade::regrade_report;
mod rubric;
pub use rubric::spec_defect;
pub use rubric::{RubricGradeOutcome, RubricRecord};
pub(crate) use markdown_appendix::render_archived_appendix;
pub use scoreboard::{CompletionScore, StructuralScores};

pub use self::bank_io::{
    build_act_trees_for_filter, build_act_trees_for_filter_and_channel,
    build_calibration_scenario_bank, build_calibration_scenario_bank_for_channel,
    build_eval_scenario_bank, build_eval_scenario_bank_for_channel, load_scenario_bank_json,
    regrade_report_with_bank, save_verified_scenario_bank_json, select_stratified_canary_trees,
    verify_scenario_bank_sqlite_h0, CanaryBankSliceSpec, NurseryScenarioBankJson, ScenarioPromptSurface, StoredPromptSurface,
    BankTreeInventory, ScenarioBankIdentity, NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
pub use self::forensics::{
    head_tail_preview, AbortKind, AncestorWaveSummary, ForensicFailurePacket, ForensicTurnRecord,
    MidTurnAbortDiagnostic, MAX_ABORT_PREVIEW_CHARS,
};
pub use self::luna_rewriter::{
    diagnose_failed_scenario_packet, rewrite_scenario_branch_tree, rewrite_single_scenario_node,
    validate_rewritten_utterance, SharedRewriteTransport,
};
pub use self::playtest::{
    init_playtest_session, step_playtest_session, step_playtest_session_with_options,
    PlaytestInitConfig, PlaytestPayload,
};
pub use self::scheduler::run_procedural_nursery_tree_sweep;
pub(crate) use self::scheduler::run_procedural_nursery_tree_sweep_with_trace_preflight;

use crate::nursery_cmd::NurseryActFilter;
use crate::synth_user::OpenAiCoronerDiagnosis;
use anyhow::{Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::domain::BiasedScaleBand;
use portia_core::CartridgeRequestSpec;
use portia_nursery::procedural_sql::{
    EntityNameStyle, EvalDifficultyTier, InteractionChannel, NurseryAct, NurseryDialect, ScenarioLanguage, ScenarioOutcomeStatus, SchemaArchetype,
    SubagentBriefStyle, XHardFlavor,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Default deterministic seed for `HeldOutEval` branching scenario-tree sweeps.
pub const DEFAULT_NURSERY_TREE_SEED: u64 = 0xE7A1_2026_1116;

/// Default per-node turn budget (automatically widened to `table_count + 8` on wide schemas).
pub const DEFAULT_NURSERY_NODE_MAX_TURNS: usize = 16;

/// Default multi-turn tree depth when `--branch-factor 3` is active (`1 + 3 + 9 + 27 = 40`..`121` nodes/episode).
pub const DEFAULT_NURSERY_TREE_DEPTH: usize = 4;

/// Phase budgets for a live SQL rollout, independent of its cartridge compilation mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum NurseryDecodePreset {
    #[default]
    Release,
    WindTunnelRapid,
}

impl NurseryDecodePreset {
    pub fn policy(self) -> portia_runtime::TurnDecodePolicy {
        match self {
            Self::Release => portia_runtime::TurnDecodePolicy::default(),
            Self::WindTunnelRapid => portia_runtime::TurnDecodePolicy::WIND_TUNNEL_RAPID,
        }
    }
}

/// Configuration for [`run_procedural_nursery_tree_sweep`].
#[derive(Debug, Clone)]
pub struct ProceduralTreeRunConfig {
    pub dialect: NurseryDialect,
    pub record_calibration_rollout: bool,
    pub model: String,
    pub cartridge: CartridgeRequestSpec,
    pub worker_endpoint: portia_core::WorkerEndpointSpec,
    pub launch_options: WorkerLaunchOptions,
    pub seed: u64,
    pub channel: InteractionChannel,
    pub scale_band: Option<BiasedScaleBand>,
    pub act_filter: Option<NurseryActFilter>,
    pub loaded_bank: Option<NurseryScenarioBankJson>,
    pub load_bank_path: Option<PathBuf>,
    /// Bound by the scheduler when it resolves the effective bank.
    pub review_bank_sha256: Option<String>,
    pub episodes: usize,
    pub only_episode: Option<usize>,
    pub only_node: Option<usize>,
    pub difficulty_tiers: Vec<EvalDifficultyTier>,
    pub branch_factor: usize,
    pub max_depth: usize,
    pub beam_width: Option<usize>,
    pub canary_gate_mode: super::canary_gate::CanaryGateMode,
    pub max_total_nodes: usize,
    pub max_turns: usize,
    pub decode_preset: NurseryDecodePreset,
    /// Optional complete policy for API callers measuring controlled decodes.
    pub decode_policy_override: Option<portia_runtime::TurnDecodePolicy>,
    pub thinking_budget_policy: Option<portia_runtime::ThinkingBudgetPolicy>,
    pub jobs: Option<usize>,
    pub worker_sharing: crate::WorkerSharing,
    pub max_batch_size: Option<usize>,
    pub self_check: bool,
    pub structural_only: bool,
    pub blind_schema: bool,
    pub entity_names: EntityNameStyle,
    pub rewriter: Option<SharedRewriteTransport>,
    pub luna_concurrency: usize,
    pub run_coroner: bool,
    pub diagnose_failures: bool,
    pub failures_jsonl: Option<PathBuf>,
    /// Explicit destination for live SQL wave snapshots, independent of report output.
    pub progress_file: Option<PathBuf>,
}

impl ProceduralTreeRunConfig {
    pub fn decode_policy(&self) -> portia_runtime::TurnDecodePolicy {
        let mut policy = self.decode_policy_override.unwrap_or_else(|| self.decode_preset.policy());
        if let Some(override_policy) = self.thinking_budget_policy {
            policy.thinking_budget_policy = override_policy;
        }
        policy
    }
}

impl Default for ProceduralTreeRunConfig {
    fn default() -> Self {
        Self {
            dialect: NurseryDialect::default(),
            record_calibration_rollout: false,
            model: "Qwen/Qwen3.5-0.8B-Base".to_string(),
            cartridge: CartridgeRequestSpec::AutoDefaultForModel,
            worker_endpoint: Default::default(),
            launch_options: WorkerLaunchOptions {
                model_family: None,
                allow_cartridge_model_mismatch: false,
                trace_jsonl: None,
            },
            seed: DEFAULT_NURSERY_TREE_SEED,
            channel: InteractionChannel::HumanColleague,
            scale_band: None,
            act_filter: None,
            loaded_bank: None,
            load_bank_path: None,
            review_bank_sha256: None,
            episodes: 8,
            only_episode: None,
            only_node: None,
            difficulty_tiers: Vec::new(),
            branch_factor: 3,
            max_depth: DEFAULT_NURSERY_TREE_DEPTH,
            beam_width: None,
            canary_gate_mode: Default::default(),
            max_total_nodes: 750,
            max_turns: DEFAULT_NURSERY_NODE_MAX_TURNS,
            decode_preset: NurseryDecodePreset::default(),
            decode_policy_override: None,
            thinking_budget_policy: None,
            jobs: None,
            worker_sharing: crate::WorkerSharing::default(),
            max_batch_size: None,
            self_check: false,
            structural_only: false,
            blind_schema: false,
            entity_names: EntityNameStyle::RealisticCorporate,
            rewriter: None,
            luna_concurrency: 8,
            run_coroner: false,
            diagnose_failures: false,
            failures_jsonl: None,
            progress_file: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineageContinuity {
    Unbroken,
    CheckpointRescued,
    LiveAfterAncestorRescue,
    ConditionalAfterRejectedAsk,
    /// The physical parent was usable, but its reviewed or pending verdict does not earn pass credit.
    ConditionalAfterAncestorVerdict,
    BrokenAncestor,
}
impl LineageContinuity {
    fn from_entry(checkpoint: bool, unbroken: bool) -> Self {
        if checkpoint {
            Self::CheckpointRescued
        } else if unbroken {
            Self::Unbroken
        } else {
            Self::LiveAfterAncestorRescue
        }
    }
    pub fn unbroken(self) -> bool {
        self == Self::Unbroken
    }
}

/// Top-level 3-Act Roguelite curriculum tier (`early_game`, `main_game`, `xhard`) for report buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurseryActTier {
    EarlyGame,
    MainGame,
    XHard,
}

impl From<NurseryAct> for NurseryActTier {
    fn from(act: NurseryAct) -> Self {
        match act {
            NurseryAct::EarlyGame => Self::EarlyGame,
            NurseryAct::MainGame => Self::MainGame,
            NurseryAct::XHard(_) => Self::XHard,
        }
    }
}

impl NurseryActTier {
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::EarlyGame => "Early Game (`early_game`)",
            Self::MainGame => "Main Game (`main_game`)",
            Self::XHard => "X-Hard (`xhard`)",
        }
    }
}

/// Pass/total, colleague satisfaction ("Fully Happy Colleague %"), three-tier (`Perfect` vs.
/// `Cleared` vs. `Failed`), and unbroken-run survival summary for an overall or stratified bucket.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BucketStats {
    /// Acknowledged forced Post closures, including incomplete turns, by room verdict.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub thinking_budget_forced_turns_by_verdict: BTreeMap<String, usize>,
    pub nodes: usize,
    #[serde(default)]
    pub ungraded: usize,
    #[serde(default)]
    pub flagged_spec_defects: usize,
    #[serde(default)]
    pub needs_review: usize,
    pub passed: usize,
    #[serde(default)]
    pub colleague_satisfied: usize,
    #[serde(default)]
    pub perfect: usize,
    #[serde(default)]
    pub cleared: usize,
    #[serde(default)]
    pub unbroken_passed: usize,
    /// Historical fraction among graded nodes. Pending rooms are included in `nodes`.
    pub pass_rate: f64,
    #[serde(default)]
    pub colleague_satisfied_rate: f64,
    #[serde(default)]
    pub perfect_rate: f64,
    #[serde(default)]
    pub unbroken_pass_rate: f64,
}

impl BucketStats {
    fn record_receipt(&mut self, rec: &ScenarioNodeReceipt, happy: bool) {
        self.record_verdict_with_colleague(&rec.verdict, happy, rec.lineage);
        let forced = super::canary_gate::thinking_budget_forced_turns(rec);
        if forced > 0 {
            *self.thinking_budget_forced_turns_by_verdict.entry(rec.verdict.tier_slug().into()).or_default() += forced;
        }
        self.flagged_spec_defects += usize::from(rec.spec_reviews.iter().any(spec_defect::SpecDefectReview::is_confirmed));
        self.needs_review += usize::from(matches!(rec.verdict, portia_nursery::procedural_sql::NodeEvalVerdict::NeedsReview));
    }

    fn explored_completion(&self) -> CompletionScore {
        CompletionScore { passed: self.passed, fully_observed: self.graded_nodes(), available: self.nodes }
    }

    fn summary(&self, happy_label: &str, scores: Option<&StructuralScores>) -> String {
        let standard = scores.and_then(|s| s.operational.as_ref()).and_then(|o| o.standard.as_ref());
        let headline = if let Some(s) = standard {
            format!("Standard rooms passed / available = {} | Complete unbroken worlds / available = {}",
                    s.total.rooms.passed_of_available(), s.total.unbroken_worlds.passed_of_available())
        } else {
            format!("Rooms passed / explored = {}", self.explored_completion().passed_of_available())
        };
        let graded = self.graded_nodes();
        format!("{headline} | Graded pass rate = {} | {happy_label} among graded = {} | Perfect/Cleared = {}/{} | Unbroken / graded = {} | Ungraded = {} (needs review = {}) | Forced thinking closes = {}",
                scoreboard::format_count(self.passed, graded), scoreboard::format_count(self.colleague_satisfied, graded),
                self.perfect, self.cleared, scoreboard::format_count(self.unbroken_passed, graded), self.ungraded, self.needs_review, self.thinking_budget_forced_turns_by_verdict.values().sum::<usize>())
    }

    pub fn graded_nodes(&self) -> usize {
        self.nodes.saturating_sub(self.ungraded)
    }

    pub fn record_verdict(&mut self, verdict: &portia_nursery::procedural_sql::NodeEvalVerdict, lineage: LineageContinuity) {
        let happy = verdict.is_pass()
            && !matches!(
                verdict,
                portia_nursery::procedural_sql::NodeEvalVerdict::Cleared { codes }
                    if codes.contains(&portia_nursery::procedural_sql::ClearanceCode::ProseFriction)
            );
        self.record_verdict_with_colleague(verdict, happy, lineage);
    }

    pub fn record_verdict_with_colleague(
        &mut self,
        verdict: &portia_nursery::procedural_sql::NodeEvalVerdict,
        colleague_happy: bool,
        lineage: LineageContinuity,
    ) {
        self.nodes += 1;
        self.ungraded += usize::from(verdict.is_ungraded());
        self.passed += usize::from(verdict.is_pass());
        self.colleague_satisfied += usize::from(verdict.is_pass() && colleague_happy);
        self.perfect += usize::from(verdict.is_perfect());
        self.cleared += usize::from(verdict.is_cleared());
        self.unbroken_passed += usize::from(verdict.is_pass() && lineage.unbroken());
        let denom = self.graded_nodes().max(1) as f64;
        self.pass_rate = self.passed as f64 / denom;
        self.colleague_satisfied_rate = self.colleague_satisfied as f64 / denom;
        self.perfect_rate = self.perfect as f64 / denom;
        self.unbroken_pass_rate = self.unbroken_passed as f64 / denom;
    }
}

/// Concise per-turn `(mode, plan, payload, ok)` entry kept on every explored branch node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactNodeTranscriptTurn {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub thinking_budget_forced: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    pub plan: String,
    pub observation:String,
    pub action: portia_nursery::procedural_sql::ObservedTurnStep,
    /// The host decision passed to the SQL driver. Partial and final answers
    /// have identical public framing but advance different task latches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator_reply: Option<portia_core::SessionInterruptReply>,
}

impl CompactNodeTranscriptTurn {
    pub(in crate::nursery_cmd) fn evidence(&self) -> portia_nursery::procedural_sql::EvidenceTurn {
        portia_nursery::procedural_sql::EvidenceTurn::from_recorded(self.action.clone(), &self.observation)
    }
}

/// Physical worker behavior on entry, independent of the historical lineage grade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParentKvEntry { Cold, Resident, Replayed }

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentKvCounts {
    pub cold: usize,
    pub resident: usize,
    pub replayed: usize,
}

/// Lean per-node execution and shadow-SQLite grading receipt (kept compact so `10^3+`-node JSON
/// reports stay readable while full DDL/diffs live in `retained_failures`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioNodeReceipt {
    /// Logical PostgreSQL statement-clock origin used for trigger timestamps during this room.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_clock: Option<portia_nursery::procedural_sql::RoomClock>,
    /// Exact spans returned by the live worker in calibration recording mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout: Option<RecordedSqlRoom>,
    /// The first live cold-root SQL socket retained by ordinary lean reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sql_socket_span: Option<portia_runtime::EpisodeWireSpan>,
    pub episode_index: usize,
    pub tree_id: String,
    pub node_id: usize,
    pub parent_node_id: Option<usize>,
    pub depth: usize,
    pub act: portia_nursery::procedural_sql::NurseryAct,
    #[serde(default)]
    pub difficulty_tier: EvalDifficultyTier,
    /// The classic generator's schema archetype. Operational tasks carry their typed arc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_archetype: Option<SchemaArchetype>,
    pub persona: portia_nursery::procedural_sql::PersonaCard,
    pub modifiers: Vec<portia_nursery::procedural_sql::ModifierCard>,
    pub stance: portia_nursery::procedural_sql::BranchStance,
    pub schema_trait: String,
    pub table_count: usize,
    pub language: portia_nursery::procedural_sql::ScenarioLanguage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_brief_style: Option<SubagentBriefStyle>,
    pub task_kind: portia_nursery::procedural_sql::BranchTaskKind,
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_intent: Option<String>,
    pub expected_status: ScenarioOutcomeStatus,
    pub observed_status: ScenarioOutcomeStatus,
    pub verdict: portia_nursery::procedural_sql::NodeEvalVerdict,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub prose_rubric: Option<RubricRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spec_reviews: Vec<spec_defect::SpecDefectReview>,
    /// The historical continuation decision. Old receipts only recorded the grade.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_with_usable_poststate: Option<bool>,
    #[serde(default, alias="inherited_observations", skip_serializing_if="Vec::is_empty")]
    pub inherited_history: Vec<portia_nursery::procedural_sql::PublicRoomEvidence>,
    pub lineage: LineageContinuity,
    pub turns_executed: usize,
    /// The next, unfinished turn acknowledged a forced close before it failed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unfinished_thinking_budget_forced: bool,
    pub worker_slot: usize,
    /// Assistant-turn framing used by the worker that generated this node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_style: Option<portia_core::QwenTurnWireStyle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_entry: Option<ParentKvEntry>,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_c_diagnosis: Option<ClaimCDiagnosis>,
    pub turns: Vec<CompactNodeTranscriptTurn>,
}

impl ScenarioNodeReceipt {
    /// True when the node passed deterministic + colleague checks with `ColleagueReaction::Satisfied`
    /// (`0` `ProseFriction`).
    #[must_use]
    pub fn is_colleague_satisfied(&self) -> bool {
        if !self.verdict.is_pass() {
            return false;
        }
        if let Some(reaction) = self
            .prose_rubric
            .as_ref()
            .and_then(|record| record.reaction)
        {
            return reaction.is_fully_happy();
        }
        !matches!(
            &self.verdict,
            portia_nursery::procedural_sql::NodeEvalVerdict::Cleared { codes }
                if codes.contains(&portia_nursery::procedural_sql::ClearanceCode::ProseFriction)
        )
    }
}

/// Per-episode summary inside [`ProceduralTreeSweepReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioEpisodeTreeReceipt<N = ScenarioNodeReceipt> {
    pub episode_index: usize,
    pub tree_id: String,
    pub domain_slug: String,
    pub schema_trait: String,
    pub table_count: usize,
    pub columns_per_table: usize,
    pub explored_nodes: usize,
    pub passed_nodes: usize,
    #[serde(default)]
    pub colleague_satisfied_nodes: usize,
    pub failed_nodes: usize,
    #[serde(default)]
    pub ungraded_nodes: usize,
    pub nodes: Vec<N>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lineage_setup: Vec<ScenarioNodeReceipt>,
}

/// Untagged historical reports predate typed receipts. They can be displayed using
/// their recorded scores, but cannot supply evidence to the v3 grader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ReportSchemaVersion {
    #[default]
    #[serde(rename = "portia-nursery-report-v2")]
    V2,
    #[serde(rename = "portia-nursery-report-v3")]
    V3,
}

/// Shared 8-bucket accumulator used identically by live sweeps (`scheduler.rs`) and offline regrading (`regrade/`).
#[derive(Default)]
pub(super) struct StratifiedBucketAccumulator {
    difficulty: BTreeMap<EvalDifficultyTier, BucketStats>,
    pub(super) overall: BucketStats,
    pub(super) by_act: BTreeMap<NurseryActTier, BucketStats>,
    pub(super) by_act_flavor: BTreeMap<XHardFlavor, BucketStats>,
    pub(super) by_schema_trait: BTreeMap<String, BucketStats>,
    pub(super) by_task_kind: BTreeMap<String, BucketStats>,
    pub(super) by_language: BTreeMap<ScenarioLanguage, BucketStats>,
    pub(super) by_depth: BTreeMap<usize, BucketStats>,
    pub(super) by_lineage: BTreeMap<LineageContinuity, BucketStats>,
}

impl StratifiedBucketAccumulator {
    fn difficulty_buckets(&self) -> BTreeMap<String, BucketStats> {
        EvalDifficultyTier::ALL.into_iter().map(|tier| {
            (tier.slug().to_owned(), self.difficulty.get(&tier).cloned().unwrap_or_default())
        }).collect()
    }

    pub(super) fn record(&mut self, rec: &ScenarioNodeReceipt) {
        let happy = rec.is_colleague_satisfied();
        self.difficulty.entry(rec.difficulty_tier).or_default()
            .record_receipt(rec, happy);
        self.overall
            .record_receipt(rec, happy);
        self.by_act
            .entry(NurseryActTier::from(rec.act))
            .or_default()
            .record_receipt(rec, happy);
        if let NurseryAct::XHard(flavor) = rec.act {
            self.by_act_flavor
                .entry(flavor)
                .or_default()
                .record_receipt(rec, happy);
        }
        self.by_schema_trait
            .entry(rec.schema_trait.clone())
            .or_default()
            .record_receipt(rec, happy);
        self.by_task_kind
            .entry(rec.task_kind.slug())
            .or_default()
            .record_receipt(rec, happy);
        self.by_language
            .entry(rec.language)
            .or_default()
            .record_receipt(rec, happy);
        self.by_lineage.entry(rec.lineage).or_default().record_receipt(rec, happy);
        self.by_depth
            .entry(rec.depth)
            .or_default()
            .record_receipt(rec, happy);
    }
}

/// Actual topology of the complete input bank before any execution filters or beam.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceTreeShape {
    /// Largest number of immediate children of a real node. Root-only trees have zero.
    pub max_children_per_parent: usize,
    /// Number of levels from a root at depth zero through the deepest room.
    pub depth_levels: usize,
}

/// Aggregated JSON report emitted by `portia-lab nursery` on procedural SQL scenario-trees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralTreeSweepReport<N = ScenarioNodeReceipt, F = ForensicFailurePacket> {
    #[serde(default)]
    pub schema_version: ReportSchemaVersion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canary_gate: Option<super::canary_gate::CanaryGateReceipt>,
    /// Archived reports were evaluated on SQLite.
    #[serde(default)]
    pub dialect: NurseryDialect,
    /// Binds the canonical bank to the physical database program for this engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realization_sha256: Option<String>,
    /// Canonical content digest of the loaded bank used to derive the issued language and flavor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_bank_sha256: Option<String>,
    #[serde(flatten)]
    pub bank_identity: Option<ScenarioBankIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_tree_shape: Option<SourceTreeShape>,
    #[serde(default)]
    pub channel: InteractionChannel,
    /// Measured rollouts record the effective limits. Archived and reference-only reports may omit them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_policy: Option<portia_runtime::TurnDecodePolicy>,
    /// Configured per-room cap before widening for the source schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<usize>,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_surface: Option<StoredPromptSurface>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_band: Option<BiasedScaleBand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_filter: Option<NurseryActFilter>,
    #[serde(default, skip_serializing_if = "EntityNameStyle::is_realistic")]
    pub entity_names: EntityNameStyle,
    pub seed: u64,
    pub jobs: usize,
    /// Requested generation limit, including when the source is a fixed portfolio.
    pub branch_factor: usize,
    /// Requested generation limit in levels. Older reports sometimes stored materialized levels.
    pub max_depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beam_width: Option<usize>,
    pub self_check: bool,
    pub elapsed_sec: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_kv: Option<ParentKvCounts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_batch: Option<crate::FrontierBatchReceipt>,
    pub total_episodes: usize,
    pub overall: BucketStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_scores: Option<StructuralScores>,
    #[serde(default)]
    pub by_act: BTreeMap<NurseryActTier, BucketStats>,
    #[serde(default, serialize_with = "serialize_tier_buckets")]
    pub by_difficulty_tier: BTreeMap<String, BucketStats>,
    #[serde(default)]
    pub by_act_flavor: BTreeMap<XHardFlavor, BucketStats>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_archetype: BTreeMap<SchemaArchetype, BucketStats>,
    pub by_schema_trait: BTreeMap<String, BucketStats>,
    pub by_task_kind: BTreeMap<String, BucketStats>,
    pub by_language: BTreeMap<ScenarioLanguage, BucketStats>,
    pub by_depth: BTreeMap<usize, BucketStats>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_lineage: BTreeMap<LineageContinuity, BucketStats>,
    pub episodes: Vec<ScenarioEpisodeTreeReceipt<N>>,
    pub retained_failures: Vec<F>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coroner_diagnoses: Vec<OpenAiCoronerDiagnosis>,
}

fn serialize_tier_buckets<S: serde::Serializer>(
    buckets: &BTreeMap<String, BucketStats>, serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_map(EvalDifficultyTier::ALL.into_iter().filter_map(|tier| {
        buckets.get_key_value(tier.slug())
    }))
}

impl ProceduralTreeSweepReport {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize ProceduralTreeSweepReport")
    }
}
