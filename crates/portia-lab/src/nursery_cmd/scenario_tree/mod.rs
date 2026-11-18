//! Unified procedural counterfactual branching scenario-tree evaluator (`portia-lab nursery`),
//! `--synth-user luna | openai` natural-language intent rewriter, parallel `--jobs` BFS frontier
//! scheduler, shadow-SQLite node grading, and retained [`ForensicFailurePacket`] diagnostics.

pub mod bank_io;
pub mod forensics;
pub mod luna_rewriter;
mod markdown_appendix;
pub(in crate::nursery_cmd) mod node_runner;
pub mod playtest;
mod scheduler;
mod scoreboard;
mod regrade;
pub use scoreboard::{CompletionScore, StructuralScores};

pub use self::bank_io::{
    build_act_trees_for_filter, build_calibration_scenario_bank, build_eval_scenario_bank,
    load_scenario_bank_json, regrade_report_with_bank, save_verified_scenario_bank_json,
    verify_scenario_bank_sqlite_h0, NurseryScenarioBankJson, NURSERY_SCENARIO_BANK_SCHEMA_V2,
};
pub use self::forensics::{
    head_tail_preview, AncestorWaveSummary, ForensicFailurePacket, ForensicTurnRecord,
    MidTurnAbortDiagnostic, MAX_ABORT_PREVIEW_CHARS,
};
pub use self::luna_rewriter::{
    diagnose_failed_scenario_packet, rewrite_scenario_branch_tree, rewrite_single_scenario_node,
    validate_rewritten_utterance, SharedRewriteTransport,
};
pub use self::playtest::{init_playtest_session, step_playtest_session, PlaytestInitConfig};
pub use self::scheduler::run_procedural_nursery_tree_sweep;

use crate::nursery_cmd::NurseryActFilter;
use crate::synth_user::OpenAiCoronerDiagnosis;
use anyhow::{Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::domain::BiasedScaleBand;
use portia_core::Mode;
use portia_nursery::procedural_sql::ScenarioOutcomeStatus;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Default deterministic seed for `HeldOutEval` branching scenario-tree sweeps.
pub const DEFAULT_NURSERY_TREE_SEED: u64 = 0xE7A1_2026_1116;

/// Default per-node turn budget (automatically widened to `table_count + 8` on wide schemas).
pub const DEFAULT_NURSERY_NODE_MAX_TURNS: usize = 16;

/// Default multi-turn tree depth when `--branch-factor 3` is active (`1 + 3 + 9 + 27 = 40`..`121` nodes/episode).
pub const DEFAULT_NURSERY_TREE_DEPTH: usize = 4;

/// Configuration for [`run_procedural_nursery_tree_sweep`].
#[derive(Debug, Clone)]
pub struct ProceduralTreeRunConfig {
    pub model: String,
    pub cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    pub launch_options: WorkerLaunchOptions,
    pub seed: u64,
    pub scale_band: Option<BiasedScaleBand>,
    pub act_filter: Option<NurseryActFilter>,
    pub loaded_bank: Option<NurseryScenarioBankJson>,
    pub load_bank_path: Option<PathBuf>,
    pub episodes: usize,
    pub only_episode: Option<usize>,
    pub only_node: Option<usize>,
    pub branch_factor: usize,
    pub max_depth: usize,
    pub beam_width: Option<usize>,
    pub max_total_nodes: usize,
    pub max_turns: usize,
    pub jobs: usize,
    pub self_check: bool,
    pub blind_schema: bool,
    pub rewriter: Option<SharedRewriteTransport>,
    pub luna_concurrency: usize,
    pub run_coroner: bool,
    pub failures_jsonl: Option<PathBuf>,
}

impl Default for ProceduralTreeRunConfig {
    fn default() -> Self {
        Self {
            model: "Qwen/Qwen3.5-0.8B-Base".to_string(),
            cartridge: None,
            worker_cmd: None,
            launch_options: WorkerLaunchOptions {
                model_family: None,
                allow_cartridge_model_mismatch: false,
                trace_jsonl: None,
            },
            seed: DEFAULT_NURSERY_TREE_SEED,
            scale_band: None,
            act_filter: None,
            loaded_bank: None,
            load_bank_path: None,
            episodes: 8,
            only_episode: None,
            only_node: None,
            branch_factor: 3,
            max_depth: DEFAULT_NURSERY_TREE_DEPTH,
            beam_width: None,
            max_total_nodes: 750,
            max_turns: DEFAULT_NURSERY_NODE_MAX_TURNS,
            jobs: 1,
            self_check: false,
            blind_schema: false,
            rewriter: None,
            luna_concurrency: 8,
            run_coroner: false,
            failures_jsonl: None,
        }
    }
}

const fn default_true() -> bool {
    true
}

/// Pass/total, three-tier (`Perfect` vs. `Cleared` vs. `Failed`), and unbroken-run survival
/// summary for an overall or stratified scenario-tree bucket.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BucketStats {
    pub nodes: usize,
    pub passed: usize,
    #[serde(default)]
    pub perfect: usize,
    #[serde(default)]
    pub cleared: usize,
    #[serde(default)]
    pub unbroken_passed: usize,
    pub pass_rate: f64,
    #[serde(default)]
    pub perfect_rate: f64,
    #[serde(default)]
    pub unbroken_pass_rate: f64,
}

impl BucketStats {
    pub fn record(&mut self, passed: bool) {
        self.record_outcome(passed, passed, true);
    }

    pub fn record_tier(&mut self, passed: bool, perfect: bool) {
        self.record_outcome(passed, perfect, true);
    }

    pub fn record_outcome(&mut self, passed: bool, perfect: bool, unbroken_lineage: bool) {
        self.nodes += 1;
        let is_perf = passed && perfect;
        let is_clr = passed && !perfect;
        let is_unbroken = passed && unbroken_lineage;
        self.passed += usize::from(passed);
        self.perfect += usize::from(is_perf);
        self.cleared += usize::from(is_clr);
        self.unbroken_passed += usize::from(is_unbroken);
        let denom = self.nodes.max(1) as f64;
        self.pass_rate = self.passed as f64 / denom;
        self.perfect_rate = self.perfect as f64 / denom;
        self.unbroken_pass_rate = self.unbroken_passed as f64 / denom;
    }
}

/// Concise per-turn `(mode, plan, payload, ok)` entry kept on every explored branch node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactNodeTranscriptTurn {
    pub mode: Mode,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plan: String,
    pub payload: String,
    pub ok: bool,
    /// Confirmation outcome on a write. Older receipts omitted this evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_outcome: Option<RecordedWriteOutcome>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordedWriteOutcome {
    Executed,
    Vetoed,
    Revised,
}

/// Lean per-node execution and shadow-SQLite grading receipt (kept compact so `10^3+`-node JSON
/// reports stay readable while full DDL/diffs live in `retained_failures`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioNodeReceipt {
    pub episode_index: usize,
    pub tree_id: String,
    pub node_id: usize,
    pub parent_node_id: Option<usize>,
    pub depth: usize,
    #[serde(default)]
    pub act: String,
    #[serde(default)]
    pub act_flavor: String,
    #[serde(default)]
    pub schema_archetype: String,
    #[serde(default)]
    pub persona: String,
    #[serde(default)]
    pub modifiers: Vec<String>,
    pub stance: String,
    pub schema_trait: String,
    pub table_count: usize,
    pub language: String,
    pub task_kind: String,
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_intent: Option<String>,
    pub expected_status: ScenarioOutcomeStatus,
    pub observed_status: ScenarioOutcomeStatus,
    pub passed: bool,
    #[serde(default = "default_true")]
    pub unbroken_lineage: bool,
    /// Whether this room actually entered a canonical checkpoint during execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_rescue: Option<bool>,
    #[serde(default)]
    pub verdict_tier: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clearance_notes: Vec<String>,
    pub turns_executed: usize,
    pub worker_slot: usize,
    pub elapsed_ms: u64,
    pub turns: Vec<CompactNodeTranscriptTurn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
}

/// Per-episode summary inside [`ProceduralTreeSweepReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioEpisodeTreeReceipt {
    pub episode_index: usize,
    pub tree_id: String,
    pub domain_slug: String,
    pub schema_trait: String,
    pub table_count: usize,
    pub columns_per_table: usize,
    pub explored_nodes: usize,
    pub passed_nodes: usize,
    pub failed_nodes: usize,
    pub nodes: Vec<ScenarioNodeReceipt>,
}

/// Aggregated JSON report emitted by `portia-lab nursery` on procedural SQL scenario-trees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralTreeSweepReport {
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rewriter_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_band: Option<BiasedScaleBand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_filter: Option<String>,
    pub seed: u64,
    pub jobs: usize,
    pub branch_factor: usize,
    pub max_depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beam_width: Option<usize>,
    pub self_check: bool,
    pub elapsed_sec: u64,
    pub total_episodes: usize,
    pub overall: BucketStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_scores: Option<StructuralScores>,
    #[serde(default)]
    pub by_act: BTreeMap<String, BucketStats>,
    #[serde(default)]
    pub by_act_flavor: BTreeMap<String, BucketStats>,
    #[serde(default)]
    pub by_archetype: BTreeMap<String, BucketStats>,
    pub by_schema_trait: BTreeMap<String, BucketStats>,
    pub by_task_kind: BTreeMap<String, BucketStats>,
    pub by_language: BTreeMap<String, BucketStats>,
    pub by_depth: BTreeMap<usize, BucketStats>,
    pub episodes: Vec<ScenarioEpisodeTreeReceipt>,
    pub retained_failures: Vec<ForensicFailurePacket>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coroner_diagnoses: Vec<OpenAiCoronerDiagnosis>,
}

impl ProceduralTreeSweepReport {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize ProceduralTreeSweepReport")
    }
}
