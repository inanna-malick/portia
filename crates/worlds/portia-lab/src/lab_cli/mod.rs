//! `portia-lab` CLI command definition and execution (`nursery`, `gym`, `flight`, and `trace`).

pub use portia_exo_lab::lab_cli::{flight_cli, gym_cli, trace_cli};
pub use portia_wsm::wsm_cli;
mod runner;
pub mod sql_flight_cli;
pub use self::sql_flight_cli::{execute_sql_flight_subcommand, SqlFlightSubcommand};
#[cfg(test)]
mod tests;

pub use self::flight_cli::{execute_flight_subcommand, FlightSubcommand};
pub use self::gym_cli::{
    assemble_gym_sweep_report, episodes_jsonl_path_for_out_json, execute_fault_isolated_gym_tasks,
    execute_gym_cli_command, execute_gym_command_mode, load_resumable_completed_episodes,
    write_json_atomic_persist, GymCommandMode, GymEpisodeLedgerRecord,
};
pub use self::wsm_cli::{execute_wsm_subcommand, WsmSubcommand};

use self::runner::run_rust_ast_nursery_sweep_value;
pub use self::runner::{CombinedNurseryAllReport, RustAstLiveSweepSummary, RustAstSweepRunConfig};
pub use self::trace_cli::{
    render_trace_subcommand, TraceCliError, TraceDataSources, TraceSubcommand, MAX_TRACE_CLI_TOKENS,
};
use crate::nursery_cmd::{
    build_calibration_scenario_bank_for_channel,
    build_eval_scenario_bank_for_channel,
    init_playtest_session, load_scenario_bank_json, parse_nursery_act_filter,
    parse_nursery_scale_band, run_oracle_capture_harvest_configured,
    run_procedural_nursery_tree_sweep, save_verified_scenario_bank_json,
    step_playtest_session_with_options, CanaryBankSliceSpec, NurseryActFilter, NurseryAppFilter,
    NurseryScenarioBankJson, NurserySynthMode, OracleCaptureHarvestConfig, PlaytestInitConfig,
    ProceduralTreeRunConfig, SharedRewriteTransport, DEFAULT_NURSERY_NODE_MAX_TURNS,
    DEFAULT_NURSERY_TREE_DEPTH, DEFAULT_NURSERY_TREE_SEED, DEFAULT_ORACLE_CAPTURE_SEED,
};
use anyhow::{bail, ensure, Result};
use clap::{Parser, Subcommand};
use portia_nursery::procedural_sql::NurseryDialect;
use portia_nursery::EvalDifficultyTier;

fn parse_thinking_budget_policy(raw: &str) -> Result<portia_runtime::ThinkingBudgetPolicy, String> {
    use portia_runtime::ThinkingBudgetPolicy;
    match raw {
        "abort-on-budget" => Ok(ThinkingBudgetPolicy::AbortOnBudget),
        "force-close-at-budget" => Ok(ThinkingBudgetPolicy::ForceCloseAtBudget),
        _ => Err("expected abort-on-budget or force-close-at-budget".into()),
    }
}

fn parse_difficulty_tier(raw: &str) -> Result<EvalDifficultyTier, String> {
    EvalDifficultyTier::from_slug(raw).ok_or_else(|| {
        format!("unknown difficulty tier `{raw}`; expected easy, medium, hard, or xhard")
    })
}

/// A requested bank size with the same number of independent worlds on both folds.
#[derive(Debug, Clone, Copy)]
pub struct CalibrationWorldCount(usize);

impl std::str::FromStr for CalibrationWorldCount {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        use crate::nursery_cmd::MAX_ORACLE_TRAIN_EPISODES;
        raw.parse::<usize>()
            .ok()
            .filter(|n| (4..=MAX_ORACLE_TRAIN_EPISODES).contains(n) && n.is_multiple_of(2))
            .map(Self)
            .ok_or_else(|| format!("expected an even world count from 4 through {MAX_ORACLE_TRAIN_EPISODES}"))
    }
}

use portia_compiler::model_identity::{
    normalize_model_identifier, resolve_model_family, WorkerLaunchOptions,
};
use portia_core::domain::BiasedScaleBand;
use portia_core::exo::{CartridgeRequestSpec, D1ExperimentArm, WorkerEndpointSpec};
use portia_nursery::procedural_sql::{EntityNameStyle, InteractionChannel, WorldPartition};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "portia-lab",
    version,
    about = "Portia Lab — Unified Procedural Scenario-Tree Evaluator, Counterfactual Calibration Harvester, & Rust AST Harness (`portia-lab nursery`)",
    after_help = "Examples:\n  portia-lab nursery --self-check --act standard --jobs 4\n  portia-lab nursery --act standard --synth-user luna --save-bank-json /tmp/eval_bank_216.json --bank-only\n  portia-lab nursery --build-calibration-bank --calibration-worlds 24 --synth-user luna --save-bank-json /tmp/cal_bank_24.json --bank-only\n  portia-lab nursery --load-bank-json /tmp/cal_bank_24.json --oracle-capture-out /tmp/captures_2b.json --model Qwen/Qwen3.5-2B-Base --jobs 4\n  portia-lab nursery --load-bank-json /tmp/eval_bank_216.json --model Qwen/Qwen3.5-2B-Base --jobs 4 --out-json /tmp/nursery_2b.json --out-md /tmp/nursery_2b.md\n  portia-lab nursery --seed 254680982294806 --only-episode 3 --only-node 2 --model Qwen/Qwen3.5-2B-Base"
)]
pub struct LabCli {
    #[command(subcommand)]
    pub command: LabCommands,
}

#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum LabCommands {
    /// Run the unified procedural $O(b^d)$ or 3-Act branching scenario-tree evaluator (`deterministic`, `oracle`, `luna`, `openai`), `--oracle-capture-out` calibration harvester, scenario-bank builder (`--save-bank-json` / `--load-bank-json`), or `--app rust-ast` harness.
    #[command(
        name = "nursery",
        after_help = "Examples:\n  portia-lab nursery --self-check --act standard --jobs 4\n  portia-lab nursery --act standard --synth-user luna --save-bank-json /tmp/eval_bank_216.json --bank-only\n  portia-lab nursery --build-calibration-bank --calibration-worlds 24 --synth-user luna --save-bank-json /tmp/cal_bank_24.json --bank-only\n  portia-lab nursery --load-bank-json /tmp/cal_bank_24.json --oracle-capture-out /tmp/on_policy_captures.json --jobs 4\n  portia-lab nursery --load-bank-json /tmp/eval_bank_216.json --act xhard --jobs 4 --failures-jsonl /tmp/failures.jsonl"
    )]
    Nursery {
        #[arg(long)]
        episodes: Option<usize>,
        /// Independent SQL worlds for a new calibration bank or capture. Supply an even count from 4 through 26 (default 24).
        #[arg(long, value_name = "N", conflicts_with_all = ["episodes", "load_bank_json"])]
        calibration_worlds: Option<CalibrationWorldCount>,
        #[arg(long, default_value = "sql")]
        app: String,
        /// SQL evaluation engine (sqlite or postgres). Defaults to SQLite for a sweep and the recorded dialect for regrading.
        #[arg(long, value_name = "sqlite|postgres")]
        dialect: Option<NurseryDialect>,
        /// Language of a generated human SQL surface (en, zh, es, ja, ru, de, fr, id), or multilingual for seven languages stratified across standard worlds.
        #[arg(long)]
        language: Option<String>,
        /// Operational wording variant: plain or shift-handoff.
        #[arg(long)]
        flavor: Option<String>,
        /// Save the selected human surface alongside the clean English bank at --save-bank-json.
        #[arg(long, value_name = "PATH")]
        save_surface_twin_json: Option<PathBuf>,
        /// Interaction channel (`colleague` human workplace simulator or `subagent` LLM-to-LLM IPC delegation).
        #[arg(long, default_value = "colleague")]
        channel: String,
        #[arg(long, default_value = "deterministic")]
        synth_user: String,
        #[arg(long, default_value = "stratified")]
        scale_band: String,
        /// SQL portfolio: standard (216 turns), development (12), controls, transfer (36 rooms on two pinned databases), or an act filter.
        #[arg(long)]
        act: Option<String>,
        /// Run matching SQL rooms, replaying their ancestors for context only.
        #[arg(long, value_name = "TIER", value_delimiter = ',', value_parser = parse_difficulty_tier)]
        difficulty_tier: Vec<EvalDifficultyTier>,
        /// Build a `WorldPartition::CalibrationTrain` scenario bank (`v2` weighted 24-world calibration corpus when `--scale-band` is stratified) for `--save-bank-json`.
        #[arg(long)]
        build_calibration_bank: bool,
        /// Verify every generated node against live SQLite (`H = 0`) and save `NurseryScenarioBankJson` to `<PATH>`.
        #[arg(long)]
        save_bank_json: Option<PathBuf>,
        /// Save the verified IPC twin of a three-act human evaluation bank.
        #[arg(long, value_name = "PATH")]
        save_subagent_twin_json: Option<PathBuf>,
        /// Exit `0` immediately after verifying and writing `--save-bank-json` without spawning Qwen GPU workers.
        #[arg(long)]
        bank_only: bool,
        /// Load a pre-verified `NurseryScenarioBankJson` from `<PATH>` for `--oracle-capture-out` (`CalibrationTrain`) or scenario-tree evaluation (`HeldOutEval`).
        #[arg(long)]
        load_bank_json: Option<PathBuf>,
        /// Record the live SQL worker's exact per-room wire on a loaded CalibrationTrain bank.
        #[arg(long, requires_all = ["load_bank_json", "out_json"], conflicts_with_all = ["self_check", "oracle_capture_out", "from_report_json", "playtest_dir", "build_calibration_bank"])]
        record_calibration_rollout: bool,
        /// Replay a live CalibrationTrain SQL report on the same bank. Repeat for additional reports.
        #[arg(long = "rollout-report", value_name = "REPORT", requires_all = ["load_bank_json", "oracle_capture_out"])]
        rollout_reports: Vec<PathBuf>,
        /// Use the stored language-specific commissioning request or its verified Luna rewrite.
        #[arg(long, value_enum, requires = "load_bank_json")]
        prompt_surface: Option<crate::nursery_cmd::StoredPromptSurface>,
        /// Optional paired canary `HeldOutEval` bank JSON spliced into `--save-bank-json` (`E1` rolling fresh + canary split).
        #[arg(long)]
        canary_bank_json: Option<PathBuf>,
        /// Number of topology-stratified canary trees drawn from `--canary-bank-json` (default: `4` = `20` EarlyGame rooms).
        #[arg(long, default_value_t = 4)]
        canary_trees: usize,
        /// Rotation stratum offset (`0..`) when selecting canary trees from `--canary-bank-json`.
        #[arg(long, default_value_t = 0)]
        canary_offset: usize,
        /// Score six stratified SQL canary rooms and execute their required ancestors.
        #[arg(long, group = "canary_execution", conflicts_with_all = [
            "only_episode", "only_node", "save_bank_json", "bank_only",
            "build_calibration_bank", "oracle_capture_out", "from_report_json",
            "playtest_dir", "record_calibration_rollout", "shrink_failures_from",
        ])]
        canary_gate: bool,
        /// Run the SQL canary first, continuing the sweep only if it passes.
        #[arg(long, group = "canary_execution", conflicts_with_all = [
            "only_episode", "only_node", "save_bank_json", "bank_only",
            "build_calibration_bank", "oracle_capture_out", "from_report_json",
            "playtest_dir", "record_calibration_rollout", "shrink_failures_from",
        ])]
        canary_before_full: bool,
        /// Minimum passing canary rooms out of six (default 6).
        #[arg(long, value_name = "N", requires = "canary_execution")]
        canary_min_pass: Option<usize>,
        /// Maximum forced thinking closes among the six canary rooms (default 0).
        #[arg(long, value_name = "N", requires = "canary_execution")]
        canary_max_forced_closes: Option<usize>,
        #[arg(long)]
        self_check: bool,
        /// Grade client-visible sessions with deterministic structural checks during worker sweeps (`0` Codex/Luna credentials required on headless GPU hosts; upgrade locally via `PORTIA_JUDGE_UNGRADED=1 --from-report-json`).
        #[arg(long)]
        structural_only: bool,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        only_episode: Option<usize>,
        #[arg(long)]
        only_node: Option<usize>,
        /// Generate blind SQL user requests. Replaying named rooms as blind requires an explicit Luna/OpenAI rewriter.
        #[arg(long)]
        blind_schema: bool,
        /// Entity/customer name lexical style for generated SQL worlds (`anodyne-fixture` or `realistic-corporate`).
        #[arg(long, value_name = "anodyne-fixture|realistic-corporate", conflicts_with_all = [
            "load_bank_json", "from_report_json", "shrink_failures_from", "diagnose_failures_from", "rebind_capture_from"
        ])]
        entity_names: Option<EntityNameStyle>,
        #[arg(long)]
        failures_jsonl: Option<PathBuf>,
        /// Export confirmed spec defects from scored SQL rooms, independent of agent failures.
        #[arg(long)]
        spec_defects_jsonl: Option<PathBuf>,
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        allow_cartridge_model_mismatch: bool,
        #[arg(long)]
        trace_jsonl: Option<PathBuf>,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long)]
        worker_cmd: Option<String>,
        /// Connect SQL or Rust-AST execution and capture to a resident Qwen worker.
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        openai_model: Option<String>,
        /// Set thinking and payload limits for live SQL rooms. Release uses 8192/2048, wind-tunnel-rapid uses 1024/512.
        #[arg(long, value_enum, default_value = "release")]
        decode_preset: crate::nursery_cmd::NurseryDecodePreset,
        /// Action when live Post thinking reaches its cap (abort-on-budget or force-close-at-budget).
        #[arg(long, value_parser = parse_thinking_budget_policy)]
        thinking_budget_policy: Option<portia_runtime::ThinkingBudgetPolicy>,
        #[arg(long, default_value_t = DEFAULT_NURSERY_NODE_MAX_TURNS)]
        max_turns: usize,
        #[arg(long, default_value_t = 0)]
        followup_waves: usize,
        #[arg(long)]
        branch_factor: Option<usize>,
        #[arg(long)]
        beam_width: Option<usize>,
        #[arg(long)]
        user_turns: Option<usize>,
        #[arg(long, default_value_t = 750)]
        max_nodes: usize,
        #[arg(long, default_value_t = 8)]
        luna_concurrency: usize,
        #[arg(long)]
        coroner: bool,
        /// Run Claim-C forced-mode and fresh-Base differential diagnosis inline on failed SQL rooms.
        #[arg(long, conflicts_with_all = ["self_check", "record_calibration_rollout", "bank_only", "oracle_capture_out", "from_report_json", "shrink_failures_from"])]
        diagnose_failures: bool,
        /// Diagnose failed SQL rooms from an existing v3 sweep report (`--worker-url` compatible).
        #[arg(long, value_name = "PATH", conflicts_with_all = [
            "bank_only", "build_calibration_bank", "oracle_capture_out",
            "playtest_dir", "playtest_mode", "playtest_payload", "from_report_json",
            "record_calibration_rollout", "target_layer", "self_check", "shrink_failures_from",
            "save_bank_json", "save_surface_twin_json", "save_subagent_twin_json",
            "canary_gate", "canary_before_full", "diagnose_failures"
        ])]
        diagnose_failures_from: Option<PathBuf>,
        /// Write the full Claim-C differential diagnosis report JSON to this path.
        #[arg(long, value_name = "PATH", requires = "diagnose_failures_from")]
        out_diagnosis_json: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Atomically write SQL wave progress and a final completed status to this file.
        #[arg(long, value_name = "PATH")]
        progress_file: Option<PathBuf>,
        /// Optional path to emit a machine-generated Markdown evaluation data appendix (`{model}_data.md`).
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional existing `ProceduralTreeSweepReport` JSON to render directly into `--out-md` without re-running workers.
        #[arg(long)]
        from_report_json: Option<PathBuf>,
        /// Rerun failed SQL rooms from this report and isolate passing/failing boundary twins.
        #[arg(long, value_name = "PATH", requires_all = ["load_bank_json", "out_bank_json"],
            conflicts_with_all = ["bank_only", "build_calibration_bank", "oracle_capture_out",
                "playtest_dir", "playtest_mode", "playtest_payload", "from_report_json",
                "record_calibration_rollout", "target_layer", "self_check",
                "save_bank_json", "save_surface_twin_json", "save_subagent_twin_json",
                "language", "flavor", "canary_bank_json", "out_md", "failures_jsonl", "spec_defects_jsonl",
                "blind_schema", "rust_sandbox_docker", "act", "difficulty_tier", "scale_band",
                "seed", "episodes", "branch_factor", "beam_width", "user_turns", "followup_waves",
                "max_nodes", "progress_file", "coroner", "openai_model", "luna_concurrency",
                "canary_trees", "canary_offset"])]
        shrink_failures_from: Option<PathBuf>,
        /// Publish the authenticated v4 bank of isolated boundary twins.
        #[arg(long, value_name = "PATH", requires = "shrink_failures_from")]
        out_bank_json: Option<PathBuf>,
        /// Save the per-room shrink outcomes and candidate evaluation traces.
        #[arg(long, value_name = "PATH", requires = "shrink_failures_from")]
        out_shrink_report_json: Option<PathBuf>,
        /// Shrink operational row counts as well as disturbance bits.
        #[arg(long, requires = "shrink_failures_from")]
        shrink_rows: bool,
        /// Maximum live worker evaluations per failing room.
        #[arg(long, value_name = "N", default_value = "24", requires = "shrink_failures_from")]
        max_shrink_evals: std::num::NonZeroUsize,
        /// Apply explicit human judgments to their exact evidence during an offline bank-bound replay.
        #[arg(long, value_name = "PATH", requires_all = ["from_report_json", "load_bank_json"])]
        human_reviews_json: Option<PathBuf>,
        #[arg(long)]
        oracle_capture_out: Option<PathBuf>,
        /// Re-bind an existing SQL oracle capture offline against a local checkpoint and current SQL recipe.
        #[arg(long, value_name = "PATH", requires = "oracle_capture_out", conflicts_with_all = [
            "load_bank_json", "save_bank_json", "bank_only", "build_calibration_bank",
            "rollout_reports", "shrink_failures", "stance_probe", "calibration_thinking_tokens",
            "self_check", "worker_url", "worker_cmd",
        ])]
        rebind_capture_from: Option<PathBuf>,
        /// Maximum Post reference thinking-body tokens before closing the thought (default 512).
        #[arg(long, value_name = "N", requires = "oracle_capture_out")]
        calibration_thinking_tokens: Option<usize>,
        /// Compile-time same-world raw/scaffold calibration config for the requested habit.
        #[arg(long, requires = "oracle_capture_out")]
        stance_probe: Option<PathBuf>,
        /// Bind named SQL and quantitative native thought-entry captures to the authored Post duties.
        #[arg(long, value_name="REGISTRATION", requires="oracle_capture_out")]
        precommitment_files:Option<PathBuf>,
        /// Authenticated installed rail observations keyed by scoped SQL receiver name.
        #[arg(long, value_name="REGISTRATION",requires="oracle_capture_out")]
        receiver_rails: Option<PathBuf>,
        /// Jointly replay smaller versions of a verified calibration pair when the model chose a different mode.
        #[arg(long, requires = "oracle_capture_out")]
        shrink_failures: bool,
        #[arg(long)]
        target_layer: Option<usize>,
        /// Live lanes. Frontier batching defaults to the worker’s advertised width.
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
        /// Qwen process and KV sharing for SQL evaluation and oracle capture.
        #[arg(long, value_enum, default_value = "auto")]
        worker_sharing: crate::WorkerSharing,
        /// Cap simultaneous Qwen frontier lanes (default selected by the worker).
        #[arg(long, value_parser = clap::value_parser!(std::num::NonZeroUsize))]
        max_batch_size: Option<std::num::NonZeroUsize>,
        /// Optional directory for blind interactive turn-by-turn scenario-path playtesting (initialize without `--playtest-mode`, then step with `--playtest-mode` + `--playtest-payload`).
        #[arg(long)]
        playtest_dir: Option<PathBuf>,
        /// Mode (`probe`, `read`, `write`, `ask`, `result`, `abstain`) for one turn in `--playtest-dir`.
        #[arg(long)]
        playtest_mode: Option<String>,
        /// SQL or `<to_user>` prose payload for one turn in `--playtest-dir`.
        #[arg(long)]
        playtest_payload: Option<String>,
        /// Build a Result from this room’s last visible read and the summary in --playtest-payload.
        #[arg(long, requires_all = ["playtest_dir", "playtest_mode", "playtest_payload"])]
        playtest_copy_last_read: bool,
        /// Execute compiled `--app rust-ast` test binaries inside an isolated `--network none --read-only` Docker sandbox (default: `rustc --emit=metadata --test` only).
        #[arg(long)]
        rust_sandbox_docker: bool,
    },
    /// Run containerized `DeepSWE v1.1` (`Canary-5` / `Dev-30`) `Exo` coding episodes or import a task manifest (`ADR-04`).
    Gym {
        /// Pre-imported `DeepSweTaskManifest` JSON path (or output target when paired with `--import-from-deepswe`).
        #[arg(long)]
        manifest_json: Option<PathBuf>,
        /// Offline import source directory of a local `DeepSWE v1.1` checkout.
        #[arg(long)]
        import_from_deepswe: Option<PathBuf>,
        /// Optional frozen split JSON path when importing from `DeepSWE`.
        #[arg(long)]
        deepswe_split_json: Option<PathBuf>,
        /// Optional local `DeepSWE` checkout root or `tasks/` directory for Episode-0 verifier preflight & image builds (falls back to `PORTIA_DEEPSWE_TASKS_DIR`).
        #[arg(long)]
        deepswe_tasks_dir: Option<PathBuf>,
        /// Suite selector (`canary5`, `dev30`, or a single task ID such as `bandit-incremental-cache-control`).
        #[arg(long, default_value = "canary5")]
        suite: String,
        /// Target model checkpoint identifier.
        #[arg(long, default_value = "thinkingmachines/Inkling-2-Mini")]
        model: String,
        /// Optional compiled cartridge path or `"Base"`.
        #[arg(long)]
        cartridge: Option<PathBuf>,
        /// Custom stdio worker launch command (e.g. `ssh ... portia_inkling_stdio_worker.py`).
        #[arg(long)]
        worker_cmd: Option<String>,
        /// Optional resident HTTP worker endpoint URL (e.g. `http://127.0.0.1:18880` or `http://.../v1/rpc`).
        #[arg(long)]
        worker_url: Option<String>,
        /// Explicit HuggingFace `tokenizer.json` path (recommended for remote `--worker-url` / `--worker-cmd` runs).
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
        /// `tml_v0` reasoning effort preset (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `[0.0, 1.0)`).
        #[arg(long, default_value = "xhigh")]
        effort: String,
        /// Select the declaration, grammar and payload codec for this run.
        #[arg(long, default_value = "legacy-json")]
        wire_profile: portia_core::exo::ExoWireProfile,
        /// Choose how deliberation ends when it uses its token budget.
        #[arg(long, default_value = "force-close-at-budget")]
        thinking_budget_policy: portia_core::ThinkingBudgetPolicy,
        /// Maximum turns per task episode (shared across parent and forked `SpecTester` / `Implementer` / `Reviewer` actors).
        #[arg(long, default_value_t = crate::gym_cmd::DEFAULT_GYM_MAX_TURNS)]
        max_turns: usize,
        /// Optional per-episode agent timeout override in seconds (overrides `task.agent_timeout_secs`).
        #[arg(long)]
        agent_timeout_secs: Option<u64>,
        /// Parallel container episode worker count.
        #[arg(long, default_value_t = 1)]
        jobs: usize,
        /// Optional JSON report output path.
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Optional JSONL path for failed episode forensic packets.
        #[arg(long)]
        failures_jsonl: Option<PathBuf>,
        /// Optional JSONL path for per-turn wire traces.
        #[arg(long)]
        trace_jsonl: Option<PathBuf>,
        /// Optional output directory for `48`-visit `.safetensors` activation sidecars (`ADR-03`, `ADR-10`).
        #[arg(long)]
        visit48_sidecar_dir: Option<PathBuf>,
        /// Optional `D1` `Parquet ⋈ states.safetensors` capture bundle output directory (`anchors.parquet` + `states.safetensors`).
        #[arg(long)]
        capture_bundle_dir: Option<PathBuf>,
        /// Explicit cliff guard unsealing the `Blind-83` holdout vault (`Spec 02 §1`).
        #[arg(long)]
        unseal_blind_83: bool,
        /// Optional streaming `turns_stream.jsonl` output path recording `(actor_id, turn_id, channel, bank_spans, jj_op_id, rng_seed)`.
        #[arg(long)]
        turns_stream_jsonl: Option<PathBuf>,
        /// Optional SQLite trace deck path (`exo_episodes` + `exo_turns` via `sqlx`).
        #[arg(long)]
        sqlite_trace_db: Option<PathBuf>,
        /// Number of `Visit-41` QR-deflated sibling rollouts to mine at `t - 1` on failed episodes (`0` disables).
        #[arg(long = "mine-siblings", default_value_t = 0)]
        mine_siblings: usize,
        /// Base deterministic RNG seed for `ActorScheduler` and vault splits.
        #[arg(long, default_value_t = crate::gym_cmd::DEFAULT_VAULT_SPLIT_SEED)]
        seed: u64,
        /// Resume from an existing `<out_json>.episodes.jsonl` ledger, skipping already-completed `task_id`s.
        #[arg(long, default_value_t = false)]
        resume: bool,
        /// Optional multi-arm `stock / sham / patch` A/B evaluation spec JSON (`D-09`).
        #[arg(long)]
        patch_eval_spec: Option<PathBuf>,
        /// Explicit closed-universe `D1` experiment arm (`stock`, `sham`, `patch`, `exomonad`).
        #[arg(long)]
        arm: Option<String>,
    },
    /// Interactive `FlightSession` surgical microscope (`start`, `resume`, `status`, `turn`, `ekg`, `fork`, `deflate`, `xray`, `stop`).
    Flight {
        #[command(subcommand)]
        action: FlightSubcommand,
    },
    /// Explore `Parquet` (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`), `trace.sqlite`, or `turns_stream.jsonl` run bundles in `<= 200` tokens (`D1`).
    Trace {
        #[command(subcommand)]
        action: TraceSubcommand,
    },
    /// Stream per-epoch `Category I / II` hot-reload worlds, run `0.6B` onset-cue / `bf16` gates, or execute sealed external WSM scorers.
    Wsm {
        #[command(subcommand)]
        action: WsmSubcommand,
    },
    /// Interactive SQL Flight Microscope & `CGS2` `V_pin^perp` Deflation (`deflate`).
    SqlFlight {
        #[command(subcommand)]
        action: SqlFlightSubcommand,
    },
}

mod nursery_mode;
pub(crate) use nursery_mode::verify_shrink_paths;
pub use nursery_mode::{NurseryCommandMode, PlaytestCommand};
mod nursery_run;
pub use nursery_run::execute_nursery_command_mode;
mod dispatch;
pub use dispatch::{build_gym_run_config_from_cli, execute_lab_command};
