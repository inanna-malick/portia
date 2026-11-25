//! `portia-lab` CLI command definition and execution (`nursery`, `gym`, `flight`, and `trace`).

pub mod flight_cli;
pub mod gym_cli;
mod runner;
#[cfg(test)]
mod tests;
pub mod trace_cli;

pub use self::flight_cli::{execute_flight_subcommand, FlightSubcommand};
pub use self::gym_cli::{
    assemble_gym_sweep_report, episodes_jsonl_path_for_out_json, execute_fault_isolated_gym_tasks,
    execute_gym_cli_command, load_resumable_completed_episodes, write_json_atomic_persist,
    GymEpisodeLedgerRecord,
};

pub use self::runner::{
    CombinedNurseryAllReport, RustAstLiveSweepSummary, RustAstSweepRunConfig,
};
pub use self::trace_cli::{
    render_trace_subcommand, TraceCliError, TraceDataSources, TraceSubcommand,
    MAX_TRACE_CLI_TOKENS,
};
use self::runner::run_rust_ast_nursery_sweep_value;
use crate::nursery_cmd::{
    build_calibration_scenario_bank_for_channel, build_eval_scenario_bank_for_channel,
    init_playtest_session, load_scenario_bank_json, parse_nursery_act_filter,
    parse_nursery_scale_band, run_oracle_capture_harvest_configured,
    run_procedural_nursery_tree_sweep, save_verified_scenario_bank_json,
    step_playtest_session_with_options, CanaryBankSliceSpec, NurseryAppFilter,
    NurseryScenarioBankJson, NurserySynthMode, OracleCaptureHarvestConfig, PlaytestInitConfig,
    ProceduralTreeRunConfig, SharedRewriteTransport, DEFAULT_NURSERY_NODE_MAX_TURNS,
    DEFAULT_NURSERY_TREE_DEPTH, DEFAULT_NURSERY_TREE_SEED, DEFAULT_ORACLE_CAPTURE_SEED,
};
use anyhow::{bail, ensure, Result};
use clap::{Parser, Subcommand};
use portia_compiler::model_identity::{
    normalize_model_identifier, resolve_model_family, WorkerLaunchOptions,
};
use portia_nursery::procedural_sql::{InteractionChannel, WorldPartition};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "portia-lab",
    version,
    about = "Portia Lab — Unified Procedural Scenario-Tree Evaluator, Counterfactual Calibration Harvester, & Rust AST Harness (`portia-lab nursery`)",
    after_help = "Examples:\n  portia-lab nursery --self-check --act three-act --jobs 4\n  portia-lab nursery --act three-act --synth-user luna --save-bank-json /tmp/eval_bank_220.json --bank-only\n  portia-lab nursery --build-calibration-bank --episodes 24 --synth-user luna --save-bank-json /tmp/cal_bank_24.json --bank-only\n  portia-lab nursery --load-bank-json /tmp/cal_bank_24.json --oracle-capture-out /tmp/captures_2b.json --model Qwen/Qwen3.5-2B-Base --jobs 4\n  portia-lab nursery --load-bank-json /tmp/eval_bank_220.json --model Qwen/Qwen3.5-2B-Base --jobs 4 --out-json /tmp/nursery_2b.json --out-md /tmp/nursery_2b.md\n  portia-lab nursery --seed 254680982294806 --only-episode 3 --only-node 14 --model Qwen/Qwen3.5-2B-Base"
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
        after_help = "Examples:\n  portia-lab nursery --self-check --act three-act --jobs 4\n  portia-lab nursery --act three-act --synth-user luna --save-bank-json /tmp/eval_bank_220.json --bank-only\n  portia-lab nursery --build-calibration-bank --episodes 24 --synth-user luna --save-bank-json /tmp/cal_bank_24.json --bank-only\n  portia-lab nursery --load-bank-json /tmp/cal_bank_24.json --oracle-capture-out /tmp/on_policy_captures.json --jobs 4\n  portia-lab nursery --load-bank-json /tmp/eval_bank_220.json --act xhard --jobs 4 --failures-jsonl /tmp/failures.jsonl"
    )]
    Nursery {
        #[arg(long, default_value_t = 8)]
        episodes: usize,
        #[arg(long, default_value = "sql")]
        app: String,
        /// Interaction channel (`colleague` human workplace simulator or `subagent` LLM-to-LLM IPC delegation).
        #[arg(long, default_value = "colleague")]
        channel: String,
        #[arg(long, default_value = "deterministic")]
        synth_user: String,
        #[arg(long, default_value = "stratified")]
        scale_band: String,
        /// Optional 3-Act Roguelite curriculum filter (`early`, `main`, `xhard`, `xhard-enterprise`, `xhard-dungeon`, `three-act` / `all-acts`).
        #[arg(long)]
        act: Option<String>,
        /// Build a `WorldPartition::CalibrationTrain` scenario bank (`v2` weighted 24-world calibration corpus when `--scale-band` is stratified) for `--save-bank-json`.
        #[arg(long)]
        build_calibration_bank: bool,
        /// Verify every generated node against live SQLite (`H = 0`) and save `NurseryScenarioBankJson` to `<PATH>`.
        #[arg(long)]
        save_bank_json: Option<PathBuf>,
        /// Exit `0` immediately after verifying and writing `--save-bank-json` without spawning Qwen GPU workers.
        #[arg(long)]
        bank_only: bool,
        /// Load a pre-verified `NurseryScenarioBankJson` from `<PATH>` for `--oracle-capture-out` (`CalibrationTrain`) or scenario-tree evaluation (`HeldOutEval`).
        #[arg(long)]
        load_bank_json: Option<PathBuf>,
        /// Optional paired canary `HeldOutEval` bank JSON spliced into `--save-bank-json` (`E1` rolling fresh + canary split).
        #[arg(long)]
        canary_bank_json: Option<PathBuf>,
        /// Number of topology-stratified canary trees drawn from `--canary-bank-json` (default: `4` = `20` EarlyGame rooms).
        #[arg(long, default_value_t = 4)]
        canary_trees: usize,
        /// Rotation stratum offset (`0..`) when selecting canary trees from `--canary-bank-json`.
        #[arg(long, default_value_t = 0)]
        canary_offset: usize,
        #[arg(long)]
        self_check: bool,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        only_episode: Option<usize>,
        #[arg(long)]
        only_node: Option<usize>,
        /// Generate blind SQL user requests. Replaying named rooms as blind requires an explicit Luna/OpenAI rewriter.
        #[arg(long)]
        blind_schema: bool,
        #[arg(long)]
        failures_jsonl: Option<PathBuf>,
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
        #[arg(long)]
        openai_model: Option<String>,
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
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Optional path to emit a machine-generated Markdown evaluation data appendix (`{model}_data.md`).
        #[arg(long)]
        out_md: Option<PathBuf>,
        /// Optional existing `ProceduralTreeSweepReport` JSON to render directly into `--out-md` without re-running workers.
        #[arg(long)]
        from_report_json: Option<PathBuf>,
        #[arg(long)]
        oracle_capture_out: Option<PathBuf>,
        #[arg(long)]
        target_layer: Option<usize>,
        #[arg(long, default_value_t = 1)]
        jobs: usize,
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
}

fn emit_saved_bank_receipt(
    bank: &NurseryScenarioBankJson,
    save_path: &std::path::Path,
    out_json: Option<&std::path::Path>,
) -> Result<()> {
    let total_nodes: usize = bank.trees.iter().map(|t| t.nodes.len()).sum();
    let summary = serde_json::json!({
        "status": "NURSERY_BANK_SAVED",
        "schema_version": bank.schema_version,
        "partition": bank.partition,
        "channel": bank.channel.cli_slug(),
        "seed": bank.seed,
        "rewriter_model": bank.rewriter_model,
        "trees": bank.trees.len(),
        "total_nodes": total_nodes,
        "output_path": save_path,
    });
    let json_txt = serde_json::to_string_pretty(&summary)?;
    if let Some(path) = out_json {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &json_txt)?;
    }
    println!("{json_txt}");
    Ok(())
}

pub fn execute_lab_command(command: LabCommands) -> Result<()> {
    match command {
        LabCommands::Nursery {
            episodes,
            app,
            channel,
            synth_user,
            scale_band,
            act,
            build_calibration_bank,
            save_bank_json,
            bank_only,
            load_bank_json,
            canary_bank_json,
            canary_trees,
            canary_offset,
            self_check,
            seed,
            only_episode,
            only_node,
            blind_schema,
            failures_jsonl,
            model,
            model_family,
            allow_cartridge_model_mismatch,
            trace_jsonl,
            cartridge,
            worker_cmd,
            openai_model,
            max_turns,
            followup_waves,
            branch_factor,
            beam_width,
            user_turns,
            max_nodes,
            luna_concurrency,
            coroner,
            out_json,
            out_md,
            from_report_json,
            oracle_capture_out,
            target_layer,
            jobs,
            playtest_dir,
            playtest_mode,
            playtest_payload,
            playtest_copy_last_read,
        } => {
            if let Some(ref src_report_path) = from_report_json {
                let raw = std::fs::read_to_string(src_report_path)?;
                use crate::nursery_cmd::scenario_tree::{render_archived_appendix, ReportSchemaVersion};
                #[derive(serde::Deserialize)]
                struct ReportHeader {
                    #[serde(default)]
                    schema_version: ReportSchemaVersion,
                }
                let header: ReportHeader = serde_json::from_str(&raw)?;
                let (json, md) = match header.schema_version {
                    ReportSchemaVersion::V2 => {
                        anyhow::ensure!(load_bank_json.is_none(),
                            "archived v2 reports are read-only and cannot be regraded with a v3 bank");
                        let md = render_archived_appendix(&raw)?;
                        (raw, md)
                    }
                    ReportSchemaVersion::V3 => {
                        let mut report: crate::nursery_cmd::ProceduralTreeSweepReport =
                            serde_json::from_str(&raw)?;
                        if let Some(ref load_path) = load_bank_json {
                            let bank = load_scenario_bank_json(load_path)?;
                            report = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(
                                report, &bank,
                            )?;
                        }
                        (report.to_json_pretty()?, report.render_markdown_appendix())
                    }
                };
                if let Some(ref json_path) = out_json {
                    if let Some(parent) = json_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(json_path, json)?;
                }
                if let Some(ref md_path) = out_md {
                    if let Some(parent) = md_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(md_path, &md)?;
                } else if out_json.is_none() {
                    print!("{md}");
                }
                return Ok(());
            }

            if bank_only && save_bank_json.is_none() {
                bail!("--bank-only requires --save-bank-json <PATH>");
            }
            if save_bank_json.is_some() && load_bank_json.is_some() {
                bail!("--save-bank-json and --load-bank-json cannot be used together");
            }
            let act_filter = parse_nursery_act_filter(act.as_deref())?;
            if build_calibration_bank && act_filter.is_some() {
                bail!("--build-calibration-bank builds CalibrationTrain worlds and cannot be combined with --act");
            }
            if build_calibration_bank && save_bank_json.is_none() && oracle_capture_out.is_none() {
                bail!("--build-calibration-bank requires --save-bank-json <PATH> or --oracle-capture-out <PATH>");
            }

            let model = normalize_model_identifier(&model);
            let launch_options = WorkerLaunchOptions {
                model_family,
                allow_cartridge_model_mismatch,
                trace_jsonl,
            };
            let parsed_channel: InteractionChannel = channel.parse()?;
            let parsed_scale_band = parse_nursery_scale_band(&scale_band)?;
            let synth_mode: NurserySynthMode = synth_user.parse()?;
            let effective_self_check = self_check || synth_mode == NurserySynthMode::Oracle;
            let rewriter =
                SharedRewriteTransport::from_synth_mode(synth_mode, openai_model.as_deref())?;

            let loaded_bank = match load_bank_json {
                Some(ref load_path) => {
                    let bank = load_scenario_bank_json(load_path)?;
                    ensure!(
                        bank.channel == parsed_channel,
                        "--load-bank-json {:?} has channel `{}`, which does not match `--channel {}`",
                        load_path,
                        bank.channel.cli_slug(),
                        parsed_channel.cli_slug()
                    );
                    Some(bank)
                }
                None => None,
            };

            if let Some(ref pt_dir) = playtest_dir {
                let pt_out = match playtest_mode {
                    Some(ref m_raw) => {
                        let p_txt = playtest_payload.as_deref().ok_or_else(|| {
                            anyhow::anyhow!("--playtest-mode requires --playtest-payload <TEXT>")
                        })?;
                        let input = if playtest_copy_last_read {
                            crate::nursery_cmd::PlaytestPayload::LastReadWithSummary(p_txt)
                        } else {
                            crate::nursery_cmd::PlaytestPayload::Literal(p_txt)
                        };
                        step_playtest_session_with_options(
                            pt_dir,
                            m_raw,
                            input,
                            effective_self_check,
                        )?
                    }
                    None => init_playtest_session(
                        pt_dir,
                        PlaytestInitConfig {
                            loaded_bank: loaded_bank.as_ref(),
                            bank_path: load_bank_json.as_deref(),
                            channel: parsed_channel,
                            act_filter,
                            seed: seed.unwrap_or(DEFAULT_NURSERY_TREE_SEED),
                            only_episode,
                            only_node,
                            blind_schema,
                            self_check: effective_self_check,
                            rewriter: rewriter.as_ref(),
                            luna_concurrency: luna_concurrency.max(1),
                        },
                    )?,
                };
                println!("{pt_out}");
                return Ok(());
            }

            let is_calibration_target = build_calibration_bank || oracle_capture_out.is_some();
            if is_calibration_target {
                let mut prebuilt_cal_bank: Option<NurseryScenarioBankJson> = None;
                if let Some(ref save_path) = save_bank_json {
                    let cal_seed = seed.unwrap_or(DEFAULT_ORACLE_CAPTURE_SEED);
                    let bank = build_calibration_scenario_bank_for_channel(
                        parsed_channel,
                        parsed_scale_band,
                        episodes.max(1),
                        cal_seed,
                        rewriter.as_ref(),
                        luna_concurrency.max(1),
                        blind_schema,
                    )?;
                    save_verified_scenario_bank_json(&bank, save_path)?;
                    if bank_only || oracle_capture_out.is_none() {
                        return emit_saved_bank_receipt(&bank, save_path, out_json.as_deref());
                    }
                    prebuilt_cal_bank = Some(bank);
                }

                if let Some(ref capture_out_path) = oracle_capture_out {
                    let (bank_trees, harvest_seed, harvest_episodes, harvest_rewriter) =
                        if let Some(bank) = prebuilt_cal_bank {
                            let len = bank.trees.len();
                            (Some(bank.trees), bank.seed, len, None)
                        } else if let Some(bank) = loaded_bank {
                            ensure!(
                                bank.partition == WorldPartition::CalibrationTrain,
                                "--oracle-capture-out requires a CalibrationTrain bank in --load-bank-json (got {:?})",
                                bank.partition
                            );
                            let len = bank.trees.len();
                            (
                                Some(bank.trees.iter().cloned().map(|tree| {
                                    bank.prepare_tree(tree, None, blind_schema, rewriter.as_ref(), luna_concurrency.max(1), load_bank_json.as_deref())
                                        .map(|(tree, _)| tree)
                                }).collect::<Result<Vec<_>>>()?),
                                seed.unwrap_or(bank.seed),
                                len,
                                None,
                            )
                        } else {
                            (
                                None,
                                seed.unwrap_or(DEFAULT_ORACLE_CAPTURE_SEED),
                                episodes.max(1),
                                rewriter,
                            )
                        };

                    let harvest_cfg = OracleCaptureHarvestConfig {
                        model_family: resolve_model_family(
                            &model,
                            launch_options.model_family.as_deref(),
                        )
                        .ok()
                        .flatten()
                        .unwrap_or_else(|| model.clone()),
                        checkpoint_dir: std::path::Path::new(&model)
                            .is_dir()
                            .then(|| PathBuf::from(&model)),
                        episodes: harvest_episodes,
                        channel: parsed_channel,
                        seed: harvest_seed,
                        scale_band: parsed_scale_band,
                        blind_schema,
                        load_bank_trees: bank_trees,
                        target_layer,
                        jobs: jobs.max(1),
                        rewriter: harvest_rewriter,
                        luna_concurrency: luna_concurrency.max(1),
                        ..OracleCaptureHarvestConfig::default()
                    };
                    let receipt = run_oracle_capture_harvest_configured(
                        &model,
                        cartridge.as_deref(),
                        worker_cmd.as_deref(),
                        &launch_options,
                        &harvest_cfg,
                        capture_out_path,
                    )?;
                    let json_txt = serde_json::to_string_pretty(&receipt)?;
                    if let Some(ref path) = out_json {
                        std::fs::write(path, &json_txt)?;
                    }
                    println!("{json_txt}");
                    return Ok(());
                }
            }

            let app_filter: NurseryAppFilter = app.parse()?;
            if parsed_channel.is_subagent() && app_filter == NurseryAppFilter::RustAstHylo {
                bail!("--channel subagent applies to procedural SQL scenario trees (--app sql)");
            }
            let eff_branch_factor = branch_factor.unwrap_or(3).clamp(1, 4);
            let eff_max_depth = user_turns
                .unwrap_or(if followup_waves > 0 {
                    1 + followup_waves
                } else {
                    DEFAULT_NURSERY_TREE_DEPTH
                })
                .clamp(1, 7);
            let eval_seed = seed
                .or_else(|| loaded_bank.as_ref().map(|b| b.seed))
                .unwrap_or(DEFAULT_NURSERY_TREE_SEED);

            let mut active_eval_bank = loaded_bank;
            if let Some(ref save_path) = save_bank_json {
                ensure!(
                    app_filter != NurseryAppFilter::RustAstHylo,
                    "--save-bank-json applies to procedural SQL scenario trees (--app sql)"
                );
                let loaded_canary_bank = match canary_bank_json.as_deref() {
                    Some(c_path) => {
                        let cb = load_scenario_bank_json(c_path)?;
                        ensure!(
                            cb.channel == parsed_channel,
                            "--canary-bank-json {:?} has channel `{}`, which does not match `--channel {}`",
                            c_path,
                            cb.channel.cli_slug(),
                            parsed_channel.cli_slug()
                        );
                        Some(cb)
                    }
                    None => None,
                };
                let canary_slice = loaded_canary_bank.as_ref().map(|cb| CanaryBankSliceSpec {
                    canary_bank: cb,
                    canary_trees,
                    canary_offset,
                });
                let bank = build_eval_scenario_bank_for_channel(
                    parsed_channel,
                    act_filter,
                    parsed_scale_band,
                    episodes.max(1),
                    only_episode,
                    eval_seed,
                    eff_branch_factor,
                    eff_max_depth,
                    max_nodes.max(1),
                    blind_schema,
                    rewriter.as_ref(),
                    luna_concurrency.max(1),
                    canary_slice,
                )?;
                save_verified_scenario_bank_json(&bank, save_path)?;
                if bank_only {
                    return emit_saved_bank_receipt(&bank, save_path, out_json.as_deref());
                }
                active_eval_bank = Some(bank);
            }

            if let Some(ref bank) = active_eval_bank {
                ensure!(
                    bank.partition == WorldPartition::HeldOutEval,
                    "--load-bank-json has partition {:?}; pass --oracle-capture-out <PATH> when harvesting a CalibrationTrain bank",
                    bank.partition
                );
            }

            let build_sql_tree_cfg = || ProceduralTreeRunConfig {
                model: model.clone(),
                cartridge: cartridge.clone(),
                worker_cmd: worker_cmd.clone(),
                launch_options: launch_options.clone(),
                seed: eval_seed,
                channel: parsed_channel,
                scale_band: parsed_scale_band,
                act_filter,
                loaded_bank: active_eval_bank.clone(),
                load_bank_path: load_bank_json.clone(),
                episodes: episodes.max(1),
                only_episode,
                only_node,
                branch_factor: eff_branch_factor,
                max_depth: eff_max_depth,
                beam_width: beam_width.filter(|&k| k > 0),
                max_total_nodes: max_nodes.max(1),
                max_turns: max_turns.max(1),
                jobs: jobs.max(1),
                self_check: effective_self_check,
                blind_schema,
                rewriter: rewriter.clone(),
                luna_concurrency: luna_concurrency.max(1),
                run_coroner: coroner,
                failures_jsonl: failures_jsonl.clone(),
            };

            let write_md_if_requested =
                |rep: &crate::nursery_cmd::ProceduralTreeSweepReport| -> Result<()> {
                    if let Some(ref md_path) = out_md {
                        if let Some(parent) = md_path.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        std::fs::write(md_path, rep.render_markdown_appendix())?;
                    }
                    Ok(())
                };

            let json_txt = match app_filter {
                NurseryAppFilter::Sql => {
                    let report = run_procedural_nursery_tree_sweep(&build_sql_tree_cfg())?;
                    write_md_if_requested(&report)?;
                    report.to_json_pretty()?
                }
                NurseryAppFilter::RustAstHylo => {
                    let rust_cfg = RustAstSweepRunConfig {
                        episodes: episodes.max(1),
                        only_episode,
                        synth_mode,
                        self_check: effective_self_check,
                        openai_model,
                        max_turns: max_turns.max(1),
                        followup_waves,
                        run_coroner: coroner,
                    };
                    let val = run_rust_ast_nursery_sweep_value(
                        &rust_cfg,
                        &model,
                        cartridge.as_deref(),
                        worker_cmd.as_deref(),
                        &launch_options,
                    )?;
                    serde_json::to_string_pretty(&val)?
                }
                NurseryAppFilter::All => {
                    let sql_scenario_tree =
                        run_procedural_nursery_tree_sweep(&build_sql_tree_cfg())?;
                    write_md_if_requested(&sql_scenario_tree)?;
                    let rust_cfg = RustAstSweepRunConfig {
                        episodes: episodes.max(1),
                        only_episode,
                        synth_mode,
                        self_check: effective_self_check,
                        openai_model,
                        max_turns: max_turns.max(1),
                        followup_waves,
                        run_coroner: coroner,
                    };
                    let rust_ast_hylo = run_rust_ast_nursery_sweep_value(
                        &rust_cfg,
                        &model,
                        cartridge.as_deref(),
                        worker_cmd.as_deref(),
                        &launch_options,
                    )?;
                    serde_json::to_string_pretty(&CombinedNurseryAllReport {
                        sql_scenario_tree,
                        rust_ast_hylo,
                    })?
                }
            };

            if let Some(ref path) = out_json {
                std::fs::write(path, &json_txt)?;
            }
            println!("{json_txt}");
        }
        gym_cmd @ LabCommands::Gym { .. } => {
            let cfg = build_gym_run_config_from_cli(gym_cmd)?;
            execute_gym_cli_command(cfg)?;
        }
        LabCommands::Flight { action } => {
            execute_flight_subcommand(action)?;
        }
        LabCommands::Trace { action } => {
            let rendered = render_trace_subcommand(&action)?;
            print!("{rendered}");
        }
    }
    Ok(())
}

/// Lower a parsed [`LabCommands::Gym`] variant into [`crate::gym_cmd::GymRunConfig`], validating
/// `--effort` and `--agent-timeout-secs`.
pub fn build_gym_run_config_from_cli(
    command: LabCommands,
) -> Result<crate::gym_cmd::GymRunConfig> {
    let LabCommands::Gym {
        manifest_json,
        import_from_deepswe,
        deepswe_split_json,
        deepswe_tasks_dir,
        suite,
        model,
        cartridge,
        worker_cmd,
        worker_url,
        tokenizer_json,
        effort,
        max_turns,
        agent_timeout_secs,
        jobs,
        out_json,
        failures_jsonl,
        trace_jsonl,
        visit48_sidecar_dir,
        capture_bundle_dir,
        unseal_blind_83,
        turns_stream_jsonl,
        sqlite_trace_db,
        mine_siblings,
        seed,
        resume,
        patch_eval_spec,
    } = command
    else {
        bail!("expected `portia-lab gym` command");
    };

    let parsed_effort = portia_core::TmlReasoningEffort::parse_preset_or_decimal(&effort)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid --effort {effort:?}: expected none|minimal|low|medium|high|xhigh or float in [0.0, 1.0)"
            )
        })?;
    if let Some(secs) = agent_timeout_secs {
        ensure!(secs > 0, "--agent-timeout-secs must be > 0");
    }

    Ok(crate::gym_cmd::GymRunConfig {
        manifest_json,
        import_from_deepswe,
        deepswe_split_json,
        deepswe_tasks_dir,
        suite: crate::gym_cmd::GymSuiteFilter::parse_cli(&suite),
        model,
        cartridge,
        worker_cmd,
        worker_url,
        tokenizer_json,
        effort: parsed_effort,
        max_turns: max_turns.max(1),
        agent_timeout_secs_override: agent_timeout_secs,
        jobs: jobs.max(1),
        out_json,
        failures_jsonl,
        trace_jsonl,
        visit48_sidecar_dir,
        capture_bundle_dir,
        unseal_blind_83,
        turns_stream_jsonl,
        sqlite_trace_db,
        mine_siblings_k: mine_siblings,
        seed,
        resume,
        sweep_id: None,
        patch_eval_spec,
    })
}
