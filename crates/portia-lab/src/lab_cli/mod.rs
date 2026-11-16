//! `portia-lab` CLI command definition and execution (single unified `nursery` subcommand).

mod runner;
#[cfg(test)]
mod tests;

pub use self::runner::{
    CombinedNurseryAllReport, RustAstLiveSweepSummary, RustAstSweepRunConfig,
};
use self::runner::run_rust_ast_nursery_sweep_value;
use crate::nursery_cmd::{
    parse_nursery_scale_band, run_oracle_capture_harvest_configured,
    run_procedural_nursery_tree_sweep, NurseryAppFilter, NurserySynthMode,
    OracleCaptureHarvestConfig, ProceduralTreeRunConfig, SharedRewriteTransport,
    DEFAULT_NURSERY_NODE_MAX_TURNS, DEFAULT_NURSERY_TREE_DEPTH, DEFAULT_NURSERY_TREE_SEED,
    DEFAULT_ORACLE_CAPTURE_SEED,
};
use anyhow::Result;
use clap::{Parser, Subcommand};
use portia_compiler::model_identity::{
    normalize_model_identifier, resolve_model_family, WorkerLaunchOptions,
};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "portia-lab",
    version,
    about = "Portia Lab — Unified Procedural Scenario-Tree Evaluator, Counterfactual Calibration Harvester, & Rust AST Harness (`portia-lab nursery`)",
    after_help = "Examples:\n  portia-lab nursery --self-check --episodes 8 --branch-factor 3 --jobs 4\n  portia-lab nursery --self-check --scale-band sweet-spot --episodes 8 --jobs 4\n  portia-lab nursery --model Qwen/Qwen3.5-2B-Base --episodes 8 --jobs 4 --out-json /tmp/nursery_2b.json --failures-jsonl /tmp/failures.jsonl\n  portia-lab nursery --seed 254680982294806 --only-episode 3 --only-node 14 --model Qwen/Qwen3.5-2B-Base\n  portia-lab nursery --episodes 4 --synth-user luna --jobs 4 --coroner --out-json /tmp/luna_tree.json\n  portia-lab nursery --episodes 12 --jobs 4 --oracle-capture-out /tmp/captures_08b.json"
)]
pub struct LabCli {
    #[command(subcommand)]
    pub command: LabCommands,
}

#[derive(Subcommand, Debug)]
pub enum LabCommands {
    /// Run the unified procedural $O(b^d)$ branching scenario-tree evaluator (`deterministic`, `oracle`, `luna`, `openai`), `--oracle-capture-out` calibration harvester, or `--app rust-ast` harness.
    #[command(
        name = "nursery",
        after_help = "Examples:\n  portia-lab nursery --self-check --episodes 8 --jobs 4\n  portia-lab nursery --scale-band sweet-spot --episodes 8 --branch-factor 3 --jobs 4 --failures-jsonl /tmp/failures.jsonl\n  portia-lab nursery --only-episode 2 --only-node 7 --self-check\n  portia-lab nursery --episodes 2 --synth-user luna --jobs 2 --coroner --out-json /tmp/luna_sql_tree.json\n  portia-lab nursery --episodes 12 --jobs 4 --oracle-capture-out /tmp/on_policy_captures.json"
    )]
    Nursery {
        #[arg(long, default_value_t = 8)]
        episodes: usize,
        #[arg(long, default_value = "sql")]
        app: String,
        #[arg(long, default_value = "deterministic")]
        synth_user: String,
        #[arg(long, default_value = "stratified")]
        scale_band: String,
        #[arg(long)]
        self_check: bool,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        only_episode: Option<usize>,
        #[arg(long)]
        only_node: Option<usize>,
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
        #[arg(long)]
        oracle_capture_out: Option<PathBuf>,
        #[arg(long)]
        target_layer: Option<usize>,
        #[arg(long, default_value_t = 1)]
        jobs: usize,
    },
}

pub fn execute_lab_command(command: LabCommands) -> Result<()> {
    match command {
        LabCommands::Nursery {
            episodes,
            app,
            synth_user,
            scale_band,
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
            oracle_capture_out,
            target_layer,
            jobs,
        } => {
            let model = normalize_model_identifier(&model);
            let launch_options = WorkerLaunchOptions {
                model_family,
                allow_cartridge_model_mismatch,
                trace_jsonl,
            };
            let parsed_scale_band = parse_nursery_scale_band(&scale_band)?;
            let synth_mode: NurserySynthMode = synth_user.parse()?;
            let rewriter =
                SharedRewriteTransport::from_synth_mode(synth_mode, openai_model.as_deref())?;

            if let Some(ref capture_out_path) = oracle_capture_out {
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
                    episodes: episodes.max(1),
                    seed: seed.unwrap_or(DEFAULT_ORACLE_CAPTURE_SEED),
                    scale_band: parsed_scale_band,
                    target_layer,
                    jobs: jobs.max(1),
                    rewriter,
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

            let app_filter: NurseryAppFilter = app.parse()?;
            let effective_self_check = self_check || synth_mode == NurserySynthMode::Oracle;

            let build_sql_tree_cfg = || ProceduralTreeRunConfig {
                model: model.clone(),
                cartridge: cartridge.clone(),
                worker_cmd: worker_cmd.clone(),
                launch_options: launch_options.clone(),
                seed: seed.unwrap_or(DEFAULT_NURSERY_TREE_SEED),
                scale_band: parsed_scale_band,
                episodes: episodes.max(1),
                only_episode,
                only_node,
                branch_factor: branch_factor.unwrap_or(3).clamp(1, 4),
                max_depth: user_turns
                    .unwrap_or(if followup_waves > 0 {
                        1 + followup_waves
                    } else {
                        DEFAULT_NURSERY_TREE_DEPTH
                    })
                    .clamp(1, 7),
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

            let json_txt = match app_filter {
                NurseryAppFilter::Sql => {
                    let report = run_procedural_nursery_tree_sweep(&build_sql_tree_cfg())?;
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
    }
    Ok(())
}
