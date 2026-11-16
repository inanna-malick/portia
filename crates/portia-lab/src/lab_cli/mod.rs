//! `portia-lab` CLI command definitions and execution (`nursery`, `sql-matrix`, and `wild-sql`).

mod runner;
#[cfg(test)]
mod tests;

use self::runner::run_nursery_mode;
use crate::nursery_cmd::{
    build_nursery_sweep_coordinates, run_oracle_capture_harvest_configured, run_sql_matrix,
    run_wild_sql, BranchingBeamConfig, LiveGeneratorSweepConfig, NurseryAppFilter,
    NurseryCoordPartition, NurserySynthMode, OracleCaptureHarvestConfig, SqlMatrixRunConfig,
    WildSqlRunConfig, DEFAULT_SQL_MATRIX_MAX_TURNS, DEFAULT_SQL_MATRIX_SEED,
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
    about = "Portia Lab — Nursery Counterexample Sweeps, Synthetic User Beam Trees, & Portable SQL Matrix Benchmarks (`SHOW TABLES;` / `DESCRIBE`)",
    after_help = "Examples:\n  portia-lab nursery --episodes 8\n  portia-lab nursery --episodes 2 --synth-user luna --out-json /tmp/luna_sql_tree.json\n  portia-lab sql-matrix --self-check"
)]
pub struct LabCli {
    #[command(subcommand)]
    pub command: LabCommands,
}

#[derive(Subcommand, Debug)]
pub enum LabCommands {
    /// Run a Culture Mind Nursery evaluation & counterexample-harvest sweep (`SqlSteward` + `RustAstHylo`) across the 3-tuple lattice.
    #[command(
        name = "nursery",
        after_help = "Examples:\n  portia-lab nursery --episodes 8\n  portia-lab nursery --episodes 2 --synth-user luna --out-json /tmp/luna_sql_tree.json\n  portia-lab nursery --episodes 4 --app sql --synth-user luna --beam-width 2 --dynamic-schemas --out-json /tmp/luna_beam.json"
    )]
    Nursery {
        #[arg(long, default_value_t = 8)]
        episodes: usize,
        #[arg(long, default_value = "sql")]
        app: String,
        #[arg(long, default_value = "oracle")]
        synth_user: String,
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
        #[arg(long, default_value_t = 8)]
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
        dynamic_schemas: bool,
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
    /// Run the pure-Rust `portia_nursery::sql_matrix` portable SQL scenario matrix (`SHOW TABLES;` / `DESCRIBE` discovery) through `LiveSqlSessionDriver` + `StdioQwenWorkerClient`.
    #[command(
        name = "sql-matrix",
        after_help = "Examples:\n  portia-lab sql-matrix --self-check\n  portia-lab sql-matrix --model Qwen/Qwen3.5-2B-Base --jobs 4 --stride 8 --max-read-cells 24 --out-json /tmp/matrix_2b_base.json"
    )]
    SqlMatrix {
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
        model: String,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long, default_value_t = DEFAULT_SQL_MATRIX_SEED)]
        seed: u64,
        #[arg(long, default_value_t = 1)]
        stride: usize,
        #[arg(long, default_value_t = 0)]
        max_read_cells: usize,
        #[arg(long, default_value_t = 0)]
        max_gov_cells: usize,
        #[arg(long, default_value_t = 0)]
        max_repl_sessions: usize,
        #[arg(long, default_value_t = 1)]
        jobs: usize,
        #[arg(long, default_value_t = DEFAULT_SQL_MATRIX_MAX_TURNS)]
        max_turns: usize,
        #[arg(long)]
        worker_cmd: Option<String>,
        #[arg(long)]
        trace_jsonl: Option<PathBuf>,
        #[arg(long)]
        self_check: bool,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Run the 24-episode `portia_nursery::wild_sql` messy-SQLite benchmark (`WITHOUT ROWID`, quoted keywords, `NULL` aggregates, 3-table FK joins) through `LiveSqlSessionDriver`.
    #[command(
        name = "wild-sql",
        after_help = "Examples:\n  portia-lab wild-sql --self-check\n  portia-lab wild-sql --model Qwen/Qwen3.5-2B-Base --jobs 4 --out-json /tmp/wild_sql_2b.json"
    )]
    WildSql {
        #[arg(long, default_value = "Qwen/Qwen3.5-0.8B-Base")]
        model: String,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        jobs: usize,
        #[arg(long, default_value_t = DEFAULT_SQL_MATRIX_MAX_TURNS)]
        max_turns: usize,
        #[arg(long)]
        worker_cmd: Option<String>,
        #[arg(long)]
        trace_jsonl: Option<PathBuf>,
        #[arg(long)]
        self_check: bool,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
}

pub fn execute_lab_command(command: LabCommands) -> Result<()> {
    match command {
        LabCommands::Nursery {
            episodes,
            app,
            synth_user,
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
            dynamic_schemas,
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
                    target_layer,
                    jobs: jobs.max(1),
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
            let synth_mode: NurserySynthMode = synth_user.parse()?;
            let sweep_cfg = LiveGeneratorSweepConfig {
                episodes: episodes.max(1),
                app_filter,
                synth_mode,
                openai_model,
                max_turns: max_turns.max(1),
                followup_waves,
                run_coroner: coroner,
            };
            let coords = build_nursery_sweep_coordinates(
                NurseryCoordPartition::HeldOutEval,
                sweep_cfg.episodes,
                sweep_cfg.app_filter,
            );
            let beam_cfg = BranchingBeamConfig {
                branch_factor: branch_factor
                    .unwrap_or(if synth_mode == NurserySynthMode::Luna { 3 } else { 1 })
                    .clamp(1, 3),
                beam_width: beam_width.filter(|&k| k > 0),
                max_user_turns: user_turns
                    .unwrap_or(if synth_mode == NurserySynthMode::Luna {
                        6
                    } else {
                        1 + followup_waves
                    })
                    .max(1),
                max_agent_steps_per_user_turn: sweep_cfg.max_turns,
                max_total_nodes: max_nodes.max(1),
                luna_concurrency: luna_concurrency.max(1),
            };
            let use_sql_beam = synth_mode == NurserySynthMode::Luna
                || (app_filter == NurseryAppFilter::SqlSteward
                    && (branch_factor.is_some()
                        || beam_width.is_some()
                        || user_turns.is_some()
                        || dynamic_schemas));

            let json_txt = run_nursery_mode(
                &sweep_cfg,
                &coords,
                beam_cfg,
                use_sql_beam,
                dynamic_schemas,
                &model,
                cartridge.as_deref(),
                worker_cmd.as_deref(),
                &launch_options,
            )?;
            if let Some(ref path) = out_json {
                std::fs::write(path, &json_txt)?;
            }
            println!("{json_txt}");
        }
        LabCommands::SqlMatrix {
            model,
            cartridge,
            seed,
            stride,
            max_read_cells,
            max_gov_cells,
            max_repl_sessions,
            jobs,
            max_turns,
            worker_cmd,
            trace_jsonl,
            self_check,
            out_json,
        } => {
            let config = SqlMatrixRunConfig {
                model: normalize_model_identifier(&model),
                cartridge,
                seed,
                stride,
                max_read_cells,
                max_gov_cells,
                max_repl_sessions,
                jobs,
                max_turns,
                self_check,
                worker_cmd,
                trace_jsonl,
            };
            let report = run_sql_matrix(&config)?;
            let json_txt = report.to_json_pretty()?;
            if let Some(path) = out_json {
                std::fs::write(path, &json_txt)?;
            }
            println!("{json_txt}");
        }
        LabCommands::WildSql {
            model,
            cartridge,
            jobs,
            max_turns,
            worker_cmd,
            trace_jsonl,
            self_check,
            out_json,
        } => {
            let config = WildSqlRunConfig {
                model: normalize_model_identifier(&model),
                cartridge,
                jobs,
                max_turns,
                self_check,
                worker_cmd,
                trace_jsonl,
            };
            let report = run_wild_sql(&config)?;
            let json_txt = report.to_json_pretty()?;
            if let Some(path) = out_json {
                std::fs::write(path, &json_txt)?;
            }
            println!("{json_txt}");
        }
    }
    Ok(())
}
