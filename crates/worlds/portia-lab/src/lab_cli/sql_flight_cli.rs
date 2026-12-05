//! CLI surface for `portia-lab sql-flight` (`deflate` over `:18880`/`:18881` or stdio Qwen worker).

use crate::nursery_cmd::{
    load_flight_config_from_report, run_sql_flight_deflate, NurseryDecodePreset,
    ProceduralTreeRunConfig, SqlDeflateAnchor, SqlFlightReportQuery,
};
use anyhow::Result;
use clap::Subcommand;
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::{CartridgeRequestSpec, WorkerEndpointSpec};
use std::path::PathBuf;

#[derive(Subcommand, Debug)]
pub enum SqlFlightSubcommand {
    /// Fork a warm SQL prefix slot on a failed room/turn, run `Deflated@K` (`K = 4..8`) whitened `CGS2` + `V_pin^perp` siblings, grade against Kripke mutant fibers in `< 50 ms`, and export `(h_pass - h_fail)` witnesses at `k_div`.
    Deflate {
        #[arg(long)]
        load_bank_json: PathBuf,
        #[arg(long)]
        from_report_json: PathBuf,
        #[arg(long)]
        episode: Option<usize>,
        #[arg(long)]
        node: Option<usize>,
        #[arg(long)]
        turn: Option<usize>,
        #[arg(long, value_enum, default_value = "payload")]
        anchor: SqlDeflateAnchor,
        #[arg(long, default_value_t = 4)]
        k_siblings: usize,
        #[arg(long, default_value_t = 1.0)]
        gamma: f64,
        #[arg(long, default_value_t = 18)]
        layer: usize,
        #[arg(long, default_value_t = 16)]
        stem_hi: usize,
        #[arg(long, default_value_t = 20261205)]
        seed: u64,
        #[arg(long, default_value = "Qwen/Qwen3.5-2B-Base")]
        model: String,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
        #[arg(long, value_enum, default_value = "wind-tunnel-rapid")]
        decode_preset: NurseryDecodePreset,
        #[arg(long)]
        witness_out_dir: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
}

pub fn execute_sql_flight_subcommand(action: SqlFlightSubcommand) -> Result<()> {
    match action {
        SqlFlightSubcommand::Deflate {
            load_bank_json,
            from_report_json,
            episode,
            node,
            turn,
            anchor,
            k_siblings,
            gamma,
            layer,
            stem_hi,
            seed,
            model,
            cartridge,
            worker_url,
            worker_cmd,
            decode_preset,
            witness_out_dir,
            out_json,
        } => {
            let worker_endpoint =
                WorkerEndpointSpec::try_from_cli(worker_url.as_deref(), worker_cmd.as_deref())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            let run_cfg = ProceduralTreeRunConfig {
                model,
                cartridge: CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref()),
                worker_endpoint,
                launch_options: WorkerLaunchOptions {
                    model_family: None,
                    allow_cartridge_model_mismatch: false,
                    trace_jsonl: None,
                },
                decode_preset,
                structural_only: true,
                ..Default::default()
            };
            let flight_cfg = load_flight_config_from_report(SqlFlightReportQuery {
                bank_path: &load_bank_json,
                report_path: &from_report_json,
                episode_index: episode,
                node_id: node,
                turn_index: turn,
                anchor,
                k_siblings,
                gamma,
                layer,
                stem_hi,
                seed,
                decode_policy: decode_preset.policy(),
                witness_out_dir,
            })?;
            let report = run_sql_flight_deflate(&run_cfg, &flight_cfg)?;
            let rendered = serde_json::to_string_pretty(&report)?;
            if let Some(path) = out_json {
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, &rendered)?;
            }
            println!("{rendered}");
            Ok(())
        }
    }
}
