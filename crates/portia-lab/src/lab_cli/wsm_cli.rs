//! `portia-lab wsm` subcommands for unbounded live per-epoch category streaming, `0.6B` onset-cue
//! & `bf16` physical gates, and sealed untouched WSM scorer execution (`lab_cli::wsm_cli`, `Brick 2B6`).

use anyhow::Result;
use clap::Subcommand;
use std::path::PathBuf;

#[derive(Subcommand, Debug, Clone)]
pub enum WsmSubcommand {
    /// Stream lazy `Category I / II` twins with live `--watch-cartridge` hot-reload into `epochs/epoch_NNNN_<sha8>/`.
    Stream {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        watch_cartridge: Option<PathBuf>,
        #[arg(long)]
        max_items: Option<usize>,
        #[arg(long, default_value_t = false)]
        independent_renderer: bool,
    },
    /// Run the `0.6B` onset-cue continuation falsifier (`StockFree | ValidActionOnset | NeutralCue` + `64` tok).
    CueFalsifier {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
        model: String,
        #[arg(long, default_value_t = 24)]
        roots: usize,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Run the physical `bf16` silent-prefix & `Delta x_0 + W_1(x_1 - x_0)` restoration gate.
    Bf16Gate {
        #[arg(long)]
        stock_dir: PathBuf,
        #[arg(long)]
        zero_widen_dir: PathBuf,
        #[arg(long)]
        active_dir: PathBuf,
        #[arg(long)]
        sham_dir: Option<PathBuf>,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Run preflight + untouched external WSM scorer inside a `0700` sealed custody directory (`aggregate-only` output).
    CustodyEval {
        #[arg(long)]
        wsm_repo_dir: PathBuf,
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        custody_root: PathBuf,
        #[arg(long)]
        campaign_id: String,
        #[arg(long)]
        arm_slug: String,
        #[arg(long)]
        suite: String,
        #[arg(long, default_value = "row_a1_static_checkpoint")]
        row_kind: String,
        #[arg(long)]
        out_aggregate_json: PathBuf,
    },
}

pub fn execute_wsm_subcommand(_sub: WsmSubcommand) -> Result<()> {
    todo!("Brick 2B6: execute_wsm_subcommand dispatch")
}
