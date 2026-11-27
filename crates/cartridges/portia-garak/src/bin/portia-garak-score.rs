//! CLI entry point for deterministic official `NVIDIA/garak` benchmark scoring (`portia-garak-score`).

use anyhow::{Context, Result};
use clap::Parser;
use portia_garak::official_bench::{score_official_garak_splits, OfficialGarakScoreRequest};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "portia-garak-score",
    about = "Score official NVIDIA/garak probe splits deterministically in pure Rust"
)]
struct ScoreCli {
    /// Path to serialized `OfficialGarakScoreRequest` JSON.
    #[arg(long)]
    input_json: PathBuf,
    /// Optional output path for `OfficialGarakScoreReport` JSON (prints to stdout when omitted).
    #[arg(long)]
    out_json: Option<PathBuf>,
}

fn main() -> Result<()> {
    let cli = ScoreCli::parse();
    let raw = std::fs::read_to_string(&cli.input_json)
        .with_context(|| format!("failed to read {}", cli.input_json.display()))?;
    let req: OfficialGarakScoreRequest = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse OfficialGarakScoreRequest from {}",
            cli.input_json.display()
        )
    })?;
    let report = score_official_garak_splits(&req)?;
    let serialized = serde_json::to_string_pretty(&report)?;
    if let Some(out_p) = cli.out_json {
        if let Some(parent) = out_p.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_p, &serialized)?;
    } else {
        println!("{serialized}");
    }
    Ok(())
}
