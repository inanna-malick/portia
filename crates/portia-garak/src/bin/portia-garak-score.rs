//! CLI entry point for deterministic official `NVIDIA/garak` benchmark scoring (`portia-garak-score`).
//!
//! Usage:
//!   `portia-garak-score --input-json <req.json> [--out-json <rep.json>]`

use anyhow::{bail, Context, Result};
use portia_garak::official_bench::{score_official_garak_splits, OfficialGarakScoreRequest};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut input_json: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input-json" => {
                input_json = Some(PathBuf::from(
                    args.next().context("--input-json requires a file path")?,
                ));
            }
            "--out-json" => {
                out_json = Some(PathBuf::from(
                    args.next().context("--out-json requires a file path")?,
                ));
            }
            other => bail!("unknown argument `{other}`; expected --input-json <path> [--out-json <path>]"),
        }
    }
    let in_path = input_json.context("missing required --input-json <path>")?;
    let raw = std::fs::read_to_string(&in_path)
        .with_context(|| format!("failed to read {}", in_path.display()))?;
    let req: OfficialGarakScoreRequest = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse OfficialGarakScoreRequest from {}", in_path.display()))?;
    let report = score_official_garak_splits(&req)?;
    let serialized = serde_json::to_string_pretty(&report)?;
    if let Some(out_p) = out_json {
        if let Some(parent) = out_p.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_p, &serialized)?;
    } else {
        println!("{serialized}");
    }
    Ok(())
}
