//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation facade (`portia-cli compile`),
//! validating the optional SQL target before invoking [`portia_compiler::cartridge_compile`].

pub use portia_compiler::cartridge_compile::*;

use anyhow::{bail, ensure, Context, Result};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{ModelFamily, QwenScaleBand, QwenTuningVariant};
use portia_sql::recipes::{elaborate_sql_scale_circuit_plan, LoweredSqlCircuitPlan};
use portia_sql::{DbTarget, SessionMutability, SqlxMultiDbBackend};
use std::fs;
use std::io::BufReader;
use std::path::Path;

pub(crate) fn resolve_compile_model(raw: &str) -> Result<ModelFamily> {
    let id = crate::model_identity::resolve_model_family(raw, None)?
        .with_context(|| format!("cannot resolve model family for {raw:?}"))?;
    Ok(ModelFamily::parse_flexible(&id)?)
}

pub(crate) fn verify_capture_model(path: &Path, model: &ModelFamily) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Identity {
        model_family: Option<ModelFamily>,
    }
    let file =
        fs::File::open(path).with_context(|| format!("opening capture {}", path.display()))?;
    let header: Identity = serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("reading model_family in {}", path.display()))?;
    let captured = header
        .model_family
        .context("--model requires model_family in --input-json")?;
    ensure!(
        model == &captured,
        "--model {} conflicts with capture model_family {}",
        model.canonical_id(),
        captured.canonical_id()
    );
    Ok(())
}

pub(crate) fn emit_plan_for_model(
    model: &ModelFamily,
    out_json: &Path,
) -> Result<LoweredSqlCircuitPlan> {
    let id = model.canonical_id();
    ensure!(
        matches!(
            model,
            ModelFamily::Qwen3_5 {
                scale: QwenScaleBand::B0_8
                    | QwenScaleBand::B2
                    | QwenScaleBand::B4
                    | QwenScaleBand::B9,
                variant: QwenTuningVariant::Base,
            }
        ),
        "unsupported --model {id}; standalone SQL plans require Qwen3.5 0.8B/2B/4B/9B Base"
    );
    let band =
        portia_rpc::resolve_qwen_scale_band(&id).context("missing Qwen architecture geometry")?;
    let (_, hidden_dim, _, _, _, router_layer) = band.architecture_tuple();
    let plan = elaborate_sql_scale_circuit_plan(Some(&id), hidden_dim, None, router_layer, None)?;
    if let Some(parent) = out_json.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    fs::write(out_json, serde_json::to_vec_pretty(&plan)?)
        .with_context(|| format!("writing circuit plan {}", out_json.display()))?;
    Ok(plan)
}

fn validate_target_database(db: Option<&Path>) -> Result<()> {
    let Some(db_path) = db else { return Ok(()) };
    let raw_db = db_path.to_string_lossy();
    let target = DbTarget::parse(&raw_db).map_err(|e| portia_sql::scrub_db_url_error(e, &raw_db))?;
    if let DbTarget::SqliteFile(ref p) = target {
        if !p.exists() {
            bail!("SQLite database file not found: {:?}", p);
        }
        if !p.is_file() {
            bail!("SQLite database path is not a regular file: {:?}", p);
        }
    }
    let backend = SqlxMultiDbBackend::open_with_mode(target, true)
        .map_err(|e| portia_sql::scrub_db_url_error(e, &raw_db))?;
    backend
        .discover_schemas_metadata()
        .map(|_| ())
        .map_err(|e| portia_sql::scrub_db_url_error(e, &raw_db))
}

pub fn compile_cartridge_for_target(
    input_json: &Path,
    db: Option<&Path>,
    mutability: SessionMutability,
    readout_mode: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    validate_target_database(db)?;
    let mut_mode = CompileSessionMutability::from_read_only(mutability.is_read_only());
    compile_cartridge_with_plan_validator(
        input_json,
        mut_mode,
        readout_mode,
        out_json,
        portia_sql::recipes::validate_sql_plan,
    )
}
