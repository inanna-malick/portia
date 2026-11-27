//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation facade (`portia-cli compile`),
//! validating the optional SQL target before invoking [`portia_compiler::cartridge_compile`].

pub use portia_compiler::cartridge_compile::*;

use anyhow::{bail, Result};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_sql::{DbTarget, SessionMutability, SqlxMultiDbBackend};
use std::path::Path;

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
