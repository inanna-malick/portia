//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation facade (`portia-cli compile`),
//! bridging `portia_sql` target schema discovery onto [`portia_compiler::cartridge_compile`].

pub use portia_compiler::cartridge_compile::*;

use anyhow::{bail, Result};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{Mode, TableSchema};
use portia_sql::{DbTarget, SessionMutability, SqlxMultiDbBackend};
use std::path::Path;

fn discover_target_tables(db: Option<&Path>) -> Result<Option<Vec<TableSchema>>> {
    let Some(db_path) = db else { return Ok(None) };
    let raw_db = db_path.to_string_lossy();
    let target = DbTarget::parse(&raw_db)
        .map_err(|e| portia_sql::scrub_db_url_error(e, &raw_db))?;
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
        .map(Some)
        .map_err(|e| portia_sql::scrub_db_url_error(e, &raw_db))
}

pub fn specialize_regime_for_compile_target(
    db: Option<&Path>,
    mutability: SessionMutability,
) -> Result<Vec<Mode>> {
    Ok(specialize_regime_and_columns_for_compile_target(db, None, mutability)?.active_modes)
}

pub fn specialize_regime_and_columns_for_compile_target(
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
) -> Result<SpecializedRegimeSummary> {
    specialize_regime_and_columns_with_bindings(
        db,
        regime_json,
        mutability,
        &SchemaColumnBindings::default(),
    )
}

pub fn specialize_regime_and_columns_with_bindings(
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    bindings: &SchemaColumnBindings,
) -> Result<SpecializedRegimeSummary> {
    let tables = discover_target_tables(db)?;
    let mut_mode = CompileSessionMutability::from_read_only(mutability.is_read_only());
    specialize_regime_and_columns_with_tables(tables.as_deref(), regime_json, mut_mode, bindings)
}

pub fn compile_cartridge_for_target(
    input_json: &Path,
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    readout_mode: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    compile_cartridge_for_target_with_bindings(
        input_json,
        db,
        regime_json,
        mutability,
        &SchemaColumnBindings::default(),
        readout_mode,
        out_json,
    )
}

pub fn compile_cartridge_for_target_with_bindings(
    input_json: &Path,
    db: Option<&Path>,
    regime_json: Option<&Path>,
    mutability: SessionMutability,
    bindings: &SchemaColumnBindings,
    readout_mode: TargetReadoutPolicy,
    out_json: &Path,
) -> Result<(WireCartridgeManifestJson, CompileProvenanceReceipt)> {
    let tables = discover_target_tables(db)?;
    let mut_mode = CompileSessionMutability::from_read_only(mutability.is_read_only());
    compile_cartridge_for_tables_with_bindings(
        input_json,
        tables.as_deref(),
        regime_json,
        mut_mode,
        bindings,
        readout_mode,
        out_json,
    )
}
