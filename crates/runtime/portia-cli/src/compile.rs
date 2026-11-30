//! Pure-Rust Clarabel SOCP + `faer` weight-cartridge compilation facade (`portia-cli compile`),
//! validating the optional SQL target before invoking [`portia_compiler::cartridge_compile`].

pub use portia_compiler::cartridge_compile::*;

use anyhow::{anyhow, bail, ensure, Context, Result};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{ModelFamily, ModelSourceSpec, QwenScaleBand, QwenTuningVariant};
use portia_sql::recipes::{elaborate_sql_scale_circuit_plan, LoweredSqlCircuitPlan};
use portia_sql::{DbTarget, SessionMutability, SqlxMultiDbBackend};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

const COMPILE_MODEL_HELP: &str = "pass a supported --model ID/alias (0.8b-base, 2b-base, 4b-base, or 9b-base), or fix the snapshot config.json";

pub(crate) fn compile_model_source(raw: &str) -> Result<ModelSourceSpec> {
    ensure!(!raw.is_empty(), "empty --model; {COMPILE_MODEL_HELP}");
    ensure!(
        raw == raw.trim(),
        "--model has leading or trailing whitespace: {raw:?}"
    );
    let cwd = std::env::current_dir().context("resolving the working directory for --model")?;
    let candidate = cwd.join(raw);
    let is_dir = match fs::metadata(&candidate) {
        Ok(metadata) => metadata.is_dir(),
        Err(err) if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => false,
        Err(err) => return Err(err).with_context(|| format!("checking --model {raw:?}")),
    };
    if is_dir {
        let path =
            fs::canonicalize(candidate).with_context(|| format!("resolving --model {raw:?}"))?;
        let snapshot = path
            .to_str()
            .context("--model snapshot path is not UTF-8")?;
        ensure!(
            snapshot == snapshot.trim_end(),
            "resolved --model path has trailing whitespace: {snapshot:?}"
        );
        return ModelSourceSpec::parse_wire_strict(snapshot).map_err(Into::into);
    }
    ensure!(
        !ModelSourceSpec::looks_like_filesystem_path(raw),
        "not a snapshot directory: {raw}; {COMPILE_MODEL_HELP}"
    );
    ModelSourceSpec::parse_with_base_dir(raw, &cwd, false)
        .with_context(|| format!("invalid compile --model {raw:?}; {COMPILE_MODEL_HELP}"))
}

pub(crate) fn plan_for_model(source: &ModelSourceSpec) -> Result<LoweredSqlCircuitPlan> {
    use crate::model_identity::{resolve_model_family, ModelIdentityError};

    let family = match source {
        ModelSourceSpec::CatalogFamily(family) => family.clone(),
        ModelSourceSpec::HfRepo(repo) => bail!(
            "unsupported --model {}; {COMPILE_MODEL_HELP}",
            repo.as_str()
        ),
        ModelSourceSpec::LocalCheckpointDir { path, .. } => {
            let path = path.as_path();
            ensure!(
                path.join("config.json").is_file(),
                "expected a regular config.json in {}; {COMPILE_MODEL_HELP}",
                path.display()
            );
            let hint = || {
                format!(
                    "cannot resolve compile --model snapshot {}; {COMPILE_MODEL_HELP}",
                    path.display()
                )
            };
            let snapshot = path
                .to_str()
                .context("--model snapshot path is not UTF-8")?;
            resolve_model_family(snapshot, None)
                .map_err(|err| {
                    if let Some(ModelIdentityError::ModelFamilyConflict {
                        declared,
                        discovered,
                    }) = err.downcast_ref()
                    {
                        anyhow!("conflicting snapshot identities: {declared} and {discovered}")
                    } else {
                        err
                    }
                })
                .with_context(hint)?
                .with_context(hint)?
        }
    };
    let id = family.canonical_id();
    ensure!(
        matches!(
            family,
            ModelFamily::Qwen3_5 {
                scale: QwenScaleBand::B0_8
                    | QwenScaleBand::B2
                    | QwenScaleBand::B4
                    | QwenScaleBand::B9,
                variant: QwenTuningVariant::Base,
            }
        ),
        "unsupported --model {id}; {COMPILE_MODEL_HELP}"
    );
    let band =
        portia_rpc::resolve_qwen_scale_band(&id).context("missing Qwen architecture geometry")?;
    let geometry = band.geometry();
    let layers = geometry.num_layers;
    let hidden_dim = geometry.hidden_dim;
    let intermediate = geometry.base_intermediate_size;
    let router_layer = geometry.router_layer();
    if let Some(path) = source.local_checkpoint_dir() {
        let config = portia_compiler::Qwen35CheckpointConfig::from_checkpoint_dir(path.as_path())
            .with_context(|| {
            format!("invalid snapshot for compile --model {id}; {COMPILE_MODEL_HELP}")
        })?;
        let config_path = path.as_path().join("config.json");
        let raw: serde_json::Value = serde_json::from_reader(fs::File::open(&config_path)?)
            .with_context(|| format!("reading model types from {}", config_path.display()))?;
        if let Some(tag) = raw.pointer("/text_config/model_type") {
            ensure!(
                tag.as_str().is_some_and(|kind| !kind.trim().is_empty()),
                "text_config.model_type must be a nonempty string; {COMPILE_MODEL_HELP}"
            );
        }
        let declarations = crate::model_identity::provenance::extract_raw_config_model_types(&raw);
        for model_type in declarations.iter().chain(&config.model_type) {
            ensure!(["qwen3_5", "qwen3_5_text"].iter().any(|kind| model_type.eq_ignore_ascii_case(kind)),
                "snapshot model_type {model_type:?} is not a supported dense Qwen3.5 architecture; {COMPILE_MODEL_HELP}");
        }
        let geometry = (
            config.num_hidden_layers,
            config.d_model,
            config.base_intermediate_size,
        );
        ensure!(geometry == (layers, hidden_dim, intermediate),
            "snapshot geometry (layers, hidden_size, intermediate_size) {geometry:?} does not match {id}: expected ({layers}, {hidden_dim}, {intermediate}); {COMPILE_MODEL_HELP}");
    }
    elaborate_sql_scale_circuit_plan(Some(&id), hidden_dim, None, router_layer, None)
        .map_err(Into::into)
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
