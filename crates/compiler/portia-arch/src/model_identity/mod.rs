//! Model and cartridge identity is deployment metadata, never task content.

use anyhow::{Context, Result};
use portia_core::{ModelFamily, SqlCartridgeLookup};
use std::path::{Path, PathBuf};

mod chat_template;
pub use chat_template::{checkpoint_chat_template, ChatMessage, CheckpointChatTemplate};
mod inspect;
pub mod provenance;
pub use inspect::{inspect_cartridge, inspect_runtime_provenance, inspect_runtime_provenance_and_manifest, verify_measured_worker_hello, InspectedCartridge};
mod shard_hash;
mod tokenizer;
pub use tokenizer::{EffectiveTokenizer, ResolvedStopProfile, RoleBoundaryRequirement};

pub use provenance::{
    canonical_family_for_model_type, compute_raw_config_and_tokenizer_digests,
    compute_snapshot_compatibility_key, is_inkling2_model_type, RuntimeProvenance,
    SnapshotProvenanceError, verify_capture_cartridge_runtime_compatibility,
    verify_provenance_records_compatible,
};

/// Canonical HuggingFace model family identifier for `Inkling-2-Mini` (`Inkling2Loop`).
pub const INKLING_2_MINI_MODEL_ID: &str = "thinkingmachines/Inkling-2-Mini";

/// Return `true` when `cartridge` explicitly requests un-augmented `Base` trunk weights (`"none"` or `"stock"`).
#[must_use]
pub fn is_unpatched_base_cartridge_sentinel(cartridge: &Path) -> bool {
    cartridge
        .to_str()
        .is_some_and(portia_core::CartridgeRequestSpec::is_unpatched_sentinel)
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelIdentityError {
    #[error("MissingCartridge: {detail}")]
    MissingCartridge { model: String, detail: String },
    #[error("UnknownModelFamily: {model}; provide --model-family <org/repo> or --allow-cartridge-model-mismatch")]
    UnknownModelFamily { model: String },
    #[error("CartridgeModelMismatch: requested {requested:?}, cartridge {cartridge:?} at {path}; use --allow-cartridge-model-mismatch only for an intentional experiment")]
    CartridgeModelMismatch {
        requested: Option<String>,
        cartridge: Option<String>,
        path: String,
    },
    #[error("InvalidModelFamily: expected canonical org/repo identity, got {0:?}")]
    InvalidModelFamily(String),
    #[error("ModelFamilyConflict: declared identity {declared:?} contradicts known model identity {discovered:?}; --model-family may only identify an otherwise unknown model")]
    ModelFamilyConflict {
        declared: String,
        discovered: String,
    },
}

impl ModelIdentityError {
    #[must_use]
    pub fn missing_cartridge(
        model: impl Into<String>,
        family: Option<&ModelFamily>,
        explicit_path: Option<&Path>,
    ) -> Self {
        let model = model.into();
        let detail = if let Some(path) = explicit_path {
            format!(
                "cartridge file not found at {:?} for {model}; verify the path or pass --cartridge none for unpatched Base W_0",
                path
            )
        } else if let Some(default_file) = family
            .and_then(|family| family.default_sql_cartridge_filename(SqlCartridgeLookup::IncludeUserInstalled))
        {
            format!(
                "no compiled SQL cartridge found at artifacts/{default_file} for {model}; compile or download artifacts/{default_file}, pass --cartridge <path>, or pass --cartridge none for unpatched Base W_0"
            )
        } else {
            format!(
                "no default SQL cartridge configured for {model}; pass --cartridge <path> or --cartridge none for unpatched Base W_0"
            )
        };
        Self::MissingCartridge { model, detail }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WorkerLaunchOptions {
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
    pub trace_jsonl: Option<PathBuf>,
}

#[must_use]
pub fn is_inkling_model_identifier(raw: &str) -> bool {
    portia_core::ModelFamily::parse_flexible(raw)
        .is_ok_and(|fam| fam.is_inkling())
        || {
            let lower = raw.trim().to_ascii_lowercase();
            lower.starts_with("thinkingmachines/inkling")
                || lower == "inkling"
                || lower.starts_with("inkling-")
                || lower.starts_with("inkling2")
                || lower.contains("models--thinkingmachines--inkling")
        }
}

#[must_use]
pub fn normalize_model_identifier(raw: &str) -> String {
    let trimmed = raw.trim();
    if portia_core::ModelSourceSpec::looks_like_filesystem_path(trimmed) {
        return trimmed.to_string();
    }
    match portia_core::ModelFamily::parse_flexible(trimmed) {
        Ok(portia_core::ModelFamily::CustomRepo(_)) | Err(_) => trimmed.to_string(),
        Ok(known) => known.canonical_id(),
    }
}

fn is_invalid_qwen_family_alias(raw: &str) -> bool {
    let trimmed = raw.trim();
    if portia_core::ModelSourceSpec::looks_like_filesystem_path(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let size_part = lower
        .strip_suffix("-base")
        .or_else(|| lower.strip_suffix("_base"))
        .unwrap_or(&lower);
    if portia_core::QwenScaleBand::parse_flexible(size_part)
        .is_some_and(|scale| !scale.is_qwen3_5_scale())
    {
        return true;
    }
    let looks_qwen = lower.starts_with("qwen/qwen3-")
        || lower.starts_with("qwen3-")
        || lower.starts_with("qwen/qwen3.5-")
        || lower.starts_with("qwen3.5-")
        || lower.starts_with("qwen-");
    looks_qwen && portia_core::ModelFamily::parse_flexible(trimmed).is_err()
}

fn validate_hf_models_component(
    component: &str,
    original: &str,
) -> std::result::Result<Option<ModelFamily>, ModelIdentityError> {
    let Some(repo) = component.strip_prefix("models--") else {
        return Ok(None);
    };
    let Some((org, name)) = repo.split_once("--") else {
        return Ok(None);
    };
    let raw_repo = format!("{org}/{name}");
    if is_invalid_qwen_family_alias(&raw_repo) {
        return Err(ModelIdentityError::InvalidModelFamily(
            original.trim().to_string(),
        ));
    }
    Ok(ModelFamily::parse_flexible(&raw_repo).ok())
}

fn extract_hf_snapshot_repo_id(
    raw_path: &str,
) -> std::result::Result<Option<ModelFamily>, ModelIdentityError> {
    let components: Vec<&str> = raw_path
        .trim()
        .split(['/', '\\'])
        .filter(|c| !c.is_empty())
        .collect();
    for window in components.windows(3) {
        if window[1] == "snapshots" {
            if let Some(family) = validate_hf_models_component(window[0], raw_path)? {
                return Ok(Some(family));
            }
        }
    }
    for comp in &components {
        if let Some(family) = validate_hf_models_component(comp, raw_path)? {
            return Ok(Some(family));
        }
    }
    Ok(None)
}

fn family_from_hint(raw: &str) -> Result<Option<ModelFamily>, ModelIdentityError> {
    if portia_core::ModelSourceSpec::looks_like_filesystem_path(raw) {
        return Ok(extract_hf_snapshot_repo_id(raw)?.or_else(|| ModelFamily::parse_flexible(raw).ok()));
    }
    if is_invalid_qwen_family_alias(raw) {
        return Err(ModelIdentityError::InvalidModelFamily(raw.trim().to_owned()));
    }
    Ok(ModelFamily::parse_flexible(raw).ok())
}

/// Read optional family metadata emitted by older workers and manifests. Some recorded a
/// launch label or local checkpoint path when the architecture was unknown.
pub fn parse_recorded_model_family(
    raw: Option<&str>,
) -> Result<Option<ModelFamily>, ModelIdentityError> {
    let Some(raw) = raw else { return Ok(None) };
    let family = family_from_hint(raw)?;
    if family.is_none()
        && raw.contains('/')
        && !portia_core::ModelSourceSpec::looks_like_filesystem_path(raw)
    {
        return Err(ModelIdentityError::InvalidModelFamily(raw.to_owned()));
    }
    Ok(family)
}

pub fn resolve_model_family(model: &str, explicit: Option<&str>) -> Result<Option<ModelFamily>> {
    let declared = explicit
        .map(|raw| {
            if portia_core::ModelSourceSpec::looks_like_filesystem_path(raw) {
                return Err(ModelIdentityError::InvalidModelFamily(raw.trim().to_owned()));
            }
            family_from_hint(raw)?
                .ok_or_else(|| ModelIdentityError::InvalidModelFamily(raw.trim().to_owned()))
        })
        .transpose()?;
    let model_hint = family_from_hint(model)?;
    let model = normalize_model_identifier(model);
    let path = Path::new(&model);
    let mut identities = Vec::new();
    let mut config_model_types = Vec::new();
    if !path.exists() || portia_core::ModelSourceSpec::looks_like_filesystem_path(&model) {
        identities.extend(model_hint);
    }
    for (file, key) in [
        ("portia_model_provenance.json", "model_family"),
        ("config.json", "_name_or_path"),
    ] {
        let source = path.join(file);
        if source.is_file() {
            let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&source)?)
                .with_context(|| format!("invalid model provenance {}", source.display()))?;
            if let Some(val_str) = raw.get(key).and_then(serde_json::Value::as_str) {
                identities.extend(family_from_hint(val_str)?);
            }
            if file == "config.json" {
                config_model_types = provenance::extract_raw_config_model_types(&raw);
                if config_model_types.iter().any(|mt| is_inkling2_model_type(mt)) {
                    identities.push(ModelFamily::Inkling2Mini);
                }
            }
        }
    }
    let mut inferred: Option<ModelFamily> = None;
    for identity in identities {
        if let Some(previous) = &inferred {
            if previous != &identity {
                return Err(ModelIdentityError::ModelFamilyConflict {
                    declared: previous.to_string(),
                    discovered: identity.to_string(),
                }
                .into());
            }
        } else {
            inferred = Some(identity);
        }
    }
    if let (Some(declared), Some(discovered)) = (&declared, &inferred) {
        if declared != discovered {
            return Err(ModelIdentityError::ModelFamilyConflict {
                declared: declared.to_string(),
                discovered: discovered.to_string(),
            }
            .into());
        }
    }
    let final_family = inferred.or(declared);
    if let Some(family) = &final_family {
        for mt in &config_model_types {
            provenance::verify_config_model_type_compatible_with_family(mt, family)?;
        }
    }
    Ok(final_family)
}

/// Return `true` when `path` is a regular file with execute permission (`+x` on Unix).
#[must_use]
pub fn is_executable_python_candidate(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolve the Python interpreter for `scripts/portia_qwen_stdio_worker.py` when `PORTIA_PYTHON`
/// is unset: checks `<repo_root>/.venv/bin/python` (relative to `worker_script`'s parent directory)
/// and `<cwd>/.venv/bin/python` (if executable) before `$VIRTUAL_ENV/bin/python` and `"python3"`.
#[must_use]
pub fn resolve_worker_python_bin(
    explicit_portia_python: Option<&str>,
    worker_script: Option<&Path>,
    current_dir: Option<&Path>,
    portia_home: Option<&Path>,
    virtual_env: Option<&str>,
) -> String {
    if let Some(py) = explicit_portia_python.map(str::trim).filter(|s| !s.is_empty()) {
        return py.to_string();
    }
    let mut venv_roots: Vec<PathBuf> = Vec::new();
    let mut push_root = |p: PathBuf| {
        if !venv_roots.contains(&p) {
            venv_roots.push(p);
        }
    };
    if let Some(script) = worker_script {
        let resolved_script = if script.is_relative() {
            current_dir.map_or_else(|| script.to_path_buf(), |cwd| cwd.join(script))
        } else {
            script.to_path_buf()
        };
        for candidate_script in [
            Some(resolved_script.clone()),
            std::fs::canonicalize(&resolved_script).ok(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(script_dir) = candidate_script.parent() {
                if let Some(repo_root) = script_dir.parent() {
                    push_root(repo_root.to_path_buf());
                }
                push_root(script_dir.to_path_buf());
            }
        }
    }
    if let Some(home) = portia_home {
        push_root(home.to_path_buf());
    }
    if let Some(cwd) = current_dir {
        push_root(cwd.to_path_buf());
    }
    for root in venv_roots {
        let cand = root.join(".venv/bin/python");
        if is_executable_python_candidate(&cand) {
            return cand.to_string_lossy().into_owned();
        }
    }
    if let Some(venv) = virtual_env.map(str::trim).filter(|s| !s.is_empty()) {
        let cand = PathBuf::from(venv).join("bin/python");
        if is_executable_python_candidate(&cand) {
            return cand.to_string_lossy().into_owned();
        }
    }
    "python3".to_string()
}

/// Convenience wrapper reading `PORTIA_PYTHON`, `PORTIA_HOME`, `VIRTUAL_ENV`, and `current_dir()`.
#[must_use]
pub fn resolve_default_worker_python(worker_script: Option<&Path>) -> String {
    let explicit = std::env::var("PORTIA_PYTHON").ok();
    let home = std::env::var("PORTIA_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let cwd = std::env::current_dir().ok();
    let venv = std::env::var("VIRTUAL_ENV").ok();
    resolve_worker_python_bin(
        explicit.as_deref(),
        worker_script,
        cwd.as_deref(),
        home.as_deref(),
        venv.as_deref(),
    )
}
