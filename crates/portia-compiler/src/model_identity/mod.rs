//! Model and cartridge identity is deployment metadata, never task content.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub mod provenance;
mod shard_hash;

pub use provenance::{
    compute_snapshot_compatibility_key, inspect_runtime_provenance,
    inspect_runtime_provenance_and_manifest, verify_capture_cartridge_runtime_compatibility,
    verify_provenance_records_compatible, RuntimeProvenance, SnapshotProvenanceError,
};

/// Return `true` when `cartridge` explicitly requests un-augmented `Base` trunk weights (`"none"`).
#[must_use]
pub fn is_unpatched_base_cartridge_sentinel(cartridge: &Path) -> bool {
    cartridge
        .to_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("none"))
}

#[derive(Debug, thiserror::Error)]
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
        family: Option<&str>,
        explicit_path: Option<&Path>,
    ) -> Self {
        let model = model.into();
        let detail = if let Some(path) = explicit_path {
            format!(
                "cartridge file not found at {:?} for {model}; verify the path or pass --cartridge none for unpatched Base W_0",
                path
            )
        } else if let Some(default_file) = default_cartridge_filename(family) {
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
pub fn normalize_model_identifier(raw: &str) -> String {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let short = lower
        .strip_prefix("qwen3.5-")
        .or_else(|| lower.strip_prefix("qwen-"))
        .unwrap_or(&lower);
    let (size, base) = short
        .strip_suffix("-base")
        .map_or((short, false), |s| (s, true));
    let canonical_size = match size {
        "0.8b" => Some("0.8B"),
        "2b" => Some("2B"),
        "4b" => Some("4B"),
        "9b" => Some("9B"),
        "27b" => Some("27B"),
        _ => None,
    };
    canonical_size.map_or_else(
        || trimmed.to_string(),
        |size| format!("Qwen/Qwen3.5-{size}{}", if base { "-Base" } else { "" }),
    )
}

fn canonical_repo_id(s: &str) -> bool {
    let parts: Vec<_> = s.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && *p != "."
                && *p != ".."
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
}

fn extract_hf_snapshot_repo_id(raw_path: &str) -> Option<String> {
    let components: Vec<_> = Path::new(raw_path)
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect();
    for window in components.windows(3) {
        if window[1] == "snapshots" {
            if let Some(repo) = window[0].strip_prefix("models--") {
                if let Some((org, name)) = repo.split_once("--") {
                    let family = format!("{org}/{name}");
                    if canonical_repo_id(&family) {
                        return Some(family);
                    }
                }
            }
        }
    }
    for comp in &components {
        if let Some(repo) = comp.strip_prefix("models--") {
            if let Some((org, name)) = repo.split_once("--") {
                let family = format!("{org}/{name}");
                if canonical_repo_id(&family) {
                    return Some(family);
                }
            }
        }
    }
    None
}

pub fn resolve_model_family(model: &str, explicit: Option<&str>) -> Result<Option<String>> {
    let declared = if let Some(family) = explicit {
        let family = normalize_model_identifier(family);
        if !canonical_repo_id(&family) {
            return Err(ModelIdentityError::InvalidModelFamily(family).into());
        }
        Some(family)
    } else {
        None
    };
    let model = normalize_model_identifier(model);
    let path = Path::new(&model);
    let mut identities = Vec::new();
    if !path.exists() && canonical_repo_id(&model) {
        identities.push(model.clone());
    }
    if let Some(snapshot_family) = extract_hf_snapshot_repo_id(&model) {
        identities.push(snapshot_family);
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
                let normalized_val = normalize_model_identifier(val_str);
                if canonical_repo_id(&normalized_val) {
                    identities.push(normalized_val);
                } else if let Some(snapshot_family) = extract_hf_snapshot_repo_id(val_str) {
                    identities.push(snapshot_family);
                }
            }
        }
    }
    let mut inferred: Option<String> = None;
    for identity in identities {
        if let Some(previous) = &inferred {
            if previous != &identity {
                return Err(ModelIdentityError::ModelFamilyConflict {
                    declared: previous.clone(),
                    discovered: identity,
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
                declared: declared.clone(),
                discovered: discovered.clone(),
            }
            .into());
        }
    }
    Ok(inferred.or(declared))
}

#[must_use]
pub fn default_cartridge_filename(family: Option<&str>) -> Option<&'static str> {
    match family {
        Some("Qwen/Qwen3.5-0.8B") => Some("portia_v3_unified_cartridge_08b.json"),
        Some("Qwen/Qwen3.5-2B") => Some("portia_v3_unified_cartridge_2b.json"),
        Some("Qwen/Qwen3.5-4B") => Some("portia_v3_unified_cartridge_4b.json"),
        Some("Qwen/Qwen3.5-9B") => Some("portia_v3_unified_cartridge_9b.json"),
        Some("Qwen/Qwen3.5-0.8B-Base") => Some("portia_v3_unified_cartridge_08b_base.json"),
        Some("Qwen/Qwen3.5-2B-Base") => Some("portia_v3_unified_cartridge_2b_base.json"),
        Some("Qwen/Qwen3.5-4B-Base") => Some("portia_v3_unified_cartridge_4b_base.json"),
        Some("Qwen/Qwen3.5-9B-Base") => Some("portia_v3_unified_cartridge_9b_base.json"),
        _ => None,
    }
}
