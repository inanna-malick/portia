//! Shared-trunk Python worker pool (`SharedWorkerPool`) for [`super::SessionFleetServer`].
//!
//! Multiplexes multiple isolated `kv_slot` sessions onto one warm `StdioQwenWorkerClient` per
//! canonical `(model, cartridge, worker_cmd)` tuple (`8 × 8.5 GB -> 1 × 8.5 GB` RAM), evicting
//! crashed/broken-pipe workers automatically (`G_Fault`) and reaping the OS subprocess as soon as
//! the last session sharing that pool key closes.

use crate::types::{CartridgeSelection, RpcServerCliArgs, SessionId};
use anyhow::Result;
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_core::{CartridgeRequestSpec, ModelFamily};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    resolve_explicit_cartridge_against_roots, spawn_configured_worker, StdioQwenWorkerClient,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

fn canonicalize_cartridge_key_path(raw: &Path) -> String {
    let resolved = resolve_explicit_cartridge_against_roots(raw);
    let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
    format!("manifest:{}", canon.display())
}

/// Canonicalize a model alias or HuggingFace identifier via [`ModelFamily::parse_flexible`] when
/// recognized (so `"2b-base"`, `"08b-base"`, and `"Qwen/Qwen3.5-2B-Base"` map to the identical key),
/// falling back to `normalize_model_identifier` on local directory paths.
#[must_use]
pub fn canonicalize_pool_model_id(raw_model: &str) -> String {
    ModelFamily::parse_flexible(raw_model)
        .map_or_else(|_| normalize_model_identifier(raw_model), |fam| fam.canonical_id())
}

fn resolve_cartridge_key(normalized_model: &str, spec: &CartridgeRequestSpec) -> String {
    match spec {
        CartridgeRequestSpec::UnpatchedBase => "none".to_string(),
        CartridgeRequestSpec::ExplicitFile(path) => canonicalize_cartridge_key_path(path),
        CartridgeRequestSpec::AutoDefaultForModel => {
            let env_cart = std::env::var("PORTIA_CARTRIDGE_JSON")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            if let Some(raw) = env_cart {
                return match CartridgeRequestSpec::from_optional_cli_path(Some(Path::new(&raw))) {
                    CartridgeRequestSpec::UnpatchedBase => "none".to_string(),
                    CartridgeRequestSpec::ExplicitFile(path) => {
                        canonicalize_cartridge_key_path(&path)
                    }
                    CartridgeRequestSpec::AutoDefaultForModel => "default".to_string(),
                };
            }
            if let Ok(fam) = ModelFamily::parse_flexible(normalized_model) {
                if let Some(default_fname) = fam.default_sql_cartridge_filename() {
                    let rel = Path::new("artifacts").join(default_fname);
                    let resolved = resolve_explicit_cartridge_against_roots(&rel);
                    if resolved.is_file() {
                        return canonicalize_cartridge_key_path(&rel);
                    }
                    return format!("default:{default_fname}");
                }
            }
            "default".to_string()
        }
    }
}

/// Canonical identity of a warm trunk + cartridge worker process.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerPoolKey {
    pub normalized_model: String,
    pub cartridge_key: String,
    pub worker_cmd: Option<String>,
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
}

impl WorkerPoolKey {
    #[must_use]
    pub fn resolve_from_spec(
        raw_model: &str,
        request_spec: &CartridgeRequestSpec,
        effective_defaults: &RpcServerCliArgs,
    ) -> Self {
        let normalized_model = canonicalize_pool_model_id(raw_model);
        let cartridge_key = resolve_cartridge_key(&normalized_model, request_spec);
        Self {
            normalized_model,
            cartridge_key,
            worker_cmd: effective_defaults.worker_cmd.clone(),
            model_family: effective_defaults
                .model_family
                .as_deref()
                .map(canonicalize_pool_model_id),
            allow_cartridge_model_mismatch: effective_defaults.allow_cartridge_model_mismatch,
        }
    }

    #[must_use]
    pub fn resolve(
        raw_model: &str,
        selection: &CartridgeSelection,
        effective_defaults: &RpcServerCliArgs,
    ) -> Self {
        let spec = match selection {
            CartridgeSelection::DefaultForModel => CartridgeRequestSpec::AutoDefaultForModel,
            CartridgeSelection::UnpatchedBase => CartridgeRequestSpec::UnpatchedBase,
            CartridgeSelection::ExplicitManifest(path) => {
                CartridgeRequestSpec::ExplicitFile(path.clone())
            }
        };
        Self::resolve_from_spec(raw_model, &spec, effective_defaults)
    }
}

type KeyedWorkerSlot = Arc<Mutex<Option<Weak<Mutex<StdioQwenWorkerClient>>>>>;

/// Per-key weak pool of live `StdioQwenWorkerClient` processes.
#[derive(Default)]
pub struct SharedWorkerPool {
    slots: Mutex<BTreeMap<WorkerPoolKey, KeyedWorkerSlot>>,
}

impl SharedWorkerPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reuse a healthy warm worker matching `key` or spawn a fresh one outside the global map lock.
    pub fn acquire_session_worker(
        &self,
        session_id: &SessionId,
        normalized_model: &str,
        cartridge_selection: &CartridgeSelection,
        cartridge_label: &str,
        read_only: bool,
        effective_defaults: &RpcServerCliArgs,
    ) -> Result<SharedStdioWorkerHandle> {
        let key = WorkerPoolKey::resolve(normalized_model, cartridge_selection, effective_defaults);
        let key_slot = {
            let mut map = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.retain(|_, slot| {
                slot.try_lock()
                    .map(|g| g.as_ref().is_some_and(|w| w.strong_count() > 0))
                    .unwrap_or(true)
            });
            Arc::clone(
                map.entry(key)
                    .or_insert_with(|| Arc::new(Mutex::new(None))),
            )
        };

        let mut slot_guard = key_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing_weak) = slot_guard.as_ref() {
            if let Some(existing_arc) = existing_weak.upgrade() {
                let healthy = existing_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_healthy();
                if healthy {
                    return Ok(SharedStdioWorkerHandle::new(
                        existing_arc,
                        session_id.as_str(),
                    ));
                }
            }
            *slot_guard = None;
        }

        let launch_opts = WorkerLaunchOptions {
            model_family: effective_defaults.model_family.clone(),
            allow_cartridge_model_mismatch: effective_defaults.allow_cartridge_model_mismatch,
            trace_jsonl: None,
        };
        let mut worker = spawn_configured_worker(
            normalized_model,
            cartridge_selection.as_optional_path(),
            effective_defaults.worker_cmd.as_deref(),
            cartridge_label,
            read_only,
            &launch_opts,
        )?;
        if effective_defaults.worker_cmd.is_some() {
            match cartridge_selection {
                CartridgeSelection::UnpatchedBase => {
                    worker.load_manifest_from_cartridge_path(Path::new("none"))?;
                }
                CartridgeSelection::ExplicitManifest(cart_path) => {
                    worker.load_manifest_from_cartridge_path(cart_path)?;
                }
                CartridgeSelection::DefaultForModel => {}
            }
        }

        let worker_arc = Arc::new(Mutex::new(worker));
        *slot_guard = Some(Arc::downgrade(&worker_arc));
        Ok(SharedStdioWorkerHandle::new(worker_arc, session_id.as_str()))
    }
}
