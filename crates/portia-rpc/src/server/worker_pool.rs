//! Shared-trunk Python worker pool (`SharedWorkerPool`) for [`super::SessionFleetServer`].
//!
//! Multiplexes multiple isolated `kv_slot` sessions onto one warm `StdioQwenWorkerClient` per
//! canonical `(model, cartridge, worker_cmd)` tuple (`8 × 8.5 GB -> 1 × 8.5 GB` RAM), evicting
//! crashed/broken-pipe workers automatically (`G_Fault`) and reaping the OS subprocess as soon as
//! the last session sharing that pool key closes.

use crate::types::{CartridgeRequestSpec, RpcServerCliArgs, SessionId};
use anyhow::Result;
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_core::{ModelFamily, ModelSourceSpec};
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

fn canonicalize_optional_family(raw_family: &str) -> String {
    ModelFamily::parse_flexible(raw_family).map_or_else(
        |_| portia_compiler::model_identity::normalize_model_identifier(raw_family),
        |fam| fam.canonical_id(),
    )
}

fn resolve_cartridge_key(
    model_source: &ModelSourceSpec,
    explicit_family: Option<&str>,
    spec: &CartridgeRequestSpec,
) -> String {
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
            let worker_model_id = model_source.worker_model_id();
            let resolved_fam = model_source.family().cloned().or_else(|| {
                resolve_model_family(&worker_model_id, explicit_family)
                    .ok()
                    .flatten()
                    .and_then(|f| ModelFamily::parse_flexible(&f).ok())
            });
            if let Some(fam) = resolved_fam {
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

/// Canonical identity of a warm trunk + cartridge worker process, preserving local checkpoint
/// snapshot directories (`ModelSourceSpec::LocalCheckpointDir`) as distinct pool entries.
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
    pub fn resolve_from_model_source(
        model_source: &ModelSourceSpec,
        request_spec: &CartridgeRequestSpec,
        effective_defaults: &RpcServerCliArgs,
    ) -> Self {
        let normalized_model = model_source.worker_model_id();
        let model_family = effective_defaults
            .model_family
            .as_deref()
            .map(canonicalize_optional_family);
        let cartridge_key =
            resolve_cartridge_key(model_source, model_family.as_deref(), request_spec);
        Self {
            normalized_model,
            cartridge_key,
            worker_cmd: effective_defaults.worker_cmd.clone(),
            model_family,
            allow_cartridge_model_mismatch: effective_defaults.allow_cartridge_model_mismatch,
        }
    }

    pub fn try_resolve_from_spec(
        raw_model: &str,
        request_spec: &CartridgeRequestSpec,
        effective_defaults: &RpcServerCliArgs,
    ) -> std::result::Result<Self, portia_core::ProvenanceError> {
        let model_source = ModelSourceSpec::parse_wire_strict(raw_model)?;
        Ok(Self::resolve_from_model_source(
            &model_source,
            request_spec,
            effective_defaults,
        ))
    }

    #[must_use]
    pub fn resolve_from_spec(
        raw_model: &str,
        request_spec: &CartridgeRequestSpec,
        effective_defaults: &RpcServerCliArgs,
    ) -> Self {
        match ModelSourceSpec::parse_wire_strict(raw_model) {
            Ok(ms) => Self::resolve_from_model_source(&ms, request_spec, effective_defaults),
            Err(_) => {
                let normalized_model =
                    portia_compiler::model_identity::normalize_model_identifier(raw_model);
                let model_family = effective_defaults
                    .model_family
                    .as_deref()
                    .map(canonicalize_optional_family);
                let cartridge_key = match request_spec {
                    CartridgeRequestSpec::UnpatchedBase => "none".to_string(),
                    CartridgeRequestSpec::ExplicitFile(p) => canonicalize_cartridge_key_path(p),
                    CartridgeRequestSpec::AutoDefaultForModel => "default".to_string(),
                };
                Self {
                    normalized_model,
                    cartridge_key,
                    worker_cmd: effective_defaults.worker_cmd.clone(),
                    model_family,
                    allow_cartridge_model_mismatch: effective_defaults
                        .allow_cartridge_model_mismatch,
                }
            }
        }
    }

    #[must_use]
    pub fn resolve(
        raw_model: &str,
        request_spec: &CartridgeRequestSpec,
        effective_defaults: &RpcServerCliArgs,
    ) -> Self {
        Self::resolve_from_spec(raw_model, request_spec, effective_defaults)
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
        model_source: &ModelSourceSpec,
        cartridge_spec: &CartridgeRequestSpec,
        cartridge_label: &str,
        read_only: bool,
        effective_defaults: &RpcServerCliArgs,
    ) -> Result<SharedStdioWorkerHandle> {
        let key = WorkerPoolKey::resolve_from_model_source(
            model_source,
            cartridge_spec,
            effective_defaults,
        );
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
                map.entry(key.clone())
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
        let worker = spawn_configured_worker(
            &key.normalized_model,
            cartridge_spec.as_sentinel_or_path(),
            effective_defaults.worker_cmd.as_deref(),
            cartridge_label,
            read_only,
            &launch_opts,
        )?;

        let worker_arc = Arc::new(Mutex::new(worker));
        *slot_guard = Some(Arc::downgrade(&worker_arc));
        Ok(SharedStdioWorkerHandle::new(worker_arc, session_id.as_str()))
    }
}
