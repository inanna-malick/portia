//! Shared-trunk Python worker pool (`SharedWorkerPool`) for `SessionFleetServer`.
//!
//! Multiplexes multiple isolated `kv_slot` sessions onto one warm `StdioQwenWorkerClient` per
//! canonical `(model, cartridge, worker_cmd)` tuple (`8 × 8.5 GB -> 1 × 8.5 GB` RAM), evicting
//! crashed/broken-pipe workers automatically (`G_Fault`) and reaping the OS subprocess as soon as
//! the last session sharing that pool key closes.

use super::types::{CartridgeSelection, RpcServerCliArgs, SessionId};
use anyhow::Result;
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    resolve_explicit_cartridge_against_roots, spawn_configured_worker, StdioQwenWorkerClient,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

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
    pub fn resolve(
        normalized_model: &str,
        selection: &CartridgeSelection,
        defaults: &RpcServerCliArgs,
    ) -> Self {
        let cartridge_key = match selection {
            CartridgeSelection::UnpatchedBase => "none".to_string(),
            CartridgeSelection::DefaultForModel => {
                let env_cart = std::env::var("PORTIA_CARTRIDGE_JSON")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                match env_cart {
                    Some(raw) => format!("env:{raw}"),
                    None => "default".to_string(),
                }
            }
            CartridgeSelection::ExplicitManifest(path) => {
                let resolved = resolve_explicit_cartridge_against_roots(path);
                let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
                format!("manifest:{}", canon.display())
            }
        };
        Self {
            normalized_model: normalized_model.to_string(),
            cartridge_key,
            worker_cmd: defaults.worker_cmd.clone(),
            model_family: defaults
                .model_family
                .as_deref()
                .map(normalize_model_identifier),
            allow_cartridge_model_mismatch: defaults.allow_cartridge_model_mismatch,
        }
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

    /// Reuse a healthy warm worker matching `key` or spawn a fresh one, binding `session_id` as `kv_slot`.
    pub fn acquire_session_worker(
        &self,
        session_id: &SessionId,
        normalized_model: &str,
        cartridge_selection: &CartridgeSelection,
        cartridge_label: &str,
        read_only: bool,
        defaults: &RpcServerCliArgs,
    ) -> Result<SharedStdioWorkerHandle> {
        let key = WorkerPoolKey::resolve(normalized_model, cartridge_selection, defaults);
        let key_slot = {
            let mut map = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            // Evict crashed / broken-pipe / dropped worker entry (`G_Fault`).
            *slot_guard = None;
        }

        let launch_opts = WorkerLaunchOptions {
            model_family: defaults.model_family.clone(),
            allow_cartridge_model_mismatch: defaults.allow_cartridge_model_mismatch,
            trace_jsonl: None,
        };
        let mut worker = spawn_configured_worker(
            normalized_model,
            cartridge_selection.as_optional_path(),
            defaults.worker_cmd.as_deref(),
            cartridge_label,
            read_only,
            &launch_opts,
        )?;
        if defaults.worker_cmd.is_some() {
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
