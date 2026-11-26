//! Shared-trunk Python worker pool (`SharedWorkerPool`) for [`super::SessionFleetServer`].
//!
//! Multiplexes multiple isolated `kv_slot` sessions onto one warm `StdioQwenWorkerClient` per
//! canonical `(model, cartridge, worker_cmd)` tuple (`8 × 8.5 GB -> 1 × 8.5 GB` RAM), evicting
//! crashed/broken-pipe workers automatically (`G_Fault`) and reaping the OS subprocess as soon as
//! the last session sharing that pool key closes.

use crate::types::{CartridgeRequestSpec, RpcServerCliArgs, SessionId};
use anyhow::Result;
use portia_compiler::model_identity::{
    compute_snapshot_compatibility_key, resolve_model_family, WorkerLaunchOptions,
};
use portia_core::provenance::{CheckpointCompatibilityKey, ComputeDtype};
use portia_core::{ModelFamily, ModelSourceSpec};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    hash_local_file_sha256, resolve_and_inspect_worker_cartridge,
    resolve_explicit_cartridge_against_roots, spawn_configured_worker_with_resolved,
    StdioQwenWorkerClient,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

fn canonicalize_cartridge_key_path_and_sha(raw: &Path) -> (String, Option<String>) {
    let resolved = resolve_explicit_cartridge_against_roots(raw);
    let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
    let sha = canon
        .is_file()
        .then(|| hash_local_file_sha256(&canon).ok().map(|(s, _)| s))
        .flatten();
    (format!("manifest:{}", canon.display()), sha)
}

fn canonicalize_optional_family(raw_family: &str) -> String {
    ModelFamily::parse_flexible(raw_family).map_or_else(
        |_| portia_compiler::model_identity::normalize_model_identifier(raw_family),
        |fam| fam.canonical_id(),
    )
}

fn resolve_cartridge_key_and_sha(
    model_source: &ModelSourceSpec,
    explicit_family: Option<&str>,
    spec: &CartridgeRequestSpec,
) -> (String, Option<String>) {
    match spec {
        CartridgeRequestSpec::UnpatchedBase => ("none".to_string(), None),
        CartridgeRequestSpec::ExplicitFile(path) => canonicalize_cartridge_key_path_and_sha(path),
        CartridgeRequestSpec::AutoDefaultForModel => {
            let env_cart = std::env::var("PORTIA_CARTRIDGE_JSON")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            if let Some(raw) = env_cart {
                return match CartridgeRequestSpec::from_optional_cli_path(Some(Path::new(&raw))) {
                    CartridgeRequestSpec::UnpatchedBase => ("none".to_string(), None),
                    CartridgeRequestSpec::ExplicitFile(path) => {
                        canonicalize_cartridge_key_path_and_sha(&path)
                    }
                    CartridgeRequestSpec::AutoDefaultForModel => ("default".to_string(), None),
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
                    let rel = PathBuf::from("artifacts").join(default_fname);
                    let resolved = resolve_explicit_cartridge_against_roots(&rel);
                    if resolved.is_file() {
                        return canonicalize_cartridge_key_path_and_sha(&rel);
                    }
                    return (format!("default:{default_fname}"), None);
                }
            }
            ("default".to_string(), None)
        }
    }
}

fn try_compute_local_checkpoint_key(
    model_source: &ModelSourceSpec,
    explicit_family: Option<&str>,
) -> Option<CheckpointCompatibilityKey> {
    let dir_str = match model_source {
        ModelSourceSpec::LocalCheckpointDir { path, .. } => path.as_path(),
        _ => return None,
    };
    if !dir_str.is_dir() {
        return None;
    }
    let worker_model_id = model_source.worker_model_id();
    let fam_str = model_source
        .family()
        .map(ModelFamily::canonical_id)
        .or_else(|| resolve_model_family(&worker_model_id, explicit_family).ok().flatten());
    compute_snapshot_compatibility_key(dir_str, fam_str.as_deref(), ComputeDtype::Bfloat16, None)
        .ok()
}

/// Canonical identity of a warm trunk + cartridge worker process, preserving local checkpoint
/// snapshot directories (`ModelSourceSpec::LocalCheckpointDir`) AND binding pre-lookup cartridge
/// SHA-256 + local checkpoint `CheckpointCompatibilityKey` digests so in-place checkpoint or
/// cartridge edits invalidate stale warm workers immediately.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerPoolKey {
    pub normalized_model: String,
    pub cartridge_key: String,
    pub cartridge_sha256: Option<String>,
    pub checkpoint_compat_key: Option<CheckpointCompatibilityKey>,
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
        let (cartridge_key, cartridge_sha256) =
            resolve_cartridge_key_and_sha(model_source, model_family.as_deref(), request_spec);
        let checkpoint_compat_key =
            try_compute_local_checkpoint_key(model_source, model_family.as_deref());
        Self {
            normalized_model,
            cartridge_key,
            cartridge_sha256,
            checkpoint_compat_key,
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
                let (cartridge_key, cartridge_sha256) = match request_spec {
                    CartridgeRequestSpec::UnpatchedBase => ("none".to_string(), None),
                    CartridgeRequestSpec::ExplicitFile(p) => {
                        canonicalize_cartridge_key_path_and_sha(p)
                    }
                    CartridgeRequestSpec::AutoDefaultForModel => ("default".to_string(), None),
                };
                let checkpoint_compat_key = Path::new(&normalized_model).is_dir().then(|| {
                    let fam_str =
                        resolve_model_family(&normalized_model, model_family.as_deref())
                            .ok()
                            .flatten();
                    compute_snapshot_compatibility_key(
                        Path::new(&normalized_model),
                        fam_str.as_deref(),
                        ComputeDtype::Bfloat16,
                        None,
                    )
                    .ok()
                }).flatten();
                Self {
                    normalized_model,
                    cartridge_key,
                    cartridge_sha256,
                    checkpoint_compat_key,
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

struct KeyedWorkerSlot {
    in_flight_acquisitions: AtomicUsize,
    worker: Mutex<Option<Weak<Mutex<StdioQwenWorkerClient>>>>,
}

impl KeyedWorkerSlot {
    fn new() -> Self {
        Self {
            in_flight_acquisitions: AtomicUsize::new(0),
            worker: Mutex::new(None),
        }
    }

    fn is_live_or_reserved(&self) -> bool {
        if self.in_flight_acquisitions.load(Ordering::Acquire) > 0 {
            return true;
        }
        self.worker
            .try_lock()
            .map(|g| g.as_ref().is_some_and(|w| w.strong_count() > 0))
            .unwrap_or(true)
    }
}

struct SlotReservationGuard<'a> {
    slot: &'a KeyedWorkerSlot,
}

impl Drop for SlotReservationGuard<'_> {
    fn drop(&mut self) {
        self.slot
            .in_flight_acquisitions
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// Per-key weak pool of live `StdioQwenWorkerClient` processes.
#[derive(Default)]
pub struct SharedWorkerPool {
    slots: Mutex<BTreeMap<WorkerPoolKey, Arc<KeyedWorkerSlot>>>,
}

impl SharedWorkerPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reuse a healthy warm worker matching `key` (including pre-lookup cartridge & checkpoint
    /// digests) or spawn a fresh one outside the global map lock under an RAII slot reservation.
    pub fn acquire_session_worker(
        &self,
        session_id: &SessionId,
        model_source: &ModelSourceSpec,
        cartridge_spec: &CartridgeRequestSpec,
        cartridge_label: &str,
        read_only: bool,
        effective_defaults: &RpcServerCliArgs,
    ) -> Result<SharedStdioWorkerHandle> {
        let launch_opts = WorkerLaunchOptions {
            model_family: effective_defaults.model_family.clone(),
            allow_cartridge_model_mismatch: effective_defaults.allow_cartridge_model_mismatch,
            trace_jsonl: None,
        };
        let mut key = WorkerPoolKey::resolve_from_model_source(
            model_source,
            cartridge_spec,
            effective_defaults,
        );
        let resolved_cartridge = resolve_and_inspect_worker_cartridge(
            &key.normalized_model,
            cartridge_spec,
            &launch_opts,
        )?;
        key.cartridge_sha256 = resolved_cartridge.expected_sha256.clone();
        if key.checkpoint_compat_key.is_none() {
            key.checkpoint_compat_key = resolved_cartridge
                .provenance()
                .compatibility_key
                .as_deref()
                .cloned();
        }

        let key_slot = {
            let mut map = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.retain(|_, slot| slot.is_live_or_reserved());
            let entry = Arc::clone(
                map.entry(key.clone())
                    .or_insert_with(|| Arc::new(KeyedWorkerSlot::new())),
            );
            entry.in_flight_acquisitions.fetch_add(1, Ordering::AcqRel);
            entry
        };
        let _reservation = SlotReservationGuard { slot: &key_slot };

        let mut slot_guard = key_slot
            .worker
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

        let worker = spawn_configured_worker_with_resolved(
            &key.normalized_model,
            &resolved_cartridge,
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
