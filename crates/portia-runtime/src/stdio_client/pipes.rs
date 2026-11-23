//! Bounded `8 MiB` JSONL stdout line framing, 32-line stderr tail ring buffer,
//! legacy single-layer capture merging, and Nix/CUDA library path setup for
//! [`super::StdioQwenWorkerClient`].

use super::mount_state::{MountedCartridgeState, RuntimeProvenance};
use super::protocol::{
    CaptureRequest, CapturedLayerState, ConsumeTokenOutcome, GeneratedSpanOutcome, PrefillOutcome,
    ReplayedSnapshotOutcome, SampledTokenOutcome, Visit48SidecarOutcome, WorkerRequest,
    WorkerResponse, WorkerTransport,
};
use super::StdioQwenWorkerClient;
use crate::error::{Result, WorkerFatalError, WorkerLaunchError};
use portia_compiler::wire::{
    WireBisimulationReceipt, WireCartridgeHeader, WireSlotEntryJson, MAX_WIDENED_SLOTS,
};
use portia_compiler::wire_layer::{LayerMap, SiteMap};
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{ReplaySuffixSpan, RoutedSpanBranch, SnapshotId, ThinkingSpanSpec};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, CheckpointCompatibilityKey, GrammarCartridgeSpec, KvPrefillDisposition,
    LayerIndex, LotlNormalizedWireChunk, Mode, PenOwner, WireBankKey,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{ChildStderr, ChildStdout, Command};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default per-RPC timeout (`300s`, overridable via `PORTIA_WORKER_TIMEOUT_SECS`).
pub const DEFAULT_WORKER_RPC_TIMEOUT_SECS: u64 = 300;
/// Maximum single JSONL line accepted from the Python worker stdout (`8 MiB`).
pub const MAX_WORKER_LINE_BYTES: usize = 8 * 1024 * 1024;
const WORKER_STDOUT_CHANNEL_BOUND: usize = 64;
const MAX_STDERR_TAIL_LINES: usize = 32;

pub(super) fn default_worker_rpc_timeout() -> Duration {
    if let Ok(raw) = std::env::var("PORTIA_WORKER_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            if secs > 0 {
                return Duration::from_secs(secs);
            }
        }
    }
    Duration::from_secs(DEFAULT_WORKER_RPC_TIMEOUT_SECS)
}

pub(super) fn apply_runtime_ld_library_path(cmd: &mut Command) {
    let mut dirs: Vec<String> = Vec::new();
    for env_key in ["PORTIA_EXTRA_LD_LIBRARY_PATH", "NIX_LD_LIBRARY_PATH"] {
        if let Ok(raw) = std::env::var(env_key) {
            for entry in raw.split(':').map(str::trim).filter(|s| !s.is_empty()) {
                if Path::new(entry).is_dir() && !dirs.iter().any(|d| d == entry) {
                    dirs.push(entry.to_string());
                }
            }
        }
    }
    if Path::new("/run/opengl-driver/lib").is_dir()
        && !dirs.iter().any(|d| d == "/run/opengl-driver/lib")
    {
        dirs.push("/run/opengl-driver/lib".to_string());
    }
    if !dirs.is_empty() {
        let prefix = dirs.join(":");
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let combined = if existing.is_empty() {
            prefix
        } else {
            format!("{prefix}:{existing}")
        };
        cmd.env("LD_LIBRARY_PATH", combined);
    }
}

/// Runtime-local site-aware manifest probe accepting both single-pass `"22"` keys and recurrent
/// `"17@2"` site keys (`ADR-03`) without altering `portia-compiler`'s `WireCartridgeManifestJson`.
#[derive(Debug, Clone, Deserialize)]
pub(super) struct SiteAwareCartridgeProbe {
    #[serde(default)]
    pub(super) header: Option<WireCartridgeHeader>,
    #[serde(default)]
    pub(super) model_id: Option<String>,
    #[serde(default)]
    pub(super) checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    pub(super) base_intermediate_size: usize,
    pub(super) widened_slots: usize,
    #[serde(default, with = "portia_compiler::wire_layer::banks_keyed_by_site")]
    pub(super) banks: BTreeMap<WireBankKey, SiteMap<Vec<WireSlotEntryJson>>>,
    #[serde(default, with = "portia_compiler::wire_layer::keyed_by_site")]
    pub(super) permanent_static: SiteMap<Vec<WireSlotEntryJson>>,
    #[serde(default)]
    pub(super) mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default)]
    pub(super) bisimulation_receipt: Option<WireBisimulationReceipt>,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum CartridgeProbeError {
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("conflicting or empty cartridge model identities")]
    ConflictingModelIdentities,
    #[error(transparent)]
    Compatibility(#[from] portia_core::ProvenanceError),
    #[error("widened_slots ({widened_slots}) must be in 1..={max_slots} and base_intermediate_size ({base_intermediate_size}) must be > 0")]
    InvalidSlotWidths {
        widened_slots: usize,
        max_slots: usize,
        base_intermediate_size: usize,
    },
    #[error("{scope} site {site} carries an empty slot entry list")]
    EmptySiteEntries { scope: String, site: String },
    #[error("{scope} slot [{slot_lo}, {slot_hi}) out of [{base_m}, {max_slot})")]
    SlotRangeOutOfBounds {
        scope: String,
        slot_lo: usize,
        slot_hi: usize,
        base_m: usize,
        max_slot: usize,
    },
    #[error(transparent)]
    SlotDimensions(#[from] portia_compiler::error::V2CompilerError),
    #[error("slot {slot} collision in {scope} site {site}")]
    SlotCollision {
        slot: usize,
        scope: String,
        site: String,
    },
    #[error("manifest must contain at least one non-empty slot entry in permanent_static or banks")]
    EmptyManifestWithReceipt,
    #[error("manifest carries a failing bisimulation_receipt (bisimulation_holds() == false)")]
    FailingBisimulationReceipt,
}

impl SiteAwareCartridgeProbe {
    pub(super) fn from_json_str(raw: &str) -> std::result::Result<Self, CartridgeProbeError> {
        let parsed: Self = serde_json::from_str(raw)?;
        parsed.verify_schema_integrity()?;
        Ok(parsed)
    }

    pub(super) fn model_family(&self) -> std::result::Result<Option<&str>, CartridgeProbeError> {
        let mut family = None;
        for id in [
            self.header.as_ref().map(|h| h.model_family.as_str()),
            self.model_id.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if id.trim().is_empty() || family.is_some_and(|prev| prev != id) {
                return Err(CartridgeProbeError::ConflictingModelIdentities);
            }
            family = Some(id);
        }
        Ok(family)
    }

    pub(super) fn has_nonzero_visit_sites(&self) -> bool {
        self.permanent_static.keys().any(|k| k.visit.get() > 0)
            || self
                .banks
                .values()
                .flat_map(|sites| sites.keys())
                .any(|k| k.visit.get() > 0)
    }

    pub(super) fn available_banks(&self) -> BTreeSet<CartridgeBank> {
        self.banks.keys().map(|k| k.bank()).collect()
    }

    fn verify_schema_integrity(&self) -> std::result::Result<(), CartridgeProbeError> {
        self.model_family()?;
        if let Some(compat) = &self.checkpoint_compatibility {
            compat.validate()?;
        }
        if self.widened_slots == 0
            || self.widened_slots > MAX_WIDENED_SLOTS
            || self.base_intermediate_size == 0
        {
            return Err(CartridgeProbeError::InvalidSlotWidths {
                widened_slots: self.widened_slots,
                max_slots: MAX_WIDENED_SLOTS,
                base_intermediate_size: self.base_intermediate_size,
            });
        }
        let base_m = self.base_intermediate_size;
        let max_slot = base_m + self.widened_slots;
        let mut inferred_d: Option<usize> = None;
        let mut static_by_site: SiteMap<BTreeSet<usize>> = BTreeMap::new();
        let mut total_slot_entries = 0usize;

        for (s_key, entries) in &self.permanent_static {
            if entries.is_empty() {
                return Err(CartridgeProbeError::EmptySiteEntries {
                    scope: "permanent_static".to_string(),
                    site: s_key.to_string(),
                });
            }
            let used = static_by_site.entry(*s_key).or_default();
            for e in entries {
                if e.slot_lo < base_m || e.slot_hi > max_slot || e.slot_lo >= e.slot_hi {
                    return Err(CartridgeProbeError::SlotRangeOutOfBounds {
                        scope: "permanent_static".to_string(),
                        slot_lo: e.slot_lo,
                        slot_hi: e.slot_hi,
                        base_m,
                        max_slot,
                    });
                }
                let d = *inferred_d.get_or_insert(e.w_down.len());
                e.verify_dimensions(d)?;
                for s in e.slot_lo..e.slot_hi {
                    if !used.insert(s) {
                        return Err(CartridgeProbeError::SlotCollision {
                            slot: s,
                            scope: "permanent_static".to_string(),
                            site: s_key.to_string(),
                        });
                    }
                }
                total_slot_entries += 1;
            }
        }

        for (bank_key, sites) in &self.banks {
            let scope = format!("bank {bank_key}");
            for (s_key, entries) in sites {
                if entries.is_empty() {
                    return Err(CartridgeProbeError::EmptySiteEntries {
                        scope: scope.clone(),
                        site: s_key.to_string(),
                    });
                }
                let mut used = BTreeSet::new();
                let st_slots = static_by_site.get(s_key);
                for e in entries {
                    if e.slot_lo < base_m || e.slot_hi > max_slot || e.slot_lo >= e.slot_hi {
                        return Err(CartridgeProbeError::SlotRangeOutOfBounds {
                            scope: scope.clone(),
                            slot_lo: e.slot_lo,
                            slot_hi: e.slot_hi,
                            base_m,
                            max_slot,
                        });
                    }
                    let d = *inferred_d.get_or_insert(e.w_down.len());
                    e.verify_dimensions(d)?;
                    for s in e.slot_lo..e.slot_hi {
                        if !used.insert(s) || st_slots.is_some_and(|st| st.contains(&s)) {
                            return Err(CartridgeProbeError::SlotCollision {
                                slot: s,
                                scope: scope.clone(),
                                site: s_key.to_string(),
                            });
                        }
                    }
                    total_slot_entries += 1;
                }
            }
        }

        if let Some(rcpt) = &self.bisimulation_receipt {
            if total_slot_entries == 0 {
                return Err(CartridgeProbeError::EmptyManifestWithReceipt);
            }
            if !rcpt.compute_acceptance().all_passed() {
                return Err(CartridgeProbeError::FailingBisimulationReceipt);
            }
        }
        Ok(())
    }
}

pub(super) fn load_manifest_mode_grammars_and_banks(
    cartridge_path: &Path,
) -> Result<(BTreeMap<Mode, GrammarCartridgeSpec>, BTreeSet<CartridgeBank>)> {
    let raw = std::fs::read_to_string(cartridge_path).map_err(|source| {
        WorkerLaunchError::CartridgeReadFailed {
            path: cartridge_path.to_path_buf(),
            source,
        }
    })?;
    let probe = SiteAwareCartridgeProbe::from_json_str(&raw).map_err(|err| {
        WorkerLaunchError::InvalidCartridgeManifest {
            path: cartridge_path.to_path_buf(),
            detail: err.to_string(),
        }
    })?;
    let banks = probe.available_banks();
    Ok((probe.mode_grammars, banks))
}

pub(super) fn merge_legacy_capture(
    mut layers: LayerMap<CapturedLayerState>,
    legacy: Option<Vec<f32>>,
    fallback_layer: Option<usize>,
) -> LayerMap<CapturedLayerState> {
    if layers.is_empty() {
        if let (Some(vec), Some(layer)) = (legacy, fallback_layer) {
            layers.insert(
                LayerIndex(layer),
                CapturedLayerState {
                    pre_mlp: vec.into_iter().map(f64::from).collect(),
                    residual: None,
                },
            );
        }
    }
    layers
}

pub(super) fn spawn_stdout_line_reader(stdout: ChildStdout) -> Receiver<std::io::Result<String>> {
    let (tx, rx) = mpsc::sync_channel(WORKER_STDOUT_CHANNEL_BOUND);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match (&mut reader)
                .take((MAX_WORKER_LINE_BYTES + 1) as u64)
                .read_line(&mut line)
            {
                Ok(0) => break,
                Ok(_) => {
                    let body_len = line.strip_suffix('\n').map_or(line.len(), |s| {
                        s.strip_suffix('\r').map_or(s.len(), str::len)
                    });
                    if body_len > MAX_WORKER_LINE_BYTES {
                        let _ = tx.send(Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "worker stdout line exceeded MAX_WORKER_LINE_BYTES ({MAX_WORKER_LINE_BYTES} bytes)"
                            ),
                        )));
                        break;
                    }
                    if tx.send(Ok(line)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        }
    });
    rx
}

pub(super) fn spawn_stderr_drain(stderr: ChildStderr) -> Arc<Mutex<Vec<String>>> {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let buf_clone = Arc::clone(&buf);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim_end().to_string();
                    if !trimmed.is_empty() {
                        if let Ok(mut guard) = buf_clone.lock() {
                            if guard.len() >= MAX_STDERR_TAIL_LINES {
                                guard.remove(0);
                            }
                            guard.push(trimmed);
                        }
                    }
                }
            }
        }
    });
    buf
}

/// Multi-session handle multiplexing isolated `kv_slot` caches over one shared [`StdioQwenWorkerClient`].
pub struct SharedStdioWorkerHandle {
    inner: Arc<Mutex<StdioQwenWorkerClient>>,
    kv_slot: String,
    owned_kv_slots: BTreeSet<String>,
    default_capture: CaptureRequest,
    captured_layer_trace: Vec<LayerMap<CapturedLayerState>>,
    mounted_cartridge: MountedCartridgeState,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    slot_closed: bool,
    pub provenance: RuntimeProvenance,
}

impl Drop for SharedStdioWorkerHandle {
    fn drop(&mut self) {
        self.close_slot();
    }
}

impl SharedStdioWorkerHandle {
    pub fn new(inner: Arc<Mutex<StdioQwenWorkerClient>>, kv_slot: impl Into<String>) -> Self {
        let (mounted_cartridge, manifest_mode_grammars, provenance) = {
            let g = inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                g.mounted_cartridge().clone(),
                g.manifest_mode_grammars().clone(),
                g.provenance.clone(),
            )
        };
        let initial_slot = kv_slot.into();
        let mut owned_kv_slots = BTreeSet::new();
        owned_kv_slots.insert(initial_slot.clone());
        Self {
            inner,
            kv_slot: initial_slot,
            owned_kv_slots,
            default_capture: CaptureRequest::none(),
            captured_layer_trace: Vec::new(),
            mounted_cartridge,
            manifest_mode_grammars,
            slot_closed: false,
            provenance,
        }
    }

    #[must_use]
    pub fn kv_slot(&self) -> &str {
        &self.kv_slot
    }
    #[must_use]
    pub fn shared_session_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }
    #[must_use]
    pub fn downgrade_worker(&self) -> std::sync::Weak<Mutex<StdioQwenWorkerClient>> {
        Arc::downgrade(&self.inner)
    }
    #[must_use]
    pub const fn mounted_cartridge(&self) -> &MountedCartridgeState {
        &self.mounted_cartridge
    }
    pub fn is_worker_healthy(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_healthy()
    }
    pub fn set_default_capture(&mut self, capture: CaptureRequest) {
        self.default_capture = capture;
    }
    pub fn set_capture_layer(&mut self, layer: Option<usize>) {
        self.default_capture =
            layer.map_or_else(CaptureRequest::none, |l| CaptureRequest::pre_mlp(vec![l]));
    }
    pub fn take_captured_layer_trace(&mut self) -> Vec<LayerMap<CapturedLayerState>> {
        std::mem::take(&mut self.captured_layer_trace)
    }
    pub fn reset_session(&mut self) -> Result<()> {
        <Self as WorkerTransport>::reset_session(self)
    }
    pub fn select_kv_slot(&mut self, kv_slot: &str) {
        let trimmed = kv_slot.trim();
        let resolved = if trimmed.is_empty() {
            "default".to_string()
        } else {
            trimmed.to_string()
        };
        self.owned_kv_slots.insert(resolved.clone());
        self.kv_slot = resolved;
        self.slot_closed = false;
    }
    pub fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        let dst_trimmed = dst_slot.trim();
        let resolved_dst = if dst_trimmed.is_empty() {
            "default"
        } else {
            dst_trimmed
        };
        if !dst_trimmed.is_empty() {
            self.owned_kv_slots.insert(dst_trimmed.to_string());
            self.slot_closed = false;
        }
        let existed = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_kv_slot(src_slot, dst_slot)?;
        if existed && resolved_dst == self.kv_slot {
            self.captured_layer_trace.clear();
        }
        Ok(existed)
    }
    pub fn drop_kv_slot_now(&mut self) -> Result<bool> {
        let target = self.kv_slot.clone();
        self.owned_kv_slots.remove(&target);
        if self.owned_kv_slots.is_empty() {
            self.slot_closed = true;
        }
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drop_kv_slot(&target)
    }

    pub fn close_slot(&mut self) {
        if !self.slot_closed {
            self.slot_closed = true;
            let slots_to_drop: Vec<String> =
                std::mem::take(&mut self.owned_kv_slots).into_iter().collect();
            if Arc::strong_count(&self.inner) > 1 && !slots_to_drop.is_empty() {
                let mut guard = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for s in slots_to_drop {
                    let _ = guard.drop_kv_slot(&s);
                }
            }
        }
    }
}

impl WorkerTransport for SharedStdioWorkerHandle {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.mounted_cartridge.bank_resolution_policy()
    }
    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        self.manifest_mode_grammars.get(&mode).cloned()
    }
    fn provenance(&self) -> RuntimeProvenance {
        self.provenance.clone()
    }

    fn reset_session(&mut self) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ =
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &WorkerRequest::ResetSession)?;
        drop(guard);
        self.captured_layer_trace.clear();
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match guard.send_raw_rpc_on_slot(Some(&self.kv_slot), &WorkerRequest::ResetTaskState)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            WorkerResponse::Error { message } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to reset_task_state: {other:?}"
            ))
            .into()),
        }
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        Self::select_kv_slot(self, kv_slot);
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        Self::clone_kv_slot(self, src_slot, dst_slot)
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
        self.owned_kv_slots.remove(target);
        if self.owned_kv_slots.is_empty() {
            self.slot_closed = true;
        }
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drop_kv_slot(target)
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::Prefill {
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => {
                let merged = merge_legacy_capture(captured_layers, captured_pre_mlp, fb);
                if !merged.is_empty() {
                    self.captured_layer_trace.push(merged.clone());
                }
                Ok(PrefillOutcome {
                    token_ids,
                    captured_layers: merged,
                    captured_sites,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn prefill_untraced(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
    ) -> Result<PrefillOutcome> {
        let req = WorkerRequest::Prefill {
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::Prefilled {
                token_ids,
                top_token_ids,
                ..
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: LayerMap::new(),
                captured_sites: portia_compiler::wire_layer::SiteMap::new(),
                top_token_ids,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefill_token_batches_on_slot(Some(&self.kv_slot), bank, pen, batches, kv_disposition)
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        let req = WorkerRequest::SampleToken {
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::SampledToken {
                token_id,
                token_piece,
                token_ids,
                top_token_ids,
            } => {
                let resolved_ids = if token_ids.is_empty() {
                    vec![token_id]
                } else {
                    token_ids
                };
                Ok(SampledTokenOutcome {
                    token_id,
                    token_piece,
                    token_ids: resolved_ids,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected SampledToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::ConsumedToken {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            }
            | WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => {
                let merged = merge_legacy_capture(captured_layers, captured_pre_mlp, fb);
                if !merged.is_empty() {
                    self.captured_layer_trace.push(merged.clone());
                }
                Ok(ConsumeTokenOutcome {
                    token_ids,
                    captured_layers: merged,
                    captured_sites,
                    top_token_ids,
                })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ConsumedToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span(
        &mut self,
        orient_bank: CartridgeBank,
        thinking_phase: Option<ThinkingSpanSpec>,
        routed_branches: Vec<RoutedSpanBranch>,
        temperature: Option<f64>,
        seed: Option<u64>,
        save_pre_turn_snapshot: Option<SnapshotId>,
        save_post_turn_snapshot: Option<SnapshotId>,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        let eff = if capture.is_empty() {
            &self.default_capture
        } else {
            capture
        };
        let req = WorkerRequest::GenerateSpan {
            orient_bank,
            thinking_phase,
            routed_branches,
            temperature,
            seed,
            save_pre_turn_snapshot,
            save_post_turn_snapshot,
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::GeneratedSpan {
                selected_branch_id,
                thinking_token_ids,
                thinking_text,
                thinking_truncated,
                thinking_stripped_from_kv,
                header_token_ids,
                payload_token_ids,
                payload_text,
                close_token_ids,
                seq_len_after,
                spans,
                captured_sites,
            } => Ok(GeneratedSpanOutcome {
                selected_branch_id,
                thinking_token_ids,
                thinking_text,
                thinking_truncated,
                thinking_stripped_from_kv,
                header_token_ids,
                payload_token_ids,
                payload_text,
                close_token_ids,
                seq_len_after,
                spans,
                captured_sites,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpan response, got {other:?}"
            ))
            .into()),
        }
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        let req = WorkerRequest::ReplayFromSnapshot {
            snapshot_id,
            prefix_unchanged_tokens,
            suffix_spans,
            save_post_replay_snapshot,
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::ReplayedFromSnapshot {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens,
                seq_len_after,
            } => Ok(ReplayedSnapshotOutcome {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens,
                seq_len_after,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReplayedFromSnapshot response, got {other:?}"
            ))
            .into()),
        }
    }

    fn capture_visit48_sidecar(
        &mut self,
        output_safetensors_path: PathBuf,
        site_steps: Vec<VisitStepIndex>,
        spans: Vec<ReplaySuffixSpan>,
        top_k_coda_logits: usize,
    ) -> Result<Visit48SidecarOutcome> {
        let req = WorkerRequest::CaptureVisit48Sidecar {
            output_safetensors_path,
            site_steps,
            spans,
            top_k_coda_logits,
        };
        let resp = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.query_stdio_worker_on_slot(Some(&self.kv_slot), &req)?
        };
        match resp {
            WorkerResponse::CapturedVisit48Sidecar {
                output_safetensors_path,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            } => Ok(Visit48SidecarOutcome {
                output_safetensors_path,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected CapturedVisit48Sidecar response, got {other:?}"
            ))
            .into()),
        }
    }
}
