//! Bounded `8 MiB` JSONL stdout line framing, 32-line stderr tail ring buffer,
//! legacy single-layer capture merging, and Nix/CUDA library path setup for
//! [`super::StdioQwenWorkerClient`].

use super::mount_state::{
    is_unpatched_base_cartridge_sentinel, MountedCartridgeState, RuntimeProvenance,
};
use super::protocol::{
    CaptureRequest, CapturedLayerState, ClonedKvSlotOutcome, ConsumeTokenOutcome,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, Visit48SidecarOutcome, WorkerRequest,
    WorkerResponse, WorkerTransport,
};
use super::StdioQwenWorkerClient;
use crate::error::{Result, WorkerFatalError, WorkerLaunchError};
use portia_arch::model_identity::WorkerLaunchOptions;
use portia_arch::model_identity::{inspect_cartridge, InspectedCartridge};
use portia_core::coords::LayerMap;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan, SnapshotId,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchRequest, GenerateRawTokensRequest, InspectBf16ForwardRequest,
    QwenDeflatedSiblingsRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LayerIndex, Mode,
    NormalizedWireChunk, PenOwner,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{ChildStderr, ChildStdout, Command};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default per-RPC timeout (`300s`, overridable via `PORTIA_WORKER_TIMEOUT_SECS`).
pub const DEFAULT_WORKER_RPC_TIMEOUT_SECS: u64 = 300;
/// Default Inkling control-plane RPC timeout (`900s` for `ReplayFromSnapshot` / `SpliceKvSlot` / `CloneKvSlot` / `ReloadCartridgeBundle` / `PageInactiveSlots`).
pub const DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS: u64 = 900;
/// Default Inkling span-level RPC timeout (`1800s` for `GenerateSpan` / `GenerateSpanBatch` / `CaptureVisit48Sidecar`).
pub const DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS: u64 = 1800;
/// Maximum single JSONL line accepted from the Python worker stdout (`8 MiB`).
pub const MAX_WORKER_LINE_BYTES: usize = 8 * 1024 * 1024;
const WORKER_STDOUT_CHANNEL_BOUND: usize = 64;
const MAX_STDERR_TAIL_LINES: usize = 32;

pub(super) fn default_worker_rpc_timeout_with_flag() -> (Duration, bool) {
    if let Ok(raw) = std::env::var("PORTIA_WORKER_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            if secs > 0 {
                return (Duration::from_secs(secs), true);
            }
        }
    }
    (Duration::from_secs(DEFAULT_WORKER_RPC_TIMEOUT_SECS), false)
}

pub(super) fn effective_timeout_for_request(
    base_timeout: Duration,
    explicit_override: bool,
    req: &WorkerRequest,
) -> Duration {
    if explicit_override {
        return base_timeout;
    }
    match req {
        WorkerRequest::GenerateSpan { .. }
        | WorkerRequest::GenerateSpanBatch { .. }
        | WorkerRequest::GenerateRawTokensBatch { .. }
        | WorkerRequest::GenerateDeflatedSiblings { .. }
        | WorkerRequest::CaptureVisit48Sidecar { .. } => {
            base_timeout.max(Duration::from_secs(DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS))
        }
        WorkerRequest::ReplayFromSnapshot { .. }
        | WorkerRequest::ReplayDeflatedTurn { .. }
        | WorkerRequest::SpliceKvSlot { .. }
        | WorkerRequest::CloneKvSlot { .. }
        | WorkerRequest::ReloadCartridgeBundle { .. }
        | WorkerRequest::ReloadCartridge { .. }
        | WorkerRequest::PageInactiveSlots { .. }
        | WorkerRequest::GenerateRawTokens { .. }
        | WorkerRequest::InspectBf16Forward { .. } => base_timeout.max(Duration::from_secs(
            DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS,
        )),
        WorkerRequest::RuntimeMetadata
        | WorkerRequest::EffectiveTokenizerChunk { .. }
        | WorkerRequest::ResetSession
        | WorkerRequest::ResetTaskState
        | WorkerRequest::Prefill { .. }
        | WorkerRequest::SampleToken { .. }
        | WorkerRequest::ConsumeToken { .. }
        | WorkerRequest::DropKvSlot { .. }
        | WorkerRequest::DropKvSlotsPrefix { .. } => base_timeout,
    }
}

pub(super) fn prepare_remote_safe_turn_spec(
    spec: &mut ExoIsaTurnRequestSpec,
    is_remote: bool,
) -> Result<()> {
    if !is_remote {
        return Ok(());
    }
    if let Some(ref mut def) = spec.visit41_deflator {
        portia_arch::inkling::hydrate_visit41_wire_spec_inline(def).map_err(|e| {
            WorkerFatalError::ProtocolMismatch(format!(
                "remote Visit-41 deflation .safetensors hydration failed: {e}"
            ))
        })?;
    }
    spec.states_safetensors_out = None;
    Ok(())
}

pub(super) fn prepare_remote_safe_deflated_intervention(
    interv: &mut ExoDeflatedTurnInterventionSpec,
    is_remote: bool,
) -> Result<()> {
    if !is_remote {
        return Ok(());
    }
    if let Some(ref mut ws) = interv.whitener_spec {
        portia_arch::inkling::hydrate_visit41_wire_spec_inline(ws).map_err(|e| {
            WorkerFatalError::ProtocolMismatch(format!(
                "remote deflated intervention whitener_spec hydration failed: {e}"
            ))
        })?;
    }
    Ok(())
}

pub(super) fn prepare_remote_safe_deflated_siblings_request(
    req: &mut ExoDeflatedSiblingsRequest,
    is_remote: bool,
) -> Result<()> {
    if !is_remote {
        return Ok(());
    }
    if let Some(ref mut ws) = req.whitener_spec {
        portia_arch::inkling::hydrate_visit41_wire_spec_inline(ws).map_err(|e| {
            WorkerFatalError::ProtocolMismatch(format!(
                "remote whitener_spec .safetensors hydration failed: {e}"
            ))
        })?;
    }
    prepare_remote_safe_turn_spec(&mut req.base_turn, true)?;
    req.basis_safetensors_out = None;
    Ok(())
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

pub(super) fn load_manifest_mode_grammars_and_banks(
    cartridge_path: &Path,
) -> Result<(
    BTreeMap<Mode, GrammarCartridgeSpec>,
    BTreeSet<CartridgeBank>,
)> {
    if is_unpatched_base_cartridge_sentinel(cartridge_path) {
        return Ok((BTreeMap::new(), BTreeSet::new()));
    }
    if !cartridge_path.exists() {
        return Err(WorkerLaunchError::CartridgeNotFound {
            path: cartridge_path.to_path_buf(),
        }
        .into());
    }
    if !cartridge_path.is_file() {
        return Err(WorkerLaunchError::CartridgeNotRegularFile {
            path: cartridge_path.to_path_buf(),
        }
        .into());
    }
    let inspect_opts = WorkerLaunchOptions {
        model_family: None,
        allow_cartridge_model_mismatch: true,
        trace_jsonl: None,
    };
    let inspected =
        inspect_cartridge("unverified", cartridge_path, &inspect_opts).map_err(|err| {
            let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err.as_ref());
            while let Some(cause) = cur {
                if let Some(io_err) = cause.downcast_ref::<std::io::Error>() {
                    return WorkerLaunchError::CartridgeReadFailed {
                        path: cartridge_path.to_path_buf(),
                        source: std::io::Error::new(io_err.kind(), io_err.to_string()),
                    };
                }
                cur = cause.source();
            }
            WorkerLaunchError::InvalidCartridgeManifest {
                path: cartridge_path.to_path_buf(),
                detail: format!("{err:#}"),
            }
        })?;
    match inspected {
        InspectedCartridge::UnpatchedBase { .. } => Ok((BTreeMap::new(), BTreeSet::new())),
        InspectedCartridge::Layer { manifest, .. } => {
            let banks = manifest.banks.keys().map(|k| k.bank()).collect();
            Ok((manifest.mode_grammars, banks))
        }
        InspectedCartridge::Site { manifest, .. } => {
            let banks = manifest.banks.keys().map(|k| k.bank()).collect();
            Ok((manifest.mode_grammars, banks))
        }
    }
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
            let g = inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        self.clone_kv_slot_with_role(src_slot, dst_slot, None, Vec::new())
            .map(|out| out.existed)
    }
    pub fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        let dst_trimmed = dst_slot.trim();
        let outcome = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_kv_slot_with_role(src_slot, dst_slot, dst_role_bank, reprefill_spans)?;
        if outcome.existed && !dst_trimmed.is_empty() {
            self.owned_kv_slots.insert(outcome.dst_kv_slot.clone());
            self.slot_closed = false;
        }
        Ok(outcome)
    }

    pub fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        <Self as WorkerTransport>::generate_qwen_deflated_siblings(self, request)
    }

    pub fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        <Self as WorkerTransport>::generate_raw_tokens(self, request)
    }

    pub fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        <Self as WorkerTransport>::generate_raw_tokens_batch(self, request)
    }

    pub fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        <Self as WorkerTransport>::inspect_bf16_forward(self, request)
    }

    pub fn set_trace_jsonl(&self, path: &Path) -> Result<()> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .set_trace_jsonl(path)
    }

    pub fn clear_trace_jsonl(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear_trace_jsonl();
    }

    pub fn advance_trace_task_id(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .advance_trace_task_id();
    }

    pub fn trace_record(&self, record: serde_json::Value) -> Result<()> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .trace_record(record)
    }

    pub fn close_slot(&mut self) {
        if !self.slot_closed {
            self.slot_closed = true;
            let slots_to_drop: Vec<String> = std::mem::take(&mut self.owned_kv_slots)
                .into_iter()
                .collect();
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

mod generation;
mod transport;
