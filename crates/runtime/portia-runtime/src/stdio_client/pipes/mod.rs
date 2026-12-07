//! Bounded `8 MiB` JSONL stdout line framing, 32-line stderr tail ring buffer,
//! legacy single-layer capture merging, and Nix/CUDA library path setup for
//! [`super::StdioQwenWorkerClient`].

use super::mount_state::{
    MountedCartridgeState, RuntimeProvenance,
};
use super::protocol::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, FrontierActiveToken,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, VerifiedCausalForkSwapOutcome,
    Visit48SidecarOutcome, WorkerRequest,
    WorkerResponse, WorkerTransport,
};
use super::{session_ops::StdioTrace, StdioQwenWorkerClient};
use crate::error::{Result, WorkerFatalError, WorkerLaunchError};
use portia_arch::model_identity::{inspect_cartridge_declarations, InspectedCartridge};
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan, SnapshotId,
    Visit41DeflationWireSpec,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchRequest, GenerateRawTokensRequest, InspectBf16ForwardRequest,
    QwenDeflatedSiblingsRequest, VerifyCausalForkSwapRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode,
    NormalizedWireChunk, PenOwner,
};
use std::collections::{BTreeSet, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{ChildStderr, ChildStdout, Command};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

mod physical;
pub use physical::{PhysicalQwenWorker, WeakPhysicalQwenWorker};
pub use frontier::FrontierStdioWorker;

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
const MAX_STDERR_LINE_BYTES: usize = 4096;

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
        | WorkerRequest::FrontierSlotBatch { .. }
        | WorkerRequest::GenerateDeflatedSiblings { .. }
        | WorkerRequest::CaptureVisit48Sidecar { .. } => {
            base_timeout.max(Duration::from_secs(DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS))
        }
        WorkerRequest::RuntimeMetadata { include_installed_substrate: true }
        | WorkerRequest::ReplayFromSnapshot { .. }
        | WorkerRequest::ReplayDeflatedTurn { .. }
        | WorkerRequest::SpliceKvSlot { .. }
        | WorkerRequest::CloneKvSlot { .. }
        | WorkerRequest::ReloadCartridgeBundle { .. }
        | WorkerRequest::ReloadCartridge { .. }
        | WorkerRequest::PageInactiveSlots { .. }
        | WorkerRequest::GenerateRawTokens { .. }
        | WorkerRequest::InspectBf16Forward { .. }
        | WorkerRequest::VerifyCausalForkSwap { .. } => base_timeout.max(Duration::from_secs(
            DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS,
        )),
        WorkerRequest::RuntimeMetadata { include_installed_substrate: false }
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

fn hydrate_remote_visit41_spec(
    spec: Option<&mut Visit41DeflationWireSpec>,
    context: &str,
) -> Result<()> {
    if let Some(ws) = spec {
        portia_arch::inkling::hydrate_visit41_wire_spec_inline(ws)
            .map_err(|e| WorkerFatalError::ProtocolMismatch(format!("{context}: {e}")))?;
    }
    Ok(())
}

pub(super) fn prepare_remote_safe_turn_spec(
    spec: &mut ExoIsaTurnRequestSpec,
    is_remote: bool,
) -> Result<()> {
    if is_remote {
        hydrate_remote_visit41_spec(
            spec.visit41_deflator.as_mut(),
            "remote Visit-41 deflation .safetensors hydration failed",
        )?;
        spec.states_safetensors_out = None;
    }
    Ok(())
}

pub(super) fn prepare_remote_safe_deflated_intervention(
    interv: &mut ExoDeflatedTurnInterventionSpec,
    is_remote: bool,
) -> Result<()> {
    if is_remote {
        hydrate_remote_visit41_spec(
            interv.whitener_spec.as_mut(),
            "remote deflated intervention whitener_spec hydration failed",
        )?;
    }
    Ok(())
}

pub(super) fn prepare_remote_safe_deflated_siblings_request(
    req: &mut ExoDeflatedSiblingsRequest,
    is_remote: bool,
) -> Result<()> {
    if is_remote {
        hydrate_remote_visit41_spec(
            req.whitener_spec.as_mut(),
            "remote whitener_spec .safetensors hydration failed",
        )?;
        prepare_remote_safe_turn_spec(&mut req.base_turn, true)?;
        req.basis_safetensors_out = None;
    }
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

pub(super) fn load_inspected_manifest(cartridge_path: &Path) -> Result<InspectedCartridge> {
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
    inspect_cartridge_declarations(cartridge_path).map_err(|err| {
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
        }).map_err(Into::into)
}

pub(super) fn spawn_stdout_line_reader(stdout: ChildStdout) -> Receiver<std::io::Result<String>> {
    let (tx, rx) = mpsc::sync_channel(WORKER_STDOUT_CHANNEL_BOUND);
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match (&mut reader)
                .take((MAX_WORKER_LINE_BYTES + 2) as u64)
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

fn push_stderr_line(buf: &Mutex<VecDeque<String>>, pending: &mut Vec<u8>) {
    if pending.is_empty() {
        return;
    }
    let lossy = String::from_utf8_lossy(pending);
    let trimmed = lossy.trim_end();
    if !trimmed.is_empty() {
        let entry = trimmed.to_owned();
        let mut guard = buf.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= MAX_STDERR_TAIL_LINES {
            guard.pop_front();
        }
        guard.push_back(entry);
    }
    pending.clear();
}

pub(super) fn spawn_stderr_drain(mut stderr: ChildStderr) -> Arc<Mutex<VecDeque<String>>> {
    let buf = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_TAIL_LINES)));
    let buf_clone = Arc::clone(&buf);
    std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        let mut pending = Vec::with_capacity(256);
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) => {
                    push_stderr_line(&buf_clone, &mut pending);
                    break;
                }
                Ok(n) => {
                    for &byte in &chunk[..n] {
                        if byte == b'\n' || byte == b'\r' {
                            push_stderr_line(&buf_clone, &mut pending);
                        } else {
                            pending.push(byte);
                            if pending.len() >= MAX_STDERR_LINE_BYTES {
                                push_stderr_line(&buf_clone, &mut pending);
                            }
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    push_stderr_line(&buf_clone, &mut pending);
                    break;
                }
            }
        }
    });
    buf
}

/// Multi-session handle multiplexing isolated `kv_slot` caches over one shared [`StdioQwenWorkerClient`].
pub struct SharedStdioWorkerHandle {
    inner: PhysicalQwenWorker,
    trace: Mutex<StdioTrace>,
    job_prefix: Option<String>,
    frontier: Option<frontier::FrontierPermit>,
    kv_slot: String,
    owned_kv_slots: BTreeSet<String>,
    default_capture: CaptureRequest,
    slot_closed: bool,
}

impl Drop for SharedStdioWorkerHandle {
    fn drop(&mut self) {
        // In a deterministic cohort peers may be waiting for this lane to
        // leave. Release their barrier before taking the physical worker lock.
        drop(self.frontier.take());
        self.close_slot();
    }
}

impl SharedStdioWorkerHandle {
    pub fn new(inner: impl Into<PhysicalQwenWorker>, kv_slot: impl Into<String>) -> Self {
        let initial_slot = kv_slot.into();
        let mut owned_kv_slots = BTreeSet::new();
        owned_kv_slots.insert(initial_slot.clone());
        Self {
            inner: inner.into(),
            trace: Mutex::default(),
            job_prefix: None,
            frontier: None,
            kv_slot: initial_slot,
            owned_kv_slots,
            default_capture: CaptureRequest::none(),
            slot_closed: false,
        }
    }

    /// Give a Qwen job a private main slot and namespace every auxiliary calibration slot.
    pub fn qwen_job(inner: impl Into<PhysicalQwenWorker>, job: usize) -> Self {
        let inner = inner.into();
        let prefix = inner.qualify(&format!("nursery.{job}."));
        let mut handle = Self::new(inner, format!("{prefix}default"));
        handle.job_prefix = Some(prefix);
        handle
    }

    #[must_use]
    pub fn frontier_max_batch_size(&self) -> Option<usize> {
        self.frontier.as_ref().map(|permit| permit.limit)
    }

    pub(crate) fn set_frontier_active(&mut self, active: bool) {
        if let Some(permit) = &self.frontier {
            permit.set_active(active);
        }
    }

    fn park_frontier(&self) -> Option<frontier::ParkedFrontierGuard<'_>> {
        self.frontier.as_ref().map(frontier::FrontierPermit::park)
    }

    fn query_slot_forward(&self, request: WorkerRequest) -> Result<WorkerResponse> {
        if let Some(permit) = &self.frontier {
            let eligible_slot = match &request {
                WorkerRequest::Prefill { .. }
                | WorkerRequest::SampleToken { .. }
                | WorkerRequest::ConsumeToken { .. } => Some(self.kv_slot.as_str()),
                WorkerRequest::GenerateRawTokens { request }
                    if request.register_mux.is_none() && request.tensor_vm_bundle_dir.is_none() =>
                {
                    let target = request.slot_id.as_deref().unwrap_or(&self.kv_slot);
                    request
                        .prefix_slot_id
                        .as_deref()
                        .is_none_or(|prefix| {
                            // A job has one outstanding request and peers cannot address
                            // its private slots. The snapshot is read-only during its turn.
                            prefix == target
                                || (target == self.kv_slot
                                    && self
                                        .job_prefix
                                        .as_ref()
                                        .is_some_and(|job_prefix| prefix.starts_with(job_prefix)))
                        })
                        .then_some(target)
                }
                _ => None,
            };
            if let Some(slot) = eligible_slot {
                return permit.submit(slot.to_owned(), request);
            }
        }
        let _parked = self.park_frontier();
        self.inner.connection().query(Some(&self.kv_slot), &request)
    }

    pub fn physical(&self) -> &PhysicalQwenWorker { &self.inner }

    pub fn snapshot_slot(&self, name: &str) -> String { self.inner.qualify(name) }

    fn physical_slot(&self, slot: &str) -> String {
        let slot = slot.trim();
        let slot = if slot.is_empty() { "default" } else { slot };
        match &self.job_prefix {
            Some(prefix) if !slot.starts_with(prefix) => format!("{prefix}{slot}"),
            _ => slot.to_owned(),
        }
    }

    #[must_use]
    pub fn kv_slot(&self) -> &str {
        &self.kv_slot
    }
    #[must_use]
    pub fn shared_session_count(&self) -> usize {
        self.inner.downgrade().strong_count()
    }
    pub fn downgrade_worker(&self) -> WeakPhysicalQwenWorker { self.inner.downgrade() }
    pub fn mounted_cartridge(&self) -> MountedCartridgeState { self.inner.mounted_cartridge() }
    pub fn provenance(&self) -> RuntimeProvenance { self.inner.provenance() }
    pub fn is_worker_healthy(&self) -> bool { self.inner.is_healthy() }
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
        let resolved = self.physical_slot(kv_slot);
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
        if dst_slot.trim().is_empty() {
            return Err(crate::RuntimeError::invalid_transition("clone_kv_slot requires a non-empty dst_slot"));
        }
        let src = self.physical_slot(src_slot);
        let dst = self.physical_slot(dst_slot);
        let outcome = {
            let _parked = self.park_frontier();
            self.inner.clone_kv_slot_with_role(&src, &dst, dst_role_bank, reprefill_spans)?
        };
        if outcome.existed {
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

    pub fn verify_causal_fork_swap(
        &mut self,
        request: VerifyCausalForkSwapRequest,
    ) -> Result<VerifiedCausalForkSwapOutcome> {
        <Self as WorkerTransport>::verify_causal_fork_swap(self, request)
    }

    pub fn set_trace_jsonl(&self, path: &Path) -> Result<()> {
        self.with_trace(|trace| trace.set_path(path))
    }

    pub fn clear_trace_jsonl(&self) {
        self.with_trace(StdioTrace::clear);
    }

    pub fn advance_trace_task_id(&self) {
        self.with_trace(StdioTrace::advance);
    }

    pub fn trace_record(&self, record: serde_json::Value) -> Result<()> {
        let provenance = self.provenance();
        self.with_trace(|trace| trace.record(record, &provenance))
    }

    fn with_trace<R>(&self, f: impl FnOnce(&mut StdioTrace) -> R) -> R {
        if self.job_prefix.is_none() {
            if let physical::Connection::Stdio(mut worker) = self.inner.connection() {
                return f(&mut worker.trace);
            }
        }
        f(&mut self.trace.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    pub fn close_slot(&mut self) {
        if !self.slot_closed {
            self.slot_closed = true;
            let slots_to_drop: Vec<String> = std::mem::take(&mut self.owned_kv_slots)
                .into_iter()
                .collect();
            if self.inner.is_http() || self.shared_session_count() > 1 {
                let _parked = self.park_frontier();
                for slot in slots_to_drop {
                    let _ = self.inner.drop_kv_slot(&slot);
                }
            }
        }
    }
}

mod frontier;
mod transport;

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::error::RuntimeError;

    #[test]
    fn stray_stdout_line_poisons_worker_and_prevents_reply_desync() {
        let script = concat!(
            "import json, sys\n",
            "first = True\n",
            "for line in sys.stdin:\n",
            "    if not line.strip(): continue\n",
            "    req = json.loads(line)\n",
            "    if first:\n",
            "        first = False\n",
            "        sys.stdout.write('WARNING: stray library diagnostic\\n')\n",
            "        sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[111]}) + '\\n')\n",
            "    else:\n",
            "        sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[222]}) + '\\n')\n",
            "    sys.stdout.flush()\n",
        );
        let client = StdioQwenWorkerClient::spawn_argv(
            "python3",
            &["-u".into(), "-c".into(), script.into()],
            MountedCartridgeState::ShellWorkerAllBanks,
            std::collections::BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("spawn python worker");
        let physical = PhysicalQwenWorker::from(Arc::new(Mutex::new(client)));
        let mut handle_a = SharedStdioWorkerHandle::new(physical.clone(), "slot-a");
        let mut handle_b = SharedStdioWorkerHandle::new(physical.clone(), "slot-b");

        let err_a = handle_a
            .prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                NormalizedWireChunk::from_user_prompt_envelope("first"),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect_err("stray non-JSON stdout line must fail");
        assert!(
            matches!(
                err_a,
                RuntimeError::WorkerFatal(WorkerFatalError::InvalidWireJson { .. })
            ),
            "expected InvalidWireJson, got {err_a:?}"
        );
        assert!(
            !handle_a.is_worker_healthy(),
            "worker must be marked unhealthy/poisoned immediately on framing desync"
        );

        let err_b = handle_b
            .prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                NormalizedWireChunk::from_user_prompt_envelope("second"),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect_err("subsequent RPC on shared worker must not read shifted reply [111]");
        assert!(
            matches!(
                err_b,
                RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. })
            ),
            "expected WorkerPoisoned on subsequent request, got {err_b:?}"
        );
    }

    #[test]
    fn invalid_utf8_and_cr_progress_stderr_drains_without_deadlock_or_oom() {
        let script = concat!(
            "import json, sys\n",
            "for i in range(1200):\n",
            "    sys.stderr.buffer.write(b'\\xff\\xfeprogress ' + str(i).encode() + b'/1200\\r')\n",
            "sys.stderr.buffer.write(b'X' * 262144 + b'\\xff\\xfe\\n')\n",
            "sys.stderr.buffer.write(b'tail-cr-line\\rtail-lf-line\\n')\n",
            "sys.stderr.buffer.flush()\n",
            "for line in sys.stdin:\n",
            "    if not line.strip(): continue\n",
            "    sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[7]}) + '\\n')\n",
            "    sys.stdout.flush()\n",
            "    break\n",
        );
        let mut client = StdioQwenWorkerClient::spawn_argv(
            "python3",
            &["-u".into(), "-c".into(), script.into()],
            MountedCartridgeState::ShellWorkerAllBanks,
            std::collections::BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("spawn stderr flood worker");
        client.set_rpc_timeout(Duration::from_secs(5));
        client
            .reset_session()
            .expect("worker writing >256 KiB invalid UTF-8 + \\r stderr must not deadlock");

        for _ in 0..200 {
            if client.stderr_tail().iter().any(|line| line == "tail-lf-line") {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        let tail = client.stderr_tail();
        assert!(
            tail.len() <= MAX_STDERR_TAIL_LINES,
            "stderr ring buffer exceeded {MAX_STDERR_TAIL_LINES}: {}",
            tail.len()
        );
        assert!(
            tail.iter().all(|line| line.len() <= MAX_STDERR_LINE_BYTES + 16),
            "stderr line exceeded bounded chunk limit"
        );
        assert!(
            tail.iter().any(|line| line == "tail-cr-line"),
            "expected \\r-delimited line in tail, got {tail:?}"
        );
        assert!(
            tail.iter().any(|line| line == "tail-lf-line"),
            "expected \\n-delimited line in tail, got {tail:?}"
        );
    }

    #[test]
    fn explicit_timeout_override_and_set_remote_worker_false_overrides_env() {
        struct EnvRestoreGuard {
            key: &'static str,
            prev: Option<std::ffi::OsString>,
        }
        impl Drop for EnvRestoreGuard {
            fn drop(&mut self) {
                // SAFETY: serialized under `TEST_ENV_LOCK` for unit-test env restoration.
                unsafe {
                    match self.prev.take() {
                        Some(v) => std::env::set_var(self.key, v),
                        None => std::env::remove_var(self.key),
                    }
                }
            }
        }

        let span_req = WorkerRequest::GenerateSpan {
            spec: ExoIsaTurnRequestSpec::default(),
        };
        let control_req = WorkerRequest::ReloadCartridge {
            request: portia_core::relay::protocol::ReloadCartridgeRequest {
                cartridge_path: None,
                expected_sha256: None,
                expected_recurrent_shutter_sha256: None,
            },
        };
        let short_req = WorkerRequest::ResetSession;

        assert_eq!(
            effective_timeout_for_request(Duration::from_secs(300), false, &short_req),
            Duration::from_secs(300)
        );
        assert_eq!(
            effective_timeout_for_request(Duration::from_secs(300), false, &control_req),
            Duration::from_secs(DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS)
        );
        assert_eq!(
            effective_timeout_for_request(Duration::from_secs(300), false, &span_req),
            Duration::from_secs(DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS)
        );
        assert_eq!(
            effective_timeout_for_request(Duration::from_secs(30), true, &span_req),
            Duration::from_secs(30)
        );
        assert_eq!(
            effective_timeout_for_request(Duration::from_secs(3600), true, &span_req),
            Duration::from_secs(3600)
        );

        let _lock = crate::stdio_client::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _restore = EnvRestoreGuard {
            key: "PORTIA_REMOTE_WORKER",
            prev: std::env::var_os("PORTIA_REMOTE_WORKER"),
        };
        // SAFETY: serialized under `TEST_ENV_LOCK` for unit-test env mutation.
        unsafe {
            std::env::set_var("PORTIA_REMOTE_WORKER", "1");
        }
        let child = Command::new("cat")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn cat");
        let mut client = StdioQwenWorkerClient::from_child(
            child,
            MountedCartridgeState::UnpatchedBaseTrunk,
            std::collections::BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("from_child");
        assert!(client.is_remote(), "PORTIA_REMOTE_WORKER=1 must default is_remote to true");
        client.set_remote_worker(false);
        assert!(
            !client.is_remote(),
            "set_remote_worker(false) must override PORTIA_REMOTE_WORKER=1"
        );
    }
}
