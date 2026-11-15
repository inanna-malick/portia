//! Live OS-pipe dumb-tensor client (`StdioQwenWorkerClient`) implementing [`WorkerTransport`].

pub use crate::stdio_pipes::{DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES};

use crate::mount_state::{
    is_unpatched_base_cartridge_sentinel, validate_explicit_cartridge_path, MountedCartridgeState,
    RuntimeProvenance,
};
use crate::protocol::{
    CaptureRequest, CapturedLayerState, ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome,
    WorkerRequest, WorkerResponse, WorkerTransport,
};
use crate::relay_driver::drive_single_relay_turn;
use crate::stdio_pipes::{
    apply_runtime_ld_library_path, default_worker_rpc_timeout,
    load_manifest_mode_grammars_and_banks, merge_legacy_capture, spawn_stderr_drain,
    spawn_stdout_line_reader,
};
use crate::wire_chunks::ObservationWireChunk;
use anyhow::{bail, Context, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase, RelayStreamEvent};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PayloadGrammarAutomaton, PenOwner, PrefillSegmentKind,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Live OS-pipe client that spawns `scripts/portia_qwen_stdio_worker.py` (or any compatible
/// JSON-over-stdio dumb-tensor worker) and implements [`WorkerTransport`].
pub struct StdioQwenWorkerClient {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: Receiver<std::io::Result<String>>,
    stderr_log: Arc<Mutex<Vec<String>>>,
    rpc_timeout: Duration,
    default_capture: CaptureRequest,
    captured_layer_trace: Vec<LayerMap<CapturedLayerState>>,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    trace_file: Option<std::fs::File>,
    trace_task_id: u64,
    pub provenance: RuntimeProvenance,
}

impl Drop for StdioQwenWorkerClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl StdioQwenWorkerClient {
    pub fn from_child(
        mut child: Child,
        mounted_cartridge: MountedCartridgeState,
        manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
        provenance: RuntimeProvenance,
    ) -> Result<Self> {
        let stdin = child.stdin.take().context("missing child stdin")?;
        let stdout = child.stdout.take().context("missing child stdout")?;
        let stderr = child.stderr.take().context("missing child stderr")?;
        Ok(Self {
            child,
            stdin,
            stdout_rx: spawn_stdout_line_reader(stdout),
            stderr_log: spawn_stderr_drain(stderr),
            rpc_timeout: default_worker_rpc_timeout(),
            default_capture: CaptureRequest::none(),
            captured_layer_trace: Vec::new(),
            manifest_mode_grammars,
            mounted_cartridge,
            trace_file: None,
            trace_task_id: 0,
            provenance,
        })
    }

    pub fn spawn_shell(cmd_line: &str) -> Result<Self> {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(cmd_line).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_runtime_ld_library_path(&mut cmd);
        let child = cmd.spawn().with_context(|| format!("failed to spawn stdio worker {cmd_line:?}"))?;
        Self::from_child(child, MountedCartridgeState::ShellWorkerAllBanks, BTreeMap::new(), RuntimeProvenance::default())
    }

    pub fn spawn_argv(
        program: &str,
        args: &[String],
        mounted_cartridge: MountedCartridgeState,
        manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
        provenance: RuntimeProvenance,
    ) -> Result<Self> {
        let mut cmd = Command::new(program);
        cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_runtime_ld_library_path(&mut cmd);
        let child = cmd.spawn().with_context(|| format!("failed to spawn stdio worker {program:?} with args {args:?}"))?;
        Self::from_child(child, mounted_cartridge, manifest_mode_grammars, provenance)
    }

    fn apply_handshake_metadata(
        &mut self,
        requested_model: &str,
        mut provenance: RuntimeProvenance,
        available_banks: std::collections::BTreeSet<CartridgeBank>,
    ) -> Result<()> {
        if self.provenance.cartridge_sha256.is_some()
            && provenance.cartridge_sha256 != self.provenance.cartridge_sha256
        {
            bail!("cartridge changed between preflight validation and worker mounting");
        }
        provenance.requested_model = requested_model.to_string();
        self.provenance = provenance;
        if !self.mounted_cartridge.is_unpatched_base_trunk() && !available_banks.is_empty() {
            self.mounted_cartridge = MountedCartridgeState::LoadedManifest { available_banks };
        }
        Ok(())
    }

    pub fn handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<()> {
        match self.query_stdio_worker(&WorkerRequest::RuntimeMetadata)? {
            WorkerResponse::RuntimeMetadata { provenance, available_banks } => {
                self.apply_handshake_metadata(requested_model, provenance, available_banks)
            }
            other => bail!("expected runtime_metadata handshake, got {other:?}"),
        }
    }

    /// Best-effort `runtime_metadata` handshake for custom `--worker-cmd` (`spawn_shell`) bridges:
    /// adopts `provenance` + `available_banks` when supported (still failing closed on TOCTOU
    /// `cartridge_sha256` drift) and falls back cleanly on `UnknownOp` / minimal test stubs.
    pub fn try_handshake_runtime_metadata(&mut self, requested_model: &str) -> Result<bool> {
        match self.send_raw_rpc(&WorkerRequest::RuntimeMetadata) {
            Ok(WorkerResponse::RuntimeMetadata { provenance, available_banks }) => {
                self.apply_handshake_metadata(requested_model, provenance, available_banks)?;
                Ok(true)
            }
            Ok(WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } | WorkerResponse::Prefilled { .. } | WorkerResponse::SampledToken { .. } | WorkerResponse::ConsumedToken { .. })
            | Err(_) => Ok(false),
        }
    }

    pub fn load_manifest_from_cartridge_path(&mut self, cartridge_path: &Path) -> Result<()> {
        if is_unpatched_base_cartridge_sentinel(cartridge_path) {
            self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
            self.manifest_mode_grammars.clear();
            return Ok(());
        }
        let resolved = crate::worker_launch::resolve_explicit_cartridge_against_roots(cartridge_path);
        validate_explicit_cartridge_path(&resolved)?;
        let (grammars, banks) = load_manifest_mode_grammars_and_banks(&resolved)?;
        self.manifest_mode_grammars = grammars;
        self.mounted_cartridge = MountedCartridgeState::LoadedManifest { available_banks: banks };
        Ok(())
    }

    #[must_use]
    pub const fn mounted_cartridge(&self) -> &MountedCartridgeState { &self.mounted_cartridge }
    #[must_use]
    pub fn has_manifest_bank(&self, bank: CartridgeBank) -> bool { self.mounted_cartridge.has_manifest_bank(bank) }
    #[must_use]
    pub fn resolve_runtime_bank(&self, preferred: CartridgeBank) -> CartridgeBank {
        self.mounted_cartridge.bank_resolution_policy().resolve(preferred)
    }
    #[must_use]
    pub const fn manifest_mode_grammars(&self) -> &BTreeMap<Mode, GrammarCartridgeSpec> { &self.manifest_mode_grammars }
    pub fn set_rpc_timeout(&mut self, timeout: Duration) { self.rpc_timeout = timeout; }
    pub fn set_default_capture(&mut self, capture: CaptureRequest) { self.default_capture = capture; }
    #[must_use]
    pub fn captured_layer_trace(&self) -> &[LayerMap<CapturedLayerState>] { &self.captured_layer_trace }
    pub fn take_captured_layer_trace(&mut self) -> Vec<LayerMap<CapturedLayerState>> {
        std::mem::take(&mut self.captured_layer_trace)
    }
    #[must_use]
    pub fn stderr_tail(&self) -> Vec<String> {
        self.stderr_log.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn set_trace_jsonl(&mut self, path: &Path) -> Result<()> {
        self.trace_file = Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .with_context(|| format!("opening session trace {}", path.display()))?,
        );
        Ok(())
    }
    pub fn clear_trace_jsonl(&mut self) { self.trace_file = None; }
    pub fn advance_trace_task_id(&mut self) { self.trace_task_id += 1; }

    pub fn trace_record(&mut self, mut record: serde_json::Value) -> Result<()> {
        if let Some(file) = &mut self.trace_file {
            record["task_id"] = self.trace_task_id.into();
            record["provenance"] = serde_json::to_value(&self.provenance)?;
            serde_json::to_writer(&mut *file, &record)?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        Ok(())
    }

    fn send_raw_rpc(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let mut line = serde_json::to_string(req)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes())?;
        self.stdin.flush()?;
        let resp_line = match self.stdout_rx.recv_timeout(self.rpc_timeout) {
            Ok(Ok(s)) => s,
            Ok(Err(io_err)) => bail!("Qwen stdio worker stdout read error: {io_err}"),
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                bail!("Qwen stdio worker timed out after {:?} waiting for RPC response", self.rpc_timeout);
            }
            Err(RecvTimeoutError::Disconnected) => {
                let tail = self.stderr_tail().join("\n");
                if tail.is_empty() { bail!("Qwen stdio worker closed stdout unexpectedly"); }
                bail!("Qwen stdio worker closed stdout unexpectedly:\n{tail}");
            }
        };
        serde_json::from_str(resp_line.trim()).with_context(|| format!("invalid JSON from worker: {resp_line:?}"))
    }

    pub fn query_stdio_worker(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let resp = self.send_raw_rpc(req)?;
        if let WorkerResponse::Error { message } = &resp { bail!("Qwen stdio worker error: {message}"); }
        if let WorkerResponse::UnknownOp { op } = &resp { bail!("Qwen stdio worker reported unknown op: {op:?}"); }
        Ok(resp)
    }

    pub fn prefill_observation_chunk(&mut self, obs_chunk: ObservationWireChunk) -> Result<(CartridgeBank, Vec<u32>)> {
        let bank = self.resolve_runtime_bank(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs));
        let capture = self.default_capture.clone();
        let out = self.prefill(bank, PenOwner::HarnessPen, obs_chunk.into_lotl(), KvPrefillDisposition::AppendIntraTurnKv, &capture)?;
        Ok((bank, out.token_ids))
    }

    pub fn generate_turn_streaming_with_grammar_cancellable<G: PayloadGrammarAutomaton + ?Sized>(
        &mut self,
        max_tokens_per_turn: usize,
        grammar: &G,
        cancel_requested: Option<&AtomicBool>,
        on_event: impl FnMut(&RelayStreamEvent),
    ) -> Result<CompletedRelayTurn> {
        let capture = self.default_capture.clone();
        let (completed, _) = drive_single_relay_turn(self, 0, max_tokens_per_turn, grammar, &capture, cancel_requested, on_event)?;
        Ok(completed)
    }

    fn effective_capture<'a>(&'a self, explicit: &'a CaptureRequest) -> &'a CaptureRequest {
        if explicit.is_empty() { &self.default_capture } else { explicit }
    }
}

impl WorkerTransport for StdioQwenWorkerClient {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy { self.mounted_cartridge.bank_resolution_policy() }
    fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> { self.manifest_mode_grammars.get(&mode).cloned() }
    fn provenance(&self) -> RuntimeProvenance { self.provenance.clone() }

    fn reset_session(&mut self) -> Result<()> {
        let _ = self.query_stdio_worker(&WorkerRequest::ResetSession)?;
        self.captured_layer_trace.clear();
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        match self.send_raw_rpc(&WorkerRequest::ResetTaskState)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            WorkerResponse::Error { message } => bail!("Qwen stdio worker error: {message}"),
            other => bail!("unexpected response to reset_task_state: {other:?}"),
        }
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::Prefill {
            bank, pen, text: chunk, reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: eff.layers.clone(), capture_residual: eff.values.includes_residual(),
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::Prefilled { token_ids, captured_layers, captured_pre_mlp, top_token_ids } => {
                let merged = merge_legacy_capture(captured_layers, captured_pre_mlp, fb);
                if !merged.is_empty() { self.captured_layer_trace.push(merged.clone()); }
                Ok(PrefillOutcome { token_ids, captured_layers: merged, top_token_ids })
            }
            other => bail!("expected Prefilled response, got {other:?}"),
        }
    }

    fn sample_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        phase: RelayPhase,
        allowed_token_ids: Option<Vec<u32>>,
        grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        let req = WorkerRequest::SampleToken { bank, pen, phase, allowed_token_ids, grammar_spec };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::SampledToken { token_id, token_piece, token_ids, top_token_ids } => {
                let resolved_ids = if token_ids.is_empty() { vec![token_id] } else { token_ids };
                Ok(SampledTokenOutcome { token_id, token_piece, token_ids: resolved_ids, top_token_ids })
            }
            other => bail!("expected SampledToken response, got {other:?}"),
        }
    }

    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::ConsumeToken {
            bank, pen, token_id, capture_layers: eff.layers.clone(), capture_residual: eff.values.includes_residual(),
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::ConsumedToken { token_ids, captured_layers, captured_pre_mlp, top_token_ids }
            | WorkerResponse::Prefilled { token_ids, captured_layers, captured_pre_mlp, top_token_ids } => {
                let merged = merge_legacy_capture(captured_layers, captured_pre_mlp, fb);
                if !merged.is_empty() { self.captured_layer_trace.push(merged.clone()); }
                Ok(ConsumeTokenOutcome { token_ids, captured_layers: merged, top_token_ids })
            }
            other => bail!("expected ConsumedToken response, got {other:?}"),
        }
    }
}
