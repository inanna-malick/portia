//! Live OS-pipe dumb-tensor client (`StdioQwenWorkerClient`), `kv_slot`-multiplexed
//! [`SharedStdioWorkerHandle`], worker protocol, cartridge mount state, and launcher.

mod launch;
mod mount_state;
mod pipes;
mod protocol;
mod session_ops;

pub use launch::{
    resolve_default_cartridge_label, resolve_default_cartridge_label_for_model,
    resolve_default_worker_argv, resolve_default_worker_command,
    resolve_explicit_cartridge_against_roots, spawn_configured_worker,
};
pub use mount_state::{
    is_unpatched_base_cartridge_sentinel, validate_explicit_cartridge_path, CartridgeSelection,
    MountedCartridgeState, RuntimeProvenance,
};
pub use pipes::{
    SharedStdioWorkerHandle, DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
};
pub use protocol::{
    CaptureRequest, CaptureValues, CapturedLayerState, ConsumeTokenOutcome, PrefillOutcome,
    SampledTokenOutcome, WorkerRequest, WorkerResponse, WorkerTransport,
};

use pipes::{
    apply_runtime_ld_library_path, default_worker_rpc_timeout, merge_legacy_capture,
    spawn_stderr_drain, spawn_stdout_line_reader,
};
use anyhow::{bail, Context, Result};
use portia_compiler::model_identity::{
    is_executable_python_candidate, resolve_default_worker_python,
};
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Unavoidable worker-process, OS-pipe, RPC-framing, or constrained-grammar engine failure.
///
/// Propagates fail-fast (`Result::Err`) out of scenario-tree runners rather than masquerading as
/// a per-room model behavioral abort (`SessionRunError` / `CoreProtocolError`).
#[derive(Debug, thiserror::Error)]
pub enum WorkerFatalError {
    #[error("Qwen stdio worker pipe write error: {0}")]
    PipeWrite(String),
    #[error("Qwen stdio worker stdout read error: {0}")]
    StdoutRead(String),
    #[error("Qwen stdio worker timed out after {0:?} waiting for RPC response")]
    Timeout(Duration),
    #[error("Qwen stdio worker closed stdout unexpectedly{0}")]
    UnexpectedEof(String),
    #[error("invalid JSON from worker: {raw:?}: {detail}")]
    InvalidWireJson { raw: String, detail: String },
    #[error("Qwen stdio worker error: {message}")]
    RemoteWorkerError { message: String },
    #[error("Qwen stdio worker reported unknown op: {op:?}")]
    UnknownOp { op: String },
    #[error("{0}")]
    ProtocolMismatch(String),
}

/// Live OS-pipe client that spawns `scripts/portia_qwen_stdio_worker.py` (or any compatible
/// JSON-over-stdio dumb-tensor worker) and implements [`WorkerTransport`].
pub struct StdioQwenWorkerClient {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: Receiver<std::io::Result<String>>,
    stderr_log: Arc<Mutex<Vec<String>>>,
    rpc_timeout: Duration,
    active_kv_slot: Option<String>,
    default_capture: CaptureRequest,
    captured_layer_trace: Vec<LayerMap<CapturedLayerState>>,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    trace_file: Option<std::fs::File>,
    trace_task_id: u64,
    broken_pipe: bool,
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
            active_kv_slot: None,
            default_capture: CaptureRequest::none(),
            captured_layer_trace: Vec::new(),
            manifest_mode_grammars,
            mounted_cartridge,
            trace_file: None,
            trace_task_id: 0,
            broken_pipe: false,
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
        let env_py_set = std::env::var("PORTIA_PYTHON").ok().is_some_and(|s| !s.trim().is_empty());
        let resolved_program = if !env_py_set
            && (program == "python3" || !is_executable_python_candidate(Path::new(program)))
        {
            resolve_default_worker_python(args.first().map(Path::new))
        } else {
            program.to_string()
        };
        let mut cmd = Command::new(&resolved_program);
        cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        apply_runtime_ld_library_path(&mut cmd);
        let child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn stdio worker {resolved_program:?} with args {args:?}"))?;
        Self::from_child(child, mounted_cartridge, manifest_mode_grammars, provenance)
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
    /// Select the active `kv_slot` attached to outgoing session/prefill/sample/consume `WorkerRequest`s.
    /// Passing an empty or whitespace-only string clears `active_kv_slot` back to `None` (default slot).
    pub fn select_kv_slot(&mut self, kv_slot: &str) {
        let trimmed = kv_slot.trim();
        self.active_kv_slot = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    pub fn clear_active_kv_slot(&mut self) { self.active_kv_slot = None; }
    #[must_use]
    pub fn active_kv_slot(&self) -> Option<&str> { self.active_kv_slot.as_deref() }
    #[must_use]
    pub fn captured_layer_trace(&self) -> &[LayerMap<CapturedLayerState>] { &self.captured_layer_trace }
    pub fn take_captured_layer_trace(&mut self) -> Vec<LayerMap<CapturedLayerState>> {
        std::mem::take(&mut self.captured_layer_trace)
    }
    #[must_use]
    pub fn stderr_tail(&self) -> Vec<String> {
        self.stderr_log.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Return `true` when the child worker OS process is still running and its stdio pipes are intact.
    pub fn is_healthy(&mut self) -> bool {
        if self.broken_pipe {
            return false;
        }
        match self.child.try_wait() {
            Ok(None) => true,
            Ok(Some(_)) | Err(_) => {
                self.broken_pipe = true;
                false
            }
        }
    }

    fn send_raw_rpc_on_slot(
        &mut self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        let mut line = req.to_wire_json_with_slot(kv_slot)?;
        line.push('\n');
        if let Err(err) = self.stdin.write_all(line.as_bytes()).and_then(|()| self.stdin.flush()) {
            self.broken_pipe = true;
            let _ = self.child.kill();
            return Err(WorkerFatalError::PipeWrite(err.to_string()).into());
        }
        let resp_line = match self.stdout_rx.recv_timeout(self.rpc_timeout) {
            Ok(Ok(s)) => s,
            Ok(Err(io_err)) => {
                self.broken_pipe = true;
                return Err(WorkerFatalError::StdoutRead(io_err.to_string()).into());
            }
            Err(RecvTimeoutError::Timeout) => {
                self.broken_pipe = true;
                let _ = self.child.kill();
                return Err(WorkerFatalError::Timeout(self.rpc_timeout).into());
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.broken_pipe = true;
                let tail = self.stderr_tail().join("\n");
                let suffix = if tail.is_empty() {
                    String::new()
                } else {
                    format!(":\n{tail}")
                };
                return Err(WorkerFatalError::UnexpectedEof(suffix).into());
            }
        };
        serde_json::from_str(resp_line.trim()).map_err(|e| {
            WorkerFatalError::InvalidWireJson {
                raw: resp_line.clone(),
                detail: e.to_string(),
            }
            .into()
        })
    }

    fn send_raw_rpc(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let slot = self.active_kv_slot.clone();
        self.send_raw_rpc_on_slot(slot.as_deref(), req)
    }

    pub fn query_stdio_worker_on_slot(
        &mut self,
        kv_slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        let resp = self.send_raw_rpc_on_slot(kv_slot, req)?;
        if let WorkerResponse::Error { message } = &resp {
            return Err(WorkerFatalError::RemoteWorkerError {
                message: message.clone(),
            }
            .into());
        }
        if let WorkerResponse::UnknownOp { op } = &resp {
            return Err(WorkerFatalError::UnknownOp { op: op.clone() }.into());
        }
        Ok(resp)
    }

    pub fn query_stdio_worker(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let slot = self.active_kv_slot.clone();
        self.query_stdio_worker_on_slot(slot.as_deref(), req)
    }

    fn prefill_token_batches_on_slot(
        &mut self,
        slot: Option<&str>,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        let request = WorkerRequest::Prefill {
            bank, pen, text: LotlNormalizedWireChunk::from_user_prompt_envelope(""),
            token_batches: batches.to_vec(), reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(), capture_residual: false,
        };
        match self.query_stdio_worker_on_slot(slot, &request)? {
            WorkerResponse::Prefilled { token_ids, .. }
                if token_ids.iter().eq(batches.iter().flatten()) => Ok(()),
            WorkerResponse::Prefilled { .. } => {
                Err(WorkerFatalError::ProtocolMismatch(
                    "worker acknowledged different replay token IDs".into(),
                )
                .into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
    }

    /// Deep-clone per-session KV/DeltaNet cache tensors from `src_slot` into `dst_slot` with
    /// isolated tensor storage (`< 1 ms` VRAM fork). Returns `Ok(true)` when `src_slot` existed,
    /// `Ok(false)` when `src_slot` was absent or when a minimal `--worker-cmd` shell stub returns
    /// `UnknownOp`, and `Err` on worker or pipe errors.
    pub fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        let src_trimmed = src_slot.trim();
        let dst_trimmed = dst_slot.trim();
        if dst_trimmed.is_empty() {
            bail!("clone_kv_slot requires a non-empty dst_slot");
        }
        let req = WorkerRequest::CloneKvSlot {
            src_kv_slot: if src_trimmed.is_empty() {
                "default".to_string()
            } else {
                src_trimmed.to_string()
            },
            dst_kv_slot: dst_trimmed.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotCloned { existed, .. } => {
                if existed && dst_trimmed == self.active_kv_slot.as_deref().unwrap_or("default") {
                    self.captured_layer_trace.clear();
                }
                Ok(existed)
            }
            WorkerResponse::UnknownOp { .. } => Ok(false),
            WorkerResponse::Error { message } => {
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to clone_kv_slot: {other:?}"
            ))
            .into()),
        }
    }

    /// Release per-session KV/DeltaNet cache tensors for `kv_slot` on a shared worker process.
    /// Tolerates `UnknownOp` / `Error` from minimal `--worker-cmd` shell stubs while preserving pipe framing.
    pub fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() { "default" } else { trimmed };
        if self.active_kv_slot.as_deref() == Some(target) {
            self.active_kv_slot = None;
        }
        if !self.is_healthy() {
            return Ok(false);
        }
        let req = WorkerRequest::DropKvSlot {
            kv_slot: target.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotDropped { existed, .. } => Ok(existed),
            WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(false),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to drop_kv_slot: {other:?}"
            ))
            .into()),
        }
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
        Self::drop_kv_slot(self, kv_slot)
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
            token_batches: Vec::new(),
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
            capture_residual: false,
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::Prefilled { token_ids, top_token_ids, .. } => {
                Ok(PrefillOutcome { token_ids, captured_layers: LayerMap::new(), top_token_ids })
            }
            other => bail!("expected Prefilled response, got {other:?}"),
        }
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> Result<()> {
        let slot = self.active_kv_slot.clone();
        self.prefill_token_batches_on_slot(slot.as_deref(), bank, pen, batches, kv_disposition)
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
