//! Live OS-pipe dumb-tensor client (`StdioQwenWorkerClient`), `kv_slot`-multiplexed
//! [`SharedStdioWorkerHandle`], `:18880` HTTP worker client ([`HttpInklingWorkerClient`]),
//! worker protocol, cartridge mount state, and launcher.

mod http_client;
mod launch;
mod mount_state;
mod pipes;
mod protocol;
mod session_ops;

pub use crate::error::WorkerFatalError;
pub use http_client::{
    build_http_worker_reqwest_client, derive_worker_origin_url, hash_local_file_sha256,
    is_http_worker_url, is_remote_http_worker_url, is_remote_worker_target,
    normalize_worker_rpc_endpoints, ConfiguredWorkerClient, HttpBlobClient,
    HttpInklingWorkerClient,
};
pub use launch::{
    connect_configured_http_worker, connect_worker_from_specs, is_inkling_worker_model,
    resolve_and_inspect_worker_cartridge, resolve_default_cartridge_label,
    resolve_default_cartridge_label_for_model, resolve_default_worker_argv,
    resolve_default_worker_command, resolve_explicit_cartridge_against_roots,
    spawn_configured_worker, spawn_configured_worker_any, spawn_configured_worker_with_resolved,
    ResolvedWorkerCartridge,
};
pub use mount_state::{
    is_unpatched_base_cartridge_sentinel, is_unpatched_base_or_stock_sentinel,
    resolve_cartridge_request_spec_with_env, resolve_effective_cartridge_request_spec,
    validate_explicit_cartridge_path, MountedCartridgeState, RuntimeProvenance,
};
pub use pipes::{
    SharedStdioWorkerHandle, DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS,
    DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS, DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
};
pub use protocol::{
    CaptureRequest, CaptureValues, CapturedLayerState, ClonedKvSlotOutcome, ConsumeTokenOutcome,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, Visit48SidecarOutcome, WorkerRequest,
    WorkerResponse, WorkerTransport,
};

use crate::error::{Result, RuntimeError, WorkerLaunchError};
use pipes::{
    apply_runtime_ld_library_path, default_worker_rpc_timeout_with_flag,
    effective_timeout_for_request, merge_legacy_capture,
    prepare_remote_safe_deflated_intervention, prepare_remote_safe_deflated_siblings_request,
    prepare_remote_safe_turn_spec, spawn_stderr_drain, spawn_stdout_line_reader,
};
use portia_compiler::model_identity::{
    is_executable_python_candidate, resolve_default_worker_python,
};
use portia_compiler::wire_layer::LayerMap;
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan, SnapshotId,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest, ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchRequest, GenerateRawTokensRequest, InspectBf16ForwardRequest,
    QwenDeflatedSiblingsRequest, ReloadCartridgeReply, ReloadCartridgeRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Live OS-pipe client that spawns `scripts/portia_qwen_stdio_worker.py` or
/// `scripts/portia_inkling_stdio_worker.py` and implements [`WorkerTransport`].
pub struct StdioQwenWorkerClient {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: Receiver<std::io::Result<String>>,
    stderr_log: Arc<Mutex<Vec<String>>>,
    rpc_timeout: Duration,
    rpc_timeout_explicit: bool,
    own_process_group: bool,
    is_remote: bool,
    active_kv_slot: Option<String>,
    default_capture: CaptureRequest,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    expected_handshake_cartridge: Option<(bool, Option<String>)>,
    trace_file: Option<std::fs::File>,
    trace_task_id: u64,
    broken_pipe: bool,
    worker_poisoned: bool,
    last_explicit_executable_ready: Option<bool>,
    executable_ready: bool,
    pub provenance: RuntimeProvenance,
}

impl Drop for StdioQwenWorkerClient {
    fn drop(&mut self) {
        self.kill_child_tree();
        let _ = self.child.wait();
    }
}

impl StdioQwenWorkerClient {
    /// OS process ID of the live child worker subprocess.
    #[must_use]
    pub fn worker_pid(&self) -> u32 {
        self.child.id()
    }

    /// Hot-reload or unmount (`None` / `"none"`) a `WireCartridgeManifestJson` in place on the
    /// live child worker without respawning Python or reallocating base-model GPU weights.
    pub fn reload_cartridge_in_place(
        &mut self,
        cartridge_path: Option<&Path>,
        expected_sha256: Option<&str>,
    ) -> Result<ReloadCartridgeReply> {
        let normalized_path =
            cartridge_path.filter(|p| !is_unpatched_base_or_stock_sentinel(p));
        let req = WorkerRequest::ReloadCartridge {
            request: ReloadCartridgeRequest {
                cartridge_path: normalized_path.map(Path::to_path_buf),
                expected_sha256: expected_sha256.map(str::to_owned),
            },
        };
        match self.query_stdio_worker_on_slot(None, &req)? {
            WorkerResponse::ReloadedCartridge { reply } => {
                if reply.cartridge_mounted {
                    let available_banks = reply
                        .available_banks
                        .iter()
                        .filter_map(|k| CartridgeBank::from_wire_key(k))
                        .filter(|&b| b != CartridgeBank::Base)
                        .collect();
                    if !matches!(self.mounted_cartridge, MountedCartridgeState::ShellWorkerAllBanks)
                    {
                        self.mounted_cartridge = MountedCartridgeState::LoadedManifest {
                            available_banks,
                        };
                    }
                    self.provenance.cartridge_sha256 = reply
                        .cartridge_sha256
                        .clone()
                        .or_else(|| expected_sha256.map(str::to_owned));
                    if let Some(ref mut mh) = self.provenance.measured_hello {
                        mh.mounted_banks_sha256 = reply.mounted_banks_sha256.clone();
                    }
                } else {
                    if !matches!(self.mounted_cartridge, MountedCartridgeState::ShellWorkerAllBanks)
                    {
                        self.mounted_cartridge = MountedCartridgeState::UnpatchedBaseTrunk;
                    }
                    self.provenance.cartridge_sha256 = None;
                    if let Some(ref mut mh) = self.provenance.measured_hello {
                        mh.mounted_banks_sha256 = None;
                    }
                }
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReloadedCartridge response, got {other:?}"
            ))
            .into()),
        }
    }

    fn kill_child_tree(&mut self) {
        #[cfg(unix)]
        if self.own_process_group {
            if let Ok(pgid) = i32::try_from(self.child.id()) {
                if pgid > 0 {
                    let _ = nix::sys::signal::killpg(
                        nix::unistd::Pid::from_raw(pgid),
                        nix::sys::signal::Signal::SIGKILL,
                    );
                }
            }
        }
        let _ = self.child.kill();
    }

    pub fn from_child(
        mut child: Child,
        mounted_cartridge: MountedCartridgeState,
        manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
        provenance: RuntimeProvenance,
    ) -> Result<Self> {
        let stdin = child
            .stdin
            .take()
            .ok_or(WorkerLaunchError::MissingChildPipe { pipe: "stdin" })?;
        let stdout = child
            .stdout
            .take()
            .ok_or(WorkerLaunchError::MissingChildPipe { pipe: "stdout" })?;
        let stderr = child
            .stderr
            .take()
            .ok_or(WorkerLaunchError::MissingChildPipe { pipe: "stderr" })?;
        let (rpc_timeout, rpc_timeout_explicit) = default_worker_rpc_timeout_with_flag();
        Ok(Self {
            child,
            stdin,
            stdout_rx: spawn_stdout_line_reader(stdout),
            stderr_log: spawn_stderr_drain(stderr),
            rpc_timeout,
            rpc_timeout_explicit,
            own_process_group: false,
            is_remote: is_remote_worker_target(None, None),
            active_kv_slot: None,
            default_capture: CaptureRequest::none(),
            manifest_mode_grammars,
            mounted_cartridge,
            expected_handshake_cartridge: None,
            trace_file: None,
            trace_task_id: 0,
            broken_pipe: false,
            worker_poisoned: false,
            last_explicit_executable_ready: None,
            executable_ready: false,
            provenance,
        })
    }

    pub fn spawn_shell(cmd_line: &str) -> Result<Self> {
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(cmd_line)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        apply_runtime_ld_library_path(&mut cmd);
        let child = cmd.spawn().map_err(|source| WorkerLaunchError::SpawnFailed {
            program: cmd_line.to_string(),
            source,
        })?;
        let mut client = Self::from_child(
            child,
            MountedCartridgeState::ShellWorkerAllBanks,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )?;
        client.own_process_group = cfg!(unix);
        client.is_remote = is_remote_worker_target(Some(cmd_line), None);
        Ok(client)
    }

    pub fn spawn_argv(
        program: &str,
        args: &[String],
        mounted_cartridge: MountedCartridgeState,
        manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
        provenance: RuntimeProvenance,
    ) -> Result<Self> {
        let env_py_set = std::env::var("PORTIA_PYTHON")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
        let resolved_program = if !env_py_set
            && (program == "python3" || !is_executable_python_candidate(Path::new(program)))
        {
            resolve_default_worker_python(args.first().map(Path::new))
        } else {
            program.to_string()
        };
        let mut cmd = Command::new(&resolved_program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        apply_runtime_ld_library_path(&mut cmd);
        let child = cmd.spawn().map_err(|source| WorkerLaunchError::SpawnFailed {
            program: format!("{resolved_program} {args:?}"),
            source,
        })?;
        let mut client =
            Self::from_child(child, mounted_cartridge, manifest_mode_grammars, provenance)?;
        client.own_process_group = cfg!(unix);
        Ok(client)
    }

    #[must_use]
    pub const fn mounted_cartridge(&self) -> &MountedCartridgeState {
        &self.mounted_cartridge
    }
    #[must_use]
    pub fn has_manifest_bank(&self, bank: CartridgeBank) -> bool {
        self.mounted_cartridge.has_manifest_bank(bank)
    }
    #[must_use]
    pub fn resolve_runtime_bank(&self, preferred: CartridgeBank) -> CartridgeBank {
        self.mounted_cartridge
            .bank_resolution_policy()
            .resolve(preferred)
    }
    #[must_use]
    pub const fn manifest_mode_grammars(&self) -> &BTreeMap<Mode, GrammarCartridgeSpec> {
        &self.manifest_mode_grammars
    }
    pub fn set_rpc_timeout(&mut self, timeout: Duration) {
        self.rpc_timeout = timeout;
        self.rpc_timeout_explicit = true;
    }
    pub fn set_remote_worker(&mut self, is_remote: bool) {
        self.is_remote = is_remote;
    }
    #[must_use]
    pub fn is_remote(&self) -> bool {
        self.is_remote || is_remote_worker_target(None, None)
    }
    pub fn set_default_capture(&mut self, capture: CaptureRequest) {
        self.default_capture = capture;
    }
    pub fn select_kv_slot(&mut self, kv_slot: &str) {
        let trimmed = kv_slot.trim();
        self.active_kv_slot = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    #[must_use]
    pub fn active_kv_slot(&self) -> Option<&str> {
        self.active_kv_slot.as_deref()
    }
    #[must_use]
    pub fn stderr_tail(&self) -> Vec<String> {
        self.stderr_log.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) const fn last_explicit_executable_ready(&self) -> Option<bool> {
        self.last_explicit_executable_ready
    }

    pub(crate) fn mark_unhealthy_poisoned(&mut self) {
        self.executable_ready = false;
        self.worker_poisoned = true;
        self.broken_pipe = true;
        self.kill_child_tree();
    }

    /// Return `true` when the child worker OS process is still running, unpoisoned, `executable_ready`
    /// (whenever handshake readiness was reported), and its stdio pipes are intact.
    pub fn is_healthy(&mut self) -> bool {
        if self.broken_pipe || self.worker_poisoned {
            return false;
        }
        if (self.provenance.measured_hello.is_some()
            || self.last_explicit_executable_ready.is_some())
            && !self.executable_ready
        {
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
        let timeout =
            effective_timeout_for_request(self.rpc_timeout, self.rpc_timeout_explicit, req);
        if let Err(err) = self
            .stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.flush())
        {
            self.broken_pipe = true;
            self.kill_child_tree();
            return Err(WorkerFatalError::PipeWrite(err.to_string()).into());
        }
        let resp_line = match self.stdout_rx.recv_timeout(timeout) {
            Ok(Ok(s)) => s,
            Ok(Err(io_err)) => {
                self.broken_pipe = true;
                return Err(WorkerFatalError::StdoutRead(io_err.to_string()).into());
            }
            Err(RecvTimeoutError::Timeout) => {
                self.broken_pipe = true;
                self.kill_child_tree();
                return Err(WorkerFatalError::Timeout(timeout).into());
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
        let trimmed = resp_line.trim();
        let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
            WorkerFatalError::InvalidWireJson {
                raw: resp_line.clone(),
                detail: e.to_string(),
            }
        })?;
        if matches!(
            req,
            WorkerRequest::RuntimeMetadata | WorkerRequest::ReloadCartridgeBundle { .. }
        ) {
            self.last_explicit_executable_ready = val
                .get("executable_ready")
                .and_then(serde_json::Value::as_bool);
        }
        serde_json::from_value(val).map_err(|e| {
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
            if message.contains("worker_poisoned") {
                self.mark_unhealthy_poisoned();
            }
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
            bank,
            pen,
            text: LotlNormalizedWireChunk::from_user_prompt_envelope(""),
            token_batches: batches.to_vec(),
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        match self.query_stdio_worker_on_slot(slot, &request)? {
            WorkerResponse::Prefilled { token_ids, .. }
                if token_ids.iter().eq(batches.iter().flatten()) =>
            {
                Ok(())
            }
            WorkerResponse::Prefilled { .. } => Err(WorkerFatalError::ProtocolMismatch(
                "worker acknowledged different replay token IDs".into(),
            )
            .into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Prefilled response, got {other:?}"
            ))
            .into()),
        }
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
        let src_trimmed = src_slot.trim();
        let dst_trimmed = dst_slot.trim();
        if dst_trimmed.is_empty() {
            return Err(RuntimeError::invalid_transition(
                "clone_kv_slot requires a non-empty dst_slot",
            ));
        }
        let resolved_src = if src_trimmed.is_empty() {
            "default".to_string()
        } else {
            src_trimmed.to_string()
        };
        let req = WorkerRequest::CloneKvSlot {
            src_kv_slot: resolved_src.clone(),
            dst_kv_slot: dst_trimmed.to_string(),
            dst_role_bank,
            reprefill_spans,
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::KvSlotCloned {
                src_kv_slot,
                dst_kv_slot,
                existed,
                reprefilled,
                seq_len,
                prefix_sha256,
            } => {
                if src_kv_slot.trim() != resolved_src || dst_kv_slot.trim() != dst_trimmed {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "clone_kv_slot echoed mismatched slot IDs: requested ({resolved_src:?} -> {dst_trimmed:?}), got ({src_kv_slot:?} -> {dst_kv_slot:?})"
                    ))
                    .into());
                }
                Ok(ClonedKvSlotOutcome {
                    src_kv_slot,
                    dst_kv_slot,
                    existed,
                    reprefilled,
                    seq_len,
                    prefix_sha256,
                })
            }
            WorkerResponse::UnknownOp { .. } => Ok(ClonedKvSlotOutcome {
                src_kv_slot: resolved_src,
                dst_kv_slot: dst_trimmed.to_string(),
                existed: false,
                reprefilled: false,
                seq_len: 0,
                prefix_sha256: None,
            }),
            WorkerResponse::Error { message } => {
                if message.contains("worker_poisoned") {
                    self.mark_unhealthy_poisoned();
                }
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to clone_kv_slot: {other:?}"
            ))
            .into()),
        }
    }

    #[must_use]
    pub const fn is_executable_ready(&self) -> bool {
        self.executable_ready
    }

    #[must_use]
    pub const fn measured_hello(&self) -> Option<&portia_core::MeasuredWorkerHello> {
        self.provenance.measured_hello.as_ref()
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

    pub fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        let trimmed = kv_slot.trim();
        let target = if trimmed.is_empty() {
            "default"
        } else {
            trimmed
        };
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

    pub fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if self
            .active_kv_slot
            .as_deref()
            .is_some_and(|s| s.starts_with(trimmed))
        {
            self.active_kv_slot = None;
        }
        if !self.is_healthy() {
            return Ok(Vec::new());
        }
        let req = WorkerRequest::DropKvSlotsPrefix {
            prefix: trimmed.to_string(),
        };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::DroppedKvSlots { dropped_slots } => Ok(dropped_slots),
            WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(Vec::new()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to drop_kv_slots_prefix: {other:?}"
            ))
            .into()),
        }
    }

    fn effective_capture<'a>(&'a self, explicit: &'a CaptureRequest) -> &'a CaptureRequest {
        if explicit.is_empty() {
            &self.default_capture
        } else {
            explicit
        }
    }
}

impl WorkerTransport for StdioQwenWorkerClient {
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
        let _ = self.query_stdio_worker(&WorkerRequest::ResetSession)?;
        Ok(())
    }

    fn reset_task_state(&mut self) -> Result<()> {
        match self.send_raw_rpc(&WorkerRequest::ResetTaskState)? {
            WorkerResponse::Prefilled { .. } | WorkerResponse::UnknownOp { .. } => Ok(()),
            WorkerResponse::Error { message } => {
                if message.contains("worker_poisoned") {
                    self.mark_unhealthy_poisoned();
                }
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

    fn clone_kv_slot_with_role(
        &mut self,
        src: &str,
        dst: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        Self::clone_kv_slot_with_role(self, src, dst, dst_role_bank, reprefill_spans)
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        Self::drop_kv_slot(self, kv_slot)
    }

    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> Result<Vec<String>> {
        Self::drop_kv_slots_prefix(self, prefix)
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> Result<InactiveSlotsPagedOutcome> {
        let req = WorkerRequest::PageInactiveSlots { active_kv_slots };
        match self.send_raw_rpc_on_slot(None, &req)? {
            WorkerResponse::InactiveSlotsPaged {
                paged_to_cpu_slots,
                resident_gpu_slots,
            } => Ok(InactiveSlotsPagedOutcome {
                paged_to_cpu_slots,
                resident_gpu_slots,
            }),
            WorkerResponse::UnknownOp { .. } => Ok(InactiveSlotsPagedOutcome::default()),
            WorkerResponse::Error { message } => {
                if message.contains("worker_poisoned") {
                    self.mark_unhealthy_poisoned();
                }
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "unexpected response to page_inactive_slots: {other:?}"
            ))
            .into()),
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
            token_batches: Vec::new(),
            bank,
            pen,
            text: chunk,
            reset_kv: kv_disposition.should_reset_kv(),
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::Prefilled {
                token_ids,
                captured_layers,
                captured_sites,
                captured_pre_mlp,
                top_token_ids,
            } => Ok(PrefillOutcome {
                token_ids,
                captured_layers: merge_legacy_capture(captured_layers, captured_pre_mlp, fb),
                captured_sites,
                top_token_ids,
            }),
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
        match self.query_stdio_worker(&req)? {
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
        let req = WorkerRequest::SampleToken {
            bank,
            pen,
            phase,
            allowed_token_ids,
            grammar_spec,
        };
        match self.query_stdio_worker(&req)? {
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
        let eff = self.effective_capture(capture);
        let fb = eff.layers.first().copied();
        let req = WorkerRequest::ConsumeToken {
            bank,
            pen,
            token_id,
            capture_layers: eff.layers.clone(),
            capture_sites: eff.sites.clone(),
            capture_residual: eff.values.includes_residual(),
        };
        match self.query_stdio_worker(&req)? {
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
            } => Ok(ConsumeTokenOutcome {
                token_ids,
                captured_layers: merge_legacy_capture(captured_layers, captured_pre_mlp, fb),
                captured_sites,
                top_token_ids,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ConsumedToken response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span(
        &mut self,
        mut spec: ExoIsaTurnRequestSpec,
        capture: &CaptureRequest,
    ) -> Result<GeneratedSpanOutcome> {
        let eff = self.effective_capture(capture);
        if spec.capture_sites.is_empty() && !eff.sites.is_empty() {
            spec.capture_sites = eff.sites.clone();
            spec.capture_residual = eff.values.includes_residual();
        }
        prepare_remote_safe_turn_spec(&mut spec, self.is_remote())?;
        let req = WorkerRequest::GenerateSpan { spec };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::GeneratedSpan { output } => Ok(output),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpan response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span_batch_settled(
        &mut self,
        mut specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<SpanBatchMemberOutcome>> {
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let eff = self.effective_capture(capture);
        if !eff.sites.is_empty() {
            let sites = eff.sites.clone();
            let include_residual = eff.values.includes_residual();
            for spec in &mut specs {
                if spec.capture_sites.is_empty() {
                    spec.capture_sites = sites.clone();
                    spec.capture_residual = include_residual;
                }
            }
        }
        let is_remote = self.is_remote();
        let default_slot = self.active_kv_slot.as_deref().unwrap_or("default");
        let slot_ids: Vec<String> = specs
            .iter()
            .map(|s| {
                s.kv_slot
                    .as_ref()
                    .map_or_else(|| default_slot.to_string(), |k| k.as_str().trim().to_string())
            })
            .collect();
        for spec in &mut specs {
            prepare_remote_safe_turn_spec(spec, is_remote)?;
        }
        let req = WorkerRequest::GenerateSpanBatch { specs };
        match self.send_raw_rpc(&req)? {
            WorkerResponse::GeneratedSpanBatch { outputs } => {
                if outputs.len() != slot_ids.len() {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatch returned {} outputs for {} requested specs",
                        outputs.len(),
                        slot_ids.len()
                    ))
                    .into());
                }
                Ok(slot_ids
                    .into_iter()
                    .zip(outputs)
                    .map(|(slot_id, out)| SpanBatchMemberOutcome::Committed {
                        slot_id,
                        output: Box::new(out),
                    })
                    .collect())
            }
            WorkerResponse::GeneratedSpanBatchPartial { outcomes } => {
                if outcomes.len() != slot_ids.len() {
                    return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "GeneratedSpanBatchPartial returned {} outcomes for {} requested specs",
                        outcomes.len(),
                        slot_ids.len()
                    ))
                    .into());
                }
                Ok(outcomes)
            }
            WorkerResponse::Error { message } => {
                if message.contains("worker_poisoned") {
                    self.mark_unhealthy_poisoned();
                }
                Err(WorkerFatalError::RemoteWorkerError { message }.into())
            }
            WorkerResponse::UnknownOp { op } => Err(WorkerFatalError::UnknownOp { op }.into()),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedSpanBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> Result<Vec<GeneratedSpanOutcome>> {
        let outcomes = self.generate_span_batch_settled(specs, capture)?;
        let mut outputs = Vec::with_capacity(outcomes.len());
        let mut first_err: Option<String> = None;
        for item in outcomes {
            match item {
                SpanBatchMemberOutcome::Committed { output, .. } => outputs.push(*output),
                SpanBatchMemberOutcome::Failed { slot_id, error } => {
                    if first_err.is_none() {
                        first_err = Some(format!("slot {slot_id:?}: {error}"));
                    }
                }
            }
        }
        if let Some(message) = first_err {
            return Err(WorkerFatalError::RemoteWorkerError { message }.into());
        }
        Ok(outputs)
    }

    fn generate_deflated_siblings(
        &mut self,
        mut request: ExoDeflatedSiblingsRequest,
    ) -> Result<GeneratedDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.base_turn.capture_sites.is_empty() && !self.default_capture.sites.is_empty() {
            request.base_turn.capture_sites = self.default_capture.sites.clone();
            request.base_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        prepare_remote_safe_deflated_siblings_request(&mut request, self.is_remote())?;
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Inkling(request.clone()),
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Inkling(reply),
            } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Inkling GeneratedDeflatedSiblings response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_qwen_deflated_siblings(
        &mut self,
        mut request: QwenDeflatedSiblingsRequest,
    ) -> Result<GeneratedQwenDeflatedSiblingsOutcome> {
        request.validate()?;
        if request.qwen_turn.capture_layers.is_empty() && !self.default_capture.layers.is_empty() {
            request.qwen_turn.capture_layers = self.default_capture.layers.clone();
            request.qwen_turn.capture_residual = self.default_capture.values.includes_residual();
        }
        // Preserve `whitener_ref` (`safetensors_path` + `sha256`) verbatim; never strip to inline JSON arrays.
        let req = WorkerRequest::GenerateDeflatedSiblings {
            request: DeflatedSiblingsWireRequest::Qwen(request.clone()),
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::GeneratedDeflatedSiblings {
                reply: DeflatedSiblingsWireReply::Qwen(reply),
            } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected Qwen GeneratedDeflatedSiblings response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GeneratedRawTokensOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokens { request };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::GeneratedRawTokens { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokens response, got {other:?}"
            ))
            .into()),
        }
    }

    fn generate_raw_tokens_batch(
        &mut self,
        request: GenerateRawTokensBatchRequest,
    ) -> Result<GeneratedRawTokensBatchOutcome> {
        request.validate()?;
        let req = WorkerRequest::GenerateRawTokensBatch {
            request: request.clone(),
        };
        match self.query_stdio_worker_on_slot(None, &req)? {
            WorkerResponse::GeneratedRawTokensBatch { reply } => {
                reply.validate_against(&request)?;
                Ok(reply)
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected GeneratedRawTokensBatch response, got {other:?}"
            ))
            .into()),
        }
    }

    fn inspect_bf16_forward(
        &mut self,
        request: InspectBf16ForwardRequest,
    ) -> Result<InspectedBf16ForwardOutcome> {
        request.validate()?;
        let req = WorkerRequest::InspectBf16Forward { request };
        match self.query_stdio_worker_on_slot(None, &req)? {
            WorkerResponse::InspectedBf16Forward { reply } => Ok(reply),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected InspectedBf16Forward response, got {other:?}"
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
        self.replay_from_snapshot_with_sha(
            snapshot_id,
            prefix_unchanged_tokens,
            None,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }

    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedSnapshotOutcome> {
        let req = WorkerRequest::ReplayFromSnapshot {
            snapshot_id,
            prefix_unchanged_tokens,
            expected_prefix_sha256,
            suffix_spans,
            save_post_replay_snapshot,
        };
        match self.query_stdio_worker(&req)? {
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

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        mut intervention: ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> Result<ReplayedDeflatedTurnOutcome> {
        intervention
            .validate("StdioQwenWorkerClient::replay_deflated_turn")
            .map_err(|e| WorkerFatalError::ProtocolMismatch(e.to_string()))?;
        prepare_remote_safe_deflated_intervention(&mut intervention, self.is_remote())?;
        let req = WorkerRequest::ReplayDeflatedTurn {
            spans,
            intervention,
            save_post_turn_snapshot,
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::ReplayedDeflatedTurn { seq_len_after } => {
                Ok(ReplayedDeflatedTurnOutcome { seq_len_after })
            }
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReplayedDeflatedTurn response, got {other:?}"
            ))
            .into()),
        }
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> Result<SplicedKvSlotOutcome> {
        let req = WorkerRequest::SpliceKvSlot {
            splice,
            replacement_spans,
            save_post_splice_snapshot,
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::KvSlotSpliced {
                receipt,
                seq_len_after,
            } => Ok(SplicedKvSlotOutcome {
                receipt,
                seq_len_after,
            }),
            other => Err(WorkerFatalError::ProtocolMismatch(format!(
                "expected KvSlotSpliced response, got {other:?}"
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
            output_safetensors_path: Some(output_safetensors_path),
            emit_output_blob: false,
            site_steps,
            spans,
            top_k_coda_logits,
        };
        match self.query_stdio_worker(&req)? {
            WorkerResponse::CapturedVisit48Sidecar {
                output_safetensors_path,
                output_blob_sha256,
                schema_version,
                num_tokens,
                num_visit_steps,
                sha256,
            } => Ok(Visit48SidecarOutcome {
                output_safetensors_path,
                output_blob_sha256,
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
