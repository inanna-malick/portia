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
    connect_configured_http_worker, connect_qwen_worker_endpoint, connect_worker_from_specs,
    find_worker_cartridge_path, is_inkling_worker_model, resolve_and_inspect_worker_cartridge,
    resolve_default_cartridge_label,
    resolve_default_cartridge_label_for_model, resolve_default_worker_argv,
    resolve_default_worker_command, resolve_explicit_cartridge_against_roots,
    spawn_configured_worker, spawn_configured_worker_with_resolved,
    ResolvedWorkerCartridge,
};
pub use mount_state::{
    resolve_cartridge_request_spec_with_env, resolve_effective_cartridge_request_spec,
    validate_cartridge_request, MountedCartridgeState, RuntimeProvenance,
};
pub use pipes::{
    FrontierStdioWorker, PhysicalQwenWorker, WeakPhysicalQwenWorker, SharedStdioWorkerHandle, DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS,
    DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS, DEFAULT_WORKER_RPC_TIMEOUT_SECS, MAX_WORKER_LINE_BYTES,
};
#[doc(hidden)]
pub use protocol::FrontierActiveToken;
pub use protocol::{
    with_frontier_active, CaptureRequest, CaptureValues, CapturedLayerState, ClonedKvSlotOutcome,
    ConsumeTokenOutcome, FrontierBatchWidths, FrontierSlotReply, FrontierSlotRequest,
    GeneratedDeflatedSiblingsOutcome, GeneratedQwenDeflatedSiblingsOutcome,
    GeneratedRawTokensBatchOutcome, GeneratedRawTokensOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, InspectedBf16ForwardOutcome, PrefillOutcome,
    ReplayedDeflatedTurnOutcome, ReplayedSnapshotOutcome, SampledTokenOutcome,
    SpanBatchMemberOutcome, SplicedKvSlotOutcome, VerifiedCausalForkSwapOutcome,
    Visit48SidecarOutcome, WorkerErrorKind,
    WorkerRequest, WorkerResponse, WorkerTransport,
};

#[cfg(test)]
pub(in crate::stdio_client) static TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

use crate::error::{Result, WorkerLaunchError};
use pipes::{
    apply_runtime_ld_library_path, default_worker_rpc_timeout_with_flag,
    effective_timeout_for_request,
    spawn_stderr_drain, spawn_stdout_line_reader,
};
use portia_arch::model_identity::{is_executable_python_candidate, resolve_default_worker_python};
use portia_core::coords::VisitStepIndex;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoDeflatedSiblingsRequest, KvSlotId, ReplaySuffixSpan, SnapshotId,
};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::protocol::{
    ExoIsaTurnRequestSpec,
    GenerateRawTokensBatchRequest, GenerateRawTokensRequest, InspectBf16ForwardRequest,
    QwenDeflatedSiblingsRequest, ReloadCartridgeReply, ReloadCartridgeRequest,
    VerifyCausalForkSwapRequest,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner,
};
use std::collections::{BTreeMap, VecDeque};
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
    launch_command: Option<Vec<String>>,
    stdin: ChildStdin,
    stdout_rx: Receiver<std::io::Result<String>>,
    stderr_log: Arc<Mutex<VecDeque<String>>>,
    rpc_timeout: Duration,
    rpc_timeout_explicit: bool,
    own_process_group: bool,
    is_remote: bool,
    active_kv_slot: Option<String>,
    default_capture: CaptureRequest,
    manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    mounted_cartridge: MountedCartridgeState,
    expected_handshake_cartridge: Option<(bool, Option<String>)>,
    trace: session_ops::StdioTrace,
    broken_pipe: bool,
    worker_poisoned: bool,
    last_explicit_executable_ready: Option<bool>,
    frontier_max_batch_size: Option<usize>,
    executable_ready: bool,
    pub provenance: RuntimeProvenance,
}

impl Drop for StdioQwenWorkerClient {
    fn drop(&mut self) {
        self.kill_child_tree();
        let _ = self.child.wait();
    }
}

mod connection;
impl StdioQwenWorkerClient {
    /// Exact shell or argv invocation for linking a calibration checkpoint to its worker producer.
    /// Clients built from an already-running child have no measured launch command.
    #[must_use]
    pub fn launch_command(&self) -> Option<&[String]> {
        self.launch_command.as_deref()
    }

    /// OS process ID of the live child worker subprocess.
    #[must_use]
    pub fn worker_pid(&self) -> u32 {
        self.child.id()
    }

    /// Hot-reload or unmount (`None`) a `WireCartridgeManifestJson` in place on the
    /// live child worker without respawning Python or reallocating base-model GPU weights.
    pub fn reload_cartridge_in_place(
        &mut self,
        cartridge_path: Option<&Path>,
        expected_sha256: Option<&str>,
    ) -> Result<ReloadCartridgeReply> {
        let inspected = cartridge_path.map(pipes::load_inspected_manifest).transpose()?;
        let actual_sha = inspected.as_ref().and_then(|c| c.provenance().cartridge_sha256.as_deref());
        if expected_sha256.is_some() && actual_sha != expected_sha256 {
            return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
        }
        let expected_mount = inspected.as_ref().map(MountedCartridgeState::from_inspected)
            .unwrap_or(MountedCartridgeState::UnpatchedBaseTrunk);
        let req = WorkerRequest::ReloadCartridge {
            request: ReloadCartridgeRequest {
                cartridge_path: cartridge_path.map(Path::to_path_buf),
                expected_sha256: actual_sha.map(str::to_owned),
                expected_recurrent_shutter_sha256: inspected.as_ref()
                    .and_then(portia_arch::model_identity::InspectedCartridge::bank_release)
                    .map(|release| release.recurrent_shutter_sha256())
                    .transpose()
                    .map_err(|err| WorkerLaunchError::MeasuredHelloMismatch {detail: err.to_string()})?
                    .flatten(),
            },
        };
        match self.query_stdio_worker_on_slot(None, &req)? {
            WorkerResponse::ReloadedCartridge { reply } => {
                let banks: std::collections::BTreeSet<_> = reply
                    .available_banks
                    .iter()
                    .map(|key| {
                        CartridgeBank::from_wire_key(key).ok_or_else(|| {
                            WorkerFatalError::ProtocolMismatch(format!("unknown bank {key}"))
                        })
                    })
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|err| self.fail_fatal(err))?;
                let mut provenance = self.provenance.clone();
                provenance.bank_release = inspected.as_ref().and_then(|c| c.provenance().bank_release.clone());
                provenance.cartridge_mounted = reply.cartridge_mounted;
                provenance.cartridge_sha256 = reply.cartridge_sha256.clone();
                provenance.cartridge_path = cartridge_path.map(|p| p.display().to_string());
                if let Some(hello) = &mut provenance.measured_hello {
                    hello.mounted_banks_sha256 = reply.mounted_banks_sha256.clone();
                    hello.recurrent_shutter_sha256 = reply.recurrent_shutter_sha256.clone();
                }
                if reply.cartridge_sha256.as_deref() != actual_sha || (cartridge_path.is_none() && reply.cartridge_mounted) {
                    self.mark_unhealthy_poisoned();
                    return Err(WorkerLaunchError::CartridgeChangedDuringHandshake.into());
                }
                self.mounted_cartridge = expected_mount.observe(&provenance, banks).inspect_err(|_| self.mark_unhealthy_poisoned())?;
                self.manifest_mode_grammars = match inspected {
                    Some(portia_arch::model_identity::InspectedCartridge::Layer { manifest, .. }) => manifest.mode_grammars,
                    Some(portia_arch::model_identity::InspectedCartridge::Site { manifest, .. }) => manifest.mode_grammars,
                    Some(portia_arch::model_identity::InspectedCartridge::UnpatchedBase { .. }) | None => Default::default(),
                };
                self.expected_handshake_cartridge = Some((reply.cartridge_mounted, reply.cartridge_sha256.clone()));
                self.provenance = provenance;
                Ok(reply)
            }
            other => Err(self.fail_fatal(WorkerFatalError::ProtocolMismatch(format!(
                "expected ReloadedCartridge response, got {other:?}"
            )))),
        }
    }

    fn kill_child_tree(&mut self) {
        #[cfg(unix)]
        if self.own_process_group {
            self.own_process_group = false;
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
            launch_command: None,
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
            trace: session_ops::StdioTrace::default(),
            broken_pipe: false,
            worker_poisoned: false,
            last_explicit_executable_ready: None,
            frontier_max_batch_size: None,
            executable_ready: false,
            provenance,
        })
    }

    fn spawn_piped(
        mut cmd: Command,
        spawn_err_program: String,
        launch_command: Vec<String>,
        mounted_cartridge: MountedCartridgeState,
        manifest_mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
        provenance: RuntimeProvenance,
    ) -> Result<Self> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        apply_runtime_ld_library_path(&mut cmd);
        #[cfg(target_os = "linux")]
        let child = spawn_child_with_linux_pdeathsig(cmd).map_err(|source| {
            WorkerLaunchError::SpawnFailed {
                program: spawn_err_program,
                source,
            }
        })?;
        #[cfg(not(target_os = "linux"))]
        let child = cmd
            .spawn()
            .map_err(|source| WorkerLaunchError::SpawnFailed {
                program: spawn_err_program,
                source,
            })?;
        let mut client =
            Self::from_child(child, mounted_cartridge, manifest_mode_grammars, provenance)?;
        client.own_process_group = cfg!(unix);
        client.launch_command = Some(launch_command);
        Ok(client)
    }

    pub fn spawn_shell(cmd_line: &str) -> Result<Self> {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(cmd_line);
        let mut client = Self::spawn_piped(
            cmd,
            cmd_line.to_string(),
            vec!["sh".into(), "-c".into(), cmd_line.into()],
            MountedCartridgeState::ShellWorkerAllBanks,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )?;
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
        cmd.args(args);
        let spawn_err_program = format!("{resolved_program} {args:?}");
        let launch_command = std::iter::once(resolved_program)
            .chain(args.iter().cloned())
            .collect();
        Self::spawn_piped(
            cmd,
            spawn_err_program,
            launch_command,
            mounted_cartridge,
            manifest_mode_grammars,
            provenance,
        )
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
        self.bank_resolution_policy().resolve(preferred)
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
    pub const fn is_remote(&self) -> bool {
        self.is_remote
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
        self.stderr_log
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub(crate) const fn last_explicit_executable_ready(&self) -> Option<bool> {
        self.last_explicit_executable_ready
    }

    /// Frontier batching is available only after a capable worker's measured handshake.
    #[must_use]
    pub fn frontier_max_batch_size(&self) -> Option<usize> {
        self.provenance
            .measured_hello
            .as_ref()
            .filter(|hello| hello.capabilities.contains("frontier_slot_batch"))
            .map(|_| self.frontier_max_batch_size.unwrap_or(8))
    }

    pub(super) fn fail_fatal(&mut self, err: WorkerFatalError) -> crate::error::RuntimeError {
        self.mark_unhealthy_poisoned();
        err.into()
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
}

#[cfg(target_os = "linux")]
fn spawn_child_with_linux_pdeathsig(cmd: Command) -> std::io::Result<Child> {
    use std::os::unix::process::CommandExt;
    use std::sync::{mpsc, OnceLock};

    struct SpawnReq {
        cmd: Command,
        reply: mpsc::SyncSender<std::io::Result<Child>>,
    }

    // Spawn stdio workers from one process-lifetime OS thread so Linux `PR_SET_PDEATHSIG`
    // fires on parent *process* death rather than transient `tokio::task::spawn_blocking`
    // thread retirement.
    static SPAWNER: OnceLock<mpsc::Sender<SpawnReq>> = OnceLock::new();
    let tx = SPAWNER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<SpawnReq>();
        let keepalive_tx = tx.clone();
        std::thread::Builder::new()
            .name("portia-stdio-spawner".into())
            .spawn(move || {
                let _keepalive = keepalive_tx;
                let expected_ppid = unsafe { nix::libc::getpid() };
                while let Ok(mut req) = rx.recv() {
                    unsafe {
                        req.cmd.pre_exec(move || {
                            if nix::libc::getppid() != expected_ppid {
                                nix::libc::_exit(1);
                            }
                            if nix::libc::prctl(
                                nix::libc::PR_SET_PDEATHSIG,
                                nix::libc::SIGKILL,
                            ) != 0
                            {
                                return Err(std::io::Error::last_os_error());
                            }
                            if nix::libc::getppid() != expected_ppid {
                                nix::libc::_exit(1);
                            }
                            Ok(())
                        });
                    }
                    let _ = req.reply.send(req.cmd.spawn());
                }
            })
            .expect("spawn portia-stdio-spawner thread");
        tx
    });

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    tx.send(SpawnReq {
        cmd,
        reply: reply_tx,
    })
    .map_err(|_| std::io::Error::other("portia-stdio-spawner thread unavailable"))?;
    reply_rx
        .recv()
        .map_err(|_| std::io::Error::other("portia-stdio-spawner thread dropped reply"))?
}
