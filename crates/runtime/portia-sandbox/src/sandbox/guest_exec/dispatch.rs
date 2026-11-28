use super::*;

fn execute_guest_op_internal(
    workspace_root: &Path,
    bins_dir: Option<&Path>,
    seq: Option<u64>,
    registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
    python_sessions: &PythonReplSessionManager,
    fs_write_lock: Option<&Mutex<()>>,
    op: GuestOp,
) -> GuestOpReply {
    execute_guest_op_scoped(
        workspace_root,
        workspace_root,
        bins_dir,
        seq,
        registry,
        python_sessions,
        fs_write_lock,
        op,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_guest_op_scoped(
    primary_repo_root: &Path,
    workspace_root: &Path,
    bins_dir: Option<&Path>,
    seq: Option<u64>,
    registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
    python_sessions: &PythonReplSessionManager,
    fs_write_lock: Option<&Mutex<()>>,
    op: GuestOp,
) -> GuestOpReply {
    match op {
        GuestOp::Handshake { expected_version } => {
            if expected_version != GUEST_PROTOCOL_VERSION {
                GuestOpReply::OsError {
                    op: Cow::Borrowed("handshake"),
                    errno: None,
                    path: None,
                    message: format!(
                        "guest protocol version mismatch: host expected {expected_version}, guest is {GUEST_PROTOCOL_VERSION}"
                    ),
                }
            } else {
                GuestOpReply::Handshaken {
                    protocol_version: GUEST_PROTOCOL_VERSION,
                    pid: std::process::id(),
                }
            }
        }
        GuestOp::EchoFrame { payload } => GuestOpReply::EchoFrame { payload },
        GuestOp::Scoped { cwd, op: inner_op } => {
            let primary_canon = match canonical_workspace_root(primary_repo_root) {
                Ok(p) => p,
                Err(reply) => return reply,
            };
            let ws_canon = match canonical_workspace_root(workspace_root) {
                Ok(p) => p,
                Err(reply) => return reply,
            };
            let trimmed = cwd.trim();
            let scoped_root = if trimmed.is_empty() || trimmed == "." {
                ws_canon
            } else if Path::new(trimmed).is_absolute() {
                if trimmed.contains('\0')
                    || Path::new(trimmed)
                        .components()
                        .any(|c| matches!(c, std::path::Component::ParentDir))
                {
                    return GuestOpReply::ModelError(GuestToolError::InvalidPath(
                        RelPathError::TraversalOrNul {
                            raw: trimmed.to_string(),
                        },
                    ));
                }
                let cand_canon = match Path::new(trimmed).canonicalize() {
                    Ok(c) => c,
                    Err(err) => {
                        return user_fs_io_error_reply(
                            "scoped_cwd",
                            Some(trimmed.to_string()),
                            &err,
                        );
                    }
                };
                if !cand_canon.is_dir() {
                    return GuestOpReply::ModelError(GuestToolError::PathNotFound {
                        path: trimmed.to_string(),
                    });
                }
                let ctl_ws = exo_control_root_for_repo(&primary_canon).join("ws");
                let in_ctl_ws = ctl_ws
                    .canonicalize()
                    .is_ok_and(|ctl_c| cand_canon.starts_with(&ctl_c));
                if !cand_canon.starts_with(&ws_canon)
                    && !cand_canon.starts_with(&primary_canon)
                    && !in_ctl_ws
                {
                    return GuestOpReply::ModelError(GuestToolError::OutsideWorkspaceLease {
                        path: trimmed.to_string(),
                    });
                }
                cand_canon
            } else {
                let rel = match WorkspaceRelPath::new(trimmed) {
                    Ok(r) => r,
                    Err(e) => {
                        return GuestOpReply::ModelError(GuestToolError::InvalidPath(e));
                    }
                };
                match resolve_existing_in_workspace_with_repo(&ws_canon, Some(&primary_canon), &rel)
                {
                    Ok(p) if p.is_dir() => p,
                    Ok(_) => {
                        return GuestOpReply::ModelError(GuestToolError::PathNotFound {
                            path: trimmed.to_string(),
                        });
                    }
                    Err(model_err) => return GuestOpReply::ModelError(model_err),
                }
            };
            execute_guest_op_scoped(
                &primary_canon,
                &scoped_root,
                bins_dir,
                seq,
                registry,
                python_sessions,
                fs_write_lock,
                *inner_op,
            )
        }
        GuestOp::Read(req) => match (
            canonical_workspace_root(primary_repo_root),
            canonical_workspace_root(workspace_root),
        ) {
            (Ok(primary_canon), Ok(ws_canon)) => exec_read_op(&ws_canon, Some(&primary_canon), req),
            (Err(reply), _) | (_, Err(reply)) => reply,
        },
        GuestOp::Rg(req) => match (
            canonical_workspace_root(primary_repo_root),
            canonical_workspace_root(workspace_root),
        ) {
            (Ok(primary_canon), Ok(ws_canon)) => {
                exec_rg_op(&ws_canon, Some(&primary_canon), seq, registry, req)
            }
            (Err(reply), _) | (_, Err(reply)) => reply,
        },
        GuestOp::Edit(req) => match canonical_workspace_root(workspace_root) {
            Ok(ws_canon) => {
                let _guard = fs_write_lock.map(lock_unpoisoned);
                exec_edit_op(&ws_canon, req)
            }
            Err(reply) => reply,
        },
        GuestOp::PythonRepl(req) => match (
            canonical_workspace_root(primary_repo_root),
            canonical_workspace_root(workspace_root),
        ) {
            (Ok(primary_canon), Ok(ws_canon)) => python_sessions.exec_python_repl(
                &ws_canon,
                Some(&primary_canon),
                bins_dir,
                seq,
                registry,
                req,
            ),
            (Err(reply), _) | (_, Err(reply)) => reply,
        },
        GuestOp::BashCommand(req) => match (
            canonical_workspace_root(primary_repo_root),
            canonical_workspace_root(workspace_root),
        ) {
            (Ok(primary_canon), Ok(ws_canon)) => exec_bash_command_op(
                &ws_canon,
                Some(&primary_canon),
                bins_dir,
                seq,
                registry,
                req,
            ),
            (Err(reply), _) | (_, Err(reply)) => reply,
        },
        GuestOp::RunCommand {
            program,
            args,
            cwd,
            env,
            timeout_ms,
            spill_limit_bytes,
        } => match (
            canonical_workspace_root(primary_repo_root),
            canonical_workspace_root(workspace_root),
        ) {
            (Ok(primary_canon), Ok(ws_canon)) => exec_run_command_op(
                &ws_canon,
                Some(&primary_canon),
                bins_dir,
                seq,
                registry,
                program,
                args,
                cwd,
                env,
                timeout_ms,
                super::run_cmd::CommandOutput::Run(spill_limit_bytes),
            ),
            (Err(reply), _) | (_, Err(reply)) => reply,
        },
        GuestOp::Vcs(vcs_op) => match canonical_workspace_root(primary_repo_root) {
            Ok(primary_canon) => {
                let _guard = fs_write_lock.map(lock_unpoisoned);
                GuestOpReply::Vcs(exec_vcs_op(&primary_canon, vcs_op))
            }
            Err(reply) => reply,
        },
        GuestOp::Cancel { target_seq } => {
            if let Some(reg) = registry {
                lock_unpoisoned(reg).cancel_seq(target_seq);
            }
            GuestOpReply::Cancelled { target_seq }
        }
        GuestOp::Shutdown => {
            if let Some(reg) = registry {
                lock_unpoisoned(reg).kill_all();
            }
            python_sessions.kill_all();
            GuestOpReply::ShuttingDown
        }
    }
}

/// Execute a single one-shot [`GuestOp`] rooted at `workspace_root`.
#[must_use]
pub fn execute_guest_op(workspace_root: &Path, op: GuestOp) -> GuestOpReply {
    let ephemeral_python = PythonReplSessionManager::default();
    let bins_dir = resolve_guest_bins_dir();
    execute_guest_op_internal(
        workspace_root,
        bins_dir.as_deref(),
        None,
        None,
        &ephemeral_python,
        None,
        op,
    )
}

fn parse_guest_cli_workspace_root() -> Result<PathBuf, std::io::Error> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--workspace-root" {
            if let Some(val) = args.next() {
                return Ok(PathBuf::from(val));
            }
        } else if let Some(val) = arg.strip_prefix("--workspace-root=") {
            return Ok(PathBuf::from(val));
        }
    }
    if let Ok(env_root) = std::env::var("EXO_WORKSPACE_ROOT") {
        let trimmed = env_root.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    std::env::current_dir()
}

/// Blocking stdio loop invoked by `src/bin/portia_exo_guest.rs` inside task containers (`ADR-09`).
#[must_use]
pub fn run_guest_stdio_main() -> ExitCode {
    let workspace_root = match parse_guest_cli_workspace_root() {
        Ok(p) => p,
        Err(err) => {
            let _ = writeln!(
                std::io::stderr(),
                "[portia-exo-guest] failed resolving workspace root: {err}"
            );
            return ExitCode::from(2);
        }
    };

    let guest_bins_dir = resolve_guest_bins_dir();
    let stdin = std::io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let writer = Arc::new(Mutex::new(BufWriter::new(std::io::stdout())));
    let registry = Arc::new(Mutex::new(ActiveRunRegistry::default()));
    let python_sessions = Arc::new(PythonReplSessionManager::default());
    let fs_write_lock = Arc::new(Mutex::new(()));
    let mut worker_handles: Vec<std::thread::JoinHandle<()>> = Vec::new();

    let send_reply = |w: &Arc<Mutex<BufWriter<std::io::Stdout>>>,
                      seq: u64,
                      reply: GuestOpReply|
     -> Result<(), SandboxError> {
        let frame = match encode_guest_frame(&GuestReplyEnvelope { seq, reply }) {
            Ok(bytes) => bytes,
            Err(err) => {
                let fallback = GuestReplyEnvelope {
                    seq,
                    reply: GuestOpReply::OsError {
                        op: Cow::Borrowed("guest_frame_overflow"),
                        errno: None,
                        path: None,
                        message: err.to_string(),
                    },
                };
                encode_guest_frame(&fallback)?
            }
        };
        let mut guard = lock_unpoisoned(w);
        guard.write_all(&frame)?;
        guard.flush()?;
        Ok(())
    };

    let mut exit_code = ExitCode::SUCCESS;
    loop {
        let frame_res: Result<Option<GuestEnvelope>, SandboxError> =
            read_guest_frame_sync(&mut reader);
        let envelope = match frame_res {
            Ok(Some(env)) => env,
            Ok(None) => {
                lock_unpoisoned(&registry).kill_all();
                python_sessions.kill_all();
                break;
            }
            Err(err) => {
                let _ = writeln!(std::io::stderr(), "[portia-exo-guest] frame error: {err}");
                lock_unpoisoned(&registry).kill_all();
                python_sessions.kill_all();
                exit_code = ExitCode::from(1);
                break;
            }
        };

        worker_handles.retain(|h| !h.is_finished());

        match envelope.op {
            GuestOp::Handshake { expected_version } => {
                let reply = execute_guest_op_internal(
                    &workspace_root,
                    guest_bins_dir.as_deref(),
                    Some(envelope.seq),
                    Some(&registry),
                    &python_sessions,
                    Some(&fs_write_lock),
                    GuestOp::Handshake { expected_version },
                );
                if send_reply(&writer, envelope.seq, reply).is_err() {
                    exit_code = ExitCode::from(1);
                    break;
                }
            }
            GuestOp::Cancel { target_seq } => {
                lock_unpoisoned(&registry).cancel_seq(target_seq);
                if send_reply(
                    &writer,
                    envelope.seq,
                    GuestOpReply::Cancelled { target_seq },
                )
                .is_err()
                {
                    exit_code = ExitCode::from(1);
                    break;
                }
            }
            GuestOp::Shutdown => {
                lock_unpoisoned(&registry).kill_all();
                python_sessions.kill_all();
                let _ = send_reply(&writer, envelope.seq, GuestOpReply::ShuttingDown);
                break;
            }
            other_op @ (GuestOp::EchoFrame { .. }
            | GuestOp::Scoped { .. }
            | GuestOp::Read(_)
            | GuestOp::Rg(_)
            | GuestOp::Edit(_)
            | GuestOp::PythonRepl(_)
            | GuestOp::BashCommand(_)
            | GuestOp::RunCommand { .. }
            | GuestOp::Vcs(_)) => {
                let ws = workspace_root.clone();
                let bins_clone = guest_bins_dir.clone();
                let reg = Arc::clone(&registry);
                let py_mgr = Arc::clone(&python_sessions);
                let fs_lock = Arc::clone(&fs_write_lock);
                let out_writer = Arc::clone(&writer);
                let seq = envelope.seq;
                worker_handles.push(std::thread::spawn(move || {
                    let reply = execute_guest_op_internal(
                        &ws,
                        bins_clone.as_deref(),
                        Some(seq),
                        Some(&reg),
                        &py_mgr,
                        Some(&fs_lock),
                        other_op,
                    );
                    let frame = match encode_guest_frame(&GuestReplyEnvelope { seq, reply }) {
                        Ok(bytes) => bytes,
                        Err(err) => {
                            let fallback = GuestReplyEnvelope {
                                seq,
                                reply: GuestOpReply::OsError {
                                    op: Cow::Borrowed("guest_frame_overflow"),
                                    errno: None,
                                    path: None,
                                    message: err.to_string(),
                                },
                            };
                            match encode_guest_frame(&fallback) {
                                Ok(bytes) => bytes,
                                Err(_) => return,
                            }
                        }
                    };
                    let mut guard = lock_unpoisoned(&out_writer);
                    let _ = guard.write_all(&frame).and_then(|()| guard.flush());
                }));
            }
        }
    }

    for handle in worker_handles {
        let _ = handle.join();
    }
    python_sessions.kill_all();
    exit_code
}

/// Zero-Docker in-process [`GuestExecPort`] calling [`execute_guest_op_internal`] with persistent
/// per-actor Python REPL sessions against a witness-verified [`DisposableSandboxDir`] (`ADR-09`, `S-1`).
#[derive(Debug, Clone)]
pub struct InProcessGuestPort {
    sandbox: DisposableSandboxDir,
    static_bins_dir: Option<PathBuf>,
    active_runs: Arc<Mutex<ActiveRunRegistry>>,
    python_sessions: Arc<PythonReplSessionManager>,
    fs_write_lock: Arc<Mutex<()>>,
}

impl InProcessGuestPort {
    #[must_use]
    pub fn new(sandbox: DisposableSandboxDir) -> Self {
        Self {
            sandbox,
            static_bins_dir: None,
            active_runs: Arc::new(Mutex::new(ActiveRunRegistry::default())),
            python_sessions: Arc::new(PythonReplSessionManager::default()),
            fs_write_lock: Arc::new(Mutex::new(())),
        }
    }

    #[must_use]
    pub const fn sandbox_dir(&self) -> &DisposableSandboxDir {
        &self.sandbox
    }

    #[must_use]
    pub fn with_bins_dir(mut self, bins_dir: impl Into<PathBuf>) -> Self {
        self.static_bins_dir = Some(bins_dir.into());
        self
    }

    #[must_use]
    pub fn bins_dir(&self) -> Option<&Path> {
        self.static_bins_dir.as_deref()
    }

    pub fn exec_sync(&self, op: GuestOp) -> Result<GuestOpReply, SandboxError> {
        let reply = execute_guest_op_internal(
            self.sandbox.as_path(),
            self.static_bins_dir.as_deref(),
            None,
            Some(&self.active_runs),
            &self.python_sessions,
            Some(&self.fs_write_lock),
            op,
        );
        if let GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } = reply
        {
            return Err(SandboxError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        Ok(reply)
    }
}

impl GuestExecPort for InProcessGuestPort {
    fn workspace_root(&self) -> &Path {
        self.sandbox.as_path()
    }

    async fn exec_guest_op(&self, op: GuestOp) -> Result<GuestOpReply, SandboxError> {
        self.exec_sync(op)
    }
}
