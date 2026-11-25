//! Tool execution combinators over [`super::JjSandbox`] and [`super::GuestExecPort`].

use super::guest_exec::{
    ObservationBudgeter, MAX_OBSERVATION_BYTES, MAX_SINGLE_READ_LINE_BYTES,
};
use super::guest_protocol::{
    GuestBashRequest, GuestExecPort, GuestOp, GuestOpReply, GuestPythonReplRequest,
    DEFAULT_BASH_MAX_INLINE_LINES, DEFAULT_BASH_PREVIEW_EDGE_LINES,
};
use super::jj_dag::JjSandbox;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::is_trivial_verify_cmd;
use crate::types::{
    is_explicit_bash_verification_cmd, is_explicit_python_verification_source, BashRequest,
    CommitRequest, EditRequest, ExoToolCall, ExoToolOutcome, OwnedPathSet, PythonRequest,
    ReadRequest, RespondRequest, RewindRequest, RgRequest, TurnId, WorkspaceRelPath,
};
use portia_core::exo::ExoChannel;

const DEFAULT_BASH_TIMEOUT_MS: u64 = 300_000;

fn format_untracked_new_files_note(created_untracked: &[WorkspaceRelPath]) -> String {
    let visible: Vec<&str> = created_untracked
        .iter()
        .map(WorkspaceRelPath::as_str)
        .filter(|p| !p.split('/').any(|seg| seg.starts_with('.')))
        .collect();
    if visible.is_empty() {
        return String::new();
    }
    let shown: Vec<&str> = visible.iter().copied().take(8).collect();
    let more = visible.len().saturating_sub(shown.len());
    let list_str = if more == 0 {
        shown.join(", ")
    } else {
        format!("{} (+{more} more)", shown.join(", "))
    };
    format!(
        "\n[untracked new files: {list_str} — use edit or commit to track if part of fix]"
    )
}

/// Recoverable tool execution outcome (`Ok(ExoToolOutcome)` or `Err(ModelVisibleToolError)`
/// rendered into `<|message_tool|>`), distinct from fail-closed [`HarnessInternalError`].
pub type ExoToolExecResult = Result<ExoToolOutcome, ModelVisibleToolError>;

fn unexpected_guest_reply(op_name: &'static str, reply: &GuestOpReply) -> HarnessInternalError {
    HarnessInternalError::GuestWireFrame {
        detail: format!("unexpected GuestOpReply for `{op_name}`: {reply:?}"),
    }
}

async fn changed_paths_between_commits<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    from_commit: &str,
    to_commit: &str,
) -> Result<Vec<WorkspaceRelPath>, HarnessInternalError> {
    if from_commit == to_commit {
        return Ok(Vec::new());
    }
    let reply = sandbox
        .port()
        .exec_guest_op(GuestOp::RunCommand {
            program: "git".to_string(),
            args: vec![
                "-c".to_string(),
                "core.quotePath=false".to_string(),
                "diff".to_string(),
                "--name-only".to_string(),
                "-z".to_string(),
                from_commit.to_string(),
                to_commit.to_string(),
            ],
            cwd: ".".to_string(),
            env: super::jj_dag::default_vcs_env(),
            timeout_ms: 15_000,
            spill_limit_bytes: 0,
        })
        .await?;

    match reply {
        GuestOpReply::CommandDone(out) if !out.timed_out && out.exit_code == Some(0) => {
            let mut paths = Vec::new();
            for raw_entry in out.stdout.split('\0') {
                if !raw_entry.is_empty() {
                    let rel = WorkspaceRelPath::new(raw_entry)
                        .map_err(HarnessInternalError::RelPath)?;
                    paths.push(rel);
                }
            }
            Ok(paths)
        }
        GuestOpReply::CommandDone(out) => Err(HarnessInternalError::JjFailure {
            op: std::borrow::Cow::Borrowed("git_diff_name_only"),
            detail: format!(
                "git diff --name-only -z failed (exit={:?}, timed_out={}): {}",
                out.exit_code,
                out.timed_out,
                out.stderr.trim()
            ),
        }),
        GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::ReadDone { .. }
        | GuestOpReply::RgDone { .. }
        | GuestOpReply::EditDone { .. }
        | GuestOpReply::PythonDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown
        | GuestOpReply::ModelError(_)
        | GuestOpReply::OsError { .. } => Err(unexpected_guest_reply("git_diff_name_only", &reply)),
    }
}

/// Dispatch a single-workspace [`ExoToolCall`] against `sandbox` (`Fold` is evaluated purely over
/// [`crate::dom::ContextTree`]; `Fork`, `MsgSubagent`, `MsgParent`, and `Escalate` are routed by
/// `ActorScheduler`).
pub async fn execute_exo_tool_call<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    call: &ExoToolCall,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    match call {
        ExoToolCall::Read(req) => exec_read(sandbox, req).await,
        ExoToolCall::Rg(req) => exec_rg(sandbox, req).await,
        ExoToolCall::Edit(req) => exec_edit(sandbox, req).await,
        ExoToolCall::Bash(req) => exec_bash_at_turn(sandbox, turn_id, req).await,
        ExoToolCall::Python(req) => exec_python(sandbox, req).await,
        ExoToolCall::Commit(req) => {
            if is_trivial_verify_cmd(req.verify_cmd.as_slice()) {
                return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                    exit_code: None,
                    output_preview: "trivial verify_cmd (`true`, `echo`, `:`, `pass`) is forbidden; pass a real test, build, or syntax verification command".to_string(),
                }));
            }
            exec_commit(sandbox, turn_id, req).await
        }
        ExoToolCall::Rewind(req) => exec_rewind(sandbox, req).await,
        ExoToolCall::Respond(req) => exec_respond(sandbox, req).await,
        ExoToolCall::Fold(_) => Err(HarnessInternalError::InvalidStateTransition {
            detail: "ExoToolCall::Fold is pure ContextTree evaluation and must not be dispatched to JjSandbox".to_string(),
        }),
        ExoToolCall::Fork(_)
        | ExoToolCall::MsgSubagent(_)
        | ExoToolCall::MsgParent(_)
        | ExoToolCall::Escalate(_) => Err(HarnessInternalError::InvalidStateTransition {
            detail: format!(
                "ExoToolCall::{} is a scheduler-level operation and must be handled by ActorScheduler",
                call.channel()
            ),
        }),
    }
}

pub async fn exec_read<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &ReadRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let reply = sandbox
        .exec_active_guest_op(GuestOp::Read(req.clone()))
        .await?;

    let (excerpts, continuation) = match reply {
        GuestOpReply::ReadDone {
            excerpts,
            continuation,
        } => (excerpts, continuation),
        GuestOpReply::ModelError(err) => return Ok(Err(err)),
        GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } => {
            return Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::RgDone { .. }
        | GuestOpReply::EditDone { .. }
        | GuestOpReply::PythonDone(_)
        | GuestOpReply::CommandDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("read", &reply)),
    };

    let digest = sandbox.tracked_tree_digest().await?;
    let mut blocks = Vec::with_capacity(excerpts.len());
    for ex in &excerpts {
        blocks.push(format!(
            "=== {} (lines {}..{} of {}) ===\n{}",
            ex.path, ex.lo, ex.hi, ex.total_lines, ex.numbered_text
        ));
    }
    let cont_footer = continuation
        .map(|cont| {
            format!(
                "[continuation: path={} next_lo={} total_lines={}]",
                cont.path, cont.next_lo, cont.total_lines
            )
        })
        .unwrap_or_default();
    let rendered_wire_body = ObservationBudgeter::budget_with_preserved_footer(
        &blocks.join("\n"),
        &cont_footer,
        MAX_OBSERVATION_BYTES,
        MAX_SINGLE_READ_LINE_BYTES,
    );

    Ok(Ok(ExoToolOutcome::Ok {
        channel: ExoChannel::Read,
        rendered_wire_body,
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
        verification_passed: false,
        touched_paths: Vec::new(),
    }))
}

pub async fn exec_rg<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &RgRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let reply = sandbox
        .exec_active_guest_op(GuestOp::Rg(req.clone()))
        .await?;

    let (formatted_matches, match_count, next_offset) = match reply {
        GuestOpReply::RgDone {
            formatted_matches,
            match_count,
            next_offset,
        } => (formatted_matches, match_count, next_offset),
        GuestOpReply::ModelError(err) => return Ok(Err(err)),
        GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } => {
            return Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::ReadDone { .. }
        | GuestOpReply::EditDone { .. }
        | GuestOpReply::PythonDone(_)
        | GuestOpReply::CommandDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("rg", &reply)),
    };

    let digest = sandbox.tracked_tree_digest().await?;
    let base_rendered = if match_count == 0 {
        format!("0 matches for pattern {:?}", req.pat)
    } else {
        format!("{match_count} match(es):\n{formatted_matches}")
    };
    let next_footer = next_offset
        .map(|next| format!("[next_offset={next}]"))
        .unwrap_or_default();
    let rendered = ObservationBudgeter::budget_with_preserved_footer(
        &base_rendered,
        &next_footer,
        MAX_OBSERVATION_BYTES,
        MAX_SINGLE_READ_LINE_BYTES,
    );

    Ok(Ok(ExoToolOutcome::Ok {
        channel: ExoChannel::Rg,
        rendered_wire_body: rendered,
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
        verification_passed: false,
        touched_paths: Vec::new(),
    }))
}

pub async fn exec_edit<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &EditRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    if sandbox.lease().read_only {
        return Ok(Err(ModelVisibleToolError::IllegalToolCall {
            tool: ExoChannel::Edit.as_str().to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }
    for single in req.edits.as_slice() {
        if !sandbox.lease().owned_paths.permits_write(&single.path) {
            return Ok(Err(ModelVisibleToolError::OutsideWorkspaceLease {
                path: single.path.to_string(),
            }));
        }
    }

    let digest_before = sandbox.tracked_tree_digest().await?;
    let reply = sandbox
        .exec_active_guest_op(GuestOp::Edit(req.clone()))
        .await?;

    let (touched_paths, context_preview) = match reply {
        GuestOpReply::EditDone {
            touched_paths,
            context_preview,
        } => (touched_paths, context_preview),
        GuestOpReply::ModelError(err) => return Ok(Err(err)),
        GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } => {
            return Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::ReadDone { .. }
        | GuestOpReply::RgDone { .. }
        | GuestOpReply::PythonDone(_)
        | GuestOpReply::CommandDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("edit", &reply)),
    };

    sandbox
        .track_workspace_paths(touched_paths.as_slice())
        .await?;
    let digest_after = sandbox.tracked_tree_digest().await?;
    Ok(Ok(ExoToolOutcome::Ok {
        channel: ExoChannel::Edit,
        rendered_wire_body: context_preview,
        exit_code: None,
        tracked_tree_mutated: digest_before.diff_sha256 != digest_after.diff_sha256,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        verification_passed: false,
        touched_paths: touched_paths.into_vec(),
    }))
}

const MUTATING_CHECK_POSTURE_NOTE: &str = "\n[note: command modified tracked workspace files -> posture=dirty_unverified; run an explicit non-mutating test command (e.g. pytest, cargo test, go test) or commit verify_cmd before respond]";

pub async fn exec_bash<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &BashRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    exec_bash_at_turn(sandbox, TurnId(0), req).await
}

pub async fn exec_bash_at_turn<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    req: &BashRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    if sandbox.lease().read_only {
        return Ok(Err(ModelVisibleToolError::IllegalToolCall {
            tool: ExoChannel::Bash.as_str().to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }

    let digest_before = sandbox.tracked_tree_digest().await?;
    let untracked_before = sandbox.list_untracked_workspace_files().await?;
    let timeout_ms = req.timeout_ms.unwrap_or(DEFAULT_BASH_TIMEOUT_MS).max(1);

    let reply = sandbox
        .exec_active_guest_op(GuestOp::BashCommand(GuestBashRequest {
            cmd: req.cmd.clone(),
            cwd: ".".to_string(),
            env: sandbox.active_wired_env(),
            timeout_ms,
            turn_index: turn_id.0,
            max_inline_lines: DEFAULT_BASH_MAX_INLINE_LINES,
            preview_edge_lines: DEFAULT_BASH_PREVIEW_EDGE_LINES,
        }))
        .await?;

    let exec_out = match reply {
        GuestOpReply::CommandDone(out) => out,
        GuestOpReply::ModelError(err) => return Ok(Err(err)),
        GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } => {
            return Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::ReadDone { .. }
        | GuestOpReply::RgDone { .. }
        | GuestOpReply::EditDone { .. }
        | GuestOpReply::PythonDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("bash", &reply)),
    };

    if exec_out.timed_out {
        return Ok(Err(ModelVisibleToolError::CommandTimedOut { timeout_ms }));
    }

    let digest_after = sandbox.tracked_tree_digest().await?;
    let untracked_after = sandbox.list_untracked_workspace_files().await?;
    let created_untracked: Vec<WorkspaceRelPath> = untracked_after
        .into_iter()
        .filter(|p| !untracked_before.contains(p))
        .collect();
    let tracked_tree_mutated = digest_before.diff_sha256 != digest_after.diff_sha256;

    let mut touched_paths = Vec::new();
    if tracked_tree_mutated {
        touched_paths = changed_paths_between_commits(
            sandbox,
            &digest_before.jj_commit_id,
            &digest_after.jj_commit_id,
        )
        .await?;
    }

    if !matches!(sandbox.lease().owned_paths, OwnedPathSet::Unrestricted) {
        if let Some(violation) = touched_paths
            .iter()
            .chain(created_untracked.iter())
            .find(|p| !sandbox.lease().owned_paths.permits_write(p))
            .cloned()
        {
            if tracked_tree_mutated {
                sandbox
                    .restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                    .await?;
            }
            if !created_untracked.is_empty() {
                sandbox.remove_workspace_files(&created_untracked).await?;
            }
            return Ok(Err(ModelVisibleToolError::OutsideWorkspaceLease {
                path: violation.to_string(),
            }));
        }
    }

    let exit_ok = exec_out.exit_code == Some(0);
    let is_verif = is_explicit_bash_verification_cmd(&req.cmd);
    let mut rendered = format!(
        "exit_code={:?} duration_ms={}",
        exec_out.exit_code, exec_out.duration_ms
    );
    if !exec_out.stdout.is_empty() {
        rendered.push_str("\n[stdout]\n");
        rendered.push_str(&exec_out.stdout);
    }
    if !exec_out.stderr.is_empty() {
        rendered.push_str("\n[stderr]\n");
        rendered.push_str(&exec_out.stderr);
    }
    let mut footer = format_untracked_new_files_note(&created_untracked);
    if exit_ok && tracked_tree_mutated && digest_after.non_empty_vs_base {
        footer.push_str(MUTATING_CHECK_POSTURE_NOTE);
    }
    let rendered = ObservationBudgeter::budget_with_preserved_footer(
        &rendered,
        &footer,
        MAX_OBSERVATION_BYTES,
        MAX_SINGLE_READ_LINE_BYTES,
    );

    Ok(Ok(ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: rendered,
        exit_code: exec_out.exit_code,
        tracked_tree_mutated,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        verification_passed: exit_ok && !tracked_tree_mutated && is_verif,
        touched_paths,
    }))
}

pub async fn exec_python<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &PythonRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    exec_python_with_reset(sandbox, req, false).await
}

pub async fn exec_python_with_reset<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &PythonRequest,
    reset_session: bool,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    if sandbox.lease().read_only {
        return Ok(Err(ModelVisibleToolError::IllegalToolCall {
            tool: ExoChannel::Python.as_str().to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }

    let digest_before = sandbox.tracked_tree_digest().await?;
    let untracked_before = sandbox.list_untracked_workspace_files().await?;
    let timeout_ms = req.timeout_ms.unwrap_or(DEFAULT_BASH_TIMEOUT_MS).max(1);
    let reply = sandbox
        .exec_active_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest {
            actor_id: sandbox.active_actor().clone(),
            cwd: ".".to_string(),
            source: req.source.clone(),
            timeout_ms: Some(timeout_ms),
            reset_session,
        }))
        .await?;

    let py_out = match reply {
        GuestOpReply::PythonDone(out) => out,
        GuestOpReply::ModelError(err) => return Ok(Err(err)),
        GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } => {
            return Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::ReadDone { .. }
        | GuestOpReply::RgDone { .. }
        | GuestOpReply::EditDone { .. }
        | GuestOpReply::CommandDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("python", &reply)),
    };

    if py_out.timed_out {
        return Ok(Err(ModelVisibleToolError::CommandTimedOut { timeout_ms }));
    }

    let digest_after = sandbox.tracked_tree_digest().await?;
    let untracked_after = sandbox.list_untracked_workspace_files().await?;
    let created_untracked: Vec<WorkspaceRelPath> = untracked_after
        .into_iter()
        .filter(|p| !untracked_before.contains(p))
        .collect();
    let tracked_tree_mutated = digest_before.diff_sha256 != digest_after.diff_sha256;

    let mut touched_paths = Vec::new();
    if tracked_tree_mutated {
        touched_paths = changed_paths_between_commits(
            sandbox,
            &digest_before.jj_commit_id,
            &digest_after.jj_commit_id,
        )
        .await?;
    }

    if !matches!(sandbox.lease().owned_paths, OwnedPathSet::Unrestricted) {
        if let Some(violation) = touched_paths
            .iter()
            .chain(created_untracked.iter())
            .find(|p| !sandbox.lease().owned_paths.permits_write(p))
            .cloned()
        {
            if tracked_tree_mutated {
                sandbox
                    .restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                    .await?;
            }
            if !created_untracked.is_empty() {
                sandbox.remove_workspace_files(&created_untracked).await?;
            }
            return Ok(Err(ModelVisibleToolError::OutsideWorkspaceLease {
                path: violation.to_string(),
            }));
        }
    }

    let exit_ok = py_out.exit_code == Some(0);
    let is_verif = is_explicit_python_verification_source(&req.source);
    let mut rendered = format!(
        "exit_code={:?} duration_ms={}",
        py_out.exit_code, py_out.duration_ms
    );
    if !py_out.stdout.is_empty() {
        rendered.push_str("\n[stdout]\n");
        rendered.push_str(&py_out.stdout);
    }
    if !py_out.stderr.is_empty() {
        rendered.push_str("\n[stderr]\n");
        rendered.push_str(&py_out.stderr);
    }
    let mut footer = format_untracked_new_files_note(&created_untracked);
    if exit_ok && tracked_tree_mutated && digest_after.non_empty_vs_base {
        footer.push_str(MUTATING_CHECK_POSTURE_NOTE);
    }
    let rendered = ObservationBudgeter::budget_with_preserved_footer(
        &rendered,
        &footer,
        MAX_OBSERVATION_BYTES,
        MAX_SINGLE_READ_LINE_BYTES,
    );

    Ok(Ok(ExoToolOutcome::Ok {
        channel: ExoChannel::Python,
        rendered_wire_body: rendered,
        exit_code: py_out.exit_code,
        tracked_tree_mutated,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        verification_passed: exit_ok && !tracked_tree_mutated && is_verif,
        touched_paths,
    }))
}

pub async fn exec_commit<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    req: &CommitRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    if sandbox.lease().read_only {
        return Ok(Err(ModelVisibleToolError::IllegalToolCall {
            tool: ExoChannel::Commit.as_str().to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }

    match sandbox
        .seal_checkpoint(turn_id, &req.message, &req.verify_cmd)
        .await?
    {
        Err(model_err) => Ok(Err(model_err)),
        Ok(sealed) => {
            let rendered = ObservationBudgeter::budget_inline_text(
                &format!(
                    "sealed checkpoint {} (change_id={}, op_id={}): {}",
                    sealed.id.turn_id, sealed.id.jj_change_id, sealed.id.jj_op_id, sealed.message
                ),
                MAX_OBSERVATION_BYTES,
                MAX_SINGLE_READ_LINE_BYTES,
            );
            Ok(Ok(ExoToolOutcome::Ok {
                channel: ExoChannel::Commit,
                rendered_wire_body: rendered,
                exit_code: None,
                tracked_tree_mutated: false,
                tracked_diff_nonempty_vs_base: sealed.tree_digest.non_empty_vs_base,
                verification_passed: true,
                touched_paths: Vec::new(),
            }))
        }
    }
}

pub async fn exec_rewind<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &RewindRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    if sandbox.lease().read_only {
        return Ok(Err(ModelVisibleToolError::IllegalToolCall {
            tool: ExoChannel::Rewind.as_str().to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }

    let digest_before = sandbox.tracked_tree_digest().await?;
    match sandbox.rewind_workspace(req.to_turn).await? {
        Err(model_err) => Ok(Err(model_err)),
        Ok(restored) => {
            let actor_id = sandbox.active_actor().clone();
            let _ = sandbox
                .exec_active_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                    actor_id, ".",
                )))
                .await?;
            let rendered = ObservationBudgeter::budget_inline_text(
                &format!(
                    "rewound workspace to {} (change_id={}, op_id={}); lesson: {}",
                    restored.id.turn_id,
                    restored.id.jj_change_id,
                    restored.id.jj_op_id,
                    req.lesson
                ),
                MAX_OBSERVATION_BYTES,
                MAX_SINGLE_READ_LINE_BYTES,
            );
            Ok(Ok(ExoToolOutcome::Ok {
                channel: ExoChannel::Rewind,
                rendered_wire_body: rendered,
                exit_code: None,
                tracked_tree_mutated: digest_before.diff_sha256 != restored.tree_digest.diff_sha256,
                tracked_diff_nonempty_vs_base: restored.tree_digest.non_empty_vs_base,
                verification_passed: restored.tree_digest.non_empty_vs_base,
                touched_paths: Vec::new(),
            }))
        }
    }
}

pub async fn exec_respond<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &RespondRequest,
) -> Result<ExoToolExecResult, HarnessInternalError> {
    let digest = sandbox.tracked_tree_digest().await?;
    Ok(Ok(ExoToolOutcome::Ok {
        channel: ExoChannel::Respond,
        rendered_wire_body: req.summary.clone(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
        verification_passed: false,
        touched_paths: req.changed_paths.clone(),
    }))
}
