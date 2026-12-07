//! Tool execution combinators over [`super::JjSandbox`] and [`super::GuestExecPort`].

use super::guest_exec::{ObservationBudgeter, MAX_OBSERVATION_BYTES, MAX_SINGLE_READ_LINE_BYTES};
use super::guest_protocol::{
    ExecOutput, GuestBashRequest, GuestExecPort, GuestOp, GuestOpReply, GuestPythonReplRequest,
    DEFAULT_BASH_MAX_INLINE_LINES, DEFAULT_BASH_PREVIEW_EDGE_LINES,
};
use super::jj_dag::JjSandbox;
use crate::error::{GuestToolError, SandboxError};
use crate::types::{
    BashRequest, CommitRequest, EditRequest, OwnedPathSet, PythonRequest, ReadRequest,
    RewindRequest, RgRequest, TurnId, WorkspaceRelPath, WorkspaceReportRequest,
};

const DEFAULT_BASH_TIMEOUT_MS: u64 = 300_000;

/// Renders the leading wire header for a completed guest command.
///
/// The model reads this header inside a tool observation, so a finished command
/// reports its integer exit code (`exit_code=0`) and a command killed without a
/// status reports `exit_code=terminated`. Rust `Option` syntax stays off the wire.
fn format_exit_status_header(exit_code: Option<i32>, duration_ms: u64) -> String {
    match exit_code {
        Some(code) => format!("exit_code={code} duration_ms={duration_ms}"),
        None => format!("exit_code=terminated duration_ms={duration_ms}"),
    }
}

fn format_untracked_new_files_note(created_untracked: &[WorkspaceRelPath], budget: usize) -> String {
    let visible: Vec<&str> = created_untracked
        .iter()
        .map(WorkspaceRelPath::as_str)
        .filter(|p| !p.split('/').any(|seg| seg.starts_with('.')))
        .collect();
    if visible.is_empty() {
        return String::new();
    }
    for count in (1..=visible.len().min(8)).rev() {
        let mut list = visible[..count].join(", ");
        let more = visible.len() - count;
        if more > 0 {
            list.push_str(&format!(" (+{more} more)"));
        }
        let note = format!("\n[untracked new files: {list} — use edit or commit to track if part of fix]");
        if note.len() <= budget {
            return note;
        }
    }
    format!("\n[untracked new files: {}]", visible.len())
}

#[derive(Debug)]
pub struct WorkspaceObservation {
    pub rendered_wire_body: String,
    pub exit_code: Option<i32>,
    pub tracked_tree_mutated: bool,
    pub tracked_diff_nonempty_vs_base: bool,
    pub verification_passed: bool,
    pub touched_paths: Vec<WorkspaceRelPath>,
}

pub type WorkspaceResult = Result<WorkspaceObservation, GuestToolError>;

fn unexpected_guest_reply(op_name: &'static str, reply: &GuestOpReply) -> SandboxError {
    SandboxError::GuestWireFrame {
        detail: format!("unexpected GuestOpReply for `{op_name}`: {reply:?}"),
    }
}

pub async fn exec_read<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &ReadRequest,
) -> Result<WorkspaceResult, SandboxError> {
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
            return Err(SandboxError::GuestOs {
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
        | GuestOpReply::Vcs(_)
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("read", &reply)),
    };

    let digest = sandbox.tracked_tree_digest().await?;
    let rendered_wire_body =
        match super::guest_exec::render_read_page(req, &excerpts, continuation.as_ref()) {
            Ok(page) => page,
            Err(error) => return Ok(Err(error)),
        };

    Ok(Ok(WorkspaceObservation {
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
) -> Result<WorkspaceResult, SandboxError> {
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
            return Err(SandboxError::GuestOs {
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
        | GuestOpReply::Vcs(_)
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

    Ok(Ok(WorkspaceObservation {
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
) -> Result<WorkspaceResult, SandboxError> {
    if sandbox.lease().read_only {
        return Ok(Err(GuestToolError::IllegalToolCall {
            tool: "edit".to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }
    for single in req.edits.as_slice() {
        if !sandbox.lease().owned_paths.permits_write(&single.path) {
            return Ok(Err(GuestToolError::OutsideWorkspaceLease {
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
            return Err(SandboxError::GuestOs {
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
        | GuestOpReply::Vcs(_)
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("edit", &reply)),
    };

    sandbox
        .track_workspace_paths(touched_paths.as_slice())
        .await?;
    let digest_after = sandbox.tracked_tree_digest().await?;
    Ok(Ok(WorkspaceObservation {
        rendered_wire_body: context_preview,
        exit_code: None,
        tracked_tree_mutated: digest_before.diff_sha256 != digest_after.diff_sha256,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        verification_passed: false,
        touched_paths: touched_paths.into_vec(),
    }))
}

const MUTATING_CHECK_POSTURE_NOTE: &str = "\n[note: command modified tracked workspace files -> posture=dirty_unverified; use commit with a non-mutating verification command before respond]";

async fn rollback_timed_out_workspace_and_python<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    digest_before: &super::jj_dag::TrackedTreeDigest,
    untracked_before: &[WorkspaceRelPath],
) -> Result<(), SandboxError> {
    let actor_id = sandbox.active_actor().clone();
    let _ = sandbox
        .exec_active_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
            actor_id, ".",
        )))
        .await;
    let post_timeout = sandbox.tracked_tree_digest().await?;
    if post_timeout.diff_sha256 != digest_before.diff_sha256
        || post_timeout.jj_commit_id != digest_before.jj_commit_id
    {
        sandbox
            .restore_active_workspace_to_commit(&digest_before.jj_commit_id)
            .await?;
    }
    let untracked_after = sandbox.list_untracked_workspace_files().await?;
    let created_untracked: Vec<WorkspaceRelPath> = untracked_after
        .into_iter()
        .filter(|p| !untracked_before.contains(p))
        .collect();
    if !created_untracked.is_empty() {
        sandbox.remove_workspace_files(&created_untracked).await?;
    }
    Ok(())
}

pub async fn exec_bash<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &BashRequest,
) -> Result<WorkspaceResult, SandboxError> {
    exec_bash_at_turn(sandbox, TurnId(0), req).await
}

pub async fn exec_bash_at_turn<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    req: &BashRequest,
) -> Result<WorkspaceResult, SandboxError> {
    if sandbox.lease().read_only {
        return Ok(Err(GuestToolError::IllegalToolCall {
            tool: "bash".to_string(),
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
            return Err(SandboxError::GuestOs {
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
        | GuestOpReply::Vcs(_)
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("bash", &reply)),
    };

    if exec_out.timed_out {
        rollback_timed_out_workspace_and_python(sandbox, &digest_before, &untracked_before).await?;
        return Ok(Err(GuestToolError::CommandTimedOut { timeout_ms }));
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
        touched_paths = sandbox
            .changed_paths_between_commits(&digest_before.jj_commit_id, &digest_after.jj_commit_id)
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
            return Ok(Err(GuestToolError::OutsideWorkspaceLease {
                path: violation.to_string(),
            }));
        }
    }

    let exit_ok = exec_out.exit_code == Some(0);
    let mut rendered = format_exit_status_header(exec_out.exit_code, exec_out.duration_ms);
    if !exec_out.stdout.is_empty() {
        rendered.push_str("\n[stdout]\n");
        rendered.push_str(&exec_out.stdout);
    }
    if !exec_out.stderr.is_empty() {
        rendered.push_str("\n[stderr]\n");
        rendered.push_str(&exec_out.stderr);
    }
    let posture = if exit_ok && tracked_tree_mutated && digest_after.non_empty_vs_base {
        MUTATING_CHECK_POSTURE_NOTE
    } else {
        ""
    };
    let rendered = if exec_out.distilled {
        let remaining = ExecOutput::DISTILLED_BYTES.saturating_sub(rendered.len() + posture.len());
        rendered.push_str(&format_untracked_new_files_note(&created_untracked, remaining));
        rendered.push_str(posture);
        rendered
    } else {
        let mut footer = format_untracked_new_files_note(&created_untracked, usize::MAX);
        footer.push_str(posture);
        ObservationBudgeter::budget_with_preserved_footer(
            &rendered, &footer, MAX_OBSERVATION_BYTES, MAX_SINGLE_READ_LINE_BYTES,
        )
    };

    Ok(Ok(WorkspaceObservation {
        rendered_wire_body: rendered,
        exit_code: exec_out.exit_code,
        tracked_tree_mutated,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        verification_passed: false,
        touched_paths,
    }))
}

/// Raw merged-stream `bash` execution receipt matching `mini-swe-agent v2.4.6` (`local._run`
/// with `stderr=subprocess.STDOUT`) for `ExoWireProfile::TmlNativeBash`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMergedBashObservation {
    pub merged_output: String,
    pub returncode: i32,
    pub exception_info: Option<String>,
    pub tracked_tree_mutated: bool,
    pub tracked_diff_nonempty_vs_base: bool,
    pub touched_paths: Vec<WorkspaceRelPath>,
}

/// Execute a `bash` command with `stderr` merged into `stdout`, `mini.yaml` environment variables,
/// zero `[exit_code=...]` / `[stdout]` HUD headers, and zero `.exo_spill` truncation so the caller
/// renders `mini.yaml`'s `10,000`-char JSON `observation_template` and checks
/// `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` against the raw stream.
pub async fn exec_raw_merged_bash_at_turn<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    cmd: &str,
    extra_env: &[(&str, &str)],
    timeout_ms: u64,
) -> Result<Result<RawMergedBashObservation, GuestToolError>, SandboxError> {
    if sandbox.lease().read_only {
        return Ok(Err(GuestToolError::IllegalToolCall {
            tool: "bash".to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }

    let digest_before = sandbox.tracked_tree_digest().await?;
    let untracked_before = sandbox.list_untracked_workspace_files().await?;
    let effective_timeout_ms = timeout_ms.max(1);
    let mut env = sandbox.active_wired_env();
    for &(k, v) in extra_env {
        env.insert(k.to_string(), v.to_string());
    }
    env.insert("PORTIA_RAW_MERGED_BASH".to_string(), "1".to_string());

    let reply = sandbox
        .exec_active_guest_op(GuestOp::RunCommand {
            program: "sh".to_string(),
            args: vec!["-c".to_string(), cmd.to_string()],
            cwd: ".".to_string(),
            env,
            timeout_ms: effective_timeout_ms,
            spill_limit_bytes: 0,
        })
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
            return Err(SandboxError::GuestOs {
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
        | GuestOpReply::Vcs(_)
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("raw_merged_bash", &reply)),
    };

    let digest_after = sandbox.tracked_tree_digest().await?;
    let untracked_after = sandbox.list_untracked_workspace_files().await?;
    let created_untracked: Vec<WorkspaceRelPath> = untracked_after
        .into_iter()
        .filter(|p| !untracked_before.contains(p))
        .collect();
    let tracked_tree_mutated = digest_before.diff_sha256 != digest_after.diff_sha256;

    let mut touched_paths = Vec::new();
    if tracked_tree_mutated {
        touched_paths = sandbox
            .changed_paths_between_commits(&digest_before.jj_commit_id, &digest_after.jj_commit_id)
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
            return Ok(Err(GuestToolError::OutsideWorkspaceLease {
                path: violation.to_string(),
            }));
        }
    }

    let merged_output = if exec_out.stderr.is_empty() {
        exec_out.stdout
    } else {
        format!("{}{}", exec_out.stdout, exec_out.stderr)
    };
    let (returncode, exception_info) = if exec_out.timed_out {
        let secs = (effective_timeout_ms / 1_000).max(1);
        (
            -1,
            Some(format!(
                "An error occurred while executing the command: Command timed out after {secs} seconds"
            )),
        )
    } else {
        (exec_out.exit_code.unwrap_or(-1), None)
    };

    Ok(Ok(RawMergedBashObservation {
        merged_output,
        returncode,
        exception_info,
        tracked_tree_mutated,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        touched_paths,
    }))
}

pub async fn exec_python<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &PythonRequest,
) -> Result<WorkspaceResult, SandboxError> {
    exec_python_with_reset(sandbox, req, false).await
}

pub async fn exec_python_with_reset<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &PythonRequest,
    reset_session: bool,
) -> Result<WorkspaceResult, SandboxError> {
    if sandbox.lease().read_only {
        return Ok(Err(GuestToolError::IllegalToolCall {
            tool: "python".to_string(),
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
            return Err(SandboxError::GuestOs {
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
        | GuestOpReply::Vcs(_)
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown => return Err(unexpected_guest_reply("python", &reply)),
    };

    if py_out.timed_out {
        rollback_timed_out_workspace_and_python(sandbox, &digest_before, &untracked_before).await?;
        return Ok(Err(GuestToolError::CommandTimedOut { timeout_ms }));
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
        touched_paths = sandbox
            .changed_paths_between_commits(&digest_before.jj_commit_id, &digest_after.jj_commit_id)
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
            return Ok(Err(GuestToolError::OutsideWorkspaceLease {
                path: violation.to_string(),
            }));
        }
    }

    let exit_ok = py_out.exit_code == Some(0);
    let mut rendered = format_exit_status_header(py_out.exit_code, py_out.duration_ms);
    if !py_out.stdout.is_empty() {
        rendered.push_str("\n[stdout]\n");
        rendered.push_str(&py_out.stdout);
    }
    if !py_out.stderr.is_empty() {
        rendered.push_str("\n[stderr]\n");
        rendered.push_str(&py_out.stderr);
    }
    let mut footer = format_untracked_new_files_note(&created_untracked, usize::MAX);
    if exit_ok && tracked_tree_mutated && digest_after.non_empty_vs_base {
        footer.push_str(MUTATING_CHECK_POSTURE_NOTE);
    }
    let rendered = ObservationBudgeter::budget_with_preserved_footer(
        &rendered,
        &footer,
        MAX_OBSERVATION_BYTES,
        MAX_SINGLE_READ_LINE_BYTES,
    );

    Ok(Ok(WorkspaceObservation {
        rendered_wire_body: rendered,
        exit_code: py_out.exit_code,
        tracked_tree_mutated,
        tracked_diff_nonempty_vs_base: digest_after.non_empty_vs_base,
        verification_passed: false,
        touched_paths,
    }))
}

pub async fn exec_commit<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    turn_id: TurnId,
    req: &CommitRequest,
) -> Result<WorkspaceResult, SandboxError> {
    if sandbox.lease().read_only {
        return Ok(Err(GuestToolError::IllegalToolCall {
            tool: "commit".to_string(),
            detail: "workspace lease is read-only".to_string(),
        }));
    }

    match sandbox
        .seal_checkpoint(turn_id, &req.message, &req.verify_cmd)
        .await?
    {
        Err(model_err) => Ok(Err(model_err)),
        Ok(sealed) => {
            let summary = sealed
                .verification
                .as_ref()
                .filter(|receipt| receipt.distilled);
            let mut rendered = ObservationBudgeter::budget_inline_text(
                &format!(
                    "sealed checkpoint {} (change_id={}, op_id={}): {}",
                    sealed.id.turn_id, sealed.id.jj_change_id, sealed.id.jj_op_id, sealed.message
                ),
                summary.map_or(MAX_OBSERVATION_BYTES, |receipt| {
                    ExecOutput::DISTILLED_BYTES.saturating_sub(receipt.stdout_preview.len() + 13)
                }),
                MAX_SINGLE_READ_LINE_BYTES,
            );
            if let Some(receipt) = summary {
                rendered.push_str("\nexit_code=0\n");
                rendered.push_str(&receipt.stdout_preview);
            }
            Ok(Ok(WorkspaceObservation {
                rendered_wire_body: rendered,
                exit_code: summary.map(|receipt| receipt.exit_code),
                tracked_tree_mutated: false,
                tracked_diff_nonempty_vs_base: sealed.tree_digest.non_empty_vs_base,
                verification_passed: sealed.verifies_current_tree(),
                touched_paths: Vec::new(),
            }))
        }
    }
}

pub async fn exec_rewind<P: GuestExecPort>(
    sandbox: &mut JjSandbox<P>,
    req: &RewindRequest,
) -> Result<WorkspaceResult, SandboxError> {
    if sandbox.lease().read_only {
        return Ok(Err(GuestToolError::IllegalToolCall {
            tool: "rewind".to_string(),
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
                    restored.id.turn_id, restored.id.jj_change_id, restored.id.jj_op_id, req.lesson
                ),
                MAX_OBSERVATION_BYTES,
                MAX_SINGLE_READ_LINE_BYTES,
            );
            Ok(Ok(WorkspaceObservation {
                rendered_wire_body: rendered,
                exit_code: None,
                tracked_tree_mutated: digest_before.diff_sha256 != restored.tree_digest.diff_sha256,
                tracked_diff_nonempty_vs_base: restored.tree_digest.non_empty_vs_base,
                verification_passed: restored.verifies_current_tree(),
                touched_paths: Vec::new(),
            }))
        }
    }
}

pub async fn workspace_report<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    req: &WorkspaceReportRequest,
) -> Result<WorkspaceResult, SandboxError> {
    let digest = sandbox.tracked_tree_digest().await?;
    Ok(Ok(WorkspaceObservation {
        rendered_wire_body: req.summary.clone(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
        verification_passed: sandbox.has_verification_for(&digest),
        touched_paths: req.changed_paths.clone(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_status_header_reports_integers_and_termination() {
        assert_eq!(
            format_exit_status_header(Some(0), 12),
            "exit_code=0 duration_ms=12"
        );
        assert_eq!(
            format_exit_status_header(Some(2), 1_250),
            "exit_code=2 duration_ms=1250"
        );
        assert_eq!(
            format_exit_status_header(None, 7),
            "exit_code=terminated duration_ms=7"
        );
    }
}
