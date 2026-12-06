//! Shared guest operation executor powering both static-musl `portia-exo-guest` and
//! host-side [`InProcessGuestPort`] (`ADR-09`).

mod dispatch;
pub use dispatch::{execute_guest_op, run_guest_stdio_main, InProcessGuestPort};

mod edit;
mod python_repl;
mod read_rg;
mod run_cmd;
pub mod standalone_vcs;
mod vcs_jj;

pub use self::edit::EDIT_CONTEXT_RADIUS_LINES;
pub(super) use self::read_rg::render_read_page;
pub use self::read_rg::{
    infer_enclosing_scope_header, MAX_ENCLOSING_SCOPE_HEADER_BYTES, MAX_OBSERVATION_BYTES,
    MAX_READ_TOTAL_PAYLOAD_BYTES, MAX_SINGLE_READ_LINE_BYTES, READ_SCOPE_HEADER_PREFIX,
};
pub use self::standalone_vcs::{
    archive_vcs_replay_tar_gz, copy_dir_recursive_preserving_symlinks,
    export_clean_workspace_patch, list_local_jj_op_log_ids, preinit_reset_workspace,
    restore_local_jj_op_and_checkout, restore_vcs_replay_tar_gz, sanitize_unified_git_patch,
    try_run_guest_one_shot_cli, verify_sandbox_vcs_ownership, DisposableSandboxDir,
    ExoSandboxSentinelV2, FlightWorkspaceSource, EXIT_CODE_MISSING_JJ_DIR,
    EXO_SANDBOX_SENTINEL_FILENAME, EXO_SANDBOX_SENTINEL_SCHEMA_V2,
};

use self::edit::exec_edit_op;
use self::python_repl::PythonReplSessionManager;
pub(super) use self::python_repl::PEP660_SITECUSTOMIZE_PY;
use self::read_rg::{exec_read_op, exec_rg_op, truncate_utf8_prefix};
use self::run_cmd::{exec_bash_command_op, exec_run_command_op, ActiveRunRegistry};
use self::vcs_jj::exec_vcs_op;
use super::guest_protocol::{
    GuestEnvelope, GuestExecPort, GuestOp, GuestOpReply, GuestReplyEnvelope, GUEST_PROTOCOL_VERSION,
};
use super::guest_wire::{encode_guest_frame, read_guest_frame_sync};
use crate::error::{GuestToolError, RelPathError, SandboxError};
use crate::types::WorkspaceRelPath;
use nix::errno::Errno;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

/// Compute the canonical 16-hex SHA-256 repository slug used under `/tmp/exo_ctl/<repo_hash16>/`.
#[must_use]
pub fn compute_repo_hash16(repo_root: &Path) -> String {
    let canon = repo_root
        .canonicalize()
        .unwrap_or_else(|_| repo_root.to_path_buf());
    let digest = hex::encode(Sha256::digest(canon.display().to_string().as_bytes()));
    digest[..16].to_string()
}

/// Out-of-tree control root `/tmp/exo_ctl/<repo_hash16>` for `repo_root` (`ADR-02`).
#[must_use]
pub fn exo_control_root_for_repo(repo_root: &Path) -> PathBuf {
    PathBuf::from(format!("/tmp/exo_ctl/{}", compute_repo_hash16(repo_root)))
}

pub(super) fn infer_actor_spill_dir(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
) -> Option<PathBuf> {
    let repo_canon = primary_repo_canon.unwrap_or(ws_canon);
    let ctl = exo_control_root_for_repo(repo_canon);
    let canon_ctl = ctl.canonicalize().unwrap_or_else(|_| ctl.clone());
    let ws_slug = if ws_canon == repo_canon {
        "root".to_string()
    } else if let Ok(rel) = ws_canon.strip_prefix(canon_ctl.join("ws")) {
        rel.to_string_lossy().into_owned()
    } else if let Ok(rel) = ws_canon.strip_prefix(ctl.join("ws")) {
        rel.to_string_lossy().into_owned()
    } else {
        ws_canon
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "root".to_string())
    };
    Some(ctl.join("spill").join(ws_slug))
}

pub(super) fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn os_error_reply(
    op: &'static str,
    path: Option<String>,
    err: &std::io::Error,
) -> GuestOpReply {
    GuestOpReply::OsError {
        op: Cow::Borrowed(op),
        errno: err.raw_os_error(),
        path,
        message: err.to_string(),
    }
}

/// Map recoverable POSIX user-space filesystem/exec mistakes (`ENOENT`, `EACCES`, `ENOTDIR`,
/// `EISDIR`, `ENOEXEC`, `EROFS`, `ELOOP`, `ENAMETOOLONG`, `ENOSPC`, `ETXTBSY`) to
/// [`GuestOpReply::ModelError`], reserving [`GuestOpReply::OsError`] strictly for broken guest pipes.
pub(super) fn user_fs_io_error_reply(
    op: &'static str,
    path: Option<String>,
    err: &std::io::Error,
) -> GuestOpReply {
    let raw_errno = err.raw_os_error();
    let nix_errno = raw_errno.map(Errno::from_raw);
    if err.kind() == std::io::ErrorKind::NotFound || nix_errno == Some(Errno::ENOENT) {
        if op == "spawn_python_repl" {
            return GuestOpReply::ModelError(GuestToolError::ToolExecutionIo {
                op: "python".to_string(),
                path,
                errno: raw_errno,
                detail: "python3 not installed in container; use bash".to_string(),
            });
        }
        if op == "spawn_command" {
            let cmd_name = path.clone().unwrap_or_else(|| "command".to_string());
            return GuestOpReply::ModelError(GuestToolError::ToolExecutionIo {
                op: op.to_string(),
                path,
                errno: raw_errno,
                detail: format!("executable not found in PATH: {cmd_name}"),
            });
        }
        return GuestOpReply::ModelError(GuestToolError::PathNotFound {
            path: path.unwrap_or_default(),
        });
    }

    let is_user_space_posix = matches!(
        err.kind(),
        std::io::ErrorKind::PermissionDenied
            | std::io::ErrorKind::IsADirectory
            | std::io::ErrorKind::NotADirectory
            | std::io::ErrorKind::ReadOnlyFilesystem
            | std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::StorageFull
            | std::io::ErrorKind::ExecutableFileBusy
            | std::io::ErrorKind::DirectoryNotEmpty
            | std::io::ErrorKind::AlreadyExists
    ) || matches!(
        nix_errno,
        Some(
            Errno::EACCES
                | Errno::EPERM
                | Errno::ENOTDIR
                | Errno::EISDIR
                | Errno::ENOEXEC
                | Errno::EROFS
                | Errno::ELOOP
                | Errno::ENAMETOOLONG
                | Errno::ENOSPC
                | Errno::ETXTBSY
                | Errno::EINVAL
                | Errno::EBUSY
                | Errno::EXDEV
                | Errno::EMFILE
                | Errno::ENFILE
                | Errno::EFBIG
                | Errno::EDQUOT
                | Errno::ENOTEMPTY
                | Errno::EEXIST
        )
    );

    if is_user_space_posix {
        GuestOpReply::ModelError(GuestToolError::ToolExecutionIo {
            op: op.to_string(),
            path,
            errno: raw_errno,
            detail: err.to_string(),
        })
    } else {
        os_error_reply(op, path, err)
    }
}

pub(super) fn canonical_workspace_root(workspace_root: &Path) -> Result<PathBuf, GuestOpReply> {
    workspace_root.canonicalize().map_err(|err| {
        os_error_reply(
            "canonicalize_workspace_root",
            Some(workspace_root.display().to_string()),
            &err,
        )
    })
}

pub(super) fn resolve_existing_in_workspace_with_repo(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    rel: &WorkspaceRelPath,
) -> Result<PathBuf, GuestToolError> {
    let joined = if rel.as_str() == "." {
        ws_canon.to_path_buf()
    } else {
        ws_canon.join(rel.as_str())
    };
    if std::fs::symlink_metadata(&joined).is_err() {
        // Transparently route virtual `.exo_spill` reads to `/tmp/exo_ctl/<hash16>/spill/<slug>`.
        if rel.as_str() == ".exo_spill" || rel.as_str().starts_with(".exo_spill/") {
            if let Some(spill_dir) = infer_actor_spill_dir(ws_canon, primary_repo_canon) {
                let candidate = match rel.as_str().strip_prefix(".exo_spill/") {
                    Some(sub) => spill_dir.join(sub),
                    None => spill_dir.clone(),
                };
                if let (Ok(spill_root_canon), Ok(cand_canon)) =
                    (spill_dir.canonicalize(), candidate.canonicalize())
                {
                    if cand_canon.starts_with(&spill_root_canon) {
                        return Ok(cand_canon);
                    }
                }
            }
        }
        return Err(GuestToolError::PathNotFound {
            path: rel.to_string(),
        });
    }
    let canon = joined.canonicalize().map_err(|err| {
        let raw_errno = err.raw_os_error();
        let nix_errno = raw_errno.map(Errno::from_raw);
        if err.kind() == std::io::ErrorKind::NotFound || nix_errno == Some(Errno::ENOENT) {
            GuestToolError::PathNotFound {
                path: rel.to_string(),
            }
        } else {
            GuestToolError::ToolExecutionIo {
                op: "resolve_path".to_string(),
                path: Some(rel.to_string()),
                errno: raw_errno,
                detail: err.to_string(),
            }
        }
    })?;
    let inside_ws = canon.starts_with(ws_canon);
    let inside_primary_repo = primary_repo_canon.is_some_and(|repo_c| canon.starts_with(repo_c));
    if !inside_ws && !inside_primary_repo {
        return Err(GuestToolError::OutsideWorkspaceLease {
            path: rel.to_string(),
        });
    }
    Ok(canon)
}

pub(super) fn resolve_write_target_in_workspace(
    ws_canon: &Path,
    rel: &WorkspaceRelPath,
) -> Result<PathBuf, GuestToolError> {
    if rel.as_str() == "." {
        return Err(GuestToolError::InvalidPath(RelPathError::Empty));
    }
    let joined = ws_canon.join(rel.as_str());
    let mut probe: &Path = joined.as_path();
    while std::fs::symlink_metadata(probe).is_err() {
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break,
        }
    }
    let canon_probe = probe
        .canonicalize()
        .map_err(|_| GuestToolError::OutsideWorkspaceLease {
            path: rel.to_string(),
        })?;
    if !canon_probe.starts_with(ws_canon) {
        return Err(GuestToolError::OutsideWorkspaceLease {
            path: rel.to_string(),
        });
    }
    if probe != joined.as_path() && !canon_probe.is_dir() {
        return Err(GuestToolError::ToolExecutionIo {
            op: "edit_stat".to_string(),
            path: Some(rel.to_string()),
            errno: Some(Errno::ENOTDIR as i32),
            detail: format!(
                "ancestor component `{}` is not a directory",
                probe.strip_prefix(ws_canon).unwrap_or(probe).display()
            ),
        });
    }
    if std::fs::symlink_metadata(&joined).is_ok() {
        let canon = joined
            .canonicalize()
            .map_err(|_| GuestToolError::OutsideWorkspaceLease {
                path: rel.to_string(),
            })?;
        if !canon.starts_with(ws_canon) {
            return Err(GuestToolError::OutsideWorkspaceLease {
                path: rel.to_string(),
            });
        }
        Ok(canon)
    } else {
        Ok(joined)
    }
}

fn push_unique_path_entry(parts: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim();
    if !trimmed.is_empty() && !parts.iter().any(|p| p == trimmed) {
        parts.push(trimmed.to_string());
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

pub(super) fn resolve_guest_bins_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("PORTIA_EXO_BINS_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    let container_exo_bin = Path::new("/opt/exo/bin");
    if container_exo_bin.is_dir() {
        return Some(container_exo_bin.to_path_buf());
    }
    None
}

pub(super) fn build_augmented_path(
    bins_dir: Option<&Path>,
    extra_prepend: Option<&str>,
    explicit_path: Option<&str>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(dir) = bins_dir {
        push_unique_path_entry(&mut parts, &dir.display().to_string());
    }
    let container_exo_bin = Path::new("/opt/exo/bin");
    if container_exo_bin.is_dir() {
        push_unique_path_entry(&mut parts, "/opt/exo/bin");
    }
    if let Some(prepend_list) = extra_prepend {
        for entry in prepend_list.split(':') {
            push_unique_path_entry(&mut parts, entry);
        }
    }
    let inherited = explicit_path
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| std::env::var("PATH").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".into());
    for entry in inherited.split(':') {
        push_unique_path_entry(&mut parts, entry);
    }
    parts.join(":")
}

pub(super) fn resolve_program_in_effective_path(
    program: &str,
    bins_dir: Option<&Path>,
    effective_path: &str,
) -> PathBuf {
    if program.contains('/') {
        return PathBuf::from(program);
    }
    if let Some(dir) = bins_dir {
        let cand = dir.join(program);
        if is_executable_file(&cand) {
            return cand;
        }
    }
    let container_cand = Path::new("/opt/exo/bin").join(program);
    if is_executable_file(&container_cand) {
        return container_cand;
    }
    for dir in effective_path.split(':') {
        let trimmed = dir.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cand = Path::new(trimmed).join(program);
        if is_executable_file(&cand) {
            return cand;
        }
    }
    PathBuf::from(program)
}

pub(super) fn split_display_lines(raw: &[u8]) -> Vec<String> {
    if raw.is_empty() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(raw);
    let trimmed = text.strip_suffix('\n').unwrap_or(&text);
    trimmed
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
        .collect()
}

pub(super) fn format_numbered_slice<S: AsRef<str>>(lines: &[S], lo: usize, hi: usize) -> String {
    use std::fmt::Write as _;
    if lines.is_empty() || lo == 0 || lo > hi || lo > lines.len() {
        return String::new();
    }
    let clamped_hi = hi.min(lines.len());
    let slice = &lines[(lo - 1)..clamped_hi];
    let approx_cap: usize = slice
        .iter()
        .map(|l| l.as_ref().len().min(MAX_SINGLE_READ_LINE_BYTES) + 8)
        .sum();
    let mut out = String::with_capacity(approx_cap);
    for (offset, line) in slice.iter().enumerate() {
        if offset > 0 {
            out.push('\n');
        }
        let line_no = lo + offset;
        let raw = line.as_ref();
        if raw.len() <= MAX_SINGLE_READ_LINE_BYTES {
            let _ = write!(out, "{line_no:>6}\t{raw}");
        } else {
            let clipped = truncate_utf8_prefix(raw, MAX_SINGLE_READ_LINE_BYTES);
            let _ = write!(
                out,
                "{line_no:>6}\t{clipped}...[line truncated at {} of {} bytes]",
                clipped.len(),
                raw.len()
            );
        }
    }
    out
}

/// Unified doorway budgeter enforcing `<= 32 KiB` per observation and `<= 4 KiB` per line across
/// all tool and mailbox producers (`RC-1` / `RC-2`).
pub struct ObservationBudgeter;

impl ObservationBudgeter {
    #[must_use]
    pub fn truncate_utf8_suffix(s: &str, max_bytes: usize) -> &str {
        if s.len() <= max_bytes {
            return s;
        }
        let mut start = s.len() - max_bytes;
        while start < s.len() && !s.is_char_boundary(start) {
            start += 1;
        }
        &s[start..]
    }

    #[must_use]
    pub fn budget_inline_text(raw: &str, max_bytes: usize, max_line_bytes: usize) -> String {
        let eff_max = max_bytes.max(128);
        let eff_line = max_line_bytes.max(64);
        let needs_line_clip = raw.lines().any(|l| l.len() > eff_line);
        let line_bounded = if needs_line_clip {
            let mut buf = String::with_capacity(raw.len().min(eff_max));
            for (idx, line) in raw.split('\n').enumerate() {
                if idx > 0 {
                    buf.push('\n');
                }
                if line.len() <= eff_line {
                    buf.push_str(line);
                } else {
                    let clipped = truncate_utf8_prefix(line, eff_line);
                    buf.push_str(clipped);
                    buf.push_str(&format!(
                        "...[line truncated at {} of {} bytes]",
                        clipped.len(),
                        line.len()
                    ));
                }
            }
            std::borrow::Cow::Owned(buf)
        } else {
            std::borrow::Cow::Borrowed(raw)
        };

        if line_bounded.len() <= eff_max {
            return line_bounded.into_owned();
        }

        let marker_reserve = 96usize;
        let body_budget = eff_max.saturating_sub(marker_reserve).max(64);
        let half = body_budget / 2;
        let head = truncate_utf8_prefix(&line_bounded, half);
        let tail =
            Self::truncate_utf8_suffix(&line_bounded, body_budget.saturating_sub(head.len()));
        let omitted = line_bounded
            .len()
            .saturating_sub(head.len().saturating_add(tail.len()));
        let joined = format!("{head}\n...[truncated {omitted} bytes]...\n{tail}");
        if joined.len() <= eff_max {
            joined
        } else {
            truncate_utf8_prefix(&joined, eff_max).to_string()
        }
    }

    #[must_use]
    pub fn budget_with_preserved_footer(
        body: &str,
        footer: &str,
        max_bytes: usize,
        max_line_bytes: usize,
    ) -> String {
        if footer.is_empty() {
            return Self::budget_inline_text(body, max_bytes, max_line_bytes);
        }
        let eff_max = max_bytes.max(256);
        let safe_footer = truncate_utf8_prefix(footer, eff_max / 2);
        let body_budget = eff_max.saturating_sub(safe_footer.len() + 1).max(128);
        let budgeted_body = Self::budget_inline_text(body, body_budget, max_line_bytes);
        if budgeted_body.is_empty() {
            safe_footer.to_string()
        } else if safe_footer.starts_with('\n') {
            format!("{budgeted_body}{safe_footer}")
        } else {
            format!("{budgeted_body}\n{safe_footer}")
        }
    }
}
