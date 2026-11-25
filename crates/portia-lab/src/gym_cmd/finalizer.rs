//! Shielded two-tier `GymEpisodeFinalizer` guaranteeing clean, non-binary `model.patch` export
//! (including unmerged `.exo_workspaces/*` child salvage on timeout/`max_turns`), pre-episode
//! dirty `HEAD` reset to `base_git_rev`, post-snapshot `vcs_replay.jj.tar.gz` archiving, and
//! strict `docker rm -f -v` container cleanup (`0` `docker rmi`, `ADR-04`).

use super::error::GymFinalizerError;
use portia_core::exo::ExportedWorkspacePatch;
pub use portia_exo::sandbox::sanitize_unified_git_patch;
use portia_exo::sandbox::{
    archive_vcs_replay_tar_gz, export_clean_workspace_patch, preinit_reset_workspace,
    restore_vcs_replay_tar_gz, DisposableSandboxDir, EXIT_CODE_MISSING_JJ_DIR,
};
use portia_exo::{ContainerGuestClient, JjSandbox};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;

const TIER1_PATCH_EXPORT_TIMEOUT: Duration = Duration::from_secs(20);
const JJ_REPLAY_ARCHIVE_TIMEOUT: Duration = Duration::from_secs(45);
const GUEST_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const TIER2_SALVAGE_TIMEOUT: Duration = Duration::from_secs(30);
const CONTAINER_PREINIT_TIMEOUT: Duration = Duration::from_secs(30);
const CONTAINER_RM_TIMEOUT: Duration = Duration::from_secs(30);
const CONTAINER_GUEST_BIN: &str = "/opt/exo/bin/portia-exo-guest";

/// Maximum per-file size (`1 MiB`) allowed inside `model.patch`.
pub const MAX_PATCH_FILE_BYTES: usize = 1_048_576;

/// Canonical `.jj` op-log + Git object replay archive filename (`D5`).
pub const JJ_REPLAY_ARCHIVE_FILENAME: &str = "vcs_replay.jj.tar.gz";

/// Patch salvage receipt emitted by [`GymEpisodeFinalizer::finalize_shielded`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizedPatchReceipt {
    pub task_id: String,
    pub container_id: String,
    pub patch_path: PathBuf,
    pub patch_bytes: usize,
    pub salvaged_via_fallback: bool,
    pub container_removed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_replay_archive_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_replay_archive_warning: Option<String>,
}

fn build_container_guest_vcs_args(
    workdir: &str,
    container_id: &str,
    subcmd: &str,
    base_git_rev: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "exec".to_string(),
        "-w".to_string(),
        workdir.to_string(),
        container_id.to_string(),
        CONTAINER_GUEST_BIN.to_string(),
        subcmd.to_string(),
        "--workspace-root".to_string(),
        workdir.to_string(),
    ];
    if let Some(rev) = base_git_rev.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--base-rev".to_string());
        args.push(rev.to_string());
    }
    args
}

/// Reset a disposable local git sandbox cleanly to `base_git_rev` in pure Rust (`gix` + `jj_lib::gitignore`),
/// strictly preserving `.gitignore`d caches (`target/`, `*.egg-info/`, `node_modules/`, `.venv/`)
/// and seeding `.git/info/exclude`. Requires a witness-carrying [`DisposableSandboxDir`] so operator
/// source checkouts cannot be destructively reset (`S-1`).
pub fn reset_local_git_workspace_to_base_rev(
    sandbox: &DisposableSandboxDir,
    base_git_rev: &str,
) -> Result<String, GymFinalizerError> {
    let trimmed = base_git_rev.trim();
    let opt_rev = (!trimmed.is_empty()).then_some(trimmed);
    preinit_reset_workspace(sandbox, opt_rev)
        .map(|sha| sha.as_str().to_owned())
        .map_err(|detail| GymFinalizerError::PatchExportFailed {
            container_id: sandbox.as_path().display().to_string(),
            detail,
        })
}

/// Reset a running task container's `workdir` cleanly to `base_git_rev` via static-musl
/// `/opt/exo/bin/portia-exo-guest preinit-reset` (failing closed if `/opt/exo/bin/portia-exo-guest`
/// is missing or returns an error) before `JjSandbox::init_or_attach` so Turn 0 never inherits
/// dirty `DeepSWE` image commits (`ADR-04`).
pub async fn reset_container_workspace_to_base_rev(
    container_id: &str,
    workdir: &str,
    base_git_rev: &str,
) -> Result<String, GymFinalizerError> {
    let cmd_args =
        build_container_guest_vcs_args(workdir, container_id, "preinit-reset", Some(base_git_rev));
    let fut = Command::new("docker")
        .args(&cmd_args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(CONTAINER_PREINIT_TIMEOUT, fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "failed spawning `{CONTAINER_GUEST_BIN} preinit-reset`: {e}"
                ),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "`{CONTAINER_GUEST_BIN} preinit-reset` timed out after {}s",
                    CONTAINER_PREINIT_TIMEOUT.as_secs()
                ),
            });
        }
    };

    if !out.status.success() {
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!(
                "`{CONTAINER_GUEST_BIN} preinit-reset` to {base_git_rev:?} failed (exit {:?}): {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }

    String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| l.len() >= 7 && l.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_owned)
        .ok_or_else(|| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!(
                "`{CONTAINER_GUEST_BIN} preinit-reset` returned invalid commit SHA output: {:?}",
                String::from_utf8_lossy(&out.stdout).trim()
            ),
        })
}

pub(crate) fn export_clean_local_patch(
    workspace_root: &Path,
    base_git_rev: &str,
) -> Result<ExportedWorkspacePatch, GymFinalizerError> {
    let trimmed = base_git_rev.trim();
    let opt_rev = (!trimmed.is_empty()).then_some(trimmed);
    let exported = export_clean_workspace_patch(workspace_root, opt_rev).map_err(|detail| {
        GymFinalizerError::PatchExportFailed {
            container_id: workspace_root.display().to_string(),
            detail,
        }
    })?;
    Ok(ExportedWorkspacePatch {
        unified_diff: sanitize_unified_git_patch(&exported.unified_diff),
        origin: exported.origin,
    })
}

pub(crate) async fn export_clean_container_patch(
    container_id: &str,
    workdir: &str,
    base_git_rev: &str,
) -> Result<ExportedWorkspacePatch, GymFinalizerError> {
    let cmd_args = build_container_guest_vcs_args(
        workdir,
        container_id,
        "export-clean-patch",
        Some(base_git_rev),
    );
    let fut = Command::new("docker")
        .args(&cmd_args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(TIER2_SALVAGE_TIMEOUT, fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "failed spawning `{CONTAINER_GUEST_BIN} export-clean-patch`: {err}"
                ),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "`{CONTAINER_GUEST_BIN} export-clean-patch` timed out after {}s",
                    TIER2_SALVAGE_TIMEOUT.as_secs()
                ),
            });
        }
    };

    if !out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        return Err(GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!(
                "`{CONTAINER_GUEST_BIN} export-clean-patch` exited with {:?}: {}",
                out.status.code(),
                stderr_txt.trim()
            ),
        });
    }

    let parsed = serde_json::from_slice::<ExportedWorkspacePatch>(&out.stdout).map_err(|err| {
        GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!(
                "invalid JSON from `{CONTAINER_GUEST_BIN} export-clean-patch`: {err}"
            ),
        }
    })?;
    Ok(ExportedWorkspacePatch {
        unified_diff: sanitize_unified_git_patch(&parsed.unified_diff),
        origin: parsed.origin,
    })
}

fn write_archive_atomic(archive_path: &Path, content: &[u8]) -> Result<(), GymFinalizerError> {
    let parent = archive_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_path.display().to_string(),
            detail: format!("create_dir_all({}): {e}", parent.display()),
        })?;
    }
    let tmp_path = parent.join(format!(
        ".vcs_replay.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp_path, content).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
        path: archive_path.display().to_string(),
        detail: format!("write({}): {e}", tmp_path.display()),
    })?;
    std::fs::rename(&tmp_path, archive_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        GymFinalizerError::ReplayArchiveFailed {
            path: archive_path.display().to_string(),
            detail: format!("rename({}): {e}", archive_path.display()),
        }
    })
}

async fn stream_docker_jj_replay_archive(
    container_id: &str,
    workdir: &str,
    archive_target: &Path,
) -> Result<Option<PathBuf>, GymFinalizerError> {
    let cmd_args = build_container_guest_vcs_args(workdir, container_id, "archive-replay", None);
    let fut = Command::new("docker")
        .args(&cmd_args)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(JJ_REPLAY_ARCHIVE_TIMEOUT, fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return Err(GymFinalizerError::ReplayArchiveFailed {
                path: archive_target.display().to_string(),
                detail: format!(
                    "failed spawning `{CONTAINER_GUEST_BIN} archive-replay` in {container_id}: {err}"
                ),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::ReplayArchiveFailed {
                path: archive_target.display().to_string(),
                detail: format!(
                    "`{CONTAINER_GUEST_BIN} archive-replay` timed out after {}s in {container_id}",
                    JJ_REPLAY_ARCHIVE_TIMEOUT.as_secs()
                ),
            });
        }
    };

    if out.status.code() == Some(i32::from(EXIT_CODE_MISSING_JJ_DIR)) {
        return Ok(None);
    }
    if !out.status.success() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_target.display().to_string(),
            detail: format!(
                "`{CONTAINER_GUEST_BIN} archive-replay` exited with {:?}: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        });
    }
    if !out.stdout.starts_with(&[0x1f, 0x8b]) {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_target.display().to_string(),
            detail: format!(
                "`{CONTAINER_GUEST_BIN} archive-replay` returned non-gzip output ({} bytes)",
                out.stdout.len()
            ),
        });
    }

    write_archive_atomic(archive_target, &out.stdout)?;
    Ok(Some(archive_target.to_path_buf()))
}

/// Stream a `.jj` op-log + Git object replay archive (`vcs_replay.jj.tar.gz`) out of a
/// local colocated `JjSandbox` workspace directory in pure Rust (`tar` + `flate2` + `jj-lib`, `D5`).
pub fn archive_local_jj_replay(
    workspace_root: &Path,
    archive_tar_gz: &Path,
) -> Result<PathBuf, GymFinalizerError> {
    let gz_bytes = archive_vcs_replay_tar_gz(workspace_root).map_err(|detail| {
        GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail,
        }
    })?;
    write_archive_atomic(archive_tar_gz, &gz_bytes)?;
    Ok(archive_tar_gz.to_path_buf())
}

/// Extract `archive_tar_gz` (`vcs_replay.jj.tar.gz`) into `dest_workspace` and sync the working
/// copy to the archived `jj` op-head in pure Rust (`tar` + `flate2` + `jj-lib`, failing closed
/// rather than silently returning `Ok(())` on an un-materialized tree) so post-episode
/// `jj op restore` time-travel works offline (`D5`).
pub fn restore_jj_replay_archive(
    archive_tar_gz: &Path,
    dest_workspace: &Path,
) -> Result<(), GymFinalizerError> {
    restore_vcs_replay_tar_gz(archive_tar_gz, dest_workspace).map_err(|detail| {
        GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail,
        }
    })
}

async fn remove_container_strict(container_id: &str) -> Result<(), GymFinalizerError> {
    let rm_fut = Command::new("docker")
        .args(["rm", "-f", "-v", container_id])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let out = match tokio::time::timeout(CONTAINER_RM_TIMEOUT, rm_fut).await {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: container_id.to_string(),
                detail: err.to_string(),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "`docker rm -f -v` timed out after {}s",
                    CONTAINER_RM_TIMEOUT.as_secs()
                ),
            });
        }
    };

    if !out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        if !stderr_txt.to_ascii_lowercase().contains("no such container") {
            return Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: container_id.to_string(),
                detail: stderr_txt.trim().to_string(),
            });
        }
    }
    Ok(())
}

fn write_patch_atomic(
    container_id: &str,
    patch_path: &Path,
    content: &[u8],
) -> Result<(), GymFinalizerError> {
    use std::io::Write;

    let parent = patch_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| GymFinalizerError::PatchExportFailed {
        container_id: container_id.to_string(),
        detail: format!("create_dir_all({}): {e}", parent.display()),
    })?;
    let mut tmp =
        tempfile::NamedTempFile::new_in(parent).map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("NamedTempFile::new_in({}): {e}", parent.display()),
        })?;
    tmp.write_all(content)
        .and_then(|()| tmp.as_file().sync_all())
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("write_all({}): {e}", patch_path.display()),
        })?;
    tmp.persist(patch_path)
        .map(|_| ())
        .map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("persist({}): {}", patch_path.display(), e.error),
        })
}

/// Episode container lifecycle & timeout-proof `model.patch` finalizer (`ADR-04`).
///
/// Runs `sb.extract_git_patch_against_base()` FIRST so final-turn `@` working-copy edits are
/// snapshotted and exported to `.git`, then applies clean non-binary / child-salvage extraction
/// and archives `vcs_replay.jj.tar.gz` BEFORE shutting down the guest and removing the container
/// (`0` `docker rmi`).
#[derive(Debug)]
pub struct GymEpisodeFinalizer {
    task_id: String,
    container_id: String,
    workdir: String,
    base_git_rev: String,
    patch_output_path: PathBuf,
    local_workspace_root: Option<PathBuf>,
    sandbox: Option<Arc<JjSandbox<ContainerGuestClient>>>,
    disarmed: bool,
}

impl GymEpisodeFinalizer {
    #[must_use]
    pub fn new(
        task_id: impl Into<String>,
        container_id: impl Into<String>,
        base_git_rev: impl Into<String>,
        patch_output_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            task_id: task_id.into(),
            container_id: container_id.into(),
            workdir: "/app".to_string(),
            base_git_rev: base_git_rev.into(),
            patch_output_path: patch_output_path.into(),
            local_workspace_root: None,
            sandbox: None,
            disarmed: false,
        }
    }

    #[must_use]
    pub fn with_workdir(mut self, workdir: impl Into<String>) -> Self {
        self.workdir = workdir.into();
        self
    }

    #[must_use]
    pub fn with_local_workspace(mut self, workspace_root: impl Into<PathBuf>) -> Self {
        self.local_workspace_root = Some(workspace_root.into());
        self
    }

    #[must_use]
    pub fn with_sandbox(mut self, sandbox: Arc<JjSandbox<ContainerGuestClient>>) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    #[must_use]
    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    #[must_use]
    pub fn workdir(&self) -> &str {
        &self.workdir
    }

    #[must_use]
    pub fn sandbox(&self) -> Option<&Arc<JjSandbox<ContainerGuestClient>>> {
        self.sandbox.as_ref()
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        &self.base_git_rev
    }

    pub fn set_base_git_rev(&mut self, base_git_rev: impl Into<String>) {
        self.base_git_rev = base_git_rev.into();
    }

    #[must_use]
    pub fn patch_output_path(&self) -> &Path {
        &self.patch_output_path
    }

    #[must_use]
    pub const fn is_finalized(&self) -> bool {
        self.disarmed
    }

    /// Export `model.patch` and `vcs_replay.jj.tar.gz` inside a detached `tokio::spawn` task
    /// shielded from an expired episode `CancellationToken`, then run `docker rm -f -v <container_id>` (`ADR-04`).
    pub async fn finalize_shielded(mut self) -> Result<FinalizedPatchReceipt, GymFinalizerError> {
        self.disarmed = true;
        let task_id = std::mem::take(&mut self.task_id);
        let container_id = std::mem::take(&mut self.container_id);
        let workdir = std::mem::take(&mut self.workdir);
        let base_git_rev = std::mem::take(&mut self.base_git_rev);
        let patch_output_path = std::mem::take(&mut self.patch_output_path);
        let local_workspace_root = self.local_workspace_root.take();
        let mut sandbox = self.sandbox.take();

        let container_id_backstop = container_id.clone();
        let join_res = tokio::spawn(async move {
            let mut tier1_err: Option<String> = None;
            let mut tier1_sanitized_patch: Option<Vec<u8>> = None;

            // 1. Finalize `@` working-copy edits to Git HEAD and snapshot before streaming `vcs_replay.jj.tar.gz`!
            if let Some(ref mut sb_arc) = sandbox {
                if let Some(sb_mut) = Arc::get_mut(sb_arc) {
                    let _ = tokio::time::timeout(
                        TIER1_PATCH_EXPORT_TIMEOUT,
                        sb_mut.finalize_to_git_head(),
                    )
                    .await;
                }
                match tokio::time::timeout(
                    TIER1_PATCH_EXPORT_TIMEOUT,
                    sb_arc.extract_git_patch_against_base(),
                )
                .await
                {
                    Ok(Ok(raw_patch)) => {
                        tier1_sanitized_patch =
                            Some(sanitize_unified_git_patch(raw_patch.as_bytes()));
                    }
                    Ok(Err(err)) => {
                        tier1_err = Some(err.to_string());
                    }
                    Err(_) => {
                        tier1_err = Some(format!(
                            "extract_git_patch_against_base timed out after {}s",
                            TIER1_PATCH_EXPORT_TIMEOUT.as_secs()
                        ));
                    }
                }
            }

            // 2. Run clean non-binary + unmerged `.exo_workspaces/*` child salvage export on local or Docker workspace:
            let mut salvaged_via_fallback = tier1_err.is_some();
            let exported_patch: Option<Vec<u8>> = if let Some(ref local_ws) = local_workspace_root {
                match export_clean_local_patch(local_ws, &base_git_rev) {
                    Ok(exported) => {
                        if exported.origin.salvaged_via_fallback() {
                            salvaged_via_fallback = true;
                        }
                        Some(exported.unified_diff)
                    }
                    Err(local_err) => {
                        if let Some(t1) = tier1_sanitized_patch.take() {
                            Some(t1)
                        } else {
                            return Err(local_err);
                        }
                    }
                }
            } else if !container_id.trim().is_empty() {
                match export_clean_container_patch(&container_id, &workdir, &base_git_rev).await {
                    Ok(exported) => {
                        if exported.origin.salvaged_via_fallback() {
                            salvaged_via_fallback = true;
                        }
                        Some(exported.unified_diff)
                    }
                    Err(tier2_err) => {
                        if let Some(t1) = tier1_sanitized_patch.take() {
                            Some(t1)
                        } else {
                            if let Some(ref sb) = sandbox {
                                let _ =
                                    tokio::time::timeout(GUEST_SHUTDOWN_TIMEOUT, sb.port().shutdown())
                                        .await;
                            }
                            drop(sandbox);
                            let _ = remove_container_strict(&container_id).await;
                            return Err(match tier1_err {
                                Some(t1_msg) => GymFinalizerError::PatchExportFailed {
                                    container_id,
                                    detail: format!("tier1={t1_msg}; tier2={tier2_err}"),
                                },
                                None => tier2_err,
                            });
                        }
                    }
                }
            } else {
                tier1_sanitized_patch
            };

            // 3. Persist `model.patch` atomically BEFORE `vcs_replay.jj.tar.gz` archiving so a replay
            // archive failure never discards a valid salvaged `model.patch` (`R-7`)!
            let patch_bytes = exported_patch.unwrap_or_default();
            if let Err(write_err) =
                write_patch_atomic(&container_id, &patch_output_path, &patch_bytes)
            {
                if let Some(ref sb) = sandbox {
                    let _ =
                        tokio::time::timeout(GUEST_SHUTDOWN_TIMEOUT, sb.port().shutdown()).await;
                }
                drop(sandbox);
                if !container_id.trim().is_empty() {
                    let _ = remove_container_strict(&container_id).await;
                }
                return Err(write_err);
            }

            // 4. Stream `vcs_replay.jj.tar.gz` AFTER `model.patch` is safely on disk, degrading
            // archive failures to `jj_replay_archive_warning` (`R-7`).
            let archive_target = patch_output_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(JJ_REPLAY_ARCHIVE_FILENAME);

            let (jj_replay_archive_path, jj_replay_archive_warning) =
                if let Some(ref local_ws) = local_workspace_root {
                    match archive_local_jj_replay(local_ws, &archive_target) {
                        Ok(p) => (Some(p), None),
                        Err(e) => (None, Some(e.to_string())),
                    }
                } else if !container_id.trim().is_empty() {
                    match stream_docker_jj_replay_archive(&container_id, &workdir, &archive_target)
                        .await
                    {
                        Ok(opt_p) => (opt_p, None),
                        Err(e) => (None, Some(e.to_string())),
                    }
                } else {
                    let candidate_ws = Path::new(&workdir);
                    if candidate_ws.join(".jj").is_dir() {
                        match archive_local_jj_replay(candidate_ws, &archive_target) {
                            Ok(p) => (Some(p), None),
                            Err(e) => (None, Some(e.to_string())),
                        }
                    } else {
                        (None, None)
                    }
                };

            if let Some(ref sb) = sandbox {
                let _ = tokio::time::timeout(GUEST_SHUTDOWN_TIMEOUT, sb.port().shutdown()).await;
            }
            drop(sandbox);

            let container_removed = if container_id.trim().is_empty() {
                false
            } else {
                remove_container_strict(&container_id).await?;
                true
            };

            Ok(FinalizedPatchReceipt {
                task_id,
                container_id,
                patch_path: patch_output_path,
                patch_bytes: patch_bytes.len(),
                salvaged_via_fallback,
                container_removed,
                jj_replay_archive_path,
                jj_replay_archive_warning,
            })
        })
        .await;

        match join_res {
            Ok(res) => res,
            Err(join_err) => {
                if !container_id_backstop.trim().is_empty() {
                    let _ = remove_container_strict(&container_id_backstop).await;
                }
                Err(GymFinalizerError::ContainerCleanupFailed {
                    container_id: container_id_backstop,
                    detail: format!("shielded finalizer task panicked or cancelled: {join_err}"),
                })
            }
        }
    }
}

impl Drop for GymEpisodeFinalizer {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let cid = self.container_id.clone();
        let workdir = self.workdir.clone();
        let base_rev = self.base_git_rev.clone();
        let patch_out = self.patch_output_path.clone();
        let local_ws_opt = self.local_workspace_root.clone();

        if cid.trim().is_empty() && local_ws_opt.is_none() {
            return;
        }

        // Spawn a synchronous OS thread so clean non-binary salvage + `docker rm -f -v`
        // executes safely even during async-task cancellation or stack unwinding (`0` `docker rmi`, `ADR-04`).
        let handle = std::thread::spawn(move || {
            if let Some(ref local_ws) = local_ws_opt {
                if !patch_out.as_os_str().is_empty() && !patch_out.exists() {
                    if let Ok(exported) = export_clean_local_patch(local_ws, &base_rev) {
                        let _ = write_patch_atomic("local", &patch_out, &exported.unified_diff);
                    }
                }
            } else if !cid.trim().is_empty() && !patch_out.as_os_str().is_empty() && !patch_out.exists() {
                let args = build_container_guest_vcs_args(
                    &workdir,
                    &cid,
                    "export-clean-patch",
                    Some(&base_rev),
                );
                if let Ok(out) = std::process::Command::new("docker")
                    .args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .output()
                {
                    if out.status.success() {
                        if let Ok(parsed) =
                            serde_json::from_slice::<ExportedWorkspacePatch>(&out.stdout)
                        {
                            let clean = sanitize_unified_git_patch(&parsed.unified_diff);
                            let _ = write_patch_atomic(&cid, &patch_out, &clean);
                        }
                    }
                }
            }

            if !cid.trim().is_empty() {
                let _ = std::process::Command::new("docker")
                    .args(["rm", "-f", "-v", &cid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        });
        let _ = handle.join();
    }
}
