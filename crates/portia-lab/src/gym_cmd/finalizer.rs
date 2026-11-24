//! Shielded two-tier `GymEpisodeFinalizer` guaranteeing non-empty `model.patch` salvage on
//! timeout/unwind and strict `docker rm -f -v` container cleanup (`0` `docker rmi`, `ADR-04`).

use super::error::GymFinalizerError;
use portia_exo::{ContainerGuestClient, JjSandbox};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;

const TIER1_PATCH_EXPORT_TIMEOUT: Duration = Duration::from_secs(20);
const JJ_REPLAY_ARCHIVE_TIMEOUT: Duration = Duration::from_secs(30);
const GUEST_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const TIER2_SALVAGE_TIMEOUT: Duration = Duration::from_secs(20);
const CONTAINER_RM_TIMEOUT: Duration = Duration::from_secs(30);

/// Canonical `.jj` op-log + loose Git object replay archive filename (`D5`).
pub const JJ_REPLAY_ARCHIVE_FILENAME: &str = "vcs_replay.jj.tar.gz";

const JJ_REPLAY_TAR_SCRIPT: &str = r#"
set -eu
if [ ! -d .jj ]; then
  exit 44
fi
set -- .jj
for P in .git/HEAD .git/config .git/info .git/refs; do
  if [ -e "$P" ]; then
    set -- "$@" "$P"
  fi
done
if [ -d .git/objects ]; then
  for OBJ in .git/objects/*; do
    [ -e "$OBJ" ] || continue
    BASE="${OBJ##*/}"
    if [ "$BASE" = "pack" ]; then
      PACK_KB=$(du -sk "$OBJ" 2>/dev/null | cut -f1 || echo 999999)
      if [ "${PACK_KB:-999999}" -lt 32768 ]; then
        set -- "$@" "$OBJ"
      fi
    else
      set -- "$@" "$OBJ"
    fi
  done
fi
tar -czf - "$@"
"#;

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
    let fut = Command::new("docker")
        .args([
            "exec",
            "-w",
            workdir,
            container_id,
            "sh",
            "-c",
            JJ_REPLAY_TAR_SCRIPT,
        ])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let Ok(Ok(out)) = tokio::time::timeout(JJ_REPLAY_ARCHIVE_TIMEOUT, fut).await else {
        return Ok(None);
    };
    if out.status.code() == Some(44) || !out.status.success() || out.stdout.is_empty() {
        return Ok(None);
    }
    write_archive_atomic(archive_target, &out.stdout)?;
    Ok(Some(archive_target.to_path_buf()))
}

/// Stream a `.jj` op-log + loose Git object replay archive (`vcs_replay.jj.tar.gz`) out of a
/// local colocated `JjSandbox` workspace directory (`D5`).
pub fn archive_local_jj_replay(
    workspace_root: &Path,
    archive_tar_gz: &Path,
) -> Result<PathBuf, GymFinalizerError> {
    if !workspace_root.join(".jj").is_dir() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: workspace_root.display().to_string(),
            detail: "workspace does not contain a `.jj` directory".to_string(),
        });
    }
    let out = std::process::Command::new("sh")
        .args(["-c", JJ_REPLAY_TAR_SCRIPT])
        .current_dir(workspace_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: workspace_root.display().to_string(),
            detail: format!("failed running local tar archive: {e}"),
        })?;
    if !out.status.success() || out.stdout.is_empty() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!(
                "local tar exited with {:?}: {}",
                out.status.code(),
                stderr_txt.trim()
            ),
        });
    }
    write_archive_atomic(archive_tar_gz, &out.stdout)?;
    Ok(archive_tar_gz.to_path_buf())
}

fn validate_tar_archive_entries_safe(archive_tar_gz: &Path) -> Result<(), GymFinalizerError> {
    let list_out = std::process::Command::new("tar")
        .args(["-tzf"])
        .arg(archive_tar_gz)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("failed listing tar archive: {e}"),
        })?;
    if !list_out.status.success() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: String::from_utf8_lossy(&list_out.stderr).trim().to_string(),
        });
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let mut has_jj = false;
    for raw_entry in listing.lines() {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        if entry.starts_with('/')
            || entry
                .split('/')
                .any(|seg| seg == "..")
        {
            return Err(GymFinalizerError::ReplayArchiveFailed {
                path: archive_tar_gz.display().to_string(),
                detail: format!("unsafe path traversal entry {entry:?} in replay archive"),
            });
        }
        if entry == ".jj" || entry.starts_with(".jj/") || entry.starts_with("./.jj") {
            has_jj = true;
        }
    }
    if !has_jj {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: "replay archive does not contain `.jj/`".to_string(),
        });
    }
    Ok(())
}

/// Extract `archive_tar_gz` (`vcs_replay.jj.tar.gz`) into `dest_workspace` and sync the working
/// copy to the archived `jj` op-head so post-episode `jj op restore` time-travel works offline
/// after container teardown (`D5`).
pub fn restore_jj_replay_archive(
    archive_tar_gz: &Path,
    dest_workspace: &Path,
) -> Result<(), GymFinalizerError> {
    let meta = std::fs::metadata(archive_tar_gz).map_err(|e| {
        GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: format!("missing or unreadable archive: {e}"),
        }
    })?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: archive_tar_gz.display().to_string(),
            detail: "replay archive is empty or not a regular file".to_string(),
        });
    }
    validate_tar_archive_entries_safe(archive_tar_gz)?;

    std::fs::create_dir_all(dest_workspace).map_err(|e| GymFinalizerError::ReplayArchiveFailed {
        path: dest_workspace.display().to_string(),
        detail: format!("create_dir_all failed: {e}"),
    })?;

    let extract_out = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(archive_tar_gz)
        .arg("-C")
        .arg(dest_workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: format!("tar extract failed: {e}"),
        })?;
    if !extract_out.status.success() {
        return Err(GymFinalizerError::ReplayArchiveFailed {
            path: dest_workspace.display().to_string(),
            detail: String::from_utf8_lossy(&extract_out.stderr)
                .trim()
                .to_string(),
        });
    }

    let op_heads_dir = dest_workspace.join(".jj/repo/op_heads/heads");
    let head_op_id = std::fs::read_dir(&op_heads_dir)
        .ok()
        .and_then(|mut it| it.find_map(Result::ok))
        .and_then(|entry| entry.file_name().into_string().ok())
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit()));

    if let Some(op_id) = head_op_id {
        let sync_script = r#"
set -eu
OP_ID="$1"
if command -v jj >/dev/null 2>&1; then
  JJ_BIN="jj"
elif [ -x /opt/exo/bin/jj ]; then
  JJ_BIN="/opt/exo/bin/jj"
else
  exit 0
fi
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy op restore --quiet -- "$OP_ID"
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy git export --quiet >/dev/null 2>&1 || true
AT_COMMIT=$("$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy log --no-graph -r @ -T 'commit_id' 2>/dev/null || true)
if [ -n "$AT_COMMIT" ] && git cat-file -e "${AT_COMMIT}^{commit}" 2>/dev/null; then
  git archive "$AT_COMMIT" | tar -xf -
fi
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' --ignore-working-copy op restore --quiet -- "$OP_ID"
"$JJ_BIN" --config 'user.name="Exo"' --config 'user.email="exo@portia.local"' workspace update-stale --quiet >/dev/null 2>&1 || true
"#;
        let sync_out = std::process::Command::new("sh")
            .args(["-c", sync_script, "exo-jj-restore", &op_id])
            .current_dir(dest_workspace)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!("failed syncing restored jj op_head: {e}"),
            })?;
        if !sync_out.status.success() {
            return Err(GymFinalizerError::ReplayArchiveFailed {
                path: dest_workspace.display().to_string(),
                detail: format!(
                    "jj op restore {op_id} failed: {}",
                    String::from_utf8_lossy(&sync_out.stderr).trim()
                ),
            });
        }
    }
    Ok(())
}

async fn run_tier2_docker_exec_salvage(
    container_id: &str,
    workdir: &str,
    base_git_rev: &str,
) -> Result<Vec<u8>, GymFinalizerError> {
    let script = r#"
set -eu
BASE_REV="$1"
git config --global --add safe.directory "$PWD" >/dev/null 2>&1 || true
git add -N . >/dev/null 2>&1 || true
if [ -n "$BASE_REV" ]; then
  git diff --binary "$BASE_REV"
else
  git diff --binary HEAD
fi
"#;
    let fut = Command::new("docker")
        .args([
            "exec",
            "-w",
            workdir,
            container_id,
            "sh",
            "-c",
            script,
            "exo-salvage",
            base_git_rev,
        ])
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
                detail: format!("failed spawning `docker exec` salvage: {err}"),
            });
        }
        Err(_) => {
            return Err(GymFinalizerError::PatchExportFailed {
                container_id: container_id.to_string(),
                detail: format!(
                    "`docker exec` salvage timed out after {}s",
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
                "`docker exec` salvage exited with {:?}: {}",
                out.status.code(),
                stderr_txt.trim()
            ),
        });
    }
    Ok(out.stdout)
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
        // Treat "No such container" as already removed cleanly.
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
    let parent = patch_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent).map_err(|e| GymFinalizerError::PatchExportFailed {
            container_id: container_id.to_string(),
            detail: format!("create_dir_all({}): {e}", parent.display()),
        })?;
    }
    std::fs::write(patch_path, content).map_err(|e| GymFinalizerError::PatchExportFailed {
        container_id: container_id.to_string(),
        detail: format!("write({}): {e}", patch_path.display()),
    })
}

/// Episode container lifecycle & timeout-proof `model.patch` finalizer (`ADR-04`).
///
/// Tier 1 runs `jj git export` via `sandbox` when attached, before Tier 2 `docker exec -w <workdir> git diff`
/// salvage; `Drop` runs a synchronous OS-thread `docker rm -f -v` salvage if `finalize_shielded` was not
/// awaited prior to unwinding. Cached Docker images are **never** removed (`0` `docker rmi`).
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

    /// Export `model.patch` inside a detached `tokio::spawn` task shielded from an expired episode
    /// `CancellationToken`, then run `docker rm -f -v <container_id>` (`ADR-04`).
    pub async fn finalize_shielded(mut self) -> Result<FinalizedPatchReceipt, GymFinalizerError> {
        self.disarmed = true;
        let task_id = std::mem::take(&mut self.task_id);
        let container_id = std::mem::take(&mut self.container_id);
        let workdir = std::mem::take(&mut self.workdir);
        let base_git_rev = std::mem::take(&mut self.base_git_rev);
        let patch_output_path = std::mem::take(&mut self.patch_output_path);
        let local_workspace_root = self.local_workspace_root.take();
        let sandbox = self.sandbox.take();

        let container_id_backstop = container_id.clone();
        let join_res = tokio::spawn(async move {
            let mut tier1_err: Option<String> = None;
            let mut salvaged_via_fallback = false;
            let mut exported_patch: Option<Vec<u8>> = None;
            let archive_target = patch_output_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(JJ_REPLAY_ARCHIVE_FILENAME);

            let jj_replay_archive_path = if let Some(ref local_ws) = local_workspace_root {
                archive_local_jj_replay(local_ws, &archive_target).ok()
            } else if !container_id.trim().is_empty() {
                stream_docker_jj_replay_archive(&container_id, &workdir, &archive_target)
                    .await
                    .ok()
                    .flatten()
            } else {
                let candidate_ws = Path::new(&workdir);
                if candidate_ws.join(".jj").is_dir() {
                    archive_local_jj_replay(candidate_ws, &archive_target).ok()
                } else {
                    None
                }
            };

            if let Some(ref sb) = sandbox {
                match tokio::time::timeout(
                    TIER1_PATCH_EXPORT_TIMEOUT,
                    sb.extract_git_patch_against_base(),
                )
                .await
                {
                    Ok(Ok(patch)) => {
                        exported_patch = Some(patch.into_bytes());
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
                let _ = tokio::time::timeout(GUEST_SHUTDOWN_TIMEOUT, sb.port().shutdown()).await;
            }
            drop(sandbox);

            if exported_patch.is_none() {
                if let Some(ref local_ws) = local_workspace_root {
                    let out = std::process::Command::new("git")
                        .args(["diff", "--binary", &base_git_rev])
                        .current_dir(local_ws)
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .output();
                    if let Ok(o) = out {
                        if o.status.success() {
                            salvaged_via_fallback = true;
                            exported_patch = Some(o.stdout);
                        }
                    }
                }
            }

            if exported_patch.is_none() {
                match run_tier2_docker_exec_salvage(&container_id, &workdir, &base_git_rev).await {
                    Ok(patch_bytes) => {
                        salvaged_via_fallback = true;
                        exported_patch = Some(patch_bytes);
                    }
                    Err(tier2_err) => {
                        if !container_id.trim().is_empty() {
                            let _ = remove_container_strict(&container_id).await;
                        }
                        return Err(match tier1_err {
                            Some(t1) => GymFinalizerError::PatchExportFailed {
                                container_id,
                                detail: format!("tier1={t1}; tier2={tier2_err}"),
                            },
                            None => tier2_err,
                        });
                    }
                }
            }

            let patch_bytes = exported_patch.unwrap_or_default();
            if let Err(write_err) = write_patch_atomic(&container_id, &patch_output_path, &patch_bytes)
            {
                if !container_id.trim().is_empty() {
                    let _ = remove_container_strict(&container_id).await;
                }
                return Err(write_err);
            }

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
        if !self.disarmed && !self.container_id.trim().is_empty() {
            let cid = self.container_id.clone();
            let workdir = self.workdir.clone();
            let base_rev = self.base_git_rev.clone();
            let patch_out = self.patch_output_path.clone();

            // Spawn a synchronous OS thread so salvage + `docker rm -f -v` executes safely even
            // during async-task cancellation or stack unwinding (`0` `docker rmi`, `ADR-04`).
            let handle = std::thread::spawn(move || {
                if !patch_out.as_os_str().is_empty() && !patch_out.exists() {
                    let script = r#"
git config --global --add safe.directory "$PWD" >/dev/null 2>&1 || true
git add -N . >/dev/null 2>&1 || true
if [ -n "$1" ]; then git diff --binary "$1"; else git diff --binary HEAD; fi
"#;
                    if let Ok(out) = std::process::Command::new("docker")
                        .args(["exec", "-w", &workdir, &cid, "sh", "-c", script, "exo-drop", &base_rev])
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .output()
                    {
                        if out.status.success() {
                            if let Some(parent) = patch_out.parent().filter(|p| !p.as_os_str().is_empty()) {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            let _ = std::fs::write(&patch_out, &out.stdout);
                        }
                    }
                }
                let _ = std::process::Command::new("docker")
                    .args(["rm", "-f", "-v", &cid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            });
            let _ = handle.join();
        }
    }
}
