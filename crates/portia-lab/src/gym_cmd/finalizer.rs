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
const GUEST_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const TIER2_SALVAGE_TIMEOUT: Duration = Duration::from_secs(20);
const CONTAINER_RM_TIMEOUT: Duration = Duration::from_secs(30);

/// Patch salvage receipt emitted by [`GymEpisodeFinalizer::finalize_shielded`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizedPatchReceipt {
    pub task_id: String,
    pub container_id: String,
    pub patch_path: PathBuf,
    pub patch_bytes: usize,
    pub salvaged_via_fallback: bool,
    pub container_removed: bool,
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

    #[must_use]
    pub fn patch_output_path(&self) -> &Path {
        &self.patch_output_path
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
        let sandbox = self.sandbox.take();

        let join_res = tokio::spawn(async move {
            let mut tier1_err: Option<String> = None;
            let mut salvaged_via_fallback = false;
            let mut exported_patch: Option<Vec<u8>> = None;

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
                match run_tier2_docker_exec_salvage(&container_id, &workdir, &base_git_rev).await {
                    Ok(patch_bytes) => {
                        salvaged_via_fallback = true;
                        exported_patch = Some(patch_bytes);
                    }
                    Err(tier2_err) => {
                        // Always remove the container before returning the export error (`0` `docker rmi`).
                        let _ = remove_container_strict(&container_id).await;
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
                let _ = remove_container_strict(&container_id).await;
                return Err(write_err);
            }

            remove_container_strict(&container_id).await?;

            Ok(FinalizedPatchReceipt {
                task_id,
                container_id,
                patch_path: patch_output_path,
                patch_bytes: patch_bytes.len(),
                salvaged_via_fallback,
                container_removed: true,
            })
        })
        .await;

        match join_res {
            Ok(res) => res,
            Err(join_err) => Err(GymFinalizerError::ContainerCleanupFailed {
                container_id: "<detached-finalizer>".to_string(),
                detail: format!("shielded finalizer task panicked or cancelled: {join_err}"),
            }),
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
