//! Shielded two-tier `GymEpisodeFinalizer` guaranteeing non-empty `model.patch` salvage on
//! timeout/unwind and strict `docker rm -f -v` container cleanup (`0` `docker rmi`, `ADR-04`).

use super::error::GymFinalizerError;
use portia_exo::{ContainerGuestClient, JjSandbox};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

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
    pub fn patch_output_path(&self) -> &std::path::Path {
        &self.patch_output_path
    }

    /// Export `model.patch` inside a detached `tokio::spawn` task shielded from an expired episode
    /// `CancellationToken`, then run `docker rm -f -v <container_id>` (`ADR-04`).
    pub async fn finalize_shielded(mut self) -> Result<FinalizedPatchReceipt, GymFinalizerError> {
        self.disarmed = true;
        todo!("@scaffold: Station 3")
    }
}

impl Drop for GymEpisodeFinalizer {
    fn drop(&mut self) {
        if !self.disarmed {
            // Station 3 implements synchronous OS-thread salvage + `docker rm -f -v`.
        }
    }
}
