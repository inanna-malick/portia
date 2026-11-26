//! Parametric colocated `jj` workspace sandbox (`JjSandbox<P: GuestExecPort>`) backed by
//! in-process pure-Rust [`VcsGuestOp`] (`jj-lib` + `gix` + `similar` + `walkdir`), enforcing
//! `snapshot.auto-track = "none()"`, out-of-tree `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` child
//! workspaces, PEP 660 `sitecustomize.py` redirects, actor-local `Rewind` + monotonic
//! `rewind_floor`, descendant auto-rebase, octopus merges, and Git `HEAD` finalization
//! (`ADR-02`, `ADR-04`, `ADR-07`, `ADR-09`).

use super::guest_exec::exo_control_root_for_repo;
use super::guest_protocol::{
    GuestExecPort, GuestOp, GuestOpReply, GuestPythonReplRequest, VcsChildRebaseSpec, VcsGuestOp,
    VcsGuestReply,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    ActorId, CheckpointId, NonEmptyVec, OwnedPathSet, TurnId, WorkspaceLease, WorkspaceRelPath,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DEFAULT_VERIFY_TIMEOUT_MS: u64 = 1_800_000;
const VERIFY_SPILL_LIMIT_BYTES: usize = 32 * 1024;

/// Root Git tree object ID, independent of the jj change, commit and operation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GitTreeSha(pub(super) String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifiedCheckKind {
    Configured,
    Pytest,
    Unittest,
    CargoTest,
    GoTest,
    NpmTest,
}

impl VerifiedCheckKind {
    fn from_argv(
        argv: &NonEmptyVec<String>,
        configured: Option<&NonEmptyVec<String>>,
    ) -> Option<Self> {
        let (program, args) = argv.as_slice().split_first()?;
        const NON_EXECUTING_FLAGS: &[&str] = &[
            "--version", "-V", "--help", "-h", "--collect-only", "--collectonly", "--co",
            "--no-run", "--dry-run", "--list", "-list", "--fixtures", "--fixtures-per-test",
            "--markers", "--setup-plan", "--setup-only", "--if-present",
        ];
        if args.iter().any(|arg| {
            let flag = arg.split_once('=').map_or(arg.as_str(), |(name, _)| name);
            NON_EXECUTING_FLAGS.contains(&flag)
        }) {
            return None;
        }
        let configured_check = (configured == Some(argv)).then_some(Self::Configured);
        match (program.as_str(), args) {
            ("pytest", _) => Some(Self::Pytest),
            ("python" | "python3", [flag, module, ..]) if flag == "-m" => match module.as_str() {
                "pytest" => Some(Self::Pytest),
                "unittest" => Some(Self::Unittest),
                _ => configured_check,
            },
            ("cargo", [cmd, ..]) if cmd == "test" => Some(Self::CargoTest),
            ("go", [cmd, rest @ ..]) if cmd == "test" => {
                (!rest.iter().any(|a| matches!(a.as_str(), "-c" | "-n"))).then_some(Self::GoTest)
            }
            ("npm", [cmd, ..]) if cmd == "test" => Some(Self::NpmTest),
            _ => configured_check,
        }
    }

    /// Some standard runners exit zero for an empty selection. Require their native run
    /// summary before sealing. Each stream may contain summaries for multiple suites.
    fn has_execution_evidence(self, stdout: &str, stderr: &str) -> bool {
        let mut lines = stdout.lines().chain(stderr.lines());
        match self {
            Self::Unittest => lines.any(|line| {
                let mut words = line.split_whitespace();
                words.next() == Some("Ran")
                    && words
                        .next()
                        .and_then(|n| n.parse::<usize>().ok())
                        .is_some_and(|n| n > 0)
                    && matches!(words.next(), Some("test" | "tests"))
                    && words.next() == Some("in")
            }),
            Self::CargoTest => lines.any(|line| {
                line.strip_prefix("test result: ok. ")
                    .and_then(|s| s.split_once(" passed;"))
                    .and_then(|(n, _)| n.parse::<usize>().ok())
                    .is_some_and(|n| n > 0)
            }),
            Self::GoTest => lines.any(|line| {
                if line.starts_with('{') {
                    return serde_json::from_str::<serde_json::Value>(line)
                        .is_ok_and(|event| event["Action"] == "pass" && event["Test"].is_string());
                }
                line.split_whitespace().next() == Some("ok") && !line.ends_with("[no tests to run]")
            }),
            // pytest uses a distinct failure status for an empty test selection. A configured
            // check or an npm test script defines its own success status.
            Self::Pytest | Self::Configured | Self::NpmTest => true,
        }
    }
}

/// A completed direct-argv check bound to the exact tree on which it executed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReceipt {
    pub candidate_tree_digest: GitTreeSha,
    pub recognized_check: VerifiedCheckKind,
    pub argv: NonEmptyVec<String>,
    pub exit_code: i32,
    pub duration_ms: u64,
    pub stdout_preview: String,
    pub stderr_preview: String,
}

impl VerificationReceipt {
    fn matches(&self, digest: &TrackedTreeDigest) -> bool {
        self.exit_code == 0
            && digest.non_empty_vs_base
            && digest.git_tree_sha.as_ref() == Some(&self.candidate_tree_digest)
    }
}

/// Deterministic digest of tracked/non-ignored `jj` workspace files relative to comparison base (`ADR-07`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrackedTreeDigest {
    pub jj_change_id: String,
    pub jj_commit_id: String,
    pub jj_op_id: String,
    pub non_empty_vs_base: bool,
    pub diff_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_tree_sha: Option<GitTreeSha>,
}

/// Verified checkpoint entry stored in [`JjSandbox`]'s per-actor turn ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedCheckpoint {
    pub id: CheckpointId,
    pub message: String,
    #[serde(default)]
    pub sealed_commit_id: String,
    pub tree_digest: TrackedTreeDigest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<VerificationReceipt>,
}

impl SealedCheckpoint {
    #[must_use]
    pub fn verifies_current_tree(&self) -> bool {
        self.verification
            .as_ref()
            .is_some_and(|receipt| receipt.matches(&self.tree_digest))
    }
}

/// Receipt returned by [`JjSandbox::spawn_child_workspace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpawnedChildWorkspace {
    pub child_actor: ActorId,
    pub workspace_rel_dir: String,
    pub scaffold_commit_id: String,
    pub child_wc_commit_id: String,
    pub jj_op_id: String,
    pub wired_env: BTreeMap<String, String>,
}

/// Per-child rebase status returned by [`JjSandbox::rebase_children_onto_updated_scaffold`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildRebaseOutcome {
    pub child_actor: ActorId,
    pub new_commit_id: String,
    pub jj_op_id: String,
    pub has_conflicts: bool,
    pub conflicted_paths: Vec<WorkspaceRelPath>,
}

/// Octopus merge receipt returned by [`JjSandbox::octo_merge_children`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OctoMergeOutcome {
    pub parent_actor: ActorId,
    pub merge_commit_id: String,
    pub pre_merge_op_id: String,
    pub post_merge_op_id: String,
    pub has_conflicts: bool,
    pub conflicted_paths: Vec<WorkspaceRelPath>,
}

/// Serializable actor workspace entry persisted inside [`PersistedSandboxState`] across warm pauses (`R-2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedActorWorkspaceEntry {
    pub rel_dir: String,
    pub lease: WorkspaceLease,
    pub comparison_base_rev: String,
    pub scaffold_commit_id: String,
    pub rewind_floor: TurnId,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub wired_env: BTreeMap<String, String>,
}

/// Serializable `JjSandbox` actor-workspace & per-actor checkpoint metadata persisted across warm pauses (`R-2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedSandboxState {
    pub base_git_rev: String,
    #[serde(default)]
    pub preserve_root_target_dir: bool,
    #[serde(default = "ActorId::root")]
    pub active_actor: ActorId,
    #[serde(default)]
    pub actors: BTreeMap<ActorId, PersistedActorWorkspaceEntry>,
    #[serde(default)]
    pub checkpoints_by_actor: BTreeMap<ActorId, BTreeMap<TurnId, SealedCheckpoint>>,
}

impl Default for PersistedSandboxState {
    fn default() -> Self {
        Self {
            base_git_rev: String::new(),
            preserve_root_target_dir: false,
            active_actor: ActorId::root(),
            actors: BTreeMap::new(),
            checkpoints_by_actor: BTreeMap::new(),
        }
    }
}

type ActorWorkspaceEntry = PersistedActorWorkspaceEntry;

/// Parametric colocated `jj` repository controller over any [`GuestExecPort`] (`ADR-07`, `ADR-09`).
#[derive(Debug)]
pub struct JjSandbox<P: GuestExecPort> {
    port: P,
    configured_verification_argv: Option<NonEmptyVec<String>>,
    base_git_rev: String,
    preserve_root_target_dir: bool,
    active_actor: ActorId,
    lease: WorkspaceLease,
    checkpoints: BTreeMap<TurnId, SealedCheckpoint>,
    actors: BTreeMap<ActorId, ActorWorkspaceEntry>,
    checkpoints_by_actor: BTreeMap<ActorId, BTreeMap<TurnId, SealedCheckpoint>>,
}

pub(super) fn default_vcs_env() -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert("JJ_USER".to_string(), "Exo".to_string());
    env.insert("JJ_EMAIL".to_string(), "exo@portia.local".to_string());
    env.insert("GIT_AUTHOR_NAME".to_string(), "Exo".to_string());
    env.insert("GIT_AUTHOR_EMAIL".to_string(), "exo@portia.local".to_string());
    env.insert("GIT_COMMITTER_NAME".to_string(), "Exo".to_string());
    env.insert(
        "GIT_COMMITTER_EMAIL".to_string(),
        "exo@portia.local".to_string(),
    );
    env.insert("GIT_CONFIG_COUNT".to_string(), "1".to_string());
    env.insert("GIT_CONFIG_KEY_0".to_string(), "safe.directory".to_string());
    env.insert("GIT_CONFIG_VALUE_0".to_string(), "*".to_string());
    env
}

fn build_actor_workspace_env_with_target(
    repo_root: &Path,
    ws_dir: &str,
    preserve_repo_target: bool,
) -> BTreeMap<String, String> {
    let repo_abs = repo_root.to_path_buf();
    let trimmed_ws = ws_dir.trim();
    let ws_abs = if trimmed_ws.is_empty() || trimmed_ws == "." {
        repo_abs.clone()
    } else if Path::new(trimmed_ws).is_absolute() {
        PathBuf::from(trimmed_ws)
    } else {
        repo_abs.join(trimmed_ws)
    };
    let repo_str = repo_abs.display().to_string();
    let ws_str = ws_abs.display().to_string();
    let ctl_root = exo_control_root_for_repo(&repo_abs);

    let slug = if ws_abs == repo_abs {
        "root".to_string()
    } else {
        ws_abs
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "root".to_string())
    };
    let shim_dir = ctl_root.join("py_shim").join(&slug);
    let tmp_dir = ctl_root.join("tmp").join(&slug);
    let spill_dir = ctl_root.join("spill").join(&slug);

    let mut prepend_parts = vec![
        "/opt/exo/bin".to_string(),
        format!("{ws_str}/node_modules/.bin"),
    ];
    if ws_str != repo_str {
        prepend_parts.push(format!("{repo_str}/node_modules/.bin"));
    }

    // Never inject `<ws>/src` unconditionally onto `PYTHONPATH` (avoids shadowing stdlib `types.py`);
    // `shim_dir/sitecustomize.py` redirects PEP 660 editable finders from `repo_str` -> `ws_str`.
    let py_path = format!("{}:{ws_str}", shim_dir.display());
    let cargo_target = if ws_abs == repo_abs && preserve_repo_target {
        repo_abs.join("target").display().to_string()
    } else {
        ctl_root.join("cargo_target").display().to_string()
    };

    let mut env = default_vcs_env();
    env.insert("EXO_PATH_PREPEND".to_string(), prepend_parts.join(":"));
    env.insert("PYTHONPATH".to_string(), py_path);
    env.insert("PYTHONSAFEPATH".to_string(), "1".to_string());
    env.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());
    env.insert("EXO_PRIMARY_REPO_ROOT".to_string(), repo_str);
    env.insert("EXO_ACTOR_WS_ROOT".to_string(), ws_str);
    env.insert(
        "EXO_PY_SHIM_DIR".to_string(),
        shim_dir.display().to_string(),
    );
    env.insert("TMPDIR".to_string(), tmp_dir.display().to_string());
    env.insert("EXO_SPILL_DIR".to_string(), spill_dir.display().to_string());
    env.insert("CARGO_TARGET_DIR".to_string(), cargo_target);
    env.insert("CUDA_VISIBLE_DEVICES".to_string(), String::new());
    env
}

/// Build actor workspace environment (`EXO_PATH_PREPEND` with `/opt/exo/bin` + guest
/// `node_modules/.bin`, per-actor `TMPDIR`/`EXO_SPILL_DIR` under `/tmp/exo_ctl/<hash16>/`,
/// PEP 660 `PYTHONPATH=<py_shim>:<ws>` with `0` `<ws>/src` stdlib shadowing, preserved root
/// `<repo>/target` when present, and `CUDA_VISIBLE_DEVICES=""`).
#[must_use]
pub fn build_actor_workspace_env(repo_root: &Path, ws_rel_dir: &str) -> BTreeMap<String, String> {
    let preserve_target = (ws_rel_dir.trim().is_empty() || ws_rel_dir.trim() == ".")
        && repo_root.join("target").is_dir();
    build_actor_workspace_env_with_target(repo_root, ws_rel_dir, preserve_target)
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let half = (max_chars / 2).max(32);
    let head: String = trimmed.chars().take(half).collect();
    let total = trimmed.chars().count();
    let tail: String = trimmed.chars().skip(total.saturating_sub(half)).collect();
    format!("{head}\n...[truncated]...\n{tail}")
}

fn unexpected_vcs_reply(op_name: &'static str, reply: &VcsGuestReply) -> HarnessInternalError {
    HarnessInternalError::JjFailure {
        op: Cow::Borrowed(op_name),
        detail: format!("unexpected VcsGuestReply for `{op_name}`: {reply:?}"),
    }
}

impl<P: GuestExecPort> JjSandbox<P> {
    fn control_root(&self) -> PathBuf {
        exo_control_root_for_repo(self.port.workspace_root())
    }

    fn child_workspace_abs_dir(&self, actor_id: &ActorId) -> String {
        self.control_root()
            .join("ws")
            .join(actor_id.to_workspace_slug())
            .display()
            .to_string()
    }

    async fn dispatch_vcs_op(
        &self,
        op_name: &'static str,
        vcs_op: VcsGuestOp,
    ) -> Result<VcsGuestReply, HarnessInternalError> {
        let reply = self.port.exec_guest_op(GuestOp::Vcs(vcs_op)).await?;
        match reply {
            GuestOpReply::Vcs(VcsGuestReply::Error { op, detail }) => {
                Err(HarnessInternalError::JjFailure {
                    op: Cow::Owned(op),
                    detail,
                })
            }
            GuestOpReply::Vcs(vcs_reply) => Ok(vcs_reply),
            GuestOpReply::OsError {
                op,
                errno,
                path,
                message,
            } => Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            }),
            other @ (GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::CommandDone(_)
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::ModelError(_)) => Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed(op_name),
                detail: format!("unexpected guest reply for `{op_name}`: {other:?}"),
            }),
        }
    }

    async fn dispatch_vcs_unit(
        &self,
        op_name: &'static str,
        vcs_op: VcsGuestOp,
    ) -> Result<(), HarnessInternalError> {
        match self.dispatch_vcs_op(op_name, vcs_op).await? {
            VcsGuestReply::Unit => Ok(()),
            other @ (VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(op_name, &other)),
        }
    }

    /// Initialize or attach a colocated `jj` repository at `port.workspace_root()`,
    /// enforcing `snapshot.auto-track = "none()"` + `snapshot.max-new-file-size = "64MiB"` and
    /// anchored `.git/info/exclude` entries (`ADR-07`).
    pub async fn init_or_attach(
        port: P,
        lease: WorkspaceLease,
    ) -> Result<Self, HarnessInternalError> {
        Self::init_or_attach_with_base(port, lease, None).await
    }

    /// Initialize or attach a colocated `jj` repository, optionally anchoring
    /// `base_git_rev` to `explicit_base_git_rev` even when container `HEAD` has build-time commits.
    pub async fn init_or_attach_with_base(
        port: P,
        lease: WorkspaceLease,
        explicit_base_git_rev: Option<&str>,
    ) -> Result<Self, HarnessInternalError> {
        let initial_actor = lease.actor_id.clone();
        let sandbox_probe = Self {
            configured_verification_argv: None,
            port,
            base_git_rev: String::new(),
            preserve_root_target_dir: false,
            active_actor: initial_actor,
            lease,
            checkpoints: BTreeMap::new(),
            actors: BTreeMap::new(),
            checkpoints_by_actor: BTreeMap::new(),
        };

        let explicit_base = explicit_base_git_rev
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let bookmark = sandbox_probe.lease.actor_id.to_jj_bookmark();
        let root_slug = sandbox_probe.lease.actor_id.to_workspace_slug();

        let vcs_reply = sandbox_probe
            .dispatch_vcs_op(
                "init_or_attach",
                VcsGuestOp::InitOrAttach {
                    bookmark,
                    explicit_base_git_rev: explicit_base,
                    root_slug,
                },
            )
            .await?;

        let (base_git_rev, preserve_root_target_dir) = match vcs_reply {
            VcsGuestReply::Initialized {
                base_git_rev,
                preserve_root_target_dir,
            } => (base_git_rev, preserve_root_target_dir),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply("init_or_attach", &other));
            }
        };

        if base_git_rev.is_empty() || !base_git_rev.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("init_or_attach"),
                detail: format!("invalid base_git_rev {base_git_rev:?}"),
            });
        }

        let root_env = build_actor_workspace_env_with_target(
            sandbox_probe.port.workspace_root(),
            ".",
            preserve_root_target_dir,
        );
        let active_actor = sandbox_probe.lease.actor_id.clone();
        let mut actors = BTreeMap::new();
        actors.insert(
            active_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ".".to_string(),
                lease: sandbox_probe.lease.clone(),
                comparison_base_rev: base_git_rev.clone(),
                scaffold_commit_id: base_git_rev.clone(),
                rewind_floor: TurnId(0),
                wired_env: root_env.clone(),
            },
        );
        if active_actor != ActorId::root() {
            actors.insert(
                ActorId::root(),
                ActorWorkspaceEntry {
                    rel_dir: ".".to_string(),
                    lease: WorkspaceLease::default(),
                    comparison_base_rev: base_git_rev.clone(),
                    scaffold_commit_id: base_git_rev.clone(),
                    rewind_floor: TurnId(0),
                    wired_env: root_env,
                },
            );
        }

        Ok(Self {
            port: sandbox_probe.port,
            configured_verification_argv: None,
            base_git_rev,
            preserve_root_target_dir,
            active_actor,
            lease: sandbox_probe.lease,
            checkpoints: BTreeMap::new(),
            actors,
            checkpoints_by_actor: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn port(&self) -> &P {
        &self.port
    }

    #[must_use]
    pub fn into_port(self) -> P {
        self.port
    }

    /// Authorize the host's exact direct-argv check in addition to standard test runners.
    pub fn set_configured_verification_argv(&mut self, argv: Option<NonEmptyVec<String>>) {
        self.configured_verification_argv = argv;
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        &self.base_git_rev
    }

    #[must_use]
    pub fn active_actor(&self) -> &ActorId {
        &self.active_actor
    }

    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    #[must_use]
    pub fn active_rel_dir(&self) -> &str {
        self.actors
            .get(&self.active_actor)
            .map_or(".", |entry| entry.rel_dir.as_str())
    }

    #[must_use]
    pub fn active_wired_env(&self) -> BTreeMap<String, String> {
        self.actors
            .get(&self.active_actor)
            .map_or_else(default_vcs_env, |entry| entry.wired_env.clone())
    }

    #[must_use]
    pub fn active_comparison_base_rev(&self) -> &str {
        self.actors
            .get(&self.active_actor)
            .map_or(self.base_git_rev.as_str(), |entry| {
                entry.comparison_base_rev.as_str()
            })
    }

    #[must_use]
    pub fn lease(&self) -> &WorkspaceLease {
        &self.lease
    }

    #[must_use]
    pub fn checkpoints(&self) -> &BTreeMap<TurnId, SealedCheckpoint> {
        &self.checkpoints
    }

    /// Whether this actor has sealed a successful check for the exact current tree.
    pub fn has_verification_for(&self, digest: &TrackedTreeDigest) -> bool {
        self.verified_receipt_for(digest).is_some()
    }

    fn verified_receipt_for(&self, digest: &TrackedTreeDigest) -> Option<&VerificationReceipt> {
        self.checkpoints
            .values()
            .filter(|checkpoint| checkpoint.verifies_current_tree())
            .filter_map(|checkpoint| checkpoint.verification.as_ref())
            .find(|receipt| receipt.matches(digest))
    }

    /// Restore persisted per-turn [`SealedCheckpoint`] entries onto the active actor workspace.
    pub fn restore_checkpoints(&mut self, checkpoints: BTreeMap<TurnId, SealedCheckpoint>) {
        self.checkpoints = checkpoints.clone();
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), checkpoints);
    }

    /// Snapshot all per-actor workspace metadata and sealed checkpoints for warm `FlightSession` persistence (`R-2`).
    #[must_use]
    pub fn export_persisted_state(&self) -> PersistedSandboxState {
        let mut actors = self.actors.clone();
        if let Some(entry) = actors.get_mut(&self.active_actor) {
            entry.lease = self.lease.clone();
        }
        let mut checkpoints_by_actor = self.checkpoints_by_actor.clone();
        checkpoints_by_actor.insert(self.active_actor.clone(), self.checkpoints.clone());
        PersistedSandboxState {
            base_git_rev: self.base_git_rev.clone(),
            preserve_root_target_dir: self.preserve_root_target_dir,
            active_actor: self.active_actor.clone(),
            actors,
            checkpoints_by_actor,
        }
    }

    /// Rehydrate all persisted child/root actor workspace entries and per-actor checkpoints (`R-2`).
    pub fn restore_persisted_state(&mut self, persisted: PersistedSandboxState) {
        if !persisted.base_git_rev.trim().is_empty() {
            self.base_git_rev = persisted.base_git_rev;
        }
        self.preserve_root_target_dir = persisted.preserve_root_target_dir;
        let repo_root = self.port.workspace_root().to_path_buf();
        for (actor_id, mut entry) in persisted.actors {
            if entry.wired_env.is_empty() {
                let preserve_target = (entry.rel_dir.trim().is_empty()
                    || entry.rel_dir.trim() == ".")
                    && self.preserve_root_target_dir;
                entry.wired_env =
                    build_actor_workspace_env_with_target(&repo_root, &entry.rel_dir, preserve_target);
            }
            self.actors.insert(actor_id, entry);
        }
        for (actor_id, ckpts) in persisted.checkpoints_by_actor {
            self.checkpoints_by_actor.insert(actor_id, ckpts);
        }
        let target_actor = if self.actors.contains_key(&persisted.active_actor) {
            persisted.active_actor
        } else {
            ActorId::root()
        };
        if let Some(active_entry) = self.actors.get(&target_actor).cloned() {
            self.active_actor = target_actor.clone();
            self.lease = active_entry.lease;
            self.checkpoints = self
                .checkpoints_by_actor
                .get(&target_actor)
                .cloned()
                .unwrap_or_default();
        }
    }

    /// Return the monotonic `rewind_floor` for `actor_id` (`TurnId(0)` initially; advances across
    /// inbound `MsgSubagent` directives and active `Fork`s so an actor cannot rewind past supervisor
    /// feedback or fork boundaries, `RC-2`).
    #[must_use]
    pub fn actor_rewind_floor(&self, actor_id: &ActorId) -> TurnId {
        self.actors
            .get(actor_id)
            .map_or(TurnId(0), |entry| entry.rewind_floor)
    }

    /// Monotonically raise `actor_id`'s `rewind_floor` to at least `min_turn` (`RC-2`).
    pub fn advance_actor_rewind_floor(&mut self, actor_id: &ActorId, min_turn: TurnId) {
        if let Some(entry) = self.actors.get_mut(actor_id) {
            if min_turn > entry.rewind_floor {
                entry.rewind_floor = min_turn;
            }
        }
    }

    /// Count sealed checkpoints in the active workspace at or above its monotonic `rewind_floor`.
    #[must_use]
    pub fn rewindable_checkpoints_count(&self) -> u32 {
        let floor = self.actor_rewind_floor(&self.active_actor);
        let eligible = self
            .checkpoints
            .keys()
            .filter(|&&turn| turn >= floor)
            .count();
        u32::try_from(eligible).unwrap_or(u32::MAX)
    }

    /// Execute `op` scoped to the currently active actor's workspace directory (`"."` for `root`,
    /// `/tmp/exo_ctl/<hash16>/ws/<slug>` for spawned child workspaces).
    pub async fn exec_active_guest_op(
        &self,
        op: GuestOp,
    ) -> Result<GuestOpReply, HarnessInternalError> {
        let dir = self.active_rel_dir();
        if dir == "." || dir.trim().is_empty() {
            self.port.exec_guest_op(op).await
        } else {
            self.port
                .exec_guest_op(GuestOp::Scoped {
                    cwd: dir.to_string(),
                    op: Box::new(op),
                })
                .await
        }
    }

    fn flush_active_actor_state(&mut self) {
        if let Some(entry) = self.actors.get_mut(&self.active_actor) {
            entry.lease = self.lease.clone();
        }
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
    }

    /// Switch active actor context (`lease`, `checkpoints`, `rel_dir`, `wired_env`) in `O(1)`.
    pub fn select_actor(&mut self, actor_id: &ActorId) -> Result<(), HarnessInternalError> {
        if &self.active_actor == actor_id {
            return Ok(());
        }
        let Some(target_entry) = self.actors.get(actor_id).cloned() else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("select_actor"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        self.flush_active_actor_state();
        self.active_actor = actor_id.clone();
        self.lease = target_entry.lease;
        self.checkpoints = self
            .checkpoints_by_actor
            .get(actor_id)
            .cloned()
            .unwrap_or_default();
        Ok(())
    }

    /// Update an actor's [`WorkspaceLease`] (e.g. `MsgSubagent` `grant_paths` lease widening).
    pub fn set_actor_lease(
        &mut self,
        actor_id: &ActorId,
        new_lease: WorkspaceLease,
    ) -> Result<(), HarnessInternalError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("set_actor_lease"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        entry.lease = new_lease.clone();
        if &self.active_actor == actor_id {
            self.lease = new_lease;
        }
        Ok(())
    }

    /// Override an actor's diff comparison base (e.g. `base_git_rev` for `Reviewer` branches).
    pub fn set_actor_comparison_base(
        &mut self,
        actor_id: &ActorId,
        comparison_base_rev: impl Into<String>,
    ) -> Result<(), HarnessInternalError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("set_actor_comparison_base"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        entry.comparison_base_rev = comparison_base_rev.into();
        Ok(())
    }

    /// Restore an actor's `scaffold_commit_id` (and optionally `comparison_base_rev`) after
    /// aborting a conflicted scaffold rebase.
    pub fn restore_actor_scaffold_rev(
        &mut self,
        actor_id: &ActorId,
        scaffold_rev: impl Into<String>,
        restore_comparison_base: bool,
    ) -> Result<(), HarnessInternalError> {
        let Some(entry) = self.actors.get_mut(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("restore_actor_scaffold_rev"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let rev = scaffold_rev.into();
        entry.scaffold_commit_id = rev.clone();
        if restore_comparison_base {
            entry.comparison_base_rev = rev;
        }
        Ok(())
    }

    #[must_use]
    pub fn actor_lease(&self, actor_id: &ActorId) -> Option<&WorkspaceLease> {
        if &self.active_actor == actor_id {
            Some(&self.lease)
        } else {
            self.actors.get(actor_id).map(|e| &e.lease)
        }
    }

    #[must_use]
    pub fn actor_rel_dir(&self, actor_id: &ActorId) -> Option<&str> {
        self.actors.get(actor_id).map(|e| e.rel_dir.as_str())
    }

    /// Explicitly track newly created source files (`Edit`) inside the active actor's workspace
    /// under `snapshot.auto-track = "none()"`.
    pub async fn track_workspace_paths(
        &self,
        paths: &[WorkspaceRelPath],
    ) -> Result<(), HarnessInternalError> {
        let filtered: Vec<WorkspaceRelPath> = paths
            .iter()
            .filter(|p| p.as_str() != ".")
            .cloned()
            .collect();
        if filtered.is_empty() {
            return Ok(());
        }
        self.dispatch_vcs_unit(
            "track_workspace_paths",
            VcsGuestOp::TrackWorkspacePaths {
                ws_dir: self.active_rel_dir().to_string(),
                paths: filtered,
            },
        )
        .await
    }

    /// List untracked regular files inside the active actor's workspace (pruning VCS metadata,
    /// `node_modules`, tool caches, and root `/target`, `/dist`, `/build`, while keeping nested
    /// source paths like `pkg/build/foo.rs` visible).
    pub async fn list_untracked_workspace_files(
        &self,
    ) -> Result<Vec<WorkspaceRelPath>, HarnessInternalError> {
        let reply = self
            .dispatch_vcs_op(
                "list_untracked_workspace_files",
                VcsGuestOp::ListUntrackedWorkspaceFiles {
                    ws_dir: self.active_rel_dir().to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Paths(paths) => Ok(paths),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("list_untracked_workspace_files", &other))
            }
        }
    }

    /// Delete specific untracked files inside the active actor's workspace (used when rolling back
    /// an `OutsideWorkspaceLease` or mutating `verify_cmd` violation).
    pub async fn remove_workspace_files(
        &self,
        paths: &[WorkspaceRelPath],
    ) -> Result<(), HarnessInternalError> {
        let filtered: Vec<WorkspaceRelPath> = paths
            .iter()
            .filter(|p| p.as_str() != ".")
            .cloned()
            .collect();
        if filtered.is_empty() {
            return Ok(());
        }
        self.dispatch_vcs_unit(
            "remove_workspace_files",
            VcsGuestOp::RemoveWorkspaceFiles {
                ws_dir: self.active_rel_dir().to_string(),
                paths: filtered,
            },
        )
        .await
    }

    /// Actor-locally restore the active actor's tracked working-copy tree to `commit_id` without
    /// touching any sibling workspace or global op-log.
    pub async fn restore_active_workspace_to_commit(
        &mut self,
        commit_id: &str,
    ) -> Result<(), HarnessInternalError> {
        let trimmed = commit_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("restore_active_workspace_to_commit"),
                detail: format!("invalid commit_id {commit_id:?}"),
            });
        }
        self.dispatch_vcs_unit(
            "restore_active_workspace_to_commit",
            VcsGuestOp::RestoreWorkspaceToCommit {
                ws_dir: self.active_rel_dir().to_string(),
                commit_id: trimmed.to_string(),
            },
        )
        .await
    }

    /// Snapshot working-copy changes in `actor_id`'s workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn actor_tracked_tree_digest(
        &self,
        actor_id: &ActorId,
    ) -> Result<TrackedTreeDigest, HarnessInternalError> {
        let Some(entry) = self.actors.get(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("actor_tracked_tree_digest"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        self.tracked_tree_digest_for_dir(&entry.comparison_base_rev, &entry.rel_dir)
            .await
    }

    /// Snapshot working-copy changes in the active actor's workspace and compute [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn tracked_tree_digest(&self) -> Result<TrackedTreeDigest, HarnessInternalError> {
        self.tracked_tree_digest_for_dir(self.active_comparison_base_rev(), self.active_rel_dir())
            .await
    }

    async fn tracked_tree_digest_for_dir(
        &self,
        comparison_base_rev: &str,
        ws_dir: &str,
    ) -> Result<TrackedTreeDigest, HarnessInternalError> {
        let reply = self
            .dispatch_vcs_op(
                "tracked_tree_digest",
                VcsGuestOp::TrackedTreeDigest {
                    ws_dir: ws_dir.to_string(),
                    comparison_base_rev: comparison_base_rev.to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::TreeDigest(digest) => Ok(*digest),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("tracked_tree_digest", &other))
            }
        }
    }

    /// Return tracked relative paths modified between `actor_id`'s `comparison_base_rev` and `@`.
    pub async fn changed_paths_vs_comparison_base(
        &self,
        actor_id: &ActorId,
    ) -> Result<Vec<WorkspaceRelPath>, HarnessInternalError> {
        let Some(entry) = self.actors.get(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("changed_paths_vs_comparison_base"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let reply = self
            .dispatch_vcs_op(
                "changed_paths_vs_comparison_base",
                VcsGuestOp::ChangedPathsVsBase {
                    ws_dir: entry.rel_dir.clone(),
                    comparison_base_rev: entry.comparison_base_rev.clone(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Paths(paths) => Ok(paths),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "changed_paths_vs_comparison_base",
                &other,
            )),
        }
    }

    /// Return tracked relative paths modified between `from_rev` and `to_rev` in pure Rust.
    pub async fn changed_paths_between_commits(
        &self,
        from_rev: &str,
        to_rev: &str,
    ) -> Result<Vec<WorkspaceRelPath>, HarnessInternalError> {
        if from_rev == to_rev {
            return Ok(Vec::new());
        }
        let reply = self
            .dispatch_vcs_op(
                "changed_paths_between_commits",
                VcsGuestOp::ChangedPathsBetweenCommits {
                    from_rev: from_rev.to_string(),
                    to_rev: to_rev.to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Paths(paths) => Ok(paths),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => Err(unexpected_vcs_reply(
                "changed_paths_between_commits",
                &other,
            )),
        }
    }

    /// Snapshot `actor_id`'s workspace and return its effective 40-char commit ID (`@-` when `@` is
    /// an empty undescribed single-parent cursor, else `@`).
    pub async fn actor_effective_commit(
        &self,
        actor_id: &ActorId,
    ) -> Result<String, HarnessInternalError> {
        let Some(ws_dir) = self.actor_rel_dir(actor_id) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("actor_effective_commit"),
                detail: format!("unknown actor workspace `{actor_id}`"),
            });
        };
        let reply = self
            .dispatch_vcs_op(
                "actor_effective_commit",
                VcsGuestOp::ActorEffectiveCommit {
                    ws_dir: ws_dir.to_string(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::CommitSha(sha) => {
                if sha.is_empty() || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(HarnessInternalError::JjFailure {
                        op: Cow::Borrowed("actor_effective_commit"),
                        detail: format!("invalid commit SHA {sha:?} for `{actor_id}`"),
                    });
                }
                Ok(sha)
            }
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("actor_effective_commit", &other))
            }
        }
    }

    /// Record an unsealed per-turn `jj` snapshot (`TurnId` -> `op_id` / `change_id`).
    pub async fn snapshot_checkpoint(
        &mut self,
        turn_id: TurnId,
    ) -> Result<CheckpointId, HarnessInternalError> {
        let digest = self.tracked_tree_digest().await?;
        Ok(CheckpointId {
            turn_id,
            jj_change_id: digest.jj_change_id,
            jj_op_id: digest.jj_op_id,
        })
    }

    /// Run `verify_cmd` inside the active actor's workspace; if exit code == `0`, seal a named
    /// `jj` checkpoint for `turn_id` (`0` global `jj op restore` on verify failure).
    pub async fn seal_checkpoint(
        &mut self,
        turn_id: TurnId,
        message: &str,
        verify_cmd: &NonEmptyVec<String>,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let Some(recognized_check) =
            VerifiedCheckKind::from_argv(verify_cmd, self.configured_verification_argv.as_ref())
        else {
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: None,
                output_preview: "verify_cmd must run a supported test runner or the configured check as direct argv".to_string(),
            }));
        };
        let digest_before = self.tracked_tree_digest().await?;
        let Some(candidate_tree) = digest_before
            .git_tree_sha
            .as_ref()
            .filter(|_| digest_before.non_empty_vs_base)
        else {
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: None,
                output_preview:
                    "verification requires a resolved tree with changes against the base"
                        .to_string(),
            }));
        };
        let untracked_before = self.list_untracked_workspace_files().await?;
        let slice = verify_cmd.as_slice();
        let verify_reply = self
            .exec_active_guest_op(GuestOp::RunCommand {
                program: slice[0].clone(),
                args: slice[1..].to_vec(),
                cwd: ".".to_string(),
                env: self.active_wired_env(),
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
                spill_limit_bytes: VERIFY_SPILL_LIMIT_BYTES,
            })
            .await?;

        let verify_out = match verify_reply {
            GuestOpReply::CommandDone(out) => out,
            GuestOpReply::ModelError(err) => {
                return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                    exit_code: None,
                    output_preview: err.to_string(),
                }));
            }
            other @ (GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::Vcs(_)
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::OsError { .. }) => {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("seal_checkpoint_verify"),
                    detail: format!("unexpected guest reply during verify_cmd: {other:?}"),
                });
            }
        };

        if verify_out.timed_out {
            let post_timeout = self.tracked_tree_digest().await?;
            if post_timeout.git_tree_sha != digest_before.git_tree_sha {
                self.restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                    .await?;
            }
            let untracked_after = self.list_untracked_workspace_files().await?;
            let created_untracked: Vec<WorkspaceRelPath> = untracked_after
                .into_iter()
                .filter(|p| !untracked_before.contains(p))
                .collect();
            self.remove_workspace_files(&created_untracked).await?;
            return Ok(Err(ModelVisibleToolError::CommandTimedOut {
                timeout_ms: DEFAULT_VERIFY_TIMEOUT_MS,
            }));
        }

        let digest_after_verify = self.tracked_tree_digest().await?;
        let verify_mutated_tracked = digest_after_verify.git_tree_sha != digest_before.git_tree_sha;
        if verify_mutated_tracked {
            self.restore_active_workspace_to_commit(&digest_before.jj_commit_id)
                .await?;
            let untracked_after = self.list_untracked_workspace_files().await?;
            let created_untracked: Vec<WorkspaceRelPath> = untracked_after
                .into_iter()
                .filter(|p| !untracked_before.contains(p))
                .collect();
            self.remove_workspace_files(&created_untracked).await?;
        }

        if verify_out.exit_code != Some(0) {
            let combined = if verify_out.stderr.trim().is_empty() {
                verify_out.stdout
            } else if verify_out.stdout.trim().is_empty() {
                verify_out.stderr
            } else {
                format!("{}\n{}", verify_out.stdout.trim(), verify_out.stderr.trim())
            };
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: truncate_preview(&combined, 1024),
            }));
        }

        if verify_mutated_tracked {
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: "verify_cmd modified tracked workspace files during verification; apply mutations via edit/bash first, then pass a non-mutating test command to commit".to_string(),
            }));
        }

        if !recognized_check.has_execution_evidence(&verify_out.stdout, &verify_out.stderr) {
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview:
                    "the runner exited successfully without reporting any executed tests"
                        .to_string(),
            }));
        }

        let bookmark = self.lease.actor_id.to_jj_bookmark();
        let active_dir = self.active_rel_dir().to_string();
        let sealed_reply = self
            .dispatch_vcs_op(
                "seal_checkpoint_commit",
                VcsGuestOp::SealCheckpointCommit {
                    ws_dir: active_dir,
                    message: message.to_string(),
                    bookmark,
                    expected_tree: candidate_tree.clone(),
                },
            )
            .await?;

        let sealed_commit_id = match sealed_reply {
            VcsGuestReply::CommitSha(sha) => sha,
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply("seal_checkpoint_commit", &other));
            }
        };

        let tree_digest = self.tracked_tree_digest().await?;
        if tree_digest.git_tree_sha.as_ref() != Some(candidate_tree) {
            return Ok(Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: verify_out.exit_code,
                output_preview: "the worktree changed while sealing the verified checkpoint"
                    .to_string(),
            }));
        }
        let sealed = SealedCheckpoint {
            id: CheckpointId {
                turn_id,
                jj_change_id: tree_digest.jj_change_id.clone(),
                jj_op_id: tree_digest.jj_op_id.clone(),
            },
            message: message.to_string(),
            sealed_commit_id,
            verification: Some(VerificationReceipt {
                candidate_tree_digest: candidate_tree.clone(),
                recognized_check,
                argv: verify_cmd.clone(),
                exit_code: 0,
                duration_ms: verify_out.duration_ms,
                stdout_preview: truncate_preview(&verify_out.stdout, 1024),
                stderr_preview: truncate_preview(&verify_out.stderr, 1024),
            }),
            tree_digest,
        };
        self.checkpoints.insert(turn_id, sealed.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(sealed))
    }

    /// Actor-locally restore ONLY the active workspace to the sealed checkpoint at `to_turn`
    /// (`0` repo-wide `jj op restore`!), enforcing monotonic `rewind_floor` (`RC-2`).
    pub async fn rewind_workspace(
        &mut self,
        to_turn: TurnId,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        let floor = self.actor_rewind_floor(&self.active_actor);
        if to_turn < floor {
            return Ok(Err(ModelVisibleToolError::SupervisionRejected {
                tool: "rewind".to_string(),
                detail: format!(
                    "cannot rewind to {to_turn} below monotonic rewind_floor {floor} (supervisor directive or fork boundary)"
                ),
            }));
        }
        let Some(mut target) = self.checkpoints.get(&to_turn).cloned() else {
            return Ok(Err(ModelVisibleToolError::UnknownRewindTarget {
                target: to_turn.to_string(),
            }));
        };
        if target.sealed_commit_id.trim().is_empty() {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_workspace"),
                detail: format!("checkpoint {to_turn} missing sealed_commit_id"),
            });
        }
        let ws_dir = self.active_rel_dir().to_string();
        let bookmark = self.active_actor.to_jj_bookmark();
        self.dispatch_vcs_unit(
            "rewind_workspace",
            VcsGuestOp::RewindWorkspace {
                ws_dir,
                target_commit_id: target.sealed_commit_id.clone(),
                bookmark,
            },
        )
        .await?;

        let refreshed_digest = self.tracked_tree_digest().await?;
        target.id.jj_change_id = refreshed_digest.jj_change_id.clone();
        target.id.jj_op_id = refreshed_digest.jj_op_id.clone();
        target.tree_digest = refreshed_digest;
        if !target.verifies_current_tree() {
            target.verification = self.verified_receipt_for(&target.tree_digest).cloned();
        }

        self.checkpoints.retain(|&turn, _| turn <= to_turn);
        self.checkpoints.insert(to_turn, target.clone());
        self.checkpoints_by_actor
            .insert(self.active_actor.clone(), self.checkpoints.clone());
        Ok(Ok(target))
    }

    /// Single-actor repository op-log restore (`~5 ms`); fails closed whenever multiple actor
    /// workspaces are active so sibling edits can never be wiped by global op-log restore (`ADR-02`).
    pub async fn rewind_to_op(&mut self, jj_op_id: &str) -> Result<(), HarnessInternalError> {
        if self.actors.len() > 1 {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!(
                    "global `jj op restore` is forbidden when {} actor workspaces are active; use actor-local `rewind_workspace` or `restore_active_workspace_to_commit`",
                    self.actors.len()
                ),
            });
        }
        let trimmed = jj_op_id.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rewind_to_op"),
                detail: format!("invalid jj_op_id {jj_op_id:?}"),
            });
        }
        self.dispatch_vcs_unit(
            "rewind_to_op",
            VcsGuestOp::RewindToOp {
                jj_op_id: trimmed.to_string(),
            },
        )
        .await
    }

    /// Create an isolated out-of-tree secondary `jj` workspace at
    /// `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` rooted at `parent_actor`'s current `@scaffold` commit,
    /// symlinking `node_modules` (`node_modules`, `*/node_modules`, `*/*/node_modules`) and writing
    /// PEP 660 `sitecustomize.py` (`ADR-02`).
    pub async fn spawn_child_workspace(
        &mut self,
        parent_actor: &ActorId,
        child_actor: &ActorId,
        mut child_lease: WorkspaceLease,
    ) -> Result<SpawnedChildWorkspace, HarnessInternalError> {
        if child_actor == &ActorId::root() {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: "cannot spawn `root` as a secondary child workspace".to_string(),
            });
        }
        let Some(parent_dir) = self.actor_rel_dir(parent_actor).map(str::to_owned) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("spawn_child_workspace"),
                detail: format!("unknown parent actor `{parent_actor}`"),
            });
        };

        child_lease.actor_id = child_actor.clone();
        let slug = child_actor.to_workspace_slug();
        let bookmark = child_actor.to_jj_bookmark();
        let ws_abs_dir = self.child_workspace_abs_dir(child_actor);

        let reply = self
            .dispatch_vcs_op(
                "spawn_child_workspace",
                VcsGuestOp::SpawnChildWorkspace {
                    parent_dir,
                    slug,
                    bookmark,
                    ws_abs_dir: ws_abs_dir.clone(),
                },
            )
            .await?;

        let (scaffold_commit_id, child_wc_commit_id, jj_op_id) = match reply {
            VcsGuestReply::ChildSpawned {
                scaffold_commit_id,
                child_wc_commit_id,
                jj_op_id,
            } => (scaffold_commit_id, child_wc_commit_id, jj_op_id),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply("spawn_child_workspace", &other));
            }
        };

        let wired_env = build_actor_workspace_env_with_target(
            self.port.workspace_root(),
            &ws_abs_dir,
            self.preserve_root_target_dir,
        );
        self.actors.insert(
            child_actor.clone(),
            ActorWorkspaceEntry {
                rel_dir: ws_abs_dir.clone(),
                lease: child_lease,
                comparison_base_rev: scaffold_commit_id.clone(),
                scaffold_commit_id: scaffold_commit_id.clone(),
                rewind_floor: TurnId(0),
                wired_env: wired_env.clone(),
            },
        );
        self.checkpoints_by_actor
            .insert(child_actor.clone(), BTreeMap::new());

        Ok(SpawnedChildWorkspace {
            child_actor: child_actor.clone(),
            workspace_rel_dir: ws_abs_dir,
            scaffold_commit_id,
            child_wc_commit_id,
            jj_op_id,
            wired_env,
        })
    }

    /// Reap `child_actor`'s persistent `python3` REPL session, forget its secondary `jj`
    /// workspace, abandon any empty undescribed working-copy revision (or explicit `abandon_commit_id`),
    /// and delete `/tmp/exo_ctl/<repo_hash16>/{ws,tmp,spill,py_shim}/<slug>` (`ADR-02`).
    pub async fn cleanup_child_workspace(
        &mut self,
        child_actor: &ActorId,
        abandon_commit_id: Option<&str>,
    ) -> Result<(), HarnessInternalError> {
        self.cleanup_child_workspace_inner(child_actor, abandon_commit_id, true)
            .await
    }

    /// Clean up `child_actor`'s secondary workspace and `/tmp/exo_ctl` directories while keeping its
    /// `exo/<slug>` `jj` bookmark intact so a supervisor resolving a merge conflict can inspect it.
    pub async fn cleanup_child_workspace_preserving_bookmark(
        &mut self,
        child_actor: &ActorId,
    ) -> Result<(), HarnessInternalError> {
        self.cleanup_child_workspace_inner(child_actor, None, false)
            .await
    }

    async fn cleanup_child_workspace_inner(
        &mut self,
        child_actor: &ActorId,
        abandon_commit_id: Option<&str>,
        delete_bookmark: bool,
    ) -> Result<(), HarnessInternalError> {
        if child_actor == &ActorId::root() {
            return Ok(());
        }
        if &self.active_actor == child_actor {
            let root = ActorId::root();
            if self.actors.contains_key(&root) {
                let _ = self.select_actor(&root);
            }
        }
        let _ = self
            .port
            .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                child_actor.clone(),
                ".",
            )))
            .await;

        let slug = child_actor.to_workspace_slug();
        let bookmark = child_actor.to_jj_bookmark();
        let ws_dir = self
            .actor_rel_dir(child_actor)
            .map(str::to_owned)
            .unwrap_or_else(|| self.child_workspace_abs_dir(child_actor));
        let abandon_sha = abandon_commit_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        self.dispatch_vcs_unit(
            "cleanup_child_workspace",
            VcsGuestOp::CleanupChildWorkspace {
                slug,
                bookmark,
                ws_dir,
                abandon_commit_id: abandon_sha,
                delete_bookmark,
            },
        )
        .await?;

        self.actors.remove(child_actor);
        self.checkpoints_by_actor.remove(child_actor);
        Ok(())
    }

    /// Write an out-of-tree spill artifact (such as oversized `scaffold.diff`) into
    /// `/tmp/exo_ctl/<repo_hash16>/spill/<slug>/<filename>`, readable via `.exo_spill/<filename>`.
    pub async fn write_actor_spill_file(
        &self,
        actor_id: &ActorId,
        filename: &str,
        content: &str,
    ) -> Result<(), HarnessInternalError> {
        let clean_name = filename.trim().trim_start_matches('/');
        if clean_name.is_empty() || clean_name.contains("..") || clean_name.contains('\0') {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("write_actor_spill_file"),
                detail: format!("invalid spill filename {filename:?}"),
            });
        }
        self.dispatch_vcs_unit(
            "write_actor_spill_file",
            VcsGuestOp::WriteActorSpillFile {
                slug: actor_id.to_workspace_slug(),
                clean_filename: clean_name.to_string(),
                content: content.to_string(),
            },
        )
        .await
    }

    /// Rebase active child workspaces onto an updated parent `@scaffold` commit, pre-probing
    /// mergeability in memory via `jj_lib::rewrite::merge_commit_trees` so conflicted rebases never
    /// mutate any child workspace (`ADR-02`).
    pub async fn rebase_children_onto_updated_scaffold(
        &mut self,
        parent_commit: &str,
        child_workspaces: &[ActorId],
    ) -> Result<Vec<ChildRebaseOutcome>, HarnessInternalError> {
        let trimmed_parent = parent_commit.trim();
        if trimmed_parent.is_empty() || !trimmed_parent.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                detail: format!("invalid parent_commit SHA {parent_commit:?}"),
            });
        }

        let mut specs = Vec::with_capacity(child_workspaces.len());
        for child_id in child_workspaces {
            let Some(ws_dir) = self.actor_rel_dir(child_id).map(str::to_owned) else {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("rebase_children_onto_updated_scaffold"),
                    detail: format!("unknown child workspace `{child_id}`"),
                });
            };
            specs.push(VcsChildRebaseSpec {
                child_actor: child_id.clone(),
                ws_dir,
                bookmark: child_id.to_jj_bookmark(),
            });
        }

        let reply = self
            .dispatch_vcs_op(
                "rebase_children_onto_updated_scaffold",
                VcsGuestOp::RebaseChildrenOntoScaffold {
                    parent_commit: trimmed_parent.to_string(),
                    children: specs,
                },
            )
            .await?;

        let outcomes = match reply {
            VcsGuestReply::ChildrenRebased(list) => list,
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply(
                    "rebase_children_onto_updated_scaffold",
                    &other,
                ));
            }
        };

        if outcomes.iter().all(|o| !o.has_conflicts) {
            for child_id in child_workspaces {
                if let Some(entry) = self.actors.get_mut(child_id) {
                    let prev_scaffold = entry.scaffold_commit_id.clone();
                    entry.scaffold_commit_id = trimmed_parent.to_string();
                    if entry.comparison_base_rev == prev_scaffold {
                        entry.comparison_base_rev = trimmed_parent.to_string();
                    }
                }
            }
        }

        Ok(outcomes)
    }

    /// Merge completed child commits into `parent_actor` via `jj_lib::rewrite::merge_commit_trees`,
    /// detecting conflicts directly from `merged_tree.conflicts()` without mutating any workspace on
    /// conflict (`ADR-02`).
    pub async fn octo_merge_children(
        &mut self,
        parent_actor: &ActorId,
        child_commits: &[(ActorId, String)],
        message: &str,
    ) -> Result<OctoMergeOutcome, HarnessInternalError> {
        if child_commits.is_empty() {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: "octo_merge_children requires at least one child commit".to_string(),
            });
        }
        let Some(parent_dir) = self.actor_rel_dir(parent_actor).map(str::to_owned) else {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("octo_merge_children"),
                detail: format!("unknown parent actor `{parent_actor}`"),
            });
        };
        let mut shas = Vec::with_capacity(child_commits.len());
        for (cid, sha) in child_commits {
            let trimmed = sha.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("octo_merge_children"),
                    detail: format!("invalid child commit SHA {sha:?} for `{cid}`"),
                });
            }
            shas.push(trimmed.to_string());
        }

        let reply = self
            .dispatch_vcs_op(
                "octo_merge_children",
                VcsGuestOp::OctoMergeChildren {
                    parent_dir,
                    parent_bookmark: parent_actor.to_jj_bookmark(),
                    child_commits: shas,
                    message: message.to_string(),
                },
            )
            .await?;

        let (merge_commit_id, pre_merge_op_id, post_merge_op_id, has_conflicts, conflicted_paths) =
            match reply {
                VcsGuestReply::OctoMerged {
                    merge_commit_id,
                    pre_merge_op_id,
                    post_merge_op_id,
                    has_conflicts,
                    conflicted_paths,
                } => (
                    merge_commit_id,
                    pre_merge_op_id,
                    post_merge_op_id,
                    has_conflicts,
                    conflicted_paths,
                ),
                other @ (VcsGuestReply::Unit
                | VcsGuestReply::Initialized { .. }
                | VcsGuestReply::Paths(_)
                | VcsGuestReply::TreeDigest(_)
                | VcsGuestReply::CommitSha(_)
                | VcsGuestReply::ChildSpawned { .. }
                | VcsGuestReply::ChildrenRebased(_)
                | VcsGuestReply::Patch(_)
                | VcsGuestReply::Error { .. }) => {
                    return Err(unexpected_vcs_reply("octo_merge_children", &other));
                }
            };

        if !has_conflicts {
            if let Some(entry) = self.actors.get_mut(parent_actor) {
                entry.scaffold_commit_id = merge_commit_id.clone();
            }
        }

        Ok(OctoMergeOutcome {
            parent_actor: parent_actor.clone(),
            merge_commit_id,
            pre_merge_op_id,
            post_merge_op_id,
            has_conflicts,
            conflicted_paths,
        })
    }

    /// Return a unified Git diff between `from_rev` and `to_rev`, filtering out any files matched by
    /// `excluded_paths` (used for double-blind `DoorwayFresh` `@scaffold` charters).
    pub async fn diff_between_commits_filtered(
        &self,
        from_rev: &str,
        to_rev: &str,
        excluded_paths: &[OwnedPathSet],
    ) -> Result<String, HarnessInternalError> {
        if from_rev == to_rev {
            return Ok(String::new());
        }
        let reply = self
            .dispatch_vcs_op(
                "diff_between_commits_filtered",
                VcsGuestOp::DiffBetweenCommitsFiltered {
                    from_rev: from_rev.to_string(),
                    to_rev: to_rev.to_string(),
                    excluded_paths: excluded_paths.to_vec(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Patch(patch) => Ok(patch),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("diff_between_commits_filtered", &other))
            }
        }
    }

    /// Export colocated `jj` root state cleanly onto Git `HEAD`, forgetting secondary out-of-tree
    /// `/tmp/exo_ctl/<hash16>/ws/*` worktrees and reaping child Python REPLs so external `DeepSWE`
    /// verifiers (`git diff --binary <base> HEAD`) observe the exact finalized tree (`Spec 01 §4`, `ADR-04`).
    pub async fn finalize_to_git_head(&mut self) -> Result<String, HarnessInternalError> {
        let non_root_actors: Vec<ActorId> = self
            .actors
            .keys()
            .filter(|&id| id != &ActorId::root())
            .cloned()
            .collect();
        for cid in non_root_actors {
            let _ = self
                .port
                .exec_guest_op(GuestOp::PythonRepl(GuestPythonReplRequest::reset_only(
                    cid, ".",
                )))
                .await;
        }

        let reply = self
            .dispatch_vcs_op("finalize_to_git_head", VcsGuestOp::FinalizeToGitHead)
            .await?;
        let head = match reply {
            VcsGuestReply::CommitSha(sha) => sha,
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Patch(_)
            | VcsGuestReply::Error { .. }) => {
                return Err(unexpected_vcs_reply("finalize_to_git_head", &other));
            }
        };

        if head.is_empty() || !head.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HarnessInternalError::JjFailure {
                op: Cow::Borrowed("finalize_to_git_head"),
                detail: format!("invalid finalized Git HEAD {head:?}"),
            });
        }
        let root_id = ActorId::root();
        self.actors.retain(|id, _| id == &root_id);
        self.active_actor = root_id;
        if let Some(root_entry) = self.actors.get(&self.active_actor) {
            self.lease = root_entry.lease.clone();
        }
        Ok(head)
    }

    /// Create or switch to an isolated workspace for `actor_id` (`"."` for `root`,
    /// `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` for secondary actors, `ADR-02`).
    pub async fn checkout_workspace(
        &mut self,
        actor_id: &ActorId,
    ) -> Result<String, HarnessInternalError> {
        let bookmark = actor_id.to_jj_bookmark();
        let slug = actor_id.to_workspace_slug();
        let is_root = actor_id == &ActorId::root();
        let ws_abs_dir = if is_root {
            ".".to_string()
        } else {
            self.child_workspace_abs_dir(actor_id)
        };

        self.dispatch_vcs_unit(
            "checkout_workspace",
            VcsGuestOp::CheckoutWorkspace {
                actor_is_root: is_root,
                slug,
                bookmark,
                ws_abs_dir: ws_abs_dir.clone(),
            },
        )
        .await?;

        if is_root {
            self.lease.actor_id = actor_id.clone();
            if !self.actors.contains_key(actor_id) {
                self.actors.insert(
                    actor_id.clone(),
                    ActorWorkspaceEntry {
                        rel_dir: ".".to_string(),
                        lease: self.lease.clone(),
                        comparison_base_rev: self.base_git_rev.clone(),
                        scaffold_commit_id: self.base_git_rev.clone(),
                        rewind_floor: TurnId(0),
                        wired_env: build_actor_workspace_env_with_target(
                            self.port.workspace_root(),
                            ".",
                            self.preserve_root_target_dir,
                        ),
                    },
                );
            }
            let _ = self.select_actor(actor_id);
            return Ok(".".to_string());
        }

        let mut new_lease = self.lease.clone();
        new_lease.actor_id = actor_id.clone();
        let wired_env = build_actor_workspace_env_with_target(
            self.port.workspace_root(),
            &ws_abs_dir,
            self.preserve_root_target_dir,
        );
        self.actors
            .entry(actor_id.clone())
            .or_insert_with(|| ActorWorkspaceEntry {
                rel_dir: ws_abs_dir.clone(),
                lease: new_lease,
                comparison_base_rev: self.base_git_rev.clone(),
                scaffold_commit_id: self.base_git_rev.clone(),
                rewind_floor: TurnId(0),
                wired_env,
            });
        self.select_actor(actor_id)?;
        Ok(ws_abs_dir)
    }

    /// Extract a clean unified `git` patch of all root tracked modifications against `base_git_rev`,
    /// including uncommitted working-copy `@` edits on timeout, without staging untracked binaries
    /// (`0` `git add -N .`, `ADR-04`).
    pub async fn extract_git_patch_against_base(&self) -> Result<String, HarnessInternalError> {
        let reply = self
            .dispatch_vcs_op(
                "extract_git_patch_against_base",
                VcsGuestOp::ExtractGitPatchAgainstBase {
                    base_git_rev: self.base_git_rev.clone(),
                },
            )
            .await?;
        match reply {
            VcsGuestReply::Patch(patch) => Ok(patch),
            other @ (VcsGuestReply::Unit
            | VcsGuestReply::Initialized { .. }
            | VcsGuestReply::Paths(_)
            | VcsGuestReply::TreeDigest(_)
            | VcsGuestReply::CommitSha(_)
            | VcsGuestReply::ChildSpawned { .. }
            | VcsGuestReply::ChildrenRebased(_)
            | VcsGuestReply::OctoMerged { .. }
            | VcsGuestReply::Error { .. }) => {
                Err(unexpected_vcs_reply("extract_git_patch_against_base", &other))
            }
        }
    }
}
