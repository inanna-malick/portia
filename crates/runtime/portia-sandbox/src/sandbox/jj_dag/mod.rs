//! Parametric colocated `jj` workspace sandbox (`JjSandbox<P: GuestExecPort>`) backed by
//! in-process pure-Rust [`VcsGuestOp`] (`jj-lib` + `gix` + `similar` + `walkdir`), enforcing
//! `snapshot.auto-track = "none()"`, out-of-tree `/tmp/exo_ctl/<repo_hash16>/ws/<slug>` child
//! workspaces, PEP 660 `sitecustomize.py` redirects, actor-local `Rewind` + monotonic
//! `rewind_floor`, descendant auto-rebase, octopus merges, and Git `HEAD` finalization
//! (`ADR-02`, `ADR-04`, `ADR-07`, `ADR-09`).

mod actors;
mod branches;
mod checkpoints;
mod trees;

use super::guest_exec::exo_control_root_for_repo;
use super::guest_protocol::{
    GuestExecPort, GuestOp, GuestOpReply, GuestPythonReplRequest, VcsChildRebaseSpec, VcsGuestOp,
    VcsGuestReply,
};
use crate::error::{GuestToolError, SandboxError};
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
    pub(crate) fn unittest_count(line: &str) -> Option<usize> {
        let mut words = line.split_whitespace();
        let (Some("Ran"), Some(count), Some("test" | "tests"), Some("in"), Some(duration), None) = (
            words.next(),
            words.next(),
            words.next(),
            words.next(),
            words.next(),
            words.next(),
        ) else {
            return None;
        };
        let seconds = duration.strip_suffix('s')?;
        let decimal =
            |digits: &str| !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
        if !seconds.split_once('.').map_or_else(
            || decimal(seconds),
            |(whole, fraction)| decimal(whole) && decimal(fraction),
        ) {
            return None;
        }
        count.parse().ok()
    }

    fn from_argv(
        argv: &NonEmptyVec<String>,
        configured: Option<&NonEmptyVec<String>>,
    ) -> Option<Self> {
        let (program, args) = argv.as_slice().split_first()?;
        Self::from_command(
            program,
            args,
            (configured == Some(argv)).then_some(Self::Configured),
        )
    }

    pub(crate) fn from_command(
        program: &str,
        args: &[String],
        configured_check: Option<Self>,
    ) -> Option<Self> {
        const NON_EXECUTING_FLAGS: &[&str] = &[
            "--version",
            "-V",
            "--help",
            "-h",
            "--collect-only",
            "--collectonly",
            "--co",
            "--no-run",
            "--dry-run",
            "--list",
            "-list",
            "--fixtures",
            "--fixtures-per-test",
            "--markers",
            "--setup-plan",
            "--setup-only",
            "--if-present",
        ];
        if args.iter().any(|arg| {
            let flag = arg.split_once('=').map_or(arg.as_str(), |(name, _)| name);
            NON_EXECUTING_FLAGS.contains(&flag)
        }) {
            return None;
        }
        match (program, args) {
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
    pub(crate) fn has_execution_evidence(self, stdout: &str, stderr: &str) -> bool {
        let mut lines = stdout.lines().chain(stderr.lines());
        match self {
            Self::Unittest => {
                lines.any(|line| Self::unittest_count(line).is_some_and(|count| count > 0))
            }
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
    #[serde(default)]
    pub distilled: bool,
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
    env.insert(
        "GIT_AUTHOR_EMAIL".to_string(),
        "exo@portia.local".to_string(),
    );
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

fn unexpected_vcs_reply(op_name: &'static str, reply: &VcsGuestReply) -> SandboxError {
    SandboxError::JjFailure {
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
    ) -> Result<VcsGuestReply, SandboxError> {
        let reply = self.port.exec_guest_op(GuestOp::Vcs(vcs_op)).await?;
        match reply {
            GuestOpReply::Vcs(VcsGuestReply::Error { op, detail }) => {
                Err(SandboxError::JjFailure {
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
            } => Err(SandboxError::GuestOs {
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
            | GuestOpReply::ModelError(_)) => Err(SandboxError::JjFailure {
                op: Cow::Borrowed(op_name),
                detail: format!("unexpected guest reply for `{op_name}`: {other:?}"),
            }),
        }
    }

    async fn dispatch_vcs_unit(
        &self,
        op_name: &'static str,
        vcs_op: VcsGuestOp,
    ) -> Result<(), SandboxError> {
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
    pub async fn init_or_attach(port: P, lease: WorkspaceLease) -> Result<Self, SandboxError> {
        Self::init_or_attach_with_base(port, lease, None).await
    }

    /// Initialize or attach a colocated `jj` repository, optionally anchoring
    /// `base_git_rev` to `explicit_base_git_rev` even when container `HEAD` has build-time commits.
    pub async fn init_or_attach_with_base(
        port: P,
        lease: WorkspaceLease,
        explicit_base_git_rev: Option<&str>,
    ) -> Result<Self, SandboxError> {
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
            return Err(SandboxError::JjFailure {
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
}
