//! Typed end-to-end guest RPC sum types (`0` `serde_json::Value` maps across `GuestExecPort`, `ADR-09`).

use super::jj_dag::{ChildRebaseOutcome, GitTreeSha, TrackedTreeDigest};
use crate::error::{SandboxError, GuestToolError};
use crate::types::{
    ActorId, EditRequest, FileSpanExcerpt, NonEmptyVec, OwnedPathSet, PythonRequest,
    ReadContinuation, ReadRequest, RgRequest, WorkspaceRelPath,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;

/// Wire version negotiated during `GuestOp::Handshake`.
pub const GUEST_PROTOCOL_VERSION: u32 = 3;

/// Maximum serialized byte length of a `4`-byte BE length-prefixed guest frame (`8 MiB`).
pub const MAX_GUEST_FRAME_BYTES: usize = 8 * 1024 * 1024;

/// Default inline line threshold for `bash` before spilling to `.exo_spill/cmd_t{N}.log` (`Spec 01 §1`).
pub const DEFAULT_BASH_MAX_INLINE_LINES: usize = 500;

/// Default header and tail line count returned when `bash` spills to `.exo_spill/cmd_t{N}.log` (`Spec 01 §1`).
pub const DEFAULT_BASH_PREVIEW_EDGE_LINES: usize = 40;

fn default_dot_cwd() -> String {
    ".".to_string()
}

const fn default_bash_max_inline_lines() -> usize {
    DEFAULT_BASH_MAX_INLINE_LINES
}

const fn default_bash_preview_edge_lines() -> usize {
    DEFAULT_BASH_PREVIEW_EDGE_LINES
}

/// Stateful per-actor Python REPL request executed by `portia-exo-guest` or `InProcessGuestPort`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestPythonReplRequest {
    #[serde(default = "ActorId::root")]
    pub actor_id: ActorId,
    #[serde(default = "default_dot_cwd")]
    pub cwd: String,
    #[serde(default)]
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub reset_session: bool,
}

impl GuestPythonReplRequest {
    #[must_use]
    pub fn reset_only(actor_id: ActorId, cwd: impl Into<String>) -> Self {
        Self {
            actor_id,
            cwd: cwd.into(),
            source: String::new(),
            timeout_ms: Some(5_000),
            reset_session: true,
        }
    }
}

impl From<PythonRequest> for GuestPythonReplRequest {
    fn from(req: PythonRequest) -> Self {
        Self {
            actor_id: ActorId::root(),
            cwd: default_dot_cwd(),
            source: req.source,
            timeout_ms: req.timeout_ms,
            reset_session: false,
        }
    }
}

/// Line-aware `bash` execution request spilling outputs `> 500` lines to `/tmp/exo_cmd_t{N}.log`
/// with `40` header + `40` tail lines (`Spec 01 §1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestBashRequest {
    pub cmd: String,
    #[serde(default = "default_dot_cwd")]
    pub cwd: String,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub timeout_ms: u64,
    #[serde(default)]
    pub turn_index: u32,
    #[serde(default = "default_bash_max_inline_lines")]
    pub max_inline_lines: usize,
    #[serde(default = "default_bash_preview_edge_lines")]
    pub preview_edge_lines: usize,
}

/// Structured subprocess execution result returned by `GuestOp::RunCommand`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecOutput {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub distilled: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub capture_incomplete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_evidence: Option<bool>,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub stdout_spilled_path: Option<String>,
    pub stderr_spilled_path: Option<String>,
    pub duration_ms: u64,
}

impl ExecOutput {
    pub(crate) const TEST_LOG: &'static str = ".exo_spill/last_cmd.log";
    pub(crate) const DISTILLED_BYTES: usize = 1800;
}

/// Structured execution output returned by `GuestOp::PythonRepl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonReplOutput {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
}

/// Sequenced request envelope sent over `4`-byte BE length-prefixed guest stdio.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestEnvelope {
    pub seq: u64,
    pub op: GuestOp,
}

/// Sequenced reply envelope returned by `portia-exo-guest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestReplyEnvelope {
    pub seq: u64,
    pub reply: GuestOpReply,
}

/// Per-child rebase target specification inside [`VcsGuestOp::RebaseChildrenOntoScaffold`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VcsChildRebaseSpec {
    pub child_actor: ActorId,
    pub ws_dir: String,
    pub bookmark: String,
}

/// Pure-Rust in-process `jj-lib` + `gix` + `similar` VCS operation dispatched over [`GuestOp::Vcs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "vcs_op", content = "args", rename_all = "snake_case")]
pub enum VcsGuestOp {
    InitOrAttach {
        bookmark: String,
        explicit_base_git_rev: Option<String>,
        root_slug: String,
    },
    TrackWorkspacePaths {
        ws_dir: String,
        paths: Vec<WorkspaceRelPath>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        patch_eligible_only: bool,
    },
    ListUntrackedWorkspaceFiles {
        ws_dir: String,
    },
    RemoveWorkspaceFiles {
        ws_dir: String,
        paths: Vec<WorkspaceRelPath>,
    },
    RestoreWorkspaceToCommit {
        ws_dir: String,
        commit_id: String,
    },
    TrackedTreeDigest {
        ws_dir: String,
        comparison_base_rev: String,
    },
    ChangedPathsVsBase {
        ws_dir: String,
        comparison_base_rev: String,
    },
    ChangedPathsBetweenCommits {
        from_rev: String,
        to_rev: String,
    },
    ActorEffectiveCommit {
        ws_dir: String,
    },
    SealCheckpointCommit {
        expected_tree: GitTreeSha,
        ws_dir: String,
        message: String,
        bookmark: String,
    },
    RewindWorkspace {
        ws_dir: String,
        target_commit_id: String,
        bookmark: String,
    },
    RewindToOp {
        jj_op_id: String,
    },
    SpawnChildWorkspace {
        parent_dir: String,
        slug: String,
        bookmark: String,
        ws_abs_dir: String,
    },
    CleanupChildWorkspace {
        slug: String,
        bookmark: String,
        ws_dir: String,
        abandon_commit_id: Option<String>,
        delete_bookmark: bool,
    },
    WriteActorSpillFile {
        slug: String,
        clean_filename: String,
        content: String,
    },
    RebaseChildrenOntoScaffold {
        parent_commit: String,
        children: Vec<VcsChildRebaseSpec>,
    },
    OctoMergeChildren {
        parent_dir: String,
        parent_bookmark: String,
        child_commits: Vec<String>,
        message: String,
    },
    DiffBetweenCommitsFiltered {
        from_rev: String,
        to_rev: String,
        excluded_paths: Vec<OwnedPathSet>,
    },
    ExtractGitPatchAgainstBase {
        base_git_rev: String,
    },
    FinalizeToGitHead,
    CheckoutWorkspace {
        actor_is_root: bool,
        slug: String,
        bookmark: String,
        ws_abs_dir: String,
    },
}

/// Typed reply returned by pure-Rust [`VcsGuestOp`] execution inside `portia-exo-guest` or [`super::InProcessGuestPort`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "vcs_reply", content = "data", rename_all = "snake_case")]
pub enum VcsGuestReply {
    Unit,
    Initialized {
        base_git_rev: String,
        preserve_root_target_dir: bool,
    },
    Paths(Vec<WorkspaceRelPath>),
    TreeDigest(Box<TrackedTreeDigest>),
    CommitSha(String),
    ChildSpawned {
        scaffold_commit_id: String,
        child_wc_commit_id: String,
        jj_op_id: String,
    },
    ChildrenRebased(Vec<ChildRebaseOutcome>),
    OctoMerged {
        merge_commit_id: String,
        pre_merge_op_id: String,
        post_merge_op_id: String,
        has_conflicts: bool,
        conflicted_paths: Vec<WorkspaceRelPath>,
    },
    Patch(String),
    Error {
        op: String,
        detail: String,
    },
}

/// Typed operation executed inside the workspace root (`ADR-09`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", content = "payload", rename_all = "snake_case")]
pub enum GuestOp {
    Handshake {
        expected_version: u32,
    },
    EchoFrame {
        payload: Vec<u8>,
    },
    Read(ReadRequest),
    Rg(RgRequest),
    Edit(EditRequest),
    PythonRepl(GuestPythonReplRequest),
    BashCommand(GuestBashRequest),
    RunCommand {
        program: String,
        args: Vec<String>,
        cwd: String,
        env: BTreeMap<String, String>,
        timeout_ms: u64,
        spill_limit_bytes: usize,
    },
    Vcs(VcsGuestOp),
    Scoped {
        cwd: String,
        op: Box<GuestOp>,
    },
    Cancel {
        target_seq: u64,
    },
    Shutdown,
}

/// Typed reply returned by `portia-exo-guest` or `InProcessGuestPort` (`ADR-09`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reply", content = "payload", rename_all = "snake_case")]
pub enum GuestOpReply {
    Handshaken {
        protocol_version: u32,
        pid: u32,
    },
    EchoFrame {
        payload: Vec<u8>,
    },
    ReadDone {
        excerpts: Vec<FileSpanExcerpt>,
        continuation: Option<ReadContinuation>,
    },
    RgDone {
        formatted_matches: String,
        match_count: usize,
        next_offset: Option<usize>,
    },
    EditDone {
        touched_paths: NonEmptyVec<WorkspaceRelPath>,
        context_preview: String,
    },
    PythonDone(PythonReplOutput),
    CommandDone(ExecOutput),
    Vcs(VcsGuestReply),
    Cancelled {
        target_seq: u64,
    },
    ShuttingDown,
    ModelError(GuestToolError),
    OsError {
        op: Cow<'static, str>,
        errno: Option<i32>,
        path: Option<String>,
        message: String,
    },
}

/// Execution port implemented by [`super::InProcessGuestPort`] (`< 1s` host tests) and
/// [`super::SubprocessGuestClient`] (`docker exec -i <cid> /opt/exo/bin/portia-exo-guest`, `ADR-09`).
pub trait GuestExecPort: Send + Sync {
    fn workspace_root(&self) -> &Path;

    fn exec_guest_op(
        &self,
        op: GuestOp,
    ) -> impl Future<Output = Result<GuestOpReply, SandboxError>> + Send;
}
