//! Typed end-to-end guest RPC sum types (`0` `serde_json::Value` maps across `GuestExecPort`, `ADR-09`).

use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    ActorId, EditRequest, FileSpanExcerpt, NonEmptyVec, PythonRequest, ReadContinuation,
    ReadRequest, RgRequest, WorkspaceRelPath,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;

/// Wire version negotiated during `GuestOp::Handshake`.
pub const GUEST_PROTOCOL_VERSION: u32 = 1;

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
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub stdout_spilled_path: Option<String>,
    pub stderr_spilled_path: Option<String>,
    pub duration_ms: u64,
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
    Scoped {
        cwd: String,
        op: Box<GuestOp>,
    },
    CaptureDirModes {
        root: String,
    },
    RestoreDirModes {
        root: String,
        digest: String,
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
    DirModesCaptured {
        digest: String,
    },
    DirModesRestored,
    Cancelled {
        target_seq: u64,
    },
    ShuttingDown,
    ModelError(ModelVisibleToolError),
    OsError {
        op: Cow<'static, str>,
        errno: Option<i32>,
        path: Option<String>,
        message: String,
    },
}

/// Execution port implemented by [`super::InProcessGuestPort`] (`< 1s` host tests) and
/// [`super::ContainerGuestClient`] (`docker exec -i <cid> /opt/exo/bin/portia-exo-guest`, `ADR-09`).
pub trait GuestExecPort: Send + Sync {
    fn workspace_root(&self) -> &Path;

    fn exec_guest_op(
        &self,
        op: GuestOp,
    ) -> impl Future<Output = Result<GuestOpReply, HarnessInternalError>> + Send;
}
