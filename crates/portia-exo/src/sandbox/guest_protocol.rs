//! Typed end-to-end guest RPC sum types (`0` `serde_json::Value` maps across `GuestExecPort`, `ADR-09`).

use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    EditRequest, FileSpanExcerpt, NonEmptyVec, PythonRequest, ReadContinuation, ReadRequest,
    RgRequest, WorkspaceRelPath,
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
    Read(ReadRequest),
    Rg(RgRequest),
    Edit(EditRequest),
    PythonRepl(PythonRequest),
    RunCommand {
        program: String,
        args: Vec<String>,
        cwd: String,
        env: BTreeMap<String, String>,
        timeout_ms: u64,
        spill_limit_bytes: usize,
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
