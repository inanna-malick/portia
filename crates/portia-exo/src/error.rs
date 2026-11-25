//! Typed `thiserror` v2 boundaries separating recoverable model-visible tool errors
//! (`ModelVisibleToolError`, rendered into `<|message_tool|>`) from fail-closed harness,
//! protocol, and sandbox errors (`HarnessInternalError`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Invalid [`crate::types::ActorId`] syntax (`"impl/parser"` <-> `"exo/impl/parser.__exo"` <-> `"impl+parser"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum ActorIdError {
    #[error("ActorId must not be empty")]
    Empty,
    #[error("ActorId {raw:?} contains empty `/`-separated segment")]
    EmptySegment { raw: String },
    #[error("ActorId {raw:?} contains forbidden character or sequence ({detail})")]
    ForbiddenSyntax { raw: String, detail: String },
}

/// Invalid [`crate::types::WorkspaceRelPath`] syntax.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum RelPathError {
    #[error("workspace path must not be empty")]
    Empty,
    #[error("workspace path {raw:?} must be relative to /app (leading `/` forbidden)")]
    AbsolutePath { raw: String },
    #[error("workspace path {raw:?} contains parent traversal `..` or NUL byte")]
    TraversalOrNul { raw: String },
}

/// Recoverable tool-invocation or domain-validation failure surfaced back to the model inside
/// `<|message_tool|><|content_tool_error|>...<|end_message|>` without aborting the episode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelVisibleToolError {
    #[error("invalid tool invocation JSON: {detail}")]
    InvalidToolJson { detail: String },
    #[error("{channel} payload truncated (exhausted max_payload_tokens={max_tokens}) before closing; split large edits or scripts into smaller incremental steps")]
    PayloadTruncated { channel: String, max_tokens: usize },
    #[error("unknown or sealed tool {tool:?}: {detail}")]
    IllegalToolCall { tool: String, detail: String },
    #[error("{tool} rejected: {detail}")]
    SupervisionRejected { tool: String, detail: String },
    #[error("path {path:?} lies outside actor workspace lease")]
    OutsideWorkspaceLease { path: String },
    #[error("invalid relative path: {0}")]
    InvalidPath(#[from] RelPathError),
    #[error("file or directory not found: {path:?}")]
    PathNotFound { path: String },
    #[error("edit old-text match failed in {path:?}: {detail}")]
    EditMatchFailed { path: String, detail: String },
    #[error("edit produced zero byte changes in {path:?}")]
    NoOpEdit { path: String },
    #[error("invalid regex pattern {pattern:?}: {detail}")]
    InvalidRegex { pattern: String, detail: String },
    #[error("fold script parse/eval error: {detail}")]
    InvalidFoldScript { detail: String },
    #[error("commit verification command failed (exit={exit_code:?}): {output_preview}")]
    CommitVerificationFailed {
        exit_code: Option<i32>,
        output_preview: String,
    },
    #[error("unknown checkpoint or turn target {target:?}")]
    UnknownRewindTarget { target: String },
    #[error("command timed out after {timeout_ms} ms")]
    CommandTimedOut { timeout_ms: u64 },
    #[error("tool I/O error in {op}{}: {detail}", path.as_deref().map(|p| format!(" on {p:?}")).unwrap_or_default())]
    ToolExecutionIo {
        op: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        errno: Option<i32>,
        detail: String,
    },
    #[error("repeated `{channel}` turn (turn {repeated_turn} duplicates turn {first_turn} at workspace version {state_version}): {detail}")]
    RepeatedTurnCycle {
        channel: String,
        first_turn: usize,
        repeated_turn: usize,
        state_version: u64,
        detail: String,
    },
    #[error("plain BPE encoding failure: {detail}")]
    PlainBpeEncoding { detail: String },
}

/// Fail-closed harness, schema-lowering, guest-wire, or `jj` repository error aborting the episode.
#[derive(Debug, Error)]
pub enum HarnessInternalError {
    #[error(transparent)]
    CoreProtocol(#[from] portia_core::CoreProtocolError),
    #[error(transparent)]
    TokenFraming(#[from] portia_core::exo::TokenFramingError),
    #[error(transparent)]
    ActorId(#[from] ActorIdError),
    #[error(transparent)]
    RelPath(#[from] RelPathError),
    #[error("schema or Held-Karp Lark lowering failure: {detail}")]
    SchemaLowering { detail: String },
    #[error("tokenizer initialization or plain-BPE encoding failure: {detail}")]
    Tokenizer { detail: String },
    #[error("invalid epistemic state transition: {detail}")]
    InvalidStateTransition { detail: String },
    #[error("guest frame error: {detail}")]
    GuestWireFrame { detail: String },
    #[error("guest transport I/O error: {0}")]
    GuestIo(#[from] std::io::Error),
    #[error("guest OS error in {op} (errno={errno:?}, path={path:?}): {message}")]
    GuestOs {
        op: std::borrow::Cow<'static, str>,
        errno: Option<i32>,
        path: Option<String>,
        message: String,
    },
    #[error("jj repository operation `{op}` failed: {detail}")]
    JjFailure {
        op: std::borrow::Cow<'static, str>,
        detail: String,
    },
    #[error(".safetensors sidecar error at {path}: {detail}")]
    SafetensorsSidecar { path: String, detail: String },
    #[error("JSON serialization failure: {0}")]
    Json(#[from] serde_json::Error),
}
