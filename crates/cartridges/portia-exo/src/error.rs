//! Typed `thiserror` v2 boundaries separating recoverable model-visible tool errors
//! (`ModelVisibleToolError`, rendered into `<|message_tool|>`) from fail-closed harness,
//! protocol, and sandbox errors (`HarnessInternalError`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use portia_sandbox::{ActorIdError, GuestToolError, RelPathError, SandboxError};

/// Recoverable tool-invocation or domain-validation failure surfaced back to the model inside
/// `<|message_tool|><|content_tool_error|>...<|end_message|>` without aborting the episode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelVisibleToolError {
    #[error("invalid tool invocation JSON: {detail}")]
    InvalidToolJson { detail: String },
    #[error(
        "{channel} payload truncated (exhausted max_payload_tokens={max_tokens}) before closing"
    )]
    PayloadTruncated { channel: String, max_tokens: usize },
    #[error("unknown or sealed tool {tool:?}: {detail}")]
    IllegalToolCall { tool: String, detail: String },
    #[error("{tool} rejected: {detail}")]
    #[serde(alias = "repeated_turn_cycle")]
    SupervisionRejected {
        #[serde(alias = "channel")]
        tool: String,
        detail: String,
    },
    #[error(
        "fork subtask {subtask:?} cannot override thinking effort ({requested_effort}) on `cached_clone` because `Thinking effort level:` is fixed in the cloned Byte-0 KV prefix; omit `effort` or use `doorway_fresh`"
    )]
    CachedCloneEffortOverride {
        subtask: String,
        requested_effort: portia_core::exo::TmlReasoningEffort,
    },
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
    #[error("plain BPE encoding failure: {detail}")]
    PlainBpeEncoding { detail: String },
}

/// Fail-closed harness, schema-lowering, guest-wire, or `jj` repository error aborting the episode.
#[derive(Debug, Error)]
pub enum HarnessInternalError {
    #[error(transparent)]
    Sandbox(#[from] SandboxError),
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

impl From<GuestToolError> for ModelVisibleToolError {
    fn from(err: GuestToolError) -> Self {
        match err {
            GuestToolError::IllegalToolCall { tool, detail } => {
                Self::IllegalToolCall { tool, detail }
            }
            GuestToolError::SupervisionRejected { tool, detail } => {
                Self::SupervisionRejected { tool, detail }
            }
            GuestToolError::OutsideWorkspaceLease { path } => Self::OutsideWorkspaceLease { path },
            GuestToolError::InvalidPath(err) => Self::InvalidPath(err),
            GuestToolError::PathNotFound { path } => Self::PathNotFound { path },
            GuestToolError::EditMatchFailed { path, detail } => {
                Self::EditMatchFailed { path, detail }
            }
            GuestToolError::NoOpEdit { path } => Self::NoOpEdit { path },
            GuestToolError::InvalidRegex { pattern, detail } => {
                Self::InvalidRegex { pattern, detail }
            }
            GuestToolError::CommitVerificationFailed {
                exit_code,
                output_preview,
            } => Self::CommitVerificationFailed {
                exit_code,
                output_preview,
            },
            GuestToolError::UnknownRewindTarget { target } => Self::UnknownRewindTarget { target },
            GuestToolError::CommandTimedOut { timeout_ms } => Self::CommandTimedOut { timeout_ms },
            GuestToolError::ToolExecutionIo {
                op,
                path,
                errno,
                detail,
            } => Self::ToolExecutionIo {
                op,
                path,
                errno,
                detail,
            },
        }
    }
}

#[test]
fn payload_truncation_does_not_add_coaching() {
    // Verify `PayloadTruncated` wire error contains zero prompt-stuffing coaching suffix (`Q-3b`):
    let trunc_msg = ModelVisibleToolError::PayloadTruncated {
        channel: "edit".to_string(),
        max_tokens: 4096,
    }
    .to_string();
    assert!(!trunc_msg.contains("split large edits"));
}
