//! Core Wave-1 `ExoTool` sum types, Wave-2 `@scaffold` workspace capabilities (`ActorId`,
//! `WorkspaceLease`, `OwnedPathSet`), and typed tool request/outcome payloads (`ADR-02`, `ADR-09`).

use crate::error::{ActorIdError, ModelVisibleToolError, RelPathError};
use portia_core::exo::ExoChannel;
use portia_core::relay::protocol::InklingTmlV0Protocol;
use portia_core::{BoxedEnvError, EpisodeObservation, ObservationWireChunk};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

/// Witness container guaranteeing at least one element (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "Vec<T>", into = "Vec<T>")]
#[serde(bound(serialize = "T: Clone + Serialize", deserialize = "T: Deserialize<'de>"))]
pub struct NonEmptyVec<T>(Vec<T>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("NonEmptyVec requires at least one element")]
pub struct EmptyVecError;

impl<T> NonEmptyVec<T> {
    pub fn try_new(items: Vec<T>) -> Result<Self, EmptyVecError> {
        if items.is_empty() {
            Err(EmptyVecError)
        } else {
            Ok(Self(items))
        }
    }

    #[must_use]
    pub fn singleton(first: T) -> Self {
        Self(vec![first])
    }

    #[must_use]
    pub fn from_head_tail(first: T, rest: impl IntoIterator<Item = T>) -> Self {
        let mut v = vec![first];
        v.extend(rest);
        Self(v)
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

impl<T> TryFrom<Vec<T>> for NonEmptyVec<T> {
    type Error = EmptyVecError;

    fn try_from(items: Vec<T>) -> Result<Self, Self::Error> {
        Self::try_new(items)
    }
}

impl<T> From<NonEmptyVec<T>> for Vec<T> {
    fn from(v: NonEmptyVec<T>) -> Self {
        v.0
    }
}

/// The 8 Wave-1 single-actor core tools (`ADR-02`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoTool {
    Read,
    Rg,
    Edit,
    Bash,
    Fold,
    Commit,
    Rewind,
    Respond,
}

impl ExoTool {
    pub const ALL: [Self; 8] = [
        Self::Read,
        Self::Rg,
        Self::Edit,
        Self::Bash,
        Self::Fold,
        Self::Commit,
        Self::Rewind,
        Self::Respond,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Rg => "rg",
            Self::Edit => "edit",
            Self::Bash => "bash",
            Self::Fold => "fold",
            Self::Commit => "commit",
            Self::Rewind => "rewind",
            Self::Respond => "respond",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "read" => Some(Self::Read),
            "rg" => Some(Self::Rg),
            "edit" => Some(Self::Edit),
            "bash" => Some(Self::Bash),
            "fold" => Some(Self::Fold),
            "commit" => Some(Self::Commit),
            "rewind" => Some(Self::Rewind),
            "respond" => Some(Self::Respond),
            _ => None,
        }
    }

    #[must_use]
    pub const fn to_exo_channel(self) -> ExoChannel {
        match self {
            Self::Read => ExoChannel::Read,
            Self::Rg => ExoChannel::Rg,
            Self::Edit => ExoChannel::Edit,
            Self::Bash => ExoChannel::Bash,
            Self::Fold => ExoChannel::Fold,
            Self::Commit => ExoChannel::Commit,
            Self::Rewind => ExoChannel::Rewind,
            Self::Respond => ExoChannel::Respond,
        }
    }

    #[must_use]
    pub const fn from_exo_channel(ch: ExoChannel) -> Option<Self> {
        match ch {
            ExoChannel::Read => Some(Self::Read),
            ExoChannel::Rg => Some(Self::Rg),
            ExoChannel::Edit => Some(Self::Edit),
            ExoChannel::Bash => Some(Self::Bash),
            ExoChannel::Fold => Some(Self::Fold),
            ExoChannel::Commit => Some(Self::Commit),
            ExoChannel::Rewind => Some(Self::Rewind),
            ExoChannel::Respond => Some(Self::Respond),
            ExoChannel::Fork
            | ExoChannel::BroadcastPeer
            | ExoChannel::MsgSubagent
            | ExoChannel::MsgParent
            | ExoChannel::Escalate
            | ExoChannel::Python => None,
        }
    }
}

impl fmt::Display for ExoTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated actor path (`"root"` or `"impl/parser"`) bijecting losslessy onto Git-safe `jj`
/// bookmarks (`"exo/impl/parser.__exo"`) and flat directory workspace slugs (`"impl+parser"`, `ADR-02`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ActorId(String);

impl ActorId {
    pub const BOOKMARK_PREFIX: &'static str = "exo/";
    pub const BOOKMARK_SUFFIX: &'static str = ".__exo";

    pub fn new(raw: impl Into<String>) -> Result<Self, ActorIdError> {
        let s = raw.into();
        if s.is_empty() {
            return Err(ActorIdError::Empty);
        }
        if s.ends_with(Self::BOOKMARK_SUFFIX) {
            return Err(ActorIdError::ForbiddenSyntax {
                raw: s,
                detail: "reserved .__exo suffix".to_string(),
            });
        }
        for seg in s.split('/') {
            if seg.is_empty() {
                return Err(ActorIdError::EmptySegment { raw: s });
            }
            if seg == "." || seg == ".." || seg.starts_with('.') || seg.ends_with(".lock") {
                return Err(ActorIdError::ForbiddenSyntax {
                    raw: s,
                    detail: "dot or .lock segment forbidden in Git ref names".to_string(),
                });
            }
            if !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            {
                return Err(ActorIdError::ForbiddenSyntax {
                    raw: s,
                    detail: "segments must contain only [A-Za-z0-9_-]".to_string(),
                });
            }
        }
        Ok(Self(s))
    }

    #[must_use]
    pub fn root() -> Self {
        Self("root".to_string())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Git-ref-safe `jj` bookmark (`"impl/parser"` -> `"exo/impl/parser.__exo"`).
    #[must_use]
    pub fn to_jj_bookmark(&self) -> String {
        format!("{}{}{}", Self::BOOKMARK_PREFIX, self.0, Self::BOOKMARK_SUFFIX)
    }

    /// Inverse bijection from `"exo/impl/parser.__exo"` back to `ActorId`.
    pub fn from_jj_bookmark(bookmark: &str) -> Result<Self, ActorIdError> {
        let inner = bookmark
            .strip_prefix(Self::BOOKMARK_PREFIX)
            .and_then(|s| s.strip_suffix(Self::BOOKMARK_SUFFIX))
            .ok_or_else(|| ActorIdError::ForbiddenSyntax {
                raw: bookmark.to_string(),
                detail: "missing exo/... .__exo bookmark envelope".to_string(),
            })?;
        Self::new(inner)
    }

    /// Flat workspace directory slug (`"impl/parser"` -> `"impl+parser"`).
    #[must_use]
    pub fn to_workspace_slug(&self) -> String {
        self.0.replace('/', "+")
    }

    /// Inverse bijection from `"impl+parser"` back to `ActorId`.
    pub fn from_workspace_slug(slug: &str) -> Result<Self, ActorIdError> {
        if slug.contains('/') {
            return Err(ActorIdError::ForbiddenSyntax {
                raw: slug.to_string(),
                detail: "workspace slug must use `+` separator, not `/`".to_string(),
            });
        }
        Self::new(slug.replace('+', "/"))
    }
}

impl TryFrom<String> for ActorId {
    type Error = ActorIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<ActorId> for String {
    fn from(id: ActorId) -> Self {
        id.0
    }
}

impl fmt::Display for ActorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Zero-based turn identifier (`t0`, `t1`, ...).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TurnId(pub u32);

impl TurnId {
    #[must_use]
    pub fn to_slug(self) -> String {
        format!("t{}", self.0)
    }

    #[must_use]
    pub fn parse_slug(raw: &str) -> Option<Self> {
        let digits = raw.trim().strip_prefix('t')?;
        if digits.len() > 1 && digits.starts_with('0') {
            return None;
        }
        digits.parse::<u32>().ok().map(Self)
    }
}

impl fmt::Display for TurnId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

/// Sealed `jj` checkpoint handle pairing turn index, change/commit hex, and op-log ID.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CheckpointId {
    pub turn_id: TurnId,
    pub jj_change_id: String,
    pub jj_op_id: String,
}

/// Validated relative workspace path inside `/app` (no leading `/`, no `..`, no NUL).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct WorkspaceRelPath(String);

impl WorkspaceRelPath {
    pub fn new(raw: impl Into<String>) -> Result<Self, RelPathError> {
        let s = raw.into();
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(RelPathError::Empty);
        }
        if trimmed.starts_with('/') {
            return Err(RelPathError::AbsolutePath { raw: s });
        }
        if trimmed.contains('\0')
            || trimmed
                .split('/')
                .any(|seg| seg == ".." || (seg.is_empty() && trimmed != "."))
        {
            return Err(RelPathError::TraversalOrNul { raw: s });
        }
        Ok(Self(trimmed.to_string()))
    }

    #[must_use]
    pub fn root_dot() -> Self {
        Self(".".to_string())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for WorkspaceRelPath {
    type Error = RelPathError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<WorkspaceRelPath> for String {
    fn from(p: WorkspaceRelPath) -> Self {
        p.0
    }
}

impl fmt::Display for WorkspaceRelPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Capability-scoped write boundary for Wave-1 root (`Unrestricted`) and Wave-2 subagents (`ADR-02`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "paths", rename_all = "snake_case")]
pub enum OwnedPathSet {
    #[default]
    Unrestricted,
    Prefixes(BTreeSet<WorkspaceRelPath>),
}

impl OwnedPathSet {
    #[must_use]
    pub fn permits_write(&self, candidate: &WorkspaceRelPath) -> bool {
        match self {
            Self::Unrestricted => true,
            Self::Prefixes(prefixes) => prefixes.iter().any(|pfx| {
                pfx.as_str() == "."
                    || candidate.as_str() == pfx.as_str()
                    || candidate
                        .as_str()
                        .strip_prefix(pfx.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
            }),
        }
    }
}

/// Actor identity + write capability lease bound to a `JjSandbox` session (`ADR-02`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceLease {
    pub actor_id: ActorId,
    pub owned_paths: OwnedPathSet,
    pub read_only: bool,
}

impl Default for WorkspaceLease {
    fn default() -> Self {
        Self {
            actor_id: ActorId::root(),
            owned_paths: OwnedPathSet::Unrestricted,
            read_only: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineSpanSpec {
    pub path: WorkspaceRelPath,
    pub lo: Option<usize>,
    pub hi: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadRequest {
    pub spans: NonEmptyVec<LineSpanSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSpanExcerpt {
    pub path: WorkspaceRelPath,
    pub lo: usize,
    pub hi: usize,
    pub total_lines: usize,
    pub numbered_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadContinuation {
    pub path: WorkspaceRelPath,
    pub next_lo: usize,
    pub total_lines: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RgRequest {
    pub pat: String,
    pub path: WorkspaceRelPath,
    pub max_hits: usize,
    pub offset: usize,
    pub glob: Option<String>,
    pub case_insensitive: bool,
    pub context_lines: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SingleFileEdit {
    pub path: WorkspaceRelPath,
    pub old: String,
    pub new: String,
    pub replace_all: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditRequest {
    pub edits: NonEmptyVec<SingleFileEdit>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BashRequest {
    pub cmd: String,
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldRequest {
    pub script: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitRequest {
    pub message: String,
    pub verify_cmd: NonEmptyVec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewindRequest {
    pub to_turn: TurnId,
    pub lesson: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RespondRequest {
    pub summary: String,
    pub changed_paths: Vec<WorkspaceRelPath>,
}

/// Validated Wave-1 tool call decoded from `TmlToolCallWire`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case")]
pub enum ExoToolCall {
    Read(ReadRequest),
    Rg(RgRequest),
    Edit(EditRequest),
    Bash(BashRequest),
    Fold(FoldRequest),
    Commit(CommitRequest),
    Rewind(RewindRequest),
    Respond(RespondRequest),
}

impl ExoToolCall {
    #[must_use]
    pub const fn tool(&self) -> ExoTool {
        match self {
            Self::Read(_) => ExoTool::Read,
            Self::Rg(_) => ExoTool::Rg,
            Self::Edit(_) => ExoTool::Edit,
            Self::Bash(_) => ExoTool::Bash,
            Self::Fold(_) => ExoTool::Fold,
            Self::Commit(_) => ExoTool::Commit,
            Self::Rewind(_) => ExoTool::Rewind,
            Self::Respond(_) => ExoTool::Respond,
        }
    }
}

/// Structured execution outcome of an [`ExoToolCall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExoToolOutcome {
    Ok {
        tool: ExoTool,
        rendered_wire_body: String,
        tracked_tree_mutated: bool,
        tracked_diff_nonempty_vs_base: bool,
        verification_passed: bool,
        touched_paths: Vec<WorkspaceRelPath>,
    },
    ModelError {
        tool: ExoTool,
        error: ModelVisibleToolError,
    },
}

impl ExoToolOutcome {
    #[must_use]
    pub const fn tool(&self) -> ExoTool {
        match self {
            Self::Ok { tool, .. } | Self::ModelError { tool, .. } => *tool,
        }
    }

    /// True when `self` is an `Ok` `Bash` outcome whose command exited with status `0`,
    /// regardless of whether the command also mutated tracked files (`tracked_tree_mutated`).
    #[must_use]
    pub fn bash_command_succeeded(&self) -> bool {
        match self {
            Self::Ok {
                tool: ExoTool::Bash,
                rendered_wire_body,
                verification_passed,
                ..
            } => *verification_passed || rendered_wire_body.starts_with("exit_code=Some(0)"),
            Self::Ok { .. } | Self::ModelError { .. } => false,
        }
    }
}

/// Canonical CRLF + `tml_v0` `"<|"` control-token normalizer shared across live wire observation
/// prefill (`ExoToolOutcome::format_wire_chunk`) and `ContextTree` token-tape framing (`ADR-08`).
#[must_use]
pub fn normalize_exo_wire_body(text: &str) -> String {
    let lf = if text.contains("\r\n") {
        std::borrow::Cow::Owned(text.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(text)
    };
    if lf.contains("<|") {
        lf.replace("<|", "<\u{200b}|")
    } else {
        lf.into_owned()
    }
}

impl EpisodeObservation<InklingTmlV0Protocol> for ExoToolOutcome {
    fn event_id(&self) -> &str {
        self.tool().as_str()
    }

    fn mode(&self) -> ExoChannel {
        self.tool().to_exo_channel()
    }

    fn is_ok(&self) -> bool {
        match self {
            Self::Ok { .. } => true,
            Self::ModelError { .. } => false,
        }
    }

    fn error_message(&self) -> Option<&str> {
        match self {
            Self::Ok { .. } => None,
            Self::ModelError { .. } => Some("model_visible_tool_error"),
        }
    }

    fn rows_affected(&self) -> usize {
        match self {
            Self::Ok {
                tracked_tree_mutated,
                touched_paths,
                ..
            } => {
                if *tracked_tree_mutated {
                    touched_paths.len().max(1)
                } else {
                    0
                }
            }
            Self::ModelError { .. } => 0,
        }
    }

    fn has_ask_reply(&self) -> bool {
        false
    }

    fn is_chat_continuation(&self) -> bool {
        matches!(
            self,
            Self::Ok {
                tool: ExoTool::Respond,
                ..
            }
        )
    }

    fn format_wire_chunk(&self) -> Result<ObservationWireChunk, BoxedEnvError> {
        let raw = match self {
            Self::Ok {
                tool,
                rendered_wire_body,
                ..
            } => {
                let safe_body = normalize_exo_wire_body(rendered_wire_body);
                format!(
                    "<|message_tool|>{}<|content_text|>{safe_body}<|end_message|>",
                    tool.as_str()
                )
            }
            Self::ModelError { tool: _, error } => {
                let safe_err = normalize_exo_wire_body(&error.to_string());
                format!("<|message_tool|><|content_tool_error|>{safe_err}<|end_message|>")
            }
        };
        Ok(ObservationWireChunk::from_verbatim_envelope(raw))
    }
}
