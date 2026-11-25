//! Canonical `13`-opcode `ExoToolCall` sum types (`ExoChannel`), workspace capabilities
//! (`ActorId`, `WorkspaceLease`, `OwnedPathSet`), recursive `Fork` / supervision contracts
//! (`ForkBootMode`, `SubtaskSpec`), and typed tool request/outcome payloads.

use crate::error::{ActorIdError, ModelVisibleToolError, RelPathError};
use portia_core::exo::{ExoChannel, ExoForkKind};
use portia_core::relay::protocol::InklingExoIsaProtocol;
use portia_core::{BoxedEnvError, EpisodeObservation, ExoRoleStance, ObservationWireChunk};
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

/// Validated actor path (`"root"` or `"impl/parser"`) bijecting losslessly onto Git-safe `jj`
/// bookmarks (`"exo/impl/parser.__exo"`) and flat directory workspace slugs (`"impl+parser"`).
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
        if trimmed.contains('\0') {
            return Err(RelPathError::TraversalOrNul { raw: s });
        }
        let without_trailing = if trimmed.len() > 1 {
            trimmed.strip_suffix('/').unwrap_or(trimmed)
        } else {
            trimmed
        };
        if without_trailing.ends_with('/') {
            return Err(RelPathError::TraversalOrNul { raw: s });
        }
        let mut normalized_segs = Vec::new();
        let mut allow_leading_dot = true;
        for seg in without_trailing.split('/') {
            if seg.is_empty() || seg == ".." {
                return Err(RelPathError::TraversalOrNul { raw: s });
            }
            if seg == "." {
                if allow_leading_dot {
                    continue;
                }
                return Err(RelPathError::TraversalOrNul { raw: s });
            }
            allow_leading_dot = false;
            normalized_segs.push(seg);
        }
        let canon = if normalized_segs.is_empty() {
            ".".to_string()
        } else {
            normalized_segs.join("/")
        };
        Ok(Self(canon))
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

/// Capability-scoped write boundary for root (`Unrestricted`) and isolated subagents (`Prefixes`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "paths", rename_all = "snake_case")]
pub enum OwnedPathSet {
    #[default]
    Unrestricted,
    Prefixes(BTreeSet<WorkspaceRelPath>),
}

impl OwnedPathSet {
    #[must_use]
    pub fn has_any_writable_path(&self) -> bool {
        match self {
            Self::Unrestricted => true,
            Self::Prefixes(prefixes) => !prefixes.is_empty(),
        }
    }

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

    /// Check monotonic capability inclusion (`self ⊆ parent`), returning `Err(witness_path)`
    /// for the first subtree prefix in `self` that exceeds `parent`.
    pub fn check_subset_of(&self, parent: &Self) -> Result<(), WorkspaceRelPath> {
        match (self, parent) {
            (Self::Prefixes(c_set), _) if c_set.is_empty() => Ok(()),
            (_, Self::Unrestricted) => Ok(()),
            (Self::Unrestricted, Self::Prefixes(_)) => {
                let root = WorkspaceRelPath::root_dot();
                if parent.permits_write(&root) {
                    Ok(())
                } else {
                    Err(root)
                }
            }
            (Self::Prefixes(c_set), Self::Prefixes(_)) => {
                if let Some(violation) = c_set.iter().find(|p| !parent.permits_write(p)) {
                    Err(violation.clone())
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// Actor identity + write capability lease bound to a `JjSandbox` session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceLease {
    pub actor_id: ActorId,
    pub owned_paths: OwnedPathSet,
    pub read_only: bool,
}

impl WorkspaceLease {
    /// True when this actor lease permits writing at least one workspace path (`!read_only` and
    /// `owned_paths` is not `Prefixes({})`).
    #[must_use]
    pub fn has_writable_paths(&self) -> bool {
        !self.read_only && self.owned_paths.has_any_writable_path()
    }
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

/// KV-cache boot discipline when spawning a child actor via `ExoChannel::Fork`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ForkBootMode {
    CachedClone {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        boot_trim_script: Option<String>,
    },
    #[default]
    DoorwayFresh,
}

/// Single isolated subagent commission inside [`ForkRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtaskSpec {
    pub name: String,
    pub role_stance: ExoRoleStance,
    pub boot_mode: ForkBootMode,
    pub owned_paths: OwnedPathSet,
    pub contract: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkRequest {
    pub kind: ExoForkKind,
    pub subtasks: NonEmptyVec<SubtaskSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsgSubagentRequest {
    pub to: NonEmptyVec<ActorId>,
    pub directive: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grant_paths: Vec<WorkspaceRelPath>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsgParentRequest {
    pub intent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sig: Option<String>,
    #[serde(default)]
    pub blocking: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscalateRequest {
    pub blocker: String,
    pub options: NonEmptyVec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonRequest {
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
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

mod rewind_turn_id_serde {
    use super::TurnId;
    use serde::{de, Deserialize, Deserializer, Serializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RewindTurnIdWire {
        Slug(String),
        Index(u32),
    }

    pub fn serialize<S: Serializer>(turn_id: &TurnId, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&turn_id.to_slug())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<TurnId, D::Error> {
        match RewindTurnIdWire::deserialize(deserializer)? {
            RewindTurnIdWire::Slug(raw) => TurnId::parse_slug(&raw).ok_or_else(|| {
                de::Error::custom(format!("invalid rewind turn slug {raw:?}; expected t0, t1, ..."))
            }),
            RewindTurnIdWire::Index(idx) => Ok(TurnId(idx)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewindRequest {
    #[serde(with = "rewind_turn_id_serde")]
    pub to_turn: TurnId,
    pub lesson: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RespondRequest {
    pub summary: String,
    pub changed_paths: Vec<WorkspaceRelPath>,
}

/// Canonical `13`-opcode validated tool call decoded from `InklingExoIsaProtocol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "channel", content = "args", rename_all = "snake_case")]
pub enum ExoToolCall {
    Read(ReadRequest),
    Rg(RgRequest),
    Edit(EditRequest),
    Bash(BashRequest),
    Python(PythonRequest),
    Fold(FoldRequest),
    Commit(CommitRequest),
    Rewind(RewindRequest),
    Fork(ForkRequest),
    MsgSubagent(MsgSubagentRequest),
    MsgParent(MsgParentRequest),
    Escalate(EscalateRequest),
    Respond(RespondRequest),
}

impl ExoToolCall {
    #[must_use]
    pub const fn channel(&self) -> ExoChannel {
        match self {
            Self::Read(_) => ExoChannel::Read,
            Self::Rg(_) => ExoChannel::Rg,
            Self::Edit(_) => ExoChannel::Edit,
            Self::Bash(_) => ExoChannel::Bash,
            Self::Python(_) => ExoChannel::Python,
            Self::Fold(_) => ExoChannel::Fold,
            Self::Commit(_) => ExoChannel::Commit,
            Self::Rewind(_) => ExoChannel::Rewind,
            Self::Fork(_) => ExoChannel::Fork,
            Self::MsgSubagent(_) => ExoChannel::MsgSubagent,
            Self::MsgParent(_) => ExoChannel::MsgParent,
            Self::Escalate(_) => ExoChannel::Escalate,
            Self::Respond(_) => ExoChannel::Respond,
        }
    }
}

/// Structured execution outcome of an [`ExoToolCall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExoToolOutcome {
    Ok {
        channel: ExoChannel,
        rendered_wire_body: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        tracked_tree_mutated: bool,
        tracked_diff_nonempty_vs_base: bool,
        verification_passed: bool,
        touched_paths: Vec<WorkspaceRelPath>,
    },
    ModelError {
        channel: ExoChannel,
        error: ModelVisibleToolError,
    },
}

impl ExoToolOutcome {
    #[must_use]
    pub const fn channel(&self) -> ExoChannel {
        match self {
            Self::Ok { channel, .. } | Self::ModelError { channel, .. } => *channel,
        }
    }

    /// True when `self` is an `Ok` `Bash` or `Python` outcome whose process exited with status `0`,
    /// regardless of whether the process also mutated tracked files (`tracked_tree_mutated`).
    #[must_use]
    pub const fn command_succeeded(&self) -> bool {
        match self {
            Self::Ok {
                channel: ExoChannel::Bash | ExoChannel::Python,
                exit_code,
                verification_passed,
                ..
            } => matches!(exit_code, Some(0)) || *verification_passed,
            Self::Ok {
                channel:
                    ExoChannel::Fork
                    | ExoChannel::Rewind
                    | ExoChannel::MsgSubagent
                    | ExoChannel::MsgParent
                    | ExoChannel::Respond
                    | ExoChannel::Read
                    | ExoChannel::Rg
                    | ExoChannel::Edit
                    | ExoChannel::Commit
                    | ExoChannel::Escalate
                    | ExoChannel::Fold,
                ..
            }
            | Self::ModelError { .. } => false,
        }
    }

    /// Format the `Plate 24B` inner body (`[t{turn} op={ch} kv={seq_len}]\n{body}`) shared across
    /// `Ok` (`<|content_text|>`) and `ModelError` (`<|content_tool_error|>`).
    #[must_use]
    pub fn format_plate24b_payload(&self, turn: TurnId, kv_seq_len: usize) -> String {
        let ch = self.channel().as_str();
        let raw_body = match self {
            Self::Ok {
                rendered_wire_body, ..
            } => normalize_exo_wire_body(rendered_wire_body),
            Self::ModelError { error, .. } => normalize_exo_wire_body(&error.to_string()),
        };
        if raw_body.is_empty() {
            format!("[{turn} op={ch} kv={kv_seq_len}]")
        } else {
            format!("[{turn} op={ch} kv={kv_seq_len}]\n{raw_body}")
        }
    }

    /// Format the complete `Plate 24B` wire envelope with empty pre-delimiter:
    /// - `Ok`: `<|message_tool|><|content_text|>[t{turn} op={ch} kv={seq_len}]\n{body}<|end_message|>`
    /// - `ModelError`: `<|message_tool|><|content_tool_error|>[t{turn} op={ch} kv={seq_len}]\n{err}<|end_message|>`
    #[must_use]
    pub fn format_plate24b_wire_envelope(&self, turn: TurnId, kv_seq_len: usize) -> String {
        let payload = self.format_plate24b_payload(turn, kv_seq_len);
        match self {
            Self::Ok { .. } => format!("<|message_tool|><|content_text|>{payload}<|end_message|>"),
            Self::ModelError { .. } => {
                format!("<|message_tool|><|content_tool_error|>{payload}<|end_message|>")
            }
        }
    }
}

/// Canonical CRLF + `tml_v0` `"<|"` control-token normalizer shared across live wire observation
/// prefill (`ExoToolOutcome::format_wire_chunk`) and `ContextTree` token-tape framing.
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

fn strip_leading_env_and_wrappers<'a>(mut words: &'a [&'a str]) -> &'a [&'a str] {
    loop {
        let Some(&first) = words.first() else {
            return words;
        };
        if first.contains('=')
            && !first.starts_with('-')
            && !first.starts_with('/')
            && !first.starts_with('.')
        {
            words = &words[1..];
            continue;
        }
        match first {
            "env" | "nohup" | "time" | "nice" | "command" | "stdbuf" => {
                words = &words[1..];
                while let Some(&flag) = words.first() {
                    if flag.starts_with('-') || flag.contains('=') {
                        words = &words[1..];
                    } else {
                        break;
                    }
                }
            }
            "timeout" => {
                words = &words[1..];
                while let Some(&flag) = words.first() {
                    if flag.starts_with('-') {
                        words = &words[1..];
                    } else {
                        break;
                    }
                }
                if words.len() > 1 {
                    words = &words[1..];
                }
            }
            "uv" | "poetry" | "pdm" | "pipenv" | "hatch" => {
                if words.get(1).copied() == Some("run") {
                    words = &words[2..];
                    while let Some(&flag) = words.first() {
                        if flag.starts_with('-') {
                            words = &words[1..];
                        } else {
                            break;
                        }
                    }
                } else {
                    break;
                }
            }
            "bundle" if words.get(1).copied() == Some("exec") => {
                words = &words[2..];
            }
            "npx" | "pnpx" | "bunx" => {
                words = &words[1..];
                while let Some(&flag) = words.first() {
                    if flag.starts_with('-') {
                        words = &words[1..];
                    } else {
                        break;
                    }
                }
            }
            _ => break,
        }
    }
    words
}

fn split_shell_subcommands(cmd: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let bytes = cmd.as_bytes();
    let mut idx = 0usize;
    let mut quote: Option<u8> = None;

    while idx < bytes.len() {
        let b = bytes[idx];
        if let Some(q) = quote {
            if b == b'\\' && q == b'"' && idx + 1 < bytes.len() {
                idx += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            idx += 1;
            continue;
        }
        match b {
            b'\'' | b'"' => {
                quote = Some(b);
                idx += 1;
            }
            b'\\' if idx + 1 < bytes.len() => {
                idx += 2;
            }
            b';' | b'\n' => {
                parts.push(&cmd[start..idx]);
                idx += 1;
                start = idx;
            }
            b'&' | b'|' => {
                parts.push(&cmd[start..idx]);
                if idx + 1 < bytes.len() && bytes[idx + 1] == b {
                    idx += 2;
                } else {
                    idx += 1;
                }
                start = idx;
            }
            _ => {
                idx += 1;
            }
        }
    }
    if start <= cmd.len() {
        parts.push(&cmd[start..]);
    }
    parts
}

fn is_python_prog_basename(base: &str) -> bool {
    base == "python"
        || base == "python3"
        || base == "pypy"
        || base == "pypy3"
        || (base.starts_with("python3.") && base[8..].bytes().all(|b| b.is_ascii_digit()))
}

fn bash_segment_is_verification(raw_seg: &str) -> bool {
    let seg = raw_seg
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim();
    if seg.is_empty() || seg.starts_with('#') {
        return false;
    }
    let words: Vec<&str> = seg.split_whitespace().collect();
    let words = strip_leading_env_and_wrappers(&words);
    let Some(&prog_raw) = words.first() else {
        return false;
    };
    let base = prog_raw.rsplit('/').next().unwrap_or(prog_raw);

    // Unwrap `sh -c "..."` / `bash -lc "..."`
    if matches!(base, "sh" | "bash" | "dash" | "zsh") {
        if let Some(c_pos) = words
            .iter()
            .position(|w| w.starts_with('-') && w.contains('c'))
        {
            if c_pos + 1 < words.len() {
                if let Some(pos) = seg.find(words[c_pos]) {
                    let after = seg[pos + words[c_pos].len()..].trim();
                    let unquoted = after
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .or_else(|| after.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                        .unwrap_or(after);
                    return is_explicit_bash_verification_cmd(unquoted);
                }
            }
        }
        return words.get(1).is_some_and(|script| {
            let b = script.rsplit('/').next().unwrap_or(script);
            b.starts_with("test") || b.ends_with("test.sh") || b.contains("check")
        });
    }

    if matches!(
        base,
        "pytest"
            | "py.test"
            | "tox"
            | "nox"
            | "nose"
            | "nose2"
            | "mypy"
            | "pyright"
            | "flake8"
            | "vitest"
            | "jest"
            | "mocha"
            | "ava"
            | "ctest"
            | "phpunit"
            | "rspec"
            | "golangci-lint"
            | "tsc"
            | "shellcheck"
    ) {
        return true;
    }

    if base.ends_with(".test")
        || base.starts_with("test_")
        || (base.ends_with("_test") && prog_raw.contains('/'))
    {
        return true;
    }

    if base == "ruff" {
        return words.get(1).copied() == Some("check");
    }

    if is_python_prog_basename(base) {
        let mut idx = 1usize;
        while idx < words.len() {
            match words[idx] {
                "-m" => {
                    if let Some(&mod_name) = words.get(idx + 1) {
                        return matches!(
                            mod_name,
                            "pytest"
                                | "unittest"
                                | "doctest"
                                | "py_compile"
                                | "compileall"
                                | "mypy"
                                | "pyright"
                                | "flake8"
                                | "nose"
                                | "nose2"
                                | "tox"
                                | "nox"
                                | "coverage"
                        ) || mod_name.starts_with("test")
                            || mod_name.ends_with("_test")
                            || mod_name.contains(".test");
                    }
                    return false;
                }
                "-c" => {
                    if let Some(c_pos) = seg.find("-c") {
                        let code_part = seg[c_pos + 2..].trim();
                        let unquoted = code_part
                            .strip_prefix('"')
                            .and_then(|s| s.strip_suffix('"'))
                            .or_else(|| {
                                code_part
                                    .strip_prefix('\'')
                                    .and_then(|s| s.strip_suffix('\''))
                            })
                            .unwrap_or(code_part);
                        return is_explicit_python_verification_source(unquoted);
                    }
                    return false;
                }
                flag if flag.starts_with('-') => {
                    idx += 1;
                }
                script => {
                    let s_clean = script.trim_matches(|c| c == '"' || c == '\'');
                    let s_base = s_clean.rsplit('/').next().unwrap_or(s_clean);
                    return s_base.starts_with("test_")
                        || s_base.ends_with("_test.py")
                        || s_base == "test.py"
                        || s_base == "runtests.py"
                        || (s_base == "manage.py" && words.get(idx + 1).copied() == Some("test"))
                        || (s_base == "setup.py"
                            && matches!(words.get(idx + 1).copied(), Some("test" | "pytest")))
                        || s_clean.starts_with("tests/")
                        || s_clean.contains("/tests/");
                }
            }
        }
        return false;
    }

    match base {
        "cargo" => words
            .iter()
            .skip(1)
            .find(|w| !w.starts_with('-') && !w.starts_with('+'))
            .is_some_and(|&sub| matches!(sub, "test" | "nextest" | "check" | "clippy")),
        "rustc" => words.contains(&"--test"),
        "go" => matches!(words.get(1).copied(), Some("test" | "vet")),
        "npm" | "pnpm" | "yarn" | "bun" | "deno" => {
            let sub = words.get(1).copied().unwrap_or("");
            if matches!(sub, "test" | "tst" | "t" | "check" | "typecheck")
                || sub.starts_with("test:")
            {
                return true;
            }
            if sub == "run" {
                return words.get(2).is_some_and(|s| {
                    s.starts_with("test")
                        || s.ends_with(":test")
                        || s.contains("check")
                        || s.contains("lint")
                });
            }
            false
        }
        "playwright" => words.get(1).copied() == Some("test"),
        "cypress" => words.get(1).copied() == Some("run"),
        "make" | "gmake" | "ninja" | "just" => words.iter().skip(1).any(|w| {
            !w.starts_with('-')
                && !w.contains('=')
                && (w.contains("test") || w.contains("check") || *w == "verify")
        }),
        "meson" | "bazel" | "bazelisk" | "buck2" | "dotnet" | "mix" | "swift" => {
            words.get(1).copied() == Some("test")
        }
        "zig" => words.get(1).copied() == Some("test")
            || (words.get(1).copied() == Some("build") && words.contains(&"test")),
        "gradle" | "./gradlew" | "gradlew" | "mvn" | "./mvnw" | "mvnw" => words
            .iter()
            .skip(1)
            .any(|w| matches!(*w, "test" | "check" | "verify")),
        "rake" => words
            .iter()
            .skip(1)
            .any(|w| matches!(*w, "test" | "spec") || w.starts_with("test:")),
        _ => false,
    }
}

/// True iff `cmd` invokes an explicit test, typecheck, or compilation-verification runner
/// (`pytest`, `cargo test/nextest/check`, `go test`, `npm/pnpm/yarn/bun test`, `vitest`, `jest`,
/// `mocha`, `ctest`, `make test/check`, `python -m unittest/py_compile`, or `python -c "assert ..."`),
/// rather than exploratory shell inspection (`ls`, `git diff`, `rg -q`, `cat`, `echo`, `true`).
#[must_use]
pub fn is_explicit_bash_verification_cmd(cmd: &str) -> bool {
    split_shell_subcommands(cmd)
        .into_iter()
        .any(bash_segment_is_verification)
}

fn contains_ident_token(line: &str, needle: &str) -> bool {
    let bytes = line.as_bytes();
    let n_bytes = needle.as_bytes();
    if n_bytes.is_empty() || bytes.len() < n_bytes.len() {
        return false;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut idx = 0usize;
    let mut quote: Option<u8> = None;
    while idx < bytes.len() {
        let b = bytes[idx];
        if let Some(q) = quote {
            if b == b'\\' && idx + 1 < bytes.len() {
                idx += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            idx += 1;
            continue;
        }
        if b == b'#' {
            break;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            idx += 1;
            continue;
        }
        if idx + n_bytes.len() <= bytes.len() && &bytes[idx..idx + n_bytes.len()] == n_bytes {
            let prev_ok = idx == 0 || !is_ident(bytes[idx - 1]);
            let next_ok =
                idx + n_bytes.len() == bytes.len() || !is_ident(bytes[idx + n_bytes.len()]);
            if prev_ok && next_ok {
                return true;
            }
        }
        idx += 1;
    }
    false
}

/// True iff `source` executes an explicit verification check (`assert`, `pytest`, `unittest`,
/// `doctest`, `py_compile`, `compileall`, or `AssertionError`), rather than exploratory REPL
/// inspection (`print(...)`, bare dict/list literals, `os.listdir`).
#[must_use]
pub fn is_explicit_python_verification_source(source: &str) -> bool {
    for raw_line in source.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.contains("from tests.") || trimmed.contains("import tests.") {
            return true;
        }
        for needle in [
            "assert",
            "pytest",
            "unittest",
            "doctest",
            "py_compile",
            "compileall",
            "AssertionError",
        ] {
            if contains_ident_token(trimmed, needle) {
                return true;
            }
        }
    }
    false
}

impl EpisodeObservation<InklingExoIsaProtocol> for ExoToolOutcome {
    fn event_id(&self) -> &str {
        self.channel().as_str()
    }

    fn mode(&self) -> ExoChannel {
        self.channel()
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
                channel: ExoChannel::Respond,
                ..
            }
        )
    }

    fn format_wire_chunk(&self) -> Result<ObservationWireChunk, BoxedEnvError> {
        Ok(ObservationWireChunk::from_verbatim_envelope(
            self.format_plate24b_wire_envelope(TurnId(0), 0),
        ))
    }
}
