//! `Inkling-2-Mini` / `Exo` native `tml_v0` wire vocabulary, `ExoChannel` tool identifiers,
//! inbound role envelopes, `ExoForkKind` KV boot policy, and snapshot/splice descriptors (`ADR-01`, `ADR-02`).

pub mod tml_v0;

pub use tml_v0::{
    validate_framed_wire, FramedWireTokens, MilliScalar, PlainBpeTokens, ReplaySuffixSpan,
    RoutedSpanBranch, SnapshotId, ThinkingSpanSpec, TmlReasoningEffort, TmlRouteTag,
    TmlToolCallWire, TokenFramingError, INKLING_NATURAL_VOCAB_LIMIT, INKLING_SWA_WINDOW_TOKENS,
    INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE, MAX_INKLING_THINKING_SPAN_TOKENS,
    TOK_CONTENT_IMAGE, TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_CONTENT_TOOL_ERROR,
    TOK_CONTENT_XML, TOK_END_MESSAGE, TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON,
    TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_MODEL, TOK_MESSAGE_SYSTEM, TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER, TOK_MODEL_END_SAMPLING,
};

use crate::CartridgeBank;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Static Byte-0 `<|message_system|>tool_declare<|content_xml|>...<|end_message|>` Wave-1 JSON
/// declaration (`0` KV-cache churn across turns; authoritative schema lowered in `portia-exo::schema`).
pub const EXO_TOOL_DECLARE_XML: &str = concat!(
    r#"[{"description":"Execute shell command (e.g. pytest -q) in workspace.","name":"bash","parameters":{"properties":{"cmd":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["cmd"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Run verify_cmd and seal jj checkpoint.","name":"commit","parameters":{"properties":{"message":{"type":"string"},"verify_cmd":{"type":"array"}},"required":["verify_cmd","message"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Apply exact old->new text edit or file write.","name":"edit","parameters":{"properties":{"edits":{"type":"array"},"new":{"type":"string"},"old":{"type":"string"},"path":{"type":"string"},"replace_all":{"type":"boolean"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Prune stale context spans via fold retention lenses.","name":"fold","parameters":{"properties":{"script":{"type":"string"}},"required":["script"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Read file line range or list directory entries.","name":"read","parameters":{"properties":{"hi":{"type":"integer"},"lo":{"type":"integer"},"path":{"type":"string"},"spans":{"type":"array"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Deliver final verified summary after green pytest or commit.","name":"respond","parameters":{"properties":{"changed_paths":{"type":"array"},"summary":{"type":"string"}},"required":["summary"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Restore jj workspace to prior checkpoint and crop dead-end turns.","name":"rewind","parameters":{"properties":{"lesson":{"type":"string"},"to_turn":{"type":"string"}},"required":["to_turn","lesson"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Regex search across workspace files.","name":"rg","parameters":{"properties":{"case_insensitive":{"type":"boolean"},"context_lines":{"type":"integer"},"glob":{"type":"string"},"max_hits":{"type":"integer"},"offset":{"type":"integer"},"pat":{"type":"string"},"path":{"type":"string"}},"required":["pat"],"type":"object"},"type":"function"}]"#,
);

/// Compact Byte-0 kernel reference card paired with [`EXO_TOOL_DECLARE_XML`].
pub const DEFAULT_EXO_KERNEL_CARD: &str = concat!(
    "Exo Coding VM (`jj` colocated workspace, native `tml_v0` tool protocol).\n",
    "- `read`: `{\"path\":\"dir_or_file\",\"lo\":1,\"hi\":80}` or `{\"spans\":[...]}` | `rg`: `{\"pat\":\"...\",\"path\":\".\"}`\n",
    "- `bash`: `{\"cmd\":\"pytest -q\"}` | `edit`: `{\"path\":\"...\",\"old\":\"...\",\"new\":\"...\"}`\n",
    "- `fold`: retention builder (`ctx.keep_goal().h2(\"Title\",\"...\").pin_file(\"a.py\",1,60).keep_last_turns(2).build()`)\n",
    "- `commit`: `{\"verify_cmd\":[\"pytest\",\"-q\"],\"message\":\"...\"}` | `rewind`: `{\"to_turn\":\"t2\",\"lesson\":\"...\"}`\n",
    "- `respond`: `{\"summary\":\"...\",\"changed_paths\":[...]}` (sealed until non-empty tracked diff passes verification)\n",
);

/// Logical `Exo` tool/action channel (`8` Wave-1 single-actor tools + Wave-2 supervision channels;
/// `0` synthetic `<|unused_*|>` token rewrites per `ADR-01`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoChannel {
    Fork = 0,
    Bash = 1,
    Rewind = 2,
    BroadcastPeer = 3,
    MsgSubagent = 4,
    MsgParent = 5,
    Respond = 6,
    Read = 7,
    Rg = 8,
    Edit = 9,
    Commit = 10,
    Escalate = 11,
    Fold = 12,
    Python = 13,
}

impl ExoChannel {
    pub const ALL: [Self; 14] = [
        Self::Fork,
        Self::Bash,
        Self::Rewind,
        Self::BroadcastPeer,
        Self::MsgSubagent,
        Self::MsgParent,
        Self::Respond,
        Self::Read,
        Self::Rg,
        Self::Edit,
        Self::Commit,
        Self::Escalate,
        Self::Fold,
        Self::Python,
    ];

    /// The 8 Wave-1 single-actor core tools (`ADR-02`).
    pub const WAVE1_TOOLS: [Self; 8] = [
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
    pub const fn const_eq(self, other: Self) -> bool {
        (self as u8) == (other as u8)
    }

    #[must_use]
    pub const fn is_wave1_tool(self) -> bool {
        matches!(
            self,
            Self::Read
                | Self::Rg
                | Self::Edit
                | Self::Bash
                | Self::Fold
                | Self::Commit
                | Self::Rewind
                | Self::Respond
        )
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fork => "fork",
            Self::Bash => "bash",
            Self::Rewind => "rewind",
            Self::BroadcastPeer => "broadcast_peer",
            Self::MsgSubagent => "msg_subagent",
            Self::MsgParent => "msg_parent",
            Self::Respond => "respond",
            Self::Read => "read",
            Self::Rg => "rg",
            Self::Edit => "edit",
            Self::Commit => "commit",
            Self::Escalate => "escalate",
            Self::Fold => "fold",
            Self::Python => "python",
        }
    }

    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fork" => Some(Self::Fork),
            "bash" => Some(Self::Bash),
            "rewind" => Some(Self::Rewind),
            "broadcast_peer" => Some(Self::BroadcastPeer),
            "msg_subagent" => Some(Self::MsgSubagent),
            "msg_parent" => Some(Self::MsgParent),
            "respond" => Some(Self::Respond),
            "read" => Some(Self::Read),
            "rg" => Some(Self::Rg),
            "edit" => Some(Self::Edit),
            "commit" => Some(Self::Commit),
            "escalate" => Some(Self::Escalate),
            "fold" => Some(Self::Fold),
            "python" => Some(Self::Python),
            _ => None,
        }
    }

    #[must_use]
    pub const fn plan_bank(self) -> CartridgeBank {
        CartridgeBank::ExoPlan(self)
    }

    #[must_use]
    pub const fn payload_bank(self) -> CartridgeBank {
        CartridgeBank::ExoPayload(self)
    }
}

impl fmt::Display for ExoChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Native `tml_v0` message role envelopes (`200000..200003`; `0` synthetic `<|unused_*|>` clones).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoRoleEnvelope {
    User,
    Model,
    System,
    Tool,
}

impl ExoRoleEnvelope {
    pub const ALL: [Self; 4] = [Self::User, Self::Model, Self::System, Self::Tool];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Model => "model",
            Self::System => "system",
            Self::Tool => "tool",
        }
    }

    #[must_use]
    pub const fn token_id(self) -> u32 {
        match self {
            Self::User => TOK_MESSAGE_USER,
            Self::Model => TOK_MESSAGE_MODEL,
            Self::System => TOK_MESSAGE_SYSTEM,
            Self::Tool => TOK_MESSAGE_TOOL,
        }
    }

    #[must_use]
    pub const fn token_str(self) -> &'static str {
        match self {
            Self::User => "<|message_user|>",
            Self::Model => "<|message_model|>",
            Self::System => "<|message_system|>",
            Self::Tool => "<|message_tool|>",
        }
    }
}

/// `FORK` subagent spawn topology and KV-boot discipline (`ADR-02`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoForkKind {
    #[default]
    Subtasks,
    Helper,
    Speculative,
}

impl ExoForkKind {
    #[must_use]
    pub const fn uses_doorway_fresh_boot(self) -> bool {
        match self {
            Self::Subtasks | Self::Helper => true,
            Self::Speculative => false,
        }
    }
}
