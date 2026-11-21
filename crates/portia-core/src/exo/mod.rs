//! `Inkling-2-Mini` / `Exo` 14-opcode single-token ISA, inbound role envelopes,
//! `ExoForkKind` KV boot policy (`DoorwayFreshBoot` vs `CpuPagedKvClone`), and SWA splice types.

use crate::CartridgeBank;
use serde::{Deserialize, Serialize};
use std::fmt;

pub const INKLING_VOCAB_SIZE: usize = 201_024;
pub const INKLING_UNPADDED_VOCAB_SIZE: usize = 200_058;
pub const INKLING_COLLAR_TOKENS: usize = 4;
pub const INKLING_SWA_WINDOW_TOKENS: usize = 1_024;

pub const TOK_MESSAGE_USER: u32 = 200_000;
pub const TOK_MESSAGE_MODEL: u32 = 200_001;
pub const TOK_MESSAGE_SYSTEM: u32 = 200_002;
pub const TOK_MESSAGE_TOOL: u32 = 200_003;
pub const TOK_CONTENT_TEXT: u32 = 200_004;
pub const TOK_MODEL_END_SAMPLING: u32 = 200_006;
pub const TOK_CONTENT_THINKING: u32 = 200_008;
pub const TOK_END_MESSAGE: u32 = 200_010;
pub const TOK_CONTENT_XML: u32 = 200_024;
pub const TOK_INVOKE_TOOL_JSON: u32 = 200_049;
/// Reserved by `Inkling2Processor` (`image_token = <|unused_200054|>`). Never allocate for ISA!
pub const TOK_IMAGE_PLACEHOLDER: u32 = 200_054;
pub const TOK_INVOKE_TOOL_TEXT: u32 = 200_057;

/// Static Byte-0 `<|message_system|>tool_declare<|content_xml|>...<|end_message|>` JSON payload
/// declaring all 14 `ExoChannel` opcodes once per session (`0` KV-cache churn across turns).
pub const EXO_TOOL_DECLARE_XML: &str = concat!(
    r#"[{"description":"Execute shell command (e.g. pytest -q) in workspace.","name":"bash","parameters":{"properties":{"cmd":{"type":"string"}},"required":["cmd"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Broadcast discovered interface fact to sibling subagents.","name":"broadcast_peer","parameters":{"properties":{"fact":{"type":"string"},"ref_path":{"type":"string"},"topic":{"type":"string"}},"required":["topic","fact"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Run verify_cmd and seal jj checkpoint.","name":"commit","parameters":{"properties":{"message":{"type":"string"},"verify_cmd":{"type":"array"}},"required":["verify_cmd","message"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Apply exact old->new text edit or file write.","name":"edit","parameters":{"properties":{"edits":{"type":"array"},"new":{"type":"string"},"old":{"type":"string"},"path":{"type":"string"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Stop and report mutually contradictory specification constraints.","name":"escalate","parameters":{"properties":{"blocker":{"type":"string"},"options":{"type":"array"}},"required":["blocker","options"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Prune stale context spans via Python ctx lenses (del ctx..., ctx...slice).","name":"fold","parameters":{"properties":{"script":{"type":"string"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Spawn parallel jj-isolated subagents on disjoint owned_paths.","name":"fork","parameters":{"properties":{"kind":{"type":"string"},"subtasks":{"type":"array"}},"required":["subtasks"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Request shared component/signature from supervisor.","name":"msg_parent","parameters":{"properties":{"blocking":{"type":"boolean"},"intent":{"type":"string"},"sig":{"type":"string"},"symbol":{"type":"string"}},"required":["intent","symbol","sig"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Send directive and optional path grants to active subagents.","name":"msg_subagent","parameters":{"properties":{"directive":{"type":"string"},"grant_paths":{"type":"array"},"to":{"type":"array"}},"required":["to","directive"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Execute stateful Python REPL cell.","name":"python","parameters":{"properties":{"source":{"type":"string"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Read file line range or list directory entries.","name":"read","parameters":{"properties":{"hi":{"type":"integer"},"lo":{"type":"integer"},"path":{"type":"string"},"spans":{"type":"array"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Deliver final verified summary after green pytest or commit.","name":"respond","parameters":{"properties":{"changed_paths":{"type":"array"},"summary":{"type":"string"}},"required":["summary"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Restore jj workspace to prior checkpoint and crop dead-end turns.","name":"rewind","parameters":{"properties":{"lesson":{"type":"string"},"to_turn":{"type":"string"}},"required":["to_turn","lesson"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Regex search across workspace files.","name":"rg","parameters":{"properties":{"max_hits":{"type":"integer"},"pat":{"type":"string"},"path":{"type":"string"}},"required":["pat"],"type":"object"},"type":"function"}]"#,
);

/// Compact Byte-0 kernel reference card paired with [`EXO_TOOL_DECLARE_XML`].
pub const DEFAULT_EXO_KERNEL_CARD: &str = concat!(
    "Exo Actor-VM (`jj` colocated workspace, 1024-tok SWA). All 14 opcodes above are live single-token channels.\n",
    "- `read`: `{\"path\":\"dir_or_file\",\"lo\":1,\"hi\":80}` or `{\"spans\":[...]}` | `rg`: `{\"pat\":\"...\",\"path\":\".\"}`\n",
    "- `bash`: `{\"cmd\":\"pytest -q\"}` | `python`: Python REPL statements | `edit`: `{\"path\":\"...\",\"old\":\"...\",\"new\":\"...\"}`\n",
    "- `fold`: Python `ctx` statements (`del ctx.t4[\"a.py\"]`, `ctx.t4[\"b.py\"].slice(lo,hi)`, `del ctx[\"*\"].think[:-1]`)\n",
    "- `commit`: `{\"verify_cmd\":[\"pytest\",\"-q\"],\"message\":\"...\"}` (runs verify_cmd & seals `jj` checkpoint) | `rewind`: `{\"to_turn\":\"t2\",\"lesson\":\"...\"}`\n",
    "- `fork`: `{\"subtasks\":[{\"name\":\"...\",\"owned_paths\":[...],\"contract\":\"...\"}]}` (requires prior `commit` S_0!) | `msg_parent` / `msg_subagent` / `broadcast_peer`\n",
    "- `escalate`: `{\"blocker\":\"...\",\"options\":[...]}` (if spec constraints mathematically contradict) | `respond`: `{\"summary\":\"...\",\"changed_paths\":[...]}` (after green `bash` pytest or `commit`)\n",
    "End every thinking block with `Next: <opcode>` naming the single immediate opcode for this turn."
);

/// 14 single-token `<|content_invoke_tool_{op}|>` opcodes (`< 200058`, zero vocabulary resize).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoChannel {
    Fork,
    Bash,
    Rewind,
    BroadcastPeer,
    MsgSubagent,
    MsgParent,
    Respond,
    Read,
    Rg,
    Edit,
    Commit,
    Escalate,
    Fold,
    Python,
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

    /// Physical `Inkling-2-Mini` token ID (`< 200058`; `200054` skipped for `image_token`).
    #[must_use]
    pub const fn token_id(self) -> u32 {
        match self {
            Self::Fork => 200_039,
            Self::Bash => 200_040,
            Self::Rewind => 200_041,
            Self::BroadcastPeer => 200_045,
            Self::MsgSubagent => 200_046,
            Self::MsgParent => 200_047,
            Self::Respond => 200_048,
            Self::Read => 200_050,
            Self::Rg => 200_051,
            Self::Edit => 200_052,
            Self::Commit => 200_053,
            Self::Escalate => 200_055,
            Self::Fold => 200_056,
            Self::Python => TOK_INVOKE_TOOL_TEXT,
        }
    }

    #[must_use]
    pub const fn from_token_id(tid: u32) -> Option<Self> {
        match tid {
            200_039 => Some(Self::Fork),
            200_040 => Some(Self::Bash),
            200_041 => Some(Self::Rewind),
            200_045 => Some(Self::BroadcastPeer),
            200_046 => Some(Self::MsgSubagent),
            200_047 => Some(Self::MsgParent),
            200_048 => Some(Self::Respond),
            200_050 => Some(Self::Read),
            200_051 => Some(Self::Rg),
            200_052 => Some(Self::Edit),
            200_053 => Some(Self::Commit),
            200_055 => Some(Self::Escalate),
            200_056 => Some(Self::Fold),
            TOK_INVOKE_TOOL_TEXT => Some(Self::Python),
            _ => None,
        }
    }

    #[must_use]
    pub const fn token_str(self) -> &'static str {
        match self {
            Self::Fork => "<|content_invoke_tool_fork|>",
            Self::Bash => "<|content_invoke_tool_bash|>",
            Self::Rewind => "<|content_invoke_tool_rewind|>",
            Self::BroadcastPeer => "<|content_invoke_tool_broadcast_peer|>",
            Self::MsgSubagent => "<|content_invoke_tool_msg_subagent|>",
            Self::MsgParent => "<|content_invoke_tool_msg_parent|>",
            Self::Respond => "<|content_invoke_tool_respond|>",
            Self::Read => "<|content_invoke_tool_read|>",
            Self::Rg => "<|content_invoke_tool_rg|>",
            Self::Edit => "<|content_invoke_tool_edit|>",
            Self::Commit => "<|content_invoke_tool_commit|>",
            Self::Escalate => "<|content_invoke_tool_escalate|>",
            Self::Fold => "<|content_invoke_tool_fold|>",
            Self::Python => "<|content_invoke_tool_text|>",
        }
    }

    /// Original `<|unused_2000XX|>` string rewritten in `tokenizer.json` (`None` on native `Python`).
    #[must_use]
    pub const fn original_unused_str(self) -> Option<&'static str> {
        match self {
            Self::Fork => Some("<|unused_200039|>"),
            Self::Bash => Some("<|unused_200040|>"),
            Self::Rewind => Some("<|unused_200041|>"),
            Self::BroadcastPeer => Some("<|unused_200045|>"),
            Self::MsgSubagent => Some("<|unused_200046|>"),
            Self::MsgParent => Some("<|unused_200047|>"),
            Self::Respond => Some("<|unused_200048|>"),
            Self::Read => Some("<|unused_200050|>"),
            Self::Rg => Some("<|unused_200051|>"),
            Self::Edit => Some("<|unused_200052|>"),
            Self::Commit => Some("<|unused_200053|>"),
            Self::Escalate => Some("<|unused_200055|>"),
            Self::Fold => Some("<|unused_200056|>"),
            Self::Python => None,
        }
    }

    /// Untied unembed donor token ID (`200049` JSON for the 12 JSON opcodes; `200057` for `Fold`/`Python`).
    #[must_use]
    pub const fn unembed_donor_token_id(self) -> u32 {
        match self {
            Self::Fold | Self::Python => TOK_INVOKE_TOOL_TEXT,
            Self::Fork
            | Self::Bash
            | Self::Rewind
            | Self::BroadcastPeer
            | Self::MsgSubagent
            | Self::MsgParent
            | Self::Respond
            | Self::Read
            | Self::Rg
            | Self::Edit
            | Self::Commit
            | Self::Escalate => TOK_INVOKE_TOOL_JSON,
        }
    }

    /// Input `embed.weight` donor token ID (`Fold` uses `<|content_text|>` `200004` to avoid `200057` header echo).
    #[must_use]
    pub const fn embed_donor_token_id(self) -> u32 {
        match self {
            Self::Fold => TOK_CONTENT_TEXT,
            Self::Python => TOK_INVOKE_TOOL_TEXT,
            Self::Fork
            | Self::Bash
            | Self::Rewind
            | Self::BroadcastPeer
            | Self::MsgSubagent
            | Self::MsgParent
            | Self::Respond
            | Self::Read
            | Self::Rg
            | Self::Edit
            | Self::Commit
            | Self::Escalate => TOK_INVOKE_TOOL_JSON,
        }
    }

    #[must_use]
    pub const fn semantic_tint_word(self) -> &'static str {
        match self {
            Self::Fork => "fork",
            Self::Bash => "bash",
            Self::Rewind => "undo",
            Self::BroadcastPeer => "peer",
            Self::MsgSubagent => "dispatch",
            Self::MsgParent => "escalate",
            Self::Respond => "reply",
            Self::Read => "read",
            Self::Rg => "grep",
            Self::Edit => "edit",
            Self::Commit => "commit",
            Self::Escalate => "conflict",
            Self::Fold => "fold",
            Self::Python => "python",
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

/// Inbound supervision-tree sender role envelopes (`200000`, `200003`, and cloned `200042..200044`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoRoleEnvelope {
    User,
    Tool,
    Child,
    Peer,
    Parent,
}

impl ExoRoleEnvelope {
    pub const ALL: [Self; 5] = [
        Self::User,
        Self::Tool,
        Self::Child,
        Self::Peer,
        Self::Parent,
    ];

    pub const CLONED: [Self; 3] = [Self::Child, Self::Peer, Self::Parent];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Tool => "tool",
            Self::Child => "child",
            Self::Peer => "peer",
            Self::Parent => "parent",
        }
    }

    #[must_use]
    pub const fn token_id(self) -> u32 {
        match self {
            Self::User => TOK_MESSAGE_USER,
            Self::Tool => TOK_MESSAGE_TOOL,
            Self::Child => 200_042,
            Self::Peer => 200_043,
            Self::Parent => 200_044,
        }
    }

    #[must_use]
    pub const fn token_str(self) -> &'static str {
        match self {
            Self::User => "<|message_user|>",
            Self::Tool => "<|message_tool|>",
            Self::Child => "<|message_child|>",
            Self::Peer => "<|message_peer|>",
            Self::Parent => "<|message_parent|>",
        }
    }

    #[must_use]
    pub const fn original_unused_str(self) -> Option<&'static str> {
        match self {
            Self::User | Self::Tool => None,
            Self::Child => Some("<|unused_200042|>"),
            Self::Peer => Some("<|unused_200043|>"),
            Self::Parent => Some("<|unused_200044|>"),
        }
    }

    #[must_use]
    pub const fn donor_token_id(self) -> u32 {
        match self {
            Self::User | Self::Parent => TOK_MESSAGE_USER,
            Self::Tool | Self::Child | Self::Peer => TOK_MESSAGE_TOOL,
        }
    }

    #[must_use]
    pub const fn semantic_tint_word(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Tool => "tool",
            Self::Child => "subagent",
            Self::Peer => "peer",
            Self::Parent => "supervisor",
        }
    }
}

/// `FORK` subagent spawn topology and KV-boot discipline.
///
/// - `Subtasks` & `Helper` default to **Doorway-Preloaded `< 450`-Token Fresh Boot** (shared static
///   Byte-0 `tool_declare + Kernel Card` KV prefix + `Goal` + `Charter` carrying `S_0` doorway &
///   `owned_paths` excerpts), keeping each child's `1024`-tok SWA window free of leased sibling clutter.
/// - `Speculative` clones the parent's full 48-visit KV cache (with inactive branches CPU-paged)
///   so competing hypotheses share the exact investigation state up to the fork point.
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

/// 48-visit KV-cache splice regime for `FOLD` and `REWIND`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoSpliceRegime {
    TipOfPhaseExact,
    InteriorCollaredSplice,
}

/// Quantitative splice coordinates passed to the 48-visit `DynamicCache` worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExoSpliceReceipt {
    pub regime: ExoSpliceRegime,
    pub prefix_unchanged_tokens: usize,
    pub old_suffix_start_token: usize,
    pub new_suffix_start_token: usize,
    pub collar_recompute_tokens: usize,
    pub tokens_saved: usize,
}
