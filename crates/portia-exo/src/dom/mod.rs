//! Immutable `RoseTree<ContextNode>` Context DOM (`Context ⊥ VCS`), Markdown CoT AST couplers
//! (`MarkdownDoc`, `MarkdownSection`, `BracketKey`, `ThinkingLensOp`), pure-Rust `fold` eDSL
//! AST/parser, and `4`-token `ShortConv`-collared KV splice planner (`0` I/O).

pub mod algebra;
pub mod fold_ast;
pub mod fold_parser;
pub mod markdown_ast;
pub mod snapshot_cursor;

pub use algebra::{evaluate_fold_program, flatten_token_tape, FlattenedTokenTape};
pub use fold_ast::{
    FoldExpr, FoldProgram, FoldStmt, RetainedContextSpec, TurnSelector, MAX_FOLD_AST_NODES,
};
pub use fold_parser::parse_fold_program;
pub use markdown_ast::{
    normalize_markdown_slug, parse_py_bracket_selector, resolve_py_index, resolve_py_slice,
    split_markdown_paragraphs, BracketKey, DomEditOutcome, MarkdownDoc, MarkdownSection,
    MarkdownSectionFrame, PyBracketSelector, ThinkingLensOp,
};
pub use snapshot_cursor::{
    compute_collar4_splice_plan, compute_snapshot_replay_plan, compute_spans_prefix_sha256,
    compute_token_tape_prefix_sha256, pen_spans_to_replay_spans, Collar4SplicePlan,
    SnapshotReplayPlan,
};

use crate::types::{ExoToolCall, ExoToolOutcome, TurnId, WorkspaceRelPath};
use portia_core::exo::{FramedWireTokens, ReplaySuffixSpan, SnapshotId};
use portia_core::hylo::RoseTree;
use portia_core::{CartridgeBank, PenOwner};
use serde::{Deserialize, Serialize};

/// Completed single-turn action + observation record stored inside [`ContextNode::TurnRecord`].
///
/// Strictly decoupled from VCS (`Context ⊥ VCS`): `jj` op-log and working-copy state live in
/// `JjSandbox`, never in synthetic DOM stubs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRecordNode {
    pub turn_id: TurnId,
    pub pre_turn_snapshot: Option<SnapshotId>,
    pub post_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_thinking_md: Option<String>,
    #[serde(default)]
    pub raw_payload: String,
    /// Absent when the worker selected a channel but its invocation could not be decoded.
    pub call: Option<ExoToolCall>,
    pub action_wire_text: String,
    pub action_tokens: FramedWireTokens,
    pub action_bank: CartridgeBank,
    pub action_pen: PenOwner,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub action_spans: Vec<ReplaySuffixSpan>,
    pub outcome: ExoToolOutcome,
    pub obs_wire_text: String,
    pub obs_tokens: FramedWireTokens,
    pub obs_bank: CartridgeBank,
}

impl TurnRecordNode {
    #[must_use]
    pub const fn is_thinking_stripped(&self) -> bool {
        self.retained_thinking_md.is_none()
    }
}

/// Node payload inside [`ContextTree`] (`RoseTree<ContextNode>`, `0` I/O).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContextNode {
    RootSession,
    Byte0System {
        wire_text: String,
        tokens: FramedWireTokens,
        bank: CartridgeBank,
    },
    UserGoal {
        wire_text: String,
        tokens: FramedWireTokens,
        bank: CartridgeBank,
        post_goal_snapshot: Option<SnapshotId>,
    },
    TurnRecord(Box<TurnRecordNode>),
    FoldedSection {
        title: String,
        markdown_body: String,
        wire_text: String,
        tokens: FramedWireTokens,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        post_node_snapshot: Option<SnapshotId>,
    },
    PinnedFileExcerpt {
        path: WorkspaceRelPath,
        lo: usize,
        hi: usize,
        numbered_excerpt: String,
        wire_text: String,
        tokens: FramedWireTokens,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        post_node_snapshot: Option<SnapshotId>,
    },
}

/// Recursive context tree over [`portia_core::hylo::RoseTree`] (`recursion::MappableFrame`).
pub type ContextTree = RoseTree<ContextNode>;
