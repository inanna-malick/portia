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
    compute_collar4_splice_plan, compute_resolved_snapshot_replay_plan,
    compute_resolved_spans_prefix_sha256, compute_resolved_token_tape_prefix_sha256,
    compute_snapshot_replay_plan, compute_spans_prefix_sha256, compute_token_tape_prefix_sha256,
    pen_spans_to_replay_spans, Collar4SplicePlan, SnapshotReplayPlan,
};

use crate::types::{ExoToolCall, ExoToolOutcome, TurnId, WorkspaceRelPath};
use portia_core::exo::{FramedWireTokens, ReplaySuffixSpan, SnapshotId};
use portia_core::hylo::RoseTree;
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::{CartridgeBank, PenOwner};
use serde::{Deserialize, Serialize};

/// Completed single-turn action + observation record stored inside [`ContextNode::TurnRecord`].
///
/// Strictly decoupled from VCS (`Context ⊥ VCS`): `jj` op-log and working-copy state live in
/// `JjSandbox`, never in synthetic DOM stubs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnRecordNode {
    pub turn_id: TurnId,
    pub pre_turn_snapshot: Option<SnapshotId>,
    pub post_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_thinking_md: Option<String>,
    #[serde(default)]
    pub thinking_budget_forced: bool,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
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

    /// Validate that persisted `action_spans` (when present) flatten to the exact validated
    /// `action_tokens` sequence and that any `deflated_intervention` passes cryptographic basis checks.
    pub fn validate_action_spans_consistency(&self) -> Result<(), String> {
        if !self.action_spans.is_empty() {
            let flat: Vec<u32> = self
                .action_spans
                .iter()
                .flat_map(|s| s.token_ids.iter().copied())
                .collect();
            if flat.as_slice() != self.action_tokens.as_slice() {
                return Err(format!(
                    "TurnRecord({}) persisted action_spans token count ({}) diverges from action_tokens ({})",
                    self.turn_id,
                    flat.len(),
                    self.action_tokens.as_slice().len()
                ));
            }
        }
        if let Some(ref interv) = self.deflated_intervention {
            interv
                .validate("TurnRecordNode.deflated_intervention")
                .map_err(|e| format!("TurnRecord({}) invalid deflated_intervention: {e}", self.turn_id))?;
        }
        Ok(())
    }
}

/// Validate `TurnRecordNode::validate_action_spans_consistency` across an entire [`ContextTree`].
pub fn validate_tree_turn_span_consistency(tree: &ContextTree) -> Result<(), String> {
    if let ContextNode::TurnRecord(ref rec) = tree.label {
        rec.validate_action_spans_consistency()?;
    }
    for child in &tree.children {
        validate_tree_turn_span_consistency(child)?;
    }
    Ok(())
}

/// Ownership relative to the workspace whose context contains the pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinOwner {
    CurrentActor,
    Ancestor,
}

/// Node payload inside [`ContextTree`] (`RoseTree<ContextNode>`, `0` I/O).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        owner: Option<PinOwner>,
        /// Observed (possibly empty or clipped) guest excerpt, used by the Edit HUD.
        lo: usize,
        hi: usize,
        /// Original Read bounds (0,0 for whole-file). Older pins fall back to their stored lo/hi.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        requested_bounds: Option<(usize, usize)>,
        numbered_excerpt: String,
        wire_text: String,
        tokens: FramedWireTokens,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        post_node_snapshot: Option<SnapshotId>,
    },
}

/// Recursive context tree over [`portia_core::hylo::RoseTree`] (`recursion::MappableFrame`).
pub type ContextTree = RoseTree<ContextNode>;
