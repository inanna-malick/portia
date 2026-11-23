//! Immutable `RoseTree<ContextNode>` Context DOM, `MutationStamp` anti-self-amnesia receipts,
//! pure-Rust `fold` eDSL AST/parser, and exact `TurnBoundarySnapshot` cursor (`ADR-08`, `ADR-12`: `0` I/O).

pub mod algebra;
pub mod fold_ast;
pub mod fold_parser;
pub mod snapshot_cursor;

pub use algebra::{
    evaluate_fold_program, flatten_token_tape, mutated_turn_ledger, FlattenedTokenTape,
};
pub use fold_ast::{
    FoldExpr, FoldProgram, FoldStmt, RetainedContextSpec, TurnSelector, MAX_FOLD_AST_NODES,
};
pub use fold_parser::parse_fold_program;
pub use snapshot_cursor::{compute_snapshot_replay_plan, SnapshotReplayPlan};

use crate::types::{ExoToolCall, ExoToolOutcome, NonEmptyVec, TurnId, WorkspaceRelPath};
use portia_core::exo::{FramedWireTokens, SnapshotId};
use portia_core::hylo::RoseTree;
use portia_core::{CartridgeBank, PenOwner};
use serde::{Deserialize, Serialize};

/// Indestructible workspace-mutation provenance stamp attached to any mutating turn (`Edit`,
/// mutating `Bash`, `Commit`) so `fold` pruning preserves a [`MutationReceiptStub`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationStamp {
    pub turn_id: TurnId,
    pub jj_op_id: String,
    pub touched_paths: NonEmptyVec<WorkspaceRelPath>,
    pub summary: String,
}

/// Compact indestructible receipt left behind when a turn carrying [`MutationStamp`] is folded (`ADR-12`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationReceiptStub {
    pub stamp: MutationStamp,
    pub pre_encoded_tokens: FramedWireTokens,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_node_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_node_snapshot: Option<SnapshotId>,
}

/// Tombstone marker left when non-mutating history spans are pruned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TombstoneStub {
    pub from_turn: TurnId,
    pub to_turn: TurnId,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_node_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_node_snapshot: Option<SnapshotId>,
}

/// Completed single-turn action + observation record stored inside [`ContextNode::TurnRecord`] (`ADR-12`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRecordNode {
    pub turn_id: TurnId,
    pub pre_turn_snapshot: Option<SnapshotId>,
    pub post_turn_snapshot: Option<SnapshotId>,
    pub thinking_stripped: bool,
    pub call: ExoToolCall,
    pub action_wire_text: String,
    pub action_tokens: FramedWireTokens,
    pub action_bank: CartridgeBank,
    pub action_pen: PenOwner,
    pub outcome: ExoToolOutcome,
    pub obs_wire_text: String,
    pub obs_tokens: FramedWireTokens,
    pub obs_bank: CartridgeBank,
    pub mutation_stamp: Option<MutationStamp>,
}

/// Node payload inside [`ContextTree`] (`RoseTree<ContextNode>`, `ADR-12`, `0` I/O).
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
    MutationReceipt(MutationReceiptStub),
    Tombstone(TombstoneStub),
}

/// Recursive context tree over [`portia_core::hylo::RoseTree`] (`recursion::MappableFrame`).
pub type ContextTree = RoseTree<ContextNode>;
