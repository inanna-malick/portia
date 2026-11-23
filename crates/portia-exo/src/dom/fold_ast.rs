//! Bounded AST types for the pure-Rust `fold` retention eDSL (`0` Python subprocess, `0` `eval`).

use crate::types::WorkspaceRelPath;
use crate::types::TurnId;
use serde::{Deserialize, Serialize};

/// Hard upper bound on AST nodes in any `fold` retention program.
pub const MAX_FOLD_AST_NODES: usize = 256;

/// Turn selector inside imperative `del` / slice statements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TurnSelector {
    Single(TurnId),
    RangeInclusive { from: TurnId, to: TurnId },
    AllBeforeLast { keep_last: usize },
}

/// Fluent retention-builder method chain (`ctx.keep_goal().h2(...).pin_file(...).keep_last_turns(...).build()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FoldExpr {
    KeepGoal,
    H2Section {
        title: String,
        markdown_body: String,
    },
    PinFile {
        path: WorkspaceRelPath,
        lo: usize,
        hi: usize,
    },
    KeepLastTurns {
        count: usize,
    },
}

/// Statement inside a [`FoldProgram`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stmt", rename_all = "snake_case")]
pub enum FoldStmt {
    RetentionChain { steps: Vec<FoldExpr> },
    DeleteTurns { selector: TurnSelector },
    SliceReadExcerpt {
        turn: TurnId,
        path: WorkspaceRelPath,
        lo: usize,
        hi: usize,
    },
}

/// Parsed, node-count-bounded `fold` retention program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldProgram {
    pub statements: Vec<FoldStmt>,
    pub ast_node_count: usize,
}

/// Normalized retention spec lowered from a fluent `ctx...build()` chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedContextSpec {
    pub keep_goal: bool,
    pub sections: Vec<(String, String)>,
    pub pinned_files: Vec<(WorkspaceRelPath, usize, usize)>,
    pub keep_last_turns: usize,
}
