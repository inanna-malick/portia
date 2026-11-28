//! Bounded AST types for the pure-Rust `fold` retention eDSL (`0` Python subprocess, `0` `eval`,
//! `0` VCS coupling per `Spec 01 §3`).

use super::markdown_ast::ThinkingLensOp;
use crate::types::TurnId;
use crate::types::WorkspaceRelPath;
use serde::{Deserialize, Serialize};

/// Hard upper bound on AST nodes in any `fold` retention program.
pub const MAX_FOLD_AST_NODES: usize = 256;

/// Turn or CoT-thinking selector inside imperative `del` statements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TurnSelector {
    Single(TurnId),
    RangeInclusive {
        from: TurnId,
        to: TurnId,
    },
    AllBeforeLast {
        keep_last: usize,
    },
    ThinkingSection {
        turn: TurnId,
        slug: String,
    },
    ThinkingSlice {
        turn: TurnId,
        lo: Option<isize>,
        hi: Option<isize>,
    },
}

/// Fluent retention-builder method chain
/// (`ctx.keep_goal().h2(...).pin_file(...).trim_thinking(...).keep_last_turns(...).build()`).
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
    TrimThinking {
        turn: TurnId,
        slug: String,
        summary_markdown: String,
    },
    DropThinkingSectionsExcept {
        turn: TurnId,
        keep_slugs: Vec<String>,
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

impl FoldProgram {
    /// Check synthetic Read invokes after Fold parsing and path normalization, before execution.
    pub fn validate_pin_paths(&self) -> Result<(), crate::error::ModelVisibleToolError> {
        for stmt in &self.statements {
            if let FoldStmt::RetentionChain { steps } = stmt {
                for step in steps {
                    if let FoldExpr::PinFile { path, .. } = step {
                        crate::schema::lark_algebra::validate_read_pin_path(path)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Normalized retention spec lowered from a fluent `ctx...build()` chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedContextSpec {
    pub keep_goal: bool,
    pub sections: Vec<(String, String)>,
    pub pinned_files: Vec<(WorkspaceRelPath, usize, usize)>,
    #[serde(default)]
    pub thinking_lenses: Vec<(TurnId, ThinkingLensOp)>,
    pub keep_last_turns: usize,
    #[serde(default)]
    pub preserve_all_turns: bool,
}
