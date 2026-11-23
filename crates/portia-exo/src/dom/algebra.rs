//! Pure `collapse_frames` catamorphisms (`flatten_token_tape`, `mutated_turn_ledger`) and
//! `expand_and_collapse` `fold` evaluation enforcing the Anti-Self-Amnesia Law (`ADR-08`, `ADR-12`: `0` I/O).

use super::{ContextTree, FoldProgram, MutationStamp};
use crate::error::ModelVisibleToolError;
use crate::types::{FileSpanExcerpt, LineSpanSpec};
use portia_core::exo::{PlainBpeTokens, ReplaySuffixSpan};
use serde::{Deserialize, Serialize};

/// Linearized token tape produced by collapsing a [`ContextTree`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlattenedTokenTape {
    pub total_tokens: usize,
    pub spans: Vec<ReplaySuffixSpan>,
}

/// Collapse `tree` via `recursion::CollapsibleExt::collapse_frames` into coalesced `(bank, pen, token_ids)` spans.
#[must_use]
pub fn flatten_token_tape(_tree: &ContextTree) -> FlattenedTokenTape {
    todo!("@scaffold: Station 2")
}

/// Extract all [`MutationStamp`]s across `tree` in chronological turn order via `collapse_frames`.
#[must_use]
pub fn mutated_turn_ledger(_tree: &ContextTree) -> Vec<MutationStamp> {
    todo!("@scaffold: Station 2")
}

/// Evaluate a parsed [`FoldProgram`] against `tree`, framing plain BPE via [`portia_core::exo::FramedWireTokens`]
/// and preserving [`super::MutationReceiptStub`] on every turn carrying `Some(MutationStamp)` (`ADR-12`).
pub fn evaluate_fold_program(
    _tree: &ContextTree,
    _program: &FoldProgram,
    _pin_resolver: impl FnMut(&LineSpanSpec) -> Result<FileSpanExcerpt, ModelVisibleToolError>,
    _encode_plain: impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<ContextTree, ModelVisibleToolError> {
    todo!("@scaffold: Station 2")
}
