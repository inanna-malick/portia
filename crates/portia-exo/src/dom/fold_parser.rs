//! Pure-Rust recursive-descent parser for [`super::FoldProgram`] (`MAX_FOLD_AST_NODES = 256`, `0` I/O).

use super::FoldProgram;
use crate::error::ModelVisibleToolError;

/// Parse a `fold` retention script into a bounded [`FoldProgram`], returning [`ModelVisibleToolError`]
/// on syntax errors, unknown methods, negative/inverted line bounds, or `> MAX_FOLD_AST_NODES`.
pub fn parse_fold_program(_script: &str) -> Result<FoldProgram, ModelVisibleToolError> {
    todo!("@scaffold: Station 2")
}
