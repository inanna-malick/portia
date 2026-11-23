//! Native `tml_v0` two-stage `RoutedSpanBranch` lowering and duplicate-key-rejecting tool JSON
//! parser (`ADR-01`, `ADR-06`: `0` I/O).

use super::LegalExoToolSet;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::ExoToolCall;
use portia_core::exo::{PlainBpeTokens, RoutedSpanBranch};

/// Lower `legal` into per-tool [`RoutedSpanBranch`] descriptors locking the outer causal prefix
/// `{"name":"<tool>","args":` (`header_prefix_text` + `encode_plain` BPE IDs) so
/// `WorkerRequest::GenerateSpan` routes header tokens under `OrientTrunk` before `args` begins
/// and switches immediately to `(ExoPayload(tool), single_tool_unordered_lark)` (`ADR-06`).
pub fn build_routed_span_branches(
    _legal: &LegalExoToolSet,
    _encode_plain: impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<Vec<RoutedSpanBranch>, HarnessInternalError> {
    todo!("@scaffold: Station 2")
}

/// Parse and validate a `<|content_invoke_tool_json|>` payload into a typed [`ExoToolCall`],
/// rejecting duplicate JSON keys, unknown fields, and invalid argument ranges (`ADR-01`, `ADR-06`).
pub fn parse_tool_invoke_json(_raw_json: &str) -> Result<ExoToolCall, ModelVisibleToolError> {
    todo!("@scaffold: Station 2")
}
