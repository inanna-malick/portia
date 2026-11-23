//! Native `tml_v0` two-stage `RoutedSpanBranch` lowering and duplicate-key-rejecting tool JSON
//! parser (`ADR-01`, `ADR-06`: `0` I/O).

use super::LegalExoToolSet;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::{compile_tool_unordered_lark, wave1_tool_schema, ExoToolSpec};
use crate::types::{
    BashRequest, CommitRequest, EditRequest, ExoTool, ExoToolCall, FoldRequest, ReadRequest,
    RespondRequest, RewindRequest, RgRequest,
};
use portia_core::exo::{PlainBpeTokens, RoutedSpanBranch, TmlRouteTag, TmlToolCallWire};
use portia_core::{CartridgeBank, GrammarCartridgeSpec};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Default per-turn token budget for outbound tool JSON or terminal response spans.
pub const DEFAULT_MAX_TOOL_PAYLOAD_TOKENS: usize = 4_096;

/// Branch identifier for `<|content_text|>` when `LegalExoToolSet::allows_content_text` is unsealed.
pub const CONTENT_TEXT_BRANCH_ID: &str = "content_text";

fn cached_wave1_tool_grammar(tool: ExoTool) -> Result<GrammarCartridgeSpec, HarnessInternalError> {
    static WAVE1_GRAMMARS: OnceLock<BTreeMap<ExoTool, GrammarCartridgeSpec>> = OnceLock::new();
    if let Some(spec) = WAVE1_GRAMMARS.get().and_then(|map| map.get(&tool)) {
        return Ok(spec.clone());
    }
    let mut built = BTreeMap::new();
    for candidate in ExoTool::ALL {
        let def = wave1_tool_schema(candidate);
        let lark = compile_tool_unordered_lark(&def)?;
        built.insert(candidate, lark.to_grammar_cartridge_spec());
    }
    let map = WAVE1_GRAMMARS.get_or_init(|| built);
    map.get(&tool)
        .cloned()
        .ok_or_else(|| HarnessInternalError::SchemaLowering {
            detail: format!("missing cached Wave-1 grammar for tool `{}`", tool.as_str()),
        })
}

/// Lower `legal` into per-tool [`RoutedSpanBranch`] descriptors locking the outer causal prefix
/// `{"name":"<tool>","args":` (`header_prefix_text` + `encode_plain` BPE IDs) so
/// `WorkerRequest::GenerateSpan` routes header tokens under `OrientTrunk` before `args` begins
/// and switches immediately to `(ExoPayload(tool), single_tool_unordered_lark)` (`ADR-06`).
pub fn build_routed_span_branches(
    legal: &LegalExoToolSet,
    mut encode_plain: impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<Vec<RoutedSpanBranch>, HarnessInternalError> {
    if legal.is_empty() {
        return Err(HarnessInternalError::SchemaLowering {
            detail: "cannot build RoutedSpanBranch list for empty LegalExoToolSet".to_string(),
        });
    }

    let mut branches = Vec::new();
    for tool in legal.iter() {
        let grammar_spec = cached_wave1_tool_grammar(tool)?;
        let header_prefix_text = format!("{{\"name\":\"{}\",\"args\":", tool.as_str());
        let header_tokens = encode_plain(&header_prefix_text).map_err(|err| {
            HarnessInternalError::SchemaLowering {
                detail: format!(
                    "failed to encode header_prefix_text for tool `{}`: {err}",
                    tool.as_str()
                ),
            }
        })?;
        branches.push(RoutedSpanBranch {
            branch_id: tool.as_str().to_string(),
            route: TmlRouteTag::InvokeToolJson,
            header_prefix_text,
            header_token_ids: header_tokens.into_vec(),
            payload_bank: CartridgeBank::ExoPayload(tool.to_exo_channel()),
            grammar_spec,
            max_payload_tokens: DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
        });
    }

    if legal.allows_content_text {
        branches.push(RoutedSpanBranch {
            branch_id: CONTENT_TEXT_BRANCH_ID.to_string(),
            route: TmlRouteTag::ContentText,
            header_prefix_text: String::new(),
            header_token_ids: Vec::new(),
            payload_bank: CartridgeBank::Base,
            grammar_spec: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
        });
    }

    Ok(branches)
}

/// Parse and validate a `<|content_invoke_tool_json|>` payload into a typed [`ExoToolCall`],
/// rejecting duplicate JSON keys, unknown fields, and invalid argument ranges (`ADR-01`, `ADR-06`).
pub fn parse_tool_invoke_json(raw_json: &str) -> Result<ExoToolCall, ModelVisibleToolError> {
    let wire = TmlToolCallWire::parse_strict(raw_json).map_err(|err| {
        ModelVisibleToolError::InvalidToolJson {
            detail: err.to_string(),
        }
    })?;
    if wire.name != wire.name.trim() {
        return Err(ModelVisibleToolError::IllegalToolCall {
            tool: wire.name,
            detail: "tool name must not contain leading or trailing whitespace".to_string(),
        });
    }
    let tool = ExoTool::parse_str(&wire.name).ok_or_else(|| {
        ModelVisibleToolError::IllegalToolCall {
            tool: wire.name.clone(),
            detail: "unknown Wave-1 ExoTool".to_string(),
        }
    })?;
    match tool {
        ExoTool::Read => ReadRequest::decode_strict(&wire.args).map(ExoToolCall::Read),
        ExoTool::Rg => RgRequest::decode_strict(&wire.args).map(ExoToolCall::Rg),
        ExoTool::Edit => EditRequest::decode_strict(&wire.args).map(ExoToolCall::Edit),
        ExoTool::Bash => BashRequest::decode_strict(&wire.args).map(ExoToolCall::Bash),
        ExoTool::Fold => FoldRequest::decode_strict(&wire.args).map(ExoToolCall::Fold),
        ExoTool::Commit => CommitRequest::decode_strict(&wire.args).map(ExoToolCall::Commit),
        ExoTool::Rewind => RewindRequest::decode_strict(&wire.args).map(ExoToolCall::Rewind),
        ExoTool::Respond => RespondRequest::decode_strict(&wire.args).map(ExoToolCall::Respond),
    }
}
