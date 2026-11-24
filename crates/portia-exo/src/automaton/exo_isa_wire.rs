//! Option C (`15`-token Special-Token ISA + intra-CoT `## {Op} Plan` gear-shift)
//! [`ExoIsaBranchSpec`] lowering and strict duplicate-key-rejecting payload decoder (`0` I/O).

use super::LegalExoChannelSet;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::{compile_tool_unordered_lark, exo_tool_schema, ExoToolSpec};
use crate::types::{
    BashRequest, CommitRequest, EditRequest, EscalateRequest, ExoToolCall, FoldRequest,
    ForkRequest, MsgParentRequest, MsgSubagentRequest, PythonRequest, ReadRequest, RespondRequest,
    RewindRequest, RgRequest,
};
use portia_core::exo::{
    decode_strict_json_object, ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec,
};
use portia_core::{CartridgeBank, GrammarCartridgeSpec};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Default per-turn token budget for outbound tool JSON or Python payload spans.
pub const DEFAULT_MAX_TOOL_PAYLOAD_TOKENS: usize = 4_096;

/// Default per-turn token budget for intra-CoT `## {Op} Plan` gear-shift spans.
pub const DEFAULT_MAX_PLAN_GEAR_TOKENS: usize = 512;

fn cached_exo_json_grammar(channel: ExoChannel) -> Result<GrammarCartridgeSpec, HarnessInternalError> {
    static EXO_GRAMMARS: OnceLock<BTreeMap<ExoChannel, GrammarCartridgeSpec>> = OnceLock::new();
    if let Some(spec) = EXO_GRAMMARS.get().and_then(|map| map.get(&channel)) {
        return Ok(spec.clone());
    }
    let mut built = BTreeMap::new();
    for candidate in ExoChannel::ALL {
        let def = exo_tool_schema(candidate);
        let lark = compile_tool_unordered_lark(&def)?;
        built.insert(candidate, lark.to_grammar_cartridge_spec());
    }
    let map = EXO_GRAMMARS.get_or_init(|| built);
    map.get(&channel)
        .cloned()
        .ok_or_else(|| HarnessInternalError::SchemaLowering {
            detail: format!("missing cached Held-Karp grammar for channel `{channel}`"),
        })
}

fn default_plan_header_for_channel(channel: ExoChannel) -> Option<&'static str> {
    match channel {
        ExoChannel::Edit => Some("## Edit Plan\n"),
        ExoChannel::Fold => Some("## Fold Plan\n"),
        ExoChannel::Commit => Some("## Commit Plan\n"),
        ExoChannel::Rewind => Some("## Rewind Plan\n"),
        ExoChannel::Fork => Some("## Fork Plan\n"),
        ExoChannel::Bash
        | ExoChannel::Python
        | ExoChannel::Read
        | ExoChannel::Rg
        | ExoChannel::MsgSubagent
        | ExoChannel::MsgParent
        | ExoChannel::Escalate
        | ExoChannel::Respond => None,
    }
}

/// Lower `legal` into per-opcode [`ExoIsaBranchSpec`] descriptors for `InklingExoIsaProtocol`.
///
/// JSON opcodes (`11` channels) receive Held-Karp $2^N$ `LarkGrammar` (`start: ws obj_0 ws`,
/// zero `{"name","args"}` wrapper), while text-mode `ExoChannel::Fold` (`200_056`) and
/// `ExoChannel::Python` (`200_057`) run unconstrained free-text payloads.
pub fn build_exo_isa_branches(
    legal: &LegalExoChannelSet,
    arm_visit41_deflator: bool,
) -> Result<Vec<ExoIsaBranchSpec>, HarnessInternalError> {
    if legal.is_empty() {
        return Err(HarnessInternalError::SchemaLowering {
            detail: "cannot build ExoIsaBranchSpec list for empty LegalExoChannelSet".to_string(),
        });
    }

    let mut branches = Vec::with_capacity(legal.len());
    for channel in legal.iter() {
        let payload_grammar = if channel.uses_json_payload() {
            cached_exo_json_grammar(channel)?
        } else {
            GrammarCartridgeSpec::Unconstrained
        };
        let plan_gear_shift =
            default_plan_header_for_channel(channel).map(|hdr| ExoPlanGearShiftSpec {
                plan_bank: CartridgeBank::ExoPlan(channel),
                section_header_markdown: hdr.to_string(),
                max_plan_tokens: DEFAULT_MAX_PLAN_GEAR_TOKENS,
                arm_visit41_deflator,
            });
        branches.push(ExoIsaBranchSpec {
            channel,
            plan_gear_shift,
            payload_bank: CartridgeBank::ExoPayload(channel),
            payload_grammar,
            max_payload_tokens: DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
            prefill_hud_text: None,
        });
    }
    Ok(branches)
}

/// Parse and validate an [`ExoChannel`] payload into a typed [`ExoToolCall`], rejecting duplicate
/// JSON keys, unknown fields, and invalid argument ranges.
pub fn parse_channel_payload(
    channel: ExoChannel,
    raw_payload: &str,
) -> Result<ExoToolCall, ModelVisibleToolError> {
    if channel == ExoChannel::Python {
        if raw_payload.contains('\0') {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: "python payload must not contain NUL bytes".to_string(),
            });
        }
        if raw_payload.trim_start().starts_with('{') {
            if let Ok(args) = decode_strict_json_object(raw_payload) {
                return PythonRequest::decode_strict(&args).map(ExoToolCall::Python);
            }
        }
        if raw_payload.trim().is_empty() {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: "python source payload must be non-empty".to_string(),
            });
        }
        return Ok(ExoToolCall::Python(PythonRequest {
            source: raw_payload.to_string(),
            timeout_ms: None,
        }));
    }

    if channel == ExoChannel::Fold {
        if raw_payload.contains('\0') {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: "fold payload must not contain NUL bytes".to_string(),
            });
        }
        if raw_payload.trim_start().starts_with('{') {
            if let Ok(args) = decode_strict_json_object(raw_payload) {
                return FoldRequest::decode_strict(&args).map(ExoToolCall::Fold);
            }
        }
        if raw_payload.trim().is_empty() {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: "fold script payload must be non-empty".to_string(),
            });
        }
        return Ok(ExoToolCall::Fold(FoldRequest {
            script: raw_payload.to_string(),
        }));
    }

    let args = decode_strict_json_object(raw_payload).map_err(|err| {
        ModelVisibleToolError::InvalidToolJson {
            detail: err.to_string(),
        }
    })?;
    match channel {
        ExoChannel::Read => ReadRequest::decode_strict(&args).map(ExoToolCall::Read),
        ExoChannel::Rg => RgRequest::decode_strict(&args).map(ExoToolCall::Rg),
        ExoChannel::Edit => EditRequest::decode_strict(&args).map(ExoToolCall::Edit),
        ExoChannel::Bash => BashRequest::decode_strict(&args).map(ExoToolCall::Bash),
        ExoChannel::Python => PythonRequest::decode_strict(&args).map(ExoToolCall::Python),
        ExoChannel::Fold => FoldRequest::decode_strict(&args).map(ExoToolCall::Fold),
        ExoChannel::Commit => CommitRequest::decode_strict(&args).map(ExoToolCall::Commit),
        ExoChannel::Rewind => RewindRequest::decode_strict(&args).map(ExoToolCall::Rewind),
        ExoChannel::Fork => ForkRequest::decode_strict(&args).map(ExoToolCall::Fork),
        ExoChannel::MsgSubagent => {
            MsgSubagentRequest::decode_strict(&args).map(ExoToolCall::MsgSubagent)
        }
        ExoChannel::MsgParent => MsgParentRequest::decode_strict(&args).map(ExoToolCall::MsgParent),
        ExoChannel::Escalate => EscalateRequest::decode_strict(&args).map(ExoToolCall::Escalate),
        ExoChannel::Respond => RespondRequest::decode_strict(&args).map(ExoToolCall::Respond),
    }
}
