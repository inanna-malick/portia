//! Option C (`15`-token Special-Token ISA + intra-CoT `## {Op} Plan` gear-shift)
//! [`ExoIsaBranchSpec`] lowering, Kleene-`*` `Fold` grammar + live `[kv=...]` HUD injection,
//! and strict duplicate-key-rejecting payload decoder (`0` I/O).

use super::LegalExoChannelSet;
use crate::dom::{flatten_token_tape, ContextNode, ContextTree};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::{
    compile_fold_fluent_lark, compile_tool_unordered_lark, exo_tool_schema, ExoToolSpec,
};
use crate::types::{
    BashRequest, CommitRequest, EditRequest, EscalateRequest, ExoToolCall, FoldRequest,
    ForkRequest, MsgParentRequest, MsgSubagentRequest, PythonRequest, ReadRequest, RespondRequest,
    RewindRequest, RgRequest, TurnId, WorkspaceRelPath,
};
use portia_core::exo::{
    decode_strict_json_object, ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec,
};
use portia_core::{CartridgeBank, GrammarCartridgeSpec};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Default per-turn token budget for outbound tool JSON, `fold` eDSL, or Python payload spans.
pub const DEFAULT_MAX_TOOL_PAYLOAD_TOKENS: usize = 4_096;

/// Default per-turn token budget for intra-CoT `## {Op} Plan` gear-shift spans.
pub const DEFAULT_MAX_PLAN_GEAR_TOKENS: usize = 512;

fn cached_exo_channel_grammar(
    channel: ExoChannel,
) -> Result<GrammarCartridgeSpec, HarnessInternalError> {
    static EXO_GRAMMARS: OnceLock<BTreeMap<ExoChannel, GrammarCartridgeSpec>> = OnceLock::new();
    if let Some(spec) = EXO_GRAMMARS.get().and_then(|map| map.get(&channel)) {
        return Ok(spec.clone());
    }
    let mut built = BTreeMap::new();
    for candidate in ExoChannel::ALL {
        let spec = match candidate {
            ExoChannel::Python => GrammarCartridgeSpec::Unconstrained,
            ExoChannel::Fold => compile_fold_fluent_lark().to_grammar_cartridge_spec(),
            ExoChannel::Fork
            | ExoChannel::Bash
            | ExoChannel::Rewind
            | ExoChannel::MsgSubagent
            | ExoChannel::MsgParent
            | ExoChannel::Respond
            | ExoChannel::Read
            | ExoChannel::Rg
            | ExoChannel::Edit
            | ExoChannel::Commit
            | ExoChannel::Escalate => {
                let def = exo_tool_schema(candidate);
                compile_tool_unordered_lark(&def)?.to_grammar_cartridge_spec()
            }
        };
        built.insert(candidate, spec);
    }
    let map = EXO_GRAMMARS.get_or_init(|| built);
    map.get(&channel)
        .cloned()
        .ok_or_else(|| HarnessInternalError::SchemaLowering {
            detail: format!("missing cached grammar for channel `{channel}`"),
        })
}

/// Option C intra-CoT `## {Op} Plan` headers auto-attached strictly onto the `6` high-consequence
/// structural/coordination opcodes (`{Fork, Fold, Rewind, Commit, MsgParent, MsgSubagent}`),
/// keeping workhorse coding opcodes (`{Read, Rg, Edit, Bash, Python, Escalate, Respond}`) on the
/// zero-gear-shift fast-path.
fn default_plan_header_for_channel(channel: ExoChannel) -> Option<&'static str> {
    match channel {
        ExoChannel::Fork => Some("\n\n## Fork Plan\n"),
        ExoChannel::Fold => Some("\n\n## Fold Plan\n"),
        ExoChannel::Rewind => Some("\n\n## Rewind Plan\n"),
        ExoChannel::Commit => Some("\n\n## Commit Plan\n"),
        ExoChannel::MsgParent => Some("\n\n## MsgParent Plan\n"),
        ExoChannel::MsgSubagent => Some("\n\n## MsgSubagent Plan\n"),
        ExoChannel::Read
        | ExoChannel::Rg
        | ExoChannel::Edit
        | ExoChannel::Bash
        | ExoChannel::Python
        | ExoChannel::Escalate
        | ExoChannel::Respond => None,
    }
}

/// Live context, uncommitted-edit, and `L23` neglected-clause telemetry rendered into the
/// `ExoChannel::Fold` HUD (`D5`, `D6`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FoldHudTelemetry<'a> {
    pub context_tree: Option<&'a ContextTree>,
    pub turns_elapsed: u32,
    pub collapsible_turns: u32,
    pub uncommitted_dirty_paths: &'a [WorkspaceRelPath],
    pub dirty_base_rev_short: Option<&'a str>,
    pub neglected_clause_indices: &'a [usize],
}

/// Format the live `[kv=...]` HUD banner injected on `ExoChannel::Fold` (`PostPlanPrefill`),
/// appending `dirty@{rev}=[path1, path2]` whenever `uncommitted_dirty_paths` is non-empty (`D6`)
/// and `neglected_clauses=[c0, ...]` when `L23` goal-clause attention drops (`D5`).
#[must_use]
pub fn format_fold_kv_hud(
    context_tree: Option<&ContextTree>,
    turns_elapsed: u32,
    collapsible_turns: u32,
    uncommitted_dirty_paths: &[WorkspaceRelPath],
    dirty_base_rev_short: Option<&str>,
) -> String {
    format_fold_kv_hud_with_clauses(
        context_tree,
        turns_elapsed,
        collapsible_turns,
        uncommitted_dirty_paths,
        dirty_base_rev_short,
        &[],
    )
}

/// Format the live `[kv=...]` HUD banner with optional `neglected_clause_indices` (`D5`, `D6`).
#[must_use]
pub fn format_fold_kv_hud_with_clauses(
    context_tree: Option<&ContextTree>,
    turns_elapsed: u32,
    collapsible_turns: u32,
    uncommitted_dirty_paths: &[WorkspaceRelPath],
    dirty_base_rev_short: Option<&str>,
    neglected_clause_indices: &[usize],
) -> String {
    let dirty_suffix = if uncommitted_dirty_paths.is_empty() {
        String::new()
    } else {
        let rev = dirty_base_rev_short
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("HEAD");
        let joined = uncommitted_dirty_paths
            .iter()
            .map(WorkspaceRelPath::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        format!(" dirty@{rev}=[{joined}]")
    };
    let clause_suffix = if neglected_clause_indices.is_empty() {
        String::new()
    } else {
        let joined = neglected_clause_indices
            .iter()
            .map(|idx| format!("c{idx}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(" neglected_clauses=[{joined}]")
    };

    match context_tree {
        Some(tree) => {
            let total_tokens = flatten_token_tape(tree).total_tokens;
            let live_turns: Vec<TurnId> = tree
                .children
                .iter()
                .filter_map(|child| match &child.label {
                    ContextNode::TurnRecord(rec) => Some(rec.turn_id),
                    ContextNode::RootSession
                    | ContextNode::Byte0System { .. }
                    | ContextNode::UserGoal { .. }
                    | ContextNode::FoldedSection { .. }
                    | ContextNode::PinnedFileExcerpt { .. } => None,
                })
                .collect();
            let turns_desc = match (live_turns.first(), live_turns.last()) {
                (Some(first), Some(last)) if first == last => format!("{first}"),
                (Some(first), Some(last)) => format!("{first}..={last}"),
                _ => "none".to_string(),
            };
            format!(
                "[kv={total_tokens} turns={turns_desc} collapsible={collapsible_turns}{dirty_suffix}{clause_suffix}]\n"
            )
        }
        None => format!(
            "[kv=live turns_elapsed={turns_elapsed} collapsible={collapsible_turns}{dirty_suffix}{clause_suffix}]\n"
        ),
    }
}

/// Lower `legal` into per-opcode [`ExoIsaBranchSpec`] descriptors with optional live `[kv=...]`
/// HUD telemetry (including `dirty@{rev}=[...]` uncommitted-edit awareness and `L23` neglected
/// goal-clause indices) injected onto `ExoChannel::Fold`.
pub fn build_exo_isa_branches_with_hud(
    legal: &LegalExoChannelSet,
    arm_visit41_deflator: bool,
    fold_hud_context: Option<FoldHudTelemetry<'_>>,
) -> Result<Vec<ExoIsaBranchSpec>, HarnessInternalError> {
    build_exo_isa_branches_with_budgets(
        legal,
        arm_visit41_deflator,
        fold_hud_context,
        DEFAULT_MAX_PLAN_GEAR_TOKENS,
        DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
    )
}

/// Lower `legal` into per-opcode [`ExoIsaBranchSpec`] descriptors with explicit per-span token
/// budgets from `RunResourceProfile`.
pub fn build_exo_isa_branches_with_budgets(
    legal: &LegalExoChannelSet,
    arm_visit41_deflator: bool,
    fold_hud_context: Option<FoldHudTelemetry<'_>>,
    max_plan_tokens: usize,
    max_payload_tokens: usize,
) -> Result<Vec<ExoIsaBranchSpec>, HarnessInternalError> {
    if legal.is_empty() {
        return Err(HarnessInternalError::SchemaLowering {
            detail: "cannot build ExoIsaBranchSpec list for empty LegalExoChannelSet".to_string(),
        });
    }

    let eff_plan = max_plan_tokens.max(1);
    let eff_payload = max_payload_tokens.max(1);
    let mut branches = Vec::with_capacity(legal.len());
    for channel in legal.iter() {
        let payload_grammar = cached_exo_channel_grammar(channel)?;
        let arm_for_channel = arm_visit41_deflator || channel == ExoChannel::Rewind;
        let plan_gear_shift =
            default_plan_header_for_channel(channel).map(|hdr| ExoPlanGearShiftSpec {
                plan_bank: CartridgeBank::ExoPlan(channel),
                section_header_markdown: hdr.to_string(),
                max_plan_tokens: eff_plan,
                arm_visit41_deflator: arm_for_channel,
            });
        let prefill_hud_text = (channel == ExoChannel::Fold).then(|| match fold_hud_context {
            Some(hud) => format_fold_kv_hud_with_clauses(
                hud.context_tree,
                hud.turns_elapsed,
                hud.collapsible_turns,
                hud.uncommitted_dirty_paths,
                hud.dirty_base_rev_short,
                hud.neglected_clause_indices,
            ),
            None => format_fold_kv_hud(None, 1, 1, &[], None),
        });
        branches.push(ExoIsaBranchSpec {
            channel,
            plan_gear_shift,
            payload_bank: CartridgeBank::ExoPayload(channel),
            payload_grammar,
            max_payload_tokens: eff_payload,
            prefill_hud_text,
        });
    }
    Ok(branches)
}

/// Lower `legal` into per-opcode [`ExoIsaBranchSpec`] descriptors for `InklingExoIsaProtocol`.
///
/// - `11` JSON opcodes receive memoized Held-Karp $2^N$ `LarkGrammar` (`start: ws obj_0 ws`),
/// - `ExoChannel::Fold` (`200_056`) receives the memoized Kleene-`*` `O(1)` cyclic `LarkGrammar`
///   plus live `[kv=...]` `prefill_hud_text`,
/// - `ExoChannel::Python` (`200_057`) runs unconstrained free-text Python REPL cells,
/// - `{Fork, Fold, Rewind, Commit, MsgParent, MsgSubagent}` auto-attach `ExoPlanGearShiftSpec`
///   with `arm_visit41_deflator = true` on `Rewind` or `consecutive_check_failures >= 2`.
pub fn build_exo_isa_branches(
    legal: &LegalExoChannelSet,
    arm_visit41_deflator: bool,
) -> Result<Vec<ExoIsaBranchSpec>, HarnessInternalError> {
    build_exo_isa_branches_with_hud(legal, arm_visit41_deflator, None)
}

fn strip_leading_fold_hud(raw: &str) -> &str {
    let mut cur = raw.trim_start();
    while cur.starts_with("[kv=") {
        let mut depth = 0usize;
        let mut close_idx = None;
        for (idx, ch) in cur.char_indices() {
            if ch == '\n' {
                break;
            } else if ch == '[' {
                depth += 1;
            } else if ch == ']' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close_idx = Some(idx);
                    break;
                }
            }
        }
        let Some(end_idx) = close_idx else {
            break;
        };
        cur = cur[end_idx + 1..].trim_start();
    }
    cur
}

/// Parse and validate an [`ExoChannel`] payload into a typed [`ExoToolCall`], rejecting duplicate
/// JSON keys, unknown fields, and invalid argument ranges while keeping `Fold` permissive for both
/// fluent builder chains (with optional `[kv=...]` HUD banner) and JSON `{"script":"..."}`.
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
                if args.contains_key("source") {
                    return PythonRequest::decode_strict(&args).map(ExoToolCall::Python);
                }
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
        let body = strip_leading_fold_hud(raw_payload);
        if body.starts_with('{') {
            let args = decode_strict_json_object(body).map_err(|err| {
                ModelVisibleToolError::InvalidToolJson {
                    detail: err.to_string(),
                }
            })?;
            return FoldRequest::decode_strict(&args).map(ExoToolCall::Fold);
        }
        if body.trim().is_empty() {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: "fold script payload must be non-empty".to_string(),
            });
        }
        return Ok(ExoToolCall::Fold(FoldRequest {
            script: body.to_string(),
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
