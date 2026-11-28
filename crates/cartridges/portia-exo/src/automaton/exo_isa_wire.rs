//! Option C (`15`-token Special-Token ISA + intra-CoT `## {Op} Plan` gear-shift)
//! [`ExoIsaBranchSpec`] lowering, Kleene-`*` `Fold` grammar + live `[kv=...]` HUD injection,
//! and strict duplicate-key-rejecting payload decoder (`0` I/O).

use super::LegalExoChannelSet;
use crate::dom::{flatten_token_tape, ContextNode, ContextTree};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::wire_codec::{
    CompiledChannelWire, LegacyJsonToolset, NativeCodingToolset, ToolsetHList,
};
use crate::types::{ExoToolCall, TurnId, WorkspaceRelPath};
use portia_core::exo::{ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec};
use portia_core::{CartridgeBank, GrammarCartridgeSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExoWireProfile {
    #[default]
    LegacyJson,
    NativeSympathetic,
}

pub fn render_byte0_legend_for_profile(profile: ExoWireProfile) -> String {
    let mut legend = String::new();
    match profile {
        ExoWireProfile::LegacyJson => LegacyJsonToolset::append_byte0_legend(&mut legend),
        ExoWireProfile::NativeSympathetic => NativeCodingToolset::append_byte0_legend(&mut legend),
    }
    legend
}

/// Default per-turn token budget for outbound tool JSON, `fold` eDSL, or Python payload spans.
pub const DEFAULT_MAX_TOOL_PAYLOAD_TOKENS: usize = 4_096;

/// Default per-turn token budget for intra-CoT `## {Op} Plan` gear-shift spans.
pub const DEFAULT_MAX_PLAN_GEAR_TOKENS: usize = 512;

fn cached_exo_channel_grammar(
    profile: ExoWireProfile,
    channel: ExoChannel,
) -> Result<GrammarCartridgeSpec, HarnessInternalError> {
    type Cache = OnceLock<BTreeMap<ExoChannel, CompiledChannelWire>>;
    static LEGACY: Cache = OnceLock::new();
    static NATIVE: Cache = OnceLock::new();
    let cache = match profile {
        ExoWireProfile::LegacyJson => &LEGACY,
        ExoWireProfile::NativeSympathetic => &NATIVE,
    };
    let map = if let Some(map) = cache.get() {
        map
    } else {
        let mut built = BTreeMap::new();
        match profile {
            ExoWireProfile::LegacyJson => LegacyJsonToolset::collect_compiled_wires(&mut built)?,
            ExoWireProfile::NativeSympathetic => {
                NativeCodingToolset::collect_compiled_wires(&mut built)?
            }
        }
        cache.get_or_init(|| built)
    };
    map.get(&channel)
        .map(|wire| wire.grammar.clone())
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
        let hud_atom = |value: &str| {
            if value.contains(['[', ']', ',', '\r', '\n', '\0', '"']) {
                serde_json::Value::from(value).to_string()
            } else {
                value.to_owned()
            }
        };
        let rev = hud_atom(rev);
        let joined = uncommitted_dirty_paths
            .iter()
            .map(|path| hud_atom(path.as_str()))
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
    build_profile_branches(
        ExoWireProfile::default(),
        legal,
        arm_visit41_deflator,
        fold_hud_context,
        max_plan_tokens,
        max_payload_tokens,
    )
}

pub fn build_exo_isa_branches_for_profile(
    profile: ExoWireProfile,
    legal: &LegalExoChannelSet,
    arm_visit41_deflator: bool,
) -> Result<Vec<ExoIsaBranchSpec>, HarnessInternalError> {
    build_profile_branches(
        profile,
        legal,
        arm_visit41_deflator,
        None,
        DEFAULT_MAX_PLAN_GEAR_TOKENS,
        DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
    )
}

fn build_profile_branches(
    profile: ExoWireProfile,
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
        let payload_grammar = cached_exo_channel_grammar(profile, channel)?;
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

/// Parse and validate an [`ExoChannel`] payload into a typed [`ExoToolCall`], rejecting duplicate
/// JSON keys, unknown fields, and invalid argument ranges while keeping `Fold` permissive for both
/// fluent builder chains (with optional `[kv=...]` HUD banner) and JSON `{"script":"..."}`.
pub fn parse_channel_payload(
    channel: ExoChannel,
    raw_payload: &str,
) -> Result<ExoToolCall, ModelVisibleToolError> {
    parse_channel_payload_for_profile(ExoWireProfile::default(), channel, raw_payload)
}

pub fn parse_channel_payload_for_profile(
    profile: ExoWireProfile,
    channel: ExoChannel,
    raw_payload: &str,
) -> Result<ExoToolCall, ModelVisibleToolError> {
    match profile {
        ExoWireProfile::LegacyJson => LegacyJsonToolset::decode_exo_call(channel, raw_payload),
        ExoWireProfile::NativeSympathetic => {
            NativeCodingToolset::decode_exo_call(channel, raw_payload)
        }
    }
}
