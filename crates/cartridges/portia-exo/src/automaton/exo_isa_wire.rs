//! Option C (`15`-token Special-Token ISA + intra-CoT `## {Op} Plan` gear-shift)
//! [`ExoIsaBranchSpec`] lowering, Kleene-`*` `Fold` grammar + live `[kv=...]` HUD injection,
//! and strict duplicate-key-rejecting payload decoder (`0` I/O).

use super::LegalExoChannelSet;
use crate::dom::{flatten_token_tape, ContextNode, ContextTree};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::schema::wire_codec::{
    CompiledChannelWire, LegacyJsonToolset, NativeCodingToolset, ToolsetHList,
};
use crate::types::{
    BashRequest, EditRequest, ExoToolCall, LineSpanSpec, NonEmptyVec, ReadRequest, RespondRequest,
    RgRequest, SingleFileEdit, TurnId, WorkspaceRelPath,
};
pub use portia_core::exo::ExoWireProfile;
use portia_core::exo::{
    ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec, ParsedTmlNativeToolCall, TmlNativeToolKind,
    LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS,
};
use portia_core::{CartridgeBank, GrammarCartridgeSpec};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Byte-0 `tool_declare` payload for `profile`: the compact OpenAI JSON function-schema
/// array on [`ExoWireProfile::LegacyJson`], the concise non-JSON synopsis on
/// [`ExoWireProfile::NativeSympathetic`], first-party `actions_toolcall.BASH_TOOL` JSON on
/// [`ExoWireProfile::TmlNativeBash`], or the canonical 4-tool `tml_v0` JSON declarations on
/// [`ExoWireProfile::TmlNativeTools`].
pub fn render_byte0_legend_for_profile(profile: ExoWireProfile) -> String {
    match profile {
        ExoWireProfile::LegacyJson => crate::schema::render_exo_tool_declare_json(),
        ExoWireProfile::NativeSympathetic => {
            let mut legend = String::new();
            NativeCodingToolset::append_byte0_legend(&mut legend);
            legend
        }
        ExoWireProfile::TmlNativeBash => {
            portia_core::exo::TML_NATIVE_BASH_TOOL_DECLARE_JSON.to_string()
        }
        ExoWireProfile::TmlNativeTools => {
            portia_core::exo::render_tml_native_tools_declarations_json()
        }
    }
}

/// Kernel reference card teaching the non-JSON [`NativeCodingToolset`] payload surfaces.
pub const NATIVE_SYMPATHETIC_KERNEL_CARD: &str = concat!(
    "Exo Parent-Hub Actor-VM (`jj` colocated workspace, 1024-tok SWA + 8 Global hubs). All 13 opcodes above are live single-token channels.\n",
    "- `read`: `src/lib.rs:1-60` (or a comma-separated locus list `src/a.rs:1-20, src/b.rs`; omit `-hi` to read to end of file)\n",
    "- `rg`: `-i needle src` (optional `-F`, `-C n`, `-g glob`, `-m n`, `--offset n`, then `pattern [path]`)\n",
    "- `edit`: `src/lib.rs` then a conflict patch block: `<<<<<<<` / old lines / `=======` / new lines / `>>>>>>>`\n",
    "- `bash`: raw command line, e.g. `pytest -q` (optional leading `# @exo timeout_ms: n` header line)\n",
    "- `python`: raw Python source for the per-actor REPL cell\n",
    "- `fold`: plain-text retention script, e.g. `ctx.keep_goal().h2(\"Title\", \"...\").pin_file(\"src/lib.ext\", 1, 60).keep_last_turns(3).build()` or `del ctx.t0..=t2`\n",
    "- `commit`: one-line message, then a final trailer line `verify: pytest -q` naming the repo test runner\n",
    "- `fork`: `# fork: subtasks`, then `## name | implementer | doorway_fresh | prefixes` (role stance, boot mode, ownership), optional `# owned_path: src/a`, then a `~~~` fenced contract block\n",
    "- `msg_subagent`: `# @exo to: actor` header then the directive; `msg_parent`: intent prose under optional `# @exo symbol: …` / `# @exo blocking: true` headers\n",
    "- `respond`: summary prose with optional `# @exo changed_path: src/a` headers; `escalate`: blocker prose; `rewind`: required `# @exo to_turn: t2` header then the lesson prose\n",
);

/// Profile-matched anonymous system kernel card for Byte-0.
#[must_use]
pub fn render_kernel_card_for_profile(profile: ExoWireProfile) -> &'static str {
    match profile {
        ExoWireProfile::LegacyJson => portia_core::exo::DEFAULT_EXO_KERNEL_CARD,
        ExoWireProfile::NativeSympathetic => NATIVE_SYMPATHETIC_KERNEL_CARD,
        ExoWireProfile::TmlNativeBash => portia_core::exo::TML_NATIVE_BASH_SYSTEM_PROMPT,
        ExoWireProfile::TmlNativeTools => portia_core::exo::render_tml_native_tools_system_prompt(),
    }
}

/// Default per-turn token budget for outbound tool JSON, `fold` eDSL, or Python payload spans.
pub const DEFAULT_MAX_TOOL_PAYLOAD_TOKENS: usize = 4_096;

/// Default per-turn token budget for intra-CoT `## {Op} Plan` gear-shift spans.
pub const DEFAULT_MAX_PLAN_GEAR_TOKENS: usize = 512;

pub(crate) fn cached_exo_channel_grammar(
    profile: ExoWireProfile,
    channel: ExoChannel,
) -> Result<GrammarCartridgeSpec, HarnessInternalError> {
    if profile == ExoWireProfile::TmlNativeBash {
        if channel == ExoChannel::Bash {
            return Ok(GrammarCartridgeSpec::Unconstrained);
        }
        return Err(HarnessInternalError::SchemaLowering {
            detail: format!("TmlNativeBash permits only `bash`, got `{channel}`"),
        });
    }
    if profile == ExoWireProfile::TmlNativeTools {
        if LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS.contains(&channel) {
            return Ok(GrammarCartridgeSpec::Unconstrained);
        }
        return Err(HarnessInternalError::SchemaLowering {
            detail: format!(
                "TmlNativeTools permits only `bash`, `read`, `edit`, `rg`, or `respond`, got `{channel}`"
            ),
        });
    }
    type Cache = OnceLock<BTreeMap<ExoChannel, CompiledChannelWire>>;
    static LEGACY: Cache = OnceLock::new();
    static NATIVE: Cache = OnceLock::new();
    let cache = match profile {
        ExoWireProfile::LegacyJson => &LEGACY,
        ExoWireProfile::NativeSympathetic => &NATIVE,
        ExoWireProfile::TmlNativeBash | ExoWireProfile::TmlNativeTools => {
            unreachable!("handled above")
        }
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
            ExoWireProfile::TmlNativeBash | ExoWireProfile::TmlNativeTools => {
                unreachable!("handled above")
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
pub(crate) fn default_plan_header_for_channel(channel: ExoChannel) -> Option<&'static str> {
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
pub fn format_fold_kv_hud(hud: FoldHudTelemetry<'_>) -> String {
    let FoldHudTelemetry {
        context_tree,
        turns_elapsed,
        collapsible_turns,
        uncommitted_dirty_paths,
        dirty_base_rev_short,
        neglected_clause_indices,
    } = hud;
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

/// Inputs used together when compiling a live turn's channel automata.
#[derive(Clone, Copy, Debug)]
pub struct ExoBranchOptions<'a> {
    pub profile: ExoWireProfile,
    pub arm_visit41_deflator: bool,
    pub fold_hud: Option<FoldHudTelemetry<'a>>,
    pub max_plan_tokens: usize,
    pub max_payload_tokens: usize,
}

impl Default for ExoBranchOptions<'_> {
    fn default() -> Self {
        Self {
            profile: ExoWireProfile::default(),
            arm_visit41_deflator: false,
            fold_hud: None,
            max_plan_tokens: DEFAULT_MAX_PLAN_GEAR_TOKENS,
            max_payload_tokens: DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
        }
    }
}

pub fn build_exo_isa_branches(
    legal: &LegalExoChannelSet,
    options: ExoBranchOptions<'_>,
) -> Result<Vec<ExoIsaBranchSpec>, HarnessInternalError> {
    let ExoBranchOptions {
        profile,
        arm_visit41_deflator,
        fold_hud: fold_hud_context,
        max_plan_tokens,
        max_payload_tokens,
    } = options;
    if legal.is_empty() {
        return Err(HarnessInternalError::SchemaLowering {
            detail: "cannot build ExoIsaBranchSpec list for empty LegalExoChannelSet".to_string(),
        });
    }

    let eff_plan = max_plan_tokens.max(1);
    let eff_payload = max_payload_tokens.max(1);
    if profile == ExoWireProfile::TmlNativeBash {
        if !legal.contains(ExoChannel::Bash) {
            return Err(HarnessInternalError::SchemaLowering {
                detail: "TmlNativeBash requires `bash` in LegalExoChannelSet".to_string(),
            });
        }
        return Ok(vec![ExoIsaBranchSpec {
            channel: ExoChannel::Bash,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::ExoPayload(ExoChannel::Bash),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: eff_payload,
            prefill_hud_text: None,
        }]);
    }
    if profile == ExoWireProfile::TmlNativeTools {
        let mut branches = Vec::with_capacity(legal.len());
        for channel in legal.iter() {
            let payload_grammar = cached_exo_channel_grammar(profile, channel)?;
            branches.push(ExoIsaBranchSpec {
                channel,
                plan_gear_shift: None,
                payload_bank: CartridgeBank::ExoPayload(channel),
                payload_grammar,
                max_payload_tokens: eff_payload,
                prefill_hud_text: None,
            });
        }
        return Ok(branches);
    }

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
        let prefill_hud_text = (channel == ExoChannel::Fold).then(|| {
            format_fold_kv_hud(fold_hud_context.unwrap_or(FoldHudTelemetry {
                turns_elapsed: 1,
                collapsible_turns: 1,
                ..Default::default()
            }))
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

/// Normalize a `tml_v0` workspace path, sympathetically mapping `/app` -> `.` and `/app/<rel>` ->
/// `<rel>` (matching [`portia_core::exo::TML_NATIVE_TOOLS_SYSTEM_PROMPT`]) while rejecting
/// out-of-workspace absolute paths and `..` traversal via [`WorkspaceRelPath::new`].
pub(crate) fn normalize_tml_native_tools_rel_path(
    raw: &str,
) -> Result<WorkspaceRelPath, ModelVisibleToolError> {
    let trimmed = raw.trim();
    let stripped = if trimmed == "/app" || trimmed == "/app/" {
        "."
    } else if let Some(rel) = trimmed.strip_prefix("/app/") {
        rel
    } else {
        trimmed
    };
    Ok(WorkspaceRelPath::new(stripped)?)
}

/// Convert a validated [`ParsedTmlNativeToolCall`] from `portia_core::exo::tml_native_tools`
/// into the canonical [`ExoToolCall`] domain request (`0` duplicate JSON schema logic).
pub(crate) fn parsed_tml_native_tool_call_to_exo_call(
    parsed: &ParsedTmlNativeToolCall,
) -> Result<ExoToolCall, ModelVisibleToolError> {
    match parsed {
        ParsedTmlNativeToolCall::Bash { command } => {
            if command.contains('\0') {
                return Err(ModelVisibleToolError::InvalidToolJson {
                    detail: "bash `command` must not contain NUL bytes".to_string(),
                });
            }
            Ok(ExoToolCall::Bash(BashRequest {
                cmd: command.clone(),
                timeout_ms: None,
            }))
        }
        ParsedTmlNativeToolCall::Read {
            path,
            start_line,
            end_line,
        } => {
            let rel_path = normalize_tml_native_tools_rel_path(path)?;
            Ok(ExoToolCall::Read(ReadRequest {
                spans: NonEmptyVec::singleton(LineSpanSpec {
                    path: rel_path,
                    lo: *start_line,
                    hi: *end_line,
                }),
            }))
        }
        ParsedTmlNativeToolCall::Edit {
            path,
            old_string,
            new_string,
            replace_all,
        } => {
            let rel_path = normalize_tml_native_tools_rel_path(path)?;
            if old_string == new_string {
                return Err(ModelVisibleToolError::NoOpEdit {
                    path: rel_path.as_str().to_string(),
                });
            }
            Ok(ExoToolCall::Edit(EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: rel_path,
                    old: old_string.clone(),
                    new: new_string.clone(),
                    replace_all: *replace_all,
                }),
            }))
        }
        ParsedTmlNativeToolCall::Grep {
            pattern,
            path,
            glob,
            case_insensitive,
            context_lines,
            max_hits,
        } => {
            if pattern.is_empty() || pattern.contains('\0') {
                return Err(ModelVisibleToolError::InvalidToolJson {
                    detail: "grep `pattern` must be non-empty and NUL-free".to_string(),
                });
            }
            let rel_path = match path.as_deref().map(str::trim) {
                None | Some("") => WorkspaceRelPath::root_dot(),
                Some(p) => normalize_tml_native_tools_rel_path(p)?,
            };
            let clean_glob = match glob.as_deref().map(str::trim) {
                None | Some("") => None,
                Some(g) => {
                    if g.contains('\0') {
                        return Err(ModelVisibleToolError::InvalidToolJson {
                            detail: "grep `glob` must not contain NUL bytes".to_string(),
                        });
                    }
                    Some(g.to_owned())
                }
            };
            Ok(ExoToolCall::Rg(RgRequest {
                pat: pattern.clone(),
                path: rel_path,
                max_hits: max_hits.unwrap_or(crate::schema::defs::DEFAULT_RG_MAX_HITS),
                offset: 0,
                glob: clean_glob,
                case_insensitive: *case_insensitive,
                context_lines: context_lines.unwrap_or(0),
            }))
        }
    }
}

pub fn parse_channel_payload(
    profile: ExoWireProfile,
    channel: ExoChannel,
    raw_payload: &str,
) -> Result<ExoToolCall, ModelVisibleToolError> {
    match profile {
        ExoWireProfile::LegacyJson => LegacyJsonToolset::decode_exo_call(channel, raw_payload),
        ExoWireProfile::NativeSympathetic => {
            NativeCodingToolset::decode_exo_call(channel, raw_payload)
        }
        ExoWireProfile::TmlNativeBash => {
            if channel != ExoChannel::Bash {
                return Err(ModelVisibleToolError::IllegalToolCall {
                    tool: channel.as_str().to_string(),
                    detail: "TmlNativeBash permits only `bash`".to_string(),
                });
            }
            let cmd = portia_core::exo::parse_tml_native_bash_invoke_payload_with_header(
                "bash",
                raw_payload,
            )
            .map_err(|detail| ModelVisibleToolError::InvalidToolJson { detail })?;
            Ok(ExoToolCall::Bash(crate::types::BashRequest {
                cmd,
                timeout_ms: None,
            }))
        }
        ExoWireProfile::TmlNativeTools => {
            if channel == ExoChannel::Respond {
                if raw_payload.trim().is_empty() || raw_payload.contains('\0') {
                    return Err(ModelVisibleToolError::InvalidToolJson {
                        detail: "Empty assistant response with 0 tool calls.".to_string(),
                    });
                }
                return Ok(ExoToolCall::Respond(RespondRequest {
                    summary: raw_payload.to_owned(),
                    changed_paths: Vec::new(),
                }));
            }
            let Some(tool_kind) = TmlNativeToolKind::from_exo_channel(channel) else {
                return Err(ModelVisibleToolError::IllegalToolCall {
                    tool: channel.as_str().to_string(),
                    detail:
                        "TmlNativeTools permits only `bash`, `read`, `edit`, `grep`, or `respond`"
                            .to_string(),
                });
            };
            let parsed = portia_core::exo::parse_tml_native_tool_call_with_header(
                tool_kind.as_tool_name(),
                raw_payload,
            )
            .map_err(|detail| ModelVisibleToolError::InvalidToolJson { detail })?;
            parsed_tml_native_tool_call_to_exo_call(&parsed)
        }
    }
}

pub fn encode_channel_payload(
    profile: ExoWireProfile,
    call: &ExoToolCall,
) -> Result<String, ModelVisibleToolError> {
    match profile {
        ExoWireProfile::LegacyJson => LegacyJsonToolset::encode_exo_call(call),
        ExoWireProfile::NativeSympathetic => NativeCodingToolset::encode_exo_call(call),
        ExoWireProfile::TmlNativeBash => match call {
            ExoToolCall::Bash(req) => {
                Ok(portia_core::exo::encode_tml_native_bash_invoke_payload(&req.cmd))
            }
            ExoToolCall::Read(_)
            | ExoToolCall::Rg(_)
            | ExoToolCall::Edit(_)
            | ExoToolCall::Python(_)
            | ExoToolCall::Fold(_)
            | ExoToolCall::Commit(_)
            | ExoToolCall::Rewind(_)
            | ExoToolCall::Fork(_)
            | ExoToolCall::MsgSubagent(_)
            | ExoToolCall::MsgParent(_)
            | ExoToolCall::Escalate(_)
            | ExoToolCall::Respond(_) => Err(ModelVisibleToolError::IllegalToolCall {
                tool: call.channel().as_str().to_string(),
                detail: "TmlNativeBash supports only `bash`".to_string(),
            }),
        },
        ExoWireProfile::TmlNativeTools => match call {
            ExoToolCall::Bash(req) => Ok(portia_core::exo::encode_tml_native_tool_invoke_payload(
                &ParsedTmlNativeToolCall::Bash {
                    command: req.cmd.clone(),
                },
            )),
            ExoToolCall::Read(req) => {
                let [span] = req.spans.as_slice() else {
                    return Err(ModelVisibleToolError::IllegalToolCall {
                        tool: ExoChannel::Read.as_str().to_string(),
                        detail: "TmlNativeTools `read` supports a single span per call".to_string(),
                    });
                };
                Ok(portia_core::exo::encode_tml_native_tool_invoke_payload(
                    &ParsedTmlNativeToolCall::Read {
                        path: span.path.as_str().to_string(),
                        start_line: span.lo,
                        end_line: span.hi,
                    },
                ))
            }
            ExoToolCall::Edit(req) => {
                let [ed] = req.edits.as_slice() else {
                    return Err(ModelVisibleToolError::IllegalToolCall {
                        tool: ExoChannel::Edit.as_str().to_string(),
                        detail: "TmlNativeTools `edit` supports a single file edit per call"
                            .to_string(),
                    });
                };
                Ok(portia_core::exo::encode_tml_native_tool_invoke_payload(
                    &ParsedTmlNativeToolCall::Edit {
                        path: ed.path.as_str().to_string(),
                        old_string: ed.old.clone(),
                        new_string: ed.new.clone(),
                        replace_all: ed.replace_all,
                    },
                ))
            }
            ExoToolCall::Rg(req) => {
                let path = (req.path.as_str() != ".").then(|| req.path.as_str().to_string());
                let context_lines = (req.context_lines > 0).then_some(req.context_lines);
                let max_hits = (req.max_hits != crate::schema::defs::DEFAULT_RG_MAX_HITS)
                    .then_some(req.max_hits);
                Ok(portia_core::exo::encode_tml_native_tool_invoke_payload(
                    &ParsedTmlNativeToolCall::Grep {
                        pattern: req.pat.clone(),
                        path,
                        glob: req.glob.clone(),
                        case_insensitive: req.case_insensitive,
                        context_lines,
                        max_hits,
                    },
                ))
            }
            ExoToolCall::Respond(req) => {
                if req.summary.trim().is_empty() || req.summary.contains('\0') {
                    return Err(ModelVisibleToolError::InvalidToolJson {
                        detail: "respond summary must be non-empty and NUL-free".to_string(),
                    });
                }
                Ok(req.summary.clone())
            }
            ExoToolCall::Python(_)
            | ExoToolCall::Fold(_)
            | ExoToolCall::Commit(_)
            | ExoToolCall::Rewind(_)
            | ExoToolCall::Fork(_)
            | ExoToolCall::MsgSubagent(_)
            | ExoToolCall::MsgParent(_)
            | ExoToolCall::Escalate(_) => Err(ModelVisibleToolError::IllegalToolCall {
                tool: call.channel().as_str().to_string(),
                detail: "TmlNativeTools supports only `bash`, `read`, `edit`, `grep`, and `respond`"
                    .to_string(),
            }),
        },
    }
}
