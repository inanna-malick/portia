//! Boundary verification witnesses (`VerifiedSeededThink`, `VerifiedGuidedExoTurn`,
//! `VerifiedExoTurnActuation`) enforcing `|Type| == |ValidStates|` across `ExoEpistemicState`,
//! `ExoWireProfile` codecs/grammars, `MarkdownDoc::GENERATION_LARK`, and active thinking budgets
//! *before* touching the GPU worker or `JjSandbox` (`0` I/O).

use super::coalgebra::legal_channels_for_profile;
use super::exo_isa_wire::{
    cached_exo_channel_grammar, default_plan_header_for_channel, encode_channel_payload,
    format_fold_kv_hud, parse_channel_payload, FoldHudTelemetry,
};
use super::{ExoEpisodeState, LegalExoChannelSet, SessionAccessMode, WorktreePosture};
use crate::dom::{parse_fold_program, MarkdownDoc};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::scheduler::PlainBpeEncoder;
use crate::types::ExoToolCall;
use llguidance::{api::TopLevelGrammar, toktrie::ApproximateTokEnv, Matcher, ParserFactory};
use portia_core::exo::{
    ExoAssistantTurnSpec, ExoChannel, ExoGuidedPayloadInput, ExoGuidedReplayWireSpec,
    ExoGuidedTurnMode, ExoSeededThinkWireSpec, ExoTurnActuationWire, ExoTurnOrigin,
    ExoWireProfile, InklingPlainBpeTokens, ThinkStem, TmlReasoningEffort,
    DEFAULT_EXO_MAX_TURN_TOKENS,
};
use portia_core::GrammarCartridgeSpec;
use std::sync::OnceLock;
use thiserror::Error;

/// Typed boundary validation failure rejecting an invalid `SeededThink` or `GuidedReplay` request
/// before touching the worker or workspace sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GuidedTurnValidationError {
    #[error(
        "illegal ExoChannel `{channel}` in current epistemic state (posture={posture:?}, access_mode={access_mode:?}, turns_elapsed={turns_elapsed}); legal channels: {legal:?}"
    )]
    IllegalChannel {
        channel: ExoChannel,
        legal: LegalExoChannelSet,
        posture: WorktreePosture,
        access_mode: SessionAccessMode,
        turns_elapsed: u32,
    },
    #[error("thinking envelope `<|content_thinking|>` is disabled at effort={effort}")]
    ThinkingEnvelopeDisabled { effort: TmlReasoningEffort },
    #[error(
        "seeded thinking stem BPE length ({stem_tokens}) must be strictly less than active max_orient_thinking_tokens ({max_orient_thinking_tokens})"
    )]
    StemExceedsOrientBudget {
        stem_tokens: usize,
        max_orient_thinking_tokens: usize,
    },
    #[error("guided thinking BPE length ({tokens}) exceeds hard turn ceiling ({max_tokens})")]
    ThinkingTokenCeilingExceeded { tokens: usize, max_tokens: usize },
    #[error(
        "channel `{channel}` uses the workhorse fast-path without an intra-CoT `## Plan` gear-shift"
    )]
    UnexpectedPlanOnWorkhorseChannel { channel: ExoChannel },
    #[error("thinking Markdown rejected by `MarkdownDoc::GENERATION_LARK`: {detail}")]
    InvalidThinkingMarkdown { detail: String },
    #[error("payload does not match active wire profile `{profile:?}` for `{channel}`: {detail}")]
    WireProfileMismatch {
        profile: ExoWireProfile,
        channel: ExoChannel,
        detail: String,
    },
    #[error(
        "payload rejected by `{profile:?}` strict decoder for `{channel}`: {source}"
    )]
    PayloadDecodeError {
        profile: ExoWireProfile,
        channel: ExoChannel,
        source: ModelVisibleToolError,
    },
    #[error(
        "payload rejected by `{profile:?}` grammar automaton for `{channel}`: {detail}"
    )]
    PayloadGrammarRejected {
        profile: ExoWireProfile,
        channel: ExoChannel,
        detail: String,
    },
    #[error("plain BPE encoding failed: {detail}")]
    BpeEncodingError { detail: String },
    #[error("schema lowering failed: {detail}")]
    SchemaLowering { detail: String },
}

impl From<HarnessInternalError> for GuidedTurnValidationError {
    fn from(err: HarnessInternalError) -> Self {
        Self::SchemaLowering {
            detail: err.to_string(),
        }
    }
}

fn worker_limits() -> llguidance::api::ParserLimits {
    llguidance::api::ParserLimits {
        step_max_items: 250_000,
        max_items_in_row: 6_000,
        step_lexer_fuel: 500_000,
        ..Default::default()
    }
}

fn compile_byte_matcher(top: TopLevelGrammar) -> (Matcher, u32) {
    let bytes = ApproximateTokEnv::single_byte_env();
    let parser = ParserFactory::new_simple(&bytes).and_then(|mut factory| {
        *factory.limits_mut() = worker_limits();
        factory.quiet().create_parser(top)
    });
    (Matcher::new(parser), bytes.eos_token())
}

fn markdown_byte_matcher() -> &'static (Matcher, u32) {
    static MD: OnceLock<(Matcher, u32)> = OnceLock::new();
    MD.get_or_init(|| compile_byte_matcher(TopLevelGrammar::from_lark(MarkdownDoc::GENERATION_LARK.to_owned())))
}

fn validate_markdown_prefix(stem: &str) -> Result<(), GuidedTurnValidationError> {
    let (proto, _) = markdown_byte_matcher();
    let tokens: Vec<u32> = stem.bytes().map(u32::from).collect();
    let mut matcher = proto.clone();
    let accepted = matcher.validate_tokens(&tokens).map_err(|err| {
        GuidedTurnValidationError::InvalidThinkingMarkdown {
            detail: err.to_string(),
        }
    })?;
    if accepted != tokens.len() {
        return Err(GuidedTurnValidationError::InvalidThinkingMarkdown {
            detail: format!("invalid Markdown prefix at byte offset {accepted}"),
        });
    }
    Ok(())
}

fn validate_markdown_complete(doc: &str) -> Result<(), GuidedTurnValidationError> {
    let (proto, eos) = markdown_byte_matcher();
    let tokens: Vec<u32> = doc.bytes().map(u32::from).chain([*eos]).collect();
    let mut matcher = proto.clone();
    let accepted = matcher.validate_tokens(&tokens).map_err(|err| {
        GuidedTurnValidationError::InvalidThinkingMarkdown {
            detail: err.to_string(),
        }
    })?;
    if accepted != tokens.len() {
        let detail = if accepted + 1 == tokens.len() {
            "incomplete Markdown construct at end of thinking (unclosed code fence or heading)".to_string()
        } else {
            format!("invalid Markdown syntax at byte offset {accepted}")
        };
        return Err(GuidedTurnValidationError::InvalidThinkingMarkdown { detail });
    }
    Ok(())
}

fn validate_payload_against_grammar(
    profile: ExoWireProfile,
    channel: ExoChannel,
    grammar: &GrammarCartridgeSpec,
    wire_with_optional_hud: &str,
) -> Result<(), GuidedTurnValidationError> {
    match grammar {
        GrammarCartridgeSpec::Unconstrained => {
            if wire_with_optional_hud.trim().is_empty() {
                return Err(GuidedTurnValidationError::PayloadGrammarRejected {
                    profile,
                    channel,
                    detail: "unconstrained payload must contain at least one non-whitespace token"
                        .to_string(),
                });
            }
            Ok(())
        }
        GrammarCartridgeSpec::LiteralSet(lits) => {
            if lits
                .as_slice()
                .iter()
                .any(|cand| cand == wire_with_optional_hud)
            {
                Ok(())
            } else {
                Err(GuidedTurnValidationError::PayloadGrammarRejected {
                    profile,
                    channel,
                    detail: "payload does not match allowed literal set".to_string(),
                })
            }
        }
        GrammarCartridgeSpec::LarkGrammar(lark_src) => {
            let (mut matcher, eos) =
                compile_byte_matcher(TopLevelGrammar::from_lark((**lark_src).clone()));
            let tokens: Vec<u32> = wire_with_optional_hud
                .bytes()
                .map(u32::from)
                .chain([eos])
                .collect();
            let accepted = matcher.validate_tokens(&tokens).map_err(|err| {
                GuidedTurnValidationError::PayloadGrammarRejected {
                    profile,
                    channel,
                    detail: err.to_string(),
                }
            })?;
            if accepted != tokens.len() {
                return Err(GuidedTurnValidationError::PayloadGrammarRejected {
                    profile,
                    channel,
                    detail: format!("grammar rejected payload at byte offset {accepted}"),
                });
            }
            Ok(())
        }
        GrammarCartridgeSpec::JsonSchema(schema) => {
            let (mut matcher, eos) =
                compile_byte_matcher(TopLevelGrammar::from_json_schema(schema.clone()));
            let tokens: Vec<u32> = wire_with_optional_hud
                .bytes()
                .map(u32::from)
                .chain([eos])
                .collect();
            let accepted = matcher.validate_tokens(&tokens).map_err(|err| {
                GuidedTurnValidationError::PayloadGrammarRejected {
                    profile,
                    channel,
                    detail: err.to_string(),
                }
            })?;
            if accepted != tokens.len() {
                return Err(GuidedTurnValidationError::PayloadGrammarRejected {
                    profile,
                    channel,
                    detail: format!("JSON schema rejected payload at byte offset {accepted}"),
                });
            }
            Ok(())
        }
    }
}

fn normalize_lf(raw: &str) -> String {
    if raw.contains("\r\n") {
        raw.replace("\r\n", "\n")
    } else {
        raw.to_owned()
    }
}

/// Verified `SeededThink` witness proving open thinking envelope, `MarkdownDoc::GENERATION_LARK`
/// prefix admissibility, and `stem_tokens.len() < max_orient_thinking_tokens`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSeededThink {
    stem: ThinkStem,
    stem_tokens: InklingPlainBpeTokens,
}

impl VerifiedSeededThink {
    pub fn verify(
        stem: ThinkStem,
        episode: &ExoEpisodeState,
        bpe_encoder: &dyn PlainBpeEncoder,
    ) -> Result<Self, GuidedTurnValidationError> {
        if !episode.effort.opens_thinking_envelope() {
            return Err(GuidedTurnValidationError::ThinkingEnvelopeDisabled {
                effort: episode.effort,
            });
        }
        if episode.wire_profile.constrains_thinking_markdown() {
            validate_markdown_prefix(stem.as_str())?;
        } else if stem.as_str().contains('\0') {
            return Err(GuidedTurnValidationError::InvalidThinkingMarkdown {
                detail: "thinking stem contains NUL control byte".to_string(),
            });
        }
        let stem_tokens = bpe_encoder.encode_plain(stem.as_str()).map_err(|err| {
            GuidedTurnValidationError::BpeEncodingError {
                detail: err.to_string(),
            }
        })?;
        let budget = episode.max_orient_thinking_tokens.max(1);
        if stem_tokens.is_empty() || stem_tokens.len() >= budget {
            return Err(GuidedTurnValidationError::StemExceedsOrientBudget {
                stem_tokens: stem_tokens.len(),
                max_orient_thinking_tokens: budget,
            });
        }
        Ok(Self { stem, stem_tokens })
    }

    #[must_use]
    pub fn stem(&self) -> &ThinkStem {
        &self.stem
    }

    #[must_use]
    pub fn stem_tokens(&self) -> &InklingPlainBpeTokens {
        &self.stem_tokens
    }

    #[must_use]
    pub fn to_wire_spec(&self) -> ExoSeededThinkWireSpec {
        ExoSeededThinkWireSpec {
            stem_markdown: self.stem.clone(),
            stem_token_ids: self.stem_tokens.as_slice().to_vec(),
        }
    }
}

/// Verified `GuidedReplay` witness proving legal `ExoChannel` against `ExoEpistemicState`,
/// complete `MarkdownDoc::GENERATION_LARK` acceptance, and strict `ExoWireProfile` codec +
/// `.lark` grammar conformance before touching the worker or sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedGuidedExoTurn {
    orient_thinking_md: String,
    orient_tokens: InklingPlainBpeTokens,
    plan_body_md: Option<String>,
    plan_body_tokens: Option<InklingPlainBpeTokens>,
    channel: ExoChannel,
    parsed_call: ExoToolCall,
    raw_payload: String,
    payload_tokens: InklingPlainBpeTokens,
    wire_profile: ExoWireProfile,
}

impl VerifiedGuidedExoTurn {
    pub fn verify(
        spec: ExoAssistantTurnSpec,
        episode: &ExoEpisodeState,
        bpe_encoder: &dyn PlainBpeEncoder,
    ) -> Result<Self, GuidedTurnValidationError> {
        let legal = legal_channels_for_profile(&episode.epistemic, episode.wire_profile);
        if !legal.contains(spec.channel) {
            return Err(GuidedTurnValidationError::IllegalChannel {
                channel: spec.channel,
                legal,
                posture: episode.epistemic.posture,
                access_mode: episode.epistemic.access_mode,
                turns_elapsed: episode.epistemic.turns_elapsed,
            });
        }

        let orient_thinking_md = normalize_lf(&spec.thinking);
        if orient_thinking_md.contains('\0') || orient_thinking_md.contains('\r') {
            return Err(GuidedTurnValidationError::InvalidThinkingMarkdown {
                detail: "thinking contains NUL or bare CR control byte".to_string(),
            });
        }
        if !episode.effort.opens_thinking_envelope()
            && (!orient_thinking_md.is_empty() || spec.plan.is_some())
        {
            return Err(GuidedTurnValidationError::ThinkingEnvelopeDisabled {
                effort: episode.effort,
            });
        }

        let (plan_body_md, plan_body_tokens) = match spec.plan {
            None => {
                if episode.effort.opens_thinking_envelope()
                    && episode.wire_profile.constrains_thinking_markdown()
                {
                    validate_markdown_complete(&orient_thinking_md)?;
                }
                (None, None)
            }
            Some(raw_plan) => {
                if !episode.wire_profile.uses_exo_15_opcode_isa() {
                    return Err(GuidedTurnValidationError::UnexpectedPlanOnWorkhorseChannel {
                        channel: spec.channel,
                    });
                }
                let Some(plan_hdr) = default_plan_header_for_channel(spec.channel) else {
                    return Err(GuidedTurnValidationError::UnexpectedPlanOnWorkhorseChannel {
                        channel: spec.channel,
                    });
                };
                let norm_plan = normalize_lf(&raw_plan);
                if norm_plan.contains('\0') || norm_plan.contains('\r') {
                    return Err(GuidedTurnValidationError::InvalidThinkingMarkdown {
                        detail: "plan contains NUL or bare CR control byte".to_string(),
                    });
                }
                let trimmed_hdr = plan_hdr.trim_start_matches('\n');
                let stripped_body = norm_plan
                    .strip_prefix(plan_hdr)
                    .or_else(|| norm_plan.strip_prefix(trimmed_hdr))
                    .unwrap_or(norm_plan.as_str())
                    .to_owned();
                validate_markdown_complete(&orient_thinking_md)?;
                let combined_doc = format!("{orient_thinking_md}{plan_hdr}{stripped_body}");
                validate_markdown_complete(&combined_doc)?;
                let plan_toks = bpe_encoder.encode_plain(&stripped_body).map_err(|err| {
                    GuidedTurnValidationError::BpeEncodingError {
                        detail: err.to_string(),
                    }
                })?;
                if plan_toks.len() > DEFAULT_EXO_MAX_TURN_TOKENS {
                    return Err(GuidedTurnValidationError::ThinkingTokenCeilingExceeded {
                        tokens: plan_toks.len(),
                        max_tokens: DEFAULT_EXO_MAX_TURN_TOKENS,
                    });
                }
                (Some(stripped_body), Some(plan_toks))
            }
        };

        let orient_tokens = bpe_encoder
            .encode_plain(&orient_thinking_md)
            .map_err(|err| GuidedTurnValidationError::BpeEncodingError {
                detail: err.to_string(),
            })?;
        if orient_tokens.len() > DEFAULT_EXO_MAX_TURN_TOKENS {
            return Err(GuidedTurnValidationError::ThinkingTokenCeilingExceeded {
                tokens: orient_tokens.len(),
                max_tokens: DEFAULT_EXO_MAX_TURN_TOKENS,
            });
        }

        let wire_profile = episode.wire_profile;
        let (raw_payload, parsed_call) = match spec.payload {
            ExoGuidedPayloadInput::WireText(raw) => {
                let norm = normalize_lf(&raw);
                let call = parse_channel_payload(wire_profile, spec.channel, &norm).map_err(
                    |source| GuidedTurnValidationError::PayloadDecodeError {
                        profile: wire_profile,
                        channel: spec.channel,
                        source,
                    },
                )?;
                (norm, call)
            }
            ExoGuidedPayloadInput::StructuredJson(obj) => match wire_profile {
                ExoWireProfile::NativeSympathetic => {
                    return Err(GuidedTurnValidationError::WireProfileMismatch {
                        profile: wire_profile,
                        channel: spec.channel,
                        detail: "structured JSON object payloads are admissible only on `LegacyJson`, `TmlNativeBash`, or `TmlNativeTools`".to_string(),
                    });
                }
                ExoWireProfile::TmlNativeBash => {
                    if spec.channel != ExoChannel::Bash {
                        return Err(GuidedTurnValidationError::WireProfileMismatch {
                            profile: wire_profile,
                            channel: spec.channel,
                            detail: "`TmlNativeBash` permits only `bash` tool calls".to_string(),
                        });
                    }
                    let candidate_wire = if obj.contains_key("name") && obj.contains_key("args") {
                        serde_json::Value::Object(obj).to_string()
                    } else if let Some(cmd_str) = obj
                        .get("command")
                        .or_else(|| obj.get("cmd"))
                        .and_then(serde_json::Value::as_str)
                        .filter(|_| obj.len() == 1)
                    {
                        portia_core::exo::encode_tml_native_bash_invoke_payload(cmd_str)
                    } else {
                        serde_json::Value::Object(obj).to_string()
                    };
                    let call = parse_channel_payload(wire_profile, spec.channel, &candidate_wire)
                        .map_err(|source| GuidedTurnValidationError::PayloadDecodeError {
                            profile: wire_profile,
                            channel: spec.channel,
                            source,
                        })?;
                    (candidate_wire, call)
                }
                ExoWireProfile::TmlNativeTools => {
                    if spec.channel == ExoChannel::Respond {
                        let summary_str = obj
                            .get("summary")
                            .or_else(|| obj.get("response"))
                            .or_else(|| obj.get("text"))
                            .and_then(serde_json::Value::as_str)
                            .filter(|_| obj.len() == 1)
                            .ok_or_else(|| GuidedTurnValidationError::WireProfileMismatch {
                                profile: wire_profile,
                                channel: spec.channel,
                                detail: "`TmlNativeTools` `respond` expects a plain-text payload string or `{\"summary\": \"...\"}`".to_string(),
                            })?;
                        let norm = normalize_lf(summary_str);
                        let call = parse_channel_payload(wire_profile, spec.channel, &norm)
                            .map_err(|source| GuidedTurnValidationError::PayloadDecodeError {
                                profile: wire_profile,
                                channel: spec.channel,
                                source,
                            })?;
                        (norm, call)
                    } else if let Some(tool_kind) =
                        portia_core::exo::TmlNativeToolKind::from_exo_channel(spec.channel)
                    {
                        let raw_obj_json = serde_json::Value::Object(obj.clone()).to_string();
                        let parsed_tml = portia_core::exo::parse_tml_native_tool_call_with_header(
                            tool_kind.as_tool_name(),
                            &raw_obj_json,
                        )
                        .map_err(|detail| GuidedTurnValidationError::PayloadDecodeError {
                            profile: wire_profile,
                            channel: spec.channel,
                            source: ModelVisibleToolError::InvalidToolJson { detail },
                        })?;
                        let call =
                            super::exo_isa_wire::parsed_tml_native_tool_call_to_exo_call(&parsed_tml)
                                .map_err(|source| GuidedTurnValidationError::PayloadDecodeError {
                                    profile: wire_profile,
                                    channel: spec.channel,
                                    source,
                                })?;
                        let candidate_wire = if obj.contains_key("name") && obj.contains_key("args")
                        {
                            raw_obj_json
                        } else {
                            parsed_tml.encode_invoke_json()
                        };
                        (candidate_wire, call)
                    } else {
                        return Err(GuidedTurnValidationError::WireProfileMismatch {
                            profile: wire_profile,
                            channel: spec.channel,
                            detail: "`TmlNativeTools` permits only `bash`, `read`, `edit`, `rg`, or `respond`".to_string(),
                        });
                    }
                }
                ExoWireProfile::LegacyJson => {
                    if spec.channel == ExoChannel::Python {
                        return Err(GuidedTurnValidationError::WireProfileMismatch {
                            profile: wire_profile,
                            channel: spec.channel,
                            detail: "structured JSON object payloads are admissible only on `LegacyJson` JSON-object channels".to_string(),
                        });
                    }
                    let json_wire = serde_json::Value::Object(obj).to_string();
                    let call = parse_channel_payload(wire_profile, spec.channel, &json_wire)
                        .map_err(|source| GuidedTurnValidationError::PayloadDecodeError {
                            profile: wire_profile,
                            channel: spec.channel,
                            source,
                        })?;
                    let effective_wire = if spec.channel == ExoChannel::Fold {
                        encode_channel_payload(wire_profile, &call).map_err(|source| {
                            GuidedTurnValidationError::PayloadDecodeError {
                                profile: wire_profile,
                                channel: spec.channel,
                                source,
                            }
                        })?
                    } else {
                        json_wire
                    };
                    (effective_wire, call)
                }
            },
        };

        if let ExoToolCall::Fold(ref fold_req) = parsed_call {
            let prog = parse_fold_program(&fold_req.script).map_err(|source| {
                GuidedTurnValidationError::PayloadDecodeError {
                    profile: wire_profile,
                    channel: spec.channel,
                    source,
                }
            })?;
            prog.validate_pin_paths().map_err(|source| {
                GuidedTurnValidationError::PayloadDecodeError {
                    profile: wire_profile,
                    channel: spec.channel,
                    source,
                }
            })?;
        }

        let grammar = cached_exo_channel_grammar(wire_profile, spec.channel)?;
        let grammar_input = if spec.channel == ExoChannel::Fold {
            let hud = format_fold_kv_hud(FoldHudTelemetry {
                context_tree: Some(&episode.context_tree),
                turns_elapsed: episode.epistemic.turns_elapsed,
                collapsible_turns: episode.epistemic.collapsible_turns,
                uncommitted_dirty_paths: &episode.uncommitted_dirty_paths,
                dirty_base_rev_short: episode.dirty_base_rev_short.as_deref(),
                neglected_clause_indices: &episode.neglected_clause_indices,
            });
            format!("{hud}{raw_payload}")
        } else {
            raw_payload.clone()
        };
        validate_payload_against_grammar(wire_profile, spec.channel, &grammar, &grammar_input)?;

        let payload_tokens =
            bpe_encoder
                .encode_plain(&raw_payload)
                .map_err(|err| GuidedTurnValidationError::BpeEncodingError {
                    detail: err.to_string(),
                })?;

        Ok(Self {
            orient_thinking_md,
            orient_tokens,
            plan_body_md,
            plan_body_tokens,
            channel: spec.channel,
            parsed_call,
            raw_payload,
            payload_tokens,
            wire_profile,
        })
    }

    #[must_use]
    pub const fn channel(&self) -> ExoChannel {
        self.channel
    }

    #[must_use]
    pub const fn parsed_call(&self) -> &ExoToolCall {
        &self.parsed_call
    }

    #[must_use]
    pub fn orient_thinking_md(&self) -> &str {
        &self.orient_thinking_md
    }

    #[must_use]
    pub const fn orient_tokens(&self) -> &InklingPlainBpeTokens {
        &self.orient_tokens
    }

    #[must_use]
    pub fn plan_body_md(&self) -> Option<&str> {
        self.plan_body_md.as_deref()
    }

    #[must_use]
    pub const fn plan_body_tokens(&self) -> Option<&InklingPlainBpeTokens> {
        self.plan_body_tokens.as_ref()
    }

    #[must_use]
    pub fn raw_payload(&self) -> &str {
        &self.raw_payload
    }

    #[must_use]
    pub const fn payload_tokens(&self) -> &InklingPlainBpeTokens {
        &self.payload_tokens
    }

    #[must_use]
    pub const fn wire_profile(&self) -> ExoWireProfile {
        self.wire_profile
    }

    #[must_use]
    pub fn to_wire_spec(&self) -> ExoGuidedReplayWireSpec {
        ExoGuidedReplayWireSpec {
            orient_thinking_md: self.orient_thinking_md.clone(),
            orient_token_ids: self.orient_tokens.as_slice().to_vec(),
            plan_body_md: self.plan_body_md.clone(),
            plan_body_token_ids: self
                .plan_body_tokens
                .as_ref()
                .map_or_else(Vec::new, |t| t.as_slice().to_vec()),
            channel: self.channel,
            raw_payload: self.raw_payload.clone(),
            payload_token_ids: self.payload_tokens.as_slice().to_vec(),
        }
    }
}

/// Closed 2-variant verified actuation witness ready for coalgebraic `ActorScheduler` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifiedExoTurnActuation {
    SeededThink(VerifiedSeededThink),
    GuidedReplay(Box<VerifiedGuidedExoTurn>),
}

impl VerifiedExoTurnActuation {
    pub fn verify(
        mode: ExoGuidedTurnMode,
        episode: &ExoEpisodeState,
        bpe_encoder: &dyn PlainBpeEncoder,
    ) -> Result<Self, GuidedTurnValidationError> {
        match mode {
            ExoGuidedTurnMode::SeededThink(stem) => {
                VerifiedSeededThink::verify(stem, episode, bpe_encoder).map(Self::SeededThink)
            }
            ExoGuidedTurnMode::GuidedReplay(spec) => {
                VerifiedGuidedExoTurn::verify(spec, episode, bpe_encoder)
                    .map(|v| Self::GuidedReplay(Box::new(v)))
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn turn_origin(&self) -> ExoTurnOrigin {
        match self {
            Self::SeededThink(_) => ExoTurnOrigin::SeededThink,
            Self::GuidedReplay(_) => ExoTurnOrigin::GuidedReplay,
        }
    }

    #[must_use]
    pub fn to_wire_spec(&self) -> ExoTurnActuationWire {
        match self {
            Self::SeededThink(s) => ExoTurnActuationWire::SeededThink(s.to_wire_spec()),
            Self::GuidedReplay(g) => ExoTurnActuationWire::GuidedReplay(g.to_wire_spec()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::ContextNode;
    use crate::scheduler::BytePlusOneBpeEncoder;
    use crate::ExoEpistemicState;
    use portia_core::hylo::RoseTree;

    fn fresh_episode(profile: ExoWireProfile) -> ExoEpisodeState {
        let tree = RoseTree {
            label: ContextNode::RootSession,
            children: Vec::new(),
        };
        let mut ep = ExoEpisodeState::new(ExoEpistemicState::default(), tree);
        ep.wire_profile = profile;
        ep.max_orient_thinking_tokens = 256;
        ep
    }

    #[test]
    fn exo_turn_origin_roundtrips_and_separates_autonomous_coda_from_guided_replay() {
        for origin in ExoTurnOrigin::ALL {
            let json = serde_json::to_string(&origin).unwrap();
            let parsed: ExoTurnOrigin = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, origin);
            assert_eq!(origin.as_str().parse::<ExoTurnOrigin>().unwrap(), origin);
            let expected_auto = match origin {
                ExoTurnOrigin::Stock
                | ExoTurnOrigin::DeflatedSibling
                | ExoTurnOrigin::SeededThink => true,
                ExoTurnOrigin::GuidedReplay => false,
            };
            assert_eq!(origin.is_autonomous_coda(), expected_auto);
        }
    }

    #[test]
    fn seeded_think_validates_markdown_prefix_and_active_thinking_budget() {
        let mut ep = fresh_episode(ExoWireProfile::LegacyJson);
        let enc = BytePlusOneBpeEncoder;

        // Multi-line stem with open code fence + quotes + trailing newline pivot is a valid prefix:
        let stem = ThinkStem::try_new(
            "## [inspect] Checking parser\nWe saw `foo(\"bar\")` fail.\n```python\ndef fix():\n",
        )
        .unwrap();
        let verified = VerifiedExoTurnActuation::verify(
            ExoGuidedTurnMode::SeededThink(stem.clone()),
            &ep,
            &enc,
        )
        .unwrap();
        assert_eq!(verified.turn_origin(), ExoTurnOrigin::SeededThink);
        assert!(stem.as_str().ends_with('\n'));

        // Stem exceeding active orient budget is rejected before touching worker:
        ep.max_orient_thinking_tokens = 12;
        let budget_err =
            VerifiedExoTurnActuation::verify(ExoGuidedTurnMode::SeededThink(stem), &ep, &enc)
                .unwrap_err();
        assert!(matches!(
            budget_err,
            GuidedTurnValidationError::StemExceedsOrientBudget { .. }
        ));

        // Invalid 7-hash Markdown heading prefix is rejected at the door:
        ep.max_orient_thinking_tokens = 256;
        let bad_md = ThinkStem::try_new("####### invalid heading\n").unwrap();
        let md_err =
            VerifiedExoTurnActuation::verify(ExoGuidedTurnMode::SeededThink(bad_md), &ep, &enc)
                .unwrap_err();
        assert!(matches!(
            md_err,
            GuidedTurnValidationError::InvalidThinkingMarkdown { .. }
        ));

        // Outer tml_v0 envelope spoofing and empty stems fail closed:
        assert!(ThinkStem::try_new("").is_err());
        assert!(ThinkStem::try_new("<|content_thinking|>hello").is_err());
    }

    #[test]
    fn guided_replay_rejects_illegal_epistemic_channels_and_wire_profile_mismatches() {
        let enc = BytePlusOneBpeEncoder;
        let ep_legacy = fresh_episode(ExoWireProfile::LegacyJson);

        // 1. Premature `respond` on unverified Turn-0 ReadWrite root is epistemically illegal:
        let illegal_respond = ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Done.\n","channel":"respond","payload":{"summary":"ship it"}}"#,
        )
        .unwrap();
        let err_ep = VerifiedGuidedExoTurn::verify(illegal_respond, &ep_legacy, &enc).unwrap_err();
        assert!(matches!(
            err_ep,
            GuidedTurnValidationError::IllegalChannel {
                channel: ExoChannel::Respond,
                ..
            }
        ));

        // 2. Turn-0 `fold` is epistemically sealed (`turns_elapsed == 0`):
        let illegal_fold = ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Fold.\n","channel":"fold","payload":"del ctx.t0"}"#,
        )
        .unwrap();
        assert!(matches!(
            VerifiedGuidedExoTurn::verify(illegal_fold, &ep_legacy, &enc).unwrap_err(),
            GuidedTurnValidationError::IllegalChannel {
                channel: ExoChannel::Fold,
                ..
            }
        ));

        // 3. Duplicate JSON keys fail closed at `from_json_str`:
        assert!(ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"a","channel":"read","payload":{"path":"a.rs","path":"b.rs"}}"#
        )
        .is_err());

        // 4. Unclosed Markdown code fence in `thinking` fails closed (`!is_accepting()`):
        let unclosed_fence = ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"```rs\nfn main() {}\n","channel":"read","payload":{"path":"src/lib.rs"}}"#,
        )
        .unwrap();
        assert!(matches!(
            VerifiedGuidedExoTurn::verify(unclosed_fence, &ep_legacy, &enc).unwrap_err(),
            GuidedTurnValidationError::InvalidThinkingMarkdown { .. }
        ));

        // 5. Wire-profile mismatch: NativeSympathetic rejects LegacyJson object/string syntax,
        //    and accepts native `src/lib.rs:1-40` syntax; LegacyJson does the exact converse!
        let ep_native = fresh_episode(ExoWireProfile::NativeSympathetic);
        let json_obj_spec = ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Inspect lib.\n","channel":"read","payload":{"path":"src/lib.rs"}}"#,
        )
        .unwrap();
        let ok_legacy =
            VerifiedGuidedExoTurn::verify(json_obj_spec.clone(), &ep_legacy, &enc).unwrap();
        assert_eq!(ok_legacy.channel(), ExoChannel::Read);
        assert!(matches!(
            VerifiedGuidedExoTurn::verify(json_obj_spec, &ep_native, &enc).unwrap_err(),
            GuidedTurnValidationError::WireProfileMismatch { .. }
        ));

        let native_spec = ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Inspect lib.\n","channel":"read","payload":"src/lib.rs:1-40"}"#,
        )
        .unwrap();
        let ok_native =
            VerifiedGuidedExoTurn::verify(native_spec.clone(), &ep_native, &enc).unwrap();
        assert_eq!(ok_native.channel(), ExoChannel::Read);
        assert!(VerifiedGuidedExoTurn::verify(native_spec, &ep_legacy, &enc).is_err());
    }
}
