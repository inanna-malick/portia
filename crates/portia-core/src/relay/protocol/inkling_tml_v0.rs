//! `InklingTmlV0Protocol` — 1-RTT `GenerateSpan` native `tml_v0` `WireProtocol` (`ADR-01`, `ADR-06`).

use super::{RelayDispatchStyle, WireProtocol};
use crate::coords::{CapturedLayerState, LoopSiteCoord, SiteMap};
use crate::exo::{
    validate_framed_wire, ExoChannel, RoutedSpanBranch, SnapshotId, ThinkingSpanSpec, TmlRouteTag,
    TmlToolCallWire, INKLING_NATURAL_VOCAB_LIMIT, INKLING_UNPADDED_VOCAB_SIZE, TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON,
    TOK_INVOKE_TOOL_TEXT, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use crate::machine::{GenerateSpanDemand, GenerateSpanReply, TurnCoalgebraStep, TurnSpanCont};
use crate::relay::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use crate::{CartridgeBank, CoreProtocolError, PenOwner, RouteTag};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Parsed semantic action produced at the end of an `InklingTmlV0Protocol` turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InklingTurnAction {
    ToolJson {
        channel: ExoChannel,
        call: TmlToolCallWire,
    },
    ToolText {
        channel: ExoChannel,
        source: String,
    },
    AssistantText {
        text: String,
    },
}

/// Declarative per-turn specification passed to `InklingTmlV0Protocol` (`ADR-01`, `ADR-03`, `ADR-06`, `ADR-08`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingTurnSpec {
    pub orient_bank: CartridgeBank,
    pub thinking_phase: Option<ThinkingSpanSpec>,
    pub routed_branches: Vec<RoutedSpanBranch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub save_pre_turn_snapshot: Option<SnapshotId>,
    pub save_post_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_sites: Vec<LoopSiteCoord>,
    #[serde(default)]
    pub capture_residual: bool,
}

/// Raw worker reply payload consumed when completing an `InklingTmlV0Protocol` span turn (`ADR-03`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingSpanTurnOutput {
    pub selected_branch_id: String,
    pub thinking_token_ids: Vec<u32>,
    pub thinking_text: String,
    pub thinking_truncated: bool,
    pub thinking_stripped_from_kv: bool,
    pub header_token_ids: Vec<u32>,
    pub payload_token_ids: Vec<u32>,
    pub payload_text: String,
    pub close_token_ids: Vec<u32>,
    pub seq_len_after: usize,
    pub spans: Vec<PenSpanRecord>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

/// Internal turn state owned by `RelayMachine<InklingTmlV0Protocol>`.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingRelayState {
    pub bank_resolution: BankResolutionPolicy,
    pub spec: Option<InklingTurnSpec>,
    pub spans: Vec<PenSpanRecord>,
}

fn span_violation(step: usize, detail: impl Into<String>) -> CoreProtocolError {
    CoreProtocolError::SinglePenViolation {
        step,
        detail: detail.into(),
    }
}

const fn is_legal_assistant_control_token(tok: u32) -> bool {
    matches!(
        tok,
        TOK_MESSAGE_MODEL
            | TOK_CONTENT_TEXT
            | TOK_MODEL_END_SAMPLING
            | TOK_CONTENT_THINKING
            | TOK_END_MESSAGE
            | TOK_INVOKE_TOOL_JSON
            | TOK_INVOKE_TOOL_TEXT
    )
}

const fn is_route_open_token(tok: u32) -> Option<TmlRouteTag> {
    match tok {
        TOK_CONTENT_TEXT => Some(TmlRouteTag::ContentText),
        TOK_INVOKE_TOOL_JSON => Some(TmlRouteTag::InvokeToolJson),
        TOK_INVOKE_TOOL_TEXT => Some(TmlRouteTag::InvokeToolText),
        _ => None,
    }
}

fn check_no_forbidden_tokens(tokens: &[u32], step: usize, label: &str) -> Result<(), CoreProtocolError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        if tok == TOK_IMAGE_PLACEHOLDER || tok >= INKLING_UNPADDED_VOCAB_SIZE as u32 {
            return Err(span_violation(
                step,
                format!("forbidden or out-of-vocab token {tok} in {label}[{pos}]"),
            ));
        }
        if tok >= INKLING_NATURAL_VOCAB_LIMIT && !is_legal_assistant_control_token(tok) {
            return Err(span_violation(
                step,
                format!("reserved/unused control token {tok} in {label}[{pos}]"),
            ));
        }
    }
    Ok(())
}

fn check_all_plain_tokens(tokens: &[u32], step: usize, label: &str) -> Result<(), CoreProtocolError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        if tok >= INKLING_NATURAL_VOCAB_LIMIT {
            return Err(span_violation(
                step,
                format!("expected plain BPE token (< {INKLING_NATURAL_VOCAB_LIMIT}) in {label}[{pos}], got {tok}"),
            ));
        }
    }
    Ok(())
}

fn resolve_branch_channel(branch: &RoutedSpanBranch) -> Option<ExoChannel> {
    match branch.payload_bank {
        CartridgeBank::ExoPayload(ch) | CartridgeBank::ExoPlan(ch) => Some(ch),
        _ => ExoChannel::parse_flexible(&branch.branch_id),
    }
}

fn bank_matches_resolution(
    observed: CartridgeBank,
    requested: CartridgeBank,
    policy: &BankResolutionPolicy,
) -> bool {
    let resolved = policy.resolve(requested);
    match policy {
        BankResolutionPolicy::UnpatchedBaseTrunk => observed == CartridgeBank::Base,
        BankResolutionPolicy::ManifestMounted(_) => observed == resolved,
        BankResolutionPolicy::AllRequestedMounted => {
            observed == resolved || observed == CartridgeBank::Base
        }
    }
}

/// Native `thinkingmachines/Inkling-2-Mini` `tml_v0` span-level protocol (`ADR-01`, `ADR-06`, `ADR-08`).
///
/// ### Canonical `PenSpanRecord` Schedule Verified by `verify_pen_schedule`
/// 1. When `thinking_phase` is retained in KV (`thinking_stripped_from_kv == false`):
///    - `TurnOpenPrefill` (`HarnessPen`, `None -> thinking_bank`): `<|message_model|><|content_thinking|>` (`[200_001, 200_008]`)
///    - `ThinkingBody` (`PayloadPen`, `Some(thinking_bank) -> thinking_bank`): generated CoT plain tokens
///    - `PostThinkingPrefill` (`HarnessPen`, `None -> OrientTrunk`): `<|end_message|><|message_model|>` (`[200_010, 200_001]`)
/// 2. When `thinking_stripped_from_kv == true` (or `thinking_phase == None`):
///    - `TurnOpenPrefill` (`HarnessPen`, `None -> OrientTrunk`): `<|message_model|>` (`[200_001]`)
/// 3. Action routing & payload:
///    - `ModeLabel` (`RouterPen`, `Some(OrientTrunk) -> OrientTrunk`): `[*encode_plain(branch_id), 200_049, *header_token_ids]` (or `[200_004, *header_token_ids]` on `ContentText`)
///    - `PayloadBody` (`PayloadPen`, `Some(ExoPayload(ch)) -> ExoPayload(ch)` across body tokens, detaching `consumer_bank -> Base` on `TOK_END_MESSAGE (200_010)`)
///    - `TurnComplete` (`HarnessPen`, `None -> Base`): `TOK_MODEL_END_SAMPLING (200_006)`
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InklingTmlV0Protocol;

impl InklingTmlV0Protocol {
    /// Strip completed `<|content_thinking|>...<|end_message|>` spans from `spans`, collapsing
    /// `TurnOpenPrefill` to `<|message_model|>` (`[200_001]`) under `resolved_orient_bank` and
    /// re-indexing `step_index` contiguously (`ADR-01`, `ADR-08`).
    #[must_use]
    pub fn strip_completed_thinking_spans(
        spans: &[PenSpanRecord],
        resolved_orient_bank: CartridgeBank,
    ) -> Vec<PenSpanRecord> {
        let has_thinking = spans.iter().any(|s| {
            matches!(
                s.phase,
                RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill
            )
        });
        if !has_thinking {
            return spans.to_vec();
        }
        let mut out = Vec::with_capacity(spans.len());
        for span in spans {
            match span.phase {
                RelayPhase::TurnOpenPrefill => {
                    out.push(PenSpanRecord {
                        step_index: out.len(),
                        phase: RelayPhase::TurnOpenPrefill,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: resolved_orient_bank,
                        text: "<|message_model|>".to_string(),
                        token_ids: vec![TOK_MESSAGE_MODEL],
                    });
                }
                RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill => {}
                RelayPhase::ModeLabel
                | RelayPhase::PayloadBody
                | RelayPhase::TurnComplete
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostPlanPrefill => {
                    let mut cloned = span.clone();
                    cloned.step_index = out.len();
                    out.push(cloned);
                }
            }
        }
        out
    }

    /// Validate and lower a worker `InklingSpanTurnOutput` into a `CompletedRelayTurn<Self>`.
    pub fn finalize_span_output(
        bank_resolution: &BankResolutionPolicy,
        spec: &InklingTurnSpec,
        mut output: InklingSpanTurnOutput,
    ) -> Result<CompletedRelayTurn<Self>, CoreProtocolError> {
        let mut seen_branch_ids = std::collections::BTreeSet::new();
        for b in &spec.routed_branches {
            if !seen_branch_ids.insert(b.branch_id.as_str()) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "duplicate branch_id {:?} in InklingTurnSpec routed_branches",
                    b.branch_id
                )));
            }
        }
        let branch = spec
            .routed_branches
            .iter()
            .find(|b| b.branch_id == output.selected_branch_id)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(format!(
                    "selected_branch_id {:?} is not present in InklingTurnSpec routed_branches",
                    output.selected_branch_id
                ))
            })?;

        check_all_plain_tokens(&output.thinking_token_ids, 0, "thinking_token_ids")?;
        check_no_forbidden_tokens(&output.header_token_ids, 0, "header_token_ids")?;
        check_no_forbidden_tokens(&output.payload_token_ids, 0, "payload_token_ids")?;
        check_no_forbidden_tokens(&output.close_token_ids, 0, "close_token_ids")?;

        match &spec.thinking_phase {
            None => {
                if !output.thinking_token_ids.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "worker returned thinking_token_ids when thinking_phase was None"
                            .to_string(),
                    ));
                }
            }
            Some(tp) => {
                if tp.max_tokens > 0 && output.thinking_token_ids.len() > tp.max_tokens {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "thinking_token_ids length {} exceeds ThinkingSpanSpec max_tokens {}",
                        output.thinking_token_ids.len(),
                        tp.max_tokens
                    )));
                }
                if !tp.strip_completed_thinking_from_kv
                    && !output.thinking_token_ids.is_empty()
                    && output.thinking_stripped_from_kv
                {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "worker stripped thinking from KV despite strip_completed_thinking_from_kv == false"
                            .to_string(),
                    ));
                }
            }
        }

        if output.thinking_stripped_from_kv
            && output.spans.iter().any(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill
                )
            })
        {
            return Err(span_violation(
                0,
                "thinking_stripped_from_kv == true but spans still contain ThinkingBody/PostThinkingPrefill",
            ));
        }

        let payload_plain_len = match output.payload_token_ids.last().copied() {
            Some(TOK_END_MESSAGE) => output.payload_token_ids.len() - 1,
            _ => output.payload_token_ids.len(),
        };
        check_all_plain_tokens(
            &output.payload_token_ids[..payload_plain_len],
            0,
            "payload_token_ids",
        )?;
        if branch.max_payload_tokens > 0 && payload_plain_len > branch.max_payload_tokens {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "payload_token_ids length {payload_plain_len} exceeds max_payload_tokens {}",
                branch.max_payload_tokens
            )));
        }

        for &tok in &output.close_token_ids {
            if !matches!(tok, TOK_END_MESSAGE | TOK_MODEL_END_SAMPLING) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "invalid close_token_id {tok} (expected 200010 or 200006)"
                )));
            }
        }

        // Verify the raw span schedule (including any ThinkingBody / PostThinkingPrefill spans)
        // BEFORE stripping completed thinking spans so malformed thinking spans cannot escape verification.
        Self::verify_pen_schedule(&output.spans)?;
        if let Some(tp) = &spec.thinking_phase {
            for (idx, span) in output.spans.iter().enumerate() {
                if span.phase == RelayPhase::ThinkingBody
                    && !bank_matches_resolution(span.consumer_bank, tp.bank, bank_resolution)
                {
                    return Err(span_violation(
                        idx,
                        format!(
                            "ThinkingBody bank {:?} incompatible with requested {:?}",
                            span.consumer_bank, tp.bank
                        ),
                    ));
                }
            }
            if tp.strip_completed_thinking_from_kv && !output.thinking_truncated {
                let resolved_orient = bank_resolution.resolve(spec.orient_bank);
                output.spans =
                    Self::strip_completed_thinking_spans(&output.spans, resolved_orient);
                output.thinking_stripped_from_kv = true;
                Self::verify_pen_schedule(&output.spans)?;
            }
        }

        // Cross-check ModeLabel route token and resolved banks against `spec` and `branch`.
        let mut mode_label_tokens = Vec::new();
        for (idx, span) in output.spans.iter().enumerate() {
            match span.phase {
                RelayPhase::ThinkingBody => {
                    if let Some(tp) = &spec.thinking_phase {
                        if !bank_matches_resolution(span.consumer_bank, tp.bank, bank_resolution) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "ThinkingBody bank {:?} incompatible with requested {:?}",
                                    span.consumer_bank, tp.bank
                                ),
                            ));
                        }
                    }
                }
                RelayPhase::ModeLabel => {
                    if !bank_matches_resolution(
                        span.consumer_bank,
                        spec.orient_bank,
                        bank_resolution,
                    ) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "ModeLabel bank {:?} incompatible with requested {:?}",
                                span.consumer_bank, spec.orient_bank
                            ),
                        ));
                    }
                    mode_label_tokens.extend_from_slice(&span.token_ids);
                }
                RelayPhase::PayloadBody => {
                    if let Some(prod) = span.producer_bank {
                        if !bank_matches_resolution(prod, branch.payload_bank, bank_resolution) {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "PayloadBody producer_bank {:?} incompatible with branch {:?}",
                                    prod, branch.payload_bank
                                ),
                            ));
                        }
                    }
                }
                RelayPhase::TurnOpenPrefill
                | RelayPhase::PostThinkingPrefill
                | RelayPhase::TurnComplete
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostPlanPrefill => {}
            }
        }

        let Some(route_pos) = mode_label_tokens
            .iter()
            .position(|&t| is_route_open_token(t).is_some())
        else {
            return Err(span_violation(0, "ModeLabel missing route opener token"));
        };
        if mode_label_tokens[route_pos] != branch.route.open_token_id() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ModeLabel route token {} does not match selected branch route {:?}",
                mode_label_tokens[route_pos], branch.route
            )));
        }
        let header_after_route = &mode_label_tokens[route_pos + 1..];
        if !branch.header_token_ids.is_empty() && header_after_route != branch.header_token_ids {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ModeLabel header_token_ids {:?} do not match selected branch header_token_ids {:?}",
                header_after_route, branch.header_token_ids
            )));
        }
        if !output.header_token_ids.is_empty()
            && output.header_token_ids != mode_label_tokens
            && output.header_token_ids != branch.header_token_ids
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "output.header_token_ids {:?} inconsistent with ModeLabel tokens {:?}",
                output.header_token_ids, mode_label_tokens
            )));
        }

        let combined_payload = if branch.header_prefix_text.is_empty()
            || output.payload_text.starts_with(&branch.header_prefix_text)
        {
            output.payload_text.clone()
        } else {
            format!("{}{}", branch.header_prefix_text, output.payload_text)
        };

        let expected_channel = resolve_branch_channel(branch);
        let (mode, action) = match branch.route {
            TmlRouteTag::InvokeToolJson => {
                let call = TmlToolCallWire::parse_strict(&combined_payload)?;
                let channel = ExoChannel::parse_flexible(&call.name).ok_or_else(|| {
                    CoreProtocolError::InvalidModeLabel(call.name.clone())
                })?;
                if let Some(exp) = expected_channel {
                    if channel != exp {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "parsed tool call name {:?} ({channel:?}) does not match routed branch channel {exp:?}",
                            call.name
                        )));
                    }
                }
                (channel, InklingTurnAction::ToolJson { channel, call })
            }
            TmlRouteTag::InvokeToolText => {
                if combined_payload.trim().is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "empty InvokeToolText payload".to_string(),
                    ));
                }
                let channel = expected_channel.ok_or_else(|| {
                    CoreProtocolError::InvalidModeLabel(branch.branch_id.clone())
                })?;
                (
                    channel,
                    InklingTurnAction::ToolText {
                        channel,
                        source: combined_payload.clone(),
                    },
                )
            }
            TmlRouteTag::ContentText => {
                if combined_payload.trim().is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "empty ContentText assistant payload".to_string(),
                    ));
                }
                let channel = expected_channel.unwrap_or(ExoChannel::Respond);
                (
                    channel,
                    InklingTurnAction::AssistantText {
                        text: combined_payload.clone(),
                    },
                )
            }
        };

        let full_wire_text: String = output.spans.iter().map(|s| s.text.as_str()).collect();
        Ok(CompletedRelayTurn {
            mode,
            route: branch.route,
            plan: output.thinking_text,
            payload: combined_payload,
            action,
            full_wire_text,
            spans: output.spans,
        })
    }
}

impl WireProtocol for InklingTmlV0Protocol {
    type ModeId = ExoChannel;
    type Route = TmlRouteTag;
    type Action = InklingTurnAction;
    type TurnSpec = InklingTurnSpec;
    type State = InklingRelayState;

    const DISPATCH_STYLE: RelayDispatchStyle = RelayDispatchStyle::SpanRpcRelay;

    fn initial_state(bank_resolution: BankResolutionPolicy) -> Self::State {
        InklingRelayState {
            bank_resolution,
            spec: None,
            spans: Vec::new(),
        }
    }

    fn begin_turn_coalgebra(
        bank_resolution: BankResolutionPolicy,
        spec: &Self::TurnSpec,
    ) -> TurnCoalgebraStep<Self> {
        let orient_bank = bank_resolution.resolve(spec.orient_bank);
        let thinking_phase = spec.thinking_phase.as_ref().map(|tp| ThinkingSpanSpec {
            bank: bank_resolution.resolve(tp.bank),
            ..tp.clone()
        });
        let routed_branches = spec
            .routed_branches
            .iter()
            .map(|b| RoutedSpanBranch {
                payload_bank: bank_resolution.resolve(b.payload_bank),
                ..b.clone()
            })
            .collect();
        let req = GenerateSpanDemand {
            orient_bank,
            thinking_phase,
            routed_branches,
            temperature: spec.temperature,
            seed: spec.seed,
            save_pre_turn_snapshot: spec.save_pre_turn_snapshot.clone(),
            save_post_turn_snapshot: spec.save_post_turn_snapshot.clone(),
            capture_sites: spec.capture_sites.clone(),
            capture_residual: spec.capture_residual,
        };
        let state = InklingRelayState {
            bank_resolution,
            spec: Some(spec.clone()),
            spans: Vec::new(),
        };
        TurnCoalgebraStep::GenerateSpan {
            req,
            cont: TurnSpanCont {
                state,
                spec: spec.clone(),
            },
        }
    }

    fn verify_pen_schedule(spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError> {
        if spans.is_empty() {
            return Err(span_violation(0, "empty Inkling span schedule"));
        }

        let mut prev_phase: Option<RelayPhase> = None;
        let mut opened_thinking = false;
        let mut closed_thinking = false;
        let mut thinking_bank_locked: Option<CartridgeBank> = None;
        let mut orient_bank_locked: Option<CartridgeBank> = None;
        let mut payload_producer_locked: Option<CartridgeBank> = None;
        let mut payload_detached_to_base = false;
        let mut mode_label_tokens: Vec<u32> = Vec::new();
        let mut all_tokens: Vec<u32> = Vec::new();

        for (idx, span) in spans.iter().enumerate() {
            if span.step_index != idx {
                return Err(span_violation(
                    idx,
                    format!("non-contiguous step_index {} at step {idx}", span.step_index),
                ));
            }
            check_no_forbidden_tokens(&span.token_ids, idx, "span.token_ids")?;

            let legal_transition = matches!(
                (prev_phase, span.phase),
                (None, RelayPhase::TurnOpenPrefill)
                    | (
                        Some(RelayPhase::TurnOpenPrefill),
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostThinkingPrefill
                            | RelayPhase::ModeLabel
                    )
                    | (
                        Some(RelayPhase::ThinkingBody),
                        RelayPhase::ThinkingBody | RelayPhase::PostThinkingPrefill
                    )
                    | (Some(RelayPhase::PostThinkingPrefill), RelayPhase::ModeLabel)
                    | (
                        Some(RelayPhase::ModeLabel),
                        RelayPhase::ModeLabel | RelayPhase::PayloadBody
                    )
                    | (
                        Some(RelayPhase::PayloadBody),
                        RelayPhase::PayloadBody | RelayPhase::TurnComplete
                    )
            );
            if !legal_transition {
                return Err(span_violation(
                    idx,
                    format!(
                        "illegal Inkling phase transition {:?} -> {:?} at step {idx}",
                        prev_phase, span.phase
                    ),
                ));
            }

            match span.phase {
                RelayPhase::TurnOpenPrefill => {
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.text.contains("<|unused_")
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid TurnOpenPrefill span: {span:?}"),
                        ));
                    }
                    match span.token_ids.as_slice() {
                        [TOK_MESSAGE_MODEL] => {
                            if !matches!(
                                span.consumer_bank,
                                CartridgeBank::OrientTrunk | CartridgeBank::Base
                            ) {
                                return Err(span_violation(
                                    idx,
                                    format!(
                                        "invalid TurnOpenPrefill consumer_bank {:?} for non-thinking open",
                                        span.consumer_bank
                                    ),
                                ));
                            }
                            opened_thinking = false;
                        }
                        [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, rest @ ..] => {
                            check_all_plain_tokens(rest, idx, "TurnOpenPrefill")?;
                            if !matches!(
                                span.consumer_bank,
                                CartridgeBank::RoleStance(_)
                                    | CartridgeBank::ExoPlan(_)
                                    | CartridgeBank::ModePlan(_)
                                    | CartridgeBank::OrientTrunk
                                    | CartridgeBank::Base
                            ) {
                                return Err(span_violation(
                                    idx,
                                    format!(
                                        "invalid TurnOpenPrefill consumer_bank {:?} for thinking open",
                                        span.consumer_bank
                                    ),
                                ));
                            }
                            if matches!(
                                span.consumer_bank,
                                CartridgeBank::RoleStance(_)
                                    | CartridgeBank::ExoPlan(_)
                                    | CartridgeBank::ModePlan(_)
                            ) {
                                thinking_bank_locked = Some(span.consumer_bank);
                            }
                            opened_thinking = true;
                        }
                        other => {
                            return Err(span_violation(
                                idx,
                                format!("invalid TurnOpenPrefill token_ids {other:?}"),
                            ));
                        }
                    }
                }
                RelayPhase::ThinkingBody => {
                    if !opened_thinking {
                        return Err(span_violation(
                            idx,
                            "ThinkingBody emitted when TurnOpenPrefill did not open <|content_thinking|>",
                        ));
                    }
                    if span.pen != PenOwner::PayloadPen
                        || span.producer_bank != Some(span.consumer_bank)
                        || span.token_ids.is_empty()
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid ThinkingBody span: {span:?}"),
                        ));
                    }
                    if !matches!(
                        span.consumer_bank,
                        CartridgeBank::RoleStance(_)
                            | CartridgeBank::ExoPlan(_)
                            | CartridgeBank::ModePlan(_)
                            | CartridgeBank::Base
                    ) {
                        return Err(span_violation(
                            idx,
                            format!("invalid ThinkingBody bank {:?}", span.consumer_bank),
                        ));
                    }
                    if let Some(prev_tb) = thinking_bank_locked {
                        if span.consumer_bank != prev_tb {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent ThinkingBody bank: expected {prev_tb:?}, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                    } else {
                        thinking_bank_locked = Some(span.consumer_bank);
                    }
                    check_all_plain_tokens(&span.token_ids, idx, "ThinkingBody")?;
                }
                RelayPhase::PostThinkingPrefill => {
                    if !opened_thinking {
                        return Err(span_violation(
                            idx,
                            "PostThinkingPrefill emitted without retained thinking open",
                        ));
                    }
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        )
                        || span.text.contains("<|unused_")
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid PostThinkingPrefill span: {span:?}"),
                        ));
                    }
                    if !matches!(
                        span.token_ids.as_slice(),
                        [TOK_END_MESSAGE, TOK_MESSAGE_MODEL] | [TOK_END_MESSAGE]
                    ) {
                        return Err(span_violation(
                            idx,
                            format!(
                                "invalid PostThinkingPrefill token_ids {:?} (expected [200010, 200001] or [200010])",
                                span.token_ids
                            ),
                        ));
                    }
                    closed_thinking = true;
                }
                RelayPhase::ModeLabel => {
                    if opened_thinking && !closed_thinking {
                        return Err(span_violation(
                            idx,
                            "ModeLabel reached before PostThinkingPrefill closed <|content_thinking|>",
                        ));
                    }
                    if span.pen != PenOwner::RouterPen
                        || span.producer_bank != Some(span.consumer_bank)
                        || !matches!(
                            span.consumer_bank,
                            CartridgeBank::OrientTrunk | CartridgeBank::Base
                        )
                        || span.token_ids.is_empty()
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid ModeLabel span: {span:?}"),
                        ));
                    }
                    if let Some(prev_ob) = orient_bank_locked {
                        if span.consumer_bank != prev_ob {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent ModeLabel bank: expected {prev_ob:?}, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                    } else {
                        orient_bank_locked = Some(span.consumer_bank);
                    }
                    mode_label_tokens.extend_from_slice(&span.token_ids);
                }
                RelayPhase::PayloadBody => {
                    if payload_detached_to_base {
                        return Err(span_violation(
                            idx,
                            "PayloadBody span emitted after consumer_bank already detached to Base on TOK_END_MESSAGE",
                        ));
                    }
                    if span.pen != PenOwner::PayloadPen || span.token_ids.is_empty() {
                        return Err(span_violation(
                            idx,
                            format!("invalid PayloadBody span: {span:?}"),
                        ));
                    }
                    let Some(prod) = span.producer_bank else {
                        return Err(span_violation(
                            idx,
                            "PayloadBody span missing producer_bank",
                        ));
                    };
                    if !matches!(
                        prod,
                        CartridgeBank::ExoPayload(_)
                            | CartridgeBank::ModePayload(_)
                            | CartridgeBank::Base
                    ) {
                        return Err(span_violation(
                            idx,
                            format!("invalid PayloadBody producer_bank {prod:?}"),
                        ));
                    }
                    if let Some(prev_prod) = payload_producer_locked {
                        if prod != prev_prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "inconsistent PayloadBody producer_bank: expected {prev_prod:?}, got {prod:?}"
                                ),
                            ));
                        }
                    } else {
                        payload_producer_locked = Some(prod);
                    }

                    let last_tok = *span
                        .token_ids
                        .last()
                        .expect("checked non-empty above");
                    let body_prefix = &span.token_ids[..span.token_ids.len() - 1];
                    check_all_plain_tokens(body_prefix, idx, "PayloadBody")?;

                    if last_tok == TOK_END_MESSAGE {
                        if span.consumer_bank != CartridgeBank::Base {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "PayloadBody closing TOK_END_MESSAGE (200010) must detach consumer_bank to Base, got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                        payload_detached_to_base = true;
                    } else {
                        if last_tok >= INKLING_NATURAL_VOCAB_LIMIT {
                            return Err(span_violation(
                                idx,
                                format!("unexpected control token {last_tok} inside PayloadBody"),
                            ));
                        }
                        if span.consumer_bank != prod {
                            return Err(span_violation(
                                idx,
                                format!(
                                    "non-closing PayloadBody span must keep consumer_bank == producer_bank ({prod:?}), got {:?}",
                                    span.consumer_bank
                                ),
                            ));
                        }
                    }
                }
                RelayPhase::TurnComplete => {
                    if !payload_detached_to_base {
                        return Err(span_violation(
                            idx,
                            "TurnComplete reached before PayloadBody closed with TOK_END_MESSAGE (200010) -> Base",
                        ));
                    }
                    if span.pen != PenOwner::HarnessPen
                        || span.producer_bank.is_some()
                        || span.consumer_bank != CartridgeBank::Base
                        || span.token_ids.as_slice() != [TOK_MODEL_END_SAMPLING]
                        || span.text.contains("<|unused_")
                    {
                        return Err(span_violation(
                            idx,
                            format!("invalid TurnComplete span (expected [200006] under Base): {span:?}"),
                        ));
                    }
                }
                RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostPlanPrefill => {
                    return Err(span_violation(
                        idx,
                        format!("{:?} is valid only on QwenChatMlProtocol", span.phase),
                    ));
                }
            }

            all_tokens.extend_from_slice(&span.token_ids);
            prev_phase = Some(span.phase);
        }

        if prev_phase != Some(RelayPhase::TurnComplete) {
            return Err(span_violation(
                spans.len() - 1,
                format!("Inkling span schedule must terminate in TurnComplete, ended in {prev_phase:?}"),
            ));
        }

        // Verify ModeLabel contains exactly one valid route opener token surrounded by plain BPE tokens.
        let route_positions: Vec<usize> = mode_label_tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| is_route_open_token(t).map(|_| i))
            .collect();
        let [route_pos] = route_positions.as_slice() else {
            return Err(span_violation(
                0,
                format!(
                    "ModeLabel must contain exactly one tml_v0 route opener token, got positions {route_positions:?}"
                ),
            ));
        };
        let route_tok = mode_label_tokens[*route_pos];
        if route_tok == TOK_CONTENT_TEXT && *route_pos != 0 {
            return Err(span_violation(
                0,
                "ContentText ModeLabel must not carry leading tool-name tokens before 200004",
            ));
        }
        check_all_plain_tokens(&mode_label_tokens[..*route_pos], 0, "ModeLabel.tool_name")?;
        check_all_plain_tokens(&mode_label_tokens[*route_pos + 1..], 0, "ModeLabel.header")?;

        validate_framed_wire(&all_tokens)
            .map_err(|err| span_violation(spans.len() - 1, err.to_string()))?;

        Ok(())
    }

    fn resume_span_coalgebra(
        state: Self::State,
        spec: Self::TurnSpec,
        reply: GenerateSpanReply,
    ) -> Result<TurnCoalgebraStep<Self>, CoreProtocolError> {
        let completed = Self::finalize_span_output(&state.bank_resolution, &spec, reply)?;
        Ok(TurnCoalgebraStep::Complete(completed))
    }

    fn current_span_count(state: &Self::State) -> usize {
        state.spans.len()
    }

    fn route_as_span_route(route: Self::Route) -> RouteTag {
        match route {
            TmlRouteTag::ContentText => RouteTag::ToInquirer,
            TmlRouteTag::InvokeToolJson | TmlRouteTag::InvokeToolText => RouteTag::ToDatabase,
        }
    }
}
