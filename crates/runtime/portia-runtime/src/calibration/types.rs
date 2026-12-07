//! Calibration capture boundary tags (`CaptureBoundary`), ChatML alternation invariants,
//! canonical `OrientTrunk` mode-header tokens, and structural payload boundary classification.

use crate::error::{CalibrationError, Result};
use crate::stdio_client::CapturedLayerState;
use crate::wire::{emit_settled_replay_spans_for_turn, EpisodeSpanKind, EpisodeWireSpan, ObservationWireChunk};
use portia_core::coords::LayerMap;
use portia_core::{CartridgeBank, Mode};
use portia_core::relay::{BankResolutionPolicy, QwenTurnWireStyle, POST_MODE_FRAMING, SETTLED_TURN_OPEN_MODE_FRAMING, TURN_CLOSE_SUFFIX};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Strongly-typed activation capture boundary tag (`"router_decision"`, `"router_background"`,
/// `"opener"`, `"after_select"`, `"field"`, `"value"`, `"background"`, `"close_0"`, `"close_1"`, ...).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CaptureBoundary {
    RouterDecision,
    RouterBackground,
    Opener,
    AfterSelect,
    Field,
    Value,
    Background,
    CloseTag { subtoken_index: usize },
}

impl CaptureBoundary {
    #[must_use]
    pub fn as_wire_str(&self) -> Cow<'static, str> {
        match self {
            Self::RouterDecision => Cow::Borrowed("router_decision"),
            Self::RouterBackground => Cow::Borrowed("router_background"),
            Self::Opener => Cow::Borrowed("opener"),
            Self::AfterSelect => Cow::Borrowed("after_select"),
            Self::Field => Cow::Borrowed("field"),
            Self::Value => Cow::Borrowed("value"),
            Self::Background => Cow::Borrowed("background"),
            Self::CloseTag { subtoken_index: 0 } => Cow::Borrowed("close_0"),
            Self::CloseTag { subtoken_index } => Cow::Owned(format!("close_{subtoken_index}")),
        }
    }

    #[must_use]
    pub fn from_wire_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "router_decision" => Some(Self::RouterDecision),
            "router_background" => Some(Self::RouterBackground),
            "opener" => Some(Self::Opener),
            "after_select" => Some(Self::AfterSelect),
            "field" => Some(Self::Field),
            "value" => Some(Self::Value),
            "background" => Some(Self::Background),
            other => Some(Self::CloseTag {
                subtoken_index: other.strip_prefix("close_")?.parse::<usize>().ok()?,
            }),
        }
    }
}

impl std::fmt::Display for CaptureBoundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.as_wire_str())
    }
}

impl Serialize for CaptureBoundary {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.as_wire_str())
    }
}

impl<'de> Deserialize<'de> for CaptureBoundary {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Self::from_wire_str(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown CaptureBoundary wire tag {raw:?}"))
        })
    }
}

/// Typed multi-turn calibration history entry replacing flatten-then-rescan ChatML prefix splitting.
mod arc_wire_spans_5 {
    use crate::wire::EpisodeWireSpan;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;

    pub fn serialize<S: Serializer>(
        spans: &Arc<[EpisodeWireSpan; 5]>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        spans.as_ref().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Arc<[EpisodeWireSpan; 5]>, D::Error> {
        <[EpisodeWireSpan; 5]>::deserialize(deserializer).map(Arc::new)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CalibrationHistoryEntry {
    UserPrompt(String),
    SqlUserPrompt {
        prompt: String,
        socket: portia_sql_types::SqlSessionSocket,
    },
    AssistantTurn {
        mode: Mode,
        plan: String,
        payload: String,
    },
    RecordedAssistantTurn {
        #[serde(with = "arc_wire_spans_5")]
        spans: std::sync::Arc<[EpisodeWireSpan; 5]>,
    },
    ToolObs(ObservationWireChunk),
    ToolObsError(ObservationWireChunk),
}

impl CalibrationHistoryEntry {
    /// Construct [`Self::ToolObs`] when `is_ok` is `true` and [`Self::ToolObsError`] when `false`.
    #[inline]
    #[must_use]
    pub const fn tool_observation(chunk: ObservationWireChunk, is_ok: bool) -> Self {
        if is_ok {
            Self::ToolObs(chunk)
        } else {
            Self::ToolObsError(chunk)
        }
    }

    #[must_use]
    pub const fn is_user_role(&self) -> bool {
        matches!(
            self,
            Self::UserPrompt(_)
                | Self::SqlUserPrompt { .. }
                | Self::ToolObs(_)
                | Self::ToolObsError(_)
        )
    }
}

fn validate_recorded_turn(index: usize, spans: &[EpisodeWireSpan; 5]) -> Result<()> {
    let invalid = |detail| CalibrationError::InvalidRecordedTurn { index, detail };
    let CartridgeBank::ModePayload(mode) = spans[3].requested_bank else {
        return Err(invalid("expected ModePayload at span 3").into());
    };
    let template = emit_settled_replay_spans_for_turn(0, mode, "", "", &BankResolutionPolicy::AllRequestedMounted);
    for (position, (span, expected)) in spans.iter().zip(&template).enumerate() {
        if !matches!(span.kind, EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index, .. } if collapsed_index == position)
            || span.requested_bank != expected.requested_bank || span.pen != expected.pen
            || span.inferred_mode != expected.inferred_mode || span.producer_bank != expected.producer_bank.map(|_| span.resolved_bank)
        {
            return Err(invalid("unexpected collapsed span order, bank, mode or pen").into());
        }
        if span.text.is_empty() && position != 1 {
            return Err(invalid("empty recorded span").into());
        }
        if position != 0 && span.token_ids.is_empty() && !(position == 1 && span.text.is_empty()) {
            return Err(CalibrationError::MissingPrefillIds.into());
        }
    }
    // The final router token may include the newline after ']'. Its complete bytes
    // and token ID then belong to the following bank, including the bracket.
    let header_and_plan = format!("{}{}", spans[1].text, spans[2].text);
    let valid_open = spans[0].resolved_bank == CartridgeBank::Base
        && spans[0].text == SETTLED_TURN_OPEN_MODE_FRAMING
        && template[1].text.starts_with(&spans[1].text)
        && header_and_plan.starts_with(&format!("{}{POST_MODE_FRAMING}", template[1].text));
    let wire: String = spans.iter().map(|span| span.text.as_str()).collect();
    let body = wire.strip_prefix("<|im_start|>assistant\n").and_then(|rest| rest.strip_suffix(TURN_CLOSE_SUFFIX));
    if !valid_open || !spans[4].text.ends_with(TURN_CLOSE_SUFFIX) || !body.is_some_and(|body| {
        body.ends_with(mode.route_tag().close_tag()) && !body.contains("<|im_start|>") && !body.contains("<|im_end|>")
    }) {
        return Err(invalid("malformed assistant turn or ChatML boundary").into());
    }
    Ok(())
}

/// Validate that `history` starts with `UserPrompt`, strictly alternates `user <-> assistant` roles,
/// and ends on a `user`-role entry (`UserPrompt` or `ToolObs`) right before the captured assistant turn.
pub fn validate_calibration_history(history: &[CalibrationHistoryEntry]) -> Result<()> {
    validate_calibration_prefix(history, true)
}

pub(super) fn validate_calibration_prefix(
    history: &[CalibrationHistoryEntry],
    require_trailing_user: bool,
) -> Result<()> {
    let Some(first) = history.first() else {
        return Err(CalibrationError::EmptyHistory.into());
    };
    if !matches!(
        first,
        CalibrationHistoryEntry::UserPrompt(_) | CalibrationHistoryEntry::SqlUserPrompt { .. }
    ) {
        return Err(CalibrationError::MustOpenWithUserPrompt.into());
    }
    // A calibration history is one physical KV session.
    let session_socket = match first {
        CalibrationHistoryEntry::SqlUserPrompt { socket, .. } => Some(socket),
        _ => None,
    };
    let mut prev_user = false;
    for (idx, entry) in history.iter().enumerate() {
        match entry {
            CalibrationHistoryEntry::SqlUserPrompt { socket, .. }
                if Some(socket) != session_socket =>
            {
                return Err(CalibrationError::InvalidChatMlPrefix(format!(
                    "SQL session socket differs at history entry {idx}"
                ))
                .into());
            }
            _ => {}
        }
        if let CalibrationHistoryEntry::RecordedAssistantTurn { spans } = entry {
            validate_recorded_turn(idx, spans)?;
        }
        let is_user = entry.is_user_role();
        if idx > 0 && is_user == prev_user {
            let role = if is_user { "user" } else { "assistant" };
            return Err(CalibrationError::ConsecutiveRoleEntries { role, index: idx }.into());
        }
        prev_user = is_user;
    }
    if require_trailing_user && !prev_user {
        return Err(CalibrationError::MustEndOnUserRole.into());
    }
    Ok(())
}

/// Verify that `prefix_wire` consists exclusively of closed `<|im_start|>{user|assistant}\n...<|im_end|>\n`
/// blocks with strict alternating `user -> assistant -> user` roles ending on `user`.
pub fn validate_alternating_chatml_roles(prefix_wire: &str) -> Result<()> {
    const OPEN_TAG: &str = "<|im_start|>";
    const CLOSE_TAG: &str = "<|im_end|>\n";
    if prefix_wire.is_empty() {
        return Err(CalibrationError::InvalidChatMlPrefix(
            "calibration wire prefix must not be empty".to_string(),
        )
        .into());
    }
    let mut rest = portia_sql_types::SqlSessionSocket::strip_system_envelope(prefix_wire)
        .map_or(prefix_wire, |(_, rest)| rest);
    let mut prev_role: Option<&str> = None;
    let mut block_idx = 0usize;
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix(OPEN_TAG) else {
            return Err(CalibrationError::InvalidChatMlPrefix(format!(
                "calibration wire block {block_idx} does not open with {OPEN_TAG:?}"
            ))
            .into());
        };
        let Some((role, after_role)) = after_open.split_once('\n') else {
            return Err(CalibrationError::InvalidChatMlPrefix(format!(
                "calibration wire block {block_idx} missing newline after role header"
            ))
            .into());
        };
        if !matches!(role, "user" | "assistant") {
            return Err(CalibrationError::InvalidChatMlPrefix(format!(
                "calibration wire block {block_idx} has unexpected ChatML role {role:?}"
            ))
            .into());
        }
        if block_idx == 0 && role != "user" {
            return Err(CalibrationError::InvalidChatMlPrefix(format!(
                "calibration wire must open with a `user` block, got {role:?}"
            ))
            .into());
        }
        if prev_role == Some(role) {
            return Err(CalibrationError::InvalidChatMlPrefix(format!(
                "calibration wire has consecutive {role:?} ChatML blocks at block {block_idx}"
            ))
            .into());
        }
        let Some((_, tail)) = after_role.split_once(CLOSE_TAG) else {
            return Err(CalibrationError::InvalidChatMlPrefix(format!(
                "calibration wire block {block_idx} ({role}) missing closing {CLOSE_TAG:?}"
            ))
            .into());
        };
        prev_role = Some(role);
        rest = tail;
        block_idx += 1;
    }
    if prev_role != Some("user") {
        return Err(CalibrationError::InvalidChatMlPrefix(
            "calibration wire prefix before assistant turn must end on a `user` block".to_string(),
        )
        .into());
    }
    Ok(())
}

/// A complete constrained label sampled on a fork of the physical pre-action cursor.
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
pub struct CalibrationModeChoice {
    pub mode: Mode,
    pub legal: portia_core::LegalModeSet,
    pub token_ids: Vec<u32>,
}

/// Checkpoint encoding of the complete router-owned header and forced plan delimiter.
pub struct CalibrationTurnTokens {
    pub(super) mode: Mode,
    pub(super) tokens: Vec<(u32, String)>,
    pub(super) newline_id: u32,
    pub(super) competing_modes: Option<portia_core::LegalModeSet>,
}

impl CalibrationTurnTokens {
    pub fn observe_post_mode(mut self, legal:portia_core::LegalModeSet)->Self {
        self.competing_modes=Some(legal);self
    }

    pub fn new(mode: Mode, tokens: Vec<(u32, String)>, newline_id: u32) -> Result<Self> {
        let wire: String = tokens.iter().map(|(_, s)| s.as_str()).collect();
        if wire.strip_suffix('\n').unwrap_or(&wire) != format!(" {}]", mode.as_str()) || (wire.ends_with('\n') && !tokens.last().is_some_and(|(_, piece)| piece.ends_with("]\n"))) {
            return Err(CalibrationError::ModeHeaderMismatch { mode, wire }.into());
        }
        Ok(Self { mode, tokens, newline_id, competing_modes:None })
    }
}

/// Whether `Plan:` is generated on-policy or teacher-forced during calibration capture (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalibrationPlanMode {
    OnPolicy {
        decode_policy: crate::TurnDecodePolicy,
    },
    TeacherForced {
        thinking: String,
        thinking_tokens: Vec<(u32, String)>,
        plan_line: String,
        plan_tokens: Vec<(u32, String)>,
    },
}

/// Physically distinct checkpoint encodings for payload bytes and the relay-owned close span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForcedPayloadSpec {
    pub body_tokens: Vec<(u32, String)>,
    pub close_tag_tokens: Vec<(u32, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouterBackgroundStep {
    pub token_id: u32,
    pub token_piece: String,
    pub captured_layers: LayerMap<CapturedLayerState>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapturedPlanStepRow {
    pub step_index: usize,
    pub is_close_boundary: bool,
    pub sampled_token_id: u32,
    pub target_token_id: u32,
    pub competitor_token_id: u32,
    pub top_token_ids: Vec<u32>,
    pub token_piece: String,
    pub preceding_layers: LayerMap<CapturedLayerState>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapturedPayloadBoundaryRow {
    /// First unmasked candidate from the preceding checkpoint state.
    pub unmasked_top_token_id: Option<u32>,
    pub boundary: CaptureBoundary,
    pub position: usize,
    pub target_token_id: u32,
    pub competitor_token_id: u32,
    pub captured_layers: LayerMap<CapturedLayerState>,
}

/// Origin of the completed thinking delimiter at the physical pre-router cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CalibrationThinkingClose {
    TeacherForced,
    ModelGenerated,
    HarnessForced {
        max_thinking_tokens: usize,
        /// The checkpoint's native close ID acknowledged under the harness pen.
        token_id: u32,
        /// Zero-based position of that ID in the first collapsed span.
        span_token_index: usize,
    },
}

/// Exact framed thinking span consumed on a post-think worker before the mode decision.
/// The open frame and closing delimiter stay with the body because a BPE token may cross
/// a text boundary. The trace retains the physical thought bytes separately from the plan line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationThinkingTrace {
    /// Older captures lack a physical witness for the origin of the delimiter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub close: Option<CalibrationThinkingClose>,
    /// Exact model emissions, excluding the separate stop-token instruction and any
    /// deterministic framing appended by the harness. Absent on teacher-forced turns.
    pub model_emission: Option<CalibrationThoughtEmission>,
    pub text: String,
    pub token_ids: Vec<u32>,
    pub teacher_forced: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationThoughtEmission {
    /// Worker stop that ended the thought, before any deterministic close.
    /// Older captures without this observation cannot grade a premature or capped exit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<portia_core::relay::GenerationStopReason>,
    /// Half-open positions in the actual first worker span. Archived traces may lack this proof.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_tokens: Option<[usize; 2]>,
    pub text: String,
    pub token_ids: Vec<u32>,
}

/// A physically observed thinking attempt that never reached an accepted mode decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectedThinkingObservation {
    pub turn_index: usize,
    pub history_spans: Vec<EpisodeWireSpan>,
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    /// Framing followed by worker-acknowledged IDs, ending at rejection.
    pub thinking_token_ids: Vec<u32>,
    pub emission: CalibrationThoughtEmission,
    /// A scalar sample rejected before consume_token. It is outside the replay prefix.
    pub unconsumed_sample: Option<(u32, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationTurnCapture {
    pub completed_choice: Option<CalibrationModeChoice>,
    /// Worker-acknowledged history, including cached spans and the last observation.
    pub history_spans: Vec<EpisodeWireSpan>,
    /// Raw model top-k at the mode fork, before forcing any oracle label.
    pub router_top_token_ids: Vec<u32>,
    pub post_think: Option<CalibrationThinkingTrace>,
    /// Actual last state of the Post opening frame, before the first model-owned thought token.
    pub thinking_entry_layers: LayerMap<CapturedLayerState>,
    pub wire_style: QwenTurnWireStyle,
    pub oracle_mode: Mode,
    pub generated_plan_line: String,
    pub router_decision_layers: LayerMap<CapturedLayerState>,
    pub router_background: Vec<RouterBackgroundStep>,
    pub plan_rows: Vec<CapturedPlanStepRow>,
    pub payload_rows: Vec<CapturedPayloadBoundaryRow>,
    /// Worker-consumed body within the fourth collapsed span; excludes both route tags.
    pub payload_tokens: std::ops::Range<usize>,
    /// First generated plan token inside the ModePlan span.
    pub plan_token_start: Option<usize>,
    pub payload_bytes: std::ops::Range<usize>,
    pub full_turn_wire: String,
    pub spans: [EpisodeWireSpan; 5],
    pub settled_tail_spans: [EpisodeWireSpan; 4],
}

impl CalibrationTurnCapture {
    #[must_use]
    pub fn into_history_entry(self) -> CalibrationHistoryEntry {
        let [open, ..] = emit_settled_replay_spans_for_turn(0, self.oracle_mode, "", "", &BankResolutionPolicy::AllRequestedMounted);
        let [label, plan, payload, close] = self.settled_tail_spans;
        let mut spans = [open, label, plan, payload, close];
        for (collapsed_index, span) in spans.iter_mut().enumerate() {
            span.kind = crate::wire::EpisodeSpanKind::AssistantCollapsedSpan { turn_index: 0, collapsed_index };
            span.captured_layers.clear();
            span.captured_sites.clear();
        }
        CalibrationHistoryEntry::RecordedAssistantTurn { spans: spans.into() }
    }
}

/// Classify structural payload boundary positions across `body_tokens ++ close_tag_tokens`
/// matching `capture_payload_activations` (`opener`, `after_select`, `field`, `value`, `background`, `close_0..`).
#[must_use]
pub fn classify_payload_capture_boundaries(
    body_tokens: &[(u32, String)],
    close_tag_tokens: &[(u32, String)],
) -> BTreeMap<usize, CaptureBoundary> {
    let mut positions = BTreeMap::new();
    if body_tokens.is_empty() || close_tag_tokens.is_empty() {
        return positions;
    }
    let full_body: String = body_tokens.iter().map(|(_, p)| p.as_str()).collect();
    let close: String = close_tag_tokens.iter().map(|(_, piece)| piece.as_str()).collect();
    let is_result = portia_core::RouteTag::Result.accepted_close_tags().contains(&close.trim());
    let sql_head = || {
        portia_core::RouteTag::ToDatabase.accepted_close_tags().contains(&close.trim())
            .then(|| portia_sql_types::lexer::select_projection_head(&full_body)).flatten()
    };
    positions.insert(0, CaptureBoundary::Opener);
    positions.insert(
        body_tokens.len(),
        CaptureBoundary::CloseTag { subtoken_index: 0 },
    );
    if full_body.trim_start().starts_with('{') && body_tokens.len() > 1 {
        positions.insert(1, CaptureBoundary::Field);
        let mut prefix = String::new();
        for (index, (_, piece)) in body_tokens.iter().enumerate() {
            if index >= 1 && (prefix.ends_with("\":\"") || prefix.ends_with(": \"")) {
                positions.insert(index, CaptureBoundary::Value);
            }
            prefix.push_str(piece);
        }
        if body_tokens.len() > 3 {
            positions.entry(3).or_insert(CaptureBoundary::Background);
            let interior_len = body_tokens.len() - 2;
            let stride = (interior_len / 8).max(1);
            let mut pos = 2usize;
            while pos < body_tokens.len() {
                positions
                    .entry(pos)
                    .or_insert(CaptureBoundary::Background);
                pos += stride;
            }
            positions
                .entry(body_tokens.len() / 2)
                .or_insert(CaptureBoundary::Background);
        }
    } else if let Some(byte) = portia_core::ResultPayload::selector_byte(&full_body).filter(|_| is_result) {
        let mut end = 0;
        let fork = body_tokens.iter().position(|(_, piece)| {
            end += piece.len();
            byte < end
        }).expect("selector byte belongs to the concatenated token pieces");
        positions.insert(fork, CaptureBoundary::Field);
        if body_tokens.len() > 2 {
            let stride = ((body_tokens.len() - 2) / 8).max(1);
            for index in (1..body_tokens.len()).step_by(stride) {
                positions.entry(index).or_insert(CaptureBoundary::Background);
            }
        }
    } else if let Some(head) = sql_head() {
        let mut byte = 0;
        let mut pending_utf8 = None;
        let mut background_from = body_tokens.len();
        for (index, (_, piece)) in body_tokens.iter().enumerate() {
            let start = byte;
            byte += piece.len();
            // Without a separable decision (e.g. "SELECT co", "untry"), resume
            // ordinary sampling once the whole starter has been consumed.
            if start >= head.starter_bytes.end {
                background_from = index;
                break;
            }
            if piece.is_empty() {
                // The streaming decoder can consume several IDs before it emits a Unicode scalar.
                pending_utf8.get_or_insert(index);
                continue;
            }
            let first_step = pending_utf8.take().unwrap_or(index);
            if start >= head.keyword_end
                && (start..byte).contains(&head.starter_bytes.start)
                && full_body[start..head.starter_bytes.start].trim().is_empty()
            {
                if head.is_direct_column {
                    positions.entry(first_step).or_insert(CaptureBoundary::AfterSelect);
                }
                // The decision occupies one BPE step, including for a split aggregate.
                // Every later step is part of the ordinary SQL body.
                background_from = first_step + 1;
                break;
            }
        }
        for pos in background_from..body_tokens.len() {
            positions.insert(pos, CaptureBoundary::Background);
        }
    } else if body_tokens.len() > 2 {
        let interior_len = body_tokens.len() - 1;
        let stride = (interior_len / 8).max(1);
        let mut pos = 1usize;
        while pos < body_tokens.len() {
            positions
                .entry(pos)
                .or_insert(CaptureBoundary::Background);
            pos += stride;
        }
        positions
            .entry(body_tokens.len() / 2)
            .or_insert(CaptureBoundary::Background);
    }
    for i in 1..close_tag_tokens.len() {
        positions.insert(
            body_tokens.len() + i,
            CaptureBoundary::CloseTag { subtoken_index: i },
        );
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::{classify_payload_capture_boundaries, validate_calibration_history, CalibrationHistoryEntry, CaptureBoundary};
    use portia_core::Mode;

    #[test]
    fn long_json_result_payload_pins_pos_three_even_when_stride_exceeds_one() {
        let mut long_result_tokens = vec![
            (5000, "{\"rows\":".into()),
            (5001, " [".into()),
            (5002, "],\"".into()),
            (27573, "summary\":\"".into()),
            (5004, "Zero".into()),
        ];
        for idx in 5..24 {
            long_result_tokens.push((5000 + idx as u32, format!(" tok{idx}")));
        }
        let close = vec![(198, "\n".to_string()), (1334, "</result>".to_string())];
        let bounds = classify_payload_capture_boundaries(&long_result_tokens, &close);
        assert_eq!(bounds.get(&2), Some(&CaptureBoundary::Background));
        assert_eq!(bounds.get(&3), Some(&CaptureBoundary::Background));
    }

    #[test]
    fn calibration_history_stays_within_one_sql_socket() {
        use portia_sql_types::{InteractionChannel, SessionAccessMode, SqlDialectKind, SqlSessionSocket};

        let socket = SqlSessionSocket::new(
            SqlDialectKind::Sqlite,
            SessionAccessMode::ReadWrite,
            InteractionChannel::HumanColleague,
        );
        let prompt = |socket| CalibrationHistoryEntry::SqlUserPrompt {
            prompt: "Inspect accounts.".into(),
            socket,
        };
        let mut history = [
            prompt(socket),
            CalibrationHistoryEntry::AssistantTurn {
                mode: Mode::Abstain,
                plan: String::new(),
                payload: "No matching account.".into(),
            },
            prompt(socket),
        ];
        assert!(validate_calibration_history(&history).is_ok());
        history[2] = prompt(SqlSessionSocket { access: SessionAccessMode::ReadOnly, ..socket });
        assert!(validate_calibration_history(&history).is_err());
    }
}
