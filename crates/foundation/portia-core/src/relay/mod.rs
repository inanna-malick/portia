//! `HarnessPen (H=0) -> RouterPen -> PayloadPen` deterministic relay state machine.
//!
//! Enforces Single-Pen handoff invariants across every assistant turn:
//! - `[MODE:` is prefilled by `HarnessPen` (`H = 0`) under `CartridgeBank::OrientTrunk`.
//! - `RouterPen` emits the mode token(s) (`" READ"`, `" PRO" + "BE"`, etc.) and `"]"` (`tid = 60`),
//!   all consumed under `CartridgeBank::OrientTrunk`.
//! - At the newline `"\n"` (`tid = 198`) after `"]"`, `HarnessPen` fast-forwards `"\nPlan:"` under
//!   `CartridgeBank::Base` and `PayloadPen` emits the single-line `Plan:` body up to `"\n"`
//!   (healing merged `"\n\n"` = `271` via [`crate::bpe::heal_delimiter_crossing`]).
//! - `HarnessPen` fast-forwards the selected route opener after `</think>\n` under
//!   `CartridgeBank::ModePayload(selected_mode)`, and `PayloadPen` emits the SQL / question / JSON
//!   body until the closing route tag (`"</sql>"`, `"</to_user>"`, or `"</result>"` outside SQL/JSON literals),
//!   detaching back to `CartridgeBank::Base` before `HarnessPen` seals `<|im_end|>\n`.

mod machine;
mod machine_steps;
pub mod protocol;
mod scanners;
mod types;
mod typestate;
mod wire_spec;

#[cfg(test)]
mod tests;

pub const TURN_OPEN_PREFILL: &str = "<|im_start|>assistant\n<think>\n[MODE:";
pub const POST_THINK_TURN_OPEN_PREFILL: &str = "<|im_start|>assistant\n<think>\n";
pub const POST_THINK_MODE_OPEN_FRAMING: &str = "\n\n[MODE:";
pub const POST_MODE_FRAMING: &str = "\nPlan:";
pub const TURN_CLOSE_SUFFIX: &str = "<|im_end|>\n";
pub const PLAN_BODY_SINGLE_LINE_LARK: &str = "start: / [^\\r\\n]*[^ \\t\\r\\n][^\\r\\n]{2,}\\n/";

/// Canonical assistant-turn wire framing for `Qwen3` / `Qwen3.5` ChatML checkpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenTurnWireStyle {
    /// Base pretrain framing (`Qwen/*-Base`):
    /// `<|im_start|>assistant\n<think>\n[MODE: <M>]\nPlan: <1-line>\n</think>\n<{sql|to_user|result}>\n...`
    #[default]
    PreThinkWithPlan,
    /// Post-trained reasoning framing (`Qwen/Qwen3.5-{0.8B,2B,4B,9B,27B}`, `Qwen/Qwen3-*` Instruct):
    /// `<|im_start|>assistant\n<think>\n<thinking>...</think>\n\n[MODE: <M>]\n<{sql|to_user|result}>\n...`
    PostThinkDirect,
}

impl QwenTurnWireStyle {
    #[inline]
    #[must_use]
    pub const fn is_pre_think(&self) -> bool {
        matches!(self, Self::PreThinkWithPlan)
    }

    #[inline]
    #[must_use]
    pub const fn is_post_think(self) -> bool {
        matches!(self, Self::PostThinkDirect)
    }

    #[must_use]
    pub fn mode_label_consumer(self, mode: crate::Mode, piece: &str) -> crate::CartridgeBank {
        if piece.split_once(']').is_some_and(|(_, tail)| !tail.is_empty()) {
            match self {
                Self::PreThinkWithPlan => crate::CartridgeBank::ModePlan(mode),
                Self::PostThinkDirect => crate::CartridgeBank::ModePayload(mode),
            }
        } else {
            crate::CartridgeBank::OrientTrunk
        }
    }

    #[must_use]
    pub fn synthetic_plan(self, plan: &str) -> std::borrow::Cow<'_, str> {
        match self {
            Self::PostThinkDirect if !plan.is_empty() && !plan.ends_with('\n') => format!("{plan}\n").into(),
            Self::PreThinkWithPlan | Self::PostThinkDirect => plan.into(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn turn_open_prefill(self) -> &'static str {
        match self {
            Self::PreThinkWithPlan => TURN_OPEN_PREFILL,
            Self::PostThinkDirect => POST_THINK_TURN_OPEN_PREFILL,
        }
    }

    pub fn from_turn_open_prefill(text: &str) -> Option<Self> {
        match text {
            POST_THINK_TURN_OPEN_PREFILL => {
                Some(Self::PostThinkDirect)
            }
            TURN_OPEN_PREFILL => Some(Self::PreThinkWithPlan),
            _ => None,
        }
    }
}

/// Format the canonical assistant turn prefix up to the payload body (`<{sql|to_user|result}>\n`) and
/// the canonical closing tag (`\n</{sql|to_user|result}>` or `</{sql|to_user|result}>`) using the exact same
/// `TURN_OPEN_PREFILL`, `POST_MODE_FRAMING`, and `RouteTag` delimiters as [`RelayMachine`].
#[must_use]
pub fn format_assistant_turn_payload_framing(
    prefix_wire: &str,
    mode: crate::Mode,
    plan_line: &str,
) -> (String, String) {
    format_assistant_turn_payload_framing_with_style(
        prefix_wire,
        mode,
        plan_line,
        QwenTurnWireStyle::PreThinkWithPlan,
    )
}

/// Format the canonical assistant turn prefix up to `<{sql|to_user|result}>\n` under `wire_style`.
#[must_use]
pub fn format_assistant_turn_payload_framing_with_style(
    prefix_wire: &str,
    mode: crate::Mode,
    plan_or_thinking: &str,
    wire_style: QwenTurnWireStyle,
) -> (String, String) {
    let route = mode.route_tag();
    let payload_prefix = match wire_style {
        QwenTurnWireStyle::PreThinkWithPlan => {
            let clean_plan = plan_or_thinking.trim_end_matches(['\r', '\n']);
            let plan_with_leading_space = if clean_plan.starts_with(' ') {
                clean_plan.to_string()
            } else {
                format!(" {clean_plan}")
            };
            format!(
                "{prefix_wire}{TURN_OPEN_PREFILL} {}]{POST_MODE_FRAMING}{plan_with_leading_space}\n</think>\n{}\n",
                mode.as_str(),
                route.open_tag(),
            )
        }
        QwenTurnWireStyle::PostThinkDirect => {
            let think_body = wire_style.synthetic_plan(plan_or_thinking);
            format!(
                "{prefix_wire}{POST_THINK_TURN_OPEN_PREFILL}{think_body}</think>{POST_THINK_MODE_OPEN_FRAMING} {}]\n{}\n",
                mode.as_str(),
                route.open_tag(),
            )
        }
    };
    let closing_tag = format!("\n{}", route.close_tag());
    (payload_prefix, closing_tag)
}

pub use machine::RelayMachine;
pub use protocol::{
    partition_qwen_sibling_tokens, verify_protocol_pen_schedule, Bf16LayerForwardInspection,
    CompletedQwenRelayTurn, DeflatedSiblingsWireReply, DeflatedSiblingsWireRequest,
    ExoIsaTurnAction, ExoIsaTurnOutput, ExoIsaTurnRequestSpec, GenerateRawTokensBatchReply,
    GenerateRawTokensBatchRequest, GenerateRawTokensReply, GenerateRawTokensRequest,
    InklingExoIsaProtocol, InklingExoRelayState, InspectBf16ForwardReply, InspectBf16ForwardRequest,
    LayerHookPoint, PostDivergenceBranchSpan, PreDivergenceCursor, PreDivergenceCursorSource,
    QwenChatMlProtocol, QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenPairwiseCursorRecord, QwenSiblingLaneOutput, QwenSiblingTurnSpec,
    GenerationStopReason, RelayDispatchStyle, SiblingDivergenceVerdict, SiblingPairVerdictKind,
    TopTokenLogit, WhitenerArtifactRef, WireProtocol, MAX_QWEN_DEFLATION_STEM_SPAN,
};
pub use scanners::{
    has_completed_close_tag_outside_literals, json_has_unclosed_string, normalize_wire_chunk,
    select_projection_head, sql_has_unclosed_quote, validate_terminal_prose_wire_safety,
    SelectProjectionHead,
};
pub use types::{
    BankMount, BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, PlannedTrunkStep,
    RelayPhase, RelayStreamEvent, TypedTurnAction,
};
pub use typestate::verify_single_pen_schedule;
pub use wire_spec::{
    EmptyLiteralSet, GrammarCartridgeSpec, KvPrefillDisposition, LegalModeSet,
    NormalizedWireChunk, NonEmptyLiterals, PayloadGrammarAutomaton, SpanCartridge,
    SpanGrammarSource, UnconstrainedGrammarCartridge, WireModeLabel,
};
