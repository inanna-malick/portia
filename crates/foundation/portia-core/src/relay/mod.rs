//! Unified Qwen ChatML relay with a single pen across nine phases.
//!
//! Orient opens the turn and samples thinking under ThinkingStance, then prefills
//! the mode frame under OrientTrunk. Decide samples the mode label and the selected
//! ModePlan bank owns the plan frame and its single-line body. Act prefills the
//! route opener and samples the payload under ModePayload. The closing payload
//! token returns consumption to Base, and the harness seals the message.

mod machine;
mod machine_steps;
pub mod protocol;
mod scanners;
mod types;
mod typestate;
mod wire_spec;

#[cfg(test)]
mod tests;

pub const SETTLED_TURN_OPEN_MODE_FRAMING: &str = "<|im_start|>assistant\n[MODE:";
pub const POST_THINK_TURN_OPEN_PREFILL: &str = "<|im_start|>assistant\n<think>\n";
pub const POST_THINK_MODE_OPEN_FRAMING: &str = "\n\n[MODE:";
pub const POST_MODE_FRAMING: &str = "\nPlan:";
pub const TURN_CLOSE_SUFFIX: &str = "<|im_end|>\n";
pub const PLAN_BODY_SINGLE_LINE_LARK: &str = concat!(
    "start: PLAN_LINE\n",
    "PLAN_LINE: / [^\\r\\n`]*[^ \\t\\r\\n`][^\\r\\n`]{2,}\\n/",
    " & ~/[ \\t]*(?:SELECT|SHOW|DESCRIBE|INSERT|UPDATE|DELETE|WITH|RETURN)[ \\t][^\\r\\n]*\\n/",
);

/// Canonical assistant-turn wire framing for `Qwen3` / `Qwen3.5` ChatML checkpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenTurnWireStyle {
    #[default]
    PostThinkDirect,
}

impl QwenTurnWireStyle {
    #[inline]
    #[must_use]
    pub const fn is_post_think(self) -> bool {
        true
    }

    #[must_use]
    pub fn mode_label_consumer(self, mode: crate::Mode, piece: &str) -> crate::CartridgeBank {
        if piece.split_once(']').is_some_and(|(_, tail)| !tail.is_empty()) {
            crate::CartridgeBank::ModePlan(mode)
        } else {
            crate::CartridgeBank::OrientTrunk
        }
    }

    #[inline]
    #[must_use]
    pub const fn turn_open_prefill(self) -> &'static str {
        POST_THINK_TURN_OPEN_PREFILL
    }

    pub fn from_turn_open_prefill(text: &str) -> Option<Self> {
        (text == POST_THINK_TURN_OPEN_PREFILL).then_some(Self::PostThinkDirect)
    }
}

fn format_plan_span(plan_line: &str) -> String {
    let plan = plan_line.trim_end_matches(['\r', '\n']);
    let clean_plan = plan.strip_prefix(' ').unwrap_or(plan);
    let sep = if clean_plan.is_empty() { "" } else { " " };
    format!("{POST_MODE_FRAMING}{sep}{clean_plan}\n")
}

/// Format the active assistant turn up to the payload body, plus its closing route tag.
#[must_use]
pub fn format_assistant_turn_payload_framing(
    prefix_wire: &str,
    mode: crate::Mode,
    thinking: &str,
    plan_line: &str,
) -> (String, String) {
    let route = mode.route_tag();
    let plan_span = format_plan_span(plan_line);
    let payload_prefix = format!(
        "{prefix_wire}{POST_THINK_TURN_OPEN_PREFILL}{thinking}</think>{POST_THINK_MODE_OPEN_FRAMING} {}]{plan_span}{}\n",
        mode.as_str(),
        route.open_tag(),
    );
    let closing_tag = format!("\n{}", route.close_tag());
    (payload_prefix, closing_tag)
}

/// The settled wire replaces the active thinking opener and body with a mode opener.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettledAssistantTurnSpec {
    pub settled_open: String,
    pub mode_label: String,
    pub plan_span: String,
    pub payload_span: String,
    pub close_span: String,
}

/// Format the settled turn for reference capture. Live replay keeps recorded tail tokens.
#[must_use]
pub fn format_settled_assistant_turn_spec(
    mode: crate::Mode,
    plan_line: &str,
    payload: &str,
) -> SettledAssistantTurnSpec {
    let route = mode.route_tag();
    SettledAssistantTurnSpec {
        settled_open: SETTLED_TURN_OPEN_MODE_FRAMING.to_owned(),
        mode_label: format!(" {}]", mode.as_str()),
        plan_span: format_plan_span(plan_line),
        payload_span: format!("{}\n{payload}\n", route.open_tag()),
        close_span: format!("{}{TURN_CLOSE_SUFFIX}", route.close_tag()),
    }
}

pub use machine::RelayMachine;
pub use protocol::{
    partition_qwen_sibling_tokens, verify_protocol_pen_schedule, Bf16LayerForwardInspection,
    CausalSwapArmWireResult, CompletedQwenRelayTurn, DeflatedSiblingsWireReply,
    DeflatedSiblingsWireRequest, DirectionalDonorSwapWireSummary, ExoIsaTurnAction,
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, GenerateRawTokensBatchReply,
    GenerateRawTokensBatchRequest, GenerateRawTokensReply, GenerateRawTokensRequest,
    GenerationStopReason, InklingExoIsaProtocol, InklingExoRelayState, InspectBf16ForwardReply,
    InspectBf16ForwardRequest, LayerHookPoint, PostDivergenceBranchSpan, PreDivergenceCursor,
    PreDivergenceCursorSource, QwenChatMlProtocol, QwenDeflatedSiblingsReply,
    QwenDeflatedSiblingsRequest, QwenDeflationArm, QwenInterventionSiteSpec,
    QwenPairwiseCursorRecord, QwenPinSubspaceSpec, QwenPrefixSpanSpec, QwenSiblingLaneOutput,
    QwenSiblingTurnSpec, RawKvPersistence, RelayDispatchStyle, SiblingDivergenceVerdict,
    SiblingPairVerdictKind, TopTokenLogit, VerifyCausalForkSwapReply, VerifyCausalForkSwapRequest,
    WhitenerArtifactRef, WireProtocol, MAX_QWEN_DEFLATION_STEM_SPAN,
};
pub use scanners::{
    has_completed_close_tag_outside_literals, json_has_unclosed_string, normalize_wire_chunk,
    validate_terminal_prose_wire_safety,
};
pub use types::{
    ThinkingBudgetPolicy,
    BankMount, BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, PlannedTrunkStep,
    RelayPhase, RelayStreamEvent, TypedTurnAction,
};
pub use typestate::verify_single_pen_schedule;
pub use wire_spec::{
    EmptyLiteralSet, GrammarCartridgeSpec, KvPrefillDisposition, LegalModeSet,
    NormalizedWireChunk, NonEmptyLiterals, PayloadGrammarAutomaton, SpanCartridge,
    SpanGrammarSource, UnconstrainedGrammarCartridge, WireModeLabel,
};
