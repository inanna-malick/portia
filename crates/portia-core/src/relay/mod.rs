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
pub const POST_MODE_FRAMING: &str = "\nPlan:";
pub const TURN_CLOSE_SUFFIX: &str = "<|im_end|>\n";
pub const PLAN_BODY_SINGLE_LINE_LARK: &str = "start: / [^\\r\\n]*[^ \\t\\r\\n][^\\r\\n]{2,}\\n/";

/// Format the canonical assistant turn prefix up to the payload body (`<{sql|to_user|result}>\n`) and
/// the canonical closing tag (`\n</{sql|to_user|result}>` or `</{sql|to_user|result}>`) using the exact same
/// `TURN_OPEN_PREFILL`, `POST_MODE_FRAMING`, and `RouteTag` delimiters as [`RelayMachine`].
#[must_use]
pub fn format_assistant_turn_payload_framing(
    prefix_wire: &str,
    mode: crate::Mode,
    plan_line: &str,
) -> (String, String) {
    let clean_plan = plan_line.trim_end_matches(['\r', '\n']);
    let plan_with_leading_space = if clean_plan.starts_with(' ') {
        clean_plan.to_string()
    } else {
        format!(" {clean_plan}")
    };
    let route = mode.route_tag();
    let payload_prefix = format!(
        "{prefix_wire}{TURN_OPEN_PREFILL} {}]{POST_MODE_FRAMING}{plan_with_leading_space}\n</think>\n{}\n",
        mode.as_str(),
        route.open_tag(),
    );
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
    QwenStopReason, RelayDispatchStyle, SiblingDivergenceVerdict, SiblingPairVerdictKind,
    TopTokenLogit, WhitenerArtifactRef, WireProtocol, MAX_QWEN_DEFLATION_STEM_SPAN,
};
pub use scanners::{
    has_completed_close_tag_outside_literals, json_has_unclosed_string, normalize_lotl_wire_chunk,
    sql_has_unclosed_quote, validate_terminal_prose_wire_safety,
};
pub use types::{
    BankMount, BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, PlannedTrunkStep,
    RelayPhase, RelayStreamEvent, TypedTurnAction,
};
pub use typestate::verify_single_pen_schedule;
pub use wire_spec::{
    EmptyLiteralSet, GrammarCartridgeSpec, KvPrefillDisposition, LegalModeSet,
    LotlNormalizedWireChunk, NonEmptyLiterals, PayloadGrammarAutomaton, SpanCartridge,
    SpanGrammarSource, UnconstrainedGrammarCartridge, WireModeLabel,
};
