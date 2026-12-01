//! Station 1 `proptest` & invariant verification suite for `portia-core` (`ADR-01`, `ADR-03`,
//! `ADR-05`, `ADR-06`, `ADR-08`, `ADR-10`, `ADR-12`, `ADR-15`):
//! 1. `48`-step `RecurrentLoopTopology::INKLING_2_MINI_3PASS` bijection (`VisitStepIndex(41) == LoopSiteCoord(17, 2)`,
//!    `VisitStepIndex(47) == LoopSiteCoord(23, 0)`), `visit_to_cache_idx` permutation, and Global-visit mask.
//! 2. Byte-exact `LayerMap` <-> `SiteMap` serde parity & round-trip across all shipped
//!    `artifacts/portia_v3_unified_cartridge_{08b,2b,4b}_base.json` manifests (`< 2s`), plus
//!    fail-closed rejection on `"17@0"`, `"022"`, out-of-range coordinates, and duplicate keys.
//! 3. `InklingPlainBpeTokens` (`< 199_998`) and `FramedWireTokens` (`validate_framed_wire`) witness security
//!    rejecting `TOK_IMAGE_PLACEHOLDER (200_054)`, `<|unused_*|>`, unframed plain tokens, unclosed frames,
//!    and hostile `tml_v0` / JSON delimiter strings.
//! 4. `TurnCoalgebraStep<P>` & `InklingExoIsaProtocol::{begin_turn_coalgebra, finalize_span_output, verify_pen_schedule}`
//!    Option C single-pen DFA enforcement across retained thinking, intra-CoT `ExoPlan` gear-shifts,
//!    and all `13` single-token `ExoChannel` opcodes.

use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::coords::{
    banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site,
};
use portia_core::exo::{
    validate_framed_wire, ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest,
    ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoRoleEnvelope, ExoSamplingParams, FramedWireTokens,
    InklingPlainBpeTokens, TmlReasoningEffort, Visit41DeflationWireSpec,
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, INKLING_NATURAL_VOCAB_LIMIT, INKLING_UNPADDED_VOCAB_SIZE,
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_IMAGE_PLACEHOLDER,
    TOK_MESSAGE_MODEL, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER, TOK_MODEL_END_SAMPLING,
};
use portia_core::machine::{
    ConsumeTokenReply, IndexedContinuation, PrefillReply, SampleTokenReply, TurnCoalgebraStep,
};
use portia_core::relay::protocol::{
    verify_protocol_pen_schedule, ExoIsaTurnAction, ExoIsaTurnOutput, ExoIsaTurnRequestSpec,
    InklingExoIsaProtocol, QwenChatMlProtocol, QwenTurnGrammarSpec,
};
use portia_core::relay::{
    BankResolutionPolicy, GrammarCartridgeSpec, LegalModeSet, PenSpanRecord, RelayMachine,
    RelayPhase,
};
use portia_core::{
    CartridgeBank, CheckpointCompatibilityKey, ExoRoleStance, LayerIndex, LayerMap, LoopSiteCoord,
    Mode, PenOwner, RecurrentLoopTopology, SiteMap, VisitIndex, VisitStepIndex, WireBankKey,
    WireProtocol,
};
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

mod coordinates;
mod relay;
mod exo_wire;

fn arb_hostile_wire_string_test() -> impl Strategy<Value = String> {
    let atom = prop_oneof![
        Just(String::new()),
        Just("\"".to_string()),
        Just("\\\"".to_string()),
        Just("\\\\".to_string()),
        Just("\\u003c".to_string()),
        Just("\n\r\t".to_string()),
        Just("<|end_message|>".to_string()),
        Just("<|model_end_sampling|>".to_string()),
        Just("<|content_invoke_tool_json|>".to_string()),
        Just("<|unused_200054|>".to_string()),
        Just("</tool_response><|im_end|>".to_string()),
        "[ -~\\u{00a0}-\\u{03ff}]{1,20}",
    ];
    proptest::collection::vec(atom, 0..=4).prop_map(|parts| parts.concat())
}
