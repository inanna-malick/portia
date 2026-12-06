//! Shared adversarial `proptest` domain & leaf strategies (`ADR-01`, `ADR-03`, `ADR-06`,
//! `ADR-08`, `ADR-12`, `ADR-15`).
//!
//! Exposes boundary-heavy coordinate, hostile `tml_v0` / JSON string, `CartridgeBank`, `15`-token
//! `Exo` ISA, `D1` / `D2` lab-bridge manifest, and Option C turn-spec/output generators so
//! cross-crate and `Rust <-> Python` wire roundtrip suites exercise full domain invariants rather
//! than sanitized `[a-z0-9_]+` toy templates.

#![forbid(unsafe_code)]

mod exo_wire;
mod manifests;
#[cfg(test)]
mod tests;

pub use exo_wire::{
    arb_collar4_splice_wire_spec, arb_exo_deflated_siblings_reply, arb_exo_deflated_siblings_request,
    arb_exo_isa_turn_output, arb_exo_isa_turn_request_spec,
};
pub use manifests::{arb_capture_spec_manifest, arb_patch_eval_spec_manifest};

use super::{
    ExoPatchableTokenId, LayerIndex, LoopSiteCoord, RecurrentLoopTopology, TokenId, VisitIndex,
    VisitStepIndex,
};
use crate::exo::{
    D1AnchorKind, D1ExperimentArm, ExoAnchorKind, ExoChannel, ExoRoleEnvelope, ExoSpliceRegime,
    FramedWireTokens, InklingPlainBpeTokens, RouteScoreDomain, TmlReasoningEffort,
    INKLING_NATURAL_VOCAB_LIMIT, INKLING_UNPADDED_VOCAB_SIZE, TOK_IMAGE_PLACEHOLDER,
};
use crate::{
    CartridgeBank, ExoRoleStance, Mode, NonBaseCartridgeBank, PrefillSegmentKind, WireBankKey,
};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;
use std::path::PathBuf;

/// Adversarial `LoopSiteCoord` strategy mixing critical `Inkling2Loop` boundary sites
/// (`0@0`, `5@0` Global, `6@0..2` loop entry, `17@0..2` Global loop exit, `18@0` coda, `23@0` sink)
/// with uniform `0..48` unrolled `VisitStepIndex` sites (`ADR-03`, `ADR-15`).
pub fn arb_loop_site_coord() -> BoxedStrategy<LoopSiteCoord> {
    let boundary = prop_oneof![
        Just(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(5), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(1))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(2))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(1))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(2))),
        Just(LoopSiteCoord::new(LayerIndex(18), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(23), VisitIndex(0))),
    ];
    let uniform = (0usize..48).prop_map(|step| {
        RecurrentLoopTopology::INKLING_2_MINI_3PASS
            .step_to_site(VisitStepIndex(step))
            .unwrap_or(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0)))
    });
    prop_oneof![3 => boundary, 5 => uniform].boxed()
}

/// Hostile UTF-8 string generator embedding escaped quotes, backslashes, `\u003c`, newlines,
/// unicode, and literal `tml_v0` / ChatML control-token substrings (`<|end_message|>`,
/// `<|content_invoke_tool_json|>`, `<|unused_200054|>`, `</tool_response>`) (`ADR-12`, `ADR-15`).
pub fn arb_hostile_tml_string() -> BoxedStrategy<String> {
    let atom = prop_oneof![
        Just(String::new()),
        Just("\"".to_string()),
        Just("\\\"".to_string()),
        Just("\\\\".to_string()),
        Just("\\\\\"".to_string()),
        Just("\\u003c".to_string()),
        Just("\\u003e".to_string()),
        Just("\\u007b".to_string()),
        Just("\\u0000".to_string()),
        Just("\n\r\t".to_string()),
        Just("\u{00a0}\u{3000}".to_string()),
        Just("<|end_message|>".to_string()),
        Just("<|content_model_end_sampling|>".to_string()),
        Just("<|model_end_sampling|>".to_string()),
        Just("<|message_model|><|content_thinking|>".to_string()),
        Just("<|message_tool|><|content_text|>".to_string()),
        Just("<|content_invoke_tool_json|>".to_string()),
        Just("<|unused_200054|>".to_string()),
        Just("</tool_response><|im_end|>".to_string()),
        Just("<|im_start|>assistant\n".to_string()),
        Just("{\"name\":\"bash\",\"args\":{\"cmd\":\"echo hi\"}}".to_string()),
        "[ -~\\u{00a0}-\\u{03ff}]{1,24}",
    ];
    proptest::collection::vec(atom, 0..=4)
        .prop_map(|parts| parts.concat())
        .boxed()
}

/// Hostile JSON string leaf generator embedding quote/backslash escapes, RFC 8259 Unicode escapes,
/// whitespace, and `tml_v0` / ChatML delimiter literals (`ADR-15`).
pub fn arb_hostile_json_string() -> BoxedStrategy<String> {
    let json_atom = prop_oneof![
        arb_hostile_tml_string(),
        Just("{\"args\":{},\"name\":\"rg\"}".to_string()),
        Just("line1\\nline2\\\"quoted\\\"".to_string()),
        Just("<sql>SELECT 1;</sql>".to_string()),
    ];
    json_atom.boxed()
}

fn arb_mode() -> BoxedStrategy<Mode> {
    prop::sample::select(&Mode::ALL).boxed()
}

fn arb_prefill_segment_kind() -> BoxedStrategy<PrefillSegmentKind> {
    prop_oneof![
        Just(PrefillSegmentKind::Schema),
        Just(PrefillSegmentKind::User),
        Just(PrefillSegmentKind::ToolObs),
    ]
    .boxed()
}

/// Strategy covering all `13` outbound `ExoChannel` opcodes (`200_039..200_057` skipping `200_054`).
pub fn arb_exo_channel() -> BoxedStrategy<ExoChannel> {
    prop::sample::select(&ExoChannel::ALL).boxed()
}

/// Strategy covering all `6` `ExoRoleEnvelope` message roles (`User`, `Model`, `System`, `Tool`,
/// `Child=200_042`, `Parent=200_044`).
pub fn arb_exo_role_envelope() -> BoxedStrategy<ExoRoleEnvelope> {
    prop::sample::select(&ExoRoleEnvelope::ALL).boxed()
}

/// Strategy covering all `4` `ExoRoleStance` cognitive postures (`Coordinator`, `SpecTester`,
/// `Implementer`, `Reviewer`).
pub fn arb_exo_role_stance() -> BoxedStrategy<ExoRoleStance> {
    prop::sample::select(&ExoRoleStance::ALL).boxed()
}

/// Strategy covering all `7` dynamic non-`Base` `CartridgeBank` families (`46` concrete banks).
pub fn arb_non_base_cartridge_bank() -> BoxedStrategy<NonBaseCartridgeBank> {
    prop_oneof![
        2 => Just(NonBaseCartridgeBank::OrientTrunk),
        3 => arb_mode().prop_map(NonBaseCartridgeBank::ModePlan),
        3 => arb_mode().prop_map(NonBaseCartridgeBank::ModePayload),
        3 => arb_exo_role_stance().prop_map(NonBaseCartridgeBank::ExoRole),
        4 => arb_exo_channel().prop_map(NonBaseCartridgeBank::ExoPlan),
        4 => arb_exo_channel().prop_map(NonBaseCartridgeBank::ExoPayload),
        2 => arb_prefill_segment_kind().prop_map(NonBaseCartridgeBank::PrefillSegment),
    ]
    .boxed()
}

/// Strategy covering all `8` `CartridgeBank` families (`Base` + all `46` `NonBaseCartridgeBank`s).
pub fn arb_cartridge_bank() -> BoxedStrategy<CartridgeBank> {
    prop_oneof![
        2 => Just(CartridgeBank::Base),
        19 => arb_non_base_cartridge_bank().prop_map(CartridgeBank::from),
    ]
    .boxed()
}

/// Strategy covering all `47` canonical `WireBankKey` values.
pub fn arb_wire_bank_key() -> BoxedStrategy<WireBankKey> {
    arb_cartridge_bank().prop_map(WireBankKey::from).boxed()
}

/// Strategy mixing canonical `TmlReasoningEffort` presets (`0`, `100`, `200`, `700`, `900`, `990`,
/// `999`) with uniform `MilliScalar` values in `0..1_000`.
pub fn arb_tml_reasoning_effort() -> BoxedStrategy<TmlReasoningEffort> {
    let presets = prop_oneof![
        Just(TmlReasoningEffort::NONE),
        Just(TmlReasoningEffort::MINIMAL),
        Just(TmlReasoningEffort::LOW),
        Just(TmlReasoningEffort::MEDIUM),
        Just(TmlReasoningEffort::HIGH),
        Just(TmlReasoningEffort::XHigh099),
        Just(TmlReasoningEffort::from_milli(1).unwrap_or(TmlReasoningEffort::MINIMAL)),
        Just(TmlReasoningEffort::from_milli(999).unwrap_or(TmlReasoningEffort::XHigh099)),
    ];
    let uniform = (0u16..1_000)
        .prop_map(|m| TmlReasoningEffort::from_milli(m).unwrap_or(TmlReasoningEffort::XHigh099));
    prop_oneof![4 => presets, 4 => uniform].boxed()
}

/// Strategy covering both `ExoSpliceRegime` variants (`TipOfPhaseExact`, `InteriorCollaredSplice`).
pub fn arb_exo_splice_regime() -> BoxedStrategy<ExoSpliceRegime> {
    prop_oneof![
        Just(ExoSpliceRegime::TipOfPhaseExact),
        Just(ExoSpliceRegime::InteriorCollaredSplice),
    ]
    .boxed()
}

/// Strategy covering all `4` `D1ExperimentArm` variants (`Stock`, `Sham`, `Patch`, `ExoMonad`).
pub fn arb_d1_experiment_arm() -> BoxedStrategy<D1ExperimentArm> {
    prop::sample::select(&D1ExperimentArm::ALL).boxed()
}

/// Samples the Exo turn anchors listed in [`ExoAnchorKind::ALL`].
pub fn arb_exo_anchor_kind() -> BoxedStrategy<ExoAnchorKind> {
    prop::sample::select(&ExoAnchorKind::ALL).boxed()
}

/// Samples every anchor in [`D1AnchorKind::ALL`]: the Exo turn anchors,
/// `OpcodeCursor`, `KDivPreCursor`, and `KDiv`.
pub fn arb_d1_anchor_kind() -> BoxedStrategy<D1AnchorKind> {
    prop::sample::select(&D1AnchorKind::ALL).boxed()
}

/// Bijection-backed strategy for `ExoPatchableTokenId` (`< 200_058 && != 200_054`), heavily
/// weighting boundary IDs (`0`, `199_997`, `199_998`, `200_000`, `200_042`, `200_044`, `200_053`,
/// `200_055`, `200_057`) and the `13` `ExoChannel` opcodes with zero `prop_filter` rejections.
pub fn arb_exo_patchable_token_id() -> BoxedStrategy<ExoPatchableTokenId> {
    let max_exclusive = (INKLING_UNPADDED_VOCAB_SIZE as u32) - 1;
    let map_skip_image = move |raw: u32| {
        let id = if raw >= TOK_IMAGE_PLACEHOLDER {
            raw + 1
        } else {
            raw
        };
        ExoPatchableTokenId::try_new(id)
            .unwrap_or_else(|_| ExoPatchableTokenId::from(ExoChannel::Fork))
    };
    let boundary = prop::sample::select(vec![
        0u32,
        1,
        INKLING_NATURAL_VOCAB_LIMIT - 1,
        INKLING_NATURAL_VOCAB_LIMIT,
        200_000,
        200_001,
        200_004,
        200_010,
        200_039,
        200_042,
        200_044,
        200_049,
        200_053,
        200_055,
        200_056,
        200_057,
    ])
    .prop_map(map_skip_image);
    let exo_ops = arb_exo_channel().prop_map(ExoPatchableTokenId::from);
    let uniform = (0u32..max_exclusive).prop_map(map_skip_image);
    prop_oneof![3 => boundary, 3 => exo_ops, 4 => uniform].boxed()
}

/// Strategy covering all `6` `RouteScoreDomain` variants (`Exo13`, `Exo13AndText`, `OrdinaryVocab`,
/// `FullVocab`, `PostSigmoid128`, and `ExplicitTokens` with `2..=6` distinct valid token IDs).
pub fn arb_route_score_domain() -> BoxedStrategy<RouteScoreDomain> {
    let explicit = proptest::collection::btree_set(arb_exo_patchable_token_id(), 2..=6).prop_map(
        |ids| {
            let mut toks: Vec<TokenId> = ids.into_iter().map(|t| TokenId::new(t.get())).collect();
            if toks.len() < 2 {
                toks = vec![TokenId::new(200_040), TokenId::new(200_050)];
            }
            RouteScoreDomain::ExplicitTokens(toks)
        },
    );
    prop_oneof![
        Just(RouteScoreDomain::Exo13),
        Just(RouteScoreDomain::Exo13AndText),
        Just(RouteScoreDomain::OrdinaryVocab),
        Just(RouteScoreDomain::FullVocab),
        Just(RouteScoreDomain::PostSigmoid128),
        explicit,
    ]
    .boxed()
}

fn arb_plain_token_u32() -> BoxedStrategy<u32> {
    prop_oneof![
        2 => prop::sample::select(vec![0u32, 1, 10, 42, 198, INKLING_NATURAL_VOCAB_LIMIT - 2, INKLING_NATURAL_VOCAB_LIMIT - 1]),
        6 => 0u32..INKLING_NATURAL_VOCAB_LIMIT,
    ]
    .boxed()
}

/// Strategy generating `InklingPlainBpeTokens` strictly `< INKLING_NATURAL_VOCAB_LIMIT (199_998)`.
pub fn arb_plain_bpe_tokens() -> BoxedStrategy<InklingPlainBpeTokens> {
    proptest::collection::vec(arb_plain_token_u32(), 0..=12)
        .prop_map(|toks| InklingPlainBpeTokens::try_new(toks).unwrap_or_else(|_| InklingPlainBpeTokens::empty()))
        .boxed()
}

fn arb_single_framed_envelope() -> BoxedStrategy<FramedWireTokens> {
    let system_xml = (arb_plain_bpe_tokens(), arb_plain_bpe_tokens())
        .prop_map(|(hdr, xml)| FramedWireTokens::frame_system_xml(&hdr, &xml));
    let role_text = (arb_exo_role_envelope(), arb_plain_bpe_tokens())
        .prop_map(|(role, body)| FramedWireTokens::frame_role_text(role, &body));
    let role_obs = (
        arb_exo_role_envelope(),
        arb_plain_bpe_tokens(),
        arb_plain_bpe_tokens(),
    )
        .prop_map(|(role, hdr, obs)| FramedWireTokens::frame_exo_role_obs(role, &hdr, &obs));
    let model_text = (any::<bool>(), arb_plain_bpe_tokens())
        .prop_map(|(open_env, body)| FramedWireTokens::frame_model_text(open_env, &body));
    let tool_err = arb_plain_bpe_tokens().prop_map(|err| FramedWireTokens::frame_tool_error(&err));
    let named_tool_err = (arb_plain_bpe_tokens(), arb_plain_bpe_tokens())
        .prop_map(|(name, err)| FramedWireTokens::frame_named_tool_error(&name, &err));
    let model_think = (arb_plain_bpe_tokens(), arb_plain_bpe_tokens())
        .prop_map(|(eff, think)| FramedWireTokens::frame_model_thinking(&eff, &think));
    let exo_invoke = (any::<bool>(), arb_exo_channel(), arb_plain_bpe_tokens())
        .prop_map(|(open_env, ch, body)| {
            FramedWireTokens::frame_exo_channel_invoke(open_env, ch, &body)
        });
    prop_oneof![
        system_xml,
        role_text,
        role_obs,
        model_text,
        tool_err,
        named_tool_err,
        model_think,
        exo_invoke,
    ]
    .boxed()
}

/// Strategy generating multi-envelope `FramedWireTokens` covering all `6` `ExoRoleEnvelope`s,
/// all `13` `ExoChannel` tool invokes, `<|content_xml|>`, `<|content_thinking|>`,
/// `<|content_tool_error|>`, and optional trailing `<|content_model_end_sampling|>`.
pub fn arb_framed_wire_tokens() -> BoxedStrategy<FramedWireTokens> {
    (
        arb_single_framed_envelope(),
        proptest::collection::vec(arb_single_framed_envelope(), 0..=2),
        any::<bool>(),
    )
        .prop_map(|(first, rest, seal_tail)| {
            let mut acc = first;
            for seg in &rest {
                acc = acc.concat_framed(seg);
            }
            if seal_tail {
                acc = acc.seal_end_sampling();
            }
            acc
        })
        .boxed()
}

fn arb_nonempty_rel_path() -> BoxedStrategy<PathBuf> {
    prop_oneof![
        Just(PathBuf::from("bundles/d1_capture")),
        Just(PathBuf::from("artifacts/exo_site_17at2.json")),
        Just(PathBuf::from("overlays/arm_patch+delta.safetensors")),
        "[a-zA-Z0-9._+-]{1,16}(/[a-zA-Z0-9._+-]{1,16}){0,2}".prop_map(PathBuf::from),
    ]
    .boxed()
}

fn arb_trimmed_id_string() -> BoxedStrategy<String> {
    prop_oneof![
        Just("default".to_string()),
        Just("actor/impl+parser".to_string()),
        Just("snap:turn_0".to_string()),
        "[a-zA-Z0-9_./:+-]{1,24}",
    ]
    .boxed()
}

fn arb_nonempty_hostile_string() -> BoxedStrategy<String> {
    arb_hostile_json_string()
        .prop_map(|s| if s.is_empty() { "x".to_string() } else { s })
        .boxed()
}

/// Recorded Qwen3.5 mode-label tokens used by deterministic wire fixtures.
pub mod qwen_token_fixtures {
    use crate::Mode;

    pub const TOKEN_SPACE_PROBE: u32 = 74636;
    pub const TOKEN_SPACE_READ: u32 = 4310;
    pub const TOKEN_SPACE_ASK: u32 = 19814;
    pub const TOKEN_SPACE_WRITE: u32 = 9357;
    pub const TOKEN_SPACE_RESULT: u32 = 5536;
    pub const TOKEN_SPACE_HOLD: u32 = 22041;

    pub const fn qwen35_mode_token_id(mode: Mode) -> u32 {
        match mode {
            Mode::Probe => TOKEN_SPACE_PROBE,
            Mode::Read => TOKEN_SPACE_READ,
            Mode::Ask => TOKEN_SPACE_ASK,
            Mode::Write => TOKEN_SPACE_WRITE,
            Mode::Result => TOKEN_SPACE_RESULT,
            Mode::Abstain => TOKEN_SPACE_HOLD,
        }
    }
}
