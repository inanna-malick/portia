//! Shared adversarial `proptest` domain & leaf strategies (`ADR-01`, `ADR-03`, `ADR-06`,
//! `ADR-08`, `ADR-12`, `ADR-15`).
//!
//! Exposes boundary-heavy coordinate, hostile `tml_v0` / JSON string, `CartridgeBank`, `15`-token
//! `Exo` ISA, `D1` / `D2` lab-bridge manifest, and Option C turn-spec/output generators so
//! cross-crate and `Rust <-> Python` wire roundtrip suites exercise full domain invariants rather
//! than sanitized `[a-z0-9_]+` toy templates.

use super::{
    CapturedLayerState, ExoPatchableTokenId, LayerIndex, LoopSiteCoord, RecurrentLoopTopology,
    SiteMap, TokenId, VisitIndex, VisitStepIndex,
};
use crate::exo::{
    CaptureSpecItem, CaptureSpecManifest, Collar4SpliceWireSpec, D1AnchorKind, D1ExperimentArm,
    ExoAnchorKind, ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest,
    ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoRoleEnvelope, ExoSamplingParams, ExoSpliceRegime,
    FramedWireTokens, KvSlotId, NamedTokenSpan, PatchEvalArmSpec, PatchEvalArmWeights,
    PatchEvalPromptItem, PatchEvalSpecManifest, PatchEvalTargetSpec, PlainBpeTokens,
    RouteScoreDomain, SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec,
    INKLING_NATURAL_VOCAB_LIMIT, INKLING_UNPADDED_VOCAB_SIZE, MAX_DEFLATED_SIBLINGS,
    MAX_DEFLATED_SIBLING_STEM_TOKENS, TOK_IMAGE_PLACEHOLDER,
};
use crate::relay::protocol::inkling_exo_isa::OptionCPlanSpanInput;
use crate::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol};
use crate::relay::{GrammarCartridgeSpec, NonEmptyLiterals};
use crate::{
    CartridgeBank, ExoRoleStance, Mode, NonBaseCartridgeBank, PrefillSegmentKind, WireBankKey,
};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;
use std::collections::BTreeMap;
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

/// Strategy covering all `5` biological `ExoAnchorKind` hinges (`TurnOpenThink`,
/// `CotMidRealization`, `CotEndHandoff`, `CodeFenceHinge`, `PostProbeDigest`).
pub fn arb_exo_anchor_kind() -> BoxedStrategy<ExoAnchorKind> {
    prop::sample::select(&ExoAnchorKind::ALL).boxed()
}

/// Strategy covering all `7` `D1AnchorKind` bundle & Phenomenon Vault discriminants (`5` hinges +
/// `OpcodeCursor` + `KDiv`).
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

/// Strategy generating `PlainBpeTokens` strictly `< INKLING_NATURAL_VOCAB_LIMIT (199_998)`.
pub fn arb_plain_bpe_tokens() -> BoxedStrategy<PlainBpeTokens> {
    proptest::collection::vec(arb_plain_token_u32(), 0..=12)
        .prop_map(|toks| PlainBpeTokens::try_new(toks).unwrap_or_else(|_| PlainBpeTokens::empty()))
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

fn arb_clean_f32() -> BoxedStrategy<f32> {
    (-2_000i32..=2_000i32)
        .prop_map(|k| {
            let v = (k as f32) / 256.0;
            if v == 0.0 { 0.0 } else { v }
        })
        .boxed()
}

fn arb_unit_cos_f32() -> BoxedStrategy<f32> {
    (-256i32..=256i32)
        .prop_map(|k| {
            let v = (k as f32) / 256.0;
            if v == 0.0 { 0.0 } else { v }
        })
        .boxed()
}

fn arb_abs_cos_f32() -> BoxedStrategy<f32> {
    (0u32..=256u32)
        .prop_map(|k| (k as f32) / 256.0)
        .boxed()
}

fn arb_sha256_hex() -> BoxedStrategy<String> {
    "[0-9a-f]{64}".boxed()
}

fn arb_sha16_hex() -> BoxedStrategy<String> {
    "[0-9a-f]{16}".boxed()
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

fn arb_grammar_cartridge_spec() -> BoxedStrategy<GrammarCartridgeSpec> {
    let lark = prop_oneof![
        Just(r#"start: "{\"pat\":\"x\"}""#.to_string()),
        Just("start: /[a-z_]+/\n".to_string()),
        arb_nonempty_hostile_string().prop_map(|s| {
            let esc = s
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('\r', "\\r");
            format!("start: \"{esc}\"")
        }),
    ]
    .prop_map(GrammarCartridgeSpec::LarkGrammar);
    let schema = prop_oneof![
        Just(serde_json::json!({
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"]
        })),
        arb_hostile_tml_string().prop_map(|desc| {
            serde_json::json!({
                "type": "object",
                "description": desc,
                "properties": {"pat": {"type": "string"}},
                "required": ["pat"]
            })
        }),
    ]
    .prop_map(GrammarCartridgeSpec::JsonSchema);
    let literals = (
        arb_nonempty_hostile_string(),
        proptest::collection::vec(arb_nonempty_hostile_string(), 0..=2),
    )
        .prop_map(|(first, rest)| {
            GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(first, rest))
        });
    prop_oneof![
        Just(GrammarCartridgeSpec::Unconstrained),
        lark,
        schema,
        literals,
    ]
    .boxed()
}

fn arb_visit41_deflation_wire_spec() -> BoxedStrategy<Visit41DeflationWireSpec> {
    let gamma = (0u32..=256u32).prop_map(|k| f64::from(k) / 128.0);
    let rut_thresh = prop::option::of((-128i32..=128i32).prop_map(|k| {
        let v = f64::from(k) / 128.0;
        if v == 0.0 { 0.0 } else { v }
    }));
    let vecs = proptest::collection::vec(proptest::collection::vec(arb_clean_f32(), 4..=4), 0..=2);
    (
        gamma,
        vecs,
        rut_thresh,
        prop::option::of(arb_sha16_hex()),
        prop::option::of(arb_nonempty_rel_path()),
        prop::option::of(arb_sha256_hex()),
        1usize..=8,
    )
        .prop_map(
            |(
                gamma,
                prior_whitened_vectors,
                rut_cosine_threshold,
                spec_sha16,
                safetensors_path,
                safetensors_blob_sha256,
                max_rut_lag,
            )| Visit41DeflationWireSpec {
                gamma,
                prior_whitened_vectors,
                rut_cosine_threshold,
                spec_sha16,
                safetensors_path,
                safetensors_blob_sha256,
                max_rut_lag,
            },
        )
        .boxed()
}

fn arb_exo_plan_gear_shift_spec(ch: ExoChannel) -> BoxedStrategy<ExoPlanGearShiftSpec> {
    let plan_bank = prop_oneof![Just(CartridgeBank::ExoPlan(ch)), Just(CartridgeBank::Base)];
    let hdr = prop_oneof![
        Just(format!("## {} Plan\n", ch.as_str())),
        arb_nonempty_hostile_string().prop_map(|s| format!("## Plan: {s}\n")),
    ];
    (plan_bank, hdr, 0usize..=512, any::<bool>())
        .prop_map(
            |(plan_bank, section_header_markdown, max_plan_tokens, arm_visit41_deflator)| {
                ExoPlanGearShiftSpec {
                    plan_bank,
                    section_header_markdown,
                    max_plan_tokens,
                    arm_visit41_deflator,
                }
            },
        )
        .boxed()
}

fn arb_exo_isa_branch_for_channel(channel: ExoChannel) -> BoxedStrategy<ExoIsaBranchSpec> {
    let payload_bank = prop_oneof![
        Just(CartridgeBank::ExoPayload(channel)),
        Just(CartridgeBank::Base),
    ];
    (
        prop::option::of(arb_exo_plan_gear_shift_spec(channel)),
        payload_bank,
        arb_grammar_cartridge_spec(),
        1usize..=4_096,
        prop::option::of(arb_nonempty_hostile_string()),
    )
        .prop_map(
            move |(
                plan_gear_shift,
                payload_bank,
                payload_grammar,
                max_payload_tokens,
                prefill_hud_text,
            )| ExoIsaBranchSpec {
                channel,
                plan_gear_shift,
                payload_bank,
                payload_grammar,
                max_payload_tokens,
                prefill_hud_text,
            },
        )
        .boxed()
}

fn arb_unique_exo_branches() -> BoxedStrategy<Vec<ExoIsaBranchSpec>> {
    proptest::collection::btree_set(arb_exo_channel(), 1..=4)
        .prop_flat_map(|channels| {
            let strat_vec: Vec<BoxedStrategy<ExoIsaBranchSpec>> = channels
                .into_iter()
                .map(arb_exo_isa_branch_for_channel)
                .collect();
            strat_vec
        })
        .boxed()
}

fn arb_exo_sampling_params() -> BoxedStrategy<ExoSamplingParams> {
    let temp = (0u32..=256u32).prop_map(|k| f64::from(k) / 128.0);
    let min_p = prop_oneof![
        Just(0.0),
        Just(0.02),
        Just(1.0),
        (0u32..=128u32).prop_map(|k| f64::from(k) / 128.0),
    ];
    (temp, min_p, prop::option::of(any::<u64>()))
        .prop_map(|(temperature, min_p, seed)| ExoSamplingParams {
            temperature,
            min_p,
            seed,
        })
        .boxed()
}

/// Strategy generating domain-valid `ExoIsaTurnRequestSpec` instances across all `13` `ExoChannel`
/// branches, `ExoPlanGearShiftSpec`, `Visit41DeflationWireSpec`, `capture_sites`, and spans.
pub fn arb_exo_isa_turn_request_spec() -> BoxedStrategy<ExoIsaTurnRequestSpec> {
    let role_bank = prop_oneof![
        arb_exo_role_stance().prop_map(CartridgeBank::ExoRole),
        Just(CartridgeBank::OrientTrunk),
        Just(CartridgeBank::Base),
    ];
    let orient_bank = prop_oneof![Just(CartridgeBank::OrientTrunk), Just(CartridgeBank::Base)];
    let clause_spans = proptest::collection::vec((0usize..=512, 0usize..=128), 0..=3)
        .prop_map(|v| v.into_iter().map(|(lo, len)| (lo, lo + len)).collect::<Vec<_>>());
    let capture_sites = proptest::collection::btree_set(arb_loop_site_coord(), 0..=4)
        .prop_map(|s| s.into_iter().collect::<Vec<_>>());

    (
        (
            role_bank,
            orient_bank,
            arb_tml_reasoning_effort(),
            0usize..=16_384,
            arb_unique_exo_branches(),
            prop::option::of(arb_visit41_deflation_wire_spec()),
            arb_exo_sampling_params(),
        ),
        (
            prop::option::of(arb_trimmed_id_string().prop_map(KvSlotId::new)),
            prop::option::of(arb_trimmed_id_string().prop_map(SnapshotId::new)),
            prop::option::of(arb_trimmed_id_string().prop_map(SnapshotId::new)),
            capture_sites,
            any::<bool>(),
            clause_spans,
            proptest::collection::vec(arb_exo_anchor_kind(), 0..=4),
            prop::option::of(arb_nonempty_rel_path()),
            any::<bool>(),
        ),
    )
        .prop_map(
            |(
                (
                    role_stance_bank,
                    orient_bank,
                    effort,
                    max_orient_thinking_tokens,
                    branches,
                    visit41_deflator,
                    sampling,
                ),
                (
                    kv_slot,
                    save_pre_turn_snapshot,
                    save_post_turn_snapshot,
                    capture_sites,
                    capture_residual,
                    clause_token_spans,
                    capture_anchor_kinds,
                    states_safetensors_out,
                    emit_states_blob,
                ),
            )| ExoIsaTurnRequestSpec {
                role_stance_bank,
                orient_bank,
                effort,
                max_orient_thinking_tokens,
                branches,
                visit41_deflator,
                sampling,
                kv_slot,
                save_pre_turn_snapshot,
                save_post_turn_snapshot,
                capture_sites,
                capture_residual,
                clause_token_spans,
                capture_anchor_kinds,
                states_safetensors_out,
                emit_states_blob,
            },
        )
        .boxed()
}

fn arb_captured_layer_state() -> BoxedStrategy<CapturedLayerState> {
    (
        proptest::collection::vec(arb_clean_f32().prop_map(f64::from), 1..=4),
        prop::option::of(proptest::collection::vec(
            arb_clean_f32().prop_map(f64::from),
            1..=4,
        )),
    )
        .prop_map(|(pre_mlp, residual)| CapturedLayerState { pre_mlp, residual })
        .boxed()
}

fn arb_site_map_captured() -> BoxedStrategy<SiteMap<CapturedLayerState>> {
    proptest::collection::btree_map(arb_loop_site_coord(), arb_captured_layer_state(), 0..=3)
        .boxed()
}

/// Strategy generating `ExoIsaTurnOutput` replies whose `spans` satisfy
/// `InklingExoIsaProtocol::verify_pen_schedule` across retained thinking, optional
/// `ExoPlan` gear-shifts, HUD prefills, `captured_sites`, and SHA-256 blob digests.
pub fn arb_exo_isa_turn_output() -> BoxedStrategy<ExoIsaTurnOutput> {
    let role_bank = prop_oneof![
        arb_exo_role_stance().prop_map(CartridgeBank::ExoRole),
        Just(CartridgeBank::Base),
    ];
    let orient_bank = prop_oneof![Just(CartridgeBank::OrientTrunk), Just(CartridgeBank::Base)];
    let opt_orient = prop::option::of((
        arb_nonempty_hostile_string(),
        proptest::collection::vec(arb_plain_token_u32(), 1..=4),
    ));
    let opt_plan = prop::option::of((
        arb_exo_channel(),
        arb_nonempty_hostile_string(),
        proptest::collection::vec(arb_plain_token_u32(), 1..=3),
        arb_hostile_tml_string(),
        proptest::collection::vec(arb_plain_token_u32(), 1..=3),
    ));
    let opt_hud = prop::option::of((
        arb_nonempty_hostile_string(),
        proptest::collection::vec(arb_plain_token_u32(), 1..=3),
    ));

    (
        (
            arb_exo_channel(),
            role_bank,
            orient_bank,
            any::<bool>(),
            opt_orient,
            opt_plan,
            opt_hud,
            arb_nonempty_hostile_string(),
            proptest::collection::vec(arb_plain_token_u32(), 1..=5),
        ),
        (
            any::<bool>(),
            any::<bool>(),
            0usize..=256,
            arb_site_map_captured(),
            proptest::collection::vec(arb_abs_cos_f32(), 0..=4),
            prop::option::of(arb_unit_cos_f32()),
            prop::option::of(0i64..=10_000),
            prop::option::of(arb_sha256_hex()),
        ),
    )
        .prop_map(
            |(
                (
                    channel,
                    role_bank,
                    orient_bank,
                    use_base_payload,
                    opt_orient,
                    opt_plan,
                    opt_hud,
                    raw_payload,
                    payload_toks,
                ),
                (
                    thinking_truncated,
                    payload_truncated,
                    prefix_extra,
                    captured_sites,
                    l23_clause_attn_mass,
                    v41_whitened_max_lag4_cos,
                    visit41_anchor_id,
                    states_blob_sha256,
                ),
            )| {
                let payload_bank = if use_base_payload {
                    CartridgeBank::Base
                } else {
                    CartridgeBank::ExoPayload(channel)
                };
                let (orient_thinking_md, orient_toks) =
                    opt_orient.unwrap_or_else(|| (String::new(), Vec::new()));
                let mut pre_plan_channel = None;
                let mut plan_section_md = None;
                let plan_storage =
                    opt_plan.map(|(p_ch, hdr_s, hdr_toks, body_s, body_toks)| {
                        if p_ch != channel {
                            pre_plan_channel = Some(p_ch);
                        }
                        let header_text = format!("## {hdr_s}\n");
                        plan_section_md = Some(format!("{header_text}{body_s}"));
                        (
                            CartridgeBank::ExoPlan(p_ch),
                            header_text,
                            hdr_toks,
                            body_s,
                            body_toks,
                        )
                    });
                let plan_input = plan_storage.as_ref().map(
                    |(plan_bank, header_text, header_tokens, body_text, body_tokens)| {
                        OptionCPlanSpanInput {
                            plan_bank: *plan_bank,
                            header_text: header_text.as_str(),
                            header_tokens: header_tokens.as_slice(),
                            body_text: body_text.as_str(),
                            body_tokens: body_tokens.as_slice(),
                        }
                    },
                );
                let hud_ref = opt_hud
                    .as_ref()
                    .map(|(txt, toks)| (txt.as_str(), toks.as_slice()));
                let spans = InklingExoIsaProtocol::build_option_c_spans(
                    role_bank,
                    orient_bank,
                    channel,
                    payload_bank,
                    &orient_thinking_md,
                    &orient_toks,
                    plan_input,
                    hud_ref,
                    &raw_payload,
                    &payload_toks,
                    payload_truncated,
                )
                .unwrap_or_default();
                let injected_hud = opt_hud.map(|(txt, _)| txt);
                let span_tokens: usize = spans.iter().map(|s| s.token_ids.len()).sum();
                ExoIsaTurnOutput {
                    channel,
                    pre_plan_channel,
                    orient_thinking_md,
                    plan_section_md,
                    raw_payload,
                    injected_hud,
                    thinking_truncated,
                    payload_truncated,
                    spans,
                    seq_len_after: prefix_extra + span_tokens,
                    captured_sites,
                    l23_clause_attn_mass,
                    v41_whitened_max_lag4_cos,
                    visit41_anchor_id,
                    states_blob_sha256,
                    opcode_logits_13: BTreeMap::new(),
                    ..ExoIsaTurnOutput::default()
                }
            },
        )
        .boxed()
}

/// Strategy generating validated `ExoDeflatedSiblingsRequest` instances (`k_siblings` in `1..=8`,
/// `stem_tokens` in `1..=256`, `gamma` in `(0.0, 2.0]` or `0.0` on control arms).
pub fn arb_exo_deflated_siblings_request() -> BoxedStrategy<ExoDeflatedSiblingsRequest> {
    use crate::relay::protocol::inkling_exo_isa::InklingDiscoveryArm;
    let arm_and_gamma = prop_oneof![
        (1u32..=256u32).prop_map(|k| (InklingDiscoveryArm::Deflated, f64::from(k) / 128.0)),
        (0u32..=256u32).prop_map(|k| (InklingDiscoveryArm::Random, f64::from(k) / 128.0)),
        (0u32..=256u32).prop_map(|k| (InklingDiscoveryArm::ShamDeflate, f64::from(k) / 128.0)),
    ];
    (
        arb_exo_isa_turn_request_spec(),
        1usize..=MAX_DEFLATED_SIBLINGS,
        1usize..=MAX_DEFLATED_SIBLING_STEM_TOKENS,
        arm_and_gamma,
        prop::option::of(arb_visit41_deflation_wire_spec()),
        prop::option::of(arb_nonempty_rel_path()),
        any::<bool>(),
        prop::option::of(any::<u64>()),
    )
        .prop_map(
            |(
                base_turn,
                k_siblings,
                stem_tokens,
                (arm, gamma),
                whitener_spec,
                basis_safetensors_out,
                emit_basis_blob,
                seed_base,
            )| ExoDeflatedSiblingsRequest {
                base_turn,
                k_siblings,
                stem_tokens,
                gamma,
                arm,
                whitener_spec,
                basis_safetensors_out,
                emit_basis_blob,
                seed_base,
                target_kv_slots: Vec::new(),
                baseline_turn_spans: Vec::new(),
            },
        )
        .boxed()
}

/// Strategy generating `ExoDeflatedSiblingsReply` payloads satisfying cardinality, `basis_rank`,
/// finite `basis_vectors`, SHA-256 digest, and `verify_pen_schedule` invariants.
pub fn arb_exo_deflated_siblings_reply() -> BoxedStrategy<ExoDeflatedSiblingsReply> {
    (1usize..=4)
        .prop_flat_map(|k_siblings| {
            (
                proptest::collection::vec(arb_exo_isa_turn_output(), k_siblings),
                proptest::collection::vec(0usize..=MAX_DEFLATED_SIBLING_STEM_TOKENS, k_siblings),
                0usize..=k_siblings,
                any::<bool>(),
                0usize..=1_024,
                arb_abs_cos_f32(),
                prop::option::of(arb_nonempty_rel_path()),
                prop::option::of(arb_sha256_hex()),
            )
        })
        .prop_flat_map(
            |(
                siblings,
                stem_token_counts,
                basis_rank,
                include_inline_basis,
                shared_prefix_seq_len,
                max_pairwise_whitened_abs_cos,
                basis_safetensors_path,
                basis_blob_sha256,
            )| {
                let n_vecs = if include_inline_basis { basis_rank } else { 0 };
                proptest::collection::vec(
                    proptest::collection::vec(arb_clean_f32(), 4..=4),
                    n_vecs,
                )
                .prop_map(move |basis_vectors| ExoDeflatedSiblingsReply {
                    siblings: siblings.clone(),
                    stem_token_counts: stem_token_counts.clone(),
                    basis_rank,
                    shared_prefix_seq_len,
                    max_pairwise_whitened_abs_cos,
                    discovery_arm: Default::default(),
                    basis_safetensors_path: basis_safetensors_path.clone(),
                    basis_vectors,
                    basis_blob_sha256: basis_blob_sha256.clone(),
                    baseline_k_div_cursors: Vec::new(),
                })
            },
        )
        .boxed()
}

/// Strategy generating `Collar4SpliceWireSpec` (`prefix_unchanged <= old_suffix_start` and
/// `prefix_unchanged <= new_suffix_start`).
pub fn arb_collar4_splice_wire_spec() -> BoxedStrategy<Collar4SpliceWireSpec> {
    (
        arb_exo_splice_regime(),
        0usize..=2_048,
        0usize..=256,
        0usize..=256,
        0usize..=16,
    )
        .prop_map(
            |(regime, prefix_unchanged_tokens, old_delta, new_delta, collar_tokens)| {
                Collar4SpliceWireSpec {
                    regime,
                    prefix_unchanged_tokens,
                    old_suffix_start_token: prefix_unchanged_tokens + old_delta,
                    new_suffix_start_token: prefix_unchanged_tokens + new_delta,
                    collar_tokens,
                }
            },
        )
        .boxed()
}

fn arb_named_token_span() -> BoxedStrategy<NamedTokenSpan> {
    let kind = prop_oneof![
        Just("goal_clause_0".to_string()),
        Just("self_prev_edits".to_string()),
        Just("live_traceback".to_string()),
        arb_nonempty_hostile_string(),
    ];
    (kind, 0usize..=1_024, 0usize..=256)
        .prop_map(|(span_kind, start_token, len)| NamedTokenSpan {
            span_kind,
            start_token,
            end_token: start_token + len,
        })
        .boxed()
}

fn arb_capture_spec_item() -> BoxedStrategy<CaptureSpecItem> {
    let prompt_ids = proptest::collection::vec(
        arb_exo_patchable_token_id().prop_map(ExoPatchableTokenId::get),
        0..=6,
    );
    (
        (
            arb_nonempty_hostile_string(),
            arb_trimmed_id_string(),
            prop::option::of(arb_hostile_tml_string()),
            prompt_ids,
            proptest::collection::vec(arb_named_token_span(), 0..=3),
            proptest::collection::vec(arb_exo_anchor_kind(), 0..=4),
            proptest::collection::vec(0usize..=128, 0..=3),
            prop::option::of(0usize..=512),
            arb_tml_reasoning_effort(),
        ),
        (
            prop::option::of(arb_trimmed_id_string()),
            prop::option::of(arb_trimmed_id_string()),
            prop::option::of(arb_exo_role_stance()),
            prop::option::of(0i32..=32),
            prop::option::of(-1i32..=2),
            prop::option::of(any::<bool>()),
            prop::option::of(any::<bool>()),
            prop::option::of(arb_hostile_tml_string()),
        ),
    )
        .prop_map(
            |(
                (
                    item_id,
                    habitat,
                    prompt_wire,
                    prompt_token_ids,
                    named_token_spans,
                    anchor_kinds,
                    anchor_token_offsets,
                    rollout_max_tokens,
                    effort,
                ),
                (
                    parent_item_id,
                    actor_id,
                    role_stance,
                    turn_seq,
                    exit_code,
                    mutated,
                    h0_pass,
                    obs_preview,
                ),
            )| CaptureSpecItem {
                item_id,
                habitat,
                prompt_wire,
                prompt_token_ids,
                named_token_spans,
                anchor_kinds,
                anchor_token_offsets,
                rollout_max_tokens,
                effort,
                parent_item_id,
                actor_id,
                role_stance,
                turn_seq,
                exit_code,
                mutated,
                h0_pass,
                obs_preview,
            },
        )
        .boxed()
}

/// Strategy generating Ticket-1 `CaptureSpecManifest` instances (`items` non-empty,
/// `NamedTokenSpan` `start <= end`, `site_steps` in `0..48`).
pub fn arb_capture_spec_manifest() -> BoxedStrategy<CaptureSpecManifest> {
    let site_steps = proptest::collection::btree_set(0usize..48, 0..=6)
        .prop_map(|s| s.into_iter().map(VisitStepIndex).collect::<Vec<_>>());
    (
        proptest::collection::vec(arb_capture_spec_item(), 1..=3),
        proptest::collection::vec(arb_exo_anchor_kind(), 0..=5),
        arb_nonempty_rel_path(),
        site_steps,
        prop::option::of(any::<u64>()),
    )
        .prop_map(
            |(items, anchor_kinds, out_dir, site_steps, seed)| CaptureSpecManifest {
                items,
                anchor_kinds,
                out_dir,
                site_steps,
                seed,
            },
        )
        .boxed()
}

fn arb_patch_eval_arm_weights() -> BoxedStrategy<PatchEvalArmWeights> {
    prop_oneof![
        Just(PatchEvalArmWeights::UnpatchedStock),
        (arb_nonempty_rel_path(), any::<bool>()).prop_map(|(safetensors_path, is_delta)| {
            PatchEvalArmWeights::SafetensorsOverlay {
                safetensors_path,
                is_delta,
            }
        }),
        arb_nonempty_rel_path()
            .prop_map(|manifest_path| PatchEvalArmWeights::CartridgeManifest { manifest_path }),
    ]
    .boxed()
}

fn arb_patch_eval_prompt_item() -> BoxedStrategy<PatchEvalPromptItem> {
    (
        arb_nonempty_hostile_string(),
        arb_trimmed_id_string(),
        arb_hostile_tml_string(),
        prop::option::of(1usize..=256),
        arb_tml_reasoning_effort(),
        prop::option::of(arb_hostile_tml_string()),
        proptest::collection::vec(arb_nonempty_hostile_string(), 0..=2),
        prop::option::of(arb_nonempty_hostile_string()),
        proptest::collection::vec(arb_named_token_span(), 0..=3),
    )
        .prop_map(
            |(
                item_id,
                habitat,
                prompt_wire,
                max_new_tokens,
                effort,
                expected_substring,
                expected_any_substrings,
                forbidden_substring,
                named_token_spans,
            )| PatchEvalPromptItem {
                item_id,
                habitat,
                prompt_wire,
                max_new_tokens,
                effort,
                expected_substring,
                expected_any_substrings,
                forbidden_substring,
                named_token_spans,
            },
        )
        .boxed()
}

/// Strategy generating Ticket-2 `PatchEvalSpecManifest` instances covering all 3
/// `PatchEvalArmWeights` variants (`UnpatchedStock`, `SafetensorsOverlay`, `CartridgeManifest`)
/// and both `PatchEvalTargetSpec` variants (`Prompts` and `GymTasks`).
pub fn arb_patch_eval_spec_manifest() -> BoxedStrategy<PatchEvalSpecManifest> {
    let arm_spec = (
        arb_patch_eval_arm_weights(),
        prop::option::of(arb_hostile_tml_string()),
    )
        .prop_map(|(weights, description)| PatchEvalArmSpec {
            weights,
            description,
        });
    let arms = proptest::collection::btree_map(
        arb_d1_experiment_arm().prop_map(|a| a.as_str().to_string()),
        arm_spec,
        1..=4,
    )
    .prop_map(|m: BTreeMap<String, PatchEvalArmSpec>| m);
    let target = prop_oneof![
        3 => proptest::collection::vec(arb_patch_eval_prompt_item(), 1..=3)
            .prop_map(|prompts| PatchEvalTargetSpec::Prompts { prompts }),
        2 => (
            proptest::collection::vec(arb_trimmed_id_string(), 1..=3),
            prop::option::of(1usize..=64),
        )
            .prop_map(|(task_ids, max_turns)| PatchEvalTargetSpec::GymTasks {
                task_ids,
                max_turns,
            }),
    ];
    let site_steps = proptest::collection::btree_set(0usize..48, 0..=6)
        .prop_map(|s| s.into_iter().map(VisitStepIndex).collect::<Vec<_>>());
    (
        arms,
        target,
        any::<u64>(),
        prop::option::of(arb_nonempty_rel_path()),
        proptest::collection::vec(arb_exo_anchor_kind(), 0..=5),
        site_steps,
    )
        .prop_map(
            |(arms, tasks_or_prompts, seed, out_dir, anchor_kinds, site_steps)| {
                PatchEvalSpecManifest {
                    arms,
                    tasks_or_prompts,
                    seed,
                    out_dir,
                    anchor_kinds,
                    site_steps,
                }
            },
        )
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exo::validate_framed_wire;
    use crate::relay::WireProtocol;

    #[test]
    fn wire_bank_key_from_str_and_route_score_domain_aliases_roundtrip() {
        for mode in Mode::ALL {
            let plan = CartridgeBank::ModePlan(mode);
            let payload = CartridgeBank::ModePayload(mode);
            assert_eq!(plan.wire_key().parse::<WireBankKey>().unwrap(), WireBankKey(plan));
            assert_eq!(
                payload.wire_key().parse::<WireBankKey>().unwrap(),
                WireBankKey(payload)
            );
        }
        for ch in ExoChannel::ALL {
            let plan = CartridgeBank::ExoPlan(ch);
            let payload = CartridgeBank::ExoPayload(ch);
            assert_eq!(plan.wire_key().parse::<WireBankKey>().unwrap(), WireBankKey(plan));
            assert_eq!(
                payload.wire_key().parse::<WireBankKey>().unwrap(),
                WireBankKey(payload)
            );
        }
        assert!("UnifiedStatic".parse::<WireBankKey>().is_err());
        assert!("Bogus:Bank".parse::<WireBankKey>().is_err());

        assert_eq!(
            "post_sigmoid_128".parse::<RouteScoreDomain>().unwrap(),
            RouteScoreDomain::PostSigmoid128
        );
        assert_eq!(
            RouteScoreDomain::PostSigmoid128.to_wire_string(),
            "post_sigmoid_128"
        );
        assert_eq!(
            serde_json::to_string(&RouteScoreDomain::PostSigmoid128).unwrap(),
            "\"post_sigmoid_128\""
        );
        assert_eq!(
            "exo_isa_13".parse::<RouteScoreDomain>().unwrap(),
            RouteScoreDomain::Exo13
        );
        assert_eq!(
            serde_json::from_str::<RouteScoreDomain>("\"exo_isa_13\"").unwrap(),
            RouteScoreDomain::Exo13
        );
        assert_eq!(
            serde_json::to_string(&RouteScoreDomain::Exo13).unwrap(),
            "\"exo_13\""
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            failure_persistence: None,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_arb_loop_site_coord_and_hostile_strings_preserve_domain_invariants(
            coord in arb_loop_site_coord(),
            tml_s in arb_hostile_tml_string(),
            json_s in arb_hostile_json_string(),
            bank in arb_cartridge_bank(),
            non_base in arb_non_base_cartridge_bank(),
            wire_key in arb_wire_bank_key(),
            patch_tid in arb_exo_patchable_token_id(),
            plain_toks in arb_plain_bpe_tokens(),
            framed_toks in arb_framed_wire_tokens(),
            route_dom in arb_route_score_domain(),
            arm in arb_d1_experiment_arm(),
            anchor in arb_d1_anchor_kind(),
        ) {
            let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
            let step = topo.site_to_step(coord).expect("valid 48-visit site");
            prop_assert_eq!(topo.step_to_site(step), Some(coord));
            let wire = coord.to_wire_key();
            prop_assert_eq!(wire.parse::<LoopSiteCoord>().ok(), Some(coord));

            let encoded_tml = serde_json::to_string(&tml_s).expect("json encode tml");
            let decoded_tml: String = serde_json::from_str(&encoded_tml).expect("json decode tml");
            prop_assert_eq!(decoded_tml, tml_s);

            let encoded_json = serde_json::to_string(&json_s).expect("json encode hostile json");
            let decoded_json: String = serde_json::from_str(&encoded_json).expect("json decode hostile json");
            prop_assert_eq!(decoded_json, json_s);

            prop_assert_eq!(bank.wire_key().parse::<WireBankKey>().ok(), Some(WireBankKey(bank)));
            prop_assert_ne!(CartridgeBank::from(non_base), CartridgeBank::Base);
            prop_assert_eq!(wire_key.to_string().parse::<WireBankKey>().ok(), Some(wire_key));

            prop_assert!((patch_tid.get() as usize) < INKLING_UNPADDED_VOCAB_SIZE);
            prop_assert_ne!(patch_tid.get(), TOK_IMAGE_PLACEHOLDER);
            prop_assert!(plain_toks.as_slice().iter().all(|&t| t < INKLING_NATURAL_VOCAB_LIMIT));
            prop_assert!(validate_framed_wire(framed_toks.as_slice()).is_ok());

            let dom_wire = route_dom.to_wire_string();
            prop_assert_eq!(dom_wire.parse::<RouteScoreDomain>().ok(), Some(route_dom.clone()));
            let dom_json = serde_json::to_string(&route_dom).expect("ser route_dom");
            prop_assert_eq!(serde_json::from_str::<RouteScoreDomain>(&dom_json).ok(), Some(route_dom));

            prop_assert_eq!(arm.as_str().parse::<D1ExperimentArm>().ok(), Some(arm));
            prop_assert_eq!(anchor.as_str().parse::<D1AnchorKind>().ok(), Some(anchor));
        }

        #[test]
        fn prop_arb_exo_specs_outputs_and_manifests_roundtrip_rust_serde(
            turn_spec in arb_exo_isa_turn_request_spec(),
            turn_out in arb_exo_isa_turn_output(),
            sib_req in arb_exo_deflated_siblings_request(),
            sib_rep in arb_exo_deflated_siblings_reply(),
            splice in arb_collar4_splice_wire_spec(),
            cap_manifest in arb_capture_spec_manifest(),
            eval_manifest in arb_patch_eval_spec_manifest(),
        ) {
            prop_assert!(InklingExoIsaProtocol::verify_pen_schedule(&turn_out.spans).is_ok());
            prop_assert!(sib_req.validate().is_ok());

            let ts_rt: ExoIsaTurnRequestSpec =
                serde_json::from_str(&serde_json::to_string(&turn_spec).unwrap()).unwrap();
            prop_assert_eq!(ts_rt, turn_spec);

            let to_rt: ExoIsaTurnOutput =
                serde_json::from_str(&serde_json::to_string(&turn_out).unwrap()).unwrap();
            prop_assert_eq!(to_rt, turn_out);

            let sr_rt: ExoDeflatedSiblingsRequest =
                serde_json::from_str(&serde_json::to_string(&sib_req).unwrap()).unwrap();
            prop_assert_eq!(sr_rt, sib_req);

            let sp_rt: ExoDeflatedSiblingsReply =
                serde_json::from_str(&serde_json::to_string(&sib_rep).unwrap()).unwrap();
            prop_assert_eq!(sp_rt, sib_rep);

            let cl_rt: Collar4SpliceWireSpec =
                serde_json::from_str(&serde_json::to_string(&splice).unwrap()).unwrap();
            prop_assert_eq!(cl_rt, splice);

            let cm_rt: CaptureSpecManifest =
                serde_json::from_str(&serde_json::to_string(&cap_manifest).unwrap()).unwrap();
            prop_assert_eq!(cm_rt, cap_manifest);

            let em_rt: PatchEvalSpecManifest =
                serde_json::from_str(&serde_json::to_string(&eval_manifest).unwrap()).unwrap();
            prop_assert_eq!(em_rt, eval_manifest);
        }
    }
}
