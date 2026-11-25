//! Station 1 `proptest` & invariant verification suite for `portia-core` (`ADR-01`, `ADR-03`,
//! `ADR-05`, `ADR-06`, `ADR-08`, `ADR-10`, `ADR-12`, `ADR-15`):
//! 1. `48`-step `RecurrentLoopTopology::INKLING_2_MINI_3PASS` bijection (`VisitStepIndex(41) == LoopSiteCoord(17, 2)`,
//!    `VisitStepIndex(47) == LoopSiteCoord(23, 0)`), `visit_to_cache_idx` permutation, and Global-visit mask.
//! 2. Byte-exact `LayerMap` <-> `SiteMap` serde parity & round-trip across all shipped
//!    `artifacts/portia_v3_unified_cartridge_{08b,2b,4b}_base.json` manifests (`< 2s`), plus
//!    fail-closed rejection on `"17@0"`, `"022"`, out-of-range coordinates, and duplicate keys.
//! 3. `PlainBpeTokens` (`< 199_998`) and `FramedWireTokens` (`validate_framed_wire`) witness security
//!    rejecting `TOK_IMAGE_PLACEHOLDER (200_054)`, `<|unused_*|>`, unframed plain tokens, unclosed frames,
//!    and hostile `tml_v0` / JSON delimiter strings.
//! 4. `TurnCoalgebraStep<P>` & `InklingExoIsaProtocol::{begin_turn_coalgebra, finalize_span_output, verify_pen_schedule}`
//!    Option C single-pen DFA enforcement across retained/stripped thinking, intra-CoT `ExoPlan` gear-shifts,
//!    and all `13` single-token `ExoChannel` opcodes.

use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::coords::{
    banks_keyed_by_layer, banks_keyed_by_site, keyed_by_layer, keyed_by_site,
};
use portia_core::exo::{
    validate_framed_wire, ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest,
    ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoRoleEnvelope, ExoSamplingParams, FramedWireTokens,
    PlainBpeTokens, TmlReasoningEffort, Visit41DeflationWireSpec,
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

#[derive(Debug, Deserialize, Serialize)]
struct ManifestHeaderWire {
    model_family: String,
    checkpoint_revision: String,
    capture_sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct LayerKeyedManifestWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    header: Option<ManifestHeaderWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    base_intermediate_size: usize,
    widened_slots: usize,
    #[serde(default, with = "banks_keyed_by_layer")]
    banks: BTreeMap<WireBankKey, LayerMap<Box<RawValue>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "keyed_by_layer"
    )]
    permanent_static: LayerMap<Box<RawValue>>,
    #[serde(default)]
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bisimulation_receipt: Option<Box<RawValue>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct SiteKeyedManifestWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    header: Option<ManifestHeaderWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
    base_intermediate_size: usize,
    widened_slots: usize,
    #[serde(default, with = "banks_keyed_by_site")]
    banks: BTreeMap<WireBankKey, SiteMap<Box<RawValue>>>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "keyed_by_site"
    )]
    permanent_static: SiteMap<Box<RawValue>>,
    #[serde(default)]
    mode_grammars: BTreeMap<Mode, GrammarCartridgeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bisimulation_receipt: Option<Box<RawValue>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct SiteMapHolder {
    #[serde(with = "keyed_by_site")]
    sites: SiteMap<u32>,
}

#[derive(Debug, Deserialize, Serialize)]
struct LayerMapHolder {
    #[serde(with = "keyed_by_layer")]
    layers: LayerMap<u32>,
}

#[derive(Debug, Deserialize, Serialize)]
struct BanksSiteHolder {
    #[serde(with = "banks_keyed_by_site")]
    banks: BTreeMap<WireBankKey, SiteMap<u32>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct BanksLayerHolder {
    #[serde(with = "banks_keyed_by_layer")]
    banks: BTreeMap<WireBankKey, LayerMap<u32>>,
}

#[test]
fn inkling_2_mini_3pass_48_step_bijection_and_cache_routing_invariants() {
    let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    assert_eq!(topo.total_physical_layers(), 24);
    assert_eq!(topo.total_visit_steps(), 48);

    // Explicit boundary coordinates mandated by ADR-03 / ADR-10.
    assert_eq!(
        topo.step_to_site(VisitStepIndex(0)),
        Some(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(5)),
        Some(LoopSiteCoord::new(LayerIndex(5), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(6)),
        Some(LoopSiteCoord::new(LayerIndex(6), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(18)),
        Some(LoopSiteCoord::new(LayerIndex(6), VisitIndex(1)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(30)),
        Some(LoopSiteCoord::new(LayerIndex(6), VisitIndex(2)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(41)),
        Some(LoopSiteCoord::new(LayerIndex(17), VisitIndex(2)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(42)),
        Some(LoopSiteCoord::new(LayerIndex(18), VisitIndex(0)))
    );
    assert_eq!(
        topo.step_to_site(VisitStepIndex(47)),
        Some(LoopSiteCoord::new(LayerIndex(23), VisitIndex(0)))
    );
    assert_eq!(topo.step_to_site(VisitStepIndex(48)), None);

    let mut seen_sites = BTreeSet::new();
    let mut seen_cache_slots = BTreeSet::new();
    let mut global_steps = Vec::new();
    for raw in 0..48 {
        let step = VisitStepIndex(raw);
        let site = topo.step_to_site(step).expect("step in 0..48 is valid");
        assert!(seen_sites.insert(site), "step_to_site must be injective");
        assert_eq!(topo.site_to_step(site), Some(step));

        let cache_idx = topo
            .visit_to_cache_idx(step)
            .expect("cache index in 0..48 is valid");
        assert!(
            cache_idx < 48 && seen_cache_slots.insert(cache_idx),
            "visit_to_cache_idx must permute 0..48 without collision"
        );
        if RecurrentLoopTopology::is_inkling2_global_attention_step(step) {
            global_steps.push(raw);
        }
    }
    assert_eq!(global_steps, vec![5, 11, 17, 23, 29, 35, 41, 47]);
    assert!(!RecurrentLoopTopology::is_inkling2_global_attention_step(
        VisitStepIndex(48)
    ));
    assert_eq!(topo.visit_to_cache_idx(VisitStepIndex(48)), None);

    // Invalid topology coordinates must return None.
    for invalid in [
        LoopSiteCoord::new(LayerIndex(0), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(5), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(6), VisitIndex(3)),
        LoopSiteCoord::new(LayerIndex(17), VisitIndex(3)),
        LoopSiteCoord::new(LayerIndex(18), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(23), VisitIndex(1)),
        LoopSiteCoord::new(LayerIndex(24), VisitIndex(0)),
    ] {
        assert_eq!(topo.site_to_step(invalid), None);
    }
}

#[test]
fn shipped_v3_cartridge_manifests_round_trip_byte_exact_and_reject_malformed_keys() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");

    for filename in [
        "portia_v3_unified_cartridge_08b_base.json",
        "portia_v3_unified_cartridge_2b_base.json",
        "portia_v3_unified_cartridge_4b_base.json",
    ] {
        let path = repo_root.join("artifacts").join(filename);
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));

        let by_layer: LayerKeyedManifestWire = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("layer-keyed deserialize failed on {filename}: {e}"));
        let by_site: SiteKeyedManifestWire = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("site-keyed deserialize failed on {filename}: {e}"));

        assert!(!by_layer.banks.is_empty());
        assert_eq!(by_layer.banks.len(), by_site.banks.len());
        assert!(by_site.mode_grammars.is_empty());

        for (bank, site_map) in &by_site.banks {
            let layer_map = &by_layer.banks[bank];
            assert_eq!(site_map.len(), layer_map.len());
            for (coord, site_raw) in site_map {
                assert_eq!(coord.visit, VisitIndex::ZERO);
                assert_eq!(coord.to_wire_key(), coord.layer.get().to_string());
                assert_eq!(site_raw.get(), layer_map[&coord.layer].get());
            }
        }

        let compact_layer = serde_json::to_string(&by_layer).expect("serialize layer manifest");
        let compact_site = serde_json::to_string(&by_site).expect("serialize site manifest");
        assert!(
            compact_layer.as_bytes() == compact_site.as_bytes(),
            "LayerMap and SiteMap compact wire encodings diverged on {filename}"
        );

        let roundtripped_site: SiteKeyedManifestWire = serde_json::from_str(&compact_site)
            .unwrap_or_else(|e| panic!("round-trip site deserialize failed on {filename}: {e}"));
        let compact_site_rt = serde_json::to_string(&roundtripped_site)
            .expect("re-serialize round-tripped site manifest");
        assert!(
            compact_site_rt.as_bytes() == compact_site.as_bytes(),
            "shipped {filename} must round-trip byte-exact through SiteMap serde"
        );

        if filename == "portia_v3_unified_cartridge_08b_base.json" {
            let pretty_layer =
                serde_json::to_string_pretty(&by_layer).expect("pretty serialize layer manifest");
            let pretty_site =
                serde_json::to_string_pretty(&by_site).expect("pretty serialize site manifest");
            assert!(
                pretty_layer.as_bytes() == pretty_site.as_bytes(),
                "LayerMap and SiteMap pretty wire encodings diverged on {filename}"
            );
        }
    }

    // Fail-closed rejection on non-canonical coordinate keys and duplicate JSON keys.
    for bad_coord in [
        "",
        "17@0",
        "0@0",
        "022",
        "00",
        "+22",
        "-1",
        "17@02",
        "17@00",
        " 22",
        "22 ",
        "17 @2",
        "17@@2",
        "1024",
        "17@64",
    ] {
        assert!(
            bad_coord.parse::<LoopSiteCoord>().is_err(),
            "expected LoopSiteCoord rejection for {bad_coord:?}"
        );
        let site_json = format!(r#"{{"sites":{{"{bad_coord}":1}}}}"#);
        assert!(
            serde_json::from_str::<SiteMapHolder>(&site_json).is_err(),
            "expected keyed_by_site rejection for {bad_coord:?}"
        );
    }

    for bad_layer in ["", "022", "00", "+15", " 15", "1024", "17@2", "17@0"] {
        let layer_json = format!(r#"{{"layers":{{"{bad_layer}":1}}}}"#);
        assert!(
            serde_json::from_str::<LayerMapHolder>(&layer_json).is_err(),
            "expected keyed_by_layer rejection for {bad_layer:?}"
        );
    }

    for dup_json in [
        r#"{"sites":{"22":1,"22":2}}"#,
        r#"{"sites":{"17@2":1,"17@2":2}}"#,
    ] {
        assert!(
            serde_json::from_str::<SiteMapHolder>(dup_json).is_err(),
            "expected duplicate site key rejection for {dup_json}"
        );
    }
    assert!(serde_json::from_str::<LayerMapHolder>(r#"{"layers":{"22":1,"22":2}}"#).is_err());
    assert!(
        serde_json::from_str::<BanksSiteHolder>(
            r#"{"banks":{"OrientTrunk":{"22":1},"OrientTrunk":{"22":2}}}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<BanksLayerHolder>(
            r#"{"banks":{"OrientTrunk":{"22":1},"OrientTrunk":{"22":2}}}"#
        )
        .is_err()
    );
}

fn encode_mock_plain(s: &str) -> PlainBpeTokens {
    let ids: Vec<u32> = s
        .bytes()
        .map(|b| u32::from(b) + 256)
        .collect();
    PlainBpeTokens::try_new(ids).expect("bytes + 256 strictly < 199_998")
}

fn arb_site_coord_test() -> impl Strategy<Value = LoopSiteCoord> {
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
            .expect("valid step")
    });
    prop_oneof![3 => boundary, 5 => uniform]
}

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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_site_map_round_trips_arbitrary_inkling_coordinates(
        entries in proptest::collection::vec((arb_site_coord_test(), any::<u32>()), 0..24),
    ) {
        let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let mut expected = SiteMap::new();
        for (coord, val) in entries {
            let step = topo.site_to_step(coord).expect("arb_loop_site_coord yields valid 48-visit sites");
            prop_assert_eq!(topo.step_to_site(step), Some(coord));
            let key = coord.to_wire_key();
            if coord.visit == VisitIndex::ZERO {
                prop_assert!(!key.contains('@'));
            } else {
                prop_assert!(key.contains('@'));
                prop_assert!(!key.ends_with("@0"));
            }
            let reparsed: LoopSiteCoord = key.parse().expect("canonical key parses");
            prop_assert_eq!(reparsed, coord);
            expected.insert(coord, val);
        }

        let holder = SiteMapHolder { sites: expected.clone() };
        let json = serde_json::to_string(&holder).expect("serialize SiteMap");
        let decoded: SiteMapHolder = serde_json::from_str(&json).expect("deserialize SiteMap");
        prop_assert_eq!(decoded.sites, expected);
    }

    #[test]
    fn prop_framed_wire_witness_seals_hostile_strings_and_rejects_spoofed_tokens(
        hostile_a in arb_hostile_wire_string_test(),
        hostile_b in arb_hostile_wire_string_test(),
        plain_vec in proptest::collection::vec(0u32..INKLING_NATURAL_VOCAB_LIMIT, 1..20),
        bad_unused in prop_oneof![
            199_998u32..200_000u32,
            200_007u32..200_008u32,
            200_011u32..200_022u32,
            200_025u32..200_039u32,
            Just(200_043u32),
            Just(200_045u32),
            Just(TOK_IMAGE_PLACEHOLDER),
            200_058u32..201_024u32,
        ],
    ) {
        // Hostile literal substrings encoded as natural BPE (< 199_998) can never break framing.
        let bpe_a = encode_mock_plain(&hostile_a);
        let bpe_b = encode_mock_plain(&hostile_b);
        let tool_name = encode_mock_plain("rg");

        let sys_frame = FramedWireTokens::frame_system_xml(&tool_name, &bpe_a);
        let effort_sys_frame = FramedWireTokens::frame_role_text(ExoRoleEnvelope::System, &bpe_a);
        let user_frame = FramedWireTokens::frame_role_text(ExoRoleEnvelope::User, &bpe_b);
        let think_frame = FramedWireTokens::frame_model_thinking(&PlainBpeTokens::empty(), &bpe_a);
        let call_frame = FramedWireTokens::frame_exo_channel_invoke(true, ExoChannel::Rg, &bpe_b)
            .seal_end_sampling();
        let obs_frame = FramedWireTokens::frame_named_tool_obs(&tool_name, &bpe_a);
        let err_frame = FramedWireTokens::frame_tool_error(&bpe_b);

        for role in ExoRoleEnvelope::ALL {
            let role_frame = FramedWireTokens::frame_role_text(role, &bpe_a);
            prop_assert!(validate_framed_wire(role_frame.as_slice()).is_ok());
        }

        let full_transcript = sys_frame
            .concat_framed(&effort_sys_frame)
            .concat_framed(&user_frame)
            .concat_framed(&think_frame)
            .concat_framed(&call_frame)
            .concat_framed(&obs_frame)
            .concat_framed(&err_frame);
        prop_assert!(validate_framed_wire(full_transcript.as_slice()).is_ok());
        let rt_json = serde_json::to_string(&full_transcript).expect("ser");
        let rt: FramedWireTokens = serde_json::from_str(&rt_json).expect("de");
        prop_assert_eq!(rt, full_transcript);

        // PlainBpeTokens rejects any reserved/control token >= 199_998.
        let mut poisoned_plain = plain_vec.clone();
        poisoned_plain.push(bad_unused);
        prop_assert!(PlainBpeTokens::try_new(poisoned_plain).is_err());
        prop_assert!(PlainBpeTokens::try_new(vec![TOK_END_MESSAGE]).is_err());

        // validate_framed_wire rejects unframed leading plain tokens, unclosed frames, 200_054, and unused IDs.
        let mut leading_plain = plain_vec.clone();
        leading_plain.push(TOK_END_MESSAGE);
        prop_assert!(validate_framed_wire(&leading_plain).is_err());

        let mut unclosed = vec![TOK_MESSAGE_USER, TOK_CONTENT_TEXT];
        unclosed.extend_from_slice(&plain_vec);
        prop_assert!(validate_framed_wire(&unclosed).is_err());

        let mut with_bad_tok = vec![TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, bad_unused, TOK_END_MESSAGE];
        prop_assert!(validate_framed_wire(&with_bad_tok).is_err());
        with_bad_tok[2] = TOK_IMAGE_PLACEHOLDER;
        prop_assert!(validate_framed_wire(&with_bad_tok).is_err());
    }

    #[test]
    fn prop_inkling_exo_isa_coalgebra_and_pen_schedule_enforce_option_c_detach_and_token_hygiene(
        retain_thinking in any::<bool>(),
        use_gear_shift in any::<bool>(),
        split_payload in any::<bool>(),
        use_text_channel in any::<bool>(),
        cot_tokens in proptest::collection::vec(10u32..5_000u32, 1..8),
        plan_tokens in proptest::collection::vec(2_000u32..4_000u32, 1..6),
        body_tokens in proptest::collection::vec(5_001u32..10_000u32, 1..8),
        hostile_val in arb_hostile_wire_string_test(),
    ) {
        let rg_gear = use_gear_shift.then(|| ExoPlanGearShiftSpec {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Rg),
            section_header_markdown: "\n\n## Rg Plan\n".to_string(),
            max_plan_tokens: 64,
            arm_visit41_deflator: false,
        });
        let fold_gear = use_gear_shift.then(|| ExoPlanGearShiftSpec {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Fold),
            section_header_markdown: "\n\n## Fold Plan\n".to_string(),
            max_plan_tokens: 64,
            arm_visit41_deflator: false,
        });

        let spec = ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: CartridgeBank::OrientTrunk,
            effort: TmlReasoningEffort::XHigh099,
            max_orient_thinking_tokens: 128,
            strip_completed_thinking_from_kv: !retain_thinking,
            branches: vec![
                ExoIsaBranchSpec {
                    channel: ExoChannel::Rg,
                    plan_gear_shift: rg_gear,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 128,
                    prefill_hud_text: None,
                },
                ExoIsaBranchSpec {
                    channel: ExoChannel::Fold,
                    plan_gear_shift: fold_gear,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Fold),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 128,
                    prefill_hud_text: None,
                },
            ],
            visit41_deflator: None,
            sampling: ExoSamplingParams::default(),
            kv_slot: None,
            save_pre_turn_snapshot: None,
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
            clause_token_spans: Vec::new(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
        };

        let step = InklingExoIsaProtocol::begin_turn_coalgebra(
            BankResolutionPolicy::AllRequestedMounted,
            &spec,
        );
        let TurnCoalgebraStep::GenerateSpan { cont, .. } = step else {
            panic!("InklingExoIsaProtocol must open with GenerateSpan");
        };

        let (selected_channel, prod_bank, payload_text) = if use_text_channel {
            let safe_script = format!("ctx.keep_goal().h2(\"Note\", {:?}).build()", hostile_val.trim());
            (
                ExoChannel::Fold,
                CartridgeBank::ExoPayload(ExoChannel::Fold),
                safe_script,
            )
        } else {
            let args_json = serde_json::json!({ "pat": hostile_val, "path": "." }).to_string();
            (
                ExoChannel::Rg,
                CartridgeBank::ExoPayload(ExoChannel::Rg),
                args_json,
            )
        };

        let mut spans = Vec::new();
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::TurnOpenPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            text: "<|message_model|><|content_thinking|>".to_string(),
            token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
        });
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::ThinkingBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoRole(ExoRoleStance::Implementer)),
            consumer_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            text: "inspecting repository".to_string(),
            token_ids: cot_tokens.clone(),
        });
        if use_gear_shift {
            let pbank = CartridgeBank::ExoPlan(selected_channel);
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PostModePrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: pbank,
                text: "\n\n## Plan\n".to_string(),
                token_ids: vec![201, 202],
            });
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PlanBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(pbank),
                consumer_bank: pbank,
                text: "execute targeted check".to_string(),
                token_ids: plan_tokens.clone(),
            });
        }
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::PostThinkingPrefill,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::OrientTrunk,
            text: "<|end_message|><|message_model|>".to_string(),
            token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
        });
        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::ModeLabel,
            pen: PenOwner::RouterPen,
            producer_bank: Some(CartridgeBank::OrientTrunk),
            consumer_bank: CartridgeBank::OrientTrunk,
            text: selected_channel.token_str().to_string(),
            token_ids: vec![selected_channel.token_id()],
        });

        if split_payload {
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: prod_bank,
                text: payload_text.clone(),
                token_ids: body_tokens.clone(),
            });
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: CartridgeBank::Base,
                text: "<|end_message|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE],
            });
        } else {
            let mut combined_body = body_tokens.clone();
            combined_body.push(TOK_END_MESSAGE);
            spans.push(PenSpanRecord {
                step_index: spans.len(),
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(prod_bank),
                consumer_bank: CartridgeBank::Base,
                text: format!("{payload_text}<|end_message|>"),
                token_ids: combined_body,
            });
        }

        spans.push(PenSpanRecord {
            step_index: spans.len(),
            phase: RelayPhase::TurnComplete,
            pen: PenOwner::HarnessPen,
            producer_bank: None,
            consumer_bank: CartridgeBank::Base,
            text: "<|content_model_end_sampling|>".to_string(),
            token_ids: vec![TOK_MODEL_END_SAMPLING],
        });

        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&spans).is_ok());

        // Mutation checks: (a) failing to detach consumer_bank -> Base on 200_010, (b) injecting 200_054.
        let mut un_detached = spans.clone();
        let close_payload_idx = un_detached.len() - 2;
        un_detached[close_payload_idx].consumer_bank = prod_bank;
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&un_detached).is_err());

        let mut with_img_tok = spans.clone();
        with_img_tok[1].token_ids.push(TOK_IMAGE_PLACEHOLDER);
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&with_img_tok).is_err());

        let bad_thinking_reply = ExoIsaTurnOutput {
            channel: selected_channel,
            pre_plan_channel: None,
            orient_thinking_md: "inspecting repository".to_string(),
            plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
            raw_payload: payload_text.clone(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans: with_img_tok,
            seq_len_after: 42,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
        };
        prop_assert!(
            InklingExoIsaProtocol::finalize_span_output(
                &BankResolutionPolicy::AllRequestedMounted,
                &spec,
                bad_thinking_reply,
            )
            .is_err(),
            "finalize_span_output must reject malformed ThinkingBody before stripping"
        );

        let reply = ExoIsaTurnOutput {
            channel: selected_channel,
            pre_plan_channel: None,
            orient_thinking_md: "inspecting repository".to_string(),
            plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
            raw_payload: payload_text.clone(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 42,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
        };

        let TurnCoalgebraStep::Complete(completed) = cont.resume(reply).expect("valid span turn") else {
            panic!("TurnSpanCont::resume must complete InklingExoIsaProtocol turn");
        };
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&completed.spans).is_ok());
        prop_assert_eq!(
            completed.spans.iter().any(|s| s.phase == RelayPhase::ThinkingBody),
            retain_thinking
        );
        prop_assert_eq!(completed.mode, selected_channel);
        prop_assert_eq!(
            completed.action,
            ExoIsaTurnAction {
                channel: selected_channel,
                plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
                raw_payload: payload_text.clone(),
                payload_truncated: false,
            }
        );

        // Verify `build_option_c_spans` across HarnessPen `[200_010, 200_006]` detach & HUD prefill!
        let hud_pair = use_text_channel.then_some(("[kv=512 turns=t0]\n", &[301u32, 302u32][..]));
        let plan_input = use_gear_shift.then_some(
            portia_core::relay::protocol::inkling_exo_isa::OptionCPlanSpanInput {
                plan_bank: CartridgeBank::ExoPlan(selected_channel),
                header_text: "\n\n## Plan\n",
                header_tokens: &[201u32, 202u32],
                body_text: "execute targeted check",
                body_tokens: plan_tokens.as_slice(),
            },
        );
        let built_spans = InklingExoIsaProtocol::build_option_c_spans(
            CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            CartridgeBank::OrientTrunk,
            selected_channel,
            prod_bank,
            "inspecting repository",
            &cot_tokens,
            plan_input,
            hud_pair,
            &payload_text,
            &body_tokens,
            split_payload,
        )
        .expect("build_option_c_spans must satisfy verify_pen_schedule");
        let built_reply = ExoIsaTurnOutput {
            channel: selected_channel,
            pre_plan_channel: None,
            orient_thinking_md: "inspecting repository".to_string(),
            plan_section_md: use_gear_shift.then(|| "execute targeted check".to_string()),
            raw_payload: payload_text,
            injected_hud: use_text_channel.then(|| "[kv=512 turns=t0]\n".to_string()),
            thinking_truncated: false,
            payload_truncated: false,
            spans: built_spans,
            seq_len_after: 48,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
        };
        let finalized_built = InklingExoIsaProtocol::finalize_span_output(
            &BankResolutionPolicy::AllRequestedMounted,
            &spec,
            built_reply,
        )
        .expect("finalize_span_output on build_option_c_spans");
        prop_assert!(verify_protocol_pen_schedule::<InklingExoIsaProtocol>(&finalized_built.spans).is_ok());
        prop_assert!(
            finalized_built
                .full_wire_text
                .ends_with("<|end_message|><|content_model_end_sampling|>"),
            "full_wire_text must end with exact Inkling-2-Mini 200006 literal: {}",
            finalized_built.full_wire_text
        );

        let default_spec = ExoIsaTurnRequestSpec::default();
        prop_assert!(!default_spec.strip_completed_thinking_from_kv);
        prop_assert_eq!(default_spec.effort, TmlReasoningEffort::XHigh099);
        prop_assert_eq!(default_spec.max_orient_thinking_tokens, 16_384);
        prop_assert_eq!(default_spec.sampling.temperature, 1.0);
        prop_assert_eq!(default_spec.sampling.min_p, 0.02);
    }

    #[test]
    fn prop_qwen_turn_coalgebra_matches_relay_machine_and_mounts_grammar_once_per_phase(
        mode_idx in 0usize..6,
        use_double_nl in any::<bool>(),
    ) {
        let mode = Mode::ALL[mode_idx];
        let payload = match mode {
            Mode::Probe => "SHOW TABLES;",
            Mode::Read => "SELECT 1;",
            Mode::Ask => "Which account should be updated?",
            Mode::Write => "UPDATE t SET x = 1 WHERE id = 1;",
            Mode::Result => r#"{"rows":[],"summary":"Completed check."}"#,
            Mode::Abstain => r#"{"reason":"insufficient permissions"}"#,
        };
        let spec = QwenTurnGrammarSpec {
            legal_modes: LegalModeSet::all(),
            payload_grammars: BTreeMap::new(),
        };
        let policy = BankResolutionPolicy::AllRequestedMounted;

        // Drive pure TurnCoalgebraStep<QwenChatMlProtocol> and count grammar mounts per phase.
        let mut step = QwenChatMlProtocol::begin_turn_coalgebra(policy.clone(), &spec);
        let mut grammar_mounts_by_phase: BTreeMap<String, usize> = BTreeMap::new();
        let mut sample_queue = Vec::new();
        sample_queue.push((mode.qwen35_first_token_id(), format!(" {}", mode.as_str())));
        sample_queue.push((TOKEN_CLOSE_BRACKET, "]".to_string()));
        sample_queue.push((3001, " Verify schema".to_string()));
        sample_queue.push((3002, " carefully.".to_string()));
        if use_double_nl {
            sample_queue.push((TOKEN_DOUBLE_NEWLINE, "\n\n".to_string()));
        } else {
            sample_queue.push((TOKEN_NEWLINE, "\n".to_string()));
        }
        sample_queue.push((4001, payload.to_string()));
        sample_queue.push((TOKEN_NEWLINE, "\n".to_string()));
        sample_queue.push((5001, mode.route_tag().close_tag().to_string()));
        let mut cursor = 0usize;

        let coalgebra_completed = loop {
            match step {
                TurnCoalgebraStep::Prefill { req, cont } => {
                    let tids: Vec<u32> = req.chunk.as_str().bytes().take(4).map(u32::from).collect();
                    step = cont.resume(PrefillReply {
                        token_ids: tids,
                        captured_layers: BTreeMap::new(),
                        captured_sites: BTreeMap::new(),
                    }).expect("prefill resume");
                }
                TurnCoalgebraStep::SampleToken { req, cont } => {
                    if req.grammar_spec.is_some() {
                        *grammar_mounts_by_phase.entry(format!("{:?}", req.phase)).or_insert(0) += 1;
                    }
                    let (tid, piece) = sample_queue[cursor].clone();
                    cursor += 1;
                    step = cont.resume(SampleTokenReply {
                        token_id: tid,
                        token_piece: piece,
                        token_ids: vec![tid],
                    }).expect("sample resume");
                }
                TurnCoalgebraStep::ConsumeToken { req, cont } => {
                    step = cont.resume(ConsumeTokenReply {
                        token_ids: vec![req.token_id],
                        captured_layers: BTreeMap::new(),
                        captured_sites: BTreeMap::new(),
                    }).expect("consume resume");
                }
                TurnCoalgebraStep::GenerateSpan { .. } => panic!("Qwen never emits GenerateSpan"),
                TurnCoalgebraStep::Complete(done) => break done,
            }
        };

        // Grammar must be mounted ONCE on ModeLabel, ONCE on PlanBody, ONCE on PayloadBody!
        prop_assert_eq!(grammar_mounts_by_phase.get("ModeLabel"), Some(&1));
        prop_assert_eq!(grammar_mounts_by_phase.get("PlanBody"), Some(&1));
        prop_assert_eq!(grammar_mounts_by_phase.get("PayloadBody"), Some(&1));

        // Drive imperative RelayMachine over the identical tokens and assert 100% CompletedRelayTurn parity!
        let mut machine = RelayMachine::with_bank_resolution(policy);
        machine.bind_legal_modes(&spec);
        let mut idx = 0usize;
        while machine.phase() != RelayPhase::TurnComplete {
            if machine.active_pen() == PenOwner::HarnessPen {
                let sel = machine.selected_mode();
                machine.flush_harness_prefill(|txt| {
                    let norm = portia_core::LotlNormalizedWireChunk::normalize(txt, sel);
                    norm.as_str().bytes().take(4).map(u32::from).collect()
                }).expect("machine prefill");
            } else {
                let (tid, ref piece) = sample_queue[idx];
                idx += 1;
                machine.step_trunk_token(tid, piece).expect("machine step");
            }
        }
        let imperative_completed = machine.into_completed_turn(|txt| {
            let norm = portia_core::LotlNormalizedWireChunk::normalize(txt, Some(mode));
            norm.as_str().bytes().take(4).map(u32::from).collect()
        }).expect("machine complete");

        prop_assert_eq!(coalgebra_completed, imperative_completed);
        prop_assert!(
            INKLING_UNPADDED_VOCAB_SIZE > INKLING_NATURAL_VOCAB_LIMIT as usize
        );
    }

    #[test]
    fn prop_exo_deflated_siblings_wire_round_trip_and_boundary_rejection(
        k_siblings in 1usize..=8,
        stem_tokens in 1usize..=256,
        gamma_milli in 1u32..=5_000,
        seed_base in proptest::option::of(any::<u64>()),
        with_whitener in any::<bool>(),
        with_spans in any::<bool>(),
        shared_prefix_seq_len in 8usize..=512,
        max_cos_milli in 0u16..=999,
    ) {
        let gamma = f64::from(gamma_milli) / 1_000.0;
        let max_cos = f32::from(max_cos_milli) / 1_000.0;
        let base_turn = ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
            orient_bank: CartridgeBank::OrientTrunk,
            branches: vec![
                ExoIsaBranchSpec {
                    channel: ExoChannel::Rg,
                    plan_gear_shift: None,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 64,
                    prefill_hud_text: None,
                },
                ExoIsaBranchSpec {
                    channel: ExoChannel::Edit,
                    plan_gear_shift: None,
                    payload_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    max_payload_tokens: 64,
                    prefill_hud_text: None,
                },
            ],
            ..ExoIsaTurnRequestSpec::default()
        };

        let req = ExoDeflatedSiblingsRequest {
            base_turn: base_turn.clone(),
            k_siblings,
            stem_tokens,
            gamma,
            whitener_spec: with_whitener.then(Visit41DeflationWireSpec::default),
            basis_safetensors_out: Some("basis_v41.safetensors".into()),
            emit_basis_blob: false,
            seed_base,
        };
        prop_assert!(req.validate().is_ok());

        let req_json = serde_json::to_string(&req).expect("serialize ExoDeflatedSiblingsRequest");
        let req_rt: ExoDeflatedSiblingsRequest =
            serde_json::from_str(&req_json).expect("deserialize ExoDeflatedSiblingsRequest");
        prop_assert_eq!(&req_rt, &req);
        prop_assert!(req_rt.validate().is_ok());

        // Verify serde defaults (`stem_tokens = 32`, `gamma = 1.0`) when omitted from JSON.
        let minimal_json = serde_json::json!({
            "base_turn": base_turn,
            "k_siblings": k_siblings,
        })
        .to_string();
        let minimal_req: ExoDeflatedSiblingsRequest =
            serde_json::from_str(&minimal_json).expect("deserialize minimal ExoDeflatedSiblingsRequest");
        prop_assert_eq!(minimal_req.stem_tokens, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS);
        prop_assert_eq!(minimal_req.stem_tokens, 32);
        prop_assert_eq!(minimal_req.gamma, 1.0);
        prop_assert!(minimal_req.validate().is_ok());

        // Boundary rejections on request fields.
        for bad_k in [0usize, 9, 64] {
            let mut bad = req.clone();
            bad.k_siblings = bad_k;
            prop_assert!(bad.validate().is_err());
        }
        for bad_stem in [0usize, 257, 1024] {
            let mut bad = req.clone();
            bad.stem_tokens = bad_stem;
            prop_assert!(bad.validate().is_err());
        }
        for bad_gamma in [0.0f64, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = req.clone();
            bad.gamma = bad_gamma;
            prop_assert!(bad.validate().is_err());
        }
        let mut dup_branch_req = req.clone();
        dup_branch_req.base_turn.branches.push(ExoIsaBranchSpec {
            channel: ExoChannel::Rg,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: 64,
            prefill_hud_text: None,
        });
        prop_assert!(dup_branch_req.validate().is_err());

        // Construct `k_siblings` valid Option C sibling outputs.
        let mut siblings = Vec::with_capacity(k_siblings);
        let mut stem_counts = Vec::with_capacity(k_siblings);
        for idx in 0..k_siblings {
            let ch = if idx % 2 == 0 { ExoChannel::Rg } else { ExoChannel::Edit };
            let pbank = ch.payload_bank();
            let spans = if with_spans {
                InklingExoIsaProtocol::build_option_c_spans(
                    CartridgeBank::ExoRole(ExoRoleStance::Implementer),
                    CartridgeBank::OrientTrunk,
                    ch,
                    pbank,
                    "stem reasoning",
                    &[501, 502],
                    None,
                    None,
                    r#"{"pat":"x"}"#,
                    &[601, 602],
                    false,
                )
                .expect("valid option C spans")
            } else {
                Vec::new()
            };
            siblings.push(ExoIsaTurnOutput {
                channel: ch,
                pre_plan_channel: None,
                orient_thinking_md: "stem reasoning".to_string(),
                plan_section_md: None,
                raw_payload: r#"{"pat":"x"}"#.to_string(),
                injected_hud: None,
                thinking_truncated: false,
                payload_truncated: false,
                spans,
                seq_len_after: shared_prefix_seq_len + 10,
                captured_sites: BTreeMap::new(),
                l23_clause_attn_mass: vec![0.4],
                v41_whitened_max_lag4_cos: Some(max_cos),
                visit41_anchor_id: Some(idx as i64),
                states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            });
            stem_counts.push(stem_tokens.min(16));
        }

        let reply = ExoDeflatedSiblingsReply {
            siblings,
            stem_token_counts: stem_counts,
            basis_rank: k_siblings,
            shared_prefix_seq_len,
            max_pairwise_whitened_abs_cos: max_cos,
            basis_safetensors_path: Some("basis_v41.safetensors".into()),
            basis_vectors: Vec::new(),
            basis_blob_sha256: None,
        };
        prop_assert!(reply.validate_against(&req).is_ok());

        let reply_json = serde_json::to_string(&reply).expect("serialize ExoDeflatedSiblingsReply");
        let reply_rt: ExoDeflatedSiblingsReply =
            serde_json::from_str(&reply_json).expect("deserialize ExoDeflatedSiblingsReply");
        prop_assert_eq!(&reply_rt, &reply);
        prop_assert!(reply_rt.validate_against(&req).is_ok());

        // Boundary rejections on reply invariants.
        let mut short_sibs = reply.clone();
        short_sibs.siblings.pop();
        prop_assert!(short_sibs.validate_against(&req).is_err());

        let mut short_counts = reply.clone();
        short_counts.stem_token_counts.pop();
        prop_assert!(short_counts.validate_against(&req).is_err());

        let mut over_rank = reply.clone();
        over_rank.basis_rank = k_siblings + 1;
        prop_assert!(over_rank.validate_against(&req).is_err());

        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_cos = reply.clone();
            bad_cos.max_pairwise_whitened_abs_cos = non_finite;
            prop_assert!(bad_cos.validate_against(&req).is_err());
        }

        if with_spans {
            let mut bad_span_reply = reply.clone();
            let last_payload = bad_span_reply.siblings[0].spans.len() - 2;
            bad_span_reply.siblings[0].spans[last_payload].consumer_bank =
                CartridgeBank::ExoPayload(ExoChannel::Rg);
            prop_assert!(bad_span_reply.validate_against(&req).is_err());
        }

        // CAS `/blobs/{sha256}` fields & `basis_vectors` cardinality/finiteness invariants:
        let valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string();
        let good_v41 = Visit41DeflationWireSpec {
            safetensors_blob_sha256: Some(valid_sha.clone()),
            ..Visit41DeflationWireSpec::default()
        };
        prop_assert!(good_v41.validate("good_v41").is_ok());

        for bad_sha in [
            "".to_string(),
            "0123456789abcdef".to_string(),
            "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
            "g123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        ] {
            let bad_v41 = Visit41DeflationWireSpec {
                safetensors_blob_sha256: Some(bad_sha.clone()),
                ..Visit41DeflationWireSpec::default()
            };
            prop_assert!(bad_v41.validate("bad_v41").is_err());

            let mut bad_req_whitener = req.clone();
            bad_req_whitener.whitener_spec = Some(bad_v41);
            prop_assert!(bad_req_whitener.validate().is_err());
        }

        let mut blob_reply = reply.clone();
        blob_reply.basis_vectors = (0..k_siblings).map(|i| vec![1.0, i as f32]).collect();
        blob_reply.basis_blob_sha256 = Some(valid_sha.clone());
        prop_assert!(blob_reply.validate_against(&req).is_ok());

        let mut wrong_len_vecs = blob_reply.clone();
        wrong_len_vecs.basis_vectors.push(vec![1.0, 0.0]);
        prop_assert!(wrong_len_vecs.validate_against(&req).is_err());

        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_vec_reply = blob_reply.clone();
            bad_vec_reply.basis_vectors[0][0] = non_finite;
            prop_assert!(bad_vec_reply.validate_against(&req).is_err());
        }

        let mut bad_blob_sha_reply = blob_reply;
        bad_blob_sha_signals_check(&mut bad_blob_sha_reply, &req);
    }

    #[test]
    fn prop_lab_bridge_capture_spec_role_stance_and_named_token_span_bounds(
        role_idx in 0usize..4,
        lo in 0usize..2048,
        delta in 0usize..512,
        bad_gap in 1usize..256,
    ) {
        use portia_core::exo::{
            CaptureSpecItem, NamedTokenSpan, INKLING_2_MINI_HIDDEN_SIZE,
        };
        use portia_core::ExoRoleStance;

        prop_assert_eq!(INKLING_2_MINI_HIDDEN_SIZE, 2_304);
        let stance = ExoRoleStance::ALL[role_idx];
        let hi = lo + delta;
        let span = NamedTokenSpan::try_new("goal_clause_0", lo, hi).expect("valid NamedTokenSpan");
        prop_assert_eq!(span.len(), delta);
        prop_assert_eq!(span.is_empty(), delta == 0);

        let item = CaptureSpecItem {
            item_id: "item-0".to_string(),
            habitat: "rust".to_string(),
            named_token_spans: vec![span.clone()],
            role_stance: Some(stance),
            ..CaptureSpecItem::default()
        };
        let raw_json = serde_json::to_string(&item).expect("serialize CaptureSpecItem");
        let val: serde_json::Value = serde_json::from_str(&raw_json).expect("parse Value");
        prop_assert_eq!(
            val.get("role_stance").and_then(serde_json::Value::as_str),
            Some(stance.as_str())
        );
        let rt: CaptureSpecItem = serde_json::from_str(&raw_json).expect("round-trip CaptureSpecItem");
        prop_assert_eq!(rt, item);

        let bad_lo = hi + bad_gap;
        prop_assert!(NamedTokenSpan::try_new("inverted", bad_lo, hi).is_err());
        let bad_json = serde_json::json!({
            "span_kind": "inverted",
            "start_token": bad_lo,
            "end_token": hi,
        })
        .to_string();
        prop_assert!(serde_json::from_str::<NamedTokenSpan>(&bad_json).is_err());
    }
}

fn bad_blob_sha_signals_check(
    reply: &mut ExoDeflatedSiblingsReply,
    req: &ExoDeflatedSiblingsRequest,
) {
    reply.basis_blob_sha256 = Some("not-a-64-char-hex-sha".to_string());
    assert!(reply.validate_against(req).is_err());
}

#[test]
fn finalize_span_output_accepts_edit_to_read_pivot_prestripped_spans_and_payload_truncated() {
    use portia_core::exo::{ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec};
    use portia_core::relay::protocol::inkling_exo_isa::{
        ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol, OptionCPlanSpanInput,
    };
    use portia_core::relay::BankResolutionPolicy;
    use portia_core::{CartridgeBank, ExoRoleStance, GrammarCartridgeSpec};

    let spec = ExoIsaTurnRequestSpec {
        role_stance_bank: CartridgeBank::ExoRole(ExoRoleStance::Implementer),
        orient_bank: CartridgeBank::OrientTrunk,
        strip_completed_thinking_from_kv: false,
        branches: vec![
            ExoIsaBranchSpec {
                channel: ExoChannel::Edit,
                plan_gear_shift: Some(ExoPlanGearShiftSpec {
                    plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
                    section_header_markdown: "\n\n## Edit Plan\n".to_string(),
                    max_plan_tokens: 128,
                    arm_visit41_deflator: false,
                }),
                payload_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
                prefill_hud_text: None,
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 64,
            },
            ExoIsaBranchSpec {
                channel: ExoChannel::Read,
                plan_gear_shift: None,
                payload_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                prefill_hud_text: None,
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 64,
            },
        ],
        ..ExoIsaTurnRequestSpec::default()
    };

    let pivot_spans = InklingExoIsaProtocol::build_option_c_spans(
        CartridgeBank::ExoRole(ExoRoleStance::Implementer),
        CartridgeBank::OrientTrunk,
        ExoChannel::Read,
        CartridgeBank::ExoPayload(ExoChannel::Read),
        "orienting on target file",
        &[101, 102],
        Some(OptionCPlanSpanInput {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            header_text: "\n\n## Edit Plan\n",
            header_tokens: &[201, 202],
            body_text: "need to inspect lines 1..40 before editing",
            body_tokens: &[203, 204],
        }),
        None,
        r#"{"path":"src/lib.rs","lo":1,"hi":40}"#,
        &[301, 302],
        false,
    )
    .expect("build pivot spans");

    // 1. Without pre_plan_channel, Read (`plan_gear_shift == None`) rejects Edit's PlanBody spans.
    let missing_pivot = ExoIsaTurnOutput {
        channel: ExoChannel::Read,
        pre_plan_channel: None,
        orient_thinking_md: "orienting on target file".to_string(),
        plan_section_md: Some("need to inspect lines 1..40 before editing".to_string()),
        raw_payload: r#"{"path":"src/lib.rs","lo":1,"hi":40}"#.to_string(),
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans: pivot_spans.clone(),
        seq_len_after: 42,
        captured_sites: BTreeMap::new(),
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: BTreeMap::new(),
    };
    assert!(
        InklingExoIsaProtocol::finalize_span_output(
            &BankResolutionPolicy::AllRequestedMounted,
            &spec,
            missing_pivot
        )
        .is_err(),
        "Read without pre_plan_channel must reject PostModePrefill/PlanBody spans"
    );

    // 2. With pre_plan_channel: Some(Edit), Edit -> Read pivot validates cleanly.
    let valid_pivot = ExoIsaTurnOutput {
        pre_plan_channel: Some(ExoChannel::Edit),
        ..ExoIsaTurnOutput {
            channel: ExoChannel::Read,
            pre_plan_channel: None,
            orient_thinking_md: "orienting on target file".to_string(),
            plan_section_md: Some("need to inspect lines 1..40 before editing".to_string()),
            raw_payload: r#"{"path":"src/lib.rs","lo":1,"hi":40}"#.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans: pivot_spans.clone(),
            seq_len_after: 42,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
        }
    };
    let done_pivot = InklingExoIsaProtocol::finalize_span_output(
        &BankResolutionPolicy::AllRequestedMounted,
        &spec,
        valid_pivot,
    )
    .expect("Edit -> Read post-plan pivot must succeed");
    assert_eq!(done_pivot.action.channel, ExoChannel::Read);
    assert!(!done_pivot.action.payload_truncated);

    // 3. Pre-stripped spans idempotency when strip_completed_thinking_from_kv && !thinking_truncated.
    let mut strip_spec = spec.clone();
    strip_spec.strip_completed_thinking_from_kv = true;
    let prestripped_spans = InklingExoIsaProtocol::strip_completed_thinking_spans(
        &pivot_spans,
        CartridgeBank::OrientTrunk,
    );
    let prestripped_reply = ExoIsaTurnOutput {
        channel: ExoChannel::Read,
        pre_plan_channel: Some(ExoChannel::Edit),
        orient_thinking_md: "orienting on target file".to_string(),
        plan_section_md: Some("need to inspect lines 1..40 before editing".to_string()),
        raw_payload: r#"{"path":"src/lib.rs","lo":1,"hi":40}"#.to_string(),
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans: prestripped_spans.clone(),
        seq_len_after: 12,
        captured_sites: BTreeMap::new(),
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: BTreeMap::new(),
    };
    let done_prestripped = InklingExoIsaProtocol::finalize_span_output(
        &BankResolutionPolicy::AllRequestedMounted,
        &strip_spec,
        prestripped_reply,
    )
    .expect("pre-stripped spans must finalize idempotently");
    assert_eq!(done_prestripped.spans, prestripped_spans);

    // 4. payload_truncated: true allows incomplete JSON through finalize_span_output so scheduler
    //    can emit recoverable ModelVisibleToolError::PayloadTruncated.
    let truncated_spans = InklingExoIsaProtocol::build_option_c_spans(
        CartridgeBank::ExoRole(ExoRoleStance::Implementer),
        CartridgeBank::OrientTrunk,
        ExoChannel::Edit,
        CartridgeBank::ExoPayload(ExoChannel::Edit),
        "applying large edit",
        &[101],
        Some(OptionCPlanSpanInput {
            plan_bank: CartridgeBank::ExoPlan(ExoChannel::Edit),
            header_text: "\n\n## Edit Plan\n",
            header_tokens: &[201],
            body_text: "patch file",
            body_tokens: &[202],
        }),
        None,
        r#"{"path":"src/lib.rs","old":"unterminated"#,
        &[301, 302, 303],
        false,
    )
    .expect("build truncated spans");
    let unflagged_trunc = ExoIsaTurnOutput {
        channel: ExoChannel::Edit,
        pre_plan_channel: None,
        orient_thinking_md: "applying large edit".to_string(),
        plan_section_md: Some("patch file".to_string()),
        raw_payload: r#"{"path":"src/lib.rs","old":"unterminated"#.to_string(),
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans: truncated_spans.clone(),
        seq_len_after: 20,
        captured_sites: BTreeMap::new(),
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: None,
        visit41_anchor_id: None,
        states_blob_sha256: None,
        opcode_logits_13: BTreeMap::new(),
    };
    assert!(
        InklingExoIsaProtocol::finalize_span_output(
            &BankResolutionPolicy::AllRequestedMounted,
            &spec,
            unflagged_trunc
        )
        .is_err(),
        "unflagged truncated JSON must still fail strict object check"
    );

    let flagged_trunc = ExoIsaTurnOutput {
        payload_truncated: true,
        spans: truncated_spans,
        ..ExoIsaTurnOutput {
            channel: ExoChannel::Edit,
            pre_plan_channel: None,
            orient_thinking_md: "applying large edit".to_string(),
            plan_section_md: Some("patch file".to_string()),
            raw_payload: r#"{"path":"src/lib.rs","old":"unterminated"#.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans: Vec::new(),
            seq_len_after: 20,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
        }
    };
    let done_trunc = InklingExoIsaProtocol::finalize_span_output(
        &BankResolutionPolicy::AllRequestedMounted,
        &spec,
        flagged_trunc,
    )
    .expect("flagged payload_truncated must pass finalize_span_output");
    assert!(done_trunc.action.payload_truncated);
}
