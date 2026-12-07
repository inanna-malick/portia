use super::{
    arb_exo_anchor_kind, arb_exo_channel, arb_exo_role_stance, arb_exo_splice_regime,
    arb_hostile_tml_string, arb_loop_site_coord, arb_nonempty_hostile_string, arb_nonempty_rel_path,
    arb_plain_token_u32, arb_tml_reasoning_effort, arb_trimmed_id_string,
};
use crate::coords::{CapturedLayerState, SiteMap};
use crate::exo::{
    Collar4SpliceWireSpec, ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest,
    ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoSamplingParams, KvSlotId, SnapshotId,
    Visit41DeflationWireSpec, MAX_DEFLATED_SIBLINGS, MAX_DEFLATED_SIBLING_STEM_TOKENS,
};
use crate::relay::protocol::inkling_exo_isa::{OptionCPlanSpanInput, OptionCSpanEndings};
use crate::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol};
use crate::relay::{GrammarCartridgeSpec, NonEmptyLiterals};
use crate::CartridgeBank;
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;
use std::collections::BTreeMap;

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
    .prop_map(GrammarCartridgeSpec::lark);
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

pub(super) fn arb_exo_sampling_params() -> BoxedStrategy<ExoSamplingParams> {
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
            prop_oneof![Just(crate::exo::ExoWireProfile::LegacyJson), Just(crate::exo::ExoWireProfile::NativeSympathetic)],
            prop_oneof![Just(crate::ThinkingBudgetPolicy::AbortOnBudget), Just(crate::ThinkingBudgetPolicy::ForceCloseAtBudget)],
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
                    wire_profile,
                    thinking_budget_policy,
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
                wire_profile,
                thinking_budget_policy,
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
                turn_actuation: None,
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
                    OptionCSpanEndings { thinking_budget_forced: thinking_truncated, harness_detach_end_message: payload_truncated },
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
                    thinking_budget_forced: thinking_truncated,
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
