use super::*;
use crate::exo::{
    validate_framed_wire, CaptureSpecManifest, Collar4SpliceWireSpec, ExoDeflatedSiblingsReply,
    ExoDeflatedSiblingsRequest, PatchEvalSpecManifest,
};
use crate::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol};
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
