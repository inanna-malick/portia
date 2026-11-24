//! Wire receipt **integrity** invariants: the impossible shape where the decoded-mode numerator
//! exceeds a positive denominator is now unrepresentable in `ModeDecodeAudit` (its smart
//! constructor rejects it and a JSON file carrying it fails to deserialize), while the legacy
//! `N / 0` form that shipped cartridges record stays loadable.

use portia_compiler::wire::{
    DEFAULT_SWIGLU_LEAK_CEILING, ModeDecodeAudit, ResidualSource, WireBisimulationReceipt,
    WireCartridgeManifestJson, WireSlotEntryJson,
};
use portia_compiler::{
    DeltaNetControlAudit, DeltaNetControlAuditKind, EpistemicAxis, EpistemicBridgeAudit, GqaWindow,
    ReflexClampAudit,
};
use portia_core::LayerIndex;
use std::collections::BTreeMap;

fn receipt(mode_decode: ModeDecodeAudit) -> WireBisimulationReceipt {
    WireBisimulationReceipt {
        total_leaves_verified: 1,
        positive_rows_checked: 1,
        negative_rows_checked: 1,
        min_positive_gate_pre_silu: 3.2,
        max_negative_gate_pre_silu: -8.0,
        max_negative_swiglu_leak_l2: 0.001,
        leak_ceiling: DEFAULT_SWIGLU_LEAK_CEILING,
        min_positive_chordal_cosine: 0.99,
        mode_decode,
        residual_source: ResidualSource::ObservedResiduals,
        epistemic_bridges: Vec::new(),
        deltanet_controls: Vec::new(),
        reflex_clamps: Vec::new(),
    }
}

fn manifest(rcpt: WireBisimulationReceipt) -> WireCartridgeManifestJson {
    let mut permanent_static = BTreeMap::new();
    permanent_static.insert(
        LayerIndex::new(14),
        vec![WireSlotEntryJson {
            slot_lo: 3584,
            slot_hi: 3585,
            w_gate: vec![vec![0.0_f32; 8]],
            w_up: vec![vec![0.0_f32; 8]],
            w_down: vec![vec![0.0_f32; 1]; 8],
            ..Default::default()
        }],
    );
    WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_compatibility: None,
        base_intermediate_size: 3584,
        widened_slots: 64,
        banks: BTreeMap::new(),
        permanent_static,
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: Some(rcpt),
        ..Default::default()
    }
}

#[test]
fn a_receipt_can_never_match_more_decodes_than_it_checked() {
    // `matches > checked` (including undenominated `checked == 0 && matches > 0`) is rejected at construction:
    for (matches, checked) in [(3usize, 2usize), (5, 1), (4488, 1), (1, 0), (4, 0)] {
        let err = ModeDecodeAudit::new(checked, matches)
            .expect_err("self-inconsistent decode audit must be rejected at construction")
            .to_string();
        assert!(
            err.contains("mode-decode audit claims"),
            "unexpected error: {err}"
        );
    }
    // The same shape smuggled in through JSON is a deserialization error, so a stale file cannot
    // reintroduce it either.
    for (matches, checked) in [(3, 2), (4488, 1), (1, 0), (4, 0)] {
        let mut doc = serde_json::to_value(manifest(receipt(ModeDecodeAudit::Unchecked)))
            .expect("manifest serializes");
        let rcpt = doc["bisimulation_receipt"]
            .as_object_mut()
            .expect("receipt object");
        rcpt["decoded_mode_matches"] = serde_json::json!(matches);
        rcpt["mode_decode_checked"] = serde_json::json!(checked);
        assert!(
            WireCartridgeManifestJson::from_json_str(&doc.to_string()).is_err(),
            "{matches} matches / {checked} checked survived from_json_str"
        );
    }
}

#[test]
fn consistent_receipts_round_trip_and_leak_ceiling_governs_acceptance() {
    for n in [0usize, 1, 2, 3996] {
        let audit = ModeDecodeAudit::new(n, n).expect("n/n is exact");
        let m = manifest(receipt(audit));
        m.verify_schema_integrity()
            .unwrap_or_else(|e| panic!("{audit:?} must load, got {e}"));
        let json = m.to_json_compact().expect("serialize");
        let round = WireCartridgeManifestJson::from_json_str(&json).expect("round-trip");
        assert_eq!(round.bisimulation_receipt, Some(receipt(audit)));
    }
    // Tight `leak_ceiling` (`0.0005` < `max_negative_swiglu_leak_l2 = 0.001`) fails `bisimulation_holds()`:
    let mut tight = receipt(ModeDecodeAudit::Unchecked);
    tight.leak_ceiling = 0.0005;
    assert!(!tight.bisimulation_holds());
    assert!(!tight.compute_acceptance().leak_ok);

    // Empty slot maps (`permanent_static.is_empty() && banks.is_empty()`) and `widened_slots > 128` fail closed:
    let mut empty_slots = manifest(receipt(ModeDecodeAudit::Unchecked));
    empty_slots.permanent_static.clear();
    assert!(empty_slots.verify_schema_integrity().is_err());

    let mut over_widened = manifest(receipt(ModeDecodeAudit::Unchecked));
    over_widened.widened_slots = 129;
    assert!(over_widened.verify_schema_integrity().is_err());

    // A cartridge with valid slots and no receipt at all is still fine (unverified, not inconsistent).
    let mut bare = manifest(receipt(ModeDecodeAudit::Unchecked));
    bare.bisimulation_receipt = None;
    bare.verify_schema_integrity().expect("no receipt at all");
}

#[test]
fn decode_audit_json_keeps_the_flat_pair_and_typed_residual_source() {
    let audit = ModeDecodeAudit::new(7, 7).expect("exact");
    assert!(audit.is_checked() && audit.is_exact());
    let m = manifest(receipt(audit));
    let doc = serde_json::to_value(&m).expect("serialize");
    let rcpt = doc["bisimulation_receipt"].as_object().expect("object");
    // The wire still carries the flat pair, never a nested object.
    assert_eq!(rcpt["decoded_mode_matches"], serde_json::json!(7));
    assert_eq!(rcpt["mode_decode_checked"], serde_json::json!(7));
    assert_eq!(rcpt["residual_source"], serde_json::json!("observed_residuals"));
}

#[test]
fn bisimulation_holds_and_organ_passed_reject_contradictory_booleans_in_both_directions() {
    // 1. Passing metrics + explicit `"bisimulation_holds": false` must fail deserialization.
    let mut passing_doc =
        serde_json::to_value(manifest(receipt(ModeDecodeAudit::Unchecked))).expect("serialize");
    assert_eq!(
        passing_doc["bisimulation_receipt"]["bisimulation_holds"],
        serde_json::json!(true)
    );
    passing_doc["bisimulation_receipt"]["bisimulation_holds"] = serde_json::json!(false);
    assert!(
        WireCartridgeManifestJson::from_json_str(&passing_doc.to_string()).is_err(),
        "contradictory bisimulation_holds=false on passing metrics must be rejected"
    );

    // 2. Zero verified rows/leaves make `bisimulation_holds()` false and reject forged `true`.
    for zero_field in [
        "total_leaves_verified",
        "positive_rows_checked",
        "negative_rows_checked",
    ] {
        let mut zero_doc =
            serde_json::to_value(manifest(receipt(ModeDecodeAudit::Unchecked))).expect("serialize");
        zero_doc["bisimulation_receipt"][zero_field] = serde_json::json!(0);
        // `bisimulation_holds` is still `true` in `zero_doc`, contradicting `0` rows:
        assert!(
            WireCartridgeManifestJson::from_json_str(&zero_doc.to_string()).is_err(),
            "{zero_field}=0 with bisimulation_holds=true must fail deserialization"
        );
        zero_doc["bisimulation_receipt"]["bisimulation_holds"] = serde_json::json!(false);
        let parsed: WireCartridgeManifestJson = serde_json::from_str(&zero_doc.to_string())
            .expect("consistent false receipt deserializes");
        assert!(
            !parsed
                .bisimulation_receipt
                .as_ref()
                .unwrap()
                .bisimulation_holds()
        );
        assert!(parsed.verify_schema_integrity().is_err());
        assert!(WireCartridgeManifestJson::from_json_str(&zero_doc.to_string()).is_err());
    }

    // 3. Organ audits evaluate `check_passed()` when `"passed"` is omitted (never upgrading
    //    failing metrics to `true`!) and reject contradictory `"passed"` in either direction.
    let win = GqaWindow::new(LayerIndex::new(14), LayerIndex::new(15)).unwrap();
    let failing_bridge = EpistemicBridgeAudit {
        bridge_name: "bus".into(),
        window: win,
        axes_stamped: vec![EpistemicAxis::Provenance],
        reader_count: 1,
        min_matched_qk_gain: 0.01,
        max_cross_axis_crosstalk: 0.5,
        max_wv_leakage: 0.5,
        max_post_bf16_wv_leakage: 0.5,
    };
    assert!(!failing_bridge.passed());
    let mut bridge_json = serde_json::to_value(&failing_bridge).unwrap();
    assert_eq!(bridge_json["passed"], serde_json::json!(false));
    bridge_json.as_object_mut().unwrap().remove("passed");
    let bridge_omitted: EpistemicBridgeAudit = serde_json::from_value(bridge_json.clone()).unwrap();
    assert!(!bridge_omitted.passed());
    bridge_json["passed"] = serde_json::json!(true);
    assert!(serde_json::from_value::<EpistemicBridgeAudit>(bridge_json).is_err());

    let passing_dn = DeltaNetControlAudit {
        leaf_label: "dn".into(),
        upstream_mlp_layer: 16,
        target_deltanet_layer: 17,
        wu_leakage_norm: 1e-3,
        detail: DeltaNetControlAuditKind::DecayScrub {
            min_flush_head_da: 0.35,
            max_lock_head_da: -0.05,
            max_beta_crosstalk: 0.01,
        },
    };
    assert!(passing_dn.passed());
    let mut dn_json = serde_json::to_value(&passing_dn).unwrap();
    dn_json["passed"] = serde_json::json!(false);
    assert!(serde_json::from_value::<DeltaNetControlAudit>(dn_json).is_err());

    let failing_clamp = ReflexClampAudit {
        leaf_label: "clamp".into(),
        upstream_mlp_layer: 22,
        target_mlp_layer: 23,
        clamped_neuron_indices: vec![1],
        mean_gate_delta_on_clamped: 0.1,
        direct_reflex_dir_leak: 0.5,
        wu_leakage_norm: 0.5,
        mean_downstream_reflex_suppression: -0.1,
    };
    assert!(!failing_clamp.passed());
    let mut clamp_json = serde_json::to_value(&failing_clamp).unwrap();
    clamp_json.as_object_mut().unwrap().remove("passed");
    let clamp_omitted: ReflexClampAudit = serde_json::from_value(clamp_json.clone()).unwrap();
    assert!(!clamp_omitted.passed());
    clamp_json["passed"] = serde_json::json!(true);
    assert!(serde_json::from_value::<ReflexClampAudit>(clamp_json).is_err());
}

#[test]
fn per_head_decay_and_deltanet_gate_layer_reject_mismatched_dimensions_at_construction() {
    use portia_compiler::numerics::StateMatrix;
    use portia_compiler::{DeltaNetGateLayer, PerHeadDecay, RetentionSchedule};

    let d = 16usize;
    assert!(PerHeadDecay::new(vec![3.5], vec![0.5, 0.0], 2).is_err());
    assert!(PerHeadDecay::new(vec![3.5, 0.0], vec![0.5], 2).is_err());
    assert!(PerHeadDecay::new(vec![f64::NAN, 0.0], vec![0.5, 0.0], 2).is_err());
    assert!(RetentionSchedule::from_optional_pair(Some(vec![3.5, 0.0]), None, 2).is_err());
    assert!(RetentionSchedule::from_optional_pair(None, Some(vec![0.5, 0.0]), 2).is_err());

    // Mismatched `w_a_proj` row count (`1 != num_heads=2`) fails closed at `try_new`:
    assert!(DeltaNetGateLayer::try_new(
        18,
        d,
        2,
        vec![1.0; d],
        StateMatrix::from_rows("wa_short", &[vec![0.0; d]]).unwrap(),
        StateMatrix::from_rows("wb", &[vec![0.0; d], vec![0.0; d]]).unwrap(),
        RetentionSchedule::Uniform,
        None,
    )
    .is_err());

    let dn = DeltaNetGateLayer::try_new(
        18,
        d,
        2,
        vec![1.0; d],
        StateMatrix::from_rows("wa", &[vec![0.0; d], vec![0.0; d]]).unwrap(),
        StateMatrix::from_rows("wb", &[vec![0.0; d], vec![0.0; d]]).unwrap(),
        RetentionSchedule::PerHead(PerHeadDecay::new(vec![3.5, 0.0], vec![0.5, 0.0], 2).unwrap()),
        None,
    )
    .unwrap();
    assert!(dn.retention_jacobian_slope(2, &vec![0.0; d]).is_err());
    assert!(dn.retention_jacobian_slope(0, &vec![0.0; d - 1]).is_err());
}
